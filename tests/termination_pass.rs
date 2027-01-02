//! Tests for the post-inference termination pass (functions and closures).
//!
//! Each program can be checked in three ways:
//! - the standard compiler check (`driver::check_str`),
//! - the termination pass on standard inference with loop labels enabled
//!   (`check_with_labels`), and
//! - the termination pass on inference with loop labels switched off
//!   (`check_labels_off`).

#[global_allocator]
static ALLOC: ker::alloc_meter::Counting = ker::alloc_meter::Counting;

use ker::driver::{self, Checked};
use ker::ids::BuiltinId;
use ker::resolve::{BuiltinFn, STD_PRIVATE_SUB};
use ker::termination::graph::{Graph, QId, SeedKind};
use ker::termination::qty::{qualify_ty, QArgs, QTy, QualCtx};
use ker::termination::solve::NestedSinks;
use ker::termination::summary::{build_builtin_summary, callback_builtin, requires_callback_entry};
use ker::termination::walk::CallableId;
use ker::termination::{self, CheckResult};
use ker::types::{Ty, TyCon};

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
    res.objections.iter().map(|o| o.owner_name().to_string()).collect()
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
    assert_eq!(o.owner_name(), "looper");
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
    assert_eq!(s.objections[0].owner_name(), "run");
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
    assert_eq!(s.objections[0].owner_name(), "caller");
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
    assert_eq!(s.objections[0].owner_name(), "run");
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
    assert_eq!(s.objections[0].owner_name(), "caller");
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
    assert_eq!(s.objections[0].owner_name(), "inner");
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
    assert_eq!(s.objections[0].owner_name(), "caller");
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
    assert_eq!(s.objections[0].owner_name(), "go");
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
    assert_eq!(s.objections[0].owner_name(), "go");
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
    assert_eq!(s.objections[0].owner_name(), "go");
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
    assert_eq!(s.objections[0].owner_name(), "run_plain");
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
        "fn go(xs: Array[Int]) -> Int { xs.len() }",
        "effect E { op(x: Int, y: Int) -> Int }\nfn go() -> Int { handle { h.op(y: 2, x: 1) } as h { op(x, y) => resume(x + y) } }",
        "let top = 1\nfn go() -> Int { 1 }",
    ];
    for src in cases {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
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
    let f = QTy::fn_ty(vec![], QTy::Plain, g.fresh(), Rc::new(ERow::default()));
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
    let tup = QTy::tuple(vec![f.clone()], &mut g);
    assert_eq!(
        sub(&f, &tup, Dir::Forward, &[], EdgeWhy::Ret(Span::DUMMY), &mut g),
        Err("sub_shape_mismatch")
    );
    let plain_tup = QTy::tuple(vec![QTy::Plain], &mut g);
    assert_eq!(plain_tup, QTy::Plain);
    assert_eq!(
        sub(&f, &plain_tup, Dir::Forward, &[], EdgeWhy::Ret(Span::DUMMY), &mut g),
        Err("sub_into_plain")
    );
    assert_eq!(
        sub(&f, &plain_tup, Dir::Back, &[], EdgeWhy::Ret(Span::DUMMY), &mut g),
        Ok(())
    );
    assert_eq!(
        sub(&f, &plain_tup, Dir::Both, &[], EdgeWhy::Ret(Span::DUMMY), &mut g),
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
    let (mut checked, _) = check_labels_off(src);
    assert!(
        !termination::any_diverge_label_in_typed(&checked.typed),
        "found leftover Diverge label in Typed under labels_off"
    );

    // Injecting a Diverge label by hand into each table is caught.
    use ker::ast::NodeId;
    use ker::ids::{DefId, ImplId, TraitId};
    use ker::infer::WrittenTy;
    use ker::types::DIVERGE;

    let div_ty = Ty::RowExt(DIVERGE.into(), vec![], Box::new(Ty::RowEmpty));

    let assoc_key = (ImplId(u32::MAX), "Out".to_string());
    checked.typed.impl_assoc.insert(assoc_key.clone(), div_ty.clone());
    assert!(termination::any_diverge_label_in_typed(&checked.typed));
    checked.typed.impl_assoc.remove(&assoc_key);
    assert!(!termination::any_diverge_label_in_typed(&checked.typed));

    let throw_key = NodeId(u32::MAX);
    checked.typed.throw_conversions.insert(throw_key, vec![div_ty.clone()]);
    assert!(termination::any_diverge_label_in_typed(&checked.typed));
    checked.typed.throw_conversions.remove(&throw_key);
    assert!(!termination::any_diverge_label_in_typed(&checked.typed));

    let dflt_key = (TraitId(u32::MAX), 0);
    checked.typed.default_generic_vars.insert(dflt_key, vec![div_ty.clone()]);
    assert!(termination::any_diverge_label_in_typed(&checked.typed));
    checked.typed.default_generic_vars.remove(&dflt_key);
    assert!(!termination::any_diverge_label_in_typed(&checked.typed));

    checked.typed.written_ctors.push(vec![WrittenTy::Opaque(div_ty.clone())]);
    assert!(termination::any_diverge_label_in_typed(&checked.typed));
    checked.typed.written_ctors.pop();
    assert!(!termination::any_diverge_label_in_typed(&checked.typed));

    checked.typed.written_ops.push((vec![WrittenTy::Opaque(div_ty.clone())], WrittenTy::Infer));
    assert!(termination::any_diverge_label_in_typed(&checked.typed));
    checked.typed.written_ops.pop();
    assert!(!termination::any_diverge_label_in_typed(&checked.typed));

    checked.typed.written_ops.push((vec![], WrittenTy::Opaque(div_ty.clone())));
    assert!(termination::any_diverge_label_in_typed(&checked.typed));
    checked.typed.written_ops.pop();
    assert!(!termination::any_diverge_label_in_typed(&checked.typed));

    let def_key = DefId(u32::MAX);
    checked.typed.def_types.insert(def_key, div_ty.clone());
    assert!(termination::any_diverge_label_in_typed(&checked.typed));
    checked.typed.def_types.remove(&def_key);
    assert!(!termination::any_diverge_label_in_typed(&checked.typed));

    checked.typed.prop_collections.insert(def_key, vec![div_ty.clone()]);
    assert!(termination::any_diverge_label_in_typed(&checked.typed));
    checked.typed.prop_collections.remove(&def_key);
    assert!(!termination::any_diverge_label_in_typed(&checked.typed));

    use ker::infer::{WhereKey, WrittenBound, WrittenEquation};
    use ker::span::Span;
    let where_key = WhereKey::Fn(NodeId(u32::MAX));
    let sp = Span::new(0, 0);
    let make_bound = |ty: Ty, written: WrittenTy, equations: Vec<WrittenEquation>| WrittenBound {
        tr: TraitId(u32::MAX),
        ty,
        written,
        span: sp,
        equations,
    };
    let make_eq = |ty: Ty, written: WrittenTy| WrittenEquation {
        owner: TraitId(u32::MAX),
        name: "Out".to_string(),
        ty,
        written,
        span: sp,
    };
    for wb in [
        make_bound(div_ty.clone(), WrittenTy::Infer, vec![]),
        make_bound(Ty::int(), WrittenTy::Opaque(div_ty.clone()), vec![]),
        make_bound(Ty::int(), WrittenTy::Infer, vec![make_eq(div_ty.clone(), WrittenTy::Infer)]),
        make_bound(Ty::int(), WrittenTy::Infer, vec![make_eq(Ty::int(), WrittenTy::Opaque(div_ty))]),
    ] {
        checked.typed.written_where.insert(where_key, vec![wb]);
        assert!(termination::any_diverge_label_in_typed(&checked.typed));
        checked.typed.written_where.remove(&where_key);
        assert!(!termination::any_diverge_label_in_typed(&checked.typed));
    }
}

fn user_scheme<'a>(checked: &'a Checked, name: &str) -> &'a ker::types::Scheme {
    let r = &checked.resolved;
    let d = r
        .defs
        .iter()
        .find(|d| d.name == name && !r.modules[d.module].is_std())
        .unwrap_or_else(|| panic!("expected top-level def `{name}`"))
        .id;
    &checked.typed.schemes[&d]
}

fn local_fn_scheme<'a>(checked: &'a Checked, outer: &str, local: &str) -> &'a ker::types::Scheme {
    let r = &checked.resolved;
    let d = r
        .defs
        .iter()
        .find(|d| d.name == outer && !r.modules[d.module].is_std())
        .unwrap_or_else(|| panic!("expected top-level def `{outer}`"))
        .id;
    let body = &r.fn_decl(d).expect("outer is a fn").body;
    let id = body
        .stmts
        .iter()
        .find_map(|s| match s {
            ker::ast::Stmt::Fn(f) if f.name == local => Some(f.id),
            _ => None,
        })
        .unwrap_or_else(|| panic!("expected local fn `{local}` inside `{outer}`"));
    &checked.typed.local_fn_schemes[&id]
}

fn assert_param_has_open_pure_row(sc: &ker::types::Scheme, param_idx: usize, expect_empty_ret_row: bool) {
    use ker::types::{Kind, Pred};
    let Ty::Fn(params, _, ret_row) = &sc.ty else {
        panic!("expected fn scheme, got {:?}", sc.ty);
    };
    if expect_empty_ret_row {
        assert_eq!(**ret_row, Ty::RowEmpty, "expected empty return row, got {:?}", ret_row);
    } else if let Ty::Gen(r) = **ret_row {
        assert_eq!(sc.kinds[r as usize], Kind::EffectRow);
    } else {
        panic!("expected empty or quantified return row, got {:?}", ret_row);
    }
    let Ty::Fn(_, _, cb_row) = &params[param_idx] else {
        panic!("expected fn param at {param_idx}, got {:?}", params[param_idx]);
    };
    let (labels, tail) = cb_row.row_parts();
    assert!(labels.is_empty(), "expected no concrete labels on pure param row, got {:?}", labels);
    let Ty::Gen(g) = tail else {
        panic!("expected quantified pure row tail, got {:?}", tail);
    };
    assert_eq!(sc.kinds[g as usize], Kind::EffectRow);
    assert!(
        sc.preds.contains(&Pred::Pure(Ty::Gen(g))),
        "expected Pure[{g}] in scheme preds, got {:?}",
        sc.preds
    );
}

#[test]
fn a_helper_that_isolates_takes_any_pure_function() {
    let src = "\
fn safe(h) { match isolate::run(h) { Ok(x) => x, Err(_) => 0 } }
fn run_it(f: () -> Int ! e) -> Int ! e where Pure[e], Send[() -> Int ! e] { safe(f) }
";
    let (checked, s) = check_labels_off(src);
    assert!(s.is_accepted(), "expected accepted, got {:?}", s);
    assert_param_has_open_pure_row(user_scheme(&checked, "safe"), 0, true);
}

#[test]
fn a_helper_that_par_maps_takes_any_pure_function() {
    let src = "\
fn each(xs, h) { par_map(xs, h) }
fn run_it(xs: Array[Int], f: (Int) -> Int ! e) -> Array[Int] ! e where Pure[e], Send[(Int) -> Int ! e] { each(xs, f) }
";
    let (checked, s) = check_labels_off(src);
    assert!(s.is_accepted(), "expected accepted, got {:?}", s);
    assert_param_has_open_pure_row(user_scheme(&checked, "each"), 1, true);
}

#[test]
fn a_local_fn_and_lambda_that_isolate_take_any_pure_function() {
    let local_src = "\
fn run_it(f: () -> Int ! e) -> Int ! e where Pure[e], Send[() -> Int ! e] {
    fn safe(h) { match isolate::run(h) { Ok(x) => x, Err(_) => 0 } }
    safe(f)
}
";
    let (checked, s) = check_labels_off(local_src);
    assert!(s.is_accepted(), "expected local fn accepted, got {:?}", s);
    assert_param_has_open_pure_row(local_fn_scheme(&checked, "run_it", "safe"), 0, false);

    let lambda_src = "\
fn run_it(f: () -> Int ! e) -> Int ! e where Pure[e], Send[() -> Int ! e] {
    let safe = fn(h) { match isolate::run(h) { Ok(x) => x, Err(_) => 0 } };
    safe(f)
}
";
    let (_, s) = check_labels_off(lambda_src);
    assert!(s.is_accepted(), "expected lambda accepted, got {:?}", s);
}

#[test]
fn chained_reused_and_mutually_recursive_helpers_keep_pure_row_open() {
    let two_steps = "\
fn safe(h) { match isolate::run(h) { Ok(x) => x, Err(_) => 0 } }
fn mid(h) { safe(h) }
fn run_it(f: () -> Int ! e) -> Int ! e where Pure[e], Send[() -> Int ! e] { mid(f) }
";
    let (checked, s) = check_labels_off(two_steps);
    assert!(s.is_accepted(), "expected two-step helper accepted, got {:?}", s);
    assert_param_has_open_pure_row(user_scheme(&checked, "safe"), 0, true);
    assert_param_has_open_pure_row(user_scheme(&checked, "mid"), 0, true);

    let twice = "\
fn safe(h) { match isolate::run(h) { Ok(x) => x, Err(_) => 0 } }
fn a(f: () -> Int ! e) -> Int ! e where Pure[e], Send[() -> Int ! e] { safe(f) + safe(fn() { 2 }) }
fn main() { let _ = safe(fn() { 1 }); let _ = a(fn() { 1 }); }
";
    let (checked, s) = check_labels_off(twice);
    assert!(s.is_accepted(), "expected reused helper accepted, got {:?}", s);
    assert_param_has_open_pure_row(user_scheme(&checked, "safe"), 0, true);

    let group = "\
fn safe(n: Int, h) { if n <= 0 { match isolate::run(h) { Ok(x) => x, Err(_) => 0 } } else { other(n - 1, h) } }
fn other(n: Int, h) { if n <= 0 { 0 } else { safe(n - 1, h) } }
fn run_it(f: () -> Int ! e) -> Int ! e where Pure[e], Send[() -> Int ! e] { safe(1, f) }
";
    let (checked, s) = check_labels_off(group);
    assert!(s.is_accepted(), "expected mutually recursive helpers accepted, got {:?}", s);
    assert_param_has_open_pure_row(user_scheme(&checked, "safe"), 1, true);
    assert_param_has_open_pure_row(user_scheme(&checked, "other"), 1, true);
}

#[test]
fn caller_with_written_diverge_fits_helper_that_isolates() {
    let src = "\
fn safe(h) { match isolate::run(h) { Ok(x) => x, Err(_) => 0 } }
fn run_it(f: () -> Int ! {Diverge | e}) -> Int ! {Diverge | e} where Pure[e], Send[() -> Int ! {Diverge | e}] { safe(f) }
";
    let (checked, s) = check_labels_off(src);
    assert!(s.is_accepted(), "expected accepted, got {:?}", s);
    assert_param_has_open_pure_row(user_scheme(&checked, "safe"), 0, true);
}

#[test]
fn helper_with_written_return_or_closed_row_keeps_callback_pure_row_open() {
    let cases = [
        "\
fn safe(h) -> Int ! Diverge { match isolate::run(h) { Ok(x) => x, Err(_) => 0 } }
fn run_it(f: () -> Int ! e) -> Int ! {Diverge | e} where Pure[e], Send[() -> Int ! e] { safe(f) }
",
        "\
fn safe(h) -> Int { match isolate::run(h) { Ok(x) => x, Err(_) => 0 } }
fn run_it(f: () -> Int ! e) -> Int ! e where Pure[e], Send[() -> Int ! e] { safe(f) }
",
        "\
fn safe(h) -> Int ! {} { match isolate::run(h) { Ok(x) => x, Err(_) => 0 } }
fn run_it(f: () -> Int ! e) -> Int ! e where Pure[e], Send[() -> Int ! e] { safe(f) }
",
    ];
    for src in cases {
        let (checked, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {:?}", s);
        assert_param_has_open_pure_row(user_scheme(&checked, "safe"), 0, true);
    }
}

#[test]
fn local_looping_helper_and_struct_field_keep_pure_row_open() {
    let local_loop = "\
fn twice(f: () -> Int ! e) -> Int ! {Diverge | e} where Pure[e], Send[() -> Int ! e] {
    fn safe(h) { while false {}; match isolate::run(h) { Ok(x) => x, Err(_) => 0 } }
    safe(f)
}
";
    let (checked, s) = check_labels_off(local_loop);
    assert!(s.is_accepted(), "expected local looping helper accepted, got {:?}", s);
    assert_param_has_open_pure_row(local_fn_scheme(&checked, "twice", "safe"), 0, false);

    let field_src = "\
struct Job[e] { run: () -> Int ! e }
fn go(j: Job[e]) -> Int ! e where Pure[e], Send[() -> Int ! e] { match isolate::run(j.run) { Ok(x) => x, Err(_) => 0 } }
fn mk(f) { let j = Job { run: f }; match isolate::run(j.run) { Ok(x) => x, Err(_) => 0 } }
fn run_it(f: () -> Int ! e) -> Int ! e where Pure[e], Send[() -> Int ! e] { mk(f) }
";
    let (checked, s) = check_labels_off(field_src);
    assert!(s.is_accepted(), "expected struct field helper accepted, got {:?}", s);
    assert_param_has_open_pure_row(user_scheme(&checked, "mk"), 0, true);
}

#[test]
fn a_total_helper_that_isolates_takes_any_pure_function() {
    let src = "\
total fn safe(h) { match isolate::run(h) { Ok(x) => x, Err(_) => 0 } }
fn run_it(f: () -> Int ! e) -> Int ! e where Pure[e], Send[() -> Int ! e] { safe(f) }
";
    let (checked, s) = check_labels_off(src);
    assert!(s.is_accepted(), "expected total helper accepted, got {:?}", s);
    assert_param_has_open_pure_row(user_scheme(&checked, "safe"), 0, true);
}

#[test]
fn pure_row_inference_with_labels_off_handles_choices_spawns_and_written_tails() {
    let accepted = [
        "\
fn run_it(b: Bool, f: () -> Int ! e) -> Int ! e where Pure[e], Send[() -> Int ! e] {
    let g = if b { f } else { fn() { 1 } };
    match isolate::run(g) { Ok(x) => x, Err(_) => 0 }
}
",
        "fn go(h) { task::group(fn() { let t = task::spawn(h); task::join(t) }) }\n",
        "\
fn safe(h) { match isolate::run(h) { Ok(x) => x, Err(_) => 0 } }
fn run_it(f: () -> Int) -> Int { safe(f) }
fn main() { let _ = run_it(fn() { while false {}; 1 }); }
",
        "\
fn same(a: x, b: x) -> x { a }
fn main() ! Diverge { let f: () -> Int = fn() { 1 }; let g = fn() { while false {}; 1 }; let h = same(f, g); let _ = h(); }
",
        "\
fn run_it(f: () -> Int ! e) -> Int ! e where Pure[e], Send[() -> Int ! e] {
    match isolate::run(fn() { f() + 1 }) { Ok(x) => x, Err(_) => 0 }
}
",
    ];
    for src in accepted {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected control accepted for:\n{src}\ngot {:?}", s);
    }

    let written_tail_refused = "\
fn safe(h: () -> Int ! e) -> Int where Pure[e], Send[() -> Int ! e] { match isolate::run(h) { Ok(x) => x, Err(_) => 0 } }
fn run_it(f: () -> Int ! e) -> Int ! e where Pure[e], Send[() -> Int ! e] { safe(f) }
";
    let front = driver::load("test.ker", written_tail_refused, &driver::no_loader);
    let checked = driver::check_labels_off(front);
    assert!(
        checked.errors().any(|d| d.code == "E_UNHANDLED_EFFECT"),
        "expected E_UNHANDLED_EFFECT, got {:?}",
        checked.diagnostics
    );

    let impure_wrap = "\
fn run_it(f: () -> Int ! e) -> Int ! e where Send[() -> Int ! e] {
    match isolate::run(fn() { f() + 1 }) { Ok(x) => x, Err(_) => 0 }
}
";
    let front = driver::load("test.ker", impure_wrap, &driver::no_loader);
    let checked = driver::check_labels_off(front);
    assert!(
        checked.errors().any(|d| d.code == "E_NOT_PURE"),
        "expected E_NOT_PURE, got {:?}",
        checked.diagnostics
    );
}

#[test]
fn definition_order_preserves_open_pure_row_helper() {
    let cases = [
        "\
fn run_it(f: () -> Int ! e) -> Int ! e where Pure[e], Send[() -> Int ! e] { safe(f) }
fn safe(h) { match isolate::run(h) { Ok(x) => x, Err(_) => 0 } }
",
        "\
fn run_it(f: () -> Int ! e) -> Int ! e where Pure[e], Send[() -> Int ! e] { safe(f) }
total fn safe(h) { match isolate::run(h) { Ok(x) => x, Err(_) => 0 } }
",
    ];
    for src in cases {
        let (checked, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {:?}", s);
        assert_param_has_open_pure_row(user_scheme(&checked, "safe"), 0, true);
    }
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
    assert_eq!(res.objections[0].owner_name(), "t");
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
fn accepts_opaque_struct_with_plain_invariant() {
    let src = "\
opaque struct Pos { n: Int } invariant n > 0
fn f() -> Int { 1 }
";
    let (_, s) = check_labels_off(src);
    assert!(s.is_accepted(), "expected accepted, got {:?}", s);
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
    assert!(s_sorted.is_accepted(), "expected accepted, got {:?}", s_sorted);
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
fn for_over_prelude_collections_and_generic_iterators() {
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
    assert!(check_labels_off(list_fn).1.is_accepted());

    let list_fn_run = "\
total fn go(xs: list::List[() -> Int]) -> Int { for f in xs { let _ = f() }; 1 }
";
    assert_objection(list_fn_run, &["go"], Some(SeedKind::WrittenFn));

    let list_generic = "\
fn each(xs: list::List[a]) { for x in xs { } }
";
    assert!(check_labels_off(list_generic).1.is_accepted());

    let dict_fn = "\
total fn go(d: Dict[String, () -> Int]) -> Int { for (k, f) in d { }; 1 }
";
    assert!(check_labels_off(dict_fn).1.is_accepted());

    let generic_iter = "\
fn each(xs) { for x in xs { } }
";
    let (_, s6) = check_labels_off(generic_iter);
    assert!(s6.is_accepted(), "expected accepted, got {:?}", s6);

    let generic_plain_item = "\
total fn each_int(xs: a) -> Int where Iterable[a, Item = Int] { var n = 0; for x in xs { n += x }; n }
";
    assert_objection(generic_plain_item, &["each_int"], Some(SeedKind::ForLoop));
}

#[test]
fn for_over_prelude_collections_binds_function_items() {
    for (src, seed) in [
        (
            "total fn go(xs: list::List[() -> Int]) -> Int { var n = 0; for f in xs { n += f() }; n }\n",
            SeedKind::WrittenFn,
        ),
        (
            "use std::list::{Cons, Nil}\nfn spin() -> Int { while false {}; 1 }\ntotal fn go() -> Int { var n = 0; for f in Cons(spin, Nil) { n += f() }; n }\n",
            SeedKind::While,
        ),
        (
            "total fn go(d: Dict[String, () -> Int]) -> Int { var n = 0; for (k, f) in d { n += f() }; n }\n",
            SeedKind::WrittenFn,
        ),
        (
            "total fn go(d: SortedDict[String, () -> Int]) -> Int { var n = 0; for (k, f) in d { n += f() }; n }\n",
            SeedKind::WrittenFn,
        ),
        (
            "total fn go(s: Set[() -> Int]) -> Int { var n = 0; for f in s { n += f() }; n }\n",
            SeedKind::WrittenFn,
        ),
        (
            "use std::list::{List, Cons, Nil}\nfn spin() -> Int { while false {}; 1 }\nfn run_all(xs: List[a], g: (a) -> Int ! e) -> Int ! e { var n = 0; for x in xs { n += g(x) }; n }\ntotal fn go() -> Int { run_all(Cons(spin, Nil), fn(f) { f() }) }\n",
            SeedKind::While,
        ),
    ] {
        assert_objection(src, &["go"], Some(seed));
    }
    for src in [
        "total fn go(xs: list::List[total () -> Int]) -> Int { var n = 0; for f in xs { n += f() }; n }\n",
        "use std::list::{Cons, Nil}\ntotal fn ok() -> Int { 1 }\ntotal fn go() -> Int { var n = 0; for f in Cons(ok, Nil) { n += f() }; n }\n",
        "total fn go(d: Dict[String, total () -> Int]) -> Int { var n = 0; for (k, f) in d { n += f() }; n }\n",
        "total fn go(d: SortedDict[String, total () -> Int]) -> Int { var n = 0; for (k, f) in d { n += f() }; n }\n",
        "total fn go(s: Set[total () -> Int]) -> Int { var n = 0; for f in s { n += f() }; n }\n",
        "use std::list::{List, Cons, Nil}\ntotal fn ok() -> Int { 1 }\nfn run_all(xs: List[a], g: (a) -> Int ! e) -> Int ! e { var n = 0; for x in xs { n += g(x) }; n }\ntotal fn go() -> Int { run_all(Cons(ok, Nil), fn(f) { f() }) }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {:?}", s);
    }
}

#[test]
fn for_over_own_iterator_and_iterable_bound_seeds_for_loop() {
    let down = "\
struct Down { at: Int }
impl Iterator[Down] {
  type Item = Int
  fn next(u) { if u.at <= 0 { None } else { Some((u.at, Down { at: u.at - 1 })) } }
}
impl Iterable[Down] {
  type Item = Int
  type Iter = Down
  fn iter(u) { u }
}
";
    let empty = "\
type C = C(Int)
impl Iterator[C] { type Item = Int
  fn next(u) { None } }
impl Iterable[C] { type Item = Int
  type Iter = C
  fn iter(u) { u } }
";

    assert_objection(
        &format!("{down}total fn sum(u: Down) -> Int {{ var s = 0; for x in u {{ s += x }}; s }}\n"),
        &["sum"],
        Some(SeedKind::ForLoop),
    );
    assert_objection(
        &format!("{empty}total fn t() -> Int {{ var n = 0; for x in C(1) {{ n += x }}; n }}\n"),
        &["t"],
        Some(SeedKind::ForLoop),
    );
    assert_objection(
        &format!(
            "{down}fn sum(u: Down) -> Int {{ var s = 0; for x in u {{ s += x }}; s }}\ntotal fn go(u: Down) -> Int {{ sum(u) }}\n"
        ),
        &["go"],
        Some(SeedKind::ForLoop),
    );
    assert_objection(
        &format!(
            "{down}effect Ask {{ ctl ask() -> Int }}\nfn go(u: Down) -> Int {{ handle {{ for x in u {{ }}; ask() }} {{ ask() => {{ total fn t() -> Int {{ resume(1) }}; t() }} }} }}\n"
        ),
        &["t"],
        Some(SeedKind::ForLoop),
    );
    assert_objection(
        &format!(
            "{down}effect Ask {{ ctl ask() -> Int }}\nfn go(u: Down) -> Int {{ handle {{ ask() }} {{ ask() => {{ total fn t() -> Int {{ resume(1) }}; t() }}, return(x) => {{ for y in u {{ }}; x }} }} }}\n"
        ),
        &["t"],
        Some(SeedKind::ForLoop),
    );
    assert_objection(
        &format!(
            "{down}fn go(u: Down) -> Int {{ assert {{ for x in u {{ }}; true }}; 1 }}\n"
        ),
        &["<assert>"],
        Some(SeedKind::ForLoop),
    );
    assert_objection(
        "total fn sum(xs: t) -> Int where Iterable[t] { var n = 0; for x in xs { n += 1 }; n }\n",
        &["sum"],
        Some(SeedKind::ForLoop),
    );
    assert_objection(
        "fn walk(xs: t) -> Int where Iterable[t] { var n = 0; for x in xs { n += 1 }; n }\ntotal fn go(xs: Array[Int]) -> Int { walk(xs) }\n",
        &["go"],
        Some(SeedKind::ForLoop),
    );
    assert_objection(
        "struct C { x: Int }\nstruct I { x: Int }\ntotal fn go(u: C) -> Int where Iterable[C, Item = Int, Iter = I], Iterator[I, Item = Int] { for x in u { }; 1 }\n",
        &["go"],
        Some(SeedKind::ForLoop),
    );
    assert_objection(
        "struct C { x: Int }\nstruct I { x: Int }\nfn walk_c(u: C) -> Int where Iterable[C, Item = Int, Iter = I], Iterator[I, Item = Int] { for x in u { }; 1 }\ntotal fn go(u: C) -> Int where Iterable[C, Item = Int, Iter = I], Iterator[I, Item = Int] { walk_c(u) }\n",
        &["go"],
        Some(SeedKind::ForLoop),
    );
    assert_objection(
        "struct C[a] { x: a }\ntotal fn go(u: C[a]) -> Int where Iterable[C[a], Item = Int] { for x in u { }; 1 }\n",
        &["go"],
        Some(SeedKind::ForLoop),
    );

    for src in [
        format!("{down}fn sum(u: Down) -> Int {{ var s = 0; for x in u {{ s += x }}; s }}\n"),
        format!("{empty}fn u() -> Int {{ var n = 0; for x in C(1) {{ n += x }}; n }}\n"),
        format!("{down}total fn lazy(u: Down) -> Int {{ let f = fn() {{ for x in u {{ }} }}; 1 }}\n"),
        "fn walk(xs: t) -> Int where Iterable[t] { var n = 0; for x in xs { n += 1 }; n }\n".to_string(),
        "struct C { x: Int }\nstruct I { x: Int }\nfn go(u: C) -> Int where Iterable[C, Item = Int, Iter = I], Iterator[I, Item = Int] { for x in u { }; 1 }\n".to_string(),
        "struct C { x: Int }\nfn go(u: C) -> Int where Iterable[C, Item = Int] { for x in u { }; 1 }\n".to_string(),
        "struct C[a] { x: a }\nfn go(u: C[a]) -> Int where Iterable[C[a], Item = Int] { for x in u { }; 1 }\n".to_string(),
    ] {
        let (_, s) = check_labels_off(&src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {:?}", s);
    }
}

#[test]
fn for_over_own_iterator_binds_item_from_next_and_checks_trait_goals() {
    let wrapped_bad = "\
fn take(f: total () -> Int) -> Int { f() }
struct Work { f: () -> Int }
struct BadIter { done: Bool }
impl Iterator[BadIter] {
  type Item = Work
  fn next(u) {
    if u.done { None } else { Some((Work { f: fn() { while false {}; 1 } }, BadIter { done: true })) }
  }
}
impl Iterable[BadIter] {
  type Item = Work
  type Iter = BadIter
  fn iter(u) { u }
}
fn caller(u: BadIter) -> Int { var n = 0; for w in u { n += take(w.f) }; n }
";
    assert_objection(wrapped_bad, &["caller"], Some(SeedKind::WrittenFn));

    let wrapped_good = "\
fn take(f: total () -> Int) -> Int { f() }
struct GoodWork { f: total () -> Int }
struct GoodIter { done: Bool }
impl Iterator[GoodIter] {
  type Item = GoodWork
  fn next(u) {
    if u.done { None } else { Some((GoodWork { f: fn() { 1 } }, GoodIter { done: true })) }
  }
}
impl Iterable[GoodIter] {
  type Item = GoodWork
  type Iter = GoodIter
  fn iter(u) { u }
}
fn caller(u: GoodIter) -> Int { var n = 0; for w in u { n += take(w.f) }; n }
";
    let (_, s_good) = check_labels_off(wrapped_good);
    assert!(s_good.is_accepted(), "expected accepted, got {:?}", s_good);

    let pair_item = "\
struct Pairs { done: Bool }
impl Iterator[Pairs] {
  type Item = (Int, Int)
  fn next(u) { if u.done { None } else { Some(((1, 2), Pairs { done: true })) } }
}
impl Iterable[Pairs] {
  type Item = (Int, Int)
  type Iter = Pairs
  fn iter(u) { u }
}
fn sum_first(u: Pairs) -> Int { var n = 0; for p in u { n += p.0 }; n }
";
    let (_, s_pair) = check_labels_off(pair_item);
    assert!(s_pair.is_accepted(), "expected accepted, got {:?}", s_pair);

    // Direct function types in `Item` or in the iterated type's head link with
    // their `Iterable`/`Iterator` impl heads and associated types.
    let head_fn = "\
struct Boxed[a] { val: a, done: Bool }
impl Iterator[Boxed[a]] {
  type Item = Int
  fn next(u) { None }
}
impl Iterable[Boxed[a]] {
  type Item = Int
  type Iter = Boxed[a]
  fn iter(u) { u }
}
fn go() -> Int { for x in (Boxed { val: fn() { 1 }, done: true }) { }; 1 }
";
    let direct_fn_item = "\
fn take(f: total () -> Int) -> Int { f() }
struct FnIter { done: Bool }
impl Iterator[FnIter] {
  type Item = () -> Int
  fn next(u) {
    if u.done { None } else { Some((fn() { while false {}; 1 }, FnIter { done: true })) }
  }
}
impl Iterable[FnIter] {
  type Item = () -> Int
  type Iter = FnIter
  fn iter(u) { u }
}
fn caller(u: FnIter) -> Int { var n = 0; for f in u { n += take(f) }; n }
";
    let direct_total_item = "\
fn take(f: total () -> Int) -> Int { f() }
struct TotalFnIter { done: Bool }
impl Iterator[TotalFnIter] {
  type Item = total () -> Int
  fn next(u) {
    if u.done { None } else { Some((fn() { 1 }, TotalFnIter { done: true })) }
  }
}
impl Iterable[TotalFnIter] {
  type Item = total () -> Int
  type Iter = TotalFnIter
  fn iter(u) { u }
}
fn caller(u: TotalFnIter) -> Int { var n = 0; for f in u { n += take(f) }; n }
";
    assert!(check_labels_off(head_fn).1.is_accepted(), "expected accepted for:\n{head_fn}");
    assert_objection(direct_fn_item, &["caller"], Some(SeedKind::WrittenFn));
    assert!(
        check_labels_off(direct_total_item).1.is_accepted(),
        "expected accepted for:\n{direct_total_item}"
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
fn dict_keys_with_derived_or_written_order_at_function_types() {
    let derived_cases = [
        "\
fn spin() -> Int { while false {}; 1 }
type Ph[a] = Ph(Int) derive(Eq, Ord)
fn tag(f: a) -> Ph[a] { Ph(1) }
fn go(d: Dict[Ph[total () -> Int], Int]) -> Dict[Ph[total () -> Int], Int] { var m = d; m[tag(spin)] = 2; m }
",
        "\
type Ph[a] = Ph(Int) derive(Eq, Ord)
fn tag(f: a) -> Ph[a] { Ph(1) }
fn go() -> Dict[Ph[total () -> Int], Int] { [tag(fn() { 1 }): 2] }
",
        "\
type Ph[a] = Ph(Int) derive(Eq, Ord)
fn go() -> Dict[Ph[total () -> Int], Int] { [:] }
",
        "\
fn spin() -> Int { while false {}; 1 }
type Ph[a] = Ph(Int) derive(Eq, Ord)
fn tag(f: a) -> Ph[a] { Ph(1) }
fn go(d: Dict[Ph[total () -> Int], Int]) -> (Int, Dict[Ph[total () -> Int], Int]) {
  let n = d[tag(spin)]
  (n, d)
}
",
    ];
    assert_objection(derived_cases[0], &["go"], Some(SeedKind::While));
    assert_accepted(derived_cases[1]);
    assert_accepted(derived_cases[2]);
    assert_objection(derived_cases[3], &["go"], Some(SeedKind::While));
    let written = "\
fn spin() -> Int { while false {}; 1 }
type Ph[a] = Ph(Int)
impl Ord[Ph[a]] { fn cmp(x, y) { Equal } }
fn tag(f: a) -> Ph[a] { Ph(1) }
";
    for body in [
        "fn go(d: Dict[Ph[total () -> Int], Int]) -> Dict[Ph[total () -> Int], Int] { var m = d; m[tag(spin)] = 2; m }\n",
        "fn go(d: Dict[Ph[total () -> Int], Int]) -> (Int, Dict[Ph[total () -> Int], Int]) { let n = d[tag(spin)]; (n, d) }\n",
    ] {
        assert_objection(&format!("{written}{body}"), &["go"], Some(SeedKind::While));
    }
    for body in [
        "fn go(d: Dict[Ph[total () -> Int], Int]) -> Dict[Ph[total () -> Int], Int] { var m = d; m[tag(fn() { 1 })] = 2; m }\n",
        "fn go() -> Dict[Ph[total () -> Int], Int] { [tag(fn() { 1 }): 2] }\n",
        "fn go() -> Dict[Ph[total () -> Int], Int] { [:] }\n",
        "fn go(d: Dict[Ph[total () -> Int], Int]) -> (Int, Dict[Ph[total () -> Int], Int]) { let n = d[tag(fn() { 1 })]; (n, d) }\n",
    ] {
        let src = format!("{written}{body}");
        assert!(check_labels_off(&src).1.is_accepted(), "expected accepted for:\n{src}");
    }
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
fn ad_gradients_and_device_compile_run_target_when_result_is_called() {
    for src in [
        "fn go() { let g = ad::grad(fn(x: Float) { x }); let _ = g(1.0) }\n",
        "total fn sq(x: Tensor[Float, Fin[2]]) -> Float { x[0] * x[0] }\ntotal fn t(x: Tensor[Float, Fin[2]]) -> Tensor[Float, Fin[2]] { ad::grad(sq)(x) }\n",
        "fn loss(x: Tensor[Float, Fin[2]]) -> Float { while false {}; 1.0 }\ntotal fn t(x: Tensor[Float, Fin[2]]) -> Int { let g = ad::grad(loss); 1 }\n",
        "fn loss(x: Tensor[Float, Fin[2]]) -> Float { while false {}; 1.0 }\nfn u(x: Tensor[Float, Fin[2]]) -> Tensor[Float, Fin[2]] { ad::grad(loss)(x) }\n",
        "total fn sq(x: Tensor[Float, Fin[2]]) -> Float { x[0] * x[0] }\ntotal fn t(x: Tensor[Float, Fin[2]]) -> Float { let (l, _) = ad::value_and_grad(sq)(x); l }\n",
        "fn loss(x: Tensor[Float, Fin[2]]) -> Float { while false {}; 1.0 }\ntotal fn sq(x: Tensor[Float, Fin[2]]) -> Float { x[0] * x[0] }\ntotal fn t(x: Tensor[Float, Fin[2]]) -> Tensor[Float, Fin[2]] { let g = ad::grad; let _ = g(loss); g(sq)(x) }\n",
        "@kernel\ntotal fn step(x: Tensor[Float, Fin[2]]) -> Tensor[Float, Fin[2]] { x }\ntotal fn t(x: Tensor[Float, Fin[2]]) -> Tensor[Float, Fin[2]] ! {DeviceOpen, Throw[DeviceError]} {\n  with gpu <- device::open(\"reference\")\n  let _ = device::info(gpu)\n  let k = device::compile(gpu, step)\n  let dx = device::to_device(gpu, x)\n  let dy = k(dx)\n  device::sync(gpu)\n  device::to_host(gpu, dy)\n}\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {:?}", s);
    }

    for (src, owners) in [
        (
            "fn loss(x: Tensor[Float, Fin[2]]) -> Float { while false {}; 1.0 }\ntotal fn t(x: Tensor[Float, Fin[2]]) -> Tensor[Float, Fin[2]] { ad::grad(loss)(x) }\n",
            &["t"][..],
        ),
        (
            "fn loss(x: Tensor[Float, Fin[2]]) -> Float { while false {}; 1.0 }\ntotal fn t(x: Tensor[Float, Fin[2]]) -> Float { let (l, _) = ad::value_and_grad(loss)(x); l }\n",
            &["t"][..],
        ),
        (
            "fn loss(x: Tensor[Float, Fin[2]]) -> Float { while false {}; 1.0 }\ntotal fn t(k, x: Tensor[Float, Fin[2]]) { let y: Tensor[Float, Fin[2]] = ad::grad(k)(x); y }\ntotal fn g(x: Tensor[Float, Fin[2]]) -> Tensor[Float, Fin[2]] { t(loss, x) }\n",
            &["g"][..],
        ),
        (
            "fn loss(x: Tensor[Float, Fin[2]]) -> Float { while false {}; 1.0 }\nfn need(k: total (Tensor[Float, Fin[2]]) -> Tensor[Float, Fin[2]]) -> Int { 1 }\nfn u() -> Int { need(ad::grad(loss)) }\n",
            &["u"][..],
        ),
        (
            "fn spin() -> Int { while false {}; 1 }\ntotal fn t(x: Tensor[Float, Fin[2]]) -> Tensor[Float, Fin[2]] { ad::grad(fn(y: Tensor[Float, Fin[2]]) { let _ = spin(); y[0] })(x) }\n",
            &["t"][..],
        ),
    ] {
        assert_objection(src, owners, Some(SeedKind::While));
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
        } else if callback_builtin(bf).is_some() {
            assert_eq!(kind, Some("callback_builtin"), "{name}");
        } else {
            assert_eq!(kind, None, "{name}: {kind:?}");
        }
    }
}

#[test]
fn callback_builtins_run_in_call_and_respect_handed_in() {
    for src in [
        "total fn t(xs: Array[Float]) -> Int { tensor::sized(xs, fn(x) { 1 }) }\n",
        "total fn t(x: Tensor[Float, Fin[4]]) -> Int { with y <- tensor::window(x, 0, 2); 1 }\n",
        "total fn t(p: String) -> Int ! {FS, Throw[IoError]} { fs::open_read_dir(p, fn(d) { 1 }) }\n",
        "total fn t(p: String) -> Int ! {FS, Throw[IoError]} { fs::open_write_dir(p, fn(d) { 1 }) }\n",
        "total fn sq(x: Tensor[Float, Fin[2]]) -> Float { x[0] * x[0] }\ntotal fn t(x: Tensor[Float, Fin[2]]) -> Float { let (l, _) = ad::jvp(sq, x, x); l }\n",
        "total fn sq(x: Tensor[Float, Fin[2]]) -> Float { x[0] * x[0] }\ntotal fn t(x: Tensor[Float, Fin[2]]) -> Float { let (l, _) = ad::vjp(sq, x, 1.0); l }\n",
        "total fn t(xs: Array[Float], k: () -> Int ! e) -> Int ! e { tensor::sized(xs, fn(x) { k() }) }\ntotal fn g() -> Int { t([1.0], fn() { 1 }) }\n",
        "total fn t() -> Int ! {DeviceOpen, Throw[DeviceError]} { device::open(\"reference\", fn(g) { 1 }) }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {:?}", s);
    }

    for (src, owners) in [
        (
            "fn spin() -> Int { while false {}; 1 }\ntotal fn t(xs: Array[Float]) -> Int { tensor::sized(xs, fn(x) { spin() }) }\n",
            &["t"][..],
        ),
        (
            "fn spin() -> Int { while false {}; 1 }\ntotal fn t(x: Tensor[Float, Fin[4]]) -> Int { with y <- tensor::window(x, 0, 2); spin() }\n",
            &["t"][..],
        ),
        (
            "fn spin() -> Int { while false {}; 1 }\ntotal fn t(p: String) -> Int ! {FS, Throw[IoError]} { fs::open_read_dir(p, fn(d) { spin() }) }\n",
            &["t"][..],
        ),
        (
            "fn spin() -> Int { while false {}; 1 }\ntotal fn t(p: String) -> Int ! {FS, Throw[IoError]} { fs::open_write_dir(p, fn(d) { spin() }) }\n",
            &["t"][..],
        ),
        (
            "fn loss(x: Tensor[Float, Fin[2]]) -> Float { while false {}; 1.0 }\ntotal fn t(x: Tensor[Float, Fin[2]]) -> Float { let (l, _) = ad::jvp(loss, x, x); l }\n",
            &["t"][..],
        ),
        (
            "fn loss(x: Tensor[Float, Fin[2]]) -> Float { while false {}; 1.0 }\ntotal fn t(x: Tensor[Float, Fin[2]]) -> Float { let (l, _) = ad::vjp(loss, x, 1.0); l }\n",
            &["t"][..],
        ),
        (
            "fn spin() -> Int { while false {}; 1 }\nfn cb(x: Tensor[Float, k]) -> Int { spin() }\ntotal fn t(xs: Array[Float]) -> Int { tensor::sized(xs, fn(x) { cb(x) }) }\n",
            &["t"][..],
        ),
        (
            "fn spin() -> Int { while false {}; 1 }\ntotal fn t(xs: Array[Float], k: () -> Int ! e) -> Int ! e { tensor::sized(xs, fn(x) { k() }) }\ntotal fn g() -> Int { t([1.0], spin) }\n",
            &["g"][..],
        ),
        (
            "fn spin() -> Int { while false {}; 1 }\ntotal fn t() -> Int ! {DeviceOpen, Throw[DeviceError]} { device::open(\"reference\", fn(g) { spin() }) }\n",
            &["t"][..],
        ),
    ] {
        assert_objection(src, owners, Some(SeedKind::While));
    }
}

#[test]
fn callback_builtins_propagate_returned_values_and_effect_labels() {
    for src in [
        "fn spin() -> Int { while false {}; 1 }\ntotal fn t(xs: Array[Float]) -> Int { let f = tensor::sized(xs, fn(x) { spin }); 1 }\n",
        "total fn t(xs: Array[Float]) -> Int { match attempt(fn() { tensor::sized(xs, fn(x) { throw(fn() { 2 }); 1 }) }) { Ok(x) => x, Err(g) => g() } }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {:?}", s);
    }

    for (src, owners) in [
        (
            "fn spin() -> Int { while false {}; 1 }\ntotal fn t(xs: Array[Float]) -> Int { let f = tensor::sized(xs, fn(x) { spin }); f() }\n",
            &["t"][..],
        ),
        (
            "fn spin() -> Int { while false {}; 1 }\nfn u(xs: Array[Float]) -> Int { let f: total () -> Int = tensor::refine_shape(xs, (1, 2), fn(x) { spin }); f() }\n",
            &["u"][..],
        ),
        (
            "fn spin() -> Int { while false {}; 1 }\ntotal fn t(xs: Array[Float]) -> Int { match attempt(fn() { tensor::sized(xs, fn(x) { throw(spin); 1 }) }) { Ok(x) => x, Err(g) => g() } }\n",
            &["t"][..],
        ),
    ] {
        assert_objection(src, owners, Some(SeedKind::While));
    }
}

#[test]
fn stop_gradient_preserves_qualifier_and_all_five_modules_are_covered() {
    let ok = "total fn t(x: Float) -> Float { ad::stop_gradient(x) }\n";
    let (_, s_ok) = check_labels_off(ok);
    assert!(s_ok.is_accepted(), "expected accepted, got {:?}", s_ok);

    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntotal fn t(x: Float) -> Float { ad::stop_gradient(to_float(spin())) }\n",
        &["t"],
        Some(SeedKind::While),
    );
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntotal fn t() -> Int { ad::stop_gradient(spin)() }\n",
        &["t"],
        Some(SeedKind::While),
    );

    let (checked, _) = check_labels_off("fn main() -> Int { 0 }\n");
    let (r, t) = (&checked.resolved, &checked.typed);
    for bf in &r.builtins {
        if matches!(bf.module, Some("ad" | "device" | "ffi" | "fs" | "tensor")) {
            let in_table = callback_builtin(bf).is_some();
            let has_decl = build_builtin_summary(r, t, bf.id, 1).is_ok();
            assert!(
                in_table ^ has_decl,
                "{}::{}: expected exactly one of callback table or ordinary summary",
                bf.module.unwrap_or(""),
                bf.name
            );
        }
    }

    let plain_fn = Ty::Fn(vec![Ty::int()], Box::new(Ty::int()), Box::new(Ty::RowEmpty));
    let cb_fn = Ty::Fn(vec![plain_fn.clone()], Box::new(Ty::int()), Box::new(Ty::RowEmpty));
    for module in ["ad", "device", "ffi", "fs"] {
        let synthetic = BuiltinFn {
            id: BuiltinId(0),
            name: "unlisted",
            module: Some(module),
            sig: "(Int) -> Int",
            bounds: &[],
            doc: "",
        };
        assert_eq!(callback_builtin(&synthetic), None);
        assert!(requires_callback_entry(&synthetic, &plain_fn));
    }
    let synthetic_tensor_cb = BuiltinFn {
        id: BuiltinId(0),
        name: "unlisted_cb",
        module: Some("tensor"),
        sig: "((Int) -> Int) -> Int",
        bounds: &[],
        doc: "",
    };
    assert_eq!(callback_builtin(&synthetic_tensor_cb), None);
    assert!(requires_callback_entry(&synthetic_tensor_cb, &cb_fn));
}

#[test]
fn callback_builtins_report_function_in_unlinked_position() {
    for src in [
        "fn spin() -> Int { while false {}; 1 }\ntotal fn t() -> Int { tensor::sized([spin], fn(x) { var n = 0; for f in tensor::to_array(x) { n = n + f() }; n }) }\n",
        "fn spin() -> Int { while false {}; 1 }\ntotal fn t(q: a) -> Float { let (a, _) = ad::jvp(fn(p) { let (x, k) = p; let _ = k(); x }, (1.0, spin), (1.0, spin)); a }\n",
        "fn spin() -> Int { while false {}; 1 }\ntotal fn t(q: a) -> Float { let (x, _) = ad::grad(fn(p) { let (x, k) = p; let _ = k(); x })((1.0, spin)); x }\n",
        "fn spin() -> Int { while false {}; 1 }\ntotal fn t() -> Int ! {DeviceOpen, Throw[DeviceError]} {\n  with gpu <- device::open(\"reference\")\n  let x: Tensor[() -> Int, Fin[1]] = tensor::from_array([spin])\n  let d = device::to_device(gpu, x)\n  let y = device::to_host(gpu, d)\n  var n = 0\n  for f in tensor::to_array(y) { n = n + f() }\n  n\n}\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(
            s.unsupported.iter().any(|u| u.kind == "callback_builtin_shape"),
            "expected callback_builtin_shape for:\n{src}\ngot {:?}",
            s
        );
    }

    for src in [
        "total fn t() -> Int { tensor::sized([1.0], fn(x) { len(tensor::to_array(x)) }) }\n",
        "total fn t(q: a) -> Float { let (a, _) = ad::jvp(fn(p: (Float, Float)) { let (x, _) = p; x }, (1.0, 2.0), (1.0, 2.0)); a }\n",
        "total fn t(q: a) -> Float { let (x, _) = ad::grad(fn(p: (Float, Float)) { let (x, _) = p; x })((1.0, 2.0)); x }\n",
        "total fn t() -> Int ! {DeviceOpen, Throw[DeviceError]} {\n  with gpu <- device::open(\"reference\")\n  let x: Tensor[Float, Fin[1]] = tensor::from_array([1.0])\n  let d = device::to_device(gpu, x)\n  let y = device::to_host(gpu, d)\n  len(tensor::to_array(y))\n}\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {:?}", s);
    }
}

/// Pins the compiler refusals that allow `RunFirstInCall` and `RunInResult` in
/// `instantiate_callback_builtin` to leave the callback's effect row unlinked.
#[test]
fn a_differentiated_or_compiled_function_that_performs_is_refused_by_the_compiler() {
    let cases = [
        (
            "ad::grad outer effect",
            "E_AD_OUTER_EFFECT",
            "\
effect Give { multi give(k: () -> Int) -> Int }
fn loss(x: Float) -> Float ! Give {
  let _ = give(fn() { 1 })
  x * x
}
fn main() -> Int {
  handle {
    let _ = ad::grad(loss)(2.0)
    0
  } {
    give(f) => { let _ = f(); resume(1) }
  }
}
",
        ),
        (
            "ad::vjp outer effect",
            "E_AD_OUTER_EFFECT",
            "\
effect Give { multi give(k: () -> Int) -> Int }
fn loss(x: Float) -> Float ! Give {
  let _ = give(fn() { 1 })
  x * x
}
fn main() -> Int {
  handle {
    let _ = ad::vjp(loss, 2.0, 1.0)
    0
  } {
    give(f) => { let _ = f(); resume(1) }
  }
}
",
        ),
        (
            "ad::jvp outer effect",
            "E_AD_OUTER_EFFECT",
            "\
effect Give { multi give(k: () -> Int) -> Int }
fn loss(x: Float) -> Float ! Give {
  let _ = give(fn() { 1 })
  x * x
}
fn main() -> Int {
  handle {
    let _ = ad::jvp(loss, 2.0, 1.0)
    0
  } {
    give(f) => { let _ = f(); resume(1) }
  }
}
",
        ),
        (
            "ad::grad function parameter",
            "E_AD_UNSUPPORTED",
            "\
fn call_pair(p: (Float, () -> Int)) -> Float {
  let (x, k) = p
  let _ = k()
  x * x
}
fn main() -> Int {
  let _ = ad::grad(call_pair)((2.0, fn() { 1 }))
  0
}
",
        ),
        (
            "device::compile kernel with effect",
            "E_KERNEL_NOT_PURE",
            "\
effect Give { multi give(k: () -> Int) -> Int }
@kernel
total fn step(x: Tensor[Float, Fin[2]]) -> Tensor[Float, Fin[2]] ! Give {
  let _ = give(fn() { 1 })
  x
}
fn main() -> Int ! {DeviceOpen, Throw[DeviceError]} {
  handle {
    with gpu <- device::open(\"reference\")
    let k = device::compile(gpu, step)
    let x: Tensor[Float, Fin[2]] = tensor::ones()
    let _ = device::to_host(gpu, k(device::to_device(gpu, x)))
    0
  } {
    give(f) => { let _ = f(); resume(1) }
  }
}
",
        ),
        (
            "device::compile non-kernel function",
            "E_DEVICE_KERNEL_VALUE",
            "\
effect Give { multi give(k: () -> Int) -> Int }
total fn step(x: Tensor[Float, Fin[2]]) -> Tensor[Float, Fin[2]] ! Give {
  let _ = give(fn() { 1 })
  x
}
fn main() -> Int ! {DeviceOpen, Throw[DeviceError]} {
  handle {
    with gpu <- device::open(\"reference\")
    let k = device::compile(gpu, step)
    let x: Tensor[Float, Fin[2]] = tensor::ones()
    let _ = device::to_host(gpu, k(device::to_device(gpu, x)))
    0
  } {
    give(f) => { let _ = f(); resume(1) }
  }
}
",
        ),
        (
            "device::compile gradient with outer effect",
            "E_AD_OUTER_EFFECT",
            "\
effect Give { multi give(k: () -> Int) -> Int }
total fn loss(x: Tensor[Float, Fin[2]]) -> Float ! Give {
  let _ = give(fn() { 1 })
  x[0] * x[0]
}
fn main() -> Int ! {DeviceOpen, Throw[DeviceError]} {
  handle {
    with gpu <- device::open(\"reference\")
    let k = device::compile(gpu, ad::grad(loss))
    let x: Tensor[Float, Fin[2]] = tensor::ones()
    let _ = device::to_host(gpu, k(device::to_device(gpu, x)))
    0
  } {
    give(f) => { let _ = f(); resume(1) }
  }
}
",
        ),
    ];

    for (label, want_code, src) in cases {
        let mut checked = ker::driver::check_str("t.ker", src);
        ker::driver::check_backend(&mut checked);
        let codes: Vec<&str> = checked.errors().map(|d| d.code.as_str()).collect();
        assert!(
            codes.contains(&want_code),
            "{label}: expected compiler refusal `{want_code}`, got {codes:?}; \
             if the compiler accepts this form, link the callback's effect row in \
             the RunFirstInCall and RunInResult arms of instantiate_callback_builtin \
             as RunLastInCall does"
        );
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
    let mut ctx = QualCtx { r, t, gen_map: &gen_map, must_finish, source, span: ker::span::Span::DUMMY, line: 1, decl_args: Some(&empty_decl_args), from_two_decls: false };
    for ty in [&unnamed, &open_record] {
        let kind = qualify_ty(ty, None, &mut ctx, &mut g).err().map(|u| u.kind);
        assert_eq!(kind, Some("decl_type_var_unnamed"), "{ty:?}");
    }
    // Inside a body the same variable is one nothing constrained: plain data.
    ctx.decl_args = None;
    assert!(matches!(qualify_ty(&unnamed, None, &mut ctx, &mut g), Ok(QTy::Plain)));
    assert!(qualify_ty(&open_record, None, &mut ctx, &mut g).is_ok());
}

struct ExternTemp(std::path::PathBuf);

impl ExternTemp {
    fn new(tag: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let base = std::env::temp_dir().canonicalize().unwrap_or_else(|_| std::env::temp_dir());
        let p = base.join(format!(
            "ker-term-ext-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Self(p.canonicalize().unwrap())
    }

    fn write(&self, rel: &str, text: &str) {
        let p = self.0.join(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(&p, text).unwrap();
    }

    fn path(&self, rel: &str) -> std::path::PathBuf {
        self.0.join(rel)
    }

    fn write_native_pkg(&self, name: &str, lib: &str, header: &str, c_src: &str) {
        self.write(
            &format!("{name}/ker.toml"),
            &format!(
                "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[native]\nc_sources = [\"csrc/x.c\"]\nheaders = [\"csrc/x.h\"]\n"
            ),
        );
        self.write(&format!("{name}/csrc/x.h"), header);
        self.write(&format!("{name}/csrc/x.c"), c_src);
        self.write(&format!("{name}/src/lib.ker"), lib);
    }

    fn certify(&self, pkg: &str, records: &[(&str, &str, &str, bool)]) {
        use ker::pkg::lock::{resolve_workspace, ResolveOptions};
        let resolved = resolve_workspace(&self.path(pkg), &ResolveOptions::default()).unwrap();
        let native = resolved.packages[pkg].native_digest.clone().unwrap();
        let mut trust = String::new();
        for &(wrapper, symbol, wrapper_src, thread_safe) in records {
            let source = ker::pkg::digest_of(wrapper_src.as_bytes());
            trust.push_str(&format!(
                "trusted pure {wrapper} {{\n  symbol = \"{symbol}\"\n  foreign_lib_digest = \"{native}\"\n  source_digest = \"{source}\"\n  reviewer = \"tester\"\n  note = \"certified\"\n{}}}\n",
                if thread_safe { "  thread_safe = true\n" } else { "" }
            ));
        }
        self.write(&format!("{pkg}/trust.ker"), &trust);
    }

    fn check_pkg_labels_off(&self, pkg: &str) -> (Checked, CheckResult) {
        use ker::pkg::kiface::BuildCoordinator;
        let mut coord = BuildCoordinator::new(&self.path("target"));
        coord.root_mode.labels_off = true;
        let (_, checked, _) = coord.check_root(&self.path(pkg)).unwrap();
        assert!(checked.ok(), "expected labels-off package check to succeed:\n{}", checked.render());
        let res = termination::check(&checked.resolved, &checked.typed, &checked.sources, true);
        (checked, res)
    }
}

impl Drop for ExternTemp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn extern_fn_direct_call_and_plain_forwarding_object_in_total_fn() {
    let t = ExternTemp::new("direct");
    let h = "#include <stdint.h>\nint64_t ext_step(int64_t x);\n";
    let c = "#include \"x.h\"\nint64_t ext_step(int64_t x) { return x + 1; }\n";

    // A `total fn` calling an extern directly objects with `ExternFn` at the extern's line.
    let direct_lib = "\
pub extern \"C\" {
  fn ext_step(x: Int) -> Int ! Foreign
}

total fn bad(x: Int) -> Int ! Foreign {
  ext_step(x)
}
";
    t.write_native_pkg("p_direct", direct_lib, h, c);
    let (_, s) = t.check_pkg_labels_off("p_direct");
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["bad"]);
    assert_eq!(s.objections[0].owner_line, 5);
    assert_eq!(s.objections[0].seed.kind, SeedKind::ExternFn);
    assert_eq!(s.objections[0].seed_line, 2);

    // A plain `fn` calling the extern is accepted on its own.
    let plain_lib = "\
extern \"C\" {
  fn ext_step(x: Int) -> Int ! Foreign
}

fn via_plain(x: Int) {
  ext_step(x)
}
";
    t.write_native_pkg("p_plain", plain_lib, h, c);
    let (_, s_plain) = t.check_pkg_labels_off("p_plain");
    assert!(s_plain.is_accepted(), "expected plain caller accepted, got {:?}", s_plain);

    // A `total fn` calling that plain `fn` objects with `ExternFn`.
    let indirect_lib = "\
extern \"C\" {
  fn ext_step(x: Int) -> Int ! Foreign
}

fn via_plain(x: Int) {
  ext_step(x)
}

total fn bad_indirect(x: Int) -> Int ! Foreign {
  via_plain(x)
}
";
    t.write_native_pkg("p_indirect", indirect_lib, h, c);
    let (_, s_ind) = t.check_pkg_labels_off("p_indirect");
    assert!(s_ind.unsupported.is_empty(), "unexpected unsupported: {:?}", s_ind.unsupported);
    assert_eq!(owner_names(&s_ind), vec!["bad_indirect"]);
    assert_eq!(s_ind.objections[0].seed.kind, SeedKind::ExternFn);
    assert_eq!(s_ind.objections[0].seed_line, 2);
}

#[test]
fn extern_fn_certified_wrapper_is_accepted_and_caller_total_fn_is_accepted() {
    let t = ExternTemp::new("cert");
    let h = "#include <stdint.h>\nint64_t ext_inc(int64_t x);\n";
    let c = "#include \"x.h\"\nint64_t ext_inc(int64_t x) { return x + 1; }\n";

    let wrap_direct = "pub total fn safe_inc(x: Int) -> Int {\n  ext_inc(x)\n}";
    let wrap_pipe = "pub total fn safe_pipe(x: Int) -> Int {\n  x |> ext_inc\n}";
    let lib = format!(
        "pub extern \"C\" {{\n  fn ext_inc(x: Int) -> Int ! Foreign\n}}\n\n{wrap_direct}\n\n{wrap_pipe}\n\ntotal fn caller(x: Int) -> Int {{\n  safe_inc(x) + safe_pipe(x)\n}}\n"
    );
    t.write_native_pkg("p_cert", &lib, h, c);
    t.certify(
        "p_cert",
        &[("safe_inc", "ext_inc", wrap_direct, true), ("safe_pipe", "ext_inc", wrap_pipe, false)],
    );
    let (_, s) = t.check_pkg_labels_off("p_cert");
    assert!(s.is_accepted(), "expected certified wrapper and total caller accepted, got {:?}", s);

    // Another loop inside a certified wrapper still objects with `While`.
    let wrap_loop = "pub total fn bad_wrap(x: Int) -> Int {\n  while false {}\n  ext_inc(x)\n}";
    let lib_loop = format!(
        "pub extern \"C\" {{\n  fn ext_inc(x: Int) -> Int ! Foreign\n}}\n\n{wrap_loop}\n"
    );
    t.write_native_pkg("p_loop", &lib_loop, h, c);
    t.certify("p_loop", &[("bad_wrap", "ext_inc", wrap_loop, true)]);
    let (_, s_loop) = t.check_pkg_labels_off("p_loop");
    assert!(s_loop.unsupported.is_empty(), "unexpected unsupported: {:?}", s_loop.unsupported);
    assert_eq!(owner_names(&s_loop), vec!["bad_wrap"]);
    assert_eq!(s_loop.objections[0].seed.kind, SeedKind::While);
}

#[test]
fn extern_fn_value_inside_certified_wrapper_keeps_seed() {
    let t = ExternTemp::new("cert-val");
    let h = "#include <stdint.h>\nint64_t ext_inc(int64_t x);\n";
    let c = "#include \"x.h\"\nint64_t ext_inc(int64_t x) { return x + 1; }\n";

    // The direct call `ext_inc(x)` is exempt inside its certified wrapper,
    // while mentioning `ext_inc` as a value (`let g = ext_inc`) keeps the seed.
    let wrap_val = "pub total fn safe(x: Int) -> Int ! Foreign {\n  let g = ext_inc\n  g(ext_inc(x))\n}";
    let lib = format!(
        "pub extern \"C\" {{\n  fn ext_inc(x: Int) -> Int ! Foreign\n}}\n\n{wrap_val}\n"
    );
    t.write_native_pkg("p_cert_val", &lib, h, c);
    t.certify("p_cert_val", &[("safe", "ext_inc", wrap_val, true)]);
    let (_, s) = t.check_pkg_labels_off("p_cert_val");
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["safe"]);
    assert_eq!(s.objections[0].seed.kind, SeedKind::ExternFn);
    assert_eq!(s.objections[0].seed_line, 2);
}

#[test]
fn extern_fn_certified_wrapper_exempts_only_its_certified_callee() {
    let t = ExternTemp::new("cert-callee");
    let h = "#include <stdint.h>\nint64_t ext_inc(int64_t x);\n";
    let c = "#include \"x.h\"\nint64_t ext_inc(int64_t x) { return x + 1; }\n";

    // `safe` is certified for `ext_inc`; calling `helper(x)` where `helper`
    // calls `ext_inc` is not the wrapper's own certified call, so `helper`'s
    // extern seed stays.
    let helper_src = "fn helper(x: Int) {\n  ext_inc(x)\n}";
    let wrap_helper = "pub total fn safe(x: Int) -> Int ! Foreign {\n  ext_inc(helper(x))\n}";
    let lib_helper = format!(
        "pub extern \"C\" {{\n  fn ext_inc(x: Int) -> Int ! Foreign\n}}\n\n{helper_src}\n\n{wrap_helper}\n"
    );
    t.write_native_pkg("p_helper", &lib_helper, h, c);
    let digest_input = format!("{wrap_helper}\n\0ker.trust.helpers/v1\0p_helper::helper\0{helper_src}\0");
    t.certify("p_helper", &[("safe", "ext_inc", &digest_input, true)]);
    let (_, s_helper) = t.check_pkg_labels_off("p_helper");
    assert!(s_helper.unsupported.is_empty(), "unexpected unsupported: {:?}", s_helper.unsupported);
    assert_eq!(owner_names(&s_helper), vec!["safe"]);
    assert_eq!(s_helper.objections[0].seed.kind, SeedKind::ExternFn);
    assert_eq!(s_helper.objections[0].seed_line, 2);
}

#[test]
fn extern_handle_drop_is_accepted_in_total_fn() {
    let t = ExternTemp::new("handle-drop");
    let h = "#include <stdint.h>\nvoid ext_free(void *p);\n";
    let c = "#include \"x.h\"\nvoid ext_free(void *p) { (void)p; }\n";

    let lib = "\
pub extern \"C\" {
  type Handle drop ext_free
}

total fn let_go(h: Handle) -> Int {
  0
}
";
    t.write_native_pkg("p_drop", lib, h, c);
    let (_, s) = t.check_pkg_labels_off("p_drop");
    assert!(s.is_accepted(), "expected total fn dropping a foreign handle to be accepted, got {:?}", s);
}

#[test]
fn extern_fn_as_value_handed_to_total_param_objects() {
    let t = ExternTemp::new("value");
    let h = "#include <stdint.h>\nint64_t ext_zero(void);\n";
    let c = "#include \"x.h\"\nint64_t ext_zero(void) { return 0; }\n";

    let lib = "\
extern \"C\" {
  fn ext_zero() -> Int ! Foreign
}

fn take_total(f: total () -> Int ! Foreign) -> Int ! Foreign {
  f()
}

fn pass_direct() -> Int ! Foreign {
  take_total(ext_zero)
}

fn pass_alias() -> Int ! Foreign {
  let g = ext_zero
  take_total(g)
}
";
    t.write_native_pkg("p_val", lib, h, c);
    let (_, s) = t.check_pkg_labels_off("p_val");
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(owner_names(&s), vec!["pass_direct", "pass_alias"]);
    for o in &s.objections {
        assert_eq!(o.seed.kind, SeedKind::ExternFn);
        assert_eq!(o.seed_line, 2);
    }
}

#[test]
fn extern_fn_out_params_handles_order_and_cross_package_certification() {
    use ker::pkg::lock::{resolve_workspace, ResolveOptions};

    let t = ExternTemp::new("shapes");
    let h = "#include <stddef.h>\n#include <stdint.h>\nint64_t ext_add(int64_t a, int64_t b);\nint32_t ext_fill(int64_t k, uint8_t *buf, size_t cap, size_t *out_len);\nvoid ext_fill_unit(uint8_t *buf, size_t cap, size_t *out_len);\nvoid *ext_new(void);\nvoid ext_free(void *p);\n";
    let c = "#include \"x.h\"\n#include <stdlib.h>\nint64_t ext_add(int64_t a, int64_t b) { return a + b; }\nint32_t ext_fill(int64_t k, uint8_t *buf, size_t cap, size_t *out_len) { (void)k; (void)buf; (void)cap; *out_len = 0; return 0; }\nvoid ext_fill_unit(uint8_t *buf, size_t cap, size_t *out_len) { (void)buf; (void)cap; *out_len = 0; }\nvoid *ext_new(void) { return NULL; }\nvoid ext_free(void *p) { (void)p; }\n";

    // Declaration order: caller before extern, plus `out` buffers and foreign handles.
    let wrap = "pub total fn safe_add(a: Int, b: Int) -> Int {\n  ext_add(a, b)\n}";
    let lib = format!(
        "pub fn use_shapes() -> (I32, Bytes) ! {{Foreign, Diverge}} {{\n  let _u = ext_fill_unit(4)\n  let _h = ext_new()\n  ext_fill(1, 8)\n}}\n\n{wrap}\n\npub extern \"C\" {{\n  type Handle drop ext_free\n  fn ext_add(a: Int, b: Int) -> Int ! Foreign\n  fn ext_fill(k: Int, out buf: Bytes) -> I32 ! Foreign\n  fn ext_fill_unit(out buf: Bytes) ! Foreign\n  fn ext_new() -> Option[Handle] ! Foreign\n}}\n"
    );
    t.write_native_pkg("dep", &lib, h, c);
    t.certify("dep", &[("safe_add", "ext_add", wrap, true)]);
    let (_, s_dep) = t.check_pkg_labels_off("dep");
    assert!(s_dep.is_accepted(), "expected dep package accepted, got {:?}", s_dep);

    // Cross-package client: certified wrapper accepted in `total fn`, raw extern objected.
    t.write(
        "app/ker.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\ndep = { path = \"../dep\" }\n",
    );
    t.write(
        "app/src/main.ker",
        "use dep\n\ntotal fn ok_call(a: Int, b: Int) -> Int {\n  dep::safe_add(a, b)\n}\n\ntotal fn raw_call(a: Int, b: Int) -> Int ! Foreign {\n  dep::ext_add(a, b)\n}\n\nfn main() -> () ! Foreign {\n  let _ = ok_call(1, 2)\n  let _ = raw_call(1, 2)\n}\n",
    );
    let resolved = resolve_workspace(&t.path("app"), &ResolveOptions::default()).unwrap();
    let dep_digest = &resolved.packages["dep"].digest;
    t.write(
        "app/ker.caps",
        &format!("[grant.dep]\ndigest = \"{dep_digest}\"\ncaps = [\"NativeFFI\", \"Foreign\"]\n"),
    );
    let (_, s_app) = t.check_pkg_labels_off("app");
    assert!(s_app.unsupported.is_empty(), "unexpected unsupported: {:?}", s_app.unsupported);
    assert_eq!(owner_names(&s_app), vec!["raw_call"]);
    assert_eq!(s_app.objections[0].seed.kind, SeedKind::ExternFn);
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
fn with_over_scoped_builtins_runs_rest_as_callback() {
    for src in [
        "fn go() -> Int ! {ReadFS, Throw[IoError]} {\n    with _d <- fs::open_read_dir(\".\")\n    1\n}\n",
        "fn go() -> Int {\n    with _t <- tensor::sized([1.0, 2.0])\n    1\n}\n",
        "total fn t(xs: Array[Float]) -> Int { with x <- tensor::sized(xs); 1 }\n",
        "total fn t(p: String) -> Int ! {FS, Throw[IoError]} { with d <- fs::open_write_dir(p); 2 }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {:?}", s);
    }

    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntotal fn t(xs: Array[Float]) -> Int { with x <- tensor::sized(xs); let f: total () -> Int = spin; f() + spin() }\n",
        &["<with>", "t"],
        Some(SeedKind::While),
    );
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntotal fn t(p: String) -> Int ! {FS, Throw[IoError]} { with d <- fs::open_read_dir(p); spin() }\n",
        &["t"],
        Some(SeedKind::While),
    );
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntotal fn t(p: String) -> Int ! {FS, Throw[IoError]} { with d <- fs::open_write_dir(p); spin() }\n",
        &["t"],
        Some(SeedKind::While),
    );
}

fn objections_of(src: &str) -> Vec<(String, usize)> {
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}\nfor:\n{src}", s.unsupported);
    s.objections.iter().map(|o| (o.owner_name().to_string(), o.seed_line)).collect()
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
        vec![("second".to_string(), 30), ("<lambda>".to_string(), 30)]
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
    let loops = LoopReach::of(&g);
    let solved = solve_summary_edges(
        SummaryOrigin::Local(NodeId(0)),
        &slots,
        own,
        false,
        |_| false,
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
    let mut got: Vec<&str> = s.objections.iter().map(|o| o.owner_name()).collect();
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
fn handle_parts_propagate_recursion_nested_body_and_finally_to_resume() {
    assert_objection(
        "\
effect Ask { ctl ask() -> Int }
trait Run[a] { total fn run(x: a) -> Int }
impl Run[Int] { fn run(x) { f(x + 1) } }
fn f(n: Int) -> Int {
    handle { ask() + run(n) } {
        ask() => { total fn t() -> Int { resume(1) }; t() }
    }
}
",
        &["Run.run", "t"],
        Some(SeedKind::Recursion),
    );
    assert_objection(
        "\
effect Ask { ctl ask() -> Int }
fn f(n: Int) -> Int {
    handle { ask() + f(n) } {
        ask() => { total fn t() -> Int { resume(1) }; t() }
    }
}
",
        &["t"],
        Some(SeedKind::Recursion),
    );
    assert_objection(
        "\
effect Ask { ctl ask() -> Int }
effect Sub { ctl sub() -> Int }
fn f() -> Int {
    handle {
        handle { while false {}; sub() + ask() } { sub() => resume(1) }
    } {
        ask() => { total fn t() -> Int { resume(1) }; t() }
    }
}
",
        &["t"],
        Some(SeedKind::While),
    );
    assert_objection(
        "\
effect Ask { ctl ask() -> Int }
fn f() -> Int {
    handle { ask() } {
        ask() => { total fn t() -> Int { resume(1) }; t() },
        finally => { while false {}; () }
    }
}
",
        &["t"],
        Some(SeedKind::While),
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
fn effect_recorder_accepts_synthesized_assert_without_loops() {
    // Naming `Asc::record` also synthesizes `Asc::replay` and `Asc::replay_mismatch`,
    // which contains an `assert` expression; nothing in it loops.
    let src = "\
effect Asc { ctl asc() -> Int }
total fn go() -> Int { handle { let (n, t) = Asc::record(fn() { asc() }); n } { asc() => resume(1) } }
";
    let (_, s) = check_labels_off(src);
    assert!(s.is_accepted(), "expected accepted, got {:?}", s);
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
fn operations_with_a_record_row_variable_and_default_operands_are_checked() {
    let record_row = "effect Rec { ctl touch(r: { x: Int | s }) -> { x: Int | s } }";
    for handled in ["touch({ x: 1, y: 2 }).x", "1"] {
        let src = format!(
            "{record_row}\nfn go() -> Int {{ handle {{ {handled} }} {{ touch(r) => resume(r) }} }}\n"
        );
        let (_, s) = check_labels_off(&src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }

    let default = "effect D { ctl op(x: Int = 1) -> Int }";
    for handled in ["op(2)", "op()", "1"] {
        let src = format!(
            "{default}\ntotal fn go() -> Int {{ handle {{ {handled} }} {{ op(x) => resume(x) }} }}\n"
        );
        let (_, s) = check_labels_off(&src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }
}

#[test]
fn capability_type_with_effect_parameters_keeps_args_and_instance() {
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
        from_two_decls: false,
    };
    let q = qualify_ty(&cap_ty, None, &mut ctx, &mut g)
        .expect("expected Cap with parametric effect to qualify");
    match q {
        QTy::Con(c) => {
            assert_eq!(c.con(), ker::types::TyCon::Cap(throw_eff));
            assert_eq!(c.args().nodes.len(), 1);
            assert_eq!(c.args().tys.as_ref(), &[Ty::int(), Ty::Rigid(0)]);
        }
        other => panic!("expected QTy::Con, got {other:?}"),
    }
}

#[test]
fn malformed_types_and_rows_are_reported_by_what_is_malformed() {
    use ker::termination::qty::{qualify_effect_row, QArg};
    use ker::types::TyCon;
    use std::rc::Rc;

    let (checked, _) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\ntype Box[a] = Box(a)\nfn main() -> Int { 0 }\n",
    );
    let (r, t) = (&checked.resolved, &checked.typed);
    let bin = r.effects.iter().find(|e| e.name == "Bin").unwrap();
    let boxed = r.types.iter().find(|ty| ty.name == "Box").unwrap().id;
    let gen_map = std::collections::HashMap::new();
    let mut g = Graph::new();
    let must_finish = g.fresh();
    let source = r.modules[r.entry_module()].source;
    let span = ker::span::Span::DUMMY;
    let mut ctx = QualCtx { r, t, gen_map: &gen_map, must_finish, source, span, line: 1, decl_args: None, from_two_decls: false };

    // One argument too few and one too many. A handle has its instance beside them.
    let (int, instance) = (Ty::int(), Ty::Rigid(0));
    for (con, args, kind) in [
        (TyCon::Adt(boxed), vec![], "malformed_adt_type"),
        (TyCon::Adt(boxed), vec![int.clone(), int.clone()], "malformed_adt_type"),
        (TyCon::Cap(bin.id), vec![instance.clone()], "malformed_cap_type"),
        (TyCon::Cap(bin.id), vec![int.clone(), int.clone(), instance], "malformed_cap_type"),
        (TyCon::Cont, vec![], "malformed_cont_type"),
        (TyCon::Cont, vec![int.clone(), int.clone()], "malformed_cont_type"),
    ] {
        let ty = Ty::Con(con, args);
        let got = qualify_ty(&ty, None, &mut ctx, &mut g).err().map(|u| u.kind);
        assert_eq!(got, Some(kind), "{ty:?}");
    }

    let label = |name: &str, args: Vec<Ty>, tail: Ty| Ty::RowExt(name.into(), args, Box::new(tail));
    for (row, kind) in [
        (label(&bin.label, vec![int.clone(), int.clone()], Ty::RowEmpty), "malformed_effect_label"),
        (label("NoSuchEffect", vec![int.clone()], Ty::RowEmpty), "unknown_effect_label"),
        (label(&bin.label, vec![int.clone()], int.clone()), "malformed_effect_row"),
        (int, "malformed_effect_row"),
    ] {
        let got = qualify_effect_row(&row, None, &mut ctx, &mut g).err().map(|u| u.kind);
        assert_eq!(got, Some(kind), "{row:?}");
    }

    // In a declaration read without a body, the variable a row ends in stands for
    // one of the arguments given, and that one is an effect row.
    let no_args = QArgs::default();
    let type_arg = QArgs { nodes: Rc::from([QArg::Ty(QTy::Plain)]), tys: Rc::from([Ty::int()]) };
    for (args, tail, kind) in [
        (&no_args, Ty::Gen(0), "decl_arg_mismatch"),
        (&type_arg, Ty::Gen(0), "decl_arg_mismatch"),
        (&no_args, Ty::Rigid(0), "decl_type_var_unnamed"),
    ] {
        ctx.decl_args = Some(args);
        let got = qualify_effect_row(&tail, None, &mut ctx, &mut g).err().map(|u| u.kind);
        assert_eq!(got, Some(kind), "{tail:?}");
    }
}

#[test]
fn handler_records_that_disagree_with_its_effect_report_unsupported() {
    use ker::infer::{Target, Typed};
    use ker::resolve::{Resolved, ValueRef};

    let src = "\
effect Bin[a] { put(x: a) -> Int }
effect Ask { ask() -> Int }
fn go() -> Int { handle { h.put(1) } as h { put(x) => resume(x) } }
";
    let kinds_after = |change: &dyn Fn(&Resolved, &mut Typed)| -> Vec<&'static str> {
        let front = driver::load("test.ker", src, &driver::no_loader);
        let mut checked = driver::check_labels_off(front);
        assert!(checked.ok(), "{}", checked.render());
        change(&checked.resolved, &mut checked.typed);
        termination::check(&checked.resolved, &checked.typed, &checked.sources, true)
            .unsupported
            .iter()
            .map(|u| u.kind)
            .collect()
    };
    assert_eq!(kinds_after(&|_, _| {}), Vec::<&str>::new());

    // The label at the `handle` without its argument.
    let no_args = |_: &Resolved, t: &mut Typed| t.handlers.values_mut().for_each(|h| h.effect_args.clear());
    assert_eq!(kinds_after(&no_args), vec!["malformed_effect_label"]);

    // No type for `h`, or one that is no handle.
    let is_cap = |ty: &Ty| matches!(ty, Ty::Con(ker::types::TyCon::Cap(_), _));
    let no_type = |_: &Resolved, t: &mut Typed| t.binder_types.retain(|_, ty| !is_cap(ty));
    assert_eq!(kinds_after(&no_type), vec!["missing_binder_type"]);
    let plain_type = |_: &Resolved, t: &mut Typed| {
        t.binder_types.values_mut().filter(|ty| is_cap(ty)).for_each(|ty| *ty = Ty::int());
    };
    assert!(kinds_after(&plain_type).contains(&"sub_into_plain"));

    // `h.put` recorded as an operation of another effect than that of `h`.
    let other_op = |r: &Resolved, t: &mut Typed| {
        let ask = r.effects.iter().find(|e| e.name == "Ask").unwrap().ops[0];
        t.insts
            .values_mut()
            .filter(|inst| matches!(inst.target, Target::Value(ValueRef::Op(_))))
            .for_each(|inst| inst.target = Target::Value(ValueRef::Op(ask)));
    };
    assert!(kinds_after(&other_op).contains(&"cap_op_mismatch"));
}

#[test]
fn loop_site_with_absent_handle_part_reports_unsupported() {
    use ker::infer::{HandlerPart, HandlerPlace, LoopKind};

    let src = "\
effect Ask { ctl ask() -> Int }
fn go() -> Int {
    handle { while false {}; ask() } { ask() => resume(1) }
}
";
    let front = driver::load("test.ker", src, &driver::no_loader);
    let mut checked = driver::check_labels_off(front);
    assert!(checked.ok(), "{}", checked.render());
    assert!(
        termination::check(&checked.resolved, &checked.typed, &checked.sources, true)
            .unsupported
            .is_empty()
    );

    let site = checked
        .typed
        .loop_sites
        .iter_mut()
        .find(|s| s.source == checked.entry && s.kind == LoopKind::While)
        .expect("while loop site");
    let handle = site.part.expect("recorded handle place").handle;
    let site_line = checked.sources.get(site.source).line_col(site.span.start).line;
    site.part = Some(HandlerPlace { handle, part: HandlerPart::Finally });

    let res = termination::check(&checked.resolved, &checked.typed, &checked.sources, true);
    let kinds: Vec<(&'static str, usize)> =
        res.unsupported.iter().map(|u| (u.kind, u.line)).collect();
    assert_eq!(kinds, vec![("handle_part_not_found", site_line)]);
}

#[test]
fn handler_within_cycle_reports_unsupported() {
    use ker::infer::LoopKind;

    let src = "\
effect Ask { ctl ask() -> Int }
fn go() -> Int {
    handle { while false {}; ask() } { ask() => resume(1) }
}
";
    let front = driver::load("test.ker", src, &driver::no_loader);
    let mut checked = driver::check_labels_off(front);
    assert!(checked.ok(), "{}", checked.render());
    assert!(
        termination::check(&checked.resolved, &checked.typed, &checked.sources, true)
            .unsupported
            .is_empty()
    );

    let site = checked
        .typed
        .loop_sites
        .iter()
        .find(|s| s.source == checked.entry && s.kind == LoopKind::While)
        .expect("while loop site");
    let place = site.part.expect("recorded handle place");
    let site_line = checked.sources.get(site.source).line_col(site.span.start).line;
    checked.typed.handlers.get_mut(&place.handle).expect("handler info").within = Some(place);

    let res = termination::check(&checked.resolved, &checked.typed, &checked.sources, true);
    let kinds: Vec<(&'static str, usize)> =
        res.unsupported.iter().map(|u| (u.kind, u.line)).collect();
    assert_eq!(kinds, vec![("handler_within_cycle", site_line)]);
}

#[test]
fn adt_effect_row_arg_with_parametric_label_keeps_row_labels() {
    use ker::termination::qty::QArg;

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
    let throw_eff = checked
        .resolved
        .effects
        .iter()
        .find(|e| !e.params.is_empty())
        .expect("prelude has a parametric effect");
    let throw_id = throw_eff.id;
    let throw_label = throw_eff.label.clone();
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
        from_two_decls: false,
    };
    let q = qualify_ty(&job_ty, None, &mut ctx, &mut g)
        .expect("expected data type effect-row arg with parametric label to qualify");
    match q {
        QTy::Con(c) => match c.args().nodes.as_ref() {
            [QArg::EffectRow(_, erow)] => {
                let labels: Vec<_> = erow.iter_labels().collect();
                assert_eq!(labels.len(), 1);
                assert_eq!(labels[0].effect, throw_id);
                assert_eq!(labels[0].args.tys.as_ref(), &[Ty::int()]);
            }
            other => panic!("expected one EffectRow arg, got {other:?}"),
        },
        other => panic!("expected QTy::Con, got {other:?}"),
    }
}


#[test]
fn identity_normalizes_rows_records_unit_and_effects() {
    use ker::ids::TypeId;
    use ker::termination::qty::identity;
    use ker::types::{field_label, TyCon};

    // Record fields in two orders have one identity.
    let rec_ab = Ty::Record(Box::new(Ty::RowExt(
        field_label("a"),
        vec![Ty::int()],
        Box::new(Ty::RowExt(field_label("b"), vec![Ty::string()], Box::new(Ty::RowEmpty))),
    )));
    let rec_ba = Ty::Record(Box::new(Ty::RowExt(
        field_label("b"),
        vec![Ty::string()],
        Box::new(Ty::RowExt(field_label("a"), vec![Ty::int()], Box::new(Ty::RowEmpty))),
    )));
    assert_eq!(identity(&rec_ab), identity(&rec_ba));

    // `()` and empty tuple have one identity.
    assert_eq!(identity(&Ty::unit()), identity(&Ty::Tuple(vec![])));

    // Function types differing only in effects have one identity.
    let f1 = Ty::Fn(vec![], Box::new(Ty::int()), Box::new(Ty::RowEmpty));
    let f2 = Ty::Fn(
        vec![],
        Box::new(Ty::int()),
        Box::new(Ty::RowExt("Tick".into(), vec![], Box::new(Ty::Gen(0)))),
    );
    assert_eq!(identity(&f1), identity(&f2));

    // Data types differing only in effect-row argument labels have one identity.
    let job = TyCon::Adt(TypeId(0));
    let j1 = Ty::Con(job, vec![Ty::RowExt("Bin".into(), vec![Ty::int()], Box::new(Ty::Gen(0)))]);
    let j2 = Ty::Con(job, vec![Ty::RowExt("Tag".into(), vec![Ty::string()], Box::new(Ty::Gen(0)))]);
    assert_eq!(identity(&j1), identity(&j2));

    // Distinct types, type parameters, and row variables stay distinct.
    assert_ne!(identity(&Ty::int()), identity(&Ty::string()));
    assert_ne!(identity(&Ty::Gen(0)), identity(&Ty::Gen(1)));
    assert_ne!(
        identity(&Ty::Con(job, vec![Ty::Gen(0)])),
        identity(&Ty::Con(job, vec![Ty::Gen(1)]))
    );
}

#[test]
fn sub_effect_row_matches_by_identity_direction_and_ambiguity() {
    use ker::ids::EffectId;
    use ker::span::Span;
    use ker::termination::graph::{EdgeWhy, LoopReach, SeedInfo, SeedKind};
    use ker::termination::qty::{Dir, ELabel, ERow, QArg, QArgs, QTy};
    use ker::termination::sub::sub_effect_row;
    use std::rc::Rc;

    let eff = EffectId(10);
    let make_fn_label = |g: &mut Graph, tag: Ty| -> (QId, ELabel) {
        let q = g.fresh();
        let f = QTy::fn_ty(vec![], QTy::Plain, q, Rc::new(ERow::default()));
        let label = ELabel {
            effect: eff,
            args: QArgs {
                nodes: Rc::from([QArg::Ty(QTy::Plain), QArg::Ty(f)]),
                tys: Rc::from([tag, Ty::Fn(vec![], Box::new(Ty::int()), Box::new(Ty::RowEmpty))]),
            },
        };
        (q, label)
    };

    // Another order: partners match by identity, not position, and link both ways.
    let mut g = Graph::new();
    let (a_int, la_int) = make_fn_label(&mut g, Ty::int());
    let (_a_str, la_str) = make_fn_label(&mut g, Ty::string());
    let (b_str, lb_str) = make_fn_label(&mut g, Ty::string());
    let (b_int, lb_int) = make_fn_label(&mut g, Ty::int());
    let row_a = ERow::new(vec![la_int, la_str], None);
    let row_b = ERow::new(vec![lb_str, lb_int], None);
    assert_eq!(
        sub_effect_row(&row_a, &row_b, Dir::Forward, &[], EdgeWhy::Ret(Span::DUMMY), &mut g),
        Ok(())
    );
    let seed = SeedInfo { kind: SeedKind::While, source: ker::span::SourceId(0), span: Span::DUMMY };
    g.seed(a_int, seed);
    let reach = LoopReach::of(&g);
    assert!(reach.first_seed_to(b_int).is_some());
    assert!(reach.first_seed_to(b_str).is_none());

    // Two labels of one identity pair in order (0 with 0, 1 with 1).
    let mut g2 = Graph::new();
    let (_x0, lx0) = make_fn_label(&mut g2, Ty::int());
    let (x1, lx1) = make_fn_label(&mut g2, Ty::int());
    let (y0, ly0) = make_fn_label(&mut g2, Ty::int());
    let (y1, ly1) = make_fn_label(&mut g2, Ty::int());
    let rx = ERow::new(vec![lx0, lx1], None);
    let ry = ERow::new(vec![ly0, ly1], None);
    assert_eq!(
        sub_effect_row(&rx, &ry, Dir::Both, &[], EdgeWhy::Ret(Span::DUMMY), &mut g2),
        Ok(())
    );
    g2.seed(x1, seed);
    let r2 = LoopReach::of(&g2);
    assert!(r2.first_seed_to(y1).is_some());
    assert!(r2.first_seed_to(y0).is_none());

    // Missing label on each side in each of the three directions.
    let mut g3 = Graph::new();
    let (_, l_int) = make_fn_label(&mut g3, Ty::int());
    let (_, l_str) = make_fn_label(&mut g3, Ty::string());
    let one = ERow::new(vec![l_int.clone()], None);
    let two = ERow::new(vec![l_int, l_str], None);
    assert_eq!(
        sub_effect_row(&one, &two, Dir::Forward, &[], EdgeWhy::Ret(Span::DUMMY), &mut g3),
        Ok(())
    );
    assert_eq!(
        sub_effect_row(&two, &one, Dir::Forward, &[], EdgeWhy::Ret(Span::DUMMY), &mut g3),
        Err("effect_label_mismatch")
    );
    assert_eq!(
        sub_effect_row(&two, &one, Dir::Back, &[], EdgeWhy::Ret(Span::DUMMY), &mut g3),
        Ok(())
    );
    assert_eq!(
        sub_effect_row(&one, &two, Dir::Back, &[], EdgeWhy::Ret(Span::DUMMY), &mut g3),
        Err("effect_label_mismatch")
    );
    assert_eq!(
        sub_effect_row(&one, &two, Dir::Both, &[], EdgeWhy::Ret(Span::DUMMY), &mut g3),
        Err("effect_label_mismatch")
    );
    assert_eq!(
        sub_effect_row(&two, &one, Dir::Both, &[], EdgeWhy::Ret(Span::DUMMY), &mut g3),
        Err("effect_label_mismatch")
    );

    // Unsettled Ty::Var gives effect_label_ambiguous instead of effect_label_mismatch.
    let mut g4 = Graph::new();
    let (_, l_var) = make_fn_label(&mut g4, Ty::Var(99));
    let (_, l_concrete) = make_fn_label(&mut g4, Ty::int());
    let r_var = ERow::new(vec![l_var], None);
    let r_conc = ERow::new(vec![l_concrete], None);
    assert_eq!(
        sub_effect_row(&r_var, &r_conc, Dir::Forward, &[], EdgeWhy::Ret(Span::DUMMY), &mut g4),
        Err("effect_label_ambiguous")
    );
    assert_eq!(
        sub_effect_row(&r_conc, &r_var, Dir::Forward, &[], EdgeWhy::Ret(Span::DUMMY), &mut g4),
        Err("effect_label_ambiguous")
    );
}

#[test]
fn qualify_effect_row_pairs_written_labels_and_reads_solved_tail_without_marks() {
    use ker::infer::{WrittenArg, WrittenRow, WrittenTy};
    use ker::termination::graph::{LoopReach, SeedInfo, SeedKind};
    use ker::termination::qty::{qualify_effect_row, QArg};

    let (checked, _) = check_labels_off("effect Bin[a] { put(x: a) -> Int }\neffect Tag[a] { tag(x: a) -> Int }\nfn main() -> Int { 0 }\n");
    let (r, t) = (&checked.resolved, &checked.typed);
    let bin_label = r.effects.iter().find(|e| e.name == "Bin").unwrap().label.clone();
    let tag_label = r.effects.iter().find(|e| e.name == "Tag").unwrap().label.clone();
    let source = r.modules[r.entry_module()].source;
    let empty_gen = std::collections::HashMap::new();
    let mut g = Graph::new();
    let sink = g.fresh();
    let mut ctx = QualCtx {
        r,
        t,
        gen_map: &empty_gen,
        must_finish: sink,
        source,
        span: ker::span::Span::DUMMY,
        line: 1,
        decl_args: None,
        from_two_decls: false,
    };

    let row_bin = Ty::RowExt(bin_label.clone(), vec![Ty::int()], Box::new(Ty::RowEmpty));

    // Prefix with another name -> written_shape_mismatch.
    let wr_wrong_name = WrittenRow {
        labels: vec![(tag_label.clone(), vec![WrittenArg::Ty(WrittenTy::Infer)])],
        has_diverge: false,
        tail: None,
    };
    assert_eq!(
        qualify_effect_row(&row_bin, Some(&wr_wrong_name), &mut ctx, &mut g).unwrap_err().kind,
        "written_shape_mismatch"
    );

    // Type has fewer labels than written prefix -> written_shape_mismatch.
    let wr_too_many = WrittenRow {
        labels: vec![
            (bin_label.clone(), vec![WrittenArg::Ty(WrittenTy::Infer)]),
            (tag_label.clone(), vec![WrittenArg::Ty(WrittenTy::Infer)]),
        ],
        has_diverge: false,
        tail: None,
    };
    assert_eq!(
        qualify_effect_row(&row_bin, Some(&wr_too_many), &mut ctx, &mut g).unwrap_err().kind,
        "written_shape_mismatch"
    );

    // Prefix with another number of arguments -> written_shape_mismatch.
    let wr_wrong_arity = WrittenRow {
        labels: vec![(bin_label.clone(), vec![])],
        has_diverge: false,
        tail: None,
    };
    assert_eq!(
        qualify_effect_row(&row_bin, Some(&wr_wrong_arity), &mut ctx, &mut g).unwrap_err().kind,
        "written_shape_mismatch"
    );

    // Closed written row where type has one label more -> written_shape_mismatch.
    let fn_ty = Ty::Fn(vec![], Box::new(Ty::int()), Box::new(Ty::RowEmpty));
    let row_two = Ty::RowExt(
        bin_label.clone(),
        vec![fn_ty.clone()],
        Box::new(Ty::RowExt(tag_label.clone(), vec![fn_ty.clone()], Box::new(Ty::RowEmpty))),
    );
    let wr_closed = WrittenRow {
        labels: vec![(bin_label.clone(), vec![WrittenArg::Ty(WrittenTy::Infer)])],
        has_diverge: false,
        tail: None,
    };
    assert_eq!(
        qualify_effect_row(&row_two, Some(&wr_closed), &mut ctx, &mut g).unwrap_err().kind,
        "written_shape_mismatch"
    );

    // Open written row where tail gained a label: mark applies to prefix only.
    let wr_open = WrittenRow {
        labels: vec![(
            bin_label,
            vec![WrittenArg::Ty(WrittenTy::Fn {
                params: vec![],
                ret: Box::new(WrittenTy::Con(ker::types::TyCon::Int, vec![])),
                is_total: true,
                row: None,
            })],
        )],
        has_diverge: false,
        tail: Some(Ty::RowEmpty),
    };
    let erow = qualify_effect_row(&row_two, Some(&wr_open), &mut ctx, &mut g).unwrap();
    let labels: Vec<_> = erow.iter_labels().collect();
    assert_eq!(labels.len(), 2);
    let QArg::Ty(QTy::Fn(prefix_fn)) = &labels[0].args.nodes[0] else {
        panic!("expected fn in prefix label");
    };
    let prefix_q = prefix_fn.own();
    let QArg::Ty(QTy::Fn(tail_fn)) = &labels[1].args.nodes[0] else {
        panic!("expected fn in tail label");
    };
    let tail_q = tail_fn.own();
    // Prefix label carries the `total` mark into `sink`; tail label has no mark.
    let seed = SeedInfo { kind: SeedKind::While, source, span: ker::span::Span::DUMMY };
    g.seed(tail_q, seed);
    assert!(LoopReach::of(&g).first_seed_to(sink).is_none());
    g.seed(prefix_q, seed);
    assert!(LoopReach::of(&g).first_seed_to(sink).is_some());
}

#[test]
fn link_effect_row_routes_each_coercion_case_regardless_of_ambient_order() {
    use ker::ids::EffectId;
    use ker::span::Span;
    use ker::termination::graph::{EdgeWhy, LoopReach, SeedInfo, SeedKind};
    use ker::termination::qty::{identity, ELabel, ERow, QArg, QArgs, QTy};
    use ker::termination::sub::{link_effect_row, AmbientRow};
    use ker::types::{CoercionTarget, EffectLabel, RowCoercion};
    use std::rc::Rc;

    let eff = EffectId(7);
    let seed = SeedInfo { kind: SeedKind::While, source: ker::span::SourceId(0), span: Span::DUMMY };
    let fn_id = Ty::Fn(vec![], Box::new(Ty::int()), Box::new(Ty::RowEmpty));
    let mk_label = |g: &mut Graph, tag: Ty| -> (QId, ELabel) {
        let q = g.fresh();
        let f = QTy::fn_ty(vec![], QTy::Plain, q, Rc::new(ERow::default()));
        let label = ELabel {
            effect: eff,
            args: QArgs {
                nodes: Rc::from([QArg::Ty(QTy::Plain), QArg::Ty(f)]),
                tys: Rc::from([tag, fn_id.clone()]),
            },
        };
        (q, label)
    };
    let mk_el = |tag: Ty| EffectLabel { effect: eff, args: vec![tag, fn_id.clone()], instance: None };

    // 1. No coercion entry: m-th of identity links with m-th ambient of that identity.
    let mut g = Graph::new();
    let (c0, lc0) = mk_label(&mut g, Ty::int());
    let (a_str, la_str) = mk_label(&mut g, Ty::string());
    let (a_int, la_int) = mk_label(&mut g, Ty::int());
    let callee = ERow::new(vec![lc0], None);
    let ambient = AmbientRow::of(Rc::new(ERow::new(vec![la_str, la_int], None)));
    assert!(
        link_effect_row(&callee, &ambient, &[], &identity, &[], EdgeWhy::Call(Span::DUMMY), &mut g)
            .expect("link succeeds")
            .is_empty()
    );
    g.seed(c0, seed);
    let reach = LoopReach::of(&g);
    assert!(reach.first_seed_to(a_int).is_some());
    assert!(reach.first_seed_to(a_str).is_none());

    // 2. Entry with Amb(j) targeting the 2nd Int label, with ambient_row in another order than c.amb.
    let mut g = Graph::new();
    let (c0, lc0) = mk_label(&mut g, Ty::int());
    let (a_str, la_str) = mk_label(&mut g, Ty::string());
    let (a_int0, la_int0) = mk_label(&mut g, Ty::int());
    let (a_int1, la_int1) = mk_label(&mut g, Ty::int());
    // c.amb lists [Int#0, String, Int#1], whereas ambient_row lists [String, Int#0, Int#1].
    let coercion = RowCoercion {
        effect: eff,
        amb: vec![mk_el(Ty::int()), mk_el(Ty::string()), mk_el(Ty::int())],
        callee: vec![(mk_el(Ty::int()), CoercionTarget::Amb(2))],
        has_tail: false,
    };
    let callee = ERow::new(vec![lc0], None);
    let ambient = AmbientRow::of(Rc::new(ERow::new(vec![la_str, la_int0, la_int1], None)));
    assert!(
        link_effect_row(&callee, &ambient, &[coercion], &identity, &[], EdgeWhy::Call(Span::DUMMY), &mut g)
            .expect("link succeeds")
            .is_empty()
    );
    g.seed(c0, seed);
    let reach = LoopReach::of(&g);
    assert!(reach.first_seed_to(a_int1).is_some());
    assert!(reach.first_seed_to(a_int0).is_none());
    assert!(reach.first_seed_to(a_str).is_none());

    // 3. Entry with Converted(_): not linked directly, returns the thrown error for `to_error`.
    let mut g = Graph::new();
    let q_err = g.fresh();
    let f_err = QTy::fn_ty(vec![], QTy::Plain, q_err, Rc::new(ERow::default()));
    let lc0 = ELabel {
        effect: eff,
        args: QArgs { nodes: Rc::from([QArg::Ty(f_err)]), tys: Rc::from([fn_id.clone()]) },
    };
    let (a0, la0) = mk_label(&mut g, Ty::int());
    let conv_el = EffectLabel { effect: eff, args: vec![fn_id.clone()], instance: None };
    let coercion = RowCoercion {
        effect: eff,
        amb: vec![EffectLabel { effect: eff, args: vec![Ty::string()], instance: None }],
        callee: vec![(conv_el, CoercionTarget::Converted(0))],
        has_tail: false,
    };
    let callee = ERow::new(vec![lc0], None);
    let ambient = AmbientRow::of(Rc::new(ERow::new(vec![la0], None)));
    let converted = link_effect_row(
        &callee,
        &ambient,
        &[coercion],
        &identity,
        &[],
        EdgeWhy::Call(Span::DUMMY),
        &mut g,
    )
    .expect("converted succeeds");
    assert_eq!(converted.len(), 1);
    assert_eq!(converted[0].0, fn_id);
    assert!(matches!(&converted[0].1, QTy::Fn(f) if f.own() == q_err));
    g.seed(q_err, seed);
    assert!(LoopReach::of(&g).first_seed_to(a0).is_none());

    // 4. Tail label (m >= p): lands on q + m - p among labels of that identity.
    // Two callee Int labels contract onto Amb(0) (p = 2, q = 1), so a third callee Int label (m = 2)
    // lands on ambient Int number 1 + 2 - 2 = 1.
    let mut g = Graph::new();
    let (c0, lc0) = mk_label(&mut g, Ty::int());
    let (c1, lc1) = mk_label(&mut g, Ty::int());
    let (c2, lc2) = mk_label(&mut g, Ty::int());
    let (a_str, la_str) = mk_label(&mut g, Ty::string());
    let (a_int0, la_int0) = mk_label(&mut g, Ty::int());
    let (a_int1, la_int1) = mk_label(&mut g, Ty::int());
    let coercion = RowCoercion {
        effect: eff,
        amb: vec![mk_el(Ty::int()), mk_el(Ty::string())],
        callee: vec![
            (mk_el(Ty::int()), CoercionTarget::Amb(0)),
            (mk_el(Ty::int()), CoercionTarget::Amb(0)),
        ],
        has_tail: true,
    };
    let callee = ERow::new(vec![lc0, lc1, lc2], None);
    let ambient = AmbientRow::of(Rc::new(ERow::new(vec![la_str, la_int0, la_int1], None)));
    assert!(
        link_effect_row(&callee, &ambient, &[coercion], &identity, &[], EdgeWhy::Call(Span::DUMMY), &mut g)
            .expect("link succeeds")
            .is_empty()
    );
    g.seed(c2, seed);
    let reach = LoopReach::of(&g);
    assert!(reach.first_seed_to(a_int1).is_some());
    assert!(reach.first_seed_to(a_int0).is_none());
    assert!(reach.first_seed_to(a_str).is_none());
    let _ = (c0, c1);

    // 5. A named handler's label in the entry has an instance and is no label of the unnamed
    // identity: Amb(1) is the first unnamed Int label, with the named one in front of it.
    let mut g = Graph::new();
    let (c0, lc0) = mk_label(&mut g, Ty::int());
    let (a_int, la_int) = mk_label(&mut g, Ty::int());
    let named = EffectLabel { instance: Some(Ty::Rigid(3)), ..mk_el(Ty::int()) };
    let coercion = RowCoercion {
        effect: eff,
        amb: vec![named, mk_el(Ty::int())],
        callee: vec![(mk_el(Ty::int()), CoercionTarget::Amb(1))],
        has_tail: false,
    };
    let callee = ERow::new(vec![lc0], None);
    let ambient = AmbientRow::of(Rc::new(ERow::new(vec![la_int], None)));
    assert!(
        link_effect_row(&callee, &ambient, &[coercion], &identity, &[], EdgeWhy::Call(Span::DUMMY), &mut g)
            .expect("link succeeds")
            .is_empty()
    );
    g.seed(c0, seed);
    assert!(LoopReach::of(&g).first_seed_to(a_int).is_some());

    // 6. Two entries for the effect of a label: neither is taken.
    let mut g = Graph::new();
    let (_, lc0) = mk_label(&mut g, Ty::int());
    let (_, la0) = mk_label(&mut g, Ty::int());
    let entry = RowCoercion {
        effect: eff,
        amb: vec![mk_el(Ty::int())],
        callee: vec![(mk_el(Ty::int()), CoercionTarget::Amb(0))],
        has_tail: false,
    };
    let callee = ERow::new(vec![lc0], None);
    let ambient = AmbientRow::of(Rc::new(ERow::new(vec![la0], None)));
    let link = |entries: &[RowCoercion], g: &mut Graph| {
        link_effect_row(&callee, &ambient, entries, &identity, &[], EdgeWhy::Call(Span::DUMMY), g)
    };
    assert!(link(std::slice::from_ref(&entry), &mut g).expect("single entry succeeds").is_empty());
    assert_eq!(link(&[entry.clone(), entry], &mut g).err(), Some("duplicate_row_coercion"));

    // 7. Target identity mismatch, missing ambient label, and unsettled Ty::Var ambiguity.
    let mut g = Graph::new();
    let (_, lc_int) = mk_label(&mut g, Ty::int());
    let (_, la_str) = mk_label(&mut g, Ty::string());
    let bad_coercion = RowCoercion {
        effect: eff,
        amb: vec![mk_el(Ty::string())],
        callee: vec![(mk_el(Ty::int()), CoercionTarget::Amb(0))],
        has_tail: false,
    };
    let callee = ERow::new(vec![lc_int.clone()], None);
    let ambient = AmbientRow::of(Rc::new(ERow::new(vec![la_str], None)));
    assert_eq!(
        link_effect_row(&callee, &ambient, &[bad_coercion], &identity, &[], EdgeWhy::Call(Span::DUMMY), &mut g).err(),
        Some("effect_label_mismatch")
    );
    assert_eq!(
        link_effect_row(&callee, &ambient, &[], &identity, &[], EdgeWhy::Call(Span::DUMMY), &mut g).err(),
        Some("effect_label_unmatched")
    );
    let (_, lc_var) = mk_label(&mut g, Ty::Var(42));
    let callee_var = ERow::new(vec![lc_var], None);
    assert_eq!(
        link_effect_row(&callee_var, &ambient, &[], &identity, &[], EdgeWhy::Call(Span::DUMMY), &mut g).err(),
        Some("effect_label_ambiguous")
    );
}

#[test]
fn instantiate_copy_replaces_owned_gen_and_splices_row_tail() {
    use ker::ids::EffectId;
    use ker::termination::qty::{ELabel, ERow, QArg, QArgs, QTy, SlotMap, UseArgs};
    use ker::types::Kind;
    use std::rc::Rc;

    let mut g = Graph::new();
    let own_old = g.fresh();
    let own_new = g.fresh();
    let mut slot_map = SlotMap::new();
    slot_map.insert(own_old, own_new);

    // Owned Gen(0) (Type) and Gen(1) (EffectRow); foreign Gen(5) belongs to an enclosing def.
    let eff = EffectId(1);
    let f_qty = QTy::fn_ty(
        vec![],
        QTy::Plain,
        own_old,
        Rc::new(ERow::new(
            vec![ELabel {
                effect: eff,
                args: QArgs {
                    nodes: Rc::from([
                        QArg::Ty(QTy::param(0, &mut g)),
                        QArg::Ty(QTy::param(5, &mut g)),
                    ]),
                    tys: Rc::from([Ty::Gen(0), Ty::Gen(5)]),
                },
            }],
            Some(1),
        )),
    );

    let extra_row = Rc::new(ERow::new(
        vec![
            ELabel {
                effect: EffectId(2),
                args: QArgs { nodes: Rc::from([QArg::Ty(QTy::Plain)]), tys: Rc::from([Ty::int()]) },
            },
            ELabel {
                effect: EffectId(3),
                args: QArgs { nodes: Rc::from([QArg::Ty(QTy::Plain)]), tys: Rc::from([Ty::string()]) },
            },
        ],
        Some(9),
    ));
    let mut use_args = UseArgs::default();
    use_args.nodes.insert(0, QArg::Ty(QTy::Plain));
    use_args.rows.insert(1, extra_row);
    use_args.tys.insert(0, Ty::string());
    use_args.tys.insert(1, Ty::Gen(9));

    let owned_params = vec![(0, Kind::Type), (1, Kind::EffectRow)];
    let copy = f_qty.instantiate(&slot_map, &use_args, &owned_params, 1, &mut g).unwrap();
    let QTy::Fn(copy_fn) = copy else { panic!("expected Fn") };
    let (own, row) = (copy_fn.own(), copy_fn.row());
    assert_eq!(own, own_new);
    assert_eq!(row.tail(), Some(9));
    let labels: Vec<_> = row.iter_labels().collect();
    assert_eq!(labels.len(), 3);
    // Owned Gen(0) became String; foreign Gen(5) stayed Gen(5).
    assert_eq!(labels[0].args.tys.as_ref(), &[Ty::string(), Ty::Gen(5)]);
    assert_eq!(labels[1].effect, EffectId(2));
    assert_eq!(labels[2].effect, EffectId(3));
}

#[test]
fn erow_prepend_collects_outer_slots_and_detects_outer_substitution() {
    use ker::ids::EffectId;
    use ker::termination::qty::{ELabel, ERow, QArg, QArgs, QTy, SlotMap, UseArgs};
    use std::rc::Rc;

    let mut g = Graph::new();
    let mark_before_outer = g.len();
    let q_outer = g.fresh();
    let fn_outer = QTy::fn_ty(vec![], QTy::Plain, q_outer, Rc::new(ERow::default()));
    let outer = Rc::new(ERow::new(
        vec![ELabel {
            effect: EffectId(1),
            args: QArgs {
                nodes: Rc::from([QArg::Ty(fn_outer)]),
                tys: Rc::from([Ty::Fn(vec![], Box::new(Ty::int()), Box::new(Ty::RowEmpty))]),
            },
        }],
        None,
    ));

    let q_inner = g.fresh();
    let fn_inner = QTy::fn_ty(vec![], QTy::Plain, q_inner, Rc::new(ERow::default()));
    let inner_label = ELabel {
        effect: EffectId(2),
        args: QArgs {
            nodes: Rc::from([QArg::Ty(fn_inner)]),
            tys: Rc::from([Ty::Fn(vec![], Box::new(Ty::int()), Box::new(Ty::RowEmpty))]),
        },
    };
    let watermark = g.len();
    let row = ERow::prepend(inner_label, outer, watermark);

    // `collect_slots_from` with a mark below the outer segment yields slots from both segments.
    let mut slots = Vec::new();
    row.collect_slots_from(mark_before_outer, &[], &mut slots);
    let qids: Vec<QId> = slots.into_iter().map(|(q, _)| q).collect();
    assert!(qids.contains(&q_inner), "missing inner slot: {qids:?}");
    assert!(qids.contains(&q_outer), "missing outer slot: {qids:?}");

    // `is_unchanged` is false when `SlotMap` substitutes a node from the outer segment,
    // and true when every substituted key is at or above the row's watermark.
    let mut map_outer = SlotMap::new();
    map_outer.insert(q_outer, g.fresh());
    assert!(!row.is_unchanged(&map_outer, &UseArgs::default(), &[]));

    let q_later = g.fresh();
    let mut map_later = SlotMap::new();
    map_later.insert(q_later, g.fresh());
    assert!(row.is_unchanged(&map_later, &UseArgs::default(), &[]));
}


#[test]
fn parametric_label_flows_given_returned_and_with_captured_var() {
    // Function given through label: loops vs finishes vs dropped.
    let (_, s_loops) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         total fn go() -> Int { handle { put(fn() { while false {}; 1 }) } { put(x) => resume(x()) } }\n",
    );
    assert!(s_loops.unsupported.is_empty());
    assert_eq!(owner_names(&s_loops), vec!["go"]);
    assert_eq!(s_loops.objections[0].seed.kind, SeedKind::While);

    let (_, s_quiet) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         total fn go() -> Int { handle { put(fn() { 1 }) } { put(x) => resume(x()) } }\n",
    );
    assert!(s_quiet.is_accepted(), "{s_quiet:?}");

    let (_, s_dropped) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         total fn go() -> Int { handle { put(fn() { while false {}; 1 }) } { put(x) => resume(1) } }\n",
    );
    assert!(s_dropped.is_accepted(), "{s_dropped:?}");

    // Function returned through label.
    let (_, s_ret_loops) = check_labels_off(
        "effect Cell[a] { take() -> a }\n\
         fn getf() -> a ! Cell[a] { take() }\n\
         total fn go() -> Int { let g = handle { getf() } { take() => resume(fn() { while false {}; 1 }) }; g() }\n",
    );
    assert!(s_ret_loops.unsupported.is_empty());
    assert_eq!(owner_names(&s_ret_loops), vec!["go"]);

    let (_, s_ret_quiet) = check_labels_off(
        "effect Cell[a] { take() -> a }\n\
         fn getf() -> a ! Cell[a] { take() }\n\
         total fn go() -> Int { let g = handle { getf() } { take() => resume(fn() { 1 }) }; g() }\n",
    );
    assert!(s_ret_quiet.is_accepted(), "{s_ret_quiet:?}");

    // Both directions (State effect).
    let (_, s_state_loops) = check_labels_off(
        "effect State[s] { get() -> s, set(x: s) -> Unit }\n\
         total fn go() -> Int { let g = handle { set(fn() { while false {}; 1 }); get() } state s = fn() { 1 } { get() => resume(s), set(x) => { s = x; resume() } }; g() }\n",
    );
    assert!(s_state_loops.unsupported.is_empty());
    assert_eq!(owner_names(&s_state_loops), vec!["go"]);

    let (_, s_state_quiet) = check_labels_off(
        "effect State[s] { get() -> s, set(x: s) -> Unit }\n\
         total fn go() -> Int { let g = handle { set(fn() { 2 }); get() } state s = fn() { 1 } { get() => resume(s), set(x) => { s = x; resume() } }; g() }\n",
    );
    assert!(s_state_quiet.is_accepted(), "{s_state_quiet:?}");

    // Beside a captured `var`.
    let (_, s_var) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         fn h(f) { f() }\n\
         total fn go() -> Int { handle { var x = 1; h(fn() { x = put(fn() { while false {}; 1 }) }); x } { put(f) => resume(f()) } }\n",
    );
    assert!(s_var.unsupported.is_empty());
    assert_eq!(owner_names(&s_var), vec!["go"]);
}

#[test]
fn parametric_label_flows_through_functions_row_vars_closures_and_data() {
    // Through a function.
    let (_, s_fn_loops) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         fn p(f) { put(f) }\n\
         total fn go() -> Int { handle { p(fn() { while false {}; 1 }) } { put(x) => resume(x()) } }\n",
    );
    assert!(s_fn_loops.unsupported.is_empty());
    assert_eq!(owner_names(&s_fn_loops), vec!["go"]);

    let (_, s_fn_quiet) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         fn p(f) { put(f) }\n\
         total fn go() -> Int { handle { p(fn() { 1 }) } { put(x) => resume(x()) } }\n",
    );
    assert!(s_fn_quiet.is_accepted(), "{s_fn_quiet:?}");

    // Through a row variable.
    let (_, s_row_loops) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         fn call(f: () -> a ! e) -> a ! e { f() }\n\
         total fn go() -> Int { handle { call(fn() { put(fn() { while false {}; 1 }) }) } { put(x) => resume(x()) } }\n",
    );
    assert!(s_row_loops.unsupported.is_empty());
    assert_eq!(owner_names(&s_row_loops), vec!["go"]);

    let (_, s_row_quiet) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         fn call(f: () -> a ! e) -> a ! e { f() }\n\
         total fn go() -> Int { handle { call(fn() { put(fn() { 1 }) }) } { put(x) => resume(x()) } }\n",
    );
    assert!(s_row_quiet.is_accepted(), "{s_row_quiet:?}");

    // Polymorphic state runner over open row tail.
    let (_, s_poly_loops) = check_labels_off(
        "effect State[s] { get() -> s, set(x: s) -> Unit }\n\
         total fn run_state(init: s, f: () -> a ! {State[s] | e}) -> a ! e { handle { f() } state s = init { get() => resume(s), set(x) => { s = x; resume() } } }\n\
         total fn go() -> Int { let g = run_state(fn() { 1 }, fn() { set(fn() { while false {}; 1 }); get() }); g() }\n",
    );
    assert!(s_poly_loops.unsupported.is_empty());
    assert_eq!(owner_names(&s_poly_loops), vec!["go"]);

    let (_, s_poly_quiet) = check_labels_off(
        "effect State[s] { get() -> s, set(x: s) -> Unit }\n\
         total fn run_state(init: s, f: () -> a ! {State[s] | e}) -> a ! e { handle { f() } state s = init { get() => resume(s), set(x) => { s = x; resume() } } }\n\
         total fn go() -> Int { let g = run_state(fn() { 1 }, fn() { set(fn() { 2 }); get() }); g() }\n",
    );
    assert!(s_poly_quiet.is_accepted(), "{s_poly_quiet:?}");

    // Two uses of polymorphic runner stay apart.
    let (_, s_reg) = check_labels_off(
        "effect Reg[k] { add(f: k) -> Unit, last() -> k }\n\
         total fn with_reg(init: k, body: () -> r ! {Reg[k] | e}) -> r ! e { handle { body() } state cur = init { add(f) => { cur = f; resume() }, last() => resume(cur) } }\n\
         total fn go() -> Int { let g = with_reg(fn() { 1 }, fn() { add(fn() { while false {}; 2 }); last() }); g() }\n\
         total fn ok() -> Int { let g = with_reg(fn() { 1 }, fn() { add(fn() { 2 }); last() }); g() }\n",
    );
    assert!(s_reg.unsupported.is_empty());
    assert_eq!(owner_names(&s_reg), vec!["go"]);

    // Stored closure and data type carrying row variable.
    let (_, s_stored) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         total fn go() -> Int { let f = fn() { put(fn() { while false {}; 1 }) }; handle { f() } { put(x) => resume(x()) } }\n",
    );
    assert!(s_stored.unsupported.is_empty());
    assert_eq!(owner_names(&s_stored), vec!["go"]);

    let (_, s_data) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         type Work[e] = Work(() -> Int ! e)\n\
         fn doit(w: Work[e]) -> Int ! e { match w { Work(f) => f() } }\n\
         total fn go() -> Int { handle { doit(Work(fn() { put(fn() { while false {}; 1 }) })) } { put(x) => resume(x()) } }\n",
    );
    assert!(s_data.unsupported.is_empty());
    assert_eq!(owner_names(&s_data), vec!["go"]);
}

#[test]
fn written_marks_inside_effect_labels_are_enforced() {
    let (_, s_total_label) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         fn p(f) -> Int ! Bin[total () -> Int] { put(f) }\n\
         fn go() -> Int { handle { p(fn() { while false {}; 1 }) } { put(x) => { total fn t() -> Int { x() }; resume(t()) } } }\n",
    );
    assert!(s_total_label.unsupported.is_empty());
    assert_eq!(owner_names(&s_total_label), vec!["go"]);

    let (_, s_plain_label) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         fn p(f: () -> Int) -> Int ! Bin[() -> Int] { put(f) }\n\
         total fn go() -> Int { handle { p(fn() { 1 }) } { put(x) => resume(x()) } }\n",
    );
    assert!(s_plain_label.unsupported.is_empty());
    assert_eq!(owner_names(&s_plain_label), vec!["go"]);
    assert_eq!(s_plain_label.objections[0].seed.kind, SeedKind::WrittenFn);

    let (_, s_own_label_plain) = check_labels_off(
        "effect Cell[a] { take() -> a }\n\
         total fn t() -> Int ! Cell[() -> Int] { take()() }\n",
    );
    assert!(s_own_label_plain.unsupported.is_empty());
    assert_eq!(owner_names(&s_own_label_plain), vec!["t"]);
    assert_eq!(s_own_label_plain.objections[0].seed.kind, SeedKind::WrittenFn);

    let (_, s_resume_breaks) = check_labels_off(
        "effect Cell[a] { take() -> a }\n\
         total fn t() -> Int ! Cell[total () -> Int] { take()() }\n\
         fn go() -> Int { let g = handle { t() } { take() => resume(fn() { while false {}; 1 }) }; g }\n",
    );
    assert!(s_resume_breaks.unsupported.is_empty());
    assert_eq!(owner_names(&s_resume_breaks), vec!["go"]);

    let (_, s_resume_ok) = check_labels_off(
        "effect Cell[a] { take() -> a }\n\
         total fn t() -> Int ! Cell[total () -> Int] { take()() }\n\
         total fn go() -> Int { handle { t() } { take() => resume(fn() { 1 }) } }\n",
    );
    assert!(s_resume_ok.is_accepted(), "{s_resume_ok:?}");

    let (_, s_two_perf) = check_labels_off(
        "effect Cell[a] { take() -> a, give(x: a) -> Unit }\n\
         fn a() -> Unit ! Cell[() -> Int] { give(fn() { 1 }) }\n\
         fn w() ! Cell[() -> Int] { let f = take(); let _ = f }\n\
         total fn go() -> Int { var s = 0; handle { a(); w(); 1 } { take() => resume(fn() { 1 }), give(x) => { let _ = x(); resume() } } }\n",
    );
    assert!(s_two_perf.unsupported.is_empty());
    assert_eq!(owner_names(&s_two_perf), vec!["go"]);
    assert_eq!(s_two_perf.objections[0].seed.kind, SeedKind::WrittenFn);

    let (_, s_struct_field) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         struct Job { run: total () -> Int ! Bin[total () -> Int] }\n\
         total fn go() -> Int { let j = Job { run: fn() { put(fn() { while false {}; 1 }) } }; handle { let r = j.run; r() } { put(x) => resume(x()) } }\n",
    );
    assert!(s_struct_field.unsupported.is_empty());
    assert_eq!(owner_names(&s_struct_field), vec!["go"]);

    let (_, s_param_loops) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         total fn run(f: () -> Int ! {Bin[total () -> Int] | e}) -> Int ! e { handle { f() } { put(x) => resume(x()) } }\n\
         total fn go() -> Int { run(fn() { put(fn() { while false {}; 1 }) }) }\n",
    );
    assert!(s_param_loops.unsupported.is_empty());
    assert_eq!(owner_names(&s_param_loops), vec!["go"]);

    let (_, s_param_quiet) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         total fn run(f: () -> Int ! {Bin[total () -> Int] | e}) -> Int ! e { handle { f() } { put(x) => resume(x()) } }\n\
         total fn go() -> Int { run(fn() { put(fn() { 1 }) }) }\n",
    );
    assert!(s_param_quiet.is_accepted(), "{s_param_quiet:?}");
}

#[test]
fn nested_and_separate_parametric_handlers_stay_isolated() {
    let (_, s_nested) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         total fn go() -> Int { handle { handle { put(fn() { 1 }) } { put(x) => resume(x()) } + put(fn() { while false {}; 1 }) } { put(g) => resume(1) } }\n",
    );
    assert!(s_nested.is_accepted(), "{s_nested:?}");

    let (_, s_mask_ok) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         fn shield(f: () -> Int ! e) -> Int ! e { handle { f() + put(fn() { 1 }) } { put(x) => resume(x()) } }\n\
         total fn go() -> Int { handle { shield(fn() { put(fn() { while false {}; 1 }) }) } { put(x) => resume(1) } }\n",
    );
    assert!(s_mask_ok.is_accepted(), "{s_mask_ok:?}");

    let (_, s_mask_loops) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         fn shield(f: () -> Int ! e) -> Int ! e { handle { f() + put(fn() { 1 }) } { put(x) => resume(1) } }\n\
         total fn go() -> Int { handle { shield(fn() { put(fn() { while false {}; 1 }) }) } { put(x) => resume(x()) } }\n",
    );
    assert!(s_mask_loops.unsupported.is_empty());
    assert_eq!(owner_names(&s_mask_loops), vec!["go"]);

    let (_, s_behind) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         fn inner(f: () -> Int ! {Bin[() -> Int] | e}) -> Int ! e { handle { f() } { put(x) => resume(1) } }\n\
         total fn go() -> Int { handle { inner(fn() { put(fn() { while false {}; 1 }) }) + put(fn() { 1 }) } { put(x) => resume(x()) } }\n",
    );
    assert!(s_behind.is_accepted(), "{s_behind:?}");

    // `swap2` passes two labels of one effect on in the other order: what is put as a
    // function reaches the handler that takes functions, which runs it or does not.
    let swapped = "\
effect Bin[a] { put(x: a) -> Int }
fn swap2(f: () -> Int ! {Bin[b], Bin[a] | e}) -> Int ! {Bin[a], Bin[b] | e} { f() }
fn ints(f: () -> Int ! {Bin[Int] | e}) -> Int ! e { handle { f() } { put(x) => resume(x) } }
fn fns(f: () -> Int ! {Bin[() -> Int]}) -> Int { handle { f() } { put(x) => resume(x()) } }
total fn go() -> Int { fns(fn() { ints(fn() { swap2(fn() { put(fn() { while false {}; 1 }) + put(1) }) }) }) }
";
    let (_, s_swap_runs) = check_labels_off(swapped);
    assert!(s_swap_runs.unsupported.is_empty(), "{s_swap_runs:?}");
    assert_eq!(owner_names(&s_swap_runs), vec!["go"]);
    let (_, s_swap_drops) = check_labels_off(&swapped.replace("resume(x())", "resume(1)"));
    assert!(s_swap_drops.is_accepted(), "{s_swap_drops:?}");

    // Two uses, two handlers, and two performers stay separate.
    let (_, s_two_uses) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         total fn runp(f: () -> Int ! {Bin[() -> Int ! e] | e}) -> Int ! e where OneShot[e] { handle { f() } { put(x) => resume(x()) } }\n\
         fn a() -> Int { runp(fn() { put(fn() { while false {}; 1 }) }) }\n\
         total fn b() -> Int { runp(fn() { put(fn() { 1 }) }) }\n",
    );
    assert!(s_two_uses.is_accepted(), "{s_two_uses:?}");

    let (_, s_two_handles) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         fn go() -> Int { let p = handle { put(fn() { while false {}; 1 }) } { put(x) => resume(x()) }; total fn t() -> Int { handle { put(fn() { 1 }) } { put(x) => resume(x()) } }; p + t() }\n",
    );
    assert!(s_two_handles.is_accepted(), "{s_two_handles:?}");

    let (_, s_two_perfs) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         fn p(f) { put(f) }\n\
         fn go() -> Int { let q = handle { p(fn() { while false {}; 1 }) } { put(x) => resume(x()) }; total fn t() -> Int { handle { p(fn() { 1 }) } { put(x) => resume(x()) } }; q + t() }\n",
    );
    assert!(s_two_perfs.is_accepted(), "{s_two_perfs:?}");
}

#[test]
fn parametric_operation_as_value_under_with_and_in_callbacks() {
    for src in [
        "effect Bin[a] { put(x: a) -> Int }\nfn app(k, v) { k(v) }\ntotal fn go() -> Int { handle { app(put, fn() { while false {}; 1 }) } { put(x) => resume(x()) } }\n",
        "effect Bin[a] { put(x: a) -> Int }\ntotal fn go() -> Int { handle { let p = put; p(fn() { while false {}; 1 }) } { put(x) => resume(x()) } }\n",
        "effect Bin[a] { put(x: a) -> Int }\ntotal fn runs(k: () -> a ! e) -> a ! e { k() }\ntotal fn go() -> Int { handle { with runs(); put(fn() { while false {}; 1 }) } { put(x) => resume(x()) } }\n",
        "effect Bin[a] { put(x: a) -> Int }\ntotal fn go() -> Int { handle { let p = fn(f) { put(f) }; p(fn() { while false {}; 1 }) } { put(x) => resume(x()) } }\n",
        "effect Bin[a] { put(x: a) -> Int }\ntotal fn go() -> Int { handle { let ys = map([1, 2], fn(n) { put(fn() { while false {}; n }) }); 1 } { put(x) => resume(x()) } }\n",
        "effect Bin[a] { put(x: a) -> Int }\ntotal fn go() -> Int { handle { for n in [1, 2] { let _ = put(fn() { while false {}; n }) }; 1 } { put(x) => resume(x()) } }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.unsupported.is_empty(), "unexpected unsupported for {src}: {:?}", s.unsupported);
        assert_eq!(owner_names(&s), vec!["go"], "wrong owners for {src}");
    }
}

#[test]
fn parametric_label_with_type_params_rows_tuples_and_shared_params() {
    let (_, s_generic_arg) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         fn p(f: a) -> Int ! Bin[a] { put(f) }\n\
         total fn go() -> Int { handle { p(fn() { while false {}; 1 }) } { put(x) => resume(x()) } }\n",
    );
    assert_eq!(owner_names(&s_generic_arg), vec!["go"]);

    let (_, s_generic_ret) = check_labels_off(
        "effect Cell[a] { take() -> a }\n\
         total fn t() -> a ! Cell[a] { take() }\n\
         total fn go() -> Int { let g = handle { t() } { take() => resume(fn() { while false {}; 1 }) }; g() }\n",
    );
    assert_eq!(owner_names(&s_generic_ret), vec!["go"]);

    // Effect parameterized by an effect row.
    let (_, s_row_param) = check_labels_off(
        "effect R[e] { ctl wrap(f: () -> Int ! e) -> (() -> Int ! e) }\n\
         fn go() -> Int { handle { let g = wrap(fn() { 1 }); total fn t() -> Int { g() }; t() } { wrap(f) => resume(fn() { while false {}; f() }) } }\n",
    );
    assert_eq!(owner_names(&s_row_param), vec!["t"]);

    // Record inside tuple in label argument.
    let (_, s_rec_tup) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         total fn go() -> Int { handle { put((1, {f: fn() { while false {}; 1 }})) } { put(x) => { let (n, r) = x; let g = r.f; resume(g()) } } }\n",
    );
    assert_eq!(owner_names(&s_rec_tup), vec!["go"]);

    // What two type parameters stand for stays apart, unless a clause passes a
    // value of the one on as the other.
    let (_, s_two_ok) = check_labels_off(
        "effect Two[a, b] { ctl put(x: a) -> b }\n\
         total fn go() -> Int { let g = handle { let r = put(fn() { while false {}; 1 }); r } { put(x) => resume(fn() { 1 }) }; g() }\n",
    );
    assert!(s_two_ok.is_accepted(), "{s_two_ok:?}");

    let (_, s_two_same) = check_labels_off(
        "effect Two[a, b] { ctl put(x: a) -> b }\n\
         total fn go() -> Int { let g = handle { let r = put(fn() { while false {}; 1 }); r } { put(x) => resume(x) }; g() }\n",
    );
    assert!(s_two_same.unsupported.is_empty(), "{s_two_same:?}");
    assert_eq!(owner_names(&s_two_same), vec!["go"]);

    // One type parameter shared across two values merges their qualifiers.
    let (_, s_shared_pair) = check_labels_off(
        "effect Pr[a] { put(x: (a, a)) -> Int }\n\
         total fn go() -> Int { handle { put((fn() { while false {}; 1 }, fn() { 2 })) } { put((p, q)) => resume(q()) } }\n",
    );
    assert_eq!(owner_names(&s_shared_pair), vec!["go"]);

    let (_, s_shared_pick) = check_labels_off(
        "effect Pick[a] { multi pick(x: a, y: a) -> a }\n\
         total fn go() -> Int { let g = handle { pick(fn() { 1 }, fn() { while false {}; 2 }) } { pick(x, y) => { let _ = resume(x); resume(x) } }; g() }\n",
    );
    assert_eq!(owner_names(&s_shared_pick), vec!["go"]);
}

#[test]
fn parametric_clause_operands_under_open_and_closed_local_owners_and_storage() {
    // Open local total fn over parametric operand counts operand as handed in.
    for src in [
        "effect Bin[a] { put(x: a) -> Int }\nfn go() -> Int { handle { put(fn() { while false {}; 1 }) } { put(x) => { total fn t() { x() }; resume(t()) } } }\n",
        "effect Bin[a] { put(x: a) -> Int }\nfn p() { put(fn() { while false {}; 1 }) }\nfn go() -> Int { handle { p() } { put(x) => { total fn t() { x() }; resume(t()) } } }\n",
        "effect Bin[a] { put(x: a) -> Int }\nfn p(n, f) { if n == 0 { put(f) } else { q(n - 1, f) } }\nfn q(n, f) { p(n, f) }\nfn go() -> Int { handle { p(1, fn() { while false {}; 1 }) } { put(x) => { total fn t() { x() }; resume(t()) } } }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }

    // Closed local total fn blames the function holding the handle.
    let (_, s_closed) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         fn go() -> Int { handle { put(fn() { while false {}; 1 }) } { put(x) => { total fn t() -> Int { x() }; resume(t()) } } }\n",
    );
    assert_eq!(owner_names(&s_closed), vec!["go"]);

    // Operand stored in outer var or returned from handle.
    let (_, s_var) = check_labels_off(
        "effect Bin[a] { ctl put(x: a) -> Int }\n\
         fn spin() -> Int { while false {}; 1 }\n\
         fn go() -> Int { var g = fn() { 1 }; let n = handle { put(spin) } { put(x) => { g = x; resume(1) } }; let h = g; total fn t() -> Int { h() }; t() }\n",
    );
    assert_eq!(owner_names(&s_var), vec!["t"]);

    let (_, s_ret) = check_labels_off(
        "effect Bin[a] { ctl put(x: a) -> Int }\n\
         total fn go() -> Int { let g = handle { let _ = put(fn() { while false {}; 1 }); fn() { 1 } } { put(x) => { let _ = resume(1); x } }; g() }\n",
    );
    assert_eq!(owner_names(&s_ret), vec!["go"]);
}

#[test]
fn named_parametric_handlers_and_unnamed_coexistence() {
    let (_, s_ok) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         total fn go() -> Int { handle { h.put(fn() { while false {}; 1 }) } as h { put(x) => resume(1) } }\n",
    );
    assert!(s_ok.is_accepted(), "{s_ok:?}");

    let (_, s_loops) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         total fn go() -> Int { handle { h.put(fn() { while false {}; 1 }) } as h { put(x) => resume(x()) } }\n",
    );
    assert_eq!(owner_names(&s_loops), vec!["go"]);

    let (_, s_cap_closure) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         fn app(f) { f() }\n\
         total fn go() -> Int { handle { app(fn() { h.put(fn() { while false {}; 1 }) }) } as h { put(x) => resume(x()) } }\n",
    );
    assert_eq!(owner_names(&s_cap_closure), vec!["go"]);

    let (_, s_cap_ret) = check_labels_off(
        "effect Cell[a] { take() -> a }\n\
         total fn go() -> Int { let g = handle { h.take() } as h { take() => resume(fn() { while false {}; 1 }) }; g() }\n",
    );
    assert_eq!(owner_names(&s_cap_ret), vec!["go"]);

    // Named handler does not enter the effect row, so unnamed operations pass around it.
    let (_, s_coexist_ok) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         total fn go() -> Int { handle { handle { h.put(1) + put(fn() { while false {}; 1 }) } as h { put(x) => resume(x) } } { put(x) => resume(1) } }\n",
    );
    assert!(s_coexist_ok.is_accepted(), "{s_coexist_ok:?}");

    let (_, s_coexist_loops) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         total fn go() -> Int { handle { handle { h.put(1) + put(fn() { while false {}; 1 }) } as h { put(x) => resume(x) } } { put(x) => resume(x()) } }\n",
    );
    assert_eq!(owner_names(&s_coexist_loops), vec!["go"]);
}

#[test]
fn operation_on_a_handle_that_never_arrives_reads_recorded_handle_type() {
    // `k` never arrives; it is qualified from its recorded handle type with no
    // flow into it, so performing on `k` works without reporting a missing handle.
    for body in [
        "let f = fn() { let k = { return 2 }; let both = [h, k]; k.put(fn() { 1 }) }; f()",
        "let f = fn() { let t = ({ return 2 }, 1); let both = [t, (h, 1)]; t.0.put(fn() { 1 }) }; f()",
        "for i in [1, 2] { let k = { break }; let both = [h, k]; let _ = k.put(fn() { 1 }); }; 1",
        "let k = throw(\"x\"); let both = [h, k]; k.put(fn() { 1 })",
    ] {
        let src = format!(
            "effect Bin[a] {{ put(x: a) -> Int }}\n\
             fn go() -> Int ! Throw[String] {{ handle {{ {body} }} as h {{ put(x) => resume(x()) }} }}\n"
        );
        let (_, s) = check_labels_off(&src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }

    // Derived `Show` over an array of `W[() -> Int]` is followed into its
    // parts, so this is accepted. A handle that is plain because of a form
    // the pass reports (a nested data type, `derived_fn_instance`) gets no
    // second report.
    let (_, s_after) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         type W[t] = W(t)\n\
         impl Show[W[total () -> Int]] { fn show(x) { let W(a) = x; \"{a()}\" } }\n\
         fn pass(u: Unit, cb: () -> a) -> a { cb() }\n\
         fn go() -> Int { handle { let k = { with pass({ let _ = show([W(fn() { 1 })]); () }); h }; k.put(fn() { 1 }) } as h { put(x) => resume(x()) } }\n",
    );
    assert!(s_after.is_accepted(), "expected accepted, got {s_after:?}");
    let (_, s_after_unsup) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         type W[t] = W(t)\n\
         impl Show[W[total () -> Int]] { fn show(x) { let W(a) = x; \"{a()}\" } }\n\
         type Nest[a] = NLeaf(a) | NStep(Nest[(a, a)])\n\
         fn pass(u: Unit, cb: () -> a) -> a { cb() }\n\
         fn go() -> Int { handle { let k = { with pass({ let _ = show(NLeaf(W(fn() { 1 }))); () }); h }; k.put(fn() { 1 }) } as h { put(x) => resume(x()) } }\n",
    );
    let kinds_after: Vec<&str> = s_after_unsup.unsupported.iter().map(|u| u.kind).collect();
    assert_eq!(kinds_after, vec!["derived_fn_instance"]);
    let (_, s_for_bound) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         fn pass(u: Unit, cb: () -> a) -> a { cb() }\n\
         fn go(xs: c) -> Int where Iterable[c] { handle { let k = { with pass({ for _ in xs {} }); h }; k.put(fn() { 1 }) } as h { put(x) => resume(x()) } }\n",
    );
    assert!(s_for_bound.is_accepted(), "expected accepted, got {s_for_bound:?}");

    // Named arguments on a capability operation reorder into the right parameter.
    let (_, s_named) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         effect Pass { pass(x: a, y: Int) -> a }\n\
         fn go() -> Int { handle { handle { let k = p.pass(y: 1, x: h); k.put(fn() { 1 }) } as p { pass(x, y) => resume(x) } } as h { put(x) => resume(x()) } }\n",
    );
    assert!(s_named.is_accepted(), "expected accepted, got {s_named:?}");

    // An effect without parameters has no label to hand to a handle, so its
    // operation is read as the bare one: the clause's loop counts where the
    // `handle` stands.
    for (clause, owners) in [("resume(1)", vec![]), ("{ while false {}; resume(1) }", vec!["go"])] {
        let src = format!(
            "effect Tick {{ ctl tick() -> Int }}\n\
             total fn go() -> Int {{ handle {{ let f = fn() {{ let k = {{ return 2 }}; let both = [h, k]; k.tick() }}; f() }} as h {{ tick() => {clause} }} }}\n"
        );
        let (_, s) = check_labels_off(&src);
        assert!(s.unsupported.is_empty(), "{s:?}");
        assert_eq!(owner_names(&s), owners, "for:\n{src}");
    }

    // A branch that never arrives leaves the handle of the other branch.
    let (_, s_branch) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         total fn go(c: Bool) -> Int ! Throw[String] { handle { let k = if c { throw(\"x\") } else { h }; k.put(fn() { while false {}; 1 }) } as h { put(x) => resume(x()) } }\n",
    );
    assert!(s_branch.unsupported.is_empty(), "{s_branch:?}");
    assert_eq!(owner_names(&s_branch), vec!["go"]);
}

#[test]
fn throw_operations_conversion_and_explicit_throw_handler() {
    let (_, s_quiet) = check_labels_off(
        "total fn f(c: Bool) -> Int ! Throw[String] { if c { throw(\"x\") } else { 1 } }\n",
    );
    assert!(s_quiet.is_accepted(), "{s_quiet:?}");

    let (_, s_converted) = check_labels_off(
        "total fn go() -> Int ! Throw[Error] { throw(\"x\") }\n",
    );
    assert!(s_converted.is_accepted(), "{s_converted:?}");

    let (_, s_handled) = check_labels_off(
        "total fn go() -> Int { handle { throw(fn() { while false {}; 1 }) } { throw(e) => e() } }\n",
    );
    assert!(s_handled.unsupported.is_empty());
    assert_eq!(owner_names(&s_handled), vec!["go"]);
}

#[test]
fn clauses_return_and_finally_perform_outer_parametric_effects() {
    for src in [
        "effect Bin[a] { put(x: a) -> Int }\neffect Asc { ctl asc() -> Int }\ntotal fn go() -> Int { handle { handle { asc() } { asc() => resume(put(fn() { while false {}; 1 })) } } { put(x) => resume(x()) } }\n",
        "effect Bin[a] { put(x: a) -> Int }\neffect Asc { ctl asc() -> Int }\ntotal fn go() -> Int { handle { handle { asc() } { asc() => resume(1), return(x) => put(fn() { while false {}; x }) } } { put(x) => resume(x()) } }\n",
        "effect Bin[a] { put(x: a) -> Int }\neffect Asc { ctl asc() -> Int }\ntotal fn go() -> Int { handle { handle { asc() } { asc() => resume(1), finally => { let _ = put(fn() { while false {}; 1 }); () } } } { put(x) => resume(x()) } }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.unsupported.is_empty(), "unexpected unsupported for {src}: {:?}", s.unsupported);
        assert_eq!(owner_names(&s), vec!["go"]);
    }
}

#[test]
fn user_effect_shadowing_throw_is_handled_as_user_effect() {
    let (_, s) = check_labels_off(
        "effect Throw[e] { throw(err: e) -> Never }\n\
         total fn go() -> Int { handle { throw(fn() { while false {}; 1 }) } { throw(e) => e() } }\n",
    );
    assert!(s.unsupported.is_empty());
    assert_eq!(owner_names(&s), vec!["go"]);
}


#[test]
fn reordered_function_value_labels_match_by_identity() {
    let prelude = "\
effect Slot[t, f] { multi put(tag: t, x: f) -> Int }
fn loops() { while false {}; 1 }
fn quiet() { 1 }
fn int_out(f: () -> Int ! {Slot[Int, a] | e}, other: a) -> a ! e { handle { let _ = f(); other } { put(t, x) => x } }
fn text_drop(f: () -> a ! {Slot[String, b] | e}) -> a ! e { handle { f() } { put(t, x) => resume(0) } }
";
    // Reordered value vs same-order control, looping vs finishing.
    let turn_val = format!(
        "{prelude}\
fn turn(f: () -> Int ! {{Slot[Int, () -> Int ! e], Slot[String, () -> Int ! e]}}) -> Int ! {{Slot[String, () -> Int ! e], Slot[Int, () -> Int ! e]}} {{ let g: () -> Int ! {{Slot[String, () -> Int ! e], Slot[Int, () -> Int ! e]}} = f; g() }}
total fn go() -> Int {{ let k = text_drop(fn() {{ int_out(fn() {{ turn(fn() {{ put(0, loops) + put(\"s\", quiet) }}) }}, quiet) }}); k() }}
"
    );
    assert_eq!(owner_names(&check_labels_off(&turn_val).1), vec!["go"]);

    let turn_val_ok = format!(
        "{prelude}\
fn turn(f: () -> Int ! {{Slot[Int, () -> Int ! e], Slot[String, () -> Int ! e]}}) -> Int ! {{Slot[String, () -> Int ! e], Slot[Int, () -> Int ! e]}} {{ let g: () -> Int ! {{Slot[String, () -> Int ! e], Slot[Int, () -> Int ! e]}} = f; g() }}
total fn go() -> Int {{ let k = text_drop(fn() {{ int_out(fn() {{ turn(fn() {{ put(0, quiet) + put(\"s\", loops) }}) }}, quiet) }}); k() }}
"
    );
    assert!(check_labels_off(&turn_val_ok).1.is_accepted());

    let same_val = format!(
        "{prelude}\
fn turn(f: () -> Int ! {{Slot[Int, () -> Int ! e], Slot[String, () -> Int ! e]}}) -> Int ! {{Slot[Int, () -> Int ! e], Slot[String, () -> Int ! e]}} {{ let g = f; g() }}
total fn go() -> Int {{ let k = text_drop(fn() {{ int_out(fn() {{ turn(fn() {{ put(0, loops) + put(\"s\", quiet) }}) }}, quiet) }}); k() }}
"
    );
    assert_eq!(owner_names(&check_labels_off(&same_val).1), vec!["go"]);

    let same_val_ok = format!(
        "{prelude}\
fn turn(f: () -> Int ! {{Slot[Int, () -> Int ! e], Slot[String, () -> Int ! e]}}) -> Int ! {{Slot[Int, () -> Int ! e], Slot[String, () -> Int ! e]}} {{ let g = f; g() }}
total fn go() -> Int {{ let k = text_drop(fn() {{ int_out(fn() {{ turn(fn() {{ put(0, quiet) + put(\"s\", loops) }}) }}, quiet) }}); k() }}
"
    );
    assert!(check_labels_off(&same_val_ok).1.is_accepted());

    // Reordered at a parameter position.
    let turn_param = format!(
        "{prelude}\
fn turn(f: () -> Int ! {{Slot[String, () -> Int ! e], Slot[Int, () -> Int ! e]}}) -> Int ! {{Slot[Int, () -> Int ! e], Slot[String, () -> Int ! e]}} {{ f() }}
fn hand(f: () -> Int ! {{Slot[Int, () -> Int ! e], Slot[String, () -> Int ! e]}}) -> Int ! {{Slot[Int, () -> Int ! e], Slot[String, () -> Int ! e]}} {{ turn(f) }}
total fn go() -> Int {{ let k = text_drop(fn() {{ int_out(fn() {{ hand(fn() {{ put(0, loops) + put(\"s\", quiet) }}) }}, quiet) }}); k() }}
"
    );
    assert_eq!(owner_names(&check_labels_off(&turn_param).1), vec!["go"]);

    let turn_param_ok = format!(
        "{prelude}\
fn turn(f: () -> Int ! {{Slot[String, () -> Int ! e], Slot[Int, () -> Int ! e]}}) -> Int ! {{Slot[Int, () -> Int ! e], Slot[String, () -> Int ! e]}} {{ f() }}
fn hand(f: () -> Int ! {{Slot[Int, () -> Int ! e], Slot[String, () -> Int ! e]}}) -> Int ! {{Slot[Int, () -> Int ! e], Slot[String, () -> Int ! e]}} {{ turn(f) }}
total fn go() -> Int {{ let k = text_drop(fn() {{ int_out(fn() {{ hand(fn() {{ put(0, quiet) + put(\"s\", loops) }}) }}, quiet) }}); k() }}
"
    );
    assert!(check_labels_off(&turn_param_ok).1.is_accepted());

    // Reordered over distinct type-parameter constructors.
    let turn_heads = "\
effect Slot[t, f] { multi put(tag: t, x: f) -> Int }
fn loops() { while false {}; 1 }
fn quiet() { 1 }
fn turn(f: () -> Int ! {Slot[Array[a], () -> Int ! e], Slot[(a, b), () -> Int ! e]}) -> Int ! {Slot[(a, b), () -> Int ! e], Slot[Array[a], () -> Int ! e]} { let g: () -> Int ! {Slot[(a, b), () -> Int ! e], Slot[Array[a], () -> Int ! e]} = f; g() }
fn arr_out(f: () -> Int ! {Slot[Array[Int], a] | e}, other: a) -> a ! e { handle { let _ = f(); other } { put(t, x) => x } }
fn pair_drop(f: () -> a ! {Slot[(Int, Int), b] | e}) -> a ! e { handle { f() } { put(t, x) => resume(0) } }
total fn go() -> Int { let k = pair_drop(fn() { arr_out(fn() { turn(fn() { put([1], loops) + put((1, 2), quiet) }) }, quiet) }); k() }
";
    assert_eq!(owner_names(&check_labels_off(turn_heads).1), vec!["go"]);
}

#[test]
fn repeated_identical_labels_preserve_relative_order() {
    let outer_runs = "\
effect Bin[a] { put(x: a) -> Int }
fn keep(f: () -> Int ! {Bin[() -> Int ! e], Bin[() -> Int ! e]}) -> Int ! {Bin[() -> Int ! e], Bin[() -> Int ! e]} { let g: () -> Int ! {Bin[() -> Int ! e], Bin[() -> Int ! e]} = f; g() }
total fn go() -> Int { handle { handle { keep(fn() { put(fn() { while false {}; 1 }) }) } { put(x) => resume(1) } } { put(x) => resume(x()) } }
";
    assert!(check_labels_off(outer_runs).1.is_accepted());

    let inner_runs = "\
effect Bin[a] { put(x: a) -> Int }
fn keep(f: () -> Int ! {Bin[() -> Int ! e], Bin[() -> Int ! e]}) -> Int ! {Bin[() -> Int ! e], Bin[() -> Int ! e]} { let g: () -> Int ! {Bin[() -> Int ! e], Bin[() -> Int ! e]} = f; g() }
total fn go() -> Int { handle { handle { keep(fn() { put(fn() { while false {}; 1 }) }) } { put(x) => resume(x()) } } { put(x) => resume(1) } }
";
    assert_eq!(owner_names(&check_labels_off(inner_runs).1), vec!["go"]);

    // Second of two equal labels stays second through a function value.
    let second_loops = "\
effect Slot[t, f] { multi put(tag: t, x: f) -> Int }
fn loops() { while false {}; 1 }
fn quiet() { 1 }
fn late(n: Int, k: () -> Int ! e) -> Int ! {Slot[Int, () -> Int ! e], Slot[Int, () -> Int ! e]} { let g: () -> Int ! {Slot[_, () -> Int ! e], Slot[Int, () -> Int ! e]} = fn() { put(n, k) }; g() }
fn keep(f: () -> Int ! {Slot[Int, () -> Int ! e], Slot[Int, () -> Int ! e]}) -> Int ! {Slot[Int, () -> Int ! e], Slot[Int, () -> Int ! e]} { let g: () -> Int ! {Slot[Int, () -> Int ! e], Slot[Int, () -> Int ! e]} = f; g() }
total fn go() -> Int { let k = handle { handle { let _ = keep(fn() { late(1, loops) }); quiet } { put(t, x) => quiet } } { put(t, x) => x }; k() }
";
    assert_eq!(owner_names(&check_labels_off(second_loops).1), vec!["go"]);

    let second_ok = "\
effect Slot[t, f] { multi put(tag: t, x: f) -> Int }
fn loops() { while false {}; 1 }
fn quiet() { 1 }
fn late(n: Int, k: () -> Int ! e) -> Int ! {Slot[Int, () -> Int ! e], Slot[Int, () -> Int ! e]} { let g: () -> Int ! {Slot[_, () -> Int ! e], Slot[Int, () -> Int ! e]} = fn() { put(n, k) }; g() }
fn keep(f: () -> Int ! {Slot[Int, () -> Int ! e], Slot[Int, () -> Int ! e]}) -> Int ! {Slot[Int, () -> Int ! e], Slot[Int, () -> Int ! e]} { let g: () -> Int ! {Slot[Int, () -> Int ! e], Slot[Int, () -> Int ! e]} = f; g() }
total fn go() -> Int { let k = handle { handle { let _ = keep(fn() { late(1, loops) }); quiet } { put(t, x) => x } } { put(t, x) => quiet }; k() }
";
    assert!(check_labels_off(second_ok).1.is_accepted());
}

#[test]
fn extra_label_on_wider_row_stays_free() {
    let free_ok = "\
effect Bin[a] { put(x: a) -> Int }
effect Tag[a] { tag(x: a) -> Int }
fn one() { put(fn() { while false {}; 1 }) }
fn wide(f: () -> Int ! {Tag[() -> Int ! e], Bin[() -> Int ! e]}) -> Int ! {Tag[() -> Int ! e], Bin[() -> Int ! e]} { f() }
total fn go() -> Int { handle { handle { wide(one) } { tag(x) => resume(x()) } } { put(x) => resume(1) } }
";
    assert!(check_labels_off(free_ok).1.is_accepted());

    let free_loops = "\
effect Bin[a] { put(x: a) -> Int }
effect Tag[a] { tag(x: a) -> Int }
fn one() { put(fn() { while false {}; 1 }) }
fn wide(f: () -> Int ! {Tag[() -> Int ! e], Bin[() -> Int ! e]}) -> Int ! {Tag[() -> Int ! e], Bin[() -> Int ! e]} { f() }
total fn go() -> Int { handle { handle { wide(one) } { tag(x) => resume(1) } } { put(x) => resume(x()) } }
";
    assert_eq!(owner_names(&check_labels_off(free_loops).1), vec!["go"]);
}

#[test]
fn open_written_row_gaining_labels_keeps_marks_on_written_prefix() {
    let tail_quiet = "\
effect Bin[a] { put(x: a) -> Int }
fn run1(like: () -> Int ! e) { let f: () -> Int ! e = fn() { put(fn() { 1 }) }; f() }
total fn go() -> Int { handle { run1(fn() { 0 }) } { put(x) => resume(x()) } }
";
    assert!(check_labels_off(tail_quiet).1.is_accepted());

    let tail_loops = "\
effect Bin[a] { put(x: a) -> Int }
fn run1(like: () -> Int ! e) { let f: () -> Int ! e = fn() { put(fn() { while false {}; 1 }) }; f() }
total fn go() -> Int { handle { run1(fn() { 0 }) } { put(x) => resume(x()) } }
";
    assert_eq!(owner_names(&check_labels_off(tail_loops).1), vec!["go"]);

    let prefix_mark = "\
effect Bin[a] { put(x: a) -> Int }
effect Tag[a] { tag(x: a) -> Int }
fn run1(like: () -> Int ! e, k, m) { let f: () -> Int ! {Bin[total () -> Int] | e} = fn() { put(k) + tag(m) }; f() }
fn go() -> Int { handle { handle { run1(fn() { 0 }, fn() { while false {}; 1 }, fn() { 1 }) } { put(x) => resume(1) } } { tag(x) => resume(1) } }
";
    assert_eq!(owner_names(&check_labels_off(prefix_mark).1), vec!["go"]);

    let tail_unmarked = "\
effect Bin[a] { put(x: a) -> Int }
effect Tag[a] { tag(x: a) -> Int }
fn run1(like: () -> Int ! e, k, m) { let f: () -> Int ! {Bin[total () -> Int] | e} = fn() { put(k) + tag(m) }; f() }
total fn go() -> Int { handle { handle { run1(fn() { 0 }, fn() { 1 }, fn() { while false {}; 1 }) } { put(x) => resume(x()) } } { tag(x) => resume(1) } }
";
    assert!(check_labels_off(tail_unmarked).1.is_accepted());

    // Prefix and solved tail share one effect at different types.
    let same_eff_loops = "\
effect Slot[t, f] { multi put(tag: t, x: f) -> Int }
fn loops() { while false {}; 1 }
fn quiet() { 1 }
fn text_do(f: () -> Int ! {Slot[String, () -> Int ! e] | e}) -> Int ! e { handle { f() } { put(t, x) => resume(x()) } }
fn int_do(f: () -> Int ! {Slot[Int, () -> Int ! e] | e}) -> Int ! e { handle { f() } { put(t, x) => resume(0) } }
fn run1(like: () -> Int ! e, k: () -> Int ! d, m) { let f: () -> Int ! {Slot[Int, () -> Int ! d] | e} = fn() { put(0, k) + put(\"s\", m) }; f() }
total fn go() -> Int { int_do(fn() { text_do(fn() { run1(fn() { 0 }, quiet, loops) }) }) }
";
    assert_eq!(owner_names(&check_labels_off(same_eff_loops).1), vec!["go"]);

    let same_eff_quiet = "\
effect Slot[t, f] { multi put(tag: t, x: f) -> Int }
fn loops() { while false {}; 1 }
fn quiet() { 1 }
fn text_do(f: () -> Int ! {Slot[String, () -> Int ! e] | e}) -> Int ! e { handle { f() } { put(t, x) => resume(x()) } }
fn int_do(f: () -> Int ! {Slot[Int, () -> Int ! e] | e}) -> Int ! e { handle { f() } { put(t, x) => resume(0) } }
fn run1(like: () -> Int ! e, k: () -> Int ! d, m) { let f: () -> Int ! {Slot[Int, () -> Int ! d] | e} = fn() { put(0, k) + put(\"s\", m) }; f() }
total fn go() -> Int { int_do(fn() { text_do(fn() { run1(fn() { 0 }, loops, quiet) }) }) }
";
    assert!(check_labels_off(same_eff_quiet).1.is_accepted());
}

#[test]
fn row_aliases_unused_closed_labels_and_captured_var_prefix() {
    let alias_loops = "\
effect Bin[a] { put(x: a) -> Int }
effect Tag[a] { tag(x: a) -> Int }
alias Both[e] = {Tag[() -> Int ! e], Bin[total () -> Int]}
total fn run1(f: () -> Int ! {Both[e]}) -> Int ! {Both[e]} { f() }
fn go() -> Int { handle { handle { run1(fn() { put(fn() { while false {}; 1 }) + tag(fn() { 1 }) }) } { put(x) => resume(1) } } { tag(x) => resume(1) } }
";
    assert_eq!(owner_names(&check_labels_off(alias_loops).1), vec!["go"]);

    let alias_other = "\
effect Bin[a] { put(x: a) -> Int }
effect Tag[a] { tag(x: a) -> Int }
alias Both[e] = {Tag[() -> Int ! e], Bin[total () -> Int]}
total fn run1(f: () -> Int ! {Both[e]}) -> Int ! {Both[e]} { f() }
fn go() -> Int { handle { handle { run1(fn() { put(fn() { 1 }) + tag(fn() { while false {}; 1 }) }) } { put(x) => resume(1) } } { tag(x) => resume(1) } }
";
    assert!(check_labels_off(alias_other).1.is_accepted());

    let alias_open = "\
effect Bin[a] { put(x: a) -> Int }
alias Put[e] = {Bin[total () -> Int] | e}
total fn run1(f: () -> Int ! {Put[e]}) -> Int ! e { handle { f() } { put(x) => resume(1) } }
fn go() -> Int { run1(fn() { put(fn() { while false {}; 1 }) }) }
";
    assert_eq!(owner_names(&check_labels_off(alias_open).1), vec!["go"]);

    let alias_dup = "\
effect Bin[a] { put(x: a) -> Int }
effect Tag[a] { tag(x: a) -> Int }
alias Both[e] = {Tag[() -> Int ! e], Bin[() -> Int ! e]}
total fn run1(f: () -> Int ! {Both[e], Bin[() -> Int ! e]}) -> Int ! {Both[e]} { handle { f() } { put(x) => resume(1) } }
total fn go() -> Int { handle { handle { run1(fn() { put(fn() { while false {}; 1 }) + tag(fn() { 1 }) }) } { put(x) => resume(x()) } } { tag(x) => resume(x()) } }
";
    assert!(check_labels_off(alias_dup).1.is_accepted());

    let idle_closed = "\
effect Bin[a] { put(x: a) -> Int }
total fn idle() -> Int ! Bin[total () -> Int] { 1 }
total fn go() -> Int { handle { idle() } { put(x) => resume(x()) } }
";
    assert!(check_labels_off(idle_closed).1.is_accepted());

    let captured_var_ok = "\
effect Bin[a] { put(x: a) -> Int }
total fn go() -> Int { var n = 0; total fn step(k) -> Int ! {Bin[total () -> Int]} { n = n + 1; put(k) }; handle { step(fn() { 1 }) } { put(x) => resume(x()) } }
";
    assert!(check_labels_off(captured_var_ok).1.is_accepted());

    let captured_var_loops = "\
effect Bin[a] { put(x: a) -> Int }
fn go() -> Int { var n = 0; total fn step(k) -> Int ! {Bin[total () -> Int]} { n = n + 1; put(k) }; handle { step(fn() { while false {}; 1 }) } { put(x) => resume(1) } }
";
    assert_eq!(owner_names(&check_labels_off(captured_var_loops).1), vec!["go"]);
}

#[test]
fn marks_in_result_field_operand_var_ascription_and_lambda_rows() {
    let result_row = "\
effect Bin[a] { put(x: a) -> Int }
fn make(k) -> (() -> Int ! {Bin[total () -> Int]}) { fn() { put(k) } }
fn go() -> Int { let g = make(fn() { while false {}; 1 }); handle { g() } { put(x) => resume(1) } }
";
    assert_eq!(owner_names(&check_labels_off(result_row).1), vec!["go"]);

    let field_tail_ok = "\
effect Bin[a] { put(x: a) -> Int }
effect Tag[a] { tag(x: a) -> Int }
struct Job[e] { run: () -> Int ! {Bin[total () -> Int] | e} }
total fn go() -> Int { let j = Job { run: fn() { put(fn() { 1 }) + tag(fn() { while false {}; 1 }) } }; handle { handle { let r = j.run; r() } { put(x) => resume(x()) } } { tag(x) => resume(1) } }
";
    assert!(check_labels_off(field_tail_ok).1.is_accepted());

    let field_tail_loops = "\
effect Bin[a] { put(x: a) -> Int }
effect Tag[a] { tag(x: a) -> Int }
struct Job[e] { run: () -> Int ! {Bin[total () -> Int] | e} }
total fn go() -> Int { let j = Job { run: fn() { put(fn() { 1 }) + tag(fn() { while false {}; 1 }) } }; handle { handle { let r = j.run; r() } { put(x) => resume(x()) } } { tag(x) => resume(x()) } }
";
    assert_eq!(owner_names(&check_labels_off(field_tail_loops).1), vec!["go"]);

    let op_row = "\
effect Bin[a] { put(x: a) -> Int }
effect Q { ctl run(f: () -> Int ! {Bin[total () -> Int]}) -> Int }
fn go() -> Int { handle { handle { run(fn() { put(fn() { while false {}; 1 }) }) } { run(f) => resume(1) } } { put(x) => resume(1) } }
";
    assert_eq!(owner_names(&check_labels_off(op_row).1), vec!["go"]);

    let var_ascribe = "\
effect Bin[a] { put(x: a) -> Int }
fn go() -> Int { var f: () -> Int ! {Bin[total () -> Int]} = fn() { put(fn() { 1 }) }; f = (fn() { put(fn() { while false {}; 1 }) } : () -> Int ! {Bin[() -> Int]}); let g = f; handle { g() } { put(x) => resume(1) } }
";
    let (_, s_va) = check_labels_off(var_ascribe);
    assert_eq!(owner_names(&s_va), vec!["go"]);

    let lam_param = "\
effect Slot[t, f] { multi put(tag: t, x: f) -> Int }
fn loops() { while false {}; 1 }
fn quiet() { 1 }
fn int_out(f: () -> Int ! {Slot[Int, a] | e}, other: a) -> a ! e { handle { let _ = f(); other } { put(t, x) => x } }
fn text_drop(f: () -> a ! {Slot[String, b] | e}) -> a ! e { handle { f() } { put(t, x) => resume(0) } }
fn feed(run: (() -> Int ! {Slot[Int, () -> Int ! e], Slot[String, () -> Int ! e]}) -> Int ! {Slot[Int, () -> Int ! e], Slot[String, () -> Int ! e]}, i: () -> Int ! e, s: () -> Int ! e) -> Int ! {Slot[Int, () -> Int ! e], Slot[String, () -> Int ! e]} { run(fn() { put(0, i) + put(\"s\", s) }) }
fn go() -> Int { let k = text_drop(fn() { int_out(fn() { feed(fn(f: () -> Int ! {Slot[String, _], Slot[Int, total () -> Int]}) { f() }, quiet, loops) }, quiet) }); k() }
";
    assert!(check_labels_off(lam_param).1.is_accepted());

    let wildcard_label = "\
effect Bin[a] { put(x: a) -> Int }
total fn go() -> Int { let g: () -> Int ! {Bin[_]} = fn() { put(fn() { while false {}; 1 }) }; handle { g() } { put(x) => resume(x()) } }
";
    assert_eq!(owner_names(&check_labels_off(wildcard_label).1), vec!["go"]);

    // Mark broken where the value is made: both maker and user are named.
    let broken_at_maker = "\
effect Bin[a] { put(x: a) -> Int }
fn make() -> (() -> Int ! {Bin[total () -> Int]}) { fn() { put(fn() { while false {}; 1 }) } }
fn go() -> Int { let g = make(); handle { g() } { put(x) => resume(1) } }
";
    let mut owners = owner_names(&check_labels_off(broken_at_maker).1);
    owners.sort();
    assert_eq!(owners, vec!["go", "make"]);
}

#[test]
fn label_identity_normalizes_records_inner_rows_aliases_and_unit() {
    let rec_order = "\
effect Bin[a] { put(x: a) -> Int }
fn keep(f: () -> Int ! {Bin[{n: Int, run: () -> Int ! e}]}) -> Int ! {Bin[{run: () -> Int ! e, n: Int}]} { let g: () -> Int ! {Bin[{run: () -> Int ! e, n: Int}]} = f; g() }
total fn go() -> Int { handle { keep(fn() { put({ n: 1, run: fn() { while false {}; 1 } }) }) } { put(x) => resume((x.run)()) } }
";
    assert_eq!(owner_names(&check_labels_off(rec_order).1), vec!["go"]);

    let inner_row_order = "\
effect Bin[a] { put(x: a) -> Int }
effect Tick { tick() -> Int }
effect Tock { tock() -> Int }
fn keep(f: () -> Int ! {Bin[() -> Int ! {Tick, Tock | e}]}) -> Int ! {Bin[() -> Int ! {Tock, Tick | e}]} { let g: () -> Int ! {Bin[() -> Int ! {Tock, Tick | e}]} = f; g() }
total fn go() -> Int { handle { handle { handle { keep(fn() { put(fn() { while false {}; tick() + tock() }) }) } { put(x) => resume(x()) } } { tick() => resume(1) } } { tock() => resume(1) } }
";
    assert_eq!(owner_names(&check_labels_off(inner_row_order).1), vec!["go"]);

    let inner_labels_loops = "\
effect Slot[t, f] { multi put(tag: t, x: f) -> Int }
effect Bin[a] { multi give(x: a) -> Int }
fn loops() { while false {}; 1 }
fn quiet() { 1 }
fn int_out(f: () -> Int ! {Slot[Int, a] | e}, other: a) -> a ! e { handle { let _ = f(); other } { put(t, x) => x } }
fn text_drop(f: () -> a ! {Slot[String, b] | e}) -> a ! e { handle { f() } { put(t, x) => resume(0) } }
fn keep(f: () -> Int ! {Bin[() -> Int ! {Slot[Int, () -> Int ! e], Slot[String, () -> Int ! e]}]}) -> Int ! {Bin[() -> Int ! {Slot[String, () -> Int ! e], Slot[Int, () -> Int ! e]}]} { let g: () -> Int ! {Bin[() -> Int ! {Slot[String, () -> Int ! e], Slot[Int, () -> Int ! e]}]} = f; g() }
total fn go() -> Int { let k = text_drop(fn() { int_out(fn() { handle { keep(fn() { give(fn() { put(0, loops) + put(\"s\", quiet) }) }) } { give(x) => resume(x()) } }, quiet) }); k() }
";
    assert_eq!(owner_names(&check_labels_off(inner_labels_loops).1), vec!["go"]);

    let inner_labels_ok = inner_labels_loops.replace("put(0, loops) + put(\"s\", quiet)", "put(0, quiet) + put(\"s\", loops)");
    assert!(check_labels_off(&inner_labels_ok).1.is_accepted());

    let alias_in_label = "\
effect Bin[a] { put(x: a) -> Int }
alias Thunk[e] = () -> Int ! e
fn keep(f: () -> Int ! {Bin[Thunk[e]]}) -> Int ! {Bin[() -> Int ! e]} { let g: () -> Int ! {Bin[() -> Int ! e]} = f; g() }
total fn go() -> Int { handle { keep(fn() { put(fn() { while false {}; 1 }) }) } { put(x) => resume(x()) } }
";
    assert_eq!(owner_names(&check_labels_off(alias_in_label).1), vec!["go"]);

    let row_var_and_tail_loops = "\
effect Slot[t, f] { multi put(tag: t, x: f) -> Int }
fn loops() { while false {}; 1 }
fn quiet() { 1 }
fn turn(f: () -> Int ! {Slot[Int, () -> Int ! e], Slot[String, () -> Int ! e] | e}) -> Int ! {Slot[String, () -> Int ! e], Slot[Int, () -> Int ! e] | e} { let g: () -> Int ! {Slot[String, () -> Int ! e], Slot[Int, () -> Int ! e] | e} = f; g() }
fn int_out(f: () -> Int ! {Slot[Int, a] | e}, other: a) -> a ! e { handle { let _ = f(); other } { put(t, x) => x } }
fn text_drop(f: () -> a ! {Slot[String, b] | e}) -> a ! e { handle { f() } { put(t, x) => resume(0) } }
total fn go() -> Int { let k = text_drop(fn() { int_out(fn() { turn(fn() { put(0, loops) + put(\"s\", quiet) }) }, quiet) }); k() }
";
    assert_eq!(owner_names(&check_labels_off(row_var_and_tail_loops).1), vec!["go"]);

    let row_var_and_tail_ok = row_var_and_tail_loops.replace("put(0, loops) + put(\"s\", quiet)", "put(0, quiet) + put(\"s\", loops)");
    assert!(check_labels_off(&row_var_and_tail_ok).1.is_accepted());

    let unit_tuple_loops = "\
effect Slot[t, f] { multi put(tag: t, x: f) -> Int }
fn loops() { while false {}; 1 }
fn quiet() { 1 }
fn turn(f: () -> Int ! {Slot[(), () -> Int ! e], Slot[(Int, ()), () -> Int ! e]}) -> Int ! {Slot[(Int, ()), () -> Int ! e], Slot[(), () -> Int ! e]} { let g: () -> Int ! {Slot[(Int, ()), () -> Int ! e], Slot[(), () -> Int ! e]} = f; g() }
fn unit_out(f: () -> Int ! {Slot[(), a] | e}, other: a) -> a ! e { handle { let _ = f(); other } { put(t, x) => x } }
fn pair_drop(f: () -> a ! {Slot[(Int, ()), b] | e}) -> a ! e { handle { f() } { put(t, x) => resume(0) } }
total fn go() -> Int { let k = pair_drop(fn() { unit_out(fn() { turn(fn() { put((), loops) + put((1, ()), quiet) }) }, quiet) }); k() }
";
    assert_eq!(owner_names(&check_labels_off(unit_tuple_loops).1), vec!["go"]);

    let unit_tuple_ok = unit_tuple_loops.replace("put((), loops) + put((1, ()), quiet)", "put((), quiet) + put((1, ()), loops)");
    assert!(check_labels_off(&unit_tuple_ok).1.is_accepted());

    let data_row_arg_loops = "\
effect Slot[t, f] { multi put(tag: t, x: f) -> Int }
effect Bin[a] { multi give(x: a) -> Int }
type Job[e] = Job(() -> Int ! e)
fn loops() { while false {}; 1 }
fn quiet() { 1 }
fn int_out(f: () -> Int ! {Slot[Int, a] | e}, other: a) -> a ! e { handle { let _ = f(); other } { put(t, x) => x } }
fn text_drop(f: () -> a ! {Slot[String, b] | e}) -> a ! e { handle { f() } { put(t, x) => resume(0) } }
fn pick(n: Int, a: c, b: c) -> c { if n == 0 { a } else { b } }
total fn go() -> Int { let k = text_drop(fn() { int_out(fn() { let j1 = Job(fn() { put(0, loops) + put(\"s\", quiet) }); let j2 = Job(fn() { put(\"s\", quiet) + put(0, loops) }); let _ = pick(0, j1, j2); let f1 = fn() { give(j1) }; let f2 = fn() { give(j2) }; let g = pick(0, f1, f2); handle { g() } { give(j) => { let Job(f) = j; resume(f()) } } }, quiet) }); k() }
";
    assert_eq!(owner_names(&check_labels_off(data_row_arg_loops).1), vec!["go"]);

    let data_row_arg_ok = "\
effect Slot[t, f] { multi put(tag: t, x: f) -> Int }
effect Bin[a] { multi give(x: a) -> Int }
type Job[e] = Job(() -> Int ! e)
fn loops() { while false {}; 1 }
fn quiet() { 1 }
fn int_out(f: () -> Int ! {Slot[Int, a] | e}, other: a) -> a ! e { handle { let _ = f(); other } { put(t, x) => x } }
fn text_drop(f: () -> a ! {Slot[String, b] | e}) -> a ! e { handle { f() } { put(t, x) => resume(0) } }
fn pick(n: Int, a: c, b: c) -> c { if n == 0 { a } else { b } }
total fn go() -> Int { let k = text_drop(fn() { int_out(fn() { let j1 = Job(fn() { put(0, quiet) + put(\"s\", loops) }); let j2 = Job(fn() { put(\"s\", loops) + put(0, quiet) }); let _ = pick(0, j1, j2); let f1 = fn() { give(j1) }; let f2 = fn() { give(j2) }; let g = pick(0, f1, f2); handle { g() } { give(j) => { let Job(f) = j; resume(f()) } } }, quiet) }); k() }
";
    assert!(check_labels_off(data_row_arg_ok).1.is_accepted());
}

#[test]
fn summary_copies_preserve_links_and_instantiate_label_identities() {
    // Labels that become one type at a use preserve the definition's own links.
    let become_one_loops = "\
effect Slot[t, f] { multi put(tag: t, x: f) -> Int }
fn loops() { while false {}; 1 }
fn quiet() { 1 }
fn swap2(f: () -> Int ! {Slot[a, () -> Int ! e], Slot[Int, () -> Int ! e]}) -> Int ! {Slot[Int, () -> Int ! e], Slot[a, () -> Int ! e]} { f() }
total fn go() -> Int { let k = handle { handle { let _ = swap2(fn() { put(0, loops) }); quiet } { put(t, x) => quiet } } { put(t, x) => x }; k() }
";
    assert_eq!(owner_names(&check_labels_off(become_one_loops).1), vec!["go"]);

    let become_one_ok = "\
effect Slot[t, f] { multi put(tag: t, x: f) -> Int }
fn loops() { while false {}; 1 }
fn quiet() { 1 }
fn swap2(f: () -> Int ! {Slot[a, () -> Int ! e], Slot[Int, () -> Int ! e]}) -> Int ! {Slot[Int, () -> Int ! e], Slot[a, () -> Int ! e]} { f() }
total fn go() -> Int { let k = handle { handle { let _ = swap2(fn() { put(0, loops) }); quiet } { put(t, x) => x } } { put(t, x) => quiet }; k() }
";
    assert!(check_labels_off(become_one_ok).1.is_accepted());

    // Copy at one type twice preserves order.
    let same_twice_ok = "\
effect Slot[t, f] { multi put(tag: t, x: f) -> Int }
fn loops() { while false {}; 1 }
fn quiet() { 1 }
fn hold(f: () -> Int ! {Slot[a, () -> Int ! e], Slot[b, () -> Int ! e]}) -> (() -> Int ! {Slot[a, () -> Int ! e], Slot[b, () -> Int ! e]}) { let g: () -> Int ! {Slot[a, () -> Int ! e], Slot[b, () -> Int ! e]} = f; g }
fn both(f: () -> Int ! {Slot[Int, () -> Int ! e], Slot[Int, () -> Int ! e]}) -> Int ! {Slot[Int, () -> Int ! e], Slot[Int, () -> Int ! e]} { let g: () -> Int ! {Slot[Int, () -> Int ! e], Slot[Int, () -> Int ! e]} = hold(f); g() }
total fn go() -> Int { let k = handle { handle { let _ = both(fn() { put(0, loops) }); quiet } { put(t, x) => quiet } } { put(t, x) => x }; k() }
";
    assert!(check_labels_off(same_twice_ok).1.is_accepted());

    let same_twice_loops = same_twice_ok.replace("{ put(t, x) => quiet } } { put(t, x) => x }", "{ put(t, x) => x } } { put(t, x) => quiet }");
    assert_eq!(owner_names(&check_labels_off(&same_twice_loops).1), vec!["go"]);

    // Copy whose label types are told apart at the use.
    let apart_loops = "\
effect Slot[t, f] { multi put(tag: t, x: f) -> Int }
fn loops() { while false {}; 1 }
fn quiet() { 1 }
fn hold(f: () -> Int ! {Slot[a, () -> Int ! e], Slot[b, () -> Int ! e]}) -> (() -> Int ! {Slot[a, () -> Int ! e], Slot[b, () -> Int ! e]}) { let g: () -> Int ! {Slot[a, () -> Int ! e], Slot[b, () -> Int ! e]} = f; g }
fn int_out(f: () -> Int ! {Slot[Int, a] | e}, other: a) -> a ! e { handle { let _ = f(); other } { put(t, x) => x } }
fn text_drop(f: () -> a ! {Slot[String, b] | e}) -> a ! e { handle { f() } { put(t, x) => resume(0) } }
fn turn(f: () -> Int ! {Slot[Int, () -> Int ! e], Slot[String, () -> Int ! e]}) -> Int ! {Slot[Int, () -> Int ! e], Slot[String, () -> Int ! e]} { let g: () -> Int ! {Slot[String, () -> Int ! e], Slot[Int, () -> Int ! e]} = hold(f); g() }
total fn go() -> Int { let k = text_drop(fn() { int_out(fn() { turn(fn() { put(0, loops) + put(\"s\", quiet) }) }, quiet) }); k() }
";
    assert_eq!(owner_names(&check_labels_off(apart_loops).1), vec!["go"]);

    let apart_ok = apart_loops.replace("put(0, loops) + put(\"s\", quiet)", "put(0, quiet) + put(\"s\", loops)");
    assert!(check_labels_off(&apart_ok).1.is_accepted());

    // Local generic function copy keeps enclosing Gen and replaces own Gen.
    let local_loops = "\
effect Slot[t, f] { multi put(tag: t, x: f) -> Int }
fn loops() { while false {}; 1 }
fn quiet() { 1 }
fn int_out(f: () -> Int ! {Slot[Int, a] | e}, other: a) -> a ! e { handle { let _ = f(); other } { put(t, x) => x } }
fn text_drop(f: () -> a ! {Slot[String, b] | e}) -> a ! e { handle { f() } { put(t, x) => resume(0) } }
fn turn(f: () -> Int ! {Slot[Int, () -> Int ! e], Slot[c, () -> Int ! e]}, c0: c) -> Int ! {Slot[Int, () -> Int ! e], Slot[c, () -> Int ! e]} { total fn hold(h: () -> Int ! {Slot[a, () -> Int ! e], Slot[c, () -> Int ! e]}, w: a) -> Int ! {Slot[a, () -> Int ! e], Slot[c, () -> Int ! e]} { h() }; hold(f, 1) }
total fn go() -> Int { let k = text_drop(fn() { int_out(fn() { turn(fn() { put(0, loops) + put(\"s\", quiet) }, \"c\") }, quiet) }); k() }
";
    assert_eq!(owner_names(&check_labels_off(local_loops).1), vec!["go"]);

    let local_ok = local_loops.replace("put(0, loops) + put(\"s\", quiet)", "put(0, quiet) + put(\"s\", loops)");
    assert!(check_labels_off(&local_ok).1.is_accepted());

    // Mutual recursive group without written types.
    let group_loops = "\
effect Slot[t, f] { multi put(tag: t, x: f) -> Int }
fn loops() { while false {}; 1 }
fn quiet() { 1 }
fn int_out(f: () -> Int ! {Slot[Int, a] | e}, other: a) -> a ! e { handle { let _ = f(); other } { put(t, x) => x } }
fn text_drop(f: () -> a ! {Slot[String, b] | e}) -> a ! e { handle { f() } { put(t, x) => resume(0) } }
fn ping(n, w, k) { if n == 0 { put(w, k) } else { pong(n - 1, w, k) } }
fn pong(n, w, k) { ping(n - 1, w, k) }
fn go() -> Int { let k = text_drop(fn() { int_out(fn() { ping(3, 1, loops) + ping(3, \"s\", quiet) }, quiet) }); total fn t1() -> Int { k() }; t1() }
";
    assert_eq!(owner_names(&check_labels_off(group_loops).1), vec!["t1"]);

    let group_ok = group_loops.replace("ping(3, 1, loops) + ping(3, \"s\", quiet)", "ping(3, 1, quiet) + ping(3, \"s\", loops)");
    assert!(check_labels_off(&group_ok).1.is_accepted());
}

#[test]
fn call_coercions_route_reordered_contracted_and_late_settled_labels() {
    let reorder_loops = "\
effect Slot[t, f] { multi put(tag: t, x: f) -> Int }
fn loops() { while false {}; 1 }
fn quiet() { 1 }
fn swap2(f: () -> Int ! {Slot[Int, () -> Int ! e], Slot[String, () -> Int ! e]}) -> Int ! {Slot[String, () -> Int ! e], Slot[Int, () -> Int ! e]} { f() }
fn int_out(f: () -> Int ! {Slot[Int, a] | e}, other: a) -> a ! e { handle { let _ = f(); other } { put(t, x) => x } }
fn text_drop(f: () -> a ! {Slot[String, b] | e}) -> a ! e { handle { f() } { put(t, x) => resume(0) } }
total fn go() -> Int { let k = text_drop(fn() { int_out(fn() { swap2(fn() { put(0, loops) + put(\"s\", quiet) }) }, quiet) }); k() }
";
    assert_eq!(owner_names(&check_labels_off(reorder_loops).1), vec!["go"]);

    let reorder_ok = reorder_loops.replace("put(0, loops) + put(\"s\", quiet)", "put(0, quiet) + put(\"s\", loops)");
    assert!(check_labels_off(&reorder_ok).1.is_accepted());

    // Two callee labels contracted onto one ambient label.
    let contract = "\
effect Bin[a] { multi put(x: a) -> Int }
fn extra(f: () -> Int ! e) -> Int ! {Bin[() -> Int ! d] | e} { put(fn() { 1 }) + f() }
fn run1(f: () -> Int ! {Bin[() -> Int ! e] | e}) -> Int ! e { handle { f() } { put(x) => resume(x()) } }
total fn go() -> Int { run1(fn() { extra(fn() { put(fn() { while false {}; 1 }) }) }) }
";
    assert_eq!(owner_names(&check_labels_off(contract).1), vec!["go"]);

    // Two callee labels contracted onto one ambient label, plus a tail label behind them.
    let contract_tail = "\
effect Bin[a] { put(x: a) -> Int }
fn extra(f: () -> Int ! e) -> Int ! {Bin[() -> Int ! d] | e} { put(fn() { 1 }) + f() }
fn drop1(f: () -> Int ! {Bin[a] | e}) -> Int ! e { handle { f() } { put(x) => resume(1) } }
total fn go() -> Int { handle { drop1(fn() { extra(fn() { put(fn() { while false {}; 1 }) }) }) } { put(x) => resume(x()) } }
";
    assert!(check_labels_off(contract_tail).1.is_accepted());

    // Type settled after the call: both labels end as one type, table picks the second.
    let late_loops = "\
effect Slot[t, f] { multi put(tag: t, x: f) -> Int }
fn loops() { while false {}; 1 }
fn quiet() { 1 }
fn late(n: Int, k: () -> Int ! e) -> Int ! {Slot[Int, () -> Int ! e], Slot[Int, () -> Int ! e]} { let g: () -> Int ! {Slot[_, () -> Int ! e], Slot[Int, () -> Int ! e]} = fn() { put(n, k) }; g() }
total fn go() -> Int { let k = handle { handle { let _ = late(1, loops); quiet } { put(t, x) => quiet } } { put(t, x) => x }; k() }
";
    assert_eq!(owner_names(&check_labels_off(late_loops).1), vec!["go"]);

    let late_ok = late_loops.replace("{ put(t, x) => quiet } } { put(t, x) => x }", "{ put(t, x) => x } } { put(t, x) => quiet }");
    assert!(check_labels_off(&late_ok).1.is_accepted());
}

#[test]
fn rows_reordered_after_call_recording_link_by_identity() {
    let closure_reordered = "\
effect Slot[t, f] { multi put(tag: t, x: f) -> Int }
fn loops() { while false {}; 1 }
fn quiet() { 1 }
fn int_out(f: () -> Int ! {Slot[Int, a] | e}, other: a) -> a ! e { handle { let _ = f(); other } { put(t, x) => x } }
fn text_drop(f: () -> a ! {Slot[String, b] | e}) -> a ! e { handle { f() } { put(t, x) => resume(0) } }
fn pick(n: Int, a: c, b: c) -> c { if n == 0 { a } else { b } }
total fn go() -> Int { let k = text_drop(fn() { int_out(fn() { let j1 = fn() { put(0, loops) + put(\"s\", quiet) }; let j2 = fn() { put(\"s\", quiet) + put(0, quiet) }; let g = pick(0, j1, j2); g() }, quiet) }); k() }
";
    assert_eq!(owner_names(&check_labels_off(closure_reordered).1), vec!["go"]);

    let closure_reordered_ok = closure_reordered.replace("put(0, loops) + put(\"s\", quiet)", "put(0, quiet) + put(\"s\", loops)");
    assert!(check_labels_off(&closure_reordered_ok).1.is_accepted());

    let callee_reordered = "\
effect Slot[t, f] { multi put(tag: t, x: f) -> Int }
fn loops() { while false {}; 1 }
fn quiet() { 1 }
fn int_out(f: () -> Int ! {Slot[Int, a] | e}, other: a) -> a ! e { handle { let _ = f(); other } { put(t, x) => x } }
fn text_drop(f: () -> a ! {Slot[String, b] | e}) -> a ! e { handle { f() } { put(t, x) => resume(0) } }
fn pick(n: Int, a: c, b: c) -> c { if n == 0 { a } else { b } }
total fn go() -> Int { let k = text_drop(fn() { int_out(fn() { let j1 = fn() { put(0, loops) + put(\"s\", quiet) }; let j2 = fn() { put(\"s\", quiet) + put(0, quiet) }; let n = j1(); let _ = pick(0, j1, j2); n }, quiet) }); k() }
";
    assert_eq!(owner_names(&check_labels_off(callee_reordered).1), vec!["go"]);

    let callee_reordered_ok = callee_reordered.replace("put(0, loops) + put(\"s\", quiet)", "put(0, quiet) + put(\"s\", loops)");
    assert!(check_labels_off(&callee_reordered_ok).1.is_accepted());

    let param_reordered = "\
effect Slot[t, f] { multi put(tag: t, x: f) -> Int }
fn loops() { while false {}; 1 }
fn quiet() { 1 }
fn int_out(f: () -> Int ! {Slot[Int, a] | e}, other: a) -> a ! e { handle { let _ = f(); other } { put(t, x) => x } }
fn text_drop(f: () -> a ! {Slot[String, b] | e}) -> a ! e { handle { f() } { put(t, x) => resume(0) } }
fn pick(n: Int, a: c, b: c) -> c { if n == 0 { a } else { b } }
fn run1(f: () -> Int ! {Slot[Int, () -> Int ! e], Slot[String, () -> Int ! e]}) -> Int ! {Slot[Int, () -> Int ! e], Slot[String, () -> Int ! e]} { let h = fn() { put(\"s\", quiet) + put(0, quiet) }; let _ = pick(0, h, f); let _ = pick(0, f, h); f() }
total fn go() -> Int { let k = text_drop(fn() { int_out(fn() { run1(fn() { put(0, loops) + put(\"s\", quiet) }) }, quiet) }); k() }
";
    assert_eq!(owner_names(&check_labels_off(param_reordered).1), vec!["go"]);

    let param_reordered_ok = param_reordered.replace("put(0, loops) + put(\"s\", quiet)", "put(0, quiet) + put(\"s\", loops)");
    assert!(check_labels_off(&param_reordered_ok).1.is_accepted());

    let mark_reordered = "\
effect Bin[a] { put(x: a) -> Int }
effect Tag[a] { tag(x: a) -> Int }
fn pick(n: Int, a: c, b: c) -> c { if n == 0 { a } else { b } }
fn run1(f: () -> Int ! {Bin[total () -> Int], Tag[() -> Int ! e]}) -> Int ! {Bin[total () -> Int], Tag[() -> Int ! e]} { let h = fn() { tag(fn() { 1 }) + put(fn() { 1 }) }; let _ = pick(0, h, f); let _ = pick(0, f, h); f() }
fn go() -> Int { handle { handle { run1(fn() { put(fn() { while false {}; 1 }) + tag(fn() { 1 }) }) } { put(x) => resume(1) } } { tag(x) => resume(1) } }
";
    assert_eq!(owner_names(&check_labels_off(mark_reordered).1), vec!["go"]);

    let mark_reordered_ok = mark_reordered.replace("put(fn() { while false {}; 1 }) + tag(fn() { 1 })", "put(fn() { 1 }) + tag(fn() { while false {}; 1 })");
    assert!(check_labels_off(&mark_reordered_ok).1.is_accepted());
}

#[test]
fn named_parametric_handles_stay_separate_from_unnamed_rows() {
    let two_ok = "\
effect Bin[a] { put(x: a) -> Int }
total fn go() -> Int { handle { handle { a.put(fn() { while false {}; 1 }) + b.put(fn() { 1 }) } as a { put(x) => resume(1) } } as b { put(x) => resume(x()) } }
";
    assert!(check_labels_off(two_ok).1.is_accepted());

    let two_loops = "\
effect Bin[a] { put(x: a) -> Int }
total fn go() -> Int { handle { handle { a.put(fn() { 1 }) + b.put(fn() { while false {}; 1 }) } as a { put(x) => resume(1) } } as b { put(x) => resume(x()) } }
";
    assert_eq!(owner_names(&check_labels_off(two_loops).1), vec!["go"]);

    let passed_ok = "\
effect Bin[a] { put(x: a) -> Int }
fn use2(k: c, f: (c) -> Int ! e) -> Int ! e { f(k) }
total fn go() -> Int { handle { use2(h, fn(k) { k.put(fn() { while false {}; 1 }) }) } as h { put(x) => resume(1) } }
";
    assert!(check_labels_off(passed_ok).1.is_accepted());

    let passed_loops = passed_ok.replace("resume(1)", "resume(x())");
    assert_eq!(owner_names(&check_labels_off(&passed_loops).1), vec!["go"]);

    let beside_unnamed_ok = "\
effect Bin[a] { put(x: a) -> Int }
fn turn(f: () -> Int ! {Bin[() -> Int ! e]@s, Bin[() -> Int ! e]}) -> Int ! {Bin[() -> Int ! e], Bin[() -> Int ! e]@s} { let g: () -> Int ! {Bin[() -> Int ! e], Bin[() -> Int ! e]@s} = f; g() }
total fn go() -> Int { handle { handle { turn(fn() { h.put(fn() { 1 }) + put(fn() { while false {}; 1 }) }) } as h { put(x) => resume(x()) } } { put(x) => resume(1) } }
";
    assert!(check_labels_off(beside_unnamed_ok).1.is_accepted());

    let beside_unnamed_loops = beside_unnamed_ok.replace("{ put(x) => resume(x()) } } { put(x) => resume(1) }", "{ put(x) => resume(1) } } { put(x) => resume(x()) }");
    assert_eq!(owner_names(&check_labels_off(&beside_unnamed_loops).1), vec!["go"]);

    // Named handler of an effect parameterized by an effect row links the row qualifier.
    let named_row_param = "\
effect R[e] { ctl run(f: () -> Int ! e) -> Int }
total fn go() -> Int { handle { h.run(fn() { while false {}; 1 }) } as h { run(f) => resume(f()) } }
";
    assert_eq!(owner_names(&check_labels_off(named_row_param).1), vec!["go"]);
}

#[test]
fn declaration_labels_instantiate_type_and_operation_variables() {
    // Field label parameterized by struct type argument (separate row params vs shared row param).
    let field_loops = "\
effect Slot[t, f] { multi put(tag: t, x: f) -> Int }
fn loops() { while false {}; 1 }
fn quiet() { 1 }
fn int_out(f: () -> Int ! {Slot[Int, a] | e}, other: a) -> a ! e { handle { let _ = f(); other } { put(t, x) => x } }
fn text_drop(f: () -> a ! {Slot[String, b] | e}) -> a ! e { handle { f() } { put(t, x) => resume(0) } }
struct Job[t, d, e] { run: () -> Int ! {Slot[t, () -> Int ! d], Slot[String, () -> Int ! e]} }
fn turn(j: Job[Int, d, e]) -> Int ! {Slot[Int, () -> Int ! d], Slot[String, () -> Int ! e]} { let g: () -> Int ! {Slot[String, () -> Int ! e], Slot[Int, () -> Int ! d]} = j.run; g() }
total fn go() -> Int { let k = text_drop(fn() { int_out(fn() { turn(Job { run: fn() { put(0, loops) + put(\"s\", quiet) } }) }, quiet) }); k() }
";
    assert_eq!(owner_names(&check_labels_off(field_loops).1), vec!["go"]);

    let field_ok = field_loops.replace("put(0, loops) + put(\"s\", quiet)", "put(0, quiet) + put(\"s\", loops)");
    assert!(check_labels_off(&field_ok).1.is_accepted());

    // Data type row argument reordered after unpacking.
    let row_arg_loops = "\
effect Slot[t, f] { multi put(tag: t, x: f) -> Int }
fn loops() { while false {}; 1 }
fn quiet() { 1 }
fn int_out(f: () -> Int ! {Slot[Int, a] | e}, other: a) -> a ! e { handle { let _ = f(); other } { put(t, x) => x } }
fn text_drop(f: () -> a ! {Slot[String, b] | e}) -> a ! e { handle { f() } { put(t, x) => resume(0) } }
type Work[e] = Work(() -> Int ! e)
fn open1(w: Work[e]) -> (() -> Int ! e) { match w { Work(f) => f } }
fn turn(f: () -> Int ! {Slot[Int, () -> Int ! e], Slot[String, () -> Int ! e]}) -> Int ! {Slot[Int, () -> Int ! e], Slot[String, () -> Int ! e]} { let g: () -> Int ! {Slot[String, () -> Int ! e], Slot[Int, () -> Int ! e]} = open1(Work(f)); g() }
total fn go() -> Int { let k = text_drop(fn() { int_out(fn() { turn(fn() { put(0, loops) + put(\"s\", quiet) }) }, quiet) }); k() }
";
    assert_eq!(owner_names(&check_labels_off(row_arg_loops).1), vec!["go"]);

    let row_arg_ok = row_arg_loops.replace("put(0, loops) + put(\"s\", quiet)", "put(0, quiet) + put(\"s\", loops)");
    assert!(check_labels_off(&row_arg_ok).1.is_accepted());

    // Operand label parameterized by effect's own type argument (separate row params).
    let op_param_loops = "\
effect Slot[t, f] { multi put(tag: t, x: f) -> Int }
effect Q[t, d, e] { multi run(f: () -> Int ! {Slot[t, () -> Int ! d], Slot[String, () -> Int ! e]}) -> Int }
fn loops() { while false {}; 1 }
fn quiet() { 1 }
fn int_out(f: () -> Int ! {Slot[Int, a] | e}, other: a) -> a ! e { handle { let _ = f(); other } { put(t, x) => x } }
fn text_drop(f: () -> a ! {Slot[String, b] | e}) -> a ! e { handle { f() } { put(t, x) => resume(0) } }
total fn go() -> Int { let k = text_drop(fn() { int_out(fn() { handle { run(fn() { put(0, loops) + put(\"s\", quiet) }) } { run(f) => { let g: () -> Int ! {Slot[String, _], Slot[Int, _]} = f; resume(g()) } } }, quiet) }); k() }
";
    assert_eq!(owner_names(&check_labels_off(op_param_loops).1), vec!["go"]);

    let op_param_ok = op_param_loops.replace("put(0, loops) + put(\"s\", quiet)", "put(0, quiet) + put(\"s\", loops)");
    assert!(check_labels_off(&op_param_ok).1.is_accepted());

    // Operand label over operation's own quantified type variable.
    let op_own_var = "\
effect Bin[a] { put(x: a) -> Int }
effect Q { multi run(f: () -> Int ! {Bin[b]}, w: b) -> Int }
total fn go() -> Int { handle { run(fn() { put(fn() { while false {}; 1 }) }, fn() { 1 }) } { run(f, w) => { let g = f; resume(1) } } }
";
    assert!(check_labels_off(op_own_var).1.is_accepted());

    let op_own_var_turned = "\
effect Slot[t, f] { multi put(tag: t, x: f) -> Int }
effect Q[e] { multi run(f: () -> Int ! {Slot[Array[b], () -> Int ! e], Slot[(b, Int), () -> Int ! e]}, w: b) -> Int }
fn loops() { while false {}; 1 }
fn quiet() { 1 }
total fn go() -> Int { handle { run(fn() { put([1], quiet) + put((1, 2), loops) }, 3) } { run(f, w) => { let g: () -> Int ! {Slot[(_, Int), _], Slot[Array[_], _]} = f; resume(1) } } }
";
    assert!(check_labels_off(op_own_var_turned).1.is_accepted());

    // Two labels of one effect over two variables of the operation's own.
    let op_two_own_vars = "\
effect Bin[a] { put(x: a) -> Int }
effect Q { multi run(f: () -> Int ! {Bin[b], Bin[c]}, w: b, v: c) -> Int }
total fn go() -> Int { handle { run(fn() { put(fn() { while false {}; 1 }) }, fn() { 1 }, 2) } { run(f, w, v) => { let g = f; resume(1) } } }
";
    assert!(check_labels_off(op_two_own_vars).1.is_accepted());
}

#[test]
fn clause_with_missing_op_scheme_or_op_vars_reports_unsupported() {
    let src = "\
effect Q { ctl run(f: () -> b, n: Int) -> b }
fn go() -> Int { handle { 1 } { run(f, n) => 2 } }
";
    let kinds_after = |change: &dyn Fn(&mut ker::infer::Typed)| -> Vec<&'static str> {
        let front = driver::load("test.ker", src, &driver::no_loader);
        let mut checked = driver::check_labels_off(front);
        assert!(checked.ok(), "{}", checked.render());
        change(&mut checked.typed);
        termination::check(&checked.resolved, &checked.typed, &checked.sources, true)
            .unsupported
            .iter()
            .map(|u| u.kind)
            .collect()
    };
    assert_eq!(kinds_after(&|_| {}), Vec::<&str>::new());
    assert_eq!(kinds_after(&|t| t.op_schemes.clear()), vec!["missing_op_scheme"]);
    let int_for_op = |t: &mut ker::infer::Typed| {
        t.op_schemes.iter_mut().for_each(|scheme| scheme.ty = Ty::int());
    };
    assert_eq!(kinds_after(&int_for_op), vec!["malformed_op_scheme"]);
    assert_eq!(kinds_after(&|t| t.clause_op_vars.clear()), vec!["missing_clause_op_vars"]);
}

#[test]
fn inference_refuses_ambiguous_effect_label_reorders() {
    let cases = [
        "effect Bin[a] { put(x: a) -> Int }\nfn turn(f: () -> Int ! {Bin[a], Bin[b]}) -> Int ! {Bin[b], Bin[a]} { let g: () -> Int ! {Bin[b], Bin[a]} = f; g() }\n",
        "effect Bin[a] { put(x: a) -> Int }\nfn turn(f: () -> Int ! {Bin[a], Bin[Int]}) -> Int ! {Bin[Int], Bin[a]} { let g: () -> Int ! {Bin[Int], Bin[a]} = f; g() }\n",
        "effect Bin[a] { put(x: a) -> Int }\neffect Tick { tick() -> Int }\nfn turn(f: () -> Int ! {Bin[() -> Int], Bin[() -> Int ! Tick]}) -> Int ! {Bin[() -> Int ! Tick], Bin[() -> Int]} { let g: () -> Int ! {Bin[() -> Int ! Tick], Bin[() -> Int]} = f; g() }\n",
        "effect Slot[t, f] { multi put(tag: t, x: f) -> Int }\nfn late(n: Int, k: () -> Int ! e) -> Int ! {Slot[Int, () -> Int ! e], Slot[Int, () -> Int ! e]} { let g: () -> Int ! {Slot[_, () -> Int ! e], Slot[Int, () -> Int ! e]} = fn() { put(n, k) }; let h: () -> Int ! {Slot[Int, () -> Int ! e], Slot[Int, () -> Int ! e]} = g; h() }\n",
        "effect Bin[a] { put(x: a) -> Int }\nfn drop2(f: () -> Int ! {Bin[Int], Bin[Int]}) -> Int ! {Bin[Int]} { let g: () -> Int ! {Bin[Int]} = f; g() }\n",
        "effect Bin[a] { put(x: a) -> Int }\neffect Tick { tick() -> Int }\neffect Tock { tock() -> Int }\ntotal fn t1() -> Int ! Tock { tock() }\nfn one() { put(t1) }\nfn wide(f: () -> Int ! {Bin[() -> Int ! Tick], Bin[() -> Int ! Tock]}) -> Int ! {Bin[() -> Int ! Tick], Bin[() -> Int ! Tock]} { f() }\nfn go() { wide(one) }\n",
        "effect Bin[a] { put(x: a) -> Int }\ntype Job[e] = Job(() -> Int ! e)\nfn turn(f: () -> Int ! {Bin[Job[d]], Bin[Job[e]]}) -> Int ! {Bin[Job[e]], Bin[Job[d]]} { let g: () -> Int ! {Bin[Job[e]], Bin[Job[d]]} = f; g() }\n",
        "effect Bin[a] { put(x: a) -> Int }\nfn turn(f: () -> Int ! {Bin[() -> Int ! e]@s, Bin[() -> Int ! e]@t}) -> Int ! {Bin[() -> Int ! e]@t, Bin[() -> Int ! e]@s} { let g: () -> Int ! {Bin[() -> Int ! e]@t, Bin[() -> Int ! e]@s} = f; g() }\n",
    ];
    for src in cases {
        let front = driver::load("test.ker", src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(
            !checked.ok() && checked.errors().any(|d| d.code == "E_EFFECT_MISMATCH"),
            "expected E_EFFECT_MISMATCH for:\n{src}\ngot:\n{}",
            checked.render()
        );
    }
}

#[test]
fn synthesized_effect_recorder_for_parametric_effect_checks_assert_and_tracks_trace() {
    let rec_runs = "\
effect Bin[a] { put(x: a) -> Int }
total fn go() -> Int { handle { let (n, t) = Bin::record(fn() { put(fn() { while false {}; 1 }) }); n } { put(x) => resume(x()) } }
";
    assert_objection(rec_runs, &["go"], Some(SeedKind::While));

    let rec_dropped = "\
effect Bin[a] { put(x: a) -> Int }
total fn go() -> Int { handle { let (n, t) = Bin::record(fn() { while false {}; 1 }); n } { put(x) => resume(1) } }
";
    assert_objection(rec_dropped, &["go"], Some(SeedKind::While));

    let rec_read = "\
effect Bin[a] { put(x: a) -> Int }
total fn go() -> Int { let f = handle { let (_, t) = Bin::record(fn() { put(fn() { while false {}; 1 }) }); if 0 < len(t) { match t[0] { (Bin::Call::Put(f), _) => f } } else { fn() { 1 } } } { put(x) => resume(1) }; f() }
";
    assert_objection(rec_read, &["go"], Some(SeedKind::While));

    let rec_read_ok = "\
effect Bin[a] { put(x: a) -> Int }
total fn go() -> Int { let f = handle { let (_, t) = Bin::record(fn() { put(fn() { 1 }) }); if 0 < len(t) { match t[0] { (Bin::Call::Put(f), _) => f } } else { fn() { 1 } } } { put(x) => resume(1) }; f() }
";
    assert!(check_labels_off(rec_read_ok).1.is_accepted());
}

#[test]
fn library_functions_with_parametric_effect_labels_are_summarized() {
    use ker::resolve::DefKind;
    use ker::termination::graph::QId;
    use ker::termination::is_library_def;
    use ker::termination::qty::QTy;
    use ker::termination::summary::{build_lib_fn_summary, Summary};
    use std::collections::BTreeMap;

    // Import every module of the library, so that each of its functions is loaded.
    let src = "\
use std::arena
use std::bigint
use std::bytes
use std::cli
use std::csv
use std::fs
use std::json
use std::process
use std::regex
use std::time
fn main() -> Int { 0 }
";
    let (checked, _) = check_labels_off(src);
    let (r, t) = (&checked.resolved, &checked.typed);
    let classify = |summary: &Summary| -> &'static str {
        let QTy::Fn(f) = &summary.interface else {
            return "non_fn";
        };
        let own = f.own();
        if own == QId::FINISHES {
            return "finishes";
        }
        let Some(own_slot) = summary.slots.iter().position(|s| s.q == own) else {
            return "unslotted";
        };
        if summary.solved.from_may_loop.iter().any(|&(idx, _)| idx == own_slot) {
            "may_loop"
        } else if summary.slots[own_slot].takes {
            "follows_row_var"
        } else {
            "finishes"
        }
    };

    // By name, the functions of the prelude: the module `std::fs` has a
    // `read_text` of its own beside the prelude's `fs::read_text`.
    let mut status: BTreeMap<&str, &'static str> = BTreeMap::new();
    for def in &r.defs {
        if !is_library_def(r, def.id) || def.kind != DefKind::Fn {
            continue;
        }
        match build_lib_fn_summary(r, t, def.id, 1) {
            Ok(summary) if def.module == r.std_module => {
                status.insert(&def.name, classify(&summary));
            }
            Ok(_) => {}
            Err(u) => {
                let module = r.modules[def.module].path.join("::");
                panic!("unexpected unsupported for {module}::{}: {}", def.name, u.kind);
            }
        }
    }

    // The functions whose declared types name a label with arguments. What each
    // one is follows from its declaration in the prelude (`fs::read_text` is
    // written `fs__read_text` there): `total` with a closed row finishes, `total`
    // with an open row follows its row variable, and a function without `total`
    // may loop.
    for (name, expected) in [
        ("attempt", "follows_row_var"),
        ("fs::read_text", "finishes"),
        ("fs::write_text", "finishes"),
        ("prim__device_check", "finishes"),
        ("prim__device_compile", "finishes"),
        ("prim__device_download", "finishes"),
        ("prim__device_run", "finishes"),
        ("prim__device_session", "may_loop"),
        ("prim__device_sync", "finishes"),
        ("prim__device_upload", "finishes"),
        ("task::cancel", "finishes"),
        ("task::group", "may_loop"),
        ("task::join", "finishes"),
        ("task::now", "finishes"),
        ("task::sleep", "finishes"),
        ("task::spawn", "finishes"),
        ("task::spawn_finally", "finishes"),
        ("task::try_cancel", "finishes"),
        ("task::yield_now", "finishes"),
        ("transactional", "follows_row_var"),
    ] {
        assert_eq!(status.get(name).copied(), Some(expected), "for {name}");
    }
}

#[test]
fn attempt_and_throw_propagate_loops_and_respect_row_labels() {
    // Thrown looping function run vs dropped.
    let throw_run = "\
fn f() { throw(fn() { while false {}; 1 }) }
total fn go() -> Int { match attempt(fn() { let x: Int = f(); x }) { Ok(x) => x, Err(g) => g() } }
";
    assert_objection(throw_run, &["go"], Some(SeedKind::While));

    let throw_dropped = "\
fn f() { throw(fn() { while false {}; 1 }) }
total fn go() -> Int { match attempt(fn() { let x: Int = f(); x }) { Ok(x) => x, Err(g) => 0 } }
";
    assert!(check_labels_off(throw_dropped).1.is_accepted());

    // `attempt` runs its body and returns its `Ok` value.
    assert_objection(
        "total fn go() -> Int { match attempt(fn() { while false {}; throw(\"a\"); 1 }) { Ok(x) => x, Err(g) => 0 } }\n",
        &["go"],
        Some(SeedKind::While),
    );
    assert_objection(
        "total fn go() -> Int { match attempt(fn() { fn() { while false {}; 1 } }) { Ok(g) => g(), Err(e) => 0 } }\n",
        &["go"],
        Some(SeedKind::While),
    );
    assert!(
        check_labels_off(
            "total fn go() -> Int { match attempt(fn() { 1 }) { Ok(x) => x, Err(e) => { let _: String = e; 0 } } }\n"
        )
        .1
        .is_accepted()
    );

    // `with attempt()` finishing vs throwing a looping function that is run.
    assert!(
        check_labels_off(
            "total fn go() -> Int { let r = { with attempt(); throw(\"x\"); 1 }; match r { Ok(x) => x, Err(e) => 0 } }\n"
        )
        .1
        .is_accepted()
    );
    assert_objection(
        "total fn go() -> Int { let r = { with attempt(); throw(fn() { while false {}; 1 }); 1 }; match r { Ok(x) => x, Err(g) => g() } }\n",
        &["go"],
        Some(SeedKind::While),
    );

    // Second label beside `Throw` in `attempt`'s body.
    assert_objection(
        "\
effect Bin[a] { put(x: a) -> Int }
total fn go() -> Int { handle { match attempt(fn() { let _ = put(fn() { while false {}; 1 }); throw(\"a\"); 1 }) { Ok(x) => x, Err(e) => 0 } } { put(x) => resume(x()) } }
",
        &["go"],
        Some(SeedKind::While),
    );

    // Throwing in the rest of a `with` inside `attempt`.
    assert_objection(
        "\
total fn runs(k: () -> a ! e) -> a ! e { k() }
total fn go() -> Int { match attempt(fn() { with runs(); throw(fn() { while false {}; 1 }); 1 }) { Ok(x) => x, Err(g) => g() } }
",
        &["go"],
        Some(SeedKind::While),
    );

    // Thrown looping function passes an inner `attempt` of another error type.
    assert_objection(
        "\
fn guard2(f: () -> Int ! e) -> Int ! e { match attempt(fn() { let x = f(); if x == 0 { throw(\"z\") }; x }) { Ok(x) => x, Err(e) => 0 } }
total fn go() -> Int { match attempt(fn() { guard2(fn() { throw(fn() { while false {}; 1 }); 1 }) }) { Ok(x) => x, Err(g) => g() } }
",
        &["go"],
        Some(SeedKind::While),
    );

    // `attempt` passed as a value, bound by `let`, and copied once per use.
    assert_objection(
        "\
fn app(f, g) { f(g) }
total fn go() -> Int { match app(attempt, fn() { throw(fn() { while false {}; 1 }); 1 }) { Ok(x) => x, Err(g) => g() } }
",
        &["go"],
        Some(SeedKind::While),
    );
    assert_objection(
        "total fn go() -> Int { let a = attempt; match a(fn() { throw(fn() { while false {}; 1 }); 1 }) { Ok(x) => x, Err(g) => g() } }\n",
        &["go"],
        Some(SeedKind::While),
    );
    let attempt_let_two_uses = "\
fn go() -> Int {
    let a = attempt
    let _ = a(fn() { while false {}; throw(\"a\"); 1 })
    total fn t() -> Int { match a(fn() { throw(\"b\"); 1 }) { Ok(x) => x, Err(_) => 0 } }
    t()
}
";
    assert!(check_labels_off(attempt_let_two_uses).1.is_accepted());

    // `attempt` in a clause, resuming with its `Ok` value.
    assert!(
        check_labels_off(
            "\
effect Ask { ctl ask() -> Int }
total fn go() -> Int { handle { ask() } { ask() => match attempt(fn() { 1 }) { Ok(x) => resume(x), Err(e) => { let _: String = e; 0 } } } }
"
        )
        .1
        .is_accepted()
    );

    // A function in a thrown struct that is read and not called.
    assert!(
        check_labels_off(
            "\
struct Boom { run: () -> Int }
fn f(b: Boom) -> Int ! Throw[Boom] { throw(b) }
total fn go() -> Int { match attempt(fn() { f(Boom { run: fn() { 1 } }) }) { Ok(x) => x, Err(b) => { let r = b.run; 1 } } }
"
        )
        .1
        .is_accepted()
    );
}

#[test]
fn transactional_runs_callbacks_and_copies_per_use() {
    let prelude = "\
effect Bank { credit(n: Int) -> Unit }
total fn mem(b: () -> a ! {Bank | e}) -> a ! e { handle { b() } { credit(n) => resume() } }
";
    assert!(
        check_labels_off(&format!(
            "{prelude}total fn go() -> Int {{ match transactional(fn(b) {{ mem(b) }}, fn() {{ credit(1); throw(\"no\"); 1 }}) {{ Ok(x) => x, Err(e) => 0 }} }}\n"
        ))
        .1
        .is_accepted()
    );
    assert_objection(
        &format!(
            "{prelude}total fn go() -> Int {{ match transactional(fn(b) {{ mem(b) }}, fn() {{ credit(1); while false {{}}; 1 }}) {{ Ok(x) => x, Err(e) => {{ let _: String = e; 0 }} }} }}\n"
        ),
        &["go"],
        Some(SeedKind::While),
    );
    assert_objection(
        &format!(
            "{prelude}\
fn app2(f, x, y) {{ f(x, y) }}
total fn go() -> Int {{ match app2(transactional, fn(b) {{ mem(b) }}, fn() {{ credit(1); while false {{}}; 1 }}) {{ Ok(x) => x, Err(e) => {{ let _: String = e; 0 }} }} }}
"
        ),
        &["go"],
        Some(SeedKind::While),
    );
    let transactional_let_two_uses = format!(
        "{prelude}\
fn go() -> Int {{
    let tr = transactional
    let _ = tr(fn(b) {{ mem(b) }}, fn() {{ credit(1); while false {{}}; throw(\"a\"); 1 }})
    total fn t() -> Int {{ match tr(fn(b) {{ mem(b) }}, fn() {{ credit(1); throw(\"b\"); 1 }}) {{ Ok(x) => x, Err(_) => 0 }} }}
    t()
}}
"
    );
    assert!(check_labels_off(&transactional_let_two_uses).1.is_accepted());
}

#[test]
fn try_expr_hands_out_ok_and_throws_err() {
    // `?` hands out the `Ok` part.
    assert_objection(
        "\
total fn go() -> Int ! Throw[String] { let f = Ok(fn() { while false {}; 1 })?; f() }
",
        &["go"],
        Some(SeedKind::While),
    );

    // `?` throws the `Err` part inside `attempt`: looping vs finishing.
    assert_objection(
        "total fn go() -> Int { match attempt(fn() { let x: Int = Err(fn() { while false {}; 1 })?; x }) { Ok(x) => x, Err(g) => g() } }\n",
        &["go"],
        Some(SeedKind::While),
    );
    assert!(
        check_labels_off(
            "total fn go() -> Int { match attempt(fn() { let x: Int = Err(fn() { 1 })?; x }) { Ok(x) => x, Err(g) => g() } }\n"
        )
        .1
        .is_accepted()
    );

    // `?` with an explicit `handle` of `Throw`: looping error run vs dropped.
    assert_objection(
        "total fn go() -> Int { handle { let x: Int = Err(fn() { while false {}; 1 })?; x } { throw(e) => e() } }\n",
        &["go"],
        Some(SeedKind::While),
    );
    assert!(
        check_labels_off(
            "total fn go() -> Int { handle { let x: Int = Err(fn() { while false {}; 1 })?; x } { throw(e) => 0 } }\n"
        )
        .1
        .is_accepted()
    );

    // A handle in the `Ok` part is handed out as that handle.
    let (_, s_try_ok) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         fn wrap(x: a) -> Result[a, String] { Ok(x) }\n\
         total fn go() -> Int ! Throw[String] { handle { let k = wrap(h)?; k.put(fn() { 1 }) } as h { put(x) => resume(x()) } }\n",
    );
    assert!(s_try_ok.is_accepted(), "{s_try_ok:?}");
    let (_, s_try_loop) = check_labels_off(
        "effect Bin[a] { put(x: a) -> Int }\n\
         fn wrap(x: a) -> Result[a, String] { Ok(x) }\n\
         total fn go() -> Int ! Throw[String] { handle { let k = wrap(h)?; k.put(fn() { while false {}; 1 }) } as h { put(x) => resume(x()) } }\n",
    );
    assert!(s_try_loop.unsupported.is_empty(), "{s_try_loop:?}");
    assert_eq!(owner_names(&s_try_loop), vec!["go"]);

    // An operand that never arrives is read through the type recorded for it.
    assert!(
        check_labels_off(
            "total fn go() -> Int ! Throw[String] { let f = (return 1)?; f() }\n"
        )
        .1
        .is_accepted()
    );
}

#[test]
fn an_error_converted_by_the_library_or_a_finishing_impl_adds_no_loop() {
    for err in ["Error", "String", "IoError", "DeviceError"] {
        let src = format!("total fn go(r: Result[Int, {err}]) -> Int ! Throw[Error] {{ r? }}\n");
        let (_, s) = check_labels_off(&src);
        assert!(s.is_accepted(), "for:\n{src}\ngot {s:?}");
    }

    let (_, s_impl) = check_labels_off(
        "type W = W(Int)\n\
         impl ToError[W] { fn to_error(x) { error::new(\"w\") } }\n\
         total fn go(r: Result[Int, W]) -> Int ! Throw[Error] { r? }\n",
    );
    assert!(s_impl.is_accepted(), "{s_impl:?}");
}

#[test]
fn to_error_is_declared_total_and_an_error_holds_one_string() {
    let (checked, _) = check_labels_off("fn main() -> Int { 0 }\n");
    let (r, t) = (&checked.resolved, &checked.typed);

    let to_error = r.trait_(r.trait_named("ToError").expect("the library has `ToError`"));
    let methods: Vec<(&str, bool)> =
        to_error.methods.iter().map(|m| (m.name.as_str(), m.is_total)).collect();
    assert_eq!(methods, [("to_error", true)]);

    let error = r.std_type("Error").expect("the library has `Error`");
    let [ctor] = r.ty(error).ctors[..] else { panic!("`Error` has one constructor") };
    let Ty::Fn(fields, _, _) = &t.ctor_schemes[ctor.index()].ty else {
        panic!("the constructor of `Error` takes arguments");
    };
    assert!(matches!(fields[..], [Ty::Con(TyCon::String, _)]), "{fields:?}");
}

#[test]
fn try_expr_reports_an_operand_that_is_no_result_and_a_library_without_throw() {
    // No checked program gets here, so the tables are changed by hand.
    let src = "total fn go() -> Int ! Throw[String] { let f: Int = (return 1)?; f }\n";
    let kinds = |checked: &Checked| -> Vec<&'static str> {
        let s = termination::check(&checked.resolved, &checked.typed, &checked.sources, true);
        s.unsupported.iter().map(|u| u.kind).collect()
    };

    let (mut no_result, s) = check_labels_off(src);
    assert!(s.is_accepted(), "{s:?}");
    let result = no_result.resolved.std_type("Result").expect("the library has `Result`");
    for ty in no_result.typed.expr_types.values_mut() {
        if matches!(ty, Ty::Con(TyCon::Adt(tid), _) if *tid == result) {
            *ty = Ty::int();
        }
    }
    assert_eq!(kinds(&no_result), ["try_non_result"]);

    let (mut no_throw, _) = check_labels_off(src);
    let std_module = no_throw.resolved.std_module;
    no_throw.resolved.scopes[std_module].effects.remove("Throw").expect("the library has `Throw`");
    assert_eq!(kinds(&no_throw), ["missing_throw_effect"]);
}

#[test]
fn try_expr_two_error_types_conversion_beside_fn_error_and_repeated_attempt() {
    // Two error types in one row: looping function error run vs dropped.
    let two_errs_run = "\
fn part(r, s) -> Int ! {Throw[() -> Int ! e], Throw[String]} { r? + s? }
total fn go() -> Int { match attempt(fn() { attempt(fn() { part(Err(fn() { while false {}; 1 }), Ok(1)) }) }) { Ok(Ok(n)) => n, Ok(Err(e)) => e(), Err(s) => { let _: String = s; 0 } } }
";
    assert_objection(two_errs_run, &["go"], Some(SeedKind::While));

    let two_errs_drop = "\
fn part(r, s) -> Int ! {Throw[() -> Int ! e], Throw[String]} { r? + s? }
total fn go() -> Int { match attempt(fn() { attempt(fn() { part(Err(fn() { while false {}; 1 }), Ok(1)) }) }) { Ok(Ok(n)) => n, Ok(Err(e)) => 0, Err(s) => { let _: String = s; 0 } } }
";
    assert!(check_labels_off(two_errs_drop).1.is_accepted());

    // Conversion beside a function error.
    let conv_beside_fn = "\
fn part(r: Result[Int, String], s) -> Int ! {Throw[() -> Int ! e], Throw[Error]} { r? + s? }
total fn go() -> Int { match attempt(fn() { attempt(fn() { part(Ok(1), Err(fn() { while false {}; 1 })) }) }) { Ok(Ok(n)) => n, Ok(Err(e)) => e(), Err(s) => { let _: Error = s; 0 } } }
";
    assert_objection(conv_beside_fn, &["go"], Some(SeedKind::While));

    // Library function used twice with nested `Throw` labels.
    let nested_attempt = "\
total fn go() -> Int { match attempt(fn() { attempt(fn() { throw(fn() { while false {}; 1 }); 1 }) }) { Ok(Ok(n)) => n, Ok(Err(e)) => e(), Err(s) => { let _: String = s; 0 } } }
";
    assert_objection(nested_attempt, &["go"], Some(SeedKind::While));
}

#[test]
fn library_functions_with_parametric_effect_labels_carry_row_labels() {
    use ker::termination::qty::QTy;
    use ker::termination::summary::build_lib_fn_summary;

    // `fs::read_text` and `task::group`/`spawn`/`join` in plain functions.
    assert!(
        check_labels_off("fn go() -> String ! {ReadFS, Throw[IoError]} { fs::read_text(\"a\") }\n")
            .1
            .is_accepted()
    );
    assert!(
        check_labels_off(
            "fn go() -> Int { let (x, outs) = task::group(fn() { let t = task::spawn(fn() { 1 }); let _ = task::join(t); 2 }); x }\n"
        )
        .1
        .is_accepted()
    );

    // `task::group` is not `total`, so using it under a `total` function type
    // objects with `PubFn`.
    assert_objection(
        "fn go() -> Int { let f: total () -> Int = fn() { let (x, _) = task::group(fn() { 1 }); x }; f() }\n",
        &["go"],
        Some(SeedKind::PubFn),
    );

    // `task::spawn`'s own row (`Async[a]`) links its argument into the ambient
    // `Async` label.
    assert_objection(
        "total fn go() -> Int ! Async[total () -> Int] { let _ = task::spawn(fn() { fn() { while false {}; 1 } }); 0 }\n",
        &["go"],
        Some(SeedKind::While),
    );

    // A declaration whose result type is a function with a parametric effect
    // label preserves that label when summarized by declaration.
    let (checked, _) = check_labels_off(
        "total fn mk(x: a) -> (() -> Int ! {Throw[a] | e}) ! e { fn() { throw(x); 1 } }\n",
    );
    let (r, t) = (&checked.resolved, &checked.typed);
    let mk_def = r
        .defs
        .iter()
        .find(|d| d.name == "mk")
        .expect("mk definition exists")
        .id;
    let summary = build_lib_fn_summary(r, t, mk_def, 1).expect("declaration summary built");
    let QTy::Fn(iface_fn) = &summary.interface else {
        panic!("expected Fn interface, got {:?}", summary.interface);
    };
    let QTy::Fn(ret_fn) = iface_fn.ret() else {
        panic!("expected Fn return type, got {:?}", iface_fn.ret());
    };
    let row = ret_fn.row();
    assert_eq!(row.len(), 1, "expected Throw[a] label in result row, got {:?}", row);
    assert!(row.tail().is_some(), "expected open tail in result row, got {:?}", row);
}

#[test]
fn unsupported_forms_report_their_kinds() {
    let cases = [
        "test \"p\" (x: Int) { x == x }\nfn go() -> Int { 1 }",
        "fn go(r: {f: (Int, () -> Int) -> Int}) -> Int { with r.f(x: 1); 2 }",
    ];
    for src in cases {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }
}

#[test]
fn source_file_line_matches_line_col_line() {
    use ker::span::{SourceFile, SourceId};

    let f = SourceFile::new(SourceId(0), "t", vec![], "ab\ncdé\nx\n");
    for offset in 0..=f.text.len() + 2 {
        assert_eq!(f.line(offset), f.line_col(offset).line, "mismatch at offset {offset}");
    }
}

#[test]
fn total_library_trait_methods_are_accepted_directly_as_values_and_through_bounds() {
    for src in [
        "total fn t(xs: Array[Int]) -> Int { len(xs) }\n",
        "total fn t(xs: Array[Int]) -> Int { let f = len; f(xs) }\n",
        "fn need(k: total (Array[Int]) -> Int) -> Int { k([1]) }\nfn u() -> Int { need(len) }\n",
        "total fn t(xs: Array[Array[Int]]) -> Array[Int] { map(xs, len) }\n",
        "total fn t(x: a) -> Int where Len[a] { len(x) }\n",
        "total fn t(xs: Array[Int]) -> Int { xs |> len }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {:?}", s);
    }
}

#[test]
fn non_total_library_trait_method_next_seeds_trait_method_loops() {
    assert_objection(
        "total fn t(xs: Array[Int]) -> Int { match next(iter(xs)) { Some((x, _)) => x, None => 0 } }\n",
        &["t"],
        Some(SeedKind::TraitMethod),
    );
    assert_objection(
        "total fn t(it: a) -> Int where Iterator[a] { let _ = next(it); 1 }\n",
        &["t"],
        Some(SeedKind::TraitMethod),
    );
    assert_objection(
        "\
fn need(k: total (Array[Int]) -> Int) -> Int { k([1]) }
fn first(xs: Array[Int]) -> Int { match next(iter(xs)) { Some((x, _)) => x, None => 0 } }
fn u() -> Int { need(first) }
",
        &["u"],
        Some(SeedKind::TraitMethod),
    );
    assert_objection(
        "total fn t(xs: Array[Array[Int]]) -> Int { let _ = map(map(xs, iter), next); 1 }\n",
        &["t"],
        Some(SeedKind::TraitMethod),
    );
    for src in [
        "fn u(xs: Array[Int]) -> Int { match next(iter(xs)) { Some((x, _)) => x, None => 0 } }\n",
        "total fn t(xs: Array[Int]) -> Int { let f = fn() { next(iter(xs)) }; 1 }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {:?}", s);
    }
}

#[test]
fn library_trait_methods_in_with_local_fn_and_choice() {
    assert_objection(
        "\
fn run(k: () -> Int ! e) -> Int ! e { k() }
total fn t(xs: Array[Int]) -> Int { with run; let _ = next(iter(xs)); 1 }
",
        &["t"],
        Some(SeedKind::TraitMethod),
    );
    assert_objection(
        "fn u(xs: Array[Int]) -> Int { total fn inner() -> Int { let _ = next(iter(xs)); 1 }; inner() }\n",
        &["inner"],
        Some(SeedKind::TraitMethod),
    );
    let choice_ok = "total fn t(c: Bool, s: String) -> Int { let f = if c { len } else { fn(x: String) { 1 } }; f(s) }\n";
    assert!(check_labels_off(choice_ok).1.is_accepted());
}

#[test]
fn trait_goals_at_function_types_are_answered_or_reported_by_kind() {
    let accepted = [
        // Method taken as a value at a function type.
        "fn u(xs: Array[() -> Int]) -> Int { let f = len; f(xs) }\n",
        // Bound of a library function called at a hand-written `Ord` impl carrying a function.
        "type Ph[a] = Ph(Int)\nimpl Ord[Ph[a]] { fn cmp(x, y) { Equal } }\nfn tag(f: a) -> Ph[a] { Ph(1) }\nfn u() -> Array[Ph[() -> Int]] { sort([tag(fn() { 1 })]) }\n",
        // Bound of a function in the same recursive group.
        "fn a(n: Int, xs: t) -> Int where Len[t] { if n <= 0 { len(xs) } else { b(n - 1) } }\nfn b(n: Int) -> Int { a(n, [fn() { 1 }]) }\n",
        // Bound of a local `fn` at a type with a hand-written library impl.
        "use std::list::{List}\nfn u(xs: List[() -> Int]) -> Int { fn inner(x: a) -> Int where Len[a] { len(x) }; inner(xs) }\n",
        // Data type parameterized by an effect row (no direct Fn type in its arguments).
        "type Task[e] = Task(() -> Int ! e)\nfn u() -> Int { len([Task(fn() { 1 })]) }\n",
        // Binary operator (`++`) at a type carrying a function.
        "fn u() -> Int { let a = [fn() { 1 }] ++ [fn() { 2 }]; 1 }\n",
        // Ordering comparison at a hand-written `Ord` impl carrying a function.
        "type Ph[a] = Ph(Int)\nimpl Ord[Ph[a]] { fn cmp(x, y) { Equal } }\nfn tag(f: a) -> Ph[a] { Ph(1) }\nfn u() -> Bool { tag(fn() { 1 }) < tag(fn() { 2 }) }\n",
        // String interpolation at a hand-written `Show` impl carrying a function.
        "type Ph[a] = Ph(Int)\nimpl Show[Ph[a]] { fn show(x) { \"p\" } }\nfn tag(f: a) -> Ph[a] { Ph(1) }\nfn u() -> String { \"{tag(fn() { 1 })}\" }\n",
        // Trait indexing (`Index.index`) at a type carrying a function.
        "fn u(d: SortedDict[String, () -> Int]) -> () -> Int { d[\"a\"] }\n",
        // Trait index write (`IndexSet.set_at`) at a type carrying a function.
        "fn u(d: SortedDict[String, () -> Int]) -> SortedDict[String, () -> Int] { var m = d; m[\"a\"] = fn() { 1 }; m }\n",
        // Program trait called directly at a finishing function type.
        "trait Run[a] { total fn run(x: a) -> Int }\nimpl Run[total () -> Int] { fn run(x) { x() } }\nfn u() -> Int { run(fn() { 1 }) }\n",
        // Program trait method taken as a value at a finishing function type.
        "trait Run[a] { total fn run(x: a) -> Int }\nimpl Run[total () -> Int] { fn run(x) { x() } }\nfn u() -> Int { let f = run; f(fn() { 1 }) }\n",
        // Program impl for binary `+` at a type carrying a function.
        "type W[t] = W(t)\nimpl Add[W[() -> Int]] { fn add(x, y) { x } }\nfn u() -> W[() -> Int] { W(fn() { 1 }) + W(fn() { 2 }) }\n",
        // Program impl for unary `-` at a type carrying a function.
        "type W[t] = W(t)\nimpl Neg[W[() -> Int]] { fn neg(x) { x } }\nfn u() -> W[() -> Int] { -W(fn() { 1 }) }\n",
        // Program impl for `==` at a type carrying a function.
        "type W[t] = W(t)\nimpl Eq[W[() -> Int]] { fn eq(x, y) { true } }\nfn u() -> Bool { W(fn() { 1 }) == W(fn() { 2 }) }\n",
        // Program impl for `<` at a type carrying a function.
        "type W[t] = W(t)\nimpl Ord[W[() -> Int]] { fn cmp(x, y) { Equal } }\nfn u() -> Bool { W(fn() { 1 }) < W(fn() { 2 }) }\n",
        // Program impl for string interpolation at a type carrying a function.
        "type W[t] = W(t)\nimpl Show[W[() -> Int]] { fn show(x) { \"w\" } }\nfn u() -> String { \"{W(fn() { 1 })}\" }\n",
        // Program impl for indexing at a type carrying a function.
        "type W[t] = W(t)\nimpl Index[W[() -> Int]] { type Key = Int\n  type Val = Int\n  fn index(self, k) { 1 }\n  fn has(self, k) { true } }\nfn u() -> Int { W(fn() { 1 })[0] }\n",
        // Program impl for polymorphic integer literal at a type carrying a function.
        "type W[t] = W(t)\nimpl FromInt[W[() -> Int]] { fn from_int(n) { W(fn() { n }) } }\nfn u() -> W[() -> Int] { let x: W[() -> Int] = 1; x }\n",
        // Use inside an impl met by the impl's own bound at a function type.
        "type W[t] = W(t)\ntrait Run[a] { total fn run(x: a) -> Int }\nimpl Run[total () -> Int] { fn run(x) { x() } }\nimpl Run[W[a]] where Run[a] { fn run(x) { let W(y) = x; run(y) } }\nfn u() -> Int { run(W(fn() { 1 })) }\n",
        // Associated type carrying a qualifier where the head itself does not.
        "trait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[Int] { type Out = () -> Int\n  fn make(x) { fn() { x } } }\nfn u() -> Int { make(1)() }\n",
    ];
    for src in accepted {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }
    for src in [
        // Derived `Ord` called through a library function at a type carrying a function.
        "type Ph[a] = Ph(Int) derive(Eq, Ord)\nfn tag(f: a) -> Ph[a] { Ph(1) }\nfn u() -> Array[Ph[() -> Int]] { sort([tag(fn() { 1 })]) }\n",
        // Derived `Ord` called through `<` at a type carrying a function.
        "type Ph[a] = Ph(Int) derive(Eq, Ord)\nfn tag(f: a) -> Ph[a] { Ph(1) }\nfn u() -> Bool { tag(fn() { 1 }) < tag(fn() { 2 }) }\n",
        // Derived `Show` called through string interpolation at a type carrying a function.
        "type Ph[a] = Ph(Int) derive(Show)\nfn tag(f: a) -> Ph[a] { Ph(1) }\nfn u() -> String { \"{tag(fn() { 1 })}\" }\n",
    ] {
        assert_accepted(src);
    }
    // Function and local `fn` bounds with written marks are accepted when consistent.
    for src in [
        // Method with an associated-type equation carrying a function type.
        "fn u(xs: c) -> Int where Iterable[c, Item = () -> Int] { let _ = iter(xs); 1 }\n",
        // Unary `-` under a bound naming a function type.
        "fn u(f: () -> Int) -> () -> Int where Neg[() -> Int] { -f }\n",
        // Compound assignment `+=` under a bound naming a function type.
        "fn u(f: () -> Int) -> () -> Int where Add[() -> Int] { var x = f; x += f; x }\n",
        // Scheme whose own bound names a compound type containing a function.
        "type W[t] = W(t)\ntrait Run[a] { total fn run(x: a) -> Int }\nfn f(x: W[() -> c]) -> Int where Run[W[() -> c]] { run(x) }\n",
        // Local `fn` whose own equation names a function type.
        "trait Src[a] { type Out\n  total fn make(x: a) -> Out }\nfn go() -> Int { fn inner(x: a) -> Int where Src[a, Out = () -> Int] { make(x)() }; 1 }\n",
        // Unused function whose own bound names a function type without calling any method.
        "fn f(x: Int) -> Int where Show[Option[() -> Int]] { x }\ntotal fn t() -> Int { 1 }\n",
        // Unused function whose own equation names a function type without calling any method.
        "fn f(x: a, y: Int) -> Int where Index[a, Key = Int, Val = () -> Int] { y }\ntotal fn t() -> Int { 1 }\n",
        // Unused local `fn` whose own equation names a function type without calling any method.
        "total fn t() -> Int { fn g(x: a, y: Int) -> Int where Index[a, Key = Int, Val = () -> Int] { y }; 1 }\n",
        // Impl whose own equation names a function type.
        "trait Src[a] { type Out\n  total fn make(x: a) -> Out }\ntrait Run[a] { total fn run(x: a) -> Int }\ntype W[t] = W(t)\nimpl Src[Int] { type Out = () -> Int\n  fn make(x) { fn() { while false {}; x } } }\nimpl Run[W[a]] where Src[a, Out = total () -> Int] { fn run(x) { let W(y) = x; make(y)() } }\n",
        // Empty impl whose own bound names a function type without any method body.
        "trait Run[a] { total fn run(x: a) -> Int }\ntrait T[a] { total fn go(x: a) -> Int { 1 } }\ntype W[t] = W(t)\nimpl T[W[a]] where Run[(a, () -> Int)] { }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }
    // Scheme whose inferred equation names a function type.
    let inferred_eq =
        "trait Src[a] { type Out\n  total fn make(x: a) -> Out }\nfn f(x) { make(x)() }\n";
    let kinds: Vec<_> = check_labels_off(inferred_eq).1.unsupported.iter().map(|u| u.kind).collect();
    assert_eq!(kinds, ["bound_fn_type"], "for:\n{inferred_eq}");
}

/// The kind and line of everything the pass reports for `src`.
fn reports(src: &str) -> Vec<(&'static str, usize)> {
    check_labels_off(src).1.unsupported.iter().map(|u| (u.kind, u.line)).collect()
}

#[test]
fn a_use_of_a_generic_local_fn_meets_the_goals_of_its_scheme() {
    let pick = "total fn pick(xs, k) { if has(xs, k) { Some(index(xs, k)) } else { None } }";
    let pick_written = "total fn pick(xs: c, k: k) -> Option[v] where Index[c, Key = k, Val = v] { if has(xs, k) { Some(index(xs, k)) } else { None } }";
    let put = "total fn put(xs, k, x) { if has(xs, k) { set_at(xs, k, x) } else { xs } }";
    let run = "match pick([spin], 0) { Some(f) => f(), None => 0 }";
    let read = "match pick([1], 0) { Some(n) => n, None => 0 }";
    // The goals are met at the use, tracking functions flowing through containers.
    let program = |local_fn: &str, use_line: &str| {
        format!(
            "effect Ask {{ ask() -> Int }}\nfn spin() -> Int {{ while false {{}}; 1 }}\ntotal fn go() -> Int {{\n  {local_fn}\n  {use_line}\n}}\n"
        )
    };
    let cases = [
        (program(pick, run), program(pick, read)),
        (program(pick_written, run), program(pick_written, read)),
        (
            program(put, "let ys = put([fn() { 0 }], 0, spin); for f in ys { let _ = f() }; 1"),
            program(put, "let ys = put([0], 0, 1); for n in ys { let _ = n }; 1"),
        ),
        // A `Dict` that is read, and one that is written.
        (
            program(pick, "let d = [0: spin]; match pick(d, 0) { Some(f) => f(), None => 0 }"),
            program(pick, "let d = [0: 1]; match pick(d, 0) { Some(n) => n, None => 0 }"),
        ),
        (
            program(put, "let d = put([0: fn() { 0 }], 0, spin); match dict::get(d, 0) { Some(f) => f(), None => 0 }"),
            program(put, "let d = put([0: 0], 0, 1); match dict::get(d, 0) { Some(n) => n, None => 0 }"),
        ),
        // An alias of the local `fn`.
        (
            program(pick, "let p = pick; match p([spin], 0) { Some(f) => f(), None => 0 }"),
            program(pick, "let p = pick; match p([1], 0) { Some(n) => n, None => 0 }"),
        ),
        // The local `fn` in a lambda and in a clause of a `handle`.
        (
            program("let r = fn() {", &format!("{pick}; {run} }}; r()")),
            program("let r = fn() {", &format!("{pick}; {read} }}; r()")),
        ),
        (
            program("handle { ask() } { ask() => {", &format!("{pick}; let n = {run}; resume(n) }} }}")),
            program("handle { ask() } { ask() => {", &format!("{pick}; let n = {read}; resume(n) }} }}")),
        ),
        // A goal that a second local `fn` takes over from `pick`: the use of
        // `pick` in it is at a type variable, so only the outer use reports.
        (
            program(&format!("{pick}; total fn first(xs) {{ pick(xs, 0) }}"), &run.replace("pick([spin], 0)", "first([spin])")),
            program(&format!("{pick}; total fn first(xs) {{ pick(xs, 0) }}"), &read.replace("pick([1], 0)", "first([1])")),
        ),
        // Two uses, of which one names a function type.
        (
            program(&format!("{pick}; let n = {read}"), &format!("n + {run}")),
            program(&format!("{pick}; let n = {read}"), &format!("n + {read}")),
        ),
        // A use in the local `fn` itself is at its own type variables.
        (
            program("fn size(xs, n) { if n <= 0 { len(xs) } else { size(xs, n - 1) } }", "let _ = fn() { size([spin], 1) }; 1"),
            program("fn size(xs, n) { if n <= 0 { len(xs) } else { size(xs, n - 1) } }", "let _ = fn() { size([1], 1) }; 1"),
        ),
    ];
    for (i, (names_fn, names_none)) in cases.iter().enumerate() {
        if i + 1 == cases.len() {
            // `size` only calls `len(xs)` and never runs elements, and the closure is not called.
            assert!(check_labels_off(names_fn).1.is_accepted(), "expected accepted for:\n{names_fn}");
        } else {
            assert_objection(names_fn, &["go"], Some(SeedKind::While));
        }
        let (_, s) = check_labels_off(names_none);
        assert!(s.is_accepted(), "expected accepted for:\n{names_none}\ngot {s:?}");
    }
}

#[test]
fn a_goal_is_handled_alike_from_a_direct_use_a_top_level_fn_and_a_local_fn() {
    let prelude = "\
fn spin() -> Int { while false {}; 1 }
type Ph[a] = Ph(Int) derive(Eq, Ord)
total fn tag(f: a) -> Ph[a] { Ph(1) }
";
    for (helper, direct, arg) in [
        ("(x: a, y: a) -> Int where Len[a] { len(x) }", "len(X)", "[fn() { 1 }]"),
        ("(x: a, y: a) -> Int where Len[a] { len(x) }", "len(X)", "[1]"),
        ("(x: a, y: a) -> Int where Eq[a] { if x == y { 1 } else { 0 } }", "if X == X { 1 } else { 0 }", "tag(fn() { 1 })"),
        ("(x: a, y: a) -> Int where Eq[a] { if x == y { 1 } else { 0 } }", "if X == X { 1 } else { 0 }", "tag(1)"),
    ] {
        let direct = direct.replace('X', arg);
        for src in [
            format!("{prelude}total fn go() -> Int {{ {direct} }}\n"),
            format!("{prelude}total fn h{helper}\ntotal fn go() -> Int {{ h({arg}, {arg}) }}\n"),
            format!("{prelude}total fn go() -> Int {{ total fn h{helper}; h({arg}, {arg}) }}\n"),
        ] {
            assert_accepted(&src);
        }
    }
    let written = "\
fn spin() -> Int { while false {}; 1 }
type Ph[a] = Ph(Int)
impl Eq[Ph[total () -> Int]] { fn eq(x, y) { true } }
total fn tag(f: a) -> Ph[a] { Ph(1) }
";
    let eq_helper = "(x: a, y: a) -> Int where Eq[a] { if x == y { 1 } else { 0 } }";
    for (arg, should_object) in [("tag(spin)", true), ("tag(fn() { 1 })", false)] {
        for src in [
            format!("{written}total fn go() -> Int {{ if {arg} == {arg} {{ 1 }} else {{ 0 }} }}\n"),
            format!("{written}total fn h{eq_helper}\ntotal fn go() -> Int {{ h({arg}, {arg}) }}\n"),
            format!("{written}total fn go() -> Int {{ total fn h{eq_helper}; h({arg}, {arg}) }}\n"),
        ] {
            if should_object {
                assert_objection(&src, &["go"], Some(SeedKind::While));
            } else {
                assert!(check_labels_off(&src).1.is_accepted(), "expected accepted for:\n{src}");
            }
        }
    }
}

#[test]
fn a_goal_where_an_equation_alone_names_a_function_type_is_accepted() {
    let get = "fn get(x: a, k: j) -> v where Index[a, Key = j, Val = v] { index(x, k) }";
    for val in ["() -> Int", "Int"] {
        let go = format!("fn go(m: c) -> {val} where Index[c, Key = Int, Val = {val}] {{");
        assert!(
            check_labels_off(&format!("{go}\n  {get}\n  get(m, 0)\n}}\n")).1.is_accepted(),
            "local `get`, `Val = {val}`"
        );
        assert!(
            check_labels_off(&format!("{get}\n{go}\n  get(m, 0)\n}}\n")).1.is_accepted(),
            "top-level `get`, `Val = {val}`"
        );
    }
}

#[test]
fn where_clause_total_marks_are_checked_at_each_use() {
    for src in [
        "trait Run[a] { total fn run(x: a) -> Int }\nimpl Run[total () -> Int] { fn run(k) { k() } }\ntotal fn f(k: total () -> Int) -> Int where Run[total () -> Int] { run(k) }\ntotal fn u() -> Int { f(fn() { 1 }) }\n",
        "trait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[Int] { type Out = total () -> Int\n  fn make(x) { fn() { x } } }\ntotal fn t(x: a) -> Int where Src[a, Out = total () -> Int] { make(x)() }\ntotal fn u() -> Int { t(1) }\n",
    ] {
        assert!(check_labels_off(src).1.is_accepted(), "expected accepted for:\n{src}");
    }
    for (src, owner, seed) in [
        (
            "trait Run[a] { total fn run(x: a) -> Int }\nimpl Run[() -> Int] { fn run(k) { 1 } }\ntotal fn f(k: total () -> Int) -> Int where Run[total () -> Int] { run(k) }\ntotal fn u() -> Int { f(fn() { 1 }) }\n",
            "u",
            SeedKind::WrittenFn,
        ),
        (
            "trait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[Int] { type Out = () -> Int\n  fn make(x) { fn() { while false {}; x } } }\ntotal fn t(x: a) -> Int where Src[a, Out = total () -> Int] { make(x)() }\ntotal fn u() -> Int { t(1) }\n",
            "u",
            SeedKind::WrittenFn,
        ),
        (
            "trait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[Int] { type Out = total () -> Int\n  fn make(x) { fn() { x } } }\nfn t(x: a) -> Int where Src[a, Out = () -> Int] { make(x)() }\nfn u() -> Int { t(1) }\n",
            "u",
            SeedKind::WrittenFn,
        ),
        (
            "trait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[Int] { type Out = () -> Int\n  fn make(x) { fn() { while false {}; x } } }\ntotal fn t(x: a) -> Int where Src[a, Out = () -> Int ! {}] { make(x)() }\ntotal fn u() -> Int { t(1) }\n",
            "u",
            SeedKind::WrittenFn,
        ),
        (
            "trait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[Int] { type Out = () -> Int\n  fn make(x) { fn() { while false {}; x } } }\ntotal fn t(x: a) -> Int where Src[a, Out = total () -> Int] { 1 }\ntotal fn u() -> Int { t(1) }\n",
            "u",
            SeedKind::WrittenFn,
        ),
        (
            "alias Fin = total () -> Int\ntrait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[Int] { type Out = () -> Int\n  fn make(x) { fn() { while false {}; x } } }\ntotal fn t(x: a) -> Int where Src[a, Out = Fin] { make(x)() }\ntotal fn u() -> Int { t(1) }\n",
            "u",
            SeedKind::WrittenFn,
        ),
    ] {
        assert_objection(src, &[owner], Some(seed));
    }
}

#[test]
fn where_clause_open_rows_pass_impl_marks_through_copies() {
    for src in [
        "trait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[Int] { type Out = total () -> Int\n  fn make(x) { fn() { x } } }\ntotal fn g(x: a) -> () -> Int ! e where Src[a, Out = () -> Int ! e] { make(x) }\ntotal fn u() -> Int { g(1)() }\n",
        "trait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[Int] { type Out = total () -> Int\n  fn make(x) { fn() { x } } }\nimpl Src[String] { type Out = () -> Int\n  fn make(x) { fn() { while false {}; 1 } } }\ntotal fn g(x: a) -> () -> Int ! e where Src[a, Out = () -> Int ! e] { make(x) }\ntotal fn u() -> Int { g(1)() }\nfn v() -> Int { g(\"s\")() }\n",
        "trait Put[a] { type In\n  total fn put(x: a, k: In) -> Int }\nimpl Put[Int] { type In = total () -> Int\n  fn put(x, k) { k() } }\nfn f(x: a, k: () -> Int ! e) -> Int where Put[a, In = () -> Int ! e] { put(x, k) }\nfn u() -> Int { f(1, fn() { 1 }) }\n",
        "trait Get[a] { type R\n  total fn get(x: a) -> R }\ntype Job[e] = Job(() -> Int ! e)\nimpl Get[Job[e]] { type R = () -> Int ! e\n  fn get(x) { let Job(f) = x; f } }\nfn f(j: Job[e]) -> () -> Int ! e where Get[Job[e], R = () -> Int ! e] { get(j) }\ntotal fn u() -> Int { f(Job(fn() { 1 }))() }\n",
    ] {
        assert!(check_labels_off(src).1.is_accepted(), "expected accepted for:\n{src}");
    }
    for (src, owner, seed) in [
        (
            "trait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[Int] { type Out = () -> Int\n  fn make(x) { fn() { while false {}; x } } }\nfn g(x: a) -> () -> Int ! e where Src[a, Out = () -> Int ! e] { make(x) }\ntotal fn u() -> Int { g(1)() }\n",
            "u",
            SeedKind::WrittenFn,
        ),
        (
            "trait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[Int] { type Out = () -> Int\n  fn make(x) { fn() { while false {}; x } } }\ntotal fn t(x: a) -> Int ! e where Src[a, Out = () -> Int ! e] { make(x)() }\ntotal fn u() -> Int { t(1) }\n",
            "u",
            SeedKind::WrittenFn,
        ),
        (
            "trait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[Int] { type Out = () -> Int\n  fn make(x) { fn() { while false {}; x } } }\ntotal fn t(x: a) -> Int ! e where Src[a, Out = () -> Int ! e] { total fn w() { make(x)() }; w() }\ntotal fn u() -> Int { t(1) }\n",
            "u",
            SeedKind::WrittenFn,
        ),
        (
            "fn spin() -> Int { while false {}; 1 }\ntrait Put[a] { type In\n  total fn put(x: a, k: In) -> Int }\nimpl Put[Int] { type In = total () -> Int\n  fn put(x, k) { k() } }\nfn f(x: a, k: () -> Int ! e) -> Int where Put[a, In = () -> Int ! e] { put(x, k) }\nfn u() -> Int { f(1, spin) }\n",
            "u",
            SeedKind::While,
        ),
        (
            "fn spin() -> Int { while false {}; 1 }\ntrait Put[a] { type In\n  total fn put(x: a, k: In) -> Int }\nimpl Put[Int] { type In = total () -> Int\n  fn put(x, k) { k() } }\nfn f(x: a, k: () -> Int ! e) -> Int where Put[a, In = () -> Int ! e] { put(x, spin) }\nfn u() -> Int { f(1, fn() { 1 }) }\n",
            "u",
            SeedKind::While,
        ),
        (
            "fn spin() -> Int { while false {}; 1 }\ntrait Get[a] { type R\n  total fn get(x: a) -> R }\ntype Job[e] = Job(() -> Int ! e)\nimpl Get[Job[e]] { type R = () -> Int ! e\n  fn get(x) { let Job(f) = x; f } }\nfn f(j: Job[e]) -> () -> Int ! e where Get[Job[e], R = () -> Int ! e] { get(j) }\ntotal fn u() -> Int { f(Job(spin))() }\n",
            "u",
            SeedKind::While,
        ),
    ] {
        assert_objection(src, &[owner], Some(seed));
    }
}

#[test]
fn body_is_held_to_written_marks_of_its_bounds() {
    for src in [
        "trait Src[a] { type Out\n  total fn make(x: a) -> Out }\ntotal fn t(x: a) -> Int where Src[a, Out = total () -> Int] { make(x)() }\n",
        "fn u(xs: c) -> Int where Iterable[c, Item = total () -> Int], Iterator[c::Iter, Item = total () -> Int] { match next(iter(xs)) { Some((f, _)) => f(), None => 0 } }\nfn v() -> Int { u([fn() { 1 }]) }\n",
    ] {
        assert!(check_labels_off(src).1.is_accepted(), "expected accepted for:\n{src}");
    }
    for (src, owner, seed) in [
        (
            "trait Src[a] { type Out\n  total fn make(x: a) -> Out }\ntotal fn t(x: a) -> Int where Src[a, Out = () -> Int] { make(x)() }\n",
            "t",
            SeedKind::WrittenFn,
        ),
        (
            "fn spin() -> Int { while false {}; 1 }\ntrait Put[a] { type In\n  total fn put(x: a, k: In) -> Int }\nimpl Put[Int] { type In = total () -> Int\n  fn put(x, k) { k() } }\nfn f(x: a) -> Int where Put[a, In = total () -> Int] { put(x, spin) }\n",
            "f",
            SeedKind::While,
        ),
        (
            "fn spin() -> Int { while false {}; 1 }\ntrait Put[a] { type In\n  total fn put(x: a, k: In) -> Int }\nimpl Put[Int] { type In = total () -> Int\n  fn put(x, k) { k() } }\ntotal fn f(x: Int, k) { total fn h(y: a, j) where Put[a, In = total () -> Int] { put(y, j) }; h(x, k) }\nfn u() -> Int { f(1, spin) }\n",
            "u",
            SeedKind::While,
        ),
        (
            "trait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[Int] { type Out = () -> Int\n  fn make(x) { fn() { while false {}; x } } }\ntotal fn t(x: a) -> Int where Src[a, Out = total () -> Int] { total fn w() -> Int { make(x)() }; w() }\ntotal fn u() -> Int { t(1) }\n",
            "u",
            SeedKind::WrittenFn,
        ),
    ] {
        assert_objection(src, &[owner], Some(seed));
    }
}

#[test]
fn local_fn_bounds_and_unproved_bounds_are_met_where_written() {
    assert!(check_labels_off(
        "trait Run[a] { total fn run(x: a) -> Int }\nimpl Run[() -> Int] { fn run(k) { 1 } }\nfn f(x: Int) -> Int where Run[total () -> Int] { x }\n"
    ).1.is_accepted());
    for (src, owner, seed) in [
        (
            "trait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[Int] { type Out = () -> Int\n  fn make(x) { fn() { while false {}; x } } }\ntotal fn go() -> Int {\n  total fn t(x: a) -> Int where Src[a, Out = total () -> Int] { make(x)() }\n  t(1)\n}\n",
            "go",
            SeedKind::WrittenFn,
        ),
        (
            "trait Run[a] { total fn run(x: a) -> Int }\nimpl Run[() -> Int] { fn run(k) { 1 } }\nfn go() -> Int {\n  fn inner(x: Int) -> Int where Run[total () -> Int] { x }\n  inner(1)\n}\n",
            "inner",
            SeedKind::WrittenFn,
        ),
        // Ground `where` on a local `fn` without type variables, never called.
        (
            "trait Run[a] { total fn run(x: a) -> Int }\nimpl Run[() -> Int] { fn run(k) { 1 } }\nfn go() -> Int {\n  fn inner() -> Int where Run[total () -> Int] { 0 }\n  1\n}\n",
            "inner",
            SeedKind::WrittenFn,
        ),
        // Ground `where` on a local `fn` without type variables, calling the method.
        (
            "fn plain() -> Int { 1 }\ntrait Run[a] { total fn run(x: a) -> Int }\nimpl Run[() -> Int] { fn run(k) { 1 } }\nfn go() -> Int {\n  fn inner() -> Int where Run[total () -> Int] { run(plain) }\n  inner()\n}\n",
            "inner",
            SeedKind::WrittenFn,
        ),
        (
            "trait Run[a] { total fn run(x: a) -> Int }\nimpl Run[() -> Int] { fn run(k) { 1 } }\nfn f(x) where Run[total () -> Int] { x }\n",
            "f",
            SeedKind::WrittenFn,
        ),
        (
            "trait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[Int] { type Out = () -> Int\n  fn make(x) { fn() { while false {}; x } } }\nfn go(x: a) -> Int where Src[a, Out = () -> Int] { fn inner(y: b) -> Int where Src[b, Out = total () -> Int] { make(y)() }; inner(x) }\n",
            "go",
            SeedKind::WrittenFn,
        ),
        (
            "fn spin() -> Int { while false {}; 1 }\ntrait Put[a] { type In\n  total fn put(x: a, k: In) -> Int }\nimpl Put[Int] { type In = total () -> Int\n  fn put(x, k) { k() } }\nfn go() -> Int {\n  fn inner(x: a, k: () -> Int ! e) -> Int where Put[a, In = () -> Int ! e] { put(x, k) }\n  inner(1, spin)\n}\n",
            "go",
            SeedKind::While,
        ),
        (
            "trait Src[a] { type Out\n  total fn make(x: a) -> Out }\nfn go(x: a) -> Int where Src[a, Out = () -> Int] { fn inner(y: a) -> Int where Src[a, Out = total () -> Int] { make(y)() }; inner(x) }\n",
            "inner",
            SeedKind::WrittenFn,
        ),
    ] {
        assert_objection(src, &[owner], Some(seed));
    }
}

#[test]
fn duplicate_bounds_row_order_supertrait_equations_groups_and_let_alias() {
    for src in [
        "trait Run[a] { total fn run(x: a) -> Int }\neffect A { a() -> Int }\neffect B { b() -> Int }\ntype W[t] = W(t)\nfn f(g: W[() -> c ! {B, A}]) -> Int where Run[W[() -> c ! {A, B}]] { run(g) }\n",
        "trait Run[a] { total fn run(x: a) -> Int }\ntrait Sub2[a] : Run[a] { total fn two(x: a) -> Int }\ntotal fn f(k: total () -> Int) -> Int where Sub2[total () -> Int] { run(k) + two(k) }\n",
    ] {
        assert!(check_labels_off(src).1.is_accepted(), "expected accepted for:\n{src}");
    }
    for (src, owner, seed) in [
        (
            "trait Run[a] { total fn run(x: a) -> Int }\nfn f(k: () -> Int) -> Int where Run[total () -> Int], Run[() -> Int] { run(k) }\n",
            "f",
            SeedKind::WrittenFn,
        ),
        (
            "trait Run[a] { total fn run(x: a) -> Int }\nfn f(k: () -> Int) -> Int where Run[total () -> Int], Run[() -> Int] { 1 }\n",
            "f",
            SeedKind::WrittenFn,
        ),
        (
            "trait Src[a] { type Out\n  total fn make(x: a) -> Out }\nfn f(x: a) -> Int where Src[a, Out = total () -> Int], Src[a, Out = () -> Int] { make(x)() }\n",
            "f",
            SeedKind::WrittenFn,
        ),
        (
            "trait Origin[a] { type Product\n  total fn fetch(x: a) -> Product }\ntrait Derived[a] : Origin[a] { total fn again(x: a) -> Product }\nimpl Origin[Int] { type Product = () -> Int\n  fn fetch(x) { fn() { while false {}; x } } }\nimpl Derived[Int] { fn again(x) { fetch(x) } }\ntotal fn t(x: a) -> Int where Derived[a, Product = total () -> Int] { fetch(x)() }\ntotal fn u() -> Int { t(1) }\n",
            "u",
            SeedKind::WrittenFn,
        ),
        (
            "use std::list::{List, Cons, Nil}\ntrait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[Int] { type Out = () -> Int\n  fn make(x) { fn() { while false {}; x } } }\ntotal fn p(x: a, n: List[Int]) -> Int where Src[a, Out = total () -> Int] { match n { Nil => make(x)(), Cons(_, t) => q(x, t) } }\ntotal fn q(x: a, n: List[Int]) -> Int where Src[a, Out = total () -> Int] { match n { Nil => 0, Cons(_, t) => p(x, t) } }\ntotal fn u() -> Int { q(1, Nil) }\n",
            "u",
            SeedKind::WrittenFn,
        ),
        (
            "trait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[Int] { type Out = () -> Int\n  fn make(x) { fn() { while false {}; x } } }\ntotal fn g(x: a) -> () -> Int ! e where Src[a, Out = () -> Int ! e] { make(x) }\ntotal fn u() -> Int { let h = g; h(1)() }\n",
            "u",
            SeedKind::WrittenFn,
        ),
    ] {
        assert_objection(src, &[owner], Some(seed));
    }
}

#[test]
fn for_loop_over_bounded_collection_checks_written_iter_and_item_marks() {
    for src in [
        // `Iter` with `total`, held by caller's instance.
        "type It[f] = It(f)\nimpl Iterator[It[f]] { type Item = Int\n  fn next(self) { None } }\ntype C = C(Int)\nimpl Iterable[C] { type Item = Int\n  type Iter = It[total () -> Int]\n  fn iter(self) { It(fn() { 1 }) } }\nfn f(xs: c) -> Int where Iterable[c, Item = Int, Iter = It[total () -> Int]] { var n = 0; for x in xs { n += x }; n }\nfn u() -> Int { f(C(1)) }\n",
        // `Item` with `total`, held by caller's `Iterable` and `Iterator` instances.
        "type C = C(Int)\nimpl Iterator[C] { type Item = total () -> Int\n  fn next(self) { None } }\nimpl Iterable[C] { type Item = total () -> Int\n  type Iter = C\n  fn iter(self) { self } }\nfn f(xs: c) -> Int where Iterable[c, Item = total () -> Int] { var n = 0; for x in xs { let g: total () -> Int = x; n += g() }; n }\nfn u() -> Int { f(C(1)) }\n",
        // `Iter` with `total` in the bound handed to a plain `Iterator` impl inside `f` alone.
        "type It[f] = It(f)\nimpl Iterator[It[() -> Int]] { type Item = Int\n  fn next(self) { None } }\nfn f(xs: c) -> Int where Iterable[c, Item = Int, Iter = It[total () -> Int]] { var n = 0; for x in xs { n += x }; n }\n",
        // `Iter` with `total` in the bound flows one way into a plain `Iterator` impl at the call.
        "type It[f] = It(f)\nimpl Iterator[It[() -> Int]] { type Item = Int\n  fn next(self) { None } }\ntype C = C(Int)\nimpl Iterable[C] { type Item = Int\n  type Iter = It[total () -> Int]\n  fn iter(self) { It(fn() { 1 }) } }\nfn f(xs: c) -> Int where Iterable[c, Item = Int, Iter = It[total () -> Int]] { var n = 0; for x in xs { n += x }; n }\nfn u() -> Int { f(C(1)) }\n",
    ] {
        assert!(check_labels_off(src).1.is_accepted(), "expected accepted for:\n{src}");
    }
    for (src, owner, seed) in [
        // `Iter` with `total`, broken by caller's `Iterable` instance.
        (
            "type It[f] = It(f)\nimpl Iterator[It[f]] { type Item = Int\n  fn next(self) { None } }\ntype C = C(Int)\nimpl Iterable[C] { type Item = Int\n  type Iter = It[() -> Int]\n  fn iter(self) { It(fn() { 1 }) } }\nfn f(xs: c) -> Int where Iterable[c, Item = Int, Iter = It[total () -> Int]] { var n = 0; for x in xs { n += x }; n }\nfn u() -> Int { f(C(1)) }\n",
            "u",
            SeedKind::WrittenFn,
        ),
        // `Item` with `total`, broken by caller's `Iterable` instance.
        (
            "type C = C(Int)\nimpl Iterator[C] { type Item = () -> Int\n  fn next(self) { None } }\nimpl Iterable[C] { type Item = () -> Int\n  type Iter = C\n  fn iter(self) { self } }\nfn f(xs: c) -> Int where Iterable[c, Item = total () -> Int] { var n = 0; for x in xs { let g: total () -> Int = x; n += g() }; n }\nfn u() -> Int { f(C(1)) }\n",
            "u",
            SeedKind::WrittenFn,
        ),
        // `Item` with `total`, held by `Iterable` but broken by `Iterator`.
        (
            "type C = C(Int)\nimpl Iterator[C] { type Item = () -> Int\n  fn next(self) { None } }\nimpl Iterable[C] { type Item = total () -> Int\n  type Iter = C\n  fn iter(self) { self } }\nfn f(xs: c) -> Int where Iterable[c, Item = total () -> Int] { var n = 0; for x in xs { let g: total () -> Int = x; n += g() }; n }\nfn u() -> Int { f(C(1)) }\n",
            "u",
            SeedKind::WrittenFn,
        ),
        // `Item` plain in the bound, treated as `total` inside the `for` body.
        (
            "fn f(xs: c) -> Int where Iterable[c, Item = () -> Int] { var n = 0; for x in xs { let g: total () -> Int = x; n += g() }; n }\n",
            "f",
            SeedKind::WrittenFn,
        ),
        // `Iter` plain in the bound, run by `for` against a `total` `Iterator` impl inside `f`.
        (
            "type It[f] = It(f)\nimpl Iterator[It[total () -> Int]] { type Item = Int\n  fn next(self) { let It(g) = self; let _ = g(); None } }\nfn f(xs: c) -> Int where Iterable[c, Item = Int, Iter = It[() -> Int]] { var n = 0; for x in xs { n += x }; n }\n",
            "f",
            SeedKind::WrittenFn,
        ),
    ] {
        assert_objection(src, &[owner], Some(seed));
    }
}

#[test]
fn a_bound_on_a_record_row_is_read_as_one_on_the_record_made_of_it() {
    let same = "fn same(p: {x: Int | r}, q: {x: Int | r}) { p == q }";
    let ph = "type Ph[a] = Ph(Int) derive(Eq)\nfn tag(f: a) -> Ph[a] { Ph(1) }";
    for arg in ["fn() { 1 }", "1"] {
        let call = format!("same({{x: 1, y: tag({arg})}}, {{x: 1, y: tag({arg})}})");
        assert_accepted(&format!("{ph}\n{same}\nfn go() -> Bool {{\n  {call}\n}}\n"));
        assert_accepted(&format!("{ph}\nfn go() -> Bool {{\n  {same}\n  {call}\n}}\n"));
    }
    let linked = "\
fn spin() -> Int { while false {}; 1 }
fn one() -> Int { 1 }
type Ph[a] = Ph(Int)
total fn tag(f: a) -> Ph[a] { Ph(1) }
trait Run[a] { total fn run(x: a) -> Int }
impl Run[total () -> Int] { fn run(f) { f() } }
impl Eq[Ph[t]] where Run[t] { fn eq(x, y) { true } }
";
    for (first, bad) in [("spin", true), ("one", false)] {
        let call = format!("same({{x: 1, y: tag({first})}}, {{x: 1, y: tag(one)}})");
        for src in [
            format!("{linked}{same}\nfn u() -> Bool {{ {call} }}\n"),
            format!("{linked}fn u() -> Bool {{ {same}; {call} }}\n"),
        ] {
            if bad {
                assert_objection(&src, &["u"], Some(SeedKind::While));
            } else {
                assert_accepted(&src);
            }
        }
    }
}

#[test]
fn a_goal_of_a_local_fn_reads_a_type_settled_after_it() {
    // `xs` belongs to the lambda around `known`, which is generic in the key alone.
    // The last line settles what `xs` is, so `known`'s scheme on line 3 already
    // names a goal at that type.
    let program = |elem: &str| {
        format!(
            "fn go() -> Int {{\n  let r = fn(xs) {{\n    fn known(k) {{ has(xs, k) }}\n    if known(0) {{ 1 }} else {{ 0 }}\n  }}\n  r([{elem}])\n}}\n"
        )
    };
    assert_eq!(reports(&program("fn() { 1 }")), [("bound_fn_type", 3)]);
    assert!(check_labels_off(&program("1")).1.is_accepted());
}

#[test]
fn a_generic_local_fn_without_a_recorded_scheme_is_reported() {
    // Inference records one for each, so the table is changed by hand.
    let (mut checked, s) = check_labels_off("total fn go() -> Int { total fn size(xs) { len(xs) }; size([1]) }\n");
    assert!(s.is_accepted(), "{s:?}");
    checked.typed.local_fn_schemes.clear();
    let s = termination::check(&checked.resolved, &checked.typed, &checked.sources, true);
    let kinds: Vec<_> = s.unsupported.iter().map(|u| u.kind).collect();
    assert_eq!(kinds, ["missing_scheme"]);
}

#[test]
fn iterator_next_is_the_only_library_trait_method_that_may_loop() {
    use ker::termination::summary::build_method_summary;

    let (checked, _) = check_labels_off("fn main() -> Int { 0 }\n");
    let (r, t) = (&checked.resolved, &checked.typed);
    let mut may_loop = Vec::new();
    for tr in &r.traits {
        for (i, m) in tr.methods.iter().enumerate() {
            let summary = build_method_summary(r, t, tr.id, i as u32, 1)
                .unwrap_or_else(|u| panic!("no summary of {}.{}: {u:?}", tr.name, m.name));
            let QTy::Fn(f) = &summary.interface else {
                panic!("expected a function, got {:?}", summary.interface);
            };
            let own = f.own();
            // A seed of any kind that reaches the method's own qualifier.
            if summary.solved.from_may_loop.iter().any(|&(slot, _)| summary.slots[slot].q == own) {
                may_loop.push(format!("{}.{}", tr.name, m.name));
            }
        }
    }
    assert_eq!(may_loop, ["Iterator.next"]);
}

#[test]
fn operators_and_polymorphic_literals_through_bounds() {
    assert_objection(
        "\
fn spin() -> Int { while false {}; 1 }
total fn t(x: a) -> a where Add[a], FromInt[a] { let _ = spin(); x + 1 }
",
        &["t"],
        Some(SeedKind::While),
    );
    for src in [
        "total fn t(x: a) -> a where Neg[a], Real[a] { -(x * x) }\n",
        "total fn t(x: a) -> a where Add[a], FromInt[a] { x + 1 }\n",
        "total fn t(x: a) -> a where Mul[a], FromFloat[a] { x * 0.5 }\n",
        "total fn t(x: a, y: a) -> Bool where Eq[a] { x == y }\n",
        "total fn t(x: a, y: a) -> Bool where Ord[a] { x < y }\n",
        "total fn t(x: a, y: a) -> String where Ord[a] { if x < y { \"{len(\"a\")}\" } else { \"b\" } }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {:?}", s);
    }
}

#[test]
fn string_interpolation_runs_parts_and_calls_display() {
    for (src, owner) in [
        ("fn spin() -> Int { while false {}; 1 }\ntotal fn t() -> String { \"n {spin()}\" }\n", "t"),
        ("fn spin() -> Int { while false {}; 1 }\ntotal fn t(x: Int) -> String { \"{x} {x + spin()}\" }\n", "t"),
        ("fn spin() -> Int { while false {}; 1 }\ntotal fn t(x: Int) -> String { \"a{\"b{x + spin()}\"}\" }\n", "t"),
        ("fn spin() -> Int { while false {}; 1 }\ntotal fn t(k: () -> Int ! e) -> String ! e { \"n {k()}\" }\ntotal fn g() -> String { t(spin) }\n", "g"),
        ("fn spin() -> Int { while false {}; 1 }\ntotal fn t() -> String { let f = fn() { \"n {spin()}\" }; f() }\n", "t"),
        ("fn spin() -> Int { while false {}; 1 }\neffect Ask { ask(n: String) -> Int }\ntotal fn go() -> Int { handle { ask(\"a\") } { ask(n) => resume(len(\"{n}{spin()}\")) } }\n", "go"),
    ] {
        assert_objection(src, &[owner], Some(SeedKind::While));
    }
    for src in [
        "total fn t(x: Int) -> String { \"n {x}\" }\n",
        "total fn t(x: Float) -> String { \"{x:.2}\" }\n",
        "total fn t(k: () -> Int ! e) -> String ! e { \"n {k()}\" }\n",
        "fn spin() -> Int { while false {}; 1 }\ntotal fn t() -> Int { let f = fn() { \"n {spin()}\" }; 1 }\n",
        "total fn t(x: a) -> String where Display[a] { \"{x}\" }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {:?}", s);
    }
}

#[test]
fn trait_indexing_and_multi_step_places_route_through_index_methods() {
    for (src, owner) in [
        ("fn spin() -> Int { while false {}; 1 }\ntotal fn t() -> Int { var d = [1: 2]; d[1] = spin(); len(d) }\n", "t"),
        ("fn spin() -> Int { while false {}; 1 }\ntotal fn t() -> Int { var d = [1: 2]; d[spin()] = 1; len(d) }\n", "t"),
        ("fn spin() -> Int { while false {}; 1 }\nfn u(d: SortedDict[Int, SortedDict[Int, Int]]) -> Int { let r: total () -> Int = fn() { var m = d; m[0][1] = spin(); 1 }; r() }\n", "u"),
        ("fn spin() -> Int { while false {}; 1 }\nfn u(d: SortedDict[Int, SortedDict[Int, Int]]) -> Int { let r: total () -> Int = fn() { var m = d; m[spin()][1] = 2; 1 }; r() }\n", "u"),
        ("fn spin() -> Int { while false {}; 1 }\nfn u(d: SortedDict[Int, SortedDict[Int, Int]]) -> Int { let r: total () -> Int = fn() { var m = d; m[0][spin()] = 2; 1 }; r() }\n", "u"),
    ] {
        assert_objection(src, &[owner], Some(SeedKind::While));
    }
    for src in [
        "total fn t() -> Int { var d = [1: 2]; d[1] = 3; len(d) }\n",
        "fn u(x: Tensor[Float, Fin[2]]) -> Float { x[0] }\n",
        "fn u(d: SortedDict[String, Int]) -> Int { d[\"a\"] }\n",
        "fn u(d: SortedDict[Int, SortedDict[Int, Int]]) -> Int { let r: total () -> Int = fn() { var m = d; m[0][1] = 3; m[0][1] += 4; m[0][1] }; r() }\n",
        "fn u(x: c, k: k) -> v where Index[c, Key = k, Val = v] { x[k] }\n",
        "fn u(x: c, k: k, v: v) -> c where IndexSet[c, Key = k, Val = v] { var y = x; y[k] = v; y }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {:?}", s);
    }
}

#[test]
fn a_place_with_two_calls_of_index_checks_each_step() {
    let program = |val: &str, new: &str| {
        format!(
            "fn spin() -> Int {{ while false {{}}; 1 }}\nfn go(d: SortedDict[Int, SortedDict[Int, {val}]]) -> SortedDict[Int, SortedDict[Int, {val}]] {{\n  var m = d\n  m[0][1] = {new}\n  m\n}}\n"
        )
    };
    assert!(check_labels_off(&program("() -> Int", "fn() { 1 }")).1.is_accepted());
    assert!(check_labels_off(&program("Int", "1")).1.is_accepted());
    assert!(check_labels_off(&program("total () -> Int", "fn() { 1 }")).1.is_accepted());
    assert_objection(&program("total () -> Int", "spin"), &["go"], Some(SeedKind::While));
}

#[test]
fn a_place_goes_on_from_an_index_of_a_type_variable_only_as_its_last_step() {
    // What `y[0]` gives is in a bound of `go` alone, so a step after it is reported.
    let program = |assign: &str| {
        format!(
            "fn go(x: c) -> c where IndexSet[c, Key = Int, Val = Array[Int]] {{\n  var y = x\n  {assign}\n  y\n}}\n"
        )
    };
    assert_eq!(reports(&program("y[0][1] = 2")), [("place_index_val_unknown", 3)]);
    assert!(check_labels_off(&program("y[0] = [2]")).1.is_accepted());
}

#[test]
fn dict_literal_typed_as_sorted_dict_checks_entries_and_keys() {
    assert_objection(
        "\
fn spin() -> Int { while false {}; 1 }
total fn t() -> Int { let d: SortedDict[Int, Int] = [1: spin()]; len(d) }
",
        &["t"],
        Some(SeedKind::While),
    );
    assert_objection(
        "\
fn spin() -> Int { while false {}; 1 }
fn u() -> SortedDict[Int, total () -> Int] { [1: spin] }
",
        &["u"],
        Some(SeedKind::While),
    );
    let ok = "fn u() -> Int { let d: SortedDict[Int, Int] = [1: 2]; len(d) }\n";
    assert!(check_labels_off(ok).1.is_accepted());
    let key_fn = "\
type Ph[a] = Ph(Int) derive(Eq, Ord)
fn tag(f: a) -> Ph[a] { Ph(1) }
fn u() -> SortedDict[Ph[() -> Int], Int] { [tag(fn() { 1 }): 1] }
";
    assert_accepted(key_fn);
    let key_fn_written_ok = "\
type Ph[a] = Ph(Int)
impl Ord[Ph[total () -> Int]] { fn cmp(x, y) { Equal } }
fn tag(f: a) -> Ph[a] { Ph(1) }
fn u() -> SortedDict[Ph[total () -> Int], Int] { [tag(fn() { 1 }): 1] }
";
    assert!(check_labels_off(key_fn_written_ok).1.is_accepted());
    let key_fn_written_bad = "\
fn spin() -> Int { while false {}; 1 }
type Ph[a] = Ph(Int)
impl Ord[Ph[total () -> Int]] { fn cmp(x, y) { Equal } }
fn tag(f: a) -> Ph[a] { Ph(1) }
fn u() -> SortedDict[Ph[total () -> Int], Int] { [tag(spin): 1] }
";
    assert_objection(key_fn_written_bad, &["u"], Some(SeedKind::While));
}

#[test]
fn dot_calls_match_direct_calls_for_functions_methods_builtins_pipes_and_groups() {
    for src in [
        "type P = P(Int)\nfn shift(p: P, by: Int) -> Int { let P(n) = p; n + by }\ntotal fn t() -> Int { P(1).shift(1) }\n",
        "type B[t] = B(t)\nfn ap(b: B[() -> Int ! e]) -> Int ! e { let B(k) = b; k() }\ntotal fn t() -> Int { B(fn() { 1 }).ap() }\n",
        "total fn t(xs: Array[Int]) -> Int { xs.map(fn(x) { x + 1 }).fold(0, fn(a, b) { a + b }) }\n",
        "total fn t(xs: Array[Int]) -> Int { xs.len() }\n",
        "total fn t(xs: Array[Int]) -> Array[Int] { xs.push(1) }\n",
        "type P = P(Int)\nfn shift(p: P, by: Int) -> Int { let P(n) = p; n + by }\ntotal fn t() -> Int { 4 |> P(1).shift() }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }

    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntype P = P(Int)\nfn bad(p: P) -> Int { spin() }\ntotal fn t() -> Int { P(1).bad() }\n",
        &["t"],
        Some(SeedKind::While),
    );
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntype P = P(Int)\nfn shift(p: P, by: Int) -> Int { let P(n) = p; n + by }\ntotal fn t() -> Int { P(spin()).shift(1) }\n",
        &["t"],
        Some(SeedKind::While),
    );
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntype B[t] = B(t)\nfn ap(b: B[() -> Int ! e]) -> Int ! e { let B(k) = b; k() }\ntotal fn t() -> Int { B(spin).ap() }\n",
        &["t"],
        Some(SeedKind::While),
    );
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntotal fn t(xs: Array[Int]) -> Array[Int] { xs.map(fn(x) { x + spin() }) }\n",
        &["t"],
        Some(SeedKind::While),
    );
    assert_objection(
        "trait Go[a] { fn go(x: a) -> Int }\nimpl Go[Int] { fn go(x) { x } }\ntotal fn t() -> Int { 1.go() }\n",
        &["t"],
        Some(SeedKind::TraitMethod),
    );
    assert_objection(
        "type N = Z | S(N)\nfn spin() -> Int { while false {}; 1 }\ntotal fn f(n: N) -> Int { match n { Z => 0, S(m) => m.h() } }\ntotal fn h(n: N) -> Int { match n { Z => spin(), S(m) => m.f() } }\n",
        &["h"],
        Some(SeedKind::While),
    );
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntype B[t] = B(t)\nfn need(b: B[total () -> Int]) -> Int { let B(k) = b; k() }\nfn u() -> Int { B(spin).need() }\n",
        &["u"],
        Some(SeedKind::While),
    );
    let dot_fn_head = "\
fn spin() -> Int { while false {}; 1 }
trait Run[a] { total fn run(x: a) -> Int }
impl Run[total () -> Int] { fn run(x) { x() } }
fn u() -> Int { spin.run() }
";
    assert_objection(dot_fn_head, &["u"], Some(SeedKind::While));
}

#[test]
fn named_arguments_reorder_parameters_and_pass_through_unused_names() {
    for src in [
        "total fn t(xs: Array[Int]) -> Array[Int] { xs.push(x: 1) }\n",
        "type R = R { hold: total (Int, total () -> Int) -> Int }\ntotal fn t(r: R) -> Int { with r.hold(name: 1); 1 }\n",
        "fn spin() -> Int { while false {}; 1 }\ntype P = P(Int)\nfn f(p: P, a: total () -> Int = fn() { 1 }, b: () -> Int = fn() { 1 }) -> Int { 1 }\nfn u() -> Int { P(1).f(b: spin) + P(1).f(b: spin, a: fn() { 2 }) }\n",
        "effect E { op(x: Int, y: Int) -> Int }\ntotal fn go() -> Int { handle { h.op(y: 2, x: 1) } as h { op(x, y) => resume(x + y) } }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }

    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntotal fn t(xs: Array[Int]) -> Array[Int] { xs.push(x: spin()) }\n",
        &["t"],
        Some(SeedKind::While),
    );
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntotal fn t() -> Int { let xs = [fn() { 1 }].push(x: spin); var n = 0; for f in xs { n += f() }; n }\n",
        &["t"],
        Some(SeedKind::While),
    );
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntype R = R { hold: total (Int, total () -> Int) -> Int }\ntotal fn t(r: R) -> Int { with r.hold(name: spin()); 1 }\n",
        &["t"],
        Some(SeedKind::While),
    );
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntype P = P(Int)\nfn f(p: P, a: total () -> Int = fn() { 1 }, b: () -> Int = fn() { 1 }) -> Int { 1 }\nfn u() -> Int { P(1).f(b: spin, a: fn() { 2 }) + P(1).f(b: fn() { 2 }, a: spin) }\n",
        &["u"],
        Some(SeedKind::While),
    );
}

#[test]
fn capability_operation_named_function_arguments_follow_declared_parameter_order() {
    let accepted = "\
fn spin() -> Int { while false {}; 1 }
cap effect Gate { check(must: total () -> Int, free: () -> Int) -> Int }
fn go() -> Int { handle c.check(free: spin, must: fn() { 2 }) as c { check(must, free) => resume(must()) } }
";
    let (_, s) = check_labels_off(accepted);
    assert!(s.is_accepted(), "expected accepted for:\n{accepted}\ngot {s:?}");

    let objection = "\
fn spin() -> Int { while false {}; 1 }
cap effect Gate { check(must: total () -> Int, free: () -> Int) -> Int }
fn go() -> Int { handle c.check(free: fn() { 2 }, must: spin) as c { check(must, free) => resume(must()) } }
";
    assert_objection(objection, &["go"], Some(SeedKind::While));
}

#[test]
fn default_arguments_run_at_call_sites_that_omit_them() {
    for src in [
        "fn spin() -> Int { while false {}; 1 }\nfn f(n: Int = spin()) -> Int { n }\n",
        "fn spin() -> Int { while false {}; 1 }\nfn f(n: Int = spin()) -> Int { n }\ntotal fn g() -> Int { f(1) }\n",
        "fn spin() -> Int { while false {}; 1 }\neffect Ask { ask(n: Int = spin()) -> Int }\ntotal fn t() -> Int ! Ask { ask(2) }\n",
        "struct R { x: Int = 1, y: Int }\ntotal fn t() -> R { R { y: 2 } }\n",
        "fn spin() -> Int { while false {}; 1 }\ntrait Dd[a] { fn dd(x: a, n: Int = spin()) -> Int }\nimpl Dd[Int] { fn dd(x, n) { n } }\nfn u() -> Int { dd(1) }\n",
        "fn spin() -> Int { while false {}; 1 }\ntype P = P(Int)\nfn f(p: P, n: Int = spin()) -> Int { n }\ntotal fn g() -> Int { P(1).f(2) + P(1).f(n: 3) }\n",
        "fn spin() -> Int { while false {}; 1 }\ncap effect Cfg { get(k: Int = spin()) -> Int }\ntotal fn go2() -> Int { handle c.get(k: 2) as c { get(k) => resume(k) } }\n",
        "fn spin() -> Int { while false {}; 1 }\ncap effect Run { run(n: Int = spin(), k: total () -> Int = fn() { 1 }) -> Int }\ntotal fn g() -> Int { handle { with r.run(n: 2); 1 } as r { run(n, k) => resume(n + k()) } }\n",
        "type N = Z | S(N)\ntotal fn f(n: N, k: Int = 1) -> Int { match n { Z => k, S(m) => f(m) } }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }

    for (src, owner) in [
        ("fn spin() -> Int { while false {}; 1 }\nfn f(n: Int = spin()) -> Int { n }\ntotal fn g() -> Int { f() }\n", "g"),
        ("fn spin() -> Int { while false {}; 1 }\neffect Ask { ask(n: Int = spin()) -> Int }\ntotal fn t() -> Int ! Ask { ask() }\n", "t"),
        ("fn spin() -> Int { while false {}; 1 }\nstruct R { x: Int = spin(), y: Int }\ntotal fn t() -> R { R { y: 2 } }\n", "t"),
        ("fn spin() -> Int { while false {}; 1 }\ntype P = P(Int)\nfn f(p: P, n: Int = spin()) -> Int { n }\ntotal fn g() -> Int { P(1).f() }\n", "g"),
        ("fn spin() -> Int { while false {}; 1 }\ncap effect Cfg { get(k: Int = spin()) -> Int }\ntotal fn go2() -> Int { handle c.get() as c { get(k) => resume(k) } }\n", "go2"),
        ("fn spin() -> Int { while false {}; 1 }\nfn f(n: Int = spin(), k: () -> Int = fn() { 1 }) -> Int { n }\ntotal fn g() -> Int { with f(); 1 }\n", "g"),
        ("fn spin() -> Int { while false {}; 1 }\ncap effect Run { run(n: Int = spin(), k: total () -> Int = fn() { 1 }) -> Int }\ntotal fn g() -> Int { handle { with r.run(); 1 } as r { run(n, k) => resume(n + k()) } }\n", "g"),
        ("fn spin() -> Int { while false {}; 1 }\ncap effect Run { run(n: Int = 1, k: total () -> Int = fn() { 1 }) -> Int }\ntotal fn g() -> Int { handle { with r.run(n: 2); while false {}; 1 } as r { run(n, k) => resume(n + k()) } }\n", "g"),
    ] {
        assert_objection(src, &[owner], Some(SeedKind::While));
    }

    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntrait De[a] { total fn de(x: a) -> Int\n  fn df(x: a, n: Int = spin()) -> Int }\ntotal fn t(x: a) -> Int where De[a] { df(x) }\n",
        &["t"],
        None,
    );
}

#[test]
fn total_and_public_defaults_and_written_parameter_marks() {
    for src in [
        "total fn f(n: Int = 1 + 1) -> Int { n }\ntotal fn g() -> Int { f() + f(2) }\n",
        "pub total fn f(n: Int = 1 + 1) -> Int { n }\ntotal fn g() -> Int { f() }\n",
        "pub effect Ask { ask(n: Int = 1 + 1) -> Int }\ntotal fn t() -> Int ! Ask { ask() }\n",
        "trait Dd[a] { total fn dd(x: a, n: Int = 2) -> Int }\nimpl Dd[Int] { fn dd(x, n) { n } }\ntotal fn t() -> Int { dd(1) + 1.dd() + 1.dd(n: 3) }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }

    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntotal fn f(n: Int = spin()) -> Int { n }\n",
        &["f"],
        Some(SeedKind::While),
    );
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\nfn f(k: total () -> Int = spin) -> Int { k() }\n",
        &["f"],
        Some(SeedKind::While),
    );
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\nstruct R { f: total () -> Int = spin, y: Int }\n",
        &["R"],
        Some(SeedKind::While),
    );
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntrait Dd[a] { total fn dd(x: a, n: Int = spin()) -> Int }\nimpl Dd[Int] { fn dd(x, n) { n } }\n",
        &["Dd.dd"],
        Some(SeedKind::While),
    );
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\neffect Ask { ask(k: total () -> Int = spin) -> Int }\n",
        &["Ask.ask"],
        Some(SeedKind::While),
    );
    assert_objection(
        "pub fn f(n: Int = 1 + 1) -> Int { n }\ntotal fn g() -> Int { f() }\n",
        &["g"],
        Some(SeedKind::PubFn),
    );
    assert_objection(
        "fn low(n: Int) -> Bool { while false {}; n > 0 }\nfn f(a: Int = 1) -> Int spec requires low(a) { a }\nfn g() -> Int { f() }\n",
        &["<requires>"],
        Some(SeedKind::While),
    );
}

#[test]
fn function_valued_method_calling_and_generic_defaults() {
    for src in [
        "fn spin() -> Int { while false {}; 1 }\nfn f(k = spin) { k() }\ntotal fn g() -> Int { f(fn() { 1 }) }\n",
        "type P = P(Int)\nfn f(p: P, ys: Array[a] = []) -> Int { 1 }\ntotal fn g() -> Int { f(P(1)) + P(1).f() }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }

    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\nfn f(k = spin) { k() }\ntotal fn g() -> Int { f() }\n",
        &["g"],
        Some(SeedKind::While),
    );
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\nstruct R { f: () -> Int = spin, y: Int }\ntotal fn t() -> Int { let r = R { y: 2 }; (r.f)() }\n",
        &["t"],
        Some(SeedKind::WrittenFn),
    );
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntype P = P(Int)\nfn f(p: P, k = spin) { k() }\ntotal fn g() -> Int { P(1).f() }\n",
        &["g"],
        Some(SeedKind::While),
    );
    assert_objection(
        "trait Go[a] { fn go(x: a) -> Int }\nimpl Go[Int] { fn go(x) { x } }\nfn f(n: Int = go(1)) -> Int { n }\ntotal fn g() -> Int { f() }\n",
        &["g"],
        Some(SeedKind::TraitMethod),
    );
}

#[test]
fn tests_may_loop_and_run_looping_code() {
    for src in [
        "test \"t\" { }\n",
        "test \"t\" { while false {}; assert 1 == 1 }\n",
        "fn slow(n: Int) -> Int { while false {}; n }\ntest \"t\" { let r = slow(3); assert r == 3 }\n",
        "test \"t\" { fn inner() -> Int { while false {}; 1 }; let r = inner(); assert r == 1 }\n",
        "effect Ask { ask() -> Int }\ntest \"t\" { let r = handle ask() { ask() => { while false {}; resume(1) } }; assert r == 1 }\n",
        "test \"t\" { if 1 < 2 { return () }; while false {} }\n",
        "fn down(n: Int) -> Int { if n == 0 { 0 } else { down(n - 1) } }\ntest \"t\" { let r = down(3); assert r == 0 }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }
}

#[test]
fn tests_are_judged_for_written_marks_and_values_handed_to_must_finish_owners() {
    use ker::termination::judge::OwnerKind;

    for src in [
        "total fn twice(k) { k() + k() }\ntest \"t\" { let r = twice(fn() { while false {}; 1 }); assert r == 2 }\n",
        "test \"t\" { let s = \"{1 + 1}\"; assert s == \"2\" }\n",
        "test \"t\" { let k: () -> Int = fn() { while false {}; 1 }; let r = k(); assert r == 1 }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }

    let cases: &[(&str, &[&str], SeedKind)] = &[
        (
            "total fn twice(k) -> Int { k() + k() }\ntest \"t\" { let r = twice(fn() { while false {}; 1 }); assert r == 2 }\n",
            &["<test>"],
            SeedKind::While,
        ),
        (
            "fn hold(k: total () -> Int) -> Int { 1 }\nfn slow() -> Int { while false {}; 1 }\ntest \"t\" { let r = hold(slow); assert r == 1 }\n",
            &["<test>"],
            SeedKind::While,
        ),
        (
            "test \"t\" { let k: total () -> Int = fn() { while false {}; 1 }; let r = k(); assert r == 1 }\n",
            &["<test>"],
            SeedKind::While,
        ),
        (
            "test \"t\" { total fn inner() -> Int { while false {}; 1 }; let r = inner(); assert r == 1 }\n",
            &["inner"],
            SeedKind::While,
        ),
        (
            "test \"t\" { total fn inner(k) -> Int { k() }; let r = inner(fn() { while false {}; 1 }); assert r == 1 }\n",
            &["<test>"],
            SeedKind::While,
        ),
        (
            "fn hold(k: total () -> Int) -> Int { 1 }\ntest \"t\" { let xs = [fn() { while false {}; 1 }]; let r = hold(xs[0]); assert r == 1 }\n",
            &["<test>"],
            SeedKind::While,
        ),
        (
            "fn hold(k: total () -> Int) -> Int { 1 }\ntest \"t\" { var f = fn() { 1 }; let r = hold(f); f = fn() { while false {}; 1 }; assert r == 1 }\n",
            &["<test>"],
            SeedKind::While,
        ),
        (
            "effect Put { put(k: () -> Int) -> Int }\nfn hold(k: total () -> Int) -> Int { 1 }\ntest \"t\" { let r = handle put(fn() { while false {}; 1 }) { put(k) => resume(hold(k)) }; assert r == 1 }\n",
            &["<test>"],
            SeedKind::WrittenFn,
        ),
        (
            "struct Job { run: total () -> Int }\ntest \"t\" { let j = Job { run: fn() { while false {}; 1 } }; assert 1 == 1 }\n",
            &["<test>"],
            SeedKind::While,
        ),
        (
            "total fn use2(k: total (Int) -> Int) -> Int { k(1) }\ntest \"t\" { let r = { with x <- use2(); while false {}; x }; assert r == 1 }\n",
            &["<test>"],
            SeedKind::While,
        ),
        (
            "fn hold(k: total (Int) -> Int) -> Int { 1 }\nfn down(n: Int) -> Int { if n == 0 { 0 } else { down(n - 1) } }\ntest \"t\" { let r = hold(down); assert r == 1 }\n",
            &["<test>"],
            SeedKind::Recursion,
        ),
        (
            "fn f(k) -> Int { assert k() == 1; 2 }\ntest \"t\" { let r = f(fn() { while false {}; 1 }); assert r == 2 }\n",
            &["<test>"],
            SeedKind::While,
        ),
    ];
    for &(src, owners, seed) in cases {
        assert_objection(src, owners, Some(seed));
    }

    let (_, s) = check_labels_off(cases[0].0);
    assert_eq!(s.objections[0].owner, OwnerKind::Test("t".to_string()));
    assert_eq!(s.objections[0].owner_line, 2);
}

#[test]
fn multiple_tests_and_test_beside_total_fn_are_judged_independently() {
    let two = "\
fn hold(k: total () -> Int) -> Int { 1 }
test \"one\" { let r = hold(fn() { 1 }); assert r == 1 }
test \"two\" { let r = hold(fn() { while false {}; 1 }); assert r == 1 }
";
    let (_, s) = check_labels_off(two);
    assert!(s.unsupported.is_empty(), "{s:?}");
    assert_eq!(owner_names(&s), vec!["<test>"]);
    assert_eq!(s.objections[0].owner_line, 3);

    let beside = "\
total fn go() -> Int { while false {}; 1 }
test \"t\" { let r = go(); assert r == 1 }
";
    assert_objection(beside, &["go"], Some(SeedKind::While));
}

#[test]
fn properties_may_loop_and_are_judged_on_marks_closed_callees_and_checks() {
    use ker::termination::judge::{CheckKind, OwnerKind};

    for src in [
        "test \"p\" (n: Int) { n == n }\n",
        "test \"p\" (n: Int) { while false {}; n == n }\n",
        "test \"p\" (n: Int, s: String) { n == n }\n",
        "test \"p\" (xs: Array[Int]) { len(xs) >= 0 }\n",
        "total fn add1(n: Int) -> Int { n + 1 }\ntest \"p\" (n: Int) { add1(n) == n + 1 }\n",
        "total fn twice(k) { k() + k() }\ntest \"p\" (n: Int) { twice(fn() { while false {}; n }) == n + n }\n",
        "test \"p\" (d: Dict[Int, Int]) { dict::len(d) >= 0 }\n",
        "test \"p\" ((a, b): (Int, Int)) { a + b == b + a }\n",
        "test \"p\" (n: Int) { if n == 0 { return true }; n == n }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }

    let hand_loop = "\
fn hold(k: total () -> Int) -> Int { 1 }
test \"p\" (n: Int) { hold(fn() { while false {}; n }) == 1 }
";
    assert_objection(hand_loop, &["<test>"], Some(SeedKind::While));
    let (_, s) = check_labels_off(hand_loop);
    assert_eq!(s.objections[0].owner, OwnerKind::Test("p".to_string()));
    assert_eq!(s.objections[0].owner_line, 2);

    let closed_callee = "\
total fn twice(k) -> Int { k() + k() }
test \"p\" (n: Int) { twice(fn() { while false {}; n }) == n + n }
";
    assert_objection(closed_callee, &["<test>"], Some(SeedKind::While));

    let prop_assert = "\
fn low(n: Int) -> Bool { while false {}; n == n }
test \"p\" (n: Int) { assert low(n); true }
";
    assert_objection(prop_assert, &["<assert>"], Some(SeedKind::While));
    let (_, s) = check_labels_off(prop_assert);
    assert_eq!(
        s.objections[0].owner,
        OwnerKind::Check {
            kind: CheckKind::Assert,
            enclosing: Some(Box::new(OwnerKind::Test("p".to_string()))),
        }
    );

    let closure_kept = "\
test \"p\" (n: Int) { let g = fn() { while false {}; n }; assert g() == n; true }
";
    assert_objection(closure_kept, &["<assert>"], Some(SeedKind::While));
}

#[test]
fn property_generators_check_arbitrary_impl_and_report_function_inputs() {
    use ker::termination::judge::OwnerKind;

    let ok_struct = "\
struct W { n: Int }
impl Arbitrary[W] { fn arbitrary(size) { W { n: 1 } } }
test \"p\" (w: W) { w.n == 1 }
";
    let (_, s) = check_labels_off(ok_struct);
    assert!(s.is_accepted(), "expected accepted, got {s:?}");

    let looping_arb = "\
struct W { n: Int }
impl Arbitrary[W] { fn arbitrary(size) { while false {}; W { n: 1 } } }
test \"p\" (w: W) { w.n == 1 }
";
    assert_objection(looping_arb, &["Arbitrary.arbitrary"], Some(SeedKind::While));
    let (_, s) = check_labels_off(looping_arb);
    assert_eq!(s.objections[0].owner, OwnerKind::method("Arbitrary", "arbitrary"));

    // Property inputs whose type carries a function link with hand-written
    // `Arbitrary` instances and follow derived `Arbitrary` instances into their
    // parts (phantom parameters carry no constructor field, so they accept).
    assert_objection(
        "\
struct W[a] { v: a }
fn hold(k: total () -> Int) -> Int { 1 }
impl Arbitrary[W[() -> Int]] { fn arbitrary(size) { W { v: fn() { 1 } } } }
test \"p\" (w: W[() -> Int]) { hold(w.v) == 1 }
",
        &["<test>"],
        Some(SeedKind::WrittenFn),
    );
    let total_arb = "\
struct W[a] { v: a }
fn hold(k: total () -> Int) -> Int { 1 }
impl Arbitrary[W[total () -> Int]] { fn arbitrary(size) { W { v: fn() { 1 } } } }
test \"p\" (w: W[total () -> Int]) { hold(w.v) == 1 }
";
    let (_, s) = check_labels_off(total_arb);
    assert!(s.is_accepted(), "expected accepted for:\n{total_arb}\ngot {s:?}");
    for src in [
        "\
type Ph[a] = Ph(Int)
test \"p\" (x: Ph[() -> Int]) { true }
",
        "\
type Ph[a] = Ph(Int)
type Holder = Holder(Dict[Ph[() -> Int], Int])
test \"p\" (h: Holder) { true }
",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }
}

const GENERATED_COLLECTION_KEY_PREAMBLE: &str = "\
type KeyBox[t] = KeyBox(t)
type Marker = Marker
type Step[t] = Step
impl Iterator[Step[t]] where Ord[t] {
  type Item = Int
  fn next(self) { None }
}
impl Iterable[Marker] {
  type Item = Int
  type Iter = Step[KeyBox[total () -> Int]]
  fn iter(self) { Step }
}
impl Ord[KeyBox[total () -> Int]] {
  fn cmp(x, y) { let KeyBox(f) = x; let _ = f(); Equal }
}
fn plain_fn() -> Int { 1 }
impl Arbitrary[KeyBox[() -> Int]] where Iterable[Marker] {
  fn arbitrary(size) { KeyBox(plain_fn) }
}
";

#[test]
fn generated_collection_dict_key_meets_ord_at_arbitrary_key() {
    // The keys of a generated collection are what `Arbitrary.arbitrary` gives
    // for the key type, and `Ord` of a generated collection's key is met at
    // the generated key.
    let src = format!(
        "{GENERATED_COLLECTION_KEY_PREAMBLE}test \"p\" (d: Dict[KeyBox[() -> Int], Int]) {{ true }}\n"
    );
    assert_objection(&src, &["<test>"], Some(SeedKind::WrittenFn));
}

#[test]
fn generated_collection_set_key_meets_ord_at_arbitrary_key() {
    let src = format!(
        "{GENERATED_COLLECTION_KEY_PREAMBLE}test \"p\" (s: Set[KeyBox[() -> Int]]) {{ true }}\n"
    );
    assert_objection(&src, &["<test>"], Some(SeedKind::WrittenFn));
}

#[test]
fn generated_collection_key_accepts_total_fn_from_arbitrary() {
    let src = "\
type KeyBox[t] = KeyBox(t)
type Marker = Marker
type Step[t] = Step
impl Iterator[Step[t]] where Ord[t] {
  type Item = Int
  fn next(self) { None }
}
impl Iterable[Marker] {
  type Item = Int
  type Iter = Step[KeyBox[total () -> Int]]
  fn iter(self) { Step }
}
impl Ord[KeyBox[total () -> Int]] {
  fn cmp(x, y) { let KeyBox(f) = x; let _ = f(); Equal }
}
total fn total_fn() -> Int { 1 }
impl Arbitrary[KeyBox[total () -> Int]] where Iterable[Marker] {
  fn arbitrary(size) { KeyBox(total_fn) }
}
test \"p\" (d: Dict[KeyBox[total () -> Int], Int]) { true }
";
    assert_accepted(src);
}

#[test]
fn generated_collection_key_accepts_plain_data_keys() {
    let src = "\
type PlainKey = PlainKey(Int) derive(Eq, Ord, Arbitrary)
test \"p\" (d: Dict[Int, Int], s: Set[Int], d2: Dict[PlainKey, Int], s2: Set[PlainKey]) { true }
";
    assert_accepted(src);
}

#[test]
fn generated_collection_second_collection_key_meets_ord() {
    let second_src = format!(
        "{GENERATED_COLLECTION_KEY_PREAMBLE}test \"p\" (a: Dict[Int, Int], b: SortedDict[KeyBox[() -> Int], Int]) {{ true }}\n"
    );
    assert_objection(&second_src, &["<test>"], Some(SeedKind::WrittenFn));

    let first_src = format!(
        "{GENERATED_COLLECTION_KEY_PREAMBLE}test \"p\" (b: SortedDict[KeyBox[() -> Int], Int], a: Dict[Int, Int]) {{ true }}\n"
    );
    assert_objection(&first_src, &["<test>"], Some(SeedKind::WrittenFn));

    let total_src = "\
type KeyBox[t] = KeyBox(t)
type Marker = Marker
type Step[t] = Step
impl Iterator[Step[t]] where Ord[t] {
  type Item = Int
  fn next(self) { None }
}
impl Iterable[Marker] {
  type Item = Int
  type Iter = Step[KeyBox[total () -> Int]]
  fn iter(self) { Step }
}
impl Ord[KeyBox[total () -> Int]] {
  fn cmp(x, y) { let KeyBox(f) = x; let _ = f(); Equal }
}
total fn total_fn() -> Int { 1 }
impl Arbitrary[KeyBox[total () -> Int]] where Iterable[Marker] {
  fn arbitrary(size) { KeyBox(total_fn) }
}
test \"p\" (a: Dict[Int, Int], b: SortedDict[KeyBox[total () -> Int], Int]) { true }
";
    assert_accepted(total_src);
}

#[test]
fn trait_and_effect_laws_walk_as_plain_callables_and_name_their_law() {
    use ker::termination::judge::{CheckKind, OwnerKind};

    for src in [
        "\
effect Ask { ask() -> Int  law same() { ask() } == { ask() } }
fn run(body: () -> a ! {Ask | e}) -> a ! e { handle body() { ask() => resume(1) } }
test laws Ask for run
",
        "\
effect Ask { ask() -> Int  law same() { ask() } == { ask() } }
fn run(body: () -> a ! {Ask | e}) -> a ! e { handle body() { ask() => { while false {}; resume(1) } } }
test laws Ask for run
",
        "\
trait M[a] { fn z() -> a  law same(x: a) { true } }
impl M[Int] { fn z() { 0 } }
",
        "\
fn slow() -> Int { while false {}; 1 }
trait M[a] { fn z() -> a  law same(x: a) { slow() == 1 } }
impl M[Int] { fn z() { 0 } }
",
        "\
effect Ask { ask() -> Int  law pos() requires { while false {}; true } { ask() > 0 } }
fn run(body: () -> a ! {Ask | e}) -> a ! e { handle body() { ask() => resume(1) } }
test laws Ask for run
",
        "\
effect Ask { ask() -> Int  law same() { ask() } == { ask() } }
fn run(body: () -> a ! {Ask | e}) -> a ! e { handle body() { ask() => resume(1) } }
test laws Ask for run without state
",
        "\
effect Ask { ask() -> Int  law same() { ask() } == { ask() } }
fn obs() -> Int ! {Ask} { ask() }
fn run(body: () -> a ! {Ask | e}) -> a ! e { handle body() { ask() => resume(1) } }
test laws Ask for run by obs
",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }

    let trait_law_obj = "\
fn hold(k: total () -> Int) -> Int { 1 }
trait M[a] { fn z() -> a  law same(x: a) { hold(fn() { while false {}; 1 }) == 1 } }
impl M[Int] { fn z() { 0 } }
";
    assert_objection(trait_law_obj, &["M.same"], Some(SeedKind::While));
    let (_, s) = check_labels_off(trait_law_obj);
    assert_eq!(s.objections[0].owner, OwnerKind::law("M", "same"));

    let effect_law_obj = "\
fn hold(k: total () -> Int) -> Int { 1 }
effect Ask { ask() -> Int  law same() { let a = hold(fn() { while false {}; 1 }); ask() } == { ask() } }
fn run(body: () -> a ! {Ask | e}) -> a ! e { handle body() { ask() => resume(1) } }
test laws Ask for run
";
    assert_objection(effect_law_obj, &["Ask.same"], Some(SeedKind::While));
    let (_, s) = check_labels_off(effect_law_obj);
    assert_eq!(s.objections[0].owner, OwnerKind::law("Ask", "same"));

    let effect_law_assert = "\
effect Ask { ask() -> Int  law same() { ask() } == { assert { while false {}; true }; ask() } }
fn run(body: () -> a ! {Ask | e}) -> a ! e { handle body() { ask() => resume(1) } }
test laws Ask for run
";
    assert_objection(effect_law_assert, &["<assert>"], Some(SeedKind::While));
    let (_, s) = check_labels_off(effect_law_assert);
    assert_eq!(
        s.objections[0].owner,
        OwnerKind::Check {
            kind: CheckKind::Assert,
            enclosing: Some(Box::new(OwnerKind::law("Ask", "same"))),
        }
    );

    // A standalone law with no impl or binding names its law.
    let standalone_law = "\
fn hold(k: total () -> Int) -> Int { 1 }
trait M[a] { fn z() -> a  law same(x: a) { hold(fn() { while false {}; 1 }) == 1 } }
";
    assert_objection(standalone_law, &["M.same"], Some(SeedKind::While));
}

#[test]
fn law_property_names_its_law_in_same_and_imported_module() {
    use ker::termination::judge::OwnerKind;

    // A law property whose handler's total label receives a loop objects under
    // the law's name (at the `test laws` binding line), not `<test>`.
    let same_mod = "\
effect Get[a] { get() -> a  law id() { let _ = get(); 0 } == { let _ = get(); 0 } }
fn with_loop(body: () -> r ! {Get[total () -> Int] | e}) -> r ! e {
    handle body() { get() => resume(fn() { while false {}; 0 }) }
}
test laws Get[total () -> Int] for with_loop
";
    let (_, s) = check_labels_off(same_mod);
    assert!(s.unsupported.is_empty(), "{s:?}");
    let prop_obj = s
        .objections
        .iter()
        .find(|o| o.owner_line == 5)
        .unwrap_or_else(|| panic!("expected objection on `test laws` line 5, got {s:?}"));
    assert_eq!(prop_obj.owner, OwnerKind::law("Get", "id"));
    assert_eq!(prop_obj.seed.kind, SeedKind::While);
    assert_eq!(owner_names(&s), vec!["with_loop", "Get.id"]);

    // When the effect stands in another module, both its hidden law function
    // and the generated law property use the bare `Effect.law` name.
    let lib_src = "\
fn need(k: total () -> Int) -> Int { 0 }
pub effect Get[a] {
    get() -> a
    law check() { let _ = need(fn() { while false {}; 0 }); let _ = get(); 0 } == { let _ = get(); 0 }
}
";
    let main_src = "\
use lib
fn with_loop(body: () -> r ! {lib::Get[total () -> Int] | e}) -> r ! e {
    handle body() { lib::get() => resume(fn() { while false {}; 0 }) }
}
test laws lib::Get[total () -> Int] for with_loop
";
    let loader = driver::memory_loader(vec![("lib.ker".to_string(), lib_src.to_string())]);
    let checked = driver::check_labels_off(driver::load("main.ker", main_src, &loader));
    assert!(checked.ok(), "expected labels-off inference to succeed:\n{}", checked.render());
    let s = termination::check(&checked.resolved, &checked.typed, &checked.sources, true);
    assert!(s.unsupported.is_empty(), "{s:?}");
    let law_objs: Vec<_> = s
        .objections
        .iter()
        .filter(|o| o.owner == OwnerKind::law("Get", "check"))
        .collect();
    assert_eq!(
        law_objs.len(),
        2,
        "expected both hidden law function and cross-module law property to share `Get.check`, got {s:?}"
    );
    assert!(law_objs.iter().all(|o| o.owner_name() == "Get.check"));
    assert!(s.objections.iter().all(|o| !o.owner_name().contains("::")));
}

#[test]
fn assert_checks_must_finish_wherever_they_stand() {
    use ker::termination::judge::{CheckKind, OwnerKind};

    for src in [
        "fn f(n: Int) -> Int { assert n == n; n }\n",
        "fn f(n: Int) -> Int { while false {}; assert n == n; n }\n",
        "fn low() -> Int { while false {}; 1 }\nfn f() -> Int { let v = low(); assert v == 1; v }\n",
        "fn f(n: Int) -> Int { assert n == n; n }\ntotal fn h() -> Int { f(1) }\n",
        "fn f(n: Int) -> Int { assert \"{n}\" == \"1\"; n }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }

    let cases: &[(&str, SeedKind)] = &[
        ("fn f(n: Int) -> Int { assert { while false {}; n == n }; n }\n", SeedKind::While),
        (
            "fn low(n: Int) -> Bool { while false {}; n > 0 }\nfn mid(n: Int) -> Bool { low(n) }\nfn f(n: Int) -> Int { assert mid(n); n }\n",
            SeedKind::While,
        ),
        (
            "fn low() -> Bool { while false {}; true }\nfn f() -> Int { let g = fn() { assert low(); 1 }; 2 }\n",
            SeedKind::While,
        ),
        (
            "effect Ask { ask() -> Int }\nfn low() -> Bool { while false {}; true }\nfn f() -> Int { handle ask() { ask() => { assert low(); resume(1) } } }\n",
            SeedKind::While,
        ),
        ("test \"t\" { assert { while false {}; true } }\n", SeedKind::While),
        (
            "fn f() -> Int { fn low() -> Bool { while false {}; true }; assert low(); 1 }\n",
            SeedKind::LocalFn,
        ),
        (
            "effect Ask { ask() -> Int }\nfn f() -> Int { assert (handle ask() { ask() => { while false {}; resume(1) } }) == 1; 2 }\n",
            SeedKind::While,
        ),
        (
            "effect Ask { ask() -> Int }\nfn low() -> Bool { while false {}; true }\nfn go() -> Int { handle ask() { ask() => resume(1), finally => { assert low() } } }\n",
            SeedKind::While,
        ),
        ("fn f() -> Int { assert { while false {}; true }; 1 }\nfn go() -> Int { 1 }\n", SeedKind::While),
        ("fn f() -> Int { fn g() -> Int { assert { while false {}; true }; 1 }; 2 }\n", SeedKind::While),
    ];
    for &(src, seed) in cases {
        assert_objection(src, &["<assert>"], Some(seed));
    }

    let (_, s) = check_labels_off(cases[0].0);
    assert_eq!(
        s.objections[0].owner,
        OwnerKind::Check {
            kind: CheckKind::Assert,
            enclosing: Some(Box::new(OwnerKind::Fn("f".to_string()))),
        }
    );
    let (_, s_test) = check_labels_off("test \"f\" { assert { while false {}; true } }\n");
    assert_eq!(
        s_test.objections[0].owner,
        OwnerKind::Check {
            kind: CheckKind::Assert,
            enclosing: Some(Box::new(OwnerKind::Test("f".to_string()))),
        }
    );
}

#[test]
fn assert_check_propagates_demand_on_parameters_and_honors_written_marks() {
    for src in [
        "fn f(k) -> Int { assert k() == 1; 2 }\nfn h() -> Int { f(fn() { 1 }) }\n",
        "fn f(k) -> Int { assert { let g = k; true }; k() }\nfn h() -> Int { f(fn() { while false {}; 1 }) }\n",
        "fn f(a, b) -> Int { assert a() == 1; b() }\nfn h() -> Int { f(fn() { 1 }, fn() { while false {}; 1 }) }\n",
        "fn f(k: total () -> Int) -> Int { assert k() == 1; 2 }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }

    let cases: &[(&str, &[&str], SeedKind)] = &[
        ("fn f(k) -> Int { assert k() == 1; 2 }\nfn h() -> Int { f(fn() { while false {}; 1 }) }\n", &["h"], SeedKind::While),
        ("fn f(k) -> Int { assert k() == 1; 2 }\nfn mid(k) -> Int { f(k) }\nfn h() -> Int { mid(fn() { while false {}; 1 }) }\n", &["h"], SeedKind::While),
        ("fn f(k) -> Int { let g = fn() { assert k() == 1; 2 }; g() }\nfn h() -> Int { f(fn() { while false {}; 1 }) }\n", &["h"], SeedKind::While),
        ("effect Put { put(k: total () -> Int) -> Int }\nfn f() -> Int { handle put(fn() { while false {}; 1 }) { put(k) => { assert k() == 1; resume(1) } } }\n", &["f"], SeedKind::While),
        ("fn f(mk) -> Int { let g = mk(); assert g() == 1; 2 }\nfn h() -> Int { f(fn() { fn() { while false {}; 1 } }) }\n", &["h"], SeedKind::While),
        ("effect Ask { ask() -> Int }\nfn go() -> Int { handle { let n = ask(); fn() { while false {}; n } } { ask() => resume(1), return(g) => { assert g() == 1; 1 } } }\n", &["go"], SeedKind::While),
        ("total fn run(k) { let n = k(); n }\nfn f(k) -> Int { assert run(k) == 1; 2 }\nfn h() -> Int { f(fn() { while false {}; 1 }) }\n", &["h"], SeedKind::While),
        ("fn f(a, b) -> Int { assert a() == 1; b() }\nfn h() -> Int { f(fn() { while false {}; 1 }, fn() { 1 }) }\n", &["h"], SeedKind::While),
        ("fn f(a, b, n: Int) -> Int { assert a() == 1; if n <= 0 { 1 } else { f(b, a, n - 1) } }\nfn h() -> Int { f(fn() { 1 }, fn() { while false {}; 1 }, 2) }\n", &["h"], SeedKind::While),
        ("fn f(k: () -> Int) -> Int { assert k() == 1; 2 }\n", &["<assert>"], SeedKind::WrittenFn),
        ("fn f(k: total () -> Int) -> Int { assert k() == 1; 2 }\nfn h() -> Int { f(fn() { while false {}; 1 }) }\n", &["h"], SeedKind::While),
        ("effect Put { put(k: () -> Int) -> Int }\nfn f() -> Int { handle put(fn() { 1 }) { put(k) => { assert k() == 1; resume(1) } } }\n", &["<assert>"], SeedKind::WrittenFn),
    ];
    for &(src, owners, seed) in cases {
        assert_objection(src, owners, Some(seed));
    }
}

#[test]
fn assert_check_owner_nesting_and_multiple_checks() {
    assert_objection(
        "total fn f(n: Int) -> Int { if n > 0 { assert { while false {}; n > 0 }; 1 } else { 2 } }\n",
        &["<assert>"],
        Some(SeedKind::While),
    );
    assert_objection(
        "fn low() -> Bool { while false {}; true }\nfn f() -> Int { assert low(); assert low(); 1 }\n",
        &["<assert>", "<assert>"],
        Some(SeedKind::While),
    );
    assert_objection(
        "fn low() -> Bool { while false {}; true }\nfn f() -> Int { assert low(); 1 }\ntotal fn go() -> Int { while false {}; 1 }\n",
        &["<assert>", "go"],
        Some(SeedKind::While),
    );
    assert_objection(
        "fn f() -> Int { total fn low() -> Bool { while false {}; true }; assert low(); 1 }\n",
        &["low"],
        Some(SeedKind::While),
    );
    assert_objection(
        "fn f() -> Int { assert { assert { while false {}; true }; true }; 1 }\n",
        &["<assert>"],
        Some(SeedKind::While),
    );
}

#[test]
fn assert_check_reads_from_vars_state_choices_handlers_and_thrown_values() {
    for src in [
        "fn f() -> Int { let g = fn() { while false {}; 1 }; let h = fn() { 1 }; assert h() == 1; g() }\n",
        "fn f() -> Int { var g = fn() { 1 }; var h = fn() { 1 }; assert g() == 1; h = fn() { while false {}; 1 }; 2 }\n",
        "effect Ask { ask() -> Int }\nfn go() -> Int { handle ask() state s = fn() { 1 } { ask() => { assert s() == 1; s = fn() { 2 }; resume(1) } } }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }

    let cases: &[(&str, SeedKind)] = &[
        ("fn f() -> Int { let g = fn() { while false {}; 1 }; assert g() == 1; 2 }\n", SeedKind::While),
        ("fn f() -> Int { var g = fn() { 1 }; assert g() == 1; g = fn() { while false {}; 1 }; 2 }\n", SeedKind::While),
        ("fn f(b: Bool) -> Int { let g = if b { fn() { 1 } } else { fn() { while false {}; 1 } }; assert g() == 1; 2 }\n", SeedKind::While),
        ("effect Ask { ask() -> Int }\nfn go() -> Int { handle ask() state s = fn() { 1 } { ask() => { assert s() == 1; s = fn() { while false {}; 1 }; resume(1) } } }\n", SeedKind::While),
        ("fn f() -> Int { var g = fn() { 1 }; for k in [fn() { while false {}; 1 }] { g = k }; assert g() == 1; 2 }\n", SeedKind::While),
        ("effect Get { get() -> (() -> Int) }\nfn f() -> Int { let g = handle get() { get() => resume(fn() { while false {}; 1 }) }; assert g() == 1; 2 }\n", SeedKind::WrittenFn),
        ("type Bad = Bad(() -> Int)\nfn low() -> Int ! {Throw[Bad]} { throw(Bad(fn() { while false {}; 1 })) }\nfn f() -> Int { match attempt(low) { Ok(n) => n, Err(Bad(g)) => { assert g() == 1; 2 } } }\n", SeedKind::WrittenFn),
    ];
    for &(src, seed) in cases {
        assert_objection(src, &["<assert>"], Some(seed));
    }
}

#[test]
fn assert_check_calls_open_public_library_and_recursive_functions() {
    for src in [
        "fn run(k) { k() }\nfn f() -> Int { let v = run(fn() { while false {}; 1 }); assert run(fn() { true }); v }\n",
        "pub total fn ok(n: Int) -> Bool { n > 0 }\nfn f(n: Int) -> Int { assert ok(n); 1 }\n",
        "effect Ask { ask() -> Int }\nfn f() -> Int { assert (handle ask() { ask() => resume(1) }) == 1; 2 }\n",
        "total fn run(k) { k() }\nfn f() -> Int { let v = run(fn() { while false {}; 1 }); assert v == 1; 2 }\n",
        "fn f(xs: Array[Int]) -> Int { assert len(tabulate(3, fn(i) { i })) == 3; 1 }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }

    let cases: &[(&str, SeedKind)] = &[
        ("fn down(n: Int) -> Bool { if n == 0 { true } else { down(n - 1) } }\nfn f(n: Int) -> Int { assert down(n); 1 }\n", SeedKind::Recursion),
        ("fn down(n: Int) -> Bool { if n <= 0 { true } else { assert down(n - 1); n > 0 } }\n", SeedKind::Recursion),
        ("fn run(k) { k() }\nfn f() -> Int { assert run(fn() { while false {}; true }); 1 }\n", SeedKind::While),
        ("pub fn ok(n: Int) -> Bool { n > 0 }\nfn f(n: Int) -> Int { assert ok(n); 1 }\n", SeedKind::PubFn),
        ("total fn run(k) { k() }\nfn f() -> Int { assert run(fn() { while false {}; 1 }) == 1; 2 }\n", SeedKind::While),
        ("fn f(xs: Array[Int]) -> Int { assert len(tabulate(3, fn(i) { while false {}; i })) == 3; 1 }\n", SeedKind::While),
    ];
    for &(src, seed) in cases {
        assert_objection(src, &["<assert>"], Some(seed));
    }
}

#[test]
fn effect_recorder_and_replay_propagate_loops_and_accept_finishing() {
    let (_, s) = check_labels_off(
        "effect Asc { ctl asc() -> Int }\nfn go() -> Int { handle { let (n, t) = Asc::record(fn() { asc() }); n } { asc() => resume(1) } }\n",
    );
    assert!(s.is_accepted(), "expected accepted, got {s:?}");

    for src in [
        "effect Asc { ctl asc() -> Int }\ntotal fn go() -> Int { handle { let (n, t) = Asc::record(fn() { while false {}; asc() }); n } { asc() => resume(1) } }\n",
        "effect Bin[a] { put(x: a) -> Int }\ntotal fn go() -> Int { let t = handle { let (_, t) = Bin::record(fn() { put(fn() { while false {}; 1 }) }); t } { put(x) => resume(1) }; var n = 0; for (c, _) in t { match c { Bin::Call::Put(f) => { n = f() } } }; n }\n",
    ] {
        assert_objection(src, &["go"], Some(SeedKind::While));
    }
}

#[test]
fn expressions_that_never_arrive_keep_recorded_type_without_incoming_flow() {
    for src in [
        "total fn f() -> Int { ?n }\n",
        "total fn f() -> Int { let g = ?g; g() }\n",
        "total fn f() -> Int { let g: total () -> Int = ?g; g() }\n",
        "total fn run(k) -> Int { k() }\nfn f() -> Int { run(?k) }\n",
        "fn mk() { ?later }\ntotal fn f() -> Int { let g = mk(); g() }\n",
        "test \"t\" { let n: Int = ?n; assert n == 1 }\n",
        "fn f() -> Int { assert ?ok; 1 }\n",
        "fn hold(k: total () -> Int) -> Int { 1 }\nfn f() -> Int { hold(?k) }\n",
        "total fn go() -> Int { let run = ?run; run(fn() { while false {}; 1 }) }\n",
        "fn go() -> Int { let f = { return 2 }; f() }\n",
        "total fn go() -> Int { let f = { return 2 }; f() }\n",
        "fn go() -> Int { while false { let f = { break }; f() }; 1 }\n",
        "fn go() -> Int { while false { let f = { continue }; f() }; 1 }\n",
        "total fn go(b: Option[Int]) -> Int { let f = match b { Some(n) => return n, None => return 1 }; f() }\n",
        "fn need(k: total () -> Int) -> Int { k() }\nfn go() -> Int { need({ return 2 }) }\n",
        "total fn go() -> Int ! Throw[String] { let k = throw(\"x\"); k() }\n",
        "total fn go() -> Int ! Throw[String] { let k = \"x\" |> throw; k() }\n",
        "effect Bin[a] { put(x: a) -> Int }\nfn go() -> Int { handle { let f = fn() { let k = { return 2 }; let both = [h, k]; k.put(fn() { 1 }) }; f() } as h { put(x) => resume(x()) } }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }

    let cases: &[(&str, &[&str], SeedKind)] = &[
        ("total fn f(b: Bool) -> Int { let g = if b { ?g } else { fn() { while false {}; 1 } }; g() }\n", &["f"], SeedKind::While),
        ("total fn f() -> Int { let g: () -> Int = ?g; g() }\n", &["f"], SeedKind::WrittenFn),
        ("total fn f() -> Int { while false {}; ?n }\n", &["f"], SeedKind::While),
        ("total fn f() -> Int { let xs = [?a, fn() { while false {}; 1 }]; xs[0]() }\n", &["f"], SeedKind::While),
        ("total fn go() -> Int { var g = ?g; g = fn() { while false {}; 1 }; g() }\n", &["go"], SeedKind::While),
        ("total fn go(b: Bool) -> Int { let f = if b { return 2 } else { fn() { while false {}; 1 } }; f() }\n", &["go"], SeedKind::While),
        ("total fn go() -> Int { let f = { while false {}; return 2 }; f() }\n", &["go"], SeedKind::While),
        ("fn mk() { let f = { return fn() { while false {}; 1 } }; f }\ntotal fn go() -> Int { let k = mk(); k() }\n", &["go"], SeedKind::While),
        ("total fn go(b: Bool) -> Int ! Throw[String] { let k = if b { throw(\"x\") } else { fn() { while false {}; 1 } }; k() }\n", &["go"], SeedKind::While),
        ("effect Bin[a] { put(x: a) -> Int }\ntotal fn go() -> Int { handle { let f = fn() { let k = { return 2 }; let both = [h, k]; h.put(fn() { while false {}; 1 }) }; f() } as h { put(x) => resume(x()) } }\n", &["go"], SeedKind::While),
        ("effect Bin[a] { put(x: a) -> Int }\ntotal fn go() -> Int { handle { let f = fn() { let k = { return 2 }; let both = [h, k]; both[0].put(fn() { while false {}; 1 }) }; f() } as h { put(x) => resume(x()) } }\n", &["go"], SeedKind::While),
    ];
    for &(src, owners, seed) in cases {
        assert_objection(src, owners, Some(seed));
    }
}

#[test]
fn operations_with_own_record_row_track_fields_per_use_and_hide_tail_in_clause() {
    for src in [
        "effect Look { look(x: {n: Int | r}) -> Int }\ntotal fn go() -> Int { handle look({n: 1, m: 2}) { look(x) => resume(x.n) } }\n",
        "effect Look { look(x: {n: Int | r}) -> {n: Int | r} }\ntotal fn go() -> Int { let y = handle look({n: 1, f: fn() { while false {}; 1 }}) { look(x) => resume(x) }; y.n }\n",
        "effect Look { look(x: {n: Int | r}) -> Int }\ntotal fn go() -> Int { handle 1 { look(x) => resume(x.n) } }\n",
        "effect Look { look(x: {n: Int | r}) -> {n: Int | r} }\ntotal fn go() -> Int { let y = handle { let z = look({n: 1, f: fn() { while false {}; 1 }}); look({n: z.n, f: fn() { 2 }}) } { look(x) => resume(x) }; let f = y.f; f() }\n",
        "effect Look { look(x: {n: Int | r}) -> {n: Int | r} }\ntotal fn go() -> Int { let y = handle look({n: 1, g: fn() { 1 }}) { look(x) => { let picked = if x.n > 0 { x } else { x }; resume(picked) } }; y.n }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }

    let cases: &[(&str, &[&str], SeedKind)] = &[
        ("effect Look { look(x: {n: Int | r}) -> Int }\ntotal fn go() -> Int { handle look({n: 1, m: 2}) { look(x) => { while false {}; resume(x.n) } } }\n", &["go"], SeedKind::While),
        ("effect Look { look(x: {k: total () -> Int | r}) -> Int }\ntotal fn go() -> Int { handle look({k: fn() { while false {}; 1 }, m: 2}) { look(x) => { let k = x.k; resume(k()) } } }\n", &["go"], SeedKind::While),
        ("effect Look { look(x: {n: Int | r}) -> {n: Int | r} }\ntotal fn go() -> Int { let y = handle look({n: 1, f: fn() { while false {}; 1 }}) { look(x) => resume(x) }; let f = y.f; f() }\n", &["go"], SeedKind::While),
        ("effect Look { look(x: {n: Int | r}) -> {n: Int | r} }\ntotal fn ask1() -> Int ! {Look} { let y = look({n: 1, f: fn() { while false {}; 1 }}); let f = y.f; f() }\nfn go() -> Int { handle ask1() { look(x) => resume(x) } }\n", &["ask1"], SeedKind::While),
        ("effect Look { look(x: {k: () -> Int | r}) -> Int }\ntotal fn go() -> Int { handle look({k: fn() { 1 }, m: 2}) { look(x) => { let k = x.k; resume(k()) } } }\n", &["go"], SeedKind::WrittenFn),
        ("effect Look { look(x: {n: Int | r}) -> {n: Int | r} }\neffect Pass { pass(x: {n: Int | r}) -> {n: Int | r} }\nfn keep(x: {n: Int | r}) -> {n: Int | r} { x }\ntotal fn go() -> Int { let y = handle handle look({n: 1, g: fn() { while false {}; 1 }}) { look(x) => resume(pass(keep(x))) } { pass(x) => resume(keep(x)) }; let g = y.g; g() }\n", &["go"], SeedKind::While),
    ];
    for &(src, owners, seed) in cases {
        assert_objection(src, owners, Some(seed));
    }
}

#[test]
fn unvisited_check_loop_site_is_reported() {
    use ker::ast::NodeId;
    use ker::infer::LoopOwner;

    let (mut checked, s) = check_labels_off("fn f() -> Int { assert { while false {}; true }; 1 }\n");
    assert_eq!(owner_names(&s), vec!["<assert>"]);
    let site = checked
        .typed
        .loop_sites
        .iter_mut()
        .find(|site| matches!(site.owner, Some(LoopOwner::Check(_))))
        .expect("recorded check loop site");
    site.owner = Some(LoopOwner::Check(NodeId(999_999)));
    let s = termination::check(&checked.resolved, &checked.typed, &checked.sources, true);
    let kinds: Vec<_> = s.unsupported.iter().map(|u| u.kind).collect();
    assert_eq!(kinds, ["loop_site_unvisited_owner"]);
}

#[test]
fn disallowed_forms_standing_directly_in_a_check_report_disagreement() {
    // Inference refuses these forms in checks; if the pass meets them on
    // unchecked tables it reports `disallowed_in_check` rather than guessing.
    let disallowed = [
        "fn f() -> Int { assert { return 1; true }; 2 }\n",
        "fn f() -> Int { while false { assert { break; true } }; 1 }\n",
        "fn f() -> Int { while false { assert { continue; true } }; 1 }\n",
        "fn f() -> Int { var x = 0; assert { x = 1; true }; x }\n",
        "effect Ask { ask() -> Int }\nfn f() -> Int ! {Ask} { assert ask() == 1; 1 }\n",
        "fn f(k: () -> Int ! e) -> Int ! e { assert k() == 1; 2 }\n",
        "fn skip(body: () -> Bool ! e) -> Bool { true }\nfn f(k: () -> Int ! e) -> Int ! e { assert { let x = { with skip(); k() == 1 }; k() == 1 }; 1 }\n",
        "fn f() -> Int ! {Throw[Int]} { assert Err(1)? == 1; 1 }\n",
        "effect Ask { ask() -> Int }\nfn with_ask(body: () -> a ! {Ask | e}) -> a ! e { handle body() { ask() => resume(1) } }\nfn f() -> Int ! {Ask} { assert { let r = { with with_ask(); ask() }; r == ask() }; 1 }\n",
        "effect Ask { ask() -> Int }\nfn f() -> Int { handle { assert h.ask() == 1; 1 } as h { ask() => resume(1) } }\n",
        "effect Ask { ask() -> Int }\nfn f() -> Int { handle { assert (handle h1.ask() as h2 { ask() => resume(2) }) == 1; 1 } as h1 { ask() => resume(1) } }\n",
        "effect Ask { ask() -> Int }\nfn with_ask(body: () -> Bool) -> Bool ! {Ask} { let _ = ask(); body() }\nfn f() -> Int ! {Ask} { assert { with with_ask(); true }; 1 }\n",
        "effect Ask { ask() -> Int }\nfn f() -> Int { assert { for x in [1, 2] { let _ = handle { break; ask() } { ask() => resume(1) } }; true }; 1 }\n",
        "effect Log { log(x: Int) -> Unit }\nfn with_log(body: () -> Bool ! {Log | e}) -> Bool ! e { handle body() { log(x) => resume(()) } }\nfn f() -> Int { assert { with with_log(); return 1 }; 2 }\n",
        "effect Log { log(x: Int) -> Unit }\nfn with_log(body: () -> Bool ! {Log | e}) -> Bool ! e { handle body() { log(x) => resume(()) } }\nfn f() -> Int { while false { assert { with with_log(); break } }; 1 }\n",
        "effect Log { log(x: Int) -> Unit }\nfn with_log(body: () -> Bool ! {Log | e}) -> Bool ! e { handle body() { log(x) => resume(()) } }\nfn f() -> Int { var x = 0; assert { with with_log(); x = 1; true }; x }\n",
    ];
    for src in disallowed {
        let front = driver::load("test.ker", src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(!checked.ok(), "expected inference to refuse:\n{src}");
        let s = termination::check(&checked.resolved, &checked.typed, &checked.sources, true);
        assert!(
            s.unsupported.iter().any(|u| u.kind == "disallowed_in_check"),
            "expected `disallowed_in_check` for:\n{src}\ngot {s:?}"
        );
    }

    // Local control flow, local vars, handler state, `with` rows, and locally
    // handled effects inside a check are allowed.
    let allowed = [
        "fn f() -> Int { assert { let g = fn() { return 1 }; g() == 1 }; 1 }\n",
        "fn f() -> Int { assert { for x in [1, 2] { if x == 1 { break } else { continue } }; true }; 1 }\n",
        "fn f() -> Int { assert { var x = 0; x = 1; x == 1 }; 1 }\n",
        "fn skip(body: () -> Bool ! e) -> Bool { true }\nfn f(k: () -> Int ! e) -> Int { assert { with skip(); k() == 1 }; 1 }\n",
        "effect Ask { ask() -> Int }\nfn f() -> Int { assert (handle h.ask() as h { ask() => resume(1) }) == 1; 1 }\n",
        "effect Log { log(x: Int) -> Unit }\nfn f() -> Int { assert (handle { log(1); true } state count = 0 { log(x) => { count = count + x; resume(()) } }); 1 }\n",
        "fn check_pos(n: Int) -> Int ! {Throw[String]} { if n > 0 { n } else { throw(\"no\") } }\nfn f() -> Int { assert { let r = { with attempt(); check_pos(1) }; match r { Ok(n) => n == 1, Err(_) => false } }; 1 }\n",
        "effect Log { log(x: Int) -> Unit }\nfn with_log(body: () -> Bool ! {Log | e}) -> Bool ! e { handle body() { log(x) => resume(()) } }\nfn f() -> Int { assert { with with_log(); log(1); true }; 1 }\n",
    ];
    for src in allowed {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }
}

#[test]
fn law_and_default_contract_forms_are_analyzed_and_open_total_row_is_unsupported() {
    let (_, law_s) = check_labels_off(
        "effect Ask { ask() -> Int  law same() { ask() } == { ask() } }\nfn run(body: () -> a ! {Ask | e}) -> a ! e { handle body() { ask() => resume(1) } }\ntest laws Ask for run\n",
    );
    assert!(law_s.is_accepted(), "expected law test accepted, got {law_s:?}");

    assert_objection(
        "fn low(n: Int) -> Bool { while false {}; n > 0 }\nfn f(a: Int = 1) -> Int spec requires low(a) { a }\nfn g() -> Int { f() }\n",
        &["<requires>"],
        Some(SeedKind::While),
    );

    // A value that never arrives bound to an unsupported annotation reports
    // only the annotation's unsupported kind, with no follow-on shape error.
    let (_, s) = check_labels_off(
        "fn f(k: () -> Int ! e) -> Int ! e { let g: total () -> Int ! e = ?todo; g() }\n",
    );
    let kinds: Vec<_> = s.unsupported.iter().map(|u| u.kind).collect();
    assert_eq!(kinds, ["total_fn_type_open_row"]);
}

#[test]
fn contracts_not_walked_reports_omitted_clauses_on_walked_functions() {
    use std::collections::HashSet;
    use ker::infer::LoopOwner;
    use ker::termination::Unsupported;

    let src = "\
fn top(x: Int) -> Int
    requires x > 0
{
    fn inner(y: Int) -> Int
        ensures result == y
    { y }
    inner(x)
}
fn bottom(z: Int) -> Int
    requires z > 0
{ z }
";
    let front = driver::load("test.ker", src, &driver::no_loader);
    let checked = driver::check_labels_off(front);
    assert!(checked.ok(), "{}", checked.render());
    let r = &checked.resolved;

    let top_def = r.defs.iter().find(|d| d.name == "top").expect("top def").id;
    let top_clause = r.fn_decl(top_def).expect("top decl").contracts[0].expr.id;
    let bottom_def = r.defs.iter().find(|d| d.name == "bottom").expect("bottom def").id;
    let bottom_clause = r.fn_decl(bottom_def).expect("bottom decl").contracts[0].expr.id;
    let (&local_binder, _) = r
        .local_fns
        .iter()
        .find(|(&b, _)| r.local_fn(b).is_some_and(|f| f.name == "inner"))
        .expect("local fn");
    let local_clause = r.local_fn(local_binder).expect("local decl").contracts[0].expr.id;

    let full: HashSet<LoopOwner> = [
        LoopOwner::Def(top_def),
        LoopOwner::Check(top_clause),
        LoopOwner::LocalFn(local_binder),
        LoopOwner::Check(local_clause),
        LoopOwner::Def(bottom_def),
        LoopOwner::Check(bottom_clause),
    ]
    .into_iter()
    .collect();
    assert!(termination::contracts_not_walked(r, &checked.sources, &full).is_empty());

    let mut no_top_clause = full.clone();
    no_top_clause.remove(&LoopOwner::Check(top_clause));
    assert_eq!(
        termination::contracts_not_walked(r, &checked.sources, &no_top_clause),
        vec![Unsupported::new("contract_not_walked", 2)]
    );

    let mut no_local_clause = full.clone();
    no_local_clause.remove(&LoopOwner::Check(local_clause));
    assert_eq!(
        termination::contracts_not_walked(r, &checked.sources, &no_local_clause),
        vec![Unsupported::new("contract_not_walked", 5)]
    );

    // The local function's clause stands between the two top-level ones.
    let mut no_clause = full.clone();
    no_clause.remove(&LoopOwner::Check(top_clause));
    no_clause.remove(&LoopOwner::Check(local_clause));
    no_clause.remove(&LoopOwner::Check(bottom_clause));
    assert_eq!(
        termination::contracts_not_walked(r, &checked.sources, &no_clause),
        vec![
            Unsupported::new("contract_not_walked", 2),
            Unsupported::new("contract_not_walked", 5),
            Unsupported::new("contract_not_walked", 10),
        ]
    );

    let mut no_top_owner = no_top_clause;
    no_top_owner.remove(&LoopOwner::Def(top_def));
    assert!(termination::contracts_not_walked(r, &checked.sources, &no_top_owner).is_empty());

    let mut no_local_owner = no_local_clause;
    no_local_owner.remove(&LoopOwner::LocalFn(local_binder));
    assert!(termination::contracts_not_walked(r, &checked.sources, &no_local_owner).is_empty());
}

#[test]
fn contract_clauses_are_independent_checks() {
    use ker::ast::ContractKind;
    use ker::termination::judge::{CheckKind, OwnerKind};

    for src in [
        "fn f(n: Int) -> Int requires n > 0 { n }\n",
        "fn f(n: Int) -> Int requires n > 0 { while false {}; n }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }

    let cases: &[(&str, &[&str], SeedKind)] = &[
        ("fn f(n: Int) -> Int spec requires { while false {}; n > 0 } { n }\n", &["<requires>"], SeedKind::While),
        ("fn low(n: Int) -> Bool { while false {}; n > 0 }\nfn mid(n: Int) -> Bool { low(n) }\nfn f(n: Int) -> Int spec requires mid(n) { n }\n", &["<requires>"], SeedKind::While),
        ("fn low(n: Int) -> Bool { while false {}; n > 0 }\nfn f(n: Int) -> Int spec ensures low(result) { n }\n", &["<ensures>"], SeedKind::While),
        ("fn low(n: Int) -> Bool { while false {}; n > 0 }\nfn f(n: Int) -> Int spec requires low(n) spec ensures low(result) { n }\n", &["<requires>", "<ensures>"], SeedKind::While),
        ("fn low(n: Int) -> Bool { while false {}; n > 0 }\ntotal fn f(n: Int) -> Int spec requires low(n) { n }\n", &["<requires>"], SeedKind::While),
        ("total fn f(n: Int) -> Int requires n > 0 { while false {}; n }\n", &["f"], SeedKind::While),
        ("fn low(n: Int) -> Bool { while false {}; n > 0 }\nfn f(n: Int) -> Int spec requires low(n) { n }\ntotal fn go() -> Int { f(1) }\n", &["<requires>"], SeedKind::While),
        ("fn low() -> Bool { while false {}; true }\nfn f() -> Int spec requires low() { 1 }\n", &["<requires>"], SeedKind::While),
    ];
    for &(src, owners, seed) in cases {
        assert_objection(src, owners, Some(seed));
    }

    let (_, s) = check_labels_off(cases[0].0);
    assert_eq!(
        s.objections[0].owner,
        OwnerKind::Check {
            kind: CheckKind::Contract(ContractKind::SpecRequires),
            enclosing: Some(Box::new(OwnerKind::Fn("f".to_string()))),
        }
    );
}

#[test]
fn contract_clauses_of_a_recursive_group_are_each_named_at_their_expression() {
    let src = "\
fn low(n: Int) -> Bool { while false {}; n > 0 }
fn a(n: Int) -> Int
    spec requires
        low(n)
{ if n <= 0 { 0 } else { b(n - 1) } }
fn b(n: Int) -> Int
    spec requires
        low(n)
{ if n <= 0 { 0 } else { a(n - 1) } }
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "{s:?}");
    assert_eq!(owner_names(&s), vec!["<requires>", "<requires>"]);
    let lines: Vec<_> = s.objections.iter().map(|o| o.owner_line).collect();
    assert_eq!(lines, [4, 8]);
}

#[test]
fn contracts_not_walked_reports_an_impl_methods_omitted_clause() {
    use std::collections::HashSet;
    use ker::infer::LoopOwner;
    use ker::termination::Unsupported;

    let src = "\
trait R[a] { fn p(x: a) -> Int }
impl R[Int] {
  fn p(x)
    ensures result == x
  { x }
}
";
    let front = driver::load("test.ker", src, &driver::no_loader);
    let checked = driver::check_labels_off(front);
    assert!(checked.ok(), "{}", checked.render());
    let r = &checked.resolved;
    let p_def = r
        .defs
        .iter()
        .find(|d| r.fn_decl(d.id).is_some_and(|f| f.name == "p"))
        .expect("method p")
        .id;
    let clause = r.fn_decl(p_def).expect("method decl").contracts[0].expr.id;

    let walked: HashSet<LoopOwner> = [LoopOwner::Def(p_def)].into_iter().collect();
    assert_eq!(
        termination::contracts_not_walked(r, &checked.sources, &walked),
        vec![Unsupported::new("contract_not_walked", 4)]
    );
    let mut with_clause = walked.clone();
    with_clause.insert(LoopOwner::Check(clause));
    assert!(termination::contracts_not_walked(r, &checked.sources, &with_clause).is_empty());
    assert!(termination::contracts_not_walked(r, &checked.sources, &HashSet::new()).is_empty());
}

#[test]
fn contract_clauses_of_an_impl_method_are_checks_enclosed_in_the_method() {
    use ker::ast::ContractKind;
    use ker::termination::judge::{CheckKind, OwnerKind};

    // A clause that runs a loop objects by its own name, at its expression,
    // enclosed in its method.
    let two = "\
fn spin() -> Int { while false {}; 1 }
trait R[a] {
  fn p(x: a) -> Int
  fn q(x: a) -> Int
}
impl R[Int] {
  fn p(x)
    spec requires
      spin() == 1
  { x }
  fn q(x)
    spec ensures
      spin() == result
  { x }
}
";
    let (_, s) = check_labels_off(two);
    assert!(s.unsupported.is_empty(), "{s:?}");
    assert_eq!(owner_names(&s), vec!["<requires>", "<ensures>"]);
    let lines: Vec<_> = s.objections.iter().map(|o| o.owner_line).collect();
    assert_eq!(lines, [9, 13]);
    assert_eq!(
        s.objections[0].owner,
        OwnerKind::Check {
            kind: CheckKind::Contract(ContractKind::SpecRequires),
            enclosing: Some(Box::new(OwnerKind::method("R", "p"))),
        }
    );

    // A clause that runs a parameter asks it to finish. The trait writes the
    // parameter plain, so the method asks more than its trait promises.
    assert_objection(
        "trait R[a] { fn r(x: a, k: () -> Int) -> Int }\nimpl R[Int] { fn r(x, k) spec requires k() == 1 { x } }\n",
        &["R.r"],
        Some(SeedKind::WrittenFn),
    );
    assert_accepted(
        "trait R[a] { fn r(x: a, k: total () -> Int) -> Int }\nimpl R[Int] { fn r(x, k) spec requires k() == 1 { x } }\n",
    );

    // `result` is the value the method gives back.
    assert_accepted(
        "trait R[a] { fn r(x: a) -> () -> Int }\nimpl R[Int] { fn r(x) spec ensures result() == 1 { fn() { 1 } } }\n",
    );
    assert_objection(
        "trait R[a] { fn r(x: a) -> () -> Int }\nimpl R[Int] { fn r(x) spec ensures result() == 1 { fn() { while false {}; 1 } } }\n",
        &["<ensures>"],
        Some(SeedKind::While),
    );
}

#[test]
fn contract_clauses_check_nested_closures_handlers_and_inner_checks() {
    for src in [
        "fn f(n: Int) -> Int spec requires { let g = fn() { while false {}; true }; n > 0 } { n }\n",
        "fn f(n: Int) -> Int requires n > 0 { n }\ntest \"t\" { let r = f(1); assert r == 1 }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }

    let cases: &[(&str, &[&str], SeedKind)] = &[
        ("fn f(n: Int) -> Int spec requires { let g = fn() { while false {}; true }; g() } { n }\n", &["<requires>"], SeedKind::While),
        ("fn f(n: Int) -> Int spec requires { fn down(m: Int) -> Bool { if m <= 0 { true } else { down(m - 1) } }; down(n) } { n }\n", &["<requires>"], SeedKind::LocalFn),
        ("pub fn ok(n: Int) -> Bool { n > 0 }\nfn f(n: Int) -> Int spec requires ok(n) { n }\n", &["<requires>"], SeedKind::PubFn),
        ("effect Ask { ask() -> Int }\nfn f(n: Int) -> Int spec requires (handle ask() { ask() => { while false {}; resume(1) } }) == 1 { n }\n", &["<requires>"], SeedKind::While),
        ("fn f(n: Int) -> Int spec requires { assert { while false {}; true }; n > 0 } { n }\n", &["<assert>"], SeedKind::While),
        ("total fn low(n: Int) -> Bool { while false {}; n > 0 }\nfn f(n: Int) -> Int spec requires low(n) { n }\n", &["low"], SeedKind::While),
    ];
    for &(src, owners, seed) in cases {
        assert_objection(src, owners, Some(seed));
    }
}

#[test]
fn contract_clause_running_parameter_propagates_demand_to_caller() {
    for src in [
        "fn f(k) -> Int spec requires k() == 1 { 2 }\nfn h() -> Int { f(fn() { 1 }) }\n",
        "fn f(k, n: Int) -> Int requires n > 0 { k() }\nfn h() -> Int { f(fn() { while false {}; 1 }, 1) }\n",
        "fn f(k) -> Int spec requires k() == 1 { 2 }\nfn h() -> Int { let g = f; let l = fn() { while false {}; 1 }; 1 }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }

    let cases: &[(&str, &[&str], SeedKind)] = &[
        ("fn f(k) -> Int spec requires k() == 1 { 2 }\nfn h() -> Int { f(fn() { while false {}; 1 }) }\n", &["h"], SeedKind::While),
        ("fn f(k) -> Int spec requires k() == 1 { 2 }\nfn mid(k) -> Int { f(k) }\nfn h() -> Int { mid(fn() { while false {}; 1 }) }\n", &["h"], SeedKind::While),
        ("fn f(k, x) spec requires k(x) { x }\nfn h() -> Int { f(fn(n: Int) { while false {}; n > 0 }, 1) }\nfn ok() -> Int { f(fn(n: Int) { n > 0 }, 1) }\n", &["h"], SeedKind::While),
        ("fn a(n: Int, k) -> Int spec requires k() == 1 { if n <= 0 { 0 } else { b(n - 1, k) } }\nfn b(n: Int, k) -> Int { if n <= 0 { 0 } else { a(n - 1, k) } }\nfn h() -> Int { b(2, fn() { while false {}; 1 }) }\n", &["h"], SeedKind::While),
        ("total fn run(k) -> Int spec requires k() == 1 { k() }\nfn h() -> Int { run(fn() { while false {}; 1 }) }\n", &["h"], SeedKind::While),
        ("fn f(a, b, n: Int) -> Int spec requires a() == 1 { if n <= 0 { 1 } else { f(b, a, n - 1) } }\nfn h() -> Int { f(fn() { 1 }, fn() { while false {}; 1 }, 2) }\n", &["h"], SeedKind::While),
        ("fn f(k) -> Int spec requires k() == 1 { 2 }\nfn run(g, k) { g(k) }\nfn h() -> Int { run(f, fn() { while false {}; 1 }) }\n", &["h"], SeedKind::While),
        ("fn f(k) -> Int spec requires k() == 1 { 2 }\nfn h() -> Int { let g = f; g(fn() { while false {}; 1 }) }\n", &["h"], SeedKind::While),
        ("fn f(k) -> Int spec requires k() == 1 { 2 }\nfn h() -> Int { var n = 0; for g in [f] { n = n + g(fn() { while false {}; 1 }) }; n }\n", &["h"], SeedKind::While),
    ];
    for &(src, owners, seed) in cases {
        assert_objection(src, owners, Some(seed));
    }
}

#[test]
fn contract_clause_honors_written_parameter_and_result_marks() {
    for src in [
        "fn f(k: total () -> Int) -> Int spec requires k() == 1 { 2 }\n",
        "fn f() -> total () -> Int spec ensures result() == 1 { fn() { 1 } }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }

    let cases: &[(&str, &[&str], SeedKind)] = &[
        ("fn f(k: () -> Int) -> Int spec requires k() == 1 { 2 }\n", &["<requires>"], SeedKind::WrittenFn),
        ("fn f(k: total () -> Int) -> Int spec requires k() == 1 { 2 }\nfn h() -> Int { f(fn() { while false {}; 1 }) }\n", &["h"], SeedKind::While),
        ("fn f() -> () -> Int spec ensures result() == 1 { fn() { 1 } }\n", &["<ensures>"], SeedKind::WrittenFn),
    ];
    for &(src, owners, seed) in cases {
        assert_objection(src, owners, Some(seed));
    }

    // Plain parameter mark names the clause, and a looping argument also names the caller.
    let (_, s) = check_labels_off(
        "fn f(k: () -> Int) -> Int spec requires k() == 1 { 2 }\nfn h() -> Int { f(fn() { while false {}; 1 }) }\n",
    );
    assert!(s.unsupported.is_empty(), "{s:?}");
    assert_eq!(owner_names(&s), vec!["<requires>", "h"]);
    assert_eq!(s.objections[0].seed.kind, SeedKind::WrittenFn);
    assert_eq!(s.objections[1].seed.kind, SeedKind::While);
}

#[test]
fn ensures_binds_result_to_return_target() {
    for src in [
        "fn f(n: Int) -> Int ensures result == n { while false {}; n }\n",
        "fn f() spec ensures result() == 1 { fn() { 1 } }\n",
        "fn f(n: Int) -> Int ensures result == n { if n > 3 { return n }; n }\n",
        "fn later() spec ensures result() == 1 { let f: total () -> Int = ?later; f }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }

    let cases: &[(&str, &[&str], SeedKind)] = &[
        ("fn f() spec ensures result() == 1 { fn() { while false {}; 1 } }\n", &["<ensures>"], SeedKind::While),
        ("fn f(k) spec ensures result() == 1 { k }\nfn h() -> Int { let g = f(fn() { while false {}; 1 }); 1 }\n", &["h"], SeedKind::While),
        ("fn f(b: Bool) spec ensures result() == 1 { if b { return fn() { while false {}; 1 } }; fn() { 1 } }\n", &["<ensures>"], SeedKind::While),
        ("fn f(k) spec ensures result() == 1 { k() }\nfn h() -> Int { let g = f(fn() { fn() { while false {}; 1 } }); 1 }\n", &["h"], SeedKind::While),
        ("fn once(k) { k(2) }\nfn pick(b: Bool) spec ensures result() == 2 { with n <- once(); if b { return fn() { while false {}; n } }; fn() { n } }\n", &["<ensures>"], SeedKind::While),
        ("fn f() -> total () -> Int spec ensures result() == 1 { fn() { while false {}; 1 } }\n", &["f", "<ensures>"], SeedKind::While),
    ];
    for &(src, owners, seed) in cases {
        assert_objection(src, owners, Some(seed));
    }
}

#[test]
fn decreases_checks_measure_termination_separately_from_recursion() {
    for src in [
        "total fn down(n: Int) -> Int decreases n { if n <= 0 { 0 } else { down(n - 1) } }\n",
        "fn f(n: Int) -> Int decreases n { n }\n",
        "fn count(n: Int) -> Int spec requires n >= 0 { if n <= 0 { 0 } else { count(n - 1) } }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }

    let cases: &[(&str, &[&str], SeedKind)] = &[
        ("fn size(n: Int) -> Int { while false {}; n }\nfn down(n: Int) -> Int decreases size(n) { if n <= 0 { 0 } else { down(n - 1) } }\n", &["<decreases>"], SeedKind::While),
        ("fn down(n: Int, m) -> Int decreases m(n) { if n <= 0 { 0 } else { 1 } }\nfn h() -> Int { down(3, fn(n) { while false {}; n }) }\n", &["h"], SeedKind::While),
        ("total fn down(n: Int) -> Int decreases n { while false {}; if n <= 0 { 0 } else { down(n - 1) } }\n", &["down"], SeedKind::While),
        ("fn f(k) -> Int { fn down(n: Int) -> Int decreases k(n) { if n <= 0 { 0 } else { 1 } }; down(2) }\nfn h() -> Int { f(fn(n) { while false {}; n }) }\n", &["h"], SeedKind::While),
        ("fn count(n: Int) -> Bool { if n <= 0 { true } else { count(n - 1) } }\nfn f(n: Int) -> Int spec requires count(n) { n }\n", &["<requires>"], SeedKind::Recursion),
    ];
    for &(src, owners, seed) in cases {
        assert_objection(src, owners, Some(seed));
    }
}

#[test]
fn local_fn_contracts_are_checked_and_propagate_captured_demand() {
    let cases: &[(&str, &[&str], SeedKind)] = &[
        ("fn f(n: Int) -> Int { fn low(m: Int) -> Bool { while false {}; m > 0 }; fn g(m: Int) -> Int spec requires low(m) { m }; g(n) }\n", &["<requires>"], SeedKind::LocalFn),
        ("fn f(k) -> Int { fn g(m: Int) -> Int spec requires k() == m { m }; g(1) }\nfn h() -> Int { f(fn() { while false {}; 1 }) }\n", &["h"], SeedKind::While),
        ("fn f() -> Int { fn g(k) -> Int spec requires k() == 1 { 2 }; g(fn() { while false {}; 1 }) }\n", &["f"], SeedKind::While),
        ("fn f(k) -> Int { let c = fn() { k() }; fn g(n: Int) -> Int spec requires c() == n { n }; g(1) }\nfn h() -> Int { f(fn() { while false {}; 1 }) }\n", &["h"], SeedKind::While),
        ("test \"t\" { fn g(n: Int) -> Int spec requires { while false {}; n > 0 } { n }; let _ = g(1); () }\n", &["<requires>"], SeedKind::While),
    ];
    for &(src, owners, seed) in cases {
        assert_objection(src, owners, Some(seed));
    }
}

#[test]
fn type_invariants_are_checked_as_closed_owners() {
    use ker::termination::judge::{CheckKind, OwnerKind};

    for src in [
        "struct P { n: Int } invariant n > 0\n",
        "total fn ok(n: Int) -> Bool { n > 0 }\nstruct P { n: Int } spec invariant ok(n)\n",
        "struct P { n: Int, m: Int } spec invariant ok(n)\nfn ok(n: Int) -> Bool { n > 0 }\nfn go(p: P) -> Bool { ok(p.n) }\n",
        "type P = Mk { n: Int } invariant n > 0\n",
        "total fn ok() -> Bool { true }\ntype W = Wrap(Int) invariant ok()\n",
        "total fn ok() -> Bool { true }\ntype S = A | B derive(Ix) invariant ok()\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }

    let cases: &[(&str, &[&str], SeedKind)] = &[
        ("fn low(n: Int) -> Bool { while false {}; n > 0 }\nstruct P { n: Int } spec invariant low(n)\n", &["<invariant>"], SeedKind::While),
        ("fn low(n: Int) -> Bool { while false {}; n > 0 }\nstruct P { n: Int } spec invariant low(n)\ntotal fn go() -> Int { let p = P { n: 1 }; 1 }\n", &["<invariant>"], SeedKind::While),
        ("fn low(n: Int) -> Bool { while false {}; n > 0 }\nstruct P { n: Int } invariant n > 0 spec invariant low(n)\n", &["<invariant>"], SeedKind::While),
        ("struct P { n: Int } spec invariant { let g = fn() { while false {}; true }; g() }\n", &["<invariant>"], SeedKind::While),
        ("trait T[a] { fn t(x: a) -> Bool }\nimpl T[Int] { fn t(x) { x > 0 } }\nstruct P { n: Int } spec invariant t(n)\n", &["<invariant>"], SeedKind::TraitMethod),
        ("type P = Mk { n: Int } spec invariant { while false {}; n > 0 }\n", &["<invariant>"], SeedKind::While),
        ("type S = A | B derive(Ix) spec invariant { while false {}; true }\n", &["<invariant>"], SeedKind::While),
        ("type W = Wrap(Int) spec invariant { while false {}; true }\n", &["<invariant>"], SeedKind::While),
    ];
    for &(src, owners, seed) in cases {
        assert_objection(src, owners, Some(seed));
    }

    let (_, inv) = check_labels_off("struct P { n: Int } spec invariant { while false {}; n > 0 }\n");
    assert!(inv.unsupported.is_empty(), "{inv:?}");
    assert_eq!(owner_names(&inv), vec!["<invariant>"]);
    assert_eq!(inv.objections[0].seed.kind, SeedKind::While);
    assert_eq!(
        inv.objections[0].owner,
        OwnerKind::Check {
            kind: CheckKind::Invariant,
            enclosing: Some(Box::new(OwnerKind::Type("P".to_string()))),
        }
    );

    let (_, inner) = check_labels_off(
        "struct P { n: Int } spec invariant { assert { while false {}; true }; n > 0 }\n",
    );
    assert!(inner.unsupported.is_empty(), "{inner:?}");
    assert_eq!(owner_names(&inner), vec!["<assert>"]);
    assert_eq!(
        inner.objections[0].owner,
        OwnerKind::Check {
            kind: CheckKind::Assert,
            enclosing: Some(Box::new(OwnerKind::Check {
                kind: CheckKind::Invariant,
                enclosing: Some(Box::new(OwnerKind::Type("P".to_string()))),
            })),
        }
    );
}

#[test]
fn type_invariant_fields_honor_written_marks_and_maker_blame() {
    for src in [
        "struct P { k: total () -> Bool } spec invariant k()\n",
        "struct P { k: () -> Int, n: Int } invariant n > 0\nfn go() -> Int { let p = P { k: fn() { while false {}; 1 }, n: 1 }; 1 }\n",
        "type P = Mk { k: total () -> Bool } spec invariant k()\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }

    let cases: &[(&str, &[&str], SeedKind)] = &[
        ("struct P { k: () -> Bool } spec invariant k()\n", &["<invariant>"], SeedKind::WrittenFn),
        ("type P = Mk { k: () -> Bool } spec invariant k()\n", &["<invariant>"], SeedKind::WrittenFn),
        ("struct P { k: total () -> Bool } spec invariant k()\nfn go() -> Int { let p = P { k: fn() { while false {}; true } }; 1 }\n", &["go"], SeedKind::While),
        ("struct P { k: total () -> Bool, n: Int } spec invariant k()\nfn go(p: P) -> Int { let q = P { ..p, k: fn() { while false {}; true } }; 1 }\n", &["go"], SeedKind::While),
        ("type P = Mk { k: total () -> Bool } spec invariant k()\nfn go() -> Int { let p = (fn() { while false {}; true }) |> Mk; 1 }\n", &["go"], SeedKind::While),
        ("type P = Mk { k: total () -> Bool } spec invariant k()\nfn go() -> Int { let xs = map([fn() { while false {}; true }], Mk); 1 }\n", &["go"], SeedKind::While),
        ("struct P { k: total () -> Bool } spec invariant k()\nfn go(p0: P) -> Int { var p = p0; p.k = fn() { while false {}; true }; 1 }\n", &["go"], SeedKind::While),
        ("struct P { k: total () -> Bool } spec invariant k()\nstruct Q { p: P }\nfn go(q0: Q) -> Int { var q = q0; q.p.k = fn() { while false {}; true }; 1 }\n", &["go"], SeedKind::While),
    ];
    for &(src, owners, seed) in cases {
        assert_objection(src, owners, Some(seed));
    }

    // Each invariant gets its own sink when opening declared field marks.
    let two = "\
struct P { k: total (total () -> Int) -> Bool }
  spec invariant k(fn() { 1 })
  spec invariant k(fn() { while false {}; 1 })
";
    let (_, s) = check_labels_off(two);
    assert!(s.unsupported.is_empty(), "{s:?}");
    assert_eq!(owner_names(&s), vec!["<invariant>"]);
    assert_eq!(s.objections[0].owner_line, 3);
    assert_eq!(s.objections[0].seed.kind, SeedKind::While);
}

#[test]
fn type_invariant_generic_and_row_parameters() {
    for src in [
        "fn look(k: () -> Int ! e) -> Bool { true }\nstruct P[e] { k: () -> Int ! e } spec invariant look(k)\n",
        "fn look(x: a) -> Bool { true }\nstruct P[a] { x: a } spec invariant look(x)\n",
        "struct P[r] { rec: { n: Int | r } } invariant rec.n > 0\n",
        "fn need(k: total () -> Bool) -> Bool { true }\nstruct P[r] { rec: { k: total () -> Bool | r } } spec invariant need(rec.k)\n",
        "effect St[a] { ctl get() -> a }\nstruct P[a] { x: a, k: () -> Int ! {St[a]} } spec invariant { let n = handle { k() } { get() => resume(x) }; n > 0 }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }

    let cases: &[(&str, &[&str], SeedKind)] = &[
        (
            "struct P[e] { k: () -> Int ! e }\n  spec invariant {\n    total fn g() -> Bool ! e { let _ = k(); true }\n    true\n  }\n",
            &["g"],
            SeedKind::WrittenFn,
        ),
        (
            "fn need(k: total () -> Bool) -> Bool { true }\nstruct P[r] { rec: { k: () -> Bool | r } } spec invariant need(rec.k)\n",
            &["<invariant>"],
            SeedKind::WrittenFn,
        ),
        (
            "struct P[a] { f: (a) -> Bool, x: a } spec invariant f(x)\n",
            &["<invariant>"],
            SeedKind::WrittenFn,
        ),
    ];
    for &(src, owners, seed) in cases {
        assert_objection(src, owners, Some(seed));
    }
}

#[test]
fn type_invariant_with_deferred_forms_reports_deferred_kind() {
    let open_total = "\
fn need(k: total () -> Int ! e) -> Bool { true }
struct P[e] { k: () -> Int ! e } spec invariant need(k)
";
    let (_, s1) = check_labels_off(open_total);
    let kinds1: Vec<&str> = s1.unsupported.iter().map(|u| u.kind).collect();
    assert_eq!(kinds1, vec!["total_fn_type_open_row"], "unexpected unsupported: {s1:?}");

    let top_let = "\
let k = fn(n: Int) { while false {}; n > 0 }
struct P { n: Int } spec invariant k(n)
";
    assert_objection(top_let, &["<invariant>"], Some(SeedKind::While));
}

#[test]
fn contracts_not_walked_reports_omitted_type_invariants() {
    use std::collections::HashSet;
    use ker::ast::ItemKind;
    use ker::infer::LoopOwner;
    use ker::termination::Unsupported;

    let src = "\
struct P { n: Int }
    invariant n > 0
    spec invariant n < 10
";
    let front = driver::load("test.ker", src, &driver::no_loader);
    let checked = driver::check_labels_off(front);
    assert!(checked.ok(), "{}", checked.render());
    let r = &checked.resolved;

    let p_def = r.defs.iter().find(|d| d.name == "P").expect("P def").id;
    let ItemKind::Struct(st) = &r.item(p_def).kind else {
        panic!("expected struct P");
    };
    let inv0 = st.invariants[0].expr.id;
    let inv1 = st.invariants[1].expr.id;

    let full: HashSet<LoopOwner> = [LoopOwner::Check(inv0), LoopOwner::Check(inv1)].into_iter().collect();
    assert!(termination::contracts_not_walked(r, &checked.sources, &full).is_empty());

    let mut only_first = full.clone();
    only_first.remove(&LoopOwner::Check(inv1));
    assert_eq!(
        termination::contracts_not_walked(r, &checked.sources, &only_first),
        vec![Unsupported::new("invariant_not_walked", 3)]
    );

    assert_eq!(
        termination::contracts_not_walked(r, &checked.sources, &HashSet::new()),
        vec![
            Unsupported::new("invariant_not_walked", 2),
            Unsupported::new("invariant_not_walked", 3),
        ]
    );
}

#[test]
fn top_level_const_initialiser_must_finish() {
    use ker::termination::judge::{CheckKind, OwnerKind};

    for src in [
        "let n = 3\ntotal fn go() -> Int { n }\n",
        "let k = fn() { while false {}; 1 }\n",
        "let n: Int = ?n\n",
        "let d: Dict[Int, Int] = dict::empty()\ntotal fn go() -> Int { dict::len(d) }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }

    let cases: &[(&str, &[&str], SeedKind)] = &[
        ("let n = { while false {}; 3 }\n", &["n"], SeedKind::While),
        ("fn slow(k: Int) -> Int { while false {}; k }\nlet n = slow(3)\n", &["n"], SeedKind::While),
        ("let a = fn() { while false {}; 1 }\nlet b = a()\n", &["b"], SeedKind::While),
        ("let n = { while false {}; 3 }\ntotal fn go() -> Int { n }\n", &["n"], SeedKind::While),
        ("fn hold(k: total () -> Int) -> Int { 1 }\nlet n = hold(fn() { while false {}; 1 })\n", &["n"], SeedKind::While),
        ("let n = { assert { while false {}; true }; 3 }\n", &["<assert>"], SeedKind::While),
        ("let n = { total fn low() -> Int { while false {}; 1 }; low() }\n", &["low"], SeedKind::While),
        ("fn slow() -> Int { while false {}; 1 }\nlet a = slow()\nfn go() -> Int { slow() }\n", &["a"], SeedKind::While),
        ("effect Get { get() -> Int }\nlet k = handle get() { get() => { while false {}; resume(1) } }\n", &["k"], SeedKind::While),
        ("trait T[a] { fn t(x: a) -> Int }\nimpl T[Int] { fn t(x) { x } }\nlet n = t(3)\n", &["n"], SeedKind::TraitMethod),
    ];
    for &(src, owners, seed) in cases {
        assert_objection(src, owners, Some(seed));
    }

    let (_, s) = check_labels_off(cases[0].0);
    assert_eq!(s.objections[0].owner, OwnerKind::Const("n".to_string()));
    let (_, s) = check_labels_off(cases[5].0);
    assert_eq!(
        s.objections[0].owner,
        OwnerKind::Check {
            kind: CheckKind::Assert,
            enclosing: Some(Box::new(OwnerKind::Const("n".to_string()))),
        }
    );
}

#[test]
fn top_level_const_use_propagates_loops_and_separates_uses() {
    for src in [
        "let k = fn() { while false {}; 1 }\nfn go() -> Int { k() }\n",
        "let k = fn() { while false {}; 1 }\ntotal fn go() -> Int { let g = k; 1 }\n",
        "fn slow() -> Int { while false {}; 1 }\nlet k = slow\n",
        "fn mk() { fn(k) { k() + 1 } }\nlet run = mk()\ntotal fn ok() -> Int { run(fn() { 1 }) }\nfn h() -> Int { run(fn() { while false {}; 1 }) }\n",
        "let ks = (fn() { 1 }, fn() { while false {}; 1 })\ntotal fn go() -> Int { let (a, _) = ks; a() }\n",
        "let run = fn(k) { k() + 1 }\nfn h() -> Int { let r = run; let a = r(fn() { while false {}; 1 }); assert r(fn() { 1 }) == 1; a }\n",
        "let k = fn() { while false {}; 1 }\ntest \"t\" { let r = k(); assert r == 1 }\n",
        "effect Ask { multi ask() -> Int }\nlet k = handle { let n = ask(); fn() { n } } { ask() => resume(1) }\ntotal fn go() -> Int { k() }\nfn other() -> Int { k() }\n",
        "let keep = fn(k: () -> Int) { 1 }\ntotal fn go() -> Int { keep(fn() { while false {}; 1 }) }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }

    let cases: &[(&str, &[&str], SeedKind)] = &[
        ("let k = fn() { while false {}; 1 }\ntotal fn go() -> Int { k() }\n", &["go"], SeedKind::While),
        ("fn slow() -> Int { while false {}; 1 }\nlet k = slow\ntotal fn go() -> Int { k() }\n", &["go"], SeedKind::While),
        ("let run = fn(k) { k() + 1 }\ntotal fn ok() -> Int { run(fn() { 1 }) }\ntotal fn h() -> Int { run(fn() { while false {}; 1 }) }\n", &["h"], SeedKind::While),
        ("fn run(k) { k() + 1 }\nlet r = run\ntotal fn ok() -> Int { r(fn() { 1 }) }\ntotal fn h() -> Int { r(fn() { while false {}; 1 }) }\n", &["h"], SeedKind::While),
        ("fn mk() { fn() { while false {}; 1 } }\nlet k = mk()\ntotal fn go() -> Int { k() }\n", &["go"], SeedKind::While),
        ("let ks = [fn() { 1 }, fn() { while false {}; 1 }]\ntotal fn go() -> Int { var n = 0; for k in ks { n = n + k() }; n }\n", &["go"], SeedKind::While),
        ("let ks = (fn() { 1 }, fn() { while false {}; 1 })\ntotal fn go() -> Int { let (_, b) = ks; b() }\n", &["go"], SeedKind::While),
        ("let r = { k: fn() { while false {}; 1 } }\ntotal fn go() -> Int { let k = r.k; k() }\n", &["go"], SeedKind::While),
        ("let a = fn() { while false {}; 1 }\nlet b = a\ntotal fn go() -> Int { b() }\n", &["go"], SeedKind::While),
        ("fn hold(k: total () -> Int) -> Int { 1 }\nlet k = fn() { while false {}; 1 }\nfn go() -> Int { hold(k) }\n", &["go"], SeedKind::While),
        ("let k = fn() { while false {}; true }\nfn f() -> Int { assert k(); 1 }\n", &["<assert>"], SeedKind::While),
        ("let k = fn(n: Int) { while false {}; n > 0 }\nfn f(n: Int) -> Int spec requires k(n) { n }\n", &["<requires>"], SeedKind::While),
        ("let run = fn(k) { k() + 1 }\ntotal fn h() -> Int { let r = run; let a = r(fn() { 1 }); r(fn() { while false {}; 1 }) }\n", &["h"], SeedKind::While),
        ("let k = fn() { while false {}; 1 }\ntotal fn go() -> Int { let g = fn() { k() }; g() }\n", &["go"], SeedKind::While),
        ("let k = fn() { while false {}; 1 }\ntotal fn go(b: Bool) -> Int { let g = if b { k } else { fn() { 1 } }; g() }\n", &["go"], SeedKind::While),
        ("let k = fn() { while false {}; 1 }\ntotal fn go() -> Int { var g = fn() { 1 }; g = k; g() }\n", &["go"], SeedKind::While),
        ("effect Get { get() -> (() -> Int) }\nlet k = fn() { while false {}; 1 }\ntotal fn go() -> Int { let g = handle get() { get() => resume(k) }; g() }\n", &["go"], SeedKind::WrittenFn),
        ("effect Get[a] { get() -> a }\nlet k = fn() { while false {}; 1 }\ntotal fn go() -> Int { let g = handle get() { get() => resume(k) }; g() }\n", &["go"], SeedKind::While),
        ("let run = fn(k) { k() + 1 }\nlet l = fn() { while false {}; 1 }\ntotal fn go() -> Int { run(l) }\n", &["go"], SeedKind::While),
        ("effect Get { get() -> (() -> Int) }\nlet k = handle get() { get() => resume(fn() { while false {}; 1 }) }\ntotal fn go() -> Int { k() }\n", &["go"], SeedKind::WrittenFn),
        ("effect Get[a] { get() -> a }\nlet k = handle get() { get() => resume(fn() { while false {}; 1 }) }\ntotal fn go() -> Int { k() }\n", &["go"], SeedKind::While),
    ];
    for &(src, owners, seed) in cases {
        assert_objection(src, owners, Some(seed));
    }
}

#[test]
fn top_level_const_written_marks_and_public_const() {
    for src in [
        "let k: () -> Int ! {} = fn() { 1 }\ntotal fn go() -> Int { k() }\n",
        "pub let k = fn() { 1 }\ntotal fn go() -> Int { k() }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }

    let cases: &[(&str, &[&str], SeedKind)] = &[
        ("let k: total () -> Int = fn() { while false {}; 1 }\n", &["k"], SeedKind::While),
        ("let k: () -> Int = fn() { 1 }\ntotal fn go() -> Int { k() }\n", &["go"], SeedKind::WrittenFn),
        ("struct Job { run: total () -> Int }\nlet j = Job { run: fn() { while false {}; 1 } }\n", &["j"], SeedKind::While),
        ("struct Job { run: () -> Int }\nlet j = Job { run: fn() { 1 } }\ntotal fn go() -> Int { let k = j.run; k() }\n", &["go"], SeedKind::WrittenFn),
        ("pub let k: () -> Int = fn() { 1 }\ntotal fn go() -> Int { k() }\n", &["go"], SeedKind::WrittenFn),
        ("let k = fn() { while false {}; 1 }\nfn go() -> Int { let g: total () -> Int = k; 1 }\n", &["go"], SeedKind::While),
    ];
    for &(src, owners, seed) in cases {
        assert_objection(src, owners, Some(seed));
    }

    // `any_diverge_label_in_typed` catches a leftover `Diverge` in `def_types`.
    use ker::ids::DefId;
    use ker::types::DIVERGE;
    let (mut checked, _) = check_labels_off("let k = fn() { 1 }\n");
    assert!(!termination::any_diverge_label_in_typed(&checked.typed));
    let div_ty = Ty::RowExt(DIVERGE.into(), vec![], Box::new(Ty::RowEmpty));
    let def_key = DefId(u32::MAX);
    checked.typed.def_types.insert(def_key, div_ty);
    assert!(termination::any_diverge_label_in_typed(&checked.typed));
    checked.typed.def_types.remove(&def_key);
    assert!(!termination::any_diverge_label_in_typed(&checked.typed));
}

#[test]
fn top_level_const_order_independence() {
    let pairs = [
        (
            "let a = fn() { while false {}; 1 }\nlet b = a\ntotal fn go() -> Int { b() }\n",
            "total fn go() -> Int { b() }\nlet b = a\nlet a = fn() { while false {}; 1 }\n",
        ),
        (
            "fn slow() -> Int { while false {}; 1 }\nlet a = slow()\n",
            "let a = slow()\nfn slow() -> Int { while false {}; 1 }\n",
        ),
    ];
    for (first, second) in pairs {
        let (_, s1) = check_labels_off(first);
        let (_, s2) = check_labels_off(second);
        assert!(s1.unsupported.is_empty() && s2.unsupported.is_empty());
        assert_eq!(owner_names(&s1), owner_names(&s2));
        assert_eq!(
            s1.objections.iter().map(|o| o.seed.kind).collect::<Vec<_>>(),
            s2.objections.iter().map(|o| o.seed.kind).collect::<Vec<_>>()
        );
    }
}

#[test]
fn allocation_units_are_independent_of_definition_order_in_recursive_group() {
    use ker::termination::graph::Budget;

    let n = 8usize;
    let header = "\
alias Pair2[e] = (() -> Int ! e, () -> Int ! e)
alias Pair4[e] = (Pair2[e], Pair2[e])
alias RingFns[e] = (Pair4[e], Pair4[e])
";
    let build = |order: &[usize]| -> String {
        let mut s = String::from(header);
        for &i in order {
            let next = (i + 1) % n;
            s.push_str(&format!(
                "fn step{i}(k: Int, c: Bool, x: RingFns[e]) -> RingFns[e] ! e {{ if k <= 0 {{ x }} else if c {{ step{next}(k - 1, c, ((x.0.1, x.1.0), (x.1.1, x.0.0))) }} else {{ step{next}(k - 1, c, x) }} }}\n"
            ));
        }
        s
    };

    let forward: Vec<usize> = (0..n).collect();
    let reversed: Vec<usize> = (0..n).rev().collect();
    let rotated: Vec<usize> = (0..n).map(|i| (i + 3) % n).collect();

    let run = |order: &[usize]| -> (bool, usize, Vec<&'static str>, u64, u64) {
        let src = build(order);
        let front = driver::load("ring.ker", &src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "{}", checked.render());
        let (res, run_b) =
            termination::check_with_units(&checked.resolved, &checked.typed, &checked.sources, true);
        let unsup: Vec<&'static str> = res.unsupported.iter().map(|u| u.kind).collect();
        (res.is_accepted(), res.objections.len(), unsup, run_b.type_nodes, run_b.used)
    };

    let fwd = run(&forward);
    let rev = run(&reversed);
    let rot = run(&rotated);
    assert!(fwd.0 && fwd.4 > 0, "expected accepted ring with positive units, got {fwd:?}");
    assert_eq!(fwd, rev, "forward vs reversed differed: fwd={fwd:?}, rev={rev:?}");
    assert_eq!(fwd, rot, "forward vs rotated differed: fwd={fwd:?}, rot={rot:?}");

    let tight = fwd.4 / 2;
    let run_tight = |order: &[usize]| -> Vec<(usize, &'static str)> {
        let src = build(order);
        let front = driver::load("ring.ker", &src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "{}", checked.render());
        let budget = Budget::new(tight);
        let res = termination::check_with_budget(
            &checked.resolved,
            &checked.typed,
            &checked.sources,
            true,
            budget,
        );
        assert!(res.objections.is_empty());
        res.unsupported.iter().map(|u| (u.line, u.kind)).collect()
    };
    let tf = run_tight(&forward);
    assert_eq!(tf, vec![(1, "too_large")]);
    assert_eq!(tf, run_tight(&reversed));
    assert_eq!(tf, run_tight(&rotated));
}

#[test]
fn allocation_order_independence_across_same_named_trait_impls_defaults_and_reports() {
    use ker::driver::ModuleSource;
    use ker::termination::graph::Budget;

    // 1. Two impls of same-named traits from distinct modules (`left::T` vs `right::T`)
    // must keep equal type nodes, equal units, and the same answer even at a tight limit
    // between the two single-impl unit costs.
    let left_src = "pub trait T[a] { fn pick(x: a, f: () -> Int ! {Stdout | e}) -> Int }\n";
    let right_src = "pub trait T[a] { fn keep(x: a) -> a }\n";
    let loader = |path: &[String]| -> Option<ModuleSource> {
        match path {
            [m] if m == "left" => Some(ModuleSource::file("left.ker", left_src)),
            [m] if m == "right" => Some(ModuleSource::file("right.ker", right_src)),
            _ => None,
        }
    };
    let imp_left = "impl left::T[Int] { fn pick(x: Int, f: () -> Int ! {Stdout | e}) -> Int { let y: total () -> Int ! {Stdout | e} = f; 1 } }\n";
    let imp_right = "impl right::T[Int] { fn keep(x) { x } }\n";
    let main_a = format!("use left\nuse right\n{imp_left}{imp_right}");
    let main_b = format!("use left\nuse right\n{imp_right}{imp_left}");

    let check_mod = |src: &str| {
        let front = driver::load("main.ker", src, &loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "{}", checked.render());
        checked
    };
    let ca = check_mod(&main_a);
    let cb = check_mod(&main_b);
    let (ra, ba) = termination::check_with_units(&ca.resolved, &ca.typed, &ca.sources, true);
    let (rb, bb) = termination::check_with_units(&cb.resolved, &cb.typed, &cb.sources, true);
    assert_eq!(ba.type_nodes, bb.type_nodes);
    assert_eq!(ba.used, bb.used);
    assert_eq!(
        ra.unsupported.iter().map(|u| u.kind).collect::<Vec<_>>(),
        vec!["total_fn_type_open_row"]
    );
    assert_eq!(
        rb.unsupported.iter().map(|u| u.kind).collect::<Vec<_>>(),
        vec!["total_fn_type_open_row"]
    );
    // At a tight limit between the single-impl cost and the combined cost, both orders agree.
    let tight_impl = ba.used + 2;
    let ta = termination::check_with_budget(
        &ca.resolved,
        &ca.typed,
        &ca.sources,
        true,
        Budget::new(tight_impl),
    );
    let tb = termination::check_with_budget(
        &cb.resolved,
        &cb.typed,
        &cb.sources,
        true,
        Budget::new(tight_impl),
    );
    assert_eq!(
        ta.unsupported.iter().map(|u| u.kind).collect::<Vec<_>>(),
        tb.unsupported.iter().map(|u| u.kind).collect::<Vec<_>>()
    );
    assert_eq!(
        ta.unsupported.iter().map(|u| u.kind).collect::<Vec<_>>(),
        vec!["total_fn_type_open_row"]
    );

    // 2. Trait default methods declared in either order must keep equal type nodes,
    // equal units, and the same answer at a tight limit between the two single-method costs.
    let def_a = "\
trait D[a] {
  fn z(x: () -> Int ! {Stdout | e}) -> Int { let y: total () -> Int ! {Stdout | e} = x; 1 }
  fn a(x: a) -> a { x }
}
";
    let def_b = "\
trait D[a] {
  fn a(x: a) -> a { x }
  fn z(x: () -> Int ! {Stdout | e}) -> Int { let y: total () -> Int ! {Stdout | e} = x; 1 }
}
";
    let load_plain = |src: &str| {
        let front = driver::load("test.ker", src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "{}", checked.render());
        checked
    };
    let cda = load_plain(def_a);
    let cdb = load_plain(def_b);
    let (rda, bda) = termination::check_with_units(&cda.resolved, &cda.typed, &cda.sources, true);
    let (rdb, bdb) = termination::check_with_units(&cdb.resolved, &cdb.typed, &cdb.sources, true);
    assert_eq!(bda.type_nodes, bdb.type_nodes);
    assert_eq!(bda.used, bdb.used);
    assert_eq!(
        rda.unsupported.iter().map(|u| u.kind).collect::<Vec<_>>(),
        vec!["total_fn_type_open_row"]
    );
    assert_eq!(
        rdb.unsupported.iter().map(|u| u.kind).collect::<Vec<_>>(),
        vec!["total_fn_type_open_row"]
    );
    // `a` runs before `z` canonically; a limit between `z`'s cost (3) and `a+z` (10)
    // must give `too_large` in both declaration orders.
    let mid_default = bda.used / 2;
    let tda = termination::check_with_budget(
        &cda.resolved,
        &cda.typed,
        &cda.sources,
        true,
        Budget::new(mid_default),
    );
    let tdb = termination::check_with_budget(
        &cdb.resolved,
        &cdb.typed,
        &cdb.sources,
        true,
        Budget::new(mid_default),
    );
    assert_eq!(
        tda.unsupported.iter().map(|u| (u.line, u.kind)).collect::<Vec<_>>(),
        vec![(1, "too_large")]
    );
    assert_eq!(
        tdb.unsupported.iter().map(|u| (u.line, u.kind)).collect::<Vec<_>>(),
        vec![(1, "too_large")]
    );

    // 3. Canonical first report: with two independent definitions that each get an
    // unsupported report of different kinds, both source orders report the canonically
    // first definition (`a_bad`) and its kind (`derived_fn_instance`) at `a_bad`'s line.
    let shared_hdr = "type Ph[a] = Ph(Int)\nimpl Show[Ph[() -> Int]] { fn show(x) { \"p\" } }\n";
    let fn_z = "fn z_bad(x: () -> Int ! {Stdout | e}) -> Int {\n  let y: total () -> Int ! {Stdout | e} = x\n  1\n}\n";
    let fn_a = "fn a_bad(x: Ph[a]) -> String where Show[a] { show(x) }\n";
    let rep_z_first = format!("{shared_hdr}{fn_z}{fn_a}");
    let rep_a_first = format!("{shared_hdr}{fn_a}{fn_z}");
    let cr1 = load_plain(&rep_z_first);
    let cr2 = load_plain(&rep_a_first);
    let (rr1, br1) = termination::check_with_units(&cr1.resolved, &cr1.typed, &cr1.sources, true);
    let (rr2, br2) = termination::check_with_units(&cr2.resolved, &cr2.typed, &cr2.sources, true);
    assert_eq!(br1.type_nodes, br2.type_nodes);
    assert_eq!(br1.used, br2.used);
    assert_eq!(rr1.unsupported.len(), 1);
    assert_eq!(rr2.unsupported.len(), 1);
    assert_eq!(rr1.unsupported[0].kind, "derived_fn_instance");
    assert_eq!(rr2.unsupported[0].kind, "derived_fn_instance");
    // `a_bad` sits on line 7 when `z_bad` comes first, and line 3 when `a_bad` comes first.
    assert_eq!(rr1.unsupported[0].line, 7);
    assert_eq!(rr2.unsupported[0].line, 3);
}

#[test]
fn top_level_const_initialiser_run_does_not_constrain_plain_callers() {
    for src in [
        "let ap = { let g = (fn(k) { k() + 1 }, 0).0; let warm = g(fn() { 1 }); g }\nfn user() -> Int { ap(fn() { while false {}; 1 }) }\n",
        "fn mk() { let g = (fn(k) { k() + 1 }, 0).0; let warm = g(fn() { 1 }); g }\nlet ap = mk()\nfn user() -> Int { ap(fn() { while false {}; 1 }) }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }

    let cases: &[(&str, &[&str], SeedKind)] = &[
        (
            "let t = (fn(k) { k() + 1 }, 0)\nlet ap = { let (g, _) = t; let warm = g(fn() { 1 }); g }\nlet bad = ap(fn() { while false {}; 1 })\nfn user() -> Int { ap(fn() { while false {}; 1 }) }\n",
            &["bad"],
            SeedKind::While,
        ),
        (
            "let t = (fn(k) { k() + 1 }, 0)\nlet ap = { let (g, _) = t; let warm = g(fn() { 1 }); g }\ntotal fn bad() -> Int { ap(fn() { while false {}; 1 }) }\nfn user() -> Int { ap(fn() { while false {}; 1 }) }\n",
            &["bad"],
            SeedKind::While,
        ),
    ];
    for &(src, owners, seed) in cases {
        assert_objection(src, owners, Some(seed));
    }
}

#[test]
fn top_level_const_purity_refusals_hold_for_per_use_copy() {
    // Per-use copies of a constant rest on the compiler refusing shared
    // mutable state in a constant initialiser and cyclic constants.
    let refused = [
        ("let c = shared::new(0)\n", "E_IMPURE_CONSTANT"),
        ("let c = { var n = 0; fn() { n = n + 1; n } }\n", "E_VAR_ESCAPE"),
        (
            "effect E { op() -> Int }\nlet c = handle { op() } state s = 0 { op() => resume(0), return(x) => fn(y: Int) { s = y; s } }\n",
            "E_IMMUTABLE_ASSIGN",
        ),
        ("let a: Int = b\nlet b: Int = a\n", "E_CYCLIC_CONSTANT"),
    ];
    for (src, code) in refused {
        let front = driver::load("test.ker", src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(
            !checked.ok() && checked.errors().any(|d| d.code == code),
            "expected {code} for:\n{src}\ngot:\n{}",
            checked.render()
        );
    }
}

#[test]
fn impl_is_held_to_total_trait_method_and_written_total() {
    for src in [
        "fn spin() -> Int { while false {}; 1 }\ntrait Run[a] { total fn run(x: a) -> Int }\nimpl Run[Int] { fn run(x) { spin() } }\n",
        "fn spin() -> Int { while false {}; 1 }\ntrait Go[a] { fn go(x: a) -> Int }\nimpl Go[Int] { total fn go(x) { spin() } }\n",
        "trait Run[a] { total fn run(x: a) -> Int }\nimpl Run[Int] { fn run(x) { while false {}; x } }\n",
    ] {
        let owner = if src.contains("trait Go") { "Go.go" } else { "Run.run" };
        assert_objection(src, &[owner], Some(SeedKind::While));
    }
    // An impl that writes `total` on a non-total trait method is also held
    // against plain callbacks and plain function heads from the declaration.
    assert_objection(
        "trait Go[a] { fn go(x: a, k: () -> Int) -> Int }\nimpl Go[Int] { total fn go(x, k) { k() } }\n",
        &["Go.go"],
        Some(SeedKind::WrittenFn),
    );
    assert_objection(
        "trait Go[a] { fn go(x: a) -> Int }\nimpl Go[() -> Int] { total fn go(x) { x() } }\n",
        &["Go.go"],
        Some(SeedKind::WrittenFn),
    );
    for src in [
        "trait Run[a] { total fn run(x: a) -> Int }\nimpl Run[Int] { fn run(x) { x } }\ntotal fn t() -> Int { run(1) }\n",
        "fn spin() -> Int { while false {}; 1 }\ntrait Go[a] { fn go(x: a) -> Int }\nimpl Go[Int] { fn go(x) { spin() } }\n",
        "type N = Z | S(N)\ntrait Run[a] { total fn run(x: a) -> Int }\nimpl Run[N] { fn run(x) { match x { Z => 0, S(m) => 1 + run(m) } } }\ntotal fn t() -> Int { run(S(Z)) }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }
}

#[test]
fn trait_method_use_reads_declaration_for_known_impl_and_bound() {
    for src in [
        "trait Go[a] { fn go(x: a) -> Int }\nimpl Go[Int] { fn go(x) { x } }\ntotal fn t() -> Int { go(1) }\n",
        "trait Go[a] { fn go(x: a) -> Int }\nimpl Go[Int] { total fn go(x) { x } }\ntotal fn t() -> Int { go(1) }\n",
        "trait Go[a] { fn go(x: a) -> Int }\ntotal fn t(x: a) -> Int where Go[a] { go(x) }\n",
        "trait Go[a] { fn go(x: a) -> Int }\ntotal fn t(x: a) where Go[a] { go(x) }\n",
        "trait Go[a] { fn go(x: a) -> Int }\nimpl Go[Int] { fn go(x) { x } }\ntotal fn t(cb) { let a = cb(); let v = fn() { go(1) + cb() }; a + v() }\n",
    ] {
        assert_objection(src, &["t"], Some(SeedKind::TraitMethod));
    }
    // A declaration that is not `total` and has an open effect row lets what
    // the row stands for reach the function itself, so both `w` and `h` object.
    {
        let src = "\
fn spin() -> Int { while false {}; 1 }
trait Via[a] { fn via(x: a, k: () -> Int ! e) -> Int ! e }
total fn g(k) { total fn w() { via(1, k) }; w() }
impl Via[Int] { fn via(x, k) { x + k() } }
total fn h() { g(spin) }
";
        let (_, s) = check_labels_off(src);
        assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
        let mut got: Vec<(&str, SeedKind)> =
            s.objections.iter().map(|o| (o.owner_name(), o.seed.kind)).collect();
        got.sort_by_key(|&(name, _)| name);
        assert_eq!(got, [("h", SeedKind::While), ("w", SeedKind::TraitMethod)]);
    }
    // The same rule applies to a non-total library function with an open row.
    {
        let src = "\
use std::cli
fn spin() -> Int { while false {}; 1 }
total fn g(k) { total fn w() { cli::with_args([\"a\"], k) }; w() }
total fn h() { g(spin) }
";
        let (_, s) = check_labels_off(src);
        assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
        let mut got: Vec<(&str, SeedKind)> =
            s.objections.iter().map(|o| (o.owner_name(), o.seed.kind)).collect();
        got.sort_by_key(|&(name, _)| name);
        assert_eq!(got, [("h", SeedKind::While), ("w", SeedKind::PubFn)]);
    }
    for src in [
        "trait Run[a] { total fn run(x: a) -> Int }\ntotal fn t(x: a) -> Int where Run[a] { run(x) }\n",
        "trait Go[a] { fn go(x: a) -> Int }\nimpl Go[Int] { fn go(x) { x } }\nfn f(x: a) -> Int where Go[a] { go(x) }\nfn g() -> Int { f(1) }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }
}

#[test]
fn trait_default_bodies_and_local_marks_in_methods() {
    // A default body that loops directly or through a helper in a trait with no impl is judged.
    assert_objection(
        "trait Lp[a] { total fn lp(x: a) -> Int { while false {}; 1 } }\n",
        &["Lp.lp"],
        Some(SeedKind::While),
    );
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntrait Dflt[a] {\n  total fn basis(x: a) -> Int\n  total fn twice(x: a) -> Int { basis(x) + spin() }\n}\n",
        &["Dflt.twice"],
        Some(SeedKind::While),
    );
    assert_objection(
        "trait Dflt[a] {\n  fn basis(x: a) -> Int\n  total fn twice(x: a) -> Int { basis(x) + 1 }\n}\n",
        &["Dflt.twice"],
        Some(SeedKind::TraitMethod),
    );
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntrait Dflt[a] {\n  total fn basis(x: a) -> Int\n  total fn twice(x: a) -> Int { basis(x) + 1 }\n}\nimpl Dflt[Int] { fn basis(x) { x }\n  fn twice(x) { spin() } }\n",
        &["Dflt.twice"],
        Some(SeedKind::While),
    );
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntrait Dflt[a] {\n  total fn basis(x: a) -> Int\n  total fn twice(x: a) -> Int { basis(x) + 1 }\n}\nimpl Dflt[Int] { fn basis(x) { spin() } }\ntotal fn t() -> Int { twice(1) }\n",
        &["Dflt.basis"],
        Some(SeedKind::While),
    );
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntrait Dflt[a] { total fn basis(x: a) -> Int\n  total fn twice(x: a) -> Int { total fn inner() -> Int { spin() }; inner() } }\nimpl Dflt[Int] { fn basis(x) { x } }\n",
        &["inner"],
        Some(SeedKind::While),
    );
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntrait Run[a] { total fn run(x: a) -> Int }\nimpl Run[Int] { fn run(x) { let f: total () -> Int = spin; x } }\n",
        &["Run.run"],
        Some(SeedKind::While),
    );
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntrait Run[a] { total fn run(x: a) -> Int }\nimpl Run[Int] { fn run(x) { total fn inner() -> Int { spin() }; inner() } }\n",
        &["inner"],
        Some(SeedKind::While),
    );
    // A default body is fitted into its declared type (marked result, open row
    // variable in result, and plain parameter).
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntrait Mk[a] { total fn mk(x: a) -> (total () -> Int) { spin } }\n",
        &["Mk.mk"],
        Some(SeedKind::While),
    );
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntrait Mk[a] { total fn mk(x: a, k: () -> Int ! e) -> (() -> Int ! e) { spin } }\n",
        &["Mk.mk"],
        Some(SeedKind::While),
    );
    assert_objection(
        "trait Mk[a] { total fn mk(x: a, k: () -> Int) -> Int { k() } }\n",
        &["Mk.mk"],
        Some(SeedKind::WrittenFn),
    );
    for src in [
        "fn spin() -> Int { while false {}; 1 }\ntrait Dflt[a] {\n  fn basis(x: a) -> Int\n  fn twice(x: a) -> Int { basis(x) + spin() }\n}\n",
        "trait Dflt[a] {\n  total fn basis(x: a) -> Int\n  total fn twice(x: a) -> Int { basis(x) + 1 }\n}\nimpl Dflt[Int] { fn basis(x) { x } }\ntotal fn t() -> Int { twice(1) }\n",
        "fn spin() -> Int { while false {}; 1 }\ntrait Run[a] { total fn run(x: a) -> Int }\nimpl Run[Int] { fn run(x) { let f = fn() { spin() }; x } }\n",
        "trait Mk[a] { total fn mk(x: a, k: total () -> Int) -> Int { k() } }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }
}

#[test]
fn trait_method_reports_use_method_name_line() {
    let default_body = "\
trait Run[a] {
  total
  fn
  run(x: a) -> Int { while false {}; 1 }
}
";
    let (_, s) = check_labels_off(default_body);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(s.objections.len(), 1, "expected 1 objection: {:?}", s.objections);
    let o = &s.objections[0];
    assert_eq!(o.owner_name(), "Run.run");
    assert_eq!(o.owner_line, 4);
    assert_eq!(o.seed.kind, SeedKind::While);
    assert_eq!(o.seed_line, 4);

    let non_total_sig = "\
trait Run[a] {
  fn
  run(x: a) -> Int
}
total fn go(x: a) -> Int where Run[a] { run(x) }
";
    let (_, s) = check_labels_off(non_total_sig);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(s.objections.len(), 1, "expected 1 objection: {:?}", s.objections);
    let o = &s.objections[0];
    assert_eq!(o.owner_name(), "go");
    assert_eq!(o.owner_line, 5);
    assert_eq!(o.seed.kind, SeedKind::TraitMethod);
    assert_eq!(o.seed_line, 3);
}

#[test]
fn impl_declared_type_at_head_parameters_and_results() {
    assert_objection(
        "trait Ta[a] { total fn ta(x: a, k: () -> Int) -> Int }\nimpl Ta[Int] { fn ta(x, k) { k() } }\n",
        &["Ta.ta"],
        Some(SeedKind::WrittenFn),
    );
    assert_objection(
        "trait Run[a] { total fn run(x: a) -> Int }\nimpl Run[() -> Int] { fn run(x) { x() } }\n",
        &["Run.run"],
        Some(SeedKind::WrittenFn),
    );
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntrait Via[a] { total fn via(x: a, k: () -> Int ! e) -> Int ! e }\nimpl Via[Int] { fn via(x, k) { spin() + k() } }\n",
        &["Via.via"],
        Some(SeedKind::While),
    );
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntrait To[a] { total fn to(x: a) -> (total () -> Int) }\nimpl To[Int] { fn to(x) { spin } }\n",
        &["To.to"],
        Some(SeedKind::While),
    );
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntrait Cl[a] { total fn cl(x: a) -> (() -> Int ! {}) }\nimpl Cl[Int] { fn cl(x) { spin } }\n",
        &["Cl.cl"],
        Some(SeedKind::While),
    );
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntrait Choose[a] { total fn choose(x: a, y: a) -> a }\nimpl Choose[total () -> Int] { fn choose(x, y) { spin } }\n",
        &["Choose.choose"],
        Some(SeedKind::While),
    );
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntrait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[Int] { type Out = total () -> Int\n  fn make(x) { spin } }\n",
        &["Src.make"],
        Some(SeedKind::While),
    );
    for src in [
        "fn spin() -> Int { while false {}; 1 }\ntrait Ta[a] { total fn ta(x: a, k: () -> Int) -> Int }\nimpl Ta[Int] { fn ta(x, k) { x } }\ntotal fn t() -> Int { ta(1, spin) }\n",
        "trait Tb[a] { total fn tb(x: a, k: total () -> Int) -> Int }\nimpl Tb[Int] { fn tb(x, k) { k() } }\ntotal fn t() -> Int { tb(1, fn() { 2 }) }\n",
        "trait Run[a] { total fn run(x: a) -> Int }\nimpl Run[() -> Int] { fn run(x) { 2 } }\n",
        "trait Run[a] { total fn run(x: a) -> Int }\nimpl Run[total () -> Int] { fn run(x) { x() } }\n",
        "fn spin() -> Int { while false {}; 1 }\ntrait Pl[a] { total fn pl(x: a) -> (() -> Int) }\nimpl Pl[Int] { fn pl(x) { spin } }\n",
        "fn spin() -> Int { while false {}; 1 }\ntrait Choose[a] { total fn choose(x: a, y: a) -> a }\nimpl Choose[() -> Int] { fn choose(x, y) { spin } }\n",
        "type W[t] = W(t)\nimpl Show[W[total () -> Int]] { fn show(x) { let W(a) = x; \"{a()}\" } }\n",
        "trait T[a] { total fn go(x: a) -> Int { 1 } }\nimpl T[() -> Int] { }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }
}

#[test]
fn impl_row_variable_in_result_or_given_to_callback() {
    for (src, owner) in [
        (
            "fn spin() -> Int { while false {}; 1 }\ntrait Mk[a] { total fn mk(x: a, k: () -> Int ! e) -> (() -> Int ! e) }\nimpl Mk[Int] { fn mk(x, k) { spin } }\n",
            "Mk.mk",
        ),
        (
            "fn spin() -> Int { while false {}; 1 }\ntrait Mt[a] { total fn mt(x: a, k: () -> Int ! e) -> (Int, () -> Int ! e) }\nimpl Mt[Int] { fn mt(x, k) { (x, spin) } }\n",
            "Mt.mt",
        ),
        (
            "fn spin() -> Int { while false {}; 1 }\ntrait Choose[a] { total fn choose(x: a, y: a) -> a }\nimpl Choose[() -> Int ! e] { fn choose(x, y) { spin } }\n",
            "Choose.choose",
        ),
        (
            "fn spin() -> Int { while false {}; 1 }\ntrait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[() -> Int ! e] { type Out = () -> Int ! e\n  fn make(x) { spin } }\n",
            "Src.make",
        ),
        (
            "fn spin() -> Int { while false {}; 1 }\ntype Task[e] = Task(() -> Int ! e)\ntrait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[Task[e]] { type Out = Task[e]\n  fn make(x) { Task(spin) } }\n",
            "Src.make",
        ),
        (
            "fn spin() -> Int { while false {}; 1 }\ntrait Cb[a] { total fn cb(x: a, k: (() -> Int ! e) -> Int ! e) -> Int ! e }\nimpl Cb[Int] { fn cb(x, k) { k(spin) } }\n",
            "Cb.cb",
        ),
    ] {
        assert_objection(src, &[owner], Some(SeedKind::While));
    }
    for src in [
        "trait Mk[a] { total fn mk(x: a, k: () -> Int ! e) -> (() -> Int ! e) }\nimpl Mk[Int] { fn mk(x, k) { fn() { k() + x } } }\ntotal fn t() -> Int { mk(1, fn() { 1 })() }\n",
        "trait Choose[a] { total fn choose(x: a, y: a) -> a }\nimpl Choose[() -> Int ! e] { fn choose(x, y) { x } }\n",
        "trait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[() -> Int ! e] { type Out = () -> Int ! e\n  fn make(x) { x } }\n",
        "type Task[e] = Task(() -> Int ! e)\ntrait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[Task[e]] { type Out = Task[e]\n  fn make(x) { x } }\n",
        "trait Cb[a] { total fn cb(x: a, k: (() -> Int ! e) -> Int ! e) -> Int ! e }\nimpl Cb[Int] { fn cb(x, k) { k(fn() { x }) } }\ntotal fn t() -> Int { cb(1, fn(g) { g() }) }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }
}

#[test]
fn impl_own_annotations_are_fitted_into_the_declared_type() {
    assert_objection(
        "trait Go2[a] { fn go2(x: a, k: () -> Int) -> Int }\nimpl Go2[Int] { fn go2(x: Int, k: total () -> Int) -> Int { k() } }\n",
        &["Go2.go2"],
        Some(SeedKind::WrittenFn),
    );
    assert_objection(
        "trait Tb[a] { total fn tb(x: a, k: total () -> Int) -> Int }\nimpl Tb[Int] { fn tb(x: Int, k: () -> Int) -> Int { k() } }\n",
        &["Tb.tb"],
        Some(SeedKind::WrittenFn),
    );
    assert_objection(
        "trait To[a] { total fn to(x: a) -> (total () -> Int) }\nimpl To[Int] { fn to(x: Int) -> (() -> Int) { fn() { x } } }\n",
        &["To.to"],
        Some(SeedKind::WrittenFn),
    );
    let (_, s) = check_labels_off(
        "trait Tb[a] { total fn tb(x: a, k: total () -> Int) -> Int }\nimpl Tb[Int] { fn tb(x: Int, k: () -> Int) -> Int { x } }\n",
    );
    assert!(s.is_accepted(), "{s:?}");
}

#[test]
fn callback_handed_to_a_program_trait_method() {
    for src in [
        "fn spin() -> Int { while false {}; 1 }\ntrait Via[a] { total fn via(x: a, k: () -> Int ! e) -> Int ! e }\nimpl Via[Int] { fn via(x, k) { x + k() } }\ntotal fn t() -> Int { via(1, spin) }\n",
        "fn spin() -> Int { while false {}; 1 }\ntrait Via[a] { total fn via(x: a, k: () -> Int ! e) -> Int ! e }\nimpl Via[Int] { fn via(x, k) { x } }\ntotal fn t() -> Int { via(1, spin) }\n",
        "fn spin() -> Int { while false {}; 1 }\ntrait Via[a] { total fn via(x: a, k: () -> Int ! e) -> Int ! e }\ntotal fn f(x: a) -> Int where Via[a] { via(x, fn() { 1 }) }\ntotal fn t(x: a) -> Int where Via[a] { via(x, spin) }\n",
    ] {
        assert_objection(src, &["t"], Some(SeedKind::While));
    }
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntrait Via[a] { total fn via(x: a, k: () -> Int ! e) -> Int ! e }\nimpl Via[Int] { fn via(x, k) { x + k() } }\ntotal fn t() -> Int { with via(1); let f: total () -> Int = spin; spin() }\n",
        &["<with>", "t"],
        Some(SeedKind::While),
    );
    for src in [
        "trait Via[a] { total fn via(x: a, k: () -> Int ! e) -> Int ! e }\nimpl Via[Int] { fn via(x, k) { x + k() } }\ntotal fn t() -> Int { via(1, fn() { 1 }) }\n",
        "fn spin() -> Int { while false {}; 1 }\ntrait Via[a] { total fn via(x: a, k: () -> Int ! e) -> Int ! e }\nimpl Via[Int] { fn via(x, k) { x + k() } }\nfn u() -> Int { via(1, spin) }\n",
        "trait Via[a] { total fn via(x: a, k: () -> Int ! e) -> Int ! e }\nimpl Via[Int] { fn via(x, k) { x + k() } }\ntotal fn t() -> Int { with via(1); 2 }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }
}

#[test]
fn operators_comparisons_literals_indexes_and_interpolation_of_program_types() {
    for (src, owner) in [
        ("fn spin() -> Int { while false {}; 1 }\ntype V = V(Int)\nimpl Add[V] { fn add(x, y) { V(spin()) } }\ntotal fn t() -> V { V(1) + V(2) }\n", "Add.add"),
        ("fn spin() -> Int { while false {}; 1 }\ntype V = V(Int)\nimpl Neg[V] { fn neg(x) { V(spin()) } }\ntotal fn t() -> V { -V(1) }\n", "Neg.neg"),
        ("fn spin() -> Int { while false {}; 1 }\ntype V = V(Int)\nimpl Eq[V] { fn eq(x, y) { spin() == 1 } }\ntotal fn t() -> Bool { V(1) == V(2) }\n", "Eq.eq"),
        ("fn spin() -> Int { while false {}; 1 }\ntype V = V(Int)\nimpl Show[V] { fn show(x) { \"{spin()}\" } }\ntotal fn t() -> String { \"{V(1)}\" }\n", "Show.show"),
        ("fn spin() -> Int { while false {}; 1 }\ntype V = V(Int)\nimpl FromInt[V] { fn from_int(n) { V(spin()) } }\ntotal fn t() -> V { let x: V = 3; x }\n", "FromInt.from_int"),
        ("fn spin() -> Int { while false {}; 1 }\ntype M = M(Array[Int])\nimpl Index[M] { type Key = Int\n  type Val = Int\n  fn index(self, k) { spin() }\n  fn has(self, k) { true } }\nfn u(m: M) -> Int { m[0] }\n", "Index.index"),
    ] {
        assert_objection(src, &[owner], Some(SeedKind::While));
    }
    for src in [
        "type V = V(Int)\nimpl Add[V] { fn add(x, y) { let V(a) = x; let V(b) = y; V(a + b) } }\ntotal fn t() -> V { V(1) + V(2) }\n",
        "type V = V(Int)\nimpl Ord[V] { fn cmp(x, y) { Equal } }\ntotal fn t() -> Bool { V(1) < V(2) }\n",
        "type V = V(Int)\nimpl Display[V] { fn display(x) { \"v\" } }\ntotal fn t() -> String { \"{V(1)}\" }\n",
        "type M = M(Array[Int])\nimpl Index[M] { type Key = Int\n  type Val = Int\n  fn index(self, k) { 1 }\n  fn has(self, k) { true } }\nfn u(m: M) -> Int { m[0] }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }
    // `IndexSet.set_at` reads `Key` and `Val` from supertrait `Index`.
    assert!(
        check_labels_off("type M = M(Array[Int])\nimpl Index[M] { type Key = Int\n  type Val = Int\n  fn index(self, k) { 1 }\n  fn has(self, k) { true } }\nimpl IndexSet[M] { fn set_at(self, k, v) { self } }\nfn u(m: M) -> Int { var n = m; n[0] = 4; n[1] += 1; n[0] }\n")
            .1
            .is_accepted()
    );
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntype M = M(Array[Int])\nimpl Index[M] { type Key = Int\n  type Val = Int\n  fn index(self, k) { 1 }\n  fn has(self, k) { true } }\nimpl IndexSet[M] { fn set_at(self, k, v) { M([spin()]) } }\n",
        &["IndexSet.set_at"],
        Some(SeedKind::While),
    );
}

#[test]
fn projections_method_type_variables_and_closed_rows() {
    for src in [
        "trait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[Int] { type Out = String\n  fn make(x) { \"a\" } }\ntotal fn f(x: a) -> a::Out where Src[a] { make(x) }\ntotal fn t() -> String { f(1) }\n",
        "trait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[Int] { type Out = String\n  fn make(x) { \"a\" } }\ntotal fn f(x: a, y: Option[a::Out]) -> Int where Src[a] { 1 }\ntotal fn t() -> Int { f(1, None) }\n",
        "trait Ap[a] { total fn ap(x: a, y: b) -> b }\nimpl Ap[Int] { fn ap(x, y) { y } }\ntotal fn t() -> Int { ap(1, fn() { 1 })() }\n",
        "fn spin() -> Int { while false {}; 1 }\ntrait Go[a] { fn go(x: a) -> Int ! {} }\nimpl Go[Int] { fn go(x) { spin() } }\n",
        // A projection that settles to a plain concrete type is accepted.
        "trait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[Int] { type Out = String\n  fn make(x) { \"a\" } }\ntotal fn f(x: a, y: a::Out) -> String where Src[a, Out = String] { y }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntrait Ap[a] { total fn ap(x: a, y: b) -> b }\nimpl Ap[Int] { fn ap(x, y) { y } }\ntotal fn t() -> Int { ap(1, spin)() }\n",
        &["t"],
        Some(SeedKind::While),
    );
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntrait Ap[a] { total fn ap(x: a, y: b) -> b }\ntotal fn t(x: a) -> Int where Ap[a] { ap(x, spin)() }\n",
        &["t"],
        Some(SeedKind::While),
    );
    assert_objection(
        "trait Go[a] { fn go(x: a) -> Int ! {} }\nimpl Go[Int] { fn go(x) { x } }\ntotal fn t() -> Int { go(1) }\n",
        &["t"],
        Some(SeedKind::TraitMethod),
    );
    // An opaque written type that settles to a function type or error type reports
    // `opaque_written_type`, while a settled plain type is accepted.
    {
        use std::collections::HashMap;
        use ker::infer::WrittenTy;
        use ker::span::Span;
        let (checked, _) = check_labels_off("fn main() -> Int { 0 }\n");
        let empty = HashMap::new();
        let source = checked.resolved.modules[checked.resolved.entry_module()].source;
        let mut g = Graph::new();
        let mut ctx = QualCtx {
            r: &checked.resolved,
            t: &checked.typed,
            gen_map: &empty,
            must_finish: QId::FINISHES,
            source,
            span: Span::new(0, 1),
            line: 1,
            decl_args: None,
            from_two_decls: false,
        };
        let fn_ty = Ty::Fn(vec![], Box::new(Ty::int()), Box::new(Ty::RowEmpty));
        let err_fn = qualify_ty(&fn_ty, Some(&WrittenTy::Opaque(fn_ty.clone())), &mut ctx, &mut g)
            .expect_err("opaque function type must report");
        assert_eq!(err_fn.kind, "opaque_written_type");
        let err_err = qualify_ty(&Ty::int(), Some(&WrittenTy::Opaque(Ty::Error)), &mut ctx, &mut g)
            .expect_err("opaque error type must report");
        assert_eq!(err_err.kind, "opaque_written_type");
        let ok_plain = qualify_ty(&Ty::int(), Some(&WrittenTy::Opaque(Ty::int())), &mut ctx, &mut g)
            .expect("opaque plain type is accepted");
        assert!(!ok_plain.contains_fn());
    }
}

#[test]
fn impl_with_bounds_and_supertraits() {
    assert_objection(
        "trait Go[a] { fn go(x: a) -> Int }\nimpl Go[Array[b]] where Go[b] { total fn go(xs) { var n = 0; for x in xs { n += go(x) }; n } }\n",
        &["Go.go"],
        Some(SeedKind::TraitMethod),
    );
    assert_objection(
        "trait Run[a] { total fn run(x: a) -> Int }\ntrait Go[a] { fn go(x: a) -> Int }\ntrait Sup[a] : Run[a], Go[a] { total fn sup(x: a) -> Int }\ntotal fn t(x: a) -> Int where Sup[a] { go(x) }\n",
        &["t"],
        Some(SeedKind::TraitMethod),
    );
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntrait Run[a] { total fn run(x: a) -> Int }\ntrait Go[a] { fn go(x: a) -> Int }\ntrait Sup[a] : Run[a], Go[a] { total fn sup(x: a) -> Int }\nimpl Run[Int] { fn run(x) { x } }\nimpl Go[Int] { total fn go(x) { spin() } }\nimpl Sup[Int] { fn sup(x) { run(x) } }\ntotal fn t() -> Int { sup(1) }\n",
        &["Go.go"],
        Some(SeedKind::While),
    );
    for src in [
        "trait Run[a] { total fn run(x: a) -> Int }\nimpl Run[Int] { fn run(x) { x } }\nimpl Run[Array[b]] where Run[b] { fn run(xs) { var n = 0; for x in xs { n += run(x) }; n } }\ntotal fn t() -> Int { run([[1], [2]]) }\n",
        "trait Go[a] { fn go(x: a) -> Int }\nimpl Go[Array[b]] where Go[b] { fn go(xs) { var n = 0; for x in xs { n += go(x) }; n } }\n",
        "trait Run[a] { total fn run(x: a) -> Int }\ntrait Go[a] { fn go(x: a) -> Int }\ntrait Sup[a] : Run[a], Go[a] { total fn sup(x: a) -> Int }\ntotal fn t(x: a) -> Int where Sup[a] { run(x) + sup(x) }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }
}

#[test]
fn effects_clauses_and_function_labels_in_trait_methods() {
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\neffect Ask { ask() -> Int }\ntrait Q[a] { total fn q(x: a) -> Int ! Ask }\nimpl Q[Int] { fn q(x) { ask() + x } }\ntotal fn go2() -> Int { handle q(1) { ask() => resume(spin()) } }\n",
        &["go2"],
        Some(SeedKind::While),
    );
    assert_objection(
        "effect Ask { ask() -> Int }\ntrait Go[a] { fn go(x: a) -> Int }\nimpl Go[Int] { fn go(x) { x } }\ntotal fn go2() -> Int { handle ask() { ask() => resume(go(1)) } }\n",
        &["go2"],
        Some(SeedKind::TraitMethod),
    );
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntrait Pf[a] { total fn pf(x: a) -> Int ! Throw[total () -> Int] }\nimpl Pf[Int] { fn pf(x) { throw(spin) } }\n",
        &["Pf.pf"],
        Some(SeedKind::While),
    );
    assert_objection(
        "trait Pf[a] { total fn pf(x: a) -> Int ! Throw[() -> Int] }\nimpl Pf[Int] { fn pf(x) { throw(fn() { 1 }) } }\ntotal fn t() -> Int { match attempt(fn() { pf(1) }) { Ok(x) => x, Err(g) => g() } }\n",
        &["t"],
        Some(SeedKind::WrittenFn),
    );
    for src in [
        "effect Ask { ask() -> Int }\ntrait Q[a] { total fn q(x: a) -> Int ! Ask }\nimpl Q[Int] { fn q(x) { ask() + x } }\ntotal fn go2() -> Int { handle q(1) { ask() => resume(1) } }\n",
        "trait Pa[a] { total fn pa(x: a) -> Int ! Throw[String] }\nimpl Pa[Int] { fn pa(x) { throw(\"a\") } }\ntotal fn t() -> Int { match attempt(fn() { pa(1) }) { Ok(x) => x, Err(e) => 0 } }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }
}

#[test]
fn error_conversions_without_functions() {
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntype E = E(Int)\nimpl ToError[E] { fn to_error(self) { to_error(\"{spin()}\") } }\ntotal fn t(r: Result[Int, E]) -> Int ! Throw[Error] { r? }\n",
        &["ToError.to_error"],
        Some(SeedKind::While),
    );
    for src in [
        "type E = E(Int)\nimpl ToError[E] { fn to_error(self) { to_error(\"e\") } }\ntotal fn t(r: Result[Int, E]) -> Int ! Throw[Error] { r? }\n",
        "type E = E(Int)\nimpl ToError[E] { fn to_error(self) { to_error(\"e\") } }\nfn thrower(c: E) -> Int ! Throw[E] { throw(c) }\ntotal fn t(c: E) -> Int ! Throw[Error] { throw(c) }\nfn u(c: E) -> Int ! Throw[Error] { thrower(c) }\n",
    ] {
        let (_, s) = check_labels_off(src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }
}

#[test]
fn inherited_associated_type_is_read_from_owner_impl() {
    let base = "fn latent() -> Int { while false {}; 4 }\ntrait Origin[a] { type Product\n  total fn fetch(x: a) -> Product }\ntrait Derived[a] : Origin[a] { total fn fetch_again(x: a) -> Product }\n";
    for src in [
        format!("{base}impl Origin[Int] {{ type Product = total () -> Int\n  fn fetch(x) {{ fn() {{ x }} }} }}\nimpl Derived[Int] {{ fn fetch_again(x) {{ latent }} }}\n"),
        format!("{base}impl Origin[Int] {{ type Product = total () -> Int\n  fn fetch(x) {{ fn() {{ x }} }} }}\nimpl Derived[Int] {{ fn fetch_again(x) {{ latent }} }}\ntotal fn demand() -> Int {{ fetch_again(4)() }}\n"),
        format!("{base}impl Origin[a] {{ type Product = total () -> Int\n  fn fetch(x) {{ fn() {{ 4 }} }} }}\nimpl Derived[a] {{ fn fetch_again(x) {{ latent }} }}\n"),
        format!("type Boxed[t] = Boxed(t)\n{base}impl Origin[Boxed[a]] {{ type Product = total () -> Int\n  fn fetch(x) {{ fn() {{ 4 }} }} }}\nimpl Derived[Boxed[a]] {{ fn fetch_again(x) {{ latent }} }}\n"),
        format!("type Boxed[t] = Boxed(t)\n{base}impl Origin[Boxed[Boxed[a]]] {{ type Product = total () -> Int\n  fn fetch(x) {{ fn() {{ 4 }} }} }}\nimpl Derived[Boxed[Boxed[a]]] {{ fn fetch_again(x) {{ latent }} }}\n"),
    ] {
        assert_objection(&src, &["Derived.fetch_again"], Some(SeedKind::While));
    }
    assert_objection(
        "fn latent() -> Int { while false {}; 4 }\ntrait Execute[a] { total fn execute(x: a) -> Int }\ntrait Forward[a] : Execute[a] { total fn forward(x: a) -> Int { execute(x) } }\nimpl Execute[total () -> Int] { fn execute(x) { x() } }\nimpl Forward[() -> Int] {}\nfn demand() -> Int { forward(latent) }\n",
        &["demand"],
        Some(SeedKind::While),
    );
    for src in [
        format!("{base}impl Origin[Int] {{ type Product = total () -> Int\n  fn fetch(x) {{ fn() {{ x }} }} }}\nimpl Derived[Int] {{ fn fetch_again(x) {{ fn() {{ x }} }} }}\ntotal fn demand() -> Int {{ fetch_again(4)() }}\n"),
        format!("{base}impl Origin[Int] {{ type Product = () -> Int\n  fn fetch(x) {{ fn() {{ x }} }} }}\nimpl Derived[Int] {{ fn fetch_again(x) {{ latent }} }}\n"),
        format!("{base}impl Origin[Int] {{ type Product = () -> Int\n  fn fetch(x) {{ fn() {{ x }} }} }}\nimpl Derived[Int] {{ fn fetch_again(x) {{ latent }} }}\nfn main() -> Int {{ fetch_again(4)() }}\n"),
        "trait Origin[a] { type Product\n  total fn fetch(x: a) -> Product }\ntrait Derived[a] : Origin[a] { total fn count(x: a) -> Int }\nimpl Origin[Int] { type Product = total () -> Int\n  fn fetch(x) { fn() { x } } }\nimpl Derived[Int] { fn count(x) { x } }\n".to_string(),
    ] {
        let (_, s) = check_labels_off(&src);
        assert!(s.is_accepted(), "expected accepted for:\n{src}\ngot {s:?}");
    }
}

#[test]
fn a_written_row_is_read_on_every_impl_method() {
    // An impl method that writes an effect row without `total` has its written
    // row read and its marks enforced, the same as one that writes `total`.
    let by_trait_throw = "\
fn spin() -> Int { while false {}; 1 }
trait Pf[a] { total fn pf(x: a) -> Int ! Throw[() -> Int] }
impl Pf[Int] { fn pf(x) -> Int ! Throw[total () -> Int] { throw(spin) } }
";
    assert_objection(by_trait_throw, &["Pf.pf"], Some(SeedKind::WrittenFn));

    let plain_trait_throw = "\
fn spin() -> Int { while false {}; 1 }
trait Pf[a] { fn pf(x: a) -> Int ! Throw[() -> Int] }
impl Pf[Int] { fn pf(x) -> Int ! Throw[total () -> Int] { throw(spin) } }
";
    assert_objection(plain_trait_throw, &["Pf.pf"], Some(SeedKind::WrittenFn));

    // When the impl method writes `total`, the marks of its written row are
    // enforced as well.
    let written_total_throw = "\
fn spin() -> Int { while false {}; 1 }
trait Pf[a] { fn pf(x: a) -> Int ! Throw[() -> Int] }
impl Pf[Int] { total fn pf(x) -> Int ! Throw[total () -> Int] { throw(spin) } }
";
    assert_objection(written_total_throw, &["Pf.pf"], Some(SeedKind::WrittenFn));

    let written_total_by_trait_throw = "\
fn spin() -> Int { while false {}; 1 }
trait Pf[a] { total fn pf(x: a) -> Int ! Throw[() -> Int] }
impl Pf[Int] { total fn pf(x) -> Int ! Throw[total () -> Int] { throw(spin) } }
";
    assert_objection(written_total_by_trait_throw, &["Pf.pf"], Some(SeedKind::WrittenFn));

    // Same pair for a written `Diverge` label on an impl method.
    let by_trait_diverge = "\
trait Run[a] { total fn run(x: a) -> Int }
impl Run[Int] { fn run(x) -> Int ! {Diverge} { x } }
";
    assert_objection(by_trait_diverge, &["Run.run"], Some(SeedKind::WrittenDiverge));

    let written_total_diverge = "\
trait Run[a] { total fn run(x: a) -> Int }
impl Run[Int] { total fn run(x) -> Int ! {Diverge} { x } }
";
    assert_objection(written_total_diverge, &["Run.run"], Some(SeedKind::WrittenDiverge));
}

#[test]
fn plain_impl_method_with_open_row_and_callback() {
    // A plain impl of a trait's `total fn` that writes the trait's `! e` and
    // calls its callback is an open total owner and is accepted.
    let open_ok = "\
trait Apply[a] { total fn apply(x: a, k: () -> Int ! e) -> Int ! e }
impl Apply[Int] { fn apply(x: Int, k: () -> Int ! e) -> Int ! e { k() } }
";
    let (_, s) = check_labels_off(open_ok);
    assert!(s.is_accepted(), "{s:?}");

    // Handing a looping callback to it from a closed `total fn go` names `go`.
    let caller_loops = "\
fn spin() -> Int { while false {}; 1 }
trait Apply[a] { total fn apply(x: a, k: () -> Int ! e) -> Int ! e }
impl Apply[Int] { fn apply(x: Int, k: () -> Int ! e) -> Int ! e { k() } }
total fn go() -> Int { apply(1, spin) }
";
    assert_objection(caller_loops, &["go"], Some(SeedKind::While));
}

#[test]
fn plain_impl_method_accepts_finishing_throw_under_total_label_mark() {
    // A plain impl method whose written row marks a function type inside a
    // label as `total` accepts a finishing throw.
    let finishing = "\
trait Emit[a] { fn emit(x: a) -> Int ! Throw[total () -> Int] }
impl Emit[Int] { fn emit(x: Int) -> Int ! Throw[total () -> Int] { throw(fn() { x }) } }
";
    let (_, s) = check_labels_off(finishing);
    assert!(s.is_accepted(), "{s:?}");
}

#[test]
fn impl_method_written_row_rejects_repeated_effect_with_equal_erased_arguments() {
    // Two labels of the same effect whose arguments match once marks and
    // effect rows are left out report `written_shape_mismatch`, whether
    // swapped, in the trait's order, identical as written, repeating one copy
    // of a pair, or nested inside a function type's row.
    let swapped_plain = "\
effect Emit[f] { emit(cb: f) -> Int }
trait Dual[a] { total fn run(x: a) -> Int ! {Emit[total () -> Int], Emit[() -> Int]} }
impl Dual[Int] { fn run(x: Int) -> Int ! {Emit[() -> Int], Emit[total () -> Int]} { 1 } }
";
    assert_eq!(reports(swapped_plain), [("written_shape_mismatch", 3)]);

    let swapped_total = "\
effect Emit[f] { emit(cb: f) -> Int }
trait Dual[a] { total fn run(x: a) -> Int ! {Emit[total () -> Int], Emit[() -> Int]} }
impl Dual[Int] { total fn run(x: Int) -> Int ! {Emit[() -> Int], Emit[total () -> Int]} { 1 } }
";
    assert_eq!(reports(swapped_total), [("written_shape_mismatch", 3)]);

    let same_order_mixed = "\
effect Emit[f] { emit(cb: f) -> Int }
trait Dual[a] { total fn run(x: a) -> Int ! {Emit[total () -> Int], Emit[() -> Int]} }
impl Dual[Int] { fn run(x: Int) -> Int ! {Emit[total () -> Int], Emit[() -> Int]} { 1 } }
";
    assert_eq!(reports(same_order_mixed), [("written_shape_mismatch", 3)]);

    let identical_labels = "\
effect Emit[f] { emit(cb: f) -> Int }
trait Dual[a] { total fn run(x: a) -> Int ! {Emit[total () -> Int], Emit[total () -> Int]} }
impl Dual[Int] { fn run(x: Int) -> Int ! {Emit[total () -> Int], Emit[total () -> Int]} { 1 } }
";
    assert_eq!(reports(identical_labels), [("written_shape_mismatch", 3)]);

    let repeat_one_of_two = "\
effect Emit[f] { emit(cb: f) -> Int }
trait Dual[a] { total fn run(x: a) -> Int ! {Emit[total () -> Int], Emit[() -> Int]} }
impl Dual[Int] { fn run(x: Int) -> Int ! {Emit[() -> Int], Emit[() -> Int]} { 1 } }
";
    assert_eq!(reports(repeat_one_of_two), [("written_shape_mismatch", 3)]);

    let nested_tuple = "\
effect Emit[f] { emit(cb: f) -> Int }
trait Dual[a] { total fn run(x: a) -> Int ! {Emit[(total () -> Int, Int)], Emit[(() -> Int, Int)]} }
impl Dual[Int] { fn run(x: Int) -> Int ! {Emit[(() -> Int, Int)], Emit[(total () -> Int, Int)]} { 1 } }
";
    assert_eq!(reports(nested_tuple), [("written_shape_mismatch", 3)]);

    let nested_row = "\
effect Emit[f] { emit(cb: f) -> Int }
effect Outer[f] { outer(cb: f) -> Int }
trait Wrap[a] { total fn run(x: a) -> Int ! {Outer[() -> Int ! {Emit[total () -> Int], Emit[() -> Int]}]} }
impl Wrap[Int] { fn run(x: Int) -> Int ! {Outer[() -> Int ! {Emit[total () -> Int], Emit[() -> Int]}]} { 1 } }
";
    assert_eq!(reports(nested_row), [("written_shape_mismatch", 4)]);

    // Two labels of one effect whose arguments differ in more than marks and
    // effect rows are distinct and accepted.
    let distinct_args = "\
effect Ask[t] { ask() -> t }
trait Both[a] { total fn run(x: a) -> Int ! {Ask[Int], Ask[Bool]} }
impl Both[Int] { fn run(x: Int) -> Int ! {Ask[Int], Ask[Bool]} { 1 } }
";
    let (_, s) = check_labels_off(distinct_args);
    assert!(s.is_accepted(), "{s:?}");
}

#[test]
fn impl_method_written_row_rejects_infer_row_arg_and_accepts_closed_under_open() {
    // A written `_` of row kind in a single-label impl method row reports
    // `written_shape_mismatch`.
    let infer_row_arg = "\
type Job[e] = Job(() -> Int ! e)
effect RunJob[j] { run_job(j: j) -> Int }
trait Single[a] { total fn run(x: a, j: Job[e]) -> Int ! {RunJob[Job[e]]} }
impl Single[Int] { fn run(x: Int, j: Job[e]) -> Int ! {RunJob[Job[_]]} { 1 } }
";
    assert_eq!(reports(infer_row_arg), [("written_shape_mismatch", 4)]);

    // A closed written row under an open trait row with matching labels is
    // accepted (and closed against loops).
    let closed_under_open = "\
effect E1 { op1() -> Int }
trait Open[a] { total fn run(x: a) -> Int ! {E1 | e} }
impl Open[Int] { fn run(x: Int) -> Int ! {E1} { op1() } }
";
    let (_, s) = check_labels_off(closed_under_open);
    assert!(s.is_accepted(), "{s:?}");
}

#[test]
fn impl_method_written_row_pairs_by_label_and_rejects_duplicate_written_targets() {
    // An impl method's written row may omit effects from its trait's closed or open row.
    let left_out_closed = "\
effect E1 { op1() -> Int }
effect E2 { op2() -> Int }
trait Both[a] { total fn run(x: a) -> Int ! {E1, E2} }
impl Both[Int] { fn run(x: Int) -> Int ! {E1} { op1() } }
";
    assert!(check_labels_off(left_out_closed).1.is_accepted());

    let left_out_open = "\
effect E1 { op1() -> Int }
effect E2 { op2() -> Int }
trait Both[a] { total fn run(x: a) -> Int ! {E1, E2 | e} }
impl Both[Int] { fn run(x: Int) -> Int ! {E1 | e} { op1() } }
";
    assert!(check_labels_off(left_out_open).1.is_accepted());

    // Effects written in another order pair by resolved effect and erased argument types.
    let reordered_names = "\
effect E1 { op1() -> Int }
effect E2 { op2() -> Int }
trait Both[a] { total fn run(x: a) -> Int ! {E1, E2} }
impl Both[Int] { fn run(x: Int) -> Int ! {E2, E1} { op1() + op2() } }
";
    assert!(check_labels_off(reordered_names).1.is_accepted());

    let reordered_same_name = "\
effect Call[f] { call(cb: f) -> Int }
trait Pair[a] { total fn run(x: a, y: b, z: c) -> Int ! {Call[total () -> b], Call[() -> c]} }
impl Pair[Int] { fn run(x: Int, y: b, z: c) -> Int ! {Call[() -> c], Call[total () -> b]} { call(fn() { y }) } }
";
    assert!(check_labels_off(reordered_same_name).1.is_accepted());

    // Naming one effect twice when the trait carries a single copy reports `written_shape_mismatch`.
    let repeated = "\
effect E1 { op1() -> Int }
trait Once[a] { total fn run(x: a) -> Int ! {E1} }
impl Once[Int] { fn run(x: Int) -> Int ! {E1, E1} { op1() } }
";
    assert_eq!(reports(repeated), [("written_shape_mismatch", 3)]);

    let repeated_dropping_other = "\
effect Call[f] { call(cb: f) -> Int }
trait Pair[a] { total fn run(x: a, y: b, z: c) -> Int ! {Call[() -> b], Call[() -> c]} }
impl Pair[Int] { fn run(x: Int, y: b, z: c) -> Int ! {Call[() -> b], Call[() -> b]} { call(fn() { y }) } }
";
    assert_eq!(reports(repeated_dropping_other), [("written_shape_mismatch", 3)]);
}

#[test]
fn impl_method_written_row_covers_reordering_omission_tails_and_marks() {
    // Reordered open rows, omitted labels in closed or open rows, empty rows,
    // closed rows under open trait rows, and row-variable-only rows pair by label.
    let reordered_open = "\
effect A { a() -> Int }
effect B { b() -> Int }
trait T[t] { total fn f(x: t) -> Int ! {A, B | e} }
impl T[Int] { fn f(x: Int) -> Int ! {B, A | e} { a() + b() + x } }
";
    assert!(check_labels_off(reordered_open).1.is_accepted());

    let fewer_closed_second = "\
effect A { a() -> Int }
effect B { b() -> Int }
trait T[t] { total fn f(x: t) -> Int ! {A, B} }
impl T[Int] { fn f(x: Int) -> Int ! {B} { b() + x } }
";
    assert!(check_labels_off(fewer_closed_second).1.is_accepted());

    let fewer_open_second = "\
effect A { a() -> Int }
effect B { b() -> Int }
trait T[t] { total fn f(x: t) -> Int ! {A, B | e} }
impl T[Int] { fn f(x: Int) -> Int ! {B | e} { b() + x } }
";
    assert!(check_labels_off(fewer_open_second).1.is_accepted());

    let empty_for_closed = "\
effect Log { log(s: String) -> Unit }
trait T[t] { total fn f(x: t) -> Int ! {Log} }
impl T[Int] { fn f(x: Int) -> Int ! {} { x } }
";
    assert!(check_labels_off(empty_for_closed).1.is_accepted());

    let empty_for_open_labeled = "\
effect Log { log(s: String) -> Unit }
trait T[t] { total fn f(x: t) -> Int ! {Log | e} }
impl T[Int] { fn f(x: Int) -> Int ! {} { x } }
";
    assert!(check_labels_off(empty_for_open_labeled).1.is_accepted());

    let empty_for_open_var = "\
trait T[t] { total fn f(x: t) -> Int ! e }
impl T[Int] { fn f(x: Int) -> Int ! {} { x } }
";
    assert!(check_labels_off(empty_for_open_var).1.is_accepted());

    let closed_fewer_for_open = "\
effect A { a() -> Int }
effect B { b() -> Int }
trait T[t] { total fn f(x: t) -> Int ! {A, B | e} }
impl T[Int] { fn f(x: Int) -> Int ! {B} { b() + x } }
";
    assert!(check_labels_off(closed_fewer_for_open).1.is_accepted());

    let var_alone_for_open_labeled = "\
effect Log { log(s: String) -> Unit }
trait T[t] { total fn f(x: t) -> Int ! {Log | e} }
impl T[Int] { fn f(x: Int) -> Int ! e { x } }
";
    assert!(check_labels_off(var_alone_for_open_labeled).1.is_accepted());

    let var_alone_for_var_alone = "\
trait T[t] { total fn f(x: t) -> Int ! e }
impl T[Int] { fn f(x: Int) -> Int ! e { x } }
";
    assert!(check_labels_off(var_alone_for_var_alone).1.is_accepted());

    // One parametric effect at distinct argument types pairs in any order or subset.
    let same_eff_reordered = "\
effect A[t] { a() -> t }
trait T[x] { total fn f(v: x) -> Int ! {A[Int], A[String]} }
impl T[Int] { fn f(v: Int) -> Int ! {A[String], A[Int]} { v } }
";
    assert!(check_labels_off(same_eff_reordered).1.is_accepted());

    let same_eff_fewer = "\
effect A[t] { a() -> t }
trait T[x] { total fn f(v: x) -> Int ! {A[Int], A[String]} }
impl T[Int] { fn f(v: Int) -> Int ! {A[String]} { v } }
";
    assert!(check_labels_off(same_eff_fewer).1.is_accepted());

    // A nested function type's row inside an impl row, or on an impl parameter or
    // return annotation, pairs its distinct labels regardless of order.
    let nested_fn_reordered = "\
effect A { a() -> Int }
effect B { b() -> Int }
effect Outer[f] { outer(cb: f) -> Int }
trait T[x] { total fn f(v: x) -> Int ! {Outer[() -> Int ! {A, B}]} }
impl T[Int] { fn f(v: Int) -> Int ! {Outer[() -> Int ! {B, A}]} { v } }
";
    assert!(check_labels_off(nested_fn_reordered).1.is_accepted());

    let param_fn_reordered = "\
effect A { a() -> Int }
effect B { b() -> Int }
trait T[x] { total fn f(v: x, g: () -> Int ! {A, B}) -> Int ! {A, B} }
impl T[Int] { fn f(v: Int, g: () -> Int ! {B, A}) -> Int ! {A, B} { g() } }
";
    assert!(check_labels_off(param_fn_reordered).1.is_accepted());

    let ret_fn_reordered = "\
effect A { a() -> Int }
effect B { b() -> Int }
trait T[x] { total fn f(v: x) -> () -> Int ! {A, B} }
impl T[Int] { fn f(v: Int) -> () -> Int ! {B, A} { fn() { a() + b() + v } } }
";
    assert!(check_labels_off(ret_fn_reordered).1.is_accepted());

    // A type placeholder `_` on an impl method's own row reports `written_shape_mismatch`.
    let infer_type_arg = "\
effect A[t] { a() -> t }
trait T[x] { total fn f(v: x) -> Int ! {A[Int]} }
impl T[Int] { fn f(v: Int) -> Int ! {A[_]} { v } }
";
    assert_eq!(reports(infer_type_arg), [("written_shape_mismatch", 3)]);

    // When a trait carries two labels of one effect with equal erased arguments,
    // writing one copy on the impl row is ambiguous while omitting both is clear.
    let twin_narrowed_one = "\
effect A[f] { a(cb: f) -> Int }
trait T[x] { total fn f(v: x) -> Int ! {A[total () -> Int], A[() -> Int]} }
impl T[Int] { fn f(v: Int) -> Int ! {A[total () -> Int]} { v } }
";
    assert_eq!(reports(twin_narrowed_one), [("written_shape_mismatch", 3)]);

    let twin_narrowed_empty = "\
effect A[f] { a(cb: f) -> Int }
trait T[x] { total fn f(v: x) -> Int ! {A[total () -> Int], A[() -> Int]} }
impl T[Int] { fn f(v: Int) -> Int ! {} { v } }
";
    assert!(check_labels_off(twin_narrowed_empty).1.is_accepted());

    // Marks written inside parametric labels land on the label they name under
    // reordering and omission, objecting when that label receives an unmarked
    // function and accepting when the other label does.
    let reordered_mark_other_ok = "\
effect A[f] { a(cb: f) -> Int }
effect B[f] { b(cb: f) -> Int }
trait T[x] { total fn f(v: x) -> Int ! {A[total () -> Int], B[() -> Int]} }
impl T[Int] {
  fn f(v: Int) -> Int ! {B[() -> Int], A[total () -> Int]} {
    let cb: () -> Int = fn() { v }
    b(cb)
  }
}
";
    assert!(check_labels_off(reordered_mark_other_ok).1.is_accepted());

    let reordered_mark_target_obj = "\
effect A[f] { a(cb: f) -> Int }
effect B[f] { b(cb: f) -> Int }
trait T[x] { total fn f(v: x) -> Int ! {A[total () -> Int], B[() -> Int]} }
impl T[Int] {
  fn f(v: Int) -> Int ! {B[() -> Int], A[total () -> Int]} {
    let cb: () -> Int = fn() { v }
    a(cb)
  }
}
";
    assert_objection(reordered_mark_target_obj, &["T.f"], Some(SeedKind::WrittenFn));

    let narrowed_mark_target_obj = "\
effect A[f] { a(cb: f) -> Int }
effect B[f] { b(cb: f) -> Int }
trait T[x] { total fn f(v: x) -> Int ! {A[total () -> Int], B[() -> Int]} }
impl T[Int] {
  fn f(v: Int) -> Int ! {B[total () -> Int]} {
    let cb: () -> Int = fn() { v }
    b(cb)
  }
}
";
    assert_objection(narrowed_mark_target_obj, &["T.f"], Some(SeedKind::WrittenFn));

    let narrowed_unmarked_ok = "\
effect A[f] { a(cb: f) -> Int }
effect B[f] { b(cb: f) -> Int }
trait T[x] { total fn f(v: x) -> Int ! {A[total () -> Int], B[() -> Int]} }
impl T[Int] {
  fn f(v: Int) -> Int ! {B[() -> Int]} {
    let cb: () -> Int = fn() { v }
    b(cb)
  }
}
";
    assert!(check_labels_off(narrowed_unmarked_ok).1.is_accepted());

    let single_total_ok = "\
effect A[f] { a(cb: f) -> Int }
trait T[x] { total fn f(v: x) -> Int ! {A[total () -> Int]} }
impl T[Int] { fn f(v: Int) -> Int ! {A[total () -> Int]} { a(fn() { v }) } }
";
    assert!(check_labels_off(single_total_ok).1.is_accepted());

    let single_total_obj = "\
effect A[f] { a(cb: f) -> Int }
trait T[x] { total fn f(v: x) -> Int ! {A[total () -> Int]} }
impl T[Int] {
  fn f(v: Int) -> Int ! {A[total () -> Int]} {
    let cb: () -> Int = fn() { v }
    a(cb)
  }
}
";
    assert_objection(single_total_obj, &["T.f"], Some(SeedKind::WrittenFn));
}

#[test]
fn equal_erased_twins_refused_on_impl_param_ret_and_accepted_on_single_decl_rows() {
    // On an impl method's parameter or return annotation, two copies of an
    // effect with equal erased arguments report `written_shape_mismatch` in
    // either order.
    let param_same_order = "\
effect A[f] { a(cb: f) -> Int }
trait T[x] { total fn f(v: x, g: () -> Int ! {A[total () -> Int], A[() -> Int]}) -> Int }
impl T[Int] { fn f(v: Int, g: () -> Int ! {A[total () -> Int], A[() -> Int]}) -> Int { v } }
";
    assert_eq!(reports(param_same_order), [("written_shape_mismatch", 3)]);

    let param_swapped = "\
effect A[f] { a(cb: f) -> Int }
trait T[x] { total fn f(v: x, g: () -> Int ! {A[total () -> Int], A[() -> Int]}) -> Int }
impl T[Int] { fn f(v: Int, g: () -> Int ! {A[() -> Int], A[total () -> Int]}) -> Int { v } }
";
    assert_eq!(reports(param_swapped), [("written_shape_mismatch", 3)]);

    let ret_same_order = "\
effect A[f] { a(cb: f) -> Int }
trait T[x] { total fn f(v: x) -> () -> Int ! {A[total () -> Int], A[() -> Int]} }
impl T[Int] { fn f(v: Int) -> () -> Int ! {A[total () -> Int], A[() -> Int]} { fn() { v } } }
";
    assert_eq!(reports(ret_same_order), [("written_shape_mismatch", 3)]);

    let ret_swapped = "\
effect A[f] { a(cb: f) -> Int }
trait T[x] { total fn f(v: x) -> () -> Int ! {A[total () -> Int], A[() -> Int]} }
impl T[Int] { fn f(v: Int) -> () -> Int ! {A[() -> Int], A[total () -> Int]} { fn() { v } } }
";
    assert_eq!(reports(ret_swapped), [("written_shape_mismatch", 3)]);

    // On a plain function, a `let` annotation, a trait default method, or a
    // `let` annotation inside an impl method's body, the settled row is built
    // from the written row itself, so equal-erased twins pair in written order.
    let plain_fn_twins = "\
effect A[f] { a(cb: f) -> Int }
total fn f() -> Int ! {A[total () -> Int], A[() -> Int]} { 1 }
";
    assert!(check_labels_off(plain_fn_twins).1.is_accepted());

    let let_ann_twins = "\
effect A[f] { a(cb: f) -> Int }
fn go() -> Int ! {A[total () -> Int], A[() -> Int]} {
  let g: () -> Int ! {A[total () -> Int], A[() -> Int]} = fn() { 1 }
  g()
}
";
    assert!(check_labels_off(let_ann_twins).1.is_accepted());

    let default_method_twins = "\
effect A[f] { a(cb: f) -> Int }
trait T[t] {
  total fn f(x: t) -> Int ! {A[total () -> Int], A[() -> Int]} { 1 }
}
";
    assert!(check_labels_off(default_method_twins).1.is_accepted());

    let impl_body_let_twins = "\
effect A[f] { a(cb: f) -> Int }
trait T[x] { total fn f(v: x) -> Int }
impl T[Int] {
  fn f(v: Int) -> Int {
    let g: () -> Int ! {A[total () -> Int], A[() -> Int]} = fn() { v }
    v
  }
}
";
    assert!(check_labels_off(impl_body_let_twins).1.is_accepted());
}

#[test]
fn impl_instanced_label_with_mark_reports_unsupported() {
    // An impl method's row with a marked argument in a named handler's label
    // reports `instanced_label_mark` in trait order, reordered, or narrowed.
    let same_order = "\
effect A[f] { a(cb: f) -> Int }
effect B { b() -> Int }
trait T[x] { total fn f(v: x) -> Int ! {A[total () -> Int]@s, B} }
impl T[Int] { fn f(v: Int) -> Int ! {A[total () -> Int]@s, B} { v } }
";
    assert_eq!(reports(same_order), [("instanced_label_mark", 4)]);

    let reordered = "\
effect A[f] { a(cb: f) -> Int }
effect B { b() -> Int }
trait T[x] { total fn f(v: x) -> Int ! {A[total () -> Int]@s, B} }
impl T[Int] { fn f(v: Int) -> Int ! {B, A[total () -> Int]@s} { v } }
";
    assert_eq!(reports(reordered), [("instanced_label_mark", 4)]);

    let narrowed = "\
effect A[f] { a(cb: f) -> Int }
effect B { b() -> Int }
trait T[x] { total fn f(v: x) -> Int ! {A[total () -> Int]@s, B} }
impl T[Int] { fn f(v: Int) -> Int ! {A[total () -> Int]@s} { v } }
";
    assert_eq!(reports(narrowed), [("instanced_label_mark", 4)]);

    let closed_row_mark = "\
effect A[f] { a(cb: f) -> Int }
effect B { b() -> Int }
trait T[x] { total fn f(v: x) -> Int ! {A[() -> Int ! {}]@s, B} }
impl T[Int] { fn f(v: Int) -> Int ! {B, A[() -> Int ! {}]@s} { v } }
";
    assert_eq!(reports(closed_row_mark), [("instanced_label_mark", 4)]);
}

#[test]
fn impl_instanced_label_with_nested_row_mark_reports_unsupported() {
    // A must-finish mark inside a nested row in an instanced label's argument
    // on an impl method reports `instanced_label_mark`.
    let nested_open_row_mark = "\
effect A[f] { a(cb: f) -> Int }
effect Outer[f] { outer(cb: f) -> Int }
trait T[x] { total fn f(v: x) -> Int ! {Outer[() -> Int ! {A[total () -> Int] | e}]@s} }
impl T[Int] { fn f(v: Int) -> Int ! {Outer[() -> Int ! {A[total () -> Int] | e}]@s} { v } }
";
    assert_eq!(reports(nested_open_row_mark), [("instanced_label_mark", 4)]);

    let nested_reordered_mark = "\
effect A[f] { a(cb: f) -> Int }
effect B { b() -> Int }
effect Outer[f] { outer(cb: f) -> Int }
trait T[x] { total fn f(v: x) -> Int ! {Outer[() -> Int ! {A[total () -> Int] | e}]@s, B} }
impl T[Int] { fn f(v: Int) -> Int ! {B, Outer[() -> Int ! {A[total () -> Int] | e}]@s} { v } }
";
    assert_eq!(reports(nested_reordered_mark), [("instanced_label_mark", 5)]);

    let nested_closed_twins = "\
effect A[f] { a(cb: f) -> Int }
effect Outer[f] { outer(cb: f) -> Int }
trait T[x] { total fn f(v: x) -> Int ! {Outer[() -> Int ! {A[total () -> Int], A[() -> Int]}]@s} }
impl T[Int] { fn f(v: Int) -> Int ! {Outer[() -> Int ! {A[total () -> Int], A[() -> Int]}]@s} { v } }
";
    assert_eq!(reports(nested_closed_twins), [("instanced_label_mark", 4)]);
}

#[test]
fn impl_instanced_label_without_mark_accepted_under_reordering_and_narrowing() {
    // An impl method's row with an instanced label carrying no must-finish mark
    // is accepted when reordered or narrowed.
    let fn_arg_reordered = "\
effect A[f] { a(cb: f) -> Int }
effect B { b() -> Int }
trait T[x] { total fn f(v: x) -> Int ! {A[() -> Int]@s, B} }
impl T[Int] { fn f(v: Int) -> Int ! {B, A[() -> Int]@s} { v } }
";
    assert!(check_labels_off(fn_arg_reordered).1.is_accepted());

    let fn_arg_narrowed = "\
effect A[f] { a(cb: f) -> Int }
effect B { b() -> Int }
trait T[x] { total fn f(v: x) -> Int ! {A[() -> Int]@s, B} }
impl T[Int] { fn f(v: Int) -> Int ! {A[() -> Int]@s} { v } }
";
    assert!(check_labels_off(fn_arg_narrowed).1.is_accepted());

    let plain_arg_reordered = "\
effect A[t] { a() -> t }
effect B { b() -> Int }
trait T[x] { total fn f(v: x) -> Int ! {A[Int]@s, B} }
impl T[Int] { fn f(v: Int) -> Int ! {B, A[Int]@s} { v } }
";
    assert!(check_labels_off(plain_arg_reordered).1.is_accepted());

    let plain_arg_narrowed = "\
effect A[t] { a() -> t }
effect B { b() -> Int }
trait T[x] { total fn f(v: x) -> Int ! {A[Int]@s, B} }
impl T[Int] { fn f(v: Int) -> Int ! {A[Int]@s} { v } }
";
    assert!(check_labels_off(plain_arg_narrowed).1.is_accepted());

    let open_fn_arg_reordered = "\
effect A[f] { a(cb: f) -> Int }
effect B { b() -> Int }
trait T[x] { total fn f(v: x) -> Int ! {A[() -> Int ! e]@s, B} }
impl T[Int] { fn f(v: Int) -> Int ! {B, A[() -> Int ! e]@s} { v } }
";
    assert!(check_labels_off(open_fn_arg_reordered).1.is_accepted());
}

#[test]
fn impl_param_and_ret_instanced_label_with_mark_reports_unsupported() {
    // An instanced label with a marked argument inside an impl method's
    // parameter or return function-type row reports `instanced_label_mark`.
    let param_mark = "\
effect A[f] { a(cb: f) -> Int }
trait T[x] { total fn f(v: x, g: () -> Int ! {A[total () -> Int]@s}) -> Int }
impl T[Int] { fn f(v: Int, g: () -> Int ! {A[total () -> Int]@s}) -> Int { v } }
";
    assert_eq!(reports(param_mark), [("instanced_label_mark", 3)]);

    let ret_mark = "\
effect A[f] { a(cb: f) -> Int }
trait T[x] { total fn f(v: x) -> () -> Int ! {A[total () -> Int]@s} }
impl T[Int] { fn f(v: Int) -> () -> Int ! {A[total () -> Int]@s} { fn() { v } } }
";
    assert_eq!(reports(ret_mark), [("instanced_label_mark", 3)]);
}

#[test]
fn single_decl_instanced_label_with_mark_accepted() {
    // On a plain function, a trait default method, or a `let` annotation inside
    // an impl method body, an instanced label is skipped without reporting.
    let plain_fn = "\
effect A[f] { a(cb: f) -> Int }
total fn f() -> Int ! {A[total () -> Int]@s} { 1 }
";
    assert!(check_labels_off(plain_fn).1.is_accepted());

    let trait_default = "\
effect A[f] { a(cb: f) -> Int }
trait T[t] {
  total fn f(x: t) -> Int ! {A[total () -> Int]@s} { 1 }
}
";
    assert!(check_labels_off(trait_default).1.is_accepted());

    let impl_body_let = "\
effect A[f] { a(cb: f) -> Int }
trait T[x] { total fn f(v: x) -> Int ! {A[() -> Int]@s} }
impl T[Int] {
  fn f(v: Int) -> Int ! {A[() -> Int]@s} {
    let g: () -> Int ! {A[total () -> Int]@s} = fn() { v }
    v
  }
}
";
    assert!(check_labels_off(impl_body_let).1.is_accepted());
}

#[test]
fn asserts_in_methods_and_tests_calling_program_impl_methods() {
    use ker::termination::judge::{CheckKind, OwnerKind};

    // An `assert` in an impl method that runs a loop objects as `<assert>`
    // enclosed in the method.
    let assert_in_impl = "\
fn spin() -> Int { while false {}; 1 }
trait Run[a] { fn run(x: a) -> Int }
impl Run[Int] { fn run(x) { assert spin() == 1; x } }
";
    let (_, s) = check_labels_off(assert_in_impl);
    assert!(s.unsupported.is_empty(), "{s:?}");
    assert_eq!(s.objections.len(), 1, "{s:?}");
    assert_eq!(s.objections[0].owner_name(), "<assert>");
    assert_eq!(
        s.objections[0].owner,
        OwnerKind::Check {
            kind: CheckKind::Assert,
            enclosing: Some(Box::new(OwnerKind::method("Run", "run"))),
        }
    );
    assert_eq!(s.objections[0].seed.kind, SeedKind::While);

    // An `assert` in a trait default body that runs a loop objects as `<assert>`
    // enclosed in the default method.
    let assert_in_default = "\
fn spin() -> Int { while false {}; 1 }
trait Dflt[a] {
  fn basis(x: a) -> Int
  fn twice(x: a) -> Int { assert spin() == 1; basis(x) }
}
";
    let (_, s) = check_labels_off(assert_in_default);
    assert!(s.unsupported.is_empty(), "{s:?}");
    assert_eq!(s.objections.len(), 1, "{s:?}");
    assert_eq!(s.objections[0].owner_name(), "<assert>");
    assert_eq!(
        s.objections[0].owner,
        OwnerKind::Check {
            kind: CheckKind::Assert,
            enclosing: Some(Box::new(OwnerKind::method("Dflt", "twice"))),
        }
    );
    assert_eq!(s.objections[0].seed.kind, SeedKind::While);

    // A `test` calling a looping impl of a `total` trait method produces one
    // objection naming the method, without naming the test.
    let test_calls_total_impl = "\
fn spin() -> Int { while false {}; 1 }
trait Run[a] { total fn run(x: a) -> Int }
impl Run[Int] { fn run(x) { spin() } }
test \"calls total impl method\" { let _ = run(1) }
";
    let (_, s) = check_labels_off(test_calls_total_impl);
    assert!(s.unsupported.is_empty(), "{s:?}");
    assert_eq!(s.objections.len(), 1, "{s:?}");
    assert_eq!(s.objections[0].owner_name(), "Run.run");
    assert_eq!(s.objections[0].owner, OwnerKind::method("Run", "run"));
    assert_eq!(s.objections[0].seed.kind, SeedKind::While);
}

#[test]
fn bound_goal_limit_stops_goal_meeting_and_unseen_impl_search() {
    use std::collections::HashMap;
    use ker::span::Span;
    use ker::termination::goals::{meet_goals, Goal, GoalState};
    use ker::termination::graph::Graph;
    use ker::termination::qty::{qualify_ty, QTy, QualCtx};
    use ker::types::{Ty, TyCon};

    let src = "\
type A[x] = A(x)
type B[x] = B(x)
trait Run[a] { total fn run(x: a) -> Int }
impl Run[total () -> Int] { fn run(f) { f() } }
impl Run[A[x]] where Run[x] { fn run(v) { let A(y) = v; run(y) } }
impl Run[B[x]] where Run[x] { fn run(v) { let B(y) = v; run(y) } }
type T = T(A[B[Int]])
impl Show[A[x]] where Show[x] { fn show(v) { let A(y) = v; show(y) } }
impl Show[B[x]] where Show[x] { fn show(v) { let B(y) = v; show(y) } }
fn main() -> Int { 0 }
";
    let (checked, _) = check_labels_off(src);
    let (r, t) = (&checked.resolved, &checked.typed);
    let run_tr = r.traits.iter().find(|tr| tr.name == "Run").unwrap().id;
    let show_tr = r.trait_named("Show").unwrap();
    let a_tid = r.types.iter().find(|ti| ti.name == "A").unwrap().id;
    let b_tid = r.types.iter().find(|ti| ti.name == "B").unwrap().id;
    let t_tid = r.types.iter().find(|ti| ti.name == "T").unwrap().id;

    let fn_ty = Ty::Fn(vec![], Box::new(Ty::int()), Box::new(Ty::RowEmpty));
    let nested_ty = Ty::Con(TyCon::Adt(a_tid), vec![Ty::Con(TyCon::Adt(b_tid), vec![fn_ty])]);
    let mut g = Graph::new();
    let sink = g.fresh();
    let empty_gen = HashMap::new();
    let source = r.modules[r.entry_module()].source;
    let mut ctx = QualCtx {
        r,
        t,
        gen_map: &empty_gen,
        must_finish: sink,
        source,
        span: Span::DUMMY,
        line: 1,
        decl_args: None,
        from_two_decls: false,
    };
    let nested_qty: QTy = qualify_ty(&nested_ty, None, &mut ctx, &mut g).unwrap();
    let mut state = GoalState::with_limit(r, t, 2);
    let goal = Goal {
        tr: run_tr,
        ty: nested_ty,
        at: nested_qty,
        assoc: Vec::new(),
        written_carries: false,
    };
    let err = meet_goals(vec![goal], sink, &[], None, &ctx, &mut state, &mut g).unwrap_err();
    assert_eq!(err.kind, "bound_goal_limit");

    let t_ty = Ty::Con(TyCon::Adt(t_tid), vec![]);
    let err_e = state.may_run_marked(r, t, show_tr, &t_ty).unwrap_err();
    assert_eq!(err_e, "bound_goal_limit");
}

#[test]
fn derived_goals_across_type_var_ring_stay_within_unit_and_byte_bounds() {
    let ring = |n: usize| {
        let mut src = String::from(
            "type Boxed[t] = Boxed(t)\n\
             impl Show[Boxed[total () -> Int]] { fn show(x) { let Boxed(f) = x; \"{f()}\" } }\n",
        );
        for i in 0..n {
            let next = (i + 1) % n;
            src.push_str(&format!(
                "type Ring{i}[a, b] = End{i} | Link{i}(Boxed[a], b, Ring{next}[a, b])\n\
                 total fn show_ring{i}(x: Ring{i}[total () -> Int, b]) -> String where Show[b] {{ show(x) }}\n"
            ));
        }
        src
    };

    let run = |n: usize| {
        let src = ring(n);
        let front = driver::load("test.ker", &src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "{}", checked.render());
        let (res, budget) =
            termination::check_with_units(&checked.resolved, &checked.typed, &checked.sources, true);
        assert!(res.is_accepted(), "expected ring({n}) accepted, got {res:?}");
        (budget.used, budget.requested)
    };

    let (units_20, req_20) = run(20);
    let (units_40, req_40) = run(40);
    assert!(units_20 > 0 && req_20 > 0);
    // `n` functions each walk an `n`-type ring (`O(n^2)` total, ~4x when `n` doubles).
    assert!(
        units_40 <= units_20 * 5,
        "ring units grew past quadratic: n=20 -> {units_20}, n=40 -> {units_40}"
    );
    assert!(
        req_40 <= req_20 * 5,
        "ring requested bytes grew past quadratic: n=20 -> {req_20}, n=40 -> {req_40}"
    );
}

#[test]
fn derived_instances_over_inner_impl_bound_var_tensor_recursive_and_display() {
    // Derived instance over a type containing a hand-written impl with a marked head.
    let inner_impl_ok = "\
type Boxed[a] = Boxed(a)
impl Show[Boxed[total () -> Int]] { fn show(x) { let Boxed(f) = x; \"{f()}\" } }
type Holder[a] = Holder(Boxed[a])
total fn ok_fn() -> Int { 1 }
total fn show_holder() -> String { show(Holder(Boxed(ok_fn))) }
";
    let (_, s) = check_labels_off(inner_impl_ok);
    assert!(s.is_accepted(), "expected inner impl accepted, got {s:?}");

    let inner_impl_bad = "\
type Boxed[a] = Boxed(a)
impl Show[Boxed[total () -> Int]] { fn show(x) { let Boxed(f) = x; \"{f()}\" } }
type Holder[a] = Holder(Boxed[a])
fn may_spin() -> Int { while false {}; 1 }
total fn show_holder() -> String { show(Holder(Boxed(may_spin))) }
";
    assert_objection(inner_impl_bad, &["show_holder"], Some(SeedKind::While));

    // Derived instance over a type variable with a trait bound.
    let bound_var = "\
type Boxed[a] = Boxed(a)
impl Show[Boxed[total () -> Int]] { fn show(x) { let Boxed(f) = x; \"{f()}\" } }
type Pair[a, b] = Pair(Boxed[a], b)
total fn show_pair(x: Pair[total () -> Int, b]) -> String where Show[b] { show(x) }
";
    let (_, s) = check_labels_off(bound_var);
    assert!(s.is_accepted(), "expected bounded type variable accepted, got {s:?}");

    // Derived instance over a `Tensor` carrying a hand-written impl on its element.
    let tensor_ok = "\
type Boxed[a] = Boxed(a)
impl Show[Boxed[total () -> Int]] { fn show(x) { let Boxed(f) = x; \"{f()}\" } }
total fn show_tensor(x: Tensor[Boxed[total () -> Int], Fin[2]]) -> String { show(x) }
";
    let (_, s) = check_labels_off(tensor_ok);
    assert!(s.is_accepted(), "expected tensor accepted, got {s:?}");

    let tensor_bad = "\
type Boxed[a] = Boxed(a)
impl Show[Boxed[total () -> Int]] { fn show(x) { let Boxed(f) = x; \"{f()}\" } }
total fn show_tensor(x: Tensor[Boxed[() -> Int], Fin[2]]) -> String { show(x) }
";
    assert_objection(tensor_bad, &["show_tensor"], Some(SeedKind::WrittenFn));

    // Derived instance over a recursive data type carrying a hand-written impl.
    let recursive_ok = "\
type Boxed[a] = Boxed(a)
impl Show[Boxed[total () -> Int]] { fn show(x) { let Boxed(f) = x; \"{f()}\" } }
type Chain[a] = Nil | Cons(Boxed[a], Chain[a])
total fn show_chain(x: Chain[total () -> Int]) -> String { show(x) }
";
    let (_, s) = check_labels_off(recursive_ok);
    assert!(s.is_accepted(), "expected recursive type accepted, got {s:?}");

    let recursive_bad = "\
type Boxed[a] = Boxed(a)
impl Show[Boxed[total () -> Int]] { fn show(x) { let Boxed(f) = x; \"{f()}\" } }
type Chain[a] = Nil | Cons(Boxed[a], Chain[a])
total fn show_chain(x: Chain[() -> Int]) -> String { show(x) }
";
    assert_objection(recursive_bad, &["show_chain"], Some(SeedKind::WrittenFn));

    // Derived `Display` showing parts with a hand-written `Show` impl.
    let display_show_ok = "\
type Boxed[a] = Boxed(a)
impl Show[Boxed[total () -> Int]] { fn show(x) { let Boxed(f) = x; \"{f()}\" } }
type Wrap[a] = Wrap(Boxed[a])
total fn display_wrap(x: Wrap[total () -> Int]) -> String { \"{x}\" }
";
    let (_, s) = check_labels_off(display_show_ok);
    assert!(s.is_accepted(), "expected Display via Show accepted, got {s:?}");

    let display_show_bad = "\
type Boxed[a] = Boxed(a)
impl Show[Boxed[total () -> Int]] { fn show(x) { let Boxed(f) = x; \"{f()}\" } }
type Wrap[a] = Wrap(Boxed[a])
total fn display_wrap(x: Wrap[() -> Int]) -> String { \"{x}\" }
";
    assert_objection(display_show_bad, &["display_wrap"], Some(SeedKind::WrittenFn));
}

#[test]
fn unseen_impl_cache_shares_entries_across_type_variables() {
    let make = |ring_n: usize, fn_count: usize| {
        let mut src = String::from(
            "type Boxed[t] = Boxed(t)\n\
             impl Show[Boxed[total () -> Int]] { fn show(x) { let Boxed(f) = x; \"{f()}\" } }\n",
        );
        for i in 0..ring_n {
            let next = (i + 1) % ring_n;
            src.push_str(&format!(
                "type Node{i}[t] = End{i} | Link{i}(t, Node{next}[t])\n"
            ));
        }
        for j in 0..fn_count {
            src.push_str(&format!(
                "total fn show_node{j}(x: Node0[t]) -> String where Show[t] {{ show(x) }}\n"
            ));
        }
        src
    };
    let units = |fn_count: usize| {
        let src = make(20, fn_count);
        let front = driver::load("test.ker", &src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "{}", checked.render());
        let (res, run) =
            termination::check_with_units(&checked.resolved, &checked.typed, &checked.sources, true);
        assert!(res.is_accepted(), "expected accepted for fn_count={fn_count}, got {res:?}");
        run.used
    };

    let used_1 = units(1);
    let used_30 = units(30);
    let extra_per_fn = (used_30 - used_1) / 29;
    assert!(
        extra_per_fn < 20,
        "expected cached unseen-impl lookup per function (<20 units/fn), got {extra_per_fn} \
         (used_1={used_1}, used_30={used_30})"
    );
}

#[test]
fn unseen_impl_search_charges_derived_payload_walk_to_budget() {
    use ker::termination::graph::Budget;
    use ker::termination::Unsupported;

    let make = |ring_n: usize| {
        let mut src = String::from(
            "type Boxed[t] = Boxed(t)\n\
             impl Show[Boxed[total () -> Int]] { fn show(x) { let Boxed(f) = x; \"{f()}\" } }\n",
        );
        for i in 0..ring_n {
            let next = (i + 1) % ring_n;
            src.push_str(&format!(
                "type Plain{i} = PEnd{i} | PLink{i}(Int, Plain{next})\n"
            ));
        }
        src.push_str("total fn show_plain(x: Plain0) -> String { show(x) }\n");
        src
    };
    let run = |ring_n: usize| {
        let src = make(ring_n);
        let front = driver::load("test.ker", &src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "{}", checked.render());
        let (res, budget) =
            termination::check_with_units(&checked.resolved, &checked.typed, &checked.sources, true);
        assert!(res.is_accepted(), "expected accepted for ring_n={ring_n}, got {res:?}");
        (checked, budget.used)
    };

    let (_, used_5) = run(5);
    let (checked_40, used_40) = run(40);
    assert!(
        used_40 >= used_5 + 35,
        "expected derived payload walk to charge each visited node (used_5={used_5}, used_40={used_40})"
    );

    let tight = termination::check_with_budget(
        &checked_40.resolved,
        &checked_40.typed,
        &checked_40.sources,
        true,
        Budget::new(used_5 + 10),
    );
    assert_eq!(tight.unsupported, vec![Unsupported::new("too_large", 1)]);
    assert!(tight.objections.is_empty());
}

#[test]
fn inferred_scheme_bounds_are_met_in_canonical_order() {
    // Two mutually recursive functions whose inferred bounds come from two
    // different traits are met in canonical order regardless of definition order.
    let header = "\
type W[t] = W(t)
impl Show[W[() -> Int]] { fn show(x) { \"w\" } }
type Nest[a] = NLeaf(a) | NStep(Nest[(a, a)])
trait Alpha[a] { total fn alpha(x: a) -> Int }
trait Beta[a] { total fn beta(x: a) -> Int }
trait BetaStep[a] { total fn beta_step(x: a) -> Int }
impl Alpha[a] where Show[a] { fn alpha(x) { 1 } }
impl BetaStep[a] where Show[a] { fn beta_step(x) { 1 } }
impl Beta[a] where BetaStep[a] { fn beta(x) { beta_step(x) } }
";
    let fn_f = "fn f(x, n: Int) -> Int { if n <= 0 { alpha(x) } else { g(x, n - 1) } }\n";
    let fn_g = "fn g(x, n: Int) -> Int { if n <= 0 { beta(x) } else { f(x, n - 1) } }\n";
    let caller = "fn call_both() -> Int { f(NLeaf(W(fn() { 1 })), 1) }\n";

    let run = |src: &str| {
        let front = driver::load("test.ker", src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "{}", checked.render());
        let (res, budget) =
            termination::check_with_units(&checked.resolved, &checked.typed, &checked.sources, true);
        let kinds: Vec<_> = res.unsupported.iter().map(|u| (u.kind, u.line)).collect();
        (kinds, budget.used)
    };

    let fg = format!("{header}{fn_f}{fn_g}{caller}");
    let gf = format!("{header}{fn_g}{fn_f}{caller}");
    let (kinds_fg, units_fg) = run(&fg);
    let (kinds_gf, units_gf) = run(&gf);
    assert_eq!(kinds_fg, vec![("derived_fn_instance", 12)]);
    assert_eq!(kinds_fg, kinds_gf);
    assert_eq!(units_fg, units_gf);
}

#[test]
fn inferred_assoc_output_bounds_are_met_in_canonical_order() {
    // Associated-type output variables that appear only in scheme predicates
    // are numbered from their equations before sorting, so same-trait bounds on
    // two distinct outputs are met in canonical order regardless of definition order.
    let header = "\
trait Maker[a] {
  type Made
  total fn make(x: a) -> Made
}
trait StepTwo[a] { total fn step_two(x: a) -> Int }
type Wrap[t] = Wrap(t)
impl Show[Wrap[total () -> Int]] { fn show(x) { \"w\" } }
type Nest[a] = NLeaf(a) | NStep(Nest[(a, a)])
type StepOne[t] = StepOne(t)
impl StepTwo[a] where Show[a] { fn step_two(x) { 1 } }
impl Show[StepOne[a]] where StepTwo[a] { fn show(x) { \"s\" } }
type TagA = TagA(Int)
type TagB = TagB(Int)
impl Maker[TagA] {
  type Made = StepOne[Nest[Wrap[total () -> Int]]]
  fn make(x) { StepOne(NLeaf(Wrap(fn() { 1 }))) }
}
impl Maker[TagB] {
  type Made = Nest[Wrap[total () -> Int]]
  fn make(x) { NLeaf(Wrap(fn() { 1 })) }
}
";
    let fn_p = "fn p(x, y, n: Int) -> String { if n <= 0 { show(make(x)) } else { q(x, y, n - 1) } }\n";
    let fn_q = "fn q(x, y, n: Int) -> String { if n <= 0 { show(make(y)) } else { p(x, y, n - 1) } }\n";
    let caller = "fn run_pair() -> String { p(TagA(1), TagB(1), 1) }\n";

    let run = |src: &str| {
        let front = driver::load("test.ker", src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "{}", checked.render());
        let (res, budget) =
            termination::check_with_units(&checked.resolved, &checked.typed, &checked.sources, true);
        let kinds: Vec<_> = res.unsupported.iter().map(|u| (u.kind, u.line)).collect();
        (kinds, budget.used)
    };

    let pq = format!("{header}{fn_p}{fn_q}{caller}");
    let qp = format!("{header}{fn_q}{fn_p}{caller}");
    let (kinds_pq, units_pq) = run(&pq);
    let (kinds_qp, units_qp) = run(&qp);
    assert_eq!(kinds_pq, vec![("derived_fn_instance", 24)]);
    assert_eq!(kinds_pq, kinds_qp);
    assert_eq!(units_pq, units_qp);

    // Two-step chain (output of an output): `x`'s two-step output is numbered
    // before `y`'s regardless of definition order.
    let chain_header = "\
trait Maker[a] {
  type Made
  total fn make(x: a) -> Made
}
trait StepTwo[a] { total fn step_two(x: a) -> Int }
type Wrap[t] = Wrap(t)
impl Show[Wrap[total () -> Int]] { fn show(x) { \"w\" } }
type Nest[a] = NLeaf(a) | NStep(Nest[(a, a)])
type StepOne[t] = StepOne(t)
impl StepTwo[a] where Show[a] { fn step_two(x) { 1 } }
impl Show[StepOne[a]] where StepTwo[a] { fn show(x) { \"s\" } }
type TagA = TagA(Int)
type TagB = TagB(Int)
type MidA = MidA(Int)
type MidB = MidB(Int)
impl Maker[TagA] {
  type Made = MidA
  fn make(x) { MidA(1) }
}
impl Maker[MidA] {
  type Made = StepOne[Nest[Wrap[total () -> Int]]]
  fn make(x) { StepOne(NLeaf(Wrap(fn() { 1 }))) }
}
impl Maker[TagB] {
  type Made = MidB
  fn make(x) { MidB(1) }
}
impl Maker[MidB] {
  type Made = Nest[Wrap[total () -> Int]]
  fn make(x) { NLeaf(Wrap(fn() { 1 })) }
}
";
    let chain_p =
        "fn p(x, y, n: Int) -> String { if n <= 0 { show(make(make(x))) } else { q(x, y, n - 1) } }\n";
    let chain_q =
        "fn q(x, y, n: Int) -> String { if n <= 0 { show(make(make(y))) } else { p(x, y, n - 1) } }\n";
    let chain_pq = format!("{chain_header}{chain_p}{chain_q}{caller}");
    let chain_qp = format!("{chain_header}{chain_q}{chain_p}{caller}");
    let (ckinds_pq, cunits_pq) = run(&chain_pq);
    let (ckinds_qp, cunits_qp) = run(&chain_qp);
    assert_eq!(ckinds_pq, vec![("derived_fn_instance", 34)]);
    assert_eq!(ckinds_pq, ckinds_qp);
    assert_eq!(cunits_pq, cunits_qp);
}

#[test]
fn allocation_budget_small_limit_returns_only_too_large_at_line_one() {
    use ker::termination::graph::Budget;
    use ker::termination::Unsupported;

    let run = |src: &str, limit: u64| {
        let front = driver::load("test.ker", src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "{}", checked.render());
        let budget = Budget::new(limit);
        termination::check_with_budget(&checked.resolved, &checked.typed, &checked.sources, true, budget)
    };
    let units_of = |src: &str| {
        let front = driver::load("test.ker", src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "{}", checked.render());
        let (res, run_b) =
            termination::check_with_units(&checked.resolved, &checked.typed, &checked.sources, true);
        (res, run_b.used)
    };

    // Program that would get an objection: stop after `a` records its objection so
    // the objection must be dropped when `b` exhausts the budget.
    let (_, a_units) = units_of("total fn a() -> Int { while false {}; 1 }\n");
    let obj_src = "total fn a() -> Int { while false {}; 1 }\nfn b() -> Int { 1 }\n";
    let (obj_full, _) = units_of(obj_src);
    assert_eq!(obj_full.objections.len(), 1);
    let obj_stop = run(obj_src, a_units + 1);
    assert!(obj_stop.objections.is_empty(), "expected no objection on too_large: {obj_stop:?}");
    assert_eq!(obj_stop.unsupported, vec![Unsupported::new("too_large", 1)]);

    // Program that would be accepted.
    let ok_src = "fn f(x: Int) -> Int { x + 1 }\n";
    let ok_stop = run(ok_src, 1);
    assert!(ok_stop.objections.is_empty());
    assert_eq!(ok_stop.unsupported, vec![Unsupported::new("too_large", 1)]);

    // Program that records another report (`total_fn_type_open_row`) before exhausting the budget.
    let rep_src = "\
fn f(x: () -> Int ! {Stdout | e}) -> Int {
    let a: total () -> Int ! {Stdout | e} = x;
    let g = fn(y: Int) { y };
    g(1)
}
";
    let (rep_full, _) = units_of(rep_src);
    assert!(rep_full.unsupported.iter().any(|u| u.kind == "total_fn_type_open_row"), "{rep_full:?}");
    for lim in [1, 3] {
        let rep_stop = run(rep_src, lim);
        assert!(rep_stop.objections.is_empty());
        assert_eq!(rep_stop.unsupported, vec![Unsupported::new("too_large", 1)]);
    }
}

#[test]
fn allocation_budget_exact_boundary_and_type_nodes_scaling() {
    use ker::termination::graph::Budget;
    use ker::termination::{typed_type_nodes, unit_limit, Unsupported};

    let load = |src: &str| {
        let front = driver::load("test.ker", src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "{}", checked.render());
        checked
    };

    for (src, expect_accepted) in [
        ("fn id(f: () -> Int) -> () -> Int { f }\nfn run() -> Int { let g = id(fn() { 1 }); g() }\n", true),
        ("total fn bad() -> Int { while false {}; 1 }\n", false),
    ] {
        let checked = load(src);
        let (full, run_b) =
            termination::check_with_units(&checked.resolved, &checked.typed, &checked.sources, true);
        let used = run_b.used;
        assert!(used > 0);
        assert_eq!(run_b.type_nodes, typed_type_nodes(&checked.typed));
        assert_eq!(run_b.limit, unit_limit(run_b.type_nodes));
        assert_eq!(full.is_accepted(), expect_accepted);

        let exact = termination::check_with_budget(
            &checked.resolved,
            &checked.typed,
            &checked.sources,
            true,
            Budget::new(used),
        );
        assert_eq!(exact.is_accepted(), expect_accepted);
        assert_eq!(exact.objections.len(), full.objections.len());
        assert!(exact.unsupported.is_empty());

        let under = termination::check_with_budget(
            &checked.resolved,
            &checked.typed,
            &checked.sources,
            true,
            Budget::new(used - 1),
        );
        assert!(under.objections.is_empty());
        assert_eq!(under.unsupported, vec![Unsupported::new("too_large", 1)]);
    }

    // Comments do not change `typed_type_nodes` or the limit, while adding typed
    // definitions increases both. Reordering definitions leaves `typed_type_nodes` unchanged.
    let plain_src = "fn id(f: () -> Int) -> () -> Int { f }\nfn run() -> Int { id(fn() { 1 })() }\n";
    let padded_src = format!("{plain_src}// {}\n", "x".repeat(2048));
    let swapped_src = "fn run() -> Int { id(fn() { 1 })() }\nfn id(f: () -> Int) -> () -> Int { f }\n";
    let larger_src = format!(
        "{plain_src}fn more(x: (Int, Bool, String)) -> (Int, Bool, String) {{ x }}\n"
    );
    let plain = load(plain_src);
    let padded = load(&padded_src);
    let swapped = load(swapped_src);
    let larger = load(&larger_src);
    let t_plain = typed_type_nodes(&plain.typed);
    let t_padded = typed_type_nodes(&padded.typed);
    let t_swapped = typed_type_nodes(&swapped.typed);
    let t_larger = typed_type_nodes(&larger.typed);
    assert_eq!(t_plain, t_padded);
    assert_eq!(t_plain, t_swapped);
    assert!(t_larger > t_plain);
    assert!(unit_limit(t_larger) > unit_limit(t_plain));
    let (_, b_plain) =
        termination::check_with_units(&plain.resolved, &plain.typed, &plain.sources, true);
    let (_, b_padded) =
        termination::check_with_units(&padded.resolved, &padded.typed, &padded.sources, true);
    assert_eq!(b_plain, b_padded);
}

#[test]
fn typed_type_nodes_counts_written_where_clauses() {
    use ker::termination::typed_type_nodes;

    let load = |src: &str| {
        let front = driver::load("where_nodes.ker", src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "{}", checked.render());
        checked
    };

    // A concrete `where` bound on a monomorphic function is discharged rather than
    // stored in `Scheme::bounds`/`preds`, so only `t.written_where` records its nodes.
    let without = "\
trait Boxed[a] {
  type Out
  fn boxed(x: a) -> Int
}
impl Boxed[Int] {
  type Out = (Int, Int, Int)
  fn boxed(x) { 1 }
}
fn use_one() -> Int { 1 }
";
    let with_where = "\
trait Boxed[a] {
  type Out
  fn boxed(x: a) -> Int
}
impl Boxed[Int] {
  type Out = (Int, Int, Int)
  fn boxed(x) { 1 }
}
fn use_one() -> Int where Boxed[Int, Out = (Int, Int, Int)] { 1 }
";
    let c_without = load(without);
    let mut c_with = load(with_where);
    let t_without = typed_type_nodes(&c_without.typed);
    let t_with = typed_type_nodes(&c_with.typed);
    // `Scheme` adds `Int` + `AssocEq(Int, (Int, Int, Int))` (6 nodes) and
    // `t.written_where` adds `Int` + `(Int, Int, Int)` (5 nodes) = 11 nodes.
    assert_eq!(
        t_with - t_without,
        11,
        "expected scheme (6) + written_where (5) nodes: without={t_without}, with={t_with}"
    );
    assert!(!c_with.typed.written_where.is_empty());
    c_with.typed.written_where.clear();
    let t_cleared = typed_type_nodes(&c_with.typed);
    assert!(
        t_with > t_cleared,
        "expected written_where to contribute nodes: with={t_with}, cleared={t_cleared}"
    );
}

#[test]
fn allocation_budget_charges_nodes_edges_and_queued_goals() {
    use std::collections::HashMap;
    use ker::span::Span;
    use ker::termination::goals::{goal_proved_in_scope, meet_goals, Goal, GoalState, ScopeBounds};
    use ker::termination::graph::{Budget, EdgeWhy, Graph, QId};
    use ker::termination::qty::{QTy, QualCtx};
    use ker::termination::Unsupported;
    use ker::types::Ty;

    let units_of = |src: &str| {
        let front = driver::load("test.ker", src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "{}", checked.render());
        let (res, run_b) =
            termination::check_with_units(&checked.resolved, &checked.typed, &checked.sources, true);
        (checked, res, run_b.used)
    };

    // Nodes: a plain function allocates only its sink and own nodes (no edges, no goals).
    let (plain_c, plain_res, plain_u) = units_of("fn plain() -> Int { 1 }\n");
    assert!(plain_res.is_accepted() && plain_u == 2, "got {plain_u}");
    let stop_node = termination::check_with_budget(
        &plain_c.resolved,
        &plain_c.typed,
        &plain_c.sources,
        true,
        Budget::new(1),
    );
    assert_eq!(stop_node.unsupported, vec![Unsupported::new("too_large", 1)]);

    // Edges: a closed `total fn` adds one edge (`own -> sink`) and one forward
    // search edge walk over the plain function; every edge request (new or
    // duplicate) charges one unit flat.
    let (_, closed_res, closed_u) = units_of("total fn closed() -> Int { 1 }\n");
    assert!(closed_res.is_accepted() && closed_u == plain_u + 2, "plain={plain_u} closed={closed_u}");
    let mut g = Graph::with_budget(Budget::new(4));
    let (a, b) = (g.fresh(), g.fresh());
    assert!(g.edge(a, b, EdgeWhy::Call(Span::DUMMY)));
    assert!(!g.edge(a, b, EdgeWhy::Call(Span::DUMMY)));
    assert!(!g.over_limit());
    assert!(!g.edge(b, a, EdgeWhy::Call(Span::DUMMY)));
    assert!(g.over_limit() && g.edge_count() == 1);

    // Queued goals: `meet_goals`, `search_marked_impls`, and `goal_proved_in_scope`
    // each charge one unit per popped goal.
    let goal_src = "\
trait Tag[a] { fn tag(x: a) -> Int }
impl Tag[() -> Int] { fn tag(f) { 1 } }
impl Tag[Int] { fn tag(x) { x } }
fn main() -> Int { 0 }
";
    let (gc, _, _) = units_of(goal_src);
    let (r, t) = (&gc.resolved, &gc.typed);
    let tag_tr = r.traits.iter().find(|tr| tr.name == "Tag").unwrap().id;
    let mut g0 = Graph::with_budget(Budget::new(0));
    let empty_gen = HashMap::new();
    let ctx = QualCtx {
        r,
        t,
        gen_map: &empty_gen,
        must_finish: QId::FINISHES,
        source: r.modules[r.entry_module()].source,
        span: Span::DUMMY,
        line: 1,
        decl_args: None,
        from_two_decls: false,
    };
    let mut state = GoalState::new(r, t);
    let goal = Goal {
        tr: tag_tr,
        ty: Ty::int(),
        at: QTy::Plain,
        assoc: Vec::new(),
        written_carries: false,
    };
    let err = meet_goals(vec![goal], QId::FINISHES, &[], None, &ctx, &mut state, &mut g0).unwrap_err();
    assert_eq!(err.kind, "too_large");

    let mut state2 = GoalState::with_budget(r, t, Budget::new(0));
    let err2 = state2.may_run_marked(r, t, tag_tr, &Ty::int()).unwrap_err();
    assert_eq!(err2, "too_large");

    let scope_b = Budget::new(0);
    assert!(!goal_proved_in_scope(r, t, tag_tr, &Ty::int(), &ScopeBounds::default(), &scope_b));
    assert!(scope_b.over_limit());

    // End-to-end check that `goal_proved_in_scope` charges the pass budget on
    // `assert d1 == d2` for a polymorphic `Dict` key chain.
    let mut ord_src = String::from(
        "struct K0[a] { v: a }\nimpl Ord[K0[a]] where Ord[a] { fn cmp(p, q) { Equal } }\n",
    );
    let depth = 12usize;
    for i in 1..=depth {
        ord_src.push_str(&format!(
            "struct K{i}[a] {{ v: K{}[a] }}\nimpl Ord[K{i}[a]] where Ord[K{}[a]] {{ fn cmp(p, q) {{ Equal }} }}\n",
            i - 1,
            i - 1
        ));
    }
    let ord_base = format!(
        "{ord_src}fn eq_check(d1: Dict[K{depth}[a], Int], d2: Dict[K{depth}[a], Int]) -> Int where Eq[a], Ord[a] {{ 0 }}\n"
    );
    let ord_assert = format!(
        "{ord_src}fn eq_check(d1: Dict[K{depth}[a], Int], d2: Dict[K{depth}[a], Int]) -> Int where Eq[a], Ord[a] {{ assert d1 == d2; assert d1 == d2; 0 }}\n"
    );
    let (_, _, u_base) = units_of(&ord_base);
    let (ord_c, ord_res, u_assert) = units_of(&ord_assert);
    assert!(ord_res.is_accepted());
    // Two asserts each walk the depth-12 `Ord` chain in `goal_proved_in_scope`.
    assert!(
        u_assert >= u_base + (2 * depth) as u64,
        "expected goal_proved_in_scope to charge per popped goal: base={u_base}, assert={u_assert}"
    );
    let stop_scope = termination::check_with_budget(
        &ord_c.resolved,
        &ord_c.typed,
        &ord_c.sources,
        true,
        Budget::new(u_assert - 1),
    );
    assert!(stop_scope.objections.is_empty());
    assert_eq!(stop_scope.unsupported, vec![Unsupported::new("too_large", 1)]);
}

#[test]
fn allocation_budget_enforced_through_check_entry_point() {
    use ker::termination::{typed_type_nodes, unit_limit, Unsupported, UNITS_PER_TYPE_NODE};

    // Build a small terminating program with large types (no recursion; `while false {}`
    // only) whose units exceed `UNITS_PER_TYPE_NODE * T`.
    let depth = 8usize;
    let mut src = String::from(
        "total fn a_obj() -> Int { while false {}; 1 }\nalias P0 = () -> Int ! {}\n",
    );
    for i in 1..=depth {
        src.push_str(&format!("alias P{i} = (P{}, P{})\n", i - 1, i - 1));
    }
    src.push_str("fn m0(x: P0, c: Bool) -> P0 { x }\n");
    for i in 1..=depth {
        src.push_str(&format!(
            "fn m{i}(x: P{i}, c: Bool) -> P{i} {{ let y = (m{p}(x.0, c), m{p}(x.1, c)); if c {{ y }} else {{ (y.1, y.0) }} }}\n",
            p = i - 1
        ));
    }
    for i in 0..4 {
        src.push_str(&format!(
            "fn u{i}(x: P{depth}) -> P{depth} {{ m{depth}(m{depth}(m{depth}(x, true), true), true) }}\n"
        ));
    }

    let front = driver::load("dense.ker", &src, &driver::no_loader);
    let checked = driver::check_labels_off(front);
    assert!(checked.ok(), "{}", checked.render());

    let expected_t = typed_type_nodes(&checked.typed);
    let expected_limit = expected_t.saturating_mul(UNITS_PER_TYPE_NODE);
    assert_eq!(expected_limit, unit_limit(expected_t));

    let (res_units, run_b) =
        termination::check_with_units(&checked.resolved, &checked.typed, &checked.sources, true);
    assert_eq!(run_b.type_nodes, expected_t);
    assert_eq!(run_b.limit, expected_limit);
    assert!(res_units.objections.is_empty());
    assert_eq!(res_units.unsupported, vec![Unsupported::new("too_large", 1)]);

    let res = termination::check(&checked.resolved, &checked.typed, &checked.sources, true);
    assert!(res.objections.is_empty(), "expected no objection on too_large: {res:?}");
    assert_eq!(res.unsupported, vec![Unsupported::new("too_large", 1)]);
}

#[test]
fn allocation_budget_shares_counter_with_unseen_impl_search() {
    use ker::termination::graph::Budget;
    use ker::termination::Unsupported;

    // A generic `Show` chain where `show(x)` triggers an unseen-impl search only when
    // a function-carrying `Show` impl exists in the program.
    let depth = 50usize;
    let mut base = String::from(
        "struct W0[a] { v: a }\nimpl Show[W0[a]] where Show[a] { fn show(x) { \"0\" } }\n",
    );
    for i in 1..=depth {
        base.push_str(&format!(
            "struct W{i}[a] {{ v: W{p}[a] }}\nimpl Show[W{i}[a]] where Show[W{p}[a]] {{ fn show(x) {{ \"{i}\" }} }}\n",
            p = i - 1
        ));
    }
    base.push_str(&format!("fn use_show(x: W{depth}[Int]) -> String {{ show(x) }}\n"));
    let with_marked = format!(
        "{base}type BoxFn[a] = BoxFn(a)\nimpl Show[BoxFn[() -> Int]] {{ fn show(f) {{ \"f\" }} }}\n"
    );

    let load = |src: &str| {
        let front = driver::load("search.ker", src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "{}", checked.render());
        checked
    };
    let c_base = load(&base);
    let c_marked = load(&with_marked);
    let (r_base, b_base) =
        termination::check_with_units(&c_base.resolved, &c_base.typed, &c_base.sources, true);
    let (r_marked, b_marked) =
        termination::check_with_units(&c_marked.resolved, &c_marked.typed, &c_marked.sources, true);
    assert!(r_base.is_accepted());
    assert!(r_marked.is_accepted());
    assert!(
        b_marked.used >= b_base.used + depth as u64,
        "expected unseen-impl search to charge pass budget: base={}, marked={}",
        b_base.used,
        b_marked.used
    );

    // Choose a limit above the graph cost (base + the single extra `Show` impl) and below
    // graph + unseen-impl search. If `GoalState` used a separate unbounded counter, this
    // run would stay under the limit and succeed instead of returning `too_large`.
    let between = b_base.used + 20;
    assert!(between < b_marked.used);
    let stop = termination::check_with_budget(
        &c_marked.resolved,
        &c_marked.typed,
        &c_marked.sources,
        true,
        Budget::new(between),
    );
    assert!(stop.objections.is_empty());
    assert_eq!(stop.unsupported, vec![Unsupported::new("too_large", 1)]);
}

#[test]
fn allocation_budget_charges_search_walks() {
    use ker::span::Span;
    use ker::termination::graph::{Budget, EdgeWhy, Graph, Reached, Search};
    use ker::termination::Unsupported;

    // Direct graph check: `Search::run_forward` charges one unit per scanned edge.
    let mut g = Graph::with_budget(Budget::unbounded());
    let mut nodes = Vec::new();
    for _ in 0..12 {
        nodes.push(g.fresh());
    }
    for w in nodes.windows(2) {
        assert!(g.edge(w[0], w[1], EdgeWhy::Call(Span::DUMMY)));
    }
    let before = g.budget().used();
    let mut s = Search::new(nodes[0]);
    let mut reached = Reached::default();
    s.run_forward(&g, |_| false, &mut reached);
    assert_eq!(g.budget().used(), before + 11);

    // Generated program with large types (doubled function-tuple aliases, `while false {}`
    // only, no recursion) where summary searches walk far more edges than the graph builds.
    let depth = 5usize;
    let mut src = String::from(
        "total fn a_obj() -> Int { while false {}; 1 }\nalias F0 = () -> Int ! {}\n",
    );
    for i in 1..=depth {
        src.push_str(&format!("alias F{i} = (F{}, F{})\n", i - 1, i - 1));
    }
    src.push_str("fn s0(x: F0, c: Bool) -> F0 { x }\n");
    for i in 1..=depth {
        src.push_str(&format!(
            "fn s{i}(x: F{i}, c: Bool) -> F{i} {{ let y = (s{p}(x.0, c), s{p}(x.1, c)); if c {{ y }} else {{ (y.1, y.0) }} }}\n",
            p = i - 1
        ));
    }
    for i in 0..3 {
        src.push_str(&format!(
            "fn u{i}(x: F{depth}) -> F{depth} {{ s{depth}(s{depth}(s{depth}(x, true), true), true) }}\n"
        ));
    }

    let front = driver::load("search_walk.ker", &src, &driver::no_loader);
    let checked = driver::check_labels_off(front);
    assert!(checked.ok(), "{}", checked.render());

    let full_budget = Budget::unbounded();
    let full = termination::check_with_budget(
        &checked.resolved,
        &checked.typed,
        &checked.sources,
        true,
        full_budget.clone(),
    );
    assert_eq!(full.objections.len(), 1);
    assert!(full.unsupported.is_empty());

    // Limit between build-only cost and build-plus-search cost: stops with only `too_large`
    // when `Search::run` charges each scanned neighbor, and stays under without that charge.
    let between = 200_000u64;
    assert!(
        full_budget.used() > between,
        "expected search walks to push units past {between}, got {}",
        full_budget.used()
    );
    let stop = termination::check_with_budget(
        &checked.resolved,
        &checked.typed,
        &checked.sources,
        true,
        Budget::new(between),
    );
    assert!(stop.objections.is_empty(), "expected no objection on too_large: {stop:?}");
    assert_eq!(stop.unsupported, vec![Unsupported::new("too_large", 1)]);
}

#[test]
fn allocation_budget_charges_solver_announcements() {
    use ker::termination::graph::Budget;
    use ker::termination::Unsupported;

    // A mutually recursive pair over a 16-function tuple: `f` is solved first so its
    // slot searches follow the call sites to `g`, then `g` applies its dense summary
    // there and `Searches::announce` notifies all following searches for every new edge.
    let src = "\
alias P0 = () -> Int ! {}
alias P1 = (P0, P0)
alias P2 = (P1, P1)
alias P3 = (P2, P2)
alias P4 = (P3, P3)
fn m0(x: P0, c: Bool) -> P0 { x }
fn m1(x: P1, c: Bool) -> P1 { let y = (m0(x.0, c), m0(x.1, c)); if c { y } else { (y.1, y.0) } }
fn m2(x: P2, c: Bool) -> P2 { let y = (m1(x.0, c), m1(x.1, c)); if c { y } else { (y.1, y.0) } }
fn m3(x: P3, c: Bool) -> P3 { let y = (m2(x.0, c), m2(x.1, c)); if c { y } else { (y.1, y.0) } }
fn m4(x: P4, c: Bool) -> P4 { let y = (m3(x.0, c), m3(x.1, c)); if c { y } else { (y.1, y.0) } }
fn f(k: Int, c: Bool, x: P4) -> P4 {
  if k <= 0 { x } else { g(k - 1, c, g(k - 1, c, x)) }
}
fn g(k: Int, c: Bool, x: P4) -> P4 {
  if k <= 0 { m4(x, c) } else { f(k - 1, c, m4(x, c)) }
}
";
    let front = driver::load("announce.ker", src, &driver::no_loader);
    let checked = driver::check_labels_off(front);
    assert!(checked.ok(), "{}", checked.render());

    let full_budget = Budget::unbounded();
    let full = termination::check_with_budget(
        &checked.resolved,
        &checked.typed,
        &checked.sources,
        true,
        full_budget.clone(),
    );
    assert!(full.is_accepted(), "{full:?}");

    let between = 25_000u64;
    assert!(
        full_budget.used() > between,
        "expected solver announcements to push units past {between}, got {}",
        full_budget.used()
    );
    let stop = termination::check_with_budget(
        &checked.resolved,
        &checked.typed,
        &checked.sources,
        true,
        Budget::new(between),
    );
    assert!(stop.objections.is_empty());
    assert_eq!(stop.unsupported, vec![Unsupported::new("too_large", 1)]);
}

#[test]
fn allocation_budget_charges_loop_reach_catch_up() {
    use ker::span::{SourceId, Span};
    use ker::termination::graph::{Budget, EdgeWhy, Graph, LoopReach, RoundReach, SeedInfo, SeedKind};
    use ker::termination::Unsupported;

    // Build a 40-edge chain before seeding its start so `LoopReach::of` and
    // `RoundReach::catch_up` walk all 40 out-edges, charging one unit per
    // out-edge scanned.
    let len = 40usize;
    let seed = SeedInfo { kind: SeedKind::While, source: SourceId(0), span: Span::DUMMY };
    let build_chain = |limit: u64| {
        let mut g = Graph::with_budget(Budget::new(limit));
        let mut nodes = Vec::with_capacity(len + 1);
        for _ in 0..=len {
            nodes.push(g.fresh());
        }
        for w in nodes.windows(2) {
            assert!(g.edge(w[0], w[1], EdgeWhy::Call(Span::DUMMY)));
        }
        assert!(g.seed(nodes[0], seed));
        (g, nodes)
    };

    let (g_full, nodes_full) = build_chain(u64::MAX);
    let before = g_full.budget().used();
    let reach = LoopReach::of(&g_full);
    assert_eq!(g_full.budget().used(), before + len as u64);
    assert!(reach.first_seed_to(nodes_full[len]).is_some());

    let (g_round, nodes_round) = build_chain(u64::MAX);
    let before_round = g_round.budget().used();
    let mut round = RoundReach::default();
    let _ = round.catch_up(&g_round);
    assert_eq!(g_round.budget().used(), before_round + len as u64);
    assert!(round.is_reached(nodes_round[len]));

    // A limit above the build cost and below build + walk stops mid-walk.
    let (g_tight, _) = build_chain(before + 10);
    assert!(!g_tight.over_limit());
    let _ = LoopReach::of(&g_tight);
    assert!(g_tight.over_limit());

    let (g_round_tight, _) = build_chain(before_round + 10);
    assert!(!g_round_tight.over_limit());
    let mut round_tight = RoundReach::default();
    let _ = round_tight.catch_up(&g_round_tight);
    assert!(g_round_tight.over_limit());

    // End-to-end check: a cut-short `LoopReach` is never read as accepted.
    let mut src = String::from("total fn chain(c: Bool) -> Int {\n  let f0 = fn() { while false {}; 1 }\n");
    for i in 1..=30 {
        src.push_str(&format!(
            "  let f{i} = if c {{ f{} }} else {{ fn() {{ 1 }} }}\n",
            i - 1
        ));
    }
    src.push_str("  f30()\n}\n");
    let front = driver::load("catch_up.ker", &src, &driver::no_loader);
    let checked = driver::check_labels_off(front);
    assert!(checked.ok(), "{}", checked.render());
    let full_b = Budget::unbounded();
    let full = termination::check_with_budget(
        &checked.resolved,
        &checked.typed,
        &checked.sources,
        true,
        full_b.clone(),
    );
    assert_eq!(full.objections.len(), 1);
    let cut = termination::check_with_budget(
        &checked.resolved,
        &checked.typed,
        &checked.sources,
        true,
        Budget::new(full_b.used() - 1),
    );
    assert!(cut.objections.is_empty());
    assert_eq!(cut.unsupported, vec![Unsupported::new("too_large", 1)]);
}

#[test]
fn allocation_budget_charges_declared_summary() {
    use ker::termination::graph::Budget;
    use ker::termination::Unsupported;

    // A wide effect operation with 24 function parameters: `ensure_summary`
    // builds its declared summary against the shared budget.
    let params = (0..24).map(|i| format!("f{i}: () -> Int")).collect::<Vec<_>>().join(", ");
    let args = (0..24).map(|_| "f").collect::<Vec<_>>().join(", ");
    let src = format!(
        "effect Wide {{ op({params}) -> Int }}\n\
         fn caller(f: () -> Int) -> Int ! {{Wide}} {{ op({args}) }}\n"
    );
    let front = driver::load("wide_op.ker", &src, &driver::no_loader);
    let checked = driver::check_labels_off(front);
    assert!(checked.ok(), "{}", checked.render());

    let full_b = Budget::unbounded();
    let full = termination::check_with_budget(
        &checked.resolved,
        &checked.typed,
        &checked.sources,
        true,
        full_b.clone(),
    );
    assert!(full.is_accepted(), "{full:?}");
    let total = full_b.used();
    let between = 135u64;
    assert!(
        total > between,
        "expected declared summary to push units past {between}, got {total}"
    );
    let at_full = termination::check_with_budget(
        &checked.resolved,
        &checked.typed,
        &checked.sources,
        true,
        Budget::new(total),
    );
    assert!(at_full.is_accepted(), "{at_full:?}");
    let cut = termination::check_with_budget(
        &checked.resolved,
        &checked.typed,
        &checked.sources,
        true,
        Budget::new(between),
    );
    assert!(cut.objections.is_empty());
    assert_eq!(cut.unsupported, vec![Unsupported::new("too_large", 1)]);
}

#[test]
fn allocation_budget_charges_extern_summaries() {
    use ker::termination::graph::Budget;
    use ker::termination::Unsupported;

    // C ABI rules forbid function parameters on a single `extern "C"`, so a
    // block of 24 scalar extern declarations exercises the shared budget in
    // `build_extern_fn_summary` while the body itself spends only 2 units.
    let t = ExternTemp::new("budget_extern");
    let mut h = String::from("#include <stdint.h>\n");
    let mut c = String::from("#include \"x.h\"\n");
    let mut lib = String::from("extern \"C\" {\n");
    for i in 0..24 {
        h.push_str(&format!("int64_t ext_{i}(int64_t x);\n"));
        c.push_str(&format!("int64_t ext_{i}(int64_t x) {{ return x + {i}; }}\n"));
        lib.push_str(&format!("  fn ext_{i}(x: Int) -> Int ! Foreign\n"));
    }
    lib.push_str("}\nfn run() -> Int { 1 }\n");
    t.write_native_pkg("p_ext_budget", &lib, &h, &c);
    let (checked, _) = t.check_pkg_labels_off("p_ext_budget");

    let full_b = Budget::unbounded();
    let full = termination::check_with_budget(
        &checked.resolved,
        &checked.typed,
        &checked.sources,
        true,
        full_b.clone(),
    );
    assert!(full.is_accepted(), "{full:?}");
    let total = full_b.used();
    let between = 40u64;
    assert!(
        total > between,
        "expected extern summaries to push units past {between}, got {total}"
    );
    let at_full = termination::check_with_budget(
        &checked.resolved,
        &checked.typed,
        &checked.sources,
        true,
        Budget::new(total),
    );
    assert!(at_full.is_accepted(), "{at_full:?}");
    let cut = termination::check_with_budget(
        &checked.resolved,
        &checked.typed,
        &checked.sources,
        true,
        Budget::new(between),
    );
    assert!(cut.objections.is_empty());
    assert_eq!(cut.unsupported, vec![Unsupported::new("too_large", 1)]);
}

#[test]
fn allocation_budget_charges_entry_throws() {
    use ker::termination::graph::Budget;
    use ker::termination::Unsupported;

    // An entry error type carrying 32 function slots in its type argument:
    // `check_entry_throws` instantiates `main`'s summary against the shared budget.
    let fields = (0..32).map(|_| "() -> Int").collect::<Vec<_>>().join(", ");
    let make_src = |name: &str| {
        format!(
            "type Boxed[t] = Boxed(t)\n\
             impl Display[Boxed[t]] {{ fn display(x) {{ \"e\" }} }}\n\
             fn {name}() -> Int ! {{Throw[Boxed[({fields})]]}} {{ 0 }}\n"
        )
    };
    let check_units = |src: &str| {
        let front = driver::load("wide_entry.ker", src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "{}", checked.render());
        let b = Budget::unbounded();
        let res = termination::check_with_budget(
            &checked.resolved,
            &checked.typed,
            &checked.sources,
            true,
            b.clone(),
        );
        assert!(res.is_accepted(), "{res:?}");
        (checked, b.used())
    };
    let (_, u_without) = check_units(&make_src("not_main"));
    let (entry_checked, u_with) = check_units(&make_src("main"));
    assert!(
        u_with >= u_without + 32,
        "expected check_entry_throws to add at least 32 units: without={u_without}, with={u_with}"
    );
    let at_full = termination::check_with_budget(
        &entry_checked.resolved,
        &entry_checked.typed,
        &entry_checked.sources,
        true,
        Budget::new(u_with),
    );
    assert!(at_full.is_accepted(), "{at_full:?}");
    let cut = termination::check_with_budget(
        &entry_checked.resolved,
        &entry_checked.typed,
        &entry_checked.sources,
        true,
        Budget::new(u_without + 16),
    );
    assert!(cut.objections.is_empty());
    assert_eq!(cut.unsupported, vec![Unsupported::new("too_large", 1)]);
}

#[test]
fn allocation_budget_charges_impl_where_clause_and_entry_goals() {
    use ker::termination::graph::Budget;
    use ker::termination::Unsupported;

    let fns = (0..16).map(|_| "() -> Int").collect::<Vec<_>>().join(", ");
    let check_units = |src: &str| {
        let front = driver::load("clause_budget.ker", src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "{}", checked.render());
        let b = Budget::unbounded();
        let res = termination::check_with_budget(
            &checked.resolved,
            &checked.typed,
            &checked.sources,
            true,
            b.clone(),
        );
        assert!(res.is_accepted(), "{res:?}");
        (checked, b.used())
    };

    // A method-free impl's `where` clause carries a wide function tuple and charges the
    // shared pass budget inside `analyze_impl`'s `where`-clause block.
    let impl_without = format!(
        "trait Need[a] {{ fn need(x: a) -> Int }}\n\
         trait Tag[a] {{}}\n\
         type Boxed[a] = Boxed(a)\n\
         impl Need[Boxed[({fns})]] {{ fn need(x) {{ 1 }} }}\n\
         impl Tag[Int] {{}}\n"
    );
    let impl_with = format!(
        "trait Need[a] {{ fn need(x: a) -> Int }}\n\
         trait Tag[a] {{}}\n\
         type Boxed[a] = Boxed(a)\n\
         impl Need[Boxed[({fns})]] {{ fn need(x) {{ 1 }} }}\n\
         impl Tag[Int] where Need[Boxed[({fns})]] {{}}\n"
    );
    let (_, u_impl_without) = check_units(&impl_without);
    let (impl_checked, u_impl_with) = check_units(&impl_with);
    assert!(
        u_impl_with >= u_impl_without + 16,
        "expected impl where clause to charge pass budget: without={u_impl_without}, with={u_impl_with}"
    );
    let at_impl = termination::check_with_budget(
        &impl_checked.resolved,
        &impl_checked.typed,
        &impl_checked.sources,
        true,
        Budget::new(u_impl_with),
    );
    assert!(at_impl.is_accepted(), "{at_impl:?}");
    let under_impl = termination::check_with_budget(
        &impl_checked.resolved,
        &impl_checked.typed,
        &impl_checked.sources,
        true,
        Budget::new(u_impl_with - 1),
    );
    assert!(under_impl.objections.is_empty());
    assert_eq!(under_impl.unsupported, vec![Unsupported::new("too_large", 1)]);

    // An entry `main` with a `where` bound meets its entry goals against the shared pass budget.
    let make_entry = |name: &str| {
        format!(
            "trait Need[a] {{ fn need(x: a) -> Int }}\n\
             type Boxed[a] = Boxed(a)\n\
             impl Need[Boxed[({fns})]] {{ fn need(x) {{ 1 }} }}\n\
             fn {name}() -> Int where Need[Boxed[({fns})]] {{ 0 }}\n"
        )
    };
    let (_, u_not_main) = check_units(&make_entry("not_main"));
    let (entry_checked, u_main) = check_units(&make_entry("main"));
    assert!(
        u_main >= u_not_main + 16,
        "expected check_entry_goals to charge pass budget: not_main={u_not_main}, main={u_main}"
    );
    let at_entry = termination::check_with_budget(
        &entry_checked.resolved,
        &entry_checked.typed,
        &entry_checked.sources,
        true,
        Budget::new(u_main),
    );
    assert!(at_entry.is_accepted(), "{at_entry:?}");
    let under_entry = termination::check_with_budget(
        &entry_checked.resolved,
        &entry_checked.typed,
        &entry_checked.sources,
        true,
        Budget::new(u_main - 1),
    );
    assert!(under_entry.objections.is_empty());
    assert_eq!(under_entry.unsupported, vec![Unsupported::new("too_large", 1)]);
}

#[test]
fn allocation_budget_too_large_in_check_proof_nets_propagates_as_stop() {
    use ker::termination::goals::{check_proof_nets, GoalState};
    use ker::termination::graph::Budget;
    use ker::termination::Unsupported;

    let src = "\
trait Tag[a] { fn tag(x: a) -> Int }
impl Tag[() -> Int] { fn tag(f) { 1 } }
impl Tag[Int] { fn tag(x) { 1 } }
fn use_tag() -> Int { tag(1) }
";
    let front = driver::load("proof_net_stop.ker", src, &driver::no_loader);
    let checked = driver::check_labels_off(front);
    assert!(checked.ok(), "{}", checked.render());

    // A direct call to `check_proof_nets` with a spent budget returns `Err(too_large 1)`,
    // not `goal_not_met`.
    let mut state = GoalState::with_budget(&checked.resolved, &checked.typed, Budget::new(0));
    let err = check_proof_nets(&checked.resolved, &checked.typed, &checked.sources, &mut state)
        .unwrap_err();
    assert_eq!(err, Unsupported::new("too_large", 1));

    // Full pass run with a limit just below what the program needs also stops with only `too_large 1`.
    let (full, run_b) =
        termination::check_with_units(&checked.resolved, &checked.typed, &checked.sources, true);
    assert!(full.is_accepted(), "{full:?}");
    let under = termination::check_with_budget(
        &checked.resolved,
        &checked.typed,
        &checked.sources,
        true,
        Budget::new(run_b.used - 1),
    );
    assert!(under.objections.is_empty());
    assert_eq!(under.unsupported, vec![Unsupported::new("too_large", 1)]);
}

#[test]
fn allocation_budget_too_large_in_effect_law_eq_check_reports_once_at_line_one() {
    use ker::termination::graph::Budget;
    use ker::termination::Unsupported;

    let src = "\
type Boxed[a] = Boxed(a)
type PlainTag = PlainTag(Int)
impl Eq[Boxed[() -> Int]] { fn eq(a, b) { true } }
impl Eq[PlainTag] { fn eq(a, b) { true } }
effect Tick {
  tick() -> Int
  law first() { tick() } == { tick() }
  law second() { tick() } == { tick() }
}
fn run(body: () -> a ! {Tick | e}) -> a ! e {
  handle body() { tick() => resume(1) }
}
test laws Tick for run
";
    let front = driver::load("law_eq_stop.ker", src, &driver::no_loader);
    let checked = driver::check_labels_off(front);
    assert!(checked.ok(), "{}", checked.render());

    // Spending the budget inside the effect-law `Eq` check stops with one `too_large` at line 1
    // rather than reporting one per law line.
    let stop = termination::check_with_budget(
        &checked.resolved,
        &checked.typed,
        &checked.sources,
        true,
        Budget::new(0),
    );
    assert!(stop.objections.is_empty());
    assert_eq!(stop.unsupported, vec![Unsupported::new("too_large", 1)]);
}

#[test]
fn effect_law_eq_check_spends_real_unit_limit_and_reports_one_too_large() {
    use ker::termination::Unsupported;

    // A supertrait chain plus concrete `Eq` impls whose `where` clauses name
    // the top trait spend the pass's real unit limit during the effect-law
    // `Eq` check and report one `too_large` at line 1.
    let mut src = String::from(
        "trait Mark[a] { total fn mark(x: a) -> Int }\n\
         impl Mark[() -> Int] { fn mark(f) { 1 } }\n\
         trait S0[a] { total fn s0(x: a) -> Int }\n",
    );
    for i in 1..=220 {
        src.push_str(&format!(
            "trait S{i}[a] : S{}[a] {{ total fn s{i}(x: a) -> Int }}\n",
            i - 1
        ));
    }
    for j in 0..8 {
        src.push_str(&format!(
            "type K{j:02} = K{j:02}(Int)\n\
             impl Eq[K{j:02}] where S220[K{j:02}] {{ fn eq(a, b) {{ true }} }}\n"
        ));
    }
    src.push_str(
        "effect Tick {\n\
           tick() -> Int\n\
           law first() { tick() } == { tick() }\n\
           law second() { tick() } == { tick() }\n\
         }\n\
         fn run(body: () -> a ! {Tick | e}) -> a ! e {\n\
           handle body() { tick() => resume(1) }\n\
         }\n\
         test laws Tick for run\n",
    );

    let front = driver::load("law_eq_real_limit.ker", &src, &driver::no_loader);
    let checked = driver::check_labels_off(front);
    assert!(checked.ok(), "{}", checked.render());

    let (res, run) =
        termination::check_with_units(&checked.resolved, &checked.typed, &checked.sources, true);
    assert!(res.objections.is_empty(), "{res:?}");
    assert_eq!(res.unsupported, vec![Unsupported::new("too_large", 1)]);
    assert!(
        run.used > run.limit,
        "expected real unit limit exceeded: {run:?}"
    );
}

#[test]
fn allocation_order_independence_in_effect_law_eq_and_proof_nets() {
    use ker::termination::goals::{check_proof_nets, GoalState};
    use ker::termination::graph::Budget;
    use ker::termination::Unsupported;

    // 1. `effect_law_eq_impls` checks `Eq` impls in canonical order so units and
    //    midway-budget results agree regardless of impl definition order.
    let law_tail = "\
effect Tick {
  tick() -> Int
  law same() { tick() } == { tick() }
}
fn run(body: () -> a ! {Tick | e}) -> a ! e {
  handle body() { tick() => resume(1) }
}
test laws Tick for run
";
    let imp_marked = "impl Eq[Boxed[() -> Int]] { fn eq(a, b) { true } }\n";
    let imp_plain = "impl Eq[PlainTag] { fn eq(a, b) { true } }\n";
    let types = "type Boxed[a] = Boxed(a)\ntype PlainTag = PlainTag(Int)\n";
    let law_a = format!("{types}{imp_plain}{imp_marked}{law_tail}");
    let law_b = format!("{types}{imp_marked}{imp_plain}{law_tail}");

    let load = |src: &str| {
        let front = driver::load("order.ker", src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "{}", checked.render());
        checked
    };
    let ca = load(&law_a);
    let cb = load(&law_b);
    let (ra, ba) = termination::check_with_units(&ca.resolved, &ca.typed, &ca.sources, true);
    let (rb, bb) = termination::check_with_units(&cb.resolved, &cb.typed, &cb.sources, true);
    assert_eq!(ba.used, bb.used, "effect-law Eq units differed across impl order");
    let kinds_a: Vec<_> = ra.unsupported.iter().map(|u| u.kind).collect();
    let kinds_b: Vec<_> = rb.unsupported.iter().map(|u| u.kind).collect();
    assert_eq!(kinds_a, vec!["law_eq_fn_impl"]);
    assert_eq!(kinds_a, kinds_b);

    // At a midway budget equal to the single canonical-first impl's cost, both
    // orders hit the marked impl first and return `law_eq_fn_impl` (neither `too_large`).
    let mid_a = termination::check_with_budget(
        &ca.resolved,
        &ca.typed,
        &ca.sources,
        true,
        Budget::new(ba.used),
    );
    let mid_b = termination::check_with_budget(
        &cb.resolved,
        &cb.typed,
        &cb.sources,
        true,
        Budget::new(ba.used),
    );
    assert_eq!(
        mid_a.unsupported.iter().map(|u| u.kind).collect::<Vec<_>>(),
        vec!["law_eq_fn_impl"]
    );
    assert_eq!(
        mid_b.unsupported.iter().map(|u| u.kind).collect::<Vec<_>>(),
        vec!["law_eq_fn_impl"]
    );

    // 2. `check_proof_nets` visits proof entries in canonical order across
    //    definition reorderings, both at full budget and at a midway budget.
    let pn_hdr = "\
trait Tag[a] { fn tag(x: a) -> Int }
struct W0[a] { v: a }
struct W1[a] { v: W0[a] }
struct W2[a] { v: W1[a] }
impl Tag[() -> Int] { fn tag(f) { 1 } }
impl Tag[Int] { fn tag(x) { 1 } }
impl Tag[W0[a]] where Tag[a] { fn tag(x) { 1 } }
impl Tag[W1[a]] where Tag[W0[a]] { fn tag(x) { 1 } }
impl Tag[W2[a]] where Tag[W1[a]] { fn tag(x) { 1 } }
";
    let fn_a = "fn a_use() -> Int { tag(W0 { v: 1 }) }\n";
    let fn_z = "fn z_use() -> Int { tag(W2 { v: W1 { v: W0 { v: 1 } } }) }\n";
    let pna = load(&format!("{pn_hdr}{fn_a}{fn_z}"));
    let pnb = load(&format!("{pn_hdr}{fn_z}{fn_a}"));
    let (rpa, bpa) = termination::check_with_units(&pna.resolved, &pna.typed, &pna.sources, true);
    let (rpb, bpb) = termination::check_with_units(&pnb.resolved, &pnb.typed, &pnb.sources, true);
    assert!(rpa.is_accepted() && rpb.is_accepted());
    assert_eq!(bpa.used, bpb.used);

    // Direct `check_proof_nets` at a midway budget gives identical results and unit counts.
    let run_pn = |c: &ker::driver::Checked, lim: u64| {
        let b = Budget::new(lim);
        let mut st = GoalState::with_budget(&c.resolved, &c.typed, b.clone());
        let res = check_proof_nets(&c.resolved, &c.typed, &c.sources, &mut st);
        (res, b.used())
    };
    let (full_a, u_full_a) = run_pn(&pna, 1000);
    let (full_b, u_full_b) = run_pn(&pnb, 1000);
    assert_eq!(full_a, Ok(Vec::new()));
    assert_eq!(full_b, Ok(Vec::new()));
    assert_eq!(u_full_a, u_full_b);
    let midway = u_full_a / 2;
    let (cut_a, _) = run_pn(&pna, midway);
    let (cut_b, _) = run_pn(&pnb, midway);
    assert_eq!(cut_a, Err(Unsupported::new("too_large", 1)));
    assert_eq!(cut_b, Err(Unsupported::new("too_large", 1)));
}

#[test]
fn check_proof_nets_met_entries_order_keeps_units_equal_across_runs() {
    use ker::infer::{By, ProofStep, Reach, Role};
    use ker::resolve::UseAt;
    use ker::types::{Ty, TyCon};

    // Each `"{w1 + w2}"` expression records both `UseAt::Expr` (`Add`) and
    // `UseAt::Interp` (`Display`) on the same node id. With `met_entries`
    // sorted by `(owner_key, rel_offset, at_tag, node_id)`, `UseAt::Expr`
    // (root report) always precedes `UseAt::Interp` (non-root reachability
    // query), so `use_reports` skips the query and total units match across
    // ten runs.
    let mut src = String::from(
        "trait Mark[a] { total fn mark(x: a) -> Int }\n\
         impl Mark[() -> Int] { fn mark(f) { 1 } }\n\
         trait Pass[a] { total fn pass(x: a) -> a }\n\
         trait C0[a] { total fn c0(x: a) -> Int }\n",
    );
    for i in 1..=8 {
        src.push_str(&format!(
            "trait C{i}[a] : C{}[a] {{ total fn c{i}(x: a) -> Int }}\n",
            i - 1
        ));
    }
    src.push_str(
        "type W[a] = W(a)\n\
         impl Add[W[a]] { fn add(a, b) { a } }\n\
         impl Display[W[a]] { fn display(x) { \"w\" } }\n",
    );
    for j in 0..6 {
        src.push_str(&format!(
            "type D{j}[a] = D{j}(a)\n\
             impl Pass[D{j}[a]] where C8[D{j}[a]] {{ fn pass(x) {{ x }} }}\n"
        ));
    }
    src.push_str("fn go(k: () -> Int) -> String {\n  let w1 = W(k)\n  let w2 = W(k)\n");
    for j in 0..6 {
        src.push_str(&format!("  let s{j} = \"{{w1 + w2}}\"\n"));
    }
    src.push_str("  s0\n}\n");

    let front = driver::load("cand_order.ker", &src, &driver::no_loader);
    let mut checked = driver::check_labels_off(front);
    assert!(checked.ok(), "{}", checked.render());

    let pass_tr = checked.resolved.traits.iter().find(|t| t.name == "Pass").unwrap().id;
    let fn_ty = Ty::Fn(vec![], Box::new(Ty::int()), Box::new(Ty::RowEmpty));

    let mut shared_ids: Vec<_> = checked
        .typed
        .proofs
        .keys()
        .filter(|&&(id, at)| {
            at == UseAt::Expr && checked.typed.proofs.contains_key(&(id, UseAt::Interp))
        })
        .map(|&(id, _)| id)
        .collect();
    shared_ids.sort_by_key(|id| id.0);
    assert_eq!(shared_ids.len(), 6, "expected 6 shared Expr/Interp proof nodes");

    for (j, node_id) in shared_ids.into_iter().enumerate() {
        let d_name = format!("D{j}");
        let d_tid = checked.resolved.types.iter().find(|ti| ti.name == d_name).unwrap().id;
        let d_imp = checked
            .resolved
            .impls
            .iter()
            .find(|imp| {
                imp.trait_id == Some(pass_tr)
                    && matches!(
                        checked.typed.impl_heads.get(&imp.id).map(|sc| &sc.ty),
                        Some(Ty::Con(TyCon::Adt(tid), _)) if *tid == d_tid
                    )
            })
            .unwrap()
            .id;
        let carrying_d = Ty::Con(TyCon::Adt(d_tid), vec![fn_ty.clone()]);
        checked
            .typed
            .proofs
            .get_mut(&(node_id, UseAt::Expr))
            .unwrap()
            .steps
            .push(ProofStep {
                tr: pass_tr,
                by: By::Impl(d_imp, carrying_d.clone()),
                role: Role::Dict,
                reach: Reach::Root,
            });
        checked
            .typed
            .proofs
            .get_mut(&(node_id, UseAt::Interp))
            .unwrap()
            .steps
            .push(ProofStep {
                tr: pass_tr,
                by: By::Impl(d_imp, carrying_d),
                role: Role::Dict,
                reach: Reach::Bound,
            });
    }

    let mut runs = Vec::with_capacity(10);
    for _ in 0..10 {
        let (res, run) = termination::check_with_units(
            &checked.resolved,
            &checked.typed,
            &checked.sources,
            true,
        );
        assert_eq!(res.unsupported.len(), 6, "{res:?}");
        runs.push(run.used);
    }
    let first = runs[0];
    assert!(
        runs.iter().all(|&u| u == first),
        "expected equal units across ten runs, got {runs:?}"
    );
}

#[test]
fn check_proof_nets_unmet_entries_order_keeps_counts_equal_across_runs() {
    use ker::ast::NodeId;
    use ker::infer::{By, ProofStep, Reach, Role, SiteProof};
    use ker::resolve::UseAt;
    use ker::types::{Ty, TyCon};

    // One unmet proof site runs a deep supertrait search (large transient work
    // set, small cached key) while many others insert large tuple keys into
    // `marked_cache`. Sorting `unmet_entries` fixes peak live bytes across ten
    // fresh runs.
    let mut src = String::from(
        "trait Mark[a] { total fn mark(x: a) -> Int }\n\
         impl Mark[() -> Int] { fn mark(f) { 1 } }\n\
         trait S0[a] { total fn s0(x: a) -> Int }\n",
    );
    for i in 1..=90 {
        src.push_str(&format!(
            "trait S{i}[a] : S{}[a] {{ total fn s{i}(x: a) -> Int }}\n",
            i - 1
        ));
    }
    src.push_str(
        "trait Hold[a] { total fn hold_v(x: a) -> Int }\n\
         type Big[a] = Big(a)\n\
         impl Hold[Big[a]] { fn hold_v(x) { 1 } }\n\
         type Seed = Seed(Int)\n\
         impl Hold[Seed] where S90[Seed] { fn hold_v(x) { 1 } }\n\
         fn anchor() -> Int { 0 }\n",
    );

    let mut runs = Vec::with_capacity(10);
    for _ in 0..10 {
        let front = driver::load("unmet_order.ker", &src, &driver::no_loader);
        let mut checked = driver::check_labels_off(front);
        assert!(checked.ok(), "{}", checked.render());

        let anchor_def = checked.resolved.defs.iter().find(|d| d.name == "anchor").unwrap().id;
        let hold_tr = checked.resolved.traits.iter().find(|t| t.name == "Hold").unwrap().id;
        let seed_tid = checked.resolved.types.iter().find(|ti| ti.name == "Seed").unwrap().id;
        let big_tid = checked.resolved.types.iter().find(|ti| ti.name == "Big").unwrap().id;
        let seed_imp = checked
            .resolved
            .impls
            .iter()
            .find(|imp| {
                imp.trait_id == Some(hold_tr)
                    && matches!(
                        checked.typed.impl_heads.get(&imp.id).map(|sc| &sc.ty),
                        Some(Ty::Con(TyCon::Adt(tid), _)) if *tid == seed_tid
                    )
            })
            .unwrap()
            .id;
        let big_imp = checked
            .resolved
            .impls
            .iter()
            .find(|imp| {
                imp.trait_id == Some(hold_tr)
                    && matches!(
                        checked.typed.impl_heads.get(&imp.id).map(|sc| &sc.ty),
                        Some(Ty::Con(TyCon::Adt(tid), _)) if *tid == big_tid
                    )
            })
            .unwrap()
            .id;

        // Heavy transient search entry.
        checked.typed.proofs.insert(
            (NodeId(900_000), UseAt::Expr),
            SiteProof {
                def: Some(anchor_def),
                default: None,
                steps: vec![ProofStep {
                    tr: hold_tr,
                    by: By::Impl(seed_imp, Ty::Con(TyCon::Adt(seed_tid), vec![])),
                    role: Role::Dict,
                    reach: Reach::Root,
                }],
            },
        );
        // Distinct large-key entries kept live in `marked_cache`.
        for k in 0..40usize {
            let mut inner = Ty::Tuple(vec![Ty::int(); 12]);
            for _ in 0..3 {
                inner = Ty::Tuple(vec![inner.clone(), inner]);
            }
            let big_ty = Ty::Con(
                TyCon::Adt(big_tid),
                vec![Ty::Tuple(vec![inner, Ty::Tuple(vec![Ty::int(); k + 1])])],
            );
            checked.typed.proofs.insert(
                (NodeId(900_001 + k as u32), UseAt::Expr),
                SiteProof {
                    def: Some(anchor_def),
                    default: None,
                    steps: vec![ProofStep {
                        tr: hold_tr,
                        by: By::Impl(big_imp, big_ty),
                        role: Role::Dict,
                        reach: Reach::Root,
                    }],
                },
            );
        }

        let (res, run) = termination::check_with_units(
            &checked.resolved,
            &checked.typed,
            &checked.sources,
            true,
        );
        assert!(res.is_accepted(), "{res:?}");
        runs.push((run.used, run.peak));
    }
    let first = runs[0];
    assert!(
        runs.iter().all(|&r| r == first),
        "expected equal units and peak bytes across ten runs, got {runs:?}"
    );
}

#[test]
fn allocation_budget_enforces_byte_requested_and_peak_limits() {
    use ker::termination::graph::Budget;
    use ker::termination::Unsupported;

    // A generated program with a `while false {}` seed and a chain of functions
    // so both `requested` and `peak` bytes are substantial and measurable.
    let mut src = String::from("total fn f0() -> Int { 1 }\n");
    for i in 1..=20 {
        src.push_str(&format!("total fn f{i}() -> Int {{ f{}() }}\n", i - 1));
    }
    src.push_str("total fn go() -> Int { while false {}; f20() }\n");
    let front = driver::load("bytes_limit.ker", &src, &driver::no_loader);
    let checked = driver::check_labels_off(front);
    assert!(checked.ok(), "{}", checked.render());

    let full_b = Budget::unbounded();
    let full = termination::check_with_budget(
        &checked.resolved,
        &checked.typed,
        &checked.sources,
        true,
        full_b.clone(),
    );
    assert!(full.unsupported.is_empty(), "{full:?}");
    assert_eq!(owner_names(&full), vec!["go"]);
    let req = full_b.requested();
    let peak = full_b.peak();
    assert!(req > 0 && peak > 0 && req >= peak, "req={req} peak={peak}");

    // Bytes requested: just below gives only `too_large` at line 1; at limit gives the full answer.
    let cut_req = termination::check_with_budget(
        &checked.resolved,
        &checked.typed,
        &checked.sources,
        true,
        Budget::with_byte_limits(u64::MAX, req - 1, u64::MAX),
    );
    assert!(cut_req.objections.is_empty(), "{cut_req:?}");
    assert_eq!(cut_req.unsupported, vec![Unsupported::new("too_large", 1)]);

    let ok_req = termination::check_with_budget(
        &checked.resolved,
        &checked.typed,
        &checked.sources,
        true,
        Budget::with_byte_limits(u64::MAX, req, u64::MAX),
    );
    assert_eq!(ok_req.unsupported, full.unsupported);
    assert_eq!(owner_names(&ok_req), vec!["go"]);

    // Peak live bytes: just below gives only `too_large` at line 1; at limit gives the full answer.
    let cut_peak = termination::check_with_budget(
        &checked.resolved,
        &checked.typed,
        &checked.sources,
        true,
        Budget::with_byte_limits(u64::MAX, u64::MAX, peak - 1),
    );
    assert!(cut_peak.objections.is_empty(), "{cut_peak:?}");
    assert_eq!(cut_peak.unsupported, vec![Unsupported::new("too_large", 1)]);

    let ok_peak = termination::check_with_budget(
        &checked.resolved,
        &checked.typed,
        &checked.sources,
        true,
        Budget::with_byte_limits(u64::MAX, u64::MAX, peak),
    );
    assert_eq!(ok_peak.unsupported, full.unsupported);
    assert_eq!(owner_names(&ok_peak), vec!["go"]);
}

#[test]
fn allocation_byte_counts_are_repeatable_and_order_independent() {
    use ker::termination::graph::Budget;

    let d1 = "fn a(f: total () -> Int) -> Int { f() }\n";
    let d2 = "fn b(f: total () -> Int) -> Int { a(f) + a(fn() { 1 }) }\n";
    let d3 = "total fn c() -> Int { b(fn() { 1 }) }\n";

    let measure = |src: &str| {
        let front = driver::load("repeat.ker", src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "{}", checked.render());
        let b1 = Budget::unbounded();
        let r1 = termination::check_with_budget(
            &checked.resolved,
            &checked.typed,
            &checked.sources,
            true,
            b1.clone(),
        );
        assert!(r1.is_accepted(), "{r1:?}");
        let b2 = Budget::unbounded();
        let r2 = termination::check_with_budget(
            &checked.resolved,
            &checked.typed,
            &checked.sources,
            true,
            b2.clone(),
        );
        assert!(r2.is_accepted(), "{r2:?}");
        // Two runs of the same program give identical requested and peak counts.
        assert_eq!(b1.requested(), b2.requested());
        assert_eq!(b1.peak(), b2.peak());
        assert!(b1.requested() > 0 && b1.peak() > 0);
        b1.requested()
    };

    let req_fwd = measure(&format!("{d1}{d2}{d3}"));
    let req_rev = measure(&format!("{d3}{d2}{d1}"));
    assert_eq!(req_fwd, req_rev, "requested bytes moved across definition orders");
}

#[test]
fn allocation_meter_inactive_outside_pass_and_after_too_large() {
    use ker::alloc_meter;
    use ker::termination::graph::Budget;
    use ker::termination::Unsupported;

    let wait_zero = |stage: &str| {
        assert!(!alloc_meter::is_active_on_thread(), "meter still active on thread: {stage}");
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(500);
        let mut active = alloc_meter::active_count();
        while active != 0 && std::time::Instant::now() < deadline {
            std::thread::yield_now();
            active = alloc_meter::active_count();
        }
        assert_eq!(active, 0, "ACTIVE non-zero: {stage}");
    };

    wait_zero("before check");

    let src = "fn f(x: total () -> Int) -> Int { x() }\ntotal fn g() -> Int { f(fn() { 1 }) }\n";
    let front = driver::load("active.ker", src, &driver::no_loader);
    let checked = driver::check_labels_off(front);
    assert!(checked.ok(), "{}", checked.render());

    let ok = termination::check_with_budget(
        &checked.resolved,
        &checked.typed,
        &checked.sources,
        true,
        Budget::unbounded(),
    );
    assert!(ok.is_accepted(), "{ok:?}");
    wait_zero("after accepted check");

    let stop = termination::check_with_budget(
        &checked.resolved,
        &checked.typed,
        &checked.sources,
        true,
        Budget::with_byte_limits(u64::MAX, 1, u64::MAX),
    );
    assert_eq!(stop.unsupported, vec![Unsupported::new("too_large", 1)]);
    wait_zero("after too_large check");
}

#[test]
fn allocation_meter_nested_count_restores_outer_numbers() {
    use ker::alloc_meter::Count;

    let outer = Count::begin();
    let v_outer: Vec<u8> = vec![1u8; 4096];
    std::hint::black_box(&v_outer);
    let req_before = outer.requested();
    let peak_before = outer.peak();
    assert!(req_before >= 4096 && peak_before >= 4096);

    {
        let inner = Count::begin();
        assert_eq!(inner.requested(), 0);
        assert_eq!(inner.peak(), 0);
        let v_inner: Vec<u8> = vec![2u8; 8192];
        std::hint::black_box(&v_inner);
        assert!(inner.requested() >= 8192);
        assert!(inner.peak() >= 8192);
        drop(v_inner);
    }

    assert_eq!(outer.requested(), req_before);
    assert_eq!(outer.peak(), peak_before);
    let v_outer2: Vec<u8> = vec![3u8; 2048];
    std::hint::black_box(&v_outer2);
    assert!(outer.requested() >= req_before + 2048);
    drop(v_outer2);
    drop(v_outer);
    drop(outer);
}

#[test]
fn allocation_meter_realloc_counts_new_size_and_live_delta() {
    use ker::alloc_meter::Count;

    let count = Count::begin();
    let mut v: Vec<u8> = Vec::with_capacity(1024);
    let cap0 = v.capacity() as u64;
    assert_eq!(cap0, 1024);
    assert_eq!(count.requested(), cap0);
    assert_eq!(count.peak(), cap0);

    // Growing via `realloc` adds the new size to `requested` and the positive
    // delta to `live` (raising `peak` to `cap1`).
    v.reserve_exact(4096);
    let cap1 = v.capacity() as u64;
    assert_eq!(cap1, 4096);
    assert_eq!(count.requested(), cap0 + cap1);
    assert_eq!(count.peak(), cap1);

    // Shrinking via `realloc` adds the new (smaller) size to `requested` and
    // subtracts the freed delta from `live`.
    v.shrink_to(2048);
    let cap2 = v.capacity() as u64;
    assert_eq!(cap2, 2048);
    assert_eq!(count.requested(), cap0 + cap1 + cap2);
    assert_eq!(count.peak(), cap1);

    // Allocating another 2048 bytes stays at `cap1` only if shrink lowered `live`.
    let v2: Vec<u8> = Vec::with_capacity(2048);
    std::hint::black_box(&v2);
    assert_eq!(count.requested(), cap0 + cap1 + cap2 + 2048);
    assert_eq!(count.peak(), cap1);

    drop(v2);
    drop(v);
    drop(count);
}

#[test]
fn handed_in_ancestry_distinguishes_one_level_two_levels_and_sibling() {
    use ker::ast::NodeId;
    use ker::span::{SourceId, Span};
    use ker::termination::graph::SummaryOrigin;
    use ker::termination::judge::OwnerKind;
    use ker::termination::solve::NestedSinks;
    use ker::termination::summary::Slot;
    use ker::termination::walk::{CallableId, CallableRecord};

    // Direct ancestry check on NestedSinks: root -> mid -> leaf, with sib beside mid.
    let mut g = Graph::new();
    let q_root_in = g.fresh();
    let q_root_sink = g.fresh();
    let q_mid_in = g.fresh();
    let q_mid_sink = g.fresh();
    let q_leaf_sink = g.fresh();
    let q_sib_in = g.fresh();
    let q_sib_sink = g.fresh();

    let mk_rec = |id: usize, parent: Option<usize>, input: Option<QId>, sink: QId| CallableRecord {
        id: CallableId(id),
        origin: SummaryOrigin::Local(NodeId(id as u32)),
        owner: OwnerKind::Lambda,
        name_span: Span::DUMMY,
        source: SourceId(0),
        is_total: false,
        interface: QTy::Plain,
        slots: input
            .into_iter()
            .map(|q| Slot { q, gives: false, takes: true })
            .collect(),
        own: sink,
        sink,
        mark: 2,
        own_params: Vec::new(),
        goals: Vec::new(),
        parent: parent.map(CallableId),
        judge: false,
        has_use: false,
    };
    let callables = vec![
        mk_rec(0, None, Some(q_root_in), q_root_sink),
        mk_rec(1, Some(0), Some(q_mid_in), q_mid_sink),
        mk_rec(2, Some(1), None, q_leaf_sink),
        mk_rec(3, Some(0), Some(q_sib_in), q_sib_sink),
    ];
    let sinks = NestedSinks::of_group(&callables, &g);
    assert!(sinks.is_handed_in(CallableId(2), q_mid_in), "one level up");
    assert!(sinks.is_handed_in(CallableId(2), q_root_in), "two levels up");
    assert!(!sinks.is_handed_in(CallableId(2), q_sib_in), "sibling is not handed in");
    assert!(!sinks.is_handed_in(CallableId(1), q_mid_in), "own input is not strictly enclosing");
    assert!(!sinks.is_handed_in(CallableId(0), q_mid_in), "child input is not handed in");

    // End-to-end: one level up, two levels up, and sibling through a mutable cell.
    let (_, one_level) = check_labels_off("\
fn outer(f: () -> Int) -> () -> Int {
  total fn inner() -> Int { f() }
  inner
}
fn make() -> () -> Int {
  outer(fn() { while false {}; 1 })
}
total fn caller() -> Int {
  let g = make()
  g()
}
");
    assert!(one_level.unsupported.is_empty(), "{:?}", one_level.unsupported);
    assert!(
        one_level.objections.iter().any(|o| o.owner_name() == "caller"),
        "expected objection on caller (1 level up): {:?}",
        one_level.objections
    );

    let (_, two_levels) = check_labels_off("\
fn outer(f: () -> Int) -> () -> Int {
  fn mid() -> () -> Int {
    total fn inner() -> Int { f() }
    inner
  }
  mid()
}
fn make() -> () -> Int {
  outer(fn() { while false {}; 1 })
}
total fn caller() -> Int {
  let g = make()
  g()
}
");
    assert!(two_levels.unsupported.is_empty(), "{:?}", two_levels.unsupported);
    assert!(
        two_levels.objections.iter().any(|o| o.owner_name() == "caller"),
        "expected objection on caller (2 levels up): {:?}",
        two_levels.objections
    );

    let (_, sibling) = check_labels_off("\
fn outer() -> Int {
  var cb: () -> Int = fn() { 1 }
  fn set(f: () -> Int) {
    cb = f
  }
  total fn inner() { cb() }
  set(fn() { while false {}; 1 })
  total fn caller() { inner() }
  caller()
}
");
    assert!(sibling.unsupported.is_empty(), "{:?}", sibling.unsupported);
    assert!(
        sibling.objections.iter().any(|o| o.owner_name() == "inner"),
        "expected objection on inner (sibling sets captured cell): {:?}",
        sibling.objections
    );
    assert!(
        !sibling.objections.iter().any(|o| o.owner_name() == "caller"),
        "sibling input must not be handed in to total inner's summary: {:?}",
        sibling.objections
    );
}

#[test]
fn nesting_depth_scales_linearly_in_units_and_ancestry_table() {
    use ker::ast::NodeId;
    use ker::span::{SourceId, Span};
    use ker::termination::graph::SummaryOrigin;
    use ker::termination::judge::OwnerKind;
    use ker::termination::solve::NestedSinks;
    use ker::termination::summary::Slot;
    use ker::termination::walk::{CallableId, CallableRecord};

    // Build a chain of 300 nested callables, each taking one function input:
    // the flat ancestry table has one slot per graph node, proportional to depth.
    let make_chain_table_len = |depth: usize| -> usize {
        let mut g = Graph::new();
        let mut callables = Vec::with_capacity(depth);
        for i in 0..depth {
            let input = g.fresh();
            let sink = g.fresh();
            callables.push(CallableRecord {
                id: CallableId(i),
                origin: SummaryOrigin::Local(NodeId(i as u32)),
                owner: OwnerKind::Lambda,
                name_span: Span::DUMMY,
                source: SourceId(0),
                is_total: false,
                interface: QTy::Plain,
                slots: vec![Slot { q: input, gives: false, takes: true }],
                own: sink,
                sink,
                mark: 2,
                own_params: Vec::new(),
                goals: Vec::new(),
                parent: i.checked_sub(1).map(CallableId),
                judge: false,
                has_use: false,
            });
        }
        let sinks = NestedSinks::of_group(&callables, &g);
        assert!(sinks.is_handed_in(CallableId(depth - 1), callables[0].slots[0].q));
        g.len() as usize
    };
    let len_100 = make_chain_table_len(100);
    let len_300 = make_chain_table_len(300);
    assert!(len_300 <= 3 * len_100 + 8, "ancestry table grew faster than depth: {len_100} -> {len_300}");

    // Generated Ker program of 300 nested `with` callables that each hand in a function.
    let gen_nested = |depth: usize| -> String {
        let mut s = String::from(
            "fn feed(f: () -> Int, k: (() -> Int) -> Int) -> Int { k(f) }\n\
             fn run(f0: () -> Int) -> Int {\n",
        );
        for i in 1..=depth {
            s.push_str(&format!("  with f{i} <- feed(f{})\n", i - 1));
        }
        s.push_str(&format!("  f{depth}()\n}}\n"));
        s
    };
    let run_units = |depth: usize| -> (u64, u64) {
        let src = gen_nested(depth);
        std::thread::Builder::new()
            .stack_size(32 * 1024 * 1024)
            .spawn(move || {
                let front = driver::load("nested.ker", &src, &driver::no_loader);
                let checked = driver::check_labels_off(front);
                assert!(checked.ok(), "{}", checked.render());
                let (res, b) = termination::check_with_units(
                    &checked.resolved,
                    &checked.typed,
                    &checked.sources,
                    true,
                );
                assert!(res.is_accepted(), "{res:?}");
                (b.used, b.requested)
            })
            .unwrap()
            .join()
            .unwrap()
    };
    let (u100, b100) = run_units(100);
    let (u300, b300) = run_units(300);
    assert!(u300 <= 4 * u100, "units grew faster than depth: u100={u100} u300={u300}");
    assert!(b300 <= 4 * b100, "bytes grew faster than depth: b100={b100} b300={b300}");
}

#[test]
fn duplicate_edge_charges_flat_unit_independent_of_order() {
    use ker::span::Span;
    use ker::termination::graph::{EdgeWhy, Graph};

    // One edge requested twice costs two units and is stored once.
    let mut g = Graph::new();
    let (a, b) = (g.fresh(), g.fresh());
    let before = g.budget().used();
    assert!(g.edge(a, b, EdgeWhy::Call(Span::DUMMY)));
    assert!(!g.edge(a, b, EdgeWhy::Call(Span::DUMMY)));
    assert_eq!(g.budget().used() - before, 2);
    assert_eq!(g.edge_count(), 1);

    // Requesting a duplicate after other edges from the same node costs the
    // same regardless of which order the edges arrive in.
    let mut g1 = Graph::new();
    let (x1, y1, z1) = (g1.fresh(), g1.fresh(), g1.fresh());
    let b1 = g1.budget().used();
    assert!(g1.edge(x1, y1, EdgeWhy::Call(Span::DUMMY)));
    assert!(g1.edge(x1, z1, EdgeWhy::Call(Span::DUMMY)));
    assert!(!g1.edge(x1, y1, EdgeWhy::Call(Span::DUMMY)));
    assert!(!g1.edge(x1, z1, EdgeWhy::Call(Span::DUMMY)));

    let mut g2 = Graph::new();
    let (x2, y2, z2) = (g2.fresh(), g2.fresh(), g2.fresh());
    let b2 = g2.budget().used();
    assert!(g2.edge(x2, z2, EdgeWhy::Call(Span::DUMMY)));
    assert!(g2.edge(x2, y2, EdgeWhy::Call(Span::DUMMY)));
    assert!(!g2.edge(x2, y2, EdgeWhy::Call(Span::DUMMY)));
    assert!(!g2.edge(x2, z2, EdgeWhy::Call(Span::DUMMY)));

    assert_eq!(g1.budget().used() - b1, 4);
    assert_eq!(g2.budget().used() - b2, 4);
    assert_eq!(g1.edge_count(), 2);
    assert_eq!(g2.edge_count(), 2);
}

#[test]
fn units_equal_across_definition_and_handler_clause_orders() {
    let units_of = |src: &str| -> u64 {
        let front = driver::load("order.ker", src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "{}", checked.render());
        let (res, b) =
            termination::check_with_units(&checked.resolved, &checked.typed, &checked.sources, true);
        assert!(res.is_accepted(), "{res:?}");
        b.used
    };

    // Three definition orders for a nested-callable program.
    let n_feed = "fn feed(f: () -> Int, k: (() -> Int) -> Int) -> Int { k(f) }\n";
    let n_id = "fn id(f: () -> Int) -> () -> Int { f }\n";
    let n_run = "\
fn run(f0: () -> Int) -> Int {
  with f1 <- feed(id(f0))
  with f2 <- feed(id(f1))
  with f3 <- feed(id(f2))
  f3()
}
";
    let nu0 = units_of(&format!("{n_feed}{n_id}{n_run}"));
    let nu1 = units_of(&format!("{n_run}{n_feed}{n_id}"));
    let nu2 = units_of(&format!("{n_id}{n_run}{n_feed}"));
    assert_eq!([nu0, nu1, nu2], [nu0; 3], "nesting def order: {nu0} {nu1} {nu2}");

    // Three definition orders for a function-bearing compound program.
    let c_mk = "fn mk(f: () -> Int) -> { a: () -> Int, b: (Int, () -> Int) } { { a: f, b: (1, f) } }\n";
    let c_use = "fn use_rec(r: { a: () -> Int, b: (Int, () -> Int) }) -> Int { (r.a)() + (r.b.1)() }\n";
    let c_top = "fn top() -> Int { let r = mk(fn() { 1 }); use_rec(r) }\n";
    let cu0 = units_of(&format!("{c_mk}{c_use}{c_top}"));
    let cu1 = units_of(&format!("{c_top}{c_mk}{c_use}"));
    let cu2 = units_of(&format!("{c_use}{c_top}{c_mk}"));
    assert_eq!([cu0, cu1, cu2], [cu0; 3], "compound def order: {cu0} {cu1} {cu2}");

    // Three orders of clauses in one `handle` where each clause asks for the
    // same edges more than once (via `resume` and a shared local function).
    let h_pre = "\
effect E {
  multi op1(x: Int) -> Int
  multi op2(x: Int) -> Int
  multi op3(x: Int) -> Int
}
fn use_e() -> Int ! {E} {
  let a = op1(1)
  let b = op2(a)
  op3(b)
}
fn run(f: () -> Int) -> Int {
  handle use_e() {
";
    let c1 = "    op1(x) => { let _ = f(); let a = resume(x); resume(a) }\n";
    let c2 = "    op2(x) => { let _ = f(); let _ = f(); resume(x) }\n";
    let c3 = "    op3(x) => { let a = resume(x); let _ = f(); resume(a) }\n";
    let h_post = "  }\n}\n";
    let hu0 = units_of(&format!("{h_pre}{c1}{c2}{c3}{h_post}"));
    let hu1 = units_of(&format!("{h_pre}{c2}{c3}{c1}{h_post}"));
    let hu2 = units_of(&format!("{h_pre}{c3}{c1}{c2}{h_post}"));
    assert_eq!([hu0, hu1, hu2], [hu0; 3], "handler clause order: {hu0} {hu1} {hu2}");
}

#[test]
fn shared_var_writer_and_reader_charge_equal_units_in_both_orders() {
    let run = |src: &str| -> (bool, u64) {
        let front = driver::load("var_order.ker", src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "{}", checked.render());
        let (res, b) =
            termination::check_with_units(&checked.resolved, &checked.typed, &checked.sources, true);
        assert!(res.unsupported.is_empty(), "{res:?}");
        (res.is_accepted(), b.used)
    };

    // 1. Local functions sharing a `var` holding a function.
    let w_def = "  fn writer(f: () -> Int) { cb = f; 0 }\n";
    let r_def = "  fn reader() { cb() }\n";
    let local_pair = |a: &str, b: &str, calls: usize| {
        let mut s = String::from("fn one() -> Int { 1 }\nfn go() -> Int {\n  var cb: () -> Int = one\n");
        s.push_str(a);
        s.push_str(b);
        for _ in 0..calls {
            s.push_str("  let _ = writer(one)\n");
        }
        s.push_str("  reader()\n}\n");
        s
    };
    let (a1, u1) = run(&local_pair(w_def, r_def, 1));
    let (a2, u2) = run(&local_pair(r_def, w_def, 1));
    assert_eq!((a1, u1), (a2, u2), "local fn order: ({a1},{u1}) vs ({a2},{u2})");

    // 2. Writer called many times.
    let (ma1, mu1) = run(&local_pair(w_def, r_def, 25));
    let (ma2, mu2) = run(&local_pair(r_def, w_def, 25));
    assert_eq!((ma1, mu1), (ma2, mu2), "many writer calls: ({ma1},{mu1}) vs ({ma2},{mu2})");

    // 3. Clauses of one `handle` sharing a `var`.
    let h_pre = "\
effect RW {
  put(f: () -> Int) -> Int
  get() -> Int
}
fn one() -> Int { 1 }
fn body() -> Int ! {RW} { let _ = put(one); get() }
fn go() -> Int {
  var cb: () -> Int = one
  handle body() {
";
    let hc_w = "    put(f) => { cb = f; resume(0) }\n";
    let hc_r = "    get() => { resume(cb()) }\n";
    let h_post = "  }\n}\n";
    let (ha1, hu1) = run(&format!("{h_pre}{hc_w}{hc_r}{h_post}"));
    let (ha2, hu2) = run(&format!("{h_pre}{hc_r}{hc_w}{h_post}"));
    assert_eq!((ha1, hu1), (ha2, hu2), "handle clauses: ({ha1},{hu1}) vs ({ha2},{hu2})");

    // 4. Arms of one `match` sharing a `var` through local closures.
    let m_pre = "fn one() -> Int { 1 }\nfn go(k: Int) -> Int {\n  var cb: () -> Int = one\n  match k {\n";
    let ma_w = "    0 => { let w = fn(f: () -> Int) { cb = f; 0 }; w(one) },\n";
    let ma_r = "    1 => { let r = fn() { cb() }; r() },\n";
    let m_post = "    _ => 0\n  }\n}\n";
    let (xa1, xu1) = run(&format!("{m_pre}{ma_w}{ma_r}{m_post}"));
    let (xa2, xu2) = run(&format!("{m_pre}{ma_r}{ma_w}{m_post}"));
    assert_eq!((xa1, xu1), (xa2, xu2), "match arms: ({xa1},{xu1}) vs ({xa2},{xu2})");
}

#[test]
fn group_rounds_and_finished_graph_seed_pass_are_order_independent() {
    let run = |src: &str| {
        let front = driver::load("round_reach.ker", src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "{}", checked.render());
        let (res, b) =
            termination::check_with_units(&checked.resolved, &checked.typed, &checked.sources, true);
        assert!(res.unsupported.is_empty(), "{res:?}");
        let objs: Vec<_> =
            res.objections.iter().map(|o| (o.owner_name().to_string(), o.seed.kind, o.seed_line)).collect();
        (objs, b.used)
    };

    // 1. Two local functions linked through shared `var`s with a loop seed and
    //    many downstream uses charge equal units in both definition orders.
    let make_local = |first: &str, second: &str| {
        let mut s = String::from(
            "fn one() -> Int { 1 }\n\
             fn loopy() -> Int { while false {}; 1 }\n\
             fn go() -> Int {\n\
               var v3: () -> Int = one\n\
               var v4: () -> Int = one\n\
               fn pass(f: () -> Int) -> () -> Int { f }\n",
        );
        s.push_str(first);
        s.push_str(second);
        s.push_str("  v4 = relay(v3)\n  let r = feed(loopy)\n");
        for i in 0..20 {
            s.push_str(&format!("  var u{i}: () -> Int = r\n"));
        }
        s.push_str("  u0()\n}\n");
        s
    };
    let fn_feed = "  fn feed(f: () -> Int) -> () -> Int { v3 = f; pass(v4) }\n";
    let fn_relay = "  fn relay(g: () -> Int) -> () -> Int { g }\n";
    let (lo1, lu1) = run(&make_local(fn_feed, fn_relay));
    let (lo2, lu2) = run(&make_local(fn_relay, fn_feed));
    assert_eq!((lo1, lu1), (lo2, lu2));

    // 2. Same shape with the two bodies as clauses of one `handle`.
    let make_handle = |first: &str, second: &str| {
        let mut s = String::from(
            "effect Flow {\n\
               feed(f: () -> Int) -> () -> Int\n\
               relay(g: () -> Int) -> () -> Int\n\
             }\n\
             fn one() -> Int { 1 }\n\
             fn loopy() -> Int { while false {}; 1 }\n\
             fn go() -> Int {\n\
               var v3: () -> Int = one\n\
               var v4: () -> Int = one\n\
               fn pass(f: () -> Int) -> () -> Int { f }\n\
               let r = handle {\n\
                 let g = relay(v3)\n\
                 v4 = g\n\
                 feed(loopy)\n\
               } {\n",
        );
        s.push_str(first);
        s.push_str(second);
        s.push_str("  }\n");
        for i in 0..20 {
            s.push_str(&format!("  var u{i}: () -> Int = r\n"));
        }
        s.push_str("  u0()\n}\n");
        s
    };
    let hc_feed = "    feed(f) => { v3 = f; resume(pass(v4)) }\n";
    let hc_relay = "    relay(g) => { resume(g) }\n";
    let (ho1, hu1) = run(&make_handle(hc_feed, hc_relay));
    let (ho2, hu2) = run(&make_handle(hc_relay, hc_feed));
    assert_eq!((ho1, hu1), (ho2, hu2));

    // 3. Same shape with the two bodies as arms of one `match`.
    let make_match = |first: &str, second: &str| {
        let mut s = String::from(
            "fn one() -> Int { 1 }\n\
             fn loopy() -> Int { while false {}; 1 }\n\
             fn go(k: Int) -> Int {\n\
               var v3: () -> Int = one\n\
               var v4: () -> Int = one\n\
               fn pass(f: () -> Int) -> () -> Int { f }\n\
               let r = match k {\n",
        );
        s.push_str(first);
        s.push_str(second);
        s.push_str("    _ => one\n  }\n");
        for i in 0..20 {
            s.push_str(&format!("  var u{i}: () -> Int = r\n"));
        }
        s.push_str("  u0()\n}\n");
        s
    };
    let ma_feed = "    0 => { let c = fn(f: () -> Int) { v3 = f; pass(v4) }; c(loopy) },\n";
    let ma_relay = "    1 => { let e = fn(g: () -> Int) { g }; v4 = e(v3); one },\n";
    let (mo1, mu1) = run(&make_match(ma_feed, ma_relay));
    let (mo2, mu2) = run(&make_match(ma_relay, ma_feed));
    assert_eq!((mo1, mu1), (mo2, mu2));

    // 4. Two equally near loop seeds through local closures name the loop
    //    written earlier in the file in both closure definition orders.
    let tie_pre = "\
fn loop_a() -> Int { while false {}; 1 }
fn loop_b() -> Int { while false {}; 2 }
fn one() -> Int { 1 }
total fn run_it(f: total () -> Int) -> Int { f() }
fn go() -> Int {
  var cb = one
";
    let w_a = "  let wa = fn() { loop_a }\n";
    let w_b = "  let wb = fn() { loop_b }\n";
    let tie_post = "  cb = wa()\n  cb = wb()\n  run_it(cb)\n}\n";
    let (to1, tu1) = run(&format!("{tie_pre}{w_a}{w_b}{tie_post}"));
    let (to2, tu2) = run(&format!("{tie_pre}{w_b}{w_a}{tie_post}"));
    assert_eq!(to1, vec![("go".to_string(), ker::termination::graph::SeedKind::While, 1)]);
    assert_eq!((to1, tu1), (to2, tu2));
}

#[test]
fn plain_compounds_collapse_to_plain_while_named_types_and_params_stay_nodes() {
    use std::collections::BTreeMap;
    use std::rc::Rc;
    use ker::termination::graph::{Graph, QId};
    use ker::termination::qty::{ERow, QArg, QArgs, QRow, QTy};
    use ker::types::TyCon;

    let mut g = Graph::new();
    let mut plain_fields = BTreeMap::new();
    plain_fields.insert(".a".to_string(), QTy::Plain);
    plain_fields.insert(".b".to_string(), QTy::Plain);

    // All-Plain tuple, array, and closed record collapse to `QTy::Plain`.
    assert_eq!(QTy::tuple(vec![QTy::Plain, QTy::Plain], &mut g), QTy::Plain);
    assert_eq!(QTy::array(QTy::Plain, &mut g), QTy::Plain);
    assert_eq!(QTy::record(QRow { fields: plain_fields.clone(), tail: None }, &mut g), QTy::Plain);

    // Open records, `Param`, and named `Con` types do not collapse.
    let open_rec = QTy::record(QRow { fields: plain_fields, tail: Some(0) }, &mut g);
    assert!(matches!(open_rec, QTy::Record(..)), "{open_rec:?}");
    let param = QTy::param(0, &mut g);
    assert!(matches!(param, QTy::Param(p) if p.index() == 0), "{param:?}");
    let con = QTy::con(
        TyCon::Cont,
        QArgs { nodes: Rc::from([QArg::Ty(QTy::Plain)]), tys: Rc::from([]) },
        &mut g,
    );
    assert!(matches!(con, QTy::Con(_)), "{con:?}");

    // Compounds holding a non-Plain part (`Fn`, `Param`, or `Con`) do not collapse.
    let fn_qty = QTy::fn_ty(Vec::new(), QTy::Plain, QId::FINISHES, Rc::new(ERow::default()));
    for part in [fn_qty, param, con] {
        assert!(matches!(QTy::tuple(vec![QTy::Plain, part.clone()], &mut g), QTy::Tuple(..)));
        assert!(matches!(QTy::array(part.clone(), &mut g), QTy::Array(..)));
        let mut fields = BTreeMap::new();
        fields.insert(".a".to_string(), QTy::Plain);
        fields.insert(".f".to_string(), part);
        assert!(matches!(QTy::record(QRow { fields, tail: None }, &mut g), QTy::Record(..)));
    }
}

#[test]
fn plain_readers_check_the_inference_type() {
    use ker::ast::ExprKind;
    use ker::types::{Ty, TyCon};

    type Mutator = fn(&mut driver::Checked);

    fn replace_owner_tag_arg(checked: &mut driver::Checked, new_arg: Ty) {
        let base_tr = checked.resolved.traits.iter().find(|tr| tr.name == "Base").unwrap().id;
        let owner_imp = checked
            .resolved
            .impls
            .iter()
            .find(|i| i.trait_id == Some(base_tr))
            .unwrap()
            .id;
        let head = checked.typed.impl_heads.get_mut(&owner_imp).unwrap();
        let Ty::Fn(_, _, row) = &mut head.ty else { panic!("expected Fn head: {:?}", head.ty) };
        let Ty::RowExt(_, args, _) = row.as_mut() else { panic!("expected RowExt: {row:?}") };
        args[0] = new_arg;
    }

    let head_src = "\
effect Tag[a] { tag(x: a) -> Int }
trait Base[x] { type Out }
trait Sub[x] : Base[x] { total fn f(v: x) -> Out }
impl Base[() -> Int ! {Tag[(Int, Int)]}] { type Out = Int }
impl Sub[() -> Int ! {Tag[(Int, Int)]}] { fn f(v) { 1 } }
";

    let mutate_index_base_to_dict: Mutator = |checked| {
        let r = &checked.resolved;
        let dict_tid = r.std_type("Dict").unwrap();
        let d = r.defs.iter().find(|d| d.name == "f" && !r.modules[d.module].is_std()).unwrap();
        let tail = r.fn_decl(d.id).unwrap().body.tail.as_ref().unwrap();
        let ExprKind::Index(base, _) = &tail.kind else { panic!("expected Index") };
        checked
            .typed
            .expr_types
            .insert(base.id, Ty::Con(TyCon::Adt(dict_tid), vec![Ty::int(), Ty::int()]));
    };
    let mutate_owner_to_int: Mutator = |checked| replace_owner_tag_arg(checked, Ty::int());
    let mutate_owner_to_empty_tuple: Mutator =
        |checked| replace_owner_tag_arg(checked, Ty::Tuple(vec![]));

    let rows: &[(&str, &str, Mutator, &str)] = &[
        ("direct_index_plain_dict", "fn f(xs: Array[Int]) -> Int { xs[0] }\n", mutate_index_base_to_dict, "index_shape_mismatch"),
        ("owner_head_primitive_vs_tuple", head_src, mutate_owner_to_int, "owner_head_shape_mismatch"),
        ("owner_head_empty_tuple_vs_tuple", head_src, mutate_owner_to_empty_tuple, "owner_head_shape_mismatch"),
    ];

    for &(label, src, mutate, expected_kind) in rows {
        let front = driver::load("test.ker", src, &driver::no_loader);
        let mut checked = driver::check_labels_off(front);
        assert!(checked.ok(), "{label}: {}", checked.render());
        let ok_res = termination::check(&checked.resolved, &checked.typed, &checked.sources, true);
        assert!(ok_res.is_accepted(), "{label}: expected accepted, got {ok_res:?}");

        mutate(&mut checked);
        let bad_res = termination::check(&checked.resolved, &checked.typed, &checked.sources, true);
        let kinds: Vec<_> = bad_res.unsupported.iter().map(|u| u.kind).collect();
        assert_eq!(kinds, vec![expected_kind], "{label}: got {bad_res:?}");
    }
}

#[test]
fn plain_compounds_destructured_in_total_fn_are_accepted() {
    let src = "\
total fn take_apart(
    p: (Int, (Int, Int)),
    xs: Array[Int],
    ps: Array[(Int, Int)],
    r: { a: Int, b: Int },
) -> Int {
    let (x, (y, z)) = p;
    let p0 = p.0 + p.1.0 + p.1.1;
    let { a, b } = r;
    let r2 = { ..r, a: a + 1 };
    let rsum = r.a + r.b + r2.a + b;
    var ys = xs;
    var total_sum = p0 + rsum;
    if 0 < len(ys) {
        ys[0] = x + y + z;
        total_sum += ys[0]
    };
    for v in xs {
        total_sum += v
    };
    for (k, v) in ps {
        total_sum += k + v
    };
    total_sum
}
";
    let (_, res) = check_labels_off(src);
    assert!(res.is_accepted(), "expected accepted: {res:?}");
}

#[test]
fn compounds_with_functions_hold_marks_across_positions() {
    let pre = "fn spin() -> Int { while false {}; 1 }\nfn one() -> Int { 1 }\n";
    let cases: &[(&str, &str)] = &[
        // Tuple: pattern binding in `total fn`.
        ("total fn t() -> Int { let (f, _) = (spin, 1); f() }\n",
         "total fn t() -> Int { let (f, _) = (one, 1); f() }\n"),
        // Tuple: projection into a `total` slot.
        ("fn u() -> Int { let p = (1, spin); let g: total () -> Int = p.1; g() }\n",
         "fn u() -> Int { let p = (1, one); let g: total () -> Int = p.1; g() }\n"),
        // Array: direct indexing in `total fn`.
        ("total fn t() -> Int { let xs = [spin]; xs[0]() }\n",
         "total fn t() -> Int { let xs = [one]; xs[0]() }\n"),
        // Array: `for` element in `total fn`.
        ("total fn t() -> Int { var n = 0; for f in [spin] { n += f() }; n }\n",
         "total fn t() -> Int { var n = 0; for f in [one] { n += f() }; n }\n"),
        // Record: field projection in `total fn`.
        ("total fn t() -> Int { let r = { a: 1, f: spin }; (r.f)() }\n",
         "total fn t() -> Int { let r = { a: 1, f: one }; (r.f)() }\n"),
        // Record: update and pattern into a `total` slot.
        ("fn u() -> Int { let r = { a: 1, f: one }; let r2 = { ..r, f: spin }; let { f, .. } = r2; let g: total () -> Int = f; g() }\n",
         "fn u() -> Int { let r = { a: 1, f: one }; let r2 = { ..r, f: one }; let { f, .. } = r2; let g: total () -> Int = f; g() }\n"),
    ];
    for (bad, good) in cases {
        let owner = if bad.starts_with("total fn t") { "t" } else { "u" };
        assert_objection(&format!("{pre}{bad}"), &[owner], Some(SeedKind::While));
        let good_src = format!("{pre}{good}");
        assert!(check_labels_off(&good_src).1.is_accepted(), "expected accepted for:\n{good_src}");
    }
}

#[test]
fn head_requiring_finishing_fn_checked_across_calls_bounds_values_and_groups() {
    let pre = "fn spin() -> Int { while false {}; 1 }\ntrait Run[a] { total fn run(x: a) -> Int }\nimpl Run[total () -> Int] { fn run(x) { x() } }\n";
    for (body, owner) in [
        ("fn u() -> Int { run(spin) }\n", "u"),
        ("total fn f(x: a) -> Int where Run[a] { run(x) }\nfn u() -> Int { f(spin) }\n", "u"),
        ("fn f(x: a) -> Int where Run[a] { run(x) }\nfn g(x: a) -> Int where Run[a] { f(x) }\nfn u() -> Int { g(spin) }\n", "u"),
        ("fn f(x: a) -> Int where Run[a] { run(x) }\nfn u() -> Int { let h = f; h(spin) }\n", "u"),
        ("fn u() -> Int { let h = run; h(spin) }\n", "u"),
        ("fn u() -> Array[Int] { map([spin], run) }\n", "u"),
        ("fn f(x: a) -> Int where Run[a] { run(x) }\nfn u() -> Array[Int] { map([spin], f) }\n", "u"),
        ("fn u() -> Int { fn inner(x: a) -> Int where Run[a] { run(x) }; inner(spin) }\n", "u"),
        ("type N = Z | S(N)\nfn h(n: N, x: a) -> Int where Run[a] { match n { Z => run(x), S(m) => f(m) } }\nfn f(n: N) -> Int { h(n, spin) }\n", "f"),
    ] {
        assert_objection(&format!("{pre}{body}"), &[owner], Some(SeedKind::While));
    }
    for body in [
        "total fn t() -> Int { run(fn() { 1 }) }\n",
        "total fn f(x: a) -> Int where Run[a] { run(x) }\ntotal fn t() -> Int { f(fn() { 1 }) }\n",
        "total fn t() -> Array[Int] { map([fn() { 1 }], run) }\n",
    ] {
        let src = format!("{pre}{body}");
        assert!(check_labels_off(&src).1.is_accepted(), "expected accepted for:\n{src}");
    }
}

#[test]
fn returned_value_follows_head_marks_and_holds_use_mark() {
    for (src, owner, seed) in [
        ("trait Choose[a] { total fn choose(x: a, y: a) -> a }\nimpl Choose[() -> Int] { fn choose(x, y) { x } }\ntotal fn t() -> Int { choose(fn() { 1 }, fn() { 2 })() }\n", "t", SeedKind::WrittenFn),
        ("fn spin() -> Int { while false {}; 1 }\ntrait Choose[a] { total fn choose(x: a, y: a) -> a }\nimpl Choose[() -> Int] { fn choose(x, y) { spin } }\ntotal fn t() -> Int { choose(fn() { 1 }, fn() { 2 })() }\n", "t", SeedKind::WrittenFn),
        ("fn spin() -> Int { while false {}; 1 }\ntrait Mk1[a] { total fn mk1(n: Int) -> a }\nimpl Mk1[() -> Int] { fn mk1(n) { spin } }\nfn u() -> Int { let f: total () -> Int = mk1(1); f() }\n", "u", SeedKind::WrittenFn),
        ("fn spin() -> Int { while false {}; 1 }\ntrait Mk1[a] { total fn mk1(n: Int) -> a }\nimpl Mk1[() -> Int] { fn mk1(n) { spin } }\ntotal fn t(c: Bool) -> Int { let f = if c { mk1(1) } else { fn() { 1 } }; f() }\n", "t", SeedKind::WrittenFn),
        ("trait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[Int] { type Out = () -> Int\n  fn make(x) { fn() { x } } }\ntotal fn t() -> Int { make(1)() }\n", "t", SeedKind::WrittenFn),
    ] {
        assert_objection(src, &[owner], Some(seed));
    }
    for src in [
        "trait Choose[a] { total fn choose(x: a, y: a) -> a }\nimpl Choose[total () -> Int] { fn choose(x, y) { x } }\ntotal fn t() -> Int { choose(fn() { 1 }, fn() { 2 })() }\n",
        "trait Choose[a] { total fn choose(x: a, y: a) -> a }\nimpl Choose[() -> Int ! e] { fn choose(x, y) { x } }\ntotal fn t() -> Int { choose(fn() { 1 }, fn() { 2 })() }\n",
        "trait Mk1[a] { total fn mk1(n: Int) -> a }\nimpl Mk1[total () -> Int] { fn mk1(n) { fn() { n } } }\ntotal fn t(c: Bool) -> Int { let f = if c { mk1(1) } else { fn() { 1 } }; f() }\n",
        "trait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[Int] { type Out = total () -> Int\n  fn make(x) { fn() { x } } }\ntotal fn t() -> Int { make(1)() }\n",
        // Plain head does not change the handed-over value.
        "trait Run[a] { total fn run(x: a) -> Int }\nimpl Run[() -> Int] { fn run(x) { 2 } }\ntotal fn t(k: () -> Int ! {}) -> Int { run(k) + k() }\n",
        "fn spin() -> Int { while false {}; 1 }\ntrait Run[a] { total fn run(x: a) -> Int }\nimpl Run[() -> Int] { fn run(x) { 2 } }\ntotal fn t() -> Int { run(spin) }\n",
    ] {
        assert!(check_labels_off(src).1.is_accepted(), "expected accepted for:\n{src}");
    }
}

#[test]
fn associated_types_in_projections_equations_and_head_params() {
    for (src, owner, seed) in [
        ("trait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[Int] { type Out = () -> Int\n  fn make(x) { fn() { x } } }\ntotal fn f(x: a) -> a::Out where Src[a] { make(x) }\ntotal fn t() -> Int { f(1)() }\n", "t", SeedKind::WrittenFn),
        ("trait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[Int] { type Out = () -> Int\n  fn make(x) { fn() { x } } }\ntotal fn f(x: a) -> o where Src[a, Out = o] { make(x) }\ntotal fn t() -> Int { f(1)() }\n", "t", SeedKind::WrittenFn),
        ("fn spin() -> Int { while false {}; 1 }\ntrait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[Int] { type Out = total () -> Int\n  fn make(x) { fn() { x } } }\nfn f(x: a, y: a::Out) -> Int where Src[a] { 1 }\nfn u() -> Int { f(1, spin) }\n", "u", SeedKind::While),
        ("fn spin() -> Int { while false {}; 1 }\ntrait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[() -> Int ! e] { type Out = () -> Int ! e\n  fn make(x) { x } }\ntotal fn t() -> Int { make(spin)() }\n", "t", SeedKind::While),
        ("fn spin() -> Int { while false {}; 1 }\ntype W[t] = W(t)\ntrait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[W[b]] { type Out = b\n  fn make(x) { let W(y) = x; y } }\ntotal fn t() -> Int { make(W(spin))() }\n", "t", SeedKind::While),
        ("type C = C(Int)\nimpl Iterator[C] { type Item = () -> Int\n  fn next(self) { None } }\nimpl Iterable[C] { type Item = total () -> Int\n  type Iter = C\n  fn iter(self) { self } }\nfn first(xs: c) -> Option[x] where Iterable[c, Item = x, Iter = i], Iterator[i, Item = x] { match next(iter(xs)) { Some((y, _)) => Some(y), None => None } }\nfn u() -> Int { match first(C(1)) { Some(f) => 1, None => 0 } }\n", "u", SeedKind::WrittenFn),
        ("trait Src[a] { type Out\n  total fn make(x: a) -> Out }\ntrait Run[a] { total fn run(x: a) -> Int }\nimpl Src[Int] { type Out = () -> Int\n  fn make(x) { fn() { while false {}; x } } }\nimpl Run[total () -> Int] { fn run(x) { x() } }\nfn f(x: a) -> Int where Src[a], Run[a::Out] { run(make(x)) }\nfn u() -> Int { f(1) }\n", "u", SeedKind::WrittenFn),
        ("trait Src[a] { type Out\n  total fn make(x: a) -> Out }\ntrait Run[a] { total fn run(x: a) -> Int }\nimpl Src[Int] { type Out = () -> Int\n  fn make(x) { fn() { while false {}; x } } }\nimpl Run[total () -> Int] { fn run(x) { x() } }\nfn f(x) { run(make(x)) }\nfn u() -> Int { f(1) }\n", "u", SeedKind::WrittenFn),
        ("trait Src[a] { type Out\n  total fn make(x: a) -> Out }\ntrait Run[a] { total fn run(x: a) -> Int }\nimpl Src[Int] { type Out = () -> Int\n  fn make(x) { fn() { while false {}; x } } }\nimpl Run[total () -> Int] { fn run(x) { x() } }\nfn f(x: a) -> Int where Src[a], Run[a::Out] { run(make(x)) }\nfn g(x: b) -> Int where Src[b], Run[b::Out] { f(x) }\nfn u() -> Int { g(1) }\n", "u", SeedKind::WrittenFn),
    ] {
        assert_objection(src, &[owner], Some(seed));
    }
    for src in [
        "trait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[Int] { type Out = total () -> Int\n  fn make(x) { fn() { x } } }\ntotal fn f(x: a) -> a::Out where Src[a] { make(x) }\ntotal fn t() -> Int { f(1)() }\n",
        "type W[t] = W(t)\ntrait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[W[b]] { type Out = b\n  fn make(x) { let W(y) = x; y } }\ntotal fn t() -> Int { make(W(fn() { 1 }))() }\n",
        "trait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[() -> Int ! e] { type Out = () -> Int ! e\n  fn make(x) { x } }\ntotal fn t() -> Int { make(fn() { 1 })() }\n",
    ] {
        assert!(check_labels_off(src).1.is_accepted(), "expected accepted for:\n{src}");
    }
}

#[test]
fn goals_of_impls_and_supertraits() {
    let nested = "fn spin() -> Int { while false {}; 1 }\ntrait Run[a] { total fn run(x: a) -> Int }\nimpl Run[total () -> Int] { fn run(x) { x() } }\nimpl Run[Array[b]] where Run[b] { fn run(xs) { var n = 0; for x in xs { n += run(x) }; n } }\n";
    for body in [
        "fn u() -> Int { run([spin]) }\n",
        "fn u() -> Int { run([[spin]]) }\n",
        "fn f(x: a) -> Int where Run[a] { run([x]) }\nfn u() -> Int { f(spin) }\n",
    ] {
        assert_objection(&format!("{nested}{body}"), &["u"], Some(SeedKind::While));
    }
    assert!(check_labels_off(&format!("{nested}total fn t() -> Int {{ run([fn() {{ 1 }}]) }}\n")).1.is_accepted());

    for (src, owner, seed) in [
        ("fn spin() -> Int { while false {}; 1 }\ntrait Run[a] { total fn run(x: a) -> Int }\ntrait Sub[a] : Run[a] { total fn sub1(x: a) -> Int }\nimpl Run[total () -> Int] { fn run(x) { x() } }\nimpl Sub[total () -> Int] { fn sub1(x) { 1 } }\nfn f(x: a) -> Int where Sub[a] { run(x) }\nfn u() -> Int { f(spin) }\n", "u", SeedKind::While),
        ("fn spin() -> Int { while false {}; 1 }\ntrait Run[a] { total fn run(x: a) -> Int }\ntrait Sub[a] : Run[a] { total fn sub1(x: a) -> Int }\nimpl Run[total () -> Int] { fn run(x) { x() } }\nimpl Sub[() -> Int] { fn sub1(x) { 1 } }\nfn f(x: a) -> Int where Sub[a] { run(x) }\nfn u() -> Int { f(spin) }\n", "u", SeedKind::While),
        ("fn spin() -> Int { while false {}; 1 }\ntrait Run[a] { total fn run(x: a) -> Int }\nimpl Run[Option[total () -> Int]] { fn run(x) { match x { Some(k) => k(), None => 0 } } }\nfn f(x: a) -> Int where Run[Option[a]] { run(Some(x)) }\nfn u() -> Int { f(spin) }\n", "u", SeedKind::While),
        ("fn spin() -> Int { while false {}; 1 }\ntrait Run[a] { total fn run(x: a) -> Int }\ntrait Sub[a] : Run[a] { total fn sub1(x: a) -> Int { run(x) } }\nimpl Run[total () -> Int] { fn run(x) { x() } }\nimpl Sub[() -> Int] { }\nfn u() -> Int { sub1(spin) }\n", "u", SeedKind::While),
        ("fn spin() -> Int { while false {}; 1 }\ntrait Run[a] { total fn run(x: a) -> Int }\ntrait Sub[a] : Run[a] { total fn sub1(x: a) -> Int }\nimpl Run[total () -> Int] { fn run(x) { x() } }\nimpl Sub[() -> Int] { fn sub1(x) { run(x) } }\n", "Sub.sub1", SeedKind::WrittenFn),
    ] {
        assert_objection(src, &[owner], Some(seed));
    }
    assert!(check_labels_off("trait Run[a] { total fn run(x: a) -> Int }\ntrait Sub[a] : Run[a] { total fn sub1(x: a) -> Int }\nimpl Run[total () -> Int] { fn run(x) { x() } }\nimpl Sub[() -> Int] { fn sub1(x) { 1 } }\ntotal fn t() -> Int { run(fn() { 1 }) }\n").1.is_accepted());
}

#[test]
fn parts_of_a_head_tuple_data_shared_var_and_effect_row() {
    for (src, owner) in [
        ("fn spin() -> Int { while false {}; 1 }\ntrait Run[a] { total fn run(x: a) -> Int }\nimpl Run[(total () -> Int, Int)] { fn run(x) { let (k, _) = x; k() } }\nfn u() -> Int { run((spin, 1)) }\n", "u"),
        ("fn spin() -> Int { while false {}; 1 }\ntype W[t] = W(t)\ntrait Run[a] { total fn run(x: a) -> Int }\nimpl Run[W[total () -> Int]] { fn run(x) { let W(k) = x; k() } }\nfn u() -> Int { run(W(spin)) }\n", "u"),
        ("fn spin() -> Int { while false {}; 1 }\ntrait Pr[a] { type One\n  total fn pr(x: a) -> One }\nimpl Pr[(b, b)] { type One = b\n  fn pr(x) { x.0 } }\ntotal fn t() -> Int { pr((fn() { 1 }, spin))() }\n", "t"),
        ("fn spin() -> Int { while false {}; 1 }\ntype Task[e] = Task(() -> Int ! e)\ntrait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[Task[e]] { type Out = Task[e]\n  fn make(x) { x } }\nfn u() -> Int { let Task(k) = make(Task(spin)); let r: total () -> Int = k; r() }\n", "u"),
        ("fn spin() -> Int { while false {}; 1 }\ntype Task[e] = Task(() -> Int ! e)\ntrait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[Task[e]] { type Out = Task[e]\n  fn make(x) { x } }\nfn f(x: a) -> a::Out where Src[a] { make(x) }\nfn u() -> Int { let Task(k) = f(Task(spin)); let r: total () -> Int = k; r() }\n", "u"),
    ] {
        assert_objection(src, &[owner], Some(SeedKind::While));
    }
    for src in [
        "type W[t] = W(t)\ntrait Run[a] { total fn run(x: a) -> Int }\nimpl Run[W[total () -> Int]] { fn run(x) { let W(k) = x; k() } }\ntotal fn t() -> Int { run(W(fn() { 1 })) }\n",
        "trait Pr[a] { type One\n  total fn pr(x: a) -> One }\nimpl Pr[(b, b)] { type One = b\n  fn pr(x) { x.0 } }\ntotal fn t() -> Int { pr((fn() { 1 }, fn() { 2 }))() }\n",
        "type Task[e] = Task(() -> Int ! e)\ntrait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[Task[e]] { type Out = Task[e]\n  fn make(x) { x } }\nfn u() -> Int { let Task(k) = make(Task(fn() { 1 })); let r: total () -> Int = k; r() }\n",
    ] {
        assert!(check_labels_off(src).1.is_accepted(), "expected accepted for:\n{src}");
    }
}

#[test]
fn operators_eq_interp_index_dict_key_and_library_bound_at_fn_types() {
    for (src, owner, seed) in [
        ("fn spin() -> Int { while false {}; 1 }\ntype W[t] = W(t)\nimpl Add[W[() -> Int ! e]] { fn add(x, y) { x } }\ntotal fn t() -> Int { let W(k) = W(fn() { 1 }) + W(spin); k() }\n", "t", SeedKind::While),
        ("fn spin() -> Int { while false {}; 1 }\ntype W[t] = W(t)\nimpl Eq[W[total () -> Int]] { fn eq(x, y) { let W(a) = x; let W(b) = y; a() == b() } }\nfn u() -> Bool { W(spin) == W(fn() { 1 }) }\n", "u", SeedKind::While),
        ("fn spin() -> Int { while false {}; 1 }\ntype W[t] = W(t)\nimpl Show[W[total () -> Int]] { fn show(x) { let W(a) = x; \"{a()}\" } }\nfn u() -> String { \"{W(spin)}\" }\n", "u", SeedKind::While),
        ("fn spin() -> Int { while false {}; 1 }\ntype W[t] = W(t)\nimpl Show[W[total () -> Int]] { fn show(x) { let W(a) = x; \"{a()}\" } }\nfn g(x: a) -> String where Display[a] { \"{x}\" }\nfn u() -> String { g(W(spin)) }\n", "u", SeedKind::While),
        ("type M2 = M2(Int)\nimpl Index[M2] { type Key = Int\n  type Val = () -> Int\n  fn index(self, k) { fn() { 1 } }\n  fn has(self, k) { true } }\nfn u(m: M2) -> Int { let f: total () -> Int = m[0]; f() }\n", "u", SeedKind::WrittenFn),
        ("fn spin() -> Int { while false {}; 1 }\ntype M2 = M2(Int)\nimpl Index[M2] { type Key = Int\n  type Val = total () -> Int\n  fn index(self, k) { fn() { 1 } }\n  fn has(self, k) { true } }\nimpl IndexSet[M2] { fn set_at(self, k, v) { self } }\nfn u(m: M2) -> Int { var n = m; n[0] = spin; 1 }\n", "u", SeedKind::While),
        ("fn spin() -> Int { while false {}; 1 }\ntype M3[g] = M3(g)\nimpl Index[M3[g]] { type Key = Int\n  type Val = g\n  fn index(self, k) { let M3(f) = self; f }\n  fn has(self, k) { true } }\nimpl IndexSet[M3[g]] { fn set_at(self, k, v) { M3(v) } }\ntype P3[g] = P3(g)\nimpl Index[P3[g]] { type Key = Int\n  type Val = g\n  fn index(self, k) { let P3(m) = self; m }\n  fn has(self, k) { true } }\nimpl IndexSet[P3[g]] { fn set_at(self, k, v) { P3(v) } }\nfn u() -> Int { var p = P3(M3(fn() { 1 })); p[0][0] = spin; let P3(M3(f)) = p; let r: total () -> Int = f; r() }\n", "u", SeedKind::While),
        ("fn spin() -> Int { while false {}; 1 }\ntype M3[g] = M3(g)\nimpl Index[M3[g]] { type Key = Int\n  type Val = g\n  fn index(self, k) { let M3(f) = self; f }\n  fn has(self, k) { true } }\nimpl IndexSet[M3[g]] { fn set_at(self, k, v) { M3(v) } }\nfn u(q: M3[() -> Int]) -> Int { let r: total () -> Int = fn() { var m = q; m[spin()] = fn() { 1 }; 1 }; r() }\n", "u", SeedKind::While),
        ("fn spin() -> Int { while false {}; 1 }\ntype W[t] = W(t)\nimpl Ord[W[total () -> Int]] { fn cmp(x, y) { let W(a) = x; if a() == 1 { Equal } else { Less } } }\nfn u() -> Int { let d = [W(spin): 1]; len(d) }\n", "u", SeedKind::While),
        ("type W[t] = W(t)\nimpl Ord[W[total () -> Int]] { fn cmp(x, y) { Equal } }\nfn u(d: Dict[W[() -> Int], Int]) -> Int { d[W(fn() { 1 })] }\n", "u", SeedKind::WrittenFn),
        ("type W[t] = W(t)\nimpl Ord[W[total () -> Int]] { fn cmp(x, y) { Equal } }\nfn u(d: Dict[W[() -> Int], Int]) -> Int { var e = d; e[W(fn() { 1 })] = 2; 1 }\n", "u", SeedKind::WrittenFn),
        ("fn spin() -> Int { while false {}; 1 }\ntype W[t] = W(t)\nimpl Ord[W[total () -> Int]] { fn cmp(x, y) { let W(a) = x; let _ = a(); Equal } }\nfn u(d: Dict[W[total () -> Int], Int]) -> Int { d[W(spin)] }\n", "u", SeedKind::While),
        ("fn spin() -> Int { while false {}; 1 }\ntype W[t] = W(t)\nimpl Ord[W[total () -> Int]] { fn cmp(x, y) { Equal } }\nfn u() -> Int { len(sort([W(spin)])) }\n", "u", SeedKind::While),
    ] {
        assert_objection(src, &[owner], Some(seed));
    }
    for src in [
        "type W[t] = W(t)\nimpl Add[W[() -> Int ! e]] { fn add(x, y) { x } }\ntotal fn t() -> Int { let W(k) = W(fn() { 1 }) + W(fn() { 2 }); k() }\n",
        "type W[t] = W(t)\nimpl Eq[W[total () -> Int]] { fn eq(x, y) { let W(a) = x; let W(b) = y; a() == b() } }\ntotal fn t() -> Bool { W(fn() { 1 }) == W(fn() { 2 }) }\n",
        "type W[t] = W(t)\nimpl Show[W[total () -> Int]] { fn show(x) { let W(a) = x; \"{a()}\" } }\ntotal fn t() -> String { \"{W(fn() { 1 })}\" }\n",
        "type W[t] = W(t)\nimpl Ord[W[total () -> Int]] { fn cmp(x, y) { Equal } }\nfn u(d: Dict[W[total () -> Int], Int]) -> Int { d[W(fn() { 1 })] }\n",
        "type M3[g] = M3(g)\nimpl Index[M3[g]] { type Key = Int\n  type Val = g\n  fn index(self, k) { let M3(f) = self; f }\n  fn has(self, k) { true } }\nimpl IndexSet[M3[g]] { fn set_at(self, k, v) { M3(v) } }\ntype P3[g] = P3(g)\nimpl Index[P3[g]] { type Key = Int\n  type Val = g\n  fn index(self, k) { let P3(m) = self; m }\n  fn has(self, k) { true } }\nimpl IndexSet[P3[g]] { fn set_at(self, k, v) { P3(v) } }\nfn u() -> Int { var p = P3(M3(fn() { 1 })); p[0][0] = fn() { 2 }; let P3(M3(f)) = p; let r: total () -> Int = f; r() }\n",
    ] {
        assert!(check_labels_off(src).1.is_accepted(), "expected accepted for:\n{src}");
    }
}

#[test]
fn for_over_dict_and_never_arriving_collection() {
    assert_objection(
        "total fn t(d: Dict[Int, () -> Int]) -> Int { var n = 0; for (k, f) in d { n += f() }; n }\n",
        &["t"],
        Some(SeedKind::WrittenFn),
    );
    for src in [
        "total fn t(d: Dict[Int, total () -> Int]) -> Int { var n = 0; for (k, f) in d { n += f() }; n }\n",
        "total fn t(d: Dict[Int, () -> Int]) -> Int { var n = 0; for (k, f) in d { n += k }; n }\n",
        // A collection that never arrives is read from its recorded type.
        "fn u(ds: Array[Dict[Int, () -> Int]]) -> Int { let d = { return 1 }; let _ = [ds[0], d]; for (_, f) in d { let _ = f() }; 2 }\n",
    ] {
        assert!(check_labels_off(src).1.is_accepted(), "expected accepted for:\n{src}");
    }
}

#[test]
fn iter_next_uses_stay_apart_and_handed_in_loop_reaches_caller() {
    for (src, owner) in [
        ("fn spin() -> Int { while false {}; 1 }\nfn u() -> Int { let g: total () -> Int = match next(iter([spin])) { Some((f, _)) => f, None => fn() { 1 } }; g() }\n", "u"),
        ("fn spin() -> Int { while false {}; 1 }\ntrait Run[a] { total fn run(x: a) -> Int }\nimpl Run[total () -> Int] { fn run(x) { x() } }\nfn u() -> Int { run(fn() { 1 }) + run(spin) }\ntotal fn t() -> Int { run(fn() { 1 }) }\n", "u"),
        ("fn spin() -> Int { while false {}; 1 }\ntrait Run[a] { total fn run(x: a) -> Int }\nimpl Run[total () -> Int] { fn run(x) { x() } }\ntotal fn t(cb) { run(cb) }\ntotal fn g() -> Int { t(spin) }\n", "g"),
    ] {
        assert_objection(src, &[owner], Some(SeedKind::While));
    }
    for src in [
        "fn u() -> Int { let g: total () -> Int = match next(iter([fn() { 2 }])) { Some((f, _)) => f, None => fn() { 1 } }; g() }\n",
        "trait Run[a] { total fn run(x: a) -> Int }\nimpl Run[total () -> Int] { fn run(x) { x() } }\ntotal fn t(cb) { run(cb) }\ntotal fn g() -> Int { t(fn() { 1 }) }\n",
    ] {
        assert!(check_labels_off(src).1.is_accepted(), "expected accepted for:\n{src}");
    }
}

#[test]
fn for_loop_over_bounded_and_user_collections_objects_in_total_fn() {
    for src in [
        "total fn t(xs: c) -> Int where Iterable[c] { var n = 0; for x in xs { n += 1 }; n }\n",
        "type C = C(Int)\nimpl Iterator[C] { type Item = Int\n  fn next(self) { None } }\nimpl Iterable[C] { type Item = Int\n  type Iter = C\n  fn iter(self) { self } }\ntotal fn t() -> Int { var n = 0; for x in C(1) { n += x }; n }\n",
    ] {
        assert_objection(src, &["t"], Some(SeedKind::ForLoop));
    }
}

#[test]
fn impl_where_clause_marks_at_uses_methods_and_supertrait_equations() {
    for src in [
        // Impl equation on its own head, satisfied by method body.
        "trait Origin[a] { type Product\n  total fn fetch(x: a) -> Product }\ntrait Derived[a] : Origin[a] { total fn again(x: a) -> Product }\ntype W[t] = W(t)\nimpl Derived[W[a]] where Origin[W[a], Product = total () -> Int] { fn again(x) { fn() { 1 } } }\n",
        // Impl bound met by caller's matching bound.
        "trait Src[a] { type Out\n  total fn make(x: a) -> Out }\ntrait Run[a] { total fn run(x: a) -> Int }\ntype W[t] = W(t)\nimpl Run[W[a]] where Src[a, Out = total () -> Int] { fn run(x) { let W(y) = x; make(y)() } }\nfn h(x: a) -> Int where Src[a, Out = total () -> Int] { run(W(x)) }\n",
        // Bound on compound part passed through impl.
        "type P[t] = P(t)\ntrait Run[a] { total fn run(x: a) -> Int }\nimpl Run[P[t]] where Run[t] { fn run(x) { let P(y) = x; run(y) } }\nimpl Run[total () -> Int] { fn run(k) { k() } }\nfn f(k: () -> Int ! e) -> Int where Run[P[() -> Int ! e]] { run(P(k)) }\nfn u() -> Int { f(fn() { 1 }) }\n",
    ] {
        assert!(check_labels_off(src).1.is_accepted(), "expected accepted for:\n{src}");
    }
    for (src, owner, seed) in [
        // Impl bound with `total` equation broken by selected `Src[Int]`.
        (
            "trait Src[a] { type Out\n  total fn make(x: a) -> Out }\ntrait Run[a] { total fn run(x: a) -> Int }\ntype W[t] = W(t)\nimpl Src[Int] { type Out = () -> Int\n  fn make(x) { fn() { while false {}; x } } }\nimpl Run[total () -> Int] { fn run(x) { x() } }\nimpl Run[W[a]] where Src[a, Out = total () -> Int] { fn run(x) { let W(y) = x; make(y)() } }\nfn u() -> Int { run(W(1)) }\n",
            "u",
            SeedKind::WrittenFn,
        ),
        // Impl equation on its own head broken by a looping method body.
        (
            "trait Origin[a] { type Product\n  total fn fetch(x: a) -> Product }\ntrait Derived[a] : Origin[a] { total fn again(x: a) -> Product }\ntype W[t] = W(t)\nimpl Derived[W[a]] where Origin[W[a], Product = total () -> Int] { fn again(x) { fn() { while false {}; 1 } } }\n",
            "Derived.again",
            SeedKind::While,
        ),
        // Impl bound sharing an effect-row variable with its head and associated type.
        (
            "trait Src[a] { type Out\n  total fn make(x: a) -> Out }\nimpl Src[Int] { type Out = () -> Int\n  fn make(x) { fn() { while false {}; x } } }\ntrait Get[a] { type R\n  total fn get(x: a) -> R }\ntype J[a, e] = J(a, () -> Int ! e)\nimpl Get[J[a, e]] where Src[a, Out = () -> Int ! e] { type R = () -> Int ! e\n  fn get(x) { let J(y, _) = x; make(y) } }\ntotal fn u() -> Int { get(J(1, fn() { 2 }))() }\n",
            "u",
            SeedKind::WrittenFn,
        ),
        // Impl bound met by a weaker plain bound in the caller.
        (
            "trait Src[a] { type Out\n  total fn make(x: a) -> Out }\ntrait Run[a] { total fn run(x: a) -> Int }\ntype W[t] = W(t)\nimpl Run[W[a]] where Src[a, Out = total () -> Int] { fn run(x) { let W(y) = x; make(y)() } }\nfn h(x: a) -> Int where Src[a, Out = () -> Int] { run(W(x)) }\n",
            "h",
            SeedKind::WrittenFn,
        ),
        // Plain equation on impl head run inside a total method.
        (
            "trait Src[a] { type Out\n  total fn make(x: a) -> Out }\ntrait Run[a] { total fn run(x: a) -> Int }\ntype W[t] = W(t)\nimpl Run[W[a]] where Src[a, Out = () -> Int] { fn run(x) { let W(y) = x; make(y)() } }\n",
            "Run.run",
            SeedKind::WrittenFn,
        ),
        // Impl method hands its own loop into a bound equation at an open row.
        (
            "fn spin() -> Int { while false {}; 1 }\ntrait Put[a] { type In\n  total fn put(x: a, k: In) -> Int }\ntrait Run[a] { total fn run(x: a) -> Int }\ntype J[a, e] = J(a, () -> Int ! e)\nimpl Run[J[a, e]] where Put[a, In = () -> Int ! e] { fn run(x) { let J(y, _) = x; put(y, spin) } }\n",
            "Run.run",
            SeedKind::While,
        ),
        // Plain-head structural impl with a carrying `where` clause checked at a direct call.
        (
            "fn plain() -> Int { 1 }\ntrait Give[a] { type Out\n  total fn give(x: a) -> Out }\nimpl Give[Int] { type Out = () -> Int\n  fn give(x) { plain } }\ntype Box1[a] = Box1(a)\nimpl Show[Box1[a]] where Give[a, Out = total () -> Int] { fn show(x) { let Box1(v) = x; let f = give(v); \"{f()}\" } }\ntotal fn go() -> String { show(Box1(1)) }\n",
            "go",
            SeedKind::WrittenFn,
        ),
    ] {
        assert_objection(src, &[owner], Some(seed));
    }
    // Plain-head structural impl with a carrying `where` clause reached behind a derived instance.
    let hidden_where = "\
fn plain() -> Int { 1 }
trait Give[a] { type Out
  total fn give(x: a) -> Out }
impl Give[Int] { type Out = () -> Int
  fn give(x) { plain } }
type Box1[a] = Box1(a)
impl Show[Box1[a]] where Give[a, Out = total () -> Int] { fn show(x) { let Box1(v) = x; let f = give(v); \"{f()}\" } }
total fn go() -> String { show([Box1(1)]) }
";
    assert_eq!(reports(hidden_where), [("derived_fn_instance", 8)]);

    // Carrying `where` clause on a given `Iterator` impl reached behind a derived instance.
    let hidden_given_where = "\
total fn ok() -> Int { 1 }
trait Give[a] { type Out
  total fn give(x: a) -> Out }
impl Give[Int] { type Out = total () -> Int
  fn give(x) { ok } }
type Bag = Bag(Int)
type BagIt = BagIt(Int)
impl Iterator[BagIt] where Give[Int, Out = total () -> Int] {
  type Item = Int
  fn next(self) { let _ = give(1)(); None }
}
impl Iterable[Bag] {
  type Item = Int
  type Iter = BagIt
  fn iter(self) { BagIt(0) }
}
impl Show[Bag] where Iterable[Bag] {
  fn show(x) { let _ = iter(x); \"b\" }
}
total fn go() -> String { show([Bag(1)]) }
";
    assert_eq!(reports(hidden_given_where), [("derived_fn_instance", 20)]);
}

#[test]
fn error_conversions_holding_functions() {
    let pre = "fn spin() -> Int { while false {}; 1 }\ntype W[t] = W(t)\nimpl ToError[W[total () -> Int]] { fn to_error(self) { let W(k) = self; to_error(\"{k()}\") } }\n";
    for (body, owner, seed) in [
        ("fn u() -> Int ! Throw[Error] { throw(W(spin)) }\n", "u", SeedKind::While),
        ("fn u(r: Result[Int, W[() -> Int]]) -> Int ! Throw[Error] { r? }\n", "u", SeedKind::WrittenFn),
        ("fn thrower() { throw(W(spin)); 1 }\nfn u() -> Int ! Throw[Error] { thrower() }\n", "u", SeedKind::While),
        ("fn h(k) -> Int ! Throw[Error] { throw(W(k)) }\nfn g() -> Int ! Throw[Error] { h(spin) }\n", "g", SeedKind::While),
    ] {
        assert_objection(&format!("{pre}{body}"), &[owner], Some(seed));
    }
    for src in [
        format!("{pre}fn u() -> Int ! Throw[Error] {{ throw(W(fn() {{ 1 }})) }}\n"),
        format!("{pre}fn u(r: Result[Int, W[total () -> Int]]) -> Int ! Throw[Error] {{ r? }}\n"),
        "fn spin() -> Int { while false {}; 1 }\ntype W[t] = W(t)\nimpl ToError[W[() -> Int]] { fn to_error(self) { to_error(\"w\") } }\ntotal fn t() -> Int ! Throw[Error] { throw(W(spin)) }\n".to_string(),
    ] {
        assert!(check_labels_off(&src).1.is_accepted(), "expected accepted for:\n{src}");
    }
}

#[test]
fn local_fn_scheme_goals_in_scheme_order_track_container_functions() {
    assert_objection(
        "fn spin() -> Int { while false {}; 1 }\ntotal fn go() -> Int {\n  total fn pick(xs, k) { if has(xs, k) { Some(index(xs, k)) } else { None } }\n  match pick([spin], 0) { Some(f) => f(), None => 0 }\n}\n",
        &["go"],
        Some(SeedKind::While),
    );
    let take = "total fn take(xs, key) { if has(xs,key) { Some(index(xs,key)) } else { None } }";
    for (decl, arg, use_x) in [
        ("type Box[a] = Box(a)\n", "[Box(seed)]", "{ let Box(f) = x; f() }"),
        ("", "[seed]", "x()"),
        ("type Box[a] = Box(a)\n", "[Box(Some(seed))]", "{ let Box(y) = x; match y { Some(f) => f(), None => 0 } }"),
        ("", "[Some(seed)]", "match x { Some(f) => f(), None => 0 }"),
        ("", "[{f: seed}]", "(x.f)()"),
        ("", "[Ok(seed)]", "match x { Ok(f) => f(), Err(_) => 0 }"),
        ("type Task[e] = Task(() -> Int ! e)\n", "[Task(seed)]", "{ let Task(f) = x; f() }"),
        ("", "[(2, seed)]", "(x.1)()"),
    ] {
        let mk = |body: &str| {
            format!(
                "{decl}fn seed() -> Int {{ {body} }}\ntotal fn demand() -> Int {{ {take}; match take({arg}, 0) {{ Some(x) => {use_x}, None => 0 }} }}\n"
            )
        };
        assert_objection(&mk("while false {}; 1"), &["demand"], Some(SeedKind::While));
        assert!(check_labels_off(&mk("1")).1.is_accepted());
    }
}

#[test]
fn derived_instances_follow_parts_into_fields_containers_and_library_types() {
    let show_w = "\
fn spin() -> Int { while false {}; 1 }
fn one() -> Int { 1 }
type W[t] = W(t)
impl Show[W[total () -> Int]] { fn show(x) { let W(a) = x; \"{a()}\" } }
";
    let eq_w = "\
fn spin() -> Int { while false {}; 1 }
fn one() -> Int { 1 }
type W[t] = W(t)
impl Eq[W[total () -> Int]] { fn eq(x, y) { let W(a) = x; let W(b) = y; a() == b() } }
";
    let ord_w = "\
fn spin() -> Int { while false {}; 1 }
fn one() -> Int { 1 }
type W[t] = W(t)
impl Ord[W[total () -> Int]] { fn cmp(x, y) { let W(a) = x; let W(b) = y; cmp(a(), b()) } }
";
    // Each pair: (objecting program, seed kind, accepted twin).
    let pairs: &[(&str, &str, SeedKind, &str)] = &[
        // Struct fields.
        (show_w, "struct S[a] { w: W[a], n: Int }\nfn u() -> String { show(S { w: W(spin), n: 1 }) }\n", SeedKind::While,
         "struct S[a] { w: W[a], n: Int }\nfn u() -> String { show(S { w: W(one), n: 1 }) }\n"),
        // Enum constructors: first and second constructor fields.
        (show_w, "type E[a, b] = N | I(Int) | P(W[a]) | Q(Int, W[b])\nfn u(e: E[() -> Int, total () -> Int]) -> String { show(e) }\n", SeedKind::WrittenFn,
         "type E[a, b] = N | I(Int) | P(W[a]) | Q(Int, W[b])\nfn u(e: E[total () -> Int, total () -> Int]) -> String { show(e) }\n"),
        (show_w, "type E[a, b] = N | I(Int) | P(W[a]) | Q(Int, W[b])\nfn u(e: E[total () -> Int, () -> Int]) -> String { show(e) }\n", SeedKind::WrittenFn,
         "type E[a, b] = N | I(Int) | P(W[a]) | Q(Int, W[b])\nfn u(e: E[total () -> Int, total () -> Int]) -> String { show(e) }\n"),
        // Tuple, array, record.
        (eq_w, "fn u() -> Bool { (1, W(spin)) == (1, W(one)) }\n", SeedKind::While,
         "fn u() -> Bool { (1, W(one)) == (1, W(one)) }\n"),
        (ord_w, "fn u() -> Bool { [[W(spin)]] < [[W(one)]] }\n", SeedKind::While,
         "fn u() -> Bool { [[W(one)]] < [[W(one)]] }\n"),
        (show_w, "fn u() -> String { show({w: W(spin), n: 1}) }\n", SeedKind::While,
         "fn u() -> String { show({w: W(one), n: 1}) }\n"),
        // Library data types: Option/Result, Dict value, Set.
        (show_w, "fn u(r: Result[Int, Option[W[() -> Int]]]) -> String { \"{r}\" }\n", SeedKind::WrittenFn,
         "fn u(r: Result[Int, Option[W[total () -> Int]]]) -> String { \"{r}\" }\n"),
        (show_w, "fn u(d: Dict[Int, W[() -> Int]]) -> String { show(d) }\n", SeedKind::WrittenFn,
         "fn u(d: Dict[W[total () -> Int], W[total () -> Int]]) -> String { show(d) }\n"),
        (eq_w, "fn u(s: Set[W[() -> Int]], t: SortedDict[Int, Int]) -> Bool { s == s }\n", SeedKind::WrittenFn,
         "fn u(s: Set[W[total () -> Int]], t: SortedDict[Int, Int]) -> Bool { s == s }\n"),
        // Alias, opaque type, and opaque phantom argument.
        (show_w, "alias Pair[a] = (Int, W[a])\nfn u(p: Pair[() -> Int]) -> String { show(p) }\n", SeedKind::WrittenFn,
         "alias Pair[a] = (Int, W[a])\nfn u(p: Pair[total () -> Int]) -> String { show(p) }\n"),
        (show_w, "opaque type O[a] = O(Int, a)\nfn u(o: O[W[() -> Int]]) -> String { show(o) }\n", SeedKind::WrittenFn,
         "opaque type O[a] = O(Int, a)\nfn u(o: O[W[total () -> Int]]) -> String { show(o) }\n"),
        (show_w, "opaque type O[a] = O(Int)\nfn u(o: O[W[() -> Int]]) -> String { show(o) }\n", SeedKind::WrittenFn,
         "opaque type O[a] = O(Int)\nfn u(o: O[W[total () -> Int]]) -> String { show(o) }\n"),
        // Self-recursive and mutually recursive types.
        (show_w, "type L[a] = E | C(W[a], L[a])\nfn u() -> String { show(C(W(one), C(W(spin), E))) }\n", SeedKind::While,
         "type L[a] = E | C(W[a], L[a])\nfn u() -> String { show(C(W(one), C(W(one), E))) }\n"),
        (show_w, "type A[a] = A(Int, Option[B[a]])\ntype B[a] = B(W[a], Option[A[a]])\nfn u(x: A[() -> Int]) -> String { show(x) }\n", SeedKind::WrittenFn,
         "type A[a] = A(Int, Option[B[a]])\ntype B[a] = B(W[a], Option[A[a]])\nfn u(x: A[total () -> Int]) -> String { show(x) }\n"),
        // Two parts of one type with different functions.
        (show_w, "type O[a] = O(Int, W[a])\nfn u(x: O[total () -> Int], y: O[() -> Int]) -> String { show((x, y)) }\n", SeedKind::WrittenFn,
         "type O[a] = O(Int, W[a])\nfn u(x: O[total () -> Int], y: O[total () -> Int]) -> String { show((x, y)) }\n"),
        // A part with its own impl stops descent; without that impl, fields are read.
        (show_w, "type T[a] = T(W[a])\ntotal fn u(t: Option[T[() -> Int]]) -> String { show(t) }\n", SeedKind::WrittenFn,
         "type T[a] = T(W[a])\nimpl Show[T[a]] { fn show(x) { \"t\" } }\ntotal fn u(t: Option[T[() -> Int]]) -> String { show(t) }\n"),
    ];
    for &(pre, bad, seed, ok) in pairs {
        assert_objection(&format!("{pre}{bad}"), &["u"], Some(seed));
        assert_accepted(&format!("{pre}{ok}"));
    }
    // `Dict` key and reversed two-part tuple share their accepted twins above.
    assert_objection(
        &format!("{show_w}fn u(d: Dict[W[() -> Int], Int]) -> String {{ show(d) }}\n"),
        &["u"],
        Some(SeedKind::WrittenFn),
    );
    assert_objection(
        &format!("{show_w}type O[a] = O(Int, W[a])\nfn u(x: O[total () -> Int], y: O[() -> Int]) -> String {{ show((y, x)) }}\n"),
        &["u"],
        Some(SeedKind::WrittenFn),
    );
    // `List` from `std::list`.
    assert_objection(
        &format!("use std::list::{{List}}\n{show_w}fn u(l: List[W[() -> Int]]) -> String {{ show(l) }}\n"),
        &["u"],
        Some(SeedKind::WrittenFn),
    );
    assert_accepted(&format!("use std::list::{{List}}\n{show_w}fn u(l: List[W[total () -> Int]]) -> String {{ show(l) }}\n"));
    // A part met by a bound beside a part that is linked, and a record with an open tail.
    let via_run = "\
type W[t] = W(t)
trait Run[a] { total fn run(x: a) -> Int }
impl Run[total () -> Int] { fn run(f) { f() } }
impl Show[W[t]] where Run[t] { fn show(x) { let W(a) = x; \"{run(a)}\" } }
";
    assert_objection(&format!("{via_run}fn u(x: a, w: W[() -> Int]) -> String where Show[a] {{ show((x, w)) }}\n"), &["u"], Some(SeedKind::WrittenFn));
    assert_accepted(&format!("{via_run}fn u(x: a, w: W[total () -> Int]) -> String where Show[a] {{ show((x, w)) }}\n"));
    assert_objection(&format!("{via_run}fn u(x: {{w: W[() -> Int] | r}}) -> String where Show[r] {{ show(x) }}\n"), &["u"], Some(SeedKind::WrittenFn));
    assert_accepted(&format!("{via_run}fn u(x: {{w: W[total () -> Int] | r}}) -> String where Show[r] {{ show(x) }}\n"));
    // Two traits (`Eq` and `Show`) at one derived type in one use stay distinct in `opened`.
    let key_trait = |arg: &str| {
        format!(
            "{show_w}impl Eq[W[t]] {{ fn eq(x, y) {{ true }} }}\ntype T[a] = T(W[a])\ntotal fn f(x: a) -> String where Eq[a], Show[a] {{ if x == x {{ show(x) }} else {{ \"\" }} }}\nfn u() -> String {{ f(T(W({arg}))) }}\n"
        )
    };
    assert_objection(&key_trait("spin"), &["u"], Some(SeedKind::While));
    assert_accepted(&key_trait("one"));
    // Accepted standalone cases: array/tuple with finishing impls, transparent phantom params, Display parts use Show.
    for src in [
        format!("{show_w}fn u() -> String {{ show([W(one)]) }}\n"),
        format!("{eq_w}fn u() -> Bool {{ (W(one), 1) == (W(one), 1) }}\n"),
        "fn spin() -> Int { while false {}; 1 }\ntype Ph[a] = Ph(Int)\ntotal fn tag(f: a) -> Ph[a] { Ph(1) }\ntotal fn u() -> Bool { tag(spin) < tag(spin) }\n".to_string(),
        format!("{show_w}type Ph[a] = Ph(Int)\nfn u(p: Ph[W[() -> Int]]) -> String {{ show(p) }}\n"),
        "fn spin() -> Int { while false {}; 1 }\ntype Ph[a] = Ph(Int)\nfn tag(f: a) -> Ph[a] { Ph(1) }\nimpl Display[Ph[total () -> Int]] { fn display(x) { \"d\" } }\nfn u() -> String { \"{(1, tag(spin))}\" }\n".to_string(),
    ] {
        assert_accepted(&src);
    }
    // Two uses at one derived type stay separate: only `v` objects, not `u` or `t`.
    assert_objection(
        &format!("{show_w}fn u() -> String {{ show([W(one)]) }}\nfn v() -> String {{ show([W(spin)]) }}\ntotal fn t() -> String {{ u() }}\n"),
        &["v"],
        Some(SeedKind::While),
    );
    // `Tensor` has only its first (element) type argument as a part; its shape index is phantom.
    assert_accepted(
        "\
type P[t] = A | B derive(Ix)
struct M[i] { m: Tensor[Float, i], n: Int }
total fn u(n: M[P[() -> Int]]) -> String { show(n) }
total fn v(n: (Tensor[Float, P[() -> Int]], Int)) -> Bool { n == n }
",
    );
    let tensor_elem = |fn_ty: &str| {
        format!(
            "\
type W[t] = W(t)
impl Show[W[total () -> Int]] {{ fn show(x) {{ \"w\" }} }}
total fn u(t: Tensor[W[{fn_ty}], Fin[3]]) -> String {{ show(t) }}
"
        )
    };
    assert_objection(&tensor_elem("() -> Int"), &["u"], Some(SeedKind::WrittenFn));
    assert_accepted(&tensor_elem("total () -> Int"));
}

#[test]
fn derived_parts_fit_declared_fields_and_keep_nested_and_limit_reports() {
    // Field with its own function type at a carrying type: forward fit vs callback param vs Arbitrary.
    let fwd_ok = "\
type W[t] = W(t)
impl Show[W[() -> Int]] { fn show(x) { \"w\" } }
type T[a] = T(W[total () -> Int])
total fn u(t: T[() -> Int]) -> String { show(t) }
";
    assert_accepted(fwd_ok);
    let cb_bad = "\
fn spin() -> Int { while false {}; 1 }
type W[t] = W(t)
impl Show[W[total (() -> Int) -> Int]] { fn show(x) { let W(g) = x; \"{g(spin)}\" } }
type T[a] = T(W[total (total () -> Int) -> Int])
total fn u(t: T[() -> Int]) -> String { show(t) }
";
    assert_objection(cb_bad, &["u"], Some(SeedKind::WrittenFn));
    let arb_bad = "\
fn spin() -> Int { while false {}; 1 }
type W[t] = W(t)
impl Arbitrary[W[() -> Int]] { fn arbitrary(size) { W(spin) } }
type T[a] = T(W[total () -> Int])
fn need(x: a) -> Int where Arbitrary[a] { 1 }
total fn u(t: T[() -> Int]) -> Int { need(t) }
";
    assert_objection(arb_bad, &["u"], Some(SeedKind::WrittenFn));
    // Nested data types report `derived_fn_instance`; self-application at a written fn type hits `bound_goal_limit`.
    let show_w = "type W[t] = W(t)\nimpl Show[W[total () -> Int]] { fn show(x) { let W(a) = x; \"{a()}\" } }\n";
    for (body, kind) in [
        ("type N[a] = L(W[() -> Int]) | M(N[Array[a]])\nfn u(x: N[Int]) -> String { show(x) }\n", "derived_fn_instance"),
        ("type N[a] = L(a) | M(N[Array[a]])\nfn u(x: N[W[total () -> Int]]) -> String { show(x) }\n", "derived_fn_instance"),
        ("type R[a] = R(W[a], Option[R[total () -> Int]])\nfn u(x: R[total () -> Int]) -> String { show(x) }\n", "bound_goal_limit"),
    ] {
        let kinds: Vec<_> = check_labels_off(&format!("{show_w}{body}")).1.unsupported.iter().map(|u| u.kind).collect();
        assert_eq!(kinds, [kind], "for:\n{body}");
    }
    // A function field has no derived instance; inference refuses it with labels off.
    let no_fn_inst = "type W[t] = W(t)\nfn u(x: W[() -> Int]) -> Bool { x == x }\n";
    let front = driver::load("test.ker", no_fn_inst, &driver::no_loader);
    let checked = driver::check_labels_off(front);
    assert!(!checked.ok(), "expected inference to refuse:\n{no_fn_inst}");
}

#[test]
fn plain_goal_reaching_a_marked_impl_follows_parts_and_fits_declared_fields() {
    // Field with its own function type at a type that shows no function.
    let fwd_ok = "\
type W[t] = W(t)
impl Show[W[() -> Int]] { fn show(x) { \"w\" } }
type T = T(W[total () -> Int])
total fn u(t: T) -> String { show(t) }
";
    assert_accepted(fwd_ok);
    let cb_bad = "\
fn spin() -> Int { while false {}; 1 }
type W[t] = W(t)
impl Show[W[total (() -> Int) -> Int]] { fn show(x) { let W(g) = x; \"{g(spin)}\" } }
type T = T(W[total (total () -> Int) -> Int])
total fn u(t: T) -> String { show(t) }
";
    assert_objection(cb_bad, &["u"], Some(SeedKind::WrittenFn));
    let cb_ok = "\
fn one() -> Int { 1 }
type W[t] = W(t)
impl Show[W[total (total () -> Int) -> Int]] { fn show(x) { let W(g) = x; \"{g(one)}\" } }
type T = T(W[total (total () -> Int) -> Int])
total fn u(t: T) -> String { show(t) }
";
    assert_accepted(cb_ok);
    let arb_bad = "\
fn spin() -> Int { while false {}; 1 }
type W[t] = W(t)
impl Arbitrary[W[() -> Int]] { fn arbitrary(size) { W(spin) } }
type T = T(W[total () -> Int])
fn need(x: a) -> Int where Arbitrary[a] { 1 }
total fn u(t: T) -> Int { need(t) }
";
    assert_objection(arb_bad, &["u"], Some(SeedKind::WrittenFn));
    let arb_ok = "\
fn one() -> Int { 1 }
type W[t] = W(t)
impl Arbitrary[W[total () -> Int]] { fn arbitrary(size) { W(one) } }
type T = T(W[total () -> Int])
fn need(x: a) -> Int where Arbitrary[a] { 1 }
total fn u(t: T) -> Int { need(t) }
";
    assert_accepted(arb_ok);
    // `Arbitrary` only gives a value, so a total impl fits an unmarked field.
    let arb_giving_ok = "\
fn one() -> Int { 1 }
type W[t] = W(t)
impl Arbitrary[W[total () -> Int]] { fn arbitrary(size) { W(one) } }
type T = T(W[() -> Int])
fn need(x: a) -> Int where Arbitrary[a] { 1 }
total fn u(t: T) -> Int { need(t) }
";
    assert_accepted(arb_giving_ok);

    // A plain type with a function further down, through Show and Display, and a closed-type bound.
    let via_run = "\
type W[t] = W(t)
trait Run[a] { total fn run(x: a) -> Int }
impl Run[total () -> Int] { fn run(f) { f() } }
impl Show[W[t]] where Run[t] { fn show(x) { let W(a) = x; \"{run(a)}\" } }
";
    let two_deep = |fn_ty: &str| {
        format!("{via_run}type A = A(Int, B)\ntype B = B(Array[W[{fn_ty}]])\ntotal fn u(x: A) -> String {{ show(x) }}\n")
    };
    assert_objection(&two_deep("() -> Int"), &["u"], Some(SeedKind::WrittenFn));
    assert_accepted(&two_deep("total () -> Int"));
    let bound_plain = |fn_ty: &str| {
        format!("{via_run}type T = T(W[{fn_ty}])\ntrait Named[a] : Show[a] {{ total fn name(x: a) -> String }}\nfn f(t: T, y: b) -> String where Named[T], Named[b] {{ name(t) }}\n")
    };
    assert_objection(&bound_plain("() -> Int"), &["f"], Some(SeedKind::WrittenFn));
    assert_accepted(&bound_plain("total () -> Int"));
}

#[test]
fn marked_impl_behind_a_part_or_supertrait_is_followed() {
    let direct_show = "type W[t] = W(t)\nimpl Show[W[total () -> Int]] { fn show(x) { let W(a) = x; \"{a()}\" } }\ntype T = T(W[() -> Int])\n";
    let via_run = "trait Run[a] { total fn run(x: a) -> Int }\nimpl Run[total () -> Int] { fn run(f) { f() } }\ntype W[t] = W(t)\nimpl Show[W[t]] where Run[t] { fn show(x) { let W(a) = x; \"{run(a)}\" } }\ntype T = T(W[() -> Int])\n";
    let cases = [
        format!("{direct_show}fn u(t: T) -> String {{ show(t) }}\n"),
        format!("{direct_show}fn u(t: T) -> String {{ \"{{t}}\" }}\n"),
        format!("{direct_show}fn u(t: T) -> String {{ show([t]) }}\n"),
        "type W[t] = W(t)\nimpl Eq[W[total () -> Int]] { fn eq(x, y) { let W(a) = x; let W(b) = y; a() == b() } }\ntype T = T(W[() -> Int])\nfn u(t: T) -> Bool { t == t }\n".to_string(),
        format!("{via_run}fn u(t: T) -> String {{ show(t) }}\n"),
        "trait Run[a] { total fn run(x: a) -> Int }\nimpl Run[total () -> Int] { fn run(f) { f() } }\ntype W[t] = W(t)\nimpl Eq[W[t]] where Run[t] { fn eq(x, y) { let W(a) = x; let W(b) = y; run(a) == run(b) } }\ntype T = T(Array[W[() -> Int]])\nfn u(t: T) -> Bool { t == t }\n".to_string(),
        format!("{via_run}fn f(x: a) -> String where Show[a] {{ show(x) }}\nfn u(t: T) -> String {{ f(t) }}\n"),
        // Through a supertrait.
        format!("{direct_show}trait Named[a] : Show[a] {{ total fn name(x: a) -> String {{ show(x) }} }}\nimpl Named[T] {{}}\nfn f(x: a) -> String where Named[a] {{ show(x) }}\nfn u(t: T) -> String {{ f(t) }}\n"),
        format!("{via_run}trait Named[a] : Show[a] {{ total fn name(x: a) -> String {{ show(x) }} }}\nimpl Named[T] {{}}\nfn f(x: a) -> String where Named[a] {{ show(x) }}\nfn u(t: T) -> String {{ f(t) }}\n"),
    ];
    for src in cases {
        assert_objection(&src, &["u"], Some(SeedKind::WrittenFn));
    }
    // Accepted twins: no marked impl, or `T` holds `Int` instead of a function.
    for src in [
        "type W[t] = W(t)\ntype T = T(W[Int])\ntotal fn u(t: T) -> String { show(t) }\n",
        "type W[t] = W(t)\nimpl Show[W[Int]] { fn show(x) { \"w\" } }\ntype T = T(W[Int])\ntotal fn u(t: T) -> String { show(t) }\n",
        "trait Run[a] { total fn run(x: a) -> Int }\nimpl Run[Int] { fn run(n) { n } }\ntype W[t] = W(t)\nimpl Show[W[t]] where Run[t] { fn show(x) { let W(a) = x; \"{run(a)}\" } }\ntype T = T(W[Int])\ntotal fn u(t: T) -> String { show(t) }\n",
        "trait Run[a] { total fn run(x: a) -> Int }\nimpl Run[total () -> Int] { fn run(f) { f() } }\ntype W[t] = W(t)\nimpl Show[W[t]] where Run[t] { fn show(x) { let W(a) = x; \"{run(a)}\" } }\ntype T = T(Int)\ntotal fn u(t: T) -> String { show(t) }\n",
    ] {
        assert_accepted(src);
    }
}

#[test]
fn unseen_marked_impl_for_one_instance_of_data_type_and_display_without_marked_impls() {
    let specialized = "\
fn spin() -> Int { while false {}; 1 }
trait Run[a] { total fn run(x: a) -> Int }
impl Run[total () -> Int] { fn run(f) { f() } }
type V[t] = V(t)
type Y = Y(V[() -> Int])
type X = X(Int)
type W[t] = W(t)
impl Show[V[t]] where Run[t] { fn show(x) { let V(k) = x; \"{run(k)}\" } }
impl Show[W[X]] where Show[Y] { fn show(x) { \"w\" } }
total fn f(w: W[a]) -> String where Show[a] { show(w) }
";
    assert_eq!(reports(specialized), [("derived_fn_instance", 10)]);
    let specialized_ok = specialized
        .replace("impl Run[total () -> Int] { fn run(f) { f() } }", "impl Run[Int] { fn run(n) { n } }")
        .replace("type Y = Y(V[() -> Int])", "type Y = Y(V[Int])");
    assert!(check_labels_off(&specialized_ok).1.is_accepted());

    let display_ok = "\
fn spin() -> Int { while false {}; 1 }
type W[t] = W(t)
impl Display[W[t]] { fn display(x) { \"d\" } }
total fn f(x: a) -> String where Display[a] { \"{x}\" }
total fn u() -> String { f(W(spin)) }
";
    assert!(check_labels_off(display_ok).1.is_accepted());
}

#[test]
fn builtin_index_on_dict_and_sorted_dict_meets_ord_goal() {
    let pre = "type W[t] = W(t)\nimpl Ord[W[total () -> Int]] { fn cmp(x, y) { Equal } }\n";
    for col in ["Dict", "SortedDict"] {
        let bad = format!("{pre}fn look(d: {col}[W[() -> Int], Int], k: W[() -> Int]) -> Int {{ index(d, k) }}\n");
        assert_objection(&bad, &["look"], Some(SeedKind::WrittenFn));
        let ok = format!("{pre}fn look(d: {col}[W[total () -> Int], Int], k: W[total () -> Int]) -> Int {{ index(d, k) }}\n");
        assert!(check_labels_off(&ok).1.is_accepted(), "expected accepted for:\n{ok}");
    }
}

#[test]
fn proof_nets_report_unlinked_impl_and_unmet_proof_site() {
    use ker::ast::NodeId;
    use ker::infer::{By, ProofStep, Reach, Role, SiteProof};
    use ker::resolve::UseAt;
    use ker::types::{Ty, TyCon};

    let src = "\
type W[t] = W(t)
impl Show[W[total () -> Int]] { fn show(x) { let W(a) = x; \"{a()}\" } }
fn u() -> String { show(W(fn() { 1 })) }
";
    let (mut checked, s) = check_labels_off(src);
    assert!(s.is_accepted(), "{s:?}");
    let show_tr = checked.resolved.trait_named("Show").unwrap();
    let w_tid = checked.resolved.types.iter().find(|ti| ti.name == "W").unwrap().id;
    let show_imp = checked
        .resolved
        .impls
        .iter()
        .find(|imp| !ker::termination::is_library_module(&checked.resolved.modules[imp.module]))
        .unwrap()
        .id;
    let carrying_ty = Ty::Con(
        TyCon::Adt(w_tid),
        vec![Ty::Fn(vec![], Box::new(Ty::int()), Box::new(Ty::RowEmpty))],
    );
    let step = ProofStep {
        tr: show_tr,
        by: By::Impl(show_imp, carrying_ty.clone()),
        role: Role::Dict,
        reach: Reach::Root,
    };

    // First net: an unlinked carrying impl on a met proof site reports `derived_fn_instance`.
    let (mut c1, _) = check_labels_off(src);
    let u_def_c1 = c1.resolved.defs.iter().find(|d| d.name == "u").unwrap().id;
    let other_imp = c1.resolved.impls.iter().find(|imp| imp.id != show_imp).unwrap().id;
    let met_key = *c1
        .typed
        .proofs
        .iter()
        .find(|(_, sp)| sp.def == Some(u_def_c1) && !sp.steps.is_empty())
        .unwrap()
        .0;
    c1.typed.proofs.get_mut(&met_key).unwrap().steps.push(ProofStep {
        tr: show_tr,
        by: By::Impl(other_imp, carrying_ty),
        role: Role::Dict,
        reach: Reach::Root,
    });
    let s1 = termination::check(&c1.resolved, &c1.typed, &c1.sources, true);
    assert_eq!(
        s1.unsupported.iter().map(|u| u.kind).collect::<Vec<_>>(),
        ["derived_fn_instance"]
    );

    // Second net: an unmet proof site with a carrying impl reports `goal_not_met`.
    let u_def = checked.resolved.defs.iter().find(|d| d.name == "u").unwrap().id;
    checked.typed.proofs.insert(
        (NodeId(999_999), UseAt::Expr),
        SiteProof { def: Some(u_def), default: None, steps: vec![step] },
    );
    let s2 = termination::check(&checked.resolved, &checked.typed, &checked.sources, true);
    assert_eq!(s2.unsupported.iter().map(|u| u.kind).collect::<Vec<_>>(), ["goal_not_met"]);
}

#[test]
fn no_library_function_is_bounded_by_iterable() {
    use ker::types::Pred;

    let src = "\
use std::arena
use std::bigint
use std::bytes
use std::cli
use std::csv
use std::fs
use std::json
use std::process
use std::regex
use std::time
fn main() -> Int { 0 }
";
    let (checked, _) = check_labels_off(src);
    let (r, t) = (&checked.resolved, &checked.typed);
    let iterable = r.trait_named("Iterable").expect("Iterable trait");
    for d in &r.defs {
        if !ker::termination::is_library_def(r, d.id) {
            continue;
        }
        let Some(sc) = t.schemes.get(&d.id) else { continue };
        let has_iter = sc.bounds.iter().any(|(tr, _)| *tr == iterable)
            || sc.preds.iter().any(|p| match p {
                Pred::Trait(tr, _) | Pred::AssocEq(tr, _, _, _) => *tr == iterable,
                _ => false,
            });
        assert!(!has_iter, "library def {} has an Iterable bound", d.name);
    }
}

#[test]
fn dict_key_fit_outer_write_back_set_at_return_and_method_operands() {
    let pre = "\
fn spin() -> Int { while false {}; 1 }
fn one() -> Int { 1 }
type Ph[a] = Ph(Int)
impl Ord[Ph[a]] { fn cmp(x, y) { Equal } }
fn tag(f: a) -> Ph[a] { Ph(1) }
";
    for body in [
        "fn go(d: Dict[Ph[total () -> Int], Int]) -> Dict[Ph[total () -> Int], Int] { var m = d; m[tag(F)] = 2; m }\n",
        "fn go() -> Dict[Ph[total () -> Int], Int] { [tag(F): 2] }\n",
        "fn go(d: Dict[Ph[total () -> Int], Int]) -> Int { d[tag(F)] }\n",
        "fn go(d: SortedDict[Ph[total () -> Int], SortedDict[Ph[total () -> Int], total () -> Int]]) -> SortedDict[Ph[total () -> Int], SortedDict[Ph[total () -> Int], total () -> Int]] { var m = d; m[tag(one)][tag(one)] = F; m }\n",
        "fn go(d: SortedDict[Ph[total () -> Int], total () -> Int]) -> SortedDict[Ph[total () -> Int], total () -> Int] { var m = d; m[tag(one)] = F; m }\n",
    ] {
        let bad = format!("{pre}{}", body.replace('F', "spin"));
        let ok = format!("{pre}{}", body.replace('F', "one"));
        assert_objection(&bad, &["go"], Some(SeedKind::While));
        assert!(check_labels_off(&ok).1.is_accepted(), "expected accepted for:\n{ok}");
    }
    let pre_total = pre.replace("impl Ord[Ph[a]]", "impl Ord[Ph[total () -> Int]]");
    assert_objection(
        &format!("{pre_total}fn go() -> Bool {{ tag(spin) < tag(one) }}\n"),
        &["go"],
        Some(SeedKind::While),
    );
    assert!(
        check_labels_off(&format!("{pre_total}fn go() -> Bool {{ tag(one) < tag(one) }}\n"))
            .1
            .is_accepted()
    );
}

#[test]
fn subtrait_impl_more_specific_than_owner_impl_reads_associated_type_from_head() {
    let ok = "\
trait Base[a] { type Out
  total fn id(x: a) -> Int }
trait Sub[a] : Base[a] { total fn get(x: a) -> Out }
type Boxed[t] = Boxed(t)
impl Base[Boxed[t]] { type Out = t
  fn id(x) { 1 } }
impl Sub[Boxed[total () -> Int]] { fn get(x) { fn() { 1 } } }
total fn go() -> Int { get(Boxed(fn() { 1 }))() }
";
    let (_, s) = check_labels_off(ok);
    assert!(s.is_accepted(), "expected accepted, got {s:?}");

    let bad = "\
fn spin() -> Int { while false {}; 1 }
trait Base[a] { type Out
  total fn id(x: a) -> Int }
trait Sub[a] : Base[a] { total fn get(x: a) -> Out }
type Boxed[t] = Boxed(t)
impl Base[Boxed[t]] { type Out = t
  fn id(x) { 1 } }
impl Sub[Boxed[total () -> Int]] { fn get(x) { spin } }
total fn go() -> Int { get(Boxed(fn() { 1 }))() }
";
    assert_objection(bad, &["Sub.get"], Some(SeedKind::While));

    let conflict = "\
trait Base[a] { type Out
  total fn id(x: a) -> Int }
trait Sub[a] : Base[a] { total fn get(x: a) -> Out }
impl Base[(t, t)] { type Out = t
  fn id(x) { 1 } }
impl Sub[(total () -> Int, total () -> Int)] { fn get(x) { fn() { 1 } } }
total fn go() -> Int { get((fn() { 1 }, fn() { 1 }))() }
";
    let kinds: Vec<_> = check_labels_off(conflict).1.unsupported.iter().map(|u| u.kind).collect();
    assert_eq!(kinds, ["owner_head_arg_conflict"]);
}

#[test]
fn subtrait_impl_assoc_type_in_effect_labels_reads_at_impl_args() {
    // An associated type read through a more specific impl is read at that impl's
    // arguments across own rows, callback rows, return rows, and higher-order callbacks.
    let own_row = "\
type Boxed[t] = Boxed(t)
trait Origin[a] { type Product
  fn fetch(x: a) -> Product }
trait Derived[a] : Origin[a] { fn again(x: a) -> Int ! Throw[Product] }
impl Origin[Boxed[t]] { type Product = t
  fn fetch(x) { let Boxed(v) = x; v } }
impl Derived[Boxed[Int]] { fn again(x) -> Int ! Throw[Int] { 1 } }
";
    let (_, s) = check_labels_off(own_row);
    assert!(s.is_accepted(), "own row expected accepted, got {s:?}");

    let cb_written_ok = "\
type Boxed[t] = Boxed(t)
effect Pass[t, f] { send(tag: t, g: f) -> Int }
trait Origin[a] { type Product
  fn fetch(x: a) -> Product }
trait Derived[a] : Origin[a] { fn again(x: a, k: () -> Int ! Pass[Product, total () -> Int]) -> Int }
impl Origin[Boxed[t]] { type Product = t
  fn fetch(x) { let Boxed(v) = x; v } }
impl Derived[Boxed[Int]] { fn again(x, k: () -> Int ! Pass[Int, total () -> Int]) -> Int { 1 } }
";
    let (_, s) = check_labels_off(cb_written_ok);
    assert!(s.is_accepted(), "written callback row expected accepted, got {s:?}");

    let cb_written_bad = "\
fn spin() -> Int { while false {}; 1 }
type Boxed[t] = Boxed(t)
effect Pass[t, f] { send(tag: t, g: f) -> Int }
trait Origin[a] { type Product
  fn fetch(x: a) -> Product }
trait Derived[a] : Origin[a] { fn again(x: a, k: () -> Int ! Pass[Product, total () -> Int]) -> Int }
impl Origin[Boxed[t]] { type Product = t
  fn fetch(x) { let Boxed(v) = x; v } }
impl Derived[Boxed[Int]] { fn again(x, k: () -> Int ! Pass[Int, total () -> Int]) -> Int { let f = if true { k } else { fn() { send(1, spin) } }; 1 } }
";
    assert_objection(cb_written_bad, &["Derived.again"], Some(SeedKind::While));

    let cb_unwritten_ok = "\
type Boxed[t] = Boxed(t)
effect Pass[t, f] { send(tag: t, g: f) -> Int }
trait Origin[a] { type Product
  fn fetch(x: a) -> Product }
trait Derived[a] : Origin[a] { total fn again(x: a, k: () -> Int ! Pass[Product, total () -> Int]) -> Int }
impl Origin[Boxed[t]] { type Product = t
  fn fetch(x) { let Boxed(v) = x; v } }
impl Derived[Boxed[Int]] { fn again(x, k) { 1 } }
";
    let (_, s) = check_labels_off(cb_unwritten_ok);
    assert!(s.is_accepted(), "unwritten callback row expected accepted, got {s:?}");

    let cb_unwritten_bad = "\
fn spin() -> Int { while false {}; 1 }
type Boxed[t] = Boxed(t)
effect Pass[t, f] { send(tag: t, g: f) -> Int }
trait Origin[a] { type Product
  fn fetch(x: a) -> Product }
trait Derived[a] : Origin[a] { total fn again(x: a, k: () -> Int ! Pass[Product, total () -> Int]) -> Int }
impl Origin[Boxed[t]] { type Product = t
  fn fetch(x) { let Boxed(v) = x; v } }
impl Derived[Boxed[Int]] { fn again(x, k) { let f = if true { k } else { fn() { send(1, spin) } }; 1 } }
";
    assert_objection(cb_unwritten_bad, &["Derived.again"], Some(SeedKind::While));

    let ret_ok = "\
type Boxed[t] = Boxed(t)
effect Pass[t, f] { send(tag: t, g: f) -> Int }
trait Origin[a] { type Product
  fn fetch(x: a) -> Product }
trait Derived[a] : Origin[a] { fn again(x: a) -> () -> Int ! Pass[Product, total () -> Int] }
impl Origin[Boxed[t]] { type Product = t
  fn fetch(x) { let Boxed(v) = x; v } }
impl Derived[Boxed[Int]] { fn again(x) -> () -> Int ! Pass[Int, total () -> Int] { fn() { send(1, fn() { 1 }) } } }
";
    let (_, s) = check_labels_off(ret_ok);
    assert!(s.is_accepted(), "return fn row expected accepted, got {s:?}");

    let ret_bad = "\
fn spin() -> Int { while false {}; 1 }
type Boxed[t] = Boxed(t)
effect Pass[t, f] { send(tag: t, g: f) -> Int }
trait Origin[a] { type Product
  fn fetch(x: a) -> Product }
trait Derived[a] : Origin[a] { fn again(x: a) -> () -> Int ! Pass[Product, total () -> Int] }
impl Origin[Boxed[t]] { type Product = t
  fn fetch(x) { let Boxed(v) = x; v } }
impl Derived[Boxed[Int]] { fn again(x) { fn() { send(1, spin) } } }
";
    assert_objection(ret_bad, &["Derived.again"], Some(SeedKind::While));

    let ho_ok = "\
type Boxed[t] = Boxed(t)
effect Pass[t, f] { send(tag: t, g: f) -> Int }
trait Origin[a] { type Product
  fn fetch(x: a) -> Product }
trait Derived[a] : Origin[a] { fn again(x: a, k: (() -> Int ! Pass[Product, total () -> Int]) -> Int) -> Int }
impl Origin[Boxed[t]] { type Product = t
  fn fetch(x) { let Boxed(v) = x; v } }
impl Derived[Boxed[Int]] { fn again(x, k: (() -> Int ! Pass[Int, total () -> Int]) -> Int) -> Int { k(fn() { send(1, fn() { 1 }) }) } }
";
    let (_, s) = check_labels_off(ho_ok);
    assert!(s.is_accepted(), "higher-order callback expected accepted, got {s:?}");

    let ho_bad = "\
fn spin() -> Int { while false {}; 1 }
type Boxed[t] = Boxed(t)
effect Pass[t, f] { send(tag: t, g: f) -> Int }
trait Origin[a] { type Product
  fn fetch(x: a) -> Product }
trait Derived[a] : Origin[a] { fn again(x: a, k: (() -> Int ! Pass[Product, total () -> Int]) -> Int) -> Int }
impl Origin[Boxed[t]] { type Product = t
  fn fetch(x) { let Boxed(v) = x; v } }
impl Derived[Boxed[Int]] { fn again(x, k) { k(fn() { send(1, spin) }) } }
";
    assert_objection(ho_bad, &["Derived.again"], Some(SeedKind::While));
}

#[test]
fn subtrait_impl_compound_and_ancestor_assoc_types_in_effect_labels() {
    // Compound associated types and associated types owned two supertraits up
    // are read at the owner impl's arguments.
    let nested_opt = "\
type Boxed[t] = Boxed(t)
trait Origin[a] { type Product
  fn fetch(x: a) -> Product }
trait Derived[a] : Origin[a] { fn again(x: a, k: () -> Int ! Throw[Product]) -> Int }
impl Origin[Boxed[t]] { type Product = Option[t]
  fn fetch(x) { let Boxed(v) = x; Some(v) } }
impl Derived[Boxed[Int]] { fn again(x, k: () -> Int ! Throw[Option[Int]]) -> Int { 1 } }
";
    let (_, s) = check_labels_off(nested_opt);
    assert!(s.is_accepted(), "Option[t] assoc expected accepted, got {s:?}");

    let tuple_ok = "\
type Boxed[t] = Boxed(t)
effect Pass[t, f] { send(tag: t, g: f) -> Int }
trait Origin[a] { type Product
  fn fetch(x: a) -> Product }
trait Derived[a] : Origin[a] { fn again(x: a) -> Int ! Pass[(Product, Bool), total () -> Int] }
impl Origin[Boxed[t]] { type Product = t
  fn fetch(x) { let Boxed(v) = x; v } }
impl Derived[Boxed[Int]] { fn again(x) -> Int ! Pass[(Int, Bool), total () -> Int] { send((1, true), fn() { 1 }) } }
";
    let (_, s) = check_labels_off(tuple_ok);
    assert!(s.is_accepted(), "(Product, Bool) expected accepted, got {s:?}");

    let tuple_bad = "\
fn spin() -> Int { while false {}; 1 }
type Boxed[t] = Boxed(t)
effect Pass[t, f] { send(tag: t, g: f) -> Int }
trait Origin[a] { type Product
  fn fetch(x: a) -> Product }
trait Derived[a] : Origin[a] { fn again(x: a) -> Int ! Pass[(Product, Bool), total () -> Int] }
impl Origin[Boxed[t]] { type Product = t
  fn fetch(x) { let Boxed(v) = x; v } }
impl Derived[Boxed[Int]] { fn again(x) { send((1, true), spin) } }
";
    assert_objection(tuple_bad, &["Derived.again"], Some(SeedKind::While));

    let cb_param = "\
type Boxed[t] = Boxed(t)
effect Cb[f] { reg(cb: f) -> Int }
trait Origin[a] { type Product
  fn fetch(x: a) -> Product }
trait Derived[a] : Origin[a] { fn again(x: a, k: () -> Int ! Cb[(Product) -> Int]) -> Int }
impl Origin[Boxed[t]] { type Product = t
  fn fetch(x) { let Boxed(v) = x; v } }
impl Derived[Boxed[Int]] { fn again(x, k: () -> Int ! Cb[(Int) -> Int]) -> Int { 1 } }
";
    let (_, s) = check_labels_off(cb_param);
    assert!(s.is_accepted(), "Cb[(Product) -> Int] expected accepted, got {s:?}");

    let fn_assoc_ok = "\
type Boxed[t] = Boxed(t)
effect Hold[f] { hold(g: f) -> Int }
trait Origin[a] { type Product
  fn fetch(x: a) -> Product }
trait Derived[a] : Origin[a] { fn again(x: a) -> Int ! Hold[Product] }
impl Origin[Boxed[t]] { type Product = total () -> t
  fn fetch(x) { let Boxed(v) = x; fn() { v } } }
impl Derived[Boxed[Int]] { fn again(x) -> Int ! Hold[total () -> Int] { hold(fn() { 1 }) } }
";
    let (_, s) = check_labels_off(fn_assoc_ok);
    assert!(s.is_accepted(), "Hold[total () -> t] expected accepted, got {s:?}");

    let fn_assoc_bad = "\
fn spin() -> Int { while false {}; 1 }
type Boxed[t] = Boxed(t)
effect Hold[f] { hold(g: f) -> Int }
trait Origin[a] { type Product
  fn fetch(x: a) -> Product }
trait Derived[a] : Origin[a] { fn again(x: a) -> Int ! Hold[Product] }
impl Origin[Boxed[t]] { type Product = total () -> t
  fn fetch(x) { let Boxed(v) = x; fn() { v } } }
impl Derived[Boxed[Int]] { fn again(x) { hold(spin) } }
";
    assert_objection(fn_assoc_bad, &["Derived.again"], Some(SeedKind::While));

    let ancestor_ok = "\
type Boxed[t] = Boxed(t)
effect Pass[t, f] { send(tag: t, g: f) -> Int }
trait Root[a] { type Product
  fn fetch(x: a) -> Product }
trait Mid[a] : Root[a] { fn mid(x: a) -> Int }
trait Leaf[a] : Mid[a] { fn again(x: a) -> Int ! Pass[Product, total () -> Int] }
impl Root[Boxed[t]] { type Product = t
  fn fetch(x) { let Boxed(v) = x; v } }
impl Mid[Boxed[t]] { fn mid(x) { 1 } }
impl Leaf[Boxed[Int]] { fn again(x) -> Int ! Pass[Int, total () -> Int] { send(1, fn() { 1 }) } }
";
    let (_, s) = check_labels_off(ancestor_ok);
    assert!(s.is_accepted(), "two supertraits up expected accepted, got {s:?}");

    let ancestor_bad = "\
fn spin() -> Int { while false {}; 1 }
type Boxed[t] = Boxed(t)
effect Pass[t, f] { send(tag: t, g: f) -> Int }
trait Root[a] { type Product
  fn fetch(x: a) -> Product }
trait Mid[a] : Root[a] { fn mid(x: a) -> Int }
trait Leaf[a] : Mid[a] { fn again(x: a) -> Int ! Pass[Product, total () -> Int] }
impl Root[Boxed[t]] { type Product = t
  fn fetch(x) { let Boxed(v) = x; v } }
impl Mid[Boxed[t]] { fn mid(x) { 1 } }
impl Leaf[Boxed[Int]] { fn again(x) { send(1, spin) } }
";
    assert_objection(ancestor_bad, &["Leaf.again"], Some(SeedKind::While));
}

#[test]
fn subtrait_impl_shifted_and_swapped_params_in_effect_labels() {
    // Associated types stay in the subtrait impl's parameter space when type
    // parameters shift down, shift up, specialize in one slot, or swap positions.
    let shift_down_ok = "\
type Pair[a, b] = Pair(a, b)
effect Pass[t, f] { send(tag: t, g: f) -> Int }
trait Origin[a] { type Product
  fn fetch(x: a) -> Product }
trait Derived[a] : Origin[a] { fn again(x: a) -> Int ! Pass[Product, total () -> Int] }
impl Origin[Pair[p, q]] { type Product = q
  fn fetch(x) { let Pair(_, v) = x; v } }
impl Derived[Pair[Int, a]] { fn again(x) -> Int ! Pass[a, total () -> Int] { let Pair(_, v) = x; send(v, fn() { 1 }) } }
";
    let (_, s) = check_labels_off(shift_down_ok);
    assert!(s.is_accepted(), "shift down expected accepted, got {s:?}");

    let shift_down_bad = "\
fn spin() -> Int { while false {}; 1 }
type Pair[a, b] = Pair(a, b)
effect Pass[t, f] { send(tag: t, g: f) -> Int }
trait Origin[a] { type Product
  fn fetch(x: a) -> Product }
trait Derived[a] : Origin[a] { fn again(x: a) -> Int ! Pass[Product, total () -> Int] }
impl Origin[Pair[p, q]] { type Product = q
  fn fetch(x) { let Pair(_, v) = x; v } }
impl Derived[Pair[Int, a]] { fn again(x) { let Pair(_, v) = x; send(v, spin) } }
";
    assert_objection(shift_down_bad, &["Derived.again"], Some(SeedKind::While));

    let shift_method_gen_ok = "\
type Pair[a, b] = Pair(a, b)
effect Pass[t, f] { send(tag: t, g: f) -> Int }
trait Origin[a] { type Product
  fn fetch(x: a) -> Product }
trait Derived[a] : Origin[a] { fn again(x: a, y: u) -> Int ! {Pass[Product, total () -> Int], Pass[u, () -> Int]} }
impl Origin[Pair[p, q]] { type Product = q
  fn fetch(x) { let Pair(_, v) = x; v } }
impl Derived[Pair[Int, a]] { fn again(x, y: u) -> Int ! {Pass[a, total () -> Int], Pass[u, () -> Int]} { let Pair(_, v) = x; send(v, fn() { 1 }) } }
";
    let (_, s) = check_labels_off(shift_method_gen_ok);
    assert!(s.is_accepted(), "shift with method generic expected accepted, got {s:?}");

    let shift_method_gen_bad = "\
fn spin() -> Int { while false {}; 1 }
type Pair[a, b] = Pair(a, b)
effect Pass[t, f] { send(tag: t, g: f) -> Int }
trait Origin[a] { type Product
  fn fetch(x: a) -> Product }
trait Derived[a] : Origin[a] { fn again(x: a, y: u) -> Int ! {Pass[Product, total () -> Int], Pass[u, () -> Int]} }
impl Origin[Pair[p, q]] { type Product = q
  fn fetch(x) { let Pair(_, v) = x; v } }
impl Derived[Pair[Int, a]] { fn again(x, y: u) { let Pair(_, v) = x; send(v, spin) } }
";
    assert_objection(shift_method_gen_bad, &["Derived.again"], Some(SeedKind::While));

    let shift_up_ok = "\
type Pair[a, b] = Pair(a, b)
trait Origin[a] { type Product
  fn fetch(x: a) -> Product }
trait Derived[a] : Origin[a] { fn again(x: a, k: () -> Int ! Throw[Product]) -> Int }
impl Origin[Pair[p, q]] { type Product = q
  fn fetch(x) { let Pair(_, v) = x; v } }
impl Derived[Pair[Pair[a, b], c]] { fn again(x, k: () -> Int ! Throw[c]) -> Int { 1 } }
";
    let (_, s) = check_labels_off(shift_up_ok);
    assert!(s.is_accepted(), "shift up expected accepted, got {s:?}");

    let one_of_two_first = "\
type Pair[a, b] = Pair(a, b)
trait Origin[a] { type Product
  fn fetch(x: a) -> Product }
trait Derived[a] : Origin[a] { fn again(x: a, k: () -> Int ! Throw[Product]) -> Int }
impl Origin[Pair[p, q]] { type Product = p
  fn fetch(x) { let Pair(v, _) = x; v } }
impl Derived[Pair[Int, b]] { fn again(x, k: () -> Int ! Throw[Int]) -> Int { 1 } }
";
    let (_, s) = check_labels_off(one_of_two_first);
    assert!(s.is_accepted(), "specific first of two expected accepted, got {s:?}");

    let one_of_two_both_ok = "\
type Pair[a, b] = Pair(a, b)
effect Pass[t, f] { send(tag: t, g: f) -> Int }
trait Origin[a] { type Product
  fn fetch(x: a) -> Product }
trait Derived[a] : Origin[a] { fn again(x: a) -> Int ! Pass[Product, total () -> Int] }
impl Origin[Pair[p, q]] { type Product = (p, q)
  fn fetch(x) { let Pair(u, v) = x; (u, v) } }
impl Derived[Pair[Int, b]] { fn again(x) -> Int ! Pass[(Int, b), total () -> Int] { let Pair(u, v) = x; send((u, v), fn() { 1 }) } }
";
    let (_, s) = check_labels_off(one_of_two_both_ok);
    assert!(s.is_accepted(), "specific one of two tuple expected accepted, got {s:?}");

    let one_of_two_both_bad = "\
fn spin() -> Int { while false {}; 1 }
type Pair[a, b] = Pair(a, b)
effect Pass[t, f] { send(tag: t, g: f) -> Int }
trait Origin[a] { type Product
  fn fetch(x: a) -> Product }
trait Derived[a] : Origin[a] { fn again(x: a) -> Int ! Pass[Product, total () -> Int] }
impl Origin[Pair[p, q]] { type Product = (p, q)
  fn fetch(x) { let Pair(u, v) = x; (u, v) } }
impl Derived[Pair[Int, b]] { fn again(x) { let Pair(u, v) = x; send((u, v), spin) } }
";
    assert_objection(one_of_two_both_bad, &["Derived.again"], Some(SeedKind::While));

    let swapped_single = "\
type Boxed[t] = Boxed(t)
trait Origin[r] { type P
  fn fetch(x: r) -> P }
trait Derived[r] : Origin[r] { fn again(x: r, k: () -> Int ! Throw[P]) -> Int }
impl Origin[Boxed[{x: p, y: q}]] { type P = p
  fn fetch(r) { let Boxed(v) = r; v.x } }
impl Derived[Boxed[{y: b, x: a}]] { fn again(r, k: () -> Int ! Throw[a]) -> Int { 1 } }
";
    let (_, s) = check_labels_off(swapped_single);
    assert!(s.is_accepted(), "swapped single label expected accepted, got {s:?}");

    let swapped_pair_ok = "\
type Boxed[t] = Boxed(t)
effect Pass[t, f] { send(tag: t, g: f) -> Int }
trait Origin[r] { type P
  type Q
  fn fetch(x: r) -> P }
trait Derived[r] : Origin[r] { fn again(x: r) -> Int ! {Pass[P, total () -> Int], Pass[Q, () -> Int]} }
impl Origin[Boxed[{x: p, y: q}]] { type P = p
  type Q = q
  fn fetch(r) { let Boxed(v) = r; v.x } }
impl Derived[Boxed[{y: b, x: a}]] { fn again(r) -> Int ! {Pass[a, total () -> Int], Pass[b, () -> Int]} { let Boxed(v) = r; send(v.x, fn() { 1 }) } }
";
    let (_, s) = check_labels_off(swapped_pair_ok);
    assert!(s.is_accepted(), "swapped paired labels expected accepted, got {s:?}");

    let swapped_pair_bad = "\
fn spin() -> Int { while false {}; 1 }
type Boxed[t] = Boxed(t)
effect Pass[t, f] { send(tag: t, g: f) -> Int }
trait Origin[r] { type P
  type Q
  fn fetch(x: r) -> P }
trait Derived[r] : Origin[r] { fn again(x: r) -> Int ! {Pass[P, total () -> Int], Pass[Q, () -> Int]} }
impl Origin[Boxed[{x: p, y: q}]] { type P = p
  type Q = q
  fn fetch(r) { let Boxed(v) = r; v.x } }
impl Derived[Boxed[{y: b, x: a}]] { fn again(r) { let Boxed(v) = r; send(v.x, spin) } }
";
    assert_objection(swapped_pair_bad, &["Derived.again"], Some(SeedKind::While));
}

#[test]
fn subtrait_impl_collapsing_effect_labels_after_specialization() {
    // Two trait row labels that coincide after reading the associated type at
    // the subtrait impl's arguments pair in row order and keep each slot's marks.
    let ok = "\
type Boxed[t] = Boxed(t)
effect Pass[t, f] { send(tag: t, g: f) -> Int }
trait Origin[a] { type Product
  fn fetch(x: a) -> Product }
trait Derived[a] : Origin[a] { fn again(x: a) -> Int ! {Pass[Product, total () -> Int], Pass[Int, () -> Int]} }
impl Origin[Boxed[t]] { type Product = t
  fn fetch(x) { let Boxed(v) = x; v } }
impl Derived[Boxed[Int]] { fn again(x) { send(1, fn() { 1 }) } }
";
    let (_, s) = check_labels_off(ok);
    assert!(s.is_accepted(), "collapsing labels const expected accepted, got {s:?}");

    let bad = "\
fn spin() -> Int { while false {}; 1 }
type Boxed[t] = Boxed(t)
effect Pass[t, f] { send(tag: t, g: f) -> Int }
trait Origin[a] { type Product
  fn fetch(x: a) -> Product }
trait Derived[a] : Origin[a] { fn again(x: a) -> Int ! {Pass[Product, total () -> Int], Pass[Int, () -> Int]} }
impl Origin[Boxed[t]] { type Product = t
  fn fetch(x) { let Boxed(v) = x; v } }
impl Derived[Boxed[Int]] { fn again(x) { send(1, spin) } }
";
    assert_objection(bad, &["Derived.again"], Some(SeedKind::While));

    let second_slot_unmarked_ok = "\
fn spin() -> Int { while false {}; 1 }
type Boxed[t] = Boxed(t)
effect Pass[t, f] { send(tag: t, g: f) -> Int }
trait Origin[a] { type Product
  fn fetch(x: a) -> Product }
trait Derived[a] : Origin[a] { fn again(x: a) -> Int ! {Pass[Int, () -> Int], Pass[Product, total () -> Int]} }
impl Origin[Boxed[t]] { type Product = t
  fn fetch(x) { let Boxed(v) = x; v } }
impl Derived[Boxed[Int]] { fn again(x) { send(1, spin) } }
";
    let (_, s) = check_labels_off(second_slot_unmarked_ok);
    assert!(s.is_accepted(), "unmarked first slot expected accepted, got {s:?}");

    let second_slot_marked_bad = "\
fn spin() -> Int { while false {}; 1 }
type Boxed[t] = Boxed(t)
effect Pass[t, f] { send(tag: t, g: f) -> Int }
fn mask_pass(f: () -> Int ! e) -> Int ! {Pass[Int, g] | e} { f() }
trait Origin[a] { type Product
  fn fetch(x: a) -> Product }
trait Derived[a] : Origin[a] { fn again(x: a) -> Int ! {Pass[Int, () -> Int], Pass[Product, total () -> Int]} }
impl Origin[Boxed[t]] { type Product = t
  fn fetch(x) { let Boxed(v) = x; v } }
impl Derived[Boxed[Int]] { fn again(x) { mask_pass(fn() { send(1, spin) }) } }
";
    assert_objection(second_slot_marked_bad, &["Derived.again"], Some(SeedKind::While));
}

#[test]
fn subtrait_impl_named_handler_label_beside_unnamed_assoc_label() {
    // An associated type read at the subtrait impl's arguments pairs an unnamed
    // label sitting beside a named handler's label.
    let ok = "\
type Boxed[t] = Boxed(t)
effect Bin[t] { put(x: t) -> Int }
effect Pass[t, f] { send(tag: t, g: f) -> Int }
trait Origin[a] { type Product
  fn fetch(x: a) -> Product }
trait Derived[a] : Origin[a] { fn again(x: a, k: () -> Int ! {Bin[Product]@s, Pass[Product, total () -> Int]}) -> Int }
impl Origin[Boxed[t]] { type Product = t
  fn fetch(x) { let Boxed(v) = x; v } }
impl Derived[Boxed[Int]] { fn again(x, k: () -> Int ! {Bin[Int]@s, Pass[Int, total () -> Int]}) -> Int { 1 } }
";
    let (_, s) = check_labels_off(ok);
    assert!(s.is_accepted(), "named handler beside unnamed expected accepted, got {s:?}");

    let bad = "\
fn spin() -> Int { while false {}; 1 }
type Boxed[t] = Boxed(t)
effect Bin[t] { put(x: t) -> Int }
effect Pass[t, f] { send(tag: t, g: f) -> Int }
trait Origin[a] { type Product
  fn fetch(x: a) -> Product }
trait Derived[a] : Origin[a] { fn again(x: a, k: () -> Int ! {Bin[Product]@s, Pass[Product, total () -> Int]}) -> Int }
impl Origin[Boxed[t]] { type Product = t
  fn fetch(x) { let Boxed(v) = x; v } }
impl Derived[Boxed[Int]] { fn again(x, k) { let f = if true { k } else { fn() { send(1, spin) } }; 1 } }
";
    assert_objection(bad, &["Derived.again"], Some(SeedKind::While));
}

#[test]
fn subtrait_impl_reads_associated_type_from_own_equation_and_builtin_instance() {
    // Subtrait impl whose supertrait associated type comes from the impl's own equation.
    let eq_pre = "\
fn spin() -> Int { while false {}; 1 }
trait Base[a] { type Out
  total fn id(x: a) -> Int }
trait Sub[a] : Base[a] { total fn get(x: a) -> Out }
type Boxed[t] = Boxed(t)
impl Base[Boxed[() -> Int ! e]] { type Out = () -> Int ! e
  fn id(x) { 1 } }
impl Sub[Boxed[t]] where Base[Boxed[t], Out = t] {
  fn get(x) { let Boxed(v) = x; v }
}
";
    let eq_ok = format!("{eq_pre}total fn go() -> Int {{ get(Boxed(fn() {{ 1 }}))() }}\n");
    let (_, s) = check_labels_off(&eq_ok);
    assert!(s.is_accepted(), "expected accepted, got {s:?}");
    let eq_bad = format!("{eq_pre}total fn go() -> Int {{ get(Boxed(spin))() }}\n");
    assert_objection(&eq_bad, &["go"], Some(SeedKind::While));

    // Subtrait impl whose supertrait associated type comes from a built-in instance.
    let bi_pre = "\
fn spin() -> Int { while false {}; 1 }
trait Pick[c] : Index[c] { total fn pick(self: c, k: Key) -> Option[Val] }
impl Pick[Array[t]] { fn pick(self, k) { if 0 <= k and k < len(self) { Some(self[k]) } else { None } } }
";
    let bi_ok = format!(
        "{bi_pre}total fn go() -> Int {{ match pick([fn() {{ 1 }}], 0) {{ Some(f) => f(), None => 0 }} }}\n"
    );
    let (_, s) = check_labels_off(&bi_ok);
    assert!(s.is_accepted(), "expected accepted, got {s:?}");
    let bi_bad = format!(
        "{bi_pre}total fn go() -> Int {{ match pick([spin], 0) {{ Some(f) => f(), None => 0 }} }}\n"
    );
    assert_objection(&bi_bad, &["go"], Some(SeedKind::While));
}

#[test]
fn proof_net_accepts_unmarked_impl_behind_bound_and_dict_key() {
    let dict_write = "\
type Boxed[t] = Boxed(t)
impl Eq[Boxed[t]] { fn eq(x, y) { true } }
impl Ord[Boxed[t]] { fn cmp(x, y) { Equal } }
type Key = Key(Boxed[() -> Int])
fn put(d: Dict[Key, Int], k: Key) -> Dict[Key, Int] { var m = d; m[k] = 2; m }
";
    let (_, s) = check_labels_off(dict_write);
    assert!(s.is_accepted(), "expected accepted for dict write, got {s:?}");

    let impl_bound = "\
type Boxed[t] = Boxed(t)
trait Check[a] { fn check(x: a) -> Int }
impl Eq[Boxed[t]] { fn eq(x, y) { true } }
type Key = Key(Boxed[() -> Int])
impl Check[Option[a]] where Eq[a] { fn check(x) { if x == x { 1 } else { 0 } } }
fn go(k: Key) -> Int { check(Some(k)) }
";
    let (_, s) = check_labels_off(impl_bound);
    assert!(s.is_accepted(), "expected accepted for impl bound, got {s:?}");
}

#[test]
fn subtrait_impl_matches_owner_effect_row_in_either_order() {
    let pre = "\
effect St[s] { getst() -> s }
effect Lg[s] { putlg(x: s) -> Int }
trait Base[a] { type Out
  total fn id(x: a) -> Int }
trait Sub[a] : Base[a] { total fn get(x: a) -> Out }
type Boxed[t] = Boxed(t)
";
    // Both effect orders on a closed row give the same accepted answer.
    for derived_row in ["{St[Int], Lg[Int]}", "{Lg[Int], St[Int]}"] {
        let src = format!(
            "{pre}\
impl Base[Boxed[() -> Int ! {{St[Int], Lg[Int]}}]] {{ type Out = Int\n  fn id(x) {{ 1 }} }}\n\
impl Sub[Boxed[() -> Int ! {derived_row}]] {{ fn get(x) {{ 1 }} }}\n\
fn go(k: () -> Int ! {{St[Int], Lg[Int]}}) -> Int {{ get(Boxed(k)) }}\n"
        );
        let (_, s) = check_labels_off(&src);
        assert!(s.is_accepted(), "expected accepted for {derived_row}, got {s:?}");
    }

    // Both effect orders on an open row give the same accepted answer.
    for derived_row in ["{St[Int], Lg[Int] | e}", "{Lg[Int], St[Int] | e}"] {
        let src = format!(
            "{pre}\
impl Base[Boxed[() -> Int ! {{St[Int], Lg[Int] | e}}]] {{ type Out = Int\n  fn id(x) {{ 1 }} }}\n\
impl Sub[Boxed[() -> Int ! {derived_row}]] {{ fn get(x) {{ 1 }} }}\n\
fn go(k: () -> Int ! {{St[Int], Lg[Int]}}) -> Int {{ get(Boxed(k)) }}\n"
        );
        let (_, s) = check_labels_off(&src);
        assert!(s.is_accepted(), "expected accepted for {derived_row}, got {s:?}");
    }

    // Both effect orders preserve written marks on a more specific subtrait head.
    for derived_row in ["{St[Int], Lg[Int]}", "{Lg[Int], St[Int]}"] {
        let bad = format!(
            "fn spin() -> Int {{ while false {{}}; 1 }}\n{pre}\
impl Base[Boxed[() -> t ! {{St[Int], Lg[Int]}}]] {{ type Out = t\n  fn id(x) {{ 1 }} }}\n\
impl Sub[Boxed[() -> (total () -> Int) ! {derived_row}]] {{ fn get(x) {{ spin }} }}\n"
        );
        assert_objection(&bad, &["Sub.get"], Some(SeedKind::While));
    }
}

#[test]
fn subtrait_impl_matches_repeated_effect_with_distinct_argument_shapes() {
    let src = "\
effect Eff[s] { read() -> s }
trait Base[a] { type Out
  total fn id(x: a) -> Int }
trait Sub[a] : Base[a] { total fn get(x: a) -> Out }
type Boxed[t] = Boxed(t)
impl Base[Boxed[() -> Int ! {Eff[Int], Eff[() -> Int]}]] { type Out = Int
  fn id(x) { 1 } }
impl Sub[Boxed[() -> Int ! {Eff[() -> Int], Eff[Int]}]] { fn get(x) { 1 } }
";
    let (_, s) = check_labels_off(src);
    assert!(s.is_accepted(), "expected accepted, got {s:?}");
}

#[test]
fn subtrait_impl_failing_effect_candidate_leaves_no_binding_behind() {
    // A candidate label that binds a type variable at its first argument and
    // fails at its second argument leaves no binding behind when matching the
    // candidate that fits.
    let src = "\
effect Pair[a, b] { pair(x: a) -> b }
trait Base[x] { type Out
  total fn id(v: x) -> Int }
trait Sub[x] : Base[x] { total fn get(v: x) -> Out }
type Boxed[t] = Boxed(t)
impl Base[Boxed[(() -> Int ! {Pair[t, Int], Pair[() -> Int, () -> Int]}, t)]] {
  type Out = t
  fn id(v) { 1 }
}
impl Sub[Boxed[(() -> Int ! {Pair[() -> Int, () -> Int], Pair[Int, Int]}, Int)]] {
  fn get(v) { 1 }
}
";
    let (_, s) = check_labels_off(src);
    assert!(s.is_accepted(), "expected accepted, got {s:?}");
}

#[test]
fn iterable_goal_meets_given_iterator_and_item_tie() {
    // Marked Iterator head behind an Iterable bound, through a generic function with `for`.
    let head_bad = "\
fn plain() -> Int { 1 }
type Box1 = Box1(Int)
type Step[t] = Step(t)
impl Iterator[Step[total () -> Int]] {
  type Item = Int
  fn next(self) { let Step(f) = self; let _ = f(); None }
}
impl Iterable[Box1] {
  type Item = Int
  type Iter = Step[() -> Int]
  fn iter(self) { Step(plain) }
}
fn walk_all(xs: c) -> Int where Iterable[c, Item = Int] { var n = 0; for x in xs { n += x }; n }
fn go() -> Int { walk_all(Box1(1)) }
";
    assert_objection(head_bad, &["go"], Some(SeedKind::WrittenFn));

    let head_ok = "\
total fn ok() -> Int { 1 }
type Box1 = Box1(Int)
type Step[t] = Step(t)
impl Iterator[Step[total () -> Int]] {
  type Item = Int
  fn next(self) { let Step(f) = self; let _ = f(); None }
}
impl Iterable[Box1] {
  type Item = Int
  type Iter = Step[total () -> Int]
  fn iter(self) { Step(ok) }
}
fn walk_all(xs: c) -> Int where Iterable[c, Item = Int] { var n = 0; for x in xs { n += x }; n }
fn go() -> Int { walk_all(Box1(1)) }
";
    assert!(check_labels_off(head_ok).1.is_accepted(), "expected accepted for total twin");

    // Carrying collection whose Iterable impl names a marked Iterator head.
    let carry_bad = "\
fn plain() -> Int { 1 }
type Bag[t] = Bag(t)
type Step[t] = Step(t)
impl Iterator[Step[total () -> Int]] {
  type Item = Int
  fn next(self) { let Step(f) = self; let _ = f(); None }
}
impl Iterable[Bag[() -> Int]] {
  type Item = Int
  type Iter = Step[() -> Int]
  fn iter(self) { let Bag(f) = self; Step(f) }
}
fn walk_all(xs: c) -> Int where Iterable[c, Item = Int] { var n = 0; for x in xs { n += x }; n }
fn go() -> Int { walk_all(Bag(plain)) }
";
    assert_objection(carry_bad, &["go"], Some(SeedKind::WrittenFn));

    let carry_ok = "\
total fn ok() -> Int { 1 }
type Bag[t] = Bag(t)
type Step[t] = Step(t)
impl Iterator[Step[total () -> Int]] {
  type Item = Int
  fn next(self) { let Step(f) = self; let _ = f(); None }
}
impl Iterable[Bag[total () -> Int]] {
  type Item = Int
  type Iter = Step[total () -> Int]
  fn iter(self) { let Bag(f) = self; Step(f) }
}
fn walk_all(xs: c) -> Int where Iterable[c, Item = Int] { var n = 0; for x in xs { n += x }; n }
fn go() -> Int { walk_all(Bag(ok)) }
";
    assert!(check_labels_off(carry_ok).1.is_accepted(), "expected accepted for carrying total twin");

    // `total fn next` behind an Iterable bound and its total twin.
    let total_next_bad = head_bad.replace("fn next(self)", "total fn next(self)");
    assert_objection(&total_next_bad, &["go"], Some(SeedKind::WrittenFn));
    let total_next_ok = head_ok.replace("fn next(self)", "total fn next(self)");
    assert!(
        check_labels_off(&total_next_ok).1.is_accepted(),
        "expected accepted for total fn next twin"
    );

    // Unmarked Iterator impl whose own bound is met by a marked impl, and its total twin.
    let iter_bound_bad = "\
fn plain() -> Int { 1 }
type Box1 = Box1(Int)
type Step[t] = Step(t)
trait Call[a] { fn call(x: a) -> Int }
impl Call[total () -> Int] { total fn call(x) { x() } }
impl Iterator[Step[t]] where Call[t] {
  type Item = Int
  fn next(self) { let Step(f) = self; let _ = call(f); None }
}
impl Iterable[Box1] {
  type Item = Int
  type Iter = Step[() -> Int]
  fn iter(self) { Step(plain) }
}
fn walk_all(xs: c) -> Int where Iterable[c, Item = Int] { var n = 0; for x in xs { n += x }; n }
fn go() -> Int { walk_all(Box1(1)) }
";
    assert_objection(iter_bound_bad, &["go"], Some(SeedKind::WrittenFn));

    let iter_bound_ok = "\
total fn ok() -> Int { 1 }
type Box1 = Box1(Int)
type Step[t] = Step(t)
trait Call[a] { fn call(x: a) -> Int }
impl Call[total () -> Int] { total fn call(x) { x() } }
impl Iterator[Step[t]] where Call[t] {
  type Item = Int
  fn next(self) { let Step(f) = self; let _ = call(f); None }
}
impl Iterable[Box1] {
  type Item = Int
  type Iter = Step[total () -> Int]
  fn iter(self) { Step(ok) }
}
fn walk_all(xs: c) -> Int where Iterable[c, Item = Int] { var n = 0; for x in xs { n += x }; n }
fn go() -> Int { walk_all(Box1(1)) }
";
    assert!(
        check_labels_off(iter_bound_ok).1.is_accepted(),
        "expected accepted for Iterator bound total twin"
    );

    // One-way Item tie: Iterator gives plain `() -> Int` while Iterable promises `total () -> Int`.
    let item_bad = "\
fn plain() -> Int { 1 }
type Box1 = Box1(Int)
type Step = Step(Int)
impl Iterator[Step] {
  type Item = () -> Int
  fn next(self) { let Step(n) = self; if n == 0 { None } else { Some((plain, Step(0))) } }
}
impl Iterable[Box1] {
  type Item = total () -> Int
  type Iter = Step
  fn iter(self) { Step(1) }
}
total fn run_total(k: total () -> Int) -> Int { k() }
fn apply_each(xs: c, f: (a) -> Int) -> Int where Iterable[c, Item = a] {
  var n = 0
  for x in xs { n += f(x) }
  n
}
fn go() -> Int { apply_each(Box1(1), run_total) }
";
    assert_objection(item_bad, &["go"], Some(SeedKind::WrittenFn));

    // One-way Item tie in the safe direction: Iterator gives `total () -> Int` while Iterable writes `() -> Int`.
    let item_weaker_ok = "\
total fn ok() -> Int { 1 }
type Box1 = Box1(Int)
type Step = Step(Int)
impl Iterator[Step] {
  type Item = total () -> Int
  fn next(self) { let Step(n) = self; if n == 0 { None } else { Some((ok, Step(0))) } }
}
impl Iterable[Box1] {
  type Item = () -> Int
  type Iter = Step
  fn iter(self) { Step(1) }
}
fn run_plain(k: () -> Int) -> Int { k() }
fn apply_each(xs: c, f: (a) -> Int) -> Int where Iterable[c, Item = a] {
  var n = 0
  for x in xs { n += f(x) }
  n
}
fn go() -> Int { apply_each(Box1(1), run_plain) }
";
    assert!(
        check_labels_off(item_weaker_ok).1.is_accepted(),
        "expected accepted when Iterator::Item is total and Iterable::Item is plain"
    );

    // Library Cursor iterator with stronger Iterable::Item vs weaker Iterable::Item.
    let lib_cursor_bad = "\
use std::list::{List, Cons, Nil}
fn plain() -> Int { 1 }
total fn run_total(k: total () -> Int) -> Int { k() }
type Box1 = Box1(Int)
impl Iterable[Box1] {
  type Item = total () -> Int
  type Iter = Cursor[List[() -> Int]]
  fn iter(self) { iter(Cons(plain, Nil)) }
}
fn apply_each(xs: c, f: (a) -> Int) -> Int where Iterable[c, Item = a] {
  var n = 0
  for x in xs { n += f(x) }
  n
}
fn go() -> Int { apply_each(Box1(1), run_total) }
";
    assert_objection(lib_cursor_bad, &["go"], Some(SeedKind::WrittenFn));

    let lib_cursor_ok = "\
use std::list::{List, Cons, Nil}
total fn ok() -> Int { 1 }
fn run_plain(k: () -> Int) -> Int { k() }
type Box1 = Box1(Int)
impl Iterable[Box1] {
  type Item = () -> Int
  type Iter = Cursor[List[total () -> Int]]
  fn iter(self) { iter(Cons(ok, Nil)) }
}
fn apply_each(xs: c, f: (a) -> Int) -> Int where Iterable[c, Item = a] {
  var n = 0
  for x in xs { n += f(x) }
  n
}
fn go() -> Int { apply_each(Box1(1), run_plain) }
";
    assert!(
        check_labels_off(lib_cursor_ok).1.is_accepted(),
        "expected accepted for library Cursor weaker Iterable::Item twin"
    );

    // Through a local generic function.
    let local_bad = "\
fn plain() -> Int { 1 }
type Box1 = Box1(Int)
type Step[t] = Step(t)
impl Iterator[Step[total () -> Int]] {
  type Item = Int
  fn next(self) { let Step(f) = self; let _ = f(); None }
}
impl Iterable[Box1] {
  type Item = Int
  type Iter = Step[() -> Int]
  fn iter(self) { Step(plain) }
}
fn go() -> Int {
  fn walk_all(xs: c) -> Int where Iterable[c, Item = Int] { var n = 0; for x in xs { n += x }; n }
  walk_all(Box1(1))
}
";
    assert_objection(local_bad, &["go"], Some(SeedKind::WrittenFn));

    let local_ok = "\
total fn ok() -> Int { 1 }
type Box1 = Box1(Int)
type Step[t] = Step(t)
impl Iterator[Step[total () -> Int]] {
  type Item = Int
  fn next(self) { let Step(f) = self; let _ = f(); None }
}
impl Iterable[Box1] {
  type Item = Int
  type Iter = Step[total () -> Int]
  fn iter(self) { Step(ok) }
}
fn go() -> Int {
  fn walk_all(xs: c) -> Int where Iterable[c, Item = Int] { var n = 0; for x in xs { n += x }; n }
  walk_all(Box1(1))
}
";
    assert!(check_labels_off(local_ok).1.is_accepted(), "expected accepted for local generic twin");

    // Through a trait's default body with Iterable as a supertrait.
    let default_bad = "\
fn plain() -> Int { 1 }
type Box1 = Box1(Int)
type Step[t] = Step(t)
impl Iterator[Step[total () -> Int]] {
  type Item = Int
  fn next(self) { let Step(f) = self; let _ = f(); None }
}
impl Iterable[Box1] {
  type Item = Int
  type Iter = Step[() -> Int]
  fn iter(self) { Step(plain) }
}
trait Count[a] : Iterable[a] { fn count_all(self: a) -> Int { var n = 0; for x in self { n += 1 }; n } }
impl Count[Box1] {}
fn go() -> Int { count_all(Box1(1)) }
";
    assert_objection(default_bad, &["go"], Some(SeedKind::WrittenFn));

    let default_ok = "\
fn plain() -> Int { 1 }
type Box1 = Box1(Int)
type Step[t] = Step(t)
impl Iterator[Step[t]] {
  type Item = Int
  fn next(self) { None }
}
impl Iterable[Box1] {
  type Item = Int
  type Iter = Step[() -> Int]
  fn iter(self) { Step(plain) }
}
trait Count[a] : Iterable[a] { fn count_all(self: a) -> Int { var n = 0; for x in self { n += 1 }; n } }
impl Count[Box1] {}
fn go() -> Int { count_all(Box1(1)) }
";
    assert!(check_labels_off(default_ok).1.is_accepted(), "expected accepted for default body twin");

    // Through an impl with an Iterable bound.
    let impl_bound_bad = "\
fn plain() -> Int { 1 }
type Box1 = Box1(Int)
type Step[t] = Step(t)
impl Iterator[Step[total () -> Int]] {
  type Item = Int
  fn next(self) { let Step(f) = self; let _ = f(); None }
}
impl Iterable[Box1] {
  type Item = Int
  type Iter = Step[() -> Int]
  fn iter(self) { Step(plain) }
}
type Wrap[a] = Wrap(a)
trait Work[a] { fn work(x: a) -> Int }
impl Work[Wrap[a]] where Iterable[a, Item = Int] {
  fn work(x) { let Wrap(xs) = x; var n = 0; for y in xs { n += y }; n }
}
fn go() -> Int { work(Wrap(Box1(1))) }
";
    assert_objection(impl_bound_bad, &["go"], Some(SeedKind::WrittenFn));

    let impl_bound_ok = "\
fn plain() -> Int { 1 }
type Box1 = Box1(Int)
type Step[t] = Step(t)
impl Iterator[Step[t]] {
  type Item = Int
  fn next(self) { None }
}
impl Iterable[Box1] {
  type Item = Int
  type Iter = Step[() -> Int]
  fn iter(self) { Step(plain) }
}
type Wrap[a] = Wrap(a)
trait Work[a] { fn work(x: a) -> Int }
impl Work[Wrap[a]] where Iterable[a, Item = Int] {
  fn work(x) { let Wrap(xs) = x; var n = 0; for y in xs { n += y }; n }
}
fn go() -> Int { work(Wrap(Box1(1))) }
";
    assert!(
        check_labels_off(impl_bound_ok).1.is_accepted(),
        "expected accepted for impl Iterable bound twin"
    );

    // Unmarked iterator holding a plain function with nothing requiring termination.
    let unmarked_ok = "\
type Box1 = Box1(Int)
type Step[t] = Step(t)
impl Iterator[Step[() -> Int]] {
  type Item = Int
  fn next(self) { let Step(f) = self; let _ = f(); None }
}
impl Iterable[Box1] {
  type Item = Int
  type Iter = Step[() -> Int]
  fn iter(self) { Step(fn() { 1 }) }
}
fn walk_all(xs: c) -> Int where Iterable[c, Item = Int] { var n = 0; for x in xs { n += x }; n }
fn go() -> Int { walk_all(Box1(1)) }
";
    assert!(check_labels_off(unmarked_ok).1.is_accepted(), "expected accepted for unmarked iterator");
}

#[test]
fn effect_law_reports_unparameterized_eq_impl_carrying_fn() {
    // Effect law in a program with an unparameterized Eq impl whose head carries a function type.
    let result_law = "\
fn one() -> Int { 1 }
type W[t] = W(t)
impl Eq[W[total () -> Int]] {
  fn eq(a: W[total () -> Int], b: W[total () -> Int]) -> Bool {
    let W(f) = a
    f() == 0
  }
}
effect Ask {
  ask() -> W[() -> Int]
  law same() { ask() } == { ask() }
}
fn run(body: () -> a ! {Ask | e}) -> a ! e {
  handle body() { ask() => resume(W(one)) }
}
test laws Ask for run
";
    assert_eq!(reports(result_law), [("law_eq_fn_impl", 16)]);

    // Handler state holding the value reports the same kind at the effect law.
    let state_law = "\
fn one() -> Int { 1 }
type W[t] = W(t)
impl Eq[W[total () -> Int]] {
  fn eq(a: W[total () -> Int], b: W[total () -> Int]) -> Bool {
    let W(f) = a
    f() == 0
  }
}
effect Tick {
  tick() -> Int
  law same() { tick() } == { tick() }
}
fn run(body: () -> a ! {Tick | e}) -> a ! e {
  handle { body() } state s = W(one) {
    tick() => resume(1)
  }
}
test laws Tick for run
";
    assert_eq!(reports(state_law), [("law_eq_fn_impl", 18)]);

    // Every effect law in the program reports `law_eq_fn_impl`.
    let two_laws = "\
fn one() -> Int { 1 }
type W[t] = W(t)
impl Eq[W[total () -> Int]] {
  fn eq(a: W[total () -> Int], b: W[total () -> Int]) -> Bool {
    let W(f) = a
    f() == 0
  }
}
effect Ask {
  ask() -> W[() -> Int]
  law first() { ask() } == { ask() }
  law second() { ask() } == { ask() }
}
fn run(body: () -> a ! {Ask | e}) -> a ! e {
  handle body() { ask() => resume(W(one)) }
}
test laws Ask for run
";
    assert_eq!(reports(two_laws), [("law_eq_fn_impl", 17), ("law_eq_fn_impl", 17)]);

    // Plain unparameterized Eq impl (no function type in head): accepted.
    let plain_eq = "\
type P = P(Int)
impl Eq[P] {
  fn eq(a: P, b: P) -> Bool {
    let P(x) = a
    let P(y) = b
    x == y
  }
}
effect Ask {
  ask() -> P
  law same() { ask() } == { ask() }
}
fn run(body: () -> a ! {Ask | e}) -> a ! e {
  handle body() { ask() => resume(P(1)) }
}
test laws Ask for run
";
    assert!(check_labels_off(plain_eq).1.is_accepted(), "expected accepted for plain Eq impl");

    // Parameterized Eq impl is never selected by an effect law: no `law_eq_fn_impl`.
    let generic_eq = "\
fn one() -> Int { 1 }
type W[t] = W(t)
impl Eq[W[t]] {
  fn eq(a: W[t], b: W[t]) -> Bool { true }
}
effect Ask {
  ask() -> W[() -> Int]
  law same() { ask() } == { ask() }
}
fn run(body: () -> a ! {Ask | e}) -> a ! e {
  handle body() { ask() => resume(W(one)) }
}
test laws Ask for run
";
    assert!(
        check_labels_off(generic_eq).1.is_accepted(),
        "expected accepted for parameterized Eq impl"
    );

    // Parameterized Eq impl whose head also mentions a function type is still excluded.
    let generic_marked_eq = "\
fn one() -> Int { 1 }
type Pair2[t, u] = Pair2(t, u)
impl Eq[Pair2[t, total () -> Int]] {
  fn eq(a: Pair2[t, total () -> Int], b: Pair2[t, total () -> Int]) -> Bool {
    let Pair2(_, f) = a
    f() == 0
  }
}
effect Ask {
  ask() -> Int
  law same() { ask() } == { ask() }
}
fn run(body: () -> a ! {Ask | e}) -> a ! e {
  handle body() { ask() => resume(one()) }
}
test laws Ask for run
";
    assert!(
        check_labels_off(generic_marked_eq).1.is_accepted(),
        "expected accepted for parameterized Eq impl carrying fn"
    );

    // Marked Eq impl in a program whose only laws are trait laws or properties: no `law_eq_fn_impl`.
    let trait_law_only = "\
type W[t] = W(t)
impl Eq[W[total () -> Int]] {
  fn eq(a: W[total () -> Int], b: W[total () -> Int]) -> Bool {
    let W(f) = a
    f() == 0
  }
}
trait Zero[a] { fn zero() -> a  law id(x: a) { true } }
impl Zero[Int] { fn zero() { 0 } }
";
    assert!(
        check_labels_off(trait_law_only).1.is_accepted(),
        "expected accepted for trait law only"
    );

    let prop_only = "\
type W[t] = W(t)
impl Eq[W[total () -> Int]] {
  fn eq(a: W[total () -> Int], b: W[total () -> Int]) -> Bool {
    let W(f) = a
    f() == 0
  }
}
test \"trivial\" (x: Int) { x == x }
";
    assert!(check_labels_off(prop_only).1.is_accepted(), "expected accepted for property only");
}

#[test]
fn effect_law_reports_eq_impl_reaching_carrying_where_clause() {
    // Plain-head Eq impl reaching a carrying where clause two impls deep.
    let two_deep = "\
fn one() -> Int { 1 }
trait Make[a] { type Out
  total fn make(x: a) -> Out }
impl Make[Int] { type Out = () -> Int
  fn make(x) { one } }
trait Step[a] { total fn step(x: a) -> Int }
impl Step[Int] where Make[Int, Out = total () -> Int] {
  fn step(x) { make(x)() }
}
type Tag = Tag(Int)
impl Eq[Tag] where Step[Int] {
  fn eq(a: Tag, b: Tag) -> Bool { let _ = step(1); true }
}
effect Read {
  read() -> Tag
  law same() { read() } == { read() }
}
fn run(body: () -> a ! {Read | e}) -> a ! e {
  handle body() { read() => resume(Tag(1)) }
}
test laws Read for run
";
    assert_eq!(reports(two_deep), [("law_eq_fn_impl", 21)]);

    // Plain-head Eq impl reaching a carrying where clause three impls deep through Iterable.
    let three_deep_iterable = "\
fn one() -> Int { 1 }
trait Make[a] { type Out
  total fn make(x: a) -> Out }
impl Make[Int] { type Out = () -> Int
  fn make(x) { one } }
trait Step[a] { total fn step(x: a) -> Int }
impl Step[Int] where Make[Int, Out = total () -> Int] {
  fn step(x) { make(x)() }
}
type Bag = Bag(Int)
type BagIter = BagIter(Int)
impl Iterator[BagIter] where Step[Int] {
  type Item = Int
  fn next(self) { let _ = step(1); None }
}
impl Iterable[Bag] {
  type Item = Int
  type Iter = BagIter
  fn iter(self) { BagIter(0) }
}
type Tag = Tag(Int)
impl Eq[Tag] where Iterable[Bag] {
  fn eq(a: Tag, b: Tag) -> Bool { let _ = iter(Bag(0)); true }
}
effect Read {
  read() -> Tag
  law same() { read() } == { read() }
}
fn run(body: () -> a ! {Read | e}) -> a ! e {
  handle body() { read() => resume(Tag(1)) }
}
test laws Read for run
";
    assert_eq!(reports(three_deep_iterable), [("law_eq_fn_impl", 32)]);

    // Same chains without any carrying clause are accepted.
    let two_deep_plain = "\
trait Make[a] { type Out
  total fn make(x: a) -> Out }
impl Make[Int] { type Out = Int
  fn make(x) { x } }
trait Step[a] { total fn step(x: a) -> Int }
impl Step[Int] where Make[Int, Out = Int] {
  fn step(x) { make(x) }
}
type Tag = Tag(Int)
impl Eq[Tag] where Step[Int] {
  fn eq(a: Tag, b: Tag) -> Bool { let _ = step(1); true }
}
effect Read {
  read() -> Tag
  law same() { read() } == { read() }
}
fn run(body: () -> a ! {Read | e}) -> a ! e {
  handle body() { read() => resume(Tag(1)) }
}
test laws Read for run
";
    assert!(
        check_labels_off(two_deep_plain).1.is_accepted(),
        "expected accepted for two-deep plain Eq chain"
    );

    let three_deep_plain = "\
trait Make[a] { type Out
  total fn make(x: a) -> Out }
impl Make[Int] { type Out = Int
  fn make(x) { x } }
trait Step[a] { total fn step(x: a) -> Int }
impl Step[Int] where Make[Int, Out = Int] {
  fn step(x) { make(x) }
}
type Bag = Bag(Int)
type BagIter = BagIter(Int)
impl Iterator[BagIter] where Step[Int] {
  type Item = Int
  fn next(self) { let _ = step(1); None }
}
impl Iterable[Bag] {
  type Item = Int
  type Iter = BagIter
  fn iter(self) { BagIter(0) }
}
type Tag = Tag(Int)
impl Eq[Tag] where Iterable[Bag] {
  fn eq(a: Tag, b: Tag) -> Bool { let _ = iter(Bag(0)); true }
}
effect Read {
  read() -> Tag
  law same() { read() } == { read() }
}
fn run(body: () -> a ! {Read | e}) -> a ! e {
  handle body() { read() => resume(Tag(1)) }
}
test laws Read for run
";
    assert!(
        check_labels_off(three_deep_plain).1.is_accepted(),
        "expected accepted for three-deep plain Iterable Eq chain"
    );
}

#[test]
fn entry_meets_display_for_uncaught_non_string_throws() {
    // Entry `main` throwing `W(one)` meets `Display[W[total () -> Int]]` and
    // objects on `main` when `one` may loop.
    let display_bad = "\
type W[a] = W(a)
impl Display[W[total () -> Int]] {
  fn display(x) { let W(f) = x; let _ = f(); \"bad\" }
}
pub fn one() -> Int { 1 }
fn main() { throw(W(one)) }
";
    let (_, s) = check_labels_off(display_bad);
    assert!(s.unsupported.is_empty(), "expected objection, got {s:?}");
    assert_eq!(owner_names(&s), vec!["main"]);
    assert_eq!(s.objections[0].seed.kind, SeedKind::PubFn);

    // The same holds when `Display` falls back to a hand-written `Show` impl.
    let show_bad = "\
type W[a] = W(a)
impl Show[W[total () -> Int]] {
  fn show(x) { let W(f) = x; let _ = f(); \"bad\" }
}
pub fn one() -> Int { 1 }
fn main() { throw(W(one)) }
";
    let (_, s) = check_labels_off(show_bad);
    assert!(s.unsupported.is_empty(), "expected objection, got {s:?}");
    assert_eq!(owner_names(&s), vec!["main"]);
    assert_eq!(s.objections[0].seed.kind, SeedKind::PubFn);

    // With `total fn one`, both `Display` and `Show` accept.
    for trait_impl in [
        "impl Display[W[total () -> Int]] { fn display(x) { let W(f) = x; let _ = f(); \"ok\" } }",
        "impl Show[W[total () -> Int]] { fn show(x) { let W(f) = x; let _ = f(); \"ok\" } }",
    ] {
        let ok = format!(
            "type W[a] = W(a)\n{trait_impl}\ntotal fn one() -> Int {{ 1 }}\nfn main() {{ throw(W(one)) }}\n"
        );
        let (_, s) = check_labels_off(&ok);
        assert!(s.is_accepted(), "expected accepted for total `one`, got {s:?}");
    }

    // A thrown data type whose field carries a `Show` impl with a marked head
    // follows derived `Display` into its field and objects on `main`.
    let nested_show = "\
type W[a] = W(a)
type Outer = Outer(W[() -> Int])
impl Show[W[total () -> Int]] {
  fn show(x) { let W(f) = x; let _ = f(); \"bad\" }
}
pub fn one() -> Int { 1 }
fn main() { throw(Outer(W(one))) }
";
    assert_objection(nested_show, &["main"], Some(SeedKind::WrittenFn));

    // A thrown value carrying a function with no `Display` or `Show` impl at
    // all (structural printing) reports rather than accepting.
    let bare_fn = "\
pub fn one() -> Int { 1 }
fn main() { throw(one) }
";
    let (_, s) = check_labels_off(bare_fn);
    assert!(!s.is_accepted(), "expected report for bare function throw, got {s:?}");
    assert!(
        s.unsupported.iter().any(|u| u.kind == "derived_fn_instance" && u.line == 2),
        "expected derived_fn_instance at main line 2, got {s:?}"
    );

    let plain_box_fn = "\
type Boxed[a] = Boxed(a)
pub fn one() -> Int { 1 }
fn main() { throw(Boxed(one)) }
";
    let (_, s) = check_labels_off(plain_box_fn);
    assert!(!s.is_accepted(), "expected report for boxed function throw, got {s:?}");
    assert!(
        s.unsupported.iter().any(|u| u.kind == "derived_fn_instance" && u.line == 3),
        "expected derived_fn_instance at main line 3, got {s:?}"
    );

    // Throwing `String` or a plain data type with no hand-written impl accepts.
    let string_throw = "fn main() { throw(\"plain\") }\n";
    let (_, s) = check_labels_off(string_throw);
    assert!(s.is_accepted(), "expected String throw accepted, got {s:?}");

    let plain_data_throw = "\
type ErrCode = ErrCode(Int)
fn main() { throw(ErrCode(1)) }
";
    let (_, s) = check_labels_off(plain_data_throw);
    assert!(s.is_accepted(), "expected plain data throw accepted, got {s:?}");

    // A function named `main` in a non-entry module gets no entry `Display`
    // goal when the entry module handles its error.
    let lib_src = "\
pub type W[a] = W(a)
impl Display[W[total () -> Int]] {
  fn display(x) { let W(f) = x; let _ = f(); \"bad\" }
}
pub fn one() -> Int { 1 }
pub fn main() { throw(W(one)) }
";
    let entry_src = "\
use lib
fn main() {
  handle lib::main() { throw(_) => () }
}
";
    let loader = driver::memory_loader(vec![("lib.ker".to_string(), lib_src.to_string())]);
    let checked = driver::check_labels_off(driver::load("main.ker", entry_src, &loader));
    assert!(checked.ok(), "expected labels-off inference to succeed:\n{}", checked.render());
    let s = termination::check(&checked.resolved, &checked.typed, &checked.sources, true);
    assert!(s.is_accepted(), "expected non-entry `main` accepted when handled, got {s:?}");

    // Calling the entry `main` from another function under a handler does not
    // carry the entry's `Display` demand into the caller.
    let handled_entry_call = "\
type W[a] = W(a)
impl Display[W[total () -> Int]] {
  fn display(x) { let W(f) = x; let _ = f(); \"ok\" }
}
total fn ok() -> Int { 1 }
pub fn one() -> Int { 1 }
fn main() { throw(W(ok)) }
fn caller() {
  handle {
    if false { main() } else { throw(W(one)) }
  } {
    throw(_) => ()
  }
}
";
    let (_, s) = check_labels_off(handled_entry_call);
    assert!(s.is_accepted(), "expected handled call to `main` accepted, got {s:?}");
}

#[test]
fn entry_main_meets_its_where_clause() {
    let broken = "\
fn plain() -> Int { 1 }
trait Give[a] {
  type Out
  total fn give(x: a) -> Out
}
impl Give[Int] {
  type Out = () -> Int
  fn give(x) { plain }
}
fn main() -> Int where Give[Int, Out = total () -> Int] { 0 }
";
    assert_objection(broken, &["main"], Some(SeedKind::WrittenFn));

    let held = "\
total fn ok() -> Int { 1 }
trait Give[a] {
  type Out
  total fn give(x: a) -> Out
}
impl Give[Int] {
  type Out = total () -> Int
  fn give(x) { ok }
}
fn main() -> Int where Give[Int, Out = total () -> Int] { 0 }
";
    assert!(check_labels_off(held).1.is_accepted());
}

#[test]
fn duplicate_clause_bounds_key_on_written_subject_and_tie_repeated_equations() {
    // Two distinct parameters bound by one trait on an impl stay distinct when
    // instantiated at the same function type: only the parameter handed to a
    // `total` head is required to finish.
    let two_param_pre = "\
trait Run[a] { total fn run(x: a) -> Int }
trait Need[a] { total fn need(x: a) -> Int }
impl Run[() -> Int ! e] { fn run(k) { 1 } }
impl Need[total () -> Int] { fn need(k) { k() } }
type Two[a, b] = Two(a, b)
impl Run[Two[a, b]] where Run[a], Run[b], Need[b] {
  fn run(x) { let Two(y, z) = x; run(y) + need(z) }
}
";
    let two_param_ok = format!(
        "{two_param_pre}fn go(m: () -> Int, k: total () -> Int) -> Int {{ run(Two(m, k)) }}\n"
    );
    assert!(
        check_labels_off(&two_param_ok).1.is_accepted(),
        "expected distinct impl bounds at one type to stay separate"
    );

    let two_param_bad = format!(
        "{two_param_pre}fn go(m: total () -> Int, k: () -> Int) -> Int {{ run(Two(m, k)) }}\n"
    );
    assert_objection(&two_param_bad, &["go"], Some(SeedKind::WrittenFn));

    // A bound written twice on one impl parameter with conflicting marks objects.
    let impl_real_dup = "\
trait Give[a] { type Out
  total fn give(x: a) -> Out }
trait Run[a] { total fn run(x: a) -> Int }
type Wrap[t] = Wrap(t)
impl Run[Wrap[a]] where Give[a, Out = total () -> Int], Give[a, Out = () -> Int] {
  fn run(x) { 1 }
}
";
    assert_objection(impl_real_dup, &["Run", "Run.run"], Some(SeedKind::WrittenFn));

    // One equation written twice inside a single bound with differing marks
    // objects at the function even when unused.
    for clause in [
        "Give[a, Out = total () -> Int, Out = () -> Int]",
        "Give[a, Out = () -> Int, Out = total () -> Int]",
    ] {
        let src = format!(
            "trait Give[a] {{ type Out\n  total fn give(x: a) -> Out }}\ntotal fn f(x: a) -> Int where {clause} {{ 1 }}\n"
        );
        assert_objection(&src, &["f"], Some(SeedKind::WrittenFn));
    }

    // One equation written twice inside a single bound with matching marks is accepted.
    for clause in [
        "Give[a, Out = total () -> Int, Out = total () -> Int]",
        "Give[a, Out = () -> Int, Out = () -> Int]",
    ] {
        let src = format!(
            "trait Give[a] {{ type Out\n  total fn give(x: a) -> Out }}\ntotal fn f(x: a) -> Int where {clause} {{ 1 }}\n"
        );
        assert!(
            check_labels_off(&src).1.is_accepted(),
            "expected matching repeated equation to be accepted:\n{src}"
        );
    }
}

#[test]
fn impl_without_methods_checks_its_where_clause() {
    // An impl inheriting default methods with conflicting duplicate bounds objects at the impl.
    let conflicting = "\
trait Give[a] { type Out
  total fn give(x: a) -> Out }
trait Run[a] { total fn run(x: a) -> Int { 1 } }
type Wrap[t] = Wrap(t)
impl Run[Wrap[a]] where Give[a, Out = total () -> Int], Give[a, Out = () -> Int] {}
";
    assert_objection(conflicting, &["Run"], Some(SeedKind::WrittenFn));

    // Same impl with matching duplicate marks is accepted.
    let matching = "\
trait Give[a] { type Out
  total fn give(x: a) -> Out }
trait Run[a] { total fn run(x: a) -> Int { 1 } }
type Wrap[t] = Wrap(t)
impl Run[Wrap[a]] where Give[a, Out = total () -> Int], Give[a, Out = total () -> Int] {}
";
    assert!(
        check_labels_off(matching).1.is_accepted(),
        "expected methodless impl with matching marks to be accepted"
    );
}

#[test]
fn plain_where_bound_at_function_holding_tuple_array_and_data_type() {
    let pre = "\
type Wrap[a] = Wrap(a)
impl Show[Wrap[total () -> Int]] { fn show(x) { let Wrap(f) = x; \"{f()}\" } }
type Bx[t] = Bx(t)
impl Show[Bx[t]] where Show[t] { fn show(x) { let Bx(v) = x; show(v) } }
type Holder[a, b] = Holder(a, b)
";
    for expr in ["Bx((Wrap(k), 1))", "Bx([Wrap(k)])", "Bx(Holder(Wrap(k), 1))"] {
        let ok_src = format!("{pre}fn go(k: total () -> Int) -> String {{ show({expr}) }}\n");
        assert!(
            check_labels_off(&ok_src).1.is_accepted(),
            "expected accepted for plain bound at {expr}:\n{ok_src}"
        );
        let bad_src = format!("{pre}fn go(k: () -> Int) -> String {{ show({expr}) }}\n");
        assert_objection(&bad_src, &["go"], Some(SeedKind::WrittenFn));
    }
}

#[test]
fn enclosing_iterable_bound_leaves_given_iterator_to_caller_and_concrete_frame_wins() {
    // A function whose bound names an iterator type and never asks for an item
    // is accepted alone; when called with a breaking instance, the caller alone
    // is named.
    let iter_unrun = "\
fn plain() -> Int { 1 }
type It[a] = It(a)
impl Iterator[It[total () -> Int]] {
  type Item = Int
  fn next(self) { let It(g) = self; let _ = g(); None }
}
fn g(xs: c) -> Int where Iterable[c, Iter = It[() -> Int], Item = Int] {
  let _ = iter(xs)
  0
}
";
    assert!(
        check_labels_off(iter_unrun).1.is_accepted(),
        "expected function that never runs the bound's iterator to be accepted"
    );

    let iter_unrun_called = format!(
        "{iter_unrun}\
type Col = Col(Int)
impl Iterable[Col] {{
  type Item = Int
  type Iter = It[() -> Int]
  fn iter(self) {{ It(plain) }}
}}
fn go() -> Int {{ g(Col(1)) }}
"
    );
    assert_objection(&iter_unrun_called, &["go"], Some(SeedKind::WrittenFn));

    // A `for` over a concrete collection whose bound writes `Item` and omits
    // `Iter` reads `Item` from the bound: accepted alone, and the caller alone
    // is named when the concrete instance breaks the bound.
    let concrete_for = "\
type Bag = Bag(Int)
type BagIter = BagIter(Int)
impl Iterator[BagIter] {
  type Item = () -> Int
  fn next(self) { None }
}
impl Iterable[Bag] {
  type Item = () -> Int
  type Iter = BagIter
  fn iter(self) { BagIter(0) }
}
fn each(xs: Bag) -> Int where Iterable[Bag, Item = total () -> Int] {
  var n = 0
  for f in xs { n += f() }
  n
}
";
    assert!(
        check_labels_off(concrete_for).1.is_accepted(),
        "expected concrete collection `for` under enclosing `Item` bound to be accepted alone"
    );

    let concrete_for_called = format!("{concrete_for}fn go() -> Int {{ each(Bag(0)) }}\n");
    assert_objection(&concrete_for_called, &["go"], Some(SeedKind::WrittenFn));
}

#[test]
fn impl_index_matches_constructor_blanket_tuple_and_fn_heads() {
    // Constructor heads, blanket variable heads, tuple heads, and function
    // heads are all found through the indexed lookup in declaration order.
    let src = "\
trait Tag[a] { total fn tag(x: a) -> Int }
trait Run[a] { total fn run(x: a) -> Int }
type Boxed[a] = Boxed(a)
impl Tag[Boxed[Int]] { fn tag(x) { 1 } }
impl Tag[(Int, Int)] { fn tag(x) { 2 } }
impl Run[total () -> Int] { fn run(f) { f() } }
trait Blanket[a] { total fn blk(x: a) -> Int }
impl Blanket[a] { fn blk(x) { 0 } }
type Nest[a] = NLeaf(a) | NStep(Nest[(a, a)])
type Wrap[t] = Wrap(t)
impl Show[Wrap[total () -> Int]] { fn show(x) { let Wrap(f) = x; \"{f()}\" } }

fn use_all(k: total () -> Int) -> Int {
  tag(Boxed(1)) + tag((1, 2)) + run(k) + blk(Boxed(1)) + blk((1, 2))
}
fn use_nest(x: Nest[Wrap[total () -> Int]]) -> String { show(x) }
";
    let (checked, res) = check_labels_off(src);
    assert!(checked.ok(), "{}", checked.render());
    assert!(res.is_unsupported(), "expected Nest[Wrap[total () -> Int]] derived_fn_instance");
    assert_eq!(res.unsupported[0].kind, "derived_fn_instance");

    let ok_only = "\
trait Tag[a] { total fn tag(x: a) -> Int }
trait Run[a] { total fn run(x: a) -> Int }
type Boxed[a] = Boxed(a)
impl Tag[Boxed[Int]] { fn tag(x) { 1 } }
impl Tag[(Int, Int)] { fn tag(x) { 2 } }
impl Run[total () -> Int] { fn run(f) { f() } }
trait Blanket[a] { total fn blk(x: a) -> Int }
impl Blanket[a] { fn blk(x) { 0 } }
fn use_all(k: total () -> Int) -> Int {
  tag(Boxed(1)) + tag((1, 2)) + run(k) + blk(Boxed(1)) + blk((1, 2))
}
";
    assert!(check_labels_off(ok_only).1.is_accepted());

    let bad_only = "\
trait Run[a] { total fn run(x: a) -> Int }
impl Run[total () -> Int] { fn run(f) { f() } }
fn use_bad(k: () -> Int) -> Int { run(k) }
";
    assert_objection(bad_only, &["use_bad"], Some(SeedKind::WrittenFn));
}

#[test]
fn impl_index_candidates_preserve_written_order() {
    use ker::infer::Instance;
    use ker::types::{Ty, TyCon};

    let src = "\
trait Tag[a] { total fn tag(x: a) -> Int }
type Boxed[a] = Boxed(a)
impl Tag[Boxed[Int]] { fn tag(x) { 1 } }
impl Tag[(Int, Int)] { fn tag(x) { 2 } }
impl Tag[Boxed[String]] { fn tag(x) { 3 } }
impl Tag[(String, String)] { fn tag(x) { 4 } }
impl Tag[Bool] { fn tag(x) { 5 } }
fn main() -> Int { 0 }
";
    let front = driver::load("cand_impl_order.ker", src, &driver::no_loader);
    let checked = driver::check_labels_off(front);
    assert!(checked.ok(), "{}", checked.render());

    let tag_tr = checked.resolved.traits.iter().find(|t| t.name == "Tag").unwrap().id;
    let boxed_tid = checked.resolved.types.iter().find(|ti| ti.name == "Boxed").unwrap().id;
    let tag_impls: Vec<_> = checked
        .resolved
        .impls
        .iter()
        .filter(|imp| imp.trait_id == Some(tag_tr))
        .map(|imp| imp.id)
        .collect();
    assert_eq!(tag_impls.len(), 5);
    let [imp_boxed_int, imp_tup_int, imp_boxed_str, imp_tup_str, imp_bool] =
        [tag_impls[0], tag_impls[1], tag_impls[2], tag_impls[3], tag_impls[4]];

    // Constructor lookup merges constructor and wildcard buckets in written order.
    let boxed_cands =
        checked.typed.impl_candidates(tag_tr, &Ty::Con(TyCon::Adt(boxed_tid), vec![Ty::int()]));
    assert_eq!(boxed_cands, vec![imp_boxed_int, imp_tup_int, imp_boxed_str, imp_tup_str]);

    // Wildcard lookup preserves written order.
    let tup_cands = checked.typed.impl_candidates(tag_tr, &Ty::Tuple(vec![Ty::int(), Ty::int()]));
    assert_eq!(tup_cands, vec![imp_tup_int, imp_tup_str]);

    // Error lookup returns all impls of the trait in written order.
    let err_cands = checked.typed.impl_candidates(tag_tr, &Ty::Error);
    assert_eq!(err_cands, vec![imp_boxed_int, imp_tup_int, imp_boxed_str, imp_tup_str, imp_bool]);

    // `instance_for` selects the first matching impl in written order when
    // multiple heads fit `Boxed[Error]`.
    let first_boxed = checked.typed.instance_for(
        &checked.resolved,
        tag_tr,
        &Ty::Con(TyCon::Adt(boxed_tid), vec![Ty::Error]),
    );
    assert!(
        matches!(first_boxed, Some(Instance::Impl(id, _)) if id == imp_boxed_int),
        "expected first written Boxed impl {imp_boxed_int:?}, got {first_boxed:?}"
    );

    // When two impls overlap (coherence rejects the program), the first
    // written impl still decides whether the termination pass objects.
    let overlap_src = "\
trait Run[a] { total fn run(x: a) -> Int }
type Boxed[a] = Boxed(a)
impl Run[Boxed[total () -> Int]] { fn run(x) { 1 } }
impl Run[Boxed[a]] { fn run(x) { 1 } }
fn go(f: () -> Int) -> Int { run(Boxed(f)) }
";
    let overlap_front = driver::load("overlap_order.ker", overlap_src, &driver::no_loader);
    let overlap_checked = driver::check_labels_off(overlap_front);
    assert!(!overlap_checked.ok(), "expected coherence error on overlapping impls");
    let overlap_res = termination::check(
        &overlap_checked.resolved,
        &overlap_checked.typed,
        &overlap_checked.sources,
        true,
    );
    assert_eq!(
        overlap_res.objections.iter().map(|o| o.owner_name()).collect::<Vec<_>>(),
        vec!["go"],
        "expected first written marked impl to trigger objection on `go`, got {overlap_res:?}"
    );
}

#[test]
fn byte_and_unit_counts_are_repeatable_across_runs() {
    // Env shape near a hash-table resize threshold with repeated local closures
    // inserting and removing parameters from `BodyWalker::env`.
    let mut env_src = String::from(
        "fn ap(f: (Int, Int, Int, Int, Int, Int, Int, Int) -> Int) -> Int { f(1, 1, 1, 1, 1, 1, 1, 1) }\n\
         fn go() -> Int {\n",
    );
    for i in 0..430 {
        env_src.push_str(&format!("  let x{i} = {i}\n"));
    }
    for _ in 0..12 {
        env_src.push_str("  let _ = ap(fn(a0, a1, a2, a3, a4, a5, a6, a7) { a0 })\n");
    }
    env_src.push_str("  0\n}\nfn main() -> Int { 0 }\n");

    let handler_src = "\
effect E1 { op1(x: Int) -> Int }
effect E2 { op2(x: Int) -> Int }
fn run_nested() -> Int {
  handle {
    handle { op1(op2(1)) } { op2(x) => resume(x + 1) }
  } { op1(x) => resume(x + 1) }
}
fn main() -> Int { run_nested() }
";

    let record_src = "\
fn use_rec(r: { a: total () -> Int, b: Int, c: Int }) -> Int { (r.a)() + r.b + r.c }
fn go() -> Int { use_rec({ a: fn() { 1 }, b: 2, c: 3 }) }
";

    let assoc_src = "\
trait Step[a] { type Out
  total fn step(x: a) -> Out }
fn chain(x0) {
  let x1 = step(x0)
  let x2 = step(x1)
  let x3 = step(x2)
  x3
}
fn main() -> Int { 0 }
";

    let cases: [(&str, &str); 4] = [
        ("env_threshold", &env_src),
        ("nested_handlers", handler_src),
        ("written_record", record_src),
        ("assoc_chain", assoc_src),
    ];

    for (name, src) in cases {
        let run_once = || {
            let front = driver::load("det.ker", src, &driver::no_loader);
            let checked = driver::check_labels_off(front);
            assert!(checked.ok(), "{name}: {}", checked.render());
            let (res, run) =
                termination::check_with_units(&checked.resolved, &checked.typed, &checked.sources, true);
            assert!(res.is_accepted(), "{name}: {res:?}");
            (run.used, run.requested, run.peak)
        };
        let first = run_once();
        let second = run_once();
        assert_eq!(
            first, second,
            "{name}: counts drifted between runs: first={first:?}, second={second:?}"
        );
    }
}

#[test]
fn shared_var_two_nested_sinks_charge_equal_units_in_both_orders() {
    // A callable `c` reaches its own sink in round 1 and a nested callable's
    // sink in round 2 (order `cd`) or both in round 1 (order `dc`). Tracking
    // `sent_to_must_finish` keeps `to_must_finish` from firing a second time.
    let pre = "\
fn one() -> Int { 1 }
fn go() -> Int {
  var v1 = one
  var v2 = one
";
    let fn_c = "\
  let c = fn(f) {
    v1 = f
    total fn inner1() -> Int { f() }
    total fn inner2() -> Int { v2() }
    inner1() + inner2()
  }
";
    let fn_d = "\
  let d = fn() { v1 }
";
    let post = "\
  v2 = d()
  let _ = c(one)
  let _ = c(one)
  let _ = c(one)
  let _ = c(one)
  let _ = c(one)
  let _ = c(one)
  0
}
";
    let run = |src: &str| {
        let front = driver::load("two_sinks.ker", src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "{}", checked.render());
        let (res, run) =
            termination::check_with_units(&checked.resolved, &checked.typed, &checked.sources, true);
        assert!(res.is_accepted(), "{res:?}");
        run.used
    };
    let u_cd = run(&format!("{pre}{fn_c}{fn_d}{post}"));
    let u_dc = run(&format!("{pre}{fn_d}{fn_c}{post}"));
    assert_eq!(u_cd, u_dc, "expected equal units across callable orders: cd={u_cd}, dc={u_dc}");
}

#[test]
fn allocation_budget_stops_early_in_scheme_goals_supertrait_loop() {
    use ker::termination::graph::Budget;
    use ker::termination::Unsupported;

    // A deep supertrait chain whose expansion in `scheme_goals` allocates
    // many `Goal`s; the `over_limit()` check inside the supertrait loop stops
    // expansion well before the full chain is allocated.
    let mut traits = String::from("trait T0[a] { total fn m0(x: a) -> Int }\n");
    for i in 1..220 {
        traits.push_str(&format!(
            "trait T{i}[a] : T{}[a] {{ total fn m{i}(x: a) -> Int }}\n",
            i - 1
        ));
    }
    let baseline_src = format!("{traits}fn main() -> Int {{ 0 }}\n");
    let written_src = format!(
        "{traits}fn use_w(x: a) -> Int where T219[a] {{ 0 }}\nfn main() -> Int {{ 0 }}\n"
    );
    let inferred_src = format!(
        "{traits}fn use_i(x1, x2, x3) -> Int {{ m219(x1) + m219(x2) + m219(x3) }}\nfn main() -> Int {{ 0 }}\n"
    );

    let measure = |src: &str, lim_req: u64| {
        let front = driver::load("supers.ker", src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "{}", checked.render());
        let b = Budget::with_byte_limits(u64::MAX, lim_req, u64::MAX);
        let res = termination::check_with_budget(
            &checked.resolved,
            &checked.typed,
            &checked.sources,
            true,
            b.clone(),
        );
        (res, b.requested())
    };

    let (base_res, base_req) = measure(&baseline_src, u64::MAX);
    assert!(base_res.is_accepted());

    for (label, src) in [("written", &written_src), ("inferred", &inferred_src)] {
        let (full_res, full_req) = measure(src, u64::MAX);
        assert!(full_res.is_accepted(), "{label}: {full_res:?}");
        let delta = full_req.saturating_sub(base_req);
        assert!(delta > 20_000, "{label}: expected supertrait expansion >20KB, delta={delta}");
        let tight = base_req + delta / 4;
        let (cut_res, cut_req) = measure(src, tight);
        assert_eq!(
            cut_res.unsupported,
            vec![Unsupported::new("too_large", 1)],
            "{label}: expected too_large"
        );
        assert!(
            cut_req < base_req + delta * 3 / 4,
            "{label}: expected early stop in supertrait loop (base={base_req}, full={full_req}, tight={tight}, cut={cut_req})"
        );
    }
}

#[test]
fn allocation_budget_final_read_catches_late_allocations() {
    use ker::termination::graph::Budget;
    use ker::termination::Unsupported;

    // Many objections ensure `out.objections.sort_by` allocates after the
    // interior `pass.budget.over_limit()` check, so setting `limit_requested`
    // to `full - 1` relies on the final read in `check_with_budget`.
    let mut src = String::new();
    for i in 0..48 {
        src.push_str(&format!("total fn f{i:02}() -> Int {{ while false {{}}; {i} }}\n"));
    }
    let front = driver::load("late_alloc.ker", &src, &driver::no_loader);
    let checked = driver::check_labels_off(front);
    assert!(checked.ok(), "{}", checked.render());

    let full_b = Budget::unbounded();
    let full = termination::check_with_budget(
        &checked.resolved,
        &checked.typed,
        &checked.sources,
        true,
        full_b.clone(),
    );
    assert_eq!(full.objections.len(), 48);
    let full_req = full_b.requested();

    let cut = termination::check_with_budget(
        &checked.resolved,
        &checked.typed,
        &checked.sources,
        true,
        Budget::with_byte_limits(u64::MAX, full_req - 1, u64::MAX),
    );
    assert!(cut.objections.is_empty(), "{cut:?}");
    assert_eq!(cut.unsupported, vec![Unsupported::new("too_large", 1)]);
}

#[test]
fn supertraits_scope_bounds_handler_depth_and_nested_sinks_are_bounded() {
    use ker::ids::TraitId;
    use ker::termination::goals::ScopeBounds;
    use ker::termination::solve::NestedSinks;
    use ker::termination::walk::CallableId;
    use ker::types::Ty;

    // 1. `ScopeBounds` push, lookup, and truncate keep counts accurate.
    let mut sb = ScopeBounds::default();
    let k1 = (TraitId(1), Ty::int());
    let k2 = (TraitId(2), Ty::bool());
    sb.extend_slice(&[k1.clone(), k2.clone()]);
    assert!(sb.contains(&k1) && sb.contains(&k2));
    let mark = sb.len();
    sb.extend_slice(std::slice::from_ref(&k1));
    assert!(sb.contains(&k1));
    sb.truncate(mark);
    assert!(sb.contains(&k1) && sb.contains(&k2));
    sb.truncate(0);
    assert!(!sb.contains(&k1) && !sb.contains(&k2));

    // 2. `NestedSinks::is_nested` binary search over many callables sharing one sink.
    let mut g = Graph::new();
    let shared_sink = g.fresh();
    let other_sink = g.fresh();
    let mut callables = vec![(None, shared_sink)];
    for i in 1..=20 {
        callables.push((Some(CallableId(i - 1)), shared_sink));
    }
    callables.push((Some(CallableId(10)), other_sink));
    let sinks = NestedSinks::new(&callables, g.len() as usize);
    assert!(sinks.is_nested(CallableId(0), shared_sink));
    assert!(sinks.is_nested(CallableId(0), other_sink));
    assert!(sinks.is_nested(CallableId(10), other_sink));
    assert!(!sinks.is_nested(CallableId(11), other_sink));
    assert!(sinks.is_nested(CallableId(20), shared_sink));

    // 3. Supertrait expansion charges units proportionally to chain length.
    let super_units = |depth: usize| {
        let mut src = String::from("trait S0[a] { total fn f0(x: a) -> Int }\n");
        for i in 1..depth {
            src.push_str(&format!(
                "trait S{i}[a] : S{}[a] {{ total fn f{i}(x: a) -> Int }}\n",
                i - 1
            ));
        }
        src.push_str(&format!(
            "fn go(x: a) -> Int where S{}[a] {{ 0 }}\nfn main() -> Int {{ 0 }}\n",
            depth - 1
        ));
        let front = driver::load("sup.ker", &src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "{}", checked.render());
        let (res, run) =
            termination::check_with_units(&checked.resolved, &checked.typed, &checked.sources, true);
        assert!(res.is_accepted(), "{res:?}");
        run.used
    };
    let u_small = super_units(10);
    let u_large = super_units(60);
    assert!(
        u_large >= u_small + 100,
        "expected supertrait expansion to charge units: small={u_small}, large={u_large}"
    );

    // 4. Loop-site enclosing handler indexing charges per enclosing handler.
    let handle_units = |depth: usize| {
        let mut src = String::new();
        for i in 0..depth {
            src.push_str(&format!("effect E{i} {{ op{i}() -> Int }}\n"));
        }
        src.push_str("fn go() -> Int {\n");
        for _ in 0..depth {
            src.push_str("  handle {\n");
        }
        src.push_str("    while false {}; while false {}; while false {}; 0\n");
        for i in (0..depth).rev() {
            src.push_str(&format!("  }} {{ op{i}() => resume(0) }}\n"));
        }
        src.push_str("}\nfn main() -> Int { go() }\n");
        let front = driver::load("hdl.ker", &src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "{}", checked.render());
        let (res, run) =
            termination::check_with_units(&checked.resolved, &checked.typed, &checked.sources, true);
        assert!(res.is_accepted(), "{res:?}");
        run.used
    };
    let h_small = handle_units(2);
    let h_large = handle_units(12);
    assert!(
        h_large > h_small + 30,
        "expected enclosing handler walk per loop site to charge units: small={h_small}, large={h_large}"
    );
}

#[test]
fn instantiation_past_the_byte_limits_stops_before_allocating() {
    use ker::alloc_meter::Count;
    use ker::termination::goals::instantiate_ty_checked;
    use ker::termination::graph::Budget;
    use ker::termination::qty::zonk_ty;
    use ker::types::Ty;

    // `instantiate_ty_checked` estimates the instantiated type's node count
    // through `Typed.subst` before calling `Ty::instantiate`, stopping without
    // allocating when the result would pass the pass's byte limits, and
    // returning the unchecked zonked result with no unit charged when it fits.
    let front = driver::load("tiny.ker", "fn main() -> Int { 0 }\n", &driver::no_loader);
    let mut checked = driver::check_labels_off(front);
    assert!(checked.ok(), "{}", checked.render());

    let nodes = termination::typed_type_nodes(&checked.typed);
    let make_budget = || {
        Budget::with_byte_limits(
            termination::unit_limit(nodes),
            termination::bytes_requested_limit(nodes),
            termination::bytes_live_limit(nodes),
        )
    };
    const ONE_MB: u64 = 1024 * 1024;

    // Oversized instantiation stops before allocating, leaving live and peak
    // bytes below 1 MB above where they stood before the call.
    let big_ty = Ty::Tuple(vec![Ty::Gen(0); 1_000]);
    let big_arg = Ty::Tuple(vec![Ty::int(); 1_000]);
    let big_args = vec![big_arg.clone()];
    {
        let budget = make_budget();
        let meter = Count::begin();
        let out = instantiate_ty_checked(&checked.typed, &big_ty, &big_args, &budget);
        let live_after = meter.live();
        let peak_during = meter.peak();
        assert!(out.is_none());
        assert!(budget.over_limit());
        assert!(
            live_after < ONE_MB && peak_during < ONE_MB,
            "expected live ({live_after}) and peak ({peak_during}) below 1 MB"
        );
        drop(meter);
    }

    // Small instantiation returns the unchecked zonked result, stays within
    // the budget, and charges no units.
    let small_ty = Ty::Tuple(vec![Ty::Gen(0); 10]);
    let small_arg = Ty::Tuple(vec![Ty::int(); 10]);
    let small_args = vec![small_arg.clone()];
    let expected_small = zonk_ty(&checked.typed, &small_ty.instantiate(&small_args));
    {
        let budget = make_budget();
        let out = instantiate_ty_checked(&checked.typed, &small_ty, &small_args, &budget);
        assert_eq!(out, Some(expected_small.clone()));
        assert!(!budget.over_limit());
        assert_eq!(budget.used(), 0);
    }

    // Bound variables in `Subst` are followed when counting nodes and zonking:
    // the oversized argument behind a variable still stops before allocating,
    // and the small argument behind a variable still matches unchecked zonking.
    let big_var = checked.typed.subst.fresh_ty();
    checked.typed.subst.unify(&big_var, &big_arg).unwrap();
    let big_var_args = vec![big_var];
    {
        let budget = make_budget();
        let meter = Count::begin();
        let out = instantiate_ty_checked(&checked.typed, &big_ty, &big_var_args, &budget);
        let live_after = meter.live();
        let peak_during = meter.peak();
        assert!(out.is_none());
        assert!(budget.over_limit());
        assert!(
            live_after < ONE_MB && peak_during < ONE_MB,
            "expected bound-var live ({live_after}) and peak ({peak_during}) below 1 MB"
        );
        drop(meter);
    }

    let small_var = checked.typed.subst.fresh_ty();
    checked.typed.subst.unify(&small_var, &small_arg).unwrap();
    let small_var_args = vec![small_var];
    let expected_small_var = zonk_ty(&checked.typed, &small_ty.instantiate(&small_var_args));
    assert_eq!(expected_small_var, expected_small);
    {
        let budget = make_budget();
        let out = instantiate_ty_checked(&checked.typed, &small_ty, &small_var_args, &budget);
        assert_eq!(out, Some(expected_small_var));
        assert!(!budget.over_limit());
        assert_eq!(budget.used(), 0);
    }
}

#[test]
fn for_loop_over_direct_iterable_links_iter_one_way_into_iterator() {
    // An Iterable impl's written Iter flows one way into its Iterator impl's head.
    assert_accepted(
        "\
type Step[t] = Step(Int, t)
impl Iterator[Step[() -> Int]] {
  type Item = Int
  fn next(self) { None }
}
type Bag = Bag(Int)
impl Iterable[Bag] {
  type Item = Int
  type Iter = Step[total () -> Int]
  fn iter(self) { Step(0, fn() { 1 }) }
}
fn go() -> Int { var n = 0; for x in Bag(1) { n += x }; n }
",
    );
}

#[test]
fn for_loop_through_iterable_bound_and_subtrait_links_iter_one_way() {
    // A `for` through an Iterable bound or a subtrait of Iterable links Iter one way into Iterator.
    assert_accepted(
        "\
type Step[t] = Step(Int, t)
impl Iterator[Step[() -> Int]] {
  type Item = Int
  fn next(self) { None }
}
type Bag = Bag(Int)
impl Iterable[Bag] {
  type Item = Int
  type Iter = Step[total () -> Int]
  fn iter(self) { Step(0, fn() { 1 }) }
}
fn count(xs: c) -> Int where Iterable[c] { var n = 0; for _ in xs { n += 1 }; n }
fn go() -> Int { count(Bag(1)) }
",
    );
    assert_accepted(
        "\
type Step[t] = Step(Int, t)
impl Iterator[Step[() -> Int]] {
  type Item = Int
  fn next(self) { None }
}
type Bag = Bag(Int)
impl Iterable[Bag] {
  type Item = Int
  type Iter = Step[total () -> Int]
  fn iter(self) { Step(0, fn() { 1 }) }
}
trait Sequence[c] : Iterable[c] {}
impl Sequence[Bag] {}
fn count(xs: c) -> Int where Sequence[c] { var n = 0; for _ in xs { n += 1 }; n }
fn go() -> Int { count(Bag(1)) }
",
    );
}

#[test]
fn for_loop_iter_with_contravariant_callback_flips_one_way_tie() {
    // Contravariant callback inside Iter flips the one-way tie: plain into total callback objects, total into plain callback accepts.
    assert_accepted(
        "\
total fn ok() -> Int { 1 }
fn ignore_fn(k: () -> Int) -> Int { 1 }
type Step[t] = Step(Int, (t) -> Int)
impl Iterator[Step[total () -> Int]] {
  type Item = Int
  fn next(self) { let Step(n, cb) = self; if n == 0 { None } else { Some((cb(ok), Step(0, cb))) } }
}
type Bag = Bag(Int)
impl Iterable[Bag] {
  type Item = Int
  type Iter = Step[() -> Int]
  fn iter(self) { Step(1, ignore_fn) }
}
fn walk_all(xs: c) -> Int where Iterable[c, Item = Int] { var n = 0; for x in xs { n += x }; n }
fn go() -> Int { walk_all(Bag(1)) }
",
    );
    assert_objection(
        "\
fn plain() -> Int { 1 }
total fn call_total(k: total () -> Int) -> Int { k() }
type Step[t] = Step(Int, (t) -> Int)
impl Iterator[Step[() -> Int]] {
  type Item = Int
  fn next(self) { let Step(n, cb) = self; if n == 0 { None } else { Some((cb(plain), Step(0, cb))) } }
}
type Bag = Bag(Int)
impl Iterable[Bag] {
  type Item = Int
  type Iter = Step[total () -> Int]
  fn iter(self) { Step(1, call_total) }
}
fn walk_all(xs: c) -> Int where Iterable[c, Item = Int] { var n = 0; for x in xs { n += x }; n }
fn go() -> Int { walk_all(Bag(1)) }
",
        &["go"],
        Some(SeedKind::WrittenFn),
    );
}

#[test]
fn direct_next_on_iter_keeps_both_way_tie_on_rest() {
    // Calling `next` directly links the iterator state both ways, so reading `rest` into a total consumer objects.
    assert_objection(
        "\
fn plain() -> Int { 1 }
total fn call_total(k: total () -> Int) -> Int { k() }
type Step[t] = Step(Int, t)
impl Iterator[Step[() -> Int]] {
  type Item = Int
  fn next(self) { let Step(n, _) = self; if n == 0 { None } else { Some((1, Step(0, plain))) } }
}
type Bag = Bag(Int)
impl Iterable[Bag] {
  type Item = Int
  type Iter = Step[total () -> Int]
  fn iter(self) { Step(1, fn() { 1 }) }
}
fn go() -> Int {
  match next(iter(Bag(1))) {
    None => 0,
    Some((_, r)) => { let Step(_, f) = r; call_total(f) }
  }
}
",
        &["go"],
        Some(SeedKind::WrittenFn),
    );
}

#[test]
fn enclosing_iterator_frame_obeys_one_way_iter_tie() {
    // An enclosing Iterator bound met by a concrete Iterable's given goal links Iter one way into the bound.
    assert_accepted(
        "\
type It[t] = It(Int, t)
type C = C(Int)
impl Iterable[C] {
  type Item = Int
  type Iter = It[total () -> Int]
  fn iter(self) { It(1, fn() { 1 }) }
}
fn run_for(xs: C) -> Int where Iterator[It[() -> Int], Item = Int] {
  var n = 0
  for x in xs { n += x }
  n
}
",
    );
    assert_objection(
        "\
type It[t] = It(Int, t)
type C = C(Int)
impl Iterable[C] {
  type Item = Int
  type Iter = It[() -> Int]
  fn iter(self) { It(1, fn() { 1 }) }
}
fn run_for(xs: C) -> Int where Iterator[It[total () -> Int], Item = Int] {
  var n = 0
  for x in xs { n += x }
  n
}
",
        &["run_for"],
        Some(SeedKind::WrittenFn),
    );
}

#[test]
fn builtin_instance_needs_link_both_ways() {
    // A built-in instance queues its needed trait goals with a both-way tie, so marks from the selected element impl flow back to the caller.
    assert_objection(
        "\
fn spin() -> Int { while false {}; 1 }
total fn run_tot(k: total () -> Int) -> Int { k() }
type Elem[t] = Elem(Int, t)
impl Add[Elem[() -> Int]] { fn add(a, b) { Elem(0, spin) } }
fn add_gen(x: t, y: t) -> t where Add[t] { x + y }
fn call_add(a: Tensor[Elem[total () -> Int], Fin[1]], b: Tensor[Elem[total () -> Int], Fin[1]]) -> Int {
  let c: Tensor[Elem[total () -> Int], Fin[1]] = add_gen(a, b)
  let Elem(_, f) = c[0]
  run_tot(f)
}
",
        &["call_add"],
        Some(SeedKind::WrittenFn),
    );
}

#[test]
fn checked_specialized_show_standin_accepts_safe_call() {
    // A specialized Show impl whose bounds match the derived instance is accepted at a safe call.
    let src = "\
type F[t] = F(t)
impl Show[F[total () -> Int]] { fn show(x) { let F(k) = x; \"{k()}\" } }
type W[t] = W(t)
impl Show[W[Option[t]]] where Show[t] {
  fn show(x) { let W(o) = x; match o { Some(v) => show(v), None => \"-\" } }
}
total fn f(w: W[a]) -> String where Show[a] { show(w) }
total fn u() -> String { f(W(Some(3))) }
";
    assert_accepted(src);
    let (_, j) = check_with_labels(src);
    assert!(j.is_accepted(), "expected pass with labels accepted, got {:?}", j);
}

#[test]
fn checked_specialized_show_standin_objects_at_caller_with_plain_fn() {
    // When a specialized Show impl's bound is proved by the caller's Show bound, a plain function at the call objects at the caller.
    let src = "\
trait Run[a] { total fn run(x: a) -> Int }
impl Run[total () -> Int] { fn run(f) { f() } }
type V[t] = V(t)
type W[t] = W(t)
impl Show[V[t]] where Run[t] { fn show(x) { let V(k) = x; \"{run(k)}\" } }
impl Show[W[V[t]]] where Run[t] { fn show(x) { let W(V(k)) = x; \"{run(k)}\" } }
total fn f(w: W[a]) -> String where Show[a] { show(w) }
total fn u(k: () -> Int) -> String { f(W(V(k))) }
";
    let (_, s) = check_labels_off(src);
    assert!(s.unsupported.is_empty(), "unexpected unsupported: {:?}", s.unsupported);
    assert_eq!(s.objections.len(), 1, "expected 1 objection: {:?}", s.objections);
    let o = &s.objections[0];
    assert_eq!(o.owner_name(), "u");
    assert_eq!(o.owner_line, 8);
    assert_eq!(o.seed.kind, SeedKind::WrittenFn);
    assert_eq!(o.seed_line, 8);
}

#[test]
fn checked_specialized_ord_standin_accepts_safe_call() {
    // A specialized Ord impl whose bounds match the derived instance is accepted at a safe call.
    let src = "\
trait Run[a] { total fn run(x: a) -> Int }
impl Run[total () -> Int] { fn run(f) { f() } }
impl Run[Int] { fn run(n) { n } }
type V[t] = V(t)
type W[t] = W(t)
impl Ord[V[t]] where Run[t] { fn cmp(x, y) { let V(k) = x; let V(j) = y; cmp(run(k), run(j)) } }
impl Ord[W[V[t]]] where Run[t] { fn cmp(x, y) { let W(V(k)) = x; let W(V(j)) = y; cmp(run(j), run(k)) } }
total fn f(w: W[a]) -> Bool where Ord[a] { w < w }
total fn u() -> Bool { f(W(V(3))) }
";
    assert_accepted(src);
    let (_, j) = check_with_labels(src);
    assert!(j.is_accepted(), "expected pass with labels accepted, got {:?}", j);
}

#[test]
fn marked_impl_from_assoc_type_fn_reports() {
    use ker::termination::Unsupported;

    // An impl whose associated type carries a function type is marked and reported through an unproved goal.
    let src = "\
trait Sink[a] { type In; total fn send(x: a, v: In) -> Int }
type Pair[t, s] = Pair(t, s)
impl Sink[Int] { type In = total () -> Int; fn send(x, v) { 1 } }
impl Eq[Pair[t, s]] { fn eq(x, y) { true } }
impl Ord[Pair[t, s]] where Sink[t, In = s] { fn cmp(x, y) { Equal } }
fn same(a, b) { assert a == b; 1 }
";
    let (_, res) = check_labels_off(src);
    assert!(res.objections.is_empty(), "{res:?}");
    assert_eq!(res.unsupported, vec![Unsupported::new("derived_fn_instance", 6)]);
}

#[test]
fn marked_impl_from_assoc_type_wrapped_fn_reports() {
    use ker::termination::Unsupported;

    // An impl whose associated type wraps a function type in a data type is marked.
    let src = "\
trait Sink[a] { type In; total fn send(x: a, v: In) -> Int }
type Cell[t] = Cell(t)
type Pair[t, s] = Pair(t, s)
impl Sink[Int] { type In = Cell[total () -> Int]; fn send(x, v) { 1 } }
impl Eq[Pair[t, s]] { fn eq(x, y) { true } }
impl Ord[Pair[t, s]] where Sink[t, In = s] { fn cmp(x, y) { Equal } }
fn same(a, b) { assert a == b; 1 }
";
    let (_, res) = check_labels_off(src);
    assert!(res.objections.is_empty(), "{res:?}");
    assert_eq!(res.unsupported, vec![Unsupported::new("derived_fn_instance", 7)]);
}

#[test]
fn marked_impl_from_supertrait_assoc_type_fn_reports() {
    use ker::termination::Unsupported;

    // An unproved goal on a subtrait reaches a supertrait impl marked by its associated type.
    let src = "\
trait BaseSink[a] { type In; total fn send(x: a, v: In) -> Int }
trait SubSink[a] : BaseSink[a] { total fn tag(x: a) -> Int }
type Pair[t, s] = Pair(t, s)
impl BaseSink[Int] { type In = total () -> Int; fn send(x, v) { 1 } }
impl SubSink[Int] { fn tag(x) { 1 } }
impl Eq[Pair[t, s]] { fn eq(x, y) { true } }
impl Ord[Pair[t, s]] where SubSink[t, In = s] { fn cmp(x, y) { Equal } }
fn same(a, b) { assert a == b; 1 }
";
    let (_, res) = check_labels_off(src);
    assert!(res.objections.is_empty(), "{res:?}");
    assert_eq!(res.unsupported, vec![Unsupported::new("derived_fn_instance", 8)]);
}

#[test]
fn unmarked_impl_from_plain_assoc_type_accepts() {
    // An impl whose associated type carries no function type stays unmarked.
    let src = "\
trait Sink[a] { type In; total fn send(x: a, v: In) -> Int }
type Pair[t, s] = Pair(t, s)
impl Sink[Int] { type In = Int; fn send(x, v) { 1 } }
impl Eq[Pair[t, s]] { fn eq(x, y) { true } }
impl Ord[Pair[t, s]] where Sink[t, In = s] { fn cmp(x, y) { Equal } }
fn same(a, b) { assert a == b; 1 }
";
    let (_, res) = check_labels_off(src);
    assert!(res.is_accepted(), "expected accepted, got {res:?}");
}

#[test]
fn unproved_user_trait_with_unmarked_impl_only_accepts() {
    // An unproved user-trait goal whose impls reach no marked impl is accepted.
    let src = "\
trait KeyInfo[a] { total fn score(x: a) -> Int }
impl KeyInfo[Int] { fn score(x) { x } }
trait Eval[a] { total fn eval(x: a) -> Int }
type Wrap[t] = Wrap(t)
type Boxed[t] = Boxed(t)
impl Eval[Boxed[total () -> Int]] { fn eval(x) { let Boxed(f) = x; f() } }
impl Eq[Wrap[t]] { fn eq(x, y) { true } }
impl Ord[Wrap[t]] where KeyInfo[t] { fn cmp(x, y) { let Wrap(p) = x; let _ = score(p); Equal } }
fn same(a, b) { assert a == b; 1 }
";
    let (_, res) = check_labels_off(src);
    assert!(res.is_accepted(), "expected accepted, got {res:?}");
}

#[test]
fn unproved_user_trait_with_no_impls_accepts() {
    // An unproved user-trait goal with no impls cannot reach a marked impl.
    let src = "\
trait Tag[a] { total fn tag(x: a) -> Int }
trait Eval[a] { total fn eval(x: a) -> Int }
type Wrap[t] = Wrap(t)
type Boxed[t] = Boxed(t)
impl Eval[Boxed[total () -> Int]] { fn eval(x) { let Boxed(f) = x; f() } }
impl Eq[Wrap[t]] { fn eq(x, y) { true } }
impl Ord[Wrap[t]] where Tag[t] { fn cmp(x, y) { Equal } }
fn same(a, b) { assert a == b; 1 }
";
    let (_, res) = check_labels_off(src);
    assert!(res.is_accepted(), "expected accepted, got {res:?}");
}

#[test]
fn unproved_user_trait_chain_without_marked_impl_accepts() {
    // Following unmarked user-trait impl bounds stops when none reaches a marked impl.
    let src = "\
trait StepA[a] { total fn step_a(x: a) -> Int }
trait StepB[a] { total fn step_b(x: a) -> Int }
trait Eval[a] { total fn eval(x: a) -> Int }
type Wrap[t] = Wrap(t)
type Cell[t] = Cell(t)
type Boxed[t] = Boxed(t)
impl Eval[Boxed[total () -> Int]] { fn eval(x) { let Boxed(f) = x; f() } }
impl StepB[Int] { fn step_b(x) { x } }
impl StepA[Cell[t]] where StepB[t] { fn step_a(x) { let Cell(v) = x; step_b(v) } }
impl Eq[Wrap[t]] { fn eq(x, y) { true } }
impl Ord[Wrap[t]] where StepA[t] { fn cmp(x, y) { let Wrap(p) = x; let _ = step_a(p); Equal } }
fn same(a, b) { assert a == b; 1 }
";
    let (_, res) = check_labels_off(src);
    assert!(res.is_accepted(), "expected accepted, got {res:?}");
}

#[test]
fn unproved_user_trait_with_marked_impl_reports() {
    use ker::termination::Unsupported;

    // An unproved user-trait goal whose own trait has a marked impl reports.
    let src = "\
trait Eval[a] { total fn eval(x: a) -> Int }
type Wrap[t] = Wrap(t)
type Boxed[t] = Boxed(t)
impl Eval[Boxed[total () -> Int]] { fn eval(x) { let Boxed(f) = x; f() } }
impl Eq[Wrap[t]] { fn eq(x, y) { true } }
impl Ord[Wrap[t]] where Eval[t] { fn cmp(x, y) { let Wrap(p) = x; let _ = eval(p); Equal } }
fn same(a, b) { assert a == b; 1 }
";
    let (_, res) = check_labels_off(src);
    assert!(res.objections.is_empty(), "{res:?}");
    assert_eq!(res.unsupported, vec![Unsupported::new("derived_fn_instance", 7)]);
}

#[test]
fn unproved_user_trait_reaching_marked_impl_through_bound_reports() {
    use ker::termination::Unsupported;

    // An unproved user-trait goal whose impl's bound reaches a marked impl reports.
    let src = "\
trait StepA[a] { total fn step_a(x: a) -> Int }
trait Eval[a] { total fn eval(x: a) -> Int }
type Wrap[t] = Wrap(t)
type Cell[t] = Cell(t)
type Boxed[t] = Boxed(t)
impl Eval[Boxed[total () -> Int]] { fn eval(x) { let Boxed(f) = x; f() } }
impl StepA[Cell[t]] where Eval[t] { fn step_a(x) { let Cell(v) = x; eval(v) } }
impl Eq[Wrap[t]] { fn eq(x, y) { true } }
impl Ord[Wrap[t]] where StepA[t] { fn cmp(x, y) { let Wrap(p) = x; let _ = step_a(p); Equal } }
fn same(a, b) { assert a == b; 1 }
";
    let (_, res) = check_labels_off(src);
    assert!(res.objections.is_empty(), "{res:?}");
    assert_eq!(res.unsupported, vec![Unsupported::new("derived_fn_instance", 10)]);
}

#[test]
fn unproved_user_trait_with_marked_supertrait_reports() {
    use ker::termination::Unsupported;

    // An unproved user-trait goal follows supertraits before checking own impls.
    let src = "\
trait Eval[a] { total fn eval(x: a) -> Int }
trait SubEval[a] : Eval[a] { total fn sub_eval(x: a) -> Int }
type Wrap[t] = Wrap(t)
type Boxed[t] = Boxed(t)
impl Eval[Boxed[total () -> Int]] { fn eval(x) { let Boxed(f) = x; f() } }
impl Eq[Wrap[t]] { fn eq(x, y) { true } }
impl Ord[Wrap[t]] where SubEval[t] { fn cmp(x, y) { let Wrap(p) = x; let _ = eval(p); Equal } }
fn same(a, b) { assert a == b; 1 }
";
    let (_, res) = check_labels_off(src);
    assert!(res.objections.is_empty(), "{res:?}");
    assert_eq!(res.unsupported, vec![Unsupported::new("derived_fn_instance", 8)]);
}

#[test]
fn unproved_std_index_bound_with_marked_ord_reports() {
    use ker::termination::Unsupported;

    // A non-structural library trait bound whose built-in instance can reach a marked Ord impl reports.
    let src = "\
type Wrap[t] = Wrap(t)
type Boxed[t] = Boxed(t)
impl Eq[Boxed[t]] { fn eq(x, y) { true } }
impl Ord[Boxed[total () -> Int]] { fn cmp(x, y) { let Boxed(f) = x; let _ = f(); Equal } }
impl Eq[Wrap[t]] { fn eq(x, y) { true } }
impl Ord[Wrap[t]] where Index[t] { fn cmp(x, y) { Equal } }
fn same(a, b) { assert a == b; 1 }
";
    let (_, res) = check_labels_off(src);
    assert!(res.objections.is_empty(), "{res:?}");
    assert_eq!(res.unsupported, vec![Unsupported::new("derived_fn_instance", 7)]);
}

#[test]
fn unproved_std_iterable_bound_with_marked_iterator_reports() {
    use ker::termination::Unsupported;

    // A non-structural library trait bound that hands over an iterator with a marked impl reports.
    let src = "\
type Wrap[t] = Wrap(t)
type Boxed[t] = Boxed(t)
impl Iterator[Boxed[total () -> Int]] { type Item = Int; fn next(it) { None } }
impl Eq[Wrap[t]] { fn eq(x, y) { true } }
impl Ord[Wrap[t]] where Iterable[t] { fn cmp(x, y) { Equal } }
fn same(a, b) { assert a == b; 1 }
";
    let (_, res) = check_labels_off(src);
    assert!(res.objections.is_empty(), "{res:?}");
    assert_eq!(res.unsupported, vec![Unsupported::new("derived_fn_instance", 6)]);
}

#[test]
fn derived_var_adt_sort_allocates_no_scratch_buffer() {
    use ker::alloc_meter::Count;
    use ker::termination::goals::GoalState;
    use ker::types::{Ty, TyCon};

    // Covers 1,024, 1,025, and 1,026 distinct generic data types reached
    // behind a derived `Show` goal (crossing the 4 KiB stack threshold for
    // `Vec<TypeId>`). One hundred plain types keep payload tables past 1,024
    // so only `reached_var_adts` crosses 1,024 -> 1,025 -> 1,026; sorting in
    // place keeps the requested-byte delta smooth with no 4 KiB jump.
    let mut src = String::from(
        "trait Mark[a] { total fn mark(x: a) -> Int }\n\
         impl Mark[() -> Int] { fn mark(f) { 1 } }\n",
    );
    for i in 0..1026 {
        src.push_str(&format!("type A{i:04}[a] = A{i:04}(a)\n"));
    }
    for i in 0..100 {
        src.push_str(&format!("type P{i:02}[a] = P{i:02}(a)\n"));
    }
    src.push_str("fn main() -> Int { 0 }\n");

    let front = driver::load("var_adt_sort.ker", &src, &driver::no_loader);
    let checked = driver::check_labels_off(front);
    assert!(checked.ok(), "{}", checked.render());

    let show_tr = checked.resolved.trait_named("Show").unwrap();
    let mut tids = Vec::with_capacity(1026);
    for i in 0..1026 {
        let name = format!("A{i:04}");
        let tid = checked.resolved.types.iter().find(|ti| ti.name == name).unwrap().id;
        tids.push(tid);
    }
    let mut plain_tids = Vec::with_capacity(100);
    for i in 0..100 {
        let name = format!("P{i:02}");
        let tid = checked.resolved.types.iter().find(|ti| ti.name == name).unwrap().id;
        plain_tids.push(tid);
    }

    let measure = |distinct: usize| -> u64 {
        let mut elems = Vec::with_capacity(1400);
        for &tid in &tids[..distinct] {
            elems.push(Ty::Con(TyCon::Adt(tid), vec![Ty::Rigid(0)]));
        }
        for _ in 0..100 {
            elems.push(Ty::Rigid(0));
        }
        for &ptid in &plain_tids {
            elems.push(Ty::Con(TyCon::Adt(ptid), vec![Ty::int()]));
        }
        while elems.len() < 1400 {
            elems.push(Ty::Con(TyCon::Adt(tids[0]), vec![Ty::Rigid(0)]));
        }
        let ty = Ty::Tuple(elems);
        let mut state = GoalState::new(&checked.resolved, &checked.typed);
        let meter = Count::begin();
        let res = state.may_run_marked(&checked.resolved, &checked.typed, show_tr, &ty);
        let req = meter.requested();
        drop(meter);
        assert_eq!(res, Ok(false));
        req
    };

    let req_1024 = measure(1024);
    let req_1025 = measure(1025);
    let req_1026 = measure(1026);
    let delta_1025 = req_1025.saturating_sub(req_1024);
    let delta_1026 = req_1026.saturating_sub(req_1025);
    assert!(
        delta_1025.abs_diff(delta_1026) < 2048,
        "expected no heap scratch jump at 1025 types: req_1024={req_1024}, req_1025={req_1025} (+{delta_1025}), req_1026={req_1026} (+{delta_1026})"
    );
}

#[test]
fn contracts_not_walked_sorts_in_place_and_orders_equal_lines() {
    use std::collections::HashSet;
    use ker::alloc_meter::Count;
    use ker::infer::LoopOwner;
    use ker::termination::Unsupported;

    // Covers 182 unwalked reports: 180 local functions (above the 170-entry
    // 4 KiB stack threshold for `Vec<Unsupported>`) plus one contract and one
    // type invariant on line 1 across two modules.
    let lib_src = "pub struct S { n: Int } invariant n > 0\n";
    let mut main_src = String::from("fn top(x: Int) -> Int requires x > 0 { x }\nuse lib\nfn host(x: Int) -> Int {\n");
    for i in 0..180 {
        main_src.push_str(&format!("  fn l{i:03}(y: Int) -> Int requires y > 0 {{ y }}\n"));
    }
    main_src.push_str("  x\n}\n");

    let loader = driver::memory_loader(vec![("lib.ker".to_string(), lib_src.to_string())]);
    let front = driver::load("main.ker", &main_src, &loader);
    let checked = driver::check_labels_off(front);
    assert!(checked.ok(), "{}", checked.render());

    let r = &checked.resolved;
    let top_def = r.defs.iter().find(|d| d.name == "top").expect("top def").id;
    let mut visited: HashSet<LoopOwner> = HashSet::new();
    visited.insert(LoopOwner::Def(top_def));
    for &binder in r.local_fns.keys() {
        visited.insert(LoopOwner::LocalFn(binder));
    }

    for m in &r.modules {
        let _ = checked.sources.get(m.source).line(0);
    }

    let meter = Count::begin();
    let out = termination::contracts_not_walked(r, &checked.sources, &visited);
    let peak = meter.peak();
    drop(meter);

    assert_eq!(out.len(), 182);
    assert_eq!(
        &out[..2],
        &[
            Unsupported::new("contract_not_walked", 1),
            Unsupported::new("invariant_not_walked", 1),
        ]
    );
    let vec_bytes = (out.capacity() * std::mem::size_of::<Unsupported>()) as u64;
    let sort_scratch = (out.len() * std::mem::size_of::<Unsupported>()) as u64;
    assert!(
        peak < vec_bytes + sort_scratch / 2,
        "expected in-place sort without a {sort_scratch}-byte scratch buffer (vec={vec_bytes}), got peak={peak}"
    );
}

#[test]
fn contracts_not_walked_local_fn_order_keeps_peak_equal_across_runs() {
    use std::collections::{HashMap, HashSet};
    use ker::alloc_meter::Count;
    use ker::infer::LoopOwner;

    // Two local functions whose enclosing functions differ in contract count:
    // one inside a large-contract host with no unwalked contracts of its own,
    // and one inside a contract-free host with unwalked contracts. Ordering
    // `r.local_fns` entries before calling `Resolved::local_fn` keeps peak
    // live bytes equal across ten fresh map hashers.
    let mut src = String::from("fn big_host(x: Int) -> Int\n");
    for _ in 0..80 {
        src.push_str("  requires x >= 0\n");
    }
    src.push_str("{\n  fn big_local(y: Int) -> Int { y }\n  big_local(x)\n}\n");
    src.push_str("fn rep_host(x: Int) -> Int {\n  fn rep_local(y: Int) -> Int\n");
    for _ in 0..20 {
        src.push_str("    requires y >= 0\n");
    }
    src.push_str("  { y }\n  rep_local(x)\n}\n");

    let front = driver::load("local_fn_peak.ker", &src, &driver::no_loader);
    let mut checked = driver::check_labels_off(front);
    assert!(checked.ok(), "{}", checked.render());
    assert_eq!(checked.resolved.local_fns.len(), 2);

    let mut visited: HashSet<LoopOwner> = HashSet::new();
    for &binder in checked.resolved.local_fns.keys() {
        visited.insert(LoopOwner::LocalFn(binder));
    }

    let entries: Vec<_> =
        checked.resolved.local_fns.iter().map(|(&b, &d)| (b, d)).collect();
    let mut peaks = Vec::with_capacity(10);
    for _ in 0..10 {
        let rebuilt: HashMap<_, _> = entries.iter().copied().collect();
        checked.resolved.local_fns = rebuilt;
        let meter = Count::begin();
        let out = termination::contracts_not_walked(&checked.resolved, &checked.sources, &visited);
        let peak = meter.peak();
        drop(meter);
        assert_eq!(out.len(), 20);
        peaks.push(peak);
    }
    let first = peaks[0];
    assert!(
        peaks.iter().all(|&p| p == first),
        "expected equal peak bytes across ten map orders, got {peaks:?}"
    );
}

#[test]
fn any_diverge_label_in_typed_byte_counts_are_independent_of_map_order() {
    use std::collections::HashMap;
    use std::hash::Hash;
    use ker::ast::NodeId;
    use ker::ids::{DefId, ImplId, TraitId, TypeId};
    use ker::infer::{
        By, ProofStep, Reach, Role, SiteProof, Typed, WhereKey, WrittenBound, WrittenKey,
        WrittenMethod, WrittenRow, WrittenTy,
    };
    use ker::resolve::UseAt;
    use ker::span::Span;
    use ker::termination::Unsupported;
    use ker::types::{Scheme, Ty, DIVERGE};

    fn scheme(ty: Ty) -> Scheme {
        Scheme { kinds: vec![], names: vec![], ty, bounds: vec![], preds: vec![] }
    }
    fn wrow(ty: Ty) -> WrittenRow {
        WrittenRow { labels: vec![], has_diverge: false, tail: Some(ty) }
    }
    fn wbound(ty: Ty) -> WrittenBound {
        WrittenBound {
            tr: TraitId(0),
            ty,
            written: WrittenTy::Infer,
            span: Span::DUMMY,
            equations: vec![],
        }
    }
    fn wmethod(ty: Ty) -> WrittenMethod {
        WrittenMethod {
            params: vec![],
            ret: WrittenTy::Opaque(ty),
            row: None,
            is_total: false,
        }
    }
    fn proof(ty: Ty) -> SiteProof {
        SiteProof {
            def: None,
            default: None,
            steps: vec![ProofStep {
                tr: TraitId(0),
                by: By::Index(ty),
                role: Role::Dict,
                reach: Reach::Root,
            }],
        }
    }
    fn seed_and_rebuild<K: Eq + Hash + Clone, V: Clone>(
        map: &mut HashMap<K, V>,
        mut mk_key: impl FnMut(u32) -> K,
        mut mk_val: impl FnMut(Ty) -> V,
        init: bool,
    ) {
        if init {
            let div_ty = Ty::RowExt(DIVERGE.into(), vec![], Box::new(Ty::RowEmpty));
            map.insert(mk_key(0), mk_val(div_ty));
            for k in 1..=12u32 {
                let ty = Ty::Tuple(vec![Ty::int(); 16 * k as usize]);
                map.insert(mk_key(k), mk_val(ty));
            }
        }
        let entries: Vec<_> = map.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        *map = entries.into_iter().collect();
    }

    // Table covering all twenty allocating map scans in `any_diverge_label_in_typed`.
    // Each entry places one `Diverge` label and twelve unequal-size non-label entries
    // in that map alone, leaving all earlier maps free of `Diverge`.
    type MapUpdater = fn(&mut Typed, bool);
    let cases: [(&str, MapUpdater); 20] = [
        ("schemes", |t, init| seed_and_rebuild(&mut t.schemes, |k| DefId(u32::MAX - k), scheme, init)),
        ("prop_collections", |t, init| seed_and_rebuild(&mut t.prop_collections, |k| DefId(u32::MAX - k), |ty| vec![ty], init)),
        ("local_fn_schemes", |t, init| seed_and_rebuild(&mut t.local_fn_schemes, |k| NodeId(u32::MAX - k), scheme, init)),
        ("generic_vars", |t, init| seed_and_rebuild(&mut t.generic_vars, |k| DefId(u32::MAX - k), |ty| vec![ty], init)),
        ("default_generic_vars", |t, init| seed_and_rebuild(&mut t.default_generic_vars, |k| (TraitId(u32::MAX), k), |ty| vec![ty], init)),
        ("invariant_vars", |t, init| seed_and_rebuild(&mut t.invariant_vars, |k| TypeId(u32::MAX - k), |ty| vec![ty], init)),
        ("fn_rows", |t, init| seed_and_rebuild(&mut t.fn_rows, |k| DefId(u32::MAX - k), |ty| ty, init)),
        ("written_types", |t, init| seed_and_rebuild(&mut t.written_types, |k| WrittenKey::FnRet(NodeId(u32::MAX - k)), WrittenTy::Opaque, init)),
        ("written_rows", |t, init| seed_and_rebuild(&mut t.written_rows, |k| WrittenKey::FnRow(NodeId(u32::MAX - k)), wrow, init)),
        ("written_where", |t, init| seed_and_rebuild(&mut t.written_where, |k| WhereKey::Fn(NodeId(u32::MAX - k)), |ty| vec![wbound(ty)], init)),
        ("written_methods", |t, init| seed_and_rebuild(&mut t.written_methods, |k| (TraitId(u32::MAX), k), wmethod, init)),
        ("written_impl_heads", |t, init| seed_and_rebuild(&mut t.written_impl_heads, |k| ImplId(u32::MAX - k), WrittenTy::Opaque, init)),
        ("written_impl_assoc", |t, init| seed_and_rebuild(&mut t.written_impl_assoc, |k| (ImplId(u32::MAX), format!("k{k}")), WrittenTy::Opaque, init)),
        ("extra_inst_args", |t, init| seed_and_rebuild(&mut t.extra_inst_args, |k| NodeId(u32::MAX - k), |ty| vec![ty], init)),
        ("local_insts", |t, init| seed_and_rebuild(&mut t.local_insts, |k| NodeId(u32::MAX - k), |ty| vec![ty], init)),
        ("for_items", |t, init| seed_and_rebuild(&mut t.for_items, |k| NodeId(u32::MAX - k), |ty| ty, init)),
        ("method_schemes", |t, init| seed_and_rebuild(&mut t.method_schemes, |k| (TraitId(u32::MAX), k), scheme, init)),
        ("impl_heads", |t, init| seed_and_rebuild(&mut t.impl_heads, |k| ImplId(u32::MAX - k), scheme, init)),
        ("throw_conversions", |t, init| seed_and_rebuild(&mut t.throw_conversions, |k| NodeId(u32::MAX - k), |ty| vec![ty], init)),
        ("proofs", |t, init| seed_and_rebuild(&mut t.proofs, |k| (NodeId(u32::MAX - k), UseAt::Expr), proof, init)),
    ];

    let src = "fn main() -> Int { 0 }\n";
    for (name, update_map) in cases {
        let front = driver::load("div_order.ker", src, &driver::no_loader);
        let mut checked = driver::check_labels_off(front);
        assert!(checked.ok(), "{name}: {}", checked.render());

        let mut runs = Vec::with_capacity(10);
        for i in 0..10 {
            update_map(&mut checked.typed, i == 0);
            let (res, run) = termination::check_with_units(
                &checked.resolved,
                &checked.typed,
                &checked.sources,
                true,
            );
            assert_eq!(
                res.unsupported,
                vec![Unsupported::new("leftover_diverge", 0)],
                "{name}: expected leftover_diverge"
            );
            runs.push((run.used, run.requested, run.peak));
        }
        let first = runs[0];
        assert!(
            runs.iter().all(|&r| r == first),
            "{name}: expected equal counts across ten map orders, got {runs:?}"
        );
    }
}

#[test]
fn check_proof_nets_unmet_entries_order_by_owner_across_definition_orders() {
    use ker::alloc_meter::Count;
    use ker::ast::Stmt;
    use ker::infer::{By, ProofStep, Reach, Role, SiteProof};
    use ker::resolve::UseAt;
    use ker::termination::goals::{check_proof_nets, GoalState};
    use ker::types::{Ty, TyCon};

    // Placing `a_fn` before or after `z_fn` flips their parser `NodeId` order
    // while keeping `proof_owner_order_key` order (`a_fn` before `z_fn`).
    // Sorting unmet proofs by owner first runs `a_fn`'s heavy transient search
    // before `z_fn`'s large retained cache entries in both definition orders,
    // keeping peak live bytes equal.
    let mut hdr = String::from(
        "trait Mark[a] { total fn mark(x: a) -> Int }\n\
         impl Mark[() -> Int] { fn mark(f) { 1 } }\n\
         trait S0[a] { total fn s0(x: a) -> Int }\n",
    );
    for i in 1..=90 {
        hdr.push_str(&format!(
            "trait S{i}[a] : S{}[a] {{ total fn s{i}(x: a) -> Int }}\n",
            i - 1
        ));
    }
    hdr.push_str(
        "trait Hold[a] { total fn hold_v(x: a) -> Int }\n\
         type Big[a] = Big(a)\n\
         impl Hold[Big[a]] { fn hold_v(x) { 1 } }\n\
         type Seed = Seed(Int)\n\
         impl Hold[Seed] where S90[Seed] { fn hold_v(x) { 1 } }\n",
    );
    let fn_a = "fn a_fn() -> Int {\n  let a0 = 0\n  a0\n}\n";
    let mut fn_z = String::from("fn z_fn() -> Int {\n");
    for k in 0..40 {
        fn_z.push_str(&format!("  let z{k} = {k}\n"));
    }
    fn_z.push_str("  z0\n}\n");

    let run_order = |src: &str| -> (u32, u32, u64) {
        let front = driver::load("unmet_owner_order.ker", src, &driver::no_loader);
        let mut checked = driver::check_labels_off(front);
        assert!(checked.ok(), "{}", checked.render());

        let a_def = checked.resolved.defs.iter().find(|d| d.name == "a_fn").unwrap().id;
        let z_def = checked.resolved.defs.iter().find(|d| d.name == "z_fn").unwrap().id;
        let let_ids = |def_id| -> Vec<ker::ast::NodeId> {
            checked
                .resolved
                .fn_decl(def_id)
                .unwrap()
                .body
                .stmts
                .iter()
                .filter_map(|s| match s {
                    Stmt::Let { pat, .. } => Some(pat.id),
                    _ => None,
                })
                .collect()
        };
        let a_id = let_ids(a_def)[0];
        let z_ids = let_ids(z_def);
        assert_eq!(z_ids.len(), 40);

        let hold_tr = checked.resolved.traits.iter().find(|t| t.name == "Hold").unwrap().id;
        let seed_tid = checked.resolved.types.iter().find(|ti| ti.name == "Seed").unwrap().id;
        let big_tid = checked.resolved.types.iter().find(|ti| ti.name == "Big").unwrap().id;
        let find_imp = |tid| {
            checked
                .resolved
                .impls
                .iter()
                .find(|imp| {
                    imp.trait_id == Some(hold_tr)
                        && matches!(
                            checked.typed.impl_heads.get(&imp.id).map(|sc| &sc.ty),
                            Some(Ty::Con(TyCon::Adt(t), _)) if *t == tid
                        )
                })
                .unwrap()
                .id
        };
        let seed_imp = find_imp(seed_tid);
        let big_imp = find_imp(big_tid);

        checked.typed.proofs.clear();
        checked.typed.proofs.insert(
            (a_id, UseAt::Expr),
            SiteProof {
                def: Some(a_def),
                default: None,
                steps: vec![ProofStep {
                    tr: hold_tr,
                    by: By::Impl(seed_imp, Ty::Con(TyCon::Adt(seed_tid), vec![])),
                    role: Role::Dict,
                    reach: Reach::Root,
                }],
            },
        );
        for (k, &zid) in z_ids.iter().enumerate() {
            let mut inner = Ty::Tuple(vec![Ty::int(); 12]);
            for _ in 0..3 {
                inner = Ty::Tuple(vec![inner.clone(), inner]);
            }
            let big_ty = Ty::Con(
                TyCon::Adt(big_tid),
                vec![Ty::Tuple(vec![inner, Ty::Tuple(vec![Ty::int(); k + 1])])],
            );
            checked.typed.proofs.insert(
                (zid, UseAt::Expr),
                SiteProof {
                    def: Some(z_def),
                    default: None,
                    steps: vec![ProofStep {
                        tr: hold_tr,
                        by: By::Impl(big_imp, big_ty),
                        role: Role::Dict,
                        reach: Reach::Root,
                    }],
                },
            );
        }

        let mut state = GoalState::new(&checked.resolved, &checked.typed);
        let meter = Count::begin();
        let res = check_proof_nets(&checked.resolved, &checked.typed, &checked.sources, &mut state);
        let peak = meter.peak();
        drop(meter);
        assert_eq!(res, Ok(Vec::new()));
        (a_id.0, z_ids[0].0, peak)
    };

    let (a_first_a, a_first_z, peak_az) = run_order(&format!("{hdr}{fn_a}{fn_z}"));
    let (z_first_a, z_first_z, peak_za) = run_order(&format!("{hdr}{fn_z}{fn_a}"));
    assert!(a_first_a < a_first_z && z_first_z < z_first_a);
    assert_eq!(
        peak_az, peak_za,
        "expected equal peak bytes across definition orders: az={peak_az}, za={peak_za}"
    );
}

#[test]
fn check_proof_nets_met_entry_stops_after_first_report() {
    use std::collections::HashSet;
    use ker::ast::NodeId;
    use ker::infer::{By, ProofStep, Reach, Role, SiteProof};
    use ker::resolve::UseAt;
    use ker::termination::goals::{check_proof_nets, GoalState, MetProof};
    use ker::termination::graph::Budget;
    use ker::termination::Unsupported;
    use ker::types::{Ty, TyCon};

    // Once one recorded impl proof for a met entry produces a report,
    // `check_proof_nets` stops checking later proofs on that entry and spends
    // zero budget units on a trailing non-root reachability query.
    let mut src = String::from(
        "trait Mark[a] { total fn mark(x: a) -> Int }\n\
         impl Mark[() -> Int] { fn mark(f) { 1 } }\n\
         trait C0[a] { total fn c0(x: a) -> Int }\n",
    );
    for i in 1..=12 {
        src.push_str(&format!(
            "trait C{i}[a] : C{}[a] {{ total fn c{i}(x: a) -> Int }}\n",
            i - 1
        ));
    }
    src.push_str(
        "trait Pass[a] { total fn pass(x: a) -> a }\n\
         type D[a] = D(a)\n\
         impl Pass[D[a]] where C12[D[a]] { fn pass(x) { x } }\n\
         fn go() -> Int { 0 }\n",
    );

    let front = driver::load("met_entry_break.ker", &src, &driver::no_loader);
    let mut checked = driver::check_labels_off(front);
    assert!(checked.ok(), "{}", checked.render());

    let go_def_info = checked.resolved.defs.iter().find(|d| d.name == "go").unwrap();
    let go_def = go_def_info.id;
    let go_source = go_def_info.source;
    let go_span = go_def_info.span;
    let go_line = checked.sources.get(go_source).line(go_span.start);

    let pass_tr = checked.resolved.traits.iter().find(|t| t.name == "Pass").unwrap().id;
    let d_tid = checked.resolved.types.iter().find(|ti| ti.name == "D").unwrap().id;
    let d_imp = checked
        .resolved
        .impls
        .iter()
        .find(|imp| {
            imp.trait_id == Some(pass_tr)
                && matches!(
                    checked.typed.impl_heads.get(&imp.id).map(|sc| &sc.ty),
                    Some(Ty::Con(TyCon::Adt(t), _)) if *t == d_tid
                )
        })
        .unwrap()
        .id;
    let fn_ty = Ty::Fn(vec![], Box::new(Ty::int()), Box::new(Ty::RowEmpty));
    let carrying_d = Ty::Con(TyCon::Adt(d_tid), vec![fn_ty]);
    let site_key = (NodeId(900_000), UseAt::Expr);

    checked.typed.proofs.clear();
    checked.typed.proofs.insert(
        site_key,
        SiteProof {
            def: Some(go_def),
            default: None,
            steps: vec![
                ProofStep {
                    tr: pass_tr,
                    by: By::Impl(d_imp, carrying_d.clone()),
                    role: Role::Dict,
                    reach: Reach::Root,
                },
                ProofStep {
                    tr: pass_tr,
                    by: By::Impl(d_imp, carrying_d),
                    role: Role::Dict,
                    reach: Reach::Bound,
                },
            ],
        },
    );

    let budget = Budget::new(1000);
    let mut state = GoalState::with_budget(&checked.resolved, &checked.typed, budget.clone());
    state.met_proofs.insert(
        site_key,
        MetProof { linked: HashSet::new(), source: go_source, span: go_span },
    );

    let res = check_proof_nets(&checked.resolved, &checked.typed, &checked.sources, &mut state);
    assert_eq!(res, Ok(vec![Unsupported::new("derived_fn_instance", go_line)]));
    assert_eq!(
        budget.used(),
        0,
        "expected no reachability units spent after the first report, got {}",
        budget.used()
    );
}

#[test]
fn place_assign_borrows_tuple_and_record_root_types_linearly() {
    fn gen(n: usize) -> String {
        let mut src = String::new();
        src.push_str("alias Tup = (");
        for i in 0..n {
            if i > 0 {
                src.push_str(", ");
            }
            src.push_str("Int");
        }
        src.push_str(")\nalias Rec = { ");
        for i in 0..n {
            if i > 0 {
                src.push_str(", ");
            }
            src.push_str(&format!("f{i}: Int"));
        }
        src.push_str(" }\nstruct Holder { r: Rec, t: Tup }\n");
        src.push_str("total fn f(r0: Rec, t0: Tup) -> Int {\n");
        src.push_str("  var r: Rec = r0\n");
        src.push_str("  var t: Tup = t0\n");
        src.push_str("  var h: Holder = Holder { r: r0, t: t0 }\n");
        src.push_str("  h.r.f0 = 1\n");
        src.push_str("  h.t.0 = 1\n");
        for i in 0..(n * 2) {
            src.push_str(&format!("  r.f{} = 1\n", i % n));
            src.push_str(&format!("  t.{} = 1\n", i % n));
        }
        src.push_str("  r.f0 + t.0 + h.r.f0 + h.t.0\n}\n");
        src
    }

    let measure = |n: usize| -> (u64, u64) {
        let src = gen(n);
        let front = driver::load("assign.ker", &src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "n={n}: {}", checked.render());
        let (res, run) =
            termination::check_with_units(&checked.resolved, &checked.typed, &checked.sources, true);
        assert!(res.is_accepted(), "n={n}: {res:?}");
        (run.requested, run.peak)
    };

    let (small_req, small_peak) = measure(15);
    let (large_req, large_peak) = measure(60);
    assert!(
        large_req <= small_req * 6,
        "requested bytes grew faster than size: small={small_req}, large={large_req}"
    );
    assert!(
        large_peak <= small_peak * 6,
        "peak bytes grew faster than size: small={small_peak}, large={large_peak}"
    );
}

#[test]
fn enclosing_handler_scope_walk_scales_across_clauses_and_depth() {
    fn gen(n: usize) -> String {
        let mut src = String::from(
            "effect Multi {\n  m0() -> Int\n  m1() -> Int\n  m2() -> Int\n  m3() -> Int\n}\n",
        );
        for i in 0..n {
            src.push_str(&format!("effect E{i} {{ op{i}() -> Int }}\n"));
        }
        src.push_str("fn go() -> Int {\n");
        for _ in 0..n {
            src.push_str("  handle {\n");
        }
        src.push_str("  handle {\n");
        for _ in 0..n {
            src.push_str("    while false {}\n");
        }
        src.push_str("    0\n  } {\n");
        for k in 0..4 {
            src.push_str(&format!("    m{k}() => {{\n"));
            for _ in 0..n {
                src.push_str("      while false {}\n");
            }
            src.push_str("      resume(0)\n    }\n");
        }
        src.push_str("  }\n");
        for i in (0..n).rev() {
            src.push_str(&format!("  }} {{ op{i}() => resume(0) }}\n"));
        }
        src.push_str("}\nfn main() -> Int { go() }\n");
        src
    }

    let measure = |n: usize| -> u64 {
        let src = gen(n);
        let front = driver::load("hdl_scale.ker", &src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "n={n}: {}", checked.render());
        let (res, run) =
            termination::check_with_units(&checked.resolved, &checked.typed, &checked.sources, true);
        assert!(res.is_accepted(), "n={n}: {res:?}");
        run.used
    };

    let small = measure(10);
    let large = measure(40);
    assert!(
        large <= small * 6,
        "units grew faster than size: small={small}, large={large}"
    );
}

fn check_single_way(
    src: &str,
) -> (
    ker::driver::Checked,
    ker::termination::judge::Objection,
    Vec<ker::termination::judge::Step>,
    Vec<String>,
) {
    let front = driver::load("test.ker", src, &driver::no_loader);
    let c = driver::check_labels_off(front);
    assert!(c.ok(), "expected labels-off inference to succeed for:\n{src}\n{}", c.render());
    let s = termination::check_with_ways(&c.resolved, &c.typed, &c.sources, true);
    assert!(s.unsupported.is_empty(), "unexpected unsupported for:\n{src}\ngot {:?}", s.unsupported);
    assert_eq!(s.objections.len(), 1, "expected 1 objection for:\n{src}\ngot {:?}", s.objections);
    assert_eq!(s.ways.len(), 1, "expected 1 way for:\n{src}");
    let obj = s.objections[0].clone();
    let way = s.ways[0].clone();
    assert!(!way.is_empty(), "expected non-empty way for:\n{src}");
    assert_eq!(obj.seed.kind.as_str(), way[0].word, "seed kind != first step for:\n{src}");
    let first_line = c.sources.get(way[0].source).line(way[0].span.start);
    assert_eq!(obj.seed_line, first_line, "seed_line != first step line for:\n{src}");
    let lines = way
        .iter()
        .map(|st| {
            let lc = c.sources.get(st.source).line_col(st.span.start);
            format!("{}:{} {}", lc.line, lc.col, st.word)
        })
        .collect();
    (c, obj, way, lines)
}

#[test]
fn ways_match_expected_steps_for_each_edge_reason() {
    let spin = "fn spin() -> Int { while false {}; 1 }\n";
    let cases: Vec<(&str, String, &[&str])> = vec![
        (
            "call_chain_assert",
            "\
fn low(n: Int) -> Bool { while false {}; n > 0 }
fn mid(n: Int) -> Bool { low(n) }
fn f(n: Int) -> Int { assert mid(n); n }
"
            .to_string(),
            &["1:26 while", "2:26 out of", "2:26 runs", "3:30 out of", "3:30 runs"],
        ),
        (
            "handed_closure_to_assert",
            "\
fn f(k) -> Int { assert k() == 1; 2 }
fn mid(k) -> Int { f(k) }
fn h() -> Int { mid(fn() { while false {}; 1 }) }
"
            .to_string(),
            &[
                "3:28 while",
                "3:21 out of",
                "3:21 handed over",
                "3:17 into",
                "2:22 handed over",
                "2:20 into",
                "1:25 runs",
                "1:25 must finish",
                "2:20 out of",
                "3:17 out of",
            ],
        ),
        (
            "ensures_calling_result",
            "fn f() spec ensures result() == 1 { fn() { while false {}; 1 } }\n".to_string(),
            &["1:44 while", "1:37 out of", "1:35 given back", "1:21 runs"],
        ),
        (
            "early_return",
            format!("{spin}fn pass(b) {{ if b {{ return spin }}; fn() {{ 1 }} }}\ntotal fn go() -> Int {{ pass(true)() }}\n"),
            &["1:20 while", "2:28 out of", "2:21 returned", "3:24 out of", "3:24 runs"],
        ),
        (
            "var_assign",
            format!("{spin}total fn go() -> Int {{\n    var f = fn() {{ 1 }}\n    f = spin\n    f()\n}}\n"),
            &["1:20 while", "4:9 out of", "4:5 assigned", "5:5 runs"],
        ),
        (
            "var_init",
            format!("{spin}total fn go() -> Int {{\n    var f = spin\n    f()\n}}\n"),
            &["1:20 while", "3:13 out of", "3:5 first value of a var", "4:5 runs"],
        ),
        (
            "choice_if",
            format!("{spin}total fn go(b: Bool) -> Int {{ let f = if b {{ spin }} else {{ fn() {{ 1 }} }}; f() }}\n"),
            &["1:20 while", "2:46 out of", "2:39 one of the choices", "2:74 runs"],
        ),
        (
            "record_update",
            format!("{spin}total fn go() -> Int {{ let r = {{ f: spin, n: 1 }}; let s = {{ ..r, n: 2 }}; (s.f)() }}\n"),
            &["1:20 while", "2:37 out of", "2:63 part of an update", "2:74 runs"],
        ),
        (
            "array_elem",
            "\
fn swap(f: Array[total () -> Int]) -> Int { 1 }
fn spin() -> Int { while false {}; 1 }
fn go() -> Int { swap([spin]) }
"
            .to_string(),
            &[
                "2:20 while",
                "3:24 out of",
                "3:24 put in an array",
                "3:23 handed over",
                "3:18 into",
                "1:9 must finish by its written type",
                "3:18 out of",
            ],
        ),
        (
            "struct_field_init",
            "\
struct Job { run: total () -> Int }
fn spin() -> Int { while false {}; 1 }
fn go() -> Job { Job { run: spin } }
"
            .to_string(),
            &["2:20 while", "3:29 out of", "3:29 put in a field", "1:8 must finish by its written type"],
        ),
        (
            "handle_resume",
            "\
effect Asc { ctl asc() -> Int }
fn go() -> Int { handle { while false {}; asc() } { asc() => { total fn t() -> Int { resume(1) }; t() } } }
"
            .to_string(),
            &["2:27 while", "2:25 in a part of a handle", "2:18 resumed", "2:86 runs"],
        ),
        (
            "handle_finally",
            format!("{spin}effect Ask {{ ctl ask() -> Int }}\ntotal fn go() -> Int {{ handle {{ ask() }} {{ ask() => resume(1), finally => {{ let _ = spin() }} }} }}\n"),
            &["1:20 while", "3:84 out of", "3:84 runs", "3:63 in a part of a handle", "3:24 run by a handle"],
        ),
        (
            "effect_label_link",
            "\
effect Give[a] { give() -> a }
fn spin() -> Int { while false {}; 1 }
total fn act() -> Int ! {Give[total () -> Int]} { let f = give(); f() }
fn go() -> Int { handle { act() } { give() => resume(spin) } }
"
            .to_string(),
            &[
                "2:20 while",
                "4:54 out of",
                "4:54 handed over",
                "4:27 through an effect",
                "4:27 into",
                "3:25 must finish by its written type",
                "4:27 out of",
            ],
        ),
        (
            "written_annotation",
            format!("{spin}total fn go() -> Int {{ let g: total () -> Int = spin; 1 }}\n"),
            &["1:20 while", "2:24 out of", "2:24 held to a written type", "2:31 must finish by its written type"],
        ),
        (
            "recursion_seed",
            "\
fn count(n: Int, k) -> Int { if n <= 0 { k() } else { count(n - 1, k) } }
total fn go() -> Int { count(2, fn() { 1 }) }
"
            .to_string(),
            &["1:55 recursion", "2:24 out of", "2:24 runs"],
        ),
        (
            "written_fn_field",
            format!("{spin}struct Box {{ run: () -> Int, n: Int }}\ntotal fn go() -> Int {{ let b = Box {{ run: spin, n: 1 }}; let c = Box {{ ..b, n: 2 }}; (c.run)() }}\n"),
            &["2:8 written_fn", "3:84 runs"],
        ),
        (
            "trait_method_seed",
            "\
trait Pick[a] { fn pick(x: a) -> Int }
fn use_it(x: a) -> Int where Pick[a] { pick(x) }
total fn go(x: a) -> Int where Pick[a] { use_it(x) }
"
            .to_string(),
            &["1:20 trait_method", "2:40 out of", "2:40 runs", "3:42 out of", "3:42 runs"],
        ),
        (
            "impl_method_declared_total",
            "\
trait Pick[a] { total fn pick(x: a) -> Int }
impl Pick[Int] { fn pick(x) { while false {}; x } }
"
            .to_string(),
            &["2:31 while"],
        ),
        (
            "impl_method_declared_total_return",
            format!("{spin}trait Pick[a] {{ fn pick(x: a) -> total () -> Int }}\nimpl Pick[Int] {{ fn pick(x) {{ spin }} }}\n"),
            &[
                "1:20 while",
                "3:31 out of",
                "3:29 given back",
                "3:21 out of",
                "3:21 held to a written type",
                "2:34 must finish by its written type",
            ],
        ),
        (
            "dict_val",
            format!("{spin}total fn go() -> Int {{ let d: Dict[String, total () -> Int] = [\"k\": spin]; 1 }}\n"),
            &[
                "1:20 while",
                "2:69 out of",
                "2:69 put in a dictionary",
                "2:24 held to a written type",
                "2:31 must finish by its written type",
            ],
        ),
        (
            "struct_update_generic",
            format!("{spin}struct Box[a] {{ run: a, n: Int }}\ntotal fn go() -> Int {{ let b = Box {{ run: spin, n: 1 }}; let c = Box {{ ..b, n: 2 }}; (c.run)() }}\n"),
            &["1:20 while", "3:43 out of", "3:43 put in a field", "3:73 part of an update", "3:84 runs"],
        ),
    ];

    for (name, src, want) in cases {
        let (_, _, _, got) = check_single_way(&src);
        let want: Vec<String> = want.iter().map(|s| (*s).to_string()).collect();
        assert_eq!(got, want, "way mismatch for {name}:\n{src}");
    }

    // Verify `EdgeWhy::DictKey` ("a key") directly on a small graph.
    {
        use ker::span::{SourceId, Span};
        use ker::termination::explain::{Explainer, PendingWay};
        use ker::termination::graph::{Budget, EdgeWhy, Graph, SeedInfo, SeedKind};
        use ker::termination::solve::{NestedSinks, Solved};
        use std::collections::HashMap;
        use std::rc::Rc;

        let (c, _) = check_labels_off("total fn go() -> Int { 1 }\n");
        let entry = c.resolved.modules[c.resolved.entry_module()].source;
        let budget = Budget::with_byte_limits_and_ways(u64::MAX, u64::MAX, u64::MAX, true);
        let mut g = Graph::with_budget(budget.clone());
        g.set_source(entry);
        let k = g.fresh();
        let sink = g.fresh();
        let seed = SeedInfo { kind: SeedKind::While, source: entry, span: Span::new(0, 5) };
        g.seed(k, seed);
        g.edge(k, sink, EdgeWhy::DictKey(Span::new(6, 10)));
        let solved = Rc::new(Solved {
            id: 0,
            sinks: NestedSinks::new(&[(None, sink)], g.len() as usize),
            slots: vec![vec![]],
            graph: g,
        });
        let summaries = HashMap::new();
        let mut ex = Explainer::new(&c.resolved, &c.sources, &summaries, &budget);
        let way = ex.explain(&PendingWay { obj_index: 0, target: sink, seed, solved }).expect("way");
        assert_eq!(way.iter().map(|s| s.word).collect::<Vec<_>>(), vec!["while", "a key"]);
        assert_eq!(way[1].source, SourceId(entry.0));
    }

    // Other seed kinds as first steps: kind and length.
    let seed_cases: &[(&str, SeedKind, usize)] = &[
        (
            "effect Asc { ctl asc() -> Int }\ntotal fn go() -> Int { handle { asc() } { asc() => { let j = fn() { resume(1) }; j() } } }\n",
            SeedKind::OneShotClosure,
            7,
        ),
        (
            "effect Asc { ctl asc() -> Int }\ntype Neg = Neg((Neg) -> Int)\nfn go() -> Int { handle { let n = Neg(fn(m) { 1 }); let r = match n { Neg(f) => f(n) }; asc() + r } { asc() => { total fn t() -> Int { resume(1) }; t() } } }\n",
            SeedKind::NegativeType,
            4,
        ),
        (
            "effect Src { ctl next() -> (() -> Int ! Src) }\ntotal fn go() -> Int { handle { 1 } { next() => resume(fn() { 2 }) } }\n",
            SeedKind::SelfRefEffect,
            1,
        ),
        (
            "pub fn ok(n: Int) -> Bool { n > 0 }\nfn f(n: Int) -> Int { assert ok(n); 1 }\n",
            SeedKind::PubFn,
            3,
        ),
        (
            "fn f(n: Int) -> Int { fn low(m: Int) -> Bool { while false {}; m > 0 }; fn g(m: Int) -> Int spec requires low(m) { m }; g(n) }\n",
            SeedKind::LocalFn,
            3,
        ),
        (
            "trait Run[a] { total fn run(x: a) -> Int }\nimpl Run[Int] { total fn run(x) -> Int ! {Diverge} { x } }\n",
            SeedKind::WrittenDiverge,
            1,
        ),
    ];
    for &(src, want_kind, want_len) in seed_cases {
        let (_, obj, way, _) = check_single_way(src);
        assert_eq!(obj.seed.kind, want_kind, "seed kind for:\n{src}");
        assert_eq!(way.len(), want_len, "way length for:\n{src}\nway: {way:?}");
    }
}

#[test]
fn way_picks_fewest_expanded_steps_to_named_loop() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
fn mid() -> Int { spin() }
total fn go() -> Int { mid() + spin() }
";
    let (_, obj, _, lines) = check_single_way(src);
    assert_eq!(obj.seed_line, 1);
    assert_eq!(lines, ["1:20 while", "3:32 out of", "3:32 runs"]);
}

#[test]
fn way_explains_the_loop_named_by_the_judge() {
    // The judge names line 1 (`far`, equal unexpanded distance to `near` and
    // written first); explanation must follow the named loop on line 1 rather
    // than switching to line 3 (`near`).
    let src = "\
fn far() -> Int { while false {}; 1 }
fn mid() -> Int { far() }
fn near() -> Int { while false {}; 2 }
total fn go() -> Int { mid() + near() }
";
    let (_, obj, _, lines) = check_single_way(src);
    assert_eq!(obj.seed_line, 1);
    assert_eq!(
        lines,
        ["1:19 while", "2:19 out of", "2:19 runs", "4:24 out of", "4:24 runs"]
    );
}

#[test]
fn way_breaks_equal_length_ties_by_last_step_and_earlier_steps() {
    // Two equal-length ways to the same loop: last step decides, opposite to
    // parameter order.
    let src_za = "\
fn both(a, z) { z(); a(); 0 }
fn spin() { while false {}; 1 }
total fn go() -> Int { both(spin, spin) }
";
    let (c_za, _, way_za, _) = check_single_way(src_za);
    let last_arg_za = c_za.sources.get(way_za[4].source).slice(way_za[4].span);
    assert_eq!(last_arg_za, "z()");

    let src_az = src_za.replace("z(); a();", "a(); z();");
    let (c_az, _, way_az, _) = check_single_way(&src_az);
    let last_arg_az = c_az.sources.get(way_az[4].source).slice(way_az[4].span);
    assert_eq!(last_arg_az, "a()");

    // Equal last two steps (`runs` and `one of the choices`): earlier `out of`
    // step decides (`if b { f2 } else { f1 }` chooses the branch earlier in `go`).
    let src_earlier = "\
fn spin() -> Int { while false {}; 1 }
fn f1() -> Int { spin() }
fn f2() -> Int { spin() }
total fn go(b: Bool) -> Int {
    let f = if b { f2 } else { f1 }
    f()
}
";
    let (c_e1, _, way_e1, _) = check_single_way(src_earlier);
    assert_eq!(c_e1.sources.get(way_e1[3].source).slice(way_e1[3].span), "f2");
    let src_earlier_swapped = src_earlier.replace("{ f2 } else { f1 }", "{ f1 } else { f2 }");
    let (c_e2, _, way_e2, _) = check_single_way(&src_earlier_swapped);
    assert_eq!(c_e2.sources.get(way_e2[3].source).slice(way_e2[3].span), "f1");

    // Equal-length ways to the same loop whose last steps stand in different
    // definitions: definition qualified name (`Box` < `go`) decides even when
    // `Box` sits at a larger offset inside its definition than `f()` in `go`.
    let def_box =
        "struct                                              Box { f: total () -> Int }\n";
    let def_mid = "fn mid() -> Int { while false {}; 1 }\n";
    let def_go = "fn go() -> Box { let g: total () -> Int = mid; Box { f: mid } }\n";
    for src in [
        format!("{def_box}{def_mid}{def_go}"),
        format!("{def_go}{def_mid}{def_box}"),
        format!("{def_mid}{def_go}{def_box}"),
    ] {
        let (_, _, way, _) = check_single_way(&src);
        assert_eq!(way.len(), 4, "expected 4 steps:\n{src}");
        assert_eq!(way.last().unwrap().word, "must finish by its written type", "src:\n{src}");
        assert_eq!(way[2].word, "put in a field", "expected Box path to beat go path:\n{src}");
    }
}

#[test]
fn step_after_closed_inner_def_belongs_to_enclosing_def() {
    // Both paths reach the same loop (`s1`, 6 steps): one ends at `B.run`
    // (`struct B`), the other at `type Out = total () -> Int` inside `impl A[Int]`.
    // Placing `type Out` after `fn m` must still attribute it to `impl A[Int]`,
    // not to the already-closed inner `fn m`.
    let head = "\
trait A[a] { type Out; fn m(x: a) -> Out }
struct B { run: total () -> Int }
fn s1() -> Int { while false {}; 1 }
fn w() { s1 }
";
    let before = format!(
        "{head}impl A[Int] {{\n    type Out = total () -> Int\n    fn m(x) {{ let _ = B {{ run: w() }}; s1 }}\n}}\n"
    );
    let after = format!(
        "{head}impl A[Int] {{\n    fn m(x) {{ let _ = B {{ run: w() }}; s1 }}\n    type Out = total () -> Int\n}}\n"
    );
    let step_texts = |src: &str| -> (usize, Vec<(&'static str, String)>) {
        let (c, obj, way, _) = check_single_way(src);
        let texts = way
            .iter()
            .map(|st| (st.word, c.sources.get(st.source).slice(st.span).to_string()))
            .collect();
        (obj.seed_line, texts)
    };
    let (line_before, way_before) = step_texts(&before);
    let (line_after, way_after) = step_texts(&after);
    assert_eq!(line_before, 3);
    assert_eq!(line_after, 3);
    assert_eq!(way_before, way_after);
}

#[test]
fn way_considers_every_reason_for_a_repeated_edge() {
    use ker::span::Span;
    use ker::termination::explain::{Explainer, PendingWay};
    use ker::termination::graph::{Budget, EdgeWhy, Graph, SeedInfo, SeedKind};
    use ker::termination::solve::{NestedSinks, Solved};
    use std::collections::HashMap;
    use std::rc::Rc;

    // A second reason for an existing `(from, to)` pair returns false, does not
    // grow `edge_count`, stays visible to `all_edges` when way recording is on,
    // and can win tie-breaking over the first reason when its step key is smaller.
    let (c, _) = check_labels_off("total fn go() -> Int { 1 }\n");
    let entry = c.resolved.modules[c.resolved.entry_module()].source;
    let budget = Budget::with_byte_limits_and_ways(u64::MAX, u64::MAX, u64::MAX, true);
    let mut g = Graph::with_budget(budget.clone());
    g.set_source(entry);
    let a = g.fresh();
    let b = g.fresh();
    let seed = SeedInfo { kind: SeedKind::While, source: entry, span: Span::new(0, 5) };
    g.seed(a, seed);
    assert!(g.edge(a, b, EdgeWhy::Call(Span::new(10, 12))));
    assert!(!g.edge(a, b, EdgeWhy::Arg(Span::new(1, 2))));
    assert_eq!(g.edge_count(), 2);
    let edges: Vec<_> = g.all_edges().collect();
    assert_eq!(edges.len(), 3);
    let solved = Rc::new(Solved {
        id: 0,
        sinks: NestedSinks::new(&[(None, b)], g.len() as usize),
        slots: vec![vec![]],
        graph: g,
    });
    let summaries = HashMap::new();
    let mut ex = Explainer::new(&c.resolved, &c.sources, &summaries, &budget);
    let way = ex.explain(&PendingWay { obj_index: 0, target: b, seed, solved }).expect("way");
    assert_eq!(way.len(), 2);
    assert_eq!(way[1].word, "handed over");
}

#[test]
fn way_records_source_file_for_step_in_another_file() {
    let src = "\
use std::cli
total fn go() -> Int { cli::with_args([\"a\"], fn() { 1 }) }
";
    let (c, obj, way, _) = check_single_way(src);
    let entry = c.resolved.modules[c.resolved.entry_module()].source;
    assert_ne!(way[0].source, entry);
    assert_eq!(obj.seed.kind, SeedKind::PubFn);
    let lib_line = c.sources.get(way[0].source).line(way[0].span.start);
    assert_eq!(obj.seed_line, lib_line);

    // A written mark declared in another module gets that module's `SourceId`
    // via `edge_in`, even though the enclosing graph's current file is `main`.
    let dir = std::env::temp_dir().join(format!("ker_way_edge_in_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let helper_path = dir.join("helper.ker");
    let main_path = dir.join("main.ker");
    std::fs::write(&helper_path, "pub struct Job { run: total () -> Int }\n").expect("write helper");
    std::fs::write(
        &main_path,
        "\
use helper
fn spin() -> Int { while false {}; 1 }
fn go() -> helper::Job { helper::Job { run: spin } }
",
    )
    .expect("write main");
    let front = ker::driver::load_path(&main_path).expect("load multi-file program");
    let _ = std::fs::remove_dir_all(&dir);
    let c2 = ker::driver::check_labels_off(front);
    assert!(c2.ok(), "check_labels_off failed: {:?}", c2.errors().collect::<Vec<_>>());
    let s2 = ker::termination::check_with_ways(&c2.resolved, &c2.typed, &c2.sources, true);
    assert!(s2.unsupported.is_empty(), "unexpected unsupported: {:?}", s2.unsupported);
    assert_eq!(s2.objections.len(), 1);
    let entry2 = c2.resolved.modules[c2.resolved.entry_module()].source;
    let last = s2.ways[0].last().unwrap();
    assert_eq!(last.word, "must finish by its written type");
    assert_ne!(last.source, entry2);
}

#[test]
fn way_handles_long_call_chain_without_stack_overflow() {
    let n = 2000usize;
    let mut src = String::from(
        "fn need(k: total () -> Int) -> Int { 1 }\nfn spin() -> Int { while false {}; 1 }\nfn f0(k) -> Int { need(k) }\n",
    );
    for i in 1..n {
        src.push_str(&format!("fn f{i}(k) -> Int {{ f{}(k) }}\n", i - 1));
    }
    src.push_str(&format!("fn go() -> Int {{ f{}(spin) }}\n", n - 1));
    let (_, obj, way, _) = check_single_way(&src);
    assert_eq!(obj.seed.kind, SeedKind::While);
    assert_eq!(obj.seed_line, 2);
    assert_eq!(way.len(), 3 * n + 6);
}

#[test]
fn flag_off_records_nothing_and_leaves_byte_counts_below_flag_on() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
fn mid() -> Int { spin() }
total fn go() -> Int { mid() }
";
    let front = driver::load("flag.ker", src, &driver::no_loader);
    let checked = driver::check_labels_off(front);
    assert!(checked.ok(), "{}", checked.render());

    let (res_off, run_off) =
        termination::check_with_units(&checked.resolved, &checked.typed, &checked.sources, true);
    let (res_on, run_on) = termination::check_with_units_and_ways(
        &checked.resolved,
        &checked.typed,
        &checked.sources,
        true,
    );
    assert_eq!(res_off.objections, res_on.objections);
    assert_eq!(res_off.unsupported, res_on.unsupported);
    assert!(res_off.ways.is_empty());
    assert_eq!(res_on.ways.len(), 1);
    assert!(!res_on.ways[0].is_empty());
    assert!(
        run_off.requested < run_on.requested,
        "expected flag-off requested ({}) < flag-on requested ({})",
        run_off.requested,
        run_on.requested
    );
    assert!(
        run_off.used < run_on.used,
        "expected flag-off units ({}) < flag-on units ({})",
        run_off.used,
        run_on.used
    );
}

#[test]
fn explainer_charges_unmatched_waiting_sink_entries() {
    use ker::span::Span;
    use ker::termination::explain::{Explainer, PendingWay};
    use ker::termination::graph::{
        Budget, Callee, EdgeWhy, End, Graph, SeedInfo, SeedKind, UseSite,
    };
    use ker::termination::solve::{NestedSinks, Solved};
    use ker::termination::walk::CallableId;
    use std::collections::HashMap;
    use std::rc::Rc;

    let (c, _) = check_labels_off("total fn go() -> Int { 1 }\n");
    let entry = c.resolved.modules[c.resolved.entry_module()].source;
    let k = 40usize;

    let run = |mark_s0_as_sink: bool| -> u64 {
        let budget = Budget::with_byte_limits_and_ways(u64::MAX, u64::MAX, u64::MAX, true);
        let mut g = Graph::with_budget(budget.clone());
        g.set_source(entry);
        let a = g.fresh();
        let inner_start = g.fresh();
        let s0 = g.fresh();
        let mid = g.fresh();
        let target = g.fresh();
        let seed = SeedInfo { kind: SeedKind::While, source: entry, span: Span::new(0, 5) };
        g.seed(a, seed);
        g.edge(inner_start, s0, EdgeWhy::Call(Span::new(6, 7)));
        g.edge(a, mid, EdgeWhy::Call(Span::new(8, 9)));
        g.edge(mid, target, EdgeWhy::Call(Span::new(10, 11)));

        // Callables 1..=k are siblings (not enclosing callable 0) that all share
        // `inner_start` as slot 0 and wait on `MustFinish` when `a` settles.
        let mut slots = vec![vec![inner_start]];
        let mut sink_specs = vec![(None, if mark_s0_as_sink { s0 } else { g.fresh() })];
        for i in 1..=k {
            let own_sink = g.fresh();
            let dst = g.fresh();
            let site = g.add_use(UseSite {
                callee: Callee::Here(CallableId(i)),
                source: entry,
                span: Span::new(12, 13),
            });
            g.edge_through(
                a,
                dst,
                EdgeWhy::Call(Span::new(12, 13)),
                Some((
                    entry,
                    EdgeWhy::Through { site, from: End::Slot(0), to: End::MustFinish },
                )),
            );
            slots.push(vec![inner_start]);
            sink_specs.push((None, own_sink));
        }

        let solved = Rc::new(Solved {
            id: 0,
            sinks: NestedSinks::new(&sink_specs, g.len() as usize),
            slots,
            graph: g,
        });
        let before = budget.used();
        let summaries = HashMap::new();
        let mut ex = Explainer::new(&c.resolved, &c.sources, &summaries, &budget);
        let way = ex.explain(&PendingWay { obj_index: 0, target, seed, solved }).expect("way");
        assert_eq!(way.len(), 3);
        budget.used() - before
    };

    let without_scan = run(false);
    let with_scan = run(true);
    assert!(
        with_scan >= without_scan + k as u64,
        "expected unmatched waiting_sink scan to charge at least {k} units: without={without_scan}, with={with_scan}"
    );
}

#[test]
fn explainer_charges_unmatched_settled_sinks() {
    use ker::span::Span;
    use ker::termination::explain::{Explainer, PendingWay};
    use ker::termination::graph::{
        Budget, Callee, EdgeWhy, End, Graph, SeedInfo, SeedKind, UseSite,
    };
    use ker::termination::solve::{NestedSinks, Solved};
    use ker::termination::walk::CallableId;
    use std::collections::HashMap;
    use std::rc::Rc;

    let (c, _) = check_labels_off("total fn go() -> Int { 1 }\n");
    let entry = c.resolved.modules[c.resolved.entry_module()].source;
    let k = 40usize;

    let run = |mark_settled_as_sinks: bool| -> u64 {
        let budget = Budget::with_byte_limits_and_ways(u64::MAX, u64::MAX, u64::MAX, true);
        let mut g = Graph::with_budget(budget.clone());
        g.set_source(entry);
        let a = g.fresh();
        let b = g.fresh();
        let target = g.fresh();
        let inner_start = g.fresh();
        let dst = g.fresh();
        let seed = SeedInfo { kind: SeedKind::While, source: entry, span: Span::new(0, 5) };
        g.seed(a, seed);
        g.edge(a, b, EdgeWhy::Call(Span::new(6, 7)));
        g.edge(b, target, EdgeWhy::Call(Span::new(8, 9)));

        // Trigger `open_search(g, inner_start)` at cost 1 (`a`), so `s_1..=s_k`
        // settle in `inner_s` at cost 1 before `b` settles at cost 2 and checks
        // `settled_sinks` for sibling callable 0 (`MustFinish`).
        let mut slots = vec![vec![inner_start]];
        let mut sink_specs = vec![(None, g.fresh())];
        let trigger_site = g.add_use(UseSite {
            callee: Callee::Here(CallableId(0)),
            source: entry,
            span: Span::new(10, 11),
        });
        let trigger_dst = g.fresh();
        g.edge_through(
            a,
            trigger_dst,
            EdgeWhy::Call(Span::new(10, 11)),
            Some((
                entry,
                EdgeWhy::Through { site: trigger_site, from: End::Slot(0), to: End::Slot(0) },
            )),
        );
        for _ in 0..k {
            let s_i = g.fresh();
            g.edge(inner_start, s_i, EdgeWhy::Call(Span::new(12, 13)));
            slots.push(vec![inner_start]);
            sink_specs.push((None, if mark_settled_as_sinks { s_i } else { g.fresh() }));
        }
        let check_site = g.add_use(UseSite {
            callee: Callee::Here(CallableId(0)),
            source: entry,
            span: Span::new(14, 15),
        });
        g.edge_through(
            b,
            dst,
            EdgeWhy::Call(Span::new(14, 15)),
            Some((
                entry,
                EdgeWhy::Through { site: check_site, from: End::Slot(0), to: End::MustFinish },
            )),
        );

        let solved = Rc::new(Solved {
            id: 0,
            sinks: NestedSinks::new(&sink_specs, g.len() as usize),
            slots,
            graph: g,
        });
        let before = budget.used();
        let summaries = HashMap::new();
        let mut ex = Explainer::new(&c.resolved, &c.sources, &summaries, &budget);
        let way = ex.explain(&PendingWay { obj_index: 0, target, seed, solved }).expect("way");
        assert_eq!(way.len(), 3);
        budget.used() - before
    };

    let without_scan = run(false);
    let with_scan = run(true);
    assert!(
        with_scan >= without_scan + k as u64,
        "expected unmatched settled_sinks scan to charge at least {k} units: without={without_scan}, with={with_scan}"
    );
}

#[test]
fn explainer_charges_step_key_definition_walk() {
    use ker::span::Span;
    use ker::termination::explain::{Explainer, PendingWay};
    use ker::termination::graph::{Budget, EdgeWhy, Graph, SeedInfo, SeedKind};
    use ker::termination::solve::{NestedSinks, Solved};
    use std::collections::HashMap;
    use std::rc::Rc;

    let k = 40usize;
    let mut src = String::from("trait T[a] {\n  type Pre\n  type Post\n");
    for i in 0..k {
        src.push_str(&format!("  fn m_{i}(x: a) -> Int\n"));
    }
    src.push_str("}\nimpl T[Int] {\n  type Pre = Int\n");
    for i in 0..k {
        src.push_str(&format!("  fn m_{i}(x) {{ 1 }}\n"));
    }
    src.push_str("  type Post = Int\n}\n");

    let (c, _) = check_labels_off(&src);
    let entry = c.resolved.modules[c.resolved.entry_module()].source;
    let pre_off = src.find("type Pre = Int").unwrap();
    let post_off = src.find("type Post = Int").unwrap();

    let run = |span_off: usize| -> u64 {
        let budget = Budget::with_byte_limits_and_ways(u64::MAX, u64::MAX, u64::MAX, true);
        let mut g = Graph::with_budget(budget.clone());
        g.set_source(entry);
        let a = g.fresh();
        let b = g.fresh();
        let seed = SeedInfo { kind: SeedKind::While, source: entry, span: Span::new(0, 5) };
        g.seed(a, seed);
        g.edge(a, b, EdgeWhy::Call(Span::new(span_off, span_off + 3)));
        g.edge(a, b, EdgeWhy::Arg(Span::new(span_off, span_off + 3)));
        let solved = Rc::new(Solved {
            id: 0,
            sinks: NestedSinks::new(&[(None, b)], g.len() as usize),
            slots: vec![vec![]],
            graph: g,
        });
        let before = budget.used();
        let summaries = HashMap::new();
        let mut ex = Explainer::new(&c.resolved, &c.sources, &summaries, &budget);
        let way = ex.explain(&PendingWay { obj_index: 0, target: b, seed, solved }).expect("way");
        assert_eq!(way.len(), 2);
        budget.used() - before
    };

    let used_pre = run(pre_off);
    let used_post = run(post_off);
    assert!(
        used_post >= used_pre + 2 * k as u64,
        "expected step_key walk past {k} closed defs to charge at least {} units: pre={used_pre}, post={used_post}",
        2 * k
    );
}

#[test]
fn def_index_build_matches_formula_and_is_order_independent() {
    use ker::span::Span;
    use ker::termination::explain::{Explainer, PendingWay};
    use ker::termination::graph::{Budget, EdgeWhy, Graph, SeedInfo, SeedKind};
    use ker::termination::solve::{NestedSinks, Solved};
    use std::collections::HashMap;
    use std::rc::Rc;

    let build_formula = |d: u64| -> u64 {
        if d == 0 {
            0
        } else {
            let levels = if d <= 1 { 0 } else { (d - 1).ilog2() as u64 + 1 };
            d * (2 + levels)
        }
    };

    let measure_build = |src: &str| -> (u64, u64) {
        let (c, _) = check_labels_off(src);
        let d = c.resolved.defs.len() as u64;
        let entry = c.resolved.modules[c.resolved.entry_module()].source;
        let budget = Budget::with_byte_limits_and_ways(u64::MAX, u64::MAX, u64::MAX, true);
        let make_solved = |id: u32, seed: SeedInfo| -> (Rc<Solved>, ker::termination::graph::QId) {
            let mut g = Graph::with_budget(budget.clone());
            g.set_source(entry);
            let a = g.fresh();
            let b = g.fresh();
            g.seed(a, seed);
            g.edge(a, b, EdgeWhy::Call(Span::new(0, 1)));
            g.edge(a, b, EdgeWhy::Arg(Span::new(0, 1)));
            let solved = Rc::new(Solved {
                id,
                sinks: NestedSinks::new(&[(None, b)], g.len() as usize),
                slots: vec![vec![]],
                graph: g,
            });
            (solved, b)
        };
        let seed1 = SeedInfo { kind: SeedKind::While, source: entry, span: Span::new(0, 1) };
        let seed2 = SeedInfo { kind: SeedKind::While, source: entry, span: Span::new(1, 2) };
        let (s1, b1) = make_solved(0, seed1);
        let (s2, b2) = make_solved(1, seed2);
        let summaries = HashMap::new();
        let mut ex = Explainer::new(&c.resolved, &c.sources, &summaries, &budget);

        let t0 = budget.used();
        let w1 = ex.explain(&PendingWay { obj_index: 0, target: b1, seed: seed1, solved: s1 }).expect("way 1");
        assert_eq!(w1.len(), 2);
        let first_units = budget.used() - t0;

        let t1 = budget.used();
        let w2 = ex.explain(&PendingWay { obj_index: 1, target: b2, seed: seed2, solved: s2 }).expect("way 2");
        assert_eq!(w2.len(), 2);
        let second_units = budget.used() - t1;

        (d, first_units - second_units)
    };

    let make_src = |extra: usize, reverse: bool| -> String {
        let mut src = String::from("  \ntotal fn go() -> Int { 1 }\n");
        if reverse {
            for i in (0..extra).rev() {
                src.push_str(&format!("fn d_{i}() -> Int {{ 1 }}\n"));
            }
        } else {
            for i in 0..extra {
                src.push_str(&format!("fn d_{i}() -> Int {{ 1 }}\n"));
            }
        }
        src
    };

    let mut sizes = Vec::new();
    for extra in [0usize, 260, 700] {
        let (d_fwd, units_fwd) = measure_build(&make_src(extra, false));
        assert_eq!(
            units_fwd,
            build_formula(d_fwd),
            "DefIndex::build units for D={d_fwd} must equal D * (2 + ceil(log2(D)))"
        );
        let (d_rev, units_rev) = measure_build(&make_src(extra, true));
        assert_eq!(d_fwd, d_rev);
        assert_eq!(
            units_fwd, units_rev,
            "DefIndex::build units for D={d_fwd} must not depend on definition order"
        );
        sizes.push(d_fwd);
    }
    assert!(sizes[0] < sizes[1] && sizes[1] < sizes[2]);
    assert!(
        (sizes[0] - 1).ilog2() < (sizes[2] - 1).ilog2(),
        "test sizes must cross a power-of-two boundary: {sizes:?}"
    );
}

#[test]
fn def_index_lookup_matches_formula_at_two_sizes() {
    use ker::span::Span;
    use ker::termination::explain::{Explainer, PendingWay};
    use ker::termination::graph::{Budget, EdgeWhy, Graph, SeedInfo, SeedKind};
    use ker::termination::solve::{NestedSinks, Solved};
    use std::collections::HashMap;
    use std::rc::Rc;

    let measure_warm_compare = |extra: usize| -> (u64, u64) {
        let mut src = String::from("  \ntotal fn go() -> Int { 1 }\n");
        for i in 0..extra {
            src.push_str(&format!("fn d_{i}() -> Int {{ 1 }}\n"));
        }
        let (c, _) = check_labels_off(&src);
        let d = c.resolved.defs.len() as u64;
        let entry = c.resolved.modules[c.resolved.entry_module()].source;
        let budget = Budget::with_byte_limits_and_ways(u64::MAX, u64::MAX, u64::MAX, true);
        let make_solved = |id: u32, seed: SeedInfo| -> (Rc<Solved>, ker::termination::graph::QId) {
            let mut g = Graph::with_budget(budget.clone());
            g.set_source(entry);
            let a = g.fresh();
            let b = g.fresh();
            g.seed(a, seed);
            g.edge(a, b, EdgeWhy::Call(Span::new(0, 1)));
            g.edge(a, b, EdgeWhy::Arg(Span::new(0, 1)));
            let solved = Rc::new(Solved {
                id,
                sinks: NestedSinks::new(&[(None, b)], g.len() as usize),
                slots: vec![vec![]],
                graph: g,
            });
            (solved, b)
        };
        let seed1 = SeedInfo { kind: SeedKind::While, source: entry, span: Span::new(0, 1) };
        let seed2 = SeedInfo { kind: SeedKind::While, source: entry, span: Span::new(1, 2) };
        let (s1, b1) = make_solved(0, seed1);
        let (s2, b2) = make_solved(1, seed2);
        let summaries = HashMap::new();
        let mut ex = Explainer::new(&c.resolved, &c.sources, &summaries, &budget);

        // Warm DefIndex once.
        let _ = ex.explain(&PendingWay { obj_index: 0, target: b1, seed: seed1, solved: s1 }).expect("warm");

        // Second explain uses cached DefIndex and compares one tie at Span(0, 1)
        // (before every entry-file definition, after prelude sources, so w = 1
        // boundary check sees `s != source` and stops):
        // 3 intern_graph + 1 target lookup (explain) + 1 pop(MAY_LOOP) + 1 settle(MAY_LOOP)
        // + 1 pop(a) + 2 settle(a) + 2 pop(b) + 1 cmp_ways outer
        // + 2 * ((floor(log2(D)) + 1) + 1) + 1 target lookup (materialize) + 2 materialize.
        let t1 = budget.used();
        let w2 = ex.explain(&PendingWay { obj_index: 1, target: b2, seed: seed2, solved: s2 }).expect("way 2");
        assert_eq!(w2.len(), 2);
        (d, budget.used() - t1)
    };

    let (d1, u1) = measure_warm_compare(0);
    let (d2, u2) = measure_warm_compare(700);
    let p1 = d1.ilog2() as u64 + 1;
    let p2 = d2.ilog2() as u64 + 1;
    assert!(p2 > p1, "expected different probe counts: d1={d1} (p1={p1}), d2={d2} (p2={p2})");
    assert_eq!(u1, 15 + 2 * (p1 + 1), "lookup formula mismatch at D={d1}");
    assert_eq!(u2, 15 + 2 * (p2 + 1), "lookup formula mismatch at D={d2}");
}

#[test]
fn explainer_charges_cmp_ways_common_frame_scan() {
    use ker::span::Span;
    use ker::termination::explain::{Explainer, PendingWay};
    use ker::termination::graph::{Budget, EdgeWhy, Graph, SeedInfo, SeedKind};
    use ker::termination::solve::{NestedSinks, Solved};
    use std::collections::HashMap;
    use std::rc::Rc;

    let (c, _) = check_labels_off("  \ntotal fn go() -> Int { 1 }\n");
    let d = c.resolved.defs.len() as u64;
    let entry = c.resolved.modules[c.resolved.entry_module()].source;
    let probes = d.ilog2() as u64 + 1;

    let budget = Budget::with_byte_limits_and_ways(u64::MAX, u64::MAX, u64::MAX, true);
    let make_tie = |id: u32, seed: SeedInfo| -> (Rc<Solved>, ker::termination::graph::QId) {
        let mut g = Graph::with_budget(budget.clone());
        g.set_source(entry);
        let a = g.fresh();
        let b1 = g.fresh();
        let b2 = g.fresh();
        let target = g.fresh();
        g.seed(a, seed);
        g.edge(a, b1, EdgeWhy::Call(Span::new(0, 1)));
        g.edge(a, b2, EdgeWhy::Arg(Span::new(0, 1)));
        // Identical last-step key so cmp_ways finishes step 1 equal and scans the
        // common-frame loop over [Walk(s, b1)] vs [Walk(s, b2)] before step 2.
        g.edge(b1, target, EdgeWhy::Call(Span::new(0, 1)));
        g.edge(b2, target, EdgeWhy::Call(Span::new(0, 1)));
        let solved = Rc::new(Solved {
            id,
            sinks: NestedSinks::new(&[(None, target)], g.len() as usize),
            slots: vec![vec![]],
            graph: g,
        });
        (solved, target)
    };
    let seed1 = SeedInfo { kind: SeedKind::While, source: entry, span: Span::new(0, 1) };
    let seed2 = SeedInfo { kind: SeedKind::While, source: entry, span: Span::new(1, 2) };
    let (s1, t1) = make_tie(0, seed1);
    let (s2, t2) = make_tie(1, seed2);
    let summaries = HashMap::new();
    let mut ex = Explainer::new(&c.resolved, &c.sources, &summaries, &budget);

    // Warm DefIndex once.
    let _ = ex.explain(&PendingWay { obj_index: 0, target: t1, seed: seed1, solved: s1 }).expect("warm");

    // Warm run on the 5-edge diamond (with w = 1 boundary check per key):
    // 5 intern + 1 target lookup (explain) + 1 pop(MAY_LOOP) + 1 settle(MAY_LOOP)
    // + 1 pop(a) + 2 settle(a) + 1 pop(b1) + 1 inner-end(b2) + 1 settle(b1)
    // + 1 pop(b2) + 1 inner-end(target) + 1 settle(b2)
    // + 2 pop(target) ties + 2 cmp_ways outer turns + 4 * (probes + 1)
    // + 1 common-frame scan turn + 1 target lookup (materialize) + 3 materialize
    // = 26 + 4 * (probes + 1).
    let before = budget.used();
    let way = ex.explain(&PendingWay { obj_index: 1, target: t2, seed: seed2, solved: s2 }).expect("way");
    assert_eq!(way.len(), 3);
    assert_eq!(
        budget.used() - before,
        26 + 4 * (probes + 1),
        "cmp_ways common-frame scan must charge 1 unit per frame compared"
    );
}

#[test]
fn explainer_stops_at_every_unit_limit_without_extra_charges() {
    use ker::resolve::ValueRef;
    use ker::span::Span;
    use ker::termination::explain::{Explainer, PendingWay};
    use ker::termination::graph::{
        Budget, Callee, EdgeWhy, End, Graph, SeedInfo, SeedKind, UseSite,
    };
    use ker::termination::solve::{NestedSinks, Solved};
    use ker::termination::walk::CallableId;
    use std::collections::HashMap;
    use std::rc::Rc;

    let src = "\
fn helper() -> Int { 1 }
total fn go() -> Int { helper() }
";
    let (c, _) = check_labels_off(src);
    let entry = c.resolved.modules[c.resolved.entry_module()].source;
    let helper_def = c.resolved.defs.iter().find(|d| d.name == "helper").expect("helper def").id;
    let go_off = src.find("helper()").unwrap();

    // Build a small two-graph scenario exercising every paying path and `?`:
    // - main graph interning and an earlier callee graph interned inside settle
    // - waiting_node woken on node settlement
    // - waiting_sink woken when a sink settles later
    // - settled_sinks checked via watch_sink when a sink settled earlier
    // - equal-length tie at target (DefIndex build, probes, enclosing walk, cmp_ways, common-frame scan)
    // - materialize
    let build_scenario = |limit: u64| {
        let setup_budget = Budget::with_byte_limits_and_ways(u64::MAX, u64::MAX, u64::MAX, true);
        // Earlier callee graph: slot0 -> sink_e.
        let mut ge = Graph::with_budget(setup_budget.clone());
        ge.set_source(entry);
        let e_slot0 = ge.fresh();
        let e_sink = ge.fresh();
        ge.edge(e_slot0, e_sink, EdgeWhy::Call(Span::new(go_off, go_off + 2)));
        let earlier = Rc::new(Solved {
            id: 1,
            sinks: NestedSinks::new(&[(None, e_sink)], ge.len() as usize),
            slots: vec![vec![e_slot0]],
            graph: ge,
        });

        let mut g = Graph::with_budget(setup_budget);
        g.set_source(entry);
        let a = g.fresh();
        let b1 = g.fresh();
        let b2 = g.fresh();
        let target = g.fresh();
        let inner_s0 = g.fresh();
        let inner_mid = g.fresh();
        let inner_sink = g.fresh();
        let via_earlier = g.fresh();
        let via_waiting_sink = g.fresh();
        let via_settled_sink = g.fresh();
        let via_node_wait = g.fresh();

        let seed = SeedInfo { kind: SeedKind::While, source: entry, span: Span::new(go_off, go_off + 2) };
        g.seed(a, seed);
        // Two equal-length ways to target sharing the same last-step key so cmp_ways
        // exercises both step_key calls and the common-frame scan.
        g.edge(a, b1, EdgeWhy::Call(Span::new(go_off, go_off + 2)));
        g.edge(a, b2, EdgeWhy::Arg(Span::new(go_off, go_off + 2)));
        g.edge(b1, target, EdgeWhy::Call(Span::new(go_off, go_off + 2)));
        g.edge(b2, target, EdgeWhy::Call(Span::new(go_off, go_off + 2)));

        // Inner callable 0: inner_s0 -> inner_mid -> inner_sink.
        g.edge(inner_s0, inner_mid, EdgeWhy::Call(Span::new(go_off, go_off + 2)));
        g.edge(inner_mid, inner_sink, EdgeWhy::Call(Span::new(go_off, go_off + 2)));

        // From a (cost 1):
        // 1) Through Callee::Earlier -> interns `earlier` inside settle.
        let site_earlier = g.add_use(UseSite {
            callee: Callee::Earlier(ValueRef::Def(helper_def)),
            source: entry,
            span: Span::new(go_off, go_off + 2),
        });
        g.edge_through(
            a,
            via_earlier,
            EdgeWhy::Call(Span::new(go_off, go_off + 2)),
            Some((entry, EdgeWhy::Through { site: site_earlier, from: End::Slot(0), to: End::MustFinish })),
        );
        // 2) Through Here(0) MustFinish -> registers on waiting_sink before inner_sink settles.
        let site_wait_sink = g.add_use(UseSite {
            callee: Callee::Here(CallableId(0)),
            source: entry,
            span: Span::new(go_off, go_off + 2),
        });
        g.edge_through(
            a,
            via_waiting_sink,
            EdgeWhy::Call(Span::new(go_off, go_off + 2)),
            Some((entry, EdgeWhy::Through { site: site_wait_sink, from: End::Slot(0), to: End::MustFinish })),
        );
        // 3) Through Here(0) to inner_mid -> registers on waiting_node before inner_mid settles.
        let site_wait_node = g.add_use(UseSite {
            callee: Callee::Here(CallableId(0)),
            source: entry,
            span: Span::new(go_off, go_off + 2),
        });
        g.edge_through(
            a,
            via_node_wait,
            EdgeWhy::Call(Span::new(go_off, go_off + 2)),
            Some((entry, EdgeWhy::Through { site: site_wait_node, from: End::Slot(0), to: End::Around(inner_mid) })),
        );
        // 4) From target (cost 3, after inner_sink settled at cost 2): Through Here(0) MustFinish
        //    -> scans already-settled inner_sink inside watch_sink.
        let site_settled_sink = g.add_use(UseSite {
            callee: Callee::Here(CallableId(0)),
            source: entry,
            span: Span::new(go_off, go_off + 2),
        });
        g.edge_through(
            target,
            via_settled_sink,
            EdgeWhy::Call(Span::new(go_off, go_off + 2)),
            Some((entry, EdgeWhy::Through { site: site_settled_sink, from: End::Slot(0), to: End::MustFinish })),
        );

        let main_edges = g.all_edge_count() as u64;
        let solved = Rc::new(Solved {
            id: 0,
            sinks: NestedSinks::new(&[(None, inner_sink)], g.len() as usize),
            slots: vec![vec![inner_s0]],
            graph: g,
        });
        let mut summaries = HashMap::new();
        summaries.insert(ValueRef::Def(helper_def), (earlier, CallableId(0)));
        let run_budget = Budget::with_byte_limits_and_ways(limit, u64::MAX, u64::MAX, true);
        (run_budget, summaries, PendingWay { obj_index: 0, target, seed, solved }, main_edges)
    };

    let (unlim_budget, unlim_summaries, unlim_pw, main_edges) = build_scenario(u64::MAX);
    let mut unlim_ex = Explainer::new(&c.resolved, &c.sources, &unlim_summaries, &unlim_budget);
    let expected_way = unlim_ex.explain(&unlim_pw).expect("unlimited run must succeed");
    assert_eq!(expected_way.len(), 3);
    let full_cost = unlim_budget.used();
    assert_eq!(unlim_ex.charges(), full_cost);

    // Every limit k < full_cost must fail with Err(Spent), attempt no charge after
    // the failing one (`charges == k + 1` and `used == k + 1`), and never store a
    // partially indexed graph.
    for k in 0..full_cost {
        let (budget, summaries, pw, _) = build_scenario(k);
        let mut ex = Explainer::new(&c.resolved, &c.sources, &summaries, &budget);
        let res = ex.explain(&pw);
        assert!(res.is_err(), "expected Spent at k={k} < full_cost={full_cost}, got {res:?}");
        assert_eq!(budget.used(), k + 1, "unexpected budget.used() at k={k}");
        assert_eq!(ex.charges(), k + 1, "extra pay() attempted after failure at k={k}");
        if k < main_edges {
            assert!(
                ex.graph_index(&pw.solved).is_none(),
                "intern_graph must not store a partially indexed graph at k={k}"
            );
        }
    }

    // At k == full_cost the search returns the exact way of the unlimited run.
    let (exact_budget, exact_summaries, exact_pw, _) = build_scenario(full_cost);
    let mut exact_ex = Explainer::new(&c.resolved, &c.sources, &exact_summaries, &exact_budget);
    let exact_way = exact_ex.explain(&exact_pw).expect("exact limit must succeed");
    assert_eq!(exact_way, expected_way);
    assert_eq!(exact_budget.used(), full_cost);
    assert_eq!(exact_ex.charges(), full_cost);
}

#[test]
fn explainer_dump_graphs_charges_every_record_and_stops_on_spent() {
    use ker::resolve::ValueRef;
    use ker::span::Span;
    use ker::termination::explain::{Explainer, PendingWay};
    use ker::termination::graph::{
        Budget, Callee, EdgeWhy, End, Graph, SeedInfo, SeedKind, UseSite,
    };
    use ker::termination::solve::{NestedSinks, Solved};
    use ker::termination::walk::CallableId;
    use std::collections::HashMap;
    use std::rc::Rc;

    let src = "\
fn helper() -> Int { 1 }
total fn go() -> Int { helper() }
";
    let (c, _) = check_labels_off(src);
    let entry = c.resolved.modules[c.resolved.entry_module()].source;
    let helper_def = c.resolved.defs.iter().find(|d| d.name == "helper").expect("helper def").id;

    let setup = |limit: u64| {
        let setup_budget = Budget::with_byte_limits_and_ways(u64::MAX, u64::MAX, u64::MAX, true);
        let mut ge = Graph::with_budget(setup_budget.clone());
        ge.set_source(entry);
        let e_s0 = ge.fresh();
        let e_sink = ge.fresh();
        ge.edge(e_s0, e_sink, EdgeWhy::Call(Span::new(0, 1)));
        let earlier = Rc::new(Solved {
            id: 1,
            sinks: NestedSinks::new(&[(None, e_sink)], ge.len() as usize),
            slots: vec![vec![e_s0]],
            graph: ge,
        });

        let mut g = Graph::with_budget(setup_budget);
        g.set_source(entry);
        let a = g.fresh();
        let b = g.fresh();
        let sink = g.fresh();
        let seed = SeedInfo { kind: SeedKind::While, source: entry, span: Span::new(0, 1) };
        g.seed(a, seed);
        let site = g.add_use(UseSite {
            callee: Callee::Earlier(ValueRef::Def(helper_def)),
            source: entry,
            span: Span::new(0, 1),
        });
        g.edge_through(
            a,
            b,
            EdgeWhy::Call(Span::new(0, 1)),
            Some((entry, EdgeWhy::Through { site, from: End::Slot(0), to: End::MustFinish })),
        );
        g.edge(b, sink, EdgeWhy::Call(Span::new(0, 1)));

        let g_nodes = g.len() as u64;
        let g_edges = g.all_edge_count() as u64;
        let e_nodes = earlier.graph.len() as u64;
        let e_edges = earlier.graph.all_edge_count() as u64;
        // Graph 0: 1 graph + 1 slot-pass callable + 2 slots + 1 sink-pass callable + g_nodes + g_edges
        // Graph 1: 1 graph + 1 slot-pass callable + 1 slot  + 1 sink-pass callable + e_nodes + e_edges
        let expected_dump_units = (1 + 2 + 2 + g_nodes + g_edges) + (1 + 2 + 1 + e_nodes + e_edges);

        let solved = Rc::new(Solved {
            id: 0,
            sinks: NestedSinks::new(&[(None, sink)], g.len() as usize),
            slots: vec![vec![a, b]],
            graph: g,
        });
        let mut summaries = HashMap::new();
        summaries.insert(ValueRef::Def(helper_def), (earlier, CallableId(0)));
        let run_budget = Budget::with_byte_limits_and_ways(limit, u64::MAX, u64::MAX, true);
        (run_budget, summaries, PendingWay { obj_index: 0, target: sink, seed, solved }, expected_dump_units)
    };

    let (budget, summaries, pw, expected_dump_units) = setup(u64::MAX);
    let mut ex = Explainer::new(&c.resolved, &c.sources, &summaries, &budget);
    let way = ex.explain(&pw).expect("explain");
    assert_eq!(way.len(), 5);
    let explain_cost = budget.used();

    let mut dump = Vec::new();
    ex.dump_graphs(&mut dump).expect("unlimited dump");
    let dump_cost = budget.used() - explain_cost;
    assert_eq!(dump_cost, expected_dump_units, "dump_graphs must charge every graph, callable, slot, node, and edge");
    assert!(dump.iter().any(|l| l.starts_with("SLOT ")));
    assert!(dump.iter().any(|l| l.starts_with("SINK ")));
    assert!(dump.iter().any(|l| l.starts_with("SEED ")));
    assert!(dump.iter().any(|l| l.starts_with("THROUGH ")));
    assert!(dump.iter().any(|l| l.starts_with("EDGE ")));

    for k in 0..expected_dump_units {
        let (b, s, p, _) = setup(explain_cost + k);
        let mut ex_k = Explainer::new(&c.resolved, &c.sources, &s, &b);
        assert!(ex_k.explain(&p).is_ok());
        let mut out_k = Vec::new();
        let res = ex_k.dump_graphs(&mut out_k);
        assert!(res.is_err(), "expected dump_graphs to return Spent at k={k}");
        assert!(out_k.is_empty(), "failed dump_graphs must leave output vector empty at k={k}");
        assert_eq!(b.used(), explain_cost + k + 1, "unexpected budget.used() in dump at k={k}");
        assert_eq!(ex_k.charges(), explain_cost + k + 1, "extra pay() after dump failure at k={k}");
    }

    // A non-empty vector handed into a failing dump is restored to its entry contents.
    let (b_pre, s_pre, p_pre, _) = setup(explain_cost + expected_dump_units / 2);
    let mut ex_pre = Explainer::new(&c.resolved, &c.sources, &s_pre, &b_pre);
    assert!(ex_pre.explain(&p_pre).is_ok());
    let mut out_pre = vec!["EXISTING".to_string()];
    assert!(ex_pre.dump_graphs(&mut out_pre).is_err());
    assert_eq!(out_pre, vec!["EXISTING".to_string()]);

    let (b_ok, s_ok, p_ok, _) = setup(explain_cost + expected_dump_units);
    let mut ex_ok = Explainer::new(&c.resolved, &c.sources, &s_ok, &b_ok);
    assert!(ex_ok.explain(&p_ok).is_ok());
    let mut out_ok = Vec::new();
    assert!(ex_ok.dump_graphs(&mut out_ok).is_ok());
    assert_eq!(out_ok, dump);
    assert_eq!(b_ok.used(), explain_cost + expected_dump_units);
    assert_eq!(ex_ok.charges(), explain_cost + expected_dump_units);
}

#[test]
fn pass_stops_explaining_when_budget_is_spent() {
    let mut src = String::from("fn spin() -> Int { while false {}; 1 }\n");
    for i in 0..20 {
        src.push_str(&format!("total fn f_{i}() -> Int {{ spin() }}\n"));
    }
    let (c, _) = check_labels_off(&src);

    let (res_off, u_off) = termination::check_with_units(&c.resolved, &c.typed, &c.sources, false);
    assert_eq!(res_off.objections.len(), 20);

    let (res_on, u_on) =
        termination::check_with_units_and_ways(&c.resolved, &c.typed, &c.sources, false);
    assert_eq!(res_on.objections.len(), 20);
    assert_eq!(res_on.ways.len(), 20);
    assert!(u_on.used > u_off.used);

    // Budget running out on the first objection stops immediately without
    // explaining the remaining objections or assembling sorted ways.
    let b_explain = termination::graph::Budget::with_byte_limits_and_ways(
        u_off.used + 1,
        u64::MAX,
        u64::MAX,
        true,
    );
    let r_explain = termination::check_with_budget(
        &c.resolved,
        &c.typed,
        &c.sources,
        false,
        b_explain.clone(),
    );
    assert!(r_explain.objections.is_empty());
    assert!(r_explain.ways.is_empty());
    assert_eq!(r_explain.unsupported.len(), 1);
    assert_eq!(r_explain.unsupported[0].kind, "too_large");
    assert_eq!(r_explain.unsupported[0].line, 1);
    assert!(
        b_explain.requested() < u_on.requested,
        "stopping at the first Spent must allocate fewer bytes than explaining all objections: stopped={}, full={}",
        b_explain.requested(),
        u_on.requested
    );
}

#[test]
fn explainer_charges_stale_heap_pops() {
    use ker::span::Span;
    use ker::termination::explain::{Explainer, PendingWay};
    use ker::termination::graph::{
        Budget, Callee, EdgeWhy, End, Graph, SeedInfo, SeedKind, UseSite,
    };
    use ker::termination::solve::{NestedSinks, Solved};
    use ker::termination::walk::CallableId;
    use std::collections::HashMap;
    use std::rc::Rc;

    let (c, _) = check_labels_off("total fn go() -> Int { 1 }\n");
    let entry = c.resolved.modules[c.resolved.entry_module()].source;
    let k = 40usize;

    let run = |stop_at_t5: bool| -> u64 {
        let budget = Budget::with_byte_limits_and_ways(u64::MAX, u64::MAX, u64::MAX, true);
        let mut g = Graph::with_budget(budget.clone());
        g.set_source(entry);
        let a = g.fresh();
        let m = g.fresh();
        let u1 = g.fresh();
        let u2 = g.fresh();
        let t5 = g.fresh();
        let inner_s0 = g.fresh();
        let inner_s1 = g.fresh();
        let seed = SeedInfo { kind: SeedKind::While, source: entry, span: Span::new(0, 5) };
        g.seed(a, seed);
        g.edge(a, m, EdgeWhy::Call(Span::new(6, 7)));
        g.edge(m, u1, EdgeWhy::Call(Span::new(8, 9)));
        g.edge(u1, u2, EdgeWhy::Call(Span::new(10, 11)));
        g.edge(u2, t5, EdgeWhy::Call(Span::new(12, 13)));
        g.edge(inner_s0, inner_s1, EdgeWhy::Call(Span::new(14, 15)));

        // Queue `k` stale cost-4 entries for `m` (already settled at cost 2)
        // via `Through` edges leaving `a` (cost 1) + inner cost 1 + extra 2 = 4.
        for _ in 0..k {
            let site = g.add_use(UseSite {
                callee: Callee::Here(CallableId(0)),
                source: entry,
                span: Span::new(16, 17),
            });
            g.edge_through(
                a,
                m,
                EdgeWhy::Call(Span::new(16, 17)),
                Some((
                    entry,
                    EdgeWhy::Through { site, from: End::Slot(0), to: End::Slot(1) },
                )),
            );
        }

        let solved = Rc::new(Solved {
            id: 0,
            sinks: NestedSinks::new(&[(None, t5)], g.len() as usize),
            slots: vec![vec![inner_s0, inner_s1]],
            graph: g,
        });
        let before = budget.used();
        let summaries = HashMap::new();
        let mut ex = Explainer::new(&c.resolved, &c.sources, &summaries, &budget);
        let target = if stop_at_t5 { t5 } else { u1 };
        let way = ex.explain(&PendingWay { obj_index: 0, target, seed, solved }).expect("way");
        assert_eq!(way.len(), if stop_at_t5 { 5 } else { 3 });
        budget.used() - before
    };

    let used_u1 = run(false);
    let used_t5 = run(true);
    assert!(
        used_t5 >= used_u1 + k as u64,
        "expected popping {k} stale heap entries to charge at least {k} units: u1={used_u1}, t5={used_t5}"
    );
}

#[test]
fn graph_with_flag_off_has_no_way_log() {
    use ker::termination::graph::{Budget, Graph};

    let off = Graph::with_budget(Budget::with_byte_limits(100, 1000, 1000));
    assert!(!off.recording_ways(), "graph built with flag off must have no way log");

    let on = Graph::with_budget(Budget::with_byte_limits_and_ways(100, 1000, 1000, true));
    assert!(on.recording_ways(), "graph built with flag on must have a way log");
}

#[test]
fn pass_with_flag_off_has_no_way_state() {
    let src = "\
fn spin() -> Int { while false {}; 1 }
total fn go() -> Int { spin() }
";
    let front = driver::load("no_way_state.ker", src, &driver::no_loader);
    let checked = driver::check_labels_off(front);
    assert!(checked.ok(), "{}", checked.render());
    assert!(
        !termination::check_has_way_state(&checked.resolved, &checked.typed, &checked.sources, true),
        "pass run with flag off must have no way state when it ends"
    );
}

#[test]
fn explainer_hand_counted_units_and_stop_at_every_limit() {
    use ker::span::Span;
    use ker::termination::explain::{Explainer, PendingWay};
    use ker::termination::graph::{Budget, EdgeWhy, Graph, SeedInfo, SeedKind};
    use ker::termination::solve::{NestedSinks, Solved};
    use std::collections::HashMap;
    use std::rc::Rc;

    let (c, _) = check_labels_off("  \ntotal fn go() -> Int { 1 }\n");
    let d = c.resolved.defs.len() as u64;
    let entry = c.resolved.modules[c.resolved.entry_module()].source;
    let build_levels = if d <= 1 { 0 } else { (d - 1).ilog2() as u64 + 1 };
    let index_build_units = if d == 0 { 0 } else { d * (2 + build_levels) };
    let probes_per_lookup = if d == 0 { 0 } else { d.ilog2() as u64 + 1 };
    // Span(0, 1) lies before every entry-file definition and after prelude sources,
    // so the backward walk stops after w = 1 boundary check per key.
    let enclosing_units_per_key = probes_per_lookup + 1;

    // 5-edge graph exercising:
    // - 5 intern_graph edge reads
    // - target lookup before the outer loop (1)
    // - 5 heap entries taken: (0, MAY_LOOP), (1, a), (2, target) x2, (2, extra)
    // - 1 look ending the inner loop on a non-empty heap: after (2, target) sees (2, extra)
    // - 1 look ending the outer loop on a non-empty heap: (3, far) exceeds best_len = 2
    // - 5 settle out-edge reads: MAY_LOOP(1), a(3), target(0), extra(1)
    // - 1 cmp_ways outer turn + DefIndex::build(D) + 2 * enclosing(D, 1)
    // - target lookup at the start of materialize (1) + 2 walk-back steps (2)
    let hand_counted = 5
        + 1
        + 5
        + 1
        + 1
        + 5
        + 1
        + index_build_units
        + 2 * enclosing_units_per_key
        + 1
        + 2;

    let build = |limit: u64| {
        let setup_budget = Budget::with_byte_limits_and_ways(u64::MAX, u64::MAX, u64::MAX, true);
        let mut g = Graph::with_budget(setup_budget);
        g.set_source(entry);
        let a = g.fresh();
        let target = g.fresh();
        let extra = g.fresh();
        let far = g.fresh();
        let seed = SeedInfo { kind: SeedKind::While, source: entry, span: Span::new(0, 1) };
        g.seed(a, seed);
        g.edge(a, target, EdgeWhy::Call(Span::new(0, 1)));
        g.edge(a, target, EdgeWhy::Arg(Span::new(0, 1)));
        g.edge(a, extra, EdgeWhy::Call(Span::new(0, 1)));
        g.edge(extra, far, EdgeWhy::Call(Span::new(0, 1)));
        let solved = Rc::new(Solved {
            id: 0,
            sinks: NestedSinks::new(&[(None, target)], g.len() as usize),
            slots: vec![vec![]],
            graph: g,
        });
        let run_budget = Budget::with_byte_limits_and_ways(limit, u64::MAX, u64::MAX, true);
        (run_budget, PendingWay { obj_index: 0, target, seed, solved })
    };

    let summaries = HashMap::new();
    let (unlim_budget, unlim_pw) = build(u64::MAX);
    let mut unlim_ex = Explainer::new(&c.resolved, &c.sources, &summaries, &unlim_budget);
    let expected_way = unlim_ex.explain(&unlim_pw).expect("unlimited run");
    assert_eq!(expected_way.len(), 2);
    assert_eq!(
        unlim_budget.used(),
        hand_counted,
        "spent units must equal hand-counted rule total"
    );
    assert_eq!(unlim_ex.charges(), hand_counted);

    for k in 0..hand_counted {
        let (budget, pw) = build(k);
        let mut ex = Explainer::new(&c.resolved, &c.sources, &summaries, &budget);
        let res = ex.explain(&pw);
        assert!(res.is_err(), "expected Spent at k={k} < {hand_counted}");
        assert_eq!(budget.used(), k + 1, "unexpected used() at k={k}");
        assert_eq!(ex.charges(), k + 1, "expected exactly one failed charge at k={k}");
    }

    let (exact_budget, exact_pw) = build(hand_counted);
    let mut exact_ex = Explainer::new(&c.resolved, &c.sources, &summaries, &exact_budget);
    let exact_way = exact_ex.explain(&exact_pw).expect("exact limit");
    assert_eq!(exact_way, expected_way);
    assert_eq!(exact_budget.used(), hand_counted);
    assert_eq!(exact_ex.charges(), hand_counted);
}

#[test]
fn explainer_dump_graphs_two_callables_exact_order() {
    use ker::span::Span;
    use ker::termination::explain::{Explainer, PendingWay};
    use ker::termination::graph::{Budget, EdgeWhy, Graph, SeedInfo, SeedKind};
    use ker::termination::solve::{NestedSinks, Solved};
    use std::collections::HashMap;
    use std::rc::Rc;

    let (c, _) = check_labels_off("total fn go() -> Int { 1 }\n");
    let entry = c.resolved.modules[c.resolved.entry_module()].source;
    let budget = Budget::with_byte_limits_and_ways(u64::MAX, u64::MAX, u64::MAX, true);
    let mut g = Graph::with_budget(budget.clone());
    g.set_source(entry);
    let s0 = g.fresh();
    let sink0 = g.fresh();
    let s1 = g.fresh();
    let sink1 = g.fresh();
    let seed = SeedInfo { kind: SeedKind::While, source: entry, span: Span::new(0, 5) };
    g.seed(s0, seed);
    g.edge(s0, sink0, EdgeWhy::Call(Span::new(6, 7)));
    let solved = Rc::new(Solved {
        id: 0,
        sinks: NestedSinks::new(&[(None, sink0), (None, sink1)], g.len() as usize),
        slots: vec![vec![s0], vec![s1]],
        graph: g,
    });
    let summaries = HashMap::new();
    let mut ex = Explainer::new(&c.resolved, &c.sources, &summaries, &budget);
    let way = ex.explain(&PendingWay { obj_index: 0, target: sink0, seed, solved }).expect("way");
    assert_eq!(way.len(), 2);

    let mut lines = Vec::new();
    ex.dump_graphs(&mut lines).expect("dump");
    assert_eq!(
        lines,
        vec![
            format!("SLOT 0 0 0 {}", s0.0),
            format!("SLOT 0 1 0 {}", s1.0),
            format!("SINK 0 0 {}", sink0.0),
            format!("SINK 0 1 {}", sink1.0),
            format!("SEED 0 1 {} while {} 0 5", s0.0, entry.0),
            format!("EDGE 0 {} {}", s0.0, sink0.0),
        ],
        "dump must emit all callables' slots, then all callables' sinks, then edges"
    );
}

#[test]
fn explainer_charges_waiting_node_entries() {
    use ker::span::Span;
    use ker::termination::explain::{Explainer, PendingWay};
    use ker::termination::graph::{
        Budget, Callee, EdgeWhy, End, Graph, SeedInfo, SeedKind, UseSite,
    };
    use ker::termination::solve::{NestedSinks, Solved};
    use ker::termination::walk::CallableId;
    use std::collections::HashMap;
    use std::rc::Rc;

    let (c, _) = check_labels_off("total fn go() -> Int { 1 }\n");
    let entry = c.resolved.modules[c.resolved.entry_module()].source;
    let k = 40usize;

    let run = |extra_waiters: usize| -> u64 {
        let budget = Budget::with_byte_limits_and_ways(u64::MAX, u64::MAX, u64::MAX, true);
        let mut g = Graph::with_budget(budget.clone());
        g.set_source(entry);
        let a = g.fresh();
        let b = g.fresh();
        let target = g.fresh();
        let inner_start = g.fresh();
        let inner_mid = g.fresh();
        let dummy = g.fresh();
        let dst = g.fresh();
        let seed = SeedInfo { kind: SeedKind::While, source: entry, span: Span::new(0, 5) };
        g.seed(a, seed);
        g.edge(a, b, EdgeWhy::Call(Span::new(6, 7)));
        g.edge(b, target, EdgeWhy::Call(Span::new(8, 9)));
        g.edge(inner_start, inner_mid, EdgeWhy::Call(Span::new(10, 11)));

        // Every Through edge registers a waiter in `waiting_node`: `extra_waiters`
        // stand on `inner_mid` (which settles at inner cost 1 and wakes them all)
        // and the remaining `k - extra_waiters` stand on `dummy` (never settled).
        // Both graphs have the exact same edge and node counts.
        for i in 0..k {
            let site = g.add_use(UseSite {
                callee: Callee::Here(CallableId(0)),
                source: entry,
                span: Span::new(12, 13),
            });
            let watch = if i < extra_waiters { inner_mid } else { dummy };
            g.edge_through(
                a,
                dst,
                EdgeWhy::Call(Span::new(12, 13)),
                Some((entry, EdgeWhy::Through { site, from: End::Slot(0), to: End::Around(watch) })),
            );
        }

        let solved = Rc::new(Solved {
            id: 0,
            sinks: NestedSinks::new(&[(None, target)], g.len() as usize),
            slots: vec![vec![inner_start]],
            graph: g,
        });
        let before = budget.used();
        let summaries = HashMap::new();
        let mut ex = Explainer::new(&c.resolved, &c.sources, &summaries, &budget);
        let way = ex.explain(&PendingWay { obj_index: 0, target, seed, solved }).expect("way");
        assert_eq!(way.len(), 3);
        budget.used() - before
    };

    let without_waiters = run(0);
    let with_waiters = run(k);
    assert!(
        with_waiters >= without_waiters + k as u64,
        "expected waking {k} waiters on a node to charge at least {k} extra units: without={without_waiters}, with={with_waiters}"
    );
}

#[test]
fn bound_type_comparisons_pay_row_work_and_stop_when_budget_is_spent() {
    use ker::termination::Unsupported;

    fn gen(k: usize, len: usize) -> String {
        let mut src = String::from("trait Boxed[x] { total fn touch(v: x) -> Int }\n");
        for i in 0..len - 1 {
            src.push_str(&format!("effect E{i:03} {{ ope{i:03}() -> Int }}\n"));
        }
        for i in 0..k {
            src.push_str(&format!("effect Z{i:02} {{ opz{i:02}() -> Int }}\n"));
        }
        let shared_fwd: Vec<String> = (0..len - 1).map(|i| format!("E{i:03}")).collect();
        let mut shared_rev = shared_fwd.clone();
        shared_rev.reverse();
        let mut rows = Vec::with_capacity(k);
        for i in 0..k {
            let mut r = if i % 2 == 0 {
                shared_fwd.clone()
            } else {
                shared_rev.clone()
            };
            r.push(format!("Z{i:02}"));
            rows.push(r.join(", "));
        }
        let bounds: Vec<String> = rows
            .iter()
            .map(|r| format!("Boxed[(a, () -> Int ! {{{r}}})]"))
            .collect();
        let last = rows.last().unwrap();
        src.push_str(&format!(
            "fn run(x: a, f: () -> Int ! {{{last}}}) -> Int\n\
             where {}\n\
             {{\n  touch((x, f))\n}}\n",
            bounds.join(", ")
        ));
        src
    }

    let measure = |k: usize, len: usize| -> (CheckResult, u64) {
        let src = gen(k, len);
        let front = driver::load("bound_row_work.ker", &src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "k={k} len={len}: {}", checked.render());
        let (res, run) =
            termination::check_with_units(&checked.resolved, &checked.typed, &checked.sources, true);
        (res, run.used)
    };

    let row_work = |len: u64| -> u64 {
        let log = u64::from(u64::BITS - (len.max(2) - 1).leading_zeros());
        len + 2 * len * log + len + (len - 1)
    };

    let (res_small, units_small) = measure(2, 20);
    assert!(res_small.is_accepted(), "len=20: {res_small:?}");
    let (res_mid, units_mid) = measure(2, 80);
    assert!(res_mid.is_accepted(), "len=80: {res_mid:?}");
    let per_cmp_delta = row_work(80) - row_work(20);
    // Two colliding bounds plus one matching call perform nine comparisons of
    // length-`len` rows across `scheme_goals`, `link_duplicate_goals`, and
    // `innermost_matching_frame`.
    assert!(
        units_mid.saturating_sub(units_small) >= 9 * per_cmp_delta,
        "expected units to rise with all nine row comparisons: small={units_small}, mid={units_mid}, per_cmp_delta={per_cmp_delta}"
    );

    // A generated program with large types exceeds the unit limit during its
    // row comparisons.
    let (res_large, _) = measure(24, 128);
    assert_eq!(
        res_large.unsupported,
        vec![Unsupported::new("too_large", 1)],
        "expected too_large at k=24 len=128, got {res_large:?}"
    );
}

#[test]
fn bound_type_unequal_rows_pay_equal_units_across_label_orders() {
    fn gen(order: usize) -> String {
        let n = 31usize;
        let mut src = String::from("trait Boxed[x] { total fn touch(v: x) -> Int }\n");
        for i in 0..n {
            src.push_str(&format!("effect E{i:02} {{ ope{i:02}() -> Int }}\n"));
        }
        src.push_str("effect Z0 { opz0() -> Int }\neffect Z1 { opz1() -> Int }\n");
        let mut r0: Vec<String> = (0..n).map(|i| format!("E{i:02}")).collect();
        r0.push("Z0".to_string());
        let r1: Vec<String> = match order {
            0 => {
                let mut v: Vec<String> = (0..n).map(|i| format!("E{i:02}")).collect();
                v.push("Z1".to_string());
                v
            }
            1 => {
                let mut v = vec!["Z1".to_string()];
                for i in (0..n).rev() {
                    v.push(format!("E{i:02}"));
                }
                v
            }
            _ => {
                let mut v: Vec<String> = (0..n).step_by(2).map(|i| format!("E{i:02}")).collect();
                v.push("Z1".to_string());
                v.extend((1..n).step_by(2).map(|i| format!("E{i:02}")));
                v
            }
        };
        let s0 = r0.join(", ");
        let s1 = r1.join(", ");
        src.push_str(&format!(
            "fn run(x: a, f: () -> Int ! {{{s1}}}) -> Int\n\
             where Boxed[(a, () -> Int ! {{{s0}}})], Boxed[(a, () -> Int ! {{{s1}}})]\n\
             {{\n  touch((x, f))\n}}\n"
        ));
        src
    }

    let mut units = Vec::new();
    for order in 0..3 {
        let src = gen(order);
        let front = driver::load("unequal_row_order.ker", &src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "order={order}: {}", checked.render());
        let (res, run) =
            termination::check_with_units(&checked.resolved, &checked.typed, &checked.sources, true);
        assert!(res.is_accepted(), "order={order}: {res:?}");
        units.push(run.used);
    }
    assert_eq!(
        units[0], units[1],
        "expected equal units for sorted vs reversed unequal rows: {units:?}"
    );
    assert_eq!(
        units[1], units[2],
        "expected equal units for reversed vs interleaved unequal rows: {units:?}"
    );
    let len = 32u64;
    let sort_work = 2 * len * 5;
    let min_work = 9 * (len + sort_work + len);
    assert!(
        units[0] >= min_work,
        "expected row comparison work to be charged: got {}, min {min_work}",
        units[0]
    );
}

#[test]
fn bound_type_comparisons_do_not_copy_wide_row_arguments() {
    fn gen(k: usize, width: usize) -> String {
        let mut src = String::from(
            "trait Boxed[x] { total fn touch(v: x) -> Int }\n\
             effect Tag[x] { tag_op(v: x) -> Int }\n",
        );
        for i in 0..k {
            src.push_str(&format!("type D{i} = D{i}\n"));
        }
        let tail = vec!["Int"; width - 1].join(", ");
        let bounds: Vec<String> = (0..k)
            .map(|i| format!("Boxed[(a, () -> Int ! {{Tag[(D{i}, {tail})]}})]"))
            .collect();
        src.push_str(&format!(
            "fn run(x: a) -> Int\nwhere {}\n{{ 0 }}\n",
            bounds.join(", ")
        ));
        src
    }

    let measure = |width: usize| -> (u64, u64) {
        let src = gen(48, width);
        let front = driver::load("wide_row_arg.ker", &src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "w={width}: {}", checked.render());
        let (res, run) =
            termination::check_with_units(&checked.resolved, &checked.typed, &checked.sources, true);
        assert!(res.is_accepted(), "w={width}: {res:?}");
        (run.requested, run.type_nodes)
    };

    let (req_narrow, nodes_narrow) = measure(16);
    let (req_wide, nodes_wide) = measure(144);
    let delta_req = req_wide.saturating_sub(req_narrow);
    let delta_nodes = nodes_wide.saturating_sub(nodes_narrow);
    assert!(delta_nodes > 0, "expected typed size to grow with width");
    assert!(
        delta_req <= 2_000 * delta_nodes,
        "requested bytes rose faster than typed size: narrow=({req_narrow} B, {nodes_narrow} nodes), wide=({req_wide} B, {nodes_wide} nodes), delta_req={delta_req}, delta_nodes={delta_nodes}"
    );
}

#[test]
fn written_row_infer_matching_pays_per_type_node_and_skips_paired_candidates() {
    use ker::termination::Unsupported;

    fn gen(k: usize, width: usize, uses: usize, reverse_written: bool) -> String {
        let mut src = String::from("effect Tag[x] { tag_op(v: x) -> Int }\n");
        for i in 0..k {
            src.push_str(&format!("type K{i} = K{i}\n"));
        }
        let prefix = vec!["Int"; width - 2].join(", ");
        let settled: Vec<String> = (0..k).map(|i| format!("Tag[({prefix}, K{i}, Int)]")).collect();
        let mut written: Vec<String> =
            (0..k).map(|i| format!("Tag[({prefix}, K{i}, _)]")).collect();
        if reverse_written {
            written.reverse();
        }
        src.push_str(&format!("fn producer() -> Int ! {{{}}} {{ 0 }}\n", settled.join(", ")));
        src.push_str(&format!(
            "fn consumer() -> Int {{\n  let g: () -> Int ! {{{}}} = producer\n",
            written.join(", ")
        ));
        for _ in 0..uses {
            src.push_str("  let _ = g\n");
        }
        src.push_str("  0\n}\n");
        src
    }

    let measure = |k: usize, width: usize, uses: usize, rev: bool| -> (CheckResult, u64) {
        let src = gen(k, width, uses, rev);
        let front = driver::load("written_row_work.ker", &src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "k={k} w={width}: {}", checked.render());
        let (res, run) =
            termination::check_with_units(&checked.resolved, &checked.typed, &checked.sources, true);
        (res, run.used)
    };

    let k = 16usize;
    let uses = 16usize;
    let (res_narrow, u_narrow) = measure(k, 6, uses, false);
    assert!(res_narrow.is_accepted(), "w=6: {res_narrow:?}");
    let (res_wide, u_wide) = measure(k, 30, uses, false);
    assert!(res_wide.is_accepted(), "w=30: {res_wide:?}");
    let delta = u_wide.saturating_sub(u_narrow);
    let linear_delta = (uses * k * (30 - 6)) as u64;
    // Units rise with K times the argument width per pairing.
    assert!(
        delta >= linear_delta,
        "expected units to rise with K * width: narrow={u_narrow}, wide={u_wide}, delta={delta}, min={linear_delta}"
    );
    // Skipping already-paired candidates avoids re-walking them on each match.
    assert!(
        delta <= 2 * linear_delta,
        "expected paired candidates to be skipped before walking types: narrow={u_narrow}, wide={u_wide}, delta={delta}"
    );

    // A generated program with large types stops with `too_large` once the
    // type-node walk in `written_ty_matches_ty` spends the unit budget.
    let mut big = String::from("effect Tag[x] { tag_op(v: x) -> Int }\n");
    let big_k = 100usize;
    let big_w = 32usize;
    for i in 0..big_k {
        big.push_str(&format!("type K{i} = K{i}\n"));
    }
    let big_prefix = vec!["Int"; big_w - 2].join(", ");
    let big_settled: Vec<String> =
        (0..big_k).map(|i| format!("Tag[({big_prefix}, K{i}, Int)]")).collect();
    let big_written: Vec<String> =
        (0..big_k).map(|i| format!("Tag[({big_prefix}, K{i}, _)]")).collect();
    big.push_str(&format!(
        "trait Runner[x] {{\n  fn run(v: x, f: () -> Int ! {{{}}}) -> Int\n}}\n\
         impl Runner[Int] {{\n  fn run(v: Int, f: () -> Int ! {{{}}}) -> Int {{ 0 }}\n}}\n",
        big_settled.join(", "),
        big_written.join(", "),
    ));
    let front_big = driver::load("written_row_big.ker", &big, &driver::no_loader);
    let checked_big = driver::check_labels_off(front_big);
    assert!(checked_big.ok(), "big: {}", checked_big.render());
    let (res_big, _) = termination::check_with_units(
        &checked_big.resolved,
        &checked_big.typed,
        &checked_big.sources,
        true,
    );
    assert_eq!(
        res_big.unsupported,
        vec![Unsupported::new("too_large", 1)],
        "expected too_large for large written row pairing, got {res_big:?}"
    );

    // Label 0 is paired exactly (no `_`), leaving candidates 1 and 2 for the
    // two `_` labels of the same effect `Tag`. Marks on the `_` labels must
    // still land on candidates 1 and 2 in row order.
    let accepted = "\
effect Tag[x] { tag_op(v: x) -> Int }
type A = A
type B = B
type C = C
fn spin() -> Int { while false {}; 1 }
fn ok_fn() -> Int { 1 }
fn emit() {
    let _ = tag_op((A, ok_fn))
    let _ = tag_op((B, ok_fn))
    tag_op((C, spin))
}
total fn run() -> Int ! { Tag[(A, () -> Int)], Tag[(B, total () -> Int)], Tag[(C, () -> Int)] } {
    let g: () -> Int ! { Tag[(A, () -> Int)], Tag[(_, total () -> Int)], Tag[(_, () -> Int)] } = emit
    g()
}
";
    let (_, res_ok) = check_labels_off(accepted);
    assert!(res_ok.is_accepted(), "expected accepted pairing, got {res_ok:?}");

    let objected = "\
effect Tag[x] { tag_op(v: x) -> Int }
type A = A
type B = B
type C = C
fn spin() -> Int { while false {}; 1 }
fn ok_fn() -> Int { 1 }
fn emit() {
    let _ = tag_op((A, ok_fn))
    let _ = tag_op((B, spin))
    tag_op((C, ok_fn))
}
total fn run() -> Int ! { Tag[(A, () -> Int)], Tag[(B, total () -> Int)], Tag[(C, () -> Int)] } {
    let g: () -> Int ! { Tag[(A, () -> Int)], Tag[(_, total () -> Int)], Tag[(_, () -> Int)] } = emit
    g()
}
";
    let (_, res_obj) = check_labels_off(objected);
    assert!(res_obj.unsupported.is_empty(), "unexpected unsupported: {:?}", res_obj.unsupported);
    assert_eq!(owner_names(&res_obj), vec!["run".to_string()]);
}

#[test]
fn written_record_field_order_pays_equal_units() {
    let measure = |row_rev: bool, written_rev: bool| -> u64 {
        let r0 = if row_rev { "{ c: Int, b: Int, a: Int }" } else { "{ a: Int, b: Int, c: Int }" };
        let r1 = if row_rev { "{ c: Int, b: Int, a: Bool }" } else { "{ a: Bool, b: Int, c: Int }" };
        let w0 = if written_rev { "{ c: Int, b: _, a: Int }" } else { "{ a: Int, b: _, c: Int }" };
        let src = format!(
            "effect BoxRec[x] {{ box_op(v: x) -> Int }}\n\
             trait Run[x] {{ fn run(g: () -> Int ! {{ BoxRec[{r0}], BoxRec[{r1}] }}) -> Int }}\n\
             impl Run[Int] {{ fn run(g: () -> Int ! {{ BoxRec[{w0}], BoxRec[{r1}] }}) -> Int {{ 0 }} }}\n"
        );
        let front = driver::load("rec_field_order.ker", &src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "row_rev={row_rev} written_rev={written_rev}: {}", checked.render());
        let (res, run) =
            termination::check_with_units(&checked.resolved, &checked.typed, &checked.sources, true);
        assert!(res.is_accepted(), "row_rev={row_rev} written_rev={written_rev}: {res:?}");
        run.used
    };

    let u_fwd_fwd = measure(false, false);
    let u_fwd_rev = measure(false, true);
    let u_rev_fwd = measure(true, false);
    let u_rev_rev = measure(true, true);
    assert_eq!(
        u_fwd_fwd, u_fwd_rev,
        "written record field order changed units: fwd={u_fwd_fwd}, rev={u_fwd_rev}"
    );
    assert_eq!(
        u_fwd_fwd, u_rev_fwd,
        "row record field order changed units: fwd={u_fwd_fwd}, rev={u_rev_fwd}"
    );
    assert_eq!(
        u_fwd_fwd, u_rev_rev,
        "both record field orders changed units: fwd={u_fwd_fwd}, both_rev={u_rev_rev}"
    );
}

#[test]
fn written_record_mismatch_does_not_copy_wide_fields() {
    fn gen(k: usize, width: usize) -> String {
        let mut src = String::from("effect Tag[x] { tag_op(v: x) -> Int }\n");
        for i in 0..k {
            src.push_str(&format!("type K{i} = K{i}\n"));
        }
        let wide = vec!["Int"; width].join(", ");
        let settled: Vec<String> =
            (0..k).map(|i| format!("Tag[{{ a: K{i}, z: ({wide}) }}]")).collect();
        let written: Vec<String> = (0..k).map(|i| format!("Tag[{{ a: K{i}, z: _ }}]")).collect();
        src.push_str(&format!(
            "trait Run[x] {{\n  fn run(v: x, g: () -> Int ! {{{}}}) -> Int\n}}\n\
             impl Run[Int] {{\n  fn run(v: Int, g: () -> Int ! {{{}}}) -> Int {{ 0 }}\n}}\n",
            settled.join(", "),
            written.join(", "),
        ));
        src
    }

    let measure = |width: usize| -> (u64, u64) {
        let src = gen(64, width);
        let front = driver::load("rec_wide_field.ker", &src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "w={width}: {}", checked.render());
        let (res, run) =
            termination::check_with_units(&checked.resolved, &checked.typed, &checked.sources, true);
        assert!(res.is_accepted(), "w={width}: {res:?}");
        (run.requested, run.type_nodes)
    };

    let (req_narrow, nodes_narrow) = measure(8);
    let (req_wide, nodes_wide) = measure(128);
    let delta_req = req_wide.saturating_sub(req_narrow);
    let delta_nodes = nodes_wide.saturating_sub(nodes_narrow);
    assert!(delta_nodes > 0, "expected typed size to grow with width");
    assert!(
        delta_req <= 800 * delta_nodes,
        "requested bytes rose faster than typed size: narrow=({req_narrow} B, {nodes_narrow} nodes), wide=({req_wide} B, {nodes_wide} nodes), delta_req={delta_req}, delta_nodes={delta_nodes}"
    );
}

#[test]
fn written_row_arg_matching_pays_for_row_walk() {
    fn gen(row_len: usize, uses: usize) -> String {
        let mut src = String::from("effect Wrap[e, x] { wrap_op(f: () -> x ! e) -> x }\n");
        for i in 0..row_len {
            src.push_str(&format!("effect E{i:02} {{ ope{i:02}() -> Int }}\n"));
        }
        let effs: Vec<String> = (0..row_len).map(|i| format!("E{i:02}")).collect();
        let row = effs.join(", ");
        src.push_str(&format!(
            "fn consumer(f: () -> Int ! {{{row}}}) -> Int {{\n\
               let p = fn() {{ wrap_op(f) }}\n"
        ));
        for i in 0..uses {
            src.push_str(&format!("  let g{i}: () -> Int ! {{ Wrap[_, _] }} = p\n"));
        }
        src.push_str("  0\n}\n");
        src
    }

    let measure = |row_len: usize| -> u64 {
        let src = gen(row_len, 16);
        let front = driver::load("written_row_arg.ker", &src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "len={row_len}: {}", checked.render());
        let (res, run) =
            termination::check_with_units(&checked.resolved, &checked.typed, &checked.sources, true);
        assert!(res.is_accepted(), "len={row_len}: {res:?}");
        run.used
    };

    let u_small = measure(4);
    let u_large = measure(44);
    let delta = u_large.saturating_sub(u_small);
    // Each of the 16 annotated bindings matches `WrittenArg::Row` of length
    // `row_len`, paying for resolving the written row and walking the settled
    // row (`2 * row_len`).
    let min_delta = 16 * 2 * (44 - 4);
    assert!(
        delta >= min_delta,
        "expected units to rise with written row-argument length: small={u_small}, large={u_large}, delta={delta}, min={min_delta}"
    );
}

#[test]
fn written_type_matching_requested_bytes_scale_linearly_with_type_size() {
    fn nested_tuple(depth: usize, width: usize, leaf: &str) -> String {
        let tail = vec!["Int"; width - 1].join(", ");
        let mut s = leaf.to_string();
        for _ in 0..depth {
            s = format!("({s}, {tail})");
        }
        s
    }

    let measure = |depth: usize| -> u64 {
        let settled = nested_tuple(depth, 500, "Int");
        let written = nested_tuple(depth, 500, "_");
        let src = format!(
            "effect Tag[x] {{ tag_op(v: x) -> Int }}\n\
             fn producer() -> Int ! {{ Tag[{settled}] }} {{ 0 }}\n\
             fn consumer() -> Int {{\n\
               let g: () -> Int ! {{ Tag[{written}] }} = producer\n\
               0\n\
             }}\n"
        );
        let front = driver::load("written_ty_scale.ker", &src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "depth={depth}: {}", checked.render());
        let (res, run) =
            termination::check_with_units(&checked.resolved, &checked.typed, &checked.sources, true);
        assert!(res.is_accepted(), "depth={depth}: {res:?}");
        run.requested
    };

    let req_n = measure(14);
    let req_4n = measure(56);
    assert!(
        req_4n <= 5 * req_n,
        "requested bytes at 4n exceeded 5x bytes at n: req_n={req_n}, req_4n={req_4n}"
    );
}

#[test]
fn written_record_with_rest_pays_exact_units() {
    let exact_src = "\
effect BoxRec[x] { box_op(v: x) -> Int }
fn go(g: () -> Int ! { BoxRec[{ a: Int | r }] }) -> Int {
    let h: () -> Int ! { BoxRec[{ a: Int | r }] } = g
    0
}
";
    let infer_src = "\
effect BoxRec[x] { box_op(v: x) -> Int }
fn go(g: () -> Int ! { BoxRec[{ a: Int | r }] }) -> Int {
    let h: () -> Int ! { BoxRec[{ a: _ | r }] } = g
    0
}
";

    let measure = |src: &str| -> u64 {
        let front = driver::load("rec_rest_exact.ker", src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "{}", checked.render());
        let (res, run) =
            termination::check_with_units(&checked.resolved, &checked.typed, &checked.sources, true);
        assert!(res.is_accepted(), "{res:?}");
        run.used
    };

    let base_units = measure(exact_src);
    let infer_units = measure(infer_src);
    // Exact breakdown of the `WrittenTy::Record` match with `| r` (`{ a: _ | r }`)
    // against `{ a: Int | r }`:
    //   1 candidate check + 1 record node + 1 row label (`.a`) + 1 row tail read
    //   + 1 written field (`a`) + 1 `a: _` match + 1 `zonk_ty_budgeted(r)` node
    //   + 1 `pay_ty_nodes(rtail)` node = 8 units.
    assert_eq!(
        infer_units - base_units,
        8,
        "unexpected unit delta for written record with rest: base={base_units}, infer={infer_units}"
    );
}

#[test]
fn written_bound_equation_lookup_charges_subject_and_value_comparisons() {
    fn gen(len: usize) -> String {
        let mut src = String::from(
            "type Wrap[a] = Wrap(a)\n\
             trait Base[x] {\n\
               type Item\n\
               total fn base_touch(v: x) -> Int\n\
             }\n\
             trait Sub[x]: Base[x] {\n\
               total fn sub_touch(v: x) -> Int\n\
             }\n\
             impl Base[Wrap[(Int, b)]] {\n\
               type Item = (Int, b)\n\
               total fn base_touch(v: Wrap[(Int, b)]) -> Int { 0 }\n\
             }\n\
             impl Base[Wrap[(String, b)]] {\n\
               type Item = (String, b)\n\
               total fn base_touch(v: Wrap[(String, b)]) -> Int { 0 }\n\
             }\n\
             impl Sub[Wrap[a]] where Base[Wrap[a]] {\n\
               total fn sub_touch(v: Wrap[a]) -> Int { 0 }\n\
             }\n",
        );
        for i in 0..len {
            src.push_str(&format!("effect E{i:02} {{ ope{i:02}() -> Int }}\n"));
        }
        let row: String = (0..len).map(|i| format!("E{i:02}")).collect::<Vec<_>>().join(", ");
        // Missing return type keeps `run` in inferred-scheme mode: `Sub[Wrap[...]]`
        // reduces via the impl to `Base[Wrap[...]]` in `sc.bounds`, so `Sub` is
        // absent from `sc_bound_buckets` while its `Base::Item = ...` equation
        // remains in `sc_eq_buckets`.
        src.push_str(&format!(
            "fn run(x: a)\n\
             where Sub[Wrap[(a, () -> Int ! {{{row}}})], Item = (a, () -> Int ! {{{row}}})]\n\
             {{ 0 }}\n"
        ));
        src
    }

    let measure = |len: usize| -> u64 {
        let src = gen(len);
        let front = driver::load("bound_eq_lookup.ker", &src, &driver::no_loader);
        let checked = driver::check_labels_off(front);
        assert!(checked.ok(), "len={len}: {}", checked.render());
        let (res, run) =
            termination::check_with_units(&checked.resolved, &checked.typed, &checked.sources, true);
        assert!(res.is_accepted(), "len={len}: {res:?}");
        run.used
    };

    let row_work = |len: u64| -> u64 {
        let log = u64::from(u64::BITS - (len.max(2) - 1).leading_zeros());
        3 * len + 2 * len * log + 1
    };

    let u_small = measure(16);
    let u_large = measure(80);
    let per_cmp_delta = row_work(80) - row_work(16);
    let delta = u_large.saturating_sub(u_small);
    // Five row comparisons of length `len`: subject and value in `sc_eq_buckets`,
    // subject in `covered_bounds`, and subject and value in `covered_eqs`.
    assert!(
        delta >= 5 * per_cmp_delta,
        "expected units to rise with all five equation-lookup comparisons: small={u_small}, large={u_large}, delta={delta}, min={}",
        5 * per_cmp_delta
    );
}
