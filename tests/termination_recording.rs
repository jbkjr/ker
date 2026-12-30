//! Tests for the inference-side recording tables and labels-off switch.
//!
//! Exercises `driver`, `ast`, `infer`, and `types` directly without importing
//! `ker::termination`.

use ker::ast::{Block, Expr, ExprKind, ItemKind, NodeId, Stmt};
use ker::driver;
use ker::ids::TraitId;
use ker::infer::{
    HandlerPart, HandlerPlace, LoopKind, LoopOwner, ParamFlow, Typed, WhereKey, WrittenArg,
    WrittenBound, WrittenKey, WrittenTy,
};
use ker::resolve::{DefId, DefKind};
use ker::span::Span;
use ker::types::{Pred, Ty, TyCon, DIVERGE};

fn parse_one(src: &str) -> driver::Frontend {
    driver::load("test.ker", src, &driver::no_loader)
}

fn ty_has_div(ty: &Ty) -> bool {
    let mut found = false;
    ty.walk(&mut |x| {
        if let Ty::RowExt(l, _, _) = x {
            if ker::types::label_base(l).0 == DIVERGE {
                found = true;
            }
        }
    });
    found
}

fn any_diverge_in_typed(t: &Typed) -> bool {
    let z = |ty: &Ty| t.subst.zonk(ty);
    t.schemes.values().any(|s| ty_has_div(&s.ty))
        || t.expr_types.values().any(ty_has_div)
        || t.binder_types.values().any(ty_has_div)
        || t.pat_types.values().any(ty_has_div)
        || t.fn_rows.values().any(ty_has_div)
        || t.insts.values().any(|i| ty_has_div(&i.ty) || i.args.iter().any(ty_has_div))
        || t.extra_inst_args.values().any(|vs| vs.iter().any(|a| ty_has_div(&z(a))))
        || t.local_insts.values().any(|vs| vs.iter().any(|a| ty_has_div(&z(a))))
        || t.method_schemes.values().any(|s| ty_has_div(&s.ty))
        || t.builtin_schemes.iter().any(|s| ty_has_div(&s.ty))
        || t.op_schemes.iter().any(|s| ty_has_div(&s.ty))
        || t.ctor_schemes.iter().any(|s| ty_has_div(&s.ty))
        || t.impl_heads.values().any(|s| ty_has_div(&s.ty))
}

#[test]
fn loop_sites_record_innermost_enclosing_callable() {
    let src = r#"
fn outer() {
    while false {}
    fn inner() {
        while false {}
    }
    let lam = fn() {
        while false {}
    };
    inner();
    lam()
}

fn main() { outer() }
"#;
    let checked = driver::check(parse_one(src));
    assert!(
        !checked.diagnostics.iter().any(|d| d.is_error()),
        "unexpected errors: {:?}",
        checked.diagnostics
    );

    let outer_def = checked
        .resolved
        .defs
        .iter()
        .find(|d| d.name == "outer" && !checked.resolved.modules[d.module].is_std())
        .expect("outer def")
        .id;
    let outer_fn = checked.resolved.fn_decl(outer_def).expect("outer FnDecl");

    let mut local_fn_id = None;
    let mut lambda_id = None;
    for stmt in &outer_fn.body.stmts {
        match stmt {
            Stmt::Fn(f) if f.name == "inner" => local_fn_id = Some(f.id),
            Stmt::Let { value, .. } if matches!(value.kind, ExprKind::Lambda(..)) => {
                lambda_id = Some(value.id);
            }
            _ => {}
        }
    }
    let local_fn_id = local_fn_id.expect("local fn inner");
    let lambda_id = lambda_id.expect("lambda expr");

    let while_owners: Vec<Option<LoopOwner>> = checked
        .typed
        .loop_sites
        .iter()
        .filter(|s| s.kind == LoopKind::While)
        .map(|s| s.owner)
        .collect();

    assert!(
        while_owners.contains(&Some(LoopOwner::Def(outer_def))),
        "expected Def(outer) owner in {:?}",
        while_owners
    );
    assert!(
        while_owners.contains(&Some(LoopOwner::LocalFn(local_fn_id))),
        "expected LocalFn(inner) owner in {:?}",
        while_owners
    );
    assert!(
        while_owners.contains(&Some(LoopOwner::Lambda(lambda_id))),
        "expected Lambda owner in {:?}",
        while_owners
    );
}

fn user_def(checked: &driver::Checked, name: &str) -> DefId {
    checked
        .resolved
        .defs
        .iter()
        .find(|d| d.name == name && !checked.resolved.modules[d.module].is_std())
        .unwrap_or_else(|| panic!("missing user def `{name}`"))
        .id
}

fn entry_site_owner(checked: &driver::Checked, span: Span) -> Option<LoopOwner> {
    let matches: Vec<_> = checked
        .typed
        .loop_sites
        .iter()
        .filter(|s| s.source == checked.entry && span.start <= s.span.start && s.span.end <= span.end)
        .collect();
    assert_eq!(matches.len(), 1, "expected one loop site in {span:?}, got {matches:?}");
    matches[0].owner
}

fn first_assert_expr(b: &Block) -> &Expr {
    for stmt in &b.stmts {
        if let Stmt::Expr(e) = stmt {
            if let ExprKind::Assert(inner) = &e.kind {
                return inner;
            }
        }
    }
    if let Some(e) = &b.tail {
        if let ExprKind::Assert(inner) = &e.kind {
            return inner;
        }
    }
    panic!("expected an `assert` expression in block")
}

#[test]
fn loop_sites_in_contract_clauses_record_check_owner() {
    let src = r#"
type Neg = Neg((Neg) -> Bool)

fn top(x: Neg) -> Neg
    requires match x { Neg(_) => true }
    ensures match result { Neg(_) => true }
{
    fn helper(n: Int) -> Int
        spec requires { while false {}; n >= 0 }
    {
        n
    }
    let _ = helper(0);
    x
}

trait Check[a] {
    fn check_it(x: a) -> a
}

impl Check[Neg] {
    fn check_it(x: Neg) -> Neg
        ensures match result { Neg(_) => true }
    {
        x
    }
}
"#;
    let ordinary = driver::check(parse_one(src));
    assert!(
        ordinary.diagnostics.iter().any(|d| d.code == "E_IMPURE_CONTRACT"),
        "expected loop-labeled check to refuse diverging contract clauses: {:?}",
        ordinary.diagnostics
    );

    let off = driver::check_labels_off(parse_one(src));
    assert!(
        !off.diagnostics.iter().any(|d| d.is_error()),
        "unexpected errors without loop labels: {:?}",
        off.diagnostics
    );

    let top_fn = off.resolved.fn_decl(user_def(&off, "top")).expect("top FnDecl");
    let req_expr = &top_fn.contracts[0].expr;
    let ens_expr = &top_fn.contracts[1].expr;
    assert_ne!(req_expr.id, ens_expr.id);

    let local_fn = top_fn
        .body
        .stmts
        .iter()
        .find_map(|s| match s {
            Stmt::Fn(f) if f.name == "helper" => Some(f),
            _ => None,
        })
        .expect("local fn helper");
    let local_req_expr = &local_fn.contracts[0].expr;

    let impl_def = off
        .resolved
        .defs
        .iter()
        .find(|d| d.kind == DefKind::ImplMethod && d.name.ends_with(".check_it") && !off.resolved.modules[d.module].is_std())
        .expect("impl method check_it")
        .id;
    let impl_ens_expr = &off.resolved.fn_decl(impl_def).expect("impl FnDecl").contracts[0].expr;

    assert_eq!(entry_site_owner(&off, req_expr.span), Some(LoopOwner::Check(req_expr.id)));
    assert_eq!(entry_site_owner(&off, ens_expr.span), Some(LoopOwner::Check(ens_expr.id)));
    assert_eq!(entry_site_owner(&off, local_req_expr.span), Some(LoopOwner::Check(local_req_expr.id)));
    assert_eq!(entry_site_owner(&off, impl_ens_expr.span), Some(LoopOwner::Check(impl_ens_expr.id)));
}

#[test]
fn loop_sites_in_asserts_record_check_owner() {
    let src = r#"
effect Ask { ask() -> Int }

fn in_fn() {
    assert { while false {}; true }
}

fn in_lambda() {
    let f = fn() {
        assert { while false {}; true }
    };
    f()
}

fn in_handler() -> Int {
    handle { ask() } {
        ask() => {
            assert { while false {}; true };
            resume(1)
        }
    }
}

test "in test" {
    assert { while false {}; true }
}
"#;
    let ordinary = driver::check(parse_one(src));
    assert!(
        ordinary.diagnostics.iter().any(|d| d.code == "E_IMPURE_CONTRACT"),
        "expected loop-labeled check to refuse diverging assertions: {:?}",
        ordinary.diagnostics
    );

    let off = driver::check_labels_off(parse_one(src));
    assert!(
        !off.diagnostics.iter().any(|d| d.is_error()),
        "unexpected errors without loop labels: {:?}",
        off.diagnostics
    );

    let fn_assert = first_assert_expr(&off.resolved.fn_decl(user_def(&off, "in_fn")).expect("in_fn").body);

    let lam_assert = off
        .resolved
        .fn_decl(user_def(&off, "in_lambda"))
        .expect("in_lambda")
        .body
        .stmts
        .iter()
        .find_map(|s| match s {
            Stmt::Let { value, .. } => match &value.kind {
                ExprKind::Lambda(_, body) => Some(first_assert_expr(body)),
                _ => None,
            },
            _ => None,
        })
        .expect("assert inside lambda");

    let handler_tail = off
        .resolved
        .fn_decl(user_def(&off, "in_handler"))
        .expect("in_handler")
        .body
        .tail
        .as_ref()
        .expect("handle expr");
    let ExprKind::Handle(_, handler) = &handler_tail.kind else {
        panic!("expected handle expression");
    };
    let ExprKind::Block(clause_body) = &handler.clauses[0].body.kind else {
        panic!("expected block in handler clause");
    };
    let handler_assert = first_assert_expr(clause_body);

    let test_def = off
        .resolved
        .defs
        .iter()
        .find(|d| d.kind == DefKind::Test && !off.resolved.modules[d.module].is_std())
        .expect("test def")
        .id;
    let ItemKind::Test(test_decl) = &off.resolved.item(test_def).kind else {
        panic!("expected test item");
    };
    let test_assert = first_assert_expr(&test_decl.body);

    for expr in [fn_assert, lam_assert, handler_assert, test_assert] {
        assert_eq!(entry_site_owner(&off, expr.span), Some(LoopOwner::Check(expr.id)));
    }
}

#[test]
fn loop_sites_in_type_invariants_record_check_owner() {
    let src = r#"
type Neg = Neg((Neg) -> Bool)

struct Hold { n: Neg }
    invariant match n { Neg(_) => true }
    spec invariant { while false {}; true }
"#;
    let ordinary = driver::check(parse_one(src));
    assert!(
        ordinary.diagnostics.iter().any(|d| d.code == "E_IMPURE_CONTRACT"),
        "expected loop-labeled check to refuse diverging invariants: {:?}",
        ordinary.diagnostics
    );

    let off = driver::check_labels_off(parse_one(src));
    assert!(
        !off.diagnostics.iter().any(|d| d.is_error()),
        "unexpected errors without loop labels: {:?}",
        off.diagnostics
    );

    let hold_def = user_def(&off, "Hold");
    let ItemKind::Struct(st) = &off.resolved.item(hold_def).kind else {
        panic!("expected struct Hold");
    };
    assert_eq!(st.invariants.len(), 2);
    let inv0 = &st.invariants[0].expr;
    let inv1 = &st.invariants[1].expr;
    assert_ne!(inv0.id, inv1.id);

    let owner0 = entry_site_owner(&off, inv0.span);
    let owner1 = entry_site_owner(&off, inv1.span);
    assert_eq!(owner0, Some(LoopOwner::Check(inv0.id)));
    assert_eq!(owner1, Some(LoopOwner::Check(inv1.id)));
}

#[test]
fn loop_sites_nest_checks_and_callables_on_owner_stack() {
    let src = r#"
fn go() {
    while false {}
    assert {
        let _ = fn() {
            while false {}
        };
        true
    };
    while false {}
    let outer = fn() {
        assert {
            while false {};
            true
        }
    };
    outer()
}
"#;
    let ordinary = driver::check(parse_one(src));
    assert!(
        ordinary.diagnostics.iter().any(|d| d.code == "E_IMPURE_CONTRACT"),
        "expected loop-labeled check to refuse diverging assertion inside lambda: {:?}",
        ordinary.diagnostics
    );

    let off = driver::check_labels_off(parse_one(src));
    assert!(
        !off.diagnostics.iter().any(|d| d.is_error()),
        "unexpected errors without loop labels: {:?}",
        off.diagnostics
    );

    let go_def = user_def(&off, "go");
    let stmts = &off.resolved.fn_decl(go_def).expect("go FnDecl").body.stmts;

    let Stmt::Expr(before_while) = &stmts[0] else { panic!("expected first while") };
    let Stmt::Expr(first_assert) = &stmts[1] else { panic!("expected first assert") };
    let ExprKind::Assert(first_assert_inner) = &first_assert.kind else { panic!("expected Assert") };
    let ExprKind::Block(first_assert_block) = &first_assert_inner.kind else { panic!("expected Block in assert") };
    let Stmt::Let { value: inner_lam, .. } = &first_assert_block.stmts[0] else { panic!("expected lambda in assert") };
    let Stmt::Expr(after_while) = &stmts[2] else { panic!("expected while after assert") };
    let Stmt::Let { value: outer_lam, .. } = &stmts[3] else { panic!("expected outer lambda") };
    let ExprKind::Lambda(_, outer_body) = &outer_lam.kind else { panic!("expected Lambda") };
    let nested_assert = first_assert_expr(outer_body);

    assert_eq!(entry_site_owner(&off, before_while.span), Some(LoopOwner::Def(go_def)));
    assert_eq!(entry_site_owner(&off, inner_lam.span), Some(LoopOwner::Lambda(inner_lam.id)));
    assert_eq!(entry_site_owner(&off, after_while.span), Some(LoopOwner::Def(go_def)));
    assert_eq!(entry_site_owner(&off, nested_assert.span), Some(LoopOwner::Check(nested_assert.id)));

    // When the check itself does not loop, the program is accepted with the loop
    // labels and without, and both runs record these owners.
    let accepted_src = r#"
fn both_ways() {
    while false {}
    assert {
        let _ = fn() {
            while false {}
        };
        true
    };
    while false {}
}
"#;
    let ord_ok = driver::check(parse_one(accepted_src));
    let off_ok = driver::check_labels_off(parse_one(accepted_src));
    for checked in [&ord_ok, &off_ok] {
        assert!(
            !checked.diagnostics.iter().any(|d| d.is_error()),
            "unexpected errors: {:?}",
            checked.diagnostics
        );
        let def = user_def(checked, "both_ways");
        let body = &checked.resolved.fn_decl(def).expect("both_ways FnDecl").body;
        let Stmt::Expr(before) = &body.stmts[0] else { panic!("expected before while") };
        let Stmt::Expr(assert_stmt) = &body.stmts[1] else { panic!("expected assert") };
        let ExprKind::Assert(assert_inner) = &assert_stmt.kind else { panic!("expected Assert") };
        let ExprKind::Block(assert_block) = &assert_inner.kind else { panic!("expected Block") };
        let Stmt::Let { value: inner_lam, .. } = &assert_block.stmts[0] else { panic!("expected inner lambda") };
        let after = body.tail.as_ref().expect("expected after while");

        let owners = [
            entry_site_owner(checked, before.span),
            entry_site_owner(checked, inner_lam.span),
            entry_site_owner(checked, after.span),
        ];
        assert_eq!(owners, [Some(LoopOwner::Def(def)), Some(LoopOwner::Lambda(inner_lam.id)), Some(LoopOwner::Def(def))]);
    }
}

#[test]
fn loop_sites_record_enclosing_handle_part() {
    let src = r#"
effect Ask { ctl ask() -> Int }
fn go() -> Int {
    handle {
        while false {}
        let k = fn() { while false {}; 1 };
        ask()
    } state s = { while false {}; 0 } {
        return(x) => { while false {}; x },
        ask() => { while false {}; 1 },
        finally => { while false {}; () }
    }
}
"#;
    for checked in [driver::check(parse_one(src)), driver::check_labels_off(parse_one(src))] {
        assert!(
            !checked.diagnostics.iter().any(|d| d.is_error()),
            "unexpected errors: {:?}",
            checked.diagnostics
        );
        let go_def = user_def(&checked, "go");
        let go_fn = checked.resolved.fn_decl(go_def).expect("go FnDecl");
        let handle_expr = go_fn.body.tail.as_ref().expect("handle expr");
        let ExprKind::Handle(body_expr, handler) = &handle_expr.kind else {
            panic!("expected handle expression");
        };
        let ExprKind::Block(body_block) = &body_expr.kind else {
            panic!("expected block body");
        };
        let Stmt::Let { value: lam_expr, .. } = &body_block.stmts[1] else {
            panic!("expected lambda let");
        };
        let ask_op = checked.resolved.clause_op[&handler.clauses[0].resume_id];

        let mut sites: Vec<_> = checked
            .typed
            .loop_sites
            .iter()
            .filter(|s| s.source == checked.entry)
            .map(|s| (checked.sources.get(s.source).line_col(s.span.start).line, s.owner, s.part))
            .collect();
        sites.sort_by_key(|&(line, _, _)| line);

        let place = |part| Some(HandlerPlace { handle: handle_expr.id, part });
        let expected = vec![
            (Some(LoopOwner::Def(go_def)), place(HandlerPart::Body)),
            (Some(LoopOwner::Lambda(lam_expr.id)), None),
            (Some(LoopOwner::Def(go_def)), None),
            (Some(LoopOwner::Def(go_def)), place(HandlerPart::Return)),
            (Some(LoopOwner::Def(go_def)), place(HandlerPart::Clause(ask_op))),
            (Some(LoopOwner::Def(go_def)), place(HandlerPart::Finally)),
        ];
        let actual: Vec<_> = sites.into_iter().map(|(_, o, p)| (o, p)).collect();
        assert_eq!(actual, expected);
    }
}

#[test]
fn nested_handle_records_enclosing_part_in_handler_info() {
    let src = r#"
effect Outer { ctl outer_op() -> Int }
effect Inner { ctl inner_op() -> Int }
fn go() -> Int {
    handle {
        handle {
            while false {}
            inner_op() + outer_op()
        } { inner_op() => resume(1) }
    } { outer_op() => resume(1) }
}
"#;
    for checked in [driver::check(parse_one(src)), driver::check_labels_off(parse_one(src))] {
        assert!(
            !checked.diagnostics.iter().any(|d| d.is_error()),
            "unexpected errors: {:?}",
            checked.diagnostics
        );
        let go_def = user_def(&checked, "go");
        let outer = checked.resolved.fn_decl(go_def).expect("go FnDecl").body.tail.as_ref().expect("outer handle");
        let ExprKind::Handle(outer_body, _) = &outer.kind else { panic!("expected outer handle") };
        let ExprKind::Block(outer_block) = &outer_body.kind else { panic!("expected outer block") };
        let inner = outer_block.tail.as_ref().expect("inner handle");

        let sites: Vec<_> = checked
            .typed
            .loop_sites
            .iter()
            .filter(|s| s.source == checked.entry && s.kind == LoopKind::While)
            .collect();
        assert_eq!(sites.len(), 1);
        assert_eq!(sites[0].part, Some(HandlerPlace { handle: inner.id, part: HandlerPart::Body }));
        assert_eq!(
            checked.typed.handlers[&inner.id].within,
            Some(HandlerPlace { handle: outer.id, part: HandlerPart::Body })
        );
        assert_eq!(checked.typed.handlers[&outer.id].within, None);
    }
}

#[test]
fn recursion_sites_record_handle_part_when_inside_handle() {
    let with_trait = r#"
effect Ask { ctl ask() -> Int }
trait Run[a] { total fn run(x: a) -> Int }
impl Run[Int] { fn run(x) { f(x + 1) } }
fn f(n: Int) -> Int {
    handle { ask() + run(n) } {
        ask() => { total fn t() -> Int { resume(1) }; t() }
    }
}
"#;
    let ordinary = driver::check(parse_one(with_trait));
    assert!(
        ordinary.diagnostics.iter().any(|d| d.is_error()),
        "expected loop-labeled check to refuse trait impl calling recursive fn: {:?}",
        ordinary.diagnostics
    );
    let off = driver::check_labels_off(parse_one(with_trait));
    assert!(!off.diagnostics.iter().any(|d| d.is_error()), "{:?}", off.diagnostics);
    let f_def = user_def(&off, "f");
    let handle_expr = off.resolved.fn_decl(f_def).expect("f FnDecl").body.tail.as_ref().expect("handle");
    let rec_sites: Vec<_> = off
        .typed
        .loop_sites
        .iter()
        .filter(|s| s.owner == Some(LoopOwner::Def(f_def)) && s.kind == LoopKind::Recursion)
        .collect();
    assert_eq!(rec_sites.len(), 1);
    assert_eq!(
        rec_sites[0].part,
        Some(HandlerPlace { handle: handle_expr.id, part: HandlerPart::Body })
    );

    let in_clause = r#"
effect Ask { ctl ask() -> Int }
fn f(n: Int) -> Int {
    handle { ask() } {
        ask() => if n <= 0 { 0 } else { f(n - 1) }
    }
}
"#;
    for checked in [driver::check(parse_one(in_clause)), driver::check_labels_off(parse_one(in_clause))] {
        assert!(!checked.diagnostics.iter().any(|d| d.is_error()), "{:?}", checked.diagnostics);
        let f_def = user_def(&checked, "f");
        let handle_expr = checked.resolved.fn_decl(f_def).expect("f FnDecl").body.tail.as_ref().expect("handle");
        let ExprKind::Handle(_, handler) = &handle_expr.kind else { panic!("expected handle") };
        let ask_op = checked.resolved.clause_op[&handler.clauses[0].resume_id];
        let rec_sites: Vec<_> = checked
            .typed
            .loop_sites
            .iter()
            .filter(|s| s.owner == Some(LoopOwner::Def(f_def)) && s.kind == LoopKind::Recursion)
            .collect();
        assert_eq!(rec_sites.len(), 1);
        assert_eq!(
            rec_sites[0].part,
            Some(HandlerPlace { handle: handle_expr.id, part: HandlerPart::Clause(ask_op) })
        );
    }

    let beside_handle = r#"
effect Ask { ctl ask() -> Int }
fn f(n: Int) -> Int {
    let x = handle { ask() } { ask() => resume(1) }
    if n <= 0 { x } else { x + f(n - 1) }
}
"#;
    for checked in [driver::check(parse_one(beside_handle)), driver::check_labels_off(parse_one(beside_handle))] {
        assert!(!checked.diagnostics.iter().any(|d| d.is_error()), "{:?}", checked.diagnostics);
        let f_def = user_def(&checked, "f");
        let rec_sites: Vec<_> = checked
            .typed
            .loop_sites
            .iter()
            .filter(|s| s.owner == Some(LoopOwner::Def(f_def)) && s.kind == LoopKind::Recursion)
            .collect();
        assert_eq!(rec_sites.len(), 1);
        assert_eq!(rec_sites[0].part, None);
    }
}

#[test]
fn self_ref_effect_loop_site_records_whole_handle_part() {
    let src = r#"
effect Src { ctl src() -> (() -> Int ! Src) }
fn f() -> Int { handle { 1 } { src() => resume(fn() { 1 }) } }
"#;
    for checked in [driver::check(parse_one(src)), driver::check_labels_off(parse_one(src))] {
        assert!(
            !checked.diagnostics.iter().any(|d| d.is_error()),
            "unexpected errors: {:?}",
            checked.diagnostics
        );
        let f_def = user_def(&checked, "f");
        let handle_expr = checked.resolved.fn_decl(f_def).expect("f FnDecl").body.tail.as_ref().expect("handle");
        let sites: Vec<_> = checked
            .typed
            .loop_sites
            .iter()
            .filter(|s| s.source == checked.entry && s.kind == LoopKind::SelfRefEffect)
            .collect();
        assert_eq!(sites.len(), 1);
        assert_eq!(
            sites[0].part,
            Some(HandlerPlace { handle: handle_expr.id, part: HandlerPart::Whole })
        );
    }
}

#[test]
fn handler_clauses_record_operation_own_type_variables() {
    let src = r#"
effect Q[p] { multi run(f: () -> b, g: () -> c, w: p) -> b, ctl stop(n: Int) -> Int }
fn go() -> Int { handle { stop(1) } { run(f, g, w) => resume(f()), stop(n) => 2 } }
"#;
    for checked in [driver::check(parse_one(src)), driver::check_labels_off(parse_one(src))] {
        assert!(
            !checked.diagnostics.iter().any(|d| d.is_error()),
            "unexpected errors: {:?}",
            checked.diagnostics
        );
        let go_def = user_def(&checked, "go");
        let handle_expr = checked
            .resolved
            .fn_decl(go_def)
            .expect("go FnDecl")
            .body
            .tail
            .as_ref()
            .expect("handle");
        let ExprKind::Handle(_, handler) = &handle_expr.kind else {
            panic!("expected handle");
        };
        let run_clause = &handler.clauses[0];
        let stop_clause = &handler.clauses[1];

        let run_vars = checked
            .typed
            .clause_op_vars
            .get(&run_clause.resume_id)
            .expect("clause_op_vars entry for run");
        let ret_of_pat = |pat_id| match checked.typed.pat_types.get(&pat_id) {
            Some(Ty::Fn(_, ret, _)) => (**ret).clone(),
            other => panic!("expected Fn pat type, got {other:?}"),
        };
        let f_ret = ret_of_pat(run_clause.params[0].id);
        let g_ret = ret_of_pat(run_clause.params[1].id);
        assert!(matches!(f_ret, Ty::Rigid(_)), "expected rigid var, got {f_ret:?}");
        assert!(matches!(g_ret, Ty::Rigid(_)), "expected rigid var, got {g_ret:?}");
        assert_ne!(f_ret, g_ret);
        assert_eq!(run_vars, &[f_ret, g_ret]);

        let stop_vars = checked
            .typed
            .clause_op_vars
            .get(&stop_clause.resume_id)
            .expect("clause_op_vars entry for stop");
        assert!(stop_vars.is_empty(), "expected empty vars for stop, got {stop_vars:?}");
    }
}

#[test]
fn row_coercions_record_their_effect() {
    let src = r#"
effect Ask { ask() -> Int }
effect Tag[a] { tag(x: a) -> Int }
fn lift(body: () -> Int ! e) -> Int ! e {
    handle { body() } { ask() => resume(1) }
}
fn reorder(f: () -> Int ! {Tag[Int], Tag[String]}) -> Int ! {Tag[String], Tag[Int]} {
    f()
}
"#;
    for checked in [driver::check(parse_one(src)), driver::check_labels_off(parse_one(src))] {
        assert!(
            !checked.diagnostics.iter().any(|d| d.is_error()),
            "unexpected errors: {:?}",
            checked.diagnostics
        );
        let entry_scope = &checked.resolved.scopes[checked.resolved.entry_module()];
        let ask_eff = entry_scope.effects["Ask"];
        let tag_eff = entry_scope.effects["Tag"];

        let lift_def = user_def(&checked, "lift");
        let lift_handle = checked
            .resolved
            .fn_decl(lift_def)
            .expect("lift FnDecl")
            .body
            .tail
            .as_ref()
            .expect("handle");
        let ExprKind::Handle(lift_body, _) = &lift_handle.kind else { panic!("expected handle") };
        let ExprKind::Block(lift_block) = &lift_body.kind else { panic!("expected block") };
        let body_call = lift_block.tail.as_ref().expect("body() call");

        let reorder_def = user_def(&checked, "reorder");
        let f_call = checked
            .resolved
            .fn_decl(reorder_def)
            .expect("reorder FnDecl")
            .body
            .tail
            .as_ref()
            .expect("f() call");

        let lift_coercions = checked.typed.coercions.get(&body_call.id).expect("coercions on body()");
        assert_eq!(lift_coercions.len(), 1);
        assert_eq!(lift_coercions[0].effect, ask_eff);

        let reorder_coercions = checked.typed.coercions.get(&f_call.id).expect("coercions on f()");
        assert_eq!(reorder_coercions.len(), 1);
        assert_eq!(reorder_coercions[0].effect, tag_eff);

        for entry in checked.typed.coercions.values().flatten() {
            for label in entry.amb.iter().chain(entry.callee.iter().map(|(l, _)| l)) {
                assert_eq!(entry.effect, label.effect);
            }
        }
    }
}

#[test]
fn default_param_written_type_keeps_owners_type_variable() {
    let src = r#"
fn keep(items: Array[t] = []) -> Array[t] {
    items
}

fn main() -> Array[Int] {
    keep()
}
"#;
    let checked = driver::check(parse_one(src));
    assert!(
        !checked.diagnostics.iter().any(|d| d.is_error()),
        "unexpected errors: {:?}",
        checked.diagnostics
    );

    let keep_def = checked
        .resolved
        .defs
        .iter()
        .find(|d| d.name == "keep" && !checked.resolved.modules[d.module].is_std())
        .expect("keep def")
        .id;
    let keep_fn = checked.resolved.fn_decl(keep_def).expect("keep FnDecl");
    let param = &keep_fn.params[0];

    let owner_var = checked
        .typed
        .generic_vars
        .get(&keep_def)
        .and_then(|vs| vs.first())
        .map(|ty| checked.typed.subst.zonk(ty))
        .expect("keep generic var");

    let param_written = checked
        .typed
        .written_types
        .get(&WrittenKey::Param(param.id))
        .expect("written type for keep's parameter");
    let ret_written = checked
        .typed
        .written_types
        .get(&WrittenKey::FnRet(keep_fn.id))
        .expect("written type for keep's return");

    let extract_elem_var = |wt: &WrittenTy| -> Ty {
        match wt {
            WrittenTy::Con(TyCon::Array, args) => match args.first() {
                Some(WrittenArg::Ty(WrittenTy::Var(t))) => t.clone(),
                other => panic!("expected WrittenTy::Var inside Array, got {other:?}"),
            },
            other => panic!("expected Array WrittenTy, got {other:?}"),
        }
    };

    assert_eq!(extract_elem_var(param_written), owner_var);
    assert_eq!(extract_elem_var(ret_written), owner_var);

    // Also confirm the generated default helper recorded its own distinct key
    // with its own type variable.
    let helper_def = checked
        .resolved
        .defs
        .iter()
        .find(|d| {
            d.name.starts_with(ker::resolve::DEFAULT_PREFIX)
                && d.name.contains("keep")
                && !checked.resolved.modules[d.module].is_std()
        })
        .expect("generated default helper")
        .id;
    let ItemKind::Fn(helper_fn) = &checked.resolved.item(helper_def).kind else {
        panic!("expected Fn item for default helper");
    };
    let helper_ret = checked
        .typed
        .written_types
        .get(&WrittenKey::FnRet(helper_fn.id))
        .expect("written return type for default helper");
    assert_ne!(extract_elem_var(helper_ret), owner_var);
}

#[test]
fn written_total_with_diverge_is_refused_with_labels_off_too() {
    // `total` and `Diverge` written on one function type or trait method:
    // in declarations that no function uses, and in a signature.
    let refused = [
        "alias F = total () -> Int ! {Diverge}\nfn main() -> Int { 0 }\n",
        "alias D = {Diverge}\nalias F = total () -> Int ! {D}\nfn main() -> Int { 0 }\n",
        "type T = T(total () -> Int ! {Diverge})\nfn main() -> Int { 0 }\n",
        "type T = A(Int) | B(total () -> Int ! {Diverge})\nfn main() -> Int { 0 }\n",
        "struct S { f: total () -> Int ! {Diverge} }\nfn main() -> Int { 0 }\n",
        "type B[a] = B(a)\ntype W = W(B[total () -> Int ! {Diverge}])\nfn main() -> Int { 0 }\n",
        "cap effect Ask { ask(k: total () -> Int ! {Diverge}) -> Int }\nfn main() -> Int { 0 }\n",
        "trait Run[a] { total fn run(x: a) -> Int ! {Diverge} }\nfn main() -> Int { 0 }\n",
        "fn h(k: total () -> Int ! {Diverge}) -> Int { 0 }\nfn main() -> Int { 0 }\n",
        "fn h(k: total () -> Int ! {Diverge | e}) -> Int { 0 }\nfn main() -> Int { 0 }\n",
    ];
    for src in refused {
        for (mode, checked) in [
            ("ordinary", driver::check(parse_one(src))),
            ("labels off", driver::check_labels_off(parse_one(src))),
        ] {
            let not_total = checked.diagnostics.iter().filter(|d| d.code == "E_NOT_TOTAL").count();
            assert_eq!(not_total, 1, "{mode} check of:\n{src}{:?}", checked.diagnostics);
        }
    }

    // Each written alone, the two stand.
    let accepted = "alias F = total () -> Int\ntype T = T(total () -> Int, () -> Int ! {Diverge})\ntrait Run[a] { total fn run(x: a) -> Int }\nfn main() -> Int { 0 }\n";
    for checked in [driver::check(parse_one(accepted)), driver::check_labels_off(parse_one(accepted))] {
        assert!(!checked.diagnostics.iter().any(|d| d.is_error()), "{:?}", checked.diagnostics);
    }
}

#[test]
fn labels_off_omits_diverge_and_leaves_ordinary_check_unchanged() {
    let src = r#"
total fn spin() -> Int {
    while false {}
    0
}

fn main() -> Int { spin() }
"#;
    let ordinary = driver::check(parse_one(src));
    assert!(
        ordinary.diagnostics.iter().any(|d| d.is_error()),
        "ordinary check should refuse a while loop in a total fn"
    );

    let off = driver::check_labels_off(parse_one(src));
    assert!(
        !off.diagnostics.iter().any(|d| d.is_error()),
        "labels-off check should not report divergence errors: {:?}",
        off.diagnostics
    );
    assert!(
        !any_diverge_in_typed(&off.typed),
        "labels-off check left a Diverge label in Typed"
    );
    assert!(
        off.typed.loop_sites.iter().any(|s| s.kind == LoopKind::While),
        "labels-off check must still record the while loop site"
    );
}

#[test]
fn param_flow_records_type_parameter_directions() {
    let src = r#"
type Box[a] = Box(a)
type Sink[a] = Sink((a) -> Int)
type Both[a] = Both(a, (a) -> Int)
type K[a] = K(((a) -> Int) -> Int)
type Tag[a] = Tag(Int)
type Chain[a] = End | Link(Chain[a])
type GiveChain[a] = GiveChain(a, Chain[a])
struct Hold[a] { cell: Shared[a] }
effect Eff[a] { op(x: a) -> Int }
type RowArg[a] = RowArg(() -> Int ! {Eff[a]})
type L[a] = Nil | Cons(a, L[a])
type A[a] = MkA(B[a]) | StopA
type B[a] = MkB(A[a], (a) -> Int)
"#;
    let checked = driver::check(parse_one(src));
    assert!(
        !checked.diagnostics.iter().any(|d| d.is_error()),
        "unexpected errors: {:?}",
        checked.diagnostics
    );

    let flow_of = |name: &str, std_only: bool| -> &[ParamFlow] {
        let ti = checked
            .resolved
            .types
            .iter()
            .find(|t| t.name == name && checked.resolved.modules[t.module].is_std() == std_only)
            .unwrap_or_else(|| panic!("missing type {name} (std={std_only})"));
        &checked.typed.param_flow[ti.id.index()]
    };

    let gives = ParamFlow { gives: true, takes: false };
    let takes = ParamFlow { gives: false, takes: true };
    let both = ParamFlow { gives: true, takes: true };

    assert_eq!(flow_of("Box", false), &[gives]);
    assert_eq!(flow_of("Sink", false), &[takes]);
    assert_eq!(flow_of("Both", false), &[both]);
    assert_eq!(flow_of("K", false), &[gives]);
    assert_eq!(flow_of("Tag", false), &[both]);
    assert_eq!(flow_of("Chain", false), &[both]);
    assert_eq!(flow_of("GiveChain", false), &[both]);
    assert_eq!(flow_of("Hold", false), &[both]);
    assert_eq!(flow_of("RowArg", false), &[both]);
    assert_eq!(flow_of("L", false), &[gives]);
    assert_eq!(flow_of("A", false), &[takes]);
    assert_eq!(flow_of("B", false), &[takes]);
    assert_eq!(flow_of("Dict", true), &[gives, gives]);
    assert_eq!(flow_of("Shared", true), &[both]);
}

/// The binder of the local `fn` called `name`, a statement of the program's
/// function `go`.
fn local_fn_binder(checked: &driver::Checked, name: &str) -> NodeId {
    let r = &checked.resolved;
    let go = r
        .defs
        .iter()
        .find(|d| d.name == "go" && !r.modules[d.module].is_std())
        .expect("the program has `go`")
        .id;
    let body = &r.fn_decl(go).expect("`go` is a function").body;
    body.stmts
        .iter()
        .find_map(|s| match s {
            Stmt::Fn(f) if f.name == name => Some(f.id),
            _ => None,
        })
        .unwrap_or_else(|| panic!("`go` has a local `fn` called `{name}`"))
}

#[test]
fn a_generalized_local_fn_records_its_scheme_with_or_without_loop_labels() {
    // `at` infers its bound, `size` writes one, `pair` needs none, and the type
    // of `add` has no variable of its own.
    let src = r#"
fn go(n: Int) -> Int {
    total fn at(xs, k) { if has(xs, k) { Some(index(xs, k)) } else { None } }
    total fn size(xs: c) -> Int where Len[c] { len(xs) }
    total fn pair(x) { (x, x) }
    total fn add(m: Int) -> Int { n + m }
    match at([1], 0) { Some(x) => x + size([x]) + add(1) + pair(1).0, None => 0 }
}
"#;
    let ordinary = driver::check(parse_one(src));
    let off = driver::check_labels_off(parse_one(src));
    for checked in [&ordinary, &off] {
        assert!(
            !checked.diagnostics.iter().any(|d| d.is_error()),
            "unexpected errors: {:?}",
            checked.diagnostics
        );
        let (r, t) = (&checked.resolved, &checked.typed);
        let index = r.trait_named("Index").expect("the library has `Index`");
        let len = r.trait_named("Len").expect("the library has `Len`");

        let at = &t.local_fn_schemes[&local_fn_binder(checked, "at")];
        let Ty::Fn(params, ret, _) = &at.ty else { panic!("expected a function, got {:?}", at.ty) };
        let Ty::Con(TyCon::Adt(_), found) = &**ret else { panic!("expected an `Option`, got {ret:?}") };
        assert_eq!(at.bounds, [(index, params[0].clone())]);
        for (name, ty) in [("Key", &params[1]), ("Val", &found[0])] {
            let eq = Pred::AssocEq(index, params[0].clone(), name.to_string(), ty.clone());
            assert!(at.preds.contains(&eq), "expected {eq:?} in {:?}", at.preds);
        }

        let size = &t.local_fn_schemes[&local_fn_binder(checked, "size")];
        assert_eq!(size.bounds, [(len, Ty::Gen(0))]);

        let pair = &t.local_fn_schemes[&local_fn_binder(checked, "pair")];
        assert!(pair.bounds.is_empty() && pair.preds.is_empty(), "{pair:?}");

        assert!(!t.local_fn_schemes.contains_key(&local_fn_binder(checked, "add")));
        for (binder, scheme) in &t.local_fn_schemes {
            assert_eq!(scheme.kinds.len(), t.local_schemes[binder].len());
        }
        assert_eq!(t.local_fn_schemes.len(), t.local_schemes.len());
    }
    for name in ["at", "size", "pair"] {
        assert_eq!(
            ordinary.typed.local_fn_schemes[&local_fn_binder(&ordinary, name)],
            off.typed.local_fn_schemes[&local_fn_binder(&off, name)],
            "the scheme of `{name}` depends on the loop labels"
        );
    }
}

fn user_trait(checked: &driver::Checked, name: &str) -> TraitId {
    checked
        .resolved
        .traits
        .iter()
        .find(|t| t.name == name && !checked.resolved.modules[t.module].is_std())
        .unwrap_or_else(|| panic!("missing user trait `{name}`"))
        .id
}

fn assert_pack_bound(wb: &WrittenBound, pack: TraitId) {
    assert_eq!(wb.tr, pack);
    assert_eq!(wb.equations.len(), 3);
    for (eq, expected_name, expected_total, expect_open_row) in [
        (&wb.equations[0], "TotalFn", true, false),
        (&wb.equations[1], "PlainFn", false, false),
        (&wb.equations[2], "OpenFn", false, true),
    ] {
        assert_eq!(eq.owner, pack);
        assert_eq!(eq.name, expected_name);
        let WrittenTy::Fn { is_total, row, .. } = &eq.written else {
            panic!("expected WrittenTy::Fn for `{expected_name}`, got {:?}", eq.written);
        };
        assert_eq!(*is_total, expected_total, "is_total mismatch for `{expected_name}`");
        if expect_open_row {
            let rw = row.as_ref().expect("expected an open written row");
            assert!(rw.tail.is_some() && rw.labels.is_empty() && !rw.has_diverge, "unexpected row: {rw:?}");
        } else {
            assert!(row.is_none(), "expected no written row for `{expected_name}`, got {row:?}");
        }
    }
}

#[test]
fn where_clause_marks_are_recorded_for_fns_local_fns_and_impls() {
    let src = r#"
trait Pack[a] {
    type TotalFn
    type PlainFn
    type OpenFn
    total fn ping(x: a) -> Int
}
trait WrapRun[a] { total fn run_wrap(x: a) -> Int }
type Wrap[a, e] = Wrap(a, () -> Int ! e)

fn full_fn(x: a, k: () -> Int ! e) -> Int
    where Pack[a, TotalFn = total () -> Int, PlainFn = () -> Int, OpenFn = () -> Int ! e]
{
    ping(x)
}

fn inferred_ret_fn(x: a, k: () -> Int ! e)
    where Pack[a, TotalFn = total () -> Int, PlainFn = () -> Int, OpenFn = () -> Int ! e]
{
    ping(x)
}

fn go(x: a, k: () -> Int ! e) -> Int
    where Pack[a, TotalFn = total () -> Int, PlainFn = () -> Int, OpenFn = () -> Int ! e]
{
    fn local_gen(y: b, g: () -> Int ! e2) -> Int
        where Pack[b, TotalFn = total () -> Int, PlainFn = () -> Int, OpenFn = () -> Int ! e2]
    {
        ping(y)
    }
    fn local_ground(y: a) -> Int
        where Pack[a, TotalFn = total () -> Int, PlainFn = () -> Int, OpenFn = () -> Int ! e]
    {
        ping(y)
    }
    local_gen(x, k) + local_ground(x)
}

impl WrapRun[Wrap[a, e]]
    where Pack[a, TotalFn = total () -> Int, PlainFn = () -> Int, OpenFn = () -> Int ! e]
{
    fn run_wrap(w) { let Wrap(x, _) = w; ping(x) }
}
"#;
    for checked in [driver::check(parse_one(src)), driver::check_labels_off(parse_one(src))] {
        assert!(!checked.diagnostics.iter().any(|d| d.is_error()), "{:?}", checked.diagnostics);
        let (r, t) = (&checked.resolved, &checked.typed);
        let pack = user_trait(&checked, "Pack");
        let wrap_run = user_trait(&checked, "WrapRun");

        let full_id = r.fn_decl(user_def(&checked, "full_fn")).unwrap().id;
        let inferred_id = r.fn_decl(user_def(&checked, "inferred_ret_fn")).unwrap().id;
        let local_gen_id = local_fn_binder(&checked, "local_gen");
        let local_ground_id = local_fn_binder(&checked, "local_ground");
        assert!(t.local_fn_schemes.contains_key(&local_gen_id));
        assert!(!t.local_fn_schemes.contains_key(&local_ground_id));

        let imp_id = r
            .impls
            .iter()
            .find(|imp| imp.trait_id == Some(wrap_run) && !r.modules[imp.module].is_std())
            .expect("WrapRun impl")
            .id;

        for key in [
            WhereKey::Fn(full_id),
            WhereKey::Fn(inferred_id),
            WhereKey::Fn(local_gen_id),
            WhereKey::Fn(local_ground_id),
            WhereKey::Impl(imp_id),
        ] {
            let wbs = t.written_where.get(&key).unwrap_or_else(|| panic!("missing written_where for {key:?}"));
            assert_eq!(wbs.len(), 1, "expected 1 bound for {key:?}");
            assert_pack_bound(&wbs[0], pack);
        }
    }
}

#[test]
fn where_clause_records_bounds_differing_only_in_total_in_source_order() {
    let src = r#"
trait Run[a] { total fn run(x: a) -> Int }
fn f(k: () -> Int) -> Int where Run[total () -> Int], Run[() -> Int] { run(k) }
"#;
    for checked in [driver::check(parse_one(src)), driver::check_labels_off(parse_one(src))] {
        assert!(!checked.diagnostics.iter().any(|d| d.is_error()), "{:?}", checked.diagnostics);
        let run = user_trait(&checked, "Run");
        let f_id = checked.resolved.fn_decl(user_def(&checked, "f")).unwrap().id;
        let wbs = &checked.typed.written_where[&WhereKey::Fn(f_id)];
        assert_eq!(wbs.len(), 2);
        assert_eq!(wbs[0].tr, run);
        assert_eq!(wbs[1].tr, run);
        assert!(wbs[0].span.start < wbs[1].span.start);
        assert!(matches!(wbs[0].written, WrittenTy::Fn { is_total: true, row: None, .. }));
        assert!(matches!(wbs[1].written, WrittenTy::Fn { is_total: false, row: None, .. }));
    }
}

#[test]
fn where_clause_records_supertrait_equation_with_owner() {
    let src = r#"
trait Origin[a] {
    type Product
    total fn fetch(x: a) -> Product
}
trait Derived[a] : Origin[a] {
    total fn again(x: a) -> Product
}
total fn t(x: a) -> Int where Derived[a, Product = total () -> Int] { fetch(x)() }
"#;
    for checked in [driver::check(parse_one(src)), driver::check_labels_off(parse_one(src))] {
        assert!(!checked.diagnostics.iter().any(|d| d.is_error()), "{:?}", checked.diagnostics);
        let origin = user_trait(&checked, "Origin");
        let derived = user_trait(&checked, "Derived");
        let t_id = checked.resolved.fn_decl(user_def(&checked, "t")).unwrap().id;
        let wbs = &checked.typed.written_where[&WhereKey::Fn(t_id)];
        assert_eq!(wbs.len(), 1);
        assert_eq!(wbs[0].tr, derived);
        assert_eq!(wbs[0].equations.len(), 1);
        let eq = &wbs[0].equations[0];
        assert_eq!(eq.owner, origin);
        assert_eq!(eq.name, "Product");
        assert!(matches!(eq.written, WrittenTy::Fn { is_total: true, row: None, .. }));
    }
}

#[test]
fn where_clause_types_are_settled_after_inference() {
    let src = r#"
trait Src[a] {
    type Out
    total fn make(x: a) -> Out
}
fn f(x: a, y: b) where Src[a, Out = total () -> c], Src[b] {
    let _ = if true { x } else { y };
    make(x)() + 1
}
"#;
    for checked in [driver::check(parse_one(src)), driver::check_labels_off(parse_one(src))] {
        assert!(!checked.diagnostics.iter().any(|d| d.is_error()), "{:?}", checked.diagnostics);
        let f_def = user_def(&checked, "f");
        let f_id = checked.resolved.fn_decl(f_def).unwrap().id;
        let scheme = &checked.typed.schemes[&f_def];
        let gvars = &checked.typed.generic_vars[&f_def];
        assert_eq!(scheme.bounds.len(), 1);
        let expected_subj = scheme.bounds[0].1.instantiate(gvars);

        let wbs = &checked.typed.written_where[&WhereKey::Fn(f_id)];
        assert_eq!(wbs.len(), 2);
        for wb in wbs {
            assert_eq!(wb.ty, expected_subj);
            assert!(matches!(&wb.written, WrittenTy::Var(ty) if *ty == expected_subj));
        }
        let eq = &wbs[0].equations[0];
        let Ty::Fn(_, ret, _) = &eq.ty else { panic!("expected Fn eq.ty, got {:?}", eq.ty) };
        assert_eq!(**ret, Ty::int());
        let WrittenTy::Fn { ret: wret, is_total: true, .. } = &eq.written else {
            panic!("expected total Fn eq.written, got {:?}", eq.written);
        };
        assert!(matches!(wret.as_ref(), WrittenTy::Var(ty) if *ty == Ty::int()));
    }
}

#[test]
fn builtin_predicates_and_impl_method_where_have_no_entry() {
    let src = r#"
trait Tag[a] { total fn tag(x: a) -> Int }
trait Run[a] { total fn run(x: a) -> Int }
type W[t] = W(t)

fn send_fn(k: total () -> Int) -> Int where Send[total () -> Int] { k() }
fn pure_fn(k: () -> Int ! e) -> Int ! e where Pure[e], OneShot[e], ThreadSafe[e] { k() }
fn data_fn(x: a) -> a where Data[a] { x }

impl Run[W[a]] {
    fn run(x) where Tag[a] { 1 }
}
"#;
    for checked in [driver::check(parse_one(src)), driver::check_labels_off(parse_one(src))] {
        assert!(!checked.diagnostics.iter().any(|d| d.is_error()), "{:?}", checked.diagnostics);
        let (r, t) = (&checked.resolved, &checked.typed);
        for name in ["send_fn", "pure_fn", "data_fn"] {
            let id = r.fn_decl(user_def(&checked, name)).unwrap().id;
            assert!(!t.written_where.contains_key(&WhereKey::Fn(id)), "unexpected entry for `{name}`");
        }
        let run = user_trait(&checked, "Run");
        let imp_id = r
            .impls
            .iter()
            .find(|imp| imp.trait_id == Some(run) && !r.modules[imp.module].is_std())
            .expect("Run impl")
            .id;
        assert!(!t.written_where.contains_key(&WhereKey::Impl(imp_id)));

        let method_def = r
            .defs
            .iter()
            .find(|d| d.kind == DefKind::ImplMethod && d.name.ends_with(".run") && !r.modules[d.module].is_std())
            .expect("Run.run method")
            .id;
        let method_id = r.fn_decl(method_def).unwrap().id;
        assert!(!t.written_where.contains_key(&WhereKey::Fn(method_id)));
    }
}

#[test]
fn certified_calls_records_verified_wrapper_calls_identically_with_labels_on_and_off() {
    use ker::pkg::kiface::BuildCoordinator;
    use ker::pkg::lock::{resolve_workspace, ResolveOptions};
    use std::fs;

    let base = std::env::temp_dir().canonicalize().unwrap_or_else(|_| std::env::temp_dir());
    let dir = base.join(format!("ker-term-rec-cert-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let pkg = dir.join("c_rec");
    fs::create_dir_all(pkg.join("csrc")).unwrap();
    fs::create_dir_all(pkg.join("src")).unwrap();

    fs::write(
        pkg.join("ker.toml"),
        "[package]\nname = \"c_rec\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[native]\nc_sources = [\"csrc/x.c\"]\nheaders = [\"csrc/x.h\"]\n",
    )
    .unwrap();
    fs::write(pkg.join("csrc/x.h"), "#include <stdint.h>\nint64_t c_val(void);\n").unwrap();
    fs::write(pkg.join("csrc/x.c"), "#include \"x.h\"\nint64_t c_val(void) { return 1; }\n").unwrap();
    let wrapper_src = "pub total fn safe_val() -> Int {\n  let _ = c_val\n  c_val()\n}";
    let lib = format!(
        "pub extern \"C\" {{\n  fn c_val() -> Int ! Foreign\n}}\n\n{wrapper_src}\n\npub fn raw_val() -> Int ! {{Foreign, Diverge}} {{\n  c_val()\n}}\n\npub fn as_val() -> (() -> Int ! {{Foreign, Diverge}}) {{\n  c_val\n}}\n"
    );
    fs::write(pkg.join("src/lib.ker"), &lib).unwrap();

    let resolved = resolve_workspace(&pkg, &ResolveOptions::default()).unwrap();
    let native_digest = resolved.packages["c_rec"].native_digest.clone().unwrap();
    let source_digest = ker::pkg::digest_of(wrapper_src.as_bytes());
    fs::write(
        pkg.join("trust.ker"),
        format!(
            "trusted pure safe_val {{\n  symbol = \"c_val\"\n  foreign_lib_digest = \"{native_digest}\"\n  source_digest = \"{source_digest}\"\n  reviewer = \"tester\"\n  note = \"constant\"\n  thread_safe = true\n}}\n"
        ),
    )
    .unwrap();

    let target = dir.join("target");
    let mut c_on = BuildCoordinator::new(&target);
    let (_, checked_on, _) = c_on.check_root(&pkg).unwrap();
    assert!(checked_on.ok(), "{}", checked_on.render());

    let mut c_off = BuildCoordinator::new(&target);
    c_off.root_mode.labels_off = true;
    let (_, checked_off, _) = c_off.check_root(&pkg).unwrap();
    assert!(checked_off.ok(), "{}", checked_off.render());

    let _ = fs::remove_dir_all(&dir);

    assert_eq!(checked_on.typed.certified_calls.len(), 1);
    assert_eq!(checked_on.typed.certified_calls, checked_off.typed.certified_calls);

    let safe_span = checked_on.resolved.def(user_def(&checked_on, "safe_val")).span;
    let certified_id = *checked_on.typed.certified_calls.iter().next().unwrap();
    let callee_expr = checked_on
        .resolved
        .fn_decl(user_def(&checked_on, "safe_val"))
        .unwrap()
        .body
        .tail
        .as_ref()
        .unwrap();
    let ExprKind::Call(callee, _) = &callee_expr.kind else { panic!("expected call") };
    assert_eq!(certified_id, callee.id);
    assert!(safe_span.start <= callee.span.start && callee.span.end <= safe_span.end);
}
