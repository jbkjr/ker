//! Tests for the inference-side recording tables and labels-off switch.
//!
//! Exercises `driver`, `ast`, `infer`, and `types` directly without importing
//! `ker::termination`.

use ker::ast::{ExprKind, ItemKind, NodeId, Stmt};
use ker::driver;
use ker::infer::{LoopKind, LoopOwner, ParamFlow, Typed, WrittenArg, WrittenKey, WrittenTy};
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
