//! Formatting must preserve the parsed program even where whitespace is significant.

use ker::ast::{self, NodeId};
use ker::eval::{self, CaptureHost};
use ker::span::{SourceId, Span};
use ker::{driver, fmt, hash, lower, parser};

fn strip_path(p: &mut ast::Path) {
    p.span = Span::new(0, 0);
}

fn strip_meta(a: &mut ast::MetaAttr) {
    a.span = Span::new(0, 0);
    if let Some(args) = &mut a.args {
        for arg in args {
            arg.span = Span::new(0, 0);
        }
    }
}

fn strip_ty(t: &mut ast::TypeExpr) {
    match t {
        ast::TypeExpr::Named { path, args, span } => {
            strip_path(path);
            args.iter_mut().for_each(strip_ty);
            *span = Span::new(0, 0);
        }
        ast::TypeExpr::Var(_, span) | ast::TypeExpr::Infer(span) | ast::TypeExpr::Nat(_, span) => {
            *span = Span::new(0, 0);
        }
        ast::TypeExpr::Tuple(items, span) => {
            items.iter_mut().for_each(strip_ty);
            *span = Span::new(0, 0);
        }
        ast::TypeExpr::Fn { params, ret, row, span, .. } => {
            params.iter_mut().for_each(strip_ty);
            strip_ty(ret);
            if let Some(r) = row {
                strip_row(r);
            }
            *span = Span::new(0, 0);
        }
        ast::TypeExpr::Record { fields, span, .. } => {
            for (_, ty) in fields {
                strip_ty(ty);
            }
            *span = Span::new(0, 0);
        }
    }
}

fn strip_row(r: &mut ast::RowExpr) {
    for l in &mut r.labels {
        strip_path(&mut l.name);
        l.args.iter_mut().for_each(strip_ty);
        if let Some(inst) = &mut l.instance {
            strip_ty(inst);
        }
        l.span = Span::new(0, 0);
    }
    r.span = Span::new(0, 0);
}

fn strip_bound(b: &mut ast::Bound) {
    strip_path(&mut b.trait_name);
    strip_ty(&mut b.ty);
    for (_, ty, sp) in &mut b.assoc_eqs {
        strip_ty(ty);
        *sp = Span::new(0, 0);
    }
    b.span = Span::new(0, 0);
}

fn strip_pat(p: &mut ast::Pat) {
    p.id = NodeId(0);
    p.span = Span::new(0, 0);
    match &mut p.kind {
        ast::PatKind::As(_, inner) => strip_pat(inner),
        ast::PatKind::Ctor(path, args) => {
            strip_path(path);
            args.iter_mut().for_each(strip_pat);
        }
        ast::PatKind::Tuple(ps) => ps.iter_mut().for_each(strip_pat),
        ast::PatKind::Record(fs, _) => {
            for (_, sub, id) in fs {
                if let Some(sp) = sub {
                    strip_pat(sp);
                }
                *id = NodeId(0);
            }
        }
        ast::PatKind::Struct(path, fs, _) => {
            strip_path(path);
            for (_, sub, id) in fs {
                if let Some(sp) = sub {
                    strip_pat(sp);
                }
                *id = NodeId(0);
            }
        }
        _ => {}
    }
}

fn strip_param(p: &mut ast::Param) {
    p.id = NodeId(0);
    p.span = Span::new(0, 0);
    if let Some(t) = &mut p.ty {
        strip_ty(t);
    }
    if let Some(pat) = &mut p.pat {
        strip_pat(pat);
    }
    if let Some(d) = &mut p.default {
        strip_expr(d);
    }
}

fn strip_field_def(f: &mut ast::FieldDef) {
    f.attrs.iter_mut().for_each(strip_meta);
    f.name_span = Span::new(0, 0);
    strip_ty(&mut f.ty);
    if let Some(d) = &mut f.default {
        strip_expr(d);
    }
    f.span = Span::new(0, 0);
}

fn strip_field_init(f: &mut ast::FieldInit) {
    f.name_span = Span::new(0, 0);
    strip_expr(&mut f.value);
}

fn strip_block(b: &mut ast::Block) {
    b.span = Span::new(0, 0);
    for s in &mut b.stmts {
        match s {
            ast::Stmt::Let { pat, ty, value, span } => {
                strip_pat(pat);
                if let Some(t) = ty {
                    strip_ty(t);
                }
                strip_expr(value);
                *span = Span::new(0, 0);
            }
            ast::Stmt::With { pat, expr, span } => {
                if let Some(p) = pat {
                    strip_pat(p);
                }
                strip_expr(expr);
                *span = Span::new(0, 0);
            }
            ast::Stmt::Fn(f) => strip_fn(f),
            ast::Stmt::Expr(e) => strip_expr(e),
            ast::Stmt::Var { id, name_span, ty, value, span, .. } => {
                *id = NodeId(0);
                *name_span = Span::new(0, 0);
                if let Some(t) = ty {
                    strip_ty(t);
                }
                strip_expr(value);
                *span = Span::new(0, 0);
            }
            ast::Stmt::Assign { target, value, span, .. } => {
                target.id = NodeId(0);
                target.name_span = Span::new(0, 0);
                target.span = Span::new(0, 0);
                for seg in &mut target.segs {
                    match seg {
                        ast::PlaceSeg::Field(_, sp) => *sp = Span::new(0, 0),
                        ast::PlaceSeg::Index(e) => strip_expr(e),
                    }
                }
                strip_expr(value);
                *span = Span::new(0, 0);
            }
        }
    }
    if let Some(t) = &mut b.tail {
        strip_expr(t);
    }
}

/// Preserves whether a called field had parentheses: `(c.f)(x)` and
/// `x |> (c.f)` call the stored function, `c.f(x)` and `x |> c.f` a method.
fn strip_callee(f: &mut ast::Expr) {
    let paren_field = matches!(&f.kind, ast::ExprKind::Field(_, _, name) if f.span.end > name.end);
    strip_expr(f);
    if paren_field {
        f.span = Span::new(0, 1);
    }
}

fn strip_expr(e: &mut ast::Expr) {
    e.id = NodeId(0);
    e.span = Span::new(0, 0);
    match &mut e.kind {
        ast::ExprKind::Var(p) | ast::ExprKind::Ctor(p) => strip_path(p),
        ast::ExprKind::Call(f, args) => {
            strip_callee(f);
            args.iter_mut().for_each(strip_expr);
        }
        ast::ExprKind::Field(b, _, sp) => {
            strip_expr(b);
            *sp = Span::new(0, 0);
        }
        ast::ExprKind::Index(b, i) => {
            strip_expr(b);
            strip_expr(i);
        }
        ast::ExprKind::Unary(_, x) | ast::ExprKind::Try(x) | ast::ExprKind::Assert(x) => strip_expr(x),
        ast::ExprKind::Binary(op, l, r) => {
            strip_expr(l);
            if *op == ast::BinOp::Pipe {
                strip_callee(r);
            } else {
                strip_expr(r);
            }
        }
        ast::ExprKind::Lambda(ps, b) => {
            ps.iter_mut().for_each(strip_param);
            strip_block(b);
        }
        ast::ExprKind::If(c, t, els) => {
            strip_expr(c);
            strip_block(t);
            if let Some(el) = els {
                strip_expr(el);
            }
        }
        ast::ExprKind::Match(s, arms) => {
            strip_expr(s);
            for a in arms {
                strip_pat(&mut a.pat);
                if let Some(g) = &mut a.guard {
                    strip_expr(g);
                }
                strip_expr(&mut a.body);
                a.span = Span::new(0, 0);
            }
        }
        ast::ExprKind::Handle(body, h) => {
            strip_expr(body);
            h.span = Span::new(0, 0);
            if let Some((id, _, init)) = &mut h.state {
                *id = NodeId(0);
                strip_expr(init);
            }
            if let Some((id, _, sp)) = &mut h.as_name {
                *id = NodeId(0);
                *sp = Span::new(0, 0);
            }
            if let Some((p, b)) = &mut h.ret {
                strip_pat(p);
                strip_expr(b);
            }
            for c in &mut h.clauses {
                strip_path(&mut c.op);
                c.params.iter_mut().for_each(strip_pat);
                strip_expr(&mut c.body);
                c.span = Span::new(0, 0);
                c.resume_id = NodeId(0);
                c.state_id = NodeId(0);
            }
            if let Some(f) = &mut h.finally {
                strip_expr(&mut f.body);
                f.span = Span::new(0, 0);
            }
        }
        ast::ExprKind::Block(b) => strip_block(b),
        ast::ExprKind::Record(fs) => fs.iter_mut().for_each(strip_field_init),
        ast::ExprKind::RecordUpdate(b, fs) => {
            strip_expr(b);
            fs.iter_mut().for_each(strip_field_init);
        }
        ast::ExprKind::Array(xs) | ast::ExprKind::Tuple(xs) | ast::ExprKind::Resume(xs) => xs.iter_mut().for_each(strip_expr),
        ast::ExprKind::Ascribe(x, t) => {
            strip_expr(x);
            strip_ty(t);
        }
        ast::ExprKind::Interp(parts) => {
            for p in parts {
                if let ast::InterpPart::Expr { expr, .. } = p {
                    strip_expr(expr);
                }
            }
        }
        ast::ExprKind::For { pat, iter, body } => {
            strip_pat(pat);
            strip_expr(iter);
            strip_block(body);
        }
        ast::ExprKind::While { cond, body } => {
            strip_expr(cond);
            strip_block(body);
        }
        ast::ExprKind::Return(x) => {
            if let Some(x) = x {
                strip_expr(x);
            }
        }
        ast::ExprKind::StructLit { path, base, fields } => {
            strip_path(path);
            if let Some(b) = base {
                strip_expr(b);
            }
            fields.iter_mut().for_each(strip_field_init);
        }
        ast::ExprKind::Dict(entries) => {
            for (k, v) in entries {
                strip_expr(k);
                strip_expr(v);
            }
        }
        ast::ExprKind::NamedArg { name_span, value, .. } => {
            *name_span = Span::new(0, 0);
            strip_expr(value);
        }
        ast::ExprKind::Comprehension { binders, body, .. } => {
            binders.iter_mut().for_each(strip_pat);
            strip_expr(body);
        }
        _ => {}
    }
}

fn strip_op_sig(op: &mut ast::OpSig) {
    for (_, t) in &mut op.params {
        strip_ty(t);
    }
    strip_ty(&mut op.ret);
    if let Some(r) = &mut op.row {
        strip_row(r);
    }
    op.name_span = Span::new(0, 0);
    op.span = Span::new(0, 0);
    for a in &mut op.attrs {
        a.span = Span::new(0, 0);
    }
    if let Some(b) = &mut op.default_body {
        strip_block(b);
    }
    for d in &mut op.defaults {
        if let Some(e) = d {
            strip_expr(e);
        }
    }
}

fn strip_law(l: &mut ast::LawDecl) {
    l.name_span = Span::new(0, 0);
    l.params.iter_mut().for_each(strip_param);
    if let Some(r) = &mut l.requires {
        strip_expr(r);
    }
    strip_block(&mut l.body);
    if let Some(rhs) = &mut l.rhs {
        strip_block(rhs);
    }
    l.span = Span::new(0, 0);
}

fn strip_fn(f: &mut ast::FnDecl) {
    for a in &mut f.attrs {
        a.span = Span::new(0, 0);
    }
    f.total_kw = f.total_kw.map(|_| Span::new(0, 0));
    f.params_end = 0;
    // Short `= expr` form is a layout choice; the formatter expands long ones to `{ expr }`.
    f.expr_body = false;
    f.id = NodeId(0);
    f.name_span = Span::new(0, 0);
    f.params.iter_mut().for_each(strip_param);
    if let Some(r) = &mut f.ret {
        strip_ty(r);
    }
    if let Some(r) = &mut f.row {
        strip_row(r);
    }
    f.bounds.iter_mut().for_each(strip_bound);
    for c in &mut f.contracts {
        strip_expr(&mut c.expr);
        c.span = Span::new(0, 0);
        c.result_id = NodeId(0);
    }
    strip_block(&mut f.body);
    f.span = Span::new(0, 0);
    if let Some(ext) = &mut f.ext {
        ext.block.abi_span = Span::new(0, 0);
        ext.block.span = Span::new(0, 0);
        if let Some((_, sp)) = &mut ext.alias {
            *sp = Span::new(0, 0);
        }
    }
}

fn strip_invariants(invs: &mut [ast::Invariant]) {
    for inv in invs {
        strip_expr(&mut inv.expr);
        inv.span = Span::new(0, 0);
    }
}

fn parse_normalized_ast(src: &str) -> ast::Module {
    let mut next = 0;
    let mut parsed = parser::parse_module(src, SourceId(0), &mut next);
    assert!(
        !parsed.diagnostics.iter().any(|d| d.is_error()),
        "parse failed:\n{:?}\n--- source ---\n{src}",
        parsed.diagnostics
    );
    let m = &mut parsed.module;
    m.span = Span::new(0, 0);
    for item in &mut m.items {
        item.span = Span::new(0, 0);
        match &mut item.kind {
            ast::ItemKind::Use(u) => {
                u.span = Span::new(0, 0);
                for (_, sp) in &mut u.items {
                    *sp = Span::new(0, 0);
                }
            }
            ast::ItemKind::Type(t) => {
                t.name_span = Span::new(0, 0);
                for v in &mut t.variants {
                    v.attrs.iter_mut().for_each(strip_meta);
                    match &mut v.fields {
                        ast::VariantFields::Tuple(ts) => ts.iter_mut().for_each(strip_ty),
                        ast::VariantFields::Named(fs) => fs.iter_mut().for_each(strip_field_def),
                    }
                    v.span = Span::new(0, 0);
                }
                t.derives.iter_mut().for_each(strip_path);
                strip_invariants(&mut t.invariants);
                if let Some(ext) = &mut t.ext {
                    ext.block.abi_span = Span::new(0, 0);
                    ext.block.span = Span::new(0, 0);
                    ext.drop_span = Span::new(0, 0);
                }
            }
            ast::ItemKind::Struct(s) => {
                s.name_span = Span::new(0, 0);
                s.fields.iter_mut().for_each(strip_field_def);
                s.body_span = Span::new(0, 0);
                s.derives.iter_mut().for_each(strip_path);
                strip_invariants(&mut s.invariants);
            }
            ast::ItemKind::Row(r) => {
                r.name_span = Span::new(0, 0);
                strip_row(&mut r.row);
            }
            ast::ItemKind::Alias(a) => {
                a.name_span = Span::new(0, 0);
                strip_ty(&mut a.ty);
            }
            ast::ItemKind::Effect(e) => {
                e.name_span = Span::new(0, 0);
                e.ops.iter_mut().for_each(strip_op_sig);
                e.laws.iter_mut().for_each(strip_law);
            }
            ast::ItemKind::Trait(t) => {
                t.name_span = Span::new(0, 0);
                t.supertraits.iter_mut().for_each(strip_bound);
                for (_, sp) in &mut t.assoc_types {
                    *sp = Span::new(0, 0);
                }
                t.methods.iter_mut().for_each(strip_op_sig);
                t.laws.iter_mut().for_each(strip_law);
            }
            ast::ItemKind::Impl(i) => {
                strip_path(&mut i.trait_name);
                strip_ty(&mut i.ty);
                i.bounds.iter_mut().for_each(strip_bound);
                for (_, t, sp) in &mut i.assoc_types {
                    strip_ty(t);
                    *sp = Span::new(0, 0);
                }
                i.methods.iter_mut().for_each(strip_fn);
                for u in &mut i.unlawful {
                    if let Some((_, sp)) = &mut u.law {
                        *sp = Span::new(0, 0);
                    }
                    u.span = Span::new(0, 0);
                }
            }
            ast::ItemKind::Fn(f) => strip_fn(f),
            ast::ItemKind::Let(l) => {
                l.name_span = Span::new(0, 0);
                if let Some(t) = &mut l.ty {
                    strip_ty(t);
                }
                strip_expr(&mut l.value);
            }
            ast::ItemKind::Test(t) => {
                strip_block(&mut t.body);
                if let Some(b) = &mut t.laws {
                    strip_path(&mut b.effect);
                    b.args.iter_mut().for_each(strip_ty);
                    strip_path(&mut b.handler);
                    b.span = Span::new(0, 0);
                    if let ast::LawObserve::By(p) = &mut b.observe {
                        strip_path(p);
                    }
                }
            }
            ast::ItemKind::Prop(p) => {
                p.params.iter_mut().for_each(strip_param);
                strip_block(&mut p.body);
            }
        }
    }
    parsed.module
}

fn assert_fmt_preserves_ast(src: &str) -> String {
    let before = parse_normalized_ast(src);
    let once = fmt::format_source(src).unwrap_or_else(|d| panic!("format pass 1 failed: {d:?}\n{src}"));
    let after = parse_normalized_ast(&once);
    assert_eq!(before, after, "AST changed after formatting:\n--- before ---\n{src}\n--- after ---\n{once}");
    let twice = fmt::format_source(&once).unwrap_or_else(|d| panic!("format pass 2 failed: {d:?}\n{once}"));
    assert_eq!(once, twice, "formatter is not idempotent:\n--- pass 1 ---\n{once}\n--- pass 2 ---\n{twice}");
    once
}

fn formatted(src: &str) -> String {
    let out = fmt::format_source(src).unwrap();
    assert_eq!(fmt::format_source(&out).unwrap(), out, "second pass changed the output");
    out
}

fn round_trip(src: &str, stdout: Option<&str>) {
    let check = |text: &str| {
        let c = driver::check_str("snippet.ker", text);
        assert!(c.ok(), "{}\n{text}", c.render());
        if let Some(want) = stdout {
            let program = lower::lower_program(&c).unwrap();
            let mut host = CaptureHost::new();
            eval::run_main_with(&program, &mut host).unwrap();
            assert_eq!(host.stdout, want, "{text}");
        }
        hash::module_hash(&c.resolved, c.resolved.entry_module(), &hash::digest_program(&c.resolved))
    };
    let out = formatted(src);
    assert_eq!(check(src), check(&out), "semantic hash changed:\n{out}");
}

#[test]
fn attribute_after_constant_is_not_matrix_multiplication() {
    round_trip(
        r#"alias M = Tensor[Float, (Fin[1], Fin[1])]
let kernel: M = tensor::full(3.0)
let x: M = tensor::full(2.0); // keep this boundary
@kernel total fn f(a: M) -> M = a
fn main() ! Console { println(show(x)) }"#,
        Some("tensor([[2.0]])\n"),
    );
}

#[test]
fn singleton_tuples_survive_projection_and_indexing() {
    round_trip(
        r#"fn main() ! Console {
  let x = (42,)
  var d = [(1,): 2]
  d[(1,)] = x.0
  println(show(x))
  println(show(d[(1,)]))
}"#,
        Some("(42,)\n42\n"),
    );
}

#[test]
fn singleton_tuple_types_are_distinct_from_grouping_and_unary_parameters() {
    let src = r#"alias Solo[a] = (a,)
fn unary(x: (Int)) -> Int = x + 1
fn take(x: (Int,)) -> Int = x.0
fn apply(f: (Int,) -> Int, g: ((Int,)) -> Int, x: Solo[Int]) -> (Int,) {
    let (n,) = x
    let y: (Int,) = (f(n),)
    (g(y),)
}
fn main() ! Console {
    let x = apply(unary, take, ((41,): (Int,)))
    println(show((x, x.0, ((x,),).0.0.0)))
}"#;
    round_trip(src, Some("((42,), 42, 42)\n"));
    assert!(formatted(src).contains("f: (Int) -> Int, g: ((Int,)) -> Int"));
    let bad = driver::check_str("bad.ker", "fn wrong(x: (Int,)) -> Int = x");
    assert!(bad.errors().any(|d| d.actual.as_deref() == Some("(Int,)")), "{}", bad.render());
    let bad = driver::check_str("bad.ker", "fn wrong(x: (Int,)) -> Int = x.1");
    assert!(bad.errors().any(|d| d.code == "E_TUPLE_INDEX"), "{}", bad.render());
}

#[test]
fn row_and_empty_record_aliases_stay_distinct() {
    round_trip(
        r#"alias Output = {Stdout}
alias Empty = ({})
fn id(x: Empty) -> Empty { x }
fn main() ! Output { println("ok") }"#,
        Some("ok\n"),
    );
    assert_eq!(formatted("alias R[e] = {| e}\nalias T[r] = ({| r})"), "alias R[e] = {| e}\n\nalias T[r] = ({| r})\n");
}

#[test]
fn constructor_does_not_consume_the_function_body() {
    round_trip(
        "fn f(x: Option[Int]) -> Bool requires true and x != None = true\n\
         fn g() -> Option[Int] ensures result == None = None",
        None,
    );
}

#[test]
fn block_arm_cannot_call_or_subtract_the_next_pattern() {
    round_trip(
        r#"fn f(t: (Int, Int)) -> Int { match t { (0, _) => { 1 }, (_, x) => x } }
fn g(x: Int) -> Int { match x { 1 => { 3 }, -1 as n => n, _ => 1 } }
fn h(x: ()) -> Int { match x { _ if false => { 3 }, () => 7 } }
fn main() ! Console { println(show((f((1, 2)), g(-1), h(())))) }"#,
        Some("(2, -1, 7)\n"),
    );
}

#[test]
fn interpolation_keeps_block_separators_on_one_line() {
    round_trip(
        r#"fn main() ! Console { println("x={match 2 { 2 => { let x = 1; x + 1 }, _ => 1 }:04d} { { let x = 1; x }}") }"#,
        Some("x=0002 1\n"),
    );
}

#[test]
fn minimum_integer_receiver_keeps_parentheses() {
    round_trip("fn main() ! Console { println((-9223372036854775808).show()) }", Some("-9223372036854775808\n"));
}

#[test]
fn pipe_into_a_stored_function_keeps_its_parentheses() {
    round_trip(
        r#"struct S { f: (Int) -> Int }
fn inc(x: Int) -> Int = x + 1
fn main() ! Console {
  let s = S { f: inc }
  let r = { f: inc }
  let t = (inc, inc)
  println("{3 |> (s.f)} {3 |> (r.f)} {3 |> (t.0)} {3 |> (s.f)() |> (t.1)} {(s.f)(3)}")
}"#,
        Some("4 4 4 5 4\n"),
    );
}

#[test]
fn empty_named_variant_keeps_metadata() {
    round_trip("type Event = @tag(7) Idle {} | @tag(9) Busy { n: Int }", None);
}

#[test]
fn final_statement_does_not_become_a_tail_expression() {
    round_trip("fn main() ! Console { println(\"ok\"); // no tail\n}", Some("ok\n"));
    let src = "fn f() { 1; }";
    for text in [src, &formatted(src)] {
        let c = driver::check_str("snippet.ker", text);
        assert!(c.user_diagnostics().any(|d| d.code == "E_UNUSED_VALUE"), "{text}");
    }
}

#[test]
fn fn_return_type_with_effect_row_keeps_parens() {
    // Trait methods, effect ops, and extern "C" fns returning a function
    // type with an outer effect row must parenthesize the return type.
    round_trip(
        r#"trait Maker[a] {
  fn make(x: a) -> (() -> Int) ! Console
}

impl Maker[Int] {
  fn make(x: Int) -> (() -> Int) ! Console {
    println("mk")
    fn() { x }
  }
}

fn main() ! Console {
  let f = make(7)
  println(show(f()))
}"#,
        Some("mk\n7\n"),
    );
    assert_fmt_preserves_ast(
        r#"effect Factory {
  make(x: Int) -> (() -> Int) ! Console
  make_eff() -> (() -> Int ! Console) ! Console
}

extern "C" {
  fn get_cb() -> (() -> Int) ! Foreign
  fn get_cb_alias() -> (() -> Int) = "c_get_cb" ! Foreign
}"#,
    );
}

#[test]
fn bare_return_keeps_parens_in_expr_and_head_positions() {
    // A bare `return` greedily consumes a following expression token.
    round_trip(
        r#"fn id(x: Int) -> Int = x

fn f() -> Unit {
  if (return) { () } else { () }
}

fn g() -> Unit {
  let _ = (return)()
}

fn h() -> Unit ! Throw[String] {
  let _ = (return) - 1
  let _ = (return) |> id
  while (return) { () }
  match (return) { _ => () }
  let _ = [(return): 1]
  let _ = ((return) : Unit)
  let _ = -(return)
  let _ = not (return)
  let _ = (return)[0]
  let _ = (return)?
}"#,
        None,
    );
    assert_fmt_preserves_ast(
        r#"fn nested() -> Unit {
  let _ = (return).0
  let _ = (resume)(1)
  let _ = (1).0
  let _ = -(-9223372036854775808)
  if (return (return)) { () } else { () }
  if (assert (return)) { () } else { () }
  if (for i => return) { () } else { () }
}
let top = (return)
fn req() -> Unit
  requires (return)
{
  ()
}"#,
    );
}

#[test]
fn law_requires_struct_literal_keeps_parens() {
    // `law ... requires` is parsed as a head expression (`no_struct = true`).
    round_trip(
        r#"struct S {
  x: Int,
}

trait T[a] {
  fn g(x: a) -> Int

  law l(x: a) requires (S { x: 1 }.x > 0) { g(x) == g(x) }
}"#,
        None,
    );
}

#[test]
fn generator_comprehension_keeps_parens_in_binary_and_head() {
    // `for i => body` has precedence 0 and exposes struct literals in heads.
    assert_fmt_preserves_ast(
        r#"struct S { x: Int }
fn f() -> Int {
  let _ = (for i => a) + b
  let _ = (for i => x[i]) |> sum
  let _ = -(for i => a)
  if (for i => S { x: 1 }) { 1 } else { 2 }
  if (for i => S { x: 1 }) == (for i => S { x: 1 }) { 1 } else { 2 }
}"#,
    );
}

#[test]
fn comments_inside_declarations_after_prior_item_are_idempotent() {
    // Inter-item blank lines inserted by pass 1 must not trigger spurious
    // blank lines before comments inside the next declaration on pass 2.
    for src in [
        "let a = 1\neffect E {\n  // c\n  op() -> Int\n}\n",
        "let a = 1\ntrait T[x] {\n  // c\n  fn m(v: x) -> Int\n}\n",
        "let a = 1\nimpl T[Int] {\n  // c\n  fn m(v: Int) -> Int { v }\n}\n",
        "let a = 1\ntype Color =\n  // c\n  | Red\n  | Blue\n",
        "let a = 1\nstruct S {\n  x: Int,\n}\n  // c\n  invariant x > 0\n",
        "let a = 1\nfn f(x: Int) -> Int\n  // c\n  requires x > 0\n{\n  x\n}\n",
        "fn f(x: Int) -> Int {\n  let a = 1\n\n  match x {\n    // c\n    0 => 1,\n    _ => 2,\n  }\n}\n",
    ] {
        let out = assert_fmt_preserves_ast(src);
        assert!(out.contains("// c"), "comment lost:\n{out}");
    }
}

#[test]
fn struct_and_type_comments_stay_inside_body_and_are_idempotent() {
    // Comments inside or after the last field of a struct (or inside an
    // empty struct or type variant) must stay inside the declaration and be idempotent.
    for src in [
        "struct Point {\n  x: Int,\n  y // c\n  : Int,\n}\n",
        "struct Empty {\n  // c\n}\n",
        "struct Trail {\n  x: Int,\n  // c\n}\n",
        "struct Inv {\n  x: Int,\n  // inside\n} derive(Eq)\n  // before inv\n  invariant x > 0\n",
        "type Wrap = Mk(\n  // c\n  Int\n)\n",
    ] {
        let out = assert_fmt_preserves_ast(src);
        assert!(out.contains("//"), "comment lost:\n{out}");
    }
    let out = assert_fmt_preserves_ast("struct Trail {\n  x: Int,\n  // c\n}\n");
    assert_eq!(out, "struct Trail {\n  x: Int,\n  // c\n}\n");
    let empty = assert_fmt_preserves_ast("struct Empty {\n  // c\n}\n");
    assert_eq!(empty, "struct Empty {\n  // c\n}\n");
}

#[test]
fn type_comment_before_derive_is_idempotent() {
    for src in [
        "type Foo = A | B\n  // note\n  derive(Eq)\n",
        "type Foo = A | B // trailing\n  derive(Eq)\n",
        "type Foo = A | B\n  // before derive\n  derive(Eq)\n  // before inv\n  invariant true\n",
        "type Foo = A | B derive(Eq)\n  // before inv\n  invariant true\n",
        "type Foo = A | B\n  // before inv\n  invariant true\n",
    ] {
        let out = assert_fmt_preserves_ast(src);
        assert!(out.contains("//"), "comment lost:\n{out}");
    }
    let with_inv = assert_fmt_preserves_ast(
        "type Foo = A | B\n  // before derive\n  derive(Eq)\n  // before inv\n  invariant true\n",
    );
    let p_c1 = with_inv.find("// before derive").unwrap();
    let p_der = with_inv.find("derive(Eq)").unwrap();
    let p_c2 = with_inv.find("// before inv").unwrap();
    let p_inv = with_inv.find("invariant true").unwrap();
    assert!(p_c1 < p_der && p_der < p_c2 && p_c2 < p_inv, "wrong comment order:\n{with_inv}");
}

#[test]
fn meta_attr_negative_arg_comment_is_not_duplicated() {
    // `@tag(- // c\n 1)` must not embed `// c` in MetaArg.value and
    // duplicate it on every `ker fmt` pass.
    let src = "struct S {\n  @tag(- // c\n  1)\n  x: Int,\n}\n";
    let once = assert_fmt_preserves_ast(src);
    assert_eq!(once.matches("// c").count(), 1, "comment duplicated:\n{once}");
    assert!(once.contains("@tag(-1)"), "value corrupted:\n{once}");
}

// ---------------------------------------------------------------------------
// Seeded syntax generator + full-repository corpus formatter tests

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn pick(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }

    fn chance(&mut self, num: usize, den: usize) -> bool {
        self.pick(den) < num
    }

    fn choose<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.pick(items.len())]
    }
}

fn gen_row(rng: &mut Rng) -> String {
    match rng.pick(6) {
        0 => "Console".into(),
        1 => "{Stdout, Stderr}".into(),
        2 => "{Console | e}".into(),
        3 => "e".into(),
        4 => "{}".into(),
        _ => "State[Int]".into(),
    }
}

fn gen_ty(rng: &mut Rng, depth: usize) -> String {
    if depth == 0 {
        return (*rng.choose(&["Int", "Bool", "String", "Unit", "a", "_"])).into();
    }
    match rng.pick(8) {
        0 => (*rng.choose(&["Int", "Bool", "String", "Unit", "a"])).into(),
        1 => format!("({},)", gen_ty(rng, depth - 1)),
        2 => format!("({}, {})", gen_ty(rng, depth - 1), gen_ty(rng, depth - 1)),
        3 => format!("List[{}]", gen_ty(rng, depth - 1)),
        4 => {
            let ret = gen_ty(rng, depth - 1);
            let row = if rng.chance(1, 2) { format!(" ! {}", gen_row(rng)) } else { String::new() };
            let total = if rng.chance(1, 4) { "total " } else { "" };
            let ret_s = if !row.is_empty() && ret.contains("->") { format!("({ret})") } else { ret };
            match rng.pick(3) {
                0 => format!("{total}() -> {ret_s}{row}"),
                1 => format!("{total}({}) -> {ret_s}{row}", gen_ty(rng, depth - 1)),
                _ => format!("{total}({}, {}) -> {ret_s}{row}", gen_ty(rng, depth - 1), gen_ty(rng, depth - 1)),
            }
        }
        5 => format!("{{ x: {}, y: {} }}", gen_ty(rng, depth - 1), gen_ty(rng, depth - 1)),
        6 => "({})".into(),
        _ => format!("({} -> {})", gen_ty(rng, depth - 1), gen_ty(rng, depth - 1)),
    }
}

fn gen_pat(rng: &mut Rng, depth: usize) -> String {
    if depth == 0 {
        return (*rng.choose(&["_", "x", "y", "0", "-1", "true", "()", "None"])).into();
    }
    match rng.pick(7) {
        0 => (*rng.choose(&["_", "x", "0", "-1", "true", "()"])).into(),
        1 => format!("({},)", gen_pat(rng, depth - 1)),
        2 => format!("({}, {})", gen_pat(rng, depth - 1), gen_pat(rng, depth - 1)),
        3 => format!("Some({})", gen_pat(rng, depth - 1)),
        4 => format!("{} as whole", gen_pat(rng, depth - 1)),
        5 => format!("S {{ x: {}, .. }}", gen_pat(rng, depth - 1)),
        _ => format!("{{ a: {}, .. }}", gen_pat(rng, depth - 1)),
    }
}

fn gen_expr(rng: &mut Rng, depth: usize) -> String {
    if depth == 0 {
        return (*rng.choose(&[
            "x",
            "y",
            "0",
            "1",
            "-9223372036854775808",
            "true",
            "false",
            "()",
            "None",
            "\"hi\"",
            "r#\"a\\b\"#",
            "break",
            "continue",
            "(return)",
            "S { x: 1 }",
            "S {}",
            "[:]",
        ]))
        .into();
    }
    match rng.pick(22) {
        0..=2 => {
            let op = *rng.choose(&["|>", "or", "and", "==", "!=", "<", "<=", "+", "-", "*", "/", "%", "++", "@"]);
            let l = gen_expr(rng, depth - 1);
            let r = gen_expr(rng, depth - 1);
            format!("(({l}) {op} ({r}))")
        }
        3 => {
            let op = *rng.choose(&["-", "not "]);
            format!("({op}({}))", gen_expr(rng, depth - 1))
        }
        4 => {
            let f = gen_expr(rng, depth - 1);
            let a = gen_expr(rng, depth - 1);
            format!("(({f})({a}))")
        }
        5 => {
            let b = gen_expr(rng, depth - 1);
            let field = *rng.choose(&["x", "0", "1"]);
            format!("(({b}).{field})")
        }
        6 => {
            let b = gen_expr(rng, depth - 1);
            let idx = match rng.pick(3) {
                0 => gen_expr(rng, depth - 1),
                1 => format!("({},)", gen_expr(rng, depth - 1)),
                _ => format!("{}, {}", gen_expr(rng, depth - 1), gen_expr(rng, depth - 1)),
            };
            format!("(({b})[{idx}])")
        }
        7 => format!("(({})?)", gen_expr(rng, depth - 1)),
        8 => format!("(return ({}))", gen_expr(rng, depth - 1)),
        9 => format!("(assert ({}))", gen_expr(rng, depth - 1)),
        10 => format!("(for i => ({}))", gen_expr(rng, depth - 1)),
        11 => format!("[i, j => {}]", gen_expr(rng, depth - 1)),
        12 => format!("S {{ x: {} }}", gen_expr(rng, depth - 1)),
        13 => format!("S {{ ..s, x: {} }}", gen_expr(rng, depth - 1)),
        14 => format!("[({}): ({})]", gen_expr(rng, depth - 1), gen_expr(rng, depth - 1)),
        15 => format!("(({}) : {})", gen_expr(rng, depth - 1), gen_ty(rng, 1)),
        16 => format!("if ({}) {{ {} }} else {{ {} }}", gen_expr(rng, depth - 1), gen_expr(rng, depth - 1), gen_expr(rng, depth - 1)),
        17 => format!("while ({}) {{ {} }}", gen_expr(rng, depth - 1), gen_expr(rng, depth - 1)),
        18 => format!("for {} in ({}) {{ {} }}", gen_pat(rng, 1), gen_expr(rng, depth - 1), gen_expr(rng, depth - 1)),
        19 => {
            let p1 = gen_pat(rng, 1);
            let p2 = gen_pat(rng, 1);
            let b1 = if rng.chance(1, 2) { format!("{{ {} }}", gen_expr(rng, depth - 1)) } else { gen_expr(rng, depth - 1) };
            let b2 = gen_expr(rng, depth - 1);
            let guard = if rng.chance(1, 2) { format!(" if ({})", gen_expr(rng, depth - 1)) } else { String::new() };
            format!("match ({}) {{ {p1}{guard} => {b1}, {p2} => {b2} }}", gen_expr(rng, depth - 1))
        }
        20 => format!(
            "handle ({}) state st: Int = ({}) {{ return(v) => v, op(a) => resume(a), finally => st }}",
            gen_expr(rng, depth - 1),
            gen_expr(rng, depth - 1)
        ),
        _ => match rng.pick(4) {
            0 => ["((c.f)(x))", "(x |> (c.f))"][rng.pick(2)].into(),
            1 => "((resume)(x))".into(),
            2 => format!("({},)", gen_expr(rng, depth - 1)),
            _ => format!("fn(p: Int) {{ {} }}", gen_expr(rng, depth - 1)),
        },
    }
}

fn gen_item(rng: &mut Rng, idx: usize) -> String {
    let lead_comment = if rng.chance(1, 3) { format!("// item {idx}\n") } else { String::new() };
    let inner_c = |rng: &mut Rng, tag: &str| {
        if rng.chance(1, 2) { format!("  // {tag}\n") } else { String::new() }
    };
    let body = match rng.pick(10) {
        0 => {
            // Function with optional attrs, return fn type + row, contracts, comments.
            let attr = if rng.chance(1, 3) { "@tco\n" } else { "" };
            let ret = gen_ty(rng, 2);
            let has_row = rng.chance(1, 2);
            let ret_s = if has_row && ret.contains("->") { format!("({ret})") } else { ret };
            let row = if has_row { format!(" ! {}", gen_row(rng)) } else { String::new() };
            let contract = if rng.chance(1, 2) {
                format!("\n{}  requires ({})\n", inner_c(rng, "req"), gen_expr(rng, 1))
            } else {
                String::new()
            };
            let s1 = gen_expr(rng, 2);
            let s2 = gen_expr(rng, 2);
            let trail_semi = if rng.chance(1, 4) { ";" } else { "" };
            format!("{attr}fn f{idx}(x: Int, y: Int = 1) -> {ret_s}{row}{contract} {{\n{}  let _ = {s1}\n  {s2}{trail_semi}\n}}", inner_c(rng, "body"))
        }
        1 => {
            // Expression-bodied fn
            format!("fn e{idx}(x: Int) = {}", gen_expr(rng, 2))
        }
        2 => {
            // Struct with optional meta attrs, comments inside/after fields, derive, invariant.
            let meta = if rng.chance(1, 2) {
                if rng.chance(1, 2) { "@tag(- // mc\n  1) " } else { "@codec(rename = \"id\") " }
            } else {
                ""
            };
            let field_c = if rng.chance(1, 3) { " // fc\n  " } else { "" };
            let trail_c = inner_c(rng, "st_trail");
            let inv = if rng.chance(1, 2) {
                format!("\n{}  invariant ({})", inner_c(rng, "inv"), gen_expr(rng, 1))
            } else {
                String::new()
            };
            if rng.chance(1, 5) {
                format!("struct S{idx} {{\n{trail_c}}}{inv}")
            } else {
                format!("struct S{idx} {{\n{}  {meta}a: Int,\n  b{field_c}: Int,\n{trail_c}}} derive(Eq){inv}", inner_c(rng, "st_head"))
            }
        }
        3 => {
            // Type declaration with comments and optional invariant.
            let vc = if rng.chance(1, 2) { "\n  // vc\n  " } else { "" };
            let inv = if rng.chance(1, 2) { format!("\n  invariant ({})", gen_expr(rng, 1)) } else { String::new() };
            format!("type T{idx} =\n{}  | A{idx}({vc}Int)\n  | @tag(2) B{idx} {{}}{inv}", inner_c(rng, "ty_head"))
        }
        4 => {
            // Effect with function return type + outer row + law.
            let ret = gen_ty(rng, 2);
            let ret_s = if ret.contains("->") { format!("({ret})") } else { ret };
            let law = if rng.chance(1, 2) {
                format!("\n  law l{idx}(x: Int) requires ({}) {{ x == x }}", gen_expr(rng, 1))
            } else {
                String::new()
            };
            format!("effect E{idx} {{\n{}  op{idx}(x: Int) -> {ret_s} ! {}{law}\n}}", inner_c(rng, "eff"), gen_row(rng))
        }
        5 => {
            // Trait with method returning fn type + row, and law with requires.
            let ret = gen_ty(rng, 2);
            let ret_s = if ret.contains("->") { format!("({ret})") } else { ret };
            let guard = gen_expr(rng, 1);
            format!(
                "trait Tr{idx}[a] {{\n{}  fn m{idx}(x: a) -> {ret_s} ! {}\n  law law{idx}(x: a) requires ({guard}) {{ m{idx}(x) == m{idx}(x) }}\n}}",
                inner_c(rng, "tr"),
                gen_row(rng)
            )
        }
        6 => {
            // Impl with optional @unlawful and comments.
            let unl = if rng.chance(1, 2) { "@unlawful(\"demo\")\n" } else { "" };
            format!("{unl}impl Tr0[Int] {{\n{}  fn m0(x: Int) -> Int {{ {} }}\n}}", inner_c(rng, "imp"), gen_expr(rng, 1))
        }
        7 => {
            // Extern "C" block with fn return type + row + optional alias.
            let ret = gen_ty(rng, 2);
            let ret_s = if ret.contains("->") { format!("({ret})") } else { ret };
            let alias = if rng.chance(1, 2) { " = \"c_sym\"" } else { "" };
            format!("extern \"C\" {{\n{}  fn cfn{idx}(x: Int) -> {ret_s}{alias} ! Foreign\n}}", inner_c(rng, "ext"))
        }
        8 => {
            // Top-level let (including bare return / expressions before attributed items).
            format!("let c{idx} = {}", gen_expr(rng, 2))
        }
        _ => {
            // Alias (type or row).
            if rng.chance(1, 2) {
                format!("alias A{idx} = {}", gen_ty(rng, 2))
            } else {
                format!("alias R{idx}[e] = {{Console | e}}")
            }
        }
    };
    format!("{lead_comment}{body}")
}

#[test]
fn generated_programs_parse_preserve_ast_and_are_idempotent() {
    let mut rng = Rng(0x2026_1216_feed_cafe);
    for case in 0..250 {
        let n_items = 2 + rng.pick(4);
        let mut parts = Vec::with_capacity(n_items);
        for i in 0..n_items {
            parts.push(gen_item(&mut rng, i));
        }
        let src = parts.join("\n") + "\n";
        // Verify the generator itself produced syntactically valid Ker, then
        // check: (1) fmt output parses, (2) AST is identical, (3) fmt(fmt) == fmt.
        let mut next = 0;
        let parsed = parser::parse_module(&src, SourceId(0), &mut next);
        assert!(
            !parsed.diagnostics.iter().any(|d| d.is_error()),
            "generator case {case} did not parse: {:?}\n{src}",
            parsed.diagnostics
        );
        assert_fmt_preserves_ast(&src);
    }
}

#[test]
fn all_repo_ker_files_parse_preserve_ast_and_are_idempotent() {
    // Run on a 32 MiB stack matching `ker` main(), so deeply nested files reach
    // `MAX_PARSE_DEPTH` cleanly even in unoptimized debug builds.
    std::thread::Builder::new()
        .stack_size(32 * 1024 * 1024)
        .spawn(run_all_repo_ker_files)
        .unwrap()
        .join()
        .unwrap();
}

fn run_all_repo_ker_files() {
    use std::path::{Path, PathBuf};

    fn collect(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else { return };
        let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
        paths.sort();
        for p in paths {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if p.is_dir() {
                if matches!(name, ".git" | "target") {
                    continue;
                }
                collect(&p, out);
            } else if name.ends_with(".ker") && name != "trust.ker" {
                out.push(p);
            }
        }
    }

    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    collect(root, &mut files);
    assert!(files.len() >= 150, "expected >=150 .ker files, found {}", files.len());

    let mut checked = 0usize;
    for path in &files {
        let rel = path.strip_prefix(root).unwrap().to_string_lossy();
        let src = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{rel}: {e}"));
        let mut next = 0;
        let parsed = parser::parse_module(&src, SourceId(0), &mut next);
        if parsed.diagnostics.iter().any(|d| d.is_error()) {
            // Intentional parse errors only live here.
            assert!(
                rel.starts_with("tests/rc") || rel.starts_with("course/exercises/"),
                "unexpected parse error in repo file {rel}: {:?}",
                parsed.diagnostics
            );
            continue;
        }
        let before = parse_normalized_ast(&src);
        let once = fmt::format_source(&src).unwrap_or_else(|d| panic!("fmt pass 1 failed on {rel}: {d:?}"));
        let after = parse_normalized_ast(&once);
        assert_eq!(before, after, "AST changed after formatting {rel}");
        let twice = fmt::format_source(&once).unwrap_or_else(|d| panic!("fmt pass 2 failed on {rel}: {d:?}"));
        assert_eq!(once, twice, "formatter not idempotent on {rel}");
        checked += 1;
    }
    assert!(checked >= 150, "expected >=150 parseable .ker files, checked {checked}");
}
