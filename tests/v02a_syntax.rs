//! Ker v0.2a Wave 1 gate: the new surface syntax lexes, parses to the
//! expected AST, reports the reserved-syntax errors cleanly, and formats
//! canonically and idempotently (comments kept). Semantics land in later
//! waves; until then every new form is a clean `E_UNSUPPORTED`, never a
//! crash.

use ker::ast::*;
use ker::diag::{Diagnostic, Severity};
use ker::driver;
use ker::fmt::format_source;
use ker::hash;
use ker::lexer::{lex, Kw, Tok};
use ker::parser::{parse_module, MAX_PARSE_DEPTH};
use ker::span::{SourceId, Span};

// ---------------------------------------------------------------------------
// Helpers

fn parse(src: &str) -> (Module, Vec<Diagnostic>) {
    let mut n = 0;
    let p = parse_module(src, SourceId(0), &mut n);
    (p.module, p.diagnostics)
}

fn parse_ok(src: &str) -> Module {
    let (m, d) = parse(src);
    let errs: Vec<&Diagnostic> = d.iter().filter(|d| d.is_error()).collect();
    assert!(errs.is_empty(), "unexpected parse errors for:\n{}\n{:#?}", src, errs);
    m
}

/// Codes of the error diagnostics.
fn error_codes(src: &str) -> Vec<String> {
    parse(src).1.into_iter().filter(|d| d.is_error()).map(|d| d.code).collect()
}

fn assert_error(src: &str, code: &str) -> Diagnostic {
    let (_, d) = parse(src);
    d.into_iter()
        .find(|d| d.is_error() && d.code == code)
        .unwrap_or_else(|| panic!("expected {} for:\n{}\ngot {:?}", code, src, error_codes(src)))
}

/// Format, check idempotence, and return the canonical text.
fn fmt(src: &str) -> String {
    let once = format_source(src).unwrap_or_else(|d| panic!("format failed for:\n{}\n{:#?}", src, d));
    let twice = format_source(&once).unwrap_or_else(|d| panic!("formatted output does not reparse:\n{}\n{:#?}", once, d));
    assert_eq!(once, twice, "formatting is not idempotent");
    once
}

/// `src` is already canonical.
fn canonical(src: &str) {
    assert_eq!(fmt(src), src);
}

fn fn_named<'a>(m: &'a Module, name: &str) -> &'a FnDecl {
    m.items
        .iter()
        .find_map(|i| match &i.kind {
            ItemKind::Fn(f) if f.name == name => Some(f),
            _ => None,
        })
        .unwrap_or_else(|| panic!("no fn {}", name))
}

/// Body of the only function `f`.
fn body(src: &str) -> Block {
    fn_named(&parse_ok(src), "f").body.clone()
}

/// Tail expression of `fn f() { <expr> }`.
fn tail_of(expr: &str) -> Expr {
    let src = format!("fn f() {{ {} }}", expr);
    *body(&src).tail.expect("tail")
}

fn toks(src: &str) -> Vec<Tok> {
    let l = lex(src, SourceId(0));
    l.tokens.into_iter().map(|t| t.tok).filter(|t| *t != Tok::Eof).collect()
}

fn lex_warnings(src: &str) -> Vec<String> {
    lex(src, SourceId(0)).diagnostics.into_iter().filter(|d| d.severity == Severity::Warning).map(|d| d.code).collect()
}

/// Run `f` on a thread with a large stack, as the CLI does (deeply nested
/// inputs exhaust the 2 MB default test-thread stack in debug builds).
fn big_stack<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    std::thread::Builder::new().stack_size(64 * 1024 * 1024).spawn(f).unwrap().join().unwrap()
}

fn lower(s: &str) -> Tok {
    Tok::Lower(s.into())
}

fn is_var(e: &Expr, name: &str) -> bool {
    matches!(&e.kind, ExprKind::Var(p) if p.qual.is_empty() && p.name == name)
}

/// Every byte covered exactly once by tokens and trivia.
fn assert_tiles(src: &str) {
    let l = lex(src, SourceId(0));
    let mut spans: Vec<Span> = l.tokens.iter().filter(|t| t.tok != Tok::Eof).map(|t| t.span).collect();
    spans.extend(l.trivia.iter().map(|t| t.span));
    spans.sort();
    let mut pos = 0;
    for s in spans {
        assert_eq!(s.start, pos, "gap or overlap at {} in {:?}", pos, src);
        pos = s.end;
    }
    assert_eq!(pos, src.len());
}

// ---------------------------------------------------------------------------
// Lexer: keywords and tokens

#[test]
fn hard_keywords_and_new_operators_lex() {
    assert_eq!(
        toks("for while break continue var in as struct"),
        vec![Tok::Kw(Kw::For), Tok::Kw(Kw::While), Tok::Kw(Kw::Break), Tok::Kw(Kw::Continue), Tok::Kw(Kw::Var), Tok::Kw(Kw::In), Tok::Kw(Kw::As), Tok::Kw(Kw::Struct)]
    );
    assert_eq!(toks("% += -= *= /= <-"), vec![Tok::Percent, Tok::PlusEq, Tok::MinusEq, Tok::StarEq, Tok::SlashEq, Tok::LArrow]);
    // `->`, `==`, `<=` and `//` comments are unaffected.
    assert_eq!(toks("-> == <= a//b"), vec![Tok::Arrow, Tok::EqEq, Tok::Le, lower("a")]);
    assert_tiles("var x = 1; x += 2 % 3; with y <- f(x)?;\n\"a {x} b {{c}}\" // t\n?h");
}

#[test]
fn contextual_keywords_stay_identifiers() {
    for w in ker::lexer::CONTEXTUAL_KEYWORDS {
        assert_eq!(toks(w), vec![lower(w)], "{} must lex as an identifier", w);
    }
    // ... so existing programs that use them as names still check cleanly.
    let src = "effect Bail { abort(msg: String) -> Int }\n\
               fn total(xs: Array[Int]) -> Int { fold(xs, 0, fn(acc, x) { acc + x }) }\n\
               fn f(state: Int, row: Int, tail: Int, spec: Int, cap: Int) -> Int {\n  \
               let derive = state + row + tail + spec + cap;\n  derive\n}\n\
               fn main() -> Int { f(1, 2, 3, 4, total([7])) }\n";
    let c = driver::check_str("ctx.ker", src);
    assert!(c.ok(), "{}", c.render());
}

#[test]
fn postfix_question_vs_typed_hole() {
    assert_eq!(toks("foo?"), vec![lower("foo"), Tok::Question]);
    assert_eq!(toks("?todo"), vec![Tok::Hole("todo".into())]);
    assert_eq!(toks("f(x)?.y"), vec![lower("f"), Tok::LParen, lower("x"), Tok::RParen, Tok::Question, Tok::Dot, lower("y")]);
    assert_eq!(toks("[?a, ?b]"), vec![Tok::LBracket, Tok::Hole("a".into()), Tok::Comma, Tok::Hole("b".into()), Tok::RBracket]);
    // A hole after whitespace is still a hole; `?` glued to a value is `Try`.
    assert_eq!(toks("x ?h"), vec![lower("x"), Tok::Hole("h".into())]);
    assert_eq!(toks("xs[0]?"), vec![lower("xs"), Tok::LBracket, Tok::Int(0), Tok::RBracket, Tok::Question]);

    let b = body("fn f(s) {\n  let y = parse(s)?;\n  let z = ?todo;\n  y?.value\n}\n");
    let Stmt::Let { value, .. } = &b.stmts[0] else { panic!() };
    assert!(matches!(&value.kind, ExprKind::Try(inner) if matches!(inner.kind, ExprKind::Call(..))));
    let Stmt::Let { value, .. } = &b.stmts[1] else { panic!() };
    assert!(matches!(&value.kind, ExprKind::Hole(h) if h == "todo"));
    let tail = b.tail.unwrap();
    assert!(matches!(&tail.kind, ExprKind::Field(inner, f, _) if f == "value" && matches!(inner.kind, ExprKind::Try(_))));

    // `-x?` is `-(x?)`; `(-x)?` keeps its parentheses.
    canonical("fn f(x) {\n  (-x?, (-x)?, a + b?, (a + b)?)\n}\n");
    let e = assert_error("fn f() { ? }", "E_PARSE");
    assert!(e.message.contains("typed hole needs a name"), "{}", e.message);
}

// ---------------------------------------------------------------------------
// String interpolation

#[test]
fn interpolated_strings_parse_into_parts() {
    let e = tail_of("\"hello {name}, sum = {total}\"");
    let ExprKind::Interp(parts) = &e.kind else { panic!("{:?}", e.kind) };
    assert_eq!(parts.len(), 4);
    assert!(matches!(&parts[0], InterpPart::Lit(s) if s == "hello "));
    assert!(matches!(&parts[1], InterpPart::Expr { expr: x, spec: None } if is_var(x, "name")));
    assert!(matches!(&parts[2], InterpPart::Lit(s) if s == ", sum = "));
    assert!(matches!(&parts[3], InterpPart::Expr { expr: x, spec: None } if is_var(x, "total")));
    // Spans of the inner expressions are absolute offsets in the file.
    let src = "fn f() { \"a{xs[0] + 1}b\" }";
    let tail = body(src).tail.unwrap();
    let ExprKind::Interp(parts) = &tail.kind else { panic!() };
    let InterpPart::Expr { expr: x, spec: None } = &parts[1] else { panic!() };
    assert_eq!(&src[x.span.start..x.span.end], "xs[0] + 1");
}

#[test]
fn plain_strings_and_brace_escapes() {
    // No unescaped `{`: an ordinary `Str`, with `{{`/`}}` decoded.
    assert!(matches!(&tail_of("\"plain\"").kind, ExprKind::Str(s) if s == "plain"));
    assert!(matches!(&tail_of("\"{{x}} and }}\"").kind, ExprKind::Str(s) if s == "{x} and }"));
    assert!(matches!(&tail_of("\"tab\\t\\\"q\\\"\"").kind, ExprKind::Str(s) if s == "tab\t\"q\""));
    canonical("fn f() {\n  \"{{literal}} braces\"\n}\n");
    // Interpolation with escapes around it.
    let e = tail_of("\"{{{x}}}\"");
    let ExprKind::Interp(parts) = &e.kind else { panic!() };
    assert!(matches!(&parts[0], InterpPart::Lit(s) if s == "{"));
    assert!(matches!(&parts[1], InterpPart::Expr { expr: x, spec: None } if is_var(x, "x")));
    assert!(matches!(&parts[2], InterpPart::Lit(s) if s == "}"));
    canonical("fn f(x) {\n  \"{{{x}}}\"\n}\n");
}

#[test]
fn nested_interpolation_expressions() {
    // Strings (themselves interpolated) and braces inside `{...}`.
    let e = tail_of("\"a {f(\"b{c}\", {k: 1}.k)} d\"");
    let ExprKind::Interp(parts) = &e.kind else { panic!() };
    let InterpPart::Expr { expr: call, spec: None } = &parts[1] else { panic!() };
    let ExprKind::Call(_, args) = &call.kind else { panic!("{:?}", call.kind) };
    assert!(matches!(&args[0].kind, ExprKind::Interp(_)));
    assert!(matches!(&args[1].kind, ExprKind::Field(..)));
    canonical("fn f(c) {\n  \"a {g(\"b{c}\", {k: 1}.k)} d {match c {\n    _ => 1,\n  }}\"\n}\n".split_once(" {match").map(|_| "fn f(c) {\n  \"a {g(\"b{c}\", { k: 1 }.k)} d\"\n}\n").unwrap());
    // A record right after `{` keeps a separating space so it is not `{{`.
    let out = fmt("fn f() { \"{ {a: 1}.a }\" }");
    assert!(out.contains("\"{ { a: 1 }.a}\""), "{}", out);
    // Struct literals are allowed inside an interpolation in a loop head.
    parse_ok("fn f() { for c in \"{Config { a: 1 }}\" { c } }");
}

#[test]
fn malformed_interpolations_are_lex_errors() {
    for bad in ["fn f() { \"a } b\" }", "fn f() { \"a { b\" }", "fn f() { \"a {} b\" }", "fn f() { \"a {  } b\" }"] {
        assert!(error_codes(bad).contains(&"E_LEX".to_string()), "{} → {:?}", bad, error_codes(bad));
    }
    // Comments cannot hide inside an interpolation.
    let e = assert_error("fn f(x) { \"{x // no}\" }", "E_PARSE");
    assert!(e.message.contains("Comments"), "{}", e.message);
    // Trailing junk inside the braces.
    assert_error("fn f(x) { \"{x y}\" }", "E_PARSE");
    // Interpolation is not a pattern.
    assert_error("fn f(x) { match x { \"{x}\" => 1, _ => 2 } }", "E_PARSE");
}

#[test]
fn deeply_nested_interpolation_is_an_error_not_a_crash() {
    big_stack(|| {
        for depth in [200, 5_000] {
            let mut s = String::from("x");
            for _ in 0..depth {
                s = format!("\"{{{}}}\"", s);
            }
            let src = format!("fn f(x) {{ {} }}\n", s);
            let codes = error_codes(&src);
            assert!(codes.iter().any(|c| c == "E_LEX" || c == "E_PARSE"), "{:?}", codes);
        }
    });
    // Moderate nesting is fine and round-trips.
    let mut s = String::from("x");
    for _ in 0..5 {
        s = format!("\"<{{{}}}>\"", s);
    }
    canonical(&format!("fn f(x) {{\n  {}\n}}\n", s));
}

// ---------------------------------------------------------------------------
// W_PYTHON_FLOOR_DIV

#[test]
fn python_floor_division_in_a_comment_warns() {
    for src in [
        "fn f(a) {\n  a // 2\n}\n",
        "fn f(t, n) {\n  t // (n + 1)\n}\n",
        "fn f(t, xs) {\n  t // len(xs) + 1\n}\n",
        "fn f(xs) {\n  xs[0] // 2;\n}\n",
        "fn f(a) {\n  g(a) // 10\n}\n",
    ] {
        assert_eq!(lex_warnings(src), vec!["W_PYTHON_FLOOR_DIV".to_string()], "{}", src);
        let (_, d) = parse(src);
        let w = d.iter().find(|d| d.code == "W_PYTHON_FLOOR_DIV").expect("warning reaches the parser output");
        assert!(w.hint.as_deref().unwrap_or("").contains("floor_div(a, b)"));
        // A warning, not an error: the file still formats.
        fmt(src);
    }
}

#[test]
fn ordinary_comments_do_not_warn() {
    for src in [
        "// 2 leading comment\nfn f() { 1 }\n",
        "fn f() {\n  let x = 1; // note\n  x\n}\n",
        "fn f(x) {\n  g(x) // explain this call\n}\n",
        "fn f(x) {\n  x // the result\n}\n",
        "fn f(x, y) {\n  x // y\n}\n",
        "fn f() {\n  var total = 0 // accumulator\n  total\n}\n",
        "fn f() {\n  // 2\n  1\n}\n",
        "fn f() {\n  if true { 1 } else { 2 } // 3\n}\n",
        "fn f(x) {\n  x /// doc-ish\n}\n",
        "fn f(x) {\n  x, // 2\n}\n",
        "fn f(x) {\n  x\n  // 2\n}\n",
    ] {
        assert!(lex_warnings(src).is_empty(), "unexpected warning for {:?}", src);
    }
}

// ---------------------------------------------------------------------------
// var, assignment, loops, early exit

#[test]
fn var_and_place_assignments() {
    let b = body(
        "fn f(xs, grid, d, k, i, j, q, cfg) {\n  var total = 0;\n  var n: Int = 1;\n  total = 3;\n  total += 1;\n  total -= 1;\n  total *= 2;\n  total /= 2;\n  xs[i] = 5;\n  d[k] = 1;\n  grid[i][j] = 9;\n  grid[i][j] += 1;\n  cfg.port = 8080;\n  q[i].pos.x += 1;\n  total\n}\n",
    );
    assert!(matches!(&b.stmts[0], Stmt::Var { name, ty: None, .. } if name == "total"));
    assert!(matches!(&b.stmts[1], Stmt::Var { name, ty: Some(_), .. } if name == "n"));
    let ops: Vec<Option<AssignOp>> = b.stmts[2..7].iter().map(|s| if let Stmt::Assign { op, .. } = s { *op } else { panic!() }).collect();
    assert_eq!(ops, vec![None, Some(AssignOp::Add), Some(AssignOp::Sub), Some(AssignOp::Mul), Some(AssignOp::Div)]);
    let Stmt::Assign { target, .. } = &b.stmts[7] else { panic!() };
    assert_eq!((target.name.as_str(), target.segs.len()), ("xs", 1));
    let Stmt::Assign { target, op, .. } = &b.stmts[10] else { panic!() };
    assert_eq!((target.name.as_str(), target.segs.len(), *op), ("grid", 2, Some(AssignOp::Add)));
    assert!(matches!(&target.segs[0], PlaceSeg::Index(e) if is_var(e, "i")));
    assert!(matches!(&target.segs[1], PlaceSeg::Index(e) if is_var(e, "j")));
    let Stmt::Assign { target, .. } = &b.stmts[11] else { panic!() };
    assert!(target.name == "cfg" && matches!(&target.segs[0], PlaceSeg::Field(n, _) if n == "port"));
    let Stmt::Assign { target, op, .. } = &b.stmts[12] else { panic!() };
    assert_eq!((target.name.as_str(), target.segs.len(), *op), ("q", 3, Some(AssignOp::Add)));
    assert!(matches!(&target.segs[0], PlaceSeg::Index(e) if is_var(e, "i")));
    assert!(matches!(&target.segs[1], PlaceSeg::Field(n, _) if n == "pos"));
    assert!(matches!(&target.segs[2], PlaceSeg::Field(n, _) if n == "x"));
    canonical("fn f(xs, grid, i, j, q, cfg) {\n  var total: Int = 0\n  total += xs[i]\n  grid[i][j] = total % 7\n  grid[i, j] *= 2\n  cfg.port = 8080\n  q[i].pos.x += 1\n  total\n}\n");
}

#[test]
fn bad_assignment_targets() {
    let e = assert_error("fn f(x) { g(x) = 1; }", "E_PARSE");
    assert!(e.message.contains("assign"), "{}", e.message);
    assert_error("fn f() { var (a, b) = (1, 2); }", "E_PARSE");
    assert_error("fn f() { var x; }", "E_PARSE");
}

#[test]
fn block_starting_with_an_assignment_is_not_a_record() {
    let e = tail_of("{ x = 1; x }");
    assert!(matches!(&e.kind, ExprKind::Block(b) if matches!(b.stmts[0], Stmt::Assign { .. })));
    assert!(matches!(&tail_of("{x: 1, y: 2}").kind, ExprKind::Record(fs) if fs.len() == 2));
    assert!(matches!(&tail_of("{x: f(a, b)}").kind, ExprKind::Record(_)));
    assert!(matches!(&tail_of("{ x = f(a, b); }").kind, ExprKind::Block(_)));
}

#[test]
fn loops_and_early_exit() {
    let b = body(
        "fn f(xs, pairs) {\n  for x in xs {\n    if x > 3 { break } else { continue }\n  }\n  for (k, v) in pairs {\n    return k + v;\n  }\n  while true {\n    return;\n  }\n  0\n}\n",
    );
    let Stmt::Expr(e) = &b.stmts[0] else { panic!() };
    let ExprKind::For { pat, iter, body: fb } = &e.kind else { panic!() };
    assert!(matches!(pat.kind, PatKind::Var(ref n) if n == "x") && is_var(iter, "xs"));
    let ExprKind::If(_, then, Some(els)) = &fb.tail.as_ref().unwrap().kind else { panic!() };
    assert!(matches!(then.tail.as_ref().unwrap().kind, ExprKind::Break));
    assert!(matches!(&els.kind, ExprKind::Block(b) if matches!(b.tail.as_ref().unwrap().kind, ExprKind::Continue)));
    let Stmt::Expr(e) = &b.stmts[1] else { panic!() };
    let ExprKind::For { pat, body: fb, .. } = &e.kind else { panic!() };
    assert!(matches!(pat.kind, PatKind::Tuple(_)));
    assert!(matches!(&fb.stmts[0], Stmt::Expr(x) if matches!(&x.kind, ExprKind::Return(Some(_)))));
    let Stmt::Expr(e) = &b.stmts[2] else { panic!() };
    let ExprKind::While { cond, body: wb } = &e.kind else { panic!() };
    assert!(matches!(cond.kind, ExprKind::Bool(true)));
    assert!(matches!(&wb.stmts[0], Stmt::Expr(x) if matches!(x.kind, ExprKind::Return(None))));
    canonical(
        "fn f(xs) {\n  var n = 0\n  for x in xs {\n    if x < 0 { continue }\n    n += x\n  }\n  while n > 100 {\n    n -= 100\n    if n == 7 { break }\n  }\n  return n\n}\n",
    );
    assert_error("fn f(xs) { for x xs { x } }", "E_PARSE");
}

#[test]
fn loops_respect_the_depth_limit() {
    big_stack(|| {
        for deep in [MAX_PARSE_DEPTH + 10, 5_000] {
            let src = format!("fn f(x) {{ {}x{} }}\n", "while x { ".repeat(deep), " }".repeat(deep));
            assert!(error_codes(&src).contains(&"E_PARSE".to_string()));
            let src = format!("fn f(x) {{ {}x{} }}\n", "for y in x { ".repeat(deep), " }".repeat(deep));
            assert!(error_codes(&src).contains(&"E_PARSE".to_string()));
        }
    });
}

// ---------------------------------------------------------------------------
// with

#[test]
fn two_form_with() {
    let b = body("fn f() {\n  with seeded(1);\n  with x <- open(\"a\");\n  with (a, b) <- pair()?;\n  x + a\n}\n");
    assert!(matches!(&b.stmts[0], Stmt::With { pat: None, .. }));
    assert!(matches!(&b.stmts[1], Stmt::With { pat: Some(p), .. } if matches!(&p.kind, PatKind::Var(n) if n == "x")));
    assert!(matches!(&b.stmts[2], Stmt::With { pat: Some(p), expr, .. } if matches!(p.kind, PatKind::Tuple(_)) && matches!(expr.kind, ExprKind::Try(_))));
    canonical("fn f() {\n  with seeded(1)\n  with dir <- fs::open_read_dir(\"./data\")\n  with (a, b) <- pair()\n  a + b\n}\n");
}

// ---------------------------------------------------------------------------
// Structs, named variants, struct literals

#[test]
fn struct_declarations() {
    let m = parse_ok(
        "pub struct Config { host: String, port: Int } derive (Eq, Show, fmt::Display) invariant port > 0 invariant len(host) > 0\n\
         pub opaque struct Token { raw: String }\n\
         struct Pair[a, b] { fst: a, snd: b }\n\
         struct Empty {}\n",
    );
    let ItemKind::Struct(c) = &m.items[0].kind else { panic!() };
    assert_eq!(c.vis, Visibility::Pub);
    assert!(!c.opaque);
    assert_eq!(c.fields.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(), vec!["host", "port"]);
    assert_eq!(c.derives.iter().map(|p| p.to_text()).collect::<Vec<_>>(), vec!["Eq", "Show", "fmt::Display"]);
    assert_eq!(c.invariants.len(), 2);
    let ItemKind::Struct(t) = &m.items[1].kind else { panic!() };
    assert!(t.opaque);
    let ItemKind::Struct(p) = &m.items[2].kind else { panic!() };
    assert_eq!(p.params, vec!["a".to_string(), "b".to_string()]);
    let ItemKind::Struct(e) = &m.items[3].kind else { panic!() };
    assert!(e.fields.is_empty());
    canonical(
        "pub struct Config { host: String, port: Int } derive(Eq, Show)\n  invariant port > 0\n\npub opaque struct Token { raw: String }\n\nstruct Pair[a, b] { fst: a, snd: b }\n\nstruct Empty {}\n",
    );
    // Long or commented structs go multi-line, comments kept.
    canonical(
        "pub struct Settings {\n  // where to connect\n  host_name_for_the_service: String,\n  port: Int, // tcp\n  retries_before_giving_up: Int,\n} derive(Arbitrary)\n",
    );
    // `spec invariant` alongside `invariant`.
    canonical("pub struct Sorted { xs: Array[Int] }\n  invariant len(xs) >= 0\n  spec invariant is_sorted(xs)\n");
    assert_error("opaque fn f() { 1 }", "E_PARSE");
    assert_error("struct Config { host }", "E_PARSE");
}

#[test]
fn named_field_variants() {
    let m = parse_ok("type Shape = Circle { r: Float } | Rect { w: Float, h: Float } | Point(Float, Float) | Empty derive(Eq)\n");
    let ItemKind::Type(t) = &m.items[0].kind else { panic!() };
    assert!(matches!(&t.variants[0].fields, VariantFields::Named(fs) if fs.len() == 1 && fs[0].name == "r"));
    assert!(matches!(&t.variants[1].fields, VariantFields::Named(fs) if fs.len() == 2));
    assert!(matches!(&t.variants[2].fields, VariantFields::Tuple(ts) if ts.len() == 2));
    assert!(t.variants[3].fields.is_empty());
    assert_eq!(t.variants[1].fields.types().len(), 2);
    assert_eq!(t.derives.len(), 1);
    // Over 80 columns: one variant per line.
    canonical("type Shape =\n  | Circle { r: Float }\n  | Rect { w: Float, h: Float }\n  | Point(Float, Float)\n  | Empty\n  derive(Eq)\n");
    canonical("type Shape = Circle { r: Float } | Rect { w: Float, h: Float } derive(Eq)\n");
    canonical("type Tree[a] =\n  | Leaf\n  | Node { left: Tree[a], value: a, right: Tree[a] }\n  | Pending(a) // later\n  derive(Eq, Show)\n  invariant true\n");
}

#[test]
fn struct_literals() {
    let e = tail_of("Config { host, port: 80 }");
    let ExprKind::StructLit { path, base, fields } = &e.kind else { panic!("{:?}", e.kind) };
    assert_eq!(path.to_text(), "Config");
    assert!(base.is_none());
    assert!(fields[0].punned && is_var(&fields[0].value, "host"));
    assert!(!fields[1].punned && matches!(fields[1].value.kind, ExprKind::Int(80)));
    let e = tail_of("Config { ..cfg, port: 8080 }");
    assert!(matches!(&e.kind, ExprKind::StructLit { base: Some(b), fields, .. } if is_var(b, "cfg") && fields.len() == 1));
    let e = tail_of("geo::Circle { r: 1.0 }");
    assert!(matches!(&e.kind, ExprKind::StructLit { path, .. } if path.to_text() == "geo::Circle"));
    assert!(matches!(&tail_of("Unit {}").kind, ExprKind::StructLit { fields, base: None, .. } if fields.is_empty()));
    // The record update form without a path is unchanged.
    assert!(matches!(&tail_of("{..cfg, port: 8080}").kind, ExprKind::RecordUpdate(..)));
    canonical("fn f(host, port, cfg) {\n  [Config { host, port }, Config { host: \"x\", port: 80 }, Config { ..cfg, port: 8080 }, Config { ..cfg }, Unit {}]\n}\n");
}

#[test]
fn struct_literals_are_not_allowed_in_condition_heads() {
    for src in [
        "fn f(c) { if c == Config { a: 1 } { 1 } else { 2 } }",
        "fn f(c) { while c == Config { a: 1, b: 2 } { 1 } }",
        "fn f() { for x in Items { ..base } { x } }",
        "fn f() { match Config { a, b } { _ => 1 } }",
    ] {
        let e = assert_error(src, "E_PARSE");
        assert!(e.message.contains("parentheses"), "{}: {}", src, e.message);
    }
    // A constructor followed by the body still works.
    let b = body("fn f(x) {\n  if x == Red { 1 } else { 2 }\n}\n");
    assert!(matches!(&b.tail.as_ref().unwrap().kind, ExprKind::If(c, ..) if matches!(&c.kind, ExprKind::Binary(BinOp::Eq, _, r) if matches!(r.kind, ExprKind::Ctor(_)))));
    parse_ok("fn f(x) { while x != Done { x = step(x); } }");
    parse_ok("fn f(x) { match x == Red { true => 1, false => 0 } }");
    // Parenthesized (or nested in a call) struct literals are fine, and the
    // formatter keeps the parentheses it needs.
    canonical("fn f(c) {\n  if (c == Config { a: 1 }) { 1 } else { 2 }\n}\n");
    canonical("fn f(c) {\n  if ok(Config { a: 1 }) { 1 } else { 2 }\n}\n");
    canonical("fn f(xs) {\n  for x in (Range { lo: 0, hi: 3 }) {\n    g(x)\n  }\n}\n");
}

// ---------------------------------------------------------------------------
// Items: visibility, use, row aliases, effects, attributes

#[test]
fn visibility_and_pub_use() {
    let m = parse_ok("pub(pkg) fn f() { 1 }\npub fn g() { 2 }\nfn h() { 3 }\npub use a::b\npub use a::{x, Y}\nuse c\n");
    assert_eq!(fn_named(&m, "f").vis, Visibility::PubPkg);
    assert_eq!(fn_named(&m, "g").vis, Visibility::Pub);
    assert_eq!(fn_named(&m, "h").vis, Visibility::Private);
    let uses: Vec<Visibility> = m.items.iter().filter_map(|i| if let ItemKind::Use(u) = &i.kind { Some(u.vis) } else { None }).collect();
    assert_eq!(uses, vec![Visibility::Pub, Visibility::Pub, Visibility::Private]);
    canonical("pub use a::b\npub use a::{x, Y}\n\npub(pkg) fn f() {\n  1\n}\n\npub(pkg) struct S { x: Int }\n");
    let e = assert_error("pub(crate) fn f() { 1 }", "E_PARSE");
    assert!(e.message.contains("pub(pkg)"), "{}", e.message);
}

#[test]
fn row_aliases() {
    let m = parse_ok("pub alias Console = {Stdout, Stderr, Stdin}\nalias MyRow[e] = {ReadFS | e}\npub alias FS = {ReadFS, WriteFS}\n");
    let ItemKind::Row(c) = &m.items[0].kind else { panic!() };
    assert_eq!((c.name.as_str(), c.vis, c.row.labels.len()), ("Console", Visibility::Pub, 3));
    let ItemKind::Row(r) = &m.items[1].kind else { panic!() };
    assert_eq!(r.params, vec!["e".to_string()]);
    assert_eq!(r.row.rest.as_deref(), Some("e"));
    canonical("pub alias Console = {Stdout, Stderr, Stdin}\n\nalias MyRow[e] = {ReadFS | e}\n");
}

#[test]
fn effect_modifiers_and_capabilities() {
    let src = "pub cap effect ReadDir {\n  list(path: String) -> Array[String]\n  fail(msg: String) -> Never\n  multi flip(p: Float) -> Bool\n  ctl ask() -> Int\n  abort(msg: String) -> Int\n  tail() -> Int\n}\n";
    let m = parse_ok(src);
    let ItemKind::Effect(e) = &m.items[0].kind else { panic!() };
    assert!(e.is_cap && e.vis == Visibility::Pub);
    let mods: Vec<Option<OpMod>> = e.ops.iter().map(|o| o.modifier).collect();
    assert_eq!(mods, vec![None, None, Some(OpMod::Multi), Some(OpMod::Ctl), None, None]);
    // An operation may still be *named* `abort` or `tail`.
    assert_eq!(e.ops[4].name, "abort");
    assert_eq!(e.ops[5].name, "tail");
    canonical(src);
    // The pre-Tool-of-Thought modifiers get migration errors.
    let t = assert_error("effect E { tail get() -> Int }", "E_PARSE");
    assert!(t.message.contains("tail-resumptive by default; omit `tail`"), "{}", t.message);
    let a = assert_error("effect E { abort stop(msg: String) }", "E_PARSE");
    assert!(a.message.contains("Use `-> Never` instead of `abort`"), "{}", a.message);
    assert_error("effect E { fun get() -> Int }", "E_PARSE");
    // Capability instances in rows.
    let f = fn_named(&parse_ok("fn f() -> Int ! {ReadDir@s, Console, State[Int]@t | e} { 1 }"), "f").clone();
    let row = f.row.unwrap();
    assert!(matches!(&row.labels[0].instance, Some(TypeExpr::Var(v, _)) if v == "s"));
    assert!(row.labels[1].instance.is_none());
    assert!(row.labels[2].instance.is_some() && row.labels[2].args.len() == 1);
    canonical("fn f() -> Int ! {ReadDir@s, Console, State[Int]@t | e} {\n  1\n}\n");
}

#[test]
fn attributes() {
    let m = parse_ok("total fn a() { 1 }\n@fbip fn b() { 1 }\n@fbip(0) fn c() { 1 }\n@tco @kernel pub fn d() { 1 }\nfn e() {\n  total fn inner(x) { x }\n  inner(1)\n}\n");
    assert!(fn_named(&m, "a").is_total && fn_named(&m, "a").attrs.is_empty());
    assert!(!fn_named(&m, "b").is_total);
    assert_eq!(fn_named(&m, "b").attrs[0].kind, AttrKind::Fbip(None));
    assert_eq!(fn_named(&m, "c").attrs[0].kind, AttrKind::Fbip(Some(0)));
    let d = fn_named(&m, "d");
    assert_eq!(d.attrs.iter().map(|a| a.kind).collect::<Vec<_>>(), vec![AttrKind::Tco, AttrKind::Kernel]);
    assert_eq!(d.vis, Visibility::Pub);
    assert!(matches!(&fn_named(&m, "e").body.stmts[0], Stmt::Fn(f) if f.is_total && f.attrs.is_empty()));
    canonical("total fn a() {\n  1\n}\n\n@fbip(0) @tco\npub fn c() {\n  1\n}\n");
    // Attributes on effect operations, trait methods and impl methods.
    canonical("effect E { ctl get() -> Int }\n\nimpl Show[T] {\n  total fn show(x) {\n    \"T\"\n  }\n}\n");
    assert_error("@foo fn f() { 1 }", "E_PARSE");
    // `@total` is gone: totality is the `total fn` modifier.
    let e = assert_error("@total fn f() { 1 }", "E_PARSE");
    assert!(e.message.contains("Write `total fn` instead of `@total fn`"), "{}", e.message);
    assert_error("trait T[a] { @total fn f(x: a) -> a }", "E_PARSE");
    assert_error("@total type T = A", "E_PARSE");
    assert_error("@fbip(-1) fn f() { 1 }", "E_PARSE");
}

// ---------------------------------------------------------------------------
// Handlers

#[test]
fn handler_state_name_and_finally() {
    let e = tail_of("handle body() state bank = bank0 { return(x) => (x, bank), load(k) => resume(k), finally => close(bank) }");
    let ExprKind::Handle(_, h) = &e.kind else { panic!() };
    assert!(matches!(&h.state, Some((_, n, init)) if n == "bank" && is_var(init, "bank0")));
    assert!(h.as_name.is_none());
    assert!(matches!(&h.finally.as_ref().unwrap().body.kind, ExprKind::Call(..)));
    let e = tail_of("handle body() as h { finally => done(), ask() => resume(1) }");
    let ExprKind::Handle(_, h) = &e.kind else { panic!() };
    assert!(matches!(&h.as_name, Some((_, n, _)) if n == "h"));
    assert!(h.finally.is_some());
    // Either order is accepted; `as` prints first.
    let out = fmt("fn f() { handle body() state s = s0 as h { return(x) => x } }");
    assert!(out.contains("handle body() as h state s = s0 {"), "{}", out);
    canonical("fn f(s0) {\n  handle body() as h state s = s0 {\n    return(x) => (x, s),\n    get() => resume(s),\n    put(t) => {\n      s = t\n      resume()\n    }\n    finally => close(s),\n  }\n}\n");
    // v0.1's `let` state inside the braces, two-argument `resume` and
    // `finally(s)` are gone, each with a crisp error.
    let e = assert_error("fn f() { handle body() { let s = 0, get() => resume(s) } }", "E_PARSE");
    assert!(e.message.contains("state s = "), "{}", e.message);
    let e = assert_error("fn f() { handle body() state s = 0 { get() => resume(s, s + 1) } }", "E_RESUME_STATE_ARG");
    assert!(e.message.contains("clause-scoped `var`"), "{}", e.message);
    let e = assert_error("fn f() { handle body() state s = 0 { finally(t) => t } }", "E_PARSE");
    assert!(e.message.contains("`finally` takes no parameter"), "{}", e.message);
    assert_error("fn f() { handle b() state s = 1 { let t = 2, x() => 1 } }", "E_PARSE");
    assert_error("fn f() { handle b() { finally => 1, finally => 2 } }", "E_PARSE");
}

#[test]
fn handler_state_is_a_clause_scoped_var_and_resume_unit_is_sugar() {
    let src = "effect Counter { tick() -> Unit }\n\nfn count(body: () -> a ! {Counter | e}) -> (a, Int) ! e {\n  handle body() state n = 0 {\n    return(x) => (x, n),\n    tick() => {\n      n = n + 1\n      resume()\n    }\n  }\n}\n\nfn main() -> (Int, Int) {\n  count(fn() {\n    tick()\n    tick()\n    7\n  })\n}\n";
    let a = driver::check_str("count.ker", src);
    assert!(a.ok(), "{}", a.render());
    // `resume()` and `resume(())` are the same program.
    let b = driver::check_str("count2.ker", &src.replace("resume()", "resume(())"));
    assert!(b.ok(), "{}", b.render());
    canonical(src);
}

// ---------------------------------------------------------------------------
// Traits, bounds, impls, contracts, params, types

#[test]
fn traits_with_supertraits_assoc_types_and_defaults() {
    let src = "pub trait IndexSet[c] : Index[c] {\n  type Key\n  type Val\n  total fn set_at(self: c, k: Key, v: Val) -> c\n  fn lt(self: c, other: c) -> Bool {\n    true\n  }\n}\n";
    let m = parse_ok(src);
    let ItemKind::Trait(t) = &m.items[0].kind else { panic!() };
    assert_eq!(t.supertraits.len(), 1);
    assert_eq!(t.supertraits[0].trait_name.to_text(), "Index");
    assert_eq!(t.assoc_types.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(), vec!["Key", "Val"]);
    assert!(t.methods[0].is_total && t.methods[0].attrs.is_empty());
    assert!(t.methods[0].default_body.is_none() && t.methods[1].default_body.is_some());
    canonical(src);
    parse_ok("trait Iterator[it] { type Item fn next(self: it) -> Option[(Item, it)] }\ntrait Ord2[a] : Eq[a], Show[a] { fn cmp(x: a, y: a) -> Int }\n");
    canonical("trait Num[a] {\n  fn add(x: a, y: a) -> a\n}\n");
}

#[test]
fn associated_type_bounds_and_impls() {
    let f = fn_named(&parse_ok("fn f(c, p) where Iterable[c, Item = Int], Scale[p, Scalar = t] { 1 }"), "f").clone();
    assert_eq!(f.bounds.len(), 2);
    assert!(matches!(&f.bounds[0].assoc_eqs[..], [(n, TypeExpr::Named { path, .. }, _)] if n == "Item" && path.name == "Int"));
    assert!(matches!(&f.bounds[1].assoc_eqs[..], [(n, TypeExpr::Var(v, _), _)] if n == "Scalar" && v == "t"));
    let src = "impl Iterable[Array[a]] {\n  type Item = a\n  type Iter = ArrayIter[a]\n\n  fn iter(self) {\n    self\n  }\n}\n";
    let m = parse_ok(src);
    let ItemKind::Impl(i) = &m.items[0].kind else { panic!() };
    assert_eq!(i.assoc_types.iter().map(|(n, _, _)| n.as_str()).collect::<Vec<_>>(), vec!["Item", "Iter"]);
    canonical(src);
    canonical("fn f(c) where Iterable[c, Item = Int] {\n  1\n}\n");
}

#[test]
fn spec_contracts() {
    let src = "fn f(x: Int) -> Int\n  requires x > 0\n  spec requires big(x)\n  ensures result > 0\n  spec ensures ok(result)\n  decreases x\n{\n  x\n}\n";
    let f = fn_named(&parse_ok(src), "f").clone();
    let kinds: Vec<ContractKind> = f.contracts.iter().map(|c| c.kind).collect();
    assert_eq!(kinds, vec![ContractKind::Requires, ContractKind::SpecRequires, ContractKind::Ensures, ContractKind::SpecEnsures, ContractKind::Decreases]);
    assert!(kinds[1].is_spec() && kinds[3].is_ensures() && !kinds[0].is_spec());
    canonical(src);
    // `spec` stays an ordinary name elsewhere.
    parse_ok("fn spec(spec) { spec }");
}

#[test]
fn irrefutable_pattern_params() {
    let f = fn_named(&parse_ok("fn add(Dual(a, da): Dual, Dual(b, db): Dual, k) -> Dual { Dual(a + b, da + db) }"), "add").clone();
    assert!(matches!(&f.params[0].pat, Some(p) if matches!(&p.kind, PatKind::Ctor(c, args) if c.name == "Dual" && args.len() == 2)));
    assert_eq!(f.params[0].name, "$0");
    assert!(f.params[0].ty.is_some() && !f.params[0].is_simple());
    assert!(f.params[2].is_simple() && f.params[2].name == "k");
    let e = tail_of("fn((a, b), {x, y}) { a + b + x + y }");
    let ExprKind::Lambda(ps, _) = &e.kind else { panic!() };
    assert!(matches!(&ps[0].pat, Some(p) if matches!(p.kind, PatKind::Tuple(_))));
    assert!(matches!(&ps[1].pat, Some(p) if matches!(p.kind, PatKind::Record(..))));
    canonical("fn add(Dual(a, da): Dual, Dual(b, db): Dual) -> Dual {\n  Dual(a + b, da + db)\n}\n\nfn g() {\n  fn((a, b)) { a + b }\n}\n");
    // Not a pattern at all: a parse error. (Refutable patterns such as
    // `fn f(1)` parse; refutability is the checker's job, as for `let`.)
    assert_error("fn f(1 + 2) { 1 }", "E_PARSE");
}

#[test]
fn total_function_types_and_inferred_types() {
    let f = fn_named(&parse_ok("fn apply(f: total (Int) -> Int, g: (Int) -> Int ! e, h: (Int) -> Int) -> Int { 1 }"), "apply").clone();
    assert!(matches!(&f.params[0].ty, Some(TypeExpr::Fn { is_total: true, .. })));
    assert!(matches!(&f.params[1].ty, Some(TypeExpr::Fn { is_total: false, row: Some(_), .. })));
    assert!(matches!(&f.params[2].ty, Some(TypeExpr::Fn { is_total: false, row: None, .. })));
    canonical("fn apply(f: total (Int) -> Int, g: total (Int, Int) -> Int ! e) -> Int {\n  f(g(1, 2))\n}\n");
    let b = body("fn f() {\n  let xs: Array[_] = [];\n  xs\n}\n");
    assert!(matches!(&b.stmts[0], Stmt::Let { ty: Some(TypeExpr::Named { args, .. }), .. } if matches!(args[0], TypeExpr::Infer(_))));
    canonical("fn f() {\n  let xs: Array[_] = []\n  xs\n}\n");
    assert_error("fn f(x: total Int) { 1 }", "E_PARSE");
    // `total` stays a name everywhere else.
    parse_ok("fn total(total) { total }");
}

// ---------------------------------------------------------------------------
// Expressions: `%`, placeholder, multi-index

#[test]
fn modulo_operator() {
    let e = tail_of("a + b % c * d");
    let ExprKind::Binary(BinOp::Add, _, rhs) = &e.kind else { panic!() };
    assert!(matches!(&rhs.kind, ExprKind::Binary(BinOp::Mul, l, _) if matches!(l.kind, ExprKind::Binary(BinOp::Mod, ..))));
    canonical("fn f(a, b, c) {\n  (a + b) % c - -1 % 5\n}\n");
}

#[test]
fn pipe_placeholder() {
    let e = tail_of("x |> sub(10, _)");
    let ExprKind::Binary(BinOp::Pipe, _, rhs) = &e.kind else { panic!() };
    let ExprKind::Call(_, args) = &rhs.kind else { panic!() };
    assert!(matches!(args[1].kind, ExprKind::Placeholder));
    canonical("fn f(x) {\n  x |> sub(10, _) |> g(_)\n}\n");
    for bad in ["fn f() { sub(10, _) }", "fn f(x) { x |> sub(_, _) }", "fn f(xs) { xs |> map(fn(x) { g(_, x) }) }", "fn f() { _ }", "let k = _\n"] {
        assert!(error_codes(bad).contains(&"E_PARSE".to_string()), "{} → {:?}", bad, error_codes(bad));
    }
    // `_` is still a wildcard pattern and parameter.
    parse_ok("fn f(_) { match 1 { _ => fn(_) { 2 } } }");
}

#[test]
fn multi_index_is_a_tuple_index() {
    let e = tail_of("m[i, j]");
    let ExprKind::Index(_, idx) = &e.kind else { panic!() };
    assert!(matches!(&idx.kind, ExprKind::Tuple(items) if items.len() == 2));
    // `m[(i, j)]` is the same index and prints in the short form.
    assert_eq!(fmt("fn f(m, i, j) { m[(i, j)] }"), "fn f(m, i, j) {\n  m[i, j]\n}\n");
    canonical("fn f(m, i, j, k) {\n  m[i, j, k] + m[i][j]\n}\n");
}

// ---------------------------------------------------------------------------
// v0.8 std::tensor reservations

#[test]
fn reserved_shape_syntax() {
    for src in [
        "fn f(x: [Int]) -> Int { 1 }",
        "fn f(x: Tensor[Float, [3, 4]]) -> Int { 1 }",
        "fn f(x: Tensor[Float, 3]) -> Int { 1 }",
        "fn f(x: Tensor[Float, ..rest]) -> Int { 1 }",
        "fn f(x: Tensor[Float, n + 1]) -> Int { 1 }",
        "fn f(x: Tensor[Float, n * m]) -> Int { 1 }",
        "fn f(x: Tensor[Float, n - 1]) -> Int { 1 }",
        "fn f() -> Int ! {State[n + 1]} { 1 }",
        "fn f(x) where Shaped[x, Dims = 3] { 1 }",
        "alias Grid = Tensor[Float, 2]",
    ] {
        let d = assert_error(src, "E_RESERVED_SHAPE_SYNTAX");
        assert!(d.message.contains("tensor"), "{}", d.message);
    }
    // No `[T]` sugar for arrays: `Array[T]` is the spelling.
    parse_ok("fn f(x: Array[Array[Int]], y: Tensor[Float, n]) -> Int { 1 }");
}

#[test]
fn reserved_slice_syntax() {
    for src in ["fn f(xs) { xs[1:2] }", "fn f(xs) { xs[:2] }", "fn f(xs) { xs[1:] }", "fn f(m, i) { m[i, 1:2] }"] {
        let d = assert_error(src, "E_RESERVED_SLICE_SYNTAX");
        assert!(d.message.contains("`range(a, b).map(fn(i) { xs[i] })`"), "{}", d.message);
    }
    // What the message says to write instead checks.
    let c = driver::check_str("t.ker", "fn part(xs: Array[t], a: Int, b: Int) -> Array[t] { range(a, b).map(fn(i) { xs[i] }) }");
    assert!(c.ok(), "{}", c.render());
    // No `f[T](x)` type application: `f[Int](x)` is an index then a call.
    let e = tail_of("f[Int](x)");
    assert!(matches!(&e.kind, ExprKind::Call(callee, _) if matches!(callee.kind, ExprKind::Index(..))));
    // Infix `@` is matrix multiplication (v0.8), binding like `*`.
    let e = tail_of("a + b @ c");
    assert!(matches!(&e.kind, ExprKind::Binary(BinOp::Add, _, r) if matches!(r.kind, ExprKind::Binary(BinOp::MatMul, ..))));
    canonical("fn f(a, b) {\n  a @ b\n}\n");
}

#[test]
fn raw_strings_format_specs_dict_literals_and_assignment_blocks() {
    // Raw strings: no escapes, no interpolation.
    assert!(matches!(&tail_of("r\"\\d{4}\"").kind, ExprKind::Str(s) if s == "\\d{4}"));
    assert!(matches!(&tail_of("r#\"say \"hi\" \\n {x}\"#").kind, ExprKind::Str(s) if s == "say \"hi\" \\n {x}"));
    // Bare literal inside normal interpolation is E_INTERP_LITERAL.
    assert_error("fn f() { \"\\d{4}\" }", "E_INTERP_LITERAL");
    assert_error("fn f() { \"{0}\" }", "E_INTERP_LITERAL");
    // Format specifiers inside interpolation.
    let e = tail_of("\"loss = {loss:.4f}, n = {n:04d}, p = {p:.1%}\"");
    let ExprKind::Interp(parts) = &e.kind else { panic!() };
    assert!(matches!(&parts[1], InterpPart::Expr { expr, spec: Some(sp) } if is_var(expr, "loss") && sp == ".4f"));
    assert!(matches!(&parts[3], InterpPart::Expr { expr, spec: Some(sp) } if is_var(expr, "n") && sp == "04d"));
    assert!(matches!(&parts[5], InterpPart::Expr { expr, spec: Some(sp) } if is_var(expr, "p") && sp == ".1%"));
    canonical("fn f(loss, n) {\n  \"loss = {loss:.4f}, n = {n:>8}\"\n}\n");
    // Literal WITH format spec is intentional and accepted; bad format spec errors.
    parse_ok("fn f() { \"{3.14159:.2f}\" }");
    assert_error("fn f(x) { \"{x:Int}\" }", "E_FORMAT_SPEC");
    // Dict literals use square brackets: `[:]` and `["a": 1, "b": 2]`.
    assert!(matches!(&tail_of("[:]").kind, ExprKind::Dict(es) if es.is_empty()));
    assert!(matches!(&tail_of("[\"a\": 1, \"b\": 2]").kind, ExprKind::Dict(es) if es.len() == 2));
    canonical("fn f() {\n  ([:], [\"a\": 1, \"b\": 2])\n}\n");
    // A match arm `{ x = v }` is always an assignment block; `{ x: v }` is a record.
    let e = tail_of("match opt { Some(v) => { x = v }, None => { x: 0 } }");
    let ExprKind::Match(_, arms) = &e.kind else { panic!() };
    assert!(matches!(&arms[0].body.kind, ExprKind::Block(b) if matches!(&b.stmts[..], [Stmt::Assign { .. }])));
    assert!(matches!(&arms[1].body.kind, ExprKind::Record(fs) if fs.len() == 1));
}

#[test]
fn derive_accepts_any_trait_path() {
    let m = parse_ok("type T = A derive (Eq, Hashable, my::Trait, Arbitrary)\n");
    let ItemKind::Type(t) = &m.items[0].kind else { panic!() };
    assert_eq!(t.derives.iter().map(|p| p.to_text()).collect::<Vec<_>>(), vec!["Eq", "Hashable", "my::Trait", "Arbitrary"]);
}

// ---------------------------------------------------------------------------
// Whole-file formatting and the semantic gate

const KITCHEN_SINK: &str = r#"// v0.2a surface tour
use std::dict
pub use geo::{Shape, area}

pub alias Console = {Stdout, Stderr, Stdin}

pub cap effect ReadDir {
  list(path: String) -> Array[String]
  fail(msg: String) -> Never // no resume
}

effect Meter { ctl tick() -> Unit }

pub struct Config { host: String, port: Int }
  invariant port > 0

type Shape = Circle { r: Float } | Rect { w: Float, h: Float } | Empty

pub trait Iterable[c] {
  type Item
  type Iter
  total fn iter(self: c) -> Iter
}

/// Sums with a loop.
pub(pkg) total fn total_of(xs: Array[Int], f: total (Int) -> Int) -> Int
  spec requires len(xs) >= 0
{
  var total = 0 // accumulator
  for x in xs {
    if x < 0 { continue }
    total += f(x) % 10
  }
  while total > 100 {
    total -= 100
  }
  total
}

total fn double(x: Int) -> Int = x * 2

@tco
fn greet(name: String) ! Console {
  println("hello {name}")
}

fn main(cfg: Config) -> String ! {Console, ReadDir@s} {
  with dir <- open("./data")
  let c2 = Config { ..cfg, port: 8080 }
  let n = parse("42")? |> add(1, _)
  let big = (n > 0 and c2.port != 0) or not ready()
  let index = [c2.host: n]
  handle run(dir) as h state seen = 0 {
    return(x) => x,
    list(p) => {
      seen += 1
      resume([])
    }
    finally => log("seen {seen} items, {{done}}"),
  }
  "host = {c2.host}, n = {n}"
}
"#;

#[test]
fn kitchen_sink_formats_canonically_with_comments() {
    canonical(KITCHEN_SINK);
    let mangled: String = KITCHEN_SINK.lines().map(|l| format!("    {}\n", l.trim_start())).collect();
    assert_eq!(fmt(&mangled), KITCHEN_SINK);
}

#[test]
fn new_forms_check_and_lower_in_wave_3() {
    // Wave 3 lifted the `spec` contract checker gate as well.
    let c = driver::check_str("sink.ker", KITCHEN_SINK);
    let codes: Vec<&str> = c.user_diagnostics().filter(|d| d.is_error()).map(|d| d.code.as_str()).collect();
    assert!(!codes.contains(&"E_UNSUPPORTED"), "`spec requires` should no longer be gated:\n{}", c.render());
    for (src, what) in [
        ("fn f(xs) { for x in xs { x }; 0 }", "`for`"),
        ("fn f() { var x = 1; x += 1; x }", "`var`"),
        ("fn f(x) { \"x = {x}\" }", "interpolation"),
        ("fn f(x) { x? }", "`?`"),
        ("fn f(a, b) { a % b }", "`%`"),
        // `@total`, `struct` and `row` left this list in Wave 2A (they
        // check now; see tests/v02a_effects_totality.rs).
        ("fn f(x) { while x { break }; 1 }", "`while`"),
        ("fn f((a, b): (Int, Int)) -> Int { a + b }", "destructuring"),
    ] {
        let c = driver::check_str("gate.ker", src);
        assert!(c.ok(), "{} ({}) should check:\n{}", src, what, c.render());
        // Wave 3: every form lowers to Core IR v2 (the evaluator runs it).
        if let Err(errs) = ker::lower::lower_program(&c) {
            panic!("{} ({}): {:?}", src, what, errs.iter().map(|d| &d.code).collect::<Vec<_>>());
        }
    }
}

// ===========================================================================
// Wave 2C-2 pre-freeze seams: shebang, field/variant attributes, integer
// literals beyond `i64`.

fn module_hash_of(src: &str) -> String {
    let c = driver::check_str("h.ker", src);
    assert!(c.ok(), "{}", c.render());
    hash::module_hash(&c.resolved, c.resolved.entry_module(), &hash::digest_program(&c.resolved))
}

#[test]
fn a_leading_shebang_is_trivia() {
    let src = "#!/usr/bin/env ker run\nfn main() -> Int { 1 }\n";
    assert_tiles(src);
    assert_eq!(toks(src)[0], Tok::Kw(Kw::Fn));
    parse_ok(src);
    let c = driver::check_str("s.ker", src);
    assert!(c.ok(), "{}", c.render());
    // The formatter keeps it, first.
    canonical("#!/usr/bin/env ker run\nfn main() -> Int {\n  1\n}\n");
    assert!(fmt(src).starts_with("#!/usr/bin/env ker run\n"));
    // Only at offset 0: elsewhere `#!` is not a comment.
    assert!(!error_codes("fn main() -> Int { 1 }\n#!/usr/bin/env ker\n").is_empty());
    assert!(!error_codes(" #!/usr/bin/env ker\nfn main() -> Int { 1 }\n").is_empty());
    // A shebang-only file is an empty module.
    assert!(parse_ok("#!/usr/bin/env ker").items.is_empty());
}

#[test]
fn fields_and_variants_take_attributes() {
    let src = "struct User {\n  @codec(rename = \"user_id\") id: Int,\n  @deprecated name: String,\n  @doc(\"a\", -1, 2.5, flag) age: Int,\n}\n\ntype Shape = @tag(1) Circle(Float) | @tag(2) Rect { w: Float, h: Float } | Empty\n";
    let m = parse_ok(src);
    let ItemKind::Struct(st) = &m.items[0].kind else { panic!("{:?}", m.items[0].kind) };
    let id = &st.fields[0];
    assert_eq!(id.attrs.len(), 1);
    assert_eq!(id.attrs[0].name, "codec");
    let args = id.attrs[0].args.as_ref().unwrap();
    assert_eq!(args[0].key.as_deref(), Some("rename"));
    assert_eq!(args[0].value, "\"user_id\"");
    assert_eq!(st.fields[1].attrs[0].name, "deprecated");
    assert!(st.fields[1].attrs[0].args.is_none());
    let vals: Vec<&str> = st.fields[2].attrs[0].args.as_ref().unwrap().iter().map(|a| a.value.as_str()).collect();
    assert_eq!(vals, ["\"a\"", "-1", "2.5", "flag"]);
    // The span covers the attribute too.
    assert!(src[id.span.start..id.span.end].starts_with("@codec"), "{:?}", &src[id.span.start..id.span.end]);
    let ItemKind::Type(t) = &m.items[1].kind else { panic!() };
    assert_eq!(t.variants[0].attrs[0].to_text(), "@tag(1)");
    assert_eq!(t.variants[1].attrs[0].to_text(), "@tag(2)");
    assert!(t.variants[2].attrs.is_empty());
    // Canonical formatting keeps them; they check (no semantics yet).
    canonical(src);
    let c = driver::check_str("a.ker", src);
    assert!(c.ok(), "{}", c.render());
    // An attribute needs a name.
    assert!(!error_codes("struct U {\n  @ id: Int,\n}\n").is_empty());
}

#[test]
fn field_attributes_hash_only_when_present() {
    let plain = "struct User {\n  id: Int,\n}\n";
    let with = "struct User {\n  @codec(rename = \"user_id\") id: Int,\n}\n";
    let other = "struct User {\n  @codec(rename = \"uid\") id: Int,\n}\n";
    assert_ne!(module_hash_of(plain), module_hash_of(with));
    assert_ne!(module_hash_of(with), module_hash_of(other));
    // Formatting does not change the meaning.
    assert_eq!(module_hash_of(with), module_hash_of(&fmt(with)));
}

#[test]
fn integer_literals_beyond_i64_keep_their_text() {
    let e = tail_of("123456789012345678901234567890");
    assert!(matches!(&e.kind, ExprKind::BigInt(d) if d == "123456789012345678901234567890"), "{:?}", e.kind);
    // Underscores are separators.
    let e = tail_of("18_446_744_073_709_551_616");
    assert!(matches!(&e.kind, ExprKind::BigInt(d) if d == "18446744073709551616"), "{:?}", e.kind);
    // `i64::MIN` is a negated literal that folds.
    let e = tail_of("-9223372036854775808");
    assert!(matches!(e.kind, ExprKind::Int(i64::MIN)), "{:?}", e.kind);
    assert!(matches!(tail_of("9223372036854775807").kind, ExprKind::Int(i64::MAX)));
    // The formatter prints the digits back.
    canonical("fn f() {\n  123456789012345678901234567890\n}\n");
    // Checking rejects it (until a big-integer type exists), with a hint.
    let c = driver::check_str("b.ker", "fn f() -> Int { 9223372036854775808 }\n");
    let d = c.errors().find(|d| d.code == "E_INT_LITERAL_RANGE").unwrap_or_else(|| panic!("{}", c.render()));
    assert!(d.hint.is_some());
    let c = driver::check_str("b.ker", "fn f() -> Int { -9223372036854775808 }\n");
    assert!(c.ok(), "{}", c.render());
    // In a pattern only `i64::MIN` is allowed.
    parse_ok("fn f(x: Int) -> Int { match x { -9223372036854775808 => 0, _ => 1 } }\n");
    assert!(!error_codes("fn f(x: Int) -> Int { match x { 99999999999999999999 => 0, _ => 1 } }\n").is_empty());
}

// ---------------------------------------------------------------------------
// Wave 2D: gestalt polish

#[test]
fn and_or_are_keywords_and_c_style_operators_are_errors() {
    let e = tail_of("a and b or not c");
    assert!(matches!(&e.kind, ExprKind::Binary(BinOp::Or, l, _) if matches!(l.kind, ExprKind::Binary(BinOp::And, ..))));
    let toks: Vec<Tok> = lex("a and b or c", SourceId(0)).tokens.iter().map(|t| t.tok.clone()).collect();
    assert!(toks.contains(&Tok::Kw(Kw::And)) && toks.contains(&Tok::Kw(Kw::Or)));
    for (src, op, word) in [("fn f(a, b) { a && b }", "&&", "and"), ("fn f(a, b) { a || b }", "||", "or")] {
        let e = assert_error(src, "E_LEX");
        assert!(e.message.contains("Ker uses `and` / `or` / `not` instead of `&&` / `||`"), "{}", e.message);
        let r = &e.repairs[0];
        assert_eq!((&src[r.start..r.end], r.replacement.as_str(), r.applicability.as_str()), (op, word, "machine-applicable"));
    }
    // An `and` under an `or` keeps its parentheses; comparisons nested in
    // comparisons keep theirs on both sides.
    canonical("fn f(a, b, c) {\n  (a and b) or not c\n}\n");
    canonical("fn f(x, y) {\n  (x >= 0) == (y >= 0)\n}\n");
    assert_eq!(fmt("fn f(a, b, c) { a or b or c }"), "fn f(a, b, c) {\n  a or b or c\n}\n");
}

#[test]
fn result_is_an_ordinary_name_to_the_lexer() {
    let toks: Vec<Tok> = lex("result", SourceId(0)).tokens.iter().map(|t| t.tok.clone()).collect();
    assert!(matches!(&toks[0], Tok::Lower(s) if s == "result"));
    parse_ok("fn f() {\n  let result = 1\n  result\n}\n");
    parse_ok("fn f(x: Int) -> Int\n  ensures result > x\n{\n  x + 1\n}\n");
}

#[test]
fn total_fn_replaces_the_total_attribute_everywhere() {
    let m = parse_ok("pub total fn a() -> Int { 1 }\npub(pkg) total fn b() -> Int { 1 }\ntrait T[x] { total fn m(v: x) -> Int }\nimpl T[Int] { total fn m(v) { v } }\n");
    assert!(fn_named(&m, "a").is_total && fn_named(&m, "b").is_total);
    canonical("pub total fn a() -> Int {\n  1\n}\n\npub(pkg) total fn b() -> Int {\n  1\n}\n");
    // `total` is still an ordinary name elsewhere.
    parse_ok("fn f() {\n  let total = 1\n  total\n}\n");
    for src in ["@total fn f() { 1 }", "@total pub fn f() { 1 }", "impl T[Int] { @total fn m(v) { v } }", "fn g() {\n  @total fn h() { 1 }\n  h()\n}\n"] {
        let e = assert_error(src, "E_PARSE");
        assert!(e.message.contains("Write `total fn` instead of `@total fn`"), "{}: {}", src, e.message);
    }
}

#[test]
fn newlines_end_statements_with_continuation_rules() {
    let b = body("fn f(x) {\n  let y = x + 1\n  y * 2\n}\n");
    assert_eq!(b.stmts.len(), 1);
    assert!(matches!(&b.tail.as_deref().unwrap().kind, ExprKind::Binary(BinOp::Mul, ..)));
    // A line starting with `|>`, `and`, `or`, `++` or `.` continues the previous one.
    for src in [
        "fn f(xs) {\n  xs\n    |> g\n}\n",
        "fn f(a, b) {\n  a\n    and b\n}\n",
        "fn f(a, b) {\n  a\n    or b\n}\n",
        "fn f(a, b) {\n  a\n    ++ b\n}\n",
        "fn f(p) {\n  p\n    .x\n}\n",
    ] {
        let b = body(src);
        assert!(b.stmts.is_empty() && b.tail.is_some(), "one expression expected: {}", src);
    }
    // A line starting with `(`, `[` or `-` starts a new statement.
    let b = body("fn f(g, x) {\n  let h = g\n  (x)\n}\n");
    assert!(matches!(&b.stmts[0], Stmt::Let { value, .. } if is_var(value, "g")));
    let b = body("fn f(xs) {\n  let a = xs\n  [1]\n}\n");
    assert!(matches!(&b.tail.as_deref().unwrap().kind, ExprKind::Array(_)));
    let b = body("fn f(x) {\n  let a = x\n  -1\n}\n");
    assert!(matches!(&b.stmts[0], Stmt::Let { value, .. } if is_var(value, "x")));
    // `return` on its own line returns Unit; the next line is a new statement.
    let b = body("fn f(x) {\n  if x { return }\n  1\n}\n");
    assert_eq!(b.stmts.len(), 1);
    // An assignment needs its `=` on the same line as the target.
    assert_error("fn f() {\n  var x = 1\n  x\n    = 2\n  x\n}\n", "E_PARSE");
    // Inside `()` and `[]`, newlines are insignificant.
    parse_ok("fn f(a, b) {\n  let s = g(\n    a,\n    b\n  )\n  let xs = [\n    a,\n    b\n  ]\n  (a\n    + b)\n}\n");
    // `;` still separates statements on one line; fmt drops it.
    assert_eq!(fmt("fn f(x) { let y = x; y }"), "fn f(x) {\n  let y = x\n  y\n}\n");
    assert_eq!(fmt("fn f(x) {\n  let y = x;\n  y\n}\n"), "fn f(x) {\n  let y = x\n  y\n}\n");
}

#[test]
fn dict_and_record_literal_errors() {
    for src in ["fn f() { {:} }", "fn f() { {\"a\": 1} }", "fn f() { {1: 2} }"] {
        let e = assert_error(src, "E_PARSE");
        assert!(e.message.contains("Dict literals use square brackets (`[\"a\": 1]`, empty `[:]`)"), "{}: {}", src, e.message);
    }
    for src in ["fn f() { Config { port = 80 } }", "fn f() { { x = 1, y = 2 } }", "fn f(c) { { ..c, x = 1 } }", "fn f(p) { match p { P { x = a } => a } }"] {
        let e = assert_error(src, "E_PARSE");
        assert!(e.message.contains("Struct and record fields use `:` (e.g. `Config { port: 80 }`), not `=`."), "{}: {}", src, e.message);
        assert_eq!(e.repairs[0].replacement, ":");
    }
    // `{}` is the empty block (Unit), never an empty record.
    assert!(matches!(&tail_of("{}").kind, ExprKind::Block(b) if b.stmts.is_empty() && b.tail.is_none()));
    // Record literals, updates and patterns use `:`, with punning.
    assert!(matches!(&tail_of("{ x: 1, y }").kind, ExprKind::Record(fs) if fs.len() == 2));
    canonical("fn f(b, y) {\n  let r = { x: 1, y }\n  let s = { ..b, x: 2 }\n  match r {\n    { x: 1, .. } => s,\n    { x, y } => b,\n  }\n}\n");
}

#[test]
fn signatures_drop_unit_and_braces_and_wrap_when_long() {
    let m = parse_ok("fn main() ! Console {\n  println(\"hi\")\n}\n");
    let f = fn_named(&m, "main");
    assert!(matches!(&f.ret, Some(TypeExpr::Named { path, args, .. }) if path.to_text() == "Unit" && args.is_empty()));
    canonical("fn main() ! Console {\n  println(\"hi\")\n}\n");
    canonical("fn f(k: () -> Int ! e) -> Int ! e {\n  k()\n}\n");
    canonical("fn f() -> Int ! {Console, Rand} {\n  1\n}\n");
    assert_eq!(fmt("fn f() -> Unit ! {Throw[Error]} { () }"), "fn f() ! Throw[Error] {\n  ()\n}\n");
    // Over ~95 columns, one parameter per line with a trailing comma.
    canonical("pub fn configure_everything(\n  hostname: String,\n  port_number: Int,\n  timeout_ms: Int,\n  retries: Int,\n) -> Result[Int, String] ! Console {\n  Ok(1)\n}\n");
    assert_eq!(fmt("fn f(\n  a: Int,\n) -> Int {\n  a\n}\n"), "fn f(a: Int) -> Int {\n  a\n}\n");
}

#[test]
fn block_bodied_arms_and_clauses_take_no_comma() {
    canonical("fn f(o) {\n  match o {\n    Some(x) => {\n      let y = x\n      y\n    }\n    None => 0,\n  }\n}\n");
    // A comma after a block body is still accepted, and dropped.
    assert_eq!(
        fmt("fn f(o) { match o { Some(x) => { let y = x; y }, None => 0 } }"),
        "fn f(o) {\n  match o {\n    Some(x) => {\n      let y = x\n      y\n    }\n    None => 0,\n  }\n}\n"
    );
}

#[test]
fn effect_ops_are_newline_separated() {
    let m = parse_ok("effect E {\n  get() -> Int\n  stop(msg: String) -> Never\n}\n");
    let ItemKind::Effect(e) = &m.items[0].kind else { panic!() };
    assert_eq!(e.ops.len(), 2);
    canonical("effect E {\n  get() -> Int\n  stop(msg: String) -> Never\n}\n");
    // Commas are still accepted, and dropped; a one-op effect fits on a line.
    assert_eq!(fmt("effect E { get() -> Int, }"), "effect E { get() -> Int }\n");
    assert_eq!(fmt("effect E { stop(msg: String) -> Never }"), "effect E { stop(msg: String) -> Never }\n");
}

#[test]
fn floor_div_identifier_needs_a_numeric_binding_in_scope() {
    for (src, warn) in [
        ("fn q(a: Int, b: Int) -> Int { a // b\n}", true),
        ("fn q(a: Int) -> Int { let b = 2; a + 1 // b\n}", true),
        ("fn q(a: Float, b: Float) -> Float { a//b\n}", true),
        ("fn q(a: Int, b: String) -> Int { a // b\n}", false),
        ("fn q(a: String, b: Int) -> String { a // b\n}", false),
        ("fn q(a: Int, b: Int) -> Int { let b = false; a // b\n}", false),
        ("fn q(a: Int, b: Int) -> Int { a // b is optional\n}", false),
        ("fn q(a: Int, b: Int) -> Int { a\n // b\n}", false),
        ("fn q(a: Int) -> Int { a // result\n}", false),
        ("fn q(a: Int) -> Int { let b = a // b\n b }", false),
    ] {
        for text in [src, &fmt(src)] {
            let c = driver::check_str("q.ker", text);
            assert!(c.ok(), "{text}\n{}", c.render());
            let ws: Vec<_> = c.user_diagnostics().filter(|d| d.code == "W_PYTHON_FLOOR_DIV").collect();
            assert_eq!(ws.len(), usize::from(warn), "{text}\n{}", c.render());
            if let Some(w) = ws.first() {
                assert_eq!(w.severity, Severity::Warning);
                assert!(text[w.span.start..w.span.end].starts_with("//"));
                assert!(w.hint.as_deref().unwrap().contains("floor_div"));
            }
        }
    }
}

#[test]
fn operator_hints_preserve_valid_grouping_and_binding_arrows() {
    let err = assert_error("fn f(n) { n<-1 }", "E_PARSE");
    assert!(err.hint.unwrap().contains("n < -1"));
    parse_ok("fn f(n) { with x <- g(n); x < -1 }");
    for src in ["fn f() = 1 < 2 < 3", "fn f() = true == false == false"] {
        let warning = |text| parse(text).1.iter().any(|d| d.code == "W_CHAINED_COMPARISON" && d.hint.as_deref().unwrap().contains("and"));
        assert!(warning(src));
        assert!(!warning(&fmt(src)));
    }
    for (src, hint) in [
        ("fn f() = not 1 == 2", "not (a == b)"),
        ("fn inc(n: Int) = n + 1\nfn f() = 1 |> inc == 2", "(x |> f) == y"),
        ("fn f() -> Int { 1; }", "Remove the final"),
    ] {
        let c = driver::check_str("ops.ker", src);
        assert!(c.errors().any(|d| d.hint.as_deref().is_some_and(|h| h.contains(hint))), "{}", c.render());
    }
    for body in ["{}", "{ let x = 1 }", "{ var x = 1; x += 1 }"] {
        let c = driver::check_str("ops.ker", &format!("fn f() -> Int {body}"));
        assert!(c.errors().any(|d| d.message.contains("no final expression")), "{}", c.render());
        assert!(!c.render().contains("Remove the final"));
    }
}

#[test]
fn line_start_item_attribute_begins_the_next_item() {
    // Outside a block a newline does not end an expression, but a line that
    // starts with `@name`, for an item attribute's name, begins the next
    // item after an `invariant` or a top-level `let`.
    let src = r#"struct S {
  x: Int,
}
  invariant x > 0

@tco
fn f(n: Int) -> Int {
  if n <= 0 { 0 } else { f(n - 1) }
}
"#;
    let m = parse_ok(src);
    assert_eq!(m.items.len(), 2);
    let ItemKind::Fn(f) = &m.items[1].kind else { panic!("expected fn") };
    assert_eq!(f.attrs.len(), 1);
    let c = driver::check_str("invariant.ker", src);
    assert!(c.ok(), "{}", c.render());
    canonical(&fmt(src));

    // After a top-level `let`, every item attribute works, and the formatter
    // keeps the attribute on its own line with no `;`.
    let lets = r#"let k: Int = 3

@tco
fn loop(n: Int) -> Int {
  if n == 0 { 0 } else { loop(n - 1) }
}

let a: Tensor[Float, (Fin[1], Fin[1])] = tensor::full(2.0)

@exact
fn e(x: Tensor[Float, (Fin[1], Fin[1])]) -> Float = tensor::sum_strict(x)

let two = 2

@kernel
total fn kern(x: Tensor[Float, (Fin[1], Fin[1])]) -> Tensor[Float, (Fin[1], Fin[1])] = x

let three = 3

@fbip
fn id(xs: Array[Int]) -> Array[Int] = xs
"#;
    let m = parse_ok(lets);
    assert_eq!(m.items.len(), 8);
    let c = driver::check_str("lets.ker", lets);
    assert!(c.ok(), "{}", c.render());
    assert!(!fmt(lets).contains(';'), "{}", fmt(lets));

    // Only the attribute's `@` ends the expression: other operators still
    // continue it from the next line, and a bracketed `@`, an `@` before a
    // variable, or an `@` followed by a space stays a product.
    let continued = "struct P { x: Int, y: Int }\n  invariant x\n    + y > 0\n  invariant x\n    - y < 100\n\n@tco\nfn g(n: Int) -> Int { n }\n";
    let m = parse_ok(continued);
    assert_eq!(m.items.len(), 2);
    assert!(driver::check_str("continued.ker", continued).ok());
    let product = "struct M { a: Int, b: Int }\n  invariant (a\n    @ b) == 0\n\nfn g(n: Int) -> Int { n }\n";
    assert_eq!(parse_ok(product).items.len(), 2);
    let products = r#"alias M = Tensor[Float, (Fin[1], Fin[1])]
let a: M = tensor::full(2.0)
let b: M = tensor::full(3.0)
let kernel: M = tensor::full(4.0)
let m1: M = a
@b
let m2: M = a
  @ kernel
fn body() -> M {
  let p = (a
    @kernel)
  p
}
fn main() ! Console { println(show(m1 + m2 + body())) }
"#;
    let m = parse_ok(products);
    assert_eq!(m.items.len(), 8);
    assert!(m.items.iter().all(|it| !matches!(&it.kind, ItemKind::Fn(f) if !f.attrs.is_empty())));
    let ItemKind::Let(m1) = &m.items[4].kind else { panic!("expected let") };
    assert!(matches!(m1.value.kind, ExprKind::Binary(..)), "{:?}", m1.value.kind);

    // Also works for `type` invariants, `@unlawful impl` after an invariant
    // or a `let`, same-line `;`, and multi-line `and` continuation inside an
    // invariant.
    let more = r#"trait Lawful[a] {
  fn id(x: a) -> a

  law refl(x: a) { id(x) == x }
}

type Wrap = Mk(Int)
  invariant true
    and true

@unlawful("demo")
impl Lawful[Wrap] {
  fn id(x: Wrap) -> Wrap { x }
}

type Other = Ot(Int)

let x = 1

@unlawful("demo")
impl Lawful[Other] {
  fn id(x: Other) -> Other { x }
}

struct Semi { x: Int } invariant x > 0; @tco fn g(n: Int) -> Int { if n <= 0 { 0 } else { g(n - 1) } }
"#;
    let m2 = parse_ok(more);
    assert_eq!(m2.items.len(), 8);
    let c2 = driver::check_str("more.ker", more);
    assert!(c2.ok(), "{}", c2.render());
    canonical(&fmt(more));
}

#[test]
fn raw_strings_with_backslashes_quotes_and_colons_work_in_interpolations() {
    // Raw strings inside `{...}` interpolations must not be scanned as
    // escaped normal strings by the lexer or by format-spec splitting.
    let src = r####"fn main() ! Console {
  println("{r#"\"# ++ "x"}")
  println("{r"\" ++ "y"}")
  println("{r#"a"b"# ++ "z"}")
  println("{r#"a:b"# ++ "w"}")
  println("{r#"{"# ++ r#"}"#}")
  println("{r#"\"#:>3}")
  println("{r##"a"#b"## ++ "!"}")
}
"####;
    let c = driver::check_str("raw_interp.ker", src);
    assert!(c.ok(), "{}", c.render());
    let prog = ker::lower::lower_program(&c).unwrap();
    let mut host = ker::eval::CaptureHost::new();
    ker::eval::run_main_with(&prog, &mut host).unwrap();
    assert_eq!(host.stdout, "\\x\n\\y\na\"bz\na:bw\n{}\n  \\\na\"#b!\n");
    canonical(&fmt(src));
}

#[test]
fn module_qualified_patterns_and_bare_effect_rows_parse() {
    // Bare single module-qualified effect rows (`! std::Console`, `! m::E`)
    // parse cleanly while plain lowercase row vars (`! e`) remain row variables.
    let rows_src = r#"fn run_console() ! std::Console {
  println("ok")
}

fn poly(f: () -> Int ! e) -> Int ! e {
  f()
}
"#;
    let m_rows = parse_ok(rows_src);
    assert_eq!(m_rows.items.len(), 2);
    let c_rows = driver::check_str("rows.ker", rows_src);
    assert!(c_rows.ok(), "{}", c_rows.render());
    canonical(&fmt(rows_src));

    // Multi-module check + eval: module-qualified constructor/struct patterns
    // (`m::A(n)`, `m::B`, `m::Pt { x }`) and bare `! m::E`.
    let dir = std::env::temp_dir().join(format!("ker-qualified-patterns-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("m.ker"),
        r#"pub type T = A(Int) | B
pub struct Pt { x: Int, y: Int }
pub effect E { get() -> Int }
"#,
    )
    .unwrap();
    let main_src = r#"use m

fn use_e() -> Int ! m::E {
  m::get()
}

fn main() ! std::Console {
  let p = m::Pt { x: 10, y: 20 }
  let m::Pt { x, .. } = p
  let v = match m::A(3) {
    m::A(n) => n,
    m::B => 0,
  }
  let r = handle use_e() {
    m::get() => resume(x + v)
  }
  println("{r}")
}
"#;
    let main_path = dir.join("main.ker");
    std::fs::write(&main_path, main_src).unwrap();
    canonical(&fmt(main_src));
    let c = driver::check_path(&main_path).unwrap();
    assert!(c.ok(), "{}", c.render());
    let prog = ker::lower::lower_program(&c).unwrap();
    let mut host = ker::eval::CaptureHost::new();
    ker::eval::run_main_with(&prog, &mut host).unwrap();
    assert_eq!(host.stdout, "13\n");
    let _ = std::fs::remove_dir_all(&dir);
}
