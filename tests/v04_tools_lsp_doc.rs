use std::io::Cursor;
use std::time::Instant;

use ker::ide::{docgen, kerd::KerdDb, lsp::*};
use ker::json::Json;

fn p95(samples: &mut [f64]) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[(samples.len() * 95).div_ceil(100) - 1]
}

#[test]
fn incremental_50k_loc() {
    let mut db = KerdDb::new();
    let mut sources = Vec::new();
    // 100 modules, 500 actual source lines each. One imported module has
    // downstream clients while the other modules are independent.
    for i in 0..100 {
        let mut source = String::new();
        if i == 1 {
            source.push_str("use m0\npub fn imported() -> Int { m0::f0(0) }\n");
        }
        for j in 0..50 {
            source.push_str(&format!("{}fn f{j}(x: Int) -> Int {{\n  let y = x + {j}\n  let z = y + 1\n  let a = z + 2\n  let b = a + 3\n  let c = b + 4\n  let d = c + 5\n  let e = d + 6\n  e\n}}\n",if j==0 {"pub "} else {""}));
        }
        db.set_file(format!("m{i}.ker"), source.clone());
        sources.push(source);
    }
    assert!(sources.iter().map(|s| s.lines().count()).sum::<usize>() >= 50_000);
    let start = Instant::now();
    let diagnostics = db.diagnostics("m0.ker");
    assert!(diagnostics.iter().all(|d| !d.is_error()), "{diagnostics:?}");
    eprintln!(
        "cold 50k workspace: {:.2} ms",
        start.elapsed().as_secs_f64() * 1000.0
    );
    assert_eq!(db.stats().cache_misses, 100);
    for i in 0..100 {
        assert!(db
            .diagnostics(&format!("m{i}.ker"))
            .iter()
            .all(|d| !d.is_error()));
    }
    let initial = db.fingerprints("m0.ker").unwrap();
    let mut warm = Vec::new();
    for i in 0..20 {
        let prior = db.stats();
        let edited = sources[0].replace("let e = d + 6", &format!("let e = d + {}", 7 + i));
        let t = Instant::now();
        db.set_file("m0.ker", edited);
        assert!(db.diagnostics("m0.ker").iter().all(|d| !d.is_error()));
        warm.push(t.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(db.stats().cache_misses, prior.cache_misses + 1);
        assert_eq!(
            db.fingerprints("m0.ker").unwrap().interface,
            initial.interface
        );
        let before_client = db.stats();
        assert!(db.diagnostics("m1.ker").iter().all(|d| !d.is_error()));
        assert_eq!(db.stats().cache_hits, before_client.cache_hits + 1);
        assert_eq!(db.stats().cache_misses, before_client.cache_misses);
    }
    let warm = p95(&mut warm);
    eprintln!("warm module diagnostics p95: {warm:.2} ms");
    // Cold per-module samples measured with a fresh database; this is
    // distinct from warm rechecks and from initial workspace population.
    let mut cold = Vec::new();
    for i in 0..10 {
        let mut fresh = KerdDb::new();
        let t = Instant::now();
        fresh.set_file("sample.ker", sources[i + 2].clone());
        assert!(fresh
            .diagnostics("sample.ker")
            .iter()
            .all(|d| !d.is_error()));
        cold.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    eprintln!("cold module diagnostics p95: {:.2} ms", p95(&mut cold));
    // A shared CI runner checks a module several times slower than a
    // development machine, so its limit is wider.
    let max_ms = if std::env::var_os("CI").is_some() { 200.0 } else { 50.0 };
    assert!(warm < max_ms, "warm p95 {warm:.2} ms (limit {max_ms} ms)");
    // A public interface change invalidates actual consumers, not all files.
    let before = db.stats();
    db.set_file(
        "m0.ker",
        sources[0].replace("pub fn f0(x: Int)", "fn f0(x: Int)"),
    );
    db.diagnostics("m0.ker");
    assert_eq!(db.stats().cache_misses, before.cache_misses + 2);
    assert!(db.diagnostics("m1.ker").iter().any(|d| d.is_error()));
}

#[test]
fn real_holes_rank_and_preserve_authority() {
    let mut db = KerdDb::new();
    db.set_file("hole.ker", "fn f(x: Int, y: Int) -> Int { ?answer }\n");
    let holes = db.holes("hole.ker");
    assert_eq!(holes.len(), 1);
    let h = &holes[0];
    assert!(h.candidates.iter().any(|c| c.expr == "x"), "{h:?}");
    assert!(h.candidates.iter().any(|c| c.expr == "y"), "{h:?}");
    assert!(h.single_repair_edit.is_none());
    assert!(db
        .diagnostics("hole.ker")
        .iter()
        .filter(|d| d.code == "H_HOLE")
        .all(|d| d.repairs.is_empty()));

    db.set_file(
        "util.ker",
        "pub type Token = Token\npub total fn make() -> Token { Token }\n",
    );
    db.set_file("hole.ker", "use util\nfn f() -> util::Token { ?answer }\n");
    let holes = db.holes("hole.ker");
    assert!(
        holes[0].candidates.iter().any(|c| c.expr == "util::make()"),
        "{holes:?}"
    );
    assert!(holes[0].single_repair_edit.is_none());

    db.set_file("effect.ker","type Ticket = Ticket\neffect Ask { ask() -> Ticket, }\nfn f() -> Ticket ! {Ask} { ?answer }\n");
    let holes = db.holes("effect.ker");
    assert!(
        holes[0].candidates.iter().any(|c| c.expr == "Ask::ask()"),
        "{holes:?}"
    );
    db.set_file("effect.ker","type Ticket = Ticket\neffect Ask { ask() -> Ticket, }\nfn f() -> Ticket ! {} { ?answer }\n");
    let holes = db.holes("effect.ker");
    assert!(
        holes[0].candidates.iter().all(|c| !c.expr.contains("ask")),
        "{holes:?}"
    );
}

fn request(id: i64, method: &str, params: Json) -> Json {
    Json::obj()
        .with("jsonrpc", "2.0")
        .with("id", id)
        .with("method", method)
        .with("params", params)
}
fn notify(method: &str, params: Json) -> Json {
    Json::obj()
        .with("jsonrpc", "2.0")
        .with("method", method)
        .with("params", params)
}
fn doc(uri: &str) -> Json {
    Json::obj().with("uri", uri)
}
fn at(uri: &str, line: usize, character: usize) -> Json {
    Json::obj().with("textDocument", doc(uri)).with(
        "position",
        Json::obj().with("line", line).with("character", character),
    )
}

#[test]
fn framed_lsp_lifecycle_and_utf16() {
    let uri = "file:///project/test.ker";
    let bad = "/// Docs <&>\nfn f(x: Int) -> Int { x }\nfn g() -> Int { f(\"wrong\") }\n";
    let good = bad.replace("\"wrong\"", "1");
    let mut messages = vec![
        request(1, "initialize", Json::obj()),
        notify("initialized", Json::obj()),
        notify(
            "textDocument/didOpen",
            Json::obj().with(
                "textDocument",
                doc(uri).with("text", bad).with("version", 1_i64),
            ),
        ),
        notify(
            "textDocument/didChange",
            Json::obj()
                .with("textDocument", doc(uri).with("version", 2_i64))
                .with(
                    "contentChanges",
                    Json::Array(vec![Json::obj()
                        .with(
                            "range",
                            Json::obj()
                                .with(
                                    "start",
                                    Json::obj().with("line", 2_i64).with("character", 18_i64),
                                )
                                .with(
                                    "end",
                                    Json::obj().with("line", 2_i64).with("character", 25_i64),
                                ),
                        )
                        .with("text", "1")]),
                ),
        ),
        request(2, "textDocument/hover", at(uri, 2, 16)),
        request(3, "textDocument/definition", at(uri, 2, 16)),
        request(4, "textDocument/completion", at(uri, 2, 17)),
        request(
            5,
            "textDocument/formatting",
            Json::obj().with("textDocument", doc(uri)),
        ),
        request(
            6,
            "textDocument/documentSymbol",
            Json::obj().with("textDocument", doc(uri)),
        ),
        notify(
            "textDocument/didClose",
            Json::obj().with("textDocument", doc(uri)),
        ),
        request(7, "shutdown", Json::Null),
        notify("exit", Json::Null),
    ];
    let mut input = Vec::new();
    for m in messages.drain(..) {
        write_lsp_message(&mut input, &m.to_compact()).unwrap();
    }
    let mut server = LspServer::new();
    let mut output = Vec::new();
    assert!(server.run(&mut Cursor::new(input), &mut output).unwrap());
    let mut cursor = Cursor::new(output);
    let mut replies = Vec::new();
    while let Some(body) = read_lsp_message(&mut cursor).unwrap() {
        replies.push(Json::parse(&body).unwrap());
    }
    let reply = |id| {
        replies
            .iter()
            .find(|m| m.get("id").and_then(Json::as_i64) == Some(id))
            .unwrap()
            .get("result")
            .unwrap()
    };
    assert_eq!(
        reply(1).get("capabilities").unwrap().get("hoverProvider"),
        Some(&Json::Bool(true))
    );
    let diags: Vec<_> = replies
        .iter()
        .filter(|m| {
            m.get("method").and_then(Json::as_str) == Some("textDocument/publishDiagnostics")
        })
        .collect();
    assert_eq!(diags.len(), 3);
    assert!(!diags[0]
        .get("params")
        .unwrap()
        .get("diagnostics")
        .unwrap()
        .as_array()
        .unwrap()
        .is_empty());
    assert!(
        diags[1]
            .get("params")
            .unwrap()
            .get("diagnostics")
            .unwrap()
            .as_array()
            .unwrap()
            .is_empty(),
        "{replies:?}"
    );
    assert!(reply(2).to_compact().contains("Docs <&>"));
    assert_eq!(reply(3).get("uri").and_then(Json::as_str), Some(uri));
    assert!(reply(4).to_compact().contains("\"label\":\"f\""));
    assert!(reply(5).to_compact().contains(
        &ker::fmt::format_source(&good)
            .unwrap()
            .escape_debug()
            .to_string()
    ));
    assert_eq!(reply(6).as_array().unwrap().len(), 2);
    assert_eq!(reply(7), &Json::Null);
    assert_eq!(ker::ide::kerd::byte_offset("a😀b", 0, 3), Some(5));
    assert_eq!(ker::ide::kerd::byte_offset("a😀b", 0, 2), None);
    assert!(read_lsp_message(&mut Cursor::new(
        b"Content-Length: 1\r\nContent-Length: 2\r\n\r\n"
    ))
    .is_err());
}

#[test]
fn docs_deterministic_and_doctests() {
    let source = r#"//! Module <&> "'.
//! ```ker
//! test "passes" { assert true }
//! ```
type Hidden = Hidden
/// A <tag> & "quoted" 'word'.
/// ```ker
/// test "fails" { assert false }
/// ```
/// ```ker,compile_fail
/// fn broken() -> Int { "wrong" }
/// ```
/// ```ker,ignore
/// gibberish
/// ```
pub total fn z(x: Int) -> Int { x }
/// another
pub struct Apple { value: Int }
"#;
    let checked = ker::driver::check_str("doc.ker", source);
    assert!(checked.ok(), "{}", checked.render());
    let docs = docgen::extract_docs(&checked);
    assert_eq!(docs.len(), 1);
    let m = &docs[0];
    assert_eq!(
        m.items.iter().map(|i| i.name.as_str()).collect::<Vec<_>>(),
        vec!["Apple", "z"]
    );
    let md = docgen::render_module_markdown(m);
    let html = docgen::render_module_html(m);
    let other = docgen::extract_docs(&ker::driver::check_str("doc.ker", source));
    assert_eq!(md, docgen::render_module_markdown(&other[0]));
    assert_eq!(html, docgen::render_module_html(&other[0]));
    for entity in ["&lt;", "&gt;", "&amp;", "&quot;", "&#39;"] {
        assert!(html.contains(entity));
    }
    assert!(!html.contains("<tag>"));
    let report = docgen::run_doctests(m);
    use docgen::DocTestStatus::*;
    assert_eq!(
        report.iter().map(|r| r.status).collect::<Vec<_>>(),
        vec![Pass, Fail, Pass, Skipped],
        "{report:?}"
    );
    assert_eq!(report[1].test.item, "z");
    assert_eq!(report[1].test.line, 7);
}

#[test]
fn unique_and_composed_holes() {
    let mut db = KerdDb::new();
    db.set_file("hidden.ker", "pub opaque type Token = Token\n");
    db.set_file(
        "single.ker",
        "use hidden\nfn f(x: hidden::Token) -> hidden::Token { ?answer }\n",
    );
    let reports = db.holes("single.ker");
    assert_eq!(reports.len(), 1, "{reports:?}");
    assert_eq!(
        reports[0]
            .candidates
            .iter()
            .map(|c| c.expr.as_str())
            .collect::<Vec<_>>(),
        vec!["x"],
        "{reports:?}"
    );
    assert_eq!(
        reports[0]
            .single_repair_edit
            .as_ref()
            .map(|e| e.replacement.as_str()),
        Some("x"),
        "{reports:?}"
    );
    let filled = reports[0]
        .single_repair_edit
        .as_ref()
        .unwrap()
        .apply(db.text("single.ker").unwrap())
        .unwrap();
    assert!(ker::driver::check(ker::driver::load(
        "single.ker",
        &filled,
        &ker::driver::memory_loader(vec![(
            "hidden.ker".into(),
            db.text("hidden.ker").unwrap().into()
        )])
    ))
    .ok());

    db.set_file("pipeline.ker","type Input = Input\ntype Mid = Mid\ntype Output = Output\ntotal fn a(x: Input) -> Mid { Mid }\ntotal fn b(x: Mid) -> Output { Output }\nfn f(x: Input) -> Output { ?answer }\n");
    let reports = db.holes("pipeline.ker");
    assert!(
        reports[0].candidates.iter().any(|c| c.expr == "b(a(x))"),
        "{reports:?}"
    );
}

#[test]
fn imported_spans_refresh_without_rechecking_client() {
    let mut db = KerdDb::new();
    let lib = "file:///project/util.ker";
    let client = "file:///project/main.ker";
    let src = "/// old doc\npub total fn inc(x: Int) -> Int { x }\n";
    let main = "use util\nfn f(x: Int) -> Int {\n  let local = x\n  util::inc(local)\n}\n";
    db.set_file(client, main);
    assert!(db.diagnostics(client).iter().any(|d| d.is_error()));
    db.set_file(lib, src);
    assert!(db.diagnostics(client).iter().all(|d| !d.is_error()));
    let before = db.goto_definition(client, 3, 8).unwrap();
    assert_eq!(before.uri, lib);
    assert_eq!(&src[before.span.start..before.span.end], "inc");
    let local = db.goto_definition(client, 3, 13).unwrap();
    assert_eq!(local.uri, client);
    assert_eq!(&main[local.span.start..local.span.end], "local");
    assert!(db
        .completions(client, 3, 13, "loc")
        .iter()
        .any(|c| c.label == "local"));
    let old = db.stats().cache_misses;
    let edited = "\n\n/// new doc\npub total fn inc(x: Int) -> Int { x + 1 }\n";
    db.set_file(lib, edited);
    let after = db.goto_definition(client, 3, 8).unwrap();
    assert_eq!(db.stats().cache_misses, old + 1);
    assert_ne!(before.span, after.span);
    assert_eq!(&edited[after.span.start..after.span.end], "inc");
    assert_eq!(db.hover(client, 3, 8).unwrap().doc, "new doc");
    db.close_file(lib);
    assert!(db.diagnostics(client).iter().any(|d| d.is_error()));
}

#[test]
fn all_document_symbol_kinds_and_statement_doctest() {
    let source = r#"//! ```ker
//! let n = 2
//! assert n == 2
//! ```
pub type Choice = A | B
pub struct Data { value: Int }
pub alias Number = Int
pub effect Ask { ask() -> Int, }
pub trait Named[a] { fn name(self: a) -> String }
/// A function.
@tco pub total fn identity(x: Int) -> Int { x }
"#;
    let mut db = KerdDb::new();
    db.set_file("symbols.ker", source);
    let symbols = db.symbols("symbols.ker");
    let kinds: std::collections::BTreeSet<_> = symbols.iter().map(|s| s.kind.as_str()).collect();
    assert_eq!(
        kinds,
        ["enum", "struct", "type", "effect", "trait", "fn"]
            .into_iter()
            .collect()
    );
    let checked = db.checked("symbols.ker").unwrap();
    assert!(
        checked
            .errors()
            .all(|d| d.message.contains("@tco") && d.message.contains("reserved")),
        "{}",
        checked.render()
    );
    let module = &docgen::extract_docs(checked)[0];
    let docs = docgen::render_module_markdown(module);
    assert!(docs.contains("@tco pub total fn identity"));
    assert_eq!(
        docgen::run_doctests(module)[0].status,
        docgen::DocTestStatus::Pass
    );
}

#[test]
fn body_sensitive_contract_clients_are_not_stale() {
    let mut db = KerdDb::new();
    db.set_file("util.ker", "pub total fn value() -> Int { 1 }\n");
    db.set_file("client.ker","use util\nfn needs(n: Int) -> Int\n  requires n > 0\n{ n }\nfn caller() -> Int { needs(util::value()) }\n");
    assert!(db.diagnostics("client.ker").iter().all(|d| !d.is_error()));
    let old_iface = db.fingerprints("util.ker").unwrap().interface;
    db.set_file("util.ker", "pub total fn value() -> Int { -1 }\n");
    let diags = db.diagnostics("client.ker");
    assert_eq!(db.fingerprints("util.ker").unwrap().interface, old_iface);
    assert!(diags.iter().any(|d| d.is_error()), "{diags:?}");
}

#[test]
fn every_tool_reports_backend_errors() {
    // Differentiation is resolved, and `@tco` loops are compiled, after the
    // front end: `ker check`, the language server and `compile_fail` doc
    // examples all report what a build would.
    let ad = "fn g(x: Float) -> Float ! Stdout { println(\"\"); x }\nfn main() ! Stdout { let _ = ad::grad(g)(1.0) }\n";
    let tco = include_str!("rc2/a14_fbip_unique_mutual.ker");
    for (name, src, code) in [("ad", ad, "E_AD_OUTER_EFFECT"), ("tco", tco, "E_TCO")] {
        let mut c = ker::driver::check_str("t.ker", src);
        assert!(c.ok(), "{name}: {}", c.render());
        ker::driver::check_backend(&mut c);
        assert!(c.diagnostics.iter().any(|d| d.code == code), "{name}: ker check: {}", c.render());

        let mut db = KerdDb::new();
        db.set_file("t.ker", src);
        let diags = db.diagnostics("t.ker");
        assert!(diags.iter().any(|d| d.code == code), "{name}: language server: {diags:?}");

        let doc: String = src.lines().map(|l| format!("/// {l}\n")).collect();
        let doc_src = format!("/// ```ker,compile_fail\n{doc}/// ```\npub fn f() -> Int {{ 1 }}\n");
        db.set_file("doc.ker", &doc_src);
        let checked = db.checked("doc.ker").unwrap();
        let module = &docgen::extract_docs(checked)[0];
        assert_eq!(docgen::run_doctests(module)[0].status, docgen::DocTestStatus::Pass, "{name}: doc test");
    }
}

#[test]
fn lsp_crlf_positions_round_trip_through_byte_offset_and_code_action() {
    // CRLF diagnostic spans ending after `\r` must publish
    // UTF-16 columns that `byte_offset` and `textDocument/codeAction` accept.
    use ker::ide::kerd::{byte_offset, position};
    let text = "\"a\r\n";
    let (line, col) = position(text, 3);
    assert_eq!((line, col), (0, 2));
    assert!(byte_offset(text, line, col).is_some(), "position(3) must round-trip");
    let text2 = "a\r\nb\u{1F600}c\nd";
    let got: Vec<_> = [1, 2, 3, 8, 10, 99].iter().map(|&o| position(text2, o)).collect();
    assert_eq!(got, [(0, 1), (0, 1), (1, 0), (1, 3), (2, 0), (2, 1)]);

    let mut srv = LspServer::new();
    srv.handle(request(1, "initialize", Json::obj()));
    let uri = "file:///crlf.ker";
    let msgs = srv.handle(Json::obj()
        .with("jsonrpc", "2.0")
        .with("method", "textDocument/didOpen")
        .with("params", Json::obj().with("textDocument", Json::obj()
            .with("uri", uri)
            .with("languageId", "ker")
            .with("version", 1_i64)
            .with("text", text))));
    let diag_range = msgs.iter()
        .find(|m| m.get("method").and_then(Json::as_str) == Some("textDocument/publishDiagnostics"))
        .and_then(|m| m.get("params"))
        .and_then(|p| p.get("diagnostics"))
        .and_then(Json::as_array)
        .and_then(|a| a.first())
        .and_then(|d| d.get("range"))
        .expect("expected diagnostic on unterminated CRLF string")
        .clone();
    let res = srv.handle(Json::obj()
        .with("jsonrpc", "2.0")
        .with("id", 2_i64)
        .with("method", "textDocument/codeAction")
        .with("params", Json::obj()
            .with("textDocument", Json::obj().with("uri", uri))
            .with("range", diag_range)
            .with("context", Json::obj().with("diagnostics", Json::Array(vec![])))));
    assert!(
        res[0].get("error").is_none(),
        "codeAction on published CRLF diagnostic range must not fail: {:?}",
        res[0]
    );
}

#[test]
fn hole_validation_preserves_field_and_named_arg_labels_matching_fn_name() {
    // `rename_self` must not rename struct field labels or
    // named arguments that happen to share the enclosing function's name.
    let mut db = KerdDb::new();
    db.set_file(
        "self_field.ker",
        "struct Box { f: Int }\nfn f(b: Box) -> Int {\n  let x = Box { f: 1 }\n  ?ans\n}\n",
    );
    let r = db.holes("self_field.ker");
    assert!(!r[0].candidates.is_empty(), "expected hole candidates in self_field.ker");

    db.set_file(
        "self_named_arg.ker",
        "fn g(f: Int) -> Int = f\nfn f(a: Int) -> Int {\n  let x = g(f: a)\n  ?ans\n}\n",
    );
    let r2 = db.holes("self_named_arg.ker");
    assert!(!r2[0].candidates.is_empty(), "expected hole candidates in self_named_arg.ker");
}

#[test]
fn nodes_index_comprehension_and_named_arg_bodies_for_holes_and_hover() {
    // Holes and hover inside tensor/generator comprehensions
    // (and named arguments) must be indexed by `Nodes::expr`.
    let mut db = KerdDb::new();
    db.set_file(
        "comp_hole.ker",
        "fn f() -> Float {\n  let t: Tensor[Float, Fin[3]] = [i => 2.0]\n  sum(for i => ?v)\n}\n",
    );
    let r = db.holes("comp_hole.ker");
    assert!(!r.is_empty(), "expected a hole report");
    assert!(!r[0].candidates.is_empty(), "expected hole candidates inside comprehension: {:?}", r);
    // Hover on `2.0` inside `[i => 2.0]` should also resolve.
    assert!(db.hover("comp_hole.ker", 1, 39).is_some(), "expected hover inside tensor comprehension");
}

#[test]
fn lsp_as_pattern_definition_and_struct_type_references() {
    // An `as x` binder is the `x` after `as`, not an earlier field label `x`.
    // A type's references are every place the checker resolved its name: in
    // a signature (a trait method's and an effect operation's too), an alias,
    // a struct literal and a struct pattern.
    let src = "struct Point { x: Int = 0, y: Int = 0 }\nfn f(p: Point) -> Int {\n  let q = Point { x: 1, y: 2 }\n  let a = match p { Point { x: v, y: _ } as x => x.x }\n  q.x + a\n}\ntrait Mk[a] {\n  fn mk(x: a) -> Point\n}\neffect Get {\n  get() -> Point\n}\nalias Pt = Point\n";
    let mut db = KerdDb::new();
    db.set_file("as_pattern.ker", src);

    // `x` in `=> x.x` (line 3, col 49) jumps to `as x` (col 44), not field `x` (col 28).
    let def = db.goto_definition("as_pattern.ker", 3, 49).expect("expected definition for as-pattern binder");
    let (_, def_col) = ker::ide::kerd::position(src, def.span.start);
    assert_eq!(def_col, 44, "expected `as x` at col 44, got col {def_col} ({:?})", &src[def.span.start..def.span.end]);

    // References on `Point` (line 0, col 8), without the declaration.
    let refs = db.references("as_pattern.ker", 0, 8, false);
    let mut at: Vec<(usize, usize)> = refs.iter().map(|r| ker::ide::kerd::position(src, r.span.start)).collect();
    at.sort();
    assert_eq!(at, [(1, 8), (2, 10), (3, 20), (7, 17), (10, 11), (12, 11)], "{refs:?}");
    for r in &refs {
        assert_eq!(&src[r.span.start..r.span.end], "Point");
    }
    // Go to definition from a trait method's return type.
    let def = db.goto_definition("as_pattern.ker", 7, 18).expect("expected definition for `Point`");
    assert_eq!(ker::ide::kerd::position(src, def.span.start), (0, 7));

    // A constructor in a pattern goes to its declaration, and its
    // references include the patterns, by name.
    let shapes = "type Shape = Dot | Box(Int)\nfn f(s: Shape) -> Int {\n  match s { Dot => 0, Box(n) => n }\n}\nfn g() -> Shape = Box(1)\n";
    db.set_file("shapes.ker", shapes);
    for (col, want) in [(12, 13), (22, 19)] {
        let def = db.goto_definition("shapes.ker", 2, col).expect("expected definition for a pattern constructor");
        assert_eq!(ker::ide::kerd::position(shapes, def.span.start), (0, want), "{def:?}");
    }
    let refs = db.references("shapes.ker", 4, 18, false);
    let mut at: Vec<(usize, usize)> = refs.iter().map(|r| ker::ide::kerd::position(shapes, r.span.start)).collect();
    at.sort();
    assert_eq!(at, [(2, 22), (4, 18)], "{refs:?}");
    assert!(refs.iter().all(|r| &shapes[r.span.start..r.span.end] == "Box"), "{refs:?}");

    // A qualified type name goes to the module that declares it.
    db.set_file("b.ker", "pub struct Pt { x: Int }\n");
    db.set_file("a.ker", "use b\npub fn f(p: b::Pt) -> Int { p.x }\n");
    let def = db.goto_definition("a.ker", 1, 15).expect("expected definition for `b::Pt`");
    assert!(def.uri.ends_with("b.ker"), "{def:?}");

    // No synthetic `$default:` symbols.
    let syms = db.symbols("as_pattern.ker");
    assert!(syms.iter().all(|s| !s.name.starts_with('$')), "synthetic symbol leaked: {syms:?}");
}

#[test]
fn lsp_colon_dot_completion_and_dot_signature_help() {
    // A single `:` ends the completion prefix, `.` completes the receiver's
    // fields and methods instead of globals, and `xs.push(|1` shows the
    // dot-call target, not an unrelated free `push`.
    let src = "struct Point { x_val: Int, y_val: Int }\nfn push(a: Int, b: Int) -> Int = a + b\nfn f(p: Point, xs: Array[Int], x:In) {\n  let a = p.\n  let q = xs.push(1)\n}\n";
    let mut srv = LspServer::new();
    srv.handle(request(1, "initialize", Json::obj()));
    let uri = "file:///completion.ker";
    srv.handle(notify("textDocument/didOpen", Json::obj().with("textDocument", doc(uri).with("text", src).with("version", 1_i64))));

    // `x:In|` (line 2, col 35) completes `Int`.
    let c_colon = srv.handle(request(2, "textDocument/completion", at(uri, 2, 35)));
    let labels_colon: Vec<&str> = c_colon[0].get("result").and_then(Json::as_array).unwrap().iter().filter_map(|i| i.get("label").and_then(Json::as_str)).collect();
    assert!(labels_colon.contains(&"Int"), "expected `Int` after `x:In`, got {labels_colon:?}");

    // `p.|` (line 3, col 12) offers `x_val` and `y_val`, not the globals `Add` or `Args`.
    let c_dot = srv.handle(request(3, "textDocument/completion", at(uri, 3, 12)));
    let labels_dot: Vec<&str> = c_dot[0].get("result").and_then(Json::as_array).unwrap().iter().filter_map(|i| i.get("label").and_then(Json::as_str)).collect();
    assert!(labels_dot.contains(&"x_val") && labels_dot.contains(&"y_val"), "expected Point fields on `p.`, got {labels_dot:?}");
    assert!(!labels_dot.contains(&"Add") && !labels_dot.contains(&"Args"), "must not dump globals on `p.`, got {labels_dot:?}");

    // A receiver is read from the checked program, never guessed from an
    // annotation in the text: this `p` is the local Int.
    let uri = "file:///shadowed.ker";
    let src = "struct Point { x_val: Int, y_val: Int }\nfn f(p: Point) {\n  let p = 3\n  let a = p.\n}\n";
    srv.handle(notify("textDocument/didOpen", Json::obj().with("textDocument", doc(uri).with("text", src).with("version", 1_i64))));
    let c_dot = srv.handle(request(6, "textDocument/completion", at(uri, 3, 12)));
    let labels_dot: Vec<&str> = c_dot[0].get("result").and_then(Json::as_array).unwrap().iter().filter_map(|i| i.get("label").and_then(Json::as_str)).collect();
    assert!(!labels_dot.contains(&"x_val") && labels_dot.contains(&"to_float"), "expected Int's dot calls on the shadowing `p.`, got {labels_dot:?}");

    // `xs.push(|1` being typed (line 2, col 18) does not show the free `fn push(a: Int, b: Int) -> Int`.
    let uri = "file:///dot_sig.ker";
    let src = "fn push(a: Int, b: Int) -> Int = a + b\nfn f(xs: Array[Int]) {\n  let q = xs.push(1\n}\n";
    srv.handle(notify("textDocument/didOpen", Json::obj().with("textDocument", doc(uri).with("text", src).with("version", 1_i64))));
    let sh = srv.handle(request(4, "textDocument/signatureHelp", at(uri, 2, 18)));
    let sig_label = sh[0].get("result").and_then(|r| r.get("signatures")).and_then(Json::as_array).and_then(|a| a.first()).and_then(|s| s.get("label")).and_then(Json::as_str).unwrap_or("");
    assert!(!sig_label.contains("a: Int, b: Int"), "dot-call signature help must not return unrelated free fn push: {sig_label}");
    assert!(sig_label.contains("Array"), "expected Array push signature, got: {sig_label}");

    // `h.op(|1)` shows the capability operation.
    let src = "cap effect E { op(x: Int, y: Int = 20) -> Int }\nfn g() -> Int = handle { h.op(1) } as h { op(x, y) => resume(x + y) }\n";
    let uri = "file:///cap_sig.ker";
    srv.handle(notify("textDocument/didOpen", Json::obj().with("textDocument", doc(uri).with("text", src).with("version", 1_i64))));
    let sh = srv.handle(request(5, "textDocument/signatureHelp", at(uri, 1, 30)));
    let sig_label = sh[0].get("result").and_then(|r| r.get("signatures")).and_then(Json::as_array).and_then(|a| a.first()).and_then(|s| s.get("label")).and_then(Json::as_str).unwrap_or("");
    assert!(sig_label.starts_with("op(Int, Int) -> Int"), "expected the operation's signature, got: {sig_label}");
    // The capability is the receiver, not the operation's first parameter.
    let active = sh[0].get("result").and_then(|r| r.get("activeParameter")).and_then(Json::as_i64);
    assert_eq!(active, Some(0), "{:?}", sh[0]);
}
