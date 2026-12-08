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
    assert!(warm < 50.0, "warm p95 {warm:.2} ms");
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
