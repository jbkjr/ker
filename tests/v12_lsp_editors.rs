//! v1.2 Wave 4B: `ker lsp` hardening and upgrades, and the VS Code/Cursor
//! and Zed editor extensions.
//!
//! * Framed lifecycle, `serverInfo.version`, every v1.2 capability.
//! * Semantic tokens (UTF-16, astral characters), inlay hints, signature
//!   help, references, enriched hover (effect rows, `extern "C"` /
//!   `Foreign` / trust status), completion kinds and documentation.
//! * `RepairEdit` code actions: `machine-applicable` is preferred and
//!   applying it removes the diagnostic; `authority-change` and `widens-api`
//!   are labelled and never preferred.
//! * Manifest diagnostics on `ker.toml` and `ker.caps`.
//! * Security: bounded framing (a counting reader proves an oversized
//!   `Content-Length`, a header flood and a junk flood are refused after a
//!   bounded number of bytes), strict `file://` authorities, workspace-root
//!   confinement (overlay-only outside the roots, no ancestor walk, no child
//!   processes), generation/version binding across close and reopen.
//! * Editor manifest and grammar parity with `src/lexer.rs`.
//! * The real VS Code client (`editors/vscode/extension.js`) driven end to
//!   end by `node --test editors/vscode/test/lsp_e2e.mjs`.
use std::io::{BufReader, Cursor, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use ker::ide::kerd::{file_uri_path, SEMANTIC_TOKEN_TYPES};
use ker::ide::lsp::*;
use ker::json::Json;

const KER: &str = env!("CARGO_BIN_EXE_ker");
const ROOT: &str = env!("CARGO_MANIFEST_DIR");

static NEXT: AtomicU64 = AtomicU64::new(0);

/// A temporary directory (canonical, so `file://` URIs and roots agree).
struct Temp(PathBuf);

impl Temp {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!("ker-v12-lsp-{tag}-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        std::fs::create_dir_all(&p).unwrap();
        Self(p.canonicalize().unwrap())
    }
    fn file(&self, rel: &str, text: &str) -> PathBuf {
        let p = self.0.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, text).unwrap();
        p
    }
    fn uri(&self, rel: &str) -> String {
        uri_of(&self.0.join(rel))
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn uri_of(p: &Path) -> String {
    format!("file://{}", p.display())
}

fn rpc(method: &str, id: Option<i64>, params: Json) -> Json {
    let mut m = Json::obj().with("jsonrpc", "2.0").with("method", method).with("params", params);
    if let Some(id) = id {
        m.push_field("id", id);
    }
    m
}

fn td(uri: &str) -> Json {
    Json::obj().with("uri", uri)
}

fn at(uri: &str, line: usize, character: usize) -> Json {
    Json::obj().with("textDocument", td(uri)).with("position", Json::obj().with("line", line).with("character", character))
}

fn open(uri: &str, version: i64, text: &str) -> Json {
    rpc("textDocument/didOpen", None, Json::obj().with("textDocument", Json::obj().with("uri", uri).with("languageId", "ker").with("version", version).with("text", text)))
}

fn change(uri: &str, version: i64, text: &str) -> Json {
    rpc(
        "textDocument/didChange",
        None,
        Json::obj().with("textDocument", Json::obj().with("uri", uri).with("version", version)).with("contentChanges", Json::Array(vec![Json::obj().with("text", text)])),
    )
}

fn close(uri: &str) -> Json {
    rpc("textDocument/didClose", None, Json::obj().with("textDocument", td(uri)))
}

/// An initialized in-process server; `root` is the authorized workspace.
fn server(root: Option<&Path>) -> LspServer {
    let mut s = LspServer::new();
    let mut params = Json::obj().with("capabilities", Json::obj());
    if let Some(r) = root {
        params.push_field("rootUri", uri_of(r));
    }
    let r = s.handle(rpc("initialize", Some(0), params));
    assert!(r[0].get("result").is_some(), "{r:?}");
    s.handle(rpc("initialized", None, Json::obj()));
    s
}

fn reply(msgs: &[Json], id: i64) -> Json {
    msgs.iter().find(|m| m.get("id").and_then(Json::as_i64) == Some(id)).and_then(|m| m.get("result")).cloned().unwrap_or_else(|| panic!("no reply {id}: {msgs:?}"))
}

fn request(s: &mut LspServer, id: i64, method: &str, params: Json) -> Json {
    let msgs = s.handle(rpc(method, Some(id), params));
    reply(&msgs, id)
}

/// The codes of the last diagnostics published for `uri` in `msgs`.
fn published(msgs: &[Json], uri: &str) -> Option<Vec<String>> {
    msgs.iter()
        .filter(|m| m.get("method").and_then(Json::as_str) == Some("textDocument/publishDiagnostics"))
        .filter(|m| m.get("params").and_then(|p| p.get("uri")).and_then(Json::as_str) == Some(uri))
        .last()
        .map(|m| m.get("params").and_then(|p| p.get("diagnostics")).and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(|d| d.get("code").and_then(Json::as_str).map(str::to_owned)).collect())
}

fn published_version(msgs: &[Json], uri: &str) -> Option<i64> {
    msgs.iter()
        .filter(|m| m.get("method").and_then(Json::as_str) == Some("textDocument/publishDiagnostics"))
        .filter(|m| m.get("params").and_then(|p| p.get("uri")).and_then(Json::as_str) == Some(uri))
        .last()
        .and_then(|m| m.get("params")?.get("version")?.as_i64())
}

fn arr(j: &Json) -> &[Json] {
    j.as_array().unwrap_or(&[])
}

fn s<'a>(j: &'a Json, k: &str) -> &'a str {
    j.get(k).and_then(Json::as_str).unwrap_or("")
}

/// The UTF-16 slice `[start, start+len)` of line `line`.
fn utf16_slice(text: &str, line: usize, start: usize, len: usize) -> String {
    let row: Vec<u16> = text.split('\n').nth(line).unwrap().encode_utf16().collect();
    String::from_utf16(&row[start..start + len]).unwrap()
}

/// Decode `semanticTokens/full` data into `(line, start, len, type, mods)`.
fn decode_tokens(data: &[Json]) -> Vec<(usize, usize, usize, usize, i64)> {
    assert_eq!(data.len() % 5, 0, "token data comes in fives");
    let (mut line, mut start) = (0usize, 0usize);
    data.chunks(5)
        .map(|c| {
            let v: Vec<i64> = c.iter().map(|x| x.as_i64().unwrap()).collect();
            assert!(v.iter().all(|x| *x >= 0), "{v:?}");
            if v[0] > 0 {
                line += v[0] as usize;
                start = v[1] as usize;
            } else {
                start += v[1] as usize;
            }
            (line, start, v[2] as usize, v[3] as usize, v[4])
        })
        .collect()
}

fn ty_index(name: &str) -> usize {
    SEMANTIC_TOKEN_TYPES.iter().position(|t| *t == name).unwrap()
}

// ---------------------------------------------------------------------------
// 1. Lifecycle, capabilities and the v1.2 queries
// ---------------------------------------------------------------------------

#[test]
fn framed_lifecycle_reports_v12_capabilities() {
    let mut input = Vec::new();
    for m in [
        rpc("initialize", Some(1), Json::obj().with("capabilities", Json::obj())),
        rpc("initialized", None, Json::obj()),
        open("file:///v12/a.ker", 1, "fn f() -> Int { 1 }\n"),
        rpc("shutdown", Some(2), Json::Null),
        rpc("exit", None, Json::Null),
    ] {
        input.extend(frame_lsp_message(&m.to_compact()));
    }
    let mut out = Vec::new();
    let clean = LspServer::new().run(&mut Cursor::new(input), &mut out).unwrap();
    assert!(clean);
    let mut cursor = Cursor::new(out);
    let mut msgs = Vec::new();
    while let Some(body) = read_lsp_message(&mut cursor).unwrap() {
        msgs.push(Json::parse(&body).unwrap());
    }
    let init = reply(&msgs, 1);
    let info = init.get("serverInfo").unwrap();
    assert_eq!(s(info, "version"), "1.2.0");
    assert_eq!(s(info, "version"), env!("CARGO_PKG_VERSION"));
    let caps = init.get("capabilities").unwrap();
    for key in ["hoverProvider", "definitionProvider", "referencesProvider", "documentFormattingProvider", "documentSymbolProvider", "inlayHintProvider"] {
        assert_eq!(caps.get(key).and_then(Json::as_bool), Some(true), "{key}");
    }
    let legend = caps.get("semanticTokensProvider").and_then(|p| p.get("legend")).unwrap();
    let types: Vec<&str> = arr(legend.get("tokenTypes").unwrap()).iter().filter_map(Json::as_str).collect();
    assert_eq!(types, ["namespace", "type", "enumMember", "interface", "function", "parameter", "variable", "property", "keyword", "decorator", "comment", "string", "number", "operator"]);
    assert_eq!(caps.get("semanticTokensProvider").and_then(|p| p.get("full")).and_then(Json::as_bool), Some(true));
    let sig: Vec<&str> = arr(caps.get("signatureHelpProvider").and_then(|p| p.get("triggerCharacters")).unwrap()).iter().filter_map(Json::as_str).collect();
    assert_eq!(sig, ["(", ","]);
    let kinds: Vec<&str> = arr(caps.get("codeActionProvider").and_then(|p| p.get("codeActionKinds")).unwrap()).iter().filter_map(Json::as_str).collect();
    assert_eq!(kinds, ["quickfix"]);
    assert_eq!(published(&msgs, "file:///v12/a.ker"), Some(vec![]));
    assert_eq!(reply(&msgs, 2), Json::Null);
}

const SAMPLE: &str = "/// Adds two numbers.\nfn add(x: Int, y: Int) -> Int { x + y }\n\nfn main() ! {Console} {\n  let s = add(1, 2)\n  var t = \"🚀\"\n  println(\"{t} 🚀 {show(s)}\")\n  let o = Some(s)\n  // done 🚀\n}\n";

#[test]
fn semantic_tokens_distinguish_matrix_products_from_annotations() {
    let uri = "file:///v12/matmul.ker";
    let text = "alias M = Tensor[Float, (Fin[1], Fin[1])]
@kernel total fn mm(a: M, b: M) -> M = a@b
fn product(a: M, b: M) -> M = a @ b
fn tight(a: M, b: M) -> M = a @b
fn multi(a: M, b: M) -> M = (a
    @b)
fn qualified(a: M) -> M = (a
    @tensor::transpose(a))
type Event = @tag(1) Idle {}
";
    let mut srv = server(None);
    let msgs = srv.handle(open(uri, 1, text));
    assert_eq!(published(&msgs, uri), Some(vec![]), "{msgs:?}");
    let reply = request(&mut srv, 5, "textDocument/semanticTokens/full", Json::obj().with("textDocument", td(uri)));
    let toks = decode_tokens(arr(reply.get("data").unwrap()));
    let types = |word: &str| toks.iter().filter_map(|&(l, start, len, ty, _)| {
        (utf16_slice(text, l, start, len) == word).then_some(SEMANTIC_TOKEN_TYPES[ty])
    }).collect::<Vec<_>>();
    assert_eq!(types("@"), ["decorator", "operator", "operator", "operator", "operator", "operator", "decorator"]);
    assert_eq!(types("kernel"), ["decorator"]);
    assert_eq!(types("tag"), ["decorator"]);
    assert_eq!(types("b"), ["parameter"; 8]);
}

#[test]
fn semantic_tokens_are_utf16_exact_and_classified() {
    let uri = "file:///v12/tokens.ker";
    let mut srv = server(None);
    let msgs = srv.handle(open(uri, 1, SAMPLE));
    assert_eq!(published(&msgs, uri), Some(vec![]), "{msgs:?}");
    let toks = request(&mut srv, 5, "textDocument/semanticTokens/full", Json::obj().with("textDocument", td(uri)));
    let toks = decode_tokens(arr(toks.get("data").unwrap()));
    assert!(toks.len() > 20, "{toks:?}");
    // Strictly increasing, non-empty, inside their lines.
    let mut last = (0, 0);
    for (i, &(line, start, len, ty, _)) in toks.iter().enumerate() {
        assert!(len > 0 && ty < SEMANTIC_TOKEN_TYPES.len());
        assert!(i == 0 || (line, start) > last, "{toks:?}");
        last = (line, start + len - 1);
        let row = SAMPLE.split('\n').nth(line).unwrap();
        assert!(start + len <= row.encode_utf16().count(), "token past end of line {line}");
    }
    let find = |text: &str, line: usize| toks.iter().find(|&&(l, st, len, _, _)| l == line && utf16_slice(SAMPLE, l, st, len) == text).copied().unwrap_or_else(|| panic!("no token {text:?} on line {line}: {toks:?}"));
    // Doc comments carry the documentation modifier (bit 3).
    let doc = find("/// Adds two numbers.", 0);
    assert_eq!((doc.3, doc.4 & 8), (ty_index("comment"), 8));
    assert_eq!(find("fn", 1).3, ty_index("keyword"));
    let add = find("add", 1);
    assert_eq!((add.3, add.4 & 1), (ty_index("function"), 1), "declaration");
    assert_eq!(find("x", 1).3, ty_index("parameter"));
    assert_eq!(find("Int", 1).3, ty_index("type"));
    assert_eq!(find("+", 1).3, ty_index("operator"));
    assert_eq!(find("Console", 3).3, ty_index("interface"));
    assert_eq!(find("add", 4).3, ty_index("function"));
    assert_eq!(find("1", 4).3, ty_index("number"));
    // The astral emoji is two UTF-16 units: the string after it and the
    // interpolated expressions are still exact.
    assert_eq!(find("\"🚀\"", 5).3, ty_index("string"));
    assert_eq!(find("t", 6).3, ty_index("variable"));
    assert_eq!(find("show", 6).3, ty_index("function"));
    assert_eq!(find("s", 6).3, ty_index("variable"));
    assert_eq!(find("Some", 7).3, ty_index("enumMember"));
    assert_eq!(find("// done 🚀", 8).3, ty_index("comment"));
}

#[test]
fn semantic_tokens_unterminated_interp_backslash_eof_does_not_panic() {
    // A 4-byte `"{"\` must not produce an out-of-bounds token span (end = 5)
    // or panic inside `semantic_tokens`.
    for text in ["\"{\"\\", "\"{\"\\é", "\"{\"\\\n", "\"{\"a\\"] {
        let lexed = ker::lexer::lex(text, ker::span::SourceId(0));
        for t in &lexed.tokens {
            assert!(t.span.end <= text.len(), "span {:?} exceeds len {} for {:?}", t.span, text.len(), text);
            assert!(text.is_char_boundary(t.span.start) && text.is_char_boundary(t.span.end));
        }
        let uri = "file:///v12/interp_backslash.ker";
        let mut srv = server(None);
        srv.handle(open(uri, 1, text));
        let reply = request(&mut srv, 5, "textDocument/semanticTokens/full", Json::obj().with("textDocument", td(uri)));
        assert!(reply.get("data").is_some(), "{reply:?}");
    }
}

#[test]
fn semantic_tokens_single_long_line_is_linear() {
    // A 200 KB single line of tokens must tokenize in linear time, not
    // O(T * L) from rescanning UTF-16 columns from line start per token.
    let mut text = String::from("fn f() { ");
    for _ in 0..50_000 {
        text.push_str("1+");
    }
    text.push_str("1 }\n");
    let uri = "file:///v12/long_line.ker";
    let mut srv = server(None);
    srv.handle(open(uri, 1, &text));
    let start = std::time::Instant::now();
    let reply = request(&mut srv, 5, "textDocument/semanticTokens/full", Json::obj().with("textDocument", td(uri)));
    let elapsed = start.elapsed();
    assert!(elapsed < std::time::Duration::from_secs(2), "semanticTokens/full took {elapsed:?}");
    let data = arr(reply.get("data").unwrap());
    assert!(data.len() >= 100_000 * 5, "expected >=100k tokens, got {} ints", data.len());
}

#[test]
fn inlay_hints_signature_help_references_hover_completion() {
    let t = Temp::new("queries");
    let util = "/// Increments.\npub fn inc(x: Int) -> Int { x + 1 }\n";
    let main = "use util\n\nfn twice(a: Int, b: Int) -> Int { a + b }\n\nfn main() {\n  let n = util::inc(1)\n  var label = \"🚀 n\"\n  println(show(twice(n, util::inc(2))))\n}\n";
    let (uu, mu) = (t.uri("util.ker"), t.uri("main.ker"));
    t.file("util.ker", util);
    t.file("main.ker", main);
    let mut srv = server(Some(&t.0));
    srv.handle(open(&uu, 1, util));
    let msgs = srv.handle(open(&mu, 1, main));
    assert_eq!(published(&msgs, &mu), Some(vec![]), "{msgs:?}");

    // Inlay hints: inferred `let`/`var` types, and the inferred row of the
    // unannotated `main`.
    let range = Json::obj().with("start", Json::obj().with("line", 0i64).with("character", 0i64)).with("end", Json::obj().with("line", 9i64).with("character", 0i64));
    let hints = request(&mut srv, 2, "textDocument/inlayHint", Json::obj().with("textDocument", td(&mu)).with("range", range));
    let labels: Vec<(i64, i64, String)> = arr(&hints).iter().map(|h| (h.get("position").unwrap().get("line").unwrap().as_i64().unwrap(), h.get("position").unwrap().get("character").unwrap().as_i64().unwrap(), s(h, "label").to_string())).collect();
    assert!(labels.contains(&(5, 7, ": Int".into())), "{labels:?}");
    assert!(labels.contains(&(6, 11, ": String".into())), "{labels:?}");
    assert!(labels.iter().any(|(l, _, lab)| *l == 4 && lab.starts_with(" ! {") && lab.contains("Stdout")), "{labels:?}");

    // Signature help: the active parameter follows the commas.
    let help = request(&mut srv, 3, "textDocument/signatureHelp", at(&mu, 7, 24));
    let sig = &arr(help.get("signatures").unwrap())[0];
    let label = s(sig, "label");
    assert!(label.contains("twice(a: Int, b: Int) -> Int"), "{help:?}");
    assert_eq!(help.get("activeParameter").and_then(Json::as_i64), Some(1), "{help:?}");
    let params: Vec<String> = arr(sig.get("parameters").unwrap())
        .iter()
        .map(|p| {
            let r: Vec<usize> = arr(p.get("label").unwrap()).iter().map(|x| x.as_i64().unwrap() as usize).collect();
            String::from_utf16(&label.encode_utf16().collect::<Vec<_>>()[r[0]..r[1]]).unwrap()
        })
        .collect();
    assert_eq!(params, ["a: Int", "b: Int"]);
    // A builtin.
    let help = request(&mut srv, 4, "textDocument/signatureHelp", at(&mu, 7, 10));
    let sig = &arr(help.get("signatures").unwrap())[0];
    assert!(s(sig, "label").starts_with("println("), "{help:?}");
    assert_eq!(help.get("activeParameter").and_then(Json::as_i64), Some(0));

    // References to `inc` from its declaration: both uses in `main.ker`.
    let refs = request(&mut srv, 5, "textDocument/references", at(&uu, 1, 8).with("context", Json::obj().with("includeDeclaration", true)));
    let mut locs: Vec<(String, i64, i64)> = arr(&refs).iter().map(|l| (s(l, "uri").to_string(), l.get("range").unwrap().get("start").unwrap().get("line").unwrap().as_i64().unwrap(), l.get("range").unwrap().get("start").unwrap().get("character").unwrap().as_i64().unwrap())).collect();
    locs.sort();
    let mut want = vec![(uu.clone(), 1, 7), (mu.clone(), 5, 16), (mu.clone(), 7, 30)];
    want.sort();
    assert_eq!(locs, want, "{refs:?}");
    // Without the declaration, from a use site.
    let refs = request(&mut srv, 6, "textDocument/references", at(&mu, 5, 17).with("context", Json::obj().with("includeDeclaration", false)));
    assert_eq!(arr(&refs).len(), 2, "{refs:?}");

    // Hover: effect row and totality.
    let hover = request(&mut srv, 7, "textDocument/hover", at(&mu, 2, 4));
    let value = s(hover.get("contents").unwrap(), "value");
    assert!(value.contains("fn twice(a: Int, b: Int) -> Int"), "{value}");
    assert!(value.contains("**Effects:** none (pure)") && value.contains("**Totality:**"), "{value}");

    // Completion: kinds and documentation.
    let edited = main.replace("let n = util::inc(1)", "let n = util::i");
    srv.handle(change(&mu, 2, &edited));
    let items = request(&mut srv, 8, "textDocument/completion", at(&mu, 5, 17));
    let inc = arr(&items).iter().find(|i| s(i, "label") == "util::inc").unwrap_or_else(|| panic!("{items:?}"));
    assert_eq!(inc.get("kind").and_then(Json::as_i64), Some(3));
    assert!(s(inc.get("documentation").unwrap(), "value").contains("Increments."), "{inc:?}");
    // Locals are variables, also while their body has an error in it.
    let items = request(&mut srv, 9, "textDocument/completion", at(&mu, 7, 15));
    let local = arr(&items).iter().find(|i| s(i, "label") == "label").unwrap_or_else(|| panic!("{items:?}"));
    assert_eq!(local.get("kind").and_then(Json::as_i64), Some(6));
    srv.handle(change(&mu, 3, main));
    let items = request(&mut srv, 10, "textDocument/completion", at(&mu, 7, 15));
    let local = arr(&items).iter().find(|i| s(i, "label") == "label").unwrap_or_else(|| panic!("{items:?}"));
    assert_eq!((local.get("kind").and_then(Json::as_i64), s(local, "detail")), (Some(6), "String"));
}

/// A9: parameter ranges are the byte spans recorded as the label is built,
/// converted to UTF-16, so a default holding a comma and an astral
/// character neither splits a parameter nor shifts the ones after it.
#[test]
fn signature_help_parameter_ranges_are_utf16_spans_of_each_parameter() {
    let t = Temp::new("sigutf16");
    let main = "fn tag(label: String = \"a,🚀\", n: Int = 1, z: Int = 2) -> Int { n + z }\n\nfn main() -> Int { tag(\"b\", 3, 4) }\n";
    let mu = t.uri("main.ker");
    t.file("main.ker", main);
    let mut srv = server(Some(&t.0));
    srv.handle(open(&mu, 1, main));
    let help = request(&mut srv, 2, "textDocument/signatureHelp", at(&mu, 2, 28));
    let sig = &arr(help.get("signatures").unwrap())[0];
    let label: Vec<u16> = s(sig, "label").encode_utf16().collect();
    let params: Vec<String> = arr(sig.get("parameters").unwrap())
        .iter()
        .map(|p| {
            let r: Vec<usize> = arr(p.get("label").unwrap()).iter().map(|x| x.as_i64().unwrap() as usize).collect();
            String::from_utf16(&label[r[0]..r[1]]).unwrap()
        })
        .collect();
    assert_eq!(params, ["label: String = \"a,🚀\"", "n: Int = 1", "z: Int = 2"], "{help:?}");
    assert_eq!(help.get("activeParameter").and_then(Json::as_i64), Some(1), "{help:?}");
}

// ---------------------------------------------------------------------------
// 2. RepairEdit code actions
// ---------------------------------------------------------------------------

fn whole(text: &str) -> Json {
    let last = text.split('\n').next_back().unwrap_or("");
    let end = Json::obj().with("line", (text.split('\n').count() - 1) as i64).with("character", last.encode_utf16().count() as i64);
    Json::obj().with("start", Json::obj().with("line", 0i64).with("character", 0i64)).with("end", end)
}

fn actions(srv: &mut LspServer, id: i64, uri: &str, text: &str) -> Vec<Json> {
    let r = request(srv, id, "textDocument/codeAction", Json::obj().with("textDocument", td(uri)).with("range", whole(text)).with("context", Json::obj().with("diagnostics", Json::Array(vec![]))));
    arr(&r).to_vec()
}

/// Apply a versioned single-edit workspace edit to `text`.
fn apply(text: &str, action: &Json, uri: &str, version: i64) -> String {
    let dc = &arr(action.get("edit").unwrap().get("documentChanges").unwrap())[0];
    assert_eq!(s(dc.get("textDocument").unwrap(), "uri"), uri);
    assert_eq!(dc.get("textDocument").unwrap().get("version").and_then(Json::as_i64), Some(version), "edits are bound to the current version");
    let e = &arr(dc.get("edits").unwrap())[0];
    let r = e.get("range").unwrap();
    let off = |p: &Json| {
        let (l, c) = (p.get("line").unwrap().as_i64().unwrap() as usize, p.get("character").unwrap().as_i64().unwrap() as usize);
        let start: usize = text.split('\n').take(l).map(|x| x.len() + 1).sum();
        let row = text.split('\n').nth(l).unwrap();
        let mut units = 0;
        let mut b = row.len();
        for (i, ch) in row.char_indices() {
            if units == c {
                b = i;
                break;
            }
            units += ch.len_utf16();
        }
        start + b
    };
    let (a, z) = (off(r.get("start").unwrap()), off(r.get("end").unwrap()));
    format!("{}{}{}", &text[..a], s(e, "newText"), &text[z..])
}

#[test]
fn imported_hole_at_same_span_preserves_local_fill_actions() {
    let t = Temp::new("hole-span");
    t.file("ker.toml", "[package]\nname = \"ed\"\nversion = \"0.1.0\"\nedition = \"2026\"\n");
    let main = "fn f(x: Int) -> Int { ?here }\nuse ed::{g}\nfn main() { println(show(g(1))) }\n";
    let lib = "pub fn g(z: Int)->Int{?that }\n";
    assert_eq!(main.find("?here"), lib.find("?that"));
    t.file("src/lib.ker", lib);
    t.file("src/main.ker", main);
    let uri = t.uri("src/main.ker");
    let mut srv = server(Some(&t.0));
    let msgs = srv.handle(open(&uri, 1, main));
    assert_eq!(published(&msgs, &uri), Some(vec!["H_HOLE".to_string()]));
    for id in [1, 2] {
        let acts = actions(&mut srv, id, &uri, main);
        assert!(acts.iter().all(|a| !s(a, "title").contains("?that")), "{acts:?}");
        let fill = acts.iter().find(|a| s(a, "title") == "Fill ?here with `x` : Int").unwrap_or_else(|| panic!("{acts:?}"));
        assert_eq!(apply(main, fill, &uri, 1), main.replace("?here", "x"));
    }
}

#[test]
fn repair_edits_are_code_actions_labelled_by_applicability() {
    let mut srv = server(None);
    // machine-applicable: preferred, and applying it fixes the error.
    let uri = "file:///v12/repair.ker";
    let text = "fn half(n: Int) -> Float { n }\n";
    let msgs = srv.handle(open(uri, 3, text));
    assert_eq!(published(&msgs, uri), Some(vec!["E_TYPE_MISMATCH".to_string()]));
    let acts = actions(&mut srv, 2, uri, text);
    let fix = acts.iter().find(|a| s(a, "title") == "convert to Float").unwrap_or_else(|| panic!("{acts:?}"));
    assert_eq!(fix.get("isPreferred").and_then(Json::as_bool), Some(true));
    assert_eq!(s(fix, "kind"), "quickfix");
    assert_eq!(s(&arr(fix.get("diagnostics").unwrap())[0], "code"), "E_TYPE_MISMATCH");
    let fixed = apply(text, fix, uri, 3);
    assert_eq!(fixed, "fn half(n: Int) -> Float { to_float(n) }\n");
    let msgs = srv.handle(change(uri, 4, &fixed));
    assert_eq!(published(&msgs, uri), Some(vec![]), "the repair removes the diagnostic: {msgs:?}");
    assert!(actions(&mut srv, 3, uri, &fixed).is_empty());

    // authority-change: labelled, never preferred.
    let uri = "file:///v12/authority.ker";
    let text = "fn quiet() -> Unit { println(\"hi\") }\n";
    srv.handle(open(uri, 1, text));
    let acts = actions(&mut srv, 4, uri, text);
    let a = acts.iter().find(|a| s(a, "title").contains("[authority change]")).unwrap_or_else(|| panic!("{acts:?}"));
    assert_eq!(a.get("isPreferred").and_then(Json::as_bool), Some(false));
    assert_eq!(s(a.get("data").unwrap(), "applicability"), "authority-change");
    assert!(acts.iter().all(|a| a.get("isPreferred").and_then(Json::as_bool) == Some(false)), "{acts:?}");
    let total = "total fn spin(n: Int) -> Int { spin(n + 1) }\n";
    let uri2 = "file:///v12/total.ker";
    srv.handle(open(uri2, 1, total));
    let acts = actions(&mut srv, 5, uri2, total);
    let drop = acts.iter().find(|a| s(a, "title") == "drop `total` [authority change]").unwrap_or_else(|| panic!("{acts:?}"));
    assert_eq!(drop.get("isPreferred").and_then(Json::as_bool), Some(false));

    // widens-api: labelled, never preferred.
    let uri = "file:///v12/widen.ker";
    let text = "pub fn shown(x: a) -> String { show(x) }\n";
    srv.handle(open(uri, 1, text));
    let acts = actions(&mut srv, 6, uri, text);
    let w = acts.iter().find(|a| s(a, "title") == "add the bound `Show[a]` [widens API]").unwrap_or_else(|| panic!("{acts:?}"));
    assert_eq!(w.get("isPreferred").and_then(Json::as_bool), Some(false));

    // Holes keep their ranked fills alongside. F13: with several
    // candidates none is preferred (an editor's auto fix applies a
    // preferred action unasked); only the unique candidate of a complete
    // search is.
    let uri = "file:///v12/hole.ker";
    let text = "fn f(x: Int) -> Int { ?answer }\n";
    srv.handle(open(uri, 1, text));
    let acts = actions(&mut srv, 7, uri, text);
    let fills: Vec<&Json> = acts.iter().filter(|a| s(a, "title").starts_with("Fill ?answer")).collect();
    assert!(fills.len() > 1 && fills.iter().all(|a| a.get("isPreferred").and_then(Json::as_bool) == Some(false)), "{acts:?}");
    let uri = "file:///v12/one.ker";
    let text = "struct H { g: (Int) -> Int }\n\nfn f(h: H) -> H { ?answer }\n";
    srv.handle(open(uri, 1, text));
    let acts = actions(&mut srv, 8, uri, text);
    let fills: Vec<(&str, Option<bool>)> = acts.iter().filter(|a| s(a, "title").starts_with("Fill ?answer")).map(|a| (s(a, "title"), a.get("isPreferred").and_then(Json::as_bool))).collect();
    assert_eq!(fills, [("Fill ?answer with `h` : H", Some(true))], "{acts:?}");
}

#[test]
fn signature_spans_for_repairs_and_inlay_hints() {
    let mut srv = server(None);
    // Parenthesized function return type: row repair goes after `)`, not inside `(...)`.
    let cases = [
        (
            "file:///v12/row_paren_fn.ker",
            "fn f() -> (() -> Int) {\n  println(\"hi\")\n  fn() { 1 }\n}\n",
            "allow Stdout in the signature",
            "fn f() -> (() -> Int) ! {Stdout} {\n  println(\"hi\")\n  fn() { 1 }\n}\n",
        ),
        (
            "file:///v12/row_paren_int.ker",
            "fn f() -> (Int) {\n  println(\"hi\")\n  1\n}\n",
            "allow Stdout in the signature",
            "fn f() -> (Int) ! {Stdout} {\n  println(\"hi\")\n  1\n}\n",
        ),
        (
            "file:///v12/row_unparen_fn.ker",
            "fn f() -> () -> Int {\n  println(\"hi\")\n  fn() { 1 }\n}\n",
            "allow Stdout in the signature",
            "fn f() -> (() -> Int) ! {Stdout} {\n  println(\"hi\")\n  fn() { 1 }\n}\n",
        ),
        (
            "file:///v12/bound_paren.ker",
            "fn f(x: a) -> (() -> String) {\n  let s = show(x)\n  fn() { s }\n}\n",
            "add the bound `Show[a]`",
            "fn f(x: a) -> (() -> String) where Show[a] {\n  let s = show(x)\n  fn() { s }\n}\n",
        ),
    ];
    for (idx, (uri, text, title_prefix, want)) in cases.iter().enumerate() {
        srv.handle(open(uri, 1, text));
        let acts = actions(&mut srv, (idx as i64) + 10, uri, text);
        let fix = acts.iter().find(|a| s(a, "title").starts_with(title_prefix)).unwrap_or_else(|| panic!("{uri}: {acts:?}"));
        let fixed = apply(text, fix, uri, 1);
        assert_eq!(fixed, *want, "{uri}");
        let msgs = srv.handle(change(uri, 2, &fixed));
        assert_eq!(published(&msgs, uri), Some(vec![]), "{uri} after repair: {msgs:?}");
    }

    // Inlay hints: parenthesized return type and `)` inside a comment in params.
    let uri_paren = "file:///v12/hint_paren.ker";
    let text_paren = "fn f(n: Int) -> (Int) { f(n) }\n";
    srv.handle(open(uri_paren, 1, text_paren));
    let hints = request(
        &mut srv,
        30,
        "textDocument/inlayHint",
        Json::obj().with("textDocument", td(uri_paren)).with("range", Json::obj().with("start", Json::obj().with("line", 0i64).with("character", 0i64)).with("end", Json::obj().with("line", 1i64).with("character", 0i64))),
    );
    let pos = arr(&hints).first().and_then(|h| h.get("position")).unwrap_or_else(|| panic!("{hints:?}"));
    assert_eq!(pos.get("line").and_then(Json::as_i64), Some(0));
    assert_eq!(pos.get("character").and_then(Json::as_i64), Some(21), "{hints:?}");

    let uri_cmt = "file:///v12/hint_cmt.ker";
    let text_cmt = "fn f(\n  x: Int // comment )\n) { f(x) }\n";
    srv.handle(open(uri_cmt, 1, text_cmt));
    let hints = request(
        &mut srv,
        31,
        "textDocument/inlayHint",
        Json::obj().with("textDocument", td(uri_cmt)).with("range", Json::obj().with("start", Json::obj().with("line", 0i64).with("character", 0i64)).with("end", Json::obj().with("line", 3i64).with("character", 0i64))),
    );
    let pos = arr(&hints).first().and_then(|h| h.get("position")).unwrap_or_else(|| panic!("{hints:?}"));
    assert_eq!(pos.get("line").and_then(Json::as_i64), Some(2), "{hints:?}");
    assert_eq!(pos.get("character").and_then(Json::as_i64), Some(1), "{hints:?}");
}

#[test]
fn handle_missing_op_repair_inserts_comma_when_needed() {
    let mut srv = server(None);
    let cases = [
        (
            "file:///v12/handle_no_comma.ker",
            "effect E {\n  a() -> Int\n  b() -> Int\n}\nfn f() -> Int {\n  handle { E::a() + E::b() } { a() => resume(1) }\n}\n",
            "effect E {\n  a() -> Int\n  b() -> Int\n}\nfn f() -> Int {\n  handle { E::a() + E::b() } { a() => resume(1), b() => resume(?todo) }\n}\n",
        ),
        (
            "file:///v12/handle_trailing_comma.ker",
            "effect E {\n  a() -> Int\n  ctl b() -> Int\n}\nfn f() -> Int {\n  handle { E::a() + E::b() } { a() => resume(1), }\n}\n",
            "effect E {\n  a() -> Int\n  ctl b() -> Int\n}\nfn f() -> Int {\n  handle { E::a() + E::b() } { a() => resume(1), b() => ?todo, }\n}\n",
        ),
    ];
    for (idx, (uri, text, want)) in cases.iter().enumerate() {
        srv.handle(open(uri, 1, text));
        let acts = actions(&mut srv, (idx as i64) + 40, uri, text);
        let fix = acts.iter().find(|a| s(a, "title").starts_with("add the missing clauses")).unwrap_or_else(|| panic!("{uri}: {acts:?}"));
        let fixed = apply(text, fix, uri, 1);
        assert_eq!(fixed, *want, "{uri}");
        let msgs = srv.handle(change(uri, 2, &fixed));
        assert_eq!(published(&msgs, uri), Some(vec!["H_HOLE".to_string()]), "{uri} after repair: {msgs:?}");
    }
}

#[test]
fn hole_fills_preserve_caller_types_tco_and_dependents() {
    let mut srv = server(None);
    let single_cases = [
        ("file:///v12/infer_ret.ker", "fn f(x: Int) = ?h\nfn g() -> Int = f(1) + 1\n"),
        ("file:///v12/infer_param.ker", "fn f(x) -> Int = ?h\nfn g() -> Int = f(1)\n"),
        ("file:///v12/tco_mutual.ker", "fn inc(x: Int) -> Int = x + 1\n@tco\nfn f(n: Int) -> Int {\n  if n <= 0 { 0 } else { inc(?h) }\n}\nfn g(n: Int) -> Int { f(n - 1) }\n"),
    ];
    for (idx, (uri, text)) in single_cases.iter().enumerate() {
        srv.handle(open(uri, 1, text));
        let acts = actions(&mut srv, (idx as i64) + 50, uri, text);
        let fills: Vec<&Json> = acts.iter().filter(|a| s(a, "title").starts_with("Fill ?h")).collect();
        assert!(!fills.is_empty(), "{uri}: expected at least one valid fill");
        for (j, fill) in fills.iter().enumerate() {
            let filled = apply(text, fill, uri, 1);
            let mut check_srv = server(None);
            let msgs = check_srv.handle(open(uri, 1, &filled));
            assert_eq!(published(&msgs, uri), Some(vec![]), "{uri} fill #{j} ({}): {filled}\n{msgs:?}", s(fill, "title"));
        }
    }

    // Cross-module unannotated pub fn: fills that break an open importer are dropped.
    let t = Temp::new("hole-dep");
    let h_src = "pub fn f(x: Int) = ?h\n";
    let m_src = "use hmod::{f}\nfn g() -> Int = f(1) + 1\n";
    t.file("hmod.ker", h_src);
    t.file("mmod.ker", m_src);
    let h_uri = t.uri("hmod.ker");
    let m_uri = t.uri("mmod.ker");
    let mut srv = server(Some(&t.0));
    srv.handle(open(&h_uri, 1, h_src));
    srv.handle(open(&m_uri, 1, m_src));
    let acts = actions(&mut srv, 60, &h_uri, h_src);
    let fills: Vec<&Json> = acts.iter().filter(|a| s(a, "title").starts_with("Fill ?h")).collect();
    assert!(!fills.is_empty(), "expected valid Int fills for hmod.ker");
    for (j, fill) in fills.iter().enumerate() {
        let filled = apply(h_src, fill, &h_uri, 1);
        let mut check_srv = server(Some(&t.0));
        check_srv.handle(open(&h_uri, 1, &filled));
        let msgs = check_srv.handle(open(&m_uri, 1, m_src));
        assert_eq!(published(&msgs, &m_uri), Some(vec![]), "hmod fill #{j} ({}) broke mmod: {filled}\n{msgs:?}", s(fill, "title"));
    }
}

#[test]
fn hole_fill_offers_candidate_with_long_stem_in_comment() {
    let base = "fn f(x: Int) -> Int { ?h }\n";
    let with_comment = format!("// kerd_fill{}\nfn f(x: Int) -> Int {{ ?h }}\n", "_".repeat(242));
    let with_collision = "fn kerd_fill_0_0_0() -> Int { 1 }\nfn f(x: Int) -> Int { ?h }\n";
    let fill_titles = |uri: &str, text: &str| -> Vec<String> {
        let mut srv = server(None);
        srv.handle(open(uri, 1, text));
        actions(&mut srv, 70, uri, text)
            .into_iter()
            .map(|a| s(&a, "title").to_string())
            .filter(|t| t.starts_with("Fill ?h"))
            .collect()
    };
    let expected = fill_titles("file:///v12/fill_base.ker", base);
    assert!(expected.iter().any(|t| t == "Fill ?h with `x` : Int"), "{expected:?}");
    let got_comment = fill_titles("file:///v12/fill_comment.ker", &with_comment);
    assert_eq!(got_comment, expected);
    let got_collision = fill_titles("file:///v12/fill_collision.ker", with_collision);
    assert!(got_collision.iter().any(|t| t == "Fill ?h with `x` : Int"), "{got_collision:?}");
}

#[test]
fn hole_fill_offers_candidate_with_long_stem_in_string() {
    let base = "let s = \"ok\"\nfn f(x: Int) -> Int { ?h }\n";
    let with_string = format!("let s = \"kerd_fill{}\"\nfn f(x: Int) -> Int {{ ?h }}\n", "_".repeat(242));
    let fill_titles = |uri: &str, text: &str| -> Vec<String> {
        let mut srv = server(None);
        srv.handle(open(uri, 1, text));
        actions(&mut srv, 71, uri, text)
            .into_iter()
            .map(|a| s(&a, "title").to_string())
            .filter(|t| t.starts_with("Fill ?h"))
            .collect()
    };
    let expected = fill_titles("file:///v12/fill_str_base.ker", base);
    assert!(expected.iter().any(|t| t == "Fill ?h with `x` : Int"), "{expected:?}");
    let got_string = fill_titles("file:///v12/fill_str.ker", &with_string);
    assert_eq!(got_string, expected);
}

#[test]
fn hole_fill_offers_same_candidates_when_copy_name_exists() {
    let with_taken = "fn kerd_fill_0_0_0() -> Int { 1 }\nfn f(x: Int) -> Int { ?h }\n";
    let with_other = "fn other() -> Int { 1 }\nfn f(x: Int) -> Int { ?h }\n";
    let fill_titles = |uri: &str, text: &str| -> Vec<String> {
        let mut srv = server(None);
        srv.handle(open(uri, 1, text));
        actions(&mut srv, 72, uri, text)
            .into_iter()
            .map(|a| s(&a, "title").to_string())
            .filter(|t| t.starts_with("Fill ?h"))
            .collect()
    };
    let mut got: Vec<String> = fill_titles("file:///v12/fill_taken.ker", with_taken)
        .into_iter()
        .map(|t| t.replace("kerd_fill_0_0_0", "other"))
        .collect();
    let mut want = fill_titles("file:///v12/fill_other.ker", with_other);
    assert!(want.iter().any(|t| t == "Fill ?h with `x` : Int"), "{want:?}");
    got.sort();
    want.sort();
    assert_eq!(got, want);
}

#[test]
fn hole_fill_offers_same_candidates_when_names_start_with_the_copy_stem() {
    // `kerd_fill_0` in the text makes the stem `kerd_fill_1`; the name
    // `kerd_fill_10_0` starts with that stem but not with `kerd_fill_1_`.
    let with_taken =
        "fn kerd_fill_0() -> Int { 0 }\nfn kerd_fill_10_0() -> Int { 1 }\nfn f(x: Int) -> Int { ?h }\n";
    let with_other =
        "fn kerd_film_0() -> Int { 0 }\nfn kerd_film_10_0() -> Int { 1 }\nfn f(x: Int) -> Int { ?h }\n";
    let fill_titles = |uri: &str, text: &str| -> Vec<String> {
        let mut srv = server(None);
        srv.handle(open(uri, 1, text));
        actions(&mut srv, 72, uri, text)
            .into_iter()
            .map(|a| s(&a, "title").to_string())
            .filter(|t| t.starts_with("Fill ?h"))
            .collect()
    };
    let mut got: Vec<String> = fill_titles("file:///v12/fill_stem_taken.ker", with_taken)
        .into_iter()
        .map(|t| t.replace("kerd_fill_", "kerd_film_"))
        .collect();
    let mut want = fill_titles("file:///v12/fill_stem_other.ker", with_other);
    assert!(want.iter().any(|t| t == "Fill ?h with `x` : Int"), "{want:?}");
    got.sort();
    want.sort();
    assert_eq!(got, want);
}

#[test]
fn normalized_file_uris_update_workspace_folders_and_package_mode() {
    let t = Temp::new("uri-norm");
    // Part A: package-mode file opened through a `..` URI segment.
    t.file("pkg/ker.toml", "[package]\nname = \"lspdot\"\nversion = \"0.1.0\"\nedition = \"2026\"\n");
    t.file("pkg/src/helper.ker", "pub fn val() -> Int = 42\n");
    let lib_src = "use lspdot::helper::{val}\npub fn answer() -> Int = val()\n";
    t.file("pkg/src/lib.ker", lib_src);
    std::fs::create_dir_all(t.0.join("pkg/src/sub")).unwrap();
    let dot_uri = format!("file://{}/pkg/src/sub/../lib.ker", t.0.display());
    let mut srv = server(Some(&t.0));
    let msgs = srv.handle(open(&dot_uri, 1, lib_src));
    assert_eq!(published(&msgs, &dot_uri), Some(vec![]), "package mode should resolve with `..` in URI: {msgs:?}");

    // Part B: workspace folder added via `..` or symlink is removed by canonical URI.
    t.file("real_ws/helper.ker", "pub fn x() -> Int = 7\n");
    let main_src = "use helper::{x}\nfn f() -> Int = x()\n";
    t.file("real_ws/main.ker", main_src);
    std::fs::create_dir_all(t.0.join("sub")).unwrap();
    let dot_root = format!("file://{}/sub/../real_ws", t.0.display());
    let canon_root = t.uri("real_ws");
    let main_uri = t.uri("real_ws/main.ker");

    let mut srv_dot = LspServer::new();
    let params = Json::obj()
        .with("capabilities", Json::obj())
        .with("workspaceFolders", Json::Array(vec![Json::obj().with("uri", dot_root).with("name", "ws")]));
    let r = srv_dot.handle(rpc("initialize", Some(0), params));
    assert!(r[0].get("result").is_some(), "{r:?}");
    srv_dot.handle(rpc("initialized", None, Json::obj()));
    srv_dot.handle(rpc(
        "workspace/didChangeWorkspaceFolders",
        None,
        Json::obj().with(
            "event",
            Json::obj()
                .with("added", Json::Array(vec![]))
                .with("removed", Json::Array(vec![Json::obj().with("uri", canon_root.clone()).with("name", "ws")])),
        ),
    ));
    let msgs = srv_dot.handle(open(&main_uri, 1, main_src));
    assert!(
        published(&msgs, &main_uri).is_some_and(|codes| codes.iter().any(|c| c == "E_UNKNOWN_MODULE")),
        "removed workspace folder must no longer resolve disk modules: {msgs:?}"
    );

    #[cfg(unix)]
    {
        let sym_path = t.0.join("sym_ws");
        std::os::unix::fs::symlink(t.0.join("real_ws"), &sym_path).unwrap();
        let sym_root = uri_of(&sym_path);
        let mut srv_sym = LspServer::new();
        let params = Json::obj()
            .with("capabilities", Json::obj())
            .with("workspaceFolders", Json::Array(vec![Json::obj().with("uri", sym_root).with("name", "ws")]));
        let r = srv_sym.handle(rpc("initialize", Some(0), params));
        assert!(r[0].get("result").is_some(), "{r:?}");
        srv_sym.handle(rpc("initialized", None, Json::obj()));
        srv_sym.handle(rpc(
            "workspace/didChangeWorkspaceFolders",
            None,
            Json::obj().with(
                "event",
                Json::obj()
                    .with("added", Json::Array(vec![]))
                    .with("removed", Json::Array(vec![Json::obj().with("uri", canon_root).with("name", "ws")])),
            ),
        ));
        let msgs = srv_sym.handle(open(&main_uri, 1, main_src));
        assert!(
            published(&msgs, &main_uri).is_some_and(|codes| codes.iter().any(|c| c == "E_UNKNOWN_MODULE")),
            "removed symlinked workspace folder must no longer resolve disk modules: {msgs:?}"
        );
    }
}

#[test]
fn completion_offers_only_what_a_dependency_exports_to_other_packages() {
    let t = Temp::new("pubpkg-completion");
    let mani = |name: &str, deps: &str| format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\n{deps}");
    t.file("dep/ker.toml", &mani("dep", ""));
    t.file("dep/src/lib.ker", "pub(pkg) fn internal_helper() -> Int = 4\npub fn number() -> Int = internal_helper()\n");
    t.file("app/ker.toml", &mani("app", "dep = { path = \"../dep\" }\n"));
    let main_src = "use dep\nfn main() ! Console { println(show(dep::number())) }\n";
    t.file("app/src/main.ker", main_src);
    let main = t.uri("app/src/main.ker");
    let mut srv = server(Some(&t.0));
    let msgs = srv.handle(open(&main, 1, main_src));
    assert_eq!(published(&msgs, &main), Some(vec![]), "{msgs:?}");
    for (id, col) in [(2, 0), (3, 40)] {
        let items = request(&mut srv, id, "textDocument/completion", at(&main, 1, col));
        let labels: Vec<&str> = arr(&items).iter().map(|i| s(i, "label")).collect();
        assert!(labels.contains(&"dep::number"), "{labels:?}");
        assert!(!labels.iter().any(|l| l.contains("internal_helper")), "{labels:?}");
    }
}

// ---------------------------------------------------------------------------
// 3. Extern "C" items and manifest diagnostics (in an authorized root)
// ---------------------------------------------------------------------------

const MANIFEST: &str = "[package]\nname = \"cmath\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[native]\nc_sources = [\"csrc/m.c\"]\nheaders = [\"csrc/m.h\"]\n";
const FFI_MAIN: &str = "extern \"C\" {\n  /// A square root from the package C shim.\n  fn c_sqrt(x: Float) -> Float = \"cm_sqrt\" ! Foreign\n}\n\nfn main() ! {Console, Foreign} {\n  println(show(c_sqrt(2.0)))\n}\n";

fn ffi_package(t: &Temp) -> (String, String) {
    t.file("pkg/ker.toml", MANIFEST);
    t.file("pkg/csrc/m.h", "double cm_sqrt(double);\n");
    t.file("pkg/csrc/m.c", "#include \"m.h\"\n");
    t.file("pkg/src/main.ker", FFI_MAIN);
    (t.uri("pkg/src/main.ker"), t.uri("pkg/ker.toml"))
}

#[test]
fn extern_c_hover_signature_symbols_and_manifest_diagnostics() {
    let t = Temp::new("ffi");
    let (main, toml) = ffi_package(&t);
    let mut srv = server(Some(&t.0));
    let msgs = srv.handle(open(&main, 1, FFI_MAIN));
    assert_eq!(published(&msgs, &main), Some(vec![]), "a valid extern package checks clean: {msgs:?}");
    // Hover on the extern's declaration and on its use.
    for (id, line, col) in [(2, 2, 6), (3, 6, 16)] {
        let hover = request(&mut srv, id, "textDocument/hover", at(&main, line, col));
        let value = s(hover.get("contents").unwrap(), "value");
        assert!(value.contains("c_sqrt(x: Float) -> Float"), "{value}");
        assert!(value.contains("**Foreign:** `extern \"C\"` symbol `cm_sqrt`"), "{value}");
        assert!(value.contains("**Trust:** uncertified"), "{value}");
        assert!(value.contains("Foreign"), "{value}");
    }
    // Signature help on the extern call.
    let help = request(&mut srv, 4, "textDocument/signatureHelp", at(&main, 6, 22));
    let sig = &arr(help.get("signatures").unwrap())[0];
    assert!(s(sig, "label").starts_with("extern \"C\" fn c_sqrt(x: Float)"), "{help:?}");
    assert!(s(sig.get("documentation").unwrap(), "value").contains("square root"), "{help:?}");
    // Document symbols and definition index it.
    let syms = request(&mut srv, 5, "textDocument/documentSymbol", Json::obj().with("textDocument", td(&main)));
    let ext = arr(&syms).iter().find(|x| s(x, "name") == "c_sqrt").unwrap_or_else(|| panic!("{syms:?}"));
    assert!(s(ext, "detail").starts_with("extern \"C\""), "{ext:?}");
    let def = request(&mut srv, 6, "textDocument/definition", at(&main, 6, 16));
    assert_eq!(def.get("range").unwrap().get("start").unwrap().get("line").and_then(Json::as_i64), Some(2));
    // Completion lists it as a function with its docs.
    let items = request(&mut srv, 7, "textDocument/completion", at(&main, 6, 15));
    let c = arr(&items).iter().find(|i| s(i, "label") == "c_sqrt").unwrap_or_else(|| panic!("{items:?}"));
    assert_eq!(c.get("kind").and_then(Json::as_i64), Some(3));
    assert!(s(c.get("documentation").unwrap(), "value").contains("`extern \"C\"` symbol `cm_sqrt`"), "{c:?}");

    // ker.toml: an unknown section, then `frameworks` outside `[native.macos]`.
    let msgs = srv.handle(open(&toml, 1, MANIFEST));
    assert_eq!(published(&msgs, &toml), Some(vec![]), "{msgs:?}");
    let msgs = srv.handle(change(&toml, 2, &format!("{MANIFEST}\n[bogus]\nx = 1\n")));
    assert_eq!(published(&msgs, &toml), Some(vec!["E_MANIFEST_UNKNOWN_SECTION".to_string()]), "{msgs:?}");
    let msgs = srv.handle(change(&toml, 3, &format!("{MANIFEST}frameworks = [\"Metal\"]\n")));
    assert_eq!(published(&msgs, &toml), Some(vec!["E_NATIVE_INVALID".to_string()]), "{msgs:?}");
    let msgs = srv.handle(change(&toml, 4, MANIFEST));
    assert_eq!(published(&msgs, &toml), Some(vec![]), "{msgs:?}");
}

#[test]
fn caps_file_diagnostics_syntax_and_digest_mismatch() {
    let t = Temp::new("caps");
    let mani = |name: &str, deps: &str| format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\n{deps}");
    t.file("ws/lib/ker.toml", &mani("lib", ""));
    t.file("ws/lib/src/lib.ker", "pub fn hello() ! {Console} { println(\"hi\") }\n");
    t.file("ws/app/ker.toml", &mani("app", "lib = { path = \"../lib\" }\n"));
    let main = "use lib\n\nfn main() ! {Console} {\n  lib::hello()\n}\n";
    t.file("ws/app/src/main.ker", main);
    // A grant pinned to the wrong digest.
    let caps = "[grant.lib]\ndigest = \"sha256:0000000000000000000000000000000000000000000000000000000000000000\"\ncaps = [\"Console\"]\n";
    t.file("ws/app/ker.caps", caps);
    let (cu, mu) = (t.uri("ws/app/ker.caps"), t.uri("ws/app/src/main.ker"));
    let mut srv = server(Some(&t.0.join("ws")));
    let msgs = srv.handle(open(&mu, 1, main));
    let module = published(&msgs, &mu).unwrap_or_default();
    let msgs = srv.handle(open(&cu, 1, caps));
    let on_caps = published(&msgs, &cu).unwrap();
    assert_eq!(on_caps, vec!["E_CAPS_DIGEST_MISMATCH".to_string()], "module saw {module:?}; {msgs:?}");
    // The diagnostic sits on the `[grant.lib]` table.
    let d = msgs.iter().rev().find(|m| m.get("params").and_then(|p| p.get("uri")).and_then(Json::as_str) == Some(cu.as_str())).unwrap();
    let line = arr(d.get("params").unwrap().get("diagnostics").unwrap())[0].get("range").unwrap().get("start").unwrap().get("line").and_then(Json::as_i64);
    assert_eq!(line, Some(0));
    // A syntax error in the buffer.
    let msgs = srv.handle(change(&cu, 2, "[grant.lib]\ndigest = \"x\"\ncaps = [\"Console\"]\nenv_vars = [\"*\"]\n"));
    assert_eq!(published(&msgs, &cu), Some(vec!["E_CAPS_SYNTAX".to_string()]), "{msgs:?}");
}

// ---------------------------------------------------------------------------
// 4. Security hardening
// ---------------------------------------------------------------------------

/// A reader that serves `prefix`, then `fill` forever, counting every byte
/// it hands out (and giving up, as end of input, far past any limit).
struct Counting {
    prefix: Vec<u8>,
    fill: Vec<u8>,
    served: usize,
}

impl Read for Counting {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.served > 256 * 1024 * 1024 {
            return Ok(0);
        }
        let mut n = 0;
        while n < buf.len() {
            let i = self.served;
            buf[n] = if i < self.prefix.len() { self.prefix[i] } else { self.fill[(i - self.prefix.len()) % self.fill.len()] };
            self.served += 1;
            n += 1;
        }
        Ok(n)
    }
}

fn flood(prefix: Vec<u8>, fill: &[u8]) -> (Result<bool, String>, usize, Vec<u8>) {
    let mut input = frame_lsp_message(&rpc("initialize", Some(1), Json::obj()).to_compact());
    input.extend(prefix);
    let mut reader = BufReader::with_capacity(4096, Counting { prefix: input, fill: fill.to_vec(), served: 0 });
    let mut out = Vec::new();
    let r = LspServer::new().run(&mut reader, &mut out);
    (r, reader.get_ref().served, out)
}

#[test]
fn oversized_frames_and_floods_are_refused_after_bounded_bytes() {
    // A huge declared body: refused at once, never drained.
    let (r, served, out) = flood(b"Content-Length: 99999999999\r\n\r\n".to_vec(), b"x");
    assert!(r.as_ref().is_err_and(|e| e.contains("too large")), "{r:?}");
    assert!(served < 16 * 1024, "read {served} bytes of an oversized body");
    assert!(String::from_utf8_lossy(&out).contains("-32700"));
    // Just over the limit, too.
    let (r, served, _) = flood(format!("Content-Length: {}\r\n\r\n", MAX_LSP_MESSAGE_BYTES + 1).into_bytes(), b" ");
    assert!(r.is_err() && served < 16 * 1024, "{r:?} {served}");
    // An endless header block.
    let (r, served, _) = flood(Vec::new(), b"X-Junk: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\r\n");
    assert!(r.as_ref().is_err_and(|e| e.contains("header block")), "{r:?}");
    assert!(served <= MAX_HEADER_BYTES + 8 * 1024, "read {served} header bytes");
    // One endless header line.
    let (r, served, _) = flood(b"Content-Length: 5\r\nX: ".to_vec(), b"a");
    assert!(r.is_err() && served <= MAX_HEADER_BYTES + 8 * 1024, "{r:?} {served}");
    // Endless malformed frames, each recoverable on its own: the session's
    // junk budget ends them.
    let (r, served, out) = flood(Vec::new(), b"garbage line\r\n\r\n");
    assert!(r.as_ref().is_err_and(|e| e.contains("malformed")), "{r:?}");
    assert!(served <= MAX_JUNK_BYTES + 16 * 1024, "read {served} junk bytes");
    assert!(out.len() < 4 * 1024 * 1024, "bounded error replies");
}

#[test]
fn file_uris_must_be_local() {
    assert_eq!(file_uri_path("file:///tmp/a.ker").as_deref(), Some("/tmp/a.ker"));
    assert_eq!(file_uri_path("file://localhost/tmp/a.ker").as_deref(), Some("/tmp/a.ker"));
    assert_eq!(file_uri_path("file:///tmp/my%20dir/a.ker").as_deref(), Some("/tmp/my dir/a.ker"));
    for bad in ["file://evil.example/a.ker", "file://evil.example/tmp/a.ker", "file://localhost.evil.example/a.ker", "file://LOCALHOST/a.ker", "file://%6Cocalhost/a.ker", "file://user@localhost/a.ker", "file:/tmp/a.ker", "file://", "file:///tmp/a%00b.ker", "file:///tmp/a.ker?x", "untitled:Untitled-1", "https://example.com/a.ker"] {
        assert_eq!(file_uri_path(bad), None, "{bad}");
    }
    // A remote-authority root authorizes nothing, and a remote document
    // never reaches the disk: its sibling module stays unknown.
    let t = Temp::new("remote");
    t.file("w/util.ker", "pub fn f() -> Int { 1 }\n");
    let mut srv = LspServer::new();
    srv.handle(rpc("initialize", Some(1), Json::obj().with("rootUri", format!("file://evil.example{}", t.0.display()))));
    let remote = format!("file://evil.example{}", t.0.join("w/main.ker").display());
    let msgs = srv.handle(open(&remote, 1, "use util\nfn g() -> Int { util::f() }\n"));
    assert!(published(&msgs, &remote).unwrap().contains(&"E_UNKNOWN_MODULE".to_string()), "{msgs:?}");
}

/// A package whose manifest does not parse, with a sibling module on disk,
/// under `dir`; returns the entry module's text.
fn bad_package(t: &Temp, dir: &str) -> &'static str {
    let main = "use pkgx::util\n\nfn g() -> Int { util::f() }\n";
    t.file(&format!("{dir}/ker.toml"), "[package\nname = broken\n");
    t.file(&format!("{dir}/src/util.ker"), "pub fn f() -> Int { 1 }\n");
    t.file(&format!("{dir}/src/main.ker"), main);
    t.file(&format!("{dir}/loose/util.ker"), "pub fn f() -> Int { 1 }\n");
    t.file(&format!("{dir}/loose/main.ker"), "use util\nfn g() -> Int { util::f() }\n");
    main
}

#[test]
fn documents_outside_authorized_roots_are_overlay_only() {
    let t = Temp::new("confine");
    let main = bad_package(&t, "ws/p");
    bad_package(&t, "outside/p");
    std::os::unix::fs::symlink(t.0.join("outside"), t.0.join("ws/link")).unwrap();
    let loose = "use util\nfn g() -> Int { util::f() }\n";
    let codes = |srv: &mut LspServer, rel: &str, text: &str| -> Vec<String> {
        let uri = t.uri(rel);
        let msgs = srv.handle(open(&uri, 1, text));
        let c = published(&msgs, &uri).unwrap();
        srv.handle(close(&uri));
        c
    };
    // Inside the authorized root: the ancestor manifest is found (and
    // reported) and the sibling module is read from disk.
    let mut srv = server(Some(&t.0.join("ws")));
    assert_eq!(codes(&mut srv, "ws/p/src/main.ker", main), vec!["E_TOML_SYNTAX".to_string()]);
    assert_eq!(codes(&mut srv, "ws/p/loose/main.ker", loose), Vec::<String>::new());
    // Outside it, even through a symlink inside the root: no ancestor
    // walk (no manifest error), no sibling read.
    for rel in ["outside/p/src/main.ker", "ws/link/p/src/main.ker"] {
        let c = codes(&mut srv, rel, main);
        assert!(!c.contains(&"E_TOML_SYNTAX".to_string()), "{rel}: {c:?}");
        assert!(c.contains(&"E_UNKNOWN_MODULE".to_string()), "{rel}: {c:?}");
    }
    for rel in ["outside/p/loose/main.ker", "ws/link/p/loose/main.ker"] {
        assert!(codes(&mut srv, rel, loose).contains(&"E_UNKNOWN_MODULE".to_string()), "{rel}");
    }
    // Definition into an unopened file outside the root finds nothing.
    let out = t.uri("outside/p/loose/main.ker");
    srv.handle(open(&out, 1, loose));
    assert_eq!(request(&mut srv, 9, "textDocument/definition", at(&out, 1, 22)), Json::Null);
    // No root authorized, or an untrusted workspace: everything is overlay-only.
    let mut none = server(None);
    assert!(codes(&mut none, "ws/p/loose/main.ker", loose).contains(&"E_UNKNOWN_MODULE".to_string()));
    let mut untrusted = LspServer::new();
    untrusted.handle(rpc("initialize", Some(1), Json::obj().with("rootUri", uri_of(&t.0.join("ws"))).with("initializationOptions", Json::obj().with("trusted", false))));
    let c = codes(&mut untrusted, "ws/p/src/main.ker", main);
    assert!(!c.contains(&"E_TOML_SYNTAX".to_string()) && c.contains(&"E_UNKNOWN_MODULE".to_string()), "{c:?}");
    // A folder added later is authorized from then on.
    let mut grows = server(None);
    grows.handle(rpc("workspace/didChangeWorkspaceFolders", None, Json::obj().with("event", Json::obj().with("added", Json::Array(vec![Json::obj().with("uri", uri_of(&t.0.join("ws"))).with("name", "ws")])).with("removed", Json::Array(vec![])))));
    assert_eq!(codes(&mut grows, "ws/p/loose/main.ker", loose), Vec::<String>::new());
}

/// DB-4: a confined disk read is re-resolved from a descriptor on the
/// authorized root with every symlink refused, so a file (or directory)
/// swapped for a link out of the workspace between the confinement check
/// and the read is never followed.
#[test]
fn confined_disk_reads_survive_a_live_symlink_swap() {
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;
    use std::time::{Duration, Instant};
    let t = Temp::new("toctou");
    let inside = "pub fn inside() -> Int { 1 }\n";
    t.file("ws/m.ker", inside);
    t.file("ws/d/m.ker", inside);
    t.file("ws/real.ker", inside);
    t.file("outside/m.ker", "SECRET\n");
    let (ws, out) = (t.0.join("ws"), t.0.join("outside"));
    std::os::unix::fs::symlink(ws.join("real.ker"), ws.join("alias.ker")).unwrap();
    std::os::unix::fs::symlink(out.join("m.ker"), ws.join("evil.ker")).unwrap();
    let mut db = ker::ide::kerd::KerdDb::new();
    db.set_confine(ker::ide::kerd::Confine::roots(&[ws.clone()]));
    // A link that stays inside the root still reads; one out of it never does.
    assert_eq!(db.disk_text(&t.uri("ws/alias.ker")).as_deref(), Some(inside));
    assert_eq!(db.disk_text(&t.uri("ws/evil.ker")), None);
    assert_eq!(db.disk_text(&t.uri("ws/d/m.ker")).as_deref(), Some(inside));

    let stop = Arc::new(AtomicBool::new(false));
    let swapper = {
        let (stop, ws, out) = (stop.clone(), ws.clone(), out.clone());
        std::thread::spawn(move || {
            let mut swaps = 0u64;
            while !stop.load(Ordering::Relaxed) {
                // The file: atomically a regular file, then a link out.
                std::fs::write(ws.join("m.reg"), inside).unwrap();
                std::fs::rename(ws.join("m.reg"), ws.join("m.ker")).unwrap();
                std::os::unix::fs::symlink(out.join("m.ker"), ws.join("m.lnk")).unwrap();
                std::fs::rename(ws.join("m.lnk"), ws.join("m.ker")).unwrap();
                // The directory: briefly a link to the outside directory.
                std::fs::rename(ws.join("d"), ws.join("d.real")).unwrap();
                std::os::unix::fs::symlink(&out, ws.join("d")).unwrap();
                std::fs::remove_file(ws.join("d")).unwrap();
                std::fs::rename(ws.join("d.real"), ws.join("d")).unwrap();
                swaps += 1;
            }
            swaps
        })
    };
    let (file, dir) = (t.uri("ws/m.ker"), t.uri("ws/d/m.ker"));
    let mut read = 0u64;
    let deadline = Instant::now() + Duration::from_millis(2000);
    while Instant::now() < deadline {
        for uri in [&file, &dir] {
            if let Some(text) = db.disk_text(uri) {
                assert_eq!(text, inside, "{uri}: read through a symlink swapped in after the check");
                read += 1;
            }
        }
    }
    stop.store(true, Ordering::Relaxed);
    let swaps = swapper.join().unwrap();
    assert!(swaps > 100 && read > 100, "the race never ran: {swaps} swaps, {read} reads");
}

#[test]
fn lsp_never_starts_child_processes() {
    use std::os::unix::fs::PermissionsExt;
    let t = Temp::new("noexec");
    // Stand-ins for every tool a build could run: each one leaves a mark.
    let bin = t.0.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    let mark = t.0.join("ran");
    for tool in ["cc", "clang", "gcc", "pkg-config", "ar", "python3"] {
        let p = bin.join(tool);
        std::fs::write(&p, format!("#!/bin/sh\necho {tool} >> '{}'\nexit 1\n", mark.display())).unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let mani = format!("{MANIFEST}pkg_config = [\"zlib\"]\n");
    t.file("pkg/ker.toml", &mani);
    t.file("pkg/csrc/m.h", "double cm_sqrt(double);\n");
    t.file("pkg/csrc/m.c", "#include \"m.h\"\n");
    t.file("pkg/src/main.ker", FFI_MAIN);
    t.file("pkg/tests/t.ker", "test \"one\" { assert 1 == 1 }\n");
    let mut input = Vec::new();
    let main = t.uri("pkg/src/main.ker");
    for m in [
        rpc("initialize", Some(1), Json::obj().with("rootUri", uri_of(&t.0))),
        open(&main, 1, FFI_MAIN),
        open(&t.uri("pkg/tests/t.ker"), 1, "test \"one\" { assert 1 == 1 }\n"),
        open(&t.uri("pkg/ker.toml"), 1, &mani),
        rpc("textDocument/hover", Some(2), at(&main, 6, 16)),
        rpc("textDocument/codeAction", Some(3), Json::obj().with("textDocument", td(&main)).with("range", whole(FFI_MAIN))),
        rpc("textDocument/didSave", None, Json::obj().with("textDocument", td(&main))),
        rpc("shutdown", Some(4), Json::Null),
        rpc("exit", None, Json::Null),
    ] {
        input.extend(frame_lsp_message(&m.to_compact()));
    }
    let path = format!("{}:{}", bin.display(), std::env::var("PATH").unwrap_or_default());
    let mut child = std::process::Command::new(KER)
        .arg("lsp")
        .env("PATH", path)
        .env("CC", bin.join("cc"))
        .env("KER_CC", bin.join("cc"))
        .env("KER_MEM_LIMIT_MB", "1024")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    std::io::Write::write_all(child.stdin.as_mut().unwrap(), &input).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(!mark.exists(), "ker lsp started: {}", std::fs::read_to_string(&mark).unwrap_or_default());
    assert!(String::from_utf8_lossy(&out.stdout).contains("\"id\":4"));
    // The in-process guard refuses the toolchain outright.
    let refused = ker::native::forbid_exec(|| ker::native::link::resolve_pkg_config(&["zlib".to_string()]));
    assert_eq!(refused.unwrap_err().code, "E_LSP_NO_EXEC");
    assert!(!ker::native::forbid_exec(ker::native::exec_allowed));
}

#[test]
fn close_and_reopen_bind_diagnostics_to_the_current_generation() {
    let uri = "file:///v12/gen.ker";
    let mut srv = server(None);
    let msgs = srv.handle(open(uri, 1, "fn f() -> Int { \"s\" }\n"));
    assert_eq!(published(&msgs, uri), Some(vec!["E_TYPE_MISMATCH".to_string()]));
    assert_eq!(published_version(&msgs, uri), Some(1));
    let first = srv.document(uri).unwrap();
    let msgs = srv.handle(change(uri, 2, "fn f() -> Int { 1 }\n"));
    assert_eq!((published(&msgs, uri), published_version(&msgs, uri)), (Some(vec![]), Some(2)));
    // A stale change (an older version) is discarded.
    assert!(srv.handle(change(uri, 2, "fn f() -> Int { \"stale\" }\n")).is_empty());
    assert!(srv.handle(change(uri, 1, "fn f() -> Int { \"stale\" }\n")).is_empty());
    assert_eq!(srv.db.text(uri), Some("fn f() -> Int { 1 }\n"));
    // Closing clears what was published.
    let msgs = srv.handle(close(uri));
    assert_eq!(published(&msgs, uri), Some(vec![]));
    assert!(srv.document(uri).is_none());
    // Requests on the closed document fail; nothing is published for it.
    let msgs = srv.handle(rpc("textDocument/hover", Some(5), at(uri, 0, 3)));
    assert!(msgs.iter().any(|m| m.get("error").is_some()), "{msgs:?}");
    assert_eq!(published(&msgs, uri), None);
    // Reopening starts a new generation whose versions restart; the old
    // text and diagnostics are gone.
    let msgs = srv.handle(open(uri, 1, "fn f() -> Int { true }\n"));
    let second = srv.document(uri).unwrap();
    assert!(second.generation > first.generation);
    assert_eq!(second.version, Some(1));
    assert_eq!((published(&msgs, uri), published_version(&msgs, uri)), (Some(vec!["E_TYPE_MISMATCH".to_string()]), Some(1)));
    // Code actions are bound to the reopened generation's version.
    let text = "fn half(n: Int) -> Float { n }\n";
    srv.handle(change(uri, 7, text));
    let acts = actions(&mut srv, 6, uri, text);
    let fix = acts.iter().find(|a| s(a, "title") == "convert to Float").unwrap();
    apply(text, fix, uri, 7);
    // A second open of an open document is ignored.
    assert!(srv.handle(open(uri, 9, "x")).is_empty());
    assert_eq!(srv.document(uri).unwrap().generation, second.generation);
}

#[test]
fn open_documents_are_bounded() {
    let mut srv = server(None);
    let big = "x".repeat(MAX_DOCUMENT_BYTES + 1);
    let msgs = srv.handle(open("file:///v12/big.ker", 1, &big));
    assert!(srv.document("file:///v12/big.ker").is_none());
    assert!(msgs.iter().any(|m| s(m, "method") == "window/logMessage"), "{msgs:?}");
    for i in 0..MAX_OPEN_DOCUMENTS {
        srv.handle(open(&format!("untitled:{i}"), 1, ""));
    }
    srv.handle(open("untitled:extra", 1, "fn f() -> Int { 1 }\n"));
    assert!(srv.document("untitled:extra").is_none());
    srv.handle(close("untitled:0"));
    srv.handle(open("untitled:extra", 1, "fn f() -> Int { 1 }\n"));
    assert!(srv.document("untitled:extra").is_some());
    // Growing past the limit by an edit stops analysing the document.
    let msgs = srv.handle(change("untitled:extra", 2, &big));
    assert!(srv.document("untitled:extra").is_none());
    assert_eq!(published(&msgs, "untitled:extra"), Some(vec![]));
}

// ---------------------------------------------------------------------------
// 5. Editor manifests and grammar parity
// ---------------------------------------------------------------------------

fn read(rel: &str) -> String {
    std::fs::read_to_string(Path::new(ROOT).join(rel)).unwrap_or_else(|e| panic!("{rel}: {e}"))
}

/// Every keyword `src/lexer.rs` defines: the hard ones (`Kw::from_str`),
/// the contextual ones, the boolean literals and `itest`.
fn lexer_keywords() -> Vec<String> {
    let lexer = read("src/lexer.rs");
    let from_str = &lexer[lexer.find("pub fn from_str").unwrap()..];
    let from_str = &from_str[..from_str.find("_ => return None").unwrap()];
    let mut words: Vec<String> = from_str.lines().filter_map(|l| l.trim().strip_prefix('"')?.split('"').next().map(str::to_owned)).collect();
    let ctx = &lexer[lexer.find("pub const CONTEXTUAL_KEYWORDS").unwrap()..];
    let ctx = &ctx[ctx.find("&[\"").unwrap() + 2..];
    let ctx = &ctx[..ctx.find(']').unwrap()];
    words.extend(ctx.split(',').map(|w| w.trim().trim_matches('"').to_string()).filter(|w| !w.is_empty()));
    words.extend(["true", "false", "itest"].map(String::from));
    assert!(words.contains(&"extern".to_string()) && words.contains(&"total".to_string()) && words.len() > 45, "{words:?}");
    words
}

fn has_word(hay: &str, w: &str) -> bool {
    hay.match_indices(w).any(|(i, _)| {
        let before = hay[..i].chars().next_back();
        let after = hay[i + w.len()..].chars().next();
        let ident = |c: Option<char>| c.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
        !ident(before) && !ident(after)
    })
}

#[test]
fn editor_manifests_and_grammars_match_the_lexer() {
    // VS Code / Cursor.
    let pkg = Json::parse(&read("editors/vscode/package.json")).unwrap();
    assert_eq!(s(&pkg, "version"), "1.2.0");
    assert_eq!(s(&pkg, "main"), "./extension.js");
    assert!(pkg.get("dependencies").is_none_or(|d| matches!(d, Json::Object(o) if o.is_empty())), "zero npm runtime dependencies");
    assert!(pkg.get("devDependencies").is_none_or(|d| matches!(d, Json::Object(o) if o.is_empty())));
    let contributes = pkg.get("contributes").unwrap();
    let lang = arr(contributes.get("languages").unwrap()).iter().find(|l| s(l, "id") == "ker").unwrap();
    assert_eq!(arr(lang.get("extensions").unwrap()).iter().filter_map(Json::as_str).collect::<Vec<_>>(), [".ker"]);
    assert_eq!(s(lang, "configuration"), "./language-configuration.json");
    let grammar = &arr(contributes.get("grammars").unwrap())[0];
    assert_eq!((s(grammar, "language"), s(grammar, "scopeName"), s(grammar, "path")), ("ker", "source.ker", "./syntaxes/ker.tmLanguage.json"));
    let props = contributes.get("configuration").unwrap().get("properties").unwrap();
    let server_path = props.get("ker.server.path").unwrap();
    assert_eq!(s(server_path, "scope"), "machine", "a workspace must never choose the server binary");
    assert_eq!(props.get("ker.inlayHints.enable").and_then(|p| p.get("type")).and_then(Json::as_str), Some("boolean"));
    assert_eq!(props.get("ker.formatOnSave").and_then(|p| p.get("type")).and_then(Json::as_str), Some("boolean"));
    let trust = pkg.get("capabilities").and_then(|c| c.get("untrustedWorkspaces")).unwrap();
    assert_eq!(s(trust, "supported"), "limited");
    assert!(arr(trust.get("restrictedConfigurations").unwrap()).iter().any(|x| x.as_str() == Some("ker.server.path")));
    let ext = read("editors/vscode/extension.js");
    // The server starts from an argument vector (no shell, no exec family),
    // at an absolute path: a bare name is resolved on absolute PATH entries
    // first (F13), never left to the OS in the workspace directory.
    assert!(ext.contains("const cmd = resolveExecutable(serverPath());") && ext.contains("spawnFn(cmd, [\"lsp\"], { shell: false"), "argv-only spawn of a resolved path");
    for banned in ["shell: true", "childProcess.exec", "execSync", "execFile", "fork(", "eval(", "new Function"] {
        assert!(!ext.contains(banned), "extension.js uses {banned}");
    }
    assert!(ext.contains("createClient(vscode, spawnFn") && ext.contains("module.exports = { activate, deactivate, createClient"));
    let requires: Vec<&str> = ext.match_indices("require(\"").map(|(i, _)| ext[i + 9..].split('"').next().unwrap()).collect();
    assert_eq!(requires, ["child_process", "fs", "path", "url", "vscode"], "only Node built-ins and the host API");
    let lc = Json::parse(&read("editors/vscode/language-configuration.json")).unwrap();
    assert_eq!(s(lc.get("comments").unwrap(), "lineComment"), "//");
    let pairs: Vec<String> = arr(lc.get("brackets").unwrap()).iter().map(|b| arr(b).iter().filter_map(Json::as_str).collect()).collect();
    assert_eq!(pairs, ["{}", "[]", "()"]);
    assert!(lc.get("autoClosingPairs").is_some() && lc.get("surroundingPairs").is_some() && lc.get("indentationRules").is_some());

    let tm_text = read("editors/vscode/syntaxes/ker.tmLanguage.json");
    let tm = Json::parse(&tm_text).unwrap();
    assert_eq!(s(&tm, "scopeName"), "source.ker");
    // Tree-sitter grammar and Zed queries.
    let ts = read("editors/tree-sitter-ker/grammar.js");
    let hl = read("editors/zed/languages/ker/highlights.scm");
    for w in lexer_keywords() {
        assert!(has_word(&tm_text, &w), "TextMate grammar misses `{w}`");
        assert!(has_word(&ts, &w), "tree-sitter grammar misses `{w}`");
        assert!(has_word(&hl, &w), "Zed highlights miss `{w}`");
    }
    // Raw strings, `?hole` (distinct from postfix `?`), interpolation,
    // attributes and doc comments.
    for needle in ["\\\\br(#*)\\\"", "\\\\?[a-z_]", "keyword.operator.try.ker", "meta.interpolation.ker", "\\\\{\\\\{|\\\\}\\\\}", "(@)", "///(?!/)"] {
        assert!(tm_text.contains(needle), "TextMate grammar misses {needle}");
    }

    // Zed: a standalone extension crate outside the root package.
    let ext_toml = ker::pkg::manifest::parse_toml("extension.toml", &read("editors/zed/extension.toml")).unwrap();
    let top = &ext_toml.sections[""];
    let val = |sec: &ker::pkg::manifest::TomlSection, k: &str| sec.entries.get(k).and_then(|e| e.val.as_str().map(str::to_owned));
    assert_eq!(val(top, "id").as_deref(), Some("ker"));
    assert_eq!(val(top, "version").as_deref(), Some("1.2.0"));
    assert!(ext_toml.sections.contains_key("language_servers.ker-lsp"), "{:?}", ext_toml.sections.keys().collect::<Vec<_>>());
    assert!(ext_toml.sections.contains_key("grammars.ker"));
    let cfg = ker::pkg::manifest::parse_toml("config.toml", &read("editors/zed/languages/ker/config.toml")).unwrap();
    assert_eq!(val(&cfg.sections[""], "name").as_deref(), Some("Ker"));
    let zed_cargo = read("editors/zed/Cargo.toml");
    assert!(zed_cargo.contains("zed_extension_api") && zed_cargo.contains("[workspace]"), "standalone crate");
    let lib = read("editors/zed/src/lib.rs");
    assert!(lib.contains("worktree.which(\"ker\")") && lib.contains("\"lsp\"") && !lib.contains("download"), "launches the user's ker, downloads nothing");
    for q in ["brackets.scm", "outline.scm"] {
        assert!(!read(&format!("editors/zed/languages/ker/{q}")).trim().is_empty());
    }
    let ts_pkg = Json::parse(&read("editors/tree-sitter-ker/package.json")).unwrap();
    assert_eq!(s(&ts_pkg, "name"), "tree-sitter-ker");
    // The root package stays dependency-free and knows nothing of editors/.
    let root = read("Cargo.toml");
    let deps = &root[root.find("[dependencies]").unwrap() + "[dependencies]".len()..];
    let deps = deps.split("\n[").next().unwrap();
    assert!(deps.trim().is_empty(), "root Cargo.toml must keep 0 external crates: {deps}");
    assert!(!root.contains("editors") && !root.contains("[workspace]"));
}

// ---------------------------------------------------------------------------
// 6. The real VS Code client, end to end
// ---------------------------------------------------------------------------

#[test]
fn vscode_client_drives_ker_lsp_end_to_end() {
    let Ok(v) = std::process::Command::new("node").arg("--version").output() else {
        eprintln!("node is not on PATH: skipping the VS Code client E2E");
        return;
    };
    assert!(v.status.success());
    // The client E2E, and the static grammar/query check for Zed.
    let out = std::process::Command::new("node")
        .args(["--test", "--test-reporter=spec", "editors/vscode/test/lsp_e2e.mjs", "editors/tree-sitter-ker/test/grammar_check.mjs"])
        .current_dir(ROOT)
        .env("KER_BIN", KER)
        .env("KER_MEM_LIMIT_MB", "1024")
        .output()
        .unwrap();
    let report = format!("{}\n{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert_eq!(out.status.code(), Some(0), "{report}");
    let count = |what: &str| report.lines().find_map(|l| l.trim().strip_prefix(&format!("ℹ {what} "))?.trim().parse::<usize>().ok());
    assert_eq!(count("fail"), Some(0), "{report}");
    assert!(count("pass").is_some_and(|n| n >= 18), "{report}");
}
