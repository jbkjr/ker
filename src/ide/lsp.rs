//! Zero-dependency Content-Length JSON-RPC 2.0 server for editor clients.
//!
//! v1.2 hardening (Astra + Fable):
//!
//! * **Bounded framing.** A header block is capped at [`MAX_HEADER_BYTES`]
//!   and a declared body at [`MAX_LSP_MESSAGE_BYTES`]; either limit ends the
//!   session at once (the body is never drained), and malformed or skipped
//!   framing bytes share one session budget, [`MAX_JUNK_BYTES`].
//! * **Bounded documents.** At most [`MAX_OPEN_DOCUMENTS`] open documents of
//!   at most [`MAX_DOCUMENT_BYTES`] each and [`MAX_OPEN_BYTES`] in all.
//! * **Workspace confinement.** Only `file:` URIs with an empty or exactly
//!   `localhost` authority are local. Disk reads and the ancestor
//!   `ker.toml` walk stay inside the roots `initialize` authorized
//!   (`rootUri`, `workspaceFolders`; none when `initializationOptions.trusted`
//!   is `false`); any other document is overlay-only.
//! * **Check only.** Messages are handled under
//!   [`crate::native::forbid_exec`]: no compiler, `pkg-config`, test or
//!   process ever starts.
//! * **Generation binding.** Each open gets a fresh generation; diagnostics
//!   carry the document version, code-action edits are versioned
//!   (`documentChanges`), and closing clears what was published.
use std::collections::BTreeMap;
use std::io::{BufRead, Write};

use super::kerd::{byte_offset, file_uri_path, position, Confine, KerdDb, SEMANTIC_TOKEN_MODIFIERS, SEMANTIC_TOKEN_TYPES};
use crate::diag::Severity;
use crate::json::Json;
use crate::span::Span;

/// The largest body a frame may declare.
pub const MAX_LSP_MESSAGE_BYTES: usize = 16 * 1024 * 1024;
/// The largest header block of one frame.
pub const MAX_HEADER_BYTES: usize = 8 * 1024;
/// Malformed or skipped framing bytes a session tolerates in all.
pub const MAX_JUNK_BYTES: usize = 64 * 1024;
/// Open documents at once.
pub const MAX_OPEN_DOCUMENTS: usize = 256;
/// One open document's text.
pub const MAX_DOCUMENT_BYTES: usize = 8 * 1024 * 1024;
/// All open documents' text together.
pub const MAX_OPEN_BYTES: usize = 64 * 1024 * 1024;
/// Skipped-line notes kept per frame (the rest are counted, not kept).
const MAX_SKIPPED_NOTES: usize = 8;

/// Why a message could not be read: `fatal` when the stream itself is gone
/// or broke a limit (end of input inside a header block, an I/O error, an
/// oversized header block or declared body); otherwise the malformed
/// message was consumed and the next one can be read.
#[derive(Debug)]
pub struct TransportError {
    pub message: String,
    pub fatal: bool,
}

pub fn read_lsp_message(reader: &mut impl BufRead) -> Result<Option<String>, String> {
    read_lsp_frame(reader).map_err(|e| e.message)
}

/// Read one framed message. A malformed header block is skipped to its blank
/// line and a body that cannot be used (not UTF-8) is consumed, so the
/// stream stays in sync after a recoverable error (Fable F-L6); an oversized
/// header block or declared body is fatal and nothing more is read.
pub fn read_lsp_frame(reader: &mut impl BufRead) -> Result<Option<String>, TransportError> {
    read_lsp_frame_noting(reader, &mut Vec::new())
}

/// [`read_lsp_frame`], resynchronising on stray bytes: a header line with
/// junk before `Content-Length:` (such as the unterminated body of a
/// message that had no `Content-Length`) and lines that are not headers are
/// skipped and described in `skipped` (at most a few notes per frame), and
/// the frame after them is still read (Fable rc2).
pub fn read_lsp_frame_noting(reader: &mut impl BufRead, skipped: &mut Vec<String>) -> Result<Option<String>, TransportError> {
    read_frame_counted(reader, skipped, &mut 0)
}

/// [`read_lsp_frame_noting`], adding the header bytes it consumed to
/// `consumed`.
fn read_frame_counted(reader: &mut impl BufRead, skipped: &mut Vec<String>, consumed: &mut usize) -> Result<Option<String>, TransportError> {
    let fatal = |message: String| TransportError { message, fatal: true };
    let note = |skipped: &mut Vec<String>, s: String| {
        if skipped.len() < MAX_SKIPPED_NOTES {
            skipped.push(s);
        }
    };
    let mut length: Option<usize> = None;
    let mut problem: Option<String> = None;
    let mut total = 0;
    loop {
        let mut line = Vec::new();
        // Never read past the header budget: one byte over it is enough to
        // know the block is too large.
        let room = (MAX_HEADER_BYTES - total + 1) as u64;
        let read = std::io::Read::take(&mut *reader, room).read_until(b'\n', &mut line).map_err(|e| fatal(e.to_string()))?;
        if read == 0 {
            return if total == 0 { Ok(None) } else { Err(fatal("EOF in LSP headers".into())) };
        }
        total += read;
        *consumed += read;
        if total > MAX_HEADER_BYTES {
            return Err(fatal(format!("LSP header block exceeds {MAX_HEADER_BYTES} bytes")));
        }
        if !line.ends_with(b"\n") {
            // Only at end of input: the next read reports it.
            continue;
        }
        let line = String::from_utf8_lossy(&line).into_owned();
        let line = match line.strip_suffix("\r\n") {
            Some(l) => l,
            None => {
                let l = line.strip_suffix('\n').unwrap_or(&line);
                if l.trim().is_empty() {
                    if length.is_none() {
                        problem.get_or_insert_with(|| "invalid LSP header line ending".into());
                    }
                    break;
                }
                note(skipped, "invalid LSP header line ending".into());
                l
            }
        };
        if line.is_empty() {
            break;
        }
        // Resynchronise on a `Content-Length` header after stray bytes.
        let at = line.to_ascii_lowercase().rfind("content-length:");
        let line = match at {
            Some(i) if i > 0 => {
                note(skipped, format!("skipped {} stray bytes before an LSP header", i));
                &line[i..]
            }
            _ => line,
        };
        let Some((key, value)) = line.split_once(':') else {
            note(skipped, "malformed LSP header".into());
            continue;
        };
        if key.eq_ignore_ascii_case("Content-Length") {
            if length.is_some() {
                problem.get_or_insert_with(|| "duplicate Content-Length".into());
                continue;
            }
            match value.trim().parse::<usize>() {
                Ok(len) => length = Some(len),
                Err(_) => {
                    problem.get_or_insert_with(|| "invalid Content-Length".into());
                }
            }
        } else if !key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') {
            note(skipped, "malformed LSP header".into());
        }
    }
    let recoverable = |message: String| TransportError { message, fatal: false };
    let Some(len) = length else {
        return Err(recoverable(problem.unwrap_or_else(|| "missing Content-Length".into())));
    };
    if len > MAX_LSP_MESSAGE_BYTES {
        // v1.2: refuse at once; the declared body is never read or drained.
        return Err(fatal(format!("LSP body too large: {len} bytes declared, the limit is {MAX_LSP_MESSAGE_BYTES}")));
    }
    let mut body = vec![0; len];
    reader.read_exact(&mut body).map_err(|e| fatal(e.to_string()))?;
    if let Some(p) = problem {
        *consumed += len;
        return Err(recoverable(p));
    }
    String::from_utf8(body).map(Some).map_err(|e| {
        *consumed += len;
        recoverable(e.to_string())
    })
}

pub fn write_lsp_message(writer: &mut impl Write, body: &str) -> Result<(), String> {
    if body.len() > MAX_LSP_MESSAGE_BYTES {
        return Err("LSP body too large".into());
    }
    write!(writer, "Content-Length: {}\r\n\r\n", body.len()).map_err(|e| e.to_string())?;
    writer.write_all(body.as_bytes()).map_err(|e| e.to_string())?;
    writer.flush().map_err(|e| e.to_string())
}

pub fn frame_lsp_message(body: &str) -> Vec<u8> {
    let mut out = Vec::new();
    // This convenience helper is only for already bounded payloads.
    write_lsp_message(&mut out, body).expect("invalid LSP payload");
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum State {
    #[default]
    New,
    Running,
    Shutdown,
    Exited,
}

/// One open document: the generation of its current open and the last
/// version the client sent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DocState {
    pub generation: u64,
    pub version: Option<i64>,
}

pub struct LspServer {
    pub db: KerdDb,
    state: State,
    docs: BTreeMap<String, DocState>,
    published: BTreeMap<String, Json>,
    next_generation: u64,
    open_bytes: usize,
    junk_bytes: usize,
    /// Workspace roots the client authorized (`None` before `initialize`
    /// or when it marked the workspace untrusted).
    roots: Option<Vec<std::path::PathBuf>>,
    clean_exit: bool,
}

impl Default for LspServer {
    fn default() -> Self {
        Self::new()
    }
}

fn rpc() -> Json {
    Json::obj().with("jsonrpc", "2.0")
}
fn response(id: Json, result: Json) -> Json {
    rpc().with("id", id).with("result", result)
}
fn error(id: Json, code: i64, message: &str) -> Json {
    rpc().with("id", id).with("error", Json::obj().with("code", code).with("message", message))
}
fn notification(method: &str, params: Json) -> Json {
    rpc().with("method", method).with("params", params)
}
fn log_message(kind: i64, message: String) -> Json {
    notification("window/logMessage", Json::obj().with("type", kind).with("message", message))
}

fn pos(line: usize, character: usize) -> Json {
    Json::obj().with("line", line).with("character", character)
}
fn range(text: &str, span: Span) -> Json {
    ranges(text)(span)
}
/// [`range`] for many spans of one text, which is indexed once.
fn ranges(text: &str) -> impl Fn(Span) -> Json + '_ {
    let lines = crate::span::LineIndex::new(text);
    move |span| {
        let (l, c) = lines.utf16_position(text, span.start);
        let (el, ec) = lines.utf16_position(text, span.end);
        Json::obj().with("start", pos(l, c)).with("end", pos(el, ec))
    }
}
fn read_pos(p: &Json) -> Option<(usize, usize)> {
    Some((usize::try_from(p.get("line")?.as_i64()?).ok()?, usize::try_from(p.get("character")?.as_i64()?).ok()?))
}
fn doc_uri(p: &Json) -> Option<&str> {
    p.get("textDocument")?.get("uri")?.as_str()
}
fn markdown(value: String) -> Json {
    Json::obj().with("kind", "markdown").with("value", value)
}
fn strs(xs: &[&str]) -> Json {
    Json::Array(xs.iter().map(|s| Json::from(*s)).collect())
}

fn capabilities() -> Json {
    Json::obj()
        .with(
            "capabilities",
            Json::obj()
                .with("positionEncoding", "utf-16")
                .with("textDocumentSync", Json::obj().with("openClose", true).with("change", 2_i64).with("save", Json::obj().with("includeText", false)))
                .with("hoverProvider", true)
                .with("definitionProvider", true)
                .with("referencesProvider", true)
                .with("completionProvider", Json::obj().with("triggerCharacters", strs(&["?", ":", "."])))
                .with("signatureHelpProvider", Json::obj().with("triggerCharacters", strs(&["(", ","])).with("retriggerCharacters", strs(&[","])))
                .with("documentFormattingProvider", true)
                .with("documentSymbolProvider", true)
                .with("codeActionProvider", Json::obj().with("codeActionKinds", strs(&["quickfix"])))
                .with(
                    "semanticTokensProvider",
                    Json::obj()
                        .with("legend", Json::obj().with("tokenTypes", strs(SEMANTIC_TOKEN_TYPES)).with("tokenModifiers", strs(SEMANTIC_TOKEN_MODIFIERS)))
                        .with("full", true)
                        .with("range", false),
                )
                .with("inlayHintProvider", true)
                .with("workspace", Json::obj().with("workspaceFolders", Json::obj().with("supported", true).with("changeNotifications", true))),
        )
        .with("serverInfo", Json::obj().with("name", "kerd").with("version", env!("CARGO_PKG_VERSION")))
}

/// Whether two folder paths name the same place, textually or on disk.
fn same_root(a: &std::path::Path, b: &std::path::Path) -> bool {
    let la = crate::ide::kerd::lexical_normalize(a);
    let lb = crate::ide::kerd::lexical_normalize(b);
    if la.is_some() && la == lb {
        return true;
    }
    let ca = la.as_deref().unwrap_or(a).canonicalize().ok();
    let cb = lb.as_deref().unwrap_or(b).canonicalize().ok();
    ca.is_some() && ca == cb
}

/// The workspace roots an `initialize` request authorizes: `rootUri` and
/// every `workspaceFolders` entry that is a local `file:` URI, unless the
/// client says the workspace is untrusted.
fn authorized_roots(params: &Json) -> Option<Vec<std::path::PathBuf>> {
    let trusted = params.get("initializationOptions").and_then(|o| o.get("trusted")).and_then(Json::as_bool).unwrap_or(true);
    if !trusted {
        return None;
    }
    let mut uris: Vec<&str> = params.get("rootUri").and_then(Json::as_str).into_iter().collect();
    uris.extend(params.get("workspaceFolders").and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(|f| f.get("uri")?.as_str()));
    Some(uris.into_iter().filter_map(file_uri_path).map(std::path::PathBuf::from).collect())
}

fn severity(s: Severity) -> i64 {
    match s {
        Severity::Error => 1,
        Severity::Warning => 2,
        Severity::Info => 3,
    }
}

/// A repair's applicability as a code-action title suffix, and whether the
/// action may be preferred (applied by "fix" shortcuts): only
/// `machine-applicable` edits are; authority and API changes never are.
fn applicability(a: &str) -> (&'static str, bool) {
    match a {
        "machine-applicable" => ("", true),
        "authority-change" => (" [authority change]", false),
        "widens-api" => (" [widens API]", false),
        "has-placeholders" => (" [has placeholders]", false),
        _ => (" [maybe incorrect]", false),
    }
}

impl LspServer {
    /// A server that reads nothing from disk until `initialize` authorizes
    /// workspace roots.
    pub fn new() -> Self {
        let mut db = KerdDb::new();
        db.set_confine(Confine::roots(&[]));
        LspServer { db, state: State::New, docs: BTreeMap::new(), published: BTreeMap::new(), next_generation: 0, open_bytes: 0, junk_bytes: 0, roots: None, clean_exit: false }
    }
    pub fn exited(&self) -> bool {
        self.state == State::Exited
    }
    pub fn clean_exit(&self) -> bool {
        self.exited() && self.clean_exit
    }
    /// The open generation and version of `uri`, if it is open.
    pub fn document(&self, uri: &str) -> Option<DocState> {
        self.docs.get(uri).copied()
    }

    /// Process an entire framed stream. Returns whether exit followed
    /// shutdown; malformed framing is a JSON-RPC parse error, and a framing
    /// limit (oversized header block or declared body, too much junk) ends
    /// the session with `Err` without reading further.
    pub fn run(&mut self, reader: &mut impl BufRead, writer: &mut impl Write) -> Result<bool, String> {
        while !self.exited() {
            let mut skipped = Vec::new();
            let mut consumed = 0;
            let read = read_frame_counted(reader, &mut skipped, &mut consumed);
            // Stray bytes the reader skipped to resynchronise are reported
            // once per frame, before the frame itself is handled.
            if let Some(first) = skipped.first() {
                let msg = error(Json::Null, -32700, &format!("Parse error: {first}"));
                write_lsp_message(writer, &msg.to_compact())?;
            }
            if !skipped.is_empty() || matches!(&read, Err(e) if !e.fatal) {
                self.junk_bytes += consumed;
                if self.junk_bytes > MAX_JUNK_BYTES {
                    let message = format!("more than {MAX_JUNK_BYTES} bytes of malformed LSP framing");
                    let _ = write_lsp_message(writer, &error(Json::Null, -32700, &format!("Parse error: {message}")).to_compact());
                    return Err(message);
                }
            }
            let replies = match read {
                Ok(Some(body)) => self.handle_message(&body),
                Ok(None) => break,
                // The stream ended mid-message: stop as at end of input.
                Err(e) if e.fatal && e.message.starts_with("EOF") => break,
                Err(e) if e.fatal => {
                    let _ = write_lsp_message(writer, &error(Json::Null, -32700, &format!("Parse error: {}", e.message)).to_compact());
                    return Err(e.message);
                }
                // A malformed message gets a JSON-RPC error; keep serving.
                Err(e) => vec![error(Json::Null, -32700, &format!("Parse error: {}", e.message))],
            };
            for msg in replies {
                write_lsp_message(writer, &msg.to_compact())?;
            }
        }
        Ok(self.clean_exit())
    }

    pub fn handle_message(&mut self, body: &str) -> Vec<Json> {
        match Json::parse(body) {
            Ok(msg) => self.handle(msg),
            Err(_) => vec![error(Json::Null, -32700, "Parse error")],
        }
    }

    pub fn handle(&mut self, msg: Json) -> Vec<Json> {
        // v1.2: the language server only parses and checks; nothing it does
        // may start a compiler, `pkg-config`, a test or a process.
        crate::native::forbid_exec(|| self.handle_inner(msg))
    }

    fn handle_inner(&mut self, msg: Json) -> Vec<Json> {
        // v0.4-rc4b (Fable High `newfile`): a document request refreshes the
        // checks it reads (a module created on disk with no notification is
        // found then), so it also publishes whatever diagnostics changed.
        let refreshes = msg.get("id").is_some()
            && msg.get("method").and_then(Json::as_str).is_some_and(|m| {
                matches!(
                    m,
                    "textDocument/hover"
                        | "textDocument/definition"
                        | "textDocument/references"
                        | "textDocument/completion"
                        | "textDocument/formatting"
                        | "textDocument/documentSymbol"
                        | "textDocument/codeAction"
                        | "textDocument/semanticTokens/full"
                        | "textDocument/inlayHint"
                        | "textDocument/signatureHelp"
                )
            });
        let mut out = self.handle_request(msg);
        if refreshes && self.state == State::Running {
            out.extend(self.publish(None));
        }
        out
    }

    fn handle_request(&mut self, msg: Json) -> Vec<Json> {
        let id = msg.get("id").cloned();
        if msg.get("jsonrpc").and_then(Json::as_str) != Some("2.0") || id.as_ref().is_some_and(|i| !matches!(i, Json::Int(_) | Json::Str(_) | Json::Null)) {
            return vec![error(Json::Null, -32600, "Invalid Request")];
        }
        let Some(method) = msg.get("method").and_then(Json::as_str) else {
            return vec![error(id.unwrap_or(Json::Null), -32600, "Invalid Request")];
        };
        let empty = Json::obj();
        let params = msg.get("params").unwrap_or(&empty);
        let fail = |code, message| id.clone().map(|i| error(i, code, message)).into_iter().collect();
        let reply = |result| id.clone().map(|i| response(i, result)).into_iter().collect();
        if method == "exit" && id.is_none() {
            self.clean_exit = self.state == State::Shutdown;
            self.state = State::Exited;
            return vec![];
        }
        if method == "initialize" && self.state == State::New && id.is_some() {
            self.state = State::Running;
            self.roots = authorized_roots(params);
            self.db.set_confine(Confine::roots(self.roots.as_deref().unwrap_or(&[])));
            return reply(capabilities());
        }
        if self.state == State::New {
            return fail(-32002, "Server not initialized");
        }
        if self.state != State::Running {
            return fail(-32600, "Server has shut down");
        }
        if method == "shutdown" && id.is_some() {
            self.state = State::Shutdown;
            return reply(Json::Null);
        }
        match method {
            "initialized" | "$/cancelRequest" | "$/setTrace" => vec![],
            "workspace/didChangeWorkspaceFolders" if id.is_none() => {
                // Only a trusted workspace gains roots.
                if let Some(roots) = &mut self.roots {
                    let event = params.get("event");
                    let uris = |key: &str| -> Vec<std::path::PathBuf> {
                        event.and_then(|e| e.get(key)).and_then(Json::as_array).unwrap_or(&[]).iter().filter_map(|f| f.get("uri")?.as_str()).filter_map(file_uri_path).map(std::path::PathBuf::from).collect()
                    };
                    let removed = uris("removed");
                    roots.retain(|r| !removed.iter().any(|rem| same_root(r, rem)));
                    roots.extend(uris("added"));
                    let confine = Confine::roots(roots);
                    self.db.set_confine(confine);
                }
                self.publish(None)
            }
            // Unopened modules and package trees are read from disk; every
            // refresh re-stamps them, so a save or a watched-file event only
            // needs to republish whatever changed (Fable N6).
            "workspace/didChangeWatchedFiles" | "textDocument/didSave" if id.is_none() => self.publish(None),
            "textDocument/didOpen" if id.is_none() => {
                let Some(doc) = params.get("textDocument") else {
                    return vec![];
                };
                let (Some(uri), Some(text)) = (doc.get("uri").and_then(Json::as_str), doc.get("text").and_then(Json::as_str)) else {
                    return vec![];
                };
                if self.docs.contains_key(uri) {
                    return vec![];
                }
                if self.docs.len() >= MAX_OPEN_DOCUMENTS || text.len() > MAX_DOCUMENT_BYTES || self.open_bytes + text.len() > MAX_OPEN_BYTES {
                    return vec![log_message(2, format!("ker lsp: not analysing {uri}: open-document limits ({MAX_OPEN_DOCUMENTS} documents, {MAX_DOCUMENT_BYTES} bytes each, {MAX_OPEN_BYTES} in all)"))];
                }
                self.next_generation += 1;
                self.docs.insert(uri.into(), DocState { generation: self.next_generation, version: doc.get("version").and_then(Json::as_i64) });
                self.open_bytes += text.len();
                // A reopened document never inherits what was published for
                // an earlier generation.
                self.published.remove(uri);
                self.db.set_file(uri, text);
                self.publish(Some(uri))
            }
            "textDocument/didChange" if id.is_none() => {
                let Some(uri) = doc_uri(params).map(str::to_owned) else {
                    return vec![];
                };
                let Some(state) = self.docs.get(&uri).copied() else {
                    return vec![];
                };
                let Some(old) = self.db.text(&uri).map(str::to_owned) else {
                    return vec![];
                };
                let version = params.get("textDocument").and_then(|d| d.get("version")).and_then(Json::as_i64);
                if version.zip(state.version).is_some_and(|(v, old)| v <= old) {
                    return vec![];
                }
                let Some(changes) = params.get("contentChanges").and_then(Json::as_array) else {
                    return vec![];
                };
                let Some(text) = apply_changes(&old, changes) else {
                    return vec![];
                };
                if text.len() > MAX_DOCUMENT_BYTES || self.open_bytes - old.len() + text.len() > MAX_OPEN_BYTES {
                    // Over the limits: stop analysing it rather than grow.
                    let mut out = self.close(&uri);
                    out.push(log_message(2, format!("ker lsp: stopped analysing {uri}: it exceeds the open-document limits")));
                    return out;
                }
                self.open_bytes = self.open_bytes - old.len() + text.len();
                if let Some(d) = self.docs.get_mut(&uri) {
                    d.version = version.or(d.version);
                }
                self.db.set_file(uri.clone(), text);
                self.publish(Some(&uri))
            }
            "textDocument/didClose" if id.is_none() => {
                let Some(uri) = doc_uri(params).map(str::to_owned) else {
                    return vec![];
                };
                if !self.docs.contains_key(&uri) {
                    return vec![];
                }
                self.close(&uri)
            }
            "textDocument/hover" | "textDocument/definition" | "textDocument/references" | "textDocument/completion" | "textDocument/formatting" | "textDocument/documentSymbol" | "textDocument/signatureHelp" if id.is_some() => {
                let Some(uri) = doc_uri(params).map(str::to_owned) else {
                    return fail(-32602, "Missing document URI");
                };
                let Some(text) = self.db.text(&uri).map(str::to_owned) else {
                    return fail(-32602, "Document not open");
                };
                match method {
                    "textDocument/formatting" => reply(self.formatting(&uri, &text)),
                    "textDocument/documentSymbol" => reply(self.document_symbols(&uri, &text)),
                    _ => {
                        let Some((line, col)) = params.get("position").and_then(read_pos) else {
                            return fail(-32602, "Invalid position");
                        };
                        let Some(offset) = byte_offset(&text, line, col) else {
                            return fail(-32602, "Position out of range");
                        };
                        reply(match method {
                            "textDocument/hover" => self.hover(&uri, &text, line, col),
                            "textDocument/definition" => self.definition(&uri, line, col),
                            "textDocument/references" => {
                                let include = params.get("context").and_then(|c| c.get("includeDeclaration")).and_then(Json::as_bool).unwrap_or(true);
                                self.references(&uri, line, col, include)
                            }
                            "textDocument/signatureHelp" => self.signature_help(&uri, line, col),
                            _ => self.completion(&uri, &text, line, col, offset),
                        })
                    }
                }
            }
            "textDocument/semanticTokens/full" if id.is_some() => {
                let Some(uri) = doc_uri(params).map(str::to_owned) else {
                    return fail(-32602, "Missing document URI");
                };
                if self.db.text(&uri).is_none() {
                    return fail(-32602, "Document not open");
                }
                reply(self.semantic_tokens(&uri))
            }
            "textDocument/inlayHint" if id.is_some() => {
                let Some(uri) = doc_uri(params).map(str::to_owned) else {
                    return fail(-32602, "Missing document URI");
                };
                let Some(text) = self.db.text(&uri).map(str::to_owned) else {
                    return fail(-32602, "Document not open");
                };
                let at = |key: &str| params.get("range").and_then(|r| r.get(key)).and_then(read_pos).map(|(l, c)| clamped_offset(&text, l, c));
                let (lo, hi) = (at("start").unwrap_or(0), at("end").unwrap_or(text.len()));
                let hints = self
                    .db
                    .inlay_hints(&uri, lo, hi)
                    .into_iter()
                    .map(|h| {
                        let (l, c) = position(&text, h.offset);
                        Json::obj().with("position", pos(l, c)).with("label", h.label).with("kind", h.kind).with("paddingLeft", false)
                    })
                    .collect();
                reply(Json::Array(hints))
            }
            // `?hole` synthesis and compiler repairs: each ranked candidate
            // for a hole and each `RepairEdit` of a diagnostic inside the
            // requested range is a quick fix bound to the current version.
            "textDocument/codeAction" if id.is_some() => {
                let Some(uri) = doc_uri(params).map(str::to_owned) else {
                    return fail(-32602, "Missing document URI");
                };
                let Some(text) = self.db.text(&uri).map(str::to_owned) else {
                    return fail(-32602, "Document not open");
                };
                let at = |key: &str| params.get("range").and_then(|r| r.get(key)).and_then(read_pos).and_then(|(l, c)| byte_offset(&text, l, c));
                let (Some(lo), Some(hi)) = (at("start"), at("end")) else {
                    return fail(-32602, "Invalid range");
                };
                reply(Json::Array(self.code_actions(&uri, &text, lo, hi)))
            }
            _ => fail(-32601, "Method not found"),
        }
    }

    /// Forget `uri` and clear the diagnostics published for it.
    fn close(&mut self, uri: &str) -> Vec<Json> {
        if let Some(text) = self.db.text(uri) {
            self.open_bytes = self.open_bytes.saturating_sub(text.len());
        }
        self.db.close_file(uri);
        self.published.remove(uri);
        self.docs.remove(uri);
        let mut out = vec![notification("textDocument/publishDiagnostics", Json::obj().with("uri", uri).with("diagnostics", Json::Array(vec![])))];
        out.extend(self.publish(None));
        out
    }

    fn formatting(&mut self, uri: &str, text: &str) -> Json {
        match self.db.format(uri) {
            Ok(formatted) if formatted != text => Json::Array(vec![Json::obj().with("range", range(text, Span::new(0, text.len()))).with("newText", formatted)]),
            _ => Json::Array(vec![]),
        }
    }

    fn document_symbols(&mut self, uri: &str, text: &str) -> Json {
        let range = ranges(text);
        Json::Array(
            self.db
                .symbols(uri)
                .into_iter()
                .map(|s| {
                    let kind: i64 = match s.kind.as_str() {
                        "fn" => 12,
                        "struct" => 23,
                        "enum" => 10,
                        "trait" | "effect" => 11,
                        "type" => 5,
                        _ => 13,
                    };
                    Json::obj().with("name", s.name).with("detail", s.signature).with("kind", kind).with("range", range(s.span)).with("selectionRange", range(s.selection_span))
                })
                .collect(),
        )
    }

    fn hover(&mut self, uri: &str, text: &str, line: usize, col: usize) -> Json {
        let Some(h) = self.db.hover(uri, line, col) else { return Json::Null };
        let mut value = format!("```ker\n{}\n```", h.signature);
        for part in [&h.info, &h.doc] {
            if !part.is_empty() {
                value.push_str("\n\n");
                value.push_str(part);
            }
        }
        Json::obj().with("contents", markdown(value)).with("range", range(text, h.span))
    }

    /// A location's range in its document: the open buffer, else (inside an
    /// authorized root) the file as a check reads it.
    fn location(&self, loc: &super::kerd::Location) -> Option<Json> {
        let target = match self.db.text(&loc.uri) {
            Some(t) => t.to_owned(),
            None => self.db.disk_text(&loc.uri)?,
        };
        Some(Json::obj().with("uri", loc.uri.clone()).with("range", range(&target, loc.span)))
    }

    fn definition(&mut self, uri: &str, line: usize, col: usize) -> Json {
        self.db.goto_definition(uri, line, col).and_then(|loc| self.location(&loc)).unwrap_or(Json::Null)
    }

    fn references(&mut self, uri: &str, line: usize, col: usize, include: bool) -> Json {
        let locs = self.db.references(uri, line, col, include);
        Json::Array(locs.iter().filter_map(|l| self.location(l)).collect())
    }

    fn signature_help(&mut self, uri: &str, line: usize, col: usize) -> Json {
        let Some(h) = self.db.signature_help(uri, line, col) else { return Json::Null };
        let utf16 = |b: usize| h.label[..b].encode_utf16().count() as i64;
        let params: Vec<Json> = h.params.iter().map(|&(a, z)| Json::obj().with("label", Json::Array(vec![Json::Int(utf16(a)), Json::Int(utf16(z))]))).collect();
        let mut sig = Json::obj().with("label", h.label.as_str()).with("parameters", Json::Array(params)).with("activeParameter", h.active_parameter);
        if !h.doc.is_empty() {
            sig.push_field("documentation", markdown(h.doc.clone()));
        }
        Json::obj().with("signatures", Json::Array(vec![sig])).with("activeSignature", 0_i64).with("activeParameter", h.active_parameter)
    }

    fn completion(&mut self, uri: &str, text: &str, line: usize, col: usize, offset: usize) -> Json {
        let bytes = text.as_bytes();
        let mut start = offset;
        while start > 0 {
            let ch = text[..start].chars().next_back().unwrap();
            let prev = start - ch.len_utf8();
            if ch.is_alphanumeric() || ch == '_' || ch == '?' {
                start = prev;
            } else if ch == ':' && prev > 0 && bytes[prev - 1] == b':' {
                start = prev - 1;
            } else {
                break;
            }
        }
        let prefix = &text[start..offset];
        let hole = self.db.checked(uri).and_then(|c| c.holes().iter().find(|h| h.source == c.entry && h.span.start <= offset && offset <= h.span.end).map(|h| h.span));
        Json::Array(
            self.db
                .completions(uri, line, col, prefix)
                .into_iter()
                .map(|c| {
                    let mut item = Json::obj()
                        .with("label", c.label.clone())
                        .with("kind", c.kind)
                        .with("detail", c.detail)
                        .with("textEdit", Json::obj().with("range", range(text, hole.unwrap_or(Span::new(start, offset)))).with("newText", c.label));
                    if !c.documentation.is_empty() {
                        item.push_field("documentation", markdown(c.documentation));
                    }
                    item
                })
                .collect(),
        )
    }

    fn semantic_tokens(&mut self, uri: &str) -> Json {
        let mut data = Vec::new();
        let (mut line, mut start) = (0usize, 0usize);
        for t in self.db.semantic_tokens(uri) {
            let dl = t.line - line;
            let ds = if dl == 0 { t.start - start } else { t.start };
            data.extend([dl as i64, ds as i64, t.len as i64, t.ty as i64, t.mods as i64].map(Json::Int));
            line = t.line;
            start = t.start;
        }
        Json::obj().with("data", Json::Array(data))
    }

    fn code_actions(&mut self, uri: &str, text: &str, lo: usize, hi: usize) -> Vec<Json> {
        let version = self.docs.get(uri).and_then(|d| d.version);
        let edit = |span: Span, new_text: &str| -> Json {
            let te = Json::obj().with("range", range(text, span)).with("newText", new_text);
            let mut we = Json::obj().with("changes", Json::Object(vec![(uri.to_string(), Json::Array(vec![te.clone()]))]));
            if let Some(v) = version {
                let doc = Json::obj().with("textDocument", Json::obj().with("uri", uri).with("version", v)).with("edits", Json::Array(vec![te]));
                we.push_field("documentChanges", Json::Array(vec![doc]));
            }
            we
        };
        let mut actions = Vec::new();
        for h in self.db.holes_in(uri, lo, hi) {
            // Preferred (applied by "auto fix") only when it is the one
            // candidate of a search that finished: the best-ranked of several,
            // or the only one found before the budget ran out, is a guess.
            let unique = h.candidates.len() == 1 && !h.truncated;
            for cand in &h.candidates {
                actions.push(
                    Json::obj()
                        .with("title", format!("Fill ?{} with `{}` : {}", h.name, cand.expr, cand.ty))
                        .with("kind", "quickfix")
                        .with("isPreferred", unique)
                        .with("edit", edit(h.span, &cand.expr)),
                );
            }
        }
        // v1.2 (Fable): every compiler repair, labelled by applicability.
        let digest = crate::sha256::sha256_hex(text.as_bytes());
        let range = ranges(text);
        for d in self.db.diagnostics(uri) {
            if d.span.end < lo || d.span.start > hi {
                continue;
            }
            for rep in &d.repairs {
                // Bound to the text it was computed for.
                if rep.required_digest != digest || rep.start > rep.end || rep.end > text.len() || !text.is_char_boundary(rep.start) || !text.is_char_boundary(rep.end) {
                    continue;
                }
                let (label, preferred) = applicability(&rep.applicability);
                let diag = Json::obj().with("range", range(d.span)).with("severity", severity(d.severity)).with("code", d.code.as_str()).with("source", "ker").with("message", d.message.as_str());
                actions.push(
                    Json::obj()
                        .with("title", format!("{}{}", rep.description, label))
                        .with("kind", "quickfix")
                        .with("isPreferred", preferred)
                        .with("diagnostics", Json::Array(vec![diag]))
                        .with("data", Json::obj().with("applicability", rep.applicability.as_str()))
                        .with("edit", edit(Span::new(rep.start, rep.end), &rep.replacement)),
                );
            }
        }
        actions
    }

    fn publish(&mut self, force: Option<&str>) -> Vec<Json> {
        let uris: Vec<_> = self.db.uris().map(str::to_owned).collect();
        let mut out = Vec::new();
        for uri in uris {
            let text = self.db.text(&uri).unwrap_or_default().to_string();
            let diagnostics = match self.db.config_diagnostics(&uri) {
                // v1.2: `ker.toml`, `ker.caps` and `trust.ker` report their
                // own syntax and package-phase errors.
                Some(diags) => Json::Array(
                    diags
                        .into_iter()
                        .map(|d| {
                            let line_text = text.lines().nth(d.line).unwrap_or("");
                            let col = d.col.min(line_text.len());
                            let col = (0..=col).rev().find(|c| line_text.is_char_boundary(*c)).unwrap_or(0);
                            let start = line_text[..col].encode_utf16().count();
                            let end = line_text.encode_utf16().count().max(start);
                            Json::obj()
                                .with("range", Json::obj().with("start", pos(d.line, start)).with("end", pos(d.line, end)))
                                .with("severity", 1_i64)
                                .with("code", d.code)
                                .with("source", "ker")
                                .with("message", d.message)
                        })
                        .collect(),
                ),
                None => Json::Array({
                    let range = ranges(&text);
                    self.db
                        .diagnostics(&uri)
                        .into_iter()
                        .map(|d| Json::obj().with("range", range(d.span)).with("severity", severity(d.severity)).with("code", d.code).with("source", "ker").with("message", d.message))
                        .collect()
                }),
            };
            if force == Some(uri.as_str()) || self.published.get(&uri) != Some(&diagnostics) {
                self.published.insert(uri.clone(), diagnostics.clone());
                let mut params = Json::obj().with("uri", uri.clone()).with("diagnostics", diagnostics);
                if let Some(v) = self.docs.get(&uri).and_then(|d| d.version) {
                    params.push_field("version", v);
                }
                out.push(notification("textDocument/publishDiagnostics", params));
            }
        }
        out
    }
}

fn apply_changes(old: &str, changes: &[Json]) -> Option<String> {
    let mut text = old.to_owned();
    for change in changes {
        let replacement = change.get("text")?.as_str()?;
        if let Some(r) = change.get("range") {
            let (sl, sc) = read_pos(r.get("start")?)?;
            let (el, ec) = read_pos(r.get("end")?)?;
            // LSP: a character past the end of its line means the end of
            // the line, and a line past the end means the end of the text;
            // `rangeLength` is deprecated and ignored (Fable F-H7).
            let start = clamped_offset(&text, sl, sc);
            let end = clamped_offset(&text, el, ec);
            if start > end {
                return None;
            }
            text.replace_range(start..end, replacement);
        } else {
            text = replacement.to_owned();
        }
        // Never grow a buffer past the per-document limit mid-batch.
        if text.len() > MAX_DOCUMENT_BYTES.saturating_mul(2) {
            return Some(text);
        }
    }
    Some(text)
}

/// The byte offset of an LSP position, clamped as the protocol requires: a
/// column past the end of the line is the end of the line (before any
/// `\r\n`), a line past the last is the end of the text, and a column
/// inside a UTF-16 surrogate pair moves to the start of its character.
fn clamped_offset(text: &str, line: usize, col: usize) -> usize {
    let mut start = 0;
    for _ in 0..line {
        match text[start..].find('\n') {
            Some(i) => start += i + 1,
            None => return text.len(),
        }
    }
    let row = text[start..].split('\n').next().unwrap_or("");
    let row = row.strip_suffix('\r').unwrap_or(row);
    let mut units = 0;
    for (i, ch) in row.char_indices() {
        if units + ch.len_utf16() > col {
            return start + i;
        }
        units += ch.len_utf16();
    }
    start + row.len()
}
