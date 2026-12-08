//! Zero-dependency Content-Length JSON-RPC 2.0 server for editor clients.
use std::collections::BTreeMap;
use std::io::{BufRead, Write};

use super::kerd::{byte_offset, position, KerdDb};
use crate::diag::Severity;
use crate::json::Json;
use crate::span::Span;

pub const MAX_LSP_MESSAGE_BYTES: usize = 16 * 1024 * 1024;
const MAX_HEADER_BYTES: usize = 8 * 1024;

pub fn read_lsp_message(reader: &mut impl BufRead) -> Result<Option<String>, String> {
    let mut length = None;
    let mut total = 0;
    loop {
        let mut line = Vec::new();
        // Bound header allocation as well as the body allocation.
        let read = std::io::Read::take(&mut *reader, (MAX_HEADER_BYTES - total + 1) as u64)
            .read_until(b'\n', &mut line)
            .map_err(|e| e.to_string())?;
        if read == 0 {
            return if total == 0 {
                Ok(None)
            } else {
                Err("EOF in LSP headers".into())
            };
        }
        total += read;
        if total > MAX_HEADER_BYTES {
            return Err("LSP headers too large".into());
        }
        let line = std::str::from_utf8(&line).map_err(|e| e.to_string())?;
        let line = line
            .strip_suffix("\r\n")
            .ok_or("invalid LSP header line ending")?;
        if line.is_empty() {
            break;
        }
        let (key, value) = line.split_once(':').ok_or("malformed LSP header")?;
        if key.eq_ignore_ascii_case("Content-Length") {
            if length.is_some() {
                return Err("duplicate Content-Length".into());
            }
            let len = value
                .trim()
                .parse::<usize>()
                .map_err(|_| "invalid Content-Length")?;
            if len > MAX_LSP_MESSAGE_BYTES {
                return Err("LSP body too large".into());
            }
            length = Some(len);
        }
    }
    let mut body = vec![0; length.ok_or("missing Content-Length")?];
    reader.read_exact(&mut body).map_err(|e| e.to_string())?;
    String::from_utf8(body).map(Some).map_err(|e| e.to_string())
}

pub fn write_lsp_message(writer: &mut impl Write, body: &str) -> Result<(), String> {
    if body.len() > MAX_LSP_MESSAGE_BYTES {
        return Err("LSP body too large".into());
    }
    write!(writer, "Content-Length: {}\r\n\r\n", body.len()).map_err(|e| e.to_string())?;
    writer
        .write_all(body.as_bytes())
        .map_err(|e| e.to_string())?;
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

#[derive(Default)]
pub struct LspServer {
    pub db: KerdDb,
    state: State,
    versions: BTreeMap<String, i64>,
    published: BTreeMap<String, Json>,
    clean_exit: bool,
}

fn rpc() -> Json {
    Json::obj().with("jsonrpc", "2.0")
}
fn response(id: Json, result: Json) -> Json {
    rpc().with("id", id).with("result", result)
}
fn error(id: Json, code: i64, message: &str) -> Json {
    rpc().with("id", id).with(
        "error",
        Json::obj().with("code", code).with("message", message),
    )
}
fn notification(method: &str, params: Json) -> Json {
    rpc().with("method", method).with("params", params)
}

fn pos(line: usize, character: usize) -> Json {
    Json::obj().with("line", line).with("character", character)
}
fn range(text: &str, span: Span) -> Json {
    let (l, c) = position(text, span.start);
    let (el, ec) = position(text, span.end);
    Json::obj()
        .with("start", pos(l, c))
        .with("end", pos(el, ec))
}
fn read_pos(p: &Json) -> Option<(usize, usize)> {
    Some((
        usize::try_from(p.get("line")?.as_i64()?).ok()?,
        usize::try_from(p.get("character")?.as_i64()?).ok()?,
    ))
}
fn doc_uri(p: &Json) -> Option<&str> {
    p.get("textDocument")?.get("uri")?.as_str()
}

fn capabilities() -> Json {
    Json::obj()
        .with(
            "capabilities",
            Json::obj()
                .with("positionEncoding", "utf-16")
                .with(
                    "textDocumentSync",
                    Json::obj().with("openClose", true).with("change", 2_i64),
                )
                .with("hoverProvider", true)
                .with("definitionProvider", true)
                .with(
                    "completionProvider",
                    Json::obj().with(
                        "triggerCharacters",
                        Json::Array(vec!["?".into(), ":".into(), ".".into()]),
                    ),
                )
                .with("documentFormattingProvider", true)
                .with("documentSymbolProvider", true)
                .with("codeActionProvider", Json::obj().with("codeActionKinds", Json::Array(vec!["quickfix".into()]))),
        )
        .with(
            "serverInfo",
            Json::obj().with("name", "kerd").with("version", "0.4"),
        )
}

impl LspServer {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn exited(&self) -> bool {
        self.state == State::Exited
    }
    pub fn clean_exit(&self) -> bool {
        self.exited() && self.clean_exit
    }

    /// Process an entire framed stream. Returns whether exit followed shutdown;
    /// malformed framing is a transport error, malformed JSON a JSON-RPC error.
    pub fn run(
        &mut self,
        reader: &mut impl BufRead,
        writer: &mut impl Write,
    ) -> Result<bool, String> {
        while !self.exited() {
            let Some(body) = read_lsp_message(reader)? else {
                break;
            };
            for msg in self.handle_message(&body) {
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
        let id = msg.get("id").cloned();
        if msg.get("jsonrpc").and_then(Json::as_str) != Some("2.0")
            || id
                .as_ref()
                .is_some_and(|i| !matches!(i, Json::Int(_) | Json::Str(_) | Json::Null))
        {
            return vec![error(Json::Null, -32600, "Invalid Request")];
        }
        let Some(method) = msg.get("method").and_then(Json::as_str) else {
            return vec![error(id.unwrap_or(Json::Null), -32600, "Invalid Request")];
        };
        let empty = Json::obj();
        let params = msg.get("params").unwrap_or(&empty);
        let fail = |code, message| {
            id.clone()
                .map(|i| error(i, code, message))
                .into_iter()
                .collect()
        };
        let reply = |result| {
            id.clone()
                .map(|i| response(i, result))
                .into_iter()
                .collect()
        };
        if method == "exit" && id.is_none() {
            self.clean_exit = self.state == State::Shutdown;
            self.state = State::Exited;
            return vec![];
        }
        if method == "initialize" && self.state == State::New && id.is_some() {
            self.state = State::Running;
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
            "initialized" | "$/cancelRequest" => vec![],
            "textDocument/didOpen" if id.is_none() => {
                let Some(doc) = params.get("textDocument") else {
                    return vec![];
                };
                let (Some(uri), Some(text)) = (
                    doc.get("uri").and_then(Json::as_str),
                    doc.get("text").and_then(Json::as_str),
                ) else {
                    return vec![];
                };
                if self.db.text(uri).is_some() {
                    return vec![];
                }
                if let Some(v) = doc.get("version").and_then(Json::as_i64) {
                    self.versions.insert(uri.into(), v);
                }
                self.db.set_file(uri, text);
                self.publish(Some(uri))
            }
            "textDocument/didChange" if id.is_none() => {
                let Some(uri) = doc_uri(params) else {
                    return vec![];
                };
                let Some(old) = self.db.text(uri) else {
                    return vec![];
                };
                let version = params
                    .get("textDocument")
                    .and_then(|d| d.get("version"))
                    .and_then(Json::as_i64);
                if version
                    .zip(self.versions.get(uri).copied())
                    .is_some_and(|(v, old)| v <= old)
                {
                    return vec![];
                }
                let Some(changes) = params.get("contentChanges").and_then(Json::as_array) else {
                    return vec![];
                };
                let Some(text) = apply_changes(old, changes) else {
                    return vec![];
                };
                if let Some(version) = version {
                    self.versions.insert(uri.into(), version);
                }
                self.db.set_file(uri, text);
                self.publish(Some(uri))
            }
            "textDocument/didClose" if id.is_none() => {
                let Some(uri) = doc_uri(params) else {
                    return vec![];
                };
                self.db.close_file(uri);
                self.published.remove(uri);
                self.versions.remove(uri);
                let mut notifications = vec![notification(
                    "textDocument/publishDiagnostics",
                    Json::obj()
                        .with("uri", uri)
                        .with("diagnostics", Json::Array(vec![])),
                )];
                notifications.extend(self.publish(None));
                notifications
            }
            "textDocument/hover"
            | "textDocument/definition"
            | "textDocument/completion"
            | "textDocument/formatting"
            | "textDocument/documentSymbol"
                if id.is_some() =>
            {
                let Some(uri) = doc_uri(params) else {
                    return fail(-32602, "Missing document URI");
                };
                let Some(text) = self.db.text(uri).map(str::to_owned) else {
                    return fail(-32602, "Document not open");
                };
                let value = match method {
                    "textDocument/formatting" => {
                        if let Ok(formatted) = self.db.format(uri) {
                            Json::Array(if formatted == text {
                                vec![]
                            } else {
                                vec![Json::obj()
                                    .with("range", range(&text, Span::new(0, text.len())))
                                    .with("newText", formatted)]
                            })
                        } else {
                            Json::Array(vec![])
                        }
                    }
                    "textDocument/documentSymbol" => Json::Array(
                        self.db
                            .symbols(uri)
                            .into_iter()
                            .map(|s| {
                                let kind = match s.kind.as_str() {
                                    "fn" => 12,
                                    "struct" => 23,
                                    "enum" => 10,
                                    "trait" => 11,
                                    "effect" => 11,
                                    "type" => 5,
                                    _ => 13,
                                };
                                Json::obj()
                                    .with("name", s.name)
                                    .with("detail", s.signature)
                                    .with("kind", kind as i64)
                                    .with("range", range(&text, s.span))
                                    .with("selectionRange", range(&text, s.selection_span))
                            })
                            .collect(),
                    ),
                    _ => {
                        let Some((line, col)) = params.get("position").and_then(read_pos) else {
                            return fail(-32602, "Invalid position");
                        };
                        let Some(offset) = byte_offset(&text, line, col) else {
                            return fail(-32602, "Position out of range");
                        };
                        match method {
                            "textDocument/hover" => self
                                .db
                                .hover(uri, line, col)
                                .map(|h| {
                                    let value =
                                        format!("```ker\n{}\n```\n\n{}", h.signature, h.doc);
                                    Json::obj()
                                        .with(
                                            "contents",
                                            Json::obj()
                                                .with("kind", "markdown")
                                                .with("value", value),
                                        )
                                        .with("range", range(&text, h.span))
                                })
                                .unwrap_or(Json::Null),
                            "textDocument/definition" => self
                                .db
                                .goto_definition(uri, line, col)
                                .and_then(|loc| {
                                    let target = self.db.text(&loc.uri)?;
                                    Some(
                                        Json::obj()
                                            .with("uri", loc.uri.clone())
                                            .with("range", range(target, loc.span)),
                                    )
                                })
                                .unwrap_or(Json::Null),
                            _ => {
                                let start = text[..offset]
                                    .char_indices()
                                    .rev()
                                    .find(|(_, c)| {
                                        !c.is_alphanumeric() && *c != '_' && *c != ':' && *c != '?'
                                    })
                                    .map(|(i, c)| i + c.len_utf8())
                                    .unwrap_or(0);
                                let prefix = &text[start..offset];
                                let hole = self.db.checked(uri).and_then(|c| {
                                    c.holes()
                                        .iter()
                                        .find(|h| {
                                            h.source == c.entry
                                                && h.span.start <= offset
                                                && offset <= h.span.end
                                        })
                                        .map(|h| h.span)
                                });
                                Json::Array(
                                    self.db
                                        .completions(uri, line, col, prefix)
                                        .into_iter()
                                        .map(|c| {
                                            Json::obj()
                                                .with("label", c.label.clone())
                                                .with("detail", c.detail)
                                                .with(
                                                    "textEdit",
                                                    Json::obj()
                                                        .with(
                                                            "range",
                                                            range(
                                                                &text,
                                                                hole.unwrap_or(Span::new(
                                                                    start, offset,
                                                                )),
                                                            ),
                                                        )
                                                        .with("newText", c.label),
                                                )
                                        })
                                        .collect(),
                                )
                            }
                        }
                    }
                };
                reply(value)
            }
            // `?hole` synthesis: each ranked candidate for a hole inside the
            // requested range is a quick fix that replaces the hole.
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
                let mut actions = Vec::new();
                for h in self.db.holes(&uri) {
                    if h.span.end < lo || h.span.start > hi {
                        continue;
                    }
                    for cand in &h.candidates {
                        let edit = Json::obj().with("range", range(&text, h.span)).with("newText", cand.expr.as_str());
                        let changes = Json::Object(vec![(uri.clone(), Json::Array(vec![edit]))]);
                        actions.push(
                            Json::obj()
                                .with("title", format!("Fill ?{} with `{}` : {}", h.name, cand.expr, cand.ty))
                                .with("kind", "quickfix")
                                .with("isPreferred", cand.rank == 1)
                                .with("edit", Json::obj().with("changes", changes)),
                        );
                    }
                }
                reply(Json::Array(actions))
            }
            _ => fail(-32601, "Method not found"),
        }
    }

    fn publish(&mut self, force: Option<&str>) -> Vec<Json> {
        let uris: Vec<_> = self.db.uris().map(str::to_owned).collect();
        let mut out = Vec::new();
        for uri in uris {
            let text = self.db.text(&uri).unwrap_or_default().to_string();
            let diagnostics = Json::Array(
                self.db
                    .diagnostics(&uri)
                    .into_iter()
                    .map(|d| {
                        let severity = match d.severity {
                            Severity::Error => 1,
                            Severity::Warning => 2,
                            Severity::Info => 3,
                        };
                        Json::obj()
                            .with("range", range(&text, d.span))
                            .with("severity", severity as i64)
                            .with("code", d.code)
                            .with("source", "ker")
                            .with("message", d.message)
                    })
                    .collect(),
            );
            if force == Some(uri.as_str()) || self.published.get(&uri) != Some(&diagnostics) {
                self.published.insert(uri.clone(), diagnostics.clone());
                let mut params = Json::obj()
                    .with("uri", uri.clone())
                    .with("diagnostics", diagnostics);
                if let Some(v) = self.versions.get(&uri) {
                    params.push_field("version", *v);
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
            let start = byte_offset(&text, sl, sc)?;
            let end = byte_offset(&text, el, ec)?;
            if start > end {
                return None;
            }
            if let Some(len) = change.get("rangeLength") {
                if usize::try_from(len.as_i64()?).ok()? != text[start..end].encode_utf16().count() {
                    return None;
                }
            }
            text.replace_range(start..end, replacement);
        } else {
            text = replacement.to_owned();
        }
    }
    Some(text)
}
