//! Diagnostics: structured records, the Elm-style human renderer and the
//! versioned machine-readable JSON protocol (`schema_version: 1`).

use crate::json::Json;
use crate::span::{SourceId, SourceMap, Span};

pub const SCHEMA_VERSION: i64 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Severity {
    Error,
    Warning,
    Info,
}

impl Severity {
    pub fn as_str(self) -> &'static str {
        match self {
            Severity::Error => "error",
            Severity::Warning => "warning",
            Severity::Info => "info",
        }
    }
}

/// Machine-readable description of a type or row plus its human rendering.
///
/// `kind` is one of `con`, `var`, `rigid`, `fn`, `tuple`, `record`, `row`,
/// `error`. `name` is set for `con`/`var`/`rigid`; `args` holds type
/// arguments, tuple elements, or function parameters followed by the
/// result; `labels` lists record fields or effect labels (sorted); `row`
/// holds a function's effect row; `open` says whether a row/record has a
/// polymorphic tail.
#[derive(Clone, Debug, PartialEq)]
pub struct TypeDesc {
    pub display: String,
    pub kind: String,
    pub name: Option<String>,
    pub args: Vec<TypeDesc>,
    pub labels: Vec<(String, Option<TypeDesc>)>,
    pub row: Option<Box<TypeDesc>>,
    pub open: bool,
}

impl TypeDesc {
    pub fn to_json(&self) -> Json {
        let mut o = Json::obj().with("display", self.display.as_str()).with("kind", self.kind.as_str());
        if let Some(n) = &self.name {
            o.push_field("name", n.as_str());
        }
        if !self.args.is_empty() {
            o.push_field("args", Json::Array(self.args.iter().map(|a| a.to_json()).collect()));
        }
        if !self.labels.is_empty() || self.kind == "row" || self.kind == "record" {
            o.push_field(
                "labels",
                Json::Array(
                    self.labels
                        .iter()
                        .map(|(l, t)| Json::obj().with("label", l.as_str()).with("type", t.as_ref().map(|t| t.to_json())))
                        .collect(),
                ),
            );
        }
        if let Some(r) = &self.row {
            o.push_field("row", r.to_json());
        }
        if self.kind == "row" || self.kind == "record" {
            o.push_field("open", self.open);
        }
        o
    }
}

/// A structured, digest-guarded source edit. Consumers must refuse to apply
/// it unless the file's current SHA-256 equals `required_digest`.
///
/// Applicability classes (Anti-Goodhart v1.1):
/// - `machine-applicable`: safe mechanical fixes ONLY (syntax migrations like
///   `&& -> and`, `= -> :`, `to_float`, local non-authority fixes).
/// - `authority-change`: adding effects to a row (`! {ReadFS}`), dropping
///   `total` from a `total fn`, or widening effect/divergence authority.
/// - `widens-api`: adding trait bounds (`where T[a]`) to a `pub` function or
///   widening an exported signature/visibility.
/// - `maybe-incorrect`: plausible local fix that may not match author intent.
/// - `has-placeholders`: template edit containing `?hole` placeholders.
#[derive(Clone, Debug, PartialEq)]
pub struct RepairEdit {
    pub description: String,
    pub start: usize,
    pub end: usize,
    pub replacement: String,
    pub required_digest: String,
    /// `machine-applicable`, `authority-change`, `widens-api`,
    /// `maybe-incorrect`, or `has-placeholders`.
    pub applicability: String,
}

impl RepairEdit {
    pub fn to_json(&self) -> Json {
        Json::obj()
            .with("description", self.description.as_str())
            .with("start", self.start)
            .with("end", self.end)
            .with("replacement", self.replacement.as_str())
            .with("required_digest", self.required_digest.as_str())
            .with("applicability", self.applicability.as_str())
    }

    /// Apply to `text`, refusing stale digests.
    pub fn apply(&self, text: &str) -> Result<String, String> {
        let digest = crate::sha256::sha256_hex(text.as_bytes());
        if digest != self.required_digest {
            return Err(format!("stale edit: file digest {} does not match required {}", digest, self.required_digest));
        }
        if self.start > self.end || self.end > text.len() || !text.is_char_boundary(self.start) || !text.is_char_boundary(self.end) {
            return Err("edit range out of bounds".into());
        }
        Ok(format!("{}{}{}", &text[..self.start], self.replacement, &text[self.end..]))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Diagnostic {
    pub code: String,
    pub severity: Severity,
    pub message: String,
    pub hint: Option<String>,
    pub source: SourceId,
    pub span: Span,
    pub source_digest: String,
    pub expected: Option<String>,
    pub actual: Option<String>,
    pub expected_type: Option<TypeDesc>,
    pub actual_type: Option<TypeDesc>,
    pub witness: Option<String>,
    pub notes: Vec<String>,
    pub repairs: Vec<RepairEdit>,
}

impl Diagnostic {
    pub fn new(code: &str, severity: Severity, source: SourceId, span: Span, message: impl Into<String>) -> Diagnostic {
        Diagnostic {
            code: code.to_string(),
            severity,
            message: message.into(),
            hint: None,
            source,
            span,
            source_digest: String::new(),
            expected: None,
            actual: None,
            expected_type: None,
            actual_type: None,
            witness: None,
            notes: Vec::new(),
            repairs: Vec::new(),
        }
    }

    pub fn error(code: &str, source: SourceId, span: Span, message: impl Into<String>) -> Diagnostic {
        Diagnostic::new(code, Severity::Error, source, span, message)
    }

    pub fn warning(code: &str, source: SourceId, span: Span, message: impl Into<String>) -> Diagnostic {
        Diagnostic::new(code, Severity::Warning, source, span, message)
    }

    pub fn with_hint(mut self, hint: impl Into<String>) -> Diagnostic {
        self.hint = Some(hint.into());
        self
    }

    pub fn with_note(mut self, note: impl Into<String>) -> Diagnostic {
        self.notes.push(note.into());
        self
    }

    pub fn with_repair(mut self, description: impl Into<String>, span: Span, replacement: impl Into<String>, applicability: &str) -> Diagnostic {
        self.repairs.push(RepairEdit {
            description: description.into(),
            start: span.start,
            end: span.end,
            replacement: replacement.into(),
            required_digest: String::new(),
            applicability: applicability.to_string(),
        });
        self
    }

    pub fn is_error(&self) -> bool {
        self.severity == Severity::Error
    }

    /// Fill `source_digest` and every repair's `required_digest`.
    pub fn stamp(&mut self, sources: &SourceMap) {
        let digest = sources.get(self.source).sha256_digest().to_string();
        for r in &mut self.repairs {
            r.required_digest = digest.clone();
        }
        self.source_digest = digest;
    }

    fn title(&self) -> String {
        let c = self.code.trim_start_matches("E_").trim_start_matches("W_").trim_start_matches("H_").trim_start_matches("I_");
        c.replace('_', " ")
    }

    pub fn to_json(&self, sources: &SourceMap) -> Json {
        let file = sources.get(self.source);
        let lc = file.line_col(self.span.start);
        let end = file.line_col(self.span.end);
        let mut o = Json::obj()
            .with("code", self.code.as_str())
            .with("severity", self.severity.as_str())
            .with("message", self.message.as_str())
            .with("hint", self.hint.clone())
            .with("file", file.name.as_str())
            .with(
                "span",
                Json::obj()
                    .with("start", self.span.start)
                    .with("end", self.span.end)
                    .with("line", lc.line)
                    .with("col", lc.col)
                    .with("end_line", end.line)
                    .with("end_col", end.col),
            )
            .with("source_digest", self.source_digest.as_str())
            .with("expected", self.expected.clone())
            .with("actual", self.actual.clone());
        if let Some(t) = &self.expected_type {
            o.push_field("expected_type", t.to_json());
        }
        if let Some(t) = &self.actual_type {
            o.push_field("actual_type", t.to_json());
        }
        o.push_field("witness", self.witness.clone());
        o.push_field("notes", Json::Array(self.notes.iter().map(|n| Json::from(n.as_str())).collect()));
        o.push_field("repairs", Json::Array(self.repairs.iter().map(|r| r.to_json()).collect()));
        o
    }

    /// Friendly plain-English rendering with an underlined snippet.
    pub fn render(&self, sources: &SourceMap) -> String {
        let file = sources.get(self.source);
        let lc = file.line_col(self.span.start);
        let mut out = String::new();
        let header = format!("-- {} ", self.title());
        let loc = format!(" {}:{}:{}", escape_controls(&file.name), lc.line, lc.col);
        let dashes = 72usize.saturating_sub(header.len() + loc.len()).max(3);
        out.push_str(&header);
        out.push_str(&"-".repeat(dashes));
        out.push_str(&loc);
        out.push_str("\n\n");
        out.push_str(&self.message);
        out.push_str("\n\n");
        out.push_str(&render_snippet(file, self.span));
        if let (Some(e), Some(a)) = (&self.expected, &self.actual) {
            out.push_str(&format!("\n    expected: {}\n      actual: {}\n", e, a));
        }
        if let Some(w) = &self.witness {
            out.push_str(&format!("\nThis case is not covered:\n\n    {}\n", w));
        }
        for n in &self.notes {
            out.push_str(&format!("\nnote: {}\n", n));
        }
        if let Some(h) = &self.hint {
            out.push_str(&format!("\nhint: {}\n", h));
        }
        for r in &self.repairs {
            let lc = file.line_col(r.start);
            if r.start == r.end {
                out.push_str(&format!("\nfix ({}): {} — insert `{}` at {}:{}\n", r.applicability, r.description, r.replacement.trim(), lc.line, lc.col));
            } else {
                out.push_str(&format!(
                    "\nfix ({}): {} — replace `{}` with `{}`\n",
                    r.applicability,
                    r.description,
                    escape_controls(file.slice(Span::new(r.start, r.end))),
                    r.replacement.trim()
                ));
            }
        }
        out
    }
}

/// Render source lines covered by `span` with `^` underlines.
pub fn render_snippet(file: &crate::span::SourceFile, span: Span) -> String {
    let start = file.line_col(span.start);
    let end = file.line_col(span.end.max(span.start));
    let last_line = if span.end > span.start && end.col == 1 && end.line > start.line { end.line - 1 } else { end.line };
    let last_line = last_line.min(start.line + 5);
    let width = last_line.to_string().len();
    let mut out = String::new();
    for line in start.line..=last_line {
        let text = file.line_text(line);
        // Review F13: control characters are shown escaped; `disp[i]` is the
        // display column of the `i`-th character so the carets still line up.
        let mut shown = String::with_capacity(text.len());
        let mut disp = Vec::with_capacity(text.len() + 1);
        let mut shown_chars = 0usize;
        for c in text.chars() {
            disp.push(shown_chars);
            shown_chars += push_escaped(&mut shown, c);
        }
        disp.push(shown_chars);
        out.push_str(&format!("{:>w$} | {}\n", line, shown, w = width));
        let chars = disp.len() - 1;
        let from = if line == start.line { start.col - 1 } else { text.chars().take_while(|c| c.is_whitespace()).count() };
        let to = if line == end.line { (end.col - 1).max(from + 1) } else { chars.max(from + 1) };
        let to = if span.is_empty() { from + 1 } else { to };
        let col = |i: usize| if i <= chars { disp[i] } else { disp[chars] + (i - chars) };
        let (dfrom, dto) = (col(from), col(to));
        out.push_str(&format!("{:>w$} | {}{}\n", "", " ".repeat(dfrom), "^".repeat(dto.saturating_sub(dfrom).max(1)), w = width));
    }
    out
}

/// Characters that must not reach a terminal raw: C0 controls other than tab,
/// DEL and the C1 controls (`ESC` and `CSI` start terminal escape sequences).
fn is_terminal_control(c: char) -> bool {
    (c < ' ' && c != '\t') || ('\u{7f}'..='\u{9f}').contains(&c)
}

fn push_escaped(out: &mut String, c: char) -> usize {
    if is_terminal_control(c) {
        use std::fmt::Write;
        let before = out.len();
        let _ = write!(out, "\\u{{{:x}}}", c as u32);
        // `\u{...}` is purely ASCII, so byte delta equals character count.
        out.len() - before
    } else {
        out.push(c);
        1
    }
}

/// Text safe to print in human-readable diagnostics (review F13): control
/// characters from file names and source excerpts are shown as `\u{1b}`-style
/// escapes so a hostile file cannot drive the terminal. JSON output is not
/// affected (it escapes them itself and stays faithful).
pub fn escape_controls(s: &str) -> std::borrow::Cow<'_, str> {
    if !s.chars().any(is_terminal_control) {
        return std::borrow::Cow::Borrowed(s);
    }
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        push_escaped(&mut out, c);
    }
    std::borrow::Cow::Owned(out)
}

/// One synthesis candidate for a typed hole.
#[derive(Clone, Debug, PartialEq)]
pub struct HoleCandidate {
    pub expr: String,
    pub ty: String,
    pub required_effects: Vec<String>,
    pub remaining_holes: Vec<String>,
    /// 1 = best.
    pub rank: u32,
}

impl HoleCandidate {
    pub fn to_json(&self) -> Json {
        Json::obj()
            .with("expr", self.expr.as_str())
            .with("type", self.ty.as_str())
            .with("required_effects", self.required_effects.clone())
            .with("remaining_holes", self.remaining_holes.clone())
            .with("rank", self.rank)
    }
}

/// Everything an agent needs to fill `?name`.
#[derive(Clone, Debug, PartialEq)]
pub struct HoleGoal {
    pub name: String,
    pub source: SourceId,
    pub span: Span,
    pub expected_type: String,
    pub allowed_row: String,
    /// In-scope local bindings `(name, type)`, innermost last.
    pub scope: Vec<(String, String)>,
    pub candidates: Vec<HoleCandidate>,
}

impl HoleGoal {
    pub fn to_json(&self, sources: &SourceMap) -> Json {
        let file = sources.get(self.source);
        let lc = file.line_col(self.span.start);
        Json::obj()
            .with("name", self.name.as_str())
            .with("file", file.name.as_str())
            .with("span", Json::obj().with("start", self.span.start).with("end", self.span.end).with("line", lc.line).with("col", lc.col))
            .with("expected_type", self.expected_type.as_str())
            .with("allowed_row", self.allowed_row.as_str())
            .with(
                "scope",
                Json::Array(self.scope.iter().map(|(n, t)| Json::obj().with("name", n.as_str()).with("type", t.as_str())).collect()),
            )
            .with("candidates", Json::Array(self.candidates.iter().map(|c| c.to_json()).collect()))
    }

    pub fn render(&self, sources: &SourceMap) -> String {
        let file = sources.get(self.source);
        let lc = file.line_col(self.span.start);
        let mut out = format!("-- HOLE ?{} {}:{}:{}\n\n", self.name, escape_controls(&file.name), lc.line, lc.col);
        out.push_str(&render_snippet(file, self.span));
        out.push_str(&format!("\n  goal:    {}\n  effects: {}\n", self.expected_type, self.allowed_row));
        if !self.scope.is_empty() {
            out.push_str("  in scope:\n");
            for (n, t) in &self.scope {
                out.push_str(&format!("    {} : {}\n", n, t));
            }
        }
        if !self.candidates.is_empty() {
            out.push_str("  candidates:\n");
            for c in &self.candidates {
                out.push_str(&format!("    {}. {} : {}\n", c.rank, c.expr, c.ty));
            }
        }
        out
    }
}

/// Sort diagnostics deterministically: by file, position, then code.
pub fn sort_diagnostics(diags: &mut [Diagnostic]) {
    diags.sort_by(|a, b| (a.source, a.span.start, a.span.end, &a.code, &a.message).cmp(&(b.source, b.span.start, b.span.end, &b.code, &b.message)));
}

/// The full `check --json` document.
pub fn report_json(sources: &SourceMap, entry: SourceId, diags: &[Diagnostic], holes: &[HoleGoal]) -> Json {
    let file = sources.get(entry);
    let ok = !diags.iter().any(|d| d.is_error());
    Json::obj()
        .with("schema_version", SCHEMA_VERSION).with("protocol", crate::json::PROTOCOL_VERSION)
        .with("tool", "ker")
        .with("tool_version", env!("CARGO_PKG_VERSION"))
        .with("file", file.name.as_str())
        .with("source_digest", file.sha256_digest())
        .with("ok", ok)
        .with("error_count", diags.iter().filter(|d| d.is_error()).count())
        .with("warning_count", diags.iter().filter(|d| d.severity == Severity::Warning).count())
        .with("diagnostics", Json::Array(diags.iter().map(|d| d.to_json(sources)).collect()))
        .with("holes", Json::Array(holes.iter().map(|h| h.to_json(sources)).collect()))
}
