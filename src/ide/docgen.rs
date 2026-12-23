//! Documentation extracted from the compiler's AST and comment spans.
use std::fmt::Write;

use crate::ast::{Item, ItemKind, Visibility};
use crate::driver::{self, Checked, ModuleLoader};
use crate::lexer::Comment;
use crate::span::{SourceFile, Span};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DocItem {
    pub name: String,
    pub kind: String,
    pub signature: String,
    pub doc: String,
    pub span: Span,
    pub line: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DocModule {
    pub name: String,
    pub summary: String,
    pub items: Vec<DocItem>,
    pub doctests: Vec<DocTest>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DocTestMode {
    Run,
    Ignore,
    CompileFail,
    /// `ker,no_run`: the example must compile but is not run.
    NoRun,
    /// A fence that is never closed; `source` holds the error message.
    Malformed,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DocTest {
    pub file: String,
    pub item: String,
    pub block_index: usize,
    /// One-based line of the opening fence in the original source file.
    pub line: usize,
    pub source: String,
    pub mode: DocTestMode,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DocTestStatus {
    Pass,
    Fail,
    Skipped,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DocTestResult {
    pub test: DocTest,
    pub status: DocTestStatus,
    pub message: String,
}

pub(crate) fn item_info(item: &Item) -> Option<(&'static str, Visibility, Span)> {
    use ItemKind::*;
    Some(match &item.kind {
        Fn(f) => ("fn", f.vis, f.name_span),
        Struct(s) => ("struct", s.vis, s.name_span),
        Type(t) => (
            if t.variants.len() > 1 { "enum" } else { "type" },
            t.vis,
            t.name_span,
        ),
        Alias(a) => ("type", a.vis, a.name_span),
        Row(r) => ("type", r.vis, r.name_span),
        Effect(e) => ("effect", e.vis, e.name_span),
        Trait(t) => ("trait", t.vis, t.name_span),
        Let(l) => ("let", l.vis, l.name_span),
        _ => return None,
    })
}

fn comment_line(c: &Comment) -> &str {
    let s = &c.text[3..];
    s.strip_prefix(' ').unwrap_or(s)
}

/// Only contiguous leading triple-slash comments belong to an item.
pub(crate) fn attached<'a>(
    file: &SourceFile,
    comments: &'a [Comment],
    start: usize,
) -> Vec<&'a Comment> {
    let mut out = Vec::new();
    let mut end = start;
    for c in comments.iter().rev().skip_while(|c| c.span.end > start) {
        let gap = file.slice(Span::new(c.span.end, end));
        if !c.doc
            || !gap.chars().all(char::is_whitespace)
            || gap.bytes().filter(|b| *b == b'\n').count() != 1
        {
            break;
        }
        // A trailing comment on a previous declaration is not leading documentation.
        if !file.text[file.line_start_of(c.span.start)..c.span.start]
            .trim()
            .is_empty()
        {
            break;
        }
        out.push(c);
        end = c.span.start;
    }
    out.reverse();
    out
}

pub(crate) fn doc_text(comments: &[&Comment]) -> String {
    comments
        .iter()
        .map(|c| comment_line(c))
        .collect::<Vec<_>>()
        .join("\n")
}

fn scan_tests(file: &SourceFile, item: &str, comments: &[&Comment], out: &mut Vec<DocTest>) {
    let lines = comments.iter().map(|c| (file.line_col(c.span.start).line, comment_line(c)));
    out.extend(parse_fences(&file.name, item, lines));
}

/// The doctest mode a fence's info string selects (`None`: not a Ker
/// example). The language is the first word, case-insensitive; attributes
/// follow after commas or spaces (`ker,no_run`, `Ker title="x"`,
/// `ker, compile_fail`); unknown attributes are ignored.
pub fn fence_mode(info: &str) -> Option<DocTestMode> {
    let info = info.trim();
    let mut words = info.split(|c: char| c == ',' || c.is_whitespace()).filter(|w| !w.is_empty());
    let lang = words.next()?;
    let lang = lang.strip_prefix('{').unwrap_or(lang).trim_start_matches('.');
    let lang = lang.trim_end_matches('}');
    if !lang.eq_ignore_ascii_case("ker") {
        return None;
    }
    let mut mode = DocTestMode::Run;
    for w in words {
        let w = w.trim_start_matches('.').trim_end_matches('}').to_ascii_lowercase();
        match w.as_str() {
            "ignore" => mode = DocTestMode::Ignore,
            "compile_fail" => mode = DocTestMode::CompileFail,
            "no_run" if mode == DocTestMode::Run => mode = DocTestMode::NoRun,
            _ => {}
        }
    }
    Some(mode)
}

/// An opening or closing code fence: (fence character, run length, info
/// string) when `line` starts (after up to three spaces) with three or more
/// backticks or tildes (CommonMark).
fn fence_of(line: &str) -> Option<(char, usize, &str)> {
    let indent = line.len() - line.trim_start_matches(' ').len();
    if indent > 3 {
        return None;
    }
    let rest = &line[indent..];
    let ch = rest.chars().next().filter(|c| *c == '`' || *c == '~')?;
    let n = rest.chars().take_while(|c| *c == ch).count();
    if n < 3 {
        return None;
    }
    let info = &rest[n..];
    // A backtick fence's info string cannot contain a backtick.
    if ch == '`' && info.contains('`') {
        return None;
    }
    Some((ch, n, info))
}

/// The fenced Ker examples among `lines` (one-based line number, text).
/// Fences follow CommonMark: three or more backticks or tildes, closed by a
/// run of the same character at least as long with nothing after it, so a
/// four-backtick fence can wrap a three-backtick one. A fence left open at
/// the end becomes a doctest that fails with `E_DOCTEST_UNTERMINATED`
/// instead of silently testing nothing (Fable F-H1).
///
/// List items are containers too (Fable rc3 `mdlist`): a fence belongs to
/// the innermost open item whose content column its line reaches, and its
/// indentation (at most three spaces) counts from that column, so fences
/// under `10.` or a wide `-    ` marker run while eight spaces under a
/// nested item is indented code. A fence ends with its item. An HTML
/// comment block (`<!--` through `-->`, or the end of the blockquote or
/// list item it opened in) holds no fences; inside another HTML block (a
/// line opening with a tag, up to the next blank line) `<!--` opens none.
/// Tabs in a line's indentation count to tab stops of 4.
pub fn parse_fences<'a>(file: &str, item: &str, lines: impl IntoIterator<Item = (usize, &'a str)>) -> Vec<DocTest> {
    let mut out = Vec::new();
    // (fence char, run length, mode, opening line, source, quote depth, content column)
    let mut open: Option<(char, usize, Option<DocTestMode>, usize, String, usize, usize)> = None;
    let mut index = 0;
    // Content columns of the open list items, innermost last, and the
    // blockquote depth they were opened at.
    let mut lists: Vec<usize> = Vec::new();
    let mut list_depth = 0;
    // An open HTML comment's (quote depth, content column).
    let mut comment: Option<(usize, usize)> = None;
    let mut in_html = false;
    for (line_no, raw) in lines {
        let expanded = expand_indent_tabs(raw);
        let raw = expanded.as_ref();
        // A fence inside a blockquote (a `> ` line opening a `ker` fence) is a code block too
        // (Fable rc2: it was neither run nor counted).
        let (depth, text) = unquote(raw);
        let blank = text.trim().is_empty();
        let indent = text.len() - text.trim_start_matches(' ').len();
        if let Some((ch, n, mode, start, src, d, col)) = &mut open {
            let text = if depth > *d { requote(raw, *d) } else { text };
            // Leaving the blockquote or list item that holds a fence ends
            // it (CommonMark); a closing fence there still closes it.
            let left = depth < *d || (!blank && indent < *col);
            let closes = fence_of(strip_cols(text, *col)).is_some_and(|(c, m, info)| c == *ch && m >= *n && info.trim().is_empty());
            if left || closes {
                if let Some(mode) = *mode {
                    out.push(DocTest { file: file.into(), item: item.into(), block_index: index, line: *start, source: std::mem::take(src), mode });
                    index += 1;
                }
                open = None;
                if closes {
                    continue;
                }
            } else {
                src.push_str(text);
                src.push('\n');
                continue;
            }
        }
        if let Some((d, col)) = comment {
            // It ends at `-->` or with its container (Fable rc4 High).
            if depth >= d && (blank || indent >= col) {
                if text.contains("-->") {
                    comment = None;
                }
                continue;
            }
            comment = None;
        }
        if depth != list_depth {
            lists.clear();
            list_depth = depth;
        }
        if blank {
            in_html = false;
            continue;
        }
        // Items this line is not indented into are closed.
        while lists.last().is_some_and(|c| indent < *c) {
            lists.pop();
        }
        let mut col = lists.last().copied().unwrap_or(0);
        let mut rest = strip_cols(text, col);
        // New list items opened on this line, each moving the content column.
        while let Some((width, inner)) = list_marker(rest) {
            col += width;
            lists.push(col);
            rest = inner;
        }
        let html = (rest.len() - rest.trim_start_matches(' ').len() <= 3).then(|| rest.trim_start()).filter(|t| t.starts_with('<'));
        if let Some(t) = html {
            if t.starts_with("<!--") && !in_html {
                if !t.contains("-->") {
                    comment = Some((depth, col));
                }
                continue;
            }
            in_html |= t[1..].starts_with(|c: char| c.is_ascii_alphabetic() || c == '/');
        }
        if let Some((ch, n, info)) = fence_of(rest) {
            open = Some((ch, n, fence_mode(info), line_no, String::new(), depth, col));
        }
    }
    if let Some((ch, n, _, start, _, _, _)) = open {
        let fence: String = std::iter::repeat_n(ch, n).collect();
        out.push(DocTest {
            file: file.into(),
            item: item.into(),
            block_index: index,
            line: start,
            source: format!("E_DOCTEST_UNTERMINATED: the {} code fence opened on line {} is never closed; close it with a line of at least {} {} characters, or nothing after it is tested.", fence, start, n, if ch == '`' { "backtick" } else { "tilde" }),
            mode: DocTestMode::Malformed,
        });
    }
    out
}

/// `line` with each tab in its indentation expanded to the next multiple
/// of 4 columns (CommonMark).
fn expand_indent_tabs(line: &str) -> std::borrow::Cow<'_, str> {
    let lead = line.len() - line.trim_start_matches([' ', '\t']).len();
    if !line[..lead].contains('\t') {
        return line.into();
    }
    let mut out = String::with_capacity(line.len() + 8);
    for c in line[..lead].chars() {
        if c == '\t' {
            let n = 4 - out.len() % 4;
            out.extend(std::iter::repeat_n(' ', n));
        } else {
            out.push(c);
        }
    }
    out.push_str(&line[lead..]);
    out.into()
}

/// `text` with up to `cols` leading spaces removed.
fn strip_cols(text: &str, cols: usize) -> &str {
    let spaces = text.len() - text.trim_start_matches(' ').len();
    &text[spaces.min(cols)..]
}

/// A list item marker opening `line` (CommonMark): up to three spaces, a
/// bullet (`-`, `+`, `*`) or one to nine digits and `.` or `)`, then a
/// space or the end of the line. Returns the width up to the item's
/// content column and the text from there. Five or more spaces after the
/// marker put the content one space past it (the rest is indented code).
/// A thematic break (`- - -`, `***`) is not an item.
fn list_marker(line: &str) -> Option<(usize, &str)> {
    let lead = line.len() - line.trim_start_matches(' ').len();
    if lead > 3 {
        return None;
    }
    let body = &line[lead..];
    let t: String = body.chars().filter(|c| !c.is_whitespace()).collect();
    if t.len() >= 3 && t.chars().all(|c| c == t.chars().next().unwrap_or(' ')) && matches!(t.chars().next(), Some('-' | '*' | '_')) {
        return None;
    }
    let marker = match body.as_bytes().first()? {
        b'-' | b'+' | b'*' => 1,
        b'0'..=b'9' => {
            let digits = body.bytes().take_while(|b| b.is_ascii_digit()).count();
            if digits > 9 || !matches!(body.as_bytes().get(digits), Some(b'.' | b')')) {
                return None;
            }
            digits + 1
        }
        _ => return None,
    };
    let after = &body[marker..];
    if after.trim().is_empty() {
        return Some((lead + marker + 1, ""));
    }
    let spaces = after.len() - after.trim_start_matches(' ').len();
    match spaces {
        0 => None,
        1..=4 => Some((lead + marker + spaces, &after[spaces..])),
        _ => Some((lead + marker + 1, &after[1..])),
    }
}

/// A line's blockquote depth and its text inside the quotes: each marker is
/// up to three spaces, `>`, and one optional space (CommonMark).
fn unquote(line: &str) -> (usize, &str) {
    let mut depth = 0;
    let mut rest = line;
    loop {
        let indent = rest.len() - rest.trim_start_matches(' ').len();
        if indent > 3 || !rest[indent..].starts_with('>') {
            return (depth, rest);
        }
        rest = &rest[indent + 1..];
        rest = rest.strip_prefix(' ').unwrap_or(rest);
        depth += 1;
    }
}

/// `line` with only its first `depth` blockquote markers removed.
fn requote(line: &str, depth: usize) -> &str {
    let mut rest = line;
    for _ in 0..depth {
        let indent = rest.len() - rest.trim_start_matches(' ').len();
        rest = &rest[indent + 1..];
        rest = rest.strip_prefix(' ').unwrap_or(rest);
    }
    rest
}

/// The fenced Ker examples of a Markdown file as doctests (see
/// [`parse_fences`]).
pub fn markdown_doctests(file: &str, text: &str) -> Vec<DocTest> {
    parse_fences(file, "", text.lines().enumerate().map(|(i, l)| (i + 1, l)))
}

pub(crate) fn item_signature(
    c: &Checked,
    item: &Item,
    source: &SourceFile,
    module: usize,
) -> String {
    match &item.kind {
        ItemKind::Fn(f) => {
            if let Some(def) = c.resolved.defs.iter().find(|d| {
                d.module == module && d.name == f.name && d.kind == crate::resolve::DefKind::Fn
            }) {
                let attrs = f
                    .attrs
                    .iter()
                    .map(|a| format!("{} ", a.to_text()))
                    .collect::<String>();
                let mut sig = format!(
                    "{}{}{}{}",
                    attrs,
                    f.vis.prefix(),
                    if f.is_total { "total " } else { "" },
                    crate::tools::signature(c, def.id)
                );
                for k in &f.contracts {
                    let _ = write!(
                        sig,
                        "\n  {} {}",
                        k.kind.as_str(),
                        crate::fmt::expr_to_string(&k.expr)
                    );
                }
                sig
            } else {
                crate::fmt::fn_signature(f)
            }
        }
        ItemKind::Let(l) => {
            let ty = c
                .resolved
                .defs
                .iter()
                .find(|d| d.module == module && d.name == l.name)
                .and_then(|d| c.typed.def_types.get(&d.id))
                .map(|ty| crate::types::TyPrinter::new(&c.resolved, &c.typed.subst).ty(ty))
                .unwrap_or_else(|| "_".into());
            format!("{}let {}: {}", l.vis.prefix(), l.name, ty)
        }
        _ => source.slice(item.span).trim().to_string(),
    }
}

/// Where each declaration and member starts, with its qualified name.
fn member_starts(items: &[Item]) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    for item in items {
        let owner = item.kind.name();
        out.push((item.span.start, owner.clone()));
        match &item.kind {
            ItemKind::Trait(t) => out.extend(t.methods.iter().map(|o| (o.span.start, format!("{owner}::{}", o.name)))),
            ItemKind::Effect(e) => out.extend(e.ops.iter().map(|o| (o.span.start, format!("{owner}::{}", o.name)))),
            ItemKind::Type(t) => out.extend(t.variants.iter().map(|v| (v.span.start, format!("{owner}::{}", v.name)))),
            ItemKind::Struct(s) => out.extend(s.fields.iter().map(|f| (f.name_span.start, format!("{owner}::{}", f.name)))),
            ItemKind::Impl(i) => out.extend(i.methods.iter().map(|f| (f.span.start, format!("{owner}::{}", f.name)))),
            _ => {}
        }
    }
    out
}

pub fn extract_module(c: &Checked, module: usize) -> DocModule {
    let m = &c.resolved.modules[module];
    let file = c.sources.get(m.source);
    let module_comments: Vec<_> = m
        .comments
        .iter()
        .filter(|x| {
            x.text.starts_with("//!")
                && !m
                    .ast
                    .items
                    .iter()
                    .any(|it| it.span.start <= x.span.start && x.span.start < it.span.end)
        })
        .collect();
    let mut doctests = Vec::new();
    scan_tests(file, "<module>", &module_comments, &mut doctests);
    let mut items = Vec::new();
    let mut scanned = std::collections::HashSet::new();
    for item in &m.ast.items {
        let comments = attached(file, &m.comments, item.span.start);
        scanned.extend(comments.iter().map(|c| c.span.start));
        let name = item.kind.name();
        scan_tests(file, &name, &comments, &mut doctests);
        if let Some((kind, vis, span)) = item_info(item) {
            if vis.is_pub() {
                items.push(DocItem {
                    name,
                    kind: kind.into(),
                    signature: item_signature(c, item, file, module),
                    doc: doc_text(&comments),
                    span,
                    line: file.line_col(span.start).line,
                });
            }
        }
    }
    // Doc comments on members (trait methods, struct fields, constructors,
    // effect ops, impl methods) hold examples too (Fable rc2: they were
    // neither run nor counted). Each contiguous run of `///` lines not
    // attached to an item is named after the declaration that follows it.
    let members = member_starts(&m.ast.items);
    let mut run: Vec<&Comment> = Vec::new();
    let flush = |run: &mut Vec<&Comment>, doctests: &mut Vec<DocTest>| {
        if let Some(last) = run.last() {
            let end = last.span.end;
            let name = members.iter().filter(|(s, _)| *s >= end).min_by_key(|(s, _)| *s).map(|(_, n)| n.as_str()).unwrap_or("<module>");
            scan_tests(file, name, run, doctests);
        }
        run.clear();
    };
    for c in m.comments.iter().filter(|c| c.doc && c.text.starts_with("///") && !scanned.contains(&c.span.start)) {
        if let Some(last) = run.last() {
            let gap = file.slice(Span::new(last.span.end, c.span.start));
            if !gap.chars().all(char::is_whitespace) || gap.bytes().filter(|b| *b == b'\n').count() != 1 {
                flush(&mut run, &mut doctests);
            }
        }
        run.push(c);
    }
    flush(&mut run, &mut doctests);
    items.sort_by(|a, b| (&a.name, &a.kind, a.span).cmp(&(&b.name, &b.kind, b.span)));
    doctests.sort_by_key(|d| d.line);
    DocModule {
        name: if m.path.is_empty() {
            file.name.clone()
        } else {
            m.path.join("::")
        },
        summary: doc_text(&module_comments),
        items,
        doctests,
    }
}

pub fn extract_docs(c: &Checked) -> Vec<DocModule> {
    let mut modules: Vec<_> = c
        .resolved
        .modules
        .iter()
        .enumerate()
        .filter(|(_, m)| !m.is_std())
        .map(|(i, _)| extract_module(c, i))
        .collect();
    modules.sort_by(|a, b| a.name.cmp(&b.name));
    modules
}

fn sorted_items(m: &DocModule) -> Vec<&DocItem> {
    let mut items: Vec<_> = m.items.iter().collect();
    items.sort_by(|a, b| (&a.name, &a.kind, a.span).cmp(&(&b.name, &b.kind, b.span)));
    items
}

pub fn render_module_markdown(m: &DocModule) -> String {
    let mut out = format!("# Module `{}`\n\n{}\n\n", m.name, m.summary);
    for item in sorted_items(m) {
        let _ = write!(
            out,
            "## `{} {}`\n\n```ker\n{}\n```\n\n{}\n\n",
            item.kind, item.name, item.signature, item.doc
        );
    }
    out
}

pub fn html_escape(s: &str) -> String {
    let mut out = String::new();
    for ch in s.chars() {
        match ch {
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '&' => out.push_str("&amp;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            x => out.push(x),
        }
    }
    out
}

pub fn render_module_html(m: &DocModule) -> String {
    let mut out = format!("<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\"><title>{} — Ker Docs</title></head><body>\n<h1>{}</h1>\n<pre>{}</pre>\n", html_escape(&m.name), html_escape(&m.name), html_escape(&m.summary));
    for item in sorted_items(m) {
        let _ = writeln!(
            out,
            "<section><h2>{} {}</h2><pre><code>{}</code></pre><pre>{}</pre></section>",
            html_escape(&item.kind),
            html_escape(&item.name),
            html_escape(&item.signature),
            html_escape(&item.doc)
        );
    }
    out.push_str("</body></html>\n");
    out
}

pub fn extract_doc_tests(m: &DocModule) -> &[DocTest] {
    &m.doctests
}

/// Compile and execute examples in an isolated capture host. Examples may be
/// complete programs or statement sequences (wrapped in a test).
pub fn run_doctests(m: &DocModule) -> Vec<DocTestResult> {
    run_doctests_with(m, &driver::no_loader)
}

/// The per-example time limit: `KER_DOCTEST_TIMEOUT_SECS`, default 10 s.
fn doctest_timeout() -> std::time::Duration {
    let secs = std::env::var("KER_DOCTEST_TIMEOUT_SECS").ok().and_then(|s| s.trim().parse::<u64>().ok()).filter(|s| *s > 0).unwrap_or(10);
    std::time::Duration::from_secs(secs)
}

/// Run one compiled example's tests, `main` or top-level constants.
fn run_snippet(program: &crate::core_ir::Program, sources: &crate::span::SourceMap, opts: &crate::eval::TestOptions) -> Result<(), String> {
    let has_tests = program.tests.iter().any(|t| opts.covers_source(program, t.source))
        || program.props.iter().any(|p| opts.covers_source(program, p.source));
    if has_tests {
        let report = crate::eval::run_tests(program, opts);
        if !report.ok() {
            return Err(report.render(&program.sources, Some(sources)));
        }
    }
    if program.entry.is_some() || !has_tests {
        crate::eval::run_doc_example(program, opts).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Alias of [`run_doctests_with`]. The loader resolves
/// the examples' `use` of sibling modules and packages.
pub fn run_doctests_with_loader(m: &DocModule, loader: &ModuleLoader<'_>) -> Vec<DocTestResult> {
    run_doctests_with(m, loader)
}

pub fn run_doctests_with(m: &DocModule, loader: &ModuleLoader<'_>) -> Vec<DocTestResult> {
    run_doctests_with_foreign(m, loader, &Default::default(), None)
}

pub(crate) fn run_doctests_with_foreign(
    m: &DocModule,
    loader: &ModuleLoader<'_>,
    foreign: &crate::ffi::ForeignPolicy,
    scope: Option<&crate::pkg::scope::ScopePolicy>,
) -> Vec<DocTestResult> {
    // A Markdown page's examples are re-read with this module's fence
    // parser, so `.md` files get the same fence rules (`~~~`, longer
    // fences, attributes, unterminated fences) whoever built the module.
    let reparsed = (m.items.is_empty() && m.name.to_ascii_lowercase().ends_with(".md"))
        .then(|| std::fs::read_to_string(&m.name).ok())
        .flatten()
        .map(|text| markdown_doctests(&m.name, &text));
    reparsed
        .as_ref()
        .unwrap_or(&m.doctests)
        .iter()
        .map(|test| {
            let result = |status, message: String| DocTestResult {
                test: test.clone(),
                status,
                message,
            };
            if test.mode == DocTestMode::Ignore {
                return result(DocTestStatus::Skipped, "ignored".into());
            }
            if test.mode == DocTestMode::Malformed {
                return result(DocTestStatus::Fail, test.source.clone());
            }
            let name = format!("{}:{}:{}", test.file, test.line, test.block_index);
            let mut next = 0;
            let parsed =
                crate::parser::parse_module(&test.source, crate::span::SourceId(0), &mut next);
            let wrapper = format!("test \"doctest\" {{ let _ = {{\n{}\n}} }}", test.source);
            // Statement snippets can begin with let, which parses as a top-level
            // constant until an expression or assert is encountered. Retry a test
            // body only when the snippet is not a complete valid module.
            let text = if parsed.module.items.is_empty() {
                wrapper
            } else if parsed.diagnostics.iter().any(|d| d.is_error())
                && parsed
                    .module
                    .items
                    .iter()
                    .all(|i| matches!(i.kind, ItemKind::Let(_)))
            {
                let wrapped =
                    crate::parser::parse_module(&wrapper, crate::span::SourceId(0), &mut next);
                if wrapped.diagnostics.iter().any(|d| d.is_error()) {
                    test.source.clone()
                } else {
                    wrapper
                }
            } else {
                test.source.clone()
            };
            let mut checked = driver::check_with_foreign(
                driver::load(&name, &text, loader),
                driver::CheckOptions {
                    strict: true,
                    ..Default::default()
                },
                foreign,
            );
            driver::check_backend(&mut checked);
            if test.mode == DocTestMode::CompileFail {
                return if checked.ok() {
                    result(DocTestStatus::Fail, "expected compilation failure".into())
                } else {
                    result(DocTestStatus::Pass, checked.render())
                };
            }
            if !checked.ok() {
                return result(DocTestStatus::Fail, checked.render());
            }
            // In a package, an example runs confined to the `ker.caps` grants.
            let lowered = match scope {
                Some(policy) => crate::pkg::scope::lower_confined(&checked, policy, false, false, &[]),
                None => crate::lower::lower_program(&checked),
            };
            if test.mode == DocTestMode::NoRun {
                return match lowered {
                    Ok(_) => result(DocTestStatus::Pass, "compiled (no_run)".into()),
                    Err(ds) => result(DocTestStatus::Fail, ds.iter().map(|d| d.render(&checked.sources)).collect::<Vec<_>>().join("\n")),
                };
            }
            let program = match lowered {
                Ok(p) => p,
                Err(ds) => {
                    return result(
                        DocTestStatus::Fail,
                        ds.iter()
                            .map(|d| d.render(&checked.sources))
                            .collect::<Vec<_>>()
                            .join("\n"),
                    )
                }
            };
            // Run on a detached worker so a snippet that never finishes
            // fails this one doctest after the timeout instead of hanging
            // the whole `ker doc --test` run (Fable F-H1).
            let topts = crate::eval::TestOptions {
                file: Some(name.clone()),
                replay: crate::eval::Replay::None,
                source_prefixes: vec![name],
                ..Default::default()
            };
            let sources = checked.sources.clone();
            let (tx, rx) = std::sync::mpsc::channel();
            let worker = std::thread::Builder::new().name("ker-doctest".into()).spawn(move || {
                let _ = tx.send(run_snippet(&program, &sources, &topts));
            });
            if let Err(e) = worker {
                return result(DocTestStatus::Fail, format!("cannot start the doctest worker: {}", e));
            }
            let limit = doctest_timeout();
            match rx.recv_timeout(limit) {
                Ok(Ok(())) => result(DocTestStatus::Pass, String::new()),
                Ok(Err(message)) => result(DocTestStatus::Fail, message),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => result(
                    DocTestStatus::Fail,
                    format!("E_DOCTEST_TIMEOUT: the example did not finish within {} s.", limit.as_secs()),
                ),
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    result(DocTestStatus::Fail, "the example's evaluator stopped without a result (internal panic).".into())
                }
            }
        })
        .collect()
}
