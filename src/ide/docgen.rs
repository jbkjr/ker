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
    let mut fence: Option<(Option<DocTestMode>, usize, String)> = None;
    let mut index = 0;
    for c in comments {
        let text = comment_line(c);
        let trimmed = text.trim();
        if let Some((mode, line, src)) = &mut fence {
            if trimmed == "```" {
                if let Some(mode) = *mode {
                    out.push(DocTest {
                        file: file.name.clone(),
                        item: item.into(),
                        block_index: index,
                        line: *line,
                        source: std::mem::take(src),
                        mode,
                    });
                    index += 1;
                }
                fence = None;
            } else {
                src.push_str(text);
                src.push('\n');
            }
        } else if let Some(tag) = trimmed.strip_prefix("```") {
            let mode = match tag.trim() {
                "ker" => Some(DocTestMode::Run),
                "ker,ignore" => Some(DocTestMode::Ignore),
                "ker,compile_fail" => Some(DocTestMode::CompileFail),
                _ => None,
            };
            fence = Some((mode, file.line_col(c.span.start).line, String::new()));
        }
    }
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
    for item in &m.ast.items {
        let comments = attached(file, &m.comments, item.span.start);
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

pub fn run_doctests_with(m: &DocModule, loader: &ModuleLoader<'_>) -> Vec<DocTestResult> {
    m.doctests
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
            let name = format!("{}:{}:{}", test.file, test.line, test.block_index);
            let mut next = 0;
            let parsed =
                crate::parser::parse_module(&test.source, crate::span::SourceId(0), &mut next);
            let wrapper = format!("test \"doctest\" {{\n{}\n}}", test.source);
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
            let checked = driver::check_with(
                driver::load(&name, &text, loader),
                driver::CheckOptions {
                    strict: true,
                    ..Default::default()
                },
            );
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
            let program = match crate::lower::lower_program(&checked) {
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
            if !program.tests.is_empty() || !program.props.is_empty() {
                let report = crate::eval::run_tests(&program, &Default::default());
                if !report.ok() {
                    return result(
                        DocTestStatus::Fail,
                        report.render(&program.sources, Some(&checked.sources)),
                    );
                }
            }
            if program.entry.is_some() {
                if let Err(e) =
                    crate::eval::run_main_with(&program, &mut crate::host::CaptureHost::new())
                {
                    return result(DocTestStatus::Fail, e.to_string());
                }
            } else if program.tests.is_empty() && program.props.is_empty() {
                // A declaration-only example still evaluates its top-level constants.
                if let Err(e) = crate::eval::init_globals_only(&program) {
                    return result(DocTestStatus::Fail, e.to_string());
                }
            }
            result(DocTestStatus::Pass, String::new())
        })
        .collect()
}
