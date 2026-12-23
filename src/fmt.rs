//! Canonical, deterministic, comment-preserving formatter.
//!
//! The output depends only on the AST and on where comments sit relative to
//! AST anchors (items, statements, arms, clauses, block ends), so
//! `fmt(fmt(s)) == fmt(s)`. The AST itself is never changed, so semantic
//! hashes are identical before and after formatting.

use crate::ast::*;
use crate::diag::Diagnostic;
use crate::lexer::Comment;
use crate::parser::parse_module;
use crate::span::SourceId;

/// A singleton needs the comma in source, diagnostics and both backends'
/// `show` output. Function parameter lists never use this suffix.
pub(crate) fn tuple_end(arity: usize) -> &'static str {
    if arity == 1 { ",)" } else { ")" }
}

/// Format a source file. Fails (with the parse errors) on invalid input.
pub fn format_source(src: &str) -> Result<String, Vec<Diagnostic>> {
    let mut next = 0;
    let parsed = parse_module(src, SourceId(0), &mut next);
    if parsed.diagnostics.iter().any(|d| d.is_error()) {
        return Err(parsed.diagnostics);
    }
    Ok(format_module(&parsed.module, &parsed.comments, src))
}

/// `Ok(true)` when `src` is already canonically formatted.
pub fn check_formatted(src: &str) -> Result<bool, Vec<Diagnostic>> {
    Ok(format_source(src)? == src)
}

/// v1.2: the `extern "C"` block an item was declared in.
fn extern_block_of(item: &Item) -> Option<&ExternBlock> {
    match &item.kind {
        ItemKind::Fn(f) => f.ext.as_ref().map(|x| &x.block),
        ItemKind::Type(t) => t.ext.as_ref().map(|x| &x.block),
        _ => None,
    }
}

pub fn format_module(m: &Module, comments: &[Comment], src: &str) -> String {
    let mut p = Printer::new(comments, src);
    let mut prev_use = false;
    let mut i = 0;
    while i < m.items.len() {
        let item = &m.items[i];
        let is_use = matches!(item.kind, ItemKind::Use(_));
        if i > 0 && !(prev_use && is_use) {
            p.pending_blank = true;
        }
        // v1.2: consecutive declarations of one `extern "C"` block print
        // as that block again.
        if let Some(block) = extern_block_of(item) {
            let mut j = i;
            while j < m.items.len() && extern_block_of(&m.items[j]).map(|b| b.span) == Some(block.span) {
                j += 1;
            }
            p.comments_before(block.span.start);
            if p.blank_between(p.last_end, block.span.start) && !p.out.is_empty() {
                p.pending_blank = true;
            }
            p.newline();
            p.w(block.vis.prefix());
            p.w("extern ");
            p.w(&escape_source_string(&block.abi));
            p.w(" {");
            p.last_end = p.last_end.max(block.abi_span.end);
            p.indent += 2;
            for (k, it) in m.items[i..j].iter().enumerate() {
                p.element_line(it.span.start, k == 0);
                p.extern_item(it, block.vis);
                p.trailing_comment(it.span.end);
            }
            p.comments_before(block.span.end.saturating_sub(1));
            p.indent -= 2;
            p.newline();
            p.w("}");
            p.trailing_comment(block.span.end);
            prev_use = false;
            i = j;
            continue;
        }
        p.comments_before(item.span.start);
        if p.blank_between(p.last_end, item.span.start) && !p.out.is_empty() {
            p.pending_blank = true;
        }
        p.newline();
        p.item(item);
        // Outside a block, a newline doesn't stop a bare `return` from
        // consuming the next item.
        if let ItemKind::Let(l) = &item.kind {
            if m.items.get(i + 1).is_some() && ends_in_bare_return(&l.value) {
                p.w(";");
            }
        }
        p.trailing_comment(item.span.end);
        prev_use = is_use;
        i += 1;
    }
    p.comments_before(usize::MAX);
    let mut out = p.out.trim_end().to_string();
    out.push('\n');
    if out.trim().is_empty() {
        return String::new();
    }
    out
}

pub fn type_to_string(t: &TypeExpr) -> String {
    let mut p = Printer::new(&[], "");
    p.ty(t);
    p.out
}

pub fn row_to_string(r: &RowExpr) -> String {
    let mut p = Printer::new(&[], "");
    p.row(r);
    p.out
}

pub fn expr_to_string(e: &Expr) -> String {
    let mut p = Printer::new(&[], "");
    p.expr(e, 0);
    p.out
}

pub fn pat_to_string(pat: &Pat) -> String {
    let mut p = Printer::new(&[], "");
    p.pat(pat);
    p.out
}

/// Signature line of a function (no body, no contracts; attributes inline).
pub fn fn_signature(f: &FnDecl) -> String {
    let mut p = Printer::new(&[], "");
    p.fn_header(f, false);
    p.out
}

/// Is `t` the plain type `Unit` (the implied result of `fn f() ! E`)?
fn is_unit_name(t: &TypeExpr) -> bool {
    matches!(t, TypeExpr::Named { path, args, .. } if path.qual.is_empty() && path.name == "Unit" && args.is_empty())
}

pub fn escape_string(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// A string literal as Ker source: like [`escape_string`] but with literal
/// braces doubled (`{{`, `}}`), since `{` starts an interpolation.
pub fn escape_source_string(s: &str) -> String {
    let mut out = String::from("\"");
    push_source_str(&mut out, s);
    out.push('"');
    out
}

fn push_source_str(out: &mut String, s: &str) {
    for c in s.chars() {
        match c {
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '{' => out.push_str("{{"),
            '}' => out.push_str("}}"),
            c => out.push(c),
        }
    }
}

/// Would `e`, printed in an `if`/`while`/`for`/`match`/`handle` head, expose
/// a struct literal whose `{` the parser would take for the body? Such a
/// head is printed in parentheses.
fn exposes_struct_lit(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::StructLit { .. } => true,
        ExprKind::Binary(_, l, r) => exposes_struct_lit(l) || exposes_struct_lit(r),
        ExprKind::Unary(_, x)
        | ExprKind::Try(x)
        | ExprKind::Field(x, ..)
        | ExprKind::Index(x, _)
        | ExprKind::Call(x, _)
        | ExprKind::Assert(x)
        | ExprKind::Comprehension { body: x, generator: true, .. } => exposes_struct_lit(x),
        ExprKind::Return(Some(x)) => exposes_struct_lit(x),
        _ => false,
    }
}

/// A trailing bare `return` greedily parses a following expression token
/// (such as `{` after a head, `:` in a dict/ascription, or a following
/// contract/item when newlines do not end expressions).
fn ends_in_bare_return(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Return(None) => true,
        ExprKind::Return(Some(x))
        | ExprKind::Assert(x)
        | ExprKind::Comprehension { body: x, generator: true, .. } => ends_in_bare_return(x),
        _ => false,
    }
}

fn head_needs_parens(e: &Expr) -> bool {
    exposes_struct_lit(e) || ends_in_bare_return(e)
}

/// A trailing constructor can consume the following function body as a struct literal.
fn ends_in_ctor(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Ctor(_) => true,
        ExprKind::Binary(_, _, x) | ExprKind::Unary(_, x) | ExprKind::Assert(x) | ExprKind::Return(Some(x))
        | ExprKind::Comprehension { body: x, generator: true, .. } => ends_in_ctor(x),
        _ => false,
    }
}

/// In match arms newlines don't prevent a call or subtraction after a block.
fn continues_arm(pat: &Pat) -> bool {
    match &pat.kind {
        PatKind::Unit | PatKind::Tuple(_) => true,
        PatKind::Int(i) => *i < 0,
        PatKind::Float(f) => f.is_sign_negative(),
        PatKind::As(_, inner) => continues_arm(inner),
        _ => false,
    }
}

pub fn float_literal(f: f64) -> String {
    let s = format!("{:?}", f);
    if s.contains('.') || s.contains('e') || s.contains("inf") || s.contains("NaN") {
        s
    } else {
        format!("{}.0", s)
    }
}

fn field_def_to_string(f: &FieldDef) -> String {
    let default = f.default.as_ref().map(|d| format!(" = {}", expr_to_string(d))).unwrap_or_default();
    format!("{}{}: {}{}", meta_attrs_text(&f.attrs), f.name, type_to_string(&f.ty), default)
}

/// `@a(...) @b ` (with a trailing space) or `""`.
fn meta_attrs_text(attrs: &[MetaAttr]) -> String {
    attrs.iter().map(|a| a.to_text() + " ").collect()
}

/// ` derive(A, B)` or `""`.
fn derive_text(derives: &[Path]) -> String {
    if derives.is_empty() {
        return String::new();
    }
    format!(" derive({})", derives.iter().map(|p| p.to_text()).collect::<Vec<_>>().join(", "))
}

const INLINE_BLOCK_MAX: usize = 60;
const INLINE_LINE_MAX: usize = 80;
/// A function signature longer than this is wrapped, one parameter per line.
const SIGNATURE_MAX: usize = 95;

struct Printer<'a> {
    out: String,
    indent: usize,
    single_line: bool,
    comments: &'a [Comment],
    next: usize,
    src: &'a str,
    pending_blank: bool,
    last_end: usize,
}

impl<'a> Printer<'a> {
    fn new(comments: &'a [Comment], src: &'a str) -> Printer<'a> {
        Printer { out: String::new(), indent: 0, single_line: false, comments, next: 0, src, pending_blank: false, last_end: 0 }
    }

    fn w(&mut self, s: &str) {
        self.out.push_str(s);
    }

    fn newline(&mut self) {
        while self.out.ends_with(' ') {
            self.out.pop();
        }
        if self.single_line {
            self.w(" ");
            return;
        }
        if !self.out.is_empty() {
            self.out.push('\n');
            if self.pending_blank && !self.out.ends_with("\n\n") {
                self.out.push('\n');
            }
        }
        self.pending_blank = false;
        for _ in 0..self.indent {
            self.out.push(' ');
        }
    }

    /// True if the whitespace run immediately before `to` (within `from..to`)
    /// contains an empty line. Scanning backwards stops at any intervening
    /// declaration header so a blank line before an item cannot leak inside it.
    fn blank_between(&self, from: usize, to: usize) -> bool {
        let bytes = self.src.as_bytes();
        let to = to.min(bytes.len());
        if from >= to {
            return false;
        }
        let mut newlines = 0;
        for &b in bytes[from..to].iter().rev() {
            match b {
                b'\n' => {
                    newlines += 1;
                    if newlines >= 2 {
                        return true;
                    }
                }
                b' ' | b'\t' | b'\r' => {}
                _ => break,
            }
        }
        false
    }

    fn has_comment_in(&self, start: usize, end: usize) -> bool {
        self.comments[self.next..].iter().any(|c| c.span.start >= start && c.span.start < end)
    }

    /// Emit every not-yet-printed comment starting before `pos` on its own line.
    fn comments_before(&mut self, pos: usize) {
        while self.next < self.comments.len() && self.comments[self.next].span.start < pos {
            let c = self.comments[self.next].clone();
            if self.blank_between(self.last_end, c.span.start) {
                self.pending_blank = true;
            }
            self.newline();
            self.w(c.text.trim_end());
            self.last_end = c.span.end;
            self.next += 1;
        }
    }

    /// Attach a comment that starts on the same source line after `end`.
    /// `end`, or just past a `,`/`;` separator that follows it on the same
    /// line (separators are optional now, so never skip a newline).
    fn past_sep(&self, end: usize) -> usize {
        let bytes = self.src.as_bytes();
        let mut i = end;
        while i < bytes.len() && (bytes[i] == b' ' || bytes[i] == b'\t') {
            i += 1;
        }
        if i < bytes.len() && (bytes[i] == b',' || bytes[i] == b';') {
            i + 1
        } else {
            end
        }
    }

    fn trailing_comment(&mut self, end: usize) {
        self.last_end = self.last_end.max(end);
        if self.next < self.comments.len() {
            let c = &self.comments[self.next];
            // `let b = 2; a // b` belongs to `a`, even on the same line.
            let gap = self.src.get(end..c.span.start);
            if gap.is_some_and(|s| s.bytes().all(|b| matches!(b, b' ' | b'\t' | b'\r' | b';' | b','))) {
                let text = c.text.trim_end().to_string();
                let cend = c.span.end;
                self.w(" ");
                self.w(&text);
                self.last_end = cend;
                self.next += 1;
            }
        }
    }

    /// Start a new element line, preserving one blank line from the source.
    fn element_line(&mut self, start: usize, first: bool) {
        self.comments_before(start);
        if !first && self.blank_between(self.last_end, start) {
            self.pending_blank = true;
        }
        self.newline();
    }

    fn sub(&self) -> Printer<'a> {
        Printer { single_line: self.single_line, ..Printer::new(&[], "") }
    }

    fn inline_expr(&self, e: &Expr) -> String {
        let mut p = self.sub();
        p.expr(e, 0);
        p.out
    }

    // -----------------------------------------------------------------------
    // Items

    fn item(&mut self, item: &Item) {
        match &item.kind {
            ItemKind::Use(u) => {
                self.w(u.vis.prefix());
                self.w("use ");
                self.w(&u.path.join("::"));
                if !u.items.is_empty() {
                    self.w("::{");
                    let names: Vec<&str> = u.items.iter().map(|(n, _)| n.as_str()).collect();
                    self.w(&names.join(", "));
                    self.w("}");
                }
            }
            ItemKind::Type(t) => {
                self.w(t.vis.prefix());
                if t.opaque {
                    self.w("opaque ");
                }
                self.w("type ");
                self.w(&t.name);
                self.type_params(&t.params);
                let variants: Vec<String> = t
                    .variants
                    .iter()
                    .map(|v| {
                        let mut s = meta_attrs_text(&v.attrs) + &v.name;
                        match &v.fields {
                            VariantFields::Tuple(fs) if !fs.is_empty() => {
                                s.push('(');
                                s.push_str(&fs.iter().map(type_to_string).collect::<Vec<_>>().join(", "));
                                s.push(')');
                            }
                            VariantFields::Tuple(_) => {}
                            VariantFields::Named(fs) if fs.is_empty() => s.push_str(" {}"),
                            VariantFields::Named(fs) => {
                                s.push_str(" { ");
                                s.push_str(&fs.iter().map(field_def_to_string).collect::<Vec<_>>().join(", "));
                                s.push_str(" }");
                            }
                        }
                        s
                    })
                    .collect();
                let derive = derive_text(&t.derives);
                let one_line = format!(" = {}{}", variants.join(" | "), derive);
                let body_end = if !t.derives.is_empty() {
                    if t.invariants.is_empty() {
                        item.span.end
                    } else {
                        t.derives.last().unwrap().span.end
                    }
                } else {
                    t.variants.last().map(|v| v.span.end).unwrap_or(item.span.end)
                };
                let comment_free = !self.has_comment_in(item.span.start, body_end);
                if self.out.lines().last().map(|l| l.len()).unwrap_or(0) + one_line.len() <= INLINE_LINE_MAX && comment_free {
                    self.w(&one_line);
                    self.invariants(&t.invariants);
                } else {
                    self.w(" =");
                    self.indent += 2;
                    for (v, text) in t.variants.iter().zip(&variants) {
                        self.comments_before(v.span.end);
                        self.newline();
                        self.w("| ");
                        self.w(text);
                        self.trailing_comment(v.span.end);
                    }
                    self.comments_before(body_end);
                    if !t.derives.is_empty() {
                        self.newline();
                        self.w(derive.trim_start());
                    }
                    self.indent -= 2;
                    self.invariants(&t.invariants);
                }
            }
            ItemKind::Struct(st) => {
                self.w(st.vis.prefix());
                if st.opaque {
                    self.w("opaque ");
                }
                self.w("struct ");
                self.w(&st.name);
                self.type_params(&st.params);
                let fields: Vec<String> = st.fields.iter().map(field_def_to_string).collect();
                let one_line = if fields.is_empty() { " {}".to_string() } else { format!(" {{ {} }}", fields.join(", ")) };
                let body_end = st.body_span.end;
                let comment_free = !self.has_comment_in(item.span.start, body_end);
                // A field whose default spans lines (a block) always puts the
                // struct one field per line, printed by the printer itself so
                // the block is indented and keeps its comments in place
                // (Fable F-M7: `fmt` must be idempotent).
                let multiline_field = fields.iter().any(|t| t.contains('\n'));
                if comment_free
                    && (fields.is_empty()
                        || (!multiline_field && self.out.lines().last().map(|l| l.len()).unwrap_or(0) + one_line.len() <= INLINE_LINE_MAX))
                {
                    self.w(&one_line);
                } else {
                    self.w(" {");
                    self.indent += 2;
                    for f in &st.fields {
                        self.comments_before(f.span.start);
                        self.newline();
                        self.field_def(f);
                        self.w(",");
                        self.trailing_comment(self.past_sep(f.span.end));
                    }
                    self.comments_before(body_end);
                    self.indent -= 2;
                    self.newline();
                    self.w("}");
                }
                self.w(&derive_text(&st.derives));
                self.invariants(&st.invariants);
            }
            ItemKind::Row(r) => {
                self.w(r.vis.prefix());
                self.w("alias ");
                self.w(&r.name);
                self.type_params(&r.params);
                self.w(" = {");
                self.row_contents(&r.row);
                self.w("}");
            }
            ItemKind::Alias(a) => {
                self.w(a.vis.prefix());
                self.w("alias ");
                self.w(&a.name);
                self.type_params(&a.params);
                self.w(" = ");
                // At the start of an alias, only `{field: ...}` is unambiguously a record.
                let wrap = matches!(&a.ty, TypeExpr::Record { fields, .. } if fields.is_empty());
                if wrap {
                    self.w("(");
                }
                self.ty(&a.ty);
                if wrap {
                    self.w(")");
                }
            }
            ItemKind::Effect(e) => {
                self.w(e.vis.prefix());
                if e.is_cap {
                    self.w("cap ");
                }
                self.w("effect ");
                self.w(&e.name);
                self.type_params(&e.params);
                self.op_list(&e.ops, &e.laws, item.span.end);
            }
            ItemKind::Trait(t) => {
                self.w(t.vis.prefix());
                self.w("trait ");
                self.w(&t.name);
                self.w("[");
                self.w(&t.param);
                self.w("]");
                if !t.supertraits.is_empty() {
                    self.w(" : ");
                    for (i, b) in t.supertraits.iter().enumerate() {
                        if i > 0 {
                            self.w(", ");
                        }
                        self.bound(b);
                    }
                }
                if t.assoc_types.is_empty() && t.methods.is_empty() && t.laws.is_empty() && !self.has_comment_in(self.last_end, item.span.end) {
                    self.w(" {}");
                } else {
                    self.w(" {");
                    self.indent += 2;
                    for (n, sp) in &t.assoc_types {
                        self.comments_before(sp.start);
                        self.newline();
                        self.w("type ");
                        self.w(n);
                        self.trailing_comment(sp.end);
                    }
                    for m in &t.methods {
                        self.comments_before(m.span.start);
                        self.newline();
                        self.attrs(&m.attrs);
                        if m.is_total {
                            self.w("total ");
                        }
                        self.w("fn ");
                        self.op_sig_body(m);
                        if let Some(b) = &m.default_body {
                            self.w(" ");
                            self.block_multiline(b);
                        }
                        self.trailing_comment(m.span.end);
                    }
                    self.laws(&t.laws, !t.methods.is_empty() || !t.assoc_types.is_empty());
                    self.comments_before(item.span.end);
                    self.indent -= 2;
                    self.newline();
                    self.w("}");
                }
            }
            ItemKind::Impl(i) => {
                for u in &i.unlawful {
                    self.w("@unlawful(");
                    if let Some((l, _)) = &u.law {
                        self.w(l);
                        self.w(", ");
                    }
                    self.w(&escape_source_string(&u.reason));
                    self.w(")");
                    self.newline();
                }
                self.w("impl ");
                self.w(&i.trait_name.to_text());
                self.w("[");
                self.ty(&i.ty);
                self.w("]");
                self.bounds(&i.bounds);
                self.w(" {");
                self.indent += 2;
                for (n, t, sp) in &i.assoc_types {
                    self.comments_before(sp.start);
                    self.newline();
                    self.w("type ");
                    self.w(n);
                    self.w(" = ");
                    self.ty(t);
                    self.trailing_comment(self.past_sep(sp.end));
                }
                for (k, m) in i.methods.iter().enumerate() {
                    if k > 0 || !i.assoc_types.is_empty() {
                        self.pending_blank = true;
                    }
                    self.comments_before(m.span.start);
                    self.newline();
                    self.fn_decl(m);
                    self.trailing_comment(m.span.end);
                }
                self.comments_before(item.span.end);
                self.indent -= 2;
                self.newline();
                self.w("}");
            }
            ItemKind::Fn(f) => self.fn_decl(f),
            ItemKind::Let(l) => {
                self.w(l.vis.prefix());
                self.w("let ");
                self.w(&l.name);
                if let Some(t) = &l.ty {
                    self.w(": ");
                    self.ty(t);
                }
                self.w(" = ");
                self.expr(&l.value, 0);
            }
            ItemKind::Test(t) => match &t.laws {
                Some(b) => {
                    self.w("test laws ");
                    self.w(&b.effect.to_text());
                    if !b.args.is_empty() {
                        self.w("[");
                        for (k, a) in b.args.iter().enumerate() {
                            if k > 0 {
                                self.w(", ");
                            }
                            self.ty(a);
                        }
                        self.w("]");
                    }
                    self.w(" for ");
                    self.w(&b.handler.to_text());
                    self.w(&b.observe.suffix());
                }
                None => {
                    self.w(if t.itest { "itest " } else { "test " });
                    self.w(&escape_source_string(&t.name));
                    self.w(" ");
                    self.block_multiline(&t.body);
                }
            },
            ItemKind::Prop(pr) => {
                self.w("test ");
                self.w(&escape_source_string(&pr.name));
                self.w(" (");
                self.params(&pr.params);
                self.w(") ");
                self.block_multiline(&pr.body);
            }
        }
    }

    fn type_params(&mut self, params: &[String]) {
        if !params.is_empty() {
            self.w("[");
            self.w(&params.join(", "));
            self.w("]");
        }
    }

    fn invariants(&mut self, invs: &[Invariant]) {
        if invs.is_empty() {
            return;
        }
        self.indent += 2;
        for inv in invs {
            self.comments_before(inv.span.start);
            self.newline();
            if inv.is_spec {
                self.w("spec invariant ");
            } else {
                self.w("invariant ");
            }
            self.expr_parenthesized_if(ends_in_bare_return(&inv.expr), &inv.expr);
            self.trailing_comment(inv.span.end);
        }
        self.indent -= 2;
    }

    fn attrs(&mut self, attrs: &[Attr]) {
        for a in attrs {
            self.w(&a.to_text());
            self.w(" ");
        }
    }

    /// `law` items at the end of a trait or effect body (a blank line
    /// separates them from the methods or operations).
    fn laws(&mut self, laws: &[LawDecl], after_members: bool) {
        for (k, l) in laws.iter().enumerate() {
            if k == 0 && after_members {
                self.pending_blank = true;
            }
            self.comments_before(l.span.start);
            self.newline();
            self.w("law ");
            self.w(&l.name);
            self.w("(");
            self.params(&l.params);
            self.w(")");
            if let Some(r) = &l.requires {
                self.w(" requires ");
                self.head(r);
            }
            self.w(" ");
            self.block_auto(&l.body);
            if let Some(rhs) = &l.rhs {
                self.w(" == ");
                self.block_auto(rhs);
            }
            self.trailing_comment(self.past_sep(l.span.end));
        }
    }

    fn op_list(&mut self, ops: &[OpSig], laws: &[LawDecl], end: usize) {
        let comment_free = !self.has_comment_in(self.last_end, end);
        if ops.is_empty() && laws.is_empty() && comment_free {
            self.w(" {}");
            return;
        }
        // A one-operation effect fits on one line: `effect Meter { tail tick() -> Unit }`.
        if ops.len() == 1 && laws.is_empty() && comment_free {
            let mut p = self.sub();
            p.op_sig(&ops[0]);
            let line = format!(" {{ {} }}", p.out);
            if self.out.lines().last().map(|l| l.len()).unwrap_or(0) + line.len() <= INLINE_LINE_MAX {
                self.w(&line);
                self.last_end = self.last_end.max(end);
                return;
            }
        }
        self.w(" {");
        self.indent += 2;
        for op in ops {
            self.comments_before(op.span.start);
            self.newline();
            self.op_sig(op);
            self.trailing_comment(self.past_sep(op.span.end));
        }
        self.laws(laws, !ops.is_empty());
        self.comments_before(end);
        self.indent -= 2;
        self.newline();
        self.w("}");
    }

    fn op_sig(&mut self, op: &OpSig) {
        self.attrs(&op.attrs);
        if let Some(m) = op.modifier {
            let s = m.as_str();
            if !s.is_empty() {
                self.w(s);
                self.w(" ");
            }
        }
        self.op_sig_body(op);
    }

    /// `[@attrs] name: T [= default]`, the default printed in place.
    fn field_def(&mut self, f: &FieldDef) {
        self.w(&meta_attrs_text(&f.attrs));
        self.w(&f.name);
        self.w(": ");
        self.ty(&f.ty);
        if let Some(d) = &f.default {
            self.w(" = ");
            self.expr(d, 0);
        }
    }

    fn op_sig_body(&mut self, op: &OpSig) {
        self.w(&op.name);
        self.w("(");
        for (i, (n, t)) in op.params.iter().enumerate() {
            if i > 0 {
                self.w(", ");
            }
            self.w(n);
            self.w(": ");
            self.ty(t);
            if let Some(Some(d)) = op.defaults.get(i) {
                self.w(" = ");
                self.expr(d, 0);
            }
        }
        self.w(")");
        self.w(" -> ");
        self.ret_ty(&op.ret, op.row.is_some());
        if let Some(r) = &op.row {
            self.w(" ! ");
            self.row(r);
        }
    }

    fn bounds(&mut self, bounds: &[Bound]) {
        if bounds.is_empty() {
            return;
        }
        self.w(" where ");
        for (i, b) in bounds.iter().enumerate() {
            if i > 0 {
                self.w(", ");
            }
            self.bound(b);
        }
    }

    fn bound(&mut self, b: &Bound) {
        self.w(&b.trait_name.to_text());
        self.w("[");
        self.ty(&b.ty);
        for (n, t, _) in &b.assoc_eqs {
            self.w(", ");
            self.w(n);
            self.w(" = ");
            self.ty(t);
        }
        self.w("]");
    }

    fn params(&mut self, params: &[Param]) {
        for (i, p) in params.iter().enumerate() {
            if i > 0 {
                self.w(", ");
            }
            if p.out {
                self.w("out ");
            }
            match &p.pat {
                Some(pat) => self.pat(pat),
                None => self.w(&p.name),
            }
            if let Some(t) = &p.ty {
                self.w(": ");
                self.ty(t);
            }
            if let Some(d) = &p.default {
                self.w(" = ");
                self.expr(d, 0);
            }
        }
    }

    /// `[@attrs] [pub] [total] fn name(params) [-> Ret] [! row] [where ...]`.
    /// With `own_line`, each attribute goes on its own line above `fn`, and
    /// a signature longer than [`SIGNATURE_MAX`] puts one parameter per line.
    fn fn_header(&mut self, f: &FnDecl, own_line: bool) {
        // Attributes share one line above the `fn` (inline where a nested
        // signature has no line of its own).
        for (i, a) in f.attrs.iter().enumerate() {
            if i > 0 {
                self.w(" ");
            }
            self.w(&a.to_text());
        }
        if !f.attrs.is_empty() {
            if own_line {
                self.newline();
            } else {
                self.w(" ");
            }
        }
        self.w(f.vis.prefix());
        if f.is_total {
            self.w("total ");
        }
        self.w("fn ");
        self.w(&f.name);
        let mut params = self.sub();
        params.params(&f.params);
        let mut rest = self.sub();
        rest.fn_ret_row(f);
        rest.bounds(&f.bounds);
        let line = self.out.lines().last().map(|l| l.len()).unwrap_or(0) + params.out.len() + rest.out.len() + 2;
        if own_line && line > SIGNATURE_MAX && !f.params.is_empty() {
            self.w("(");
            self.indent += 2;
            for p in &f.params {
                self.newline();
                self.params(std::slice::from_ref(p));
                self.w(",");
            }
            self.indent -= 2;
            self.newline();
            self.w(")");
        } else {
            self.w("(");
            self.w(&params.out);
            self.w(")");
        }
        self.w(&rest.out);
    }

    /// Print a return type, parenthesizing a function type when an outer
    /// effect row follows so `! row` does not bind to the inner arrow.
    fn ret_ty(&mut self, t: &TypeExpr, has_row: bool) {
        let wrap = matches!(t, TypeExpr::Fn { .. }) && has_row;
        if wrap {
            self.w("(");
        }
        self.ty(t);
        if wrap {
            self.w(")");
        }
    }

    /// ` -> Ret ! row`; `-> Unit` is implied (and omitted) when a row follows.
    fn fn_ret_row(&mut self, f: &FnDecl) {
        let Some(r) = &f.ret else { return };
        let row = f.row.as_ref();
        if !(row.is_some() && is_unit_name(r)) {
            self.w(" -> ");
            self.ret_ty(r, row.is_some());
        }
        if let Some(row) = row {
            self.w(" ! ");
            self.row(row);
        }
    }

    /// The body of `fn f(x) = expr` when it still fits on the line.
    fn expr_body(&self, f: &FnDecl) -> Option<String> {
        if !f.expr_body || !f.contracts.is_empty() || !f.body.stmts.is_empty() || self.has_comment_in(f.body.span.start, f.body.span.end) {
            return None;
        }
        let tail = f.body.tail.as_ref()?;
        if tail.is_block_like() || matches!(tail.kind, ExprKind::Lambda(..)) {
            return None;
        }
        let s = self.inline_expr(tail);
        let line = self.out.lines().last().map(|l| l.len()).unwrap_or(0) + 3 + s.len();
        if s.contains('\n') || line > INLINE_LINE_MAX {
            return None;
        }
        Some(s)
    }

    /// v1.2: one declaration inside an `extern "C"` block. Items of a `pub`
    /// block take its visibility, so theirs is not repeated.
    fn extern_item(&mut self, item: &Item, block_vis: Visibility) {
        let own_vis = |v: Visibility| if block_vis == Visibility::Private { v.prefix() } else { "" };
        match &item.kind {
            ItemKind::Type(t) => {
                self.w(own_vis(t.vis));
                self.w("type ");
                self.w(&t.name);
                // Never valid (`E_EXTERN_TYPE`), but kept rather than lost.
                self.type_params(&t.params);
                if let Some(x) = &t.ext {
                    self.w(" drop ");
                    self.w(&x.drop);
                }
            }
            ItemKind::Fn(f) => {
                self.w(own_vis(f.vis));
                self.w("fn ");
                self.w(&f.name);
                self.w("(");
                self.params(&f.params);
                self.w(")");
                if let Some(r) = &f.ret {
                    if !is_unit_name(r) {
                        self.w(" -> ");
                        self.ret_ty(r, f.row.is_some());
                    }
                }
                if let Some((sym, _)) = f.ext.as_ref().and_then(|x| x.alias.as_ref()) {
                    self.w(" = ");
                    self.w(&escape_source_string(sym));
                }
                if let Some(row) = &f.row {
                    self.w(" ! ");
                    self.row(row);
                }
            }
            _ => self.item(item),
        }
        self.last_end = self.last_end.max(item.span.end);
    }

    fn fn_decl(&mut self, f: &FnDecl) {
        self.fn_header(f, true);
        if let Some(body) = self.expr_body(f) {
            self.w(" = ");
            self.w(&body);
            self.last_end = self.last_end.max(f.body.span.end);
            return;
        }
        if f.contracts.is_empty() {
            self.w(" ");
        } else {
            self.indent += 2;
            for (i, c) in f.contracts.iter().enumerate() {
                self.comments_before(c.span.start);
                self.newline();
                self.w(c.kind.as_str());
                self.w(" ");
                let wrap = (i + 1 == f.contracts.len() && ends_in_ctor(&c.expr)) || ends_in_bare_return(&c.expr);
                self.expr_parenthesized_if(wrap, &c.expr);
                self.trailing_comment(c.span.end);
            }
            self.indent -= 2;
            self.comments_before(f.body.span.start);
            self.newline();
        }
        self.block_multiline(&f.body);
    }

    // -----------------------------------------------------------------------
    // Types

    fn ty(&mut self, t: &TypeExpr) {
        match t {
            TypeExpr::Named { path, args, .. } => {
                self.w(&path.to_text());
                if !args.is_empty() {
                    self.w("[");
                    for (i, a) in args.iter().enumerate() {
                        if i > 0 {
                            self.w(", ");
                        }
                        self.ty(a);
                    }
                    self.w("]");
                }
            }
            TypeExpr::Var(v, _) => self.w(v),
            TypeExpr::Tuple(items, _) => {
                self.w("(");
                for (i, a) in items.iter().enumerate() {
                    if i > 0 {
                        self.w(", ");
                    }
                    self.ty(a);
                }
                self.w(tuple_end(items.len()));
            }
            TypeExpr::Fn { params, ret, row, is_total, .. } => {
                if *is_total {
                    self.w("total ");
                }
                self.w("(");
                for (i, a) in params.iter().enumerate() {
                    if i > 0 {
                        self.w(", ");
                    }
                    self.ty(a);
                }
                self.w(") -> ");
                self.ret_ty(ret, row.is_some());
                if let Some(r) = row {
                    self.w(" ! ");
                    self.row(r);
                }
            }
            TypeExpr::Record { fields, rest, .. } => {
                self.w("{");
                for (i, (n, t)) in fields.iter().enumerate() {
                    if i > 0 {
                        self.w(", ");
                    }
                    self.w(n);
                    self.w(": ");
                    self.ty(t);
                }
                if let Some(r) = rest {
                    if !fields.is_empty() {
                        self.w(" ");
                    }
                    self.w("| ");
                    self.w(r);
                }
                self.w("}");
            }
            TypeExpr::Infer(_) => self.w("_"),
            TypeExpr::Nat(n, _) => self.w(&n.to_string()),
        }
    }

    fn row(&mut self, r: &RowExpr) {
        if r.labels.is_empty() {
            if let Some(v) = &r.rest {
                self.w(v);
                return;
            }
        }
        // A single closed, unqualified effect needs no braces: `! Console`,
        // `! Throw[Error]`.
        let bare = r.labels.len() == 1 && r.rest.is_none() && r.labels[0].name.qual.is_empty();
        if !bare {
            self.w("{");
        }
        self.row_contents(r);
        if !bare {
            self.w("}");
        }
    }

    fn row_contents(&mut self, r: &RowExpr) {
        for (i, l) in r.labels.iter().enumerate() {
            if i > 0 {
                self.w(", ");
            }
            self.w(&l.name.to_text());
            if !l.args.is_empty() {
                self.w("[");
                for (j, a) in l.args.iter().enumerate() {
                    if j > 0 {
                        self.w(", ");
                    }
                    self.ty(a);
                }
                self.w("]");
            }
            if let Some(inst) = &l.instance {
                self.w("@");
                self.ty(inst);
            }
        }
        if let Some(v) = &r.rest {
            self.w(if r.labels.is_empty() { "| " } else { " | " });
            self.w(v);
        }
    }

    // -----------------------------------------------------------------------
    // Blocks

    fn inline_block(&self, b: &Block) -> Option<String> {
        if !b.stmts.is_empty() || self.has_comment_in(b.span.start, b.span.end) {
            return None;
        }
        let tail = b.tail.as_ref()?;
        if tail.is_block_like() || matches!(tail.kind, ExprKind::Lambda(..)) {
            return None;
        }
        let s = self.inline_expr(tail);
        if s.contains('\n') || s.len() > INLINE_BLOCK_MAX {
            return None;
        }
        Some(format!("{{ {} }}", s))
    }

    fn block_auto(&mut self, b: &Block) {
        match self.inline_block(b) {
            Some(s) => {
                self.w(&s);
                self.last_end = self.last_end.max(b.span.end);
            }
            None => self.block_multiline(b),
        }
    }

    fn block_multiline(&mut self, b: &Block) {
        if b.stmts.is_empty() && b.tail.is_none() && !self.has_comment_in(b.span.start, b.span.end) {
            self.w("{}");
            self.last_end = self.last_end.max(b.span.end);
            return;
        }
        self.w("{");
        self.last_end = self.last_end.max(b.span.start + 1);
        self.indent += 2;
        let mut first = true;
        for (i, s) in b.stmts.iter().enumerate() {
            self.element_line(s.span().start, first);
            first = false;
            self.stmt(s);
            // A final expression without `;` becomes the block's return value.
            let last = i + 1 == b.stmts.len() && b.tail.is_none();
            if (last && matches!(s, Stmt::Expr(_))) || (!last && self.single_line) {
                self.w(";");
            }
            self.trailing_comment(s.span().end);
        }
        if let Some(t) = &b.tail {
            self.element_line(t.span.start, first);
            self.expr(t, 0);
            self.trailing_comment(t.span.end);
        }
        self.comments_before(b.span.end.saturating_sub(1));
        self.indent -= 2;
        self.newline();
        self.w("}");
        self.last_end = self.last_end.max(b.span.end);
    }

    fn stmt(&mut self, s: &Stmt) {
        match s {
            Stmt::Let { pat, ty, value, .. } => {
                self.w("let ");
                self.pat(pat);
                if let Some(t) = ty {
                    self.w(": ");
                    self.ty(t);
                }
                self.w(" = ");
                self.expr(value, 0);
            }
            Stmt::With { pat, expr, .. } => {
                self.w("with ");
                if let Some(p) = pat {
                    self.pat(p);
                    self.w(" <- ");
                }
                self.expr(expr, 9);
            }
            Stmt::Var { name, ty, value, .. } => {
                self.w("var ");
                self.w(name);
                if let Some(t) = ty {
                    self.w(": ");
                    self.ty(t);
                }
                self.w(" = ");
                self.expr(value, 0);
            }
            Stmt::Assign { target, op, value, .. } => {
                self.w(&target.name);
                for seg in &target.segs {
                    match seg {
                        PlaceSeg::Field(name, _) => {
                            self.w(".");
                            self.w(name);
                        }
                        PlaceSeg::Index(idx) => self.index(idx),
                    }
                }
                self.w(" ");
                self.w(op.map(|o| o.as_str()).unwrap_or("="));
                self.w(" ");
                self.expr(value, 0);
            }
            Stmt::Fn(f) => self.fn_decl(f),
            Stmt::Expr(e) => self.expr(e, 0),
        }
    }

    // -----------------------------------------------------------------------
    // Expressions

    fn prec_of(e: &Expr) -> u8 {
        match &e.kind {
            ExprKind::Binary(op, ..) => op.precedence(),
            ExprKind::Unary(..) | ExprKind::Int(i64::MIN) => 8,
            ExprKind::Call(..) | ExprKind::Field(..) | ExprKind::Index(..) | ExprKind::Try(_) => 9,
            ExprKind::Lambda(..)
            | ExprKind::If(..)
            | ExprKind::Match(..)
            | ExprKind::Handle(..)
            | ExprKind::Block(_)
            | ExprKind::Assert(_)
            | ExprKind::For { .. }
            | ExprKind::While { .. }
            | ExprKind::Return(_)
            | ExprKind::Comprehension { generator: true, .. } => 0,
            _ => 10,
        }
    }

    fn expr(&mut self, e: &Expr, ctx: u8) {
        let p = Self::prec_of(e);
        let parens = ctx > 0 && p < ctx;
        if parens {
            self.w("(");
        }
        self.expr_inner(e);
        if parens {
            self.w(")");
        }
    }

    /// `[i]`, or `[i, j]` for a tuple index.
    fn index(&mut self, i: &Expr) {
        self.w("[");
        match &i.kind {
            // `[i,]` is a scalar index; keep the parentheses in `[(i,)]`.
            ExprKind::Tuple(items) if items.len() > 1 => self.expr_list(items),
            _ => self.expr(i, 0),
        }
        self.w("]");
    }

    /// An `if`/`while`/`for`/`match`/`handle` head, parenthesized when a
    /// struct literal would otherwise be read as the body.
    fn head(&mut self, e: &Expr) {
        self.expr_parenthesized_if(head_needs_parens(e), e);
    }

    /// `e`, in parentheses when `wrap`: when the token after it would
    /// otherwise be read as part of it.
    fn expr_parenthesized_if(&mut self, wrap: bool, e: &Expr) {
        if wrap {
            self.w("(");
        }
        self.expr(e, 0);
        if wrap {
            self.w(")");
        }
    }

    /// What a call or a pipe calls. `(c.f)(x)` and `x |> (c.f)` call the
    /// function stored in field `f`, while `c.f(x)` and `x |> c.f` call a
    /// method: a field that is not a method's name keeps its parentheses.
    fn callee(&mut self, f: &Expr, ctx: u8) {
        if matches!(f.kind, ExprKind::Field(..)) && f.as_method().is_none() {
            self.expr_parenthesized_if(true, f);
        } else {
            self.expr(f, ctx);
        }
    }

    fn field_inits(&mut self, fields: &[FieldInit]) {
        for (i, f) in fields.iter().enumerate() {
            if i > 0 {
                self.w(", ");
            }
            self.w(&f.name);
            if !f.punned {
                self.w(": ");
                self.expr(&f.value, 0);
            }
        }
    }

    fn expr_list(&mut self, items: &[Expr]) {
        for (i, a) in items.iter().enumerate() {
            if i > 0 {
                self.w(", ");
            }
            self.expr(a, 0);
        }
    }

    fn expr_inner(&mut self, e: &Expr) {
        match &e.kind {
            ExprKind::Int(i) => self.w(&i.to_string()),
            ExprKind::BigInt(digits) => self.w(digits),
            ExprKind::Float(f) => self.w(&float_literal(*f)),
            ExprKind::Str(s) => self.w(&escape_source_string(s)),
            ExprKind::Interp(parts) => {
                let mut s = String::from("\"");
                for part in parts {
                    match part {
                        InterpPart::Lit(l) => push_source_str(&mut s, l),
                        InterpPart::Expr { expr: x, spec } => {
                            // A literal newline terminates the surrounding string.
                            let mut p = self.sub();
                            p.single_line = true;
                            p.expr(x, 0);
                            let inner = p.out;
                            s.push('{');
                            if inner.starts_with('{') {
                                s.push(' ');
                            }
                            s.push_str(&inner);
                            if let Some(sp) = spec {
                                s.push(':');
                                s.push_str(sp);
                            }
                            s.push('}');
                        }
                    }
                }
                s.push('"');
                self.w(&s);
            }
            ExprKind::For { pat, iter, body } => {
                self.w("for ");
                self.pat(pat);
                self.w(" in ");
                self.head(iter);
                self.w(" ");
                self.block_multiline(body);
            }
            ExprKind::While { cond, body } => {
                self.w("while ");
                self.head(cond);
                self.w(" ");
                self.block_multiline(body);
            }
            ExprKind::Break => self.w("break"),
            ExprKind::Continue => self.w("continue"),
            ExprKind::Return(None) => self.w("return"),
            ExprKind::Return(Some(x)) => {
                self.w("return ");
                self.expr(x, 0);
            }
            ExprKind::Try(x) => {
                self.expr(x, 9);
                self.w("?");
            }
            ExprKind::NamedArg { name, value, .. } => {
                self.w(name);
                self.w(": ");
                self.expr(value, 0);
            }
            ExprKind::Comprehension { binders, body, generator } => {
                let names: Vec<String> = binders.iter().map(|p| match &p.kind {
                    PatKind::Var(n) => n.clone(),
                    _ => "_".to_string(),
                }).collect();
                if *generator {
                    self.w("for ");
                    self.w(&names.join(", "));
                    self.w(" => ");
                    self.expr(body, 0);
                } else {
                    self.w("[");
                    self.w(&names.join(", "));
                    self.w(" => ");
                    self.expr(body, 0);
                    self.w("]");
                }
            }
            ExprKind::Placeholder => self.w("_"),
            ExprKind::StructLit { path, base, fields } => {
                self.w(&path.to_text());
                if base.is_none() && fields.is_empty() {
                    self.w(" {}");
                    return;
                }
                self.w(" { ");
                if let Some(b) = base {
                    self.w("..");
                    self.expr(b, 0);
                    if !fields.is_empty() {
                        self.w(", ");
                    }
                }
                self.field_inits(fields);
                self.w(" }");
            }
            ExprKind::Dict(entries) => {
                if entries.is_empty() {
                    self.w("[:]");
                    return;
                }
                self.w("[");
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        self.w(", ");
                    }
                    self.expr_parenthesized_if(ends_in_bare_return(k), k);
                    self.w(": ");
                    self.expr(v, 0);
                }
                self.w("]");
            }
            ExprKind::Bool(b) => self.w(if *b { "true" } else { "false" }),
            ExprKind::Unit => self.w("()"),
            ExprKind::Var(p) | ExprKind::Ctor(p) => self.w(&p.to_text()),
            ExprKind::Hole(h) => {
                self.w("?");
                self.w(h);
            }
            ExprKind::Call(f, args) => {
                match &f.kind {
                    ExprKind::Var(p) if p.qual.is_empty() && p.name == "resume" => {
                        self.w("(");
                        self.expr(f, 0);
                        self.w(")");
                    }
                    _ => self.callee(f, 9),
                }
                self.w("(");
                self.expr_list(args);
                self.w(")");
            }
            ExprKind::Field(b, name, _) => {
                let numeric = name.as_bytes().first().is_some_and(u8::is_ascii_digit);
                if numeric && matches!(b.kind, ExprKind::Int(_) | ExprKind::BigInt(_)) {
                    self.w("(");
                    self.expr(b, 0);
                    self.w(")");
                } else {
                    self.expr(b, 9);
                }
                self.w(".");
                self.w(name);
            }
            ExprKind::Index(b, i) => {
                self.expr(b, 9);
                self.index(i);
            }
            ExprKind::Unary(op, x) => {
                self.w(match op {
                    UnOp::Neg => "-",
                    UnOp::Not => "not ",
                });
                let inner_ctx = if matches!(x.kind, ExprKind::Unary(..) | ExprKind::Int(i64::MIN)) { 9 } else { 8 };
                self.expr(x, inner_ctx);
            }
            ExprKind::Binary(op, l, r) => {
                let p = op.precedence();
                // Comparisons share one level; a comparison nested in
                // another keeps its parentheses on either side, since
                // `x >= 0 == (y >= 0)` reads badly.
                // Likewise an `and` under an `or` keeps its parentheses.
                let lp = if p == BinOp::Eq.precedence() { p + 1 } else { p };
                let is_and = |e: &Expr| matches!(e.kind, ExprKind::Binary(BinOp::And, ..));
                let and_ctx = BinOp::And.precedence() + 1;
                let lp = if *op == BinOp::Or && is_and(l) { and_ctx } else { lp };
                let rp = if *op == BinOp::Or && is_and(r) { and_ctx } else { p + 1 };
                self.expr(l, lp);
                self.w(" ");
                self.w(op.as_str());
                self.w(" ");
                if *op == BinOp::Pipe {
                    self.callee(r, rp);
                } else {
                    self.expr(r, rp);
                }
            }
            ExprKind::Lambda(params, body) => {
                self.w("fn(");
                self.params(params);
                self.w(") ");
                self.block_auto(body);
            }
            ExprKind::If(..) => self.if_expr(e),
            ExprKind::Match(scrut, arms) => {
                self.w("match ");
                self.head(scrut);
                self.w(" {");
                self.indent += 2;
                for (i, a) in arms.iter().enumerate() {
                    self.element_line(a.span.start, i == 0);
                    self.pat(&a.pat);
                    if let Some(g) = &a.guard {
                        self.w(" if ");
                        self.expr(g, 0);
                    }
                    self.w(" => ");
                    self.expr(&a.body, 0);
                    if arms.get(i + 1).is_some_and(|next| continues_arm(&next.pat)) {
                        self.w(",");
                    } else {
                        self.arm_comma(&a.body);
                    }
                    self.trailing_comment(a.span.end);
                }
                self.comments_before(e.span.end.saturating_sub(1));
                self.indent -= 2;
                self.newline();
                self.w("}");
            }
            ExprKind::Handle(body, h) => {
                self.w("handle ");
                self.head(body);
                if let Some((_, name, _)) = &h.as_name {
                    self.w(" as ");
                    self.w(name);
                }
                if let Some((_, name, init)) = &h.state {
                    self.w(" state ");
                    self.w(name);
                    // `state n = (init : T)` reads as `state n: T = init`.
                    if let ExprKind::Ascribe(x, t) = &init.kind {
                        self.w(": ");
                        self.ty(t);
                        self.w(" = ");
                        self.head(x);
                    } else {
                        self.w(" = ");
                        self.head(init);
                    }
                }
                self.w(" {");
                self.indent += 2;
                let mut first = true;
                if let Some((p, b)) = &h.ret {
                    self.element_line(p.span.start, first);
                    first = false;
                    self.w("return(");
                    self.pat(p);
                    self.w(") => ");
                    self.expr(b, 0);
                    self.arm_comma(b);
                    self.trailing_comment(b.span.end);
                }
                for c in &h.clauses {
                    self.element_line(c.span.start, first);
                    first = false;
                    self.w(&c.op.to_text());
                    self.w("(");
                    for (i, p) in c.params.iter().enumerate() {
                        if i > 0 {
                            self.w(", ");
                        }
                        self.pat(p);
                    }
                    self.w(") => ");
                    self.expr(&c.body, 0);
                    self.arm_comma(&c.body);
                    self.trailing_comment(c.span.end);
                }
                if let Some(f) = &h.finally {
                    self.element_line(f.span.start, first);
                    self.w("finally => ");
                    self.expr(&f.body, 0);
                    self.arm_comma(&f.body);
                    self.trailing_comment(f.span.end);
                }
                self.comments_before(h.span.end.saturating_sub(1));
                self.indent -= 2;
                self.newline();
                self.w("}");
            }
            ExprKind::Block(b) => self.block_auto(b),
            ExprKind::Record(fields) => {
                self.w("{ ");
                self.field_inits(fields);
                self.w(" }");
            }
            ExprKind::RecordUpdate(base, fields) => {
                self.w("{ ..");
                self.expr(base, 0);
                for f in fields {
                    self.w(", ");
                    self.w(&f.name);
                    self.w(": ");
                    self.expr(&f.value, 0);
                }
                self.w(" }");
            }
            ExprKind::Array(items) => {
                self.w("[");
                self.expr_list(items);
                self.w("]");
            }
            ExprKind::Tuple(items) => {
                self.w("(");
                self.expr_list(items);
                self.w(tuple_end(items.len()));
            }
            ExprKind::Ascribe(x, t) => {
                self.w("(");
                self.expr_parenthesized_if(ends_in_bare_return(x), x);
                self.w(" : ");
                self.ty(t);
                self.w(")");
            }
            ExprKind::Assert(x) => {
                self.w("assert ");
                self.expr(x, 0);
            }
            ExprKind::Resume(args) => {
                self.w("resume(");
                self.expr_list(args);
                self.w(")");
            }
        }
    }

    /// `,` after a match arm or handler clause, except after a braced body.
    fn arm_comma(&mut self, body: &Expr) {
        if !matches!(body.kind, ExprKind::Block(_)) {
            self.w(",");
        }
    }

    fn if_inline(&self, e: &Expr) -> Option<String> {
        let ExprKind::If(c, t, els) = &e.kind else { return None };
        let mut cs = self.inline_expr(c);
        if head_needs_parens(c) {
            cs = format!("({})", cs);
        }
        if cs.contains('\n') {
            return None;
        }
        let ts = self.inline_block(t)?;
        let mut s = format!("if {} {}", cs, ts);
        if let Some(els) = els {
            let es = match &els.kind {
                ExprKind::Block(b) => self.inline_block(b)?,
                ExprKind::If(..) => self.if_inline(els)?,
                _ => return None,
            };
            s.push_str(" else ");
            s.push_str(&es);
        }
        if s.len() > INLINE_LINE_MAX {
            return None;
        }
        Some(s)
    }

    fn if_expr(&mut self, e: &Expr) {
        if let Some(s) = self.if_inline(e) {
            self.w(&s);
            self.last_end = self.last_end.max(e.span.end);
            return;
        }
        self.if_multiline(e);
    }

    fn if_multiline(&mut self, e: &Expr) {
        let ExprKind::If(c, t, els) = &e.kind else { return };
        self.w("if ");
        self.head(c);
        self.w(" ");
        self.block_multiline(t);
        if let Some(els) = els {
            self.w(" else ");
            match &els.kind {
                ExprKind::If(..) => self.if_multiline(els),
                ExprKind::Block(b) => self.block_multiline(b),
                _ => self.expr(els, 0),
            }
        }
    }

    // -----------------------------------------------------------------------
    // Patterns

    fn pat(&mut self, p: &Pat) {
        match &p.kind {
            PatKind::Wild => self.w("_"),
            PatKind::Var(n) => self.w(n),
            PatKind::As(n, inner) => {
                self.pat(inner);
                self.w(" as ");
                self.w(n);
            }
            PatKind::Int(i) => self.w(&i.to_string()),
            PatKind::Float(f) => self.w(&float_literal(*f)),
            PatKind::Str(s) => self.w(&escape_source_string(s)),
            PatKind::Bool(b) => self.w(if *b { "true" } else { "false" }),
            PatKind::Unit => self.w("()"),
            PatKind::Ctor(path, args) => {
                self.w(&path.to_text());
                if !args.is_empty() {
                    self.w("(");
                    for (i, a) in args.iter().enumerate() {
                        if i > 0 {
                            self.w(", ");
                        }
                        self.pat(a);
                    }
                    self.w(")");
                }
            }
            PatKind::Tuple(items) => {
                self.w("(");
                for (i, a) in items.iter().enumerate() {
                    if i > 0 {
                        self.w(", ");
                    }
                    self.pat(a);
                }
                self.w(tuple_end(items.len()));
            }
            PatKind::Record(fields, rest) => {
                if fields.is_empty() && !*rest {
                    self.w("{}");
                    return;
                }
                self.w("{ ");
                for (i, (n, sub, _)) in fields.iter().enumerate() {
                    if i > 0 {
                        self.w(", ");
                    }
                    self.w(n);
                    if let Some(sp) = sub {
                        self.w(": ");
                        self.pat(sp);
                    }
                }
                if *rest {
                    if !fields.is_empty() {
                        self.w(", ");
                    }
                    self.w("..");
                }
                self.w(" }");
            }
            PatKind::Struct(path, fields, rest) => {
                self.w(&path.to_text());
                if fields.is_empty() && !*rest {
                    self.w(" {}");
                    return;
                }
                self.w(" { ");
                for (i, (n, sub, _)) in fields.iter().enumerate() {
                    if i > 0 {
                        self.w(", ");
                    }
                    self.w(n);
                    if let Some(sp) = sub {
                        self.w(": ");
                        self.pat(sp);
                    }
                }
                if *rest {
                    if !fields.is_empty() {
                        self.w(", ");
                    }
                    self.w("..");
                }
                self.w(" }");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idempotent_with_comments() {
        let src = "// header\n\nfn f(x: Int) -> Int {\n  // lead\n  let y = x+1; // trailing\n\n\n  y*2\n}\nfn g() { if true { 1 } else { 2 } }\n";
        let once = format_source(src).unwrap();
        let twice = format_source(&once).unwrap();
        assert_eq!(once, twice);
        assert!(once.contains("// header"));
        assert!(once.contains("// lead"));
        assert!(once.contains("let y = x + 1 // trailing"));
        assert!(once.contains("\n\n  y * 2"));
    }

    #[test]
    fn precedence_parens() {
        let src = "fn f(a, b, c) {\n  (a + b) * c - -a\n}\n";
        let out = format_source(src).unwrap();
        assert!(out.contains("(a + b) * c - -a"), "{}", out);
    }
}
