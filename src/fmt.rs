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

pub fn format_module(m: &Module, comments: &[Comment], src: &str) -> String {
    let mut p = Printer::new(comments, src);
    let mut prev_use = false;
    for (i, item) in m.items.iter().enumerate() {
        let is_use = matches!(item.kind, ItemKind::Use(_));
        if i > 0 && !(prev_use && is_use) {
            p.pending_blank = true;
        }
        p.comments_before(item.span.start);
        if p.blank_between(p.last_end, item.span.start) && !p.out.is_empty() {
            p.pending_blank = true;
        }
        p.newline();
        p.item(item);
        p.trailing_comment(item.span.end);
        prev_use = is_use;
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

/// Signature line of a function (no body, no contracts).
pub fn fn_signature(f: &FnDecl) -> String {
    let mut p = Printer::new(&[], "");
    p.fn_header(f);
    p.out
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

pub fn float_literal(f: f64) -> String {
    let s = format!("{:?}", f);
    if s.contains('.') || s.contains('e') || s.contains("inf") || s.contains("NaN") {
        s
    } else {
        format!("{}.0", s)
    }
}

const INLINE_BLOCK_MAX: usize = 60;
const INLINE_LINE_MAX: usize = 80;

struct Printer<'a> {
    out: String,
    indent: usize,
    comments: &'a [Comment],
    next: usize,
    src: &'a str,
    pending_blank: bool,
    last_end: usize,
}

impl<'a> Printer<'a> {
    fn new(comments: &'a [Comment], src: &'a str) -> Printer<'a> {
        Printer { out: String::new(), indent: 0, comments, next: 0, src, pending_blank: false, last_end: 0 }
    }

    fn w(&mut self, s: &str) {
        self.out.push_str(s);
    }

    fn newline(&mut self) {
        while self.out.ends_with(' ') {
            self.out.pop();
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

    /// True if the source between `from` and `to` contains an empty line.
    fn blank_between(&self, from: usize, to: usize) -> bool {
        let bytes = self.src.as_bytes();
        let to = to.min(bytes.len());
        if from >= to {
            return false;
        }
        let mut newlines = 0;
        for &b in &bytes[from..to] {
            match b {
                b'\n' => {
                    newlines += 1;
                    if newlines >= 2 {
                        return true;
                    }
                }
                b' ' | b'\t' | b'\r' => {}
                _ => newlines = 0,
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
    fn trailing_comment(&mut self, end: usize) {
        self.last_end = self.last_end.max(end);
        if self.next < self.comments.len() {
            let c = &self.comments[self.next];
            if c.span.start >= end && !self.src[end.min(self.src.len())..c.span.start.min(self.src.len())].contains('\n') {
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
        Printer::new(&[], "")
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
                if t.is_pub {
                    self.w("pub ");
                }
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
                        let mut s = v.name.clone();
                        if !v.fields.is_empty() {
                            s.push('(');
                            s.push_str(&v.fields.iter().map(type_to_string).collect::<Vec<_>>().join(", "));
                            s.push(')');
                        }
                        s
                    })
                    .collect();
                let one_line = format!(" = {}", variants.join(" | "));
                if self.out.lines().last().map(|l| l.len()).unwrap_or(0) + one_line.len() <= INLINE_LINE_MAX && !self.has_comment_in(item.span.start, item.span.end) {
                    self.w(&one_line);
                } else {
                    self.w(" =");
                    self.indent += 2;
                    for (v, text) in t.variants.iter().zip(&variants) {
                        self.comments_before(v.span.start);
                        self.newline();
                        self.w("| ");
                        self.w(text);
                        self.trailing_comment(v.span.end);
                    }
                    self.indent -= 2;
                }
            }
            ItemKind::Alias(a) => {
                if a.is_pub {
                    self.w("pub ");
                }
                self.w("alias ");
                self.w(&a.name);
                self.type_params(&a.params);
                self.w(" = ");
                self.ty(&a.ty);
            }
            ItemKind::Effect(e) => {
                if e.is_pub {
                    self.w("pub ");
                }
                self.w("effect ");
                self.w(&e.name);
                self.type_params(&e.params);
                self.op_list(&e.ops, item.span.end);
            }
            ItemKind::Trait(t) => {
                if t.is_pub {
                    self.w("pub ");
                }
                self.w("trait ");
                self.w(&t.name);
                self.w("[");
                self.w(&t.param);
                self.w("]");
                self.op_list(&t.methods, item.span.end);
            }
            ItemKind::Impl(i) => {
                self.w("impl ");
                self.w(&i.trait_name.to_text());
                self.w("[");
                self.ty(&i.ty);
                self.w("]");
                self.bounds(&i.bounds);
                self.w(" {");
                self.indent += 2;
                for (k, m) in i.methods.iter().enumerate() {
                    if k > 0 {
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
                if l.is_pub {
                    self.w("pub ");
                }
                self.w("let ");
                self.w(&l.name);
                if let Some(t) = &l.ty {
                    self.w(": ");
                    self.ty(t);
                }
                self.w(" = ");
                self.expr(&l.value, 0);
            }
            ItemKind::Test(t) => {
                self.w("test ");
                self.w(&escape_string(&t.name));
                self.w(" ");
                self.block_multiline(&t.body);
            }
            ItemKind::Prop(pr) => {
                self.w("prop ");
                self.w(&escape_string(&pr.name));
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

    fn op_list(&mut self, ops: &[OpSig], end: usize) {
        if ops.is_empty() && !self.has_comment_in(self.last_end, end) {
            self.w(" {}");
            return;
        }
        self.w(" {");
        self.indent += 2;
        for op in ops {
            self.comments_before(op.span.start);
            self.newline();
            self.op_sig(op);
            self.w(",");
            self.trailing_comment(op.span.end + 1);
        }
        self.comments_before(end);
        self.indent -= 2;
        self.newline();
        self.w("}");
    }

    fn op_sig(&mut self, op: &OpSig) {
        self.w(&op.name);
        self.w("(");
        for (i, (n, t)) in op.params.iter().enumerate() {
            if i > 0 {
                self.w(", ");
            }
            self.w(n);
            self.w(": ");
            self.ty(t);
        }
        self.w(") -> ");
        self.ty(&op.ret);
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
            self.w(&b.trait_name.to_text());
            self.w("[");
            self.ty(&b.ty);
            self.w("]");
        }
    }

    fn params(&mut self, params: &[Param]) {
        for (i, p) in params.iter().enumerate() {
            if i > 0 {
                self.w(", ");
            }
            self.w(&p.name);
            if let Some(t) = &p.ty {
                self.w(": ");
                self.ty(t);
            }
        }
    }

    fn fn_header(&mut self, f: &FnDecl) {
        if f.is_pub {
            self.w("pub ");
        }
        self.w("fn ");
        self.w(&f.name);
        self.w("(");
        self.params(&f.params);
        self.w(")");
        if let Some(r) = &f.ret {
            self.w(" -> ");
            let needs_parens = matches!(r, TypeExpr::Fn { .. }) && f.row.is_some();
            if needs_parens {
                self.w("(");
            }
            self.ty(r);
            if needs_parens {
                self.w(")");
            }
            if let Some(row) = &f.row {
                self.w(" ! ");
                self.row(row);
            }
        }
        self.bounds(&f.bounds);
    }

    fn fn_decl(&mut self, f: &FnDecl) {
        self.fn_header(f);
        if f.contracts.is_empty() {
            self.w(" ");
        } else {
            self.indent += 2;
            for c in &f.contracts {
                self.comments_before(c.span.start);
                self.newline();
                self.w(c.kind.as_str());
                self.w(" ");
                self.expr(&c.expr, 0);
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
                self.w(")");
            }
            TypeExpr::Fn { params, ret, row, .. } => {
                self.w("(");
                for (i, a) in params.iter().enumerate() {
                    if i > 0 {
                        self.w(", ");
                    }
                    self.ty(a);
                }
                self.w(") -> ");
                let wrap = matches!(**ret, TypeExpr::Fn { .. }) && row.is_some();
                if wrap {
                    self.w("(");
                }
                self.ty(ret);
                if wrap {
                    self.w(")");
                }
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
        }
    }

    fn row(&mut self, r: &RowExpr) {
        if r.labels.is_empty() {
            if let Some(v) = &r.rest {
                self.w(v);
                return;
            }
        }
        self.w("{");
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
        }
        if let Some(v) = &r.rest {
            self.w(" | ");
            self.w(v);
        }
        self.w("}");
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
        for s in &b.stmts {
            self.element_line(s.span().start, first);
            first = false;
            self.stmt(s);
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
                self.w(";");
            }
            Stmt::With { expr, .. } => {
                self.w("with ");
                self.expr(expr, 9);
                self.w(";");
            }
            Stmt::Fn(f) => self.fn_decl(f),
            Stmt::Expr(e) => {
                self.expr(e, 0);
                self.w(";");
            }
        }
    }

    // -----------------------------------------------------------------------
    // Expressions

    fn prec_of(e: &Expr) -> u8 {
        match &e.kind {
            ExprKind::Binary(op, ..) => op.precedence(),
            ExprKind::Unary(..) => 8,
            ExprKind::Call(..) | ExprKind::Field(..) | ExprKind::Index(..) => 9,
            ExprKind::Lambda(..)
            | ExprKind::If(..)
            | ExprKind::Match(..)
            | ExprKind::Handle(..)
            | ExprKind::Block(_)
            | ExprKind::Assert(_) => 0,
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
            ExprKind::Float(f) => self.w(&float_literal(*f)),
            ExprKind::Str(s) => self.w(&escape_string(s)),
            ExprKind::Bool(b) => self.w(if *b { "true" } else { "false" }),
            ExprKind::Unit => self.w("()"),
            ExprKind::Var(p) | ExprKind::Ctor(p) => self.w(&p.to_text()),
            ExprKind::Hole(h) => {
                self.w("?");
                self.w(h);
            }
            ExprKind::ResultRef => self.w("result"),
            ExprKind::Call(f, args) => {
                self.expr(f, 9);
                self.w("(");
                self.expr_list(args);
                self.w(")");
            }
            ExprKind::Field(b, name, _) => {
                self.expr(b, 9);
                self.w(".");
                self.w(name);
            }
            ExprKind::Index(b, i) => {
                self.expr(b, 9);
                self.w("[");
                self.expr(i, 0);
                self.w("]");
            }
            ExprKind::Unary(op, x) => {
                self.w(match op {
                    UnOp::Neg => "-",
                    UnOp::Not => "not ",
                });
                let inner_ctx = if matches!(x.kind, ExprKind::Unary(..)) { 9 } else { 8 };
                self.expr(x, inner_ctx);
            }
            ExprKind::Binary(op, l, r) => {
                let p = op.precedence();
                self.expr(l, p);
                self.w(" ");
                self.w(op.as_str());
                self.w(" ");
                self.expr(r, p + 1);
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
                self.expr(scrut, 0);
                self.w(" {");
                self.indent += 2;
                let mut first = true;
                for a in arms {
                    self.element_line(a.span.start, first);
                    first = false;
                    self.pat(&a.pat);
                    if let Some(g) = &a.guard {
                        self.w(" if ");
                        self.expr(g, 0);
                    }
                    self.w(" => ");
                    self.expr(&a.body, 0);
                    self.w(",");
                    self.trailing_comment(a.span.end);
                }
                self.comments_before(e.span.end.saturating_sub(1));
                self.indent -= 2;
                self.newline();
                self.w("}");
            }
            ExprKind::Handle(body, h) => {
                self.w("handle ");
                self.expr(body, 0);
                self.w(" {");
                self.indent += 2;
                let mut first = true;
                if let Some((_, name, init)) = &h.state {
                    self.element_line(init.span.start, first);
                    first = false;
                    self.w("let ");
                    self.w(name);
                    self.w(" = ");
                    self.expr(init, 0);
                    self.w(",");
                    self.trailing_comment(init.span.end);
                }
                if let Some((p, b)) = &h.ret {
                    self.element_line(p.span.start, first);
                    first = false;
                    self.w("return(");
                    self.pat(p);
                    self.w(") => ");
                    self.expr(b, 0);
                    self.w(",");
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
                    self.w(",");
                    self.trailing_comment(c.span.end);
                }
                self.comments_before(h.span.end.saturating_sub(1));
                self.indent -= 2;
                self.newline();
                self.w("}");
            }
            ExprKind::Block(b) => self.block_auto(b),
            ExprKind::Record(fields) => {
                self.w("{");
                for (i, f) in fields.iter().enumerate() {
                    if i > 0 {
                        self.w(", ");
                    }
                    self.w(&f.name);
                    self.w(" = ");
                    self.expr(&f.value, 0);
                }
                self.w("}");
            }
            ExprKind::RecordUpdate(base, fields) => {
                self.w("{..");
                self.expr(base, 0);
                for f in fields {
                    self.w(", ");
                    self.w(&f.name);
                    self.w(" = ");
                    self.expr(&f.value, 0);
                }
                self.w("}");
            }
            ExprKind::Array(items) => {
                self.w("[");
                self.expr_list(items);
                self.w("]");
            }
            ExprKind::Tuple(items) => {
                self.w("(");
                self.expr_list(items);
                self.w(")");
            }
            ExprKind::Ascribe(x, t) => {
                self.w("(");
                self.expr(x, 0);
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

    fn if_inline(&self, e: &Expr) -> Option<String> {
        let ExprKind::If(c, t, els) = &e.kind else { return None };
        let cs = self.inline_expr(c);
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
        self.expr(c, 0);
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
                self.w(n);
                self.w(" @ ");
                self.pat(inner);
            }
            PatKind::Int(i) => self.w(&i.to_string()),
            PatKind::Float(f) => self.w(&float_literal(*f)),
            PatKind::Str(s) => self.w(&escape_string(s)),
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
                if items.len() == 1 {
                    self.w(",");
                }
                self.w(")");
            }
            PatKind::Record(fields, rest) => {
                self.w("{");
                for (i, (n, sub, _)) in fields.iter().enumerate() {
                    if i > 0 {
                        self.w(", ");
                    }
                    self.w(n);
                    if let Some(sp) = sub {
                        self.w(" = ");
                        self.pat(sp);
                    }
                }
                if *rest {
                    if !fields.is_empty() {
                        self.w(", ");
                    }
                    self.w("..");
                }
                self.w("}");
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
        assert!(once.contains("let y = x + 1; // trailing"));
        assert!(once.contains("\n\n  y * 2"));
    }

    #[test]
    fn precedence_parens() {
        let src = "fn f(a, b, c) {\n  (a + b) * c - -a\n}\n";
        let out = format_source(src).unwrap();
        assert!(out.contains("(a + b) * c - -a"), "{}", out);
    }
}
