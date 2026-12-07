//! Recursive-descent parser for Ker (v0.1 plus the v0.2a surface: loops,
//! `var`, assignment, structs, interpolation, `?`, row aliases, effect
//! modifiers, attributes, associated types and the reserved tensor syntax).

use crate::ast::*;
use crate::diag::Diagnostic;
use crate::lexer::{lex, lex_range, Comment, InterpTok, Kw, Tok, Token};
use crate::span::{SourceId, Span};

pub struct Parsed {
    pub module: Module,
    pub comments: Vec<Comment>,
    pub diagnostics: Vec<Diagnostic>,
}

/// Parse a whole file. `next_id` is the global node-id counter, shared by
/// every file of a compilation so ids are unique.
pub fn parse_module(src: &str, source: SourceId, next_id: &mut u32) -> Parsed {
    let lexed = lex(src, source);
    let mut p = Parser::new(&lexed.tokens, source, lexed.diagnostics.clone(), next_id, src);
    let module = p.module();
    Parsed { module, comments: lexed.comments, diagnostics: p.diags }
}

/// Parse a standalone type (used by `query` and builtin signatures).
pub fn parse_type_str(src: &str, next_id: &mut u32) -> Result<TypeExpr, Diagnostic> {
    let lexed = lex(src, SourceId(0));
    if let Some(d) = lexed.diagnostics.iter().find(|d| d.is_error()) {
        return Err(d.clone());
    }
    let mut p = Parser::new(&lexed.tokens, SourceId(0), Vec::new(), next_id, src);
    let t = p.ty().map_err(|_| p.diags.first().cloned().unwrap())?;
    if p.peek() != &Tok::Eof {
        return Err(Diagnostic::error("E_PARSE", SourceId(0), p.span(), format!("Unexpected {} after the type.", p.peek().describe())));
    }
    Ok(t)
}

/// Parse a standalone row such as `{Console | e}`.
pub fn parse_row_str(src: &str, next_id: &mut u32) -> Result<RowExpr, Diagnostic> {
    let lexed = lex(src, SourceId(0));
    if let Some(d) = lexed.diagnostics.iter().find(|d| d.is_error()) {
        return Err(d.clone());
    }
    let mut p = Parser::new(&lexed.tokens, SourceId(0), Vec::new(), next_id, src);
    let r = p.row().map_err(|_| p.diags.first().cloned().unwrap())?;
    Ok(r)
}

/// Parse a standalone expression (REPL support).
pub fn parse_expr_str(src: &str, source: SourceId, next_id: &mut u32) -> Result<Expr, Vec<Diagnostic>> {
    let lexed = lex(src, source);
    if lexed.diagnostics.iter().any(|d| d.is_error()) {
        return Err(lexed.diagnostics);
    }
    let mut p = Parser::new(&lexed.tokens, source, Vec::new(), next_id, src);
    match p.expr() {
        Ok(e) if p.peek() == &Tok::Eof => {
            p.report_placeholders();
            if p.diags.iter().any(|d| d.is_error()) {
                Err(p.diags)
            } else {
                Ok(e)
            }
        }
        Ok(_) => Err(vec![Diagnostic::error("E_PARSE", source, p.span(), format!("Unexpected {} after the expression.", p.peek().describe()))]),
        Err(_) => Err(p.diags),
    }
}

type PResult<T> = Result<T, ()>;

/// Maximum nesting depth of expressions, types and patterns, counting each
/// link of a left-associative operator or postfix chain as one level
/// (review F5): deeper input is a clean `E_PARSE` error instead of a stack
/// overflow in the parser or in any later pass over the tree.
pub const MAX_PARSE_DEPTH: usize = 256;

struct Parser<'a> {
    toks: &'a [Token],
    pos: usize,
    source: SourceId,
    diags: Vec<Diagnostic>,
    next_id: &'a mut u32,
    src: &'a str,
    /// Current nesting depth (see [`MAX_PARSE_DEPTH`]).
    depth: usize,
    /// Inside an `if`/`while`/`for`/`match`/`handle` head, where `Name {`
    /// starts the body rather than a struct literal (as in Rust).
    no_struct: bool,
    /// Spans of `_` placeholders not (yet) claimed by a `|>` call.
    placeholders: Vec<Span>,
}

fn is_item_start(t: &Tok, next: &Tok) -> bool {
    matches!(
        t,
        Tok::Kw(
            Kw::Fn
                | Kw::Type
                | Kw::Struct
                | Kw::Alias
                | Kw::Effect
                | Kw::Trait
                | Kw::Impl
                | Kw::Let
                | Kw::Test
                | Kw::Prop
                | Kw::Use
                | Kw::Pub
                | Kw::Opaque
        ) | Tok::At
    ) || matches!((t, next), (Tok::Lower(w), Tok::Upper(_)) if w == "row")
        || matches!((t, next), (Tok::Lower(w), Tok::Kw(Kw::Effect)) if w == "cap")
}

/// Can this token start an expression (used after `return`)?
fn starts_expr(t: &Tok) -> bool {
    !matches!(t, Tok::Semi | Tok::RBrace | Tok::RParen | Tok::RBracket | Tok::Comma | Tok::FatArrow | Tok::Eof)
}

impl<'a> Parser<'a> {
    fn new(toks: &'a [Token], source: SourceId, diags: Vec<Diagnostic>, next_id: &'a mut u32, src: &'a str) -> Parser<'a> {
        Parser { toks, pos: 0, source, diags, next_id, src, depth: 0, no_struct: false, placeholders: Vec::new() }
    }

    fn id(&mut self) -> NodeId {
        let id = NodeId(*self.next_id);
        *self.next_id += 1;
        id
    }

    fn peek(&self) -> &Tok {
        &self.toks[self.pos].tok
    }

    fn peek_at(&self, n: usize) -> &Tok {
        let i = (self.pos + n).min(self.toks.len() - 1);
        &self.toks[i].tok
    }

    fn span(&self) -> Span {
        self.toks[self.pos].span
    }

    fn prev_end(&self) -> usize {
        if self.pos == 0 {
            0
        } else {
            self.toks[self.pos - 1].span.end
        }
    }

    fn bump(&mut self) -> Token {
        let t = self.toks[self.pos].clone();
        if self.pos < self.toks.len() - 1 {
            self.pos += 1;
        }
        t
    }

    fn at(&self, t: &Tok) -> bool {
        self.peek() == t
    }

    fn at_kw(&self, k: Kw) -> bool {
        self.peek() == &Tok::Kw(k)
    }

    fn eat(&mut self, t: &Tok) -> bool {
        if self.at(t) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn eat_kw(&mut self, k: Kw) -> bool {
        self.eat(&Tok::Kw(k))
    }

    fn error<T>(&mut self, span: Span, msg: impl Into<String>) -> PResult<T> {
        self.error_code("E_PARSE", span, msg)
    }

    fn error_code<T>(&mut self, code: &str, span: Span, msg: impl Into<String>) -> PResult<T> {
        self.diags.push(Diagnostic::error(code, self.source, span, msg));
        Err(())
    }

    /// Is the next token the contextual keyword `word`?
    fn at_word(&self, word: &str) -> bool {
        matches!(self.peek(), Tok::Lower(w) if w == word)
    }

    fn peek_word_at(&self, n: usize, word: &str) -> bool {
        matches!(self.peek_at(n), Tok::Lower(w) if w == word)
    }

    /// Parse with struct literals disallowed at the top level (a loop,
    /// `if`, `match` or `handle` head).
    fn head_expr(&mut self) -> PResult<Expr> {
        let old = std::mem::replace(&mut self.no_struct, true);
        let r = self.expr();
        self.no_struct = old;
        r
    }

    /// Run `f` with struct literals allowed again (inside brackets).
    fn struct_ok<T>(&mut self, f: impl FnOnce(&mut Self) -> PResult<T>) -> PResult<T> {
        let old = std::mem::replace(&mut self.no_struct, false);
        let r = f(self);
        self.no_struct = old;
        r
    }

    /// Report every `_` placeholder that no `|>` call claimed.
    fn report_placeholders(&mut self) {
        for span in std::mem::take(&mut self.placeholders) {
            self.diags.push(
                Diagnostic::error("E_PARSE", self.source, span, "`_` stands for the piped value: it is only allowed as an argument of the call right of `|>`, as in `x |> sub(10, _)`.")
            );
        }
    }

    /// Tokens from here to the end of the statement (`;` or the enclosing
    /// `}` at bracket depth 0) include `tok` at depth 0.
    fn statement_has(&self, tok: &Tok) -> bool {
        let mut depth = 0i32;
        let mut i = self.pos;
        while i < self.toks.len() {
            let t = &self.toks[i].tok;
            match t {
                Tok::LParen | Tok::LBracket | Tok::LBrace => depth += 1,
                Tok::RParen | Tok::RBracket | Tok::RBrace => {
                    if depth == 0 {
                        return false;
                    }
                    depth -= 1;
                }
                Tok::Semi if depth == 0 => return false,
                Tok::Eof => return false,
                _ if depth == 0 && t == tok => return true,
                _ => {}
            }
            i += 1;
        }
        false
    }

    /// With the next token `{`, does the brace read as a dict literal
    /// (`{:}` or `{ key: value, ... }`) rather than a record or block?
    fn brace_is_dict(&self) -> bool {
        if !self.at(&Tok::LBrace) {
            return false;
        }
        if self.peek_at(1) == &Tok::Colon && self.peek_at(2) == &Tok::RBrace {
            return true;
        }
        let mut depth = 0i32;
        let mut i = self.pos + 1;
        while i < self.toks.len() {
            match &self.toks[i].tok {
                Tok::LParen | Tok::LBracket | Tok::LBrace => depth += 1,
                Tok::RParen | Tok::RBracket => {
                    if depth == 0 {
                        return false;
                    }
                    depth -= 1;
                }
                Tok::RBrace => {
                    if depth == 0 {
                        return false;
                    }
                    depth -= 1;
                }
                Tok::Colon if depth == 0 => return true,
                Tok::Semi
                | Tok::Eq
                | Tok::Comma
                | Tok::DotDot
                | Tok::Kw(
                    Kw::Let
                        | Kw::Var
                        | Kw::With
                        | Kw::Fn
                        | Kw::For
                        | Kw::While
                        | Kw::If
                        | Kw::Match
                        | Kw::Handle
                        | Kw::Return
                        | Kw::Break
                        | Kw::Continue,
                )
                | Tok::Eof
                    if depth == 0 =>
                {
                    return false;
                }
                _ => {}
            }
            i += 1;
        }
        false
    }

    /// With the next token `{`, is it `{ ident = expr }` with no comma and no semicolon?
    fn brace_is_single_no_comma_eq(&self) -> bool {
        if !self.at(&Tok::LBrace)
            || !matches!(self.peek_at(1), Tok::Lower(_))
            || self.peek_at(2) != &Tok::Eq
        {
            return false;
        }
        let mut depth = 0i32;
        let mut i = self.pos + 3;
        while i < self.toks.len() {
            match &self.toks[i].tok {
                Tok::LParen | Tok::LBracket | Tok::LBrace => depth += 1,
                Tok::RParen | Tok::RBracket => depth -= 1,
                Tok::RBrace if depth == 0 => return true,
                Tok::RBrace => depth -= 1,
                Tok::Comma | Tok::Semi | Tok::Eof if depth == 0 => return false,
                _ => {}
            }
            i += 1;
        }
        false
    }

    /// Parse a match-arm or handler-clause body: recognizes `{ ident = expr }`
    /// (no comma, no semicolon) as `ExprKind::BraceEq` so resolve/infer can
    /// treat it as an assignment when `ident` is an in-scope `var`.
    fn arm_expr(&mut self) -> PResult<Expr> {
        if self.brace_is_single_no_comma_eq() {
            let start = self.bump().span.start; // `{`
            let (name, name_span) = self.expect_lower("for a field or variable name")?;
            self.expect(&Tok::Eq, "after the name")?;
            let value = self.struct_ok(|p| p.expr())?;
            self.expect(&Tok::RBrace, "to close `{ ... }`")?;
            let target_id = self.id();
            return Ok(self.mk(ExprKind::BraceEq { target_id, name, name_span, value: Box::new(value) }, start));
        }
        self.expr()
    }

    /// With the next token `{`, does the brace read as a record or struct
    /// body (`{}`, `{..b}`, `{x, ...}`, `{x = 1, ...}` or `{x = 1}`) rather than
    /// a block (`{x = 1; ...}`)? `punned` also accepts `{x}` and `{x, y}`.
    fn brace_is_fields(&self, punned: bool) -> bool {
        match (self.peek_at(1), self.peek_at(2)) {
            (Tok::RBrace, _) | (Tok::DotDot, _) => true,
            (Tok::Lower(_), Tok::Comma) => punned,
            (Tok::Lower(_), Tok::RBrace) => punned,
            (Tok::Lower(_), Tok::Eq) => {
                // Scan the first field's value for `,` / `}` vs `;`.
                let mut depth = 0i32;
                let mut i = self.pos + 3;
                while i < self.toks.len() {
                    match &self.toks[i].tok {
                        Tok::LParen | Tok::LBracket | Tok::LBrace => depth += 1,
                        Tok::RParen | Tok::RBracket => depth -= 1,
                        Tok::RBrace if depth == 0 => return true,
                        Tok::RBrace => depth -= 1,
                        Tok::Comma if depth == 0 => return true,
                        Tok::Semi if depth == 0 => return false,
                        Tok::Eof => return false,
                        _ => {}
                    }
                    i += 1;
                }
                false
            }
            _ => false,
        }
    }

    /// Fail when `extra` more levels would exceed [`MAX_PARSE_DEPTH`].
    fn check_depth(&mut self, extra: usize) -> PResult<()> {
        if self.depth + extra > MAX_PARSE_DEPTH {
            let span = self.span();
            return self.error(span, format!("This is nested more than {} levels deep (counting operator and call chains). Split it into smaller pieces, for example with `let`.", MAX_PARSE_DEPTH));
        }
        Ok(())
    }

    /// Run `f` one nesting level deeper.
    fn nested<T>(&mut self, f: impl FnOnce(&mut Self) -> PResult<T>) -> PResult<T> {
        self.check_depth(1)?;
        self.depth += 1;
        let r = f(self);
        self.depth -= 1;
        r
    }

    fn expect(&mut self, t: &Tok, context: &str) -> PResult<Span> {
        if self.at(t) {
            Ok(self.bump().span)
        } else {
            let found = self.peek().describe();
            let span = self.span();
            let hint = if *t == Tok::Semi { " Statements inside a block are separated by `;`." } else { "" };
            self.error(span, format!("I was expecting `{}` {}, but found {}.{}", t.punct_str(), context, found, hint))
        }
    }

    fn expect_lower(&mut self, context: &str) -> PResult<(String, Span)> {
        match self.peek().clone() {
            Tok::Lower(s) => {
                let sp = self.bump().span;
                Ok((s, sp))
            }
            other => {
                let span = self.span();
                self.error(span, format!("I was expecting a lowercase name {}, but found {}.", context, other.describe()))
            }
        }
    }

    fn expect_upper(&mut self, context: &str) -> PResult<(String, Span)> {
        match self.peek().clone() {
            Tok::Upper(s) => {
                let sp = self.bump().span;
                Ok((s, sp))
            }
            other => {
                let span = self.span();
                self.error(span, format!("I was expecting a capitalized name {}, but found {}.", context, other.describe()))
            }
        }
    }

    fn expect_str(&mut self, context: &str) -> PResult<String> {
        match self.peek().clone() {
            Tok::Str(s) => {
                self.bump();
                Ok(s)
            }
            other => {
                let span = self.span();
                self.error(span, format!("I was expecting a string {}, but found {}.", context, other.describe()))
            }
        }
    }

    fn line_col1(&self, offset: usize) -> bool {
        offset == 0 || self.src.as_bytes().get(offset - 1) == Some(&b'\n')
    }

    fn synchronize(&mut self) {
        loop {
            if self.at(&Tok::Eof) {
                return;
            }
            self.bump();
            if is_item_start(self.peek(), self.peek_at(1)) && self.line_col1(self.span().start) {
                return;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Items

    fn module(&mut self) -> Module {
        let mut items = Vec::new();
        while !self.at(&Tok::Eof) {
            let before = self.diags.len();
            match self.item() {
                Ok(it) => {
                    items.push(it);
                    self.report_placeholders();
                }
                Err(()) => {
                    self.placeholders.clear();
                    if self.diags.len() == before {
                        let span = self.span();
                        self.diags.push(Diagnostic::error("E_PARSE", self.source, span, "I could not parse this declaration."));
                    }
                    self.synchronize();
                }
            }
        }
        Module { items, span: Span::new(0, self.src.len()) }
    }

    fn item(&mut self) -> PResult<Item> {
        let start = self.span().start;
        let attrs = self.attrs()?;
        let vis = self.visibility()?;
        if self.eat_kw(Kw::Use) {
            if let Some(a) = attrs.first() {
                return self.error(a.span, "Attributes like `@total` go on functions, not on `use`.");
            }
            let u = self.use_decl(start, vis)?;
            return Ok(Item { kind: ItemKind::Use(u), span: Span::new(start, self.prev_end()) });
        }
        let opaque = self.eat_kw(Kw::Opaque);
        let at_struct = self.at_kw(Kw::Struct);
        if opaque && !self.at_kw(Kw::Type) && !at_struct {
            let span = self.span();
            return self.error(span, "Only a `type` or a `struct` can be `opaque`.");
        }
        let is_cap = self.at_word("cap") && self.peek_at(1) == &Tok::Kw(Kw::Effect);
        if is_cap {
            self.bump();
        }
        if let Some(a) = attrs.first() {
            if !self.at_kw(Kw::Fn) {
                return self.error(a.span, format!("`{}` goes on a function (`{} fn f(...)`).", a.to_text(), a.to_text()));
            }
        }
        let kind = match self.peek().clone() {
            Tok::Kw(Kw::Type) => {
                self.bump();
                ItemKind::Type(self.type_decl(vis, opaque)?)
            }
            Tok::Kw(Kw::Struct) => {
                self.bump();
                ItemKind::Struct(self.struct_decl(vis, opaque)?)
            }
            Tok::Lower(w) if w == "row" && matches!(self.peek_at(1), Tok::Upper(_)) => {
                self.bump();
                let (name, name_span) = self.expect_upper("for the row alias name")?;
                let params = self.type_params()?;
                self.expect(&Tok::Eq, "after the row alias name")?;
                let row = self.row()?;
                ItemKind::Row(RowAliasDecl { vis, name, name_span, params, row })
            }
            Tok::Kw(Kw::Alias) => {
                self.bump();
                let (name, name_span) = self.expect_upper("for the alias name")?;
                let params = self.type_params()?;
                self.expect(&Tok::Eq, "after the alias name")?;
                let ty = self.ty()?;
                ItemKind::Alias(AliasDecl { vis, name, name_span, params, ty })
            }
            Tok::Kw(Kw::Effect) => {
                self.bump();
                ItemKind::Effect(self.effect_decl(vis, is_cap)?)
            }
            Tok::Kw(Kw::Trait) => {
                self.bump();
                ItemKind::Trait(self.trait_decl(vis)?)
            }
            Tok::Kw(Kw::Impl) => {
                self.bump();
                ItemKind::Impl(self.impl_decl()?)
            }
            Tok::Kw(Kw::Fn) => {
                self.bump();
                ItemKind::Fn(self.fn_decl(vis, attrs, start)?)
            }
            Tok::Kw(Kw::Let) => {
                self.bump();
                let (name, name_span) = self.expect_lower("for the constant's name")?;
                let ty = if self.eat(&Tok::Colon) { Some(self.ty()?) } else { None };
                self.expect(&Tok::Eq, "after the constant's name")?;
                let value = self.expr()?;
                self.eat(&Tok::Semi);
                ItemKind::Let(LetDecl { vis, name, name_span, ty, value })
            }
            Tok::Kw(Kw::Test) => {
                self.bump();
                let name = self.expect_str("for the test name")?;
                let body = self.block()?;
                ItemKind::Test(TestDecl { name, body })
            }
            Tok::Kw(Kw::Prop) => {
                self.bump();
                let name = self.expect_str("for the property name")?;
                self.expect(&Tok::LParen, "before the property's parameters")?;
                let params = self.params()?;
                let body = self.block()?;
                ItemKind::Prop(PropDecl { name, params, body })
            }
            other => {
                let span = self.span();
                return self.error(
                    span,
                    format!("I was expecting a declaration (`fn`, `type`, `struct`, `effect`, `let`, `test`, ...), but found {}.", other.describe()),
                );
            }
        };
        Ok(Item { kind, span: Span::new(start, self.prev_end()) })
    }

    /// `pub`, `pub(pkg)` or nothing.
    fn visibility(&mut self) -> PResult<Visibility> {
        if !self.eat_kw(Kw::Pub) {
            return Ok(Visibility::Private);
        }
        if self.at(&Tok::LParen) {
            if self.peek_word_at(1, "pkg") && self.peek_at(2) == &Tok::RParen {
                self.bump();
                self.bump();
                self.bump();
                return Ok(Visibility::PubPkg);
            }
            if self.peek_word_at(1, "crate") && self.peek_at(2) == &Tok::RParen {
                let span = Span::new(self.span().start, self.toks[self.pos + 2].span.end);
                return self.error(span, "Package-private visibility in Ker is `pub(pkg)`, not `pub(crate)`.");
            }
            let span = self.span();
            return self.error(span, "The only restricted visibility is `pub(pkg)`.");
        }
        Ok(Visibility::Pub)
    }

    /// Zero or more `@total`, `@fbip`, `@fbip(n)`, `@tco`, `@kernel`.
    fn attrs(&mut self) -> PResult<Vec<Attr>> {
        let mut out: Vec<Attr> = Vec::new();
        while self.at(&Tok::At) {
            let start = self.bump().span.start;
            let name = match self.peek().clone() {
                Tok::Lower(s) => s,
                other => {
                    let span = self.span();
                    return self.error(span, format!("I was expecting an attribute name after `@` (`@total`, `@fbip`, `@tco`, `@kernel`), but found {}.", other.describe()));
                }
            };
            let nspan = self.bump().span;
            let kind = match name.as_str() {
                "total" => AttrKind::Total,
                "tco" => AttrKind::Tco,
                "kernel" => AttrKind::Kernel,
                "fbip" => {
                    if self.eat(&Tok::LParen) {
                        let n = match self.peek().clone() {
                            Tok::Int(n) if (0..=u32::MAX as i64).contains(&n) => {
                                self.bump();
                                n as u32
                            }
                            other => {
                                let span = self.span();
                                return self.error(span, format!("`@fbip(n)` takes a non-negative allocation budget, but found {}.", other.describe()));
                            }
                        };
                        self.expect(&Tok::RParen, "to close `@fbip(...)`")?;
                        AttrKind::Fbip(Some(n))
                    } else {
                        AttrKind::Fbip(None)
                    }
                }
                _ => {
                    return self.error(nspan, format!("`@{}` is not an attribute Ker knows. The attributes are `@total`, `@fbip`, `@fbip(n)`, `@tco` and `@kernel`.", name));
                }
            };
            let span = Span::new(start, self.prev_end());
            if out.iter().any(|a| std::mem::discriminant(&a.kind) == std::mem::discriminant(&kind)) {
                return self.error(span, format!("`{}` is written twice.", Attr { kind, span }.to_text()));
            }
            out.push(Attr { kind, span });
        }
        Ok(out)
    }

    fn use_decl(&mut self, start: usize, vis: Visibility) -> PResult<UseDecl> {
        let mut path = Vec::new();
        let mut items = Vec::new();
        loop {
            match self.peek().clone() {
                Tok::Lower(s) | Tok::Upper(s) => {
                    self.bump();
                    path.push(s);
                }
                Tok::LBrace if !path.is_empty() => {
                    self.bump();
                    while !self.at(&Tok::RBrace) {
                        match self.peek().clone() {
                            Tok::Lower(s) | Tok::Upper(s) => {
                                let sp = self.bump().span;
                                items.push((s, sp));
                            }
                            other => {
                                let span = self.span();
                                return self.error(span, format!("I was expecting a name to import, but found {}.", other.describe()));
                            }
                        }
                        if !self.eat(&Tok::Comma) {
                            break;
                        }
                    }
                    self.expect(&Tok::RBrace, "to close the import list")?;
                    break;
                }
                other => {
                    let span = self.span();
                    return self.error(span, format!("I was expecting a module path after `use`, but found {}.", other.describe()));
                }
            }
            if !self.eat(&Tok::ColonColon) {
                break;
            }
        }
        self.eat(&Tok::Semi);
        Ok(UseDecl { vis, path, items, span: Span::new(start, self.prev_end()) })
    }

    fn type_params(&mut self) -> PResult<Vec<String>> {
        let mut params = Vec::new();
        if self.eat(&Tok::LBracket) {
            while !self.at(&Tok::RBracket) {
                let (n, _) = self.expect_lower("for a type parameter")?;
                params.push(n);
                if !self.eat(&Tok::Comma) {
                    break;
                }
            }
            self.expect(&Tok::RBracket, "to close the type parameters")?;
        }
        Ok(params)
    }

    /// Zero or more data attributes `@name` / `@name(arg, key = arg)` on a
    /// struct field or a variant. Each argument is one literal or name.
    fn meta_attrs(&mut self) -> PResult<Vec<MetaAttr>> {
        let mut out = Vec::new();
        while self.at(&Tok::At) {
            let start = self.bump().span.start;
            let name = match self.peek().clone() {
                Tok::Lower(s) => {
                    self.bump();
                    s
                }
                other => {
                    let span = self.span();
                    return self.error(span, format!("I was expecting an attribute name after `@` (like `@codec(rename = \"id\")`), but found {}.", other.describe()));
                }
            };
            let args = if self.eat(&Tok::LParen) {
                let mut args = Vec::new();
                while !self.at(&Tok::RParen) {
                    let astart = self.span().start;
                    let key = match (self.peek().clone(), self.peek_at(1)) {
                        (Tok::Lower(k), Tok::Eq) => {
                            self.bump();
                            self.bump();
                            Some(k)
                        }
                        _ => None,
                    };
                    let vstart = self.span().start;
                    self.eat(&Tok::Minus);
                    match self.peek() {
                        Tok::Str(_) | Tok::Int(_) | Tok::BigInt(_) | Tok::Float(_) | Tok::Bool(_) | Tok::Lower(_) | Tok::Upper(_) => {
                            self.bump();
                        }
                        other => {
                            let msg = format!("An attribute argument is one literal or name (like `rename = \"id\"`), but found {}.", other.describe());
                            let span = self.span();
                            return self.error(span, msg);
                        }
                    }
                    let value = self.src[vstart..self.prev_end()].to_string();
                    args.push(MetaArg { key, value, span: Span::new(astart, self.prev_end()) });
                    if !self.eat(&Tok::Comma) {
                        break;
                    }
                }
                self.expect(&Tok::RParen, "to close the attribute's arguments")?;
                Some(args)
            } else {
                None
            };
            out.push(MetaAttr { name, args, span: Span::new(start, self.prev_end()) });
        }
        Ok(out)
    }

    /// `{ name: Type, ... }` field definitions (`{` not yet consumed).
    fn field_defs(&mut self, context: &str) -> PResult<Vec<FieldDef>> {
        self.expect(&Tok::LBrace, context)?;
        let mut fields = Vec::new();
        while !self.at(&Tok::RBrace) {
            let fstart = self.span().start;
            let attrs = self.meta_attrs()?;
            let (name, name_span) = self.expect_lower("for a field name")?;
            self.expect(&Tok::Colon, "after the field name (fields need a type, like `port: Int`)")?;
            let ty = self.ty()?;
            fields.push(FieldDef { attrs, name, name_span, ty, span: Span::new(fstart, self.prev_end()) });
            if !self.eat(&Tok::Comma) {
                break;
            }
        }
        self.expect(&Tok::RBrace, "to close the fields")?;
        Ok(fields)
    }

    /// Trailing `derive(A, b::C)` and `invariant expr` / `spec invariant expr` clauses.
    fn derives_and_invariants(&mut self) -> PResult<(Vec<Path>, Vec<Invariant>)> {
        let mut derives = Vec::new();
        if self.at_word("derive") && self.peek_at(1) == &Tok::LParen {
            self.bump();
            self.bump();
            while !self.at(&Tok::RParen) {
                derives.push(self.upper_path("for a trait to derive")?);
                if !self.eat(&Tok::Comma) {
                    break;
                }
            }
            self.expect(&Tok::RParen, "to close `derive(...)`")?;
        }
        let mut invariants = Vec::new();
        loop {
            let is_spec = self.at_word("spec") && self.peek_word_at(1, "invariant");
            if is_spec || self.at_word("invariant") {
                let start = self.bump().span.start;
                if is_spec {
                    self.bump();
                }
                let expr = self.expr()?;
                let span = Span::new(start, expr.span.end);
                invariants.push(Invariant { is_spec, expr, span });
            } else {
                break;
            }
        }
        Ok((derives, invariants))
    }

    fn type_decl(&mut self, vis: Visibility, opaque: bool) -> PResult<TypeDecl> {
        let (name, name_span) = self.expect_upper("for the type name")?;
        let params = self.type_params()?;
        self.expect(&Tok::Eq, "after the type name")?;
        self.eat(&Tok::Bar);
        let mut variants = Vec::new();
        loop {
            let vstart = self.span().start;
            let attrs = self.meta_attrs()?;
            let (vname, _) = self.expect_upper("for a constructor name")?;
            let fields = if self.eat(&Tok::LParen) {
                let mut fields = Vec::new();
                while !self.at(&Tok::RParen) {
                    fields.push(self.ty()?);
                    if !self.eat(&Tok::Comma) {
                        break;
                    }
                }
                self.expect(&Tok::RParen, "to close the constructor fields")?;
                VariantFields::Tuple(fields)
            } else if self.at(&Tok::LBrace) {
                VariantFields::Named(self.field_defs("to start the constructor's fields")?)
            } else {
                VariantFields::Tuple(Vec::new())
            };
            variants.push(Variant { attrs, name: vname, fields, span: Span::new(vstart, self.prev_end()) });
            if !self.eat(&Tok::Bar) {
                break;
            }
        }
        let (derives, invariants) = self.derives_and_invariants()?;
        Ok(TypeDecl { vis, opaque, name, name_span, params, variants, derives, invariants })
    }

    fn struct_decl(&mut self, vis: Visibility, opaque: bool) -> PResult<StructDecl> {
        let (name, name_span) = self.expect_upper("for the struct name")?;
        let params = self.type_params()?;
        let fields = self.field_defs("to start the struct's fields")?;
        let (derives, invariants) = self.derives_and_invariants()?;
        Ok(StructDecl { vis, opaque, name, name_span, params, fields, derives, invariants })
    }

    /// An effect operation or trait method signature. `start` is where its
    /// attributes / modifier began.
    fn op_sig(&mut self, start: usize, attrs: Vec<Attr>, modifier: Option<OpMod>) -> PResult<OpSig> {
        let (name, _) = self.expect_lower("for an operation name")?;
        self.expect(&Tok::LParen, "after the operation name")?;
        let mut params = Vec::new();
        while !self.at(&Tok::RParen) {
            let (p, _) = self.expect_lower("for a parameter name")?;
            self.expect(&Tok::Colon, "after the parameter name (operations need parameter types)")?;
            let t = self.ty()?;
            params.push((p, t));
            if !self.eat(&Tok::Comma) {
                break;
            }
        }
        self.expect(&Tok::RParen, "to close the parameters")?;
        self.expect(&Tok::Arrow, "before the result type")?;
        let ret = self.ty()?;
        let row = if self.eat(&Tok::Bang) { Some(self.row()?) } else { None };
        Ok(OpSig { name, params, ret, row, span: Span::new(start, self.prev_end()), modifier, attrs, default_body: None })
    }

    /// `tail` / `abort` / `multi` before an operation name. Bare is at-most-once.
    fn op_modifier(&mut self) -> PResult<Option<OpMod>> {
        if let Tok::Lower(w) = self.peek().clone() {
            if matches!(self.peek_at(1), Tok::Lower(_)) {
                match w.as_str() {
                    "tail" => {
                        self.bump();
                        return Ok(Some(OpMod::Tail));
                    }
                    "abort" => {
                        self.bump();
                        return Ok(Some(OpMod::Abort));
                    }
                    "multi" => {
                        self.bump();
                        return Ok(Some(OpMod::Multi));
                    }
                    "ctl" => {
                        let span = self.span();
                        return self.error(span, "Effect operations are at-most-once by default; omit `ctl` and write the operation name directly.");
                    }
                    "fun" => {
                        let span = self.span();
                        return self.error(span, "Tail-resumptive effect operations use `tail`, not `fun`.");
                    }
                    _ => {}
                }
            }
        }
        Ok(None)
    }

    fn effect_decl(&mut self, vis: Visibility, is_cap: bool) -> PResult<EffectDecl> {
        let (name, name_span) = self.expect_upper("for the effect name")?;
        let params = self.type_params()?;
        self.expect(&Tok::LBrace, "to start the effect's operations")?;
        let mut ops = Vec::new();
        while !self.at(&Tok::RBrace) {
            let start = self.span().start;
            let attrs = self.attrs()?;
            let modifier = self.op_modifier()?;
            ops.push(self.op_sig(start, attrs, modifier)?);
            if !self.eat(&Tok::Comma) && !self.eat(&Tok::Semi) {
                break;
            }
        }
        self.expect(&Tok::RBrace, "to close the effect")?;
        Ok(EffectDecl { vis, is_cap, name, name_span, params, ops })
    }

    fn trait_decl(&mut self, vis: Visibility) -> PResult<TraitDecl> {
        let (name, name_span) = self.expect_upper("for the trait name")?;
        let params = self.type_params()?;
        if params.len() != 1 {
            return self.error(name_span, "A trait takes exactly one type parameter, like `trait Num[a]`.");
        }
        let mut supertraits = Vec::new();
        if self.eat(&Tok::Colon) {
            loop {
                supertraits.push(self.bound()?);
                if !self.eat(&Tok::Comma) {
                    break;
                }
            }
        }
        self.expect(&Tok::LBrace, "to start the trait's methods")?;
        let mut methods = Vec::new();
        let mut assoc_types = Vec::new();
        while !self.at(&Tok::RBrace) {
            let start = self.span().start;
            if self.eat_kw(Kw::Type) {
                let (n, _) = self.expect_upper("for the associated type's name")?;
                assoc_types.push((n, Span::new(start, self.prev_end())));
                self.eat(&Tok::Semi);
                self.eat(&Tok::Comma);
                continue;
            }
            let attrs = self.attrs()?;
            if !self.eat_kw(Kw::Fn) {
                let found = self.peek().describe();
                let span = self.span();
                return self.error(span, format!("I was expecting `fn` before a trait method (write `fn name(...) -> Ret`), but found {}.", found));
            }
            let mut sig = self.op_sig(start, attrs, None)?;
            if self.at(&Tok::LBrace) {
                sig.default_body = Some(self.block()?);
                sig.span = Span::new(start, self.prev_end());
            }
            methods.push(sig);
            self.eat(&Tok::Comma);
            self.eat(&Tok::Semi);
        }
        self.expect(&Tok::RBrace, "to close the trait")?;
        Ok(TraitDecl { vis, name, name_span, param: params.into_iter().next().unwrap(), supertraits, assoc_types, methods })
    }

    /// Inside type arguments, `+ - *` are reserved for tensor shapes.
    fn reject_shape_arith(&mut self) -> PResult<()> {
        if matches!(self.peek(), Tok::Plus | Tok::Minus | Tok::Star) {
            let span = self.span();
            return self.shape_reserved(span, &format!("`{}` inside type arguments", self.peek().punct_str()));
        }
        Ok(())
    }

    fn shape_reserved<T>(&mut self, span: Span, what: &str) -> PResult<T> {
        self.error_code(
            "E_RESERVED_SHAPE_SYNTAX",
            span,
            format!("{} is reserved for tensor shapes (`std::tensor`, Ker v0.8). Write array types as `Array[T]`.", what),
        )
    }

    fn bound(&mut self) -> PResult<Bound> {
        let start = self.span().start;
        let trait_name = self.upper_path("for a trait name")?;
        self.expect(&Tok::LBracket, "after the trait name")?;
        let ty = self.ty()?;
        self.reject_shape_arith()?;
        let mut assoc_eqs = Vec::new();
        while self.eat(&Tok::Comma) {
            if self.at(&Tok::RBracket) {
                break;
            }
            let (n, nspan) = self.expect_upper("for an associated type (as in `Iterable[c, Item = Int]`)")?;
            self.expect(&Tok::Eq, "after the associated type's name")?;
            let t = self.ty()?;
            self.reject_shape_arith()?;
            assoc_eqs.push((n, t, Span::new(nspan.start, self.prev_end())));
        }
        self.expect(&Tok::RBracket, "after the bound's type")?;
        Ok(Bound { trait_name, ty, assoc_eqs, span: Span::new(start, self.prev_end()) })
    }

    fn bounds(&mut self) -> PResult<Vec<Bound>> {
        let mut out = Vec::new();
        if self.eat_kw(Kw::Where) {
            loop {
                out.push(self.bound()?);
                if !self.eat(&Tok::Comma) {
                    break;
                }
            }
        }
        Ok(out)
    }

    fn upper_path(&mut self, context: &str) -> PResult<Path> {
        let start = self.span().start;
        let mut qual = Vec::new();
        loop {
            match self.peek().clone() {
                Tok::Lower(s) if self.peek_at(1) == &Tok::ColonColon => {
                    self.bump();
                    self.bump();
                    qual.push(s);
                }
                Tok::Upper(s) => {
                    self.bump();
                    if self.at(&Tok::ColonColon) && matches!(self.peek_at(1), Tok::Upper(_)) {
                        self.bump();
                        qual.push(s);
                    } else {
                        return Ok(Path { qual, name: s, span: Span::new(start, self.prev_end()) });
                    }
                }
                other => {
                    let span = self.span();
                    return self.error(span, format!("I was expecting a capitalized name {}, but found {}.", context, other.describe()));
                }
            }
        }
    }

    fn impl_decl(&mut self) -> PResult<ImplDecl> {
        let trait_name = self.upper_path("for the trait being implemented")?;
        self.expect(&Tok::LBracket, "after the trait name")?;
        let ty = self.ty()?;
        self.reject_shape_arith()?;
        self.expect(&Tok::RBracket, "after the implementing type")?;
        let bounds = self.bounds()?;
        self.expect(&Tok::LBrace, "to start the impl body")?;
        let mut methods = Vec::new();
        let mut assoc_types = Vec::new();
        while !self.at(&Tok::RBrace) {
            let start = self.span().start;
            if self.eat_kw(Kw::Type) {
                let (n, _) = self.expect_upper("for the associated type's name")?;
                self.expect(&Tok::Eq, "after the associated type's name (as in `type Item = a;`)")?;
                let t = self.ty()?;
                assoc_types.push((n, t, Span::new(start, self.prev_end())));
                if !self.eat(&Tok::Semi) && !self.eat(&Tok::Comma) && !self.at(&Tok::RBrace) {
                    self.expect(&Tok::Semi, "after the associated type")?;
                }
                continue;
            }
            let attrs = self.attrs()?;
            self.expect(&Tok::Kw(Kw::Fn), "to start a method")?;
            methods.push(self.fn_decl(Visibility::Private, attrs, start)?);
        }
        self.expect(&Tok::RBrace, "to close the impl")?;
        Ok(ImplDecl { trait_name, ty, bounds, assoc_types, methods })
    }

    fn params(&mut self) -> PResult<Vec<Param>> {
        // `(` already consumed.
        let mut params = Vec::new();
        while !self.at(&Tok::RParen) {
            let simple = matches!(self.peek(), Tok::Lower(_)) && matches!(self.peek_at(1), Tok::Colon | Tok::Comma | Tok::RParen);
            if simple {
                let (name, sp) = self.expect_lower("for a parameter name")?;
                let ty = if self.eat(&Tok::Colon) { Some(self.ty()?) } else { None };
                let id = self.id();
                params.push(Param { id, name, ty, span: Span::new(sp.start, self.prev_end()), pat: None });
            } else {
                // An irrefutable destructuring parameter: `Dual(a, da): Dual`.
                let start = self.span().start;
                let pat = match self.pat() {
                    Ok(p) => p,
                    Err(()) => {
                        if let Some(d) = self.diags.last_mut() {
                            d.message.push_str(" A parameter is a name (`x`, `x: Int`) or an irrefutable pattern (`(a, b)`, `Dual(x, dx): Dual`).");
                        }
                        return Err(());
                    }
                };
                let ty = if self.eat(&Tok::Colon) { Some(self.ty()?) } else { None };
                let id = self.id();
                let name = format!("${}", params.len());
                params.push(Param { id, name, ty, span: Span::new(start, self.prev_end()), pat: Some(pat) });
            }
            if !self.eat(&Tok::Comma) {
                break;
            }
        }
        self.expect(&Tok::RParen, "to close the parameters")?;
        Ok(params)
    }

    fn fn_decl(&mut self, vis: Visibility, attrs: Vec<Attr>, start: usize) -> PResult<FnDecl> {
        let (name, name_span) = self.expect_lower("for the function name")?;
        self.expect(&Tok::LParen, "after the function name")?;
        let params = self.params()?;
        let mut ret = None;
        let mut row = None;
        if self.eat(&Tok::Arrow) {
            ret = Some(self.ty_no_arrow_row()?);
            if self.eat(&Tok::Bang) {
                row = Some(self.row()?);
            }
        }
        let bounds = self.bounds()?;
        let mut contracts = Vec::new();
        loop {
            let spec = self.at_word("spec") && matches!(self.peek_at(1), Tok::Kw(Kw::Requires | Kw::Ensures));
            let next = if spec { self.peek_at(1).clone() } else { self.peek().clone() };
            let kind = match (spec, next) {
                (false, Tok::Kw(Kw::Requires)) => ContractKind::Requires,
                (false, Tok::Kw(Kw::Ensures)) => ContractKind::Ensures,
                (false, Tok::Kw(Kw::Decreases)) => ContractKind::Decreases,
                (true, Tok::Kw(Kw::Requires)) => ContractKind::SpecRequires,
                (true, Tok::Kw(Kw::Ensures)) => ContractKind::SpecEnsures,
                _ => break,
            };
            let cstart = self.bump().span.start;
            if spec {
                self.bump();
            }
            let expr = self.expr()?;
            let result_id = self.id();
            contracts.push(Contract { kind, expr, span: Span::new(cstart, self.prev_end()), result_id });
        }
        // `fn square(x) = x * x` is shorthand for `fn square(x) { x * x }`.
        // `=` never continues a type, bound or contract expression, so the
        // form is unambiguous; the formatter prints the braced form.
        let body = if self.eat(&Tok::Eq) {
            let e = self.expr()?;
            let span = e.span;
            Block { stmts: Vec::new(), tail: Some(Box::new(e)), span }
        } else {
            self.block()?
        };
        let id = self.id();
        Ok(FnDecl { vis, attrs, id, name, name_span, params, ret, row, bounds, contracts, body, span: Span::new(start, self.prev_end()) })
    }

    // -----------------------------------------------------------------------
    // Types

    /// A return type: like `ty` but a trailing `!` belongs to the enclosing
    /// signature (so `-> Int ! {Console}` is the row of the declaration).
    fn ty_no_arrow_row(&mut self) -> PResult<TypeExpr> {
        let start = self.span().start;
        let t = self.ty_atom()?;
        if self.eat(&Tok::Arrow) {
            let ret = self.ty_no_arrow_row()?;
            return Ok(TypeExpr::Fn { params: vec![t], ret: Box::new(ret), row: None, span: Span::new(start, self.prev_end()), is_total: false });
        }
        Ok(t)
    }

    pub fn ty(&mut self) -> PResult<TypeExpr> {
        let start = self.span().start;
        let t = self.ty_atom()?;
        if self.eat(&Tok::Arrow) {
            let ret = self.nested(|p| p.ty_atom_or_fn_ret())?;
            let row = if self.eat(&Tok::Bang) { Some(self.row()?) } else { None };
            return Ok(TypeExpr::Fn { params: vec![t], ret: Box::new(ret), row, span: Span::new(start, self.prev_end()), is_total: false });
        }
        Ok(t)
    }

    fn ty_atom(&mut self) -> PResult<TypeExpr> {
        self.nested(|p| p.ty_atom_inner())
    }

    /// `[T, ...]` type arguments (the `[` already consumed).
    fn type_args(&mut self, context: &str) -> PResult<Vec<TypeExpr>> {
        let mut args = Vec::new();
        while !self.at(&Tok::RBracket) {
            args.push(self.ty()?);
            self.reject_shape_arith()?;
            if !self.eat(&Tok::Comma) {
                break;
            }
        }
        self.expect(&Tok::RBracket, context)?;
        Ok(args)
    }

    fn ty_atom_inner(&mut self) -> PResult<TypeExpr> {
        let start = self.span().start;
        match self.peek().clone() {
            Tok::Lower(w) if w == "total" && self.peek_at(1) == &Tok::LParen => {
                self.bump();
                let t = self.ty_atom_inner()?;
                match t {
                    TypeExpr::Fn { params, ret, row, .. } => Ok(TypeExpr::Fn { params, ret, row, span: Span::new(start, self.prev_end()), is_total: true }),
                    other => self.error(other.span(), "`total` must be followed by a function type, like `total (Int) -> Int`."),
                }
            }
            Tok::LParen => {
                self.bump();
                let mut items = Vec::new();
                while !self.at(&Tok::RParen) {
                    items.push(self.ty()?);
                    if !self.eat(&Tok::Comma) {
                        break;
                    }
                }
                self.expect(&Tok::RParen, "to close the parenthesized types")?;
                if self.eat(&Tok::Arrow) {
                    let ret = self.ty_atom_or_fn_ret()?;
                    let row = if self.eat(&Tok::Bang) { Some(self.row()?) } else { None };
                    return Ok(TypeExpr::Fn { params: items, ret: Box::new(ret), row, span: Span::new(start, self.prev_end()), is_total: false });
                }
                if items.len() == 1 {
                    Ok(items.pop().unwrap())
                } else {
                    Ok(TypeExpr::Tuple(items, Span::new(start, self.prev_end())))
                }
            }
            Tok::LBrace => {
                self.bump();
                let mut fields = Vec::new();
                let mut rest = None;
                while !self.at(&Tok::RBrace) {
                    if self.eat(&Tok::Bar) {
                        rest = Some(self.expect_lower("for the record's row variable")?.0);
                        break;
                    }
                    let (n, _) = self.expect_lower("for a field name")?;
                    self.expect(&Tok::Colon, "after the field name")?;
                    fields.push((n, self.ty()?));
                    if self.at(&Tok::Bar) {
                        continue;
                    }
                    if !self.eat(&Tok::Comma) {
                        break;
                    }
                }
                self.expect(&Tok::RBrace, "to close the record type")?;
                Ok(TypeExpr::Record { fields, rest, span: Span::new(start, self.prev_end()) })
            }
            Tok::Lower(s) if s == "_" && self.peek_at(1) != &Tok::ColonColon => {
                self.bump();
                Ok(TypeExpr::Infer(Span::new(start, self.prev_end())))
            }
            Tok::Lower(s) if self.peek_at(1) != &Tok::ColonColon => {
                self.bump();
                Ok(TypeExpr::Var(s, Span::new(start, self.prev_end())))
            }
            Tok::Lower(_) | Tok::Upper(_) => {
                let path = self.upper_path("for a type name")?;
                let args = if self.eat(&Tok::LBracket) { self.type_args("to close the type arguments")? } else { Vec::new() };
                Ok(TypeExpr::Named { path, args, span: Span::new(start, self.prev_end()) })
            }
            Tok::LBracket => {
                let span = self.span();
                self.shape_reserved(span, "A bare `[...]` in a type")
            }
            Tok::Int(_) | Tok::BigInt(_) => {
                let span = self.span();
                self.shape_reserved(span, "An integer literal in a type")
            }
            Tok::DotDot => {
                let span = Span::new(start, self.toks[(self.pos + 1).min(self.toks.len() - 1)].span.end);
                self.shape_reserved(span, "`..name` in a type")
            }
            other => {
                let span = self.span();
                self.error(span, format!("I was expecting a type, but found {}.", other.describe()))
            }
        }
    }

    /// Result type of a parenthesized function type: a full type without
    /// consuming a trailing `!` that belongs to this arrow.
    fn ty_atom_or_fn_ret(&mut self) -> PResult<TypeExpr> {
        let start = self.span().start;
        let t = self.ty_atom()?;
        if self.eat(&Tok::Arrow) {
            let ret = self.nested(|p| p.ty_atom_or_fn_ret())?;
            let row = if self.eat(&Tok::Bang) { Some(self.row()?) } else { None };
            return Ok(TypeExpr::Fn { params: vec![t], ret: Box::new(ret), row, span: Span::new(start, self.prev_end()), is_total: false });
        }
        Ok(t)
    }

    fn row(&mut self) -> PResult<RowExpr> {
        let start = self.span().start;
        match self.peek().clone() {
            Tok::Lower(s) => {
                self.bump();
                Ok(RowExpr { labels: Vec::new(), rest: Some(s), span: Span::new(start, self.prev_end()) })
            }
            Tok::Upper(_) => {
                let label = self.row_label()?;
                Ok(RowExpr { labels: vec![label], rest: None, span: Span::new(start, self.prev_end()) })
            }
            Tok::LBrace => {
                self.bump();
                let mut labels = Vec::new();
                let mut rest = None;
                while !self.at(&Tok::RBrace) {
                    if self.eat(&Tok::Bar) {
                        rest = Some(self.expect_lower("for the row variable")?.0);
                        break;
                    }
                    labels.push(self.row_label()?);
                    if self.at(&Tok::Bar) {
                        continue;
                    }
                    if !self.eat(&Tok::Comma) {
                        break;
                    }
                }
                self.expect(&Tok::RBrace, "to close the effect row")?;
                Ok(RowExpr { labels, rest, span: Span::new(start, self.prev_end()) })
            }
            other => {
                let span = self.span();
                self.error(span, format!("I was expecting an effect row like `{{Console}}` after `!`, but found {}.", other.describe()))
            }
        }
    }

    fn row_label(&mut self) -> PResult<RowLabel> {
        let start = self.span().start;
        let name = self.upper_path("for an effect name")?;
        let args = if self.eat(&Tok::LBracket) { self.type_args("to close the effect's type arguments")? } else { Vec::new() };
        let instance = if self.eat(&Tok::At) { Some(self.ty_atom()?) } else { None };
        Ok(RowLabel { name, args, instance, span: Span::new(start, self.prev_end()) })
    }

    // -----------------------------------------------------------------------
    // Blocks and statements

    fn block(&mut self) -> PResult<Block> {
        let start = self.expect(&Tok::LBrace, "to start a block")?.start;
        self.block_rest(start)
    }

    fn block_rest(&mut self, start: usize) -> PResult<Block> {
        self.struct_ok(|p| p.block_rest_inner(start))
    }

    /// After a statement: `;`, or nothing before the closing `}`.
    fn end_stmt(&mut self, what: &str) -> PResult<()> {
        if !self.eat(&Tok::Semi) && !self.at(&Tok::RBrace) {
            self.expect(&Tok::Semi, what)?;
        }
        Ok(())
    }

    fn block_rest_inner(&mut self, start: usize) -> PResult<Block> {
        let mut stmts = Vec::new();
        let mut tail = None;
        loop {
            if self.at(&Tok::RBrace) {
                break;
            }
            if self.at(&Tok::Eof) {
                let span = self.span();
                return self.error(span, "This block is missing its closing `}`.");
            }
            let sstart = self.span().start;
            if self.eat_kw(Kw::Let) {
                let pat = self.pat()?;
                let ty = if self.eat(&Tok::Colon) { Some(self.ty()?) } else { None };
                self.expect(&Tok::Eq, "in this `let`")?;
                let value = self.expr()?;
                let span = Span::new(sstart, self.prev_end());
                stmts.push(Stmt::Let { pat, ty, value, span });
                self.end_stmt("after this `let`")?;
                continue;
            }
            if self.eat_kw(Kw::Var) {
                let (name, name_span) = self.expect_lower("for the variable's name (`var` binds one name, like `var total = 0`)")?;
                let ty = if self.eat(&Tok::Colon) { Some(self.ty()?) } else { None };
                self.expect(&Tok::Eq, "in this `var` (a `var` needs an initial value)")?;
                let value = self.expr()?;
                let id = self.id();
                let span = Span::new(sstart, self.prev_end());
                stmts.push(Stmt::Var { id, name, name_span, ty, value, span });
                self.end_stmt("after this `var`")?;
                continue;
            }
            if self.eat_kw(Kw::With) {
                let pat = if self.statement_has(&Tok::LArrow) {
                    let p = self.pat()?;
                    self.expect(&Tok::LArrow, "after the `with` pattern (as in `with x <- f(a);`)")?;
                    Some(p)
                } else {
                    None
                };
                let expr = self.postfix_expr()?;
                let span = Span::new(sstart, self.prev_end());
                stmts.push(Stmt::With { pat, expr, span });
                self.end_stmt("after this `with` (the rest of the block is passed as a function)")?;
                continue;
            }
            if self.at(&Tok::At) {
                let attrs = self.attrs()?;
                if !(self.at_kw(Kw::Fn) && matches!(self.peek_at(1), Tok::Lower(_))) {
                    let span = attrs.last().map(|a| a.span).unwrap_or_else(|| self.span());
                    return self.error(span, "Attributes like `@total` go on functions (`@total fn f(...)`).");
                }
                self.bump();
                let f = self.fn_decl(Visibility::Private, attrs, sstart)?;
                stmts.push(Stmt::Fn(Box::new(f)));
                self.eat(&Tok::Semi);
                continue;
            }
            if self.at_kw(Kw::Fn) && matches!(self.peek_at(1), Tok::Lower(_)) {
                self.bump();
                let f = self.fn_decl(Visibility::Private, Vec::new(), sstart)?;
                stmts.push(Stmt::Fn(Box::new(f)));
                self.eat(&Tok::Semi);
                continue;
            }
            let e = self.expr()?;
            let assign = match self.peek() {
                Tok::Eq => Some(None),
                Tok::PlusEq => Some(Some(AssignOp::Add)),
                Tok::MinusEq => Some(Some(AssignOp::Sub)),
                Tok::StarEq => Some(Some(AssignOp::Mul)),
                Tok::SlashEq => Some(Some(AssignOp::Div)),
                _ => None,
            };
            if let Some(op) = assign {
                let target = self.place_of(e)?;
                self.bump();
                let value = self.expr()?;
                let span = Span::new(sstart, self.prev_end());
                stmts.push(Stmt::Assign { target, op, value, span });
                self.end_stmt("after this assignment")?;
                continue;
            }
            if self.eat(&Tok::Semi) {
                stmts.push(Stmt::Expr(e));
            } else if self.at(&Tok::RBrace) {
                tail = Some(Box::new(e));
                break;
            } else if e.is_block_like() {
                stmts.push(Stmt::Expr(e));
            } else {
                let found = self.peek().describe();
                let span = self.span();
                return self.error(
                    span,
                    format!("I was expecting `;` or `}}` after this expression, but found {}. Statements inside a block are separated by `;`.", found),
                );
            }
        }
        let end = self.expect(&Tok::RBrace, "to close the block")?.end;
        Ok(Block { stmts, tail, span: Span::new(start, end) })
    }

    /// Turn the left side of `=` / `+=` into a place: `x`, `xs[i]`, `cfg.port`,
    /// `q[i].pos.x`, `grid[i][j]`.
    fn place_of(&mut self, e: Expr) -> PResult<Place> {
        let span = e.span;
        let mut segs = Vec::new();
        let mut cur = e;
        loop {
            match cur.kind {
                ExprKind::Index(base, idx) => {
                    segs.push(PlaceSeg::Index(*idx));
                    cur = *base;
                }
                ExprKind::Field(base, name, nspan) => {
                    segs.push(PlaceSeg::Field(name, nspan));
                    cur = *base;
                }
                ExprKind::Var(path) if path.qual.is_empty() => {
                    segs.reverse();
                    return Ok(Place { id: cur.id, name: path.name, name_span: path.span, segs, span });
                }
                _ => {
                    return self.error(span, "You can only assign to a `var` name or a field/index path like `cfg.port`, `xs[i]`, or `q[i].pos.x`. Use `==` to compare.");
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Expressions

    pub fn expr(&mut self) -> PResult<Expr> {
        self.nested(|p| p.binary(1))
    }

    fn peek_binop(&self) -> Option<BinOp> {
        Some(match self.peek() {
            Tok::PipeGt => BinOp::Pipe,
            Tok::OrOr => BinOp::Or,
            Tok::AndAnd => BinOp::And,
            Tok::EqEq => BinOp::Eq,
            Tok::Ne => BinOp::Ne,
            Tok::Lt => BinOp::Lt,
            Tok::Le => BinOp::Le,
            Tok::Gt => BinOp::Gt,
            Tok::Ge => BinOp::Ge,
            Tok::PlusPlus => BinOp::Concat,
            Tok::Plus => BinOp::Add,
            Tok::Minus => BinOp::Sub,
            Tok::Star => BinOp::Mul,
            Tok::Slash => BinOp::Div,
            Tok::Percent => BinOp::Mod,
            _ => return None,
        })
    }

    fn binary(&mut self, min_prec: u8) -> PResult<Expr> {
        let mut lhs = self.unary()?;
        let mut chain = 0;
        loop {
            if self.at(&Tok::At) {
                let span = self.span();
                return self.error_code(
                    "E_RESERVED_MATMUL",
                    span,
                    "The `@` matrix-multiplication operator is reserved for `std::tensor` (Ker v0.8). Use `array::dot(a, b)` or `matmul(a, b)`.",
                );
            }
            let Some(op) = self.peek_binop() else { break };
            let prec = op.precedence();
            if prec < min_prec {
                break;
            }
            // Each link nests the left operand one level deeper.
            chain += 1;
            self.check_depth(chain)?;
            self.bump();
            let rhs = self.binary(prec + 1)?;
            if op == BinOp::Pipe {
                self.claim_placeholders(&rhs)?;
            }
            let span = lhs.span.to(rhs.span);
            let id = self.id();
            lhs = Expr { id, kind: ExprKind::Binary(op, Box::new(lhs), Box::new(rhs)), span };
        }
        Ok(lhs)
    }

    /// `x |> f(a, _)`: the `_` arguments of the call right of `|>` are the
    /// legitimate placeholders.
    fn claim_placeholders(&mut self, rhs: &Expr) -> PResult<()> {
        if let ExprKind::Call(_, args) = &rhs.kind {
            let holes: Vec<Span> = args.iter().filter(|a| matches!(a.kind, ExprKind::Placeholder)).map(|a| a.span).collect();
            if holes.len() > 1 {
                return self.error(holes[1], "A piped call can have only one `_` placeholder.");
            }
            self.placeholders.retain(|s| !holes.contains(s));
        }
        Ok(())
    }

    fn unary(&mut self) -> PResult<Expr> {
        let start = self.span().start;
        let op = match self.peek() {
            Tok::Minus => Some(UnOp::Neg),
            Tok::Kw(Kw::Not) => Some(UnOp::Not),
            _ => None,
        };
        if let Some(op) = op {
            self.bump();
            let e = self.nested(|p| p.unary())?;
            let span = Span::new(start, e.span.end);
            let id = self.id();
            // `-9223372036854775808` is `Int`'s minimum, although its
            // magnitude alone does not fit.
            if let (UnOp::Neg, ExprKind::BigInt(digits)) = (op, &e.kind) {
                if digits.trim_start_matches('0') == "9223372036854775808" {
                    return Ok(Expr { id, kind: ExprKind::Int(i64::MIN), span });
                }
            }
            return Ok(Expr { id, kind: ExprKind::Unary(op, Box::new(e)), span });
        }
        self.postfix_expr()
    }

    fn postfix_expr(&mut self) -> PResult<Expr> {
        let mut e = self.primary()?;
        let mut chain = 0;
        loop {
            if matches!(self.peek(), Tok::LParen | Tok::Dot | Tok::LBracket | Tok::Question) {
                chain += 1;
                self.check_depth(chain)?;
            }
            match self.peek() {
                Tok::LParen => {
                    self.bump();
                    let args = self.expr_list(&Tok::RParen, "to close the arguments")?;
                    let span = Span::new(e.span.start, self.prev_end());
                    let id = self.id();
                    e = Expr { id, kind: ExprKind::Call(Box::new(e), args), span };
                }
                Tok::Dot => {
                    self.bump();
                    let (name, nspan) = self.expect_lower("for a field name after `.`")?;
                    let span = Span::new(e.span.start, self.prev_end());
                    let id = self.id();
                    e = Expr { id, kind: ExprKind::Field(Box::new(e), name, nspan), span };
                }
                Tok::LBracket => {
                    let open = self.bump().span;
                    let idx = self.struct_ok(|p| p.index_expr(open))?;
                    self.expect(&Tok::RBracket, "to close the index")?;
                    let span = Span::new(e.span.start, self.prev_end());
                    let id = self.id();
                    e = Expr { id, kind: ExprKind::Index(Box::new(e), Box::new(idx)), span };
                }
                Tok::Question => {
                    self.bump();
                    let span = Span::new(e.span.start, self.prev_end());
                    let id = self.id();
                    e = Expr { id, kind: ExprKind::Try(Box::new(e)), span };
                }
                _ => break,
            }
        }
        Ok(e)
    }

    /// Inside `e[...]`: one index, or `e[i, j]` (the tuple index `(i, j)`);
    /// slices `e[a:b]` are reserved.
    fn index_expr(&mut self, open: Span) -> PResult<Expr> {
        let slice = |p: &mut Self, span: Span| -> PResult<Expr> {
            p.error_code(
                "E_RESERVED_SLICE_SYNTAX",
                span,
                "Slice syntax `e[a:b]` is reserved for `std::tensor` (Ker v0.8). Use `array::slice(xs, a, b)` for arrays.",
            )
        };
        if self.at(&Tok::Colon) {
            let span = self.span();
            return slice(self, span);
        }
        let first = self.expr()?;
        if self.at(&Tok::Colon) {
            let span = Span::new(open.start, self.span().end);
            return slice(self, span);
        }
        if !self.at(&Tok::Comma) {
            return Ok(first);
        }
        let start = first.span.start;
        let mut items = vec![first];
        while self.eat(&Tok::Comma) {
            if self.at(&Tok::RBracket) {
                break;
            }
            items.push(self.expr()?);
            if self.at(&Tok::Colon) {
                let span = self.span();
                return slice(self, span);
            }
        }
        if items.len() == 1 {
            return Ok(items.pop().unwrap());
        }
        Ok(self.mk(ExprKind::Tuple(items), start))
    }

    fn expr_list(&mut self, close: &Tok, context: &str) -> PResult<Vec<Expr>> {
        self.struct_ok(|p| {
            let mut items = Vec::new();
            while !p.at(close) {
                items.push(p.expr()?);
                if !p.eat(&Tok::Comma) {
                    break;
                }
            }
            p.expect(close, context)?;
            Ok(items)
        })
    }

    fn mk(&mut self, kind: ExprKind, start: usize) -> Expr {
        let id = self.id();
        Expr { id, kind, span: Span::new(start, self.prev_end()) }
    }

    /// Parse the expression (and optional Python format spec `:spec`) inside an
    /// interpolation `{...}` at `span`.
    fn interp_expr(&mut self, span: Span) -> PResult<(Expr, Option<String>)> {
        let (expr_span, spec) = match split_interp_format_spec(self.src, span) {
            Some((es, ss)) => {
                let spec_str = &self.src[ss.start..ss.end];
                if !is_valid_format_spec(spec_str) {
                    return self.error_code(
                        "E_FORMAT_SPEC",
                        ss,
                        format!("`{}` is not a valid format specifier (examples: `.4f`, `04d`, `>10`, `.2e`, `.1%`, `,`).", spec_str),
                    );
                }
                (es, Some(spec_str.to_string()))
            }
            None => (span, None),
        };
        if self.src[expr_span.start..expr_span.end].trim().is_empty() {
            return self.error(span, "This interpolation is missing an expression before `:`.");
        }
        let lexed = lex_range(self.src, expr_span.start, expr_span.end, self.source);
        let lex_errors = lexed.diagnostics.iter().any(|d| d.is_error());
        self.diags.extend(lexed.diagnostics.iter().cloned());
        if lex_errors {
            return Err(());
        }
        if let Some(c) = lexed.comments.first() {
            return self.error(c.span, "Comments are not allowed inside a string interpolation `{...}`.");
        }
        self.check_depth(1)?;
        let (result, diags, placeholders) = {
            let mut sub = Parser::new(&lexed.tokens, self.source, Vec::new(), &mut *self.next_id, self.src);
            sub.depth = self.depth + 1;
            let r = sub.expr();
            let r = match r {
                Ok(e) if sub.at(&Tok::Eof) => Ok(e),
                Ok(_) => {
                    let found = sub.peek().describe();
                    let sp = sub.span();
                    sub.error(sp, format!("I was expecting `}}` to end this interpolation, but found {}.", found))
                }
                Err(()) => Err(()),
            };
            (r, std::mem::take(&mut sub.diags), std::mem::take(&mut sub.placeholders))
        };
        self.diags.extend(diags);
        self.placeholders.extend(placeholders);
        let expr = result?;
        if spec.is_none()
            && matches!(
                expr.kind,
                ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Str(_) | ExprKind::Bool(_) | ExprKind::Unit
            )
        {
            return self.error_code(
                "E_INTERP_LITERAL",
                span,
                format!(
                    "Bare literal `{{{}}}` inside a string interpolation is usually accidental (for example a regex quantifier like `\"\\d{{4}}\"`). Write `{{{{{}}}}}` for literal braces or use a raw string `r\"...\"`.",
                    &self.src[expr_span.start..expr_span.end].trim(),
                    &self.src[expr_span.start..expr_span.end].trim()
                ),
            );
        }
        Ok((expr, spec))
    }

    fn primary(&mut self) -> PResult<Expr> {
        let start = self.span().start;
        let tok = self.peek().clone();
        match tok {
            Tok::Int(i) => {
                self.bump();
                Ok(self.mk(ExprKind::Int(i), start))
            }
            Tok::BigInt(digits) => {
                self.bump();
                Ok(self.mk(ExprKind::BigInt(digits), start))
            }
            Tok::Float(f) => {
                self.bump();
                Ok(self.mk(ExprKind::Float(f), start))
            }
            Tok::Str(s) => {
                self.bump();
                Ok(self.mk(ExprKind::Str(s), start))
            }
            Tok::Interp(parts) => {
                self.bump();
                let mut out = Vec::new();
                for part in parts {
                    match part {
                        InterpTok::Lit(s) => out.push(InterpPart::Lit(s)),
                        InterpTok::Expr(sp) => {
                            let (expr, spec) = self.interp_expr(sp)?;
                            out.push(InterpPart::Expr { expr, spec });
                        }
                    }
                }
                Ok(self.mk(ExprKind::Interp(out), start))
            }
            Tok::Bool(b) => {
                self.bump();
                Ok(self.mk(ExprKind::Bool(b), start))
            }
            Tok::Hole(h) => {
                self.bump();
                Ok(self.mk(ExprKind::Hole(h), start))
            }
            Tok::Question => {
                let span = self.span();
                self.error(span, "A typed hole needs a name, like `?todo` (a postfix `?` goes right after a value, as in `parse(s)?`).")
            }
            Tok::LParen => {
                self.bump();
                if self.eat(&Tok::RParen) {
                    return Ok(self.mk(ExprKind::Unit, start));
                }
                self.struct_ok(|p| {
                    let first = p.expr()?;
                    if p.eat(&Tok::Colon) {
                        let ty = p.ty()?;
                        p.expect(&Tok::RParen, "to close the type ascription")?;
                        return Ok(p.mk(ExprKind::Ascribe(Box::new(first), ty), start));
                    }
                    if p.at(&Tok::Comma) {
                        let mut items = vec![first];
                        while p.eat(&Tok::Comma) {
                            if p.at(&Tok::RParen) {
                                break;
                            }
                            items.push(p.expr()?);
                        }
                        p.expect(&Tok::RParen, "to close the tuple")?;
                        return Ok(p.mk(ExprKind::Tuple(items), start));
                    }
                    p.expect(&Tok::RParen, "to close the parentheses")?;
                    // The parenthesized expression's span includes the parentheses.
                    let mut first = first;
                    first.span = Span::new(start, p.prev_end());
                    Ok(first)
                })
            }
            Tok::LBracket => {
                self.bump();
                let items = self.expr_list(&Tok::RBracket, "to close the array")?;
                Ok(self.mk(ExprKind::Array(items), start))
            }
            Tok::LBrace => {
                if self.brace_is_dict() {
                    self.bump();
                    return self.struct_ok(|p| {
                        let mut entries = Vec::new();
                        if p.eat(&Tok::Colon) {
                            p.expect(&Tok::RBrace, "to close empty dict literal `{:}`")?;
                            return Ok(p.mk(ExprKind::Dict(entries), start));
                        }
                        while !p.at(&Tok::RBrace) {
                            let k = p.expr()?;
                            p.expect(&Tok::Colon, "between dict key and value (write `key: value`)")?;
                            let v = p.expr()?;
                            entries.push((k, v));
                            if !p.eat(&Tok::Comma) {
                                break;
                            }
                        }
                        p.expect(&Tok::RBrace, "to close the dict literal")?;
                        Ok(p.mk(ExprKind::Dict(entries), start))
                    });
                }
                let is_record = self.brace_is_fields(false);
                self.bump();
                if !is_record {
                    let b = self.block_rest(start)?;
                    return Ok(self.mk(ExprKind::Block(b), start));
                }
                self.struct_ok(|p| {
                    if p.eat(&Tok::DotDot) {
                        let base = p.expr()?;
                        let mut fields = Vec::new();
                        while p.eat(&Tok::Comma) {
                            if p.at(&Tok::RBrace) {
                                break;
                            }
                            fields.push(p.field_init(false)?);
                        }
                        p.expect(&Tok::RBrace, "to close the record update")?;
                        return Ok(p.mk(ExprKind::RecordUpdate(Box::new(base), fields), start));
                    }
                    let mut fields = Vec::new();
                    while !p.at(&Tok::RBrace) {
                        fields.push(p.field_init(false)?);
                        if !p.eat(&Tok::Comma) {
                            break;
                        }
                    }
                    p.expect(&Tok::RBrace, "to close the record")?;
                    Ok(p.mk(ExprKind::Record(fields), start))
                })
            }
            Tok::Kw(Kw::Fn) => {
                self.bump();
                self.expect(&Tok::LParen, "after `fn` (an anonymous function starts with `fn(`)")?;
                let params = self.params()?;
                let body = self.block()?;
                Ok(self.mk(ExprKind::Lambda(params, body), start))
            }
            Tok::Kw(Kw::If) => self.if_expr(),
            Tok::Kw(Kw::For) => {
                self.bump();
                let pat = self.pat()?;
                if !self.eat_kw(Kw::In) {
                    let found = self.peek().describe();
                    let span = self.span();
                    return self.error(span, format!("I was expecting `in` after the `for` pattern (as in `for x in xs {{ ... }}`), but found {}.", found));
                }
                let iter = self.head_expr()?;
                let body = self.block()?;
                Ok(self.mk(ExprKind::For { pat, iter: Box::new(iter), body }, start))
            }
            Tok::Kw(Kw::While) => {
                self.bump();
                let cond = self.head_expr()?;
                let body = self.block()?;
                Ok(self.mk(ExprKind::While { cond: Box::new(cond), body }, start))
            }
            Tok::Kw(Kw::Break) => {
                self.bump();
                Ok(self.mk(ExprKind::Break, start))
            }
            Tok::Kw(Kw::Continue) => {
                self.bump();
                Ok(self.mk(ExprKind::Continue, start))
            }
            Tok::Kw(Kw::Return) => {
                self.bump();
                let value = if starts_expr(self.peek()) { Some(Box::new(self.expr()?)) } else { None };
                Ok(self.mk(ExprKind::Return(value), start))
            }
            Tok::Kw(Kw::Match) => {
                self.bump();
                let scrut = self.head_expr()?;
                self.expect(&Tok::LBrace, "to start the match arms")?;
                self.struct_ok(|p| {
                    let mut arms = Vec::new();
                    while !p.at(&Tok::RBrace) {
                        let astart = p.span().start;
                        let pat = p.pat()?;
                        let guard = if p.eat_kw(Kw::If) { Some(p.expr()?) } else { None };
                        p.expect(&Tok::FatArrow, "after the pattern")?;
                        let body = p.arm_expr()?;
                        let span = Span::new(astart, p.prev_end());
                        let block_like = body.is_block_like();
                        arms.push(Arm { pat, guard, body, span });
                        if !p.eat(&Tok::Comma) && !(block_like && !p.at(&Tok::RBrace)) {
                            break;
                        }
                    }
                    p.expect(&Tok::RBrace, "to close the match")?;
                    Ok(p.mk(ExprKind::Match(Box::new(scrut), arms), start))
                })
            }
            Tok::Kw(Kw::Handle) => {
                self.bump();
                let body = self.head_expr()?;
                self.handler(body, start)
            }
            Tok::Kw(Kw::Assert) => {
                self.bump();
                let e = self.expr()?;
                Ok(self.mk(ExprKind::Assert(Box::new(e)), start))
            }
            Tok::Kw(Kw::Resume) => {
                self.bump();
                if !self.at(&Tok::LParen) {
                    // First-class `resume`: the clause's continuation as a value.
                    let span = Span::new(start, self.prev_end());
                    return Ok(self.mk(ExprKind::Var(Path { qual: vec![], name: "resume".into(), span }), start));
                }
                self.expect(&Tok::LParen, "after `resume`")?;
                let args = self.expr_list(&Tok::RParen, "to close `resume(...)`")?;
                Ok(self.mk(ExprKind::Resume(args), start))
            }
            Tok::Kw(Kw::Result) => {
                self.bump();
                Ok(self.mk(ExprKind::ResultRef, start))
            }
            Tok::Lower(s) if s == "_" && self.peek_at(1) != &Tok::ColonColon => {
                let span = self.bump().span;
                self.placeholders.push(span);
                Ok(self.mk(ExprKind::Placeholder, start))
            }
            Tok::Lower(_) | Tok::Upper(_) => {
                let mut qual = Vec::new();
                loop {
                    let name = match self.peek().clone() {
                        Tok::Lower(s) | Tok::Upper(s) => s,
                        other => {
                            let span = self.span();
                            return self.error(span, format!("I was expecting a name after `::`, but found {}.", other.describe()));
                        }
                    };
                    let is_upper = matches!(self.peek(), Tok::Upper(_));
                    self.bump();
                    if self.at(&Tok::ColonColon) {
                        self.bump();
                        qual.push(name);
                        continue;
                    }
                    let path = Path { qual, name, span: Span::new(start, self.prev_end()) };
                    if is_upper && self.at(&Tok::LBrace) {
                        if !self.no_struct {
                            return self.struct_lit(path, start);
                        }
                        if self.brace_is_fields(true) {
                            let span = Span::new(start, self.span().end);
                            return self.error(
                                span,
                                format!(
                                    "A struct literal cannot appear directly in an `if`, `while`, `for`, `match` or `handle` head, where `{{` starts the body. Wrap it in parentheses: `({} {{ ... }})`.",
                                    path.to_text()
                                ),
                            );
                        }
                    }
                    let kind = if is_upper { ExprKind::Ctor(path) } else { ExprKind::Var(path) };
                    return Ok(self.mk(kind, start));
                }
            }
            other => {
                let span = self.span();
                self.error(span, format!("I was expecting an expression, but found {}.", other.describe()))
            }
        }
    }

    /// `Path { ..base, field = value, punned }` (at the `{`).
    fn struct_lit(&mut self, path: Path, start: usize) -> PResult<Expr> {
        self.bump();
        self.struct_ok(|p| {
            let mut base = None;
            let mut fields = Vec::new();
            if p.eat(&Tok::DotDot) {
                base = Some(Box::new(p.expr()?));
                if !p.eat(&Tok::Comma) {
                    p.expect(&Tok::RBrace, "to close the struct update")?;
                    return Ok(p.mk(ExprKind::StructLit { path, base, fields }, start));
                }
            }
            while !p.at(&Tok::RBrace) {
                fields.push(p.field_init(true)?);
                if !p.eat(&Tok::Comma) {
                    break;
                }
            }
            p.expect(&Tok::RBrace, "to close the struct literal")?;
            Ok(p.mk(ExprKind::StructLit { path, base, fields }, start))
        })
    }

    /// `handle <body> [as h] [state s = init] { clauses }` after the body.
    fn handler(&mut self, body: Expr, start: usize) -> PResult<Expr> {
        let mut as_name = None;
        let mut state = None;
        let mut state_syntax = StateSyntax::Head;
        loop {
            if self.at_kw(Kw::As) && matches!(self.peek_at(1), Tok::Lower(_)) {
                let kw = self.bump().span;
                let (n, sp) = self.expect_lower("for the handler's name")?;
                if as_name.is_some() {
                    return self.error(Span::new(kw.start, sp.end), "This handler already has a name.");
                }
                let id = self.id();
                as_name = Some((id, n, sp));
            } else if self.at_word("state") && matches!(self.peek_at(1), Tok::Lower(_)) && self.peek_at(2) == &Tok::Eq {
                let kw = self.bump().span;
                let (n, _) = self.expect_lower("for the handler state name")?;
                self.expect(&Tok::Eq, "after the state name")?;
                let init = self.head_expr()?;
                if state.is_some() {
                    return self.error(Span::new(kw.start, self.prev_end()), "A handler has at most one `state`.");
                }
                let id = self.id();
                state = Some((id, n, init));
            } else {
                break;
            }
        }
        let hstart = self.expect(&Tok::LBrace, "to start the handler clauses")?.start;
        let mut ret = None;
        let mut clauses = Vec::new();
        let mut finally: Option<FinallyClause> = None;
        let r: PResult<()> = self.struct_ok(|p| {
            while !p.at(&Tok::RBrace) {
                let cstart = p.span().start;
                let mut block_like = false;
                if p.eat_kw(Kw::Let) {
                    let (n, _) = p.expect_lower("for the handler state name")?;
                    p.expect(&Tok::Eq, "after the state name")?;
                    let init = p.expr()?;
                    if state.is_some() {
                        return p.error(Span::new(cstart, p.prev_end()), "A handler has at most one state (write it once, as `handle body() state s = init { ... }`).");
                    }
                    let id = p.id();
                    state = Some((id, n, init));
                    state_syntax = StateSyntax::LegacyLet;
                } else if p.eat_kw(Kw::Return) {
                    p.expect(&Tok::LParen, "after `return`")?;
                    let pat = p.pat()?;
                    p.expect(&Tok::RParen, "to close the `return` pattern")?;
                    p.expect(&Tok::FatArrow, "after `return(...)`")?;
                    let b = p.expr()?;
                    block_like = b.is_block_like();
                    ret = Some((pat, b));
                } else if p.at_word("finally") && matches!(p.peek_at(1), Tok::FatArrow | Tok::LParen) {
                    p.bump();
                    let param = if p.eat(&Tok::LParen) {
                        let pat = p.pat()?;
                        p.expect(&Tok::RParen, "to close the `finally` pattern")?;
                        Some(pat)
                    } else {
                        None
                    };
                    p.expect(&Tok::FatArrow, "after `finally`")?;
                    let body = p.arm_expr()?;
                    block_like = body.is_block_like();
                    let span = Span::new(cstart, p.prev_end());
                    if finally.is_some() {
                        return p.error(span, "A handler has at most one `finally` clause.");
                    }
                    finally = Some(FinallyClause { param, body, span });
                } else {
                    let op = p.op_path()?;
                    p.expect(&Tok::LParen, "after the operation name")?;
                    let mut params = Vec::new();
                    while !p.at(&Tok::RParen) {
                        params.push(p.pat()?);
                        if !p.eat(&Tok::Comma) {
                            break;
                        }
                    }
                    p.expect(&Tok::RParen, "to close the operation's parameters")?;
                    p.expect(&Tok::FatArrow, "after the operation pattern")?;
                    let body = p.arm_expr()?;
                    block_like = body.is_block_like();
                    let resume_id = p.id();
                    let state_id = p.id();
                    clauses.push(OpClause { op, params, body, span: Span::new(cstart, p.prev_end()), resume_id, state_id });
                }
                if !p.eat(&Tok::Comma) && !(block_like && !p.at(&Tok::RBrace)) {
                    break;
                }
            }
            Ok(())
        });
        r?;
        let hend = self.expect(&Tok::RBrace, "to close the handler")?.end;
        let handler = Handler { state, state_syntax, as_name, ret, clauses, finally, span: Span::new(hstart, hend) };
        Ok(self.mk(ExprKind::Handle(Box::new(body), Box::new(handler)), start))
    }

    fn op_path(&mut self) -> PResult<Path> {
        let start = self.span().start;
        let mut qual = Vec::new();
        loop {
            match self.peek().clone() {
                Tok::Upper(s) | Tok::Lower(s) if self.peek_at(1) == &Tok::ColonColon => {
                    self.bump();
                    self.bump();
                    qual.push(s);
                }
                Tok::Lower(s) => {
                    self.bump();
                    return Ok(Path { qual, name: s, span: Span::new(start, self.prev_end()) });
                }
                other => {
                    let span = self.span();
                    return self.error(span, format!("I was expecting an operation name, `return(...)` or `finally` in this handler, but found {}.", other.describe()));
                }
            }
        }
    }

    /// `name = value`, or (when `punning`) a bare `name` meaning `name = name`.
    fn field_init(&mut self, punning: bool) -> PResult<FieldInit> {
        let (name, name_span) = self.expect_lower("for a field name")?;
        if punning && !self.at(&Tok::Eq) {
            let id = self.id();
            let value = Expr { id, kind: ExprKind::Var(Path::simple(name.clone(), name_span)), span: name_span };
            return Ok(FieldInit { name, name_span, value, punned: true });
        }
        self.expect(&Tok::Eq, "after the field name")?;
        let value = self.expr()?;
        Ok(FieldInit { name, name_span, value, punned: false })
    }

    fn if_expr(&mut self) -> PResult<Expr> {
        let start = self.span().start;
        self.expect(&Tok::Kw(Kw::If), "")?;
        let cond = self.head_expr()?;
        let then = self.block()?;
        let els = if self.eat_kw(Kw::Else) {
            if self.at_kw(Kw::If) {
                Some(Box::new(self.nested(|p| p.if_expr())?))
            } else {
                let bstart = self.span().start;
                let b = self.block()?;
                Some(Box::new(self.mk(ExprKind::Block(b), bstart)))
            }
        } else {
            None
        };
        Ok(self.mk(ExprKind::If(Box::new(cond), then, els), start))
    }

    // -----------------------------------------------------------------------
    // Patterns

    fn pat(&mut self) -> PResult<Pat> {
        self.nested(|p| p.pat_inner())
    }

    fn pat_inner(&mut self) -> PResult<Pat> {
        let start = self.span().start;
        let tok = self.peek().clone();
        let kind = match tok {
            Tok::Lower(s) => {
                self.bump();
                if s == "_" {
                    PatKind::Wild
                } else if self.eat(&Tok::At) {
                    let inner = self.pat()?;
                    PatKind::As(s, Box::new(inner))
                } else {
                    PatKind::Var(s)
                }
            }
            Tok::Minus => {
                self.bump();
                match self.peek().clone() {
                    Tok::Int(i) => {
                        self.bump();
                        PatKind::Int(i.wrapping_neg())
                    }
                    Tok::BigInt(d) if d.trim_start_matches('0') == "9223372036854775808" => {
                        self.bump();
                        PatKind::Int(i64::MIN)
                    }
                    Tok::BigInt(d) => {
                        let span = self.span();
                        return self.error(span, big_int_message(&format!("-{}", d)));
                    }
                    Tok::Float(f) => {
                        self.bump();
                        PatKind::Float(-f)
                    }
                    other => {
                        let span = self.span();
                        return self.error(span, format!("I was expecting a number after `-` in a pattern, but found {}.", other.describe()));
                    }
                }
            }
            Tok::Int(i) => {
                self.bump();
                PatKind::Int(i)
            }
            Tok::BigInt(d) => {
                let span = self.span();
                return self.error(span, big_int_message(&d));
            }
            Tok::Float(f) => {
                self.bump();
                PatKind::Float(f)
            }
            Tok::Str(s) => {
                self.bump();
                PatKind::Str(s)
            }
            Tok::Interp(_) => {
                let span = self.span();
                return self.error(span, "A string pattern cannot interpolate `{...}`. Write `{{` and `}}` for literal braces.");
            }
            Tok::Bool(b) => {
                self.bump();
                PatKind::Bool(b)
            }
            Tok::LParen => {
                self.bump();
                if self.eat(&Tok::RParen) {
                    PatKind::Unit
                } else {
                    let mut items = vec![self.pat()?];
                    let mut trailing = false;
                    while self.eat(&Tok::Comma) {
                        if self.at(&Tok::RParen) {
                            trailing = true;
                            break;
                        }
                        items.push(self.pat()?);
                    }
                    self.expect(&Tok::RParen, "to close the pattern")?;
                    if items.len() == 1 && !trailing {
                        return Ok(items.pop().unwrap());
                    }
                    PatKind::Tuple(items)
                }
            }
            Tok::LBrace => {
                self.bump();
                let mut fields = Vec::new();
                let mut rest = false;
                while !self.at(&Tok::RBrace) {
                    if self.eat(&Tok::DotDot) {
                        rest = true;
                        break;
                    }
                    let (name, _) = self.expect_lower("for a field name in this record pattern")?;
                    let sub = if self.eat(&Tok::Eq) { Some(self.pat()?) } else { None };
                    let id = self.id();
                    fields.push((name, sub, id));
                    if !self.eat(&Tok::Comma) {
                        break;
                    }
                }
                self.expect(&Tok::RBrace, "to close the record pattern")?;
                PatKind::Record(fields, rest)
            }
            Tok::Upper(_) => {
                let path = self.upper_path("for a constructor")?;
                if self.eat(&Tok::LBrace) {
                    // `Config { host, port = p, .. }`: a named-field pattern.
                    let mut fields = Vec::new();
                    let mut rest = false;
                    while !self.at(&Tok::RBrace) {
                        if self.eat(&Tok::DotDot) {
                            rest = true;
                            break;
                        }
                        let (name, _) = self.expect_lower("for a field name in this pattern")?;
                        let sub = if self.eat(&Tok::Eq) { Some(self.pat()?) } else { None };
                        let id = self.id();
                        fields.push((name, sub, id));
                        if !self.eat(&Tok::Comma) {
                            break;
                        }
                    }
                    self.expect(&Tok::RBrace, "to close the named-field pattern")?;
                    let id = self.id();
                    return Ok(Pat { id, kind: PatKind::Struct(path, fields, rest), span: Span::new(start, self.prev_end()) });
                }
                let mut args = Vec::new();
                if self.eat(&Tok::LParen) {
                    while !self.at(&Tok::RParen) {
                        args.push(self.pat()?);
                        if !self.eat(&Tok::Comma) {
                            break;
                        }
                    }
                    self.expect(&Tok::RParen, "to close the constructor pattern")?;
                }
                PatKind::Ctor(path, args)
            }
            other => {
                let span = self.span();
                return self.error(span, format!("I was expecting a pattern, but found {}.", other.describe()));
            }
        };
        let id = self.id();
        Ok(Pat { id, kind, span: Span::new(start, self.prev_end()) })
    }
}

/// Split an interpolation `{expr:spec}` at a top-level single `:` (ignoring `::`,
/// nested brackets `()[]{}` and string literals).
fn split_interp_format_spec(src: &str, span: Span) -> Option<(Span, Span)> {
    let bytes = src.as_bytes();
    let mut i = span.start;
    let mut depth = 0i32;
    let mut in_str = false;
    while i < span.end {
        let b = bytes[i];
        if in_str {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' => {
                in_str = true;
                i += 1;
            }
            b'(' | b'[' | b'{' => {
                depth += 1;
                i += 1;
            }
            b')' | b']' | b'}' => {
                depth -= 1;
                i += 1;
            }
            b':' if depth == 0 => {
                let next_colon = i + 1 < span.end && bytes[i + 1] == b':';
                let prev_colon = i > span.start && bytes[i - 1] == b':';
                if !next_colon && !prev_colon {
                    return Some((Span::new(span.start, i), Span::new(i + 1, span.end)));
                }
                i += 1;
            }
            _ => i += 1,
        }
    }
    None
}

/// Validate a Python-style format specifier:
/// `[[fill]align][sign][#][0][width][grouping][.precision][type]`.
fn is_valid_format_spec(s: &str) -> bool {
    if s.is_empty() {
        return false;
    }
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    let is_align = |c: char| matches!(c, '<' | '>' | '^');
    if i + 1 < chars.len() && is_align(chars[i + 1]) {
        i += 2;
    } else if i < chars.len() && is_align(chars[i]) {
        i += 1;
    }
    if i < chars.len() && matches!(chars[i], '+' | '-' | ' ') {
        i += 1;
    }
    if i < chars.len() && chars[i] == '#' {
        i += 1;
    }
    if i < chars.len() && chars[i] == '0' {
        i += 1;
    }
    while i < chars.len() && chars[i].is_ascii_digit() {
        i += 1;
    }
    if i < chars.len() && matches!(chars[i], ',' | '_') {
        i += 1;
    }
    if i < chars.len() && chars[i] == '.' {
        i += 1;
        let start = i;
        while i < chars.len() && chars[i].is_ascii_digit() {
            i += 1;
        }
        if i == start {
            return false;
        }
    }
    if i < chars.len() && matches!(chars[i], 'd' | 'f' | 'e' | 'E' | 'g' | 'G' | 'x' | 'X' | 'b' | 'o' | '%' | 's') {
        i += 1;
    }
    i == chars.len()
}

/// An integer literal that does not fit in `Int`.
pub fn big_int_message(digits: &str) -> String {
    format!("The number `{}` does not fit in a 64-bit integer (Int ranges from -9223372036854775808 to 9223372036854775807).", digits)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_ok(src: &str) -> Module {
        let mut n = 0;
        let p = parse_module(src, SourceId(0), &mut n);
        assert!(p.diagnostics.is_empty(), "{:?}", p.diagnostics);
        p.module
    }

    #[test]
    fn parses_core_forms() {
        let m = parse_ok(
            r#"
use std::map::{insert, Map}
pub type Tree[k] = Leaf | Node(Tree[k], k, Tree[k])
effect Fail { fail(msg: String) -> a }
fn f(x, y: Int) -> Int ! {Console | e} where Ord[a] requires x > 0 {
  let p = {a = 1, b = 2};
  let q = {..p, a = 3};
  with seeded(1);
  match x { 0 => 1, n if n > 2 => { n }, _ => x |> g(1) }
}
let k = 3
test "t" { assert 1 + 2 * 3 == 7 }
prop "p" (xs: Array[Int]) { len(xs) >= 0 }
"#,
        );
        assert_eq!(m.items.len(), 7);
    }

    #[test]
    fn reports_missing_semicolon() {
        let mut n = 0;
        let p = parse_module("fn f() { let x = 1 x }", SourceId(0), &mut n);
        assert!(!p.diagnostics.is_empty());
    }
}
