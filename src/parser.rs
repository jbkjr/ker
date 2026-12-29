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
    /// The distinct qualifiers of two or more segments that the file's
    /// paths spell (`std::json` in `std::json::parse`): each may name a
    /// submodule, which the driver loads.
    pub qualified: Vec<Vec<String>>,
}

/// Parse a whole file. `next_id` is the global node-id counter, shared by
/// every file of a compilation so ids are unique.
pub fn parse_module(src: &str, source: SourceId, next_id: &mut u32) -> Parsed {
    let lexed = lex(src, source);
    let mut p = Parser::new(&lexed.tokens, source, lexed.diagnostics.clone(), next_id, src);
    let module = p.module();
    Parsed { module, comments: lexed.comments, diagnostics: p.diags, qualified: p.qualified }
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
    /// Directly inside a `{ ... }` block, where a newline ends a statement
    /// (A1). False inside `( )`, `[ ]`, record braces, match arms and
    /// handler clauses, where newlines are insignificant.
    nl: bool,
    /// The first token of the top-level item being parsed, if any (see
    /// [`Parser::attr_starts_item`]).
    item_from: Option<usize>,
    /// v0.8: parsing the argument of `Fin[...]`, where an integer literal is
    /// an index-set size.
    in_fin: bool,
    /// v1.2: the items after the first of an `extern "C" { ... }` block,
    /// which `module` appends after the item it was handed.
    pending_items: Vec<Item>,
    /// See [`Parsed::qualified`].
    qualified: Vec<Vec<String>>,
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
                | Kw::Use
                | Kw::Pub
                | Kw::Opaque
                | Kw::Extern
        ) | Tok::At
    ) || matches!((t, next), (Tok::Lower(w), Tok::Upper(_)) if w == "row")
        || matches!((t, next), (Tok::Lower(w), Tok::Str(_)) if w == "prop")
        || matches!((t, next), (Tok::Lower(w), Tok::Kw(Kw::Effect)) if w == "cap")
        || matches!((t, next), (Tok::Lower(w), Tok::Kw(Kw::Fn)) if w == "total")
}

/// Can this token start an expression (used after `return`)?
fn starts_expr(t: &Tok) -> bool {
    !matches!(t, Tok::Semi | Tok::RBrace | Tok::RParen | Tok::RBracket | Tok::Comma | Tok::FatArrow | Tok::Eof)
}

impl<'a> Parser<'a> {
    fn new(toks: &'a [Token], source: SourceId, diags: Vec<Diagnostic>, next_id: &'a mut u32, src: &'a str) -> Parser<'a> {
        Parser { toks, pos: 0, source, diags, next_id, src, depth: 0, no_struct: false, placeholders: Vec::new(), nl: false, item_from: None, in_fin: false, pending_items: Vec::new(), qualified: Vec::new() }
    }

    /// A path, recording its qualifier when it may name a submodule.
    fn path(&mut self, qual: Vec<String>, name: String, span: Span) -> Path {
        if qual.len() >= 2 && !self.qualified.contains(&qual) {
            self.qualified.push(qual.clone());
        }
        Path { qual, name, span }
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

    /// Is there a line break between the previous token and the next one?
    fn nl_before(&self) -> bool {
        self.nl_before_at(self.pos)
    }

    /// Is there a newline between token `i - 1` and token `i`?
    fn nl_before_at(&self, i: usize) -> bool {
        if i == 0 || i >= self.toks.len() {
            return false;
        }
        let (a, b) = (self.toks[i - 1].span.end, self.toks[i].span.start);
        a < b && self.src.as_bytes().get(a..b.min(self.src.len())).is_some_and(|gap| gap.contains(&b'\n'))
    }

    /// Does a newline end the current statement before the next token?
    fn stmt_break(&self) -> bool {
        self.nl && self.nl_before()
    }

    /// Does the next token begin the next top-level item? Outside a block a
    /// newline does not end an expression, so a `let` initializer or an
    /// `invariant` would read a following `@tco fn` as a matrix product. An
    /// `@` that starts a line at the item's own bracket depth, written
    /// against an item attribute's name, begins an item instead.
    fn attr_starts_item(&self) -> bool {
        let Some(from) = self.item_from else { return false };
        if !self.at(&Tok::At) || !self.nl_before() {
            return false;
        }
        let adjacent = self.toks.get(self.pos + 1).is_some_and(|t| t.span.start == self.toks[self.pos].span.end);
        // A function attribute, `@unlawful` before an impl, or `@total`,
        // which the item parser refuses with its own message.
        let item_attr = matches!(self.peek_at(1), Tok::Lower(w) if attr_named(w).is_some() || w == "unlawful" || w == "total");
        if !adjacent || !item_attr {
            return false;
        }
        let depth = self.toks[from..self.pos].iter().fold(0i32, |d, t| match t.tok {
            Tok::LParen | Tok::LBracket | Tok::LBrace => d + 1,
            Tok::RParen | Tok::RBracket | Tok::RBrace => d - 1,
            _ => d,
        });
        depth == 0
    }

    /// Run `f` with newline sensitivity set to `on`.
    fn with_nl<T>(&mut self, on: bool, f: impl FnOnce(&mut Self) -> PResult<T>) -> PResult<T> {
        let old = std::mem::replace(&mut self.nl, on);
        let r = f(self);
        self.nl = old;
        r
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

    /// v0.8: `i =>` / `i, j =>` index binders right after `[` or `for`.
    /// Returns the number of tokens up to and including the `=>`.
    fn index_binders_ahead(&self) -> Option<usize> {
        let mut n = 0;
        loop {
            if !matches!(self.peek_at(n), Tok::Lower(_)) {
                return None;
            }
            match self.peek_at(n + 1) {
                Tok::FatArrow => return Some(n + 2),
                Tok::Comma => n += 2,
                _ => return None,
            }
        }
    }

    /// v0.8: the binders and body of `[i, j => e]` (after `[`; closes the
    /// bracket) or of the generator `for i => e` (after `for`). At most
    /// three binders; their index sets are inferred (no annotations).
    fn index_comprehension(&mut self, start: usize, generator: bool) -> PResult<Expr> {
        let mut binders = Vec::new();
        loop {
            let t = self.bump();
            if let Tok::Lower(s) = &t.tok {
                let kind = if s == "_" { PatKind::Wild } else { PatKind::Var(s.clone()) };
                let id = self.id();
                binders.push(Pat { id, kind, span: t.span });
            }
            if self.eat(&Tok::FatArrow) {
                break;
            }
            self.bump();
        }
        if binders.len() > 3 {
            let span = Span::new(start, self.prev_end());
            return self.error_code("E_UNSUPPORTED", span, "An index comprehension binds at most three indices (`[i, j, k => e]`); nest comprehensions or reshape for more axes.");
        }
        let body = if generator {
            self.expr()?
        } else {
            let saved = std::mem::replace(&mut self.nl, false);
            let b = self.struct_ok(|p| p.expr());
            self.nl = saved;
            let b = b?;
            self.expect(&Tok::RBracket, "to close the index comprehension `[i => ...]`")?;
            b
        };
        Ok(self.mk(ExprKind::Comprehension { binders, body: Box::new(body), generator }, start))
    }

    /// A `law` item inside a `trait` or `effect` (v0.4 L1), when the
    /// contextual keyword `law` starts one: `law name(params) [requires
    /// guard] { body } [== { rhs }]`. `law` stays an ordinary name elsewhere.
    fn law_item(&mut self) -> PResult<Option<LawDecl>> {
        if !self.at_word("law") || !matches!(self.peek_at(1), Tok::Lower(_) | Tok::Upper(_) | Tok::Str(_)) {
            return Ok(None);
        }
        let start = self.bump().span.start;
        let (name, name_span) = self.expect_lower("for the law's name (as in `law assoc(x: a, y: a, z: a) { ... }`)")?;
        self.expect(&Tok::LParen, "after the law's name")?;
        let saved_nl = std::mem::replace(&mut self.nl, false);
        let params = self.params();
        let requires = match params {
            Ok(_) if self.eat_kw(Kw::Requires) => self.head_expr().map(Some),
            Ok(_) => Ok(None),
            Err(()) => Err(()),
        };
        self.nl = saved_nl;
        let (params, requires) = (params?, requires?);
        for p in &params {
            if p.ty.is_none() {
                let span = p.span;
                return self.error_code("E_LAW_PARAM_TYPE", span, format!("The law parameter `{}` needs a type (laws are checked on generated inputs, as in `x: a`).", p.name));
            }
        }
        let body = self.block()?;
        let rhs = if self.at(&Tok::EqEq) && self.peek_at(1) == &Tok::LBrace {
            self.bump();
            Some(self.block()?)
        } else {
            None
        };
        self.eat(&Tok::Comma);
        self.eat(&Tok::Semi);
        Ok(Some(LawDecl { name, name_span, params, requires, body, rhs, span: Span::new(start, self.prev_end()) }))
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

    /// Run `f` with struct literals allowed again (inside brackets, where
    /// newlines are insignificant too).
    fn struct_ok<T>(&mut self, f: impl FnOnce(&mut Self) -> PResult<T>) -> PResult<T> {
        let old = std::mem::replace(&mut self.no_struct, false);
        let r = self.with_nl(false, f);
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
                _ if depth == 0 && i > self.pos && self.nl && self.nl_before_at(i) => return false,
                _ if depth == 0 && t == tok => return true,
                _ => {}
            }
            i += 1;
        }
        false
    }

    /// With the next token `{`, is the brace a v0.1 record with `=` fields
    /// (`{ x = 1, y = 2 }`): a top-level `,` after `{ name =`? (A lone
    /// `{ x = v }` is a block assigning `x`.)
    fn brace_is_eq_record(&self) -> bool {
        if !(matches!(self.peek_at(1), Tok::Lower(_)) && self.peek_at(2) == &Tok::Eq) {
            return false;
        }
        let mut depth = 0i32;
        let mut i = self.pos + 3;
        while i < self.toks.len() {
            match &self.toks[i].tok {
                Tok::LParen | Tok::LBracket | Tok::LBrace => depth += 1,
                Tok::RParen | Tok::RBracket => depth -= 1,
                Tok::RBrace if depth == 0 => return false,
                Tok::RBrace => depth -= 1,
                Tok::Comma if depth == 0 => return true,
                Tok::Semi | Tok::Eof if depth == 0 => return false,
                _ => {}
            }
            i += 1;
        }
        false
    }

    /// Dict literals moved to square brackets: report `{:}` / `{"a": 1}`.
    fn brace_dict_error<T>(&mut self) -> PResult<T> {
        let span = self.span();
        self.error(span, "Dict literals use square brackets (`[\"a\": 1]`, empty `[:]`); curly braces are for blocks and records.")
    }

    /// The `=`-instead-of-`:` field diagnostic.
    fn field_eq_error<T>(&mut self, span: Span) -> PResult<T> {
        self.diags.push(
            Diagnostic::error("E_PARSE", self.source, span, "Struct and record fields use `:` (e.g. `Config { port: 80 }`), not `=`.")
                .with_repair("use `:`", span, ":", "machine-applicable"),
        );
        Err(())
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
            let hint = if *t == Tok::Semi { " A statement ends at a newline or `;`." } else { "" };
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
            self.item_from = Some(self.pos);
            let item = self.item();
            self.item_from = None;
            match item {
                Ok(it) => {
                    items.push(it);
                    items.append(&mut self.pending_items);
                    self.report_placeholders();
                }
                Err(()) => {
                    self.placeholders.clear();
                    self.pending_items.clear();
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

    /// `@unlawful("reason")` / `@unlawful(law, "reason")` lines above an
    /// `impl` (v0.4 L1). The reason is mandatory and non-empty.
    fn unlawful_attrs(&mut self) -> PResult<Vec<Unlawful>> {
        let mut out = Vec::new();
        while self.at(&Tok::At) && self.peek_word_at(1, "unlawful") {
            let start = self.bump().span.start;
            let kw = self.bump().span;
            let need = "`@unlawful` needs a non-empty reason, as in `@unlawful(\"float addition is not associative\")` or `@unlawful(assoc, \"...\")`.";
            if !self.eat(&Tok::LParen) {
                return self.error_code("E_UNLAWFUL_REASON", Span::new(start, kw.end), need);
            }
            let law = match (self.peek().clone(), self.peek_at(1)) {
                (Tok::Lower(n), Tok::Comma) => {
                    let sp = self.bump().span;
                    self.bump();
                    Some((n, sp))
                }
                _ => None,
            };
            let reason = match self.peek().clone() {
                Tok::Str(s) => {
                    self.bump();
                    s
                }
                _ => {
                    let span = Span::new(start, self.span().end);
                    return self.error_code("E_UNLAWFUL_REASON", span, need);
                }
            };
            self.expect(&Tok::RParen, "to close `@unlawful(...)`")?;
            let span = Span::new(start, self.prev_end());
            if reason.trim().is_empty() {
                return self.error_code("E_UNLAWFUL_REASON", span, need);
            }
            out.push(Unlawful { law, reason, span });
        }
        Ok(out)
    }

    fn item(&mut self) -> PResult<Item> {
        let start = self.span().start;
        let unlawful = self.unlawful_attrs()?;
        if let Some(u) = unlawful.first() {
            if !self.at_kw(Kw::Impl) {
                return self.error_code("E_UNLAWFUL_REASON", u.span, "`@unlawful(...)` goes on an `impl` (it records that the impl knowingly breaks its trait's laws).");
            }
        }
        let attrs = self.attrs()?;
        let vis = self.visibility()?;
        let is_total = self.eat_total_fn();
        if self.at_kw(Kw::Extern) {
            if let Some(a) = attrs.first() {
                return self.error(a.span, format!("`{}` goes on a Ker function, not on an `extern \"C\"` block.", a.to_text()));
            }
            if let Some(t) = is_total {
                return self.error(t, "An `extern \"C\"` block cannot be `total`; certify a wrapper in trust.ker instead.");
            }
            let mut items = self.extern_block(start, vis)?;
            let first = items.remove(0);
            self.pending_items = items;
            return Ok(first);
        }
        if self.eat_kw(Kw::Use) {
            if let Some(a) = attrs.first() {
                return self.error(a.span, "Attributes like `@fbip` go on functions, not on `use`.");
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
            Tok::Lower(w) if w == "enum" && matches!(self.peek_at(1), Tok::Upper(_)) => {
                self.bump();
                ItemKind::Type(self.enum_decl(vis, opaque)?)
            }
            Tok::Lower(w) if w == "row" && matches!(self.peek_at(1), Tok::Upper(_)) => {
                let span = self.span();
                return self.error(span, "Use `alias Name = { ... }` instead of `row`: an alias whose right-hand side is `{Effect, ...}` is a row alias (`pub alias Console = {Stdout, Stderr, Stdin}`).");
            }
            Tok::Lower(w) if w == "prop" && matches!(self.peek_at(1), Tok::Str(_)) => {
                let span = self.span();
                return self.error(span, "Use `test \"name\" (params) { ... }` instead of `prop`: a test with parameters is a property test (`test \"commutes\" (x: Int, y: Int) { x + y == y + x }`).");
            }
            Tok::Kw(Kw::Alias) => {
                self.bump();
                let (name, name_span) = self.expect_upper("for the alias name")?;
                let params = self.type_params()?;
                self.expect(&Tok::Eq, "after the alias name")?;
                // `alias Console = {Stdout, Stderr}`: a `{` that does not open
                // a record type (`{x: Int}`) makes a row alias.
                let is_row = self.at(&Tok::LBrace) && !matches!((self.peek_at(1), self.peek_at(2)), (Tok::Lower(_), Tok::Colon));
                if is_row {
                    let row = self.row()?;
                    ItemKind::Row(RowAliasDecl { vis, name, name_span, params, row })
                } else {
                    let ty = self.ty()?;
                    ItemKind::Alias(AliasDecl { vis, name, name_span, params, ty })
                }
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
                ItemKind::Impl(self.impl_decl(unlawful)?)
            }
            Tok::Kw(Kw::Fn) => {
                self.bump();
                ItemKind::Fn(self.fn_decl(vis, attrs, is_total, start)?)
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
                // `test laws State[Int] for run_state`: check an effect's
                // laws against a handler function (v0.4 L1).
                if self.at_word("laws") && (matches!(self.peek_at(1), Tok::Upper(_)) || (matches!(self.peek_at(1), Tok::Lower(_)) && *self.peek_at(2) == Tok::ColonColon)) {
                    let bstart = self.bump().span.start;
                    let effect = self.upper_path("for the effect whose laws to check")?;
                    let args = if self.eat(&Tok::LBracket) { self.type_args("to close the effect's type arguments")? } else { Vec::new() };
                    self.expect(&Tok::Kw(Kw::For), "before the handler function (as in `test laws State[Int] for run_state`)")?;
                    let hstart = self.span().start;
                    let mut qual = Vec::new();
                    let (mut hname, _) = self.expect_lower("for the handler function")?;
                    while self.eat(&Tok::ColonColon) {
                        qual.push(hname);
                        hname = self.expect_lower("for the handler function")?.0;
                    }
                    let handler = self.path(qual, hname, Span::new(hstart, self.prev_end()));
                    // v0.4-rc4b: `without state` / `by obs` choose what
                    // besides each side's result is compared.
                    let observe = if self.at_word("without") && self.peek_word_at(1, "state") {
                        self.bump();
                        self.bump();
                        LawObserve::WithoutState
                    } else if self.at_word("by") {
                        self.bump();
                        let ostart = self.span().start;
                        let mut oqual = Vec::new();
                        let (mut oname, _) = self.expect_lower("for the observation function (as in `test laws Cache for run_cache by observe`)")?;
                        while self.eat(&Tok::ColonColon) {
                            oqual.push(oname);
                            oname = self.expect_lower("for the observation function")?.0;
                        }
                        LawObserve::By(self.path(oqual, oname, Span::new(ostart, self.prev_end())))
                    } else {
                        LawObserve::State
                    };
                    let span = Span::new(bstart, self.prev_end());
                    let name = format!("laws {}{} for {}{}", effect.to_text(), type_args_text(&args), handler.to_text(), observe.suffix());
                    self.eat(&Tok::Semi);
                    let body = Block { stmts: Vec::new(), tail: None, span };
                    ItemKind::Test(TestDecl { name, body, laws: Some(LawBinding { effect, args, handler, span, observe }), itest: false })
                } else {
                    let name = self.expect_str("for the test name")?;
                    // `test "name" (x: Int) { bool_expr }` is a property test;
                    // `test "name" { stmts }` a unit test.
                    if self.eat(&Tok::LParen) {
                        let params = self.params()?;
                        let body = self.block()?;
                        ItemKind::Prop(PropDecl { name, params, body, law: None })
                    } else {
                        let body = self.block()?;
                        ItemKind::Test(TestDecl { name, body, laws: None, itest: false })
                    }
                }
            }
            Tok::Lower(w) if w == "itest" && matches!(self.peek_at(1), Tok::Str(_)) => {
                // `itest "name" { stmts }`: a live host integration test (never cached).
                self.bump();
                let name = self.expect_str("for the integration test name")?;
                let body = self.block()?;
                ItemKind::Test(TestDecl { name, body, laws: None, itest: true })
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

    /// The `total` modifier right before `fn` (`pub total fn`, `total fn`).
    /// `total` before `fn`: the keyword's span when present.
    fn eat_total_fn(&mut self) -> Option<Span> {
        if self.at_word("total") && self.peek_at(1) == &Tok::Kw(Kw::Fn) {
            Some(self.bump().span)
        } else {
            None
        }
    }

    /// Zero or more `@fbip`, `@fbip(n)`, `@tco`, `@kernel`, `@exact`.
    fn attrs(&mut self) -> PResult<Vec<Attr>> {
        let mut out: Vec<Attr> = Vec::new();
        while self.at(&Tok::At) {
            let start = self.bump().span.start;
            let name = match self.peek().clone() {
                Tok::Lower(s) => s,
                other => {
                    let span = self.span();
                    return self.error(span, format!("I was expecting an attribute name after `@` (`@fbip`, `@tco`, `@kernel`), but found {}.", other.describe()));
                }
            };
            let nspan = self.bump().span;
            let kind = match name.as_str() {
                "total" => {
                    let span = Span::new(start, nspan.end);
                    return self.error(span, "Write `total fn` instead of `@total fn` (`pub total fn f(...)`; totality is a modifier, not an attribute).");
                }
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
                _ => match attr_named(&name) {
                    Some(kind) => kind,
                    None => return self.error(nspan, format!("`@{}` is not an attribute Ker knows. The attributes are `@fbip`, `@fbip(n)`, `@tco`, `@kernel` and `@exact` (totality is `total fn`).", name)),
                },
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
                    let neg = self.eat(&Tok::Minus);
                    let lstart = self.span().start;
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
                    let lit = &self.src[lstart..self.prev_end()];
                    let value = if neg { format!("-{}", lit) } else { lit.to_string() };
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
    fn field_defs(&mut self, context: &str, defaults: bool) -> PResult<Vec<FieldDef>> {
        self.expect(&Tok::LBrace, context)?;
        let mut fields = Vec::new();
        while !self.at(&Tok::RBrace) {
            let fstart = self.span().start;
            let attrs = self.meta_attrs()?;
            let (name, name_span) = self.expect_lower("for a field name")?;
            self.expect(&Tok::Colon, "after the field name (fields need a type, like `port: Int`)")?;
            let ty = self.ty()?;
            let default = self.default_value(defaults, "`struct` fields (not the named fields of a `type` variant)")?;
            fields.push(FieldDef { attrs, name, name_span, ty, default, span: Span::new(fstart, self.prev_end()) });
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
                self.eat(&Tok::Semi);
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
            variants.push(self.variant()?);
            if !self.eat(&Tok::Bar) {
                break;
            }
        }
        let (derives, invariants) = self.derives_and_invariants()?;
        Ok(TypeDecl { vis, opaque, name, name_span, params, variants, derives, invariants, ext: None })
    }

    /// `enum Name[a] { A(Int), B { x: Int }, C }`: the same declaration as
    /// `type Name[a] = A(Int) | B { x: Int } | C`, comma-separated in braces.
    fn enum_decl(&mut self, vis: Visibility, opaque: bool) -> PResult<TypeDecl> {
        let (name, name_span) = self.expect_upper("for the enum name")?;
        let params = self.type_params()?;
        self.expect(&Tok::LBrace, "to start the enum's constructors")?;
        let mut variants = Vec::new();
        while !self.at(&Tok::RBrace) {
            variants.push(self.variant()?);
            if !self.eat(&Tok::Comma) {
                break;
            }
        }
        let close = self.span();
        self.expect(&Tok::RBrace, "to close the enum's constructors")?;
        if variants.is_empty() {
            return self.error(close, "An enum needs at least one constructor, like `enum Color { Red, Green }`.");
        }
        let (derives, invariants) = self.derives_and_invariants()?;
        Ok(TypeDecl { vis, opaque, name, name_span, params, variants, derives, invariants, ext: None })
    }

    /// One constructor of a `type` or `enum` declaration.
    fn variant(&mut self) -> PResult<Variant> {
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
            VariantFields::Named(self.field_defs("to start the constructor's fields", false)?)
        } else {
            VariantFields::Tuple(Vec::new())
        };
        Ok(Variant { attrs, name: vname, fields, span: Span::new(vstart, self.prev_end()) })
    }

    fn struct_decl(&mut self, vis: Visibility, opaque: bool) -> PResult<StructDecl> {
        let (name, name_span) = self.expect_upper("for the struct name")?;
        let params = self.type_params()?;
        let body_start = self.span().start;
        let fields = self.field_defs("to start the struct's fields", true)?;
        let body_span = Span::new(body_start, self.prev_end());
        let (derives, invariants) = self.derives_and_invariants()?;
        Ok(StructDecl { vis, opaque, name, name_span, params, fields, body_span, derives, invariants })
    }

    /// An effect operation or trait method signature. `start` is where its
    /// attributes / modifier began.
    fn op_sig(&mut self, start: usize, attrs: Vec<Attr>, modifier: Option<OpMod>, is_total: bool) -> PResult<OpSig> {
        let (name, name_span) = self.expect_lower("for an operation name")?;
        self.expect(&Tok::LParen, "after the operation name")?;
        let mut params = Vec::new();
        let mut defaults = Vec::new();
        let mut flags = Vec::new();
        while !self.at(&Tok::RParen) {
            let (p, pspan) = self.expect_lower("for a parameter name")?;
            self.expect(&Tok::Colon, "after the parameter name (operations need parameter types)")?;
            let t = self.ty()?;
            let d = self.default_value(true, "")?;
            flags.push((d.is_some(), Span::new(pspan.start, self.prev_end()), p.clone()));
            defaults.push(d);
            params.push((p, t));
            if !self.eat(&Tok::Comma) {
                break;
            }
        }
        self.expect(&Tok::RParen, "to close the parameters")?;
        self.check_default_order(&flags);
        if defaults.iter().all(|d| d.is_none()) {
            defaults.clear();
        }
        self.expect(&Tok::Arrow, "before the result type")?;
        let ret = self.ty()?;
        let row = if self.eat(&Tok::Bang) { Some(self.row()?) } else { None };
        Ok(OpSig { name, name_span, params, ret, row, span: Span::new(start, self.prev_end()), modifier, attrs, is_total, default_body: None, defaults })
    }

    /// `ctl` / `multi` before an operation name. Bare is call-like
    /// (tail-resumptive); `-> Never` is abortive. `tail` and `abort` are the
    /// pre-Tool-of-Thought spellings and get a migration error.
    fn op_modifier(&mut self) -> PResult<Option<OpMod>> {
        if let Tok::Lower(w) = self.peek().clone() {
            if matches!(self.peek_at(1), Tok::Lower(_)) {
                match w.as_str() {
                    "ctl" => {
                        self.bump();
                        return Ok(Some(OpMod::Ctl));
                    }
                    "multi" => {
                        self.bump();
                        return Ok(Some(OpMod::Multi));
                    }
                    "tail" => {
                        let span = self.span();
                        return self.error(span, "Operations are tail-resumptive by default; omit `tail` (or use `ctl` for control operations).");
                    }
                    "abort" => {
                        let span = self.span();
                        return self.error(span, "Use `-> Never` instead of `abort`: an operation returning `Never` unwinds to its handler (`fail(msg: String) -> Never`).");
                    }
                    "fun" => {
                        let span = self.span();
                        return self.error(span, "Operations are call-like (tail-resumptive) by default; omit `fun` (or use `ctl` for control operations).");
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
        let mut laws = Vec::new();
        // Operations are newline-separated like trait methods; a `,` or `;`
        // between them is tolerated.
        while !self.at(&Tok::RBrace) {
            let start = self.span().start;
            if let Some(l) = self.law_item()? {
                laws.push(l);
                continue;
            }
            let attrs = self.attrs()?;
            let modifier = self.op_modifier()?;
            ops.push(self.op_sig(start, attrs, modifier, false)?);
            if !self.eat(&Tok::Comma) {
                self.eat(&Tok::Semi);
            }
        }
        self.expect(&Tok::RBrace, "to close the effect")?;
        Ok(EffectDecl { vis, is_cap, name, name_span, params, ops, laws })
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
        let mut laws = Vec::new();
        while !self.at(&Tok::RBrace) {
            let start = self.span().start;
            if let Some(l) = self.law_item()? {
                laws.push(l);
                continue;
            }
            if self.eat_kw(Kw::Type) {
                let (n, _) = self.expect_upper("for the associated type's name")?;
                assoc_types.push((n, Span::new(start, self.prev_end())));
                self.eat(&Tok::Semi);
                self.eat(&Tok::Comma);
                continue;
            }
            let attrs = self.attrs()?;
            let is_total = self.eat_total_fn();
            if !self.eat_kw(Kw::Fn) {
                let found = self.peek().describe();
                let span = self.span();
                return self.error(span, format!("I was expecting `fn` before a trait method (write `fn name(...) -> Ret`), but found {}.", found));
            }
            let mut sig = self.op_sig(start, attrs, None, is_total.is_some())?;
            if self.at(&Tok::LBrace) {
                sig.default_body = Some(self.block()?);
                sig.span = Span::new(start, self.prev_end());
            }
            methods.push(sig);
            self.eat(&Tok::Comma);
            self.eat(&Tok::Semi);
        }
        self.expect(&Tok::RBrace, "to close the trait")?;
        Ok(TraitDecl { vis, name, name_span, param: params.into_iter().next().unwrap(), supertraits, assoc_types, methods, laws })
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
                        return Ok(self.path(qual, s, Span::new(start, self.prev_end())));
                    }
                }
                other => {
                    let span = self.span();
                    return self.error(span, format!("I was expecting a capitalized name {}, but found {}.", context, other.describe()));
                }
            }
        }
    }

    fn impl_decl(&mut self, unlawful: Vec<Unlawful>) -> PResult<ImplDecl> {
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
                self.expect(&Tok::Eq, "after the associated type's name (as in `type Item = a`)")?;
                let t = self.ty()?;
                assoc_types.push((n, t, Span::new(start, self.prev_end())));
                if !self.eat(&Tok::Semi) {
                    self.eat(&Tok::Comma);
                }
                continue;
            }
            let attrs = self.attrs()?;
            let is_total = self.eat_total_fn();
            self.expect(&Tok::Kw(Kw::Fn), "to start a method")?;
            methods.push(self.fn_decl(Visibility::Private, attrs, is_total, start)?);
        }
        self.expect(&Tok::RBrace, "to close the impl")?;
        Ok(ImplDecl { trait_name, ty, bounds, assoc_types, methods, unlawful })
    }

    /// `= expr` after a parameter or field: its default value (v0.4).
    /// `what` names the declarations that allow one (for the error).
    fn default_value(&mut self, allowed: bool, what: &str) -> PResult<Option<Expr>> {
        if !self.at(&Tok::Eq) {
            return Ok(None);
        }
        if !allowed {
            let span = self.span();
            return self.error_code("E_DEFAULT_PARAM_UNSUPPORTED", span, format!("Default values are allowed only on {}.", what));
        }
        self.bump();
        Ok(Some(self.struct_ok(|p| p.expr())?))
    }

    fn params(&mut self) -> PResult<Vec<Param>> {
        self.params_with(false)
    }

    /// Required parameters come before defaulted ones (`E_DEFAULT_PARAM_ORDER`),
    /// so positional arguments always fill the required ones first.
    /// `flags` is `(has_default, span, name)` per parameter.
    fn check_default_order(&mut self, flags: &[(bool, Span, String)]) {
        if let Some(first) = flags.iter().position(|f| f.0) {
            if let Some((_, span, name)) = flags[first..].iter().find(|f| !f.0) {
                let msg = format!(
                    "The required parameter `{}` comes after `{}`, which has a default. Put parameters without defaults first, so positional arguments always fill them.",
                    name, flags[first].2
                );
                self.diags.push(Diagnostic::error("E_DEFAULT_PARAM_ORDER", self.source, *span, msg));
            }
        }
    }

    /// Parameters after `(`; with `defaults`, a simple parameter may carry
    /// `= expr` (`fn` declarations).
    fn params_with(&mut self, defaults: bool) -> PResult<Vec<Param>> {
        // `(` already consumed.
        let mut params = Vec::new();
        while !self.at(&Tok::RParen) {
            let simple = matches!(self.peek(), Tok::Lower(_)) && matches!(self.peek_at(1), Tok::Colon | Tok::Comma | Tok::RParen | Tok::Eq);
            if simple {
                let (name, sp) = self.expect_lower("for a parameter name")?;
                let ty = if self.eat(&Tok::Colon) { Some(self.ty()?) } else { None };
                let default = self.default_value(defaults, "parameters of `fn` declarations and trait or effect operations (not anonymous functions, laws or tests)")?;
                let id = self.id();
                params.push(Param { id, name, ty, span: Span::new(sp.start, self.prev_end()), pat: None, default, out: false });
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
                if self.at(&Tok::Eq) {
                    let span = self.span();
                    return self.error_code("E_DEFAULT_PARAM_UNSUPPORTED", span, "A destructuring parameter cannot have a default value; give it a name (`p: Pair = Pair(0, 0)`).");
                }
                let id = self.id();
                let name = format!("${}", params.len());
                params.push(Param { id, name, ty, span: Span::new(start, self.prev_end()), pat: Some(pat), default: None, out: false });
            }
            if !self.eat(&Tok::Comma) {
                break;
            }
        }
        self.expect(&Tok::RParen, "to close the parameters")?;
        Ok(params)
    }

    /// v1.2: `[pub] extern "C" { type T drop free_fn  fn f(x: Int) -> Int ... }`,
    /// flattened into its declarations (each records the block).
    fn extern_block(&mut self, start: usize, vis: Visibility) -> PResult<Vec<Item>> {
        self.bump();
        let abi_span = self.span();
        let abi = match self.peek().clone() {
            Tok::Str(s) => {
                self.bump();
                s
            }
            _ => return self.error(abi_span, "`extern` needs its ABI string, as in `extern \"C\" { ... }`."),
        };
        self.expect(&Tok::LBrace, "to open the `extern` block")?;
        let saved_nl = std::mem::replace(&mut self.nl, false);
        let r = self.extern_items(vis);
        self.nl = saved_nl;
        let mut items = r?;
        let span = Span::new(start, self.prev_end());
        if items.is_empty() {
            return self.error(span, "An `extern \"C\"` block declares at least one `type` or `fn`.");
        }
        let block = ExternBlock { abi, abi_span, vis, span };
        for it in &mut items {
            match &mut it.kind {
                ItemKind::Fn(f) => {
                    if let Some(x) = f.ext.as_mut() {
                        x.block = block.clone();
                    }
                }
                ItemKind::Type(t) => {
                    if let Some(x) = t.ext.as_mut() {
                        x.block = block.clone();
                    }
                }
                _ => {}
            }
        }
        Ok(items)
    }

    fn extern_items(&mut self, block_vis: Visibility) -> PResult<Vec<Item>> {
        let placeholder = ExternBlock { abi: String::new(), abi_span: Span::new(0, 0), vis: block_vis, span: Span::new(0, 0) };
        let mut items = Vec::new();
        loop {
            if self.eat(&Tok::RBrace) {
                return Ok(items);
            }
            if self.at(&Tok::Eof) {
                let span = self.span();
                return self.error(span, "This `extern` block is not closed with `}`.");
            }
            let istart = self.span().start;
            let ivis = self.visibility()?;
            let vis = if block_vis == Visibility::Private { ivis } else { block_vis };
            match self.peek().clone() {
                Tok::Kw(Kw::Type) => {
                    self.bump();
                    let (name, name_span) = self.expect_upper("for the foreign handle type's name")?;
                    // Parsed so the checker can say why a handle cannot be
                    // generic (`E_EXTERN_TYPE`).
                    let params = self.type_params()?;
                    if !self.at_word("drop") {
                        let span = self.span();
                        return self.error(span, "A foreign handle type names the C function that releases it: `type Tls drop tls_free`.");
                    }
                    self.bump();
                    let drop_span = self.span();
                    let drop = match self.peek().clone() {
                        Tok::Lower(w) | Tok::Upper(w) => {
                            self.bump();
                            w
                        }
                        _ => return self.error(drop_span, "Expected the C function that releases the handle after `drop`."),
                    };
                    let ext = ExternType { block: placeholder.clone(), drop, drop_span };
                    let decl = TypeDecl { vis, opaque: false, name, name_span, params, variants: Vec::new(), derives: Vec::new(), invariants: Vec::new(), ext: Some(ext) };
                    items.push(Item { kind: ItemKind::Type(decl), span: Span::new(istart, self.prev_end()) });
                }
                Tok::Kw(Kw::Fn) => {
                    self.bump();
                    let f = self.extern_fn(vis, istart, placeholder.clone())?;
                    items.push(Item { kind: ItemKind::Fn(f), span: Span::new(istart, self.prev_end()) });
                }
                _ => {
                    let span = self.span();
                    return self.error(span, "An `extern \"C\"` block holds `type Name drop free_fn` and `fn name(params) -> T` declarations.");
                }
            }
            if !self.eat(&Tok::Semi) {
                self.eat(&Tok::Comma);
            }
        }
    }

    /// `fn name([out] p: T, ...) [-> R] [= "c_symbol"] [! Foreign]` (no body).
    fn extern_fn(&mut self, vis: Visibility, start: usize, block: ExternBlock) -> PResult<FnDecl> {
        let (name, name_span) = self.expect_lower("for the foreign function's name")?;
        self.expect(&Tok::LParen, "after the function name")?;
        let mut params = Vec::new();
        while !self.at(&Tok::RParen) {
            let pstart = self.span().start;
            let out = self.at_word("out") && matches!(self.peek_at(1), Tok::Lower(_));
            if out {
                self.bump();
            }
            let (pname, _) = self.expect_lower("for a parameter name")?;
            if !self.eat(&Tok::Colon) {
                let span = self.span();
                return self.error(span, "Every parameter of an `extern \"C\"` function needs a type (`x: Int`).");
            }
            let ty = self.ty()?;
            let id = self.id();
            params.push(Param { id, name: pname, ty: Some(ty), span: Span::new(pstart, self.prev_end()), pat: None, default: None, out });
            if !self.eat(&Tok::Comma) {
                break;
            }
        }
        self.expect(&Tok::RParen, "to close the parameters")?;
        let params_end = self.prev_end();
        let mut ret = None;
        let mut row = None;
        let mut alias = None;
        if self.eat(&Tok::Arrow) {
            ret = Some(self.ty_no_arrow_row()?);
        }
        let parse_alias = |p: &mut Self, alias: &mut Option<(String, Span)>| -> PResult<()> {
            if alias.is_none() && p.eat(&Tok::Eq) {
                let sp = p.span();
                match p.peek().clone() {
                    Tok::Str(s) => {
                        p.bump();
                        *alias = Some((s, sp));
                    }
                    _ => return p.error(sp, "`=` after a foreign function's signature names its C symbol: `= \"c_name\"`."),
                }
            }
            Ok(())
        };
        parse_alias(self, &mut alias)?;
        if self.eat(&Tok::Bang) {
            row = Some(self.row()?);
        }
        parse_alias(self, &mut alias)?;
        let end = self.prev_end();
        if ret.is_none() {
            ret = Some(TypeExpr::Named { path: Path::simple("Unit", Span::new(end, end)), args: Vec::new(), span: Span::new(end, end) });
        }
        let id = self.id();
        let body = Block { stmts: Vec::new(), tail: None, span: Span::new(end, end) };
        Ok(FnDecl {
            vis,
            attrs: Vec::new(),
            is_total: false,
            total_kw: None,
            expr_body: false,
            id,
            name,
            name_span,
            params,
            params_end,
            ret,
            row,
            bounds: Vec::new(),
            contracts: Vec::new(),
            body,
            span: Span::new(start, end),
            ext: Some(Box::new(ExternFn { block, alias })),
        })
    }

    fn fn_decl(&mut self, vis: Visibility, attrs: Vec<Attr>, total_kw: Option<Span>, start: usize) -> PResult<FnDecl> {
        let is_total = total_kw.is_some();
        let (name, name_span) = self.expect_lower("for the function name")?;
        self.expect(&Tok::LParen, "after the function name")?;
        // The signature is one logical line: newlines inside it never end a
        // statement (a local `fn` sits in a newline-sensitive block).
        let saved_nl = std::mem::replace(&mut self.nl, false);
        let params = self.params_with(true);
        let params = match params {
            Ok(p) => p,
            Err(()) => {
                self.nl = saved_nl;
                return Err(());
            }
        };
        let params_end = self.prev_end();
        let flags: Vec<(bool, Span, String)> = params.iter().map(|p| (p.default.is_some(), p.span, p.name.clone())).collect();
        self.check_default_order(&flags);
        let mut ret = None;
        let mut row = None;
        let sig: PResult<()> = (|| {
            if self.eat(&Tok::Arrow) {
                ret = Some(self.ty_no_arrow_row()?);
            }
            if self.eat(&Tok::Bang) {
                // `fn main() ! Console`: an omitted `-> Ret` is `-> Unit`.
                if ret.is_none() {
                    let at = self.toks[self.pos - 1].span.start;
                    ret = Some(TypeExpr::Named { path: Path::simple("Unit", Span::new(at, at)), args: Vec::new(), span: Span::new(at, at) });
                }
                row = Some(self.row()?);
            }
            Ok(())
        })();
        self.nl = saved_nl;
        sig?;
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
        // form is unambiguous; the formatter keeps it while it stays short.
        let expr_body = self.eat(&Tok::Eq);
        let body = if expr_body {
            // Like a statement, the body ends at the end of its line.
            let e = self.with_nl(true, |p| p.expr())?;
            let span = e.span;
            Block { stmts: Vec::new(), tail: Some(Box::new(e)), span }
        } else {
            self.block()?
        };
        let id = self.id();
        Ok(FnDecl { vis, attrs, is_total, total_kw, expr_body, id, name, name_span, params, params_end, ret, row, bounds, contracts, body, span: Span::new(start, self.prev_end()), ext: None })
    }

    // -----------------------------------------------------------------------
    // Types

    /// A return type: like `ty` but a trailing `!` belongs to the enclosing
    /// signature (so `-> Int ! {Console}` is the row of the declaration).
    fn ty_no_arrow_row(&mut self) -> PResult<TypeExpr> {
        let start = self.span().start;
        let t = self.ty_atom()?;
        if self.eat(&Tok::Arrow) {
            let ret = self.nested(|p| p.ty_no_arrow_row())?;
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
                let mut trailing = false;
                while !self.at(&Tok::RParen) {
                    items.push(self.ty()?);
                    trailing = self.eat(&Tok::Comma);
                    if !trailing {
                        break;
                    }
                }
                self.expect(&Tok::RParen, "to close the parenthesized types")?;
                if self.eat(&Tok::Arrow) {
                    let ret = self.ty_atom_or_fn_ret()?;
                    let row = if self.eat(&Tok::Bang) { Some(self.row()?) } else { None };
                    return Ok(TypeExpr::Fn { params: items, ret: Box::new(ret), row, span: Span::new(start, self.prev_end()), is_total: false });
                }
                // Before an arrow these were parameters, so (T,) -> U
                // stays unary. A singleton tuple parameter is ((T,)) -> U.
                if items.len() == 1 && !trailing {
                    Ok(items.pop().unwrap().with_span(Span::new(start, self.prev_end())))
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
                let fin = path.qual.is_empty() && path.name == "Fin";
                let saved = std::mem::replace(&mut self.in_fin, fin);
                let args = if self.eat(&Tok::LBracket) { self.type_args("to close the type arguments") } else { Ok(Vec::new()) };
                self.in_fin = saved;
                let args = args?;
                Ok(TypeExpr::Named { path, args, span: Span::new(start, self.prev_end()) })
            }
            Tok::LBracket => {
                let span = self.span();
                self.shape_reserved(span, "A bare `[...]` in a type")
            }
            Tok::Int(n) if self.in_fin && n >= 0 => {
                let span = self.bump().span;
                Ok(TypeExpr::Nat(n as u64, span))
            }
            // rc2: an oversized `Fin` size is an integer overflow, not
            // reserved syntax.
            Tok::BigInt(digits) if self.in_fin => {
                let span = self.span();
                self.error_code("E_INT_LITERAL_RANGE", span, format!("{} A `Fin[n]` size must be an `Int`.", big_int_message(&digits)))
            }
            Tok::Int(_) | Tok::BigInt(_) => {
                let span = self.span();
                self.shape_reserved(span, "An integer literal in a type (outside `Fin[n]`)")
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
            Tok::Lower(s) if self.peek_at(1) != &Tok::ColonColon => {
                self.bump();
                Ok(RowExpr { labels: Vec::new(), rest: Some(s), span: Span::new(start, self.prev_end()) })
            }
            Tok::Upper(_) | Tok::Lower(_) => {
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
        let old = std::mem::replace(&mut self.no_struct, false);
        let r = self.with_nl(true, |p| p.block_rest_inner(start));
        self.no_struct = old;
        r
    }

    /// After a statement: a newline, `;`, or nothing before the closing `}`.
    fn end_stmt(&mut self, what: &str) -> PResult<()> {
        if !self.eat(&Tok::Semi) && !self.at(&Tok::RBrace) && !self.nl_before() {
            let found = self.peek().describe();
            let span = self.span();
            return self.error(span, format!("I was expecting a newline or `;` {}, but found {}.", what, found));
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
                let is_total = self.eat_total_fn();
                if !(self.at_kw(Kw::Fn) && matches!(self.peek_at(1), Tok::Lower(_))) {
                    let span = attrs.last().map(|a| a.span).unwrap_or_else(|| self.span());
                    return self.error(span, "Attributes like `@fbip` go on functions (`@fbip fn f(...)`).");
                }
                self.bump();
                let f = self.nested(|p| p.fn_decl(Visibility::Private, attrs, is_total, sstart))?;
                stmts.push(Stmt::Fn(Box::new(f)));
                self.eat(&Tok::Semi);
                continue;
            }
            let local_total = self.at_word("total") && self.peek_at(1) == &Tok::Kw(Kw::Fn) && matches!(self.peek_at(2), Tok::Lower(_));
            if local_total || (self.at_kw(Kw::Fn) && matches!(self.peek_at(1), Tok::Lower(_))) {
                let is_total = self.eat_total_fn();
                self.bump();
                let f = self.nested(|p| p.fn_decl(Visibility::Private, Vec::new(), is_total, sstart))?;
                stmts.push(Stmt::Fn(Box::new(f)));
                self.eat(&Tok::Semi);
                continue;
            }
            let e = self.expr()?;
            let assign = if self.nl_before() {
                None
            } else {
                match self.peek() {
                    Tok::Eq => Some(None),
                    Tok::PlusEq => Some(Some(AssignOp::Add)),
                    Tok::MinusEq => Some(Some(AssignOp::Sub)),
                    Tok::StarEq => Some(Some(AssignOp::Mul)),
                    Tok::SlashEq => Some(Some(AssignOp::Div)),
                    _ => None,
                }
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
            } else if self.nl_before() || e.is_block_like() {
                stmts.push(Stmt::Expr(e));
            } else {
                let found = self.peek().describe();
                let span = self.span();
                return self.error(
                    span,
                    format!("I was expecting a newline, `;` or `}}` after this expression, but found {}. A statement ends at a newline (or `;` on the same line).", found),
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
            Tok::Kw(Kw::Or) => BinOp::Or,
            Tok::Kw(Kw::And) => BinOp::And,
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
            Tok::At => BinOp::MatMul,
            _ => return None,
        })
    }

    fn binary(&mut self, min_prec: u8) -> PResult<Expr> {
        let mut lhs = self.unary()?;
        let mut chain = 0;
        let mut comparisons = 0;
        loop {
            // A1: in a block, a line starting with anything but a
            // continuation operator (`|>`, `and`, `or`, `++`) starts a new
            // statement (so a leading `-` is a negation, not a subtraction).
            if self.stmt_break() && !matches!(self.peek(), Tok::PipeGt | Tok::Kw(Kw::And | Kw::Or) | Tok::PlusPlus) {
                break;
            }
            if self.attr_starts_item() {
                break;
            }
            if self.at(&Tok::LArrow) && matches!(self.peek_at(1), Tok::Int(_) | Tok::BigInt(_) | Tok::Float(_)) {
                self.diags.push(
                    Diagnostic::error("E_PARSE", self.source, self.span(), "Ker reads `<-` as the binding arrow in `with x <- f()`.")
                        .with_hint("To compare against a negative number, separate `<` and `-` with a space, as in `n < -1`."),
                );
                return Err(());
            }
            let Some(op) = self.peek_binop() else { break };
            let prec = op.precedence();
            if prec < min_prec {
                break;
            }
            // Parentheses start their own binary parse. Only flag an
            // ungrouped chain, including the well-typed Bool case.
            if prec == BinOp::Eq.precedence() {
                comparisons += 1;
                if comparisons == 2 {
                    self.diags.push(
                        Diagnostic::warning("W_CHAINED_COMPARISON", self.source, self.span(), "Comparisons associate to the left. This compares the first Bool result again.")
                            .with_hint("Use `a < b and b < c` for two comparisons, or parenthesize the first result explicitly. Bind a computed middle value once."),
                    );
                }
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
            // A1: a line starting with `(`, `[` or `?` starts a new statement;
            // a leading `.` continues the expression.
            if self.stmt_break() && !self.at(&Tok::Dot) {
                break;
            }
            if matches!(self.peek(), Tok::LParen | Tok::Dot | Tok::LBracket | Tok::Question) {
                chain += 1;
                self.check_depth(chain)?;
            }
            match self.peek() {
                Tok::LParen => {
                    self.bump();
                    let args = self.call_args()?;
                    let span = Span::new(e.span.start, self.prev_end());
                    let id = self.id();
                    e = Expr { id, kind: ExprKind::Call(Box::new(e), args), span };
                }
                Tok::Dot => {
                    self.bump();
                    // `t.0`: a tuple element (the lexer never reads a number
                    // right after `.` as a float, so `t.0.1` chains).
                    let (name, nspan) = match self.peek().clone() {
                        Tok::Int(n) if n >= 0 => (n.to_string(), self.bump().span),
                        _ => self.expect_lower("for a field name after `.`")?,
                    };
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
                "Slice syntax `e[a:b]` is reserved for `std::tensor` (Ker v0.8). For part of an array, write `range(a, b).map(fn(i) { xs[i] })`.",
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

    /// Call arguments after `(`: positional expressions, then `name: expr`
    /// named arguments (v0.4; the order rules are checked once the callee
    /// is resolved).
    fn call_args(&mut self) -> PResult<Vec<Expr>> {
        self.struct_ok(|p| {
            let mut items = Vec::new();
            while !p.at(&Tok::RParen) {
                if let (Tok::Lower(name), Tok::Colon) = (p.peek().clone(), p.peek_at(1)) {
                    let start = p.span().start;
                    let name_span = p.bump().span;
                    p.bump();
                    let value = p.expr()?;
                    items.push(p.mk(ExprKind::NamedArg { name, name_span, value: Box::new(value) }, start));
                } else {
                    items.push(p.expr()?);
                }
                if !p.eat(&Tok::Comma) {
                    break;
                }
            }
            p.expect(&Tok::RParen, "to close the arguments")?;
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
        let (expr_span, spec) = match crate::fmt_spec::split_interp_format_spec(self.src, span) {
            Some((es, ss)) => {
                let spec_str = &self.src[ss.start..ss.end];
                if let Err(reason) = crate::fmt_spec::parse_format_spec(spec_str) {
                    return self.error_code(
                        "E_FORMAT_SPEC",
                        ss,
                        format!("`{spec_str}` is not a valid format specifier: {reason} (examples: `.4f`, `04d`, `>10`, `.2e`, `.1%`, `,`)."),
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
        let (result, diags, placeholders, qualified) = {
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
            (r, std::mem::take(&mut sub.diags), std::mem::take(&mut sub.placeholders), std::mem::take(&mut sub.qualified))
        };
        self.diags.extend(diags);
        self.placeholders.extend(placeholders);
        for q in qualified {
            if !self.qualified.contains(&q) {
                self.qualified.push(q);
            }
        }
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
                // `[:]` is the empty dict; `[k: v, ...]` a dict; otherwise an array.
                if self.at(&Tok::Colon) && self.peek_at(1) == &Tok::RBracket {
                    self.bump();
                    self.bump();
                    return Ok(self.mk(ExprKind::Dict(Vec::new()), start));
                }
                if self.index_binders_ahead().is_some() {
                    return self.index_comprehension(start, false);
                }
                self.struct_ok(|p| {
                    if p.eat(&Tok::RBracket) {
                        return Ok(p.mk(ExprKind::Array(Vec::new()), start));
                    }
                    let first = p.expr()?;
                    if p.eat(&Tok::Colon) {
                        let v = p.expr()?;
                        let mut entries = vec![(first, v)];
                        while p.eat(&Tok::Comma) {
                            if p.at(&Tok::RBracket) {
                                break;
                            }
                            let k = p.expr()?;
                            p.expect(&Tok::Colon, "between the dict key and value (write `key: value`)")?;
                            let v = p.expr()?;
                            entries.push((k, v));
                        }
                        p.expect(&Tok::RBracket, "to close the dict literal")?;
                        return Ok(p.mk(ExprKind::Dict(entries), start));
                    }
                    let mut items = vec![first];
                    while p.eat(&Tok::Comma) {
                        if p.at(&Tok::RBracket) {
                            break;
                        }
                        items.push(p.expr()?);
                    }
                    p.expect(&Tok::RBracket, "to close the array")?;
                    Ok(p.mk(ExprKind::Array(items), start))
                })
            }
            Tok::LBrace => {
                // `{:}` / `{"a": 1}`: v0.1 dict literals.
                let dictish = match (self.peek_at(1), self.peek_at(2)) {
                    (Tok::Colon, Tok::RBrace) => true,
                    (Tok::Str(_) | Tok::Interp(_) | Tok::Int(_) | Tok::Float(_) | Tok::Bool(_), Tok::Colon) => true,
                    _ => false,
                };
                if dictish {
                    return self.brace_dict_error();
                }
                if self.brace_is_eq_record() {
                    let span = self.toks[self.pos + 2].span;
                    return self.field_eq_error(span);
                }
                // `{ ..base, f: v }` and `{ f: v, ... }` are records; anything
                // else (including `{}` and `{ x = v }`) is a block.
                let is_record = matches!((self.peek_at(1), self.peek_at(2)), (Tok::DotDot, _) | (Tok::Lower(_), Tok::Colon));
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
                        fields.push(p.field_init(true)?);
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
                if self.index_binders_ahead().is_some() {
                    return self.index_comprehension(start, true);
                }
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
                let value = if starts_expr(self.peek()) && !self.stmt_break() { Some(Box::new(self.expr()?)) } else { None };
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
                        let body = p.expr()?;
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
                if args.len() > 1 {
                    let span = Span::new(start, self.prev_end());
                    return self.error_code(
                        "E_RESUME_STATE_ARG",
                        span,
                        "`resume` takes only the operation's result. Handler state is a clause-scoped `var`: declare it with `handle body() state s = init { ... }`, then write `s = next; resume(v)`.",
                    );
                }
                Ok(self.mk(ExprKind::Resume(args), start))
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
                    let path = self.path(qual, name, Span::new(start, self.prev_end()));
                    if is_upper && self.at(&Tok::LBrace) && !self.stmt_break() {
                        if !self.no_struct {
                            return self.struct_lit(path, start);
                        }
                        if matches!((self.peek_at(1), self.peek_at(2)), (Tok::DotDot, _) | (Tok::Lower(_), Tok::Colon | Tok::Comma)) {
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

    /// `Path { ..base, field: value, punned }` (at the `{`).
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

    /// `handle <body> [as h] [state s[: T] = init] { clauses }` after the body.
    fn handler(&mut self, body: Expr, start: usize) -> PResult<Expr> {
        let mut as_name = None;
        let mut state = None;
        loop {
            if self.at_kw(Kw::As) && matches!(self.peek_at(1), Tok::Lower(_)) {
                let kw = self.bump().span;
                let (n, sp) = self.expect_lower("for the handler's name")?;
                if as_name.is_some() {
                    return self.error(Span::new(kw.start, sp.end), "This handler already has a name.");
                }
                let id = self.id();
                as_name = Some((id, n, sp));
            } else if self.at_word("state") && matches!(self.peek_at(1), Tok::Lower(_)) && matches!(self.peek_at(2), Tok::Eq | Tok::Colon) {
                let kw = self.bump().span;
                let (n, _) = self.expect_lower("for the handler state name")?;
                // `state n: T = init` is `state n = (init: T)`.
                let ty = if self.eat(&Tok::Colon) { Some(self.ty()?) } else { None };
                self.expect(&Tok::Eq, "after the state name")?;
                let init_start = self.span().start;
                let mut init = self.head_expr()?;
                if let Some(ty) = ty {
                    init = self.mk(ExprKind::Ascribe(Box::new(init), ty), init_start);
                }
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
                let block_like;
                if p.at_kw(Kw::Let) {
                    let span = p.span();
                    return p.error(
                        span,
                        "Handler state is declared in the handler head, not with `let` inside the braces: write `handle body() state s = init { ... }`, then update it in a clause with `s = next` before `resume(v)`.",
                    );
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
                    if p.at(&Tok::LParen) {
                        let span = p.span();
                        return p.error(span, "`finally` takes no parameter: write `finally => ...` and read the handler `state` by its name.");
                    }
                    p.expect(&Tok::FatArrow, "after `finally`")?;
                    let body = p.expr()?;
                    block_like = body.is_block_like();
                    let span = Span::new(cstart, p.prev_end());
                    if finally.is_some() {
                        return p.error(span, "A handler has at most one `finally` clause.");
                    }
                    finally = Some(FinallyClause { body, span });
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
                    let body = p.expr()?;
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
        let handler = Handler { state, as_name, ret, clauses, finally, span: Span::new(hstart, hend) };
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
                    return Ok(self.path(qual, s, Span::new(start, self.prev_end())));
                }
                other => {
                    let span = self.span();
                    return self.error(span, format!("I was expecting an operation name, `return(...)` or `finally` in this handler, but found {}.", other.describe()));
                }
            }
        }
    }

    /// `name: value`, or (when `punning`) a bare `name` meaning `name: name`.
    fn field_init(&mut self, punning: bool) -> PResult<FieldInit> {
        let (name, name_span) = self.expect_lower("for a field name")?;
        if self.at(&Tok::Eq) {
            let span = self.span();
            return self.field_eq_error(span);
        }
        if punning && !self.at(&Tok::Colon) {
            let id = self.id();
            let value = Expr { id, kind: ExprKind::Var(Path::simple(name.clone(), name_span)), span: name_span };
            return Ok(FieldInit { name, name_span, value, punned: true });
        }
        self.expect(&Tok::Colon, "after the field name (as in `port: 80`)")?;
        let value = self.expr()?;
        Ok(FieldInit { name, name_span, value, punned: false })
    }

    /// The fields of a record or named-field pattern after `{`:
    /// `x`, `x: pat`, `..` (the `{` already consumed; returns at `}`).
    fn field_pats(&mut self, context: &str) -> PResult<(Vec<(String, Option<Pat>, NodeId)>, bool)> {
        let mut fields = Vec::new();
        let mut rest = false;
        while !self.at(&Tok::RBrace) {
            if self.eat(&Tok::DotDot) {
                rest = true;
                break;
            }
            let (name, _) = self.expect_lower(context)?;
            if self.at(&Tok::Eq) {
                let span = self.span();
                return self.field_eq_error(span);
            }
            let sub = if self.eat(&Tok::Colon) { Some(self.pat()?) } else { None };
            let id = self.id();
            fields.push((name, sub, id));
            if !self.eat(&Tok::Comma) {
                break;
            }
        }
        Ok((fields, rest))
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

    /// A pattern, optionally named whole with `pat as name` (Python's
    /// as-pattern: `Cons(x, rest) as whole`).
    fn pat_inner(&mut self) -> PResult<Pat> {
        let start = self.span().start;
        let mut pat = self.pat_atom()?;
        let mut chain = 0;
        while self.at_kw(Kw::As) {
            chain += 1;
            self.check_depth(chain)?;
            self.bump();
            let (name, nspan) = self.expect_lower("for the name after `as` (as in `Cons(x, rest) as whole`)")?;
            let id = self.id();
            pat = Pat { id, kind: PatKind::As(name, Box::new(pat)), span: Span::new(start, nspan.end) };
        }
        Ok(pat)
    }

    fn pat_atom(&mut self) -> PResult<Pat> {
        let start = self.span().start;
        let tok = self.peek().clone();
        let kind = match tok {
            Tok::Lower(s) if self.peek_at(1) != &Tok::ColonColon => {
                let name_span = self.bump().span;
                if s == "_" {
                    PatKind::Wild
                } else if self.at(&Tok::At) {
                    // The old `name @ pat` spelling: point at the new one.
                    let at = self.span();
                    return self.error(Span::new(name_span.start, at.end), format!("Ker names a whole pattern with `as` after it, not `@` before it: write `<pattern> as {}`.", s));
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
                let (fields, rest) = self.field_pats("for a field name in this record pattern")?;
                self.expect(&Tok::RBrace, "to close the record pattern")?;
                PatKind::Record(fields, rest)
            }
            Tok::Upper(_) | Tok::Lower(_) => {
                let path = self.upper_path("for a constructor")?;
                if self.eat(&Tok::LBrace) {
                    // `Config { host, port: p, .. }`: a named-field pattern.
                    let (fields, rest) = self.field_pats("for a field name in this pattern")?;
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

/// An integer literal that does not fit in `Int`.
pub fn big_int_message(digits: &str) -> String {
    format!("The number `{}` does not fit in a 64-bit integer (Int ranges from -9223372036854775808 to 9223372036854775807).", digits)
}

/// The function attribute a bare `@name` writes, if any.
fn attr_named(name: &str) -> Option<AttrKind> {
    match name {
        "tco" => Some(AttrKind::Tco),
        "kernel" => Some(AttrKind::Kernel),
        "exact" => Some(AttrKind::Exact),
        "fbip" => Some(AttrKind::Fbip(None)),
        _ => None,
    }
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
use std::dict::{insert, Dict}
pub type Tree[k] = Leaf | Node(Tree[k], k, Tree[k])
effect Fail { fail(msg: String) -> Never }
fn f(x, y: Int) -> Int ! {Console | e} where Ord[a] requires x > 0 {
  let p = { a: 1, b: 2 };
  let q = { ..p, a: 3 };
  with seeded(1);
  match x { 0 => 1, n if n > 2 => { n }, _ => x |> g(1) }
}
let k = 3
test "t" { assert 1 + 2 * 3 == 7 }
test "p" (xs: Array[Int]) { len(xs) >= 0 }
"#,
        );
        assert_eq!(m.items.len(), 7);
    }

    #[test]
    fn op_sig_records_name_span_for_methods_and_operations() {
        let src = "\
trait Run[a] {
  @tco
  total
  fn
  run(x: a) -> Int { 1 }
}
effect Yield {
  ctl yield_val(x: Int) -> Int
}
";
        let m = parse_ok(src);
        let ItemKind::Trait(t) = &m.items[0].kind else { panic!("expected trait") };
        let meth = &t.methods[0];
        assert_eq!(meth.name, "run");
        assert_eq!(&src[meth.name_span.start..meth.name_span.end], "run");
        assert!(meth.name_span.start > meth.span.start);
        assert!(meth.name_span.end < meth.span.end);

        let ItemKind::Effect(e) = &m.items[1].kind else { panic!("expected effect") };
        let op = &e.ops[0];
        assert_eq!(op.name, "yield_val");
        assert_eq!(&src[op.name_span.start..op.name_span.end], "yield_val");
        assert!(op.name_span.start > op.span.start);
        assert!(op.name_span.end < op.span.end);
    }

    #[test]
    fn reports_missing_semicolon() {
        let mut n = 0;
        let p = parse_module("fn f() { let x = 1 x }", SourceId(0), &mut n);
        assert!(!p.diagnostics.is_empty());
    }
}
