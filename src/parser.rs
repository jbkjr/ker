//! Recursive-descent LL(2) parser for Ker v0.1.

use crate::ast::*;
use crate::diag::Diagnostic;
use crate::lexer::{lex, Comment, Kw, Tok, Token};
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
    let mut p = Parser { toks: &lexed.tokens, pos: 0, source, diags: lexed.diagnostics.clone(), next_id, src, depth: 0 };
    let module = p.module();
    Parsed { module, comments: lexed.comments, diagnostics: p.diags }
}

/// Parse a standalone type (used by `query` and builtin signatures).
pub fn parse_type_str(src: &str, next_id: &mut u32) -> Result<TypeExpr, Diagnostic> {
    let lexed = lex(src, SourceId(0));
    if let Some(d) = lexed.diagnostics.first() {
        return Err(d.clone());
    }
    let mut p = Parser { toks: &lexed.tokens, pos: 0, source: SourceId(0), diags: Vec::new(), next_id, src, depth: 0 };
    let t = p.ty().map_err(|_| p.diags.first().cloned().unwrap())?;
    if p.peek() != &Tok::Eof {
        return Err(Diagnostic::error("E_PARSE", SourceId(0), p.span(), format!("Unexpected {} after the type.", p.peek().describe())));
    }
    Ok(t)
}

/// Parse a standalone row such as `{Console | e}`.
pub fn parse_row_str(src: &str, next_id: &mut u32) -> Result<RowExpr, Diagnostic> {
    let lexed = lex(src, SourceId(0));
    if let Some(d) = lexed.diagnostics.first() {
        return Err(d.clone());
    }
    let mut p = Parser { toks: &lexed.tokens, pos: 0, source: SourceId(0), diags: Vec::new(), next_id, src, depth: 0 };
    let r = p.row().map_err(|_| p.diags.first().cloned().unwrap())?;
    Ok(r)
}

/// Parse a standalone expression (REPL support).
pub fn parse_expr_str(src: &str, source: SourceId, next_id: &mut u32) -> Result<Expr, Vec<Diagnostic>> {
    let lexed = lex(src, source);
    if !lexed.diagnostics.is_empty() {
        return Err(lexed.diagnostics);
    }
    let mut p = Parser { toks: &lexed.tokens, pos: 0, source, diags: Vec::new(), next_id, src, depth: 0 };
    match p.expr() {
        Ok(e) if p.peek() == &Tok::Eof => Ok(e),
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
}

fn is_item_start(t: &Tok) -> bool {
    matches!(
        t,
        Tok::Kw(Kw::Fn | Kw::Type | Kw::Alias | Kw::Effect | Kw::Trait | Kw::Impl | Kw::Let | Kw::Test | Kw::Prop | Kw::Use | Kw::Pub | Kw::Opaque)
    )
}

impl<'a> Parser<'a> {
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
        self.diags.push(Diagnostic::error("E_PARSE", self.source, span, msg));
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
            if is_item_start(self.peek()) && self.line_col1(self.span().start) {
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
                Ok(it) => items.push(it),
                Err(()) => {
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
        if self.eat_kw(Kw::Use) {
            let u = self.use_decl(start)?;
            return Ok(Item { kind: ItemKind::Use(u), span: Span::new(start, self.prev_end()) });
        }
        let is_pub = self.eat_kw(Kw::Pub);
        let opaque = self.eat_kw(Kw::Opaque);
        if opaque && !self.at_kw(Kw::Type) {
            let span = self.span();
            return self.error(span, "Only a `type` can be `opaque`.");
        }
        let kind = match self.peek().clone() {
            Tok::Kw(Kw::Type) => {
                self.bump();
                ItemKind::Type(self.type_decl(is_pub, opaque)?)
            }
            Tok::Kw(Kw::Alias) => {
                self.bump();
                let (name, name_span) = self.expect_upper("for the alias name")?;
                let params = self.type_params()?;
                self.expect(&Tok::Eq, "after the alias name")?;
                let ty = self.ty()?;
                ItemKind::Alias(AliasDecl { is_pub, name, name_span, params, ty })
            }
            Tok::Kw(Kw::Effect) => {
                self.bump();
                ItemKind::Effect(self.effect_decl(is_pub)?)
            }
            Tok::Kw(Kw::Trait) => {
                self.bump();
                ItemKind::Trait(self.trait_decl(is_pub)?)
            }
            Tok::Kw(Kw::Impl) => {
                self.bump();
                ItemKind::Impl(self.impl_decl()?)
            }
            Tok::Kw(Kw::Fn) => {
                self.bump();
                ItemKind::Fn(self.fn_decl(is_pub, start)?)
            }
            Tok::Kw(Kw::Let) => {
                self.bump();
                let (name, name_span) = self.expect_lower("for the constant's name")?;
                let ty = if self.eat(&Tok::Colon) { Some(self.ty()?) } else { None };
                self.expect(&Tok::Eq, "after the constant's name")?;
                let value = self.expr()?;
                self.eat(&Tok::Semi);
                ItemKind::Let(LetDecl { is_pub, name, name_span, ty, value })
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
                    format!("I was expecting a declaration (`fn`, `type`, `effect`, `let`, `test`, ...), but found {}.", other.describe()),
                );
            }
        };
        Ok(Item { kind, span: Span::new(start, self.prev_end()) })
    }

    fn use_decl(&mut self, start: usize) -> PResult<UseDecl> {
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
        Ok(UseDecl { path, items, span: Span::new(start, self.prev_end()) })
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

    fn type_decl(&mut self, is_pub: bool, opaque: bool) -> PResult<TypeDecl> {
        let (name, name_span) = self.expect_upper("for the type name")?;
        let params = self.type_params()?;
        self.expect(&Tok::Eq, "after the type name")?;
        self.eat(&Tok::Bar);
        let mut variants = Vec::new();
        loop {
            let (vname, vspan) = self.expect_upper("for a constructor name")?;
            let mut fields = Vec::new();
            if self.eat(&Tok::LParen) {
                while !self.at(&Tok::RParen) {
                    fields.push(self.ty()?);
                    if !self.eat(&Tok::Comma) {
                        break;
                    }
                }
                self.expect(&Tok::RParen, "to close the constructor fields")?;
            }
            variants.push(Variant { name: vname, fields, span: Span::new(vspan.start, self.prev_end()) });
            if !self.eat(&Tok::Bar) {
                break;
            }
        }
        Ok(TypeDecl { is_pub, opaque, name, name_span, params, variants })
    }

    fn op_sig(&mut self) -> PResult<OpSig> {
        let start = self.span().start;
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
        Ok(OpSig { name, params, ret, row, span: Span::new(start, self.prev_end()) })
    }

    fn effect_decl(&mut self, is_pub: bool) -> PResult<EffectDecl> {
        let (name, name_span) = self.expect_upper("for the effect name")?;
        let params = self.type_params()?;
        self.expect(&Tok::LBrace, "to start the effect's operations")?;
        let mut ops = Vec::new();
        while !self.at(&Tok::RBrace) {
            ops.push(self.op_sig()?);
            if !self.eat(&Tok::Comma) && !self.eat(&Tok::Semi) {
                break;
            }
        }
        self.expect(&Tok::RBrace, "to close the effect")?;
        Ok(EffectDecl { is_pub, name, name_span, params, ops })
    }

    fn trait_decl(&mut self, is_pub: bool) -> PResult<TraitDecl> {
        let (name, name_span) = self.expect_upper("for the trait name")?;
        let params = self.type_params()?;
        if params.len() != 1 {
            return self.error(name_span, "A trait takes exactly one type parameter, like `trait Num[a]`.");
        }
        self.expect(&Tok::LBrace, "to start the trait's methods")?;
        let mut methods = Vec::new();
        while !self.at(&Tok::RBrace) {
            self.eat_kw(Kw::Fn);
            methods.push(self.op_sig()?);
            if !self.eat(&Tok::Comma) && !self.eat(&Tok::Semi) && !self.at_kw(Kw::Fn) && !matches!(self.peek(), Tok::Lower(_)) {
                break;
            }
        }
        self.expect(&Tok::RBrace, "to close the trait")?;
        Ok(TraitDecl { is_pub, name, name_span, param: params.into_iter().next().unwrap(), methods })
    }

    fn bound(&mut self) -> PResult<Bound> {
        let start = self.span().start;
        let trait_name = self.upper_path("for a trait name")?;
        self.expect(&Tok::LBracket, "after the trait name")?;
        let ty = self.ty()?;
        self.expect(&Tok::RBracket, "after the bound's type")?;
        Ok(Bound { trait_name, ty, span: Span::new(start, self.prev_end()) })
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
        self.expect(&Tok::RBracket, "after the implementing type")?;
        let bounds = self.bounds()?;
        self.expect(&Tok::LBrace, "to start the impl body")?;
        let mut methods = Vec::new();
        while !self.at(&Tok::RBrace) {
            let start = self.span().start;
            self.expect(&Tok::Kw(Kw::Fn), "to start a method")?;
            methods.push(self.fn_decl(false, start)?);
        }
        self.expect(&Tok::RBrace, "to close the impl")?;
        Ok(ImplDecl { trait_name, ty, bounds, methods })
    }

    fn params(&mut self) -> PResult<Vec<Param>> {
        // `(` already consumed.
        let mut params = Vec::new();
        while !self.at(&Tok::RParen) {
            let (name, sp) = self.expect_lower("for a parameter name")?;
            let ty = if self.eat(&Tok::Colon) { Some(self.ty()?) } else { None };
            let id = self.id();
            params.push(Param { id, name, ty, span: Span::new(sp.start, self.prev_end()) });
            if !self.eat(&Tok::Comma) {
                break;
            }
        }
        self.expect(&Tok::RParen, "to close the parameters")?;
        Ok(params)
    }

    fn fn_decl(&mut self, is_pub: bool, start: usize) -> PResult<FnDecl> {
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
            let kind = match self.peek() {
                Tok::Kw(Kw::Requires) => ContractKind::Requires,
                Tok::Kw(Kw::Ensures) => ContractKind::Ensures,
                Tok::Kw(Kw::Decreases) => ContractKind::Decreases,
                _ => break,
            };
            let cstart = self.bump().span.start;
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
        Ok(FnDecl { is_pub, id, name, name_span, params, ret, row, bounds, contracts, body, span: Span::new(start, self.prev_end()) })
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
            return Ok(TypeExpr::Fn { params: vec![t], ret: Box::new(ret), row: None, span: Span::new(start, self.prev_end()) });
        }
        Ok(t)
    }

    pub fn ty(&mut self) -> PResult<TypeExpr> {
        let start = self.span().start;
        let t = self.ty_atom()?;
        if self.eat(&Tok::Arrow) {
            let ret = self.nested(|p| p.ty_atom_or_fn_ret())?;
            let row = if self.eat(&Tok::Bang) { Some(self.row()?) } else { None };
            return Ok(TypeExpr::Fn { params: vec![t], ret: Box::new(ret), row, span: Span::new(start, self.prev_end()) });
        }
        Ok(t)
    }

    fn ty_atom(&mut self) -> PResult<TypeExpr> {
        self.nested(|p| p.ty_atom_inner())
    }

    fn ty_atom_inner(&mut self) -> PResult<TypeExpr> {
        let start = self.span().start;
        match self.peek().clone() {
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
                    return Ok(TypeExpr::Fn { params: items, ret: Box::new(ret), row, span: Span::new(start, self.prev_end()) });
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
            Tok::Lower(s) if self.peek_at(1) != &Tok::ColonColon => {
                self.bump();
                Ok(TypeExpr::Var(s, Span::new(start, self.prev_end())))
            }
            Tok::Lower(_) | Tok::Upper(_) => {
                let path = self.upper_path("for a type name")?;
                let mut args = Vec::new();
                if self.eat(&Tok::LBracket) {
                    while !self.at(&Tok::RBracket) {
                        args.push(self.ty()?);
                        if !self.eat(&Tok::Comma) {
                            break;
                        }
                    }
                    self.expect(&Tok::RBracket, "to close the type arguments")?;
                }
                Ok(TypeExpr::Named { path, args, span: Span::new(start, self.prev_end()) })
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
            return Ok(TypeExpr::Fn { params: vec![t], ret: Box::new(ret), row, span: Span::new(start, self.prev_end()) });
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
        let mut args = Vec::new();
        if self.eat(&Tok::LBracket) {
            while !self.at(&Tok::RBracket) {
                args.push(self.ty()?);
                if !self.eat(&Tok::Comma) {
                    break;
                }
            }
            self.expect(&Tok::RBracket, "to close the effect's type arguments")?;
        }
        Ok(RowLabel { name, args, span: Span::new(start, self.prev_end()) })
    }

    // -----------------------------------------------------------------------
    // Blocks and statements

    fn block(&mut self) -> PResult<Block> {
        let start = self.expect(&Tok::LBrace, "to start a block")?.start;
        self.block_rest(start)
    }

    fn block_rest(&mut self, start: usize) -> PResult<Block> {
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
                if !self.eat(&Tok::Semi) && !self.at(&Tok::RBrace) {
                    self.expect(&Tok::Semi, "after this `let`")?;
                }
                continue;
            }
            if self.eat_kw(Kw::With) {
                let expr = self.postfix_expr()?;
                let span = Span::new(sstart, self.prev_end());
                stmts.push(Stmt::With { expr, span });
                if !self.eat(&Tok::Semi) && !self.at(&Tok::RBrace) {
                    self.expect(&Tok::Semi, "after this `with` (the rest of the block is passed as a function)")?;
                }
                continue;
            }
            if self.at_kw(Kw::Fn) && matches!(self.peek_at(1), Tok::Lower(_)) {
                self.bump();
                let f = self.fn_decl(false, sstart)?;
                stmts.push(Stmt::Fn(Box::new(f)));
                self.eat(&Tok::Semi);
                continue;
            }
            let e = self.expr()?;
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
            _ => return None,
        })
    }

    fn binary(&mut self, min_prec: u8) -> PResult<Expr> {
        let mut lhs = self.unary()?;
        let mut chain = 0;
        while let Some(op) = self.peek_binop() {
            let prec = op.precedence();
            if prec < min_prec {
                break;
            }
            // Each link nests the left operand one level deeper.
            chain += 1;
            self.check_depth(chain)?;
            self.bump();
            let rhs = self.binary(prec + 1)?;
            let span = lhs.span.to(rhs.span);
            let id = self.id();
            lhs = Expr { id, kind: ExprKind::Binary(op, Box::new(lhs), Box::new(rhs)), span };
        }
        Ok(lhs)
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
            return Ok(Expr { id, kind: ExprKind::Unary(op, Box::new(e)), span });
        }
        self.postfix_expr()
    }

    fn postfix_expr(&mut self) -> PResult<Expr> {
        let mut e = self.primary()?;
        let mut chain = 0;
        loop {
            if matches!(self.peek(), Tok::LParen | Tok::Dot | Tok::LBracket) {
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
                    self.bump();
                    let idx = self.expr()?;
                    self.expect(&Tok::RBracket, "to close the index")?;
                    let span = Span::new(e.span.start, self.prev_end());
                    let id = self.id();
                    e = Expr { id, kind: ExprKind::Index(Box::new(e), Box::new(idx)), span };
                }
                _ => break,
            }
        }
        Ok(e)
    }

    fn expr_list(&mut self, close: &Tok, context: &str) -> PResult<Vec<Expr>> {
        let mut items = Vec::new();
        while !self.at(close) {
            items.push(self.expr()?);
            if !self.eat(&Tok::Comma) {
                break;
            }
        }
        self.expect(close, context)?;
        Ok(items)
    }

    fn mk(&mut self, kind: ExprKind, start: usize) -> Expr {
        let id = self.id();
        Expr { id, kind, span: Span::new(start, self.prev_end()) }
    }

    fn primary(&mut self) -> PResult<Expr> {
        let start = self.span().start;
        let tok = self.peek().clone();
        match tok {
            Tok::Int(i) => {
                self.bump();
                Ok(self.mk(ExprKind::Int(i), start))
            }
            Tok::Float(f) => {
                self.bump();
                Ok(self.mk(ExprKind::Float(f), start))
            }
            Tok::Str(s) => {
                self.bump();
                Ok(self.mk(ExprKind::Str(s), start))
            }
            Tok::Bool(b) => {
                self.bump();
                Ok(self.mk(ExprKind::Bool(b), start))
            }
            Tok::Hole(h) => {
                self.bump();
                Ok(self.mk(ExprKind::Hole(h), start))
            }
            Tok::LParen => {
                self.bump();
                if self.eat(&Tok::RParen) {
                    return Ok(self.mk(ExprKind::Unit, start));
                }
                let first = self.expr()?;
                if self.eat(&Tok::Colon) {
                    let ty = self.ty()?;
                    self.expect(&Tok::RParen, "to close the type ascription")?;
                    return Ok(self.mk(ExprKind::Ascribe(Box::new(first), ty), start));
                }
                if self.at(&Tok::Comma) {
                    let mut items = vec![first];
                    while self.eat(&Tok::Comma) {
                        if self.at(&Tok::RParen) {
                            break;
                        }
                        items.push(self.expr()?);
                    }
                    self.expect(&Tok::RParen, "to close the tuple")?;
                    return Ok(self.mk(ExprKind::Tuple(items), start));
                }
                self.expect(&Tok::RParen, "to close the parentheses")?;
                // The parenthesized expression's span includes the parentheses.
                let mut first = first;
                first.span = Span::new(start, self.prev_end());
                Ok(first)
            }
            Tok::LBracket => {
                self.bump();
                let items = self.expr_list(&Tok::RBracket, "to close the array")?;
                Ok(self.mk(ExprKind::Array(items), start))
            }
            Tok::LBrace => {
                let is_record = matches!(self.peek_at(1), Tok::RBrace | Tok::DotDot)
                    || (matches!(self.peek_at(1), Tok::Lower(_)) && self.peek_at(2) == &Tok::Eq);
                self.bump();
                if !is_record {
                    let b = self.block_rest(start)?;
                    return Ok(self.mk(ExprKind::Block(b), start));
                }
                if self.eat(&Tok::DotDot) {
                    let base = self.expr()?;
                    let mut fields = Vec::new();
                    while self.eat(&Tok::Comma) {
                        if self.at(&Tok::RBrace) {
                            break;
                        }
                        fields.push(self.field_init()?);
                    }
                    self.expect(&Tok::RBrace, "to close the record update")?;
                    return Ok(self.mk(ExprKind::RecordUpdate(Box::new(base), fields), start));
                }
                let mut fields = Vec::new();
                while !self.at(&Tok::RBrace) {
                    fields.push(self.field_init()?);
                    if !self.eat(&Tok::Comma) {
                        break;
                    }
                }
                self.expect(&Tok::RBrace, "to close the record")?;
                Ok(self.mk(ExprKind::Record(fields), start))
            }
            Tok::Kw(Kw::Fn) => {
                self.bump();
                self.expect(&Tok::LParen, "after `fn` (an anonymous function starts with `fn(`)")?;
                let params = self.params()?;
                let body = self.block()?;
                Ok(self.mk(ExprKind::Lambda(params, body), start))
            }
            Tok::Kw(Kw::If) => self.if_expr(),
            Tok::Kw(Kw::Match) => {
                self.bump();
                let scrut = self.expr()?;
                self.expect(&Tok::LBrace, "to start the match arms")?;
                let mut arms = Vec::new();
                while !self.at(&Tok::RBrace) {
                    let astart = self.span().start;
                    let pat = self.pat()?;
                    let guard = if self.eat_kw(Kw::If) { Some(self.expr()?) } else { None };
                    self.expect(&Tok::FatArrow, "after the pattern")?;
                    let body = self.expr()?;
                    let span = Span::new(astart, self.prev_end());
                    let block_like = body.is_block_like();
                    arms.push(Arm { pat, guard, body, span });
                    if !self.eat(&Tok::Comma) && !(block_like && !self.at(&Tok::RBrace)) {
                        break;
                    }
                }
                self.expect(&Tok::RBrace, "to close the match")?;
                Ok(self.mk(ExprKind::Match(Box::new(scrut), arms), start))
            }
            Tok::Kw(Kw::Handle) => {
                self.bump();
                let body = self.expr()?;
                let hstart = self.expect(&Tok::LBrace, "to start the handler clauses")?.start;
                let mut state = None;
                let mut ret = None;
                let mut clauses = Vec::new();
                while !self.at(&Tok::RBrace) {
                    let cstart = self.span().start;
                    let mut block_like = false;
                    if self.eat_kw(Kw::Let) {
                        let (n, _) = self.expect_lower("for the handler state name")?;
                        self.expect(&Tok::Eq, "after the state name")?;
                        let init = self.expr()?;
                        let id = self.id();
                        state = Some((id, n, init));
                    } else if self.eat_kw(Kw::Return) {
                        self.expect(&Tok::LParen, "after `return`")?;
                        let p = self.pat()?;
                        self.expect(&Tok::RParen, "to close the `return` pattern")?;
                        self.expect(&Tok::FatArrow, "after `return(...)`")?;
                        let b = self.expr()?;
                        block_like = b.is_block_like();
                        ret = Some((p, b));
                    } else {
                        let op = self.op_path()?;
                        self.expect(&Tok::LParen, "after the operation name")?;
                        let mut params = Vec::new();
                        while !self.at(&Tok::RParen) {
                            params.push(self.pat()?);
                            if !self.eat(&Tok::Comma) {
                                break;
                            }
                        }
                        self.expect(&Tok::RParen, "to close the operation's parameters")?;
                        self.expect(&Tok::FatArrow, "after the operation pattern")?;
                        let body = self.expr()?;
                        block_like = body.is_block_like();
                        let resume_id = self.id();
                        let state_id = self.id();
                        clauses.push(OpClause { op, params, body, span: Span::new(cstart, self.prev_end()), resume_id, state_id });
                    }
                    if !self.eat(&Tok::Comma) && !(block_like && !self.at(&Tok::RBrace)) {
                        break;
                    }
                }
                let hend = self.expect(&Tok::RBrace, "to close the handler")?.end;
                let handler = Handler { state, ret, clauses, span: Span::new(hstart, hend) };
                Ok(self.mk(ExprKind::Handle(Box::new(body), Box::new(handler)), start))
            }
            Tok::Kw(Kw::Assert) => {
                self.bump();
                let e = self.expr()?;
                Ok(self.mk(ExprKind::Assert(Box::new(e)), start))
            }
            Tok::Kw(Kw::Resume) => {
                self.bump();
                self.expect(&Tok::LParen, "after `resume`")?;
                let args = self.expr_list(&Tok::RParen, "to close `resume(...)`")?;
                Ok(self.mk(ExprKind::Resume(args), start))
            }
            Tok::Kw(Kw::Result) => {
                self.bump();
                Ok(self.mk(ExprKind::ResultRef, start))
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
                    return self.error(span, format!("I was expecting an operation name, `return(...)` or `let` in this handler, but found {}.", other.describe()));
                }
            }
        }
    }

    fn field_init(&mut self) -> PResult<FieldInit> {
        let (name, name_span) = self.expect_lower("for a field name")?;
        self.expect(&Tok::Eq, "after the field name")?;
        let value = self.expr()?;
        Ok(FieldInit { name, name_span, value })
    }

    fn if_expr(&mut self) -> PResult<Expr> {
        let start = self.span().start;
        self.expect(&Tok::Kw(Kw::If), "")?;
        let cond = self.expr()?;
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
            Tok::Float(f) => {
                self.bump();
                PatKind::Float(f)
            }
            Tok::Str(s) => {
                self.bump();
                PatKind::Str(s)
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
