//! Lossless lexer. Every byte of the input is covered by exactly one token
//! or one trivia item (whitespace, `//` comment, `///` doc comment), so the
//! formatter can preserve comments.
//!
//! v0.2a hard keywords add `for`, `while`, `break`, `continue`, `var`, `in`,
//! `as` and `struct`. The rest of the v0.2a vocabulary is contextual (see
//! [`CONTEXTUAL_KEYWORDS`]): those words stay ordinary identifiers (`total`,
//! `state`, `row`, `abort`, `tail`, ...) and the parser recognizes them only
//! where they cannot be one.

use crate::diag::Diagnostic;
use crate::span::{SourceId, Span};

/// Maximum byte length of an identifier.
pub const MAX_IDENT_BYTES: usize = 255;

/// Whether `s` fits within [`MAX_IDENT_BYTES`].
#[inline]
pub fn ident_within_limit(s: &str) -> bool {
    s.len() <= MAX_IDENT_BYTES
}

/// Whether `s` is a lowercase identifier within [`MAX_IDENT_BYTES`].
pub fn is_lower_ident(s: &str) -> bool {
    let mut cs = s.chars();
    ident_within_limit(s)
        && matches!(cs.next(), Some(c) if c.is_ascii_lowercase() || c == '_')
        && cs.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

#[cold]
#[inline(never)]
fn name_too_long_message(len: usize) -> String {
    format!("This name is {} bytes long. A name can be at most {} bytes.", len, MAX_IDENT_BYTES)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kw {
    Fn,
    Let,
    Match,
    If,
    Else,
    Type,
    Alias,
    Effect,
    Handle,
    Return,
    Resume,
    Trait,
    Impl,
    Where,
    Requires,
    Ensures,
    Decreases,
    Test,
    Assert,
    Use,
    Pub,
    Opaque,
    With,
    Not,
    And,
    Or,
    For,
    While,
    Break,
    Continue,
    Var,
    In,
    As,
    Struct,
    /// v1.2: `extern "C" { ... }` foreign declarations.
    Extern,
}

/// Words the parser treats as keywords only in specific positions:
/// `state` (handler head), `finally` (handler clause), `ctl`/`multi`
/// (operation modifiers; `tail`/`abort` only for their migration errors),
/// `spec` (before `requires`/`ensures`/`invariant`), `invariant`/`derive`
/// (after a `struct`/`type`), `total` (`total fn`, `total (a) -> b`), `cap`
/// (`cap effect`), `row`/`prop` (item start, migration errors only), `law`
/// (reserved inside `trait`/`effect`), `pkg` (`pub(pkg)`) and `result` (the
/// return value inside `ensures`; an ordinary name everywhere else).
pub const CONTEXTUAL_KEYWORDS: &[&str] =
    &["state", "finally", "ctl", "tail", "abort", "multi", "spec", "invariant", "derive", "total", "cap", "row", "prop", "law", "pkg", "result"];

impl Kw {
    pub fn from_str(s: &str) -> Option<Kw> {
        Some(match s {
            "fn" => Kw::Fn,
            "let" => Kw::Let,
            "match" => Kw::Match,
            "if" => Kw::If,
            "else" => Kw::Else,
            "type" => Kw::Type,
            "alias" => Kw::Alias,
            "effect" => Kw::Effect,
            "handle" => Kw::Handle,
            "return" => Kw::Return,
            "resume" => Kw::Resume,
            "trait" => Kw::Trait,
            "impl" => Kw::Impl,
            "where" => Kw::Where,
            "requires" => Kw::Requires,
            "ensures" => Kw::Ensures,
            "decreases" => Kw::Decreases,
            "test" => Kw::Test,
            "assert" => Kw::Assert,
            "use" => Kw::Use,
            "pub" => Kw::Pub,
            "opaque" => Kw::Opaque,
            "with" => Kw::With,
            "not" => Kw::Not,
            "and" => Kw::And,
            "or" => Kw::Or,
            "for" => Kw::For,
            "while" => Kw::While,
            "break" => Kw::Break,
            "continue" => Kw::Continue,
            "var" => Kw::Var,
            "in" => Kw::In,
            "as" => Kw::As,
            "struct" => Kw::Struct,
            "extern" => Kw::Extern,
            _ => return None,
        })
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Kw::Fn => "fn",
            Kw::Let => "let",
            Kw::Match => "match",
            Kw::If => "if",
            Kw::Else => "else",
            Kw::Type => "type",
            Kw::Alias => "alias",
            Kw::Effect => "effect",
            Kw::Handle => "handle",
            Kw::Return => "return",
            Kw::Resume => "resume",
            Kw::Trait => "trait",
            Kw::Impl => "impl",
            Kw::Where => "where",
            Kw::Requires => "requires",
            Kw::Ensures => "ensures",
            Kw::Decreases => "decreases",
            Kw::Test => "test",
            Kw::Assert => "assert",
            Kw::Use => "use",
            Kw::Pub => "pub",
            Kw::Opaque => "opaque",
            Kw::With => "with",
            Kw::Not => "not",
            Kw::And => "and",
            Kw::Or => "or",
            Kw::For => "for",
            Kw::While => "while",
            Kw::Break => "break",
            Kw::Continue => "continue",
            Kw::Var => "var",
            Kw::In => "in",
            Kw::As => "as",
            Kw::Struct => "struct",
            Kw::Extern => "extern",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Tok {
    Lower(String),
    Upper(String),
    Int(i64),
    /// An integer literal too large for `Int` (64 bits): its digits, with
    /// `_` separators removed, kept exactly so a later arbitrary-precision
    /// `from_int` never loses precision. The checker rejects it for now.
    BigInt(String),
    Float(f64),
    Str(String),
    /// A string with at least one `{expr}` interpolation.
    Interp(Vec<InterpTok>),
    Bool(bool),
    Hole(String),
    Kw(Kw),
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Semi,
    Colon,
    ColonColon,
    Dot,
    DotDot,
    Arrow,
    FatArrow,
    Eq,
    EqEq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Plus,
    Minus,
    Star,
    Slash,
    PlusPlus,
    PipeGt,
    Bar,
    Bang,
    At,
    Percent,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    /// `<-` in `with pat <- f(args);`.
    LArrow,
    /// Postfix `?` (a `?name` hole is lexed as [`Tok::Hole`]).
    Question,
    Eof,
}

/// Piece of an interpolated string token: literal text (escapes and `{{`
/// `}}` already decoded) or the byte range of an expression between braces.
#[derive(Clone, Debug, PartialEq)]
pub enum InterpTok {
    Lit(String),
    Expr(Span),
}

impl Tok {
    /// Human description for parse errors.
    pub fn describe(&self) -> String {
        match self {
            Tok::Lower(s) | Tok::Upper(s) => format!("`{}`", s),
            Tok::Int(i) => format!("the number `{}`", i),
            Tok::BigInt(s) => format!("the number `{}`", s),
            Tok::Float(f) => format!("the number `{}`", f),
            Tok::Str(_) | Tok::Interp(_) => "a string".into(),
            Tok::Bool(b) => format!("`{}`", b),
            Tok::Hole(h) => format!("the hole `?{}`", h),
            Tok::Kw(k) => format!("the keyword `{}`", k.as_str()),
            Tok::Eof => "the end of the file".into(),
            other => format!("`{}`", other.punct_str()),
        }
    }

    /// Tokens that can end an operand (`x`, `1`, `)`, `]`, `"s"`, `?`...).
    /// Used to tell postfix `expr?` from a `?hole` and to spot Python
    /// floor division hidden in a `//` comment.
    pub fn ends_value(&self) -> bool {
        matches!(
            self,
            Tok::Lower(_)
                | Tok::Upper(_)
                | Tok::Int(_)
                | Tok::BigInt(_)
                | Tok::Float(_)
                | Tok::Str(_)
                | Tok::Interp(_)
                | Tok::Bool(_)
                | Tok::Hole(_)
                | Tok::RParen
                | Tok::RBracket
                | Tok::Question
        )
    }

    pub fn punct_str(&self) -> &'static str {
        match self {
            Tok::LParen => "(",
            Tok::RParen => ")",
            Tok::LBrace => "{",
            Tok::RBrace => "}",
            Tok::LBracket => "[",
            Tok::RBracket => "]",
            Tok::Comma => ",",
            Tok::Semi => ";",
            Tok::Colon => ":",
            Tok::ColonColon => "::",
            Tok::Dot => ".",
            Tok::DotDot => "..",
            Tok::Arrow => "->",
            Tok::FatArrow => "=>",
            Tok::Eq => "=",
            Tok::EqEq => "==",
            Tok::Ne => "!=",
            Tok::Lt => "<",
            Tok::Le => "<=",
            Tok::Gt => ">",
            Tok::Ge => ">=",
            Tok::Plus => "+",
            Tok::Minus => "-",
            Tok::Star => "*",
            Tok::Slash => "/",
            Tok::PlusPlus => "++",
            Tok::PipeGt => "|>",
            Tok::Bar => "|",
            Tok::Bang => "!",
            Tok::At => "@",
            Tok::Percent => "%",
            Tok::PlusEq => "+=",
            Tok::MinusEq => "-=",
            Tok::StarEq => "*=",
            Tok::SlashEq => "/=",
            Tok::LArrow => "<-",
            Tok::Question => "?",
            _ => "?",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Token {
    pub tok: Tok,
    pub span: Span,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TriviaKind {
    Whitespace,
    LineComment,
    DocComment,
    /// `#!/usr/bin/env ker` on the first line (byte offset 0 only).
    Shebang,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Trivia {
    pub kind: TriviaKind,
    pub span: Span,
}

/// A comment with its full text (including the leading slashes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Comment {
    pub doc: bool,
    pub text: String,
    pub span: Span,
}

#[derive(Clone, Debug, Default)]
pub struct Lexed {
    pub tokens: Vec<Token>,
    pub trivia: Vec<Trivia>,
    pub comments: Vec<Comment>,
    pub diagnostics: Vec<Diagnostic>,
}

pub fn lex(src: &str, source: SourceId) -> Lexed {
    lex_range(src, 0, src.len(), source)
}

/// Lex `src[lo..hi]` with spans that stay absolute offsets into `src`
/// (used for the expressions inside string interpolations). The final
/// `Eof` token sits at `hi`.
pub fn lex_range(src: &str, lo: usize, hi: usize, source: SourceId) -> Lexed {
    let src = &src[..hi];
    let bytes = src.as_bytes();
    let mut out = Lexed::default();
    let mut i = lo;
    let err = |out: &mut Lexed, span: Span, msg: String| {
        out.diagnostics.push(Diagnostic::error("E_LEX", source, span, msg));
    };
    // A shebang line (`#!/usr/bin/env ker`) at byte offset 0 is leading
    // trivia, kept as a comment so the formatter reprints it verbatim.
    if lo == 0 && src.starts_with("#!") {
        while i < bytes.len() && bytes[i] != b'\n' {
            i += 1;
        }
        let text = src[..i].trim_end_matches('\r').to_string();
        out.trivia.push(Trivia { kind: TriviaKind::Shebang, span: Span::new(0, i) });
        out.comments.push(Comment { doc: false, span: Span::new(0, text.len()), text });
    }
    while i < bytes.len() {
        let c = bytes[i];
        let start = i;
        // Whitespace.
        if c.is_ascii_whitespace() {
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            out.trivia.push(Trivia { kind: TriviaKind::Whitespace, span: Span::new(start, i) });
            continue;
        }
        // Comments.
        if c == b'/' && bytes.get(i + 1) == Some(&b'/') {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            let text = src[start..i].trim_end_matches('\r').to_string();
            let doc = text.starts_with("///") && !text.starts_with("////");
            if !doc {
                if let Some(prev) = out.tokens.last() {
                    if prev.tok.ends_value() && !src[prev.span.end..start].contains('\n') && looks_like_floor_div(&text[2..]) {
                        out.diagnostics.push(floor_div_warning(source, Span::new(start, start + text.len()), text[2..].trim()));
                    }
                }
            }
            let kind = if doc { TriviaKind::DocComment } else { TriviaKind::LineComment };
            out.trivia.push(Trivia { kind, span: Span::new(start, i) });
            out.comments.push(Comment { doc, text, span: Span::new(start, start + src[start..i].trim_end_matches('\r').len()) });
            continue;
        }
        // Raw strings: `r"..."` or `r#"..."#` (no escapes, no interpolation).
        if let Some((content_start, end)) = scan_raw_string(bytes, i, false) {
            let (content_end, next) = end.unwrap_or_else(|stop| (stop, stop));
            i = next;
            let span = Span::new(start, i);
            if end.is_err() {
                err(&mut out, span, "This raw string is missing its closing delimiter.".into());
            }
            out.tokens.push(Token { tok: Tok::Str(src[content_start..content_end].to_string()), span });
            continue;
        }
        // Identifiers and keywords.
        if c.is_ascii_alphabetic() || c == b'_' {
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &src[start..i];
            let tok = if !ident_within_limit(word) {
                err(&mut out, Span::new(start, i), name_too_long_message(word.len()));
                let short = &word[..MAX_IDENT_BYTES];
                if c.is_ascii_uppercase() {
                    Tok::Upper(short.to_string())
                } else {
                    Tok::Lower(short.to_string())
                }
            } else if c.is_ascii_uppercase() {
                Tok::Upper(word.to_string())
            } else if word == "true" {
                Tok::Bool(true)
            } else if word == "false" {
                Tok::Bool(false)
            } else if let Some(k) = Kw::from_str(word) {
                Tok::Kw(k)
            } else {
                Tok::Lower(word.to_string())
            };
            out.tokens.push(Token { tok, span: Span::new(start, i) });
            continue;
        }
        // Numbers.
        if c.is_ascii_digit() {
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                i += 1;
            }
            // Right after a `.` a number is a tuple index (`t.0.1` is `t`,
            // `.0`, `.1`), never a float literal.
            let tuple_index = matches!(out.tokens.last(), Some(Token { tok: Tok::Dot, span }) if span.end == start);
            let mut is_float = false;
            if tuple_index {
                // Keep `0` and `.1` apart; no fraction or exponent.
            } else if i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
                is_float = true;
                i += 1;
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                    i += 1;
                }
            }
            if !tuple_index && i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
                let mut j = i + 1;
                if j < bytes.len() && (bytes[j] == b'+' || bytes[j] == b'-') {
                    j += 1;
                }
                if j < bytes.len() && bytes[j].is_ascii_digit() {
                    is_float = true;
                    i = j;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
            }
            let text: String = src[start..i].chars().filter(|c| *c != '_').collect();
            let span = Span::new(start, i);
            if is_float {
                match text.parse::<f64>() {
                    Ok(f) if f.is_finite() => out.tokens.push(Token { tok: Tok::Float(f), span }),
                    Ok(_) => {
                        // `1e999` parses as infinity, which has no literal
                        // syntax: the formatter could never print it back.
                        err(&mut out, span, format!("The float literal `{}` overflows a 64-bit IEEE float (the largest is about 1.7976931348623157e308).", &src[start..i]));
                        out.tokens.push(Token { tok: Tok::Float(0.0), span });
                    }
                    Err(_) => {
                        err(&mut out, span, format!("`{}` is not a valid floating-point number.", &src[start..i]));
                        out.tokens.push(Token { tok: Tok::Float(0.0), span });
                    }
                }
            } else {
                match text.parse::<i64>() {
                    Ok(v) => out.tokens.push(Token { tok: Tok::Int(v), span }),
                    // Too large for 64 bits: keep the exact digits (the
                    // checker decides; arbitrary precision lands later).
                    Err(_) => out.tokens.push(Token { tok: Tok::BigInt(text), span }),
                }
            }
            continue;
        }
        // Strings, possibly interpolated.
        if c == b'"' {
            i += 1;
            let mut value = String::new();
            let mut parts: Vec<InterpTok> = Vec::new();
            let mut closed = false;
            while i < bytes.len() {
                let b = bytes[i];
                if b == b'"' {
                    i += 1;
                    closed = true;
                    break;
                }
                if b == b'\n' {
                    break;
                }
                if b == b'{' && bytes.get(i + 1) == Some(&b'{') {
                    value.push('{');
                    i += 2;
                    continue;
                }
                if b == b'}' && bytes.get(i + 1) == Some(&b'}') {
                    value.push('}');
                    i += 2;
                    continue;
                }
                if b == b'}' {
                    err(&mut out, Span::new(i, i + 1), "A single `}` in a string must be written `}}` (braces mark interpolation, as in `\"sum = {total}\"`).".into());
                    value.push('}');
                    i += 1;
                    continue;
                }
                if b == b'{' {
                    match skip_braced(bytes, i + 1, 0) {
                        Ok(close) => {
                            if src[i + 1..close].trim().is_empty() {
                                err(&mut out, Span::new(i, close + 1), "This interpolation `{}` is empty. Put an expression inside, or write `{{` for a literal brace.".into());
                            } else {
                                if !value.is_empty() {
                                    parts.push(InterpTok::Lit(std::mem::take(&mut value)));
                                }
                                parts.push(InterpTok::Expr(Span::new(i + 1, close)));
                            }
                            i = close + 1;
                        }
                        Err(stop) if stop < bytes.len() && bytes[stop] != b'\n' => {
                            err(
                                &mut out,
                                Span::new(i, stop),
                                format!("Strings are nested inside interpolations more than {} levels deep here. Split the expression with `let`.", MAX_INTERP_NESTING),
                            );
                            // Skip the rest of the line: it cannot be lexed reliably.
                            i = (stop..bytes.len()).find(|&k| bytes[k] == b'\n').unwrap_or(bytes.len());
                            break;
                        }
                        Err(stop) => {
                            err(&mut out, Span::new(i, stop), "This interpolation is missing its closing `}` (write `{{` for a literal brace).".into());
                            i = stop;
                        }
                    }
                    continue;
                }
                if b == b'\\' {
                    let esc = bytes.get(i + 1).copied();
                    let ch = match esc {
                        Some(b'n') => Some('\n'),
                        Some(b't') => Some('\t'),
                        Some(b'r') => Some('\r'),
                        Some(b'\\') => Some('\\'),
                        Some(b'"') => Some('"'),
                        _ => None,
                    };
                    match ch {
                        Some(ch) => {
                            value.push(ch);
                            i += 2;
                        }
                        None => {
                            let end = (i + 2).min(bytes.len());
                            let end = (end..=bytes.len()).find(|e| src.is_char_boundary(*e)).unwrap_or(bytes.len());
                            err(
                                &mut out,
                                Span::new(i, end),
                                format!("`{}` is not a string escape I know. Use one of \\n \\t \\r \\\\ \\\".", &src[i..end]),
                            );
                            i = end;
                        }
                    }
                    continue;
                }
                let ch = src[i..].chars().next().unwrap_or('\u{fffd}');
                value.push(ch);
                i += ch.len_utf8();
            }
            let span = Span::new(start, i);
            if !closed {
                err(&mut out, span, "This string is missing its closing `\"`.".into());
            }
            let tok = if parts.is_empty() {
                Tok::Str(value)
            } else {
                if !value.is_empty() {
                    parts.push(InterpTok::Lit(value));
                }
                Tok::Interp(parts)
            };
            out.tokens.push(Token { tok, span });
            continue;
        }
        // `expr?` (postfix try) right after a value; otherwise a `?name` hole.
        if c == b'?' {
            let after_value = out.tokens.last().map(|t| t.tok.ends_value() && t.span.end == start).unwrap_or(false);
            let names_hole = bytes.get(i + 1).map(|b| b.is_ascii_lowercase() || *b == b'_').unwrap_or(false);
            if after_value || !names_hole {
                i += 1;
                out.tokens.push(Token { tok: Tok::Question, span: Span::new(start, i) });
                continue;
            }
            i += 1;
            let ns = i;
            if i < bytes.len() && (bytes[i].is_ascii_lowercase() || bytes[i] == b'_') {
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
            }
            if ns == i {
                err(&mut out, Span::new(start, i), "A typed hole needs a name, like `?todo`.".into());
                out.tokens.push(Token { tok: Tok::Hole("hole".into()), span: Span::new(start, i) });
            } else {
                let name = &src[ns..i];
                let hole = if !ident_within_limit(name) {
                    err(&mut out, Span::new(start, i), name_too_long_message(name.len()));
                    name[..MAX_IDENT_BYTES].to_string()
                } else {
                    name.to_string()
                };
                out.tokens.push(Token { tok: Tok::Hole(hole), span: Span::new(start, i) });
            }
            continue;
        }
        // Punctuation.
        let two = if i + 1 < bytes.len() && src.is_char_boundary(i + 2) { &src[i..i + 2] } else { "" };
        let (tok, len) = match two {
            "+=" => (Some(Tok::PlusEq), 2),
            "-=" => (Some(Tok::MinusEq), 2),
            "*=" => (Some(Tok::StarEq), 2),
            "/=" => (Some(Tok::SlashEq), 2),
            "<-" => (Some(Tok::LArrow), 2),
            "::" => (Some(Tok::ColonColon), 2),
            ".." => (Some(Tok::DotDot), 2),
            "->" => (Some(Tok::Arrow), 2),
            "=>" => (Some(Tok::FatArrow), 2),
            "==" => (Some(Tok::EqEq), 2),
            "!=" => (Some(Tok::Ne), 2),
            "<=" => (Some(Tok::Le), 2),
            ">=" => (Some(Tok::Ge), 2),
            "++" => (Some(Tok::PlusPlus), 2),
            "|>" => (Some(Tok::PipeGt), 2),
            "||" | "&&" => {
                // v0.1 boolean operators: reported, then read as the keyword
                // so parsing continues with the intended meaning.
                let (kw, word) = if two == "&&" { (Kw::And, "and") } else { (Kw::Or, "or") };
                let span = Span::new(start, i + 2);
                out.diagnostics.push(
                    Diagnostic::error("E_LEX", source, span, format!("Ker uses `and` / `or` / `not` instead of `&&` / `||`. Write `{}` here.", word)).with_repair(format!("use `{}`", word), span, word, "machine-applicable"),
                );
                (Some(Tok::Kw(kw)), 2)
            }
            _ => {
                let t = match c {
                    b'(' => Some(Tok::LParen),
                    b')' => Some(Tok::RParen),
                    b'{' => Some(Tok::LBrace),
                    b'}' => Some(Tok::RBrace),
                    b'[' => Some(Tok::LBracket),
                    b']' => Some(Tok::RBracket),
                    b',' => Some(Tok::Comma),
                    b';' => Some(Tok::Semi),
                    b':' => Some(Tok::Colon),
                    b'.' => Some(Tok::Dot),
                    b'=' => Some(Tok::Eq),
                    b'<' => Some(Tok::Lt),
                    b'>' => Some(Tok::Gt),
                    b'+' => Some(Tok::Plus),
                    b'-' => Some(Tok::Minus),
                    b'*' => Some(Tok::Star),
                    b'/' => Some(Tok::Slash),
                    b'|' => Some(Tok::Bar),
                    b'!' => Some(Tok::Bang),
                    b'@' => Some(Tok::At),
                    b'%' => Some(Tok::Percent),
                    _ => None,
                };
                (t, 1)
            }
        };
        match tok {
            Some(t) => {
                i += len;
                out.tokens.push(Token { tok: t, span: Span::new(start, i) });
            }
            None => {
                let ch = src[i..].chars().next().unwrap_or('?');
                i += ch.len_utf8();
                let hint = if ch == '&' { " Did you mean `and`?" } else { "" };
                err(&mut out, Span::new(start, i), format!("I don't know what to do with the character `{}`.{}", ch, hint));
                out.trivia.push(Trivia { kind: TriviaKind::Whitespace, span: Span::new(start, i) });
            }
        }
    }
    out.tokens.push(Token { tok: Tok::Eof, span: Span::new(src.len(), src.len()) });
    out
}

/// How deeply strings may nest inside interpolations (`"{f("{g("…")}")}"`)
/// before the lexer gives up (it scans them recursively).
pub const MAX_INTERP_NESTING: usize = 64;

/// If `bytes[i..]` starts a raw string literal (`r"..."` or `r#"..."#`) at an
/// identifier boundary (relative to `min_start`), return `Some(Ok(end))` just
/// after its closing delimiter, or `Some(Err(stop))` on a newline or EOF.
pub(crate) fn try_skip_raw_string(bytes: &[u8], i: usize, min_start: usize) -> Option<Result<usize, usize>> {
    if i > min_start && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_') {
        return None;
    }
    let (_, end) = scan_raw_string(bytes, i, true)?;
    Some(end.map(|(_, next)| next))
}

/// The raw string `r"..."` or `r#"..."#` starting at `bytes[i]`, if one
/// does: where its content starts, and either where the content ends and the
/// index after the closing delimiter, or `Err` with where scanning stopped
/// (the end of input, or with `one_line` the first newline).
fn scan_raw_string(bytes: &[u8], i: usize, one_line: bool) -> Option<(usize, Result<(usize, usize), usize>)> {
    if bytes.get(i) != Some(&b'r') {
        return None;
    }
    let mut j = i + 1;
    while bytes.get(j) == Some(&b'#') {
        j += 1;
    }
    if bytes.get(j) != Some(&b'"') {
        return None;
    }
    let hashes = j - (i + 1);
    let content_start = j + 1;
    let mut k = content_start;
    while k < bytes.len() {
        match bytes[k] {
            b'\n' if one_line => return Some((content_start, Err(k))),
            b'"' => {
                let m = bytes[k + 1..].iter().take(hashes).take_while(|&&b| b == b'#').count();
                if m == hashes {
                    return Some((content_start, Ok((k, k + 1 + m))));
                }
                k += 1 + m;
            }
            _ => k += 1,
        }
    }
    Some((content_start, Err(bytes.len())))
}

/// From just after an interpolation's `{`, find its matching `}`, skipping
/// nested braces and nested (possibly raw or interpolated) strings. `Err(pos)`
/// is where scanning stopped: a newline, the end of input, or (anywhere else)
/// nesting deeper than [`MAX_INTERP_NESTING`].
fn skip_braced(bytes: &[u8], mut i: usize, nesting: usize) -> Result<usize, usize> {
    if nesting >= MAX_INTERP_NESTING {
        return Err(i);
    }
    let start = i;
    let mut depth = 1usize;
    while i < bytes.len() {
        match bytes[i] {
            b'\n' => return Err(i),
            b'r' => match try_skip_raw_string(bytes, i, start) {
                Some(res) => i = res?,
                None => i += 1,
            },
            b'"' => i = skip_string(bytes, i, nesting + 1)?,
            b'{' => {
                depth += 1;
                i += 1;
            }
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Ok(i);
                }
                i += 1;
            }
            _ => i += 1,
        }
    }
    Err(i)
}

/// From a string's opening `"`, return the index just after its closing `"`.
pub(crate) fn skip_string(bytes: &[u8], mut i: usize, nesting: usize) -> Result<usize, usize> {
    i += 1;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => return Ok(i + 1),
            b'\n' => return Err(i),
            b'\\' => {
                if bytes.get(i + 1) == Some(&b'\n') {
                    return Err(i + 1);
                }
                i = (i + 2).min(bytes.len());
            }
            b'{' if bytes.get(i + 1) == Some(&b'{') => i += 2,
            b'{' => i = skip_braced(bytes, i + 1, nesting)? + 1,
            _ => i += 1,
        }
    }
    Err(i)
}

pub(crate) fn floor_div_warning(source: SourceId, span: Span, operand: &str) -> Diagnostic {
    Diagnostic::warning(
        "W_PYTHON_FLOOR_DIV",
        source,
        span,
        format!("Ker reads `// {}` after a value as a comment.", operand),
    )
    .with_hint("Use `floor_div(a, b)` for floor division or `int::quot(a, b)` to truncate toward zero. Move an intentional comment to its own line.")
}

/// A literal or compound operand followed by punctuation or end of line.
/// A lone identifier needs lexical scope and numeric types (see inference).
fn looks_like_floor_div(body: &str) -> bool {
    let b = body.trim();
    let bytes = b.as_bytes();
    let Some(&first) = bytes.first() else { return false };
    let mut j;
    if first.is_ascii_digit() {
        j = 1;
        while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_' || bytes[j] == b'.') {
            j += 1;
        }
    } else if first.is_ascii_alphabetic() || first == b'_' {
        j = 1;
        while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_' || bytes[j] == b'.' || bytes[j] == b':') {
            j += 1;
        }
        if bytes.get(j) == Some(&b'(') || bytes.get(j) == Some(&b'[') {
            match balanced_end(bytes, j) {
                Some(e) => j = e,
                None => return false,
            }
        } else if b[j..].trim_start().is_empty() {
            // A lone word (`x // accumulator`) is the common trailing
            // comment now that statements end at a newline; only a number,
            // a parenthesised operand or a call/index looks like `a // b`.
            return false;
        }
    } else if first == b'(' {
        match balanced_end(bytes, 0) {
            Some(e) => j = e,
            None => return false,
        }
    } else {
        return false;
    }
    let rest = b[j..].trim_start();
    rest.is_empty() || rest.starts_with(|c: char| matches!(c, ';' | ')' | ']' | ',' | '+' | '-' | '*' | '/' | '%' | '<' | '>' | '=' | '!' | '|' | '&'))
}

/// Index just after the bracket group opening at `bytes[open]`.
fn balanced_end(bytes: &[u8], open: usize) -> Option<usize> {
    let mut depth = 0i32;
    for (k, &c) in bytes.iter().enumerate().skip(open) {
        match c {
            b'(' | b'[' => depth += 1,
            b')' | b']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(k + 1);
                }
            }
            _ => {}
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lossless_tiling() {
        let src = "/// doc\nfn f(x: Int) -> Int { x |> g(1.5e3) ++ \"a\\n\" } // tail\n?h";
        let l = lex(src, SourceId(0));
        assert!(l.diagnostics.is_empty());
        let mut spans: Vec<Span> = l.tokens.iter().filter(|t| t.tok != Tok::Eof).map(|t| t.span).collect();
        spans.extend(l.trivia.iter().map(|t| t.span));
        spans.sort();
        let mut pos = 0;
        for s in spans {
            assert_eq!(s.start, pos);
            pos = s.end;
        }
        assert_eq!(pos, src.len());
        assert_eq!(l.comments.len(), 2);
        assert!(l.comments[0].doc);
        assert!(l.tokens.iter().any(|t| t.tok == Tok::Float(1500.0)));
        assert!(l.tokens.iter().any(|t| t.tok == Tok::Hole("h".into())));
    }

    fn assert_no_overlong_ident_token(l: &Lexed) {
        for t in &l.tokens {
            match &t.tok {
                Tok::Lower(s) | Tok::Upper(s) | Tok::Hole(s) => {
                    assert!(s.len() <= 255, "token exceeded 255 bytes: {}", s.len());
                }
                _ => {}
            }
        }
    }

    #[test]
    fn name_length_limit_enforced_for_identifiers() {
        assert_eq!(MAX_IDENT_BYTES, 255);
        let ok_cases = [
            ("a".repeat(255), false),
            (format!("A{}", "a".repeat(254)), true),
            (format!("_{}", "a".repeat(254)), false),
            (format!("return{}", "a".repeat(249)), false),
        ];
        for (word, upper) in &ok_cases {
            let l = lex(word, SourceId(0));
            assert!(l.diagnostics.is_empty(), "{:?}", l.diagnostics);
            assert_no_overlong_ident_token(&l);
            let expected = if *upper { Tok::Upper(word.clone()) } else { Tok::Lower(word.clone()) };
            assert_eq!(l.tokens[0].tok, expected);
            assert_eq!(l.tokens[0].span, Span::new(0, 255));
        }

        let bad_cases = [
            ("a".repeat(256), false),
            (format!("A{}", "a".repeat(255)), true),
            (format!("_{}", "a".repeat(255)), false),
            (format!("return{}", "a".repeat(250)), false),
        ];
        for (word, upper) in &bad_cases {
            let l = lex(word, SourceId(0));
            assert_eq!(l.diagnostics.len(), 1, "{:?}", l.diagnostics);
            assert_eq!(l.diagnostics[0].code, "E_LEX");
            assert_eq!(l.diagnostics[0].span, Span::new(0, 256));
            assert_eq!(l.diagnostics[0].message, "This name is 256 bytes long. A name can be at most 255 bytes.");
            assert_no_overlong_ident_token(&l);
            let expected = if *upper { Tok::Upper(word[..255].to_string()) } else { Tok::Lower(word[..255].to_string()) };
            assert_eq!(l.tokens[0].tok, expected);
            assert_eq!(l.tokens[0].span, Span::new(0, 256));
        }

        // Strings, raw strings, line comments and doc comments are not names.
        let long = "a".repeat(300);
        let ignored = format!("\"{long}\"\nr\"{long}\"\nr#\"{long}\"#\n// {long}\n/// {long}\n");
        let l = lex(&ignored, SourceId(0));
        assert!(l.diagnostics.is_empty(), "{:?}", l.diagnostics);
        assert_no_overlong_ident_token(&l);

        // `lex_range` enforces the same limit inside string interpolations.
        let interp = format!("\"{{{}}}\"", "a".repeat(256));
        let outer = lex(&interp, SourceId(0));
        assert!(outer.diagnostics.is_empty());
        let Tok::Interp(parts) = &outer.tokens[0].tok else { panic!("expected interp") };
        let InterpTok::Expr(sp) = parts[0] else { panic!("expected interp expr") };
        let inner = lex_range(&interp, sp.start, sp.end, SourceId(0));
        assert_eq!(inner.diagnostics.len(), 1);
        assert_eq!(inner.diagnostics[0].span, sp);
        assert_eq!(inner.diagnostics[0].message, "This name is 256 bytes long. A name can be at most 255 bytes.");
        assert_no_overlong_ident_token(&inner);
    }

    #[test]
    fn hole_name_length_limit() {
        let ok = format!("?{}", "a".repeat(255));
        let l = lex(&ok, SourceId(0));
        assert!(l.diagnostics.is_empty(), "{:?}", l.diagnostics);
        assert_eq!(l.tokens[0].tok, Tok::Hole("a".repeat(255)));

        let bad = format!("?{}", "a".repeat(256));
        let l = lex(&bad, SourceId(0));
        assert_eq!(l.diagnostics.len(), 1);
        assert_eq!(l.diagnostics[0].code, "E_LEX");
        assert_eq!(l.diagnostics[0].span, Span::new(0, 257));
        assert_eq!(l.diagnostics[0].message, "This name is 256 bytes long. A name can be at most 255 bytes.");
        assert_no_overlong_ident_token(&l);
    }
}
