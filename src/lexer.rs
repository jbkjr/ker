//! Lossless lexer. Every byte of the input is covered by exactly one token
//! or one trivia item (whitespace, `//` comment, `///` doc comment), so the
//! formatter can preserve comments.

use crate::diag::Diagnostic;
use crate::span::{SourceId, Span};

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
    Result,
    Test,
    Prop,
    Assert,
    Use,
    Pub,
    Opaque,
    With,
    Not,
}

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
            "result" => Kw::Result,
            "test" => Kw::Test,
            "prop" => Kw::Prop,
            "assert" => Kw::Assert,
            "use" => Kw::Use,
            "pub" => Kw::Pub,
            "opaque" => Kw::Opaque,
            "with" => Kw::With,
            "not" => Kw::Not,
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
            Kw::Result => "result",
            Kw::Test => "test",
            Kw::Prop => "prop",
            Kw::Assert => "assert",
            Kw::Use => "use",
            Kw::Pub => "pub",
            Kw::Opaque => "opaque",
            Kw::With => "with",
            Kw::Not => "not",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Tok {
    Lower(String),
    Upper(String),
    Int(i64),
    Float(f64),
    Str(String),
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
    OrOr,
    AndAnd,
    Bar,
    Bang,
    At,
    Eof,
}

impl Tok {
    /// Human description for parse errors.
    pub fn describe(&self) -> String {
        match self {
            Tok::Lower(s) | Tok::Upper(s) => format!("`{}`", s),
            Tok::Int(i) => format!("the number `{}`", i),
            Tok::Float(f) => format!("the number `{}`", f),
            Tok::Str(_) => "a string".into(),
            Tok::Bool(b) => format!("`{}`", b),
            Tok::Hole(h) => format!("the hole `?{}`", h),
            Tok::Kw(k) => format!("the keyword `{}`", k.as_str()),
            Tok::Eof => "the end of the file".into(),
            other => format!("`{}`", other.punct_str()),
        }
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
            Tok::OrOr => "||",
            Tok::AndAnd => "&&",
            Tok::Bar => "|",
            Tok::Bang => "!",
            Tok::At => "@",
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
    let bytes = src.as_bytes();
    let mut out = Lexed::default();
    let mut i = 0usize;
    let err = |out: &mut Lexed, span: Span, msg: String| {
        out.diagnostics.push(Diagnostic::error("E_LEX", source, span, msg));
    };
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
            let kind = if doc { TriviaKind::DocComment } else { TriviaKind::LineComment };
            out.trivia.push(Trivia { kind, span: Span::new(start, i) });
            out.comments.push(Comment { doc, text, span: Span::new(start, start + src[start..i].trim_end_matches('\r').len()) });
            continue;
        }
        // Identifiers and keywords.
        if c.is_ascii_alphabetic() || c == b'_' {
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &src[start..i];
            let tok = if c.is_ascii_uppercase() {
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
            let mut is_float = false;
            if i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
                is_float = true;
                i += 1;
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                    i += 1;
                }
            }
            if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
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
                    Err(_) => {
                        err(
                            &mut out,
                            span,
                            format!("The number `{}` does not fit in a 64-bit integer (Int ranges from -9223372036854775808 to 9223372036854775807).", &src[start..i]),
                        );
                        out.tokens.push(Token { tok: Tok::Int(0), span });
                    }
                }
            }
            continue;
        }
        // Strings.
        if c == b'"' {
            i += 1;
            let mut value = String::new();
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
            out.tokens.push(Token { tok: Tok::Str(value), span });
            continue;
        }
        // Holes.
        if c == b'?' {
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
                out.tokens.push(Token { tok: Tok::Hole(src[ns..i].to_string()), span: Span::new(start, i) });
            }
            continue;
        }
        // Punctuation.
        let two = if i + 1 < bytes.len() { &src[i..i + 2] } else { "" };
        let (tok, len) = match two {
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
            "||" => (Some(Tok::OrOr), 2),
            "&&" => (Some(Tok::AndAnd), 2),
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
                let hint = if ch == '&' { " Did you mean `&&`?" } else { "" };
                err(&mut out, Span::new(start, i), format!("I don't know what to do with the character `{}`.{}", ch, hint));
                out.trivia.push(Trivia { kind: TriviaKind::Whitespace, span: Span::new(start, i) });
            }
        }
    }
    out.tokens.push(Token { tok: Tok::Eof, span: Span::new(src.len(), src.len()) });
    out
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
}
