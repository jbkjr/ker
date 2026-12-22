//! `ker.toml` manifests, a strict zero-dependency TOML subset parser, semver
//! versions and requirements, and `ker new` / `ker init` scaffolding.
//!
//! The TOML subset: `[section]` / `[a.b]` headers, `key = value` lines,
//! basic `"..."` and literal `'...'` strings, integers, booleans, arrays
//! (which may span lines) and single-line inline tables. Everything else
//! (floats, dates, multi-line strings, arrays of tables, dotted keys) is
//! rejected with `E_TOML_UNSUPPORTED` and an exact line and column, never
//! silently misread.
//!
//! Manifests are declarative. A field that would run code (`build`,
//! `build-script`, `script`, hooks, compiler flags in `[native]`) is
//! rejected with `E_BUILD_SCRIPT_FORBIDDEN` / `E_NATIVE_EXEC_FORBIDDEN`.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};

use super::{PkgError, PkgResult, EDITION};

// ===========================================================================
// TOML subset
// ===========================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TomlVal {
    Str(String),
    Int(i64),
    Bool(bool),
    Array(Vec<TomlVal>),
    Table(BTreeMap<String, TomlVal>),
}

impl TomlVal {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            TomlVal::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[TomlVal]> {
        match self {
            TomlVal::Array(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_table(&self) -> Option<&BTreeMap<String, TomlVal>> {
        match self {
            TomlVal::Table(t) => Some(t),
            _ => None,
        }
    }

    pub fn type_name(&self) -> &'static str {
        match self {
            TomlVal::Str(_) => "string",
            TomlVal::Int(_) => "integer",
            TomlVal::Bool(_) => "boolean",
            TomlVal::Array(_) => "array",
            TomlVal::Table(_) => "inline table",
        }
    }
}

/// A value with the position of its first character.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TomlEntry {
    pub val: TomlVal,
    pub line: usize,
    pub col: usize,
    /// Position of the key.
    pub key_line: usize,
    pub key_col: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TomlSection {
    /// Header position (0 for the implicit root section).
    pub line: usize,
    pub col: usize,
    pub entries: BTreeMap<String, TomlEntry>,
}

/// A parsed document: sections by dotted name (`""` is the root).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TomlDoc {
    pub file: String,
    pub sections: BTreeMap<String, TomlSection>,
}

impl TomlDoc {
    pub fn section(&self, name: &str) -> Option<&TomlSection> {
        self.sections.get(name)
    }
}

struct TomlParser<'a> {
    file: &'a str,
    chars: Vec<char>,
    pos: usize,
    line: usize,
    col: usize,
}

impl<'a> TomlParser<'a> {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn peek_at(&self, k: usize) -> Option<char> {
        self.chars.get(self.pos + k).copied()
    }

    fn bump(&mut self) -> Option<char> {
        let c = self.chars.get(self.pos).copied()?;
        self.pos += 1;
        if c == '\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(c)
    }

    fn err(&self, code: &'static str, msg: impl Into<String>) -> PkgError {
        PkgError::at(code, self.file, self.line, self.col, msg)
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(' ') | Some('\t')) {
            self.bump();
        }
    }

    fn skip_comment(&mut self) {
        if self.peek() == Some('#') {
            while let Some(c) = self.peek() {
                if c == '\n' {
                    break;
                }
                self.bump();
            }
        }
    }

    /// Optional whitespace and comment, then a newline or end of input.
    fn expect_eol(&mut self) -> PkgResult<()> {
        self.skip_ws();
        self.skip_comment();
        match self.peek() {
            None => Ok(()),
            Some('\n') => {
                self.bump();
                Ok(())
            }
            Some('\r') if self.peek_at(1) == Some('\n') => {
                self.bump();
                self.bump();
                Ok(())
            }
            Some(c) => Err(self.err("E_TOML_SYNTAX", format!("unexpected `{}` after value; expected end of line", c))),
        }
    }

    /// Whitespace, newlines and comments (inside arrays).
    fn skip_ws_nl(&mut self) {
        loop {
            match self.peek() {
                Some(' ') | Some('\t') | Some('\n') | Some('\r') => {
                    self.bump();
                }
                Some('#') => self.skip_comment(),
                _ => return,
            }
        }
    }

    fn parse_key(&mut self) -> PkgResult<String> {
        match self.peek() {
            Some('"') => {
                let s = self.parse_basic_string()?;
                if s.is_empty() {
                    return Err(self.err("E_TOML_SYNTAX", "empty quoted key"));
                }
                Ok(s)
            }
            Some(c) if is_bare_key_char(c) => {
                let mut s = String::new();
                while let Some(c) = self.peek() {
                    if is_bare_key_char(c) {
                        s.push(c);
                        self.bump();
                    } else {
                        break;
                    }
                }
                Ok(s)
            }
            Some(c) => Err(self.err("E_TOML_SYNTAX", format!("expected a key, found `{}`", c))),
            None => Err(self.err("E_TOML_SYNTAX", "expected a key, found end of input")),
        }
    }

    fn parse_basic_string(&mut self) -> PkgResult<String> {
        // Caller guarantees the opening quote.
        if self.peek_at(1) == Some('"') && self.peek_at(2) == Some('"') {
            return Err(self.err("E_TOML_UNSUPPORTED", "multi-line strings (`\"\"\"`) are not supported in Ker manifests"));
        }
        self.bump();
        let mut out = String::new();
        loop {
            let (line, col) = (self.line, self.col);
            match self.bump() {
                None | Some('\n') => return Err(PkgError::at("E_TOML_SYNTAX", self.file, line, col, "unterminated string")),
                Some('"') => return Ok(out),
                Some('\\') => match self.bump() {
                    Some('n') => out.push('\n'),
                    Some('t') => out.push('\t'),
                    Some('r') => out.push('\r'),
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some('u') => {
                        let mut hex = String::new();
                        for _ in 0..4 {
                            match self.bump() {
                                Some(h) if h.is_ascii_hexdigit() => hex.push(h),
                                _ => return Err(PkgError::at("E_TOML_SYNTAX", self.file, line, col, "`\\u` needs four hex digits")),
                            }
                        }
                        let cp = u32::from_str_radix(&hex, 16).unwrap_or(0xFFFF_FFFF);
                        match char::from_u32(cp) {
                            Some(ch) => out.push(ch),
                            None => return Err(PkgError::at("E_TOML_SYNTAX", self.file, line, col, format!("invalid unicode escape \\u{}", hex))),
                        }
                    }
                    Some(other) => return Err(PkgError::at("E_TOML_SYNTAX", self.file, line, col, format!("unsupported escape `\\{}`", other))),
                    None => return Err(PkgError::at("E_TOML_SYNTAX", self.file, line, col, "dangling escape")),
                },
                Some(c) if (c as u32) < 0x20 && c != '\t' => {
                    return Err(PkgError::at("E_TOML_SYNTAX", self.file, line, col, "control character in string"));
                }
                Some(c) => out.push(c),
            }
        }
    }

    fn parse_literal_string(&mut self) -> PkgResult<String> {
        if self.peek_at(1) == Some('\'') && self.peek_at(2) == Some('\'') {
            return Err(self.err("E_TOML_UNSUPPORTED", "multi-line literal strings (`'''`) are not supported in Ker manifests"));
        }
        self.bump();
        let mut out = String::new();
        loop {
            let (line, col) = (self.line, self.col);
            match self.bump() {
                None | Some('\n') => return Err(PkgError::at("E_TOML_SYNTAX", self.file, line, col, "unterminated literal string")),
                Some('\'') => return Ok(out),
                Some(c) => out.push(c),
            }
        }
    }

    fn parse_value(&mut self) -> PkgResult<TomlVal> {
        match self.peek() {
            Some('"') => Ok(TomlVal::Str(self.parse_basic_string()?)),
            Some('\'') => Ok(TomlVal::Str(self.parse_literal_string()?)),
            Some('[') => self.parse_array(),
            Some('{') => self.parse_inline_table(),
            Some(c) if c == '-' || c == '+' || c.is_ascii_digit() => self.parse_number(),
            Some(c) if c.is_ascii_alphabetic() => {
                let (line, col) = (self.line, self.col);
                let mut word = String::new();
                while let Some(c) = self.peek() {
                    if c.is_ascii_alphanumeric() || c == '_' {
                        word.push(c);
                        self.bump();
                    } else {
                        break;
                    }
                }
                match word.as_str() {
                    "true" => Ok(TomlVal::Bool(true)),
                    "false" => Ok(TomlVal::Bool(false)),
                    "inf" | "nan" => Err(PkgError::at("E_TOML_UNSUPPORTED", self.file, line, col, "floats are not supported in Ker manifests")),
                    _ => Err(PkgError::at("E_TOML_SYNTAX", self.file, line, col, format!("unexpected bare word `{}` (strings must be quoted)", word))),
                }
            }
            Some(c) => Err(self.err("E_TOML_SYNTAX", format!("expected a value, found `{}`", c))),
            None => Err(self.err("E_TOML_SYNTAX", "expected a value, found end of input")),
        }
    }

    fn parse_number(&mut self) -> PkgResult<TomlVal> {
        let (line, col) = (self.line, self.col);
        let mut text = String::new();
        while let Some(c) = self.peek() {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '+' | '_' | '.' | ':') {
                text.push(c);
                self.bump();
            } else {
                break;
            }
        }
        if text.contains('.') || text.contains('e') || text.contains('E') {
            return Err(PkgError::at("E_TOML_UNSUPPORTED", self.file, line, col, format!("floats are not supported in Ker manifests (`{}`)", text)));
        }
        if text.contains(':') || text.matches('-').count() > 1 {
            return Err(PkgError::at("E_TOML_UNSUPPORTED", self.file, line, col, format!("dates and times are not supported in Ker manifests (`{}`)", text)));
        }
        let digits = text.trim_start_matches(['+', '-']);
        let bad_underscores = digits.starts_with('_') || digits.ends_with('_') || digits.contains("__");
        if digits.is_empty() || bad_underscores || !digits.chars().all(|c| c.is_ascii_digit() || c == '_') {
            return Err(PkgError::at("E_TOML_SYNTAX", self.file, line, col, format!("invalid integer `{}`", text)));
        }
        let clean: String = text.chars().filter(|c| *c != '_').collect();
        if clean.len() > 1 && clean.trim_start_matches(['+', '-']).starts_with('0') && clean.trim_start_matches(['+', '-']).len() > 1 {
            return Err(PkgError::at("E_TOML_SYNTAX", self.file, line, col, format!("leading zeros are not allowed (`{}`)", text)));
        }
        clean
            .parse::<i64>()
            .map(TomlVal::Int)
            .map_err(|_| PkgError::at("E_TOML_SYNTAX", self.file, line, col, format!("integer out of range `{}`", text)))
    }

    fn parse_array(&mut self) -> PkgResult<TomlVal> {
        self.bump();
        let mut items = Vec::new();
        loop {
            self.skip_ws_nl();
            match self.peek() {
                Some(']') => {
                    self.bump();
                    return Ok(TomlVal::Array(items));
                }
                None => return Err(self.err("E_TOML_SYNTAX", "unterminated array")),
                _ => {}
            }
            items.push(self.parse_value()?);
            self.skip_ws_nl();
            match self.peek() {
                Some(',') => {
                    self.bump();
                }
                Some(']') => {
                    self.bump();
                    return Ok(TomlVal::Array(items));
                }
                Some(c) => return Err(self.err("E_TOML_SYNTAX", format!("expected `,` or `]` in array, found `{}`", c))),
                None => return Err(self.err("E_TOML_SYNTAX", "unterminated array")),
            }
        }
    }

    fn parse_inline_table(&mut self) -> PkgResult<TomlVal> {
        self.bump();
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some('}') {
            self.bump();
            return Ok(TomlVal::Table(map));
        }
        loop {
            self.skip_ws();
            let (kl, kc) = (self.line, self.col);
            let key = self.parse_key()?;
            self.skip_ws();
            if self.peek() == Some('.') {
                return Err(self.err("E_TOML_UNSUPPORTED", "dotted keys are not supported in Ker manifests"));
            }
            if self.bump() != Some('=') {
                return Err(PkgError::at("E_TOML_SYNTAX", self.file, kl, kc, format!("expected `=` after key `{}`", key)));
            }
            self.skip_ws();
            if matches!(self.peek(), Some('\n') | None) {
                return Err(self.err("E_TOML_SYNTAX", "inline tables must stay on one line"));
            }
            let val = self.parse_value()?;
            if map.insert(key.clone(), val).is_some() {
                return Err(PkgError::at("E_TOML_DUPLICATE_KEY", self.file, kl, kc, format!("duplicate key `{}` in inline table", key)));
            }
            self.skip_ws();
            match self.bump() {
                Some(',') => {
                    self.skip_ws();
                    if self.peek() == Some('}') {
                        return Err(self.err("E_TOML_SYNTAX", "trailing comma in inline table"));
                    }
                }
                Some('}') => return Ok(TomlVal::Table(map)),
                Some('\n') | None => return Err(self.err("E_TOML_SYNTAX", "inline tables must stay on one line")),
                Some(c) => return Err(self.err("E_TOML_SYNTAX", format!("expected `,` or `}}` in inline table, found `{}`", c))),
            }
        }
    }

    fn parse_doc(mut self) -> PkgResult<TomlDoc> {
        let mut doc = TomlDoc { file: self.file.to_string(), sections: BTreeMap::new() };
        doc.sections.insert(String::new(), TomlSection::default());
        let mut current = String::new();
        loop {
            self.skip_ws_nl();
            let Some(c) = self.peek() else { break };
            let (line, col) = (self.line, self.col);
            if c == '[' {
                if self.peek_at(1) == Some('[') {
                    return Err(self.err("E_TOML_UNSUPPORTED", "arrays of tables (`[[...]]`) are not supported in Ker manifests"));
                }
                self.bump();
                self.skip_ws();
                let mut parts = vec![self.parse_key()?];
                loop {
                    self.skip_ws();
                    match self.peek() {
                        Some('.') => {
                            self.bump();
                            self.skip_ws();
                            parts.push(self.parse_key()?);
                        }
                        Some(']') => {
                            self.bump();
                            break;
                        }
                        Some(c) => return Err(self.err("E_TOML_SYNTAX", format!("expected `]` to close the section header, found `{}`", c))),
                        None => return Err(self.err("E_TOML_SYNTAX", "unterminated section header")),
                    }
                }
                self.expect_eol()?;
                let name = parts.join(".");
                if doc.sections.contains_key(&name) {
                    return Err(PkgError::at("E_TOML_DUPLICATE_SECTION", self.file, line, col, format!("section `[{}]` appears twice", name)));
                }
                doc.sections.insert(name.clone(), TomlSection { line, col, entries: BTreeMap::new() });
                current = name;
            } else {
                let key = self.parse_key()?;
                self.skip_ws();
                if self.peek() == Some('.') {
                    return Err(self.err("E_TOML_UNSUPPORTED", "dotted keys are not supported in Ker manifests; use a [section] header"));
                }
                if self.peek() != Some('=') {
                    return Err(self.err("E_TOML_SYNTAX", format!("expected `=` after key `{}`", key)));
                }
                self.bump();
                self.skip_ws();
                let (vl, vc) = (self.line, self.col);
                let val = self.parse_value()?;
                self.expect_eol()?;
                let sec = doc.sections.get_mut(&current).expect("current section exists");
                if sec.entries.contains_key(&key) {
                    return Err(PkgError::at("E_TOML_DUPLICATE_KEY", self.file, line, col, format!("duplicate key `{}`", key)));
                }
                sec.entries.insert(key, TomlEntry { val, line: vl, col: vc, key_line: line, key_col: col });
            }
        }
        Ok(doc)
    }
}

fn is_bare_key_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_' || c == '-'
}

/// Parse a document in the Ker TOML subset.
pub fn parse_toml(file: &str, input: &str) -> PkgResult<TomlDoc> {
    let p = TomlParser { file, chars: input.chars().collect(), pos: 0, line: 1, col: 1 };
    p.parse_doc()
}

/// Quote a string for the TOML subset.
pub fn toml_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

pub fn toml_str_array(items: &[String]) -> String {
    let parts: Vec<String> = items.iter().map(|s| toml_quote(s)).collect();
    format!("[{}]", parts.join(", "))
}

/// Read a string field, with a typed error at the value's position.
pub(crate) fn want_str<'d>(doc: &TomlDoc, e: &'d TomlEntry, what: &str) -> PkgResult<&'d str> {
    e.val
        .as_str()
        .ok_or_else(|| PkgError::at("E_TOML_TYPE", &doc.file, e.line, e.col, format!("`{}` must be a string, found {}", what, e.val.type_name())))
}

pub(crate) fn want_str_array(doc: &TomlDoc, e: &TomlEntry, what: &str) -> PkgResult<Vec<String>> {
    let arr = e
        .val
        .as_array()
        .ok_or_else(|| PkgError::at("E_TOML_TYPE", &doc.file, e.line, e.col, format!("`{}` must be an array of strings, found {}", what, e.val.type_name())))?;
    arr.iter()
        .map(|v| {
            v.as_str()
                .map(str::to_string)
                .ok_or_else(|| PkgError::at("E_TOML_TYPE", &doc.file, e.line, e.col, format!("`{}` must contain only strings, found {}", what, v.type_name())))
        })
        .collect()
}

// ===========================================================================
// Semver
// ===========================================================================

/// A semantic version `MAJOR.MINOR.PATCH[-pre][+build]` (semver 2.0.0).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Semver {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
    pub pre: Vec<String>,
    pub build: Option<String>,
}

impl Semver {
    pub fn new(major: u64, minor: u64, patch: u64) -> Semver {
        Semver { major, minor, patch, pre: Vec::new(), build: None }
    }

    pub fn parse(s: &str) -> Result<Semver, String> {
        let (rest, build) = match s.split_once('+') {
            Some((r, b)) => {
                if b.is_empty() || !b.split('.').all(|id| !id.is_empty() && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-')) {
                    return Err(format!("invalid build metadata in `{}`", s));
                }
                (r, Some(b.to_string()))
            }
            None => (s, None),
        };
        let (core, pre) = match rest.split_once('-') {
            Some((c, p)) => {
                let ids: Vec<String> = p.split('.').map(str::to_string).collect();
                for id in &ids {
                    if id.is_empty() || !id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-') {
                        return Err(format!("invalid pre-release identifier in `{}`", s));
                    }
                    if id.chars().all(|c| c.is_ascii_digit()) && id.len() > 1 && id.starts_with('0') {
                        return Err(format!("numeric pre-release identifier with a leading zero in `{}`", s));
                    }
                }
                (c, ids)
            }
            None => (rest, Vec::new()),
        };
        let nums: Vec<&str> = core.split('.').collect();
        if nums.len() != 3 {
            return Err(format!("`{}` is not MAJOR.MINOR.PATCH", s));
        }
        let mut out = [0u64; 3];
        for (i, n) in nums.iter().enumerate() {
            if n.is_empty() || !n.chars().all(|c| c.is_ascii_digit()) || (n.len() > 1 && n.starts_with('0')) {
                return Err(format!("invalid version number `{}` in `{}`", n, s));
            }
            out[i] = n.parse().map_err(|_| format!("version number `{}` out of range", n))?;
        }
        Ok(Semver { major: out[0], minor: out[1], patch: out[2], pre, build })
    }
    /// Semver 2.0.0 precedence order, ignoring build metadata.
    pub fn cmp_precedence(&self, other: &Semver) -> Ordering {
        (self.major, self.minor, self.patch)
            .cmp(&(other.major, other.minor, other.patch))
            .then_with(|| match (self.pre.is_empty(), other.pre.is_empty()) {
                (true, true) => Ordering::Equal,
                (true, false) => Ordering::Greater,
                (false, true) => Ordering::Less,
                (false, false) => {
                    for (a, b) in self.pre.iter().zip(&other.pre) {
                        let ord = match (a.parse::<u64>(), b.parse::<u64>()) {
                            (Ok(x), Ok(y)) => x.cmp(&y),
                            (Ok(_), Err(_)) => Ordering::Less,
                            (Err(_), Ok(_)) => Ordering::Greater,
                            (Err(_), Err(_)) => a.cmp(b),
                        };
                        if ord != Ordering::Equal {
                            return ord;
                        }
                    }
                    self.pre.len().cmp(&other.pre.len())
                }
            })
    }
}

impl fmt::Display for Semver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)?;
        if !self.pre.is_empty() {
            write!(f, "-{}", self.pre.join("."))?;
        }
        if let Some(b) = &self.build {
            write!(f, "+{}", b)?;
        }
        Ok(())
    }
}

impl PartialOrd for Semver {
    fn partial_cmp(&self, other: &Semver) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Semver {
    /// Semver precedence; build metadata breaks ties only so the order is total.
    fn cmp(&self, other: &Semver) -> Ordering {
        self.cmp_precedence(other).then_with(|| self.build.cmp(&other.build))
    }
}

/// A version requirement: `=1.2.3`, `^1.2.3` (also bare `1.2.3`), `~1.2.3`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VersionReq {
    Exact(Semver),
    Caret(Semver),
    Tilde(Semver),
}

impl VersionReq {
    pub fn parse(s: &str) -> Result<VersionReq, String> {
        let s = s.trim();
        if let Some(v) = s.strip_prefix('=') {
            Ok(VersionReq::Exact(Semver::parse(v.trim())?))
        } else if let Some(v) = s.strip_prefix('^') {
            Ok(VersionReq::Caret(Semver::parse(v.trim())?))
        } else if let Some(v) = s.strip_prefix('~') {
            Ok(VersionReq::Tilde(Semver::parse(v.trim())?))
        } else {
            Ok(VersionReq::Caret(Semver::parse(s)?))
        }
    }

    pub fn matches(&self, v: &Semver) -> bool {
        match self {
            VersionReq::Exact(want) => v.cmp_precedence(want) == Ordering::Equal,
            VersionReq::Caret(min) | VersionReq::Tilde(min) => {
                // Pre-releases only match a requirement naming the same core version.
                if !v.pre.is_empty() && (v.major, v.minor, v.patch) != (min.major, min.minor, min.patch) {
                    return false;
                }
                if v.cmp_precedence(min) == Ordering::Less {
                    return false;
                }
                match self {
                    VersionReq::Tilde(_) => v.major == min.major && v.minor == min.minor,
                    _ if min.major > 0 => v.major == min.major,
                    _ if min.minor > 0 => v.major == 0 && v.minor == min.minor,
                    _ => v.major == 0 && v.minor == 0 && v.patch == min.patch,
                }
            }
        }
    }
}

impl fmt::Display for VersionReq {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VersionReq::Exact(v) => write!(f, "={}", v),
            VersionReq::Caret(v) => write!(f, "^{}", v),
            VersionReq::Tilde(v) => write!(f, "~{}", v),
        }
    }
}

// ===========================================================================
// ker.toml
// ===========================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GitRef {
    Rev(String),
    Tag(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DepSource {
    /// A directory relative to the declaring package.
    Path(String),
    /// A pinned git revision or tag. Ker never fetches: the checkout must
    /// already be vendored in the git cache (see [`crate::pkg::lock`]).
    Git { url: String, reference: GitRef },
    /// A local directory mirror laid out as `<registry>/<name>/<version>/`.
    Registry { registry: String, req: VersionReq },
}

#[derive(Clone, Debug, Eq)]
pub struct Dependency {
    pub name: String,
    pub source: DepSource,
    /// Where it was declared (diagnostics only; not part of equality).
    pub line: usize,
}

impl PartialEq for Dependency {
    fn eq(&self, other: &Dependency) -> bool {
        self.name == other.name && self.source == other.source
    }
}

/// The `pkg-config` package names a `[native]` table declares, in
/// declaration order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PkgConfigNames(pub Vec<String>);

impl PkgConfigNames {
    /// The name when exactly one is declared (the v0.4 single-value
    /// `pkg-config = "name"` form); `None` for none or several. Iterate (the
    /// type derefs to `[String]`) to see every name.
    pub fn as_deref(&self) -> Option<&str> {
        match self.0.as_slice() {
            [one] => Some(one.as_str()),
            _ => None,
        }
    }
}

impl std::ops::Deref for PkgConfigNames {
    type Target = [String];
    fn deref(&self) -> &[String] {
        &self.0
    }
}

/// Platform-specific `[native.<os>]` subtable (v1.2: `[native.macos]` or
/// `[native.linux]`). `frameworks` and `homebrew` are only valid in
/// `[native.macos]` (enforced by the manifest parser and linker).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NativePlatformSpec {
    pub c_sources: Vec<String>,
    pub include_dirs: Vec<String>,
    pub headers: Vec<String>,
    pub libs: Vec<String>,
    pub pkg_config: PkgConfigNames,
    /// macOS-only: frameworks linked as `"-framework"`, `"<Name>"`.
    pub frameworks: Vec<String>,
    /// macOS-only: Homebrew formula names resolved under fixed prefixes
    /// `/opt/homebrew/opt/<name>` then `/usr/local/opt/<name>` (zero subprocesses).
    pub homebrew: Vec<String>,
}

impl NativePlatformSpec {
    pub fn is_empty(&self) -> bool {
        self.c_sources.is_empty()
            && self.include_dirs.is_empty()
            && self.headers.is_empty()
            && self.libs.is_empty()
            && self.pkg_config.is_empty()
            && self.frameworks.is_empty()
            && self.homebrew.is_empty()
    }
}

/// Declarative C library packaging (`[native]`). Strings only: nothing in
/// the table is executed, and every value is validated when the manifest is
/// parsed.
///
/// * `c_sources`, `include_dirs` and `headers` are relative paths inside the
///   package root: absolute paths, `..` and the build output directories
///   are `E_NATIVE_PATH_ESCAPE`, any other malformed path `E_NATIVE_INVALID`.
///   That they exist as regular files (directories) with no symlink on the
///   way is checked against the file system when the package is hashed and
///   built ([`crate::pkg::hash::resolve_native_path`], `E_TREE_SYMLINK`).
/// * `libs` and `pkg_config` are plain names (`[A-Za-z0-9_.+-]+`, never
///   starting with `-` or `.`), never flags: `E_NATIVE_INVALID_LIB`. The v0.4
///   single-value spellings (`lib = "..."`, `header = "..."`) keep the v0.4
///   code `E_NATIVE_INVALID`.
/// * v1.2 platform subtables `[native.macos]` and `[native.linux]` carry
///   OS-specific inputs (`[native.macos]` also allows `frameworks` and
///   `homebrew`).
///
/// A package whose `[native]` table or any OS subtable declares anything
/// requires the `NativeFFI` capability, which every consumer must grant in
/// `ker.caps`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NativeSpec {
    /// C translation units compiled into content-addressed objects.
    pub c_sources: Vec<String>,
    /// Directories passed to the C compiler as `-I<package>/<dir>`.
    pub include_dirs: Vec<String>,
    pub headers: Vec<String>,
    /// Libraries linked as `-l<name>`.
    pub libs: Vec<String>,
    pub pkg_config: PkgConfigNames,
    /// Optional `[native.macos]` subtable.
    pub macos: NativePlatformSpec,
    /// Optional `[native.linux]` subtable.
    pub linux: NativePlatformSpec,
}

impl NativeSpec {
    /// Declares nothing (neither base `[native]` nor any OS subtable has entries).
    pub fn is_empty(&self) -> bool {
        self.c_sources.is_empty()
            && self.include_dirs.is_empty()
            && self.headers.is_empty()
            && self.libs.is_empty()
            && self.pkg_config.is_empty()
            && self.macos.is_empty()
            && self.linux.is_empty()
    }

    /// Does the package wrap C code or link a C library on ANY platform (and so
    /// require the `NativeFFI` capability on every host)?
    pub fn requires_native_ffi(&self) -> bool {
        !self.is_empty()
    }

    /// Merge base `[native]` with the subtable for `os` (`"macos"` or `"linux"`).
    pub fn for_os(&self, os: &str) -> NativePlatformSpec {
        let mut out = NativePlatformSpec {
            c_sources: self.c_sources.clone(),
            include_dirs: self.include_dirs.clone(),
            headers: self.headers.clone(),
            libs: self.libs.clone(),
            pkg_config: self.pkg_config.clone(),
            frameworks: Vec::new(),
            homebrew: Vec::new(),
        };
        let plat = match os {
            "macos" => Some(&self.macos),
            "linux" => Some(&self.linux),
            _ => None,
        };
        if let Some(p) = plat {
            extend_unique(&mut out.c_sources, p.c_sources.clone());
            extend_unique(&mut out.include_dirs, p.include_dirs.clone());
            extend_unique(&mut out.headers, p.headers.clone());
            extend_unique(&mut out.libs, p.libs.clone());
            extend_unique(&mut out.pkg_config.0, p.pkg_config.0.clone());
            if os == "macos" {
                extend_unique(&mut out.frameworks, p.frameworks.clone());
                extend_unique(&mut out.homebrew, p.homebrew.clone());
            }
        }
        out
    }

    /// Merge base `[native]` with the current host OS subtable for compilation
    /// and linking.
    pub fn for_host(&self) -> NativePlatformSpec {
        if cfg!(target_os = "macos") {
            self.for_os("macos")
        } else if cfg!(target_os = "linux") {
            self.for_os("linux")
        } else {
            self.for_os("")
        }
    }
}

/// v0.8 `[numerical] backend`: the CPU library the package's fast tensor
/// contractions (`@`, `bmm`, `dot`, ...) run on. `reference` (the default)
/// is the portable loop the evaluator also runs (bit-identical results);
/// `accelerate` (Apple Accelerate, macOS) and `openblas` call CBLAS, whose
/// summation order may differ. Strict sums and `@exact` code never use it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum NumericalBackend {
    #[default]
    Reference,
    Accelerate,
    OpenBlas,
}

impl NumericalBackend {
    pub const ALL: [NumericalBackend; 3] = [NumericalBackend::Reference, NumericalBackend::Accelerate, NumericalBackend::OpenBlas];

    pub fn as_str(self) -> &'static str {
        match self {
            NumericalBackend::Reference => "reference",
            NumericalBackend::Accelerate => "accelerate",
            NumericalBackend::OpenBlas => "openblas",
        }
    }

    pub fn parse(s: &str) -> Option<NumericalBackend> {
        NumericalBackend::ALL.into_iter().find(|b| b.as_str() == s)
    }

    /// The C compiler flags the runtime and generated code need (the
    /// runtime's CBLAS dispatch is compiled in only with them).
    pub fn cflags(self) -> Vec<String> {
        match self {
            NumericalBackend::Reference => vec![],
            NumericalBackend::Accelerate if cfg!(target_os = "macos") => vec!["-DKT_USE_ACCELERATE".into()],
            NumericalBackend::Accelerate => vec![],
            NumericalBackend::OpenBlas => vec!["-DKT_USE_OPENBLAS".into()],
        }
    }

    /// The linker arguments the backend's library needs.
    pub fn link_args(self) -> Vec<String> {
        match self {
            NumericalBackend::Reference => vec![],
            NumericalBackend::Accelerate if cfg!(target_os = "macos") => vec!["-framework".into(), "Accelerate".into()],
            NumericalBackend::Accelerate => vec![],
            NumericalBackend::OpenBlas => vec!["-lopenblas".into()],
        }
    }
}

fn parse_numerical(doc: &TomlDoc) -> PkgResult<NumericalBackend> {
    let Some(sec) = doc.section("numerical") else { return Ok(NumericalBackend::Reference) };
    let mut backend = NumericalBackend::Reference;
    for (key, e) in &sec.entries {
        if key != "backend" {
            return Err(unknown_key(doc, e, "numerical", key));
        }
        let v = want_str(doc, e, key)?;
        backend = NumericalBackend::parse(v).ok_or_else(|| {
            PkgError::at("E_MANIFEST_NUMERICAL", &doc.file, e.line, e.col, format!("[numerical].backend `{}` is not one of \"reference\", \"accelerate\", \"openblas\"", v))
        })?;
    }
    Ok(backend)
}

/// What a `[native]` path names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativePathKind {
    /// A `.c` translation unit.
    CSource,
    /// A `.h` header.
    Header,
    /// An include directory.
    IncludeDir,
}

impl NativePathKind {
    pub fn key(self) -> &'static str {
        match self {
            NativePathKind::CSource => "c_sources",
            NativePathKind::Header => "headers",
            NativePathKind::IncludeDir => "include_dirs",
        }
    }
}

/// Check a `[native]` path's shape (no file-system access): `Err((code,
/// reason))` for an absolute path, `..`, a build output directory
/// (`E_NATIVE_PATH_ESCAPE`) or a malformed, hidden or wrongly suffixed path
/// (`E_NATIVE_INVALID`).
pub fn check_native_path(p: &str, kind: NativePathKind) -> Result<(), (&'static str, String)> {
    if p.is_empty() {
        return Err(("E_NATIVE_INVALID", "an empty path".into()));
    }
    if p.starts_with('/') || p.contains('\\') {
        return Err(("E_NATIVE_PATH_ESCAPE", format!("`{}` is absolute; [native] paths are relative to the package root", p)));
    }
    let parts: Vec<&str> = p.split('/').collect();
    if parts.iter().any(|s| *s == "..") {
        return Err(("E_NATIVE_PATH_ESCAPE", format!("`{}` climbs out of the package root with `..`", p)));
    }
    if parts.first().is_some_and(|first| super::lock::is_skipped_root_dir(first)) {
        return Err(("E_NATIVE_PATH_ESCAPE", format!("`{}` is inside the build output directory, not the package's content", p)));
    }
    let charset_ok = p.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '+' | '-' | '/'));
    if !charset_ok {
        return Err(("E_NATIVE_INVALID", format!("`{}` is not a plain relative path (letters, digits, `_ . + - /` only)", p)));
    }
    if let Some(bad) = parts.iter().find(|s| s.is_empty() || s.starts_with('.') || s.starts_with('-')) {
        return Err(("E_NATIVE_INVALID", format!("`{}` has an empty, hidden or dash-leading component `{}`", p, bad)));
    }
    let suffix_ok = match kind {
        NativePathKind::CSource => p.ends_with(".c"),
        NativePathKind::Header => p.ends_with(".h"),
        NativePathKind::IncludeDir => true,
    };
    if !suffix_ok {
        let want = if kind == NativePathKind::CSource { ".c" } else { ".h" };
        return Err(("E_NATIVE_INVALID", format!("`{}` in `{}` must end in `{}`", p, kind.key(), want)));
    }
    Ok(())
}

/// Is `name` a plain library or `pkg-config` package name: non-empty,
/// `[A-Za-z0-9_.+-]` only, at most 128 bytes, and not starting with `-` or
/// `.` (so it can never be read as a compiler or linker flag)?
pub fn valid_native_lib_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && !name.starts_with('-')
        && !name.starts_with('.')
        && name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '+' | '-'))
}

/// Is `name` a valid macOS framework identifier (`^[A-Za-z][A-Za-z0-9_]*$`,
/// at most 128 bytes)? Emitted only as two separate argv entries `"-framework"`,
/// `"<Name>"` on macOS.
pub fn valid_macos_framework_name(name: &str) -> bool {
    let mut cs = name.chars();
    !name.is_empty()
        && name.len() <= 128
        && matches!(cs.next(), Some(c) if c.is_ascii_alphabetic())
        && cs.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Is `name` a valid Homebrew formula name (`^[A-Za-z0-9_.@+-]+$`, never
/// containing `/` or `..`, never starting with `-` or `.`, at most 128 bytes)?
pub fn valid_homebrew_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && !name.starts_with('-')
        && !name.starts_with('.')
        && !name.contains('/')
        && !name.contains("..")
        && name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '@' | '+' | '-'))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Manifest {
    pub name: String,
    pub version: Semver,
    pub edition: String,
    pub description: Option<String>,
    pub license: Option<String>,
    pub authors: Vec<String>,
    pub dependencies: BTreeMap<String, Dependency>,
    pub dev_dependencies: BTreeMap<String, Dependency>,
    pub native: Option<NativeSpec>,
    /// v0.8 `[numerical] backend` (default `reference`).
    pub numerical: NumericalBackend,
}

pub const MANIFEST_FILE: &str = "ker.toml";

/// Keys whose presence would mean build-time code execution.
const BUILD_EXEC_KEYS: &[&str] = &[
    "build",
    "build-script",
    "build_script",
    "build-dependencies",
    "build_dependencies",
    "script",
    "scripts",
    "pre-build",
    "post-build",
    "prebuild",
    "postbuild",
    "hooks",
    "install",
    "postinstall",
    "proc-macro",
    "plugin",
];

/// `[native]` keys that would hand arbitrary flags or commands to a tool.
const NATIVE_EXEC_KEYS: &[&str] = &[
    "cflags",
    "ldflags",
    "flags",
    "command",
    "commands",
    "script",
    "run",
    "exec",
    "build",
    "cc",
    "linker",
    "link_args",
    "link-args",
    "compile_args",
    "compile-args",
    "defines",
    "plugin",
    "plugins",
];

/// Is `name` a valid package name (also a valid Ker module name, and not
/// `std`, one of its sub-modules or a keyword-like reserved name)?
pub fn valid_package_name(name: &str) -> bool {
    valid_module_segment(name) && !is_reserved_package_name(name)
}

/// Lowercase identifier shape shared by package names and module segments.
pub fn valid_module_segment(name: &str) -> bool {
    let mut cs = name.chars();
    matches!(cs.next(), Some(c) if c.is_ascii_lowercase()) && name.len() <= 64 && cs.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

/// Names a package may not take: they would shadow the standard library.
pub fn is_reserved_package_name(name: &str) -> bool {
    name == crate::resolve::STD_MODULE || name == crate::resolve::STD_PRIVATE_SUB || crate::resolve::STD_SUBS.contains(&name) || is_keyword_package_name(name)
}

/// Ker keywords (and the literal and declaration words a module path cannot
/// spell) may not name a package: `use fn` or `match::x` would not parse.
pub fn is_keyword_package_name(name: &str) -> bool {
    const EXTRA: &[&str] = &["true", "false", "itest", "law", "spec", "mod", "total", "cap", "prop"];
    crate::lexer::Kw::from_str(name).is_some() || EXTRA.contains(&name)
}

fn build_exec_error(doc: &TomlDoc, line: usize, col: usize, what: &str) -> PkgError {
    PkgError::at(
        "E_BUILD_SCRIPT_FORBIDDEN",
        &doc.file,
        line,
        col,
        format!("`{}` would run code at build time; Ker packages are declarative and never execute build scripts", what),
    )
}

fn unknown_key(doc: &TomlDoc, e: &TomlEntry, section: &str, key: &str) -> PkgError {
    PkgError::at("E_MANIFEST_UNKNOWN_KEY", &doc.file, e.key_line, e.key_col, format!("unknown key `{}` in [{}]", key, section))
}

fn parse_deps(doc: &TomlDoc, section: &str) -> PkgResult<BTreeMap<String, Dependency>> {
    let mut out = BTreeMap::new();
    let Some(sec) = doc.section(section) else { return Ok(out) };
    for (name, e) in &sec.entries {
        if !valid_package_name(name) {
            return Err(PkgError::at("E_MANIFEST_INVALID_NAME", &doc.file, e.key_line, e.key_col, format!("invalid dependency name `{}` (use lowercase letters, digits and `_`)", name)));
        }
        let tbl = e.val.as_table().ok_or_else(|| {
            PkgError::at(
                "E_MANIFEST_DEP_SOURCE",
                &doc.file,
                e.line,
                e.col,
                format!("dependency `{}` must be an inline table naming its source: {{ path = ... }}, {{ git = ..., rev = ... }} or {{ registry = ..., version = ... }}", name),
            )
        })?;
        for k in tbl.keys() {
            if BUILD_EXEC_KEYS.contains(&k.as_str()) {
                return Err(build_exec_error(doc, e.line, e.col, &format!("{}.{}", name, k)));
            }
            if !matches!(k.as_str(), "path" | "git" | "rev" | "tag" | "registry" | "version") {
                return Err(PkgError::at("E_MANIFEST_UNKNOWN_KEY", &doc.file, e.line, e.col, format!("unknown key `{}` in dependency `{}`", k, name)));
            }
        }
        let get = |k: &str| -> PkgResult<Option<String>> {
            match tbl.get(k) {
                None => Ok(None),
                Some(TomlVal::Str(s)) => Ok(Some(s.clone())),
                Some(v) => Err(PkgError::at("E_TOML_TYPE", &doc.file, e.line, e.col, format!("`{}.{}` must be a string, found {}", name, k, v.type_name()))),
            }
        };
        let (path, git, registry) = (get("path")?, get("git")?, get("registry")?);
        let sources = [path.is_some(), git.is_some(), registry.is_some()].iter().filter(|b| **b).count();
        if sources != 1 {
            return Err(PkgError::at(
                "E_MANIFEST_DEP_SOURCE",
                &doc.file,
                e.line,
                e.col,
                format!("dependency `{}` must name exactly one source (`path`, `git` or `registry`)", name),
            ));
        }
        let misplaced = |keys: &[&str]| keys.iter().find(|k| tbl.contains_key(**k)).map(|k| k.to_string());
        let source = if let Some(p) = path {
            if let Some(k) = misplaced(&["rev", "tag", "version"]) {
                return Err(PkgError::at("E_MANIFEST_DEP_SOURCE", &doc.file, e.line, e.col, format!("`{}` does not apply to path dependency `{}`", k, name)));
            }
            if p.is_empty() || Path::new(&p).is_absolute() {
                return Err(PkgError::at("E_MANIFEST_DEP_SOURCE", &doc.file, e.line, e.col, format!("path dependency `{}` must be a relative path", name)));
            }
            DepSource::Path(p)
        } else if let Some(url) = git {
            if url.is_empty() || url.contains('#') {
                return Err(PkgError::at("E_MANIFEST_DEP_SOURCE", &doc.file, e.line, e.col, format!("git URL for `{}` cannot be empty or contain `#`", name)));
            }
            if tbl.contains_key("version") {
                return Err(PkgError::at("E_MANIFEST_DEP_SOURCE", &doc.file, e.line, e.col, format!("`version` does not apply to git dependency `{}`", name)));
            }
            let reference = match (get("rev")?, get("tag")?) {
                (Some(r), None) => {
                    if r.len() < 7 || !r.chars().all(|c| c.is_ascii_hexdigit()) {
                        return Err(PkgError::at("E_MANIFEST_DEP_SOURCE", &doc.file, e.line, e.col, format!("git dependency `{}` needs a commit `rev` of at least 7 hex digits", name)));
                    }
                    GitRef::Rev(r.to_ascii_lowercase())
                }
                (None, Some(t)) => {
                    if t.is_empty() || t.contains("..") || t.starts_with('-') || t.chars().any(|c| c.is_whitespace() || c == '/' || c == '\\') {
                        return Err(PkgError::at("E_MANIFEST_DEP_SOURCE", &doc.file, e.line, e.col, format!("invalid git tag `{}` for `{}`", t, name)));
                    }
                    GitRef::Tag(t)
                }
                _ => {
                    return Err(PkgError::at(
                        "E_MANIFEST_DEP_SOURCE",
                        &doc.file,
                        e.line,
                        e.col,
                        format!("git dependency `{}` must pin exactly one of `rev` or `tag`", name),
                    ))
                }
            };
            DepSource::Git { url, reference }
        } else {
            let registry = registry.unwrap_or_default();
            if let Some(k) = misplaced(&["rev", "tag"]) {
                return Err(PkgError::at("E_MANIFEST_DEP_SOURCE", &doc.file, e.line, e.col, format!("`{}` does not apply to registry dependency `{}`", k, name)));
            }
            let req_text = get("version")?
                .ok_or_else(|| PkgError::at("E_MANIFEST_DEP_SOURCE", &doc.file, e.line, e.col, format!("registry dependency `{}` needs a `version` requirement", name)))?;
            let req = VersionReq::parse(&req_text).map_err(|m| PkgError::at("E_MANIFEST_VERSION", &doc.file, e.line, e.col, m))?;
            DepSource::Registry { registry, req }
        };
        out.insert(name.clone(), Dependency { name: name.clone(), source, line: e.key_line });
    }
    Ok(out)
}

/// Append `values` to `into`, keeping declaration order and dropping
/// repeats (library and include order matter to the C toolchain).
fn extend_unique(into: &mut Vec<String>, values: Vec<String>) {
    for v in values {
        if !into.contains(&v) {
            into.push(v);
        }
    }
}

fn parse_native_section(doc: &TomlDoc, sec_name: &str, allow_macos_keys: bool) -> PkgResult<NativePlatformSpec> {
    let Some(sec) = doc.section(sec_name) else { return Ok(NativePlatformSpec::default()) };
    let mut spec = NativePlatformSpec::default();
    let mut pkg_config_seen = false;
    for (key, e) in &sec.entries {
        if NATIVE_EXEC_KEYS.contains(&key.as_str()) || BUILD_EXEC_KEYS.contains(&key.as_str()) {
            return Err(PkgError::at(
                "E_NATIVE_EXEC_FORBIDDEN",
                &doc.file,
                e.key_line,
                e.key_col,
                format!("`[{sec_name}].{key}` would pass flags or commands to a tool; [native] only declares C sources, include directories, headers, libraries, pkg-config names, and (on macOS) frameworks/homebrew"),
            ));
        }
        if matches!(key.as_str(), "frameworks" | "homebrew") {
            if !allow_macos_keys {
                return Err(PkgError::at(
                    "E_NATIVE_INVALID",
                    &doc.file,
                    e.key_line,
                    e.key_col,
                    format!("[{sec_name}].{key} is only allowed inside [native.macos]"),
                ));
            }
            let values = want_str_array(doc, e, key)?;
            for v in &values {
                let ok = if key == "frameworks" { valid_macos_framework_name(v) } else { valid_homebrew_name(v) };
                if !ok {
                    let rule = if key == "frameworks" {
                        "a valid macOS framework name (`^[A-Za-z][A-Za-z0-9_]*$`)"
                    } else {
                        "a valid Homebrew formula name (`^[A-Za-z0-9_.@+-]+$`, no `/` or `..`, never starting with `-` or `.`)"
                    };
                    return Err(PkgError::at(
                        "E_NATIVE_INVALID",
                        &doc.file,
                        e.line,
                        e.col,
                        format!("[{sec_name}].{key}: `{v}` is not {rule}"),
                    ));
                }
            }
            if key == "frameworks" {
                extend_unique(&mut spec.frameworks, values);
            } else {
                extend_unique(&mut spec.homebrew, values);
            }
            continue;
        }
        // The v0.4 single-value spellings keep their v0.4 error code.
        let legacy = matches!(key.as_str(), "header" | "lib") || (matches!(key.as_str(), "pkg-config" | "pkg_config") && e.val.as_str().is_some());
        let values = match key.as_str() {
            "header" | "lib" => vec![want_str(doc, e, key)?.to_string()],
            "pkg-config" | "pkg_config" => match &e.val {
                TomlVal::Str(s) => vec![s.clone()],
                _ => want_str_array(doc, e, key)?,
            },
            "headers" | "libs" | "c_sources" | "c-sources" | "include_dirs" | "include-dirs" => want_str_array(doc, e, key)?,
            _ => return Err(unknown_key(doc, e, sec_name, key)),
        };
        let path_kind = match key.as_str() {
            "header" | "headers" => Some(NativePathKind::Header),
            "c_sources" | "c-sources" => Some(NativePathKind::CSource),
            "include_dirs" | "include-dirs" => Some(NativePathKind::IncludeDir),
            _ => None,
        };
        for v in &values {
            match path_kind {
                Some(kind) => {
                    if let Err((code, why)) = check_native_path(v, kind) {
                        return Err(PkgError::at(code, &doc.file, e.line, e.col, format!("[{sec_name}].{key}: {why}")));
                    }
                }
                None => {
                    if !valid_native_lib_name(v) {
                        let code = if legacy { "E_NATIVE_INVALID" } else { "E_NATIVE_INVALID_LIB" };
                        return Err(PkgError::at(
                            code,
                            &doc.file,
                            e.line,
                            e.col,
                            format!("[{sec_name}].{key}: `{v}` is not a plain library or pkg-config name (`[A-Za-z0-9_.+-]`, never a flag)"),
                        ));
                    }
                }
            }
        }
        match key.as_str() {
            "header" | "headers" => extend_unique(&mut spec.headers, values),
            "lib" | "libs" => extend_unique(&mut spec.libs, values),
            "c_sources" | "c-sources" => extend_unique(&mut spec.c_sources, values),
            "include_dirs" | "include-dirs" => extend_unique(&mut spec.include_dirs, values),
            _ => {
                if pkg_config_seen {
                    return Err(PkgError::at("E_TOML_DUPLICATE_KEY", &doc.file, e.key_line, e.key_col, "pkg-config named twice"));
                }
                pkg_config_seen = true;
                extend_unique(&mut spec.pkg_config.0, values);
            }
        }
    }
    Ok(spec)
}

fn parse_native(doc: &TomlDoc) -> PkgResult<Option<NativeSpec>> {
    if doc.section("native").is_none() && doc.section("native.macos").is_none() && doc.section("native.linux").is_none() {
        return Ok(None);
    }
    let base = parse_native_section(doc, "native", false)?;
    let macos = parse_native_section(doc, "native.macos", true)?;
    let linux = parse_native_section(doc, "native.linux", false)?;
    Ok(Some(NativeSpec {
        c_sources: base.c_sources,
        include_dirs: base.include_dirs,
        headers: base.headers,
        libs: base.libs,
        pkg_config: base.pkg_config,
        macos,
        linux,
    }))
}

/// Parse `ker.toml` text.
pub fn parse_manifest(text: &str) -> PkgResult<Manifest> {
    parse_manifest_named(MANIFEST_FILE, text)
}

pub fn parse_manifest_named(file: &str, text: &str) -> PkgResult<Manifest> {
    let doc = parse_toml(file, text)?;
    for (name, sec) in &doc.sections {
        let top = name.split('.').next().unwrap_or("");
        if BUILD_EXEC_KEYS.contains(&top) {
            return Err(build_exec_error(&doc, sec.line, sec.col, &format!("[{}]", name)));
        }
        match name.as_str() {
            "" => {
                if let Some((k, e)) = sec.entries.iter().next() {
                    return Err(PkgError::at("E_MANIFEST_UNKNOWN_KEY", &doc.file, e.key_line, e.key_col, format!("`{}` must be inside a section such as [package]", k)));
                }
            }
            "package" | "dependencies" | "dev-dependencies" | "native" | "native.macos" | "native.linux" | "numerical" => {}
            _ => return Err(PkgError::at("E_MANIFEST_UNKNOWN_SECTION", &doc.file, sec.line, sec.col, format!("unknown section [{}]", name))),
        }
    }
    let pkg = doc
        .section("package")
        .ok_or_else(|| PkgError::at("E_MANIFEST_MISSING", &doc.file, 1, 1, "ker.toml needs a [package] section"))?;
    for (k, e) in &pkg.entries {
        if BUILD_EXEC_KEYS.contains(&k.as_str()) {
            return Err(build_exec_error(&doc, e.key_line, e.key_col, &format!("package.{}", k)));
        }
        if !matches!(k.as_str(), "name" | "version" | "edition" | "description" | "license" | "authors") {
            return Err(unknown_key(&doc, e, "package", k));
        }
    }
    let field = |k: &str| -> PkgResult<&TomlEntry> {
        pkg.entries.get(k).ok_or_else(|| PkgError::at("E_MANIFEST_MISSING", &doc.file, pkg.line, pkg.col, format!("[package] needs `{}`", k)))
    };
    let name_e = field("name")?;
    let name = want_str(&doc, name_e, "name")?.to_string();
    if !valid_package_name(&name) {
        return Err(PkgError::at(
            "E_MANIFEST_INVALID_NAME",
            &doc.file,
            name_e.line,
            name_e.col,
            format!("invalid package name `{}` (start with a lowercase letter; use lowercase letters, digits and `_`)", name),
        ));
    }
    let ver_e = field("version")?;
    let version = Semver::parse(want_str(&doc, ver_e, "version")?).map_err(|m| PkgError::at("E_MANIFEST_VERSION", &doc.file, ver_e.line, ver_e.col, m))?;
    let edition = match pkg.entries.get("edition") {
        None => {
            return Err(PkgError::at(
                "E_EDITION_MISSING",
                &doc.file,
                pkg.line,
                pkg.col,
                format!("[package] must declare `edition = \"{}\"`", EDITION),
            ))
        }
        Some(e) => {
            let ed = want_str(&doc, e, "edition")?;
            if ed != EDITION {
                return Err(PkgError::at("E_EDITION_UNSUPPORTED", &doc.file, e.line, e.col, format!("unsupported Ker edition `{}` (this toolchain supports `{}`)", ed, EDITION)));
            }
            ed.to_string()
        }
    };
    let opt = |k: &str| -> PkgResult<Option<String>> { pkg.entries.get(k).map(|e| want_str(&doc, e, k).map(str::to_string)).transpose() };
    let description = opt("description")?;
    let license = opt("license")?;
    let authors = match pkg.entries.get("authors") {
        Some(e) => want_str_array(&doc, e, "authors")?,
        None => Vec::new(),
    };
    let dependencies = parse_deps(&doc, "dependencies")?;
    let dev_dependencies = parse_deps(&doc, "dev-dependencies")?;
    for (n, d) in &dev_dependencies {
        if dependencies.contains_key(n) {
            return Err(PkgError::at("E_MANIFEST_DUPLICATE_DEP", &doc.file, d.line, 1, format!("`{}` is both a dependency and a dev-dependency", n)));
        }
    }
    for n in dependencies.keys().chain(dev_dependencies.keys()) {
        if *n == name {
            return Err(PkgError::at("E_DEP_CYCLE", &doc.file, pkg.line, pkg.col, format!("package `{}` depends on itself", name)));
        }
    }
    let native = parse_native(&doc)?;
    let numerical = parse_numerical(&doc)?;
    Ok(Manifest { name, version, edition, description, license, authors, dependencies, dev_dependencies, native, numerical })
}

/// Load `<dir>/ker.toml`. Only a manifest that does not exist is
/// `E_MANIFEST_MISSING`; one that is not UTF-8 is a parse error
/// (`E_MANIFEST_UTF8`, with the line and column of the first bad byte), and
/// any other read failure is `E_IO`.
pub fn load_manifest(dir: &Path) -> PkgResult<Manifest> {
    let path = dir.join(MANIFEST_FILE);
    let file = path.display().to_string();
    let bytes = super::read_input(&path).map_err(|e| {
        let code = if e.kind() == std::io::ErrorKind::NotFound { "E_MANIFEST_MISSING" } else { "E_IO" };
        PkgError::new(code, format!("{}: {}", file, e))
    })?;
    let text = match String::from_utf8(bytes) {
        Ok(t) => t,
        Err(e) => {
            let good = &e.as_bytes()[..e.utf8_error().valid_up_to()];
            let line = good.iter().filter(|b| **b == b'\n').count() + 1;
            let col = good.iter().rev().take_while(|b| **b != b'\n').count() + 1;
            return Err(PkgError::at("E_MANIFEST_UTF8", &file, line, col, "ker.toml is not valid UTF-8 (a manifest must be UTF-8 text)"));
        }
    };
    parse_manifest_named(&file, &text)
}

fn dep_to_toml(d: &Dependency) -> String {
    match &d.source {
        DepSource::Path(p) => format!("{} = {{ path = {} }}", d.name, toml_quote(p)),
        DepSource::Git { url, reference: GitRef::Rev(r) } => format!("{} = {{ git = {}, rev = {} }}", d.name, toml_quote(url), toml_quote(r)),
        DepSource::Git { url, reference: GitRef::Tag(t) } => format!("{} = {{ git = {}, tag = {} }}", d.name, toml_quote(url), toml_quote(t)),
        DepSource::Registry { registry, req } => format!("{} = {{ registry = {}, version = {} }}", d.name, toml_quote(registry), toml_quote(&req.to_string())),
    }
}

impl Manifest {
    /// Canonical `ker.toml` text (round-trips through [`parse_manifest`]).
    pub fn to_toml(&self) -> String {
        let mut s = String::from("[package]\n");
        s.push_str(&format!("name = {}\n", toml_quote(&self.name)));
        s.push_str(&format!("version = {}\n", toml_quote(&self.version.to_string())));
        s.push_str(&format!("edition = {}\n", toml_quote(&self.edition)));
        if let Some(d) = &self.description {
            s.push_str(&format!("description = {}\n", toml_quote(d)));
        }
        if let Some(l) = &self.license {
            s.push_str(&format!("license = {}\n", toml_quote(l)));
        }
        if !self.authors.is_empty() {
            s.push_str(&format!("authors = {}\n", toml_str_array(&self.authors)));
        }
        s.push_str("\n[dependencies]\n");
        for d in self.dependencies.values() {
            s.push_str(&dep_to_toml(d));
            s.push('\n');
        }
        if !self.dev_dependencies.is_empty() {
            s.push_str("\n[dev-dependencies]\n");
            for d in self.dev_dependencies.values() {
                s.push_str(&dep_to_toml(d));
                s.push('\n');
            }
        }
        if let Some(n) = &self.native {
            let base_non_empty = !n.c_sources.is_empty()
                || !n.include_dirs.is_empty()
                || !n.headers.is_empty()
                || !n.libs.is_empty()
                || !n.pkg_config.is_empty();
            if base_non_empty || (n.macos.is_empty() && n.linux.is_empty()) {
                s.push_str("\n[native]\n");
                for (key, values) in [("c_sources", &n.c_sources), ("include_dirs", &n.include_dirs), ("headers", &n.headers), ("libs", &n.libs), ("pkg_config", &n.pkg_config.0)] {
                    if !values.is_empty() {
                        s.push_str(&format!("{} = {}\n", key, toml_str_array(values)));
                    }
                }
            }
            if !n.macos.is_empty() {
                s.push_str("\n[native.macos]\n");
                for (key, values) in [
                    ("c_sources", &n.macos.c_sources),
                    ("include_dirs", &n.macos.include_dirs),
                    ("headers", &n.macos.headers),
                    ("libs", &n.macos.libs),
                    ("pkg_config", &n.macos.pkg_config.0),
                    ("frameworks", &n.macos.frameworks),
                    ("homebrew", &n.macos.homebrew),
                ] {
                    if !values.is_empty() {
                        s.push_str(&format!("{} = {}\n", key, toml_str_array(values)));
                    }
                }
            }
            if !n.linux.is_empty() {
                s.push_str("\n[native.linux]\n");
                for (key, values) in [
                    ("c_sources", &n.linux.c_sources),
                    ("include_dirs", &n.linux.include_dirs),
                    ("headers", &n.linux.headers),
                    ("libs", &n.linux.libs),
                    ("pkg_config", &n.linux.pkg_config.0),
                ] {
                    if !values.is_empty() {
                        s.push_str(&format!("{} = {}\n", key, toml_str_array(values)));
                    }
                }
            }
        }
        if self.numerical != NumericalBackend::Reference {
            s.push_str(&format!("\n[numerical]\nbackend = {}\n", toml_quote(self.numerical.as_str())));
        }
        s
    }
}

// ===========================================================================
// ker new / ker init
// ===========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaffoldKind {
    /// `src/main.ker` with `fn main`.
    Bin,
    /// `src/lib.ker` (`ker new --lib`).
    Lib,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaffoldMode {
    /// `ker new <name>`: create a fresh directory.
    New,
    /// `ker init`: turn an existing directory into a package.
    Init,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScaffoldReport {
    pub root: PathBuf,
    pub name: String,
    pub kind: ScaffoldKind,
    /// Files written, relative to `root`, sorted.
    pub files: Vec<String>,
}

/// The files `ker new` writes, as `(relative path, text)` (pure).
pub fn scaffold_files(name: &str, kind: ScaffoldKind) -> Vec<(String, String)> {
    let manifest = format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"{EDITION}\"\n\n[dependencies]\n");
    let caps = format!(
        "# ker.caps: capability grants for the dependencies of `{name}`.\n\
         # Nothing is granted by default. Each grant pins the dependency's ker.lock\n\
         # digest, so an upgraded dependency never inherits an older grant:\n\
         #\n\
         # [grant.some_dep]\n\
         # digest = \"sha256:...\"\n\
         # caps = [\"Net\"]\n\
         # net_hosts = [\"api.example.com\"]\n"
    );
    let source = match kind {
        ScaffoldKind::Bin => (
            "src/main.ker".to_string(),
            format!(
                "/// Entry point of `{name}`.\n\
                 fn main() ! Console {{\n\
                 \x20 println(greeting(\"{name}\"))\n\
                 }}\n\
                 \n\
                 total fn greeting(who: String) -> String {{\n\
                 \x20 \"hello from \" ++ who\n\
                 }}\n\
                 \n\
                 test \"greeting names the package\" {{\n\
                 \x20 assert(greeting(\"{name}\") == \"hello from {name}\")\n\
                 }}\n"
            ),
        ),
        ScaffoldKind::Lib => (
            "src/lib.ker".to_string(),
            format!(
                "/// Public API of `{name}`.\n\
                 pub total fn add_one(n: Int) -> Int {{\n\
                 \x20 n + 1\n\
                 }}\n\
                 \n\
                 test \"add_one adds one\" {{\n\
                 \x20 assert(add_one(41) == 42)\n\
                 }}\n"
            ),
        ),
    };
    vec![("ker.caps".to_string(), caps), ("ker.toml".to_string(), manifest), source]
}

/// Parse and typecheck generated Ker source with the real frontend.
pub fn verify_scaffold_source(file: &str, src: &str) -> PkgResult<()> {
    let checked = crate::driver::check_str(file, src);
    if !checked.ok() {
        return Err(PkgError::new("E_SCAFFOLD_INVALID", format!("generated `{}` does not typecheck:\n{}", file, checked.render())));
    }
    Ok(())
}

/// Package name for `ker init` from a directory name: lowercased, with
/// anything outside `[a-z0-9_]` mapped to `_`.
pub fn package_name_from_dir(dir: &Path) -> Option<String> {
    let base = dir.file_name()?.to_string_lossy().to_string();
    let mut name: String = base.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' }).collect();
    if name.chars().next().map(|c| !c.is_ascii_lowercase()).unwrap_or(true) {
        name = format!("pkg_{}", name);
    }
    valid_package_name(&name).then_some(name)
}

/// `ker new` / `ker init`. Generated sources are checked by the real
/// frontend and the manifest and caps files by their parsers before
/// anything is written; existing files are never overwritten.
pub fn scaffold_package(dir: &Path, name: Option<&str>, kind: ScaffoldKind, mode: ScaffoldMode) -> PkgResult<ScaffoldReport> {
    let name = match name {
        Some(n) => n.to_string(),
        None => package_name_from_dir(dir).ok_or_else(|| PkgError::new("E_MANIFEST_INVALID_NAME", format!("cannot derive a package name from {}", dir.display())))?,
    };
    if !valid_package_name(&name) {
        return Err(PkgError::new("E_MANIFEST_INVALID_NAME", format!("invalid package name `{}`", name)));
    }
    // Fable rc3 High: nothing is written through a symlink planted at the
    // package directory or at any path the scaffold writes (`src`,
    // `ker.toml`, `ker.caps`, `src/main.ker`, `src/lib.ker`), checked before
    // the first file is created.
    for rel in ["ker.toml", "ker.caps", "src/main.ker", "src/lib.ker"] {
        super::guard_no_symlinks_for(dir, &dir.join(rel), "`ker new` / `ker init` never write through a symlink")?;
    }
    match mode {
        ScaffoldMode::New => {
            if dir.exists() {
                let non_empty = std::fs::read_dir(dir).map(|mut it| it.next().is_some()).unwrap_or(true);
                if non_empty {
                    return Err(PkgError::new("E_SCAFFOLD_EXISTS", format!("{} already exists and is not empty (use `ker init` inside it)", dir.display())));
                }
            }
        }
        ScaffoldMode::Init => {
            if !dir.is_dir() {
                return Err(PkgError::new("E_SCAFFOLD_EXISTS", format!("{} is not a directory", dir.display())));
            }
        }
    }
    let files = scaffold_files(&name, kind);
    for (rel, text) in &files {
        if dir.join(rel).exists() {
            return Err(PkgError::new("E_SCAFFOLD_EXISTS", format!("{} already exists; refusing to overwrite it", dir.join(rel).display())));
        }
        match rel.as_str() {
            "ker.toml" => {
                let m = parse_manifest(text)?;
                debug_assert_eq!(m.name, name);
            }
            "ker.caps" => {
                super::caps::parse_caps(text)?;
            }
            _ => verify_scaffold_source(rel, text)?,
        }
    }
    let mut written = Vec::new();
    for (rel, text) in &files {
        let path = dir.join(rel);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| PkgError::new("E_IO", format!("{}: {}", parent.display(), e)))?;
        }
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|e| PkgError::new("E_SCAFFOLD_EXISTS", format!("{}: {}", path.display(), e)))?;
        f.write_all(text.as_bytes()).map_err(|e| PkgError::new("E_IO", format!("{}: {}", path.display(), e)))?;
        written.push(rel.clone());
    }
    written.sort();
    Ok(ScaffoldReport { root: dir.to_path_buf(), name, kind, files: written })
}

/// `ker new <name> [--lib]` inside `parent`. Every existing directory on
/// the way to the new one is checked first (Fable rc5 High: `ker new
/// lnk/p1` with `lnk` a symlink).
pub fn ker_new(parent: &Path, name: &str, kind: ScaffoldKind) -> PkgResult<ScaffoldReport> {
    let dir = parent.join(name);
    super::guard_out_dir(&dir, "`ker new` / `ker init` never write through a symlink")?;
    scaffold_package(&dir, Some(name), kind, ScaffoldMode::New)
}

/// `ker init [--lib]` in `dir` (name derived from the directory unless given).
pub fn ker_init(dir: &Path, name: Option<&str>, kind: ScaffoldKind) -> PkgResult<ScaffoldReport> {
    super::guard_out_dir(dir, "`ker new` / `ker init` never write through a symlink")?;
    scaffold_package(dir, name, kind, ScaffoldMode::Init)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toml_subset_parses_and_reports_positions() {
        let doc = parse_toml("t.toml", "# c\n[a]\nx = \"s\" # trailing\ny = [1, 2,\n  3, ]\nz = { k = true }\n").unwrap();
        let a = doc.section("a").unwrap();
        assert_eq!(a.entries["x"].val, TomlVal::Str("s".into()));
        assert_eq!(a.entries["y"].val, TomlVal::Array(vec![TomlVal::Int(1), TomlVal::Int(2), TomlVal::Int(3)]));
        assert_eq!((a.entries["x"].line, a.entries["x"].col), (3, 5));
        let e = parse_toml("t.toml", "[a]\nx = 1.5\n").unwrap_err();
        assert_eq!((e.code, e.line, e.col), ("E_TOML_UNSUPPORTED", 2, 5));
        let e = parse_toml("t.toml", "[a]\nx = \"open\n").unwrap_err();
        assert_eq!(e.code, "E_TOML_SYNTAX");
        let e = parse_toml("t.toml", "[a]\nx = 1\nx = 2\n").unwrap_err();
        assert_eq!((e.code, e.line), ("E_TOML_DUPLICATE_KEY", 3));
        assert_eq!(parse_toml("t", "[[a]]\n").unwrap_err().code, "E_TOML_UNSUPPORTED");
        assert_eq!(parse_toml("t", "a.b = 1\n").unwrap_err().code, "E_TOML_UNSUPPORTED");
        assert_eq!(parse_toml("t", "x = 1 2\n").unwrap_err().code, "E_TOML_SYNTAX");
        assert_eq!(parse_toml("t", "x = 1979-05-27\n").unwrap_err().code, "E_TOML_UNSUPPORTED");
        assert_eq!(parse_toml("t", "x = \"\"\"a\"\"\"\n").unwrap_err().code, "E_TOML_UNSUPPORTED");
        assert_eq!(parse_toml("t", "x = { a = 1, }\n").unwrap_err().code, "E_TOML_SYNTAX");
        assert_eq!(parse_toml("t", "x = bare\n").unwrap_err().code, "E_TOML_SYNTAX");
    }

    #[test]
    fn semver_precedence_and_requirements() {
        let v = |s: &str| Semver::parse(s).unwrap();
        assert!(v("1.0.0-alpha") < v("1.0.0-alpha.1"));
        assert!(v("1.0.0-alpha.1") < v("1.0.0-beta"));
        assert!(v("1.0.0-rc.1") < v("1.0.0"));
        assert!(v("1.2.3") < v("1.10.0"));
        assert!(Semver::parse("01.2.3").is_err());
        assert!(Semver::parse("1.2").is_err());
        let r = |s: &str| VersionReq::parse(s).unwrap();
        assert!(r("^1.2.0").matches(&v("1.9.9")) && !r("^1.2.0").matches(&v("2.0.0")));
        assert!(r("^0.2.1").matches(&v("0.2.9")) && !r("^0.2.1").matches(&v("0.3.0")));
        assert!(r("~1.2.0").matches(&v("1.2.7")) && !r("~1.2.0").matches(&v("1.3.0")));
        assert!(r("=1.2.0").matches(&v("1.2.0")) && !r("=1.2.0").matches(&v("1.2.1")));
        assert!(!r("^1.0.0").matches(&v("1.1.0-beta")));
    }

    const BASE: &str = "[package]\nname = \"c_math\"\nversion = \"0.1.0\"\nedition = \"2026\"\n";

    #[test]
    fn native_table_parses_and_round_trips() {
        let m = parse_manifest(&format!(
            "{}[native]\nc_sources = [\"csrc/shim.c\", \"csrc/more.c\", \"csrc/shim.c\"]\ninclude_dirs = [\"csrc\", \"vendor/inc\"]\nheaders = [\"csrc/shim.h\"]\nlibs = [\"sqlite3\", \"m\"]\npkg_config = [\"libpq\"]\n",
            BASE
        ))
        .unwrap();
        let n = m.native.as_ref().unwrap();
        assert_eq!(n.c_sources, vec!["csrc/shim.c".to_string(), "csrc/more.c".to_string()], "declaration order, repeats dropped");
        assert_eq!(n.include_dirs, vec!["csrc".to_string(), "vendor/inc".to_string()]);
        assert_eq!(n.libs, vec!["sqlite3".to_string(), "m".to_string()]);
        assert_eq!(n.pkg_config.as_deref(), Some("libpq"));
        assert!(n.requires_native_ffi());
        let canon = m.to_toml();
        assert_eq!(parse_manifest(&canon).unwrap(), m);
        assert_eq!(parse_manifest(&canon).unwrap().to_toml(), canon);
        // An empty table declares nothing and needs no capability.
        let empty = parse_manifest(&format!("{}[native]\n", BASE)).unwrap();
        assert!(!empty.native.unwrap().requires_native_ffi());
    }

    #[test]
    fn native_table_rejects_escapes_and_flag_injection() {
        let code = |body: &str| parse_manifest(&format!("{}[native]\n{}\n", BASE, body)).unwrap_err().code;
        for escape in ["c_sources = [\"../evil.c\"]", "c_sources = [\"/etc/evil.c\"]", "include_dirs = [\"csrc/../../x\"]", "headers = [\"target/x.h\"]", "c_sources = [\"a\\\\b.c\"]"] {
            assert_eq!(code(escape), "E_NATIVE_PATH_ESCAPE", "{}", escape);
        }
        for invalid in ["c_sources = [\"csrc/x.cpp\"]", "headers = [\"csrc/x.c\"]", "c_sources = [\".hidden/x.c\"]", "c_sources = [\"a//b.c\"]", "include_dirs = [\"-Iinc\"]", "c_sources = [\"x y.c\"]"] {
            assert_eq!(code(invalid), "E_NATIVE_INVALID", "{}", invalid);
        }
        for inject in ["libs = [\"-Wl,--evil\"]", "libs = [\"-lfoo\"]", "libs = [\"foo bar\"]", "libs = [\"$(rm -rf /)\"]", "pkg_config = [\"--libs\"]", "pkg_config = [\"x;y\"]", "libs = [\"\"]", "libs = [\"@file\"]"] {
            assert_eq!(code(inject), "E_NATIVE_INVALID_LIB", "{}", inject);
        }
        for exec in ["cflags = [\"-O3\"]", "link_args = [\"-Wl,-x\"]", "defines = [\"X\"]", "build = \"make\""] {
            assert_eq!(code(exec), "E_NATIVE_EXEC_FORBIDDEN", "{}", exec);
        }
        // The v0.4 single-value spellings keep their v0.4 code.
        assert_eq!(code("lib = \"-lfoo\""), "E_NATIVE_INVALID");
        assert_eq!(code("pkg-config = \"a\"\npkg_config = [\"b\"]"), "E_TOML_DUPLICATE_KEY");
    }
}
