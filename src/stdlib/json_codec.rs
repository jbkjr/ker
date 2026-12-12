//! `std::json`: a strict RFC 8259 codec, typed encode/decode, and JSON
//! Schema (Draft 2020-12) generation.
//!
//! [`parse`] reads RFC 8259 JSON (no trailing commas, comments,
//! single quotes, leading zeros, bare control characters or lone
//! surrogates), with depth and size limits, and reports errors with line
//! and column. Values reuse [`crate::json::Json`]. [`format`] refuses
//! non-finite floats. [`format_strict`] also rejects duplicate keys.
//! Integer tokens must fit an i64. Decimal and exponent forms are floats,
//! even when integral. JSON Schema expresses the bounds but cannot enforce
//! this lexical distinction.
//!
//! [`Encode`] / [`Decode`] map Rust types to and from JSON. Decoding an
//! opaque type goes through [`decode_opaque`], which runs the type's
//! [`Invariant`] check on the decoded value, so deserialization can never
//! forge a value its constructor would have refused. [`Schema`] describes
//! the wire shape and renders as JSON Schema.

use std::collections::BTreeMap;
use std::fmt;

use crate::json::Json;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsonError {
    /// `E_JSON_SYNTAX`, `E_JSON_DEPTH`, `E_JSON_SIZE`, `E_JSON_NUMBER`, `E_JSON_DUPLICATE_KEY`, `E_JSON_NONFINITE`.
    pub code: &'static str,
    pub line: usize,
    pub col: usize,
    pub message: String,
}

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "error[{}] {}:{}: {}", self.code, self.line, self.col, self.message)
    }
}

impl std::error::Error for JsonError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Limits {
    pub max_depth: usize,
    pub max_bytes: usize,
    /// Refuse an object with the same key twice (RFC 8259 leaves it
    /// undefined; ambiguity is a classic parser-differential hole).
    pub reject_duplicate_keys: bool,
}

impl Default for Limits {
    fn default() -> Self {
        Limits { max_depth: 128, max_bytes: 64 << 20, reject_duplicate_keys: true }
    }
}

struct P<'a> {
    s: &'a [u8],
    i: usize,
    depth: usize,
    limits: &'a Limits,
}

impl P<'_> {
    fn pos(&self, at: usize) -> (usize, usize) {
        let before = &self.s[..at.min(self.s.len())];
        let line = before.iter().filter(|&&b| b == b'\n').count() + 1;
        let col = before.iter().rev().take_while(|&&b| b != b'\n').count() + 1;
        (line, col)
    }

    fn err<T>(&self, code: &'static str, message: impl Into<String>) -> Result<T, JsonError> {
        let (line, col) = self.pos(self.i);
        Err(JsonError { code, line, col, message: message.into() })
    }

    fn ws(&mut self) {
        while let Some(b' ' | b'\t' | b'\n' | b'\r') = self.s.get(self.i) {
            self.i += 1;
        }
    }

    fn lit(&mut self, word: &str, v: Json) -> Result<Json, JsonError> {
        if self.s[self.i..].starts_with(word.as_bytes()) {
            self.i += word.len();
            Ok(v)
        } else {
            self.err("E_JSON_SYNTAX", "invalid literal")
        }
    }

    fn value(&mut self) -> Result<Json, JsonError> {
        self.ws();
        match self.s.get(self.i) {
            None => self.err("E_JSON_SYNTAX", "unexpected end of input"),
            Some(b'n') => self.lit("null", Json::Null),
            Some(b't') => self.lit("true", Json::Bool(true)),
            Some(b'f') => self.lit("false", Json::Bool(false)),
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(b'[') => {
                self.enter()?;
                self.i += 1;
                let mut xs = Vec::new();
                self.ws();
                if self.s.get(self.i) == Some(&b']') {
                    self.i += 1;
                } else {
                    loop {
                        xs.push(self.value()?);
                        self.ws();
                        match self.s.get(self.i) {
                            Some(b',') => self.i += 1,
                            Some(b']') => {
                                self.i += 1;
                                break;
                            }
                            _ => return self.err("E_JSON_SYNTAX", "expected `,` or `]`"),
                        }
                    }
                }
                self.depth -= 1;
                Ok(Json::Array(xs))
            }
            Some(b'{') => {
                self.enter()?;
                self.i += 1;
                let mut fields: Vec<(String, Json)> = Vec::new();
                self.ws();
                if self.s.get(self.i) == Some(&b'}') {
                    self.i += 1;
                } else {
                    loop {
                        self.ws();
                        if self.s.get(self.i) != Some(&b'"') {
                            return self.err("E_JSON_SYNTAX", "expected a string key");
                        }
                        let key_at = self.i;
                        let k = self.string()?;
                        if self.limits.reject_duplicate_keys && fields.iter().any(|(x, _)| *x == k) {
                            self.i = key_at;
                            return self.err("E_JSON_DUPLICATE_KEY", format!("duplicate key `{k}`"));
                        }
                        self.ws();
                        if self.s.get(self.i) != Some(&b':') {
                            return self.err("E_JSON_SYNTAX", "expected `:`");
                        }
                        self.i += 1;
                        let v = self.value()?;
                        fields.push((k, v));
                        self.ws();
                        match self.s.get(self.i) {
                            Some(b',') => self.i += 1,
                            Some(b'}') => {
                                self.i += 1;
                                break;
                            }
                            _ => return self.err("E_JSON_SYNTAX", "expected `,` or `}`"),
                        }
                    }
                }
                self.depth -= 1;
                Ok(Json::Object(fields))
            }
            Some(b'-' | b'0'..=b'9') => self.number(),
            Some(_) => self.err("E_JSON_SYNTAX", "unexpected character"),
        }
    }

    fn enter(&mut self) -> Result<(), JsonError> {
        self.depth += 1;
        if self.depth > self.limits.max_depth {
            return self.err("E_JSON_DEPTH", format!("nesting deeper than {}", self.limits.max_depth));
        }
        Ok(())
    }

    fn number(&mut self) -> Result<Json, JsonError> {
        let start = self.i;
        let digits = |p: &mut P| {
            let s = p.i;
            while p.s.get(p.i).is_some_and(u8::is_ascii_digit) {
                p.i += 1;
            }
            p.i - s
        };
        if self.s.get(self.i) == Some(&b'-') {
            self.i += 1;
        }
        let int_start = self.i;
        let n = digits(self);
        if n == 0 {
            return self.err("E_JSON_NUMBER", "a number needs digits");
        }
        if n > 1 && self.s[int_start] == b'0' {
            self.i = int_start;
            return self.err("E_JSON_NUMBER", "leading zeros are not allowed");
        }
        let mut is_float = false;
        if self.s.get(self.i) == Some(&b'.') {
            self.i += 1;
            is_float = true;
            if digits(self) == 0 {
                return self.err("E_JSON_NUMBER", "a fraction needs digits");
            }
        }
        if let Some(b'e' | b'E') = self.s.get(self.i) {
            self.i += 1;
            is_float = true;
            if let Some(b'+' | b'-') = self.s.get(self.i) {
                self.i += 1;
            }
            if digits(self) == 0 {
                return self.err("E_JSON_NUMBER", "an exponent needs digits");
            }
        }
        let text = std::str::from_utf8(&self.s[start..self.i]).expect("ASCII number");
        if !is_float {
            return match text.parse::<i64>() {
                Ok(v) => Ok(Json::Int(v)),
                Err(_) => {
                    self.i = start;
                    self.err("E_JSON_NUMBER", "integer outside the signed 64-bit range")
                }
            };
        }
        match text.parse::<f64>() {
            Ok(v) if v.is_finite() => Ok(Json::Float(v)),
            _ => self.err("E_JSON_NUMBER", format!("`{text}` is out of range")),
        }
    }

    fn hex4(&mut self) -> Result<u32, JsonError> {
        let Some(h) = self.s.get(self.i..self.i + 4) else { return self.err("E_JSON_SYNTAX", "truncated \\u escape") };
        let text = std::str::from_utf8(h).map_err(|_| JsonError { code: "E_JSON_SYNTAX", line: 0, col: 0, message: "bad \\u escape".into() })?;
        if !text.bytes().all(|b| b.is_ascii_hexdigit()) {
            return self.err("E_JSON_SYNTAX", "bad \\u escape");
        }
        self.i += 4;
        Ok(u32::from_str_radix(text, 16).expect("hex digits"))
    }

    fn string(&mut self) -> Result<String, JsonError> {
        self.i += 1;
        let mut out = String::new();
        loop {
            let Some(&b) = self.s.get(self.i) else { return self.err("E_JSON_SYNTAX", "unterminated string") };
            match b {
                b'"' => {
                    self.i += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.i += 1;
                    let Some(&e) = self.s.get(self.i) else { return self.err("E_JSON_SYNTAX", "unterminated escape") };
                    self.i += 1;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hi = self.hex4()?;
                            let c = if (0xD800..0xDC00).contains(&hi) {
                                if self.s.get(self.i..self.i + 2) != Some(b"\\u") {
                                    return self.err("E_JSON_SYNTAX", "lone high surrogate");
                                }
                                self.i += 2;
                                let lo = self.hex4()?;
                                if !(0xDC00..0xE000).contains(&lo) {
                                    return self.err("E_JSON_SYNTAX", "invalid low surrogate");
                                }
                                char::from_u32(0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00))
                            } else if (0xDC00..0xE000).contains(&hi) {
                                return self.err("E_JSON_SYNTAX", "lone low surrogate");
                            } else {
                                char::from_u32(hi)
                            };
                            out.push(c.expect("valid scalar"));
                        }
                        _ => {
                            self.i -= 1;
                            return self.err("E_JSON_SYNTAX", "invalid escape");
                        }
                    }
                }
                0x00..=0x1F => return self.err("E_JSON_SYNTAX", "control character in string (escape it)"),
                _ => {
                    // Copy one UTF-8 scalar (the input is a valid &str).
                    let len = match b {
                        0x00..=0x7F => 1,
                        0xC0..=0xDF => 2,
                        0xE0..=0xEF => 3,
                        _ => 4,
                    };
                    out.push_str(std::str::from_utf8(&self.s[self.i..self.i + len]).expect("valid UTF-8 input"));
                    self.i += len;
                }
            }
        }
    }
}

/// Parse exactly one RFC 8259 JSON text.
pub fn parse(text: &str) -> Result<Json, JsonError> {
    parse_with(text, &Limits::default())
}

pub fn parse_with(text: &str, limits: &Limits) -> Result<Json, JsonError> {
    if text.len() > limits.max_bytes {
        return Err(JsonError { code: "E_JSON_SIZE", line: 1, col: 1, message: format!("input exceeds {} bytes", limits.max_bytes) });
    }
    let mut p = P { s: text.as_bytes(), i: 0, depth: 0, limits };
    let v = p.value()?;
    p.ws();
    if p.i != p.s.len() {
        return p.err("E_JSON_SYNTAX", "trailing characters after the value");
    }
    Ok(v)
}

fn write_value(v: &Json, out: &mut String, indent: Option<usize>, level: usize, strict: bool) -> Result<(), JsonError> {
    let nl = |out: &mut String, level: usize| {
        if let Some(n) = indent {
            out.push('\n');
            out.extend(std::iter::repeat_n(' ', n * level));
        }
    };
    match v {
        Json::Null => out.push_str("null"),
        Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Json::Int(i) => out.push_str(&i.to_string()),
        Json::Float(f) => {
            if !f.is_finite() {
                return Err(JsonError { code: "E_JSON_NONFINITE", line: 0, col: 0, message: format!("{f} has no JSON form") });
            }
            let s = format!("{f:?}");
            out.push_str(&s);
        }
        Json::Str(s) => crate::json::escape_into(out, s),
        Json::Array(xs) => {
            out.push('[');
            for (i, x) in xs.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                nl(out, level + 1);
                write_value(x, out, indent, level + 1, strict)?;
            }
            if !xs.is_empty() {
                nl(out, level);
            }
            out.push(']');
        }
        Json::Object(fs) => {
            out.push('{');
            let mut seen = std::collections::BTreeSet::new();
            for (i, (k, x)) in fs.iter().enumerate() {
                if strict && !seen.insert(k) {
                    return Err(JsonError { code: "E_JSON_DUPLICATE_KEY", line: 0, col: 0, message: format!("duplicate key `{k}`") });
                }
                if i > 0 {
                    out.push(',');
                }
                nl(out, level + 1);
                crate::json::escape_into(out, k);
                out.push(':');
                if indent.is_some() {
                    out.push(' ');
                }
                write_value(x, out, indent, level + 1, strict)?;
            }
            if !fs.is_empty() {
                nl(out, level);
            }
            out.push('}');
        }
    }
    Ok(())
}

fn render(v: &Json, indent: Option<usize>, strict: bool) -> Result<String, JsonError> {
    let mut out = String::new();
    write_value(v, &mut out, indent, 0, strict)?;
    Ok(out)
}

/// Compact text preserving all fields in order, including duplicate keys.
pub fn format(v: &Json) -> Result<String, JsonError> {
    render(v, None, false)
}

/// Like [`format`], rejecting duplicate keys within any object as [`parse`] does.
pub fn format_strict(v: &Json) -> Result<String, JsonError> {
    render(v, None, true)
}

/// Indented text preserving all fields in order, including duplicate keys.
pub fn format_pretty(v: &Json, indent: usize) -> Result<String, JsonError> {
    render(v, Some(indent), false)
}

// ---------------------------------------------------------------------------
// Typed encode / decode
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodeError {
    /// `E_DECODE_TYPE`, `E_DECODE_MISSING`, `E_DECODE_UNKNOWN_FIELD`, `E_DECODE_RANGE`, `E_DECODE_INVARIANT`.
    pub code: &'static str,
    /// JSON Pointer (RFC 6901) to the offending value.
    pub path: String,
    pub message: String,
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "error[{}] at `{}`: {}", self.code, if self.path.is_empty() { "/" } else { &self.path }, self.message)
    }
}

impl std::error::Error for DecodeError {}

impl DecodeError {
    pub fn new(code: &'static str, message: impl Into<String>) -> DecodeError {
        DecodeError { code, path: String::new(), message: message.into() }
    }

    /// Prefix the path with one segment (`~` and `/` escaped per RFC 6901).
    pub fn at(mut self, segment: &str) -> DecodeError {
        self.path = format!("/{}{}", segment.replace('~', "~0").replace('/', "~1"), self.path);
        self
    }
}

fn kind(v: &Json) -> &'static str {
    match v {
        Json::Null => "null",
        Json::Bool(_) => "a boolean",
        Json::Int(_) | Json::Float(_) => "a number",
        Json::Str(_) => "a string",
        Json::Array(_) => "an array",
        Json::Object(_) => "an object",
    }
}

fn type_err(want: &str, got: &Json) -> DecodeError {
    DecodeError::new("E_DECODE_TYPE", format!("expected {want}, found {}", kind(got)))
}

pub trait Encode {
    fn encode(&self) -> Json;
}

pub trait Decode: Sized {
    fn decode(v: &Json) -> Result<Self, DecodeError>;
}

/// The wire shape of a type, as a [`Schema`].
pub trait HasSchema {
    fn schema() -> Schema;
}

/// A type whose values must satisfy a check its constructor enforces (an
/// opaque type's `invariant`). Decoding goes through [`decode_opaque`].
pub trait Invariant {
    fn invariant(&self) -> Result<(), String>;
}

/// Decode `T` structurally, then run its invariant: a value that fails it is
/// `E_DECODE_INVARIANT`, never returned.
pub fn decode_opaque<T: Decode + Invariant>(v: &Json) -> Result<T, DecodeError> {
    let x = T::decode(v)?;
    x.invariant().map_err(|why| DecodeError::new("E_DECODE_INVARIANT", why))?;
    Ok(x)
}

/// Parse `text` and decode a `T` from it.
pub fn from_str<T: Decode>(text: &str) -> Result<T, String> {
    let v = parse(text).map_err(|e| e.to_string())?;
    T::decode(&v).map_err(|e| e.to_string())
}

/// Encode `x` as compact JSON text.
pub fn to_string<T: Encode>(x: &T) -> Result<String, JsonError> {
    format(&x.encode())
}

impl Encode for bool {
    fn encode(&self) -> Json {
        Json::Bool(*self)
    }
}

impl Decode for bool {
    fn decode(v: &Json) -> Result<bool, DecodeError> {
        v.as_bool().ok_or_else(|| type_err("a boolean", v))
    }
}

impl Encode for i64 {
    fn encode(&self) -> Json {
        Json::Int(*self)
    }
}

impl Decode for i64 {
    fn decode(v: &Json) -> Result<i64, DecodeError> {
        match v {
            Json::Int(i) => Ok(*i),
            _ => Err(type_err("an integer", v)),
        }
    }
}

impl Encode for f64 {
    fn encode(&self) -> Json {
        Json::Float(*self)
    }
}

impl Decode for f64 {
    fn decode(v: &Json) -> Result<f64, DecodeError> {
        match v {
            Json::Int(i) => Ok(*i as f64),
            Json::Float(f) => Ok(*f),
            _ => Err(type_err("a number", v)),
        }
    }
}

impl Encode for String {
    fn encode(&self) -> Json {
        Json::Str(self.clone())
    }
}

impl Decode for String {
    fn decode(v: &Json) -> Result<String, DecodeError> {
        v.as_str().map(str::to_string).ok_or_else(|| type_err("a string", v))
    }
}

impl<T: Encode> Encode for Vec<T> {
    fn encode(&self) -> Json {
        Json::Array(self.iter().map(Encode::encode).collect())
    }
}

impl<T: Decode> Decode for Vec<T> {
    fn decode(v: &Json) -> Result<Vec<T>, DecodeError> {
        let xs = v.as_array().ok_or_else(|| type_err("an array", v))?;
        xs.iter().enumerate().map(|(i, x)| T::decode(x).map_err(|e| e.at(&i.to_string()))).collect()
    }
}

impl<T: Encode> Encode for Option<T> {
    fn encode(&self) -> Json {
        self.as_ref().map_or(Json::Null, Encode::encode)
    }
}

impl<T: Decode> Decode for Option<T> {
    fn decode(v: &Json) -> Result<Option<T>, DecodeError> {
        match v {
            Json::Null => Ok(None),
            _ => T::decode(v).map(Some),
        }
    }
}

impl<T: Encode> Encode for BTreeMap<String, T> {
    fn encode(&self) -> Json {
        Json::Object(self.iter().map(|(k, v)| (k.clone(), v.encode())).collect())
    }
}

impl<T: Decode> Decode for BTreeMap<String, T> {
    fn decode(v: &Json) -> Result<BTreeMap<String, T>, DecodeError> {
        let Json::Object(fs) = v else { return Err(type_err("an object", v)) };
        fs.iter().map(|(k, x)| T::decode(x).map(|d| (k.clone(), d)).map_err(|e| e.at(k))).collect()
    }
}

impl Encode for super::bigint::BigInt {
    /// As a decimal string: JSON numbers lose precision past 2^53.
    fn encode(&self) -> Json {
        Json::Str(self.to_string())
    }
}

impl Decode for super::bigint::BigInt {
    fn decode(v: &Json) -> Result<super::bigint::BigInt, DecodeError> {
        match v {
            Json::Str(s) => super::bigint::BigInt::parse(s).map_err(|e| DecodeError::new("E_DECODE_TYPE", e.message)),
            Json::Int(i) => Ok(super::bigint::BigInt::from_i64(*i)),
            _ => Err(type_err("a decimal integer string", v)),
        }
    }
}

impl HasSchema for bool {
    fn schema() -> Schema {
        Schema::Bool
    }
}

impl HasSchema for i64 {
    fn schema() -> Schema {
        Schema::Int
    }
}

impl HasSchema for f64 {
    fn schema() -> Schema {
        Schema::Number
    }
}

impl HasSchema for String {
    fn schema() -> Schema {
        Schema::Str
    }
}

impl<T: HasSchema> HasSchema for Vec<T> {
    fn schema() -> Schema {
        Schema::Array(Box::new(T::schema()))
    }
}

impl<T: HasSchema> HasSchema for Option<T> {
    fn schema() -> Schema {
        Schema::Nullable(Box::new(T::schema()))
    }
}

/// Decodes the fields of one JSON object: every field must be read
/// exactly once ([`ObjectDecoder::finish`] refuses unknown ones).
pub struct ObjectDecoder<'a> {
    fields: &'a [(String, Json)],
    used: Vec<bool>,
}

impl<'a> ObjectDecoder<'a> {
    pub fn new(v: &'a Json) -> Result<ObjectDecoder<'a>, DecodeError> {
        let Json::Object(fields) = v else { return Err(type_err("an object", v)) };
        Ok(ObjectDecoder { fields, used: vec![false; fields.len()] })
    }

    fn find(&mut self, name: &str) -> Option<&'a Json> {
        let i = self.fields.iter().position(|(k, _)| k == name)?;
        self.used[i] = true;
        Some(&self.fields[i].1)
    }

    pub fn field<T: Decode>(&mut self, name: &str) -> Result<T, DecodeError> {
        match self.find(name) {
            Some(v) => T::decode(v).map_err(|e| e.at(name)),
            None => Err(DecodeError::new("E_DECODE_MISSING", format!("missing field `{name}`"))),
        }
    }

    /// An optional field: absent or `null` is `None`.
    pub fn optional<T: Decode>(&mut self, name: &str) -> Result<Option<T>, DecodeError> {
        match self.find(name) {
            None | Some(Json::Null) => Ok(None),
            Some(v) => T::decode(v).map(Some).map_err(|e| e.at(name)),
        }
    }

    pub fn finish(self) -> Result<(), DecodeError> {
        match self.used.iter().position(|u| !u) {
            Some(i) => Err(DecodeError::new("E_DECODE_UNKNOWN_FIELD", format!("unknown field `{}`", self.fields[i].0)).at(&self.fields[i].0)),
            None => Ok(()),
        }
    }
}

// ---------------------------------------------------------------------------
// Schema
// ---------------------------------------------------------------------------

/// The wire shape of a value.
#[derive(Clone, Debug, PartialEq)]
pub enum Schema {
    Null,
    Bool,
    Int,
    Number,
    Str,
    /// A string matching `pattern` (an ECMA-262 regex, as JSON Schema uses).
    Pattern(String),
    Array(Box<Schema>),
    Nullable(Box<Schema>),
    Map(Box<Schema>),
    /// A struct: named fields; `additionalProperties: false`.
    Object { name: String, fields: Vec<SchemaField> },
    /// A sum type, externally tagged: `{"Tag": payload}` or `"Tag"`.
    Variants { name: String, variants: Vec<(String, Option<Schema>)> },
    /// A named definition (`$defs/<name>`), for recursive types.
    Ref(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct SchemaField {
    pub name: String,
    pub schema: Schema,
    pub required: bool,
    pub doc: Option<String>,
}

fn schema_json(s: &Schema, defs: &mut BTreeMap<String, Json>) -> Json {
    match s {
        Schema::Null => Json::obj().with("type", "null"),
        Schema::Bool => Json::obj().with("type", "boolean"),
        Schema::Int => Json::obj().with("type", "integer").with("minimum", i64::MIN).with("maximum", i64::MAX),
        Schema::Number => Json::obj().with("type", "number"),
        Schema::Str => Json::obj().with("type", "string"),
        Schema::Pattern(p) => Json::obj().with("type", "string").with("pattern", p.as_str()),
        Schema::Array(x) => Json::obj().with("type", "array").with("items", schema_json(x, defs)),
        Schema::Nullable(x) => Json::obj().with("anyOf", Json::Array(vec![schema_json(x, defs), Json::obj().with("type", "null")])),
        Schema::Map(x) => Json::obj().with("type", "object").with("additionalProperties", schema_json(x, defs)),
        Schema::Object { name, fields } => {
            let mut props = Json::obj();
            for f in fields {
                let mut fj = schema_json(&f.schema, defs);
                if let Some(d) = &f.doc {
                    fj.push_field("description", d.as_str());
                }
                props.push_field(&f.name, fj);
            }
            let required: Vec<Json> = fields.iter().filter(|f| f.required).map(|f| Json::Str(f.name.clone())).collect();
            Json::obj().with("title", name.as_str()).with("type", "object").with("properties", props).with("required", Json::Array(required)).with("additionalProperties", false)
        }
        Schema::Variants { name, variants } => {
            let one_of: Vec<Json> = variants
                .iter()
                .map(|(tag, payload)| match payload {
                    None => Json::obj().with("const", tag.as_str()),
                    Some(p) => Json::obj()
                        .with("type", "object")
                        .with("properties", Json::obj().with(tag, schema_json(p, defs)))
                        .with("required", Json::Array(vec![Json::Str(tag.clone())]))
                        .with("additionalProperties", false),
                })
                .collect();
            Json::obj().with("title", name.as_str()).with("oneOf", Json::Array(one_of))
        }
        Schema::Ref(name) => {
            defs.entry(name.clone()).or_insert(Json::Null);
            Json::obj().with("$ref", format!("#/$defs/{name}"))
        }
    }
}

/// JSON Schema Draft 2020-12 for `root`; `defs` supplies the definitions
/// that [`Schema::Ref`]s name. Output is deterministic (sorted `$defs`,
/// declaration-ordered properties).
pub fn to_json_schema(root: &Schema, defs: &[(String, Schema)]) -> Json {
    let mut seen = BTreeMap::new();
    let body = schema_json(root, &mut seen);
    let mut out = Json::obj().with("$schema", "https://json-schema.org/draft/2020-12/schema");
    if let Json::Object(fs) = body {
        for (k, v) in fs {
            out.push_field(&k, v);
        }
    }
    if !defs.is_empty() {
        let mut d = BTreeMap::new();
        for (name, s) in defs {
            let mut scratch = BTreeMap::new();
            d.insert(name.clone(), schema_json(s, &mut scratch));
        }
        out.push_field("$defs", Json::Object(d.into_iter().collect()));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_rfc8259_parsing() {
        let v = parse(r#" {"a": [1, -2.5e3, true, null, "x\u00e9\ud83d\ude00\n"], "b": {}} "#).unwrap();
        assert_eq!(format(&v).unwrap(), r#"{"a":[1,-2500.0,true,null,"xé😀\n"],"b":{}}"#);
        for bad in ["", "[1,]", "{\"a\":1,}", "01", "1.", ".5", "-", "1e", "'x'", "[1 2]", "\"\\x\"", "\"a\nb\"", "\"\\ud800\"", "\"\\udc00\"", "nul", "1 2", "{a:1}", "// c\n1", "NaN", "1e999"] {
            assert!(parse(bad).is_err(), "{bad:?}");
        }
        let e = parse("{\n  \"a\": 1,\n  \"a\": 2\n}").unwrap_err();
        assert_eq!((e.code, e.line, e.col), ("E_JSON_DUPLICATE_KEY", 3, 3));
        let deep = "[".repeat(200) + &"]".repeat(200);
        assert_eq!(parse(&deep).unwrap_err().code, "E_JSON_DEPTH");
        let e = parse("[1,\n 2,\n x]").unwrap_err();
        assert_eq!((e.line, e.col), (3, 2));
        assert_eq!(format(&Json::Float(f64::NAN)).unwrap_err().code, "E_JSON_NONFINITE");
        assert_eq!(format_pretty(&parse(r#"{"a":[1,2],"b":{}}"#).unwrap(), 2).unwrap(), "{\n  \"a\": [\n    1,\n    2\n  ],\n  \"b\": {}\n}");
    }

    #[test]
    fn integer_tokens_are_exact_and_typed() {
        for n in [i64::MIN, -9007199254740993, 0, 9007199254740993, i64::MAX] {
            let text = n.to_string();
            assert_eq!(from_str::<i64>(&text).unwrap(), n);
            assert_eq!(format(&parse(&text).unwrap()).unwrap(), text);
        }
        for token in ["9223372036854775808", "9223372036854775809", "-9223372036854775809", "18446744073709551616"] {
            let e = parse(&format!("[\n {token}]")).unwrap_err();
            assert_eq!((e.code, e.line, e.col), ("E_JSON_NUMBER", 2, 2));
        }
        for token in ["1.0", "1e0", "-0E+2", "9223372036854775808.0", "1.5"] {
            let v = parse(token).unwrap();
            assert!(matches!(v, Json::Float(_)));
            assert_eq!(i64::decode(&v).unwrap_err().code, "E_DECODE_TYPE");
            assert!(matches!(parse(&format(&v).unwrap()), Ok(Json::Float(_))));
        }
        let schema = to_json_schema(&i64::schema(), &[]);
        assert_eq!(schema.get("minimum"), Some(&Json::Int(i64::MIN)));
        assert_eq!(schema.get("maximum"), Some(&Json::Int(i64::MAX)));
    }

    #[test]
    fn strict_output_checks_keys_per_object() {
        let opts = Limits { reject_duplicate_keys: false, ..Limits::default() };
        let v = parse_with(r#"{"x":[{"a":1,"\u0061":2}]}"#, &opts).unwrap();
        assert_eq!(format(&v).unwrap(), r#"{"x":[{"a":1,"a":2}]}"#);
        assert!(format_pretty(&v, 2).is_ok());
        assert_eq!(format_strict(&v).unwrap_err().code, "E_JSON_DUPLICATE_KEY");
        let text = r#"{"z":[{"z":1},{"z":2}],"a":null}"#;
        assert_eq!(format_strict(&parse(text).unwrap()).unwrap(), text);
        assert_eq!(format_strict(&Json::Float(f64::INFINITY)).unwrap_err().code, "E_JSON_NONFINITE");
    }

    #[derive(Debug, PartialEq)]
    struct Percent(i64);

    impl Decode for Percent {
        fn decode(v: &Json) -> Result<Percent, DecodeError> {
            i64::decode(v).map(Percent)
        }
    }

    impl Invariant for Percent {
        fn invariant(&self) -> Result<(), String> {
            if (0..=100).contains(&self.0) {
                Ok(())
            } else {
                Err(format!("{} is not a percentage", self.0))
            }
        }
    }

    #[derive(Debug, PartialEq)]
    struct Job {
        name: String,
        done: Percent,
        tags: Vec<String>,
        owner: Option<String>,
    }

    impl Decode for Job {
        fn decode(v: &Json) -> Result<Job, DecodeError> {
            let mut o = ObjectDecoder::new(v)?;
            let done = match o.find("done") {
                Some(x) => decode_opaque::<Percent>(x).map_err(|e| e.at("done"))?,
                None => return Err(DecodeError::new("E_DECODE_MISSING", "missing field `done`")),
            };
            let job = Job { name: o.field("name")?, done, tags: o.field("tags")?, owner: o.optional("owner")? };
            o.finish()?;
            Ok(job)
        }
    }

    #[test]
    fn typed_decode_enforces_opaque_invariants() {
        let ok: Job = from_str(r#"{"name":"build","done":40,"tags":["a"]}"#).unwrap();
        assert_eq!(ok, Job { name: "build".into(), done: Percent(40), tags: vec!["a".into()], owner: None });
        let forged = Job::decode(&parse(r#"{"name":"x","done":250,"tags":[]}"#).unwrap()).unwrap_err();
        assert_eq!((forged.code, forged.path.as_str()), ("E_DECODE_INVARIANT", "/done"));
        let e = Job::decode(&parse(r#"{"name":"x","done":1,"tags":["a",3]}"#).unwrap()).unwrap_err();
        assert_eq!((e.code, e.path.as_str()), ("E_DECODE_TYPE", "/tags/1"));
        let e = Job::decode(&parse(r#"{"name":"x","done":1,"tags":[],"extra":1}"#).unwrap()).unwrap_err();
        assert_eq!(e.code, "E_DECODE_UNKNOWN_FIELD");
        let e = Job::decode(&parse(r#"{"done":1,"tags":[]}"#).unwrap()).unwrap_err();
        assert_eq!(e.code, "E_DECODE_MISSING");
        let big = super::super::bigint::BigInt::parse("123456789012345678901234567890").unwrap();
        assert_eq!(to_string(&big).unwrap(), "\"123456789012345678901234567890\"");
        assert_eq!(super::super::bigint::BigInt::decode(&big.encode()).unwrap(), big);
        let m: BTreeMap<String, Vec<i64>> = from_str(r#"{"x":[1,2],"y":[]}"#).unwrap();
        assert_eq!(to_string(&m).unwrap(), r#"{"x":[1,2],"y":[]}"#);
    }

    #[test]
    fn json_schema_is_deterministic_draft_2020_12() {
        let job = Schema::Object {
            name: "Job".into(),
            fields: vec![
                SchemaField { name: "name".into(), schema: String::schema(), required: true, doc: Some("display name".into()) },
                SchemaField { name: "tags".into(), schema: Vec::<String>::schema(), required: true, doc: None },
                SchemaField { name: "owner".into(), schema: Option::<String>::schema(), required: false, doc: None },
                SchemaField { name: "next".into(), schema: Schema::Ref("Job".into()), required: false, doc: None },
            ],
        };
        let s = to_json_schema(&job, &[("Job".into(), job.clone())]);
        let text = format(&s).unwrap();
        assert!(text.starts_with(r#"{"$schema":"https://json-schema.org/draft/2020-12/schema","title":"Job","type":"object""#), "{text}");
        assert!(text.contains(r#""required":["name","tags"],"additionalProperties":false"#));
        assert!(text.contains(r##""next":{"$ref":"#/$defs/Job"}"##));
        assert_eq!(text, format(&to_json_schema(&job, &[("Job".into(), job.clone())])).unwrap());
        let shape = Schema::Variants { name: "Shape".into(), variants: vec![("Circle".into(), Some(Schema::Number)), ("Empty".into(), None)] };
        let t = format(&to_json_schema(&shape, &[])).unwrap();
        assert!(t.contains(r#""oneOf":[{"type":"object","properties":{"Circle":{"type":"number"}},"required":["Circle"],"additionalProperties":false},{"const":"Empty"}]"#), "{t}");
    }
}
