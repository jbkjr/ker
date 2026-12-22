//! Zero-dependency Python-compatible format specifier engine for Ker string
//! interpolation (`"{loss:.4f}"`, `"{n:04d}"`, `"{s:>10}"`, `"{n:,}"`, `"{p:.1%}"`).
//!
//! Designed for bit-for-bit parity between the Rust reference evaluator (`eval.rs`,
//! v0.2a Wave 3) and the C11 runtime (`runtime_v2.c`, v0.2b).

use crate::ast::{Expr, ExprKind};
use crate::span::Span;
use crate::types::{Ty, TyCon};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Align {
    Left,
    Right,
    Center,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sign {
    Plus,
    Minus,
    Space,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FmtVal<'a> {
    Int(i64),
    UInt(u64),
    Float(f64),
    Str(&'a str),
    Bool(bool),
}

/// Static value category for format specifier validation (the checker and
/// runtime formatting share [`validate_spec`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FmtTypeKind {
    Int,
    Float,
    Str,
    /// Polymorphic / unknown type: valid only if accepted by Int, Float, and Str.
    Unknown,
}

impl FmtTypeKind {
    /// How a value of type `ty` is formatted: integers and floats as numbers,
    /// every other type through its `Display` text. Matches the run time,
    /// where the fixed-width integers are `Int`s and `F16`/`BF16` are floats.
    pub fn of(ty: &Ty) -> FmtTypeKind {
        match ty {
            Ty::Con(TyCon::Int | TyCon::I8 | TyCon::I16 | TyCon::I32 | TyCon::U8 | TyCon::U16 | TyCon::U32 | TyCon::U64 | TyCon::Fin(_) | TyCon::DynFin, _) => FmtTypeKind::Int,
            Ty::Con(TyCon::Float | TyCon::F32 | TyCon::F16 | TyCon::BF16, _) => FmtTypeKind::Float,
            Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) | Ty::Error => FmtTypeKind::Unknown,
            _ => FmtTypeKind::Str,
        }
    }

    /// Specifiers that fit this kind, for a hint.
    pub fn examples(self) -> &'static str {
        match self {
            FmtTypeKind::Int => "`04d`, `x`, `,`, `>8`, or `.2f` to show it with decimals",
            FmtTypeKind::Float => "`.2f`, `.3e`, `.1%`, `,`, `>8`",
            FmtTypeKind::Str => "`>8`, `<8`, `^8`, or `.3` to keep the first characters",
            FmtTypeKind::Unknown => "`>8`, `<8`, `^8`",
        }
    }
}

/// How a diagnostic names an interpolated expression: `n` for a variable,
/// otherwise "this value".
pub fn operand_label(e: &Expr) -> String {
    match &e.kind {
        ExprKind::Var(p) if p.qual.is_empty() => format!("`{}`", p.name),
        _ => "this value".to_string(),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FormatSpec {
    pub fill: Option<char>,
    pub align: Option<Align>,
    pub sign: Option<Sign>,
    pub alt: bool,
    pub zero_pad: bool,
    pub width: Option<usize>,
    pub grouping: Option<char>,
    pub precision: Option<usize>,
    pub ty: Option<char>,
}

pub fn parse_format_spec(s: &str) -> Result<FormatSpec, String> {
    if s.is_empty() {
        return Err("empty format specifier".into());
    }
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    let parse_align = |c: char| match c {
        '<' => Some(Align::Left),
        '>' => Some(Align::Right),
        '^' => Some(Align::Center),
        _ => None,
    };
    let (fill, align) = if i + 1 < chars.len() {
        if let Some(a) = parse_align(chars[i + 1]) {
            let f = chars[i];
            i += 2;
            (Some(f), Some(a))
        } else if let Some(a) = parse_align(chars[i]) {
            i += 1;
            (None, Some(a))
        } else {
            (None, None)
        }
    } else if let Some(a) = parse_align(chars[i]) {
        i += 1;
        (None, Some(a))
    } else {
        (None, None)
    };
    let sign = if i < chars.len() {
        match chars[i] {
            '+' => {
                i += 1;
                Some(Sign::Plus)
            }
            '-' => {
                i += 1;
                Some(Sign::Minus)
            }
            ' ' => {
                i += 1;
                Some(Sign::Space)
            }
            _ => None,
        }
    } else {
        None
    };
    let alt = if i < chars.len() && chars[i] == '#' {
        i += 1;
        true
    } else {
        false
    };
    let zero_pad = if i < chars.len() && chars[i] == '0' {
        i += 1;
        true
    } else {
        false
    };
    let width = {
        let start = i;
        while i < chars.len() && chars[i].is_ascii_digit() {
            i += 1;
        }
        if i > start {
            let w: usize = chars[start..i]
                .iter()
                .collect::<String>()
                .parse()
                .map_err(|_| "format width overflow".to_string())?;
            if w > 10_000 {
                return Err("format width exceeds 10000".into());
            }
            Some(w)
        } else {
            None
        }
    };
    let grouping = if i < chars.len() && matches!(chars[i], ',' | '_') {
        let g = chars[i];
        i += 1;
        Some(g)
    } else {
        None
    };
    let precision = if i < chars.len() && chars[i] == '.' {
        i += 1;
        let start = i;
        while i < chars.len() && chars[i].is_ascii_digit() {
            i += 1;
        }
        if i == start {
            return Err("missing precision digits after `.`".into());
        }
        let p: usize = chars[start..i]
            .iter()
            .collect::<String>()
            .parse()
            .map_err(|_| "format precision overflow".to_string())?;
        if p > 1_000 {
            return Err("format precision exceeds 1000".into());
        }
        Some(p)
    } else {
        None
    };
    let ty = if i < chars.len() {
        match chars[i] {
            c @ ('d' | 'f' | 'e' | 'E' | 'g' | 'G' | 'x' | 'X' | 'b' | 'o' | '%' | 's') => {
                i += 1;
                Some(c)
            }
            _ => None,
        }
    } else {
        None
    };
    if i != chars.len() {
        return Err(format!("unexpected `{}`", chars[i..].iter().collect::<String>()));
    }
    Ok(FormatSpec { fill, align, sign, alt, zero_pad, width, grouping, precision, ty })
}

fn group_digits(digits: &str, sep: char, group_len: usize) -> String {
    if digits.len() <= group_len {
        return digits.to_string();
    }
    let mut out = String::with_capacity(digits.len() + digits.len() / group_len);
    let rem = digits.len() % group_len;
    let mut pos = 0;
    if rem > 0 {
        out.push_str(&digits[..rem]);
        pos = rem;
    }
    while pos < digits.len() {
        if !out.is_empty() {
            out.push(sep);
        }
        out.push_str(&digits[pos..pos + group_len]);
        pos += group_len;
    }
    out
}

fn group_and_zero_pad(
    prefix: &str,
    int_digits: &str,
    suffix: &str,
    sep: char,
    group_len: usize,
    spec: FormatSpec,
) -> String {
    let grouped_len = |d: usize| d + d.saturating_sub(1) / group_len;
    let use_zero_pad = spec.zero_pad && spec.align.is_none() && spec.fill.is_none();
    let padded_digits = if use_zero_pad {
        if let Some(w) = spec.width {
            let fixed = prefix.chars().count() + suffix.chars().count();
            let target = w.saturating_sub(fixed);
            let mut d = int_digits.len();
            while grouped_len(d) < target {
                d += 1;
            }
            if d > int_digits.len() {
                let mut s = String::with_capacity(d);
                for _ in 0..(d - int_digits.len()) {
                    s.push('0');
                }
                s.push_str(int_digits);
                s
            } else {
                int_digits.to_string()
            }
        } else {
            int_digits.to_string()
        }
    } else {
        int_digits.to_string()
    };
    let grouped = group_digits(&padded_digits, sep, group_len);
    let body = if suffix.is_empty() {
        grouped
    } else {
        format!("{grouped}{suffix}")
    };
    apply_alignment(prefix, &body, spec, true)
}

fn apply_alignment(prefix: &str, body: &str, spec: FormatSpec, default_right: bool) -> String {
    let total_chars = prefix.chars().count() + body.chars().count();
    let Some(w) = spec.width else {
        return format!("{prefix}{body}");
    };
    if total_chars >= w {
        return format!("{prefix}{body}");
    }
    let pad_n = w - total_chars;
    if spec.zero_pad && spec.align.is_none() && spec.fill.is_none() && default_right {
        // Sign/base-aware zero padding (like Python `04d` -> `-005`, `#06x` -> `0x002a`).
        let mut out = String::with_capacity(w);
        out.push_str(prefix);
        for _ in 0..pad_n {
            out.push('0');
        }
        out.push_str(body);
        return out;
    }
    let fill = spec.fill.unwrap_or(if spec.zero_pad { '0' } else { ' ' });
    let align = spec.align.unwrap_or(if default_right { Align::Right } else { Align::Left });
    let combined = format!("{prefix}{body}");
    match align {
        Align::Left => {
            let mut out = combined;
            for _ in 0..pad_n {
                out.push(fill);
            }
            out
        }
        Align::Right => {
            let mut out = String::new();
            for _ in 0..pad_n {
                out.push(fill);
            }
            out.push_str(&combined);
            out
        }
        Align::Center => {
            let left = pad_n / 2;
            let right = pad_n - left;
            let mut out = String::new();
            for _ in 0..left {
                out.push(fill);
            }
            out.push_str(&combined);
            for _ in 0..right {
                out.push(fill);
            }
            out
        }
    }
}

fn sign_prefix(is_neg: bool, sign: Option<Sign>) -> &'static str {
    if is_neg {
        "-"
    } else {
        match sign {
            Some(Sign::Plus) => "+",
            Some(Sign::Space) => " ",
            Some(Sign::Minus) | None => "",
        }
    }
}

fn format_int(n: i64, spec: FormatSpec) -> Result<String, String> {
    if let Some('f' | 'e' | 'E' | 'g' | 'G' | '%') = spec.ty {
        return format_float(n as f64, spec);
    }
    format_int_parts(n < 0, n.unsigned_abs(), spec)
}

fn format_uint(n: u64, spec: FormatSpec) -> Result<String, String> {
    if let Some('f' | 'e' | 'E' | 'g' | 'G' | '%') = spec.ty {
        return format_float(n as f64, spec);
    }
    format_int_parts(false, n, spec)
}

fn format_int_parts(is_neg: bool, mag: u64, spec: FormatSpec) -> Result<String, String> {
    if spec.precision.is_some() {
        return Err("precision not allowed on integer format".into());
    }
    let ty = spec.ty.unwrap_or('d');
    let (base_prefix, raw_digits, group_len) = match ty {
        'd' => ("", format!("{mag}"), 3),
        'x' => (if spec.alt { "0x" } else { "" }, format!("{mag:x}"), 4),
        'X' => (if spec.alt { "0X" } else { "" }, format!("{mag:X}"), 4),
        'b' => (if spec.alt { "0b" } else { "" }, format!("{mag:b}"), 4),
        'o' => (if spec.alt { "0o" } else { "" }, format!("{mag:o}"), 4),
        _ => return Err(format!("format type `{ty}` not supported for Int")),
    };
    let prefix = format!("{}{}", sign_prefix(is_neg, spec.sign), base_prefix);
    match spec.grouping {
        Some(sep) => {
            if sep == ',' && ty != 'd' {
                return Err("`,` grouping is only valid for decimal formats".into());
            }
            Ok(group_and_zero_pad(&prefix, &raw_digits, "", sep, group_len, spec))
        }
        None => Ok(apply_alignment(&prefix, &raw_digits, spec, true)),
    }
}

fn normalize_exp(s: String, upper: bool) -> String {
    let marker = if upper { 'E' } else { 'e' };
    let Some(idx) = s.find(marker) else { return s };
    let (mant, exp_part) = s.split_at(idx + 1);
    let (esign, edigits) = if let Some(rest) = exp_part.strip_prefix('-') {
        ('-', rest)
    } else if let Some(rest) = exp_part.strip_prefix('+') {
        ('+', rest)
    } else {
        ('+', exp_part)
    };
    if edigits.len() < 2 {
        format!("{mant}{esign}0{edigits}")
    } else {
        format!("{mant}{esign}{edigits}")
    }
}

fn format_float(x: f64, spec: FormatSpec) -> Result<String, String> {
    if matches!(spec.ty, Some('d' | 'x' | 'X' | 'b' | 'o' | 's')) {
        return Err(format!("format type `{}` not supported for Float", spec.ty.unwrap()));
    }
    if x.is_nan() {
        return Ok(apply_alignment("", "NaN", spec, true));
    }
    let is_neg = x.is_sign_negative();
    let mag = x.abs();
    let pfx = sign_prefix(is_neg, spec.sign);
    if mag.is_infinite() {
        return Ok(apply_alignment(pfx, "inf", spec, true));
    }
    let prec = spec.precision.unwrap_or(6);
    let body = match spec.ty {
        None => {
            if spec.precision.is_some() {
                format!("{mag:.prec$}")
            } else {
                format!("{mag:?}")
            }
        }
        Some('f') => format!("{mag:.prec$}"),
        Some('%') => format!("{:.prec$}%", mag * 100.0),
        Some('e') => normalize_exp(format!("{mag:.prec$e}"), false),
        Some('E') => normalize_exp(format!("{mag:.prec$E}"), true),
        Some('g') | Some('G') => {
            let upper = spec.ty == Some('G');
            let sig = prec.max(1);
            // Round to `sig` significant digits first via scientific notation so
            // rounding-induced exponent bumps (e.g. `999.9` with `.3g` -> `1e+03`)
            // match Python 3 verbatim.
            let sci = format!("{mag:.p$e}", p = sig - 1);
            let exp: i32 = sci
                .split_once('e')
                .and_then(|(_, e)| e.parse::<i32>().ok())
                .unwrap_or(0);
            if exp < -4 || exp >= sig as i32 {
                let raw = if upper {
                    format!("{mag:.p$E}", p = sig - 1)
                } else {
                    sci
                };
                let norm = normalize_exp(raw, upper);
                let m = if upper { 'E' } else { 'e' };
                let (mant, rest) = norm.split_once(m).unwrap();
                if spec.alt {
                    if mant.contains('.') {
                        norm
                    } else {
                        format!("{mant}.{m}{rest}")
                    }
                } else {
                    let trimmed = if mant.contains('.') {
                        mant.trim_end_matches('0').trim_end_matches('.')
                    } else {
                        mant
                    };
                    format!("{trimmed}{m}{rest}")
                }
            } else {
                let frac = (sig as i32 - 1 - exp).max(0) as usize;
                let s = format!("{mag:.frac$}");
                if spec.alt {
                    if s.contains('.') { s } else { format!("{s}.") }
                } else if !s.contains('.') {
                    s
                } else {
                    s.trim_end_matches('0').trim_end_matches('.').to_string()
                }
            }
        }
        _ => unreachable!(),
    };
    match spec.grouping {
        Some(sep) => {
            // Grouping applies ONLY to the integer digits before `.`, `e`/`E`, or `%`.
            let split_idx = body.find(|c: char| !c.is_ascii_digit()).unwrap_or(body.len());
            let (int_digits, suffix) = body.split_at(split_idx);
            Ok(group_and_zero_pad(pfx, int_digits, suffix, sep, 3, spec))
        }
        None => Ok(apply_alignment(pfx, &body, spec, true)),
    }
}

fn format_str(s: &str, spec: FormatSpec) -> Result<String, String> {
    if let Some(t) = spec.ty {
        if t != 's' {
            return Err(format!("format type `{t}` not supported for String"));
        }
    }
    if spec.sign.is_some() || spec.alt || spec.zero_pad || spec.grouping.is_some() {
        return Err("numeric format flags not allowed on String".into());
    }
    let truncated: String = match spec.precision {
        Some(max_chars) => s.chars().take(max_chars).collect(),
        None => s.to_string(),
    };
    Ok(apply_alignment("", &truncated, spec, false))
}

pub fn validate_spec(spec: FormatSpec, kind: FmtTypeKind) -> Result<(), String> {
    match kind {
        FmtTypeKind::Int => {
            if let Some('f' | 'e' | 'E' | 'g' | 'G' | '%') = spec.ty {
                return validate_spec(spec, FmtTypeKind::Float);
            }
            if spec.precision.is_some() {
                return Err("precision not allowed on integer format".into());
            }
            let ty = spec.ty.unwrap_or('d');
            if !matches!(ty, 'd' | 'x' | 'X' | 'b' | 'o') {
                return Err(format!("format type `{ty}` not supported for Int"));
            }
            if spec.grouping == Some(',') && ty != 'd' {
                return Err("`,` grouping is only valid for decimal formats".into());
            }
            Ok(())
        }
        FmtTypeKind::Float => {
            if matches!(spec.ty, Some('d' | 'x' | 'X' | 'b' | 'o' | 's')) {
                return Err(format!("format type `{}` not supported for Float", spec.ty.unwrap()));
            }
            Ok(())
        }
        FmtTypeKind::Str => {
            if let Some(t) = spec.ty {
                if t != 's' {
                    return Err(format!("format type `{t}` not supported for String"));
                }
            }
            if spec.sign.is_some() || spec.alt || spec.zero_pad || spec.grouping.is_some() {
                return Err("numeric format flags not allowed on String".into());
            }
            Ok(())
        }
        FmtTypeKind::Unknown => {
            validate_spec(spec, FmtTypeKind::Int)?;
            validate_spec(spec, FmtTypeKind::Float)?;
            validate_spec(spec, FmtTypeKind::Str)?;
            Ok(())
        }
    }
}

pub fn validate_spec_str(spec_str: &str, kind: FmtTypeKind) -> Result<(), String> {
    let spec = parse_format_spec(spec_str)?;
    validate_spec(spec, kind)
}

pub fn format_value(val: FmtVal<'_>, spec_str: &str) -> Result<String, String> {
    let spec = parse_format_spec(spec_str)?;
    let kind = match val {
        FmtVal::Int(_) | FmtVal::UInt(_) => FmtTypeKind::Int,
        FmtVal::Float(_) => FmtTypeKind::Float,
        FmtVal::Str(_) | FmtVal::Bool(_) => FmtTypeKind::Str,
    };
    validate_spec(spec, kind)?;
    match val {
        FmtVal::Int(n) => format_int(n, spec),
        FmtVal::UInt(n) => format_uint(n, spec),
        FmtVal::Float(x) => format_float(x, spec),
        FmtVal::Str(s) => format_str(s, spec),
        FmtVal::Bool(b) => format_str(if b { "true" } else { "false" }, spec),
    }
}

/// Split an interpolation `{expr:spec}` at a top-level single `:` (ignoring `::`,
/// nested brackets `()[]{}` and string literals).
pub fn split_interp_format_spec(src: &str, span: Span) -> Option<(Span, Span)> {
    let bytes = &src.as_bytes()[..span.end];
    let mut i = span.start;
    let mut depth = 0i32;
    while i < span.end {
        match bytes[i] {
            b'r' => match crate::lexer::try_skip_raw_string(bytes, i, span.start) {
                Some(Ok(next)) => i = next,
                Some(Err(_)) => return None,
                None => i += 1,
            },
            b'"' => match crate::lexer::skip_string(bytes, i, 0) {
                Ok(next) => i = next,
                Err(_) => return None,
            },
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn int_formats() {
        assert_eq!(format_value(FmtVal::Int(42), "04d").unwrap(), "0042");
        assert_eq!(format_value(FmtVal::Int(-5), "04d").unwrap(), "-005");
        assert_eq!(format_value(FmtVal::Int(i64::MIN), "d").unwrap(), "-9223372036854775808");
        assert_eq!(format_value(FmtVal::Int(1_234_567), ",").unwrap(), "1,234,567");
        assert_eq!(format_value(FmtVal::Int(42), "#06x").unwrap(), "0x002a");
        assert_eq!(format_value(FmtVal::Int(10), "b").unwrap(), "1010");
        assert_eq!(format_value(FmtVal::Int(7), "+d").unwrap(), "+7");
        assert_eq!(format_value(FmtVal::Int(7), ">5").unwrap(), "    7");
        assert_eq!(format_value(FmtVal::Int(7), "*^5").unwrap(), "**7**");
    }

    #[test]
    fn float_formats() {
        assert_eq!(format_value(FmtVal::Float(0.123456), ".4f").unwrap(), "0.1235");
        assert_eq!(format_value(FmtVal::Float(-0.0), ".2f").unwrap(), "-0.00");
        assert_eq!(format_value(FmtVal::Float(0.125), ".1%").unwrap(), "12.5%");
        assert_eq!(format_value(FmtVal::Float(1234.5), ".2e").unwrap(), "1.23e+03");
        assert_eq!(format_value(FmtVal::Float(0.00123), ".2E").unwrap(), "1.23E-03");
        assert_eq!(format_value(FmtVal::Float(1234567.89), ",.2f").unwrap(), "1,234,567.89");
        assert_eq!(format_value(FmtVal::Float(f64::NAN), ".2f").unwrap(), "NaN");
        assert_eq!(format_value(FmtVal::Float(f64::INFINITY), "+.2f").unwrap(), "+inf");
        assert_eq!(format_value(FmtVal::Float(f64::NEG_INFINITY), ".2f").unwrap(), "-inf");
        assert_eq!(format_value(FmtVal::Float(123.456), ".4g").unwrap(), "123.5");
        assert_eq!(format_value(FmtVal::Float(123456.0), ".3g").unwrap(), "1.23e+05");
    }

    #[test]
    fn python_edge_cases() {
        // Sol L2 edge case 1: zero-padded grouped integers avoid leading separator.
        assert_eq!(format_value(FmtVal::Int(1234), "010,d").unwrap(), "00,001,234");
        assert_eq!(format_value(FmtVal::Int(1234), "09,d").unwrap(), "0,001,234");
        assert_eq!(format_value(FmtVal::Int(1234), "08,d").unwrap(), "0,001,234");
        assert_eq!(format_value(FmtVal::Int(1234), "07,d").unwrap(), "001,234");
        assert_eq!(format_value(FmtVal::Int(-1234), "010,d").unwrap(), "-0,001,234");
        assert_eq!(format_value(FmtVal::Int(42), "#010_x").unwrap(), "0x000_002a");
        assert_eq!(format_value(FmtVal::Int(42), "#07_x").unwrap(), "0x0_002a");
        assert_eq!(format_value(FmtVal::Float(1234.5), "012,.2f").unwrap(), "0,001,234.50");
        assert_eq!(format_value(FmtVal::Float(1234.5), "011,.2f").unwrap(), "0,001,234.50");

        // Sol L2 edge case 2: `.g` rounding that bumps exponent switches to scientific notation.
        assert_eq!(format_value(FmtVal::Float(999.9), ".3g").unwrap(), "1e+03");
        assert_eq!(format_value(FmtVal::Float(999.9), "#.3g").unwrap(), "1.00e+03");
        assert_eq!(format_value(FmtVal::Float(999.99), ".4g").unwrap(), "1000");
        assert_eq!(format_value(FmtVal::Float(999.99), "#.4g").unwrap(), "1000.");
        assert_eq!(format_value(FmtVal::Float(0.00009999), ".3g").unwrap(), "0.0001");
        assert_eq!(format_value(FmtVal::Float(0.00009999), "#.3g").unwrap(), "0.000100");

        // Sol L2 edge case 3: grouping only applies to mantissa integer digits before `e`/`E`.
        assert_eq!(format_value(FmtVal::Float(1.0), ",.0e").unwrap(), "1e+00");
        assert_eq!(format_value(FmtVal::Float(1.0), ",.0E").unwrap(), "1E+00");
        assert_eq!(format_value(FmtVal::Float(1.0), "010,.0e").unwrap(), "00,001e+00");

        // Sol re-audit: wide U64 grouped zero-pad & explicit align + zero-pad
        assert_eq!(
            format_value(FmtVal::UInt(u64::MAX), "030,d").unwrap(),
            "00,018,446,744,073,709,551,615"
        );
        assert_eq!(format_value(FmtVal::Int(1234), ">08d").unwrap(), "00001234");
        assert_eq!(format_value(FmtVal::Int(-5), ">08d").unwrap(), "000000-5");
        assert_eq!(format_value(FmtVal::Int(1234), "<08d").unwrap(), "12340000");
        assert_eq!(format_value(FmtVal::Int(1234), "^08d").unwrap(), "00123400");
        assert_eq!(format_value(FmtVal::Int(1234), ">010,d").unwrap(), "000001,234");
        assert_eq!(format_value(FmtVal::Float(12.5), ">08.1f").unwrap(), "000012.5");
        assert_eq!(format_value(FmtVal::Str("hi"), "0>8s").unwrap(), "000000hi");
    }

    #[test]
    fn string_and_error_formats() {
        assert_eq!(format_value(FmtVal::Str("hi"), ">5").unwrap(), "   hi");
        assert_eq!(format_value(FmtVal::Str("hello"), ".3").unwrap(), "hel");
        assert_eq!(format_value(FmtVal::Str("héllo"), ".2").unwrap(), "hé");
        assert_eq!(format_value(FmtVal::Bool(true), "^6").unwrap(), " true ");
        assert!(format_value(FmtVal::Str("hi"), ".4f").is_err());
        assert!(format_value(FmtVal::Int(1), ".2d").is_err());
        assert!(format_value(FmtVal::Float(1.0), "d").is_err());
        assert!(parse_format_spec("").is_err());
        assert!(parse_format_spec("Int").is_err());
    }
}
