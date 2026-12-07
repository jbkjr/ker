//! Builtin primitive operations (`str::*`, `array::*`, `dict::*`,
//! `sorted_dict::*`, `math`, `fmt_spec`, numeric ops) and host effect
//! dispatch glue.

use std::cmp::Ordering;
use std::rc::Rc;

use crate::core_ir::{Atom, BuiltinOp, CmpOp, EffectDef, NumOp, ScalarKind};
use crate::host::{DirValue, HostIoError, IoKind};

use super::machine::{Machine, R};
use super::trap::{EvalError, TrapCategory};
use super::value::{compare, key_cmp, show, show_float, Value};

/// Format a `U64` above `i64::MAX` with a Python format spec (the integer
/// rules of `fmt_spec::format_value`, on the unsigned magnitude).
fn format_wide_u64(n: u64, spec_str: &str) -> Result<String, String> {
    use crate::fmt_spec::{Align, Sign};
    let spec = crate::fmt_spec::parse_format_spec(spec_str)?;
    if let Some('f' | 'e' | 'E' | 'g' | 'G' | '%') = spec.ty {
        return crate::fmt_spec::format_value(crate::fmt_spec::FmtVal::Float(n as f64), spec_str);
    }
    if spec.precision.is_some() {
        return Err("precision not allowed on integer format".into());
    }
    let ty = spec.ty.unwrap_or('d');
    let (base, raw, group_len) = match ty {
        'd' => ("", format!("{n}"), 3),
        'x' => (if spec.alt { "0x" } else { "" }, format!("{n:x}"), 4),
        'X' => (if spec.alt { "0X" } else { "" }, format!("{n:X}"), 4),
        'b' => (if spec.alt { "0b" } else { "" }, format!("{n:b}"), 4),
        'o' => (if spec.alt { "0o" } else { "" }, format!("{n:o}"), 4),
        _ => return Err(format!("format type `{ty}` not supported for Int")),
    };
    let digits = match spec.grouping {
        Some(',') if ty != 'd' => return Err("`,` grouping is only valid for decimal formats".into()),
        Some(sep) => {
            let lead = raw.len() % group_len;
            let mut out = String::from(&raw[..lead]);
            for (i, chunk) in raw.as_bytes()[lead..].chunks(group_len).enumerate() {
                if lead > 0 || i > 0 {
                    out.push(sep);
                }
                out.push_str(std::str::from_utf8(chunk).unwrap_or_default());
            }
            out
        }
        None => raw,
    };
    let sign = match spec.sign {
        Some(Sign::Plus) => "+",
        Some(Sign::Space) => " ",
        _ => "",
    };
    let body = format!("{sign}{base}{digits}");
    let pad = spec.width.unwrap_or(0).saturating_sub(body.chars().count());
    if pad == 0 {
        return Ok(body);
    }
    if spec.zero_pad && spec.align.is_none() && spec.fill.is_none() {
        return Ok(format!("{sign}{base}{}{digits}", "0".repeat(pad)));
    }
    let fill = spec.fill.unwrap_or(' ').to_string();
    Ok(match spec.align.unwrap_or(Align::Right) {
        Align::Left => format!("{body}{}", fill.repeat(pad)),
        Align::Right => format!("{}{body}", fill.repeat(pad)),
        Align::Center => format!("{}{body}{}", fill.repeat(pad / 2), fill.repeat(pad - pad / 2)),
    })
}

impl<'p, 'h> Machine<'p, 'h> {
    // ---- host effects ---------------------------------------------------

    pub(super) fn host_op(&mut self, e: &'p EffectDef, op: u32, args: Vec<Value<'p>>) -> R<Value<'p>> {
        let ename = e.name.rsplit("::").next().unwrap_or(&e.name);
        let oname = e.ops.get(op as usize).map(|o| o.name.as_str()).unwrap_or("?");
        let str_arg = |i: usize| -> Option<Rc<str>> {
            match args.get(i) {
                Some(Value::Str(s)) => Some(s.clone()),
                _ => None,
            }
        };
        let int_arg = |i: usize| -> Option<i64> {
            match args.get(i) {
                Some(Value::Int(n)) => Some(*n),
                _ => None,
            }
        };
        let bad = |m: &Self| m.internal(format!("`{}.{}` received arguments of the wrong type", ename, oname));
        match (ename, oname) {
            ("Stdout", "println") => {
                let s = str_arg(0).ok_or_else(|| bad(self))?;
                self.host.println(&s);
                Ok(Value::Unit)
            }
            ("Stdout", "print") => {
                let s = str_arg(0).ok_or_else(|| bad(self))?;
                self.host.print(&s);
                Ok(Value::Unit)
            }
            ("Stderr", "eprintln") => {
                let s = str_arg(0).ok_or_else(|| bad(self))?;
                self.host.eprint(&format!("{}\n", s));
                Ok(Value::Unit)
            }
            ("Stderr", "eprint") => {
                let s = str_arg(0).ok_or_else(|| bad(self))?;
                self.host.eprint(&s);
                Ok(Value::Unit)
            }
            ("Stdin", "read_line") => match self.host.read_line() {
                Ok(line) => Ok(Value::Str(Rc::from(line))),
                Err(m) => Err(self.trap(TrapCategory::Io, "E_IO", m)),
            },
            ("RuntimeStats", "bench_reset_stats") => {
                self.bench_mark = self.stats;
                self.host.bench_reset_stats();
                Ok(Value::Unit)
            }
            ("RuntimeStats", "bench_report_stats") => {
                let label = str_arg(0).ok_or_else(|| bad(self))?;
                let stats = self.stats.since(&self.bench_mark);
                self.host.bench_report_stats(&label, &stats);
                Ok(Value::Unit)
            }
            ("ReadFS", "read_file") => {
                let p = str_arg(0).ok_or_else(|| bad(self))?;
                let r = self.host.read_file(&p).map(|s| Value::Str(Rc::from(s)));
                self.io_result(r, &p)
            }
            ("WriteFS", "write_file") => {
                let (p, c) = (str_arg(0).ok_or_else(|| bad(self))?, str_arg(1).ok_or_else(|| bad(self))?);
                let r = self.host.write_file(&p, &c).map(|()| Value::Unit);
                self.io_result(r, &p)
            }
            ("Clock", "now_ms") => Ok(Value::Int(self.host.now_ms())),
            ("Rand", "uniform") => Ok(Value::Float(self.host.uniform())),
            ("Rand", "rand_int") => {
                let (lo, hi) = (int_arg(0).ok_or_else(|| bad(self))?, int_arg(1).ok_or_else(|| bad(self))?);
                if lo > hi {
                    return Err(self.trap(TrapCategory::Bounds, "E_TRAP_BOUNDS", format!("rand_int({}, {}): the range is empty (lo > hi).", lo, hi)));
                }
                Ok(Value::Int(self.host.rand_int(lo, hi)))
            }
            _ => Err(self.trap(TrapCategory::UnhandledEffect, "E_UNHANDLED_EFFECT", format!("the runtime does not provide `{}.{}`", e.name, oname))),
        }
    }

    // ---- builtins -------------------------------------------------------

    fn int(&self, v: &Value) -> R<i64> {
        match v {
            Value::Int(n) => Ok(*n),
            _ => Err(self.internal("expected an Int")),
        }
    }

    fn float(&self, v: &Value) -> R<f64> {
        match v {
            Value::Float(x) => Ok(*x),
            _ => Err(self.internal("expected a Float")),
        }
    }

    fn string(&self, v: &Value) -> R<Rc<str>> {
        match v {
            Value::Str(s) => Ok(s.clone()),
            _ => Err(self.internal("expected a String")),
        }
    }

    fn array(&self, v: Value<'p>) -> R<Rc<Vec<Value<'p>>>> {
        match v {
            Value::Array(a) => Ok(a),
            _ => Err(self.internal("expected an Array")),
        }
    }

    fn checked(&self, r: Option<i64>, what: impl FnOnce() -> String) -> R<Value<'p>> {
        match r {
            Some(n) => Ok(Value::Int(n)),
            None => Err(self.trap(TrapCategory::Arithmetic, "E_TRAP_OVERFLOW", format!("Integer overflow: {} does not fit in a 64-bit Int.", what()))),
        }
    }

    fn div_zero(&self, what: String) -> EvalError {
        self.trap(TrapCategory::Arithmetic, "E_TRAP_DIV_ZERO", format!("Division by zero: {}.", what))
    }

    fn index(&self, i: i64, len: usize, what: &str) -> R<usize> {
        if i < 0 || i as u64 >= len as u64 {
            Err(self.trap(TrapCategory::Bounds, "E_TRAP_BOUNDS", format!("{}: index {} is out of bounds for length {}.", what, i, len)))
        } else {
            Ok(i as usize)
        }
    }

    fn shift(&self, n: i64, what: &str) -> R<u32> {
        if (0..64).contains(&n) {
            Ok(n as u32)
        } else {
            Err(self.trap(TrapCategory::Bounds, "E_TRAP_SHIFT", format!("{}: shift amount {} is outside 0..64.", what, n)))
        }
    }

    fn option(&self, v: Option<Value<'p>>) -> R<Value<'p>> {
        let Some(ty) = self.option_ty else { return Err(self.internal("std Option is missing")) };
        Ok(match v {
            Some(v) => Value::Ctor(ty, 1, Rc::from(vec![v])),
            None => Value::Ctor(ty, 0, self.empty.clone()),
        })
    }

    pub(super) fn builtin(&mut self, op: BuiltinOp, args: &'p [Atom], mv: Option<&[u32]>) -> R<Value<'p>> {
        use BuiltinOp::*;
        let mut operands: [Value<'p>; 3] = Default::default();
        for (i, x) in args.iter().enumerate().take(3) {
            operands[i] = self.arg(x, mv);
        }
        let [a, b, c] = operands;
        Ok(match op {
            IntAdd => {
                let (x, y) = (self.int(&a)?, self.int(&b)?);
                self.checked(x.checked_add(y), || format!("{} + {}", x, y))?
            }
            IntSub => {
                let (x, y) = (self.int(&a)?, self.int(&b)?);
                self.checked(x.checked_sub(y), || format!("{} - {}", x, y))?
            }
            IntMul => {
                let (x, y) = (self.int(&a)?, self.int(&b)?);
                self.checked(x.checked_mul(y), || format!("{} * {}", x, y))?
            }
            IntNeg => {
                let x = self.int(&a)?;
                self.checked(x.checked_neg(), || format!("-({})", x))?
            }
            IntQuot => {
                let (x, y) = (self.int(&a)?, self.int(&b)?);
                if y == 0 {
                    return Err(self.div_zero(format!("quot({}, 0)", x)));
                }
                self.checked(x.checked_div(y), || format!("quot({}, {})", x, y))?
            }
            IntRem => {
                let (x, y) = (self.int(&a)?, self.int(&b)?);
                if y == 0 {
                    return Err(self.div_zero(format!("rem({}, 0)", x)));
                }
                Value::Int(x.wrapping_rem(y))
            }
            WrappingAdd => Value::Int(self.int(&a)?.wrapping_add(self.int(&b)?)),
            WrappingSub => Value::Int(self.int(&a)?.wrapping_sub(self.int(&b)?)),
            WrappingMul => Value::Int(self.int(&a)?.wrapping_mul(self.int(&b)?)),
            BitXor => Value::Int(self.int(&a)? ^ self.int(&b)?),
            BitAnd => Value::Int(self.int(&a)? & self.int(&b)?),
            BitShr => {
                let (x, n) = (self.int(&a)?, self.int(&b)?);
                let n = self.shift(n, "bit_shr")?;
                Value::Int(((x as u64) >> n) as i64)
            }
            BitShl => {
                let (x, n) = (self.int(&a)?, self.int(&b)?);
                let n = self.shift(n, "bit_shl")?;
                Value::Int(((x as u64) << n) as i64)
            }
            FloatAdd => Value::Float(self.float(&a)? + self.float(&b)?),
            FloatSub => Value::Float(self.float(&a)? - self.float(&b)?),
            FloatMul => Value::Float(self.float(&a)? * self.float(&b)?),
            FloatDiv => Value::Float(self.float(&a)? / self.float(&b)?),
            FloatNeg => Value::Float(-self.float(&a)?),
            Sqrt => Value::Float(self.float(&a)?.sqrt()),
            Exp => Value::Float(self.float(&a)?.exp()),
            Log => Value::Float(self.float(&a)?.ln()),
            ToFloat => Value::Float(self.int(&a)? as f64),
            ToInt => {
                let x = self.float(&a)?;
                let t = x.trunc();
                if t.is_nan() || !(-9_223_372_036_854_775_808.0..9_223_372_036_854_775_808.0).contains(&t) {
                    return Err(self.trap(TrapCategory::Conversion, "E_TRAP_CONVERSION", format!("to_int({}): the value is NaN or outside the Int range.", show_float(x))));
                }
                Value::Int(t as i64)
            }
            Approx => {
                let (x, y, tol) = (self.float(&a)?, self.float(&b)?, self.float(&c)?);
                Value::Bool((x - y).abs() <= tol)
            }
            Compare(cmp) => {
                let o = if self.core.is_empty() { compare(&a, &b, false) } else { self.compare_hooked(&a, &b, matches!(cmp, CmpOp::Eq | CmpOp::Ne))? };
                Value::Bool(match cmp {
                    CmpOp::Eq => o == Some(Ordering::Equal),
                    CmpOp::Ne => o != Some(Ordering::Equal),
                    CmpOp::Lt => o == Some(Ordering::Less),
                    CmpOp::Le => matches!(o, Some(Ordering::Less | Ordering::Equal)),
                    CmpOp::Gt => o == Some(Ordering::Greater),
                    CmpOp::Ge => matches!(o, Some(Ordering::Greater | Ordering::Equal)),
                })
            }
            TotalCmp => {
                let o = if self.core.is_empty() { key_cmp(&a, &b) } else { self.total_cmp_hooked(&a, &b)? };
                let Some(ty) = self.ordering_ty else { return Err(self.internal("std Ordering is missing")) };
                let tag = match o {
                    Ordering::Less => 0,
                    Ordering::Equal => 1,
                    Ordering::Greater => 2,
                };
                Value::Ctor(ty, tag, self.empty.clone())
            }
            Show if !self.core.is_empty() => {
                let v = self.shown(&a)?;
                Value::Str(Rc::from(show(self.prog, &v)))
            }
            Show => Value::Str(Rc::from(show(self.prog, &a))),
            StrConcat => {
                let (x, y) = (self.string(&a)?, self.string(&b)?);
                let mut s = String::with_capacity(x.len() + y.len());
                s.push_str(&x);
                s.push_str(&y);
                Value::Str(Rc::from(s))
            }
            StrStartsWith => Value::Bool(self.string(&a)?.starts_with(&*self.string(&b)?)),
            StrEndsWith => Value::Bool(self.string(&a)?.ends_with(&*self.string(&b)?)),
            StrContains => Value::Bool(self.string(&a)?.contains(&*self.string(&b)?)),
            StrTrim => Value::Str(Rc::from(self.string(&a)?.trim())),
            StrSplit => {
                let (s, sep) = (self.string(&a)?, self.string(&b)?);
                if sep.is_empty() {
                    return Err(self.trap(TrapCategory::Bounds, "E_TRAP_EMPTY_SEPARATOR", "str::split: the separator is empty."));
                }
                self.stats.allocs += 1;
                Value::Array(Rc::new(s.split(&*sep).map(|p| Value::Str(Rc::from(p))).collect()))
            }
            StrJoin => {
                let xs = self.array(a)?;
                let sep = self.string(&b)?;
                let mut parts = Vec::with_capacity(xs.len());
                for x in xs.iter() {
                    parts.push(self.string(x)?);
                }
                Value::Str(Rc::from(parts.iter().map(|p| &**p).collect::<Vec<&str>>().join(&*sep)))
            }
            ParseInt => {
                let s = self.string(&a)?;
                self.option(s.trim().parse::<i64>().ok().map(Value::Int))?
            }
            ParseFloat => {
                let s = self.string(&a)?;
                self.option(s.trim().parse::<f64>().ok().map(Value::Float))?
            }
            StrSlice => {
                let s = self.string(&a)?;
                let (start, end) = (self.int(&b)?, self.int(&c)?);
                let n = s.chars().count() as i64;
                if start < 0 || end < start || end > n {
                    return Err(self.trap(TrapCategory::Bounds, "E_TRAP_BOUNDS", format!("str::slice: range [{}, {}) is out of bounds for a string of {} characters.", start, end, n)));
                }
                let byte = |ci: i64| s.char_indices().nth(ci as usize).map(|(b, _)| b).unwrap_or(s.len());
                let (bs, be) = (byte(start), byte(end));
                Value::Str(Rc::from(&s[bs..be]))
            }
            ArrayConcat => {
                let x = self.array(a)?;
                let y = self.array(b)?;
                let mut v = Rc::try_unwrap(x).unwrap_or_else(|rc| (*rc).clone());
                v.extend(y.iter().cloned());
                self.stats.allocs += 1;
                Value::Array(Rc::new(v))
            }
            ArrayLen => Value::Int(self.array(a)?.len() as i64),
            ArrayGet => {
                let arr = self.array(a)?;
                let i = self.index(self.int(&b)?, arr.len(), "array access")?;
                arr[i].clone()
            }
            ArraySet => {
                let mut arr = self.array(a)?;
                let i = self.index(self.int(&b)?, arr.len(), "set")?;
                Rc::make_mut(&mut arr)[i] = c;
                Value::Array(arr)
            }
            ArrayPush => {
                let mut arr = self.array(a)?;
                Rc::make_mut(&mut arr).push(b);
                Value::Array(arr)
            }
            Range => {
                let (lo, hi) = (self.int(&a)?, self.int(&b)?);
                let len = (hi as i128 - lo as i128).max(0);
                if len > (1 << 28) {
                    return Err(self.trap(TrapCategory::Bounds, "E_TRAP_BOUNDS", format!("range({}, {}) would have {} elements (the limit is 2^28).", lo, hi, len)));
                }
                self.stats.allocs += 1;
                Value::Array(Rc::new((lo..hi.max(lo)).map(Value::Int).collect()))
            }
            Sum => {
                let arr = self.array(a)?;
                let mut s = 0.0;
                for x in arr.iter() {
                    s += self.float(x)?;
                }
                Value::Float(s)
            }
            Dot => {
                let (x, y) = (self.array(a)?, self.array(b)?);
                if x.len() != y.len() {
                    return Err(self.trap(TrapCategory::Bounds, "E_TRAP_BOUNDS", format!("dot: the arrays have different lengths ({} and {}).", x.len(), y.len())));
                }
                let mut s = 0.0;
                for (p, q) in x.iter().zip(y.iter()) {
                    s += self.float(p)? * self.float(q)?;
                }
                Value::Float(s)
            }
            Scale => {
                let k = self.float(&a)?;
                let arr = self.array(b)?;
                let mut out = Vec::with_capacity(arr.len());
                for x in arr.iter() {
                    out.push(Value::Float(k * self.float(x)?));
                }
                self.stats.allocs += 1;
                Value::Array(Rc::new(out))
            }
            Num(op, kind) => self.num(op, kind, a, b)?,
            StrByteLen => Value::Int(self.string(&a)?.len() as i64),
            StrCharLen => Value::Int(self.string(&a)?.chars().count() as i64),
            StrChars => {
                let s = self.string(&a)?;
                self.stats.allocs += 1;
                Value::Array(Rc::new(s.chars().map(|c| Value::Str(Rc::from(c.to_string()))).collect()))
            }
            FormatSpec => {
                let spec = self.string(&b)?;
                let shown;
                let formatted = match &a {
                    // Above `i64::MAX` an `Int` would wrap negative (Sol M3):
                    // format the unsigned magnitude here. (Post-merge glue:
                    // a `FmtVal::UInt(u64)` in `fmt_spec.rs` replaces
                    // `format_wide_u64`.)
                    Value::U64(n) if *n > i64::MAX as u64 => format_wide_u64(*n, &spec),
                    _ => {
                        let fv = match &a {
                            Value::Int(n) => crate::fmt_spec::FmtVal::Int(*n),
                            Value::U64(n) => crate::fmt_spec::FmtVal::Int(*n as i64),
                            Value::Float(x) => crate::fmt_spec::FmtVal::Float(*x),
                            Value::F32(x) => crate::fmt_spec::FmtVal::Float(*x as f64),
                            Value::Bool(b) => crate::fmt_spec::FmtVal::Bool(*b),
                            Value::Str(s) => crate::fmt_spec::FmtVal::Str(s),
                            other => {
                                shown = show(self.prog, other);
                                crate::fmt_spec::FmtVal::Str(&shown)
                            }
                        };
                        crate::fmt_spec::format_value(fv, &spec)
                    }
                };
                match formatted {
                    Ok(s) => Value::Str(Rc::from(s)),
                    Err(m) => return Err(self.trap(TrapCategory::Conversion, "E_FORMAT_SPEC", m)),
                }
            }
            DebugTrace => {
                let label = self.string(&a)?;
                let line = format!("[debug_trace] {}: {}\n", label, show(self.prog, &b));
                self.host.eprint(&line);
                b
            }
            OpenReadDir | OpenWriteDir => {
                let path = self.string(&a)?;
                let p = std::path::Path::new(&*path);
                let d = if op == OpenReadDir { crate::os_fs::ReadDir::open(p).map(DirValue::Read) } else { crate::os_fs::WriteDir::open(p).map(DirValue::Write) };
                // `Err(IoError)` on failure: the lowering throws it.
                let r = d.map(|d| Value::Dir(Rc::new(d))).map_err(|e| {
                    let mut he = HostIoError::from_os_fs(&e, &path);
                    if he.kind == IoKind::PathEscape {
                        // The root itself may be any path.
                        he.kind = IoKind::InvalidInput;
                    }
                    he.message = format!("cannot open directory: {}", he.message);
                    he
                });
                self.io_result(r, &path)?
            }
            FloorMod => {
                let (x, y) = (self.int(&a)?, self.int(&b)?);
                if y == 0 {
                    return Err(self.div_zero(format!("{} % 0", x)));
                }
                let r = x.wrapping_rem(y);
                Value::Int(if r != 0 && ((r < 0) != (y < 0)) { r + y } else { r })
            }
        })
    }

    /// Fixed-width scalar arithmetic: checked ops trap outside the type's
    /// range (`E_TRAP_OVERFLOW`); `wrapping_*` wrap; `checked_*` return an
    /// `Option`; `saturating_*` clamp.
    fn num(&self, op: NumOp, kind: ScalarKind, a: Value<'p>, b: Value<'p>) -> R<Value<'p>> {
        if kind.is_float() {
            let f = |v: &Value| -> R<f64> {
                match v {
                    Value::Float(x) => Ok(*x),
                    Value::F32(x) => Ok(*x as f64),
                    Value::Int(n) => Ok(*n as f64),
                    _ => Err(self.internal("expected a float")),
                }
            };
            let r = match op {
                NumOp::FromInt => f(&a)?,
                NumOp::FromFloat => f(&a)?,
                NumOp::Neg => -f(&a)?,
                NumOp::Sqrt => f(&a)?.sqrt(),
                NumOp::Exp => f(&a)?.exp(),
                NumOp::Log => f(&a)?.ln(),
                NumOp::Add | NumOp::WrappingAdd | NumOp::SaturatingAdd => f(&a)? + f(&b)?,
                NumOp::Sub | NumOp::WrappingSub | NumOp::SaturatingSub => f(&a)? - f(&b)?,
                NumOp::Mul | NumOp::WrappingMul | NumOp::SaturatingMul => f(&a)? * f(&b)?,
                NumOp::Div => f(&a)? / f(&b)?,
                NumOp::CheckedAdd | NumOp::CheckedSub | NumOp::CheckedMul => return Err(self.internal("checked arithmetic on a float")),
            };
            return Ok(if kind == ScalarKind::F32 { Value::F32(r as f32) } else { Value::Float(r) });
        }
        let i = |v: &Value| -> R<i128> {
            match v {
                Value::Int(n) => Ok(*n as i128),
                Value::U64(n) => Ok(*n as i128),
                Value::Float(x) if x.fract() == 0.0 => Ok(*x as i128),
                _ => Err(self.internal("expected an integer")),
            }
        };
        let (lo, hi) = kind.int_range();
        let width: u32 = match kind {
            ScalarKind::I8 | ScalarKind::U8 => 8,
            ScalarKind::I16 | ScalarKind::U16 => 16,
            ScalarKind::I32 | ScalarKind::U32 => 32,
            _ => 64,
        };
        let signed = lo < 0;
        let wrap = |r: i128| -> i128 {
            let m = 1i128 << width;
            let mut x = r.rem_euclid(m);
            if signed && x > hi {
                x -= m;
            }
            x
        };
        let make = |r: i128| -> Value<'p> {
            if kind == ScalarKind::U64 {
                Value::U64(r as u64)
            } else {
                Value::Int(r as i64)
            }
        };
        let exact = |r: Option<i128>, what: &str| -> R<Value<'p>> {
            match r {
                Some(r) if r >= lo && r <= hi => Ok(make(r)),
                _ => Err(self.trap(TrapCategory::Arithmetic, "E_TRAP_OVERFLOW", format!("Integer overflow: {} does not fit in {}.", what, kind.name()))),
            }
        };
        match op {
            NumOp::FromInt | NumOp::FromFloat => {
                let x = i(&a)?;
                exact(Some(x), &x.to_string())
            }
            NumOp::Neg => {
                let x = i(&a)?;
                exact(Some(-x), &format!("-({})", x))
            }
            NumOp::Add | NumOp::Sub | NumOp::Mul | NumOp::Div => {
                let (x, y) = (i(&a)?, i(&b)?);
                let (r, sym) = match op {
                    NumOp::Add => (x.checked_add(y), "+"),
                    NumOp::Sub => (x.checked_sub(y), "-"),
                    NumOp::Mul => (x.checked_mul(y), "*"),
                    _ => {
                        if y == 0 {
                            return Err(self.div_zero(format!("{} / 0", x)));
                        }
                        (x.checked_div(y), "/")
                    }
                };
                exact(r, &format!("{} {} {}", x, sym, y))
            }
            NumOp::WrappingAdd => Ok(make(wrap(i(&a)? + i(&b)?))),
            NumOp::WrappingSub => Ok(make(wrap(i(&a)? - i(&b)?))),
            NumOp::WrappingMul => Ok(make(wrap(i(&a)?.wrapping_mul(i(&b)?)))),
            NumOp::CheckedAdd | NumOp::CheckedSub | NumOp::CheckedMul => {
                let (x, y) = (i(&a)?, i(&b)?);
                let r = match op {
                    NumOp::CheckedAdd => x.checked_add(y),
                    NumOp::CheckedSub => x.checked_sub(y),
                    _ => x.checked_mul(y),
                };
                self.option(r.filter(|r| *r >= lo && *r <= hi).map(make))
            }
            NumOp::SaturatingAdd | NumOp::SaturatingSub | NumOp::SaturatingMul => {
                let (x, y) = (i(&a)?, i(&b)?);
                let r = match op {
                    NumOp::SaturatingAdd => x.saturating_add(y),
                    NumOp::SaturatingSub => x.saturating_sub(y),
                    _ => x.saturating_mul(y),
                };
                Ok(make(r.clamp(lo, hi)))
            }
            NumOp::Sqrt | NumOp::Exp | NumOp::Log => Err(self.internal("float operation on an integer")),
        }
    }

    /// A scoped directory-capability operation, confined by `os_fs`.
    pub(super) fn dir_op(&mut self, d: &DirValue, op: &str, args: Vec<Value<'p>>) -> R<Value<'p>> {
        let s = |i: usize| -> R<Rc<str>> {
            match args.get(i) {
                Some(Value::Str(s)) => Ok(s.clone()),
                _ => Err(self.internal(format!("`{}` received arguments of the wrong type", op))),
            }
        };
        let p = s(0)?;
        let io = |e: crate::os_fs::OsFsError| HostIoError::from_os_fs(&e, &p);
        let r = match (d, op) {
            (DirValue::Read(r), "read_at") => r.read_text(&p).map(|t| Value::Str(Rc::from(t))).map_err(io),
            (DirValue::Read(r), "list_at") => r.list_dir(&p).map(|xs| Value::Array(Rc::new(xs.into_iter().map(|x| Value::Str(Rc::from(x))).collect()))).map_err(io),
            (DirValue::Write(w), "write_at") => {
                let c = s(1)?;
                w.write_text(&p, &c).map(|_| Value::Unit).map_err(io)
            }
            _ => return Err(self.trap(TrapCategory::UnhandledEffect, "E_UNHANDLED_EFFECT", format!("this directory handle does not provide `{}`", op))),
        };
        self.io_result(r, &p)
    }

    /// A host I/O outcome as the program's `Result[_, IoError]`.
    fn io_result(&self, r: Result<Value<'p>, HostIoError>, path: &str) -> R<Value<'p>> {
        let prog = self.prog;
        let (Some(rt), Some(et), Some(kt)) = (prog.std_type("Result"), prog.std_type("IoError"), prog.std_type("IoErrorKind")) else {
            return Err(self.internal("std Result / IoError is missing"));
        };
        Ok(match r {
            Ok(v) => Value::Ctor(rt, 0, Rc::from(vec![v])),
            Err(e) => {
                let kind = Value::Ctor(kt, e.kind.tag(), self.empty.clone());
                let err = Value::Ctor(et, 0, Rc::from(vec![kind, Value::Str(Rc::from(path)), Value::Str(Rc::from(e.message))]));
                Value::Ctor(rt, 1, Rc::from(vec![err]))
            }
        })
    }
}
