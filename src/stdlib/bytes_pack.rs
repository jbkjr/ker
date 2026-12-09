//! `std::bytes`: bounds-checked packing of fixed-width numbers.
//!
//! Every integer width from I8 to U64, plus F32 and F64, in big- or
//! little-endian byte order. Packing a value that does not fit its width and
//! reading past the end of a buffer are errors, never truncation or a panic.

use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Endian {
    Big,
    Little,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Width {
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    F32,
    F64,
}

impl Width {
    pub fn size(self) -> usize {
        match self {
            Width::I8 | Width::U8 => 1,
            Width::I16 | Width::U16 => 2,
            Width::I32 | Width::U32 | Width::F32 => 4,
            Width::I64 | Width::U64 | Width::F64 => 8,
        }
    }

    pub fn is_float(self) -> bool {
        matches!(self, Width::F32 | Width::F64)
    }

    /// The integer range (inclusive) the width holds.
    pub fn range(self) -> (i128, i128) {
        match self {
            Width::I8 => (i8::MIN.into(), i8::MAX.into()),
            Width::I16 => (i16::MIN.into(), i16::MAX.into()),
            Width::I32 => (i32::MIN.into(), i32::MAX.into()),
            Width::I64 => (i64::MIN.into(), i64::MAX.into()),
            Width::U8 => (0, u8::MAX.into()),
            Width::U16 => (0, u16::MAX.into()),
            Width::U32 => (0, u32::MAX.into()),
            Width::U64 => (0, u64::MAX.into()),
            Width::F32 | Width::F64 => (0, -1),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PackError {
    /// `value` does not fit `width`.
    Range { width: Width, value: i128 },
    /// Reading `need` bytes at `offset` overruns a buffer of `len` bytes.
    Bounds { offset: usize, need: usize, len: usize },
    /// An integer operation on a float width or the reverse.
    Kind { width: Width },
}

impl PackError {
    pub fn code(&self) -> &'static str {
        match self {
            PackError::Range { .. } => "E_BYTES_RANGE",
            PackError::Bounds { .. } => "E_BYTES_BOUNDS",
            PackError::Kind { .. } => "E_BYTES_KIND",
        }
    }
}

impl fmt::Display for PackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PackError::Range { width, value } => write!(f, "error[E_BYTES_RANGE]: {value} does not fit {width:?}"),
            PackError::Bounds { offset, need, len } => write!(f, "error[E_BYTES_BOUNDS]: {need} byte(s) at offset {offset} overrun a {len}-byte buffer"),
            PackError::Kind { width } => write!(f, "error[E_BYTES_KIND]: {width:?} is the wrong kind for this operation"),
        }
    }
}

impl std::error::Error for PackError {}

fn order(bytes: &mut [u8], e: Endian) {
    if e == Endian::Little {
        bytes.reverse();
    }
}

/// Append integer `v` as `w` in byte order `e`.
pub fn pack_int(out: &mut Vec<u8>, w: Width, e: Endian, v: i128) -> Result<(), PackError> {
    if w.is_float() {
        return Err(PackError::Kind { width: w });
    }
    let (lo, hi) = w.range();
    if v < lo || v > hi {
        return Err(PackError::Range { width: w, value: v });
    }
    // Two's complement in 16 big-endian bytes; keep the low `size` bytes.
    let all = v.to_be_bytes();
    let mut b = all[16 - w.size()..].to_vec();
    order(&mut b, e);
    out.extend_from_slice(&b);
    Ok(())
}

fn take(buf: &[u8], offset: usize, n: usize) -> Result<&[u8], PackError> {
    offset.checked_add(n).filter(|&end| end <= buf.len()).map(|end| &buf[offset..end]).ok_or(PackError::Bounds { offset, need: n, len: buf.len() })
}

/// Read integer width `w` at `offset`.
pub fn unpack_int(buf: &[u8], offset: usize, w: Width, e: Endian) -> Result<i128, PackError> {
    if w.is_float() {
        return Err(PackError::Kind { width: w });
    }
    let mut b = take(buf, offset, w.size())?.to_vec();
    order(&mut b, e);
    let signed = matches!(w, Width::I8 | Width::I16 | Width::I32 | Width::I64);
    let fill = if signed && b[0] & 0x80 != 0 { 0xFF } else { 0x00 };
    let mut all = [fill; 16];
    all[16 - b.len()..].copy_from_slice(&b);
    Ok(i128::from_be_bytes(all))
}

/// Append a float as F32 (rounded) or F64.
pub fn pack_float(out: &mut Vec<u8>, w: Width, e: Endian, v: f64) -> Result<(), PackError> {
    let mut b = match w {
        Width::F32 => (v as f32).to_be_bytes().to_vec(),
        Width::F64 => v.to_be_bytes().to_vec(),
        _ => return Err(PackError::Kind { width: w }),
    };
    order(&mut b, e);
    out.extend_from_slice(&b);
    Ok(())
}

pub fn unpack_float(buf: &[u8], offset: usize, w: Width, e: Endian) -> Result<f64, PackError> {
    if !w.is_float() {
        return Err(PackError::Kind { width: w });
    }
    let mut b = take(buf, offset, w.size())?.to_vec();
    order(&mut b, e);
    Ok(match w {
        Width::F32 => f64::from(f32::from_be_bytes(b.try_into().expect("4 bytes"))),
        _ => f64::from_be_bytes(b.try_into().expect("8 bytes")),
    })
}

/// A cursor over a byte buffer that reads values in sequence.
#[derive(Clone, Debug)]
pub struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
    endian: Endian,
}

impl<'a> Reader<'a> {
    pub fn new(buf: &'a [u8], endian: Endian) -> Reader<'a> {
        Reader { buf, pos: 0, endian }
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    pub fn int(&mut self, w: Width) -> Result<i128, PackError> {
        let v = unpack_int(self.buf, self.pos, w, self.endian)?;
        self.pos += w.size();
        Ok(v)
    }

    pub fn float(&mut self, w: Width) -> Result<f64, PackError> {
        let v = unpack_float(self.buf, self.pos, w, self.endian)?;
        self.pos += w.size();
        Ok(v)
    }

    pub fn bytes(&mut self, n: usize) -> Result<&'a [u8], PackError> {
        let b = take(self.buf, self.pos, n)?;
        self.pos += n;
        Ok(b)
    }
}

/// Appends values in sequence.
#[derive(Clone, Debug)]
pub struct Writer {
    pub buf: Vec<u8>,
    endian: Endian,
}

impl Writer {
    pub fn new(endian: Endian) -> Writer {
        Writer { buf: Vec::new(), endian }
    }

    pub fn int(&mut self, w: Width, v: i128) -> Result<&mut Writer, PackError> {
        pack_int(&mut self.buf, w, self.endian, v)?;
        Ok(self)
    }

    pub fn float(&mut self, w: Width, v: f64) -> Result<&mut Writer, PackError> {
        pack_float(&mut self.buf, w, self.endian, v)?;
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Endian::*;
    use Width::*;

    #[test]
    fn every_width_round_trips_at_its_bounds() {
        for w in [I8, I16, I32, I64, U8, U16, U32, U64] {
            let (lo, hi) = w.range();
            for e in [Big, Little] {
                for v in [lo, lo + 1, 0, hi - 1, hi] {
                    let mut b = Vec::new();
                    pack_int(&mut b, w, e, v).unwrap();
                    assert_eq!(b.len(), w.size());
                    assert_eq!(unpack_int(&b, 0, w, e).unwrap(), v, "{w:?} {e:?} {v}");
                }
                assert_eq!(pack_int(&mut Vec::new(), w, e, hi + 1).unwrap_err().code(), "E_BYTES_RANGE");
                assert_eq!(pack_int(&mut Vec::new(), w, e, lo - 1).unwrap_err().code(), "E_BYTES_RANGE");
            }
        }
        let mut b = Vec::new();
        pack_int(&mut b, U16, Big, 0x1234).unwrap();
        pack_int(&mut b, U16, Little, 0x1234).unwrap();
        pack_int(&mut b, I32, Big, -2).unwrap();
        assert_eq!(b, [0x12, 0x34, 0x34, 0x12, 0xFF, 0xFF, 0xFF, 0xFE]);
    }

    #[test]
    fn floats_and_bounds() {
        let mut w = Writer::new(Little);
        w.float(F64, -1.5).unwrap().float(F32, 0.25).unwrap().int(U8, 7).unwrap();
        assert_eq!(w.buf.len(), 13);
        let mut r = Reader::new(&w.buf, Little);
        assert_eq!(r.float(F64).unwrap(), -1.5);
        assert_eq!(r.float(F32).unwrap(), 0.25);
        assert_eq!(r.int(U8).unwrap(), 7);
        assert_eq!(r.int(U8).unwrap_err(), PackError::Bounds { offset: 13, need: 1, len: 13 });
        assert_eq!(unpack_int(&[1, 2], usize::MAX, U16, Big).unwrap_err().code(), "E_BYTES_BOUNDS");
        assert_eq!(pack_float(&mut Vec::new(), U8, Big, 1.0).unwrap_err().code(), "E_BYTES_KIND");
        assert_eq!(unpack_float(&1.0f64.to_be_bytes(), 0, F64, Big).unwrap(), 1.0);
        assert!(unpack_float(&f64::NAN.to_be_bytes(), 0, F64, Big).unwrap().is_nan());
    }
}
