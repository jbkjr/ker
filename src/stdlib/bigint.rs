//! `std::bigint`: arbitrary-precision signed integers.
//!
//! The host-side twin of the pure-Ker module (`ker/bigint.ker`): the same
//! representation (sign and magnitude of base-10^9 limbs, least significant
//! first, canonical with no leading zero limb and no negative zero) and the
//! same semantics, so a value formats identically on both sides. Division
//! truncates toward zero and the remainder takes the dividend's sign.

use std::cmp::Ordering;
use std::fmt;

const BASE: u64 = 1_000_000_000;

/// An arbitrary-precision integer in canonical form.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct BigInt {
    neg: bool,
    /// Base-10^9 limbs, least significant first, no leading zero limb.
    mag: Vec<u32>,
}

/// Why a string is not a number.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseBigIntError {
    pub message: String,
}

impl fmt::Display for ParseBigIntError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for ParseBigIntError {}

fn trim(mut m: Vec<u32>) -> Vec<u32> {
    while m.last() == Some(&0) {
        m.pop();
    }
    m
}

fn cmp_mag(a: &[u32], b: &[u32]) -> Ordering {
    a.len().cmp(&b.len()).then_with(|| a.iter().rev().cmp(b.iter().rev()))
}

fn add_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len().max(b.len()) + 1);
    let mut carry = 0u64;
    for i in 0..a.len().max(b.len()) {
        let t = carry + u64::from(*a.get(i).unwrap_or(&0)) + u64::from(*b.get(i).unwrap_or(&0));
        out.push((t % BASE) as u32);
        carry = t / BASE;
    }
    if carry > 0 {
        out.push(carry as u32);
    }
    out
}

/// `a - b` for `|a| >= |b|`.
fn sub_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len());
    let mut borrow = 0i64;
    for (i, &x) in a.iter().enumerate() {
        let mut t = i64::from(x) - borrow - i64::from(*b.get(i).unwrap_or(&0));
        if t < 0 {
            t += BASE as i64;
            borrow = 1;
        } else {
            borrow = 0;
        }
        out.push(t as u32);
    }
    debug_assert_eq!(borrow, 0, "sub_mag requires |a| >= |b|");
    trim(out)
}

fn mul_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![0u64; a.len() + b.len()];
    for (i, &x) in a.iter().enumerate() {
        let mut carry = 0u64;
        for (j, &y) in b.iter().enumerate() {
            let t = out[i + j] + u64::from(x) * u64::from(y) + carry;
            out[i + j] = t % BASE;
            carry = t / BASE;
        }
        let mut k = i + b.len();
        while carry > 0 {
            let t = out[k] + carry;
            out[k] = t % BASE;
            carry = t / BASE;
            k += 1;
        }
    }
    trim(out.into_iter().map(|x| x as u32).collect())
}

/// `m * k + c` for `k, c < 10^9`.
fn mul_small_add(m: &[u32], k: u64, c: u64) -> Vec<u32> {
    let mut out = Vec::with_capacity(m.len() + 1);
    let mut carry = c;
    for &x in m {
        let t = u64::from(x) * k + carry;
        out.push((t % BASE) as u32);
        carry = t / BASE;
    }
    while carry > 0 {
        out.push((carry % BASE) as u32);
        carry /= BASE;
    }
    trim(out)
}

/// `(m / d, m % d)` for `0 < d < 10^9`.
fn divmod_small(m: &[u32], d: u64) -> (Vec<u32>, u64) {
    let mut q = vec![0u32; m.len()];
    let mut r = 0u64;
    for i in (0..m.len()).rev() {
        let cur = r * BASE + u64::from(m[i]);
        q[i] = (cur / d) as u32;
        r = cur % d;
    }
    (trim(q), r)
}

/// Schoolbook long division, one base-10^9 quotient limb at a time (found
/// by binary search, exactly as the pure-Ker module does).
fn divmod_mag(a: &[u32], b: &[u32]) -> (Vec<u32>, Vec<u32>) {
    if cmp_mag(a, b) == Ordering::Less {
        return (Vec::new(), a.to_vec());
    }
    if b.len() == 1 {
        let (q, r) = divmod_small(a, u64::from(b[0]));
        return (q, trim(vec![r as u32]));
    }
    let mut q = vec![0u32; a.len()];
    let mut rem: Vec<u32> = Vec::new();
    for i in (0..a.len()).rev() {
        rem = mul_small_add(&rem, BASE, u64::from(a[i]));
        let (mut lo, mut hi) = (0u64, BASE - 1);
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            if cmp_mag(&mul_small_add(b, mid, 0), &rem) != Ordering::Greater {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        q[i] = lo as u32;
        if lo > 0 {
            rem = sub_mag(&rem, &mul_small_add(b, lo, 0));
        }
    }
    (trim(q), rem)
}

impl BigInt {
    fn make(neg: bool, mag: Vec<u32>) -> BigInt {
        let mag = trim(mag);
        BigInt { neg: neg && !mag.is_empty(), mag }
    }

    pub fn zero() -> BigInt {
        BigInt::default()
    }

    pub fn one() -> BigInt {
        BigInt::from_i64(1)
    }

    pub fn is_zero(&self) -> bool {
        self.mag.is_empty()
    }

    pub fn is_negative(&self) -> bool {
        self.neg
    }

    /// Any `i64`, including `i64::MIN`.
    pub fn from_i64(n: i64) -> BigInt {
        let mut q = n.unsigned_abs();
        let mut mag = Vec::new();
        while q > 0 {
            mag.push((q % BASE) as u32);
            q /= BASE;
        }
        BigInt::make(n < 0, mag)
    }

    /// The value as an `i64`, when it fits.
    pub fn to_i64(&self) -> Option<i64> {
        let mut acc: i128 = 0;
        for &l in self.mag.iter().rev() {
            acc = acc.checked_mul(BASE as i128)?.checked_add(i128::from(l))?;
            if acc > i128::from(i64::MAX) + 1 {
                return None;
            }
        }
        let v = if self.neg { -acc } else { acc };
        i64::try_from(v).ok()
    }

    /// The base-10^9 limbs, least significant first.
    pub fn limbs(&self) -> &[u32] {
        &self.mag
    }

    pub fn neg(&self) -> BigInt {
        BigInt::make(!self.neg, self.mag.clone())
    }

    pub fn abs(&self) -> BigInt {
        BigInt::make(false, self.mag.clone())
    }

    pub fn add(&self, b: &BigInt) -> BigInt {
        if self.neg == b.neg {
            BigInt::make(self.neg, add_mag(&self.mag, &b.mag))
        } else if cmp_mag(&self.mag, &b.mag) != Ordering::Less {
            BigInt::make(self.neg, sub_mag(&self.mag, &b.mag))
        } else {
            BigInt::make(b.neg, sub_mag(&b.mag, &self.mag))
        }
    }

    pub fn sub(&self, b: &BigInt) -> BigInt {
        self.add(&b.neg())
    }

    pub fn mul(&self, b: &BigInt) -> BigInt {
        BigInt::make(self.neg != b.neg, mul_mag(&self.mag, &b.mag))
    }

    /// `(self quot b, self rem b)`, truncating toward zero; `None` when `b`
    /// is zero.
    pub fn div_rem(&self, b: &BigInt) -> Option<(BigInt, BigInt)> {
        if b.is_zero() {
            return None;
        }
        let (q, r) = divmod_mag(&self.mag, &b.mag);
        Some((BigInt::make(self.neg != b.neg, q), BigInt::make(self.neg, r)))
    }

    /// `self` to the power `e`; `None` for a negative `e` (as in Ker).
    pub fn pow(&self, e: i64) -> Option<BigInt> {
        if e < 0 {
            return None;
        }
        let (mut result, mut base, mut k) = (BigInt::one(), self.clone(), e);
        while k > 0 {
            if k % 2 == 1 {
                result = result.mul(&base);
            }
            k /= 2;
            if k > 0 {
                base = base.mul(&base);
            }
        }
        Some(result)
    }

    /// The non-negative greatest common divisor (`gcd(0, 0) == 0`).
    pub fn gcd(&self, b: &BigInt) -> BigInt {
        let (mut x, mut y) = (self.abs(), b.abs());
        while !y.is_zero() {
            let (_, r) = divmod_mag(&x.mag, &y.mag);
            x = y;
            y = BigInt::make(false, r);
        }
        x
    }

    /// A decimal integer with an optional `+` or `-` sign.
    pub fn parse(s: &str) -> Result<BigInt, ParseBigIntError> {
        let (neg, digits) = split_sign(s);
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return Err(ParseBigIntError { message: format!("`{s}` is not a decimal integer") });
        }
        let mut mag = Vec::new();
        let bytes = digits.as_bytes();
        let mut end = bytes.len();
        while end > 0 {
            let start = end.saturating_sub(9);
            let chunk = std::str::from_utf8(&bytes[start..end]).expect("ASCII digits");
            mag.push(chunk.parse::<u32>().expect("at most nine digits"));
            end = start;
        }
        Ok(BigInt::make(neg, mag))
    }

    /// Hexadecimal with an optional sign and an optional `0x` / `0X` prefix.
    pub fn parse_hex(s: &str) -> Result<BigInt, ParseBigIntError> {
        let (neg, rest) = split_sign(s);
        let digits = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")).unwrap_or(rest);
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(ParseBigIntError { message: format!("`{s}` is not a hexadecimal integer") });
        }
        let mut mag = Vec::new();
        for c in digits.chars() {
            mag = mul_small_add(&mag, 16, u64::from(c.to_digit(16).expect("hex digit")));
        }
        Ok(BigInt::make(neg, mag))
    }

    /// Lowercase hexadecimal without a prefix, `-` when negative.
    pub fn to_hex(&self) -> String {
        if self.is_zero() {
            return "0".into();
        }
        let mut digits = Vec::new();
        let mut m = self.mag.clone();
        while !m.is_empty() {
            let (q, r) = divmod_small(&m, 16);
            digits.push(char::from_digit(r as u32, 16).expect("hex digit"));
            m = q;
        }
        let mut s = String::with_capacity(digits.len() + 1);
        if self.neg {
            s.push('-');
        }
        s.extend(digits.iter().rev());
        s
    }
}

fn split_sign(s: &str) -> (bool, &str) {
    match s.as_bytes().first() {
        Some(b'-') => (true, &s[1..]),
        Some(b'+') => (false, &s[1..]),
        _ => (false, s),
    }
}

impl fmt::Display for BigInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Some((top, rest)) = self.mag.split_last() else { return write!(f, "0") };
        if self.neg {
            write!(f, "-")?;
        }
        write!(f, "{top}")?;
        for l in rest.iter().rev() {
            write!(f, "{l:09}")?;
        }
        Ok(())
    }
}

impl std::str::FromStr for BigInt {
    type Err = ParseBigIntError;
    fn from_str(s: &str) -> Result<BigInt, ParseBigIntError> {
        BigInt::parse(s)
    }
}

impl Ord for BigInt {
    fn cmp(&self, b: &BigInt) -> Ordering {
        match (self.neg, b.neg) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (false, false) => cmp_mag(&self.mag, &b.mag),
            (true, true) => cmp_mag(&b.mag, &self.mag),
        }
    }
}

impl PartialOrd for BigInt {
    fn partial_cmp(&self, b: &BigInt) -> Option<Ordering> {
        Some(self.cmp(b))
    }
}

impl From<i64> for BigInt {
    fn from(n: i64) -> BigInt {
        BigInt::from_i64(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn b(s: &str) -> BigInt {
        BigInt::parse(s).unwrap()
    }

    #[test]
    fn parse_format_and_edges() {
        for s in ["0", "1", "-1", "999999999", "1000000000", "-123456789012345678901234567890"] {
            assert_eq!(b(s).to_string(), s);
        }
        assert_eq!(b("-0").to_string(), "0");
        assert_eq!(b("+00042").to_string(), "42");
        assert!(BigInt::parse("12a").is_err() && BigInt::parse("").is_err() && BigInt::parse("-").is_err());
        assert_eq!(BigInt::from_i64(i64::MIN).to_string(), "-9223372036854775808");
        assert_eq!(BigInt::from_i64(i64::MIN).to_i64(), Some(i64::MIN));
        assert_eq!(BigInt::from_i64(i64::MAX).add(&BigInt::one()).to_i64(), None);
        assert_eq!(BigInt::from_i64(i64::MAX).to_i64(), Some(i64::MAX));
    }

    #[test]
    fn arithmetic_matches_i128() {
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x as i64) >> (x % 40)
        };
        for _ in 0..2000 {
            let (p, q) = (next(), next());
            let (bp, bq) = (BigInt::from_i64(p), BigInt::from_i64(q));
            let (wp, wq) = (i128::from(p), i128::from(q));
            assert_eq!(bp.add(&bq).to_string(), (wp + wq).to_string());
            assert_eq!(bp.sub(&bq).to_string(), (wp - wq).to_string());
            assert_eq!(bp.mul(&bq).to_string(), (wp * wq).to_string());
            assert_eq!(bp.cmp(&bq), wp.cmp(&wq));
            match bp.div_rem(&bq) {
                None => assert_eq!(q, 0),
                Some((d, r)) => {
                    assert_eq!(d.to_string(), (wp / wq).to_string());
                    assert_eq!(r.to_string(), (wp % wq).to_string());
                }
            }
        }
    }

    #[test]
    fn big_division_pow_gcd_and_hex() {
        let n = BigInt::from_i64(2).pow(100).unwrap();
        assert_eq!(n.to_string(), "1267650600228229401496703205376");
        let (q, r) = n.div_rem(&b("98765432109876543")).unwrap();
        assert_eq!((q.to_string(), r.to_string()), ("12834962325866".into(), "87847483307644138".into()));
        let big = b("123456789123456789123456789123456789");
        let d = b("-987654321987654321");
        let (q, r) = big.div_rem(&d).unwrap();
        assert_eq!(q.mul(&d).add(&r), big);
        assert!(r.abs() < d.abs());
        assert_eq!(n.gcd(&b("1000000000000")), b("4096"));
        assert_eq!(BigInt::zero().gcd(&BigInt::zero()), BigInt::zero());
        assert_eq!(BigInt::from_i64(-4096).to_hex(), "-1000");
        assert_eq!(BigInt::parse_hex("0xFF").unwrap(), BigInt::from_i64(255));
        assert_eq!(BigInt::parse_hex(&BigInt::from_i64(2).pow(128).unwrap().to_hex()).unwrap(), BigInt::from_i64(2).pow(128).unwrap());
        assert!(BigInt::parse_hex("0x").is_err() && BigInt::parse_hex("g").is_err());
        assert_eq!(BigInt::from_i64(7).pow(-1), None);
        assert_eq!(BigInt::from_i64(-3).pow(3), Some(BigInt::from_i64(-27)));
    }
}
