//! Abstract values for the contract prover: integer intervals ([`Iv`]),
//! `Float` intervals ([`FIv`]), abstract values ([`AV`]), linear atoms ([`Atom`], [`Linear`]) and the
//! difference-logic environment ([`Env`]) with its undo journal.

use super::*;

/// Closed interval over i64; `None` is unbounded.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Iv {
    pub(super) lo: Option<i64>,
    pub(super) hi: Option<i64>,
}

impl Iv {
    pub(super) const TOP: Iv = Iv { lo: None, hi: None };
    pub(super) fn konst(n: i64) -> Iv {
        Iv { lo: Some(n), hi: Some(n) }
    }
    pub(super) fn is_empty(&self) -> bool {
        matches!((self.lo, self.hi), (Some(l), Some(h)) if l > h)
    }
    pub(super) fn join(self, o: Iv) -> Iv {
        Iv {
            lo: match (self.lo, o.lo) {
                (Some(a), Some(b)) => Some(a.min(b)),
                _ => None,
            },
            hi: match (self.hi, o.hi) {
                (Some(a), Some(b)) => Some(a.max(b)),
                _ => None,
            },
        }
    }
    pub(super) fn meet(self, o: Iv) -> Iv {
        Iv {
            lo: match (self.lo, o.lo) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (a, None) => a,
                (None, b) => b,
            },
            hi: match (self.hi, o.hi) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, None) => a,
                (None, b) => b,
            },
        }
    }
    pub(super) fn add(self, o: Iv) -> Iv {
        Iv { lo: opt2(self.lo, o.lo, i64::checked_add), hi: opt2(self.hi, o.hi, i64::checked_add) }
    }
    /// The smaller of a value here and one in `o`: below both upper
    /// bounds, and below either lower one only when both have one.
    pub(super) fn min(self, o: Iv) -> Iv {
        let hi = match (self.hi, o.hi) {
            (Some(x), Some(y)) => Some(x.min(y)),
            (h, None) | (None, h) => h,
        };
        Iv { lo: opt2(self.lo, o.lo, |x, y| Some(x.min(y))), hi }
    }
    /// The larger of a value here and one in `o`.
    pub(super) fn max(self, o: Iv) -> Iv {
        let lo = match (self.lo, o.lo) {
            (Some(x), Some(y)) => Some(x.max(y)),
            (l, None) | (None, l) => l,
        };
        Iv { lo, hi: opt2(self.hi, o.hi, |x, y| Some(x.max(y))) }
    }
    pub(super) fn neg(self) -> Iv {
        Iv { lo: self.hi.and_then(i64::checked_neg), hi: self.lo.and_then(i64::checked_neg) }
    }
    pub(super) fn sub(self, o: Iv) -> Iv {
        self.add(o.neg())
    }
    pub(super) fn mul(self, o: Iv) -> Iv {
        match (self.lo, self.hi, o.lo, o.hi) {
            (Some(a), Some(b), Some(c), Some(d)) => {
                let ps = [a.checked_mul(c), a.checked_mul(d), b.checked_mul(c), b.checked_mul(d)];
                if ps.iter().any(|p| p.is_none()) {
                    return Iv::TOP;
                }
                let ps: Vec<i64> = ps.iter().map(|p| p.unwrap()).collect();
                Iv { lo: ps.iter().min().copied(), hi: ps.iter().max().copied() }
            }
            _ => {
                // Sign reasoning for half-bounded intervals.
                let nonneg = |i: Iv| i.lo.map(|l| l >= 0).unwrap_or(false);
                if nonneg(self) && nonneg(o) {
                    Iv { lo: Some(0), hi: None }
                } else {
                    Iv::TOP
                }
            }
        }
    }
}

pub(super) fn opt2(a: Option<i64>, b: Option<i64>, f: fn(i64, i64) -> Option<i64>) -> Option<i64> {
    match (a, b) {
        (Some(x), Some(y)) => f(x, y),
        _ => None,
    }
}

/// The `Float` values a `Float` expression may have: every number in
/// `[lo, hi]` (in numeric order, so `-0.0` and `0.0` are both in any
/// interval that holds zero), plus `NaN` when `nan`. An interval with
/// `lo > hi` holds no number. Endpoints are never `NaN`.
///
/// Comparisons use Ker's total order, in which `-0.0 == 0.0` and `NaN`
/// equals itself and sorts after every number. Arithmetic rounds each
/// endpoint outward by one step, so the interval holds the result whether
/// an operation is rounded on its own or fused with the next one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct FIv {
    pub(super) lo: f64,
    pub(super) hi: f64,
    pub(super) nan: bool,
}

impl FIv {
    pub(super) const TOP: FIv = FIv { lo: f64::NEG_INFINITY, hi: f64::INFINITY, nan: true };

    pub(super) fn point(f: f64) -> FIv {
        if f.is_nan() {
            FIv { lo: f64::INFINITY, hi: f64::NEG_INFINITY, nan: true }
        } else {
            FIv { lo: f, hi: f, nan: false }
        }
    }

    /// The values `to_float` gives for the `Int`s in `i` (rounded to nearest).
    pub(super) fn from_int(i: Iv) -> FIv {
        let conv = |n: i64, out: fn(f64) -> f64| {
            let f = n as f64;
            if f as i128 == n as i128 { f } else { out(f) }
        };
        FIv {
            lo: i.lo.map_or(-9_223_372_036_854_775_808.0, |n| conv(n, f64::next_down)),
            hi: i.hi.map_or(9_223_372_036_854_775_808.0, |n| conv(n, f64::next_up)),
            nan: false,
        }
    }

    fn has_number(&self) -> bool {
        self.lo <= self.hi
    }

    fn is_empty(&self) -> bool {
        !self.has_number() && !self.nan
    }

    fn has_inf(&self) -> bool {
        self.has_number() && (self.lo == f64::NEG_INFINITY || self.hi == f64::INFINITY)
    }

    fn has_zero(&self) -> bool {
        self.lo <= 0.0 && 0.0 <= self.hi
    }

    /// Whether `to_int` cannot trap on any value here: no `NaN`, and every
    /// number truncates into `[-2^63, 2^63)`.
    pub(super) fn fits_i64(&self) -> bool {
        !self.nan && (!self.has_number() || (self.lo >= -9_223_372_036_854_775_808.0 && self.hi < 9_223_372_036_854_775_808.0))
    }

    pub(super) fn join(self, o: FIv) -> FIv {
        FIv { lo: self.lo.min(o.lo), hi: self.hi.max(o.hi), nan: self.nan || o.nan }
    }

    pub(super) fn neg(self) -> FIv {
        FIv { lo: -self.hi, hi: -self.lo, nan: self.nan }
    }

    /// `[lo, hi]` rounded outward, or every number when an endpoint is `NaN`.
    fn outward(lo: f64, hi: f64, nan: bool) -> FIv {
        FIv {
            lo: if lo.is_nan() { f64::NEG_INFINITY } else { lo.next_down() },
            hi: if hi.is_nan() { f64::INFINITY } else { hi.next_up() },
            nan,
        }
    }

    pub(super) fn add(self, o: FIv) -> FIv {
        if !self.has_number() || !o.has_number() {
            return FIv::TOP;
        }
        // `inf + -inf` is `NaN`.
        let opposite_infs = (self.hi == f64::INFINITY && o.lo == f64::NEG_INFINITY) || (self.lo == f64::NEG_INFINITY && o.hi == f64::INFINITY);
        FIv::outward(self.lo + o.lo, self.hi + o.hi, self.nan || o.nan || opposite_infs)
    }

    pub(super) fn sub(self, o: FIv) -> FIv {
        self.add(o.neg())
    }

    pub(super) fn mul(self, o: FIv) -> FIv {
        if !self.has_number() || !o.has_number() {
            return FIv::TOP;
        }
        // `0 * inf` is `NaN`; as an endpoint it stands for the products
        // of small numbers with large ones, which reach 0.
        let m = |a: f64, b: f64| if (a == 0.0 && b.is_infinite()) || (a.is_infinite() && b == 0.0) { 0.0 } else { a * b };
        let ps = [m(self.lo, o.lo), m(self.lo, o.hi), m(self.hi, o.lo), m(self.hi, o.hi)];
        let zero_inf = (self.has_zero() && o.has_inf()) || (self.has_inf() && o.has_zero());
        FIv::outward(ps.iter().copied().fold(f64::INFINITY, f64::min), ps.iter().copied().fold(f64::NEG_INFINITY, f64::max), self.nan || o.nan || zero_inf)
    }

    pub(super) fn div(self, o: FIv) -> FIv {
        // A divisor that may be zero gives `inf` of either sign (`-0.0` is
        // in any interval that holds zero); `inf / inf` is `NaN`.
        if !self.has_number() || !o.has_number() || o.has_zero() || (self.has_inf() && o.has_inf()) {
            return FIv::TOP;
        }
        let qs = [self.lo / o.lo, self.lo / o.hi, self.hi / o.lo, self.hi / o.hi];
        FIv::outward(qs.iter().copied().fold(f64::INFINITY, f64::min), qs.iter().copied().fold(f64::NEG_INFINITY, f64::max), self.nan || o.nan)
    }

    /// `min(x, y)` in Ker's order, where `NaN` is the greatest value: the
    /// smaller of two numbers, a number over `NaN`, `NaN` only of two.
    pub(super) fn min(self, o: FIv) -> FIv {
        let (a, b) = (FIv { nan: false, ..self }, FIv { nan: false, ..o });
        let mut r = if a.has_number() && b.has_number() { FIv { lo: a.lo.min(b.lo), hi: a.hi.min(b.hi), nan: false } } else { FIv { lo: f64::INFINITY, hi: f64::NEG_INFINITY, nan: false } };
        if self.nan {
            r = r.join(b);
        }
        if o.nan {
            r = r.join(a);
        }
        FIv { nan: self.nan && o.nan, ..r }
    }

    /// `max(x, y)` in Ker's order: the larger of two numbers, else `NaN`.
    pub(super) fn max(self, o: FIv) -> FIv {
        let numbers = if self.has_number() && o.has_number() { FIv { lo: self.lo.max(o.lo), hi: self.hi.max(o.hi), nan: false } } else { FIv { lo: f64::INFINITY, hi: f64::NEG_INFINITY, nan: false } };
        FIv { nan: self.nan || o.nan, ..numbers }
    }

    /// `sqrt` of non-negative numbers (`sqrt(-0.0)` is `-0.0`); anything
    /// that may be negative may give `NaN`, so it is not modelled.
    pub(super) fn sqrt(self) -> Option<FIv> {
        (self.has_number() && self.lo >= 0.0).then(|| FIv::outward(self.lo.sqrt(), self.hi.sqrt(), self.nan))
    }

    /// The least and greatest value in Ker's order (`None` is `NaN`), or
    /// nothing for an interval with no values.
    fn order_ends(&self) -> Option<(Option<f64>, Option<f64>)> {
        let least = if self.has_number() { Some(self.lo) } else { None };
        let greatest = if self.nan { None } else { Some(self.hi) };
        (self.has_number() || self.nan).then_some((least, greatest))
    }

    /// `a op b` for every value of `a` and `b`, when it is decided.
    pub(super) fn compare(op: BinOp, a: FIv, b: FIv) -> Option<bool> {
        // Ker's order: `NaN` is the greatest value and equals itself.
        let lt = |x: Option<f64>, y: Option<f64>| match (x, y) {
            (Some(x), Some(y)) => x < y,
            (Some(_), None) => true,
            (None, _) => false,
        };
        let ((a_min, a_max), (b_min, b_max)) = (a.order_ends()?, b.order_ends()?);
        match op {
            BinOp::Lt if lt(a_max, b_min) => Some(true),
            BinOp::Lt if !lt(a_min, b_max) => Some(false),
            BinOp::Le if !lt(b_min, a_max) => Some(true),
            BinOp::Le if lt(b_max, a_min) => Some(false),
            BinOp::Gt | BinOp::Ge => FIv::compare(flip(op), b, a),
            BinOp::Eq | BinOp::Ne => {
                let same_point = a_min == a_max && b_min == b_max && a_min == b_min;
                let disjoint = (a.hi < b.lo || b.hi < a.lo || !a.has_number() || !b.has_number()) && !(a.nan && b.nan);
                let eq = if same_point { Some(true) } else if disjoint { Some(false) } else { None };
                eq.map(|v| v == (op == BinOp::Eq))
            }
            _ => None,
        }
    }

    /// Refine `a` and `b` assuming `a op b` holds.
    pub(super) fn assume(op: BinOp, a: FIv, b: FIv) -> (FIv, FIv) {
        match op {
            // `a < b`: `a` is a number below `b`'s greatest value (any number
            // is below `NaN`), and a numeric `b` is above `a`'s least number.
            BinOp::Lt => (
                FIv { hi: if b.nan { a.hi } else { a.hi.min(b.hi.next_down()) }, nan: false, ..a },
                FIv { lo: b.lo.max(a.lo.next_up()), ..b },
            ),
            // `a <= b`: only `NaN <= NaN` lets `a` be `NaN`.
            BinOp::Le => (
                if b.nan { a } else { FIv { hi: a.hi.min(b.hi), nan: false, ..a } },
                FIv { lo: b.lo.max(a.lo), ..b },
            ),
            BinOp::Gt | BinOp::Ge => {
                let (b2, a2) = FIv::assume(flip(op), b, a);
                (a2, b2)
            }
            BinOp::Eq => {
                let m = FIv { lo: a.lo.max(b.lo), hi: a.hi.min(b.hi), nan: a.nan && b.nan };
                (m, m)
            }
            _ => (a, b),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum AV {
    Int(Iv),
    Float(FIv),
    Bool(Option<bool>),
    Top,
}

impl AV {
    pub(super) fn join(self, o: AV) -> AV {
        match (self, o) {
            (AV::Int(a), AV::Int(b)) => AV::Int(a.join(b)),
            (AV::Float(a), AV::Float(b)) => AV::Float(a.join(b)),
            (AV::Bool(a), AV::Bool(b)) => AV::Bool(if a == b { a } else { None }),
            _ => AV::Top,
        }
    }
    pub(super) fn iv(&self) -> Iv {
        match self {
            AV::Int(i) => *i,
            _ => Iv::TOP,
        }
    }
}

/// A pure projection path rooted at a local binder:
/// `proj == 0` is the bare local `root`; `proj > 0` names a non-empty field
/// suffix interned in [`ProjInterner`] on `Prover` (capped at depth 8).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct PlaceKey {
    pub(super) root: NodeId,
    pub(super) proj: u32,
}

impl PlaceKey {
    pub(super) const fn local(root: NodeId) -> Self {
        Self { root, proj: 0 }
    }

    pub(super) const fn is_bare(self) -> bool {
        self.proj == 0
    }
}

pub(super) const MAX_PROJ_DEPTH: usize = 8;

/// Most fields of one local that carry facts over from another, and most
/// fields of the arguments of one call that carry facts to the callee beyond
/// those its clauses name.
pub(super) const MAX_FIELD_PLACES: usize = 64;

/// Total projected field places across an environment before alias copying stops.
pub(super) const MAX_ENV_FIELD_PLACES: usize = 1024;

/// Intern table for non-empty field/tuple-index chains (`["items"]`, `["0", "den"]`).
/// Index `0` is always the empty suffix `[]`.
#[derive(Debug)]
pub(super) struct ProjInterner {
    by_id: Vec<Vec<String>>,
    to_id: HashMap<Vec<String>, u32>,
}

impl ProjInterner {
    pub(super) fn new() -> Self {
        let mut to_id = HashMap::new();
        to_id.insert(Vec::new(), 0);
        Self {
            by_id: vec![Vec::new()],
            to_id,
        }
    }

    pub(super) fn intern(&mut self, fields: &[String]) -> Option<u32> {
        if fields.is_empty() {
            return Some(0);
        }
        if fields.len() > MAX_PROJ_DEPTH {
            return None;
        }
        if let Some(&id) = self.to_id.get(fields) {
            return Some(id);
        }
        let id = u32::try_from(self.by_id.len()).ok()?;
        let owned = fields.to_vec();
        self.by_id.push(owned.clone());
        self.to_id.insert(owned, id);
        Some(id)
    }

    /// The field names of `proj`, outermost first.
    pub(super) fn fields(&self, proj: u32) -> &[String] {
        self.by_id.get(proj as usize).map_or(&[], Vec::as_slice)
    }

    pub(super) fn extend_one(&mut self, base_proj: u32, field: &str) -> Option<u32> {
        let base = self.by_id.get(base_proj as usize)?;
        if base.len() + 1 > MAX_PROJ_DEPTH {
            return None;
        }
        let mut combined = Vec::with_capacity(base.len() + 1);
        combined.extend(base.iter().cloned());
        combined.push(field.to_string());
        self.intern(&combined)
    }

    pub(super) fn concat(&mut self, base_proj: u32, tail_proj: u32) -> Option<u32> {
        if base_proj == 0 {
            return Some(tail_proj);
        }
        if tail_proj == 0 {
            return Some(base_proj);
        }
        let base = self.by_id.get(base_proj as usize)?;
        let tail = self.by_id.get(tail_proj as usize)?;
        if base.len() + tail.len() > MAX_PROJ_DEPTH {
            return None;
        }
        let mut combined = Vec::with_capacity(base.len() + tail.len());
        combined.extend(base.iter().cloned());
        combined.extend(tail.iter().cloned());
        self.intern(&combined)
    }

    pub(super) fn strip_prefix(&mut self, full_proj: u32, prefix_proj: u32) -> Option<u32> {
        if prefix_proj == 0 {
            return Some(full_proj);
        }
        let full = self.by_id.get(full_proj as usize)?;
        let prefix = self.by_id.get(prefix_proj as usize)?;
        if full.len() < prefix.len() || &full[..prefix.len()] != prefix.as_slice() {
            return None;
        }
        let rest = full[prefix.len()..].to_vec();
        self.intern(&rest)
    }
}

/// Symbolic integer quantity for lightweight difference-logic constraints.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Atom {
    Zero,
    Local(PlaceKey),
    Len(PlaceKey),
    /// `str::char_len(x)` of a `String` path (Unicode scalar values; the
    /// bound `str::slice` needs, never the byte length `Len`).
    CharLen(PlaceKey),
    Expr(NodeId),
}

/// Pure key atom for collection membership (`d.contains(k)` / `c.has(k)`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum KeyAtom {
    Local(PlaceKey),
    Int(i64),
    Str(String),
    Bool(bool),
}

/// Linear integer expression over [`Atom`]s: `c`, `a + c`, or `a - b + c`.
///
/// Constants are exact: every operation uses checked `i128` arithmetic and
/// gives up (`None`) rather than saturate, since a saturated constant is a
/// different number and could turn a false comparison into a proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Linear {
    Const(i128),
    Single(Atom, i128),
    Diff(Atom, Atom, i128),
}

impl Linear {
    pub(super) fn as_atom_offset(self) -> Option<(Atom, i128)> {
        match self {
            Linear::Const(c) => Some((Atom::Zero, c)),
            Linear::Single(a, c) => Some((a, c)),
            Linear::Diff(..) => None,
        }
    }

    pub(super) fn neg(self) -> Option<Linear> {
        Some(match self {
            Linear::Const(c) => Linear::Const(c.checked_neg()?),
            Linear::Single(a, c) => Linear::Diff(Atom::Zero, a, c.checked_neg()?),
            Linear::Diff(a, b, c) => Linear::Diff(b, a, c.checked_neg()?),
        })
    }

    pub(super) fn add_const(self, k: i128) -> Option<Linear> {
        Some(match self {
            Linear::Const(c) => Linear::Const(c.checked_add(k)?),
            Linear::Single(a, c) => Linear::Single(a, c.checked_add(k)?),
            Linear::Diff(a, b, c) => Linear::Diff(a, b, c.checked_add(k)?),
        })
    }

    fn sub_const(self, k: i128) -> Option<Linear> {
        Some(match self {
            Linear::Const(c) => Linear::Const(c.checked_sub(k)?),
            Linear::Single(a, c) => Linear::Single(a, c.checked_sub(k)?),
            Linear::Diff(a, b, c) => Linear::Diff(a, b, c.checked_sub(k)?),
        })
    }

    pub(super) fn add(self, o: Linear) -> Option<Linear> {
        match (self, o) {
            (x, Linear::Const(k)) | (Linear::Const(k), x) => x.add_const(k),
            (Linear::Single(a, c1), Linear::Diff(x, b, c2)) if a == b => Some(Linear::Single(x, c1.checked_add(c2)?)),
            (Linear::Diff(x, b, c2), Linear::Single(a, c1)) if a == b => Some(Linear::Single(x, c1.checked_add(c2)?)),
            (Linear::Single(a, c1), Linear::Diff(Atom::Zero, b, c2)) | (Linear::Diff(Atom::Zero, b, c2), Linear::Single(a, c1)) => {
                let c = c1.checked_add(c2)?;
                Some(if a == b { Linear::Const(c) } else { Linear::Diff(a, b, c) })
            }
            (Linear::Diff(a1, b1, c1), Linear::Diff(a2, b2, c2)) => {
                let c = c1.checked_add(c2)?;
                if a1 == b2 && a2 == b1 {
                    Some(Linear::Const(c))
                } else if a1 == b2 {
                    Some(Linear::Diff(a2, b1, c))
                } else if a2 == b1 {
                    Some(Linear::Diff(a1, b2, c))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    pub(super) fn sub(self, o: Linear) -> Option<Linear> {
        match (self, o) {
            (x, Linear::Const(k)) => x.sub_const(k),
            (Linear::Const(k), x) => x.neg()?.add_const(k),
            (Linear::Single(a, c1), Linear::Single(b, c2)) => {
                let c = c1.checked_sub(c2)?;
                Some(if a == b { Linear::Const(c) } else { Linear::Diff(a, b, c) })
            }
            (Linear::Diff(a, b, c1), Linear::Single(x, c2)) if a == x => Some(Linear::Diff(Atom::Zero, b, c1.checked_sub(c2)?)),
            (Linear::Single(x, c1), Linear::Diff(a, b, c2)) if x == a => Some(Linear::Single(b, c1.checked_sub(c2)?)),
            (Linear::Diff(a1, b1, c1), Linear::Diff(a2, b2, c2)) => {
                let c = c1.checked_sub(c2)?;
                if a1 == a2 && b1 == b2 {
                    Some(Linear::Const(c))
                } else if a1 == a2 {
                    Some(Linear::Diff(b2, b1, c))
                } else if b1 == b2 {
                    Some(Linear::Diff(a1, a2, c))
                } else {
                    None
                }
            }
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub(super) enum EnvUndo {
    Val(NodeId, Option<AV>),
    FieldVal(PlaceKey, Option<AV>),
    Edge((Atom, Atom), Option<i128>),
    NeqZero(Atom, bool),
    HasKey((PlaceKey, KeyAtom), bool),
}

/// The facts about some locals at the end of one path through a branch
/// ([`Env::written`]). Where paths meet, the locals hold what every path
/// leaves known about them ([`Written::join`]), installed with [`Env::install`].
#[derive(Clone, Debug)]
pub(super) struct Written {
    vals: HashMap<PlaceKey, AV>,
    /// Shortest-path bounds `u - v <= w` with `u` or `v` an atom of a written local.
    rel: HashMap<(Atom, Atom), i128>,
    neq_zero: HashSet<Atom>,
    has_key: HashSet<(PlaceKey, KeyAtom)>,
}

impl Written {
    /// What holds on both paths: each value's hull, each bound's weaker weight.
    pub(super) fn join(mut self, o: Written) -> Written {
        let mut vals = o.vals;
        vals.retain(|p, v| self.vals.remove(p).is_some_and(|mine| {
            *v = mine.join(v.clone());
            true
        }));
        let mut rel = o.rel;
        rel.retain(|k, w| self.rel.get(k).is_some_and(|&mine| {
            *w = (*w).max(mine);
            true
        }));
        Written {
            vals,
            rel,
            neq_zero: self.neq_zero.intersection(&o.neq_zero).copied().collect(),
            has_key: self.has_key.intersection(&o.has_key).cloned().collect(),
        }
    }
}

/// Abstract values and symbolic relational facts of locals and pure projection
/// paths, with an undo journal: a nested block, a branch or a lambda body marks
/// the journal and undoes its bindings and refinements afterwards.
#[derive(Clone, Debug, Default)]
pub(super) struct Env {
    pub(super) map: HashMap<NodeId, AV>,
    /// Abstract values of projected fields (`p.proj != 0`); bare locals live in `map`.
    pub(super) field_vals: HashMap<PlaceKey, AV>,
    /// Difference constraints `(u, v) -> w` meaning `u - v <= w`.
    pub(super) edges: HashMap<(Atom, Atom), i128>,
    /// Atoms known to be non-zero (`a != 0`).
    pub(super) neq_zero: HashSet<Atom>,
    /// Collection membership `(coll_place, key)` known to hold.
    pub(super) has_key: HashSet<(PlaceKey, KeyAtom)>,
    pub(super) journal: Vec<EnvUndo>,
    /// Every outer local the walk has seen written (an assignment, a call
    /// that may write a captured `var`, a `with` or handler crossing), in
    /// order. Never undone: [`Prover::eval_tracked`] slices it to learn
    /// which locals evaluating a condition may have changed. Merge points
    /// that merely re-invalidate (joins after branches) do not log.
    pub(super) mutations: Vec<NodeId>,
    /// Handler `state` binders that the code being walked reads from a copy
    /// made with the lambda around it: no assignment changes them.
    pub(super) fixed_state: HashSet<NodeId>,
    model: Model,
}

/// Numbers for the atoms that satisfy every bound of an [`Env`] looked at so
/// far. While there is such a solution the bounds do not contradict each
/// other, so asking whether new facts contradict the old ones
/// ([`Env::consistent`]) costs a look at each new bound, and a change to the
/// atoms it moves.
#[derive(Clone, Debug, Default)]
struct Model {
    /// The number of each atom; 0 when absent.
    value: HashMap<Atom, i128>,
    /// For each `v`, every `u` with a bound `u - v <= w` that `value` satisfies
    /// (and some whose bound is gone).
    bounded_by: HashMap<Atom, HashSet<Atom>>,
    /// The same pairs the other way round: for each `u`, every such `v`.
    bounds: HashMap<Atom, HashSet<Atom>>,
    /// Pairs `(u, v)` whose bound may be new or tighter than what `value`
    /// satisfies. Facts that are dropped or weakened need no entry.
    tightened: Vec<(Atom, Atom)>,
    /// The places whose interval holds no value.
    empty: HashSet<PlaceKey>,
}

impl Model {
    fn get(&self, a: Atom) -> i128 {
        self.value.get(&a).copied().unwrap_or(0)
    }
}

impl Env {
    pub(super) fn new() -> Env {
        Env::default()
    }

    /// Whether `self` and `o` say the same of the same places. What walking
    /// code has written down besides is left out.
    pub(super) fn same_facts(&self, o: &Env) -> bool {
        self.map == o.map && self.field_vals == o.field_vals && self.edges == o.edges && self.neq_zero == o.neq_zero && self.has_key == o.has_key
    }

    pub(super) fn get(&self, k: &NodeId) -> Option<&AV> {
        self.map.get(k)
    }

    pub(super) fn insert(&mut self, k: NodeId, v: AV) {
        let old = self.map.insert(k, v);
        self.journal.push(EnvUndo::Val(k, old));
        self.value_changed(PlaceKey::local(k));
    }

    pub(super) fn get_place(&self, p: PlaceKey) -> Option<&AV> {
        if p.is_bare() {
            self.map.get(&p.root)
        } else {
            self.field_vals.get(&p)
        }
    }

    pub(super) fn insert_place(&mut self, p: PlaceKey, v: AV) {
        if p.is_bare() {
            self.insert(p.root, v);
        } else {
            let old = self.field_vals.insert(p, v);
            self.journal.push(EnvUndo::FieldVal(p, old));
            self.value_changed(p);
        }
    }

    /// Have [`Env::consistent`] look at the interval that `p` holds now.
    fn value_changed(&mut self, p: PlaceKey) {
        let empty = match self.get_place(p) {
            Some(AV::Int(iv)) => {
                let a = Atom::Local(p);
                let (lo, hi, empty) = (iv.lo.is_some(), iv.hi.is_some(), iv.is_empty());
                self.model.tightened.extend(lo.then_some((Atom::Zero, a)));
                self.model.tightened.extend(hi.then_some((a, Atom::Zero)));
                empty
            }
            Some(AV::Float(f)) => f.is_empty(),
            _ => false,
        };
        if empty {
            self.model.empty.insert(p);
        } else if !self.model.empty.is_empty() {
            self.model.empty.remove(&p);
        }
    }

    /// Have [`Env::consistent`] look at the bounds that `a != 0` tightens.
    fn neq_zero_added(&mut self, a: Atom) {
        self.model.tightened.extend([(Atom::Zero, a), (a, Atom::Zero)]);
    }

    /// Every `PlaceKey` currently referenced anywhere in `self` with `p.root == root`, in no particular order.
    pub(super) fn places_with_root(&self, root: NodeId) -> Vec<PlaceKey> {
        let mut out: HashSet<PlaceKey> = HashSet::new();
        for &p in self.field_vals.keys() {
            if p.root == root {
                out.insert(p);
            }
        }
        for &(u, v) in self.edges.keys() {
            for a in [u, v] {
                if let Atom::Local(p) | Atom::Len(p) | Atom::CharLen(p) = a {
                    if p.root == root {
                        out.insert(p);
                    }
                }
            }
        }
        for &a in &self.neq_zero {
            if let Atom::Local(p) | Atom::Len(p) | Atom::CharLen(p) = a {
                if p.root == root {
                    out.insert(p);
                }
            }
        }
        for (c, ka) in &self.has_key {
            if c.root == root {
                out.insert(*c);
            }
            if let KeyAtom::Local(p) = ka {
                if p.root == root {
                    out.insert(*p);
                }
            }
        }
        out.into_iter().collect()
    }

    pub(super) fn add_edge(&mut self, u: Atom, v: Atom, mut w: i128) {
        if u == v {
            return;
        }
        if u == Atom::Zero && w == 0 && self.neq_zero.contains(&v) {
            w = -1;
        } else if v == Atom::Zero && w == 0 && self.neq_zero.contains(&u) {
            w = -1;
        }
        if let Some(&old) = self.edges.get(&(u, v)) {
            if old <= w {
                return;
            }
        }
        let prev = self.edges.insert((u, v), w);
        self.journal.push(EnvUndo::Edge((u, v), prev));
        self.model.tightened.push((u, v));
    }

    pub(super) fn add_eq(&mut self, u: Atom, v: Atom, offset: i128) {
        self.add_edge(u, v, offset);
        if let Some(back) = offset.checked_neg() {
            self.add_edge(v, u, back);
        }
    }

    pub(super) fn add_neq_zero(&mut self, a: Atom) {
        if a == Atom::Zero {
            return;
        }
        self.add_neq_zero_raw(a);
        if self.diff_ub(Atom::Zero, a).is_some_and(|w| w <= 0) {
            self.add_edge(Atom::Zero, a, -1);
        }
        if self.diff_ub(a, Atom::Zero).is_some_and(|w| w <= 0) {
            self.add_edge(a, Atom::Zero, -1);
        }
    }

    /// Record `a != 0` without running Bellman-Ford to tighten existing zero edges.
    /// Used during bulk alias/parameter copying where zero bounds are transferred explicitly.
    pub(super) fn add_neq_zero_raw(&mut self, a: Atom) {
        if a != Atom::Zero && self.neq_zero.insert(a) {
            self.journal.push(EnvUndo::NeqZero(a, false));
            self.neq_zero_added(a);
        }
    }

    /// All atoms currently mentioned in `edges` or `neq_zero`.
    pub(super) fn active_atoms(&self) -> HashSet<Atom> {
        let mut out = HashSet::with_capacity(self.edges.len() + self.neq_zero.len());
        for &(u, v) in self.edges.keys() {
            out.insert(u);
            out.insert(v);
        }
        for &a in &self.neq_zero {
            out.insert(a);
        }
        out
    }

    /// The bound an atom carries on its own, with no edge: `0 - a <= w`
    /// (`len >= 0`, an interval's low end), or with `upper` `a - 0 <= w`.
    fn own_bound(&self, a: Atom, upper: bool) -> Option<i128> {
        let w = match (a, upper) {
            (Atom::Len(_) | Atom::CharLen(_), false) => Some(0),
            (Atom::Local(p), _) => match self.get_place(p) {
                Some(AV::Int(iv)) if upper => iv.hi.map(i128::from),
                Some(AV::Int(iv)) => iv.lo.map(|l| -i128::from(l)),
                _ => None,
            },
            _ => None,
        };
        if w == Some(0) && self.neq_zero.contains(&a) { Some(-1) } else { w }
    }

    /// The difference constraints as a graph for shortest-path queries
    /// (reversed when `reverse`). With `unary`, it also carries the bounds
    /// against `Zero` of every atom it mentions and of the `unary` atoms
    /// ([`Env::own_bound`]); without, it leaves out every edge at `Zero`,
    /// for relations between atoms whose own bounds are carried separately.
    fn diff_graph(&self, reverse: bool, unary: Option<&[Atom]>) -> DiffGraph {
        let mut g = DiffGraph::default();
        let add = |g: &mut DiffGraph, u: Atom, v: Atom, w: i128| {
            let (from, to) = if reverse { (v, u) } else { (u, v) };
            g.adj.entry(from).or_default().push((to, w));
        };
        let Some(extra) = unary else {
            for (&(u, v), &w) in &self.edges {
                if u != Atom::Zero && v != Atom::Zero {
                    add(&mut g, u, v, w);
                }
            }
            return g;
        };
        let mut atoms: HashSet<Atom> = extra.iter().copied().collect();
        for (&(u, v), &w) in &self.edges {
            atoms.insert(u);
            atoms.insert(v);
            add(&mut g, u, v, w);
        }
        atoms.extend(self.neq_zero.iter().copied());
        for a in atoms {
            if let Some(w) = self.own_bound(a, false) {
                add(&mut g, Atom::Zero, a, w);
            }
            if let Some(w) = self.own_bound(a, true) {
                add(&mut g, a, Atom::Zero, w);
            }
        }
        g
    }

    /// Relations between atoms that do not pass through `Zero`.
    pub(super) fn relation_graph(&self, reverse: bool) -> DiffGraph {
        self.diff_graph(reverse, None)
    }

    /// The bound `u - v <= w` recorded for this pair itself: its edge, or what
    /// an atom carries on its own against `Zero`.
    fn direct_bound(&self, u: Atom, v: Atom) -> Option<i128> {
        let own = match (u, v) {
            (Atom::Zero, a) => self.own_bound(a, false),
            (a, Atom::Zero) => self.own_bound(a, true),
            _ => None,
        };
        [self.edges.get(&(u, v)).copied(), own].into_iter().flatten().min()
    }

    /// Whether the facts can all hold at once: every whole number and `Float`
    /// has a value left, and the bounds between atoms do not add up to `a < a`.
    ///
    /// Only what changed since the last call is looked at.
    pub(super) fn consistent(&mut self) -> bool {
        if !self.model.empty.is_empty() {
            return false;
        }
        if self.model.tightened.is_empty() {
            return true;
        }
        let mut model = std::mem::take(&mut self.model);
        let mut todo: Vec<(Atom, Atom)> = Vec::new();
        let mut waiting: HashSet<(Atom, Atom)> = HashSet::new();
        for (u, v) in model.tightened.drain(..) {
            // A length is at least 0 from its first mention on.
            let lens = [u, v].into_iter().filter(|a| matches!(a, Atom::Len(_) | Atom::CharLen(_))).map(|a| (Atom::Zero, a));
            for pair in lens.chain([(u, v)]) {
                if waiting.insert(pair) {
                    todo.push(pair);
                }
            }
        }
        while let Some((u, v)) = todo.pop() {
            waiting.remove(&(u, v));
            let Some(w) = self.direct_bound(u, v) else { continue };
            if !self.raise(&mut model, (u, v, w), &waiting) && !self.lower(&mut model, (u, v, w), &waiting) {
                todo.push((u, v));
                break;
            }
            model.bounded_by.entry(v).or_default().insert(u);
            model.bounds.entry(u).or_default().insert(v);
        }
        let consistent = todo.is_empty();
        model.tightened = todo;
        self.model = model;
        consistent
    }

    /// Make `u - v <= w` hold in `model` by raising the number of `v` alone.
    /// Returns false, with the numbers as they were, when a bound on `v` that
    /// is not `waiting` forbids it. `Zero` stays: most atoms have a bound with
    /// it.
    fn raise(&self, model: &mut Model, (u, v, w): (Atom, Atom, i128), waiting: &HashSet<(Atom, Atom)>) -> bool {
        let Some(to) = model.get(u).checked_sub(w) else { return false };
        if to <= model.get(v) {
            return true;
        }
        if v == Atom::Zero || u == v {
            return false;
        }
        let mut free = true;
        let mut bounds = model.bounds.remove(&v).unwrap_or_default();
        // An entry whose bound is gone goes too: a bound that comes back is in
        // `tightened`, and is entered again.
        bounds.retain(|&z| {
            if !free || waiting.contains(&(v, z)) {
                return true;
            }
            let Some(w) = self.direct_bound(v, z) else { return false };
            free = model.get(z).checked_add(w).is_none_or(|limit| to <= limit);
            true
        });
        model.bounds.insert(v, bounds);
        if free {
            model.value.insert(v, to);
        }
        free
    }

    /// Lower numbers of `model` until `u - v <= w` holds as well as every
    /// bound in it that is not `waiting`. Returns false, with the numbers as
    /// they were, when `v` itself would have to go down: then the bounds along
    /// the way add up to `v < v`.
    ///
    /// The atom that has to go down furthest is settled first. A bound between
    /// two atoms held before, so the one it pulls down moves no further than
    /// the one that pulls it, and each atom is settled once.
    fn lower(&self, model: &mut Model, (u, v, w): (Atom, Atom, i128), waiting: &HashSet<(Atom, Atom)>) -> bool {
        // How far `x` must go down for `x <= limit`. A sum that leaves `i128`
        // asks for nothing.
        let excess = |model: &Model, x: Atom, limit: Option<i128>| limit.and_then(|l| model.get(x).checked_sub(l)).filter(|&d| d > 0);
        let Some(d) = excess(model, u, model.get(v).checked_add(w)) else { return true };
        let mut atoms = vec![u];
        let mut heap = std::collections::BinaryHeap::from([(d, 0)]);
        let mut lowered: HashMap<Atom, i128> = HashMap::new();
        while let Some((d, i)) = heap.pop() {
            let y = atoms[i];
            if lowered.contains_key(&y) {
                continue;
            }
            if y == v {
                return false;
            }
            let to = model.get(y) - d;
            lowered.insert(y, to);
            // As in `raise`, an entry whose bound is gone goes too.
            let mut bounded = model.bounded_by.remove(&y).unwrap_or_default();
            bounded.retain(|&x| {
                let Some(w) = self.direct_bound(x, y) else { return false };
                if !lowered.contains_key(&x) && !waiting.contains(&(x, y)) {
                    if let Some(d) = excess(model, x, to.checked_add(w)) {
                        heap.push((d, atoms.len()));
                        atoms.push(x);
                    }
                }
                true
            });
            model.bounded_by.insert(y, bounded);
        }
        model.value.extend(lowered);
        true
    }

    /// Every atom's bounds against `Zero`, computed once for many queries.
    pub(super) fn zero_bounds(&self) -> ZeroBounds {
        ZeroBounds {
            lo: self.diff_graph(false, Some(&[])).shortest_from(Atom::Zero),
            hi: self.diff_graph(true, Some(&[])).shortest_from(Atom::Zero),
        }
    }

    /// Rename every occurrence of root binder `from` to `to` in place.
    /// Used by `check_exit_contracts` to carry accumulated facts across
    /// `ensures` clauses without chaining duplicate `result` nodes.
    pub(super) fn rename_root(&mut self, from: NodeId, to: NodeId) {
        if from == to {
            return;
        }
        let map_place = |p: PlaceKey| -> PlaceKey {
            if p.root == from { PlaceKey { root: to, proj: p.proj } } else { p }
        };
        let map_atom = |a: Atom| -> Atom {
            match a {
                Atom::Local(p) => Atom::Local(map_place(p)),
                Atom::Len(p) => Atom::Len(map_place(p)),
                Atom::CharLen(p) => Atom::CharLen(map_place(p)),
                other => other,
            }
        };
        if let Some(v) = self.map.remove(&from) {
            self.map.insert(to, v);
        }
        let moved_fields: Vec<(PlaceKey, AV)> = self
            .field_vals
            .keys()
            .copied()
            .filter(|p| p.root == from)
            .collect::<Vec<_>>()
            .into_iter()
            .filter_map(|p| self.field_vals.remove(&p).map(|v| (map_place(p), v)))
            .collect();
        for (p, v) in moved_fields {
            self.field_vals.insert(p, v);
        }
        let mut new_edges: HashMap<(Atom, Atom), i128> = HashMap::with_capacity(self.edges.len());
        for ((u, v), w) in self.edges.drain() {
            let nu = map_atom(u);
            let nv = map_atom(v);
            if nu == nv {
                continue;
            }
            new_edges
                .entry((nu, nv))
                .and_modify(|old| {
                    if w < *old {
                        *old = w;
                    }
                })
                .or_insert(w);
        }
        self.edges = new_edges;
        let old_nz: Vec<Atom> = self.neq_zero.drain().collect();
        for a in old_nz {
            self.neq_zero.insert(map_atom(a));
        }
        let old_hk: Vec<(PlaceKey, KeyAtom)> = self.has_key.drain().collect();
        for (cp, ka) in old_hk {
            let nka = match ka {
                KeyAtom::Local(kp) => KeyAtom::Local(map_place(kp)),
                other => other,
            };
            self.has_key.insert((map_place(cp), nka));
        }
        self.journal.clear();
        self.model = Model::default();
        let places: Vec<PlaceKey> = self.map.keys().map(|&id| PlaceKey::local(id)).chain(self.field_vals.keys().copied()).collect();
        for p in places {
            self.value_changed(p);
        }
        for a in self.neq_zero.clone() {
            self.neq_zero_added(a);
        }
        self.model.tightened.extend(self.edges.keys());
    }

    pub(super) fn add_has_key(&mut self, coll: PlaceKey, key: KeyAtom) {
        if self.has_key.insert((coll, key.clone())) {
            self.journal.push(EnvUndo::HasKey((coll, key), false));
        }
    }

    pub(super) fn has_membership(&self, coll: PlaceKey, key: &KeyAtom) -> bool {
        self.has_key.contains(&(coll, key.clone()))
    }

    pub(super) fn invalidate_expr_atoms(&mut self) {
        let drop_edges: Vec<(Atom, Atom)> = self
            .edges
            .keys()
            .copied()
            .filter(|(u, v)| matches!(u, Atom::Expr(_)) || matches!(v, Atom::Expr(_)))
            .collect();
        for k in drop_edges {
            if let Some(prev) = self.edges.remove(&k) {
                self.journal.push(EnvUndo::Edge(k, Some(prev)));
            }
        }
        let drop_nz: Vec<Atom> = self.neq_zero.iter().copied().filter(|a| matches!(a, Atom::Expr(_))).collect();
        for a in drop_nz {
            if self.neq_zero.remove(&a) {
                self.journal.push(EnvUndo::NeqZero(a, true));
            }
        }
    }

    pub(super) fn invalidate_local(&mut self, id: NodeId) {
        let drop_fields: Vec<PlaceKey> = self.field_vals.keys().copied().filter(|p| p.root == id).collect();
        for p in drop_fields {
            if let Some(prev) = self.field_vals.remove(&p) {
                self.journal.push(EnvUndo::FieldVal(p, Some(prev)));
                self.value_changed(p);
            }
        }
        let is_target = |a: Atom| matches!(a, Atom::Local(p) | Atom::CharLen(p) if p.root == id);
        // A reassigned local or `String` (or any field rooted at it) has new
        // value and `char_len` facts (both edges and `neq_zero` go).
        let drop_edges: Vec<(Atom, Atom)> = self
            .edges
            .keys()
            .copied()
            .filter(|&(u, v)| is_target(u) || is_target(v) || matches!(u, Atom::Expr(_)) || matches!(v, Atom::Expr(_)))
            .collect();
        for k in drop_edges {
            if let Some(prev) = self.edges.remove(&k) {
                self.journal.push(EnvUndo::Edge(k, Some(prev)));
            }
        }
        let drop_nz: Vec<Atom> = self.neq_zero.iter().copied().filter(|&a| is_target(a)).collect();
        self.drop_neq_zero(&drop_nz);
        let drop_keys: Vec<(PlaceKey, KeyAtom)> = self
            .has_key
            .iter()
            .filter(|(_, ka)| matches!(ka, KeyAtom::Local(p) if p.root == id))
            .cloned()
            .collect();
        for k in drop_keys {
            if self.has_key.remove(&k) {
                self.journal.push(EnvUndo::HasKey(k, true));
            }
        }
        self.invalidate_expr_atoms();
    }

    pub(super) fn invalidate_len(&mut self, id: NodeId) {
        let is_target = |a: Atom| matches!(a, Atom::Len(p) | Atom::CharLen(p) if p.root == id);
        let drop_edges: Vec<(Atom, Atom)> = self
            .edges
            .keys()
            .copied()
            .filter(|&(u, v)| is_target(u) || is_target(v) || matches!(u, Atom::Expr(_)) || matches!(v, Atom::Expr(_)))
            .collect();
        for k in drop_edges {
            if let Some(prev) = self.edges.remove(&k) {
                self.journal.push(EnvUndo::Edge(k, Some(prev)));
            }
        }
        let drop_nz: Vec<Atom> = self.neq_zero.iter().copied().filter(|&a| is_target(a)).collect();
        self.drop_neq_zero(&drop_nz);
        self.invalidate_expr_atoms();
    }

    /// Forget `a != 0` for each atom (a reassigned local, length or
    /// `char_len`: the fact described the old value).
    fn drop_neq_zero(&mut self, atoms: &[Atom]) {
        for &a in atoms {
            if self.neq_zero.remove(&a) {
                self.journal.push(EnvUndo::NeqZero(a, true));
            }
        }
    }

    pub(super) fn invalidate_keys(&mut self, id: NodeId) {
        let drop_keys: Vec<(PlaceKey, KeyAtom)> = self
            .has_key
            .iter()
            .filter(|(c, _)| c.root == id)
            .cloned()
            .collect();
        for k in drop_keys {
            if self.has_key.remove(&k) {
                self.journal.push(EnvUndo::HasKey(k, true));
            }
        }
    }

    pub(super) fn invalidate_var_full(&mut self, id: NodeId) {
        self.insert(id, AV::Top);
        self.invalidate_local(id);
        self.invalidate_len(id);
        self.invalidate_keys(id);
    }

    /// What is known now about the locals `ids` (a path the walk took since
    /// `since` may have written them), in terms that outlive that path: its
    /// own bindings (made since `since`) and `Expr` atoms are left out.
    pub(super) fn written(&self, ids: &[NodeId], since: usize) -> Written {
        let own: HashSet<NodeId> = self.journal[since..]
            .iter()
            .filter_map(|u| match u {
                EnvUndo::Val(k, None) => Some(*k),
                _ => None,
            })
            .collect();
        let root = |a: Atom| match a {
            Atom::Local(p) | Atom::Len(p) | Atom::CharLen(p) => Some(p.root),
            Atom::Zero | Atom::Expr(_) => None,
        };
        let is_written = |a: Atom| root(a).is_some_and(|r| ids.contains(&r));
        let outlives = |a: Atom| a == Atom::Zero || root(a).is_some_and(|r| !own.contains(&r));
        let mut vals: HashMap<PlaceKey, AV> = ids.iter().map(|&id| (PlaceKey::local(id), self.map.get(&id).cloned().unwrap_or(AV::Top))).collect();
        vals.extend(self.field_vals.iter().filter(|(p, _)| ids.contains(&p.root)).map(|(p, v)| (*p, v.clone())));
        let mut atoms: HashSet<Atom> = self.active_atoms().into_iter().filter(|&a| is_written(a)).collect();
        atoms.extend(ids.iter().map(|&id| Atom::Local(PlaceKey::local(id))));
        let atoms: Vec<Atom> = atoms.into_iter().collect();
        let mut rel = HashMap::new();
        for reverse in [false, true] {
            let g = self.diff_graph(reverse, Some(&atoms));
            for &a in &atoms {
                for (b, w) in g.shortest_from(a) {
                    if b != a && outlives(b) {
                        rel.insert(if reverse { (b, a) } else { (a, b) }, w);
                    }
                }
            }
        }
        Written {
            vals,
            rel,
            neq_zero: self.neq_zero.iter().copied().filter(|&a| is_written(a)).collect(),
            has_key: self
                .has_key
                .iter()
                .filter(|(c, k)| {
                    let key_root = match k {
                        KeyAtom::Local(p) => Some(p.root),
                        _ => None,
                    };
                    let roots = || [Some(c.root), key_root].into_iter().flatten();
                    roots().any(|r| ids.contains(&r)) && roots().all(|r| !own.contains(&r))
                })
                .cloned()
                .collect(),
        }
    }

    /// Replace everything known about the locals `ids` with `w`.
    ///
    /// `w` relates each written local to every atom it has any bound with,
    /// so to all others that have a constant bound. A relation `u - v <= wt`
    /// that the two atoms' own bounds already give is not recorded: queries
    /// find it from those bounds, which last as long as `u` and `v` do. This
    /// keeps the facts linear in the number of bounded locals.
    pub(super) fn install(&mut self, ids: &[NodeId], w: Written) {
        for &id in ids {
            self.invalidate_var_full(id);
        }
        for (p, v) in w.vals {
            self.insert_place(p, v);
        }
        let (bounds, relations): (Vec<_>, Vec<_>) = w.rel.into_iter().partition(|((u, v), _)| *u == Atom::Zero || *v == Atom::Zero);
        for ((u, v), wt) in bounds {
            self.add_edge(u, v, wt);
        }
        for ((u, v), wt) in relations {
            let implied = self.direct_bound(u, Atom::Zero).zip(self.direct_bound(Atom::Zero, v)).and_then(|(hi, lo)| hi.checked_add(lo));
            if implied.is_none_or(|i| wt < i) {
                self.add_edge(u, v, wt);
            }
        }
        for a in w.neq_zero {
            self.add_neq_zero_raw(a);
        }
        for (c, k) in w.has_key {
            self.add_has_key(c, k);
        }
    }

    /// Shortest-path upper bound `w` such that `src - dst <= w` (i.e. `src <= dst + w`).
    pub(super) fn diff_ub(&self, src: Atom, dst: Atom) -> Option<i128> {
        if src == dst {
            return Some(0);
        }
        let ans = self.diff_graph(false, Some(&[src, dst])).shortest_from(src).get(&dst).copied();
        if ans == Some(0) && ((src == Atom::Zero && self.neq_zero.contains(&dst)) || (dst == Atom::Zero && self.neq_zero.contains(&src))) {
            return Some(-1);
        }
        ans
    }

    pub(super) fn is_neq_zero(&self, a: Atom) -> bool {
        if a == Atom::Zero {
            return false;
        }
        self.neq_zero.contains(&a)
            || self.diff_ub(Atom::Zero, a).is_some_and(|w| w <= -1)
            || self.diff_ub(a, Atom::Zero).is_some_and(|w| w <= -1)
    }

    pub(super) fn mark(&self) -> usize {
        self.journal.len()
    }

    /// Drop every binding and fact added since `mark`.
    pub(super) fn undo(&mut self, mark: usize) {
        while self.journal.len() > mark {
            let Some(entry) = self.journal.pop() else { break };
            match entry {
                EnvUndo::Val(k, old) => {
                    match old {
                        Some(v) => self.map.insert(k, v),
                        None => self.map.remove(&k),
                    };
                    self.value_changed(PlaceKey::local(k));
                }
                EnvUndo::FieldVal(k, old) => {
                    match old {
                        Some(v) => self.field_vals.insert(k, v),
                        None => self.field_vals.remove(&k),
                    };
                    self.value_changed(k);
                }
                EnvUndo::Edge(k, old) => {
                    match old {
                        Some(w) => self.edges.insert(k, w),
                        None => self.edges.remove(&k),
                    };
                    self.model.tightened.extend(old.map(|_| k));
                }
                EnvUndo::NeqZero(a, was_present) => {
                    if was_present {
                        self.neq_zero.insert(a);
                        self.neq_zero_added(a);
                    } else {
                        self.neq_zero.remove(&a);
                    }
                }
                EnvUndo::HasKey(k, was_present) => {
                    if was_present {
                        self.has_key.insert(k);
                    } else {
                        self.has_key.remove(&k);
                    }
                }
            }
        }
    }
}

/// Bounds against `Zero` from [`Env::zero_bounds`], for the environment
/// they were computed from.
pub(super) struct ZeroBounds {
    lo: HashMap<Atom, i128>,
    hi: HashMap<Atom, i128>,
}

impl ZeroBounds {
    /// The least `w` with `0 - a <= w`, that is `a >= -w`.
    pub(super) fn lo(&self, env: &Env, a: Atom) -> Option<i128> {
        if a == Atom::Zero { Some(0) } else { self.lo.get(&a).copied().or_else(|| env.own_bound(a, false)) }
    }

    /// The least `w` with `a - 0 <= w`.
    pub(super) fn hi(&self, env: &Env, a: Atom) -> Option<i128> {
        if a == Atom::Zero { Some(0) } else { self.hi.get(&a).copied().or_else(|| env.own_bound(a, true)) }
    }

    pub(super) fn is_neq_zero(&self, env: &Env, a: Atom) -> bool {
        a != Atom::Zero && (env.neq_zero.contains(&a) || self.lo(env, a).is_some_and(|w| w <= -1) || self.hi(env, a).is_some_and(|w| w <= -1))
    }
}

/// Difference constraints `u - v <= w` as adjacency lists.
#[derive(Default)]
pub(super) struct DiffGraph {
    adj: HashMap<Atom, Vec<(Atom, i128)>>,
}

impl DiffGraph {
    pub(super) fn has_outgoing(&self, src: Atom) -> bool {
        self.adj.contains_key(&src)
    }

    /// The least weight of a path from `src` to each atom it reaches, so
    /// `src - v <= dist[v]`. Every distance is the checked sum of a real
    /// path's weights (a sum that leaves `i128` is skipped, never
    /// saturated). Relaxation runs until nothing changes, so the answer is
    /// exact and does not depend on the order edges are visited in. A
    /// negative cycle reachable from `src` means the facts contradict each
    /// other; then no bound is reported at all.
    pub(super) fn shortest_from(&self, src: Atom) -> HashMap<Atom, i128> {
        if !self.adj.contains_key(&src) {
            return HashMap::new();
        }
        let atoms = self.adj.len() + self.adj.values().flatten().filter(|(v, _)| !self.adj.contains_key(v)).map(|(v, _)| *v).collect::<HashSet<_>>().len();
        // `(distance, edges on that path)`: a shortest path with as many
        // edges as there are atoms repeats one, on a negative cycle.
        let mut dist: HashMap<Atom, (i128, usize)> = HashMap::from([(src, (0, 0))]);
        let mut queue = std::collections::VecDeque::from([src]);
        let mut queued: HashSet<Atom> = HashSet::from([src]);
        while let Some(u) = queue.pop_front() {
            queued.remove(&u);
            let (du, nu) = dist[&u];
            for &(v, w) in self.adj.get(&u).into_iter().flatten() {
                let Some(cand) = du.checked_add(w) else { continue };
                if dist.get(&v).is_none_or(|&(dv, _)| cand < dv) {
                    if nu + 1 >= atoms {
                        return HashMap::new();
                    }
                    dist.insert(v, (cand, nu + 1));
                    if queued.insert(v) {
                        queue.push_back(v);
                    }
                }
            }
        }
        dist.into_iter().map(|(a, (d, _))| (a, d)).collect()
    }
}

/// Lowest and highest possible value of an interval (unbounded ends are the
/// extremes of `Int`), widened so that arithmetic on them cannot overflow.
pub(super) fn bounds(i: Iv) -> (i128, i128) {
    (i.lo.unwrap_or(i64::MIN) as i128, i.hi.unwrap_or(i64::MAX) as i128)
}

pub(super) fn fits(x: i128) -> bool {
    x >= i64::MIN as i128 && x <= i64::MAX as i128
}

/// Can checked Int `a op b` overflow for some values in the intervals?
pub(super) fn int_may_overflow(op: BinOp, a: Iv, b: Iv) -> bool {
    let ((al, ah), (bl, bh)) = (bounds(a), bounds(b));
    match op {
        BinOp::Add => !fits(al + bl) || !fits(ah + bh),
        BinOp::Sub => !fits(al - bh) || !fits(ah - bl),
        BinOp::Mul => [al * bl, al * bh, ah * bl, ah * bh].iter().any(|p| !fits(*p)),
        // `/` is not defined on Int (rejected by the type checker).
        _ => true,
    }
}

pub(super) fn negate(op: BinOp) -> BinOp {
    match op {
        BinOp::Lt => BinOp::Ge,
        BinOp::Le => BinOp::Gt,
        BinOp::Gt => BinOp::Le,
        BinOp::Ge => BinOp::Lt,
        BinOp::Eq => BinOp::Ne,
        BinOp::Ne => BinOp::Eq,
        o => o,
    }
}

/// `a op b` ⇔ `b flip(op) a`.
pub(super) fn flip(op: BinOp) -> BinOp {
    match op {
        BinOp::Lt => BinOp::Gt,
        BinOp::Le => BinOp::Ge,
        BinOp::Gt => BinOp::Lt,
        BinOp::Ge => BinOp::Le,
        o => o,
    }
}

/// Interval of `x` such that `x op b` for some value of `b`, also tightening
/// endpoints for `x != k` when `cur` touches `k`.
pub(super) fn refine_with_cur(op: BinOp, cur: Iv, b: Iv) -> Option<Iv> {
    let dec = |v: Option<i64>| v.and_then(|x| x.checked_sub(1));
    let inc = |v: Option<i64>| v.and_then(|x| x.checked_add(1));
    match op {
        BinOp::Lt => Some(Iv { lo: None, hi: dec(b.hi) }),
        BinOp::Le => Some(Iv { lo: None, hi: b.hi }),
        BinOp::Gt => Some(Iv { lo: inc(b.lo), hi: None }),
        BinOp::Ge => Some(Iv { lo: b.lo, hi: None }),
        BinOp::Eq => Some(b),
        BinOp::Ne => {
            if b.lo.is_some() && b.lo == b.hi {
                let k = b.lo.unwrap();
                if cur.lo == Some(k) {
                    return Some(Iv { lo: k.checked_add(1), hi: None });
                }
                if cur.hi == Some(k) {
                    return Some(Iv { lo: None, hi: k.checked_sub(1) });
                }
            }
            None
        }
        _ => None,
    }
}

pub(super) fn compare(op: BinOp, a: Iv, b: Iv) -> Option<bool> {
    if a.is_empty() || b.is_empty() {
        return None;
    }
    // a < b definitely when a.hi < b.lo, definitely not when a.lo >= b.hi.
    let lt = |a: Iv, b: Iv| -> Option<bool> {
        match (a.hi, b.lo) {
            (Some(ah), Some(bl)) if ah < bl => return Some(true),
            _ => {}
        }
        match (a.lo, b.hi) {
            (Some(al), Some(bh)) if al >= bh => Some(false),
            _ => None,
        }
    };
    let le = |a: Iv, b: Iv| -> Option<bool> {
        match (a.hi, b.lo) {
            (Some(ah), Some(bl)) if ah <= bl => return Some(true),
            _ => {}
        }
        match (a.lo, b.hi) {
            (Some(al), Some(bh)) if al > bh => Some(false),
            _ => None,
        }
    };
    match op {
        BinOp::Lt => lt(a, b),
        BinOp::Le => le(a, b),
        BinOp::Gt => lt(b, a),
        BinOp::Ge => le(b, a),
        BinOp::Eq => {
            if a.lo.is_some() && a.lo == a.hi && a == b {
                Some(true)
            } else if lt(a, b) == Some(true) || lt(b, a) == Some(true) {
                Some(false)
            } else {
                None
            }
        }
        BinOp::Ne => compare(BinOp::Eq, a, b).map(|v| !v),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: Atom = Atom::Local(PlaceKey::local(NodeId(1)));
    const B: Atom = Atom::Local(PlaceKey::local(NodeId(2)));
    const C: Atom = Atom::Local(PlaceKey::local(NodeId(3)));

    #[test]
    fn linear_constants_are_exact_or_none() {
        // A constant that leaves `i128` is dropped, never saturated.
        assert_eq!(Linear::Const(i128::MAX).add_const(1), None);
        assert_eq!(Linear::Const(i128::MIN).sub(Linear::Const(1)), None);
        assert_eq!(Linear::Const(i128::MIN).neg(), None);
        assert_eq!(Linear::Single(A, i128::MIN).neg(), None);
        assert_eq!(Linear::Diff(A, B, i128::MIN).neg(), None);
        assert_eq!(Linear::Single(A, i128::MAX).add(Linear::Diff(B, A, 1)), None);
        assert_eq!(Linear::Diff(A, B, i128::MIN).sub(Linear::Diff(A, B, 1)), None);
        assert_eq!(Linear::Const(0).sub(Linear::Single(A, i128::MIN)), None);
        // In range, they are exact.
        assert_eq!(Linear::Single(A, 5).sub(Linear::Single(A, 2)), Some(Linear::Const(3)));
        assert_eq!(Linear::Single(A, 5).sub(Linear::Single(B, 2)), Some(Linear::Diff(A, B, 3)));
        assert_eq!(Linear::Single(A, i128::MAX).add(Linear::Diff(B, A, -1)), Some(Linear::Single(B, i128::MAX - 1)));
        assert_eq!(Linear::Const(7).sub(Linear::Single(A, 2)), Some(Linear::Diff(Atom::Zero, A, 5)));
    }

    #[test]
    fn add_eq_keeps_only_the_direction_it_can_represent() {
        let mut env = Env::new();
        env.add_eq(A, B, i128::MIN);
        assert_eq!(env.edges.get(&(A, B)), Some(&i128::MIN));
        assert_eq!(env.edges.get(&(B, A)), None, "`-i128::MIN` does not exist");
    }

    #[test]
    fn diff_ub_skips_paths_whose_weight_leaves_i128() {
        let mut env = Env::new();
        env.add_edge(A, B, i128::MAX);
        env.add_edge(B, C, 1);
        // The only path weighs `i128::MAX + 1`: no bound, rather than the
        // saturated (too tight) `i128::MAX`.
        assert_eq!(env.diff_ub(A, C), None);
        assert_eq!(env.diff_ub(A, B), Some(i128::MAX));
        // A real shorter path is still found.
        env.add_edge(A, C, 10);
        assert_eq!(env.diff_ub(A, C), Some(10));
    }

    #[test]
    fn reassigning_a_string_drops_its_char_len_facts() {
        let s = NodeId(4);
        let sp = PlaceKey::local(s);
        let chars = Atom::CharLen(sp);
        let mut env = Env::new();
        env.add_neq_zero(chars);
        assert!(env.is_neq_zero(chars));
        assert_eq!(env.diff_ub(Atom::Zero, chars), Some(-1));
        env.invalidate_local(s);
        assert!(!env.is_neq_zero(chars), "`s = \"\"` may make `char_len(s)` zero");
        assert_eq!(env.diff_ub(Atom::Zero, chars), Some(0), "only `char_len >= 0` remains");
        env.add_neq_zero(Atom::Len(sp));
        env.invalidate_len(s);
        assert!(!env.is_neq_zero(Atom::Len(sp)));
    }

    #[test]
    fn root_invalidation_drops_projected_field_facts_and_undoes_cleanly() {
        let mut intern = ProjInterner::new();
        let items_p = intern.intern(&["items".into()]).unwrap();
        let den_p = intern.intern(&["den".into()]).unwrap();
        let root = NodeId(10);
        let other = NodeId(11);
        let s_items = PlaceKey { root, proj: items_p };
        let s_den = PlaceKey { root, proj: den_p };
        let o_den = PlaceKey { root: other, proj: den_p };

        let mut env = Env::new();
        env.insert(root, AV::Top);
        env.insert(other, AV::Top);
        env.insert_place(s_den, AV::Int(Iv { lo: Some(1), hi: None }));
        env.insert_place(o_den, AV::Int(Iv { lo: Some(2), hi: None }));
        env.add_edge(Atom::Zero, Atom::Len(s_items), -1);
        env.add_has_key(s_items, KeyAtom::Int(0));
        assert_eq!(env.diff_ub(Atom::Zero, Atom::Local(s_den)), Some(-1));

        let m = env.mark();
        env.invalidate_var_full(root);
        assert_eq!(env.get_place(s_den), None);
        assert_eq!(env.diff_ub(Atom::Zero, Atom::Len(s_items)), Some(0));
        assert!(!env.has_membership(s_items, &KeyAtom::Int(0)));
        // Unrelated root stays intact.
        assert_eq!(env.get_place(o_den), Some(&AV::Int(Iv { lo: Some(2), hi: None })));

        env.undo(m);
        assert_eq!(env.get_place(s_den), Some(&AV::Int(Iv { lo: Some(1), hi: None })));
        assert_eq!(env.diff_ub(Atom::Zero, Atom::Len(s_items)), Some(-1));
        assert!(env.has_membership(s_items, &KeyAtom::Int(0)));
    }

    #[test]
    fn interval_transfer_at_the_i64_boundaries() {
        let top_half = Iv { lo: Some(i64::MAX - 1), hi: Some(i64::MAX) };
        // `x + 1` may overflow: the bound that would leave i64 is dropped.
        assert_eq!(top_half.add(Iv::konst(1)), Iv { lo: Some(i64::MAX), hi: None });
        assert_eq!(Iv { lo: Some(i64::MIN), hi: Some(0) }.neg(), Iv { lo: Some(0), hi: None });
        assert_eq!(Iv { lo: Some(-3), hi: Some(2) }.mul(Iv { lo: Some(i64::MIN), hi: Some(1) }), Iv::TOP);
        assert!(int_may_overflow(BinOp::Mul, Iv { lo: Some(-3037000500), hi: Some(0) }, Iv { lo: Some(-3037000500), hi: Some(0) }));
        assert!(!int_may_overflow(BinOp::Mul, Iv { lo: Some(-3037000499), hi: Some(0) }, Iv { lo: Some(-3037000499), hi: Some(0) }));
        assert!(Iv { lo: Some(0), hi: Some(i64::MIN) }.is_empty());
        assert_eq!(compare(BinOp::Lt, Iv { lo: Some(0), hi: Some(i64::MIN) }, Iv::konst(5)), None, "an empty interval decides nothing");
        // `min` is bounded above by either bound, below only by both.
        let (low, high) = (Iv { lo: None, hi: Some(3) }, Iv { lo: Some(5), hi: None });
        assert_eq!(low.min(high), Iv { lo: None, hi: Some(3) });
        assert_eq!(low.max(high), Iv { lo: Some(5), hi: None });
        assert_eq!(Iv { lo: Some(i64::MIN), hi: Some(0) }.max(Iv::konst(i64::MIN)), Iv { lo: Some(i64::MIN), hi: Some(0) });
    }

    fn holds(f: FIv, x: f64) -> bool {
        if x.is_nan() { f.nan } else { f.lo <= x && x <= f.hi }
    }

    /// Intervals over interesting ends, each with the values sampled from it.
    fn float_cases() -> Vec<(FIv, Vec<f64>)> {
        const P63: f64 = 9_223_372_036_854_775_808.0;
        let ends = [f64::NEG_INFINITY, -P63, -1.0e300, -2.5, -1.0, -0.0, 0.0, f64::MIN_POSITIVE, 0.1, 1.0, 1.8, 3.0, 1.0e300, P63.next_down(), P63, f64::INFINITY];
        let mut out = Vec::new();
        for (i, &lo) in ends.iter().enumerate() {
            for &hi in &ends[i..] {
                for nan in [false, true] {
                    let mut xs: Vec<f64> = ends.iter().copied().filter(|x| lo <= *x && *x <= hi).collect();
                    for x in [lo, hi, (lo + hi) / 2.0, lo.next_up(), hi.next_down()] {
                        if lo <= x && x <= hi {
                            xs.push(x);
                        }
                    }
                    if nan {
                        xs.push(f64::NAN);
                    }
                    out.push((FIv { lo, hi, nan }, xs));
                }
            }
        }
        out.push((FIv::point(f64::NAN), vec![f64::NAN]));
        out
    }

    #[test]
    fn float_interval_arithmetic_holds_every_ieee_result() {
        let cases = float_cases();
        for (a, xs) in &cases {
            for x in xs {
                assert!(holds(a.neg(), -x), "-{x} in -{a:?}");
                if let Some(r) = a.sqrt() {
                    assert!(holds(r, x.sqrt()), "sqrt({x}) in sqrt({a:?}) = {r:?}");
                }
            }
            for (b, ys) in cases.iter().step_by(3) {
                let (add, sub, mul, div) = (a.add(*b), a.sub(*b), a.mul(*b), a.div(*b));
                for x in xs {
                    for y in ys {
                        assert!(holds(add, x + y), "{x} + {y} in {a:?} + {b:?} = {add:?}");
                        assert!(holds(sub, x - y), "{x} - {y} in {a:?} - {b:?} = {sub:?}");
                        assert!(holds(mul, x * y), "{x} * {y} in {a:?} * {b:?} = {mul:?}");
                        assert!(holds(div, x / y), "{x} / {y} in {a:?} / {b:?} = {div:?}");
                        let ker_min = if y < x || x.is_nan() { *y } else { *x };
                        let ker_max = if x < y || y.is_nan() { *y } else { *x };
                        assert!(holds(a.min(*b), ker_min), "min({x}, {y}) in min({a:?}, {b:?})");
                        assert!(holds(a.max(*b), ker_max), "max({x}, {y}) in max({a:?}, {b:?})");
                        // Native code may fuse `x * y + 1.8` into one rounding.
                        assert!(holds(mul.add(FIv::point(1.8)), x.mul_add(*y, 1.8)), "fma({x}, {y}, 1.8) in {mul:?} + 1.8");
                    }
                }
            }
        }
    }

    #[test]
    fn float_comparisons_and_guards_follow_the_total_order() {
        use std::cmp::Ordering;
        let numpy = |x: f64, y: f64| match (x.is_nan(), y.is_nan()) {
            (true, true) => Ordering::Equal,
            (true, false) => Ordering::Greater,
            (false, true) => Ordering::Less,
            _ => x.partial_cmp(&y).unwrap(),
        };
        let truth = |op: BinOp, x: f64, y: f64| match op {
            BinOp::Lt => numpy(x, y).is_lt(),
            BinOp::Le => numpy(x, y).is_le(),
            BinOp::Gt => numpy(x, y).is_gt(),
            BinOp::Ge => numpy(x, y).is_ge(),
            BinOp::Eq => numpy(x, y).is_eq(),
            _ => numpy(x, y).is_ne(),
        };
        let cases = float_cases();
        for (a, xs) in cases.iter().step_by(2) {
            for (b, ys) in cases.iter().step_by(5) {
                for op in [BinOp::Lt, BinOp::Le, BinOp::Gt, BinOp::Ge, BinOp::Eq, BinOp::Ne] {
                    let decided = FIv::compare(op, *a, *b);
                    let (a2, b2) = FIv::assume(op, *a, *b);
                    for x in xs {
                        for y in ys {
                            let t = truth(op, *x, *y);
                            if let Some(d) = decided {
                                assert_eq!(d, t, "{x} {op:?} {y} decided {d} for {a:?}, {b:?}");
                            }
                            if t {
                                assert!(holds(a2, *x) && holds(b2, *y), "{x} {op:?} {y} kept by {a2:?}, {b2:?}");
                            }
                        }
                    }
                }
            }
        }
        // `x >= 0.0` admits `-0.0`, so `1.0 / x` may be `-inf`; it also
        // admits `NaN`, which sorts last.
        let (x, _) = FIv::assume(BinOp::Ge, FIv::TOP, FIv::point(0.0));
        assert!(holds(x, -0.0) && x.nan);
        assert_eq!(FIv::point(1.0).div(x), FIv::TOP);
        // A strict upper bound of `2^63` is what `to_int` needs.
        let (x, _) = FIv::assume(BinOp::Lt, FIv::TOP, FIv::point(9_223_372_036_854_775_808.0));
        let (x, _) = FIv::assume(BinOp::Ge, x, FIv::point(-9_223_372_036_854_775_808.0));
        assert!(x.fits_i64());
        // `x <= 10.0` rules `NaN` out; `x >= 0.0` alone does not.
        let (x, _) = FIv::assume(BinOp::Ge, FIv::TOP, FIv::point(0.0));
        assert!(!x.fits_i64());
        assert!(FIv::assume(BinOp::Le, x, FIv::point(10.0)).0.fits_i64());
        assert_eq!(FIv::from_int(Iv { lo: Some(i64::MAX), hi: None }).hi, 9_223_372_036_854_775_808.0);
        assert!(!FIv::from_int(Iv::konst(i64::MAX)).fits_i64(), "`to_float(i64::MAX)` rounds to 2^63");
    }

    /// Joining `n` bounded `var`s records their bounds, not a relation for
    /// each pair of them.
    #[test]
    fn installing_joined_locals_records_a_linear_number_of_facts() {
        let edges = |n: u32| {
            let ids: Vec<NodeId> = (1..=n).map(NodeId).collect();
            let zero_to = |env: &mut Env, hi: i64| {
                for &id in &ids {
                    env.insert(id, AV::Int(Iv { lo: Some(0), hi: Some(hi) }));
                    env.add_edge(Atom::Zero, Atom::Local(PlaceKey::local(id)), 0);
                    env.add_edge(Atom::Local(PlaceKey::local(id)), Atom::Zero, hi.into());
                }
            };
            let mut env = Env::new();
            zero_to(&mut env, 0);
            let before = env.written(&ids, env.mark());
            zero_to(&mut env, 1);
            let after = env.written(&ids, env.mark());
            env.install(&ids, before.join(after));
            env.edges.len()
        };
        assert_eq!(edges(40), 2 * edges(20));
    }

    #[test]
    fn install_keeps_a_relation_its_ends_bounds_do_not_give() {
        let (a, b) = (NodeId(1), NodeId(2));
        let mut env = Env::new();
        for id in [a, b] {
            env.insert(id, AV::Int(Iv { lo: Some(0), hi: Some(10) }));
        }
        env.add_edge(A, B, -1);
        env.add_edge(A, C, 3);
        env.add_edge(Atom::Zero, C, 0);
        let w = env.written(&[a, b], env.mark());
        env.install(&[a, b], w);
        // `a < b` is tighter than `a - b <= 10`, and `a <= c + 3` than
        // `a - c <= 9`. `b - a <= 10` follows from the bounds.
        assert_eq!(env.diff_ub(A, B), Some(-1));
        assert_eq!(env.diff_ub(A, C), Some(3));
        assert_eq!(env.diff_ub(B, A), Some(10));
        assert!(env.edges.contains_key(&(A, B)) && !env.edges.contains_key(&(B, A)));
        // Forgetting `c` leaves what is known about `a` and `b`.
        env.invalidate_var_full(NodeId(3));
        assert_eq!((env.diff_ub(A, B), env.diff_ub(B, A)), (Some(-1), Some(10)));
    }

    /// Whether the facts of `env` hold together, from all of them at once:
    /// some start reaches no fixed point exactly on a negative cycle.
    fn consistent_from_scratch(env: &Env) -> bool {
        let empty = |v: &AV| match v {
            AV::Int(iv) => iv.is_empty(),
            AV::Float(f) => f.is_empty(),
            _ => false,
        };
        if env.map.values().chain(env.field_vals.values()).any(empty) {
            return false;
        }
        let locals: Vec<Atom> = env.map.keys().map(|&id| Atom::Local(PlaceKey::local(id))).collect();
        let g = env.diff_graph(false, Some(&locals));
        let bounds: Vec<(Atom, Atom, i128)> = g.adj.iter().flat_map(|(&u, vs)| vs.iter().map(move |&(v, w)| (u, v, w))).collect();
        let mut dist: HashMap<Atom, i128> = HashMap::new();
        for _ in 0..=2 * bounds.len() + 1 {
            let mut changed = false;
            for &(u, v, w) in &bounds {
                let d = dist.get(&u).copied().unwrap_or(0) + w;
                if d < dist.get(&v).copied().unwrap_or(0) {
                    dist.insert(v, d);
                    changed = true;
                }
            }
            if !changed {
                return true;
            }
        }
        false
    }

    /// `consistent` looks only at what changed. Over random facts, forgotten
    /// locals, renames and undone paths it answers as a check of all facts does.
    #[test]
    fn consistent_agrees_with_a_check_of_every_fact() {
        let (mut yes, mut no) = (0, 0);
        for seed in 1..=400u64 {
            let mut state = seed;
            let mut pick = |n: u64| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (state >> 33) % n
            };
            let mut env = Env::new();
            let mut marks = vec![env.mark()];
            for step in 0..60 {
                let id = NodeId(1 + pick(6) as u32);
                let place = PlaceKey { root: id, proj: pick(2) as u32 };
                let mut atom = || {
                    let p = PlaceKey::local(NodeId(1 + pick(6) as u32));
                    match pick(5) {
                        0 => Atom::Zero,
                        1 => Atom::Len(p),
                        _ => Atom::Local(p),
                    }
                };
                let (u, v) = (atom(), atom());
                let n = pick(9) as i64 - 3;
                match pick(12) {
                    0..=4 => env.add_edge(u, v, n.into()),
                    5 => env.add_neq_zero(u),
                    6 => env.insert_place(place, AV::Int(Iv { lo: Some(n), hi: Some(n + pick(5) as i64 - 1) })),
                    7 => env.insert_place(place, AV::Float(FIv { lo: n as f64, hi: 3.0, nan: pick(2) == 0 })),
                    8 => env.invalidate_var_full(id),
                    9 => marks.push(env.mark()),
                    10 if pick(20) == 0 => {
                        env.rename_root(id, NodeId(100 + step));
                        marks = vec![env.mark()];
                    }
                    _ => {
                        let mark = marks.pop().unwrap_or(0);
                        env.undo(mark);
                        if marks.is_empty() {
                            marks.push(mark);
                        }
                    }
                }
                if pick(3) > 0 {
                    let expected = consistent_from_scratch(&env);
                    assert_eq!(env.consistent(), expected, "seed {seed}, step {step}: {env:?}");
                    *(if expected { &mut yes } else { &mut no }) += 1;
                }
            }
        }
        assert!(yes > 2000 && no > 2000, "both answers are tried: {yes} yes, {no} no");
    }
}
