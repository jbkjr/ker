//! Abstract values for the contract prover: integer intervals ([`Iv`]),
//! abstract values ([`AV`]), linear atoms ([`Atom`], [`Linear`]) and the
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

#[derive(Clone, Debug, PartialEq)]
pub(super) enum AV {
    Int(Iv),
    Bool(Option<bool>),
    Top,
}

impl AV {
    pub(super) fn join(self, o: AV) -> AV {
        match (self, o) {
            (AV::Int(a), AV::Int(b)) => AV::Int(a.join(b)),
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

/// Symbolic integer quantity for lightweight difference-logic constraints.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Atom {
    Zero,
    Local(NodeId),
    Len(NodeId),
    /// `str::char_len(x)` of a `String` local (Unicode scalar values; the
    /// bound `str::slice` needs, never the byte length `Len`).
    CharLen(NodeId),
    Expr(NodeId),
}

/// Pure key atom for collection membership (`d.contains(k)` / `c.has(k)`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum KeyAtom {
    Local(NodeId),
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
    Edge((Atom, Atom), Option<i128>),
    NeqZero(Atom, bool),
    HasKey((NodeId, KeyAtom), bool),
}

/// Abstract values and symbolic relational facts of locals, with an undo
/// journal: a nested block, a branch or a lambda body marks the journal and
/// undoes its bindings and refinements afterwards.
#[derive(Clone, Debug, Default)]
pub(super) struct Env {
    pub(super) map: HashMap<NodeId, AV>,
    /// Difference constraints `(u, v) -> w` meaning `u - v <= w`.
    pub(super) edges: HashMap<(Atom, Atom), i128>,
    /// Atoms known to be non-zero (`a != 0`).
    pub(super) neq_zero: HashSet<Atom>,
    /// Collection membership `(coll_local, key)` known to hold.
    pub(super) has_key: HashSet<(NodeId, KeyAtom)>,
    pub(super) journal: Vec<EnvUndo>,
    /// Every outer local the walk has seen written (an assignment, a call
    /// that may write a captured `var`, a `with` or handler crossing), in
    /// order. Never undone: [`Prover::eval_tracked`] slices it to learn
    /// which locals evaluating a condition may have changed. Merge points
    /// that merely re-invalidate (joins after branches) do not log.
    pub(super) mutations: Vec<NodeId>,
}

impl Env {
    pub(super) fn new() -> Env {
        Env::default()
    }

    pub(super) fn get(&self, k: &NodeId) -> Option<&AV> {
        self.map.get(k)
    }

    pub(super) fn insert(&mut self, k: NodeId, v: AV) {
        let old = self.map.insert(k, v);
        self.journal.push(EnvUndo::Val(k, old));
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
        if self.neq_zero.insert(a) {
            self.journal.push(EnvUndo::NeqZero(a, false));
        }
        if self.diff_ub(Atom::Zero, a).is_some_and(|w| w <= 0) {
            self.add_edge(Atom::Zero, a, -1);
        }
        if self.diff_ub(a, Atom::Zero).is_some_and(|w| w <= 0) {
            self.add_edge(a, Atom::Zero, -1);
        }
    }

    pub(super) fn add_has_key(&mut self, coll: NodeId, key: KeyAtom) {
        if self.has_key.insert((coll, key.clone())) {
            self.journal.push(EnvUndo::HasKey((coll, key), false));
        }
    }

    pub(super) fn has_membership(&self, coll: NodeId, key: &KeyAtom) -> bool {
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
        let target = Atom::Local(id);
        // A reassigned `String` local has a new `char_len` too (its edges
        // and its `char_len != 0` fact both go).
        let chars = Atom::CharLen(id);
        let drop_edges: Vec<(Atom, Atom)> = self
            .edges
            .keys()
            .copied()
            .filter(|(u, v)| *u == target || *v == target || *u == chars || *v == chars || matches!(u, Atom::Expr(_)) || matches!(v, Atom::Expr(_)))
            .collect();
        for k in drop_edges {
            if let Some(prev) = self.edges.remove(&k) {
                self.journal.push(EnvUndo::Edge(k, Some(prev)));
            }
        }
        self.drop_neq_zero(&[target, chars]);
        let drop_keys: Vec<(NodeId, KeyAtom)> = self
            .has_key
            .iter()
            .filter(|(_, ka)| *ka == KeyAtom::Local(id))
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
        let target = Atom::Len(id);
        let chars = Atom::CharLen(id);
        let drop_edges: Vec<(Atom, Atom)> = self
            .edges
            .keys()
            .copied()
            .filter(|(u, v)| *u == target || *v == target || *u == chars || *v == chars || matches!(u, Atom::Expr(_)) || matches!(v, Atom::Expr(_)))
            .collect();
        for k in drop_edges {
            if let Some(prev) = self.edges.remove(&k) {
                self.journal.push(EnvUndo::Edge(k, Some(prev)));
            }
        }
        self.drop_neq_zero(&[target, chars]);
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
        let drop_keys: Vec<(NodeId, KeyAtom)> = self
            .has_key
            .iter()
            .filter(|(c, _)| *c == id)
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

    /// Shortest-path upper bound `w` such that `src - dst <= w` (i.e. `src <= dst + w`).
    pub(super) fn diff_ub(&self, src: Atom, dst: Atom) -> Option<i128> {
        if src == dst {
            return Some(0);
        }
        let mut nodes: HashSet<Atom> = HashSet::new();
        nodes.insert(Atom::Zero);
        nodes.insert(src);
        nodes.insert(dst);
        let mut edge_list: Vec<(Atom, Atom, i128)> = Vec::with_capacity(self.edges.len() + 8);
        for (&(u, v), &w) in &self.edges {
            nodes.insert(u);
            nodes.insert(v);
            edge_list.push((u, v, w));
        }
        let mut extra_atoms: Vec<Atom> = nodes.iter().copied().collect();
        for a in extra_atoms.drain(..) {
            match a {
                Atom::Len(_) | Atom::CharLen(_) => {
                    let w = if self.neq_zero.contains(&a) { -1 } else { 0 };
                    edge_list.push((Atom::Zero, a, w));
                }
                Atom::Local(id) => {
                    if let Some(AV::Int(iv)) = self.map.get(&id) {
                        if let Some(lo) = iv.lo {
                            let mut w = -(lo as i128);
                            if w == 0 && self.neq_zero.contains(&a) {
                                w = -1;
                            }
                            edge_list.push((Atom::Zero, a, w));
                        }
                        if let Some(hi) = iv.hi {
                            let mut w = hi as i128;
                            if w == 0 && self.neq_zero.contains(&a) {
                                w = -1;
                            }
                            edge_list.push((a, Atom::Zero, w));
                        }
                    }
                }
                Atom::Zero | Atom::Expr(_) => {}
            }
        }
        let mut dist: HashMap<Atom, i128> = HashMap::new();
        dist.insert(src, 0);
        let max_passes = nodes.len().min(32);
        for _ in 0..max_passes {
            let mut changed = false;
            for &(u, v, w) in &edge_list {
                if let Some(&du) = dist.get(&u) {
                    // Every distance is the exact weight of a real path, so
                    // it stays a sound bound; a sum that leaves `i128` is
                    // skipped (saturating would understate one above
                    // `i128::MAX`, a bound tighter than the facts give).
                    let Some(cand) = du.checked_add(w) else { continue };
                    if dist.get(&v).is_none_or(|&dv| cand < dv) {
                        dist.insert(v, cand);
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        let mut ans = dist.get(&dst).copied();
        if ans == Some(0) {
            if (src == Atom::Zero && self.neq_zero.contains(&dst))
                || (dst == Atom::Zero && self.neq_zero.contains(&src))
            {
                ans = Some(-1);
            }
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
                }
                EnvUndo::Edge(k, old) => {
                    match old {
                        Some(w) => self.edges.insert(k, w),
                        None => self.edges.remove(&k),
                    };
                }
                EnvUndo::NeqZero(a, was_present) => {
                    if was_present {
                        self.neq_zero.insert(a);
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

    const A: Atom = Atom::Local(NodeId(1));
    const B: Atom = Atom::Local(NodeId(2));
    const C: Atom = Atom::Local(NodeId(3));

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
        let chars = Atom::CharLen(s);
        let mut env = Env::new();
        env.add_neq_zero(chars);
        assert!(env.is_neq_zero(chars));
        assert_eq!(env.diff_ub(Atom::Zero, chars), Some(-1));
        env.invalidate_local(s);
        assert!(!env.is_neq_zero(chars), "`s = \"\"` may make `char_len(s)` zero");
        assert_eq!(env.diff_ub(Atom::Zero, chars), Some(0), "only `char_len >= 0` remains");
        env.add_neq_zero(Atom::Len(s));
        env.invalidate_len(s);
        assert!(!env.is_neq_zero(Atom::Len(s)));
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
    }
}
