//! Pattern-match exhaustiveness and redundancy (Maranget's usefulness
//! algorithm), producing concrete witnesses of uncovered values.

use crate::ast::{Pat, PatKind};
use crate::resolve::{CtorId, Resolved};
use crate::types::{label_display, Subst, Ty, TyCon};

#[derive(Clone, Debug, PartialEq)]
enum Head {
    Ctor(CtorId),
    Bool(bool),
    Unit,
    Tuple(usize),
    Record(Vec<String>),
    Int(i64),
    Float(u64),
    Str(String),
}

#[derive(Clone, Debug)]
enum DPat {
    Wild,
    Con(Head, Vec<DPat>),
}

/// Maximum matrix-cell work per `match` expression before giving up with
/// `E_MATCH_TOO_COMPLEX` instead of hanging on co-NP-complete matrices.
pub const MAX_EXHAUST_WORK: usize = 10_000_000;

/// How many [`overlap`] tests are charged as one matrix cell: a test stops at
/// the first difference and copies nothing.
const OVERLAP_TESTS_PER_CELL: usize = 16;

pub struct MatchReport {
    /// A value not covered by any arm, rendered as a pattern.
    pub missing: Option<String>,
    /// Indices of arms that can never match.
    pub redundant: Vec<usize>,
    /// Set when exhaustiveness checking hit [`MAX_EXHAUST_WORK`].
    pub budget_exceeded: bool,
}

pub struct Checker<'a> {
    pub r: &'a Resolved,
    pub s: &'a Subst,
    /// Field types of a constructor applied to the type's arguments.
    pub fields_of: &'a dyn Fn(CtorId, &[Ty]) -> Vec<Ty>,
}

impl Checker<'_> {
    /// `arms`: (pattern, has_guard).
    pub fn check(&self, scrut: &Ty, arms: &[(&Pat, bool)]) -> MatchReport {
        let ty = self.s.zonk(scrut);
        // The scrutinee's type already failed to check (and was reported).
        if ty == Ty::Error {
            return MatchReport { missing: None, redundant: Vec::new(), budget_exceeded: false };
        }
        let mut rows: Vec<Vec<DPat>> = Vec::new();
        let mut redundant = Vec::new();
        let mut work = 0usize;
        // Out of budget, a match with an unguarded irrefutable arm is still
        // exhaustive.
        let total = arms.iter().any(|(p, guarded)| !guarded && self.irrefutable(&self.lower(p, &ty)));
        for (i, (p, guarded)) in arms.iter().enumerate() {
            let dp = self.lower(p, &ty);
            // Only the arms above that share a value with this one can
            // cover it. In a table of constructors that is almost none of
            // them, so such a table costs one cheap pass per arm however
            // many arms it has, and the budget is left for real matrices.
            work += rows.len() / OVERLAP_TESTS_PER_CELL;
            let above: Vec<Vec<DPat>> = rows.iter().filter(|r| overlap(&r[0], &dp)).cloned().collect();
            match self.useful(&above, std::slice::from_ref(&dp), std::slice::from_ref(&ty), &mut work) {
                Ok(None) => redundant.push(i),
                Ok(Some(_)) => {
                    if !guarded {
                        rows.push(vec![dp]);
                    }
                }
                Err(()) => {
                    return MatchReport { missing: None, redundant, budget_exceeded: !total };
                }
            }
        }
        match self.useful(&rows, &[DPat::Wild], std::slice::from_ref(&ty), &mut work) {
            Ok(w) => MatchReport { missing: w.map(|w| self.show(&w[0], &ty)), redundant, budget_exceeded: false },
            Err(()) => MatchReport { missing: None, redundant, budget_exceeded: !total },
        }
    }

    /// Does `dp` match every value: a wildcard, or the only constructor of
    /// its type applied to irrefutable patterns (`(_, _)`, `{x, y}`)?
    fn irrefutable(&self, dp: &DPat) -> bool {
        match dp {
            DPat::Wild => true,
            DPat::Con(head, args) => {
                let only = match head {
                    Head::Ctor(c) => self.r.ty(self.r.ctor(*c).type_id).ctors.len() == 1,
                    Head::Unit | Head::Tuple(_) | Head::Record(_) => true,
                    Head::Bool(_) | Head::Int(_) | Head::Float(_) | Head::Str(_) => false,
                };
                only && args.iter().all(|a| self.irrefutable(a))
            }
        }
    }

    fn lower(&self, p: &Pat, ty: &Ty) -> DPat {
        let ty = self.s.zonk(ty);
        match &p.kind {
            PatKind::Wild | PatKind::Var(_) => DPat::Wild,
            PatKind::As(_, inner) => self.lower(inner, &ty),
            PatKind::Int(i) => DPat::Con(Head::Int(*i), vec![]),
            // `0.0` and `-0.0` compare equal at run time, so they are one
            // case here (canonicalize the sign of zero).
            PatKind::Float(f) => DPat::Con(Head::Float(if *f == 0.0 { 0.0f64.to_bits() } else { f.to_bits() }), vec![]),
            PatKind::Str(s) => DPat::Con(Head::Str(s.clone()), vec![]),
            PatKind::Bool(b) => DPat::Con(Head::Bool(*b), vec![]),
            PatKind::Unit => DPat::Con(Head::Unit, vec![]),
            PatKind::Ctor(_, args) => match self.r.pat_ctor.get(&p.id) {
                Some(c) => {
                    let targs = match &ty {
                        Ty::Con(TyCon::Adt(_), a) => a.clone(),
                        _ => vec![],
                    };
                    let ftys = (self.fields_of)(*c, &targs);
                    let sub = args.iter().enumerate().map(|(i, a)| self.lower(a, ftys.get(i).unwrap_or(&Ty::Error))).collect();
                    DPat::Con(Head::Ctor(*c), sub)
                }
                None => DPat::Wild,
            },
            // Named fields are matched by position; unmentioned fields
            // (`..`) are wildcards.
            PatKind::Struct(_, fields, _) => match self.r.pat_ctor.get(&p.id) {
                Some(c) => {
                    let targs = match &ty {
                        Ty::Con(TyCon::Adt(_), a) => a.clone(),
                        _ => vec![],
                    };
                    let ftys = (self.fields_of)(*c, &targs);
                    let names = self.r.ctor(*c).field_names.clone().unwrap_or_default();
                    let sub = ftys
                        .iter()
                        .enumerate()
                        .map(|(i, fty)| match names.get(i).and_then(|n| fields.iter().find(|(f, _, _)| f == n)) {
                            Some((_, Some(sp), _)) => self.lower(sp, fty),
                            _ => DPat::Wild,
                        })
                        .collect();
                    DPat::Con(Head::Ctor(*c), sub)
                }
                None => DPat::Wild,
            },
            PatKind::Tuple(items) => {
                let tys = match &ty {
                    Ty::Tuple(t) if t.len() == items.len() => t.clone(),
                    _ => vec![Ty::Error; items.len()],
                };
                DPat::Con(Head::Tuple(items.len()), items.iter().zip(&tys).map(|(p, t)| self.lower(p, t)).collect())
            }
            PatKind::Record(fields, _) => {
                let labels = self.record_fields(&ty);
                let sub = labels
                    .iter()
                    .map(|(name, fty)| match fields.iter().find(|(n, _, _)| n == name) {
                        Some((_, Some(sp), _)) => self.lower(sp, fty),
                        _ => DPat::Wild,
                    })
                    .collect();
                DPat::Con(Head::Record(labels.iter().map(|(n, _)| n.clone()).collect()), sub)
            }
        }
    }

    fn record_fields(&self, ty: &Ty) -> Vec<(String, Ty)> {
        match ty {
            Ty::Record(row) => {
                let (labels, _) = self.s.zonk(row).row_parts();
                let mut out: Vec<(String, Ty)> = labels.into_iter().map(|(l, a)| (label_display(&l).to_string(), a.into_iter().next().unwrap_or(Ty::Error))).collect();
                out.sort_by(|a, b| a.0.cmp(&b.0));
                out
            }
            _ => vec![],
        }
    }

    /// All constructors of `ty` with their field types, if finite.
    fn signature(&self, ty: &Ty) -> Option<Vec<(Head, Vec<Ty>)>> {
        match self.s.zonk(ty) {
            Ty::Con(TyCon::Bool, _) => Some(vec![(Head::Bool(true), vec![]), (Head::Bool(false), vec![])]),
            Ty::Con(TyCon::Unit, _) => Some(vec![(Head::Unit, vec![])]),
            Ty::Con(TyCon::Adt(t), args) => {
                Some(self.r.ty(t).ctors.iter().map(|c| (Head::Ctor(*c), (self.fields_of)(*c, &args))).collect())
            }
            Ty::Tuple(items) => Some(vec![(Head::Tuple(items.len()), items)]),
            t @ Ty::Record(_) => {
                let f = self.record_fields(&t);
                Some(vec![(Head::Record(f.iter().map(|(n, _)| n.clone()).collect()), f.into_iter().map(|(_, t)| t).collect())])
            }
            _ => None,
        }
    }

    fn arity(&self, h: &Head, ty: &Ty) -> (usize, Vec<Ty>) {
        if let Some(sig) = self.signature(ty) {
            if let Some((_, tys)) = sig.into_iter().find(|(x, _)| x == h) {
                return (tys.len(), tys);
            }
        }
        match h {
            Head::Tuple(n) => (*n, vec![Ty::Error; *n]),
            Head::Record(f) => (f.len(), vec![Ty::Error; f.len()]),
            _ => (0, vec![]),
        }
    }

    fn pick_col(&self, rows: &[Vec<DPat>], q: &[DPat], tys: &[Ty]) -> usize {
        if q.len() <= 1 {
            return 0;
        }
        // Prefer a column where `q` already fixes a constructor: specialization
        // never branches and drops rows with a different head immediately.
        let mut best_con: Option<(usize, usize)> = None;
        for (c, pat) in q.iter().enumerate() {
            if let DPat::Con(h, _) = pat {
                let dropped = rows
                    .iter()
                    .filter(|r| matches!(&r[c], DPat::Con(h2, _) if h2 != h))
                    .count();
                if best_con.is_none_or(|(best_d, _)| dropped > best_d) {
                    best_con = Some((dropped, c));
                }
            }
        }
        if let Some((_, c)) = best_con {
            return c;
        }
        // Otherwise `q` is all wildcards: pick the column with the most
        // non-wildcard rows (Maranget's necessary-column heuristic), breaking
        // ties by incomplete signature (single default branch) then index.
        let mut best: Option<(usize, bool, usize)> = None;
        for c in 0..q.len() {
            let non_wild = rows.iter().filter(|r| !matches!(r[c], DPat::Wild)).count();
            if non_wild == 0 {
                continue;
            }
            if let Some((bnw, binc, _)) = best {
                if non_wild < bnw || (non_wild == bnw && binc) {
                    continue;
                }
            }
            let incomplete = match self.signature(&tys[c]) {
                Some(sig) if !sig.is_empty() => !sig.iter().all(|(h, _)| {
                    rows.iter().any(|r| matches!(&r[c], DPat::Con(h2, _) if h2 == h))
                }),
                _ => true,
            };
            let better = match best {
                None => true,
                Some((bnw, binc, _)) => non_wild > bnw || (non_wild == bnw && incomplete && !binc),
            };
            if better {
                best = Some((non_wild, incomplete, c));
            }
        }
        best.map(|(_, _, c)| c).unwrap_or(0)
    }

    fn useful(&self, rows: &[Vec<DPat>], q: &[DPat], tys: &[Ty], work: &mut usize) -> Result<Option<Vec<DPat>>, ()> {
        *work = work.saturating_add(rows.len().saturating_mul(q.len().max(1)).max(1));
        if *work > MAX_EXHAUST_WORK {
            return Err(());
        }
        if q.is_empty() {
            return Ok(if rows.is_empty() { Some(vec![]) } else { None });
        }
        if rows.is_empty() {
            return Ok(Some(q.to_vec()));
        }
        if rows.iter().any(|r| r.iter().all(|p| matches!(p, DPat::Wild))) {
            return Ok(None);
        }
        let col = self.pick_col(rows, q, tys);
        let ty = &tys[col];
        match &q[col] {
            DPat::Con(h, args) => {
                let (n, ftys) = self.arity(h, ty);
                let spec = specialize(rows, col, h, n);
                let mut q2 = args.clone();
                q2.resize(n, DPat::Wild);
                q2.extend_from_slice(&q[..col]);
                q2.extend_from_slice(&q[col + 1..]);
                let mut t2 = ftys;
                t2.extend_from_slice(&tys[..col]);
                t2.extend_from_slice(&tys[col + 1..]);
                Ok(self.useful(&spec, &q2, &t2, work)?.map(|w| rebuild_at(col, h.clone(), n, w)))
            }
            DPat::Wild => {
                let heads: Vec<Head> = rows
                    .iter()
                    .filter_map(|r| match &r[col] {
                        DPat::Con(h, _) => Some(h.clone()),
                        DPat::Wild => None,
                    })
                    .collect();
                let sig = self.signature(ty);
                let complete = match &sig {
                    Some(sig) => !sig.is_empty() && sig.iter().all(|(h, _)| heads.contains(h)),
                    None => false,
                };
                if complete {
                    for (h, ftys) in sig.unwrap() {
                        let n = ftys.len();
                        let spec = specialize(rows, col, &h, n);
                        let mut q2 = vec![DPat::Wild; n];
                        q2.extend_from_slice(&q[..col]);
                        q2.extend_from_slice(&q[col + 1..]);
                        let mut t2 = ftys;
                        t2.extend_from_slice(&tys[..col]);
                        t2.extend_from_slice(&tys[col + 1..]);
                        if let Some(w) = self.useful(&spec, &q2, &t2, work)? {
                            return Ok(Some(rebuild_at(col, h, n, w)));
                        }
                    }
                    Ok(None)
                } else {
                    let def: Vec<Vec<DPat>> = rows
                        .iter()
                        .filter(|r| matches!(r[col], DPat::Wild))
                        .map(|r| {
                            let mut row = Vec::with_capacity(r.len() - 1);
                            row.extend_from_slice(&r[..col]);
                            row.extend_from_slice(&r[col + 1..]);
                            row
                        })
                        .collect();
                    let mut q2 = Vec::with_capacity(q.len() - 1);
                    q2.extend_from_slice(&q[..col]);
                    q2.extend_from_slice(&q[col + 1..]);
                    let mut t2 = Vec::with_capacity(tys.len() - 1);
                    t2.extend_from_slice(&tys[..col]);
                    t2.extend_from_slice(&tys[col + 1..]);
                    let Some(mut w) = self.useful(&def, &q2, &t2, work)? else {
                        return Ok(None);
                    };
                    let head = match &sig {
                        Some(sig) if !heads.is_empty() => {
                            let missing = sig.iter().find(|(h, _)| !heads.contains(h));
                            match missing {
                                Some((h, ftys)) => DPat::Con(h.clone(), vec![DPat::Wild; ftys.len()]),
                                None => DPat::Wild,
                            }
                        }
                        _ => DPat::Wild,
                    };
                    w.insert(col, head);
                    Ok(Some(w))
                }
            }
        }
    }

    fn show(&self, p: &DPat, ty: &Ty) -> String {
        match p {
            DPat::Wild => "_".into(),
            DPat::Con(h, args) => {
                let (_, ftys) = self.arity(h, ty);
                let sub: Vec<String> = args.iter().enumerate().map(|(i, a)| self.show(a, ftys.get(i).unwrap_or(&Ty::Error))).collect();
                match h {
                    Head::Ctor(c) => {
                        let name = &self.r.ctor(*c).name;
                        if sub.is_empty() {
                            name.clone()
                        } else {
                            format!("{}({})", name, sub.join(", "))
                        }
                    }
                    Head::Bool(b) => b.to_string(),
                    Head::Unit => "()".into(),
                    Head::Tuple(_) => format!("({}{}", sub.join(", "), crate::fmt::tuple_end(sub.len())),
                    Head::Record(names) => {
                        let mut fs: Vec<String> = names.iter().zip(&sub).map(|(n, s)| if s == "_" { n.clone() } else { format!("{}: {}", n, s) }).collect();
                        let open = matches!(
                            self.s.zonk(ty),
                            Ty::Record(ref row) if !matches!(self.s.zonk(row).row_parts().1, Ty::RowEmpty)
                        );
                        if open {
                            fs.push("..".into());
                        }
                        format!("{{{}}}", fs.join(", "))
                    }
                    Head::Int(i) => i.to_string(),
                    Head::Float(b) => crate::fmt::float_literal(f64::from_bits(*b)),
                    Head::Str(s) => crate::fmt::escape_string(s),
                }
            }
        }
    }
}

/// Is there a value both patterns match?
fn overlap(a: &DPat, b: &DPat) -> bool {
    match (a, b) {
        (DPat::Con(h, xs), DPat::Con(g, ys)) => h == g && xs.iter().zip(ys).all(|(x, y)| overlap(x, y)),
        _ => true,
    }
}

fn specialize(rows: &[Vec<DPat>], col: usize, h: &Head, n: usize) -> Vec<Vec<DPat>> {
    let mut out = Vec::new();
    for r in rows {
        match &r[col] {
            DPat::Con(h2, args) if h2 == h => {
                let mut row = Vec::with_capacity(n + r.len() - 1);
                row.extend_from_slice(args);
                row.resize(n, DPat::Wild);
                row.extend_from_slice(&r[..col]);
                row.extend_from_slice(&r[col + 1..]);
                out.push(row);
            }
            DPat::Con(..) => {}
            DPat::Wild => {
                let mut row = Vec::with_capacity(n + r.len() - 1);
                row.resize(n, DPat::Wild);
                row.extend_from_slice(&r[..col]);
                row.extend_from_slice(&r[col + 1..]);
                out.push(row);
            }
        }
    }
    out
}

fn rebuild_at(col: usize, h: Head, n: usize, mut w: Vec<DPat>) -> Vec<DPat> {
    let mut rest = w.split_off(n.min(w.len()));
    rest.insert(col.min(rest.len()), DPat::Con(h, w));
    rest
}
