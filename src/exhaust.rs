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

pub struct MatchReport {
    /// A value not covered by any arm, rendered as a pattern.
    pub missing: Option<String>,
    /// Indices of arms that can never match.
    pub redundant: Vec<usize>,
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
        let mut rows: Vec<Vec<DPat>> = Vec::new();
        let mut redundant = Vec::new();
        for (i, (p, guarded)) in arms.iter().enumerate() {
            let dp = self.lower(p, &ty);
            if self.useful(&rows, std::slice::from_ref(&dp), std::slice::from_ref(&ty)).is_none() {
                redundant.push(i);
            }
            if !guarded {
                rows.push(vec![dp]);
            }
        }
        let missing = self.useful(&rows, &[DPat::Wild], std::slice::from_ref(&ty)).map(|w| self.show(&w[0], &ty));
        MatchReport { missing, redundant }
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

    fn useful(&self, rows: &[Vec<DPat>], q: &[DPat], tys: &[Ty]) -> Option<Vec<DPat>> {
        if q.is_empty() {
            return if rows.is_empty() { Some(vec![]) } else { None };
        }
        let ty = &tys[0];
        match &q[0] {
            DPat::Con(h, args) => {
                let (n, ftys) = self.arity(h, ty);
                let spec = specialize(rows, h, n);
                let mut q2 = args.clone();
                q2.resize(n, DPat::Wild);
                q2.extend_from_slice(&q[1..]);
                let mut t2 = ftys;
                t2.extend_from_slice(&tys[1..]);
                self.useful(&spec, &q2, &t2).map(|w| rebuild(h.clone(), n, w))
            }
            DPat::Wild => {
                let heads: Vec<Head> = rows
                    .iter()
                    .filter_map(|r| match &r[0] {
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
                        let spec = specialize(rows, &h, n);
                        let mut q2 = vec![DPat::Wild; n];
                        q2.extend_from_slice(&q[1..]);
                        let mut t2 = ftys;
                        t2.extend_from_slice(&tys[1..]);
                        if let Some(w) = self.useful(&spec, &q2, &t2) {
                            return Some(rebuild(h, n, w));
                        }
                    }
                    None
                } else {
                    let def: Vec<Vec<DPat>> = rows.iter().filter(|r| matches!(r[0], DPat::Wild)).map(|r| r[1..].to_vec()).collect();
                    let w = self.useful(&def, &q[1..], &tys[1..])?;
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
                    let mut out = vec![head];
                    out.extend(w);
                    Some(out)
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
                        let fs: Vec<String> = names.iter().zip(&sub).map(|(n, s)| if s == "_" { n.clone() } else { format!("{}: {}", n, s) }).collect();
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

fn specialize(rows: &[Vec<DPat>], h: &Head, n: usize) -> Vec<Vec<DPat>> {
    let mut out = Vec::new();
    for r in rows {
        match &r[0] {
            DPat::Con(h2, args) if h2 == h => {
                let mut row = args.clone();
                row.resize(n, DPat::Wild);
                row.extend_from_slice(&r[1..]);
                out.push(row);
            }
            DPat::Con(..) => {}
            DPat::Wild => {
                let mut row = vec![DPat::Wild; n];
                row.extend_from_slice(&r[1..]);
                out.push(row);
            }
        }
    }
    out
}

fn rebuild(h: Head, n: usize, mut w: Vec<DPat>) -> Vec<DPat> {
    let rest = w.split_off(n.min(w.len()));
    let mut out = vec![DPat::Con(h, w)];
    out.extend(rest);
    out
}
