//! Trait constraint solving, coherence checking, supertraits, associated
//! types, default methods, invariants and trait dispatch-edge recording.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::rc::Rc;

use crate::ast::*;
use crate::diag::RepairEdit;
use crate::resolve::*;
use crate::span::Span;
use crate::types::*;

use super::payload::{Payload, Step};
use super::tables::{builtin_assoc, builtin_instance};
use super::{checked_index_enums, By, DispatchEdges, EffCtx, Infer, Instance, InvariantInfo, Origin, ProofStep, Reach, Role, Site, SiteProof, Target, Typed, Wanted, MAX_GOAL_DEPTH, MAX_GOAL_STEPS};

/// What an instance needs: trait goals, and built-in predicates and
/// associated-type equalities; and the hand-written impls it runs.
pub(super) struct Selection {
    pub subs: Vec<(TraitId, Ty)>,
    pub preds: Vec<Pred>,
    /// The impl that is the instance, whose bounds are `subs`.
    pub imp: Option<ImplId>,
    /// Impls a derived instance may run inside a nested data type, at
    /// instantiations the walk doesn't know, each with the type as declared.
    pub reaches: Vec<(ImplId, Ty)>,
    /// Whether a derived walk met no competing impl on an inner data type.
    pub exact: bool,
}

impl Selection {
    fn goals(subs: Vec<(TraitId, Ty)>, preds: Vec<Pred>) -> Selection {
        Selection { subs, preds, imp: None, reaches: Vec::new(), exact: true }
    }
}

/// What the derived structural instance of a data type needs down to its type
/// parameters, together with whether the walk met no competing impl on an inner
/// data type.
struct DerivedNeeds {
    givens: Vec<(TraitId, Ty)>,
    preds: Vec<Pred>,
    exact: bool,
}

/// Goals already proved under one definition's givens, by goal and the role
/// it is proved in, with the steps of their proofs.
pub(super) type Proved = HashMap<(TraitId, Ty, Option<(Role, Reach)>), Vec<ProofStep>>;

/// What is known of an associated type (see `Infer::assoc_answer`).
enum Assoc {
    Is(Ty),
    /// Abstract: the skolem of this subject, in its canonical spelling
    /// (rows in label order), so every spelling of one type shares it.
    Abstract(Ty),
    /// It still depends on unification variables.
    Open,
    /// No equation, instance or given says anything.
    Unknown,
}

/// The parameters that impl head `head` mentions.
pub(super) fn mentioned(head: &Ty) -> HashSet<u32> {
    let mut found = HashSet::new();
    head.walk(&mut |t| {
        if let Ty::Gen(i) = t {
            found.insert(*i);
        }
    });
    found
}

/// Of an impl's bounds, those on a parameter that its head doesn't mention.
fn loose_bounds(head: &Scheme) -> Vec<bool> {
    let fixed = mentioned(&head.ty);
    head.bounds.iter().map(|(_, b)| !mentioned(b).is_subset(&fixed)).collect()
}

/// Does an impl head mention effects: a function type, an effect row, or an
/// effect-row parameter?
fn mentions_effects(head: &Ty, kinds: &[Kind]) -> bool {
    let mut found = kinds.contains(&Kind::EffectRow);
    head.walk(&mut |t| found |= matches!(t, Ty::Fn(..)) || matches!(t, Ty::Con(_, args) if args.iter().any(|a| matches!(a, Ty::RowEmpty | Ty::RowExt(..)))));
    found
}

/// `t` with every effect row replaced by a fresh variable of `s`.
fn any_effects(s: &mut Subst, t: &Ty) -> Ty {
    match t {
        Ty::Con(c, args) => Ty::Con(*c, args.iter().map(|a| any_effects(s, a)).collect()),
        Ty::Fn(ps, ret, _) => Ty::Fn(ps.iter().map(|p| any_effects(s, p)).collect(), Box::new(any_effects(s, ret)), Box::new(s.fresh_erow())),
        Ty::Tuple(ts) => Ty::Tuple(ts.iter().map(|t| any_effects(s, t)).collect()),
        Ty::Record(row) => {
            let (fields, tail) = row.row_parts();
            let fields = fields.into_iter().map(|(l, a)| (l, a.iter().map(|t| any_effects(s, t)).collect())).collect();
            Ty::Record(Box::new(Ty::row(fields, tail)))
        }
        Ty::RowEmpty | Ty::RowExt(..) => s.fresh_erow(),
        _ => t.clone(),
    }
}

/// How holding a dictionary of a trait gives another ([`gives`]).
#[derive(Clone, Copy, PartialEq)]
enum Via {
    /// At the same type.
    Type,
    /// At an associated type of it.
    Assoc(&'static str),
    /// At no type, but its instance runs it: on the parts of a value, and
    /// on a data type with a hand-written impl of it and none of its own.
    Parts,
}

/// What holding a dictionary of trait `tr` also gives: its supertraits;
/// from `std`, an `Iterable`'s `Iterator` (at its `Iter`) and the `Show` a
/// `Display` shows with.
fn gives(r: &Resolved, tr: TraitId) -> impl Iterator<Item = (TraitId, Via)> + '_ {
    let ti = r.trait_(tr);
    let by_std = |from: &str, to: &str, via: Via| (ti.name == from && r.modules[ti.module].is_std()).then(|| r.trait_named(to)).flatten().map(|t| (t, via));
    ti.supertraits.iter().map(|st| (*st, Via::Type)).chain(by_std("Iterable", "Iterator", Via::Assoc("Iter"))).chain(by_std("Display", "Show", Via::Parts))
}

/// The traits whose impls a whole dictionary of trait `tr` may run: `tr`
/// itself and what it gives ([`gives`]), and so on.
pub(crate) fn implied_traits(r: &Resolved, tr: TraitId) -> Vec<TraitId> {
    given(r, tr, |_| true)
}

/// The traits a dictionary of `tr` gives at the same type ([`Via::Type`]):
/// `tr` itself and its supertraits, at any depth.
pub(crate) fn with_supers(r: &Resolved, tr: TraitId) -> Vec<TraitId> {
    given(r, tr, |via| via == Via::Type)
}

/// `tr` and what it gives ([`gives`]) in the ways `follow` accepts, and so
/// on.
fn given(r: &Resolved, tr: TraitId, follow: impl Fn(Via) -> bool) -> Vec<TraitId> {
    let mut out = vec![tr];
    let mut seen: Option<HashSet<TraitId>> = None;
    let mut k = 0;
    while k < out.len() {
        for (y, via) in gives(r, out[k]) {
            if !follow(via) {
                continue;
            }
            let already = match &mut seen {
                Some(set) => !set.insert(y),
                None => out.contains(&y),
            };
            if !already {
                out.push(y);
                if seen.is_none() && out.len() > 8 {
                    seen = Some(out.iter().copied().collect());
                }
            }
        }
        k += 1;
    }
    out
}

/// The trait a structural `tr`'s instance runs on parts ([`Via::Parts`]):
/// `tr` itself but for `Display`.
pub(crate) fn shows_with(r: &Resolved, tr: TraitId) -> TraitId {
    gives(r, tr).find(|g| g.1 == Via::Parts).map_or(tr, |g| g.0)
}

/// The trait paired with `tr` by [`shows_with`] in the other direction
/// (`Display` for `Show`), if any.
fn shown_by(r: &Resolved, tr: TraitId) -> Option<TraitId> {
    let ti = r.trait_(tr);
    (ti.name == "Show" && r.modules[ti.module].is_std()).then(|| r.trait_named("Display")).flatten()
}

/// Whether `head` targets a data type with concrete or repeated type arguments.
fn is_specialized_adt_head(head: &Scheme) -> bool {
    let Ty::Con(TyCon::Adt(_), hargs) = &head.ty else { return false };
    for (i, a) in hargs.iter().enumerate() {
        let Ty::Gen(k) = a else { return true };
        if hargs[..i].iter().any(|b| matches!(b, Ty::Gen(j) if j == k)) {
            return true;
        }
    }
    false
}

/// The `(trait, associated type name)` pairs a dictionary of `tr` gives at an
/// associated type ([`Via::Assoc`]): `Iterator` at `Iter` for `Iterable`.
pub(crate) fn assoc_gives(r: &Resolved, tr: TraitId) -> Vec<(TraitId, &'static str)> {
    gives(r, tr)
        .filter_map(|(g, via)| match via {
            Via::Assoc(name) => Some((g, name)),
            Via::Type | Via::Parts => None,
        })
        .collect()
}

/// The method of trait `tr` that a call of method `m` of trait `called`
/// runs, through an instance of `tr`: `m` itself when `called` is `tr`,
/// and `show` when `called` shows with `tr` (`Display` on a type with a
/// hand-written `Show`, or on parts of a value); `None` when it runs none
/// of `tr`'s methods by itself.
pub(crate) fn method_runs(r: &Resolved, tr: TraitId, called: TraitId, m: u32) -> Option<u32> {
    if called == tr {
        Some(m)
    } else if shows_with(r, called) == tr {
        r.trait_(tr).methods.iter().position(|m| m.name == "show").map(|i| i as u32)
    } else {
        None
    }
}

/// Whether the built-in structural instances of `tr` (on arrays, tuples,
/// records, tensors and derived data types) call the parts' method only on
/// parts of their arguments ([`Reach::Parts`]): `tr` is structural and each
/// of its methods takes values of its type and returns none, so parts of
/// the arguments are the only such values an instance has to pass. Both
/// back ends pass the parts of each argument in that argument's position
/// (`Machine::cmp_hooked` and `Machine::shown`, native's compare and show
/// helpers). `Arbitrary` makes its values instead.
pub(crate) fn on_parts(r: &Resolved, tr: TraitId) -> bool {
    let ti = r.trait_(tr);
    let is_a = |t: &TypeExpr| matches!(t, TypeExpr::Var(v, _) if *v == ti.param);
    ti.structural && ti.methods.iter().all(|m| !m.params.is_empty() && m.params.iter().all(|(_, t)| is_a(t)) && !is_a(&m.ret))
}

impl Typed {
    /// Is variable `v`, unknown when checking is over, one that instances
    /// proved the goals on whatever it is? Any type serves for it then.
    pub fn selects_nothing(&self, v: u32) -> bool {
        self.unasked.iter().any(|t| {
            let mut vs = Vec::new();
            self.subst.free_vars(t, &mut vs);
            vs.contains(&v)
        })
    }

    /// When `tr[t]` holds, seen from module `from`: the one rule that the
    /// checker's solver ([`Infer::instance_goals`]) and the check of a closed
    /// goal ([`Typed::holds`]) apply. A hand-written impl whose head matches
    /// answers (`imp`, with its `where` bounds and predicates): for a
    /// structural trait only on a data type, where an impl of the trait it
    /// shows with ([`shows_with`]) answers too, and for any other trait
    /// after a built-in instance. Else the built-in or derived instance
    /// answers, with its sub-goals: a structural instance asks of each part
    /// the trait it shows parts with ([`shows_with`]), but of a type
    /// variable `tr` itself, whose dictionary gives that trait ([`gives`]),
    /// as [`Typed::derived_goals`] does of fields. `s` binds `t`'s unknowns.
    pub(super) fn instance_goals(&self, r: &Resolved, tr: TraitId, t: &Ty, from: usize, s: &Subst) -> Result<Selection, ()> {
        let z = &s.zonk(t);
        let by_impl = |c: TraitId| {
            let Some(Instance::Impl(imp, args)) = self.explicit_instance(r, c, z) else { return None };
            let head = &self.impl_heads[&imp];
            let subs = head.bounds.iter().map(|(bt, b)| (*bt, b.instantiate(&args))).collect();
            let preds = head.preds.iter().map(|p| p.map(&mut |x| x.instantiate(&args))).collect();
            Some(Selection { subs, preds, imp: Some(imp), reaches: Vec::new(), exact: true })
        };
        if !r.trait_(tr).structural {
            return builtin_instance(r, tr, t).map(|subs| Selection::goals(subs, vec![])).or_else(|| by_impl(tr)).ok_or(());
        }
        let parts = shows_with(r, tr);
        let part = |a: &Ty| (if matches!(a, Ty::Var(_) | Ty::Rigid(_)) { tr } else { parts }, a.clone());
        let fields = |labels: Vec<(String, Vec<Ty>)>| labels.into_iter().flat_map(|(_, a)| a).map(|a| part(&a));
        let subs = match z {
            Ty::Con(TyCon::Adt(tid), args) => return [tr, parts].into_iter().find_map(by_impl).map_or_else(|| self.derived_goals(r, tr, *tid, args, from, s), Ok),
            // v0.8: a tensor's shape and `DynFin[n]`'s runtime size `n` are
            // phantom index-set parameters; Law Zero `==`/`<`/`show`/`Display`
            // depend only on runtime values.
            Ty::Con(TyCon::Tensor, args) => args.first().map(|a| vec![part(a)]).unwrap_or_default(),
            Ty::Con(TyCon::DynFin, _) => vec![],
            Ty::Con(_, args) | Ty::Tuple(args) => args.iter().map(part).collect(),
            Ty::RowEmpty => vec![],
            Ty::Record(_) | Ty::RowExt(..) => {
                let row = match z {
                    Ty::Record(row) => &**row,
                    _ => z,
                };
                let (labels, tail) = row.row_parts();
                match tail {
                    Ty::RowEmpty | Ty::Error => fields(labels).collect(),
                    Ty::Var(_) | Ty::Rigid(_) => fields(labels).chain([(tr, tail)]).collect(),
                    _ => return Err(()),
                }
            }
            _ => return Err(()),
        };
        Ok(Selection::goals(subs, vec![]))
    }

    /// Whether the program holds a hand-written impl of `tr`, or of a trait
    /// paired with it via [`shows_with`] / [`shown_by`], targeting data type
    /// `u` with concrete or repeated type arguments.
    fn has_specialized_adt_impl(&self, r: &Resolved, tr: TraitId, u: TypeId) -> bool {
        let specialized = |c: TraitId| {
            self.impl_index
                .for_con(c, TyCon::Adt(u))
                .iter()
                .filter_map(|id| self.impl_heads.get(id))
                .any(is_specialized_adt_head)
        };
        if specialized(tr) {
            return true;
        }
        let parts = shows_with(r, tr);
        if parts != tr && specialized(parts) {
            return true;
        }
        shown_by(r, tr).is_some_and(specialized)
    }

    /// Whether data type `u`, met inside a derived walk for `tr` (using
    /// `field_tr` on fields), has an impl that may answer at a concrete type
    /// in place of the walk.
    fn has_competing_adt_impl(&self, r: &Resolved, tr: TraitId, field_tr: TraitId, u: TypeId) -> bool {
        if field_tr != tr && !self.impl_index.for_con(tr, TyCon::Adt(u)).is_empty() {
            return true;
        }
        self.has_specialized_adt_impl(r, field_tr, u)
    }

    /// Structural trait sub-goals for a nominal ADT `tid[args]` that has no
    /// hand-written `impl` of `tr`: walk what its values hold (see
    /// `payload`), stopping at data types with their own hand-written impl,
    /// which become goals. Functions, foreign handles and opaque types seen
    /// from outside their module without an opt-in `derive` have no
    /// instance; type variables and open row tails become goals. In
    /// declaration mode, where the walk does not know the instantiations,
    /// no goal is built from a type, and every impl of the type may run
    /// (see [`Self::covering_impl`]). It looks from module `from`; `s`
    /// binds the unknowns and knows the kinds of rigid variables.
    pub(super) fn derived_goals(&self, r: &Resolved, tr: TraitId, tid: TypeId, args: &[Ty], from: usize, s: &Subst) -> Result<Selection, ()> {
        let trn = r.trait_(tr).name.as_str();
        // Structural `Display` on a composite ADT lowers via `BuiltinOp::Show`,
        // so nested opaque ADTs must satisfy `Show` (not just `Display`).
        let field_tr = shows_with(r, tr);
        let field_trn = r.trait_(field_tr).name.as_str();
        let root = s.zonk(&Ty::Con(TyCon::Adt(tid), args.to_vec()));
        let mut sel = Selection::goals(Vec::new(), Vec::new());
        // The context is the module the walk looks from: an opaque type that
        // opts in shows its fields from its own module.
        let mut w = Payload::new(root, from);
        let mut is_root = true;
        while let Some(n) = w.next() {
            let step = match &n.ty {
                // Effects matter only to the functions that perform them.
                _ if n.effect_row => Step::Over,
                Ty::Fn(..) => return Err(()),
                Ty::Rigid(v) if s.rigid_kind(*v) == Kind::EffectRow => return Err(()),
                Ty::Var(_) | Ty::Rigid(_) => {
                    if !sel.subs.contains(&(tr, n.ty.clone())) {
                        sel.subs.push((tr, n.ty.clone()));
                    }
                    Step::Over
                }
                Ty::Con(TyCon::Adt(u), _) => {
                    let u_info = r.ty(*u);
                    let at_root = std::mem::replace(&mut is_root, false);
                    if !at_root && self.has_competing_adt_impl(r, tr, field_tr, *u) {
                        sel.exact = false;
                    }
                    if n.approx {
                        // Its arguments are unknown, but they are visited
                        // and must satisfy `tr` themselves; the fields too,
                        // unless one impl covers every instantiation.
                        let covered = self.covering_impl(r, field_tr, *u)?;
                        for imp in r.impls.iter().filter(|i| i.trait_id == Some(field_tr)) {
                            if matches!(self.impl_heads.get(&imp.id).map(|h| &h.ty), Some(Ty::Con(TyCon::Adt(v), _)) if v == u) && !sel.reaches.iter().any(|(i, _)| *i == imp.id) {
                                sel.reaches.push((imp.id, n.ty.clone()));
                            }
                        }
                        if covered {
                            w.step(self.decls(r), &n, Step::Over);
                            continue;
                        }
                    } else if !at_root && self.matching_head(r, field_tr, &n.ty).is_some() {
                        if !sel.subs.contains(&(field_tr, n.ty.clone())) {
                            sel.subs.push((field_tr, n.ty.clone()));
                        }
                        w.step(self.decls(r), &n, Step::Over);
                        continue;
                    }
                    let check_name = if at_root { trn } else { field_trn };
                    let opted_in = u_info.derives.iter().any(|d| d == check_name);
                    if u_info.foreign.is_some() || (u_info.opaque && u_info.module != n.ctx && !opted_in) {
                        return Err(());
                    }
                    if opted_in {
                        Step::IntoAs(u_info.module)
                    } else {
                        Step::Into
                    }
                }
                _ => Step::Into,
            };
            w.step(self.decls(r), &n, step);
        }
        Ok(sel)
    }

    /// For an instantiation of data type `u` the walk doesn't know, whose
    /// arguments are visited: `Ok(true)` when one hand-written impl of `tr`
    /// covers every instantiation, asking no more than `tr` of its
    /// arguments, so the fields don't matter; `Ok(false)` when every impl
    /// asks no more than that (or there is none), so whichever applies, the
    /// arguments and the fields (for the derived operation) suffice; `Err`
    /// when an impl asks more.
    fn covering_impl(&self, r: &Resolved, tr: TraitId, u: TypeId) -> Result<bool, ()> {
        let heads: Vec<&Scheme> = r
            .impls
            .iter()
            .filter(|imp| imp.trait_id == Some(tr))
            .filter_map(|imp| self.impl_heads.get(&imp.id))
            .filter(|h| matches!(&h.ty, Ty::Con(TyCon::Adt(v), _) if *v == u))
            .collect();
        let modest = |h: &Scheme| h.preds.is_empty() && h.bounds.iter().all(|(bt, b)| *bt == tr && matches!(b, Ty::Gen(_)));
        if !heads.iter().all(|h| modest(h)) {
            return Err(());
        }
        Ok(heads.iter().any(|h| {
            let Ty::Con(_, hargs) = &h.ty else { return false };
            let distinct: HashSet<u32> = hargs.iter().filter_map(|a| if let Ty::Gen(k) = a { Some(*k) } else { None }).collect();
            distinct.len() == hargs.len()
        }))
    }
}

impl<'r> Infer<'r> {
    pub(super) fn check_coherence(&mut self) {
        let r = self.r;
        let impls: Vec<&ImplInfo> = r.impls.iter().filter(|i| i.trait_id.is_some()).collect();
        for (i, a) in impls.iter().enumerate() {
            let Some(ha) = self.out.impl_heads.get(&a.id).cloned() else { continue };
            let tr = a.trait_id.unwrap();
            let src = r.def(a.def).source;
            let span = r.def(a.def).span;
            // Against builtin instances.
            let probes = [Ty::int(), Ty::float(), Ty::string(), Ty::array(self.s.fresh_ty())];
            for p in probes {
                let builtin = self.s.probe(|s| {
                    let x = s.instantiate(&ha);
                    (s.unify(&x, &p).is_ok() && builtin_instance(r, tr, &s.zonk(&p)).is_some()).then(|| TyPrinter::new(r, s).ty(&p))
                });
                if let Some(shown) = builtin {
                    self.source = src;
                    let msg = format!("This impl of `{}` overlaps with the built-in one for `{}`.", r.trait_(tr).name, shown);
                    self.error("E_COHERENCE", span, msg);
                }
            }
            for b in impls.iter().skip(i + 1) {
                if b.trait_id != Some(tr) {
                    continue;
                }
                let Some(hb) = self.out.impl_heads.get(&b.id) else { continue };
                let exact = self.s.probe(|s| {
                    let (x, y) = (s.instantiate(&ha), s.instantiate(hb));
                    s.unify(&x, &y).is_ok()
                });
                // An impl is picked without looking at effects, so effects
                // alone cannot tell two impls apart.
                let by_effects = !exact
                    && self.s.probe(|s| {
                        let (x, y) = (s.instantiate(&ha), s.instantiate(hb));
                        let (x, y) = (any_effects(s, &x), any_effects(s, &y));
                        s.unify(&x, &y).is_ok()
                    });
                let overlap = exact || by_effects;
                if overlap {
                    self.source = r.def(b.def).source;
                    let msg = format!("Two impls of `{}` overlap: `{}` and `{}`. Each type may have only one.", r.trait_(tr).name, r.def(a.def).name, r.def(b.def).name);
                    let bspan = r.def(b.def).span;
                    let d = self.error("E_COHERENCE", bspan, msg);
                    if by_effects {
                        d.hint = Some("Their types differ only in effects, which do not select an impl. Wrap one of them in its own `struct`.".into());
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Associated types and supertraits

    /// The trait whose associated type `name` a projection on `subj` means:
    /// one that a bound written on `subj` mentions (a given, or one of
    /// `Infer::written_bounds`), else the only trait declaring it. `None` when several do: the signature must say which.
    fn assoc_owner(&self, subj: &Ty, name: &str) -> Option<TraitId> {
        let declares = |t: TraitId| self.trait_assoc.get(&t).and_then(|v| v.iter().find(|(n, _)| n == name).map(|(_, o)| *o));
        let bound = self.givens.iter().chain(&self.written_bounds).filter(|(_, g)| self.s.zonk(g) == self.s.zonk(subj)).find_map(|(t, _)| declares(*t));
        let mut all = self.r.traits.iter().filter(|t| t.assoc_types.iter().any(|n| n == name)).map(|t| t.id);
        bound.or_else(|| all.next().filter(|_| all.next().is_none()))
    }

    /// `vn::name` in a signature whose bounds don't say which trait's `name`
    /// it is: every trait that has one, its own or a supertrait's, may be
    /// the bound to add.
    fn projection_needs_bound(&mut self, vn: &str, name: &str, m: usize, span: Span) -> Ty {
        let mut names: Vec<String> = self.r.traits.iter().filter(|t| self.trait_assoc.get(&t.id).is_some_and(|v| v.iter().any(|(n, _)| n == name))).map(|t| t.name.clone()).collect();
        names.sort();
        names.dedup();
        let quoted: Vec<String> = names.iter().map(|t| format!("`{t}`")).collect();
        let bounds: Vec<String> = names.iter().map(|t| format!("`where {t}[{vn}]`")).collect();
        let msg = format!("`{vn}::{name}` needs `{vn}` to implement a trait with the associated type `{name}` ({}), but this signature doesn't say so.", quoted.join(", "));
        let hint = match bounds.as_slice() {
            [one] => format!("Add {one}."),
            _ => format!("Add whichever of {} `{vn}` implements.", bounds.join(", ")),
        };
        self.error_in(m, "E_MISSING_BOUND", span, msg).hint = Some(hint);
        Ty::Error
    }

    /// `c::Item` in a signature, where the type variable `vn` is `subj`.
    pub(super) fn projection(&mut self, vn: &str, subj: &Ty, name: &str, m: usize, span: Span) -> Ty {
        if !self.r.traits.iter().any(|t| t.assoc_types.iter().any(|n| n == name)) {
            let msg = format!("No trait declares an associated type named `{}`.", name);
            self.error_in(m, "E_UNKNOWN_ASSOC_TYPE", span, msg);
            return Ty::Error;
        }
        let z = self.s.zonk(subj);
        // A declaration's own parameter: nothing fixes its type there.
        if matches!(z, Ty::Gen(_)) {
            let msg = "An associated-type projection like `c::Item` can only appear in a function signature, on one of its type variables.";
            self.error_in(m, "E_UNSUPPORTED", span, msg);
            return Ty::Error;
        }
        let kind = match z {
            Ty::Rigid(v) => Some(self.s.rigid_kind(v)),
            Ty::Var(v) => Some(self.s.var_kind(v)),
            _ => None,
        };
        if let Some(k) = kind.filter(|k| k.is_row()) {
            let msg = format!("`{}` is {}, so it cannot have an associated type `{}`.", self.show(&z), k.describe(), name);
            self.error_in(m, "E_KIND_MISMATCH", span, msg);
            return Ty::Error;
        }
        let Some(tr) = self.assoc_owner(subj, name) else { return self.projection_needs_bound(vn, name, m, span) };
        let out = match self.assoc_answer(tr, &z, name) {
            Assoc::Is(t) => return t,
            Assoc::Abstract(z) => self.assoc_skolem(tr, &z, name),
            Assoc::Open => {
                if let Some(out) = self.proj_log.iter().find_map(|p| match p {
                    Pred::AssocEq(t, s, n, o) if *t == tr && super::ty_eq_norm(&self.s.zonk(s), &z) && n == name => Some(o.clone()),
                    _ => None,
                }) {
                    return out;
                }
                // The projection asks for the trait itself where no bound does.
                if !self.givens.iter().any(|(t, g)| *t == tr && super::ty_eq_norm(&self.s.zonk(g), &z)) {
                    self.wanted.push(Wanted { tr, ty: z.clone(), span, source: self.r.modules[m].source, def: self.def, origin: Origin::Bound, site: None, spent: Default::default() });
                }
                self.s.fresh_ty()
            }
            Assoc::Unknown => return self.projection_needs_bound(vn, name, m, span),
        };
        self.proj_log.push(Pred::AssocEq(tr, z, name.to_string(), out.clone()));
        out
    }

    /// What the associated type `name` of `tr` is at `ty` for the current
    /// definition. Every question about an associated type is answered
    /// here:
    /// 1. a given equation `tr[ty, name = X]` says `X`;
    /// 2. otherwise the instance selected for `ty` (built-in or impl) says
    ///    its type;
    /// 3. otherwise, when a given proves `tr[ty]`, it is abstract, the
    ///    same skolem every time for `(tr, ty, name)`;
    /// 4. otherwise nothing is known: open while `ty` has unification
    ///    variables, else unknown (the trait goal `tr[ty]` fails too).
    fn assoc_answer(&mut self, tr: TraitId, ty: &Ty, name: &str) -> Assoc {
        let z = self.s.zonk(ty);
        if z == Ty::Error {
            return Assoc::Is(Ty::Error);
        }
        let given = self.pred_givens.iter().find_map(|g| match g {
            Pred::AssocEq(t, s, n, x) if *t == tr && n == name && super::ty_eq_norm(&self.s.zonk(s), &z) => Some(x.clone()),
            _ => None,
        });
        if let Some(x) = given {
            return Assoc::Is(x);
        }
        if matches!(z, Ty::Var(_)) {
            return Assoc::Open;
        }
        if let Some(t) = builtin_assoc(self.r, tr, name, &z) {
            return Assoc::Is(t);
        }
        if let Ok(Some((imp, args))) = self.matching_impl(tr, &z, false) {
            return Assoc::Is(self.out.impl_assoc.get(&(imp, name.to_string())).map_or(Ty::Error, |a| a.instantiate(&args)));
        }
        let mut open = false;
        z.walk(&mut |x| open |= matches!(x, Ty::Var(_)));
        if open {
            Assoc::Open
        } else if self.givens.iter().any(|(t, g)| *t == tr && super::ty_eq_norm(&self.s.zonk(g), &z)) {
            Assoc::Abstract(z.canonical(true))
        } else {
            Assoc::Unknown
        }
    }

    /// The abstract associated type `name` of `ty` under a given `tr[ty]`.
    fn assoc_skolem(&mut self, tr: TraitId, ty: &Ty, name: &str) -> Ty {
        let key = (tr, ty.clone(), name.to_string());
        if let Some(t) = self.assoc_skolems.get(&key) {
            return t.clone();
        }
        let shown = format!("{}::{}", self.show(ty), name);
        let t = self.s.fresh_rigid(&shown, Kind::Type);
        self.assoc_skolems.insert(key, t.clone());
        t
    }

    /// The associated type `name` of `tr` at `ty`, `None` while it is open.
    /// Where nothing is known it is `Ty::Error`: the trait goal `tr[ty]`
    /// that comes with every associated-type goal reports it.
    pub(super) fn assoc_of(&mut self, tr: TraitId, ty: &Ty, name: &str) -> Option<Ty> {
        match self.assoc_answer(tr, ty, name) {
            Assoc::Is(t) => Some(t),
            Assoc::Abstract(z) => Some(self.assoc_skolem(tr, &z, name)),
            Assoc::Open => None,
            Assoc::Unknown => Some(Ty::Error),
        }
    }

    /// Solve `AssocEq(tr, subj, name, out)`; `false` while it is open.
    pub(super) fn solve_assoc(&mut self, tr: TraitId, subj: &Ty, name: &str, out: &Ty, span: Span) -> bool {
        let Some(t) = self.assoc_of(tr, subj, name) else { return false };
        self.unify_at(&t, out, span);
        true
    }

    /// Does `AssocEq(tr, subj, name, out)` hold, without solving anything?
    /// An abstract associated type equals only its own skolem.
    pub(super) fn assoc_eq_holds(&mut self, tr: TraitId, subj: &Ty, name: &str, out: &Ty) -> bool {
        let o = self.s.zonk(out);
        match self.assoc_answer(tr, subj, name) {
            Assoc::Is(Ty::Error) => true,
            Assoc::Is(t) => super::ty_eq_norm(&self.s.zonk(&t), &o),
            Assoc::Abstract(z) => self.assoc_skolems.get(&(tr, z, name.to_string())).is_some_and(|sk| *sk == o),
            Assoc::Open | Assoc::Unknown => false,
        }
    }

    /// Retry associated-type goals that were stuck on unification variables,
    /// each under its definition's givens (as `solve` does). A definition
    /// without a complete signature has none: its signature's equations
    /// are its goals until it is generalized.
    pub(super) fn retry_assoc(&mut self) {
        let goals = std::mem::take(&mut self.assoc_deferred);
        let saved_givens = self.givens.clone();
        let saved_preds = self.pred_givens.clone();
        let saved = self.source;
        for (p, span, src, def) in goals {
            if let Pred::AssocEq(tr, subj, n, out) = &p {
                self.source = src;
                match def.and_then(|d| self.sigs.get(&d).map(|sig| (d, sig))) {
                    Some((d, sig)) if self.pre_schemes.contains_key(&d) => {
                        let (g, ps) = (sig.givens.clone(), sig.preds.clone());
                        self.givens = self.with_supers(g);
                        self.pred_givens = ps;
                    }
                    Some(_) => {
                        self.givens.clear();
                        self.pred_givens.clear();
                    }
                    None => {
                        self.givens = saved_givens.clone();
                        self.pred_givens = saved_preds.clone();
                    }
                }
                if !self.solve_assoc(*tr, subj, n, out, span) {
                    self.assoc_deferred.push((p.clone(), span, src, def));
                }
            }
        }
        self.source = saved;
        self.givens = saved_givens;
        self.pred_givens = saved_preds;
    }

    /// Default method bodies, checked once and generically (against a
    /// rigid trait parameter whose only instance is the trait itself), and
    /// type invariants (pure `Bool` expressions with the fields in scope).
    pub(super) fn check_defaults_and_invariants(&mut self) {
        let r = self.r;
        for t in &r.traits {
            let Some(td) = t.def else { continue };
            let ItemKind::Trait(decl) = &r.item(td).kind else { continue };
            for (mi, op) in decl.methods.iter().enumerate() {
                let Some(body) = &op.default_body else { continue };
                let Some(ms) = self.out.method_schemes.get(&(t.id, mi as u32)).cloned() else { continue };
                self.enter_def(td);
                let head = self.s.fresh_rigid(&t.param, Kind::Type);
                self.givens = self.with_supers(vec![(t.id, head.clone())]);
                let assoc = self.trait_assoc.get(&t.id).cloned().unwrap_or_default();
                // The parameter, the associated types, the method's own
                // variables.
                let mut args = vec![head.clone()];
                for (n, owner) in &assoc {
                    let at = self.assoc_of(*owner, &head, n).unwrap_or(Ty::Error);
                    args.push(at);
                }
                for i in args.len()..ms.kinds.len() {
                    args.push(self.s.fresh_rigid(&ms.names[i], ms.kinds[i]));
                }
                for (name, ty) in ms.names.iter().zip(&args) {
                    self.tvs.insert(name.clone(), ty.clone());
                }
                self.out.default_generic_vars.insert((t.id, mi as u32), args.clone());
                let Ty::Fn(params, ret, row) = ms.ty.instantiate(&args) else { continue };
                self.default_method = Some((t.id, mi as u32));
                self.total = op.is_total;
                self.div_infer = false;
                let boundary = op.row.is_some().then(|| (*row).clone());
                self.ambient = *row;
                self.ctx.push(EffCtx::Fn {
                    name: op.name.clone(),
                    ret_span: None,
                    ret_wrap_parens: false,
                    row: op.row.clone(),
                    boundary,
                    local: false,
                    must_finish: op.is_total.then_some(MustFinish::Written),
                });
                let ids = r.default_params.get(&(t.id, mi as u32)).cloned().unwrap_or_default();
                for ((id, (n, _)), pt) in ids.iter().zip(&op.params).zip(&params) {
                    self.bind(*id, n, pt.clone());
                }
                self.ret_stack.push((*ret).clone());
                self.block(body, Some(&ret));
                self.ret_stack.pop();
                self.resolve_tail_goals();
                self.check_pending_preds();
                self.finish_group(&[], &[], true);
                self.total = false;
                self.default_method = None;
            }
        }
        for ti in &r.types {
            let Some(d) = ti.def else { continue };
            let invs = match &r.item(d).kind {
                ItemKind::Type(t) => &t.invariants,
                ItemKind::Struct(st) => &st.invariants,
                _ => continue,
            };
            if invs.is_empty() {
                continue;
            }
            self.enter_def(d);
            let rig: Vec<Ty> = ti.params.iter().zip(&ti.param_kinds).map(|(p, k)| self.s.fresh_rigid(p, *k)).collect();
            if let [c] = ti.ctors.as_slice() {
                let ftys = self.fields_of(*c, &rig);
                let names = r.ctor(*c).field_names.clone().unwrap_or_default();
                for (i, n) in names.iter().enumerate() {
                    if let (Some(id), Some(ft)) = (r.field_binders.get(&(*c, i)), ftys.get(i)) {
                        self.bind(*id, n, ft.clone());
                    }
                }
            }
            self.out.invariant_vars.insert(ti.id, rig);
            // Pure and total, like contracts and assertions.
            self.ambient = Ty::RowEmpty;
            self.contract_marks.push((self.scope.len(), self.active_conts.len()));
            for inv in invs {
                self.ctx.push(EffCtx::Assert(if inv.is_spec { "spec invariant" } else { "invariant" }));
                self.callable_stack.push(super::LoopOwner::Check(inv.expr.id));
                self.expr(&inv.expr, Some(&Ty::bool()));
                self.callable_stack.pop();
                self.out.invariants.push(InvariantInfo { type_id: ti.id, expr: inv.expr.id, spec: inv.is_spec });
                self.ctx.pop();
            }
            self.contract_marks.pop();
            self.resolve_tail_goals();
            self.check_pending_preds();
            self.finish_group(&[], &[], true);
        }
    }

    /// Givens closed under supertraits (`IndexSet[c]` gives `Index[c]`).
    pub(super) fn with_supers(&self, givens: Vec<(TraitId, Ty)>) -> Vec<(TraitId, Ty)> {
        let mut out = givens.clone();
        for (t, ty) in givens {
            for st in self.r.all_supertraits(t) {
                if !out.iter().any(|(x, y)| *x == st && super::ty_eq_norm(y, &ty)) {
                    out.push((st, ty.clone()));
                }
            }
        }
        out
    }

    /// Is there any instance of `tr` that could answer for `ty`?
    pub(super) fn has_instance(&mut self, tr: TraitId, ty: &Ty) -> bool {
        let r = self.r;
        let z = self.s.zonk(ty);
        if self.givens.iter().any(|(gt, gty)| *gt == tr && super::ty_eq_norm(&self.s.zonk(gty), &z)) {
            return true;
        }
        if r.trait_(tr).structural || builtin_instance(r, tr, &z).is_some() {
            return true;
        }
        for imp in &r.impls {
            if imp.trait_id != Some(tr) {
                continue;
            }
            let Some(head) = self.out.impl_heads.get(&imp.id) else { continue };
            let ok = self.s.probe(|s| {
                let h = s.instantiate(head);
                s.unify(&h, ty).is_ok()
            });
            if ok {
                return true;
            }
        }
        false
    }

    /// Prove `(tr, ty)` holds for every instantiation of the rigid skolems in
    /// `ty`, under `givens`, using builtin, structural, and user instances
    /// (with cycle detection and bounded depth/steps).
    pub(super) fn entails(&mut self, tr: TraitId, ty: &Ty, givens: &[(TraitId, Ty)]) -> bool {
        struct Frame {
            key: (TraitId, Ty),
            subs: Vec<(TraitId, Ty)>,
        }
        let mut path: Vec<Frame> = Vec::new();
        let mut on_path: HashSet<(TraitId, Ty)> = HashSet::new();
        let mut proved: HashSet<(TraitId, Ty)> = HashSet::new();
        let mut steps = 0usize;
        let mut next = Some((tr, ty.clone()));
        loop {
            let (tr, ty) = match next.take() {
                Some(g) => g,
                None => loop {
                    let Some(top) = path.last_mut() else { return true };
                    if let Some(g) = top.subs.pop() {
                        break g;
                    }
                    let done = path.pop().expect("non-empty path");
                    on_path.remove(&done.key);
                    proved.insert(done.key);
                },
            };
            steps += 1;
            let z = self.s.zonk(&ty);
            if matches!(z, Ty::Error) {
                continue;
            }
            if givens.iter().any(|(gt, gty)| *gt == tr && super::ty_eq_norm(&self.s.zonk(gty), &z)) {
                continue;
            }
            // An unknown type is not proved; a type parameter is, by a
            // given or by an impl whose head matches it (`impl Super[a]`).
            if matches!(z, Ty::Var(_)) {
                return false;
            }
            let key = (tr, z.clone());
            if proved.contains(&key) {
                continue;
            }
            if on_path.contains(&key) || path.len() >= MAX_GOAL_DEPTH || steps > MAX_GOAL_STEPS || z.exceeds(MAX_TYPE_NODES, MAX_TYPE_DEPTH) {
                return false;
            }
            let Ok(Selection { subs, preds, .. }) = self.instance_goals(tr, &z) else {
                return false;
            };
            if !preds.iter().all(|p| self.pred_holds(p)) {
                return false;
            }
            on_path.insert(key.clone());
            path.push(Frame { key, subs });
        }
    }

    /// `impl IndexSet[T]` needs `Index[T]` (every supertrait) too, for every
    /// instantiation of `T` allowed by the impl's own `where` bounds.
    pub(super) fn check_supertrait_impls(&mut self) {
        let r = self.r;
        let saved_module = self.module;
        for imp in &r.impls {
            let Some(tr) = imp.trait_id else { continue };
            let supers = r.all_supertraits(tr);
            if supers.is_empty() {
                continue;
            }
            let Some(head) = self.out.impl_heads.get(&imp.id).cloned() else { continue };
            let saved_s = self.s.clone();
            self.module = imp.module;
            let skolems: Vec<Ty> = head.names.iter().zip(&head.kinds).map(|(n, k)| self.s.fresh_rigid(n, *k)).collect();
            let h = head.ty.instantiate(&skolems);
            let givens = self.with_supers(head.bounds.iter().map(|(bt, bty)| (*bt, bty.instantiate(&skolems))).collect());
            let saved_preds = std::mem::replace(
                &mut self.pred_givens,
                head.preds.iter().map(|p| p.map(&mut |t| t.instantiate(&skolems))).collect(),
            );
            for st in supers {
                let s_before = self.s.clone();
                let ok = self.entails(st, &h, &givens);
                self.s = s_before;
                if !ok {
                    self.source = r.def(imp.def).source;
                    let shown = self.show(&h);
                    let msg = format!(
                        "`{}` requires `{}` (its supertrait), but `{}[{}]` does not hold for every instantiation of `{}`.",
                        r.trait_(tr).name,
                        r.trait_(st).name,
                        r.trait_(st).name,
                        shown,
                        shown
                    );
                    let span = r.def(imp.def).span;
                    self.error("E_MISSING_SUPERTRAIT_IMPL", span, msg).hint = Some(format!("Add `impl {}[...]` or the needed `where` bounds so `{}` holds for this type.", r.trait_(st).name, r.trait_(st).name));
                }
            }
            self.pred_givens = saved_preds;
            self.s = saved_s;
        }
        self.module = saved_module;
    }


    /// A hand-written impl of a structural trait for only some instances of
    /// a data type (`impl Show[W[Option[t]]]`) is also reached through the
    /// derived instance of a generic caller (`show(w)` for a `W[a]` under
    /// `where Show[a]`, called with `a = Option[Int]`). Such a caller proved
    /// only what the derived instance needs, so the impl may need no more.
    pub(super) fn check_specialized_overrides(&mut self) {
        let r = self.r;
        let saved_module = self.module;
        for imp in &r.impls {
            let Some(tr) = imp.trait_id.filter(|t| r.trait_(*t).structural) else { continue };
            let Some(head) = self.out.impl_heads.get(&imp.id).cloned() else { continue };
            let Ty::Con(TyCon::Adt(tid), hargs) = &head.ty else { continue };
            if !is_specialized_adt_head(&head) || (head.bounds.is_empty() && head.preds.is_empty()) {
                continue;
            }
            let saved_s = self.s.clone();
            self.module = imp.module;
            let skolems: Vec<Ty> = head.names.iter().zip(&head.kinds).map(|(n, k)| self.s.fresh_rigid(n, *k)).collect();
            let args: Vec<Ty> = hargs.iter().map(|a| a.instantiate(&skolems)).collect();
            // What the derived instance needs, down to the type parameters.
            // When it can't hold, no caller reaches this impl through it.
            if let Some(DerivedNeeds { givens, preds: derived_preds, exact }) = self.derived_needs(tr, *tid, &args) {
                let saved_preds = std::mem::replace(&mut self.pred_givens, derived_preds);
                let givens = self.with_supers(givens);
                let mut extra: Vec<String> = Vec::new();
                for (bt, b) in &head.bounds {
                    let b = b.instantiate(&skolems);
                    let s_before = self.s.clone();
                    let ok = self.entails(*bt, &b, &givens);
                    self.s = s_before;
                    if !ok {
                        extra.push(format!("{}[{}]", r.trait_(*bt).name, self.show(&b)));
                    }
                }
                for p in &head.preds {
                    let p = p.map(&mut |t| t.instantiate(&skolems));
                    if !self.pred_holds(&p) {
                        extra.push(match &p {
                            Pred::AssocEq(t, subj, n, out) => format!("{}[{}, {} = {}]", r.trait_(*t).name, self.show(subj), n, self.show(out)),
                            other => format!("{}[{}]", other.name(), self.show(other.subject())),
                        });
                    }
                }
                self.pred_givens = saved_preds;
                if !extra.is_empty() {
                    let (trn, shown, ty_name) = (r.trait_(tr).name.clone(), self.show(&Ty::Con(TyCon::Adt(*tid), args.clone())), r.ty(*tid).name.clone());
                    let needs = if givens.is_empty() { "nothing".to_string() } else { givens.iter().map(|(t, g)| format!("`{}[{}]`", r.trait_(*t).name, self.show(g))).collect::<Vec<_>>().join(", ") };
                    let msg = format!(
                        "This impl of `{trn}` is for some instances of `{ty_name}` only, and it needs {}, more than the derived `{trn}` for `{shown}` needs ({needs}). A generic function that uses `{trn}` on a `{ty_name}[...]` relies only on what the derived instance needs, yet reaches this impl at `{shown}`.",
                        extra.iter().map(|e| format!("`{e}`")).collect::<Vec<_>>().join(", ")
                    );
                    self.source = r.def(imp.def).source;
                    let span = r.def(imp.def).span;
                    self.error("E_SPECIALIZED_IMPL_BOUND", span, msg).hint = Some(format!("Drop the extra bounds, or write the impl for every `{ty_name}` (`impl {trn}[{ty_name}[...]]` with distinct type parameters), so each use asks for them."));
                } else if exact {
                    self.out.checked_specialized_overrides.insert(imp.id);
                }
            }
            self.s = saved_s;
        }
        self.module = saved_module;
    }

    /// The trait goals on type parameters and the predicates that the derived
    /// structural `tr` for `tid[args]` needs, together with whether the walk
    /// met no competing impl on an inner data type; or `None` when it can't hold.
    fn derived_needs(&mut self, tr: TraitId, tid: TypeId, args: &[Ty]) -> Option<DerivedNeeds> {
        let Selection { subs: mut work, mut preds, mut exact, .. } = self.out.derived_goals(self.r, tr, tid, args, self.module, &self.s).ok()?;
        let mut atoms: Vec<(TraitId, Ty)> = Vec::new();
        let mut seen: HashSet<(TraitId, Ty)> = HashSet::new();
        while let Some((t, ty)) = work.pop() {
            let z = self.s.zonk(&ty);
            if !seen.insert((t, z.clone())) {
                continue;
            }
            if seen.len() > MAX_GOAL_STEPS {
                exact = false;
                continue;
            }
            match z {
                Ty::Rigid(_) | Ty::Var(_) => atoms.push((t, z)),
                Ty::Error => {}
                _ => {
                    if let Ty::Con(TyCon::Adt(u), _) = &z {
                        if self.out.has_specialized_adt_impl(self.r, t, *u) {
                            exact = false;
                        }
                    }
                    let sel = self.instance_goals(t, &z).ok()?;
                    exact &= sel.exact;
                    work.extend(sel.subs);
                    preds.extend(sel.preds);
                }
            }
        }
        Some(DerivedNeeds { givens: atoms, preds, exact })
    }

    // -----------------------------------------------------------------------
    // Constraint solving

    /// What proves `tr[t]`, or `Err` when nothing does: the answer of
    /// [`Typed::instance_goals`] from this module, with a hand-written impl
    /// taken at `t`'s unknowns and fitting its effects (a field's impl in a
    /// derived instance too), and for a trait that isn't structural, the
    /// one impl whose head unifies with a partly unknown `t`. Every consumer
    /// (solving, supertrait entailment, the structural walk) uses this one
    /// answer.
    pub(super) fn instance_goals(&mut self, tr: TraitId, t: &Ty) -> Result<Selection, ()> {
        let r = self.r;
        let structural = r.trait_(tr).structural;
        match self.out.instance_goals(r, tr, t, self.module, &self.s) {
            Ok(Selection { imp: Some(imp), .. }) => self.impl_for(r.impls[imp.index()].trait_id.unwrap_or(tr), t)?.ok_or(()),
            Ok(sel) => {
                if structural && matches!(self.s.shallow(t), Ty::Con(TyCon::Adt(..), _)) {
                    for (ft, x) in sel.subs.iter().filter(|(_, x)| matches!(x, Ty::Con(TyCon::Adt(..), _))) {
                        self.impl_for(*ft, x)?;
                    }
                }
                Ok(sel)
            }
            Err(()) if !structural => self.impl_for(tr, t)?.ok_or(()),
            Err(()) => Err(()),
        }
    }

    /// The hand-written impl of `tr` for `t` with its `where` bounds and
    /// predicates (associated-type equalities included), `None` when no
    /// impl's head matches, and `Err` when one matches but does not fit
    /// `t`'s effects.
    pub(super) fn impl_for(&mut self, tr: TraitId, t: &Ty) -> Result<Option<Selection>, ()> {
        let r = self.r;
        let structural = r.trait_(tr).structural;
        let Some((imp, args)) = self.matching_impl(tr, t, !structural)? else { return Ok(None) };
        let head = &self.out.impl_heads[&imp];
        // What an impl for a type that has an error asks for is unknown too.
        if head.ty.has_error() {
            return Ok(Some(Selection { imp: Some(imp), ..Selection::goals(vec![], vec![]) }));
        }
        let subs = head.bounds.iter().map(|(bt, b)| (*bt, b.instantiate(&args))).collect();
        let preds = head.preds.iter().map(|p| p.map(&mut |x| x.instantiate(&args))).collect();
        Ok(Some(Selection { subs, preds, imp: Some(imp), reaches: Vec::new(), exact: true }))
    }

    /// The impl of `tr` whose head the shared matcher ([`Typed::matching_head`]) finds
    /// for `t`, with its type arguments. Effects never select an impl, but
    /// the chosen impl's head must fit them (`Err` otherwise). With
    /// `improve`, a `t` with unknown parts that no head matches takes the
    /// impl whose head unifies with it when there is exactly one; with more
    /// the goal stays open ([`Self::open_impl_goal`]). A type parameter that
    /// the head doesn't mention once its aliases are expanded (`a` in `impl
    /// T[P[a]]` with `alias P[a] = Int`) can be fixed by nothing, and is
    /// `()`, as it is for the code that runs ([`Typed::explicit_instance`]).
    /// Each parameter of a head that has an error is an error.
    fn matching_impl(&mut self, tr: TraitId, t: &Ty, improve: bool) -> Result<Option<(ImplId, Vec<Ty>)>, ()> {
        let r = self.r;
        let z = self.s.zonk(t);
        if let Some((imp, m)) = self.out.matching_head(r, tr, &z) {
            let head = &self.out.impl_heads[&imp];
            let (kinds, head_ty) = (head.kinds.clone(), head.ty.clone());
            if head_ty.has_error() {
                return Ok(Some((imp, vec![Ty::Error; kinds.len()])));
            }
            // What only effects mention is unknown until the head is unified.
            let args: Vec<Ty> = match m.args.iter().cloned().collect::<Option<Vec<Ty>>>() {
                Some(args) => args,
                None => m.args.into_iter().zip(self.head_args(&head_ty, &kinds)).map(|(a, new)| a.unwrap_or(new)).collect(),
            };
            if mentions_effects(&head_ty, &kinds) {
                self.s.attempt(|s| s.unify(&head_ty.instantiate(&args), &z)).map_err(|_| ())?;
            }
            return Ok(Some((imp, args)));
        }
        let mut unknown = false;
        z.walk(&mut |x| unknown |= matches!(x, Ty::Var(_)));
        if !improve || !unknown {
            return Ok(None);
        }
        let [imp] = self.unifying_impls(tr, &z, self.module)[..] else { return Ok(None) };
        let head = &self.out.impl_heads[&imp];
        let (kinds, head_ty) = (head.kinds.clone(), head.ty.clone());
        let args = self.head_args(&head_ty, &kinds);
        let unified = self.s.unify(&head_ty.instantiate(&args), &z);
        debug_assert!(unified.is_ok());
        Ok(Some((imp, args)))
    }

    /// A new unknown for each parameter that impl head `head` mentions, and
    /// for each other one what it is at every use.
    fn head_args(&mut self, head: &Ty, kinds: &[Kind]) -> Vec<Ty> {
        let fixed = mentioned(head);
        let arg = |(i, k): (usize, &Kind)| match k {
            _ if fixed.contains(&(i as u32)) => self.s.fresh(*k),
            Kind::Type => Ty::unit(),
            Kind::RecordRow | Kind::EffectRow => Ty::RowEmpty,
        };
        kinds.iter().enumerate().map(arg).collect()
    }

    /// The impls of `tr` that code in module `from` can see whose head
    /// unifies with `z`, leaving the substitution as it was.
    fn unifying_impls(&mut self, tr: TraitId, z: &Ty, from: usize) -> Vec<ImplId> {
        let mut found = Vec::new();
        for imp in self.r.impls.iter().filter(|i| i.trait_id == Some(tr)) {
            if !self.package_sees(from, imp.module) {
                continue;
            }
            let Some(head) = self.out.impl_heads.get(&imp.id) else { continue };
            let fits = self.s.probe(|s| {
                let h = s.instantiate(head);
                s.unify(&h, z).is_ok()
            });
            if fits {
                found.push(imp.id);
            }
        }
        found
    }

    /// Whether code in module `from` sees the impls of module `m` when it
    /// chooses one from a partly known type: those of its own package, of
    /// `std`, and of the packages its package's modules name, directly or
    /// through others (its dependencies). An impl a client adds never
    /// changes how its library checks.
    fn package_sees(&mut self, from: usize, m: usize) -> bool {
        let r = self.r;
        let (own, theirs) = (&r.modules[from].origin.package, &r.modules[m].origin.package);
        if own == theirs || theirs.as_deref() == Some(STD_MODULE) {
            return true;
        }
        let seen = self.package_sees.entry(own.clone()).or_insert_with(|| {
            let mut seen = HashSet::from([own.clone()]);
            let mut todo = vec![own.clone()];
            while let Some(p) = todo.pop() {
                for n in r.modules.iter().filter(|lm| lm.origin.package == p).flat_map(|lm| lm.named.iter()) {
                    let q = &r.modules[*n].origin.package;
                    if seen.insert(q.clone()) {
                        todo.push(q.clone());
                    }
                }
            }
            seen
        });
        seen.contains(theirs)
    }

    /// Is `tr[t]` waiting to know more of `t`: it has unknown parts, and
    /// more than one impl's head unifies with it, so which one applies
    /// depends on what they turn out to be.
    pub(super) fn open_impl_goal(&mut self, tr: TraitId, t: &Ty) -> bool {
        let z = self.s.zonk(t);
        let mut unknown = false;
        z.walk(&mut |x| unknown |= matches!(x, Ty::Var(_)));
        unknown && !self.r.trait_(tr).structural && self.unifying_impls(tr, &z, self.module).len() > 1
    }

    /// Simplify wanted constraints; keep those stuck on unification variables.
    pub(super) fn solve(&mut self) {
        let mut roots = std::mem::take(&mut self.wanted);
        let mut residual = Vec::new();
        let mut proved = Proved::new();
        let saved_def = self.def;
        let saved_module = self.module;
        let saved_source = self.source;
        let saved_givens = std::mem::take(&mut self.givens);
        let saved_pred_givens = std::mem::take(&mut self.pred_givens);
        let mut proved_in = None;
        while let Some(w) = roots.pop() {
            // A proof holds under the givens it was made with, which are
            // its definition's: it is not reused for another definition.
            if proved_in != Some(w.def) {
                proved.clear();
                proved_in = Some(w.def);
            }
            if let Some(sig) = w.def.and_then(|d| self.sigs.get(&d)).cloned() {
                let d = w.def.unwrap();
                self.def = Some(d);
                self.module = self.r.def(d).module;
                self.givens = self.with_supers(sig.givens);
                self.pred_givens = sig.preds;
            } else {
                self.def = saved_def;
                self.module = saved_module;
                self.givens = saved_givens.clone();
                self.pred_givens = saved_pred_givens.clone();
            }
            self.solve_one(w, &mut residual, &mut proved);
        }
        self.def = saved_def;
        self.module = saved_module;
        self.source = saved_source;
        self.givens = saved_givens;
        self.pred_givens = saved_pred_givens;
        self.wanted = residual;
    }

    /// A goal for the use `id`, at `at`, in the role `role`.
    pub(super) fn site(&self, id: NodeId, at: UseAt, role: Role) -> Option<Site> {
        Some(Site { id, at, role, reach: Reach::Root, default: self.default_method })
    }

    /// The role of a goal asked to call trait `tr`'s method `name`.
    pub(super) fn method_role(&self, tr: TraitId, name: &str) -> Role {
        match self.r.trait_(tr).methods.iter().position(|m| m.name == name) {
            Some(i) => Role::Method(tr, i as u32),
            None => Role::Dict,
        }
    }

    /// Prove one wanted constraint, and record the steps of its proof that
    /// can run user code at its use.
    pub(super) fn solve_one(&mut self, root: Wanted, residual: &mut Vec<Wanted>, proved: &mut Proved) {
        let (site, def) = (root.site, root.def);
        let mut log = Vec::new();
        self.prove(root, residual, proved, &mut log);
        if let Some(s) = site {
            self.record_steps(s, def, log);
        }
    }

    /// Record `steps` of the proofs at use `s`, in definition `def`.
    pub(super) fn record_steps(&mut self, s: Site, def: Option<DefId>, steps: Vec<ProofStep>) {
        if !steps.is_empty() {
            let rec = self.out.proofs.entry((s.id, s.at)).or_insert_with(|| SiteProof { def, default: s.default, steps: Vec::new() });
            rec.steps.extend(steps);
        }
    }

    /// Prove one wanted constraint depth-first through impl bounds. Review
    /// D2: the goals on the current derivation path are tracked, so an impl
    /// whose bounds need the goal again (`impl Mark[W[a]] where Mark[W[a]]`)
    /// is a cycle, and the path depth, the impls and instances selected for
    /// the constraint ([`Wanted::spent`]) and the goal sizes are bounded, so
    /// bounds that keep growing the type (`where Mark[W[W[a]]]`) stop
    /// quickly. Either is reported as `E_TRAIT_TOO_COMPLEX`; nothing is
    /// silently dropped. A cycle through a bound on a parameter that its
    /// impl's head doesn't mention is no error: with `alias P[a] = ()`,
    /// `impl T[P[a]] where T[a]` asks for a `T` of no type in particular,
    /// and the impl itself is one. Goals without
    /// unification variables that were fully proved are not proved again:
    /// their steps are copied into `log`.
    ///
    /// A goal's sub-goals keep its use. The bounds of an impl are asked for
    /// whatever its methods call (`Role::Dict`); a built-in or derived
    /// instance asks its parts for the method it was asked for. Only what
    /// typing needs is proved here: what else a whole dictionary runs (its
    /// supertraits, an `Iterable`'s iterator) is derived from the finished
    /// types by [`dispatch_edges`].
    fn prove(&mut self, root: Wanted, residual: &mut Vec<Wanted>, proved: &mut Proved, log: &mut Vec<ProofStep>) {
        /// A goal being proved and its sub-goals still to prove.
        struct Frame {
            key: (TraitId, Ty, Option<(Role, Reach)>),
            ground: bool,
            ok: bool,
            subs: Vec<Wanted>,
            /// Where the goal's steps start in `log`.
            start: usize,
            /// The goal is a bound on a parameter its impl's head doesn't
            /// mention.
            loose: bool,
            /// Of the bounds in `subs`, those that are `loose`.
            loose_subs: Vec<bool>,
        }
        let mut path: Vec<Frame> = Vec::new();
        let mut on_path: HashSet<(TraitId, Ty)> = HashSet::new();
        let mut next = Some((root, false));
        loop {
            let (w, loose) = match next.take() {
                Some(w) => w,
                // The innermost goal's next sub-goal, finishing goals whose
                // sub-goals are all done.
                None => loop {
                    let Some(top) = path.last_mut() else { return };
                    if let Some(w) = top.subs.pop() {
                        break (w, top.loose_subs.pop().unwrap_or(false));
                    }
                    let done = path.pop().expect("non-empty path");
                    on_path.remove(&(done.key.0, done.key.1.clone()));
                    if !done.ok {
                        if let Some(parent) = path.last_mut() {
                            parent.ok = false;
                        }
                    } else if done.ground {
                        proved.insert(done.key, log[done.start..].to_vec());
                    }
                },
            };
            let t = self.s.shallow(&w.ty);
            match &t {
                Ty::Var(_) => {
                    if let Some(top) = path.last_mut() {
                        top.ok = false;
                    }
                    residual.push(w);
                }
                Ty::Error => {}
                // The rest of a record takes a structural trait from the
                // signature's bounds like a type does.
                Ty::Rigid(v) if self.s.rigid_kind(*v) == Kind::EffectRow && !self.r.trait_(w.tr).param_kinds.first().is_some_and(|k| k.is_row()) => {
                    if let Some(top) = path.last_mut() {
                        top.ok = false;
                    }
                    self.report_no_instance(&w, &t);
                }
                _ => {
                    let z = self.s.zonk(&t);
                    let key = (w.tr, z, w.site.map(|s| (s.role, s.reach)));
                    if let Some(done) = proved.get(&key) {
                        log.extend(done.iter().cloned());
                        continue;
                    }
                    if self.givens.iter().any(|(gt, gty)| *gt == key.0 && super::ty_eq_norm(&self.s.zonk(gty), &key.1)) {
                        if let Some(s) = w.site {
                            log.push(ProofStep { tr: w.tr, by: By::Given(w.tr, key.1.clone()), role: s.role, reach: s.reach });
                            log.extend(self.loose_steps(w.tr, &key.1, s));
                        }
                        continue;
                    }
                    let cycle = on_path.contains(&(key.0, key.1.clone()));
                    if cycle && (loose || path.iter().rev().take_while(|f| (f.key.0, &f.key.1) != (key.0, &key.1)).any(|f| f.loose)) {
                        // Its proof is not finished, so no goal's below the
                        // cycle can be reused.
                        if let Some(top) = path.last_mut() {
                            top.ok = false;
                        }
                        if let (Some(s), Some((i, _))) = (w.site, self.out.matching_head(self.r, w.tr, &key.1)) {
                            log.push(ProofStep { tr: w.tr, by: By::Impl(i, key.1), role: s.role, reach: s.reach });
                        }
                        continue;
                    }
                    if cycle || path.len() >= MAX_GOAL_DEPTH || w.spent.get() >= MAX_GOAL_STEPS || key.1.exceeds(MAX_TYPE_NODES, MAX_TYPE_DEPTH) {
                        // Once for the constraint, whose other goals may
                        // still wait.
                        if w.spent.replace(usize::MAX) != usize::MAX {
                            self.report_too_complex(&w, &key.1, cycle);
                        }
                        return;
                    }
                    match self.instance_goals(w.tr, &t) {
                        Ok(Selection { subs, preds, imp, reaches, .. }) => {
                            w.spent.set(w.spent.get() + 1);
                            // Only a goal on a known type proved without
                            // predicates may be reused.
                            let mut ground = preds.is_empty();
                            key.1.walk(&mut |x| {
                                if matches!(x, Ty::Var(_)) {
                                    ground = false;
                                    self.out.unasked.push(x.clone());
                                }
                            });
                            for p in preds {
                                self.check_pred(&p, w.span, w.source);
                            }
                            let start = log.len();
                            // What a built-in structural instance asks is
                            // asked of parts, while the use reaches it so.
                            let r = self.r;
                            let reach = |s: Site| if s.reach != Reach::Bound && on_parts(r, w.tr) { Reach::Parts } else { Reach::Bound };
                            let mut sub_site = w.site.map(|s| Site { reach: reach(s), ..s });
                            if let Some(s) = w.site {
                                if let Some(i) = imp {
                                    log.push(ProofStep { tr: w.tr, by: By::Impl(i, key.1.clone()), role: s.role, reach: s.reach });
                                    sub_site = Some(Site { role: Role::Dict, reach: Reach::Bound, ..s });
                                } else if !checked_index_enums(r, w.tr, &key.1).is_empty() {
                                    log.push(ProofStep { tr: w.tr, by: By::Index(key.1.clone()), role: s.role, reach: s.reach });
                                }
                                // They answer what the instance asks of parts.
                                let part_tr = shows_with(r, w.tr);
                                log.extend(reaches.into_iter().map(|(i, ty)| ProofStep { tr: part_tr, by: By::Impl(i, ty), role: s.role, reach: reach(s) }));
                            }
                            let loose_subs = imp.map_or(vec![], |i| loose_bounds(&self.out.impl_heads[&i]));
                            let subs = subs.into_iter().map(|(tr, ty)| Wanted { tr, ty, site: sub_site, ..w.clone() }).collect();
                            on_path.insert((key.0, key.1.clone()));
                            path.push(Frame { key, ground, ok: true, subs, start, loose, loose_subs });
                        }
                        Err(()) => {
                            if let Some(top) = path.last_mut() {
                                top.ok = false;
                            }
                            match &t {
                                _ if self.open_impl_goal(w.tr, &t) => residual.push(w),
                                Ty::Rigid(_) => self.report_missing_bound(&w, &t),
                                _ => self.report_no_instance(&w, &t),
                            }
                        }
                    }
                }
            }
        }
    }

    /// What a given `tr[t]` of an impl's method runs besides what its
    /// caller chooses: a parameter that the impl's head doesn't mention is
    /// `()` at every use, so a bound on it has the instance for `()`, which
    /// can be the impl whose method this is.
    fn loose_steps(&self, tr: TraitId, t: &Ty, s: Site) -> Vec<ProofStep> {
        let mut steps = Vec::new();
        let at_unit = t.map_vars(&mut |x| matches!(x, Ty::Rigid(v) if self.loose_params.contains(v)).then(Ty::unit));
        if at_unit == *t {
            return steps;
        }
        let mut seen = HashSet::new();
        let mut goals = vec![(tr, at_unit, s)];
        while let Some((tr, t, s)) = goals.pop() {
            if seen.len() >= MAX_GOAL_STEPS || t.exceeds(MAX_TYPE_NODES, MAX_TYPE_DEPTH) || !seen.insert((tr, t.clone())) {
                continue;
            }
            let Some(Instance::Impl(imp, args)) = self.out.explicit_instance(self.r, tr, &t) else { continue };
            let below = Site { role: Role::Dict, reach: Reach::Bound, ..s };
            goals.extend(self.out.impl_heads[&imp].bounds.iter().map(|(bt, b)| (*bt, b.instantiate(&args), below)));
            steps.push(ProofStep { tr, by: By::Impl(imp, t), role: s.role, reach: s.reach });
        }
        steps
    }

    /// Review D2: proving a constraint ran into a cycle or past the solver's
    /// budget.
    fn report_too_complex(&mut self, w: &Wanted, t: &Ty, cycle: bool) {
        let goal = format!("{}[{}]", self.r.trait_(w.tr).name, self.show(t));
        self.source = w.source;
        let msg = if cycle {
            format!("Proving `{}` needs `{}` itself again (the impls' `where` bounds form a cycle), so it can never be proved.", goal, goal)
        } else {
            format!("Proving the trait constraints here gets too deep or too large (reached `{}`): the impls' `where` bounds keep asking for more.", goal)
        };
        self.error("E_TRAIT_TOO_COMPLEX", w.span, msg).hint = Some("Change the impl's `where` bounds so each one needs a smaller type than the impl head.".into());
    }

    fn report_missing_bound(&mut self, w: &Wanted, t: &Ty) {
        let r = self.r;
        let tn = self.show(t);
        let trn = r.trait_(w.tr).name.clone();
        self.source = w.source;
        let msg = match t {
            Ty::Rigid(v) if self.s.rigid_kind(*v) == Kind::RecordRow => format!("This needs `{}[{}]`, but `{}`, the rest of the record, has no such bound.", trn, tn, tn),
            _ => format!("This needs `{}[{}]`, but `{}` is a type parameter with no such bound.", trn, tn, tn),
        };
        let mut repair = None;
        if let Some(d) = self.def {
            if let Some(f) = r.fn_decl(d) {
                let (at, text) = match f.bounds.last() {
                    Some(b) => (b.span.end, format!(", {}[{}]", trn, tn)),
                    None => (f.signature_end(), format!(" where {}[{}]", trn, tn)),
                };
                let app = if f.vis.is_pkg_visible() { "widens-api" } else { "maybe-incorrect" };
                repair = Some(RepairEdit { description: format!("add the bound `{}[{}]`", trn, tn), start: at, end: at, replacement: text, required_digest: String::new(), applicability: app.into() });
            }
        }
        let d = self.error("E_MISSING_BOUND", w.span, msg);
        d.hint = Some(format!("Add `where {}[{}]` to the function signature.", trn, tn));
        if let Some(rp) = repair {
            d.repairs.push(rp);
        }
    }

    fn report_no_instance(&mut self, w: &Wanted, t: &Ty) {
        let r = self.r;
        let tn = self.show(t);
        let trn = r.trait_(w.tr).name.clone();
        self.source = w.source;
        if let Origin::PropInput(what) = &w.origin {
            let msg = if trn == "Ord" {
                format!("`ker test` builds each `Set`, `Dict` and `SortedDict` in {what} with its `from_array`, which needs `Ord` of the key type, but `{tn}` has no `Ord`.")
            } else {
                format!("`ker test` generates {what} from its type, but `{tn}` has no `{trn}`.")
            };
            let hint = match t {
                Ty::Con(TyCon::Adt(tid), _) if r.ty(*tid).opaque && r.ty(*tid).module != self.module && !r.ty(*tid).derives.contains(&trn) => format!("The module defining `{}` can add `derive({trn})` (or an `impl`).", r.ty(*tid).name),
                _ if trn == "Ord" => format!("Add `impl Ord[{tn}]`, or use another key type."),
                _ => "Take an input of function-free data (an opaque type needs its module's `derive(Arbitrary)`), and build the rest inside the property.".to_string(),
            };
            self.error("E_PROP_GEN", w.span, msg).hint = Some(hint);
            return;
        }
        // A law's property only calls the law's functions, so what it lacks
        // is what the law's body needs of this instance.
        if let Some(law) = w.def.and_then(|d| match &r.item(d).kind {
            ItemKind::Prop(p) => p.law.as_ref(),
            _ => None,
        }) {
            let msg = format!("The law `{}::{}` needs `{}[{}]`, but there is no such impl, so the law can't be checked for `{}`.", law.owner, law.law, trn, tn, law.instance);
            let hint = if law.is_effect {
                format!("Add `impl {}[{}]` (or `derive({})` on the type), or bind the laws at a type that has one.", trn, tn, trn)
            } else {
                format!("Add `impl {}[{}]` (or `derive({})` on the type), or opt this impl out with `@unlawful({}, \"reason\")`.", trn, tn, trn, law.law)
            };
            self.error("E_NO_IMPL", w.span, msg).hint = Some(hint);
            return;
        }
        // A law whose own parameter became concrete is reported once, as
        // not generic (`settle_trait_laws`), not by each instance it lacks.
        if let Some((tr, _, a)) = w.def.and_then(|d| self.law_subject(d)) {
            let a = self.s.zonk(&a);
            if !matches!(a, Ty::Var(_) | Ty::Error) && self.with_supers(vec![(tr, a)]).iter().any(|(x, _)| *x == w.tr) {
                return;
            }
        }
        if let (Origin::Compound { op: BinOp::Div, span }, Ty::Con(TyCon::Int, _)) = (&w.origin, t) {
            let d = self.error("E_INT_DIV", *span, "`/=` is real division, which isn't defined for Int (what should 7 / 2 be?).");
            d.hint = Some("Write `x = floor_div(x, b)` for whole-number division (rounding down), or keep a Float.".into());
            d.expected = Some("Float (or another Real type)".into());
            d.actual = Some("Int".into());
            return;
        }
        if let Origin::BinOp { op: BinOp::Div, expr, lhs, rhs } = &w.origin {
            if matches!(t, Ty::Con(TyCon::Int, _)) {
                let l = strip_parens(&self.slice(*lhs));
                let rr = strip_parens(&self.slice(*rhs));
                let msg = "`/` is real division, which isn't defined for Int (what should 7 / 2 be?).".to_string();
                let d = self.error("E_INT_DIV", *expr, msg);
                d.hint = Some("Use `floor_div(a, b)` for whole-number division (rounding down; `a % b` for the remainder; `int::quot`/`int::rem` truncate toward zero), or `to_float(a) / to_float(b)` for a Float result.".into());
                d.expected = Some("Float (or another Real type)".into());
                d.actual = Some("Int".into());
                if !l.is_empty() && !rr.is_empty() {
                    d.repairs.push(RepairEdit { description: "whole-number division with floor_div".into(), start: expr.start, end: expr.end, replacement: format!("floor_div({}, {})", l, rr), required_digest: String::new(), applicability: "maybe-incorrect".into() });
                    d.repairs.push(RepairEdit { description: "whole-number division with int::quot (truncating toward zero)".into(), start: expr.start, end: expr.end, replacement: format!("int::quot({}, {})", l, rr), required_digest: String::new(), applicability: "maybe-incorrect".into() });
                    d.repairs.push(RepairEdit { description: "Float division".into(), start: expr.start, end: expr.end, replacement: format!("{} / {}", float_of(&l), float_of(&rr)), required_digest: String::new(), applicability: "maybe-incorrect".into() });
                }
                return;
            }
        }
        if let Ty::Con(TyCon::Adt(tid), _) = t {
            let ti = r.ty(*tid);
            if r.trait_(w.tr).structural && ti.opaque && ti.module != self.module && !ti.derives.contains(&trn) {
                let code = if matches!(w.origin, Origin::BinOp { .. }) { "E_NOT_COMPARABLE" } else { "E_NO_IMPL" };
                let msg = format!("`{}` is an opaque type, so outside its module it has only the traits its owner opted into, and `{}` isn't one of them.", ti.name, trn);
                self.error(code, w.span, msg).hint = Some(format!("The module defining `{}` can add `derive({})` (or an `impl`).", ti.name, trn));
                return;
            }
        }
        // rc2 (Neon L4): a comprehension (`[i => e]`, `sum(for i => e)`)
        // whose index set nothing determines was defaulted to `Unit`; the
        // fix is an annotation, never an `impl Ix`.
        if let (Origin::Use(name), "Ix") = (&w.origin, trn.as_str()) {
            let helper = name.rsplit("::").next().unwrap_or("");
            if helper.starts_with("__comp") || helper.starts_with("__sum_for") || helper.starts_with("__reduce_sum_for") {
                let msg = if matches!(t, Ty::Con(TyCon::Unit, _)) {
                    "I can't tell which index set this comprehension ranges over: nothing fixes the type of its index.".to_string()
                } else {
                    format!("A comprehension's index ranges over an index set (`Fin[n]`, a runtime set or a `derive(Ix)` enum), but here it would range over `{}`.", tn)
                };
                self.error("E_COMPREHENSION_SHAPE", w.span, msg).hint =
                    Some("Annotate the result (`let t: Tensor[Float, Fin[3]] = [i => ...]`) or index a tensor with the binder (`[i => x[i]]`).".to_string());
                return;
            }
        }
        // An impl whose head matches apart from effects is the only
        // candidate, so the type has no instance at all.
        if let Some(Instance::Impl(imp, _)) = self.out.explicit_instance(r, w.tr, &self.s.zonk(t)) {
            let code = if matches!(w.origin, Origin::BinOp { .. }) && matches!(trn.as_str(), "Eq" | "Ord") { "E_NOT_COMPARABLE" } else { "E_NO_IMPL" };
            let head = self.out.impl_heads.get(&imp).map(|h| self.show(&h.ty)).unwrap_or_default();
            let msg = format!("The only `{}` impl for this type is for `{}`, whose function types have other effects than `{}`. Effects don't choose an impl, so `{}` has no `{}`.", trn, head, tn, tn, trn);
            self.error(code, w.span, msg).hint = Some("Use the function types the impl names, or write the impl for any effects (`! e`).".into());
            return;
        }
        let (code, msg, hint) = match (&w.origin, trn.as_str()) {
            (Origin::BinOp { op, .. }, "Eq" | "Ord") => (
                "E_NOT_COMPARABLE",
                format!("Values of type `{}` can't be compared with `{}`.", tn, op.as_str()),
                if t.contains_fn() { "Functions can't be compared or shown." } else { "Only function-free values can be compared." },
            ),
            (Origin::BinOp { op, .. } | Origin::Compound { op, .. }, _) => (
                "E_NO_IMPL",
                format!("`{}` doesn't work on `{}`: there is no `{}[{}]`.", op.as_str(), tn, trn, tn),
                match trn.as_str() {
                    "Concat" => "`++` joins Strings, Arrays and Lists. Use `show(x)` to turn other values into text.",
                    "Add" | "Sub" | "Mul" | "Neg" => "Arithmetic works on Int, Float, the fixed-width scalars and types with an `impl Add`/`Sub`/`Mul`/`Neg` (elementwise array math is `array::scale`, `array::dot`, `array::sum`).",
                    "Div" => "`/` is real division: it works on Float, F32 and types with an `impl Div`.",
                    _ => "Implement the trait for this type, or convert the value.",
                },
            ),
            (_, "Show") => ("E_NO_IMPL", format!("`{}` can't be shown as text.", tn), "Only function-free values can be shown."),
            (Origin::Use(name), _) => ("E_NO_IMPL", format!("`{}` needs `{}[{}]`, but there is no such impl.", name, trn, tn), "Add an `impl` for this type, or use a different type."),
            (Origin::Phrase(what), _) => ("E_NO_IMPL", format!("{} needs `{}[{}]`, but there is no such impl.", capitalized(what), trn, tn), "Add an `impl` for this type, or use a different type."),
            _ => ("E_NO_IMPL", format!("There is no `{}[{}]`.", trn, tn), "Add an `impl` for this type, or use a different type."),
        };
        self.error(code, w.span, msg).hint = Some(hint.to_string());
    }

    /// Solve the goals left and settle their unknowns: each unknown that
    /// `keep` doesn't hold takes a default and the goals are solved again,
    /// until no goal waits on such an unknown (an impl the defaults select may
    /// ask about another). The default comes from the goals on the
    /// unknown, whatever their order: a boundary `ToError` makes it `Error`
    /// (the identity conversion); else real division (`Div`, `Real`,
    /// `FromFloat`) makes it `Float`, which has every other numeric trait;
    /// else other arithmetic makes it `Int`; else `Concat` makes it
    /// `String`; only an unknown with none of these is `()`. A row is empty.
    /// An unknown that an error left behind takes no default
    /// ([`Subst::settle_spoilt`]).
    pub(super) fn default_residual(&mut self, keep: &dyn Fn(&Ty) -> bool) {
        // This ends. Every round but the last settles at least one unknown
        // of the goals left, and only selecting an instance for a goal can
        // bring new unknowns (those of an impl whose head says more than the
        // goal's type does). The goals that come from one constraint share
        // one count of the instances selected for them (`Wanted::spent`),
        // over all rounds, and at `MAX_GOAL_STEPS` the constraint is
        // reported and gets no more. So the rounds that select an instance
        // are limited, and between two of them the unknowns only get fewer.
        loop {
            self.s.settle_spoilt(keep);
            self.solve();
            let mut defaults: Vec<(Ty, u8, Ty)> = Vec::new();
            for w in &self.wanted {
                let t = self.s.shallow(&w.ty);
                let Ty::Var(v) = t else { continue };
                if keep(&t) {
                    continue;
                }
                let (rank, default) = if self.s.var_kind(v).is_row() {
                    (0, Ty::RowEmpty)
                } else {
                    match self.r.trait_(w.tr).name.as_str() {
                        "ToError" => (0, self.std_type("Error").map_or(Ty::unit(), |e| Ty::Con(TyCon::Adt(e), vec![]))),
                        "Div" | "Real" | "FromFloat" => (1, Ty::float()),
                        "Add" | "Sub" | "Mul" | "Neg" | "FromInt" => (2, Ty::int()),
                        "Concat" => (3, Ty::string()),
                        _ => (4, Ty::unit()),
                    }
                };
                match defaults.iter_mut().find(|(u, ..)| *u == t) {
                    Some(d) if d.1 > rank => (d.1, d.2) = (rank, default),
                    Some(_) => {}
                    None => defaults.push((t, rank, default)),
                }
            }
            let mut settled = false;
            for (t, _, default) in defaults {
                settled |= self.s.unify(&t, &default).is_ok();
            }
            if !settled && !self.close_unknown_effects(keep) {
                break;
            }
        }
        // A goal still waiting to know which impl applies, on types that
        // nothing more will settle, is ambiguous.
        let (open, rest): (Vec<Wanted>, Vec<Wanted>) = std::mem::take(&mut self.wanted).into_iter().partition(|w| {
            let z = self.s.zonk(&w.ty);
            let mut vs = Vec::new();
            self.s.free_vars(&z, &mut vs);
            !matches!(z, Ty::Var(_)) && vs.iter().any(|v| !keep(&Ty::Var(*v)))
        });
        self.wanted = rest;
        for w in open {
            self.report_ambiguous_impl(&w);
        }
    }

    /// Make empty the effect rows inside the goals left that nothing fixes
    /// and `keep` doesn't hold, and say whether there were any. Effects
    /// select no impl, so they are no reason for a goal to wait: `f`'s goal
    /// in `fn f(x) { t(P { a: fn() { x }, b: x }) }` is on `x`'s type alone.
    fn close_unknown_effects(&mut self, keep: &dyn Fn(&Ty) -> bool) -> bool {
        let mut vs = Vec::new();
        for w in &self.wanted {
            self.s.free_vars(&w.ty, &mut vs);
        }
        vs.retain(|v| self.s.var_kind(*v) == Kind::EffectRow && !keep(&Ty::Var(*v)));
        let mut closed = false;
        for v in vs {
            closed |= self.s.unify(&Ty::Var(v), &Ty::RowEmpty).is_ok();
        }
        closed
    }

    /// More than one impl could prove `w`, and nothing settles which.
    fn report_ambiguous_impl(&mut self, w: &Wanted) {
        let z = self.s.zonk(&w.ty);
        let trn = self.r.trait_(w.tr).name.clone();
        let mut fits = Vec::new();
        let from = w.def.map_or(self.module, |d| self.r.def(d).module);
        for imp in self.unifying_impls(w.tr, &z, from) {
            let head = self.out.impl_heads[&imp].clone();
            let args: Vec<Ty> = head.kinds.iter().map(|k| self.s.fresh(*k)).collect();
            fits.push(self.show(&head.ty.instantiate(&args)));
        }
        self.source = w.source;
        let mut heads: Vec<String> = fits.iter().map(|t| format!("`{}[{}]`", trn, t)).collect();
        let last = heads.pop().unwrap_or_default();
        let msg = format!("I can't tell which impl of `{}` applies to `{}`: it could be {} or {}, and nothing here settles the type.", trn, self.show(&z), heads.join(", "), last);
        self.error("E_AMBIGUOUS_IMPL", w.span, msg).hint = Some(format!("Write the type where the value is made or bound, for example `: {}`.", fits[0]));
    }

}

/// `(e)` → `e` when the outer parentheses enclose the whole text.
fn strip_parens(text: &str) -> String {
    let t = text.trim();
    if t.starts_with('(') && t.ends_with(')') {
        let inner = &t[1..t.len() - 1];
        let mut depth = 0i32;
        for c in inner.chars() {
            match c {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth < 0 {
                        return t.to_string();
                    }
                }
                _ => {}
            }
        }
        if depth == 0 && !inner.contains(',') {
            return inner.to_string();
        }
    }
    t.to_string()
}

/// Source text converted to Float: `2` → `2.0`, `e` → `to_float(e)`.
fn float_of(text: &str) -> String {
    if !text.is_empty() && text.chars().all(|c| c.is_ascii_digit()) {
        format!("{}.0", text)
    } else {
        format!("to_float({})", text)
    }
}


// ---------------------------------------------------------------------------
// Trait dispatch edges (review S3/S9/S15)

/// What type checking resolved, as call edges: each definition calls the
/// impl methods its uses' trait proofs run, the callees inference chose for
/// its dot-calls and the default helpers they run. Each use's dispatch too.
pub fn dispatch_edges(r: &Resolved, t: &Typed) -> DispatchEdges {
    let mut edges: HashMap<DefId, BTreeSet<DefId>> = HashMap::new();
    for (d, cs) in &t.dot_callees {
        edges.entry(*d).or_default().extend(cs.iter().copied());
    }
    for (d, das) in &t.default_args {
        edges.entry(*d).or_default().extend(das.iter().map(|da| da.helper));
    }
    let mut runs = Runs::new(r, t);
    // What each definition needs of the dictionaries passed to it, its
    // parameter defaults' included, and each trait default method's body.
    // A use's dispatch depends on what the code it passes dictionaries to
    // needs, and what passing one on needs depends on that dispatch: from
    // nothing, the needs grow, and a use is looked at again when what it
    // read grows. They only grow, within the program's trait methods, so
    // this ends; and a method that some call chain runs of a dictionary is
    // needed once the uses along the chain have been looked at.
    let mut owners: HashMap<DefId, Vec<DefId>> = HashMap::new();
    for d in &r.defs {
        for h in r.owned_defaults(CallableId::Def(d.id)) {
            owners.entry(h).or_default().push(d.id);
        }
    }
    let mut needs: HashMap<CallableId, BTreeSet<Need>> = HashMap::new();
    let mut readers: HashMap<CallableId, HashSet<(NodeId, UseAt)>> = HashMap::new();
    let mut uses = HashMap::new();
    let mut work: Vec<(NodeId, UseAt)> = t.proofs.keys().copied().collect();
    let mut queued: HashSet<(NodeId, UseAt)> = work.iter().copied().collect();
    while let Some(key) = work.pop() {
        queued.remove(&key);
        let rec = &t.proofs[&key];
        let mut read = Vec::new();
        let (u, own) = runs.use_dispatch(key, rec, &needs, &mut read);
        uses.insert(key, u);
        for c in read {
            readers.entry(c).or_default().insert(key);
        }
        // A use in a local `fn` its definition never reaches needs nothing
        // of the definition's dictionaries ([`CallGraph::unreached`]); the
        // impl methods it selects itself stay the definition's edges, as its
        // direct calls are.
        if r.callables.unreached(key.0) {
            continue;
        }
        let of_owners = rec.def.and_then(|d| owners.get(&d)).into_iter().flatten().map(|o| CallableId::Def(*o));
        for c in rec.def.map(CallableId::Def).into_iter().chain(rec.default.map(|(tr, mi)| CallableId::Default(tr, mi))).chain(of_owners) {
            let bounds = runs.bounds_of(c);
            let set = needs.entry(c).or_default();
            let before = set.len();
            for (tr, m, ty) in &own {
                set.extend(runs.slots(&bounds, *tr, ty).into_iter().map(|slot| (slot, *tr, *m)));
            }
            if set.len() > before {
                for &k in readers.get(&c).into_iter().flatten() {
                    if queued.insert(k) {
                        work.push(k);
                    }
                }
            }
        }
    }
    for (key, u) in &uses {
        if let Some(d) = t.proofs[key].def {
            edges.entry(d).or_default().extend(u.all.iter().copied());
        }
    }
    DispatchEdges { edges, uses }
}

/// What code dispatches on its type parameters, so of a dictionary passed
/// to it: one method of a trait, or (`None`) any, with what a whole
/// dictionary of the trait implies ([`Runs::implies`]). It is on the bound
/// of the code's signature (by index) whose dictionary gives that trait,
/// `None` when no bound alone does ([`Runs::slots`]): a caller runs it of
/// the dictionary it passes for that bound.
type Need = (Option<u32>, TraitId, Option<u32>);

/// What a use needs of its own givens: a method of a trait (`None`: any)
/// at the type of the given.
type OwnNeed = (TraitId, Option<u32>, Ty);

/// What the steps of trait proofs run. A step proving a method's goal runs
/// that method of its impl; any other stands for the whole dictionary,
/// which code bounded by the trait may also use through its supertraits
/// and, for an `Iterable`, its iterator ([`Runs::implied`]): of it run the
/// methods that the code it is passed to needs, every one when that code
/// is not known ([`Runs::use_dispatch`]). An impl method the impl doesn't
/// define is the trait's default: what its body calls, and what the goals
/// of its body select at that impl.
struct Runs<'a> {
    r: &'a Resolved,
    t: &'a Typed,
    /// The proofs of each trait default method's body.
    in_default: HashMap<(TraitId, u32), Vec<&'a SiteProof>>,
    /// Per inherited default: the definitions it runs, the inherited
    /// defaults among the impl methods it runs, and the enums it may list
    /// ([`checked_index_enums`]).
    local: HashMap<(ImplId, u32), DefaultRuns>,
    /// What a whole dictionary of a trait at a type implies, by both.
    implied: HashMap<(TraitId, Ty), Rc<Implied>>,
    /// Each trait, the traits whose impls a whole dictionary of it may run:
    /// itself and what it gives ([`gives`]), and so on.
    implies: HashMap<TraitId, Vec<TraitId>>,
}

/// See [`Runs::local`].
type DefaultRuns = (Vec<DefId>, Vec<(ImplId, u32)>, Vec<TypeId>);

/// What a whole dictionary needs besides its own instance: the impls it may
/// run (any method), and the goals no single impl answers, at their types.
#[derive(Default)]
struct Implied {
    impls: Vec<ImplId>,
    open: Vec<(TraitId, Ty)>,
    /// The goals on index sets whose values have invariants ([`By::Index`]).
    index: Vec<(TraitId, Ty)>,
}

impl<'a> Runs<'a> {
    fn new(r: &'a Resolved, t: &'a Typed) -> Self {
        let mut in_default: HashMap<(TraitId, u32), Vec<&SiteProof>> = HashMap::new();
        for (key, rec) in &t.proofs {
            if let Some(dm) = rec.default.filter(|_| !r.callables.unreached(key.0)) {
                in_default.entry(dm).or_default().push(rec);
            }
        }
        let implies = r.traits.iter().map(|ti| (ti.id, implied_traits(r, ti.id)));
        Runs { r, t, in_default, local: HashMap::new(), implied: HashMap::new(), implies: implies.collect() }
    }

    /// The dispatch of the use `key` whose proofs are `rec`, and what it
    /// needs of its own givens. A whole dictionary it passes runs what the
    /// code it reaches needs: a named function or local `fn` it uses
    /// (called or as a value; a local `fn`'s code is its definition's), and
    /// the impl methods and inherited defaults it runs, which receive their
    /// impls' bounds. Where every goal of the use calls a method, only
    /// those impls receive dictionaries; any other use passes a whole one
    /// to code not known here (a built-in function, a `for`, an index), which
    /// may run all of it. The code whose `needs` it reads is pushed onto
    /// `read`.
    fn use_dispatch(&mut self, (id, at): (NodeId, UseAt), rec: &SiteProof, needs: &HashMap<CallableId, BTreeSet<Need>>, read: &mut Vec<CallableId>) -> (crate::resolve::DispatchUse, Vec<OwnNeed>) {
        let (r, t) = (self.r, self.t);
        let local = match r.res.get(&id) {
            Some(Res::Local(LocalId(b))) => r.local_fns.get(b).copied(),
            _ => None,
        };
        let receiver = match t.insts.get(&id).map(|i| &i.target) {
            _ if at != UseAt::Expr => None,
            Some(Target::Value(ValueRef::Def(d))) => Some(Some(*d)),
            Some(Target::Value(ValueRef::Method(tr, i))) if t.method_schemes.get(&(*tr, *i)).is_some_and(|sc| sc.bounds.len() == 1) => Some(None),
            Some(Target::Compare(_)) => Some(None),
            None if local.is_some() => Some(local),
            _ => None,
        };
        let Some(receiver) = receiver.filter(|_| rec.steps.iter().any(|s| s.role == Role::Dict)) else {
            let (u, own, _) = self.dispatch(&rec.steps, None, &[]);
            return (u, own);
        };
        // The receiver's bounds at this use, which its needs are on.
        let bounds: Vec<(TraitId, Ty)> = match (receiver, t.insts.get(&id)) {
            (Some(d), Some(inst)) => t.schemes.get(&d).into_iter().flat_map(|sc| &sc.bounds).map(|(tr, b)| (*tr, t.subst.zonk(&b.instantiate(&inst.args)))).collect(),
            _ => Vec::new(),
        };
        read.extend(receiver.map(CallableId::Def));
        let mut n: BTreeSet<Need> = read.iter().filter_map(|c| needs.get(c)).flatten().copied().collect();
        loop {
            let (u, own, ran) = self.dispatch(&rec.steps, Some(&n), &bounds);
            let before = n.len();
            // What the impl methods and defaults run need is on the
            // dictionaries the bound they were run for holds.
            let defaults = u.defaults.iter().map(|&(_, tr, mi)| CallableId::Default(tr, mi));
            for c in u.all.iter().map(|d| CallableId::Def(*d)).chain(defaults) {
                let on = ran.get(&c).cloned().flatten();
                for &(_, tr, m) in needs.get(&c).into_iter().flatten() {
                    match &on {
                        Some(on) => n.extend(on.iter().map(|&j| (Some(j), tr, m))),
                        None => {
                            n.insert((None, tr, m));
                        }
                    }
                }
                read.push(c);
            }
            if n.len() == before {
                return (u, own);
            }
        }
    }

    /// The dispatch of a use whose proofs took `steps`, when the code its
    /// whole dictionaries are passed to needs `n` (`None`: anything) and
    /// has `bounds` at this use, and what it needs of its own givens. The
    /// dictionary a step passes for a bound runs what is needed on that
    /// bound; the impl methods and defaults it runs are on that bound too
    /// (`None`: on any), with the dictionaries they receive.
    #[allow(clippy::type_complexity)]
    fn dispatch(&mut self, steps: &[ProofStep], n: Option<&BTreeSet<Need>>, bounds: &[(TraitId, Ty)]) -> (crate::resolve::DispatchUse, Vec<OwnNeed>, HashMap<CallableId, Option<BTreeSet<u32>>>) {
        let mut u = crate::resolve::DispatchUse::default();
        let mut own = Vec::new();
        let mut defaults = Vec::new();
        let mut ran: HashMap<CallableId, Option<BTreeSet<u32>>> = HashMap::new();
        let (mut direct, mut conflict) = (None, false);
        // What steps on the operands' parts run, and what everything else
        // runs.
        let (mut parts, mut other) = (Vec::new(), Vec::new());
        // What a dictionary passed for a bound runs at the bound's type, on
        // its parts, and everything else.
        let (mut dict_root, mut dict_parts, mut dict_shown, mut not_dict) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for st in steps {
            // The receiver's bounds this step proves, and what is needed on
            // them: a step's dictionary is charged with what the callee
            // needs on the bound of the goal it proves, whatever the trait
            // of the impl that answers it.
            let (By::Given(_, ref goal_ty) | By::Impl(_, ref goal_ty) | By::Index(ref goal_ty)) = st.by;
            let on: Vec<u32> = if st.reach == Reach::Root && st.role == Role::Dict {
                let ty = self.t.subst.zonk(goal_ty);
                bounds.iter().enumerate().filter(|(_, (bt, b))| *bt == st.tr && super::ty_eq_norm(b, &ty)).map(|(j, _)| j as u32).collect()
            } else {
                Vec::new()
            };
            let n_on: Option<BTreeSet<Need>> = n.filter(|_| !on.is_empty()).map(|n| n.iter().filter(|(slot, ..)| slot.is_none_or(|j| on.contains(&j))).copied().collect());
            let n = n_on.as_ref().or(n);
            match st.by {
                By::Given(tr, ref ty) => {
                    let only = match st.role {
                        Role::Method(mt, m) if mt == tr => self.r.trait_(tr).methods.get(m as usize).map(|x| (m, x.name.clone())),
                        _ => None,
                    };
                    let needed = match &only {
                        Some((m, _)) => vec![(tr, Some(*m))],
                        None if st.role == Role::Dict => self.forward(n, tr),
                        None => vec![(tr, None)],
                    };
                    let method = match st.role {
                        Role::Method(mt, m) => Some((mt, m)),
                        Role::Dict => None,
                    };
                    let p = crate::resolve::PolyDispatch { tr, only: only.map(|(_, name)| name), method, ty: ty.clone(), root: st.reach == Reach::Root };
                    if !needed.is_empty() && !u.poly.contains(&p) {
                        u.poly.push(p);
                    }
                    own.extend(needed.into_iter().map(|(tr, m)| (tr, m, ty.clone())));
                }
                By::Index(ref ty) => u.lists.extend(self.listed(n, st.tr, ty)),
                By::Impl(imp, ref ty) => {
                    let one = self.method_of(imp, st.role);
                    let n = n.filter(|_| st.role == Role::Dict);
                    let (mut all, mut dflts) = (Vec::new(), Vec::new());
                    let runs = self.impl_runs(imp, one, n, &mut all, &mut dflts);
                    for &d in &runs {
                        if st.reach == Reach::Root && one.is_some() {
                            conflict |= direct.is_some_and(|x| x != d);
                            direct = Some(d);
                        }
                    }
                    match (st.role, st.reach) {
                        (Role::Dict, Reach::Root) => dict_root.extend(runs.iter().copied()),
                        (Role::Dict, Reach::Parts) => dict_parts.extend(runs.iter().copied()),
                        _ => not_dict.extend(runs.iter().copied()),
                    }
                    let implied = self.implied_by(st.tr, ty, st.role);
                    let here = if (st.role, st.reach) == (Role::Dict, Reach::Root) { self.supers_here(st.tr, ty) } else { Vec::new() };
                    for &i in &implied.impls {
                        let runs = self.impl_runs(i, None, n, &mut all, &mut dflts);
                        if here.contains(&i) { &mut dict_root } else { &mut not_dict }.extend(runs);
                    }
                    // A dictionary passed for a bound of a trait that shows
                    // parts with another ([`Via::Parts`]: `Display` with
                    // `Show`) runs that trait's instance at the bound's type
                    // wherever the callee shows a value holding one, as at
                    // run time. So does one of a trait with such a
                    // supertrait. Answered by an impl of the other trait, the
                    // dictionary runs it already, at the bound's own type.
                    let shown = if (st.role, st.reach) == (Role::Dict, Reach::Root) { self.shown_with(st.tr, imp, ty) } else { Vec::new() };
                    for g in shown {
                        let shows = self.closure(vec![(g, self.t.subst.zonk(ty))]);
                        for &i in &shows.impls {
                            dict_shown.extend(self.impl_runs(i, None, n, &mut all, &mut dflts));
                        }
                        u.lists.extend(shows.index.iter().flat_map(|(tr, ty)| self.listed(n, *tr, ty)));
                        for (tr, ty) in &shows.open {
                            let needed = self.forward(n, *tr);
                            let p = crate::resolve::PolyDispatch { tr: *tr, only: None, method: None, ty: ty.clone(), root: false };
                            if !needed.is_empty() && !u.poly.contains(&p) {
                                u.poly.push(p);
                            }
                            own.extend(needed.into_iter().map(|(tr, m)| (tr, m, ty.clone())));
                        }
                    }
                    let tag = (!on.is_empty()).then(|| on.iter().copied().collect::<BTreeSet<u32>>());
                    let dflt = |(i, mi): (ImplId, u32)| self.r.impls[i.index()].trait_id.map(|tr| CallableId::Default(tr, mi));
                    for c in all.iter().map(|d| CallableId::Def(*d)).chain(dflts.iter().filter_map(|x| dflt(*x))) {
                        let e = ran.entry(c).or_insert_with(|| tag.clone());
                        match (e.as_mut(), &tag) {
                            (Some(e), Some(tag)) => e.extend(tag),
                            _ => *e = None,
                        }
                    }
                    if st.reach == Reach::Parts && one.is_some() { &mut parts } else { &mut other }.extend(all.iter().copied());
                    u.all.extend(all);
                    for x in dflts {
                        if !defaults.contains(&x) {
                            defaults.push(x);
                        }
                    }
                    u.lists.extend(implied.index.iter().flat_map(|(tr, ty)| self.listed(n, *tr, ty)));
                    for (tr, ty) in &implied.open {
                        let needed = self.forward(n, *tr);
                        let p = crate::resolve::PolyDispatch { tr: *tr, only: None, method: None, ty: ty.clone(), root: false };
                        if !needed.is_empty() && !u.poly.contains(&p) {
                            u.poly.push(p);
                        }
                        own.extend(needed.into_iter().map(|(tr, m)| (tr, m, ty.clone())));
                    }
                }
            }
        }
        // Every inherited default reached, and what each runs.
        let mut k = 0;
        while k < defaults.len() {
            let (imp, mi) = defaults[k];
            let (defs, nested, lists) = self.local(imp, mi).clone();
            u.lists.extend(lists);
            other.extend(defs.iter().copied());
            not_dict.extend(defs.iter().copied());
            u.all.extend(defs);
            for x in nested {
                if !defaults.contains(&x) {
                    defaults.push(x);
                }
            }
            k += 1;
        }
        u.direct = direct.filter(|_| !conflict);
        u.parts = parts.into_iter().filter(|d| !other.contains(d)).collect();
        u.parts.sort();
        u.parts.dedup();
        for (to, from) in [(&mut u.dict_root, dict_root), (&mut u.dict_parts, dict_parts), (&mut u.dict_shown, dict_shown)] {
            *to = from.into_iter().filter(|d| !not_dict.contains(d)).collect();
            to.sort();
            to.dedup();
        }
        u.defaults = defaults.into_iter().filter_map(|(imp, mi)| Some((imp, self.r.impls[imp.index()].trait_id?, mi))).collect();
        u.all.sort();
        u.all.dedup();
        u.lists.sort();
        u.lists.dedup();
        u.poly.sort_by(|a, b| (a.tr, &a.only).cmp(&(b.tr, &b.only)));
        // Proofs are kept by use in a hash map: diagnostics that follow these
        // must not depend on its order.
        u.defaults.sort();
        (u, own, ran)
    }

    /// The enums that code which needs `n` (`None`: anything) may list with
    /// the dictionary `tr[ty]` ([`checked_index_enums`]).
    fn listed(&self, n: Option<&BTreeSet<Need>>, tr: TraitId, ty: &Ty) -> Vec<TypeId> {
        if self.forward(n, tr).is_empty() { Vec::new() } else { checked_index_enums(self.r, tr, &self.t.subst.zonk(ty)) }
    }

    /// The method of `imp`'s trait a step in `role` calls, `None` for all of
    /// them.
    fn method_of(&self, imp: ImplId, role: Role) -> Option<u32> {
        self.method_in(self.r.impls[imp.index()].trait_id?, role)
    }

    /// The method of trait `tr` a step in `role` calls, `None` for all of
    /// them. `Display` on a type with a hand-written `Show` runs its `show`.
    fn method_in(&self, tr: TraitId, role: Role) -> Option<u32> {
        match role {
            Role::Method(mt, m) => method_runs(self.r, tr, mt, m),
            Role::Dict => None,
        }
    }

    /// The bounds of a callable's signature, at the variables its body
    /// sees.
    fn bounds_of(&self, c: CallableId) -> Vec<(TraitId, Ty)> {
        let t = self.t;
        let (sc, vars) = match c {
            CallableId::Def(d) => (t.schemes.get(&d), t.generic_vars.get(&d)),
            CallableId::Default(tr, mi) => (t.method_schemes.get(&(tr, mi)), t.default_generic_vars.get(&(tr, mi))),
            CallableId::Inherited(..) | CallableId::Local(_) => (None, None),
        };
        let (Some(sc), Some(vars)) = (sc, vars) else { return Vec::new() };
        sc.bounds.iter().map(|(bt, b)| (*bt, t.subst.zonk(&b.instantiate(vars)))).collect()
    }

    /// The bounds among `bounds` whose dictionary gives a given of `tr` at
    /// `ty`; `[None]` when none does by itself.
    fn slots(&self, bounds: &[(TraitId, Ty)], tr: TraitId, ty: &Ty) -> Vec<Option<u32>> {
        let ty = self.t.subst.zonk(ty);
        let gives = |bt: &TraitId| self.implies.get(bt).is_some_and(|v| v.contains(&tr));
        let on: Vec<Option<u32>> = bounds.iter().enumerate().filter(|(_, (bt, b))| gives(bt) && super::ty_eq_norm(b, &ty)).map(|(j, _)| Some(j as u32)).collect();
        if on.is_empty() {
            vec![None]
        } else {
            on
        }
    }

    /// What code that needs `n` (`None`: anything) needs of a whole
    /// dictionary of `tr` it is given: the needs on what `tr` implies, and
    /// all of `tr` where a need implies `tr` or calls into it.
    fn forward(&self, n: Option<&BTreeSet<Need>>, tr: TraitId) -> Vec<(TraitId, Option<u32>)> {
        let Some(n) = n else { return vec![(tr, None)] };
        let has = |x: TraitId, y: TraitId| self.implies.get(&x).is_some_and(|v| v.contains(&y));
        n.iter()
            .filter_map(|&(_, x, m)| match m {
                _ if has(tr, x) => Some((x, m)),
                None if has(x, tr) => Some((tr, None)),
                Some(m) => self.method_in(tr, Role::Method(x, m)).map(|k| (tr, Some(k))),
                None => None,
            })
            .collect()
    }

    /// The methods of `imp` that running its method `one` (all of them when
    /// `None`, of those code that needs `n` may call) calls: pushed onto
    /// `all` and returned, with the trait defaults it inherits among them
    /// pushed onto `defaults`.
    fn impl_runs(&self, imp: ImplId, one: Option<u32>, n: Option<&BTreeSet<Need>>, all: &mut Vec<DefId>, defaults: &mut Vec<(ImplId, u32)>) -> Vec<DefId> {
        let info = &self.r.impls[imp.index()];
        let mut own = Vec::new();
        let Some(tr) = info.trait_id else { return own };
        let needed = |mi: u32| {
            n.is_none_or(|n| {
                n.iter().any(|&(_, x, m)| match m {
                    Some(m) => self.method_in(tr, Role::Method(x, m)) == Some(mi),
                    None => self.implies.get(&x).is_some_and(|v| v.contains(&tr)),
                })
            })
        };
        for (mi, m) in self.r.trait_(tr).methods.iter().enumerate() {
            if one.is_some_and(|o| o as usize != mi) || !needed(mi as u32) {
                continue;
            }
            match info.methods.iter().find(|(n, _)| *n == m.name) {
                Some((_, md)) => own.push(*md),
                None if m.default_body.is_some() && !defaults.contains(&(imp, mi as u32)) => defaults.push((imp, mi as u32)),
                None => {}
            }
        }
        all.extend(own.iter().copied());
        own
    }

    /// What `imp`'s inherited default method `mi` runs itself: what its
    /// body names, and the impls its proofs select, its own and those
    /// chosen again at `imp`.
    fn local(&mut self, imp: ImplId, mi: u32) -> &DefaultRuns {
        if !self.local.contains_key(&(imp, mi)) {
            let (r, t) = (self.r, self.t);
            let mut defs = Vec::new();
            let (mut nested, mut lists) = (Vec::new(), Vec::new());
            if let Some(tr) = r.impls[imp.index()].trait_id {
                if let Some(body) = r.trait_(tr).methods.get(mi as usize).and_then(|m| m.default_body.as_ref()) {
                    crate::totality::visit_block(body, &mut |e| {
                        if let Some(super::Inst { target: Target::Value(ValueRef::Def(d)), .. }) = t.insts.get(&e.id) {
                            defs.push(*d);
                        }
                        defs.extend(t.defaults_of(e.id).map(|da| da.helper));
                    });
                }
                let own = self.in_default.get(&(tr, mi)).cloned().unwrap_or_default();
                for st in own.iter().flat_map(|rec| &rec.steps).chain(t.inherited.get(&(imp, mi)).into_iter().flatten()) {
                    match st.by {
                        By::Impl(i, ref ty) => {
                            let one = self.method_of(i, st.role);
                            self.impl_runs(i, one, None, &mut defs, &mut nested);
                            // A goal no impl answers here is on the impl's own
                            // parameters: the use running the default proved it.
                            let implied = self.implied_by(st.tr, ty, st.role);
                            for &x in &implied.impls {
                                self.impl_runs(x, None, None, &mut defs, &mut nested);
                            }
                            lists.extend(implied.index.iter().flat_map(|(tr, ty)| self.listed(None, *tr, ty)));
                        }
                        By::Index(ref ty) => lists.extend(self.listed(None, st.tr, ty)),
                        By::Given(..) => {}
                    }
                }
            }
            self.local.insert((imp, mi), (defs, nested, lists));
        }
        &self.local[&(imp, mi)]
    }

    /// What a step proving a goal of `tr` at `ty` in `role` implies: for a
    /// whole dictionary, what [`Runs::implied`] derives at the finished type;
    /// for one method, nothing. `tr` is the goal's trait, which the code
    /// given the dictionary is bounded by, not that of the impl answering it.
    fn implied_by(&mut self, tr: TraitId, ty: &Ty, role: Role) -> Rc<Implied> {
        match role {
            Role::Dict => self.implied(tr, &self.t.subst.zonk(ty)),
            Role::Method(..) => Rc::default(),
        }
    }

    /// What code holding a dictionary of `tr` at `ty` may run besides its
    /// instance and that instance's bounds, which the solver proved: its
    /// supertraits' instances and an `Iterable`'s iterator, each a whole
    /// dictionary in turn, with its bounds. Derived from the finished types,
    /// so a generalized variable is an opaque type that an impl head `W[a]`
    /// matches; a goal on a type variable that no impl answers is the
    /// caller's.
    fn implied(&mut self, tr: TraitId, ty: &Ty) -> Rc<Implied> {
        let key = (tr, ty.clone());
        if let Some(x) = self.implied.get(&key) {
            return x.clone();
        }
        let out = Rc::new(self.closure(self.beyond(tr, ty)));
        self.implied.insert(key, out.clone());
        out
    }

    /// Of what holding a dictionary of the goal's trait `tr` at `ty`
    /// implies ([`Runs::implied`]), the impls of its supertraits at `ty`
    /// itself that answer no goal at another type: a callee bounded by the
    /// trait that calls a supertrait's method on a value of the bound's own
    /// type runs one of them on that value, as it would run the trait's own
    /// impl.
    fn supers_here(&self, tr: TraitId, ty: &Ty) -> Vec<ImplId> {
        let ty = self.t.subst.zonk(ty);
        let supers = with_supers(self.r, tr);
        let (mut here, mut elsewhere) = (Vec::new(), Vec::new());
        for &s in &supers {
            elsewhere.extend(self.beyond(s, &ty).into_iter().filter(|(g, t)| !(supers.contains(g) && *t == ty)));
            if s != tr {
                if let Some((imps, subs)) = self.answer(s, &ty) {
                    here.extend(imps);
                    elsewhere.extend(subs);
                }
            }
        }
        let other = self.closure(elsewhere);
        here.retain(|i| !other.impls.contains(i));
        here
    }

    /// The traits a dictionary of `tr` at `ty`, answered by `imp`, shows
    /// parts with ([`Via::Parts`]), by `tr` itself or a supertrait; not one
    /// whose own impl answers the trait that shows with it, as the
    /// dictionary runs that impl already.
    fn shown_with(&self, tr: TraitId, imp: ImplId, ty: &Ty) -> Vec<TraitId> {
        let ty = self.t.subst.zonk(ty);
        let mut out = Vec::new();
        for s in with_supers(self.r, tr) {
            for (g, _) in gives(self.r, s).filter(|g| g.1 == Via::Parts) {
                let by = if s == tr { vec![imp] } else { self.answer(s, &ty).map_or_else(Vec::new, |a| a.0) };
                if !by.iter().any(|i| self.r.impls[i.index()].trait_id == Some(g)) {
                    out.push(g);
                }
            }
        }
        out
    }

    /// The impls that answer `goals`, the goals they need and what holding
    /// each answered dictionary gives, and so on; and the goals no impl
    /// answers.
    fn closure(&self, goals: Vec<(TraitId, Ty)>) -> Implied {
        let mut out = Implied::default();
        let mut work = goals;
        let mut seen = HashSet::new();
        while let Some(g) = work.pop() {
            if !seen.insert(g.clone()) {
                continue;
            }
            let answer = if seen.len() > MAX_GOAL_STEPS { None } else { self.answer(g.0, &g.1) };
            let Some((imps, subs)) = answer else {
                out.open.push(g);
                continue;
            };
            for i in imps {
                if !out.impls.contains(&i) {
                    out.impls.push(i);
                }
            }
            work.extend(subs);
            work.extend(self.beyond(g.0, &g.1));
            if !checked_index_enums(self.r, g.0, &g.1).is_empty() {
                out.index.push(g);
            }
        }
        out
    }

    /// What holds of `ty` besides `tr` for code bounded by `tr[ty]`: its
    /// supertraits, and an `Iterable`'s `Iter` is an `Iterator`.
    fn beyond(&self, tr: TraitId, ty: &Ty) -> Vec<(TraitId, Ty)> {
        gives(self.r, tr)
            .filter_map(|(g, via)| match via {
                Via::Type => Some((g, ty.clone())),
                Via::Assoc(name) => self.t.assoc_type(self.r, tr, name, ty).map(|x| (g, x)),
                Via::Parts => None,
            })
            .collect()
    }

    /// The impls that prove `tr[ty]` and the goals they need, by the
    /// solver's selection at a finished type ([`answer`]).
    fn answer(&self, tr: TraitId, ty: &Ty) -> Option<(Vec<ImplId>, Vec<(TraitId, Ty)>)> {
        match answer(self.r, self.t, tr, ty)? {
            Answer::Impl(imp, args) => Some((
                vec![imp],
                self.t.impl_heads[&imp].bounds.iter().map(|(bt, b)| (*bt, b.instantiate(&args))).collect(),
            )),
            Answer::Builtin(subs) => Some((Vec::new(), subs)),
            Answer::Derived(imps, subs) => Some((imps, subs)),
        }
    }
}

/// Which instance answers a trait goal at a finished type ([`answer`]).
pub(crate) enum Answer {
    /// The impl, with what the variables of its head stand for.
    Impl(ImplId, Vec<Ty>),
    /// Built in, and the goals it needs.
    Builtin(Vec<(TraitId, Ty)>),
    /// Derived: the hand-written impls it may run on parts, and the goals left.
    Derived(Vec<ImplId>, Vec<(TraitId, Ty)>),
}

/// Whether `tr[ty]` is answered by a derived instance before walking its
/// parts: `tr` is structural, `ty` is not a variable, and no written impl of
/// `tr` or of the trait it shows with matches `ty`.
pub(crate) fn is_derived_answer(r: &Resolved, t: &Typed, tr: TraitId, ty: &Ty) -> bool {
    if !r.trait_(tr).structural || matches!(ty, Ty::Var(_) | Ty::Rigid(_)) {
        return false;
    }
    if let Ty::Con(TyCon::Adt(_), _) = ty {
        let field_tr = shows_with(r, tr);
        if t.explicit_instance(r, tr, ty).is_some()
            || (field_tr != tr && t.explicit_instance(r, field_tr, ty).is_some())
        {
            return false;
        }
    }
    true
}

/// Which instance answers `tr[ty]`, by the solver's selection at a finished
/// type ([`Infer::instance_goals`]): `None` when no single instance answers.
/// A blanket impl answers on a type variable too.
pub(crate) fn answer(r: &Resolved, t: &Typed, tr: TraitId, ty: &Ty) -> Option<Answer> {
    if !is_derived_answer(r, t, tr, ty) {
        let ti = r.trait_(tr);
        if !ti.structural {
            if let Some(subs) = builtin_instance(r, tr, ty) {
                return Some(Answer::Builtin(subs));
            }
            let Some(Instance::Impl(imp, args)) = t.explicit_instance(r, tr, ty) else { return None };
            return Some(Answer::Impl(imp, args));
        }
        if matches!(ty, Ty::Var(_) | Ty::Rigid(_)) {
            return None;
        }
        // `Display` on a data type with a hand-written `Show` runs it, and
        // shows the parts of any other value with `Show`.
        let field_tr = shows_with(r, tr);
        if let Ty::Con(TyCon::Adt(_), _) = ty {
            for c in [tr, field_tr] {
                if let Some(Instance::Impl(imp, args)) = t.explicit_instance(r, c, ty) {
                    return Some(Answer::Impl(imp, args));
                }
            }
        }
        return None;
    }
    let field_tr = shows_with(r, tr);
    // A derived instance: the hand-written impls and the type variables
    // inside, and every impl of a data type reached at instantiations
    // the walk doesn't know.
    let mut subs = Vec::new();
    let unknown = t.reach_core(r, field_tr, ty, true, &mut |x| {
        let inner = match x {
            Ty::Var(_) | Ty::Rigid(_) => true,
            Ty::Con(TyCon::Adt(_), _) => x != ty && t.explicit_instance(r, field_tr, x).is_some(),
            _ => false,
        };
        if inner {
            subs.push((field_tr, x.clone()));
        }
    });
    let imps = r
        .impls
        .iter()
        .filter(|i| i.trait_id == Some(field_tr) && matches!(t.impl_heads.get(&i.id).map(|h| &h.ty), Some(Ty::Con(TyCon::Adt(u), _)) if unknown.contains(u)))
        .map(|i| i.id)
        .collect();
    Some(Answer::Derived(imps, subs))
}

impl<'r> Infer<'r> {
    /// What each impl's inherited trait default methods select at that
    /// impl. A default body is checked once, under its trait's own head as
    /// the only given; each goal that given proved is proved again with the
    /// impl's head, under the impl's bounds (`Typed::inherited`). A use
    /// that runs the default proved those bounds itself.
    pub(super) fn select_inherited_defaults(&mut self) {
        let r = self.r;
        let mut asks: HashMap<(TraitId, u32), Vec<(TraitId, Role)>> = HashMap::new();
        for (key, rec) in &self.out.proofs {
            let Some(dm) = rec.default.filter(|_| !r.callables.unreached(key.0)) else { continue };
            for st in &rec.steps {
                if let By::Given(gt, _) = st.by {
                    let v = asks.entry(dm).or_default();
                    if !v.contains(&(gt, st.role)) {
                        v.push((gt, st.role));
                    }
                }
            }
        }
        if asks.is_empty() {
            return;
        }
        // The abstract associated types minted here name rigid variables of
        // the substitution restored below, so they go with it.
        let saved = (self.s.clone(), self.assoc_skolems.clone(), std::mem::take(&mut self.givens), std::mem::take(&mut self.pred_givens), self.module, self.def, self.diags.len());
        for imp in &r.impls {
            let Some(tr) = imp.trait_id else { continue };
            let Some(head) = self.out.impl_heads.get(&imp.id).cloned() else { continue };
            for (mi, m) in r.trait_(tr).methods.iter().enumerate() {
                let Some(goals) = asks.get(&(tr, mi as u32)) else { continue };
                if imp.methods.iter().any(|(n, _)| *n == m.name) {
                    continue;
                }
                let skolems: Vec<Ty> = head.names.iter().zip(&head.kinds).map(|(n, k)| self.s.fresh_rigid(n, *k)).collect();
                let h = head.ty.instantiate(&skolems);
                self.givens = self.with_supers(head.bounds.iter().map(|(bt, b)| (*bt, b.instantiate(&skolems))).collect());
                self.pred_givens = head.preds.iter().map(|p| p.map(&mut |t| t.instantiate(&skolems))).collect();
                self.module = imp.module;
                self.def = Some(imp.def);
                let (mut log, mut proved, mut residual) = (Vec::new(), Proved::new(), Vec::new());
                for &(gt, role) in goals {
                    let site = Some(Site { id: NodeId(0), at: UseAt::Expr, role, reach: Reach::Root, default: None });
                    let w = Wanted { tr: gt, ty: h.clone(), span: m.span, source: r.def(imp.def).source, def: None, origin: Origin::Bound, site, spent: Default::default() };
                    self.prove(w, &mut residual, &mut proved, &mut log);
                }
                // The types are settled now: the substitution goes below.
                log.retain_mut(|st| match &mut st.by {
                    By::Impl(_, ty) | By::Index(ty) => {
                        *ty = self.s.zonk(ty);
                        true
                    }
                    By::Given(..) => false,
                });
                if !log.is_empty() {
                    self.out.inherited.insert((imp.id, mi as u32), log);
                }
            }
        }
        // An impl that doesn't meet its trait's needs is reported where it
        // is checked.
        let (s, skolems, givens, pred_givens, module, def, n) = saved;
        self.diags.truncate(n);
        (self.s, self.assoc_skolems, self.givens, self.pred_givens, self.module, self.def) = (s, skolems, givens, pred_givens, module, def);
    }
}

/// The associated types a trait's methods can name: its own, then its
/// supertraits', each with the trait that declares it.
pub(crate) fn trait_assoc_of(r: &Resolved, tr: TraitId) -> Vec<(String, TraitId)> {
    let mut v: Vec<(String, TraitId)> = r.trait_(tr).assoc_types.iter().map(|n| (n.clone(), tr)).collect();
    for st in r.all_supertraits(tr) {
        for n in &r.trait_(st).assoc_types {
            if !v.iter().any(|(x, _)| x == n) {
                v.push((n.clone(), st));
            }
        }
    }
    v
}

/// `s` with its first letter upper-case, to start a sentence.
fn capitalized(s: &str) -> String {
    let mut cs = s.chars();
    cs.next().map(|c| c.to_uppercase().chain(cs).collect()).unwrap_or_default()
}
