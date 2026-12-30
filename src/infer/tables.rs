//! `Typed` lookup helpers, constructor/operation/builtin/method/impl scheme
//! construction, structural trait tables and reachability analyses.

use std::collections::{HashMap, HashSet};

use crate::ast::*;
use crate::resolve::*;
use crate::types::*;

use super::payload::{self, Decls, Step};
use super::polarity::SelfRef;
use super::{match_head, type_vars_of, ArgSource, CallInfo, DefaultArg, HeadMatch, Infer, Instance, Mode, Typed};

/// Impls grouped by trait and head type constructor, built once after
/// `impl_heads` is populated. Each bucket preserves `Resolved::impls` order;
/// impls whose head has no `TyCon` (variables, tuples, functions, records,
/// rows, or errors) sit in `wild` and are merged in `ImplId` order into every
/// lookup for that trait.
#[derive(Debug, Default)]
pub(crate) struct ImplIndex {
    by_trait: HashMap<TraitId, Vec<ImplId>>,
    by_con: HashMap<(TraitId, TyCon), Vec<ImplId>>,
    wild: HashMap<TraitId, Vec<ImplId>>,
}

/// Iterator merging a constructor bucket and the wildcard bucket in `ImplId`
/// (`Resolved::impls`) order.
pub(crate) struct ImplCandidates<'a> {
    a: &'a [ImplId],
    b: &'a [ImplId],
}

impl Iterator for ImplCandidates<'_> {
    type Item = ImplId;

    #[inline]
    fn next(&mut self) -> Option<ImplId> {
        match (self.a.first(), self.b.first()) {
            (Some(&x), Some(&y)) => {
                if x.0 <= y.0 {
                    self.a = &self.a[1..];
                    Some(x)
                } else {
                    self.b = &self.b[1..];
                    Some(y)
                }
            }
            (Some(&x), None) => {
                self.a = &self.a[1..];
                Some(x)
            }
            (None, Some(&y)) => {
                self.b = &self.b[1..];
                Some(y)
            }
            (None, None) => None,
        }
    }
}

impl ImplIndex {
    pub(crate) fn build(r: &Resolved, impl_heads: &HashMap<ImplId, Scheme>) -> Self {
        let mut idx = Self::default();
        for (pos, imp) in r.impls.iter().enumerate() {
            debug_assert_eq!(imp.id.index(), pos);
            let Some(tr) = imp.trait_id else { continue };
            idx.by_trait.entry(tr).or_default().push(imp.id);
            let Some(head) = impl_heads.get(&imp.id) else { continue };
            match &head.ty {
                Ty::Con(con, _) => idx.by_con.entry((tr, *con)).or_default().push(imp.id),
                _ => idx.wild.entry(tr).or_default().push(imp.id),
            }
        }
        idx
    }

    pub(crate) fn for_trait(&self, tr: TraitId) -> &[ImplId] {
        self.by_trait.get(&tr).map_or(&[], Vec::as_slice)
    }

    pub(crate) fn for_con(&self, tr: TraitId, con: TyCon) -> &[ImplId] {
        self.by_con.get(&(tr, con)).map_or(&[], Vec::as_slice)
    }

    /// Candidate impls of `tr` that can match `ty` under [`match_head`], in
    /// `Resolved::impls` order.
    pub(crate) fn candidates(&self, tr: TraitId, ty: &Ty) -> ImplCandidates<'_> {
        let wild: &[ImplId] = self.wild.get(&tr).map_or(&[], Vec::as_slice);
        match ty {
            Ty::Con(con, _) => ImplCandidates { a: self.for_con(tr, *con), b: wild },
            Ty::Error => ImplCandidates { a: self.for_trait(tr), b: &[] },
            _ => ImplCandidates { a: wild, b: &[] },
        }
    }
}

impl Typed {
    /// What call expression `e` makes, as inference checked it: its head,
    /// its explicit arguments in call order (receiver first for a dot-call),
    /// and the [`super::DotCall`] recorded at `e.id`, if any.
    ///
    /// Returns `None` for a non-call and for a call inference recorded no
    /// type for. That is the written right-hand `Call` inside a pipe
    /// (`x |> f(a)`), which inference checks as part of the enclosing pipe
    /// rather than as a call of its own, and code inference did not reach
    /// after an error it has already reported.
    pub fn call<'e>(&self, r: &Resolved, e: &'e Expr) -> Option<CallInfo<'e>> {
        if !self.expr_types.contains_key(&e.id) {
            return None;
        }
        let (head, mut args) = e.resolved_call_parts(r)?;
        let dot = self.dot_calls.get(&e.id).copied();
        if dot.is_some() {
            let ExprKind::Field(base, ..) = &head.kind else { unreachable!() };
            args.insert(0, base);
        }
        Some(CallInfo { head, args, dot })
    }

    /// The defaults call `id` computes for its omitted arguments (a dot-call
    /// only: a direct call's defaults are written calls in the tree).
    pub fn defaults_of(&self, id: NodeId) -> impl Iterator<Item = &DefaultArg> {
        self.dot_args.get(&id).into_iter().flatten().filter_map(|src| match src {
            ArgSource::Default(d) => Some(d),
            ArgSource::Arg(_) => None,
        })
    }

    /// `Throw[Int]`, `Cap@s`: an elaboration label as written in messages.
    pub fn show_label(&self, r: &Resolved, l: &EffectLabel) -> String {
        let mut p = TyPrinter::new(r, &self.subst);
        let mut out = r.effect(l.effect).name.clone();
        if !l.args.is_empty() {
            let a: Vec<String> = l.args.iter().map(|t| p.ty(t)).collect();
            out = format!("{}[{}]", out, a.join(", "));
        }
        if let Some(i) = &l.instance {
            out = format!("{}@{}", out, p.ty(i));
        }
        out
    }

    /// Candidate impls of `tr` that can match `ty` under [`match_head`], in
    /// `Resolved::impls` order.
    pub fn impl_candidates(&self, tr: TraitId, ty: &Ty) -> Vec<ImplId> {
        self.impl_index.candidates(tr, ty).collect()
    }

    /// Find the instance of `tr` for a concrete (variable-free) type.
    pub fn instance_for(&self, r: &Resolved, tr: TraitId, ty: &Ty) -> Option<Instance> {
        let trait_info = r.trait_(tr);
        if trait_info.structural {
            // An owner's hand-written impl replaces the derived instance.
            if let Some(i) = self.explicit_instance(r, tr, ty) {
                return Some(i);
            }
            return if ty.contains_fn() { None } else { Some(Instance::Builtin) };
        }
        if builtin_instance(r, tr, ty).is_some() {
            return Some(Instance::Builtin);
        }
        self.explicit_instance(r, tr, ty)
    }

    /// Resolve associated type `name` of `tr` for concrete type `ty`.
    pub fn assoc_type(&self, r: &Resolved, tr: TraitId, name: &str, ty: &Ty) -> Option<Ty> {
        if let Some(t) = builtin_assoc(r, tr, name, ty) {
            return Some(t);
        }
        if let Some(Instance::Impl(imp, args)) = self.explicit_instance(r, tr, ty) {
            return self.impl_assoc.get(&(imp, name.to_string())).map(|a| a.instantiate(&args));
        }
        None
    }

    /// The user impl of `tr` whose head matches `ty`, if any.
    pub(crate) fn explicit_instance(&self, _r: &Resolved, tr: TraitId, ty: &Ty) -> Option<Instance> {
        let (imp, m) = self.matching_head(tr, ty)?;
        let head = &self.impl_heads[&imp];
        let args = m.with_effects(head).into_iter().enumerate().map(|(i, a)| a.unwrap_or_else(|| unmentioned(head, i as u32, ty))).collect();
        Some(Instance::Impl(imp, args))
    }

    /// The impl of `tr` whose head the shared matcher ([`match_head`]) finds
    /// for `ty`, with what it binds of the head's parameters. Inference and
    /// everything after it select an impl by this one rule. A head that has
    /// an error may be meant for any type that fits the rest of it, so it
    /// answers only where no other impl does.
    pub(super) fn matching_head(&self, tr: TraitId, ty: &Ty) -> Option<(ImplId, HeadMatch)> {
        let mut meant = None;
        for imp_id in self.impl_index.candidates(tr, ty) {
            let Some(head) = self.impl_heads.get(&imp_id) else { continue };
            let Some(m) = match_head(head, ty) else { continue };
            if !head.ty.has_error() {
                return Some((imp_id, m));
            }
            meant = meant.or(Some((imp_id, m)));
        }
        meant
    }

    /// The declarations [`super::payload`] walks need.
    pub(crate) fn decls<'a>(&'a self, r: &'a Resolved) -> Decls<'a> {
        Decls { r, ctors: &self.ctor_schemes, nested: &self.nested_types }
    }

    /// Whether a value of type `ty` can contain (at its head too unless
    /// `below_head`) a type whose owner replaced the derived core trait `tr`
    /// (`Eq`, `Ord`, `Show`, ...) with a hand-written impl, looking through
    /// the fields of data types (see [`Typed::reach_core`]). The derived
    /// structural runtime operations call such an impl only once
    /// `register_core_impls` records it. In declaration mode, where the walk
    /// does not know the instantiations, any impl on a data type it reaches
    /// counts.
    pub fn mentions_core_override(&self, r: &Resolved, tr: TraitId, ty: &Ty, below_head: bool) -> bool {
        let has_impl = |u: TypeId| {
            r.impls.iter().any(|i| i.trait_id == Some(tr) && matches!(self.impl_heads.get(&i.id).map(|h| &h.ty), Some(Ty::Con(TyCon::Adt(v), _)) if *v == u))
        };
        let mut first = true;
        payload::walk(self.decls(r), ty.clone(), (), |n| {
            let head = std::mem::replace(&mut first, false);
            let Ty::Con(TyCon::Adt(u), _) = &n.ty else { return Step::Into };
            if head && below_head {
                Step::Into
            } else if if n.approx { has_impl(*u) } else { self.explicit_instance(r, tr, &n.ty).is_some() } {
                Step::Stop
            } else {
                Step::Into
            }
        })
        .stopped
    }

    /// Visit `t` and every type the derived structural `tr` operation (`==`,
    /// `cmp`, `show`) can reach in its values (the payload walk), but not the
    /// inside of a data type with its own hand-written impl of `tr`: the
    /// runtime calls that impl there and never looks at the fields. With
    /// `below_head`, `t` itself is compared structurally, so its inside is
    /// reached. Types reached in declaration mode, whose instantiations the
    /// walk doesn't know, are not visited: their data types are returned
    /// instead (none when every reached type is exact), and the walk goes
    /// through them whatever impls they have.
    pub fn reach_core(&self, r: &Resolved, tr: TraitId, t: &Ty, below_head: bool, visit: &mut dyn FnMut(&Ty)) -> HashSet<TypeId> {
        let mut unknown = HashSet::new();
        payload::walk(self.decls(r), t.clone(), (), |n| {
            if n.effect_row {
                return Step::Over;
            }
            if n.approx {
                if let Ty::Con(TyCon::Adt(u), _) = n.ty {
                    unknown.insert(u);
                }
                return Step::Into;
            }
            visit(&n.ty);
            let opaque = !(below_head && n.ty == *t) && matches!(n.ty, Ty::Con(TyCon::Adt(_), _)) && self.explicit_instance(r, tr, &n.ty).is_some();
            if opaque {
                Step::Over
            } else {
                Step::Into
            }
        });
        unknown
    }

    /// Scheme of a value reference (for instance matching during lowering).
    pub fn scheme_of(&self, v: ValueRef) -> Option<&Scheme> {
        match v {
            ValueRef::Def(d) => self.schemes.get(&d),
            ValueRef::Ctor(c) => self.ctor_schemes.get(c.index()),
            ValueRef::Op(o) => self.op_schemes.get(o.index()),
            ValueRef::Builtin(b) => self.builtin_schemes.get(b.index()),
            ValueRef::Method(t, i) => self.method_schemes.get(&(t, i)),
        }
    }

    /// Return the first surviving `Ty::Error` anywhere in the typed tables, if
    /// any. A program with no error diagnostics must never contain `Ty::Error`.
    pub fn first_error_type(&self, r: &Resolved) -> Option<(crate::span::SourceId, crate::span::Span, String)> {
        if let Some(site) = self.error_type_sites.first() {
            return Some(site.clone());
        }
        let mut clean = HashSet::new();
        let has = |t: &Ty, clean: &mut HashSet<u32>| self.subst.has_error(t, clean);
        let scheme_has = |sc: &Scheme, clean: &mut HashSet<u32>| {
            has(&sc.ty, clean)
                || sc.bounds.iter().any(|(_, t)| has(t, clean))
                || sc.preds.iter().any(|p| match p {
                    Pred::AssocEq(_, a, _, b) => has(a, clean) || has(b, clean),
                    other => has(other.subject(), clean),
                })
        };
        for (d, sc) in &self.schemes {
            if scheme_has(sc, &mut clean) {
                let di = r.def(*d);
                return Some((di.source, di.span, format!("scheme of `{}`", di.name)));
            }
        }
        for (d, t) in &self.def_types {
            if has(t, &mut clean) {
                let di = r.def(*d);
                return Some((di.source, di.span, format!("type of `{}`", di.name)));
            }
        }
        for (d, t) in &self.fn_rows {
            if has(t, &mut clean) {
                let di = r.def(*d);
                return Some((di.source, di.span, format!("effect row of `{}`", di.name)));
            }
        }
        for (i, sc) in self.ctor_schemes.iter().enumerate() {
            if scheme_has(sc, &mut clean) {
                let c = &r.ctors[i];
                return Some((r.modules[r.ty(c.type_id).module].source, c.span, format!("constructor `{}`", c.name)));
            }
        }
        for (i, sc) in self.op_schemes.iter().enumerate() {
            if scheme_has(sc, &mut clean) {
                let o = &r.ops[i];
                return Some((r.modules[r.effect(o.effect).module].source, o.sig.span, format!("operation `{}`", o.name)));
            }
        }
        for (i, sc) in self.builtin_schemes.iter().enumerate() {
            if scheme_has(sc, &mut clean) {
                return Some((r.modules[r.std_module].source, crate::span::Span::DUMMY, format!("builtin `{}`", r.builtins[i].name)));
            }
        }
        for ((tr, mi), sc) in &self.method_schemes {
            if scheme_has(sc, &mut clean) {
                let ti = r.trait_(*tr);
                let m = &ti.methods[*mi as usize];
                return Some((r.modules[ti.module].source, m.span, format!("trait method `{}.{}`", ti.name, m.name)));
            }
        }
        for (iid, sc) in &self.impl_heads {
            if scheme_has(sc, &mut clean) {
                let di = r.def(r.impls[iid.index()].def);
                return Some((di.source, di.span, format!("impl head `{}`", di.name)));
            }
        }
        let entry = r.modules[r.entry_module()].source;
        if self.expr_types.values().any(|t| has(t, &mut clean)) {
            return Some((entry, crate::span::Span::DUMMY, "an expression type".into()));
        }
        if self.binder_types.values().any(|t| has(t, &mut clean)) {
            return Some((entry, crate::span::Span::DUMMY, "a binder type".into()));
        }
        if self.pat_types.values().any(|t| has(t, &mut clean)) {
            return Some((entry, crate::span::Span::DUMMY, "a pattern type".into()));
        }
        if self.insts.values().any(|i| has(&i.ty, &mut clean) || i.args.iter().any(|a| has(a, &mut clean))) {
            return Some((entry, crate::span::Span::DUMMY, "an instantiation type".into()));
        }
        if self.with_info.values().any(|(a, b)| has(a, &mut clean) || has(b, &mut clean)) {
            return Some((entry, crate::span::Span::DUMMY, "a `with` binding type".into()));
        }
        if self.handlers.values().any(|h| {
            h.effect_args.iter().any(|t| has(t, &mut clean))
                || h.state_ty.as_ref().is_some_and(|t| has(t, &mut clean))
                || has(&h.body_ty, &mut clean)
                || has(&h.result_ty, &mut clean)
                || has(&h.outer_row, &mut clean)
        }) {
            return Some((entry, crate::span::Span::DUMMY, "a handler type".into()));
        }
        if self.generic_vars.values().flat_map(|v| v.iter()).any(|t| has(t, &mut clean))
            || self.default_generic_vars.values().flat_map(|v| v.iter()).any(|t| has(t, &mut clean))
            || self.local_insts.values().flat_map(|v| v.iter()).any(|t| has(t, &mut clean))
            || self.throw_conversions.values().flat_map(|v| v.iter()).any(|t| has(t, &mut clean))
            || self.throw_witnesses.values().flat_map(|v| v.iter()).any(|t| has(t, &mut clean))
            || self.for_items.values().any(|t| has(t, &mut clean))
        {
            return Some((entry, crate::span::Span::DUMMY, "an inferred type table".into()));
        }
        let labels = self
            .coercions
            .values()
            .flatten()
            .flat_map(|c| c.amb.iter().chain(c.callee.iter().map(|(l, _)| l)));
        if labels.into_iter().any(|l| l.args.iter().any(|t| has(t, &mut clean)) || l.instance.as_ref().is_some_and(|t| has(t, &mut clean))) {
            return Some((entry, crate::span::Span::DUMMY, "an effect elaboration label".into()));
        }
        None
    }
}


/// Builtin trait instances: sub-goals (types that must also satisfy the trait).
pub(crate) fn builtin_instance(r: &Resolved, tr: TraitId, ty: &Ty) -> Option<Vec<(TraitId, Ty)>> {
    let name = r.trait_(tr).name.as_str();
    if !r.modules[r.trait_(tr).module].is_std() && !r.trait_(tr).structural {
        return None;
    }
    let std_adt = std_adt_name(r, ty);
    match (name, ty) {
        // Each built-in `Index` reads an element its value stores
        // ([`Typed::part_reads`]).
        ("Index" | "IndexSet", Ty::Con(TyCon::Array, _)) => Some(vec![]),
        // v0.8: a tensor is indexed by its shape (`a[i, j]`); arithmetic is
        // elementwise at one shape (`BF16`/`F16` storage included).
        ("Index", Ty::Con(TyCon::Tensor, _)) => Some(vec![]),
        ("Add" | "Sub" | "Mul" | "Neg", Ty::Con(TyCon::Tensor, a)) => match a.first() {
            Some(Ty::Con(TyCon::BF16 | TyCon::F16, _)) => Some(vec![]),
            Some(Ty::Con(TyCon::Bool, _)) => None,
            Some(e) => Some(vec![(tr, e.clone())]),
            None => None,
        },
        ("Div", Ty::Con(TyCon::Tensor, a)) => match a.first() {
            Some(Ty::Con(TyCon::BF16 | TyCon::F16, _)) => Some(vec![]),
            Some(e) => Some(vec![(tr, e.clone())]),
            None => None,
        },
        // v0.8 sealed index sets: `Fin[n]`, runtime sets, `derive(Ix)` enums
        // and flat products of them.
        ("Ix", t) if crate::tensor::lang::is_index_set(r, t) => Some(vec![]),
        // A map finds its keys through their `Ord`.
        ("Index" | "IndexSet", Ty::Con(_, args)) if matches!(std_adt, Some("Dict" | "SortedDict")) => Some(r.trait_named("Ord").zip(args.first().cloned()).into_iter().collect()),
        // Arithmetic (v0.2a): `+ - *` on every numeric scalar, unary `-` on
        // the signed ones, `/` and `Real` only on floats (never `Div[Int]`:
        // `7 / 2` stays `E_INT_DIV`), and literals at every numeric scalar.
        ("Add" | "Sub" | "Mul" | "FromInt", Ty::Con(c, _)) if c.is_numeric() => Some(vec![]),
        ("Neg", Ty::Con(c, _)) if c.is_numeric() && !c.is_unsigned() => Some(vec![]),
        ("Div" | "Real" | "FromFloat", Ty::Con(TyCon::Float | TyCon::F32, _)) => Some(vec![]),
        // Explicit overflow behavior on the fixed-width integers (`Int`'s
        // `Checked`/`Saturating` are ordinary prelude impls).
        ("Wrapping", Ty::Con(c, _)) if c.is_integer() => Some(vec![]),
        ("Checked" | "Saturating", Ty::Con(c, _)) if c.is_integer() && *c != TyCon::Int => Some(vec![]),
        ("Len", Ty::Con(TyCon::Array | TyCon::String | TyCon::Bytes, _)) => Some(vec![]),
        ("Concat", Ty::Con(TyCon::String, _)) => Some(vec![]),
        ("Concat", Ty::Con(TyCon::Array, _)) => Some(vec![]),
        _ => None,
    }
}


/// The name of a `std` data type at the head of `ty`.
pub(super) fn std_adt_name<'a>(r: &'a Resolved, ty: &Ty) -> Option<&'a str> {
    match ty {
        Ty::Con(TyCon::Adt(tid), _) if r.modules[r.ty(*tid).module].is_std() => Some(r.ty(*tid).name.as_str()),
        _ => None,
    }
}


/// Associated types of the built-in instances: `Index` (`Key`, `Val`).
pub(crate) fn builtin_assoc(r: &Resolved, tr: TraitId, name: &str, ty: &Ty) -> Option<Ty> {
    let ti = r.trait_(tr);
    if !r.modules[ti.module].is_std() {
        return None;
    }
    let std_adt = std_adt_name(r, ty);
    let args: &[Ty] = match ty {
        Ty::Con(_, a) => a,
        _ => &[],
    };
    match (ti.name.as_str(), name) {
        ("Index" | "IndexSet", "Key") => match (ty, std_adt) {
            (Ty::Con(TyCon::Tensor, _), _) => Some(args[1].clone()),
            (Ty::Con(TyCon::Array, _), _) => Some(Ty::int()),
            (_, Some("Dict" | "SortedDict")) => Some(args[0].clone()),
            _ => None,
        },
        ("Index" | "IndexSet", "Val") => match (ty, std_adt) {
            (Ty::Con(TyCon::Tensor, _), _) => Some(args[0].clone()),
            (Ty::Con(TyCon::Array, _), _) => Some(args[0].clone()),
            (_, Some("Dict" | "SortedDict")) => Some(args[1].clone()),
            _ => None,
        },
        _ => None,
    }
}

/// Hand-written `Eq` impls without type parameters that an effect law's
/// structural comparison (`Machine::law_equal_for`) may run, when the program
/// defines at least one non-library effect law. Empty when the program has no
/// effect law.
pub(crate) fn effect_law_eq_impls(r: &Resolved, t: &Typed) -> Vec<ImplId> {
    let has_effect_law = r.defs.iter().any(|d| {
        !d.is_std
            && !r.modules[d.module].path.first().is_some_and(|s| s == STD_MODULE)
            && d.kind == DefKind::Prop
            && matches!(
                &r.item(d.id).kind,
                ItemKind::Prop(p) if p.law.as_ref().is_some_and(|l| l.is_effect)
            )
    });
    if !has_effect_law {
        return Vec::new();
    }
    let Some(eq) = r.trait_named("Eq") else {
        return Vec::new();
    };
    r.impls
        .iter()
        .filter(|i| i.trait_id == Some(eq))
        .filter(|i| t.impl_heads.get(&i.id).is_some_and(|h| h.kinds.is_empty()))
        .map(|i| i.id)
        .collect()
}

/// The predicate of a built-in predicate trait applied to `t`.
pub(super) fn builtin_pred(bp: BuiltinPred, t: Ty) -> Pred {
    match bp {
        BuiltinPred::OneShot => Pred::OneShot(t),
        BuiltinPred::ThreadSafe => Pred::ThreadSafe(t),
        BuiltinPred::Pure => Pred::Pure(t),
        BuiltinPred::Send => Pred::Send(t),
        BuiltinPred::Data => Pred::Data(t),
    }
}


impl<'r> Infer<'r> {
    pub(super) fn init_tables(&mut self) {
        let r = self.r;
        for e in &r.effects {
            if !e.params.is_empty() {
                self.s.set_label_arity(&e.label, e.params.len());
            }
            self.s.set_label_arity(&instanced_label(&e.label), e.params.len() + 1);
        }
        // Review S1: check every alias body once (malformed arity inside an
        // alias is an error even when the alias is never used).
        for (i, al) in r.aliases.iter().enumerate() {
            let aid = AliasId(i as u32);
            if r.cyclic_aliases.contains(&aid) {
                continue;
            }
            let mut scope: HashMap<String, Ty> = HashMap::new();
            for (k, p) in al.params.iter().enumerate() {
                scope.insert(p.clone(), Ty::Gen(k as u32));
            }
            let (t, fits) = self.check_alias_body(&al.ty, al.module, &mut scope);
            if !fits && al.params.is_empty() {
                self.too_large_aliases.insert(aid);
            }
            if t.has_error() {
                let di = r.def(al.def);
                self.out.error_type_sites.push((di.source, di.span, format!("alias `{}`", al.name)));
            }
        }
        for (i, ra) in r.row_aliases.iter().enumerate() {
            if r.cyclic_row_aliases.contains(&RowAliasId(i as u32)) {
                continue;
            }
            let mut scope: HashMap<String, Ty> = HashMap::new();
            for (p, k) in ra.params.iter().zip(&ra.param_kinds) {
                scope.insert(p.clone(), self.s.fresh(*k));
            }
            let (t, _) = self.row_in_written(&ra.row, ra.module, &mut scope, Mode::Fixed);
            if t.has_error() {
                self.out.error_type_sites.push((ra.source, ra.name_span, format!("row alias `{}`", ra.name)));
            }
        }
        // Constructors.
        for c in &r.ctors {
            let ti = r.ty(c.type_id);
            let m = ti.module;
            let mut scope: HashMap<String, Ty> = HashMap::new();
            let gens: Vec<Ty> = ti.params.iter().enumerate().map(|(i, p)| {
                scope.insert(p.clone(), Ty::Gen(i as u32));
                Ty::Gen(i as u32)
            }).collect();
            let mut fields = Vec::with_capacity(c.fields.len());
            let mut wfields = Vec::with_capacity(c.fields.len());
            for f in &c.fields {
                let (ft, wt) = self.texpr_in_written(f, m, &mut scope, Mode::Fixed);
                fields.push(ft);
                wfields.push(wt);
            }
            self.out.written_ctors.push(wfields);
            let result = Ty::Con(TyCon::Adt(c.type_id), gens);
            let ty = if fields.is_empty() { result } else { Ty::Fn(fields, Box::new(result), Box::new(Ty::RowEmpty)) };
            // Declared parameter kinds: `type Work[e] = Work(() -> Unit ! e)`
            // quantifies `e` as an effect row.
            self.out.ctor_schemes.push(Scheme { kinds: ti.param_kinds.clone(), names: ti.params.clone(), bounds: vec![], preds: vec![], ty });
        }
        // Operations.
        for o in &r.ops {
            let e = r.effect(o.effect);
            let mut scope: HashMap<String, Ty> = HashMap::new();
            let mut names = e.params.clone();
            let mut kinds = e.param_kinds.clone();
            for (i, p) in e.params.iter().enumerate() {
                scope.insert(p.clone(), Ty::Gen(i as u32));
            }
            // Operation-level variables (`a` in `fail(msg: String) -> a`)
            // are quantified per operation, with the kind of their position.
            let mut uses = Vec::new();
            o.sig.params.iter().for_each(|(_, t)| kinded_var_uses(r, t, e.module, &mut uses));
            kinded_var_uses(r, &o.sig.ret, e.module, &mut uses);
            for (v, k, _) in uses {
                if !scope.contains_key(&v) {
                    scope.insert(v.clone(), Ty::Gen(names.len() as u32));
                    names.push(v);
                    kinds.push(k);
                }
            }
            let mut params = Vec::with_capacity(o.sig.params.len());
            let mut wparams = Vec::with_capacity(o.sig.params.len());
            for (_, t) in &o.sig.params {
                let (pt, wt) = self.texpr_in_written(t, e.module, &mut scope, Mode::Fixed);
                params.push(pt);
                wparams.push(wt);
            }
            let (ret, wret) = self.texpr_in_written(&o.sig.ret, e.module, &mut scope, Mode::Fixed);
            self.out.written_ops.push((wparams, wret));
            let eff_args: Vec<Ty> = (0..e.params.len()).map(|i| Ty::Gen(i as u32)).collect();
            let row = Ty::RowExt(e.label.clone(), eff_args, Box::new(Ty::RowEmpty));
            let mut preds = Vec::new();
            if r.modules[e.module].is_std() && e.name == "Async" && o.name == "async_spawn" {
                preds.push(Pred::Send(Ty::Gen(0)));
            }
            self.out.op_schemes.push(Scheme { kinds, names, bounds: vec![], preds, ty: Ty::Fn(params, Box::new(ret), Box::new(row)) });
        }
        // Builtins.
        for b in &r.builtins {
            let mut next = 0u32;
            let te = crate::parser::parse_type_str(b.sig, &mut next).expect("builtin signature parses");
            let mut scope: HashMap<String, Ty> = HashMap::new();
            let mut names = Vec::new();
            for v in type_vars_of(&te) {
                scope.insert(v.clone(), Ty::Gen(names.len() as u32));
                names.push(v);
            }
            // Builtins are total: their own row carries no hidden `Diverge`
            // (closed callback parameters still do). One that runs a callback
            // states it with a row variable, `(() -> a ! e) -> ... ! e`, so the
            // callback's `Diverge` reaches the caller.
            let (raw_ty, mut wty) = self.texpr_in_written(&te, r.std_module, &mut scope, Mode::Fixed);
            if let super::WrittenTy::Fn { is_total, .. } = &mut wty {
                *is_total = true;
            }
            self.out.written_builtins.push(wty);
            let ty = match raw_ty {
                Ty::Fn(p, ret, row) => {
                    let (ls, t) = row.row_parts();
                    Ty::Fn(p, ret, Box::new(Ty::row(ls.into_iter().filter(|(l, _)| l != DIVERGE).collect(), t)))
                }
                other => other,
            };
            let bounds = b
                .bounds
                .iter()
                .filter_map(|(tr, v)| Some((r.trait_named(tr)?, scope.get(*v)?.clone())))
                .collect();
            let kinds = self.var_kinds_of(&te, r.std_module, &names);
            self.out.builtin_schemes.push(Scheme { kinds, names, bounds, preds: vec![], ty });
        }
        // Associated types: the trait's own, then its supertraits'.
        for t in &r.traits {
            self.trait_assoc.insert(t.id, super::solve::trait_assoc_of(r, t.id));
        }
        // Trait methods.
        for t in &r.traits {
            let assoc = self.trait_assoc.get(&t.id).cloned().unwrap_or_default();
            for (i, m) in t.methods.iter().enumerate() {
                let mut scope: HashMap<String, Ty> = HashMap::new();
                let mut names = vec![t.param.clone()];
                let mut kinds = vec![Kind::Type];
                scope.insert(t.param.clone(), Ty::Gen(0));
                // Associated types (`Item`) are scheme variables tied to the
                // trait parameter by `AssocEq` (slots 1..=n).
                let mut preds = Vec::new();
                for (n, owner) in &assoc {
                    let g = Ty::Gen(names.len() as u32);
                    scope.insert(n.clone(), g.clone());
                    preds.push(Pred::AssocEq(*owner, Ty::Gen(0), n.clone(), g));
                    names.push(n.clone());
                    kinds.push(Kind::Type);
                }
                // Method-level variables may appear anywhere in the
                // signature (parameters, result or effect row); each is
                // quantified with the kind of its position.
                let mut uses = Vec::new();
                m.params.iter().for_each(|(_, pt)| kinded_var_uses(r, pt, t.module, &mut uses));
                kinded_var_uses(r, &m.ret, t.module, &mut uses);
                if let Some(rw) = &m.row {
                    kinded_row_uses(r, rw, t.module, &mut uses);
                }
                for (v, k, _) in uses {
                    if !scope.contains_key(&v) {
                        scope.insert(v.clone(), Ty::Gen(names.len() as u32));
                        names.push(v);
                        kinds.push(k);
                    }
                }
                let mut params = Vec::with_capacity(m.params.len());
                let mut wparams = Vec::with_capacity(m.params.len());
                for (_, pt) in &m.params {
                    let (t, wt) = self.texpr_in_written(pt, t.module, &mut scope, Mode::Fixed);
                    params.push(t);
                    wparams.push(wt);
                }
                let (ret, wret) = self.texpr_in_written(&m.ret, t.module, &mut scope, Mode::Fixed);
                let (mut row, wrow) = match &m.row {
                    Some(rw) => {
                        let (rt, wr) = self.row_in_written(rw, t.module, &mut scope, Mode::Fixed);
                        (rt, Some(wr))
                    }
                    None => (Ty::RowEmpty, None),
                };
                if let (true, Some(rw), Some(wrw)) = (m.is_total, &m.row, &wrow) {
                    self.check_total_written(t.module, wrw, rw.span);
                }
                self.out.written_methods.insert((t.id, i as u32), super::WrittenMethod { params: wparams, ret: wret, row: wrow, is_total: m.is_total });
                // Hidden `Diverge` (PLAN_V1 §1.3): an unmarked trait method
                // may diverge; `total fn` promises termination.
                if !m.is_total && !self.labels_off() {
                    row = Ty::RowExt(DIVERGE.into(), vec![], Box::new(row));
                }
                self.out.method_schemes.insert((t.id, i as u32), Scheme { kinds, names, bounds: vec![(t.id, Ty::Gen(0))], preds, ty: Ty::Fn(params, Box::new(ret), Box::new(row)) });
            }
        }
        // Impl heads.
        for imp in &r.impls {
            if let ItemKind::Impl(decl) = &r.item(imp.def).kind {
                let mut scope: HashMap<String, Ty> = HashMap::new();
                let mut names = Vec::new();
                for v in type_vars_of(&decl.ty) {
                    scope.insert(v.clone(), Ty::Gen(names.len() as u32));
                    names.push(v);
                }
                let (mut head, whead) = self.texpr_in_written(&decl.ty, imp.module, &mut scope, Mode::Fixed);
                self.out.written_impl_heads.insert(imp.id, whead);
                let kinds = self.var_kinds_of(&decl.ty, imp.module, &names);
                let hidden = only_in_effects(&head, &kinds);
                for &i in &hidden {
                    let v = &names[i as usize];
                    let msg = format!("I can't tell what `{v}` is where this impl is used: its type mentions `{v}` only inside effects, and the program that runs doesn't keep the effects of a function's type.");
                    let hint = format!("Mention `{v}` outside the effects too, as a part of the impl's type, or write a generic function instead: a function gets the type of `{v}` from each call.");
                    self.error_in(imp.module, "E_IMPL_EFFECT_PARAM", decl.ty.span(), msg).hint = Some(hint);
                }
                if !hidden.is_empty() {
                    head = head.map_vars(&mut |t| matches!(t, Ty::Gen(i) if hidden.contains(i)).then_some(Ty::Error));
                }
                let mut bounds = Vec::new();
                let mut preds = Vec::new();
                let mut written = Vec::new();
                for b in &decl.bounds {
                    let Some(t) = r.lookup_trait(imp.module, &b.trait_name) else { continue };
                    let subject = self.bound_subject(t, &b.ty, imp.module, &mut scope, Mode::Fixed);
                    if let Ty::Gen(i) = subject.0 {
                        let want = r.trait_(t).param_kinds.first().copied().unwrap_or(Kind::Type);
                        if let Some(&have) = kinds.get(i as usize) {
                            if have != want {
                                let msg = format!("`{}` takes {}, but `{}` is {} in this impl.", r.trait_(t).name, want.describe(), names[i as usize], have.describe());
                                self.error_in(imp.module, "E_KIND_MISMATCH", b.ty.span(), msg).hint = Some(format!("Constrain a variable of the right kind with `{}`.", r.trait_(t).name));
                                continue;
                            }
                        }
                    }
                    let super::tyexpr::SplitBound { bound, preds: ps, written: wb } = self.split_bound(t, subject, b, imp.module, &mut scope, Mode::Fixed);
                    if let Some(wb) = wb {
                        written.push(wb);
                    }
                    bounds.extend(bound);
                    preds.extend(ps.into_iter().map(|(p, _)| p));
                }
                if !written.is_empty() {
                    self.out.written_where.insert(super::WhereKey::Impl(imp.id), written);
                }
                for (n, te, sp) in &decl.assoc_types {
                    let used = self.var_kinds_of(te, imp.module, &names);
                    for v in type_vars_of(te) {
                        let Some(i) = names.iter().position(|x| *x == v) else { continue };
                        if used[i] != kinds[i] {
                            let msg = format!("`{}` is used as {} here, but it is {} in this impl.", v, used[i].describe(), kinds[i].describe());
                            self.error_in(imp.module, "E_KIND_MISMATCH", te.span(), msg);
                        }
                    }
                    let (t, wt) = self.texpr_in_written(te, imp.module, &mut scope, Mode::Fixed);
                    if t.has_error() {
                        let di = r.def(imp.def);
                        self.out.error_type_sites.push((di.source, *sp, format!("associated type `{}` of `{}`", n, di.name)));
                    }
                    self.out.written_impl_assoc.insert((imp.id, n.clone()), wt);
                    self.out.impl_assoc.insert((imp.id, n.clone()), t);
                }
                self.out.impl_heads.insert(imp.id, Scheme { kinds, names, bounds, preds, ty: head });
            }
        }
        self.out.impl_index = ImplIndex::build(r, &self.out.impl_heads);
        // D2: negatively recursive types; D3: self-referential effects. Both
        // work on the checked types, so aliases are already expanded and
        // recursion through other data types is followed. A data type is
        // negatively recursive when a value of it meets one of its own type
        // through a flip; an effect refers to itself when code performing it
        // takes in a function performing it (`polarity::Contains`).
        (self.out.nested_types, self.out.recursive_types) = payload::classify(r, &self.out.ctor_schemes);
        let ops = &self.out.op_schemes;
        let polarity = super::polarity::Polarities::new(r, &self.out.ctor_schemes, ops);
        self.out.param_flow = super::polarity::param_flow(r, &self.out.ctor_schemes, ops);
        let contains = super::polarity::Contains::new(r, &self.out.ctor_schemes, ops, &polarity);
        let negative: Vec<TypeId> = r.types.iter().filter(|t| t.builtin.is_none() && contains.negatively_recursive(t.id)).map(|t| t.id).collect();
        let self_ref: Vec<EffectId> =
            r.effects.iter().filter(|e| contains.refers_to_itself(r, &self.out.ctor_schemes, ops, &polarity, e.id, &[], |a, b| self.s.args_apart(a, b)) != SelfRef::No).map(|e| e.id).collect();
        self.out.negative_types.extend(negative);
        self.out.self_ref_effects.extend(self_ref);
        self.flow = Some((polarity, contains));
    }


    /// A `std` data type by name.
    pub(super) fn std_type(&self, name: &str) -> Option<TypeId> {
        let r = self.r;
        r.types.iter().find(|t| t.name == name && r.modules[t.module].is_std()).map(|t| t.id)
    }


    /// The label of `std`'s `Throw[e]`.
    pub(super) fn throw_label(&self) -> Option<String> {
        let r = self.r;
        r.effects.iter().find(|e| e.name == "Throw" && r.modules[e.module].is_std()).map(|e| e.label.clone())
    }


    pub(super) fn fields_of(&self, c: CtorId, args: &[Ty]) -> Vec<Ty> {
        match self.out.ctor_schemes[c.index()].ty.instantiate(args) {
            Ty::Fn(f, _, _) => f,
            _ => vec![],
        }
    }

    /// D3 at the arguments a handler is installed at: whether handling
    /// `eff` at `eff_args` can supply a function performing it to the code
    /// it handles. `self_ref_effects` is the same question with no argument
    /// known.
    pub(super) fn instantiated_effect_is_self_ref(&self, eff: EffectId, eff_args: &[Ty]) -> SelfRef {
        let args: Vec<Ty> = eff_args.iter().map(|a| self.s.zonk(a)).collect();
        // `init_tables` sets the table before any handler is checked.
        let Some((polarity, contains)) = &self.flow else { return SelfRef::Yes };
        contains.refers_to_itself(self.r, &self.out.ctor_schemes, &self.out.op_schemes, polarity, eff, &args, |a, b| self.s.args_apart(a, b))
    }

}

/// What parameter `i` of the impl head `head` is where the match with `ty`
/// binds it to nothing. A row that only effects mention is empty in the
/// program that runs. A type that the head doesn't mention at all, once its
/// aliases are expanded, is `()` (see [`Infer::head_args`]). Any other type
/// is bound ([`only_in_effects`]), but for one under a type that has an
/// error.
fn unmentioned(head: &Scheme, i: u32, ty: &Ty) -> Ty {
    if head.kinds[i as usize].is_row() {
        return Ty::RowEmpty;
    }
    if head.ty.has_error() || ty.has_error() {
        return Ty::Error;
    }
    assert!(!super::solve::mentioned(&head.ty).contains(&i), "internal compiler error: an impl's type parameter has no type");
    Ty::unit()
}

/// The parameters of impl head `head`, effect rows apart, that it mentions
/// only inside effects. No impl may have one: effects don't last until the
/// program runs, which finds an impl's parameters in the type it is used at.
fn only_in_effects(head: &Ty, kinds: &[Kind]) -> Vec<u32> {
    fn outside(t: &Ty, found: &mut HashSet<u32>) {
        match t {
            Ty::Gen(i) => {
                found.insert(*i);
            }
            Ty::Con(_, a) | Ty::Tuple(a) => a.iter().for_each(|t| outside(t, found)),
            Ty::Fn(p, r, _) => {
                p.iter().for_each(|t| outside(t, found));
                outside(r, found);
            }
            Ty::Record(r) => outside(r, found),
            Ty::RowExt(l, a, r) => {
                if l.starts_with(FIELD_PREFIX) {
                    a.iter().for_each(|t| outside(t, found));
                }
                outside(r, found);
            }
            Ty::Var(_) | Ty::Rigid(_) | Ty::RowEmpty | Ty::Error => {}
        }
    }
    let mut found = HashSet::new();
    outside(head, &mut found);
    let mut hidden: Vec<u32> = super::solve::mentioned(head).into_iter().filter(|i| kinds[*i as usize] != Kind::EffectRow && !found.contains(i)).collect();
    hidden.sort_unstable();
    hidden
}
