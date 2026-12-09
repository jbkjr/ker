//! `Typed` lookup helpers, constructor/operation/builtin/method/impl scheme
//! construction, structural trait tables and reachability analyses.

use std::collections::{HashMap, HashSet};

use crate::ast::*;
use crate::resolve::*;
use crate::types::*;

use super::{match_gen, type_vars_of, Infer, Instance, Mode, Typed};

impl Typed {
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

    /// The user impl of `tr` whose head matches `ty`, if any.
    fn explicit_instance(&self, r: &Resolved, tr: TraitId, ty: &Ty) -> Option<Instance> {
        for imp in &r.impls {
            if imp.trait_id != Some(tr) {
                continue;
            }
            let head = self.impl_heads.get(&imp.id)?;
            let mut args = Vec::new();
            if match_gen(&head.ty, ty, &mut args) {
                let args = (0..head.kinds.len()).map(|i| args.get(i).cloned().flatten().unwrap_or(Ty::unit())).collect();
                return Some(Instance::Impl(imp.id, args));
            }
        }
        None
    }

    /// Whether a value of type `ty` can contain (at its head too unless
    /// `below_head`) a type whose owner replaced the derived core trait `tr`
    /// (`Eq`, `Ord`, `Show`, ...) with a hand-written impl, looking through
    /// the fields of data types (see [`Typed::reach_core`]). The derived
    /// structural runtime operations call such an impl only once
    /// `register_core_impls` records it. An incomplete search (non-regular
    /// nesting) counts as a yes whenever any impl of `tr` exists.
    pub fn mentions_core_override(&self, r: &Resolved, tr: TraitId, ty: &Ty, below_head: bool) -> bool {
        let mut found = false;
        let mut first = true;
        let complete = self.reach_core(r, tr, ty, below_head, &mut |t| {
            let head = std::mem::replace(&mut first, false);
            if !found && !(head && below_head) && matches!(t, Ty::Con(TyCon::Adt(_), _)) {
                found = matches!(self.explicit_instance(r, tr, t), Some(Instance::Impl(..)));
            }
        });
        found || (!complete && r.impls.iter().any(|i| i.trait_id == Some(tr)))
    }

    /// Visit `t` and every type the derived structural `tr` operation (`==`,
    /// `cmp`, `show`) can reach in its values (see [`reach`]), but not the
    /// inside of a data type with its own hand-written impl of `tr`: the
    /// runtime calls that impl there and never looks at the fields (v0.4-rc6
    /// Fable hold: `W`'s `impl Eq[W]` keeps `[W] == [W]` away from a generic
    /// `impl Eq[Box[t]]` on a field of `W`). With `below_head`, `t` itself is
    /// compared structurally, so its inside is reached. False when the
    /// search stopped early.
    pub fn reach_core(&self, r: &Resolved, tr: TraitId, t: &Ty, below_head: bool, visit: &mut dyn FnMut(&Ty)) -> bool {
        let opaque = |x: &Ty| !(below_head && x == t) && self.explicit_instance(r, tr, x).is_some();
        reach_until(r, &self.ctor_schemes, t, &opaque, visit)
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
}


/// Builtin trait instances: sub-goals (types that must also satisfy the trait).
pub(super) fn builtin_instance(r: &Resolved, tr: TraitId, ty: &Ty) -> Option<Vec<Ty>> {
    let name = r.trait_(tr).name.as_str();
    if !r.modules[r.trait_(tr).module].is_std() && !r.trait_(tr).structural {
        return None;
    }
    let std_adt = std_adt_name(r, ty);
    match (name, ty) {
        ("Iterable", Ty::Con(TyCon::Array, _)) => Some(vec![]),
        ("Iterable", _) if matches!(std_adt, Some("List" | "Dict" | "Set" | "SortedDict")) => Some(vec![]),
        ("Iterator", Ty::Con(TyCon::Adt(_), _)) if std_adt == Some("Cursor") => Some(vec![]),
        ("Index" | "IndexSet", Ty::Con(TyCon::Array, _)) => Some(vec![]),
        // v0.8: a tensor is indexed by its shape (`a[i, j]`); arithmetic is
        // elementwise at one shape (`BF16`/`F16` storage included).
        ("Index", Ty::Con(TyCon::Tensor, _)) => Some(vec![]),
        ("Add" | "Sub" | "Mul" | "Neg", Ty::Con(TyCon::Tensor, a)) => match a.first() {
            Some(Ty::Con(TyCon::BF16 | TyCon::F16, _)) => Some(vec![]),
            Some(Ty::Con(TyCon::Bool, _)) => None,
            Some(e) => Some(vec![e.clone()]),
            None => None,
        },
        ("Div", Ty::Con(TyCon::Tensor, a)) => match a.first() {
            Some(Ty::Con(TyCon::BF16 | TyCon::F16, _)) => Some(vec![]),
            Some(e) => Some(vec![e.clone()]),
            None => None,
        },
        // v0.8 sealed index sets: `Fin[n]`, runtime sets, `derive(Ix)` enums
        // and flat products of them.
        ("Ix", t) if crate::tensor::lang::is_index_set(r, t) => Some(vec![]),
        ("Index" | "IndexSet", _) if matches!(std_adt, Some("Dict" | "SortedDict")) => Some(vec![]),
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


/// Associated types of the built-in instances: `Iterable` (`Item`, `Iter`),
/// `Iterator` (`Item`) and `Index` (`Key`, `Val`).
pub(super) fn builtin_assoc(r: &Resolved, tr: TraitId, name: &str, ty: &Ty) -> Option<Ty> {
    let ti = r.trait_(tr);
    if !r.modules[ti.module].is_std() {
        return None;
    }
    let std_adt = std_adt_name(r, ty);
    let args: &[Ty] = match ty {
        Ty::Con(_, a) => a,
        _ => &[],
    };
    let pair = || Ty::Tuple(vec![args[0].clone(), args[1].clone()]);
    match (ti.name.as_str(), name) {
        ("Iterable", "Item") => match (ty, std_adt) {
            (Ty::Con(TyCon::Array, _), _) | (_, Some("List" | "Set")) => Some(args[0].clone()),
            (_, Some("Dict" | "SortedDict")) => Some(pair()),
            _ => None,
        },
        ("Iterable", "Iter") => {
            builtin_instance(r, tr, ty)?;
            let cursor = r.types.iter().find(|t| t.name == "Cursor" && r.modules[t.module].is_std())?;
            Some(Ty::Con(TyCon::Adt(cursor.id), vec![ty.clone()]))
        }
        ("Iterator", "Item") if std_adt == Some("Cursor") => {
            let it = r.trait_named("Iterable")?;
            builtin_assoc(r, it, "Item", &args[0])
        }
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


/// The predicate of a built-in predicate trait applied to `t`.
pub(super) fn builtin_pred(bp: BuiltinPred, t: Ty) -> Pred {
    match bp {
        BuiltinPred::OneShot => Pred::OneShot(t),
        BuiltinPred::ThreadSafe => Pred::ThreadSafe(t),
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
            if r.cyclic_aliases.contains(&AliasId(i as u32)) {
                continue;
            }
            let mut scope: HashMap<String, Ty> = HashMap::new();
            for (p, k) in al.params.iter().zip(al.param_kinds.clone()) {
                let v = self.s.fresh(k);
                scope.insert(p.clone(), v);
            }
            self.texpr_in(&al.ty, al.module, &mut scope, Mode::Fixed);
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
            let fields: Vec<Ty> = c.fields.iter().map(|f| self.texpr_in(f, m, &mut scope, Mode::Fixed)).collect();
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
            let mut kinds = vec![Kind::Type; e.params.len()];
            for (i, p) in e.params.iter().enumerate() {
                scope.insert(p.clone(), Ty::Gen(i as u32));
            }
            // Operation-level variables (`a` in `fail(msg: String) -> a`)
            // are quantified per operation, with the kind of their position.
            let mut uses = Vec::new();
            o.sig.params.iter().for_each(|(_, t)| type_var_uses(t, &mut uses));
            type_var_uses(&o.sig.ret, &mut uses);
            for (v, k, _) in uses {
                if !scope.contains_key(&v) {
                    scope.insert(v.clone(), Ty::Gen(names.len() as u32));
                    names.push(v);
                    kinds.push(k);
                }
            }
            let params: Vec<Ty> = o.sig.params.iter().map(|(_, t)| self.texpr_in(t, e.module, &mut scope, Mode::Fixed)).collect();
            let ret = self.texpr_in(&o.sig.ret, e.module, &mut scope, Mode::Fixed);
            let eff_args: Vec<Ty> = (0..e.params.len()).map(|i| Ty::Gen(i as u32)).collect();
            let row = Ty::RowExt(e.label.clone(), eff_args, Box::new(Ty::RowEmpty));
            self.out.op_schemes.push(Scheme { kinds, names, bounds: vec![], preds: vec![], ty: Ty::Fn(params, Box::new(ret), Box::new(row)) });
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
            // (closed callback parameters still do).
            let ty = match self.texpr_in(&te, r.std_module, &mut scope, Mode::Fixed) {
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
            let mut v: Vec<(String, TraitId)> = t.assoc_types.iter().map(|n| (n.clone(), t.id)).collect();
            for st in r.all_supertraits(t.id) {
                for n in &r.trait_(st).assoc_types {
                    if !v.iter().any(|(x, _)| x == n) {
                        v.push((n.clone(), st));
                    }
                }
            }
            self.trait_assoc.insert(t.id, v);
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
                m.params.iter().for_each(|(_, pt)| type_var_uses(pt, &mut uses));
                type_var_uses(&m.ret, &mut uses);
                if let Some(rw) = &m.row {
                    row_var_uses(rw, &mut uses);
                }
                for (v, k, _) in uses {
                    if !scope.contains_key(&v) {
                        scope.insert(v.clone(), Ty::Gen(names.len() as u32));
                        names.push(v);
                        kinds.push(k);
                    }
                }
                let params: Vec<Ty> = m.params.iter().map(|(_, pt)| self.texpr_in(pt, t.module, &mut scope, Mode::Fixed)).collect();
                let ret = self.texpr_in(&m.ret, t.module, &mut scope, Mode::Fixed);
                let mut row = match &m.row {
                    Some(rw) => self.row_in(rw, t.module, &mut scope, Mode::Fixed),
                    None => Ty::RowEmpty,
                };
                // Hidden `Diverge` (PLAN_V1 §1.3): an unmarked trait method
                // may diverge; `total fn` promises termination.
                if !m.is_total {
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
                let head = self.texpr_in(&decl.ty, imp.module, &mut scope, Mode::Fixed);
                let bounds = decl
                    .bounds
                    .iter()
                    .filter_map(|b| {
                        let t = r.lookup_trait(imp.module, &b.trait_name)?;
                        Some((t, self.texpr_in(&b.ty, imp.module, &mut scope, Mode::Fixed)))
                    })
                    .collect();
                for (n, te, _) in &decl.assoc_types {
                    let t = self.texpr_in(te, imp.module, &mut scope, Mode::Fixed);
                    self.impl_assoc.insert((imp.id, n.clone()), t);
                }
                let kinds = self.var_kinds_of(&decl.ty, imp.module, &names);
                self.out.impl_heads.insert(imp.id, Scheme { kinds, names, bounds, preds: vec![], ty: head });
            }
        }
        // D2: negatively recursive types; D3: self-referential effects. Both
        // work on the checked types, so aliases are already expanded and
        // recursion through other data types is followed.
        let cs = &self.out.ctor_schemes;
        for t in &r.types {
            if t.builtin.is_some() {
                continue;
            }
            let own: Vec<Ty> = (0..t.params.len()).map(|i| Ty::Gen(i as u32)).collect();
            let mut fn_params: Vec<Ty> = Vec::new();
            let complete = reach(r, cs, &Ty::Con(TyCon::Adt(t.id), own), &mut |x| {
                if let Ty::Fn(ps, _, _) = x {
                    fn_params.extend(ps.iter().cloned());
                }
            });
            // Review S5: an incomplete search (non-regular nesting) counts as
            // negative unless no declaration it can reach holds a function at
            // all (then no value of it can be negatively recursive).
            let own_ty = Ty::Con(TyCon::Adt(t.id), (0..t.params.len()).map(|i| Ty::Gen(i as u32)).collect());
            if (!complete && may_hold_fn(r, cs, &own_ty)) || fn_params.iter().any(|p| mentions_adt(r, cs, p, t.id)) {
                self.out.negative_types.insert(t.id);
            }
        }
        // Effects whose operations' types (through data types) carry
        // functions performing an effect; self-referential when the
        // effect reaches itself.
        let mut eff_edges: HashMap<String, HashSet<String>> = HashMap::new();
        let mut incomplete: HashSet<String> = HashSet::new();
        for e in &r.effects {
            let mut labels = HashSet::new();
            for o in &e.ops {
                if let Ty::Fn(ps, ret, _) = &self.out.op_schemes[o.index()].ty {
                    for t in ps.iter().chain(std::iter::once(&**ret)) {
                        let complete = reach(r, cs, t, &mut |x| {
                            if let Ty::Fn(_, _, row) = x {
                                labels.extend(row.row_parts().0.into_iter().map(|(l, _)| l));
                            }
                        });
                        if !complete && may_hold_fn(r, cs, t) {
                            incomplete.insert(e.label.clone());
                        }
                    }
                }
            }
            eff_edges.insert(e.label.clone(), labels);
        }
        for e in &r.effects {
            if incomplete.contains(&e.label) {
                // Review S5: the operation types could not be fully explored;
                // assume the effect may refer to itself.
                self.out.self_ref_effects.insert(e.id);
                continue;
            }
            let mut seen: HashSet<&String> = HashSet::new();
            let mut work: Vec<&String> = eff_edges[&e.label].iter().collect();
            while let Some(l) = work.pop() {
                if *l == e.label {
                    self.out.self_ref_effects.insert(e.id);
                    break;
                }
                if seen.insert(l) {
                    if let Some(next) = eff_edges.get(l) {
                        work.extend(next.iter());
                    }
                }
            }
        }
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

}

/// Bounds for [`reach`] on non-regular nesting (`T[a] = Mk(T[List[a]])`),
/// whose instantiations grow forever.
const MAX_REACH_ARG_NODES: usize = 256;
const MAX_REACH_INSTANCES: usize = 4096;

/// Visit `t` and, looking inside data types, every type its values can
/// contain: constructor fields are instantiated at the type arguments and
/// each (type, arguments) pair is expanded once (a visited set over the
/// declared types, so arbitrarily long chains are followed to the end).
/// Returns `false` when the traversal had to stop early because a nested
/// type's arguments grew without bound; callers must then assume the worst
/// (review S5: never a silent "no").
fn reach(r: &Resolved, cs: &[Scheme], t: &Ty, visit: &mut dyn FnMut(&Ty)) -> bool {
    reach_until(r, cs, t, &|_| false, visit)
}

/// [`reach`] that visits, but does not look inside (type arguments or
/// fields), each data type for which `opaque` holds.
fn reach_until(r: &Resolved, cs: &[Scheme], t: &Ty, opaque: &dyn Fn(&Ty) -> bool, visit: &mut dyn FnMut(&Ty)) -> bool {
    let mut seen: HashSet<String> = HashSet::new();
    let mut work: Vec<Ty> = vec![t.clone()];
    let mut complete = true;
    while let Some(t) = work.pop() {
        visit(&t);
        match &t {
            Ty::Con(TyCon::Adt(_), _) if opaque(&t) => {}
            Ty::Con(TyCon::Adt(tid), args) => {
                work.extend(args.iter().cloned());
                let size: usize = args.iter().map(ty_nodes).sum();
                if size > MAX_REACH_ARG_NODES || seen.len() >= MAX_REACH_INSTANCES {
                    complete = false;
                    continue;
                }
                if seen.insert(format!("{:?}{:?}", tid, args)) {
                    for c in &r.ty(*tid).ctors {
                        if let Ty::Fn(fields, _, _) = cs[c.index()].ty.instantiate(args) {
                            work.extend(fields);
                        }
                    }
                }
            }
            Ty::Con(_, a) | Ty::Tuple(a) => work.extend(a.iter().cloned()),
            Ty::Fn(p, ret, row) => {
                work.extend(p.iter().cloned());
                work.push((**ret).clone());
                work.push((**row).clone());
            }
            Ty::Record(row) => work.push((**row).clone()),
            Ty::RowExt(_, a, rest) => {
                work.extend(a.iter().cloned());
                work.push((**rest).clone());
            }
            _ => {}
        }
    }
    complete
}

/// Could a value of type `t` hold a function, judging by the declarations
/// alone (every data type it can reach, ignoring how arguments instantiate)?
fn may_hold_fn(r: &Resolved, cs: &[Scheme], t: &Ty) -> bool {
    let mut seen: HashSet<TypeId> = HashSet::new();
    let mut work: Vec<Ty> = vec![t.clone()];
    let mut found = false;
    while let Some(t) = work.pop() {
        t.walk(&mut |x| match x {
            Ty::Fn(..) => found = true,
            Ty::Con(TyCon::Adt(u), _) => {
                if seen.insert(*u) {
                    for c in &r.ty(*u).ctors {
                        if let Ty::Fn(fields, _, _) = &cs[c.index()].ty {
                            work.extend(fields.iter().cloned());
                        }
                    }
                }
            }
            _ => {}
        });
        if found {
            return true;
        }
    }
    false
}

/// Number of nodes in a type.
fn ty_nodes(t: &Ty) -> usize {
    let mut n = 0;
    t.walk(&mut |_| n += 1);
    n
}

/// Can a value of type `t` contain a value of the data type `tid`?
/// (Conservatively yes when the search could not be completed.)
fn mentions_adt(r: &Resolved, cs: &[Scheme], t: &Ty, tid: TypeId) -> bool {
    let mut found = false;
    let complete = reach(r, cs, t, &mut |x| {
        if matches!(x, Ty::Con(TyCon::Adt(u), _) if *u == tid) {
            found = true;
        }
    });
    found || !complete
}

