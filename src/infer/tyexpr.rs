//! Type-expression and row-expression lowering into [`Ty`], kind checking,
//! alias expansion, generalization and instantiation.

use std::collections::HashMap;

use crate::ast::*;
use crate::resolve::*;
use crate::span::Span;
use crate::types::*;

use super::{Infer, Mode, Origin, Wanted};

impl<'r> Infer<'r> {
    /// The kind of each of `names` as `te` uses it: row positions (`! e`,
    /// `{.. | r}`) and the row parameters of type constructors and aliases
    /// (`Work[e]`) give rows; everything else is a type.
    pub(super) fn var_kinds_of(&self, te: &TypeExpr, m: usize, names: &[String]) -> Vec<Kind> {
        fn go(r: &Resolved, te: &TypeExpr, m: usize, out: &mut Vec<(String, Kind)>) {
            match te {
                TypeExpr::Var(v, _) => out.push((v.clone(), Kind::Type)),
                TypeExpr::Named { path, args, .. } => {
                    let kinds = r.type_param_kinds(m, path);
                    for (i, a) in args.iter().enumerate() {
                        match (kinds.get(i).copied().filter(|k| k.is_row()), a) {
                            (Some(k), TypeExpr::Var(v, _)) => out.push((v.clone(), k)),
                            _ => go(r, a, m, out),
                        }
                    }
                }
                TypeExpr::Tuple(items, _) => items.iter().for_each(|a| go(r, a, m, out)),
                TypeExpr::Fn { params, ret, row, .. } => {
                    params.iter().for_each(|a| go(r, a, m, out));
                    go(r, ret, m, out);
                    if let Some(rw) = row {
                        for l in &rw.labels {
                            l.args.iter().for_each(|a| go(r, a, m, out));
                            if let Some(i) = &l.instance {
                                go(r, i, m, out);
                            }
                        }
                        if let Some(v) = &rw.rest {
                            out.push((v.clone(), Kind::EffectRow));
                        }
                    }
                }
                TypeExpr::Record { fields, rest, .. } => {
                    fields.iter().for_each(|(_, a)| go(r, a, m, out));
                    if let Some(v) = rest {
                        out.push((v.clone(), Kind::RecordRow));
                    }
                }
                TypeExpr::Infer(_) | TypeExpr::Nat(..) => {}
            }
        }
        let mut uses = Vec::new();
        go(self.r, te, m, &mut uses);
        names.iter().map(|n| uses.iter().find(|(x, _)| x == n).map(|(_, k)| *k).unwrap_or(Kind::Type)).collect()
    }

    /// The subject of a bound `Tr[T]` in a signature, checked against the
    /// trait's declared parameter kind (`OneShot[e]` takes an effect row,
    /// `Send[a]` a type): `OneShot[Int]` or a row variable given to a
    /// type-kinded trait is `E_KIND_MISMATCH`.
    pub(super) fn bound_subject(&mut self, tr: TraitId, te: &TypeExpr, m: usize, scope: &mut HashMap<String, Ty>, mode: Mode) -> Ty {
        let ti = self.r.trait_(tr);
        let want = ti.param_kinds.first().copied().unwrap_or(Kind::Type);
        let tname = ti.name.clone();
        match te {
            TypeExpr::Var(v, span) => {
                let have = match scope.get(v) {
                    Some(Ty::Var(x)) => Some(self.s.var_kind(*x)),
                    Some(Ty::Rigid(x)) => Some(self.s.rigid_kind(*x)),
                    _ => None,
                };
                if let Some(k) = have.filter(|k| *k != want) {
                    let msg = format!("`{}` takes {}, but `{}` is {} in this signature.", tname, want.describe(), v, k.describe());
                    self.error_in(m, "E_KIND_MISMATCH", *span, msg).hint = Some(format!("Constrain a variable of the right kind with `{}`.", tname));
                    return Ty::Error;
                }
                self.tyvar(v, scope, mode, want, *span)
            }
            other if want.is_row() => {
                let msg = format!("`{}` takes {}, but `{}` is a type.", tname, want.describe(), crate::fmt::type_to_string(other));
                self.error_in(m, "E_KIND_MISMATCH", other.span(), msg).hint = Some(format!("Write `{}[e]` for a row variable `e` of the signature.", tname));
                Ty::Error
            }
            other => self.texpr_in(other, m, scope, mode),
        }
    }

    pub(super) fn texpr(&mut self, te: &TypeExpr) -> Ty {
        let mut scope = std::mem::take(&mut self.tvs);
        let t = self.texpr_in(te, self.module, &mut scope, Mode::Flex);
        self.tvs = scope;
        t
    }

    pub(super) fn texpr_in(&mut self, te: &TypeExpr, m: usize, scope: &mut HashMap<String, Ty>, mode: Mode) -> Ty {
        self.texpr_depth(te, m, scope, mode, 0)
    }

    fn tyvar(&mut self, name: &str, scope: &mut HashMap<String, Ty>, mode: Mode, kind: Kind, span: Span) -> Ty {
        if let Some(t) = scope.get(name) {
            // A14: one name may not be both a type and a row variable.
            let have = match t {
                Ty::Var(v) => Some(self.s.var_kind(*v)),
                Ty::Rigid(v) => Some(self.s.rigid_kind(*v)),
                _ => None,
            };
            if mode != Mode::Fixed && have.is_some_and(|k| k != kind) {
                let (was, now) = (have.unwrap().describe(), kind.describe());
                self.error("E_KIND_MISMATCH", span, format!("`{}` is used as {} here, but it is {} elsewhere in this signature.", name, now, was)).hint =
                    Some("Use different names for type variables and row variables (for example `a` for a type and `e` for effects).".into());
                return Ty::Error;
            }
            return t.clone();
        }
        if mode == Mode::Flex && self.strict_tvs {
            // A local annotation may only mention the definition's own type
            // variables; `_` asks for an inferred type.
            let msg = format!("The type variable `{}` is not bound here: local annotations can only use the type variables of the enclosing signature.", name);
            self.error("E_UNBOUND_TYPE_VAR", span, msg).hint = Some(format!("Write `_` to let the checker infer this type, or add `{}` to the function's signature.", name));
            return Ty::Error;
        }
        let t = match mode {
            Mode::Flex => self.s.fresh(kind),
            Mode::Rigid => self.s.fresh_rigid(name, kind),
            Mode::Fixed => Ty::Error,
        };
        scope.insert(name.to_string(), t.clone());
        t
    }

    /// A local annotation (`let x: T`, lambda parameters, `e : T`).
    pub(super) fn texpr_local(&mut self, te: &TypeExpr) -> Ty {
        let prev = std::mem::replace(&mut self.strict_tvs, true);
        let t = self.texpr(te);
        self.strict_tvs = prev;
        t
    }

    fn texpr_depth(&mut self, te: &TypeExpr, m: usize, scope: &mut HashMap<String, Ty>, mode: Mode, depth: usize) -> Ty {
        if depth > 64 {
            // Alias cycles are rejected by the resolver, so only a genuinely
            // enormous type gets here; never let it become a silent wildcard.
            self.error("E_TYPE_TOO_DEEP", te.span(), "This type is nested more than 64 levels deep (counting alias expansions).");
            return Ty::Error;
        }
        match te {
            TypeExpr::Var(v, span) => self.tyvar(v, scope, mode, Kind::Type, *span),
            // `_`: a type left for inference.
            TypeExpr::Infer(span) => match mode {
                Mode::Flex | Mode::Rigid => self.s.fresh_ty(),
                Mode::Fixed => {
                    self.error_in(m, "E_INFER_IN_DECLARATION", *span, "`_` (an inferred type) can't appear in a type declaration.").hint = Some("Write the type out.".into());
                    Ty::Error
                }
            },
            TypeExpr::Tuple(items, _) => {
                if items.is_empty() {
                    Ty::unit()
                } else {
                    Ty::Tuple(items.iter().map(|i| self.texpr_depth(i, m, scope, mode, depth + 1)).collect())
                }
            }
            TypeExpr::Fn { params, ret, row, is_total, .. } => {
                let p = params.iter().map(|i| self.texpr_depth(i, m, scope, mode, depth + 1)).collect();
                let r = self.texpr_depth(ret, m, scope, mode, depth + 1);
                // Hidden `Diverge` (PLAN_V1 §1.3): an unmarked function type
                // with no row, `(a) -> b`, may diverge (`! {Diverge}`); a
                // written row (`! e`, `! {FS}`) is preserved exactly and
                // `total (a) -> b` is `! {}`.
                let row_written = row.is_some();
                let row = match row {
                    Some(rw) => self.row_in(rw, m, scope, mode),
                    None => Ty::RowEmpty,
                };
                let row = if *is_total || row_written { row } else { Ty::RowExt(DIVERGE.into(), vec![], Box::new(row)) };
                Ty::Fn(p, Box::new(r), Box::new(row))
            }
            TypeExpr::Record { fields, rest, span } => {
                let tail = match rest {
                    Some(v) => self.tyvar(v, scope, mode, Kind::RecordRow, *span),
                    None => Ty::RowEmpty,
                };
                let labels: Vec<(String, Vec<Ty>)> = fields.iter().map(|(n, t)| (field_label(n), vec![self.texpr_depth(t, m, scope, mode, depth + 1)])).collect();
                Ty::Record(Box::new(Ty::row(labels, tail)))
            }
            // v0.8: an integer is only a type as the size of `Fin[n]`.
            TypeExpr::Nat(n, span) => {
                let msg = format!("An integer in a type is only allowed as the size of an index set: write `Fin[{}]`.", n);
                self.error_in(m, "E_INDEX_SET_LITERAL", *span, msg).hint = Some(format!("`Fin[{}]` is the index set {{0, ..., {}}}; a tensor shape is an index set or a tuple of them, such as `(Fin[2], Fin[3])`.", n, n.saturating_sub(1)));
                Ty::Error
            }
            TypeExpr::Named { path, args: arg_exprs, span } if matches!(self.r.lookup_type(m, path), Some(TypeRef::Type(t)) if self.r.ty(t).builtin == Some(crate::resolve::BuiltinType::Fin)) => {
                match arg_exprs.as_slice() {
                    [TypeExpr::Nat(n, _)] => Ty::Con(TyCon::Fin(*n), vec![]),
                    _ => {
                        let msg = "`Fin` takes one literal size, as in `Fin[4]` (sizes are not computed: there is no type-level arithmetic).".to_string();
                        self.error_in(m, "E_INDEX_SET_LITERAL", *span, msg).hint = Some("For a size known only at run time, open the tensor with `with x <- tensor::sized(xs)`.".into());
                        Ty::Error
                    }
                }
            }
            TypeExpr::Named { path, args: arg_exprs, span } => {
                // Review S11 / audit H5: a parameter declared (or inferred) as
                // an effect/record row (an alias's, or a type's such as `e` in
                // `type Work[e] = Work(() -> Unit ! e)`) takes a row
                // variable, not a type.
                let (row_params, decl_name, decl_params): (Vec<Kind>, String, Vec<String>) = match self.r.lookup_type(m, path) {
                    Some(TypeRef::Alias(a)) => {
                        let al = &self.r.aliases[a.index()];
                        (al.param_kinds.clone(), al.name.clone(), al.params.clone())
                    }
                    Some(TypeRef::Type(t)) => {
                        let ti = self.r.ty(t);
                        (ti.param_kinds.clone(), ti.name.clone(), ti.params.clone())
                    }
                    None => (vec![], String::new(), vec![]),
                };
                let mut args: Vec<Ty> = Vec::with_capacity(arg_exprs.len());
                for (i, a) in arg_exprs.iter().enumerate() {
                    if let Some(rk) = row_params.get(i).copied().filter(|k| k.is_row()) {
                        match a {
                            TypeExpr::Var(v, vspan) => args.push(self.tyvar(v, scope, mode, rk, *vspan)),
                            TypeExpr::Infer(_) if mode != Mode::Fixed => args.push(self.s.fresh(rk)),
                            other => {
                                let msg = format!(
                                    "The parameter `{}` of `{}` is {}, but `{}` is a type.",
                                    decl_params.get(i).map(|x| x.as_str()).unwrap_or("?"),
                                    decl_name,
                                    rk.describe(),
                                    crate::fmt::type_to_string(other)
                                );
                                self.error_in(m, "E_KIND_MISMATCH", other.span(), msg).hint = Some("Pass a row variable (such as `e`) for this parameter.".into());
                                args.push(Ty::Error);
                            }
                        }
                    } else {
                        args.push(self.texpr_depth(a, m, scope, mode, depth + 1));
                    }
                }
                match self.r.lookup_type(m, path) {
                    Some(TypeRef::Type(tid)) => {
                        let ti = self.r.ty(tid);
                        if ti.params.len() != args.len() {
                            // Review S1: always an error, at any depth and in
                            // declarations (aliases, fields, signatures) too;
                            // never a silent wildcard.
                            let msg = format!("`{}` takes {} type argument(s), but I see {}.", ti.name, ti.params.len(), args.len());
                            self.error_in(m, "E_TYPE_ARITY", *span, msg);
                            return Ty::Error;
                        }
                        let con = ti.builtin.map(|b| b.tycon()).unwrap_or(TyCon::Adt(tid));
                        // rc2 (Astra H3): a shape is a flat tuple of index
                        // sets; a nested product has no axis order.
                        if con == TyCon::Tensor {
                            if let Some(Ty::Tuple(items)) = args.get(1) {
                                if items.iter().any(|x| matches!(x, Ty::Tuple(_))) {
                                    let msg = "A tensor shape is an index set or a flat tuple of them, such as `(Fin[2], Fin[3], Fin[4])`; a tuple inside the shape is not an axis.".to_string();
                                    self.error_in(m, "E_NESTED_INDEX_SET", *span, msg).hint = Some("Flatten the shape: `((Fin[2], Fin[3]), Fin[4])` is `(Fin[2], Fin[3], Fin[4])`.".into());
                                    return Ty::Error;
                                }
                            }
                        }
                        Ty::Con(con, args)
                    }
                    Some(TypeRef::Alias(a)) => {
                        if self.r.cyclic_aliases.contains(&a) {
                            // Already reported as E_CYCLIC_ALIAS.
                            return Ty::Error;
                        }
                        let al = &self.r.aliases[a.index()];
                        if al.params.len() != args.len() {
                            let msg = format!("`{}` takes {} type argument(s), but I see {}.", al.name, al.params.len(), args.len());
                            self.error_in(m, "E_TYPE_ARITY", *span, msg);
                            return Ty::Error;
                        }
                        let mut inner: HashMap<String, Ty> = al.params.iter().cloned().zip(args).collect();
                        let body = al.ty.clone();
                        let am = al.module;
                        self.texpr_depth(&body, am, &mut inner, Mode::Fixed, depth + 1)
                    }
                    // An associated type inside its trait (`Item`).
                    None if path.qual.is_empty() && args.is_empty() && scope.contains_key(&path.name) => scope[&path.name].clone(),
                    // A projection `c::Item` on a type variable.
                    None if path.qual.len() == 1 && args.is_empty() && scope.contains_key(&path.qual[0]) => {
                        let subj = scope[&path.qual[0]].clone();
                        self.projection(&subj, &path.name, *span)
                    }
                    None => Ty::Error,
                }
            }
        }
    }

    pub(super) fn row_in(&mut self, rw: &RowExpr, m: usize, scope: &mut HashMap<String, Ty>, mode: Mode) -> Ty {
        self.row_in_depth(rw, m, scope, mode, 0)
    }

    fn row_in_depth(&mut self, rw: &RowExpr, m: usize, scope: &mut HashMap<String, Ty>, mode: Mode, depth: usize) -> Ty {
        let mut tail = match &rw.rest {
            Some(v) => self.tyvar(v, scope, mode, Kind::EffectRow, rw.span),
            None => Ty::RowEmpty,
        };
        let mut labels = Vec::new();
        for l in &rw.labels {
            if let Some(e) = self.r.lookup_effect(m, &l.name) {
                let mut args: Vec<Ty> = l.args.iter().map(|a| self.texpr_in(a, m, scope, mode)).collect();
                let ei = self.r.effect(e);
                if args.len() != ei.params.len() {
                    // Review S12: `effect E[a]` must be written `E[T]` in rows.
                    let msg = format!("The effect `{}` takes {} type argument(s), but I see {}.", ei.name, ei.params.len(), args.len());
                    self.error_in(m, "E_TYPE_ARITY", l.span, msg);
                    continue;
                }
                let label = match &l.instance {
                    // `E@s`: the instance is the last argument.
                    Some(inst) => {
                        args.push(self.texpr_in(inst, m, scope, mode));
                        instanced_label(&ei.label)
                    }
                    None => ei.label.clone(),
                };
                labels.push((label, args));
            } else if let Some(a) = self.r.lookup_row_alias(m, &l.name) {
                // Row alias: splice its labels (and tail) in.
                if self.r.cyclic_row_aliases.contains(&a) || l.instance.is_some() || depth > 32 {
                    continue;
                }
                let info = self.r.row_alias(a).clone();
                if info.params.len() != l.args.len() {
                    let msg = format!("The row alias `{}` takes {} argument(s), but I see {}.", info.name, info.params.len(), l.args.len());
                    self.error_in(m, "E_TYPE_ARITY", l.span, msg);
                    continue;
                }
                let mut uses = Vec::new();
                row_var_uses(&info.row, &mut uses);
                for lab in &info.row.labels {
                    lab.args.iter().for_each(|t| type_var_uses(t, &mut uses));
                }
                let kinds = param_kinds_from(&info.params, &uses);
                let mut inner: HashMap<String, Ty> = HashMap::new();
                for ((p, k), a) in info.params.iter().zip(kinds).zip(&l.args) {
                    let t = match (k.is_row(), a) {
                        (true, TypeExpr::Var(v, vspan)) => self.tyvar(v, scope, mode, Kind::EffectRow, *vspan),
                        (true, other) => {
                            let msg = format!("The parameter `{}` of `{}` is an effect row, but `{}` is a type.", p, info.name, crate::fmt::type_to_string(other));
                            self.error_in(m, "E_KIND_MISMATCH", other.span(), msg);
                            Ty::Error
                        }
                        (false, a) => self.texpr_in(a, m, scope, mode),
                    };
                    inner.insert(p.clone(), t);
                }
                let expanded = self.row_in_depth(&info.row, info.module, &mut inner, Mode::Fixed, depth + 1);
                let (ls, t) = expanded.row_parts();
                labels.extend(ls);
                match (&tail, t) {
                    (_, Ty::RowEmpty) => {}
                    (Ty::RowEmpty, t) => tail = t,
                    (_, t) => {
                        if self.s.unify(&tail, &t).is_err() {
                            let msg = format!("The row alias `{}` brings its own row tail, which conflicts with this row's tail.", info.name);
                            self.error_in(m, "E_KIND_MISMATCH", l.span, msg);
                        }
                    }
                }
            }
        }
        Ty::row(labels, tail)
    }


    pub(super) fn instantiate_scheme_plain(&mut self, sc: &Scheme) -> Ty {
        let args: Vec<Ty> = sc.kinds.iter().map(|k| self.s.fresh(*k)).collect();
        sc.ty.instantiate(&args)
    }


    pub(super) fn instantiate(&mut self, sc: &Scheme, span: Span, origin: &str, open: bool) -> Ty {
        self.instantiate_with_args(sc, span, origin, open).0
    }

    pub(super) fn instantiate_with_args(&mut self, sc: &Scheme, span: Span, origin: &str, open: bool) -> (Ty, Vec<Ty>) {
        let args: Vec<Ty> = sc.kinds.iter().map(|k| self.s.fresh(*k)).collect();
        for (tr, t) in &sc.bounds {
            self.wanted.push(Wanted { tr: *tr, ty: t.instantiate(&args), span, source: self.source, origin: Origin::Use(origin.to_string()) });
        }
        for p in &sc.preds {
            self.pending_preds.push((p.map(&mut |t| t.instantiate(&args)), span, self.source));
        }
        let ty = sc.ty.instantiate(&args);
        (if open { self.open_row(ty) } else { ty }, args)
    }

    /// Open-at-use: a function checked at a closed row `{L}` can be called
    /// anywhere `{L | e}` is available.
    pub(super) fn open_row(&mut self, ty: Ty) -> Ty {
        match ty {
            Ty::Fn(p, r, row) => {
                let (labels, tail) = row.row_parts();
                if tail == Ty::RowEmpty {
                    let fresh = self.s.fresh_erow();
                    Ty::Fn(p, r, Box::new(Ty::row(labels, fresh)))
                } else {
                    Ty::Fn(p, r, row)
                }
            }
            other => other,
        }
    }


    pub(super) fn generalize_rigid(&self, ty: &Ty, bounds: &[(TraitId, Ty)], rigid: &[Ty]) -> Scheme {
        let map = |t: &Ty| -> Option<Ty> {
            if let Ty::Rigid(_) = t {
                rigid.iter().position(|x| x == t).map(|i| Ty::Gen(i as u32))
            } else {
                None
            }
        };
        let kinds = rigid
            .iter()
            .map(|t| match t {
                Ty::Rigid(v) => self.s.rigid_kind(*v),
                _ => Kind::Type,
            })
            .collect();
        let names = rigid
            .iter()
            .map(|t| match t {
                Ty::Rigid(v) => self.s.rigid_name(*v).to_string(),
                _ => "t".into(),
            })
            .collect();
        Scheme { kinds, names, bounds: bounds.iter().map(|(t, b)| (*t, b.map_vars(&mut map.clone()))).collect(), preds: vec![], ty: ty.map_vars(&mut map.clone()) }
    }

}

/// `t` with the rigid variables `rigid` replaced by `Gen(i)`.
pub(super) fn gen_rigid(t: &Ty, rigid: &[Ty]) -> Ty {
    t.map_vars(&mut |x| match x {
        Ty::Rigid(_) => rigid.iter().position(|r| r == x).map(|i| Ty::Gen(i as u32)),
        _ => None,
    })
}

