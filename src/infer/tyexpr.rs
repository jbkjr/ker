//! Type-expression and row-expression lowering into [`Ty`], kind checking,
//! alias expansion, generalization and instantiation.

use std::collections::HashMap;

use crate::ast::*;
use crate::resolve::*;
use crate::span::Span;
use crate::types::*;

use super::{Infer, Mode, Origin, Role, Wanted};

/// What expanding one written type may still cost. Once it is cut off
/// (`stopped`), every level returns `Ty::Error`; a type nested too deeply
/// is reported once, at the written type the expansion started from.
struct TypeBudget {
    nodes: usize,
    stopped: bool,
    too_deep: Option<&'static str>,
}

const TOO_DEEP: &str = "This type is nested more than 64 levels deep (counting alias expansions).";

impl TypeBudget {
    fn new() -> Self {
        Self { nodes: MAX_TYPE_NODES, stopped: false, too_deep: None }
    }

    fn cut_too_deep(&mut self, msg: &'static str) -> Ty {
        self.stopped = true;
        self.too_deep = Some(msg);
        Ty::Error
    }

    fn take(&mut self, n: usize) -> bool {
        if self.nodes < n {
            self.nodes = 0;
            false
        } else {
            self.nodes -= n;
            true
        }
    }

    /// Charge the size of an already-built `Ty` before cloning it during alias
    /// substitution, so generic alias DAGs (`D[D[...]]`) cannot grow
    /// exponentially in O(depth) AST steps.
    fn charge_ty(&mut self, t: &Ty) -> bool {
        fn go(t: &Ty, b: &mut TypeBudget, depth: usize) -> bool {
            if depth > MAX_TYPE_DEPTH || !b.take(1) {
                return false;
            }
            match t {
                Ty::Con(_, a) | Ty::Tuple(a) => a.iter().all(|x| go(x, b, depth + 1)),
                Ty::Fn(p, r, e) => p.iter().all(|x| go(x, b, depth + 1)) && go(r, b, depth + 1) && go(e, b, depth + 1),
                Ty::Record(r) => go(r, b, depth + 1),
                Ty::RowExt(_, a, r) => a.iter().all(|x| go(x, b, depth + 1)) && go(r, b, depth + 1),
                _ => true,
            }
        }
        go(t, self, 1)
    }
}

impl<'r> Infer<'r> {
    /// Pre-bind the type and row variables declared across a function
    /// signature (params, return type, effect row, and `where` bounds) before
    /// lowering them, so an associated-type projection like `c::Item` can
    /// appear before `c: c`. Each variable gets the kind of its first use,
    /// preserving kind-clash detection when lowered.
    pub(super) fn prebind_sig_vars(&mut self, f: &FnDecl, m: usize, scope: &mut HashMap<String, Ty>, mode: Mode) {
        let r = self.r;
        let mut uses = Vec::new();
        for t in f.params.iter().filter_map(|p| p.ty.as_ref()) {
            var_uses(r, t, m, &mut uses);
        }
        if let Some(t) = &f.ret {
            var_uses(r, t, m, &mut uses);
            if let Some(rw) = &f.row {
                row_uses(r, rw, m, &mut uses);
            }
        }
        for b in &f.bounds {
            match &b.ty {
                TypeExpr::Var(v, _) => {
                    let want = r.lookup_trait(m, &b.trait_name).and_then(|tr| r.trait_(tr).param_kinds.first().copied()).unwrap_or(Kind::Type);
                    uses.push((v.clone(), want));
                }
                other => var_uses(r, other, m, &mut uses),
            }
            for (_, te, _) in &b.assoc_eqs {
                var_uses(r, te, m, &mut uses);
            }
        }
        for (v, kind) in uses {
            if scope.contains_key(&v) {
                continue;
            }
            let t = match mode {
                Mode::Flex => self.s.fresh(kind),
                Mode::Rigid => self.s.fresh_rigid(&v, kind),
                Mode::Fixed => return,
            };
            scope.insert(v, t);
        }
    }

    /// The kind of each of `names` as `te` first uses it ([`var_uses`]).
    pub(super) fn var_kinds_of(&self, te: &TypeExpr, m: usize, names: &[String]) -> Vec<Kind> {
        let mut uses = Vec::new();
        var_uses(self.r, te, m, &mut uses);
        names.iter().map(|n| uses.iter().find(|(x, _)| x == n).map(|(_, k)| *k).unwrap_or(Kind::Type)).collect()
    }

    /// What the written bound `b` of trait `tr` on `subject` asks: a trait
    /// bound, or the predicate of a built-in predicate trait (`OneShot`,
    /// `ThreadSafe`, `Send`, `Data`), and its associated-type equations
    /// (`Iterable[c, Item = Int]`) as predicates, each with its span.
    pub(super) fn split_bound(&mut self, tr: TraitId, subject: Ty, b: &Bound, m: usize, scope: &mut HashMap<String, Ty>, mode: Mode) -> (Option<(TraitId, Ty)>, Vec<(Pred, Span)>) {
        let mut preds = Vec::new();
        for (n, te, sp) in &b.assoc_eqs {
            let et = self.texpr_in(te, m, scope, mode);
            if let Some(owner) = self.trait_assoc.get(&tr).and_then(|v| v.iter().find(|(x, _)| x == n).map(|(_, o)| *o)) {
                preds.push((Pred::AssocEq(owner, subject.clone(), n.clone(), et), *sp));
            }
        }
        match self.r.trait_(tr).builtin_pred {
            Some(bp) => {
                preds.push((super::builtin_pred(bp, subject), b.span));
                (None, preds)
            }
            None => (Some((tr, subject)), preds),
        }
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
                // A structural trait, `Send` or `Data` over the rest of a
                // record (`where Eq[r]` for `{x: Int | r}`) asks it of
                // every field in `r`.
                let per_field = have == Some(Kind::RecordRow) && want == Kind::Type && (ti.structural || matches!(ti.builtin_pred, Some(BuiltinPred::Send | BuiltinPred::Data)));
                if per_field {
                    return self.tyvar(v, scope, mode, Kind::RecordRow, *span);
                }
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
        let mut budget = TypeBudget::new();
        let t = self.texpr_budget(te, m, scope, mode, 0, &mut budget);
        self.report_too_deep(m, te.span(), &budget);
        t
    }

    fn report_too_deep(&mut self, m: usize, span: Span, budget: &TypeBudget) {
        if let Some(msg) = budget.too_deep {
            self.error_in(m, "E_TYPE_TOO_DEEP", span, msg);
        }
    }

    /// Check an alias body once in `collect_tables`; returns its type and
    /// whether it stayed within the type-size budget.
    pub(super) fn check_alias_body(&mut self, te: &TypeExpr, m: usize, scope: &mut HashMap<String, Ty>) -> (Ty, bool) {
        let mut budget = TypeBudget::new();
        let t = self.texpr_budget(te, m, scope, Mode::Fixed, 0, &mut budget);
        self.report_too_deep(m, te.span(), &budget);
        (t, !budget.stopped)
    }

    fn report_type_budget_exceeded(&mut self, m: usize, span: Span, budget: &mut TypeBudget) -> Ty {
        budget.nodes = 0;
        if !budget.stopped {
            budget.stopped = true;
            let msg = format!(
                "This type grows beyond {} nodes (or {} levels of nesting) when aliases are expanded, so I stopped computing it.",
                MAX_TYPE_NODES, MAX_TYPE_DEPTH
            );
            self.error_in(m, "E_TYPE_TOO_LARGE", span, msg).hint =
                Some("Simplify or flatten the nested type/row aliases so expanded types stay small.".into());
        }
        Ty::Error
    }

    fn tyvar(&mut self, name: &str, scope: &mut HashMap<String, Ty>, mode: Mode, kind: Kind, span: Span) -> Ty {
        let mut budget = TypeBudget::new();
        self.tyvar_budget(name, self.module, scope, mode, kind, span, &mut budget)
    }

    /// An argument `a` to the parameter `param` of the declaration `owner`
    /// (a data type, an alias, an effect or a row alias), of kind `kind`.
    /// A row parameter takes a row variable, or `_` where types are
    /// inferred; any other parameter takes a type.
    #[allow(clippy::too_many_arguments)]
    fn decl_arg(&mut self, kind: Option<Kind>, owner: &str, param: Option<&String>, a: &TypeExpr, m: usize, scope: &mut HashMap<String, Ty>, mode: Mode, depth: usize, budget: &mut TypeBudget) -> Ty {
        let Some(rk) = kind.filter(|k| k.is_row()) else { return self.texpr_budget(a, m, scope, mode, depth + 1, budget) };
        match a {
            TypeExpr::Var(v, vspan) => self.tyvar_budget(v, m, scope, mode, rk, *vspan, budget),
            TypeExpr::Infer(_) if mode != Mode::Fixed => self.s.fresh(rk),
            other => {
                let msg = format!("The parameter `{}` of `{}` is {}, but `{}` is a type.", param.map(|x| x.as_str()).unwrap_or("?"), owner, rk.describe(), crate::fmt::type_to_string(other));
                self.error_in(m, "E_KIND_MISMATCH", other.span(), msg).hint = Some("Pass a row variable (such as `e`) for this parameter.".into());
                Ty::Error
            }
        }
    }

    fn tyvar_budget(&mut self, name: &str, m: usize, scope: &mut HashMap<String, Ty>, mode: Mode, kind: Kind, span: Span, budget: &mut TypeBudget) -> Ty {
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
            if (mode == Mode::Fixed || !matches!(t, Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) | Ty::Error)) && !budget.charge_ty(t) {
                return self.report_type_budget_exceeded(m, span, budget);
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

    fn texpr_budget(&mut self, te: &TypeExpr, m: usize, scope: &mut HashMap<String, Ty>, mode: Mode, depth: usize, budget: &mut TypeBudget) -> Ty {
        if budget.stopped || !budget.take(1) {
            return self.report_type_budget_exceeded(m, te.span(), budget);
        }
        if depth > 64 {
            // Alias cycles are rejected by the resolver, so only a genuinely
            // enormous type gets here; never let it become a silent wildcard.
            return budget.cut_too_deep(TOO_DEEP);
        }
        match te {
            TypeExpr::Var(v, span) => self.tyvar_budget(v, m, scope, mode, Kind::Type, *span, budget),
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
                    let mut out = Vec::with_capacity(items.len());
                    for i in items {
                        out.push(self.texpr_budget(i, m, scope, mode, depth + 1, budget));
                        if budget.stopped {
                            return Ty::Error;
                        }
                    }
                    Ty::Tuple(out)
                }
            }
            TypeExpr::Fn { params, ret, row, is_total, .. } => {
                let mut p = Vec::with_capacity(params.len());
                for i in params {
                    p.push(self.texpr_budget(i, m, scope, mode, depth + 1, budget));
                    if budget.stopped {
                        return Ty::Error;
                    }
                }
                let r = self.texpr_budget(ret, m, scope, mode, depth + 1, budget);
                if budget.stopped {
                    return Ty::Error;
                }
                // Hidden `Diverge` (PLAN_V1 §1.3): an unmarked function type
                // with no row, `(a) -> b`, may diverge (`! {Diverge}`); a
                // written row (`! e`, `! {FS}`) is preserved exactly and
                // `total (a) -> b` is `! {}`.
                let written = row.as_ref();
                let row = match written {
                    Some(rw) => self.row_in_budget(rw, m, scope, mode, depth + 1, 0, budget),
                    None => Ty::RowEmpty,
                };
                if budget.stopped {
                    return Ty::Error;
                }
                if let (true, Some(rw)) = (*is_total, written) {
                    self.check_total_effects(m, &row, rw.span);
                }
                let row = if *is_total || written.is_some() { row } else { Ty::RowExt(DIVERGE.into(), vec![], Box::new(row)) };
                Ty::Fn(p, Box::new(r), Box::new(row))
            }
            TypeExpr::Record { fields, rest, span } => {
                if fields.len() > MAX_TYPE_DEPTH || !budget.take(fields.len()) {
                    return self.report_type_budget_exceeded(m, *span, budget);
                }
                let tail = match rest {
                    Some(v) => self.tyvar_budget(v, m, scope, mode, Kind::RecordRow, *span, budget),
                    None => Ty::RowEmpty,
                };
                if budget.stopped {
                    return Ty::Error;
                }
                let mut labels = Vec::with_capacity(fields.len());
                for (n, t) in fields {
                    let ft = self.texpr_budget(t, m, scope, mode, depth + 1, budget);
                    if budget.stopped {
                        return Ty::Error;
                    }
                    labels.push((field_label(n), vec![ft]));
                }
                Ty::Record(Box::new(Ty::row(labels, tail)))
            }
            // v0.8: an integer is only a type as the size of `Fin[n]`.
            TypeExpr::Nat(n, span) => {
                let msg = format!("An integer in a type is only allowed as the size of an index set: write `Fin[{}]`.", n);
                self.error_in(m, "E_INDEX_SET_LITERAL", *span, msg).hint = Some(format!("`Fin[{}]` is the index set {{0, ..., {}}}; a tensor shape is an index set or a tuple of them, such as `(Fin[2], Fin[3])`.", n, n.saturating_sub(1)));
                Ty::Error
            }
            // An associated type inside its trait (`Item`, `Error`, `Cursor`, ...):
            // takes precedence over prelude or module-level types of the same name.
            TypeExpr::Named { path, args: arg_exprs, span } if path.qual.is_empty() && arg_exprs.is_empty() && scope.contains_key(&path.name) => {
                let t = &scope[&path.name];
                if (mode == Mode::Fixed || !matches!(t, Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) | Ty::Error)) && !budget.charge_ty(t) {
                    return self.report_type_budget_exceeded(m, *span, budget);
                }
                t.clone()
            }
            // A projection `c::Item` on a type variable: the variable is
            // nearer than a module named like it.
            TypeExpr::Named { path, args: arg_exprs, span } if path.qual.len() == 1 && arg_exprs.is_empty() && scope.contains_key(&path.qual[0]) => {
                let subj = scope[&path.qual[0]].clone();
                // In a trait's own signatures its associated types are in
                // scope by name.
                if subj == Ty::Gen(0) && scope.contains_key(&path.name) {
                    let (c, name) = (&path.qual[0], &path.name);
                    let msg = format!("Inside the trait, the associated type is written `{name}`, not `{c}::{name}`: the whole trait is about one type `{c}`, so its name alone says which type is meant.");
                    self.error_in(m, "E_UNSUPPORTED", *span, msg).hint = Some(format!("Write `{name}`."));
                    return Ty::Error;
                }
                self.projection(&path.qual[0], &subj, &path.name, m, *span)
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
                    let t = self.decl_arg(row_params.get(i).copied(), &decl_name, decl_params.get(i), a, m, scope, mode, depth, budget);
                    args.push(t);
                    if budget.stopped {
                        return Ty::Error;
                    }
                }
                let found = self.r.lookup_type(m, path);
                if let Some(t) = found {
                    self.record_type_ref(m, path.span, t);
                }
                match found {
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
                        // rc2 (Astra H3): a
                        // shape is `()`, a single-axis index set, or a flat
                        // tuple of single-axis index sets.
                        let is_dev_tensor = matches!(con, TyCon::Adt(tid) if self.r.modules[self.r.ty(tid).module].is_std() && self.r.ty(tid).name == "DeviceTensor");
                        if con == TyCon::Tensor || is_dev_tensor {
                            if let Some(shape) = args.get(1) {
                                let z = self.s.zonk(shape);
                                if let Some((code, msg, hint)) = crate::tensor::lang::invalid_tensor_shape(self.r, &z) {
                                    self.error_in(m, code, *span, msg).hint = hint;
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
                        if self.too_large_aliases.contains(&a) {
                            // Already reported: whatever contains it is too
                            // large too, and says nothing more.
                            budget.stopped = true;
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
                        self.texpr_budget(&body, al.module, &mut inner, Mode::Fixed, depth + 1, budget)
                    }
                    // Resolver defers lowercase single-qualifier paths (`z::W`) to
                    // the type checker as potential projections; if `z` is not a
                    // bound type variable in scope, reject it here rather than
                    // returning a silent `Ty::Error` wildcard.
                    None if self.r.is_projection_syntax(m, path, args.is_empty()) => {
                        let (msg, hint) = match self.r.pkg_private_reason(m, path) {
                            Some(hidden) => (hidden, None),
                            None if self.r.scopes[m].modules.contains_key(&path.qual[0]) => (format!("I can't find a type named `{}`.", path.to_text()), None),
                            None => {
                                let msg = format!("I can't find a type named `{}` (`{}` is not a module or a type variable in scope).", path.to_text(), path.qual[0]);
                                (msg, self.projection_head_hint(&path.qual[0], &path.name))
                            }
                        };
                        self.error_in(m, "E_UNKNOWN_TYPE", *span, msg).hint = hint;
                        Ty::Error
                    }
                    None => Ty::Error,
                }
            }
        }
    }

    pub(super) fn row_in(&mut self, rw: &RowExpr, m: usize, scope: &mut HashMap<String, Ty>, mode: Mode) -> Ty {
        let mut budget = TypeBudget::new();
        let t = self.row_in_budget(rw, m, scope, mode, 0, 0, &mut budget);
        self.report_too_deep(m, rw.span, &budget);
        t
    }

    #[allow(clippy::too_many_arguments)]
    fn row_in_budget(&mut self, rw: &RowExpr, m: usize, scope: &mut HashMap<String, Ty>, mode: Mode, depth: usize, row_depth: usize, budget: &mut TypeBudget) -> Ty {
        if budget.stopped || !budget.take(1) {
            return self.report_type_budget_exceeded(m, rw.span, budget);
        }
        if depth > 64 {
            return budget.cut_too_deep(TOO_DEEP);
        }
        let mut tail = match &rw.rest {
            Some(v) => self.tyvar_budget(v, m, scope, mode, Kind::EffectRow, rw.span, budget),
            None => Ty::RowEmpty,
        };
        if budget.stopped {
            return Ty::Error;
        }
        let mut labels = Vec::new();
        for l in &rw.labels {
            if budget.stopped {
                return Ty::Error;
            }
            if let Some(e) = self.r.lookup_effect(m, &l.name) {
                let ei = self.r.effect(e);
                let (kinds, name, params) = (ei.param_kinds.clone(), ei.name.clone(), ei.params.clone());
                let mut args: Vec<Ty> = Vec::with_capacity(l.args.len());
                for (i, a) in l.args.iter().enumerate() {
                    let t = self.decl_arg(kinds.get(i).copied(), &name, params.get(i), a, m, scope, mode, depth, budget);
                    args.push(t);
                    if budget.stopped {
                        return Ty::Error;
                    }
                }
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
                        let it = self.texpr_budget(inst, m, scope, mode, depth + 1, budget);
                        if budget.stopped {
                            return Ty::Error;
                        }
                        args.push(it);
                        instanced_label(&ei.label)
                    }
                    None => ei.label.clone(),
                };
                if labels.len() >= MAX_TYPE_DEPTH || !budget.take(1) {
                    return self.report_type_budget_exceeded(m, l.span, budget);
                }
                labels.push((label, args));
            } else if let Some(a) = self.r.lookup_row_alias(m, &l.name) {
                // Row alias: splice its labels (and tail) in.
                if self.r.cyclic_row_aliases.contains(&a) || l.instance.is_some() {
                    continue;
                }
                if self.too_large_row_aliases.contains(&a) {
                    budget.stopped = true;
                    return Ty::Error;
                }
                if row_depth > 32 {
                    return budget.cut_too_deep("This effect row is nested more than 32 alias levels deep.");
                }
                let info = self.r.row_alias(a).clone();
                if info.params.len() != l.args.len() {
                    let msg = format!("The row alias `{}` takes {} argument(s), but I see {}.", info.name, info.params.len(), l.args.len());
                    self.error_in(m, "E_TYPE_ARITY", l.span, msg);
                    continue;
                }
                let mut inner: HashMap<String, Ty> = HashMap::new();
                for ((p, k), a) in info.params.iter().zip(info.param_kinds.iter().copied()).zip(&l.args) {
                    let t = self.decl_arg(Some(k), &info.name, Some(p), a, m, scope, mode, depth, budget);
                    if budget.stopped {
                        return Ty::Error;
                    }
                    inner.insert(p.clone(), t);
                }
                let expanded = self.row_in_budget(&info.row, info.module, &mut inner, Mode::Fixed, depth + 1, row_depth + 1, budget);
                if budget.stopped {
                    if info.params.is_empty() {
                        self.too_large_row_aliases.insert(a);
                    }
                    return Ty::Error;
                }
                let (ls, t) = expanded.row_parts();
                if labels.len() + ls.len() > MAX_TYPE_DEPTH || !budget.take(ls.len()) {
                    if info.params.is_empty() {
                        self.too_large_row_aliases.insert(a);
                    }
                    return self.report_type_budget_exceeded(m, l.span, budget);
                }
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


    pub(super) fn instantiate(&mut self, sc: &Scheme, span: Span, origin: &str, open: bool) -> Ty {
        self.instantiate_with_args(sc, span, origin, open, None).0
    }

    /// `sc` at fresh variables, which it returns too; its bounds become
    /// goals. `at` is the use they are asked for, with the trait method it
    /// calls when it is one: the goal on that method's trait parameter calls
    /// it, the others are bounds.
    pub(super) fn instantiate_with_args(&mut self, sc: &Scheme, span: Span, origin: &str, open: bool, at: Option<(NodeId, Option<(TraitId, u32)>)>) -> (Ty, Vec<Ty>) {
        let args: Vec<Ty> = sc.kinds.iter().map(|k| self.s.fresh(*k)).collect();
        for (tr, t) in &sc.bounds {
            let site = at.and_then(|(id, m)| {
                let role = match m {
                    Some((mt, mi)) if mt == *tr && *t == Ty::Gen(0) => Role::Method(mt, mi),
                    _ => Role::Dict,
                };
                self.site(id, UseAt::Expr, role)
            });
            self.wanted.push(Wanted { tr: *tr, ty: t.instantiate(&args), span, source: self.source, def: self.def, origin: Origin::Use(origin.to_string()), site, spent: Default::default() });
        }
        for p in &sc.preds {
            let p = p.map(&mut |t| t.instantiate(&args));
            // Before the arguments are checked: a `Pure[e]` row takes no
            // effect but `Diverge` from them.
            if let Pred::Pure(t) = &p {
                self.s.restrict_pure(t);
            }
            self.pending_preds.push((p, span, self.source));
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

/// Each variable `te` uses, in order, with the kind its position gives
/// it ([`kinded_var_uses`]).
fn var_uses(r: &Resolved, te: &TypeExpr, m: usize, out: &mut Vec<(String, Kind)>) {
    let mut uses = Vec::new();
    kinded_var_uses(r, te, m, &mut uses);
    out.extend(uses.into_iter().map(|(v, k, _)| (v, k)));
}

fn row_uses(r: &Resolved, rw: &RowExpr, m: usize, out: &mut Vec<(String, Kind)>) {
    let mut uses = Vec::new();
    kinded_row_uses(r, rw, m, &mut uses);
    out.extend(uses.into_iter().map(|(v, k, _)| (v, k)));
}

impl<'r> Infer<'r> {
    /// For `head::name` where `head` is neither a module nor a type variable
    /// (often a value: `fn f(x) -> x::Elt`): a type path starts with a type
    /// variable, so name the value's type with one and bound it by a trait
    /// that declares `name`.
    fn projection_head_hint(&self, head: &str, name: &str) -> Option<String> {
        let mut traits: Vec<&str> = self.r.traits.iter().filter(|t| t.assoc_types.iter().any(|n| n == name)).map(|t| t.name.as_str()).collect();
        traits.sort_unstable();
        traits.dedup();
        let bound = match traits.as_slice() {
            [] => return None,
            [one] => format!("`where {one}[t]`"),
            more => format!("one of {}", more.iter().map(|t| format!("`where {t}[t]`")).collect::<Vec<_>>().join(", ")),
        };
        Some(format!("A type path starts with a module or a type variable. If `{head}` is a value, name its type with a type variable (`{head}: t`) and write `t::{name}`, with {bound}."))
    }
}
