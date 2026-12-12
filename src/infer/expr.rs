//! Expression, statement, block, loop, place, literal, interpolation,
//! pattern, call, pipe and dot-call type inference.

use std::collections::HashSet;

use crate::ast::*;
use crate::diag::{Diagnostic, RepairEdit};
use crate::resolve::*;
use crate::span::{SourceId, Span};
use crate::totality::DivKey;
use crate::types::*;

use super::tables::std_adt_name;
use super::{DotCall, EffCtx, HoleRec, Infer, Inst, LitGoal, Mode, Origin, PendingIrrefutable, PendingMatch, Target, Wanted};

/// A numeric literal, possibly negated (`3`, `2.5`, `-1`).
fn is_num_literal(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Int(_) | ExprKind::Float(_) => true,
        ExprKind::Unary(UnOp::Neg, x) => matches!(x.kind, ExprKind::Int(_) | ExprKind::Float(_)),
        _ => false,
    }
}

/// `std` functions that dispatch on the head type of their first argument
/// (`fold(xs, z, f)` on a `List` is `list::fold(xs, z, f)`).
const HEAD_REDIRECTS: [&str; 6] = ["fold", "any", "all", "to_array", "to_list", "sort"];

/// Bare names that no longer dispatch on their head type (v0.2a TT-1): bare
/// `map`/`filter` are the `Array` functions; other collections use the
/// dot-call `xs.map(f)` (or `list::map(xs, f)`). Kept here only to explain
/// the mismatch.
const RETIRED_REDIRECTS: [&str; 2] = ["map", "filter"];


impl<'r> Infer<'r> {
    pub(super) fn expr(&mut self, e: &'r Expr, expected: Option<&Ty>) -> Ty {
        let t = self.expr_inner(e, expected);
        if let Some(exp) = expected {
            if !matches!(e.kind, ExprKind::Hole(_)) {
                self.unify_at(exp, &t, e.span);
            }
        }
        self.out.expr_types.insert(e.id, t.clone());
        if let Some(c) = self.floor_div_comments.get_mut(&(self.source, e.span.end)) {
            // Several nested expressions can end at the same byte. Use
            // the outermost one and the nearest binding, including shadows.
            c.operands = self.scope.iter().rev().find(|(_, n)| n == c.name).map(|(id, _)| (e.id, *id));
        }
        t
    }

    pub(super) fn expected_or_fresh(&mut self, expected: Option<&Ty>) -> Ty {
        match expected {
            Some(t) => t.clone(),
            None => self.s.fresh_ty(),
        }
    }

    fn value_ref_type(&mut self, e: &'r Expr, v: ValueRef, name: &str) -> Ty {
        let r = self.r;
        let ty = match v {
            ValueRef::Def(d) => {
                if let Some(sc) = self.out.schemes.get(&d).cloned() {
                    let open = matches!(r.def(d).kind, DefKind::Fn | DefKind::ImplMethod);
                    let (t, args) = self.instantiate_with_args(&sc, e.span, name, open);
                    // Annotated schemes can be referenced before their bodies.
                    if let Some(vars) = self.out.generic_vars.get(&d).or_else(|| self.pre_schemes.get(&d).map(|(_, vs)| vs)) {
                        self.generic_uses.extend(vars.iter().cloned().zip(args).map(|(v, a)| (v, a, e.span, self.source)));
                    }
                    self.certified_call(d, t)
                } else if let Some(t) = self.mono.get(&d).cloned() {
                    t
                } else if let Some(t) = self.out.def_types.get(&d).cloned() {
                    t
                } else {
                    self.s.fresh_ty()
                }
            }
            ValueRef::Ctor(c) => {
                let sc = self.out.ctor_schemes[c.index()].clone();
                self.instantiate(&sc, e.span, name, true)
            }
            ValueRef::Op(o) => {
                let eff = r.op(o).effect;
                if r.effect(eff).is_cap {
                    let msg = format!("`{}` is an operation of the capability effect `{}`, so it is performed through a named handler: `h.{}(...)`.", name, r.effect(eff).name, r.op(o).name);
                    self.error("E_CAP_OPERATION", e.span, msg).hint = Some(format!("Handle `{}` with `handle ... as h {{ ... }}` and call `h.{}(...)` inside.", r.effect(eff).name, r.op(o).name));
                }
                let sc = self.out.op_schemes[o.index()].clone();
                let args: Vec<Ty> = sc.kinds.iter().map(|k| self.s.fresh(*k)).collect();
                let ty = sc.ty.instantiate(&args);
                // `{E | fresh}`
                match ty {
                    Ty::Fn(p, rt, row) => {
                        let (labels, _) = row.row_parts();
                        let fresh = self.s.fresh_erow();
                        Ty::Fn(p, rt, Box::new(Ty::row(labels, fresh)))
                    }
                    other => other,
                }
            }
            ValueRef::Builtin(b) => {
                // rc2 (Astra B1 / Neon B1): the index sets these open are
                // fresh skolems scoped to their callback. Their builtin
                // scheme is an ordinary generic one, so a first-class use
                // (`let s = tensor::sized`) could forge any static shape.
                let bf = &r.builtins[b.index()];
                if bf.module == Some("tensor") && matches!(bf.name, "sized" | "refine_shape" | "window") {
                    let msg = format!("`tensor::{}` opens a fresh index set scoped to its callback, so it can't be used as a value (stored, passed or called indirectly, or called with the wrong number of arguments).", bf.name);
                    self.error("E_TENSOR_SET_VALUE", e.span, msg).hint = Some(format!("Call it directly, `tensor::{}(..., fn(x) {{ ... }})`, or write `with x <- tensor::{}(...)`.", bf.name, bf.name));
                    self.out.insts.insert(e.id, Inst { target: Target::Value(v), ty: Ty::Error });
                    return Ty::Error;
                }
                if crate::resolve::is_device_op(bf.module, bf.name) {
                    self.device_value(e, bf.name);
                    self.out.insts.insert(e.id, Inst { target: Target::Value(v), ty: Ty::Error });
                    return Ty::Error;
                }
                if bf.module == Some("tensor") {
                    self.tensor_sites.push((e.id, e.span, self.source));
                }
                let sc = self.out.builtin_schemes[b.index()].clone();
                self.instantiate(&sc, e.span, name, true)
            }
            ValueRef::Method(t, i) => {
                let sc = self.out.method_schemes.get(&(t, i)).cloned().unwrap_or_else(|| Scheme::mono(Ty::Error));
                self.instantiate(&sc, e.span, name, true)
            }
        };
        self.out.insts.insert(e.id, Inst { target: Target::Value(v), ty: ty.clone() });
        ty
    }

    /// Fable M1: `E_IMPURE_CONTRACT` for a contract reading `var` `p`. Kept
    /// out of line so `expr_inner`'s (deeply recursive) frame stays small.
    #[inline(never)]
    fn var_in_contract(&mut self, p: &Path, span: Span) {
        let name = p.to_text();
        let d = self.error(
            "E_IMPURE_CONTRACT",
            span,
            format!("Contracts (`requires`/`ensures`) cannot read a mutable `var` (`{}`); snapshot it with `let` or pass it as a parameter.", name),
        );
        d.hint = Some(format!("Bind `let {0}0 = {0}` before the function and use `{0}0` in the contract, or add `{0}` as a parameter.", name));
    }

    fn expr_inner(&mut self, e: &'r Expr, expected: Option<&Ty>) -> Ty {
        let r = self.r;
        match &e.kind {
            ExprKind::Int(_) => self.literal(e, false, expected),
            ExprKind::BigInt(digits) => {
                let d = self.error("E_INT_LITERAL_RANGE", e.span, crate::parser::big_int_message(digits));
                d.hint = Some("Arbitrary-precision integers (`BigInt`) land in a later release; the literal's exact digits are kept for them.".into());
                Ty::int()
            }
            ExprKind::Float(_) => self.literal(e, true, expected),
            ExprKind::Str(_) => Ty::string(),
            ExprKind::Bool(_) => Ty::bool(),
            ExprKind::Unit => Ty::unit(),
            ExprKind::Var(p) | ExprKind::Ctor(p) => match r.res.get(&e.id).copied() {
                // First-class `resume`: a continuation (never `Send`).
                Some(Res::Local(LocalId(b))) if r.clause_op.contains_key(&b) => {
                    let k = self.out.binder_types.get(&b).cloned().unwrap_or(Ty::Error);
                    Ty::Con(TyCon::Cont, vec![k])
                }
                Some(Res::Local(LocalId(b))) => {
                    // Fable M1: a contract is checked when its function is
                    // called, so a `var` it reads may have changed since (or,
                    // for a local `fn` that escapes, belong to a finished block).
                    if r.var_binders.contains(&b) && matches!(self.ctx.last(), Some(EffCtx::Contract(_))) {
                        self.var_in_contract(p, e.span);
                    }
                    if self.var_rows.contains_key(&b) {
                        let name = match &e.kind {
                            ExprKind::Var(p) => p.to_text(),
                            _ => String::new(),
                        };
                        self.use_var_state(b, &name, e.span);
                    }
                    self.local_use(e, b)
                }
                Some(Res::Value(v)) => self.value_ref_type(e, v, &p.to_text()),
                None => Ty::Error,
            },
            ExprKind::Hole(name) => {
                let t = self.expected_or_fresh(expected);
                self.holes.push(HoleRec {
                    name: name.clone(),
                    span: e.span,
                    source: self.source,
                    module: self.module,
                    ty: t.clone(),
                    ambient: self.ambient.clone(),
                    scope: self.scope.clone(),
                    def: self.def,
                });
                t
            }
            ExprKind::Call(..) => {
                let (callee, args) = e.call_parts().unwrap();
                self.call(e, callee, &args, expected)
            }
            ExprKind::Binary(BinOp::Pipe, lhs, rhs) if r.pipe_placeholders.contains(&e.id) => {
                // `x |> f(a, _)` is `f(a, x)`.
                let ExprKind::Call(f, a) = &rhs.kind else { return Ty::Error };
                let args: Vec<&'r Expr> = a.iter().map(|x| if matches!(x.kind, ExprKind::Placeholder) { &**lhs } else { x }).collect();
                self.call(e, f, &args, expected)
            }
            ExprKind::Binary(BinOp::Pipe, ..) => {
                let (callee, args) = e.call_parts().unwrap();
                self.call(e, callee, &args, expected)
            }
            ExprKind::Field(base, name, nspan) => {
                let bt = self.expr(base, None);
                if let Ty::Con(TyCon::Cap(eff), cargs) = self.s.shallow(&bt) {
                    return self.cap_op(eff, &cargs, name, *nspan, e);
                }
                self.field_access(&bt, name, *nspan).unwrap_or(Ty::Error)
            }
            ExprKind::Index(base, idx) => self.index(e, base, idx, expected, false),
            ExprKind::Unary(UnOp::Not, x) => {
                self.expr(x, Some(&Ty::bool()));
                Ty::bool()
            }
            ExprKind::Unary(UnOp::Neg, x) => {
                let t = self.expected_or_fresh(expected);
                if self.op_literal == Some(e.id) && is_num_literal(x) {
                    self.op_literal = Some(x.id);
                }
                self.expr(x, Some(&t));
                self.trait_op(e, "Neg", 0, &t, Origin::BinOp { op: BinOp::Sub, expr: e.span, lhs: x.span, rhs: x.span });
                t
            }
            ExprKind::Binary(op, l, rhs) => self.binary(e, *op, l, rhs, expected),
            ExprKind::Lambda(params, body) => self.lambda(params, body, expected),
            ExprKind::If(c, then, els) => {
                self.expr(c, Some(&Ty::bool()));
                let t = match els {
                    Some(_) => self.expected_or_fresh(expected),
                    None => Ty::unit(),
                };
                if els.is_none() {
                    if let Some(exp) = expected {
                        self.unify_at(exp, &Ty::unit(), e.span);
                    }
                }
                self.block(then, Some(&t));
                if let Some(x) = els {
                    self.expr(x, Some(&t));
                }
                t
            }
            ExprKind::Match(scrut, arms) => {
                let st = self.expr(scrut, None);
                let t = self.expected_or_fresh(expected);
                for a in arms {
                    let mark = self.scope.len();
                    self.pat(&a.pat, &st);
                    if let Some(g) = &a.guard {
                        self.expr(g, Some(&Ty::bool()));
                    }
                    self.expr(&a.body, Some(&t));
                    self.scope.truncate(mark);
                }
                self.matches.push(PendingMatch { arms, scrut: st, ambient: self.ambient.clone(), ctx: self.ctx.last().cloned(), span: e.span, source: self.source, div: self.div_ctx() });
                t
            }
            ExprKind::Handle(body, h) => self.handle(e, body, h, expected),
            ExprKind::Block(b) => self.block(b, expected),
            ExprKind::Record(fields) => {
                let labels: Vec<(String, Vec<Ty>)> = fields.iter().map(|f| (field_label(&f.name), vec![self.expr(&f.value, None)])).collect();
                Ty::Record(Box::new(Ty::row(labels, Ty::RowEmpty)))
            }
            ExprKind::RecordUpdate(base, fields) => {
                let bt = self.expr(base, expected);
                let rest = self.s.fresh_rrow();
                let mut labels = Vec::new();
                let mut tys = Vec::new();
                for f in fields {
                    let t = self.s.fresh_ty();
                    labels.push((field_label(&f.name), vec![t.clone()]));
                    tys.push(t);
                }
                let want = Ty::Record(Box::new(Ty::row(labels, rest)));
                if self.s.unify(&want, &bt).is_err() {
                    let msg = format!("This record update needs a record with fields {}, but the base is `{}`.", fields.iter().map(|f| format!("`{}`", f.name)).collect::<Vec<_>>().join(", "), self.show(&bt));
                    self.error("E_RECORD_FIELD", base.span, msg);
                }
                for (f, t) in fields.iter().zip(&tys) {
                    self.expr(&f.value, Some(t));
                }
                bt
            }
            ExprKind::Array(items) => {
                let elem = match expected.map(|t| self.s.shallow(t)) {
                    Some(Ty::Con(TyCon::Array, a)) => a[0].clone(),
                    _ => self.s.fresh_ty(),
                };
                for it in items {
                    self.expr(it, Some(&elem));
                }
                Ty::array(elem)
            }
            ExprKind::Tuple(items) => {
                let exp: Option<Vec<Ty>> = match expected.map(|t| self.s.shallow(t)) {
                    Some(Ty::Tuple(ts)) if ts.len() == items.len() => Some(ts),
                    _ => None,
                };
                let tys = items.iter().enumerate().map(|(i, it)| self.expr(it, exp.as_ref().map(|v| &v[i]))).collect();
                Ty::Tuple(tys)
            }
            ExprKind::Ascribe(x, te) => {
                let t = self.texpr_local(te);
                self.expr(x, Some(&t));
                t
            }
            ExprKind::Assert(x) => {
                // Review S7: like `requires`/`ensures` (DESIGN.md §4.7), an
                // assertion is checked in the empty effect row, so it can
                // neither perform effects nor diverge. Save the outer ambient
                // row so reading a captured `var` inside `assert` still records
                // `LocalState@x` on an enclosing closure (preventing escape).
                let saved = std::mem::replace(&mut self.ambient, Ty::RowEmpty);
                self.assert_outer_ambient.push(saved.clone());
                self.ctx.push(EffCtx::Assert);
                self.expr(x, Some(&Ty::bool()));
                self.ctx.pop();
                self.assert_outer_ambient.pop();
                self.ambient = saved;
                Ty::unit()
            }
            // `"x = {x}"`: every interpolated value must be `Display`.
            ExprKind::Interp(parts) => {
                let disp = r.trait_named("Display");
                for p in parts {
                    if let InterpPart::Expr { expr: x, .. } = p {
                        let t = self.expr(x, None);
                        if let Some(d) = disp {
                            self.wanted.push(Wanted { tr: d, ty: t, span: x.span, source: self.source, origin: Origin::Use("string interpolation".into()) });
                        }
                    }
                }
                Ty::string()
            }
            ExprKind::For { pat, iter, body } => {
                let it = self.expr(iter, None);
                let item = self.s.fresh_ty();
                if let Some(tr) = r.trait_named("Iterable") {
                    self.wanted.push(Wanted { tr, ty: it.clone(), span: iter.span, source: self.source, origin: Origin::Use("`for`".into()) });
                    if !self.solve_assoc(tr, &it, "Item", &item, iter.span) {
                        self.assoc_deferred.push((Pred::AssocEq(tr, it.clone(), "Item".into(), item.clone()), iter.span, self.source));
                    }
                }
                let mark = self.scope.len();
                self.pat(pat, &item);
                if !pat.is_irrefutable_syntax() {
                    self.irrefutable.push(PendingIrrefutable { pat, ty: item.clone(), ambient: self.ambient.clone(), ctx: self.ctx.last().cloned(), source: self.source, div: self.div_ctx(), what: "`for` loop" });
                }
                self.block(body, None);
                self.scope.truncate(mark);
                self.out.for_items.insert(e.id, item);
                Ty::unit()
            }
            ExprKind::While { cond, body } => {
                self.expr(cond, Some(&Ty::bool()));
                self.block(body, None);
                Ty::unit()
            }
            // Control transfers never produce a value here: they fit any type.
            ExprKind::Break | ExprKind::Continue => self.expected_or_fresh(expected),
            ExprKind::Placeholder => Ty::Error,
            ExprKind::Return(x) => {
                let rt = self.ret_stack.last().cloned();
                match (x, rt) {
                    (Some(x), Some(rt)) => {
                        self.expr(x, Some(&rt));
                    }
                    (Some(x), None) => {
                        self.expr(x, None);
                    }
                    (None, Some(rt)) => {
                        self.unify_at(&rt, &Ty::unit(), e.span);
                    }
                    (None, None) => {}
                }
                self.expected_or_fresh(expected)
            }
            ExprKind::Try(x) => self.try_expr(e, x),
            ExprKind::NamedArg { value, .. } => self.expr(value, expected),
            // Name resolution rewrites comprehensions into calls.
            ExprKind::Comprehension { .. } => Ty::Error,
            ExprKind::StructLit { base, fields, .. } => {
                let Some(c) = r.struct_ctor.get(&e.id).copied() else {
                    if let Some(b) = base {
                        self.expr(b, None);
                    }
                    for f in fields {
                        self.expr(&f.value, None);
                    }
                    return Ty::Error;
                };
                let tid = r.ctor(c).type_id;
                let nparams = self.out.ctor_schemes[c.index()].kinds.len();
                let args: Vec<Ty> = match expected.map(|t| self.s.shallow(t)) {
                    Some(Ty::Con(TyCon::Adt(t), a)) if t == tid && a.len() == nparams => a,
                    _ => (0..nparams).map(|_| self.s.fresh_ty()).collect(),
                };
                let result = Ty::Con(TyCon::Adt(tid), args.clone());
                let ftys = self.fields_of(c, &args);
                let names = r.ctor(c).field_names.clone().unwrap_or_default();
                if let Some(b) = base {
                    self.expr(b, Some(&result));
                }
                for f in fields {
                    match names.iter().position(|n| *n == f.name) {
                        Some(i) => self.expr(&f.value, ftys.get(i)),
                        None => self.expr(&f.value, None),
                    };
                }
                result
            }
            ExprKind::Dict(entries) => {
                let dict = self.std_type("Dict");
                let sorted = self.std_type("SortedDict");
                let Some(dict) = dict else { return Ty::Error };
                let (tid, k, v) = match expected.map(|t| self.s.shallow(t)) {
                    Some(Ty::Con(TyCon::Adt(t), a)) if (t == dict || Some(t) == sorted) && a.len() == 2 => (t, a[0].clone(), a[1].clone()),
                    _ => (dict, self.s.fresh_ty(), self.s.fresh_ty()),
                };
                for (kx, vx) in entries {
                    self.expr(kx, Some(&k));
                    self.expr(vx, Some(&v));
                }
                if let Some(o) = r.trait_named("Ord") {
                    self.wanted.push(Wanted { tr: o, ty: k.clone(), span: e.span, source: self.source, origin: Origin::Use("a dict literal".into()) });
                }
                Ty::Con(TyCon::Adt(tid), vec![k, v])
            }
            ExprKind::Resume(args) => self.resume_expr(e, args),
        }
    }


    /// `.name` on a value of type `bt`: a nominal struct's field (private
    /// outside the module of an `opaque` type) or a record field. `None`
    /// after reporting an error.
    fn field_access(&mut self, bt: &Ty, name: &str, nspan: Span) -> Option<Ty> {
        let r = self.r;
        // `t.0`, `t.1`, ...: a tuple element.
        if let Ok(i) = name.parse::<usize>() {
            let bz = self.s.zonk(bt);
            return match &bz {
                Ty::Tuple(ts) if i < ts.len() => Some(ts[i].clone()),
                Ty::Tuple(ts) => {
                    let msg = format!("This tuple has {} element{}, so `.{}` is out of range (tuple positions start at `.0`).", ts.len(), if ts.len() == 1 { "" } else { "s" }, i);
                    self.error("E_TUPLE_INDEX", nspan, msg);
                    None
                }
                Ty::Error => None,
                Ty::Var(_) => {
                    let msg = format!("`.{}` reads a tuple element, but the type here is not known yet.", i);
                    self.error("E_TUPLE_INDEX", nspan, msg).hint = Some("Annotate the tuple's type (for example `fn(p: (Int, Int)) { p.0 }`).".into());
                    None
                }
                _ => {
                    let msg = format!("`.{}` reads a tuple element, but this is `{}`.", i, self.show(bt));
                    self.error("E_TUPLE_INDEX", nspan, msg);
                    None
                }
            };
        }
        if let Ty::Con(TyCon::Adt(tid), args) = self.s.shallow(bt) {
            let ti = r.ty(tid);
            let fields: Vec<String> = match ti.ctors.as_slice() {
                [c] => r.ctor(*c).field_names.clone().unwrap_or_default(),
                _ => vec![],
            };
            if let Some(i) = fields.iter().position(|f| f == name) {
                if ti.opaque && ti.module != self.module {
                    let msg = format!("`{}` is opaque outside its module, so its field `{}` is private.", ti.name, name);
                    self.error("E_PRIVATE_FIELD", nspan, msg).hint = Some(format!("Use the functions the module of `{}` exports.", ti.name));
                    return None;
                }
                return self.fields_of(ti.ctors[0], &args).get(i).cloned();
            }
            let shown = self.show(bt);
            let msg = if fields.is_empty() && ti.ctors.len() > 1 {
                format!("`{}` has several variants, so `.{}` can't read a field from it; `match` on it instead.", shown, name)
            } else {
                format!("`{}` has no field `{}`.", shown, name)
            };
            let sugg = suggest(name, fields.iter());
            let d = self.error("E_RECORD_FIELD", nspan, msg);
            if let Some(s) = sugg {
                d.hint = Some(format!("Did you mean `{}`?", s));
                d.repairs.push(RepairEdit { description: format!("use `{}`", s), start: nspan.start, end: nspan.end, replacement: s, required_digest: String::new(), applicability: "maybe-incorrect".into() });
            }
            return None;
        }
        let ft = self.s.fresh_ty();
        let rest = self.s.fresh_rrow();
        let want = Ty::Record(Box::new(Ty::RowExt(field_label(name), vec![ft.clone()], Box::new(rest))));
        if self.s.unify(&want, bt).is_err() {
            let bz = self.s.zonk(bt);
            if bz == Ty::Error {
                return None;
            }
            let shown = self.show(bt);
            let msg = match &bz {
                Ty::Record(_) => format!("This record has no field `{}`. Its type is `{}`.", name, shown),
                _ => format!("`.{}` needs a record or struct, but this is `{}`.", name, shown),
            };
            let mut d = Diagnostic::error("E_RECORD_FIELD", self.source, nspan, msg);
            if let Ty::Record(row) = &bz {
                let fields: Vec<String> = row.row_parts().0.into_iter().map(|(l, _)| label_display(&l).to_string()).collect();
                if let Some(s) = suggest(name, fields.iter()) {
                    d.hint = Some(format!("Did you mean `{}`?", s));
                    d.repairs.push(RepairEdit { description: format!("use `{}`", s), start: nspan.start, end: nspan.end, replacement: s, required_digest: String::new(), applicability: "maybe-incorrect".into() });
                }
            }
            self.diags.push(d);
            return None;
        }
        Some(ft)
    }

    /// Does a value of type `bt` have a field `name` (without reporting)?
    fn has_field(&self, bt: &Ty, name: &str) -> bool {
        let r = self.r;
        match self.s.zonk(bt) {
            Ty::Con(TyCon::Adt(tid), _) => match r.ty(tid).ctors.as_slice() {
                [c] => r.ctor(*c).field_names.as_ref().is_some_and(|f| f.iter().any(|x| x == name)),
                _ => false,
            },
            Ty::Record(row) => row.row_parts().0.iter().any(|(l, _)| *l == field_label(name)),
            _ => false,
        }
    }

    /// `e[i]` (and, with `set`, the place `e[i] = v`), routed through
    /// `Index` (`IndexSet`): arrays by `Int`, maps and dicts by key.
    fn index(&mut self, e: &'r Expr, base: &'r Expr, idx: &'r Expr, expected: Option<&Ty>, set: bool) -> Ty {
        let bt = self.expr(base, None);
        self.index_at(e.span, &bt, base.span, idx, expected, set)
    }

    fn index_at(&mut self, span: Span, bt: &Ty, base_span: Span, idx: &'r Expr, expected: Option<&Ty>, set: bool) -> Ty {
        let r = self.r;
        let z = self.s.shallow(bt);
        if let Ty::Con(TyCon::Array, a) = &z {
            // `grid[i, j]` on an array of arrays.
            if let ExprKind::Tuple(items) = &idx.kind {
                if items.len() >= 2 && matches!(self.s.shallow(&a[0]), Ty::Con(TyCon::Array, _) | Ty::Var(_)) {
                    let parts: Vec<String> = items.iter().map(|i| self.slice(i.span)).collect();
                    let base_text = self.slice(base_span);
                    let d = self.error("E_INDEX_TUPLE", idx.span, "Arrays are indexed one dimension at a time: `[i, j]` would index with a tuple.");
                    d.hint = Some(format!("Write `{}[{}]`.", base_text, parts.join("][")));
                    if !base_text.is_empty() && parts.iter().all(|p| !p.is_empty()) {
                        d.repairs.push(RepairEdit {
                            description: "index one dimension at a time".into(),
                            start: base_span.start,
                            end: span.end,
                            replacement: format!("{}[{}]", base_text, parts.join("][")),
                            required_digest: String::new(),
                            applicability: "machine-applicable".into(),
                        });
                    }
                    for i in items {
                        self.expr(i, Some(&Ty::int()));
                    }
                    return self.expected_or_fresh(expected);
                }
            }
            // `xs[-1]`: no Python-style negative indexing.
            let negative = match &idx.kind {
                ExprKind::Unary(UnOp::Neg, x) => matches!(x.kind, ExprKind::Int(_)),
                ExprKind::Int(n) => *n < 0,
                _ => false,
            };
            if negative {
                let base_text = self.slice(base_span);
                let d = self.error("E_NEGATIVE_INDEX", idx.span, "Array indices start at 0, so a negative index is always out of bounds (Ker has no Python-style negative indexing).");
                d.hint = Some(format!("Use `last({})` for the last element, or `{}[len({}) - 1]`.", base_text, base_text, base_text));
            }
        }
        if let Ty::Var(_) = z {
            // An unknown container: arrays are the default.
            let elem = self.expected_or_fresh(expected);
            let _ = self.s.unify(&Ty::array(elem.clone()), bt);
            self.expr(idx, Some(&Ty::int()));
            return elem;
        }
        let (Some(tr), false) = (r.trait_named(if set { "IndexSet" } else { "Index" }), z == Ty::Error) else {
            self.expr(idx, None);
            return self.expected_or_fresh(expected);
        };
        if !self.has_instance(tr, &z) {
            let msg = format!("Only arrays, maps and dicts (types with an `impl Index`) can be indexed with `[...]`, but this is `{}`.", self.show(bt));
            self.error("E_TYPE_MISMATCH", base_span, msg);
            self.expr(idx, None);
            return self.expected_or_fresh(expected);
        }
        self.wanted.push(Wanted { tr, ty: bt.clone(), span, source: self.source, origin: Origin::Use("indexing with `[...]`".into()) });
        let index_tr = r.trait_named("Index").unwrap_or(tr);
        let key = self.s.fresh_ty();
        let val = self.expected_or_fresh(expected);
        for (n, out) in [("Key", &key), ("Val", &val)] {
            if !self.solve_assoc(index_tr, bt, n, out, span) {
                self.assoc_deferred.push((Pred::AssocEq(index_tr, bt.clone(), n.into(), out.clone()), span, self.source));
            }
        }
        self.expr(idx, Some(&key));
        val
    }


    /// An integer (`float: false`) or float literal. Its type is `Int` /
    /// `Float` when the expected type already says so (or rules numbers out,
    /// so the mismatch is reported here as before); otherwise it is open and
    /// recorded as a [`LitGoal`].
    fn literal(&mut self, e: &'r Expr, float: bool, expected: Option<&Ty>) -> Ty {
        let base = if float { Ty::float() } else { Ty::int() };
        let Some(exp) = expected else { return base };
        match self.s.shallow(exp) {
            Ty::Con(TyCon::Int, _) if !float => base,
            Ty::Con(TyCon::Float, _) if float => base,
            Ty::Error => base,
            // v0.8: an index literal at `Fin[n]` (range-checked at the end).
            t @ Ty::Con(TyCon::Fin(_), _) if !float => {
                self.lit_goals.push(LitGoal { id: e.id, ty: t.clone(), float, span: e.span, source: self.source });
                t
            }
            // Another numeric scalar: a builtin conversion (`1` at `Float`).
            t @ Ty::Con(c, _) if c.is_numeric() && (!float || c.is_float()) => {
                self.lit_goals.push(LitGoal { id: e.id, ty: t.clone(), float, span: e.span, source: self.source });
                t
            }
            // A data type with a `FromInt`/`FromFloat` impl.
            t @ Ty::Con(TyCon::Adt(_), _) => {
                let tr = self.r.trait_named(if float { "FromFloat" } else { "FromInt" });
                if tr.is_some_and(|tr| self.has_instance(tr, &t)) {
                    self.lit_goals.push(LitGoal { id: e.id, ty: t.clone(), float, span: e.span, source: self.source });
                    t
                } else {
                    base
                }
            }
            // A type parameter: converted through its `FromInt`/`FromFloat`
            // bound (without one, `finish_literals` reports the mismatch
            // and suggests the bound).
            t @ Ty::Rigid(_) => {
                self.lit_goals.push(LitGoal { id: e.id, ty: t.clone(), float, span: e.span, source: self.source });
                t
            }
            Ty::Var(_) if self.op_literal == Some(e.id) => {
                let t = self.s.fresh_ty();
                self.lit_goals.push(LitGoal { id: e.id, ty: t.clone(), float, span: e.span, source: self.source });
                t
            }
            // Strings, arrays, functions...: not numbers at all (and a
            // literal outside an operator, at a type nothing knows yet, is
            // `Int`/`Float`).
            _ => base,
        }
    }

    /// Whether the current definition's bounds give `FromInt[t]` (or
    /// `FromFloat[t]`) for the type parameter `t`.
    fn literal_given(&self, float: bool, t: &Ty) -> bool {
        let Some(tr) = self.r.trait_named(if float { "FromFloat" } else { "FromInt" }) else { return false };
        self.givens.iter().any(|(gt, gty)| *gt == tr && self.s.zonk(gty) == *t)
    }

    /// Settle this definition's numeric literals: default each still-open
    /// literal type (`Float` if any float literal shares it, else `Int`),
    /// then require `FromInt[t]` / `FromFloat[t]` wherever a literal ended
    /// up at a type other than its own, recording the conversion (an
    /// `OpGoal` instance the lowering resolves like any method use).
    pub(super) fn finish_literals(&mut self) {
        let goals = std::mem::take(&mut self.lit_goals);
        if goals.is_empty() {
            return;
        }
        let mut float_vars: HashSet<u32> = HashSet::new();
        for g in &goals {
            if let (Ty::Var(v), true) = (self.s.shallow(&g.ty), g.float) {
                float_vars.insert(v);
            }
        }
        for g in &goals {
            if let Ty::Var(v) = self.s.shallow(&g.ty) {
                let d = if float_vars.contains(&v) { Ty::float() } else { Ty::int() };
                let _ = self.s.unify(&Ty::Var(v), &d);
            }
        }
        let (Some(from_int), Some(from_float)) = (self.r.trait_named("FromInt"), self.r.trait_named("FromFloat")) else { return };
        let saved_source = self.source;
        let mut residual = Vec::new();
        let mut proved = HashSet::new();
        for g in goals {
            let t = self.s.zonk(&g.ty);
            let base_matches = matches!((&t, g.float), (Ty::Con(TyCon::Int, _), false) | (Ty::Con(TyCon::Float, _), true));
            if base_matches || t == Ty::Error {
                continue;
            }
            self.source = g.source;
            // v0.8: an integer literal at `Fin[n]` is an index, checked
            // against the size statically (a runtime set has no literals).
            if let (Ty::Con(TyCon::Fin(n), _), false) = (&t, g.float) {
                let text: String = self.slice(g.span).chars().filter(|c| *c != '_').collect();
                match text.trim().parse::<u64>() {
                    Ok(k) if k < *n => {}
                    _ => {
                        let msg = if *n == 0 {
                            format!("The index `{}` is out of range: `Fin[0]` has no valid indices (a tensor over it is empty).", text.trim())
                        } else {
                            format!("The index `{}` is out of range for `Fin[{}]` (valid indices are 0 to {}).", text.trim(), n, n - 1)
                        };
                        self.error("E_INDEX_OUT_OF_RANGE", g.span, msg);
                    }
                }
                continue;
            }
            let numeric_ok = match &t {
                Ty::Con(c, _) if c.is_numeric() => !g.float || c.is_float(),
                Ty::Con(TyCon::Adt(_), _) => true,
                Ty::Rigid(_) => self.literal_given(g.float, &t),
                _ => false,
            };
            if !numeric_ok {
                let what = if g.float { "a float literal" } else { "an integer literal" };
                let shown = self.show(&t);
                let msg = format!("This is {}, but it is used as a `{}`.", what, shown);
                let rigid = matches!(t, Ty::Rigid(_));
                let d = self.error("E_TYPE_MISMATCH", g.span, msg);
                d.expected = Some(shown.clone());
                d.actual = Some(if g.float { "Float".into() } else { "Int".into() });
                if rigid {
                    d.hint = Some(format!("A literal works at a type parameter with the bound `where {}[{}]`.", if g.float { "FromFloat" } else { "FromInt" }, shown));
                }
                continue;
            }
            let (tr, lit_ty) = if g.float { (from_float, Ty::float()) } else { (from_int, Ty::int()) };
            self.out.insts.insert(g.id, Inst { target: Target::Value(ValueRef::Method(tr, 0)), ty: Ty::Fn(vec![lit_ty], Box::new(t.clone()), Box::new(Ty::RowEmpty)) });
            let what = if g.float { "this float literal" } else { "this integer literal" };
            self.solve_one(Wanted { tr, ty: t, span: g.span, source: g.source, origin: Origin::Use(what.into()) }, &mut residual, &mut proved);
        }
        self.wanted.extend(residual);
        self.source = saved_source;
    }

    fn trait_op(&mut self, e: &'r Expr, trait_name: &str, method: u32, t: &Ty, origin: Origin) {
        let Some(tr) = self.r.trait_named(trait_name) else { return };
        // rc2 (Neon M8): the goal at the type as far as it is known. An
        // operand at an expected `Tensor[t, s]` (a call argument) binds `t`
        // inside a type the solver only reads shallowly, and an unzonked
        // element would split the goal into `Add[t]`, which fails once `t`
        // turns out to be `BF16`/`F16` (they have no scalar arithmetic).
        let t = &self.s.zonk(t);
        let fty = match trait_name {
            "Neg" => Ty::Fn(vec![t.clone()], Box::new(t.clone()), Box::new(Ty::RowEmpty)),
            _ => Ty::Fn(vec![t.clone(), t.clone()], Box::new(t.clone()), Box::new(Ty::RowEmpty)),
        };
        self.out.insts.insert(e.id, Inst { target: Target::Value(ValueRef::Method(tr, method)), ty: fty });
        self.wanted.push(Wanted { tr, ty: t.clone(), span: e.span, source: self.source, origin });
    }

    fn binary(&mut self, e: &'r Expr, op: BinOp, l: &'r Expr, rhs: &'r Expr, expected: Option<&Ty>) -> Ty {
        let origin = Origin::BinOp { op, expr: e.span, lhs: l.span, rhs: rhs.span };
        match op {
            // Name resolution rewrites `a @ b` into `tensor::matmul(a, b)`.
            BinOp::Pipe | BinOp::MatMul => {
                self.expr(l, None);
                self.expr(rhs, None);
                Ty::Error
            }
            BinOp::And | BinOp::Or => {
                self.expr(l, Some(&Ty::bool()));
                self.expr(rhs, Some(&Ty::bool()));
                Ty::bool()
            }
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                let mark = self.diags.len();
                let lt = self.expr(l, None);
                self.expr(rhs, Some(&lt));
                if matches!(l.kind, ExprKind::Unary(UnOp::Not, _)) && self.diags.len() > mark && self.slice(l.span).starts_with("not") {
                    if let Some(d) = self.diags[mark..].iter_mut().find(|d| d.code == "E_TYPE_MISMATCH" && d.hint.is_none()) {
                        d.hint = Some("`not` binds before comparisons. To negate the comparison, write `not (a == b)`.".into());
                    }
                }
                if matches!(op, BinOp::Eq | BinOp::Ne) && is_pure_path(l) && is_pure_path(rhs) && self.slice(l.span).trim() == self.slice(rhs.span).trim() {
                    self.self_cmps.push((lt.clone(), e.span, self.source, op == BinOp::Eq));
                }
                let tr = if matches!(op, BinOp::Eq | BinOp::Ne) { "Eq" } else { "Ord" };
                if let Some(t) = self.r.trait_named(tr) {
                    self.wanted.push(Wanted { tr: t, ty: lt.clone(), span: e.span, source: self.source, origin });
                }
                self.out.insts.insert(e.id, Inst { target: Target::Compare(op), ty: Ty::Fn(vec![lt.clone(), lt], Box::new(Ty::bool()), Box::new(Ty::RowEmpty)) });
                Ty::bool()
            }
            // `%`: floored modulo on Int (Python's `%`).
            BinOp::Mod => {
                self.expr(l, Some(&Ty::int()));
                self.expr(rhs, Some(&Ty::int()));
                Ty::int()
            }
            BinOp::Concat | BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div => {
                let t = self.expected_or_fresh(expected);
                let arith = op != BinOp::Concat;
                let goals_before = self.lit_goals.len();
                let mut goals_after_l = goals_before;
                for (k, x) in [l, rhs].into_iter().enumerate() {
                    if arith && is_num_literal(x) {
                        self.op_literal = Some(x.id);
                    }
                    self.expr(x, Some(&t));
                    self.op_literal = None;
                    if k == 0 {
                        goals_after_l = self.lit_goals.len();
                    }
                }
                // `1 + "a"`: the literal left operand stayed open and the
                // right one made it a non-number. Blame the right operand,
                // as when the literal was `Int` outright. (rc2, Neon H1: the
                // goal must be the left operand's own, not one the right
                // operand pushed, such as the index of `2.0 * v[1]`.)
                if arith && is_num_literal(l) && !is_num_literal(rhs) && goals_after_l == goals_before + 1 {
                    let (float, gty) = (self.lit_goals[goals_before].float, self.lit_goals[goals_before].ty.clone());
                    let base = if float { Ty::float() } else { Ty::int() };
                    let not_a_number = match self.s.shallow(&gty) {
                        Ty::Var(_) | Ty::Rigid(_) | Ty::Error => false,
                        Ty::Con(c, _) if c.is_numeric() => false,
                        t @ Ty::Con(TyCon::Adt(_), _) => {
                            let tr = self.r.trait_named(if float { "FromFloat" } else { "FromInt" });
                            !tr.is_some_and(|tr| self.has_instance(tr, &t))
                        }
                        _ => true,
                    };
                    if not_a_number {
                        let actual = self.s.zonk(&gty);
                        self.lit_goals.remove(goals_before);
                        self.unify_at(&base, &actual, rhs.span);
                    }
                }
                let (tr, m) = match op {
                    BinOp::Concat => ("Concat", 0),
                    BinOp::Add => ("Add", 0),
                    BinOp::Sub => ("Sub", 0),
                    BinOp::Mul => ("Mul", 0),
                    _ => ("Div", 0),
                };
                self.trait_op(e, tr, m, &t, origin);
                t
            }
        }
    }

    /// The builtins `call` types by their own rules, or `None`. Out of
    /// line: recursion through nested calls multiplies `call`'s frame.
    #[inline(never)]
    fn special_builtin_call(&mut self, e: &'r Expr, callee: &'r Expr, callee_v: Option<ValueRef>, args: &[&'r Expr], expected: Option<&Ty>) -> Option<Ty> {
        let r = self.r;
        let Some(ValueRef::Builtin(b)) = callee_v else { return None };
        let bf = &r.builtins[b.index()];
        // `fs::open_read_dir(path, fn(dir) { ... })`: a scoped capability.
        if args.len() == 2 && (bf.name == "open_read_dir" || bf.name == "open_write_dir") {
            return Some(self.open_dir(e, callee, b, args, expected));
        }
        // v1.1: `device::open` / `compile` / `to_device` / `to_host` /
        // `sync` / `info` (a session handle has no surface type).
        if crate::resolve::is_device_op(bf.module, bf.name) {
            let arity = if matches!(bf.name, "open" | "compile" | "to_device" | "to_host") { 2 } else { 1 };
            if arity == args.len() {
                return Some(self.device_call(e, callee, b, args, expected));
            }
        }
        // `tensor::sized(xs, cb)` / `refine_shape(xs, rc, cb)` / `window(t, s, l, cb)`.
        let arity = match (bf.module, bf.name) {
            (Some("tensor"), "sized") => Some(2),
            (Some("tensor"), "refine_shape") => Some(3),
            (Some("tensor"), "window") => Some(4),
            (Some("tensor"), "concatenate") => Some(2),
            _ => None,
        };
        if arity == Some(args.len()) {
            if bf.name == "concatenate" {
                return Some(self.call_concatenate(e, callee, args, expected));
            }
            return Some(self.call_tensor_set(e, callee, b, args, expected));
        }
        None
    }

    // Follow only immutable, simple names. A var may change even while
    // evaluating the arguments of the call.
    fn immutable_expr(&self, mut e: &'r Expr) -> &'r Expr {
        loop {
            match &e.kind {
                ExprKind::Block(b) if b.stmts.is_empty() => match b.tail.as_deref() {
                    Some(t) => e = t,
                    None => return e,
                },
                _ => {
                    let Some(Res::Local(LocalId(id))) = self.r.res.get(&e.id) else { return e };
                    let Some(value) = self.let_values.get(id) else { return e };
                    e = value;
                }
            }
        }
    }

    pub(super) fn slice_error(&self, site: &Expr, [x, starts, lengths]: [&'r Expr; 3]) -> Option<String> {
        use crate::tensor::lang::{shape_axes, slice_error, static_size};
        let dims = |e: &Expr| {
            let Ty::Con(TyCon::Tensor, args) = self.out.expr_types.get(&e.id)? else { return None };
            let shape = args.get(1)?;
            // A whole shape parameter may still become a tuple.
            if !matches!(shape, Ty::Con(..) | Ty::Tuple(_)) {
                return None;
            }
            Some(shape_axes(shape).iter().map(|axis| static_size(self.r, axis)).collect::<Vec<_>>())
        };
        let entries = |e: &'r Expr| {
            let ExprKind::Array(items) = &self.immutable_expr(e).kind else { return None };
            Some(items.iter().map(|item| match &self.immutable_expr(item).kind {
                ExprKind::Int(n) => Some(*n),
                ExprKind::Unary(UnOp::Neg, inner) => match self.immutable_expr(inner).kind {
                    ExprKind::Int(n) => n.checked_neg(),
                    _ => None,
                },
                _ => None,
            }).collect::<Vec<_>>())
        };
        slice_error(dims(x).as_deref(), dims(site).as_deref(), entries(starts).as_deref(), entries(lengths).as_deref())
    }

    fn call(&mut self, e: &'r Expr, callee: &'r Expr, args: &[&'r Expr], expected: Option<&Ty>) -> Ty {
        let r = self.r;
        let callee_v = match r.res.get(&callee.id) {
            Some(Res::Value(v)) => Some(*v),
            _ => None,
        };
        if let &[x, starts, lengths] = args {
            if let Some(Res::Value(ValueRef::Builtin(b))) = r.res.get(&self.immutable_expr(callee).id) {
                let op = &r.builtins[b.index()];
                if op.module == Some("tensor") && op.name == "slice" {
                    self.slice_sites.push((e, [x, starts, lengths], self.source));
                }
            }
        }
        // `fs::open_read_dir`, `device::*`, `tensor::sized` and kin.
        if let Some(t) = self.special_builtin_call(e, callee, callee_v, args, expected) {
            return t;
        }
        // Receiver dot-call `x.f(args)` (not `(x.f)(args)`).
        if let ExprKind::Field(base, fname, nspan) = &callee.kind {
            if callee.span.end == nspan.end {
                return self.dot_call(e, callee, base, fname, *nspan, args, expected);
            }
        }
        // Head-type `std` functions: `map(xs, f)` on a `List` runs `list::map`.
        if let (ExprKind::Var(p), Some(first), Some(v)) = (&callee.kind, args.first(), callee_v) {
            let is_std = match v {
                ValueRef::Def(d) => r.def(d).is_std,
                ValueRef::Builtin(b) => r.builtins[b.index()].module.is_none(),
                _ => false,
            };
            let retired = RETIRED_REDIRECTS.contains(&p.name.as_str());
            if p.qual.is_empty() && is_std && (retired || HEAD_REDIRECTS.contains(&p.name.as_str())) {
                let t0 = self.expr(first, None);
                let shallow0 = self.s.shallow(&t0);
                let sub = match (&shallow0, std_adt_name(r, &shallow0)) {
                    (_, Some("List")) => Some("list"),
                    (_, Some("Option")) => Some("option"),
                    (_, Some("Result")) => Some("result"),
                    (_, Some("Range")) => Some("range"),
                    _ => None,
                };
                let redirect = sub.and_then(|s| Some((s, r.std_sub(s)?.values.get(&p.name).copied()?)));
                if retired {
                    if let Some((s, _)) = redirect {
                        let ty = std_adt_name(r, &shallow0).unwrap_or(s).to_string();
                        let msg = format!("Bare `{}` works on an `Array`, but this is a `{}`.", p.name, ty);
                        self.error("E_TYPE_MISMATCH", first.span, msg).hint = Some(format!(
                            "Write `xs.{n}(f)` (or `{s}::{n}(xs, f)`): only the dot-call picks the function from the receiver's type.",
                            n = p.name
                        ));
                    }
                }
                let target = redirect.map(|(_, t)| t).unwrap_or(v);
                let pmark = self.pending_preds.len();
                let ft = self.value_ref_type(callee, target, &p.name);
                self.out.expr_types.insert(callee.id, ft.clone());
                let preds: Vec<(Pred, Span, SourceId)> = self.pending_preds.drain(pmark.min(self.pending_preds.len())..).collect();
                return self.apply(e, callee, ft, preds, p.to_text(), Some((t0, first.span)), &args[1..], expected);
            }
        }
        let pmark = self.pending_preds.len();
        let ft = self.expr(callee, None);
        let callee_preds: Vec<(Pred, Span, SourceId)> = self.pending_preds.drain(pmark.min(self.pending_preds.len())..).collect();
        let name = match &callee.kind {
            ExprKind::Var(p) | ExprKind::Ctor(p) => p.to_text(),
            _ => "this function".to_string(),
        };
        self.apply(e, callee, ft, callee_preds, name, None, args, expected)
    }

    /// `tensor::concatenate(x, y)`: the ordinary call, then the static size
    /// check. Kept out of `call`, whose frame is on the recursion path of
    /// deeply nested calls (a larger frame overflows the stack sooner).
    #[inline(never)]
    fn call_concatenate(&mut self, e: &'r Expr, callee: &'r Expr, args: &[&'r Expr], expected: Option<&Ty>) -> Ty {
        let pmark = self.pending_preds.len();
        let ft = self.expr(callee, None);
        let callee_preds: Vec<(Pred, Span, SourceId)> = self.pending_preds.drain(pmark.min(self.pending_preds.len())..).collect();
        let name = match &callee.kind {
            ExprKind::Var(p) | ExprKind::Ctor(p) => p.to_text(),
            _ => "this function".to_string(),
        };
        let t = self.apply(e, callee, ft, callee_preds, name, None, args, expected);
        self.concatenate_static(e, args, &t, expected);
        t
    }

    /// rc2 (Astra B2): `tensor::concatenate`'s type leaves the result shape
    /// free (no type-level arithmetic), so check the sizes here when they
    /// are all known: the other axes agree and the first axis adds up.
    /// Shapes known only at run time are checked when the program runs.
    fn concatenate_static(&mut self, e: &'r Expr, args: &[&'r Expr], t: &Ty, expected: Option<&Ty>) {
        use crate::tensor::lang::{shape_axes, static_size};
        let r = self.r;
        let axes = |this: &Self, t: &Ty| -> Option<Vec<Ty>> {
            let Ty::Con(TyCon::Tensor, a) = this.s.zonk(t) else { return None };
            let s = a.get(1)?.clone();
            let ok = |x: &Ty| matches!(x, Ty::Con(..) | Ty::Tuple(_));
            if !ok(&s) {
                return None;
            }
            let xs = shape_axes(&s);
            xs.iter().all(|x| matches!(x, Ty::Con(..))).then_some(xs)
        };
        let ty_of = |this: &Self, a: &Expr| this.out.expr_types.get(&a.id).cloned().unwrap_or(Ty::Error);
        let (tx, ty) = (ty_of(self, args[0]), ty_of(self, args[1]));
        let tz = match (axes(self, t), expected) {
            (None, Some(x)) => x.clone(),
            _ => t.clone(),
        };
        let (Some(xa), Some(ya), Some(za)) = (axes(self, &tx), axes(self, &ty), axes(self, &tz)) else { return };
        let size = |x: &Ty| static_size(r, x);
        let mut bad = xa.is_empty() || xa.len() != ya.len() || xa.len() != za.len();
        if !bad {
            for k in 1..xa.len() {
                for (p, q) in [(&xa[k], &ya[k]), (&xa[k], &za[k]), (&ya[k], &za[k])] {
                    // v0.8-final (Fable H1): only two static sizes can be
                    // told apart; a runtime set (the same one, another one,
                    // or against a static size) is checked at run time.
                    if let (Some(m), Some(n)) = (size(p), size(q)) {
                        bad |= m != n;
                    }
                }
            }
            if let (Some(m), Some(n), Some(k)) = (size(&xa[0]), size(&ya[0]), size(&za[0])) {
                bad |= m.checked_add(n) != Some(k);
            }
        }
        if bad {
            let t = crate::tensor::lang::shapes_text(&[&xa, &ya, &za], &mut |x| self.show(x));
            let msg = format!("`tensor::concatenate` of shapes {} and {} along the first axis does not give {}.", t[0], t[1], t[2]);
            self.error("E_TYPE_MISMATCH", e.span, msg);
        }
    }

    /// `x.f(args)`: a field `f` must be called as `(x.f)(args)`; otherwise
    /// `Type::f(x, args)` in the receiver type's defining module (for `std`
    /// types, its sub-module or the prelude), else a trait method `f`.
    #[allow(clippy::too_many_arguments)]
    fn dot_call(&mut self, e: &'r Expr, callee: &'r Expr, base: &'r Expr, fname: &str, nspan: Span, args: &[&'r Expr], expected: Option<&Ty>) -> Ty {
        let r = self.r;
        let bt = self.expr(base, None);
        let z = self.s.shallow(&bt);
        if let Ty::Con(TyCon::Cap(eff), cargs) = &z {
            let ft = self.cap_op(*eff, cargs, fname, nspan, callee);
            self.out.expr_types.insert(callee.id, ft.clone());
            return self.apply(e, callee, ft, vec![], format!("{}.{}", self.slice(base.span), fname), None, args, expected);
        }
        let type_args_err = |this: &mut Self| {
            for a in args {
                this.expr(a, None);
            }
            Ty::Error
        };
        if z == Ty::Error {
            return type_args_err(self);
        }
        if self.has_field(&z, fname) {
            let base_text = self.slice(base.span);
            let msg = format!("`{}` is a field of `{}`, not a method, so `{}.{}(...)` doesn't call it.", fname, self.show(&bt), base_text, fname);
            let d = self.error("E_FIELD_CALL", nspan, msg);
            d.hint = Some(format!("To call the function stored in the field, write `({}.{})(...)`.", base_text, fname));
            d.repairs.push(RepairEdit {
                description: "parenthesize the field".into(),
                start: callee.span.start,
                end: callee.span.end,
                replacement: format!("({}.{})", base_text, fname),
                required_digest: String::new(),
                applicability: "machine-applicable".into(),
            });
            return type_args_err(self);
        }
        // `Type::f` in the receiver type's defining module.
        let mut cands: Vec<&ModScope> = Vec::new();
        match &z {
            Ty::Con(TyCon::Adt(tid), _) => {
                let ti = r.ty(*tid);
                if r.modules[ti.module].is_std() {
                    let sub = match ti.name.as_str() {
                        "List" => Some("list"),
                        "Option" => Some("option"),
                        "Result" => Some("result"),
                        "Dict" => Some("dict"),
                        "Set" => Some("set"),
                        "SortedDict" => Some("sorted_dict"),
                        "Range" => Some("range"),
                        "Error" => Some("error"),
                        "IoError" => Some("io_error"),
                        _ => None,
                    };
                    if let Some(sc) = sub.and_then(|s| r.std_sub(s)) {
                        cands.push(sc);
                    }
                }
                cands.push(&r.scopes[ti.module]);
            }
            Ty::Con(TyCon::Array, _) => {
                if let Some(sc) = r.std_sub("array") {
                    cands.push(sc);
                }
                cands.push(&r.scopes[r.std_module]);
            }
            Ty::Con(TyCon::String, _) => {
                if let Some(sc) = r.std_sub("str") {
                    cands.push(sc);
                }
                cands.push(&r.scopes[r.std_module]);
            }
            Ty::Con(..) | Ty::Tuple(_) => cands.push(&r.scopes[r.std_module]),
            _ => {}
        }
        let found = cands.iter().find_map(|sc| match sc.values.get(fname) {
            Some(v @ (ValueRef::Def(_) | ValueRef::Builtin(_))) => Some(*v),
            _ => None,
        });
        let found = found.filter(|v| match v {
            ValueRef::Def(d) => matches!(r.def(*d).kind, DefKind::Fn),
            _ => true,
        });
        let (v, dc) = match found {
            Some(v) => (v, DotCall::Fn(v)),
            None => match r.lookup_value(self.module, &Path::simple(fname.to_string(), nspan)) {
                Some(v @ ValueRef::Method(t, i)) => (v, DotCall::Method(t, i)),
                _ => {
                    let msg = format!("`{}` has no field or method named `{}`.", self.show(&bt), fname);
                    self.error("E_NO_METHOD", nspan, msg).hint = Some(format!(
                        "A dot-call `x.{}(...)` calls `{}(x, ...)` from the module that defines the type of `x`, or a trait method `{}`.",
                        fname, fname, fname
                    ));
                    return type_args_err(self);
                }
            },
        };
        self.out.dot_calls.insert(e.id, dc);
        let pmark = self.pending_preds.len();
        let ft = self.value_ref_type(callee, v, fname);
        self.out.expr_types.insert(callee.id, ft.clone());
        let preds: Vec<(Pred, Span, SourceId)> = self.pending_preds.drain(pmark.min(self.pending_preds.len())..).collect();
        self.apply(e, callee, ft, preds, fname.to_string(), Some((bt, base.span)), args, expected)
    }


    /// Apply a function of type `ft` (to `receiver` first, when given).
    #[allow(clippy::too_many_arguments)]
    /// Whether a call's latent row is a function value's own unknown row
    /// (see `apply`). Kept out of `apply`, which recurses once per nested
    /// call: its temporaries would grow every level's frame.
    #[inline(never)]
    fn callee_row_flexible(&self, callee: &Expr, has_receiver: bool, row: &Ty, params: &[Ty]) -> bool {
        let def_callee = has_receiver || matches!(callee.kind, ExprKind::Ctor(_)) || matches!(self.r.res.get(&callee.id), Some(Res::Value(_)));
        let shared_tail = match self.s.zonk(row).row_parts().1 {
            Ty::Var(v) => params.iter().any(|p| {
                let mut hit = false;
                self.s.zonk(p).walk(&mut |t| hit |= *t == Ty::Var(v));
                hit
            }),
            _ => false,
        };
        !def_callee || shared_tail
    }

    fn apply(&mut self, e: &'r Expr, callee: &'r Expr, ft: Ty, callee_preds: Vec<(Pred, Span, SourceId)>, name: String, receiver: Option<(Ty, Span)>, args: &[&'r Expr], expected: Option<&Ty>) -> Ty {
        let nrecv = receiver.is_some() as usize;
        // Calling a first-class continuation runs `resume`.
        let (fz, is_cont) = match self.s.shallow(&ft) {
            Ty::Con(TyCon::Cont, a) if a.len() == 1 => (self.s.shallow(&a[0]), true),
            other => (other, false),
        };
        let (params, ret, row) = match fz {
            Ty::Fn(p, r, row) => (p, *r, *row),
            Ty::Error => {
                for a in args {
                    self.expr(a, None);
                }
                return Ty::Error;
            }
            Ty::Var(_) => {
                let p: Vec<Ty> = (0..args.len() + nrecv).map(|_| self.s.fresh_ty()).collect();
                let r = self.expected_or_fresh(expected);
                let row = self.s.fresh_erow();
                let _ = self.s.unify(&ft, &Ty::Fn(p.clone(), Box::new(r.clone()), Box::new(row.clone())));
                (p, r, row)
            }
            other => {
                let msg = if matches!(callee.kind, ExprKind::Ctor(_)) {
                    format!("`{}` takes no arguments.", name)
                } else {
                    format!("`{}` is a `{}`, not a function, so it can't be called.", name, self.show(&other))
                };
                let d = self.error("E_NOT_A_FUNCTION", callee.span, msg);
                if matches!(e.kind, ExprKind::Binary(BinOp::Pipe, ..)) && matches!(callee.kind, ExprKind::Binary(..)) {
                    d.hint = Some("`|>` binds more loosely than every other operator. To compare the result, write `(x |> f) == y`.".into());
                }
                for a in args {
                    self.expr(a, None);
                }
                return Ty::Error;
            }
        };
        if params.len() != args.len() + nrecv {
            let msg = format!("`{}` takes {} argument(s), but it was given {}.", name, params.len(), args.len() + nrecv);
            let d = self.error("E_ARITY", e.span, msg);
            d.expected = Some(format!("{} argument(s)", params.len()));
            d.actual = Some(format!("{} argument(s)", args.len() + nrecv));
            for a in args {
                self.expr(a, None);
            }
        } else {
            if let Some((rt, rspan)) = &receiver {
                self.unify_at(&params[0], rt, *rspan);
            }
            for (a, p) in args.iter().zip(&params[nrecv..]) {
                self.expr(a, Some(p));
            }
        }
        if params.len() == args.len() + nrecv {
            for (p, _, _) in &callee_preds {
                if let Pred::Send(t) = p {
                    self.send_captures(t, &params[nrecv..], args);
                }
            }
        }
        for (p, sp, src) in callee_preds {
            self.check_pred(&p, sp, src);
        }
        // Only a function value's latent row (a parameter or `let`-bound
        // closure, or any callee that is not a definition: `(p.0)()`,
        // `fs[0]()`, `mk()()`, rc2 Neon HIGH-3) is a genuinely unknown row;
        // a definition's instantiated row is open at use and merely absorbs
        // the ambient row, unless an argument shares it (`apply(p.0)`).
        self.flex_local = self.callee_row_flexible(callee, receiver.is_some(), &row, &params);
        if is_cont {
            // A first-class continuation: excluded only from the regions of
            // the clause it came from; of unknown origin, collected by all.
            let pos = match self.r.res.get(&callee.id) {
                Some(Res::Local(LocalId(b))) => self.cont_pos.get(b).copied(),
                _ => None,
            };
            self.collect_from(&row, e.span, pos);
        }
        self.use_effects_at(&row, e.span, &name, Some(e.id), !is_cont);
        self.flex_local = false;
        if matches!(self.s.shallow(&ret), Ty::Con(TyCon::Never, _)) {
            // A call that never returns (an operation `-> Never`) fits any type.
            self.diverging.insert(e.id);
            return self.expected_or_fresh(expected);
        }
        ret
    }


    fn lambda(&mut self, params: &'r [Param], body: &'r Block, expected: Option<&Ty>) -> Ty {
        let exp = match expected.map(|t| self.s.shallow(t)) {
            Some(Ty::Fn(p, r, row)) if p.len() == params.len() => Some((p, *r, *row)),
            _ => None,
        };
        let mut ptys = Vec::new();
        for (i, p) in params.iter().enumerate() {
            let t = match (&p.ty, &exp) {
                (Some(te), Some((ep, _, _))) => {
                    let ann = self.texpr_local(te);
                    self.unify_at(&ep[i], &ann, p.span);
                    ann
                }
                (Some(te), None) => self.texpr_local(te),
                (None, Some((ep, _, _))) => ep[i].clone(),
                (None, None) => self.s.fresh_ty(),
            };
            ptys.push(t);
        }
        let (ret, row) = match &exp {
            Some((_, r, row)) => (r.clone(), row.clone()),
            None => (self.s.fresh_ty(), self.s.fresh_erow()),
        };
        let saved = std::mem::replace(&mut self.ambient, row.clone());
        // A delayed body is its own `OneShot` world (audit H2): creating a
        // thunk performs nothing; calling it collects its latent row.
        let outer_collectors = std::mem::take(&mut self.collectors);
        self.ctx.push(EffCtx::Lambda);
        let mark = self.scope.len();
        for (p, t) in params.iter().zip(&ptys) {
            self.bind(p.id, &p.name, t.clone());
            if let Some(pat) = &p.pat {
                self.param_pat(pat, t);
            }
        }
        self.ret_stack.push(ret.clone());
        self.block(body, Some(&ret));
        self.ret_stack.pop();
        self.scope.truncate(mark);
        self.ctx.pop();
        self.collectors = outer_collectors;
        self.ambient = saved;
        Ty::Fn(ptys, Box::new(ret), Box::new(row))
    }

    pub(super) fn block(&mut self, b: &'r Block, expected: Option<&Ty>) -> Ty {
        self.block_from(b, 0, expected)
    }

    pub(super) fn block_from(&mut self, b: &'r Block, start: usize, expected: Option<&Ty>) -> Ty {
        // TT-2B: the scopes of the captured `var`s this block declares end
        // with it.
        let vmark = self.var_scopes.len();
        let t = self.block_stmts(b, start, expected);
        self.close_var_scopes(vmark, &t);
        t
    }

    fn block_stmts(&mut self, b: &'r Block, start: usize, expected: Option<&Ty>) -> Ty {
        let mark = self.scope.len();
        for i in start..b.stmts.len() {
            match &b.stmts[i] {
                Stmt::Let { pat, ty, value, .. } => {
                    let t = match ty {
                        Some(te) => {
                            let ann = self.texpr_local(te);
                            self.expr(value, Some(&ann));
                            ann
                        }
                        None => self.expr(value, None),
                    };
                    self.pat(pat, &t);
                    if let PatKind::Var(_) = &pat.kind {
                        self.let_values.insert(pat.id, value);
                    }
                    if let (PatKind::Var(_), ExprKind::Var(_)) = (&pat.kind, &value.kind) {
                        if let Some(Res::Local(LocalId(b))) = self.r.res.get(&value.id) {
                            if let Some(p) = self.cont_pos.get(b).copied() {
                                self.cont_pos.insert(pat.id, p);
                            }
                        }
                    }
                    if !pat.is_irrefutable_syntax() {
                        self.irrefutable.push(PendingIrrefutable { pat, ty: t, ambient: self.ambient.clone(), ctx: self.ctx.last().cloned(), source: self.source, div: self.div_ctx(), what: "let" });
                    }
                }
                Stmt::With { pat, expr, .. } => {
                    let t = self.with_stmt(expr, pat.as_ref(), b, i + 1, expected);
                    self.scope.truncate(mark);
                    return t;
                }
                Stmt::Var { id, name, ty, value, span, .. } => {
                    let t = match ty {
                        Some(te) => {
                            let ann = self.texpr_local(te);
                            self.expr(value, Some(&ann));
                            ann
                        }
                        None => self.expr(value, None),
                    };
                    if self.r.captured_vars.contains(id) {
                        self.open_var_scope(*id, name, *span, &t);
                    }
                    self.bind(*id, name, t);
                }
                Stmt::Assign { target, op, value, span } => self.assign(target, *op, value, *span),
                Stmt::Fn(f) => self.local_fn(f),
                Stmt::Expr(x) => {
                    let t = self.expr(x, None);
                    self.unused.push((t, x.span, self.source));
                }
            }
        }
        let t = match &b.tail {
            Some(t) => self.expr(t, expected),
            None => {
                if let Some(exp) = expected {
                    let span = b.stmts.last().map(|s| s.span()).unwrap_or(b.span);
                    let saved = self.s.clone();
                    if self.s.unify(exp, &Ty::unit()).is_err() {
                        self.s = saved;
                        let want = self.show(exp);
                        if matches!(b.stmts.last(), Some(Stmt::Expr(_))) {
                            let msg = format!("This block ends with `;`, so it produces `()`, but `{want}` is expected.");
                            self.error("E_TYPE_MISMATCH", span, msg).hint = Some("Remove the final `;` to return the last expression.".into());
                        } else {
                            let msg = format!("This block has no final expression, so it produces `()`, but `{want}` is expected.");
                            self.error("E_TYPE_MISMATCH", span, msg).hint = Some(format!("End the block with an expression of type `{want}`."));
                        }
                    }
                }
                Ty::unit()
            }
        };
        self.scope.truncate(mark);
        t
    }

    /// `x = v`, `x op= v` and place assignments `xs[i].f = v`: the place's
    /// type is read through its segments (fields, then `IndexSet` indexing).
    fn assign(&mut self, target: &'r Place, op: Option<AssignOp>, value: &'r Expr, span: Span) {
        let r = self.r;
        let mut cur = match r.res.get(&target.id) {
            Some(Res::Local(LocalId(b))) => {
                if self.var_rows.contains_key(b) {
                    self.use_var_state(*b, &target.name, target.name_span);
                }
                self.out.binder_types.get(b).cloned().unwrap_or(Ty::Error)
            }
            _ => Ty::Error,
        };
        let mut place_span = target.name_span;
        for seg in &target.segs {
            cur = match seg {
                PlaceSeg::Field(n, sp) => {
                    place_span = Span { start: place_span.start, end: sp.end, ..place_span };
                    if self.s.shallow(&cur) == Ty::Error {
                        Ty::Error
                    } else {
                        self.field_access(&cur, n, *sp).unwrap_or(Ty::Error)
                    }
                }
                PlaceSeg::Index(ix) => {
                    let t = self.index_at(Span { start: place_span.start, end: ix.span.end, ..place_span }, &cur, place_span, ix, None, true);
                    place_span = Span { start: place_span.start, end: ix.span.end + 1, ..place_span };
                    t
                }
            };
        }
        self.expr(value, Some(&cur));
        if let Some(op) = op {
            let (trn, bop) = match op {
                AssignOp::Add => ("Add", BinOp::Add),
                AssignOp::Sub => ("Sub", BinOp::Sub),
                AssignOp::Mul => ("Mul", BinOp::Mul),
                AssignOp::Div => ("Div", BinOp::Div),
            };
            if let Some(tr) = r.trait_named(trn) {
                self.wanted.push(Wanted { tr, ty: cur, span, source: self.source, origin: Origin::Compound { op: bop, span } });
            }
        }
    }


    fn local_fn(&mut self, f: &'r FnDecl) {
        let n0 = self.s.var_count();
        let (was_active, mark) = self.s.trail_start();
        // The local `fn`'s own annotation variables (`fn id(x: a) -> a`) are
        // in scope in its signature and body only, not in the rest of the
        // enclosing block.
        let outer_tvs = self.tvs.clone();
        let params: Vec<Ty> = f
            .params
            .iter()
            .map(|p| match &p.ty {
                Some(t) => self.texpr(t),
                None => self.s.fresh_ty(),
            })
            .collect();
        let (ret, row) = match &f.ret {
            Some(t) => {
                let ret = self.texpr(t);
                let row = match &f.row {
                    Some(rw) => {
                        let mut scope = std::mem::take(&mut self.tvs);
                        let r = self.row_in(rw, self.module, &mut scope, Mode::Flex);
                        self.tvs = scope;
                        r
                    }
                    None => Ty::RowEmpty,
                };
                (ret, row)
            }
            None => (self.s.fresh_ty(), self.s.fresh_erow()),
        };
        // TT-2B: a local `fn` with a declared row uses the scoped state of
        // the captured `var`s it touches implicitly (`LocalState` can't be
        // written).
        let row = if f.ret.is_some() {
            self.var_rows_used_in(f).into_iter().fold(row, |acc, vr| match vr {
                Ty::RowExt(l, a, _) => Ty::RowExt(l, a, Box::new(acc)),
                _ => acc,
            })
        } else {
            row
        };
        // Hidden `Diverge`: an unmarked local `fn` may diverge.
        let row = if f.is_total { row } else { Ty::RowExt(DIVERGE.into(), vec![], Box::new(row)) };
        let fty = Ty::Fn(params.clone(), Box::new(ret.clone()), Box::new(row.clone()));
        self.bind(f.id, &f.name, fty.clone());
        self.local_fn_bodies.insert(f.id, &f.body);
        let saved = std::mem::replace(&mut self.ambient, row);
        let outer_collectors = std::mem::take(&mut self.collectors);
        let rows_mark = self.deferred_rows.len();
        let tails_mark = self.oneshot_tails.len();
        self.ctx.push(EffCtx::Fn { name: f.name.clone(), ret_end: f.ret.as_ref().map(|t| t.span().end), row: f.row.clone(), local: true });
        self.fn_body(f, &params, &ret, DivKey::Local(f.id));
        // The local `fn`'s own row is generalized below: close its deferred
        // row obligations first.
        self.close_oneshot_tails(tails_mark);
        self.close_deferred_rows(rows_mark);
        self.ctx.pop();
        self.collectors = outer_collectors;
        self.ambient = saved;
        self.tvs = outer_tvs;
        self.resolve_tail_goals();
        self.generalize_local(f, &fty, n0, mark);
        self.s.trail_end(was_active);
    }

    /// Let-generalization of a local `fn` (review S13): quantify the
    /// variables its type introduced that nothing outside it can still
    /// constrain. A variable is kept monomorphic if it escaped into an older
    /// type (an older variable was bound to a type mentioning it: a capture,
    /// the enclosing effect row, a handler's types), if a pending trait
    /// constraint mentions it (generalizing that would need a dictionary),
    /// or if a named type variable of the enclosing definition refers to it.
    fn generalize_local(&mut self, f: &'r FnDecl, fty: &Ty, n0: u32, mark: usize) {
        self.solve();
        if self.s.is_too_large() {
            // A type already blew up in this group (review F1): keep the
            // rest monomorphic so it cannot keep growing.
            return;
        }
        let ty = self.s.zonk(fty);
        let mut fv = Vec::new();
        self.s.free_vars(&ty, &mut fv);
        fv.retain(|v| *v >= n0);
        if fv.is_empty() {
            return;
        }
        let mut esc: Vec<u32> = Vec::new();
        let older: Vec<u32> = self.s.trail_since(mark).iter().copied().filter(|u| *u < n0).collect::<HashSet<u32>>().into_iter().collect();
        for u in older {
            self.s.free_vars(&Ty::Var(u), &mut esc);
        }
        for w in &self.wanted {
            self.s.free_vars(&w.ty, &mut esc);
        }
        // A literal's type is settled (defaulted) with its definition, never
        // generalized.
        for g in &self.lit_goals {
            self.s.free_vars(&g.ty, &mut esc);
        }
        for t in self.tvs.values() {
            self.s.free_vars(t, &mut esc);
        }
        let esc: HashSet<u32> = esc.into_iter().collect();
        fv.retain(|v| !esc.contains(v));
        if !fv.is_empty() {
            self.out.local_schemes.insert(f.id, fv);
        }
    }

    /// The type of a use of local binder `b`: a generalized local `fn` is
    /// instantiated with fresh variables (recorded for lowering).
    fn local_use(&mut self, e: &'r Expr, b: NodeId) -> Ty {
        let Some(t) = self.out.binder_types.get(&b).cloned() else { return Ty::Error };
        let Some(gens) = self.out.local_schemes.get(&b).cloned() else { return t };
        if self.s.is_too_large() {
            return Ty::Error;
        }
        let fresh: Vec<Ty> = gens.iter().map(|v| self.s.fresh(self.s.var_kind(*v))).collect();
        let z = self.s.zonk(&t);
        let inst = z.map_vars(&mut |x| match x {
            Ty::Var(v) => gens.iter().position(|g| g == v).map(|i| fresh[i].clone()),
            _ => None,
        });
        self.generic_uses.extend(gens.into_iter().zip(fresh.iter().cloned()).map(|(v, a)| (Ty::Var(v), a, e.span, self.source)));
        self.out.local_insts.insert(e.id, fresh);
        inst
    }


    // -----------------------------------------------------------------------
    // Patterns

    pub(super) fn pat(&mut self, p: &'r Pat, expected: &Ty) {
        let r = self.r;
        self.out.pat_types.insert(p.id, expected.clone());
        match &p.kind {
            PatKind::Wild => {}
            PatKind::Var(n) => self.bind(p.id, n, expected.clone()),
            PatKind::As(n, inner) => {
                self.bind(p.id, n, expected.clone());
                self.pat(inner, expected);
            }
            PatKind::Int(_) => {
                self.unify_at(expected, &Ty::int(), p.span);
            }
            PatKind::Float(_) => {
                self.unify_at(expected, &Ty::float(), p.span);
            }
            PatKind::Str(_) => {
                self.unify_at(expected, &Ty::string(), p.span);
            }
            PatKind::Bool(_) => {
                self.unify_at(expected, &Ty::bool(), p.span);
            }
            PatKind::Unit => {
                self.unify_at(expected, &Ty::unit(), p.span);
            }
            PatKind::Ctor(path, args) => {
                let Some(c) = r.pat_ctor.get(&p.id).copied() else {
                    for a in args {
                        self.pat(a, &Ty::Error);
                    }
                    return;
                };
                let sc = self.out.ctor_schemes[c.index()].clone();
                let targs: Vec<Ty> = sc.kinds.iter().map(|k| self.s.fresh(*k)).collect();
                let (fields, result) = match sc.ty.instantiate(&targs) {
                    Ty::Fn(f, res, _) => (f, *res),
                    other => (vec![], other),
                };
                self.unify_at(expected, &result, p.span);
                if fields.len() != args.len() {
                    let msg = format!("The constructor `{}` has {} field(s), but this pattern has {}.", path.to_text(), fields.len(), args.len());
                    self.error("E_ARITY", p.span, msg);
                    for a in args {
                        self.pat(a, &Ty::Error);
                    }
                    return;
                }
                for (a, f) in args.iter().zip(&fields) {
                    self.pat(a, f);
                }
            }
            PatKind::Struct(_, fields, _) => {
                let Some(c) = r.pat_ctor.get(&p.id).copied() else {
                    for (name, sub, id) in fields {
                        match sub {
                            Some(sp) => self.pat(sp, &Ty::Error),
                            None => self.bind(*id, name, Ty::Error),
                        }
                    }
                    return;
                };
                let sc = self.out.ctor_schemes[c.index()].clone();
                let targs: Vec<Ty> = sc.kinds.iter().map(|k| self.s.fresh(*k)).collect();
                let (ftys, result) = match sc.ty.instantiate(&targs) {
                    Ty::Fn(f, res, _) => (f, *res),
                    other => (vec![], other),
                };
                self.unify_at(expected, &result, p.span);
                let names = r.ctor(c).field_names.clone().unwrap_or_default();
                for (name, sub, id) in fields {
                    let t = names.iter().position(|n| n == name).and_then(|i| ftys.get(i).cloned()).unwrap_or(Ty::Error);
                    match sub {
                        Some(sp) => self.pat(sp, &t),
                        None => self.bind(*id, name, t),
                    }
                }
            }
            PatKind::Tuple(items) => {
                let tys: Vec<Ty> = items.iter().map(|_| self.s.fresh_ty()).collect();
                self.unify_at(expected, &Ty::Tuple(tys.clone()), p.span);
                for (i, t) in items.iter().zip(&tys) {
                    self.pat(i, t);
                }
            }
            PatKind::Record(fields, rest) => {
                let tail = if *rest { self.s.fresh_rrow() } else { Ty::RowEmpty };
                let tys: Vec<Ty> = fields.iter().map(|_| self.s.fresh_ty()).collect();
                let labels = fields.iter().zip(&tys).map(|((n, _, _), t)| (field_label(n), vec![t.clone()])).collect();
                self.unify_at(expected, &Ty::Record(Box::new(Ty::row(labels, tail))), p.span);
                for ((name, sub, id), t) in fields.iter().zip(&tys) {
                    match sub {
                        Some(sp) => self.pat(sp, t),
                        None => self.bind(*id, name, t.clone()),
                    }
                }
            }
        }
    }

}


/// A side-effect-free expression built from names, literals, field and
/// index reads and arithmetic (`x`, `p.x`, `xs[i] * 2.0`): comparing two
/// textually equal ones compares a value with itself.
fn is_pure_path(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Var(_) | ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Bool(_) => true,
        ExprKind::Field(b, _, _) => is_pure_path(b),
        ExprKind::Index(b, i) => is_pure_path(b) && is_pure_path(i),
        ExprKind::Unary(_, x) => is_pure_path(x),
        ExprKind::Binary(op, a, b) => !matches!(op, BinOp::Pipe) && is_pure_path(a) && is_pure_path(b),
        _ => false,
    }
}
