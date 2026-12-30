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
use super::effects::Captures;
use super::{ArgSource, DefaultArg, DotCall, EffCtx, HoleRec, Infer, Inst, LitGoal, Mode, Origin, PendingIrrefutable, PendingMatch, Role, Site, Target, Wanted};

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


/// Builtins the checker types only at a direct call with all their
/// arguments: their scheme cannot say what they open or what they need
/// to see, so a first-class use would bypass the check.
#[derive(Clone, Copy)]
enum CallOnly {
    /// `tensor::sized`, `refine_shape`, `window`: a fresh index set.
    TensorSet,
    /// `fs::open_read_dir`, `open_write_dir`: a scoped capability.
    DirCap,
    /// `device::open` and kin: a session handle with no surface type.
    Device,
    /// `ffi::close`: its argument must be a foreign handle.
    FfiClose,
}

/// The call-only family of a builtin, with the arity of its call.
fn call_only(bf: &BuiltinFn) -> Option<(CallOnly, usize)> {
    Some(match (bf.module?, bf.name) {
        ("tensor", "sized") => (CallOnly::TensorSet, 2),
        ("tensor", "refine_shape") => (CallOnly::TensorSet, 3),
        ("tensor", "window") => (CallOnly::TensorSet, 4),
        ("fs", "open_read_dir" | "open_write_dir") => (CallOnly::DirCap, 2),
        ("device", n) if crate::resolve::is_device_op(bf.module, n) => (CallOnly::Device, if matches!(n, "sync" | "info") { 1 } else { 2 }),
        ("ffi", "close") => (CallOnly::FfiClose, 1),
        _ => return None,
    })
}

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

    /// A fresh rigid variable `name` that marks a scope (a device session, a
    /// named handler, an opened directory, a captured `var`): it stands for
    /// no value, which [`Typed::scope_vars`] records for lowering.
    pub(super) fn scope_var(&mut self, name: &str) -> Ty {
        let sk = self.s.fresh_rigid(name, Kind::Type);
        if let Ty::Rigid(v) = sk {
            self.out.scope_vars.insert(v);
        }
        sk
    }

    pub(super) fn expected_or_fresh(&mut self, expected: Option<&Ty>) -> Ty {
        match expected {
            Some(t) => t.clone(),
            None => self.s.fresh_ty(),
        }
    }

    fn value_ref_type(&mut self, e: &'r Expr, v: ValueRef, name: &str, direct_call: bool) -> Ty {
        let r = self.r;
        let mut use_args = Vec::new();
        let ty = match v {
            ValueRef::Def(d) => return self.def_ref_type(e.id, e.span, d, name, direct_call),
            ValueRef::Ctor(c) => {
                let sc = self.out.ctor_schemes[c.index()].clone();
                let (t, args) = self.instantiate_with_args(&sc, e.span, name, true, Some((e.id, None)));
                self.out.extra_inst_args.insert(e.id, args);
                t
            }
            ValueRef::Op(o) => {
                let eff = r.op(o).effect;
                if r.effect(eff).is_cap {
                    let msg = format!("`{}` is an operation of the capability effect `{}`, so it is performed through a named handler: `h.{}(...)`.", name, r.effect(eff).name, r.op(o).name);
                    self.error("E_CAP_OPERATION", e.span, msg).hint = Some(format!("Handle `{}` with `handle ... as h {{ ... }}` and call `h.{}(...)` inside.", r.effect(eff).name, r.op(o).name));
                }
                let sc = self.out.op_schemes[o.index()].clone();
                let args: Vec<Ty> = sc.kinds.iter().map(|k| self.s.fresh(*k)).collect();
                for p in &sc.preds {
                    self.pending_preds.push((p.map(&mut |t| t.instantiate(&args)), e.span, self.source));
                }
                let ty = sc.ty.instantiate(&args);
                use_args = args;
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
                let bf = &r.builtins[b.index()];
                if let Some((kind, _)) = call_only(bf) {
                    self.call_only_value(e, bf, kind);
                    self.out.insts.insert(e.id, Inst { target: Target::Value(v), ty: Ty::Error, args: vec![] });
                    return Ty::Error;
                }
                if bf.module == Some("tensor") {
                    self.tensor_sites.push((e.id, e.span, self.source));
                }
                let sc = self.out.builtin_schemes[b.index()].clone();
                // The prelude's `show` and `cmp` call the trait methods.
                let calls = match (bf.module, bf.name) {
                    (None, "show") => r.trait_named("Show").map(|t| (t, "show")),
                    (None, "cmp") => r.trait_named("Ord").map(|t| (t, "cmp")),
                    _ => None,
                };
                let method = calls.and_then(|(t, m)| match self.method_role(t, m) {
                    Role::Method(t, i) => Some((t, i)),
                    Role::Dict => None,
                });
                let (t, args) = self.instantiate_with_args(&sc, e.span, name, true, Some((e.id, method)));
                self.out.extra_inst_args.insert(e.id, args);
                t
            }
            ValueRef::Method(t, i) => {
                let sc = self.out.method_schemes.get(&(t, i)).cloned().unwrap_or_else(|| Scheme::mono(Ty::Error));
                let (t, args) = self.instantiate_with_args(&sc, e.span, name, true, Some((e.id, Some((t, i)))));
                use_args = args;
                t
            }
        };
        self.out.insts.insert(e.id, Inst { target: Target::Value(v), ty: ty.clone(), args: use_args });
        ty
    }

    /// The type of a reference (node `id`) to definition `d`, instantiated
    /// and recorded like any use of it.
    fn def_ref_type(&mut self, id: NodeId, span: Span, d: DefId, name: &str, direct_call: bool) -> Ty {
        let r = self.r;
        let mut use_args = Vec::new();
        if self.sigs.get(&d).is_some_and(|s| s.div_infer) && !self.needs_div.contains(&d) {
            self.scc_div_uses.push(super::PendingSccDivUse {
                target: d,
                expr_id: id,
                span,
                source: self.source,
                ambient: self.ambient.clone(),
                ctx: self.ctx.last().cloned(),
                div: self.div_ctx(),
                is_call: false,
            });
        }
        let ty = if let Some(sc) = self.out.schemes.get(&d).cloned() {
            let open = matches!(r.def(d).kind, DefKind::Fn | DefKind::ImplMethod);
            let (t, args) = self.instantiate_with_args(&sc, span, name, open, Some((id, None)));
            // Annotated schemes can be referenced before their bodies.
            if let Some(vars) = self.out.generic_vars.get(&d).or_else(|| self.pre_schemes.get(&d).map(|(_, vs)| vs)) {
                self.generic_uses.push(super::tensor::GenericUse { subst: vars.iter().cloned().zip(args.iter().cloned()).collect(), span, source: self.source });
            }
            use_args = args;
            if direct_call {
                self.certified_call(id, d, t)
            } else {
                t
            }
        } else if let Some(t) = self.mono.get(&d).cloned() {
            if r.def(d).kind == DefKind::Fn {
                self.group_uses.push(super::GroupUse { id, target: d, caller: self.def, span, source: self.source });
            }
            t
        } else if let Some(t) = self.out.def_types.get(&d).cloned() {
            t
        } else {
            // Every definition a body can select is inferred before it, or
            // with it: the edge that says so is missing from the graph.
            self.error("E_INTERNAL", span, format!("internal compiler error: `{name}` is used here before its type is known, so this use can't be checked."));
            Ty::Error
        };
        if let Some(&w) = self.unsync_wrappers.get(&super::UnsyncOwner::Def(d)) {
            self.note_unsync(&ty, w);
        }
        if self.current_scc.contains(&d) && r.def(d).kind == DefKind::Fn && !ty.row_parts_fn_has(FOREIGN_UNSYNC) {
            self.unsync_early.insert(id, super::UnsyncOwner::Def(d));
        }
        self.out.insts.insert(id, Inst { target: Target::Value(ValueRef::Def(d)), ty: ty.clone(), args: use_args });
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
                    let _ = self.resume_in_contract(b, e.span, false);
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
                    self.local_use(e, b, &p.to_text())
                }
                Some(Res::Value(v)) => self.value_ref_type(e, v, &p.to_text(), false),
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
                let t = self.field_access(&bt, name, *nspan);
                // A struct, record or tuple field is a part of the value.
                if t.is_some() {
                    self.out.part_reads.insert(e.id);
                }
                t.unwrap_or(Ty::Error)
            }
            ExprKind::Index(base, idx) => {
                let t = self.index(e, base, idx, expected, false);
                if !self.out.expr_types.get(&base.id).is_some_and(|b| matches!(self.s.zonk(b), Ty::Con(TyCon::Array, _))) {
                    self.check_contract_operands(e.span, &[base, idx]);
                }
                t
            }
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
                // `-128` is the literal -128 (the lowering folds it so), so
                // its goal is checked at that value and blamed on `-128`.
                if let Some(g) = self.lit_goals.last_mut().filter(|g| g.id == x.id && !g.float) {
                    g.int_val = g.int_val.and_then(i64::checked_neg);
                    g.span = e.span;
                }
                self.trait_op(e, "Neg", 0, &t, Origin::BinOp { op: BinOp::Sub, expr: e.span, lhs: x.span, rhs: x.span });
                self.check_contract_operands(e.span, &[x]);
                t
            }
            ExprKind::Binary(op, l, rhs) => {
                let t = self.binary(e, *op, l, rhs, expected);
                self.check_contract_operands(e.span, &[l, rhs]);
                t
            }
            ExprKind::Lambda(params, body) => {
                self.closed_arg = self.closed_args.remove(&e.id);
                let t = self.lambda(e.id, params, body, expected);
                self.closed_arg = None;
                t
            }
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
                let t = self.texpr_local(te, Some(super::WrittenKey::Ascribe(e.id)));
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
                self.contract_marks.push((self.scope.len(), self.active_conts.len()));
                self.ctx.push(EffCtx::Assert("assert"));
                self.callable_stack.push(super::LoopOwner::Check(x.id));
                self.expr(x, Some(&Ty::bool()));
                self.callable_stack.pop();
                self.ctx.pop();
                self.contract_marks.pop();
                self.assert_outer_ambient.pop();
                self.ambient = saved;
                Ty::unit()
            }
            // `"x = {x}"`: every interpolated value must be `Display`.
            ExprKind::Interp(parts) => {
                let disp = r.trait_named("Display");
                for p in parts {
                    if let InterpPart::Expr { expr: x, spec } = p {
                        if let Some(spec) = spec {
                            self.fmt_spec_sites.push((x, spec, self.source));
                        }
                        let t = self.expr(x, None);
                        self.check_contract_operands(x.span, &[x]);
                        if let Some(d) = disp {
                            let site = self.site(x.id, UseAt::Interp, self.method_role(d, "display"));
                            self.wanted.push(Wanted { tr: d, ty: t, span: x.span, source: self.source, def: self.def, origin: Origin::Phrase("string interpolation"), site, spent: Default::default() });
                        }
                    }
                }
                Ty::string()
            }
            ExprKind::For { pat, iter, body } => self.for_expr(e, pat, iter, body),
            ExprKind::While { cond, body } => {
                self.require_div(
                    super::LoopKind::While,
                    "A `while` loop might run forever.",
                    e.span,
                    "replace the `while` loop with a `for` over a finite collection or `range(...)`, or with a recursive `total fn` that has a `decreases` measure",
                );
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
            ExprKind::StructLit { path, base, fields, .. } => {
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
                self.record_type_ref(self.module, path.span, TypeRef::Type(tid));
                let kinds = self.out.ctor_schemes[c.index()].kinds.clone();
                let args: Vec<Ty> = match expected.map(|t| self.s.shallow(t)) {
                    Some(Ty::Con(TyCon::Adt(t), a)) if t == tid && a.len() == kinds.len() => a,
                    _ => kinds.iter().map(|k| self.s.fresh(*k)).collect(),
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
                    let site = self.site(e.id, UseAt::Expr, Role::Dict);
                    self.wanted.push(Wanted { tr: o, ty: k.clone(), span: e.span, source: self.source, def: self.def, origin: Origin::Phrase("a dict literal"), site, spent: Default::default() });
                }
                Ty::Con(TyCon::Adt(tid), vec![k, v])
            }
            ExprKind::Resume(args) => self.resume_expr(e, args),
        }
    }


    /// Kept out of `expr_inner` so its deeply recursive debug frame stays small.
    #[inline(never)]
    fn for_expr(&mut self, e: &'r Expr, pat: &'r Pat, iter: &'r Expr, body: &'r Block) -> Ty {
        let it = self.expr(iter, None);
        let item = self.s.fresh_ty();
        if let Some(tr) = self.r.trait_named("Iterable") {
            let site = self.site(e.id, UseAt::Expr, Role::Dict);
            self.wanted.push(Wanted { tr, ty: it.clone(), span: iter.span, source: self.source, def: self.def, origin: Origin::Phrase("`for`"), site, spent: Default::default() });
            if !self.solve_assoc(tr, &it, "Item", &item, iter.span) {
                self.assoc_deferred.push((Pred::AssocEq(tr, it.clone(), "Item".into(), item.clone()), iter.span, self.source, self.def));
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
                // D2: projecting a field from a negatively recursive type
                // destructures it just like `match` or `let`, so it may diverge.
                if self.out.negative_types.contains(&tid) {
                    let amb = self.ambient.clone();
                    let ctx = self.ctx.last().cloned();
                    let div = self.div_ctx();
                    self.d2_div(tid, nspan, &amb, &ctx, div);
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
        if !set {
            self.element_reads.push((e.id, bt.clone()));
        }
        let role = match self.r.trait_named("Index") {
            Some(tr) if !set => self.method_role(tr, "index"),
            _ => Role::Dict,
        };
        let site = self.site(e.id, UseAt::Expr, role);
        self.index_at(e.span, &bt, base.span, idx, expected, set, false, site)
    }

    /// With `read`, a `set` also reads the element (`a[i] += 1`, `a[i][j] = v`).
    #[allow(clippy::too_many_arguments)]
    fn index_at(&mut self, span: Span, bt: &Ty, base_span: Span, idx: &'r Expr, expected: Option<&Ty>, set: bool, read: bool, site: Option<Site>) -> Ty {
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
        self.wanted.push(Wanted { tr, ty: bt.clone(), span, source: self.source, def: self.def, origin: Origin::Phrase("indexing with `[...]`"), site, spent: Default::default() });
        let index_tr = r.trait_named("Index").unwrap_or(tr);
        if set && read && index_tr != tr {
            let site = site.map(|s| Site { role: Role::Dict, ..s });
            self.wanted.push(Wanted { tr: index_tr, ty: bt.clone(), span, source: self.source, def: self.def, origin: Origin::Phrase("indexing with `[...]`"), site, spent: Default::default() });
        }
        let key = self.s.fresh_ty();
        let val = self.expected_or_fresh(expected);
        for (n, out) in [("Key", &key), ("Val", &val)] {
            if !self.solve_assoc(index_tr, bt, n, out, span) {
                self.assoc_deferred.push((Pred::AssocEq(index_tr, bt.clone(), n.into(), out.clone()), span, self.source, self.def));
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
        let int_val = match e.kind {
            ExprKind::Int(n) => Some(n),
            _ => None,
        };
        match self.s.shallow(exp) {
            Ty::Con(TyCon::Int, _) if !float => base,
            Ty::Con(TyCon::Float, _) if float => base,
            Ty::Error => base,
            // v0.8: an index literal at `Fin[n]` (range-checked at the end).
            t @ Ty::Con(TyCon::Fin(_), _) if !float => {
                self.lit_goals.push(LitGoal { id: e.id, ty: t.clone(), float, int_val, span: e.span, source: self.source });
                t
            }
            // Another numeric scalar: a builtin conversion (`1` at `Float`).
            t @ Ty::Con(c, _) if c.is_numeric() && (!float || c.is_float()) => {
                self.lit_goals.push(LitGoal { id: e.id, ty: t.clone(), float, int_val, span: e.span, source: self.source });
                t
            }
            // A data type with a `FromInt`/`FromFloat` impl.
            t @ Ty::Con(TyCon::Adt(_), _) => {
                let tr = self.r.trait_named(if float { "FromFloat" } else { "FromInt" });
                if tr.is_some_and(|tr| self.has_instance(tr, &t)) {
                    self.lit_goals.push(LitGoal { id: e.id, ty: t.clone(), float, int_val, span: e.span, source: self.source });
                    t
                } else {
                    base
                }
            }
            // A type parameter: converted through its `FromInt`/`FromFloat`
            // bound (without one, `finish_literals` reports the mismatch
            // and suggests the bound).
            t @ Ty::Rigid(_) => {
                self.lit_goals.push(LitGoal { id: e.id, ty: t.clone(), float, int_val, span: e.span, source: self.source });
                t
            }
            Ty::Var(_) if self.op_literal == Some(e.id) => {
                let t = self.s.fresh_ty();
                self.lit_goals.push(LitGoal { id: e.id, ty: t.clone(), float, int_val, span: e.span, source: self.source });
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
        let mut proved = super::solve::Proved::new();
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
                match g.int_val.and_then(|v| u64::try_from(v).ok()) {
                    Some(k) if k < *n => {}
                    _ => {
                        let shown = g.int_val.map(|v| v.to_string()).unwrap_or_else(|| self.slice(g.span).trim().to_string());
                        let msg = if *n == 0 {
                            format!("The index `{}` is out of range: `Fin[0]` has no valid indices (a tensor over it is empty).", shown)
                        } else {
                            format!("The index `{}` is out of range for `Fin[{}]` (valid indices are 0 to {}).", shown, n, n - 1)
                        };
                        self.error("E_INDEX_OUT_OF_RANGE", g.span, msg);
                    }
                }
                continue;
            }
            // An integer literal at a fixed-width integer type must fit it.
            if let (Ty::Con(c, _), false) = (&t, g.float) {
                if let Some((lo, hi)) = c.int_range() {
                    if !g.int_val.is_some_and(|v| (lo..=hi).contains(&i128::from(v))) {
                        let (shown, name) = (self.slice(g.span).trim().to_string(), self.show(&t));
                        let msg = format!("The number `{}` does not fit in `{}` ({} ranges from {} to {}).", shown, name, name, lo, hi);
                        let d = self.error("E_INT_LITERAL_RANGE", g.span, msg);
                        d.hint = Some(format!("Use a number from {} to {}, or give the value a wider type such as `Int`.", lo, hi));
                    }
                }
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
            self.out.insts.insert(g.id, Inst { target: Target::Value(ValueRef::Method(tr, 0)), ty: Ty::Fn(vec![lit_ty], Box::new(t.clone()), Box::new(Ty::RowEmpty)), args: vec![t.clone()] });
            let what = if g.float { "this float literal" } else { "this integer literal" };
            let site = self.site(g.id, UseAt::Expr, Role::Method(tr, 0));
            self.solve_one(Wanted { tr, ty: t, span: g.span, source: g.source, def: self.def, origin: Origin::Phrase(what), site, spent: Default::default() }, &mut residual, &mut proved);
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
        self.out.insts.insert(e.id, Inst { target: Target::Value(ValueRef::Method(tr, method)), ty: fty, args: vec![t.clone()] });
        let site = self.site(e.id, UseAt::Expr, Role::Method(tr, method));
        self.wanted.push(Wanted { tr, ty: t.clone(), span: e.span, source: self.source, def: self.def, origin, site, spent: Default::default() });
    }

    /// Check both operands of a binary operator at type `t`. With
    /// `literals_open`, a numeric literal operand takes its type from the
    /// other operand, whichever is written first (`k <= 0` with a `Float`
    /// `k`, `0 <= k`, `1 + x`), and is `Int` or `Float` only if nothing
    /// decides it.
    fn operands_at(&mut self, l: &'r Expr, rhs: &'r Expr, t: &Ty, literals_open: bool) {
        let goals_before = self.lit_goals.len();
        let mut goals_after_l = goals_before;
        for (k, x) in [l, rhs].into_iter().enumerate() {
            if literals_open && is_num_literal(x) {
                self.op_literal = Some(x.id);
            }
            self.expr(x, Some(t));
            self.op_literal = None;
            if k == 0 {
                goals_after_l = self.lit_goals.len();
            }
        }
        // `1 + "a"`: the literal left operand stayed open and the right one
        // made it a non-number. Blame the right operand, as when the literal
        // was `Int` outright. (rc2, Neon H1: the goal must be the left
        // operand's own, not one the right operand pushed, such as the index
        // of `2.0 * v[1]`.)
        if literals_open && is_num_literal(l) && !is_num_literal(rhs) && goals_after_l == goals_before + 1 {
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
                let lt = self.s.fresh_ty();
                self.operands_at(l, rhs, &lt, true);
                if matches!(l.kind, ExprKind::Unary(UnOp::Not, _)) && self.diags.len() > mark && self.slice(l.span).starts_with("not") {
                    if let Some(d) = self.diags[mark..].iter_mut().find(|d| d.code == "E_TYPE_MISMATCH" && d.hint.is_none()) {
                        d.hint = Some("`not` binds before comparisons. To negate the comparison, write `not (a == b)`.".into());
                    }
                }
                if matches!(op, BinOp::Eq | BinOp::Ne) && is_pure_path(l) && is_pure_path(rhs) && self.slice(l.span).trim() == self.slice(rhs.span).trim() {
                    self.self_cmps.push((lt.clone(), e.span, self.source, op == BinOp::Eq));
                }
                let (tr, m) = if matches!(op, BinOp::Eq | BinOp::Ne) { ("Eq", "eq") } else { ("Ord", "cmp") };
                if let Some(t) = self.r.trait_named(tr) {
                    let site = self.site(e.id, UseAt::Expr, self.method_role(t, m));
                    self.wanted.push(Wanted { tr: t, ty: lt.clone(), span: e.span, source: self.source, def: self.def, origin, site, spent: Default::default() });
                }
                self.out.insts.insert(e.id, Inst { target: Target::Compare(op), ty: Ty::Fn(vec![lt.clone(), lt], Box::new(Ty::bool()), Box::new(Ty::RowEmpty)), args: vec![] });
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
                self.operands_at(l, rhs, &t, op != BinOp::Concat);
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
        if (bf.module, bf.name, args.len()) == (Some("tensor"), "concatenate", 2) {
            return Some(self.call_concatenate(e, callee, args, expected));
        }
        // Another arity is refused by `value_ref_type`, like a value use.
        let (kind, arity) = call_only(bf)?;
        if arity != args.len() {
            return None;
        }
        Some(match kind {
            CallOnly::DirCap => self.open_dir(e, callee, b, args, expected),
            CallOnly::Device => self.device_call(e, callee, b, args, expected),
            CallOnly::TensorSet => self.call_tensor_set(e, callee, b, args, expected),
            CallOnly::FfiClose => {
                let arg_ty = self.expr(args[0], None);
                self.ffi_close_sites.push((arg_ty.clone(), args[0].span, self.source));
                let sc = self.out.builtin_schemes[b.index()].clone();
                let (fty, inst_args) = self.instantiate_with_args(&sc, callee.span, "ffi::close", true, None);
                self.out.extra_inst_args.insert(callee.id, inst_args);
                self.out.insts.insert(callee.id, Inst { target: Target::Value(ValueRef::Builtin(b)), ty: fty.clone(), args: vec![] });
                self.out.expr_types.insert(callee.id, fty.clone());
                self.apply(e, callee, fty, vec![], "ffi::close".into(), Some((args[0], arg_ty)), &[], None, expected)
            }
        })
    }

    /// A first-class use of a call-only builtin, or a call with another
    /// number of arguments.
    fn call_only_value(&mut self, e: &Expr, bf: &BuiltinFn, kind: CallOnly) {
        let name = format!("{}::{}", bf.module.unwrap_or_default(), bf.name);
        let n = bf.name;
        let (code, why, hint) = match kind {
            CallOnly::TensorSet => ("E_TENSOR_SET_VALUE", "opens a fresh index set scoped to its callback", format!("Call it directly, `tensor::{n}(..., fn(x) {{ ... }})`, or write `with x <- tensor::{n}(...)`.")),
            CallOnly::DirCap => ("E_DIR_CAP_VALUE", "opens a scoped directory capability for its callback", format!("Call it directly, `fs::{n}(path, fn(dir) {{ ... }})`, or write `with dir <- fs::{n}(path)`.")),
            CallOnly::Device => ("E_DEVICE_VALUE", "is checked specially (its session handle and scoped effect have no surface type)", format!("Call it directly: `device::{n}(...)`.")),
            CallOnly::FfiClose => ("E_EXTERN_TYPE", "must see the foreign handle it closes", "Call it directly: `ffi::close(h)` or `h |> ffi::close`.".to_string()),
        };
        let msg = format!("`{name}` {why}, so it can't be used as a value (stored, passed or called indirectly, or called with the wrong number of arguments).");
        self.error(code, e.span, msg).hint = Some(hint);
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
        use crate::tensor::lang::{axis_static_size, shape_axes, slice_error};
        let dims = |e: &Expr| {
            let Ty::Con(TyCon::Tensor, args) = self.out.expr_types.get(&e.id)? else { return None };
            let shape = args.get(1)?;
            // A whole shape parameter may still become a tuple.
            if !matches!(shape, Ty::Con(..) | Ty::Tuple(_)) {
                return None;
            }
            Some(shape_axes(shape).iter().map(|axis| axis_static_size(self.r, axis)).collect::<Vec<_>>())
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
        if let (&[xs], Some(Res::Value(ValueRef::Builtin(b)))) = (args, r.res.get(&self.immutable_expr(callee).id)) {
            let op = &r.builtins[b.index()];
            if let (Some("tensor"), "from_array", ExprKind::Array(items)) = (op.module, op.name, &self.immutable_expr(xs).kind) {
                self.literal_tensors.push((e.id, items.len() as u64));
            }
        }
        // `fs::open_read_dir`, `device::*`, `tensor::sized` and kin.
        if let Some(t) = self.special_builtin_call(e, callee, callee_v, args, expected) {
            return t;
        }
        // Receiver dot-call `x.f(args)` (not `(x.f)(args)`).
        if let Some((base, fname, nspan)) = callee.as_method() {
            return self.dot_call(e, callee, base, fname, nspan, args, expected);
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
                let ft = self.value_ref_type(callee, target, &p.name, true);
                self.out.expr_types.insert(callee.id, ft.clone());
                let preds: Vec<(Pred, Span, SourceId)> = self.pending_preds.drain(pmark.min(self.pending_preds.len())..).collect();
                return self.apply(e, callee, ft, preds, p.to_text(), Some((first, t0)), &args[1..], None, expected);
            }
        }
        let pmark = self.pending_preds.len();
        let ft = if let (ExprKind::Var(p), Some(v)) = (&callee.kind, callee_v) {
            let t = self.value_ref_type(callee, v, &p.to_text(), true);
            self.out.expr_types.insert(callee.id, t.clone());
            t
        } else {
            self.expr(callee, None)
        };
        let callee_preds: Vec<(Pred, Span, SourceId)> = self.pending_preds.drain(pmark.min(self.pending_preds.len())..).collect();
        let name = match &callee.kind {
            ExprKind::Var(p) | ExprKind::Ctor(p) => p.to_text(),
            _ => "this function".to_string(),
        };
        // For messages: a lambda passed where the callee's body closed the
        // parameter's effects is told why if it needs more.
        if let (ExprKind::Var(_), Some(ValueRef::Def(d))) = (&callee.kind, callee_v) {
            for (i, why) in self.closed_params.get(&d).into_iter().flatten() {
                if let Some(a) = args.get(*i).filter(|a| matches!(a.kind, ExprKind::Lambda(..))) {
                    self.closed_args.insert(a.id, why.clone());
                }
            }
        }
        self.apply(e, callee, ft, callee_preds, name, None, args, None, expected)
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
        let t = self.apply(e, callee, ft, callee_preds, name, None, args, None, expected);
        self.concatenate_static(e, args, &t, expected);
        t
    }

    /// rc2 (Astra B2): `tensor::concatenate`'s type leaves the result shape
    /// free (no type-level arithmetic), so check the sizes here when they
    /// are all known: the other axes agree and the first axis adds up.
    /// Shapes known only at run time are checked when the program runs.
    fn concatenate_static(&mut self, e: &'r Expr, args: &[&'r Expr], t: &Ty, expected: Option<&Ty>) {
        use crate::tensor::lang::{axis_static_size, shape_axes};
        let r = self.r;
        let axes = |this: &Self, t: &Ty| -> Option<Vec<Ty>> {
            let Ty::Con(TyCon::Tensor, a) = this.s.zonk(t) else { return None };
            let s = a.get(1)?.clone();
            let ok = |x: &Ty| matches!(x, Ty::Con(..) | Ty::Tuple(_));
            if !ok(&s) {
                return None;
            }
            let xs = shape_axes(&s);
            Some(xs)
        };
        let ty_of = |this: &Self, a: &Expr| this.out.expr_types.get(&a.id).cloned().unwrap_or(Ty::Error);
        let (tx, ty) = (ty_of(self, args[0]), ty_of(self, args[1]));
        let tz = match (axes(self, t), expected) {
            (None, Some(x)) => x.clone(),
            _ => t.clone(),
        };
        let (Some(xa), Some(ya), Some(za)) = (axes(self, &tx), axes(self, &ty), axes(self, &tz)) else { return };
        let size = |x: &Ty| axis_static_size(r, x);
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
            let pm = self.pending_preds.len();
            let ft = self.cap_op(*eff, cargs, fname, nspan, callee);
            let preds = self.pending_preds.drain(pm..).collect();
            self.out.expr_types.insert(callee.id, ft.clone());
            let plan = match self.out.insts.get(&callee.id) {
                Some(&Inst { target: Target::Value(o @ ValueRef::Op(_)), .. }) => self.match_dot_args(e, o, fname, false, args, false),
                _ => None,
            };
            return self.apply(e, callee, ft, preds, format!("{}.{}", self.slice(base.span), fname), None, args, plan.as_ref(), expected);
        }
        let type_args_err = |this: &mut Self| {
            this.args_after_error(args);
            Ty::Error
        };
        if z == Ty::Error {
            return type_args_err(self);
        }
        let lookup_mod = self.module;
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
        // `Type::f` in the receiver type's defining module (exported items
        // outside that module; full scope inside it). Public prelude builtins
        // (`push`, `show`, `cmp`, ...) live in `r.scopes[r.std_module]` as
        // `ValueRef::Builtin` rather than `r.exports[r.std_module]`.
        let (cands, check_std_builtins) = r.dot_call_scopes(&z, lookup_mod);
        let mut found = cands.iter().find_map(|sc| match sc.values.get(fname) {
            Some(v @ (ValueRef::Def(_) | ValueRef::Builtin(_))) => Some(*v),
            _ => None,
        });
        if found.is_none() && check_std_builtins {
            if let Some(v @ ValueRef::Builtin(_)) = r.scopes[r.std_module].values.get(fname) {
                found = Some(*v);
            }
        }
        let found = found.filter(|v| match v {
            ValueRef::Def(d) => matches!(r.def(*d).kind, DefKind::Fn),
            _ => true,
        });
        let (v, dc) = match found {
            Some(v) => (v, DotCall::Fn(v)),
            None => match r.lookup_value(lookup_mod, &Path::simple(fname.to_string(), nspan)) {
                Some(v @ ValueRef::Method(t, i)) => (v, DotCall::Method(t, i)),
                // The prelude's own functions (`x.show()`) need no export
                // from the module that defines the type.
                _ if matches!(z, Ty::Con(TyCon::Adt(_), _)) && matches!(r.scopes[r.std_module].values.get(fname), Some(ValueRef::Builtin(_))) => {
                    let v = r.scopes[r.std_module].values[fname];
                    (v, DotCall::Fn(v))
                }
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
        if let (Some(def), Some(callee)) = (self.def, r.value_def(v)) {
            self.out.dot_callees.entry(def).or_default().insert(callee);
        }
        let pmark = self.pending_preds.len();
        let ft = self.value_ref_type(callee, v, fname, true);
        self.out.expr_types.insert(callee.id, ft.clone());
        let preds: Vec<(Pred, Span, SourceId)> = self.pending_preds.drain(pmark.min(self.pending_preds.len())..).collect();
        let plan = self.match_dot_args(e, v, fname, true, args, false);
        self.apply(e, callee, ft, preds, fname.to_string(), Some((base, bt)), args, plan.as_ref(), expected)
    }

    /// Match a dot-call's arguments to its callee `v`'s parameters when it
    /// names an argument or omits defaulted ones; `None` for a positional
    /// call. A function or method takes the receiver first; a capability
    /// operation does not (its receiver is the handle). With `cont`, the
    /// last parameter takes a `with` continuation. The slots index the
    /// receiver first, then `args`. As for a direct call, only a written
    /// argument list fills defaults: `x |> r.f` passes `x` alone.
    pub(super) fn match_dot_args(&mut self, e: &Expr, v: ValueRef, fname: &str, receiver: bool, args: &[&'r Expr], cont: bool) -> Option<ArgMatch> {
        let piped = match &e.kind {
            ExprKind::Call(..) => false,
            ExprKind::Binary(BinOp::Pipe, _, rhs) if matches!(rhs.kind, ExprKind::Call(..)) => !self.r.pipe_placeholders.contains(&e.id),
            _ => return None,
        };
        let sig = self.r.param_sigs.get(&v)?;
        // `x |> r.f(a)` pipes `x` into the parameter after the receiver.
        let lead: Vec<&str> = [(receiver, "the receiver"), (piped, "the piped value")].into_iter().filter_map(|(on, what)| on.then_some(what)).collect();
        let own = &args[usize::from(piped)..];
        if !needs_match(sig, lead.len() + own.len(), cont, own) {
            return None;
        }
        let mut m = match_args(fname, sig, &lead, cont, own, e.span, self.source, &mut self.diags);
        for (k, slot) in m.slots.iter_mut().enumerate() {
            match slot {
                Slot::Lead => *slot = Slot::Arg(k),
                Slot::Arg(i) => *i += lead.len(),
                _ => {}
            }
        }
        for i in &mut m.overflow {
            *i += lead.len();
        }
        Some(m)
    }

    /// Type the arguments of a call whose parameters `m` matched (`all`:
    /// the receiver, if any, then the arguments; the first `typed` are
    /// already typed), then each omitted default, and record where every
    /// parameter gets its value. Returns each typed argument with its
    /// parameter, for the `Send` check.
    pub(super) fn matched_args(&mut self, call: &'r Expr, m: &ArgMatch, params: &[Ty], all: &[&'r Expr], typed: usize) -> Vec<(usize, &'r Expr)> {
        let mut param_of = vec![None; all.len()];
        for (k, slot) in m.slots.iter().enumerate() {
            if let Slot::Arg(i) = *slot {
                param_of[i] = Some(k);
            }
        }
        let mut filled = Vec::with_capacity(all.len());
        for (i, a) in all.iter().enumerate() {
            let p = param_of[i].and_then(|k| params.get(k).map(|p| (k, p)));
            if i >= typed {
                self.expr(a, p.map(|(_, t)| t));
            }
            if let Some((k, _)) = p {
                filled.push((k, *a));
            }
        }
        if !m.failed {
            let mut plan = Vec::with_capacity(m.slots.len());
            for (k, slot) in m.slots.iter().enumerate() {
                plan.push(match *slot {
                    Slot::Default(h) => ArgSource::Default(self.default_arg(h, call.span, &params[k])),
                    Slot::Arg(i) => ArgSource::Arg(i),
                    Slot::Lead | Slot::Missing => unreachable!("an unfailed match fills every parameter"),
                });
            }
            self.out.dot_args.insert(call.id, plan);
        }
        filled
    }

    /// The omitted argument of type `param` as a call `helper()` of the hidden
    /// function computing its default: its reference and call are typed
    /// like written ones (instantiation, predicates, effects, `Diverge`), at
    /// two fresh nodes.
    fn default_arg(&mut self, helper: DefId, span: Span, param: &Ty) -> DefaultArg {
        let (callee, call) = (NodeId(self.next_node), NodeId(self.next_node + 1));
        self.next_node += 2;
        let name = self.r.def(helper).name.clone();
        let pmark = self.pending_preds.len();
        let ft = self.def_ref_type(callee, span, helper, &name, true);
        let preds: Vec<(Pred, Span, SourceId)> = self.pending_preds.drain(pmark.min(self.pending_preds.len())..).collect();
        self.out.expr_types.insert(callee, ft.clone());
        if let Ty::Fn(ps, ret, row) = self.s.shallow(&ft) {
            if ps.is_empty() {
                self.unify_at(param, &ret, span);
            }
            self.out.expr_types.insert(call, *ret);
            for (p, sp, src) in preds {
                self.check_pred(&p, sp, src);
            }
            self.use_call_effects(&row, span, &name, Some(call), false, None);
            self.mark_call(callee, span);
        }
        let d = DefaultArg { helper, callee, call, span };
        if let Some(def) = self.def {
            self.out.default_args.entry(def).or_default().push(d);
        }
        d
    }

    /// Whether a call's latent row is a function value's own unknown row
    /// (see `apply`). Kept out of `apply`, which recurses once per nested
    /// call: its temporaries would grow every level's frame.
    #[inline(never)]
    pub(super) fn callee_row_flexible(&self, callee: &Expr, has_receiver: bool, row: &Ty, params: &[Ty]) -> bool {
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

    /// An operator runs the trait impl of its operands, which may call what
    /// they hold.
    fn check_contract_operands(&mut self, span: Span, operands: &[&'r Expr]) {
        if !self.contract_marks.is_empty() {
            self.check_contract_call(span, None, None, operands);
        }
    }

    /// Inside a contract or an assertion, a call may not run a continuation
    /// from outside it: one called directly, or one that a closure written
    /// as the callee or an argument (or bound to it by plain `let`s)
    /// resumes. A contract is checked or erased, so the resumption would
    /// happen or not depending on the build.
    #[inline(never)]
    pub(super) fn check_contract_call(&mut self, span: Span, callee: Option<&'r Expr>, receiver: Option<&'r Expr>, args: &[&'r Expr]) {
        let Some(&(scope_mark, cont_mark)) = self.contract_marks.last() else { return };
        let (outer_conts, inner_conts) = self.active_conts.split_at(cont_mark.min(self.active_conts.len()));
        let inner_scope = &self.scope[scope_mark.min(self.scope.len())..];
        let outer_cont = |b: NodeId| {
            outer_conts.contains(&b)
                || (!inner_conts.contains(&b)
                    && !inner_scope.iter().any(|(id, _)| *id == b)
                    && self.out.binder_types.get(&b).is_some_and(|t| matches!(self.s.zonk(t), Ty::Con(TyCon::Cont, _))))
        };
        let bad = callee.into_iter().chain(receiver).chain(args.iter().copied()).any(|x| match self.closure_captures(x) {
            Captures::Closure(bs) => bs.into_iter().any(outer_cont),
            Captures::Local(b) => outer_cont(b),
        });
        if bad {
            self.error("E_IMPURE_CONTRACT", span, "A contract or assertion can't resume a handler outside it: this calls its continuation (`resume`), which runs the rest of the handled code.")
                .hint = Some("Call `resume(...)` outside the contract or assertion.".into());
        }
    }

    /// The use of a definition at node `callee` is a call at `span`: its
    /// `Diverge` check against the recursive group (see
    /// `settle_group_effects`) takes the call's context.
    #[inline(never)]
    pub(super) fn mark_call(&mut self, callee: NodeId, span: Span) {
        // A group member called right here by a member of its group (or a
        // test, property or constant) is not an early use: with the label
        // assumed, this caller would take it on, which its group does anyway,
        // and the use's type goes nowhere else.
        if matches!(self.unsync_early.get(&callee), Some(super::UnsyncOwner::Def(_)))
            && matches!(self.can_absorb_unsync(), Some(None) | Some(Some(super::UnsyncOwner::Def(_))))
        {
            self.unsync_early.remove(&callee);
        }
        let call_div = self.div_ctx();
        let call_amb = self.ambient.clone();
        let call_ctx = self.ctx.last().cloned();
        if let Some(u) = self.scc_div_uses.iter_mut().rev().find(|u| u.expr_id == callee) {
            u.is_call = true;
            u.ambient = call_amb;
            u.ctx = call_ctx;
            u.div = call_div;
            u.span = span;
        }
    }

    /// What makes method `i` of trait `t` finish: its trait's word, which
    /// holds every impl.
    fn total_in_trait(&self, t: TraitId, i: u32) -> String {
        let tr = self.r.trait_(t);
        let m = &tr.methods[i as usize].name;
        format!("declare `{m}` `total` in the trait `{}` (`total fn {m}`)", tr.name)
    }

    /// A function argument `a` that may not finish, as a hint names it, and
    /// what would make it finish.
    fn may_not_finish(&self, a: &Expr) -> (String, String) {
        let r = self.r;
        let ExprKind::Var(p) = &a.kind else {
            return match a.kind {
                ExprKind::Lambda(..) => ("the function written here".into(), "make it finish (no `while` loop, and calls only of functions that finish)".into()),
                _ => ("the function it is given".into(), "give it one that always finishes".into()),
            };
        };
        let n = p.qual.iter().map(|q| format!("{q}::")).collect::<String>() + &p.name;
        match r.res.get(&a.id) {
            Some(Res::Value(ValueRef::Def(d))) if matches!(r.def(*d).kind, DefKind::Fn) => (format!("`{n}`"), format!("declare `{n}` as `total fn`")),
            Some(Res::Value(ValueRef::Method(tr, i))) => (format!("`{n}`"), self.total_in_trait(*tr, *i)),
            Some(Res::Local(_)) => (format!("`{n}`"), format!("give `{n}` a function type that must finish (`total (…) -> …`)")),
            _ => (format!("`{n}`"), "give it one that always finishes".into()),
        }
    }

    /// Apply a function of type `ft` (to `receiver` first, when given) to
    /// `args`, in parameter order unless `plan` matched them by name.
    #[allow(clippy::too_many_arguments)]
    fn apply(&mut self, e: &'r Expr, callee: &'r Expr, ft: Ty, callee_preds: Vec<(Pred, Span, SourceId)>, name: String, receiver: Option<(&'r Expr, Ty)>, args: &[&'r Expr], plan: Option<&ArgMatch>, expected: Option<&Ty>) -> Ty {
        let nrecv = receiver.is_some() as usize;
        // How many parameters the call fills.
        let given = plan.map_or(args.len() + nrecv, |m| m.slots.len() + m.overflow.len());
        // Calling a first-class continuation runs `resume`.
        let (fz, is_cont) = match self.s.shallow(&ft) {
            Ty::Con(TyCon::Cont, a) if a.len() == 1 => (self.s.shallow(&a[0]), true),
            other => (other, false),
        };
        let (params, ret, row) = match fz {
            Ty::Fn(p, r, row) => (p, *r, *row),
            Ty::Error => {
                self.args_after_error(args);
                return Ty::Error;
            }
            Ty::Var(_) => {
                let p: Vec<Ty> = (0..given).map(|_| self.s.fresh_ty()).collect();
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
                self.args_after_error(args);
                return Ty::Error;
            }
        };
        let fits = params.len() == given || plan.is_some_and(|m| m.failed);
        let crosses = self.send_params(&callee_preds, &params);
        // The parameters of function type whose effects are the callee's
        // own, a variable the arguments fill in (`map`, `isolate::run`).
        let fills: Vec<usize> = match self.s.zonk(&row).row_parts().1 {
            Ty::Var(v) => params.iter().enumerate().filter(|(_, p)| matches!(self.s.zonk(p), Ty::Fn(_, _, r) if r.row_parts().1 == Ty::Var(v))).map(|(k, _)| k).collect(),
            _ => Vec::new(),
        };
        let mut filled: Vec<(usize, &'r Expr)> = Vec::new();
        if !fits {
            let msg = format!("`{}` takes {} argument(s), but it was given {}.", name, params.len(), args.len() + nrecv);
            let d = self.error("E_ARITY", e.span, msg);
            d.expected = Some(format!("{} argument(s)", params.len()));
            d.actual = Some(format!("{} argument(s)", args.len() + nrecv));
            self.args_after_error(args);
        } else {
            if let Some((base, rt)) = &receiver {
                self.unify_at(&params[0], rt, base.span);
                filled.push((0, *base));
            }
            match plan {
                Some(m) => {
                    let all: Vec<&'r Expr> = receiver.as_ref().map(|(b, _)| *b).into_iter().chain(args.iter().copied()).collect();
                    filled = self.matched_args(e, m, &params, &all, nrecv);
                }
                None => {
                    for (k, (a, p)) in args.iter().zip(&params[nrecv..]).enumerate() {
                        self.expr(a, Some(p));
                        filled.push((k + nrecv, *a));
                    }
                }
            }
        }
        self.check_contract_call(e.span, Some(callee), receiver.as_ref().map(|(b, _)| *b), args);
        for &(k, a) in &filled {
            if crosses.get(k).copied().unwrap_or(false) {
                let captured = self.closure_captures(a);
                self.check_send_captures(captured, a.span);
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
        let flex = self.callee_row_flexible(callee, receiver.is_some(), &row, &params);
        let cont = is_cont.then(|| match self.r.res.get(&callee.id) {
            Some(Res::Local(LocalId(b))) => self.cont_pos.get(b).copied(),
            _ => None,
        });
        self.row_fillers = filled.iter().filter(|(k, _)| fills.contains(k) && self.s.zonk(&params[*k]).row_parts_fn_has(DIVERGE)).map(|(_, a)| self.may_not_finish(a)).collect();
        self.method_fix = match (self.r.res.get(&callee.id), self.out.dot_calls.get(&e.id)) {
            (Some(Res::Value(ValueRef::Method(t, i))), _) | (_, Some(DotCall::Method(t, i))) => Some(self.total_in_trait(*t, *i)),
            _ => None,
        };
        self.use_call_effects(&row, e.span, &name, Some(e.id), flex, cont);
        self.mark_call(callee.id, e.span);
        if matches!(self.s.shallow(&ret), Ty::Con(TyCon::Never, _)) {
            // A call that never returns (an operation `-> Never`) fits any type.
            self.diverging.insert(e.id);
            return self.expected_or_fresh(expected);
        }
        ret
    }


    fn lambda(&mut self, id: NodeId, params: &'r [Param], body: &'r Block, expected: Option<&Ty>) -> Ty {
        let exp = match expected.map(|t| self.s.shallow(t)) {
            Some(Ty::Fn(p, r, row)) if p.len() == params.len() => Some((p, *r, *row)),
            _ => None,
        };
        let mut ptys = Vec::new();
        for (i, p) in params.iter().enumerate() {
            let t = match (&p.ty, &exp) {
                (Some(te), Some((ep, _, _))) => {
                    let ann = self.texpr_local(te, Some(super::WrittenKey::Param(p.id)));
                    self.unify_at(&ep[i], &ann, p.span);
                    ann
                }
                (Some(te), None) => self.texpr_local(te, Some(super::WrittenKey::Param(p.id))),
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
        self.enter_fn_value();
        self.callable_stack.push(super::LoopOwner::Lambda(id));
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
        // A one-shot continuation stops the program when called a second
        // time, and a closure can be called any number of times: by the
        // code it is given to, or by a contract on that code's parameter,
        // which may be checked or erased. Such a closure has `Diverge` in
        // its row, so a function type whose effects are written out
        // without it (or that is `total`) does not take it.
        if self.block_captures(body, 0, None).into_iter().any(|b| self.one_shot_cont(b)) {
            self.require_div(
                super::LoopKind::OneShotClosure,
                "This closure calls a one-shot `resume`, so calling it a second time stops the program; a closure that may do so has `Diverge` among its effects, and the function type expected here does not allow `Diverge`.",
                body.span,
                "add `Diverge`, or a row variable such as `| e`, to the effects of that function type (`Diverge` only if it isn't written `total`); or call `resume` outside the closure, or make the operation `multi`",
            );
        }
        self.callable_stack.pop();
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
                            let ann = self.texpr_local(te, Some(super::WrittenKey::LocalLet(pat.id)));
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
                            let ann = self.texpr_local(te, Some(super::WrittenKey::LocalVar(*id)));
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
                if let Some(&(scope_mark, _)) = self.contract_marks.last() {
                    let local_to_contract = self.scope[scope_mark.min(self.scope.len())..].iter().any(|(id, _)| id == b);
                    if !local_to_contract {
                        let msg = format!("Contracts and assertions must be pure and cannot mutate the outer `var` `{}`.", target.name);
                        self.error("E_IMPURE_CONTRACT", target.name_span, msg)
                            .hint = Some("Move the mutation outside the contract or assertion.".into());
                    }
                }
                if self.var_rows.contains_key(b) {
                    self.use_var_state(*b, &target.name, target.name_span);
                }
                self.out.binder_types.get(b).cloned().unwrap_or(Ty::Error)
            }
            _ => Ty::Error,
        };
        let mut place_span = target.name_span;
        let last = target.segs.len().saturating_sub(1);
        for (k, seg) in target.segs.iter().enumerate() {
            cur = match seg {
                PlaceSeg::Field(n, sp) => {
                    place_span = Span { start: place_span.start, end: sp.end, ..place_span };
                    if self.s.shallow(&cur) == Ty::Error {
                        Ty::Error
                    } else {
                        let field = self.field_access(&cur, n, *sp).unwrap_or(Ty::Error);
                        if let Ty::Con(TyCon::Adt(tid), _) = self.s.shallow(&cur) {
                            self.out.rebuilt.entry(target.id).or_default().push(tid);
                        }
                        field
                    }
                }
                PlaceSeg::Index(ix) => {
                    let read = op.is_some() || k < last;
                    let role = match r.trait_named("IndexSet") {
                        Some(tr) if !read => self.method_role(tr, "set_at"),
                        _ => Role::Dict,
                    };
                    let site = self.site(ix.id, UseAt::Place, role);
                    let t = self.index_at(Span { start: place_span.start, end: ix.span.end, ..place_span }, &cur, place_span, ix, None, true, read, site);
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
                let tz = self.s.zonk(&cur);
                let fty = Ty::Fn(vec![tz.clone(), tz.clone()], Box::new(tz.clone()), Box::new(Ty::RowEmpty));
                self.out.insts.insert(target.id, Inst { target: Target::Value(ValueRef::Method(tr, 0)), ty: fty, args: vec![tz] });
                let site = self.site(target.id, UseAt::Expr, Role::Method(tr, 0));
                self.wanted.push(Wanted { tr, ty: cur, span, source: self.source, def: self.def, origin: Origin::Compound { op: bop, span }, site, spent: Default::default() });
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
        let mut scope = self.tvs.clone();
        self.prebind_sig_vars(f, self.module, &mut scope, Mode::Flex);
        self.tvs = scope;
        let outer_givens_len = self.givens.len();
        let outer_written = self.written_bounds.len();
        let proj_mark = self.proj_log.len();
        // A declared bound is assumed while the signature is read, a
        // declared predicate while the body is checked, and each use must
        // meet both (through the generalized scheme, or once).
        let mut subjects = Vec::new();
        for b in &f.bounds {
            if let Some(tr) = self.r.lookup_trait(self.module, &b.trait_name) {
                let mut scope = std::mem::take(&mut self.tvs);
                let subj = self.bound_subject(tr, &b.ty, self.module, &mut scope, Mode::Flex);
                self.tvs = scope;
                self.givens.push((tr, subj.0.clone()));
                self.written_bounds.push((tr, subj.0.clone()));
                subjects.push((tr, subj, b));
            }
        }
        let params: Vec<Ty> = f
            .params
            .iter()
            .map(|p| match &p.ty {
                Some(t) => self.texpr(t, Some(super::WrittenKey::Param(p.id))),
                None => self.s.fresh_ty(),
            })
            .collect();
        let (ret, row) = match &f.ret {
            Some(t) => {
                let ret = self.texpr(t, Some(super::WrittenKey::FnRet(f.id)));
                let row = match &f.row {
                    Some(rw) => {
                        let mut scope = std::mem::take(&mut self.tvs);
                        let r = self.row_in(rw, self.module, &mut scope, Mode::Flex, Some(super::WrittenKey::FnRow(f.id)));
                        self.tvs = scope;
                        r
                    }
                    None => Ty::RowEmpty,
                };
                (ret, row)
            }
            None => (self.s.fresh_ty(), self.s.fresh_erow()),
        };
        let mut declared = Vec::new();
        let mut preds = Vec::new();
        let mut written = Vec::new();
        for (tr, subj, b) in subjects {
            let mut scope = std::mem::take(&mut self.tvs);
            let super::tyexpr::SplitBound { bound, preds: ps, written: wb } = self.split_bound(tr, subj, b, self.module, &mut scope, Mode::Flex);
            self.tvs = scope;
            if let Some(wb) = wb {
                written.push(wb);
            }
            if let Some((tr, ty)) = bound {
                declared.push(Wanted { tr, ty, span: b.span, source: self.source, def: self.def, origin: Origin::Bound, site: None, spent: Default::default() });
            }
            for (p, span) in ps {
                if matches!(p, Pred::AssocEq(..)) {
                    self.assoc_deferred.push((p, span, self.source, self.def));
                } else {
                    preds.push((p, span));
                }
            }
        }
        if !written.is_empty() {
            self.out.written_where.insert(super::WhereKey::Fn(f.id), written);
        }
        self.givens.truncate(outer_givens_len);
        for p in self.proj_log.drain(proj_mark..).collect::<Vec<_>>() {
            self.assoc_deferred.push((p, f.span, self.source, self.def));
        }
        let must_finish = self.r.must_finish(f);
        let own_effects = f.row.as_ref().filter(|_| must_finish.is_some()).map(|rw| (row.clone(), rw.span));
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
        let row = if must_finish.is_some() || self.labels_off() { row } else { Ty::RowExt(DIVERGE.into(), vec![], Box::new(row)) };
        // Hidden `Foreign~unsync`, when this pass over the group knows that
        // the body reaches it (`infer_scc`), as for a top-level `fn`.
        let assumed = self.unsync_assumed.contains(&super::UnsyncOwner::Local(f.id));
        let row = if assumed {
            self.local_unsync.insert(f.id);
            self.with_local_unsync(f.id, row)
        } else {
            row
        };
        let fty = Ty::Fn(params.clone(), Box::new(ret.clone()), Box::new(row.clone()));
        self.bind(f.id, &f.name, fty.clone());
        self.local_fn_bodies.insert(f.id, f);
        let saved = std::mem::replace(&mut self.ambient, row);
        let saved_div = self.div_ctx();
        self.div_infer = false;
        self.total = must_finish.is_some();
        self.total_kw = f.total_kw;
        let outer_collectors = std::mem::take(&mut self.collectors);
        let marks = self.pending_marks();
        self.ctx.push(EffCtx::Fn {
            name: f.name.clone(),
            ret_span: f.ret.as_ref().map(|t| t.span()),
            ret_wrap_parens: f.ret.as_ref().is_some_and(|t| t.needs_row_parens()),
            row: f.row.clone(),
            boundary: None,
            local: true,
            must_finish,
        });
        self.open_local_fns.push(f.id);
        self.callable_stack.push(super::LoopOwner::LocalFn(f.id));
        let outer_preds = self.pred_givens.len();
        self.pred_givens.extend(preds.iter().map(|(p, _)| p.clone()));
        self.fn_body(f, &params, &ret, DivKey::Local(f.id));
        if let Some((own, at)) = own_effects {
            self.check_total_effects(self.module, &own, at);
        }
        // The local `fn` is generalized below: check what its body left
        // pending first, as at the end of a top-level definition.
        self.check_pending_since(marks);
        self.pred_givens.truncate(outer_preds);
        self.written_bounds.truncate(outer_written);
        self.ctx.pop();
        self.callable_stack.pop();
        self.open_local_fns.pop();
        self.collectors = outer_collectors;
        self.set_div_ctx(saved_div);
        self.ambient = saved;
        self.tvs = outer_tvs;
        self.wanted.extend(declared);
        self.deferred_preds.extend(preds.into_iter().map(|(p, span)| (p, span, self.source, self.def)));
        self.resolve_tail_goals();
        // Its body reached a wrapper not certified `thread_safe`: its uses
        // from here on see the label (those in its own body did not, and
        // have the group inferred again).
        let fty = match fty {
            Ty::Fn(p, r, row) if !assumed && self.local_unsync.contains(&f.id) => {
                let fty = Ty::Fn(p, r, Box::new(self.with_local_unsync(f.id, *row)));
                self.out.binder_types.insert(f.id, fty.clone());
                fty
            }
            fty => fty,
        };
        self.generalize_local(f, &fty, n0, mark);
        self.s.trail_end(was_active);
    }

    /// Let-generalization of a local `fn`: quantify the variables its type
    /// introduced that nothing outside it can still constrain, with the
    /// bounds and predicates left on them, as for a top-level definition.
    /// A variable stays monomorphic if it escaped into an older type (an
    /// older variable was bound to a type mentioning it: a capture, the
    /// enclosing effect row, a handler's types), if a constraint on a
    /// compound type mentions it, if it types a literal, or if a named type
    /// variable of the enclosing definition refers to it.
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
            if !matches!(self.s.shallow(&w.ty), Ty::Var(_)) {
                self.s.free_vars(&w.ty, &mut esc);
            }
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
        if fv.is_empty() {
            return;
        }
        self.drop_carried();
        let (sc, quantified) = self.quantify(&ty, fv, &|v| v < n0 || esc.contains(&v), None);
        let vars: Vec<u32> = quantified.iter().filter_map(|t| if let Ty::Var(v) = t { Some(*v) } else { None }).collect();
        self.drop_quantified_constraints(&vars, &|_, _| Some((sc.clone(), quantified.clone())));
        self.out.local_fn_schemes.insert(f.id, sc);
        self.out.local_schemes.insert(f.id, vars);
    }

    /// Check the arguments of a call that an error leaves without
    /// parameters to check them against.
    pub(super) fn args_after_error(&mut self, args: &[&'r Expr]) {
        for a in args {
            let t = self.expr(a, None);
            self.s.spoil(&t);
        }
    }

    /// The type of a use of local binder `b`: a generalized local `fn` is
    /// instantiated with fresh variables (recorded for lowering), and the
    /// use must meet its bounds and predicates.
    fn local_use(&mut self, e: &'r Expr, b: NodeId, name: &str) -> Ty {
        let Some(t) = self.out.binder_types.get(&b).cloned() else { return Ty::Error };
        let owner = super::UnsyncOwner::Local(b);
        if self.open_local_fns.contains(&b) && !self.unsync_assumed.contains(&owner) {
            self.unsync_early.insert(e.id, owner);
        }
        let Some(sc) = self.out.local_fn_schemes.get(&b).cloned() else { return t };
        if self.s.is_too_large() {
            return Ty::Error;
        }
        let (inst, args) = self.instantiate_with_args(&sc, e.span, name, false, Some((e.id, None)));
        let gens = self.out.local_schemes.get(&b).cloned().unwrap_or_default();
        self.generic_uses.push(super::tensor::GenericUse { subst: gens.into_iter().map(Ty::Var).zip(args.iter().cloned()).collect(), span: e.span, source: self.source });
        self.out.local_insts.insert(e.id, args);
        // For messages: the instance keeps the wrapper noted on the type.
        if let Some(w) = self.unsync_wrapper(&t) {
            self.note_unsync(&inst, w);
        }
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
            PatKind::Struct(path, fields, _) => {
                let Some(c) = r.pat_ctor.get(&p.id).copied() else {
                    for (name, sub, id) in fields {
                        match sub {
                            Some(sp) => self.pat(sp, &Ty::Error),
                            None => self.bind(*id, name, Ty::Error),
                        }
                    }
                    return;
                };
                self.record_type_ref(self.module, path.span, TypeRef::Type(r.ctor(c).type_id));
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
