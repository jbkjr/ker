//! Tensor element-type and shape preconditions, checked once inference
//! is done. A precondition on a type variable of a generic definition
//! moves to every instantiation of that variable, where it may become
//! concrete: a wrapper over `tensor::softmax` is checked at its callers.

use std::collections::{HashMap, HashSet};

use crate::ast::*;
use crate::diag::Diagnostic;
use crate::resolve::*;
use crate::span::{SourceId, Span};
use crate::tensor::lang::{axis_static_size, invalid_axis_reason, invalid_tensor_shape, is_axis_set, layernorm_size_mismatch};
use crate::types::*;

use super::{Infer, Inst, Target};

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum TensorDTypeReq {
    /// Floating-point tensors (`Float`, `F32`, `BF16`, `F16`).
    FloatOnly,
    /// Numeric tensors (`Float`, `F32`, `BF16`, `F16`, `Int`, `I32`; excludes `Bool`).
    NumericOnly,
}

fn tensor_dtype_req(b: &BuiltinFn) -> Option<TensorDTypeReq> {
    if b.module != Some("tensor") {
        return None;
    }
    match b.name {
        "exp" | "log" | "sqrt" | "tanh" | "row_max_detached" | "softmax" | "layernorm" | "mean_opt" => Some(TensorDTypeReq::FloatOnly),
        "add" | "sub" | "mul" | "div" | "scale" | "neg" | "abs" | "relu" | "matmul" | "bmm" | "dot" | "sum_strict" | "reduce_sum" | "conv2d" | "scatter_add"
        | "__sum_for1" | "__sum_for2" | "__sum_for3" | "__reduce_sum_for1" | "__reduce_sum_for2" | "__reduce_sum_for3" => Some(TensorDTypeReq::NumericOnly),
        _ => None,
    }
}

/// The constrained element type argument, including when the builtin is a value.
fn tensor_req_element<'a>(b: &BuiltinFn, ty: &'a Ty) -> Option<(&'a Ty, TensorDTypeReq)> {
    let req = tensor_dtype_req(b)?;
    let Ty::Fn(params, ret, _) = ty else { return None };
    let elem = if b.name == "scale" {
        match params.get(1) {
            Some(Ty::Con(TyCon::Tensor, args)) => args.first(),
            _ => params.first(),
        }
    } else if b.name.starts_with("__sum_for") || b.name.starts_with("__reduce_sum_for") {
        Some(&**ret)
    } else {
        match params.first()? {
            Ty::Con(TyCon::Tensor, args) => args.first(),
            _ => None,
        }
    }?;
    Some((elem, req))
}

fn dtype_req_error(b: &BuiltinFn, elem: &Ty, req: TensorDTypeReq, r: &Resolved, s: &Subst) -> Option<String> {
    if matches!(elem, Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) | Ty::Error) {
        return None;
    }
    let op_name = if b.name.starts_with("__sum_for") {
        "sum(for ...)".to_string()
    } else if b.name.starts_with("__reduce_sum_for") {
        "reduce_sum(for ...)".to_string()
    } else {
        format!("tensor::{}", b.name)
    };
    match req {
        TensorDTypeReq::FloatOnly => {
            if crate::tensor::lang::dtype_of_ty(elem).is_some_and(|d| d.is_float()) {
                return None;
            }
            Some(format!("`{op_name}` needs a floating-point tensor (Float, F32, BF16 or F16), but its element type is `{}`.", TyPrinter::new(r, s).ty(elem)))
        }
        TensorDTypeReq::NumericOnly => {
            if crate::tensor::lang::dtype_of_ty(elem).is_some_and(|d| d.is_float() || d.is_int()) {
                return None;
            }
            Some(format!("`{op_name}` needs a numeric tensor (Float, F32, BF16, F16, Int or I32), not `{}`.", TyPrinter::new(r, s).ty(elem)))
        }
    }
}

/// Lowering also checks the final specialization, e.g. after trait dispatch.
pub(crate) fn tensor_dtype_error(b: &BuiltinFn, ty: &Ty, r: &Resolved, s: &Subst) -> Option<String> {
    let (elem, req) = tensor_req_element(b, ty)?;
    dtype_req_error(b, elem, req, r, s)
}


/// One instantiation of a generic definition or local `fn`: each
/// quantified variable with its argument at the use.
pub(super) struct GenericUse {
    pub(super) subst: Vec<(Ty, Ty)>,
    pub(super) span: Span,
    pub(super) source: SourceId,
}

/// A precondition a tensor builtin puts on the types it is used at.
#[derive(Clone, PartialEq, Eq, Hash)]
enum Pre {
    /// `[t]`: the element type suits the builtin.
    DType(BuiltinId, TensorDTypeReq),
    /// `[s]`: an index set, `()` or a flat tuple of index sets.
    Shape,
    /// `[a]`: an index set, as an item of a tuple shape.
    Axis,
    /// `[s]`: a single axis.
    Rank1(&'static str),
    /// `[s]`: no unsolved variable, because the builtin's result shape
    /// depends on it or (`true`) the builtin consumes its rank.
    Known(&'static str, bool),
    /// `[x, g]`: gamma's axis `g` has the size of the last axis of `x`.
    /// Each is a whole shape, or a 1-tuple of the axis once known.
    LayerNorm,
}

enum Verdict {
    Holds,
    Fails(&'static str, String, Option<String>),
    /// Holds when each of these holds at the same site.
    Each(Vec<(Pre, Vec<Ty>)>),
    /// Depends on generic variables: decided at their instantiations.
    Generic,
}

fn is_generic(t: &Ty) -> bool {
    matches!(t, Ty::Var(_) | Ty::Rigid(_))
}

/// A variable inference left unsolved that no scheme quantifies.
fn has_residual(t: &Ty, generalized: &HashSet<u32>) -> bool {
    let mut residual = false;
    t.walk(&mut |x| residual |= matches!(x, Ty::Var(v) if !generalized.contains(v)));
    residual
}

fn generic_vars(tys: &[Ty]) -> Vec<Ty> {
    let mut vars = Vec::new();
    for t in tys {
        t.walk(&mut |x| {
            if is_generic(x) && !vars.contains(x) {
                vars.push(x.clone());
            }
        });
    }
    vars
}

/// The shape a builtin's type gives a tensor (or device tensor) type.
fn tensor_shape_of<'a>(r: &Resolved, t: &'a Ty) -> Option<&'a Ty> {
    match t {
        Ty::Con(TyCon::Tensor, args) => args.get(1),
        Ty::Con(TyCon::Adt(tid), args) if r.modules[r.ty(*tid).module].is_std() && r.ty(*tid).name == "DeviceTensor" => args.get(1),
        _ => None,
    }
}

/// The preconditions of a use of tensor builtin `bi` at type `params -> ret`,
/// besides its element type.
fn shape_pres(r: &Resolved, bi: &BuiltinFn, params: &[Ty], ret: &Ty) -> Vec<(Pre, Vec<Ty>)> {
    let shape = |i: usize| params.get(i).and_then(|p| tensor_shape_of(r, p)).cloned();
    let mut pres = Vec::new();
    let n = bi.name;
    match n {
        "zeros" | "ones" | "full" | "from_array" | "from_bytes" | "reshape" | "broadcast" | "conv2d" => pres.extend(tensor_shape_of(r, ret).map(|s| (Pre::Known(n, false), vec![s.clone()]))),
        "matmul" | "bmm" => pres.extend([shape(0), shape(1)].into_iter().flatten().map(|s| (Pre::Known(n, true), vec![s]))),
        "dot" | "window" => pres.extend(shape(0).map(|x| (Pre::Rank1(n), vec![x]))),
        "layernorm" => {
            if let (Some(x), Some(g)) = (shape(0), shape(1)) {
                pres.push((Pre::Known(n, true), vec![x.clone()]));
                pres.push((Pre::Known(n, true), vec![g.clone()]));
                pres.push((Pre::Rank1(n), vec![g.clone()]));
                pres.push((Pre::LayerNorm, vec![x, g]));
            }
        }
        _ => {}
    }
    pres
}

/// The normal form of a `layernorm` shape: a generic whole shape, or a
/// 1-tuple of its last axis. `None` when the shape is no longer about
/// sizes (`Shape` and `Rank1` report what is wrong with it).
fn last_axis_form(t: &Ty) -> Option<Ty> {
    match t {
        Ty::Tuple(items) => match items.last()? {
            Ty::Tuple(_) | Ty::Con(TyCon::Unit, _) => None,
            last => Some(Ty::Tuple(vec![last.clone()])),
        },
        Ty::Con(TyCon::Unit, _) => None,
        other => Some(other.clone()),
    }
}

impl<'r> Infer<'r> {
    fn verdict(&self, pre: &Pre, tys: &[Ty], generalized: &HashSet<u32>) -> Verdict {
        let r = self.r;
        let fails = |e: Option<(&'static str, String, Option<String>)>| e.map_or(Verdict::Holds, |(code, msg, hint)| Verdict::Fails(code, msg, hint));
        let t = &tys[0];
        match pre {
            Pre::Known(op, consumer) => {
                if has_residual(t, generalized) {
                    let msg = if *consumer {
                        format!("`tensor::{op}` needs a tensor with a known shape (or rank), but the operand's shape is unconstrained here.")
                    } else {
                        format!("The result shape of `tensor::{op}` is not determined here; annotate the tensor's type.")
                    };
                    let hint = "Give the tensor an explicit shape annotation, such as `let t: Tensor[Float, Fin[4]] = ...`.";
                    return Verdict::Fails("E_TYPE_MISMATCH", msg, Some(hint.into()));
                }
                if is_generic(t) {
                    return Verdict::Generic;
                }
                Verdict::Each(generic_vars(tys).into_iter().map(|v| (pre.clone(), vec![v])).collect())
            }
            Pre::LayerNorm => {
                if matches!(t, Ty::Con(TyCon::Unit, _)) {
                    let msg = "`tensor::layernorm` requires an input tensor with rank >= 1, got shape `()`.";
                    return Verdict::Fails("E_TYPE_MISMATCH", msg.into(), Some("Pass a tensor with at least one axis.".into()));
                }
                let (Some(x), Some(g)) = (last_axis_form(t), last_axis_form(&tys[1])) else { return Verdict::Holds };
                if matches!(&tys[1], Ty::Tuple(items) if items.len() > 1) {
                    return Verdict::Holds;
                }
                if [&x, &g] != [t, &tys[1]] {
                    return Verdict::Each(vec![(Pre::LayerNorm, vec![x, g])]);
                }
                let axis = |t: &Ty| match t {
                    Ty::Tuple(items) => items[0].clone(),
                    other => other.clone(),
                };
                let (xa, ga) = (axis(&x), axis(&g));
                if is_generic(&xa) || is_generic(&ga) {
                    return Verdict::Generic;
                }
                match (axis_static_size(r, &xa), axis_static_size(r, &ga)) {
                    (Some(m), Some(n)) if m != n => Verdict::Fails(
                        "E_TYPE_MISMATCH",
                        layernorm_size_mismatch(&self.show(&xa), m, &self.show(&tys[1]), n),
                        Some("Match gamma and beta to the input tensor's last axis.".into()),
                    ),
                    _ => Verdict::Holds,
                }
            }
            _ if is_generic(t) => Verdict::Generic,
            Pre::DType(b, req) => match dtype_req_error(&r.builtins[b.index()], t, *req, r, &self.s) {
                Some(msg) => Verdict::Fails("E_TENSOR_DTYPE", msg, None),
                None => Verdict::Holds,
            },
            Pre::Shape => match t {
                Ty::Tuple(items) => Verdict::Each(items.iter().map(|x| (Pre::Axis, vec![x.clone()])).collect()),
                other => fails(invalid_tensor_shape(r, other)),
            },
            Pre::Axis => fails(invalid_axis_reason(r, t)),
            Pre::Rank1(op) => match t {
                Ty::Gen(_) | Ty::Error => Verdict::Holds,
                Ty::Tuple(items) if items.len() == 1 && !matches!(items[0], Ty::Tuple(_) | Ty::Con(TyCon::Unit, _)) => Verdict::Each(vec![(pre.clone(), vec![items[0].clone()])]),
                x if is_axis_set(r, x) => Verdict::Holds,
                other => {
                    let msg = if *op == "layernorm" {
                        format!("`tensor::layernorm` requires rank-1 gamma and beta tensors matching the input's last axis, got shape `{}`.", self.show(other))
                    } else {
                        format!("`tensor::{op}` requires a rank-1 tensor (a single index axis), got shape `{}`.", self.show(other))
                    };
                    let hint = "Pass a 1D tensor (`Tensor[t, Fin[n]]`, `derive(Ix)` enum, or `tensor::sized(...)`), or reshape first.";
                    Verdict::Fails("E_TYPE_MISMATCH", msg, Some(hint.into()))
                }
            },
        }
    }

    /// Decide each precondition, moving a generic one to every
    /// instantiation of its variables (at the instantiating use). A site
    /// reports its own preconditions before those moved to it.
    fn check_pres(&self, mut work: Vec<(Pre, Vec<Ty>, Span, SourceId)>, generalized: &HashSet<u32>, emit: &mut dyn FnMut(SourceId, Span, &'static str, String, Option<String>)) {
        let mut instantiations = HashMap::<&Ty, Vec<&GenericUse>>::new();
        for u in &self.generic_uses {
            for (var, _) in &u.subst {
                instantiations.entry(var).or_default().push(u);
            }
        }
        let mut seen = HashSet::new();
        let mut moved = Vec::new();
        while let Some((pre, tys, span, source)) = work.pop().or_else(|| {
            work = std::mem::take(&mut moved);
            work.pop()
        }) {
            match self.verdict(&pre, &tys, generalized) {
                Verdict::Holds => {}
                Verdict::Fails(code, msg, hint) => emit(source, span, code, msg, hint),
                Verdict::Each(parts) => work.extend(parts.into_iter().map(|(p, t)| (p, t, span, source))),
                Verdict::Generic => {
                    if !seen.insert((pre.clone(), tys.clone())) {
                        continue;
                    }
                    let mut uses: Vec<&GenericUse> = Vec::new();
                    for v in generic_vars(&tys) {
                        for u in instantiations.get(&v).into_iter().flatten() {
                            if !uses.iter().any(|x| std::ptr::eq(*x, *u)) {
                                uses.push(u);
                            }
                        }
                    }
                    for u in uses {
                        let sub = |t: &Ty| self.s.zonk(&t.map_vars(&mut |x| u.subst.iter().find(|(v, _)| v == x).map(|(_, a)| a.clone())));
                        moved.push((pre.clone(), tys.iter().map(sub).collect(), u.span, u.source));
                    }
                }
            }
        }
    }

    /// The variables a scheme quantifies.
    fn generalized_vars(&self) -> HashSet<u32> {
        let vars = self.out.generic_vars.values().flatten().filter_map(|t| match t {
            Ty::Var(v) => Some(*v),
            _ => None,
        });
        vars.chain(self.out.local_schemes.values().flatten().copied()).collect()
    }

    /// `tensor::from_array` of an array literal is a vector of the literal's
    /// length where nothing else decides its shape.
    pub(super) fn settle_literal_shapes(&mut self) {
        let generalized = self.generalized_vars();
        for (id, n) in std::mem::take(&mut self.literal_tensors) {
            let Some(ty) = self.out.expr_types.get(&id).map(|t| self.s.zonk(t)) else { continue };
            if let Some(shape @ Ty::Var(v)) = tensor_shape_of(self.r, &ty) {
                if !generalized.contains(v) {
                    let _ = self.s.unify(shape, &Ty::Con(TyCon::Fin(n), vec![]));
                }
            }
        }
    }

    /// Element-type and shape preconditions of every tensor builtin use, and
    /// the flat index-set shape rule for every tensor type in the program.
    pub(super) fn tensor_diagnostics(&self) -> Vec<Diagnostic> {
        let r = self.r;
        let mut errors = Vec::new();
        let mut dtype = Vec::new();
        for &(id, span, source) in &self.tensor_sites {
            let Some(Inst { target: Target::Value(ValueRef::Builtin(b)), ty, .. }) = self.out.insts.get(&id) else { continue };
            if let Some((elem, req)) = tensor_req_element(&r.builtins[b.index()], ty) {
                dtype.push((Pre::DType(*b, req), vec![elem.clone()], span, source));
            }
        }
        let generalized = self.generalized_vars();
        self.check_pres(dtype, &generalized, &mut |source, span, code, msg, _| errors.push(Diagnostic::error(code, source, span, msg)));

        // Shape errors: the first one found at a site.
        let mut reported: HashSet<(SourceId, Span)> = HashSet::new();
        let mut emit = |source: SourceId, span: Span, code: &'static str, msg: String, hint: Option<String>| {
            if reported.insert((source, span)) {
                let mut d = Diagnostic::error(code, source, span, msg);
                d.hint = hint;
                errors.push(d);
            }
        };
        let mut shapes = Vec::new();
        let mut inspect = |ty: &Ty, span: Span, source: SourceId| {
            ty.walk(&mut |t| {
                if let Some(shape) = tensor_shape_of(r, t) {
                    shapes.push((Pre::Shape, vec![shape.clone()], span, source));
                }
            });
        };
        for m in r.modules.iter().filter(|m| !m.is_std()) {
            let source = m.source;
            let mut on = |e: &Expr| {
                if let Some(ty) = self.out.expr_types.get(&e.id) {
                    inspect(ty, e.span, source);
                }
                if let Some(inst) = self.out.insts.get(&e.id) {
                    inspect(&inst.ty, e.span, source);
                }
            };
            for item in &m.ast.items {
                crate::pkg::kiface::visit_item_exprs(&item.kind, &mut on);
                match &item.kind {
                    ItemKind::Test(t) => crate::totality::visit_block(&t.body, &mut on),
                    ItemKind::Prop(p) => {
                        p.params.iter().filter_map(|x| x.default.as_ref()).for_each(|d| crate::totality::visit_expr(d, &mut on));
                        crate::totality::visit_block(&p.body, &mut on);
                    }
                    ItemKind::Struct(s) => s.fields.iter().filter_map(|x| x.default.as_ref()).for_each(|d| crate::totality::visit_expr(d, &mut on)),
                    ItemKind::Effect(ef) => {
                        ef.ops.iter().filter_map(|o| o.default_body.as_ref()).for_each(|b| crate::totality::visit_block(b, &mut on));
                        for l in &ef.laws {
                            l.params.iter().filter_map(|x| x.default.as_ref()).for_each(|d| crate::totality::visit_expr(d, &mut on));
                            l.requires.iter().for_each(|q| crate::totality::visit_expr(q, &mut on));
                            crate::totality::visit_block(&l.body, &mut on);
                            l.rhs.iter().for_each(|b| crate::totality::visit_block(b, &mut on));
                        }
                    }
                    ItemKind::Trait(tr) => {
                        for l in &tr.laws {
                            l.params.iter().filter_map(|x| x.default.as_ref()).for_each(|d| crate::totality::visit_expr(d, &mut on));
                            l.requires.iter().for_each(|q| crate::totality::visit_expr(q, &mut on));
                            crate::totality::visit_block(&l.body, &mut on);
                            l.rhs.iter().for_each(|b| crate::totality::visit_block(b, &mut on));
                        }
                    }
                    _ => {}
                }
            }
        }
        for d in r.defs.iter().filter(|d| !d.is_std) {
            if let Some(sc) = self.out.schemes.get(&d.id) {
                let ty = match self.out.generic_vars.get(&d.id) {
                    Some(vars) => sc.ty.instantiate(vars),
                    None => sc.ty.clone(),
                };
                inspect(&ty, d.span, d.source);
            }
            if let Some(ty) = self.out.def_types.get(&d.id) {
                inspect(ty, d.span, d.source);
            }
        }
        // The flat shape rule first, so a site reports it before what a
        // builtin needs of the shape.
        shapes.reverse();
        self.check_pres(shapes, &generalized, &mut emit);

        let mut known = Vec::new();
        let mut rest = Vec::new();
        for &(id, span, source) in &self.tensor_sites {
            let Some(Inst { target: Target::Value(ValueRef::Builtin(b)), ty, .. }) = self.out.insts.get(&id) else { continue };
            let bi = &r.builtins[b.index()];
            let (Some("tensor"), Ty::Fn(params, ret, _)) = (bi.module, ty) else { continue };
            for (pre, tys) in shape_pres(r, bi, params, ret) {
                let list = if matches!(pre, Pre::Known(..)) { &mut known } else { &mut rest };
                list.push((pre, tys, span, source));
            }
            // The dims of these results come from the operands and arguments
            // when the program runs. A result shape nothing determines claims
            // nothing about them; one that is partly determined, or is an
            // argument of a generic function, must be known to be checked.
            if matches!(bi.name, "slice" | "permute" | "concatenate") {
                match tensor_shape_of(r, ret) {
                    Some(Ty::Var(v)) if !generalized.contains(v) => {}
                    Some(shape) => known.push((Pre::Known(bi.name, false), vec![shape.clone()], span, source)),
                    None => {}
                }
            }
        }
        // Layernorm pairs, then rank-1 operands, are reported before
        // unconstrained shapes at the same site.
        rest.sort_by_key(|(pre, ..)| matches!(pre, Pre::LayerNorm));
        self.check_pres(rest, &generalized, &mut emit);
        self.check_pres(known, &generalized, &mut emit);
        errors
    }
}
