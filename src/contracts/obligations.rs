//! Obligations: O(1) and vacuity checks on contracts, `total fn` domain
//! obligations (indices, keys, divisors, `array::dot` lengths, callee
//! preconditions, `assert`s), call-site precondition checks and the
//! per-site record `verify-proved` and `ker audit` read.

use super::*;

/// A literal element of a tensor built from literals.
#[derive(Clone, Copy, Debug)]
pub(super) enum TLit {
    Int(i64),
    Float(f64),
}

/// `e` as a numeric literal (`3`, `-2`, `1.5`).
pub(super) fn tlit(e: &Expr) -> Option<TLit> {
    match &unwrap_trivial(e).kind {
        ExprKind::Int(n) => Some(TLit::Int(*n)),
        ExprKind::Float(f) => Some(TLit::Float(*f)),
        ExprKind::Unary(UnOp::Neg, x) => match tlit(x)? {
            TLit::Int(n) => n.checked_neg().map(TLit::Int),
            TLit::Float(f) => Some(TLit::Float(-f)),
        },
        _ => None,
    }
}

/// Builtins whose runtime cost is O(n) in a collection or string length.
pub(super) fn is_on_builtin(name: &str, module: Option<&str>) -> bool {
    match (module, name) {
        (Some("array"), "sum" | "dot" | "scale" | "range" | "sort") => true,
        (Some("dict" | "sorted_dict" | "set"), "from_array" | "keys" | "values" | "entries" | "range") => true,
        (Some("str"), "slice" | "chars" | "char_len" | "split" | "join" | "trim" | "contains" | "starts_with" | "ends_with" | "parse_int" | "parse_float") => true,
        (_, "map" | "filter" | "fold" | "reduce" | "sum" | "dot" | "scale" | "sort" | "reverse" | "to_array" | "to_list" | "concat" | "join" | "chars" | "char_len" | "char_count" | "slice") => true,
        _ => false,
    }
}

/// Standard-library definitions that traverse collections in O(n) time
/// (defense-in-depth alongside transitive recursion / loop detection).
pub(super) fn is_on_std_name(name: &str) -> bool {
    matches!(
        name,
        "map"
            | "filter"
            | "fold"
            | "reduce"
            | "sum"
            | "dot"
            | "scale"
            | "sort"
            | "reverse"
            | "to_array"
            | "to_list"
            | "concat"
            | "join"
            | "chars"
            | "char_len"
            | "char_count"
            | "str_slice"
            | "str__slice"
            | "slice"
            | "all"
            | "any"
            | "zip_with"
            | "tabulate"
    )
}

/// Stdlib collection membership / domain predicates (`dict::contains`,
/// `sorted_dict::contains`, `set::contains`, `array::has`, `dict::has`,
/// `sorted_dict::has`) permitted in ordinary `requires`/`ensures` contracts.
pub(super) fn is_std_domain_pred(r: &Resolved, d: DefId) -> bool {
    let di = r.def(d);
    di.is_std
        && matches!(
            di.name.as_str(),
            "dict::contains"
                | "sorted_dict::contains"
                | "set::contains"
                | "dict::has"
                | "sorted_dict::has"
                | "array::has"
                | "dict__contains"
                | "sorted_dict__contains"
                | "set__contains"
                | "dict__has"
                | "sorted_dict__has"
                | "array__has"
        )
}

/// What a dispatch site is known to run: the impl methods it selects
/// (`u.all`). A call through a type parameter (`u.poly`) may run any impl,
/// including ones in packages that don't exist yet, so its impls are never
/// looked at: the first such method whose trait doesn't declare it `total` is
/// returned instead. A dispatch that names no method (the bounds a generic
/// callee needs) is judged at that callee.
fn for_each_dispatch_def(r: &Resolved, u: &crate::resolve::DispatchUse, f: impl FnMut(DefId)) -> Option<(crate::resolve::TraitId, String)> {
    u.all.iter().copied().for_each(f);
    u.poly.iter().find_map(|pd| {
        let m = pd.only.as_ref()?;
        let total = r.trait_(pd.tr).methods.iter().any(|tm| tm.name == *m && tm.is_total);
        (!total).then(|| (pd.tr, m.clone()))
    })
}

/// Stdlib polymorphic comparison helpers whose O(1) cost depends on the
/// instantiated argument type at the call site.
pub(super) fn is_std_compare_wrapper(r: &Resolved, d: DefId) -> bool {
    let di = r.def(d);
    di.is_std && matches!(di.name.as_str(), "eq" | "cmp" | "lt" | "le" | "gt" | "ge")
}

/// Whether `ty` has a trusted built-in / compiler-derived `Ord` (no
/// hand-written `Ord` impl anywhere inside it, and no unresolved type
/// variables). Only then does `insert`, `d[k] = v`, or a dict literal
/// guarantee `d.has(k)` and preserve existing keys.
pub(super) fn is_trusted_ord_ty(r: &Resolved, typed: &Typed, ty: &crate::types::Ty) -> bool {
    let Some(ord) = r.trait_named("Ord") else { return false };
    crate::infer::payload::is_reflexive(r, typed, Some(ord), ty)
}

/// Does a call expression invoke an unknown/first-class callee (function
/// parameter, closure variable, or computed expression) rather than a static
/// def, constructor, builtin, trait method, dot-call, or known local `fn`?
pub(super) fn is_higher_order_call(r: &Resolved, typed: &Typed, local_fns: &HashMap<NodeId, (&FnDecl, SourceId)>, e: &Expr) -> bool {
    let Some(call) = typed.call(r, e) else {
        return false;
    };
    if call.dot.is_some() {
        return false;
    }
    match r.res.get(&call.head.id) {
        Some(Res::Value(_)) => false,
        Some(Res::Local(LocalId(b))) if local_fns.contains_key(b) => false,
        _ => true,
    }
}

/// Source text for a message: on one line, cut when long.
fn one_line(text: &str) -> String {
    let words: Vec<&str> = text.split_whitespace().collect();
    let line = words.join(" ");
    match line.char_indices().nth(40) {
        Some((cut, _)) => format!("{}...", &line[..cut]),
        None => line,
    }
}

/// The expression at `at`, if evaluating `e` always evaluates it: not one in
/// a lambda, a local `fn`, a branch, an arm, a loop body or a handler, or
/// after a `with`.
fn always_evaluated(e: &Expr, at: Span) -> Option<&Expr> {
    let find = |x| always_evaluated(x, at);
    if e.span == at {
        return Some(e);
    }
    match &e.kind {
        ExprKind::Lambda(..) | ExprKind::Handle(..) | ExprKind::Comprehension { .. } => None,
        ExprKind::If(first, ..)
        | ExprKind::Match(first, _)
        | ExprKind::While { cond: first, .. }
        | ExprKind::For { iter: first, .. }
        | ExprKind::Binary(BinOp::And | BinOp::Or, first, _) => find(first),
        ExprKind::Block(b) => {
            for s in &b.stmts {
                let found = match s {
                    Stmt::Let { value, .. } | Stmt::Var { value, .. } | Stmt::Assign { value, .. } | Stmt::Expr(value) => find(value),
                    Stmt::Fn(_) => None,
                    Stmt::With { .. } => return None,
                };
                if found.is_some() {
                    return found;
                }
            }
            b.tail.as_deref().and_then(find)
        }
        _ => {
            let mut found = None;
            crate::totality::for_each_child(e, &mut |c| {
                if let crate::totality::Child::Expr(x) = c {
                    found = found.or_else(|| find(x));
                }
            });
            found
        }
    }
}

/// `len(x)` through the `std` `Len` trait on a built-in collection (an
/// `Array`, `String`, `Bytes` or a `std` collection type): a non-negative
/// count that never traps. A user `Len` impl, or a receiver whose type is
/// still a variable, is unknown code.
pub(crate) fn is_builtin_len_call(r: &Resolved, typed: &Typed, tr: crate::resolve::TraitId, arg: Option<&Expr>) -> bool {
    let t = r.trait_(tr);
    if t.name != "Len" || !r.modules[t.module].is_std() {
        return false;
    }
    let Some(ty) = arg.and_then(|a| typed.expr_types.get(&a.id)) else {
        return false;
    };
    match typed.subst.zonk(ty) {
        crate::types::Ty::Con(crate::types::TyCon::Array | crate::types::TyCon::String | crate::types::TyCon::Bytes, _) => true,
        crate::types::Ty::Con(crate::types::TyCon::Adt(tid), _) => {
            r.modules[r.ty(tid).module].is_std() && matches!(r.ty(tid).name.as_str(), "List" | "Dict" | "SortedDict" | "Set" | "Range")
        }
        _ => false,
    }
}

/// Operand type of a comparison operator or a call to a std comparison helper,
/// builtin `cmp`, or `Eq`/`Ord` trait method.
pub(super) fn compare_call_arg_ty<'a>(r: &Resolved, typed: &'a Typed, e: &Expr) -> Option<&'a crate::types::Ty> {
    let call = typed.call(r, e)?;
    let is_cmp_builtin = |b: crate::resolve::BuiltinId| {
        let bi = &r.builtins[b.index()];
        bi.module.is_none() && bi.name == "cmp"
    };
    let is_cmp_trait = |tr: crate::resolve::TraitId| matches!(r.trait_(tr).name.as_str(), "Eq" | "Ord");
    let target_val = match call.dot {
        Some(crate::infer::DotCall::Fn(v)) => Some(v),
        Some(crate::infer::DotCall::Method(tr, i)) => Some(ValueRef::Method(tr, i)),
        None => match r.res.get(&call.head.id) {
            Some(Res::Value(v)) => Some(*v),
            _ => match typed.insts.get(&call.head.id).map(|i| i.target) {
                Some(crate::infer::Target::Value(v)) => Some(v),
                _ => None,
            },
        },
    };
    let is_cmp = match target_val {
        Some(ValueRef::Def(cd)) => is_std_compare_wrapper(r, cd),
        Some(ValueRef::Builtin(b)) => is_cmp_builtin(b),
        Some(ValueRef::Method(tr, _)) => is_cmp_trait(tr),
        _ => false,
    };
    is_cmp.then(|| call.args.first().and_then(|a| typed.expr_types.get(&a.id))).flatten()
}

/// Collect the impl methods of `traits` reachable through a structural use
/// (comparison, `show`, ...) on `ty`: on every data type a value of `ty`
/// can hold outside functions. In declaration mode, where instantiations
/// are unknown, every impl on a data type it reaches counts.
pub(super) fn collect_trait_impl_defs(r: &Resolved, typed: &Typed, ty: &crate::types::Ty, traits: &[&str], out: &mut Vec<DefId>) {
    use crate::infer::payload::{self, Step};
    use crate::types::{Ty, TyCon};
    let trs: Vec<crate::resolve::TraitId> = traits.iter().filter_map(|n| r.trait_named(n)).collect();
    payload::walk(typed.decls(r), typed.subst.zonk(ty), (), |n| {
        match &n.ty {
            Ty::Fn(..) => return Step::Over,
            Ty::Con(TyCon::Adt(tid), _) => {
                for &tr in &trs {
                    if n.approx {
                        let on_tid = |imp: &&crate::resolve::ImplInfo| matches!(typed.impl_heads.get(&imp.id).map(|h| &h.ty), Some(Ty::Con(TyCon::Adt(u), _)) if u == tid);
                        for imp in r.impls.iter().filter(|i| i.trait_id == Some(tr)).filter(on_tid) {
                            out.extend(imp.methods.iter().map(|(_, md)| *md));
                        }
                    } else if let Some(crate::infer::Instance::Impl(imp, _)) = typed.instance_for(r, tr, &n.ty) {
                        out.extend(r.impls[imp.index()].methods.iter().map(|(_, md)| *md));
                    }
                }
            }
            _ => {}
        }
        Step::Into
    });
}

pub(super) fn is_rand_int_op(r: &Resolved, op: crate::ids::OpId) -> bool {
    let oi = r.op(op);
    let ei = r.effect(oi.effect);
    r.modules[ei.module].is_std() && ei.name == "Rand" && oi.name == "rand_int"
}

/// Whether `ty` mentions a type variable (an instantiation may fill it
/// with any type, including one whose impls may trap).
pub(super) fn has_type_var(ty: &crate::types::Ty) -> bool {
    use crate::types::Ty;
    match ty {
        Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) => true,
        Ty::Con(_, args) | Ty::Tuple(args) => args.iter().any(has_type_var),
        Ty::Fn(ps, r, e) => ps.iter().any(has_type_var) || has_type_var(r) || has_type_var(e),
        Ty::Record(row) => has_type_var(row),
        Ty::RowExt(_, args, rest) => args.iter().any(has_type_var) || has_type_var(rest),
        Ty::RowEmpty | Ty::Error => false,
    }
}

/// Precompute every top-level definition and local `fn` that is recursive
/// (in a cycle of the call graph), contains a loop, calls an O(n)
/// builtin/std helper, performs a higher-order call or O(n) structural
/// comparison, or runs code that does.
pub(super) fn compute_non_o1(
    r: &Resolved,
    typed: &Typed,
    local_fns: &HashMap<NodeId, (&FnDecl, SourceId)>,
) -> (HashSet<DefId>, HashSet<NodeId>) {
    let g = &r.callables;
    let free = |c: CallableId| matches!(c, CallableId::Def(d) if is_std_compare_wrapper(r, d) || is_std_domain_pred(r, d));
    let mut non_o1: HashSet<CallableId> = HashSet::new();
    // The `Eq`/`Ord` impl methods a structural comparison runs.
    let mut compares: HashMap<CallableId, Vec<DefId>> = HashMap::new();
    for &c in g.callables() {
        if g.is_recursive(c) || matches!(c, CallableId::Def(d) if r.def(d).is_std && is_on_std_name(&r.def(d).name)) {
            non_o1.insert(c);
            continue;
        }
        let body = match c {
            CallableId::Def(d) => r.fn_decl(d).map(|f| &f.body),
            CallableId::Local(b) => r.local_fn(b).map(|f| &f.body),
            CallableId::Default(..) | CallableId::Inherited(..) => r.default_body(c),
        };
        let Some(body) = body.filter(|_| !free(c)) else { continue };
        let is_std = r.callable_is_std(c);
        let mut hit = false;
        let mut impls = Vec::new();
        crate::totality::visit_own_block_dispatches(r, body, &mut |_, u| hit |= for_each_dispatch_def(r, u, |_| {}).is_some());
        crate::totality::visit_own_block(body, &mut |x| {
            let compared = match &x.kind {
                ExprKind::For { .. } | ExprKind::While { .. } | ExprKind::Binary(BinOp::Concat, ..) => {
                    hit = true;
                    None
                }
                ExprKind::Binary(BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge, a, _) => typed.expr_types.get(&a.id),
                ExprKind::Call(..) | ExprKind::Binary(BinOp::Pipe, ..) => {
                    let Some(call) = typed.call(r, x) else { return };
                    hit |= is_higher_order_call(r, typed, local_fns, x);
                    let builtin = match (call.dot.as_ref(), typed.insts.get(&call.head.id)) {
                        (Some(crate::infer::DotCall::Fn(ValueRef::Builtin(b))), _) | (_, Some(crate::infer::Inst { target: crate::infer::Target::Value(ValueRef::Builtin(b)), .. })) => Some(*b),
                        _ => None,
                    };
                    hit |= builtin.is_some_and(|b| is_on_builtin(r.builtins[b.index()].name, r.builtins[b.index()].module));
                    compare_call_arg_ty(r, typed, x)
                }
                ExprKind::Var(_) => {
                    if let Some(Res::Value(ValueRef::Builtin(b))) = r.res.get(&x.id) {
                        hit |= is_on_builtin(r.builtins[b.index()].name, r.builtins[b.index()].module);
                    }
                    None
                }
                _ => None,
            };
            if let Some(ty) = compared {
                hit |= !is_std && !crate::infer::payload::is_o1_comparable(r, typed, ty, None);
                collect_trait_impl_defs(r, typed, ty, &["Eq", "Ord"], &mut impls);
            }
        });
        if hit {
            non_o1.insert(c);
        }
        if !impls.is_empty() {
            compares.insert(c, impls);
        }
    }
    loop {
        let mut changed = false;
        for &c in g.callables() {
            if non_o1.contains(&c) || free(c) {
                continue;
            }
            let runs = g.calls(c).iter().any(|(x, _)| non_o1.contains(x)) || compares.get(&c).is_some_and(|ds| ds.iter().any(|d| non_o1.contains(&CallableId::Def(*d))));
            if runs {
                non_o1.insert(c);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut defs = HashSet::new();
    let mut locals = HashSet::new();
    for c in non_o1 {
        match c {
            CallableId::Def(d) => {
                defs.insert(d);
            }
            CallableId::Local(b) => {
                locals.insert(b);
            }
            CallableId::Default(..) | CallableId::Inherited(..) => {}
        }
    }
    (defs, locals)
}

/// Single source of truth for builtins with a domain precondition checked in
/// `total fn` (both direct calls and first-class values) and tracked as
/// potentially trapping by the contract prover.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BuiltinDomain {
    Divisor,
    ArrayDot,
    StrSlice,
    StrSplit,
    ShiftAmount,
    ToInt,
    TensorFromArray,
    TensorFromBytes,
    TensorRefineShape,
    TensorWindow,
    TensorGather,
    TensorScatterAdd,
    TensorDiv,
    TensorCastI64,
    TensorShape,
}

pub(super) fn builtin_domain(module: Option<&str>, name: &str) -> Option<BuiltinDomain> {
    match (module, name) {
        (Some("int"), "quot" | "rem") => Some(BuiltinDomain::Divisor),
        (Some("array"), "dot") => Some(BuiltinDomain::ArrayDot),
        (Some("str"), "slice") => Some(BuiltinDomain::StrSlice),
        (Some("str"), "split") => Some(BuiltinDomain::StrSplit),
        (None, "bit_shl" | "bit_shr") => Some(BuiltinDomain::ShiftAmount),
        (None, "to_int") => Some(BuiltinDomain::ToInt),
        (Some("tensor"), "from_array") => Some(BuiltinDomain::TensorFromArray),
        (Some("tensor"), "from_bytes") => Some(BuiltinDomain::TensorFromBytes),
        (Some("tensor"), "refine_shape") => Some(BuiltinDomain::TensorRefineShape),
        (Some("tensor"), "window") => Some(BuiltinDomain::TensorWindow),
        (Some("tensor"), "gather") => Some(BuiltinDomain::TensorGather),
        (Some("tensor"), "scatter_add") => Some(BuiltinDomain::TensorScatterAdd),
        (Some("tensor"), "div") => Some(BuiltinDomain::TensorDiv),
        (Some("tensor"), "cast_i64") => Some(BuiltinDomain::TensorCastI64),
        (Some("tensor"), "reshape" | "broadcast" | "concatenate" | "permute" | "slice" | "layernorm" | "conv2d" | "softmax" | "dot") => Some(BuiltinDomain::TensorShape),
        _ => None,
    }
}

/// Exact `[i64::MIN, 2^63)` range for float-to-`Int` truncation (`to_int` and `tensor::cast_i64`).
pub(super) const I64_MIN_F64: f64 = -9_223_372_036_854_775_808.0;
pub(super) const I64_UPPER_F64: f64 = 9_223_372_036_854_775_808.0;

pub(super) fn float_fits_i64(f: f64) -> bool {
    f.is_finite() && (I64_MIN_F64..I64_UPPER_F64).contains(&f.trunc())
}

/// What makes a contract's condition cost more than O(1), or recurse.
struct Costly {
    span: Span,
    why: String,
    /// The trait, and its method the condition calls through a type
    /// parameter, when the trait does not declare the method `total`.
    non_total_method: Option<(String, String)>,
}

impl Costly {
    /// The way out: the `spec` form `spec_kw` of the contract, and declaring
    /// the trait method `total` if that is what is missing.
    fn hint(&self, spec_kw: &str) -> String {
        match &self.non_total_method {
            Some((tname, m)) => format!(
                "Declare `total fn {m}` in trait `{tname}`, or use `{spec_kw}` (checked in `ker test` and debug builds; erased in `--release` and never assumed by the prover)."
            ),
            None => format!(
                "Use `{spec_kw}` for recursive or O(n) specifications (checked in `ker test` and debug builds; erased in `--release` and never assumed by the prover)."
            ),
        }
    }
}

impl<'r> Prover<'r> {
    /// The first non-O(1) construct in the condition `e` of an ordinary
    /// (non-`spec`) contract, of `enclosing_def` or the local `fn`
    /// `enclosing_local`: a loop, a recursive function (transitive and local
    /// recursion included), a higher-order call, an O(n) collection/string
    /// builtin, or a structural comparison on a non-scalar or recursive type.
    fn costly(&self, e: &Expr, enclosing_def: Option<DefId>, enclosing_local: Option<NodeId>) -> Option<Costly> {
        let r = self.r;
        let g = r.graph_with_dispatch();
        let mut violation: Option<(Span, String)> = None;
        let mut non_total_method = None;
        crate::totality::visit_expr_dispatches(r, e, &mut |span, u| {
            if violation.is_some() {
                return;
            }
            let poly = for_each_dispatch_def(r, u, |y| {
                if violation.is_none()
                    && self.non_o1.contains(&y)
                    && !enclosing_def.is_some_and(|ed| g.scc(ed).contains(&y))
                {
                    violation = Some((span, format!("calls `{}` (recursive or O(n))", r.def(y).name)));
                }
            });
            if let (None, Some((tr, m))) = (&violation, poly) {
                let tname = &r.trait_(tr).name;
                violation = Some((span, format!("calls `{tname}.{m}` through a type parameter, and `{tname}` doesn't declare `{m}` `total`")));
                non_total_method = Some((tname.clone(), m));
            }
        });
        crate::totality::visit_expr(e, &mut |x| {
            if violation.is_some() {
                return;
            }
            match &x.kind {
                ExprKind::For { .. } => {
                    violation = Some((x.span, "contains a `for` loop".into()));
                }
                ExprKind::While { .. } => {
                    violation = Some((x.span, "contains a `while` loop".into()));
                }
                ExprKind::Binary(BinOp::Concat, ..) => {
                    violation = Some((x.span, "uses `++` (O(n) concatenation)".into()));
                }
                ExprKind::Binary(op @ (BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge), a, _) => {
                    if let Some(ty) = self.typed.expr_types.get(&a.id) {
                        if !crate::infer::payload::is_o1_comparable(r, self.typed, ty, Some(&self.non_o1)) {
                            violation = Some((x.span, format!("uses `{}` on a non-scalar or recursive type (O(n) structural comparison)", op.as_str())));
                        }
                    }
                }
                ExprKind::Call(..) | ExprKind::Binary(BinOp::Pipe, ..) => {
                    let Some(call) = self.typed.call(r, x) else { return };
                    if is_higher_order_call(r, self.typed, &self.local_fns, x) {
                        violation = Some((x.span, "calls a higher-order function parameter or closure (unbounded cost)".into()));
                        return;
                    }
                    if let Some(arg_ty) = compare_call_arg_ty(r, self.typed, x) {
                        if !crate::infer::payload::is_o1_comparable(r, self.typed, arg_ty, Some(&self.non_o1)) {
                            violation = Some((x.span, "compares a non-scalar or recursive type (O(n) structural comparison)".into()));
                            return;
                        }
                    }
                    if let Some(crate::infer::DotCall::Fn(vref)) = call.dot {
                        match vref {
                            ValueRef::Builtin(b) => {
                                let bi = &r.builtins[b.index()];
                                if is_on_builtin(bi.name, bi.module) {
                                    let full = match bi.module {
                                        Some(m) => format!("{}::{}", m, bi.name),
                                        None => bi.name.to_string(),
                                    };
                                    violation = Some((x.span, format!("calls `{}` (an O(n) operation)", full)));
                                    return;
                                }
                            }
                            ValueRef::Def(callee) => {
                                if self.non_o1.contains(&callee) && !enclosing_def.is_some_and(|ed| g.scc(ed).contains(&callee)) {
                                    violation = Some((x.span, format!("calls `{}` (recursive or O(n))", r.def(callee).name)));
                                    return;
                                }
                            }
                            _ => {}
                        }
                    }
                    if let Some(da) = self.typed.defaults_of(x.id).find(|da| self.non_o1.contains(&da.helper) && !enclosing_def.is_some_and(|ed| g.scc(ed).contains(&da.helper))) {
                        violation = Some((x.span, format!("calls `{}` (recursive or O(n))", r.def(da.helper).name)));
                        return;
                    }
                    if let Some(inst) = self.typed.insts.get(&call.head.id) {
                        match inst.target {
                            crate::infer::Target::Value(ValueRef::Builtin(b)) => {
                                let bi = &r.builtins[b.index()];
                                if is_on_builtin(bi.name, bi.module) {
                                    let full = match bi.module {
                                        Some(m) => format!("{}::{}", m, bi.name),
                                        None => bi.name.to_string(),
                                    };
                                    violation = Some((x.span, format!("calls `{}` (an O(n) operation)", full)));
                                }
                            }
                            crate::infer::Target::Value(ValueRef::Def(cd)) => {
                                if self.non_o1.contains(&cd) && !enclosing_def.is_some_and(|ed| g.scc(ed).contains(&cd)) {
                                    violation = Some((x.span, format!("calls `{}` (recursive or O(n))", r.def(cd).name)));
                                }
                            }
                            _ => {}
                        }
                    }
                }
                ExprKind::Block(b) => {
                    for s in &b.stmts {
                        if let Stmt::Fn(lf) = s {
                            if self.non_o1_locals.contains(&lf.id) {
                                violation = Some((lf.span, format!("defines recursive or O(n) local function `{}`", lf.name)));
                                return;
                            }
                        }
                    }
                }
                ExprKind::Var(_) => match r.res.get(&x.id) {
                    Some(Res::Value(ValueRef::Builtin(b))) => {
                        let bi = &r.builtins[b.index()];
                        if is_on_builtin(bi.name, bi.module) {
                            let full = match bi.module {
                                Some(m) => format!("{}::{}", m, bi.name),
                                None => bi.name.to_string(),
                            };
                            violation = Some((x.span, format!("calls `{}` (an O(n) operation)", full)));
                        }
                    }
                    Some(Res::Value(ValueRef::Def(callee))) => {
                        if self.non_o1.contains(callee) && !enclosing_def.is_some_and(|ed| g.scc(ed).contains(callee)) {
                            violation = Some((x.span, format!("calls `{}` (recursive or O(n))", r.def(*callee).name)));
                        }
                    }
                    Some(Res::Local(LocalId(b))) => {
                        if Some(*b) != enclosing_local {
                            if let Some((lf, _)) = self.local_fns.get(b) {
                                if self.non_o1_locals.contains(b) {
                                    violation = Some((x.span, format!("calls local function `{}` (recursive or O(n))", lf.name)));
                                }
                            }
                        }
                    }
                    _ => {}
                },
                _ => {}
            }
        });
        violation.map(|(span, why)| Costly { span, why, non_total_method: non_total_method.map(|(t, m)| (t, m.to_string())) })
    }

    /// `E_RECURSIVE_CONTRACT` for an ordinary `requires` or `ensures` that is
    /// not O(1).
    pub(super) fn check_o1_contract(&mut self, fn_name: &str, enclosing_def: Option<DefId>, enclosing_local: Option<NodeId>, c: &Contract, source: SourceId) {
        let Some(costly) = self.costly(&c.expr, enclosing_def, enclosing_local) else { return };
        let spec_kw = match c.kind {
            ContractKind::Requires => "spec requires",
            ContractKind::Ensures => "spec ensures",
            _ => "spec requires",
        };
        let msg = format!("This `{}` on `{}` {} — ordinary contracts must be non-recursive O(1) pure predicates.", c.kind.as_str(), fn_name, costly.why);
        self.diags.push(Diagnostic::error("E_RECURSIVE_CONTRACT", source, costly.span, msg).with_hint(costly.hint(spec_kw)));
    }

    /// `E_INVARIANT_NOT_O1` for an `invariant` of the type `d` that is not
    /// O(1), by the rule of ordinary contracts, or that makes a lambda, a
    /// handler or a local `fn`. One that makes a value of its own type is
    /// refused already ([`crate::resolve::check_invariants_of_own_type`]).
    pub(super) fn check_o1_invariant(&mut self, d: DefId, inv: &Invariant) {
        if inv.is_spec || self.r.callables.is_recursive(CallableId::Def(d)) {
            return;
        }
        let mut makes: Option<Costly> = None;
        crate::totality::visit_expr(&inv.expr, &mut |x| {
            let why = match &x.kind {
                ExprKind::Lambda(..) => "makes a lambda",
                ExprKind::Handle(..) => "installs a handler",
                ExprKind::Block(b) if b.stmts.iter().any(|s| matches!(s, Stmt::Fn(_))) => "declares a local `fn`",
                _ => return,
            };
            makes.get_or_insert(Costly { span: x.span, why: why.into(), non_total_method: None });
        });
        let Some(costly) = self.costly(&inv.expr, None, None).or(makes) else { return };
        let di = self.r.def(d);
        let msg = format!("This `invariant` on `{}` {} — it is checked whenever a value is built (in release builds too), so it must be a non-recursive O(1) pure predicate.", di.name, costly.why);
        self.diags.push(Diagnostic::error("E_INVARIANT_NOT_O1", di.source, costly.span, msg).with_hint(costly.hint("spec invariant")));
    }

    /// The status of the clause `inv` of the type `d`, whatever the fields
    /// are: what [`ContractStatus`] says of a `requires`. A `spec` clause is
    /// never `Proved`.
    pub(super) fn invariant_status(&mut self, d: DefId, inv: &'r Invariant) -> ContractStatus {
        let di = self.r.def(d);
        let ctx = Ctx { source: di.source, ..self.ctx.clone() };
        let mut fields = self.any_fields(d);
        let (v, may_trap, _) = self.scoped(ctx, |p| p.eval_cond(&inv.expr, &mut fields)).0;
        let status = status_of(&v, may_trap);
        if status == ContractStatus::FailedStatic && !di.is_std {
            let kw = if inv.is_spec { "spec invariant" } else { "invariant" };
            self.diags.push(
                Diagnostic::error("E_CONTRACT_FAILS", di.source, inv.span, format!("This {kw} of `{0}` is always false, so no `{0}` can be made.", di.name))
                    .with_hint("Fix the condition, or remove the type."),
            );
        }
        if inv.is_spec && status == ContractStatus::Proved {
            return ContractStatus::RuntimeCheck;
        }
        status
    }

    /// Making a value with constructor `c` at `span` checks each invariant of
    /// its type, so it may trap. What is known of the fields `known` in `env`
    /// carries over to a clause as what is known of arguments does to a
    /// `requires`; the other fields may be anything.
    pub(super) fn check_construct(&mut self, span: Span, c: CtorId, known: &[KnownField], env: &Env) {
        let r = self.r;
        let ti = r.ty(r.ctor(c).type_id);
        let Some(d) = ti.def else { return };
        let invs = type_invariants(r, d);
        if invs.is_empty() {
            return;
        }
        self.note_trap();
        if !self.ctx.report_calls {
            return;
        }
        // Only fields a clause can name have a binder.
        let binder = |i: usize| r.field_binders.get(&(c, i)).copied();
        let known: Vec<(NodeId, &KnownField)> = known.iter().filter_map(|k| Some((binder(k.index)?, k))).collect();
        let mut binders: Vec<NodeId> = known.iter().map(|(id, _)| *id).collect();
        binders.extend((0..r.ctor(c).fields.len()).filter_map(binder).filter(|id| known.iter().all(|(k, _)| k != id)));
        let conds: Vec<&Expr> = invs.iter().map(|inv| &inv.expr).collect();
        let exprs: Vec<&Expr> = known.iter().map(|(_, k)| k.expr).collect();
        let vals: Vec<AV> = known.iter().map(|(_, k)| k.val.clone()).collect();
        let stale: Vec<bool> = known.iter().map(|(_, k)| k.stale).collect();
        let fields = self.build_callee_env(&binders, &conds, &exprs, &vals, &stale, env);
        // As for a `requires`, a `spec` clause is only a check at run time.
        for inv in invs.iter().filter(|inv| !inv.is_spec) {
            let (v, _, domain_trap) = self.eval_callee_cond(&inv.expr, &mut fields.clone());
            let broken = v == AV::Bool(Some(false));
            // In a `total fn`, computing it must not trap. The answer for any
            // fields at all comes first: it is one for all facts, so when it
            // is no, types nested deeper than a walk can follow are no
            // obstacle. When it is yes, what is known of these decides.
            if !broken && !(self.ctx.in_total && domain_trap && self.invariant_traps(d, inv, None) && self.invariant_traps(d, inv, Some(&fields))) {
                continue;
            }
            let cond = crate::fmt::expr_to_string(&inv.expr);
            let diag = if broken {
                Diagnostic::error("E_CONTRACT_VIOLATION", self.ctx.source, span, format!("This `{}` always breaks its type's `invariant {cond}`.", ti.name))
                    .with_hint(format!("Make it from fields that satisfy `{cond}`."))
            } else {
                let mut hint = vec![Hint::Do("make the invariant test what it needs first (`b != 0 and a % b == 0`)")];
                hint.extend((!known.is_empty()).then_some(Hint::Do("add a guard (`if ... { ... }`)")));
                hint.push(DROP_TOTAL);
                Diagnostic::error(
                    "E_TOTAL_OBLIGATION",
                    self.ctx.source,
                    span,
                    format!("Cannot prove that checking `invariant {cond}` of `{}` does not trap inside `total fn {}`.", ti.name, self.ctx.cur_fn_name),
                )
                .total_hint(&self.ctx, &hint)
            };
            let declared = format_loc(self.sources, r.def(d).source, inv.span);
            self.diags.push(diag.with_note(format!("`invariant {cond}` is declared on `{}` at {declared}.", ti.name)));
        }
    }

    /// Whether computing the clause `inv` of the type `d` may trap on a
    /// domain obligation, for some fields that `known` allows (for some
    /// fields at all when `None`): it is read as the body of a `total fn`
    /// over them. The answers are remembered: a clause that makes two values
    /// of a type whose clause makes two of another would double the work with
    /// each such type.
    fn invariant_traps(&mut self, d: DefId, inv: &'r Invariant, known: Option<&Env>) -> bool {
        let di = self.r.def(d);
        let ctx = Ctx::total(di.name.clone(), di.source, Vec::new(), None);
        let mut fields = known.cloned().unwrap_or_else(|| self.any_fields(d));
        let walk = |p: &mut Self| {
            p.eval_cond(&inv.expr, &mut fields);
        };
        let Some(known) = known else { return self.probe_traps(inv.expr.id, inv.span, ctx, walk).is_some() };
        let key = (inv.expr.id, self.allow_kernel_gather);
        if let Some((_, traps)) = self.invariant_cache.get(&key).into_iter().flatten().find(|(facts, _)| facts.same_facts(known)) {
            return *traps;
        }
        let (first, settled) = self.probe_once(inv.expr.id, inv.span, ctx, walk);
        if settled {
            self.invariant_cache.entry(key).or_default().push((known.clone(), first.is_some()));
        }
        first.is_some()
    }

    /// The fields an invariant of the type `d` can name, each of any value.
    fn any_fields(&self, d: DefId) -> Env {
        let mut env = Env::new();
        for (&(c, _), &id) in &self.r.field_binders {
            if self.r.ty(self.r.ctor(c).type_id).def == Some(d) {
                env.insert(id, AV::Top);
            }
        }
        env
    }

    /// A constructor `c` used as a value inside a `total fn`: nothing is
    /// known of the fields it will get, so computing its type's invariants
    /// must not trap for any.
    fn check_total_ctor_value(&mut self, span: Span, c: CtorId) {
        let ti = self.r.ty(self.r.ctor(c).type_id);
        let Some(d) = ti.def else { return };
        let name = &self.r.ctor(c).name;
        for inv in type_invariants(self.r, d) {
            if inv.is_spec || !self.invariant_traps(d, inv, None) {
                continue;
            }
            let cond = crate::fmt::expr_to_string(&inv.expr);
            self.diags.push(
                Diagnostic::error(
                    "E_TOTAL_OBLIGATION",
                    self.ctx.source,
                    span,
                    format!(
                        "Cannot prove that `{name}` does not trap inside `total fn {}`: `{name}` is used as a value, and checking `invariant {cond}` of `{}` may trap.",
                        self.ctx.cur_fn_name, ti.name
                    ),
                )
                .with_hint(format!("Make the invariant test what it needs first (`b != 0 and a % b == 0`), or wrap `{name}` in a lambda that checks its argument before calling `{name}` directly.")),
            );
        }
    }

    /// Warn (`W_VACUOUS_CONTRACT`) on trivially vacuous contracts such as
    /// `requires true`, `ensures true`, `ensures result == result`, `invariant true`.
    pub(super) fn check_vacuous(&mut self, kind_label: &str, owner: &str, expr: &Expr, span: Span, source: SourceId) {
        let e = unwrap_trivial(expr);
        let why = match &e.kind {
            ExprKind::Bool(true) => Some("it is literally `true`"),
            ExprKind::Unary(UnOp::Not, inner) if matches!(unwrap_trivial(inner).kind, ExprKind::Bool(false)) => Some("`not false` is always `true`"),
            ExprKind::Binary(op @ (BinOp::Eq | BinOp::Le | BinOp::Ge), a, b) if same_pure_atom(self.r, a, b) => {
                // Only warn when the operand's type is statically known reflexive
                // (`Float`/`F32` included under Law Zero): excludes type
                // variables and any type with a custom `Eq`/`Ord` impl.
                let tr_id = self.r.trait_named(if *op == BinOp::Eq { "Eq" } else { "Ord" });
                let reflexive = self.typed.expr_types.get(&a.id).is_some_and(|t| {
                    crate::infer::payload::is_reflexive(self.r, self.typed, tr_id, t)
                });
                if reflexive { Some("comparing a pure value to itself is always `true`") } else { None }
            }
            _ => None,
        };
        if let Some(why) = why {
            self.diags.push(
                Diagnostic::warning(
                    "W_VACUOUS_CONTRACT",
                    source,
                    span,
                    format!("This `{}` on `{}` is vacuous ({}).", kind_label, owner, why),
                )
                .with_hint("Write a meaningful property or remove this vacuous contract."),
            );
        }
    }

    pub(super) fn data_givens_for_def(&self, d: DefId) -> Vec<crate::types::Ty> {
        let (Some(sc), Some(vars)) = (self.typed.schemes.get(&d), self.typed.generic_vars.get(&d)) else {
            return Vec::new();
        };
        sc.preds
            .iter()
            .filter_map(|p| match p {
                crate::types::Pred::Data(t) => Some(self.typed.subst.zonk(&t.instantiate(vars))),
                _ => None,
            })
            .collect()
    }

    pub(super) fn data_givens_for_default(&self, tr: crate::resolve::TraitId, idx: u32) -> Vec<crate::types::Ty> {
        let (Some(sc), Some(vars)) = (self.typed.method_schemes.get(&(tr, idx)), self.typed.default_generic_vars.get(&(tr, idx))) else {
            return Vec::new();
        };
        sc.preds
            .iter()
            .filter_map(|p| match p {
                crate::types::Pred::Data(t) => Some(self.typed.subst.zonk(&t.instantiate(vars))),
                _ => None,
            })
            .collect()
    }

    /// Seed `env` with captured outer `var`s for local functions so branches,
    /// loops, and calls (which filter `outer_mut` on `env.get(id).is_some()`)
    /// drop stale facts about them.
    pub(super) fn seed_captured_vars_for_fn(&self, f: &FnDecl, env: &mut Env) {
        if !self.local_fns.contains_key(&f.id) || self.r.captured_vars.is_empty() {
            return;
        }
        for &id in &self.r.captured_vars {
            if env.get(&id).is_none() {
                env.insert(id, AV::Top);
            }
        }
    }

    /// Whether running non-`total` `f` may trap on a *domain* obligation it
    /// does not prove: an index or key, a divisor, a callee's `requires`, an
    /// `assert`, its own `decreases` measure at a recursive call, or a call
    /// to another such function (Int overflow is not a domain obligation).
    /// The body is walked exactly as
    /// a `total fn` body would be, and any `E_TOTAL_OBLIGATION` it raises
    /// is the answer; those diagnostics are then discarded.
    pub(super) fn domain_traps(&mut self, f: &'r FnDecl, source: SourceId) -> bool {
        // A measured helper's recursive calls must decrease its measure, as
        // in a `total fn`: otherwise it stops at the runtime `decreases` check.
        let measure = f.contracts.iter().find(|c| c.kind == ContractKind::Decreases).map(|dc| TotalDecreases {
            def: self.fn_defs.get(&f.id).copied(),
            local_id: self.local_fns.contains_key(&f.id).then_some(f.id),
            fn_name: f.name.clone(),
            params: &f.params,
            measure: &dc.expr,
        });
        let givens = match self.fn_defs.get(&f.id) {
            Some(&d) => self.data_givens_for_def(d),
            None => self.ctx.cur_data_givens.clone(),
        };
        let ctx = Ctx::total(f.name.clone(), source, givens, measure);
        let first = self.probe_traps(f.id, f.span, ctx, |p| {
            let mut env = Env::new();
            for prm in &f.params {
                env.insert(prm.id, AV::Top);
            }
            p.seed_captured_vars_for_fn(f, &mut env);
            p.check_entry_contracts(f, &mut env);
            let result = p.eval_fn_body(&f.body, &f.contracts, &mut env.clone());
            p.check_exit_contracts(f, &env, &result);
        });
        first.is_some()
    }

    /// Run `walk` (over the code at `span`) as `total` code in context `ctx`
    /// and return where it first raised an `E_TOTAL_OBLIGATION`, if it did;
    /// those diagnostics are discarded.
    /// Answers are cached by `key` (a function or initializer). A probe that
    /// reaches itself again sees no obligation the outer walk won't, so it
    /// answers "no trap" for now and nothing provisional is cached.
    fn probe_traps(&mut self, key: NodeId, span: Span, ctx: Ctx<'r>, walk: impl FnOnce(&mut Self)) -> Option<Span> {
        let cache_key = (key, self.allow_kernel_gather);
        if let Some(&first) = self.domain_cache.get(&cache_key) {
            return first;
        }
        let (first, settled) = self.probe_once(key, span, ctx, walk);
        if settled {
            self.domain_cache.insert(cache_key, first);
        }
        first
    }

    /// [`Prover::probe_traps`] without its cache, for a walk whose answer
    /// holds for more than `key` alone; and whether the answer is final.
    fn probe_once(&mut self, key: NodeId, span: Span, ctx: Ctx<'r>, walk: impl FnOnce(&mut Self)) -> (Option<Span>, bool) {
        if self.domain_probing.contains(&key) {
            self.domain_cycle = true;
            return (None, false);
        }
        if self.domain_probing.len() > 16 {
            return (Some(span), false);
        }
        self.domain_probing.push(key);
        let outer_cycle = std::mem::replace(&mut self.domain_cycle, false);
        let n_diags = self.diags.len();
        self.scoped(ctx, walk);
        let first = self.diags[n_diags..].iter().find(|d| d.code == "E_TOTAL_OBLIGATION").map(|d| d.span);
        self.diags.truncate(n_diags);
        self.domain_probing.pop();
        let cycle = std::mem::replace(&mut self.domain_cycle, outer_cycle);
        let settled = first.is_some() || !cycle || self.domain_probing.is_empty();
        self.domain_cycle |= !settled;
        (first, settled)
    }

    /// Fable H2: inside a `total fn`, a call to non-`total` `f`
    /// whose body may trap on an unproved domain obligation, or to a `@kernel`
    /// function from a non-kernel `total fn` whose body uses unproved `gather` /
    /// `scatter_add` (which traps when called outside a kernel export).
    pub(super) fn check_total_callee(&mut self, span: Span, f: &'r FnDecl, source: SourceId) {
        let kernel_from_host = !self.allow_kernel_gather && self.kernel_only.contains(&f.id);
        if !(self.ctx.report_calls && self.ctx.in_total) || (self.r.must_finish(f).is_some() && !kernel_from_host) || !self.domain_traps(f, source) {
            return;
        }
        if kernel_from_host {
            self.diags.push(
                Diagnostic::error(
                    "E_TOTAL_OBLIGATION",
                    self.ctx.source,
                    span,
                    format!(
                        "Cannot prove that `@kernel` `{}` does not trap when called directly from non-kernel `total fn {}`: `{}` uses unproved `tensor::gather` or `tensor::scatter_add`, whose index guard only applies to kernel exports (`device::compile`).",
                        f.name, self.ctx.cur_fn_name, f.name
                    ),
                )
                .total_hint(
                    &self.ctx,
                    &[
                        Hint::Do(&format!("call `{}` from a `@kernel` or plain `fn`", f.name)),
                        Hint::Do("prove its gather/scatter indices with literal rows"),
                        DROP_TOTAL,
                    ],
                ),
            );
            return;
        }
        self.diags.push(
            Diagnostic::error(
                "E_TOTAL_OBLIGATION",
                self.ctx.source,
                span,
                format!(
                    "Cannot prove that `{}` does not trap inside `total fn {}`: `{}` is not `total` and has an unproved domain obligation (an index, key, divisor, precondition, `assert` or `decreases` measure).",
                    f.name, self.ctx.cur_fn_name, f.name
                ),
            )
            .with_hint(format!("Mark `{}` as `total fn` so its preconditions are checked statically, or guard the domain condition directly.", f.name)),
        );
    }

    /// Whether top-level `let` `d` may hold a callable with unproved domain
    /// obligations or a `requires` precondition (checked when `d` is used
    /// inside a `total fn`, whether called directly or passed as a value).
    /// A `let` whose type holds no function can carry no code and is never
    /// checked. Otherwise its whole initializer is checked as `total` code:
    /// it is pure, so whatever it hands on can only come from what it runs.
    /// Returns the first operation in it that may stop the program.
    pub(super) fn let_domain_traps(&mut self, d: DefId) -> Option<Span> {
        let ItemKind::Let(l) = &self.r.item(d).kind else {
            return None;
        };
        let has_fn = self
            .typed
            .def_types
            .get(&d)
            .is_none_or(|t| crate::infer::payload::may_hold_fn(self.r, self.typed, t, false, &[]));
        if !has_fn {
            return None;
        }
        let ctx = Ctx::total(l.name.clone(), self.r.def(d).source, Vec::new(), None);
        self.probe_traps(l.value.id, l.value.span, ctx, |p| {
            p.not_run(|p| p.eval(&l.value, &mut Env::new()));
        })
    }

    pub(super) fn check_total_let_value(&mut self, span: Span, d: DefId) {
        if !(self.ctx.report_calls && self.ctx.in_total) {
            return;
        }
        let Some(at) = self.let_domain_traps(d) else { return };
        let ItemKind::Let(l) = &self.r.item(d).kind else { return };
        let (name, source) = (&l.name, self.r.def(d).source);
        // Whether what may stop can move out of the initializer and still run
        // when it did: the initializer always runs it, and it computes data
        // and reads no local.
        let constant = always_evaluated(&l.value, at).is_some_and(|x| {
            let mut reads_local = false;
            crate::totality::visit_expr(x, &mut |y| reads_local |= matches!(self.r.res.get(&y.id), Some(Res::Local(_))));
            !reads_local && self.typed.expr_types.get(&x.id).is_some_and(|t| !crate::infer::payload::may_hold_fn(self.r, self.typed, t, false, &[]))
        });
        let own_let = format!("move `{}` to a top-level `let` of its own and use that name in `{name}`", one_line(self.sources.get(source).slice(at)));
        let mut hints = Vec::new();
        if constant {
            hints.push(Hint::Do(&own_let));
        }
        hints.push(Hint::Do("make the function it uses a `total fn` without `requires`"));
        hints.push(DROP_TOTAL);
        self.diags.push(
            Diagnostic::error(
                "E_TOTAL_OBLIGATION",
                self.ctx.source,
                span,
                format!(
                    "Cannot prove that `{name}` does not trap inside `total fn {}`: top-level `let {name}` holds a function, so its whole initializer is checked as total code, and `{}` in it ({}) may stop the program.",
                    self.ctx.cur_fn_name,
                    one_line(self.sources.get(source).slice(at)),
                    format_loc(self.sources, source, at),
                ),
            )
            .total_hint(&self.ctx, &hints),
        );
    }

    /// Fable M3: inside a `total fn`, a callable used as a first-class value
    /// (passed to `map`, bound with `let`, put in an array, ...) whose domain
    /// obligations cannot be discharged at indirect call sites:
    /// - a function (even `total fn`) with a non-spec `requires` precondition,
    /// - a non-`total` function whose body has an unproved domain obligation,
    /// - a top-level `let` binding that may hold such a callable,
    /// - a domain-trapping builtin (`int::quot`, `int::rem`, `array::dot`,
    ///   `str::slice`, `str::split`, `set`) or `Index::index` / `IndexSet::set_at`.
    /// Direct calls never evaluate their callee here; they are checked in `call`.
    pub(super) fn check_total_fn_value(&mut self, e: &Expr) {
        if !(self.ctx.report_calls && self.ctx.in_total) {
            return;
        }
        let (f, source) = match self.r.res.get(&e.id) {
            Some(Res::Value(ValueRef::Def(d))) if matches!(self.r.def(*d).kind, DefKind::Fn) => {
                if self.r.def(*d).is_std {
                    let dn = self.r.def(*d).name.as_str();
                    if matches!(dn, "shared__new" | "shared::new" | "shared__swap" | "shared::swap") {
                        let is_swap = dn.ends_with("swap");
                        let val_ty = self.typed.expr_types.get(&e.id).and_then(|t| match self.typed.subst.zonk(t) {
                            crate::types::Ty::Fn(ps, _, _) => ps.get(usize::from(is_swap)).cloned(),
                            _ => None,
                        });
                        self.check_shared_domain(e.span, is_swap, val_ty.as_ref());
                        return;
                    }
                    self.check_dispatch_obligations(e.span, None, e.id, UseAt::Expr, &[], &[], &[], &Env::new());
                } else {
                    self.check_listed(e.span, e.id, UseAt::Expr, &Env::new());
                }
                match self.r.fn_decl(*d) {
                    Some(f) => (f, self.r.def(*d).source),
                    None => return,
                }
            }
            Some(Res::Value(ValueRef::Def(d))) if self.r.def(*d).kind == DefKind::Let => {
                self.check_total_let_value(e.span, *d);
                return;
            }
            Some(Res::Local(LocalId(b))) => match self.local_fns.get(b) {
                Some(&found) => found,
                None => return,
            },
            Some(Res::Value(ValueRef::Builtin(b))) => {
                let bi = &self.r.builtins[b.index()];
                if builtin_domain(bi.module, bi.name).is_some() {
                    let full = match bi.module {
                        Some(m) => format!("{m}::{}", bi.name),
                        None => bi.name.to_string(),
                    };
                    self.diags.push(
                        Diagnostic::error(
                            "E_TOTAL_OBLIGATION",
                            self.ctx.source,
                            e.span,
                            format!(
                                "Cannot prove that `{full}` does not trap inside `total fn {}`: `{full}` is used as a value and has a domain precondition that cannot be checked at indirect call sites.",
                                self.ctx.cur_fn_name
                            ),
                        )
                        .with_hint(format!("Wrap `{full}` in a lambda that checks its domain precondition before calling `{full}` directly.")),
                    );
                    return;
                }
                self.check_dispatch_obligations(e.span, None, e.id, UseAt::Expr, &[], &[], &[], &Env::new());
                return;
            }
            Some(Res::Value(ValueRef::Method(tr, idx))) => {
                let ti = self.r.trait_(*tr);
                let mname = ti.methods.get(*idx as usize).map(|m| m.name.as_str());
                let is_domain_method = self.r.modules[ti.module].is_std()
                    && ((ti.name == "Index" && mname == Some("index"))
                        || (ti.name == "IndexSet" && mname == Some("set_at")));
                if is_domain_method {
                    let mname = &ti.methods[*idx as usize].name;
                    self.diags.push(
                        Diagnostic::error(
                            "E_TOTAL_OBLIGATION",
                            self.ctx.source,
                            e.span,
                            format!(
                                "Cannot prove that `{mname}` does not trap inside `total fn {}`: `{mname}` is used as a value and has an indexing precondition that cannot be checked at indirect call sites.",
                                self.ctx.cur_fn_name
                            ),
                        )
                        .with_hint(format!("Wrap `{mname}` in a lambda that checks `.has(...)` before calling it directly.")),
                    );
                    return;
                }
                self.check_dispatch_obligations(e.span, None, e.id, UseAt::Expr, &[], &[], &[], &Env::new());
                return;
            }
            Some(Res::Value(ValueRef::Op(op))) if is_rand_int_op(self.r, *op) => {
                self.diags.push(
                    Diagnostic::error(
                        "E_TOTAL_OBLIGATION",
                        self.ctx.source,
                        e.span,
                        format!(
                            "Cannot prove that `rand_int` does not trap inside `total fn {}`: `rand_int` is used as a value and requires `lo <= hi`, which cannot be checked at indirect call sites.",
                            self.ctx.cur_fn_name
                        ),
                    )
                    .with_hint("Wrap `rand_int` in a lambda that checks `lo <= hi` before calling `rand_int(lo, hi)` directly."),
                );
                return;
            }
            Some(Res::Value(ValueRef::Ctor(c))) => {
                self.check_total_ctor_value(e.span, *c);
                return;
            }
            _ => return,
        };
        if f.contracts.iter().any(|c| c.kind == ContractKind::Requires) {
            self.diags.push(
                Diagnostic::error(
                    "E_TOTAL_OBLIGATION",
                    self.ctx.source,
                    e.span,
                    format!(
                        "Cannot prove that `{}` does not trap inside `total fn {}`: `{}` is used as a value and has a `requires` precondition that cannot be checked at indirect call sites.",
                        f.name, self.ctx.cur_fn_name, f.name
                    ),
                )
                .with_hint(format!("Wrap `{}` in a lambda that checks its `requires` condition before calling `{}` directly.", f.name, f.name)),
            );
            return;
        }
        let kernel_from_host = !self.allow_kernel_gather && self.kernel_only.contains(&f.id);
        if (self.r.must_finish(f).is_some() && !kernel_from_host) || !self.domain_traps(f, source) {
            return;
        }
        if kernel_from_host {
            self.diags.push(
                Diagnostic::error(
                    "E_TOTAL_OBLIGATION",
                    self.ctx.source,
                    e.span,
                    format!(
                        "Cannot prove that `@kernel` `{}` does not trap when used as a value in non-kernel `total fn {}`: `{}` uses unproved `tensor::gather` or `tensor::scatter_add`, whose index guard only applies to kernel exports (`device::compile`).",
                        f.name, self.ctx.cur_fn_name, f.name
                    ),
                )
                .total_hint(&self.ctx, &[Hint::Do(&format!("pass `{}` to `device::compile`", f.name)), Hint::Do("use it from a `@kernel` or plain `fn`"), DROP_TOTAL]),
            );
            return;
        }
        self.diags.push(
            Diagnostic::error(
                "E_TOTAL_OBLIGATION",
                self.ctx.source,
                e.span,
                format!(
                    "Cannot prove that `{}` does not trap inside `total fn {}`: `{}` is used as a value, is not `total`, and has an unproved domain obligation (an index, key, divisor, precondition, `assert` or `decreases` measure).",
                    f.name, self.ctx.cur_fn_name, f.name
                ),
            )
            .with_hint(format!("Mark `{}` as `total fn` so its preconditions are checked statically, or guard the domain condition inside it.", f.name)),
        );
    }

    /// Record a domain obligation site met during the main walk (not while
    /// probing another function's body or evaluating a condition quietly).
    /// `proved` must be false outside a `total` context.
    pub(super) fn note_site(&mut self, node: NodeId, kind: DomainKind, sub: u32, proved: bool) {
        if !self.ctx.report_calls || !self.domain_probing.is_empty() {
            return;
        }
        let Some(def) = self.cur_def else { return };
        let key = (node, kind, sub);
        match self.sites.get_mut(&key) {
            Some(entry) => entry.1 &= proved,
            None => {
                self.sites.insert(key, (def, proved));
                self.site_order.push(key);
            }
        }
    }

    /// Fable M2: an `assert` inside a `total fn` must be proved statically.
    /// The site is the `assert` expression.
    pub(super) fn check_total_assert(&mut self, site: NodeId, span: Span, cond: &Expr, v: &AV) {
        if !self.ctx.report_calls {
            return;
        }
        let proved = self.ctx.in_total && *v == AV::Bool(Some(true));
        self.note_site(site, DomainKind::Assert, 0, proved);
        if proved || !self.ctx.in_total {
            return;
        }
        let c_s = crate::fmt::expr_to_string(cond);
        self.diags.push(
            Diagnostic::error(
                "E_TOTAL_OBLIGATION",
                self.ctx.source,
                span,
                format!("Cannot prove `assert {c_s}` inside `total fn {}`: a `total fn` may not trap on unproved assertions.", self.ctx.cur_fn_name),
            )
            .total_hint(&self.ctx, &[Hint::Lift("lift the condition into `requires`"), Hint::Do("handle it with `if`"), Hint::Drop("remove `total`")]),
        );
    }

    /// Enforce indexing domain obligation inside a `total fn`, and record
    /// the site (`site`, `sub`: see [`DomainSite`]).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_index_obligation(
        &mut self,
        site: NodeId,
        sub: u32,
        span: Span,
        base: &Expr,
        base_ty: Option<crate::types::Ty>,
        idx: &Expr,
        idx_av: &AV,
        base_stale: bool,
        idx_stale: bool,
        env: &Env,
    ) {
        if !self.ctx.report_calls {
            return;
        }
        use crate::types::{Ty, TyCon};
        let kind = if matches!(base_ty, Some(Ty::Con(TyCon::Array, _))) { DomainKind::ArrayIndex } else { DomainKind::KeyIndex };
        if !self.ctx.in_total {
            self.note_site(site, kind, sub, false);
            return;
        }
        let b_s = crate::fmt::expr_to_string(base);
        let i_s = crate::fmt::expr_to_string(idx);
        let has_key = !base_stale && !idx_stale && self.prove_has_key(base, idx, env);
        match base_ty {
            // v0.8: a tensor index is in range by its type (`Fin[n]`, a
            // `derive(Ix)` enum, or the runtime set the tensor is over).
            Some(Ty::Con(TyCon::Tensor, _)) => {
                self.note_site(site, kind, sub, true);
            }
            Some(Ty::Con(TyCon::Array, _)) => {
                if has_key {
                    self.note_site(site, kind, sub, true);
                    return;
                }
                let nonneg = if idx_stale {
                    idx_av.iv().lo.is_some_and(|l| l >= 0)
                } else {
                    self.prove_nonneg(idx, idx_av, env)
                };
                let upper = if base_stale {
                    false
                } else if idx_stale {
                    self.prove_lt_len_iv(idx_av, base, env)
                } else {
                    self.prove_lt_len(idx, idx_av, base, env)
                };
                if nonneg && upper {
                    self.note_site(site, kind, sub, true);
                    return;
                }
                let missing = match (nonneg, upper) {
                    (false, false) => format!("0 <= {i_s} and {i_s} < len({b_s})"),
                    (false, true) => format!("0 <= {i_s}"),
                    (true, false) => format!("{i_s} < len({b_s})"),
                    (true, true) => unreachable!(),
                };
                self.note_site(site, kind, sub, false);
                let guard = format!("add a guard (`if 0 <= {i_s} and {i_s} < len({b_s}) {{ ... }}`)");
                let looping = format!("loop with `for i in {b_s}.indices()`");
                let lift = format!("lift `requires 0 <= {i_s} and {i_s} < len({b_s})` into the signature");
                let bind = format!(
                    "bind the array to a local (`let xs = {b_s}`) before guarding (`if 0 <= {i_s} and {i_s} < len(xs) {{ ... }}`) or looping (`for i in xs.indices()`)"
                );
                let hint = if self.path(base).is_some() || matches!(unwrap_trivial(base).kind, ExprKind::Array(_)) {
                    vec![Hint::Do(&guard), Hint::Do(&looping), Hint::Lift(&lift), DROP_TOTAL]
                } else {
                    vec![Hint::Do(&bind), DROP_TOTAL]
                };
                self.diags.push(
                    Diagnostic::error(
                        "E_TOTAL_OBLIGATION",
                        self.ctx.source,
                        span,
                        format!(
                            "Cannot prove array index `{b_s}[{i_s}]` is in bounds inside `total fn {}` (missing `{missing}`).",
                            self.ctx.cur_fn_name
                        ),
                    )
                    .total_hint(&self.ctx, &hint),
                );
            }
            Some(Ty::Con(TyCon::Adt(tid), _))
                if self.r.modules[self.r.ty(tid).module].is_std()
                    && matches!(self.r.ty(tid).name.as_str(), "Dict" | "SortedDict") =>
            {
                if has_key {
                    self.note_site(site, kind, sub, true);
                    return;
                }
                self.note_site(site, kind, sub, false);
                let guard = format!("add a guard (`if {b_s}.contains({i_s}) {{ ... }}`)");
                let get = format!("use `{b_s}.get({i_s})` or `{b_s}.get_or({i_s}, default)`");
                let lift = format!("lift `requires {b_s}.contains({i_s})` into the signature");
                let bind = format!("bind the map to a local (`let d = {b_s}`) before guarding (`if d.contains({i_s}) {{ ... }}`)");
                let hint = if self.path(base).is_some() || matches!(unwrap_trivial(base).kind, ExprKind::Dict(_)) {
                    vec![Hint::Do(&guard), Hint::Do(&get), Hint::Lift(&lift), DROP_TOTAL]
                } else {
                    vec![Hint::Do(&bind), Hint::Do("use `get`/`get_or`"), DROP_TOTAL]
                };
                self.diags.push(
                    Diagnostic::error(
                        "E_TOTAL_OBLIGATION",
                        self.ctx.source,
                        span,
                        format!(
                            "Cannot prove key `{i_s}` is present in `{b_s}` for `{b_s}[{i_s}]` inside `total fn {}` (missing `{b_s}.contains({i_s})`).",
                            self.ctx.cur_fn_name
                        ),
                    )
                    .total_hint(&self.ctx, &hint),
                );
            }
            _ => {
                if has_key {
                    self.note_site(site, kind, sub, true);
                    return;
                }
                self.note_site(site, kind, sub, false);
                let guard = format!("add a guard (`if {b_s}.has({i_s}) {{ ... }}`)");
                let lift = format!("lift `requires {b_s}.has({i_s})` into the signature");
                let bind = format!("bind the collection to a local (`let c = {b_s}`) before guarding (`if c.has({i_s}) {{ ... }}`)");
                let hint = if self.path(base).is_some() {
                    vec![Hint::Do(&guard), Hint::Lift(&lift), DROP_TOTAL]
                } else {
                    vec![Hint::Do(&bind), DROP_TOTAL]
                };
                self.diags.push(
                    Diagnostic::error(
                        "E_TOTAL_OBLIGATION",
                        self.ctx.source,
                        span,
                        format!(
                            "Cannot prove key `{i_s}` is present in `{b_s}` for `{b_s}[{i_s}]` inside `total fn {}` (missing `{b_s}.has({i_s})`).",
                            self.ctx.cur_fn_name
                        ),
                    )
                    .total_hint(&self.ctx, &hint),
                );
            }
        }
    }

    /// Enforce non-zero divisor obligation inside a `total fn`, and record
    /// the site (the `%` or `int::quot`/`int::rem` call expression).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_nonzero_divisor(&mut self, site: NodeId, span: Span, op_label: &str, denom: &Expr, denom_av: &AV, denom_stale: bool, env: &Env) {
        if !self.ctx.report_calls {
            return;
        }
        let nz = if denom_stale {
            let iv = denom_av.iv();
            iv.lo.is_some_and(|l| l > 0) || iv.hi.is_some_and(|h| h < 0)
        } else {
            self.prove_neq_zero(denom, denom_av, env)
        };
        let proved = self.ctx.in_total && nz;
        self.note_site(site, DomainKind::Divisor, 0, proved);
        if proved || !self.ctx.in_total {
            return;
        }
        let d_s = crate::fmt::expr_to_string(denom);
        self.diags.push(
            Diagnostic::error(
                "E_TOTAL_OBLIGATION",
                self.ctx.source,
                span,
                format!(
                    "Cannot prove divisor `{d_s}` is non-zero in `{op_label}` inside `total fn {}` (missing `{d_s} != 0`).",
                    self.ctx.cur_fn_name
                ),
            )
            .total_hint(
                &self.ctx,
                &[Hint::Do(&format!("add a guard (`if {d_s} != 0 {{ ... }}`)")), Hint::Lift(&format!("lift `requires {d_s} != 0` into the signature")), DROP_TOTAL],
            ),
        );
    }

    /// `a <= b` from intervals or difference constraints.
    fn prove_le(&self, a: &Expr, a_av: &AV, a_stale: bool, b: &Expr, b_av: &AV, b_stale: bool, env: &Env) -> bool {
        if let (Some(ah), Some(bl)) = (a_av.iv().hi, b_av.iv().lo) {
            if ah <= bl {
                return true;
            }
        }
        if a_stale || b_stale {
            return false;
        }
        match (self.eval_linear(a, env), self.eval_linear(b, env).and_then(|l| l.add(Linear::Const(1)))) {
            (Some(la), Some(lb)) => self.prove_linear_lt(la, lb, env),
            _ => false,
        }
    }

    /// `Rand.rand_int(lo, hi)` traps on `lo > hi`, so inside a
    /// `total fn` the caller must statically prove `lo <= hi`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_rand_int_domain(
        &mut self,
        span: Span,
        lo: &Expr,
        lo_v: &AV,
        lo_stale: bool,
        hi: &Expr,
        hi_v: &AV,
        hi_stale: bool,
        env: &Env,
    ) {
        if !(self.ctx.report_calls && self.ctx.in_total) {
            return;
        }
        if !self.prove_le(lo, lo_v, lo_stale, hi, hi_v, hi_stale, env) {
            let lo_s = crate::fmt::expr_to_string(lo);
            let hi_s = crate::fmt::expr_to_string(hi);
            self.diags.push(
                Diagnostic::error(
                    "E_TOTAL_OBLIGATION",
                    self.ctx.source,
                    span,
                    format!(
                        "Cannot prove `{lo_s} <= {hi_s}` for `rand_int({lo_s}, {hi_s})` inside `total fn {}`.",
                        self.ctx.cur_fn_name
                    ),
                )
                .total_hint(
                    &self.ctx,
                    &[
                        Hint::Do(&format!("add a guard (`if {lo_s} <= {hi_s} {{ ... }}`)")),
                        Hint::Lift(&format!("lift `requires {lo_s} <= {hi_s}` into the signature")),
                        DROP_TOTAL,
                    ],
                ),
            );
        }
    }

    /// Fable Medium: enforce the domain of a trapping string / bit builtin
    /// inside a `total fn`, and record the site (the call expression):
    /// `str::slice(s, a, b)` needs `0 <= a <= b <= str::char_len(s)`,
    /// `str::split(s, sep)` a non-empty `sep`, `bit_shl` / `bit_shr` a shift
    /// amount in `0..64`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_builtin_domain(
        &mut self,
        site: NodeId,
        span: Span,
        module: Option<&str>,
        name: &str,
        args: &[&Expr],
        vals: &[AV],
        arg_stale: &[bool],
        env: &Env,
    ) {
        if !self.ctx.report_calls {
            return;
        }
        let Some(dom) = builtin_domain(module, name) else { return };
        if module == Some("tensor") {
            return self.check_tensor_domain(site, span, name, args, vals, arg_stale, env);
        }
        if dom == BuiltinDomain::ToInt {
            if args.len() != 1 {
                return;
            }
            let proved = matches!(vals.first(), Some(AV::Float(x)) if x.fits_i64());
            if !proved {
                self.note_trap();
                if self.ctx.in_total {
                    let s_x = crate::fmt::expr_to_string(args[0]);
                    self.diags.push(
                        Diagnostic::error(
                            "E_TOTAL_OBLIGATION",
                            self.ctx.source,
                            span,
                            format!(
                                "Cannot prove that `to_int({s_x})` does not trap inside `total fn {}` (argument must be finite and within the `Int` range `[-2^63, 2^63)`).",
                                self.ctx.cur_fn_name
                            ),
                        )
                        .total_hint(
                            &self.ctx,
                            &[
                                Hint::Do(&format!("use `float::checked_to_int({s_x})`, which returns `None` instead of trapping. Or bind the value and check its range first: `let x = ...` then `if x >= -9223372036854775808.0 and x < 9223372036854775808.0 {{ to_int(x) }} else {{ ... }}`")),
                                Hint::DropSentence("Or drop `total`"),
                            ],
                        ),
                    );
                }
            }
            return;
        }
        let kind = match (dom, args.len()) {
            (BuiltinDomain::StrSlice, 3) => DomainKind::StrSlice,
            (BuiltinDomain::StrSplit, 2) => DomainKind::Separator,
            (BuiltinDomain::ShiftAmount, 2) => DomainKind::ShiftAmount,
            _ => return,
        };
        if !self.ctx.in_total {
            self.note_site(site, kind, 0, false);
            return;
        }
        let av = |i: usize| vals.get(i).cloned().unwrap_or(AV::Top);
        let stale = |i: usize| arg_stale.get(i).copied().unwrap_or(false);
        let s_of = |e: &Expr| crate::fmt::expr_to_string(e);
        let missing: Vec<String> = match kind {
            DomainKind::StrSlice => {
                let (s, a, b) = (unwrap_trivial(args[0]), args[1], args[2]);
                let mut miss = Vec::new();
                let a_nonneg = if stale(1) { av(1).iv().lo.is_some_and(|l| l >= 0) } else { self.prove_nonneg(a, &av(1), env) };
                if !a_nonneg {
                    miss.push(format!("0 <= {}", s_of(a)));
                }
                if !self.prove_le(a, &av(1), stale(1), b, &av(2), stale(2), env) {
                    miss.push(format!("{} <= {}", s_of(a), s_of(b)));
                }
                let chars = match (&s.kind, self.path(s)) {
                    (ExprKind::Str(lit), _) => Some(Linear::Const(lit.chars().count() as i128)),
                    (_, Some(p)) if !stale(0) => Some(Linear::Single(Atom::CharLen(p), 0)),
                    _ => None,
                };
                let upper = match (&s.kind, av(2).iv().hi) {
                    (ExprKind::Str(lit), Some(h)) if (h as i128) <= lit.chars().count() as i128 => true,
                    _ if !stale(2) => match (self.eval_linear(b, env), chars.and_then(|c| c.add(Linear::Const(1)))) {
                        (Some(lb), Some(lc)) => self.prove_linear_lt(lb, lc, env),
                        _ => false,
                    },
                    _ => false,
                };
                if !upper {
                    miss.push(format!("{} <= str::char_len({})", s_of(b), s_of(s)));
                }
                miss
            }
            DomainKind::Separator => {
                let sep = unwrap_trivial(args[1]);
                let ok = match (&sep.kind, self.path(sep)) {
                    (ExprKind::Str(lit), _) => !lit.is_empty(),
                    (_, Some(p)) if !stale(1) => env.is_neq_zero(Atom::Len(p)) || self.prove_linear_pos(Linear::Single(Atom::Len(p), 0), env),
                    _ => false,
                };
                if ok {
                    vec![]
                } else {
                    vec![format!("len({}) > 0", s_of(sep))]
                }
            }
            _ => {
                let n = args[1];
                let mut miss = Vec::new();
                let n_nonneg = if stale(1) { av(1).iv().lo.is_some_and(|l| l >= 0) } else { self.prove_nonneg(n, &av(1), env) };
                if !n_nonneg {
                    miss.push(format!("0 <= {}", s_of(n)));
                }
                let below = av(1).iv().hi.is_some_and(|h| h <= 63)
                    || (!stale(1) && self.eval_linear(n, env).is_some_and(|l| self.prove_linear_lt(l, Linear::Const(64), env)));
                if !below {
                    miss.push(format!("{} < 64", s_of(n)));
                }
                miss
            }
        };
        self.note_site(site, kind, 0, missing.is_empty());
        if missing.is_empty() {
            return;
        }
        let call = match module {
            Some(m) => format!("{m}::{name}"),
            None => name.to_string(),
        };
        let miss = missing.join(" and ");
        self.diags.push(
            Diagnostic::error(
                "E_TOTAL_OBLIGATION",
                self.ctx.source,
                span,
                format!("Cannot prove that `{call}` does not trap inside `total fn {}` (missing `{miss}`).", self.ctx.cur_fn_name),
            )
            .total_hint(
                &self.ctx,
                &[Hint::Do(&format!("add a guard (`if {miss} {{ ... }}`)")), Hint::Lift(&format!("lift `requires {miss}` into the signature")), DROP_TOTAL],
            ),
        );
    }

    /// rc2 (Neon H6): the v0.8 tensor builtins that trap at run time are
    /// domain obligations inside a `total fn` (`E_TOTAL_OBLIGATION`):
    /// - `tensor::from_array(xs)`: `len(xs)` is the result shape's size;
    /// - `tensor::from_bytes(b)`: exact wire length and valid Bool bytes;
    /// - `tensor::permute` / `slice`: valid axes or windows and matching result;
    /// - `tensor::refine_shape(xs, (r, c))`: `r * c == len(xs)`;
    /// - `tensor::window(t, start, len)`: `0 <= start`, `0 <= len` and
    ///   `start + len <= dim`;
    /// - `tensor::gather` / `tensor::scatter_add`: every index is a row of
    ///   the table (proved only for literal indices; a `@kernel` reports
    ///   index validity as its exported guard result instead);
    /// - integer `tensor::div`: no zero divisor (`/` is not defined on
    ///   integer tensors);
    /// - `tensor::cast_i64` / `cast_i32` from a float tensor: every element
    ///   is finite and in range.
    ///
    /// Discharge is syntactic: literal arrays (inline, or a `let`-bound
    /// local), lengths the environment knows exactly, and the prover's
    /// interval and difference facts for `window` bounds.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_tensor_domain(&mut self, site: NodeId, span: Span, name: &str, args: &[&Expr], vals: &[AV], arg_stale: &[bool], env: &Env) {
        use crate::types::Ty;
        let av = |i: usize| vals.get(i).cloned().unwrap_or(AV::Top);
        let stale = |i: usize| arg_stale.get(i).copied().unwrap_or(false);
        let s_of = |e: &Expr| crate::fmt::expr_to_string(e);
        let ty_of = |e: &Expr| self.typed.expr_types.get(&e.id).map(|t| self.typed.subst.zonk(t));
        let tensor_parts = |t: Option<Ty>| match t {
            Some(Ty::Con(crate::types::TyCon::Tensor, a)) if a.len() == 2 => Some((a[0].clone(), a[1].clone())),
            _ => None,
        };
        let dims_of = |e: &Expr| tensor_parts(ty_of(e)).map(|(_, s)| crate::tensor::lang::static_dims(self.r, &s));
        let is_float = |e: &Expr| tensor_parts(ty_of(e)).and_then(|(d, _)| crate::tensor::lang::dtype_of_ty(&d)).is_some_and(|d| d.is_float());
        let is_int = |e: &Expr| tensor_parts(ty_of(e)).and_then(|(d, _)| crate::tensor::lang::dtype_of_ty(&d)).is_some_and(|d| d.is_int());
        // A `@kernel` body, or a function used only inside kernels (Fable
        // H3): allowed only when checking in a kernel context, never when a
        // non-kernel `total fn` invokes or aliases a `@kernel`.
        let in_kernel = self.allow_kernel_gather;
        let missing: Option<String> = match (name, args.len()) {
            ("from_bytes", 1) => {
                let want = self.tensor_wire_layout(site);
                let ok = !stale(0) && want.is_some_and(|(len, boolean)| self.valid_tensor_bytes(args[0], len, boolean, env));
                (!ok).then(|| match want {
                    Some((n, true)) => format!("len({}) == {n} and every byte is 0 or 1", s_of(args[0])),
                    Some((n, false)) => format!("len({}) == {n}", s_of(args[0])),
                    None => "a known tensor dtype and byte count".to_string(),
                })
            }
            ("from_array", 1) => {
                let want = tensor_parts(self.typed.expr_types.get(&site).map(|t| self.typed.subst.zonk(t)))
                    .and_then(|(_, s)| crate::tensor::lang::shape_axes(&s).iter().try_fold(1u64, |acc, a| acc.checked_mul(crate::tensor::lang::axis_static_size(self.r, a)?)));
                let ok = !stale(0) && want.is_some_and(|n| self.array_len_is(args[0], n as i128, env));
                (!ok).then(|| match want {
                    Some(n) => format!("len({}) == {}", s_of(args[0]), n),
                    None => format!("len({}) == the size of a shape known only at run time", s_of(args[0])),
                })
            }
            ("refine_shape", 2 | 3) => {
                let dims = match &unwrap_trivial(args[1]).kind {
                    ExprKind::Tuple(items) if items.len() == 2 => {
                        let lit = |e: &Expr| match tlit(e) {
                            Some(TLit::Int(v)) if v >= 0 => Some(v),
                            _ => None,
                        };
                        lit(&items[0]).zip(lit(&items[1]))
                    }
                    _ => None,
                };
                let ok = !stale(0) && dims.and_then(|(r, c)| (r as i128).checked_mul(c as i128)).is_some_and(|n| self.array_len_is(args[0], n, env));
                (!ok).then(|| format!("the dims of {} multiply to len({})", s_of(args[1]), s_of(args[0])))
            }
            ("window", 3 | 4) => {
                let (start, len) = (args[1], args[2]);
                let rank1 = tensor_parts(ty_of(args[0]))
                    .and_then(|(_, s)| {
                        crate::tensor::lang::single_axis_of(self.r, &s)
                            .map(|ax| crate::tensor::lang::axis_dim(self.r, ax))
                    });
                let dim = rank1.filter(|d| *d >= 0);
                // v0.8-final (Fable H2): a runtime-sized axis is bounded by
                // the tensor's length atom (`tensor::len(x)`, equal to
                // `len(xs)` for `with x <- tensor::sized(xs)`).
                let dyn_len = if stale(0) {
                    None
                } else {
                    rank1
                        .filter(|d| *d < 0)
                        .and_then(|_| self.path(unwrap_trivial(args[0])))
                        .map(|p| Linear::Single(Atom::Len(p), 1))
                };
                let mut miss = Vec::new();
                if rank1.is_none() {
                    miss.push(format!("{} has rank 1", s_of(args[0])));
                }
                let start_nonneg = if stale(1) { av(1).iv().lo.is_some_and(|l| l >= 0) } else { self.prove_nonneg(start, &av(1), env) };
                if !start_nonneg {
                    miss.push(format!("0 <= {}", s_of(start)));
                }
                let len_nonneg = if stale(2) { av(2).iv().lo.is_some_and(|l| l >= 0) } else { self.prove_nonneg(len, &av(2), env) };
                if !len_nonneg {
                    miss.push(format!("0 <= {}", s_of(len)));
                }
                let end = || {
                    if stale(1) || stale(2) {
                        return None;
                    }
                    self.eval_linear(start, env).zip(self.eval_linear(len, env)).and_then(|(a, b)| a.add(b))
                };
                let fits = match (dim, dyn_len) {
                    (Some(d), _) => {
                        let by_iv = matches!((av(1).iv().hi, av(2).iv().hi), (Some(a), Some(b)) if (a as i128) + (b as i128) <= d as i128);
                        by_iv || end().is_some_and(|l| self.prove_linear_lt(l, Linear::Const(d as i128 + 1), env))
                    }
                    (None, Some(bound)) => end().is_some_and(|l| self.prove_linear_lt(l, bound, env)),
                    (None, None) => false,
                };
                if !fits {
                    let d = match dim {
                        Some(d) => d.to_string(),
                        None => format!("tensor::len({})", s_of(args[0])),
                    };
                    miss.push(format!("{} + {} <= {}", s_of(start), s_of(len), d));
                }
                (!miss.is_empty()).then(|| miss.join(" and "))
            }
            ("gather", 2) | ("scatter_add", 3) if !in_kernel => {
                let rows = dims_of(args[0]).and_then(|d| d.first().copied()).filter(|d| *d >= 0);
                let ok = rows.is_some_and(|v| self.tensor_literals(args[1]).is_some_and(|xs| xs.iter().all(|x| matches!(x, TLit::Int(i) if *i >= 0 && (*i as i128) < v as i128))));
                (!ok).then(|| format!("every index in {} names a row of {}", s_of(args[1]), s_of(args[0])))
            }
            ("div", 2) if is_int(args[1]) => self.check_tensor_int_divisor(args[1]),
            ("cast_i64", 1) if is_float(args[0]) => {
                let dt = tensor_parts(ty_of(args[0])).and_then(|(d, _)| crate::tensor::lang::dtype_of_ty(&d));
                let ok = dt.zip(self.tensor_literals(args[0])).is_some_and(|(dt, xs)| {
                    xs.iter().all(|x| {
                        let raw = match x {
                            TLit::Int(i) => *i as f64,
                            TLit::Float(f) => *f,
                        };
                        float_fits_i64(dt.round(raw))
                    })
                });
                (!ok).then(|| format!("every element of {} is finite and fits Int", s_of(args[0])))
            }
            ("reshape" | "broadcast" | "softmax", 1) | ("concatenate" | "permute" | "dot", 2) | ("slice", 3) | ("layernorm", 4) | ("conv2d", 2) => self.shape_obligation(site, name, args),
            _ => None,
        };
        let Some(miss) = missing else { return };
        self.note_trap();
        if !self.ctx.in_total {
            return;
        }
        let guard = format!("guard the call (`if {miss} {{ ... }}`) where the prover can see it");
        let hint = match name {
            "gather" | "scatter_add" => vec![
                Hint::Do("index with literal rows (`tensor::from_array([...])`)"),
                Hint::Do("export the function as a `@kernel` (whose module reports index validity)"),
                DROP_TOTAL,
            ],
            "from_array" => vec![
                Hint::Do("give the array a literal length that matches the shape"),
                Hint::Do("use `with x <- tensor::sized(xs)` for a size from data"),
                DROP_TOTAL,
            ],
            "from_bytes" => vec![
                Hint::Do("supply exactly the bytes required by the result type. For Bool, prove every byte is 0 or 1"),
                Hint::DropSentence("Otherwise drop `total`"),
            ],
            "permute" | "slice" => vec![Hint::Do("use literal arrays that fit the input and agree with the result shape"), DROP_TOTAL],
            "reshape" | "broadcast" | "concatenate" | "layernorm" | "conv2d" | "softmax" | "dot" => {
                vec![Hint::Do("use shapes whose sizes the checker can match (static sizes, or the same index sets on both sides)"), DROP_TOTAL]
            }
            _ => vec![Hint::Do(&guard), Hint::Do("compute in a form it can check"), DROP_TOTAL],
        };
        self.diags.push(
            Diagnostic::error(
                "E_TOTAL_OBLIGATION",
                self.ctx.source,
                span,
                format!("Cannot prove that `tensor::{name}` does not trap inside `total fn {}` (missing `{miss}`).", self.ctx.cur_fn_name),
            )
            .total_hint(&self.ctx, &hint),
        );
    }

    /// `shared::new` traps if a closure hides a
    /// continuation at runtime, and `shared::swap` additionally traps on a
    /// reference cycle of `Shared` cells. Inside `total fn`, require the
    /// stored value's type to be provably free of functions/continuations (and
    /// for `shared::swap`, free of `Shared` cells).
    pub(super) fn check_shared_domain(&mut self, span: Span, is_swap: bool, val_ty: Option<&crate::types::Ty>) {
        if !self.ctx.report_calls {
            return;
        }
        let unsafe_ty = val_ty.is_none_or(|t| crate::infer::payload::may_hold_fn(self.r, self.typed, t, is_swap, &self.ctx.cur_data_givens));
        if !unsafe_ty {
            return;
        }
        self.note_trap();
        if !self.ctx.in_total {
            return;
        }
        let (call, why) = if is_swap {
            ("shared::swap", "the swapped value may contain a `Shared` cell (which can form a cycle) or a closure/unknown type (which can capture a continuation)")
        } else {
            ("shared::new", "the stored value may contain a closure or unknown type (which can capture a continuation)")
        };
        self.diags.push(
            Diagnostic::error(
                "E_TOTAL_OBLIGATION",
                self.ctx.source,
                span,
                format!("Cannot prove that `{call}` does not trap inside `total fn {}`: {why}.", self.ctx.cur_fn_name),
            )
            .total_hint(&self.ctx, &[Hint::Do("store concrete plain data without `Shared` cells or closures inside `total fn`"), DROP_TOTAL]),
        );
    }

    /// Only look through immutable bindings. A mutable slot can have
    /// changed since initialization, including in a later argument.
    fn tensor_arg<'a>(&'a self, e: &'a Expr) -> &'a Expr {
        let e = unwrap_trivial(e);
        if let Some(id) = self.local(e) {
            return self.let_inits.get(&id).map_or(e, |init| unwrap_trivial(init));
        }
        if matches!(e.kind, ExprKind::Var(_)) {
            if let Some(Res::Value(ValueRef::Def(d))) = self.r.res.get(&e.id) {
                if self.r.def(*d).kind == DefKind::Let {
                    if let ItemKind::Let(l) = &self.r.item(*d).kind {
                        return unwrap_trivial(&l.value);
                    }
                }
            }
        }
        e
    }

    fn literal_dims(&self, e: &Expr) -> Option<Vec<u64>> {
        let ExprKind::Array(items) = &self.tensor_arg(e).kind else { return None };
        items.iter().map(|x| match tlit(self.tensor_arg(x))? {
            TLit::Int(n) => u64::try_from(n).ok(),
            TLit::Float(_) => None,
        }).collect()
    }

    /// Wire size and whether the element encoding restricts byte values.
    fn tensor_wire_layout(&self, site: NodeId) -> Option<(u64, bool)> {
        use crate::tensor::{lang, DType};
        use crate::types::{Ty, TyCon};
        let Ty::Con(TyCon::Tensor, args) = self.typed.expr_types.get(&site)? else { return None };
        let dt = lang::dtype_of_ty(args.first()?)?;
        let width = match dt {
            DType::F64 | DType::I64 => 8,
            DType::F32 | DType::I32 => 4,
            DType::F16 | DType::BF16 => 2,
            DType::Bool => 1,
        };
        let len = lang::shape_axes(args.get(1)?).iter().try_fold(width, |n: u64, a| n.checked_mul(lang::axis_static_size(self.r, a)?))?;
        Some((len, dt == DType::Bool))
    }

    fn valid_tensor_bytes(&self, e: &Expr, len: u64, boolean: bool, env: &Env) -> bool {
        if (!boolean || len == 0) && self.array_len_is(e, len as i128, env) {
            return true;
        }
        let Some((callee, args)) = self.tensor_arg(e).call_parts() else { return false };
        let [arg] = args.as_slice() else { return false };
        match self.r.res.get(&callee.id) {
            Some(Res::Value(ValueRef::Def(d))) if self.r.def(*d).is_std && matches!(self.r.def(*d).name.as_str(), "bytes__from_string" | "bytes::from_string") => {
                matches!(&self.tensor_arg(arg).kind, ExprKind::Str(s) if s.len() as u64 == len && (!boolean || s.bytes().all(|b| b <= 1)))
            }
            Some(Res::Value(ValueRef::Builtin(b))) => {
                let bi = &self.r.builtins[b.index()];
                bi.module == Some("tensor") && bi.name == "to_bytes"
                    && self.tensor_wire_layout(arg.id).is_some_and(|(n, is_bool)| n == len && (!boolean || is_bool || n == 0))
            }
            _ => false,
        }
    }

    /// v0.8-final (Fable H6): the shape builtins whose result shape the
    /// type leaves free trap at run time unless the shapes agree, so inside
    /// a `total fn` they are obligations. Discharge is syntactic: an axis
    /// matches another of the same static size or the very same index set
    /// (`r` and `r`), never two different runtime sets. (Two static shapes
    /// that disagree are compile errors.) `None` when proved, else the
    /// missing fact.
    fn shape_obligation(&self, site: NodeId, name: &str, args: &[&Expr]) -> Option<String> {
        use crate::tensor::lang::{axis_static_size, shape_axes};
        use crate::types::{Ty, TyCon};
        let r = self.r;
        let shape = |t: Option<&Ty>| match t.map(|t| self.typed.subst.zonk(t)) {
            Some(Ty::Con(TyCon::Tensor, a)) if a.len() == 2 => Some(a[1].clone()),
            _ => None,
        };
        let arg_shape = |i: usize| shape(args.get(i).and_then(|e| self.typed.expr_types.get(&e.id)));
        let result = shape(self.typed.expr_types.get(&site));
        // Inside `total fn`, an unconstrained result shape
        // variable (`Ty::Var(_)`) can unify across incompatible calls or default
        // to `()` during lowering, so every shape-changing op must match an
        // explicit or constrained result shape.
        let free = matches!(result, Some(Ty::Var(_)));
        let text = |s: &Option<Ty>| match s {
            Some(t) => crate::types::TyPrinter::new(r, &self.typed.subst).ty(t),
            None => "?".to_string(),
        };
        let axes = |s: &Option<Ty>| s.as_ref().map(shape_axes);
        let size = |a: &Ty| axis_static_size(r, a);
        let same = |a: &Ty, b: &Ty| a == b || matches!((size(a), size(b)), (Some(m), Some(n)) if m == n);
        let (x, s_x) = (arg_shape(0), crate::fmt::expr_to_string(args[0]));
        match name {
            "permute" | "slice" => {
                // A generic shape can specialize to a tuple of any rank.
                let ok = !free && axes(&x).zip(axes(&result)).is_some_and(|(xa, za)| {
                    let rank = xa.len();
                    if !xa.iter().all(|a| crate::tensor::lang::is_axis_set(r, a)) || za.len() != rank {
                        return false;
                    }
                    let Some(first) = self.literal_dims(args[1]).filter(|v| v.len() == rank) else { return false };
                    if name == "permute" {
                        let mut seen = vec![false; rank];
                        first.iter().enumerate().all(|(i, &axis)| {
                            let Ok(p) = usize::try_from(axis) else { return false };
                            p < rank && !std::mem::replace(&mut seen[p], true) && same(&xa[p], &za[i])
                        })
                    } else {
                        let Some(lens) = self.literal_dims(args[2]).filter(|v| v.len() == rank) else { return false };
                        first.iter().zip(lens).enumerate().all(|(i, (&start, len))| {
                            start.checked_add(len).zip(size(&xa[i])).is_some_and(|(end, dim)| end <= dim)
                                && size(&za[i]) == Some(len)
                        })
                    }
                });
                let condition = if name == "permute" { "a permutation of all axes" } else { "an in-bounds slice on every axis" };
                (!ok).then(|| format!("{condition} of {s_x} (shape {}) giving the result shape {}", text(&x), text(&result)))
            }
            "reshape" => {
                // Equal sizes: the static axes multiply to the same number
                // and the other axes are the same sets, as multisets.
                let ok = axes(&x).zip(axes(&result)).is_some_and(|(xa, za)| {
                    let prod = |v: &[Ty]| v.iter().filter_map(|a| size(a)).try_fold(1u128, |p, n| p.checked_mul(n as u128));
                    let mut rest: Vec<&Ty> = za.iter().filter(|a| size(a).is_none()).collect();
                    let matched = xa.iter().filter(|a| size(a).is_none()).all(|a| match rest.iter().position(|b| *b == a) {
                        Some(k) => {
                            rest.swap_remove(k);
                            true
                        }
                        None => false,
                    });
                    !free && matched && rest.is_empty() && prod(&xa).is_some() && prod(&xa) == prod(&za)
                });
                (!ok).then(|| format!("the size of {}'s shape {} equals the size of the result shape {}", s_x, text(&x), text(&result)))
            }
            "broadcast" => {
                // NumPy right alignment: each operand axis is the result's
                // axis or a static 1.
                let ok = !free
                    && axes(&x).zip(axes(&result)).is_some_and(|(xa, za)| xa.len() <= za.len() && xa.iter().rev().zip(za.iter().rev()).all(|(a, b)| same(a, b) || size(a) == Some(1)));
                (!ok).then(|| format!("{}'s shape {} broadcasts to the result shape {}", s_x, text(&x), text(&result)))
            }
            "concatenate" => {
                let y = arg_shape(1);
                let ok = !free && axes(&x).zip(axes(&y)).is_some_and(|(xa, ya)| {
                    if xa.is_empty() || xa.len() != ya.len() {
                        return false;
                    }
                    let Some(za) = axes(&result).filter(|za| za.len() == xa.len()) else { return false };
                    (1..xa.len()).all(|k| same(&xa[k], &ya[k]) && same(&xa[k], &za[k]))
                        && matches!((size(&xa[0]), size(&ya[0]), size(&za[0])), (Some(m), Some(n), Some(k)) if m.checked_add(n) == Some(k))
                });
                (!ok).then(|| format!("{} and {} (shapes {} and {}) join along the first axis to the result shape {}", s_x, crate::fmt::expr_to_string(args[1]), text(&x), text(&y), text(&result)))
            }
            "layernorm" => {
                let g = arg_shape(1);
                let g_ax = match &g {
                    Some(Ty::Tuple(items)) => match items.as_slice() {
                        [ax] => Some(ax),
                        _ => None,
                    },
                    Some(ax) if !matches!(ax, Ty::Con(TyCon::Unit, _)) => Some(ax),
                    _ => None,
                };
                let ok = match (&x, g_ax) {
                    (Some(Ty::Tuple(items)), Some(ga)) if !items.is_empty() => items.last().is_some_and(|l| same(l, ga)),
                    (Some(ax), Some(ga)) if crate::tensor::lang::is_axis_set(r, ax) => {
                        crate::tensor::lang::is_axis_set(r, ga) && same(ax, ga)
                    }
                    _ => false,
                };
                (!ok).then(|| format!("gamma and beta have the shape of the last axis of {} (shape {}), not {}", s_x, text(&x), text(&g)))
            }
            "softmax" => {
                let ok = match &x {
                    Some(Ty::Tuple(items)) => !items.is_empty(),
                    Some(ax) => crate::tensor::lang::is_axis_set(r, ax),
                    None => false,
                };
                (!ok).then(|| format!("{} has rank >= 1 (shape {} may be rank-0)", s_x, text(&x)))
            }
            "dot" => {
                let ok = x.as_ref().is_some_and(|ax| crate::tensor::lang::single_axis_of(r, ax).is_some());
                (!ok).then(|| format!("{} has rank 1 (shape {} may not be a single axis)", s_x, text(&x)))
            }
            _ => {
                // conv2d (stride 1, no padding): the types tie the batch and
                // channel axes; height and width must be static, the kernel
                // must have positive spatial dims and fit, and a declared
                // output must be the valid size.
                let w = arg_shape(1);
                let ok = !free && axes(&x).zip(axes(&w)).is_some_and(|(xa, wa)| {
                    let za = axes(&result);
                    xa.len() == 4
                        && wa.len() == 4
                        && (2..4).all(|k| match (size(&xa[k]), size(&wa[k])) {
                            (Some(h), Some(kh)) if kh > 0 && h >= kh => za.as_ref().is_some_and(|za| za.len() == 4 && size(&za[k]) == Some(h - kh + 1)),
                            _ => false,
                        })
                });
                (!ok).then(|| format!("the kernel {} (shape {}) fits the input {} (shape {}) and gives the result shape {}", crate::fmt::expr_to_string(args[1]), text(&w), s_x, text(&x), text(&result)))
            }
        }
    }

    /// An integer `/` on tensors: the divisor tensor has no zero element.
    /// `None` when proved, else the missing fact.
    pub(super) fn check_tensor_int_divisor(&self, divisor: &Expr) -> Option<String> {
        let ok = self.tensor_literals(divisor).is_some_and(|xs| xs.iter().all(|x| matches!(x, TLit::Int(i) if *i != 0)));
        (!ok).then(|| format!("no element of {} is 0", crate::fmt::expr_to_string(divisor)))
    }

    /// Whether the array `xs` has exactly `n` elements: a literal, or a local
    /// whose length the environment pins.
    fn array_len_is(&self, xs: &Expr, n: i128, env: &Env) -> bool {
        let xs = unwrap_trivial(xs);
        if let ExprKind::Array(items) = &xs.kind {
            return items.len() as i128 == n;
        }
        if let Some(p) = self.path(xs) {
            if p.is_bare() {
                if let Some(ExprKind::Array(items)) = self.let_inits.get(&p.root).map(|e| &unwrap_trivial(e).kind) {
                    return items.len() as i128 == n;
                }
            }
            return env.diff_ub(Atom::Len(p), Atom::Zero).is_some_and(|w| w <= n)
                && env.diff_ub(Atom::Zero, Atom::Len(p)).is_some_and(|w| w <= -n);
        }
        false
    }

    /// The elements of a tensor built from literals: `tensor::from_array`
    /// of a literal array or `tensor::full` of a literal (inline, or bound
    /// by a `let` in the function being checked).
    fn tensor_literals(&self, e: &Expr) -> Option<Vec<TLit>> {
        let (callee, args) = self.tensor_arg(e).call_parts()?;
        let Some(Res::Value(ValueRef::Builtin(b))) = self.r.res.get(&callee.id) else { return None };
        let bi = &self.r.builtins[b.index()];
        if bi.module != Some("tensor") || args.len() != 1 {
            return None;
        }
        match bi.name {
            "from_array" => match &unwrap_trivial(args[0]).kind {
                ExprKind::Array(items) => items.iter().map(tlit).collect(),
                _ => None,
            },
            "full" => Some(vec![tlit(args[0])?]),
            _ => None,
        }
    }

    /// Whether call `e` calls the function whose measure is `dec` directly
    /// ([`crate::resolve::Resolved::direct_callee`]): the calls the
    /// recursion check takes the measure to cover, and lowering checks it at.
    pub(super) fn measured(&self, e: &Expr, dec: &TotalDecreases<'r>) -> bool {
        use crate::resolve::DirectCallee;
        match self.r.direct_callee(e) {
            Some(DirectCallee::Def(d)) => dec.def == Some(d),
            Some(DirectCallee::Local(b)) => dec.local_id == Some(b),
            None => false,
        }
    }

    /// The type variables of definition `d` that may select code (all but
    /// effect rows), as its own code holds them.
    fn own_type_vars(&self, d: DefId) -> Vec<crate::types::Ty> {
        let t = self.typed;
        let own = t.generic_vars.get(&d).map(Vec::as_slice).unwrap_or(&[]);
        let kinds = t.schemes.get(&d).map(|s| s.kinds.as_slice()).unwrap_or(&[]);
        own.iter().enumerate().filter(|(k, _)| kinds.get(*k) != Some(&crate::types::Kind::EffectRow)).map(|(_, v)| t.subst.zonk(v)).collect()
    }

    /// Whether direct call `e` of function `d`, whose measure is `measure`,
    /// computes the callee's measure when the caller's measure is evaluated
    /// on its arguments: the call is at `d`'s own type arguments, as
    /// inference recorded them at its head, or the measure's code selects
    /// nothing by them (no trait method, structural comparison or bounded
    /// generic function used at a type that mentions one). Elsewhere the
    /// callee computes its measure with other impls.
    fn measure_carries_over(&self, e: &Expr, d: DefId, measure: &Expr) -> bool {
        let t = self.typed;
        let own = self.own_type_vars(d);
        let all = t.generic_vars.get(&d).map(Vec::as_slice).unwrap_or(&[]);
        let kinds = t.schemes.get(&d).map(|s| s.kinds.as_slice()).unwrap_or(&[]);
        let Some((head, _)) = e.resolved_call_parts(self.r) else { return false };
        let args = t.insts.get(&head.id).map(|i| i.args.as_slice()).unwrap_or(&[]);
        let at_own = all.iter().enumerate().all(|(k, v)| kinds.get(k) == Some(&crate::types::Kind::EffectRow) || args.get(k).is_some_and(|a| t.subst.zonk(a) == t.subst.zonk(v)));
        if at_own {
            return true;
        }
        let mentions = |ty: &crate::types::Ty| {
            let mut found = false;
            t.subst.zonk(ty).walk(&mut |x| found |= own.contains(x));
            found
        };
        let mut selects = false;
        crate::totality::visit_expr(measure, &mut |x| {
            if t.proofs.keys().any(|(id, _)| *id == x.id) {
                selects = true;
            }
            let Some(inst) = t.insts.get(&x.id) else { return };
            // A structural comparison is used at its operands' type.
            let compare = matches!(inst.target, crate::infer::Target::Compare(_)) && mentions(&inst.ty);
            if !compare && !inst.args.iter().any(&mentions) {
                return;
            }
            let bounded = |sc: Option<&crate::types::Scheme>| sc.is_none_or(|sc| !sc.bounds.is_empty() || !sc.preds.is_empty());
            selects |= match inst.target {
                crate::infer::Target::Value(ValueRef::Def(g)) => bounded(t.schemes.get(&g)),
                crate::infer::Target::Value(ValueRef::Builtin(b)) => bounded(t.builtin_schemes.get(b.index())),
                crate::infer::Target::Value(ValueRef::Ctor(_) | ValueRef::Op(_)) => false,
                _ => true,
            };
        });
        !selects
    }

    /// Enforce static `decreases` proof on a recursive call inside a `total fn`.
    pub(super) fn check_total_decreases_call(&mut self, e: &Expr, dec: &TotalDecreases<'r>, args: &[&Expr], arg_stale: &[bool], env: &Env) {
        if !(self.ctx.report_calls && self.ctx.in_total) {
            return;
        }
        if let Some(d) = dec.def.filter(|d| !self.measure_carries_over(e, *d, dec.measure)) {
            self.ctx.decreases_all_proved = false;
            let m_s = crate::fmt::expr_to_string(dec.measure);
            self.diags.push(
                Diagnostic::error(
                    "E_TOTAL_OBLIGATION",
                    self.ctx.source,
                    e.span,
                    format!(
                        "Cannot statically prove termination measure `decreases {m_s}` stays non-negative and strictly decreases at this recursive call in `total fn {}`: the call is at other type arguments than `{}`'s own, and the measure runs code they choose (an impl of a trait it uses), so the callee computes it otherwise.",
                        dec.fn_name,
                        self.r.def(d).name
                    ),
                )
                .total_hint(&self.ctx, &[Hint::Do("call it at its own type arguments"), Hint::Do("use structural recursion"), Hint::Drop("drop `total` if a runtime-guarded `decreases` check is intended")]),
            );
            return;
        }
        let is_with = self.typed.with_info.contains_key(&e.id);
        let expected = dec.params.len().saturating_sub(usize::from(is_with));
        if args.len() != expected {
            self.ctx.decreases_all_proved = false;
            return;
        }
        let m_entry = self.eval_linear(dec.measure, env);
        let m_call = self.eval_linear_subst(dec.measure, dec.params, args, arg_stale, env);
        let ok = match (m_entry, m_call) {
            (Some(me), Some(mc)) => self.prove_linear_nonneg(mc, env) && self.prove_linear_lt(mc, me, env),
            _ => false,
        };
        if !ok {
            self.ctx.decreases_all_proved = false;
            let m_s = crate::fmt::expr_to_string(dec.measure);
            self.diags.push(
                Diagnostic::error(
                    "E_TOTAL_OBLIGATION",
                    self.ctx.source,
                    e.span,
                    format!(
                        "Cannot statically prove termination measure `decreases {m_s}` stays non-negative and strictly decreases at this recursive call in `total fn {}`.",
                        dec.fn_name
                    ),
                )
                .total_hint(
                    &self.ctx,
                    &[
                        Hint::Do("guard the recursive call with a base check (e.g. `if n <= 0 { ... }`)"),
                        Hint::Lift("strengthen `requires`"),
                        Hint::Do("use structural recursion"),
                        Hint::Drop("drop `total` if a runtime-guarded `decreases` check is intended"),
                    ],
                ),
            );
        }
    }

    /// Check the impl methods a trait-dispatched use is known to run
    /// (`u.all`).
    /// When `call_expr` is `Some(e)` and the selected impl `u.direct` is
    /// known, its contracts are checked against the call's arguments. In a
    /// `total fn`, a known impl of a method its trait doesn't declare `total`
    /// must be free of domain traps. A call through a type parameter
    /// (`u.poly`) is judged by the trait alone: calling a method the trait
    /// doesn't declare `total` is already `E_DIVERGENCE`, and an impl of a
    /// `total` method is checked as `total` code itself. (An impl adds no
    /// precondition: `E_IMPL_REQUIRES`.)
    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_dispatch_obligations(
        &mut self,
        span: Span,
        call_expr: Option<&Expr>,
        site_id: NodeId,
        at: UseAt,
        args: &[&Expr],
        vals: &[AV],
        arg_stale: &[bool],
        env: &Env,
    ) {
        let r = self.r;
        let Some(u) = r.dispatch_at(site_id, at) else { return };
        self.check_listed(span, site_id, at, env);
        let mut checked_direct = None;
        if let (Some(e), Some(d)) = (call_expr, u.direct) {
            if let Some(f) = r.fn_decl(d) {
                let is_with = self.typed.with_info.contains_key(&e.id);
                if vals.len() + (is_with as usize) == f.params.len() {
                    self.check_call_site(e, f, r.def(d).source, args, vals, arg_stale, env);
                    checked_direct = Some(d);
                }
            }
        }
        for &md in &u.all {
            let Some(f) = r.fn_decl(md) else { continue };
            // Its `ensures`, `spec` contracts and `decreases` measure are
            // checked when it runs.
            if Some(md) != checked_direct && !f.contracts.is_empty() {
                self.note_trap();
            }
            if !r.def(md).is_std && !matches!(r.must_finish(f), Some(MustFinish::ByTrait(_))) {
                self.check_total_callee(span, f, r.def(md).source);
            }
        }
    }

    /// The use at `id` may list the values of index sets
    /// ([`crate::resolve::DispatchUse::lists`]), which makes them. An
    /// invariant of such an enum names no field, so one value stands for all.
    pub(super) fn check_listed(&mut self, span: Span, id: NodeId, at: UseAt, env: &Env) {
        let r = self.r;
        for t in r.dispatch_at(id, at).into_iter().flat_map(|u| &u.lists) {
            if let Some(&c) = r.ty(*t).ctors.first() {
                self.check_construct(span, c, &[], env);
            }
        }
    }

    /// Check `f`'s preconditions at a call with argument values `vals`:
    /// report a certain violation (during the main walk) and record that the
    /// call may trap unless every precondition is known to hold. A callee
    /// with postconditions may trap on them too.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_call_site(&mut self, e: &Expr, f: &'r FnDecl, callee_source: SourceId, args: &[&Expr], vals: &[AV], arg_stale: &[bool], caller_env: &Env) {
        // An arity mismatch (already a type error) proves nothing; it used
        // to index past the argument list. A `with` call passes its trailing
        // continuation parameter implicitly (`with_info`).
        let is_with = self.typed.with_info.contains_key(&e.id);
        let expected = f.params.len().saturating_sub(is_with as usize);
        if self.ctx.checking.contains(&f.id) || self.ctx.checking.len() > 16 || args.len() < expected || vals.len() < expected {
            self.note_trap();
            return;
        }
        self.ctx.checking.push(f.id);
        self.check_call_site_inner(e, f, callee_source, args, vals, arg_stale, caller_env);
        self.ctx.checking.pop();
    }

    /// What is known where conditions `conds` over the binders `params` are
    /// computed, `params` standing for the arguments `args` of a call (or
    /// the fields of a construction) made in `caller_env`.
    fn build_callee_env(&self, params: &[NodeId], conds: &[&Expr], args: &[&Expr], vals: &[AV], arg_stale: &[bool], caller_env: &Env) -> Env {
        let mut callee_env = Env::new();
        for &p in params {
            callee_env.insert(p, AV::Top);
        }
        let n = params.len().min(args.len()).min(vals.len());
        for (&p, v) in params.iter().take(n).zip(vals) {
            callee_env.insert(p, v.clone());
        }
        let stale = |j: usize| arg_stale.get(j).copied().unwrap_or(false);
        // Transfer symbolic relational, length, non-zero, and membership facts
        // from the caller's arguments to the callee's parameters, skipping any
        // argument whose locals were mutated after it was evaluated.
        let arg_lins: Vec<Option<(Atom, i128)>> = args
            .iter()
            .take(n)
            .enumerate()
            .map(|(j, a)| if stale(j) { None } else { self.eval_linear(a, caller_env).and_then(Linear::as_atom_offset) })
            .collect();
        let arg_paths: Vec<Option<PlaceKey>> = args
            .iter()
            .take(n)
            .enumerate()
            .map(|(j, a)| if stale(j) { None } else { self.path(a) })
            .collect();
        // Unary bounds and the relations between atoms, computed once for
        // every argument and field.
        let zero = caller_env.zero_bounds();
        let rel_fwd = caller_env.relation_graph(false);
        let active = caller_env.active_atoms();
        let ub_from_zero = |a: Atom| zero.lo(caller_env, a);
        let ub_to_zero = |a: Atom| zero.hi(caller_env, a);
        let fast_neq_zero = |a: Atom| zero.is_neq_zero(caller_env, a);
        let mut place_pairs: Vec<(PlaceKey, PlaceKey)> = Vec::new();
        let mut atom_pairs: Vec<(Atom, i128, Atom)> = Vec::new();
        let mut field_budget = MAX_FIELD_PLACES;
        for (j, &p) in params.iter().take(n).enumerate() {
            let p_place = PlaceKey::local(p);
            let arg = unwrap_trivial(args[j]);
            let arg_nz = if stale(j) {
                let iv = vals[j].iv();
                iv.lo.is_some_and(|l| l > 0) || iv.hi.is_some_and(|h| h < 0)
            } else {
                self.prove_neq_zero(arg, &vals[j], caller_env)
            };
            if arg_nz {
                callee_env.add_neq_zero_raw(Atom::Local(p_place));
            }
            if let Some((u, c)) = arg_lins[j] {
                // Exact (checked) weights: a saturated `w - c` would claim a
                // tighter bound than the true one; skip the edge instead.
                if let Some(w) = ub_from_zero(u).and_then(|w| w.checked_sub(c)) {
                    // `0 - u <= w` => `0 - (u + c) <= w - c`.
                    callee_env.add_edge(Atom::Zero, Atom::Local(p_place), w);
                }
                if let Some(w) = ub_to_zero(u).and_then(|w| w.checked_add(c)) {
                    // `u - 0 <= w` => `(u + c) - 0 <= w + c`.
                    callee_env.add_edge(Atom::Local(p_place), Atom::Zero, w);
                }
                atom_pairs.push((u, c, Atom::Local(p_place)));
            }
            let transfer_place_unary = |src_p: PlaceKey, dst_p: PlaceKey, callee_env: &mut Env| {
                if !dst_p.is_bare() {
                    if let Some(av) = caller_env.get_place(src_p) {
                        callee_env.insert_place(dst_p, av.clone());
                    }
                    if let Some(w) = ub_from_zero(Atom::Local(src_p)) {
                        callee_env.add_edge(Atom::Zero, Atom::Local(dst_p), w);
                    }
                    if let Some(w) = ub_to_zero(Atom::Local(src_p)) {
                        callee_env.add_edge(Atom::Local(dst_p), Atom::Zero, w);
                    }
                    if fast_neq_zero(Atom::Local(src_p)) {
                        callee_env.add_neq_zero_raw(Atom::Local(dst_p));
                    }
                }
                let len_src = Atom::Len(src_p);
                if active.contains(&len_src) {
                    if let Some(w) = ub_from_zero(len_src).filter(|&w| w < 0) {
                        callee_env.add_edge(Atom::Zero, Atom::Len(dst_p), w);
                    }
                    if let Some(w) = ub_to_zero(len_src) {
                        callee_env.add_edge(Atom::Len(dst_p), Atom::Zero, w);
                    }
                    if fast_neq_zero(len_src) {
                        callee_env.add_neq_zero_raw(Atom::Len(dst_p));
                    }
                }
                let clen_src = Atom::CharLen(src_p);
                if active.contains(&clen_src) {
                    if let Some(w) = ub_from_zero(clen_src).filter(|&w| w < 0) {
                        callee_env.add_edge(Atom::Zero, Atom::CharLen(dst_p), w);
                    }
                    if let Some(w) = ub_to_zero(clen_src) {
                        callee_env.add_edge(Atom::CharLen(dst_p), Atom::Zero, w);
                    }
                    if fast_neq_zero(clen_src) {
                        callee_env.add_neq_zero_raw(Atom::CharLen(dst_p));
                    }
                }
                if !caller_env.has_key.is_empty() {
                    for (cp, ka) in &caller_env.has_key {
                        if *cp == src_p && !matches!(ka, KeyAtom::Local(_)) {
                            callee_env.add_has_key(dst_p, ka.clone());
                        }
                    }
                }
            };
            if let Some(ap) = arg_paths[j] {
                transfer_place_unary(ap, p_place, &mut callee_env);
                place_pairs.push((ap, p_place));
                atom_pairs.push((Atom::Len(ap), 0, Atom::Len(p_place)));
                atom_pairs.push((Atom::CharLen(ap), 0, Atom::CharLen(p_place)));
                for (rel, dp) in self.arg_field_places(conds, p, ap, caller_env, &mut field_budget) {
                    let dst_p = PlaceKey { root: p, proj: rel };
                    transfer_place_unary(dp, dst_p, &mut callee_env);
                    place_pairs.push((dp, dst_p));
                    atom_pairs.push((Atom::Local(dp), 0, Atom::Local(dst_p)));
                    if active.contains(&Atom::Len(dp)) {
                        atom_pairs.push((Atom::Len(dp), 0, Atom::Len(dst_p)));
                    }
                    if active.contains(&Atom::CharLen(dp)) {
                        atom_pairs.push((Atom::CharLen(dp), 0, Atom::CharLen(dst_p)));
                    }
                }
            } else if let ExprKind::Array(elems) = &arg.kind {
                callee_env.add_eq(Atom::Len(p_place), Atom::Zero, elems.len() as i128);
            } else if let ExprKind::Str(s) = &arg.kind {
                callee_env.add_eq(Atom::Len(p_place), Atom::Zero, s.len() as i128);
                callee_env.add_eq(Atom::CharLen(p_place), Atom::Zero, s.chars().count() as i128);
            } else if let ExprKind::Dict(entries) = &arg.kind {
                for (ek, _) in entries {
                    if self.trusted_ord_key_ty(self.typed.expr_types.get(&ek.id)) {
                        if let Some(ka) = self.key_atom(ek) {
                            if !matches!(ka, KeyAtom::Local(_)) {
                                callee_env.add_has_key(p_place, ka);
                            }
                        }
                    }
                }
            } else if !arg_stale[j] {
                // No field reads a local written since the argument was evaluated.
                let mut field_exprs: Vec<(String, &Expr)> = Vec::new();
                match &arg.kind {
                    ExprKind::Tuple(items) => {
                        for (i, item) in items.iter().enumerate() {
                            field_exprs.push((i.to_string(), item));
                        }
                    }
                    ExprKind::Record(fields) | ExprKind::StructLit { base: None, fields, .. } => {
                        for f in fields {
                            field_exprs.push((f.name.clone(), &f.value));
                        }
                    }
                    _ => {}
                }
                for (fname, fe) in field_exprs {
                    let Some(proj) = self.extend_proj(p_place.proj, &fname) else { continue };
                    let dst_p = PlaceKey { root: p, proj };
                    let ufe = unwrap_trivial(fe);
                    if self.is_int(ufe) {
                        if let ExprKind::Int(n) = &ufe.kind {
                            callee_env.insert_place(dst_p, AV::Int(Iv::konst(*n)));
                            callee_env.add_eq(Atom::Local(dst_p), Atom::Zero, *n as i128);
                            continue;
                        }
                    } else if let ExprKind::Bool(b) = &ufe.kind {
                        callee_env.insert_place(dst_p, AV::Bool(Some(*b)));
                        continue;
                    }
                    if let Some(fp) = self.path(ufe) {
                        transfer_place_unary(fp, dst_p, &mut callee_env);
                        place_pairs.push((fp, dst_p));
                        atom_pairs.push((Atom::Local(fp), 0, Atom::Local(dst_p)));
                        if active.contains(&Atom::Len(fp)) {
                            atom_pairs.push((Atom::Len(fp), 0, Atom::Len(dst_p)));
                        }
                        if active.contains(&Atom::CharLen(fp)) {
                            atom_pairs.push((Atom::CharLen(fp), 0, Atom::CharLen(dst_p)));
                        }
                    } else if let Some(Linear::Single(a, c)) = self.eval_linear(ufe, caller_env) {
                        if let Some(w) = ub_from_zero(a).and_then(|w| w.checked_sub(c)) {
                            callee_env.add_edge(Atom::Zero, Atom::Local(dst_p), w);
                        }
                        if let Some(w) = ub_to_zero(a).and_then(|w| w.checked_add(c)) {
                            callee_env.add_edge(Atom::Local(dst_p), Atom::Zero, w);
                        }
                        atom_pairs.push((a, c, Atom::Local(dst_p)));
                    } else if let ExprKind::Array(elems) = &ufe.kind {
                        callee_env.add_eq(Atom::Len(dst_p), Atom::Zero, elems.len() as i128);
                    } else if let ExprKind::Str(s) = &ufe.kind {
                        callee_env.add_eq(Atom::Len(dst_p), Atom::Zero, s.len() as i128);
                        callee_env.add_eq(Atom::CharLen(dst_p), Atom::Zero, s.chars().count() as i128);
                    }
                }
            }
        }
        // Relations between the rebased atoms (`dst = src + c`). The atoms
        // rebased from one source are equal up to their offsets: each is
        // linked to the group's first, and two related groups are linked
        // through their first atoms, which relates every pair. An atom whose
        // offset difference leaves `i128` stays unlinked and is related on
        // its own.
        let mut groups: HashMap<Atom, Vec<(i128, Atom)>> = HashMap::with_capacity(atom_pairs.len());
        for (src, c, dst) in atom_pairs {
            let group = groups.entry(src).or_default();
            let Some(&(c0, first)) = group.first() else {
                group.push((c, dst));
                continue;
            };
            if first == dst {
                continue;
            }
            match c0.checked_sub(c).filter(|w| w.checked_neg().is_some()) {
                Some(w) => callee_env.add_eq(first, dst, w),
                None => group.push((c, dst)),
            }
        }
        for (&src1, group1) in &groups {
            if !rel_fwd.has_outgoing(src1) {
                continue;
            }
            for (src2, w) in rel_fwd.shortest_from(src1) {
                let Some(group2) = groups.get(&src2).filter(|_| src2 != src1) else { continue };
                for &(c1, dst1) in group1 {
                    for &(c2, dst2) in group2 {
                        if let Some(tw) = c1.checked_sub(c2).and_then(|d| w.checked_add(d)).filter(|_| dst1 != dst2) {
                            callee_env.add_edge(dst1, dst2, tw);
                        }
                    }
                }
            }
        }
        // Pairwise membership between rebased places (and literal/path argument keys).
        if !caller_env.has_key.is_empty() {
            let mut src_to_dsts: HashMap<PlaceKey, Vec<PlaceKey>> = HashMap::new();
            for &(s, d) in &place_pairs {
                src_to_dsts.entry(s).or_default().push(d);
            }
            for (cp, ka) in &caller_env.has_key {
                let Some(dst_cs) = src_to_dsts.get(cp) else { continue };
                if let KeyAtom::Local(src_k) = ka {
                    if let Some(dst_ks) = src_to_dsts.get(src_k) {
                        for &dst_c in dst_cs {
                            for &dst_k in dst_ks {
                                callee_env.add_has_key(dst_c, KeyAtom::Local(dst_k));
                            }
                        }
                    }
                }
            }
            for &(src_c, dst_c) in &place_pairs {
                for k in 0..n {
                    if !stale(k) {
                        if let Some(ka) = self.key_atom(args[k]) {
                            if caller_env.has_membership(src_c, &ka) {
                                callee_env.add_has_key(dst_c, KeyAtom::Local(PlaceKey::local(params[k])));
                            }
                        }
                    }
                }
            }
        }
        callee_env
    }

    /// The fields of argument place `ap` that carry facts to parameter
    /// `param`, as `(projection below the parameter, caller place)`: every
    /// field the conditions `conds` name, then the other
    /// fields `env` knows, in field-path order, while `budget` lasts.
    fn arg_field_places(&self, conds: &[&Expr], param: NodeId, ap: PlaceKey, env: &Env, budget: &mut usize) -> Vec<(u32, PlaceKey)> {
        let mut named: Vec<u32> = Vec::new();
        for c in conds {
            crate::totality::visit_expr(c, &mut |x| {
                if let Some(q) = self.path(x).filter(|q| q.root == param && !q.is_bare()) {
                    if !named.contains(&q.proj) {
                        named.push(q.proj);
                    }
                }
            });
        }
        let mut out: Vec<(u32, PlaceKey)> = named.iter().filter_map(|&rel| Some((rel, PlaceKey { root: ap.root, proj: self.concat_proj(ap.proj, rel)? }))).collect();
        let mut rest: Vec<(u32, PlaceKey)> = env
            .places_with_root(ap.root)
            .into_iter()
            .filter_map(|dp| Some((self.strip_proj_prefix(dp.proj, ap.proj)?, dp)))
            .filter(|(rel, _)| *rel != 0 && !named.contains(rel))
            .collect();
        rest.sort_by_cached_key(|&(rel, _)| self.projs.borrow().fields(rel).to_vec());
        let take = rest.len().min(*budget);
        *budget -= take;
        out.extend(rest.into_iter().take(take));
        out
    }

    /// Evaluate a callee's contract condition at a call: an obligation it
    /// raises belongs to the callee, not to the body being checked.
    fn eval_callee_cond(&mut self, e: &'r Expr, env: &mut Env) -> (AV, bool, bool) {
        let ctx = Ctx { report_calls: false, in_total: false, ..self.ctx.clone() };
        self.scoped(ctx, |p| p.eval_cond(e, env)).0
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_call_site_inner(&mut self, e: &Expr, f: &'r FnDecl, callee_source: SourceId, args: &[&Expr], vals: &[AV], arg_stale: &[bool], caller_env: &Env) {
        if !f.contracts.iter().any(|c| matches!(c.kind, ContractKind::Requires | ContractKind::Decreases)) {
            for c in &f.contracts {
                if matches!(c.kind, ContractKind::Ensures | ContractKind::SpecRequires | ContractKind::SpecEnsures) {
                    self.note_trap();
                }
            }
            return;
        }
        let params: Vec<NodeId> = f.params.iter().map(|p| p.id).collect();
        let conds: Vec<&Expr> = f.contracts.iter().filter(|c| matches!(c.kind, ContractKind::Requires | ContractKind::Decreases)).map(|c| &c.expr).collect();
        let callee_env = self.build_callee_env(&params, &conds, args, vals, arg_stale, caller_env);

        for (i, c) in f.contracts.iter().enumerate() {
            match c.kind {
                ContractKind::Ensures => {
                    self.note_trap();
                    continue;
                }
                ContractKind::Decreases => {
                    let (_, may_trap, domain_trap) = self.eval_callee_cond(&c.expr, &mut callee_env.clone());
                    if may_trap {
                        self.ctx.trap = true;
                    }
                    if domain_trap {
                        self.ctx.domain_trap = true;
                    }
                    continue;
                }
                // `spec` contracts are checked only in test/debug runs and
                // are never assumed: treat them as possible traps.
                ContractKind::SpecRequires | ContractKind::SpecEnsures => {
                    self.note_trap();
                    continue;
                }
                ContractKind::Requires => {}
            }
            let (v, may_trap, domain_trap) = self.eval_callee_cond(&c.expr, &mut callee_env.clone());
            if may_trap || v != AV::Bool(Some(true)) {
                self.ctx.trap = true;
            }
            if domain_trap || v != AV::Bool(Some(true)) {
                self.ctx.domain_trap = true;
            }
            if self.ctx.report_calls {
                let proved = !domain_trap && v == AV::Bool(Some(true));
                self.note_site(e.id, DomainKind::CalleeRequires, i as u32, self.ctx.in_total && proved);
                if v == AV::Bool(Some(false)) {
                    let cond = crate::fmt::expr_to_string(&c.expr);
                    let callee_loc = format_loc(self.sources, callee_source, c.span);
                    let d = Diagnostic::error(
                        "E_CONTRACT_VIOLATION",
                        self.ctx.source,
                        e.span,
                        format!("This call to `{}` always breaks its precondition `requires {}`.", f.name, cond),
                    )
                    .with_hint(format!("Pass arguments that satisfy `{}`.", cond))
                    .with_note(format!(
                        "Precondition `requires {}` is declared on `{}` at {} (bytes {}..{}); the caller is to blame.",
                        cond, f.name, callee_loc, c.span.start, c.span.end
                    ));
                    self.diags.push(d);
                } else if self.ctx.in_total && !proved {
                    let cond = crate::fmt::expr_to_string(&c.expr);
                    let callee_loc = format_loc(self.sources, callee_source, c.span);
                    let d = Diagnostic::error(
                        "E_TOTAL_OBLIGATION",
                        self.ctx.source,
                        e.span,
                        format!(
                            "Cannot prove precondition `requires {}` of `{}` inside `total fn {}`.",
                            cond, f.name, self.ctx.cur_fn_name
                        ),
                    )
                    .total_hint(&self.ctx, &[Hint::Do("add a guard (`if ... { ... }`)"), Hint::Lift("lift the precondition into `requires`"), DROP_TOTAL])
                    .with_note(format!(
                        "Precondition `requires {}` is declared on `{}` at {}.",
                        cond, f.name, callee_loc
                    ));
                    self.diags.push(d);
                }
            }
        }
    }
}

