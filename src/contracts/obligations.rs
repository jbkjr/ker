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

/// The initializer of the `let` that binds `id` (a plain `let x = ...`;
/// `let` bindings are immutable) anywhere in `b`.
pub(super) fn block_let_init(b: &Block, id: NodeId) -> Option<&Expr> {
    for s in &b.stmts {
        let found = match s {
            Stmt::Let { pat, value, .. } => {
                if pat.id == id && matches!(pat.kind, PatKind::Var(_)) {
                    return Some(value);
                }
                expr_let_init(value, id)
            }
            Stmt::Var { value, .. } | Stmt::Expr(value) | Stmt::Assign { value, .. } => expr_let_init(value, id),
            Stmt::With { expr, .. } => expr_let_init(expr, id),
            Stmt::Fn(f) => block_let_init(&f.body, id),
        };
        if found.is_some() {
            return found;
        }
    }
    b.tail.as_ref().and_then(|t| expr_let_init(t, id))
}

fn expr_let_init(e: &Expr, id: NodeId) -> Option<&Expr> {
    let mut out = None;
    crate::totality::for_each_child(e, &mut |c| {
        if out.is_none() {
            out = match c {
                Child::Expr(x) => expr_let_init(x, id),
                Child::Block(b) => block_let_init(b, id),
            };
        }
    });
    out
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

/// Is `x` a call to the `Index::has` trait method (permitted as an explicit
/// domain predicate in ordinary contracts)?
pub(super) fn is_index_has_expr(r: &Resolved, typed: &Typed, x: &Expr) -> bool {
    let is_has_method = |tr: crate::resolve::TraitId, idx: u32| {
        let ti = r.trait_(tr);
        ti.name == "Index"
            && r.modules[ti.module].is_std()
            && ti.methods.get(idx as usize).is_some_and(|m| m.name == "has")
    };
    if let Some(crate::infer::DotCall::Method(tr, idx)) = typed.dot_calls.get(&x.id) {
        if is_has_method(*tr, *idx) {
            return true;
        }
    }
    if let Some((callee, _)) = x.call_parts() {
        if let Some(Res::Value(ValueRef::Method(tr, idx))) = r.res.get(&callee.id) {
            if is_has_method(*tr, *idx) {
                return true;
            }
        }
    }
    if let Some(Res::Value(ValueRef::Method(tr, idx))) = r.res.get(&x.id) {
        if is_has_method(*tr, *idx) {
            return true;
        }
    }
    false
}

/// Stdlib polymorphic comparison helpers whose O(1) cost depends on the
/// instantiated argument type at the call site.
pub(super) fn is_std_compare_wrapper(r: &Resolved, d: DefId) -> bool {
    let di = r.def(d);
    di.is_std && matches!(di.name.as_str(), "eq" | "cmp" | "lt" | "le" | "gt" | "ge")
}

/// Is `ty` a fixed-size scalar or non-recursive flat value whose structural
/// `==`/`!=`/`<`/`<=`/`>`/`>=` comparison is O(1)?
pub(super) fn is_o1_comparable_ty(
    r: &Resolved,
    typed: &Typed,
    ty: &crate::types::Ty,
    non_o1: Option<&HashSet<DefId>>,
    visiting: &mut HashSet<crate::resolve::TypeId>,
) -> bool {
    use crate::types::{Ty, TyCon};
    let z = typed.subst.zonk(ty);
    match &z {
        Ty::Con(c, args) => match c {
            TyCon::Int
            | TyCon::Float
            | TyCon::I8
            | TyCon::I16
            | TyCon::I32
            | TyCon::F32
            | TyCon::U8
            | TyCon::U16
            | TyCon::U32
            | TyCon::U64
            | TyCon::Char
            | TyCon::Bool
            | TyCon::Unit
            | TyCon::Never
            | TyCon::Fin(_)
            | TyCon::DynFin
            | TyCon::BF16
            | TyCon::F16 => true,
            TyCon::String | TyCon::Bytes | TyCon::Array | TyCon::Cont | TyCon::Cap(_) | TyCon::Tensor => false,
            TyCon::Adt(tid) => {
                if !visiting.insert(*tid) {
                    return false;
                }
                let tinfo = r.ty(*tid);
                if tinfo.module == r.std_module && tinfo.ctors.is_empty() && tinfo.name != "Range" {
                    visiting.remove(tid);
                    return false;
                }
                if let Some(non_o1_set) = non_o1 {
                    for tr_name in ["Eq", "Ord"] {
                        if let Some(tr) = r.trait_named(tr_name) {
                            if let Some(crate::infer::Instance::Impl(imp, _)) = typed.instance_for(r, tr, &z) {
                                if r.impls[imp.index()].methods.iter().any(|(_, md)| non_o1_set.contains(md)) {
                                    visiting.remove(tid);
                                    return false;
                                }
                            }
                        }
                    }
                }
                let ok = r.ty(*tid).ctors.iter().all(|cid| {
                    let Some(sc) = typed.ctor_schemes.get(cid.index()) else {
                        return true;
                    };
                    match &sc.ty {
                        Ty::Fn(fields, _, _) => fields.iter().all(|ft| {
                            let inst = ft.instantiate(args);
                            is_o1_comparable_ty(r, typed, &inst, non_o1, visiting)
                        }),
                        _ => true,
                    }
                });
                visiting.remove(tid);
                ok
            }
        },
        Ty::Tuple(ts) => ts.iter().all(|t| is_o1_comparable_ty(r, typed, t, non_o1, visiting)),
        Ty::Record(row) => {
            let (fields, tail) = row.row_parts();
            tail == Ty::RowEmpty && fields.iter().all(|(_, fts)| fts.iter().all(|t| is_o1_comparable_ty(r, typed, t, non_o1, visiting)))
        }
        Ty::Error => true,
        Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) | Ty::Fn(..) | Ty::RowEmpty | Ty::RowExt(..) => false,
    }
}

/// Is `ty` statically guaranteed reflexive for `==` / `<=` / `>=`?
/// `Float`/`F32` are (Law Zero: the total order makes `NaN == NaN`).
/// Excludes type variables, containers/fields containing them, recursive
/// ADTs, and any type with a hand-written `Eq`/`Ord` impl.
pub(super) fn is_reflexive_ty(
    r: &Resolved,
    typed: &Typed,
    tr_id: Option<crate::resolve::TraitId>,
    ty: &crate::types::Ty,
    visiting: &mut HashSet<crate::resolve::TypeId>,
) -> bool {
    use crate::types::{Ty, TyCon};
    let z = typed.subst.zonk(ty);
    match &z {
        Ty::Con(c, args) => match c {
            TyCon::Int
            | TyCon::I8
            | TyCon::I16
            | TyCon::I32
            | TyCon::U8
            | TyCon::U16
            | TyCon::U32
            | TyCon::U64
            | TyCon::Bool
            | TyCon::String
            | TyCon::Char
            | TyCon::Unit
            | TyCon::Bytes
            | TyCon::Float
            | TyCon::F32
            | TyCon::Never
            | TyCon::Fin(_)
            | TyCon::DynFin
            | TyCon::BF16
            | TyCon::F16
            | TyCon::Tensor => true,
            TyCon::Cont | TyCon::Cap(_) => false,
            TyCon::Array => args.iter().all(|a| is_reflexive_ty(r, typed, tr_id, a, visiting)),
            TyCon::Adt(tid) => {
                if let Some(tr) = tr_id {
                    if matches!(typed.instance_for(r, tr, &z), Some(crate::infer::Instance::Impl(..))) {
                        return false;
                    }
                }
                let tinfo = r.ty(*tid);
                if tinfo.module == r.std_module && tinfo.ctors.is_empty() {
                    return match tinfo.name.as_str() {
                        "Dict" | "SortedDict" | "Set" => {
                            args.iter().all(|a| is_reflexive_ty(r, typed, tr_id, a, visiting))
                        }
                        "Error" | "IoError" | "Range" => true,
                        _ => false,
                    };
                }
                if !visiting.insert(*tid) {
                    return false;
                }
                let ok = r.ty(*tid).ctors.iter().all(|cid| {
                    let Some(sc) = typed.ctor_schemes.get(cid.index()) else {
                        return true;
                    };
                    match &sc.ty {
                        Ty::Fn(fields, _, _) => fields.iter().all(|ft| {
                            let inst = ft.instantiate(args);
                            is_reflexive_ty(r, typed, tr_id, &inst, visiting)
                        }),
                        _ => true,
                    }
                });
                visiting.remove(tid);
                ok
            }
        },
        Ty::Tuple(ts) => ts.iter().all(|t| is_reflexive_ty(r, typed, tr_id, t, visiting)),
        Ty::Record(row) => {
            let (fields, tail) = row.row_parts();
            tail == Ty::RowEmpty && fields.iter().all(|(_, fts)| fts.iter().all(|t| is_reflexive_ty(r, typed, tr_id, t, visiting)))
        }
        Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) | Ty::Fn(..) | Ty::RowEmpty | Ty::RowExt(..) | Ty::Error => false,
    }
}

/// Does a call expression invoke an unknown/first-class callee (function
/// parameter, closure variable, or computed expression) rather than a static
/// def, constructor, builtin, trait method, dot-call, or known local `fn`?
pub(super) fn is_higher_order_call(r: &Resolved, typed: &Typed, local_fns: &HashMap<NodeId, (&FnDecl, SourceId)>, e: &Expr) -> bool {
    if typed.dot_calls.contains_key(&e.id) {
        return false;
    }
    let Some((callee, _)) = e.call_parts() else {
        return false;
    };
    match r.res.get(&callee.id) {
        Some(Res::Value(_)) => false,
        Some(Res::Local(LocalId(b))) if local_fns.contains_key(b) => false,
        _ => true,
    }
}

/// Operand type of a comparison operator or a call to a std comparison helper,
/// builtin `cmp`, or `Eq`/`Ord` trait method.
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

pub(super) fn compare_call_arg_ty<'a>(r: &Resolved, typed: &'a Typed, e: &Expr) -> Option<&'a crate::types::Ty> {
    let is_cmp_builtin = |b: crate::resolve::BuiltinId| {
        let bi = &r.builtins[b.index()];
        bi.module.is_none() && bi.name == "cmp"
    };
    let is_cmp_trait = |tr: crate::resolve::TraitId| matches!(r.trait_(tr).name.as_str(), "Eq" | "Ord");
    if let Some(dc) = typed.dot_calls.get(&e.id) {
        let is_cmp = match dc {
            crate::infer::DotCall::Fn(ValueRef::Def(cd)) => is_std_compare_wrapper(r, *cd),
            crate::infer::DotCall::Fn(ValueRef::Builtin(b)) => is_cmp_builtin(*b),
            crate::infer::DotCall::Method(tr, _) => is_cmp_trait(*tr),
            _ => false,
        };
        if is_cmp {
            if let ExprKind::Call(callee, _) = &e.kind {
                if let ExprKind::Field(base, _, _) = &callee.kind {
                    return typed.expr_types.get(&base.id);
                }
            }
        }
        return None;
    }
    let (callee, args) = e.call_parts()?;
    let target_val = match r.res.get(&callee.id) {
        Some(Res::Value(v)) => Some(*v),
        _ => match typed.insts.get(&callee.id).map(|i| i.target) {
            Some(crate::infer::Target::Value(v)) => Some(v),
            _ => None,
        },
    };
    let is_cmp = match target_val {
        Some(ValueRef::Def(cd)) => is_std_compare_wrapper(r, cd),
        Some(ValueRef::Builtin(b)) => is_cmp_builtin(b),
        Some(ValueRef::Method(tr, _)) => is_cmp_trait(tr),
        _ => false,
    };
    if is_cmp {
        return args.first().and_then(|a| typed.expr_types.get(&a.id));
    }
    None
}

/// Collect custom `Eq`/`Ord` impl methods reachable through structural comparison on `ty`.
pub(super) fn collect_compare_impl_defs(
    r: &Resolved,
    typed: &Typed,
    ty: &crate::types::Ty,
    out: &mut Vec<DefId>,
    visiting: &mut HashSet<crate::resolve::TypeId>,
) {
    collect_trait_impl_defs(r, typed, ty, &["Eq", "Ord"], out, visiting)
}

/// Collect the impl methods of `traits` reachable through a structural use
/// (comparison, `show`, ...) on `ty`.
pub(super) fn collect_trait_impl_defs(
    r: &Resolved,
    typed: &Typed,
    ty: &crate::types::Ty,
    traits: &[&str],
    out: &mut Vec<DefId>,
    visiting: &mut HashSet<crate::resolve::TypeId>,
) {
    use crate::types::{Ty, TyCon};
    let z = typed.subst.zonk(ty);
    match &z {
        Ty::Con(TyCon::Adt(tid), args) => {
            for tr_name in traits {
                if let Some(tr) = r.trait_named(tr_name) {
                    if let Some(crate::infer::Instance::Impl(imp, _)) = typed.instance_for(r, tr, &z) {
                        out.extend(r.impls[imp.index()].methods.iter().map(|(_, md)| *md));
                    }
                }
            }
            for a in args {
                collect_trait_impl_defs(r, typed, a, traits, out, visiting);
            }
            if visiting.insert(*tid) {
                for cid in &r.ty(*tid).ctors {
                    if let Some(sc) = typed.ctor_schemes.get(cid.index()) {
                        if let Ty::Fn(fields, _, _) = &sc.ty {
                            for ft in fields {
                                let inst = ft.instantiate(args);
                                collect_trait_impl_defs(r, typed, &inst, traits, out, visiting);
                            }
                        }
                    }
                }
                visiting.remove(tid);
            }
        }
        Ty::Con(_, args) | Ty::Tuple(args) => {
            for a in args {
                collect_trait_impl_defs(r, typed, a, traits, out, visiting);
            }
        }
        Ty::Record(row) => {
            let (fields, _) = row.row_parts();
            for (_, fts) in fields {
                for ft in fts {
                    collect_trait_impl_defs(r, typed, &ft, traits, out, visiting);
                }
            }
        }
        _ => {}
    }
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
/// (directly or mutually), contains a loop, calls an O(n) builtin/std helper,
/// performs a higher-order call or O(n) structural comparison, or transitively
/// reaches one.
pub(super) fn compute_non_o1(
    r: &Resolved,
    typed: &Typed,
    local_fns: &HashMap<NodeId, (&FnDecl, SourceId)>,
) -> (HashSet<DefId>, HashSet<NodeId>) {
    let g = r.graph_with_dispatch();
    let mut non_o1: HashSet<DefId> = HashSet::new();
    let mut non_o1_locals: HashSet<NodeId> = HashSet::new();
    let mut local_to_local: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
    let mut local_to_def: HashMap<NodeId, Vec<DefId>> = HashMap::new();
    let mut def_to_local: HashMap<DefId, Vec<NodeId>> = HashMap::new();
    let mut extra_def_deps: HashMap<DefId, Vec<DefId>> = HashMap::new();

    let scan_body = |b: &Block,
                     is_std: bool,
                     direct_hit: &mut bool,
                     loc_deps: &mut Vec<NodeId>,
                     def_deps: &mut Vec<DefId>| {
        crate::totality::visit_block(b, &mut |x| {
            if let Some(u) = r.dispatch_uses.get(&x.id) {
                def_deps.extend(u.all.iter().copied());
            }
            match &x.kind {
                ExprKind::For { .. } | ExprKind::While { .. } | ExprKind::Binary(BinOp::Concat, ..) => {
                    *direct_hit = true;
                }
                ExprKind::Binary(BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge, a, _) => {
                    if let Some(ty) = typed.expr_types.get(&a.id) {
                        if !is_std && !is_o1_comparable_ty(r, typed, ty, None, &mut HashSet::new()) {
                            *direct_hit = true;
                        }
                        collect_compare_impl_defs(r, typed, ty, def_deps, &mut HashSet::new());
                    }
                }
                ExprKind::Call(..) | ExprKind::Binary(BinOp::Pipe, ..) => {
                    if is_higher_order_call(r, typed, local_fns, x) {
                        *direct_hit = true;
                    }
                    if let Some(crate::infer::DotCall::Fn(vref)) = typed.dot_calls.get(&x.id) {
                        match vref {
                            ValueRef::Builtin(bi_id) => {
                                let bi = &r.builtins[bi_id.index()];
                                if is_on_builtin(bi.name, bi.module) {
                                    *direct_hit = true;
                                }
                            }
                            ValueRef::Def(cd) => def_deps.push(*cd),
                            _ => {}
                        }
                    }
                    if let Some(arg_ty) = compare_call_arg_ty(r, typed, x) {
                        if !is_std && !is_o1_comparable_ty(r, typed, arg_ty, None, &mut HashSet::new()) {
                            *direct_hit = true;
                        }
                        collect_compare_impl_defs(r, typed, arg_ty, def_deps, &mut HashSet::new());
                    }
                    if let Some((callee, _)) = x.call_parts() {
                        if let Some(inst) = typed.insts.get(&callee.id) {
                            match inst.target {
                                crate::infer::Target::Value(ValueRef::Builtin(bi_id)) => {
                                    let bi = &r.builtins[bi_id.index()];
                                    if is_on_builtin(bi.name, bi.module) {
                                        *direct_hit = true;
                                    }
                                }
                                crate::infer::Target::Value(ValueRef::Def(cd)) => def_deps.push(cd),
                                _ => {}
                            }
                        }
                    }
                }
                ExprKind::Block(inner) => {
                    for s in &inner.stmts {
                        if let Stmt::Fn(lf) = s {
                            loc_deps.push(lf.id);
                        }
                    }
                }
                ExprKind::Var(_) => match r.res.get(&x.id) {
                    Some(Res::Value(ValueRef::Builtin(bi_id))) => {
                        let bi = &r.builtins[bi_id.index()];
                        if is_on_builtin(bi.name, bi.module) {
                            *direct_hit = true;
                        }
                    }
                    Some(Res::Value(ValueRef::Def(cd))) => def_deps.push(*cd),
                    Some(Res::Local(LocalId(lb))) if local_fns.contains_key(lb) => loc_deps.push(*lb),
                    _ => {}
                },
                _ => {}
            }
        });
        for s in &b.stmts {
            if let Stmt::Fn(lf) = s {
                loc_deps.push(lf.id);
            }
        }
    };

    // 1. Local functions: direct triggers and call edges.
    for (&lid, (lf, _)) in local_fns {
        let mut hit = false;
        let mut ldeps = Vec::new();
        let mut ddeps = Vec::new();
        scan_body(&lf.body, false, &mut hit, &mut ldeps, &mut ddeps);
        if hit {
            non_o1_locals.insert(lid);
        }
        local_to_local.insert(lid, ldeps);
        local_to_def.insert(lid, ddeps);
    }

    // Detect direct and mutual recursion among local `fn`s.
    for &start in local_fns.keys() {
        if non_o1_locals.contains(&start) {
            continue;
        }
        let mut seen = HashSet::new();
        let mut stack: Vec<NodeId> = local_to_local.get(&start).cloned().unwrap_or_default();
        while let Some(cur) = stack.pop() {
            if cur == start {
                non_o1_locals.insert(start);
                break;
            }
            if seen.insert(cur) {
                if let Some(nexts) = local_to_local.get(&cur) {
                    stack.extend(nexts.iter().copied());
                }
            }
        }
    }

    // 2. Top-level definitions: direct triggers and call edges.
    for d in &r.defs {
        if g.is_recursive(d.id) {
            non_o1.insert(d.id);
            continue;
        }
        if d.is_std && is_on_std_name(&d.name) {
            non_o1.insert(d.id);
            continue;
        }
        if is_std_compare_wrapper(r, d.id) || is_std_domain_pred(r, d.id) {
            continue;
        }
        if let Some(f) = r.fn_decl(d.id) {
            let mut hit = false;
            let mut ldeps = Vec::new();
            let mut ddeps = Vec::new();
            scan_body(&f.body, d.is_std, &mut hit, &mut ldeps, &mut ddeps);
            if hit {
                non_o1.insert(d.id);
            }
            if !ldeps.is_empty() {
                def_to_local.insert(d.id, ldeps);
            }
            if !ddeps.is_empty() {
                extra_def_deps.insert(d.id, ddeps);
            }
        }
    }

    // 3. Joint fixed-point propagation across top-level defs and local `fn`s.
    loop {
        let mut changed = false;
        for (&lid, ldeps) in &local_to_local {
            if non_o1_locals.contains(&lid) {
                continue;
            }
            let reaches_loc = ldeps.iter().any(|x| non_o1_locals.contains(x));
            let reaches_def = local_to_def.get(&lid).is_some_and(|ds| ds.iter().any(|d| non_o1.contains(d)));
            if reaches_loc || reaches_def {
                non_o1_locals.insert(lid);
                changed = true;
            }
        }
        for d in &r.defs {
            if non_o1.contains(&d.id) || is_std_compare_wrapper(r, d.id) || is_std_domain_pred(r, d.id) {
                continue;
            }
            let reaches_graph = g.deps(d.id).iter().any(|dep| non_o1.contains(dep));
            let reaches_extra = extra_def_deps.get(&d.id).is_some_and(|ds| ds.iter().any(|dep| non_o1.contains(dep)));
            let reaches_local = def_to_local.get(&d.id).is_some_and(|ls| ls.iter().any(|lid| non_o1_locals.contains(lid)));
            if reaches_graph || reaches_extra || reaches_local {
                non_o1.insert(d.id);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    (non_o1, non_o1_locals)
}

impl<'r> Prover<'r> {
    /// Reject non-O(1) constructs in ordinary (non-`spec`) `requires`/`ensures`:
    /// loops, recursive functions (including transitive and local recursion),
    /// higher-order calls, O(n) collection/string builtins, and structural
    /// comparisons on non-scalar or recursive types.
    pub(super) fn check_o1_contract(&mut self, fn_name: &str, enclosing_def: Option<DefId>, enclosing_local: Option<NodeId>, c: &Contract, source: SourceId) {
        let r = self.r;
        let g = r.graph_with_dispatch();
        let mut violation: Option<(Span, String)> = None;
        crate::totality::visit_expr(&c.expr, &mut |x| {
            if violation.is_some() {
                return;
            }
            if !is_index_has_expr(r, self.typed, x) {
                if let Some(u) = r.dispatch_uses.get(&x.id) {
                    if let Some(y) = u.all.iter().find(|y| self.non_o1.contains(y) && !enclosing_def.is_some_and(|ed| g.scc(ed).contains(y))) {
                        violation = Some((x.span, format!("calls `{}` (recursive or O(n))", r.def(*y).name)));
                        return;
                    }
                }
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
                        if !is_o1_comparable_ty(r, self.typed, ty, Some(&self.non_o1), &mut HashSet::new()) {
                            violation = Some((x.span, format!("uses `{}` on a non-scalar or recursive type (O(n) structural comparison)", op.as_str())));
                        }
                    }
                }
                ExprKind::Call(..) | ExprKind::Binary(BinOp::Pipe, ..) => {
                    if is_higher_order_call(r, self.typed, &self.local_fns, x) {
                        violation = Some((x.span, "calls a higher-order function parameter or closure (unbounded cost)".into()));
                        return;
                    }
                    if let Some(arg_ty) = compare_call_arg_ty(r, self.typed, x) {
                        if !is_o1_comparable_ty(r, self.typed, arg_ty, Some(&self.non_o1), &mut HashSet::new()) {
                            violation = Some((x.span, "compares a non-scalar or recursive type (O(n) structural comparison)".into()));
                            return;
                        }
                    }
                    if let Some(crate::infer::DotCall::Fn(vref)) = self.typed.dot_calls.get(&x.id) {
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
                                if self.non_o1.contains(callee) && !enclosing_def.is_some_and(|ed| g.scc(ed).contains(callee)) {
                                    violation = Some((x.span, format!("calls `{}` (recursive or O(n))", r.def(*callee).name)));
                                    return;
                                }
                            }
                            _ => {}
                        }
                    }
                    if let Some((callee, _)) = x.call_parts() {
                        if let Some(inst) = self.typed.insts.get(&callee.id) {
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
        if let Some((vspan, why)) = violation {
            let spec_kw = match c.kind {
                ContractKind::Requires => "spec requires",
                ContractKind::Ensures => "spec ensures",
                _ => "spec requires",
            };
            self.diags.push(
                Diagnostic::error(
                    "E_RECURSIVE_CONTRACT",
                    source,
                    vspan,
                    format!(
                        "This `{}` on `{}` {} — ordinary contracts must be non-recursive O(1) pure predicates.",
                        c.kind.as_str(),
                        fn_name,
                        why
                    ),
                )
                .with_hint(format!(
                    "Use `{}` for recursive or O(n) specifications (checked in `ker test`, `ker prop`, and debug builds; erased in `--release` and never assumed by the prover).",
                    spec_kw
                )),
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
                    is_reflexive_ty(self.r, self.typed, tr_id, t, &mut HashSet::new())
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

    /// Fable H2: whether running non-`total` `f` may trap on a *domain*
    /// obligation it does not prove: an index or key, a divisor, a callee's
    /// `requires`, an `assert`, or a call to another such function (Int
    /// overflow is not a domain obligation). The body is walked exactly as
    /// a `total fn` body would be, and any `E_TOTAL_OBLIGATION` it raises
    /// is the answer; those diagnostics are then discarded.
    pub(super) fn domain_traps(&mut self, f: &'r FnDecl, source: SourceId) -> bool {
        if let Some(&b) = self.domain_cache.get(&f.id) {
            return b;
        }
        if self.domain_probing.contains(&f.id) {
            // Recursion adds no obligation site the probe in progress
            // won't see; the answer is just not final yet.
            self.domain_cycle = true;
            return false;
        }
        if self.domain_probing.len() > 16 {
            return true;
        }
        self.domain_probing.push(f.id);
        let outer_cycle = std::mem::replace(&mut self.domain_cycle, false);
        let n_diags = self.diags.len();
        let outer_report = std::mem::replace(&mut self.report_calls, true);
        let outer_total = std::mem::replace(&mut self.in_total, true);
        let outer_name = std::mem::replace(&mut self.cur_fn_name, f.name.clone());
        let outer_dec = self.cur_decreases.take();
        let outer_dec_ok = std::mem::replace(&mut self.decreases_all_proved, true);
        let outer_source = std::mem::replace(&mut self.source, source);
        let outer_trap = std::mem::replace(&mut self.trap, false);
        let outer_stale = std::mem::take(&mut self.stale);
        let outer_checking = std::mem::take(&mut self.checking);
        let mut env = Env::new();
        for prm in &f.params {
            env.insert(prm.id, AV::Top);
        }
        for c in &f.contracts {
            if c.kind == ContractKind::Requires {
                self.assume(&c.expr, true, &mut env);
            }
        }
        self.eval_fn_body(&f.body, &mut env);
        let traps = self.diags[n_diags..].iter().any(|d| d.code == "E_TOTAL_OBLIGATION");
        self.diags.truncate(n_diags);
        self.report_calls = outer_report;
        self.in_total = outer_total;
        self.cur_fn_name = outer_name;
        self.cur_decreases = outer_dec;
        self.decreases_all_proved = outer_dec_ok;
        self.source = outer_source;
        self.trap = outer_trap;
        self.stale = outer_stale;
        self.checking = outer_checking;
        self.domain_probing.pop();
        let cycle = std::mem::replace(&mut self.domain_cycle, outer_cycle);
        if traps || !cycle || self.domain_probing.is_empty() {
            self.domain_cache.insert(f.id, traps);
        } else {
            self.domain_cycle = true;
        }
        traps
    }

    /// Fable H2: inside a `total fn`, a call to non-`total` `f` whose body
    /// may trap on an unproved domain obligation.
    pub(super) fn check_total_callee(&mut self, span: Span, f: &'r FnDecl, source: SourceId) {
        if !(self.report_calls && self.in_total) || f.is_total || !self.domain_traps(f, source) {
            return;
        }
        self.diags.push(
            Diagnostic::error(
                "E_TOTAL_OBLIGATION",
                self.source,
                span,
                format!(
                    "Cannot prove that `{}` does not trap inside `total fn {}`: `{}` is not `total` and has an unproved domain obligation (an index, key, divisor, precondition or `assert`).",
                    f.name, self.cur_fn_name, f.name
                ),
            )
            .with_hint(format!("Mark `{}` as `total fn` so its preconditions are checked statically, or guard the domain condition directly.", f.name)),
        );
    }

    /// Fable M3: inside a `total fn`, a callable used as a first-class value
    /// (passed to `map`, bound with `let`, put in an array, ...) whose domain
    /// obligations cannot be discharged at indirect call sites:
    /// - a function (even `total fn`) with a non-spec `requires` precondition,
    /// - a non-`total` function whose body has an unproved domain obligation,
    /// - a domain-trapping builtin (`int::quot`, `int::rem`, `array::dot`,
    ///   `str::slice`, `str::split`, `set`) or `Index::index` / `IndexSet::set_at`.
    /// Direct calls never evaluate their callee here; they are checked in `call`.
    pub(super) fn check_total_fn_value(&mut self, e: &Expr) {
        if !(self.report_calls && self.in_total) {
            return;
        }
        let (f, source, is_total_impl) = match self.r.res.get(&e.id) {
            Some(Res::Value(ValueRef::Def(d))) if matches!(self.r.def(*d).kind, DefKind::Fn) => match self.r.fn_decl(*d) {
                Some(f) => (f, self.r.def(*d).source, self.total_impl_methods.contains(d)),
                None => return,
            },
            Some(Res::Local(LocalId(b))) => match self.local_fns.get(b) {
                Some(&(f, source)) => (f, source, false),
                None => return,
            },
            Some(Res::Value(ValueRef::Builtin(b))) => {
                let bi = &self.r.builtins[b.index()];
                let domain_builtin = matches!(
                    (bi.module, bi.name),
                    (Some("int"), "quot" | "rem")
                        | (Some("array"), "dot")
                        | (Some("str"), "slice" | "split")
                        | (None, "set" | "bit_shl" | "bit_shr")
                        | (Some("tensor"), "from_array" | "from_bytes" | "permute" | "slice" | "gather" | "scatter_add" | "cast_i64" | "cast_i32")
                );
                if domain_builtin {
                    let full = match bi.module {
                        Some(m) => format!("{m}::{}", bi.name),
                        None => bi.name.to_string(),
                    };
                    self.diags.push(
                        Diagnostic::error(
                            "E_TOTAL_OBLIGATION",
                            self.source,
                            e.span,
                            format!(
                                "Cannot prove that `{full}` does not trap inside `total fn {}`: `{full}` is used as a value and has a domain precondition that cannot be checked at indirect call sites.",
                                self.cur_fn_name
                            ),
                        )
                        .with_hint(format!("Wrap `{full}` in a lambda that checks its domain precondition before calling `{full}` directly.")),
                    );
                }
                return;
            }
            Some(Res::Value(ValueRef::Method(tr, idx))) => {
                let ti = self.r.trait_(*tr);
                let is_domain_method = self.r.modules[ti.module].is_std()
                    && ((ti.name == "Index" && ti.methods.get(*idx as usize).is_some_and(|m| m.name == "index"))
                        || (ti.name == "IndexSet" && ti.methods.get(*idx as usize).is_some_and(|m| m.name == "set_at")));
                if is_domain_method {
                    let mname = &ti.methods[*idx as usize].name;
                    self.diags.push(
                        Diagnostic::error(
                            "E_TOTAL_OBLIGATION",
                            self.source,
                            e.span,
                            format!(
                                "Cannot prove that `{mname}` does not trap inside `total fn {}`: `{mname}` is used as a value and has an indexing precondition that cannot be checked at indirect call sites.",
                                self.cur_fn_name
                            ),
                        )
                        .with_hint(format!("Wrap `{mname}` in a lambda that checks `.has(...)` before calling it directly.")),
                    );
                }
                return;
            }
            _ => return,
        };
        if f.contracts.iter().any(|c| c.kind == ContractKind::Requires) {
            self.diags.push(
                Diagnostic::error(
                    "E_TOTAL_OBLIGATION",
                    self.source,
                    e.span,
                    format!(
                        "Cannot prove that `{}` does not trap inside `total fn {}`: `{}` is used as a value and has a `requires` precondition that cannot be checked at indirect call sites.",
                        f.name, self.cur_fn_name, f.name
                    ),
                )
                .with_hint(format!("Wrap `{}` in a lambda that checks its `requires` condition before calling `{}` directly.", f.name, f.name)),
            );
            return;
        }
        if f.is_total || is_total_impl || !self.domain_traps(f, source) {
            return;
        }
        self.diags.push(
            Diagnostic::error(
                "E_TOTAL_OBLIGATION",
                self.source,
                e.span,
                format!(
                    "Cannot prove that `{}` does not trap inside `total fn {}`: `{}` is used as a value, is not `total`, and has an unproved domain obligation (an index, key, divisor, precondition or `assert`).",
                    f.name, self.cur_fn_name, f.name
                ),
            )
            .with_hint(format!("Mark `{}` as `total fn` so its preconditions are checked statically, or guard the domain condition inside it.", f.name)),
        );
    }

    /// Record a domain obligation site met during the main walk (not while
    /// probing another function's body or evaluating a condition quietly).
    /// `proved` must be false outside a `total` context.
    pub(super) fn note_site(&mut self, node: NodeId, kind: DomainKind, sub: u32, proved: bool) {
        if !self.report_calls || !self.domain_probing.is_empty() {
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
        if !self.report_calls {
            return;
        }
        let proved = self.in_total && *v == AV::Bool(Some(true));
        self.note_site(site, DomainKind::Assert, 0, proved);
        if proved || !self.in_total {
            return;
        }
        let c_s = crate::fmt::expr_to_string(cond);
        self.diags.push(
            Diagnostic::error(
                "E_TOTAL_OBLIGATION",
                self.source,
                span,
                format!("Cannot prove `assert {c_s}` inside `total fn {}`: a `total fn` may not trap on unproved assertions.", self.cur_fn_name),
            )
            .with_hint("Lift the condition into `requires`, handle it with `if`, or remove `total`."),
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
        if !self.report_calls {
            return;
        }
        use crate::types::{Ty, TyCon};
        let kind = if matches!(base_ty, Some(Ty::Con(TyCon::Array, _))) { DomainKind::ArrayIndex } else { DomainKind::KeyIndex };
        if !self.in_total {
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
                self.diags.push(
                    Diagnostic::error(
                        "E_TOTAL_OBLIGATION",
                        self.source,
                        span,
                        format!(
                            "Cannot prove array index `{b_s}[{i_s}]` is in bounds inside `total fn {}` (missing `{missing}`).",
                            self.cur_fn_name
                        ),
                    )
                    .with_hint(format!(
                        "Add a guard (`if 0 <= {i_s} and {i_s} < len({b_s}) {{ ... }}`), loop with `for i in {b_s}.indices()`, lift `requires 0 <= {i_s} and {i_s} < len({b_s})` into the signature, or drop `total`."
                    )),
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
                self.diags.push(
                    Diagnostic::error(
                        "E_TOTAL_OBLIGATION",
                        self.source,
                        span,
                        format!(
                            "Cannot prove key `{i_s}` is present in `{b_s}` for `{b_s}[{i_s}]` inside `total fn {}` (missing `{b_s}.contains({i_s})`).",
                            self.cur_fn_name
                        ),
                    )
                    .with_hint(format!(
                        "Add a guard (`if {b_s}.contains({i_s}) {{ ... }}`), use `{b_s}.get({i_s})` or `{b_s}.get_or({i_s}, default)`, lift `requires {b_s}.contains({i_s})` into the signature, or drop `total`."
                    )),
                );
            }
            _ => {
                if has_key {
                    self.note_site(site, kind, sub, true);
                    return;
                }
                self.note_site(site, kind, sub, false);
                self.diags.push(
                    Diagnostic::error(
                        "E_TOTAL_OBLIGATION",
                        self.source,
                        span,
                        format!(
                            "Cannot prove key `{i_s}` is present in `{b_s}` for `{b_s}[{i_s}]` inside `total fn {}` (missing `{b_s}.has({i_s})`).",
                            self.cur_fn_name
                        ),
                    )
                    .with_hint(format!(
                        "Add a guard (`if {b_s}.has({i_s}) {{ ... }}`), lift `requires {b_s}.has({i_s})` into the signature, or drop `total`."
                    )),
                );
            }
        }
    }

    /// Enforce non-zero divisor obligation inside a `total fn`, and record
    /// the site (the `%` or `int::quot`/`int::rem` call expression).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_nonzero_divisor(&mut self, site: NodeId, span: Span, op_label: &str, denom: &Expr, denom_av: &AV, denom_stale: bool, env: &Env) {
        if !self.report_calls {
            return;
        }
        let nz = if denom_stale {
            let iv = denom_av.iv();
            iv.lo.is_some_and(|l| l > 0) || iv.hi.is_some_and(|h| h < 0)
        } else {
            self.prove_neq_zero(denom, denom_av, env)
        };
        let proved = self.in_total && nz;
        self.note_site(site, DomainKind::Divisor, 0, proved);
        if proved || !self.in_total {
            return;
        }
        let d_s = crate::fmt::expr_to_string(denom);
        self.diags.push(
            Diagnostic::error(
                "E_TOTAL_OBLIGATION",
                self.source,
                span,
                format!(
                    "Cannot prove divisor `{d_s}` is non-zero in `{op_label}` inside `total fn {}` (missing `{d_s} != 0`).",
                    self.cur_fn_name
                ),
            )
            .with_hint(format!(
                "Add a guard (`if {d_s} != 0 {{ ... }}`), lift `requires {d_s} != 0` into the signature, or drop `total`."
            )),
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
        if !self.report_calls {
            return;
        }
        if module == Some("tensor") {
            return self.check_tensor_domain(site, span, name, args, vals, arg_stale, env);
        }
        let kind = match (module, name, args.len()) {
            (Some("str"), "slice", 3) => DomainKind::StrSlice,
            (Some("str"), "split", 2) => DomainKind::Separator,
            (None, "bit_shl" | "bit_shr", 2) => DomainKind::ShiftAmount,
            _ => return,
        };
        if !self.in_total {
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
                let chars = match (&s.kind, self.local(s)) {
                    (ExprKind::Str(lit), _) => Some(Linear::Const(lit.chars().count() as i128)),
                    (_, Some(id)) if !stale(0) => Some(Linear::Single(Atom::CharLen(id), 0)),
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
                let ok = match (&sep.kind, self.local(sep)) {
                    (ExprKind::Str(lit), _) => !lit.is_empty(),
                    (_, Some(id)) if !stale(1) => env.is_neq_zero(Atom::Len(id)) || self.prove_linear_pos(Linear::Single(Atom::Len(id), 0), env),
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
                self.source,
                span,
                format!("Cannot prove that `{call}` does not trap inside `total fn {}` (missing `{miss}`).", self.cur_fn_name),
            )
            .with_hint(format!("Add a guard (`if {miss} {{ ... }}`), lift `requires {miss}` into the signature, or drop `total`.")),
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
        // H3): the body being probed for domain traps, else the definition
        // the main walk is checking.
        let in_kernel = match self.domain_probing.last() {
            Some(f) => self.kernel_only.contains(f),
            None => self.cur_def.and_then(|d| self.r.fn_decl(d)).is_some_and(|f| self.kernel_only.contains(&f.id)),
        };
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
                    .and_then(|(_, s)| crate::tensor::lang::shape_axes(&s).iter().try_fold(1u64, |acc, a| acc.checked_mul(crate::tensor::lang::static_size(self.r, a)?)));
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
                let rank1 = dims_of(args[0]).filter(|d| d.len() == 1).map(|d| d[0]);
                let dim = rank1.filter(|d| *d >= 0);
                // v0.8-final (Fable H2): a runtime-sized axis is bounded by
                // the tensor's length atom (`tensor::len(x)`, equal to
                // `len(xs)` for `with x <- tensor::sized(xs)`).
                let dyn_len = if stale(0) {
                    None
                } else {
                    rank1
                        .filter(|d| *d < 0)
                        .and_then(|_| self.local(unwrap_trivial(args[0])))
                        .map(|id| Linear::Single(Atom::Len(id), 1))
                };
                let mut miss = Vec::new();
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
            ("cast_i64" | "cast_i32", 1) if is_float(args[0]) => {
                let bound = if name == "cast_i64" { i64::MAX as f64 } else { i32::MAX as f64 };
                let ok = self.tensor_literals(args[0]).is_some_and(|xs| {
                    xs.iter().all(|x| match x {
                        TLit::Int(i) => (*i as f64).abs() < bound,
                        TLit::Float(f) => f.is_finite() && f.trunc().abs() < bound,
                    })
                });
                (!ok).then(|| format!("every element of {} is finite and fits {}", s_of(args[0]), if name == "cast_i64" { "Int" } else { "I32" }))
            }
            ("reshape" | "broadcast", 1) | ("concatenate" | "permute", 2) | ("slice", 3) | ("layernorm", 4) | ("conv2d", 2) => self.shape_obligation(site, name, args),
            _ => None,
        };
        let Some(miss) = missing else { return };
        self.trap = true;
        if !self.in_total {
            return;
        }
        self.diags.push(
            Diagnostic::error(
                "E_TOTAL_OBLIGATION",
                self.source,
                span,
                format!("Cannot prove that `tensor::{name}` does not trap inside `total fn {}` (missing `{miss}`).", self.cur_fn_name),
            )
            .with_hint(match name {
                "gather" | "scatter_add" => "Index with literal rows (`tensor::from_array([...])`), export the function as a `@kernel` (whose module reports index validity), or drop `total`.".to_string(),
                "from_array" => "Give the array a literal length that matches the shape, use `with x <- tensor::sized(xs)` for a size from data, or drop `total`.".to_string(),
                "from_bytes" => "Supply exactly the bytes required by the result type. For Bool, prove every byte is 0 or 1. Otherwise drop `total`.".to_string(),
                "permute" | "slice" => "Use literal arrays that fit the input and agree with the result shape, or drop `total`.".to_string(),
                "reshape" | "broadcast" | "concatenate" | "layernorm" | "conv2d" => {
                    "Use shapes whose sizes the checker can match (static sizes, or the same index sets on both sides), or drop `total`.".to_string()
                }
                _ => format!("Guard the call (`if {miss} {{ ... }}`) where the prover can see it, compute in a form it can check, or drop `total`."),
            }),
        );
    }

    /// Only look through immutable bindings. A mutable slot can have
    /// changed since initialization, including in a later argument.
    fn tensor_arg<'a>(&'a self, e: &'a Expr) -> &'a Expr {
        let e = unwrap_trivial(e);
        let Some(id) = self.local(e) else { return e };
        self.let_init(id).or_else(|| {
            // During a partial-callee probe, cur_def still names the caller.
            let probe = *self.domain_probing.last()?;
            let f = self.local_fns.get(&probe).map(|&(f, _)| f).or_else(|| {
                self.r.defs.iter().filter(|d| d.source == self.source).filter_map(|d| self.r.fn_decl(d.id)).find(|f| f.id == probe)
            })?;
            block_let_init(&f.body, id)
        }).map(unwrap_trivial).unwrap_or(e)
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
        let len = lang::shape_axes(args.get(1)?).iter().try_fold(width, |n: u64, a| n.checked_mul(lang::static_size(self.r, a)?))?;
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
        use crate::tensor::lang::{shape_axes, static_size};
        use crate::types::{Ty, TyCon};
        let r = self.r;
        let shape = |t: Option<&Ty>| match t.map(|t| self.typed.subst.zonk(t)) {
            Some(Ty::Con(TyCon::Tensor, a)) if a.len() == 2 => Some(a[1].clone()),
            _ => None,
        };
        let arg_shape = |i: usize| shape(args.get(i).and_then(|e| self.typed.expr_types.get(&e.id)));
        let result = shape(self.typed.expr_types.get(&site));
        // An unannotated result nothing constrains claims no dims.
        let free = matches!(result, Some(Ty::Var(_)));
        let text = |s: &Option<Ty>| match s {
            Some(t) => crate::types::TyPrinter::new(r, &self.typed.subst).ty(t),
            None => "?".to_string(),
        };
        let axes = |s: &Option<Ty>| s.as_ref().map(shape_axes);
        let size = |a: &Ty| static_size(r, a);
        let same = |a: &Ty, b: &Ty| a == b || matches!((size(a), size(b)), (Some(m), Some(n)) if m == n);
        let (x, s_x) = (arg_shape(0), crate::fmt::expr_to_string(args[0]));
        match name {
            "permute" | "slice" => {
                // A generic shape can specialize to a tuple of any rank.
                let ok = axes(&x).zip(axes(&result)).is_some_and(|(xa, za)| {
                    // A generalized result will acquire a shape from its caller.
                    if let Some(t @ Ty::Var(v)) = &result {
                        if self.typed.generic_vars.values().any(|vs| vs.contains(t)) || self.typed.local_schemes.values().any(|vs| vs.contains(v)) {
                            return false;
                        }
                    }
                    let rank = xa.len();
                    if !xa.iter().all(|a| crate::tensor::lang::is_axis_set(r, a)) || (!free && za.len() != rank) {
                        return false;
                    }
                    let Some(first) = self.literal_dims(args[1]).filter(|v| v.len() == rank) else { return false };
                    if name == "permute" {
                        let mut seen = vec![false; rank];
                        first.iter().enumerate().all(|(i, &axis)| {
                            let Ok(p) = usize::try_from(axis) else { return false };
                            p < rank && !std::mem::replace(&mut seen[p], true) && (free || same(&xa[p], &za[i]))
                        })
                    } else {
                        let Some(lens) = self.literal_dims(args[2]).filter(|v| v.len() == rank) else { return false };
                        first.iter().zip(lens).enumerate().all(|(i, (&start, len))| {
                            start.checked_add(len).zip(size(&xa[i])).is_some_and(|(end, dim)| end <= dim)
                                && (free || size(&za[i]) == Some(len))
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
                let ok = axes(&x).zip(axes(&y)).is_some_and(|(xa, ya)| {
                    if xa.is_empty() || xa.len() != ya.len() {
                        return false;
                    }
                    if free {
                        return (1..xa.len()).all(|k| same(&xa[k], &ya[k]));
                    }
                    let Some(za) = axes(&result).filter(|za| za.len() == xa.len()) else { return false };
                    (1..xa.len()).all(|k| same(&xa[k], &ya[k]) && same(&xa[k], &za[k])) && [&xa[0], &ya[0], &za[0]].iter().all(|a| size(a).is_some())
                });
                (!ok).then(|| format!("{} and {} (shapes {} and {}) join along the first axis to the result shape {}", s_x, crate::fmt::expr_to_string(args[1]), text(&x), text(&y), text(&result)))
            }
            "layernorm" => {
                let g = arg_shape(1);
                let ok = axes(&x).zip(axes(&g)).is_some_and(|(xa, ga)| ga.len() == 1 && xa.last().is_some_and(|l| same(l, &ga[0])));
                (!ok).then(|| format!("gamma and beta have the shape of the last axis of {} (shape {}), not {}", s_x, text(&x), text(&g)))
            }
            _ => {
                // conv2d (stride 1, no padding): the types tie the batch and
                // channel axes; height and width must be static, the kernel
                // must fit, and a declared output must be the valid size.
                let w = arg_shape(1);
                let ok = axes(&x).zip(axes(&w)).is_some_and(|(xa, wa)| {
                    let za = axes(&result);
                    xa.len() == 4
                        && wa.len() == 4
                        && (2..4).all(|k| match (size(&xa[k]), size(&wa[k])) {
                            (Some(h), Some(kh)) if h >= kh => free || za.as_ref().is_some_and(|za| za.len() == 4 && size(&za[k]) == Some(h - kh + 1)),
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
        if let Some(id) = self.local(xs) {
            if let Some(ExprKind::Array(items)) = self.let_init(id).map(|e| &unwrap_trivial(e).kind) {
                return items.len() as i128 == n;
            }
            return env.diff_ub(Atom::Len(id), Atom::Zero).is_some_and(|w| w <= n) && env.diff_ub(Atom::Zero, Atom::Len(id)).is_some_and(|w| w <= -n);
        }
        false
    }

    /// The elements of a tensor built from literals: `tensor::from_array`
    /// of a literal array or `tensor::full` of a literal (inline, or bound
    /// by a `let` in the function being checked).
    fn tensor_literals(&self, e: &Expr) -> Option<Vec<TLit>> {
        let mut e = unwrap_trivial(e);
        if let Some(id) = self.local(e) {
            e = unwrap_trivial(self.let_init(id)?);
        }
        let (callee, args) = e.call_parts()?;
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

    /// The initializer of the immutable `let x = ...` binding `id` in the
    /// function the main walk is checking.
    fn let_init(&self, id: NodeId) -> Option<&'r Expr> {
        let d = self.cur_def?;
        if let ItemKind::Trait(t) = &self.r.item(d).kind {
            // Binder ids are unique across the methods of a trait.
            return t.methods.iter().filter_map(|m| m.default_body.as_ref()).find_map(|b| block_let_init(b, id));
        }
        block_let_init(&self.r.fn_decl(d)?.body, id)
    }

    /// Enforce static `decreases` proof on a recursive call inside a `total fn`.
    pub(super) fn check_total_decreases_call(&mut self, span: Span, dec: &TotalDecreases<'r>, args: &[&Expr], arg_stale: &[bool], env: &Env) {
        if !(self.report_calls && self.in_total) {
            return;
        }
        if args.len() != dec.params.len() {
            self.decreases_all_proved = false;
            return;
        }
        let m_entry = self.eval_linear(dec.measure, env);
        let m_call = self.eval_linear_subst(dec.measure, dec.params, args, arg_stale, env);
        let ok = match (m_entry, m_call) {
            (Some(me), Some(mc)) => self.prove_linear_nonneg(mc, env) && self.prove_linear_lt(mc, me, env),
            _ => false,
        };
        if !ok {
            self.decreases_all_proved = false;
            let m_s = crate::fmt::expr_to_string(dec.measure);
            self.diags.push(
                Diagnostic::error(
                    "E_TOTAL_OBLIGATION",
                    self.source,
                    span,
                    format!(
                        "Cannot statically prove termination measure `decreases {m_s}` stays non-negative and strictly decreases at this recursive call in `total fn {}`.",
                        dec.fn_name
                    ),
                )
                .with_hint("Guard the recursive call with a base check (e.g. `if n <= 0 { ... }`), strengthen `requires`, use structural recursion, or drop `total` if a runtime-guarded `decreases` check is intended."),
            );
        }
    }

    /// Check `f`'s preconditions at a call with argument values `vals`:
    /// report a certain violation (during the main walk) and record that the
    /// call may trap unless every precondition is known to hold. A callee
    /// with postconditions may trap on them too.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_call_site(&mut self, e: &'r Expr, f: &'r FnDecl, callee_source: SourceId, args: &[&'r Expr], vals: &[AV], arg_stale: &[bool], caller_env: &Env) {
        // An arity mismatch (already a type error) proves nothing; it used
        // to index past the argument list.
        if self.checking.contains(&f.id) || self.checking.len() > 16 || args.len() < f.params.len() || vals.len() < f.params.len() {
            self.trap = true;
            return;
        }
        self.checking.push(f.id);
        self.check_call_site_inner(e, f, callee_source, args, vals, arg_stale, caller_env);
        self.checking.pop();
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_call_site_inner(&mut self, e: &'r Expr, f: &'r FnDecl, callee_source: SourceId, args: &[&'r Expr], vals: &[AV], arg_stale: &[bool], caller_env: &Env) {
        let mut callee_env = Env::new();
        for (p, v) in f.params.iter().zip(vals) {
            callee_env.insert(p.id, v.clone());
        }
        let stale = |j: usize| arg_stale.get(j).copied().unwrap_or(false);
        // Transfer symbolic relational, length, non-zero, and membership facts
        // from the caller's arguments to the callee's parameters, skipping any
        // argument whose locals were mutated after it was evaluated.
        let arg_lins: Vec<Option<(Atom, i128)>> = args
            .iter()
            .enumerate()
            .map(|(j, a)| if stale(j) { None } else { self.eval_linear(a, caller_env).and_then(Linear::as_atom_offset) })
            .collect();
        let arg_locals: Vec<Option<NodeId>> = args
            .iter()
            .enumerate()
            .map(|(j, a)| if stale(j) { None } else { self.local(a) })
            .collect();
        for (j, p) in f.params.iter().enumerate() {
            let arg = unwrap_trivial(args[j]);
            let arg_nz = if stale(j) {
                let iv = vals[j].iv();
                iv.lo.is_some_and(|l| l > 0) || iv.hi.is_some_and(|h| h < 0)
            } else {
                self.prove_neq_zero(arg, &vals[j], caller_env)
            };
            if arg_nz {
                callee_env.add_neq_zero(Atom::Local(p.id));
            }
            if let Some((u, c)) = arg_lins[j] {
                // Exact (checked) weights: a saturated `w - c` would claim a
                // tighter bound than the true one; skip the edge instead.
                if let Some(w) = caller_env.diff_ub(Atom::Zero, u).and_then(|w| w.checked_sub(c)) {
                    // `0 - u <= w` => `0 - (u + c) <= w - c`.
                    callee_env.add_edge(Atom::Zero, Atom::Local(p.id), w);
                }
                if let Some(w) = caller_env.diff_ub(u, Atom::Zero).and_then(|w| w.checked_add(c)) {
                    // `u - 0 <= w` => `(u + c) - 0 <= w + c`.
                    callee_env.add_edge(Atom::Local(p.id), Atom::Zero, w);
                }
            }
            if let Some(aid) = arg_locals[j] {
                if let Some(w) = caller_env.diff_ub(Atom::Zero, Atom::Len(aid)) {
                    callee_env.add_edge(Atom::Zero, Atom::Len(p.id), w);
                }
                if let Some(w) = caller_env.diff_ub(Atom::Len(aid), Atom::Zero) {
                    callee_env.add_edge(Atom::Len(p.id), Atom::Zero, w);
                }
                if caller_env.is_neq_zero(Atom::Len(aid)) {
                    callee_env.add_neq_zero(Atom::Len(p.id));
                }
                for (cid, ka) in &caller_env.has_key {
                    if *cid == aid && !matches!(ka, KeyAtom::Local(_)) {
                        callee_env.add_has_key(p.id, ka.clone());
                    }
                }
            } else if let ExprKind::Array(elems) = &arg.kind {
                callee_env.add_eq(Atom::Len(p.id), Atom::Zero, elems.len() as i128);
            } else if let ExprKind::Dict(entries) = &arg.kind {
                for (ek, _) in entries {
                    if let Some(ka) = self.key_atom(ek) {
                        if !matches!(ka, KeyAtom::Local(_)) {
                            callee_env.add_has_key(p.id, ka);
                        }
                    }
                }
            }
        }
        // Pairwise relations between arguments `(j, k)`.
        for j in 0..f.params.len() {
            for k in 0..f.params.len() {
                if j == k {
                    continue;
                }
                let pj = f.params[j].id;
                let pk = f.params[k].id;
                if let (Some((uj, cj)), Some((uk, ck))) = (arg_lins[j], arg_lins[k]) {
                    if let Some(w) = caller_env.diff_ub(uj, uk).and_then(|w| w.checked_add(cj.checked_sub(ck)?)) {
                        // `(uj + cj) - (uk + ck) <= w + cj - ck`.
                        callee_env.add_edge(Atom::Local(pj), Atom::Local(pk), w);
                    }
                }
                if let (Some((uj, cj)), Some(ak)) = (arg_lins[j], arg_locals[k]) {
                    if let Some(w) = caller_env.diff_ub(uj, Atom::Len(ak)).and_then(|w| w.checked_add(cj)) {
                        callee_env.add_edge(Atom::Local(pj), Atom::Len(pk), w);
                    }
                    if let Some(w) = caller_env.diff_ub(Atom::Len(ak), uj).and_then(|w| w.checked_sub(cj)) {
                        callee_env.add_edge(Atom::Len(pk), Atom::Local(pj), w);
                    }
                }
                if let (Some(aj), Some(ak)) = (arg_locals[j], arg_locals[k]) {
                    if let Some(w) = caller_env.diff_ub(Atom::Len(aj), Atom::Len(ak)) {
                        callee_env.add_edge(Atom::Len(pj), Atom::Len(pk), w);
                    }
                    if caller_env.has_membership(aj, &KeyAtom::Local(ak)) {
                        callee_env.add_has_key(pj, KeyAtom::Local(pk));
                    }
                }
                if !stale(k) {
                    if let (Some(aj), Some(ka)) = (arg_locals[j], self.key_atom(args[k])) {
                        if caller_env.has_membership(aj, &ka) {
                            callee_env.add_has_key(pj, KeyAtom::Local(pk));
                        }
                    }
                }
            }
        }

        for (i, c) in f.contracts.iter().enumerate() {
            match c.kind {
                ContractKind::Ensures => {
                    self.trap = true;
                    continue;
                }
                ContractKind::Decreases => continue,
                // `spec` contracts are checked only in test/debug runs and
                // are never assumed: treat them as possible traps.
                ContractKind::SpecRequires | ContractKind::SpecEnsures => {
                    self.trap = true;
                    continue;
                }
                ContractKind::Requires => {}
            }
            let quiet = std::mem::replace(&mut self.report_calls, false);
            let outer_total = std::mem::replace(&mut self.in_total, false);
            let (v, may_trap) = self.eval_cond(&c.expr, &mut callee_env.clone());
            self.in_total = outer_total;
            self.report_calls = quiet;
            if may_trap || v != AV::Bool(Some(true)) {
                self.trap = true;
            }
            if self.report_calls {
                self.note_site(e.id, DomainKind::CalleeRequires, i as u32, self.in_total && v == AV::Bool(Some(true)));
                if v == AV::Bool(Some(false)) {
                    let cond = crate::fmt::expr_to_string(&c.expr);
                    let callee_loc = format_loc(self.sources, callee_source, c.span);
                    let d = Diagnostic::error(
                        "E_CONTRACT_VIOLATION",
                        self.source,
                        e.span,
                        format!("This call to `{}` always breaks its precondition `requires {}`.", f.name, cond),
                    )
                    .with_hint(format!("Pass arguments that satisfy `{}`.", cond))
                    .with_note(format!(
                        "Precondition `requires {}` is declared on `{}` at {} (bytes {}..{}); the caller is to blame.",
                        cond, f.name, callee_loc, c.span.start, c.span.end
                    ));
                    self.diags.push(d);
                } else if self.in_total && v != AV::Bool(Some(true)) {
                    let cond = crate::fmt::expr_to_string(&c.expr);
                    let callee_loc = format_loc(self.sources, callee_source, c.span);
                    let d = Diagnostic::error(
                        "E_TOTAL_OBLIGATION",
                        self.source,
                        e.span,
                        format!(
                            "Cannot prove precondition `requires {}` of `{}` inside `total fn {}`.",
                            cond, f.name, self.cur_fn_name
                        ),
                    )
                    .with_hint("Add a guard (`if ... { ... }`), lift the precondition into `requires`, or drop `total`.")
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
