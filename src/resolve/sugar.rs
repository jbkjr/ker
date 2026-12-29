//! v0.4 desugaring around name resolution: named and default arguments,
//! struct field defaults, effect transcripts, and the law functions of
//! [`super::laws`].
//!
//! * Before items are collected, [`expand`] turns each default value into a
//!   hidden pure function (`$default:step.delta`) and each trait and effect
//!   law into hidden law functions, and sets `test laws` bindings aside for
//!   [`super::laws::attach_laws`].
//! * Once scopes are built and operation kinds decided,
//!   [`derive_transcripts`] gives each effect that is recorded or has laws,
//!   and whose operations all resume exactly once, its transcript helpers:
//!   `E::Call` / `E::Reply` (one constructor per operation),
//!   `E::record(body)` (forwards each operation outward and returns the
//!   `(Call, Reply)` transcript) and `E::replay(trace, body)` (answers each
//!   operation from a transcript).
//! * After bodies are resolved, [`rewrite_calls`] puts every direct call into
//!   positional form (named arguments placed, omitted defaults filled with
//!   calls of the hidden functions) and completes struct literals. A
//!   dot-call `x.f(...)` keeps its arguments: its callee depends on the
//!   receiver's type, so type inference matches them with [`match_args`]
//!   and records where each parameter's value comes from.

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::ast::*;
use crate::diag::Diagnostic;
use crate::ids::*;
use crate::span::{SourceId, Span};

use super::model::*;

/// First id handed to synthesized nodes: above the parser's ids, below the
/// walker's synthetic binders.
const SUGAR_BASE: u32 = 0x3000_0000;

/// Prefix of the hidden function that computes a default value.
pub const DEFAULT_PREFIX: &str = "$default:";

/// Split a hidden default-value helper name (`$default:owner.param`) into
/// `(owner, param)`. Returns `None` for any name without [`DEFAULT_PREFIX`].
pub fn split_default_helper_name(name: &str) -> Option<(&str, Option<&str>)> {
    let rest = name.strip_prefix(DEFAULT_PREFIX)?;
    Some(match rest.rsplit_once('.') {
        Some((owner, param)) => (owner, Some(param)),
        // No helper gets here: every default helper name is built as `owner.param`.
        None => (rest, None),
    })
}

/// Hidden default-value functions are named for the user, never as
/// `$default:owner.param`.
pub fn default_value_name(name: &str) -> Option<String> {
    let (owner, param) = split_default_helper_name(name)?;
    Some(match param {
        Some(p) => format!("the default value of `{p}` in `{owner}`"),
        None => format!("the default value of `{owner}`"),
    })
}

/// Qualifier head of a compiler-generated path that resolves in another
/// module's own scope: `$mod::a::b::name` means `name` as module `a::b`
/// sees it (`$mod::name` for the entry module). The lexer never produces
/// `$`, so user code cannot write one.
pub(super) const HOME_QUAL: &str = "$mod";

/// Separates a [`HOME_QUAL`] module path from a qualifier written in that
/// module: `$mod::a::$::cc::name` means `cc::name` as module `a` sees it.
const HOME_SEP: &str = "$";

/// Is `qual` a [`HOME_QUAL`] qualifier?
pub(super) fn is_home_qual(qual: &[String]) -> bool {
    qual.first().is_some_and(|s| s == HOME_QUAL)
}

/// A [`HOME_QUAL`] qualifier's module path and the qualifier written in
/// that module (empty for a free name).
pub(super) fn split_home(qual: &[String]) -> Option<(&[String], &[String])> {
    if !is_home_qual(qual) {
        return None;
    }
    let rest = &qual[1..];
    Some(match rest.iter().position(|s| s == HOME_SEP) {
        Some(i) => (&rest[..i], &rest[i + 1..]),
        None => (rest, &[]),
    })
}

pub(super) fn home_qual(module_path: &[String]) -> Vec<String> {
    std::iter::once(HOME_QUAL.to_string()).chain(module_path.iter().cloned()).collect()
}

/// `qual` as written in the module `home` names (a [`HOME_QUAL`]): a free
/// name gets `home`, a qualified one (`cc::Ask`) `home::$::cc`.
pub(super) fn home_path(home: &[String], qual: &[String]) -> Vec<String> {
    if qual.is_empty() {
        return home.to_vec();
    }
    if is_home_qual(qual) {
        return qual.to_vec();
    }
    home.iter().map(String::as_str).chain(std::iter::once(HOME_SEP)).chain(qual.iter().map(String::as_str)).map(str::to_string).collect()
}

/// State carried from [`expand`] through [`super::laws::attach_laws`] to
/// [`rewrite_calls`].
pub(super) struct Sugar {
    pub(super) next: u32,
    pub(super) laws: Vec<LawRecord>,
    /// Each `test laws` binding and its module, expanded once the effect
    /// it names is resolved.
    pub(super) bindings: Vec<(usize, LawBinding)>,
}

/// Is `name` a compiler-synthesized definition (hidden default or derived
/// effect helper) rather than one the user wrote?
pub fn is_synthetic_name(name: &str) -> bool {
    name.starts_with('$') || name.contains("::")
}

// ---------------------------------------------------------------------------
// Tree building

pub(super) struct B<'a> {
    pub(super) next: &'a mut u32,
    pub(super) sp: Span,
}

impl B<'_> {
    pub(super) fn id(&mut self) -> NodeId {
        let id = NodeId(*self.next);
        *self.next += 1;
        id
    }

    pub(super) fn e(&mut self, kind: ExprKind) -> Expr {
        Expr { id: self.id(), kind, span: self.sp }
    }

    pub(super) fn path(&self, name: &str) -> Path {
        Path::simple(name, self.sp)
    }

    pub(super) fn var(&mut self, name: &str) -> Expr {
        let p = self.path(name);
        self.e(ExprKind::Var(p))
    }

    pub(super) fn ctor(&mut self, name: &str) -> Expr {
        let p = self.path(name);
        self.e(ExprKind::Ctor(p))
    }

    pub(super) fn call(&mut self, f: Expr, args: Vec<Expr>) -> Expr {
        self.e(ExprKind::Call(Box::new(f), args))
    }

    pub(super) fn callv(&mut self, name: &str, args: Vec<Expr>) -> Expr {
        let f = self.var(name);
        self.call(f, args)
    }

    pub(super) fn block(&self, stmts: Vec<Stmt>, tail: Expr) -> Block {
        Block { stmts, tail: Some(Box::new(tail)), span: self.sp }
    }

    pub(super) fn bexpr(&mut self, b: Block) -> Expr {
        self.e(ExprKind::Block(b))
    }

    pub(super) fn thunk(&mut self, body: Block) -> Expr {
        self.e(ExprKind::Lambda(Vec::new(), body))
    }

    pub(super) fn tuple(&mut self, xs: Vec<Expr>) -> Expr {
        self.e(ExprKind::Tuple(xs))
    }

    pub(super) fn pvar(&mut self, name: &str) -> Pat {
        Pat { id: self.id(), kind: PatKind::Var(name.into()), span: self.sp }
    }

    pub(super) fn pwild(&mut self) -> Pat {
        Pat { id: self.id(), kind: PatKind::Wild, span: self.sp }
    }

    pub(super) fn ptuple(&mut self, ps: Vec<Pat>) -> Pat {
        Pat { id: self.id(), kind: PatKind::Tuple(ps), span: self.sp }
    }

    pub(super) fn let_(&mut self, pat: Pat, value: Expr) -> Stmt {
        Stmt::Let { pat, ty: None, value, span: self.sp }
    }

    pub(super) fn var_stmt(&mut self, name: &str, value: Expr) -> Stmt {
        Stmt::Var { id: self.id(), name: name.into(), name_span: self.sp, ty: None, value, span: self.sp }
    }

    pub(super) fn assign(&mut self, name: &str, op: Option<AssignOp>, value: Expr) -> Stmt {
        let target = Place { id: self.id(), name: name.into(), name_span: self.sp, segs: Vec::new(), span: self.sp };
        Stmt::Assign { target, op, value, span: self.sp }
    }

    pub(super) fn param(&mut self, name: &str, ty: TypeExpr) -> Param {
        Param { id: self.id(), name: name.into(), ty: Some(ty), span: self.sp, pat: None, default: None, out: false }
    }

    pub(super) fn ty(&self, name: &str, args: Vec<TypeExpr>) -> TypeExpr {
        TypeExpr::Named { path: self.path(name), args, span: self.sp }
    }

    pub(super) fn tvar(&self, name: &str) -> TypeExpr {
        TypeExpr::Var(name.into(), self.sp)
    }

    pub(super) fn fresh_expr(&mut self, mut e: Expr) -> Expr {
        FreshIds { next: self.next }.visit_expr(&mut e);
        e
    }

    pub(super) fn fresh_block(&mut self, mut b: Block) -> Block {
        walk_block_mut(&mut FreshIds { next: self.next }, &mut b);
        b
    }

    pub(super) fn fresh_param(&mut self, mut p: Param) -> Param {
        walk_param_mut(&mut FreshIds { next: self.next }, &mut p);
        p
    }

    /// A function item (pure unless `row` says otherwise).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn fn_item(&mut self, vis: Visibility, name: &str, params: Vec<Param>, ret: Option<TypeExpr>, row: RowExpr, bounds: Vec<Bound>, body: Block, span: Span) -> Item {
        let f = FnDecl {
            vis,
            attrs: Vec::new(),
            is_total: false,
            total_kw: None,
            expr_body: false,
            id: self.id(),
            name: name.into(),
            name_span: span,
            params,
            params_end: 0,
            ret,
            row: Some(row),
            bounds,
            contracts: Vec::new(),
            body,
            span,
            ext: None,
        };
        Item { kind: ItemKind::Fn(f), span }
    }
}

fn empty_row(span: Span) -> RowExpr {
    RowExpr { labels: Vec::new(), rest: None, span }
}

fn type_vars(t: &TypeExpr, out: &mut Vec<String>) {
    match t {
        TypeExpr::Var(v, _) => {
            if !out.contains(v) {
                out.push(v.clone());
            }
        }
        TypeExpr::Named { args, .. } => args.iter().for_each(|a| type_vars(a, out)),
        TypeExpr::Tuple(ts, _) => ts.iter().for_each(|a| type_vars(a, out)),
        TypeExpr::Fn { params, ret, row, .. } => {
            params.iter().for_each(|a| type_vars(a, out));
            type_vars(ret, out);
            if let Some(r) = row {
                for l in &r.labels {
                    l.args.iter().for_each(|a| type_vars(a, out));
                    if let Some(inst) = &l.instance {
                        type_vars(inst, out);
                    }
                }
                if let Some(rest) = &r.rest {
                    if !out.contains(rest) {
                        out.push(rest.clone());
                    }
                }
            }
        }
        TypeExpr::Record { fields, rest, .. } => {
            fields.iter().for_each(|(_, a)| type_vars(a, out));
            if let Some(r) = rest {
                if !out.contains(r) {
                    out.push(r.clone());
                }
            }
        }
        TypeExpr::Infer(_) | TypeExpr::Nat(..) => {}
    }
}

pub(super) fn has_type_vars(t: &TypeExpr) -> bool {
    let mut v = Vec::new();
    type_vars(t, &mut v);
    !v.is_empty()
}

/// `t` with each type variable in `map` replaced.
pub(super) fn subst(t: &TypeExpr, map: &[(String, TypeExpr)]) -> TypeExpr {
    match t {
        TypeExpr::Var(v, _) => map.iter().find(|(n, _)| n == v).map(|(_, r)| r.clone()).unwrap_or_else(|| t.clone()),
        TypeExpr::Named { path, args, span } => {
            if path.qual.is_empty() && args.is_empty() {
                if let Some((_, r)) = map.iter().find(|(n, _)| n == &path.name) {
                    return r.clone();
                }
            }
            TypeExpr::Named { path: path.clone(), args: args.iter().map(|a| subst(a, map)).collect(), span: *span }
        }
        TypeExpr::Tuple(ts, sp) => TypeExpr::Tuple(ts.iter().map(|a| subst(a, map)).collect(), *sp),
        TypeExpr::Fn { params, ret, row, span, is_total } => TypeExpr::Fn {
            params: params.iter().map(|a| subst(a, map)).collect(),
            ret: Box::new(subst(ret, map)),
            row: row.as_ref().map(|r| {
                let mut labels: Vec<RowLabel> = r
                    .labels
                    .iter()
                    .map(|l| RowLabel {
                        name: l.name.clone(),
                        args: l.args.iter().map(|a| subst(a, map)).collect(),
                        instance: l.instance.as_ref().map(|i| subst(i, map)),
                        span: l.span,
                    })
                    .collect();
                let rest = match &r.rest {
                    Some(v) => match map.iter().find(|(n, _)| n == v).map(|(_, rep)| rep) {
                        Some(TypeExpr::Var(v2, _)) => Some(v2.clone()),
                        Some(TypeExpr::Named { path, args, span }) => {
                            labels.push(RowLabel { name: path.clone(), args: args.clone(), instance: None, span: *span });
                            None
                        }
                        _ => Some(v.clone()),
                    },
                    None => None,
                };
                RowExpr { labels, rest, span: r.span }
            }),
            span: *span,
            is_total: *is_total,
        },
        TypeExpr::Record { fields, rest, span } => {
            let mut out_fields: Vec<(String, TypeExpr)> = fields.iter().map(|(n, a)| (n.clone(), subst(a, map))).collect();
            let out_rest = match rest {
                Some(v) => match map.iter().find(|(n, _)| n == v).map(|(_, rep)| rep) {
                    Some(TypeExpr::Var(v2, _)) => Some(v2.clone()),
                    Some(TypeExpr::Record { fields: extra, rest: r2, .. }) => {
                        out_fields.extend(extra.iter().cloned());
                        r2.clone()
                    }
                    _ => Some(v.clone()),
                },
                None => None,
            };
            TypeExpr::Record { fields: out_fields, rest: out_rest, span: *span }
        }
        TypeExpr::Infer(_) | TypeExpr::Nat(..) => t.clone(),
    }
}

/// `read_file` → `ReadFile`.
pub(super) fn camel(op: &str) -> String {
    op.split('_')
        .filter(|s| !s.is_empty())
        .map(|s| {
            let mut c = s.chars();
            match c.next() {
                Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
                None => String::new(),
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Phase 1: expansion before item collection

/// Rejects default values on local `fn`s (their calls are not resolved to
/// a declaration with a stable home for the hidden default function).
struct LocalDefaults<'a> {
    source: SourceId,
    diags: &'a mut Vec<Diagnostic>,
}

impl VisitMut for LocalDefaults<'_> {
    fn visit_fn(&mut self, f: &mut FnDecl) {
        for p in &mut f.params {
            if let Some(d) = p.default.take() {
                self.diags.push(Diagnostic::error(
                    "E_DEFAULT_PARAM_UNSUPPORTED",
                    self.source,
                    d.span,
                    format!("A local `fn` cannot give `{}` a default value; declare `{}` at the top level, or pass the value at each call.", p.name, f.name),
                ));
            }
        }
        walk_fn_mut(self, f)
    }
}

fn reject_local_defaults(item: &mut Item, source: SourceId, diags: &mut Vec<Diagnostic>) {
    walk_bodies_mut(&mut LocalDefaults { source, diags }, item)
}

/// Walks the body of every function, method, constant, test and property
/// `item` declares. Default values are not walked: each has its own hidden
/// function.
fn walk_bodies_mut(v: &mut impl VisitMut, item: &mut Item) {
    match &mut item.kind {
        ItemKind::Fn(f) => walk_block_mut(v, &mut f.body),
        ItemKind::Impl(i) => i.methods.iter_mut().for_each(|m| walk_block_mut(v, &mut m.body)),
        ItemKind::Trait(t) => t.methods.iter_mut().filter_map(|m| m.default_body.as_mut()).for_each(|b| walk_block_mut(v, b)),
        ItemKind::Let(l) => v.visit_expr(&mut l.value),
        ItemKind::Test(t) => walk_block_mut(v, &mut t.body),
        ItemKind::Prop(p) => walk_block_mut(v, &mut p.body),
        _ => {}
    }
}

fn qualify_row(r: &RowExpr, qual: &[String]) -> RowExpr {
    RowExpr {
        labels: r
            .labels
            .iter()
            .map(|l| {
                let mut name = l.name.clone();
                name.qual = home_path(qual, &name.qual);
                RowLabel { name, args: l.args.iter().map(|a| qualify_type(a, qual)).collect(), instance: l.instance.as_ref().map(|i| qualify_type(i, qual)), span: l.span }
            })
            .collect(),
        ..r.clone()
    }
}

/// `t` with every named type resolved where the [`HOME_QUAL`] `qual`
/// names (see [`home_path`]).
pub(super) fn qualify_type(t: &TypeExpr, qual: &[String]) -> TypeExpr {
    match t {
        TypeExpr::Named { path, args, span } => {
            let mut path = path.clone();
            path.qual = home_path(qual, &path.qual);
            TypeExpr::Named { path, args: args.iter().map(|a| qualify_type(a, qual)).collect(), span: *span }
        }
        TypeExpr::Tuple(ts, sp) => TypeExpr::Tuple(ts.iter().map(|a| qualify_type(a, qual)).collect(), *sp),
        TypeExpr::Fn { params, ret, row, span, is_total } => TypeExpr::Fn {
            params: params.iter().map(|a| qualify_type(a, qual)).collect(),
            ret: Box::new(qualify_type(ret, qual)),
            // v0.4-rc5 (Astra C): effect labels too (`() -> Int ! {Ask}`).
            row: row.as_ref().map(|r| qualify_row(r, qual)),
            span: *span,
            is_total: *is_total,
        },
        TypeExpr::Record { fields, rest, span } => TypeExpr::Record { fields: fields.iter().map(|(n, a)| (n.clone(), qualify_type(a, qual))).collect(), rest: rest.clone(), span: *span },
        TypeExpr::Var(..) | TypeExpr::Infer(_) | TypeExpr::Nat(..) => t.clone(),
    }
}

/// Types whose values `==` cannot compare (they hold a function, or are
/// opaque without an `Eq` of their own), for deciding which recorded
/// operation arguments `E::replay` checks. Each name resolves the way the
/// module that writes it sees it.
struct Incomparable<'r> {
    r: &'r Resolved,
    /// Types with a hand-written `impl Eq`.
    eq_impls: HashSet<TypeId>,
}

impl<'r> Incomparable<'r> {
    fn new(r: &'r Resolved) -> Incomparable<'r> {
        let mut eq_impls = HashSet::new();
        for (m, lm) in r.modules.iter().enumerate() {
            for it in &lm.ast.items {
                if let ItemKind::Impl(i) = &it.kind {
                    if let (true, TypeExpr::Named { path, .. }) = (i.trait_name.name == "Eq", &i.ty) {
                        if let Some(TypeRef::Type(t)) = r.lookup_type(m, path) {
                            eq_impls.insert(t);
                        }
                    }
                }
            }
        }
        Incomparable { r, eq_impls }
    }

    /// Can `==` in module `m` compare values of `t`, written there?
    fn comparable(&self, t: &TypeExpr, m: usize) -> bool {
        self.comparable_from(t, m, m, &mut HashSet::new())
    }

    /// `comparable` in module `viewer` of a `t` written in module `m`.
    /// `seen` holds the declarations already looked into.
    fn comparable_from(&self, t: &TypeExpr, m: usize, viewer: usize, seen: &mut HashSet<TypeRef>) -> bool {
        match t {
            TypeExpr::Fn { .. } | TypeExpr::Infer(_) => false,
            TypeExpr::Var(..) | TypeExpr::Nat(..) => true,
            TypeExpr::Named { path, args, .. } => {
                let own = match self.r.lookup_type(m, path) {
                    Some(k @ TypeRef::Type(id)) => {
                        let ti = self.r.ty(id);
                        let has_eq = ti.builtin.is_some() || ti.derives.iter().any(|d| d == "Eq") || self.eq_impls.contains(&id);
                        let mut fields = ti.ctors.iter().flat_map(|c| &self.r.ctor(*c).fields);
                        has_eq || ((!ti.opaque || ti.module == viewer) && (!seen.insert(k) || fields.all(|f| self.comparable_from(f, ti.module, viewer, seen))))
                    }
                    Some(k @ TypeRef::Alias(id)) => {
                        let ai = &self.r.aliases[id.index()];
                        !seen.insert(k) || self.comparable_from(&ai.ty, ai.module, viewer, seen)
                    }
                    None => true,
                };
                own && args.iter().all(|a| self.comparable_from(a, m, viewer, seen))
            }
            TypeExpr::Tuple(ts, _) => ts.iter().all(|a| self.comparable_from(a, m, viewer, seen)),
            TypeExpr::Record { fields, rest, .. } => rest.is_none() && fields.iter().all(|(_, a)| self.comparable_from(a, m, viewer, seen)),
        }
    }
}

/// The effects some module names `E::record` or `E::replay` of (the last
/// qualifier segment). Only those, and effects with laws, get transcript
/// functions: generating them for every effect would add handlers (and
/// masks) to programs that never record anything.
#[derive(Default)]
struct TranscriptRefs(HashSet<String>);

impl VisitMut for TranscriptRefs {
    fn visit_expr(&mut self, e: &mut Expr) {
        if let ExprKind::Var(p) = &e.kind {
            if (p.name == "record" || p.name == "replay") && !p.qual.is_empty() {
                self.0.insert(p.qual[p.qual.len() - 1].clone());
            }
        }
        walk_expr_mut(self, e)
    }
}

fn transcript_refs(modules: &mut [LoadedModule]) -> HashSet<String> {
    let mut v = TranscriptRefs::default();
    modules.iter_mut().flat_map(|lm| &mut lm.ast.items).for_each(|item| walk_bodies_mut(&mut v, item));
    v.0
}

pub(super) fn expand(modules: &mut [LoadedModule], diags: &mut Vec<Diagnostic>) -> Sugar {
    let mut s = Sugar { next: SUGAR_BASE, laws: Vec::new(), bindings: Vec::new() };
    for m in 0..modules.len() {
        let source = modules[m].source;
        let is_dep = modules[m].origin.is_dep;
        let items = std::mem::take(&mut modules[m].ast.items);
        // The law harness this module's own items need: everything for a
        // `test laws` binding, `$law::reject` for a trait law's guard.
        let binds = !is_dep && items.iter().any(|it| matches!(&it.kind, ItemKind::Test(t) if t.laws.is_some()));
        let guards = items.iter().any(|it| matches!(&it.kind, ItemKind::Trait(t) if t.laws.iter().any(|l| l.requires.is_some())));
        let harness_span = items.first().map(|it| it.span).unwrap_or_default();
        let mut out = Vec::with_capacity(items.len());
        let mut extra = Vec::new();
        let mut emitted_defaults: HashSet<String> = HashSet::new();
        for mut item in items {
            tensor_sugar(&mut item, &mut s.next, source, diags);
            reject_local_defaults(&mut item, source, diags);
            let mut keep = true;
            match &mut item.kind {
                ItemKind::Fn(f) => {
                    for p in &f.params {
                        if let Some(d) = &p.default {
                            let owner = format!("{}.{}", f.name, p.name);
                            if emitted_defaults.insert(owner.clone()) {
                                let mut b = B { next: &mut s.next, sp: d.span };
                                extra.push(default_fn(&mut b, f.vis, f.is_total, &owner, p.ty.as_ref(), d, &f.bounds));
                            }
                        }
                    }
                }
                ItemKind::Impl(i) => {
                    for f in &mut i.methods {
                        for p in &mut f.params {
                            if let Some(d) = p.default.take() {
                                diags.push(Diagnostic::error(
                                    "E_DEFAULT_PARAM_UNSUPPORTED",
                                    source,
                                    d.span,
                                    format!("An impl method cannot declare default values (calls go through the trait); put `{} = ...` on the trait's `fn {}` signature.", p.name, f.name),
                                ));
                            }
                        }
                    }
                }
                ItemKind::Trait(t) => {
                    for op in &t.methods {
                        let bound = Bound { trait_name: Path::simple(t.name.clone(), t.name_span), ty: TypeExpr::Var(t.param.clone(), t.name_span), assoc_eqs: Vec::new(), span: t.name_span };
                        for (k, d) in op.defaults.iter().enumerate() {
                            if let Some(d) = d {
                                let (pn, pt) = &op.params[k];
                                let owner = format!("{}.{}.{}", t.name, op.name, pn);
                                if emitted_defaults.insert(owner.clone()) {
                                    let mut b = B { next: &mut s.next, sp: d.span };
                                    extra.push(default_fn(&mut b, t.vis, op.is_total, &owner, Some(pt), d, std::slice::from_ref(&bound)));
                                }
                            }
                        }
                    }
                    unique_laws(&mut t.laws, "trait", &t.name, source, diags);
                    for l in &t.laws {
                        check_law_names(l, &t.methods.iter().map(|m| m.name.clone()).collect::<Vec<_>>(), source, diags);
                    }
                }
                ItemKind::Effect(e) => {
                    for op in &e.ops {
                        for (k, d) in op.defaults.iter().enumerate() {
                            if let Some(d) = d {
                                let (pn, pt) = &op.params[k];
                                let owner = format!("{}.{}.{}", e.name, op.name, pn);
                                if emitted_defaults.insert(owner.clone()) {
                                    let mut b = B { next: &mut s.next, sp: d.span };
                                    extra.push(default_fn(&mut b, e.vis, false, &owner, Some(pt), d, &[]));
                                }
                            }
                        }
                    }
                    unique_laws(&mut e.laws, "effect", &e.name, source, diags);
                    if !e.laws.is_empty() && e.is_cap {
                        diags.push(Diagnostic::error("E_LAW_BINDING", source, e.laws[0].span, format!("A `cap effect` cannot declare laws yet (`{}`): its operations need an explicit capability handle.", e.name)));
                    }
                }
                ItemKind::Struct(st) => {
                    for fd in &st.fields {
                        if let Some(d) = &fd.default {
                            let owner = format!("{}.{}", st.name, fd.name);
                            if emitted_defaults.insert(owner.clone()) {
                                let mut b = B { next: &mut s.next, sp: d.span };
                                extra.push(default_fn(&mut b, st.vis, false, &owner, Some(&fd.ty), d, &[]));
                            }
                        }
                    }
                }
                ItemKind::Test(t) => {
                    if let Some(binding) = t.laws.take() {
                        keep = false;
                        s.bindings.push((m, binding));
                    }
                }
                _ => {}
            }
            if keep {
                out.push(item);
            }
        }
        if binds {
            extra.extend(super::laws::harness_intrinsics(&mut B { next: &mut s.next, sp: harness_span }));
        } else if guards {
            extra.push(super::laws::reject_intrinsic(&mut B { next: &mut s.next, sp: harness_span }));
        }
        out.extend(extra);
        modules[m].ast.items = out;
    }
    s
}

/// A law's name is how a failure names it, how `--filter` replays it and how
/// `@unlawful` opts out of it: each law of one `trait` or `effect` needs its
/// own. A repeated one is reported and dropped.
fn unique_laws(laws: &mut Vec<LawDecl>, kind: &str, owner: &str, source: SourceId, diags: &mut Vec<Diagnostic>) {
    let mut seen = HashSet::new();
    laws.retain(|l| {
        let new = seen.insert(l.name.clone());
        if !new {
            diags.push(Diagnostic::error("E_DUPLICATE", source, l.name_span, format!("The {kind} `{owner}` already has a law named `{}`. A law's name identifies it in `ker test` and `@unlawful`; rename one.", l.name)));
        }
        new
    });
}

/// Warn-free sanity check: a law parameter must not shadow a method name it
/// is meant to call (a common slip that makes the law vacuous).
fn check_law_names(l: &LawDecl, methods: &[String], source: SourceId, diags: &mut Vec<Diagnostic>) {
    for p in &l.params {
        if methods.contains(&p.name) {
            diags.push(Diagnostic::error(
                "E_LAW_PARAM_SHADOWS",
                source,
                p.span,
                format!("The law parameter `{}` shadows the trait method of the same name inside `law {}`; rename the parameter.", p.name, l.name),
            ));
        }
    }
}

/// `fn $default:owner.param() -> T ! {} { default }`: a default value as a
/// hidden pure function, evaluated afresh at each call site that omits it.
fn default_fn(b: &mut B, vis: Visibility, is_total: bool, owner: &str, ty: Option<&TypeExpr>, default: &Expr, bounds: &[Bound]) -> Item {
    let mut vars = Vec::new();
    if let Some(t) = ty {
        type_vars(t, &mut vars);
    }
    let bounds: Vec<Bound> = bounds
        .iter()
        .filter(|bd| {
            let mut bv = Vec::new();
            type_vars(&bd.ty, &mut bv);
            !bv.is_empty() && bv.iter().all(|v| vars.contains(v))
        })
        .cloned()
        .collect();
    let value = b.fresh_expr(default.clone());
    let body = b.block(Vec::new(), value);
    let span = default.span;
    let mut item = b.fn_item(vis, &format!("{}{}", DEFAULT_PREFIX, owner), Vec::new(), ty.cloned(), empty_row(span), bounds, body, span);
    if let ItemKind::Fn(ref mut f) = item.kind {
        f.is_total = is_total;
    }
    item
}

/// Every user effect whose operations
/// can be recorded gets `E::record` and `E::replay`, with or without laws
/// (§4.3), when it has laws or the program names them (see
/// `transcript_refs`). Recording needs every operation to resume exactly
/// once from a recording clause, which only resolved kinds tell; naming the
/// helpers of any other effect is refused where they are named.
pub(super) fn derive_transcripts(r: &mut Resolved, s: &mut Sugar, diags: &mut Vec<Diagnostic>) {
    let recorded = transcript_refs(&mut r.modules);
    let mut derived = Vec::new();
    for ei in &r.effects {
        let Some(d) = ei.def else { continue };
        let ItemKind::Effect(e) = &r.item(d).kind else { continue };
        let named = !e.laws.is_empty() || recorded.contains(&e.name);
        if named && !r.modules[ei.module].is_std() && recordable(r, ei.id, e) {
            derived.push((ei.module, e.clone()));
        }
    }
    if derived.is_empty() {
        return;
    }
    let incomparable = Incomparable::new(r);
    let items: Vec<(usize, Vec<Item>)> = derived.iter().map(|(m, e)| (*m, transcript_items(&mut B { next: &mut s.next, sp: e.name_span }, e, &incomparable, *m))).collect();
    for (m, items) in items {
        super::build::add_items(r, m, items, diags);
    }
}

/// Can effect `id` (declared as `e`) be recorded: a plain `effect` with
/// operations a transcript can record and tell apart, and whose types the
/// derived `E::Call` / `E::Reply` can hold?
pub(super) fn recordable(r: &Resolved, id: EffectId, e: &EffectDecl) -> bool {
    !e.is_cap && !e.ops.is_empty() && r.unrecordable_op(id).is_none() && transcript_types_ok(e)
}

/// The derived `E::Call` / `E::Reply` types can hold every operation's
/// arguments and result: their types mention only the effect's own type
/// parameters (no per-operation type variables, no open rows).
fn transcript_types_ok(e: &EffectDecl) -> bool {
    fn closed(t: &TypeExpr, params: &[String]) -> bool {
        match t {
            TypeExpr::Var(v, _) => params.contains(v),
            TypeExpr::Infer(_) => false,
            TypeExpr::Nat(..) => true,
            TypeExpr::Named { args, .. } => args.iter().all(|a| closed(a, params)),
            TypeExpr::Tuple(ts, _) => ts.iter().all(|a| closed(a, params)),
            TypeExpr::Fn { params: ps, ret, row, .. } => row.as_ref().is_none_or(|r| r.rest.is_none()) && ps.iter().all(|a| closed(a, params)) && closed(ret, params),
            TypeExpr::Record { fields, rest, .. } => rest.is_none() && fields.iter().all(|(_, a)| closed(a, params)),
        }
    }
    e.ops.iter().all(|o| o.row.is_none() && o.params.iter().all(|(_, t)| closed(t, &e.params)) && closed(&o.ret, &e.params))
}

fn effect_label(b: &B, e: &EffectDecl, rest: Option<&str>) -> RowExpr {
    let label = RowLabel { name: b.path(&e.name), args: e.params.iter().map(|p| b.tvar(p)).collect(), instance: None, span: b.sp };
    RowExpr { labels: vec![label], rest: rest.map(|r| r.to_string()), span: b.sp }
}

/// `E::op`: an operation named through its effect, so a same-named
/// operation of another effect in scope cannot capture it.
fn op_path(b: &B, e: &EffectDecl, o: &OpSig) -> Path {
    Path { qual: vec![e.name.clone()], name: o.name.clone(), span: b.sp }
}

/// A call of a prelude function as the prelude itself sees it, immune to
/// user definitions of the same name.
pub(super) fn std_call(b: &mut B, name: &str, args: Vec<Expr>) -> Expr {
    let p = Path { qual: home_qual(&[super::STD_MODULE.to_string()]), name: name.into(), span: b.sp };
    let f = b.e(ExprKind::Var(p));
    b.call(f, args)
}

/// `E::Call`, `E::Reply`, `E::record`, `E::replay` (and its trap helper).
fn transcript_items(b: &mut B, e: &EffectDecl, incomparable: &Incomparable, module: usize) -> Vec<Item> {
    let sp = b.sp;
    let call_ty = format!("{}::Call", e.name);
    let reply_ty = format!("{}::Reply", e.name);
    let pvars: Vec<TypeExpr> = e.params.iter().map(|p| b.tvar(p)).collect();
    let mk_type = |name: &str, variants: Vec<Variant>| Item {
        kind: ItemKind::Type(TypeDecl { vis: e.vis, opaque: false, name: name.into(), name_span: sp, params: e.params.clone(), variants, derives: Vec::new(), invariants: Vec::new(), ext: None }),
        span: sp,
    };
    let call_variants = e
        .ops
        .iter()
        .map(|o| Variant { attrs: Vec::new(), name: format!("{}::{}", call_ty, camel(&o.name)), fields: VariantFields::Tuple(o.params.iter().map(|(_, t)| t.clone()).collect()), span: sp })
        .collect();
    let reply_variants = e.ops.iter().map(|o| Variant { attrs: Vec::new(), name: format!("{}::{}", reply_ty, camel(&o.name)), fields: VariantFields::Tuple(vec![o.ret.clone()]), span: sp }).collect();
    let entry_ty = TypeExpr::Tuple(vec![b.ty(&call_ty, pvars.clone()), b.ty(&reply_ty, pvars.clone())], sp);
    let trace_ty = b.ty("Array", vec![entry_ty]);
    let body_ty = TypeExpr::Fn { params: Vec::new(), ret: Box::new(b.tvar("$ra")), row: Some(effect_label(b, e, Some("$re"))), span: sp, is_total: false };

    // E::record
    let mut clauses = Vec::new();
    for o in &e.ops {
        let names: Vec<String> = (0..o.params.len()).map(|k| format!("$p{}", k)).collect();
        let pats: Vec<Pat> = names.iter().map(|n| b.pvar(n)).collect();
        let args: Vec<Expr> = names.iter().map(|n| b.var(n)).collect();
        let op = op_path(b, e, o);
        let op_ref = b.e(ExprKind::Var(op));
        let perform = b.call(op_ref, args);
        let rpat = b.pvar("$r");
        let s1 = b.let_(rpat, perform);
        let cargs: Vec<Expr> = names.iter().map(|n| b.var(n)).collect();
        let cname = format!("{}::{}", call_ty, camel(&o.name));
        let call_val = if cargs.is_empty() {
            b.ctor(&cname)
        } else {
            let c = b.ctor(&cname);
            b.call(c, cargs)
        };
        let rv = b.var("$r");
        let rc = b.ctor(&format!("{}::{}", reply_ty, camel(&o.name)));
        let reply_val = b.call(rc, vec![rv]);
        let pair = b.tuple(vec![call_val, reply_val]);
        let cur = b.var("$trace");
        let pushed = std_call(b, "push", vec![cur, pair]);
        let s2 = b.assign("$trace", None, pushed);
        let rv = b.var("$r");
        let res = b.e(ExprKind::Resume(vec![rv]));
        let blk = b.block(vec![s1, s2], res);
        let body = b.bexpr(blk);
        clauses.push(OpClause { op: op_path(b, e, o), params: pats, body, span: sp, resume_id: b.id(), state_id: b.id() });
    }
    let xpat = b.pvar("$x");
    let xv = b.var("$x");
    let tv = b.var("$trace");
    let ret = b.tuple(vec![xv, tv]);
    let init = b.e(ExprKind::Array(Vec::new()));
    let handler = Handler { state: Some((b.id(), "$trace".into(), init)), as_name: None, ret: Some((xpat, ret)), clauses, finally: None, span: sp };
    let bodyv = b.var("body");
    let run = b.call(bodyv, Vec::new());
    let handle = b.e(ExprKind::Handle(Box::new(run), Box::new(handler)));
    let rec_body = b.block(Vec::new(), handle);
    let p_body = b.param("body", body_ty.clone());
    let rec_ret = TypeExpr::Tuple(vec![b.tvar("$ra"), trace_ty.clone()], sp);
    let record = b.fn_item(e.vis, &format!("{}::record", e.name), vec![p_body], Some(rec_ret), effect_label(b, e, Some("$re")), Vec::new(), rec_body, sp);

    // E::replay: each operation must be the next recorded call, with equal
    // arguments where `==` can compare them, and the body must use the whole
    // transcript (Astra A15 / Fable F-M3); anything else traps.
    let mismatch_name = format!("{}::replay_mismatch", e.name);
    let mut clauses = Vec::new();
    let mut eq_vars: Vec<String> = Vec::new();
    for o in &e.ops {
        let names: Vec<String> = (0..o.params.len()).map(|k| format!("$p{}", k)).collect();
        let pats: Vec<Pat> = names.iter().map(|n| b.pvar(n)).collect();
        let tr = b.var("trace");
        let iv = b.var("$i");
        let at = b.e(ExprKind::Index(Box::new(tr), Box::new(iv)));
        let mut guard: Option<Expr> = None;
        let mut call_pats = Vec::new();
        for (k, (_, t)) in o.params.iter().enumerate() {
            if incomparable.comparable(t, module) {
                type_vars(t, &mut eq_vars);
                call_pats.push(b.pvar(&format!("$c{}", k)));
                let c = b.var(&format!("$c{}", k));
                let p = b.var(&names[k]);
                let eq = b.e(ExprKind::Binary(BinOp::Eq, Box::new(c), Box::new(p)));
                guard = Some(match guard.take() {
                    None => eq,
                    Some(g) => b.e(ExprKind::Binary(BinOp::And, Box::new(g), Box::new(eq))),
                });
            } else {
                call_pats.push(b.pwild());
            }
        }
        let cname = b.path(&format!("{}::{}", call_ty, camel(&o.name)));
        let call_pat = Pat { id: b.id(), kind: PatKind::Ctor(cname, call_pats), span: sp };
        let rp = b.pvar("$r");
        let reply_pat = Pat { id: b.id(), kind: PatKind::Ctor(b.path(&format!("{}::{}", reply_ty, camel(&o.name))), vec![rp]), span: sp };
        let pat = b.ptuple(vec![call_pat, reply_pat]);
        // { let $r = match trace[$i] { (Call::Op($c..), Reply::Op($r)) => if <args equal> { $r } else { mismatch }, _ => mismatch }; $i += 1; resume($r) }
        // One `resume`, directly in the clause (native code needs that).
        let rv = b.var("$r");
        let hit = match guard {
            None => rv,
            Some(g) => {
                let then = b.block(Vec::new(), rv);
                let f = b.e(ExprKind::Bool(false));
                let empty = b.e(ExprKind::Array(Vec::new()));
                let trap = b.callv(&mismatch_name, vec![f, empty]);
                let els = b.bexpr(Block { stmts: Vec::new(), tail: Some(Box::new(trap)), span: sp });
                b.e(ExprKind::If(Box::new(g), then, Some(Box::new(els))))
            }
        };
        let mut arms = vec![Arm { pat, guard: None, body: hit, span: sp }];
        if e.ops.len() > 1 {
            let w = b.pwild();
            let f = b.e(ExprKind::Bool(false));
            let empty = b.e(ExprKind::Array(Vec::new()));
            let trap = b.callv(&mismatch_name, vec![f, empty]);
            arms.push(Arm { pat: w, guard: None, body: trap, span: sp });
        }
        let answer = b.e(ExprKind::Match(Box::new(at), arms));
        let rp = b.pvar("$r");
        let s1 = b.let_(rp, answer);
        let one = b.e(ExprKind::Int(1));
        let bump = b.assign("$i", Some(AssignOp::Add), one);
        let rv = b.var("$r");
        let res = b.e(ExprKind::Resume(vec![rv]));
        let blk = b.block(vec![s1, bump], res);
        let body = b.bexpr(blk);
        clauses.push(OpClause { op: op_path(b, e, o), params: pats, body, span: sp, resume_id: b.id(), state_id: b.id() });
    }
    // return($x) => ($x, $i), then: every recorded entry was replayed.
    let zero = b.e(ExprKind::Int(0));
    let xpat = b.pvar("$x");
    let xv = b.var("$x");
    let iv = b.var("$i");
    let ret = b.tuple(vec![xv, iv]);
    let handler = Handler { state: Some((b.id(), "$i".into(), zero)), as_name: None, ret: Some((xpat, ret)), clauses, finally: None, span: sp };
    let bodyv = b.var("body");
    let run = b.call(bodyv, Vec::new());
    let handle = b.e(ExprKind::Handle(Box::new(run), Box::new(handler)));
    let vp = b.pvar("$v");
    let np = b.pvar("$n");
    let pair = b.ptuple(vec![vp, np]);
    let s1 = b.let_(pair, handle);
    let nv = b.var("$n");
    let tv = b.var("trace");
    let len = std_call(b, "len", vec![tv]);
    let all_used = b.e(ExprKind::Binary(BinOp::Eq, Box::new(nv), Box::new(len)));
    let vv = b.var("$v");
    let then = b.block(Vec::new(), vv);
    let f = b.e(ExprKind::Bool(false));
    let empty = b.e(ExprKind::Array(Vec::new()));
    let trap = b.callv(&mismatch_name, vec![f, empty]);
    let els = b.bexpr(Block { stmts: Vec::new(), tail: Some(Box::new(trap)), span: sp });
    let check = b.e(ExprKind::If(Box::new(all_used), then, Some(Box::new(els))));
    let rep_body = b.block(vec![s1], check);
    let p_trace = b.param("trace", trace_ty);
    let p_body = b.param("body", body_ty);
    let rest_row = RowExpr { labels: Vec::new(), rest: Some("$re".into()), span: sp };
    let eq_bounds: Vec<Bound> = eq_vars.iter().map(|v| Bound { trait_name: b.path("Eq"), ty: b.tvar(v), assoc_eqs: Vec::new(), span: sp }).collect();
    let replay = b.fn_item(e.vis, &format!("{}::replay", e.name), vec![p_trace, p_body], Some(b.tvar("$ra")), rest_row, eq_bounds, rep_body, sp);

    // E::replay_mismatch(replay_follows_the_recorded_transcript: Bool,
    // none: Array[$z]) -> $z: the replayed body left the transcript (another
    // operation or other arguments than recorded, or unused entries). The
    // assertion names the problem; the empty array traps regardless.
    let flag = "replay_follows_the_recorded_transcript";
    let fv = b.var(flag);
    let assert = b.e(ExprKind::Assert(Box::new(fv)));
    let s_assert = Stmt::Expr(assert);
    let nv = b.var("none");
    let z = b.e(ExprKind::Int(0));
    let idx = b.e(ExprKind::Index(Box::new(nv), Box::new(z)));
    let mm_body = b.block(vec![s_assert], idx);
    let p_flag = b.param(flag, b.ty("Bool", Vec::new()));
    let p_none = b.param("none", b.ty("Array", vec![b.tvar("$z")]));
    let mismatch = b.fn_item(e.vis, &mismatch_name, vec![p_flag, p_none], Some(b.tvar("$z")), empty_row(sp), Vec::new(), mm_body, sp);

    vec![mk_type(&call_ty, call_variants), mk_type(&reply_ty, reply_variants), record, replay, mismatch]
}

// ---------------------------------------------------------------------------
// Phase 2: call rewriting after resolution

enum Callee {
    Sig(ParamSig, String),
    /// A closure, local `fn`, constructor, builtin or method-style call:
    /// parameter names are not part of its type.
    Indirect(&'static str),
    /// A dot-call `x.f(...)`: its callee depends on the receiver's type, so
    /// type inference matches its arguments ([`match_args`]).
    Dot,
    /// Unresolved (already reported).
    Unknown,
}

/// The hidden functions computing defaults, by module and owner
/// (`f.x`, `Trait.method.x`, `Effect.op.x`, `Struct.field`).
type DefaultHelpers<'r> = HashMap<(usize, &'r str), DefId>;

fn default_helpers(r: &Resolved) -> DefaultHelpers<'_> {
    r.defs.iter().filter(|d| d.kind == DefKind::Fn && d.name.starts_with(DEFAULT_PREFIX)).map(|d| ((d.module, &d.name[DEFAULT_PREFIX.len()..]), d.id)).collect()
}

/// The parameter list of every function, trait method and effect operation
/// that has parameters, with the hidden functions computing their defaults.
fn param_sigs(r: &Resolved, hidden: &DefaultHelpers) -> HashMap<ValueRef, ParamSig> {
    let lookup = |m: usize, owner: String| hidden.get(&(m, owner.as_str())).copied();
    let mut sigs = HashMap::new();
    for d in &r.defs {
        if d.kind != DefKind::Fn {
            continue;
        }
        if let Some(f) = r.fn_decl(d.id) {
            let sig = f.params.iter().map(|p| (p.name.clone(), p.default.as_ref().and_then(|_| lookup(d.module, format!("{}.{}", f.name, p.name))))).collect();
            sigs.insert(ValueRef::Def(d.id), sig);
        }
    }
    for tr in &r.traits {
        for (k, op) in tr.methods.iter().enumerate() {
            let sig = op
                .params
                .iter()
                .enumerate()
                .map(|(j, (n, _))| (n.clone(), if op.defaults.get(j).is_some_and(|d| d.is_some()) { lookup(tr.module, format!("{}.{}.{}", tr.name, op.name, n)) } else { None }))
                .collect();
            sigs.insert(ValueRef::Method(tr.id, k as u32), sig);
        }
    }
    for op in &r.ops {
        let eff = r.effect(op.effect);
        let sig = op
            .sig
            .params
            .iter()
            .enumerate()
            .map(|(j, (n, _))| (n.clone(), if op.sig.defaults.get(j).is_some_and(|d| d.is_some()) { lookup(eff.module, format!("{}.{}.{}", eff.name, op.name, n)) } else { None }))
            .collect();
        sigs.insert(ValueRef::Op(op.id), sig);
    }
    sigs
}

/// A callee a dot-call `x.name(...)` may select, when it has defaults.
struct DotCandidate {
    sig: ParamSig,
    /// The receiver fills the first parameter (a function or trait method,
    /// not an effect operation).
    receiver: bool,
}

/// By name, every function, trait method and effect operation with a
/// default: what a dot-call of that name may select.
fn dot_candidates(r: &Resolved) -> HashMap<String, Vec<DotCandidate>> {
    let mut out: HashMap<String, Vec<DotCandidate>> = HashMap::new();
    for (v, sig) in &r.param_sigs {
        if sig.iter().all(|(_, h)| h.is_none()) {
            continue;
        }
        let (name, receiver) = match *v {
            ValueRef::Def(d) => (r.fn_decl(d).map_or_else(|| r.def(d).name.clone(), |f| f.name.clone()), true),
            ValueRef::Method(tr, k) => (r.trait_(tr).methods[k as usize].name.clone(), true),
            ValueRef::Op(o) => (r.ops[o.index()].name.clone(), false),
            _ => continue,
        };
        out.entry(name).or_default().push(DotCandidate { sig: sig.clone(), receiver });
    }
    out
}

/// Each struct with a defaulted field: its fields and their default helpers.
fn struct_sigs(r: &Resolved, hidden: &DefaultHelpers) -> HashMap<CtorId, ParamSig> {
    let mut out = HashMap::new();
    for c in &r.ctors {
        let ti = r.ty(c.type_id);
        if !ti.is_struct {
            continue;
        }
        let Some(def) = ti.def else { continue };
        let ItemKind::Struct(st) = &r.item(def).kind else { continue };
        if st.fields.iter().all(|f| f.default.is_none()) {
            continue;
        }
        let sig = st.fields.iter().map(|f| (f.name.clone(), f.default.as_ref().and_then(|_| hidden.get(&(ti.module, format!("{}.{}", st.name, f.name).as_str())).copied()))).collect();
        out.insert(c.id, sig);
    }
    out
}

/// Where a call's parameter gets its value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Slot {
    /// A value from outside the argument list (the receiver, the piped value).
    Lead,
    /// The argument at this index.
    Arg(usize),
    /// Omitted: the hidden function computing its default.
    Default(DefId),
    /// Omitted without a default, or not reached after an argument error.
    Missing,
}

/// How a call's arguments fill its callee's parameters: named arguments by
/// name, the others by position.
pub(crate) struct ArgMatch {
    /// Per parameter, except a `with` continuation (always the last).
    pub slots: Vec<Slot>,
    /// Positional arguments past the last parameter: the type checker
    /// reports the arity.
    pub overflow: Vec<usize>,
    /// An argument error was reported; no slot is a `Default`.
    pub failed: bool,
}

/// Match `args` to the parameters `sig` of `fname`. The first `lead.len()`
/// parameters are filled from outside the argument list, each by the value
/// its entry names ("the receiver", "the piped value"); with `cont`, the
/// last parameter takes the `with` continuation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn match_args(fname: &str, sig: &ParamSig, lead: &[&str], cont: bool, args: &[&Expr], span: Span, source: SourceId, diags: &mut Vec<Diagnostic>) -> ArgMatch {
    let n = sig.len();
    let cont = cont && n > 0;
    let limit = if cont { n - 1 } else { n };
    let mut err = |code: &str, sp: Span, msg: String| diags.push(Diagnostic::error(code, source, sp, msg));
    let mut slots: Vec<Slot> = (0..limit).map(|k| if k < lead.len() { Slot::Lead } else { Slot::Missing }).collect();
    let mut overflow = Vec::new();
    let mut pos = lead.len();
    let mut seen_named = false;
    let mut failed = false;
    for (i, a) in args.iter().enumerate() {
        match &a.kind {
            ExprKind::NamedArg { name, name_span, .. } => {
                seen_named = true;
                match sig.iter().position(|p| p.0 == *name) {
                    Some(k) if k >= limit || slots[k] != Slot::Missing => {
                        let how = match lead.get(k) {
                            Some(what) => format!(" ({what} fills it)"),
                            None if k >= limit => " (the `with` continuation fills it)".into(),
                            None => String::new(),
                        };
                        err("E_ARG_DUPLICATE", a.span, format!("The argument `{}` of `{}` is given more than once{}.", name, fname, how));
                        failed = true;
                    }
                    Some(k) => slots[k] = Slot::Arg(i),
                    None => {
                        let names = sig.iter().map(|p| format!("`{}`", p.0)).collect::<Vec<_>>().join(", ");
                        err("E_ARG_UNKNOWN", *name_span, format!("`{}` has no parameter named `{}`; its parameters are {}.", fname, name, names));
                        failed = true;
                    }
                }
            }
            _ => {
                if seen_named {
                    err("E_ARG_POS_AFTER_NAMED", a.span, "A positional argument cannot follow a named one; put positional arguments first (`f(1, 2, scale: 5)`).".into());
                    failed = true;
                }
                if pos < limit && !failed {
                    slots[pos] = Slot::Arg(i);
                } else {
                    overflow.push(i);
                }
                pos += 1;
            }
        }
    }
    if !failed && overflow.is_empty() {
        let missing: Vec<String> = (0..limit).filter(|&k| slots[k] == Slot::Missing && sig[k].1.is_none()).map(|k| format!("`{}`", sig[k].0)).collect();
        if missing.is_empty() {
            for (k, slot) in slots.iter_mut().enumerate() {
                if let (Slot::Missing, Some(d)) = (*slot, sig[k].1) {
                    *slot = Slot::Default(d);
                }
            }
        } else {
            err("E_ARG_MISSING", span, format!("This call of `{}` is missing the required argument{} {}.", fname, if missing.len() > 1 { "s" } else { "" }, missing.join(", ")));
            failed = true;
        }
    }
    ArgMatch { slots, overflow, failed }
}

/// Whether a call of `sig` needs [`match_args`]: it names an argument, or
/// gives fewer than the parameters (`given` counts the lead values) when
/// some have defaults. Otherwise it is an ordinary positional call.
pub(crate) fn needs_match(sig: &ParamSig, given: usize, cont: bool, args: &[&Expr]) -> bool {
    let limit = sig.len().saturating_sub(cont as usize);
    args.iter().any(|a| matches!(a.kind, ExprKind::NamedArg { .. })) || (given < limit && sig.iter().any(|p| p.1.is_some()))
}

struct Rewriter<'a> {
    sigs: &'a HashMap<ValueRef, ParamSig>,
    dot_defaults: &'a HashMap<String, Vec<DotCandidate>>,
    structs: &'a HashMap<CtorId, ParamSig>,
    defs: &'a [DefInfo],
    res: &'a mut HashMap<NodeId, Res>,
    binders: &'a mut HashMap<NodeId, String>,
    struct_ctor: &'a HashMap<NodeId, CtorId>,
    next: &'a mut u32,
    edges: &'a mut BTreeSet<DefId>,
    /// Default helpers of every dot-call candidate: edges that only order
    /// inference.
    order: &'a mut BTreeSet<DefId>,
    diags: &'a mut Vec<Diagnostic>,
    source: SourceId,
    /// Call expressions that are the target of a `with` statement (their
    /// continuation becomes the last argument).
    with_calls: HashSet<NodeId>,
    /// v0.4-rc3 (Astra H7): the `let`s that keep a `with` call's reordered
    /// arguments in source order, by call; hoisted in front of the `with`
    /// statement afterwards (the call itself keeps its call form).
    with_lets: HashMap<NodeId, Vec<Stmt>>,
}

fn is_simple(e: &Expr) -> bool {
    matches!(
        e.kind,
        ExprKind::Int(_) | ExprKind::BigInt(_) | ExprKind::Float(_) | ExprKind::Str(_) | ExprKind::Bool(_) | ExprKind::Unit | ExprKind::Var(_) | ExprKind::Ctor(_) | ExprKind::Lambda(..)
    )
}

fn strip_labels(args: &mut [Expr]) {
    for a in args.iter_mut() {
        if let ExprKind::NamedArg { value, .. } = &mut a.kind {
            let v = std::mem::replace(&mut **value, Expr { id: NodeId(0), kind: ExprKind::Unit, span: a.span });
            *a = v;
        }
    }
}

impl Rewriter<'_> {
    fn id(&mut self) -> NodeId {
        let id = NodeId(*self.next);
        *self.next += 1;
        id
    }

    fn classify(&self, f: &Expr) -> Callee {
        match &f.kind {
            ExprKind::Var(_) | ExprKind::Ctor(_) => match self.res.get(&f.id) {
                Some(Res::Value(v @ ValueRef::Def(d))) => match self.sigs.get(v) {
                    Some(sig) => Callee::Sig(sig.clone(), self.defs[d.index()].name.clone()),
                    None => Callee::Indirect("a constant holding a function"),
                },
                Some(Res::Value(v @ (ValueRef::Method(..) | ValueRef::Op(_)))) => match self.sigs.get(v) {
                    Some(sig) => Callee::Sig(sig.clone(), path_text(f)),
                    None => Callee::Unknown,
                },
                Some(Res::Value(ValueRef::Ctor(_))) => Callee::Indirect("a constructor (its fields are positional; use a struct literal for named fields)"),
                Some(Res::Value(ValueRef::Builtin(_))) => Callee::Indirect("a built-in function"),
                Some(Res::Local(_)) => Callee::Indirect("a local function value"),
                None => Callee::Unknown,
            },
            ExprKind::Field(..) if f.as_method().is_some() => Callee::Dot,
            ExprKind::Field(..) => Callee::Indirect("a field holding a function"),
            _ => Callee::Indirect("a computed function value"),
        }
    }

    /// A dot-call may run the defaults of any callee its name can select
    /// ([`dot_candidates`]): inference sees those of each candidate whose
    /// arguments it names or omits first.
    fn dot_default_edges(&mut self, f: &Expr, args: &[Expr], lead: usize, cont: bool) {
        let Some((_, name, _)) = f.as_method() else { return };
        let refs: Vec<&Expr> = args.iter().collect();
        for c in self.dot_defaults.get(name).into_iter().flatten() {
            if needs_match(&c.sig, lead + usize::from(c.receiver) + refs.len(), cont, &refs) {
                self.order.extend(c.sig.iter().filter_map(|(_, h)| *h));
            }
        }
    }

    /// A call of the hidden function computing a default value.
    fn default_call(&mut self, d: DefId, span: Span) -> Expr {
        let fid = self.id();
        self.res.insert(fid, Res::Value(ValueRef::Def(d)));
        self.edges.insert(d);
        let f = Expr { id: fid, kind: ExprKind::Var(Path::simple(self.defs[d.index()].name.clone(), span)), span };
        Expr { id: self.id(), kind: ExprKind::Call(Box::new(f), Vec::new()), span }
    }

    /// Put `args` into positional form for a callee. The `lead` parameters
    /// are already filled from outside the argument list (the piped value).
    /// Returns `let` statements that keep a reordered argument list's
    /// source evaluation order, when needed.
    fn rewrite_call(&mut self, f: &Expr, args: &mut Vec<Expr>, lead: &[&str], call_id: NodeId, piped: bool, span: Span) -> Vec<Stmt> {
        // A direct `with f(a)` gets its continuation as the last argument;
        // `with (x |> f(a))` makes the whole call first, then passes the
        // continuation to its result, so `f` gets every default it omits.
        let cont = !piped && self.with_calls.contains(&call_id);
        let (sig, fname) = match self.classify(f) {
            Callee::Sig(s, n) => (s, n),
            Callee::Dot => {
                self.dot_default_edges(f, args, lead.len(), cont);
                return Vec::new();
            }
            Callee::Unknown => {
                strip_labels(args);
                return Vec::new();
            }
            Callee::Indirect(what) => {
                if let Some(a) = args.iter().find(|a| matches!(a.kind, ExprKind::NamedArg { .. })) {
                    let msg = format!("Named arguments need a direct call of a declared function, but this calls {}, whose parameter names are not part of its type. Pass the arguments by position.", what);
                    self.diags.push(Diagnostic::error("E_ARG_NAMED_INDIRECT", self.source, a.span, msg));
                    // Without its labels the call would say which field gets which value.
                    if matches!(f.kind, ExprKind::Ctor(_)) {
                        return Vec::new();
                    }
                }
                strip_labels(args);
                return Vec::new();
            }
        };
        let m = {
            let refs: Vec<&Expr> = args.iter().collect();
            if !needs_match(&sig, lead.len() + refs.len(), cont, &refs) {
                return Vec::new();
            }
            match_args(&fname, &sig, lead, cont, &refs, span, self.source, self.diags)
        };
        let mut given: Vec<Option<Expr>> = std::mem::take(args)
            .into_iter()
            .map(|a| match a.kind {
                ExprKind::NamedArg { value, .. } => Some(*value),
                _ => Some(a),
            })
            .collect();
        let mut slots: Vec<Option<Expr>> = m
            .slots
            .iter()
            .map(|s| match *s {
                Slot::Arg(i) => given[i].take(),
                Slot::Default(d) => Some(self.default_call(d, span)),
                Slot::Lead | Slot::Missing => None,
            })
            .collect();
        if m.failed {
            self.error_fill(args, slots, lead.len(), span);
            return Vec::new();
        }
        // Reordered named arguments keep their source evaluation order: bind
        // each explicit argument to a fresh local first (unless all are
        // trivially pure). The caller binds the piped value before these.
        // A `with` call keeps its call form: its `let`s go in
        // front of the `with` statement (`with_lets`).
        let mut order: Vec<(usize, usize)> = m.slots.iter().enumerate().filter_map(|(k, s)| if let Slot::Arg(i) = s { Some((*i, k)) } else { None }).collect();
        order.sort_unstable();
        let order: Vec<usize> = order.into_iter().map(|(_, k)| k).collect();
        let sorted = order.windows(2).all(|w| w[0] < w[1]);
        let mut lets = Vec::new();
        if !sorted && order.iter().any(|k| !slots[*k].as_ref().is_some_and(is_simple)) {
            for (j, k) in order.iter().enumerate() {
                if slots[*k].as_ref().is_some_and(|v| matches!(v.kind, ExprKind::Placeholder)) {
                    continue;
                }
                let value = slots[*k].take().unwrap();
                let (stmt, var) = self.bind_local(&format!("$arg{}", j), value);
                lets.push(stmt);
                slots[*k] = Some(var);
            }
        }
        args.extend(slots.into_iter().skip(lead.len()).flatten());
        args.extend(m.overflow.iter().filter_map(|&i| given[i].take()));
        lets
    }

    /// `let <name> = value` with a fresh binder, and a use of it.
    fn bind_local(&mut self, name: &str, value: Expr) -> (Stmt, Expr) {
        let pid = self.id();
        self.binders.insert(pid, name.to_string());
        let vspan = value.span;
        let stmt = Stmt::Let { pat: Pat { id: pid, kind: PatKind::Var(name.to_string()), span: vspan }, ty: None, value, span: vspan };
        let vid = self.id();
        self.res.insert(vid, Res::Local(LocalId(pid)));
        (stmt, Expr { id: vid, kind: ExprKind::Var(Path::simple(name.to_string(), vspan)), span: vspan })
    }

    /// Bind `slot` (the piped value) first unless it is a
    /// constant, so it still evaluates (and, for a `var`, is read) before
    /// the arguments: an argument that assigns the `var` must not change
    /// it (Astra H7).
    fn bind_lead(&mut self, slot: &mut Expr, name: &str, lets: &mut Vec<Stmt>) {
        if is_simple(slot) && !matches!(slot.kind, ExprKind::Var(_)) {
            return;
        }
        let span = slot.span;
        let value = std::mem::replace(slot, Expr { id: NodeId(0), kind: ExprKind::Unit, span });
        let (stmt, var) = self.bind_local(name, value);
        *slot = var;
        lets.insert(0, stmt);
    }

    /// After an argument error, give the call exactly the callee's arity so the
    /// type checker does not report a second (arity) error: each empty slot
    /// gets an unresolved placeholder, which checks as the error type.
    fn error_fill(&mut self, args: &mut Vec<Expr>, slots: Vec<Option<Expr>>, lead: usize, span: Span) {
        for slot in slots.into_iter().skip(lead) {
            let e = match slot {
                Some(e) => e,
                None => Expr { id: self.id(), kind: ExprKind::Var(Path::simple("$error".to_string(), span)), span },
            };
            args.push(e);
        }
    }

    fn fill_struct(&mut self, e: &mut Expr) {
        let Some(c) = self.struct_ctor.get(&e.id).copied() else { return };
        let Some(sig) = self.structs.get(&c).cloned() else { return };
        let span = e.span;
        if let ExprKind::StructLit { base: None, fields, .. } = &mut e.kind {
            for (name, d) in sig {
                if let Some(d) = d {
                    if !fields.iter().any(|f| f.name == name) {
                        let value = self.default_call(d, span);
                        fields.push(FieldInit { name, name_span: span, value, punned: false });
                    }
                }
            }
        }
    }
}

/// Puts the `let`s of each `with` call's reordered arguments in front of
/// its `with` statement (see `Rewriter::with_lets`).
struct HoistWith<'a> {
    lets: &'a mut HashMap<NodeId, Vec<Stmt>>,
}

impl HoistWith<'_> {
    fn block(&mut self, b: &mut Block) {
        let mut out = Vec::with_capacity(b.stmts.len());
        for mut st in std::mem::take(&mut b.stmts) {
            self.visit_stmt(&mut st);
            if let Stmt::With { expr, .. } = &st {
                let key = match &expr.kind {
                    ExprKind::Binary(BinOp::Pipe, _, rhs) => rhs.id,
                    _ => expr.id,
                };
                if let Some(ls) = self.lets.remove(&key) {
                    // v0.4-rc4b (Astra H4): an argument's initializer may
                    // itself hold a reordered `with` (in a block or lambda
                    // passed as that argument); hoist its lets first, or
                    // they are lost with the inner call's effects.
                    for mut l in ls {
                        self.visit_stmt(&mut l);
                        out.push(l);
                    }
                }
            }
            out.push(st);
        }
        b.stmts = out;
        if let Some(t) = &mut b.tail {
            self.visit_expr(t);
        }
    }
}

impl VisitMut for HoistWith<'_> {
    fn visit_expr(&mut self, e: &mut Expr) {
        match &mut e.kind {
            ExprKind::Lambda(_, b) | ExprKind::Block(b) => self.block(b),
            ExprKind::If(c, t, els) => {
                self.visit_expr(c);
                self.block(t);
                if let Some(x) = els {
                    self.visit_expr(x);
                }
            }
            ExprKind::For { iter, body, .. } => {
                self.visit_expr(iter);
                self.block(body);
            }
            ExprKind::While { cond, body } => {
                self.visit_expr(cond);
                self.block(body);
            }
            _ => walk_expr_mut(self, e),
        }
    }

    fn visit_fn(&mut self, f: &mut FnDecl) {
        for c in &mut f.contracts {
            self.visit_expr(&mut c.expr);
        }
        self.block(&mut f.body);
    }
}

fn path_text(f: &Expr) -> String {
    match &f.kind {
        ExprKind::Var(p) | ExprKind::Ctor(p) => p.to_text(),
        _ => "this function".into(),
    }
}

impl VisitMut for Rewriter<'_> {
    fn visit_stmt(&mut self, s: &mut Stmt) {
        if let Stmt::With { expr, .. } = s {
            let target = match &expr.kind {
                ExprKind::Binary(BinOp::Pipe, _, rhs) => rhs.id,
                _ => expr.id,
            };
            self.with_calls.insert(target);
        }
        walk_stmt_mut(self, s)
    }

    fn visit_expr(&mut self, e: &mut Expr) {
        if let ExprKind::Binary(BinOp::Pipe, lhs, rhs) = &mut e.kind {
            if let ExprKind::Call(f, args) = &mut rhs.kind {
                self.visit_expr(lhs);
                self.visit_expr(f);
                args.iter_mut().for_each(|a| self.visit_expr(a));
                let lead: &[&str] = if args.iter().any(|a| matches!(a.kind, ExprKind::Placeholder)) { &[] } else { &["the piped value"] };
                let (cid, span) = (rhs.id, rhs.span);
                let mut lets = self.rewrite_call(f, args, lead, cid, true, span);
                if !lets.is_empty() {
                    // The piped value first, then the explicit arguments in
                    // source order, around the whole pipe.
                    self.bind_lead(lhs, "$pipe", &mut lets);
                    if self.with_calls.contains(&cid) {
                        self.with_lets.insert(cid, lets);
                        return;
                    }
                    let inner = std::mem::replace(e, Expr { id: NodeId(0), kind: ExprKind::Unit, span });
                    let id = self.id();
                    *e = Expr { id, kind: ExprKind::Block(Block { stmts: lets, tail: Some(Box::new(inner)), span }), span };
                }
                return;
            }
        }
        walk_expr_mut(self, e);
        match &mut e.kind {
            ExprKind::Call(f, args) => {
                let (cid, span) = (e.id, e.span);
                let lets = self.rewrite_call(f, args, &[], cid, false, span);
                if !lets.is_empty() && self.with_calls.contains(&cid) {
                    self.with_lets.insert(cid, lets);
                } else if !lets.is_empty() {
                    let inner = std::mem::replace(e, Expr { id: NodeId(0), kind: ExprKind::Unit, span });
                    let id = self.id();
                    *e = Expr { id, kind: ExprKind::Block(Block { stmts: lets, tail: Some(Box::new(inner)), span }), span };
                }
            }
            ExprKind::StructLit { .. } => self.fill_struct(e),
            _ => {}
        }
    }
}

/// Rewrite every direct call and struct literal of every definition body into
/// positional, complete form, and add the dependency edges to the hidden
/// default functions. Dot-calls (`x.f(...)`) keep their arguments: their
/// callee depends on the receiver's type, so type inference matches them.
pub(super) fn rewrite_calls(r: &mut Resolved, s: &mut Sugar, diags: &mut Vec<Diagnostic>) {
    let hidden = default_helpers(r);
    let structs = struct_sigs(r, &hidden);
    r.param_sigs = param_sigs(r, &hidden);
    let dot_defaults = dot_candidates(r);
    let jobs: Vec<(DefId, DefKind, usize, usize, Option<usize>)> = r.defs.iter().map(|d| (d.id, d.kind, d.module, d.item, d.method)).collect();
    let mut new_edges: Vec<(DefId, BTreeSet<DefId>, BTreeSet<DefId>)> = Vec::new();
    for (d, kind, m, idx, method) in jobs {
        let source = r.modules[m].source;
        let (mut edges, mut order) = (BTreeSet::new(), BTreeSet::new());
        let Resolved { modules, res, binders, struct_ctor, param_sigs, defs, .. } = &mut *r;
        let mut rw = Rewriter { sigs: param_sigs, dot_defaults: &dot_defaults, structs: &structs, defs, res, binders, struct_ctor, next: &mut s.next, edges: &mut edges, order: &mut order, diags, source, with_calls: HashSet::new(), with_lets: HashMap::new() };
        let item = &mut modules[m].ast.items[idx];
        match (&mut item.kind, kind) {
            (ItemKind::Fn(f), DefKind::Fn) => walk_fn_mut(&mut rw, f),
            (ItemKind::Impl(i), DefKind::ImplMethod) => {
                if let Some(f) = method.and_then(|k| i.methods.get_mut(k)) {
                    walk_fn_mut(&mut rw, f);
                }
            }
            (ItemKind::Let(l), _) => rw.visit_expr(&mut l.value),
            (ItemKind::Test(t), _) => walk_block_mut(&mut rw, &mut t.body),
            (ItemKind::Prop(p), _) => walk_block_mut(&mut rw, &mut p.body),
            (ItemKind::Type(t), _) => t.invariants.iter_mut().for_each(|i| rw.visit_expr(&mut i.expr)),
            (ItemKind::Struct(st), _) => st.invariants.iter_mut().for_each(|i| rw.visit_expr(&mut i.expr)),
            (ItemKind::Trait(t), _) => t.methods.iter_mut().filter_map(|m| m.default_body.as_mut()).for_each(|b| walk_block_mut(&mut rw, b)),
            _ => {}
        }
        if !rw.with_lets.is_empty() {
            let mut lets = std::mem::take(&mut rw.with_lets);
            let mut h = HoistWith { lets: &mut lets };
            match (&mut item.kind, kind) {
                (ItemKind::Fn(f), DefKind::Fn) => h.visit_fn(f),
                (ItemKind::Impl(i), DefKind::ImplMethod) => {
                    if let Some(f) = method.and_then(|k| i.methods.get_mut(k)) {
                        h.visit_fn(f);
                    }
                }
                (ItemKind::Let(l), _) => h.visit_expr(&mut l.value),
                (ItemKind::Test(t), _) => h.block(&mut t.body),
                (ItemKind::Prop(p), _) => h.block(&mut p.body),
                (ItemKind::Type(t), _) => t.invariants.iter_mut().for_each(|i| h.visit_expr(&mut i.expr)),
                (ItemKind::Struct(st), _) => st.invariants.iter_mut().for_each(|i| h.visit_expr(&mut i.expr)),
                (ItemKind::Trait(t), _) => t.methods.iter_mut().filter_map(|m| m.default_body.as_mut()).for_each(|b| h.block(b)),
                _ => {}
            }
        }
        if !edges.is_empty() || !order.is_empty() {
            new_edges.push((d, edges, order));
        }
    }
    let mut calls: Vec<BTreeSet<DefId>> = r.graph.calls.iter().map(|e| e.iter().copied().collect()).collect();
    for (d, es, order) in new_edges {
        let (c, o) = (&mut calls[d.index()], &mut r.order_edges[d.index()]);
        c.retain(|x| !o.contains(x));
        c.extend(es);
        o.extend(order);
        o.retain(|x| !c.contains(x));
        c.extend(o.iter().copied());
    }
    r.graph = DepGraph::with_owned(calls, owned_defaults(r));
    r.next_node_id = s.next;
    r.laws = std::mem::take(&mut s.laws);
}

/// The `$default:<owner>.<param>` helpers each definition owns (see
/// [`Resolved::owned_defaults`]); a trait owns every method's.
/// Call-graph analyses (`ker audit`, `trust.ker`, hashing) see them as
/// dependencies of their owner; only a call that omits the argument runs one.
fn owned_defaults(r: &Resolved) -> Vec<BTreeSet<DefId>> {
    use super::CallableId;
    r.defs
        .iter()
        .map(|d| match (d.kind, d.trait_id) {
            (DefKind::Trait, Some(tr)) => (0..r.trait_(tr).methods.len() as u32).flat_map(|i| r.owned_defaults(CallableId::Default(tr, i))).collect(),
            _ => r.owned_defaults(CallableId::Def(d.id)).into_iter().collect(),
        })
        .collect()
}

// ---------------------------------------------------------------------------
// v0.8 tensor sugar

/// `std::tensor::name` as the prelude sees it (immune to user shadowing).
fn tensor_path(name: &str, sp: Span) -> Path {
    let mut qual = home_qual(&[super::STD_MODULE.to_string()]);
    qual.push(HOME_SEP.to_string());
    qual.push("tensor".to_string());
    Path { qual, name: name.into(), span: sp }
}

/// v0.8: `[i, j => e]` becomes `tensor::__comp2(fn(i, j) { e })`, `sum(for l => e)`
/// `tensor::__sum_for1(fn(l) { e })` (strict, no intermediate tensor),
/// `reduce_sum(for l => e)` `tensor::__reduce_sum_for1(...)` and `a @ b`
/// `tensor::matmul(a, b)`. A generator anywhere else is an error.
struct TensorSugar<'a> {
    next: &'a mut u32,
    source: SourceId,
    diags: &'a mut Vec<Diagnostic>,
}

impl TensorSugar<'_> {
    fn id(&mut self) -> NodeId {
        let id = NodeId(*self.next);
        *self.next += 1;
        id
    }

    fn lambda(&mut self, binders: Vec<Pat>, body: Expr) -> Expr {
        let sp = body.span;
        let params = binders
            .into_iter()
            .map(|p| {
                let name = match &p.kind {
                    PatKind::Var(n) => n.clone(),
                    _ => "_".to_string(),
                };
                Param { id: p.id, name, ty: None, span: p.span, pat: None, default: None, out: false }
            })
            .collect();
        let blk = Block { stmts: Vec::new(), tail: Some(Box::new(body)), span: sp };
        Expr { id: self.id(), kind: ExprKind::Lambda(params, blk), span: sp }
    }

    fn call(&mut self, name: &str, args: Vec<Expr>, sp: Span) -> ExprKind {
        let f = Expr { id: self.id(), kind: ExprKind::Var(tensor_path(name, sp)), span: sp };
        ExprKind::Call(Box::new(f), args)
    }
}

impl VisitMut for TensorSugar<'_> {
    fn visit_expr(&mut self, e: &mut Expr) {
        let sp = e.span;
        let kind = std::mem::replace(&mut e.kind, ExprKind::Tuple(Vec::new()));
        e.kind = match kind {
            ExprKind::Call(f, mut args)
                if args.len() == 1
                    && matches!(&f.kind, ExprKind::Var(p) if p.qual.is_empty() && (p.name == "sum" || p.name == "reduce_sum"))
                    && matches!(&args[0].kind, ExprKind::Comprehension { generator: true, .. }) =>
            {
                let strict = matches!(&f.kind, ExprKind::Var(p) if p.name == "sum");
                let ExprKind::Comprehension { binders, body, .. } = std::mem::replace(&mut args[0].kind, ExprKind::Tuple(Vec::new())) else { unreachable!() };
                let n = binders.len();
                let lam = self.lambda(binders, *body);
                let name = if strict { format!("__sum_for{}", n) } else { format!("__reduce_sum_for{}", n) };
                self.call(&name, vec![lam], sp)
            }
            ExprKind::Comprehension { binders, body, generator: false } => {
                let n = binders.len();
                let lam = self.lambda(binders, *body);
                self.call(&format!("__comp{}", n), vec![lam], sp)
            }
            ExprKind::Comprehension { generator: true, .. } => {
                self.diags.push(Diagnostic::error(
                    "E_UNSUPPORTED",
                    self.source,
                    sp,
                    "A generator `for i => e` is only allowed as the argument of `sum` (strict, left to right) or `reduce_sum` (fast); build a tensor with `[i => e]`.",
                ));
                ExprKind::Tuple(Vec::new())
            }
            ExprKind::Binary(BinOp::MatMul, a, b) => self.call("matmul", vec![*a, *b], sp),
            other => other,
        };
        walk_expr_mut(self, e);
    }
}

/// Apply [`TensorSugar`] to every body in `item`.
fn tensor_sugar(item: &mut Item, next: &mut u32, source: SourceId, diags: &mut Vec<Diagnostic>) {
    let mut v = TensorSugar { next, source, diags };
    match &mut item.kind {
        ItemKind::Fn(f) => {
            f.params.iter_mut().filter_map(|p| p.default.as_mut()).for_each(|d| v.visit_expr(d));
            v.visit_fn(f);
        }
        ItemKind::Impl(i) => i.methods.iter_mut().for_each(|f| v.visit_fn(f)),
        ItemKind::Let(l) => v.visit_expr(&mut l.value),
        ItemKind::Test(t) => walk_block_mut(&mut v, &mut t.body),
        ItemKind::Prop(p) => {
            p.params.iter_mut().filter_map(|x| x.default.as_mut()).for_each(|d| v.visit_expr(d));
            walk_block_mut(&mut v, &mut p.body);
        }
        // Trait/effect default methods, field and
        // parameter defaults, laws and invariants are bodies too.
        ItemKind::Trait(t) => {
            for m in &mut t.methods {
                if let Some(b) = &mut m.default_body {
                    walk_block_mut(&mut v, b);
                }
                m.defaults.iter_mut().flatten().for_each(|d| v.visit_expr(d));
            }
            t.laws.iter_mut().for_each(|l| tensor_sugar_law(&mut v, l));
        }
        ItemKind::Effect(e) => {
            for op in &mut e.ops {
                if let Some(b) = &mut op.default_body {
                    walk_block_mut(&mut v, b);
                }
                op.defaults.iter_mut().flatten().for_each(|d| v.visit_expr(d));
            }
            e.laws.iter_mut().for_each(|l| tensor_sugar_law(&mut v, l));
        }
        ItemKind::Type(t) => t.invariants.iter_mut().for_each(|i| v.visit_expr(&mut i.expr)),
        ItemKind::Struct(s) => {
            s.fields.iter_mut().filter_map(|f| f.default.as_mut()).for_each(|d| v.visit_expr(d));
            s.invariants.iter_mut().for_each(|i| v.visit_expr(&mut i.expr));
        }
        _ => {}
    }
}

fn tensor_sugar_law(v: &mut TensorSugar, l: &mut LawDecl) {
    l.params.iter_mut().filter_map(|x| x.default.as_mut()).for_each(|d| v.visit_expr(d));
    if let Some(g) = &mut l.requires {
        v.visit_expr(g);
    }
    walk_block_mut(v, &mut l.body);
    if let Some(rhs) = &mut l.rhs {
        walk_block_mut(v, rhs);
    }
}
