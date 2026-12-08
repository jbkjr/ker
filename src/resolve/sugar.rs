//! v0.4 desugaring around name resolution: named and default arguments,
//! struct field defaults, and executable laws (L1).
//!
//! * Before items are collected, [`expand`] turns each default value into a
//!   hidden pure function (`$default:step.delta`), each trait law into one
//!   property per concrete `impl`, and each `test laws E[T] for h` binding
//!   into one property per effect law. Effects with laws also get derived
//!   transcript helpers: `E::Call` / `E::Reply` (one constructor per
//!   operation), `E::record(body)` (forwards each operation outward and
//!   returns the `(Call, Reply)` transcript) and `E::replay(trace, body)`
//!   (answers each operation from a transcript).
//! * After bodies are resolved, [`rewrite_calls`] puts every call into
//!   positional form (named arguments placed, omitted defaults filled with
//!   calls of the hidden functions) and completes struct literals, so later
//!   passes and both backends only ever see ordinary calls.

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::ast::*;
use crate::diag::Diagnostic;
use crate::fmt::type_to_string;
use crate::ids::*;
use crate::span::{SourceId, Span};

use super::model::*;

/// First id handed to synthesized nodes: above the parser's ids, below the
/// walker's synthetic binders.
const SUGAR_BASE: u32 = 0x3000_0000;

/// Prefix of the hidden function that computes a default value.
pub const DEFAULT_PREFIX: &str = "$default:";

/// State carried from [`expand`] to [`rewrite_calls`].
pub(super) struct Sugar {
    next: u32,
    pub laws: Vec<LawRecord>,
}

/// Is `name` a compiler-synthesized definition (hidden default or derived
/// effect helper) rather than one the user wrote?
pub fn is_synthetic_name(name: &str) -> bool {
    name.starts_with('$') || name.contains("::")
}

// ---------------------------------------------------------------------------
// Tree building

struct B<'a> {
    next: &'a mut u32,
    sp: Span,
}

impl B<'_> {
    fn id(&mut self) -> NodeId {
        let id = NodeId(*self.next);
        *self.next += 1;
        id
    }

    fn e(&mut self, kind: ExprKind) -> Expr {
        Expr { id: self.id(), kind, span: self.sp }
    }

    fn path(&self, name: &str) -> Path {
        Path::simple(name, self.sp)
    }

    fn var(&mut self, name: &str) -> Expr {
        let p = self.path(name);
        self.e(ExprKind::Var(p))
    }

    fn ctor(&mut self, name: &str) -> Expr {
        let p = self.path(name);
        self.e(ExprKind::Ctor(p))
    }

    fn call(&mut self, f: Expr, args: Vec<Expr>) -> Expr {
        self.e(ExprKind::Call(Box::new(f), args))
    }

    fn callv(&mut self, name: &str, args: Vec<Expr>) -> Expr {
        let f = self.var(name);
        self.call(f, args)
    }

    fn block(&self, stmts: Vec<Stmt>, tail: Expr) -> Block {
        Block { stmts, tail: Some(Box::new(tail)), span: self.sp }
    }

    fn bexpr(&mut self, b: Block) -> Expr {
        self.e(ExprKind::Block(b))
    }

    fn thunk(&mut self, body: Block) -> Expr {
        self.e(ExprKind::Lambda(Vec::new(), body))
    }

    fn tuple(&mut self, xs: Vec<Expr>) -> Expr {
        self.e(ExprKind::Tuple(xs))
    }

    fn pvar(&mut self, name: &str) -> Pat {
        Pat { id: self.id(), kind: PatKind::Var(name.into()), span: self.sp }
    }

    fn pwild(&mut self) -> Pat {
        Pat { id: self.id(), kind: PatKind::Wild, span: self.sp }
    }

    fn ptuple(&mut self, ps: Vec<Pat>) -> Pat {
        Pat { id: self.id(), kind: PatKind::Tuple(ps), span: self.sp }
    }

    fn let_(&mut self, pat: Pat, value: Expr) -> Stmt {
        Stmt::Let { pat, ty: None, value, span: self.sp }
    }

    fn var_stmt(&mut self, name: &str, value: Expr) -> Stmt {
        Stmt::Var { id: self.id(), name: name.into(), name_span: self.sp, ty: None, value, span: self.sp }
    }

    fn assign(&mut self, name: &str, op: Option<AssignOp>, value: Expr) -> Stmt {
        let target = Place { id: self.id(), name: name.into(), name_span: self.sp, segs: Vec::new(), span: self.sp };
        Stmt::Assign { target, op, value, span: self.sp }
    }

    fn param(&mut self, name: &str, ty: TypeExpr) -> Param {
        Param { id: self.id(), name: name.into(), ty: Some(ty), span: self.sp, pat: None, default: None }
    }

    fn ty(&self, name: &str, args: Vec<TypeExpr>) -> TypeExpr {
        TypeExpr::Named { path: self.path(name), args, span: self.sp }
    }

    fn tvar(&self, name: &str) -> TypeExpr {
        TypeExpr::Var(name.into(), self.sp)
    }

    fn fresh_expr(&mut self, mut e: Expr) -> Expr {
        FreshIds { next: self.next }.visit_expr(&mut e);
        e
    }

    fn fresh_block(&mut self, mut b: Block) -> Block {
        walk_block_mut(&mut FreshIds { next: self.next }, &mut b);
        b
    }

    fn fresh_param(&mut self, mut p: Param) -> Param {
        walk_param_mut(&mut FreshIds { next: self.next }, &mut p);
        p
    }

    /// A function item (pure unless `row` says otherwise).
    #[allow(clippy::too_many_arguments)]
    fn fn_item(&mut self, vis: Visibility, name: &str, params: Vec<Param>, ret: Option<TypeExpr>, row: RowExpr, bounds: Vec<Bound>, body: Block, span: Span) -> Item {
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
            ret,
            row: Some(row),
            bounds,
            contracts: Vec::new(),
            body,
            span,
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
        TypeExpr::Fn { params, ret, .. } => {
            params.iter().for_each(|a| type_vars(a, out));
            type_vars(ret, out);
        }
        TypeExpr::Record { fields, .. } => fields.iter().for_each(|(_, a)| type_vars(a, out)),
        TypeExpr::Infer(_) => {}
    }
}

fn has_type_vars(t: &TypeExpr) -> bool {
    let mut v = Vec::new();
    type_vars(t, &mut v);
    !v.is_empty()
}

/// `t` with each type variable in `map` replaced.
fn subst(t: &TypeExpr, map: &[(String, TypeExpr)]) -> TypeExpr {
    match t {
        TypeExpr::Var(v, _) => map.iter().find(|(n, _)| n == v).map(|(_, r)| r.clone()).unwrap_or_else(|| t.clone()),
        TypeExpr::Named { path, args, span } => TypeExpr::Named { path: path.clone(), args: args.iter().map(|a| subst(a, map)).collect(), span: *span },
        TypeExpr::Tuple(ts, sp) => TypeExpr::Tuple(ts.iter().map(|a| subst(a, map)).collect(), *sp),
        TypeExpr::Fn { params, ret, row, span, is_total } => TypeExpr::Fn {
            params: params.iter().map(|a| subst(a, map)).collect(),
            ret: Box::new(subst(ret, map)),
            row: row.clone(),
            span: *span,
            is_total: *is_total,
        },
        TypeExpr::Record { fields, rest, span } => TypeExpr::Record { fields: fields.iter().map(|(n, a)| (n.clone(), subst(a, map))).collect(), rest: rest.clone(), span: *span },
        TypeExpr::Infer(_) => t.clone(),
    }
}

/// `read_file` → `ReadFile`.
fn camel(op: &str) -> String {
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
    let mut v = LocalDefaults { source, diags };
    match &mut item.kind {
        ItemKind::Fn(f) => walk_block_mut(&mut v, &mut f.body),
        ItemKind::Impl(i) => i.methods.iter_mut().for_each(|m| walk_block_mut(&mut v, &mut m.body)),
        ItemKind::Trait(t) => t.methods.iter_mut().filter_map(|m| m.default_body.as_mut()).for_each(|b| walk_block_mut(&mut v, b)),
        ItemKind::Let(l) => v.visit_expr(&mut l.value),
        ItemKind::Test(t) => walk_block_mut(&mut v, &mut t.body),
        ItemKind::Prop(p) => walk_block_mut(&mut v, &mut p.body),
        _ => {}
    }
}

/// A trait or effect declaration, by module.
#[derive(Clone)]
struct Decl<T> {
    module: usize,
    decl: T,
}

fn find_decl<'d, T>(decls: &'d [Decl<T>], m: usize, name: &str, name_of: impl Fn(&T) -> &str) -> Option<&'d Decl<T>> {
    decls.iter().find(|d| d.module == m && name_of(&d.decl) == name).or_else(|| {
        let mut it = decls.iter().filter(|d| name_of(&d.decl) == name);
        let first = it.next();
        if it.next().is_some() {
            None
        } else {
            first
        }
    })
}

pub(super) fn expand(modules: &mut [LoadedModule], diags: &mut Vec<Diagnostic>) -> Sugar {
    let mut s = Sugar { next: SUGAR_BASE, laws: Vec::new() };
    let mut traits = Vec::new();
    let mut effects = Vec::new();
    for (m, lm) in modules.iter().enumerate() {
        for it in &lm.ast.items {
            match &it.kind {
                ItemKind::Trait(t) => traits.push(Decl { module: m, decl: t.clone() }),
                ItemKind::Effect(e) => effects.push(Decl { module: m, decl: e.clone() }),
                _ => {}
            }
        }
    }
    for m in 0..modules.len() {
        let source = modules[m].source;
        let fns: HashMap<String, FnDecl> = modules[m]
            .ast
            .items
            .iter()
            .filter_map(|it| match &it.kind {
                ItemKind::Fn(f) => Some((f.name.clone(), f.clone())),
                _ => None,
            })
            .collect();
        let items = std::mem::take(&mut modules[m].ast.items);
        let mut out = Vec::with_capacity(items.len());
        let mut extra = Vec::new();
        for mut item in items {
            reject_local_defaults(&mut item, source, diags);
            let span = item.span;
            let mut keep = true;
            match &mut item.kind {
                ItemKind::Fn(f) => {
                    for p in &f.params {
                        if let Some(d) = &p.default {
                            let mut b = B { next: &mut s.next, sp: d.span };
                            extra.push(default_fn(&mut b, f.vis, &format!("{}.{}", f.name, p.name), p.ty.as_ref(), d, &f.bounds));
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
                    let i = i.clone();
                    expand_trait_laws(&mut s, &traits, m, source, &i, span, &mut extra, diags);
                }
                ItemKind::Trait(t) => {
                    for op in &t.methods {
                        let bound = Bound { trait_name: Path::simple(t.name.clone(), t.name_span), ty: TypeExpr::Var(t.param.clone(), t.name_span), assoc_eqs: Vec::new(), span: t.name_span };
                        for (k, d) in op.defaults.iter().enumerate() {
                            if let Some(d) = d {
                                let (pn, pt) = &op.params[k];
                                let mut b = B { next: &mut s.next, sp: d.span };
                                extra.push(default_fn(&mut b, t.vis, &format!("{}.{}.{}", t.name, op.name, pn), Some(pt), d, std::slice::from_ref(&bound)));
                            }
                        }
                    }
                    for l in &t.laws {
                        check_law_names(l, &t.methods.iter().map(|m| m.name.clone()).collect::<Vec<_>>(), source, diags);
                    }
                }
                ItemKind::Effect(e) => {
                    for op in &e.ops {
                        for (k, d) in op.defaults.iter().enumerate() {
                            if let Some(d) = d {
                                let (pn, pt) = &op.params[k];
                                let mut b = B { next: &mut s.next, sp: d.span };
                                extra.push(default_fn(&mut b, e.vis, &format!("{}.{}.{}", e.name, op.name, pn), Some(pt), d, &[]));
                            }
                        }
                    }
                    if !e.laws.is_empty() {
                        if e.is_cap {
                            diags.push(Diagnostic::error("E_LAW_BINDING", source, e.laws[0].span, format!("A `cap effect` cannot declare laws yet (`{}`): its operations need an explicit capability handle.", e.name)));
                        } else if transcript_ok(e) {
                            let e = e.clone();
                            let mut b = B { next: &mut s.next, sp: e.name_span };
                            extra.extend(transcript_items(&mut b, &e));
                        }
                    }
                }
                ItemKind::Struct(st) => {
                    for fd in &st.fields {
                        if let Some(d) = &fd.default {
                            let mut b = B { next: &mut s.next, sp: d.span };
                            extra.push(default_fn(&mut b, st.vis, &format!("{}.{}", st.name, fd.name), Some(&fd.ty), d, &[]));
                        }
                    }
                }
                ItemKind::Test(t) => {
                    if let Some(binding) = t.laws.clone() {
                        keep = false;
                        expand_effect_binding(&mut s, &effects, &fns, m, source, &binding, &mut extra, diags);
                    }
                }
                _ => {}
            }
            if keep {
                out.push(item);
            }
        }
        out.extend(extra);
        modules[m].ast.items = out;
    }
    // An effect law no `test laws` binding checks is reported as unchecked.
    for ed in &effects {
        let e = &ed.decl;
        if s.laws.iter().any(|l| l.kind == "effect" && l.owner == e.name) {
            continue;
        }
        for law in &e.laws {
            let source = modules[ed.module].source;
            s.laws.push(LawRecord { kind: "effect", owner: e.name.clone(), instance: String::new(), law: law.name.clone(), status: LawStatus::Unchecked, module: ed.module, source, span: law.span, test_name: None });
        }
    }
    s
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
fn default_fn(b: &mut B, vis: Visibility, owner: &str, ty: Option<&TypeExpr>, default: &Expr, bounds: &[Bound]) -> Item {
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
    b.fn_item(vis, &format!("{}{}", DEFAULT_PREFIX, owner), Vec::new(), ty.cloned(), empty_row(span), bounds, body, span)
}

/// The body of a `Bool` law with its guard: `if not (guard) { true } else { body }`.
fn guarded(b: &mut B, requires: Option<&Expr>, body: Expr) -> Expr {
    match requires {
        None => body,
        Some(r) => {
            let r = b.fresh_expr(r.clone());
            let not = b.e(ExprKind::Unary(UnOp::Not, Box::new(r)));
            let t = b.e(ExprKind::Bool(true));
            let then = b.block(Vec::new(), t);
            let els = b.bexpr(Block { stmts: Vec::new(), tail: Some(Box::new(body)), span: b.sp });
            b.e(ExprKind::If(Box::new(not), then, Some(Box::new(els))))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn expand_trait_laws(s: &mut Sugar, traits: &[Decl<TraitDecl>], m: usize, source: SourceId, i: &ImplDecl, span: Span, extra: &mut Vec<Item>, diags: &mut Vec<Diagnostic>) {
    let tr = find_decl(traits, m, &i.trait_name.name, |t| t.name.as_str());
    let instance = type_to_string(&i.ty);
    let owner = i.trait_name.name.clone();
    let laws: &[LawDecl] = tr.map(|t| t.decl.laws.as_slice()).unwrap_or(&[]);
    for u in &i.unlawful {
        if let Some((n, sp)) = &u.law {
            if !laws.iter().any(|l| &l.name == n) {
                let known: Vec<&str> = laws.iter().map(|l| l.name.as_str()).collect();
                let hint = if known.is_empty() { format!("`{}` declares no laws", owner) } else { format!("its laws are {}", known.iter().map(|k| format!("`{}`", k)).collect::<Vec<_>>().join(", ")) };
                diags.push(Diagnostic::error("E_UNKNOWN_LAW", source, *sp, format!("`@unlawful` names the law `{}`, but {}.", n, hint)));
            }
        }
    }
    let record = |law: &str, status: LawStatus, test_name: Option<String>| LawRecord {
        kind: "trait",
        owner: owner.clone(),
        instance: instance.clone(),
        law: law.to_string(),
        status,
        module: m,
        source,
        span,
        test_name,
    };
    if laws.is_empty() {
        if let Some(u) = i.unlawful.iter().find(|u| u.law.is_none()) {
            s.laws.push(record("*", LawStatus::Unlawful(u.reason.clone()), None));
        }
        return;
    }
    let Some(tr) = tr else { return };
    let same_module = tr.module == m;
    for law in laws {
        if let Some(u) = i.unlawful.iter().find(|u| u.law.as_ref().map(|(n, _)| n == &law.name).unwrap_or(true)) {
            s.laws.push(record(&law.name, LawStatus::Unlawful(u.reason.clone()), None));
            continue;
        }
        if has_type_vars(&i.ty) {
            // Generated inputs need a concrete type; a generic impl's laws are
            // checked through its concrete instances' own impls, if any.
            s.laws.push(record(&law.name, LawStatus::Unchecked, None));
            continue;
        }
        let name = format!("law {}[{}]::{}", owner, instance, law.name);
        let map = vec![(tr.decl.param.clone(), i.ty.clone())];
        let mut b = B { next: &mut s.next, sp: law.span };
        let params: Vec<Param> = law
            .params
            .iter()
            .map(|p| {
                let mut p = b.fresh_param(p.clone());
                p.ty = p.ty.map(|t| subst(&t, &map));
                p
            })
            .collect();
        let lhs = b.fresh_block(law.body.clone());
        let core = match &law.rhs {
            Some(rhs) => {
                let rhs = b.fresh_block(rhs.clone());
                let l = b.bexpr(lhs);
                let r = b.bexpr(rhs);
                b.e(ExprKind::Binary(BinOp::Eq, Box::new(l), Box::new(r)))
            }
            None => b.bexpr(lhs),
        };
        let body_expr = guarded(&mut b, law.requires.as_ref(), core);
        let body = b.block(Vec::new(), body_expr);
        let meta = LawMeta { owner: owner.clone(), instance: instance.clone(), law: law.name.clone(), is_effect: false, equivalence: law.rhs.is_some() };
        let item_span = if same_module { law.span } else { span };
        extra.push(Item { kind: ItemKind::Prop(PropDecl { name: name.clone(), params, body, law: Some(meta) }), span: item_span });
        s.laws.push(record(&law.name, LawStatus::Tested, Some(name)));
    }
}

/// Transcripts need every operation to resume exactly once from a
/// recording clause: call-like and `ctl` operations qualify.
fn transcript_ok(e: &EffectDecl) -> bool {
    !e.ops.is_empty() && e.ops.iter().all(|o| matches!(o.op_mod(), OpMod::Plain | OpMod::Ctl))
}

fn effect_label(b: &B, e: &EffectDecl, rest: Option<&str>) -> RowExpr {
    let label = RowLabel { name: b.path(&e.name), args: e.params.iter().map(|p| b.tvar(p)).collect(), instance: None, span: b.sp };
    RowExpr { labels: vec![label], rest: rest.map(|r| r.to_string()), span: b.sp }
}

/// `E::Call`, `E::Reply`, `E::record`, `E::replay` (and its trap helper).
fn transcript_items(b: &mut B, e: &EffectDecl) -> Vec<Item> {
    let sp = b.sp;
    let call_ty = format!("{}::Call", e.name);
    let reply_ty = format!("{}::Reply", e.name);
    let pvars: Vec<TypeExpr> = e.params.iter().map(|p| b.tvar(p)).collect();
    let mk_type = |name: &str, variants: Vec<Variant>| Item {
        kind: ItemKind::Type(TypeDecl { vis: e.vis, opaque: false, name: name.into(), name_span: sp, params: e.params.clone(), variants, derives: Vec::new(), invariants: Vec::new() }),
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
        let perform = b.callv(&o.name, args);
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
        let pushed = b.callv("push", vec![cur, pair]);
        let s2 = b.assign("$trace", None, pushed);
        let rv = b.var("$r");
        let res = b.e(ExprKind::Resume(vec![rv]));
        let blk = b.block(vec![s1, s2], res);
        let body = b.bexpr(blk);
        clauses.push(OpClause { op: b.path(&o.name), params: pats, body, span: sp, resume_id: b.id(), state_id: b.id() });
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

    // E::replay
    let mismatch_name = format!("{}::replay_mismatch", e.name);
    let mut clauses = Vec::new();
    for o in &e.ops {
        let names: Vec<String> = (0..o.params.len()).map(|k| format!("$p{}", k)).collect();
        let pats: Vec<Pat> = names.iter().map(|n| b.pvar(n)).collect();
        let tr = b.var("trace");
        let iv = b.var("$i");
        let at = b.e(ExprKind::Index(Box::new(tr), Box::new(iv)));
        let w = b.pwild();
        let rp = b.pvar("$r");
        let reply_pat = Pat { id: b.id(), kind: PatKind::Ctor(b.path(&format!("{}::{}", reply_ty, camel(&o.name))), vec![rp]), span: sp };
        let pat = b.ptuple(vec![w, reply_pat]);
        let one = b.e(ExprKind::Int(1));
        let bump = b.assign("$i", Some(AssignOp::Add), one);
        let rv = b.var("$r");
        let res = b.e(ExprKind::Resume(vec![rv]));
        let hit_blk = b.block(vec![bump], res);
        let hit = b.bexpr(hit_blk);
        let mut arms = vec![Arm { pat, guard: None, body: hit, span: sp }];
        if e.ops.len() > 1 {
            let w = b.pwild();
            let empty = b.e(ExprKind::Array(Vec::new()));
            let trap = b.callv(&mismatch_name, vec![empty]);
            let res = b.e(ExprKind::Resume(vec![trap]));
            arms.push(Arm { pat: w, guard: None, body: res, span: sp });
        }
        let body = b.e(ExprKind::Match(Box::new(at), arms));
        clauses.push(OpClause { op: b.path(&o.name), params: pats, body, span: sp, resume_id: b.id(), state_id: b.id() });
    }
    let zero = b.e(ExprKind::Int(0));
    let handler = Handler { state: Some((b.id(), "$i".into(), zero)), as_name: None, ret: None, clauses, finally: None, span: sp };
    let bodyv = b.var("body");
    let run = b.call(bodyv, Vec::new());
    let handle = b.e(ExprKind::Handle(Box::new(run), Box::new(handler)));
    let rep_body = b.block(Vec::new(), handle);
    let p_trace = b.param("trace", trace_ty);
    let p_body = b.param("body", body_ty);
    let rest_row = RowExpr { labels: Vec::new(), rest: Some("$re".into()), span: sp };
    let replay = b.fn_item(e.vis, &format!("{}::replay", e.name), vec![p_trace, p_body], Some(b.tvar("$ra")), rest_row, Vec::new(), rep_body, sp);

    // E::replay_mismatch(none: Array[$z]) -> $z: the transcript does not
    // answer this operation (traps on the empty array).
    let nv = b.var("none");
    let z = b.e(ExprKind::Int(0));
    let idx = b.e(ExprKind::Index(Box::new(nv), Box::new(z)));
    let mm_body = b.block(Vec::new(), idx);
    let p_none = b.param("none", b.ty("Array", vec![b.tvar("$z")]));
    let mismatch = b.fn_item(e.vis, &mismatch_name, vec![p_none], Some(b.tvar("$z")), empty_row(sp), Vec::new(), mm_body, sp);

    vec![mk_type(&call_ty, call_variants), mk_type(&reply_ty, reply_variants), record, replay, mismatch]
}

/// `run(handler_args..., fn() { let ($r, $t) = E::record(fn() { side }); $trace = $t; $r })`
/// with the transcript stored into the `var` named `trace_var` (and, for a
/// `Bool` law, the law's verdict into `ok_var`).
fn observe(b: &mut B, e: &EffectDecl, handler: &str, hargs: &[String], side: Block, trace_var: &str, ok_var: Option<&str>) -> Expr {
    let inner = b.thunk(side);
    let rec = b.callv(&format!("{}::record", e.name), vec![inner]);
    let rp = b.pvar("$r");
    let tp = b.pvar("$t");
    let pat = b.ptuple(vec![rp, tp]);
    let s1 = b.let_(pat, rec);
    let tv = b.var("$t");
    let s2 = b.assign(trace_var, None, tv);
    let mut stmts = vec![s1, s2];
    if let Some(ok) = ok_var {
        let rv = b.var("$r");
        stmts.push(b.assign(ok, None, rv));
    }
    let rv = b.var("$r");
    let blk = b.block(stmts, rv);
    let thunk = b.thunk(blk);
    let mut args: Vec<Expr> = hargs.iter().map(|h| b.var(h)).collect();
    args.push(thunk);
    let run = b.callv(handler, args);
    capture_output(b, run)
}

/// The side's outer trace (what it wrote to `Stdout` and `Stderr`) becomes
/// part of its observation, so two sides that print differently are not
/// equivalent: `run` yields `$x`, this yields `($x, stdout, stderr)` where
/// each stream is an array of `(op, text)` writes.
fn capture_output(b: &mut B, run: Expr) -> Expr {
    // handle run state $out = [] { println($s) => { $out = push($out, ("println", $s)); resume(()) }, ... return($x) => ($x, $out) }
    let out = record_stream(b, run, &["println", "print"], "$out", |b| b.pvar("$x"), |b| vec![b.var("$x")]);
    // handle <that> state $err = [] { eprintln(..) ..., return(($x, $out)) => ($x, $out, $err) }
    record_stream(
        b,
        out,
        &["eprintln", "eprint"],
        "$err",
        |b| {
            let x = b.pvar("$x");
            let o = b.pvar("$out");
            b.ptuple(vec![x, o])
        },
        |b| vec![b.var("$x"), b.var("$out")],
    )
}

/// `handle run state <state> = [] { op($s) => { <state> = push(<state>, ("op", $s)); resume(()) }, return(<pat>) => (<parts>..., <state>) }`.
fn record_stream(b: &mut B, run: Expr, ops: &[&str], state: &str, ret_pat: impl Fn(&mut B) -> Pat, ret_parts: impl Fn(&mut B) -> Vec<Expr>) -> Expr {
    let mut clauses = Vec::new();
    for op in ops {
        let sp = b.pvar("$s");
        let cur = b.var(state);
        let tag = b.e(ExprKind::Str((*op).into()));
        let sv = b.var("$s");
        let entry = b.tuple(vec![tag, sv]);
        let pushed = b.callv("push", vec![cur, entry]);
        let s1 = b.assign(state, None, pushed);
        let unit = b.e(ExprKind::Unit);
        let res = b.e(ExprKind::Resume(vec![unit]));
        let blk = b.block(vec![s1], res);
        let body = b.bexpr(blk);
        clauses.push(OpClause { op: b.path(op), params: vec![sp], body, span: b.sp, resume_id: b.id(), state_id: b.id() });
    }
    let pat = ret_pat(b);
    let mut parts = ret_parts(b);
    parts.push(b.var(state));
    let ret = b.tuple(parts);
    let init = b.e(ExprKind::Array(Vec::new()));
    let handler = Handler { state: Some((b.id(), state.into(), init)), as_name: None, ret: Some((pat, ret)), clauses, finally: None, span: b.sp };
    b.e(ExprKind::Handle(Box::new(run), Box::new(handler)))
}

#[allow(clippy::too_many_arguments)]
fn expand_effect_binding(
    s: &mut Sugar,
    effects: &[Decl<EffectDecl>],
    fns: &HashMap<String, FnDecl>,
    m: usize,
    source: SourceId,
    bd: &LawBinding,
    extra: &mut Vec<Item>,
    diags: &mut Vec<Diagnostic>,
) {
    let err = |diags: &mut Vec<Diagnostic>, msg: String| diags.push(Diagnostic::error("E_LAW_BINDING", source, bd.span, msg));
    let Some(ed) = find_decl(effects, m, &bd.effect.name, |e| e.name.as_str()) else {
        return err(diags, format!("`test laws` names `{}`, which is not an effect declared in this program.", bd.effect.to_text()));
    };
    let e = &ed.decl;
    if e.laws.is_empty() {
        return err(diags, format!("The effect `{}` declares no laws to check (add `law name(params) {{ ... }}` items to it).", e.name));
    }
    if bd.args.len() != e.params.len() {
        return err(diags, format!("The effect `{}` takes {} type argument(s), but `test laws` gives {}.", e.name, e.params.len(), bd.args.len()));
    }
    if e.is_cap || !transcript_ok(e) {
        return err(diags, format!("The laws of `{}` cannot be checked yet: law checking records each operation, so every operation must be call-like or `ctl` (no `-> Never` or `multi` operations, no `cap effect`).", e.name));
    }
    let hf = if bd.handler.qual.is_empty() { fns.get(&bd.handler.name) } else { None };
    let Some(hf) = hf else {
        return err(diags, format!("`test laws` needs a handler function `{}` declared in this module (taking any setup arguments, then the computation `body: () -> a ! {{{} | e}}` last).", bd.handler.to_text(), e.name));
    };
    let Some((_, lead)) = hf.params.split_last() else {
        return err(diags, format!("The handler `{}` must take the handled computation as its last parameter (`body: () -> a ! {{{} | e}}`).", hf.name, e.name));
    };
    if let Some(p) = lead.iter().find(|p| p.ty.is_none() || p.pat.is_some()) {
        return err(diags, format!("The handler's setup parameter `{}` needs a plain name and a type, so `ker test` can generate it.", p.name));
    }
    let map: Vec<(String, TypeExpr)> = e.params.iter().cloned().zip(bd.args.iter().cloned()).collect();
    let instance = format!("{}{} for {}", e.name, type_args_text(&bd.args), hf.name);
    for law in &e.laws {
        let name = format!("law {}{}::{} for {}", e.name, type_args_text(&bd.args), law.name, hf.name);
        let mut b = B { next: &mut s.next, sp: law.span };
        // Setup arguments keep the handler's parameter names (so a
        // counterexample reads `init = 1, v = 0`) unless a law parameter
        // already uses the name.
        let hnames: Vec<String> = lead.iter().map(|p| if law.params.iter().any(|q| q.name == p.name) { format!("handler_{}", p.name) } else { p.name.clone() }).collect();
        let mut params: Vec<Param> = lead.iter().zip(&hnames).map(|(p, n)| b.param(n, p.ty.clone().unwrap())).collect();
        for p in &law.params {
            let mut p = b.fresh_param(p.clone());
            p.ty = p.ty.map(|t| subst(&t, &map));
            params.push(p);
        }
        let empty = b.e(ExprKind::Array(Vec::new()));
        let mut stmts = vec![b.var_stmt("$tl", empty)];
        let tail = match &law.rhs {
            Some(rhs) => {
                // { if $g { lhs } else { rhs } } vs { rhs }: a failed guard runs
                // the right side twice, which is trivially equivalent.
                let lhs = b.fresh_block(law.body.clone());
                let rhs1 = b.fresh_block(rhs.clone());
                let rhs2 = b.fresh_block(rhs.clone());
                let left = match &law.requires {
                    Some(r) => {
                        let g = b.fresh_expr(r.clone());
                        let else_ = b.bexpr(rhs1);
                        let ife = b.e(ExprKind::If(Box::new(g), lhs, Some(Box::new(else_))));
                        b.block(Vec::new(), ife)
                    }
                    None => lhs,
                };
                let ol = observe(&mut b, e, &hf.name, &hnames, left, "$tl", None);
                let olp = b.pvar("$ol");
                stmts.push(b.let_(olp, ol));
                let empty = b.e(ExprKind::Array(Vec::new()));
                stmts.push(b.var_stmt("$tr", empty));
                let or = observe(&mut b, e, &hf.name, &hnames, rhs2, "$tr", None);
                let orp = b.pvar("$or");
                stmts.push(b.let_(orp, or));
                let parts = vec![b.var("$ol"), b.var("$or"), b.var("$tl"), b.var("$tr")];
                b.tuple(parts)
            }
            None => {
                let t = b.e(ExprKind::Bool(true));
                stmts.push(b.var_stmt("$ok", t));
                let body = b.fresh_block(law.body.clone());
                let body = b.bexpr(body);
                let checked = guarded(&mut b, law.requires.as_ref(), body);
                let side = b.block(Vec::new(), checked);
                let ol = observe(&mut b, e, &hf.name, &hnames, side, "$tl", Some("$ok"));
                let olp = b.pvar("$ol");
                stmts.push(b.let_(olp, ol));
                let ok = b.var("$ok");
                let ol = b.var("$ol");
                let lhs = b.tuple(vec![ok, ol]);
                let t = b.e(ExprKind::Bool(true));
                let ol = b.var("$ol");
                let rhs = b.tuple(vec![t, ol]);
                let parts = vec![lhs, rhs, b.var("$tl"), b.var("$tl")];
                b.tuple(parts)
            }
        };
        let body = b.block(stmts, tail);
        let meta = LawMeta { owner: e.name.clone(), instance: instance.clone(), law: law.name.clone(), is_effect: true, equivalence: law.rhs.is_some() };
        let item_span = if ed.module == m { law.span } else { bd.span };
        extra.push(Item { kind: ItemKind::Prop(PropDecl { name: name.clone(), params, body, law: Some(meta) }), span: item_span });
        s.laws.push(LawRecord { kind: "effect", owner: e.name.clone(), instance: instance.clone(), law: law.name.clone(), status: LawStatus::Tested, module: m, source, span: bd.span, test_name: Some(name) });
    }
}

// ---------------------------------------------------------------------------
// Phase 2: call rewriting after resolution

/// A callee's parameters: name and the hidden default function, if any.
type Sig = Vec<(String, Option<DefId>)>;

enum Callee {
    Sig(Sig, String),
    /// A closure, local `fn`, constructor, builtin or method-style call:
    /// parameter names are not part of its type.
    Indirect(&'static str),
    /// Unresolved (already reported).
    Unknown,
}

struct Tables {
    fns: HashMap<DefId, Sig>,
    methods: HashMap<(TraitId, u32), Sig>,
    ops: HashMap<OpId, Sig>,
    structs: HashMap<CtorId, Sig>,
    names: HashMap<DefId, String>,
    /// Hidden default function → its name.
    hidden_names: HashMap<DefId, String>,
}

fn build_tables(r: &Resolved) -> Tables {
    let mut hidden: HashMap<(usize, String), DefId> = HashMap::new();
    for d in &r.defs {
        if d.kind == DefKind::Fn && d.name.starts_with(DEFAULT_PREFIX) {
            hidden.insert((d.module, d.name.clone()), d.id);
        }
    }
    let lookup = |m: usize, owner: &str| hidden.get(&(m, format!("{}{}", DEFAULT_PREFIX, owner))).copied();
    let mut t = Tables { fns: HashMap::new(), methods: HashMap::new(), ops: HashMap::new(), structs: HashMap::new(), names: HashMap::new(), hidden_names: hidden.iter().map(|((_, n), d)| (*d, n.clone())).collect() };
    for d in &r.defs {
        if d.kind != DefKind::Fn {
            continue;
        }
        if let Some(f) = r.fn_decl(d.id) {
            let sig = f.params.iter().map(|p| (p.name.clone(), if p.default.is_some() { lookup(d.module, &format!("{}.{}", f.name, p.name)) } else { None })).collect();
            t.fns.insert(d.id, sig);
            t.names.insert(d.id, f.name.clone());
        }
    }
    for tr in &r.traits {
        for (k, op) in tr.methods.iter().enumerate() {
            let sig = op
                .params
                .iter()
                .enumerate()
                .map(|(j, (n, _))| (n.clone(), if op.defaults.get(j).is_some_and(|d| d.is_some()) { lookup(tr.module, &format!("{}.{}.{}", tr.name, op.name, n)) } else { None }))
                .collect();
            t.methods.insert((tr.id, k as u32), sig);
        }
    }
    for op in &r.ops {
        let eff = r.effect(op.effect);
        let sig = op
            .sig
            .params
            .iter()
            .enumerate()
            .map(|(j, (n, _))| (n.clone(), if op.sig.defaults.get(j).is_some_and(|d| d.is_some()) { lookup(eff.module, &format!("{}.{}.{}", eff.name, op.name, n)) } else { None }))
            .collect();
        t.ops.insert(op.id, sig);
    }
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
        let sig = st.fields.iter().map(|f| (f.name.clone(), if f.default.is_some() { lookup(ti.module, &format!("{}.{}", st.name, f.name)) } else { None })).collect();
        t.structs.insert(c.id, sig);
    }
    t
}

struct Rewriter<'a> {
    t: &'a Tables,
    res: &'a mut HashMap<NodeId, Res>,
    binders: &'a mut HashMap<NodeId, String>,
    struct_ctor: &'a HashMap<NodeId, CtorId>,
    next: &'a mut u32,
    edges: &'a mut BTreeSet<DefId>,
    diags: &'a mut Vec<Diagnostic>,
    source: SourceId,
    /// Call expressions that are the target of a `with` statement (their
    /// continuation becomes the last argument).
    with_calls: HashSet<NodeId>,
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

    fn err(&mut self, code: &str, span: Span, msg: String) {
        self.diags.push(Diagnostic::error(code, self.source, span, msg));
    }

    fn classify(&self, f: &Expr) -> Callee {
        match &f.kind {
            ExprKind::Var(_) | ExprKind::Ctor(_) => match self.res.get(&f.id) {
                Some(Res::Value(ValueRef::Def(d))) => match self.t.fns.get(d) {
                    Some(sig) => Callee::Sig(sig.clone(), self.t.names.get(d).cloned().unwrap_or_default()),
                    None => Callee::Indirect("a constant holding a function"),
                },
                Some(Res::Value(ValueRef::Method(t, i))) => match self.t.methods.get(&(*t, *i)) {
                    Some(sig) => Callee::Sig(sig.clone(), path_text(f)),
                    None => Callee::Unknown,
                },
                Some(Res::Value(ValueRef::Op(o))) => match self.t.ops.get(o) {
                    Some(sig) => Callee::Sig(sig.clone(), path_text(f)),
                    None => Callee::Unknown,
                },
                Some(Res::Value(ValueRef::Ctor(_))) => Callee::Indirect("a constructor (its fields are positional; use a struct literal for named fields)"),
                Some(Res::Value(ValueRef::Builtin(_))) => Callee::Indirect("a built-in function"),
                Some(Res::Local(_)) => Callee::Indirect("a local function value"),
                None => Callee::Unknown,
            },
            ExprKind::Field(..) => Callee::Indirect("a method-style call `x.f(...)`"),
            _ => Callee::Indirect("a computed function value"),
        }
    }

    /// A call of the hidden function computing a default value.
    fn default_call(&mut self, d: DefId, span: Span) -> Expr {
        let fid = self.id();
        self.res.insert(fid, Res::Value(ValueRef::Def(d)));
        self.edges.insert(d);
        let f = Expr { id: fid, kind: ExprKind::Var(Path::simple(self.t.hidden_names.get(&d).cloned().unwrap_or_default(), span)), span };
        Expr { id: self.id(), kind: ExprKind::Call(Box::new(f), Vec::new()), span }
    }

    /// Put `args` into positional form for a callee. `lead` positional
    /// slots are already filled from outside the argument list (the piped
    /// value). Returns `let` statements that keep a reordered argument
    /// list's source evaluation order, when needed.
    fn rewrite_call(&mut self, f: &Expr, args: &mut Vec<Expr>, lead: usize, call_id: NodeId, span: Span) -> Vec<Stmt> {
        let has_named = args.iter().any(|a| matches!(a.kind, ExprKind::NamedArg { .. }));
        let (sig, fname) = match self.classify(f) {
            Callee::Sig(s, n) => (s, n),
            Callee::Unknown => {
                strip_labels(args);
                return Vec::new();
            }
            Callee::Indirect(what) => {
                if let Some(a) = args.iter().find(|a| matches!(a.kind, ExprKind::NamedArg { .. })) {
                    let sp = a.span;
                    self.err(
                        "E_ARG_NAMED_INDIRECT",
                        sp,
                        format!("Named arguments need a direct call of a declared function, but this calls {}, whose parameter names are not part of its type. Pass the arguments by position.", what),
                    );
                }
                strip_labels(args);
                return Vec::new();
            }
        };
        let any_default = sig.iter().any(|p| p.1.is_some());
        if !has_named && !any_default {
            return Vec::new();
        }
        let n = sig.len();
        // A `with f(a)` call gets its continuation as the last argument.
        let cont = self.with_calls.contains(&call_id) && n > 0;
        let limit = if cont { n - 1 } else { n };
        let mut slots: Vec<Option<Expr>> = (0..n).map(|_| None).collect();
        let mut order: Vec<usize> = Vec::new();
        let mut overflow = Vec::new();
        let mut pos = lead;
        let mut seen_named = false;
        let mut bad = false;
        let names = || sig.iter().map(|p| format!("`{}`", p.0)).collect::<Vec<_>>().join(", ");
        for a in std::mem::take(args) {
            match a.kind {
                ExprKind::NamedArg { name, name_span, value } => {
                    seen_named = true;
                    match sig.iter().position(|p| p.0 == name) {
                        Some(k) if k < lead || (cont && k == n - 1) || slots[k].is_some() => {
                            let how = if k < lead { " (the piped value fills it)" } else if cont && k == n - 1 { " (the `with` continuation fills it)" } else { "" };
                            self.err("E_ARG_DUPLICATE", a.span, format!("The argument `{}` of `{}` is given more than once{}.", name, fname, how));
                            bad = true;
                            overflow.push(*value);
                        }
                        Some(k) => {
                            slots[k] = Some(*value);
                            order.push(k);
                        }
                        None => {
                            self.err("E_ARG_UNKNOWN", name_span, format!("`{}` has no parameter named `{}`; its parameters are {}.", fname, name, names()));
                            bad = true;
                            overflow.push(*value);
                        }
                    }
                }
                _ => {
                    if seen_named {
                        self.err("E_ARG_POS_AFTER_NAMED", a.span, "A positional argument cannot follow a named one; put positional arguments first (`f(1, 2, scale: 5)`).".into());
                        bad = true;
                    }
                    if pos < limit && !bad {
                        slots[pos] = Some(a);
                        order.push(pos);
                    } else {
                        overflow.push(a);
                    }
                    pos += 1;
                }
            }
        }
        if bad {
            self.error_fill(args, slots, lead, limit, span);
            return Vec::new();
        }
        for k in lead..limit {
            if slots[k].is_none() {
                if let Some(d) = sig[k].1 {
                    slots[k] = Some(self.default_call(d, span));
                }
            }
        }
        let missing: Vec<String> = (lead..limit).filter(|k| slots[*k].is_none()).map(|k| format!("`{}`", sig[k].0)).collect();
        if !missing.is_empty() && overflow.is_empty() {
            self.err("E_ARG_MISSING", span, format!("This call of `{}` is missing the required argument{} {}.", fname, if missing.len() > 1 { "s" } else { "" }, missing.join(", ")));
            self.error_fill(args, slots, lead, limit, span);
            return Vec::new();
        }
        // Reordered named arguments keep their source evaluation order: bind
        // each explicit argument to a fresh local first (unless all are
        // trivially pure, or the call sits right of `|>`).
        let sorted = order.windows(2).all(|w| w[0] < w[1]);
        let mut lets = Vec::new();
        if !sorted && lead == 0 && order.iter().any(|k| !slots[*k].as_ref().is_some_and(is_simple)) {
            for (j, k) in order.iter().enumerate() {
                let value = slots[*k].take().unwrap();
                let name = format!("$arg{}", j);
                let pid = self.id();
                self.binders.insert(pid, name.clone());
                let vspan = value.span;
                lets.push(Stmt::Let { pat: Pat { id: pid, kind: PatKind::Var(name.clone()), span: vspan }, ty: None, value, span: vspan });
                let vid = self.id();
                self.res.insert(vid, Res::Local(LocalId(pid)));
                slots[*k] = Some(Expr { id: vid, kind: ExprKind::Var(Path::simple(name, vspan)), span: vspan });
            }
        }
        args.extend(slots.into_iter().skip(lead).take(limit - lead).flatten());
        args.extend(overflow);
        lets
    }

    /// After an argument error, give the call exactly the callee's arity so the
    /// type checker does not report a second (arity) error: each empty slot
    /// gets an unresolved placeholder, which checks as the error type.
    fn error_fill(&mut self, args: &mut Vec<Expr>, slots: Vec<Option<Expr>>, lead: usize, limit: usize, span: Span) {
        for slot in slots.into_iter().skip(lead).take(limit - lead) {
            let e = match slot {
                Some(e) => e,
                None => Expr { id: self.id(), kind: ExprKind::Var(Path::simple("$error".to_string(), span)), span },
            };
            args.push(e);
        }
    }

    fn fill_struct(&mut self, e: &mut Expr) {
        let Some(c) = self.struct_ctor.get(&e.id).copied() else { return };
        let Some(sig) = self.t.structs.get(&c).cloned() else { return };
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
                let lead = if args.iter().any(|a| matches!(a.kind, ExprKind::Placeholder)) { 0 } else { 1 };
                let (cid, span) = (rhs.id, rhs.span);
                let lets = self.rewrite_call(f, args, lead, cid, span);
                debug_assert!(lets.is_empty() || lead == 0);
                if !lets.is_empty() {
                    // Only with a placeholder (`x |> f(b: g(), a: _)`): bind
                    // the arguments around the whole pipe.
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
                let lets = self.rewrite_call(f, args, 0, cid, span);
                if !lets.is_empty() {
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

/// Rewrite every call and struct literal of every definition body into
/// positional, complete form, and add the dependency edges to the hidden
/// default functions.
pub(super) fn rewrite_calls(r: &mut Resolved, s: &mut Sugar, diags: &mut Vec<Diagnostic>) {
    let tables = build_tables(r);
    let jobs: Vec<(DefId, DefKind, usize, usize, Option<usize>)> = r.defs.iter().map(|d| (d.id, d.kind, d.module, d.item, d.method)).collect();
    let mut new_edges: Vec<(DefId, BTreeSet<DefId>)> = Vec::new();
    for (d, kind, m, idx, method) in jobs {
        let source = r.modules[m].source;
        let mut edges = BTreeSet::new();
        let Resolved { modules, res, binders, struct_ctor, .. } = &mut *r;
        let mut rw = Rewriter { t: &tables, res, binders, struct_ctor, next: &mut s.next, edges: &mut edges, diags, source, with_calls: HashSet::new() };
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
        if !edges.is_empty() {
            new_edges.push((d, edges));
        }
    }
    if !new_edges.is_empty() {
        let mut all: Vec<BTreeSet<DefId>> = r.graph.edges.iter().map(|e| e.iter().copied().collect()).collect();
        for (d, es) in new_edges {
            all[d.index()].extend(es);
        }
        r.graph = DepGraph::new(all);
    }
    r.laws = std::mem::take(&mut s.laws);
}
