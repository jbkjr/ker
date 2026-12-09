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

/// Qualifier head of a compiler-generated path that resolves in another
/// module's own scope: `$mod::a::b::name` means `name` as module `a::b`
/// sees it (`$mod::name` for the entry module). The lexer never produces
/// `$`, so user code cannot write one.
pub(super) const HOME_QUAL: &str = "$mod";

/// Is `qual` a [`HOME_QUAL`] qualifier?
pub(super) fn is_home_qual(qual: &[String]) -> bool {
    qual.first().is_some_and(|s| s == HOME_QUAL)
}

fn home_qual(module_path: &[String]) -> Vec<String> {
    std::iter::once(HOME_QUAL.to_string()).chain(module_path.iter().cloned()).collect()
}

/// State carried from [`expand`] to [`rewrite_calls`].
pub(super) struct Sugar {
    next: u32,
    pub laws: Vec<LawRecord>,
    /// Each `impl` (by module and item span) and the trait declaration
    /// (module, name) whose laws were expanded for it, checked against
    /// name resolution afterwards so no impl silently loses its laws.
    impl_traits: HashMap<(usize, Span), Option<(usize, String)>>,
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

/// Module paths and `use` items, for finding which module declares the
/// trait or effect a (possibly qualified) path names before name
/// resolution has built scopes.
struct ModuleMap {
    paths: Vec<Vec<String>>,
    uses: Vec<Vec<UseDecl>>,
    std: Option<usize>,
}

impl ModuleMap {
    fn new(modules: &[LoadedModule]) -> ModuleMap {
        ModuleMap {
            paths: modules.iter().map(|m| m.path.clone()).collect(),
            uses: modules.iter().map(|m| m.ast.items.iter().filter_map(|i| if let ItemKind::Use(u) = &i.kind { Some(u.clone()) } else { None }).collect()).collect(),
            std: modules.iter().position(|m| m.is_std()),
        }
    }

    fn find(&self, p: &[String]) -> Option<usize> {
        self.paths.iter().position(|q| q[..] == *p)
    }

    /// The module declaring `name` as module `m` sees `qual::name`
    /// (mirrors `apply_use` / `scope_for_qual`): own items, then imports
    /// (following `use` chains), then the prelude.
    fn locate(&self, m: usize, qual: &[String], name: &str, declares: &dyn Fn(usize) -> bool, depth: u32) -> Option<usize> {
        if depth > 32 {
            return None;
        }
        let std_declares = || self.std.filter(|s| declares(*s));
        if qual.is_empty() {
            if declares(m) {
                return Some(m);
            }
            for u in &self.uses[m] {
                if u.path.first().map(String::as_str) == Some(super::STD_MODULE) {
                    continue;
                }
                let from = if u.items.iter().any(|(n, _)| n == name) {
                    self.find(&u.path)
                } else if u.items.is_empty() && u.path.len() >= 2 && u.path.last().is_some_and(|l| l == name) {
                    self.find(&u.path[..u.path.len() - 1])
                } else {
                    None
                };
                if let Some(r) = from.filter(|t| *t != m).and_then(|t| self.locate(t, &[], name, declares, depth + 1)) {
                    return Some(r);
                }
            }
            return std_declares();
        }
        if qual[0] == super::STD_MODULE {
            return std_declares();
        }
        for u in &self.uses[m] {
            if u.items.is_empty() && u.path.last() == Some(&qual[0]) {
                let mut full = u.path.clone();
                full.extend(qual[1..].iter().cloned());
                if let Some(t) = self.find(&full) {
                    return self.locate(t, &[], name, declares, depth + 1);
                }
            }
        }
        self.find(qual).and_then(|t| self.locate(t, &[], name, declares, depth + 1))
    }

    /// The declaration `path` names from module `m`. An unqualified name
    /// that no import explains falls back to the only declaration of that
    /// name anywhere; a qualified one never guesses.
    fn choose<'d, T>(&self, decls: &'d [Decl<T>], m: usize, path: &Path, name_of: impl Fn(&T) -> &str) -> Option<&'d Decl<T>> {
        let declares = |mi: usize| decls.iter().any(|d| d.module == mi && name_of(&d.decl) == path.name);
        match self.locate(m, &path.qual, &path.name, &declares, 0) {
            Some(mi) => decls.iter().find(|d| d.module == mi && name_of(&d.decl) == path.name),
            None if path.qual.is_empty() => {
                let mut it = decls.iter().filter(|d| name_of(&d.decl) == path.name);
                let first = it.next();
                if it.next().is_some() {
                    None
                } else {
                    first
                }
            }
            None => None,
        }
    }
}

/// Every name a law binds locally: parameters, pattern, `let` and `var`
/// binders, local `fn`s, handler state.
#[derive(Default)]
struct Binders(HashSet<String>);

impl VisitMut for Binders {
    fn visit_pat(&mut self, p: &mut Pat) {
        match &p.kind {
            PatKind::Var(n) | PatKind::As(n, _) => {
                self.0.insert(n.clone());
            }
            PatKind::Record(fs, _) | PatKind::Struct(_, fs, _) => {
                for (n, q, _) in fs {
                    if q.is_none() {
                        self.0.insert(n.clone());
                    }
                }
            }
            _ => {}
        }
        walk_pat_mut(self, p)
    }

    fn visit_fn(&mut self, f: &mut FnDecl) {
        self.0.insert(f.name.clone());
        self.0.extend(f.params.iter().map(|p| p.name.clone()));
        walk_fn_mut(self, f)
    }

    fn visit_stmt(&mut self, s: &mut Stmt) {
        if let Stmt::Var { name, .. } = s {
            self.0.insert(name.clone());
        }
        walk_stmt_mut(self, s)
    }

    fn visit_expr(&mut self, e: &mut Expr) {
        match &e.kind {
            ExprKind::Lambda(ps, _) => self.0.extend(ps.iter().map(|p| p.name.clone())),
            ExprKind::Handle(_, h) => {
                if let Some((_, n, _)) = &h.state {
                    self.0.insert(n.clone());
                }
                if let Some((_, n, _)) = &h.as_name {
                    self.0.insert(n.clone());
                }
            }
            _ => {}
        }
        walk_expr_mut(self, e)
    }
}

/// Qualify every free unqualified value, constructor and struct name with
/// `qual` (a [`HOME_QUAL`] path), so a law body expanded into another
/// module still means what it meant where the law was declared.
struct Qualify<'a> {
    qual: &'a [String],
    bound: &'a HashSet<String>,
}

impl Qualify<'_> {
    fn path(&self, p: &mut Path) {
        if p.qual.is_empty() && !self.bound.contains(&p.name) {
            p.qual = self.qual.to_vec();
        }
    }
}

impl VisitMut for Qualify<'_> {
    fn visit_expr(&mut self, e: &mut Expr) {
        match &mut e.kind {
            ExprKind::Var(p) | ExprKind::Ctor(p) => self.path(p),
            ExprKind::StructLit { path, .. } => self.path(path),
            _ => {}
        }
        walk_expr_mut(self, e)
    }

    fn visit_pat(&mut self, p: &mut Pat) {
        match &mut p.kind {
            PatKind::Ctor(path, _) | PatKind::Struct(path, _, _) => self.path(path),
            _ => {}
        }
        walk_pat_mut(self, p)
    }
}

/// `t` with every unqualified named type qualified by `qual`.
fn qualify_type(t: &TypeExpr, qual: &[String]) -> TypeExpr {
    match t {
        TypeExpr::Named { path, args, span } => {
            let mut path = path.clone();
            if path.qual.is_empty() {
                path.qual = qual.to_vec();
            }
            TypeExpr::Named { path, args: args.iter().map(|a| qualify_type(a, qual)).collect(), span: *span }
        }
        TypeExpr::Tuple(ts, sp) => TypeExpr::Tuple(ts.iter().map(|a| qualify_type(a, qual)).collect(), *sp),
        TypeExpr::Fn { params, ret, row, span, is_total } => TypeExpr::Fn {
            params: params.iter().map(|a| qualify_type(a, qual)).collect(),
            ret: Box::new(qualify_type(ret, qual)),
            row: row.clone(),
            span: *span,
            is_total: *is_total,
        },
        TypeExpr::Record { fields, rest, span } => TypeExpr::Record { fields: fields.iter().map(|(n, a)| (n.clone(), qualify_type(a, qual))).collect(), rest: rest.clone(), span: *span },
        TypeExpr::Var(..) | TypeExpr::Infer(_) => t.clone(),
    }
}

/// Wrap each call of a return-polymorphic trait method (`empty()`, whose
/// parameters do not mention the trait's type) in an ascription to the
/// impl's instance type, so a law whose parameters do not fix the type
/// still checks at exactly that instance (Fable F-H5).
struct AscribeCalls<'a> {
    rets: &'a HashMap<String, TypeExpr>,
    bound: &'a HashSet<String>,
    next: &'a mut u32,
}

impl VisitMut for AscribeCalls<'_> {
    fn visit_expr(&mut self, e: &mut Expr) {
        walk_expr_mut(self, e);
        let ty = match &e.kind {
            ExprKind::Call(f, _) => match &f.kind {
                ExprKind::Var(p) if p.qual.is_empty() && !self.bound.contains(&p.name) => self.rets.get(&p.name).cloned(),
                _ => None,
            },
            _ => None,
        };
        if let Some(t) = ty {
            let span = e.span;
            let inner = std::mem::replace(e, Expr { id: NodeId(0), kind: ExprKind::Unit, span });
            let id = NodeId(*self.next);
            *self.next += 1;
            *e = Expr { id, kind: ExprKind::Ascribe(Box::new(inner), t), span };
        }
    }
}

fn mentions_var(t: &TypeExpr, v: &str) -> bool {
    let mut vs = Vec::new();
    type_vars(t, &mut vs);
    vs.iter().any(|x| x == v)
}

/// Type names whose values `==` cannot compare (they hold a function,
/// or are opaque without `derive(Eq)`), for deciding which recorded
/// operation arguments `E::replay` checks.
struct Incomparable {
    /// Types holding a function anywhere.
    with_fn: HashSet<String>,
    /// Opaque types without `derive(Eq)`, with their module.
    opaque: Vec<(String, usize)>,
}

impl Incomparable {
    fn new(modules: &[LoadedModule]) -> Incomparable {
        let mut fields: Vec<(String, Vec<TypeExpr>)> = Vec::new();
        let mut opaque = Vec::new();
        let derives_eq = |ds: &[Path]| ds.iter().any(|d| d.name == "Eq");
        for (m, lm) in modules.iter().enumerate() {
            for it in &lm.ast.items {
                match &it.kind {
                    ItemKind::Type(t) => {
                        fields.push((t.name.clone(), t.variants.iter().flat_map(|v| v.fields.types().into_iter().cloned()).collect()));
                        if t.opaque && !derives_eq(&t.derives) {
                            opaque.push((t.name.clone(), m));
                        }
                    }
                    ItemKind::Struct(s) => {
                        fields.push((s.name.clone(), s.fields.iter().map(|f| f.ty.clone()).collect()));
                        if s.opaque && !derives_eq(&s.derives) {
                            opaque.push((s.name.clone(), m));
                        }
                    }
                    ItemKind::Alias(a) => fields.push((a.name.clone(), vec![a.ty.clone()])),
                    _ => {}
                }
            }
        }
        let mut with_fn = HashSet::new();
        loop {
            let before = with_fn.len();
            for (n, ts) in &fields {
                if !with_fn.contains(n) && ts.iter().any(|t| Self::holds_fn(t, &with_fn)) {
                    with_fn.insert(n.clone());
                }
            }
            if with_fn.len() == before {
                break;
            }
        }
        Incomparable { with_fn, opaque }
    }

    fn holds_fn(t: &TypeExpr, with_fn: &HashSet<String>) -> bool {
        match t {
            TypeExpr::Fn { .. } | TypeExpr::Infer(_) => true,
            TypeExpr::Var(..) => false,
            TypeExpr::Named { path, args, .. } => with_fn.contains(&path.name) || args.iter().any(|a| Self::holds_fn(a, with_fn)),
            TypeExpr::Tuple(ts, _) => ts.iter().any(|a| Self::holds_fn(a, with_fn)),
            TypeExpr::Record { fields, rest, .. } => rest.is_some() || fields.iter().any(|(_, a)| Self::holds_fn(a, with_fn)),
        }
    }

    /// Can `==` compare values of `t` (written in module `m`)?
    fn comparable(&self, t: &TypeExpr, m: usize) -> bool {
        if Self::holds_fn(t, &self.with_fn) {
            return false;
        }
        fn names(t: &TypeExpr, out: &mut Vec<String>) {
            match t {
                TypeExpr::Named { path, args, .. } => {
                    out.push(path.name.clone());
                    args.iter().for_each(|a| names(a, out));
                }
                TypeExpr::Tuple(ts, _) => ts.iter().for_each(|a| names(a, out)),
                TypeExpr::Record { fields, .. } => fields.iter().for_each(|(_, a)| names(a, out)),
                _ => {}
            }
        }
        let mut ns = Vec::new();
        names(t, &mut ns);
        !ns.iter().any(|n| self.opaque.iter().any(|(o, om)| o == n && *om != m))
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

fn transcript_refs(modules: &[LoadedModule]) -> HashSet<String> {
    let mut v = TranscriptRefs::default();
    for lm in modules {
        for item in &lm.ast.items {
            let mut item = item.clone();
            match &mut item.kind {
                ItemKind::Fn(f) => v.visit_fn(f),
                ItemKind::Let(l) => v.visit_expr(&mut l.value),
                ItemKind::Test(t) => walk_block_mut(&mut v, &mut t.body),
                ItemKind::Prop(p) => walk_block_mut(&mut v, &mut p.body),
                ItemKind::Impl(i) => i.methods.iter_mut().for_each(|f| v.visit_fn(f)),
                ItemKind::Struct(st) => st.fields.iter_mut().filter_map(|f| f.default.as_mut()).for_each(|d| v.visit_expr(d)),
                _ => {}
            }
        }
    }
    v.0
}

pub(super) fn expand(modules: &mut [LoadedModule], diags: &mut Vec<Diagnostic>) -> Sugar {
    let mut s = Sugar { next: SUGAR_BASE, laws: Vec::new(), impl_traits: HashMap::new() };
    let mods = ModuleMap::new(modules);
    let incomparable = Incomparable::new(modules);
    let recorded = transcript_refs(modules);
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
                    expand_trait_laws(&mut s, &traits, &mods, m, source, &i, span, &mut extra, diags);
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
                    if !e.laws.is_empty() && e.is_cap {
                        diags.push(Diagnostic::error("E_LAW_BINDING", source, e.laws[0].span, format!("A `cap effect` cannot declare laws yet (`{}`): its operations need an explicit capability handle.", e.name)));
                    }
                    // v0.4-rc2 (Astra A15 / Fable F-M3): every effect whose
                    // operations can be recorded gets `E::record` and
                    // `E::replay`, with or without laws (§4.3), generated
                    // when the program names them (see `transcript_refs`).
                    if !e.is_cap && (!e.laws.is_empty() || recorded.contains(&e.name)) && transcript_ok(e) && transcript_types_ok(e) && !mods.std.is_some_and(|sm| sm == m) {
                        let e = e.clone();
                        let mut b = B { next: &mut s.next, sp: e.name_span };
                        extra.extend(transcript_items(&mut b, &e, &incomparable, m));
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
                        expand_effect_binding(&mut s, &effects, &mods, &fns, m, source, &binding, &mut extra, diags);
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

/// The body of a `Bool` law with its (already fresh) guard:
/// `if not (guard) { true } else { body }`.
fn guarded(b: &mut B, requires: Option<Expr>, body: Expr) -> Expr {
    match requires {
        None => body,
        Some(r) => {
            let not = b.e(ExprKind::Unary(UnOp::Not, Box::new(r)));
            let t = b.e(ExprKind::Bool(true));
            let then = b.block(Vec::new(), t);
            let els = b.bexpr(Block { stmts: Vec::new(), tail: Some(Box::new(body)), span: b.sp });
            b.e(ExprKind::If(Box::new(not), then, Some(Box::new(els))))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn expand_trait_laws(s: &mut Sugar, traits: &[Decl<TraitDecl>], mods: &ModuleMap, m: usize, source: SourceId, i: &ImplDecl, span: Span, extra: &mut Vec<Item>, diags: &mut Vec<Diagnostic>) {
    // v0.4-rc2 (Astra A6 / Fable B7): the trait is the one the impl's
    // (possibly qualified) path names, never a same-named trait elsewhere.
    let tr = mods.choose(traits, m, &i.trait_name, |t| t.name.as_str());
    s.impl_traits.insert((m, span), tr.map(|t| (t.module, t.decl.name.clone())));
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
        // A law declared in another module keeps that module's meaning
        // (Fable F-H4): its free names and types resolve there.
        let home = if same_module { None } else { Some(home_qual(&mods.paths[tr.module])) };
        let in_home = |t: &TypeExpr| match &home {
            Some(q) => qualify_type(t, q),
            None => t.clone(),
        };
        let mut b = B { next: &mut s.next, sp: law.span };
        let params: Vec<Param> = law
            .params
            .iter()
            .map(|p| {
                let mut p = b.fresh_param(p.clone());
                p.ty = p.ty.map(|t| subst(&in_home(&t), &map));
                p
            })
            .collect();
        let mut lhs = b.fresh_block(law.body.clone());
        let mut rhs = law.rhs.as_ref().map(|r| b.fresh_block(r.clone()));
        let mut requires = law.requires.as_ref().map(|r| b.fresh_expr(r.clone()));
        // Names the law binds itself stay local.
        let mut binders = Binders::default();
        binders.0.extend(params.iter().map(|p| p.name.clone()));
        walk_block_mut(&mut binders, &mut lhs);
        if let Some(r) = &mut rhs {
            walk_block_mut(&mut binders, r);
        }
        if let Some(r) = &mut requires {
            binders.visit_expr(r);
        }
        // Calls of methods whose result alone carries the trait's type get
        // the instance type (Fable F-H5: `law id() { empty() == empty() }`).
        let param = tr.decl.param.as_str();
        let rets: HashMap<String, TypeExpr> = tr
            .decl
            .methods
            .iter()
            .filter(|op| mentions_var(&op.ret, param) && !op.params.iter().any(|(_, t)| mentions_var(t, param)) && op.defaults.iter().all(|d| d.is_none()))
            .map(|op| (op.name.clone(), subst(&in_home(&op.ret), &map)))
            .filter(|(_, t)| !has_type_vars(t))
            .collect();
        {
            let mut asc = AscribeCalls { rets: &rets, bound: &binders.0, next: &mut *b.next };
            walk_block_mut(&mut asc, &mut lhs);
            if let Some(r) = &mut rhs {
                walk_block_mut(&mut asc, r);
            }
            if let Some(r) = &mut requires {
                asc.visit_expr(r);
            }
        }
        if let Some(q) = &home {
            let mut qv = Qualify { qual: q, bound: &binders.0 };
            walk_block_mut(&mut qv, &mut lhs);
            if let Some(r) = &mut rhs {
                walk_block_mut(&mut qv, r);
            }
            if let Some(r) = &mut requires {
                qv.visit_expr(r);
            }
        }
        let core = match rhs {
            Some(rhs) => {
                let l = b.bexpr(lhs);
                let r = b.bexpr(rhs);
                b.e(ExprKind::Binary(BinOp::Eq, Box::new(l), Box::new(r)))
            }
            None => b.bexpr(lhs),
        };
        let body_expr = guarded(&mut b, requires, core);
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

/// The derived `E::Call` / `E::Reply` types can hold every operation's
/// arguments and result: their types mention only the effect's own type
/// parameters (no per-operation type variables, no open rows).
fn transcript_types_ok(e: &EffectDecl) -> bool {
    fn closed(t: &TypeExpr, params: &[String]) -> bool {
        match t {
            TypeExpr::Var(v, _) => params.contains(v),
            TypeExpr::Infer(_) => false,
            TypeExpr::Named { args, .. } => args.iter().all(|a| closed(a, params)),
            TypeExpr::Tuple(ts, _) => ts.iter().all(|a| closed(a, params)),
            TypeExpr::Fn { params: ps, ret, row, .. } => row.as_ref().is_none_or(|r| r.rest.is_none()) && ps.iter().all(|a| closed(a, params)) && closed(ret, params),
            TypeExpr::Record { fields, rest, .. } => rest.is_none() && fields.iter().all(|(_, a)| closed(a, params)),
        }
    }
    e.ops.iter().all(|o| o.row.is_none() && o.params.iter().all(|(_, t)| closed(t, &e.params)) && closed(&o.ret, &e.params))
}

fn is_unit_type(t: &TypeExpr) -> bool {
    match t {
        TypeExpr::Tuple(ts, _) => ts.is_empty(),
        TypeExpr::Named { path, args, .. } => path.qual.is_empty() && args.is_empty() && path.name == "Unit",
        _ => false,
    }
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
fn std_call(b: &mut B, name: &str, args: Vec<Expr>) -> Expr {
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

/// `run(handler_args..., fn() { let ($r, $t) = E::record(fn() { side }); $trace = $t; $r })`
/// with the transcript stored into the `var` named `trace_var` (and, for a
/// `Bool` law, the law's verdict into `ok_var`). `done_var` becomes `true`
/// only once the side has run to completion, so a handler that drops the
/// continuation is observed as never having finished the side.
#[allow(clippy::too_many_arguments)]
fn observe(b: &mut B, record: &Path, handler: &str, hargs: &[String], side: Block, trace_var: &str, ok_var: Option<&str>, done_var: &str, probes: &[Path]) -> Expr {
    let inner = b.thunk(side);
    let rec_f = b.e(ExprKind::Var(record.clone()));
    let rec = b.call(rec_f, vec![inner]);
    let rp = b.pvar("$r");
    let tp = b.pvar("$t");
    let pat = b.ptuple(vec![rp, tp]);
    let s1 = b.let_(pat, rec);
    let tv = b.var("$t");
    let s2 = b.assign(trace_var, None, tv);
    let t = b.e(ExprKind::Bool(true));
    let s3 = b.assign(done_var, None, t);
    let mut stmts = vec![s1, s2, s3];
    if let Some(ok) = ok_var {
        let rv = b.var("$r");
        stmts.push(b.assign(ok, None, rv));
    }
    // After the side (outside its transcript), ask each observer operation
    // for the handler's state: `($r, get(), ...)`.
    let rv = b.var("$r");
    let result = if probes.is_empty() {
        rv
    } else {
        let mut parts = vec![rv];
        for p in probes {
            let f = b.e(ExprKind::Var(p.clone()));
            parts.push(b.call(f, Vec::new()));
        }
        b.tuple(parts)
    };
    let blk = b.block(stmts, result);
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
    mods: &ModuleMap,
    fns: &HashMap<String, FnDecl>,
    m: usize,
    source: SourceId,
    bd: &LawBinding,
    extra: &mut Vec<Item>,
    diags: &mut Vec<Diagnostic>,
) {
    let err = |diags: &mut Vec<Diagnostic>, msg: String| diags.push(Diagnostic::error("E_LAW_BINDING", source, bd.span, msg));
    let Some(ed) = mods.choose(effects, m, &bd.effect, |e| e.name.as_str()) else {
        return err(diags, format!("`test laws` names `{}`, which is not an effect declared in this program.", bd.effect.to_text()));
    };
    let e = &ed.decl;
    if e.laws.is_empty() {
        return err(diags, format!("The effect `{}` declares no laws to check (add `law name(params) {{ ... }}` items to it).", e.name));
    }
    if bd.args.len() != e.params.len() {
        return err(diags, format!("The effect `{}` takes {} type argument(s), but `test laws` gives {}.", e.name, e.params.len(), bd.args.len()));
    }
    // v0.4-rc2 (Fable B8): inputs are generated at the binding's types, so
    // they must be concrete; at a type variable the law would pass vacuously.
    if let Some(a) = bd.args.iter().find(|a| has_type_vars(a)) {
        return err(
            diags,
            format!("`test laws {}{}` needs concrete type arguments, but `{}` is a type variable: name the type to check the handler at (for example `test laws {}[Int] for {}`).", e.name, type_args_text(&bd.args), type_to_string(a), e.name, bd.handler.to_text()),
        );
    }
    if e.is_cap || !transcript_ok(e) || !transcript_types_ok(e) {
        return err(
            diags,
            format!("The laws of `{}` cannot be checked yet: law checking records each operation, so every operation must be call-like or `ctl` (no `-> Never` or `multi` operations, no `cap effect`) and mention only the effect's own type parameters.", e.name),
        );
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
    // An effect declared in another module: its laws keep that module's
    // meaning, and its derived helpers are named from there.
    let home = if ed.module == m { None } else { Some(home_qual(&mods.paths[ed.module])) };
    let in_home = |t: &TypeExpr| match &home {
        Some(q) => qualify_type(t, q),
        None => t.clone(),
    };
    let record = Path { qual: home.clone().unwrap_or_default(), name: format!("{}::record", e.name), span: bd.span };
    // Observers: zero-argument operations with a result (`get()`), probed
    // after each side of an equivalence so the handler's final state is
    // compared even when it returns only the body's value (Fable B9).
    let probes: Vec<&OpSig> = e.ops.iter().filter(|o| o.params.is_empty() && !is_unit_type(&o.ret) && !has_type_vars(&subst(&o.ret, &map))).collect();
    for law in &e.laws {
        let name = format!("law {}{}::{} for {}", e.name, type_args_text(&bd.args), law.name, hf.name);
        let mut b = B { next: &mut s.next, sp: law.span };
        // Setup arguments keep the handler's parameter names (so a
        // counterexample reads `init = 1, v = 0`) unless a law parameter
        // already uses the name.
        let hnames: Vec<String> = lead.iter().map(|p| if law.params.iter().any(|q| q.name == p.name) { format!("handler_{}", p.name) } else { p.name.clone() }).collect();
        let mut params: Vec<Param> = lead.iter().zip(&hnames).map(|(p, n)| b.param(n, p.ty.clone().unwrap())).collect();
        let mut binders = Binders::default();
        for p in &law.params {
            let mut p = b.fresh_param(p.clone());
            p.ty = p.ty.map(|t| subst(&in_home(&t), &map));
            binders.0.insert(p.name.clone());
            params.push(p);
        }
        // Fresh copies of the law's parts, resolved where the law lives.
        let fresh_block = |b: &mut B, blk: &Block| {
            let mut x = b.fresh_block(blk.clone());
            let mut bs = Binders::default();
            walk_block_mut(&mut bs, &mut x);
            if let Some(q) = &home {
                bs.0.extend(binders.0.iter().cloned());
                walk_block_mut(&mut Qualify { qual: q, bound: &bs.0 }, &mut x);
            }
            x
        };
        let fresh_guard = |b: &mut B, g: &Expr| {
            let mut x = b.fresh_expr(g.clone());
            if let Some(q) = &home {
                let mut bs = Binders::default();
                bs.visit_expr(&mut x);
                bs.0.extend(binders.0.iter().cloned());
                Qualify { qual: q, bound: &bs.0 }.visit_expr(&mut x);
            }
            x
        };
        let empty = b.e(ExprKind::Array(Vec::new()));
        let mut stmts = vec![b.var_stmt("$tl", empty)];
        let f = b.e(ExprKind::Bool(false));
        stmts.push(b.var_stmt("$dl", f));
        let tail = match &law.rhs {
            Some(rhs) => {
                // { if $g { lhs } else { rhs } } vs { rhs }: a failed guard runs
                // the right side twice, which is trivially equivalent.
                let lhs = fresh_block(&mut b, &law.body);
                let rhs1 = fresh_block(&mut b, rhs);
                let rhs2 = fresh_block(&mut b, rhs);
                let left = match &law.requires {
                    Some(r) => {
                        let g = fresh_guard(&mut b, r);
                        let else_ = b.bexpr(rhs1);
                        let ife = b.e(ExprKind::If(Box::new(g), lhs, Some(Box::new(else_))));
                        b.block(Vec::new(), ife)
                    }
                    None => lhs,
                };
                let probe_paths: Vec<Path> = probes
                    .iter()
                    .map(|o| match &home {
                        Some(q) => Path { qual: q.clone(), name: o.name.clone(), span: b.sp },
                        None => op_path(&b, e, o),
                    })
                    .collect();
                let ol = observe(&mut b, &record, &hf.name, &hnames, left, "$tl", None, "$dl", &probe_paths);
                let olp = b.pvar("$ol");
                stmts.push(b.let_(olp, ol));
                let empty = b.e(ExprKind::Array(Vec::new()));
                stmts.push(b.var_stmt("$tr", empty));
                let f = b.e(ExprKind::Bool(false));
                stmts.push(b.var_stmt("$dr", f));
                let or = observe(&mut b, &record, &hf.name, &hnames, rhs2, "$tr", None, "$dr", &probe_paths);
                let orp = b.pvar("$or");
                stmts.push(b.let_(orp, or));
                // Each side's observation: the handler's result (the side's
                // value with the probed state, or whatever an aborting handler
                // returned instead; a handler generic in the body's result
                // cannot forge a completed side's value) and the outer trace.
                let parts = vec![b.var("$ol"), b.var("$or"), b.var("$tl"), b.var("$tr")];
                b.tuple(parts)
            }
            None => {
                // v0.4-rc2 (Astra A7 / Fable B6): the verdict starts `false`
                // and only the law body itself, run to completion under the
                // handler, can make it `true`.
                let f = b.e(ExprKind::Bool(false));
                stmts.push(b.var_stmt("$ok", f));
                let body = fresh_block(&mut b, &law.body);
                let body = b.bexpr(body);
                let guard = law.requires.as_ref().map(|g| fresh_guard(&mut b, g));
                let checked = guarded(&mut b, guard, body);
                let side = b.block(Vec::new(), checked);
                let ol = observe(&mut b, &record, &hf.name, &hnames, side, "$tl", Some("$ok"), "$dl", &[]);
                let olp = b.pvar("$ol");
                stmts.push(b.let_(olp, ol));
                let ok = b.var("$ok");
                let done = b.var("$dl");
                let verdict = b.e(ExprKind::Binary(BinOp::And, Box::new(done), Box::new(ok)));
                let ol = b.var("$ol");
                let lhs = b.tuple(vec![verdict, ol]);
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
    /// Every value a method-style call `x.f(...)` could name, by `f`.
    dot: HashMap<String, Vec<ValueRef>>,
}

fn build_tables(r: &Resolved) -> Tables {
    let mut hidden: HashMap<(usize, String), DefId> = HashMap::new();
    for d in &r.defs {
        if d.kind == DefKind::Fn && d.name.starts_with(DEFAULT_PREFIX) {
            hidden.insert((d.module, d.name.clone()), d.id);
        }
    }
    let lookup = |m: usize, owner: &str| hidden.get(&(m, format!("{}{}", DEFAULT_PREFIX, owner))).copied();
    let mut t = Tables { fns: HashMap::new(), methods: HashMap::new(), ops: HashMap::new(), structs: HashMap::new(), names: HashMap::new(), hidden_names: hidden.iter().map(|((_, n), d)| (*d, n.clone())).collect(), dot: HashMap::new() };
    for sc in r.scopes.iter().chain(r.std_subs.iter().map(|(_, sc)| sc)) {
        for (n, v) in &sc.values {
            let e = t.dot.entry(n.clone()).or_default();
            if !e.contains(v) {
                e.push(*v);
            }
        }
    }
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
            // v0.4-rc2 (Fable F-M6): a method-style call whose name has exactly
            // one candidate in the program is a direct call of it (receiver
            // first), so it gets named and default arguments too.
            ExprKind::Field(_, name, _) => match self.t.dot.get(name).map(|c| c.as_slice()) {
                Some([ValueRef::Def(d)]) => match self.t.fns.get(d) {
                    Some(sig) if !sig.is_empty() => Callee::Sig(sig.clone(), name.clone()),
                    _ => Callee::Indirect("a method-style call `x.f(...)`"),
                },
                Some([ValueRef::Method(t, i)]) => match self.t.methods.get(&(*t, *i)) {
                    Some(sig) if !sig.is_empty() => Callee::Sig(sig.clone(), name.clone()),
                    _ => Callee::Indirect("a method-style call `x.f(...)`"),
                },
                _ => Callee::Indirect("a method-style call `x.f(...)` (whose target depends on the receiver's type)"),
            },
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
        // trivially pure). The caller binds the value filling the `lead`
        // slots (piped value, dot-call receiver) before these (Astra A9).
        // A `with` call keeps its call form, so its arguments stay in place.
        let sorted = order.windows(2).all(|w| w[0] < w[1]);
        let mut lets = Vec::new();
        if !sorted && !self.with_calls.contains(&call_id) && order.iter().any(|k| !slots[*k].as_ref().is_some_and(is_simple)) {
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
        args.extend(slots.into_iter().skip(lead).take(limit - lead).flatten());
        args.extend(overflow);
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

    /// Bind `slot` (the piped value or the receiver) first unless it is
    /// trivially pure, so it still evaluates before the arguments.
    fn bind_lead(&mut self, slot: &mut Expr, name: &str, lets: &mut Vec<Stmt>) {
        if is_simple(slot) {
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
                let mut lets = self.rewrite_call(f, args, lead, cid, span);
                if !lets.is_empty() {
                    // The piped value first, then the explicit arguments in
                    // source order, around the whole pipe.
                    self.bind_lead(lhs, "$pipe", &mut lets);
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
                // A method-style call's receiver fills the first parameter.
                let lead = usize::from(matches!(f.kind, ExprKind::Field(..)));
                let mut lets = self.rewrite_call(f, args, lead, cid, span);
                if let ExprKind::Field(recv, ..) = &mut f.kind {
                    if !lets.is_empty() {
                        self.bind_lead(recv, "$recv", &mut lets);
                    }
                }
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

/// Every `impl` of a trait with laws must have had exactly that trait's
/// laws expanded (Astra A6 / Fable B7): an impl whose trait name resolution
/// settled differently from law expansion is an error, never an impl
/// whose laws silently vanish.
fn check_impl_laws(r: &Resolved, s: &Sugar, diags: &mut Vec<Diagnostic>) {
    for imp in &r.impls {
        let Some(tid) = imp.trait_id else { continue };
        let ti = r.trait_(tid);
        let has_laws = ti.def.is_some_and(|d| matches!(&r.item(d).kind, ItemKind::Trait(t) if !t.laws.is_empty()));
        if !has_laws {
            continue;
        }
        let item = r.item(imp.def);
        let key = (r.def(imp.def).module, item.span);
        let expected = Some((ti.module, ti.name.clone()));
        if s.impl_traits.get(&key) != Some(&expected) {
            let trait_path = match &item.kind {
                ItemKind::Impl(i) => i.trait_name.to_text(),
                _ => ti.name.clone(),
            };
            diags.push(Diagnostic::error(
                "E_LAW_BINDING",
                r.def(imp.def).source,
                item.span,
                format!("The laws of `{}` could not be attached to this impl (its trait path could not be traced to one declaration before name resolution); name the trait through a `use` of its module (`use m`, then `impl m::{}[...]`).", trait_path, ti.name),
            ));
        }
    }
}

/// Rewrite every call and struct literal of every definition body into
/// positional, complete form, and add the dependency edges to the hidden
/// default functions.
pub(super) fn rewrite_calls(r: &mut Resolved, s: &mut Sugar, diags: &mut Vec<Diagnostic>) {
    check_impl_laws(r, s, diags);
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
