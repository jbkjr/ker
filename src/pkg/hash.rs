//! Sound 3-tier hashing over the real checked program.
//!
//! * **Tier 1, `ast_def_hash`**: the normalized syntactic hash of one
//!   definition, [`crate::hash::digest_program`]'s definition digest
//!   (binders become indices, spans and comments are ignored, other
//!   definitions are referenced by qualified name).
//! * **Tier 2, `abi_iface_hash`**: what a separately compiled caller can
//!   observe: the inferred type scheme with its effect row and bounds
//!   (type variables renamed canonically), `total`, may-diverge,
//!   `@fbip`/`@tco`/`@kernel`, contracts, and the `Owned | Borrowed`
//!   summary of each parameter; for types the ADT layout (constructor
//!   tags, field names and types); for effects and traits their headers.
//! * **Tier 3, `semantic_dep_hash`**: what compiling a definition consumes.
//!   It covers the definition's own Tier 1 hash, the Tier 2 hash of every
//!   callee, and the Tier 1 hash of every *specialized generic body* it
//!   consumes together with everything that body carries into the client:
//!   generic callees and private helpers, transitively. A non-generic
//!   callee's body is never part of a caller's Tier 3 hash, so editing a
//!   private non-generic body leaves downstream callers warm, while editing
//!   a private helper inside a specialized generic forces its specializing
//!   clients to rebuild (warm == clean).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use super::manifest::{NativePathKind, NativeSpec};
use super::HashBuf;
use crate::ast::*;
use crate::driver::Checked;
use crate::json::Json;
use crate::resolve::{DefId, DefInfo, DefKind, Res, Resolved, ValueRef};
use crate::types::{Scheme, Ty, TyCon, TyPrinter};

/// `Owned | Borrowed` summary of a parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ParamMode {
    /// The parameter may be retained: returned, stored, bound, captured or
    /// passed on to another function (or is a scalar passed by value).
    Owned,
    /// The body only inspects it: calls it, reads, compares, projects or
    /// destructures it, or passes it unchanged to a self-recursive call in
    /// the same position.
    Borrowed,
}

impl ParamMode {
    pub fn as_str(self) -> &'static str {
        match self {
            ParamMode::Owned => "Owned",
            ParamMode::Borrowed => "Borrowed",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThreeTier {
    pub ast_def_hash: String,
    pub abi_iface_hash: String,
    pub semantic_dep_hash: String,
}

/// Hashes of one definition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DefHashes {
    /// `kind:qualified`, unique within a program.
    pub key: String,
    pub qualified: String,
    pub kind: &'static str,
    pub is_pub: bool,
    pub is_generic: bool,
    pub tiers: ThreeTier,
}

/// Which modules of a checked program make up one package.
#[derive(Clone, Debug, Default)]
pub struct PackageScope {
    pub name: String,
    /// Module indices (into `Resolved::modules`) owned by the package.
    pub modules: BTreeSet<usize>,
    /// The subset whose `pub` items are the package's exports (library
    /// modules; a binary's entry module exports nothing).
    pub export_modules: BTreeSet<usize>,
    /// Impls have no `pub` flag, but their associated type bindings are
    /// visible to clients through the module's interface template.
    pub assoc_impls: BTreeSet<DefId>,
}

impl PackageScope {
    /// Every non-std module whose path starts with `name`, plus the entry
    /// module when `include_entry` (a binary's `main.ker`).
    pub fn by_prefix(c: &Checked, name: &str, include_entry: bool) -> PackageScope {
        let mut s = PackageScope { name: name.to_string(), ..Default::default() };
        for (i, m) in c.resolved.modules.iter().enumerate() {
            if m.is_std() {
                continue;
            }
            if m.path.first().map(|p| p == name).unwrap_or(false) {
                s.modules.insert(i);
                s.export_modules.insert(i);
            } else if include_entry && m.source == c.entry {
                s.modules.insert(i);
            }
        }
        for imp in &c.resolved.impls {
            if s.export_modules.contains(&imp.module) && matches!(&c.resolved.item(imp.def).kind, ItemKind::Impl(i) if !i.assoc_types.is_empty()) {
                s.assoc_impls.insert(imp.def);
            }
        }
        s
    }

    pub fn owns(&self, d: &DefInfo) -> bool {
        self.modules.contains(&d.module)
    }

    pub fn exports(&self, d: &DefInfo) -> bool {
        self.export_modules.contains(&d.module) && (d.is_pub || self.assoc_impls.contains(&d.id)) && !matches!(d.kind, DefKind::Test | DefKind::Prop)
    }
}

/// Computes and memoizes the three tiers over one checked program.
pub struct HashEngine<'c> {
    pub c: &'c Checked,
    digests: crate::hash::Digests,
    abi: HashMap<DefId, String>,
    keys: HashMap<DefId, String>,
    /// v0.4: `Owned | Borrowed` summaries from the real LIR borrow
    /// inference, overriding the AST walk where the LIR is available.
    lir_modes: HashMap<DefId, Vec<ParamMode>>,
}

fn vis_tag(d: &DefInfo) -> &'static str {
    match d.vis {
        crate::ast::Visibility::Pub => "pub",
        crate::ast::Visibility::PubPkg => "pub(pkg)",
        crate::ast::Visibility::Private => if d.is_pub { "pub" } else { "priv" },
    }
}

impl<'c> HashEngine<'c> {
    pub fn new(c: &'c Checked) -> HashEngine<'c> {
        let digests = crate::hash::digest_program(&c.resolved);
        let mut keys = HashMap::new();
        let mut used: HashMap<String, usize> = HashMap::new();
        for d in &c.resolved.defs {
            let base = format!("{}:{}", d.kind.as_str(), d.qualified);
            let n = used.entry(base.clone()).or_insert(0);
            let key = if *n == 0 { base.clone() } else { format!("{}#{}", base, n) };
            *n += 1;
            keys.insert(d.id, key);
        }
        HashEngine { c, digests, abi: HashMap::new(), keys, lir_modes: HashMap::new() }
    }

    /// Use these LIR borrow summaries for [`Self::param_modes`].
    pub fn with_lir_modes(mut self, modes: &[(DefId, Vec<ParamMode>)]) -> HashEngine<'c> {
        self.lir_modes = modes.iter().cloned().collect();
        self.abi.clear();
        self
    }

    fn r(&self) -> &'c Resolved {
        &self.c.resolved
    }

    /// Stable `kind:qualified` key of a definition.
    pub fn key(&self, d: DefId) -> &str {
        &self.keys[&d]
    }

    pub fn def_by_key(&self, key: &str) -> Option<DefId> {
        self.keys.iter().find(|(_, k)| k.as_str() == key).map(|(d, _)| *d)
    }

    /// Tier 1.
    pub fn ast_def_hash(&self, d: DefId) -> String {
        format!("sha256:{}", self.digests.def_digest(d))
    }

    /// Does the definition's body get specialized into its callers? True
    /// for value definitions whose type scheme quantifies over type or
    /// effect variables, and for methods of generic impls.
    pub fn is_generic(&self, d: DefId) -> bool {
        let r = self.r();
        let di = r.def(d);
        if !matches!(di.kind, DefKind::Fn | DefKind::ImplMethod) {
            return false;
        }
        if self.c.typed.schemes.get(&d).map(|s| !s.kinds.is_empty()).unwrap_or(false) {
            return true;
        }
        di.kind == DefKind::ImplMethod
            && r.impls
                .iter()
                .find(|i| i.methods.iter().any(|(_, m)| *m == d))
                .and_then(|i| self.c.typed.impl_heads.get(&i.id))
                .map(|s| !s.kinds.is_empty())
                .unwrap_or(false)
    }

    /// The inferred scheme with canonical type-variable names
    /// (`t0`, `t1`, ...), its effect row and its bounds.
    pub fn normalized_scheme(&self, d: DefId) -> String {
        let r = self.r();
        let typed = &self.c.typed;
        match typed.schemes.get(&d) {
            Some(sc) => scheme_text(r, &typed.subst, sc),
            None => match typed.def_types.get(&d) {
                Some(t) => TyPrinter::new(r, &typed.subst).with_hidden_labels().ty(t),
                None => String::new(),
            },
        }
    }

    /// `Owned | Borrowed` per parameter of a function definition.
    pub fn param_modes(&self, d: DefId) -> Vec<ParamMode> {
        if let Some(m) = self.lir_modes.get(&d) {
            return m.clone();
        }
        let r = self.r();
        let Some(f) = r.fn_decl(d) else { return Vec::new() };
        let param_tys: Vec<Option<Ty>> = match self.c.typed.schemes.get(&d).map(|s| &s.ty) {
            Some(Ty::Fn(ps, _, _)) => ps.iter().cloned().map(Some).collect(),
            _ => vec![None; f.params.len()],
        };
        let mut w = ModeWalker { r, me: d, params: f.params.iter().map(|p| (p.pat.is_none()).then_some(p.id)).collect(), owned: vec![false; f.params.len()], in_lambda: 0 };
        w.block(&f.body, Ctx::Consume);
        f.params
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let scalar = matches!(param_tys.get(i), Some(Some(Ty::Con(c, a))) if a.is_empty() && (c.is_numeric() || matches!(c, TyCon::Bool | TyCon::Unit)));
                if scalar || p.pat.is_some() || w.owned[i] {
                    ParamMode::Owned
                } else {
                    ParamMode::Borrowed
                }
            })
            .collect()
    }

    /// Tier 2.
    pub fn abi_iface_hash(&mut self, d: DefId) -> String {
        if let Some(h) = self.abi.get(&d) {
            return h.clone();
        }
        let h = self.compute_abi(d);
        self.abi.insert(d, h.clone());
        h
    }

    fn compute_abi(&self, d: DefId) -> String {
        let r = self.r();
        let di = r.def(d);
        let mut h = HashBuf::new("ker.abi/v1");
        h.str(di.kind.as_str()).str(&di.qualified).str(vis_tag(di));
        let item = &r.modules[di.module].ast.items[di.item];
        match di.kind {
            DefKind::Fn | DefKind::ImplMethod | DefKind::Let => {
                // v1.2 Wave 3: an extern's C symbol is part of its ABI.
                if let Some(sym) = r.fn_decl(d).and_then(|f| f.c_symbol()) {
                    h.str("extern").str(sym);
                }
                h.str(&self.normalized_scheme(d));
                h.bool(self.is_generic(d));
                h.bool(self.c.typed.div_reasons.contains_key(&d));
                if let Some(f) = r.fn_decl(d) {
                    h.bool(f.is_total);
                    let mut attrs: Vec<String> = f.attrs.iter().map(|a| a.to_text()).collect();
                    attrs.sort();
                    h.u64(attrs.len() as u64);
                    for a in &attrs {
                        h.str(a);
                    }
                    h.u64(f.contracts.len() as u64);
                    for k in &f.contracts {
                        h.str(k.kind.as_str()).str(&crate::fmt::expr_to_string(&k.expr));
                    }
                    let modes = self.param_modes(d);
                    h.u64(modes.len() as u64);
                    for m in modes {
                        h.str(m.as_str());
                    }
                }
            }
            DefKind::Type => {
                if let Some(t) = di.type_id {
                    let ti = &r.types[t.index()];
                    h.u64(ti.params.len() as u64).bool(ti.opaque).bool(ti.is_struct);
                    let mut derives = ti.derives.clone();
                    derives.sort();
                    for x in &derives {
                        h.str(x);
                    }
                    h.u64(ti.ctors.len() as u64);
                    for c in &ti.ctors {
                        let ci = r.ctor(*c);
                        h.u64(ci.tag as u64).str(&ci.name).u64(ci.fields.len() as u64);
                        for (i, f) in ci.fields.iter().enumerate() {
                            let fname = ci.field_names.as_ref().and_then(|n| n.get(i)).cloned().unwrap_or_default();
                            h.str(&fname).str(&crate::fmt::type_to_string(f));
                        }
                    }
                }
            }
            DefKind::Effect => {
                if let Some(e) = di.effect_id {
                    let ei = r.effect(e);
                    h.str(&ei.label).u64(ei.params.len() as u64).bool(ei.is_cap);
                    for o in &ei.ops {
                        h.str(&op_sig_text(r.op(*o).kind, &r.op(*o).sig));
                    }
                }
            }
            DefKind::Trait => {
                if let Some(t) = di.trait_id {
                    let ti = r.trait_(t);
                    h.str(&ti.param);
                    for s in &ti.supertraits {
                        h.str(&r.trait_(*s).name);
                    }
                    for a in &ti.assoc_types {
                        h.str(a);
                    }
                    for m in &ti.methods {
                        h.str(&op_sig_text(OpMod::Plain, m)).bool(m.is_total).bool(m.default_body.is_some());
                    }
                }
            }
            DefKind::Alias => {
                if let ItemKind::Alias(a) = &item.kind {
                    h.str(&a.params.join(",")).str(&crate::fmt::type_to_string(&a.ty));
                } else if let ItemKind::Row(ra) = &item.kind {
                    h.str("row").str(&ra.params.join(",")).str(&crate::fmt::row_to_string(&ra.row));
                }
            }
            DefKind::Impl => {
                if let ItemKind::Impl(i) = &item.kind {
                    h.str(&i.trait_name.to_text()).str(&crate::fmt::type_to_string(&i.ty));
                    for b in &i.bounds {
                        h.str(&b.trait_name.to_text()).str(&crate::fmt::type_to_string(&b.ty));
                    }
                    for m in &i.methods {
                        h.str(&m.name);
                    }
                    if !i.assoc_types.is_empty() {
                        // The impl digest encodes the sorted bindings with
                        // resolved types and canonical variables. Method
                        // bodies have their own digests and are excluded.
                        h.str("assoc").str(self.digests.def_digest(d));
                    }
                }
            }
            DefKind::Test | DefKind::Prop => {}
        }
        h.digest()
    }

    /// Tier 3.
    pub fn semantic_dep_hash(&mut self, d: DefId) -> String {
        let r = self.r();
        let graph = r.graph_with_dispatch();
        let mut parts: BTreeMap<String, String> = BTreeMap::new();
        parts.insert("self".into(), self.ast_def_hash(d));
        // A generic definition's own identity, as consumed by specializing
        // clients, includes everything its body carries along.
        let start_in_template = self.is_generic(d);
        let mut work: Vec<(DefId, bool)> = graph.deps(d).iter().map(|x| (*x, start_in_template)).collect();
        let mut seen: HashSet<(DefId, bool)> = HashSet::new();
        while let Some((x, in_template)) = work.pop() {
            if x == d || !seen.insert((x, in_template)) {
                continue;
            }
            let key = self.key(x).to_string();
            let abi = self.abi_iface_hash(x);
            parts.insert(format!("abi:{}", key), abi);
            let xi = r.def(x);
            let carries_body = self.is_generic(x) || (in_template && !xi.is_pub && xi.kind.is_value());
            if carries_body {
                parts.insert(format!("body:{}", key), self.ast_def_hash(x));
                work.extend(graph.deps(x).iter().map(|y| (*y, true)));
            }
        }
        let mut h = HashBuf::new("ker.semantic/v1");
        h.u64(parts.len() as u64);
        for (k, v) in &parts {
            h.str(k).str(v);
        }
        h.digest()
    }

    pub fn tiers(&mut self, d: DefId) -> ThreeTier {
        ThreeTier { ast_def_hash: self.ast_def_hash(d), abi_iface_hash: self.abi_iface_hash(d), semantic_dep_hash: self.semantic_dep_hash(d) }
    }

    pub fn def_hashes(&mut self, d: DefId) -> DefHashes {
        let di = self.r().def(d);
        DefHashes { key: self.key(d).to_string(), qualified: di.qualified.clone(), kind: di.kind.as_str(), is_pub: di.is_pub, is_generic: self.is_generic(d), tiers: self.tiers(d) }
    }
}

fn scheme_text(r: &Resolved, subst: &crate::types::Subst, sc: &Scheme) -> String {
    let names: Vec<String> = (0..sc.kinds.len()).map(|i| format!("t{}", i)).collect();
    let mut pr = TyPrinter::new(r, subst).with_gen_names(names).with_hidden_labels();
    let mut s = match &sc.ty {
        Ty::Fn(params, ret, row) => {
            let ps: Vec<String> = params.iter().map(|t| pr.ty(t)).collect();
            format!("({}) -> {} ! {}", ps.join(", "), pr.ty(ret), pr.row(row))
        }
        t => pr.ty(t),
    };
    let mut bounds: Vec<String> = sc.bounds.iter().map(|(t, b)| format!("{}[{}]", r.trait_(*t).name, pr.ty(b))).collect();
    bounds.extend(sc.preds.iter().map(|p| match p {
        crate::types::Pred::Carries(a, b) => format!("Carries[{}, {}]", pr.ty(a), pr.ty(b)),
        p => format!("{}[{}]", p.name(), pr.ty(p.subject())),
    }));
    bounds.sort();
    if !bounds.is_empty() {
        s.push_str(" where ");
        s.push_str(&bounds.join(", "));
    }
    s
}

/// `ctl name(T, U) -> R ! row` for an operation of kind `kind`, or for a
/// trait method, which is called like a function and so is `plain`.
pub fn op_sig_text(kind: OpMod, sig: &OpSig) -> String {
    let ps: Vec<String> = sig.params.iter().map(|(_, t)| crate::fmt::type_to_string(t)).collect();
    let mut s = format!("{} {}({}) -> {}", kind.kind_name(), sig.name, ps.join(", "), crate::fmt::type_to_string(&sig.ret));
    if let Some(row) = &sig.row {
        let mut labels: Vec<String> = row.labels.iter().map(|l| l.name.to_text()).collect();
        labels.sort();
        s.push_str(&format!(" ! {{{}{}}}", labels.join(", "), row.rest.as_ref().map(|r| format!(" | {}", r)).unwrap_or_default()));
    }
    s
}

// ---------------------------------------------------------------------------
// Owned | Borrowed summary

#[derive(Clone, Copy, PartialEq, Eq)]
enum Ctx {
    Borrow,
    Consume,
}

struct ModeWalker<'r> {
    r: &'r Resolved,
    me: DefId,
    params: Vec<Option<NodeId>>,
    owned: Vec<bool>,
    in_lambda: u32,
}

impl<'r> ModeWalker<'r> {
    fn param_index(&self, e: &Expr) -> Option<usize> {
        let ExprKind::Var(_) = &e.kind else { return None };
        match self.r.res.get(&e.id) {
            Some(Res::Local(l)) => self.params.iter().position(|p| *p == Some(l.0)),
            _ => None,
        }
    }

    fn is_self(&self, callee: &Expr) -> bool {
        matches!(self.r.res.get(&callee.id), Some(Res::Value(ValueRef::Def(d))) if *d == self.me)
    }

    fn call(&mut self, callee: &Expr, args: &[&Expr]) {
        let self_call = self.is_self(callee);
        self.expr(callee, Ctx::Borrow);
        for (i, a) in args.iter().enumerate() {
            let pass_through = self_call && self.param_index(a) == Some(i);
            self.expr(a, if pass_through { Ctx::Borrow } else { Ctx::Consume });
        }
    }

    fn block(&mut self, b: &Block, ctx: Ctx) {
        for s in &b.stmts {
            self.stmt(s);
        }
        if let Some(t) = &b.tail {
            self.expr(t, ctx);
        }
    }

    fn stmt(&mut self, s: &Stmt) {
        match s {
            Stmt::Let { pat, value, .. } => {
                let ctx = if matches!(pat.kind, PatKind::Var(_) | PatKind::As(..)) { Ctx::Consume } else { Ctx::Borrow };
                self.expr(value, ctx);
            }
            Stmt::With { expr, .. } => self.expr(expr, Ctx::Consume),
            Stmt::Fn(f) => {
                self.in_lambda += 1;
                self.block(&f.body, Ctx::Consume);
                self.in_lambda -= 1;
            }
            Stmt::Expr(e) => self.expr(e, Ctx::Borrow),
            Stmt::Var { value, .. } => self.expr(value, Ctx::Consume),
            Stmt::Assign { target, value, .. } => {
                for seg in &target.segs {
                    if let PlaceSeg::Index(i) = seg {
                        self.expr(i, Ctx::Borrow);
                    }
                }
                self.expr(value, Ctx::Consume);
            }
        }
    }

    fn expr(&mut self, e: &Expr, ctx: Ctx) {
        if let Some(i) = self.param_index(e) {
            if ctx == Ctx::Consume || self.in_lambda > 0 {
                self.owned[i] = true;
            }
            return;
        }
        match &e.kind {
            ExprKind::Int(_)
            | ExprKind::BigInt(_)
            | ExprKind::Float(_)
            | ExprKind::Str(_)
            | ExprKind::Bool(_)
            | ExprKind::Unit
            | ExprKind::Var(_)
            | ExprKind::Ctor(_)
            | ExprKind::Hole(_)
            | ExprKind::Break
            | ExprKind::Continue
            | ExprKind::Placeholder => {}
            ExprKind::Call(f, args) => {
                if matches!(f.kind, ExprKind::Ctor(_)) {
                    for a in args {
                        self.expr(a, Ctx::Consume);
                    }
                } else {
                    let args: Vec<&Expr> = args.iter().collect();
                    self.call(f, &args);
                }
            }
            ExprKind::Binary(BinOp::Pipe, ..) => {
                if let Some((f, args)) = e.call_parts() {
                    self.call(f, &args);
                }
            }
            ExprKind::Binary(_, l, r) => {
                self.expr(l, Ctx::Borrow);
                self.expr(r, Ctx::Borrow);
            }
            ExprKind::Unary(_, x) | ExprKind::Field(x, ..) | ExprKind::Assert(x) => self.expr(x, Ctx::Borrow),
            ExprKind::Index(a, i) => {
                self.expr(a, Ctx::Borrow);
                self.expr(i, Ctx::Borrow);
            }
            ExprKind::Lambda(_, body) => {
                self.in_lambda += 1;
                self.block(body, Ctx::Consume);
                self.in_lambda -= 1;
            }
            ExprKind::If(c, then, els) => {
                self.expr(c, Ctx::Borrow);
                self.block(then, ctx);
                if let Some(x) = els {
                    self.expr(x, ctx);
                }
            }
            ExprKind::Match(scrut, arms) => {
                self.expr(scrut, Ctx::Borrow);
                for a in arms {
                    if let Some(g) = &a.guard {
                        self.expr(g, Ctx::Borrow);
                    }
                    self.expr(&a.body, ctx);
                }
            }
            ExprKind::Handle(body, h) => {
                self.expr(body, ctx);
                if let Some((_, _, init)) = &h.state {
                    self.expr(init, Ctx::Consume);
                }
                if let Some((_, x)) = &h.ret {
                    self.expr(x, Ctx::Consume);
                }
                for c in &h.clauses {
                    self.expr(&c.body, Ctx::Consume);
                }
                if let Some(f) = &h.finally {
                    self.expr(&f.body, Ctx::Consume);
                }
            }
            ExprKind::Block(b) => self.block(b, ctx),
            ExprKind::Record(fs) => {
                for f in fs {
                    self.expr(&f.value, Ctx::Consume);
                }
            }
            ExprKind::RecordUpdate(base, fs) => {
                self.expr(base, Ctx::Consume);
                for f in fs {
                    self.expr(&f.value, Ctx::Consume);
                }
            }
            ExprKind::Array(xs) | ExprKind::Tuple(xs) | ExprKind::Resume(xs) => {
                for x in xs {
                    self.expr(x, Ctx::Consume);
                }
            }
            ExprKind::Ascribe(x, _) => self.expr(x, ctx),
            ExprKind::Interp(parts) => {
                for p in parts {
                    if let InterpPart::Expr { expr, .. } = p {
                        self.expr(expr, Ctx::Borrow);
                    }
                }
            }
            ExprKind::For { iter, body, .. } => {
                self.expr(iter, Ctx::Borrow);
                self.block(body, Ctx::Borrow);
            }
            ExprKind::While { cond, body } => {
                self.expr(cond, Ctx::Borrow);
                self.block(body, Ctx::Borrow);
            }
            ExprKind::Return(x) => {
                if let Some(x) = x {
                    self.expr(x, Ctx::Consume);
                }
            }
            ExprKind::Try(x) => self.expr(x, Ctx::Consume),
            ExprKind::StructLit { base, fields, .. } => {
                if let Some(b) = base {
                    self.expr(b, Ctx::Consume);
                }
                for f in fields {
                    self.expr(&f.value, Ctx::Consume);
                }
            }
            ExprKind::Dict(kvs) => {
                for (k, v) in kvs {
                    self.expr(k, Ctx::Consume);
                    self.expr(v, Ctx::Consume);
                }
            }
            ExprKind::NamedArg { value, .. } => self.expr(value, ctx),
            ExprKind::Comprehension { body, .. } => self.expr(body, ctx),
        }
    }
}

// ---------------------------------------------------------------------------
// Package reports

/// Hashes of every definition of a package plus the package-level hashes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HashReport {
    pub package: String,
    /// Sorted by key.
    pub defs: Vec<DefHashes>,
    /// Over the Tier 2 hashes of the package's exports.
    pub abi_iface_hash: String,
    /// Over the Tier 3 hashes of all the package's definitions: the
    /// package's staleness key.
    pub semantic_dep_hash: String,
    /// The LIR borrow summaries the hashes were computed with.
    pub lir_modes: Vec<(DefId, Vec<ParamMode>)>,
}

impl HashReport {
    pub fn get(&self, qualified: &str) -> Option<&DefHashes> {
        self.defs.iter().find(|d| d.qualified == qualified)
    }

    /// `ker hash --json` (schema version 2).
    pub fn to_json(&self) -> Json {
        let defs: Vec<Json> = self
            .defs
            .iter()
            .map(|d| {
                Json::obj()
                    .with("def", d.qualified.as_str())
                    .with("kind", d.kind)
                    .with("pub", d.is_pub)
                    .with("generic", d.is_generic)
                    .with("ast_def_hash", d.tiers.ast_def_hash.as_str())
                    .with("abi_iface_hash", d.tiers.abi_iface_hash.as_str())
                    .with("semantic_dep_hash", d.tiers.semantic_dep_hash.as_str())
            })
            .collect();
        Json::obj()
            .with("schema_version", 2i64).with("protocol", crate::json::PROTOCOL_VERSION)
            .with("tool", "ker hash")
            .with("package", self.package.as_str())
            .with("abi_iface_hash", self.abi_iface_hash.as_str())
            .with("semantic_dep_hash", self.semantic_dep_hash.as_str())
            .with("defs", Json::Array(defs))
    }
}

/// Hash every definition the package owns (with the default `reference`
/// numerical backend).
pub fn hash_package(c: &Checked, scope: &PackageScope) -> HashReport {
    hash_package_with_numerical(c, scope, super::manifest::NumericalBackend::Reference)
}

/// Hash every definition the package owns, pinning the package-level
/// `semantic_dep_hash` to the `[numerical] backend` in `ker.toml`.
pub fn hash_package_with_numerical(c: &Checked, scope: &PackageScope, numerical: super::manifest::NumericalBackend) -> HashReport {
    let lir_modes = super::kiface::lir_param_modes(c, scope);
    let mut eng = HashEngine::new(c).with_lir_modes(&lir_modes);
    let owned: Vec<DefId> = c.resolved.defs.iter().filter(|d| scope.owns(d)).map(|d| d.id).collect();
    let mut pairs: Vec<(DefId, DefHashes)> = owned.iter().map(|d| (*d, eng.def_hashes(*d))).collect();
    pairs.sort_by(|a, b| a.1.key.cmp(&b.1.key));
    let mut abi = HashBuf::new("ker.pkg.abi/v1");
    abi.str(&scope.name);
    let mut sem = HashBuf::new("ker.pkg.semantic/v1");
    sem.str(&scope.name);
    for (id, d) in &pairs {
        if scope.exports(c.resolved.def(*id)) {
            abi.str(&d.key).str(&d.tiers.abi_iface_hash);
        }
        sem.str(&d.key).str(&d.tiers.semantic_dep_hash);
    }
    // Astra rc2 B1: `pub use` re-exports are part of what clients compile
    // against (`dep::answer` may exist only through one), but no definition
    // carries them. Each module's re-exports, in source order.
    let mut modules: Vec<usize> = scope.modules.iter().copied().collect();
    modules.sort_by_key(|m| c.resolved.modules[*m].path.join("::"));
    // Astra rc3 B1: the set of importable modules is part of the interface,
    // including modules with no declarations at all (an empty
    // `src/empty.ker` is still `use dep::empty`-able, and removing it breaks
    // that import). The `.kiface` carries one template per exported module,
    // so a warm reuse must never survive a change to that set.
    for mi in &modules {
        sem.str("module").str(&c.resolved.modules[*mi].path.join("::")).bool(scope.export_modules.contains(mi));
    }
    for mi in modules {
        let m = &c.resolved.modules[mi];
        for item in &m.ast.items {
            if let crate::ast::ItemKind::Use(u) = &item.kind {
                if u.vis != crate::ast::Visibility::Private {
                    let items: Vec<&str> = u.items.iter().map(|(n, _)| n.as_str()).collect();
                    sem.str("reexport").str(&m.path.join("::")).str(&format!("{:?}", u.vis)).str(&u.path.join("::")).str(&items.join(","));
                }
            }
        }
    }
    sem.str("numerical").str(&numerical_pin(numerical));
    // v1.2 Wave 3: the foreign surface (externs, handle types) is ABI; the
    // package's C digest and trust certificates decide its clients' rows.
    let (externs, types) = super::kiface::foreign_parts(c, scope);
    super::kiface::hash_foreign(&mut abi, &externs, &types);
    if !externs.is_empty() {
        let policy = &c.resolved.foreign.policy;
        sem.str("native").str(policy.native.get(&scope.name).map(String::as_str).unwrap_or(""));
        for (p, rec) in &policy.trust {
            if *p == scope.name {
                sem.str("trust").str(&rec.wrapper).str(&rec.symbol).str(&rec.foreign_lib_digest).str(&rec.source_digest).bool(rec.thread_safe);
            }
        }
    }
    let defs = pairs.into_iter().map(|(_, d)| d).collect();
    HashReport { package: scope.name.clone(), defs, abi_iface_hash: abi.digest(), semantic_dep_hash: sem.digest(), lir_modes }
}

/// v0.8: the digest that pins a package build to its `[numerical] backend`
/// (part of the build fingerprint and recorded in the `.kiface`): a
/// different backend runs fast contractions in a different order, so it
/// never reuses another backend's artifacts.
pub fn numerical_pin(b: super::manifest::NumericalBackend) -> String {
    let mut h = HashBuf::new("ker.numerical/v1");
    h.str(b.as_str());
    h.digest()
}

// ---------------------------------------------------------------------------
// Native (`[native]`) inputs

/// One C input file: its path relative to the package root and the
/// `sha256:` digest of its bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeFileDigest {
    pub path: String,
    pub digest: String,
}

/// Platform-specific `[native.<os>]` inputs, hashed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NativePlatformDigest {
    pub c_sources: Vec<NativeFileDigest>,
    pub headers: Vec<NativeFileDigest>,
    pub include_dirs: Vec<String>,
    pub libs: Vec<String>,
    pub pkg_config: Vec<String>,
    pub frameworks: Vec<String>,
    pub homebrew: Vec<String>,
}

impl NativePlatformDigest {
    pub fn is_empty(&self) -> bool {
        self.c_sources.is_empty()
            && self.headers.is_empty()
            && self.include_dirs.is_empty()
            && self.libs.is_empty()
            && self.pkg_config.is_empty()
            && self.frameworks.is_empty()
            && self.homebrew.is_empty()
    }

    pub fn to_json(&self) -> Json {
        let files = |v: &[NativeFileDigest]| Json::Array(v.iter().map(|f| Json::obj().with("path", f.path.as_str()).with("digest", f.digest.as_str())).collect());
        let strs = |v: &[String]| Json::Array(v.iter().map(|s| Json::from(s.as_str())).collect());
        Json::obj()
            .with("c_sources", files(&self.c_sources))
            .with("headers", files(&self.headers))
            .with("include_dirs", strs(&self.include_dirs))
            .with("libs", strs(&self.libs))
            .with("pkg_config", strs(&self.pkg_config))
            .with("frameworks", strs(&self.frameworks))
            .with("homebrew", strs(&self.homebrew))
    }
}

/// Everything a package's `[native]` table (and its `[native.macos]` /
/// `[native.linux]` subtables) feeds the C toolchain, hashed portably.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeDigest {
    /// In declaration order.
    pub c_sources: Vec<NativeFileDigest>,
    pub headers: Vec<NativeFileDigest>,
    /// Every regular file under the include directories and every header
    /// beside a C source (what `#include` can reach inside the package),
    /// sorted by path.
    pub include_files: Vec<NativeFileDigest>,
    pub include_dirs: Vec<String>,
    pub libs: Vec<String>,
    pub pkg_config: Vec<String>,
    /// Hashed `[native.macos]` subtable (always hashed, even on Linux).
    pub macos: NativePlatformDigest,
    /// Hashed `[native.linux]` subtable (always hashed, even on macOS).
    pub linux: NativePlatformDigest,
    /// Over all of the above (`ker.native/v1`, portable across macOS and Linux).
    pub digest: String,
}

/// Resolve a `[native]` path inside `pkg_dir`, refusing anything that is
/// not exactly a regular file (an existing directory for
/// [`NativePathKind::IncludeDir`]) inside the package: a malformed or
/// escaping path (re-checked here, since a [`NativeSpec`] can be built
/// without the manifest parser), a symlink anywhere on the way
/// (`E_TREE_SYMLINK`), a missing file (`E_NATIVE_MISSING`) and anything that
/// resolves outside the package root (`E_NATIVE_PATH_ESCAPE`).
pub fn resolve_native_path(pkg_dir: &std::path::Path, rel: &str, kind: NativePathKind) -> super::PkgResult<std::path::PathBuf> {
    use super::PkgError;
    if let Err((code, why)) = super::manifest::check_native_path(rel, kind) {
        return Err(PkgError::new(code, format!("[native].{}: {}", kind.key(), why)));
    }
    let mut cur = pkg_dir.to_path_buf();
    for seg in rel.split('/') {
        cur.push(seg);
        match std::fs::symlink_metadata(&cur) {
            Ok(m) if m.file_type().is_symlink() => {
                return Err(PkgError::new("E_TREE_SYMLINK", format!("{} is a symlink; [native] inputs must be regular files inside the package", cur.display())));
            }
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Err(PkgError::new("E_NATIVE_MISSING", format!("[native].{} names `{}`, which does not exist in the package", kind.key(), rel)));
            }
            Err(e) => return Err(PkgError::new("E_IO", format!("{}: {}", cur.display(), e))),
        }
    }
    let meta = std::fs::symlink_metadata(&cur).map_err(|e| PkgError::new("E_IO", format!("{}: {}", cur.display(), e)))?;
    let shape_ok = match kind {
        NativePathKind::IncludeDir => meta.is_dir(),
        NativePathKind::CSource | NativePathKind::Header => meta.is_file(),
    };
    if !shape_ok {
        let want = if kind == NativePathKind::IncludeDir { "a directory" } else { "a regular file" };
        return Err(PkgError::new("E_NATIVE_INVALID", format!("[native].{}: `{}` is not {}", kind.key(), rel, want)));
    }
    let root = pkg_dir.canonicalize().map_err(|e| PkgError::new("E_IO", format!("{}: {}", pkg_dir.display(), e)))?;
    let canon = cur.canonicalize().map_err(|e| PkgError::new("E_IO", format!("{}: {}", cur.display(), e)))?;
    if !canon.starts_with(&root) {
        return Err(PkgError::new("E_NATIVE_PATH_ESCAPE", format!("[native].{}: `{}` resolves outside the package root {}", kind.key(), rel, root.display())));
    }
    Ok(cur)
}

fn native_file_digest(path: &std::path::Path, rel: &str) -> super::PkgResult<NativeFileDigest> {
    let bytes = super::read_input(path).map_err(|e| super::PkgError::new("E_IO", format!("{}: {}", path.display(), e)))?;
    Ok(NativeFileDigest { path: rel.to_string(), digest: super::digest_of(&bytes) })
}

/// Every regular file under `dir` (keyed by its path relative to
/// `pkg_dir`), refusing symlinks; with `only_headers`, `.h` files only.
fn collect_native_dir(pkg_dir: &std::path::Path, dir: &std::path::Path, recursive: bool, only_headers: bool, out: &mut BTreeMap<String, std::path::PathBuf>) -> super::PkgResult<()> {
    use super::PkgError;
    if !super::input_allowed(dir) {
        return Err(PkgError::new("E_IO", format!("{}: outside the authorized workspace", dir.display())));
    }
    let rd = std::fs::read_dir(dir).map_err(|e| PkgError::new("E_IO", format!("{}: {}", dir.display(), e)))?;
    for entry in rd {
        let entry = entry.map_err(|e| PkgError::new("E_IO", format!("{}: {}", dir.display(), e)))?;
        let name = entry.file_name().to_string_lossy().to_string();
        if dir == pkg_dir && (name.starts_with('.') || super::lock::is_skipped_root_dir(&name) || name == super::lock::LOCK_FILE) {
            continue;
        }
        let path = entry.path();
        let meta = std::fs::symlink_metadata(&path).map_err(|e| PkgError::new("E_IO", format!("{}: {}", path.display(), e)))?;
        if meta.file_type().is_symlink() {
            return Err(PkgError::new("E_TREE_SYMLINK", format!("{} is a symlink; [native] include directories must hold only regular files", path.display())));
        }
        if meta.is_dir() {
            if recursive && !name.starts_with('.') {
                collect_native_dir(pkg_dir, &path, recursive, only_headers, out)?;
            }
        } else if meta.is_file() && (!only_headers || name.ends_with(".h")) {
            let rel: Vec<String> = path.strip_prefix(pkg_dir).unwrap_or(&path).components().map(|c| c.as_os_str().to_string_lossy().to_string()).collect();
            out.insert(rel.join("/"), path);
        }
    }
    Ok(())
}

fn scan_native_paths(
    pkg_dir: &std::path::Path,
    c_sources_in: &[String],
    headers_in: &[String],
    include_dirs_in: &[String],
    reachable: &mut BTreeMap<String, std::path::PathBuf>,
    scanned_dirs: &mut std::collections::BTreeSet<std::path::PathBuf>,
) -> super::PkgResult<(Vec<NativeFileDigest>, Vec<NativeFileDigest>)> {
    let mut c_sources = Vec::new();
    for rel in c_sources_in {
        let path = resolve_native_path(pkg_dir, rel, NativePathKind::CSource)?;
        c_sources.push(native_file_digest(&path, rel)?);
        if let Some(parent) = path.parent() {
            if scanned_dirs.insert(parent.to_path_buf()) {
                collect_native_dir(pkg_dir, parent, true, false, reachable)?;
            }
        }
    }
    let mut headers = Vec::new();
    for rel in headers_in {
        let path = resolve_native_path(pkg_dir, rel, NativePathKind::Header)?;
        headers.push(native_file_digest(&path, rel)?);
        if let Some(parent) = path.parent() {
            if scanned_dirs.insert(parent.to_path_buf()) {
                collect_native_dir(pkg_dir, parent, true, false, reachable)?;
            }
        }
    }
    for rel in include_dirs_in {
        let path = resolve_native_path(pkg_dir, rel, NativePathKind::IncludeDir)?;
        if scanned_dirs.insert(path.clone()) {
            collect_native_dir(pkg_dir, &path, true, false, reachable)?;
        }
    }
    Ok((c_sources, headers))
}

fn hash_platform_digest(h: &mut HashBuf, prefix: &str, p: &NativePlatformDigest) {
    for (tag, files) in [("c_sources", &p.c_sources), ("headers", &p.headers)] {
        h.str(&format!("{prefix}.{tag}")).u64(files.len() as u64);
        for f in files {
            h.str(&f.path).str(&f.digest);
        }
    }
    for (tag, names) in [
        ("include_dirs", &p.include_dirs),
        ("libs", &p.libs),
        ("pkg_config", &p.pkg_config),
        ("frameworks", &p.frameworks),
        ("homebrew", &p.homebrew),
    ] {
        h.str(&format!("{prefix}.{tag}")).u64(names.len() as u64);
        for n in names {
            h.str(n);
        }
    }
}

/// Hash a package's `[native]` inputs (including `[native.macos]` and
/// `[native.linux]`): each C source and declared header (resolved with
/// [`resolve_native_path`]), every file an `#include` can reach inside the
/// package (the include directories and the parent directories of every C
/// source and declared header, recursively, covering subdirectory headers and
/// `.inc`/`.def` includes), and all library, pkg-config, framework and
/// homebrew names. Editing any of them changes the digest, which keys the C
/// objects, the `ker.lock` pin and the `.kiface`, identically on macOS and
/// Linux.
pub fn native_digest(pkg_dir: &std::path::Path, spec: &NativeSpec) -> super::PkgResult<NativeDigest> {
    let mut reachable: BTreeMap<String, std::path::PathBuf> = BTreeMap::new();
    let mut scanned_dirs: std::collections::BTreeSet<std::path::PathBuf> = std::collections::BTreeSet::new();
    let (c_sources, headers) = scan_native_paths(pkg_dir, &spec.c_sources, &spec.headers, &spec.include_dirs, &mut reachable, &mut scanned_dirs)?;
    let (mac_c, mac_h) = scan_native_paths(pkg_dir, &spec.macos.c_sources, &spec.macos.headers, &spec.macos.include_dirs, &mut reachable, &mut scanned_dirs)?;
    let (lin_c, lin_h) = scan_native_paths(pkg_dir, &spec.linux.c_sources, &spec.linux.headers, &spec.linux.include_dirs, &mut reachable, &mut scanned_dirs)?;
    let mut include_files = Vec::new();
    for (rel, path) in &reachable {
        include_files.push(native_file_digest(path, rel)?);
    }
    let macos = NativePlatformDigest {
        c_sources: mac_c,
        headers: mac_h,
        include_dirs: spec.macos.include_dirs.clone(),
        libs: spec.macos.libs.clone(),
        pkg_config: spec.macos.pkg_config.0.clone(),
        frameworks: spec.macos.frameworks.clone(),
        homebrew: spec.macos.homebrew.clone(),
    };
    let linux = NativePlatformDigest {
        c_sources: lin_c,
        headers: lin_h,
        include_dirs: spec.linux.include_dirs.clone(),
        libs: spec.linux.libs.clone(),
        pkg_config: spec.linux.pkg_config.0.clone(),
        frameworks: spec.linux.frameworks.clone(),
        homebrew: spec.linux.homebrew.clone(),
    };
    let mut h = HashBuf::new("ker.native/v1");
    for (tag, files) in [("c_sources", &c_sources), ("headers", &headers), ("include_files", &include_files)] {
        h.str(tag).u64(files.len() as u64);
        for f in files {
            h.str(&f.path).str(&f.digest);
        }
    }
    for (tag, names) in [("include_dirs", &spec.include_dirs), ("libs", &spec.libs), ("pkg_config", &spec.pkg_config.0)] {
        h.str(tag).u64(names.len() as u64);
        for n in names {
            h.str(n);
        }
    }
    hash_platform_digest(&mut h, "macos", &macos);
    hash_platform_digest(&mut h, "linux", &linux);
    Ok(NativeDigest {
        c_sources,
        headers,
        include_files,
        include_dirs: spec.include_dirs.clone(),
        libs: spec.libs.clone(),
        pkg_config: spec.pkg_config.0.clone(),
        macos,
        linux,
        digest: h.digest(),
    })
}

impl NativeDigest {
    /// The digest of the C source at `rel` (searching base and OS subtables).
    pub fn source_digest(&self, rel: &str) -> Option<&str> {
        self.c_sources
            .iter()
            .chain(self.macos.c_sources.iter())
            .chain(self.linux.c_sources.iter())
            .find(|f| f.path == rel)
            .map(|f| f.digest.as_str())
    }

    pub fn to_json(&self) -> Json {
        let files = |v: &[NativeFileDigest]| Json::Array(v.iter().map(|f| Json::obj().with("path", f.path.as_str()).with("digest", f.digest.as_str())).collect());
        let strs = |v: &[String]| Json::Array(v.iter().map(|s| Json::from(s.as_str())).collect());
        Json::obj()
            .with("c_sources", files(&self.c_sources))
            .with("headers", files(&self.headers))
            .with("include_files", files(&self.include_files))
            .with("include_dirs", strs(&self.include_dirs))
            .with("libs", strs(&self.libs))
            .with("pkg_config", strs(&self.pkg_config))
            .with("macos", self.macos.to_json())
            .with("linux", self.linux.to_json())
            .with("digest", self.digest.as_str())
    }
}
