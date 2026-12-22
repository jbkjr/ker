//! Content-addressed hashing of definitions.
//!
//! * The **definition digest** hashes a definition's meaning, not its text:
//!   local binders become indices in binding order (alpha-equivalence), type
//!   variables are numbered by first appearance, record-type and row labels
//!   are sorted (record expressions keep source order: their fields are
//!   evaluated in that order), sugar (`|>`) is desugared, and spans, comments and the
//!   definition's own name are ignored. Other definitions are referenced by
//!   qualified name, so changing a callee's body leaves the caller's
//!   definition digest unchanged.
//! * The **dependency digest** additionally covers everything a definition
//!   transitively depends on. Each strongly connected component is hashed as
//!   one unit, so mutual recursion is well-defined. Members and external
//!   dependencies are hashed as `(qualified name, digest)` pairs sorted by
//!   name, so swapping the bodies of two callees changes the caller's
//!   dependency digest (each name stays bound to its own body).
//!
//! Encoding is length-delimited and tagged; the digest is SHA-256.

use std::collections::HashMap;

use crate::ast::*;
use crate::span::Span;
use crate::resolve::{DefId, DefKind, LocalId, Res, Resolved, TypeRef, ValueRef};
use crate::sha256::{sha256, to_hex};

#[derive(Debug, Default, Clone)]
pub struct Digests {
    pub def: HashMap<DefId, String>,
    pub deps: HashMap<DefId, String>,
}

impl Digests {
    pub fn def_digest(&self, d: DefId) -> &str {
        self.def.get(&d).map(|s| s.as_str()).unwrap_or("")
    }
    pub fn dep_digest(&self, d: DefId) -> &str {
        self.deps.get(&d).map(|s| s.as_str()).unwrap_or("")
    }
}

/// Compute both digests for every definition.
pub fn digest_program(r: &Resolved) -> Digests {
    let mut out = Digests::default();
    for d in &r.defs {
        let mut enc = Enc::new(r, d.id);
        enc.def(d.id);
        out.def.insert(d.id, to_hex(&sha256(&enc.buf)));
    }
    // SCCs come dependencies-first, so every external dependency's digest is
    // known when its dependents' component is hashed. They are taken over
    // every dependency, the defaults a function owns included, not only
    // over calls.
    let key = |d: DefId| -> String { format!("{}:{}", r.def(d).kind.as_str(), r.def(d).qualified) };
    // Dependencies include the impl methods trait dispatch selects (review
    // S9), so editing an impl changes the `dep_digest` of its callers.
    let graph = r.graph_with_dispatch();
    let graph = crate::resolve::DepGraph::new(graph.edges.iter().map(|e| e.iter().copied().collect()).collect());
    for scc in &graph.sccs {
        // A lone definition's own name is not part of its meaning (a
        // self-call is encoded as `self`); members of a mutually recursive
        // group refer to each other by name, so there the names matter.
        let named = scc.len() > 1;
        let mut members: Vec<(String, &str)> = scc.iter().map(|d| (if named { key(*d) } else { String::new() }, out.def[d].as_str())).collect();
        members.sort();
        let mut ext: Vec<(String, String)> = Vec::new();
        for d in scc {
            for dep in graph.deps(*d) {
                if !scc.contains(dep) {
                    ext.push((key(*dep), out.deps[dep].clone()));
                }
            }
        }
        ext.sort();
        ext.dedup();
        let mut buf = Vec::new();
        put_str(&mut buf, "scc");
        put_u64(&mut buf, members.len() as u64);
        for (name, digest) in &members {
            put_str(&mut buf, name);
            put_str(&mut buf, digest);
        }
        put_u64(&mut buf, ext.len() as u64);
        for (name, digest) in &ext {
            put_str(&mut buf, name);
            put_str(&mut buf, digest);
        }
        let unit = to_hex(&sha256(&buf));
        for d in scc {
            let mut buf = Vec::new();
            put_str(&mut buf, "deps");
            put_str(&mut buf, &out.def[d]);
            put_str(&mut buf, &unit);
            out.deps.insert(*d, to_hex(&sha256(&buf)));
        }
    }
    out
}

/// Semantic hash of a module: its definitions' digests in item order.
pub fn module_hash(r: &Resolved, module: usize, digests: &Digests) -> String {
    let mut defs: Vec<&crate::resolve::DefInfo> = r.defs.iter().filter(|d| d.module == module).collect();
    defs.sort_by_key(|d| (d.item, d.method));
    let mut buf = Vec::new();
    put_str(&mut buf, "module");
    for d in defs {
        put_str(&mut buf, d.kind.as_str());
        put_str(&mut buf, &d.name);
        put_str(&mut buf, digests.def_digest(d.id));
    }
    to_hex(&sha256(&buf))
}

/// Visibility as hashed: private 0 and `pub` 1 (the v0.1 encoding of
/// `is_pub`), `pub(pkg)` 2.
fn vis_code(v: Visibility) -> u64 {
    match v {
        Visibility::Private => 0,
        Visibility::Pub => 1,
        Visibility::PubPkg => 2,
    }
}

fn put_u64(buf: &mut Vec<u8>, n: u64) {
    buf.extend_from_slice(&n.to_be_bytes());
}

fn put_str(buf: &mut Vec<u8>, s: &str) {
    put_u64(buf, s.len() as u64);
    buf.extend_from_slice(s.as_bytes());
}

struct Enc<'r> {
    r: &'r Resolved,
    me: DefId,
    module: usize,
    buf: Vec<u8>,
    binders: HashMap<NodeId, u64>,
    tyvars: Vec<String>,
}

impl<'r> Enc<'r> {
    fn new(r: &'r Resolved, me: DefId) -> Enc<'r> {
        Enc { r, me, module: r.def(me).module, buf: Vec::new(), binders: HashMap::new(), tyvars: Vec::new() }
    }

    fn tag(&mut self, t: &str) {
        put_str(&mut self.buf, t);
    }
    fn n(&mut self, n: u64) {
        put_u64(&mut self.buf, n);
    }
    fn s(&mut self, s: &str) {
        put_str(&mut self.buf, s);
    }

    fn bind(&mut self, id: NodeId) {
        let i = self.binders.len() as u64;
        self.binders.insert(id, i);
    }

    fn def(&mut self, d: DefId) {
        let r = self.r;
        let di = r.def(d);
        self.tag(di.kind.as_str());
        let item = r.item(d);
        match (&item.kind, di.kind) {
            (ItemKind::Fn(f), DefKind::Fn) => {
                self.n(vis_code(f.vis));
                // Callers outside the module name a public function's
                // parameters (`f(x: 1)`), so the names are interface.
                if f.vis != Visibility::Private {
                    self.param_names(&f.params);
                }
                self.fn_decl(f);
            }
            (ItemKind::Impl(imp), DefKind::ImplMethod) => {
                self.path_trait(&imp.trait_name);
                self.ty(&imp.ty);
                if let Some(f) = di.method.and_then(|m| imp.methods.get(m)) {
                    self.s(&f.name);
                    self.param_names(&f.params);
                    self.fn_decl(f);
                }
            }
            (ItemKind::Impl(imp), _) => {
                self.path_trait(&imp.trait_name);
                self.ty(&imp.ty);
                self.bounds(&imp.bounds);
                let mut names: Vec<&str> = imp.methods.iter().map(|m| m.name.as_str()).collect();
                names.sort();
                self.n(names.len() as u64);
                for n in names {
                    self.s(n);
                }
                // An equality bound can observe a binding even when no
                // method mentions it. Keep the old encoding for plain impls.
                if !imp.assoc_types.is_empty() {
                    self.tag("assoc");
                    let mut bindings: Vec<_> = imp.assoc_types.iter().collect();
                    bindings.sort_by(|a, b| a.0.cmp(&b.0));
                    self.n(bindings.len() as u64);
                    for (name, ty, _) in bindings {
                        self.s(name);
                        self.ty(ty);
                    }
                }
            }
            (ItemKind::Let(l), _) => {
                self.n(vis_code(l.vis));
                self.opt_ty(l.ty.as_ref());
                self.expr(&l.value);
            }
            (ItemKind::Type(t), _) => {
                self.n(vis_code(t.vis));
                self.n(t.opaque as u64);
                self.tyvars = t.params.clone();
                self.n(t.params.len() as u64);
                self.n(t.variants.len() as u64);
                for v in &t.variants {
                    self.s(&v.name);
                    self.n(v.fields.len() as u64);
                    self.meta_attrs(&v.attrs);
                    if let VariantFields::Named(fs) = &v.fields {
                        self.tag("named");
                        for f in fs {
                            self.s(&f.name);
                            self.meta_attrs(&f.attrs);
                        }
                    }
                    for f in v.fields.types() {
                        self.ty(f);
                    }
                }
                self.derives_invariants(&t.derives, &t.invariants);
                // v1.2: a foreign handle type's release function.
                if let Some(x) = &t.ext {
                    self.tag("extern_type");
                    self.s(&x.block.abi);
                    self.s(&x.drop);
                }
            }
            (ItemKind::Struct(st), _) => {
                self.n(vis_code(st.vis));
                self.n(st.opaque as u64);
                self.tyvars = st.params.clone();
                self.n(st.params.len() as u64);
                self.n(st.fields.len() as u64);
                for f in &st.fields {
                    self.s(&f.name);
                    self.meta_attrs(&f.attrs);
                    self.ty(&f.ty);
                }
                self.derives_invariants(&st.derives, &st.invariants);
            }
            (ItemKind::Row(ra), _) => {
                self.n(vis_code(ra.vis));
                self.tyvars = ra.params.clone();
                self.n(ra.params.len() as u64);
                self.opt_row(Some(&ra.row));
            }
            (ItemKind::Alias(a), _) => {
                self.n(vis_code(a.vis));
                self.tyvars = a.params.clone();
                self.n(a.params.len() as u64);
                self.ty(&a.ty);
            }
            (ItemKind::Effect(e), _) => {
                self.n(vis_code(e.vis));
                if e.is_cap {
                    self.tag("cap");
                }
                self.tyvars = e.params.clone();
                self.n(e.params.len() as u64);
                let eid = self.r.def(self.me).effect_id.expect("an effect item defines an effect");
                let kinds: Vec<OpMod> = self.r.effect(eid).ops.iter().map(|o| self.r.op(*o).kind).collect();
                self.op_sigs(&e.ops, &kinds);
                self.laws(&e.laws);
            }
            (ItemKind::Trait(t), _) => {
                self.n(vis_code(t.vis));
                self.tyvars = vec![t.param.clone()];
                if !t.supertraits.is_empty() {
                    self.tag("super");
                    self.bounds(&t.supertraits);
                }
                if !t.assoc_types.is_empty() {
                    self.tag("assoc");
                    let mut names: Vec<&str> = t.assoc_types.iter().map(|(n, _)| n.as_str()).collect();
                    names.sort();
                    self.n(names.len() as u64);
                    for n in names {
                        self.s(n);
                    }
                }
                // A trait method is called like a function: `plain`.
                self.op_sigs(&t.methods, &vec![OpMod::Plain; t.methods.len()]);
                self.laws(&t.laws);
            }
            (ItemKind::Test(t), _) => {
                // `itest` runs live and is never cached: switching between
                // `test` and `itest` is a change (Astra rc2 B1).
                if t.itest {
                    self.tag("itest");
                }
                self.s(&t.name);
                self.block(&t.body);
            }
            (ItemKind::Prop(p), _) => {
                self.s(&p.name);
                self.params(&p.params);
                self.block(&p.body);
            }
            (other, _) => self.s(&other.name()),
        }
    }

    /// Data attributes on a field or variant (absent ones hash as nothing,
    /// so existing digests are unchanged).
    fn meta_attrs(&mut self, attrs: &[MetaAttr]) {
        if attrs.is_empty() {
            return;
        }
        self.tag("attrs");
        self.n(attrs.len() as u64);
        for a in attrs {
            self.s(&a.to_text());
        }
    }

    fn derives_invariants(&mut self, derives: &[Path], invariants: &[Invariant]) {
        if !derives.is_empty() {
            self.tag("derive");
            let mut names: Vec<String> = derives.iter().map(|p| p.to_text()).collect();
            names.sort();
            self.n(names.len() as u64);
            for n in names {
                self.s(&n);
            }
        }
        if !invariants.is_empty() {
            self.tag("invariant");
            self.n(invariants.len() as u64);
            for inv in invariants {
                self.n(inv.is_spec as u64);
                self.expr(&inv.expr);
            }
        }
    }

    fn attrs(&mut self, attrs: &[Attr]) {
        if attrs.is_empty() {
            return;
        }
        self.tag("attrs");
        let mut names: Vec<String> = attrs.iter().map(|a| a.to_text()).collect();
        names.sort();
        self.n(names.len() as u64);
        for n in names {
            self.s(&n);
        }
    }

    fn op_sigs(&mut self, ops: &[OpSig], kinds: &[OpMod]) {
        self.n(ops.len() as u64);
        for (o, kind) in ops.iter().zip(kinds) {
            self.attrs(&o.attrs);
            // The operation kind (`plain` / `ctl` / `multi` / `never`)
            // decides what its handler clauses may do.
            self.tag(kind.kind_name());
            if let Some(b) = &o.default_body {
                self.tag("default");
                self.block(b);
            }
            self.s(&o.name);
            self.n(o.params.len() as u64);
            for (_, t) in &o.params {
                self.ty(t);
            }
            self.ty(&o.ret);
            self.opt_row(o.row.as_ref());
            // Callers address trait methods and operations by parameter
            // name (`step(value: 1)`) and omit defaulted arguments, so both
            // are part of the declaration (Astra rc2 B1).
            self.tag("opnames");
            for (n, _) in &o.params {
                self.s(n);
            }
            if o.defaults.iter().any(Option::is_some) {
                self.tag("opdefaults");
                self.n(o.defaults.len() as u64);
                for d in &o.defaults {
                    match d {
                        Some(e) => {
                            self.tag("d");
                            self.expr(e);
                        }
                        None => self.tag("-"),
                    }
                }
            }
        }
    }

    fn fn_decl(&mut self, f: &FnDecl) {
        self.attrs(&f.attrs);
        self.params(&f.params);
        self.opt_ty(f.ret.as_ref());
        self.opt_row(f.row.as_ref());
        self.bounds(&f.bounds);
        self.n(f.contracts.len() as u64);
        for c in &f.contracts {
            self.tag(c.kind.as_str());
            self.bind(c.result_id);
            self.expr(&c.expr);
        }
        self.block(&f.body);
        // v1.2: a foreign function's C contract (its symbol and ABI) is
        // part of the definition: editing the alias changes every caller.
        if let Some(x) = &f.ext {
            self.tag("extern");
            self.s(&x.block.abi);
            self.s(f.c_symbol().unwrap_or(""));
        }
    }

    fn params(&mut self, ps: &[Param]) {
        self.n(ps.len() as u64);
        for p in ps {
            self.bind(p.id);
            if p.out {
                self.tag("pout");
            }
            self.opt_ty(p.ty.as_ref());
            if let Some(pat) = &p.pat {
                self.tag("ppat");
                self.pat(pat);
            }
            // A default argument is evaluated at each call site that omits
            // it (in clients too), so editing it changes the definition.
            if let Some(d) = &p.default {
                self.tag("pdefault");
                self.expr(d);
            }
        }
    }

    /// Parameter names, for definitions callers can address by name.
    fn param_names(&mut self, ps: &[Param]) {
        self.tag("pnames");
        self.n(ps.len() as u64);
        for p in ps {
            self.s(&p.name);
        }
    }

    /// Executable `law`s of a trait or effect (v0.4 L1): clients run them
    /// against their impls and handlers, so they are part of the
    /// declaration (absent laws hash as nothing).
    fn laws(&mut self, laws: &[LawDecl]) {
        if laws.is_empty() {
            return;
        }
        self.tag("laws");
        self.n(laws.len() as u64);
        for l in laws {
            self.s(&l.name);
            self.params(&l.params);
            match &l.requires {
                Some(e) => {
                    self.tag("requires");
                    self.expr(e);
                }
                None => self.tag("none"),
            }
            self.block(&l.body);
            match &l.rhs {
                Some(b) => {
                    self.tag("rhs");
                    self.block(b);
                }
                None => self.tag("none"),
            }
        }
    }

    fn bounds(&mut self, bs: &[Bound]) {
        let mut enc: Vec<Vec<u8>> = Vec::new();
        for b in bs {
            let saved = std::mem::take(&mut self.buf);
            self.path_trait(&b.trait_name);
            self.ty(&b.ty);
            if !b.assoc_eqs.is_empty() {
                self.tag("assoc_eq");
                let mut eqs: Vec<&(String, TypeExpr, Span)> = b.assoc_eqs.iter().collect();
                eqs.sort_by(|a, b| a.0.cmp(&b.0));
                for (n, t, _) in eqs {
                    self.s(n);
                    self.ty(t);
                }
            }
            enc.push(std::mem::replace(&mut self.buf, saved));
        }
        enc.sort();
        self.n(enc.len() as u64);
        for e in enc {
            self.buf.extend(e);
        }
    }

    fn path_trait(&mut self, p: &Path) {
        match self.r.lookup_trait(self.module, p) {
            Some(t) => {
                let name = qualified_trait(self.r, t);
                self.s(&name)
            }
            None => self.s(&p.to_text()),
        }
    }

    fn opt_ty(&mut self, t: Option<&TypeExpr>) {
        match t {
            Some(t) => {
                self.tag("some");
                self.ty(t);
            }
            None => self.tag("none"),
        }
    }

    fn tyvar(&mut self, v: &str) {
        let i = match self.tyvars.iter().position(|x| x == v) {
            Some(i) => i,
            None => {
                self.tyvars.push(v.to_string());
                self.tyvars.len() - 1
            }
        };
        self.tag("tv");
        self.n(i as u64);
    }

    fn ty(&mut self, t: &TypeExpr) {
        match t {
            TypeExpr::Named { path, args, .. } => {
                self.tag("con");
                let name = match self.r.lookup_type(self.module, path) {
                    Some(TypeRef::Type(tid)) => {
                        let ti = self.r.ty(tid);
                        match ti.def {
                            Some(d) => self.r.def(d).qualified.clone(),
                            None => ti.name.clone(),
                        }
                    }
                    Some(TypeRef::Alias(a)) => self.r.def(self.r.aliases[a.index()].def).qualified.clone(),
                    None => path.to_text(),
                };
                self.s(&name);
                self.n(args.len() as u64);
                for a in args {
                    self.ty(a);
                }
            }
            TypeExpr::Var(v, _) => self.tyvar(v),
            TypeExpr::Tuple(items, _) => {
                self.tag("tuple");
                self.n(items.len() as u64);
                for i in items {
                    self.ty(i);
                }
            }
            TypeExpr::Fn { params, ret, row, is_total, .. } => {
                self.tag(if *is_total { "totalfn" } else { "fn" });
                self.n(params.len() as u64);
                for p in params {
                    self.ty(p);
                }
                self.ty(ret);
                self.opt_row(row.as_ref());
            }
            TypeExpr::Record { fields, rest, .. } => {
                self.tag("record");
                let mut fs: Vec<&(String, TypeExpr)> = fields.iter().collect();
                fs.sort_by(|a, b| a.0.cmp(&b.0));
                self.n(fs.len() as u64);
                for (n, t) in fs {
                    self.s(n);
                    self.ty(t);
                }
                match rest {
                    Some(v) => self.tyvar(v),
                    None => self.tag("closed"),
                }
            }
            TypeExpr::Infer(_) => self.tag("infer"),
            TypeExpr::Nat(n, _) => {
                self.tag("nat");
                self.n(*n);
            }
        }
    }

    fn opt_row(&mut self, row: Option<&RowExpr>) {
        let Some(row) = row else {
            self.tag("pure");
            return;
        };
        self.tag("row");
        let mut labels: Vec<(String, &RowLabel)> = row
            .labels
            .iter()
            .map(|l| {
                let name = match self.r.lookup_effect(self.module, &l.name) {
                    Some(e) => self.r.effect(e).label.clone(),
                    None => l.name.to_text(),
                };
                (name, l)
            })
            .collect();
        labels.sort_by(|a, b| a.0.cmp(&b.0));
        self.n(labels.len() as u64);
        for (name, l) in labels {
            self.s(&name);
            self.n(l.args.len() as u64);
            for a in &l.args {
                self.ty(a);
            }
            if let Some(i) = &l.instance {
                self.tag("instance");
                self.ty(i);
            }
        }
        match &row.rest {
            Some(v) => self.tyvar(v),
            None => self.tag("closed"),
        }
    }

    fn value_ref(&mut self, v: ValueRef) {
        let r = self.r;
        match v {
            ValueRef::Def(d) if d == self.me => self.tag("self"),
            ValueRef::Def(d) => {
                self.tag("def");
                self.s(&r.def(d).qualified);
            }
            ValueRef::Ctor(c) => {
                self.tag("ctor");
                let ci = r.ctor(c);
                let ti = r.ty(ci.type_id);
                let tn = match ti.def {
                    Some(d) => r.def(d).qualified.clone(),
                    None => ti.name.clone(),
                };
                self.s(&tn);
                self.s(&ci.name);
            }
            ValueRef::Op(o) => {
                self.tag("op");
                let op = r.op(o);
                self.s(&r.effect(op.effect).label);
                self.s(&op.name);
            }
            ValueRef::Builtin(b) => {
                self.tag("builtin");
                let bi = &r.builtins[b.index()];
                self.s(bi.module.unwrap_or(""));
                self.s(bi.name);
            }
            ValueRef::Method(t, i) => {
                self.tag("method");
                let name = qualified_trait(r, t);
                self.s(&name);
                self.n(i as u64);
            }
        }
    }

    fn block(&mut self, b: &Block) {
        self.tag("block");
        self.n(b.stmts.len() as u64);
        for s in &b.stmts {
            match s {
                Stmt::Let { pat, ty, value, .. } => {
                    self.tag("let");
                    self.opt_ty(ty.as_ref());
                    self.expr(value);
                    self.pat(pat);
                }
                Stmt::With { pat, expr, .. } => {
                    self.tag("with");
                    self.expr(expr);
                    if let Some(p) = pat {
                        self.tag("bind");
                        self.pat(p);
                    }
                }
                Stmt::Var { id, ty, value, .. } => {
                    self.tag("var");
                    self.opt_ty(ty.as_ref());
                    self.expr(value);
                    self.bind(*id);
                }
                Stmt::Assign { target, op, value, .. } => {
                    self.tag("assign");
                    self.s(op.map(|o| o.as_str()).unwrap_or("="));
                    self.place(target);
                    self.n(target.segs.len() as u64);
                    for seg in &target.segs {
                        match seg {
                            PlaceSeg::Field(name, _) => {
                                self.tag("f");
                                self.s(name);
                            }
                            PlaceSeg::Index(i) => {
                                self.tag("i");
                                self.expr(i);
                            }
                        }
                    }
                    self.expr(value);
                }
                Stmt::Fn(f) => {
                    self.tag("localfn");
                    self.bind(f.id);
                    self.fn_decl(f);
                }
                Stmt::Expr(e) => {
                    self.tag("expr");
                    self.expr(e);
                }
            }
        }
        match &b.tail {
            Some(t) => {
                self.tag("tail");
                self.expr(t);
            }
            None => self.tag("unit"),
        }
    }

    fn expr(&mut self, e: &Expr) {
        let r = self.r;
        match &e.kind {
            ExprKind::Int(n) => {
                self.tag("int");
                self.n(*n as u64);
            }
            ExprKind::Float(f) => {
                self.tag("float");
                self.n(f.to_bits());
            }
            ExprKind::Str(s) => {
                self.tag("str");
                self.s(s);
            }
            ExprKind::BigInt(digits) => {
                self.tag("bigint");
                self.s(digits);
            }
            ExprKind::Bool(b) => {
                self.tag("bool");
                self.n(*b as u64);
            }
            ExprKind::Unit => self.tag("unitv"),
            ExprKind::Var(p) | ExprKind::Ctor(p) => match r.res.get(&e.id) {
                Some(Res::Local(LocalId(b))) => match self.binders.get(b).copied() {
                    Some(i) => {
                        self.tag("local");
                        self.n(i);
                    }
                    None => {
                        self.tag("free");
                        self.s(&p.to_text());
                    }
                },
                Some(Res::Value(v)) => self.value_ref(*v),
                None => {
                    self.tag("unresolved");
                    self.s(&p.to_text());
                }
            },
            ExprKind::Hole(h) => {
                self.tag("hole");
                self.s(h);
            }
            ExprKind::Call(..) | ExprKind::Binary(BinOp::Pipe, ..) => {
                let (callee, args) = e.call_parts().unwrap();
                self.tag("call");
                self.expr(callee);
                self.n(args.len() as u64);
                for a in args {
                    self.expr(a);
                }
            }
            ExprKind::Field(b, name, _) => {
                self.tag("field");
                self.expr(b);
                self.s(name);
            }
            ExprKind::Index(a, i) => {
                self.tag("index");
                self.expr(a);
                self.expr(i);
            }
            ExprKind::Unary(op, x) => {
                self.tag(match op {
                    UnOp::Neg => "neg",
                    UnOp::Not => "not",
                });
                self.expr(x);
            }
            ExprKind::Binary(op, a, b) => {
                self.tag("bin");
                self.s(op.as_str());
                self.expr(a);
                self.expr(b);
            }
            ExprKind::Lambda(params, body) => {
                self.tag("lambda");
                self.params(params);
                self.block(body);
            }
            ExprKind::If(c, t, els) => {
                self.tag("if");
                self.expr(c);
                self.block(t);
                match els {
                    Some(x) => self.expr(x),
                    None => self.tag("noelse"),
                }
            }
            ExprKind::Match(s, arms) => {
                self.tag("match");
                self.expr(s);
                self.n(arms.len() as u64);
                for a in arms {
                    self.pat(&a.pat);
                    match &a.guard {
                        Some(g) => {
                            self.tag("guard");
                            self.expr(g);
                        }
                        None => self.tag("noguard"),
                    }
                    self.expr(&a.body);
                }
            }
            ExprKind::Handle(body, h) => {
                self.tag("handle");
                if let Some((id, _, _)) = &h.as_name {
                    self.tag("named");
                    self.bind(*id);
                }
                match &h.state {
                    Some((id, _, init)) => {
                        self.tag("state");
                        self.expr(init);
                        self.bind(*id);
                    }
                    None => self.tag("nostate"),
                }
                self.expr(body);
                match &h.ret {
                    Some((p, rb)) => {
                        self.tag("return");
                        self.pat(p);
                        self.expr(rb);
                    }
                    None => self.tag("noreturn"),
                }
                // Clause order is irrelevant: sort by operation.
                let mut clauses: Vec<(String, Vec<u8>)> = Vec::new();
                for c in &h.clauses {
                    let key = match r.clause_op.get(&c.resume_id) {
                        Some(o) => format!("{}.{}", r.effect(r.op(*o).effect).label, r.op(*o).name),
                        None => c.op.to_text(),
                    };
                    let saved = std::mem::take(&mut self.buf);
                    self.s(&key);
                    self.n(c.params.len() as u64);
                    for p in &c.params {
                        self.pat(p);
                    }
                    self.bind(c.resume_id);
                    self.bind(c.state_id);
                    self.expr(&c.body);
                    clauses.push((key, std::mem::replace(&mut self.buf, saved)));
                }
                clauses.sort_by(|a, b| a.0.cmp(&b.0));
                self.n(clauses.len() as u64);
                for (_, b) in clauses {
                    self.buf.extend(b);
                }
                if let Some(f) = &h.finally {
                    self.tag("finally");
                    self.expr(&f.body);
                }
            }
            ExprKind::Block(b) => self.block(b),
            // Review S10: field initializers run in source order and may
            // have effects, so record *expressions* are hashed in source
            // order (record *types* stay sorted: their labels are a set).
            ExprKind::Record(fields) => {
                self.tag("record");
                self.n(fields.len() as u64);
                for f in fields {
                    self.s(&f.name);
                    self.expr(&f.value);
                }
            }
            ExprKind::RecordUpdate(b, fields) => {
                self.tag("update");
                self.expr(b);
                self.n(fields.len() as u64);
                for f in fields {
                    self.s(&f.name);
                    self.expr(&f.value);
                }
            }
            ExprKind::Array(items) => {
                self.tag("array");
                self.n(items.len() as u64);
                for i in items {
                    self.expr(i);
                }
            }
            ExprKind::Tuple(items) => {
                self.tag("tuple");
                self.n(items.len() as u64);
                for i in items {
                    self.expr(i);
                }
            }
            ExprKind::Ascribe(x, t) => {
                self.tag("ascribe");
                self.expr(x);
                self.ty(t);
            }
            ExprKind::Assert(x) => {
                self.tag("assert");
                self.expr(x);
            }
            ExprKind::Interp(parts) => {
                self.tag("interp");
                self.n(parts.len() as u64);
                for p in parts {
                    match p {
                        InterpPart::Lit(s) => {
                            self.tag("lit");
                            self.s(s);
                        }
                        InterpPart::Expr { expr: x, spec } => {
                            self.tag("expr");
                            self.s(spec.as_deref().unwrap_or(""));
                            self.expr(x);
                        }
                    }
                }
            }
            ExprKind::For { pat, iter, body } => {
                self.tag("for");
                self.expr(iter);
                self.pat(pat);
                self.block(body);
            }
            ExprKind::While { cond, body } => {
                self.tag("while");
                self.expr(cond);
                self.block(body);
            }
            ExprKind::Break => self.tag("break"),
            ExprKind::Continue => self.tag("continue"),
            ExprKind::Return(x) => {
                self.tag("return");
                match x {
                    Some(x) => self.expr(x),
                    None => self.tag("unitv"),
                }
            }
            ExprKind::Try(x) => {
                self.tag("try");
                self.expr(x);
            }
            ExprKind::NamedArg { name, value, .. } => {
                self.tag("named");
                self.s(name);
                self.expr(value);
            }
            ExprKind::Comprehension { binders, body, generator } => {
                self.tag(if *generator { "for_gen" } else { "comprehension" });
                self.n(binders.len() as u64);
                self.expr(body);
            }
            ExprKind::Placeholder => self.tag("placeholder"),
            ExprKind::StructLit { path, base, fields } => {
                self.tag("struct");
                match r.res.get(&e.id) {
                    Some(Res::Value(v)) => self.value_ref(*v),
                    _ => self.s(&path.to_text()),
                }
                match base {
                    Some(b) => {
                        self.tag("base");
                        self.expr(b);
                    }
                    None => self.tag("nobase"),
                }
                self.n(fields.len() as u64);
                for f in fields {
                    self.s(&f.name);
                    self.expr(&f.value);
                }
            }
            ExprKind::Dict(entries) => {
                self.tag("dict");
                self.n(entries.len() as u64);
                for (k, v) in entries {
                    self.expr(k);
                    self.expr(v);
                }
            }
            ExprKind::Resume(args) => {
                self.tag("resume");
                match r.resume_of.get(&e.id).and_then(|b| self.binders.get(b).copied()) {
                    Some(i) => self.n(i),
                    None => self.n(u64::MAX),
                }
                self.n(args.len() as u64);
                for a in args {
                    self.expr(a);
                }
            }
        }
    }

    /// The root variable of an assignment target.
    fn place(&mut self, pl: &Place) {
        match self.r.res.get(&pl.id) {
            Some(Res::Local(LocalId(b))) => match self.binders.get(b).copied() {
                Some(i) => {
                    self.tag("local");
                    self.n(i);
                }
                None => {
                    self.tag("free");
                    self.s(&pl.name);
                }
            },
            Some(Res::Value(v)) => self.value_ref(*v),
            None => {
                self.tag("unresolved");
                self.s(&pl.name);
            }
        }
    }

    fn pat(&mut self, p: &Pat) {
        match &p.kind {
            PatKind::Wild => self.tag("_"),
            PatKind::Var(_) => {
                self.tag("bind");
                self.bind(p.id);
            }
            PatKind::As(_, inner) => {
                self.tag("as");
                self.bind(p.id);
                self.pat(inner);
            }
            PatKind::Int(n) => {
                self.tag("int");
                self.n(*n as u64);
            }
            PatKind::Float(f) => {
                self.tag("float");
                self.n(f.to_bits());
            }
            PatKind::Str(s) => {
                self.tag("str");
                self.s(s);
            }
            PatKind::Bool(b) => {
                self.tag("bool");
                self.n(*b as u64);
            }
            PatKind::Unit => self.tag("unitp"),
            PatKind::Ctor(path, args) => {
                self.tag("ctorp");
                match self.r.pat_ctor.get(&p.id) {
                    Some(c) => self.value_ref(ValueRef::Ctor(*c)),
                    None => self.s(&path.to_text()),
                }
                self.n(args.len() as u64);
                for a in args {
                    self.pat(a);
                }
            }
            PatKind::Tuple(items) => {
                self.tag("tuplep");
                self.n(items.len() as u64);
                for i in items {
                    self.pat(i);
                }
            }
            PatKind::Record(fields, rest) => {
                self.tag("recordp");
                let mut fs: Vec<&(String, Option<Pat>, NodeId)> = fields.iter().collect();
                fs.sort_by(|a, b| a.0.cmp(&b.0));
                self.n(fs.len() as u64);
                for (name, sub, id) in fs {
                    self.s(name);
                    match sub {
                        Some(sp) => self.pat(sp),
                        None => {
                            self.tag("pun");
                            self.bind(*id);
                        }
                    }
                }
                self.n(*rest as u64);
            }
            PatKind::Struct(path, fields, rest) => {
                self.tag("structp");
                match self.r.pat_ctor.get(&p.id) {
                    Some(c) => self.value_ref(ValueRef::Ctor(*c)),
                    None => self.s(&path.to_text()),
                }
                let mut fs: Vec<&(String, Option<Pat>, NodeId)> = fields.iter().collect();
                fs.sort_by(|a, b| a.0.cmp(&b.0));
                self.n(fs.len() as u64);
                for (name, sub, id) in fs {
                    self.s(name);
                    match sub {
                        Some(sp) => self.pat(sp),
                        None => {
                            self.tag("pun");
                            self.bind(*id);
                        }
                    }
                }
                self.n(*rest as u64);
            }
        }
    }
}

fn qualified_trait(r: &Resolved, t: crate::resolve::TraitId) -> String {
    let ti = r.trait_(t);
    match ti.def {
        Some(d) => r.def(d).qualified.clone(),
        None => ti.name.clone(),
    }
}
