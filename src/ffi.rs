//! v1.2 Wave 3: language-level `extern "C"`.
//!
//! ```ker
//! extern "C" {
//!   type Tls drop kh_tls_free
//!   fn kh_tls_new(host: String) -> Option[Tls] ! Foreign
//!   fn kh_tls_read(s: Tls, out buf: Bytes) -> I32 ! Foreign
//!   fn c_sqrt(x: Float) -> Float = "ker_sqrt_shim" ! Foreign
//! }
//! ```
//!
//! This module owns the C ABI of an extern ([`ExternSig`]: which Ker types
//! cross, how each is passed), the per-check [`ForeignPolicy`] (which
//! packages may declare externs, their native digests and the `trust.ker`
//! records), the binding of `trusted pure` records to wrappers before type
//! checking ([`prepare`]), the checks that need inferred types
//! ([`check_program`]: `@exact`, thread safety, `ffi::close`), and the C
//! text the native back end emits: one `static` thunk per extern
//! ([`thunk_c`]) and the header prototype check unit ([`header_check_unit`]).
//!
//! The rules, in one place:
//!
//! * An extern lives only in a package whose `[native]` table declares
//!   something (`E_EXTERN_NO_NATIVE`), so every extern needs `NativeFFI`;
//!   its ABI is `"C"` (`E_EXTERN_ABI`); its C symbol (and a foreign type's
//!   drop symbol) is a plain C11 identifier that is not reserved, not `main`,
//!   not `kt_*` and not a C or POSIX library name (`E_EXTERN_SYMBOL`); a
//!   package declares each C symbol once (`E_EXTERN_DUPLICATE`).
//! * Parameters: `Int I8 I16 I32 U8 U16 U32 U64 Bool Float F32`, `String`
//!   and `Bytes` (borrowed `(const uint8_t *, size_t)`), `out x: Bytes`, and
//!   foreign handle types. Results: those scalars, `Unit`, a handle or
//!   `Option[handle]`. Anything else (functions, type variables, ADTs,
//!   tuples, `String` results, tensors) is `E_EXTERN_TYPE`.
//! * Every extern performs `Foreign` and may diverge, unless a verified
//!   `trusted pure` wrapper certifies it: then the extern does not diverge
//!   and the wrapper's own row does not show `Foreign` (`ker audit` still
//!   reports it, and `@exact` code still refuses it: `E_EXACT_FOREIGN`).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::ast::{AttrKind, Expr, ExprKind, ItemKind};
use crate::diag::Diagnostic;
use crate::ids::*;
use crate::pkg::caps::TrustRecord;
use crate::resolve::{DefKind, Res, Resolved, ValueRef};
use crate::span::SourceMap;

/// A scalar that crosses the C ABI by value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum FfiScalar {
    Int,
    I8,
    I16,
    I32,
    U8,
    U16,
    U32,
    U64,
    Bool,
    Float,
    F32,
}

impl FfiScalar {
    pub fn name(self) -> &'static str {
        match self {
            FfiScalar::Int => "Int",
            FfiScalar::I8 => "I8",
            FfiScalar::I16 => "I16",
            FfiScalar::I32 => "I32",
            FfiScalar::U8 => "U8",
            FfiScalar::U16 => "U16",
            FfiScalar::U32 => "U32",
            FfiScalar::U64 => "U64",
            FfiScalar::Bool => "Bool",
            FfiScalar::Float => "Float",
            FfiScalar::F32 => "F32",
        }
    }

    /// The exact C11 type (`<stdint.h>`).
    pub fn c_type(self) -> &'static str {
        match self {
            FfiScalar::Int => "int64_t",
            FfiScalar::I8 => "int8_t",
            FfiScalar::I16 => "int16_t",
            FfiScalar::I32 => "int32_t",
            FfiScalar::U8 | FfiScalar::Bool => "uint8_t",
            FfiScalar::U16 => "uint16_t",
            FfiScalar::U32 => "uint32_t",
            FfiScalar::U64 => "uint64_t",
            FfiScalar::Float => "double",
            FfiScalar::F32 => "float",
        }
    }

    pub fn of_tycon(c: &crate::types::TyCon) -> Option<FfiScalar> {
        use crate::types::TyCon as C;
        Some(match c {
            C::Int => FfiScalar::Int,
            C::I8 => FfiScalar::I8,
            C::I16 => FfiScalar::I16,
            C::I32 => FfiScalar::I32,
            C::U8 => FfiScalar::U8,
            C::U16 => FfiScalar::U16,
            C::U32 => FfiScalar::U32,
            C::U64 => FfiScalar::U64,
            C::Bool => FfiScalar::Bool,
            C::Float => FfiScalar::Float,
            C::F32 => FfiScalar::F32,
            _ => return None,
        })
    }
}

/// A foreign handle type (`type T drop f`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ForeignTy {
    /// Qualified Ker name (`ker_http::tls::Tls`).
    pub name: String,
    /// The C drop function (`void f(void *)`).
    pub drop: String,
}

impl ForeignTy {
    /// The runtime type tag: FNV-1a of the qualified name, never 0.
    pub fn tag(&self) -> u32 {
        let mut h: u32 = 0x811c_9dc5;
        for b in self.name.bytes() {
            h ^= u32::from(b);
            h = h.wrapping_mul(0x0100_0193);
        }
        h | 1
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum FfiParam {
    Scalar(FfiScalar),
    /// Borrowed `(const uint8_t *ptr, size_t len)`.
    Str,
    /// Borrowed `(const uint8_t *ptr, size_t len)`.
    Bytes,
    /// `out x: Bytes`: the Ker caller passes the capacity (`Int`); C gets
    /// `(uint8_t *buf, size_t cap, size_t *out_len)`.
    OutBytes,
    /// A live foreign handle, passed as its `void *`.
    Handle(ForeignTy),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum FfiRet {
    Unit,
    Scalar(FfiScalar),
    /// `T`: a NULL result traps.
    Handle(ForeignTy),
    /// `Option[T]`: NULL is `None`.
    OptHandle(ForeignTy),
}

/// The C ABI of one extern.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ExternSig {
    /// Qualified Ker name.
    pub name: String,
    /// The package declaring it.
    pub package: String,
    pub c_symbol: String,
    pub params: Vec<FfiParam>,
    pub ret: FfiRet,
}

impl ExternSig {
    /// The C parameter types, in order (`String` and `Bytes` take two).
    pub fn c_params(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        for p in &self.params {
            match p {
                FfiParam::Scalar(s) => out.push(s.c_type()),
                FfiParam::Str | FfiParam::Bytes => out.extend(["const uint8_t *", "size_t"]),
                FfiParam::OutBytes => out.extend(["uint8_t *", "size_t", "size_t *"]),
                FfiParam::Handle(_) => out.push("void *"),
            }
        }
        out
    }

    pub fn c_ret(&self) -> &'static str {
        match &self.ret {
            FfiRet::Unit => "void",
            FfiRet::Scalar(s) => s.c_type(),
            FfiRet::Handle(_) | FfiRet::OptHandle(_) => "void *",
        }
    }

    /// `int32_t kh_tls_read(void *, uint8_t *, size_t, size_t *)`.
    pub fn c_prototype(&self) -> String {
        prototype(self.c_ret(), &self.c_symbol, &self.c_params())
    }

    pub fn has_out(&self) -> bool {
        self.params.iter().any(|p| matches!(p, FfiParam::OutBytes))
    }

    /// Every foreign type it takes or returns.
    pub fn handles(&self) -> Vec<&ForeignTy> {
        let mut v: Vec<&ForeignTy> = self.params.iter().filter_map(|p| if let FfiParam::Handle(t) = p { Some(t) } else { None }).collect();
        if let FfiRet::Handle(t) | FfiRet::OptHandle(t) = &self.ret {
            v.push(t);
        }
        v
    }
}

fn prototype(ret: &str, name: &str, params: &[&str]) -> String {
    let ps = if params.is_empty() { "void".to_string() } else { params.join(", ") };
    let sep = if ret.ends_with('*') { "" } else { " " };
    format!("{ret}{sep}{name}({ps})")
}

/// The `extern "C"` content of a lowered program (core IR, then LIR): its
/// externs in `FfiCall` index order, and the foreign types by core type index.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FfiUnit {
    pub externs: Vec<ExternSig>,
    pub foreign_types: BTreeMap<u32, ForeignTy>,
}

// ---------------------------------------------------------------------------
// Policy

/// What a check knows about the packages it compiles.
#[derive(Clone, Debug, Default)]
pub struct ForeignPolicy {
    /// The package whose entry module (path `[]`) is checked (a binary).
    pub root: Option<String>,
    /// Packages whose `[native]` table declares something → native digest.
    pub native: BTreeMap<String, String>,
    /// `trust.ker` records, with the package each one certifies.
    pub trust: Vec<(String, TrustRecord)>,
}

/// A verified `trusted pure` record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrustCert {
    pub package: String,
    /// The one extern the wrapper calls (its C symbol is the record's).
    pub extern_def: DefId,
    pub symbol: String,
    pub thread_safe: bool,
    pub record: TrustRecord,
}

/// The foreign facts of one check, kept on [`Resolved`].
#[derive(Clone, Debug, Default)]
pub struct ForeignResolved {
    pub policy: ForeignPolicy,
    /// Certified wrapper → its certificate.
    pub trusted: HashMap<DefId, TrustCert>,
    /// Externs a certified wrapper calls → thread-safe.
    pub certified: HashMap<DefId, bool>,
}

/// The foreign handle type `ti` declares (`type T drop f`), by its
/// qualified name (the tag every thunk checks).
pub fn foreign_ty(r: &Resolved, ti: &crate::resolve::TypeInfo) -> Option<ForeignTy> {
    let drop = ti.foreign.clone()?;
    let name = ti.def.map(|d| r.def(d).qualified.clone()).unwrap_or_else(|| ti.name.clone());
    Some(ForeignTy { name, drop })
}

/// The package a module belongs to (`None`: `std`, or a single-file program).
pub fn module_package(r: &Resolved, policy: &ForeignPolicy, m: usize) -> Option<String> {
    let path = &r.modules[m].path;
    match path.first() {
        None => policy.root.clone(),
        Some(s) if s == crate::resolve::STD_MODULE => None,
        Some(s) => Some(s.clone()),
    }
}

/// Whether `d` is an `extern "C"` function.
pub fn is_extern(r: &Resolved, d: DefId) -> bool {
    r.def(d).kind == DefKind::Fn && r.fn_decl(d).is_some_and(|f| f.ext.is_some())
}

/// Every extern `roots` reach (through calls and trait dispatch).
pub fn reachable_externs(r: &Resolved, roots: &[DefId]) -> BTreeSet<DefId> {
    let g = r.graph_with_dispatch();
    let mut seen: BTreeSet<DefId> = BTreeSet::new();
    let mut work: Vec<DefId> = roots.to_vec();
    let mut out = BTreeSet::new();
    while let Some(d) = work.pop() {
        if !seen.insert(d) {
            continue;
        }
        if is_extern(r, d) {
            out.insert(d);
        }
        work.extend(g.deps(d).iter().copied());
    }
    out
}

/// `main` (or, with no `main`, nothing) reaches an extern: such a program
/// runs only natively (`E_EVAL_FOREIGN` on the evaluator).
pub fn main_reaches_extern(r: &Resolved) -> Option<DefId> {
    let m = r.entry_module();
    let main = r.defs.iter().find(|d| d.kind == DefKind::Fn && d.module == m && d.name == "main")?;
    reachable_externs(r, &[main.id]).into_iter().next()
}

/// The `E_EVAL_FOREIGN` message for a program whose `main` reaches `ext`.
pub fn eval_foreign_message(r: &Resolved, ext: DefId) -> String {
    let sym = r.fn_decl(ext).and_then(|f| f.c_symbol()).unwrap_or("?").to_string();
    format!(
        "E_EVAL_FOREIGN: `main` reaches the foreign function `{}` (C symbol `{}`), which the reference evaluator cannot call; run it natively (`ker run` without --eval, --record or --replay)",
        r.def(ext).qualified,
        sym
    )
}

// ---------------------------------------------------------------------------
// Before type checking

/// Placement and symbol rules, and `trust.ker` binding (stores the result in
/// `r.foreign`). Returns the diagnostics.
pub fn prepare(r: &mut Resolved, policy: &ForeignPolicy, sources: &SourceMap) -> Vec<Diagnostic> {
    let mut diags = Vec::new();
    // (package, C symbol) → first declaring def
    let mut symbols: BTreeMap<(String, String), DefId> = BTreeMap::new();
    let defs: Vec<DefId> = r.defs.iter().map(|d| d.id).collect();
    for d in defs {
        let di = r.def(d).clone();
        let (block, sym, sym_span, what) = match (&di.kind, &r.item(d).kind) {
            (DefKind::Fn, ItemKind::Fn(f)) if f.ext.is_some() => {
                let x = f.ext.as_ref().unwrap();
                let span = x.alias.as_ref().map(|(_, s)| *s).unwrap_or(f.name_span);
                (x.block.clone(), f.c_symbol().unwrap_or("").to_string(), span, "extern function")
            }
            (DefKind::Type, ItemKind::Type(t)) if t.ext.is_some() => {
                let x = t.ext.as_ref().unwrap();
                if !t.params.is_empty() {
                    diags.push(Diagnostic::error("E_EXTERN_TYPE", di.source, t.name_span, format!("The foreign type `{}` cannot take type parameters: a C handle has one representation.", t.name)));
                }
                (x.block.clone(), x.drop.clone(), x.drop_span, "drop function")
            }
            _ => continue,
        };
        let pkg = module_package(r, policy, di.module);
        if block.abi != "C" {
            diags.push(Diagnostic::error("E_EXTERN_ABI", di.source, block.abi_span, format!("Only `extern \"C\"` is supported, not `extern \"{}\"`.", block.abi)));
        }
        match &pkg {
            Some(p) if policy.native.contains_key(p) => {}
            _ => {
                let who = pkg.as_deref().map(|p| format!("package `{}`", p)).unwrap_or_else(|| "this program".to_string());
                diags.push(
                    Diagnostic::error(
                        "E_EXTERN_NO_NATIVE",
                        di.source,
                        block.span,
                        format!("`extern \"C\"` is only allowed in a package whose ker.toml declares a [native] table, and {} has none.", who),
                    )
                    .with_hint("Put the C code in a package with `[native] c_sources = [...]` and `headers = [...]`; its consumers grant it `NativeFFI` and `Foreign` in ker.caps."),
                );
            }
        }
        if let Err(e) = crate::c_emit_v2::validate_c_symbol(what, &sym) {
            diags.push(Diagnostic::error("E_EXTERN_SYMBOL", di.source, sym_span, format!("`{}` cannot be a C symbol: {}.", sym, e)).with_hint("Wrap the C function in a package shim with its own prefix (e.g. `mylib_sqrt`) and declare that."));
        }
        if di.kind == DefKind::Fn {
            if let Some(p) = &pkg {
                if let Some(prev) = symbols.get(&(p.clone(), sym.clone())) {
                    let prev_name = r.def(*prev).qualified.clone();
                    diags.push(Diagnostic::error("E_EXTERN_DUPLICATE", di.source, sym_span, format!("The C symbol `{}` is already declared by `{}` in package `{}`; declare each C function once.", sym, prev_name, p)));
                } else {
                    symbols.insert((p.clone(), sym.clone()), d);
                }
            }
        }
    }
    let mut fr = ForeignResolved { policy: policy.clone(), ..Default::default() };
    for (pkg, rec) in &policy.trust {
        if let Some(cert) = bind_record(r, policy, sources, pkg, rec) {
            fr.certified.entry(cert.extern_def).and_modify(|t| *t &= cert.thread_safe).or_insert(cert.thread_safe);
            let w = wrapper_def(r, policy, pkg, &rec.wrapper);
            if let Some(w) = w {
                fr.trusted.insert(w, cert);
            }
        }
    }
    r.foreign = fr;
    diags
}

/// The wrapper a record names: `pkg::path::name` exactly, or a bare name
/// that is one function of the record's package.
pub fn wrapper_def(r: &Resolved, policy: &ForeignPolicy, pkg: &str, name: &str) -> Option<DefId> {
    let cands: Vec<DefId> = r
        .defs
        .iter()
        .filter(|d| d.kind == DefKind::Fn && !d.is_std && module_package(r, policy, d.module).as_deref() == Some(pkg))
        .filter(|d| if name.contains("::") { qualified_in(r, policy, d.id) == name } else { d.name == name })
        .map(|d| d.id)
        .collect();
    if cands.len() == 1 {
        Some(cands[0])
    } else {
        None
    }
}

/// `pkg::module::name` of a definition (the entry module of a binary is the
/// package itself).
pub fn qualified_in(r: &Resolved, policy: &ForeignPolicy, d: DefId) -> String {
    let di = r.def(d);
    let path = &r.modules[di.module].path;
    if path.is_empty() {
        match &policy.root {
            Some(p) => format!("{}::{}", p, di.name),
            None => di.name.clone(),
        }
    } else {
        format!("{}::{}", path.join("::"), di.name)
    }
}

/// The source text a `trust.ker` record's `source_digest` covers: the
/// wrapper's own text and (Wave 6A, F10) every definition of its own
/// package it reaches (helpers, constants, methods, transitively), so
/// editing a helper the wrapper relies on (a domain guard, say) voids the
/// review just as editing the wrapper does. A wrapper that reaches no
/// helper keeps exactly the digest of its own text.
pub fn wrapper_source_digest(r: &Resolved, policy: &ForeignPolicy, sources: &SourceMap, d: DefId) -> String {
    let text_of = |x: DefId| -> &str {
        let di = r.def(x);
        sources.get(di.source).text.get(di.span.start..di.span.end).unwrap_or("")
    };
    // Only a wrapper of foreign code covers its helpers (an A17 record of a
    // plain Ker function keeps the digest of its own text).
    let helpers = if reachable_externs(r, &[d]).is_empty() { Vec::new() } else { wrapper_helpers(r, policy, d) };
    if helpers.is_empty() {
        return crate::pkg::digest_of(text_of(d).as_bytes());
    }
    let mut buf = String::from(text_of(d));
    buf.push_str("\n\0ker.trust.helpers/v1\0");
    for (name, h) in &helpers {
        buf.push_str(name);
        buf.push('\0');
        buf.push_str(text_of(*h));
        buf.push('\0');
    }
    crate::pkg::digest_of(buf.as_bytes())
}

/// The definitions of the wrapper's own package that it reaches (through
/// calls, references and trait dispatch, transitively), externs and the
/// wrapper itself excluded, sorted by qualified name.
pub fn wrapper_helpers(r: &Resolved, policy: &ForeignPolicy, d: DefId) -> Vec<(String, DefId)> {
    let pkg = module_package(r, policy, r.def(d).module);
    let g = r.graph_with_dispatch();
    let mut seen: BTreeSet<DefId> = BTreeSet::new();
    let mut work: Vec<DefId> = g.deps(d).to_vec();
    let mut out: BTreeMap<String, DefId> = BTreeMap::new();
    while let Some(x) = work.pop() {
        if x == d || !seen.insert(x) {
            continue;
        }
        let di = r.def(x);
        if di.is_std || is_extern(r, x) || module_package(r, policy, di.module) != pkg {
            continue;
        }
        out.insert(qualified_in(r, policy, x), x);
        work.extend(g.deps(x).iter().copied());
    }
    out.into_iter().collect()
}

/// Wave 6A (F3): whether a wrapper's declared parameters or result can
/// carry a function: a callback whose effects the certificate must never
/// absorb, or the certified extern handed out as a value (escaping the one
/// reviewed call).
pub fn wrapper_takes_function(r: &Resolved, d: DefId) -> bool {
    fn has_fn(t: &crate::ast::TypeExpr) -> bool {
        use crate::ast::TypeExpr as T;
        match t {
            T::Fn { .. } => true,
            T::Named { args, .. } => args.iter().any(has_fn),
            T::Tuple(xs, _) => xs.iter().any(has_fn),
            T::Record { fields, .. } => fields.iter().any(|(_, t)| has_fn(t)),
            _ => false,
        }
    }
    r.fn_decl(d).is_some_and(|f| f.params.iter().any(|p| p.ty.as_ref().is_none_or(has_fn)) || f.ret.as_ref().is_some_and(has_fn))
}

/// The externs a wrapper calls directly, and every extern it reaches.
pub fn wrapper_externs(r: &Resolved, d: DefId) -> (BTreeSet<DefId>, BTreeSet<DefId>) {
    let direct: BTreeSet<DefId> = r.graph_with_dispatch().deps(d).iter().copied().filter(|x| is_extern(r, *x)).collect();
    let all = reachable_externs(r, &[d]);
    (direct, all)
}

fn bind_record(r: &Resolved, policy: &ForeignPolicy, sources: &SourceMap, pkg: &str, rec: &TrustRecord) -> Option<TrustCert> {
    let w = wrapper_def(r, policy, pkg, &rec.wrapper)?;
    if wrapper_source_digest(r, policy, sources, w) != rec.source_digest {
        return None;
    }
    // Wave 6A (F3): a callback parameter is never certified.
    if wrapper_takes_function(r, w) {
        return None;
    }
    let (direct, all) = wrapper_externs(r, w);
    if direct.len() != 1 || all != direct {
        return None;
    }
    let ext = *direct.iter().next()?;
    let sym = r.fn_decl(ext)?.c_symbol()?.to_string();
    if sym != rec.symbol {
        return None;
    }
    let ext_pkg = module_package(r, policy, r.def(ext).module)?;
    if policy.native.get(&ext_pkg) != Some(&rec.foreign_lib_digest) {
        return None;
    }
    // A trusted wrapper declares its whole row: an inferred one would show
    // the `Foreign` the certificate erases.
    if r.fn_decl(w)?.ret.is_none() {
        return None;
    }
    Some(TrustCert { package: pkg.to_string(), extern_def: ext, symbol: sym, thread_safe: rec.thread_safe, record: rec.clone() })
}

// ---------------------------------------------------------------------------
// After type checking

/// Whether `t` (zonked) mentions a foreign type.
pub fn mentions_foreign(r: &Resolved, t: &crate::types::Ty) -> bool {
    let mut found = false;
    t.walk(&mut |x| {
        if let crate::types::Ty::Con(crate::types::TyCon::Adt(id), _) = x {
            found |= r.ty(*id).foreign.is_some();
        }
    });
    found
}

/// `@exact` and thread-safety rules, and `ffi::close` on handles only.
pub fn check_program(r: &Resolved, typed: &crate::infer::Typed) -> Vec<Diagnostic> {
    let mut diags = Vec::new();
    let any_extern = r.defs.iter().any(|d| is_extern(r, d.id));
    let uses_close = r.builtins.iter().any(|b| b.module == Some("ffi") && b.name == "close") && r.res.values().any(|v| matches!(v, Res::Value(ValueRef::Builtin(b)) if r.builtins[b.index()].module == Some("ffi")));
    if !any_extern && !uses_close {
        return diags;
    }
    for di in &r.defs {
        if di.is_std || di.kind != DefKind::Fn {
            continue;
        }
        let Some(f) = r.fn_decl(di.id) else { continue };
        if f.ext.is_some() {
            continue;
        }
        if any_extern {
            if let Some(a) = f.attrs.iter().find(|a| a.kind == AttrKind::Exact) {
                if let Some(x) = reachable_externs(r, &[di.id]).into_iter().next() {
                    diags.push(Diagnostic::error(
                        "E_EXACT_FOREIGN",
                        di.source,
                        a.span,
                        format!("`@exact` code cannot call foreign code, but `{}` reaches the extern `{}`: its results are not bit-reproducible by construction, even when trust.ker certifies it as pure.", di.name, r.def(x).qualified),
                    ));
                }
            }
        }
        // Calls of par_map / isolate::run / task::spawn whose function
        // argument reaches an extern that is not certified `thread_safe`,
        // and `ffi::close` of something that is not a handle.
        let mut calls: Vec<(crate::span::Span, Expr)> = Vec::new();
        let mut closes: Vec<Expr> = Vec::new();
        crate::pkg::kiface::visit_item_exprs(&r.item(di.id).kind, &mut |e| {
            if let ExprKind::Call(callee, args) = &e.kind {
                match callee_name(r, callee).as_deref() {
                    Some("par_map" | "isolate::run" | "task::spawn" | "task::spawn_finally") if any_extern => {
                        for a in args {
                            calls.push((e.span, a.clone()));
                        }
                    }
                    Some("ffi::close") => closes.extend(args.first().cloned()),
                    _ => {}
                }
            }
        });
        for (span, arg) in calls {
            let mut roots = Vec::new();
            let mut opaque = false;
            visit_expr(&arg, &mut |x| {
                if let ExprKind::Var(_) = &x.kind {
                    match r.res.get(&x.id) {
                        Some(Res::Value(ValueRef::Def(d))) => roots.push(*d),
                        // A local that cannot hold a function (a lambda's
                        // `Int` parameter, say) calls nothing.
                        Some(Res::Local(_)) => {
                            if !typed.expr_types.get(&x.id).is_some_and(|t| first_order(&typed.subst.zonk(t))) {
                                opaque = true;
                            }
                        }
                        _ => {}
                    }
                }
            });
            // A closure held in a local: whatever the enclosing function reaches.
            if opaque {
                roots.push(di.id);
            }
            if let Some(x) = reachable_externs(r, &roots).into_iter().find(|x| r.foreign.certified.get(x).copied() != Some(true)) {
                diags.push(Diagnostic::error(
                    "E_FOREIGN_NOT_THREAD_SAFE",
                    di.source,
                    span,
                    format!("This runs a function on another thread, but it reaches the extern `{}`, which trust.ker does not certify `thread_safe = true` (pure is not thread-safe).", r.def(x).qualified),
                ));
            }
        }
        for a in closes {
            if let Some(t) = typed.expr_types.get(&a.id) {
                let z = typed.subst.zonk(t);
                let ok = matches!(&z, crate::types::Ty::Con(crate::types::TyCon::Adt(id), _) if r.ty(*id).foreign.is_some()) || matches!(z, crate::types::Ty::Error);
                if !ok {
                    diags.push(Diagnostic::error("E_EXTERN_TYPE", di.source, a.span, "`ffi::close` takes a foreign handle (a `type T drop f` declared in `extern \"C\"`).".to_string()));
                }
            }
        }
    }
    diags
}

/// Whether a value of type `t` cannot hold a function: scalars, text,
/// bytes, and arrays and tuples of those. Anything else (functions, ADTs,
/// records, type variables) may carry a closure.
fn first_order(t: &crate::types::Ty) -> bool {
    use crate::types::{Ty, TyCon as C};
    match t {
        Ty::Con(C::Int | C::Float | C::I8 | C::I16 | C::I32 | C::F32 | C::U8 | C::U16 | C::U32 | C::U64 | C::Char | C::Bytes | C::Never | C::Bool | C::String | C::Unit, _) => true,
        Ty::Con(C::Array, args) => args.iter().all(first_order),
        Ty::Tuple(xs) => xs.iter().all(first_order),
        // Already reported.
        Ty::Error => true,
        _ => false,
    }
}

fn callee_name(r: &Resolved, callee: &Expr) -> Option<String> {
    match r.res.get(&callee.id)? {
        Res::Value(ValueRef::Def(d)) => {
            let di = r.def(*d);
            if di.is_std {
                Some(di.name.clone())
            } else {
                None
            }
        }
        Res::Value(ValueRef::Builtin(b)) => {
            let bi = &r.builtins[b.index()];
            Some(match bi.module {
                Some(m) => format!("{}::{}", m, bi.name),
                None => bi.name.to_string(),
            })
        }
        _ => None,
    }
}

fn visit_expr(e: &Expr, g: &mut dyn FnMut(&Expr)) {
    let f = crate::ast::FnDecl {
        vis: crate::ast::Visibility::Private,
        attrs: vec![],
        is_total: false,
        total_kw: None,
        expr_body: true,
        id: e.id,
        name: String::new(),
        name_span: e.span,
        params: vec![],
        ret: None,
        row: None,
        bounds: vec![],
        contracts: vec![],
        body: crate::ast::Block { stmts: vec![], tail: Some(Box::new(e.clone())), span: e.span },
        span: e.span,
        ext: None,
    };
    crate::pkg::kiface::visit_item_exprs(&ItemKind::Fn(f), g);
}

// ---------------------------------------------------------------------------
// C text

/// The header prototype check unit: it includes the package's declared
/// headers, requires each extern and drop function to be declared by them,
/// then redeclares each with the exact prototype Ker calls, so the C
/// compiler rejects any mismatch (`E_EXTERN_SIG_MISMATCH`).
pub fn header_check_unit(headers: &[String], externs: &[(String, String)]) -> String {
    let mut s = String::from("/* Generated by ker: extern \"C\" prototype check (v1.2). */\n#include <stddef.h>\n#include <stdint.h>\n");
    for h in headers {
        s.push_str(&format!("#include \"{}\"\n", h.replace('\\', "\\\\").replace('"', "\\\"")));
    }
    s.push('\n');
    for (i, (sym, _)) in externs.iter().enumerate() {
        s.push_str(&format!("extern char kt_hdrchk_declared_{}[sizeof(&{}) > 0 ? 1 : -1];\n", i, sym));
    }
    for (_, proto) in externs {
        s.push_str(&format!("extern {};\n", proto));
    }
    s
}

/// `(symbol, prototype)` of every C function a package's externs name:
/// each extern, then each foreign type's drop function, in order, once.
pub fn package_prototypes(externs: &[ExternSig]) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    let mut seen = BTreeSet::new();
    for x in externs {
        if seen.insert(x.c_symbol.clone()) {
            out.push((x.c_symbol.clone(), x.c_prototype()));
        }
    }
    for x in externs {
        for t in x.handles() {
            if seen.insert(t.drop.clone()) {
                out.push((t.drop.clone(), prototype("void", &t.drop, &["void *"])));
            }
        }
    }
    out
}

/// The C type of an extern thunk's Ker-side parameter or result.
fn ker_c_type(p: &FfiParam) -> &'static str {
    match p {
        FfiParam::Scalar(s) => s.c_type(),
        _ => "KtHeader *",
    }
}

/// One extern's thunk `static R kt_x_<idx>(KtCtx *, ...)`: the raw C
/// function is declared under a private name bound to its symbol with an
/// assembler label (so no prototype ever collides with a system header),
/// arguments are marshaled, handles checked, and results converted.
pub fn thunk_c(idx: usize, x: &ExternSig) -> String {
    let raw = format!("kt_xr_{idx}");
    let mut s = String::new();
    s.push_str(&format!("/* extern \"C\" {} = {} */\n", x.name, x.c_symbol));
    // The raw declaration.
    let raw_ps = x.c_params();
    let ps = if raw_ps.is_empty() { "void".to_string() } else { raw_ps.join(", ") };
    s.push_str(&format!("extern {} {}({}) __asm__(KT_XSTR(__USER_LABEL_PREFIX__) \"{}\");\n", x.c_ret(), raw, ps, x.c_symbol));
    for t in x.handles() {
        let drop_raw = drop_raw_name(&t.drop);
        s.push_str(&format!("#ifndef KT_DECL_{0}\n#define KT_DECL_{0} 1\nextern void {0}(void *) __asm__(KT_XSTR(__USER_LABEL_PREFIX__) \"{1}\");\n#endif\n", drop_raw, t.drop));
    }
    let ker_ret = match &x.ret {
        FfiRet::Unit => "uint8_t",
        FfiRet::Scalar(s) => s.c_type(),
        FfiRet::Handle(_) | FfiRet::OptHandle(_) => "KtHeader *",
    };
    let mut sig = String::from("KtCtx *kt_ctx");
    for (i, p) in x.params.iter().enumerate() {
        sig.push_str(&format!(", {} kt_a{}", ker_c_type(p), i));
    }
    s.push_str(&format!("KT_MAYBE_UNUSED static {} kt_x_{}({}) {{\n", ker_ret, idx, sig));
    let mut args: Vec<String> = Vec::new();
    let mut commits: Vec<String> = Vec::new();
    for (i, p) in x.params.iter().enumerate() {
        match p {
            FfiParam::Scalar(FfiScalar::Bool) => args.push(format!("(uint8_t)(kt_a{i} ? 1u : 0u)")),
            FfiParam::Scalar(_) => args.push(format!("kt_a{i}")),
            FfiParam::Str | FfiParam::Bytes => {
                s.push_str(&format!("    const KtStorage *kt_s{i} = (const KtStorage *)(const void *)kt_a{i};\n"));
                args.push(format!("(const uint8_t *)kt_s{i}->data"));
                args.push(format!("(size_t)kt_s{i}->bytes"));
            }
            FfiParam::OutBytes => {
                s.push_str(&format!("    KtStorage *kt_s{i} = (KtStorage *)(void *)kt_a{i};\n    size_t kt_n{i} = 0u;\n"));
                args.push(format!("(uint8_t *)kt_s{i}->data"));
                args.push(format!("(size_t)kt_s{i}->bytes"));
                args.push(format!("&kt_n{i}"));
                commits.push(format!("    kt_ffi_out_commit(kt_ctx, kt_a{i}, kt_n{i});\n"));
            }
            FfiParam::Handle(t) => {
                s.push_str(&format!("    void *kt_h{i} = kt_ffi_get(kt_ctx, kt_a{i}, UINT32_C({}));\n", t.tag()));
                args.push(format!("kt_h{i}"));
            }
        }
    }
    let call = format!("{}({})", raw, args.join(", "));
    match &x.ret {
        FfiRet::Unit => {
            s.push_str(&format!("    {call};\n"));
            s.push_str(&commits.concat());
            s.push_str("    return (uint8_t)0;\n");
        }
        FfiRet::Scalar(FfiScalar::Bool) => {
            s.push_str(&format!("    uint8_t kt_r = {call};\n"));
            s.push_str(&commits.concat());
            s.push_str("    return kt_ffi_bool(kt_ctx, kt_r);\n");
        }
        FfiRet::Scalar(sc) => {
            s.push_str(&format!("    {} kt_r = {call};\n", sc.c_type()));
            s.push_str(&commits.concat());
            s.push_str("    return kt_r;\n");
        }
        FfiRet::Handle(t) | FfiRet::OptHandle(t) => {
            let optional = matches!(x.ret, FfiRet::OptHandle(_));
            // Allocate the box and reserve the trap resource before C runs:
            // binding the pointer afterwards cannot fail without releasing it.
            s.push_str(&format!("    KtForeign *kt_box = kt_ffi_box(kt_ctx, UINT32_C({}));\n", t.tag()));
            s.push_str("    KtResource *kt_res = kt_resource_reserve(kt_ctx);\n");
            s.push_str(&format!("    void *kt_p = {call};\n"));
            s.push_str(&format!("    (void)kt_ffi_bind(kt_ctx, kt_box, kt_res, kt_p, {}, {});\n", drop_raw_name(&t.drop), if optional { 1 } else { 0 }));
            s.push_str(&commits.concat());
            s.push_str("    return &kt_box->h;\n");
        }
    }
    s.push_str("}\n");
    s
}

fn drop_raw_name(drop: &str) -> String {
    format!("kt_xd_{}", drop)
}

/// Whether a LIR extern symbol's raw name is an FFI thunk, and its index.
pub fn thunk_index(raw: &str) -> Option<usize> {
    raw.strip_prefix("kt_x_")?.parse().ok()
}

/// The MIR extern name of `FfiCall(idx)`.
pub fn thunk_name(idx: usize) -> String {
    format!("kt_x_{idx}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prototypes_and_tags() {
        let tls = ForeignTy { name: "ker_http::Tls".into(), drop: "kh_tls_free".into() };
        let x = ExternSig {
            name: "ker_http::kh_tls_read".into(),
            package: "ker_http".into(),
            c_symbol: "kh_tls_read".into(),
            params: vec![FfiParam::Handle(tls.clone()), FfiParam::OutBytes],
            ret: FfiRet::Scalar(FfiScalar::I32),
        };
        assert_eq!(x.c_prototype(), "int32_t kh_tls_read(void *, uint8_t *, size_t, size_t *)");
        let y = ExternSig { name: "n".into(), package: "p".into(), c_symbol: "kh_new".into(), params: vec![FfiParam::Str], ret: FfiRet::OptHandle(tls.clone()) };
        assert_eq!(y.c_prototype(), "void *kh_new(const uint8_t *, size_t)");
        let z = ExternSig { name: "n".into(), package: "p".into(), c_symbol: "kh_v".into(), params: vec![], ret: FfiRet::Unit };
        assert_eq!(z.c_prototype(), "void kh_v(void)");
        assert_ne!(tls.tag(), 0);
        assert_eq!(tls.tag() & 1, 1);
        let protos = package_prototypes(&[x, y]);
        assert_eq!(protos.last().unwrap().1, "void kh_tls_free(void *)");
        assert_eq!(thunk_index("kt_x_12"), Some(12));
        assert_eq!(thunk_index("kt_xr_12"), None);
    }
}
