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
//! checking ([`prepare`]), the check that needs inferred types
//! ([`check_program`]: `@exact`), and the C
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

use crate::ast::ItemKind;
use crate::core_ir::{BuiltinOp, Program, Runs};
use crate::diag::Diagnostic;
use crate::ids::*;
use crate::pkg::caps::TrustRecord;
use crate::resolve::{DefKind, Resolved};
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

/// Every extern `roots` answer for: what they reach through calls and
/// trait dispatch, every parameter default of a function reached included.
/// What a run executes is [`runs_extern`]'s.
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

/// The extern that code running `runs` calls first, if any: such code runs
/// only natively (the evaluator traps on [`BuiltinOp::FfiCall`]).
pub fn runs_extern<'p>(p: &'p Program, runs: &Runs<'_>) -> Option<&'p ExternSig> {
    if p.ffi.externs.is_empty() {
        return None;
    }
    let (_, _, i) = runs.find_builtin(|op, _| match op {
        BuiltinOp::FfiCall(i) => Some(i),
        _ => None,
    })?;
    p.ffi.externs.get(i as usize)
}

/// The `E_EVAL_FOREIGN` message for a program whose `main` reaches `ext`.
pub fn eval_foreign_message(ext: &ExternSig) -> String {
    format!(
        "E_EVAL_FOREIGN: `main` reaches the foreign function `{}` (C symbol `{}`), which the reference evaluator cannot call; run it natively (`ker run` without --eval, --record or --replay)",
        ext.name, ext.c_symbol
    )
}

// ---------------------------------------------------------------------------
// Before type checking

/// Placement and C symbol spelling rules, and `trust.ker` binding (stores the
/// result in `r.foreign`). Returns the diagnostics. How the packages of a
/// program share C symbols is [`check_symbols`], over the whole graph.
pub fn prepare(r: &mut Resolved, policy: &ForeignPolicy, sources: &SourceMap) -> Vec<Diagnostic> {
    let mut diags = Vec::new();
    // The first declaration of each C symbol in each package: its item and
    // whether it is a drop function.
    let mut declared: std::collections::BTreeMap<(Option<String>, String), (String, bool)> = std::collections::BTreeMap::new();
    let defs: Vec<DefId> = r.defs.iter().map(|d| d.id).collect();
    for d in defs {
        let di = r.def(d).clone();
        let (block, sym, sym_span, what, item) = match (&di.kind, &r.item(d).kind) {
            (DefKind::Fn, ItemKind::Fn(f)) if f.ext.is_some() => {
                let x = f.ext.as_ref().unwrap();
                let span = x.alias.as_ref().map(|(_, s)| *s).unwrap_or(f.name_span);
                (x.block.clone(), f.c_symbol().unwrap_or("").to_string(), span, "extern function", f.name.clone())
            }
            (DefKind::Type, ItemKind::Type(t)) if t.ext.is_some() => {
                let x = t.ext.as_ref().unwrap();
                if !t.params.is_empty() {
                    diags.push(Diagnostic::error("E_EXTERN_TYPE", di.source, t.name_span, format!("The foreign type `{}` cannot take type parameters: a C handle has one representation.", t.name)));
                }
                (x.block.clone(), x.drop.clone(), x.drop_span, "drop function", t.name.clone())
            }
            _ => continue,
        };
        let pkg = module_package(r, policy, di.module);
        let is_drop = what == "drop function";
        match declared.get(&(pkg.clone(), sym.clone())) {
            None => {
                declared.insert((pkg.clone(), sym.clone()), (item, is_drop));
            }
            Some((_, true)) if is_drop => {}
            Some((first, first_drop)) => {
                let msg = match (first_drop, is_drop) {
                    (false, false) => format!("The C symbol `{}` is already declared by `{}` in this package; declare each C function once.", sym, first),
                    (true, _) => format!("The C symbol `{}` is the drop function of foreign type `{}`, so `{}` cannot also declare it as a callable `extern \"C\" fn`.", sym, first, item),
                    (false, true) => format!("The C symbol `{}` is declared as the callable `extern \"C\" fn` `{}`, so it cannot also be the drop function of foreign type `{}`.", sym, first, item),
                };
                let d = Diagnostic::error("E_EXTERN_DUPLICATE", di.source, sym_span, msg);
                diags.push(if *first_drop || is_drop { d.with_hint("Use `ffi::close(h)` to close a handle early.") } else { d });
            }
        }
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
    }
    let mut fr = ForeignResolved { policy: policy.clone(), ..Default::default() };
    let mut seen_wrappers: std::collections::BTreeMap<DefId, usize> = std::collections::BTreeMap::new();
    for (pkg, rec) in &policy.trust {
        if let Some(w) = wrapper_def(r, policy, pkg, &rec.wrapper) {
            *seen_wrappers.entry(w).or_insert(0) += 1;
        }
    }
    for (pkg, rec) in &policy.trust {
        let Some(w) = wrapper_def(r, policy, pkg, &rec.wrapper) else { continue };
        if seen_wrappers.get(&w).copied().unwrap_or(0) > 1 {
            continue;
        }
        if let Some(cert) = bind_record(r, policy, sources, pkg, rec) {
            fr.certified.entry(cert.extern_def).and_modify(|t| *t &= cert.thread_safe).or_insert(cert.thread_safe);
            fr.trusted.insert(w, cert);
        }
    }
    r.foreign = fr;
    diags
}

/// What a C symbol is to Ker: callable, with its C prototype, or the drop
/// function of foreign handle types.
pub enum SymbolRole<'a> {
    Fn(&'a str),
    Drop,
}

/// One declaration of a C symbol: by `item` (an extern or a handle type) of
/// `package`.
pub struct SymbolDecl<'a> {
    pub package: &'a str,
    pub item: &'a str,
    pub symbol: &'a str,
    pub role: SymbolRole<'a>,
}

/// The packages of a program share one C symbol namespace. A symbol is
/// callable or a drop function, never both (`E_EXTERN_DUPLICATE`); packages
/// that each declare it agree on its prototype (`E_EXTERN_SIG_MISMATCH`).
/// Any number of handle types, in any packages, may share one drop
/// function. Conflicts within one package are [`prepare`]'s, which reports
/// them at their source. Returns the first conflict between packages, as an
/// error code and message.
pub fn check_symbols(decls: &[SymbolDecl]) -> Result<(), (&'static str, String)> {
    let mut by_symbol: BTreeMap<&str, Vec<&SymbolDecl>> = BTreeMap::new();
    for x in decls {
        let prior = by_symbol.entry(x.symbol).or_default();
        for p in prior.iter().filter(|p| p.package != x.package) {
            let (fp, f, dp, d) = match (&p.role, &x.role) {
                (SymbolRole::Drop, SymbolRole::Drop) => continue,
                (SymbolRole::Fn(a), SymbolRole::Fn(b)) => {
                    if a != b {
                        return Err((
                            "E_EXTERN_SIG_MISMATCH",
                            format!(
                                "The C symbol `{}` is declared with incompatible prototypes across packages: `{}` in package `{}` declares `{}`, while `{}` in package `{}` declares `{}`.",
                                x.symbol, p.item, p.package, a, x.item, x.package, b
                            ),
                        ));
                    }
                    continue;
                }
                (SymbolRole::Fn(_), SymbolRole::Drop) => (p.package, p.item, x.package, x.item),
                (SymbolRole::Drop, SymbolRole::Fn(_)) => (x.package, x.item, p.package, p.item),
            };
            return Err((
                "E_EXTERN_DUPLICATE",
                format!(
                    "The C symbol `{}` is the drop function of foreign type `{}` in package `{}` and cannot also be declared as a callable `extern \"C\" fn` (`{}` in package `{}`); use `ffi::close(h)` to close a handle early.",
                    x.symbol, d, dp, f, fp
                ),
            ));
        }
        prior.push(x);
    }
    Ok(())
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

/// Whether a certified wrapper's checked scheme quantifies over any value or
/// record-row type parameter, or carries trait or associated-type constraints.
pub fn wrapper_scheme_is_generic(sc: &crate::types::Scheme) -> bool {
    !sc.bounds.is_empty()
        || !sc.preds.is_empty()
        || sc.kinds.iter().any(|k| *k != crate::types::Kind::EffectRow)
}

/// The externs a wrapper calls directly, and every extern it reaches.
pub fn wrapper_externs(r: &Resolved, d: DefId) -> (BTreeSet<DefId>, BTreeSet<DefId>) {
    let direct: BTreeSet<DefId> = r.graph_with_dispatch().deps(d).iter().copied().filter(|x| is_extern(r, *x)).collect();
    let all = reachable_externs(r, &[d]);
    (direct, all)
}

/// Bind a `trust.ker` record to its wrapper before type checking. The
/// certificate is provisional: [`crate::pkg::kiface::verify_trust`], which
/// every package check runs, refuses a wrapper whose checked type is generic,
/// carries a function or a foreign handle, or performs a `ctl` or `multi`
/// effect, and the package then fails to check.
fn bind_record(r: &Resolved, policy: &ForeignPolicy, sources: &SourceMap, pkg: &str, rec: &TrustRecord) -> Option<TrustCert> {
    let w = wrapper_def(r, policy, pkg, &rec.wrapper)?;
    if wrapper_source_digest(r, policy, sources, w) != rec.source_digest {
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
    if ext_pkg != pkg {
        return None;
    }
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

/// Walk every type reachable from a certified wrapper's signature (`params`,
/// `ret`, effect-row label type arguments, every effect's op parameter/return
/// types, and all ADT/struct constructor fields with cycle guards).
fn walk_wrapper_sig_types(
    r: &Resolved,
    typed: &crate::infer::Typed,
    sig: &crate::types::Ty,
    pred: &dyn Fn(&crate::types::Ty) -> bool,
) -> bool {
    use std::collections::HashSet;
    use crate::types::{Ty, TyCon};

    let mut work: Vec<Ty> = Vec::new();
    let mut seen_adts: HashSet<TypeId> = HashSet::new();
    let mut seen_effs: HashSet<EffectId> = HashSet::new();

    let push_row = |row: &Ty, seen_effs: &mut HashSet<EffectId>, work: &mut Vec<Ty>| {
        let (labels, _) = typed.subst.zonk(row).row_parts();
        for (label, args) in labels {
            work.extend(args.iter().cloned());
            let base = label.split('@').next().unwrap_or(&label);
            for eff in &r.effects {
                if eff.label == base && seen_effs.insert(eff.id) {
                    for op_id in &eff.ops {
                        if let Some(osc) = typed.op_schemes.get(op_id.index()) {
                            let oty = if !args.is_empty() && args.len() == osc.kinds.len() {
                                osc.ty.instantiate(&args)
                            } else {
                                osc.ty.clone()
                            };
                            if let Ty::Fn(ops_ps, ops_ret, ops_row) = typed.subst.zonk(&oty) {
                                work.extend(ops_ps);
                                work.push(*ops_ret);
                                work.push(*ops_row);
                            }
                        }
                    }
                }
            }
        }
    };

    match typed.subst.zonk(sig) {
        Ty::Fn(ps, ret, row) => {
            work.extend(ps);
            work.push(*ret);
            push_row(&row, &mut seen_effs, &mut work);
        }
        other => work.push(other),
    }

    while let Some(raw) = work.pop() {
        let t = typed.subst.zonk(&raw);
        if pred(&t) {
            return true;
        }
        match t {
            Ty::Fn(ps, ret, row) => {
                work.extend(ps);
                work.push(*ret);
                push_row(&row, &mut seen_effs, &mut work);
            }
            Ty::Con(TyCon::Adt(tid), args) => {
                work.extend(args.iter().cloned());
                if seen_adts.insert(tid) {
                    for cid in &r.ty(tid).ctors {
                        if let Some(csc) = typed.ctor_schemes.get(cid.index()) {
                            let cty = if !args.is_empty() && args.len() == csc.kinds.len() {
                                csc.ty.instantiate(&args)
                            } else {
                                csc.ty.clone()
                            };
                            if let Ty::Fn(fields, _, _) = typed.subst.zonk(&cty) {
                                work.extend(fields);
                            }
                        }
                    }
                }
            }
            Ty::Con(_, args) | Ty::Tuple(args) => work.extend(args),
            Ty::Record(row) => {
                let (fields, _) = row.row_parts();
                for (_, fts) in fields {
                    work.extend(fts);
                }
            }
            Ty::RowExt(..) => push_row(&t, &mut seen_effs, &mut work),
            _ => {}
        }
    }
    false
}

/// Whether any type reachable from a certified wrapper's checked scheme (its
/// signature and its associated-type predicates) satisfies `pred`.
fn wrapper_scheme_any(r: &Resolved, typed: &crate::infer::Typed, sc: &crate::types::Scheme, pred: impl Fn(&crate::types::Ty) -> bool) -> bool {
    walk_wrapper_sig_types(r, typed, &sc.ty, &pred)
        || sc.preds.iter().any(|p| match p {
            crate::types::Pred::AssocEq(_, subj, _, rhs) => walk_wrapper_sig_types(r, typed, subj, &pred) || walk_wrapper_sig_types(r, typed, rhs, &pred),
            _ => false,
        })
}

/// Whether a certified wrapper's checked scheme can carry a function: a
/// callback whose effects the certificate must never absorb, or the extern
/// handed out as a value.
pub fn wrapper_scheme_has_function(r: &Resolved, typed: &crate::infer::Typed, sc: &crate::types::Scheme) -> bool {
    wrapper_scheme_any(r, typed, sc, |t| matches!(t, crate::types::Ty::Fn(..)))
}

/// Whether a certified wrapper's checked scheme mentions a foreign handle type.
pub fn wrapper_scheme_mentions_foreign(r: &Resolved, typed: &crate::infer::Typed, sc: &crate::types::Scheme) -> bool {
    wrapper_scheme_any(r, typed, sc, |t| matches!(t, crate::types::Ty::Con(crate::types::TyCon::Adt(id), _) if r.ty(*id).foreign.is_some()))
}

/// Whether a certified wrapper's checked scheme effect row contains an effect
/// with a `ctl` or `multi` operation.
pub fn wrapper_scheme_has_ctl_effect(r: &Resolved, typed: &crate::infer::Typed, sc: &crate::types::Scheme) -> bool {
    let crate::types::Ty::Fn(_, _, row) = typed.subst.zonk(&sc.ty) else { return false };
    row.row_parts().0.iter().any(|(l, _)| {
        r.effect_of_label(l).is_some_and(|eid| {
            r.effect(eid).ops.iter().any(|oid| matches!(r.op(*oid).kind, crate::ast::OpMod::Ctl | crate::ast::OpMod::Multi))
        })
    })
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
    // Ker calls the linker symbol itself, so check that and not a macro of the
    // same name (`#define old_api new_api`).
    for (sym, _) in externs {
        s.push_str(&format!("#undef {sym}\n"));
    }
    for (i, (sym, _)) in externs.iter().enumerate() {
        s.push_str(&format!("extern char kt_hdrchk_declared_{}[sizeof(&{}) > 0 ? 1 : -1];\n", i, sym));
    }
    for (_, proto) in externs {
        s.push_str(&format!("extern {};\n", proto));
    }
    // Emit one pointer reference per declared symbol so the C compiler's
    // assembly reveals any `__asm__` linker-name redirection in the headers.
    for (i, (sym, _)) in externs.iter().enumerate() {
        s.push_str(&format!("void (* const kt_hdrchk_ref_{i})(void) = (void (*)(void))&{sym};\n"));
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
