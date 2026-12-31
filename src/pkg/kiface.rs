//! The `.kiface` typed interface format and the multi-package build
//! coordinator.
//!
//! A `.kiface` file is what a downstream package compiles against. It
//! carries the package's exported symbols with stable
//! `(PkgId, ModId, DefPath)` identity, their inferred type schemes, effect
//! rows, `Owned | Borrowed` parameter summaries and 3-tier hashes; ADT
//! layouts (constructor tags and fields); effect and trait declarations;
//! and the module templates that bounded generic specialization
//! instantiates in clients. Everything is extracted from Ker's real
//! `parser` → `resolve` → `infer` pipeline ([`crate::driver::check`]).
//!
//! Binary layout (all integers little-endian, strings `u32` length + UTF-8):
//!
//! ```text
//! "KERI" | u32 format version | body ... | SHA-256 of everything before it
//! ```
//!
//! [`Kiface::decode`] rejects a wrong magic, truncation, a checksum
//! mismatch, malformed fields, trailing bytes and inconsistent hashes with
//! `E_KIFACE_CORRUPT`, and another format version with `E_KIFACE_VERSION`.
//!
//! [`BuildCoordinator`] builds a workspace in dependency order. A package
//! is recompiled only when its Tier 3 package hash changes: unchanged
//! inputs are a `Fresh` hit without running the frontend; changed inputs
//! with an unchanged semantic hash (comments, a dependency's private
//! non-generic body) are a `Warm` hit; anything else is `Rebuilt`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use super::caps::{capabilities_for_label, Capability, CapsFile, TrustFile, CAPS_FILE, TRUST_FILE};
use super::hash::{hash_package, hash_package_with_numerical, native_digest, HashEngine, HashReport, NativeDigest, PackageScope, ParamMode};
use super::lock::{resolve_locked_workspace, DepGraph, Lockfile, ResolveOptions, ResolvedPackage, LOCK_FILE};
use super::scope::ScopePolicy;
use super::{digest_of, guard_no_symlinks, write_atomic, HashBuf, PkgError, PkgResult, EDITION};
use crate::ast::{Block, Expr, ExprKind, FnDecl, InterpPart, ItemKind, Param, PlaceSeg, Stmt};
use super::manifest::NativePathKind;
use crate::native::link::{
    build_linked_binary_with_native, compile_package_object, object_profile, resolve_homebrew, resolve_pkg_config, CObject, CSourceInput, HomebrewFlags, LinkedReport,
    NativeCompileInput, NativeLinkInputs, ObjectManifest, PkgConfigFlags,
};
use crate::native::NativeOptions;
use crate::driver::{self, CheckOptions, Checked};
use crate::json::Json;
use crate::resolve::{DefId, DefKind, STD_MODULE};
use crate::sha256::sha256;
use crate::types::{label_shown, Ty, TyPrinter};

pub const KIFACE_MAGIC: &[u8; 4] = b"KERI";
/// Format 3 (v0.6) adds the package's `[native]` metadata; format 7 marks
/// the templates clients load whenever they use the package.
pub const KIFACE_FORMAT_VERSION: u32 = 7;
pub const KIFACE_EXT: &str = "kiface";

// ===========================================================================
// Format
// ===========================================================================

/// Stable identity of an exported definition.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SymbolId {
    pub pkg: String,
    /// Module path, `::`-joined (`pkg_a::list`).
    pub module: String,
    /// Path inside the module (`map`).
    pub def_path: String,
}

impl SymbolId {
    pub fn qualified(&self) -> String {
        format!("{}::{}", self.module, self.def_path)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportedSymbol {
    pub id: SymbolId,
    /// `fn`, `let`, `type`, `alias`, `effect`, `trait`, `impl`, `method`.
    pub kind: String,
    /// `kind:qualified` hash key.
    pub key: String,
    /// Human-readable signature (source type-variable names).
    pub signature: String,
    /// Canonical scheme (`t0`, `t1`, ...) with effect row and bounds.
    pub scheme: String,
    pub type_params: Vec<String>,
    /// Concrete effect labels of a function's row.
    pub effect_row: Vec<String>,
    /// The row's open tail variable, if any (`e`).
    pub effect_tail: Option<String>,
    pub is_total: bool,
    pub may_diverge: bool,
    pub is_generic: bool,
    pub attrs: Vec<String>,
    pub param_modes: Vec<ParamMode>,
    pub ast_def_hash: String,
    pub abi_iface_hash: String,
    /// For a generic: the digest of everything its specialization consumes.
    pub semantic_dep_hash: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CtorIface {
    pub tag: u32,
    pub name: String,
    /// `(field name or "", field type)`.
    pub fields: Vec<(String, String)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdtIface {
    pub id: SymbolId,
    pub params: Vec<String>,
    pub opaque: bool,
    pub is_struct: bool,
    pub ctors: Vec<CtorIface>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EffectIface {
    pub id: SymbolId,
    pub is_cap: bool,
    pub params: Vec<String>,
    /// `kind name(T, ...) -> R` per operation.
    pub ops: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraitIface {
    pub id: SymbolId,
    pub param: String,
    pub supertraits: Vec<String>,
    pub assoc_types: Vec<String>,
    /// `(signature, is_total, has_default)` per method.
    pub methods: Vec<(String, bool, bool)>,
}

/// A module's source, instantiated by clients for bounded specialization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Template {
    pub module: String,
    pub source: String,
    pub digest: String,
    /// The module declares an impl for a trait and a type that are both
    /// declared in other modules. Code that never names the module can
    /// still need such an impl, so clients load the module whenever they
    /// use the package. An impl of the module's own trait or for its own
    /// type needs no such care: whatever names that trait or type loads it.
    pub outside_impls: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Kiface {
    pub pkg_id: String,
    pub edition: String,
    pub compiler_build_id: String,
    pub abi_iface_hash: String,
    pub semantic_dep_hash: String,
    /// Sorted by key.
    pub exports: Vec<ExportedSymbol>,
    pub adts: Vec<AdtIface>,
    pub effects: Vec<EffectIface>,
    pub traits: Vec<TraitIface>,
    /// Sorted by module.
    pub templates: Vec<Template>,
    /// Every host capability the package's checked code can exercise
    /// (format v2): effect rows anywhere in the types of all its
    /// definitions (private helpers, impl methods, returned closures,
    /// default arguments) and of its data types' fields. Sorted names.
    /// `NativeFFI` is listed exactly when [`Kiface::native`] is present.
    pub capabilities: Vec<String>,
    /// The package's C code (format v3): what its `[native]` table compiles
    /// and links, with the digest of every input, so `ker audit` and
    /// `ker iface` show every C-wrapped dependency.
    pub native: Option<NativeIface>,
    /// The package's `[numerical] backend` (format v4): `reference`,
    /// `accelerate` or `openblas`.
    pub numerical: String,
    /// The device names the package's own code opens (format v5), sorted:
    /// every `device::open("name")` site on its checked AST (functions,
    /// impl methods, trait defaults, closures, tests, ...). `ker.caps`
    /// enforcement reads them from here.
    pub devices: Vec<String>,
    /// v1.2 Wave 3 (format v6): the package's `extern "C"` functions, by
    /// qualified name, with their C symbol and prototype. Part of the ABI
    /// hash; `ker audit` reports them and `ker.caps` requires `Foreign`.
    pub externs: Vec<ExternIface>,
    /// v1.2 Wave 3 (format v6): its foreign handle types `(qualified name,
    /// C drop function)`.
    pub foreign_types: Vec<(String, String)>,
    /// v1.2 Wave 3 (format v6): the package's verified `trust.ker`
    /// records. A client re-binds each to the wrapper it names (by package
    /// and name, source digest, C symbol and native digest) before trusting it.
    pub trusted: Vec<super::caps::TrustRecord>,
}

/// One `extern "C"` function in `.kiface`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternIface {
    pub name: String,
    pub symbol: String,
    pub prototype: String,
}

/// The `extern "C"` functions and foreign handle types a package owns.
pub fn foreign_parts(c: &Checked, scope: &PackageScope) -> (Vec<ExternIface>, Vec<(String, String)>) {
    let r = &c.resolved;
    let mut externs: Vec<ExternIface> = r
        .defs
        .iter()
        .filter(|d| scope.owns(d))
        .filter_map(|d| c.typed.externs.get(&d.id))
        .map(|x| ExternIface { name: x.name.clone(), symbol: x.c_symbol.clone(), prototype: x.c_prototype() })
        .collect();
    externs.sort_by(|a, b| a.name.cmp(&b.name));
    let mut types: Vec<(String, String)> = r
        .types
        .iter()
        .filter(|ti| ti.def.is_some_and(|d| scope.owns(r.def(d))))
        .filter_map(|ti| crate::ffi::foreign_ty(r, ti))
        .map(|f| (f.name, f.drop))
        .collect();
    types.sort();
    (externs, types)
}

/// `(symbol, C11 prototype)` of every C function a package's externs name:
/// each extern, then each handle type's drop function.
pub fn extern_prototypes(externs: &[ExternIface], types: &[(String, String)]) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = externs.iter().map(|x| (x.symbol.clone(), x.prototype.clone())).collect();
    for (_, drop) in types {
        if !out.iter().any(|(s, _)| s == drop) {
            out.push((drop.clone(), format!("void {}(void *)", drop)));
        }
    }
    out
}

/// The C symbol rules ([`crate::ffi::check_symbols`]) over every package of
/// `graph`: each dependency's interface, and `root`'s foreign surface (its
/// externs and handle types, from its check).
fn check_c_symbols(graph: &DepGraph, built: &BTreeMap<String, Kiface>, root: (&str, &(Vec<ExternIface>, Vec<(String, String)>))) -> PkgResult<()> {
    use crate::ffi::{SymbolDecl, SymbolRole};
    let mut decls = Vec::new();
    for pkg in &graph.order {
        let (externs, types) = if pkg == root.0 {
            (root.1 .0.as_slice(), root.1 .1.as_slice())
        } else if let Some(k) = built.get(pkg) {
            (k.externs.as_slice(), k.foreign_types.as_slice())
        } else {
            continue;
        };
        decls.extend(externs.iter().map(|x| SymbolDecl { package: pkg, item: &x.name, symbol: &x.symbol, role: SymbolRole::Fn(&x.prototype) }));
        decls.extend(types.iter().map(|(ty, drop)| SymbolDecl { package: pkg, item: ty, symbol: drop, role: SymbolRole::Drop }));
    }
    crate::ffi::check_symbols(&decls).map_err(|(code, msg)| PkgError::new(code, msg))
}

/// See [`Template::outside_impls`].
fn has_outside_impls(c: &Checked, m: usize) -> bool {
    let r = &c.resolved;
    r.impls.iter().filter(|i| i.module == m).any(|i| {
        let own_trait = i.trait_id.is_some_and(|t| r.trait_(t).module == m);
        let mut own_type = false;
        if let Some(head) = c.typed.impl_heads.get(&i.id) {
            head.ty.walk(&mut |t| own_type |= matches!(t, Ty::Con(crate::types::TyCon::Adt(id), _) if r.ty(*id).module == m));
        }
        !own_trait && !own_type
    })
}

/// Hash a package's foreign surface into its ABI hash (nothing when it has
/// none, so packages without C keep their v1.1 hashes).
pub(crate) fn hash_foreign(h: &mut HashBuf, externs: &[ExternIface], types: &[(String, String)]) {
    if externs.is_empty() && types.is_empty() {
        return;
    }
    h.str("foreign").u64(externs.len() as u64);
    for x in externs {
        h.str(&x.name).str(&x.symbol).str(&x.prototype);
    }
    h.u64(types.len() as u64);
    for (n, d) in types {
        h.str(n).str(d);
    }
}

/// One platform subtable (`[native.macos]` or `[native.linux]`) in `.kiface`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NativePlatformIface {
    pub c_sources: Vec<(String, String)>,
    pub headers: Vec<(String, String)>,
    pub include_dirs: Vec<String>,
    pub libs: Vec<String>,
    pub pkg_config: Vec<String>,
    pub frameworks: Vec<String>,
    pub homebrew: Vec<String>,
}

impl NativePlatformIface {
    pub fn from_digest(d: &super::hash::NativePlatformDigest) -> NativePlatformIface {
        let pairs = |v: &[super::hash::NativeFileDigest]| v.iter().map(|f| (f.path.clone(), f.digest.clone())).collect();
        NativePlatformIface {
            c_sources: pairs(&d.c_sources),
            headers: pairs(&d.headers),
            include_dirs: d.include_dirs.clone(),
            libs: d.libs.clone(),
            pkg_config: d.pkg_config.clone(),
            frameworks: d.frameworks.clone(),
            homebrew: d.homebrew.clone(),
        }
    }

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
        let files = |v: &[(String, String)]| Json::Array(v.iter().map(|(p, d)| Json::obj().with("path", p.as_str()).with("digest", d.as_str())).collect());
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

/// A package's `[native]` metadata as clients and audits see it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeIface {
    /// `(path, sha256 digest)` of each C source, in declaration order.
    pub c_sources: Vec<(String, String)>,
    /// `(path, sha256 digest)` of each declared header.
    pub headers: Vec<(String, String)>,
    pub include_dirs: Vec<String>,
    pub libs: Vec<String>,
    pub pkg_config: Vec<String>,
    pub macos: NativePlatformIface,
    pub linux: NativePlatformIface,
    /// [`super::hash::NativeDigest::digest`]: over every C input (portable across OSes).
    pub digest: String,
}

impl NativeIface {
    pub fn from_digest(d: &NativeDigest) -> NativeIface {
        let pairs = |v: &[super::hash::NativeFileDigest]| v.iter().map(|f| (f.path.clone(), f.digest.clone())).collect();
        NativeIface {
            c_sources: pairs(&d.c_sources),
            headers: pairs(&d.headers),
            include_dirs: d.include_dirs.clone(),
            libs: d.libs.clone(),
            pkg_config: d.pkg_config.clone(),
            macos: NativePlatformIface::from_digest(&d.macos),
            linux: NativePlatformIface::from_digest(&d.linux),
            digest: d.digest.clone(),
        }
    }

    pub fn to_json(&self) -> Json {
        let files = |v: &[(String, String)]| Json::Array(v.iter().map(|(p, d)| Json::obj().with("path", p.as_str()).with("digest", d.as_str())).collect());
        let strs = |v: &[String]| Json::Array(v.iter().map(|s| Json::from(s.as_str())).collect());
        Json::obj()
            .with("requires", Capability::NativeFFI.as_str())
            .with("c_sources", files(&self.c_sources))
            .with("headers", files(&self.headers))
            .with("include_dirs", strs(&self.include_dirs))
            .with("libs", strs(&self.libs))
            .with("pkg_config", strs(&self.pkg_config))
            .with("macos", self.macos.to_json())
            .with("linux", self.linux.to_json())
            .with("digest", self.digest.as_str())
    }
}

struct W {
    out: Vec<u8>,
    /// A length did not fit the format's `u32` (the encoding is invalid).
    overflow: bool,
}

impl W {
    fn u8(&mut self, v: u8) {
        self.out.push(v);
    }
    fn u32(&mut self, v: u32) {
        self.out.extend_from_slice(&v.to_le_bytes());
    }
    /// A length or count, checked against `u32` (never truncated).
    fn len(&mut self, n: usize) {
        match u32::try_from(n) {
            Ok(v) => self.u32(v),
            Err(_) => {
                self.overflow = true;
                self.u32(u32::MAX);
            }
        }
    }
    fn bool(&mut self, b: bool) {
        self.u8(b as u8);
    }
    fn str(&mut self, s: &str) {
        self.len(s.len());
        self.out.extend_from_slice(s.as_bytes());
    }
    fn strs(&mut self, v: &[String]) {
        self.len(v.len());
        for s in v {
            self.str(s);
        }
    }
    fn id(&mut self, id: &SymbolId) {
        self.str(&id.pkg);
        self.str(&id.module);
        self.str(&id.def_path);
    }
}

struct R<'a> {
    b: &'a [u8],
    i: usize,
}

// Smallest encoded size of each record kind (all strings empty, all lists
// empty): `R::count` rejects counts the remaining bytes cannot hold.
const MIN_STR: usize = 4;
const MIN_ID: usize = 3 * MIN_STR;
const MIN_EXPORT: usize = MIN_ID + 4 * MIN_STR + 2 * 4 + 1 + 3 + 4 + 4 + 3 * MIN_STR;
const MIN_PARAM_MODE: usize = 1;
const MIN_ADT: usize = MIN_ID + 4 + 2 + 4;
const MIN_CTOR: usize = 4 + MIN_STR + 4;
const MIN_FIELD: usize = 2 * MIN_STR;
const MIN_EFFECT: usize = MIN_ID + 1 + 4 + 4;
const MIN_TRAIT: usize = MIN_ID + MIN_STR + 4 + 4 + 4;
const MIN_METHOD: usize = MIN_STR + 2;
const MIN_TEMPLATE: usize = 3 * MIN_STR + 1;

fn corrupt(msg: impl Into<String>) -> PkgError {
    PkgError::new("E_KIFACE_CORRUPT", msg)
}

impl<'a> R<'a> {
    fn take(&mut self, n: usize) -> PkgResult<&'a [u8]> {
        if self.b.len() - self.i < n {
            return Err(corrupt("truncated .kiface"));
        }
        let s = &self.b[self.i..self.i + n];
        self.i += n;
        Ok(s)
    }
    fn u8(&mut self) -> PkgResult<u8> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> PkgResult<u32> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn bool(&mut self) -> PkgResult<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            x => Err(corrupt(format!("invalid boolean byte {}", x))),
        }
    }
    /// An element count whose elements each take at least `min_size`
    /// encoded bytes: a count the rest of the file cannot hold is corrupt,
    /// so a forged count never drives a large allocation (audit A19).
    fn count(&mut self, min_size: usize) -> PkgResult<usize> {
        let n = self.u32()? as usize;
        let remaining = self.b.len() - self.i;
        if n.checked_mul(min_size.max(1)).map_or(true, |need| need > remaining) {
            return Err(corrupt("element count exceeds the file size"));
        }
        Ok(n)
    }
    /// A vector for `n` elements (already bounded by [`Self::count`]),
    /// reporting allocation failure instead of aborting.
    fn vec<T>(n: usize) -> PkgResult<Vec<T>> {
        let mut v = Vec::new();
        v.try_reserve_exact(n).map_err(|_| corrupt("cannot allocate the decoded .kiface"))?;
        Ok(v)
    }
    fn str(&mut self) -> PkgResult<String> {
        let n = self.u32()? as usize;
        let s = self.take(n)?;
        String::from_utf8(s.to_vec()).map_err(|_| corrupt("invalid UTF-8 in .kiface"))
    }
    fn name(&mut self) -> PkgResult<String> {
        let s = self.str()?;
        if !crate::lexer::ident_within_limit(&s) {
            return Err(corrupt(format!("name in .kiface exceeds {} bytes", crate::lexer::MAX_IDENT_BYTES)));
        }
        Ok(s)
    }
    fn path_name(&mut self) -> PkgResult<String> {
        let s = self.str()?;
        if !s.split("::").all(crate::lexer::ident_within_limit) {
            return Err(corrupt(format!("name segment in .kiface exceeds {} bytes", crate::lexer::MAX_IDENT_BYTES)));
        }
        Ok(s)
    }
    fn template_module(&mut self) -> PkgResult<String> {
        let s = self.path_name()?;
        let parts: Vec<String> = s.split("::").map(str::to_string).collect();
        if !driver::module_path_within_limit(&parts) {
            return Err(corrupt(format!("module path in .kiface exceeds {} bytes", driver::MAX_MODULE_PATH_BYTES)));
        }
        Ok(s)
    }
    fn strs(&mut self) -> PkgResult<Vec<String>> {
        let n = self.count(MIN_STR)?;
        let mut v = Self::vec(n)?;
        for _ in 0..n {
            v.push(self.str()?);
        }
        Ok(v)
    }
    fn id(&mut self) -> PkgResult<SymbolId> {
        Ok(SymbolId { pkg: self.str()?, module: self.str()?, def_path: self.str()? })
    }
}

impl Kiface {
    /// The package ABI hash, recomputed from the exports. It matches
    /// [`HashReport::abi_iface_hash`] for the same package.
    pub fn compute_abi_hash(&self) -> String {
        let mut h = HashBuf::new("ker.pkg.abi/v1");
        h.str(&self.pkg_id);
        let mut exports: Vec<&ExportedSymbol> = self.exports.iter().collect();
        exports.sort_by(|a, b| a.key.cmp(&b.key));
        for e in exports {
            h.str(&e.key).str(&e.abi_iface_hash);
        }
        hash_foreign(&mut h, &self.externs, &self.foreign_types);
        h.digest()
    }

    pub fn export(&self, qualified: &str) -> Option<&ExportedSymbol> {
        self.exports.iter().find(|e| e.id.qualified() == qualified)
    }

    pub fn template(&self, module: &str) -> Option<&Template> {
        self.templates.iter().find(|t| t.module == module)
    }

    /// Module `path` of this dependency, as its clients load it: with the
    /// modules that come along whenever the package is used.
    pub fn module_source(&self, path: &[String]) -> Option<driver::ModuleSource> {
        let module = path.join("::");
        let t = self.template(&module)?;
        Some(driver::ModuleSource {
            name: format!("kiface:{}/{}", self.pkg_id, module),
            text: t.source.clone(),
            origin: driver::Origin { package: Some(self.pkg_id.clone()), is_dep: true },
            companions: self.templates.iter().filter(|t| t.outside_impls).map(|t| t.module.split("::").map(str::to_string).collect()).collect(),
        })
    }

    /// Canonical binary encoding.
    ///
    /// # Panics
    /// When a string or list is longer than the format's `u32` lengths
    /// allow (more than 4 GiB); [`Kiface::try_encode`] reports it instead.
    pub fn encode(&self) -> Vec<u8> {
        self.try_encode().expect("a .kiface field exceeds the format's u32 length")
    }

    /// [`Kiface::encode`], failing with `E_KIFACE_TOO_LARGE` when a length
    /// does not fit the format's `u32` (never a truncated length).
    pub fn try_encode(&self) -> PkgResult<Vec<u8>> {
        self.encode_parts(true)
    }

    /// Frontend reuse includes all interface metadata and module names.
    /// Source text and its digest are location-sensitive, unlike the
    /// semantic hashes. Only the full encoding is written to disk.
    fn encode_parts(&self, with_source: bool) -> PkgResult<Vec<u8>> {
        let mut w = W { out: Vec::new(), overflow: false };
        w.out.extend_from_slice(KIFACE_MAGIC);
        w.u32(KIFACE_FORMAT_VERSION);
        w.str(&self.pkg_id);
        w.str(&self.edition);
        w.str(&self.compiler_build_id);
        w.str(&self.abi_iface_hash);
        w.str(&self.semantic_dep_hash);
        w.len(self.exports.len());
        for e in &self.exports {
            w.id(&e.id);
            w.str(&e.kind);
            w.str(&e.key);
            w.str(&e.signature);
            w.str(&e.scheme);
            w.strs(&e.type_params);
            w.strs(&e.effect_row);
            w.bool(e.effect_tail.is_some());
            if let Some(t) = &e.effect_tail {
                w.str(t);
            }
            w.bool(e.is_total);
            w.bool(e.may_diverge);
            w.bool(e.is_generic);
            w.strs(&e.attrs);
            w.len(e.param_modes.len());
            for m in &e.param_modes {
                w.u8(match m {
                    ParamMode::Owned => 1,
                    ParamMode::Borrowed => 2,
                });
            }
            w.str(&e.ast_def_hash);
            w.str(&e.abi_iface_hash);
            w.str(&e.semantic_dep_hash);
        }
        w.len(self.adts.len());
        for a in &self.adts {
            w.id(&a.id);
            w.strs(&a.params);
            w.bool(a.opaque);
            w.bool(a.is_struct);
            w.len(a.ctors.len());
            for c in &a.ctors {
                w.u32(c.tag);
                w.str(&c.name);
                w.len(c.fields.len());
                for (n, t) in &c.fields {
                    w.str(n);
                    w.str(t);
                }
            }
        }
        w.len(self.effects.len());
        for e in &self.effects {
            w.id(&e.id);
            w.bool(e.is_cap);
            w.strs(&e.params);
            w.strs(&e.ops);
        }
        w.len(self.traits.len());
        for t in &self.traits {
            w.id(&t.id);
            w.str(&t.param);
            w.strs(&t.supertraits);
            w.strs(&t.assoc_types);
            w.len(t.methods.len());
            for (s, total, default) in &t.methods {
                w.str(s);
                w.bool(*total);
                w.bool(*default);
            }
        }
        w.len(self.templates.len());
        for t in &self.templates {
            w.str(&t.module);
            w.bool(t.outside_impls);
            if with_source {
                w.str(&t.source);
                w.str(&t.digest);
            }
        }
        w.strs(&self.capabilities);
        w.bool(self.native.is_some());
        if let Some(n) = &self.native {
            for files in [&n.c_sources, &n.headers] {
                w.len(files.len());
                for (p, d) in files {
                    w.str(p);
                    w.str(d);
                }
            }
            w.strs(&n.include_dirs);
            w.strs(&n.libs);
            w.strs(&n.pkg_config);
            for plat in [&n.macos, &n.linux] {
                for files in [&plat.c_sources, &plat.headers] {
                    w.len(files.len());
                    for (p, d) in files {
                        w.str(p);
                        w.str(d);
                    }
                }
                w.strs(&plat.include_dirs);
                w.strs(&plat.libs);
                w.strs(&plat.pkg_config);
                w.strs(&plat.frameworks);
                w.strs(&plat.homebrew);
            }
            w.str(&n.digest);
        }
        w.str(&self.numerical);
        w.strs(&self.devices);
        w.len(self.externs.len());
        for x in &self.externs {
            w.str(&x.name);
            w.str(&x.symbol);
            w.str(&x.prototype);
        }
        w.len(self.foreign_types.len());
        for (n, d) in &self.foreign_types {
            w.str(n);
            w.str(d);
        }
        w.len(self.trusted.len());
        for t in &self.trusted {
            w.str(&t.wrapper);
            w.str(&t.symbol);
            w.str(&t.foreign_lib_digest);
            w.str(&t.source_digest);
            w.str(&t.reviewer);
            w.str(&t.note);
            w.bool(t.thread_safe);
        }
        if w.overflow {
            return Err(PkgError::new("E_KIFACE_TOO_LARGE", format!("the .kiface of `{}` has a field longer than 4 GiB", self.pkg_id)));
        }
        let sum = sha256(&w.out);
        w.out.extend_from_slice(&sum);
        Ok(w.out)
    }

    /// Decode and validate.
    pub fn decode(bytes: &[u8]) -> PkgResult<Kiface> {
        if bytes.len() < 8 || &bytes[..4] != KIFACE_MAGIC {
            return Err(corrupt("not a .kiface file (bad magic)"));
        }
        let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        if version != KIFACE_FORMAT_VERSION {
            return Err(PkgError::new("E_KIFACE_VERSION", format!(".kiface format version {} is not supported (expected {}); rebuild the dependency", version, KIFACE_FORMAT_VERSION)));
        }
        if bytes.len() < 8 + 32 {
            return Err(corrupt("truncated .kiface"));
        }
        let (body, sum) = bytes.split_at(bytes.len() - 32);
        if sha256(body)[..] != sum[..] {
            return Err(corrupt(".kiface checksum mismatch (damaged or tampered)"));
        }
        let mut r = R { b: body, i: 8 };
        let pkg_id = r.name()?;
        let edition = r.str()?;
        let compiler_build_id = r.str()?;
        let abi_iface_hash = r.str()?;
        let semantic_dep_hash = r.str()?;
        let n = r.count(MIN_EXPORT)?;
        let mut exports = R::vec(n)?;
        for _ in 0..n {
            let id = r.id()?;
            let kind = r.str()?;
            let key = r.str()?;
            let signature = r.str()?;
            let scheme = r.str()?;
            let type_params = r.strs()?;
            let effect_row = r.strs()?;
            let effect_tail = if r.bool()? { Some(r.str()?) } else { None };
            let is_total = r.bool()?;
            let may_diverge = r.bool()?;
            let is_generic = r.bool()?;
            let attrs = r.strs()?;
            let nm = r.count(MIN_PARAM_MODE)?;
            let mut param_modes = R::vec(nm)?;
            for _ in 0..nm {
                param_modes.push(match r.u8()? {
                    1 => ParamMode::Owned,
                    2 => ParamMode::Borrowed,
                    x => return Err(corrupt(format!("invalid parameter mode {}", x))),
                });
            }
            let ast_def_hash = r.str()?;
            let abi_iface_hash = r.str()?;
            let semantic_dep_hash = r.str()?;
            exports.push(ExportedSymbol {
                id,
                kind,
                key,
                signature,
                scheme,
                type_params,
                effect_row,
                effect_tail,
                is_total,
                may_diverge,
                is_generic,
                attrs,
                param_modes,
                ast_def_hash,
                abi_iface_hash,
                semantic_dep_hash,
            });
        }
        let n = r.count(MIN_ADT)?;
        let mut adts = R::vec(n)?;
        for _ in 0..n {
            let id = r.id()?;
            let params = r.strs()?;
            let opaque = r.bool()?;
            let is_struct = r.bool()?;
            let nc = r.count(MIN_CTOR)?;
            let mut ctors = R::vec(nc)?;
            for _ in 0..nc {
                let tag = r.u32()?;
                let name = r.str()?;
                let nf = r.count(MIN_FIELD)?;
                let mut fields = R::vec(nf)?;
                for _ in 0..nf {
                    fields.push((r.str()?, r.str()?));
                }
                ctors.push(CtorIface { tag, name, fields });
            }
            adts.push(AdtIface { id, params, opaque, is_struct, ctors });
        }
        let n = r.count(MIN_EFFECT)?;
        let mut effects = R::vec(n)?;
        for _ in 0..n {
            effects.push(EffectIface { id: r.id()?, is_cap: r.bool()?, params: r.strs()?, ops: r.strs()? });
        }
        let n = r.count(MIN_TRAIT)?;
        let mut traits = R::vec(n)?;
        for _ in 0..n {
            let id = r.id()?;
            let param = r.str()?;
            let supertraits = r.strs()?;
            let assoc_types = r.strs()?;
            let nm = r.count(MIN_METHOD)?;
            let mut methods = R::vec(nm)?;
            for _ in 0..nm {
                methods.push((r.str()?, r.bool()?, r.bool()?));
            }
            traits.push(TraitIface { id, param, supertraits, assoc_types, methods });
        }
        let n = r.count(MIN_TEMPLATE)?;
        let mut templates = R::vec(n)?;
        for _ in 0..n {
            templates.push(Template { module: r.template_module()?, outside_impls: r.bool()?, source: r.str()?, digest: r.str()? });
        }
        let capabilities = r.strs()?;
        let native = if r.bool()? {
            let read_pairs = |r: &mut R<'_>| -> PkgResult<Vec<(String, String)>> {
                let n = r.count(MIN_FIELD)?;
                let mut files = R::vec(n)?;
                for _ in 0..n {
                    files.push((r.str()?, r.str()?));
                }
                Ok(files)
            };
            let c_sources = read_pairs(&mut r)?;
            let headers = read_pairs(&mut r)?;
            let include_dirs = r.strs()?;
            let libs = r.strs()?;
            let pkg_config = r.strs()?;
            let mut plats = Vec::with_capacity(2);
            for _ in 0..2 {
                let pc_sources = read_pairs(&mut r)?;
                let pheaders = read_pairs(&mut r)?;
                plats.push(NativePlatformIface {
                    c_sources: pc_sources,
                    headers: pheaders,
                    include_dirs: r.strs()?,
                    libs: r.strs()?,
                    pkg_config: r.strs()?,
                    frameworks: r.strs()?,
                    homebrew: r.strs()?,
                });
            }
            let linux = plats.pop().unwrap_or_default();
            let macos = plats.pop().unwrap_or_default();
            Some(NativeIface { c_sources, headers, include_dirs, libs, pkg_config, macos, linux, digest: r.str()? })
        } else {
            None
        };
        let numerical = r.str()?;
        if super::manifest::NumericalBackend::parse(&numerical).is_none() {
            return Err(corrupt(format!("unknown [numerical] backend `{}`", numerical)));
        }
        let devices = r.strs()?;
        if devices.iter().any(String::is_empty) || devices.windows(2).any(|w| w[0] >= w[1]) {
            return Err(corrupt("device names must be non-empty, sorted and unique"));
        }
        let mut externs = Vec::new();
        for _ in 0..r.u32()? {
            externs.push(ExternIface { name: r.str()?, symbol: r.str()?, prototype: r.str()? });
        }
        let mut foreign_types = Vec::new();
        for _ in 0..r.u32()? {
            foreign_types.push((r.str()?, r.str()?));
        }
        let mut trusted = Vec::new();
        for _ in 0..r.u32()? {
            trusted.push(super::caps::TrustRecord {
                wrapper: r.path_name()?,
                symbol: r.str()?,
                foreign_lib_digest: r.str()?,
                source_digest: r.str()?,
                reviewer: r.str()?,
                note: r.str()?,
                thread_safe: r.bool()?,
                line: 0,
            });
        }
        if r.i != body.len() {
            return Err(corrupt("trailing bytes in .kiface"));
        }
        let k = Kiface { pkg_id, edition, compiler_build_id, abi_iface_hash, semantic_dep_hash, exports, adts, effects, traits, templates, capabilities, native, numerical, devices, externs, foreign_types, trusted };
        if k.compute_abi_hash() != k.abi_iface_hash {
            return Err(corrupt("abi_iface_hash does not match the exported symbols"));
        }
        for t in &k.templates {
            if digest_of(t.source.as_bytes()) != t.digest {
                return Err(corrupt(format!("template `{}` does not match its digest", t.module)));
            }
        }
        if let Some(c) = k.capabilities.iter().find(|c| Capability::parse(c).is_none()) {
            return Err(corrupt(format!("unknown capability `{}`", c)));
        }
        // A `.kiface` cannot hide C code: `NativeFFI` is listed exactly
        // when native metadata is present, and every digest is well formed.
        let lists_ffi = k.capabilities.iter().any(|c| c == Capability::NativeFFI.as_str());
        if lists_ffi != k.native.is_some() {
            return Err(corrupt("`NativeFFI` and the [native] metadata disagree"));
        }
        if let Some(n) = &k.native {
            let digests = n
                .c_sources
                .iter()
                .chain(&n.headers)
                .chain(&n.macos.c_sources)
                .chain(&n.macos.headers)
                .chain(&n.linux.c_sources)
                .chain(&n.linux.headers)
                .map(|(_, d)| d)
                .chain(std::iter::once(&n.digest));
            if let Some(bad) = digests.into_iter().find(|d| !super::is_sha256_digest(d)) {
                return Err(corrupt(format!("[native] digest `{}` is not a sha256: digest", bad)));
            }
        }
        if k.edition != EDITION {
            return Err(PkgError::new("E_KIFACE_VERSION", format!(".kiface edition `{}` is not supported (expected `{}`)", k.edition, EDITION)));
        }
        Ok(k)
    }

    pub fn read(path: &Path) -> PkgResult<Kiface> {
        let bytes = std::fs::read(path).map_err(|e| PkgError::new("E_KIFACE_MISSING", format!("{}: {}", path.display(), e)))?;
        Kiface::decode(&bytes).map_err(|e| e.in_file(&path.display().to_string()))
    }

    /// The host capabilities this package can exercise: every capability
    /// in an effect row anywhere in its checked code (not only the
    /// top-level rows of exported functions; audit F-B2), plus those
    /// exported rows.
    pub fn required_capabilities(&self) -> BTreeSet<Capability> {
        let rows = self.exports.iter().flat_map(|e| e.effect_row.iter()).flat_map(|l| capabilities_for_label(l));
        let all = self.capabilities.iter().filter_map(|c| Capability::parse(c));
        // v1.2 Wave 3: `extern "C"` functions perform `Foreign`, whatever
        // trust.ker erases from the rows of their wrappers.
        let ffi = (!self.externs.is_empty()).then_some(Capability::Foreign);
        rows.chain(all).chain(ffi).collect()
    }

    /// `ker iface --json` (schema version 2).
    pub fn to_json(&self) -> Json {
        let id = |i: &SymbolId| Json::obj().with("pkg", i.pkg.as_str()).with("module", i.module.as_str()).with("def_path", i.def_path.as_str());
        let strs = |v: &[String]| Json::Array(v.iter().map(|s| Json::from(s.as_str())).collect());
        let exports: Vec<Json> = self
            .exports
            .iter()
            .map(|e| {
                Json::obj()
                    .with("id", id(&e.id))
                    .with("kind", e.kind.as_str())
                    .with("signature", e.signature.as_str())
                    .with("scheme", e.scheme.as_str())
                    .with("type_params", strs(&e.type_params))
                    .with("effect_row", strs(&e.effect_row))
                    .with("effect_tail", e.effect_tail.as_deref().map(Json::from).unwrap_or(Json::Null))
                    .with("total", e.is_total)
                    .with("may_diverge", e.may_diverge)
                    .with("generic", e.is_generic)
                    .with("attrs", strs(&e.attrs))
                    .with("param_modes", Json::Array(e.param_modes.iter().map(|m| Json::from(m.as_str())).collect()))
                    .with("ast_def_hash", e.ast_def_hash.as_str())
                    .with("abi_iface_hash", e.abi_iface_hash.as_str())
                    .with("semantic_dep_hash", e.semantic_dep_hash.as_str())
            })
            .collect();
        let adts: Vec<Json> = self
            .adts
            .iter()
            .map(|a| {
                let ctors: Vec<Json> = a
                    .ctors
                    .iter()
                    .map(|c| {
                        let fields: Vec<Json> = c.fields.iter().map(|(n, t)| Json::obj().with("name", n.as_str()).with("type", t.as_str())).collect();
                        Json::obj().with("tag", c.tag).with("name", c.name.as_str()).with("fields", Json::Array(fields))
                    })
                    .collect();
                Json::obj().with("id", id(&a.id)).with("params", strs(&a.params)).with("opaque", a.opaque).with("struct", a.is_struct).with("ctors", Json::Array(ctors))
            })
            .collect();
        let effects: Vec<Json> = self.effects.iter().map(|e| Json::obj().with("id", id(&e.id)).with("cap", e.is_cap).with("params", strs(&e.params)).with("ops", strs(&e.ops))).collect();
        let traits: Vec<Json> = self
            .traits
            .iter()
            .map(|t| {
                let methods: Vec<Json> = t.methods.iter().map(|(s, tot, def)| Json::obj().with("signature", s.as_str()).with("total", *tot).with("default", *def)).collect();
                Json::obj().with("id", id(&t.id)).with("param", t.param.as_str()).with("supertraits", strs(&t.supertraits)).with("assoc_types", strs(&t.assoc_types)).with("methods", Json::Array(methods))
            })
            .collect();
        let templates: Vec<Json> = self.templates.iter().map(|t| Json::obj().with("module", t.module.as_str()).with("digest", t.digest.as_str()).with("bytes", t.source.len())).collect();
        let j = Json::obj()
            .with("schema_version", 2i64).with("protocol", crate::json::PROTOCOL_VERSION)
            .with("tool", "ker iface")
            .with("format", "KERI")
            .with("format_version", KIFACE_FORMAT_VERSION)
            .with("pkg_id", self.pkg_id.as_str())
            .with("edition", self.edition.as_str())
            .with("compiler_build_id", self.compiler_build_id.as_str())
            .with("abi_iface_hash", self.abi_iface_hash.as_str())
            .with("semantic_dep_hash", self.semantic_dep_hash.as_str())
            .with("exports", Json::Array(exports))
            .with("adts", Json::Array(adts))
            .with("effects", Json::Array(effects))
            .with("traits", Json::Array(traits))
            .with("templates", Json::Array(templates))
            .with("capabilities", strs(&self.capabilities))
            .with("numerical", self.numerical.as_str())
            .with("devices", strs(&self.devices))
            .with("externs", Json::Array(self.externs.iter().map(|x| Json::obj().with("name", x.name.as_str()).with("symbol", x.symbol.as_str()).with("prototype", x.prototype.as_str())).collect()))
            .with("foreign_types", Json::Array(self.foreign_types.iter().map(|(n, d)| Json::obj().with("name", n.as_str()).with("drop", d.as_str())).collect()))
            .with("trusted", Json::Array(self.trusted.iter().map(|t| Json::obj().with("wrapper", t.wrapper.as_str()).with("symbol", t.symbol.as_str()).with("thread_safe", t.thread_safe)).collect()));
        match &self.native {
            Some(n) => j.with("native", n.to_json()),
            None => j,
        }
    }

    /// Record `pkg`'s `[native]` metadata (and its `NativeFFI`
    /// requirement), computed from the files on disk.
    pub fn attach_native(&mut self, pkg: &ResolvedPackage) -> PkgResult<()> {
        let base: BTreeSet<Capability> = self.capabilities.iter().filter_map(|c| Capability::parse(c)).collect();
        let (caps, native) = native_parts(pkg, base)?;
        self.capabilities = caps;
        self.native = native;
        Ok(())
    }
}

/// The capability list and `[native]` metadata a package's `.kiface`
/// carries: `base` (from its effect rows) plus `NativeFFI` exactly when the
/// package declares C code, whose inputs are hashed from disk.
fn native_parts(pkg: &ResolvedPackage, mut base: BTreeSet<Capability>) -> PkgResult<(Vec<String>, Option<NativeIface>)> {
    let native = match pkg.native_spec() {
        Some(spec) => Some(NativeIface::from_digest(&native_digest(&pkg.dir, spec)?)),
        None => None,
    };
    base.remove(&Capability::NativeFFI);
    if native.is_some() {
        base.insert(Capability::NativeFFI);
    }
    Ok((base.into_iter().map(|c| c.as_str().to_string()).collect(), native))
}

// ===========================================================================
// Extraction from the real frontend
// ===========================================================================

fn symbol_id(c: &Checked, pkg: &str, d: DefId) -> SymbolId {
    let di = c.resolved.def(d);
    let module = c.resolved.modules[di.module].path.join("::");
    let def_path = di.qualified.strip_prefix(&format!("{}::", module)).unwrap_or(&di.qualified).to_string();
    SymbolId { pkg: pkg.to_string(), module, def_path }
}

/// Every expression of one item, pre-order, with nothing skipped: function
/// bodies, contracts and parameter defaults, `let` initializers, impl
/// methods, trait default methods and their parameter defaults, type
/// invariants, nested local functions, closures, handler clauses, named
/// arguments and interpolations. `ExprKind` and `Stmt` are matched
/// exhaustively, so a new expression form cannot be silently skipped by the
/// capability collector (audit N1).
pub(crate) fn visit_item_exprs(kind: &ItemKind, f: &mut dyn FnMut(&Expr)) {
    fn params(ps: &[Param], f: &mut dyn FnMut(&Expr)) {
        for p in ps {
            if let Some(d) = &p.default {
                expr(d, f);
            }
        }
    }
    fn fn_decl(d: &FnDecl, f: &mut dyn FnMut(&Expr)) {
        params(&d.params, f);
        for c in &d.contracts {
            expr(&c.expr, f);
        }
        block(&d.body, f);
    }
    fn block(b: &Block, f: &mut dyn FnMut(&Expr)) {
        for s in &b.stmts {
            match s {
                Stmt::Let { value, .. } | Stmt::Var { value, .. } => expr(value, f),
                Stmt::With { expr: e, .. } | Stmt::Expr(e) => expr(e, f),
                Stmt::Fn(d) => fn_decl(d, f),
                Stmt::Assign { target, value, .. } => {
                    for seg in &target.segs {
                        if let PlaceSeg::Index(i) = seg {
                            expr(i, f);
                        }
                    }
                    expr(value, f);
                }
            }
        }
        if let Some(t) = &b.tail {
            expr(t, f);
        }
    }
    fn fields(fs: &[crate::ast::FieldInit], f: &mut dyn FnMut(&Expr)) {
        for x in fs {
            expr(&x.value, f);
        }
    }
    fn expr(e: &Expr, f: &mut dyn FnMut(&Expr)) {
        f(e);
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
            | ExprKind::Placeholder
            | ExprKind::Return(None) => {}
            ExprKind::Call(callee, args) => {
                expr(callee, f);
                args.iter().for_each(|a| expr(a, f));
            }
            ExprKind::Field(b, _, _) | ExprKind::Unary(_, b) | ExprKind::Assert(b) | ExprKind::Ascribe(b, _) | ExprKind::Try(b) | ExprKind::Return(Some(b)) => expr(b, f),
            ExprKind::NamedArg { value, .. } => expr(value, f),
            ExprKind::Comprehension { body, .. } => expr(body, f),
            ExprKind::Index(a, b) | ExprKind::Binary(_, a, b) => {
                expr(a, f);
                expr(b, f);
            }
            ExprKind::Lambda(ps, b) => {
                params(ps, f);
                block(b, f);
            }
            ExprKind::Block(b) => block(b, f),
            ExprKind::If(c, t, e2) => {
                expr(c, f);
                block(t, f);
                if let Some(e2) = e2 {
                    expr(e2, f);
                }
            }
            ExprKind::Match(s, arms) => {
                expr(s, f);
                for a in arms {
                    if let Some(g) = &a.guard {
                        expr(g, f);
                    }
                    expr(&a.body, f);
                }
            }
            ExprKind::Handle(b, h) => {
                expr(b, f);
                if let Some((_, _, i)) = &h.state {
                    expr(i, f);
                }
                if let Some((_, rb)) = &h.ret {
                    expr(rb, f);
                }
                for cl in &h.clauses {
                    expr(&cl.body, f);
                }
                if let Some(fin) = &h.finally {
                    expr(&fin.body, f);
                }
            }
            ExprKind::Record(fs) => fields(fs, f),
            ExprKind::RecordUpdate(b, fs) => {
                expr(b, f);
                fields(fs, f);
            }
            ExprKind::StructLit { base, fields: fs, .. } => {
                if let Some(b) = base {
                    expr(b, f);
                }
                fields(fs, f);
            }
            ExprKind::Array(xs) | ExprKind::Tuple(xs) | ExprKind::Resume(xs) => xs.iter().for_each(|x| expr(x, f)),
            ExprKind::Interp(parts) => {
                for p in parts {
                    if let InterpPart::Expr { expr: x, .. } = p {
                        expr(x, f);
                    }
                }
            }
            ExprKind::For { iter, body, .. } => {
                expr(iter, f);
                block(body, f);
            }
            ExprKind::While { cond, body } => {
                expr(cond, f);
                block(body, f);
            }
            ExprKind::Dict(entries) => {
                for (k, v) in entries {
                    expr(k, f);
                    expr(v, f);
                }
            }
        }
    }
    fn invariants(invs: &[crate::ast::Invariant], f: &mut dyn FnMut(&Expr)) {
        for i in invs {
            expr(&i.expr, f);
        }
    }
    match kind {
        ItemKind::Fn(d) => fn_decl(d, f),
        ItemKind::Let(l) => expr(&l.value, f),
        ItemKind::Impl(i) => i.methods.iter().for_each(|m| fn_decl(m, f)),
        ItemKind::Trait(t) => {
            for m in &t.methods {
                for d in m.defaults.iter().flatten() {
                    expr(d, f);
                }
                if let Some(b) = &m.default_body {
                    block(b, f);
                }
            }
        }
        ItemKind::Effect(e) => {
            for o in &e.ops {
                for d in o.defaults.iter().flatten() {
                    expr(d, f);
                }
            }
        }
        ItemKind::Type(t) => invariants(&t.invariants, f),
        ItemKind::Struct(s) => invariants(&s.invariants, f),
        // Tests and properties run only under `ker test` of their own
        // package (and laws only as tests): never in a client.
        ItemKind::Test(_) | ItemKind::Prop(_) | ItemKind::Use(_) | ItemKind::Alias(_) | ItemKind::Row(_) => {}
    }
}

/// Every host capability `scope`'s checked code can exercise (audit
/// F-B2/F-L2/N1). The mechanism is the whole package, not its exported
/// signatures: every expression of every item of every library module
/// (public and private functions, impl methods, trait default methods,
/// `let` initializers, closures, contracts, parameter defaults) contributes
/// the effect labels anywhere in its inferred type, so a call to `println`
/// anywhere in the package needs `Console`. The declared types of all its
/// definitions, the rows their bodies perform and its constructors' field
/// types count too. Tests and properties are excluded (they run only under
/// `ker test` of their own package), and so is a binary entry
/// (`src/main.ker`): a client can never reach it.
pub fn package_capabilities(c: &Checked, scope: &PackageScope) -> BTreeSet<Capability> {
    fn walk(t: &Ty, out: &mut BTreeSet<Capability>) {
        match t {
            Ty::Fn(ps, ret, row) => {
                for p in ps {
                    walk(p, out);
                }
                walk(ret, out);
                walk_row(row, out);
            }
            Ty::Con(_, args) | Ty::Tuple(args) => {
                for a in args {
                    walk(a, out);
                }
            }
            // A record row's labels are field names: only their types count.
            Ty::Record(row) => {
                let (fields, _) = row.row_parts();
                for (_, ts) in fields {
                    for t in &ts {
                        walk(t, out);
                    }
                }
            }
            Ty::RowExt(..) => walk_row(t, out),
            Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) | Ty::RowEmpty | Ty::Error => {}
        }
    }
    fn walk_row(row: &Ty, out: &mut BTreeSet<Capability>) {
        let (labels, _) = row.row_parts();
        for (l, args) in labels {
            out.extend(capabilities_for_label(&label_shown(&l)));
            for a in &args {
                walk(a, out);
            }
        }
    }
    let r = &c.resolved;
    let z = |t: &Ty| c.typed.subst.zonk(t);
    let mut out = BTreeSet::new();
    let library = |m: usize| scope.export_modules.contains(&m) && !r.modules[m].is_std();
    for (mi, m) in r.modules.iter().enumerate() {
        if !library(mi) {
            continue;
        }
        for item in &m.ast.items {
            visit_item_exprs(&item.kind, &mut |e: &Expr| {
                if let Some(t) = c.typed.expr_types.get(&e.id) {
                    walk(&z(t), &mut out);
                }
            });
        }
    }
    for di in r.defs.iter().filter(|d| !d.is_std && library(d.module) && !matches!(d.kind, DefKind::Test | DefKind::Prop)) {
        let d = di.id;
        if r.graph_with_dispatch().deps(d).iter().any(|x| crate::ffi::is_extern(r, *x)) {
            out.insert(Capability::Foreign);
        }
        if let Some(sc) = c.typed.schemes.get(&d) {
            walk(&z(&sc.ty), &mut out);
        }
        if let Some(t) = c.typed.def_types.get(&d) {
            walk(&z(t), &mut out);
        }
        if let Some(row) = c.typed.fn_rows.get(&d) {
            walk_row(&z(row), &mut out);
        }
        if let (DefKind::Type, Some(t)) = (di.kind, di.type_id) {
            for cid in &r.types[t.index()].ctors {
                if let Some(sc) = c.typed.ctor_schemes.get(cid.index()) {
                    walk(&z(&sc.ty), &mut out);
                }
            }
        }
    }
    out
}

/// Build the `.kiface` of `scope` from a checked program.
pub fn extract_kiface(c: &Checked, scope: &PackageScope, edition: &str) -> Kiface {
    let report = hash_package(c, scope);
    extract_with_report(c, scope, edition, &report)
}

/// [`extract_kiface`] hashed under the package's `[numerical] backend`
/// (rc2: `ker iface` must agree with `ker hash` and the build cache).
pub fn extract_kiface_with_numerical(c: &Checked, scope: &PackageScope, edition: &str, numerical: super::manifest::NumericalBackend) -> Kiface {
    let report = hash_package_with_numerical(c, scope, numerical);
    let mut k = extract_with_report(c, scope, edition, &report);
    k.numerical = numerical.as_str().to_string();
    k
}

/// Include the same native inputs and trust records as a compiled package
/// when reporting an already checked root without building its artifacts.
pub(crate) fn extract_package_kiface(c: &Checked, scope: &PackageScope, pkg: &ResolvedPackage) -> PkgResult<Kiface> {
    let mut k = extract_kiface_with_numerical(c, scope, &pkg.manifest.edition, pkg.manifest.numerical);
    k.attach_native(pkg)?;
    k.trusted = package_trusted(pkg)?;
    Ok(k)
}

fn extract_with_report(c: &Checked, scope: &PackageScope, edition: &str, report: &HashReport) -> Kiface {
    let r = &c.resolved;
    let mut eng = HashEngine::new(c).with_lir_modes(&report.lir_modes);
    let mut exports = Vec::new();
    let mut adts = Vec::new();
    let mut effects = Vec::new();
    let mut traits = Vec::new();
    for di in r.defs.iter().filter(|d| scope.exports(d)) {
        let d = di.id;
        let id = symbol_id(c, &scope.name, d);
        let tiers = eng.tiers(d);
        let (mut type_params, mut effect_row, mut effect_tail) = (Vec::new(), Vec::new(), None);
        if let Some(sc) = c.typed.schemes.get(&d) {
            type_params = sc.names.clone();
            if let Ty::Fn(_, _, row) = &sc.ty {
                let (labels, tail) = row.row_parts();
                effect_row = labels.iter().map(|(l, _)| label_shown(l)).collect();
                effect_row.sort();
                effect_tail = match tail {
                    Ty::RowEmpty => None,
                    t => Some(TyPrinter::new(r, &c.typed.subst).with_gen_names(sc.names.clone()).ty(&t)),
                };
            }
        }
        let may_diverge = c.typed.div_reasons.contains_key(&d) || effect_row.iter().any(|l| l == "Diverge");
        let f = r.fn_decl(d);
        let mut attrs: Vec<String> = f.map(|f| f.attrs.iter().map(|a| a.to_text()).collect()).unwrap_or_default();
        attrs.sort();
        exports.push(ExportedSymbol {
            id: id.clone(),
            kind: di.kind.as_str().to_string(),
            key: eng.key(d).to_string(),
            signature: crate::tools::signature(c, d),
            scheme: eng.normalized_scheme(d),
            type_params,
            effect_row,
            effect_tail,
            is_total: f.map(|f| f.is_total).unwrap_or(false),
            may_diverge,
            is_generic: eng.is_generic(d),
            attrs,
            param_modes: eng.param_modes(d),
            ast_def_hash: tiers.ast_def_hash,
            abi_iface_hash: tiers.abi_iface_hash,
            semantic_dep_hash: tiers.semantic_dep_hash,
        });
        match di.kind {
            DefKind::Type => {
                if let Some(t) = di.type_id {
                    let ti = &r.types[t.index()];
                    let ctors = ti
                        .ctors
                        .iter()
                        .map(|cid| {
                            let ci = r.ctor(*cid);
                            let fields = ci
                                .fields
                                .iter()
                                .enumerate()
                                .map(|(i, t)| (ci.field_names.as_ref().and_then(|n| n.get(i)).cloned().unwrap_or_default(), crate::fmt::type_to_string(t)))
                                .collect();
                            CtorIface { tag: ci.tag, name: ci.name.clone(), fields }
                        })
                        .collect();
                    adts.push(AdtIface { id, params: ti.params.clone(), opaque: ti.opaque, is_struct: ti.is_struct, ctors });
                }
            }
            DefKind::Effect => {
                if let Some(e) = di.effect_id {
                    let ei = r.effect(e);
                    let ops = ei.ops.iter().map(|o| super::hash::op_sig_text(r.op(*o).kind, &r.op(*o).sig)).collect();
                    effects.push(EffectIface { id, is_cap: ei.is_cap, params: ei.params.clone(), ops });
                }
            }
            DefKind::Trait => {
                if let Some(t) = di.trait_id {
                    let ti = r.trait_(t);
                    traits.push(TraitIface {
                        id,
                        param: ti.param.clone(),
                        supertraits: ti.supertraits.iter().map(|s| r.trait_(*s).name.clone()).collect(),
                        assoc_types: ti.assoc_types.clone(),
                        methods: ti.methods.iter().map(|m| (super::hash::op_sig_text(crate::ast::OpMod::Plain, m), m.is_total, m.default_body.is_some())).collect(),
                    });
                }
            }
            _ => {}
        }
    }
    exports.sort_by(|a, b| a.key.cmp(&b.key));
    adts.sort_by(|a, b| a.id.cmp(&b.id));
    effects.sort_by(|a, b| a.id.cmp(&b.id));
    traits.sort_by(|a, b| a.id.cmp(&b.id));
    let mut templates: Vec<Template> = scope
        .export_modules
        .iter()
        .map(|mi| {
            let m = &r.modules[*mi];
            let text = c.sources.get(m.source).text.clone();
            Template { module: m.path.join("::"), digest: digest_of(text.as_bytes()), source: text, outside_impls: has_outside_impls(c, *mi) }
        })
        .collect();
    templates.sort_by(|a, b| a.module.cmp(&b.module));
    let mut k = Kiface {
        pkg_id: scope.name.clone(),
        edition: edition.to_string(),
        compiler_build_id: super::compiler_build_id().to_string(),
        abi_iface_hash: String::new(),
        semantic_dep_hash: report.semantic_dep_hash.clone(),
        exports,
        adts,
        effects,
        traits,
        templates,
        capabilities: package_capabilities(c, scope).into_iter().map(|c| c.as_str().to_string()).collect(),
        native: None,
        numerical: super::manifest::NumericalBackend::Reference.as_str().to_string(),
        devices: crate::device_checks::package_device_names(&c.resolved, &scope.export_modules),
        externs: vec![],
        foreign_types: vec![],
        trusted: vec![],
    };
    (k.externs, k.foreign_types) = foreign_parts(c, scope);
    k.abi_iface_hash = k.compute_abi_hash();
    debug_assert_eq!(k.abi_iface_hash, report.abi_iface_hash);
    k
}

/// The definitions a package object compiles: every function of
/// [`crate::lower::compiled_fns`] the package owns (generic and
/// effect-polymorphic ones are specialized in clients from the `.kiface`
/// templates), except a binary's `main`.
pub fn object_roots(c: &Checked, scope: &PackageScope) -> Vec<DefId> {
    let entry = c.resolved.entry_module();
    crate::lower::compiled_fns(c)
        .into_iter()
        .filter(|d| {
            let d = c.resolved.def(*d);
            scope.owns(d) && !(d.name == "main" && d.module == entry)
        })
        .collect()
}

/// `Owned | Borrowed` parameter summaries of the package's non-generic
/// functions from the real v0.3 LIR interprocedural borrow inference
/// (`crate::lower_lir`): a parameter is `Borrowed` exactly when the
/// compiled signature passes it borrowed. Generic functions have no LIR
/// of their own (clients specialize them) and keep the source-level
/// summary; so does everything when the program does not lower natively.
pub fn lir_param_modes(c: &Checked, scope: &PackageScope) -> Vec<(DefId, Vec<ParamMode>)> {
    let roots = object_roots(c, scope);
    if roots.is_empty() || !c.ok() {
        return Vec::new();
    }
    let Ok(program) = crate::lower::lower_program_rooted(c, false, false, &roots) else { return Vec::new() };
    let Ok(lowered) = crate::lower_mir::lower_core_to_mir_full(&program, &crate::native::NativeOptions::default()) else { return Vec::new() };
    let Ok(lir) = crate::lower_lir::lower_mir_to_lir(&lowered.mir) else { return Vec::new() };
    let origins = crate::native::link::origin_syms(&program, &lowered.fn_syms);
    let mut out = Vec::new();
    for d in roots {
        let di = c.resolved.def(d);
        let Some(f) = c.resolved.fn_decl(d) else { continue };
        let Some(fun) = origins.get(&di.qualified).and_then(|s| lir.funcs.get(s)) else { continue };
        let params = &lir.sigs[fun.sig.index()].params;
        let Some(skip) = params.len().checked_sub(f.params.len()) else { continue };
        if skip > 1 || (skip == 1 && params[0].rep != crate::lir::Rep::Evidence) {
            continue;
        }
        let modes = params[skip..].iter().map(|v| if v.mode == crate::lir::Mode::Borrowed { ParamMode::Borrowed } else { ParamMode::Owned }).collect();
        out.push((d, modes));
    }
    out
}

fn check_failed(c: &Checked, what: &str) -> PkgError {
    let errors: Vec<String> = c.errors().map(|d| d.render(&c.sources)).collect();
    PkgError::new("E_BUILD_CHECK_FAILED", format!("{} does not typecheck:\n{}", what, errors.join("\n")))
}

/// Run the real frontend over one module `mod_id` (e.g. `pkg_a` or
/// `pkg_a::list`) of package `pkg_id` and extract its `.kiface`.
pub fn extract_kiface_from_source(pkg_id: &str, mod_id: &str, src: &str) -> PkgResult<Kiface> {
    let segs: Vec<&str> = mod_id.split("::").collect();
    if segs.first() != Some(&pkg_id) || !super::manifest::valid_package_name(pkg_id) || segs.iter().any(|s| !super::manifest::valid_module_segment(s)) {
        return Err(PkgError::new("E_KIFACE_MODULE", format!("module `{}` is not a module path inside package `{}`", mod_id, pkg_id)));
    }
    let file = format!("{}.ker", segs.join("/"));
    let loader = driver::memory_loader(vec![(file, src.to_string())]);
    let c = driver::check(driver::load(&format!("<kiface:{}>", mod_id), &format!("use {}\n", mod_id), &loader));
    if !c.ok() {
        return Err(check_failed(&c, &format!("module `{}`", mod_id)));
    }
    let mut scope = PackageScope::by_prefix(&c, pkg_id, false);
    scope.export_modules.retain(|mi| c.resolved.modules[*mi].path.join("::") == mod_id);
    scope.modules = scope.export_modules.clone();
    Ok(extract_kiface(&c, &scope, EDITION))
}

// ===========================================================================
// Build coordinator
// ===========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildOutcome {
    /// Same package bytes and semantic dependency interfaces: no frontend run.
    Fresh,
    /// Inputs changed but the Tier 3 package hash did not: no recompile.
    Warm,
    /// Recompiled: new `.kiface` and artifact.
    Rebuilt,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BuildStats {
    pub rebuilds: u32,
    pub warm: u32,
    pub fresh: u32,
    pub frontend_runs: u32,
    /// Native package objects (`<pkg>.o`) compiled by this coordinator.
    pub object_builds: u32,
    /// `[native]` C objects compiled by this coordinator.
    pub native_c_builds: u32,
}

#[derive(Clone, Debug)]
pub struct PackageBuild {
    pub name: String,
    pub outcome: BuildOutcome,
    pub kiface: Kiface,
    pub kiface_path: PathBuf,
    pub artifact_path: PathBuf,
    /// Present when the frontend ran.
    pub hashes: Option<HashReport>,
    /// The input fingerprint this build was made from. Native objects are
    /// stamped with it from memory, never by re-reading `build.state`,
    /// which a concurrent build sharing the target directory may rewrite.
    pub input_fingerprint: String,
}

#[derive(Clone, Debug)]
pub struct WorkspaceBuild {
    pub graph: DepGraph,
    /// In build order.
    pub builds: Vec<PackageBuild>,
}

impl WorkspaceBuild {
    pub fn get(&self, name: &str) -> Option<&PackageBuild> {
        self.builds.iter().find(|b| b.name == name)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunOutput {
    pub value: String,
    pub stdout: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct BuildState {
    dir: String,
    input_fingerprint: String,
    semantic_dep_hash: String,
    kiface_digest: String,
    artifact_digest: String,
    builds: u64,
}

const STATE_HEADER: &str = "ker-build-state v1";

impl BuildState {
    fn to_text(&self) -> String {
        format!(
            "{}\ndir={}\ninput_fingerprint={}\nsemantic_dep_hash={}\nkiface_digest={}\nartifact_digest={}\nbuilds={}\n",
            STATE_HEADER, self.dir, self.input_fingerprint, self.semantic_dep_hash, self.kiface_digest, self.artifact_digest, self.builds
        )
    }

    fn parse(text: &str) -> Option<BuildState> {
        let mut lines = text.lines();
        if lines.next()? != STATE_HEADER {
            return None;
        }
        let mut map: BTreeMap<&str, &str> = BTreeMap::new();
        for l in lines {
            let (k, v) = l.split_once('=')?;
            map.insert(k, v);
        }
        Some(BuildState {
            dir: map.get("dir")?.to_string(),
            input_fingerprint: map.get("input_fingerprint")?.to_string(),
            semantic_dep_hash: map.get("semantic_dep_hash")?.to_string(),
            kiface_digest: map.get("kiface_digest")?.to_string(),
            artifact_digest: map.get("artifact_digest")?.to_string(),
            builds: map.get("builds")?.parse().ok()?,
        })
    }
}

/// What a package check loads and how it checks the root package.
#[derive(Clone, Copy, Debug, Default)]
pub struct CheckMode {
    /// Also load `tests/**/*.ker` (as `<pkg>::tests::...`), for `ker test`.
    pub include_tests: bool,
    /// The root package's build profile (`--strict`, `--release`,
    /// `--contracts=verify-proved`). Dependencies always check with the
    /// default profile: their interface does not depend on it.
    pub opts: CheckOptions,
    /// Omit `Diverge` labels from inference effect rows (development tools
    /// and termination-pass tests only; never set by the `ker` binary).
    pub labels_off: bool,
}


/// Every `.ker` module of a package, as `(module path, relative file)`.
/// `src/lib.ker` is the package module itself; `src/main.ker` is the
/// binary entry (path `[]`); `src/a/b.ker` is `<pkg>::a::b`; with
/// `include_tests`, `tests/a.ker` is `<pkg>::tests::a`. A file whose name is
/// not a module path (`src/My-Notes.ker`) or whose module path exceeds
/// [`driver::MAX_MODULE_PATH_BYTES`] cannot be imported and is skipped.
fn package_modules(pkg: &ResolvedPackage, include_tests: bool) -> PkgResult<Vec<(Vec<String>, String)>> {
    let mut out: Vec<(Vec<String>, String)> = Vec::new();
    for rel in super::lock::tree_files(&pkg.dir)? {
        let (inner, under_tests) = match (rel.strip_prefix("src/"), rel.strip_prefix("tests/")) {
            (Some(i), _) => (i, false),
            (None, Some(i)) if include_tests => (i, true),
            _ => continue,
        };
        let Some(stem) = inner.strip_suffix(".ker") else { continue };
        let path: Vec<String> = match (under_tests, stem) {
            (false, "main") => Vec::new(),
            (false, "lib") => vec![pkg.name.clone()],
            (false, s) => std::iter::once(pkg.name.clone()).chain(s.split('/').map(str::to_string)).collect(),
            (true, s) => [pkg.name.clone(), "tests".to_string()].into_iter().chain(s.split('/').map(str::to_string)).collect(),
        };
        if !path.iter().all(|s| super::manifest::valid_module_segment(s)) || !driver::module_path_within_limit(&path) {
            continue;
        }
        if let Some((_, other)) = out.iter().find(|(p, _)| *p == path) {
            return Err(PkgError::new("E_BUILD_MODULE_CONFLICT", format!("package `{}`: `{}` and `{}` are both module `{}`", pkg.name, other, rel, path.join("::"))));
        }
        out.push((path, rel));
    }
    Ok(out)
}

/// Read a package source file, refusing one that is (or lies under) a
/// symlink or resolves outside the package directory (audit A5 / F-B1:
/// the loader reads exactly the files the tree digest covers).
fn read_package_file(dir: &Path, rel: &str) -> PkgResult<String> {
    // An unsaved buffer the editor lays over the package (v0.4-rc5).
    if super::overlay_new_files(dir).iter().any(|(r, _)| r == rel) {
        return super::read_text(&dir.join(rel), "E_IO");
    }
    let mut cur = dir.to_path_buf();
    for seg in rel.split('/') {
        cur.push(seg);
        let meta = std::fs::symlink_metadata(&cur).map_err(|e| PkgError::new("E_IO", format!("{}: {}", cur.display(), e)))?;
        if meta.file_type().is_symlink() {
            return Err(PkgError::new("E_TREE_SYMLINK", format!("{} is a symlink; package sources must be regular files inside the package", cur.display())));
        }
    }
    let canon_dir = dir.canonicalize().map_err(|e| PkgError::new("E_IO", format!("{}: {}", dir.display(), e)))?;
    let canon = cur.canonicalize().map_err(|e| PkgError::new("E_IO", format!("{}: {}", cur.display(), e)))?;
    if !canon.starts_with(&canon_dir) {
        return Err(PkgError::new("E_TREE_SYMLINK", format!("{} resolves outside package directory {}", cur.display(), canon_dir.display())));
    }
    super::read_text(&cur, "E_IO")
}

/// Check one package with the real frontend. Its own modules come from its
/// directory; every dependency module comes from that dependency's
/// `.kiface` templates.
pub fn check_package(pkg: &ResolvedPackage, deps: &BTreeMap<String, Kiface>) -> PkgResult<(Checked, PackageScope)> {
    check_package_with(pkg, deps, true)
}

/// The module loader a snippet compiled against package `pkg` uses (A18:
/// `ker doc --test`): the package's own modules (`use pkg::m`) from its
/// directory, and each dependency's modules from its `.kiface` templates.
pub fn package_loader(pkg: &ResolvedPackage, deps: &BTreeMap<String, Kiface>) -> PkgResult<Box<driver::ModuleLoader<'static>>> {
    let files: BTreeMap<Vec<String>, String> = package_modules(pkg, false)?.into_iter().collect();
    // A snippet sees the package as its own check does: every module loaded.
    let all: Vec<Vec<String>> = files.keys().filter(|p| !p.is_empty()).cloned().collect();
    let (own_dir, own_name, deps) = (pkg.dir.clone(), pkg.name.clone(), deps.clone());
    Ok(Box::new(move |path: &[String]| -> Option<driver::ModuleSource> {
        let first = path.first()?;
        if *first == own_name {
            let rel = files.get(path)?;
            let text = read_package_file(&own_dir, rel).ok()?;
            return Some(driver::ModuleSource { name: format!("pkg:{}/{}", own_name, rel), text, origin: driver::Origin { package: Some(own_name.clone()), is_dep: false }, companions: all.clone() });
        }
        deps.get(first)?.module_source(path)
    }))
}

/// [`check_package`]; with `strict = false` a package that does not
/// typecheck is returned with its diagnostics instead of an error (what
/// `ker check` reports).
pub fn check_package_with(pkg: &ResolvedPackage, deps: &BTreeMap<String, Kiface>, strict: bool) -> PkgResult<(Checked, PackageScope)> {
    check_package_mode(pkg, deps, strict, CheckMode::default())
}

/// [`check_package_with`] under a [`CheckMode`]. Every module under `src/`
/// is loaded and checked, whether or not the entry imports it.
pub fn check_package_mode(pkg: &ResolvedPackage, deps: &BTreeMap<String, Kiface>, strict: bool, mode: CheckMode) -> PkgResult<(Checked, PackageScope)> {
    let modules = package_modules(pkg, mode.include_tests)?;
    if !modules.iter().any(|(_, rel)| rel.starts_with("src/")) {
        return Err(PkgError::new("E_BUILD_NO_SOURCES", format!("package `{}` has no .ker files under src/", pkg.name)));
    }
    let own_dir = pkg.dir.clone();
    let own_name = pkg.name.clone();
    let origin = driver::Origin { package: Some(pkg.name.clone()), is_dep: false };
    let is_bin = modules.iter().any(|(p, _)| p.is_empty());
    let files: BTreeMap<Vec<String>, String> = modules.iter().cloned().collect();
    let deps_for_loader = deps.clone();
    let load_error: std::rc::Rc<std::cell::RefCell<Option<PkgError>>> = std::rc::Rc::default();
    let load_error_in = load_error.clone();
    let own_origin = origin.clone();
    let loader = move |path: &[String]| -> Option<driver::ModuleSource> {
        let first = path.first()?;
        if *first == own_name {
            let rel = files.get(path)?;
            return match read_package_file(&own_dir, rel) {
                Ok(text) => Some(driver::ModuleSource { name: format!("pkg:{}/{}", own_name, rel), text, origin: own_origin.clone(), companions: vec![] }),
                Err(e) => {
                    load_error_in.borrow_mut().get_or_insert(e);
                    None
                }
            };
        }
        deps_for_loader.get(first)?.module_source(path)
    };
    // Every module under `src/` is loaded and checked, whether or not the
    // entry imports it. A library's entry is a stub whose only text names
    // the package's content digest, so the entry's `source_digest` that
    // every tool reports changes exactly when the package's files do.
    let companions: Vec<Vec<String>> = modules.iter().filter(|(p, _)| !p.is_empty()).map(|(p, _)| p.clone()).collect();
    let entry = match modules.iter().find(|(p, _)| p.is_empty()) {
        Some((_, rel)) => driver::ModuleSource { name: format!("pkg:{}/{}", pkg.name, rel), text: read_package_file(&pkg.dir, rel)?, origin, companions },
        None => driver::ModuleSource { name: format!("pkg:{}/<package>", pkg.name), text: format!("// content {}\n", pkg.digest), origin, companions },
    };
    let policy = foreign_policy(pkg, deps, is_bin)?;
    let front = driver::load_entry(entry, &loader);
    let c = if mode.labels_off {
        driver::check_with_foreign_labels_off(front, mode.opts, &policy)
    } else {
        driver::check_with_foreign(front, mode.opts, &policy)
    };
    if let Some(e) = load_error.borrow_mut().take() {
        return Err(e);
    }
    // v1.2 Wave 3: trust.ker first: a wrapper whose certificate does not
    // bind also fails to type check (its body performs the `Foreign` its
    // declared row leaves out), and the trust error says why.
    verify_trust(pkg, &c, &PackageScope::by_prefix(&c, &pkg.name, is_bin))?;
    if !c.ok() {
        if !strict {
            let scope = PackageScope::by_prefix(&c, &pkg.name, is_bin);
            return Ok((c, scope));
        }
        return Err(check_failed(&c, &format!("package `{}`", pkg.name)));
    }
    // Only declared dependencies may be imported.
    let allowed: BTreeSet<&str> = pkg.deps.iter().map(String::as_str).collect();
    let scope = PackageScope::by_prefix(&c, &pkg.name, is_bin);
    for mi in &scope.modules {
        for item in &c.resolved.modules[*mi].ast.items {
            if let ItemKind::Use(u) = &item.kind {
                let first = u.path.first().map(String::as_str).unwrap_or("");
                if first != pkg.name && first != STD_MODULE && !allowed.contains(first) {
                    return Err(PkgError::new("E_BUILD_UNDECLARED_DEP", format!("package `{}` uses `{}`, which is not one of its declared dependencies", pkg.name, u.path.join("::"))));
                }
            }
        }
    }
    Ok((c, scope))
}

/// v1.2 Wave 3: a package's `trust.ker` records (verified by its check),
/// carried in its `.kiface` for its clients.
fn package_trusted(pkg: &ResolvedPackage) -> PkgResult<Vec<super::caps::TrustRecord>> {
    if !super::input_is_file(&pkg.dir.join(TRUST_FILE)) {
        return Ok(vec![]);
    }
    Ok(TrustFile::load(&pkg.dir)?.records.into_values().map(|mut r| {
        r.line = 0;
        r
    }).collect())
}

/// v1.2 Wave 3: what the checker knows about the packages' C code: which
/// packages ship it (and its digest), and the `trust.ker` certificates of
/// the package and of its dependencies (carried in their `.kiface`).
fn foreign_policy(pkg: &ResolvedPackage, deps: &BTreeMap<String, Kiface>, is_bin: bool) -> PkgResult<crate::ffi::ForeignPolicy> {
    let mut policy = crate::ffi::ForeignPolicy { root: if is_bin { Some(pkg.name.clone()) } else { None }, ..Default::default() };
    if let Some(d) = &pkg.native_digest {
        policy.native.insert(pkg.name.clone(), d.clone());
    }
    for (name, k) in deps {
        if let Some(n) = &k.native {
            policy.native.insert(name.clone(), n.digest.clone());
        }
        for rec in &k.trusted {
            policy.trust.push((name.clone(), rec.clone()));
        }
    }
    if super::input_is_file(&pkg.dir.join(TRUST_FILE)) {
        for rec in TrustFile::load(&pkg.dir)?.records.into_values() {
            policy.trust.push((pkg.name.clone(), rec));
        }
    }
    Ok(policy)
}


/// The package's compiled code: every lowered function whose origin the
/// package owns, plus every specialized instance of a generic it consumes.
fn artifact_text(c: &Checked, scope: &PackageScope, report: &HashReport) -> PkgResult<String> {
    let program = crate::lower::lower_program(c).map_err(|diags| {
        let msgs: Vec<String> = diags.iter().map(|d| d.render(&c.sources)).collect();
        PkgError::new("E_BUILD_LOWER_FAILED", format!("package `{}` failed to lower:\n{}", scope.name, msgs.join("\n")))
    })?;
    crate::core_ir::verify(&program).map_err(|errs| PkgError::new("E_BUILD_LOWER_FAILED", errs.join("\n")))?;
    let eng = HashEngine::new(c);
    let by_name: BTreeMap<&str, DefId> = c.resolved.defs.iter().map(|d| (d.qualified.as_str(), d.id)).collect();
    let mut lines: Vec<String> = Vec::new();
    for f in &program.functions {
        let Some(origin) = &f.origin else { continue };
        let Some(d) = by_name.get(origin.as_str()).copied() else { continue };
        let owned = scope.owns(c.resolved.def(d));
        let specialized = eng.is_generic(d) && !owned;
        if !(owned || specialized) {
            continue;
        }
        let params: Vec<String> = f.params.iter().map(|(_, t)| t.to_string()).collect();
        lines.push(format!(
            "fn {} origin={} kind={:?} params=({}) ret={} ir={}",
            f.name,
            origin,
            f.kind,
            params.join(", "),
            f.ret,
            digest_of(format!("{:?}", f.body).as_bytes())
        ));
    }
    lines.sort();
    let mut text = format!("// ker artifact v1 package={} compiler={}\n// semantic_dep_hash={}\n", scope.name, super::compiler_build_id(), report.semantic_dep_hash);
    for l in lines {
        text.push_str(&l);
        text.push('\n');
    }
    Ok(text)
}

/// Builds packages into a target directory, recompiling only what is stale.
pub struct BuildCoordinator {
    pub target_dir: PathBuf,
    pub resolve: ResolveOptions,
    /// How the root package is checked (`ker test` loads `tests/`; the
    /// `--strict`, `--release` and `--contracts` profile).
    pub root_mode: CheckMode,
    /// `ker audit` (v0.6): report what each dependency requires and what
    /// `ker.caps` grants instead of refusing a missing or stale grant (a
    /// malformed `ker.caps` is still refused). Auditing only type-checks
    /// (no package code runs), and it is how a dependency is reviewed
    /// before it is granted.
    pub review_grants: bool,
    stats: BTreeMap<String, BuildStats>,
}

impl BuildCoordinator {
    pub fn new(target_dir: &Path) -> BuildCoordinator {
        BuildCoordinator { target_dir: target_dir.to_path_buf(), resolve: ResolveOptions::default(), root_mode: CheckMode::default(), review_grants: false, stats: BTreeMap::new() }
    }

    pub fn stats(&self, name: &str) -> BuildStats {
        self.stats.get(name).copied().unwrap_or_default()
    }

    /// Recompilations of `name` performed by this coordinator.
    pub fn rebuild_count(&self, name: &str) -> u32 {
        self.stats(name).rebuilds
    }

    fn pkg_dir(&self, name: &str) -> PathBuf {
        self.target_dir.join(name)
    }

    pub fn kiface_path(&self, name: &str) -> PathBuf {
        self.pkg_dir(name).join(format!("{}.{}", name, KIFACE_EXT))
    }

    pub fn artifact_path(&self, name: &str) -> PathBuf {
        self.pkg_dir(name).join(format!("{}.kobj", name))
    }

    fn state_path(&self, name: &str) -> PathBuf {
        self.pkg_dir(name).join("build.state")
    }

    fn read_state(&self, name: &str) -> Option<BuildState> {
        BuildState::parse(&std::fs::read_to_string(self.state_path(name)).ok()?)
    }

    /// Total builds of `name` recorded in the target directory (across
    /// coordinators).
    pub fn persisted_build_count(&self, name: &str) -> u64 {
        self.read_state(name).map(|s| s.builds).unwrap_or(0)
    }

    fn outputs_intact(&self, name: &str, st: &BuildState) -> Option<Kiface> {
        let kbytes = std::fs::read(self.kiface_path(name)).ok()?;
        let abytes = std::fs::read(self.artifact_path(name)).ok()?;
        if digest_of(&kbytes) != st.kiface_digest || digest_of(&abytes) != st.artifact_digest {
            return None;
        }
        Kiface::decode(&kbytes).ok()
    }

    fn input_fingerprint(pkg: &ResolvedPackage, deps: &BTreeMap<String, Kiface>) -> PkgResult<String> {
        let mut h = HashBuf::new("ker.build.input/v2");
        h.str(super::compiler_build_id()).str(&pkg.name).str(&pkg.digest).str(&pkg.manifest.edition);
        h.u64(deps.len() as u64);
        for (name, k) in deps {
            h.str(name).str(&digest_of(&k.encode_parts(false)?));
        }
        if let Some(native) = &pkg.native_digest {
            h.str("native").str(native);
        }
        h.str("numerical").str(&super::hash::numerical_pin(pkg.manifest.numerical));
        Ok(h.digest())
    }

    /// Compile `name` from `graph` if stale. `deps` must hold the `.kiface`
    /// of every transitive dependency.
    pub fn compile_package_if_stale(&mut self, graph: &DepGraph, name: &str, deps: &BTreeMap<String, Kiface>) -> PkgResult<PackageBuild> {
        let pkg = graph.packages.get(name).ok_or_else(|| PkgError::new("E_DEP_NOT_FOUND", format!("`{}` is not in the dependency graph", name)))?;
        let dir = pkg.dir.display().to_string();
        let fp = Self::input_fingerprint(pkg, deps)?;
        // Fable rc2 High: nothing is read from or written to a build
        // directory reached through a symlink.
        self.guard_pkg_dir(name)?;
        let prev = self.read_state(name).filter(|s| s.dir == dir);
        let intact = prev.as_ref().and_then(|s| self.outputs_intact(name, s));
        let (kiface_path, artifact_path) = (self.kiface_path(name), self.artifact_path(name));
        if let (Some(st), Some(k)) = (&prev, &intact) {
            if st.input_fingerprint == fp && k.compiler_build_id == super::compiler_build_id() {
                self.stats.entry(name.to_string()).or_default().fresh += 1;
                return Ok(PackageBuild { name: name.to_string(), outcome: BuildOutcome::Fresh, kiface: k.clone(), kiface_path, artifact_path, hashes: None, input_fingerprint: fp });
            }
        }
        self.stats.entry(name.to_string()).or_default().frontend_runs += 1;
        // Fable rc5 B2: compile the bytes read once here, and cache the
        // result only when they are what the fingerprint covers and still
        // what is on disk afterwards (no edit raced the build).
        let tree = super::lock::read_tree(&pkg.dir)?;
        let snapshot = tree.iter().filter_map(|(_, p, b)| Some((super::canonical_path(p)?, String::from_utf8(b.clone()).ok()?))).collect();
        let (checked, read) = super::with_inputs(snapshot, || check_package(pkg, deps));
        for (p, stamp) in read {
            super::record_read(&p, stamp);
        }
        let (c, scope) = checked?;
        let report = hash_package_with_numerical(&c, &scope, pkg.manifest.numerical);
        let cacheable = super::lock::tree_digest(&tree) == pkg.digest && super::lock::compute_tree_digest(&pkg.dir).is_ok_and(|d| d == pkg.digest);
        // Always extract current source templates, even when no semantic
        // work needs to be redone. Clients parse these to recover spans.
        let mut kiface = extract_with_report(&c, &scope, &pkg.manifest.edition, &report);
        kiface.attach_native(pkg)?;
        kiface.numerical = pkg.manifest.numerical.as_str().to_string();
        kiface.trusted = package_trusted(pkg)?;
        let kbytes = kiface.try_encode()?;
        if let (Some(st), Some(k)) = (&prev, &intact) {
            // Compare the entire semantic interface, including capabilities,
            // trust, devices, native inputs and compiler build identity.
            if st.semantic_dep_hash == report.semantic_dep_hash && k.encode_parts(false)? == kiface.encode_parts(false)? {
                if cacheable {
                    let kiface_digest = digest_of(&kbytes);
                    if kiface_digest != st.kiface_digest {
                        write_atomic(&kiface_path, &kbytes)?;
                    }
                    let new_state = BuildState { input_fingerprint: fp.clone(), kiface_digest, ..st.clone() };
                    write_atomic(&self.state_path(name), new_state.to_text().as_bytes())?;
                }
                self.stats.entry(name.to_string()).or_default().warm += 1;
                return Ok(PackageBuild { name: name.to_string(), outcome: BuildOutcome::Warm, kiface, kiface_path, artifact_path, hashes: Some(report), input_fingerprint: fp });
            }
        }
        let artifact = artifact_text(&c, &scope, &report)?;
        if cacheable {
            write_atomic(&artifact_path, artifact.as_bytes())?;
            write_atomic(&kiface_path, &kbytes)?;
            let state = BuildState {
                dir,
                input_fingerprint: fp.clone(),
                semantic_dep_hash: report.semantic_dep_hash.clone(),
                kiface_digest: digest_of(&kbytes),
                artifact_digest: digest_of(artifact.as_bytes()),
                builds: prev.map(|s| s.builds).unwrap_or(0) + 1,
            };
            write_atomic(&self.state_path(name), state.to_text().as_bytes())?;
        }
        self.stats.entry(name.to_string()).or_default().rebuilds += 1;
        Ok(PackageBuild { name: name.to_string(), outcome: BuildOutcome::Rebuilt, kiface, kiface_path, artifact_path, hashes: Some(report), input_fingerprint: fp })
    }

    /// Refuse (`E_TREE_SYMLINK`) when the target directory or any directory
    /// between it and `path` is a symlink, before anything is created
    /// there: a package must not be able to redirect build outputs outside
    /// the target directory by shipping a `target` or `target/<pkg>` link.
    pub fn guard_target_path(&self, path: &Path) -> PkgResult<()> {
        guard_no_symlinks(&self.target_dir, path)
    }

    fn guard_pkg_dir(&self, name: &str) -> PkgResult<()> {
        self.guard_target_path(&self.pkg_dir(name))
    }

    pub fn deps_ifaces(graph: &DepGraph, name: &str, built: &BTreeMap<String, Kiface>) -> BTreeMap<String, Kiface> {
        graph.transitive_deps(name).into_iter().filter_map(|d| built.get(&d).map(|k| (d, k.clone()))).collect()
    }

    /// Enforce the root's `ker.caps` against what each dependency's
    /// exported effect rows require.
    /// Validate `ker.caps` against the graph, `ker.lock` and `trust.ker`;
    /// with `enforce`, also refuse a dependency that requires a capability
    /// its grant (at its current digest) does not give.
    fn check_caps(graph: &DepGraph, built: &BTreeMap<String, Kiface>, opts: &ResolveOptions, enforce: bool) -> PkgResult<()> {
        let root = &graph.packages[&graph.root];
        let caps_path = root.dir.join(CAPS_FILE);
        let caps = if super::input_is_file(&caps_path) { CapsFile::load(&root.dir)? } else { CapsFile::default() };
        // A17/F-M5: every grant names a dependency of this workspace (a
        // dev-dependency and, Fable rc5 High, its own dependencies count
        // even when they are not loaded), and pins the digest `ker.lock`
        // records for it.
        let mut with_dev: Option<BTreeSet<String>> = None;
        for dep in caps.grants.keys() {
            let known = graph.packages.contains_key(dep)
                || root.manifest.dev_dependencies.contains_key(dep)
                || *dep == graph.root
                || with_dev
                    .get_or_insert_with(|| resolve_locked_workspace(&root.dir, &ResolveOptions { include_dev: true, ..opts.clone() }).map(|g| g.packages.into_keys().collect()).unwrap_or_default())
                    .contains(dep);
            if !known {
                return Err(PkgError::new("E_CAPS_UNKNOWN_DEP", format!("ker.caps grants `{}`, which is not a dependency of `{}`", dep, graph.root)));
            }
        }
        if super::input_is_file(&root.dir.join(LOCK_FILE)) {
            caps.verify_against_lock(&Lockfile::load(&root.dir)?)?;
        }
        if super::input_is_file(&root.dir.join(TRUST_FILE)) {
            TrustFile::load(&root.dir)?;
        }
        if !enforce {
            return Ok(());
        }
        for name in graph.transitive_deps(&graph.root) {
            let Some(p) = graph.packages.get(&name) else { continue };
            // v1.1: each device a dependency opens must be pinned by the
            // root and listed in its grant's `devices`. rc2: the names come
            // from its `.kiface` (the open sites of its checked AST), never
            // a scan of its source text.
            let Some(k) = built.get(&name) else {
                return Err(PkgError::new("E_CAPS_UNGRANTED", format!("dependency `{}` has no checked interface, so the devices it opens cannot be verified against ker.caps", name)));
            };
            for dev in &k.devices {
                caps.check_device(&name, &p.digest, dev)?;
            }
            // `NativeFFI` comes from the dependency's own manifest as well
            // as its `.kiface`, so no build artifact can drop it.
            let mut required = built.get(&name).map(Kiface::required_capabilities).unwrap_or_default();
            required.extend(super::caps::native_ffi_requirement(p.manifest.native.as_ref()));
            if !required.is_empty() {
                caps.check_required(&name, &p.digest, &required).map_err(|e| {
                    if e.code == "E_CAPS_UNGRANTED" && required.contains(&Capability::NativeFFI) && !caps.grants.get(&name).is_some_and(|g| g.allows(Capability::NativeFFI)) {
                        PkgError::new(
                            "E_CAPS_UNGRANTED",
                            format!(
                                "dependency `{}` ships C code ([native]) and needs `NativeFFI`, which ker.caps does not grant; C runs with the whole process's authority, so review it and add \"NativeFFI\" to [grant.{}] caps",
                                name, name
                            ),
                        )
                    } else if e.code == "E_CAPS_UNGRANTED" && !k.externs.is_empty() && !caps.grants.get(&name).is_some_and(|g| g.allows(Capability::Foreign)) {
                        PkgError::new(
                            "E_CAPS_UNGRANTED",
                            format!(
                                "dependency `{}` declares `extern \"C\"` functions ({}) and needs `Foreign`, which ker.caps does not grant; add \"Foreign\" (with \"NativeFFI\") to [grant.{}] caps after reviewing its C code",
                                name,
                                k.externs.iter().map(|x| x.symbol.as_str()).collect::<Vec<_>>().join(", "),
                                name
                            ),
                        )
                    } else {
                        e
                    }
                })?;
            }
        }
        Ok(())
    }

    /// Resolve the workspace rooted at `root_dir` and build every package in
    /// dependency order. A `ker.lock` next to the root is verified first.
    pub fn build_workspace(&mut self, root_dir: &Path) -> PkgResult<WorkspaceBuild> {
        self.build_workspace_with(root_dir, true)
    }

    /// [`Self::build_workspace`]; without `include_root` only the root's
    /// dependencies are built (the root is checked separately).
    fn build_workspace_with(&mut self, root_dir: &Path, include_root: bool) -> PkgResult<WorkspaceBuild> {
        let graph = resolve_locked_workspace(root_dir, &self.resolve)?;
        let mut built: BTreeMap<String, Kiface> = BTreeMap::new();
        let mut builds = Vec::new();
        for name in &graph.order {
            if *name == graph.root {
                Self::check_caps(&graph, &built, &self.resolve, !self.review_grants)?;
                if !include_root {
                    continue;
                }
            }
            let deps = Self::deps_ifaces(&graph, name, &built);
            let b = self.compile_package_if_stale(&graph, name, &deps)?;
            built.insert(name.clone(), b.kiface.clone());
            builds.push(b);
        }
        Ok(WorkspaceBuild { graph, builds })
    }

    /// Build the workspace, then link the root binary against its
    /// dependencies' `.kiface` templates and run `main` on the reference
    /// evaluator with a hermetic host.
    pub fn link_and_run(&mut self, root_dir: &Path) -> PkgResult<RunOutput> {
        let wb = self.build_workspace(root_dir)?;
        let built: BTreeMap<String, Kiface> = wb.builds.iter().map(|b| (b.name.clone(), b.kiface.clone())).collect();
        let deps = Self::deps_ifaces(&wb.graph, &wb.graph.root, &built);
        let root = &wb.graph.packages[&wb.graph.root];
        let (mut c, _) = check_package(root, &deps)?;
        crate::device_checks::attach_pins(&mut c, &root.dir);
        if !c.ok() {
            return Err(check_failed(&c, &format!("package `{}`", root.name)));
        }
        let policy = ScopePolicy::for_graph(&wb.graph)?;
        let program = super::scope::lower_confined(&c, &policy, false, false, &[]).map_err(|d| PkgError::new("E_BUILD_LOWER_FAILED", format!("{} diagnostics", d.len())))?;
        if program.entry.is_none() {
            return Err(PkgError::new("E_RUN_NO_MAIN", format!("package `{}` has no `fn main`", wb.graph.root)));
        }
        let mut host = crate::eval::CaptureHost::new();
        let out = crate::eval::run_main_with(&program, &mut host).map_err(|e| PkgError::new("E_RUN_TRAP", e.to_string()))?;
        Ok(RunOutput { value: out.value, stdout: host.stdout })
    }

    /// Build the workspace and check the root package against its
    /// dependencies' `.kiface` files: what `ker check`, `ker test` and the
    /// evaluator run on.
    /// Only the dependencies are compiled; the root's own diagnostics are
    /// returned in the `Checked` rather than as an error.
    pub fn check_root(&mut self, root_dir: &Path) -> PkgResult<(WorkspaceBuild, Checked, PackageScope)> {
        let wb = self.build_workspace_with(root_dir, false)?;
        let built: BTreeMap<String, Kiface> = wb.builds.iter().map(|b| (b.name.clone(), b.kiface.clone())).collect();
        let deps = Self::deps_ifaces(&wb.graph, &wb.graph.root, &built);
        let root = &wb.graph.packages[&wb.graph.root];
        let (mut c, scope) = check_package_mode(root, &deps, false, self.root_mode)?;
        crate::device_checks::attach_pins(&mut c, &root.dir);
        if c.ok() {
            check_c_symbols(&wb.graph, &built, (&wb.graph.root, &foreign_parts(&c, &scope)))?;
        }
        Ok((wb, c, scope))
    }
}

/// A17/F-M5: check a package's `trust.ker` (when present). Each record
/// names a function of the package (bare, or v1.2 qualified
/// `pkg::module::name`) whose source text still has the reviewed
/// `source_digest`. v1.2 Wave 3: a wrapper that reaches an `extern "C"`
/// function must call exactly that one extern directly, with the reviewed C
/// `symbol` and the package's current `[native]` digest as
/// `foreign_lib_digest`, keep foreign handles out of its signature
/// (`E_TRUST_FOREIGN_HANDLE`) and declare its result and row.
pub fn verify_trust(pkg: &ResolvedPackage, c: &Checked, scope: &PackageScope) -> PkgResult<()> {
    if !super::input_is_file(&pkg.dir.join(TRUST_FILE)) {
        return Ok(());
    }
    let trust = TrustFile::load(&pkg.dir)?;
    let r = &c.resolved;
    let policy = &r.foreign.policy;
    let mut seen_defs: BTreeMap<DefId, String> = BTreeMap::new();
    for (name, rec) in &trust.records {
        let err = |code: &'static str, msg: String| PkgError::at(code, TRUST_FILE, rec.line, 1, msg);
        let cands: Vec<DefId> = r
            .defs
            .iter()
            .filter(|d| d.kind == DefKind::Fn && scope.modules.contains(&d.module))
            .filter(|d| if name.contains("::") { crate::ffi::qualified_in(r, policy, d.id) == *name } else { d.name == *name })
            .map(|d| d.id)
            .collect();
        let def = match cands.as_slice() {
            [d] => *d,
            [] => return Err(err("E_TRUST_UNKNOWN", format!("trust.ker records `{}`, which is not a function of package `{}`", name, pkg.name))),
            _ => return Err(err("E_TRUST_UNKNOWN", format!("trust.ker records `{}`, which names {} functions of package `{}`; write its qualified name (`{}`)", name, cands.len(), pkg.name, crate::ffi::qualified_in(r, policy, cands[0])))),
        };
        if let Some(prev) = seen_defs.insert(def, name.clone()) {
            return Err(err(
                "E_TRUST_DUPLICATE",
                format!("wrapper `{}` is audited twice (as `{}` and `{}`)", r.def(def).qualified, prev, name),
            ));
        }
        // v1.1: `Device` is a non-erasable foreign TCB: a reviewed wrapper
        // cannot vouch for device code as `trusted pure`, whether it runs
        // it or (rc2) returns it in a closure.
        if c.ok() && crate::device_checks::device_use_or_latent(c, def) {
            return Err(err(
                "E_TRUST_DEVICE",
                format!("trust.ker records `{}` as `trusted pure`, but it runs device code or returns a function that does: `Device` is a foreign trusted computing base that `ker audit` always reports and trust.ker cannot erase", name),
            ));
        }
        let (direct, all) = crate::ffi::wrapper_externs(r, def);
        if !all.is_empty() {
            let shown = |xs: &std::collections::BTreeSet<DefId>| xs.iter().map(|x| format!("`{}`", r.def(*x).qualified)).collect::<Vec<_>>().join(", ");
            if direct.len() != 1 || all != direct {
                return Err(err(
                    "E_TRUST_FOREIGN",
                    format!("trust.ker can certify `{}` only as the wrapper of exactly one extern it calls directly, but it reaches {}", name, shown(&all)),
                ));
            }
            let ext = *direct.iter().next().unwrap();
            // The certificate's shape is judged on the wrapper's checked
            // type alone. A wrapper taking a function could run a callback's
            // `Foreign` (or anything else) under the review, and one
            // returning a function could hand out the extern itself.
            let scheme = c.typed.schemes.get(&def);
            if scheme.is_some_and(|sc| crate::ffi::wrapper_scheme_has_function(r, &c.typed, sc)) {
                return Err(err(
                    "E_TRUST_FOREIGN",
                    format!("trust.ker cannot certify `{}`: it takes or returns a function, and the certificate covers only its own call of `{}`, never a callback's effects or the extern as a value", name, r.def(ext).qualified),
                ));
            }
            if scheme.is_some_and(|sc| crate::ffi::wrapper_scheme_mentions_foreign(r, &c.typed, sc)) {
                return Err(err(
                    "E_TRUST_FOREIGN_HANDLE",
                    format!("trust.ker cannot certify `{}`: its signature carries a foreign handle, whose C state can change between calls, so the wrapper is not pure", name),
                ));
            }
            if r.fn_decl(def).is_some_and(|f| f.ret.is_none()) {
                return Err(err("E_TRUST_FOREIGN", format!("the certified wrapper `{}` must declare its result type and effects (`-> T` or `-> T ! {{...}}`)", name)));
            }
            if scheme.is_some_and(crate::ffi::wrapper_scheme_is_generic) {
                return Err(err(
                    "E_TRUST_FOREIGN",
                    format!("trust.ker cannot certify `{}`: a `trusted pure` extern wrapper must have a concrete signature with no value-position type parameters or `where` bounds", name),
                ));
            }
            if scheme.is_some_and(|sc| crate::ffi::wrapper_scheme_has_ctl_effect(r, &c.typed, sc)) {
                return Err(err(
                    "E_TRUST_FOREIGN",
                    format!("trust.ker cannot certify `{}`: its effect row includes a `ctl` or `multi` effect, whose handler receives a first-class continuation closing over the extern call", name),
                ));
            }
            let symbol = r.fn_decl(ext).and_then(|f| f.c_symbol()).unwrap_or("").to_string();
            if symbol != rec.symbol {
                return Err(err("E_TRUST_SYMBOL_MISMATCH", format!("`{}` was reviewed wrapping `{}`, but it calls `{}` (C symbol `{}`)", name, rec.symbol, r.def(ext).qualified, symbol)));
            }
            let ext_pkg = crate::ffi::module_package(r, policy, r.def(ext).module).unwrap_or_default();
            if ext_pkg != pkg.name {
                return Err(err(
                    "E_TRUST_FOREIGN",
                    format!(
                        "trust.ker in package `{}` cannot certify `{}` around extern `{}` from package `{}`; each package's trust.ker may only certify its own [native] externs",
                        pkg.name, name, r.def(ext).qualified, ext_pkg
                    ),
                ));
            }
            let lib = policy.native.get(&ext_pkg).cloned().unwrap_or_else(|| "none".into());
            if lib != rec.foreign_lib_digest {
                return Err(err(
                    "E_TRUST_DIGEST_MISMATCH",
                    format!("the C code behind `{}` (package `{}`) changed since {} reviewed it: its [native] digest is now {} (reviewed {})", name, ext_pkg, rec.reviewer, lib, rec.foreign_lib_digest),
                ));
            }
        } else if c.ok() && crate::tools::foreign_use_or_latent(c, def) {
            // v1.2: `Foreign` without an extern is non-erasable too.
            return Err(err(
                "E_TRUST_FOREIGN",
                format!("trust.ker records `{}` as `trusted pure`, but it performs `Foreign` or returns a function that does: foreign code is a trusted computing base that `ker audit` always reports and trust.ker cannot erase", name),
            ));
        }
        let digest = crate::ffi::wrapper_source_digest(r, policy, &c.sources, def);
        if digest != rec.source_digest {
            // Wave 6A (F10): the digest covers the same-package helpers a
            // wrapper of foreign code reaches; name them.
            let helpers: Vec<String> = if all.is_empty() { Vec::new() } else { crate::ffi::wrapper_helpers(r, policy, def).into_iter().map(|(n, _)| format!("`{}`", n)).collect() };
            let covers = if helpers.is_empty() { String::new() } else { format!(" (the digest covers the wrapper and the helpers it reaches: {})", helpers.join(", ")) };
            return Err(err(
                "E_TRUST_DIGEST_MISMATCH",
                format!("the source of `{}` changed since {} reviewed it: it is now {} (reviewed {}){}", name, rec.reviewer, digest, rec.source_digest, covers),
            ));
        }
        if !all.is_empty() && c.ok() && crate::tools::latent_foreign(c, def) {
            return Err(err(
                "E_TRUST_FOREIGN",
                format!("trust.ker records `{}` as `trusted pure`, but it returns a function that performs `Foreign`; the certificate covers only the call itself", name),
            ));
        }
    }
    Ok(())
}

// ===========================================================================
// Native separate compilation
// ===========================================================================

/// One package's native object for one build profile.
#[derive(Clone, Debug)]
pub struct ObjectBuild {
    pub name: String,
    pub object_path: PathBuf,
    pub manifest: ObjectManifest,
    /// Compiled by this call (`false`: the object was current).
    pub compiled: bool,
}

/// [`BuildCoordinator::build_native`]'s result.
#[derive(Clone, Debug)]
pub struct NativeWorkspaceBuild {
    pub workspace: WorkspaceBuild,
    /// Build profile key (compiler, flags, sanitizers, runtime).
    pub profile: String,
    /// Package objects in build order (dependencies; a library root last).
    pub objects: Vec<ObjectBuild>,
    /// The root executable (a binary package).
    pub binary: Option<LinkedReport>,
    /// `[native]` C builds (v0.6), one per package with a `[native]`
    /// table, in build order.
    pub native_c: Vec<NativeCBuild>,
}

/// One package's compiled `[native]` C sources.
#[derive(Clone, Debug)]
pub struct NativeCBuild {
    pub name: String,
    /// [`NativeDigest::digest`] of the package's native inputs.
    pub native_digest: String,
    /// One per host `c_sources` entry, in declaration order.
    pub objects: Vec<CObject>,
    /// `-l` libraries the package (and its pkg-config entries) link.
    pub libs: Vec<String>,
    /// `-L` directories from Homebrew and pkg-config.
    pub lib_dirs: Vec<PathBuf>,
    /// macOS frameworks (`-framework <Name>`) from `[native.macos].frameworks`.
    pub frameworks: Vec<String>,
    /// Canonical resolved Homebrew prefixes (for cache/profile observability; never written to `ker.lock`).
    pub homebrew_prefixes: Vec<PathBuf>,
}

impl NativeCBuild {
    /// Objects compiled by this build (the rest were reused).
    pub fn compiled(&self) -> usize {
        self.objects.iter().filter(|o| o.compiled).count()
    }
}

fn native_error(e: crate::native::NativeError) -> PkgError {
    if e.code == "E_TREE_SYMLINK" {
        return PkgError::new("E_TREE_SYMLINK", e.message);
    }
    PkgError::new("E_NATIVE_BUILD", format!("error[{}]: {}", e.code, e.message))
}

/// A `[native]` C step's error keeps its own code (`E_NATIVE_C_COMPILE`,
/// `E_NATIVE_PKG_CONFIG_FLAG`, ...).
fn native_c_error(e: crate::native::NativeError) -> PkgError {
    const KEPT: [&str; 14] = [
        "E_EXTERN_SIG_MISMATCH",
        "E_NATIVE_C_COMPILE",
        "E_NATIVE_CC",
        "E_NATIVE_FORBIDDEN_ASM",
        "E_NATIVE_PATH_ESCAPE",
        "E_NATIVE_PKG_CONFIG_FLAG",
        "E_NATIVE_PKG_CONFIG",
        "E_NATIVE_HOMEBREW",
        "E_NATIVE_INVALID",
        "E_NATIVE_INVALID_LIB",
        "E_NATIVE_LINK",
        "E_CC_NOT_FOUND",
        "E_CC_FAILED",
        "E_IO",
    ];
    match KEPT.iter().find(|c| **c == e.code) {
        Some(code) => PkgError::new(code, e.message),
        None => native_error(e),
    }
}

/// What `ker audit` shows for one package with a `[native]` table: every C
/// input with its digest, what it links, and whether the root's `ker.caps`
/// grants `NativeFFI` for the package's exact digest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeAudit {
    pub package: String,
    /// The package's tree digest (what a grant pins).
    pub digest: String,
    pub root: bool,
    pub native: NativeIface,
    /// The root package's own C code needs no grant.
    pub granted: bool,
}

impl NativeAudit {
    pub fn to_json(&self) -> Json {
        Json::obj()
            .with("package", self.package.as_str())
            .with("digest", self.digest.as_str())
            .with("root", self.root)
            .with("capability", Capability::NativeFFI.as_str())
            .with("granted", self.granted)
            .with("native", self.native.to_json())
    }
}

/// Every package of the workspace at `root_dir` that ships C code, in
/// build order, with its native inputs and `NativeFFI` grant state. A
/// package whose native inputs fail to resolve (an escaping path, a
/// symlink, a missing file) is an error, as in a build.
pub fn native_audit(root_dir: &Path, opts: &ResolveOptions) -> PkgResult<Vec<NativeAudit>> {
    let graph = resolve_locked_workspace(root_dir, opts)?;
    let root = &graph.packages[&graph.root];
    let caps_path = root.dir.join(CAPS_FILE);
    let caps = if super::input_is_file(&caps_path) { CapsFile::load(&root.dir)? } else { CapsFile::default() };
    let mut out = Vec::new();
    for name in &graph.order {
        let pkg = &graph.packages[name];
        let Some(spec) = pkg.native_spec() else { continue };
        let digest = native_digest(&pkg.dir, spec)?;
        let is_root = *name == graph.root;
        let need: BTreeSet<Capability> = [Capability::NativeFFI].into_iter().collect();
        let granted = is_root || caps.check_required(name, &pkg.digest, &need).is_ok();
        out.push(NativeAudit { package: name.clone(), digest: pkg.digest.clone(), root: is_root, native: NativeIface::from_digest(&digest), granted });
    }
    Ok(out)
}

const OBJECT_STAMP_HEADER: &str = "ker-object-stamp v2";

/// The lowering profile a package object is compiled under: the root's
/// `--release` and `--contracts` (Astra rc2 B2). Dependency objects are
/// lowered with it and kept apart per profile, exactly like the root's own
/// code, so a release binary never runs a dependency's debug-only `spec`
/// contracts and `--contracts=verify-proved` never reuses a debug object.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoweringProfile {
    pub release: bool,
    pub contracts_verify_proved: bool,
}

impl LoweringProfile {
    pub fn of(opts: &CheckOptions) -> LoweringProfile {
        LoweringProfile { release: opts.release, contracts_verify_proved: opts.contracts_verify_proved }
    }

    /// `debug` / `release`, plus `-verify-proved`.
    pub fn tag(&self) -> String {
        format!("{}{}", if self.release { "release" } else { "debug" }, if self.contracts_verify_proved { "-verify-proved" } else { "" })
    }
}

/// `<pkg>-<first 16 hex digits of digest>.<ext>`: a content-addressed name.
fn content_name(pkg: &str, digest: &str, ext: &str) -> String {
    let hex = digest.strip_prefix("sha256:").unwrap_or(digest);
    format!("{}-{}.{}", pkg, &hex[..hex.len().min(16)], ext)
}

static OBJECT_TMP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl BuildCoordinator {
    /// `<target>/<pkg>/native/<profile>/`.
    pub fn native_dir(&self, name: &str, profile: &str) -> PathBuf {
        self.pkg_dir(name).join("native").join(profile)
    }

    /// `<target>/<pkg>/native/<profile>/<pkg>.ostamp`: which object is
    /// current for which inputs.
    fn stamp_path(&self, name: &str, profile: &str) -> PathBuf {
        self.native_dir(name, profile).join(format!("{}.ostamp", name))
    }

    /// The current object of `name` for `profile`:
    /// `<target>/<pkg>/native/<profile>/<pkg>-<sha256 prefix>.o`, named by
    /// its own content (Astra rc2 B3). An object file is never rewritten
    /// with different bytes, so the path handed to the linker cannot change
    /// under it when another build shares the target directory. Without a
    /// stamp, the legacy `<pkg>.o` path.
    pub fn object_path(&self, name: &str, profile: &str) -> PathBuf {
        let dir = self.native_dir(name, profile);
        let digest = std::fs::read_to_string(self.stamp_path(name, profile)).ok().and_then(|s| s.lines().nth(3).map(str::to_string));
        match digest {
            Some(d) if super::is_sha256_digest(&d) => dir.join(content_name(name, &d, "o")),
            _ => dir.join(format!("{}.o", name)),
        }
    }

    /// Native objects of `name` compiled by this coordinator.
    pub fn object_build_count(&self, name: &str) -> u32 {
        self.stats(name).object_builds
    }

    /// Compile `name`'s object for `profile` unless the current one was
    /// built from the same inputs (its stamp holds the package's input
    /// fingerprint `fp`, from this build's memory).
    #[allow(clippy::too_many_arguments)]
    fn ensure_object(&mut self, graph: &DepGraph, name: &str, deps: &BTreeMap<String, Kiface>, fp: &str, opts: &NativeOptions, profile: &str, lowering: LoweringProfile, policy: &ScopePolicy) -> PkgResult<ObjectBuild> {
        let dir = self.native_dir(name, profile);
        self.guard_target_path(&dir)?;
        let stamp_path = self.stamp_path(name, profile);
        // The stamp pins the inputs (the package's input fingerprint and the
        // root's `ker.caps` scope policy, which the object's probes carry)
        // and the SHA-256 of the `.o` and `.osyms` (A12/F-M1): a corrupted
        // or replaced output is rebuilt, never linked. Both files are named
        // by the object's digest, and the manifest is parsed from the bytes
        // that were verified.
        // Native objects may embed locations from specialized dependencies.
        // Include exact template digests even on a frontend cache hit.
        let mut locations = HashBuf::new("ker.object.locations/v1");
        for dep in deps.values() {
            for template in &dep.templates {
                locations.str(&template.module).str(&template.digest);
            }
        }
        let inputs = format!("{}\n{}:{}\n{}\n", OBJECT_STAMP_HEADER, fp, locations.digest(), policy.digest());
        if let Ok(stamp) = std::fs::read_to_string(&stamp_path) {
            if let Some(rest) = stamp.strip_prefix(inputs.as_str()) {
                let mut lines = rest.lines();
                let (want_obj, want_man) = (lines.next().unwrap_or(""), lines.next().unwrap_or(""));
                if super::is_sha256_digest(want_obj) {
                    let obj = dir.join(content_name(name, want_obj, "o"));
                    let man_path = dir.join(content_name(name, want_obj, "osyms"));
                    let obj_ok = std::fs::read(&obj).map(|b| digest_of(&b) == want_obj).unwrap_or(false);
                    let man = std::fs::read(&man_path).ok().filter(|b| digest_of(b) == want_man);
                    if obj_ok {
                        if let Some(manifest) = man.and_then(|b| String::from_utf8(b).ok()).and_then(|t| ObjectManifest::parse(&t)) {
                            return Ok(ObjectBuild { name: name.to_string(), object_path: obj, manifest, compiled: false });
                        }
                    }
                }
            }
        }
        let pkg = graph.packages.get(name).ok_or_else(|| PkgError::new("E_DEP_NOT_FOUND", format!("`{}` is not in the dependency graph", name)))?;
        let (mut c, scope) = check_package(pkg, deps)?;
        // A dependency's devices are pinned by the workspace root.
        crate::device_checks::attach_pins(&mut c, &graph.packages[&graph.root].dir);
        if !c.ok() {
            return Err(check_failed(&c, &format!("package `{}`", name)));
        }
        let roots = object_roots(&c, &scope);
        let program = super::scope::lower_confined(&c, policy, lowering.release, lowering.contracts_verify_proved, &roots).map_err(|diags| {
            let msgs: Vec<String> = diags.iter().map(|d| d.render(&c.sources)).collect();
            PkgError::new("E_BUILD_LOWER_FAILED", format!("package `{}` failed to lower:\n{}", name, msgs.join("\n")))
        })?;
        let provide: BTreeSet<String> = roots.iter().map(|d| c.resolved.def(*d).qualified.clone()).collect();
        // Compile to a private temporary name, then publish under the
        // object's own digest (an atomic rename; an existing file of that
        // name already has these exact bytes).
        let n = OBJECT_TMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        let tmp = dir.join(format!(".{}-{}-{}-{}.o", name, std::process::id(), n, nanos));
        let report = compile_package_object(&program, name, &provide, opts, &tmp).map_err(native_error)?;
        let bytes = std::fs::read(&tmp).map_err(|e| PkgError::new("E_IO", format!("{}: {}", tmp.display(), e)))?;
        let obj_digest = digest_of(&bytes);
        let obj = dir.join(content_name(name, &obj_digest, "o"));
        if let Err(e) = std::fs::rename(&tmp, &obj) {
            let _ = std::fs::remove_file(&tmp);
            return Err(PkgError::new("E_IO", format!("{}: {}", obj.display(), e)));
        }
        let man_text = report.manifest.to_text();
        write_atomic(&dir.join(content_name(name, &obj_digest, "osyms")), man_text.as_bytes())?;
        let stamp = format!("{}{}\n{}\n", inputs, obj_digest, digest_of(man_text.as_bytes()));
        write_atomic(&stamp_path, stamp.as_bytes())?;
        self.stats.entry(name.to_string()).or_default().object_builds += 1;
        Ok(ObjectBuild { name: name.to_string(), object_path: obj, manifest: report.manifest, compiled: true })
    }

    /// Build the workspace natively: every dependency compiles once into a
    /// C object (`<pkg>.o`, reused while its inputs are unchanged), and a
    /// binary root links its own translation unit against those objects
    /// and the cached `libkerrt.a` at `opts.output`. Dependencies are never
    /// recompiled for a client: generic code is specialized in the client
    /// from the `.kiface` templates, everything else is linked. The root is
    /// checked under [`Self::root_mode`] (`--strict`, `--release`,
    /// `--contracts`), refuses typed holes, and every package's file
    /// operations are confined to its `ker.caps` directories.
    pub fn build_native(&mut self, root_dir: &Path, opts: &NativeOptions) -> PkgResult<NativeWorkspaceBuild> {
        self.build_native_entry(root_dir, opts, None)
    }

    /// v1.2 Wave 3: build a binary whose entry is the root package's test
    /// `test` (its identity `(source name, test name)`) instead of `main`.
    /// `ker test` runs a test that reaches `extern "C"` code this way: the
    /// reference evaluator cannot call C. The binary traps (non-zero exit)
    /// when the test fails.
    pub fn build_native_test(&mut self, root_dir: &Path, opts: &NativeOptions, test: &(String, String)) -> PkgResult<NativeWorkspaceBuild> {
        self.build_native_entry(root_dir, opts, Some(test))
    }

    fn build_native_entry(&mut self, root_dir: &Path, opts: &NativeOptions, test: Option<&(String, String)>) -> PkgResult<NativeWorkspaceBuild> {
        let wb = self.build_workspace(root_dir)?;
        // The object profile: compiler, flags, sanitizers, runtime, and the
        // root's `--release` / `--contracts` lowering (Astra rc2 B2).
        let lowering = LoweringProfile::of(&self.root_mode.opts);
        let profile = format!("{}-{}", object_profile(opts).map_err(native_error)?, lowering.tag());
        let policy = ScopePolicy::for_graph(&wb.graph)?;
        let built: BTreeMap<String, Kiface> = wb.builds.iter().map(|b| (b.name.clone(), b.kiface.clone())).collect();
        let fps: BTreeMap<String, String> = wb.builds.iter().map(|b| (b.name.clone(), b.input_fingerprint.clone())).collect();
        let fp_of = |name: &str| fps.get(name).cloned().ok_or_else(|| PkgError::new("E_BUILD_STATE", format!("package `{}` has no build state", name)));
        let mut objects = Vec::new();
        for name in wb.graph.order.clone() {
            if name == wb.graph.root {
                continue;
            }
            let deps = Self::deps_ifaces(&wb.graph, &name, &built);
            objects.push(self.ensure_object(&wb.graph, &name, &deps, &fp_of(&name)?, opts, &profile, lowering, &policy)?);
        }
        let root_name = wb.graph.root.clone();
        let root = &wb.graph.packages[&root_name];
        let deps = Self::deps_ifaces(&wb.graph, &root_name, &built);
        let (mut c, scope) = check_package_mode(root, &deps, true, self.root_mode)?;
        crate::device_checks::attach_pins(&mut c, &root.dir);
        if !c.ok() {
            return Err(check_failed(&c, &format!("package `{}`", root.name)));
        }
        check_c_symbols(&wb.graph, &built, (&root_name, &foreign_parts(&c, &scope)))?;
        let (native_c, _) = self.prepare_native_c(&wb, &c, &scope, opts, &profile)?;
        let root = &wb.graph.packages[&root_name];
        if let Some(h) = c.holes().first() {
            let f = c.sources.get(h.source);
            let lc = f.line_col(h.span.start);
            return Err(PkgError::at(
                "E_HOLE_IN_BUILD",
                &f.name,
                lc.line,
                lc.col,
                format!("package `{}` still contains the typed hole `?{}`; a native binary cannot be built until it is filled (`ker check --json` lists candidates)", root_name, h.name),
            ));
        }
        let binary = if test.is_some() || root.dir.join("src/main.ker").is_file() {
            let mut program = super::scope::lower_confined(&c, &policy, c.opts.release, c.opts.contracts_verify_proved, &[]).map_err(|diags| {
                let msgs: Vec<String> = diags.iter().map(|d| d.render(&c.sources)).collect();
                PkgError::new("E_BUILD_LOWER_FAILED", format!("package `{}` failed to lower:\n{}", root_name, msgs.join("\n")))
            })?;
            if let Some(id) = test {
                let Some(func) = program.tests.iter().find(|t| crate::proptest::test_identity(&program, t.source, &t.name) == *id).map(|t| t.func) else {
                    return Err(PkgError::new("E_TEST_NOT_FOUND", format!("package `{}` has no test {:?} in {}", root_name, id.1, id.0)));
                };
                program.entry = Some(func);
                program.entry_reads_args = false;
            }
            let dep_objs: Vec<(ObjectManifest, PathBuf)> = objects.iter().map(|o| (o.manifest.clone(), o.object_path.clone())).collect();
            let cache = self.native_dir(&root_name, &profile);
            self.guard_target_path(&cache)?;
            let mut link_in = NativeLinkInputs::default();
            for b in &native_c {
                link_in.objects.extend(b.objects.iter().map(|o| o.object_path.clone()));
                for d in &b.lib_dirs {
                    if !link_in.lib_dirs.contains(d) {
                        link_in.lib_dirs.push(d.clone());
                    }
                }
                for l in &b.libs {
                    if !link_in.libs.contains(l) {
                        link_in.libs.push(l.clone());
                    }
                }
                for fw in &b.frameworks {
                    if !link_in.frameworks.contains(fw) {
                        link_in.frameworks.push(fw.clone());
                    }
                }
            }
            Some(build_linked_binary_with_native(&program, opts, &dep_objs, &link_in, &cache).map_err(native_error)?)
        } else {
            let o = self.ensure_object(&wb.graph, &root_name, &deps, &fp_of(&root_name)?, opts, &profile, lowering, &policy)?;
            objects.push(o);
            None
        };
        Ok(NativeWorkspaceBuild { workspace: wb, profile, objects, binary, native_c })
    }

    /// `[native]` C objects compiled by this coordinator.
    pub fn native_c_build_count(&self, name: &str) -> u32 {
        self.stats(name).native_c_builds
    }

    /// Use the same verified prototype stamps and C objects for test
    /// lookup and linking. Only called after the workspace capability check
    /// and the C symbol check of the same root check.
    pub(crate) fn prepare_native_c(&mut self, wb: &WorkspaceBuild, c: &Checked, scope: &PackageScope, opts: &NativeOptions, profile: &str) -> PkgResult<(Vec<NativeCBuild>, String)> {
        let mut builds = Vec::new();
        let mut inputs = HashBuf::new("ker.native-compile-inputs/v1");
        for name in &wb.graph.order {
            let pkg = &wb.graph.packages[name];
            if pkg.native_spec().is_none() {
                continue;
            }
            let prototypes = if *name == wb.graph.root {
                let (externs, types) = foreign_parts(c, scope);
                extern_prototypes(&externs, &types)
            } else {
                let dep = wb.get(name).ok_or_else(|| PkgError::new("E_BUILD_STATE", format!("missing interface for {name}")))?;
                extern_prototypes(&dep.kiface.externs, &dep.kiface.foreign_types)
            };
            if let Some(build) = self.ensure_native_c(pkg, opts, profile, &prototypes, &mut inputs)? {
                builds.push(build);
            }
        }
        Ok((builds, inputs.digest()))
    }

    /// Compile `pkg`'s `[native]` C sources into content-addressed objects
    /// under `<target>/<pkg>/native/<profile>/c/` (reused while their
    /// inputs are unchanged; see [`compile_native_sources`]). The native
    /// inputs are re-hashed and must still match what resolution recorded
    /// (and `ker.lock` pinned), so a file edited after the capability check
    /// is refused rather than compiled.
    fn ensure_native_c(&mut self, pkg: &ResolvedPackage, opts: &NativeOptions, profile: &str, prototypes: &[(String, String)], inputs: &mut HashBuf) -> PkgResult<Option<NativeCBuild>> {
        let Some(spec) = pkg.native_spec() else { return Ok(None) };
        let nd = native_digest(&pkg.dir, spec)?;
        if let Some(want) = &pkg.native_digest {
            if *want != nd.digest {
                return Err(PkgError::new("E_NATIVE_CHANGED", format!("the [native] inputs of `{}` changed during the build; rebuild", pkg.name)));
            }
        }
        let host = spec.for_host();
        let hb = if host.homebrew.is_empty() {
            HomebrewFlags::default()
        } else {
            resolve_homebrew(&host.homebrew).map_err(native_c_error)?
        };
        let pc = if host.pkg_config.is_empty() {
            PkgConfigFlags::default()
        } else {
            resolve_pkg_config(&host.pkg_config).map_err(native_c_error)?
        };
        let mut sources = Vec::new();
        for rel in &host.c_sources {
            let path = super::hash::resolve_native_path(&pkg.dir, rel, NativePathKind::CSource)?;
            let digest = nd.source_digest(rel).ok_or_else(|| PkgError::new("E_NATIVE_INVALID", format!("[native].c_sources `{}` has no digest", rel)))?.to_string();
            sources.push(CSourceInput { rel: rel.clone(), path, digest });
        }
        let mut include_dirs = Vec::new();
        for rel in &host.include_dirs {
            include_dirs.push(super::hash::resolve_native_path(&pkg.dir, rel, NativePathKind::IncludeDir)?);
        }
        let out_dir = self.native_dir(&pkg.name, profile).join("c");
        self.guard_target_path(&out_dir)?;
        std::fs::create_dir_all(&out_dir).map_err(|e| PkgError::new("E_IO", format!("{}: {}", out_dir.display(), e)))?;
        guard_no_symlinks(&self.target_dir, &out_dir)?;
        let mut libs: Vec<String> = Vec::new();
        for l in host.libs.iter().chain(pc.libs.iter()) {
            if !libs.contains(l) {
                libs.push(l.clone());
            }
        }
        let mut lib_dirs: Vec<PathBuf> = Vec::new();
        for d in hb.lib_dirs.iter().chain(pc.lib_dirs.iter()) {
            if !lib_dirs.contains(d) {
                lib_dirs.push(d.clone());
            }
        }
        let homebrew_prefixes = hb.prefixes.clone();
        let lock_files: BTreeSet<String> = super::lock::tree_files(&pkg.dir)?.into_iter().collect();
        let mut hashed_pkg_files: BTreeSet<PathBuf> = BTreeSet::new();
        for f in nd
            .c_sources
            .iter()
            .chain(&nd.headers)
            .chain(&nd.include_files)
            .chain(&nd.macos.c_sources)
            .chain(&nd.macos.headers)
            .chain(&nd.linux.c_sources)
            .chain(&nd.linux.headers)
        {
            if lock_files.contains(&f.path) {
                if let Ok(canon) = pkg.dir.join(&f.path).canonicalize() {
                    hashed_pkg_files.insert(canon);
                }
            }
        }
        let input = NativeCompileInput {
            pkg: pkg.name.clone(),
            sources,
            include_dirs,
            native_digest: nd.digest.clone(),
            pkg_config: pc,
            homebrew: hb,
        };
        inputs.str(&pkg.name).str(&nd.digest).str(&input.homebrew.key_text()).str(&input.pkg_config.key_text());
        // v1.2 Wave 3: the package's externs against its own headers.
        if !prototypes.is_empty() {
            let mut headers = Vec::new();
            for rel in &host.headers {
                headers.push(super::hash::resolve_native_path(&pkg.dir, rel, NativePathKind::Header)?);
            }
            if headers.is_empty() {
                return Err(PkgError::new("E_EXTERN_NO_HEADER", format!("package `{}` declares `extern \"C\"` functions but its [native] table lists no `headers` to check them against", pkg.name)));
            }
            let mut hin = input.clone();
            hin.include_dirs.insert(0, pkg.dir.clone());
            inputs.str(&crate::native::link::checked_header_digest_with_hashed(&hin, Some(&hashed_pkg_files), &headers, prototypes, opts, &out_dir).map_err(native_c_error)?);
        }
        let objects = crate::native::link::compile_native_sources_with_hashed(&input, Some(&hashed_pkg_files), opts, &out_dir).map_err(native_c_error)?;
        inputs.u64(objects.len() as u64);
        for object in &objects {
            inputs.str(&object.key);
        }
        let compiled = objects.iter().filter(|o| o.compiled).count() as u32;
        self.stats.entry(pkg.name.clone()).or_default().native_c_builds += compiled;
        Ok(Some(NativeCBuild {
            name: pkg.name.clone(),
            native_digest: nd.digest,
            objects,
            libs,
            lib_dirs,
            frameworks: host.frameworks,
            homebrew_prefixes,
        }))
    }
}
