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

use super::caps::{capability_for_effect, Capability, CapsFile, CAPS_FILE};
use super::hash::{hash_package, HashEngine, HashReport, PackageScope, ParamMode};
use super::lock::{resolve_workspace, DepGraph, Lockfile, ResolveOptions, ResolvedPackage, LOCK_FILE};
use super::{digest_of, write_atomic, HashBuf, PkgError, PkgResult, COMPILER_BUILD_ID, EDITION};
use crate::ast::ItemKind;
use crate::native::link::{build_linked_binary, compile_package_object, object_profile, LinkedReport, ObjectManifest};
use crate::native::NativeOptions;
use crate::driver::{self, Checked};
use crate::json::Json;
use crate::resolve::{DefId, DefKind, STD_MODULE};
use crate::sha256::sha256;
use crate::types::{label_shown, Ty, TyPrinter};

pub const KIFACE_MAGIC: &[u8; 4] = b"KERI";
pub const KIFACE_FORMAT_VERSION: u32 = 1;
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
}

struct W {
    out: Vec<u8>,
}

impl W {
    fn u8(&mut self, v: u8) {
        self.out.push(v);
    }
    fn u32(&mut self, v: u32) {
        self.out.extend_from_slice(&v.to_le_bytes());
    }
    fn bool(&mut self, b: bool) {
        self.u8(b as u8);
    }
    fn str(&mut self, s: &str) {
        self.u32(s.len() as u32);
        self.out.extend_from_slice(s.as_bytes());
    }
    fn strs(&mut self, v: &[String]) {
        self.u32(v.len() as u32);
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
    fn count(&mut self) -> PkgResult<usize> {
        let n = self.u32()? as usize;
        // Every element takes at least one byte: a larger count is corrupt.
        if n > self.b.len() - self.i {
            return Err(corrupt("element count exceeds the file size"));
        }
        Ok(n)
    }
    fn str(&mut self) -> PkgResult<String> {
        let n = self.u32()? as usize;
        let s = self.take(n)?;
        String::from_utf8(s.to_vec()).map_err(|_| corrupt("invalid UTF-8 in .kiface"))
    }
    fn strs(&mut self) -> PkgResult<Vec<String>> {
        let n = self.count()?;
        (0..n).map(|_| self.str()).collect()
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
        h.digest()
    }

    pub fn export(&self, qualified: &str) -> Option<&ExportedSymbol> {
        self.exports.iter().find(|e| e.id.qualified() == qualified)
    }

    pub fn template(&self, module: &str) -> Option<&Template> {
        self.templates.iter().find(|t| t.module == module)
    }

    /// Canonical binary encoding.
    pub fn encode(&self) -> Vec<u8> {
        let mut w = W { out: Vec::new() };
        w.out.extend_from_slice(KIFACE_MAGIC);
        w.u32(KIFACE_FORMAT_VERSION);
        w.str(&self.pkg_id);
        w.str(&self.edition);
        w.str(&self.compiler_build_id);
        w.str(&self.abi_iface_hash);
        w.str(&self.semantic_dep_hash);
        w.u32(self.exports.len() as u32);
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
            w.u32(e.param_modes.len() as u32);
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
        w.u32(self.adts.len() as u32);
        for a in &self.adts {
            w.id(&a.id);
            w.strs(&a.params);
            w.bool(a.opaque);
            w.bool(a.is_struct);
            w.u32(a.ctors.len() as u32);
            for c in &a.ctors {
                w.u32(c.tag);
                w.str(&c.name);
                w.u32(c.fields.len() as u32);
                for (n, t) in &c.fields {
                    w.str(n);
                    w.str(t);
                }
            }
        }
        w.u32(self.effects.len() as u32);
        for e in &self.effects {
            w.id(&e.id);
            w.bool(e.is_cap);
            w.strs(&e.params);
            w.strs(&e.ops);
        }
        w.u32(self.traits.len() as u32);
        for t in &self.traits {
            w.id(&t.id);
            w.str(&t.param);
            w.strs(&t.supertraits);
            w.strs(&t.assoc_types);
            w.u32(t.methods.len() as u32);
            for (s, total, default) in &t.methods {
                w.str(s);
                w.bool(*total);
                w.bool(*default);
            }
        }
        w.u32(self.templates.len() as u32);
        for t in &self.templates {
            w.str(&t.module);
            w.str(&t.source);
            w.str(&t.digest);
        }
        let sum = sha256(&w.out);
        w.out.extend_from_slice(&sum);
        w.out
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
        let pkg_id = r.str()?;
        let edition = r.str()?;
        let compiler_build_id = r.str()?;
        let abi_iface_hash = r.str()?;
        let semantic_dep_hash = r.str()?;
        let n = r.count()?;
        let mut exports = Vec::with_capacity(n);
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
            let nm = r.count()?;
            let mut param_modes = Vec::with_capacity(nm);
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
        let n = r.count()?;
        let mut adts = Vec::with_capacity(n);
        for _ in 0..n {
            let id = r.id()?;
            let params = r.strs()?;
            let opaque = r.bool()?;
            let is_struct = r.bool()?;
            let nc = r.count()?;
            let mut ctors = Vec::with_capacity(nc);
            for _ in 0..nc {
                let tag = r.u32()?;
                let name = r.str()?;
                let nf = r.count()?;
                let mut fields = Vec::with_capacity(nf);
                for _ in 0..nf {
                    fields.push((r.str()?, r.str()?));
                }
                ctors.push(CtorIface { tag, name, fields });
            }
            adts.push(AdtIface { id, params, opaque, is_struct, ctors });
        }
        let n = r.count()?;
        let mut effects = Vec::with_capacity(n);
        for _ in 0..n {
            effects.push(EffectIface { id: r.id()?, is_cap: r.bool()?, params: r.strs()?, ops: r.strs()? });
        }
        let n = r.count()?;
        let mut traits = Vec::with_capacity(n);
        for _ in 0..n {
            let id = r.id()?;
            let param = r.str()?;
            let supertraits = r.strs()?;
            let assoc_types = r.strs()?;
            let nm = r.count()?;
            let mut methods = Vec::with_capacity(nm);
            for _ in 0..nm {
                methods.push((r.str()?, r.bool()?, r.bool()?));
            }
            traits.push(TraitIface { id, param, supertraits, assoc_types, methods });
        }
        let n = r.count()?;
        let mut templates = Vec::with_capacity(n);
        for _ in 0..n {
            templates.push(Template { module: r.str()?, source: r.str()?, digest: r.str()? });
        }
        if r.i != body.len() {
            return Err(corrupt("trailing bytes in .kiface"));
        }
        let k = Kiface { pkg_id, edition, compiler_build_id, abi_iface_hash, semantic_dep_hash, exports, adts, effects, traits, templates };
        if k.compute_abi_hash() != k.abi_iface_hash {
            return Err(corrupt("abi_iface_hash does not match the exported symbols"));
        }
        for t in &k.templates {
            if digest_of(t.source.as_bytes()) != t.digest {
                return Err(corrupt(format!("template `{}` does not match its digest", t.module)));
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

    /// The host capabilities this package's exported functions require,
    /// from their effect rows (Ker's effect typing makes them visible).
    pub fn required_capabilities(&self) -> BTreeSet<Capability> {
        self.exports.iter().flat_map(|e| e.effect_row.iter()).filter_map(|l| capability_for_effect(l)).collect()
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
        Json::obj()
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
    }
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

/// Build the `.kiface` of `scope` from a checked program.
pub fn extract_kiface(c: &Checked, scope: &PackageScope, edition: &str) -> Kiface {
    let report = hash_package(c, scope);
    extract_with_report(c, scope, edition, &report)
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
                    let ops = ei.ops.iter().map(|o| super::hash::op_sig_text(&r.op(*o).sig)).collect();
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
                        methods: ti.methods.iter().map(|m| (super::hash::op_sig_text(m), m.is_total, m.default_body.is_some())).collect(),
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
            Template { module: m.path.join("::"), digest: digest_of(text.as_bytes()), source: text }
        })
        .collect();
    templates.sort_by(|a, b| a.module.cmp(&b.module));
    let mut k = Kiface {
        pkg_id: scope.name.clone(),
        edition: edition.to_string(),
        compiler_build_id: COMPILER_BUILD_ID.to_string(),
        abi_iface_hash: String::new(),
        semantic_dep_hash: report.semantic_dep_hash.clone(),
        exports,
        adts,
        effects,
        traits,
        templates,
    };
    k.abi_iface_hash = k.compute_abi_hash();
    debug_assert_eq!(k.abi_iface_hash, report.abi_iface_hash);
    k
}

/// The definitions a package object compiles: every non-generic `fn` the
/// package owns (generic and effect-polymorphic ones are specialized in
/// clients from the `.kiface` templates), except a binary's `main`.
pub fn object_roots(c: &Checked, scope: &PackageScope) -> Vec<DefId> {
    let eng = HashEngine::new(c);
    let entry = c.resolved.entry_module();
    c.resolved
        .defs
        .iter()
        .filter(|d| scope.owns(d) && !d.is_std && d.kind == DefKind::Fn && !(d.name == "main" && d.module == entry) && !eng.is_generic(d.id))
        .map(|d| d.id)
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
    /// Inputs byte-identical to the last build: no frontend run.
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

/// Every `.ker` file under `src/`, as `(module path, relative file)`.
/// `src/lib.ker` is the package module itself; `src/main.ker` is the
/// binary entry (path `[]`); `src/a/b.ker` is `<pkg>::a::b`.
fn package_modules(pkg: &ResolvedPackage) -> PkgResult<Vec<(Vec<String>, String)>> {
    let mut out = Vec::new();
    for rel in super::lock::tree_files(&pkg.dir)? {
        let Some(inner) = rel.strip_prefix("src/") else { continue };
        let Some(stem) = inner.strip_suffix(".ker") else { continue };
        let path: Vec<String> = match stem {
            "main" => Vec::new(),
            "lib" => vec![pkg.name.clone()],
            s => std::iter::once(pkg.name.clone()).chain(s.split('/').map(str::to_string)).collect(),
        };
        out.push((path, rel));
    }
    Ok(out)
}

/// Check one package with the real frontend. Its own modules come from its
/// directory; every dependency module comes from that dependency's
/// `.kiface` templates.
pub fn check_package(pkg: &ResolvedPackage, deps: &BTreeMap<String, Kiface>) -> PkgResult<(Checked, PackageScope)> {
    check_package_with(pkg, deps, true)
}

/// [`check_package`]; with `strict = false` a package that does not
/// typecheck is returned with its diagnostics instead of an error (what
/// `ker check` reports).
pub fn check_package_with(pkg: &ResolvedPackage, deps: &BTreeMap<String, Kiface>, strict: bool) -> PkgResult<(Checked, PackageScope)> {
    let modules = package_modules(pkg)?;
    if modules.is_empty() {
        return Err(PkgError::new("E_BUILD_NO_SOURCES", format!("package `{}` has no .ker files under src/", pkg.name)));
    }
    let own_dir = pkg.dir.clone();
    let own_name = pkg.name.clone();
    let deps_for_loader = deps.clone();
    let loader = move |path: &[String]| -> Option<(String, String)> {
        let first = path.first()?;
        if *first == own_name {
            let rel = if path.len() == 1 { "src/lib.ker".to_string() } else { format!("src/{}.ker", path[1..].join("/")) };
            let text = std::fs::read_to_string(own_dir.join(&rel)).ok()?;
            return Some((format!("pkg:{}/{}", own_name, rel), text));
        }
        let k = deps_for_loader.get(first)?;
        let module = path.join("::");
        let t = k.template(&module)?;
        Some((format!("kiface:{}/{}", k.pkg_id, module), t.source.clone()))
    };
    let (entry_name, entry_text, is_bin) = match modules.iter().find(|(p, _)| p.is_empty()) {
        Some((_, rel)) => {
            let text = super::read_text(&pkg.dir.join(rel), "E_IO")?;
            (format!("pkg:{}/{}", pkg.name, rel), text, true)
        }
        None => {
            let uses: String = modules.iter().map(|(p, _)| format!("use {}\n", p.join("::"))).collect();
            (format!("pkg:{}/<package>", pkg.name), uses, false)
        }
    };
    let c = driver::check(driver::load(&entry_name, &entry_text, &loader));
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
    let mut text = format!("// ker artifact v1 package={} compiler={}\n// semantic_dep_hash={}\n", scope.name, COMPILER_BUILD_ID, report.semantic_dep_hash);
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
    stats: BTreeMap<String, BuildStats>,
}

impl BuildCoordinator {
    pub fn new(target_dir: &Path) -> BuildCoordinator {
        BuildCoordinator { target_dir: target_dir.to_path_buf(), resolve: ResolveOptions::default(), stats: BTreeMap::new() }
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

    fn input_fingerprint(pkg: &ResolvedPackage, deps: &BTreeMap<String, Kiface>) -> String {
        let mut h = HashBuf::new("ker.build.input/v1");
        h.str(COMPILER_BUILD_ID).str(&pkg.name).str(&pkg.digest).str(&pkg.manifest.edition);
        h.u64(deps.len() as u64);
        for (name, k) in deps {
            h.str(name).str(&digest_of(&k.encode()));
        }
        h.digest()
    }

    /// Compile `name` from `graph` if stale. `deps` must hold the `.kiface`
    /// of every transitive dependency.
    pub fn compile_package_if_stale(&mut self, graph: &DepGraph, name: &str, deps: &BTreeMap<String, Kiface>) -> PkgResult<PackageBuild> {
        let pkg = graph.packages.get(name).ok_or_else(|| PkgError::new("E_DEP_NOT_FOUND", format!("`{}` is not in the dependency graph", name)))?;
        let dir = pkg.dir.display().to_string();
        let fp = Self::input_fingerprint(pkg, deps);
        let prev = self.read_state(name).filter(|s| s.dir == dir);
        let intact = prev.as_ref().and_then(|s| self.outputs_intact(name, s));
        let (kiface_path, artifact_path) = (self.kiface_path(name), self.artifact_path(name));
        if let (Some(st), Some(k)) = (&prev, &intact) {
            if st.input_fingerprint == fp {
                self.stats.entry(name.to_string()).or_default().fresh += 1;
                return Ok(PackageBuild { name: name.to_string(), outcome: BuildOutcome::Fresh, kiface: k.clone(), kiface_path, artifact_path, hashes: None });
            }
        }
        self.stats.entry(name.to_string()).or_default().frontend_runs += 1;
        let (c, scope) = check_package(pkg, deps)?;
        let report = hash_package(&c, &scope);
        if let (Some(st), Some(k)) = (&prev, &intact) {
            if st.semantic_dep_hash == report.semantic_dep_hash {
                let new_state = BuildState { input_fingerprint: fp, ..st.clone() };
                write_atomic(&self.state_path(name), new_state.to_text().as_bytes())?;
                self.stats.entry(name.to_string()).or_default().warm += 1;
                return Ok(PackageBuild { name: name.to_string(), outcome: BuildOutcome::Warm, kiface: k.clone(), kiface_path, artifact_path, hashes: Some(report) });
            }
        }
        let artifact = artifact_text(&c, &scope, &report)?;
        let kiface = extract_with_report(&c, &scope, &pkg.manifest.edition, &report);
        let kbytes = kiface.encode();
        write_atomic(&artifact_path, artifact.as_bytes())?;
        write_atomic(&kiface_path, &kbytes)?;
        let state = BuildState {
            dir,
            input_fingerprint: fp,
            semantic_dep_hash: report.semantic_dep_hash.clone(),
            kiface_digest: digest_of(&kbytes),
            artifact_digest: digest_of(artifact.as_bytes()),
            builds: prev.map(|s| s.builds).unwrap_or(0) + 1,
        };
        write_atomic(&self.state_path(name), state.to_text().as_bytes())?;
        self.stats.entry(name.to_string()).or_default().rebuilds += 1;
        Ok(PackageBuild { name: name.to_string(), outcome: BuildOutcome::Rebuilt, kiface, kiface_path, artifact_path, hashes: Some(report) })
    }

    fn deps_ifaces(graph: &DepGraph, name: &str, built: &BTreeMap<String, Kiface>) -> BTreeMap<String, Kiface> {
        graph.transitive_deps(name).into_iter().filter_map(|d| built.get(&d).map(|k| (d, k.clone()))).collect()
    }

    /// Enforce the root's `ker.caps` against what each dependency's
    /// exported effect rows require.
    fn check_caps(graph: &DepGraph, built: &BTreeMap<String, Kiface>) -> PkgResult<()> {
        let root = &graph.packages[&graph.root];
        let caps_path = root.dir.join(CAPS_FILE);
        let caps = if caps_path.is_file() { CapsFile::load(&root.dir)? } else { CapsFile::default() };
        for name in graph.transitive_deps(&graph.root) {
            let (Some(k), Some(p)) = (built.get(&name), graph.packages.get(&name)) else { continue };
            let required = k.required_capabilities();
            if !required.is_empty() {
                caps.check_required(&name, &p.digest, &required)?;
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
        let graph = resolve_workspace(root_dir, &self.resolve)?;
        let root = &graph.packages[&graph.root];
        if root.dir.join(LOCK_FILE).is_file() {
            graph.verify_against_lock(&Lockfile::load(&root.dir)?)?;
        }
        let mut built: BTreeMap<String, Kiface> = BTreeMap::new();
        let mut builds = Vec::new();
        for name in &graph.order {
            if *name == graph.root {
                Self::check_caps(&graph, &built)?;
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
        let (c, _) = check_package(&wb.graph.packages[&wb.graph.root], &deps)?;
        let program = crate::lower::lower_program(&c).map_err(|d| PkgError::new("E_BUILD_LOWER_FAILED", format!("{} diagnostics", d.len())))?;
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
        let (c, scope) = check_package_with(&wb.graph.packages[&wb.graph.root], &deps, false)?;
        Ok((wb, c, scope))
    }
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
}

fn native_error(e: crate::native::NativeError) -> PkgError {
    PkgError::new("E_NATIVE_BUILD", format!("error[{}]: {}", e.code, e.message))
}

const OBJECT_STAMP_HEADER: &str = "ker-object-stamp v1";

impl BuildCoordinator {
    /// `<target>/<pkg>/native/<profile>/`.
    pub fn native_dir(&self, name: &str, profile: &str) -> PathBuf {
        self.pkg_dir(name).join("native").join(profile)
    }

    /// `<target>/<pkg>/native/<profile>/<pkg>.o`.
    pub fn object_path(&self, name: &str, profile: &str) -> PathBuf {
        self.native_dir(name, profile).join(format!("{}.o", name))
    }

    /// Native objects of `name` compiled by this coordinator.
    pub fn object_build_count(&self, name: &str) -> u32 {
        self.stats(name).object_builds
    }

    /// Compile `name`'s object for `profile` unless the current one was
    /// built from the same inputs (its stamp holds the package's input
    /// fingerprint).
    fn ensure_object(&mut self, graph: &DepGraph, name: &str, deps: &BTreeMap<String, Kiface>, opts: &NativeOptions, profile: &str) -> PkgResult<ObjectBuild> {
        let dir = self.native_dir(name, profile);
        let obj = self.object_path(name, profile);
        let man_path = dir.join(format!("{}.osyms", name));
        let stamp_path = dir.join(format!("{}.ostamp", name));
        let fp = self.read_state(name).map(|s| s.input_fingerprint).ok_or_else(|| PkgError::new("E_BUILD_STATE", format!("package `{}` has no build state", name)))?;
        let stamp = format!("{}\n{}\n", OBJECT_STAMP_HEADER, fp);
        if obj.is_file() && std::fs::read_to_string(&stamp_path).ok().as_deref() == Some(stamp.as_str()) {
            if let Some(manifest) = std::fs::read_to_string(&man_path).ok().and_then(|t| ObjectManifest::parse(&t)) {
                return Ok(ObjectBuild { name: name.to_string(), object_path: obj, manifest, compiled: false });
            }
        }
        let pkg = graph.packages.get(name).ok_or_else(|| PkgError::new("E_DEP_NOT_FOUND", format!("`{}` is not in the dependency graph", name)))?;
        let (c, scope) = check_package(pkg, deps)?;
        let roots = object_roots(&c, &scope);
        let program = crate::lower::lower_program_rooted(&c, false, false, &roots).map_err(|diags| {
            let msgs: Vec<String> = diags.iter().map(|d| d.render(&c.sources)).collect();
            PkgError::new("E_BUILD_LOWER_FAILED", format!("package `{}` failed to lower:\n{}", name, msgs.join("\n")))
        })?;
        let provide: BTreeSet<String> = roots.iter().map(|d| c.resolved.def(*d).qualified.clone()).collect();
        let report = compile_package_object(&program, name, &provide, opts, &obj).map_err(native_error)?;
        write_atomic(&man_path, report.manifest.to_text().as_bytes())?;
        write_atomic(&stamp_path, stamp.as_bytes())?;
        self.stats.entry(name.to_string()).or_default().object_builds += 1;
        Ok(ObjectBuild { name: name.to_string(), object_path: obj, manifest: report.manifest, compiled: true })
    }

    /// Build the workspace natively: every dependency compiles once into a
    /// C object (`<pkg>.o`, reused while its inputs are unchanged), and a
    /// binary root links its own translation unit against those objects
    /// and the cached `libkerrt.a` at `opts.output`. Dependencies are never
    /// recompiled for a client: generic code is specialized in the client
    /// from the `.kiface` templates, everything else is linked.
    pub fn build_native(&mut self, root_dir: &Path, opts: &NativeOptions) -> PkgResult<NativeWorkspaceBuild> {
        let wb = self.build_workspace(root_dir)?;
        let profile = object_profile(opts).map_err(native_error)?;
        let built: BTreeMap<String, Kiface> = wb.builds.iter().map(|b| (b.name.clone(), b.kiface.clone())).collect();
        let mut objects = Vec::new();
        for name in wb.graph.order.clone() {
            if name == wb.graph.root {
                continue;
            }
            let deps = Self::deps_ifaces(&wb.graph, &name, &built);
            objects.push(self.ensure_object(&wb.graph, &name, &deps, opts, &profile)?);
        }
        let root_name = wb.graph.root.clone();
        let root = &wb.graph.packages[&root_name];
        let deps = Self::deps_ifaces(&wb.graph, &root_name, &built);
        let binary = if root.dir.join("src/main.ker").is_file() {
            let (c, _) = check_package(root, &deps)?;
            let program = crate::lower::lower_program(&c).map_err(|diags| {
                let msgs: Vec<String> = diags.iter().map(|d| d.render(&c.sources)).collect();
                PkgError::new("E_BUILD_LOWER_FAILED", format!("package `{}` failed to lower:\n{}", root_name, msgs.join("\n")))
            })?;
            let dep_objs: Vec<(ObjectManifest, PathBuf)> = objects.iter().map(|o| (o.manifest.clone(), o.object_path.clone())).collect();
            let cache = self.native_dir(&root_name, &profile);
            Some(build_linked_binary(&program, opts, &dep_objs, &cache).map_err(native_error)?)
        } else {
            let o = self.ensure_object(&wb.graph, &root_name, &deps, opts, &profile)?;
            objects.push(o);
            None
        };
        Ok(NativeWorkspaceBuild { workspace: wb, profile, objects, binary })
    }
}
