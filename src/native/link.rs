//! v0.4 separate compilation: package objects and linked executables.
//!
//! A library package compiles once into a C object (`pkg_a.o`) plus an
//! object manifest (`pkg_a.osyms`) naming the functions the object defines
//! with external linkage. A client package's executable is one more C
//! translation unit, compiled against its dependencies' `.kiface` templates,
//! that declares those functions `extern` instead of compiling their bodies,
//! and is linked against the dependency objects and the cached
//! `libkerrt.a`.
//!
//! Only functions whose compiled code does not depend on the translation
//! unit's own numbering (descriptor ids, handler ids, global slots, closure
//! layouts) cross objects; see [`crate::c_emit_v2::linkable_syms`]. Generic
//! (and effect-polymorphic) definitions are specialized in the client from
//! the `.kiface` templates, so a client never needs to recompile a
//! dependency to call it. External names carry the package name and a
//! digest of the definition's qualified name, so two packages never
//! collide.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Command;

use super::{compiler_candidates, compiler_warnings, is_gcc, tco_errors, NativeError, NativeOptions};
use crate::core_ir::{FnKind, Program};
use crate::mir::Sym;

/// One function an object defines with external linkage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectSymbol {
    /// Qualified source definition (`pkg_a::scale`).
    pub origin: String,
    /// External C name (`kpkg_pkg_a__scale_1a2b3c4d`).
    pub cname: String,
    /// C prototype the object was compiled with (`int64_t(KtCtx *, int64_t)`).
    pub proto: String,
}

/// The functions a package object defines (`<pkg>.osyms`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ObjectManifest {
    pub pkg: String,
    /// Sorted by origin.
    pub symbols: Vec<ObjectSymbol>,
}

const MANIFEST_HEADER: &str = "ker-object-symbols v1";

impl ObjectManifest {
    pub fn to_text(&self) -> String {
        let mut s = format!("{}\npkg={}\n", MANIFEST_HEADER, self.pkg);
        for sym in &self.symbols {
            s.push_str(&format!("sym {}\t{}\t{}\n", sym.origin, sym.cname, sym.proto));
        }
        s
    }

    pub fn parse(text: &str) -> Option<ObjectManifest> {
        let mut lines = text.lines();
        if lines.next()? != MANIFEST_HEADER {
            return None;
        }
        let pkg = lines.next()?.strip_prefix("pkg=")?.to_string();
        let mut symbols = Vec::new();
        for l in lines {
            let rest = l.strip_prefix("sym ")?;
            let mut parts = rest.split('\t');
            let (origin, cname, proto) = (parts.next()?, parts.next()?, parts.next()?);
            if parts.next().is_some() || !cname.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                return None;
            }
            symbols.push(ObjectSymbol { origin: origin.to_string(), cname: cname.to_string(), proto: proto.to_string() });
        }
        Some(ObjectManifest { pkg, symbols })
    }
}

/// The external C name of `origin` in package `pkg`'s object.
pub fn link_cname(pkg: &str, origin: &str) -> String {
    let clean = |s: &str| -> String { s.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect() };
    let digest = crate::sha256::sha256_hex(origin.as_bytes());
    let short = origin.rsplit("::").next().unwrap_or(origin);
    format!("kpkg_{}__{}_{}", clean(pkg), clean(short), &digest[..12])
}

/// Origins of `program` that name exactly one top-level function instance,
/// with that instance's MIR symbol.
pub fn origin_syms(program: &Program, fn_syms: &[Option<Sym>]) -> BTreeMap<String, Sym> {
    let mut count: BTreeMap<&str, usize> = BTreeMap::new();
    for f in &program.functions {
        if let Some(o) = &f.origin {
            *count.entry(o.as_str()).or_default() += 1;
        }
    }
    let mut out = BTreeMap::new();
    for f in &program.functions {
        let Some(o) = &f.origin else { continue };
        if f.kind != FnKind::Def || count.get(o.as_str()) != Some(&1) {
            continue;
        }
        if let Some(Some(s)) = fn_syms.get(f.id.index()) {
            out.insert(o.clone(), s.clone());
        }
    }
    out
}

/// What [`compile_package_object`] produced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectReport {
    pub manifest: ObjectManifest,
    pub object_path: PathBuf,
    pub c_bytes: usize,
    pub compile_ms: u128,
}

/// What [`build_linked_binary`] produced.
#[derive(Clone, Debug, PartialEq)]
pub struct LinkedReport {
    pub binary_path: PathBuf,
    /// Origins whose code came from a dependency object.
    pub imported: Vec<String>,
    /// The client object was reused from the cache: only the link ran.
    pub client_object_reused: bool,
    /// Digest of the client translation unit.
    pub client_c_digest: String,
    pub compile_ms: u128,
    pub warnings: Vec<String>,
}

struct Toolchain {
    argv: Vec<String>,
    rt_opts: crate::native_rt::RtBuildOpts,
    rt: crate::native_rt::RtArtifact,
    gcc: bool,
}

fn toolchain(opts: &NativeOptions) -> Result<Toolchain, NativeError> {
    if opts.opt_level > 3 {
        return Err(NativeError::new("E_CC_FAILED", "optimization level must be 0–3"));
    }
    let candidates = compiler_candidates(opts);
    let mut rt_opts = crate::native_rt::RtBuildOpts { cc: candidates[0].clone(), opt_level: opts.opt_level, sanitize: opts.sanitize, pic: false };
    let mut rt = crate::native_rt::ensure_libkerrt(&rt_opts);
    for cand in candidates.iter().skip(1) {
        if rt.is_ok() {
            break;
        }
        rt_opts.cc = cand.clone();
        rt = crate::native_rt::ensure_libkerrt(&rt_opts);
    }
    let rt = rt.map_err(|e| NativeError::new(if e.contains("No such file") || e.contains("not found") { "E_CC_NOT_FOUND" } else { "E_CC_FAILED" }, format!("building libkerrt.a: {e}")))?;
    let argv = rt_opts.cc.clone();
    let version = Command::new(&argv[0]).args(&argv[1..]).arg("--version").output().ok().and_then(|v| String::from_utf8(v.stdout).ok()).unwrap_or_default();
    Ok(Toolchain { gcc: is_gcc(&version), argv, rt_opts, rt })
}

/// A digest of everything besides the C text that shapes an object. The
/// lowering profile (`--release`, `--contracts`) shapes the C text itself;
/// the package build keeps objects of each lowering profile in their own
/// directory as well (`crate::pkg::kiface::LoweringProfile`).
fn profile_key(opts: &NativeOptions, tc: &Toolchain) -> String {
    let text = format!("{:?}|{}|{}|{}|{:?}|{}|{}", tc.argv, opts.opt_level, opts.sanitize, opts.reuse, opts.extra_cflags, tc.rt.key, crate::pkg::compiler_build_id());
    crate::sha256::sha256_hex(text.as_bytes())[..16].to_string()
}

fn io(e: std::io::Error) -> NativeError {
    NativeError::new("E_IO", e.to_string())
}

/// Compile C text to an object file at `obj` (written atomically).
fn compile_object(tc: &Toolchain, opts: &NativeOptions, c: &str, obj: &Path) -> Result<(u128, Vec<String>), NativeError> {
    let dir = obj.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(dir).map_err(io)?;
    // Unique per process and call: concurrent builds (and threads) sharing
    // a target directory never write the same temporary file.
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let nonce = format!("{}-{}", COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed), nanos);
    let stem = obj.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "unit".into());
    let c_path = dir.join(format!(".{}-{}-{}.c", stem, std::process::id(), nonce));
    let tmp_obj = dir.join(format!(".{}-{}-{}.o", stem, std::process::id(), nonce));
    std::fs::write(&c_path, c).map_err(io)?;
    let mut flags: Vec<OsString> = ["-std=c11", "-x", "c", "-fstrict-aliasing"].iter().map(Into::into).collect();
    flags.push(format!("-O{}", opts.opt_level).into());
    if opts.sanitize {
        flags.extend(["-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-g", "-fno-sanitize-recover=all"].iter().map(Into::into));
    }
    flags.extend(opts.extra_cflags.iter().map(Into::into));
    flags.push("-Wno-tautological-compare".into());
    if tc.gcc {
        flags.push("-fno-var-tracking-assignments".into());
    }
    flags.push("-I".into());
    flags.push(tc.rt.include_dir.clone().into());
    flags.push("-c".into());
    flags.push(c_path.clone().into());
    flags.push("-o".into());
    flags.push(tmp_obj.clone().into());
    let start = std::time::Instant::now();
    let result = Command::new(&tc.argv[0]).args(&tc.argv[1..]).args(&flags).output();
    let _ = std::fs::remove_file(&c_path);
    let cc = tc.argv.join(" ");
    let result = result.map_err(|e| NativeError::new(if e.kind() == std::io::ErrorKind::NotFound { "E_CC_NOT_FOUND" } else { "E_CC_FAILED" }, format!("{cc}: {e}")))?;
    let ms = start.elapsed().as_millis();
    let stderr = String::from_utf8_lossy(&result.stderr).to_string();
    if !result.status.success() {
        let _ = std::fs::remove_file(&tmp_obj);
        return Err(NativeError::new("E_CC_FAILED", format!("{cc}: {}\n{stderr}", result.status)));
    }
    std::fs::rename(&tmp_obj, obj).map_err(io)?;
    Ok((ms, compiler_warnings(&stderr)))
}

/// Core IR → LIR, with the MIR symbol of each core function.
fn lower(program: &Program, opts: &NativeOptions) -> Result<(crate::lir::Lir, crate::lower_mir::LoweredProgram), NativeError> {
    crate::core_ir::verify(program).map_err(|e| NativeError::new("E_INTERNAL_IR", e.join("; ")))?;
    let lowered = crate::lower_mir::lower_core_to_mir_full(program, opts)?;
    let lir = crate::lower_lir::lower_mir_to_lir(&lowered.mir).map_err(|e| super::fbip_error(program, &e).unwrap_or_else(|| super::lir_errors("lowering", e)))?;
    if let Some(e) = tco_errors(program, &lir).into_iter().next() {
        return Err(e);
    }
    Ok((lir, lowered))
}

/// Compile package `pkg`'s object: `program` is the package lowered with
/// its non-generic functions rooted ([`crate::lower::lower_program_rooted`]);
/// `provide` are the qualified definitions the object may export.
pub fn compile_package_object(program: &Program, pkg: &str, provide: &BTreeSet<String>, opts: &NativeOptions, obj: &Path) -> Result<ObjectReport, NativeError> {
    let tc = toolchain(opts)?;
    let (lir, lowered) = lower(program, opts)?;
    let origins = origin_syms(program, &lowered.fn_syms);
    let mut config = crate::c_emit_v2::EmitConfig::new(crate::c_emit_v2::EmitMode::Library);
    config.stats = opts.stats;
    config.reuse = opts.reuse;
    let mut by_sym: BTreeMap<Sym, String> = BTreeMap::new();
    for origin in provide {
        if let Some(s) = origins.get(origin) {
            config.link_export.insert(s.clone(), link_cname(pkg, origin));
            by_sym.insert(s.clone(), origin.clone());
        }
    }
    let (c, report) = crate::c_emit_v2::emit_c11_linked(&lir, &[], &config).map_err(|e| super::lir_errors("C emission", e))?;
    let (compile_ms, _) = compile_object(&tc, opts, &c, obj)?;
    let mut symbols: Vec<ObjectSymbol> = report
        .provided
        .iter()
        .filter_map(|(s, cname, proto)| by_sym.get(s).map(|o| ObjectSymbol { origin: o.clone(), cname: cname.clone(), proto: proto.clone() }))
        .collect();
    symbols.sort_by(|a, b| a.origin.cmp(&b.origin));
    Ok(ObjectReport { manifest: ObjectManifest { pkg: pkg.to_string(), symbols }, object_path: obj.to_path_buf(), c_bytes: c.len(), compile_ms })
}

/// The profile directory name under which objects built with `opts` live
/// (objects built for another profile, e.g. without `--asan`, are kept apart).
pub fn object_profile(opts: &NativeOptions) -> Result<String, NativeError> {
    let tc = toolchain(opts)?;
    Ok(profile_key(opts, &tc))
}

/// Build the executable of `program` (a package with `main`), linking the
/// functions listed in `deps` from their objects. The client's own object
/// is cached in `cache_dir` by the digest of its C text and profile, so an
/// unchanged client (e.g. after a dependency's private body edit) only
/// relinks.
pub fn build_linked_binary(program: &Program, opts: &NativeOptions, deps: &[(ObjectManifest, PathBuf)], cache_dir: &Path) -> Result<LinkedReport, NativeError> {
    let tc = toolchain(opts)?;
    let (lir, lowered) = lower(program, opts)?;
    let Some(entry) = lowered.entry.clone() else {
        return Err(NativeError::new("E_NATIVE_UNSUPPORTED", "the program has no `main` function to build"));
    };
    let origins = origin_syms(program, &lowered.fn_syms);
    let mut config = crate::c_emit_v2::EmitConfig::new(crate::c_emit_v2::EmitMode::Exe { entry });
    config.stats = opts.stats;
    config.reuse = opts.reuse;
    let mut by_sym: BTreeMap<Sym, String> = BTreeMap::new();
    for (m, _) in deps {
        for s in &m.symbols {
            if let Some(sym) = origins.get(&s.origin) {
                config.link_import.insert(sym.clone(), (s.cname.clone(), s.proto.clone()));
                by_sym.insert(sym.clone(), s.origin.clone());
            }
        }
    }
    let (c, report) = crate::c_emit_v2::emit_c11_linked(&lir, &[], &config).map_err(|e| super::lir_errors("C emission", e))?;
    let digest = crate::sha256::sha256_hex(format!("{}\n{}", profile_key(opts, &tc), c).as_bytes());
    let client_obj = cache_dir.join(format!("client-{}.o", &digest[..24]));
    let mut compile_ms = 0;
    let mut warnings = Vec::new();
    // A12/F-M1: a cached client object is reused only while its bytes still
    // have the SHA-256 recorded next to it when it was compiled.
    let sidecar = cache_dir.join(format!("client-{}.o.sha256", &digest[..24]));
    let obj_digest = |p: &Path| std::fs::read(p).ok().map(|b| crate::sha256::sha256_hex(&b));
    let reused = match (obj_digest(&client_obj), std::fs::read_to_string(&sidecar)) {
        (Some(have), Ok(want)) => have == want.trim(),
        _ => false,
    };
    if !reused {
        let (ms, w) = compile_object(&tc, opts, &c, &client_obj)?;
        compile_ms = ms;
        warnings = w;
        let have = obj_digest(&client_obj).ok_or_else(|| NativeError::new("E_IO", format!("cannot read {}", client_obj.display())))?;
        crate::pkg::write_atomic(&sidecar, format!("{}\n", have).as_bytes()).map_err(|e| NativeError::new("E_IO", e.message))?;
    }
    let output = std::path::absolute(&opts.output).map_err(io)?;
    if let Some(parent) = output.parent() {
        std::fs::create_dir_all(parent).map_err(io)?;
    }
    let mut flags: Vec<OsString> = Vec::new();
    if opts.sanitize {
        flags.extend(["-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-g"].iter().map(Into::into));
    }
    flags.push(client_obj.clone().into());
    let mut used: BTreeSet<&PathBuf> = BTreeSet::new();
    for (m, obj) in deps {
        if report.imported.iter().any(|(s, _)| by_sym.get(s).is_some_and(|o| m.symbols.iter().any(|x| &x.origin == o))) && used.insert(obj) {
            flags.push(obj.clone().into());
        }
    }
    flags.push(tc.rt.archive_path.clone().into());
    // Fable rc3 High: the linker writes a private sibling that is renamed
    // onto `output` only once it is complete. Concurrent warm builds sharing
    // `target/bin/<name>` then never see `ld: open() failed` or a missing
    // executable: each publishes a whole file atomically.
    let link_tmp = super::link_tmp_path(&output);
    flags.push("-o".into());
    flags.push(link_tmp.clone().into());
    flags.extend(crate::native_rt::link_args(&tc.rt_opts).into_iter().map(Into::into));
    flags.push("-lm".into());
    let start = std::time::Instant::now();
    let cc = tc.argv.join(" ");
    let result = Command::new(&tc.argv[0]).args(&tc.argv[1..]).args(&flags).output().map_err(|e| {
        let _ = std::fs::remove_file(&link_tmp);
        NativeError::new("E_CC_FAILED", format!("{cc}: {e}"))
    })?;
    compile_ms += start.elapsed().as_millis();
    if !result.status.success() {
        let _ = std::fs::remove_file(&link_tmp);
        return Err(NativeError::new("E_CC_FAILED", format!("{cc} (link): {}\n{}", result.status, String::from_utf8_lossy(&result.stderr))));
    }
    super::publish_linked(&link_tmp, &output)?;
    let mut imported: Vec<String> = report.imported.iter().filter_map(|(s, _)| by_sym.get(s).cloned()).collect();
    imported.sort();
    Ok(LinkedReport { binary_path: output, imported, client_object_reused: reused, client_c_digest: digest, compile_ms, warnings })
}
