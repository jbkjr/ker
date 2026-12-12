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
    /// `[native]` C objects linked in (v0.6), in link order.
    pub native_objects: Vec<PathBuf>,
    /// `[native]` libraries linked as `-l<name>`, in link order.
    pub native_libs: Vec<String>,
    /// `[native.macos]` frameworks linked as `-framework <Name>`, in link order.
    pub native_frameworks: Vec<String>,
}

// ===========================================================================
// `[native]` C packaging (v0.6)
// ===========================================================================

/// Compiler and linker inputs from `pkg-config`, restricted to the four
/// flag kinds that only add search paths, libraries and macro definitions.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PkgConfigFlags {
    /// `-I<abs dir>`.
    pub include_dirs: Vec<PathBuf>,
    /// `-D<NAME>` or `-D<NAME>=<value>`.
    pub defines: Vec<String>,
    /// `-L<abs dir>`.
    pub lib_dirs: Vec<PathBuf>,
    /// `-l<name>`.
    pub libs: Vec<String>,
}

impl PkgConfigFlags {
    pub fn is_empty(&self) -> bool {
        self.include_dirs.is_empty() && self.defines.is_empty() && self.lib_dirs.is_empty() && self.libs.is_empty()
    }

    /// A stable text form (for cache keys).
    pub fn key_text(&self) -> String {
        let dirs = |v: &[PathBuf]| v.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join("\u{1f}");
        format!("I={}\u{1e}D={}\u{1e}L={}\u{1e}l={}", dirs(&self.include_dirs), self.defines.join("\u{1f}"), dirs(&self.lib_dirs), self.libs.join("\u{1f}"))
    }

    fn merge(&mut self, other: PkgConfigFlags) {
        fn add<T: PartialEq>(into: &mut Vec<T>, from: Vec<T>) {
            for x in from {
                if !into.contains(&x) {
                    into.push(x);
                }
            }
        }
        add(&mut self.include_dirs, other.include_dirs);
        add(&mut self.defines, other.defines);
        add(&mut self.lib_dirs, other.lib_dirs);
        add(&mut self.libs, other.libs);
    }
}

fn safe_flag_path(p: &str) -> bool {
    p.starts_with('/') && p.len() > 1 && p.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '+' | '-' | '/' | '@' | ','))
}

fn safe_define(d: &str) -> bool {
    let (name, value) = d.split_once('=').unwrap_or((d, ""));
    let mut cs = name.chars();
    matches!(cs.next(), Some(c) if c.is_ascii_alphabetic() || c == '_')
        && cs.all(|c| c.is_ascii_alphanumeric() || c == '_')
        && value.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '+' | '-'))
}

/// Parse `pkg-config --cflags --libs` output, accepting only `-I<abs
/// dir>`, `-L<abs dir>`, `-l<name>` and `-D<NAME>[=<value>]` tokens. Any
/// other token (`-Wl,...`, `-fplugin=...`, `-pthread`, `-framework`,
/// `@file`, a bare word, a quote or backslash escape) is
/// `E_NATIVE_PKG_CONFIG_FLAG`: pkg-config metadata can never smuggle
/// arbitrary compiler or linker flags into a build.
pub fn parse_pkg_config_output(name: &str, text: &str) -> Result<PkgConfigFlags, NativeError> {
    let bad = |tok: &str, why: &str| NativeError::new("E_NATIVE_PKG_CONFIG_FLAG", format!("pkg-config `{name}` emitted `{tok}`: {why}; only -I, -L, -l and -D are accepted"));
    let mut out = PkgConfigFlags::default();
    for tok in text.split_ascii_whitespace() {
        if tok.contains(['\\', '"', '\'', '`', '$', ';', '|', '&', '<', '>', '*', '?']) {
            return Err(bad(tok, "shell metacharacters or escapes"));
        }
        let (flag, rest) = tok.split_at(tok.len().min(2));
        match flag {
            "-I" if safe_flag_path(rest) => out.include_dirs.push(PathBuf::from(rest)),
            "-L" if safe_flag_path(rest) => out.lib_dirs.push(PathBuf::from(rest)),
            "-l" if crate::pkg::manifest::valid_native_lib_name(rest) => out.libs.push(rest.to_string()),
            "-D" if safe_define(rest) => out.defines.push(rest.to_string()),
            "-I" | "-L" => return Err(bad(tok, "the directory must be an absolute plain path")),
            "-l" => return Err(bad(tok, "not a plain library name")),
            "-D" => return Err(bad(tok, "not a plain macro definition")),
            _ => return Err(bad(tok, "not an allowed flag")),
        }
    }
    let mut dedup = PkgConfigFlags::default();
    dedup.merge(out);
    Ok(dedup)
}

/// Fixed safe directories searched by the built-in `.pc` fallback when the
/// `pkg-config` binary is absent on the host (e.g. macOS without Homebrew
/// pkg-config installed).
fn safe_pc_search_dirs(name: &str) -> Vec<PathBuf> {
    vec![
        PathBuf::from(format!("/opt/homebrew/opt/{name}/lib/pkgconfig")),
        PathBuf::from("/opt/homebrew/lib/pkgconfig"),
        PathBuf::from(format!("/usr/local/opt/{name}/lib/pkgconfig")),
        PathBuf::from("/usr/local/lib/pkgconfig"),
        PathBuf::from("/usr/lib/pkgconfig"),
        PathBuf::from("/usr/lib/aarch64-linux-gnu/pkgconfig"),
        PathBuf::from("/usr/lib/x86_64-linux-gnu/pkgconfig"),
    ]
}

fn normalize_abs_path_str(p: &str) -> String {
    if !p.starts_with('/') {
        return p.to_string();
    }
    let mut stack: Vec<&str> = Vec::new();
    for seg in p.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                stack.pop();
            }
            other => stack.push(other),
        }
    }
    if stack.is_empty() {
        "/".to_string()
    } else {
        format!("/{}", stack.join("/"))
    }
}

/// Safely expand `${var}` placeholders in a `.pc` value without running a
/// shell. Bounded iterations prevent cyclic variable definitions.
fn expand_pc_vars(raw: &str, vars: &BTreeMap<String, String>) -> String {
    let mut cur = raw.to_string();
    for _ in 0..16 {
        let mut next = String::with_capacity(cur.len());
        let bytes = cur.as_bytes();
        let mut i = 0;
        let mut changed = false;
        while i < bytes.len() {
            if bytes[i] == b'$' && i + 1 < bytes.len() {
                if bytes[i + 1] == b'$' {
                    next.push('$');
                    i += 2;
                    continue;
                }
                if bytes[i + 1] == b'{' {
                    if let Some(rel_end) = cur[i + 2..].find('}') {
                        let key = &cur[i + 2..i + 2 + rel_end];
                        if let Some(val) = vars.get(key) {
                            next.push_str(val);
                            i = i + 2 + rel_end + 1;
                            changed = true;
                            continue;
                        }
                    }
                }
            }
            let ch = cur[i..].chars().next().unwrap();
            next.push(ch);
            i += ch.len_utf8();
        }
        cur = next;
        if !changed {
            break;
        }
    }
    cur
}

fn normalize_flag_tokens(text: &str) -> String {
    let mut out = Vec::new();
    for tok in text.split_ascii_whitespace() {
        if let Some(p) = tok.strip_prefix("-I") {
            if p.starts_with('/') && !p.contains(['\\', '"', '\'', '`', '$', ';', '|', '&', '<', '>', '*', '?']) {
                out.push(format!("-I{}", normalize_abs_path_str(p)));
                continue;
            }
        } else if let Some(p) = tok.strip_prefix("-L") {
            if p.starts_with('/') && !p.contains(['\\', '"', '\'', '`', '$', ';', '|', '&', '<', '>', '*', '?']) {
                out.push(format!("-L{}", normalize_abs_path_str(p)));
                continue;
            }
        }
        out.push(tok.to_string());
    }
    out.join(" ")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PcCmpOp {
    Eq,
    Ge,
    Le,
    Gt,
    Lt,
}

impl PcCmpOp {
    fn as_str(self) -> &'static str {
        match self {
            PcCmpOp::Eq => "=",
            PcCmpOp::Ge => ">=",
            PcCmpOp::Le => "<=",
            PcCmpOp::Gt => ">",
            PcCmpOp::Lt => "<",
        }
    }

    fn matches(self, ord: std::cmp::Ordering) -> bool {
        use std::cmp::Ordering::*;
        match self {
            PcCmpOp::Eq => ord == Equal,
            PcCmpOp::Ge => ord != Less,
            PcCmpOp::Le => ord != Greater,
            PcCmpOp::Gt => ord == Greater,
            PcCmpOp::Lt => ord == Less,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PcReq {
    name: String,
    constraint: Option<(PcCmpOp, String)>,
}

fn parse_pc_op(op: &str) -> Result<PcCmpOp, NativeError> {
    match op {
        "=" => Ok(PcCmpOp::Eq),
        ">=" => Ok(PcCmpOp::Ge),
        "<=" => Ok(PcCmpOp::Le),
        ">" => Ok(PcCmpOp::Gt),
        "<" => Ok(PcCmpOp::Lt),
        _ => Err(NativeError::new(
            "E_NATIVE_PKG_CONFIG",
            format!("unsupported pkg-config version operator `{op}` (expected =, >=, <=, >, or <)"),
        )),
    }
}

/// Compare two `.pc` version strings using dotted numeric comparison when both
/// are pure dotted decimals (so `2.0 == 2.0.0`, `2.10 > 2.2`, `2.0.1 > 2.0`)
/// and Debian-style `vercmp` otherwise (supporting epochs, `~` pre-releases,
/// letters, and arbitrary-length numeric runs).
fn compare_pc_versions(a: &str, b: &str) -> std::cmp::Ordering {
    use std::cmp::Ordering;

    fn split_dotted_nums(s: &str) -> Option<Vec<&str>> {
        if s.is_empty() {
            return None;
        }
        let mut parts = Vec::new();
        for seg in s.split('.') {
            if seg.is_empty() || !seg.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            parts.push(seg);
        }
        Some(parts)
    }

    fn cmp_digit_run(x: &str, y: &str) -> Ordering {
        let xt = x.trim_start_matches('0');
        let yt = y.trim_start_matches('0');
        xt.len().cmp(&yt.len()).then_with(|| xt.cmp(yt))
    }

    if let (Some(ap), Some(bp)) = (split_dotted_nums(a), split_dotted_nums(b)) {
        let n = ap.len().max(bp.len());
        for i in 0..n {
            let xa = ap.get(i).copied().unwrap_or("0");
            let xb = bp.get(i).copied().unwrap_or("0");
            let ord = cmp_digit_run(xa, xb);
            if ord != Ordering::Equal {
                return ord;
            }
        }
        return Ordering::Equal;
    }

    fn split_epoch(s: &str) -> (&str, &str) {
        if let Some((ep, rest)) = s.split_once(':') {
            if !ep.is_empty() && ep.bytes().all(|b| b.is_ascii_digit()) {
                return (ep, rest);
            }
        }
        ("0", s)
    }

    fn non_digit_rank(ch: Option<u8>) -> i32 {
        match ch {
            Some(b'~') => -1,
            None => 0,
            Some(c) if c.is_ascii_alphabetic() => c as i32,
            Some(c) => (c as i32) + 256,
        }
    }

    let (ae, ar) = split_epoch(a);
    let (be, br) = split_epoch(b);
    let ep_ord = cmp_digit_run(ae, be);
    if ep_ord != Ordering::Equal {
        return ep_ord;
    }

    let ab = ar.as_bytes();
    let bb = br.as_bytes();
    let (mut i, mut j) = (0usize, 0usize);
    while i < ab.len() || j < bb.len() {
        while (i < ab.len() && !ab[i].is_ascii_digit()) || (j < bb.len() && !bb[j].is_ascii_digit()) {
            let ca = if i < ab.len() && !ab[i].is_ascii_digit() { Some(ab[i]) } else { None };
            let cb = if j < bb.len() && !bb[j].is_ascii_digit() { Some(bb[j]) } else { None };
            let ord = non_digit_rank(ca).cmp(&non_digit_rank(cb));
            if ord != Ordering::Equal {
                return ord;
            }
            if ca.is_some() {
                i += 1;
            }
            if cb.is_some() {
                j += 1;
            }
        }
        let i0 = i;
        while i < ab.len() && ab[i].is_ascii_digit() {
            i += 1;
        }
        let j0 = j;
        while j < bb.len() && bb[j].is_ascii_digit() {
            j += 1;
        }
        let ord = cmp_digit_run(&ar[i0..i], &br[j0..j]);
        if ord != Ordering::Equal {
            return ord;
        }
    }
    Ordering::Equal
}

/// Parse a `.pc` `Requires:` or `Requires.private:` list, preserving optional
/// version predicates (`=`, `>=`, `<=`, `>`, `<`) and rejecting unsupported or
/// malformed operators.
fn parse_pc_requires(owner: &str, field: &str, val: &str) -> Result<Vec<PcReq>, NativeError> {
    enum Tok<'a> {
        Word(&'a str),
        Op(&'a str),
    }
    let bytes = val.as_bytes();
    let mut toks: Vec<Tok<'_>> = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() || b == b',' {
            i += 1;
            continue;
        }
        if matches!(b, b'=' | b'<' | b'>' | b'!') {
            let start = i;
            while i < bytes.len() && matches!(bytes[i], b'=' | b'<' | b'>' | b'!') {
                i += 1;
            }
            toks.push(Tok::Op(&val[start..i]));
        } else {
            let start = i;
            while i < bytes.len()
                && !bytes[i].is_ascii_whitespace()
                && bytes[i] != b','
                && !matches!(bytes[i], b'=' | b'<' | b'>' | b'!')
            {
                i += 1;
            }
            toks.push(Tok::Word(&val[start..i]));
        }
    }

    let mut out = Vec::new();
    let mut idx = 0usize;
    while idx < toks.len() {
        let name = match toks[idx] {
            Tok::Word(w) => w,
            Tok::Op(op) => {
                return Err(NativeError::new(
                    "E_NATIVE_PKG_CONFIG",
                    format!("pkg-config `{owner}` {field}: unexpected version operator `{op}` without package name"),
                ));
            }
        };
        idx += 1;
        let constraint = if let Some(Tok::Op(op_str)) = toks.get(idx) {
            let op = parse_pc_op(op_str)?;
            idx += 1;
            match toks.get(idx) {
                Some(Tok::Word(ver)) if !ver.is_empty() => {
                    idx += 1;
                    Some((op, (*ver).to_string()))
                }
                _ => {
                    return Err(NativeError::new(
                        "E_NATIVE_PKG_CONFIG",
                        format!("pkg-config `{owner}` {field}: missing version after `{name} {op_str}`"),
                    ));
                }
            }
        } else {
            None
        };
        out.push(PcReq {
            name: name.to_string(),
            constraint,
        });
    }
    Ok(out)
}

fn find_pc_file(name: &str, extra_dir: Option<&Path>, dirs: &[PathBuf]) -> Option<PathBuf> {
    let fname = format!("{name}.pc");
    if let Some(d) = extra_dir {
        let p = d.join(&fname);
        if p.is_file() {
            return Some(p);
        }
    }
    for d in dirs {
        let p = d.join(&fname);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

struct ParsedPc {
    version: Option<String>,
    parent_dir: Option<PathBuf>,
    flags: PkgConfigFlags,
    requires: Vec<PcReq>,
    requires_private: Vec<PcReq>,
}

fn load_and_parse_pc(
    name: &str,
    extra_dir: Option<&Path>,
    dirs: &[PathBuf],
) -> Result<ParsedPc, NativeError> {
    if !crate::pkg::manifest::valid_native_lib_name(name) {
        return Err(NativeError::new("E_NATIVE_INVALID_LIB", format!("`{name}` is not a plain pkg-config package name")));
    }
    let Some(pc_path) = find_pc_file(name, extra_dir, dirs) else {
        return Err(NativeError::new("E_NATIVE_PKG_CONFIG", format!("pkg-config file `{name}.pc` not found in safe system/Homebrew directories")));
    };
    let meta = std::fs::metadata(&pc_path).map_err(|e| NativeError::new("E_NATIVE_PKG_CONFIG", format!("cannot read `{}`: {e}", pc_path.display())))?;
    if meta.len() > 256 * 1024 {
        return Err(NativeError::new("E_NATIVE_PKG_CONFIG", format!("pkg-config file `{}` exceeds 256 KiB limit", pc_path.display())));
    }
    let text = std::fs::read_to_string(&pc_path).map_err(|e| NativeError::new("E_NATIVE_PKG_CONFIG", format!("cannot read `{}`: {e}", pc_path.display())))?;
    let parent_canon = pc_path.parent().and_then(|p| p.canonicalize().ok()).or_else(|| pc_path.parent().map(Path::to_path_buf));
    let mut vars: BTreeMap<String, String> = BTreeMap::new();
    if let Some(ref p) = parent_canon {
        vars.insert("pcfiledir".to_string(), p.display().to_string());
    }
    let mut version: Option<String> = None;
    let mut cflags_parts: Vec<String> = Vec::new();
    let mut libs_parts: Vec<String> = Vec::new();
    let mut requires: Vec<PcReq> = Vec::new();
    let mut requires_private: Vec<PcReq> = Vec::new();
    for raw_line in text.lines() {
        let line = match raw_line.find('#') {
            Some(pos) => &raw_line[..pos],
            None => raw_line,
        }
        .trim();
        if line.is_empty() {
            continue;
        }
        let eq_pos = line.find('=');
        let col_pos = line.find(':');
        let is_var = match (eq_pos, col_pos) {
            (Some(e), Some(c)) => e < c,
            (Some(_), None) => true,
            _ => false,
        };
        if is_var {
            let e = eq_pos.unwrap();
            let k = line[..e].trim();
            let v = line[e + 1..].trim();
            if !k.is_empty() && k.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                let expanded = expand_pc_vars(v, &vars);
                vars.insert(k.to_string(), expanded);
            }
        } else if let Some(c) = col_pos {
            let k = line[..c].trim();
            let v = expand_pc_vars(line[c + 1..].trim(), &vars);
            if k.eq_ignore_ascii_case("Version") {
                if !v.is_empty() {
                    version = Some(v);
                }
            } else if k.eq_ignore_ascii_case("Cflags") {
                if !v.is_empty() {
                    cflags_parts.push(v);
                }
            } else if k.eq_ignore_ascii_case("Libs") {
                if !v.is_empty() {
                    libs_parts.push(v);
                }
            } else if k.eq_ignore_ascii_case("Requires") {
                requires.extend(parse_pc_requires(name, "Requires", &v)?);
            } else if k.eq_ignore_ascii_case("Requires.private") {
                requires_private.extend(parse_pc_requires(name, "Requires.private", &v)?);
            }
        }
    }
    let combined = normalize_flag_tokens(&format!("{} {}", cflags_parts.join(" "), libs_parts.join(" ")));
    let flags = parse_pkg_config_output(name, &combined)?;
    Ok(ParsedPc {
        version,
        parent_dir: parent_canon,
        flags,
        requires,
        requires_private,
    })
}

fn merge_cflags_only(dst: &mut PkgConfigFlags, src: &PkgConfigFlags) {
    for p in &src.include_dirs {
        if !dst.include_dirs.contains(p) {
            dst.include_dirs.push(p.clone());
        }
    }
    for d in &src.defines {
        if !dst.defines.contains(d) {
            dst.defines.push(d.clone());
        }
    }
}

fn check_pc_constraint(
    owner: &str,
    req: &PcReq,
    actual_version: Option<&str>,
) -> Result<(), NativeError> {
    let Some((op, ref wanted)) = req.constraint else {
        return Ok(());
    };
    let Some(actual) = actual_version else {
        return Err(NativeError::new(
            "E_NATIVE_PKG_CONFIG",
            format!("pkg-config `{owner}` requires `{} {} {}`, but `{}.pc` has no Version field", req.name, op.as_str(), wanted, req.name),
        ));
    };
    let ord = compare_pc_versions(actual, wanted);
    if !op.matches(ord) {
        return Err(NativeError::new(
            "E_NATIVE_PKG_CONFIG",
            format!("pkg-config `{owner}` requires `{} {} {}`, but found version `{actual}`", req.name, op.as_str(), wanted),
        ));
    }
    Ok(())
}

struct PcResolveState {
    parsed: BTreeMap<String, ParsedPc>,
    visited_full: BTreeSet<String>,
    visited_cflags: BTreeSet<String>,
    in_stack: BTreeSet<String>,
}

fn resolve_pc_recursive(
    name: &str,
    include_libs: bool,
    extra_dir: Option<&Path>,
    dirs: &[PathBuf],
    state: &mut PcResolveState,
    depth: usize,
) -> Result<PkgConfigFlags, NativeError> {
    if !crate::pkg::manifest::valid_native_lib_name(name) {
        return Err(NativeError::new("E_NATIVE_INVALID_LIB", format!("`{name}` is not a plain pkg-config package name")));
    }
    if depth > 16 {
        return Err(NativeError::new("E_NATIVE_PKG_CONFIG", format!("pkg-config `{name}` exceeded maximum Requires recursion depth")));
    }
    if !state.parsed.contains_key(name) {
        let p = load_and_parse_pc(name, extra_dir, dirs)?;
        state.parsed.insert(name.to_string(), p);
    }
    let already = if include_libs {
        !state.visited_full.insert(name.to_string())
    } else {
        state.visited_full.contains(name) || !state.visited_cflags.insert(name.to_string())
    };
    if already || !state.in_stack.insert(name.to_string()) {
        return Ok(PkgConfigFlags::default());
    }

    let (own_flags, parent_dir, requires, requires_private) = {
        let p = state.parsed.get(name).unwrap();
        (p.flags.clone(), p.parent_dir.clone(), p.requires.clone(), p.requires_private.clone())
    };

    let mut out = PkgConfigFlags::default();
    if include_libs {
        out.merge(own_flags);
    } else {
        merge_cflags_only(&mut out, &own_flags);
    }

    for req in &requires {
        let sub = resolve_pc_recursive(&req.name, include_libs, parent_dir.as_deref(), dirs, state, depth + 1)?;
        let actual_ver = state.parsed.get(&req.name).and_then(|p| p.version.as_deref());
        check_pc_constraint(name, req, actual_ver)?;
        if include_libs {
            out.merge(sub);
        } else {
            merge_cflags_only(&mut out, &sub);
        }
    }
    for req in &requires_private {
        let sub = resolve_pc_recursive(&req.name, false, parent_dir.as_deref(), dirs, state, depth + 1)?;
        let actual_ver = state.parsed.get(&req.name).and_then(|p| p.version.as_deref());
        check_pc_constraint(name, req, actual_ver)?;
        merge_cflags_only(&mut out, &sub);
    }

    state.in_stack.remove(name);
    Ok(out)
}

/// Built-in safe `.pc` reader over explicit search directories (zero shell,
/// passes all extracted flags through [`parse_pkg_config_output`]).
pub fn resolve_pkg_config_from_pc_dirs(name: &str, dirs: &[PathBuf]) -> Result<PkgConfigFlags, NativeError> {
    let mut state = PcResolveState {
        parsed: BTreeMap::new(),
        visited_full: BTreeSet::new(),
        visited_cflags: BTreeSet::new(),
        in_stack: BTreeSet::new(),
    };
    resolve_pc_recursive(name, true, None, dirs, &mut state, 0)
}

/// Built-in safe `.pc` fallback over the fixed Homebrew/system pkgconfig
/// directories when the `pkg-config` binary is absent on the host.
pub fn resolve_pkg_config_builtin(name: &str) -> Result<PkgConfigFlags, NativeError> {
    let dirs = safe_pc_search_dirs(name);
    resolve_pkg_config_from_pc_dirs(name, &dirs)
}

/// Run `pkg-config --cflags --libs <name>` for each name (each a validated
/// plain name, never a flag) and parse the output strictly
/// ([`parse_pkg_config_output`]). When the `pkg-config` binary is absent on
/// the host (e.g. macOS), falls back to [`resolve_pkg_config_builtin`],
/// reading `.pc` files directly from fixed safe directories with zero shell
/// execution and passing all flags through [`parse_pkg_config_output`].
pub fn resolve_pkg_config(names: &[String]) -> Result<PkgConfigFlags, NativeError> {
    if !names.is_empty() {
        super::guard_exec("pkg-config")?;
    }
    let mut all = PkgConfigFlags::default();
    for name in names {
        if !crate::pkg::manifest::valid_native_lib_name(name) {
            return Err(NativeError::new("E_NATIVE_INVALID_LIB", format!("`{name}` is not a plain pkg-config package name")));
        }
        match Command::new("pkg-config").arg("--cflags").arg("--libs").arg(name).output() {
            Ok(out) => {
                if !out.status.success() {
                    return Err(NativeError::new("E_NATIVE_PKG_CONFIG", format!("pkg-config does not know `{name}`: {}", String::from_utf8_lossy(&out.stderr).trim())));
                }
                let text = String::from_utf8(out.stdout).map_err(|_| NativeError::new("E_NATIVE_PKG_CONFIG_FLAG", format!("pkg-config `{name}` emitted non-UTF-8 output")))?;
                all.merge(parse_pkg_config_output(name, &text)?);
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                all.merge(resolve_pkg_config_builtin(name)?);
            }
            Err(e) => {
                return Err(NativeError::new("E_NATIVE_PKG_CONFIG", format!("cannot run pkg-config for `{name}`: {e}")));
            }
        }
    }
    Ok(all)
}

/// Resolved Homebrew formula directories (zero subprocesses; resolved ONLY
/// under fixed `/opt/homebrew/opt/<name>` then `/usr/local/opt/<name>`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HomebrewFlags {
    /// Canonical resolved formula prefixes (recorded in build-profile / object
    /// cache keys, never in `ker.lock`).
    pub prefixes: Vec<PathBuf>,
    /// `-I<prefix>/include` directories.
    pub include_dirs: Vec<PathBuf>,
    /// Allowed canonical include directories for depfile header verification
    /// (both `<opt>/include` and canonical Cellar `include`).
    pub allowed_inc_dirs: Vec<PathBuf>,
    /// `-L<prefix>/lib` directories.
    pub lib_dirs: Vec<PathBuf>,
}

impl HomebrewFlags {
    pub fn is_empty(&self) -> bool {
        self.prefixes.is_empty() && self.include_dirs.is_empty() && self.lib_dirs.is_empty()
    }

    pub fn key_text(&self) -> String {
        let dirs = |v: &[PathBuf]| v.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join("\u{1f}");
        format!("HB_P={}\u{1e}HB_I={}\u{1e}HB_L={}", dirs(&self.prefixes), dirs(&self.include_dirs), dirs(&self.lib_dirs))
    }
}

/// Resolve Homebrew formulas under explicit root prefixes (testing hook).
pub fn resolve_homebrew_in(names: &[String], opt_roots: &[&Path]) -> Result<HomebrewFlags, NativeError> {
    let mut out = HomebrewFlags::default();
    let push_uniq = |v: &mut Vec<PathBuf>, p: PathBuf| {
        if !v.contains(&p) {
            v.push(p);
        }
    };
    for name in names {
        if !crate::pkg::manifest::valid_homebrew_name(name) {
            return Err(NativeError::new("E_NATIVE_INVALID", format!("`{name}` is not a valid Homebrew formula name")));
        }
        let mut found = None;
        for root in opt_roots {
            let cand = root.join(name);
            if !cand.is_dir() {
                continue;
            }
            let Ok(canon) = cand.canonicalize() else { continue };
            let inc = canon.join("include");
            let lib = canon.join("lib");
            if inc.is_dir() && lib.is_dir() {
                found = Some((cand, canon, inc, lib));
                break;
            }
        }
        let Some((cand, canon, inc, lib)) = found else {
            let tried: Vec<String> = opt_roots.iter().map(|r| r.join(name).display().to_string()).collect();
            return Err(NativeError::new(
                "E_NATIVE_HOMEBREW",
                format!("Homebrew formula `{name}` (with include/ and lib/) not found under {}", tried.join(" or ")),
            ));
        };
        push_uniq(&mut out.prefixes, canon.clone());
        push_uniq(&mut out.include_dirs, inc.clone());
        push_uniq(&mut out.lib_dirs, lib);
        push_uniq(&mut out.allowed_inc_dirs, inc.canonicalize().unwrap_or(inc));
        let opt_inc = cand.join("include");
        push_uniq(&mut out.allowed_inc_dirs, opt_inc.canonicalize().unwrap_or(opt_inc));
    }
    Ok(out)
}

/// Zero-subprocess Homebrew resolution: resolves each validated formula name
/// ONLY under fixed prefixes `/opt/homebrew/opt/<name>` then `/usr/local/opt/<name>`.
pub fn resolve_homebrew(names: &[String]) -> Result<HomebrewFlags, NativeError> {
    const ROOTS: [&str; 2] = ["/opt/homebrew/opt", "/usr/local/opt"];
    let roots: Vec<&Path> = ROOTS.iter().map(Path::new).collect();
    resolve_homebrew_in(names, &roots)
}

/// One C translation unit of a package's `[native]` table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CSourceInput {
    /// Path relative to the package root (as declared).
    pub rel: String,
    /// The resolved file ([`crate::pkg::hash::resolve_native_path`]).
    pub path: PathBuf,
    /// `sha256:` of its bytes.
    pub digest: String,
}

/// Everything one package's `[native]` C sources are compiled with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeCompileInput {
    pub pkg: String,
    pub sources: Vec<CSourceInput>,
    /// Resolved `-I` directories inside the package, in declaration order.
    pub include_dirs: Vec<PathBuf>,
    /// [`crate::pkg::hash::NativeDigest::digest`]: covers every header and
    /// include-directory file, so editing one recompiles.
    pub native_digest: String,
    pub pkg_config: PkgConfigFlags,
    /// Resolved macOS Homebrew formula prefixes/include/lib dirs (pinned in
    /// the object cache key, never in `ker.lock`).
    pub homebrew: HomebrewFlags,
}

/// One compiled `[native]` C object.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CObject {
    pub source: String,
    /// `<out>/<stem>-<lookup key prefix>.o`, named by pre-discovery inputs.
    pub object_path: PathBuf,
    /// Digest of every input that shapes the object.
    pub key: String,
    /// Compiled by this call (`false`: reused from the cache).
    pub compiled: bool,
}

fn cobject_key(profile: &str, input: &NativeCompileInput, src: &CSourceInput) -> String {
    let dirs: Vec<String> = input.include_dirs.iter().map(|d| d.display().to_string()).collect();
    let text = format!(
        "ker.cobj/v1\n{profile}\n{}\n{}\n{}\n{}\n{}\n{}\n{}",
        input.pkg,
        src.rel,
        src.digest,
        input.native_digest,
        dirs.join("\u{1f}"),
        input.pkg_config.key_text(),
        input.homebrew.key_text()
    );
    crate::sha256::sha256_hex(text.as_bytes())
}

/// Infer the canonical package root from a resolved `[native]` C source
/// (`src.path` ends with `src.rel`).
fn infer_pkg_root(src: &CSourceInput) -> Option<PathBuf> {
    let depth = src.rel.split('/').filter(|s| !s.is_empty()).count();
    let mut cur = src.path.as_path();
    for _ in 0..depth {
        cur = cur.parent()?;
    }
    let root = if cur.as_os_str().is_empty() { Path::new(".") } else { cur };
    root.canonicalize().ok()
}

/// Whether `canon` lies inside a standard system / compiler-builtin include
/// tree (never a user or workspace directory).
fn is_system_include(canon: &Path) -> bool {
    const PREFIXES: &[&str] = &[
        "/usr/include",
        "/usr/local/include",
        "/usr/lib",
        "/lib",
        "/Library/Developer",
        "/System/Library",
        "/opt/homebrew",
    ];
    if PREFIXES.iter().any(|p| canon.starts_with(p)) {
        return true;
    }
    let s = canon.to_string_lossy();
    s.starts_with("/Applications/Xcode") && s.contains(".app/")
}

/// Whether a compiler-discovered `#include` path `canon` is allowed: inside
/// `pkg_root`, inside an explicit `pkg-config` `-I` dir, or a standard
/// system header.
fn is_allowed_dep_path(canon: &Path, pkg_root: Option<&Path>, allowed_pc_inc: &[PathBuf]) -> bool {
    if pkg_root.is_some_and(|r| canon.starts_with(r)) {
        return true;
    }
    if allowed_pc_inc.iter().any(|d| canon.starts_with(d)) {
        return true;
    }
    is_system_include(canon)
}

/// Parse a Makefile `.d` dependency file produced by `-MMD -MF`.
fn parse_depfile(text: &str) -> Vec<PathBuf> {
    let bytes = text.as_bytes();
    let mut i = 0;
    let mut found_colon = false;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            i += 2;
            continue;
        }
        if bytes[i] == b':' && (i + 1 == bytes.len() || bytes[i + 1].is_ascii_whitespace()) {
            i += 1;
            found_colon = true;
            break;
        }
        i += 1;
    }
    if !found_colon {
        return Vec::new();
    }
    let mut deps = Vec::new();
    let mut cur = String::new();
    while i < bytes.len() {
        match bytes[i] {
            b'\\' if i + 1 < bytes.len() => {
                let next = bytes[i + 1];
                if next == b'\n' {
                    i += 2;
                    if !cur.is_empty() {
                        deps.push(PathBuf::from(std::mem::take(&mut cur)));
                    }
                } else if next == b'\r' && i + 2 < bytes.len() && bytes[i + 2] == b'\n' {
                    i += 3;
                    if !cur.is_empty() {
                        deps.push(PathBuf::from(std::mem::take(&mut cur)));
                    }
                } else {
                    cur.push(next as char);
                    i += 2;
                }
            }
            b'$' if i + 1 < bytes.len() && bytes[i + 1] == b'$' => {
                cur.push('$');
                i += 2;
            }
            b if b.is_ascii_whitespace() => {
                if !cur.is_empty() {
                    deps.push(PathBuf::from(std::mem::take(&mut cur)));
                }
                i += 1;
            }
            b => {
                let rest = &text[i..];
                if let Some(ch) = rest.chars().next() {
                    cur.push(ch);
                    i += ch.len_utf8();
                } else {
                    cur.push(b as char);
                    i += 1;
                }
            }
        }
    }
    if !cur.is_empty() {
        deps.push(PathBuf::from(cur));
    }
    deps
}

/// Validate compiler-discovered dependencies against `pkg_root` and hash
/// every discovered file for warm cache verification.
fn validate_and_hash_deps(src: &Path, deps: &[PathBuf], pkg_root: Option<&Path>, allowed_pc_inc: &[PathBuf]) -> Result<Vec<(PathBuf, String)>, NativeError> {
    let mut out: BTreeMap<PathBuf, String> = BTreeMap::new();
    for dep in deps {
        let canon = dep.canonicalize().map_err(|e| {
            NativeError::new("E_NATIVE_PATH_ESCAPE", format!("`{}` depends on unreadable include `{}`: {e}", src.display(), dep.display()))
        })?;
        if !is_allowed_dep_path(&canon, pkg_root, allowed_pc_inc) {
            return Err(NativeError::new(
                "E_NATIVE_PATH_ESCAPE",
                format!("`{}` includes `{}` which resolves outside the package root", src.display(), canon.display()),
            ));
        }
        // Preserve the compiler's location so validation resolves external
        // symlinks again on the next build.
        let path = std::path::absolute(dep).map_err(io)?;
        if let std::collections::btree_map::Entry::Vacant(entry) = out.entry(path) {
            let bytes = std::fs::read(&canon).map_err(io)?;
            entry.insert(crate::sha256::sha256_hex(&bytes));
        }
    }
    Ok(out.into_iter().collect())
}

fn deps_text(deps: &[(PathBuf, String)]) -> String {
    deps.iter().map(|(p, sha)| format!("{sha}\t{}\n", p.display())).collect()
}

/// Objects and prototype checks share the compiler-discovered dependency
/// format and revalidate both contents and location before reuse.
fn cached_deps_valid(text: &str, pkg_root: Option<&Path>, allowed_pc_inc: &[PathBuf]) -> bool {
    let mut count = 0usize;
    for line in text.lines() {
        if line.is_empty() {
            continue;
        }
        let Some((want_sha, path_str)) = line.split_once('\t') else { return false };
        let Ok(canon) = Path::new(path_str).canonicalize() else { return false };
        if !is_allowed_dep_path(&canon, pkg_root, allowed_pc_inc) {
            return false;
        }
        let Ok(bytes) = std::fs::read(&canon) else { return false };
        if crate::sha256::sha256_hex(&bytes) != want_sha {
            return false;
        }
        count += 1;
    }
    count > 0
}

/// Compile one C file to `obj` through a private temporary name and an
/// atomic rename, passing `-MMD -MF` to inspect compiler-discovered headers
/// and refusing any non-system include that resolves outside `pkg_root`.
#[allow(clippy::too_many_arguments)]
fn compile_c_file(
    tc: &Toolchain,
    opts: &NativeOptions,
    src: &Path,
    include_dirs: &[PathBuf],
    defines: &[String],
    pkg_root: Option<&Path>,
    allowed_pc_inc: &[PathBuf],
    obj: &Path,
) -> Result<(u128, Vec<(PathBuf, String)>), NativeError> {
    let dir = obj.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(dir).map_err(io)?;
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let nonce = format!("{}-{}-{}", std::process::id(), COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed), nanos);
    let stem = obj.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "c".into());
    let tmp_obj = dir.join(format!(".{}-{}.o", stem, nonce));
    let tmp_dep = dir.join(format!(".{}-{}.d", stem, nonce));
    let mut flags: Vec<OsString> = ["-std=c11", "-x", "c"].iter().map(Into::into).collect();
    flags.push(format!("-O{}", opts.opt_level).into());
    if opts.sanitize {
        flags.extend(["-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-g", "-fno-sanitize-recover=all"].iter().map(Into::into));
    }
    flags.extend(opts.extra_cflags.iter().map(Into::into));
    for d in include_dirs {
        flags.push("-I".into());
        flags.push(d.clone().into());
    }
    for d in defines {
        flags.push(format!("-D{d}").into());
    }
    flags.push("-MMD".into());
    flags.push("-MF".into());
    flags.push(tmp_dep.clone().into());
    flags.push("-c".into());
    flags.push(src.into());
    flags.push("-o".into());
    flags.push(tmp_obj.clone().into());
    let start = std::time::Instant::now();
    let cc = tc.argv.join(" ");
    let result = Command::new(&tc.argv[0]).args(&tc.argv[1..]).args(&flags).output().map_err(|e| {
        let _ = std::fs::remove_file(&tmp_obj);
        let _ = std::fs::remove_file(&tmp_dep);
        NativeError::new(if e.kind() == std::io::ErrorKind::NotFound { "E_CC_NOT_FOUND" } else { "E_CC_FAILED" }, format!("{cc}: {e}"))
    })?;
    if !result.status.success() {
        let _ = std::fs::remove_file(&tmp_obj);
        let _ = std::fs::remove_file(&tmp_dep);
        return Err(NativeError::new("E_NATIVE_C_COMPILE", format!("{cc} {}: {}\n{}", src.display(), result.status, String::from_utf8_lossy(&result.stderr))));
    }
    let dep_text = std::fs::read_to_string(&tmp_dep).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_obj);
        let _ = std::fs::remove_file(&tmp_dep);
        io(e)
    })?;
    let _ = std::fs::remove_file(&tmp_dep);
    let discovered = parse_depfile(&dep_text);
    let dep_hashes = match validate_and_hash_deps(src, &discovered, pkg_root, allowed_pc_inc) {
        Ok(ds) => ds,
        Err(e) => {
            let _ = std::fs::remove_file(&tmp_obj);
            return Err(e);
        }
    };
    if let Err(e) = std::fs::rename(&tmp_obj, obj) {
        let _ = std::fs::remove_file(&tmp_obj);
        return Err(io(e));
    }
    Ok((start.elapsed().as_millis(), dep_hashes))
}

fn allowed_include_dirs(input: &NativeCompileInput) -> Vec<PathBuf> {
    let mut allowed_pc_inc: Vec<PathBuf> = input.pkg_config.include_dirs.iter().map(|d| d.canonicalize().unwrap_or_else(|_| d.clone())).collect();
    for d in &input.homebrew.allowed_inc_dirs {
        let c = d.canonicalize().unwrap_or_else(|_| d.clone());
        if !allowed_pc_inc.contains(&c) {
            allowed_pc_inc.push(c);
        }
    }
    allowed_pc_inc
}

/// Compile a package's `[native]` C sources into content-addressed objects
/// in `out_dir`: each object is named by the digest of its source, every
/// header and include file the package declares, the include directories,
/// the pkg-config flags and the compiler profile, and is reused only while
/// both its bytes match the `.sha256` sidecar and every compiler-discovered
/// `#include` dependency in its `.deps` sidecar is unchanged and stays inside
/// the package boundary.
pub fn compile_native_sources(input: &NativeCompileInput, opts: &NativeOptions, out_dir: &Path) -> Result<Vec<CObject>, NativeError> {
    if input.sources.is_empty() {
        return Ok(Vec::new());
    }
    let tc = toolchain(opts)?;
    let profile = profile_key(opts, &tc);
    let mut include_dirs = input.include_dirs.clone();
    include_dirs.extend(input.homebrew.include_dirs.iter().cloned());
    include_dirs.extend(input.pkg_config.include_dirs.iter().cloned());
    let allowed_pc_inc = allowed_include_dirs(input);
    let mut out = Vec::new();
    for src in &input.sources {
        let pkg_root = infer_pkg_root(src);
        let key = cobject_key(&profile, input, src);
        let stem: String = src.rel.trim_end_matches(".c").chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' }).collect();
        let obj = out_dir.join(format!("{}-{}.o", stem, &key[..16]));
        let sidecar = out_dir.join(format!("{}-{}.o.sha256", stem, &key[..16]));
        let deps_sidecar = out_dir.join(format!("{}-{}.o.deps", stem, &key[..16]));
        let have = std::fs::read(&obj).ok().map(|b| crate::sha256::sha256_hex(&b));
        let want = std::fs::read_to_string(&sidecar).ok();
        let mut deps = std::fs::read_to_string(&deps_sidecar).unwrap_or_default();
        let reused = matches!((&have, &want), (Some(h), Some(w)) if h == w.trim()) && cached_deps_valid(&deps, pkg_root.as_deref(), &allowed_pc_inc);
        if !reused {
            let (_, dep_hashes) = compile_c_file(&tc, opts, &src.path, &include_dirs, &input.pkg_config.defines, pkg_root.as_deref(), &allowed_pc_inc, &obj)?;
            let digest = std::fs::read(&obj).map(|b| crate::sha256::sha256_hex(&b)).map_err(io)?;
            crate::pkg::write_atomic(&sidecar, format!("{digest}\n").as_bytes()).map_err(|e| NativeError::new("E_IO", e.message))?;
            deps = deps_text(&dep_hashes);
            crate::pkg::write_atomic(&deps_sidecar, deps.as_bytes()).map_err(|e| NativeError::new("E_IO", e.message))?;
        }
        // The on-disk lookup key precedes discovery. Return the complete
        // input identity to the native test cache, including external files.
        let key = crate::sha256::sha256_hex(format!("{key}\n{deps}").as_bytes());
        out.push(CObject { source: src.rel.clone(), object_path: obj, key: format!("sha256:{key}"), compiled: !reused });
    }
    Ok(out)
}

/// v1.2 Wave 3: check a package's `extern "C"` declarations against its
/// own `[native].headers`: a generated C11 unit includes the headers, then
/// redeclares every C function the externs name (and each handle type's drop
/// function) with the prototype Ker will call. A conflicting or missing
/// declaration fails with `E_EXTERN_SIG_MISMATCH`. A passing check is
/// recorded (keyed by the unit, the toolchain and every input digest) so an
/// unchanged package is not rechecked.
pub fn check_extern_headers(input: &NativeCompileInput, headers: &[PathBuf], prototypes: &[(String, String)], opts: &NativeOptions, out_dir: &Path) -> Result<(), NativeError> {
    checked_header_digest(input, headers, prototypes, opts, out_dir).map(|_| ())
}

pub(crate) fn checked_header_digest(input: &NativeCompileInput, headers: &[PathBuf], prototypes: &[(String, String)], opts: &NativeOptions, out_dir: &Path) -> Result<String, NativeError> {
    if prototypes.is_empty() {
        return Ok(String::new());
    }
    let tc = toolchain(opts)?;
    let names: Vec<String> = headers.iter().map(|h| h.display().to_string()).collect();
    let unit = crate::ffi::header_check_unit(&names, prototypes);
    let mut include_dirs = input.include_dirs.clone();
    include_dirs.extend(input.homebrew.include_dirs.iter().cloned());
    include_dirs.extend(input.pkg_config.include_dirs.iter().cloned());
    let mut flags: Vec<OsString> = ["-std=c11", "-x", "c", "-fsyntax-only", "-Werror", "-Wno-unused"].iter().map(Into::into).collect();
    for d in &include_dirs {
        flags.push("-I".into());
        flags.push(d.clone().into());
    }
    for d in &input.pkg_config.defines {
        flags.push(format!("-D{d}").into());
    }
    // Stamp the actual ordered arguments (including -D), excluding the
    // unique temporary filename, which has no bearing on the check.
    let key = crate::sha256::sha256_hex(format!("{}\n{}\n{flags:?}\n{unit}", profile_key(opts, &tc), input.native_digest).as_bytes());
    std::fs::create_dir_all(out_dir).map_err(io)?;
    let stamp = out_dir.join(format!("hdrchk-{}.ok", &key[..16]));
    // The coordinator prepends the package root for the generated unit.
    let pkg_root = input.include_dirs.first().map(PathBuf::as_path);
    let allowed = allowed_include_dirs(input);
    if let Ok(text) = std::fs::read_to_string(&stamp) {
        if let Some((saved, deps)) = text.split_once('\n') {
            let digest = crate::sha256::sha256_hex(format!("{key}\n{deps}").as_bytes());
            if saved == digest && cached_deps_valid(deps, pkg_root, &allowed) {
                return Ok(digest);
            }
        }
    }
    let src = temporary_source(out_dir, "hdrchk", &unit)?;
    let depfile = temporary_source(out_dir, "hdrdeps", "")?;
    flags.extend(["-MMD", "-MT", "hdrchk", "-MF"].iter().map(OsString::from));
    flags.push(depfile.0.clone().into());
    flags.push(src.0.clone().into());
    let out = Command::new(&tc.argv[0]).args(&tc.argv[1..]).args(&flags).output().map_err(|e| NativeError::new("E_NATIVE_CC", format!("{}: {e}", tc.argv[0])))?;
    if !out.status.success() {
        // Give only this generated unit a stable name. Keep the compiler's
        // line and column numbers and the paths of user headers intact.
        let err = String::from_utf8_lossy(&out.stderr).replace(src.0.to_string_lossy().as_ref(), "<ker-extern-check.c>");
        let mut lines: Vec<&str> = err.lines().filter(|l| l.contains("error")).collect();
        lines.truncate(8);
        return Err(NativeError::new(
            "E_EXTERN_SIG_MISMATCH",
            format!(
                "the `extern \"C\"` declarations of package `{}` do not match its [native] headers (C11 prototypes: {}):\n{}",
                input.pkg,
                prototypes.iter().map(|(_, p)| p.as_str()).collect::<Vec<_>>().join("; "),
                lines.join("\n")
            ),
        ));
    }
    // The temporary unit itself is already covered by the key.
    let mut files = parse_depfile(&std::fs::read_to_string(&depfile.0).map_err(io)?);
    let generated = src.0.canonicalize().map_err(io)?;
    files.retain(|p| !p.canonicalize().is_ok_and(|path| path == generated));
    let deps = deps_text(&validate_and_hash_deps(&src.0, &files, pkg_root, &allowed)?);
    if deps.is_empty() {
        return Err(NativeError::new("E_NATIVE_CC", "missing compiler dependencies for extern header check"));
    }
    let digest = crate::sha256::sha256_hex(format!("{key}\n{deps}").as_bytes());
    crate::pkg::write_atomic(&stamp, format!("{digest}\n{deps}").as_bytes()).map_err(|e| NativeError::new("E_IO", e.message))?;
    Ok(digest)
}

/// What a binary links besides Ker code: `[native]` C objects, `-L`
/// directories from pkg-config / Homebrew, `-l` libraries, and macOS
/// `-framework <Name>` pairs (every name validated; every flag is its own
/// argument, never a shell word).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NativeLinkInputs {
    pub objects: Vec<PathBuf>,
    pub lib_dirs: Vec<PathBuf>,
    pub libs: Vec<String>,
    pub frameworks: Vec<String>,
}

impl NativeLinkInputs {
    pub(crate) fn link_flags(&self) -> Result<Vec<OsString>, NativeError> {
        let mut flags: Vec<OsString> = Vec::new();
        for o in &self.objects {
            if !std::fs::symlink_metadata(o).map(|m| m.is_file()).unwrap_or(false) {
                return Err(NativeError::new("E_NATIVE_LINK", format!("native object {} is not a regular file", o.display())));
            }
            flags.push(o.clone().into());
        }
        for d in &self.lib_dirs {
            if !safe_flag_path(&d.display().to_string()) {
                return Err(NativeError::new("E_NATIVE_PKG_CONFIG_FLAG", format!("library directory `{}` is not an absolute plain path", d.display())));
            }
            flags.push(format!("-L{}", d.display()).into());
        }
        for l in &self.libs {
            if !crate::pkg::manifest::valid_native_lib_name(l) {
                return Err(NativeError::new("E_NATIVE_INVALID_LIB", format!("`{l}` is not a plain library name")));
            }
            flags.push(format!("-l{l}").into());
        }
        for fw in &self.frameworks {
            if !crate::pkg::manifest::valid_macos_framework_name(fw) {
                return Err(NativeError::new("E_NATIVE_INVALID", format!("`{fw}` is not a valid macOS framework name")));
            }
            if cfg!(target_os = "macos") {
                flags.push("-framework".into());
                flags.push(fw.clone().into());
            }
        }
        Ok(flags)
    }
}

struct Toolchain {
    argv: Vec<String>,
    rt_opts: crate::native_rt::RtBuildOpts,
    rt: crate::native_rt::RtArtifact,
    gcc: bool,
}

fn toolchain(opts: &NativeOptions) -> Result<Toolchain, NativeError> {
    super::guard_exec("the C compiler")?;
    if opts.opt_level > 3 {
        return Err(NativeError::new("E_CC_FAILED", "optimization level must be 0–3"));
    }
    let candidates = compiler_candidates(opts);
    let mut rt_opts = crate::native_rt::RtBuildOpts { cc: candidates[0].clone(), opt_level: opts.opt_level, sanitize: opts.sanitize, pic: false, numerical: opts.numerical };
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

struct TemporarySource(PathBuf);

impl Drop for TemporarySource {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn temporary_source(dir: &Path, stem: &str, text: &str) -> Result<TemporarySource, NativeError> {
    use std::io::Write;
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    loop {
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = dir.join(format!(".{stem}-{}-{n}.c", std::process::id()));
        let mut file = match std::fs::File::create_new(&path) {
            Ok(file) => file,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(io(e)),
        };
        let source = TemporarySource(path);
        file.write_all(text.as_bytes()).map_err(io)?;
        return Ok(source);
    }
}

/// Compile C text to an object file at `obj` (written atomically).
fn compile_object(tc: &Toolchain, opts: &NativeOptions, c: &str, obj: &Path) -> Result<(u128, Vec<String>), NativeError> {
    let dir = obj.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(dir).map_err(io)?;
    let stem = obj.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "unit".into());
    let source = temporary_source(dir, &stem, c)?;
    let tmp_obj = source.0.with_extension("o");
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
    // v1.1: a `Device` unit (or the device runtime itself) also sees
    // `rt_device.h` / `ker_accel_abi.h`.
    if c.contains("#include \"rt_device.h\"") {
        if let Some(d) = super::device_runtime_dir() {
            flags.push("-I".into());
            flags.push(d.into());
        }
    }
    flags.push("-c".into());
    flags.push(source.0.clone().into());
    flags.push("-o".into());
    flags.push(tmp_obj.clone().into());
    let start = std::time::Instant::now();
    let result = Command::new(&tc.argv[0]).args(&tc.argv[1..]).args(&flags).output();
    drop(source);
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
    let mut lir = crate::lower_lir::lower_mir_to_lir(&lowered.mir).map_err(|e| super::fbip_error(program, &e).unwrap_or_else(|| super::lir_errors("lowering", e)))?;
    if program.device.used || !program.device.kernels.is_empty() {
        lir.device = program.device.clone();
    }
    lir.entry_reads_args = program.entry_reads_args;
    lir.ffi = program.ffi.clone();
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

/// The device runtime is read from the source tree at build time, unlike
/// libkerrt's embedded sources. Its C unit also includes two C files.
pub(crate) fn device_runtime_inputs(dir: &Path) -> Result<(String, String), NativeError> {
    let source = std::fs::read_to_string(dir.join("rt_device.c")).map_err(io)?;
    let mut key = crate::pkg::HashBuf::new("ker.rt-device/v1");
    key.str(&source);
    for file in [
        "rt_device.h", "ker_accel_abi.h", "runtime_v2.h", "rt_tensor.h",
        "../plugins/common/khlo_parse.c", "../plugins/common/khlo_parse.h",
        "../plugins/common/khlo_eval.c", "../plugins/common/khlo_eval.h",
    ] {
        let path = dir.join(file);
        let bytes = std::fs::read(&path).map_err(|e| NativeError::new("E_IO", format!("{}: {e}", path.display())))?;
        key.str(file).str(&crate::sha256::sha256_hex(&bytes));
    }
    Ok((source, key.digest()))
}

/// Reuse a generated object only if its bytes match the digest recorded
/// at compilation. A missing or damaged object or sidecar is a cache miss.
fn cached_object(tc: &Toolchain, opts: &NativeOptions, c: &str, obj: &Path) -> Result<(bool, u128, Vec<String>), NativeError> {
    let sidecar = obj.with_extension("o.sha256");
    let digest = || std::fs::read(obj).map(|b| crate::sha256::sha256_hex(&b));
    if matches!((digest(), std::fs::read_to_string(&sidecar)), (Ok(have), Ok(want)) if have == want.trim()) {
        return Ok((true, 0, Vec::new()));
    }
    let (ms, warnings) = compile_object(tc, opts, c, obj)?;
    crate::pkg::write_atomic(&sidecar, format!("{}\n", digest().map_err(io)?).as_bytes()).map_err(|e| NativeError::new("E_IO", e.message))?;
    Ok((false, ms, warnings))
}

/// Build the executable of `program` (a package with `main`), linking the
/// functions listed in `deps` from their objects. The client's own object
/// is cached in `cache_dir` by the digest of its C text and profile, so an
/// unchanged client (e.g. after a dependency's private body edit) only
/// relinks.
pub fn build_linked_binary(program: &Program, opts: &NativeOptions, deps: &[(ObjectManifest, PathBuf)], cache_dir: &Path) -> Result<LinkedReport, NativeError> {
    build_linked_binary_with_native(program, opts, deps, &NativeLinkInputs::default(), cache_dir)
}

/// [`build_linked_binary`], also linking `native`: the `[native]` C objects
/// (after the Ker objects) and the `-L` / `-l` inputs (after the runtime).
pub fn build_linked_binary_with_native(program: &Program, opts: &NativeOptions, deps: &[(ObjectManifest, PathBuf)], native: &NativeLinkInputs, cache_dir: &Path) -> Result<LinkedReport, NativeError> {
    let pinned_out = crate::fs_atomic::PinnedOutputTarget::pin_or_create(
        &opts.output,
        "refusing to write build output through a symlink",
    )
    .map_err(crate::fs_atomic::FsAtomicError::into_native_error)?;
    let native_flags = native.link_flags()?;
    let tc = toolchain(opts)?;
    let device_dir = super::device_runtime(program)?;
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
    let device = device_dir.as_deref().map(device_runtime_inputs).transpose()?;
    let mut profile = profile_key(opts, &tc);
    if let Some((_, inputs)) = &device {
        // The client includes rt_device.h too.
        profile.push_str(inputs);
    }
    let digest = crate::sha256::sha256_hex(format!("{profile}\n{c}").as_bytes());
    let client_obj = cache_dir.join(format!("client-{}.o", &digest[..24]));
    let (reused, mut compile_ms, mut warnings) = cached_object(&tc, opts, &c, &client_obj)?;
    let output = std::path::absolute(&opts.output).map_err(io)?;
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
    // v1.1: only a `Device` program links the device runtime.
    if let Some((src, _)) = device {
        let key = crate::sha256::sha256_hex(profile.as_bytes());
        let dev_obj = cache_dir.join(format!("rt_device-{}.o", &key[..24]));
        let (_, ms, w) = cached_object(&tc, opts, &src, &dev_obj)?;
        compile_ms += ms;
        warnings.extend(w);
        flags.push(dev_obj.into());
    }
    let n_objects = native.objects.len();
    flags.extend(native_flags.iter().take(n_objects).cloned());
    flags.push(tc.rt.archive_path.clone().into());
    flags.extend(native_flags.iter().skip(n_objects).cloned());
    // Daybreak Blue T4 + Fable rc3 High: link inside a private 0o700 staging
    // directory, then publish into the pre-pinned `dirfd`.
    static LINK_STAGE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let mut builder = std::fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    let stage_dir = loop {
        let p = std::env::temp_dir().join(format!(
            "ker-link-{}-{}",
            std::process::id(),
            LINK_STAGE.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        match builder.create(&p) {
            Ok(()) => break p,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(io(e)),
        }
    };
    struct StageCleanup(PathBuf);
    impl Drop for StageCleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _stage_cleanup = StageCleanup(stage_dir.clone());
    let link_tmp = stage_dir.join("linked.bin");
    flags.push("-o".into());
    flags.push(link_tmp.clone().into());
    flags.extend(crate::native_rt::link_args(&tc.rt_opts).into_iter().map(Into::into));
    flags.push("-lm".into());
    if device_dir.is_some() && !cfg!(target_os = "macos") {
        flags.push("-ldl".into());
    }
    let start = std::time::Instant::now();
    let cc = tc.argv.join(" ");
    let result = Command::new(&tc.argv[0]).args(&tc.argv[1..]).args(&flags).output().map_err(|e| {
        NativeError::new("E_CC_FAILED", format!("{cc}: {e}"))
    })?;
    compile_ms += start.elapsed().as_millis();
    if !result.status.success() {
        return Err(NativeError::new("E_CC_FAILED", format!("{cc} (link): {}\n{}", result.status, String::from_utf8_lossy(&result.stderr))));
    }
    let link_tmp_dsym = super::with_dsym(&link_tmp);
    if std::fs::symlink_metadata(&link_tmp_dsym).is_ok_and(|m| m.is_dir()) {
        pinned_out
            .publish_dsym_from(&link_tmp_dsym)
            .map_err(crate::fs_atomic::FsAtomicError::into_native_error)?;
    }
    pinned_out
        .publish_file_from(&link_tmp, 0o755)
        .map_err(crate::fs_atomic::FsAtomicError::into_native_error)?;
    let mut imported: Vec<String> = report.imported.iter().filter_map(|(s, _)| by_sym.get(s).cloned()).collect();
    imported.sort();
    Ok(LinkedReport {
        binary_path: output,
        imported,
        client_object_reused: reused,
        client_c_digest: digest,
        compile_ms,
        warnings,
        native_objects: native.objects.clone(),
        native_libs: native.libs.clone(),
        native_frameworks: native.frameworks.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_cache_covers_local_headers_and_included_sources() {
        use std::fs;
        let root = std::env::temp_dir().join(format!("ker-device-inputs-{}", std::process::id()));
        let dir = root.join("runtime");
        fs::create_dir_all(&dir).unwrap();
        fs::create_dir_all(root.join("plugins/common")).unwrap();
        let files = [
            "rt_device.c", "rt_device.h", "ker_accel_abi.h", "runtime_v2.h", "rt_tensor.h",
            "../plugins/common/khlo_parse.c", "../plugins/common/khlo_parse.h",
            "../plugins/common/khlo_eval.c", "../plugins/common/khlo_eval.h",
        ];
        for file in files {
            fs::write(dir.join(file), file).unwrap();
        }
        let digest = || device_runtime_inputs(&dir).unwrap().1;
        let original = digest();
        for file in files {
            fs::write(dir.join(file), "changed").unwrap();
            assert_ne!(original, digest(), "{file}");
            fs::write(dir.join(file), file).unwrap();
        }
        assert_eq!(original, digest());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn pkg_config_output_accepts_only_search_paths_libraries_and_defines() {
        let f = parse_pkg_config_output("libpq", "-I/opt/homebrew/include/postgresql -DLIBPQ_X=1 -L/opt/homebrew/lib -lpq -lpq\n").unwrap();
        assert_eq!(f.include_dirs, vec![PathBuf::from("/opt/homebrew/include/postgresql")]);
        assert_eq!(f.defines, vec!["LIBPQ_X=1".to_string()]);
        assert_eq!(f.lib_dirs, vec![PathBuf::from("/opt/homebrew/lib")]);
        assert_eq!(f.libs, vec!["pq".to_string()], "repeats dropped");
        assert!(parse_pkg_config_output("x", "").unwrap().is_empty());
        for evil in [
            "-Wl,-rpath,/tmp/evil",
            "-fplugin=/tmp/evil.so",
            "@/tmp/response-file",
            "-pthread",
            "-framework Security",
            "-Irelative/dir",
            "-I/tmp/a\\ b",
            "-l-lfoo",
            "-DX=$(touch /tmp/p)",
            "-D1BAD",
            "-B/tmp/evil",
            "-specs=/tmp/evil",
            "-o /tmp/x",
            "evil.o",
            "-I\"/tmp\"",
        ] {
            let e = parse_pkg_config_output("x", evil).unwrap_err();
            assert_eq!(e.code, "E_NATIVE_PKG_CONFIG_FLAG", "{evil}");
        }
        assert_eq!(resolve_pkg_config(&["--libs".to_string()]).unwrap_err().code, "E_NATIVE_INVALID_LIB");
    }

    #[test]
    fn link_inputs_refuse_flag_shaped_libraries_and_missing_objects() {
        let bad_lib = NativeLinkInputs { libs: vec!["-Wl,--evil".into()], ..NativeLinkInputs::default() };
        assert_eq!(bad_lib.link_flags().unwrap_err().code, "E_NATIVE_INVALID_LIB");
        let missing = NativeLinkInputs { objects: vec![PathBuf::from("/nonexistent/ker/x.o")], ..NativeLinkInputs::default() };
        assert_eq!(missing.link_flags().unwrap_err().code, "E_NATIVE_LINK");
        let ok = NativeLinkInputs { lib_dirs: vec![PathBuf::from("/usr/lib")], libs: vec!["m".into(), "sqlite3".into()], ..NativeLinkInputs::default() };
        let flags: Vec<String> = ok.link_flags().unwrap().into_iter().map(|f| f.to_string_lossy().to_string()).collect();
        assert_eq!(flags, vec!["-L/usr/lib", "-lm", "-lsqlite3"]);
    }
}
