//! v0.4 package and tooling commands of the `ker` binary: `new`, `init`,
//! `doc`, `lsp` / `kerd`, and package-directory forms of `check`, `build`,
//! `run`, `test`, `hash`, `graph`, `iface`, `query` and `audit`.
//!
//! A command works on a package when its path argument is a directory with
//! a `ker.toml`, or when it has no path argument and the current directory
//! has one. Single-file behaviour is unchanged.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};

use super::{exit_ok, header, Opts, RunDir};
use crate::driver::CheckOptions;
use crate::pkg::kiface::CheckMode;
use crate::driver::Checked;
use crate::ide::docgen::{self, DocModule, DocTest, DocTestStatus};
use crate::json::Json;
use crate::native::NativeOptions;
use crate::pkg::cache::{HermeticTestKey, TestCache};
use crate::pkg::hash::{hash_package_with_numerical, HashEngine, PackageScope};
use crate::pkg::kiface::{extract_package_kiface, BuildCoordinator, WorkspaceBuild};
use crate::pkg::manifest::{ker_init, ker_new, ScaffoldKind, MANIFEST_FILE};
use crate::pkg::PkgError;
use crate::resolve::DefKind;

/// The package root a command addresses, if any: `path` when it is a
/// directory with a `ker.toml`; with no path, the current directory when it
/// has one.
pub(super) fn package_root(path: Option<&str>) -> Option<PathBuf> {
    match path {
        Some(p) => {
            let dir = Path::new(p);
            (dir.is_dir() && dir.join(MANIFEST_FILE).is_file()).then(|| dir.to_path_buf())
        }
        None => Path::new(MANIFEST_FILE).is_file().then(|| PathBuf::from(".")),
    }
}

/// A directory argument without a `ker.toml`: a clear error instead of an
/// I/O error from reading a directory as a file.
pub(super) fn not_a_package(path: Option<&str>, err: &mut dyn Write) -> Option<i32> {
    let p = path?;
    if Path::new(p).is_dir() {
        let _ = writeln!(err, "error: `{}` is a directory without a {} (not a Ker package)\nhint: run `ker init` there to make it one, or pass a .ker file.", p, MANIFEST_FILE);
        return Some(2);
    }
    None
}

fn target_dir(opts: &Opts, root: &Path) -> PathBuf {
    if let Some(t) = opts.value("--target-dir") {
        return PathBuf::from(t);
    }
    if let Ok(t) = std::env::var("KER_TARGET_DIR") {
        if !t.is_empty() {
            return PathBuf::from(t);
        }
    }
    root.join("target")
}

fn pkg_err(err: &mut dyn Write, e: &PkgError) -> i32 {
    let msg: Vec<String> = e.message.lines().map(|l| crate::diag::escape_controls(l).to_string()).collect();
    let _ = writeln!(err, "error[{}]: {}", e.code, msg.join("\n"));
    if let Some(file) = &e.file {
        let at = if e.line > 0 { format!("{}:{}:{}", file, e.line, e.col) } else { file.clone() };
        let _ = writeln!(err, "  --> {}", crate::diag::escape_controls(&at));
    }
    match e.code {
        "E_IO" => 2,
        _ => 1,
    }
}

/// F-M4: the protocol-2 JSON envelope of a package-level failure (a
/// manifest, lock, caps, trust or build error before any source report).
fn pkg_err_json(tool: &str, root: &Path, e: &PkgError) -> Json {
    let mut diag = Json::obj().with("code", e.code).with("severity", "error").with("message", e.message.as_str());
    if let Some(f) = &e.file {
        diag = diag.with("file", f.as_str()).with("line", e.line).with("col", e.col);
    }
    let mut doc = Json::obj()
        .with("schema_version", 1i64)
        .with("protocol", crate::json::PROTOCOL_VERSION)
        .with("tool", tool)
        .with("tool_version", crate::pkg::TOOL_VERSION)
        .with("package_dir", root.display().to_string())
        .with("ok", false)
        .with("phase", "package")
        .with("code", e.code)
        .with("error", e.message.as_str())
        .with("error_count", 1i64)
        .with("diagnostics", Json::Array(vec![diag]));
    if tool == "ker test" {
        doc = doc.with("passed", 0i64).with("failed", 0i64).with("setup_error", Json::Null).with("tests", Json::Array(Vec::new()));
    }
    doc
}

/// Report a package-level failure: the JSON envelope on stdout under
/// `--json`, and the rendered error on stderr.
fn pkg_fail(opts: &Opts, tool: &str, root: &Path, e: &PkgError, out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    if opts.has("--json") {
        let _ = writeln!(out, "{}", pkg_err_json(tool, root, e).to_pretty());
    }
    pkg_err(err, e)
}

fn pkg_header(tool: &str, c: &Checked, scope: &PackageScope) -> Json {
    header(tool, c).with("package", scope.name.as_str())
}

/// Lock the full graph without compiling code or changing capability grants.
pub(super) fn cmd_lock(opts: &Opts, out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    use crate::pkg::lock::{reconcile_workspace, resolve_workspace, ResolveOptions, LOCK_FILE};
    let root = Path::new(opts.file(0).unwrap_or("."));
    if !root.join(MANIFEST_FILE).is_file() {
        let _ = writeln!(err, "error: expected a package directory with {} at {}", MANIFEST_FILE, root.display());
        return 2;
    }
    let resolve = if opts.has("--update") { resolve_workspace } else { reconcile_workspace };
    let options = ResolveOptions { include_dev: true, git_cache: opts.value("--git-cache").map(PathBuf::from) };
    let graph = match resolve(root, &options) {
        Ok(graph) => graph,
        Err(e) => return pkg_err(err, &e),
    };
    if let Err(e) = graph.to_lockfile().write(root) {
        return pkg_err(err, &e);
    }
    let _ = writeln!(out, "locked {} package(s) in {}", graph.packages.len(), root.join(LOCK_FILE).display());
    0
}

/// Commands that take a package directory.
pub(super) const PACKAGE_COMMANDS: &[&str] = &["check", "build", "run", "test", "hash", "graph", "iface", "query", "audit"];

/// A8/F-L7: the root package's check profile for `cmd`, as in single-file
/// mode: `check` takes `--strict` and `--release`, `build` `--release`, and
/// every command `--contracts`.
fn package_mode(cmd: &str, opts: &Opts, err: &mut dyn Write) -> Result<CheckMode, i32> {
    let verify_proved = super::contracts_verify_proved(opts, err)?;
    let copts = CheckOptions {
        // `ker test --release` runs the tests under the release profile
        // (and keys their cached passes by it; Astra rc2 L13).
        release: matches!(cmd, "check" | "build" | "test") && opts.has("--release"),
        strict: cmd == "check" && opts.has("--strict"),
        contracts_verify_proved: verify_proved,
        shared_exports: false,
    };
    Ok(CheckMode { include_tests: cmd == "test", opts: copts })
}

/// v0.8 `ker build --emit-stablehlo PACKAGE_DIR`: the root package's
/// `@kernel` functions as StableHLO MLIR.
pub(super) fn package_stablehlo(opts: &Opts, root: &Path, out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    let tool = "ker build";
    let pinned_out = match super::pin_stablehlo_target(opts, err) {
        Ok(p) => p,
        Err(code) => return code,
    };
    let mut coord = BuildCoordinator::new(&target_dir(opts, root));
    coord.resolve.git_cache = opts.value("--git-cache").map(PathBuf::from);
    coord.root_mode = match package_mode("build", opts, err) {
        Ok(m) => m,
        Err(code) => return code,
    };
    let (_wb, mut c, scope) = match coord.check_root(root) {
        Ok(x) => x,
        Err(e) => return pkg_fail(opts, tool, root, &e, out, err),
    };
    super::cmd_emit_stablehlo(&mut c, opts, Some((scope.name.as_str(), &scope.modules)), pinned_out.as_ref(), out, err)
}

/// Run `cmd` on the package at `root`.
pub(super) fn package_command(cmd: &str, opts: &Opts, root: &Path, out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    let tool = format!("ker {}", cmd);
    let mut coord = BuildCoordinator::new(&target_dir(opts, root));
    coord.resolve.git_cache = opts.value("--git-cache").map(PathBuf::from);
    coord.root_mode = match package_mode(cmd, opts, err) {
        Ok(m) => m,
        Err(code) => return code,
    };
    // A16/F-H3: `ker test` loads `tests/**` and the dev-dependencies;
    // `ker audit` lists the dev-dependencies' capabilities too (rc5).
    coord.resolve.include_dev = matches!(cmd, "test" | "audit");
    // v0.6: `ker audit` is the review before a grant, so it lists ungranted
    // and stale grants instead of refusing them (it runs no package code).
    coord.review_grants = cmd == "audit";
    if cmd == "build" || (cmd == "run" && super::wants_native(opts)) {
        return native_package(cmd, opts, root, &mut coord, out, err);
    }
    let (wb, mut c, scope) = match coord.check_root(root) {
        Ok(x) => x,
        Err(e) => return pkg_fail(opts, &tool, root, &e, out, err),
    };
    let json = opts.has("--json");
    let not_ok = |c: &Checked, out: &mut dyn Write, err: &mut dyn Write| {
        if json {
            let _ = writeln!(out, "{}", c.report_json().with("tool", tool.as_str()).with("tool_version", crate::pkg::TOOL_VERSION).with("package", scope.name.as_str()).to_pretty());
        }
        let _ = write!(err, "{}", c.render());
        1
    };
    match cmd {
        "check" => super::report_check(&mut c, opts, out),
        "hash" => {
            if !c.ok() {
                return not_ok(&c, out, err);
            }
            let numerical = wb.graph.packages.get(&wb.graph.root).map(|p| p.manifest.numerical).unwrap_or_default();
            let rep = hash_package_with_numerical(&c, &scope, numerical);
            if json {
                let doc = pkg_header("ker hash", &c, &scope).with("hashes", rep.to_json());
                let _ = writeln!(out, "{}", doc.to_pretty());
            } else {
                let _ = writeln!(out, "package {}  abi {}  semantic {}", rep.package, &rep.abi_iface_hash, &rep.semantic_dep_hash);
                for d in &rep.defs {
                    let _ = writeln!(out, "{:<10} {:<32} ast {}  abi {}  sem {}", d.kind, d.qualified, short(&d.tiers.ast_def_hash), short(&d.tiers.abi_iface_hash), short(&d.tiers.semantic_dep_hash));
                }
            }
            0
        }
        "graph" => {
            let _ = write!(out, "{}", package_graph(&wb, &c, &scope, json));
            exit_ok(&c)
        }
        "iface" => {
            if !c.ok() {
                return not_ok(&c, out, err);
            }
            let k = match extract_package_kiface(&c, &scope, &wb.graph.packages[&wb.graph.root]) {
                Ok(k) => k,
                Err(e) => return pkg_fail(opts, &tool, root, &e, out, err),
            };
            if json {
                let doc = pkg_header("ker iface", &c, &scope).with("kiface", k.to_json());
                let _ = writeln!(out, "{}", doc.to_pretty());
            } else {
                let _ = writeln!(out, "// package {} (edition {}), abi {}", scope.name, k.edition, k.abi_iface_hash);
                if let Some(n) = &k.native {
                    let _ = writeln!(out, "// native: NativeFFI {}", n.digest);
                }
                for t in &k.trusted {
                    let _ = writeln!(out, "// trusted: {} (symbol {}, thread_safe {})", t.wrapper, t.symbol, t.thread_safe);
                }
                let _ = write!(out, "{}", crate::tools::iface(&c));
            }
            0
        }
        "audit" => {
            let mut a = crate::tools::audit(&c);
            if let Some(p) = wb.graph.packages.get(&wb.graph.root) {
                a.numerical.backend = p.manifest.numerical.as_str().to_string();
            }
            // Fable rc3 Medium: the header names this toolchain's version,
            // and each dependency's required and granted capabilities are
            // listed.
            a.tool_version = crate::pkg::TOOL_VERSION.to_string();
            let deps = match dependency_caps(&wb) {
                Ok(d) => d,
                Err(e) => return pkg_fail(opts, &tool, root, &e, out, err),
            };
            // v0.6: the root's own `[native]` table (its C code needs no
            // grant: it is the package being built).
            let root_native = wb.graph.packages.get(&wb.graph.root).and_then(|p| NativeAudit::of(p, None));
            if json {
                let rows: Vec<Json> = deps.iter().map(DepCaps::to_json).collect();
                let doc = a
                    .to_json()
                    .with("tool_version", crate::pkg::TOOL_VERSION)
                    .with("package", scope.name.as_str())
                    .with("native", root_native.as_ref().map(NativeAudit::to_json).unwrap_or(Json::Null))
                    .with("dependencies", Json::Array(rows));
                let _ = writeln!(out, "{}", doc.to_pretty());
            } else {
                let _ = write!(out, "{}", a.render());
                if let Some(n) = &root_native {
                    let _ = write!(out, "\nnative (root package {}):\n{}", scope.name, n.render("  "));
                }
                let _ = write!(out, "{}", render_dependency_caps(&deps));
            }
            exit_ok(&c)
        }
        "query" => {
            let Some(q) = opts.file(0) else { return super::usage(err) };
            super::run_query(&c, q, Some(&scope.name), json, out, err)
        }
        "run" => {
            if !c.ok() {
                let _ = write!(err, "{}", c.render());
                let _ = writeln!(err, "{} error(s); nothing was run.", c.errors().count());
                return 1;
            }
            let policy = match crate::pkg::scope::ScopePolicy::for_graph(&wb.graph) {
                Ok(p) => p,
                Err(e) => return pkg_fail(opts, &tool, root, &e, out, err),
            };
            let p = match crate::pkg::scope::lower_confined(&c, &policy, c.opts.release, c.opts.contracts_verify_proved, &[]) {
                Ok(p) => p,
                Err(diags) => {
                    for d in diags {
                        let _ = writeln!(err, "{}", d.render(&c.sources));
                    }
                    return 1;
                }
            };
            // A run that calls `extern "C"` code runs natively; the
            // evaluator (`--eval`, traces) cannot call C.
            if let Some(x) = crate::ffi::runs_extern(&p, &p.runs(&p.run_roots())) {
                if opts.has("--eval") || opts.value("--record").is_some() || opts.value("--replay").is_some() {
                    let _ = writeln!(err, "error[{}", crate::ffi::eval_foreign_message(x).replacen(": ", "]: ", 1));
                    return 2;
                }
                return native_package(cmd, opts, root, &mut coord, out, err);
            }
            super::cmd_run(&c, &p, opts, err)
        }
        "test" => package_test(opts, root, &mut coord, &wb, &c, &scope, out, err),
        _ => super::usage(err),
    }
}

/// One dependency's capabilities in `ker audit`: what its `.kiface` says
/// it can exercise, and what the root's `ker.caps` grants it.
struct DepCaps {
    name: String,
    version: String,
    digest: String,
    /// A `[dev-dependencies]` entry of the root (only `ker test` links it).
    dev: bool,
    required: Vec<String>,
    /// `None`: no grant for this dependency in `ker.caps`.
    granted: Option<Vec<String>>,
    /// The grant pins the dependency's current digest.
    grant_current: bool,
    /// `None`: the grant does not limit the directories; an empty list allows none.
    read_dirs: Option<Vec<String>>,
    write_dirs: Option<Vec<String>>,
    net_hosts: Vec<String>,
    env_vars: Vec<String>,
    devices: Vec<String>,
    required_devices: Vec<String>,
    /// v0.6: the dependency's `[native]` table, when it declares anything.
    native: Option<NativeAudit>,
}

impl DepCaps {
    fn to_json(&self) -> Json {
        Json::obj()
            .with("name", self.name.as_str())
            .with("version", self.version.as_str())
            .with("digest", self.digest.as_str())
            .with("dev", self.dev)
            .with("required", self.required.clone())
            .with("granted", self.granted.clone().map(Json::from).unwrap_or(Json::Null))
            .with("grant_digest_current", self.grant_current)
            .with("read_dirs", self.read_dirs.clone().map(Json::from).unwrap_or(Json::Null))
            .with("write_dirs", self.write_dirs.clone().map(Json::from).unwrap_or(Json::Null))
            .with("net_hosts", self.net_hosts.clone())
            .with("env_vars", self.env_vars.clone())
            .with("devices", self.devices.clone())
            .with("required_devices", self.required_devices.clone())
            .with("native", self.native.as_ref().map(NativeAudit::to_json).unwrap_or(Json::Null))
    }
}

/// A platform-specific `[native.<os>]` subtable in `ker audit` (v1.2).
struct NativePlatformAudit {
    c_sources: Vec<String>,
    include_dirs: Vec<String>,
    headers: Vec<String>,
    libs: Vec<String>,
    pkg_config: Vec<String>,
    frameworks: Vec<String>,
    homebrew: Vec<String>,
}

impl NativePlatformAudit {
    fn of(p: &crate::pkg::manifest::NativePlatformSpec) -> Self {
        Self {
            c_sources: p.c_sources.clone(),
            include_dirs: p.include_dirs.clone(),
            headers: p.headers.clone(),
            libs: p.libs.clone(),
            pkg_config: p.pkg_config.0.clone(),
            frameworks: p.frameworks.clone(),
            homebrew: p.homebrew.clone(),
        }
    }

    fn is_empty(&self) -> bool {
        self.c_sources.is_empty()
            && self.include_dirs.is_empty()
            && self.headers.is_empty()
            && self.libs.is_empty()
            && self.pkg_config.is_empty()
            && self.frameworks.is_empty()
            && self.homebrew.is_empty()
    }

    fn to_json(&self) -> Json {
        Json::obj()
            .with("c_sources", self.c_sources.clone())
            .with("include_dirs", self.include_dirs.clone())
            .with("headers", self.headers.clone())
            .with("libs", self.libs.clone())
            .with("pkg_config", self.pkg_config.clone())
            .with("frameworks", self.frameworks.clone())
            .with("homebrew", self.homebrew.clone())
    }

    fn render(&self, label: &str, indent: &str, include_macos_keys: bool) -> String {
        if self.is_empty() {
            return String::new();
        }
        let mut s = format!("{indent}{label}:\n");
        let sub = format!("{indent}  ");
        for (k, v) in [
            ("c_sources", &self.c_sources),
            ("include_dirs", &self.include_dirs),
            ("headers", &self.headers),
            ("libs", &self.libs),
            ("pkg_config", &self.pkg_config),
        ] {
            if !v.is_empty() {
                s.push_str(&format!("{sub}{k}: {}\n", v.join(", ")));
            }
        }
        if include_macos_keys {
            for (k, v) in [("frameworks", &self.frameworks), ("homebrew", &self.homebrew)] {
                if !v.is_empty() {
                    s.push_str(&format!("{sub}{k}: {}\n", v.join(", ")));
                }
            }
        }
        s
    }
}

/// A package's declarative `[native]` C packaging in `ker audit` (v0.6/v1.2):
/// what C it compiles and links (including `[native.macos]` and `[native.linux]`),
/// the digest the lockfile pins over those inputs, and whether the consumer
/// granted `NativeFFI`.
struct NativeAudit {
    c_sources: Vec<String>,
    include_dirs: Vec<String>,
    headers: Vec<String>,
    libs: Vec<String>,
    pkg_config: Vec<String>,
    macos: NativePlatformAudit,
    linux: NativePlatformAudit,
    native_digest: Option<String>,
    /// `None` for the root package (its own C code needs no grant);
    /// otherwise whether the root's `ker.caps` grants this dependency
    /// `NativeFFI` (at its current digest).
    native_ffi_granted: Option<bool>,
}

impl NativeAudit {
    fn of(p: &crate::pkg::lock::ResolvedPackage, native_ffi_granted: Option<bool>) -> Option<NativeAudit> {
        let spec = p.manifest.native.as_ref().filter(|n| n.requires_native_ffi())?;
        Some(NativeAudit {
            c_sources: spec.c_sources.clone(),
            include_dirs: spec.include_dirs.clone(),
            headers: spec.headers.clone(),
            libs: spec.libs.clone(),
            pkg_config: spec.pkg_config.0.clone(),
            macos: NativePlatformAudit::of(&spec.macos),
            linux: NativePlatformAudit::of(&spec.linux),
            native_digest: p.native_digest.clone(),
            native_ffi_granted,
        })
    }

    fn grant_text(&self) -> &'static str {
        match self.native_ffi_granted {
            None => "not needed (root package)",
            Some(true) => "granted",
            Some(false) => "NOT granted (add \"NativeFFI\" to this dependency's ker.caps grant)",
        }
    }

    fn to_json(&self) -> Json {
        Json::obj()
            .with("c_sources", self.c_sources.clone())
            .with("include_dirs", self.include_dirs.clone())
            .with("headers", self.headers.clone())
            .with("libs", self.libs.clone())
            .with("pkg_config", self.pkg_config.clone())
            .with("macos", self.macos.to_json())
            .with("linux", self.linux.to_json())
            .with("native_digest", self.native_digest.clone().map(Json::Str).unwrap_or(Json::Null))
            .with("requires", "NativeFFI")
            .with("native_ffi_granted", self.native_ffi_granted.map(Json::Bool).unwrap_or(Json::Null))
    }

    fn render(&self, indent: &str) -> String {
        let list = |v: &[String]| if v.is_empty() { "none".to_string() } else { v.join(", ") };
        let mut s = String::new();
        for (k, v) in [("c_sources", &self.c_sources), ("include_dirs", &self.include_dirs), ("headers", &self.headers), ("libs", &self.libs), ("pkg_config", &self.pkg_config)] {
            s.push_str(&format!("{indent}{k}: {}\n", list(v)));
        }
        s.push_str(&self.macos.render("macos", indent, true));
        s.push_str(&self.linux.render("linux", indent, false));
        s.push_str(&format!("{indent}native_digest: {}\n", self.native_digest.as_deref().unwrap_or("none")));
        s.push_str(&format!("{indent}NativeFFI: {}\n", self.grant_text()));
        s
    }
}

/// Every transitive dependency of the root, by name.
fn dependency_caps(wb: &WorkspaceBuild) -> Result<Vec<DepCaps>, PkgError> {
    use crate::pkg::caps::{CapsFile, CAPS_FILE};
    let root = &wb.graph.packages[&wb.graph.root];
    let caps = if root.dir.join(CAPS_FILE).is_file() { CapsFile::load(&root.dir)? } else { CapsFile::default() };
    let mut rows = Vec::new();
    for name in wb.graph.transitive_deps(&wb.graph.root) {
        let (Some(p), Some(b)) = (wb.graph.packages.get(&name), wb.get(&name)) else { continue };
        let required: Vec<String> = b.kiface.required_capabilities().iter().map(|c| c.as_str().to_string()).collect();
        let g = caps.grants.get(&name);
        let ffi = g.is_some_and(|g| g.dep_digest == p.digest && g.caps.contains(&crate::pkg::caps::Capability::NativeFFI));
        rows.push(DepCaps {
            native: NativeAudit::of(p, Some(ffi)),
            name: name.clone(),
            version: p.version.to_string(),
            digest: p.digest.clone(),
            dev: root.manifest.dev_dependencies.contains_key(&name) && !root.manifest.dependencies.contains_key(&name),
            required,
            granted: g.map(|g| g.caps.iter().map(|c| c.as_str().to_string()).collect()),
            grant_current: g.is_some_and(|g| g.dep_digest == p.digest),
            read_dirs: g.and_then(|g| g.read_dirs.clone()),
            write_dirs: g.and_then(|g| g.write_dirs.clone()),
            net_hosts: g.map(|g| g.net_hosts.clone()).unwrap_or_default(),
            env_vars: caps.env_vars(&name).to_vec(),
            devices: caps.grant_devices.get(&name).cloned().unwrap_or_default(),
            required_devices: b.kiface.devices.clone(),
        });
    }
    Ok(rows)
}

fn render_dependency_caps(deps: &[DepCaps]) -> String {
    if deps.is_empty() {
        return "\ndependencies: none\n".to_string();
    }
    let list = |v: &[String]| if v.is_empty() { "nothing".to_string() } else { v.join(", ") };
    let mut out = String::from("\ndependencies:\n");
    for d in deps {
        out.push_str(&format!("  {} {}{}\n", d.name, d.version, if d.dev { " [dev-dependencies]" } else { "" }));
        out.push_str(&format!("    requires: {}\n", list(&d.required)));
        if !d.required_devices.is_empty() {
            out.push_str(&format!("    required_devices: {}\n", crate::diag::escape_controls(&list(&d.required_devices))));
        }
        match &d.granted {
            None => out.push_str("    granted:  nothing (no ker.caps grant)\n"),
            Some(g) => {
                let stale = if d.grant_current { "" } else { " (grant pins another digest)" };
                out.push_str(&format!("    granted:  {}{}\n", list(g), stale));
                for (k, v) in [("read_dirs", &d.read_dirs), ("write_dirs", &d.write_dirs)] {
                    if let Some(v) = v {
                        out.push_str(&format!("    {}: {}\n", k, crate::diag::escape_controls(&list(v))));
                    }
                }
                for (k, v) in [("net_hosts", &d.net_hosts), ("env_vars", &d.env_vars), ("devices", &d.devices)] {
                    if !v.is_empty() {
                        out.push_str(&format!("    {}: {}\n", k, crate::diag::escape_controls(&list(v))));
                    }
                }
            }
        }
        if let Some(n) = &d.native {
            out.push_str("    native:\n");
            out.push_str(&n.render("      "));
        }
    }
    out
}

fn short(h: &str) -> &str {
    let h = h.strip_prefix("sha256:").unwrap_or(h);
    &h[..h.len().min(16)]
}

fn package_graph(wb: &WorkspaceBuild, c: &Checked, scope: &PackageScope, json: bool) -> String {
    let g = &wb.graph;
    if json {
        let pkgs: Vec<Json> = g
            .order
            .iter()
            .filter_map(|n| g.packages.get(n))
            .map(|p| Json::obj().with("name", p.name.as_str()).with("version", p.version.to_string()).with("deps", p.deps.clone()).with("root", p.name == g.root))
            .collect();
        let defs = super::graph_json(c);
        format!("{}\n", pkg_header("ker graph", c, scope).with("build_order", g.order.clone()).with("packages", Json::Array(pkgs)).with("definitions", defs).to_pretty())
    } else {
        let mut s = format!("workspace {} (build order: {})\n", g.root, g.order.join(" -> "));
        for n in &g.order {
            if let Some(p) = g.packages.get(n) {
                s.push_str(&format!("package {} {}{}\n", p.name, p.version, if p.deps.is_empty() { String::new() } else { format!("  -> {}", p.deps.join(", ")) }));
            }
        }
        s.push_str(&super::graph(c, false));
        s
    }
}

// ---------------------------------------------------------------------------
// native package build / run

fn native_package(cmd: &str, opts: &Opts, root: &Path, coord: &mut BuildCoordinator, out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    let opt = match super::opt_level(opts, err) {
        Ok(o) => o,
        Err(code) => return code,
    };
    let run_dir = if cmd == "run" {
        match RunDir::create("run") {
            Ok(d) => Some(d),
            Err(e) => {
                let _ = writeln!(err, "error: cannot create a temporary directory: {}", e);
                return 2;
            }
        }
    } else {
        None
    };
    let name = crate::pkg::manifest::load_manifest(root).map(|m| m.name).unwrap_or_else(|_| "main".to_string());
    let output = match (&run_dir, opts.value("--out")) {
        (Some(d), _) => d.path.join(&name),
        (None, Some(o)) => PathBuf::from(o),
        // `target/<pkg>/` holds the package's build state, so binaries go
        // to `target/bin/`.
        (None, None) => target_dir(opts, root).join("bin").join(&name),
    };
    // rc2: `ker build PKG -o src/lib.ker` must not overwrite a source.
    for t in [output.clone(), { let mut p = output.as_os_str().to_os_string(); p.push(".c"); PathBuf::from(p) }] {
        if run_dir.is_none() && super::clobbers_source(&t) {
            let _ = writeln!(err, "error: the build output `{}` would overwrite a source file.
hint: choose another output with `-o PATH`.", t.display());
            return 2;
        }
    }
    // Fable rc2 High: never create `target/bin` (or anything else) through
    // a symlinked `target` or `target/bin`.
    let target = target_dir(opts, root);
    for p in [Some(target.as_path()), output.parent()].into_iter().flatten() {
        if let Err(e) = crate::pkg::guard_no_symlinks(&target, p) {
            return pkg_fail(opts, &format!("ker {}", cmd), root, &e, out, err);
        }
    }
    if run_dir.is_none() {
        if let Err(e) = crate::fs_atomic::PinnedOutputTarget::pin_or_create(
            &output,
            "build outputs are never written through a symlink",
        ) {
            return pkg_fail(opts, &format!("ker {}", cmd), root, &e.into_pkg_error(), out, err);
        }
    }
    let numerical = crate::pkg::manifest::load_manifest(root).map(|m| m.numerical).unwrap_or_default();
    let nopts = NativeOptions { output, opt_level: opt, reuse: !opts.has("--no-reuse"), sanitize: opts.has("--asan"), stats: opts.has("--stats"), keep_c: opts.has("--keep-c"), numerical, ..NativeOptions::default() };
    let nb = match coord.build_native(root, &nopts) {
        Ok(nb) => nb,
        Err(e) => return pkg_fail(opts, &format!("ker {}", cmd), root, &e, out, err),
    };
    if cmd == "run" {
        let Some(bin) = &nb.binary else {
            let _ = writeln!(err, "error: package `{}` is a library (no src/main.ker), so there is nothing to run", nb.workspace.graph.root);
            return 1;
        };
        for w in &bin.warnings {
            let _ = writeln!(err, "warning: {}", w);
        }
        let status = std::process::Command::new(&bin.binary_path).args(&opts.passthrough).status();
        drop(run_dir);
        return match status {
            Ok(s) => super::exit_code(s),
            Err(e) => {
                let _ = writeln!(err, "error: cannot run the native binary: {}", e);
                2
            }
        };
    }
    let rebuilt = nb.objects.iter().filter(|o| o.compiled).count();
    if opts.has("--json") {
        let objects: Vec<Json> = nb.objects.iter().map(|o| Json::obj().with("package", o.name.as_str()).with("object", o.object_path.display().to_string()).with("compiled", o.compiled).with("symbols", o.manifest.symbols.len())).collect();
        let doc = Json::obj()
            .with("schema_version", 1i64)
            .with("protocol", crate::json::PROTOCOL_VERSION)
            .with("tool", "ker build")
            .with("tool_version", crate::pkg::TOOL_VERSION)
            .with("package", nb.workspace.graph.root.as_str())
            .with("ok", true)
            .with("profile", nb.profile.as_str())
            .with("build_order", nb.workspace.graph.order.clone())
            .with("objects", Json::Array(objects))
            .with("objects_compiled", rebuilt)
            .with("binary", nb.binary.as_ref().map(|b| Json::from(b.binary_path.display().to_string())).unwrap_or(Json::Null))
            .with("linked_symbols", nb.binary.as_ref().map(|b| Json::from(b.imported.clone())).unwrap_or(Json::Null))
            .with("client_object_reused", nb.binary.as_ref().map(|b| Json::from(b.client_object_reused)).unwrap_or(Json::Null));
        let _ = writeln!(out, "{}", doc.to_pretty());
        return 0;
    }
    match &nb.binary {
        Some(b) => {
            for w in &b.warnings {
                let _ = writeln!(err, "warning: {}", w);
            }
            let _ = writeln!(out, "built {} (package {}: {} object(s), {} compiled, {} symbol(s) linked, {} ms)", b.binary_path.display(), nb.workspace.graph.root, nb.objects.len(), rebuilt, b.imported.len(), b.compile_ms);
        }
        None => {
            let obj = nb.objects.last().map(|o| o.object_path.display().to_string()).unwrap_or_default();
            let _ = writeln!(out, "built library {} (package {}: {} object(s), {} compiled)", obj, nb.workspace.graph.root, nb.objects.len(), rebuilt);
        }
    }
    0
}

// ---------------------------------------------------------------------------
// ker test with the hermetic cache

/// The `semantic_dep_hash` key field of one test: its Tier 3 hash plus the
/// Tier 1 (`ast_def_hash`) of every user definition it reaches. Tier 3
/// alone tracks what *compiling* a definition consumes, so a callee's body
/// edit that keeps its ABI would leave it unchanged; a test's result depends
/// on that body, so every reachable body is part of the key. Reachability
/// follows the dispatch graph (A2/F-B4: a trait method call reaches the impl
/// method it resolves to), and every user `impl` body is included, since
/// implicit dispatch (`==`, `show`, interpolation) leaves no edge. Standard
/// library definitions are covered by `compiler_build_id`.
fn test_behaviour_hash(engine: &mut HashEngine, c: &Checked, test: crate::resolve::DefId) -> String {
    let r = &c.resolved;
    let g = r.graph_with_dispatch();
    let mut seen = std::collections::BTreeSet::new();
    let mut work = vec![test];
    for d in &r.defs {
        if !d.is_std && matches!(d.kind, DefKind::Impl | DefKind::ImplMethod) && seen.insert(d.id) {
            work.push(d.id);
        }
    }
    while let Some(d) = work.pop() {
        for &dep in g.deps(d) {
            if !r.def(dep).is_std && seen.insert(dep) {
                work.push(dep);
            }
        }
    }
    let mut parts: Vec<(String, String)> = seen.iter().map(|d| (format!("{}:{}", r.def(*d).kind.as_str(), r.def(*d).qualified), engine.ast_def_hash(*d))).collect();
    parts.sort();
    let mut text = format!("ker-test-behaviour v2\n{}\n", engine.semantic_dep_hash(test));
    for (k, h) in parts {
        text.push_str(&format!("{}={}\n", k, h));
    }
    format!("sha256:{}", crate::sha256::sha256_hex(text.as_bytes()))
}

/// All native tests link the workspace's C objects in dependency order.
/// The manifest digests pin declared inputs, but host resolution can change
/// independently (in particular, pkg-config can return different defines).
/// Returns the compiler profile, the digest of the linked C inputs, and the
/// parts of the run environment foreign code can observe.
fn native_test_profile(coord: &mut BuildCoordinator, wb: &WorkspaceBuild, c: &Checked, scope: &PackageScope, opts: &NativeOptions, program: &crate::core_ir::Program, root: &Path) -> Result<(String, String, Vec<String>), crate::native::NativeError> {
    use crate::native::link;
    let cc = link::object_profile(opts)?;
    let profile = format!("{}:{}", cc, opts.numerical.as_str());
    let lowering = crate::pkg::kiface::LoweringProfile::of(&coord.root_mode.opts);
    let object_dir = format!("{}-{}", cc, lowering.tag());
    let (_, digest) = coord.prepare_native_c(wb, c, scope, opts, &object_dir)
        .map_err(|e| crate::native::NativeError::new(e.code, e.message))?;
    let mut inputs = crate::pkg::HashBuf::new("ker.native-test-inputs/v3");
    inputs.str(&digest);
    if let Some(dir) = crate::native::device_runtime(program)? {
        let (_, digest) = link::device_runtime_inputs(&dir)?;
        inputs.str(&digest);
    }
    // C code may open paths relative to the working directory, which is
    // keyed relative to the package root so that moving the checkout keeps
    // the key, and the loader variables say which shared libraries and
    // frameworks it finds or preloads.
    let mut env = vec![format!("cwd={}", cwd_from(root))];
    for var in [
        "DYLD_LIBRARY_PATH",
        "DYLD_FALLBACK_LIBRARY_PATH",
        "DYLD_INSERT_LIBRARIES",
        "DYLD_FRAMEWORK_PATH",
        "DYLD_FALLBACK_FRAMEWORK_PATH",
        "LD_LIBRARY_PATH",
        "LD_PRELOAD",
    ] {
        if let Ok(v) = std::env::var(var) {
            env.push(format!("{var}={v}"));
        }
    }
    Ok((profile, inputs.digest(), env))
}

/// The working directory as a path from the package root: `./sub` inside
/// it, `../..` above it, and absolute only when it is neither.
fn cwd_from(root: &Path) -> String {
    let Ok(cwd) = std::env::current_dir() else { return String::new() };
    let cwd = cwd.canonicalize().unwrap_or(cwd);
    let root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    if let Ok(inside) = cwd.strip_prefix(&root) {
        format!("./{}", inside.display())
    } else if let Ok(below) = root.strip_prefix(&cwd) {
        "../".repeat(below.components().count())
    } else {
        cwd.display().to_string()
    }
}

/// Set for a native `test` (not an `itest`): the runtime then refuses to open
/// directories, as the evaluator's test host does.
const HERMETIC_TEST_ENV: &str = "KER_HERMETIC_TEST";

/// v1.2 Wave 3: build and run one test natively (it reaches `extern "C"`
/// code, which the evaluator cannot call). The binary's output goes to
/// `err`, as an evaluator `itest`'s does; a trap or any other non-zero exit
/// fails the test.
fn run_native_test(opts: &NativeOptions, root: &Path, coord: &mut BuildCoordinator, t: &crate::core_ir::TestDef, ident: &(String, String), itest: bool, err: &mut dyn Write) -> crate::eval::TestOutcome {
    let fail_as = |category: crate::eval::TrapCategory, code: &str, message: String| crate::eval::TestOutcome {
        kind: crate::eval::TestKind::Test,
        name: t.name.clone(),
        passed: false,
        source: t.source,
        span: t.span,
        samples_run: 0,
        error: Some(crate::eval::EvalError { category, code: code.to_string(), message, source: Some(t.source), span: Some(t.span), is_unhandled_throw: false }),
        counterexample: None,
        law: None,
        law_status: None,
    };
    let fail = |code: &str, message: String| fail_as(crate::eval::TrapCategory::Internal, code, message);
    let dir = match RunDir::create("test") {
        Ok(d) => d,
        Err(e) => return fail("E_IO", format!("cannot create a temporary directory: {e}")),
    };
    let nopts = NativeOptions { output: dir.path.join("test"), ..opts.clone() };
    let nb = match coord.build_native_test(root, &nopts, ident) {
        Ok(nb) => nb,
        Err(e) => return fail(e.code, format!("building the native test failed: {}", e.message)),
    };
    let Some(bin) = nb.binary else { return fail("E_NATIVE_BUILD", "the native test produced no binary".into()) };
    let mut cmd = std::process::Command::new(&bin.binary_path);
    if itest {
        cmd.env_remove(HERMETIC_TEST_ENV);
    } else {
        cmd.env(HERMETIC_TEST_ENV, "1");
    }
    let output = match cmd.output() {
        Ok(o) => o,
        Err(e) => return fail("E_IO", format!("cannot run the native test: {e}")),
    };
    let _ = err.write_all(&output.stdout);
    let _ = err.write_all(&output.stderr);
    if output.status.success() {
        return crate::eval::TestOutcome { passed: true, error: None, ..fail("", String::new()) };
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    let last = stderr.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("").trim().to_string();
    let why = match output.status.code() {
        Some(c) => format!("exit status {c}"),
        None => "killed by a signal".to_string(),
    };
    let message = if last.is_empty() { format!("the native test failed ({why})") } else { format!("{last} ({why})") };
    fail_as(native_trap_category(&last), "E_NATIVE_TEST_FAILED", message)
}

/// The report category of a native trap message (`bounds: array index`,
/// `contract assert: ...`); any other failure stays `internal`.
fn native_trap_category(msg: &str) -> crate::eval::TrapCategory {
    use crate::core_ir::ContractKind as K;
    use crate::eval::TrapCategory as T;
    match msg.split(':').next().unwrap_or("").trim() {
        "arithmetic" => T::Arithmetic,
        "bounds" => T::Bounds,
        "conversion" => T::Conversion,
        "key" => T::Key,
        "panic" => T::Panic,
        "contract requires" => T::Contract(K::Requires),
        "contract ensures" => T::Contract(K::Ensures),
        "contract assert" => T::Contract(K::Assert),
        "contract decreases" => T::Contract(K::Decreases),
        "contract invariant" => T::Contract(K::Invariant),
        _ => T::Internal,
    }
}

/// `ker test` on a package: its tests and properties under `src/**` and
/// `tests/**`, each identified by `(module source, name)` (A3), with passing
/// hermetic results cached (section 2.3). `itest`s run on the real host
/// under the root's `ker.caps` and are never cached or skipped (A14).
#[allow(clippy::too_many_arguments)]
fn package_test(opts: &Opts, root: &Path, coord: &mut BuildCoordinator, wb: &WorkspaceBuild, c: &Checked, scope: &PackageScope, out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    let json = opts.has("--json");
    if !c.ok() {
        if json {
            let _ = writeln!(out, "{}", super::test_compile_failure_json(c, "check", &c.diagnostics).to_pretty());
        } else {
            let _ = write!(err, "{}", c.render());
        }
        return 1;
    }
    let policy = match crate::pkg::scope::ScopePolicy::for_graph(&wb.graph) {
        Ok(p) => p,
        Err(e) => return pkg_fail(opts, "ker test", root, &e, out, err),
    };
    let p = match crate::pkg::scope::lower_confined(c, &policy, c.opts.release, c.opts.contracts_verify_proved, &[]) {
        Ok(p) => p,
        Err(diags) => {
            if json {
                let _ = writeln!(out, "{}", super::test_compile_failure_json(c, "lower", &diags).to_pretty());
            } else {
                for d in diags {
                    let _ = writeln!(err, "{}", d.render(&c.sources));
                }
            }
            return 1;
        }
    };
    let (seed, samples) = match super::test_numbers(opts, err) {
        Ok(n) => n,
        Err(code) => return code,
    };
    if let Some(code) = super::test_hole_gate(c, &p, &root.display().to_string(), json, out, err) {
        return code;
    }
    let mut native_tests: Vec<((String, String), bool)> = Vec::new();
    let nopts = NativeOptions { sanitize: opts.has("--asan"), numerical: wb.graph.packages[&wb.graph.root].manifest.numerical, ..NativeOptions::default() };
    let native_profile = std::cell::OnceCell::new();
    let use_cache = !opts.has("--no-cache");
    let mut topts = crate::eval::TestOptions {
        seed,
        samples,
        filter: opts.value("--filter").map(str::to_string),
        exact: opts.has("--exact"),
        in_source: opts.value("--in").map(str::to_string),
        file: Some(root.display().to_string()),
        live_itests: true,
        // Only the root package's own tests, properties and `itest`s
        // (`src/**`, `tests/**`) run. A dependency's tests run under
        // `ker test` of that dependency, never here, so its `itest` cannot
        // perform `Console` or `Clock` unchecked in a client.
        source_prefixes: vec![format!("pkg:{}/", scope.name)],
        release: c.opts.release,
        contracts_verify_proved: c.opts.contracts_verify_proved,
        ..crate::eval::TestOptions::default()
    };
    if let Some(code) = super::test_source_gate(c, &p, &topts, json, out, err) {
        return code;
    }
    let contract_mode = if c.opts.contracts_verify_proved { "verify-proved" } else { "default" };
    let profile = if c.opts.release { "release" } else { "debug" };
    let caps_scope = if policy.packages.is_empty() { String::new() } else { policy.digest() };
    let mem_limit: Vec<String> = std::env::var("KER_MEM_LIMIT_MB").ok().map(|v| format!("KER_MEM_LIMIT_MB={}", v.trim())).into_iter().collect();
    // The package's tests and properties by identity (module and name, which
    // resolution keeps unique), with their cache key.
    let mut engine = HashEngine::new(c);
    let mut keys: BTreeMap<(String, String), (HermeticTestKey, bool)> = BTreeMap::new();
    let defs: Vec<_> = c.resolved.defs.iter().filter(|d| !d.is_std && matches!(d.kind, DefKind::Test | DefKind::Prop) && scope.modules.contains(&d.module)).map(|d| (d.id, d.source, d.name.clone(), d.kind)).collect();
    for (id, source, name, kind) in defs {
        let file = c.sources.get(source);
        if !topts.selects(&file.name, &name) {
            continue;
        }
        let ident = (file.name.clone(), name);
        // Classify before cache lookup, by what the test runs (only when the
        // program calls C or opens a device). Only ordinary tests have a
        // native entry point. A property needs the evaluator's sampler and
        // shrinker.
        let src = source.0;
        let runs = match kind {
            _ if p.ffi.externs.is_empty() && !p.device.used => None,
            DefKind::Prop => p.props.iter().find(|x| x.source == src && x.name == ident.1).map(|x| p.prop_runs(x)),
            _ => p.tests.iter().find(|x| x.source == src && x.name == ident.1).map(|x| p.runs(&[x.func])),
        };
        let native = runs.as_ref().is_some_and(|runs| crate::ffi::runs_extern(&p, runs).is_some());
        if native && kind == DefKind::Prop {
            let lc = file.line_col(c.resolved.def(id).span.start);
            let e = PkgError::at(
                "E_NATIVE_PROPERTY_UNSUPPORTED", &file.name, lc.line, lc.col,
                format!("property {:?} reaches `extern \"C\"` code. Native property sampling, shrinking and replay are unsupported. Use a unit test for the foreign call.", ident.1),
            );
            return pkg_fail(opts, "ker test", root, &e, out, err);
        }
        // v1.1: a test on a live device is an itest (never cached); one on
        // the deterministic oracle keys on the accelerator ABI and digests.
        let (mut foreign_lib_digests, live_device) = runs.as_ref().map(|runs| crate::device_checks::test_device_key(&p, runs, &c.device_pins)).unwrap_or_default();
        let mut run_env = mem_limit.clone();
        let written_itest = matches!(&c.resolved.item(id).kind, crate::ast::ItemKind::Test(t) if t.itest);
        let is_itest = written_itest || live_device;
        if native {
            native_tests.push((ident.clone(), is_itest));
        }
        let backend = if native { "native" } else { "eval" };
        // Only selected cacheable native tests need a compiler probe. If
        // inputs cannot be resolved, skip both lookup and storage and let
        // the normal native build report its diagnostic for this test.
        let cc_profile = if native && use_cache && !is_itest {
            let Ok((profile, inputs, env)) = native_profile.get_or_init(|| native_test_profile(coord, wb, c, scope, &nopts, &p, root)) else { continue };
            foreign_lib_digests.push(inputs.clone());
            run_env.extend(env.iter().cloned());
            profile.as_str()
        } else {
            "none"
        };
        let key = HermeticTestKey {
            semantic_dep_hash: test_behaviour_hash(&mut engine, c, id),
            compiler_build_id: crate::pkg::compiler_build_id().to_string(),
            runtime_abi_hash: format!("{}:{}:{}", backend, crate::pkg::TOOL_VERSION, crate::pkg::compiler_build_id()),
            target_triple: format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS),
            backend: backend.to_string(),
            profile_opt_level: profile.to_string(),
            cc_id_and_flags_incl_sanitizers: cc_profile.to_string(),
            contract_mode: contract_mode.to_string(),
            caps_scope: caps_scope.clone(),
            run_env,
            foreign_lib_digests,
            fixture_digests: Vec::new(),
            seed,
            samples,
            is_itest,
        };
        keys.insert(ident, (key, is_itest));
    }
    if nopts.sanitize && native_tests.is_empty() {
        let e = PkgError::new("E_NO_NATIVE_TESTS", "`ker test --asan` requires a selected test that reaches C");
        return pkg_fail(opts, "ker test", root, &e, out, err);
    }
    let cache_dir = target_dir(opts, root).join("test-cache");
    if use_cache {
        if let Err(e) = crate::pkg::guard_no_symlinks(&target_dir(opts, root), &cache_dir) {
            return pkg_fail(opts, "ker test", root, &e, out, err);
        }
    }
    let mut cache = if use_cache {
        match TestCache::open(&cache_dir) {
            Ok(tc) => Some(tc),
            Err(e) => {
                let _ = writeln!(err, "warning: test cache unavailable ({}); running every test", e);
                None
            }
        }
    } else {
        None
    };
    let mut hits: Vec<((String, String), String)> = Vec::new();
    if let Some(tc) = cache.as_mut() {
        for (ident, (key, itest)) in &keys {
            if *itest {
                continue;
            }
            if let Ok(Some(r)) = tc.lookup(key) {
                if r.passed {
                    hits.push((ident.clone(), r.summary));
                }
            }
        }
    }
    // Native tests run below, not on the evaluator.
    topts.skip_ids = hits.iter().map(|(n, _)| n.clone()).chain(native_tests.iter().map(|(n, _)| n.clone())).collect();
    let mut report = crate::eval::run_tests(&p, &topts);
    if report.setup_error.is_none() {
        for (ident, itest) in &native_tests {
            let Some(t) = p.tests.iter().find(|t| crate::eval::test_identity(&p, t.source, &t.name) == *ident && topts.covers_source(&p, t.source)) else {
                let e = PkgError::new("E_NATIVE_BUILD", format!("missing native test entry for {:?}", ident.1));
                return pkg_fail(opts, "ker test", root, &e, out, err);
            };
            if hits.iter().any(|(h, _)| h == ident) {
                continue;
            }
            report.outcomes.push(run_native_test(&nopts, root, coord, t, ident, *itest, err));
        }
    }
    let mut stored = 0usize;
    let mut itest_ran = 0usize;
    for o in &report.outcomes {
        let ident = crate::eval::test_identity(&p, o.source, &o.name);
        if keys.get(&ident).is_some_and(|(_, itest)| *itest) {
            itest_ran += 1;
            continue;
        }
        if let Some((key, false)) = keys.get(&ident) {
            if o.passed {
                if let Some(tc) = cache.as_mut() {
                    let summary = if o.samples_run > 0 { format!("ok: {} samples", o.samples_run) } else { "ok".to_string() };
                    if tc.store(key, &crate::pkg::cache::CachedTestResult { passed: true, summary }).unwrap_or(false) {
                        stored += 1;
                    }
                }
            }
        }
    }
    let ran = report.outcomes.len();
    let failed = report.failed();
    if json {
        let cached: Vec<Json> = hits.iter().map(|((m, n), s)| Json::obj().with("name", n.as_str()).with("module", m.as_str()).with("status", "cached").with("summary", s.as_str())).collect();
        let doc = report
            .to_json(&p.sources, Some(&c.sources))
            .with("package", scope.name.as_str())
            .with("passed", report.passed() + hits.len())
            .with("cached_tests", Json::Array(cached))
            .with("cache", Json::obj().with("enabled", cache.is_some()).with("hits", hits.len()).with("ran", ran).with("stored", stored).with("itest_never_cached", itest_ran).with("key_fields", crate::pkg::cache::KEY_FIELDS.iter().map(|s| s.to_string()).collect::<Vec<_>>()));
        let _ = writeln!(out, "{}", doc.to_pretty());
    } else {
        // The evaluator's report, minus its header and result lines, with the
        // cache hits merged in.
        let rendered = report.render(&p.sources, Some(&c.sources));
        let body = rendered.split_once('\n').map(|(_, rest)| rest).unwrap_or("");
        let body = body.rfind("\nresult: ").map(|i| &body[..i]).unwrap_or(body);
        let _ = writeln!(out, "running {} test(s) from package {} (seed {}, {} samples per prop; {} cached)", ran + hits.len(), scope.name, seed, samples, hits.len());
        for ((m, n), s) in &hits {
            let module = if report.shared_names.contains(n) { format!(" in {}", m) } else { String::new() };
            let _ = writeln!(out, "  ok    test {:?}{} (cached: {})", n, module, s);
        }
        let _ = writeln!(out, "{}", body.trim_end_matches('\n'));
        if cache.is_some() {
            let _ = writeln!(out, "cache: {} hit(s), {} ran, {} itest (never cached)", hits.len(), ran, itest_ran);
        } else {
            let _ = writeln!(out, "cache: disabled (--no-cache), {} ran", ran);
        }
        let _ = writeln!(out, "result: {} passed ({} cached), {} failed", report.passed() + hits.len(), hits.len(), failed);
    }
    if failed == 0 && report.setup_error.is_none() {
        0
    } else {
        1
    }
}

// ---------------------------------------------------------------------------
// new / init

pub(super) fn cmd_new_init(cmd: &str, opts: &Opts, out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    let kind = if opts.has("--lib") { ScaffoldKind::Lib } else { ScaffoldKind::Bin };
    let res = if cmd == "new" {
        let Some(name) = opts.file(0) else {
            let _ = writeln!(err, "error: `ker new` needs a package name (`ker new <name> [--lib]`)");
            return 2;
        };
        let path = Path::new(name);
        let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let Some(base) = path.file_name().and_then(|s| s.to_str()) else {
            let _ = writeln!(err, "error: invalid package name `{}`", name);
            return 2;
        };
        ker_new(parent, base, kind)
    } else {
        // Canonicalized so `.` names the directory (the package name
        // defaults to its last component).
        let dir = Path::new(opts.file(0).unwrap_or("."));
        // Fable rc3 High: a symlinked package directory is refused before
        // canonicalization would follow it (the scaffold then checks
        // every path it writes beneath the directory).
        crate::pkg::guard_out_dir(dir, "`ker new` / `ker init` never write through a symlink").and_then(|()| {
            let dir = dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
            ker_init(&dir, opts.value("--name"), kind)
        })
    };
    match res {
        Ok(r) => {
            let what = if matches!(r.kind, ScaffoldKind::Lib) { "library" } else { "binary" };
            let _ = writeln!(out, "created {} package `{}` at {}", what, r.name, r.root.display());
            for f in &r.files {
                let _ = writeln!(out, "  {}", f);
            }
            0
        }
        Err(e) => pkg_err(err, &e),
    }
}

// ---------------------------------------------------------------------------
// doc

/// The fenced Ker examples of a Markdown file as doctests, with the
/// docgen fence parser (`~~~`, longer fences, attributes, unterminated
/// fences reported as failures).
pub fn markdown_doctests(file: &str, text: &str) -> Vec<DocTest> {
    docgen::markdown_doctests(file, text)
}

/// Why `ker doc` could not collect the documented modules: the exit code,
/// the human report (stderr) and, for `--json`, the protocol-2 envelope.
struct DocFail {
    code: i32,
    human: String,
    json: Json,
}

impl DocFail {
    /// A failure before any source was checked (unreadable file, malformed
    /// manifest, package error).
    fn setup(path: &str, code: i32, err_code: &str, message: String, human: String) -> DocFail {
        let diag = Json::obj().with("code", err_code).with("severity", "error").with("message", message.as_str()).with("file", path);
        let json = doc_envelope(false)
            .with("phase", "setup")
            .with("code", err_code)
            .with("error", message.as_str())
            .with("error_count", 1i64)
            .with("diagnostics", Json::Array(vec![diag]));
        DocFail { code, human, json }
    }

    fn pkg(path: &str, e: &PkgError) -> DocFail {
        let mut human = Vec::new();
        let code = pkg_err(&mut human, e);
        let mut f = DocFail::setup(path, code, e.code, e.message.clone(), String::from_utf8_lossy(&human).to_string());
        f.json = f.json.with("phase", "package");
        f
    }

    /// The documented sources do not type-check.
    fn check(c: &Checked) -> DocFail {
        let report = c.report_json();
        let diags = report.get("diagnostics").cloned().unwrap_or(Json::Array(Vec::new()));
        let n = c.errors().count();
        let json = doc_envelope(false)
            .with("phase", "check")
            .with("code", "E_DOC_CHECK_FAILED")
            .with("error", format!("the documented sources have {} error(s)", n))
            .with("error_count", n)
            .with("diagnostics", diags);
        DocFail { code: 1, human: c.render(), json }
    }
}

/// The common fields of every `ker doc --test --json` document.
fn doc_envelope(ok: bool) -> Json {
    Json::obj().with("schema_version", 1i64).with("protocol", crate::json::PROTOCOL_VERSION).with("tool", "ker doc --test").with("tool_version", crate::pkg::TOOL_VERSION).with("ok", ok)
}

/// The package a file belongs to: the nearest directory, from the file's
/// own upward, with a `ker.toml`.
fn enclosing_package(file: &Path) -> Option<PathBuf> {
    let abs = std::path::absolute(file).ok()?;
    let mut dir = abs.parent()?.to_path_buf();
    loop {
        if dir.join(MANIFEST_FILE).is_file() {
            return Some(dir);
        }
        if !dir.pop() {
            return None;
        }
    }
}

type DocLoader = Box<crate::driver::ModuleLoader<'static>>;

/// A snippet must check imports under the same policy as the documented code.
struct DocContext {
    loader: DocLoader,
    foreign: crate::ffi::ForeignPolicy,
    scope: Option<crate::pkg::scope::ScopePolicy>,
}

/// Check the package at `root` and return the checked root, its modules and
/// the loader its doctests compile against (its own modules and its
/// dependencies' `.kiface` templates).
fn package_doc_context(root: &Path, opts: &Opts) -> Result<(Checked, BTreeSet<usize>, DocLoader, crate::pkg::scope::ScopePolicy), PkgError> {
    let mut coord = BuildCoordinator::new(&target_dir(opts, root));
    coord.resolve.git_cache = opts.value("--git-cache").map(PathBuf::from);
    coord.check_root(root).and_then(|(wb, c, scope)| {
        let built: BTreeMap<String, crate::pkg::kiface::Kiface> = wb.builds.iter().map(|b| (b.name.clone(), b.kiface.clone())).collect();
        let deps = BuildCoordinator::deps_ifaces(&wb.graph, &wb.graph.root, &built);
        let loader = crate::pkg::kiface::package_loader(&wb.graph.packages[&wb.graph.root], &deps)?;
        let policy = crate::pkg::scope::ScopePolicy::for_graph(&wb.graph)?;
        Ok((c, scope.modules, loader, policy))
    })
}

/// The documented modules at `path` and the module loader their doctests
/// compile against (A18): the package's own modules and its dependencies'
/// `.kiface` templates, or the file's directory. A Markdown file inside a
/// package (a `ker.toml` in its directory or above) compiles against that
/// package (Astra rc2 M10).
fn doc_modules(path: &str, opts: &Opts) -> Result<(Vec<DocModule>, DocContext), DocFail> {
    let p = Path::new(path);
    if p.extension().and_then(|e| e.to_str()) == Some("md") {
        let text = std::fs::read_to_string(p).map_err(|e| {
            let msg = format!("cannot read {}: {}", path, e);
            DocFail::setup(path, 2, "E_IO", msg.clone(), format!("error: {}\n", msg))
        })?;
        let summary = text.lines().find(|l| !l.trim().is_empty()).unwrap_or("").trim_start_matches('#').trim().to_string();
        let context = match enclosing_package(p) {
            Some(root) => {
                let (c, _, loader, policy) = package_doc_context(&root, opts).map_err(|e| DocFail::pkg(path, &e))?;
                if !c.ok() {
                    return Err(DocFail::check(&c));
                }
                DocContext { loader, foreign: c.resolved.foreign.policy, scope: Some(policy) }
            }
            None => DocContext {
                loader: Box::new(crate::driver::dir_loader(p.parent().map(Path::to_path_buf).unwrap_or_default())),
                foreign: Default::default(),
                scope: None,
            },
        };
        return Ok((vec![DocModule { name: path.to_string(), summary, items: Vec::new(), doctests: markdown_doctests(path, &text) }], context));
    }
    let (c, modules, loader, policy): (Checked, Option<BTreeSet<usize>>, DocLoader, Option<crate::pkg::scope::ScopePolicy>) = match package_root(Some(path)) {
        Some(root) => {
            let (c, ms, loader, policy) = package_doc_context(&root, opts).map_err(|e| DocFail::pkg(path, &e))?;
            (c, Some(ms), loader, Some(policy))
        }
        None => {
            let mut human = Vec::new();
            if let Some(code) = not_a_package(Some(path), &mut human) {
                let h = String::from_utf8_lossy(&human).to_string();
                return Err(DocFail::setup(path, code, "E_NOT_A_PACKAGE", h.lines().next().unwrap_or("").trim_start_matches("error: ").to_string(), h));
            }
            match crate::driver::load_path(p).map(crate::driver::check) {
                Ok(c) => (c, None, Box::new(crate::driver::dir_loader(p.parent().map(Path::to_path_buf).unwrap_or_default())), None),
                Err(e) => {
                    let msg = crate::diag::escape_controls(&e).to_string();
                    return Err(DocFail::setup(path, 2, "E_IO", msg.clone(), format!("error: {}\n", msg)));
                }
            }
        }
    };
    if !c.ok() {
        return Err(DocFail::check(&c));
    }
    let mods = match modules {
        Some(ms) => ms.iter().map(|m| docgen::extract_module(&c, *m)).collect(),
        None => docgen::extract_docs(&c),
    };
    Ok((mods, DocContext { loader, foreign: c.resolved.foreign.policy, scope: policy }))
}

pub(super) fn cmd_doc(opts: &Opts, out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    const WHY_DOC: &str = "`ker doc --out` never writes through a symlink";
    let path = opts.file(0).unwrap_or(".");
    let is_test = opts.has("--test");
    let format = opts.value("--format").unwrap_or("md");
    if !is_test && format != "md" && format != "html" {
        let _ = writeln!(err, "error: --format takes `html` or `md` (got `{}`)", format);
        return 2;
    }
    // Daybreak Blue T4: when `--out` already exists, pin its verified `dirfd`
    // BEFORE reading/checking sources; if it does not exist yet, still verify
    // no ancestor symlink exists (including `nope/../lnk/api`) before doing
    // work, and create it via `mkdirat` + `openat(O_NOFOLLOW)` once checked.
    let pre_pinned = if !is_test {
        if let Some(dir_str) = opts.value("--out") {
            let dir = Path::new(dir_str);
            match crate::fs_atomic::PinnedOutputDir::open_existing(dir, WHY_DOC) {
                Ok(pinned) => Some(pinned),
                Err(e) if e.is_not_found() => None,
                Err(e) => {
                    let pe = e.into_pkg_error();
                    if opts.has("--json") {
                        let _ = writeln!(out, "{}", pkg_err_json("ker doc", dir, &pe).to_pretty());
                    }
                    return pkg_err(err, &pe);
                }
            }
        } else {
            None
        }
    } else {
        None
    };
    let (mods, context) = match doc_modules(path, opts) {
        Ok(m) => m,
        Err(f) => {
            // Astra rc2 L13 / Fable rc2: `--json` always gets a document on
            // stdout, never empty output or human text.
            if opts.has("--json") {
                let _ = writeln!(out, "{}", f.json.to_pretty());
            }
            let _ = write!(err, "{}", f.human);
            return f.code;
        }
    };
    if is_test {
        return doc_test(&mods, &context, opts.has("--json"), out);
    }
    let render = |m: &DocModule| if format == "html" { docgen::render_module_html(m) } else { docgen::render_module_markdown(m) };
    match opts.value("--out") {
        Some(dir_str) => {
            let dir = Path::new(dir_str);
            let pinned_dir = match pre_pinned {
                Some(p) => p,
                None => match crate::fs_atomic::PinnedOutputDir::open_or_create(dir, WHY_DOC) {
                    Ok(p) => p,
                    Err(e) => {
                        let pe = e.into_pkg_error();
                        if opts.has("--json") {
                            let _ = writeln!(out, "{}", pkg_err_json("ker doc", dir, &pe).to_pretty());
                        }
                        return pkg_err(err, &pe);
                    }
                },
            };
            let leaves: Vec<String> = mods
                .iter()
                .map(|m| {
                    let base: String = m.name.chars().map(|ch| if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' { ch } else { '_' }).collect();
                    format!("{}.{}", base.trim_matches('_'), format)
                })
                .collect();
            // Fable rc3 High + Daybreak Blue T4: preflight every target leaf
            // against the pinned `dirfd` before writing any file.
            for leaf in &leaves {
                if let Err(e) = pinned_dir.reject_symlink_leaf(std::ffi::OsStr::new(leaf), WHY_DOC) {
                    let pe = e.into_pkg_error();
                    if opts.has("--json") {
                        let _ = writeln!(out, "{}", pkg_err_json("ker doc", dir, &pe).to_pretty());
                    }
                    return pkg_err(err, &pe);
                }
            }
            let mut index = String::new();
            for (m, leaf) in mods.iter().zip(&leaves) {
                if let Err(e) = pinned_dir.write_bytes_atomic(std::ffi::OsStr::new(leaf), render(m).as_bytes(), 0o644, WHY_DOC) {
                    let pe = e.into_pkg_error();
                    if opts.has("--json") {
                        let _ = writeln!(out, "{}", pkg_err_json("ker doc", dir, &pe).to_pretty());
                    }
                    return pkg_err(err, &pe);
                }
                index.push_str(&format!("wrote {}\n", dir.join(leaf).display()));
            }
            let _ = write!(out, "{}", index);
        }
        None => {
            for m in &mods {
                let _ = write!(out, "{}", render(m));
            }
        }
    }
    0
}

fn doc_test(mods: &[DocModule], context: &DocContext, json: bool, out: &mut dyn Write) -> i32 {
    let mut results = Vec::new();
    for m in mods {
        results.extend(docgen::run_doctests_with_foreign(m, &*context.loader, &context.foreign, context.scope.as_ref()));
    }
    let count = |s: DocTestStatus| results.iter().filter(|r| r.status == s).count();
    let (pass, fail, skip) = (count(DocTestStatus::Pass), count(DocTestStatus::Fail), count(DocTestStatus::Skipped));
    if json {
        let items: Vec<Json> = results
            .iter()
            .map(|r| {
                let status = match r.status {
                    DocTestStatus::Pass => "passed",
                    DocTestStatus::Fail => "failed",
                    DocTestStatus::Skipped => "skipped",
                };
                Json::obj().with("file", r.test.file.as_str()).with("item", r.test.item.as_str()).with("line", r.test.line).with("block", r.test.block_index).with("status", status).with("message", r.message.as_str())
            })
            .collect();
        let doc = Json::obj()
            .with("schema_version", 1i64)
            .with("protocol", crate::json::PROTOCOL_VERSION)
            .with("tool", "ker doc --test")
            .with("tool_version", crate::pkg::TOOL_VERSION)
            .with("ok", fail == 0)
            .with("passed", pass)
            .with("failed", fail)
            .with("skipped", skip)
            .with("doctests", Json::Array(items));
        let _ = writeln!(out, "{}", doc.to_pretty());
    } else {
        let _ = writeln!(out, "running {} doctest(s)", results.len());
        for r in &results {
            let label = format!("{}:{} (block {})", r.test.file, r.test.line, r.test.block_index + 1);
            match r.status {
                DocTestStatus::Pass => {
                    let _ = writeln!(out, "  ok    {}", label);
                }
                DocTestStatus::Skipped => {
                    let _ = writeln!(out, "  skip  {}", label);
                }
                DocTestStatus::Fail => {
                    let _ = writeln!(out, "  FAIL  {}", label);
                    for line in r.message.lines() {
                        let _ = writeln!(out, "        {}", line);
                    }
                }
            }
        }
        let _ = writeln!(out, "\ndoctests: {} passed, {} failed, {} skipped", pass, fail, skip);
    }
    if fail == 0 {
        0
    } else {
        1
    }
}

// ---------------------------------------------------------------------------
// lsp / kerd

pub(super) fn cmd_lsp(opts: &Opts, err: &mut dyn Write) -> i32 {
    let stdin = std::io::stdin();
    let mut reader = stdin.lock();
    let mut writer = std::io::stdout().lock();
    let mut server = crate::ide::lsp::LspServer::new();
    server.db.set_git_cache(opts.value("--git-cache").map(PathBuf::from));
    match server.run(&mut reader, &mut writer) {
        Ok(true) => 0,
        Ok(false) => 1,
        Err(e) => {
            let _ = writeln!(err, "error: lsp transport: {}", e);
            1
        }
    }
}
