//! Ker v0.4 Track 4-1B gate: package manager (`ker.toml`, `ker.lock`,
//! `ker.caps`, `trust.ker`, `ker new` / `ker init`), sound 3-tier hashing,
//! the hermetic test cache, and the `.kiface` typed interface engine with
//! its multi-package build coordinator.
//!
//! Every hashing, interface and build test runs Ker's real frontend
//! (`parser` → `resolve` → `infer`) over real Ker source.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use ker::driver::{self, Checked};
use ker::pkg::cache::{CacheEligibility, CacheOutcome, CachedTestResult, HermeticTestKey, TestCache, KEY_FIELDS};
use ker::pkg::caps::{parse_caps, parse_trust, CapRequest, Capability, CapsFile, Grant, TrustFile, TrustRecord};
use ker::pkg::hash::{hash_package, HashEngine, PackageScope, ParamMode};
use ker::pkg::kiface::{extract_kiface_from_source, BuildCoordinator, BuildOutcome, Kiface, KIFACE_FORMAT_VERSION};
use ker::pkg::lock::{compute_tree_digest, resolve_workspace, Lockfile, ResolveOptions};
use ker::pkg::manifest::{ker_init, ker_new, parse_manifest, scaffold_files, DepSource, GitRef, ScaffoldKind, Semver, VersionReq};
use ker::pkg::{digest_of, is_sha256_digest, PkgError, COMPILER_BUILD_ID};
use ker::{eval, lower};

// ---------------------------------------------------------------------------
// Fixtures

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// A scratch directory removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.subsec_nanos()).unwrap_or(0);
        let p = std::env::temp_dir().join(format!("ker-v04-pkg-{}-{}-{}-{}", tag, std::process::id(), n, nanos));
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p.canonicalize().unwrap())
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn join(&self, rel: &str) -> PathBuf {
        self.0.join(rel)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn write(root: &Path, rel: &str, text: &str) {
    let p = root.join(rel);
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, text).unwrap();
}

fn err_code<T: std::fmt::Debug>(r: Result<T, PkgError>) -> &'static str {
    match r {
        Ok(v) => panic!("expected an error, got {:?}", v),
        Err(e) => e.code,
    }
}

fn manifest(name: &str, deps: &[(&str, &str)]) -> String {
    let mut s = format!("[package]\nname = \"{}\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\n", name);
    for (d, path) in deps {
        s.push_str(&format!("{} = {{ path = \"{}\" }}\n", d, path));
    }
    s
}

/// Package A, module `pkg_a`.
const A_LIB: &str = r#"/// Package A: generic helpers shared by B and C.
pub total fn map_pair(f: (a) -> b ! e, p: (a, a)) -> (b, b) ! e {
  let (x, y) = p
  (f(x), f(y))
}

/// A generic whose body calls a private helper.
pub fn apply_scaled(f: (Int) -> a ! e, n: Int) -> a ! e {
  f(scale(n))
}

fn scale(n: Int) -> Int { n * 2 }

fn helper(n: Int) -> Int { n + 1 }

pub fn bump(n: Int) -> Int { helper(n) }

pub type Shape = Circle(Float) | Rect { w: Float, h: Float }

pub effect Tick { tick() -> Int }

pub trait Area[t] { fn area(x: t) -> Float }
"#;

/// Package A, module `pkg_a::list`.
const A_LIST: &str = r#"pub type Seq[a] = SNil | SCons(a, Seq[a])

pub total fn map(xs: Seq[a], f: (a) -> b ! e) -> Seq[b] ! e {
  match xs {
    SNil => SNil,
    SCons(x, rest) => SCons(f(x), map(rest, f)),
  }
}

pub total fn from_pair(p: (a, a)) -> Seq[a] {
  let (x, y) = p
  SCons(x, SCons(y, SNil))
}

pub fn sum(xs: Seq[Int]) -> Int {
  match xs {
    SNil => 0,
    SCons(x, rest) => x + sum(rest),
  }
}

pub fn keep(xs: Seq[a]) -> Seq[a] { xs }
"#;

/// Package B: `map_pair` under a tail-resumptive `State` handler.
const B_MAIN: &str = r#"use pkg_a

effect State {
  get() -> Int
  put(n: Int) -> Unit
}

fn main() -> Int ! Console {
  let r = handle pkg_a::map_pair(fn(x) { let s = get(); put(s + x); s + x }, (1, 2)) state n = 10 {
    return(v) => v,
    get() => resume(n),
    put(m) => { n = m; resume() },
  }
  println("{r}")
  pkg_a::apply_scaled(fn(k) { k + r.0 }, 5)
}
"#;

/// Package C: a distinct consumer (`list::map`, `bump`).
const C_MAIN: &str = r#"use pkg_a
use pkg_a::list

fn main() -> Int ! Console {
  let xs = list::map(list::from_pair((3, 4)), fn(x) { x * 10 })
  let total = list::sum(xs)
  println("total={total}")
  pkg_a::bump(total)
}
"#;

struct Workspace {
    dir: TempDir,
}

impl Workspace {
    fn new(tag: &str) -> Workspace {
        let dir = TempDir::new(tag);
        let root = dir.path();
        write(root, "pkg_a/ker.toml", &manifest("pkg_a", &[]));
        write(root, "pkg_a/src/lib.ker", A_LIB);
        write(root, "pkg_a/src/list.ker", A_LIST);
        write(root, "pkg_b/ker.toml", &manifest("pkg_b", &[("pkg_a", "../pkg_a")]));
        write(root, "pkg_b/src/main.ker", B_MAIN);
        write(root, "pkg_c/ker.toml", &manifest("pkg_c", &[("pkg_a", "../pkg_a")]));
        write(root, "pkg_c/src/main.ker", C_MAIN);
        Workspace { dir }
    }

    fn pkg(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }

    fn edit(&self, rel: &str, from: &str, to: &str) {
        let p = self.dir.join(rel);
        let text = std::fs::read_to_string(&p).unwrap();
        assert!(text.contains(from), "{} does not contain {:?}", rel, from);
        std::fs::write(&p, text.replacen(from, to, 1)).unwrap();
    }
}

// ---------------------------------------------------------------------------
// 1. ker.toml

#[test]
fn ker_toml_parses_all_source_kinds_and_round_trips() {
    let text = r#"
# A complete manifest.
[package]
name = "agent_tool"
version = "1.2.3-rc.1+build.5"
edition = "2026"
description = "a \"quoted\" tool"
license = 'MIT OR Apache-2.0'
authors = [
  "Ada",   # first
  "Grace",
]

[dependencies]
utils = { path = "../utils" }
json_extra = { git = "https://example.invalid/json_extra.git", rev = "abc1234" }
tagged = { git = "https://example.invalid/tagged.git", tag = "v2.0.0" }
mirror_dep = { registry = "../mirror", version = "~0.4.1" }

[dev-dependencies]
checker = { path = "../checker" }

[native]
headers = ["curl/curl.h"]
lib = "curl"
pkg-config = "libcurl"
"#;
    let m = parse_manifest(text).unwrap();
    assert_eq!(m.name, "agent_tool");
    assert_eq!(m.version, Semver::parse("1.2.3-rc.1+build.5").unwrap());
    assert_eq!(m.edition, "2026");
    assert_eq!(m.description.as_deref(), Some("a \"quoted\" tool"));
    assert_eq!(m.authors, vec!["Ada".to_string(), "Grace".to_string()]);
    assert_eq!(m.dependencies["utils"].source, DepSource::Path("../utils".into()));
    assert_eq!(m.dependencies["json_extra"].source, DepSource::Git { url: "https://example.invalid/json_extra.git".into(), reference: GitRef::Rev("abc1234".into()) });
    assert_eq!(m.dependencies["tagged"].source, DepSource::Git { url: "https://example.invalid/tagged.git".into(), reference: GitRef::Tag("v2.0.0".into()) });
    assert_eq!(m.dependencies["mirror_dep"].source, DepSource::Registry { registry: "../mirror".into(), req: VersionReq::parse("~0.4.1").unwrap() });
    assert!(m.dev_dependencies.contains_key("checker"));
    let native = m.native.as_ref().unwrap();
    assert_eq!(native.headers, vec!["curl/curl.h".to_string()]);
    assert_eq!(native.libs, vec!["curl".to_string()]);
    assert_eq!(native.pkg_config.as_deref(), Some("libcurl"));
    // Canonical text round-trips and is a fixed point.
    let canon = m.to_toml();
    let again = parse_manifest(&canon).unwrap();
    assert_eq!(again, m);
    assert_eq!(again.to_toml(), canon);
}

#[test]
fn ker_toml_rejects_build_scripts_exec_fields_and_malformed_input_with_positions() {
    let base = "[package]\nname = \"x\"\nversion = \"0.1.0\"\nedition = \"2026\"\n";
    // Zero build-time code execution, in every spelling.
    for bad in [
        format!("{}build = \"build.rs\"\n", base),
        format!("{}build-script = \"gen.sh\"\n", base),
        format!("{}[build-dependencies]\ncc = {{ path = \"../cc\" }}\n", base),
        format!("{}[scripts]\npre = \"make\"\n", base),
        format!("{}[dependencies]\nfoo = {{ path = \"../foo\", build = \"x\" }}\n", base),
    ] {
        assert_eq!(err_code(parse_manifest(&bad)), "E_BUILD_SCRIPT_FORBIDDEN", "{}", bad);
    }
    let e = parse_manifest(&format!("{}build = \"build.rs\"\n", base)).unwrap_err();
    assert_eq!((e.line, e.col), (5, 1));
    // [native] is declarative only.
    for bad in ["cflags = \"-O3\"\n", "ldflags = [\"-lfoo\"]\n", "command = \"pkg-config --libs x\"\n"] {
        assert_eq!(err_code(parse_manifest(&format!("{}[native]\n{}", base, bad))), "E_NATIVE_EXEC_FORBIDDEN");
    }
    assert_eq!(err_code(parse_manifest(&format!("{}[native]\nlib = \"-lfoo\"\n", base))), "E_NATIVE_INVALID");
    assert_eq!(err_code(parse_manifest(&format!("{}[native]\nheader = \"x; rm -rf /\"\n", base))), "E_NATIVE_INVALID");
    // Edition is required and validated.
    let e = parse_manifest("[package]\nname = \"x\"\nversion = \"0.1.0\"\n").unwrap_err();
    assert_eq!((e.code, e.line), ("E_EDITION_MISSING", 1));
    let e = parse_manifest("[package]\nname = \"x\"\nversion = \"0.1.0\"\nedition = \"2021\"\n").unwrap_err();
    assert_eq!((e.code, e.line, e.col), ("E_EDITION_UNSUPPORTED", 4, 11));
    // Semver is validated, with the value's position.
    let e = parse_manifest("[package]\nname = \"x\"\nversion = \"1.0\"\nedition = \"2026\"\n").unwrap_err();
    assert_eq!((e.code, e.line, e.col), ("E_MANIFEST_VERSION", 3, 11));
    assert_eq!(err_code(parse_manifest("[package]\nname = \"x\"\nversion = \"01.0.0\"\nedition = \"2026\"\n")), "E_MANIFEST_VERSION");
    // Names, sections, keys and dependency sources.
    assert_eq!(err_code(parse_manifest("[package]\nname = \"Bad-Name\"\nversion = \"0.1.0\"\nedition = \"2026\"\n")), "E_MANIFEST_INVALID_NAME");
    for reserved in ["std", "list", "prim"] {
        assert_eq!(err_code(parse_manifest(&base.replace("\"x\"", &format!("\"{}\"", reserved)))), "E_MANIFEST_INVALID_NAME", "{}", reserved);
    }
    assert_eq!(err_code(parse_manifest(&format!("{}[workspace]\n", base))), "E_MANIFEST_UNKNOWN_SECTION");
    assert_eq!(err_code(parse_manifest(&format!("{}homepage = \"x\"\n", base))), "E_MANIFEST_UNKNOWN_KEY");
    assert_eq!(err_code(parse_manifest(&format!("{}[dependencies]\nfoo = \"1.0.0\"\n", base))), "E_MANIFEST_DEP_SOURCE");
    assert_eq!(err_code(parse_manifest(&format!("{}[dependencies]\nfoo = {{ git = \"https://x.invalid/f\" }}\n", base))), "E_MANIFEST_DEP_SOURCE");
    assert_eq!(err_code(parse_manifest(&format!("{}[dependencies]\nfoo = {{ git = \"u\", rev = \"abc1234\", tag = \"v1\" }}\n", base))), "E_MANIFEST_DEP_SOURCE");
    assert_eq!(err_code(parse_manifest(&format!("{}[dependencies]\nfoo = {{ path = \"../f\", registry = \"../m\" }}\n", base))), "E_MANIFEST_DEP_SOURCE");
    assert_eq!(err_code(parse_manifest(&format!("{}[dependencies]\nfoo = {{ path = \"/abs/f\" }}\n", base))), "E_MANIFEST_DEP_SOURCE");
    assert_eq!(err_code(parse_manifest(&format!("{}[dependencies]\nfoo = {{ registry = \"../m\" }}\n", base))), "E_MANIFEST_DEP_SOURCE");
    assert_eq!(err_code(parse_manifest(&format!("{}[dependencies]\nx = {{ path = \"../x\" }}\n", base))), "E_DEP_CYCLE");
    // TOML subset errors carry exact positions.
    let e = parse_manifest("[package]\nname = \"x\"\nversion = 0.1\n").unwrap_err();
    assert_eq!((e.code, e.line, e.col), ("E_TOML_UNSUPPORTED", 3, 11));
    let e = parse_manifest("[package]\nname = \"x\nversion = \"0.1.0\"\n").unwrap_err();
    assert_eq!((e.code, e.line), ("E_TOML_SYNTAX", 2));
    let e = parse_manifest("[package]\nname = \"x\"\nname = \"y\"\n").unwrap_err();
    assert_eq!((e.code, e.line, e.col), ("E_TOML_DUPLICATE_KEY", 3, 1));
    assert_eq!(err_code(parse_manifest("[[package]]\n")), "E_TOML_UNSUPPORTED");
    assert_eq!(err_code(parse_manifest("[package]\npackage.name = \"x\"\n")), "E_TOML_UNSUPPORTED");
}

// ---------------------------------------------------------------------------
// 2. ker.lock, tree digests, dependency graph

#[test]
fn ker_lock_round_trips_deterministically_and_rejects_tampered_trees() {
    let ws = Workspace::new("lock");
    let graph = resolve_workspace(&ws.pkg("pkg_b"), &ResolveOptions::default()).unwrap();
    assert_eq!(graph.order, vec!["pkg_a".to_string(), "pkg_b".to_string()]);
    let lock = graph.to_lockfile();
    let text = lock.to_toml();
    assert_eq!(Lockfile::parse(&text).unwrap(), lock);
    assert_eq!(Lockfile::parse(&text).unwrap().to_toml(), text, "lockfile text is a fixed point");
    assert_eq!(resolve_workspace(&ws.pkg("pkg_b"), &ResolveOptions::default()).unwrap().to_lockfile().to_toml(), text, "resolution is deterministic");
    assert!(text.contains("[package.pkg_a]") && text.contains("source = \"path+../pkg_a\""), "{}", text);
    let a = lock.get("pkg_a").unwrap();
    assert!(is_sha256_digest(&a.digest));
    assert_eq!(a.digest, compute_tree_digest(&ws.pkg("pkg_a")).unwrap());

    // Build output, hidden files and the lockfile itself are not content.
    write(&ws.pkg("pkg_a"), "target/junk.o", "x");
    write(&ws.pkg("pkg_a"), ".hidden", "x");
    write(&ws.pkg("pkg_a"), "ker.lock", "x");
    assert_eq!(compute_tree_digest(&ws.pkg("pkg_a")).unwrap(), a.digest);
    lock.verify_tree("pkg_a", &ws.pkg("pkg_a")).unwrap();

    lock.write(&ws.pkg("pkg_b")).unwrap();
    assert_eq!(Lockfile::load(&ws.pkg("pkg_b")).unwrap(), lock);
    BuildCoordinator::new(&ws.dir.join("target")).build_workspace(&ws.pkg("pkg_b")).unwrap();

    // Tamper with the dependency's source tree.
    ws.edit("pkg_a/src/lib.ker", "n * 2", "n * 9");
    assert_eq!(err_code(lock.verify_tree("pkg_a", &ws.pkg("pkg_a"))), "E_LOCK_DIGEST_MISMATCH");
    let regraph = resolve_workspace(&ws.pkg("pkg_b"), &ResolveOptions::default()).unwrap();
    assert_eq!(err_code(regraph.verify_against_lock(&lock)), "E_LOCK_DIGEST_MISMATCH");
    let e = BuildCoordinator::new(&ws.dir.join("target")).build_workspace(&ws.pkg("pkg_b")).unwrap_err();
    assert_eq!(e.code, "E_LOCK_DIGEST_MISMATCH", "{}", e);
    // An added file is a content change too.
    ws.edit("pkg_a/src/lib.ker", "n * 9", "n * 2");
    lock.verify_tree("pkg_a", &ws.pkg("pkg_a")).unwrap();
    write(&ws.pkg("pkg_a"), "src/extra.ker", "pub fn z() -> Int { 0 }\n");
    assert_eq!(err_code(lock.verify_tree("pkg_a", &ws.pkg("pkg_a"))), "E_LOCK_DIGEST_MISMATCH");

    // Malformed lockfiles are rejected.
    assert_eq!(err_code(Lockfile::parse(&text.replace(&a.digest, "sha256:1234"))), "E_LOCK_SYNTAX");
    assert_eq!(err_code(Lockfile::parse(&text.replace("version = 1", "version = 7"))), "E_LOCK_VERSION");
    assert_eq!(err_code(Lockfile::parse(&format!("{}\n[extra]\n", text))), "E_LOCK_SYNTAX");
    assert_eq!(err_code(Lockfile::parse(&text.replace("dependencies = [\"pkg_a\"]", "dependencies = [\"pkg_a\", \"ghost\"]"))), "E_LOCK_SYNTAX");
}

#[test]
fn dependency_graph_detects_cycles_and_conflicts_and_resolves_registry_and_vendored_git() {
    let t = TempDir::new("graph");
    let root = t.path();
    // Cycle: app -> a -> b -> a.
    write(root, "cyc/app/ker.toml", &manifest("app", &[("a", "../a")]));
    write(root, "cyc/a/ker.toml", &manifest("a", &[("b", "../b")]));
    write(root, "cyc/b/ker.toml", &manifest("b", &[("a", "../a")]));
    let e = resolve_workspace(&root.join("cyc/app"), &ResolveOptions::default()).unwrap_err();
    assert_eq!(e.code, "E_DEP_CYCLE");
    assert!(e.message.contains("a -> b -> a"), "{}", e.message);

    // Conflict: two packages named `util` at different paths.
    write(root, "conf/app/ker.toml", &manifest("app", &[("util", "../util1"), ("mid", "../mid")]));
    write(root, "conf/mid/ker.toml", &manifest("mid", &[("util", "../util2")]));
    write(root, "conf/util1/ker.toml", &manifest("util", &[]));
    write(root, "conf/util2/ker.toml", &manifest("util", &[]));
    assert_eq!(err_code(resolve_workspace(&root.join("conf/app"), &ResolveOptions::default())), "E_DEP_CONFLICT");

    // Name mismatch.
    write(root, "nm/app/ker.toml", &manifest("app", &[("util", "../other")]));
    write(root, "nm/other/ker.toml", &manifest("other", &[]));
    assert_eq!(err_code(resolve_workspace(&root.join("nm/app"), &ResolveOptions::default())), "E_DEP_NAME_MISMATCH");

    // Local registry mirror: highest version matching the requirement.
    for v in ["0.1.0", "0.1.7", "0.2.0", "1.0.0"] {
        write(root, &format!("reg/mirror/util/{}/ker.toml", v), &manifest("util", &[]).replace("0.1.0", v));
    }
    let app = "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\nutil = { registry = \"../mirror\", version = \"^0.1.0\" }\nvend = { git = \"https://example.invalid/vend.git\", rev = \"deadbeef\" }\n\n[dev-dependencies]\ndevtool = { path = \"../devtool\" }\n";
    write(root, "reg/app/ker.toml", app);
    write(root, "reg/devtool/ker.toml", &manifest("devtool", &[]));
    write(root, "gitcache/https___example.invalid_vend.git/deadbeef/ker.toml", &manifest("vend", &[("util", "../../../reg/mirror/util/0.1.7")]));
    // Git dependencies are never fetched: unvendored is an error.
    assert_eq!(err_code(resolve_workspace(&root.join("reg/app"), &ResolveOptions::default())), "E_DEP_GIT_NOT_VENDORED");
    let opts = ResolveOptions { include_dev: true, git_cache: Some(root.join("gitcache")) };
    let g = resolve_workspace(&root.join("reg/app"), &opts).unwrap();
    assert_eq!(g.packages["util"].version, Semver::parse("0.1.7").unwrap());
    assert_eq!(g.order, vec!["devtool", "util", "vend", "app"]);
    assert!(!resolve_workspace(&root.join("reg/app"), &ResolveOptions { include_dev: false, ..opts.clone() }).unwrap().packages.contains_key("devtool"));
    // JSON v2 graph.
    let j = g.to_json();
    assert_eq!(j.get("schema_version").and_then(|v| v.as_i64()), Some(2));
    assert_eq!(j.get("build_order").and_then(|v| v.as_array()).map(|a| a.len()), Some(4));
    let edges = j.get("edges").and_then(|v| v.as_array()).unwrap();
    assert!(edges.iter().any(|e| e.get("from").and_then(|x| x.as_str()) == Some("vend") && e.get("to").and_then(|x| x.as_str()) == Some("util")));
    let lock = g.to_lockfile();
    assert!(lock.get("util").unwrap().source.to_text().starts_with("registry+"));
    assert!(lock.get("vend").unwrap().source.to_text().ends_with("#rev=deadbeef"));
    lock.write(&root.join("reg/app")).unwrap();
    let locked = ker::pkg::lock::resolve_locked_workspace(&root.join("reg/app"), &opts).unwrap();
    assert_eq!(locked.to_lockfile(), lock, "a path alias of the same mirror directory remains valid");
    // No matching registry version.
    write(root, "reg2/app/ker.toml", &manifest("app", &[]).replace("[dependencies]\n", "[dependencies]\nutil = { registry = \"../../reg/mirror\", version = \"^3.0.0\" }\n"));
    assert_eq!(err_code(resolve_workspace(&root.join("reg2/app"), &ResolveOptions::default())), "E_DEP_NOT_FOUND");
}

// ---------------------------------------------------------------------------
// 3. ker.caps and trust.ker

#[test]
fn ker_caps_round_trip_pins_digests_and_attenuates_scopes() {
    let d1 = digest_of(b"http_client-1.0");
    let d2 = digest_of(b"http_client-1.1");
    let text = format!(
        "# grants\n[grant.http_client]\ndigest = \"{}\"\ncaps = [\"Net\", \"Clock\", \"ReadFS\", \"WriteDir\"]\nnet_hosts = [\"api.example.com\", \"*.cdn.example.com\"]\nread_dirs = [\"data\", \"./config/\"]\nwrite_dirs = [\"out/cache\"]\n",
        d1
    );
    let caps = parse_caps(&text).unwrap();
    assert_eq!(parse_caps(&caps.to_toml()).unwrap(), caps);
    let g: &Grant = &caps.grants["http_client"];
    assert_eq!(g.caps, BTreeSet::from([Capability::Net, Capability::Clock, Capability::ReadFS, Capability::WriteDir]));

    let ok = |r: CapRequest| caps.check("http_client", &d1, r);
    ok(CapRequest::Effect(Capability::Net)).unwrap();
    ok(CapRequest::NetHost("api.example.com")).unwrap();
    ok(CapRequest::NetHost("API.example.com:443")).unwrap();
    ok(CapRequest::NetHost("img.cdn.example.com")).unwrap();
    ok(CapRequest::Path(Capability::ReadFS, "data/users.json")).unwrap();
    ok(CapRequest::Path(Capability::ReadFS, "config/app.toml")).unwrap();
    ok(CapRequest::Path(Capability::WriteDir, "out/cache/x")).unwrap();
    // Attenuated scopes.
    assert_eq!(err_code(ok(CapRequest::NetHost("evil.example.org"))), "E_CAPS_SCOPE_DENIED");
    assert_eq!(err_code(ok(CapRequest::NetHost("cdn.example.com"))), "E_CAPS_SCOPE_DENIED");
    assert_eq!(err_code(ok(CapRequest::Path(Capability::ReadFS, "data/../secrets/key"))), "E_CAPS_SCOPE_DENIED");
    assert_eq!(err_code(ok(CapRequest::Path(Capability::ReadFS, "../etc/passwd"))), "E_CAPS_SCOPE_ESCAPE");
    assert_eq!(err_code(ok(CapRequest::Path(Capability::ReadFS, "/etc/passwd"))), "E_CAPS_SCOPE_ESCAPE");
    assert_eq!(err_code(ok(CapRequest::Path(Capability::WriteDir, "data/x"))), "E_CAPS_SCOPE_DENIED");
    assert_eq!(err_code(ok(CapRequest::Path(Capability::ReadFS, "database/x"))), "E_CAPS_SCOPE_DENIED");
    // Ungranted capabilities and dependencies.
    assert_eq!(err_code(ok(CapRequest::Effect(Capability::Rand))), "E_CAPS_UNGRANTED");
    assert_eq!(err_code(ok(CapRequest::Path(Capability::WriteFS, "out/cache/x"))), "E_CAPS_UNGRANTED");
    assert_eq!(err_code(caps.check("other_dep", &d1, CapRequest::Effect(Capability::Clock))), "E_CAPS_UNGRANTED");
    // A silently upgraded dependency does not inherit the old grant.
    assert_eq!(err_code(caps.check("http_client", &d2, CapRequest::Effect(Capability::Net))), "E_CAPS_DIGEST_MISMATCH");
    assert_eq!(err_code(caps.check_required("http_client", &d2, &BTreeSet::from([Capability::Clock]))), "E_CAPS_DIGEST_MISMATCH");
    caps.check_required("http_client", &d1, &BTreeSet::from([Capability::Clock, Capability::Net])).unwrap();

    // Malformed grants.
    assert_eq!(err_code(parse_caps("[grant.x]\ncaps = [\"Net\"]\n")), "E_CAPS_SYNTAX");
    assert_eq!(err_code(parse_caps("[grant.x]\ndigest = \"sha256:12\"\n")), "E_CAPS_SYNTAX");
    assert_eq!(err_code(parse_caps(&format!("[grant.x]\ndigest = \"{}\"\ncaps = [\"Teleport\"]\n", d1))), "E_CAPS_SYNTAX");
    assert_eq!(err_code(parse_caps(&format!("[grant.x]\ndigest = \"{}\"\nnet_hosts = [\"a.com\"]\n", d1))), "E_CAPS_SYNTAX");
    assert_eq!(err_code(parse_caps(&format!("[grant.x]\ndigest = \"{}\"\ncaps = [\"ReadFS\"]\nread_dirs = [\"../up\"]\n", d1))), "E_CAPS_SCOPE_ESCAPE");
    assert_eq!(err_code(parse_caps("caps = [\"Net\"]\n")), "E_CAPS_SYNTAX");
}

#[test]
fn ker_caps_are_enforced_from_real_effect_rows_and_pinned_to_ker_lock() {
    let t = TempDir::new("capsbuild");
    let root = t.path();
    write(root, "clockdep/ker.toml", &manifest("clockdep", &[]));
    write(root, "clockdep/src/lib.ker", "pub fn stamp() -> Int ! Clock { now_ms() }\n");
    write(root, "app/ker.toml", &manifest("app", &[("clockdep", "../clockdep")]));
    write(root, "app/src/main.ker", "use clockdep\nfn main() -> Int ! {Console, Clock} {\n  let t = clockdep::stamp()\n  println(\"ok\")\n  0\n}\n");
    let target = root.join("target");
    // `clockdep` exports a function whose row needs `Clock`: ungranted.
    let e = BuildCoordinator::new(&target).build_workspace(&root.join("app")).unwrap_err();
    assert_eq!(e.code, "E_CAPS_UNGRANTED", "{}", e);
    let k = Kiface::read(&BuildCoordinator::new(&target).kiface_path("clockdep")).unwrap();
    assert_eq!(k.required_capabilities(), BTreeSet::from([Capability::Clock]));

    // Grant it, pinned to the locked digest.
    let graph = resolve_workspace(&root.join("app"), &ResolveOptions::default()).unwrap();
    let lock = graph.to_lockfile();
    lock.write(&root.join("app")).unwrap();
    let digest = lock.get("clockdep").unwrap().digest.clone();
    write(root, "app/ker.caps", &format!("[grant.clockdep]\ndigest = \"{}\"\ncaps = [\"Clock\"]\n", digest));
    CapsFile::load(&root.join("app")).unwrap().verify_against_lock(&lock).unwrap();
    BuildCoordinator::new(&target).build_workspace(&root.join("app")).unwrap();

    // Upgrade the dependency and re-lock: the old grant no longer applies.
    write(root, "clockdep/src/lib.ker", "pub fn stamp() -> Int ! Clock { now_ms() + 1 }\n");
    let lock2 = resolve_workspace(&root.join("app"), &ResolveOptions::default()).unwrap().to_lockfile();
    lock2.write(&root.join("app")).unwrap();
    assert_eq!(err_code(CapsFile::load(&root.join("app")).unwrap().verify_against_lock(&lock2)), "E_CAPS_DIGEST_MISMATCH");
    let e = BuildCoordinator::new(&target).build_workspace(&root.join("app")).unwrap_err();
    assert_eq!(e.code, "E_CAPS_DIGEST_MISMATCH", "{}", e);
    // A grant for a package that is not locked.
    write(root, "app/ker.caps", &format!("[grant.ghost]\ndigest = \"{}\"\ncaps = [\"Net\"]\n", digest));
    assert_eq!(err_code(CapsFile::load(&root.join("app")).unwrap().verify_against_lock(&lock2)), "E_CAPS_UNKNOWN_DEP");
}

#[test]
fn trust_ker_round_trips_and_rejects_stale_or_unmatched_digests() {
    let lib = digest_of(b"libm.so.6");
    let src = digest_of(b"fn fast_sqrt(x: Float) -> Float");
    let text = format!(
        "// audited wrappers\ntrusted pure fast_sqrt {{\n  symbol = \"sqrt\"\n  foreign_lib_digest = \"{}\"\n  source_digest = \"{}\"\n  reviewer = \"jack\"\n  note = \"libm sqrt: pure, total\"\n}}\n",
        lib, src
    );
    let t = parse_trust(&text).unwrap();
    let rec: &TrustRecord = &t.records["fast_sqrt"];
    assert_eq!((rec.symbol.as_str(), rec.reviewer.as_str(), rec.line), ("sqrt", "jack", 2));
    assert_eq!(parse_trust(&t.to_text()).unwrap(), t);
    t.verify_wrapper("fast_sqrt", "sqrt", &lib, &src).unwrap();
    assert_eq!(err_code(t.verify_wrapper("fast_sqrt", "sqrt", &digest_of(b"libm.so.7"), &src)), "E_TRUST_DIGEST_MISMATCH");
    assert_eq!(err_code(t.verify_wrapper("fast_sqrt", "sqrt", &lib, &digest_of(b"edited"))), "E_TRUST_DIGEST_MISMATCH");
    assert_eq!(err_code(t.verify_wrapper("fast_sqrt", "cbrt", &lib, &src)), "E_TRUST_SYMBOL_MISMATCH");
    assert_eq!(err_code(t.verify_wrapper("fast_exp", "exp", &lib, &src)), "E_TRUST_UNKNOWN");
    // Syntax.
    assert_eq!(err_code(parse_trust("trusted impure f {\n}\n")), "E_TRUST_SYNTAX");
    assert_eq!(err_code(parse_trust(&text.replace("  reviewer = \"jack\"\n", ""))), "E_TRUST_SYNTAX");
    assert_eq!(err_code(parse_trust(&text.replace(&lib, "sha256:00"))), "E_TRUST_SYNTAX");
    assert_eq!(err_code(parse_trust(&text.replace("}\n", ""))), "E_TRUST_SYNTAX");
    assert_eq!(err_code(parse_trust(&text.replace("note =", "cmd ="))), "E_TRUST_SYNTAX");
    assert_eq!(err_code(parse_trust(&format!("{}{}", text, text))), "E_TRUST_DUPLICATE");
    assert_eq!(TrustFile::default().records.len(), 0);
}

// ---------------------------------------------------------------------------
// 4. ker new / ker init

fn run_tests_of(src: &str) -> ker::eval::TestReport {
    let c = driver::check_str("scaffold.ker", src);
    assert!(c.ok(), "{}", c.render());
    let p = lower::lower_program(&c).expect("lowers");
    eval::run_tests(&p, &eval::TestOptions::default())
}

#[test]
fn ker_new_and_init_scaffold_real_valid_ker_packages() {
    let t = TempDir::new("scaffold");
    // `ker new my_app` (binary).
    let rep = ker_new(t.path(), "my_app", ScaffoldKind::Bin).unwrap();
    assert_eq!(rep.files, vec!["ker.caps", "ker.toml", "src/main.ker"]);
    let dir = t.join("my_app");
    let m = parse_manifest(&std::fs::read_to_string(dir.join("ker.toml")).unwrap()).unwrap();
    assert_eq!((m.name.as_str(), m.edition.as_str()), ("my_app", "2026"));
    assert!(CapsFile::load(&dir).unwrap().grants.is_empty());
    let main = std::fs::read_to_string(dir.join("src/main.ker")).unwrap();
    // Parses and typechecks with the real frontend, and its tests pass.
    let c = driver::check_str("main.ker", &main);
    assert!(c.ok(), "{}", c.render());
    let report = run_tests_of(&main);
    assert!(report.ok() && report.passed() == 1, "{:?}", report.outcomes.iter().map(|o| (&o.name, o.passed)).collect::<Vec<_>>());
    // It builds and runs as a package.
    let out = BuildCoordinator::new(&t.join("target")).link_and_run(&dir).unwrap();
    assert_eq!(out.stdout, "hello from my_app\n");
    // Refuses to scaffold over existing work.
    assert_eq!(err_code(ker_new(t.path(), "my_app", ScaffoldKind::Bin)), "E_SCAFFOLD_EXISTS");
    assert_eq!(err_code(ker_init(&dir, None, ScaffoldKind::Lib)), "E_SCAFFOLD_EXISTS");
    assert_eq!(err_code(ker_new(t.path(), "Bad", ScaffoldKind::Bin)), "E_MANIFEST_INVALID_NAME");

    // `ker init --lib` in an existing directory derives the name.
    let lib_dir = t.join("My-Lib");
    std::fs::create_dir_all(&lib_dir).unwrap();
    write(&lib_dir, "README.md", "existing work\n");
    let rep = ker_init(&lib_dir, None, ScaffoldKind::Lib).unwrap();
    assert_eq!(rep.name, "my_lib");
    assert_eq!(rep.files, vec!["ker.caps", "ker.toml", "src/lib.ker"]);
    assert_eq!(std::fs::read_to_string(lib_dir.join("README.md")).unwrap(), "existing work\n");
    let lib = std::fs::read_to_string(lib_dir.join("src/lib.ker")).unwrap();
    assert!(run_tests_of(&lib).ok());
    // The library's real interface.
    let k = extract_kiface_from_source("my_lib", "my_lib", &lib).unwrap();
    let add = k.export("my_lib::add_one").unwrap();
    assert!(add.is_total && !add.is_generic);
    assert_eq!(add.param_modes, vec![ParamMode::Owned]);
    // Every generated source of both kinds checks, for several names.
    for name in ["a", "tool_2", "x_y_z"] {
        for kind in [ScaffoldKind::Bin, ScaffoldKind::Lib] {
            for (rel, text) in scaffold_files(name, kind) {
                if rel.ends_with(".ker") {
                    assert!(driver::check_str(&rel, &text).ok(), "{} {:?}", name, kind);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. 3-tier hashing on real parsed modules

const CLIENTS: &str = r#"use pkg_a

fn uses_generic() -> Int { pkg_a::apply_scaled(fn(k) { k + 1 }, 5) }

fn uses_plain() -> Int { pkg_a::bump(3) }

fn uses_map_pair() -> (Int, Int) { pkg_a::map_pair(fn(x) { x * 2 }, (1, 2)) }
"#;

fn check_with_a(a_src: &str) -> Checked {
    let loader = driver::memory_loader(vec![("pkg_a.ker".into(), a_src.into()), ("pkg_a/list.ker".into(), A_LIST.into())]);
    let entry = format!("{}use pkg_a::list\n", CLIENTS);
    let c = driver::check(driver::load("clients.ker", &entry, &loader));
    assert!(c.ok(), "{}", c.render());
    c
}

struct Snapshot {
    per_def: std::collections::BTreeMap<String, ker::pkg::hash::ThreeTier>,
    pkg_abi: String,
    pkg_sem: String,
}

fn snapshot(c: &Checked) -> Snapshot {
    let mut eng = HashEngine::new(c);
    let mut per_def = std::collections::BTreeMap::new();
    for d in c.resolved.defs.iter().filter(|d| !d.is_std) {
        per_def.insert(d.qualified.clone(), eng.tiers(d.id));
    }
    let rep = hash_package(c, &PackageScope::by_prefix(c, "pkg_a", false));
    Snapshot { per_def, pkg_abi: rep.abi_iface_hash, pkg_sem: rep.semantic_dep_hash }
}

#[test]
fn three_tier_hashes_keep_callers_warm_on_private_body_edits_and_invalidate_specialized_clients() {
    let base = snapshot(&check_with_a(A_LIB));
    for t in base.per_def.values() {
        assert!(is_sha256_digest(&t.ast_def_hash) && is_sha256_digest(&t.abi_iface_hash) && is_sha256_digest(&t.semantic_dep_hash));
    }

    // Tier 1 ignores comments and whitespace.
    let reformatted = A_LIB.replace("fn helper(n: Int) -> Int { n + 1 }", "// helper adds one\nfn helper(n: Int) -> Int {\n    n   +   1\n}");
    let fmt = snapshot(&check_with_a(&reformatted));
    assert_eq!(fmt.per_def["pkg_a::helper"].ast_def_hash, base.per_def["pkg_a::helper"].ast_def_hash);
    assert_eq!(fmt.pkg_sem, base.pkg_sem);

    // Edit a private, non-generic function body.
    let edited = snapshot(&check_with_a(&A_LIB.replace("n + 1 }", "n + 100 }")));
    assert_ne!(edited.per_def["pkg_a::helper"].ast_def_hash, base.per_def["pkg_a::helper"].ast_def_hash);
    assert_eq!(edited.per_def["pkg_a::helper"].abi_iface_hash, base.per_def["pkg_a::helper"].abi_iface_hash);
    assert_eq!(edited.per_def["pkg_a::bump"].abi_iface_hash, base.per_def["pkg_a::bump"].abi_iface_hash);
    assert_eq!(edited.pkg_abi, base.pkg_abi, "the package ABI is unchanged");
    assert_ne!(edited.pkg_sem, base.pkg_sem, "pkg_a itself must rebuild");
    for client in ["uses_plain", "uses_generic", "uses_map_pair"] {
        assert_eq!(edited.per_def[client].semantic_dep_hash, base.per_def[client].semantic_dep_hash, "{} must stay warm", client);
    }

    // Edit a private helper called inside a specialized generic.
    let spec = snapshot(&check_with_a(&A_LIB.replace("n * 2 }", "n * 3 }")));
    assert_eq!(spec.per_def["pkg_a::apply_scaled"].abi_iface_hash, base.per_def["pkg_a::apply_scaled"].abi_iface_hash);
    assert_eq!(spec.per_def["pkg_a::apply_scaled"].ast_def_hash, base.per_def["pkg_a::apply_scaled"].ast_def_hash);
    assert_eq!(spec.pkg_abi, base.pkg_abi);
    assert_ne!(spec.per_def["uses_generic"].semantic_dep_hash, base.per_def["uses_generic"].semantic_dep_hash, "the specialized client must rebuild");
    assert_eq!(spec.per_def["uses_plain"].semantic_dep_hash, base.per_def["uses_plain"].semantic_dep_hash);
    assert_eq!(spec.per_def["uses_map_pair"].semantic_dep_hash, base.per_def["uses_map_pair"].semantic_dep_hash);

    // Editing a generic's own body invalidates its specializing clients only.
    let body = snapshot(&check_with_a(&A_LIB.replace("(f(x), f(y))", "(f(y), f(x))")));
    assert_ne!(body.per_def["uses_map_pair"].semantic_dep_hash, base.per_def["uses_map_pair"].semantic_dep_hash);
    assert_eq!(body.per_def["uses_plain"].semantic_dep_hash, base.per_def["uses_plain"].semantic_dep_hash);

    // Dropping `total` changes the ABI: every caller rechecks.
    let untotal = snapshot(&check_with_a(&A_LIB.replace("pub total fn map_pair", "pub fn map_pair")));
    assert_ne!(untotal.per_def["pkg_a::map_pair"].abi_iface_hash, base.per_def["pkg_a::map_pair"].abi_iface_hash);
    assert_ne!(untotal.pkg_abi, base.pkg_abi);
    assert_ne!(untotal.per_def["uses_map_pair"].semantic_dep_hash, base.per_def["uses_map_pair"].semantic_dep_hash);

    // Renaming type variables is not an ABI change.
    let renamed = snapshot(&check_with_a(&A_LIB.replace("pub total fn map_pair(f: (a) -> b ! e, p: (a, a)) -> (b, b) ! e", "pub total fn map_pair(f: (q) -> r ! z, p: (q, q)) -> (r, r) ! z")));
    assert_eq!(renamed.per_def["pkg_a::map_pair"].abi_iface_hash, base.per_def["pkg_a::map_pair"].abi_iface_hash);

    // Warm == clean: hashes depend only on the final sources.
    let clean_again = snapshot(&check_with_a(&A_LIB.replace("n * 2 }", "n * 3 }")));
    assert_eq!(clean_again.per_def, spec.per_def);
}

#[test]
fn abi_reflects_effect_rows_param_modes_and_adt_layouts() {
    let c = check_with_a(A_LIB);
    let mut eng = HashEngine::new(&c);
    let id = |q: &str| c.resolved.defs.iter().find(|d| d.qualified == q).unwrap().id;
    assert!(eng.is_generic(id("pkg_a::map_pair")) && eng.is_generic(id("pkg_a::list::map")));
    assert!(!eng.is_generic(id("pkg_a::bump")));
    assert_eq!(eng.normalized_scheme(id("pkg_a::map_pair")), "((t0) -> t1 ! t2, (t0, t0)) -> (t1, t1) ! t2");
    assert_eq!(eng.param_modes(id("pkg_a::map_pair")), vec![ParamMode::Borrowed, ParamMode::Borrowed]);
    assert_eq!(eng.param_modes(id("pkg_a::list::map")), vec![ParamMode::Borrowed, ParamMode::Borrowed]);
    assert_eq!(eng.param_modes(id("pkg_a::list::keep")), vec![ParamMode::Owned]);
    assert_eq!(eng.param_modes(id("pkg_a::bump")), vec![ParamMode::Owned]);
    // An ADT layout change is an ABI change of the type.
    let shape = eng.abi_iface_hash(id("pkg_a::Shape"));
    let c2 = check_with_a(&A_LIB.replace("Rect { w: Float, h: Float }", "Rect { h: Float, w: Float }"));
    let mut eng2 = HashEngine::new(&c2);
    let id2 = c2.resolved.defs.iter().find(|d| d.qualified == "pkg_a::Shape").unwrap().id;
    assert_ne!(eng2.abi_iface_hash(id2), shape);
    // JSON v2 `ker hash` payload.
    let rep = hash_package(&c, &PackageScope::by_prefix(&c, "pkg_a", false));
    let j = rep.to_json();
    assert_eq!(j.get("schema_version").and_then(|v| v.as_i64()), Some(2));
    assert_eq!(j.get("tool").and_then(|v| v.as_str()), Some("ker hash"));
    assert_eq!(j.get("package").and_then(|v| v.as_str()), Some("pkg_a"));
    assert!(j.get("defs").and_then(|v| v.as_array()).unwrap().len() >= 10);
    assert!(rep.get("pkg_a::list::map").unwrap().is_generic);
}

// ---------------------------------------------------------------------------
// 6. Hermetic test cache

fn base_key(sem: &str) -> HermeticTestKey {
    HermeticTestKey {
        semantic_dep_hash: sem.to_string(),
        compiler_build_id: COMPILER_BUILD_ID.to_string(),
        runtime_abi_hash: digest_of(b"runtime-abi-2"),
        target_triple: "aarch64-apple-darwin".into(),
        backend: "eval".into(),
        profile_opt_level: "debug-O0".into(),
        cc_id_and_flags_incl_sanitizers: "clang-17 -O0 -fsanitize=address,undefined".into(),
        contract_mode: "default".into(),
        caps_scope: digest_of(b"scopes"),
        run_env: vec!["KER_MEM_LIMIT_MB=1024".into(), "cwd=./".into()],
        foreign_lib_digests: vec![digest_of(b"libm")],
        fixture_digests: vec![digest_of(b"fixture-1"), digest_of(b"fixture-2")],
        seed: 42,
        samples: 100,
        is_itest: false,
    }
}

#[test]
fn hermetic_test_cache_keys_on_every_field_and_never_caches_itest() {
    // A real test definition's Tier 3 hash.
    let src = "total fn double(n: Int) -> Int { n * 2 }\n\ntest \"double doubles\" {\n  assert(double(21) == 42)\n}\n";
    let c = driver::check_str("t.ker", src);
    assert!(c.ok(), "{}", c.render());
    let test_def = c.resolved.defs.iter().find(|d| d.kind.as_str() == "test").unwrap().id;
    let sem = HashEngine::new(&c).semantic_dep_hash(test_def);
    let program = lower::lower_program(&c).unwrap();
    let mut runs = 0;
    let mut run_real = || {
        runs += 1;
        let r = eval::run_tests(&program, &eval::TestOptions::default());
        CachedTestResult { passed: r.ok(), summary: format!("{} passed", r.passed()) }
    };

    let t = TempDir::new("cache");
    let mut cache = TestCache::open(&t.join("tests")).unwrap();
    let key = base_key(&sem);
    let CacheEligibility::Cacheable(k) = key.eligibility() else { panic!("must be cacheable") };
    assert!(is_sha256_digest(&k));
    let (r1, o1) = cache.run_cached(&key, &mut run_real).unwrap();
    assert_eq!((o1, r1.passed, r1.summary.as_str()), (CacheOutcome::Miss, true, "1 passed"));
    let (r2, o2) = cache.run_cached(&key, &mut run_real).unwrap();
    assert_eq!((o2, &r2), (CacheOutcome::Hit, &r1));
    // Persistent: a new handle on the same directory hits.
    let mut reopened = TestCache::open(&t.join("tests")).unwrap();
    assert_eq!(reopened.lookup(&key).unwrap(), Some(r1.clone()));

    // Changing ANY single field misses.
    let mutations: Vec<(&str, Box<dyn Fn(&mut HermeticTestKey)>)> = vec![
        ("semantic_dep_hash", Box::new(|k| k.semantic_dep_hash = digest_of(b"other"))),
        ("compiler_build_id", Box::new(|k| k.compiler_build_id.push_str("-next"))),
        ("runtime_abi_hash", Box::new(|k| k.runtime_abi_hash = digest_of(b"runtime-abi-3"))),
        ("target_triple", Box::new(|k| k.target_triple = "x86_64-unknown-linux-gnu".into())),
        ("backend", Box::new(|k| k.backend = "c11".into())),
        ("profile_opt_level", Box::new(|k| k.profile_opt_level = "release-O2".into())),
        ("cc_id_and_flags_incl_sanitizers", Box::new(|k| k.cc_id_and_flags_incl_sanitizers = "clang-17 -O0".into())),
        ("contract_mode", Box::new(|k| k.contract_mode = "verify-proved".into())),
        ("caps_scope", Box::new(|k| k.caps_scope = digest_of(b"other scopes"))),
        ("run_env", Box::new(|k| k.run_env[1] = "cwd=./src".into())),
        ("foreign_lib_digests", Box::new(|k| k.foreign_lib_digests.push(digest_of(b"libz")))),
        ("fixture_digests", Box::new(|k| k.fixture_digests[1] = digest_of(b"fixture-2-edited"))),
        ("seed", Box::new(|k| k.seed = 43)),
        ("samples", Box::new(|k| k.samples = 101)),
    ];
    assert_eq!(mutations.iter().map(|(n, _)| *n).collect::<Vec<_>>(), KEY_FIELDS.to_vec());
    let mut seen = BTreeSet::from([key.digest().unwrap()]);
    for (name, mutate) in &mutations {
        let mut k2 = key.clone();
        mutate(&mut k2);
        assert!(seen.insert(k2.digest().unwrap()), "{} must change the key", name);
        assert_eq!(cache.lookup(&k2).unwrap(), None, "{} must miss", name);
    }
    // Digest lists are sets: order does not matter.
    let mut reordered = key.clone();
    reordered.fixture_digests.reverse();
    assert_eq!(reordered.digest(), key.digest());

    // A live host integration test is never cached, never read or written.
    let mut itest = key.clone();
    itest.is_itest = true;
    assert!(matches!(itest.eligibility(), CacheEligibility::NeverCache(_)));
    assert_eq!(itest.digest(), None);
    let mut fresh = TestCache::open(&t.join("itest")).unwrap();
    for _ in 0..3 {
        let (_, o) = fresh.run_cached(&itest, &mut run_real).unwrap();
        assert_eq!(o, CacheOutcome::Uncached);
    }
    assert_eq!(fresh.lookup(&itest).unwrap(), None);
    assert!(!fresh.store(&itest, &r1).unwrap());
    assert_eq!((fresh.disk_reads, fresh.disk_writes), (0, 0));
    assert_eq!(std::fs::read_dir(t.join("itest")).unwrap().count(), 0, "nothing written for an itest");
    // The original entry is still there, even though the itest key's other
    // fields are identical to it.
    assert_eq!(cache.lookup(&key).unwrap(), Some(r1.clone()));
    drop(run_real);
    assert_eq!(runs, 1 + 3, "one cached run plus three uncached itest runs");

    // Atomic writes leave no temporary files; a damaged entry is a miss.
    let mut files = Vec::new();
    for sub in std::fs::read_dir(t.join("tests")).unwrap().flatten() {
        for f in std::fs::read_dir(sub.path()).unwrap().flatten() {
            files.push(f.path());
        }
    }
    assert_eq!(files.len(), 1);
    assert!(files[0].extension().map(|e| e == "ktc").unwrap_or(false));
    let text = std::fs::read_to_string(&files[0]).unwrap();
    std::fs::write(&files[0], text.replace("passed=true", "passed=false")).unwrap();
    assert_eq!(cache.lookup(&key).unwrap(), None);
}

// ---------------------------------------------------------------------------
// 7. .kiface

#[test]
fn kiface_extracts_real_typed_interfaces_and_round_trips() {
    let k = extract_kiface_from_source("pkg_a", "pkg_a", A_LIB).unwrap();
    assert_eq!((k.pkg_id.as_str(), k.edition.as_str()), ("pkg_a", "2026"));
    let mp = k.export("pkg_a::map_pair").unwrap();
    assert_eq!((mp.id.pkg.as_str(), mp.id.module.as_str(), mp.id.def_path.as_str()), ("pkg_a", "pkg_a", "map_pair"));
    assert_eq!(mp.signature, "fn map_pair(f: (a) -> b ! e, p: (a, a)) -> (b, b) ! e");
    assert_eq!(mp.type_params, vec!["a", "b", "e"]);
    assert_eq!(mp.effect_tail.as_deref(), Some("e"));
    assert!(mp.effect_row.is_empty());
    assert!(mp.is_generic && mp.is_total && !mp.may_diverge);
    assert_eq!(mp.param_modes, vec![ParamMode::Borrowed, ParamMode::Borrowed]);
    let bump = k.export("pkg_a::bump").unwrap();
    assert!(!bump.is_generic && bump.may_diverge);
    assert_eq!(bump.effect_row, vec!["Diverge"]);
    assert!(k.export("pkg_a::helper").is_none() && k.export("pkg_a::scale").is_none(), "private items are not exported");
    // ADTs, effects and traits.
    let shape = k.adts.iter().find(|a| a.id.def_path == "Shape").unwrap();
    assert_eq!(shape.ctors.len(), 2);
    assert_eq!((shape.ctors[0].tag, shape.ctors[0].name.as_str()), (0, "Circle"));
    assert_eq!(shape.ctors[0].fields, vec![(String::new(), "Float".to_string())]);
    assert_eq!(shape.ctors[1].fields, vec![("w".to_string(), "Float".to_string()), ("h".to_string(), "Float".to_string())]);
    let tick = k.effects.iter().find(|e| e.id.def_path == "Tick").unwrap();
    assert_eq!(tick.ops, vec!["plain tick() -> Int".to_string()]);
    let area = k.traits.iter().find(|t| t.id.def_path == "Area").unwrap();
    assert_eq!(area.param, "t");
    assert_eq!(area.methods.len(), 1);
    assert_eq!(k.templates.len(), 1);
    assert_eq!(k.templates[0].source, A_LIB);

    // `list::map` from its own module.
    let kl = extract_kiface_from_source("pkg_a", "pkg_a::list", A_LIST).unwrap();
    let map = kl.export("pkg_a::list::map").unwrap();
    assert_eq!((map.id.module.as_str(), map.id.def_path.as_str()), ("pkg_a::list", "map"));
    assert_eq!(map.signature, "fn map(xs: Seq[a], f: (a) -> b ! e) -> Seq[b] ! e");
    assert!(map.is_generic && map.is_total);
    assert!(kl.adts.iter().any(|a| a.id.def_path == "Seq" && a.params == vec!["a".to_string()]));

    // Deterministic, round-tripping binary encoding.
    let bytes = k.encode();
    assert_eq!(&bytes[..4], b"KERI");
    assert_eq!(u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]), KIFACE_FORMAT_VERSION);
    assert_eq!(extract_kiface_from_source("pkg_a", "pkg_a", A_LIB).unwrap().encode(), bytes);
    assert_eq!(Kiface::decode(&bytes).unwrap(), k);
    assert_eq!(Kiface::decode(&kl.encode()).unwrap(), kl);

    // Corruption and version mismatches.
    let mut flipped = bytes.clone();
    let mid = flipped.len() / 2;
    flipped[mid] ^= 0x40;
    assert_eq!(err_code(Kiface::decode(&flipped)), "E_KIFACE_CORRUPT");
    assert_eq!(err_code(Kiface::decode(&bytes[..bytes.len() - 5])), "E_KIFACE_CORRUPT");
    assert_eq!(err_code(Kiface::decode(&bytes[..6])), "E_KIFACE_CORRUPT");
    let mut magic = bytes.clone();
    magic[0] = b'X';
    assert_eq!(err_code(Kiface::decode(&magic)), "E_KIFACE_CORRUPT");
    let mut trailing = bytes.clone();
    trailing.push(0);
    assert_eq!(err_code(Kiface::decode(&trailing)), "E_KIFACE_CORRUPT");
    let mut v2 = bytes.clone();
    v2[4..8].copy_from_slice(&(KIFACE_FORMAT_VERSION + 1).to_le_bytes());
    assert_eq!(err_code(Kiface::decode(&v2)), "E_KIFACE_VERSION");
    // A forged file with a valid checksum but inconsistent hashes.
    let mut forged = k.clone();
    forged.exports[0].abi_iface_hash = digest_of(b"forged");
    assert_eq!(err_code(Kiface::decode(&forged.encode())), "E_KIFACE_CORRUPT");
    let mut forged_tpl = k.clone();
    forged_tpl.templates[0].source.push_str("\npub fn evil() -> Int { 0 }\n");
    assert_eq!(err_code(Kiface::decode(&forged_tpl.encode())), "E_KIFACE_CORRUPT");

    // JSON v2 `ker iface` payload.
    let j = k.to_json();
    assert_eq!(j.get("schema_version").and_then(|v| v.as_i64()), Some(2));
    assert_eq!(j.get("format").and_then(|v| v.as_str()), Some("KERI"));
    let exports = j.get("exports").and_then(|v| v.as_array()).unwrap();
    assert!(exports.iter().any(|e| e.get("signature").and_then(|s| s.as_str()) == Some(mp.signature.as_str())));

    // Bad module paths and modules that do not typecheck.
    assert_eq!(err_code(extract_kiface_from_source("pkg_a", "other", A_LIB)), "E_KIFACE_MODULE");
    assert_eq!(err_code(extract_kiface_from_source("pkg_a", "pkg_a", "pub fn f() -> Int { true }\n")), "E_BUILD_CHECK_FAILED");
}

// ---------------------------------------------------------------------------
// 8. Multi-package build coordinator

#[test]
fn build_coordinator_compiles_pkg_a_once_and_rebuilds_exactly_what_is_stale() {
    let ws = Workspace::new("coord");
    let target = ws.dir.join("target");
    let mut co = BuildCoordinator::new(&target);

    // pkg B: pkg A builds once, then B against A's .kiface.
    let wb = co.build_workspace(&ws.pkg("pkg_b")).unwrap();
    assert_eq!(wb.graph.order, vec!["pkg_a", "pkg_b"]);
    assert_eq!(wb.get("pkg_a").unwrap().outcome, BuildOutcome::Rebuilt);
    assert_eq!(wb.get("pkg_b").unwrap().outcome, BuildOutcome::Rebuilt);
    assert!(co.kiface_path("pkg_a").is_file() && co.artifact_path("pkg_a").is_file());
    let a_kiface = Kiface::read(&co.kiface_path("pkg_a")).unwrap();
    assert!(a_kiface.export("pkg_a::map_pair").unwrap().is_generic);
    assert!(a_kiface.export("pkg_a::list::map").unwrap().is_generic);
    let b_artifact = std::fs::read_to_string(co.artifact_path("pkg_b")).unwrap();
    assert!(b_artifact.contains("origin=main"), "{}", b_artifact);
    assert!(b_artifact.contains("origin=pkg_a::map_pair"), "B's artifact holds its specialization of map_pair:\n{}", b_artifact);
    assert!(!b_artifact.contains("origin=pkg_a::bump"));
    let run_b = co.link_and_run(&ws.pkg("pkg_b")).unwrap();
    assert_eq!((run_b.stdout.as_str(), run_b.value.as_str()), ("(11, 13)\n", "21"));

    // pkg C: a distinct consumer, 0 rebuilds of pkg A.
    let wc = co.build_workspace(&ws.pkg("pkg_c")).unwrap();
    assert_eq!(wc.get("pkg_a").unwrap().outcome, BuildOutcome::Fresh);
    assert_eq!(wc.get("pkg_c").unwrap().outcome, BuildOutcome::Rebuilt);
    let run_c = co.link_and_run(&ws.pkg("pkg_c")).unwrap();
    assert_eq!((run_c.stdout.as_str(), run_c.value.as_str()), ("total=70\n", "71"));
    assert_eq!(co.rebuild_count("pkg_a"), 1, "pkg A compiled exactly once");

    // Nothing changed: no frontend work at all.
    let runs_before = co.stats("pkg_b").frontend_runs;
    let again = co.build_workspace(&ws.pkg("pkg_b")).unwrap();
    assert!(again.builds.iter().all(|b| b.outcome == BuildOutcome::Fresh));
    assert_eq!(co.stats("pkg_b").frontend_runs, runs_before);

    // Editing B or C never rebuilds A.
    ws.edit("pkg_b/src/main.ker", "(1, 2)", "(2, 3)");
    let wb = co.build_workspace(&ws.pkg("pkg_b")).unwrap();
    assert_eq!((wb.get("pkg_a").unwrap().outcome, wb.get("pkg_b").unwrap().outcome), (BuildOutcome::Fresh, BuildOutcome::Rebuilt));
    ws.edit("pkg_c/src/main.ker", "x * 10", "x * 100");
    let wc = co.build_workspace(&ws.pkg("pkg_c")).unwrap();
    assert_eq!((wc.get("pkg_a").unwrap().outcome, wc.get("pkg_c").unwrap().outcome), (BuildOutcome::Fresh, BuildOutcome::Rebuilt));
    assert_eq!(co.rebuild_count("pkg_a"), 1, "pkg_a_rebuild_count == 0 when B or C changes");
    assert_eq!(co.link_and_run(&ws.pkg("pkg_c")).unwrap().value, "701");
    assert_eq!(co.link_and_run(&ws.pkg("pkg_b")).unwrap().stdout, "(12, 15)\n");

    // A comment-only edit to A: A's frontend runs, nothing recompiles.
    ws.edit("pkg_a/src/lib.ker", "/// Package A", "/// (edited) Package A");
    let wb = co.build_workspace(&ws.pkg("pkg_b")).unwrap();
    assert_eq!((wb.get("pkg_a").unwrap().outcome, wb.get("pkg_b").unwrap().outcome), (BuildOutcome::Warm, BuildOutcome::Fresh));
    assert_eq!(co.rebuild_count("pkg_a"), 1);

    let refreshed = Kiface::read(&co.kiface_path("pkg_a")).unwrap();
    assert!(refreshed.templates.iter().any(|t| t.source.contains("/// (edited) Package A")));
    assert_eq!(refreshed, wb.get("pkg_a").unwrap().kiface);
    assert!(co.build_workspace(&ws.pkg("pkg_b")).unwrap().builds.iter().all(|b| b.outcome == BuildOutcome::Fresh));

    // A private non-generic body edit: A rebuilds; B and C stay warm.
    let (b_before, c_before) = (co.rebuild_count("pkg_b"), co.rebuild_count("pkg_c"));
    ws.edit("pkg_a/src/lib.ker", "n + 1 }", "n + 100 }");
    let wb = co.build_workspace(&ws.pkg("pkg_b")).unwrap();
    assert_eq!((wb.get("pkg_a").unwrap().outcome, wb.get("pkg_b").unwrap().outcome), (BuildOutcome::Rebuilt, BuildOutcome::Warm));
    let wc = co.build_workspace(&ws.pkg("pkg_c")).unwrap();
    assert_eq!((wc.get("pkg_a").unwrap().outcome, wc.get("pkg_c").unwrap().outcome), (BuildOutcome::Fresh, BuildOutcome::Warm));
    assert_eq!((co.rebuild_count("pkg_b"), co.rebuild_count("pkg_c")), (b_before, c_before));
    assert_eq!(co.link_and_run(&ws.pkg("pkg_c")).unwrap().value, "800", "links against A's new code");

    // A private helper inside a specialized generic: B (which specializes
    // apply_scaled) rebuilds; C (which does not) stays warm.
    ws.edit("pkg_a/src/lib.ker", "n * 2 }", "n * 3 }");
    let wb = co.build_workspace(&ws.pkg("pkg_b")).unwrap();
    assert_eq!((wb.get("pkg_a").unwrap().outcome, wb.get("pkg_b").unwrap().outcome), (BuildOutcome::Rebuilt, BuildOutcome::Rebuilt));
    let wc = co.build_workspace(&ws.pkg("pkg_c")).unwrap();
    assert_eq!(wc.get("pkg_c").unwrap().outcome, BuildOutcome::Warm);
    assert_eq!(co.link_and_run(&ws.pkg("pkg_b")).unwrap().value, "27");
    assert_eq!((co.rebuild_count("pkg_a"), co.rebuild_count("pkg_b"), co.rebuild_count("pkg_c")), (3, b_before + 1, c_before));
    assert_eq!(co.persisted_build_count("pkg_a"), 3);

    // Warm == clean: a clean build of the final sources produces
    // byte-identical interfaces.
    let mut clean = BuildCoordinator::new(&ws.dir.join("clean-target"));
    clean.build_workspace(&ws.pkg("pkg_b")).unwrap();
    clean.build_workspace(&ws.pkg("pkg_c")).unwrap();
    for p in ["pkg_a", "pkg_b", "pkg_c"] {
        assert_eq!(std::fs::read(co.kiface_path(p)).unwrap(), std::fs::read(clean.kiface_path(p)).unwrap(), "{} .kiface differs between warm and clean", p);
    }
    assert_eq!(clean.rebuild_count("pkg_a"), 1);

    // A damaged .kiface in the target dir is detected and rebuilt.
    let kp = co.kiface_path("pkg_a");
    let mut bytes = std::fs::read(&kp).unwrap();
    bytes[10] ^= 1;
    std::fs::write(&kp, &bytes).unwrap();
    assert_eq!(err_code(Kiface::read(&kp)), "E_KIFACE_CORRUPT");
    let wb = co.build_workspace(&ws.pkg("pkg_b")).unwrap();
    assert_eq!(wb.get("pkg_a").unwrap().outcome, BuildOutcome::Rebuilt);
    Kiface::read(&kp).unwrap();
}

#[test]
fn impl_associated_types_are_order_independent_and_invalidate_warm_clients() {
    let t = TempDir::new("assoc");
    let root = t.path();
    write(root, "dep/ker.toml", &manifest("dep", &[]));
    write(root, "app/ker.toml", &manifest("app", &[("dep", "../dep")]));
    write(root, "app/src/main.ker", "use dep::{Bag, get_first}\nfn main() -> Int { get_first(Bag(1)) }\n");
    // Neither the method signature nor its body mentions the associated types.
    let dep = r#"pub struct Bag { x: Int }
pub trait Container[c] {
  type Elem
  type Key
  fn first(self: c) -> Int
}
impl Container[Bag] {
  type Elem = Int;
  type Key = String;
  fn first(b) { 1 }
}
pub fn get_first(c: c) -> Int where Container[c, Elem = Int] { first(c) }
"#;
    let app = t.join("app");
    let mut warm = BuildCoordinator::new(&t.join("warm"));
    write(root, "dep/src/lib.ker", dep);
    warm.build_workspace(&app).unwrap();
    let original = Kiface::read(&warm.kiface_path("dep")).unwrap();

    let reordered = dep.replace("type Elem = Int;\n  type Key = String;", "type Key = String;\n  type Elem = Int;");
    write(root, "dep/src/lib.ker", &reordered);
    assert_eq!(warm.build_workspace(&app).unwrap().get("dep").unwrap().outcome, BuildOutcome::Warm);
    let same = extract_kiface_from_source("dep", "dep", &reordered).unwrap();
    assert_eq!(original.semantic_dep_hash, same.semantic_dep_hash);
    assert_eq!(original.abi_iface_hash, same.abi_iface_hash);

    let changed = reordered.replace("type Elem = Int;", "type Elem = String;");
    write(root, "dep/src/lib.ker", &changed);
    let mut cold = BuildCoordinator::new(&t.join("cold"));
    for co in [&mut cold, &mut warm] {
        let err = co.build_workspace(&app).unwrap_err();
        assert_eq!(err.code, "E_BUILD_CHECK_FAILED");
        assert!(err.to_string().contains("TYPE MISMATCH"), "{err}");
        let rebuilt = Kiface::read(&co.kiface_path("dep")).unwrap();
        assert_ne!(original.semantic_dep_hash, rebuilt.semantic_dep_hash);
        assert_ne!(original.abi_iface_hash, rebuilt.abi_iface_hash);
    }
}

#[test]
fn a_client_impl_never_changes_which_impl_its_library_chooses() {
    // An impl is chosen from a partly known type among the impls the
    // code's own package sees: its own, its dependencies' and `std`'s.
    let t = TempDir::new("client_impl");
    let root = t.path();
    write(root, "lib/ker.toml", &manifest("lib", &[]));
    write(root, "lib/src/lib.ker", "pub trait T[a] { fn t(self: a) -> String }\npub type Box[a] = B(Array[a])\nimpl T[Box[Int]] { fn t(self) = \"int\" }\npub fn empty_name(u: Unit) -> String { B([]).t() }\n");
    write(root, "app/ker.toml", &manifest("app", &[("lib", "../lib")]));
    let app = |body: &str| format!("use lib::{{empty_name, Box, B, T, t}}\nstruct Mine {{ x: Int }}\nimpl T[Box[Mine]] {{ fn t(self) = \"mine\" }}\nfn main() -> String {{ {body} }}\n");
    write(root, "app/src/main.ker", &app("empty_name(()) ++ B([Mine { x: 1 }]).t()"));
    let mut co = BuildCoordinator::new(&root.join("target"));
    assert_eq!(co.link_and_run(&root.join("app")).unwrap().value, "\"intmine\"");
    // The client's own code sees both impls.
    write(root, "app/src/main.ker", &app("B([]).t()"));
    let err = co.build_workspace(&root.join("app")).unwrap_err();
    assert!(err.to_string().contains("AMBIGUOUS IMPL"), "{err}");
}

#[test]
fn build_coordinator_rejects_undeclared_and_ill_typed_packages() {
    let t = TempDir::new("undeclared");
    let root = t.path();
    write(root, "base/ker.toml", &manifest("base", &[]));
    write(root, "base/src/lib.ker", "pub fn one() -> Int { 1 }\n");
    write(root, "mid/ker.toml", &manifest("mid", &[("base", "../base")]));
    write(root, "mid/src/lib.ker", "use base\npub fn two() -> Int { base::one() + 1 }\n");
    write(root, "app/ker.toml", &manifest("app", &[("mid", "../mid")]));
    // `app` reaches past `mid` into its dependency `base`.
    write(root, "app/src/main.ker", "use mid\nuse base\nfn main() -> Int { mid::two() + base::one() }\n");
    let mut co = BuildCoordinator::new(&root.join("target"));
    assert_eq!(err_code(co.build_workspace(&root.join("app"))), "E_BUILD_UNDECLARED_DEP");
    write(root, "app/src/main.ker", "use mid\nfn main() -> Int { mid::two() }\n");
    assert_eq!(co.link_and_run(&root.join("app")).unwrap().value, "2");
    write(root, "app/src/main.ker", "use mid\nfn main() -> Int { mid::two() ++ \"x\" }\n");
    assert_eq!(err_code(co.build_workspace(&root.join("app"))), "E_BUILD_CHECK_FAILED");
}

#[test]
fn lock_source_round_trips_git_tag_containing_hash() {
    // A git tag containing `#` (or `#tag=`) must round-trip
    // through `LockSource::to_text` / `LockSource::parse`.
    for tag in ["v1#2", "v1#tag=2", "a#b#c"] {
        let src = ker::pkg::lock::LockSource::Git {
            url: "https://example.invalid/repo".into(),
            reference: GitRef::Tag(tag.into()),
        };
        let text = src.to_text();
        assert_eq!(ker::pkg::lock::LockSource::parse(&text), Some(src), "roundtrip failed for {text}");
    }
    // A git URL containing `#` must be rejected by the manifest parser.
    let bad = "[package]\nname = \"a\"\nversion = \"0.1.0\"\nedition = \"2026\"\n[dependencies]\nb = { git = \"https://example.invalid/repo#frag\", tag = \"v1\" }\n";
    assert_eq!(err_code(parse_manifest(bad)), "E_MANIFEST_DEP_SOURCE");
}

#[test]
fn lock_verification_rejects_tampered_dependencies_array() {
    // `verify_pins` must reject a `ker.lock` whose
    // `dependencies` array omits or alters resolved dependency edges.
    let t = TempDir::new("tampered-deps");
    let root = t.path();
    write(root, "dep/ker.toml", &manifest("dep", &[]));
    write(root, "dep/src/lib.ker", "pub fn one() -> Int = 1\n");
    write(root, "app/ker.toml", &manifest("app", &[("dep", "../dep")]));
    write(root, "app/src/main.ker", "use dep\nfn main() -> Int = dep::one()\n");
    let g = resolve_workspace(&t.join("app"), &ResolveOptions { include_dev: true, ..Default::default() }).unwrap();
    let lock = g.to_lockfile();
    lock.write(&t.join("app")).unwrap();
    assert!(ker::pkg::lock::resolve_locked_workspace(&t.join("app"), &ResolveOptions::default()).is_ok());

    // Empty `dependencies` on the root package in ker.lock -> E_LOCK_STALE.
    let mut tampered = lock.clone();
    tampered.packages.get_mut("app").unwrap().dependencies.clear();
    tampered.write(&t.join("app")).unwrap();
    assert_eq!(err_code(ker::pkg::lock::resolve_locked_workspace(&t.join("app"), &ResolveOptions::default())), "E_LOCK_STALE");
}

#[test]
fn semver_requirements_ignore_build_metadata_in_precedence() {
    // Semver 2.0.0 §10 ignores `+build` metadata for
    // precedence; `^` and `~` must agree with `=`.
    let v_a = Semver::parse("1.0.0+a").unwrap();
    let v_plain = Semver::parse("1.0.0").unwrap();
    for req_s in ["=1.0.0+b", "^1.0.0+b", "~1.0.0+b"] {
        let req = VersionReq::parse(req_s).unwrap();
        assert!(req.matches(&v_a), "{req_s} must match 1.0.0+a");
        assert!(req.matches(&v_plain), "{req_s} must match 1.0.0");
    }
}
