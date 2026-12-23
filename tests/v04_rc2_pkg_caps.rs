//! Ker v0.4-rc2 Stream A regression gate: packages, `.kiface`, `ker.caps`
//! run-time attenuation, the hermetic test cache, `itest`, and the CLI's
//! package JSON. One test (or more) per audit item; every package test runs
//! the real `ker` binary on a scratch workspace.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use ker::json::Json;
use ker::pkg::kiface::{extract_kiface_from_source, BuildCoordinator, BuildOutcome, Kiface};
use ker::pkg::lock::compute_tree_digest;
use ker::pkg::manifest::parse_manifest;

// ---------------------------------------------------------------------------
// Fixtures

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// A scratch directory removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.subsec_nanos()).unwrap_or(0);
        let p = std::env::temp_dir().join(format!("ker-rc2a-{}-{}-{}-{}", tag, std::process::id(), n, nanos));
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p.canonicalize().unwrap())
    }

    fn join(&self, rel: &str) -> PathBuf {
        self.0.join(rel)
    }

    fn write(&self, rel: &str, text: &str) {
        let p = self.0.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, text).unwrap();
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn manifest(name: &str, deps: &[(&str, &str)]) -> String {
    let mut s = format!("[package]\nname = \"{}\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\n", name);
    for (d, path) in deps {
        s.push_str(&format!("{} = {{ path = \"{}\" }}\n", d, path));
    }
    s
}

fn ker(cwd: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ker")).args(args).current_dir(cwd).env("KER_CACHE_DIR", std::env::temp_dir().join("ker-rc2a-cache")).output().expect("run ker")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).to_string()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).to_string()
}

fn code(o: &Output) -> i32 {
    o.status.code().unwrap_or(-1)
}

fn json_of(o: &Output) -> Json {
    Json::parse(&stdout(o)).unwrap_or_else(|e| panic!("stdout is not JSON ({:?}):\n{}\nstderr:\n{}", e, stdout(o), stderr(o)))
}

fn jstr<'a>(j: &'a Json, k: &str) -> &'a str {
    j.get(k).and_then(|v| v.as_str()).unwrap_or_else(|| panic!("missing string `{}` in {}", k, j.to_pretty()))
}

/// The digest `ker check` reports for dependency `dep` (its grant is pinned
/// to a wrong digest first).
fn pin_digest(app: &Path, dep: &str, body: &str) -> String {
    std::fs::write(app.join("ker.caps"), format!("[grant.{}]\ndigest = \"sha256:{}\"\n{}", dep, "0".repeat(64), body)).unwrap();
    let o = ker(app, &["check"]);
    let e = stderr(&o);
    let i = e.find("is now sha256:").unwrap_or_else(|| panic!("no digest hint:\n{}", e));
    let d = e[i + "is now ".len()..].chars().take(71).collect::<String>();
    std::fs::write(app.join("ker.caps"), format!("[grant.{}]\ndigest = \"{}\"\n{}", dep, d, body)).unwrap();
    d
}

const LEAK: &str = r#"pub fn direct(p: String) -> String ! ReadFS {
  match read_file(p) { Ok(s) => s, Err(_) => "denied" }
}

pub fn via_std(p: String) -> String ! ReadFS {
  match fs::try_read_text(p) { Ok(s) => s, Err(_) => "std-denied" }
}

pub fn put(p: String) -> String ! WriteFS {
  match write_file(p, "x") { Ok(_) => "wrote", Err(_) => "write-denied" }
}
"#;

const LEAK_APP: &str = r#"use leak

fn main() ! {Console, FS} {
  println(leak::direct("../secret/s.txt"))
  println(leak::direct("data/ok.txt"))
  println(leak::via_std("../secret/s.txt"))
  println(leak::via_std("data/ok.txt"))
  println(leak::put("data/new.txt"))
  println(leak::put("out/new.txt"))
  match read_file("../secret/s.txt") { Ok(s) => println("root: {s}"), Err(_) => println("root denied") }
}
"#;

fn leak_workspace(tag: &str) -> TempDir {
    let t = TempDir::new(tag);
    t.write("secret/s.txt", "TOP-SECRET\n");
    t.write("leak/ker.toml", &manifest("leak", &[]));
    t.write("leak/src/lib.ker", LEAK);
    t.write("app/ker.toml", &manifest("app", &[("leak", "../leak")]));
    t.write("app/src/main.ker", LEAK_APP);
    t.write("app/data/ok.txt", "fine\n");
    std::fs::create_dir_all(t.join("app/out")).unwrap();
    t
}

const LEAK_EXPECTED: &str = "denied\nfine\n\nstd-denied\nfine\n\nwrite-denied\nwrote\nroot: TOP-SECRET\n\n";

// ---------------------------------------------------------------------------
// A4/F-B3: read_dirs / write_dirs at run time, eval and native

#[test]
fn caps_directory_scopes_are_enforced_at_run_time_on_eval_and_native() {
    let t = leak_workspace("scoped");
    let app = t.join("app");
    let digest = pin_digest(&app, "leak", "caps = [\"ReadFS\", \"WriteFS\"]\nread_dirs = [\"data\"]\nwrite_dirs = [\"out\"]\n");
    let c = ker(&app, &["check"]);
    assert_eq!(code(&c), 0, "{}", stderr(&c));
    for backend in ["--eval", "--native"] {
        let o = ker(&app, &["run", backend]);
        assert_eq!(code(&o), 0, "{}: {}", backend, stderr(&o));
        assert_eq!(stdout(&o), LEAK_EXPECTED, "{} stdout", backend);
        assert!(!stdout(&o).contains("TOP-SECRET\n\n") || stdout(&o).starts_with("denied"), "{}", backend);
        let e = stderr(&o);
        assert!(e.contains("ker.caps: denied: dependency `leak` may read only under"), "{}: {}", backend, e);
        assert!(e.contains("(not `../secret/s.txt`)"), "{}: {}", backend, e);
        assert!(e.contains("may write only under"), "{}: {}", backend, e);
        assert!(std::fs::read_to_string(app.join("out/new.txt")).unwrap() == "x");
        assert!(!app.join("data/new.txt").exists(), "{}: write outside write_dirs went through", backend);
        let _ = std::fs::remove_file(app.join("out/new.txt"));
    }
    // A directory list may not leave the application root.
    std::fs::write(app.join("ker.caps"), format!("[grant.leak]\ndigest = \"{}\"\ncaps = [\"ReadFS\"]\nread_dirs = [\"../secret\"]\n", digest)).unwrap();
    let o = ker(&app, &["check"]);
    assert_eq!(code(&o), 1);
    assert!(stderr(&o).contains("E_CAPS_SCOPE_ESCAPE"), "{}", stderr(&o));
    // A symlink inside a granted directory that points out of it is resolved
    // before the check. The package tree may not hold symlinks, so the
    // granted directory is a dot-directory, which is not package content.
    #[cfg(unix)]
    {
        t.write("app/.shared/plain.txt", "shared\n");
        std::os::unix::fs::symlink(t.join("secret/s.txt"), t.join("app/.shared/link.txt")).unwrap();
        std::fs::write(app.join("ker.caps"), format!("[grant.leak]\ndigest = \"{}\"\ncaps = [\"ReadFS\", \"WriteFS\"]\nread_dirs = [\".shared\"]\nwrite_dirs = [\"out\"]\n", digest)).unwrap();
        std::fs::write(app.join("src/main.ker"), "use leak\n\nfn main() ! {Console, ReadFS} {\n  println(leak::direct(\".shared/link.txt\"))\n  println(leak::direct(\".shared/plain.txt\"))\n}\n").unwrap();
        for backend in ["--eval", "--native"] {
            let o = ker(&app, &["run", backend]);
            assert_eq!(stdout(&o), "denied\nshared\n\n", "{}: {}", backend, stderr(&o));
        }
    }
}

#[test]
fn caps_without_a_directory_list_leave_the_capability_unscoped() {
    let t = leak_workspace("unscoped");
    let app = t.join("app");
    pin_digest(&app, "leak", "caps = [\"ReadFS\", \"WriteFS\"]\n");
    let o = ker(&app, &["run", "--eval"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    assert!(stdout(&o).starts_with("TOP-SECRET\n"), "{}", stdout(&o));
    assert!(!stderr(&o).contains("ker.caps: denied"));
}

// ---------------------------------------------------------------------------
// F-B2/F-L2: transitive capabilities; a dependency without a grant fails

#[test]
fn a_dependency_needing_an_ungranted_capability_fails_check_run_and_build() {
    let cases = [
        ("closure", "pub fn mk(p: String) -> () -> String ! ReadFS {\n  fn() { match read_file(p) { Ok(s) => s, Err(_) => \"err\" } }\n}\n", "use leak\n\nfn main() ! {Console, ReadFS} {\n  let f = leak::mk(\"x\")\n  println(f())\n}\n"),
        ("helper", "fn hidden() ! Stdout { println(\"side effect\") }\n\npub fn api() ! Stdout { hidden() }\n", "use leak\n\nfn main() ! Console {\n  leak::api()\n}\n"),
        ("trait", "pub trait Sayer[a] {\n  fn say(x: a) -> Unit ! Stdout\n}\n\nimpl Sayer[Int] {\n  fn say(x: Int) -> Unit ! Stdout { println(\"dep {x}\") }\n}\n", "use leak\n\nfn main() ! Console {\n  leak::say(7)\n}\n"),
        ("stats", "pub fn bench() ! RuntimeStats {\n  runtime_stats::reset()\n}\n", "use leak\n\nfn main() ! {RuntimeStats} {\n  leak::bench()\n}\n"),
    ];
    for (tag, lib, main) in cases {
        let t = TempDir::new(tag);
        t.write("leak/ker.toml", &manifest("leak", &[]));
        t.write("leak/src/lib.ker", lib);
        t.write("app/ker.toml", &manifest("app", &[("leak", "../leak")]));
        t.write("app/src/main.ker", main);
        t.write("app/ker.caps", "# no grants\n");
        let app = t.join("app");
        for args in [&["check"][..], &["run", "--eval"], &["build"]] {
            let o = ker(&app, args);
            assert_eq!(code(&o), 1, "{} {:?}: {}{}", tag, args, stdout(&o), stderr(&o));
            assert!(stderr(&o).contains("E_CAPS_UNGRANTED"), "{} {:?}: {}", tag, args, stderr(&o));
        }
    }
}

// ---------------------------------------------------------------------------
// A17/F-M5: ker.caps against the graph and ker.lock; trust.ker

#[test]
fn caps_grants_must_name_workspace_dependencies_and_match_the_lock() {
    let t = leak_workspace("unknown");
    let app = t.join("app");
    std::fs::write(app.join("ker.caps"), format!("[grant.ghost]\ndigest = \"sha256:{}\"\ncaps = [\"Clock\"]\n", "1".repeat(64))).unwrap();
    let o = ker(&app, &["check", "--json"]);
    assert_eq!(code(&o), 1);
    let j = json_of(&o);
    assert_eq!(jstr(&j, "code"), "E_CAPS_UNKNOWN_DEP");
    // F-M4: a protocol-2 envelope.
    assert_eq!(j.get("protocol").and_then(|v| v.as_i64()), Some(2));
    assert_eq!(j.get("ok").and_then(|v| v.as_bool()), Some(false));
    assert_eq!(jstr(&j, "tool"), "ker check");
    assert_eq!(jstr(&j, "tool_version"), "1.2.0");
    assert_eq!(j.get("diagnostics").and_then(|v| v.as_array()).map(|a| a.len()), Some(1));
    // The same envelope for test and build.
    for cmd in ["test", "build", "hash", "iface", "graph", "audit"] {
        let o = ker(&app, &[cmd, "--json"]);
        assert_eq!(jstr(&json_of(&o), "code"), "E_CAPS_UNKNOWN_DEP", "{}", cmd);
    }

    // A grant whose digest disagrees with ker.lock.
    let d = pin_digest(&app, "leak", "caps = [\"ReadFS\", \"WriteFS\"]\n");
    let graph = ker::pkg::lock::resolve_workspace(&app, &ker::pkg::lock::ResolveOptions::default()).unwrap();
    let good = graph.to_lockfile().to_toml();
    assert!(good.contains(&d), "{}", good);
    std::fs::write(app.join("ker.lock"), &good).unwrap();
    let o = ker(&app, &["check"]);
    assert_eq!(code(&o), 0, "a lock that agrees with the grant: {}", stderr(&o));
    std::fs::write(app.join("ker.lock"), good.replace(&d, &format!("sha256:{}", "2".repeat(64)))).unwrap();
    let o = ker(&app, &["check"]);
    assert_eq!(code(&o), 1);
    let e = stderr(&o);
    assert!(e.contains("E_LOCK") || e.contains("E_CAPS_DIGEST_MISMATCH"), "{}", e);
}

#[test]
fn trust_ker_is_loaded_and_verified_against_the_root_package() {
    let t = TempDir::new("trust");
    t.write("app/ker.toml", &manifest("app", &[]));
    let src = "fn fast_sqrt(x: Float) -> Float { x }\n\nfn main() ! Console {\n  println(show(fast_sqrt(4.0)))\n}\n";
    t.write("app/src/main.ker", src);
    let app = t.join("app");
    let record = |name: &str, digest: &str| {
        format!(
            "trusted pure {} {{\n  symbol = \"sqrt\"\n  foreign_lib_digest = \"sha256:{}\"\n  source_digest = \"{}\"\n  reviewer = \"jack\"\n  note = \"libm\"\n}}\n",
            name,
            "3".repeat(64),
            digest
        )
    };
    // A malformed file fails.
    std::fs::write(app.join("trust.ker"), "trusted pure {\n").unwrap();
    assert_eq!(code(&ker(&app, &["check"])), 1);
    // An unknown wrapper fails.
    std::fs::write(app.join("trust.ker"), record("nope", &format!("sha256:{}", "4".repeat(64)))).unwrap();
    let o = ker(&app, &["check"]);
    assert!(stderr(&o).contains("E_TRUST_UNKNOWN"), "{}", stderr(&o));
    // A stale source digest fails and names the current one.
    std::fs::write(app.join("trust.ker"), record("fast_sqrt", &format!("sha256:{}", "4".repeat(64)))).unwrap();
    let o = ker(&app, &["run"]);
    let e = stderr(&o);
    assert!(e.contains("E_TRUST_DIGEST_MISMATCH"), "{}", e);
    let i = e.find("it is now ").unwrap() + "it is now ".len();
    let now: String = e[i..].chars().take(71).collect();
    std::fs::write(app.join("trust.ker"), record("fast_sqrt", &now)).unwrap();
    let o = ker(&app, &["run"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    assert_eq!(stdout(&o), "4.0\n");
}

// ---------------------------------------------------------------------------
// A5/F-B1: lock digests

#[test]
fn tree_digest_skips_target_only_at_the_root_and_rejects_symlinks() {
    let t = TempDir::new("digest");
    t.write("p/ker.toml", &manifest("p", &[]));
    t.write("p/src/lib.ker", "pub fn one() -> Int = 1\n");
    t.write("p/src/target/helper.ker", "pub fn two() -> Int = 2\n");
    t.write("p/target/junk.txt", "build output\n");
    let d1 = compute_tree_digest(&t.join("p")).unwrap();
    t.write("p/target/junk.txt", "other build output\n");
    assert_eq!(compute_tree_digest(&t.join("p")).unwrap(), d1, "root target/ is skipped");
    t.write("p/src/target/helper.ker", "pub fn two() -> Int = 3\n");
    assert_ne!(compute_tree_digest(&t.join("p")).unwrap(), d1, "a nested `target` directory is source");
    #[cfg(unix)]
    {
        t.write("outside.txt", "secret\n");
        std::os::unix::fs::symlink(t.join("outside.txt"), t.join("p/src/link.ker")).unwrap();
        assert!(compute_tree_digest(&t.join("p")).is_err(), "a symlink escaping the package is rejected");
    }
}

#[test]
fn package_sources_reached_through_symlinks_are_rejected() {
    let t = TempDir::new("symsrc");
    t.write("app/ker.toml", &manifest("app", &[]));
    t.write("app/src/main.ker", "fn main() ! Console { println(\"hi\") }\n");
    t.write("elsewhere/util.ker", "pub fn f() -> Int = 1\n");
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(t.join("elsewhere/util.ker"), t.join("app/src/util.ker")).unwrap();
        let o = ker(&t.join("app"), &["check"]);
        assert_eq!(code(&o), 1, "{}", stdout(&o));
        assert!(stderr(&o).contains("symlink") || stderr(&o).contains("E_TREE_SYMLINK"), "{}", stderr(&o));
    }
}

// ---------------------------------------------------------------------------
// A11, F-L1: manifests

#[test]
fn keyword_package_names_are_rejected() {
    for name in ["fn", "test", "itest", "match", "true", "law"] {
        let m = format!("[package]\nname = \"{}\"\nversion = \"0.1.0\"\nedition = \"2026\"\n", name);
        assert!(parse_manifest(&m).is_err(), "`{}` accepted as a package name", name);
    }
    assert!(parse_manifest("[package]\nname = \"geometry\"\nversion = \"0.1.0\"\nedition = \"2026\"\n").is_ok());
}

#[test]
fn registry_packages_must_match_their_directory_name_and_version() {
    use ker::pkg::lock::{resolve_workspace, ResolveOptions};
    let t = TempDir::new("registry");
    let app = "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\nutil = { registry = \"../mirror\", version = \"^0.1.0\" }\n";
    t.write("app/ker.toml", app);
    // The 0.1.5 directory holds a manifest claiming 0.9.0.
    t.write("mirror/util/0.1.5/ker.toml", &manifest("util", &[]).replace("0.1.0", "0.9.0"));
    let e = resolve_workspace(&t.join("app"), &ResolveOptions::default()).unwrap_err();
    assert_eq!(e.code, "E_DEP_VERSION_MISMATCH", "{}", e.message);
    // A directory named `util` holding another package.
    t.write("mirror/util/0.1.5/ker.toml", &manifest("other", &[]).replace("0.1.0", "0.1.5"));
    let e = resolve_workspace(&t.join("app"), &ResolveOptions::default()).unwrap_err();
    assert_eq!(e.code, "E_DEP_NAME_MISMATCH", "{}", e.message);
    t.write("mirror/util/0.1.5/ker.toml", &manifest("util", &[]).replace("0.1.0", "0.1.5"));
    assert!(resolve_workspace(&t.join("app"), &ResolveOptions::default()).is_ok());
}

// ---------------------------------------------------------------------------
// A1: .kiface reuse covers parameter names, defaults and laws

#[test]
fn kiface_is_rebuilt_when_parameter_names_defaults_or_laws_change() {
    let t = TempDir::new("warm");
    t.write("lib/ker.toml", &manifest("lib", &[]));
    let base = "pub fn step(x: Int, delta: Int = 1) -> Int { x }\n\npub trait M[a] {\n  fn e() -> a\n  law id(x: a) { x == x }\n}\n";
    t.write("lib/src/lib.ker", base);
    let mut co = BuildCoordinator::new(&t.join("target"));
    co.build_workspace(&t.join("lib")).unwrap();
    for (from, to) in [("delta: Int = 1", "by: Int = 1"), ("by: Int = 1", "by: Int = 2"), ("x == x", "not (x != x)")] {
        let text = std::fs::read_to_string(t.join("lib/src/lib.ker")).unwrap().replace(from, to);
        std::fs::write(t.join("lib/src/lib.ker"), text).unwrap();
        let wb = co.build_workspace(&t.join("lib")).unwrap();
        assert_eq!(wb.get("lib").unwrap().outcome, BuildOutcome::Rebuilt, "{} -> {} reused a stale .kiface", from, to);
    }
    // A comment-only edit stays warm.
    let text = std::fs::read_to_string(t.join("lib/src/lib.ker")).unwrap();
    std::fs::write(t.join("lib/src/lib.ker"), format!("// note\n{}", text)).unwrap();
    assert_eq!(co.build_workspace(&t.join("lib")).unwrap().get("lib").unwrap().outcome, BuildOutcome::Warm);
}

// ---------------------------------------------------------------------------
// A19: the .kiface decoder is bounded

#[test]
fn kiface_decoder_survives_corrupted_counts() {
    let k = extract_kiface_from_source("lib", "lib", "pub fn f(x: Int) -> Int = x + 1\npub type T = A | B(Int)\npub fn g(x: Int, y: String) -> String = y\n").unwrap();
    let bytes = k.encode();
    assert_eq!(Kiface::decode(&bytes).unwrap(), k);
    for i in 0..bytes.len().saturating_sub(4) {
        let mut b = bytes.clone();
        b[i..i + 4].copy_from_slice(&[0xff, 0xff, 0xff, 0x7f]);
        let _ = Kiface::decode(&b); // must return, never panic or reserve gigabytes
    }
    for n in 0..bytes.len() {
        assert!(Kiface::decode(&bytes[..n]).is_err());
    }
}

// ---------------------------------------------------------------------------
// A13: the build id names the executable

#[test]
fn compiler_build_id_includes_an_executable_digest() {
    let id = ker::pkg::compiler_build_id();
    assert!(id.starts_with(ker::pkg::COMPILER_BUILD_ID), "{}", id);
    let (_, exe) = id.split_once("+exe.").unwrap_or_else(|| panic!("{}", id));
    assert_eq!(exe.len(), 32);
    assert!(exe.chars().all(|c| c.is_ascii_hexdigit()));
    assert_eq!(ker::pkg::compiler_build_id(), id, "stable within a process");
}

// ---------------------------------------------------------------------------
// A12/F-M1: native objects are verified on reuse

#[test]
fn corrupted_native_objects_are_rebuilt_not_linked() {
    let t = TempDir::new("objs");
    t.write("lib/ker.toml", &manifest("lib", &[]));
    t.write("lib/src/lib.ker", "pub fn twice(x: Int) -> Int = x * 2\n");
    t.write("app/ker.toml", &manifest("app", &[("lib", "../lib")]));
    t.write("app/src/main.ker", "use lib\n\nfn main() ! Console {\n  println(show(lib::twice(21)))\n}\n");
    let app = t.join("app");
    let o = ker(&app, &["build", "--json"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let j = json_of(&o);
    assert_eq!(jstr(&j, "tool_version"), "1.2.0");
    let objects = j.get("objects").and_then(|v| v.as_array()).unwrap().to_vec();
    let obj = app.join(jstr(&objects[0], "object"));
    // rc3: objects are content-addressed; the stamp is `<pkg>.ostamp` beside them.
    let stamp = std::fs::read_to_string(obj.parent().unwrap().join("lib.ostamp")).unwrap();
    assert_eq!(stamp.lines().count(), 5, "header, inputs, scope policy, .o and .osyms digests:\n{}", stamp);
    // Reused while intact.
    let o = ker(&app, &["build", "--json"]);
    assert_eq!(json_of(&o).get("objects_compiled").and_then(|v| v.as_i64()), Some(0));
    // Corrupt the object: it is rebuilt, and the program still runs.
    std::fs::write(&obj, b"not an object").unwrap();
    let o = ker(&app, &["build", "--json"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let j2 = json_of(&o);
    assert_eq!(j2.get("objects_compiled").and_then(|v| v.as_i64()), Some(1));
    // Re-read the active content-addressed object path (ELF .o hashes can change on rebuild).
    let objects2 = j2.get("objects").and_then(|v| v.as_array()).unwrap();
    let obj2 = app.join(jstr(&objects2[0], "object"));
    // The same for the symbol manifest.
    let syms = obj2.with_extension("osyms");
    let text = std::fs::read_to_string(&syms).unwrap();
    std::fs::write(&syms, text.replace("sym ", "sym x")).unwrap();
    let o = ker(&app, &["build", "--json"]);
    assert_eq!(json_of(&o).get("objects_compiled").and_then(|v| v.as_i64()), Some(1));
    // And the cached client object.
    let mut clients = Vec::new();
    find_client_objects(&t.0, &mut clients);
    assert!(!clients.is_empty(), "no cached client object under {}", t.0.display());
    for p in &clients {
        std::fs::write(p, b"junk").unwrap();
    }
    let o = ker(&app, &["run", "--native"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    assert_eq!(stdout(&o), "42\n");
}

fn find_client_objects(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let p = e.path();
        if p.is_dir() {
            find_client_objects(&p, out);
        } else if p.extension().and_then(|x| x.to_str()) == Some("o") && p.file_name().unwrap().to_string_lossy().starts_with("client-") {
            out.push(p);
        }
    }
}

// ---------------------------------------------------------------------------
// A16/F-H3: every module is checked; `ker test` loads tests/ and dev-deps

#[test]
fn unimported_modules_are_type_checked_and_tests_dir_is_discovered() {
    let t = TempDir::new("modules");
    let mut m = manifest("app", &[]);
    m.push_str("\n[dev-dependencies]\nfixtures = { path = \"../fixtures\" }\n");
    t.write("app/ker.toml", &m);
    t.write("app/src/lib.ker", "pub total fn one() -> Int = 1\n");
    t.write("app/src/orphan.ker", "fn bad() -> Int = \"not an int\"\n");
    t.write("fixtures/ker.toml", &manifest("fixtures", &[]));
    t.write("fixtures/src/lib.ker", "pub total fn forty_two() -> Int = 42\n");
    let app = t.join("app");
    let o = ker(&app, &["check"]);
    assert_eq!(code(&o), 1, "an unimported module with a type error must fail:\n{}", stdout(&o));
    std::fs::write(app.join("src/orphan.ker"), "test \"orphan module test\" { assert(1 == 1) }\n").unwrap();
    t.write("app/tests/integration.ker", "use app\nuse fixtures\n\ntest \"from tests dir\" { assert(app::one() + fixtures::forty_two() == 43) }\n");
    let o = ker(&app, &["test", "--json", "--no-cache"]);
    assert_eq!(code(&o), 0, "{}{}", stdout(&o), stderr(&o));
    let j = json_of(&o);
    let names: Vec<String> = j.get("tests").and_then(|v| v.as_array()).unwrap().iter().map(|t| jstr(t, "name").to_string()).collect();
    assert!(names.contains(&"orphan module test".to_string()), "{:?}", names);
    assert!(names.contains(&"from tests dir".to_string()), "{:?}", names);
}

// ---------------------------------------------------------------------------
// A3, A14, A2, A8: test identity, itest, cache keys, gates

#[test]
fn same_named_tests_in_two_modules_are_distinct_and_itests_always_run_live() {
    let t = TempDir::new("ident");
    t.write("app/ker.toml", &manifest("app", &[]));
    t.write("app/src/lib.ker", "pub total fn one() -> Int = 1\n");
    t.write("app/src/a.ker", "test \"same\" { assert(1 + 1 == 2) }\n");
    t.write("app/src/b.ker", "test \"same\" { assert(1 + 1 == 3) }\n");
    t.write("app/fixture.txt", "live data\n");
    t.write("app/src/live.ker", "itest \"reads the real file\" {\n  println(\"itest ran\")\n  match read_file(\"fixture.txt\") { Ok(s) => assert(s == \"live data\\n\"), Err(_) => assert(false) }\n}\n");
    let app = t.join("app");
    let first = ker(&app, &["test", "--json"]);
    assert_eq!(code(&first), 1, "b::same fails");
    let j = json_of(&first);
    let tests = j.get("tests").and_then(|v| v.as_array()).unwrap().to_vec();
    let same: Vec<&Json> = tests.iter().filter(|t| jstr(t, "name") == "same").collect();
    assert_eq!(same.len(), 2, "both modules' `same` ran:\n{}", j.to_pretty());
    let itest = tests.iter().find(|t| jstr(t, "name") == "reads the real file").unwrap();
    assert_eq!(jstr(itest, "status"), "passed", "{}", itest.to_pretty());
    // Second run: the passing `same` is cached, the failing one and the
    // itest run again.
    let second = ker(&app, &["test", "--json"]);
    let j = json_of(&second);
    let cache = j.get("cache").unwrap();
    assert_eq!(cache.get("hits").and_then(|v| v.as_i64()), Some(1), "{}", j.to_pretty());
    assert_eq!(cache.get("itest_never_cached").and_then(|v| v.as_i64()), Some(1));
    let ran: Vec<String> = j.get("tests").and_then(|v| v.as_array()).unwrap().iter().map(|t| jstr(t, "name").to_string()).collect();
    assert!(ran.contains(&"same".to_string()) && ran.contains(&"reads the real file".to_string()), "{:?}", ran);
    // A filter never turns an itest into a cache hit.
    let o = ker(&app, &["test", "--filter", "reads"]);
    assert!(stdout(&o).contains("1 itest (never cached)"), "{}", stdout(&o));
}

/// The report names the module of a test whose name another module shares,
/// and its replay command selects exactly that test with `--in`.
#[test]
fn same_named_tests_in_two_modules_are_reported_and_replayed_by_module() {
    let t = TempDir::new("ident-replay");
    t.write("app/ker.toml", &manifest("app", &[]));
    t.write("app/src/lib.ker", "pub total fn one() -> Int = 1\n\ntest \"alone\" { assert(true) }\n");
    t.write("app/src/a.ker", "test \"same\" { assert(true) }\ntest \"p\" (x: Int) { x < 50 }\n");
    t.write("app/src/b.ker", "test \"same\" { assert(true) }\ntest \"p\" (x: Int) { x > -50 }\n");
    let app = t.join("app");
    let o = ker(&app, &["test", "--no-cache"]);
    let s = stdout(&o);
    for line in ["ok    test \"same\" in pkg:app/src/a.ker\n", "ok    test \"same\" in pkg:app/src/b.ker\n", "ok    test \"alone\"\n"] {
        assert!(s.contains(line), "missing {line:?}:\n{s}");
    }
    let replay = s.lines().find(|l| l.contains("replay:") && l.contains("pkg:app/src/b.ker")).unwrap_or_else(|| panic!("{s}"));
    let args: Vec<&str> = replay.split("replay: ker ").nth(1).unwrap().split_whitespace().collect();
    assert_eq!(args, ["test", "--seed", "42", "--in", "pkg:app/src/b.ker", "--exact", "--filter", "p", "."]);
    let again = ker(&app, &[&args[..args.len() - 1], &["--no-cache"]].concat());
    let s = stdout(&again);
    assert!(s.contains("1 ran") && s.contains("FAIL  test \"p\" in pkg:app/src/b.ker"), "{s}");
    // A source named otherwise selects nothing, and says so.
    let o = ker(&app, &["test", "--in", "b.ker", "."]);
    assert_eq!(code(&o), 1, "{}", stdout(&o));
    assert!(stderr(&o).contains("E_TEST_UNKNOWN_SOURCE") && stderr(&o).contains("did you mean `pkg:app/src/b.ker`"), "{}", stderr(&o));
}

/// The passing law's cached result answers for that law only, never for the
/// failing one of another module's trait or effect of the same name.
#[test]
fn a_failing_law_fails_on_every_run_beside_a_passing_law_of_the_same_short_name() {
    let t = TempDir::new("law-names");
    t.write("dep/ker.toml", &manifest("dep", &[]));
    t.write("dep/src/lib.ker", "pub trait M[a] {\n  fn m1(x: a) -> a\n  law c(x: a) { m1(x) == x }\n}\npub effect S {\n  d_op(x: Int) -> Int\n  law c(x: Int) { d_op(x) == x }\n}\n");
    t.write("app/ker.toml", &manifest("app", &[("dep", "../dep")]));
    let decls = "use dep\ntrait M[a] {\n  fn m2(x: a) -> a\n  law c(x: a) { m2(x) == x }\n}\neffect S {\n  a_op(x: Int) -> Int\n  law c(x: Int) { a_op(x) == x }\n}\nfn main() {}\n";
    // Which of the two laws fails: the dependency's, then the app's own.
    for (theirs, ours) in [(1, 0), (0, 1)] {
        t.write("app/src/main.ker", &format!("{decls}impl dep::M[Int] {{ fn m1(x: Int) -> Int = x + {theirs} }}\nimpl M[Int] {{ fn m2(x: Int) -> Int = x + {ours} }}\nfn h(body: () -> a ! {{dep::S | e}}) -> a ! e {{ handle body() {{ dep::d_op(x) => resume(x + {theirs}) }} }}\nfn g(body: () -> a ! {{S | e}}) -> a ! e {{ handle body() {{ a_op(x) => resume(x + {ours}) }} }}\ntest laws dep::S for h\ntest laws S for g\n"));
        for cached in [0, 2] {
            let o = ker(&t.join("app"), &["test"]);
            let s = stdout(&o);
            assert_eq!(code(&o), 1, "{s}{}", stderr(&o));
            assert!(s.contains(&format!("result: 2 passed ({cached} cached), 2 failed")), "{s}");
            let failing = if theirs == 1 { ["dep::M[Int]::c (", "dep::S::c for h ("] } else { ["M[Int]::c (", "S::c for g ("] };
            assert!(failing.iter().all(|n| s.contains(&format!("FAIL  law {n}"))), "{s}");
        }
    }
    // The name selects that one law again.
    let o = ker(&t.join("app"), &["test", "--no-cache", "--exact", "--filter", "law dep::M[Int]::c"]);
    assert!(code(&o) == 0 && stdout(&o).contains("ok    law dep::M[Int]::c (") && stdout(&o).contains("result: 1 passed (0 cached), 0 failed"), "{}", stdout(&o));
}

#[test]
fn an_in_that_names_no_source_is_one_json_document_for_a_file_and_a_package() {
    let t = TempDir::new("in-nowhere");
    t.write("app/ker.toml", &manifest("app", &[]));
    t.write("app/src/lib.ker", "test \"t\" { assert(true) }\n");
    for target in [".", "src/lib.ker"] {
        let o = ker(&t.join("app"), &["test", "--json", "--in", "nowhere", target]);
        let doc = Json::parse(&stdout(&o)).unwrap_or_else(|e| panic!("{target}: {e}\n{}", stdout(&o)));
        let get = |k: &str| doc.get(k).and_then(Json::as_str).map(str::to_string);
        assert_eq!(code(&o), 1, "{target}: {}", stdout(&o));
        assert_eq!((get("phase").as_deref(), get("code").as_deref()), (Some("select"), Some("E_TEST_UNKNOWN_SOURCE")), "{target}: {}", stdout(&o));
        assert!(stderr(&o).starts_with("error[E_TEST_UNKNOWN_SOURCE]: `--in nowhere` names no source of this program"), "{target}: {}", stderr(&o));
    }
}

#[test]
fn test_cache_keys_follow_impl_bodies_and_the_contracts_mode() {
    let t = TempDir::new("cachekey");
    t.write("app/ker.toml", &manifest("app", &[]));
    t.write("app/src/lib.ker", "pub trait Size[a] {\n  fn size(x: a) -> Int\n}\n\nimpl Size[Int] {\n  fn size(x: Int) -> Int = 1\n}\n\npub total fn two() -> Int = 2\n");
    t.write("app/tests/t.ker", "use app\n\ntest \"dispatch\" {\n  let ok = app::size(5) == 1\n  assert ok\n}\n\ntest \"plain\" { assert(app::two() == 2) }\n");
    let app = t.join("app");
    let hits = |args: &[&str]| -> i64 {
        let mut a = vec!["test", "--json"];
        a.extend_from_slice(args);
        let o = ker(&app, &a);
        json_of(&o).get("cache").and_then(|c| c.get("hits")).and_then(|v| v.as_i64()).unwrap_or(-1)
    };
    assert_eq!(hits(&[]), 0);
    assert_eq!(hits(&[]), 2);
    // A8: the contracts mode is part of the key.
    assert_eq!(hits(&["--contracts", "verify-proved"]), 0);
    assert_eq!(hits(&["--contracts", "verify-proved"]), 2);
    // A2: editing the impl body re-runs the test that dispatches to it.
    let lib = std::fs::read_to_string(app.join("src/lib.ker")).unwrap().replace("Int = 1\n}", "Int = 2\n}");
    std::fs::write(app.join("src/lib.ker"), lib).unwrap();
    let o = ker(&app, &["test", "--json"]);
    assert_eq!(code(&o), 1, "the changed impl must be observed:\n{}", stdout(&o));
}

#[test]
fn a_dependency_impl_edit_invalidates_a_cached_test_that_dispatches_to_it() {
    let t = TempDir::new("depimpl");
    t.write("dep/ker.toml", &manifest("dep", &[]));
    t.write("dep/src/lib.ker", "pub trait Pick[a] {\n  fn pick(x: a) -> Int\n}\n\nimpl Pick[Int] {\n  fn pick(x: Int) -> Int = 1\n}\n");
    t.write("app/ker.toml", &manifest("app", &[("dep", "../dep")]));
    t.write("app/src/main.ker", "use dep\n\nfn main() ! Console { println(show(dep::pick(0))) }\n\ntest \"picks\" {\n  let ok = dep::pick(0) == 1\n  assert ok\n}\n");
    let app = t.join("app");
    assert_eq!(code(&ker(&app, &["test"])), 0);
    let o = ker(&app, &["test"]);
    assert_eq!(code(&o), 0);
    assert!(stdout(&o).contains("1 hit(s)"), "{}", stdout(&o));
    t.write("dep/src/lib.ker", "pub trait Pick[a] {\n  fn pick(x: a) -> Int\n}\n\nimpl Pick[Int] {\n  fn pick(x: Int) -> Int = 2\n}\n");
    let o = ker(&app, &["test"]);
    assert_eq!(code(&o), 1, "a stale cached pass:\n{}", stdout(&o));
}

#[test]
fn a_cached_root_test_never_masks_a_same_named_dependency_itest() {
    let t = TempDir::new("depitest");
    t.write("dep/ker.toml", &manifest("dep", &[]));
    t.write("dep/src/lib.ker", "pub total fn one() -> Int = 1\n\nitest \"same\" { assert(false) }\n");
    t.write("app/ker.toml", &manifest("app", &[("dep", "../dep")]));
    t.write("app/src/main.ker", "use dep\n\nfn main() ! Console { println(show(dep::one())) }\n\ntest \"same\" { assert(dep::one() == 1) }\n");
    let app = t.join("app");
    // rc3: the root `ker test` runs only the root package's tests, so the
    // dependency's failing itest never runs, cached or not.
    let runs: Vec<i32> = (0..3).map(|_| code(&ker(&app, &["test"]))).collect();
    assert_eq!(runs, vec![0, 0, 0], "a cache hit changed the result");
    assert_eq!(code(&ker(&app, &["test", "--no-cache"])), 0);
}

#[test]
fn package_mode_honours_strict_contracts_and_the_hole_gate() {
    let t = TempDir::new("gates");
    t.write("app/ker.toml", &manifest("app", &[]));
    t.write("app/src/main.ker", "fn area(w: Int, h: Int) -> Int {\n  ?answer\n}\n\nfn main() ! Console {\n  println(\"hi\")\n}\n\ntest \"t\" { assert(true) }\n");
    let app = t.join("app");
    assert_eq!(code(&ker(&app, &["check"])), 0);
    // Human output names the gate in the diagnostic header; JSON carries the
    // code.
    for (args, header, code_) in [
        (&["check", "--strict"][..], "HOLE IN STRICT", "E_HOLE_IN_STRICT"),
        (&["test"][..], "HOLE IN TEST", "E_HOLE_IN_TEST"),
        (&["build"][..], "E_HOLE_IN_BUILD", "E_HOLE_IN_BUILD"),
        (&["build", "--release"][..], "E_HOLE_IN_BUILD", "E_HOLE_IN_BUILD"),
    ] {
        let o = ker(&app, args);
        assert_eq!(code(&o), 1, "{:?}: {}", args, stderr(&o));
        let all = format!("{}{}", stdout(&o), stderr(&o));
        assert!(all.contains(header), "{:?}: {}", args, all);
        let mut a = args.to_vec();
        a.push("--json");
        let o = ker(&app, &a);
        assert_eq!(code(&o), 1, "{:?}", a);
        assert!(stdout(&o).contains(&format!("\"code\": \"{}\"", code_)), "{:?}: {}", a, stdout(&o));
        json_of(&o);
    }
    let o = ker(&app, &["check", "--contracts", "bogus"]);
    assert_eq!(code(&o), 2, "{}", stderr(&o));
    for mode in ["default", "verify-proved"] {
        assert_eq!(code(&ker(&app, &["check", "--contracts", mode])), 0, "{}", mode);
    }
}

// ---------------------------------------------------------------------------
// F-M2: vacuous `requires`

#[test]
fn a_law_whose_requires_accepts_no_sample_fails() {
    let t = TempDir::new("vacuous");
    t.write("v.ker", "trait T[a] {\n  fn m(x: a) -> a\n  law l(x: a) requires m(x) != x { false }\n}\n\nimpl T[Int] { fn m(x: Int) -> Int = x }\n");
    let o = ker(&t.0, &["test", "--json", "v.ker"]);
    assert_eq!(code(&o), 1, "{}", stdout(&o));
    assert!(stdout(&o).contains("E_PROP_VACUOUS"), "{}", stdout(&o));
    // A guard that accepts some samples counts only those.
    t.write("ok.ker", "trait T[a] {\n  fn m(x: a) -> a\n  fn n(x: a) -> Int\n  law pos(x: a) requires n(x) > 0 { m(x) == x }\n}\n\nimpl T[Int] { fn m(x: Int) -> Int = x\n  fn n(x: Int) -> Int = x }\n");
    let o = ker(&t.0, &["test", "ok.ker"]);
    assert_eq!(code(&o), 0, "{}{}", stdout(&o), stderr(&o));
}

// ---------------------------------------------------------------------------
// A18: doctests see the package

#[test]
fn doc_test_compiles_examples_against_the_package() {
    let t = TempDir::new("doctest");
    t.write("demo/ker.toml", &manifest("demo", &[]));
    t.write(
        "demo/src/lib.ker",
        "/// Doubles.\n///\n/// ```ker\n/// use demo\n/// test \"uses the package\" { assert(demo::double(2) == 4) }\n/// ```\n///\n/// ```ker,compile_fail\n/// use demo\n/// test \"wrong type\" { assert(demo::double(\"x\") == 4) }\n/// ```\npub total fn double(n: Int) -> Int = n * 2\n",
    );
    let o = ker(&t.join("demo"), &["doc", "--test", "--json", "."]);
    assert_eq!(code(&o), 0, "{}{}", stdout(&o), stderr(&o));
    let j = json_of(&o);
    assert_eq!(j.get("passed").and_then(|v| v.as_i64()), Some(2), "{}", j.to_pretty());
}

// ---------------------------------------------------------------------------
// Integration (Astra #18 + Stream B docgen): `ker doc --test` uses the
// package loader and the docgen fence parser

#[test]
fn doc_test_resolves_package_modules_and_compile_fail_needs_a_real_error() {
    let t = TempDir::new("doctest-loader");
    t.write("demo/ker.toml", &manifest("demo", &[]));
    t.write("demo/src/shapes.ker", "pub total fn square(n: Int) -> Int = n * n\n");
    // The second block compiles once `use demo::shapes` resolves, so a
    // `compile_fail` there must fail; it passed when the CLI lost its loader.
    t.write(
        "demo/src/lib.ker",
        "use demo::shapes\n\n/// Squares and doubles.\n///\n/// ```ker\n/// use demo::shapes\n/// test \"module\" { assert(shapes::square(3) == 9) }\n/// ```\n///\n/// ```ker,compile_fail\n/// use demo::shapes\n/// test \"compiles\" { assert(shapes::square(2) == 4) }\n/// ```\npub total fn quad(n: Int) -> Int = shapes::square(n) * 2\n",
    );
    let demo = t.join("demo");
    let o = ker(&demo, &["doc", "--test", "--json", "."]);
    assert_eq!(code(&o), 1, "a compile_fail example that compiles must fail:\n{}{}", stdout(&o), stderr(&o));
    let j = json_of(&o);
    assert_eq!(j.get("passed").and_then(|v| v.as_i64()), Some(1), "{}", j.to_pretty());
    assert_eq!(j.get("failed").and_then(|v| v.as_i64()), Some(1), "{}", j.to_pretty());
    // With a genuine error the compile_fail example passes.
    let lib = std::fs::read_to_string(demo.join("src/lib.ker")).unwrap().replace("shapes::square(2) == 4", "shapes::square(\"x\") == 4");
    std::fs::write(demo.join("src/lib.ker"), lib).unwrap();
    let o = ker(&demo, &["doc", "--test", "--json", "."]);
    assert_eq!(code(&o), 0, "{}{}", stdout(&o), stderr(&o));
    assert_eq!(json_of(&o).get("passed").and_then(|v| v.as_i64()), Some(2));

    // A Markdown page next to the package: `~~~` and longer fences are
    // examples, an unterminated fence fails, and `use` resolves siblings.
    t.write("docs/helper.ker", "pub total fn seven() -> Int = 7\n");
    t.write("docs/guide.md", "# Guide\n\n~~~ker\nuse helper\ntest \"tilde\" { assert(helper::seven() == 7) }\n~~~\n\n````ker\ntest \"four\" { assert(1 + 1 == 2) }\n````\n");
    let o = ker(&t.0, &["doc", "--test", "--json", "docs/guide.md"]);
    assert_eq!(code(&o), 0, "{}{}", stdout(&o), stderr(&o));
    assert_eq!(json_of(&o).get("passed").and_then(|v| v.as_i64()), Some(2), "{}", stdout(&o));
    t.write("docs/broken.md", "# Broken\n\n```ker\ntest \"never closed\" { assert(false) }\n");
    let o = ker(&t.0, &["doc", "--test", "--json", "docs/broken.md"]);
    assert_eq!(code(&o), 1, "{}", stdout(&o));
    assert!(stdout(&o).contains("E_DOCTEST_UNTERMINATED"), "{}", stdout(&o));
}

#[test]
fn doc_test_checks_vacuous_laws_and_isolates_package_and_dep_tests() {
    // `ker doc --test` must fail vacuous guarded laws with
    // `E_PROP_VACUOUS`, and must run only the doctest snippet's own tests
    // (not the root package's `itest`s or a dependency's tests).
    let t = TempDir::new("doctest-isolation");
    t.write(
        "vacuous.md",
        "# Vacuous\n\n```ker\ntrait Vac[a] {\n  fn f(x: a) -> a\n  law never(x: a) requires false { f(x) == x }\n}\nimpl Vac[Int] { fn f(x: Int) -> Int = x }\n```\n",
    );
    let o = ker(&t.0, &["doc", "--test", "--json", "vacuous.md"]);
    assert_eq!(code(&o), 1, "vacuous guarded law in doctest must fail:\n{}{}", stdout(&o), stderr(&o));
    assert!(stdout(&o).contains("E_PROP_VACUOUS"), "expected E_PROP_VACUOUS:\n{}", stdout(&o));

    t.write("dep/ker.toml", &manifest("dep", &[]));
    t.write(
        "dep/src/lib.ker",
        "pub total fn inc(x: Int) -> Int = x + 1\ntest \"dep_failing_test\" { assert(false) }\n",
    );
    t.write("app/ker.toml", &manifest("app", &[("dep", "../dep")]));
    t.write(
        "app/src/lib.ker",
        "use dep::{inc}\n\n/// Increments twice.\n///\n/// ```ker\n/// use app::{inc2}\n/// test \"doc_ok\" { assert(inc2(1) == 3) }\n/// ```\n///\n/// ```ker\n/// use app::{inc2}\n/// fn main() ! Console { println(show(inc2(2))) }\n/// ```\npub total fn inc2(x: Int) -> Int = inc(inc(x))\n\nitest \"live_clock\" {\n  let t = now_ms()\n  assert(t > 1000000000000)\n}\n",
    );
    let o2 = ker(&t.join("app"), &["doc", "--test", "--json", "."]);
    assert_eq!(code(&o2), 0, "package doctest must not run app itests or dep tests:\n{}{}", stdout(&o2), stderr(&o2));
    let j = json_of(&o2);
    assert_eq!(j.get("passed").and_then(|v| v.as_i64()), Some(2), "{}", j.to_pretty());
    assert_eq!(j.get("failed").and_then(|v| v.as_i64()), Some(0), "{}", j.to_pretty());
}
