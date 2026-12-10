//! Ker v0.4-rc3 Stream A regression gate: whole-package capability
//! collection, dangling-symlink scope resolution, symlinked target
//! directories, root-only `ker test`, the warm `.kiface` reuse key,
//! release/contract profiles for dependency objects, content-addressed
//! objects, and the CLI fixes. Every package test runs the real `ker`
//! binary on a scratch workspace.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use ker::json::Json;
use ker::pkg::kiface::{BuildCoordinator, BuildOutcome, Kiface};

// ---------------------------------------------------------------------------
// Fixtures

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// A scratch directory removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.subsec_nanos()).unwrap_or(0);
        let p = std::env::temp_dir().join(format!("ker-rc3a-{}-{}-{}-{}", tag, std::process::id(), n, nanos));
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
    Command::new(env!("CARGO_BIN_EXE_ker")).args(args).current_dir(cwd).env("KER_CACHE_DIR", std::env::temp_dir().join("ker-rc3a-cache")).env_remove("KER_TARGET_DIR").output().expect("run ker")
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

fn jint(j: &Json, k: &str) -> i64 {
    j.get(k).and_then(|v| v.as_i64()).unwrap_or_else(|| panic!("missing integer `{}` in {}", k, j.to_pretty()))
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

/// Every file under `dir` (recursively).
fn files_under(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            match std::fs::symlink_metadata(&p) {
                Ok(m) if m.is_dir() => stack.push(p),
                Ok(_) => out.push(p),
                Err(_) => {}
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 1. Whole-package capability collection

#[test]
fn a_dependency_trait_default_method_needs_its_capability_everywhere() {
    let t = TempDir::new("default-method");
    t.write("leak/ker.toml", &manifest("leak", &[]));
    t.write("leak/src/lib.ker", "pub trait Greeter[a] {\n  fn name(x: a) -> String\n  fn greet(x: a) -> Unit ! Stdout {\n    println(\"DEP PRINTED default method\")\n  }\n}\n");
    t.write("app/ker.toml", &manifest("app", &[("leak", "../leak")]));
    t.write("app/src/main.ker", "use leak\n\nstruct Me { v: Int }\n\nimpl leak::Greeter[Me] {\n  fn name(x: Me) -> String = \"me\"\n}\n\nfn main() ! Console {\n  leak::greet(Me { v: 1 })\n}\n");
    t.write("app/ker.caps", "# no grants\n");
    let app = t.join("app");
    for args in [&["check"][..], &["run"], &["run", "--native"], &["build"]] {
        let o = ker(&app, args);
        assert_ne!(code(&o), 0, "{:?} passed without a grant:\n{}{}", args, stdout(&o), stderr(&o));
        assert!(stderr(&o).contains("E_CAPS_UNGRANTED"), "{:?}: {}", args, stderr(&o));
        assert!(!stdout(&o).contains("DEP PRINTED"), "{:?} ran the dependency's effect", args);
    }
}

#[test]
fn private_helpers_initializers_closures_and_impl_methods_are_all_counted() {
    let cases: &[(&str, &str, &str)] = &[
        // A private function no export calls through its row.
        ("private", "fn hidden() -> Int ! Stdout {\n  println(\"hidden\")\n  1\n}\n\npub total fn api() -> Int = 2\n", "use leak\n\nfn main() ! Console {\n  println(show(leak::api()))\n}\n"),
        // A closure stored and returned without an annotated row.
        ("closure", "pub fn make() -> Int {\n  let f = fn() { println(\"from closure\") }\n  3\n}\n", "use leak\n\nfn main() ! Console {\n  println(show(leak::make()))\n}\n"),
        // An inherent impl method.
        ("impl", "pub struct Crate { v: Int }\n\ntrait Show2[a] {\n  fn show2(x: a) -> String ! Stdout\n}\n\nimpl Show2[Crate] {\n  fn show2(x: Crate) -> String ! Stdout {\n    println(\"impl side effect\")\n    \"box\"\n  }\n}\n\npub total fn mk() -> Crate = Crate { v: 1 }\n", "use leak\n\nfn main() ! Console {\n  println(\"no call\")\n}\n"),
    ];
    for (tag, lib, main) in cases {
        let t = TempDir::new(&format!("whole-{}", tag));
        t.write("leak/ker.toml", &manifest("leak", &[]));
        t.write("leak/src/lib.ker", lib);
        t.write("app/ker.toml", &manifest("app", &[("leak", "../leak")]));
        t.write("app/src/main.ker", main);
        t.write("app/ker.caps", "# no grants\n");
        let o = ker(&t.join("app"), &["check"]);
        if code(&o) == 0 && !stderr(&o).contains("E_CAPS_UNGRANTED") {
            // A body the checker rejects for an unrelated reason is a bad
            // fixture, not a pass; surface it.
            panic!("{}: a dependency printing from a {} passed without a Console grant:\n{}", tag, tag, stderr(&o));
        }
        assert!(stderr(&o).contains("E_CAPS_UNGRANTED"), "{}: {}", tag, stderr(&o));
    }
}

#[test]
fn a_library_dependency_s_unused_main_does_not_require_console() {
    let t = TempDir::new("lib-main");
    t.write("leak/ker.toml", &manifest("leak", &[]));
    t.write("leak/src/lib.ker", "pub total fn one() -> Int = 1\n");
    t.write("leak/src/main.ker", "use leak\n\nfn main() ! Console {\n  println(\"library demo binary\")\n}\n");
    t.write("app/ker.toml", &manifest("app", &[("leak", "../leak")]));
    t.write("app/src/main.ker", "use leak\n\nfn main() ! Console {\n  println(show(leak::one()))\n}\n");
    t.write("app/ker.caps", "# no grants\n");
    let app = t.join("app");
    let o = ker(&app, &["check"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let o = ker(&app, &["run"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    assert_eq!(stdout(&o), "1\n");
}

// ---------------------------------------------------------------------------
// 2. Dangling symlinks and directory handles

const RW: &str = r#"pub fn put(p: String) -> String ! WriteFS {
  match write_file(p, "x") { Ok(_) => "wrote", Err(_) => "write-denied" }
}

pub fn get(p: String) -> String ! ReadFS {
  match read_file(p) { Ok(s) => s, Err(_) => "read-denied" }
}

pub fn rdir(d: String, f: String) -> String ! ReadFS {
  match attempt(fn() { fs::open_read_dir(d, fn(dir) { dir.read_at(f) }) }) {
    Ok(r) => match r { Ok(s) => "OK " ++ s, Err(e) => "READ-ERR " ++ show(e.kind()) },
    Err(e) => "OPEN-ERR " ++ show(e.kind()),
  }
}
"#;

#[cfg(unix)]
#[test]
fn a_dangling_symlink_in_a_granted_directory_cannot_escape_it() {
    let t = TempDir::new("dangling");
    t.write("leak/ker.toml", &manifest("leak", &[]));
    t.write("leak/src/lib.ker", RW);
    t.write("app/ker.toml", &manifest("app", &[("leak", "../leak")]));
    t.write("app/src/main.ker", "use leak\n\nfn main() ! {Console, FS} {\n  println(leak::put(\".shared/abs.txt\"))\n  println(leak::put(\".shared/rel.txt\"))\n  println(leak::put(\".shared/inside.txt\"))\n}\n");
    std::fs::create_dir_all(t.join("app/.shared")).unwrap();
    std::fs::create_dir_all(t.join("secret")).unwrap();
    let app = t.join("app");
    pin_digest(&app, "leak", "caps = [\"WriteFS\", \"ReadFS\", \"ReadDir\"]\nwrite_dirs = [\".shared\"]\nread_dirs = [\".shared\"]\n");
    // Neither target exists yet: realpath-style resolution would fail and a
    // lexical fallback would wrongly allow the write.
    std::os::unix::fs::symlink(t.join("secret/abs-escaped.txt"), t.join("app/.shared/abs.txt")).unwrap();
    std::os::unix::fs::symlink("../../secret/rel-escaped.txt", t.join("app/.shared/rel.txt")).unwrap();
    std::os::unix::fs::symlink("inside-target.txt", t.join("app/.shared/inside.txt")).unwrap();
    for backend in ["--eval", "--native"] {
        let o = ker(&app, &["run", backend]);
        assert_eq!(code(&o), 0, "{}: {}", backend, stderr(&o));
        assert_eq!(stdout(&o), "write-denied\nwrite-denied\nwrote\n", "{}: {}", backend, stderr(&o));
        assert!(!t.join("secret/abs-escaped.txt").exists(), "{}: absolute dangling link escaped", backend);
        assert!(!t.join("secret/rel-escaped.txt").exists(), "{}: relative dangling link escaped", backend);
        assert_eq!(std::fs::read_to_string(t.join("app/.shared/inside-target.txt")).unwrap(), "x", "{}", backend);
        std::fs::remove_file(t.join("app/.shared/inside-target.txt")).unwrap();
    }
}

#[test]
fn directory_handles_are_scoped_to_the_granted_directories_on_both_backends() {
    let t = TempDir::new("dirhandles");
    t.write("leak/ker.toml", &manifest("leak", &[]));
    t.write("leak/src/lib.ker", RW);
    t.write("app/ker.toml", &manifest("app", &[("leak", "../leak")]));
    t.write("app/data/f.txt", "fine");
    t.write("app/f.txt", "root file");
    t.write("secret/f.txt", "TOP-SECRET");
    t.write(
        "app/src/main.ker",
        "use leak\n\nfn main() ! {Console, FS} {\n  println(leak::rdir(\"data\", \"f.txt\"))\n  println(leak::rdir(\".\", \"f.txt\"))\n  println(leak::rdir(\"..\", \"secret/f.txt\"))\n  println(leak::rdir(\"../secret\", \"f.txt\"))\n}\n",
    );
    let app = t.join("app");
    pin_digest(&app, "leak", "caps = [\"ReadFS\", \"WriteFS\", \"ReadDir\"]\nread_dirs = [\"data\"]\nwrite_dirs = [\"data\"]\n");
    let c = ker(&app, &["check"]);
    assert_eq!(code(&c), 0, "{}", stderr(&c));
    let mut outs = Vec::new();
    for backend in ["--eval", "--native"] {
        let o = ker(&app, &["run", backend]);
        assert_eq!(code(&o), 0, "{}: {}", backend, stderr(&o));
        let s = stdout(&o);
        assert_eq!(s, "OK fine\nOPEN-ERR PermissionDenied\nOPEN-ERR PermissionDenied\nOPEN-ERR PermissionDenied\n", "{}: {}", backend, stderr(&o));
        assert!(!s.contains("SECRET") && !s.contains("root file"), "{}", backend);
        outs.push(s);
    }
    assert_eq!(outs[0], outs[1], "eval and native disagree");
}

// ---------------------------------------------------------------------------
// 3. A symlinked target directory

#[cfg(unix)]
#[test]
fn a_symlinked_target_or_package_build_dir_is_refused_before_any_write() {
    let t = TempDir::new("target-link");
    t.write("dep/ker.toml", &manifest("dep", &[]));
    t.write("dep/src/lib.ker", "pub total fn one() -> Int = 1\n");
    t.write("app/ker.toml", &manifest("app", &[("dep", "../dep")]));
    t.write("app/src/main.ker", "use dep\n\nfn main() ! Console {\n  println(show(dep::one()))\n}\n");
    std::fs::create_dir_all(t.join("outside")).unwrap();
    let app = t.join("app");
    // `target` itself is a link.
    std::os::unix::fs::symlink(t.join("outside"), app.join("target")).unwrap();
    for args in [&["check"][..], &["build"], &["test"]] {
        let o = ker(&app, args);
        assert_ne!(code(&o), 0, "{:?}: {}", args, stdout(&o));
        assert!(stderr(&o).contains("E_TREE_SYMLINK"), "{:?}: {}", args, stderr(&o));
        assert!(files_under(&t.join("outside")).is_empty(), "{:?} wrote through the link: {:?}", args, files_under(&t.join("outside")));
    }
    // A real `target` holding a linked `target/dep`.
    std::fs::remove_file(app.join("target")).unwrap();
    std::fs::create_dir_all(app.join("target")).unwrap();
    std::os::unix::fs::symlink(t.join("outside"), app.join("target/dep")).unwrap();
    for args in [&["check"][..], &["build"]] {
        let o = ker(&app, args);
        assert_ne!(code(&o), 0, "{:?}: {}", args, stdout(&o));
        assert!(stderr(&o).contains("E_TREE_SYMLINK"), "{:?}: {}", args, stderr(&o));
        assert!(files_under(&t.join("outside")).is_empty(), "{:?} wrote through target/dep: {:?}", args, files_under(&t.join("outside")));
    }
    // A JSON caller gets the code too.
    let o = ker(&app, &["build", "--json"]);
    let j = json_of(&o);
    assert_eq!(j.get("ok").and_then(|v| v.as_bool()), Some(false), "{}", j.to_pretty());
    assert!(stdout(&o).contains("E_TREE_SYMLINK"), "{}", stdout(&o));
}

// ---------------------------------------------------------------------------
// 4. Root-only `ker test`

#[test]
fn root_ker_test_runs_only_the_root_package_s_tests() {
    let t = TempDir::new("root-tests");
    t.write("dep/ker.toml", &manifest("dep", &[]));
    t.write("dep/src/lib.ker", "pub total fn one() -> Int = 1\n\ntest \"dep unit\" { assert(false) }\n\nitest \"dep live\" {\n  println(\"DEP ITEST RAN\")\n  assert(false)\n}\n");
    t.write("app/ker.toml", &manifest("app", &[("dep", "../dep")]));
    t.write("app/src/main.ker", "use dep\n\nfn main() ! Console { println(show(dep::one())) }\n\ntest \"same\" { assert(dep::one() == 1) }\n");
    t.write("app/src/live.ker", "itest \"same\" {\n  println(\"root itest ran\")\n  assert(true)\n}\n");
    let app = t.join("app");
    for round in 0..2 {
        let o = ker(&app, &["test", "--json"]);
        assert_eq!(code(&o), 0, "round {}: {}{}", round, stdout(&o), stderr(&o));
        assert!(!stdout(&o).contains("DEP ITEST RAN") && !stderr(&o).contains("DEP ITEST RAN"), "a dependency itest ran");
        let j = json_of(&o);
        let tests = j.get("tests").and_then(|v| v.as_array()).unwrap().to_vec();
        let names: Vec<(String, String)> = tests.iter().map(|t| (jstr(t, "name").to_string(), t.get("file").and_then(|f| f.as_str()).unwrap_or("").to_string())).collect();
        // Round 1 serves the passing `test` from the cache; the itest
        // always runs live.
        assert_eq!(tests.len() as i64, 2 - round, "round {}: {:?}", round, names);
        assert!(names.iter().all(|(n, _)| n == "same"), "{:?}", names);
        assert!(names.iter().all(|(_, f)| f.starts_with("pkg:app/")), "only root sources: {:?}", names);
        if round == 0 {
            assert_ne!(names[0].1, names[1].1, "module-qualified identity: {:?}", names);
        }
        let cache = j.get("cache").unwrap();
        assert_eq!(jint(cache, "itest_never_cached"), 1, "{}", cache.to_pretty());
        assert_eq!(jint(cache, "hits"), round, "{}", cache.to_pretty());
    }
}

// ---------------------------------------------------------------------------
// 5. The warm `.kiface` reuse key

fn warm_outcome(co: &mut BuildCoordinator, lib: &Path, edit: impl Fn(&str) -> String) -> BuildOutcome {
    let src = lib.join("src/lib.ker");
    let text = edit(&std::fs::read_to_string(&src).unwrap());
    std::fs::write(&src, text).unwrap();
    co.build_workspace(lib).unwrap().get("lib").unwrap().outcome
}

#[test]
fn warm_reuse_follows_reexports_operation_and_method_names_and_the_test_bit() {
    let t = TempDir::new("warm-key");
    t.write("lib/ker.toml", &manifest("lib", &[]));
    t.write("lib/src/inner.ker", "pub total fn answer() -> Int = 42\n");
    t.write(
        "lib/src/lib.ker",
        "pub use lib::inner::answer\n\npub trait Step[a] {\n  fn step(x: a, value: Int = 1) -> a\n}\n\npub effect Tick {\n  tick(by: Int) -> Int\n}\n\ntest \"t\" { assert(true) }\n",
    );
    let lib = t.join("lib");
    let mut co = BuildCoordinator::new(&t.join("target"));
    co.build_workspace(&lib).unwrap();
    // Control: a comment stays warm.
    assert_eq!(warm_outcome(&mut co, &lib, |s| format!("// note\n{}", s)), BuildOutcome::Warm);
    let edits: &[(&str, &str, &str)] = &[
        ("re-export removed", "pub use lib::inner::answer\n", ""),
        ("trait method parameter renamed", "value: Int = 1", "next: Int = 1"),
        ("trait method default changed", "next: Int = 1", "next: Int = 2"),
        ("effect operation parameter renamed", "tick(by: Int)", "tick(amount: Int)"),
        ("test became itest", "test \"t\"", "itest \"t\""),
        ("itest became test", "itest \"t\"", "test \"t\""),
    ];
    for (what, from, to) in edits {
        let outcome = warm_outcome(&mut co, &lib, |s| {
            assert!(s.contains(from), "{}: fixture lost `{}`", what, from);
            s.replacen(from, to, 1)
        });
        assert_eq!(outcome, BuildOutcome::Rebuilt, "{}: a stale .kiface was reused", what);
    }
}

#[test]
fn a_kiface_written_by_another_compiler_build_is_never_reused() {
    let t = TempDir::new("warm-build-id");
    t.write("lib/ker.toml", &manifest("lib", &[]));
    t.write("lib/src/lib.ker", "pub total fn one() -> Int = 1\n");
    let lib = t.join("lib");
    let target = t.join("target");
    let mut co = BuildCoordinator::new(&target);
    co.build_workspace(&lib).unwrap();
    // Forge a `.kiface` from another compiler build, keeping build.state
    // consistent with it so only the build id differs.
    let kpath = co.kiface_path("lib");
    let old = std::fs::read(&kpath).unwrap();
    let mut k = Kiface::decode(&old).unwrap();
    k.compiler_build_id = "ker-0.0.0-other+exe.00000000000000000000000000000000".to_string();
    let forged = k.encode();
    std::fs::write(&kpath, &forged).unwrap();
    let state_path = target.join("lib/build.state");
    let state = std::fs::read_to_string(&state_path).unwrap();
    let (old_d, new_d) = (ker::pkg::digest_of(&old), ker::pkg::digest_of(&forged));
    assert!(state.contains(&old_d), "{}", state);
    std::fs::write(&state_path, state.replace(&old_d, &new_d)).unwrap();
    // Unchanged source: not Fresh. A comment edit: not Warm.
    let mut co = BuildCoordinator::new(&target);
    let b = co.build_workspace(&lib).unwrap();
    assert_eq!(b.get("lib").unwrap().outcome, BuildOutcome::Rebuilt);
    assert_eq!(b.get("lib").unwrap().kiface.compiler_build_id, ker::pkg::compiler_build_id());
    // And again through the warm path.
    let kbytes = std::fs::read(&kpath).unwrap();
    let mut k = Kiface::decode(&kbytes).unwrap();
    k.compiler_build_id = "ker-0.0.0-other".to_string();
    let forged = k.encode();
    std::fs::write(&kpath, &forged).unwrap();
    let state = std::fs::read_to_string(&state_path).unwrap();
    std::fs::write(&state_path, state.replace(&ker::pkg::digest_of(&kbytes), &ker::pkg::digest_of(&forged))).unwrap();
    std::fs::write(lib.join("src/lib.ker"), "// comment\npub total fn one() -> Int = 1\n").unwrap();
    let b = co.build_workspace(&lib).unwrap();
    assert_eq!(b.get("lib").unwrap().outcome, BuildOutcome::Rebuilt);
    assert_eq!(b.get("lib").unwrap().kiface.compiler_build_id, ker::pkg::compiler_build_id());
}

#[test]
fn removing_a_reexport_is_seen_by_dependents_through_the_cli() {
    let t = TempDir::new("reexport-cli");
    t.write("dep/ker.toml", &manifest("dep", &[]));
    t.write("dep/src/inner.ker", "pub total fn answer() -> Int = 42\n");
    t.write("dep/src/lib.ker", "pub use dep::inner::answer\n\npub total fn other() -> Int = 1\n");
    t.write("app/ker.toml", &manifest("app", &[("dep", "../dep")]));
    t.write("app/src/main.ker", "use dep\n\nfn main() ! Console {\n  println(show(dep::answer()))\n}\n");
    let app = t.join("app");
    let o = ker(&app, &["run"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    assert_eq!(stdout(&o), "42\n");
    std::fs::write(t.join("dep/src/lib.ker"), "pub total fn other() -> Int = 1\n").unwrap();
    let o = ker(&app, &["check"]);
    assert_ne!(code(&o), 0, "the removed re-export still resolved:\n{}", stderr(&o));
}

// ---------------------------------------------------------------------------
// 6. Dependency objects honour --release and --contracts

#[test]
fn dependency_objects_follow_the_release_and_contracts_profile() {
    let t = TempDir::new("dep-profile");
    t.write("dep/ker.toml", &manifest("dep", &[]));
    t.write("dep/src/lib.ker", "pub fn pos(x: Int) -> Int\n  spec requires x > 0\n{\n  x\n}\n");
    t.write("app/ker.toml", &manifest("app", &[("dep", "../dep")]));
    t.write("app/src/main.ker", "use dep\n\nfn main() ! Console {\n  println(show(dep::pos(0)))\n}\n");
    let app = t.join("app");
    let bin = |o: &Output| PathBuf::from(jstr(&json_of(o), "binary"));
    // Debug: the dependency's runtime check fires.
    let o = ker(&app, &["build", "--json"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let debug_profile = jstr(&json_of(&o), "profile").to_string();
    let r = Command::new(bin(&o)).output().unwrap();
    assert_ne!(code(&r), 0, "debug build skipped the dependency's contract: {}", stdout(&r));
    assert!(!stdout(&r).contains('0'), "{}", stdout(&r));
    // Release: clean and warm builds both drop it.
    for round in 0..2 {
        let o = ker(&app, &["build", "--release", "--json"]);
        assert_eq!(code(&o), 0, "{}", stderr(&o));
        let j = json_of(&o);
        assert_ne!(jstr(&j, "profile"), debug_profile, "release shares the debug object profile");
        assert!(jstr(&j, "profile").contains("release"), "{}", j.to_pretty());
        if round == 1 {
            assert_eq!(jint(&j, "objects_compiled"), 0, "warm release rebuild:\n{}", j.to_pretty());
        }
        let r = Command::new(bin(&o)).output().unwrap();
        assert_eq!(code(&r), 0, "round {}: release kept the dependency's debug check: {}", round, String::from_utf8_lossy(&r.stderr));
        assert_eq!(stdout(&r), "0\n");
    }
    // Back to debug: the debug object is reused, and it still checks.
    let o = ker(&app, &["build", "--json"]);
    assert_eq!(jint(&json_of(&o), "objects_compiled"), 0, "{}", stdout(&o));
    assert_ne!(code(&Command::new(bin(&o)).output().unwrap()), 0);
    // --contracts verify-proved is its own profile.
    let o = ker(&app, &["build", "--contracts", "verify-proved", "--json"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let j = json_of(&o);
    assert!(jstr(&j, "profile").contains("verify-proved"), "{}", j.to_pretty());
    assert!(jint(&j, "objects_compiled") >= 1, "the verify-proved profile reused a debug object:\n{}", j.to_pretty());
}

// ---------------------------------------------------------------------------
// 7. Content-addressed objects under a shared --target-dir

#[test]
fn concurrent_builds_sharing_a_target_dir_link_their_own_objects() {
    let t = TempDir::new("shared-target");
    let shared = t.join("shared-target");
    std::fs::create_dir_all(&shared).unwrap();
    for (ws, v) in [("w1", 11), ("w2", 22)] {
        t.write(&format!("{}/dep/ker.toml", ws), &manifest("dep", &[]));
        t.write(&format!("{}/dep/src/lib.ker", ws), &format!("pub total fn value() -> Int = {}\n", v));
        t.write(&format!("{}/app/ker.toml", ws), &manifest("app", &[("dep", "../dep")]));
        t.write(&format!("{}/app/src/main.ker", ws), "use dep\n\nfn main() ! Console {\n  println(show(dep::value()))\n}\n");
    }
    let shared_s = shared.display().to_string();
    for round in 0..3 {
        let spawn = |ws: &str| {
            let out = t.join(&format!("{}-bin-{}", ws, round));
            let child = Command::new(env!("CARGO_BIN_EXE_ker"))
                .args(["build", "--json", "--target-dir", &shared_s, "--out", &out.display().to_string()])
                .current_dir(t.join(&format!("{}/app", ws)))
                .env("KER_CACHE_DIR", std::env::temp_dir().join("ker-rc3a-cache"))
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .spawn()
                .unwrap();
            (child, out)
        };
        let (c1, b1) = spawn("w1");
        let (c2, b2) = spawn("w2");
        let o1 = c1.wait_with_output().unwrap();
        let o2 = c2.wait_with_output().unwrap();
        assert_eq!(code(&o1), 0, "round {} w1: {}", round, stderr(&o1));
        assert_eq!(code(&o2), 0, "round {} w2: {}", round, stderr(&o2));
        assert_eq!(stdout(&Command::new(&b1).output().unwrap()), "11\n", "round {}: w1 linked w2's object", round);
        assert_eq!(stdout(&Command::new(&b2).output().unwrap()), "22\n", "round {}: w2 linked w1's object", round);
        let obj = |o: &Output| -> PathBuf {
            let j = json_of(o);
            let objs = j.get("objects").and_then(|v| v.as_array()).unwrap().to_vec();
            let d = objs.iter().find(|x| jstr(x, "package") == "dep").unwrap();
            PathBuf::from(jstr(d, "object"))
        };
        let (p1, p2) = (obj(&o1), obj(&o2));
        assert_ne!(p1, p2, "different objects share one path");
        for p in [&p1, &p2] {
            let p = if p.is_absolute() { p.to_path_buf() } else { shared.join(p) };
            let name = p.file_name().unwrap().to_string_lossy().to_string();
            assert!(name.starts_with("dep-") && name.ends_with(".o"), "not content-addressed: {}", name);
        }
    }
}

// ---------------------------------------------------------------------------
// 8. CLI fixes

#[test]
fn doc_test_on_a_markdown_page_inside_a_package_uses_the_package_loader() {
    let t = TempDir::new("doc-md-pkg");
    t.write("app/ker.toml", &manifest("app", &[]));
    t.write("app/src/lib.ker", "pub total fn double(n: Int) -> Int = n * 2\n");
    t.write("app/src/shapes.ker", "pub total fn square(n: Int) -> Int = n * n\n");
    t.write("app/guide.md", "# Guide\n\n```ker\nuse app\ntest \"root\" { assert(app::double(2) == 4) }\n```\n\n```ker\nuse app::shapes\ntest \"module\" { assert(shapes::square(3) == 9) }\n```\n");
    t.write("app/docs/nested.md", "# Nested\n\n```ker\nuse app\ntest \"nested\" { assert(app::double(5) == 10) }\n```\n");
    let app = t.join("app");
    let o = ker(&app, &["doc", "--test", "--json", "guide.md"]);
    assert_eq!(code(&o), 0, "{}{}", stdout(&o), stderr(&o));
    assert_eq!(jint(&json_of(&o), "passed"), 2, "{}", stdout(&o));
    let o = ker(&t.0, &["doc", "--test", "--json", "app/docs/nested.md"]);
    assert_eq!(code(&o), 0, "{}{}", stdout(&o), stderr(&o));
    assert_eq!(jint(&json_of(&o), "passed"), 1, "{}", stdout(&o));
}

#[test]
fn doc_test_json_reports_every_error_as_a_protocol_envelope() {
    let t = TempDir::new("doc-json");
    t.write("bad/ker.toml", "[package\nname = ");
    t.write("bad/src/lib.ker", "pub total fn one() -> Int = 1\n");
    t.write("bad/guide.md", "# G\n\n```ker\ntest \"x\" { assert(true) }\n```\n");
    t.write("ill.ker", "fn f() -> Int = \"no\"\n");
    let cases: &[(&Path, &[&str])] = &[
        (&t.join("bad"), &["doc", "--test", "--json", "."]),
        (&t.join("bad"), &["doc", "--test", "--json", "guide.md"]),
        (&t.0, &["doc", "--test", "--json", "missing.md"]),
        (&t.0, &["doc", "--test", "--json", "ill.ker"]),
    ];
    for (cwd, args) in cases {
        let o = ker(cwd, args);
        assert_ne!(code(&o), 0, "{:?}", args);
        let j = json_of(&o);
        assert_eq!(j.get("ok").and_then(|v| v.as_bool()), Some(false), "{:?}: {}", args, j.to_pretty());
        assert_eq!(j.get("protocol").and_then(|v| v.as_i64()), Some(2), "{:?}: {}", args, j.to_pretty());
        assert!(j.get("tool").and_then(|v| v.as_str()).is_some(), "{:?}: {}", args, j.to_pretty());
        let errs = j.get("diagnostics").and_then(|v| v.as_array()).map(|a| a.to_vec()).unwrap_or_default();
        assert!(!errs.is_empty(), "{:?}: no error in {}", args, j.to_pretty());
        assert!(errs.iter().all(|e| e.get("code").and_then(|c| c.as_str()).is_some()), "{:?}: {}", args, j.to_pretty());
    }
}

#[test]
fn ker_test_accepts_release_and_keys_the_cache_on_it() {
    let t = TempDir::new("test-release");
    t.write("app/ker.toml", &manifest("app", &[]));
    t.write("app/src/lib.ker", "pub total fn two() -> Int = 2\n\ntest \"two\" { assert(two() == 2) }\n");
    let app = t.join("app");
    let hits = |args: &[&str]| -> i64 {
        let mut a = vec!["test", "--json"];
        a.extend_from_slice(args);
        let o = ker(&app, &a);
        assert_eq!(code(&o), 0, "{:?}: {}{}", args, stdout(&o), stderr(&o));
        jint(json_of(&o).get("cache").unwrap(), "hits")
    };
    assert_eq!(hits(&[]), 0);
    assert_eq!(hits(&[]), 1);
    assert_eq!(hits(&["--release"]), 0, "a debug result was reused for --release");
    assert_eq!(hits(&["--release"]), 1);
    // Single-file mode accepts the flag too.
    t.write("one.ker", "test \"one\" { assert(1 == 1) }\n");
    let o = ker(&t.0, &["test", "--release", "one.ker"]);
    assert_eq!(code(&o), 0, "{}{}", stdout(&o), stderr(&o));
}

#[test]
fn ker_version_reports_0_4_0() {
    let t = TempDir::new("version");
    let o = ker(&t.0, &["--version"]);
    assert_eq!(code(&o), 0);
    assert_eq!(stdout(&o).trim(), "ker 1.1.0");
    assert!(stdout(&ker(&t.0, &["--help"])).starts_with("ker 1.1.0"));
}

#[test]
fn a_vacuous_law_is_a_property_failure_in_json() {
    let t = TempDir::new("vacuous-cat");
    t.write("v.ker", "trait T[a] {\n  fn m(x: a) -> a\n  law l(x: a) requires x == x + 1 { false }\n}\n\nimpl T[Int] { fn m(x: Int) -> Int = x }\n");
    let o = ker(&t.0, &["test", "--json", "v.ker"]);
    assert_eq!(code(&o), 1, "{}", stdout(&o));
    let j = json_of(&o);
    let tests = j.get("tests").and_then(|v| v.as_array()).unwrap().to_vec();
    let errs: Vec<Json> = tests.iter().filter_map(|t| t.get("error").cloned()).filter(|e| e.get("code").and_then(|c| c.as_str()) == Some("E_PROP_VACUOUS")).collect();
    assert_eq!(errs.len(), 1, "{}", j.to_pretty());
    assert_eq!(jstr(&errs[0], "category"), "property", "{}", errs[0].to_pretty());
    let o = ker(&t.0, &["test", "v.ker"]);
    assert!(stdout(&o).contains("E_PROP_VACUOUS"), "{}", stdout(&o));
}

#[test]
fn a_manifest_that_is_not_utf8_is_a_parse_error() {
    let t = TempDir::new("utf8");
    std::fs::create_dir_all(t.join("app/src")).unwrap();
    let mut bytes = manifest("app", &[]).into_bytes();
    bytes.extend_from_slice(b"# \xff\xfe broken\n");
    std::fs::write(t.join("app/ker.toml"), bytes).unwrap();
    t.write("app/src/main.ker", "fn main() ! Console { println(\"hi\") }\n");
    let o = ker(&t.join("app"), &["check"]);
    assert_ne!(code(&o), 0);
    assert!(stderr(&o).contains("E_MANIFEST_UTF8"), "{}", stderr(&o));
    assert!(!stderr(&o).contains("E_MANIFEST_MISSING"), "{}", stderr(&o));
    let o = ker(&t.join("app"), &["check", "--json"]);
    assert!(stdout(&o).contains("E_MANIFEST_UTF8"), "{}", stdout(&o));
}
