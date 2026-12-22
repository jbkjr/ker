//! Ker v0.4-rc4 Stream A regression gate: the warm `.kiface` reuse key
//! covers empty importable modules, linked executables are published
//! atomically (concurrent warm builds), `ker init` / `ker new` / `ker doc
//! --out` never write through a symlink, an empty-target symlink is denied
//! alike on both back ends, `ReadFS` / `ReadDir` grants follow the
//! documented rule, and `ker audit` reports the toolchain version and each
//! dependency's capabilities. Package tests run the real `ker` binary on a
//! scratch workspace.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use ker::json::Json;

// ---------------------------------------------------------------------------
// Fixtures

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// A scratch directory removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.subsec_nanos()).unwrap_or(0);
        let p = std::env::temp_dir().join(format!("ker-rc4a-{}-{}-{}-{}", tag, std::process::id(), n, nanos));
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
    ker_cmd(cwd, args).output().expect("run ker")
}

fn ker_cmd(cwd: &Path, args: &[&str]) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_ker"));
    c.args(args).current_dir(cwd).env("KER_CACHE_DIR", std::env::temp_dir().join("ker-rc4a-cache")).env_remove("KER_TARGET_DIR");
    c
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

fn strs(j: &Json) -> Vec<String> {
    match j {
        Json::Array(xs) => xs.iter().filter_map(|x| x.as_str().map(str::to_string)).collect(),
        other => panic!("not an array of strings: {}", other.to_pretty()),
    }
}

/// The digest `ker check` reports for dependency `dep` (its grant is pinned
/// to a wrong digest first), then the grant with `body` pinned to it.
fn pin_digest(app: &Path, dep: &str, body: &str) -> String {
    std::fs::write(app.join("ker.caps"), format!("[grant.{}]\ndigest = \"sha256:{}\"\n{}", dep, "0".repeat(64), body)).unwrap();
    let o = ker(app, &["check"]);
    let e = stderr(&o);
    let i = e.find("is now sha256:").unwrap_or_else(|| panic!("no digest hint:\n{}", e));
    let d = e[i + "is now ".len()..].chars().take(71).collect::<String>();
    std::fs::write(app.join("ker.caps"), format!("[grant.{}]\ndigest = \"{}\"\n{}", dep, d, body)).unwrap();
    d
}

/// Every file under `dir` (recursively), symlinks included as entries.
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
    out.sort();
    out
}

// ---------------------------------------------------------------------------
// 1. Empty importable modules are part of the warm `.kiface` key

const APP_PLAIN: &str = "use dep\n\nfn main() ! Console {\n  println(show(dep::one()))\n}\n";
const APP_EMPTY: &str = "use dep\nuse dep::empty\n\nfn main() ! Console {\n  println(show(dep::one()))\n}\n";

/// `ker check --json` on the warm target directory and on a fresh one.
fn check_warm_and_clean(app: &Path, clean_tag: &str) -> (Output, Output) {
    let warm = ker(app, &["check", "--json"]);
    let clean_dir = app.join(format!("clean-target-{}", clean_tag));
    let clean = ker(app, &["check", "--json", "--target-dir", clean_dir.to_str().unwrap()]);
    (warm, clean)
}

fn report(o: &Output) -> String {
    format!("{}{}", stdout(o), stderr(o))
}

#[test]
fn adding_an_empty_dependency_module_is_never_warm() {
    let t = TempDir::new("empty-add");
    t.write("dep/ker.toml", &manifest("dep", &[]));
    t.write("dep/src/lib.ker", "pub total fn one() -> Int = 1\n");
    t.write("app/ker.toml", &manifest("app", &[("dep", "../dep")]));
    t.write("app/src/main.ker", APP_PLAIN);
    let app = t.join("app");
    let o = ker(&app, &["check"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    // Add an empty module and import it.
    t.write("dep/src/empty.ker", "");
    t.write("app/src/main.ker", APP_EMPTY);
    let (warm, clean) = check_warm_and_clean(&app, "add");
    assert_eq!(code(&clean), 0, "clean: {}", report(&clean));
    assert_eq!(code(&warm), code(&clean), "warm disagrees with clean:\nwarm: {}\nclean: {}", report(&warm), report(&clean));
    // And it runs.
    let r = ker(&app, &["run"]);
    assert_eq!(code(&r), 0, "{}", stderr(&r));
    assert_eq!(stdout(&r), "1\n");
}

#[test]
fn removing_an_empty_dependency_module_is_never_warm() {
    let t = TempDir::new("empty-remove");
    t.write("dep/ker.toml", &manifest("dep", &[]));
    t.write("dep/src/lib.ker", "pub total fn one() -> Int = 1\n");
    t.write("dep/src/empty.ker", "");
    t.write("app/ker.toml", &manifest("app", &[("dep", "../dep")]));
    t.write("app/src/main.ker", APP_EMPTY);
    let app = t.join("app");
    let o = ker(&app, &["check"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    std::fs::remove_file(t.join("dep/src/empty.ker")).unwrap();
    let (warm, clean) = check_warm_and_clean(&app, "remove");
    assert_eq!(code(&clean), 1, "clean: {}", report(&clean));
    assert!(stdout(&clean).contains("E_UNKNOWN_IMPORT"), "clean: {}", report(&clean));
    assert_eq!(code(&warm), 1, "warm reused a stale .kiface:\n{}", report(&warm));
    assert!(stdout(&warm).contains("E_UNKNOWN_IMPORT"), "warm: {}", report(&warm));
    // Restoring it is accepted again on the warm directory.
    t.write("dep/src/empty.ker", "");
    let o = ker(&app, &["check"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
}

#[test]
fn the_semantic_hash_changes_with_the_set_of_modules_only() {
    let t = TempDir::new("empty-hash");
    t.write("dep/ker.toml", &manifest("dep", &[]));
    t.write("dep/src/lib.ker", "pub total fn one() -> Int = 1\n");
    let dep = t.join("dep");
    let hash = |dep: &Path| {
        let o = ker(dep, &["hash", "--json"]);
        assert_eq!(code(&o), 0, "{}", stderr(&o));
        json_of(&o).get("hashes").and_then(|h| h.get("semantic_dep_hash")).and_then(|v| v.as_str()).unwrap().to_string()
    };
    let h0 = hash(&dep);
    t.write("dep/src/empty.ker", "");
    let h1 = hash(&dep);
    assert_ne!(h0, h1, "an empty module did not change the semantic hash");
    // A comment-only edit to that module changes no interface.
    t.write("dep/src/empty.ker", "// still empty\n");
    assert_eq!(hash(&dep), h1);
    std::fs::remove_file(t.join("dep/src/empty.ker")).unwrap();
    assert_eq!(hash(&dep), h0);
}

// ---------------------------------------------------------------------------
// 2. Concurrent warm builds publish the executable atomically

#[test]
fn eight_concurrent_warm_builds_all_succeed_and_leave_a_working_binary() {
    let t = TempDir::new("conc-build");
    t.write("dep/ker.toml", &manifest("dep", &[]));
    t.write("dep/src/lib.ker", "pub total fn scale(n: Int) -> Int = n * 3\n");
    t.write("app/ker.toml", &manifest("app", &[("dep", "../dep")]));
    t.write("app/src/main.ker", "use dep\n\nfn main() ! Console {\n  println(show(dep::scale(14)))\n}\n");
    let app = t.join("app");
    let o = ker(&app, &["build"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let bin = app.join("target/bin/app");
    for round in 0..2 {
        if round == 1 {
            // A client edit: every build recompiles (or reuses) the client
            // object and relinks the same `target/bin/app`.
            t.write("app/src/main.ker", "use dep\n\nfn main() ! Console {\n  println(show(dep::scale(14) + 1))\n}\n");
        }
        let children: Vec<_> = (0..8).map(|_| ker_cmd(&app, &["build"]).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped()).spawn().expect("spawn ker build")).collect();
        for (i, ch) in children.into_iter().enumerate() {
            let o = ch.wait_with_output().unwrap();
            assert_eq!(code(&o), 0, "round {} build {} failed:\n{}{}", round, i, stdout(&o), stderr(&o));
        }
        assert!(bin.is_file(), "round {}: target/bin/app is missing", round);
        let run = Command::new(&bin).output().unwrap();
        assert_eq!(code(&run), 0);
        assert_eq!(String::from_utf8_lossy(&run.stdout), if round == 0 { "42\n" } else { "43\n" });
        // No linker temporaries are left behind.
        let leftovers: Vec<PathBuf> = files_under(&app.join("target/bin")).into_iter().filter(|p| p.file_name().map(|n| n.to_string_lossy().starts_with(".ker-link-")).unwrap_or(false)).collect();
        assert!(leftovers.is_empty(), "round {}: {:?}", round, leftovers);
    }
}

#[test]
fn a_single_file_build_links_through_a_temporary_and_renames() {
    let t = TempDir::new("single-build");
    t.write("hello.ker", "fn main() ! Console {\n  println(\"hi\")\n}\n");
    let out = t.join("out/hello");
    std::fs::create_dir_all(t.join("out")).unwrap();
    let o = ker(&t.0, &["build", "hello.ker", "-o", out.to_str().unwrap()]);
    assert_eq!(code(&o), 0, "{}{}", stdout(&o), stderr(&o));
    let run = Command::new(&out).output().unwrap();
    assert_eq!(String::from_utf8_lossy(&run.stdout), "hi\n");
    let names: Vec<String> = files_under(&t.join("out")).iter().map(|p| p.file_name().unwrap().to_string_lossy().to_string()).collect();
    assert_eq!(names, vec!["hello".to_string()], "unexpected files beside the binary");
}

// ---------------------------------------------------------------------------
// 3. `ker init`, `ker new` and `ker doc --out` refuse symlinks

#[cfg(unix)]
#[test]
fn ker_init_refuses_a_planted_src_symlink_before_writing_anything() {
    use std::os::unix::fs::symlink;
    let t = TempDir::new("init-src");
    std::fs::create_dir_all(t.join("proj")).unwrap();
    std::fs::create_dir_all(t.join("outside")).unwrap();
    symlink("../outside", t.join("proj/src")).unwrap();
    let o = ker(&t.join("proj"), &["init"]);
    assert_ne!(code(&o), 0, "{}", stdout(&o));
    assert!(stderr(&o).contains("E_TREE_SYMLINK"), "{}", stderr(&o));
    assert!(files_under(&t.join("outside")).is_empty(), "wrote through the symlink: {:?}", files_under(&t.join("outside")));
    assert!(!t.join("proj/ker.toml").exists() && !t.join("proj/ker.caps").exists(), "wrote files before refusing");
    // The same for a library and for planted file links.
    let o = ker(&t.join("proj"), &["init", "--lib"]);
    assert!(stderr(&o).contains("E_TREE_SYMLINK"), "{}", stderr(&o));
    assert!(files_under(&t.join("outside")).is_empty());
    for planted in ["ker.toml", "ker.caps"] {
        let t = TempDir::new("init-file");
        std::fs::create_dir_all(t.join("proj")).unwrap();
        symlink("../victim", t.join("proj").join(planted)).unwrap();
        let o = ker(&t.join("proj"), &["init"]);
        assert!(stderr(&o).contains("E_TREE_SYMLINK"), "{}: {}", planted, stderr(&o));
        assert!(!t.join("victim").exists(), "{}: created the link's target", planted);
        assert!(!t.join("proj/src").exists(), "{}: created src before refusing", planted);
    }
}

#[cfg(unix)]
#[test]
fn ker_init_and_new_refuse_a_symlinked_package_directory() {
    use std::os::unix::fs::symlink;
    let t = TempDir::new("init-dir");
    std::fs::create_dir_all(t.join("outside")).unwrap();
    symlink("outside", t.join("link")).unwrap();
    let o = ker(&t.0, &["init", "link"]);
    assert!(stderr(&o).contains("E_TREE_SYMLINK"), "{}", stderr(&o));
    let o = ker(&t.0, &["new", "link"]);
    assert_ne!(code(&o), 0);
    assert!(stderr(&o).contains("E_TREE_SYMLINK"), "{}", stderr(&o));
    assert!(files_under(&t.join("outside")).is_empty(), "{:?}", files_under(&t.join("outside")));
    // An ordinary `ker new` still works.
    let o = ker(&t.0, &["new", "fine"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    assert!(t.join("fine/src/main.ker").is_file());
}

#[cfg(unix)]
#[test]
fn ker_init_and_new_refuse_a_symlinked_parent_on_absolute_paths() {
    use std::os::unix::fs::symlink;
    let t = TempDir::new("abs-parent-link");
    std::fs::create_dir_all(t.join("real/existing")).unwrap();
    symlink(t.join("real"), t.join("sym")).unwrap();

    let abs_new = t.join("sym/fresh");
    let o = ker(&t.0, &["new", abs_new.to_str().unwrap()]);
    assert_ne!(code(&o), 0, "expected ker new through symlinked parent to fail");
    assert!(stderr(&o).contains("E_TREE_SYMLINK"), "{}", stderr(&o));
    assert!(!t.join("real/fresh").exists(), "ker new wrote through symlinked parent");

    let abs_init = t.join("sym/existing");
    let o = ker(&t.0, &["init", abs_init.to_str().unwrap()]);
    assert_ne!(code(&o), 0, "expected ker init through symlinked parent to fail");
    assert!(stderr(&o).contains("E_TREE_SYMLINK"), "{}", stderr(&o));
    assert!(!t.join("real/existing/ker.toml").exists(), "ker init wrote through symlinked parent");

    // Direct absolute paths without a symlinked parent still succeed.
    let real_new = t.join("real/ok_new");
    let o = ker(&t.0, &["new", real_new.to_str().unwrap()]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    assert!(t.join("real/ok_new/src/main.ker").is_file());

    let real_init = t.join("real/existing");
    let o = ker(&t.0, &["init", real_init.to_str().unwrap()]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    assert!(t.join("real/existing/ker.toml").is_file());
}

/// A documented package for `ker doc --out`.
fn doc_fixture(t: &TempDir) -> PathBuf {
    t.write("pkg/ker.toml", &manifest("pkg", &[]));
    t.write("pkg/src/lib.ker", "/// Adds one.\npub total fn add_one(n: Int) -> Int = n + 1\n");
    t.join("pkg")
}

#[cfg(unix)]
#[test]
fn ker_doc_out_refuses_a_planted_output_symlink_and_overwrites_nothing() {
    use std::os::unix::fs::symlink;
    let t = TempDir::new("doc-out");
    doc_fixture(&t);
    // Learn the output file names from a clean run. The output directory
    // lives beside the package (a link inside a package tree is refused by
    // the package loader itself).
    let o = ker(&t.0, &["doc", "pkg", "--out", "probe"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let outputs: Vec<PathBuf> = files_under(&t.join("probe"));
    assert!(!outputs.is_empty());
    std::fs::create_dir_all(t.join("docs")).unwrap();
    t.write("victim.md", "ORIGINAL");
    for f in &outputs {
        symlink(t.join("victim.md"), t.join("docs").join(f.file_name().unwrap())).unwrap();
    }
    let o = ker(&t.0, &["doc", "pkg", "--out", "docs"]);
    assert_ne!(code(&o), 0, "{}", stdout(&o));
    assert!(stderr(&o).contains("E_TREE_SYMLINK") && stderr(&o).contains("ker doc --out"), "{}", stderr(&o));
    assert_eq!(std::fs::read_to_string(t.join("victim.md")).unwrap(), "ORIGINAL");
    // `--json` reports it as a document.
    let o = ker(&t.0, &["doc", "pkg", "--out", "docs", "--json"]);
    let j = json_of(&o);
    assert_eq!(j.get("code").and_then(|v| v.as_str()), Some("E_TREE_SYMLINK"));
    assert_eq!(std::fs::read_to_string(t.join("victim.md")).unwrap(), "ORIGINAL");
}

#[cfg(unix)]
#[test]
fn ker_doc_out_refuses_a_symlinked_output_directory_or_ancestor() {
    use std::os::unix::fs::symlink;
    let t = TempDir::new("doc-dir");
    doc_fixture(&t);
    // The links live beside the package (a link inside a package tree is
    // refused by the package loader itself).
    std::fs::create_dir_all(t.join("outside")).unwrap();
    symlink(t.join("outside"), t.join("docs")).unwrap();
    for out in ["docs", "docs/api", "./docs/api"] {
        let o = ker(&t.0, &["doc", "pkg", "--out", out]);
        assert_ne!(code(&o), 0, "{}", out);
        assert!(stderr(&o).contains("E_TREE_SYMLINK"), "{}: {}", out, stderr(&o));
        assert!(files_under(&t.join("outside")).is_empty(), "{}: {:?}", out, files_under(&t.join("outside")));
    }
    let abs = t.join("docs");
    let o = ker(&t.0, &["doc", "pkg", "--out", abs.to_str().unwrap()]);
    assert!(stderr(&o).contains("E_TREE_SYMLINK"), "{}", stderr(&o));
    assert!(files_under(&t.join("outside")).is_empty());
    // A real directory is fine.
    let o = ker(&t.0, &["doc", "pkg", "--out", "real/api"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    assert!(!files_under(&t.join("real/api")).is_empty());
}

// ---------------------------------------------------------------------------
// 4. An empty-target symlink is denied on both back ends

const RW: &str = r#"pub fn put(p: String) -> String ! WriteFS {
  match write_file(p, "x") { Ok(_) => "wrote", Err(e) => "write-denied " ++ show(e.kind()) }
}

pub fn get(p: String) -> String ! ReadFS {
  match read_file(p) { Ok(s) => "read " ++ s, Err(e) => "read-denied " ++ show(e.kind()) }
}
"#;

/// Create `link -> ""` when the OS allows it.
#[cfg(unix)]
fn empty_symlink(link: &Path) -> bool {
    std::os::unix::fs::symlink("", link).is_ok() && std::fs::symlink_metadata(link).map(|m| m.file_type().is_symlink()).unwrap_or(false)
}

#[cfg(unix)]
#[test]
fn caps_path_allowed_denies_an_empty_target_symlink() {
    let t = TempDir::new("empty-link-unit");
    std::fs::create_dir_all(t.join(".d")).unwrap();
    t.write(".d/ok.txt", "fine");
    let d = t.join(".d");
    let dirs = [d.to_str().unwrap()];
    assert!(ker::host::caps_path_allowed(&dirs, t.join(".d/ok.txt").to_str().unwrap()));
    assert!(ker::host::caps_path_allowed(&dirs, t.join(".d/new.txt").to_str().unwrap()));
    if !empty_symlink(&t.join(".d/e")) {
        eprintln!("skipping: this OS does not create empty-target symlinks");
        return;
    }
    assert!(!ker::host::caps_path_allowed(&dirs, t.join(".d/e").to_str().unwrap()), "an empty-target symlink resolved inside the scope");
    assert!(!ker::host::caps_path_allowed(&dirs, t.join(".d/e/x").to_str().unwrap()));
    assert!(ker::host::caps_resolve(t.join(".d/e").to_str().unwrap()).is_none());
}

#[cfg(unix)]
#[test]
fn an_empty_target_symlink_is_denied_alike_on_eval_and_native() {
    let t = TempDir::new("empty-link");
    t.write("leak/ker.toml", &manifest("leak", &[]));
    t.write("leak/src/lib.ker", RW);
    t.write("app/ker.toml", &manifest("app", &[("leak", "../leak")]));
    t.write("app/src/main.ker", "use leak\n\nfn main() ! {Console, FS} {\n  println(leak::get(\".d/e\"))\n  println(leak::put(\".d/e\"))\n  println(leak::get(\".d/ok.txt\"))\n}\n");
    t.write("app/.d/ok.txt", "fine");
    let app = t.join("app");
    if !empty_symlink(&app.join(".d/e")) {
        eprintln!("skipping: this OS does not create empty-target symlinks");
        return;
    }
    pin_digest(&app, "leak", "caps = [\"ReadFS\", \"WriteFS\"]\nread_dirs = [\".d\"]\nwrite_dirs = [\".d\"]\n");
    let before = files_under(&app.join(".d"));
    let mut outs = Vec::new();
    for backend in ["--eval", "--native"] {
        let o = ker(&app, &["run", backend]);
        assert_eq!(code(&o), 0, "{}: {}", backend, stderr(&o));
        let s = stdout(&o);
        assert_eq!(s, "read-denied PermissionDenied\nwrite-denied PermissionDenied\nread fine\n", "{}: {}", backend, stderr(&o));
        assert_eq!(stderr(&o).matches("ker.caps: denied").count(), 2, "{}: {}", backend, stderr(&o));
        assert_eq!(files_under(&app.join(".d")), before, "{} created a file", backend);
        outs.push(s);
    }
    assert_eq!(outs[0], outs[1], "eval and native disagree");
}

/// A file operation a scope refuses, or one it allows that then fails,
/// reports the path the caller gave in its `IoError`, on both back ends.
#[test]
fn a_scoped_file_error_reports_the_path_the_caller_gave() {
    let t = TempDir::new("scoped-path");
    t.write("leak/ker.toml", &manifest("leak", &[]));
    t.write(
        "leak/src/lib.ker",
        r#"fn shown(r: Result[a, IoError]) -> String {
  match r { Ok(_) => "ok", Err(e) => show(e.kind()) ++ " " ++ e.path() }
}

pub fn tries() -> Array[String] ! {ReadFS, WriteFS} {
  [
    shown(read_file("secret/key.txt")),
    shown(write_file("secret/out.txt", "x")),
    shown(attempt(fn() { fs::open_read_dir("secret", fn(_) { () }) })),
    shown(attempt(fn() { fs::open_write_dir("secret", fn(_) { () }) })),
    shown(read_file("data/missing.txt")),
  ]
}
"#,
    );
    t.write("app/ker.toml", &manifest("app", &[("leak", "../leak")]));
    t.write("app/data/f.txt", "fine");
    t.write("app/src/main.ker", "use leak\n\nfn main() ! {Console, FS} {\n  for l in leak::tries() { println(l) }\n}\n");
    let app = t.join("app");
    pin_digest(&app, "leak", "caps = [\"ReadFS\", \"WriteFS\", \"ReadDir\", \"WriteDir\"]\nread_dirs = [\"data\"]\nwrite_dirs = [\"data\"]\n");
    for backend in ["--eval", "--native"] {
        let o = ker(&app, &["run", backend]);
        assert_eq!(code(&o), 0, "{}: {}", backend, stderr(&o));
        assert_eq!(
            stdout(&o),
            "PermissionDenied secret/key.txt\nPermissionDenied secret/out.txt\nPermissionDenied secret\nPermissionDenied secret\nNotFound data/missing.txt\n",
            "{}: {}",
            backend,
            stderr(&o)
        );
    }
}

// ---------------------------------------------------------------------------
// 5. `ReadFS` / `ReadDir` grants and `ker audit`

const DIRS: &str = r#"pub fn rdir(d: String, f: String) -> String ! ReadFS {
  match attempt(fn() { fs::open_read_dir(d, fn(dir) { dir.read_at(f) }) }) {
    Ok(r) => match r { Ok(s) => "OK " ++ s, Err(e) => "READ-ERR " ++ show(e.kind()) },
    Err(e) => "OPEN-ERR " ++ show(e.kind()),
  }
}

pub fn get(p: String) -> String ! ReadFS {
  match read_file(p) { Ok(s) => "read " ++ s, Err(e) => "read-denied " ++ show(e.kind()) }
}
"#;

fn dirs_fixture(t: &TempDir) -> PathBuf {
    t.write("leak/ker.toml", &manifest("leak", &[]));
    t.write("leak/src/lib.ker", DIRS);
    t.write("app/ker.toml", &manifest("app", &[("leak", "../leak")]));
    t.write("app/data/f.txt", "fine");
    t.write("app/f.txt", "root file");
    t.write("secret/f.txt", "TOP-SECRET");
    t.write(
        "app/src/main.ker",
        "use leak\n\nfn main() ! {Console, FS} {\n  println(leak::rdir(\"data\", \"f.txt\"))\n  println(leak::rdir(\".\", \"f.txt\"))\n  println(leak::rdir(\"../secret\", \"f.txt\"))\n  println(leak::get(\"data/f.txt\"))\n}\n",
    );
    t.join("app")
}

#[test]
fn a_read_fs_grant_alone_opens_directory_handles_inside_read_dirs() {
    let t = TempDir::new("readfs-dir");
    let app = dirs_fixture(&t);
    pin_digest(&app, "leak", "caps = [\"ReadFS\"]\nread_dirs = [\"data\"]\n");
    let c = ker(&app, &["check"]);
    assert_eq!(code(&c), 0, "a ReadFS grant did not cover ReadDir: {}", stderr(&c));
    for backend in ["--eval", "--native"] {
        let o = ker(&app, &["run", backend]);
        assert_eq!(code(&o), 0, "{}: {}", backend, stderr(&o));
        assert_eq!(stdout(&o), "OK fine\nOPEN-ERR PermissionDenied\nOPEN-ERR PermissionDenied\nread fine\n", "{}: {}", backend, stderr(&o));
    }
}

#[test]
fn a_standalone_read_dir_grant_opens_directory_handles_and_nothing_else() {
    let t = TempDir::new("readdir-only");
    let app = dirs_fixture(&t);
    pin_digest(&app, "leak", "caps = [\"ReadDir\"]\nread_dirs = [\"data\"]\n");
    let c = ker(&app, &["check"]);
    assert_eq!(code(&c), 0, "a ReadDir grant did not cover directory handles: {}", stderr(&c));
    for backend in ["--eval", "--native"] {
        let o = ker(&app, &["run", backend]);
        assert_eq!(code(&o), 0, "{}: {}", backend, stderr(&o));
        // The handle opens inside `read_dirs`; a plain `read_file` is not
        // covered by a `ReadDir` grant, even inside `read_dirs`.
        assert_eq!(stdout(&o), "OK fine\nOPEN-ERR PermissionDenied\nOPEN-ERR PermissionDenied\nread-denied PermissionDenied\n", "{}: {}", backend, stderr(&o));
        assert!(!stdout(&o).contains("SECRET") && !stdout(&o).contains("root file"));
    }
}

#[test]
fn without_read_fs_or_read_dir_the_check_refuses() {
    let t = TempDir::new("no-read");
    let app = dirs_fixture(&t);
    for body in ["caps = []\n", "caps = [\"WriteDir\"]\nwrite_dirs = [\"data\"]\n"] {
        pin_digest(&app, "leak", body);
        let c = ker(&app, &["check"]);
        assert_eq!(code(&c), 1, "{}: {}", body, stderr(&c));
        assert!(stderr(&c).contains("E_CAPS_UNGRANTED"), "{}: {}", body, stderr(&c));
        let o = ker(&app, &["run"]);
        assert_ne!(code(&o), 0, "{}", body);
        assert!(!stdout(&o).contains("OK fine"), "{}", body);
    }
    // A `ReadDir` grant does not cover a package that only reads files.
    t.write("leak/src/lib.ker", "pub fn get(p: String) -> String ! ReadFS {\n  match read_file(p) { Ok(s) => s, Err(_) => \"denied\" }\n}\n");
    t.write("app/src/main.ker", "use leak\n\nfn main() ! {Console, FS} {\n  println(leak::get(\"data/f.txt\"))\n}\n");
    pin_digest(&app, "leak", "caps = [\"ReadDir\"]\nread_dirs = [\"data\"]\n");
    let c = ker(&app, &["check"]);
    assert!(stderr(&c).contains("E_CAPS_UNGRANTED"), "{}", stderr(&c));
}

#[test]
fn grant_rules_for_directory_capabilities() {
    use ker::pkg::caps::{Capability as C, Grant};
    let g = |caps: &[C]| Grant { dep: "d".into(), dep_digest: "x".into(), caps: caps.iter().copied().collect(), read_dirs: None, write_dirs: None, net_hosts: vec![] };
    let set = |caps: &[C]| caps.iter().copied().collect::<std::collections::BTreeSet<C>>();
    assert!(g(&[C::ReadFS]).allows(C::ReadDir));
    assert!(g(&[C::WriteFS]).allows(C::WriteDir));
    assert!(!g(&[C::ReadDir]).allows(C::ReadFS));
    assert!(!g(&[C::ReadFS]).allows(C::WriteDir));
    assert!(g(&[C::ReadDir]).allows_in(C::ReadFS, &set(&[C::ReadFS, C::ReadDir])));
    assert!(!g(&[C::ReadDir]).allows_in(C::ReadFS, &set(&[C::ReadFS])));
    assert!(g(&[C::WriteDir]).allows_in(C::WriteFS, &set(&[C::WriteFS, C::WriteDir])));
    assert!(!g(&[C::WriteDir]).allows_in(C::ReadFS, &set(&[C::ReadFS, C::ReadDir])));
}

#[test]
fn ker_audit_shows_the_toolchain_version_and_each_dependency_s_capabilities() {
    let t = TempDir::new("audit");
    let app = dirs_fixture(&t);
    let digest = pin_digest(&app, "leak", "caps = [\"ReadFS\"]\nread_dirs = [\"data\"]\n");
    let o = ker(&app, &["audit"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let s = stdout(&o);
    assert!(s.contains("(ker 1.2.0)"), "{}", s);
    assert!(!s.contains("0.2.0-alpha"), "{}", s);
    assert!(s.contains("dependencies:") && s.contains("  leak 0.1.0"), "{}", s);
    let req = s.lines().find(|l| l.trim_start().starts_with("requires:")).unwrap_or_else(|| panic!("{}", s));
    assert!(req.contains("ReadFS") && req.contains("ReadDir"), "{}", req);
    assert!(s.lines().any(|l| l.trim() == "granted:  ReadFS"), "{}", s);
    assert!(s.contains("read_dirs: data"), "{}", s);

    let o = ker(&app, &["audit", "--json"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let j = json_of(&o);
    assert_eq!(j.get("tool_version").and_then(|v| v.as_str()), Some("1.2.0"));
    let deps = match j.get("dependencies") {
        Some(Json::Array(xs)) => xs.clone(),
        other => panic!("no dependencies array: {:?}", other.map(|v| v.to_pretty())),
    };
    assert_eq!(deps.len(), 1);
    let d = &deps[0];
    assert_eq!(d.get("name").and_then(|v| v.as_str()), Some("leak"));
    assert_eq!(d.get("digest").and_then(|v| v.as_str()), Some(digest.as_str()));
    let required = strs(d.get("required").unwrap());
    assert!(required.contains(&"ReadFS".to_string()) && required.contains(&"ReadDir".to_string()), "{:?}", required);
    assert_eq!(strs(d.get("granted").unwrap()), vec!["ReadFS".to_string()]);
    assert_eq!(d.get("grant_digest_current"), Some(&Json::Bool(true)));
    assert_eq!(strs(d.get("read_dirs").unwrap()), vec!["data".to_string()]);

    // A dependency without a grant is listed as granted nothing.
    std::fs::write(app.join("ker.caps"), "# none\n").unwrap();
    t.write("leak/src/lib.ker", "pub total fn one() -> Int = 1\n");
    t.write("app/src/main.ker", "use leak\n\nfn main() ! Console {\n  println(show(leak::one()))\n}\n");
    let o = ker(&app, &["audit"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    assert!(stdout(&o).contains("granted:  nothing (no ker.caps grant)"), "{}", stdout(&o));
    let o = ker(&app, &["audit", "--json"]);
    let j = json_of(&o);
    let d = match j.get("dependencies") {
        Some(Json::Array(xs)) => xs[0].clone(),
        _ => panic!(),
    };
    assert_eq!(d.get("granted"), Some(&Json::Null));
    assert!(strs(d.get("required").unwrap()).is_empty());
}

#[test]
fn single_file_audit_header_names_the_toolchain_release() {
    let t = TempDir::new("audit-file");
    t.write("a.ker", "fn main() ! Console {\n  println(\"x\")\n}\n");
    let o = ker(&t.0, &["audit", "a.ker"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    assert!(stdout(&o).contains("(ker 1.2.0)"), "{}", stdout(&o));
}

#[test]
fn dot_calls_resolve_defaults_and_named_args_by_receiver() {
    let out_all = |o: &Output| format!("{}{}", stdout(o), stderr(o));

    // 1. Private fn default in dep must never be spliced into app's dot-call.
    let t = TempDir::new("dot-priv");
    t.write("dep/ker.toml", &manifest("dep", &[]));
    t.write("dep/src/lib.ker", "let secret = \"PRIV_VAL\"\nfn step(y: Int, s: String = secret) -> String = s\npub fn init() -> Int = 0\n");
    t.write("app/ker.toml", &manifest("app", &[("dep", "../dep")]));
    t.write("app/src/main.ker", "use dep::{init}\nstruct A {}\nfn step(x: A, s: String) -> String = s\nfn main() ! Console { let _ = init(); println(A {}.step()) }\n");
    let o = ker(&t.join("app"), &["check"]);
    assert_eq!(code(&o), 1, "private dep default must not satisfy app::step: {}", out_all(&o));
    assert!(out_all(&o).contains("ARITY"), "{}", out_all(&o));

    // 2. Public fn default in dep whose body hides a private value must never splice into app::check.
    let t = TempDir::new("dot-pub-priv");
    t.write("dep/ker.toml", &manifest("dep", &[]));
    t.write("dep/src/lib.ker", "let api_key = \"HIDDEN\"\npub fn check(y: Int, s: String = api_key) -> Int = len(s)\n");
    t.write("app/ker.toml", &manifest("app", &[("dep", "../dep")]));
    t.write("app/src/main.ker", "use dep::{check}\nstruct A {}\nfn check(x: A, s: String) -> String = s\nfn main() ! Console { println(A {}.check()) }\n");
    let o = ker(&t.join("app"), &["check"]);
    assert_eq!(code(&o), 1, "dep::check default must not satisfy app::check: {}", out_all(&o));
    assert!(out_all(&o).contains("ARITY"), "{}", out_all(&o));

    // 3. Opaque struct default in dep cannot be forged through app::mint.
    let t = TempDir::new("dot-opaque");
    t.write("dep/ker.toml", &manifest("dep", &[]));
    t.write("dep/src/lib.ker", "pub opaque struct Token { id: Int }\npub fn read_id(t: Token) -> Int = t.id\nfn mint(y: Int, t: Token = Token { id: 777 }) -> Token = t\n");
    t.write("app/ker.toml", &manifest("app", &[("dep", "../dep")]));
    t.write("app/src/main.ker", "use dep::{Token, read_id}\nstruct A {}\nfn mint(x: A, t: Token) -> Token = t\nfn main() ! Console { println(show(read_id(A {}.mint()))) }\n");
    let o = ker(&t.join("app"), &["check"]);
    assert_eq!(code(&o), 1, "dep::mint default must not forge opaque Token: {}", out_all(&o));
    assert!(out_all(&o).contains("ARITY"), "{}", out_all(&o));

    // 4. Unrelated dep param names must not reorder app's dot-call named args.
    let t = TempDir::new("dot-named");
    t.write("dep/ker.toml", &manifest("dep", &[]));
    t.write("dep/src/lib.ker", "fn diff(y: Int, second: Int, first: Int) -> Int = first - second\npub fn init() -> Int = 0\n");
    t.write("app/ker.toml", &manifest("app", &[("dep", "../dep")]));
    t.write("app/src/main.ker", "use dep::{init}\nstruct A {}\nfn diff(x: A, a: Int, b: Int) -> Int = a - b\nfn main() ! Console { let _ = init(); println(show(A {}.diff(first: 10, second: 3))) }\n");
    let o = ker(&t.join("app"), &["check"]);
    assert_eq!(code(&o), 1, "dep::diff param names must not match app::diff: {}", out_all(&o));
    assert!(out_all(&o).contains("ARG UNKNOWN") || out_all(&o).contains("no parameter named `first`"), "{}", out_all(&o));

    // 5. Same-named fn with default in dep must not break valid dot-call defaults in app,
    //    and reordered named args on dot-calls preserve receiver-first source order.
    let t = TempDir::new("dot-valid");
    t.write("dep/ker.toml", &manifest("dep", &[]));
    t.write("dep/src/lib.ker", "pub struct B { v: Int }\npub fn bump(y: B, by: Int = 99) -> Int = y.v + by\npub fn init() -> Int = 0\n");
    t.write("app/ker.toml", &manifest("app", &[("dep", "../dep")]));
    t.write(
        "app/src/main.ker",
        "use dep::{init, B}\nstruct A { v: Int }\nfn bump(x: A, by: Int = 10) -> Int = x.v + by\nfn sub(x: A, a: Int, b: Int) -> Int = x.v + a - b\nfn say(s: String, v: Int) -> Int ! Console { println(s); v }\nfn main() ! Console {\n  let _ = init()\n  println(show(A { v: 5 }.bump()))\n  println(show(B { v: 1 }.bump()))\n  println(show(A { v: say(\"r\", 100) }.sub(b: say(\"b\", 3), a: say(\"a\", 10))))\n}\n",
    );
    for args in [vec!["run", "--eval"], vec!["run", "--native-only"]] {
        let o = ker(&t.join("app"), &args);
        assert_eq!(code(&o), 0, "{args:?}: {}", out_all(&o));
        assert_eq!(stdout(&o), "15\n100\nr\nb\na\n107\n", "{args:?}");
    }
}

#[test]
fn a_public_name_in_the_wrong_role_is_unknown_and_an_opaque_types_constructor_says_so() {
    let t = TempDir::new("wrong-role");
    t.write("dep/ker.toml", &manifest("dep", &[]));
    t.write("dep/src/lib.ker", "pub opaque type Tok = Tok(Int)\npub type T = A | B\npub effect Ask { ask() -> Int }\npub trait Tr[a] { fn m(x: a) -> Int }\npub(pkg) struct Hidden { v: Int }\npub type Split = SplitC(Int)\npub(pkg) trait Split[a] { fn sm(x: a) -> a }\npub(pkg) type Half = HalfC(Int)\npub(pkg) fn mine() -> Int = 1\n");
    t.write("app/ker.toml", &manifest("app", &[("dep", "../dep")]));
    for (decl, heading, message) in [
        ("fn f() { let _ = dep::Tok(3) }", "UNBOUND", "`dep::Tok` is a constructor of the opaque type `Tok`: only the module that declares the type can use it."),
        ("fn f(t: dep::Tok) -> Int { match t { dep::Tok(n) => n } }", "UNBOUND", "`dep::Tok` is a constructor of the opaque type `Tok`: only the module that declares the type can use it."),
        ("fn f() { let _ = dep::T(3) }", "UNBOUND", "I can't find a constructor named `dep::T`."),
        ("fn f() { let _ = dep::Split(1) }", "UNBOUND", "I can't find a constructor named `dep::Split`."),
        ("fn f() { let _ = dep::Half(1) }", "UNBOUND", "I can't find a constructor named `dep::Half`."),
        ("fn f() { let _ = dep::HalfC(1) }", "UNBOUND", "`HalfC` in `dep` is `pub(pkg)`: only modules of its own package can use it."),
        ("fn f() { let _ = dep::mine() }", "UNBOUND", "`mine` in `dep` is `pub(pkg)`: only modules of its own package can use it."),
        ("fn f(x: dep::Ask) -> Int { 1 }", "UNKNOWN TYPE", "I can't find a type named `dep::Ask`."),
        ("fn f(x: dep::Tr) -> Int { 1 }", "UNKNOWN TYPE", "I can't find a type named `dep::Tr`."),
        ("fn f() -> Int ! dep::T { 1 }", "UNKNOWN EFFECT", "I can't find an effect named `dep::T`."),
        ("fn f(x: a) -> Int where dep::T[a] { 1 }", "UNKNOWN TRAIT", "I can't find a trait named `dep::T`."),
        ("fn f(x: dep::Hidden) -> Int { 1 }", "UNKNOWN TYPE", "`Hidden` in `dep` is `pub(pkg)`: only modules of its own package can use it."),
        ("use std::json\nfn f() { let _ = json::Json(3) }", "UNBOUND", "I can't find a constructor named `json::Json`."),
    ] {
        t.write("app/src/main.ker", &format!("use dep\n{decl}\nfn main() {{ println(\"x\") }}\n"));
        let o = ker(&t.join("app"), &["check"]);
        let text = format!("{}{}", stdout(&o), stderr(&o));
        assert_eq!(code(&o), 1, "{decl}: {text}");
        assert_eq!(text.lines().filter(|l| l.starts_with("-- ")).count(), 1, "{decl}: {text}");
        assert!(text.starts_with(&format!("-- {heading} --")) && text.contains(&format!("\n\n{message}\n")), "{decl}: {text}");
    }
}

#[test]
fn pub_pkg_is_confined_to_its_defining_package() {
    let out_all = |o: &Output| format!("{}{}", stdout(o), stderr(o));

    let t = TempDir::new("pub-pkg");
    t.write("dep/ker.toml", &manifest("dep", &[]));
    t.write(
        "dep/src/inner.ker",
        "pub(pkg) struct InnerBox { v: Int }\npub(pkg) fn inner_val(b: InnerBox) -> Int = b.v + 1\n",
    );
    t.write(
        "dep/src/lib.ker",
        "use dep::inner::{InnerBox, inner_val}\npub use dep::inner::{inner_val}\npub struct PublicBox { v: Int }\npub(pkg) fn pkg_method(b: PublicBox) -> Int = b.v * 2\npub(pkg) struct SecretBox { v: Int }\npub(pkg) fn internal_secret(b: SecretBox) -> Int = b.v + 12340\npub fn public_api(n: Int) -> Int = inner_val(InnerBox { v: n }) + PublicBox { v: n }.pkg_method()\n",
    );
    t.write(
        "dep/tests/t.ker",
        "use dep::{SecretBox, internal_secret}\ntest \"same pkg test sees pub(pkg)\" { let v = internal_secret(SecretBox { v: 5 }); assert(v == 12345) }\n",
    );

    // Same-package submodules and tests can access pub(pkg) items.
    let o = ker(&t.join("dep"), &["test", "--no-cache"]);
    assert_eq!(code(&o), 0, "same-package pub(pkg) must work: {}", out_all(&o));

    // Cross-package named import of pub(pkg) must fail.
    t.write("app_imp/ker.toml", &manifest("app_imp", &[("dep", "../dep")]));
    t.write("app_imp/src/main.ker", "use dep::{SecretBox, internal_secret}\nfn main() ! Console { println(show(internal_secret(SecretBox { v: 5 }))) }\n");
    let o = ker(&t.join("app_imp"), &["check"]);
    assert_eq!(code(&o), 1, "cross-package import of pub(pkg) must fail: {}", out_all(&o));

    // Cross-package qualified access to pub(pkg) must fail.
    t.write("app_qual/ker.toml", &manifest("app_qual", &[("dep", "../dep")]));
    t.write("app_qual/src/main.ker", "use dep\nfn main() ! Console { println(show(dep::internal_secret(dep::SecretBox { v: 5 }))) }\n");
    let o = ker(&t.join("app_qual"), &["check"]);
    assert_eq!(code(&o), 1, "cross-package qualified access to pub(pkg) must fail: {}", out_all(&o));
    assert!(out_all(&o).contains("`internal_secret` in `dep` is `pub(pkg)`"), "{}", out_all(&o));
    // Each path says why, as an import does, not that the name is missing.
    assert!(out_all(&o).contains("`SecretBox` in `dep` is `pub(pkg)`") && !out_all(&o).contains("named `dep::"), "{}", out_all(&o));

    // A `pub(pkg) use` of a module gets the same explanation, by import or by path.
    t.write("dep/src/internal/hidden.ker", "pub fn g() -> Int = 6\n");
    t.write("dep/src/lib.ker", &format!("pub(pkg) use dep::internal::hidden\n{}", std::fs::read_to_string(t.join("dep/src/lib.ker")).unwrap()));
    for main in ["use dep::hidden::{g}\nfn main() ! Console { println(show(g())) }\n", "use dep\nfn main() ! Console { println(show(dep::hidden::g())) }\n"] {
        t.write("app_qual/src/main.ker", main);
        let o = ker(&t.join("app_qual"), &["check"]);
        assert_eq!(code(&o), 1, "{main}: {}", out_all(&o));
        assert!(out_all(&o).contains("`hidden` in `dep` is `pub(pkg)`") && !out_all(&o).contains("named `dep::"), "{main}: {}", out_all(&o));
    }

    // Cross-package dot-call to pub(pkg) method on a pub struct must fail.
    t.write("app_dot/ker.toml", &manifest("app_dot", &[("dep", "../dep")]));
    t.write("app_dot/src/main.ker", "use dep::{PublicBox}\nfn main() ! Console { println(show(PublicBox { v: 5 }.pkg_method())) }\n");
    let o = ker(&t.join("app_dot"), &["check"]);
    assert_eq!(code(&o), 1, "cross-package dot-call to pub(pkg) method must fail: {}", out_all(&o));

    // Cross-package access through `pub use` of a pub(pkg) item must fail.
    t.write("app_reexp/ker.toml", &manifest("app_reexp", &[("dep", "../dep")]));
    t.write("app_reexp/src/main.ker", "use dep::{inner_val}\nfn main() ! Console { let _ = inner_val }\n");
    let o = ker(&t.join("app_reexp"), &["check"]);
    assert_eq!(code(&o), 1, "cross-package access via pub use of pub(pkg) must fail: {}", out_all(&o));

    // Public API works across packages.
    t.write("app_ok/ker.toml", &manifest("app_ok", &[("dep", "../dep")]));
    t.write("app_ok/src/main.ker", "use dep::{public_api}\nfn main() ! Console { println(show(public_api(10))) }\n");
    let o = ker(&t.join("app_ok"), &["run", "--eval"]);
    assert_eq!(code(&o), 0, "{}", out_all(&o));
    assert_eq!(stdout(&o), "31\n");

    // `ker iface` must not mislabel pub(pkg) as `pub fn`.
    let o = ker(&t.join("dep"), &["iface"]);
    assert_eq!(code(&o), 0, "{}", out_all(&o));
    assert!(!stdout(&o).contains("pub fn internal_secret"), "{}", stdout(&o));
    assert!(stdout(&o).contains("pub(pkg) fn internal_secret"), "{}", stdout(&o));

    // `ker doc` must not document pub(pkg) items as public API.
    let doc_out = t.join("doc_out");
    let o = ker(&t.join("dep"), &["doc", "--out", doc_out.to_str().unwrap()]);
    assert_eq!(code(&o), 0, "{}", out_all(&o));
    let doc_text = std::fs::read_to_string(doc_out.join("dep.md")).unwrap_or_default();
    assert!(doc_text.contains("public_api"), "{doc_text}");
    assert!(!doc_text.contains("internal_secret"), "doc leaked pub(pkg): {doc_text}");

    // `ker build --shared` must not export pub(pkg) functions in the C ABI.
    t.write("sh.ker", "pub fn exported(x: Int) -> Int = x + 1\npub(pkg) fn pkg_only(x: Int) -> Int = x + 2\n");
    let hdr = t.join("sh.h");
    let lib = t.join("libsh");
    let o = ker(&t.0, &["build", "--shared", "-o", lib.to_str().unwrap(), "--emit-header", hdr.to_str().unwrap(), "sh.ker"]);
    assert_eq!(code(&o), 0, "{}", out_all(&o));
    let h = std::fs::read_to_string(&hdr).unwrap();
    assert!(h.contains("kt_export_exported"), "{h}");
    assert!(!h.contains("kt_export_pkg_only"), "shared export leaked pub(pkg): {h}");
}

#[test]
fn cross_module_trait_law_return_poly_ascribes_consumer_type() {
    let out_all = |o: &Output| format!("{}{}", stdout(o), stderr(o));
    let t = TempDir::new("law-ret-poly");
    t.write("tr/ker.toml", &manifest("tr", &[]));
    t.write(
        "tr/src/lib.ker",
        "pub struct Wrap[x] { val: x }\npub trait Monoid[a] {\n  fn mempty() -> a\n  fn wrapped() -> Wrap[a]\n  fn mappend(x: a, y: a) -> a\n  law left_id(x: a) { mappend(mempty(), x) == x }\n  law wrap_id() { wrapped() == Wrap { val: mempty() } }\n}\n",
    );
    t.write("app/ker.toml", &manifest("app", &[("tr", "../tr")]));
    t.write(
        "app/src/main.ker",
        "use tr::{Monoid, Wrap, mempty, wrapped, mappend}\nstruct Num { v: Int }\nimpl Monoid[Num] {\n  fn mempty() -> Num = Num { v: 0 }\n  fn wrapped() -> Wrap[Num] = Wrap { val: Num { v: 0 } }\n  fn mappend(x: Num, y: Num) -> Num = Num { v: x.v + y.v }\n}\nfn main() ! Console { println(show(mappend(mempty(), Num { v: 7 }).v)) }\n",
    );
    let o = ker(&t.join("app"), &["check"]);
    assert_eq!(code(&o), 0, "{}", out_all(&o));
    let o = ker(&t.join("app"), &["test", "--no-cache"]);
    assert_eq!(code(&o), 0, "{}", out_all(&o));
    let o = ker(&t.join("app"), &["run", "--eval"]);
    assert_eq!(code(&o), 0, "{}", out_all(&o));
    assert_eq!(stdout(&o), "7\n");
}

#[test]
fn dependency_submodule_trait_impls_are_visible_to_clients() {
    let out_all = |o: &Output| format!("{}{}", stdout(o), stderr(o));
    let t = TempDir::new("dep-sub-impl");
    t.write("dep/ker.toml", &manifest("dep", &[]));
    t.write(
        "dep/src/lib.ker",
        "pub trait Greet[a] {\n  fn greet(x: a) -> String\n}\npub struct Bot { name: String }\npub fn say_hi(b: Bot) -> String = greet(b)\n",
    );
    t.write(
        "dep/src/impls.ker",
        "use dep::{Greet, Bot}\nimpl Greet[Bot] {\n  fn greet(b: Bot) -> String = \"hi {b.name}\"\n}\n",
    );
    t.write("app/ker.toml", &manifest("app", &[("dep", "../dep")]));
    t.write(
        "app/src/main.ker",
        "use dep::{Bot, greet, say_hi}\nfn main() ! Console {\n  let b = Bot { name: \"ker\" }\n  println(say_hi(b))\n  println(greet(b))\n}\n",
    );
    for args in [vec!["run", "--eval"], vec!["run", "--native-only"]] {
        let o = ker(&t.join("app"), &args);
        assert_eq!(code(&o), 0, "{args:?}: {}", out_all(&o));
        assert_eq!(stdout(&o), "hi ker\nhi ker\n", "{args:?}");
    }
}

#[test]
fn dot_call_arguments_take_the_selected_callees_names_and_defaults() {
    let out_all = |o: &Output| format!("{}{}", stdout(o), stderr(o));
    let t = TempDir::new("dot-call-args");
    let runs = |file: &str, want: &str| {
        for args in [vec!["run", "--eval", file], vec!["run", "--native-only", file]] {
            let o = ker(&t.0, &args);
            assert_eq!(code(&o), 0, "{args:?}: {}", out_all(&o));
            assert_eq!(stdout(&o), want, "{args:?}");
        }
    };

    // A bounded generic default is instantiated at each call's type.
    t.write(
        "bounded.ker",
        "trait Mon[a] {\n  fn zero() -> a\n  fn plus(x: a, y: a) -> a\n}\nstruct A { n: Int }\nstruct B { s: String }\n\
impl Mon[A] { fn zero() -> A = A { n: 7 }  fn plus(x: A, y: A) -> A = A { n: x.n + y.n } }\n\
impl Mon[B] { fn zero() -> B = B { s: \"z\" }  fn plus(x: B, y: B) -> B = B { s: x.s ++ y.s } }\n\
fn f(x: a, y: a = zero()) -> a where Mon[a] = plus(x, y)\n\
fn main() ! Console {\n  println(show(A { n: 3 }.f().n))\n  println(B { s: \"a\" }.f().s)\n  println(show(A { n: 3 }.f(y: A { n: 1 }).n))\n}\n",
    );
    runs("bounded.ker", "10\naz\n4\n");

    // The receiver runs first, then the written arguments in source order,
    // then the defaults; a piped value comes before the receiver.
    t.write(
        "order.ker",
        "struct P { v: Int }\nfn trace(tag: String, n: Int) -> Int ! Console { println(tag); n }\nfn dflt() -> Int = 100\n\
fn g(p: P, a: Int, b: Int = 2, c: Int = dflt()) -> Int = p.v * 1000 + a * 100 + b * 10 + c\n\
fn mk(n: Int) -> P ! Console { println(\"recv\"); P { v: n } }\n\
fn main() ! Console {\n  println(show(mk(1).g(b: trace(\"b\", 3), a: trace(\"a\", 4))))\n  println(show(mk(2).g(5, c: 9)))\n  println(show(trace(\"pipe\", 6) |> mk(3).g(b: 1)))\n}\n",
    );
    runs("order.ker", "recv\nb\na\n1530\nrecv\n2529\npipe\nrecv\n3710\n");

    // Capability operations: named, piped and `with` calls.
    t.write(
        "ops.ker",
        "cap effect E { op(x: Int, y: Int = 20) -> Int }\ncap effect Sc { scoped(tag: Int = 30, step: Int = 4, body: () -> Int = fn() { 0 }) -> Int }\n\
fn main() ! Console {\n  let a = handle { h.op(y: 1, x: 2) } as h { op(x, y) => resume(x * 10 + y) }\n  let b = handle { 2 |> h.op(y: 7) } as h { op(x, y) => resume(x * 10 + y) }\n\
  let c = handle { with h.scoped(step: 5); 3 } as h { scoped(tag, step, k) => resume(tag + step * 100 + k()) }\n  let d = handle { h.op(5) } as h { op(x, y) => resume(x * 10 + y) }\n  println(\"{a} {b} {c} {d}\")\n}\n",
    );
    runs("ops.ker", "21 27 533 70\n");

    // A `total fn` may omit a total trait method's default.
    t.write(
        "total.ker",
        "pub trait Add[a] { total fn add_opt(self: a, x: Int = 1) -> Int }\nimpl Add[Int] { fn add_opt(self, x) { self + x } }\ntotal fn caller(n: Int) -> Int { n.add_opt() }\nfn main() ! Console { println(show(caller(4))) }\n",
    );
    runs("total.ker", "5\n");

    // Contracts read named arguments by parameter, not by position.
    t.write(
        "insert.ker",
        "total fn pos(d: Dict[Int, Int]) -> Int {\n  let e = d.insert(2, 1)\n  e[2]\n}\ntotal fn named(d: Dict[Int, Int]) -> Int {\n  let e = d.insert(val: 2, key: 1)\n  e[2]\n}\n",
    );
    let o = ker(&t.0, &["check", "insert.ker"]);
    assert_eq!(code(&o), 1, "{}", out_all(&o));
    assert!(out_all(&o).contains("insert.ker:7:3"), "the key is 1, not 2: {}", out_all(&o));
    assert!(!out_all(&o).contains("insert.ker:3:"), "{}", out_all(&o));

    // An argument written with its name proves what it proves by position: a measure that falls, an index in bounds.
    let named = |step: &str| {
        format!(
            "type N = Z\ntotal fn go(x: N, j: Int) -> Int decreases j {{ if j <= 0 {{ 0 }} else {{ 1 + x.go(j: {step}) }} }}\n\
total fn at(x: N, xs: Array[Int], i: Int) -> Int requires i >= 0 requires i < len(xs) {{ xs[i] }}\n\
total fn first(x: N, xs: Array[Int]) -> Int requires len(xs) > 0 {{ x.at(i: 0, xs: xs) }}\n\
fn main() ! Console {{ println(show(go(Z, 2) + first(Z, [4, 5]))) }}\n"
        )
    };
    t.write("named.ker", &named("j - 1"));
    runs("named.ker", "6\n");
    t.write("named_same.ker", &named("j"));
    let o = ker(&t.0, &["check", "named_same.ker"]);
    assert_eq!(code(&o), 1, "{}", out_all(&o));
    assert!(out_all(&o).contains("named_same.ker:2:") && !out_all(&o).contains("named_same.ker:4:"), "only the measure that stays: {}", out_all(&o));
}

#[test]
fn dot_call_chains_resolve_defaults_through_bounds_and_enforce_them() {
    let out_all = |o: &Output| format!("{}{}", stdout(o), stderr(o));
    let t = TempDir::new("dot-chain-bounds");

    // 10-step chain of dot-calls with default and named args where each step's
    // receiver type flows through the previous step's associated-type bound.
    let mut src = String::from(
        "trait Next[a] {\n  type Out\n  fn advance(x: a, add: Int = 1) -> Out\n}\nfn hop(x: a, add: Int = 1) -> a::Out where Next[a] = x.advance(add: add)\n",
    );
    for i in 0..=10 {
        src.push_str(&format!("struct S{i} {{ v: Int }}\n"));
    }
    for i in 0..10 {
        let j = i + 1;
        src.push_str(&format!(
            "impl Next[S{i}] {{\n  type Out = S{j}\n  fn advance(x: S{i}, add: Int) -> S{j} = S{j} {{ v: x.v + add }}\n}}\nfn step{i}(x: S{i}, add: Int = 1) -> S{j} = hop(x, add: add)\nfn m{i}(x: S{i}, add: Int = 1) = x.advance(add: add)\n"
        ));
    }
    src.push_str("fn c0() = S0 { v: 0 }.advance()\n");
    for i in 1..10 {
        let prev = i - 1;
        if i % 2 == 0 {
            src.push_str(&format!("fn c{i}() = c{prev}().advance()\n"));
        } else {
            src.push_str(&format!("fn c{i}() = c{prev}().advance(add: 2)\n"));
        }
    }
    src.push_str("fn d0() = S0 { v: 0 }.step0()\n");
    for i in 1..10 {
        let prev = i - 1;
        if i % 2 == 0 {
            src.push_str(&format!("fn d{i}() = d{prev}().step{i}()\n"));
        } else {
            src.push_str(&format!("fn d{i}() = d{prev}().step{i}(add: 2)\n"));
        }
    }
    src.push_str("fn e0() = S0 { v: 0 }.m0()\n");
    for i in 1..10 {
        let prev = i - 1;
        if i % 2 == 0 {
            src.push_str(&format!("fn e{i}() = e{prev}().m{i}()\n"));
        } else {
            src.push_str(&format!("fn e{i}() = e{prev}().m{i}(add: 2)\n"));
        }
    }
    src.push_str("fn main() ! Console { println(\"{c9().v} {d9().v} {e9().v}\") }\n");
    t.write("chain.ker", &src);
    let o = ker(&t.0, &["run", "--eval", "chain.ker"]);
    assert_eq!(code(&o), 0, "{}", out_all(&o));
    assert_eq!(stdout(&o), "15 15 15\n");

    // Violating a trait bound (`Ord`) or static predicate (`Data`) on a dot-call
    // that uses a default argument must be refused.
    t.write(
        "bad_ord.ker",
        "struct NoOrd { f: (Int) -> Int }\nfn need_ord(x: a, tag: Int = 1) -> Int where Ord[a] = tag\nfn main() ! Console { println(show(NoOrd { f: fn(n: Int) { n } }.need_ord())) }\n",
    );
    let o = ker(&t.0, &["check", "bad_ord.ker"]);
    assert_eq!(code(&o), 1, "dot-call with default must enforce Ord bound: {}", out_all(&o));

    t.write(
        "bad_data.ker",
        "struct HasFn { f: (Int) -> Int }\nfn need_data(x: a, tag: Int = 1) -> Int where Data[a] = tag\nfn main() ! Console { println(show(HasFn { f: fn(n: Int) { n } }.need_data())) }\n",
    );
    let o = ker(&t.0, &["check", "bad_data.ker"]);
    assert_eq!(code(&o), 1, "dot-call with default must enforce Data bound: {}", out_all(&o));
    assert!(out_all(&o).contains("NOT DATA") || out_all(&o).contains("Data"), "{}", out_all(&o));
}

#[test]
fn dependency_tests_do_not_leak_holes_or_debug_trace_into_clients() {
    let out_all = |o: &Output| format!("{}{}", stdout(o), stderr(o));

    // 1. Dependency test containing a typed hole must not break client build/test/--strict.
    let t = TempDir::new("dep-test-hole");
    t.write("dep/ker.toml", &manifest("dep", &[]));
    t.write(
        "dep/src/lib.ker",
        "pub fn answer() -> Int = 42\ntest \"wip\" {\n  let x: Int = ?todo\n  assert(x == 0)\n}\n",
    );
    t.write("app/ker.toml", &manifest("app", &[("dep", "../dep")]));
    t.write(
        "app/src/main.ker",
        "use dep::{answer}\nfn main() ! Console { println(show(answer())) }\ntest \"app_ok\" { let got = answer(); assert(got == 42) }\n",
    );
    let o = ker(&t.join("app"), &["check", "--strict"]);
    assert_eq!(code(&o), 0, "strict check failed on dep test hole: {}", out_all(&o));
    let o = ker(&t.join("app"), &["test", "--no-cache"]);
    assert_eq!(code(&o), 0, "client test failed on dep test hole: {}", out_all(&o));
    let bin = t.join("app_bin");
    let o = ker(&t.join("app"), &["build", "-o", bin.to_str().unwrap()]);
    assert_eq!(code(&o), 0, "client build failed on dep test hole: {}", out_all(&o));
    let o = ker(&t.join("app"), &["run", "--eval"]);
    assert_eq!(code(&o), 0, "{}", out_all(&o));
    assert_eq!(stdout(&o), "42\n");
    assert!(!stderr(&o).contains("?todo"), "client eval warned on dep test hole: {}", stderr(&o));
    // Testing `dep` directly must still reject its own hole.
    let o = ker(&t.join("dep"), &["test", "--no-cache"]);
    assert_eq!(code(&o), 1, "dep's own ker test must still reject ?todo: {}", out_all(&o));

    // 2. Dependency test containing `debug_trace` must not break client `--release`.
    let t = TempDir::new("dep-test-trace");
    t.write("dep/ker.toml", &manifest("dep", &[]));
    t.write(
        "dep/src/lib.ker",
        "pub fn answer() -> Int = 42\ntest \"dev_trace\" {\n  let v = debug_trace(\"t\", answer())\n  assert(v == 42)\n}\n",
    );
    t.write("app/ker.toml", &manifest("app", &[("dep", "../dep")]));
    t.write("app/src/main.ker", "use dep::{answer}\nfn main() ! Console { println(show(answer())) }\n");
    let o = ker(&t.join("app"), &["check", "--release"]);
    assert_eq!(code(&o), 0, "release check failed on dep test debug_trace: {}", out_all(&o));
    let bin = t.join("app_rel");
    let o = ker(&t.join("app"), &["build", "--release", "-o", bin.to_str().unwrap()]);
    assert_eq!(code(&o), 0, "release build failed on dep test debug_trace: {}", out_all(&o));
}

#[test]
fn bare_pipe_and_with_into_defaulted_dot_calls_fill_no_defaults() {
    let out_all = |o: &Output| format!("{}{}", stdout(o), stderr(o));
    let t = TempDir::new("bare-dot-defaults");

    // 1. Bare pipe into a method with a default parameter -> E_ARITY.
    t.write(
        "pipe_method.ker",
        "struct R {}\nfn f(r: R, x: Int, y: Int = 0) -> Int = x + y\nfn g() -> Int = 1 |> R {}.f\n",
    );
    let o = ker(&t.0, &["check", "pipe_method.ker"]);
    assert_eq!(code(&o), 1, "{}", out_all(&o));
    let msg = out_all(&o);
    assert!(msg.contains("ARITY"), "expected E_ARITY: {msg}");

    // 2. Bare pipe into a capability op with a default parameter -> E_ARITY.
    t.write(
        "pipe_cap.ker",
        "cap effect E { op(x: Int, y: Int = 0) -> Int }\nfn g() -> Int = handle { 1 |> h.op } as h { op(x, y) => resume(x + y) }\n",
    );
    let o = ker(&t.0, &["check", "pipe_cap.ker"]);
    assert_eq!(code(&o), 1, "{}", out_all(&o));
    let msg = out_all(&o);
    assert!(msg.contains("ARITY"), "expected E_ARITY: {msg}");

    // 3. Bare `with h.op` on a capability op with a default parameter -> E_TYPE_MISMATCH.
    t.write(
        "with_cap.ker",
        "cap effect E { op(x: Int = 0, body: () -> Int = fn() { 0 }) -> Int }\nfn g() -> Int = handle { with h.op; 1 } as h { op(x, k) => resume(x + k()) }\n",
    );
    let o = ker(&t.0, &["check", "with_cap.ker"]);
    assert_eq!(code(&o), 1, "{}", out_all(&o));
    let msg = out_all(&o);
    assert!(msg.contains("TYPE MISMATCH"), "expected E_TYPE_MISMATCH: {msg}");

    // 4. Parenthesized forms (`1 |> R {}.f()`, `1 |> h.op()`, `with h.op(); 1`) still fill defaults.
    t.write(
        "ok_forms.ker",
        "struct R {}\nfn f(r: R, x: Int, y: Int = 10) -> Int = x + y\ncap effect E { op(x: Int, y: Int = 20) -> Int }\ncap effect Sc { scoped(tag: Int = 30, body: () -> Int = fn() { 0 }) -> Int }\nfn main() ! Console {\n  let a = 1 |> R {}.f()\n  let b = handle { 2 |> h.op() } as h { op(x, y) => resume(x + y) }\n  let c = handle { with h.scoped(); 3 } as h { scoped(tag, k) => resume(tag + k()) }\n  println(\"{a} {b} {c}\")\n}\n",
    );
    let o = ker(&t.0, &["run", "--eval", "ok_forms.ker"]);
    assert_eq!(code(&o), 0, "{}", out_all(&o));
    assert_eq!(stdout(&o), "11 22 33\n");
}

#[test]
fn dependency_test_device_open_does_not_require_device_cap_in_clients() {
    let out_all = |o: &Output| format!("{}{}", stdout(o), stderr(o));
    let t = TempDir::new("dep-test-device");
    t.write("dep/ker.toml", &manifest("dep", &[]));
    t.write(
        "dep/src/lib.ker",
        r#"pub fn ok() -> Int = 1
itest "ref_dev" {
  let _ = handle { with dev <- device::open("reference"); let _ = device::info(dev); 0 } { throw(_) => 0 }
}
"#,
    );
    t.write("app/ker.toml", &manifest("app", &[("dep", "../dep")]));
    t.write(
        "app/src/main.ker",
        "use dep::{ok}\nfn main() ! Console { println(show(ok())) }\n",
    );
    let o = ker(&t.join("dep"), &["check"]);
    assert_eq!(code(&o), 0, "dep check: {}", out_all(&o));
    let o = ker(&t.join("app"), &["check"]);
    assert_eq!(code(&o), 0, "app check must not require Device cap from dep itest: {}", out_all(&o));
    let o = ker(&t.join("app"), &["run", "--eval"]);
    assert_eq!(code(&o), 0, "app run: {}", out_all(&o));
    assert_eq!(stdout(&o), "1\n");

    // Control: a real library function opening `device::open("reference")` must still require `Device`.
    let t2 = TempDir::new("dep-lib-device");
    t2.write("dep/ker.toml", &manifest("dep", &[]));
    t2.write(
        "dep/src/lib.ker",
        "pub fn use_dev() -> Int ! DeviceOpen {\n  handle { with dev <- device::open(\"reference\"); let _ = device::info(dev); 1 } { throw(_) => 0 }\n}\n",
    );
    t2.write("app/ker.toml", &manifest("app", &[("dep", "../dep")]));
    t2.write("app/src/main.ker", "use dep::{use_dev}\nfn main() -> Int ! DeviceOpen = use_dev()\n");
    let o = ker(&t2.join("app"), &["check"]);
    assert_eq!(code(&o), 1, "dep library device::open must still require Device grant: {}", out_all(&o));
    assert!(out_all(&o).contains("E_CAPS_UNGRANTED"), "{}", out_all(&o));
}

/// A dependency's law runs where it is written: a client impl reached
/// through a re-exported module gets the law, and a trap inside the law
/// points at the dependency's source, not the client's.
#[test]
fn a_dependency_law_is_checked_in_its_own_module() {
    let out_all = |o: &Output| format!("{}{}", stdout(o), stderr(o));
    let t = TempDir::new("dep-law-home");
    t.write("dep/ker.toml", &manifest("dep", &[]));
    t.write("dep/src/lib.ker", "pub use dep::nested::math\npub effect Ping {\n  ping() -> Int\n  law oob() {\n    let xs: Array[Int] = []\n    xs[ping()] == 0\n  }\n}\n");
    t.write("dep/src/nested/math.ker", "pub trait Rule[a] {\n  fn pick(x: a) -> a\n  law same(x: a) { pick(x) == x }\n}\n");
    t.write("app/ker.toml", &manifest("app", &[("dep", "../dep")]));
    t.write("app/src/main.ker", "use dep::math\nimpl math::Rule[Int] {\n  fn pick(x: Int) -> Int = x\n}\nfn main() ! Console { println(show(math::pick(2))) }\n");
    let o = ker(&t.join("app"), &["test", "--no-cache"]);
    assert_eq!(code(&o), 0, "{}", out_all(&o));
    assert!(stdout(&o).contains("ok    law dep::nested::math::Rule[Int]::same"), "{}", out_all(&o));

    t.write("app/src/main.ker", "pub fn innocent(n: Int) -> Int {\n  let m = n * 2\n  m + 1\n}\nuse dep::{Ping, ping}\nfn run_p(body: () -> a ! {Ping | e}) -> a ! e {\n  handle body() { ping() => resume(0) }\n}\ntest laws Ping for run_p\nfn main() {}\n");
    let o = ker(&t.join("app"), &["test", "--no-cache"]);
    assert_eq!(code(&o), 1, "{}", out_all(&o));
    let all = out_all(&o);
    assert!(all.contains("kiface:dep/dep:4:3") && !all.contains("innocent"), "{all}");
}

#[test]
fn dependency_impl_and_effect_laws_do_not_leak_holes_or_debug_trace_into_clients() {
    let out_all = |o: &Output| format!("{}{}", stdout(o), stderr(o));
    let t = TempDir::new("dep-laws-leak");
    t.write("dep/ker.toml", &manifest("dep", &[]));
    t.write(
        "dep/src/lib.ker",
        r#"pub fn answer() -> Int = 42
pub trait MyT[a] {
  fn val(x: a) -> Int
  law wip(x: a) { let _: Int = ?todo; val(x) == val(x) }
}
pub struct S { v: Int }
impl MyT[S] { fn val(x: S) -> Int = x.v }
pub effect E {
  get() -> Int
  law dbg() { let _ = debug_trace("law", get()); true }
}
pub fn run_e(body: () -> a ! {E | e}) -> a ! e { handle body() { get() => resume(1) } }
test laws E for run_e
"#,
    );
    t.write("app/ker.toml", &manifest("app", &[("dep", "../dep")]));
    t.write(
        "app/src/main.ker",
        "use dep::{answer}\nfn main() ! Console { println(show(answer())) }\ntest \"app_ok\" { let got = answer(); assert(got == 42) }\n",
    );

    let o = ker(&t.join("app"), &["check", "--strict"]);
    assert_eq!(code(&o), 0, "app check --strict failed on dep laws: {}", out_all(&o));
    let o = ker(&t.join("app"), &["check", "--release"]);
    assert_eq!(code(&o), 0, "app check --release failed on dep laws: {}", out_all(&o));
    let o = ker(&t.join("app"), &["test", "--no-cache"]);
    assert_eq!(code(&o), 0, "app test failed on dep laws: {}", out_all(&o));
    let bin = t.join("app_bin");
    let o = ker(&t.join("app"), &["build", "-o", bin.to_str().unwrap()]);
    assert_eq!(code(&o), 0, "app build failed on dep laws: {}", out_all(&o));
    let bin_rel = t.join("app_rel");
    let o = ker(&t.join("app"), &["build", "--release", "-o", bin_rel.to_str().unwrap()]);
    assert_eq!(code(&o), 0, "app build --release failed on dep laws: {}", out_all(&o));
    let o = ker(&t.join("app"), &["audit"]);
    assert_eq!(code(&o), 0, "app audit failed: {}", out_all(&o));

    // Dependency's own `ker test` must still expand its laws and reject `?todo`.
    let o = ker(&t.join("dep"), &["test", "--no-cache"]);
    assert_eq!(code(&o), 1, "dep's own ker test must still reject ?todo in its law: {}", out_all(&o));
    assert!(out_all(&o).contains("pkg:dep/src/lib.ker:4:32") && out_all(&o).contains("`ker test` refuses programs with unfilled"), "{}", out_all(&o));
}

#[test]
fn an_unused_module_with_only_its_own_impls_is_not_loaded() {
    let t = TempDir::new("dep-unused-impl");
    t.write("dep/ker.toml", &manifest("dep", &[]));
    t.write("dep/src/lib.ker", "pub fn ok() -> Int { 42 }\n");
    t.write(
        "dep/src/wip.ker",
        "struct Tag { n: Int }\nimpl Display[Tag] { fn display(t: Tag) -> String = \"tag\" }\nlet big: Int = 9223372036854775807 + 1\nfn later() -> Int { ?todo }\n",
    );
    t.write("app/ker.toml", &manifest("app", &[("dep", "../dep")]));
    t.write("app/src/main.ker", "use dep::{ok}\nfn main() ! Console { println(show(ok())) }\n");
    for args in [vec!["run", "--eval"], vec!["run", "--native-only"]] {
        let o = ker(&t.join("app"), &args);
        assert_eq!(code(&o), 0, "{args:?}: {}{}", stdout(&o), stderr(&o));
        assert_eq!(stdout(&o), "42\n", "{args:?}");
    }
    let o = ker(&t.join("app"), &["check", "--strict"]);
    assert_eq!(code(&o), 0, "{}{}", stdout(&o), stderr(&o));
}

#[test]
fn modules_that_share_a_last_name_load_without_importing_each_other() {
    let t = TempDir::new("twin-modules");
    t.write("dep/ker.toml", &manifest("dep", &[]));
    t.write("dep/src/lib.ker", "pub fn greeting() -> Int = 42\n");
    t.write("dep/src/input/types.ker", "pub fn a() -> Int = 7\n");
    t.write("dep/src/output/types.ker", "pub fn b() -> Int = 8\n");
    t.write("app/ker.toml", &manifest("app", &[("dep", "../dep")]));
    t.write("app/src/main.ker", "use dep::{greeting}\nfn main() ! Console { println(show(greeting())) }\n");
    let o = ker(&t.join("app"), &["run", "--eval"]);
    assert_eq!(code(&o), 0, "{}{}", stdout(&o), stderr(&o));
    assert_eq!(stdout(&o), "42\n");

    t.write("bin/ker.toml", &manifest("bin", &[]));
    t.write("bin/src/input/types.ker", "pub fn a() -> Int = 7\n");
    t.write("bin/src/output/types.ker", "pub fn b() -> Int = 8\n");
    t.write("bin/src/main.ker", "use bin::input::types::{a}\nuse bin::output::types::{b}\nfn main() ! Console { println(show(a() + b())) }\n");
    let o = ker(&t.join("bin"), &["run", "--eval"]);
    assert_eq!(code(&o), 0, "{}{}", stdout(&o), stderr(&o));
    assert_eq!(stdout(&o), "15\n");
    // A module the entry does not import is still checked, but adds no name to the entry.
    t.write("bin/src/main.ker", "fn main() ! Console { println(show(types::a())) }\n");
    let o = ker(&t.join("bin"), &["check"]);
    assert_eq!(code(&o), 1, "{}{}", stdout(&o), stderr(&o));
    assert!(stdout(&o).contains("I can't find a variable or function named `types::a`"), "{}{}", stdout(&o), stderr(&o));
}

#[test]
fn a_default_that_calls_its_own_function_is_not_recursion() {
    let choose = "pub total fn choose(x: Int = choose(5)) -> Int = x\n";
    let t = TempDir::new("total-default");
    t.write("total.ker", &format!("{choose}fn main() ! Console {{ println(show(choose())) }}\n"));
    let o = ker(&t.join(""), &["run", "total.ker"]);
    assert_eq!((code(&o), stdout(&o).trim()), (0, "5"), "{}", stderr(&o));

    t.write("dep/ker.toml", &manifest("dep", &[]));
    t.write("dep/src/lib.ker", choose);
    t.write("app/ker.toml", &manifest("app", &[("dep", "../dep")]));
    t.write("app/src/main.ker", "use dep::choose\nfn main() ! Console { println(show(choose())) }\n");
    let o = ker(&t.join("app"), &["run"]);
    assert_eq!((code(&o), stdout(&o).trim()), (0, "5"), "{}", stderr(&o));

    // A default that omits its own argument does call itself.
    t.write("selfd.ker", "total fn f(x: Int = f()) -> Int = x\nfn main() ! Console { println(show(f(1))) }\n");
    let o = ker(&t.join(""), &["check", "selfd.ker"]);
    assert_eq!(code(&o), 1, "{}", stdout(&o));
    assert!(stdout(&o).contains("the default value of `x` in `f`"), "{}", stdout(&o));
    assert!(!stdout(&o).contains("$default"), "{}", stdout(&o));
}

#[test]
fn a_function_depends_on_what_its_defaults_call() {
    let t = TempDir::new("default-digest");
    let digest = |g_body: &str| -> (String, Vec<String>, bool) {
        t.write("h.ker", &format!("fn g() -> Int = {g_body}\nfn f(x: Int = g()) -> Int = x\n"));
        let j = json_of(&ker(&t.join(""), &["graph", "--json", "h.ker"]));
        let f = j.get("nodes").and_then(|n| n.as_array()).unwrap().iter().find(|n| n.get("name").and_then(|x| x.as_str()) == Some("f")).unwrap().clone();
        (f.get("dep_digest").unwrap().as_str().unwrap().to_string(), strs(f.get("deps").unwrap()), f.get("recursive").unwrap().as_bool().unwrap())
    };
    let (one, deps, recursive) = digest("1");
    let (two, _, _) = digest("2");
    assert_ne!(one, two, "editing what a default calls must change its function's dep_digest");
    assert!(!recursive);
    assert!(!deps.is_empty(), "{deps:?}");
}
