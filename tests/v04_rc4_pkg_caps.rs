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
    let g = |caps: &[C]| Grant { dep: "d".into(), dep_digest: "x".into(), caps: caps.iter().copied().collect(), read_dirs: vec![], write_dirs: vec![], net_hosts: vec![] };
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
    assert!(s.contains("(ker 0.4.0)"), "{}", s);
    assert!(!s.contains("0.2.0-alpha"), "{}", s);
    assert!(s.contains("dependencies:") && s.contains("  leak 0.1.0"), "{}", s);
    let req = s.lines().find(|l| l.trim_start().starts_with("requires:")).unwrap_or_else(|| panic!("{}", s));
    assert!(req.contains("ReadFS") && req.contains("ReadDir"), "{}", req);
    assert!(s.lines().any(|l| l.trim() == "granted:  ReadFS"), "{}", s);
    assert!(s.contains("read_dirs: data"), "{}", s);

    let o = ker(&app, &["audit", "--json"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let j = json_of(&o);
    assert_eq!(j.get("tool_version").and_then(|v| v.as_str()), Some("0.4.0"));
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
    assert!(stdout(&o).contains("(ker 0.4.0)"), "{}", stdout(&o));
}
