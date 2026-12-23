//! v0.4-rc6 final regressions (Fable v0.4-rc5 audit).
//!
//! 1. Core-trait overrides on a field type dispatch inside structural
//!    `==` / `<` / `show` of the types that contain it.
//! 2. A concrete override beside a merely constructed instantiation, or
//!    reached through a generic wrapper, runs on both backends. A type's
//!    own override hides its fields from that trait's search (Fable hold).
//! 3. The build cache records only the tree it fingerprinted.
//! 4. kerd: overlay reads are stamped (manifest buffers, saves), and
//!    unsaved modules in directories not yet on disk are checked.
//! 5. Transitive dev-dependencies take `ker.caps` grants everywhere.
//! 6. `ker new` and `ker doc --out` refuse symlinked parents.
//! 7. A trait law naming a third module by path works in a client.

use std::{
    collections::{BTreeMap, HashMap},
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};

use ker::ide::kerd::KerdDb;
use ker::json::Json;
use ker::pkg::kiface::{BuildCoordinator, BuildOutcome};
use ker::pkg::lock::{resolve_workspace, ResolveOptions};

const KER: &str = env!("CARGO_BIN_EXE_ker");

// ---------------------------------------------------------------------------
// Harness

static NEXT: AtomicU64 = AtomicU64::new(0);

/// A fresh scratch directory under Cargo's target tmp dir, removed on drop.
struct Temp(PathBuf);

impl Temp {
    fn new(tag: &str) -> Self {
        let p = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("rc6-{tag}-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        std::fs::create_dir_all(&p).unwrap();
        Self(p.canonicalize().unwrap())
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
    fn file(&self, name: &str, src: &str) -> PathBuf {
        let p = self.0.join(name);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, src).unwrap();
        p
    }
    fn uri(&self, name: &str) -> String {
        format!("file://{}", self.0.join(name).display())
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Run {
    code: i32,
    out: String,
    err: String,
}

impl Run {
    fn all(&self) -> String {
        format!("{}{}", self.out, self.err)
    }
}

fn ker_at(t: &Temp, dir: &Path, args: &[&str]) -> Run {
    let o = Command::new(KER)
        .args(args)
        .current_dir(dir)
        .env("HOME", t.0.join(".home"))
        .env("KER_HOME", t.0.join(".kerhome"))
        .env_remove("KER_TARGET_DIR")
        .output()
        .expect("run ker");
    Run { code: o.status.code().unwrap_or(-1), out: String::from_utf8_lossy(&o.stdout).into_owned(), err: String::from_utf8_lossy(&o.stderr).into_owned() }
}

fn ker(t: &Temp, dir: &str, args: &[&str]) -> Run {
    ker_at(t, &t.path(dir), args)
}

/// `ker run` of `file` on both backends prints `want`.
fn runs_both(t: &Temp, file: &str, want: &str) {
    for b in ["--eval", "--native"] {
        let r = ker(t, "", &["run", b, t.path(file).to_str().unwrap()]);
        assert_eq!((r.code, r.out.as_str()), (0, want), "{file} {b}: {}", r.all());
    }
}

fn mani(name: &str, deps: &[(&str, &str)], dev: &[(&str, &str)]) -> String {
    let mut s = format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\n");
    for (d, p) in deps {
        s.push_str(&format!("{d} = {{ path = \"{p}\" }}\n"));
    }
    if !dev.is_empty() {
        s.push_str("\n[dev-dependencies]\n");
        for (d, p) in dev {
            s.push_str(&format!("{d} = {{ path = \"{p}\" }}\n"));
        }
    }
    s
}

fn codes(db: &mut KerdDb, uri: &str) -> Vec<String> {
    let mut v: Vec<String> = db.diagnostics(uri).into_iter().filter(|d| d.is_error()).map(|d| d.code).collect();
    v.sort();
    v.dedup();
    v
}

/// The error codes of package-mode `ker check --json` in `dir`.
fn batch_codes(t: &Temp, dir: &str) -> Vec<String> {
    let r = ker(t, dir, &["check", "--json"]);
    let j = Json::parse(&r.out).unwrap_or_else(|e| panic!("{e}: {}", r.all()));
    let mut v: Vec<String> = j
        .get("diagnostics")
        .and_then(Json::as_array)
        .unwrap_or(&[])
        .iter()
        .filter(|d| d.get("severity").and_then(Json::as_str) == Some("error"))
        .filter_map(|d| d.get("code").and_then(Json::as_str).map(str::to_owned))
        .collect();
    v.sort();
    v.dedup();
    v
}

const MAIN: &str = "use lib\n\nfn main() ! Console {\n  println(show(lib::twice(21)))\n}\n";

/// `app` depends on `lib`.
fn workspace(t: &Temp) {
    t.file("lib/ker.toml", &mani("lib", &[], &[]));
    t.file("lib/src/lib.ker", "pub fn twice(x: Int) -> Int = x * 2\n");
    t.file("app/ker.toml", &mani("app", &[("lib", "../lib")], &[]));
    t.file("app/src/main.ker", MAIN);
}

// ---------------------------------------------------------------------------
// 1–2. Core-trait overrides

const M_R: &str = "struct M { x: Int }\nstruct R { m: M }\n";

#[test]
fn field_overrides_dispatch_inside_structural_eq_ord_and_show() {
    let t = Temp::new("nested");
    t.file(
        "eq.ker",
        &format!("{M_R}impl Eq[M] {{\n  fn eq(a: M, b: M) -> Bool = a.x % 10 == b.x % 10\n}}\nfn main() {{\n  let r1 = R {{ m: M {{ x: 1 }} }}\n  let r2 = R {{ m: M {{ x: 11 }} }}\n  println(\"direct {{M {{ x: 1 }} == M {{ x: 11 }}}}\")\n  println(\"struct {{r1 == r2}}\")\n  println(\"ne {{r1 != r2}}\")\n  println(\"arr {{[r1] == [r2]}}\")\n}}\n"),
    );
    runs_both(&t, "eq.ker", "direct true\nstruct true\nne false\narr true\n");
    t.file("show.ker", &format!("{M_R}impl Show[M] {{\n  fn show(a: M) -> String = \"EMM\"\n}}\nfn main() {{\n  println(show(R {{ m: M {{ x: 1 }} }}))\n}}\n"));
    runs_both(&t, "show.ker", "R { m: EMM }\n");
    t.file(
        "ord.ker",
        &format!("{M_R}impl Eq[M] {{\n  fn eq(a: M, b: M) -> Bool = a.x == b.x\n}}\nimpl Ord[M] {{\n  fn cmp(a: M, b: M) -> Ordering = cmp(b.x, a.x)\n}}\nfn main() {{\n  println(\"direct {{M {{ x: 1 }} < M {{ x: 2 }}}}\")\n  println(\"struct {{R {{ m: M {{ x: 1 }} }} < R {{ m: M {{ x: 2 }} }}}}\")\n}}\n"),
    );
    runs_both(&t, "ord.ker", "direct false\nstruct false\n");
}

#[test]
fn concrete_overrides_run_beside_other_instantiations() {
    let t = Temp::new("insts");
    // A recursive generic type: the override is reached through `Option`.
    t.file(
        "tree.ker",
        "type Tree[k] = Leaf | Node(Tree[k], k, Tree[k])\nimpl Eq[Tree[Int]] {\n  fn eq(a: Tree[Int], b: Tree[Int]) -> Bool = size(a) == size(b)\n}\nfn size(t: Tree[Int]) -> Int = match t {\n  Leaf => 0,\n  Node(l, _, r) => size(l) + 1 + size(r),\n}\nfn main() {\n  let a = Node(Leaf, 1, Leaf)\n  let b = Node(Leaf, 2, Leaf)\n  println(\"direct {a == b}\")\n  println(\"opt {Some(a) == Some(b)}\")\n}\n",
    );
    runs_both(&t, "tree.ker", "direct true\nopt true\n");
    // `Box[String]` is only constructed; `Box[Int]` has the override.
    t.file("bb.ker", "pub struct Box[t] { x: t }\nimpl Eq[Box[Int]] {\n  fn eq(a: Box[Int], b: Box[Int]) -> Bool = a.x % 10 == b.x % 10\n}\n");
    t.file(
        "main.ker",
        "use bb\nfn main() {\n  println(bb::Box { x: \"s\" }.x)\n  println(\"d {bb::Box { x: 1 } == bb::Box { x: 11 }}\")\n  println(\"a {[bb::Box { x: 1 }] == [bb::Box { x: 11 }]}\")\n  println(\"t {(bb::Box { x: 1 }, 0) != (bb::Box { x: 11 }, 0)}\")\n}\n",
    );
    runs_both(&t, "main.ker", "s\nd true\na true\nt false\n");
}

/// `Box[t]` with a generic `Eq` impl, and `W`, which holds a `Box[Int]` but
/// compares with its own `impl Eq[W]`.
const BOX_W: &str = "struct Box[t] { x: t }\nimpl Eq[Box[t]] where Eq[t] {\n  fn eq(a: Box[t], b: Box[t]) -> Bool = a.x == b.x\n}\nstruct W { b: Box[Int], tag: Int }\nimpl Eq[W] {\n  fn eq(a: W, b: W) -> Bool = a.tag == b.tag\n}\n";

/// v0.4-rc6 Fable hold: a type's own override is what the runtime calls on
/// it, so its fields are not searched for that trait's overrides (or
/// instantiations); another trait's search still looks inside.
#[test]
fn own_override_hides_its_fields_from_that_traits_search() {
    let t = Temp::new("opaque");
    let w = |b: i32| format!("W {{ b: Box {{ x: {b} }}, tag: 0 }}");
    let (w1, w2) = (w(1), w(2));
    t.file("h11.ker", &format!("{BOX_W}fn main() {{\n  println(\"arr {{[{w1}] == [{w2}]}}\")\n}}\n"));
    runs_both(&t, "h11.ker", "arr true\n");
    t.file(
        "h12.ker",
        &format!("{BOX_W}struct Outer {{ w: W, n: Int }}\nfn main() {{\n  println(\"opt {{Some({w1}) == Some({w2})}}\")\n  println(\"tuple {{({w1}, 1) != ({w2}, 1)}}\")\n  println(\"outer {{[Outer {{ w: {w1}, n: 0 }}] == [Outer {{ w: {w2}, n: 0 }}]}}\")\n}}\n"),
    );
    runs_both(&t, "h12.ker", "opt true\ntuple false\nouter true\n");
    // The same for `Ord` and `Show`.
    t.file(
        "ord.ker",
        &format!("{BOX_W}impl Ord[Box[t]] where Ord[t] {{\n  fn cmp(a: Box[t], b: Box[t]) -> Ordering = cmp(a.x, b.x)\n}}\nimpl Ord[W] {{\n  fn cmp(a: W, b: W) -> Ordering = cmp(b.tag, a.tag)\n}}\nfn main() {{\n  let (a, b) = (W {{ b: Box {{ x: 1 }}, tag: 1 }}, W {{ b: Box {{ x: 2 }}, tag: 2 }})\n  println(\"lt {{[a] < [b]}} {{cmp([a], [b])}}\")\n}}\n"),
    );
    runs_both(&t, "ord.ker", "lt false Greater\n");
    t.file(
        "showg.ker",
        "struct Box[t] { x: t }\nimpl Show[Box[t]] where Show[t] {\n  fn show(a: Box[t]) -> String = \"BOX\"\n}\nstruct W { b: Box[Int], tag: Int }\nimpl Show[W] {\n  fn show(a: W) -> String = \"W!\"\n}\nfn main() {\n  println(show([W { b: Box { x: 1 }, tag: 0 }]))\n  println(\"opt {Some(W { b: Box { x: 1 }, tag: 0 })}\")\n}\n",
    );
    runs_both(&t, "showg.ker", "[W!]\nopt Some(W!)\n");
    // q01: the effect-law harness registers `W`'s impl the same way.
    t.file(
        "q01.ker",
        &format!("{BOX_W}effect Cell {{\n  ping(n: Int) -> Int\n  law same(n: Int) {{ ping(n) }} == {{ ping(n) }}\n}}\nfn h(body: () -> a ! {{Cell | e}}) -> a ! e {{ handle body() {{ ping(n) => resume(n) }} }}\ntest laws Cell for h\nfn main() {{\n  println(\"ok\")\n}}\n"),
    );
    runs_both(&t, "q01.ker", "ok\n");
    let r = ker(&t, "", &["test", "--no-cache", t.path("q01.ker").to_str().unwrap()]);
    assert!(r.code == 0 && r.out.contains("1 passed, 0 failed"), "q01 test: {}", r.all());
    // h2: without its own impl, `NoEq`'s `Box[Int]` field uses the generic
    // impl at `Box[Int]`, and each instantiation of a generic `Show` or
    // `Ord` impl runs inside containers.
    t.file("h2.ker", "struct Box[t] { x: t }\nimpl Eq[Box[t]] where Eq[t] {\n  fn eq(a: Box[t], b: Box[t]) -> Bool = true\n}\nstruct NoEq { b: Box[Int], tag: Int }\nfn main() {\n  println(\"field {NoEq { b: Box { x: 1 }, tag: 0 } == NoEq { b: Box { x: 2 }, tag: 0 }}\")\n}\n");
    runs_both(&t, "h2.ker", "field true\n");
    t.file(
        "generic.ker",
        "struct Box[t] { x: t }\nimpl Show[Box[t]] where Show[t] {\n  fn show(a: Box[t]) -> String = \"B<\" ++ show(a.x) ++ \">\"\n}\nimpl Ord[Box[t]] where Ord[t] {\n  fn cmp(a: Box[t], b: Box[t]) -> Ordering = cmp(b.x, a.x)\n}\nfn main() {\n  println(show([Box { x: 1 }, Box { x: 2 }]))\n  println(\"{(Box { x: \"s\" }, [Box { x: 1.5 }])}\")\n  println(\"{cmp([Box { x: 1 }], [Box { x: 2 }])} {[Box { x: \"a\" }] < [Box { x: \"b\" }]}\")\n  println(show(sort([Box { x: 1 }, Box { x: 3 }, Box { x: 2 }])))\n}\n",
    );
    runs_both(&t, "generic.ker", "[B<1>, B<2>]\n(B<\"s\">, [B<1.5>])\nGreater false\n[B<3>, B<2>, B<1>]\n");
    // `W`'s `Eq` impl does not hide its `Inner` from `show`.
    t.file(
        "show.ker",
        "struct Inner { v: Int }\nimpl Show[Inner] {\n  fn show(a: Inner) -> String = \"IN\"\n}\nstruct W { i: Inner, tag: Int }\nimpl Eq[W] {\n  fn eq(a: W, b: W) -> Bool = a.tag == b.tag\n}\nfn main() {\n  println(show(W { i: Inner { v: 1 }, tag: 0 }))\n  println(\"eq {[W { i: Inner { v: 1 }, tag: 0 }] == [W { i: Inner { v: 2 }, tag: 0 }]}\")\n}\n",
    );
    runs_both(&t, "show.ker", "W { i: IN, tag: 0 }\neq true\n");
    // `W`'s `Box[String]` is never compared, so `impl Eq[Box[Int]]` stays.
    t.file(
        "insts.ker",
        "struct Box[t] { x: t }\nimpl Eq[Box[Int]] {\n  fn eq(a: Box[Int], b: Box[Int]) -> Bool = a.x % 10 == b.x % 10\n}\nstruct W { b: Box[String], tag: Int }\nimpl Eq[W] {\n  fn eq(a: W, b: W) -> Bool = a.tag == b.tag\n}\nfn main() {\n  println(\"w {[W { b: Box { x: \"a\" }, tag: 0 }] == [W { b: Box { x: \"b\" }, tag: 0 }]}\")\n  println(\"box {[Box { x: 1 }] == [Box { x: 11 }]}\")\n}\n",
    );
    runs_both(&t, "insts.ker", "w true\nbox true\n");
}

// ---------------------------------------------------------------------------
// 3. Build cache and input stamps

#[test]
fn builds_cache_only_the_tree_they_fingerprinted() {
    let t = Temp::new("toctou");
    t.file("lib/ker.toml", &mani("lib", &[], &[]));
    t.file("lib/src/lib.ker", "pub fn g() -> Int = 1\n");
    let graph = resolve_workspace(&t.path("lib"), &ResolveOptions::default()).unwrap();
    // The source changes after resolution fingerprinted it.
    t.file("lib/src/lib.ker", "pub fn b() -> Int = 2\n");
    let mut co = BuildCoordinator::new(&t.path("target"));
    co.compile_package_if_stale(&graph, "lib", &BTreeMap::new()).unwrap();
    assert_eq!(co.persisted_build_count("lib"), 0, "build.state recorded a tree it did not fingerprint");
    // Restoring the fingerprinted source reuses nothing compiled from the other.
    t.file("lib/src/lib.ker", "pub fn g() -> Int = 1\n");
    let b = BuildCoordinator::new(&t.path("target")).build_workspace(&t.path("lib")).unwrap();
    let lib = b.get("lib").unwrap();
    assert_eq!(lib.outcome, BuildOutcome::Rebuilt);
    assert!(lib.kiface.export("lib::g").is_some() && lib.kiface.export("lib::b").is_none());
}

#[test]
fn input_reads_are_stamped_from_the_overlay_and_disagree_loudly() {
    let t = Temp::new("stamps");
    let p = t.file("a.ker", "one");
    let ((), read) = ker::pkg::with_inputs(HashMap::new(), || {
        ker::pkg::read_input(&p).unwrap();
        std::fs::write(&p, "two").unwrap();
        ker::pkg::read_input(&p).unwrap();
    });
    assert_eq!(read[&p], ker::pkg::STAMP_CONFLICT);
    let overlay = HashMap::from([(p.clone(), "buffer".to_string())]);
    let (text, read) = ker::pkg::with_inputs(overlay.clone(), || ker::pkg::read_input(&p).unwrap());
    assert_eq!(text, b"buffer");
    assert_eq!(read[&p], ker::pkg::input_stamp(&p, &overlay));
    assert_ne!(read[&p], ker::pkg::input_stamp(&p, &HashMap::new()));
    // Paths in directories that do not exist yet still canonicalize.
    assert_eq!(ker::pkg::canonical_path(&t.path("nd/sub/../x.ker")), Some(t.path("nd/x.ker")));
}

// ---------------------------------------------------------------------------
// 4. kerd

#[test]
fn lsp_root_manifest_buffers_track_edits_saves_and_close() {
    let t = Temp::new("roottoml");
    workspace(&t);
    t.file("app/src/geo.ker", "pub fn g() -> Int = 1\n");
    let src = "use app::geo\n\nfn main() ! Console {\n  println(show(geo::g()))\n}\n";
    t.file("app/src/main.ker", src);
    let (main, toml) = (t.uri("app/src/main.ker"), t.uri("app/ker.toml"));
    let mut db = KerdDb::new();
    db.set_file(main.clone(), src);
    assert!(codes(&mut db, &main).is_empty(), "{:?}", db.diagnostics(&main));
    // An unsaved rename of the package breaks `use app::geo` ...
    let renamed = mani("app2", &[("lib", "../lib")], &[]);
    db.set_file(toml.clone(), renamed.as_str());
    let unsaved = codes(&mut db, &main);
    assert!(!unsaved.is_empty(), "{:?}", db.diagnostics(&main));
    // ... and saving it changes nothing the editor sees.
    t.file("app/ker.toml", &renamed);
    assert_eq!(codes(&mut db, &main), unsaved);
    assert_eq!(unsaved, batch_codes(&t, "app"));
    let fixed = mani("app", &[("lib", "../lib")], &[]);
    db.set_file(toml.clone(), fixed.as_str());
    t.file("app/ker.toml", &fixed);
    assert!(codes(&mut db, &main).is_empty(), "{:?}", db.diagnostics(&main));
    db.close_file(&toml);
    assert!(codes(&mut db, &main).is_empty(), "{:?}", db.diagnostics(&main));
}

#[test]
fn lsp_dependency_manifest_buffers_track_edits_saves_and_close() {
    let t = Temp::new("deptoml");
    workspace(&t);
    let (main, toml) = (t.uri("app/src/main.ker"), t.uri("lib/ker.toml"));
    let mut db = KerdDb::new();
    db.set_file(main.clone(), MAIN);
    db.set_file(toml.clone(), mani("lib", &[], &[]));
    assert!(codes(&mut db, &main).is_empty(), "{:?}", db.diagnostics(&main));
    db.set_file(toml.clone(), "garbage [[[\n");
    assert!(!codes(&mut db, &main).is_empty(), "{:?}", db.diagnostics(&main));
    db.set_file(toml.clone(), mani("lib", &[], &[]));
    assert!(codes(&mut db, &main).is_empty(), "{:?}", db.diagnostics(&main));
    // Rename, save, revert, save, close.
    let renamed = mani("lib2", &[], &[]);
    db.set_file(toml.clone(), renamed.as_str());
    assert!(codes(&mut db, &main).contains(&"E_DEP_NAME_MISMATCH".to_string()), "{:?}", db.diagnostics(&main));
    t.file("lib/ker.toml", &renamed);
    assert_eq!(codes(&mut db, &main), batch_codes(&t, "app"));
    db.set_file(toml.clone(), mani("lib", &[], &[]));
    t.file("lib/ker.toml", &mani("lib", &[], &[]));
    assert!(codes(&mut db, &main).is_empty(), "{:?}", db.diagnostics(&main));
    db.close_file(&toml);
    assert!(codes(&mut db, &main).is_empty(), "{:?}", db.diagnostics(&main));
}

#[test]
fn lsp_checks_unsaved_modules_in_directories_not_on_disk() {
    let t = Temp::new("newdir");
    workspace(&t);
    let src = "use lib\nuse app::nd::x\n\nfn main() ! Console {\n  println(show(lib::twice(21) + x::x()))\n}\n";
    let main = t.uri("app/src/main.ker");
    let mut db = KerdDb::new();
    db.set_file(main.clone(), src);
    assert!(!codes(&mut db, &main).is_empty());
    db.set_file(t.uri("app/src/nd/x.ker"), "pub fn x() -> Int = 1\n");
    assert!(codes(&mut db, &main).is_empty(), "{:?}", db.diagnostics(&main));
    db.set_file(main.clone(), format!("{src}\n"));
    assert!(codes(&mut db, &main).is_empty(), "{:?}", db.diagnostics(&main));
    // The same in a dependency.
    db.set_file(t.uri("lib/src/lib.ker"), "use lib::nd::y\npub fn twice(x: Int) -> Int = x * y::y()\n");
    assert!(!codes(&mut db, &main).is_empty());
    let y = t.uri("lib/src/nd/y.ker");
    db.set_file(y.clone(), "pub fn y() -> Int = 2\n");
    assert!(codes(&mut db, &main).is_empty(), "{:?}", db.diagnostics(&main));
    db.set_file(y, "pub fn y() -> Int = \"two\"\n");
    assert!(!codes(&mut db, &main).is_empty(), "{:?}", db.diagnostics(&main));
    assert!(!t.path("lib/src/nd").exists() && !t.path("app/src/nd").exists());
}

// ---------------------------------------------------------------------------
// 5–6. Packages

/// Pin each grant's digest in `app/ker.caps` from the digest hints `cmd` prints.
fn grant_all(t: &Temp, grants: &[(&str, &str)], cmd: &[&str]) {
    let mut ds: Vec<String> = grants.iter().map(|_| format!("sha256:{}", "0".repeat(64))).collect();
    for _ in 0..=grants.len() {
        t.file("app/ker.caps", &grants.iter().zip(&ds).map(|((d, body), dg)| format!("[grant.{d}]\ndigest = \"{dg}\"\n{body}\n")).collect::<String>());
        let e = ker(t, "app", cmd).all();
        let mut changed = false;
        for (i, (d, _)) in grants.iter().enumerate() {
            if let Some(k) = e.find(&format!("grant for `{d}` pins")) {
                let j = k + e[k..].find("is now ").unwrap() + "is now ".len();
                changed |= ds[i] != e[j..j + 71];
                ds[i] = e[j..j + 71].to_string();
            }
        }
        if !changed {
            return;
        }
    }
    panic!("grants never settled");
}

#[test]
fn transitive_dev_dependencies_take_grants_in_every_command() {
    let t = Temp::new("devtrans");
    t.file("tdep/ker.toml", &mani("tdep", &[], &[]));
    t.file("tdep/src/lib.ker", "pub fn put(p: String) -> Bool ! WriteFS { match write_file(p, \"T\") { Ok(_) => true, Err(_) => false } }\n");
    t.file("dd/ker.toml", &mani("dd", &[("tdep", "../tdep")], &[]));
    t.file("dd/src/lib.ker", "use tdep\n\npub fn go(p: String) -> Bool ! WriteFS { tdep::put(p) }\n");
    t.file("app/ker.toml", &mani("app", &[], &[("dd", "../dd")]));
    t.file("app/src/main.ker", "fn main() ! Console { println(\"main\") }\n");
    t.file("app/tests/t.ker", "use dd\n\nitest \"t\" {\n  let ok = dd::go(\"out/x.txt\")\n  assert(ok)\n}\n");
    std::fs::create_dir_all(t.path("app/out")).unwrap();
    let body = "caps = [\"WriteFS\"]\nwrite_dirs = [\"out\"]\n";
    grant_all(&t, &[("dd", body), ("tdep", body)], &["test", "--no-cache"]);
    for cmd in [&["check"][..], &["build"], &["run"], &["test", "--no-cache"], &["audit"]] {
        let r = ker(&t, "app", cmd);
        assert_eq!(r.code, 0, "{cmd:?}: {}", r.all());
    }
    assert!(t.path("app/out/x.txt").exists());
}

#[cfg(unix)]
#[test]
fn new_and_doc_out_refuse_symlinked_parents() {
    use std::os::unix::fs::symlink;
    let t = Temp::new("guards");
    std::fs::create_dir_all(t.path("outside")).unwrap();
    symlink("outside", t.path("lnk")).unwrap();
    let r = ker(&t, "", &["new", "lnk/p1"]);
    assert_ne!(r.code, 0);
    assert!(r.all().contains("E_TREE_SYMLINK"), "{}", r.all());
    t.file("pkg/ker.toml", &mani("pkg", &[], &[]));
    t.file("pkg/src/lib.ker", "/// Adds one.\npub total fn add_one(n: Int) -> Int = n + 1\n");
    let r = ker(&t, "", &["doc", "pkg", "--out", "nope/../lnk/api"]);
    assert_ne!(r.code, 0);
    assert!(r.all().contains("E_TREE_SYMLINK"), "{}", r.all());
    assert_eq!(std::fs::read_dir(t.path("outside")).unwrap().count(), 0);
}

// ---------------------------------------------------------------------------
// 7. Laws across modules

#[test]
fn trait_laws_name_a_third_module_by_path() {
    let t = Temp::new("lawpath");
    t.file("cc.ker", "pub effect Ask { ask() -> Int }\n");
    t.file(
        "aa.ker",
        "use cc\npub total fn get() -> Int ! {cc::Ask} { cc::ask() }\npub fn run(k: () -> Int ! {cc::Ask, Div}) -> Int ! Div { handle k() { cc::ask() => resume(7) } }\npub trait Rule[a] {\n  fn pick(x: a) -> a\n  law annot(x: a) {\n    let f: () -> Int ! {cc::Ask, Div} = get\n    run(f) == 7\n  }\n}\n",
    );
    // The client never imports `cc`.
    let p = t.file("main.ker", "use aa\nimpl aa::Rule[Int] { fn pick(x: Int) -> Int = x }\nfn main() -> Unit ! Console { println(\"ok\") }\n");
    let r = ker(&t, "", &["test", "--no-cache", p.to_str().unwrap()]);
    assert_eq!(r.code, 0, "{}", r.all());
    assert!(r.all().contains("ok    law aa::Rule[Int]::annot ("), "{}", r.all());
    runs_both(&t, "main.ker", "ok\n");
}
