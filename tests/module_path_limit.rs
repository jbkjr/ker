//! Module path byte-length limit across loading, packages, `.kiface` decoding and resolution.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use ker::driver::{self, ModuleSource};
use ker::pkg::kiface::{check_package_mode, extract_kiface_from_source, package_loader, BuildCoordinator, CheckMode, Kiface};
use ker::pkg::lock::{resolve_workspace, ResolveOptions};
use ker::span::Span;

const LIMIT: usize = 255;
const OVER_MSG_256: &str = "This module path is 256 bytes long. A module's path can be at most 255 bytes.";
const PKG_MANIFEST: &str = "[package]\nname = \"pkg\"\nversion = \"0.1.0\"\nedition = \"2026\"\n";

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("ker-modpath-limit-{}-{}-{}", tag, std::process::id(), n));
        std::fs::create_dir_all(&dir).unwrap();
        TempDir(dir.canonicalize().unwrap())
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn write_file(root: &Path, rel: &str, text: &str) {
    let p = root.join(rel);
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, text).unwrap();
}

/// Build module path segments (each <= 64 bytes) whose `::`-joined byte length is `total`.
fn make_path(prefix: &[&str], total: usize) -> Vec<String> {
    let mut segs: Vec<String> = prefix.iter().map(|s| (*s).to_string()).collect();
    let mut cur: usize = segs.iter().map(String::len).sum::<usize>() + 2 * segs.len().saturating_sub(1);
    let mut idx = 0usize;
    loop {
        let sep = if segs.is_empty() { 0 } else { 2 };
        let rem = total - cur - sep;
        if rem <= 45 {
            assert!(rem >= 1);
            let tag = format!("m{idx}");
            let seg = if rem <= tag.len() { "m".repeat(rem) } else { format!("{tag}{}", "a".repeat(rem - tag.len())) };
            segs.push(seg);
            break;
        }
        let seg = format!("s{idx:02}{}", "a".repeat(27));
        segs.push(seg);
        cur += sep + 30;
        idx += 1;
    }
    assert_eq!(segs.join("::").len(), total);
    assert!(segs.iter().all(|s| !s.is_empty() && s.len() <= 64));
    segs
}

#[test]
fn memory_loader_use_module_path_limit() {
    let ok_path = make_path(&[], LIMIT);
    let ok_file = format!("{}.ker", ok_path.join("/"));
    let ok_last = ok_path.last().unwrap();
    let ok_entry = format!("use {}\nfn f() -> Int {{ {ok_last}::v() }}\n", ok_path.join("::"));
    let ok_loader = driver::memory_loader(vec![(ok_file, "pub fn v() -> Int { 1 }\n".into())]);
    let ok_front = driver::load("entry.ker", &ok_entry, &ok_loader);
    assert!(ok_front.modules.iter().any(|m| m.path == ok_path));
    let ok = driver::check(ok_front);
    assert!(ok.ok(), "{}", ok.render());

    let bad_path = make_path(&[], LIMIT + 1);
    let bad_file = format!("{}.ker", bad_path.join("/"));
    let bad_last = bad_path.last().unwrap();
    let bad_entry = format!("use {}\nfn f() -> Int {{ {bad_last}::v() }}\n", bad_path.join("::"));
    let asked: RefCell<Vec<Vec<String>>> = RefCell::new(Vec::new());
    let inner = driver::memory_loader(vec![(bad_file, "pub fn v() -> Int { 1 }\n".into())]);
    let bad_loader = |p: &[String]| {
        asked.borrow_mut().push(p.to_vec());
        inner(p)
    };
    let bad_front = driver::load("entry.ker", &bad_entry, &bad_loader);
    assert!(!asked.borrow().iter().any(|p| p == &bad_path), "loader must not be asked for 256-byte path");
    assert!(!bad_front.modules.iter().any(|m| m.path == bad_path));
    let bad = driver::check(bad_front);
    assert!(!bad.ok());
    let d = bad.errors().find(|d| d.code == "E_UNKNOWN_MODULE").expect("expected E_UNKNOWN_MODULE");
    assert_eq!(d.message, OVER_MSG_256);
    assert_eq!(d.span, Span::new(0, 4 + LIMIT + 1));
}

#[test]
fn memory_loader_use_items_module_path_limit() {
    let ok_path = make_path(&[], LIMIT);
    let ok_file = format!("{}.ker", ok_path.join("/"));
    let ok_entry = format!("use {}::{{v}}\nfn f() -> Int {{ v() }}\n", ok_path.join("::"));
    let ok_loader = driver::memory_loader(vec![(ok_file, "pub fn v() -> Int { 1 }\n".into())]);
    let ok_front = driver::load("entry.ker", &ok_entry, &ok_loader);
    assert!(ok_front.modules.iter().any(|m| m.path == ok_path));
    let ok = driver::check(ok_front);
    assert!(ok.ok(), "{}", ok.render());

    let bad_path = make_path(&[], LIMIT + 1);
    let bad_file = format!("{}.ker", bad_path.join("/"));
    let bad_entry = format!("use {}::{{v}}\nfn f() -> Int {{ v() }}\n", bad_path.join("::"));
    let asked: RefCell<Vec<Vec<String>>> = RefCell::new(Vec::new());
    let inner = driver::memory_loader(vec![(bad_file, "pub fn v() -> Int { 1 }\n".into())]);
    let bad_loader = |p: &[String]| {
        asked.borrow_mut().push(p.to_vec());
        inner(p)
    };
    let bad_front = driver::load("entry.ker", &bad_entry, &bad_loader);
    assert!(!asked.borrow().iter().any(|p| p == &bad_path));
    assert!(!bad_front.modules.iter().any(|m| m.path == bad_path));
    let bad = driver::check(bad_front);
    assert!(!bad.ok());
    let d = bad.errors().find(|d| d.code == "E_UNKNOWN_MODULE").expect("expected E_UNKNOWN_MODULE");
    assert_eq!(d.message, OVER_MSG_256);
    assert_eq!(d.span, Span::new(0, 4 + LIMIT + 1 + 5));
}

#[test]
fn memory_loader_nested_module_use_path_limit() {
    let ok_path = make_path(&[], LIMIT);
    let ok_file = format!("{}.ker", ok_path.join("/"));
    let ok_last = ok_path.last().unwrap();
    let ok_mid = format!("use {}\npub fn g() -> Int {{ {ok_last}::v() }}\n", ok_path.join("::"));
    let ok_loader = driver::memory_loader(vec![("mid.ker".into(), ok_mid), (ok_file, "pub fn v() -> Int { 1 }\n".into())]);
    let ok_front = driver::load("entry.ker", "use mid\nfn f() -> Int { mid::g() }\n", &ok_loader);
    assert!(ok_front.modules.iter().any(|m| m.path == ok_path));
    let ok = driver::check(ok_front);
    assert!(ok.ok(), "{}", ok.render());

    let bad_path = make_path(&[], LIMIT + 1);
    let bad_file = format!("{}.ker", bad_path.join("/"));
    let bad_last = bad_path.last().unwrap();
    let bad_mid = format!("use {}\npub fn g() -> Int {{ {bad_last}::v() }}\n", bad_path.join("::"));
    let asked: RefCell<Vec<Vec<String>>> = RefCell::new(Vec::new());
    let inner = driver::memory_loader(vec![("mid.ker".into(), bad_mid), (bad_file, "pub fn v() -> Int { 1 }\n".into())]);
    let bad_loader = |p: &[String]| {
        asked.borrow_mut().push(p.to_vec());
        inner(p)
    };
    let bad_front = driver::load("entry.ker", "use mid\nfn f() -> Int { mid::g() }\n", &bad_loader);
    assert!(!asked.borrow().iter().any(|p| p == &bad_path));
    assert!(!bad_front.modules.iter().any(|m| m.path == bad_path));
    let bad = driver::check(bad_front);
    assert!(!bad.ok());
    let d = bad.errors().find(|d| d.code == "E_UNKNOWN_MODULE").expect("expected E_UNKNOWN_MODULE");
    assert_eq!(d.message, OVER_MSG_256);
    assert_eq!(d.span, Span::new(0, 4 + LIMIT + 1));
}

#[test]
fn memory_loader_qualified_path_limit() {
    let ok_parent = make_path(&[], LIMIT - 6);
    let mut ok_child = ok_parent.clone();
    ok_child.push("sub1".into());
    assert_eq!(ok_child.join("::").len(), LIMIT);
    let ok_parent_last = ok_parent.last().unwrap();
    let ok_entry = format!("use {}\nfn f() -> Int {{ {ok_parent_last}::sub1::v() }}\n", ok_parent.join("::"));
    let ok_loader = driver::memory_loader(vec![
        (format!("{}.ker", ok_parent.join("/")), "pub fn p() -> Int { 1 }\n".into()),
        (format!("{}.ker", ok_child.join("/")), "pub fn v() -> Int { 2 }\n".into()),
    ]);
    let ok_front = driver::load("entry.ker", &ok_entry, &ok_loader);
    assert!(ok_front.modules.iter().any(|m| m.path == ok_child));
    let ok = driver::check(ok_front);
    assert!(ok.ok(), "{}", ok.render());

    let bad_parent = make_path(&[], LIMIT - 5);
    let mut bad_child = bad_parent.clone();
    bad_child.push("sub1".into());
    assert_eq!(bad_child.join("::").len(), LIMIT + 1);
    let bad_parent_last = bad_parent.last().unwrap();
    let bad_entry = format!("use {}\nfn f() -> Int {{ {bad_parent_last}::sub1::v() }}\n", bad_parent.join("::"));
    let asked: RefCell<Vec<Vec<String>>> = RefCell::new(Vec::new());
    let inner = driver::memory_loader(vec![
        (format!("{}.ker", bad_parent.join("/")), "pub fn p() -> Int { 1 }\n".into()),
        (format!("{}.ker", bad_child.join("/")), "pub fn v() -> Int { 2 }\n".into()),
    ]);
    let bad_loader = |p: &[String]| {
        asked.borrow_mut().push(p.to_vec());
        inner(p)
    };
    let bad_front = driver::load("entry.ker", &bad_entry, &bad_loader);
    assert!(!asked.borrow().iter().any(|p| p == &bad_child));
    assert!(!bad_front.modules.iter().any(|m| m.path == bad_child));
    let bad = driver::check(bad_front);
    assert!(!bad.ok());
}

#[test]
fn load_entry_companion_module_path_limit() {
    let ok_path = make_path(&[], LIMIT);
    let bad_path = make_path(&[], LIMIT + 1);
    let asked: RefCell<Vec<Vec<String>>> = RefCell::new(Vec::new());
    let inner = driver::memory_loader(vec![
        (format!("{}.ker", ok_path.join("/")), "pub fn v() -> Int { 1 }\n".into()),
        (format!("{}.ker", bad_path.join("/")), "pub fn w() -> Int { 2 }\n".into()),
    ]);
    let loader = |p: &[String]| {
        asked.borrow_mut().push(p.to_vec());
        inner(p)
    };
    let mut entry = ModuleSource::file("entry.ker", "fn f() -> Int { 1 }\n");
    entry.companions = vec![ok_path.clone(), bad_path.clone()];
    let front = driver::load_entry(entry, &loader);
    assert!(front.modules.iter().any(|m| m.path == ok_path));
    assert!(!front.modules.iter().any(|m| m.path == bad_path));
    assert!(!asked.borrow().iter().any(|p| p == &bad_path));
}

#[test]
fn use_over_limit_naming_item_of_module_within_limit_resolves() {
    let mod_path = make_path(&[], LIMIT - 5); // 250 bytes
    let mut full_path = mod_path.clone();
    full_path.push("item".into());
    assert_eq!(full_path.join("::").len(), LIMIT + 1); // 256 bytes

    let asked: RefCell<Vec<Vec<String>>> = RefCell::new(Vec::new());
    let inner = driver::memory_loader(vec![
        (format!("{}.ker", mod_path.join("/")), "pub fn item() -> Int { 1 }\n".into()),
        (format!("{}.ker", full_path.join("/")), "pub fn other() -> Int { 2 }\n".into()),
    ]);
    let loader = |p: &[String]| {
        asked.borrow_mut().push(p.to_vec());
        inner(p)
    };
    let entry = format!("use {}::item\nfn f() -> Int {{ item() }}\n", mod_path.join("::"));
    let front = driver::load("entry.ker", &entry, &loader);
    assert!(!asked.borrow().iter().any(|p| p == &full_path), "loader must not be asked for 256-byte path");
    assert!(front.modules.iter().any(|m| m.path == mod_path));
    assert!(!front.modules.iter().any(|m| m.path == full_path));
    let checked = driver::check(front);
    assert!(checked.ok(), "{}", checked.render());
}

#[test]
fn load_path_tree_module_path_limit() {
    let ok_dir = TempDir::new("ok");
    let ok_path = make_path(&[], LIMIT);
    let ok_last = ok_path.last().unwrap();
    write_file(ok_dir.path(), &format!("{}.ker", ok_path.join("/")), "pub fn v() -> Int { 1 }\n");
    write_file(ok_dir.path(), "entry.ker", &format!("use {}\nfn f() -> Int {{ {ok_last}::v() }}\n", ok_path.join("::")));
    let ok_front = driver::load_path(&ok_dir.path().join("entry.ker")).unwrap();
    assert!(ok_front.modules.iter().any(|m| m.path == ok_path));
    let ok = driver::check(ok_front);
    assert!(ok.ok(), "{}", ok.render());

    let bad_dir = TempDir::new("bad");
    let bad_path = make_path(&[], LIMIT + 1);
    let bad_last = bad_path.last().unwrap();
    write_file(bad_dir.path(), &format!("{}.ker", bad_path.join("/")), "pub fn v() -> Int { 1 }\n");
    write_file(bad_dir.path(), "entry.ker", &format!("use {}\nfn f() -> Int {{ {bad_last}::v() }}\n", bad_path.join("::")));
    let bad_front = driver::load_path(&bad_dir.path().join("entry.ker")).unwrap();
    assert!(!bad_front.modules.iter().any(|m| m.path == bad_path));
    let bad = driver::check(bad_front);
    assert!(!bad.ok());
    let d = bad.errors().find(|d| d.code == "E_UNKNOWN_MODULE").expect("expected E_UNKNOWN_MODULE");
    assert_eq!(d.message, OVER_MSG_256);
    assert_eq!(d.span, Span::new(0, 4 + LIMIT + 1));
}

#[test]
fn package_src_module_path_limit() {
    // 255-byte module under src/ is included in the package, loaded, and usable.
    let ok_dir = TempDir::new("pkg-src-ok");
    let ok_path = make_path(&["pkg"], LIMIT);
    let ok_sub = format!("src/{}.ker", ok_path[1..].join("/"));
    let ok_last = ok_path.last().unwrap();
    write_file(ok_dir.path(), "ker.toml", PKG_MANIFEST);
    write_file(ok_dir.path(), "src/lib.ker", &format!("use {}\npub fn g() -> Int {{ {ok_last}::v() }}\n", ok_path.join("::")));
    write_file(ok_dir.path(), &ok_sub, "pub fn v() -> Int { 1 }\n");
    let mut coord = BuildCoordinator::new(&ok_dir.path().join("target"));
    let (_, ok_c, ok_scope) = coord.check_root(ok_dir.path()).unwrap();
    assert!(ok_c.ok(), "{}", ok_c.render());
    assert!(ok_scope.modules.iter().any(|&mi| ok_c.resolved.modules[mi].path == ok_path));
    let ok_graph = resolve_workspace(ok_dir.path(), &ResolveOptions::default()).unwrap();
    let ok_loader = package_loader(&ok_graph.packages["pkg"], &BTreeMap::new()).unwrap();
    assert!(ok_loader(&ok_path).is_some());

    // 256-byte module under src/ is skipped by package_modules; package checks without it.
    let bad_dir = TempDir::new("pkg-src-bad");
    let bad_path = make_path(&["pkg"], LIMIT + 1);
    let bad_sub = format!("src/{}.ker", bad_path[1..].join("/"));
    write_file(bad_dir.path(), "ker.toml", PKG_MANIFEST);
    write_file(bad_dir.path(), "src/lib.ker", "pub fn ok() -> Int { 1 }\n");
    write_file(bad_dir.path(), &bad_sub, "pub fn bad() -> Int { \"not_an_int\" }\n");
    let mut coord = BuildCoordinator::new(&bad_dir.path().join("target"));
    let (_, bad_c, bad_scope) = coord.check_root(bad_dir.path()).unwrap();
    assert!(bad_c.ok(), "{}", bad_c.render());
    assert!(!bad_c.resolved.modules.iter().any(|m| m.path == bad_path));
    assert!(!bad_scope.modules.iter().any(|&mi| bad_c.resolved.modules[mi].path == bad_path));
    let bad_graph = resolve_workspace(bad_dir.path(), &ResolveOptions::default()).unwrap();
    let bad_loader = package_loader(&bad_graph.packages["pkg"], &BTreeMap::new()).unwrap();
    assert!(bad_loader(&bad_path).is_none());

    // A package whose only src/ file is 256 bytes has no package modules (E_BUILD_NO_SOURCES);
    // at 255 bytes it checks cleanly.
    let only_ok = TempDir::new("pkg-only-ok");
    write_file(only_ok.path(), "ker.toml", PKG_MANIFEST);
    write_file(only_ok.path(), &ok_sub, "pub fn v() -> Int { 1 }\n");
    let g_ok = resolve_workspace(only_ok.path(), &ResolveOptions::default()).unwrap();
    let (c_only_ok, _) = check_package_mode(&g_ok.packages["pkg"], &BTreeMap::new(), false, CheckMode::default()).unwrap();
    assert!(c_only_ok.ok(), "{}", c_only_ok.render());

    let only_bad = TempDir::new("pkg-only-bad");
    write_file(only_bad.path(), "ker.toml", PKG_MANIFEST);
    write_file(only_bad.path(), &bad_sub, "pub fn v() -> Int { 1 }\n");
    let g_bad = resolve_workspace(only_bad.path(), &ResolveOptions::default()).unwrap();
    let err = check_package_mode(&g_bad.packages["pkg"], &BTreeMap::new(), false, CheckMode::default())
        .err()
        .expect("package with only a 256-byte src module must fail with E_BUILD_NO_SOURCES");
    assert_eq!(err.code, "E_BUILD_NO_SOURCES");

    // A use of the 256-byte module in src/lib.ker gets E_UNKNOWN_MODULE.
    let use_bad = TempDir::new("pkg-src-use-bad");
    let bad_last = bad_path.last().unwrap();
    write_file(use_bad.path(), "ker.toml", PKG_MANIFEST);
    write_file(use_bad.path(), "src/lib.ker", &format!("use {}\npub fn g() -> Int {{ {bad_last}::v() }}\n", bad_path.join("::")));
    write_file(use_bad.path(), &bad_sub, "pub fn v() -> Int { 1 }\n");
    let mut coord = BuildCoordinator::new(&use_bad.path().join("target"));
    let (_, use_c, _) = coord.check_root(use_bad.path()).unwrap();
    assert!(!use_c.ok());
    let d = use_c.errors().find(|d| d.code == "E_UNKNOWN_MODULE").expect("expected E_UNKNOWN_MODULE");
    assert_eq!(d.message, OVER_MSG_256);
    assert_eq!(d.span, Span::new(0, 4 + LIMIT + 1));
}

#[test]
fn package_tests_module_path_limit() {
    let mode = CheckMode { include_tests: true, ..Default::default() };

    // 255-byte test file under tests/ is loaded when include_tests is true.
    let ok_dir = TempDir::new("pkg-tests-ok");
    let ok_path = make_path(&["pkg", "tests"], LIMIT);
    let ok_rel = format!("tests/{}.ker", ok_path[2..].join("/"));
    write_file(ok_dir.path(), "ker.toml", PKG_MANIFEST);
    write_file(ok_dir.path(), "src/lib.ker", "pub fn ok() -> Int { 1 }\n");
    write_file(ok_dir.path(), &ok_rel, "test \"t\" { assert(1 == 1) }\n");
    let g_ok = resolve_workspace(ok_dir.path(), &ResolveOptions::default()).unwrap();
    let (ok_c, _) = check_package_mode(&g_ok.packages["pkg"], &BTreeMap::new(), false, mode).unwrap();
    assert!(ok_c.ok(), "{}", ok_c.render());
    assert!(ok_c.resolved.modules.iter().any(|m| m.path == ok_path));

    // 256-byte test file under tests/ is skipped when include_tests is true.
    let bad_dir = TempDir::new("pkg-tests-bad");
    let bad_path = make_path(&["pkg", "tests"], LIMIT + 1);
    let bad_rel = format!("tests/{}.ker", bad_path[2..].join("/"));
    write_file(bad_dir.path(), "ker.toml", PKG_MANIFEST);
    write_file(bad_dir.path(), "src/lib.ker", "pub fn ok() -> Int { 1 }\n");
    write_file(bad_dir.path(), &bad_rel, "pub fn bad() -> Int { \"not_an_int\" }\n");
    let g_bad = resolve_workspace(bad_dir.path(), &ResolveOptions::default()).unwrap();
    let (bad_c, _) = check_package_mode(&g_bad.packages["pkg"], &BTreeMap::new(), false, mode).unwrap();
    assert!(bad_c.ok(), "{}", bad_c.render());
    assert!(!bad_c.resolved.modules.iter().any(|m| m.path == bad_path));

    // Conflicting src/tests/... and tests/... at 255 bytes report E_BUILD_MODULE_CONFLICT;
    // at 256 bytes both are skipped and no conflict is reported.
    let conflict_ok = TempDir::new("pkg-conflict-ok");
    write_file(conflict_ok.path(), "ker.toml", PKG_MANIFEST);
    write_file(conflict_ok.path(), "src/lib.ker", "pub fn ok() -> Int { 1 }\n");
    write_file(conflict_ok.path(), &format!("src/{ok_rel}"), "pub fn a() -> Int { 1 }\n");
    write_file(conflict_ok.path(), &ok_rel, "pub fn b() -> Int { 2 }\n");
    let g_cok = resolve_workspace(conflict_ok.path(), &ResolveOptions::default()).unwrap();
    let err = check_package_mode(&g_cok.packages["pkg"], &BTreeMap::new(), false, mode)
        .err()
        .expect("conflicting 255-byte modules must fail with E_BUILD_MODULE_CONFLICT");
    assert_eq!(err.code, "E_BUILD_MODULE_CONFLICT");

    let conflict_bad = TempDir::new("pkg-conflict-bad");
    write_file(conflict_bad.path(), "ker.toml", PKG_MANIFEST);
    write_file(conflict_bad.path(), "src/lib.ker", "pub fn ok() -> Int { 1 }\n");
    write_file(conflict_bad.path(), &format!("src/{bad_rel}"), "pub fn a() -> Int { 1 }\n");
    write_file(conflict_bad.path(), &bad_rel, "pub fn b() -> Int { 2 }\n");
    let g_cbad = resolve_workspace(conflict_bad.path(), &ResolveOptions::default()).unwrap();
    let (c_cbad, _) = check_package_mode(&g_cbad.packages["pkg"], &BTreeMap::new(), false, mode).unwrap();
    assert!(c_cbad.ok(), "{}", c_cbad.render());
}

#[test]
fn kiface_decode_template_module_path_limit() {
    let base = extract_kiface_from_source("lib", "lib", "pub fn f() -> Int { 1 }\n").unwrap();

    // Template module of exactly 255 bytes (all segments <= 64 bytes) decodes.
    let mut ok = base.clone();
    ok.templates[0].module = make_path(&["lib"], LIMIT).join("::");
    assert!(Kiface::decode(&ok.encode()).is_ok());

    // Template module of 256 bytes (all segments <= 64 bytes) is E_KIFACE_CORRUPT.
    let mut bad = base.clone();
    bad.templates[0].module = make_path(&["lib"], LIMIT + 1).join("::");
    let err = Kiface::decode(&bad.encode()).expect_err("256-byte template module path must fail");
    assert_eq!(err.code, "E_KIFACE_CORRUPT");

    // SymbolId.module longer than 255 bytes still decodes.
    let mut sym = base.clone();
    let long_sym_mod = make_path(&["lib"], LIMIT + 5).join("::");
    sym.exports[0].id.module = long_sym_mod.clone();
    sym.abi_iface_hash = sym.compute_abi_hash();
    let decoded = Kiface::decode(&sym.encode()).expect("SymbolId.module over 255 bytes must decode");
    assert_eq!(decoded.exports[0].id.module, long_sym_mod);
}

#[test]
fn use_missing_item_under_existing_parent_over_limit() {
    let a = "a".repeat(124);
    let b = "b".repeat(124);
    let parent_file = format!("{a}/{b}.ker");
    let child_file = format!("{a}/{b}/item.ker");
    let over_path = vec![a.clone(), b.clone(), "item".into()];
    assert_eq!(over_path.join("::").len(), LIMIT + 1);
    let over_entry = format!("use {}\n", over_path.join("::"));
    let over_span = Span::new(0, 4 + LIMIT + 1);

    // Without A/B/item.ker: one E_UNKNOWN_MODULE with the limit message; loader never asked for 256-byte path.
    let asked_without: RefCell<Vec<Vec<String>>> = RefCell::new(Vec::new());
    let inner_without = driver::memory_loader(vec![(parent_file.clone(), "pub fn other() -> Int { 1 }\n".into())]);
    let loader_without = |p: &[String]| {
        asked_without.borrow_mut().push(p.to_vec());
        inner_without(p)
    };
    let c_without = driver::check(driver::load("entry.ker", &over_entry, &loader_without));
    assert!(!asked_without.borrow().iter().any(|p| p == &over_path));
    assert_eq!(c_without.diagnostics.len(), 1, "{}", c_without.render());
    let d = &c_without.diagnostics[0];
    assert_eq!(d.code, "E_UNKNOWN_MODULE");
    assert_eq!(d.message, OVER_MSG_256);
    assert_eq!(d.span, over_span);

    // With A/B/item.ker present: same single E_UNKNOWN_MODULE; loader never asked for 256-byte path.
    let asked_with: RefCell<Vec<Vec<String>>> = RefCell::new(Vec::new());
    let inner_with = driver::memory_loader(vec![
        (parent_file.clone(), "pub fn other() -> Int { 1 }\n".into()),
        (child_file, "pub fn v() -> Int { 2 }\n".into()),
    ]);
    let loader_with = |p: &[String]| {
        asked_with.borrow_mut().push(p.to_vec());
        inner_with(p)
    };
    let c_with = driver::check(driver::load("entry.ker", &over_entry, &loader_with));
    assert!(!asked_with.borrow().iter().any(|p| p == &over_path));
    assert_eq!(c_with.diagnostics.len(), 1, "{}", c_with.render());
    let d = &c_with.diagnostics[0];
    assert_eq!(d.code, "E_UNKNOWN_MODULE");
    assert_eq!(d.message, OVER_MSG_256);
    assert_eq!(d.span, over_span);

    // At 255 bytes (A::B::ite, missing item, no module): E_UNKNOWN_IMPORT naming `ite`.
    let at_limit_path = [a.as_str(), b.as_str(), "ite"];
    assert_eq!(at_limit_path.join("::").len(), LIMIT);
    let at_limit_entry = format!("use {}\n", at_limit_path.join("::"));
    let loader_ok = driver::memory_loader(vec![(parent_file, "pub fn other() -> Int { 1 }\n".into())]);
    let c_ok = driver::check(driver::load("entry.ker", &at_limit_entry, &loader_ok));
    assert_eq!(c_ok.diagnostics.len(), 1, "{}", c_ok.render());
    let d = &c_ok.diagnostics[0];
    assert_eq!(d.code, "E_UNKNOWN_IMPORT");
    assert!(d.message.contains("has no public item named `ite`"), "{}", d.message);
    assert_eq!(d.span, Span::new(0, 4 + LIMIT));
}

#[test]
fn use_pkg_private_and_missing_item_over_limit() {
    let ws = TempDir::new("pkg-priv-over");
    let dep_dir = ws.path().join("dep");
    let dep_mod = make_path(&["dep"], LIMIT - 3); // 252 bytes
    let dep_sub = format!("src/{}.ker", dep_mod[1..].join("/"));
    let dep_joined = dep_mod.join("::");
    write_file(&dep_dir, "ker.toml", "[package]\nname = \"dep\"\nversion = \"0.1.0\"\nedition = \"2026\"\n");
    write_file(&dep_dir, &dep_sub, "pub(pkg) fn secret() -> Int { 1 }\npub fn ok() -> Int { 2 }\n");

    let app_manifest = "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\ndep = { path = \"../dep\" }\n";

    // Public item at 256-byte use path resolves.
    let app_ok = ws.path().join("app_ok");
    write_file(&app_ok, "ker.toml", app_manifest);
    write_file(&app_ok, "src/lib.ker", &format!("use {dep_joined}::ok\npub fn f() -> Int {{ ok() }}\n"));
    let mut coord = BuildCoordinator::new(&ws.path().join("target_ok"));
    let (_, c_ok, _) = coord.check_root(&app_ok).unwrap();
    assert!(c_ok.ok(), "{}", c_ok.render());

    // pub(pkg) item at 260-byte use path keeps E_UNKNOWN_IMPORT with pkg_private text.
    let app_priv = ws.path().join("app_priv");
    let priv_use = format!("{dep_joined}::secret");
    assert_eq!(priv_use.len(), 260);
    write_file(&app_priv, "ker.toml", app_manifest);
    write_file(&app_priv, "src/lib.ker", &format!("use {priv_use}\n"));
    let mut coord = BuildCoordinator::new(&ws.path().join("target_priv"));
    let (_, c_priv, _) = coord.check_root(&app_priv).unwrap();
    assert_eq!(c_priv.diagnostics.len(), 1, "{}", c_priv.render());
    let d = &c_priv.diagnostics[0];
    assert_eq!(d.code, "E_UNKNOWN_IMPORT");
    assert!(d.message.contains("pub(pkg)"), "{}", d.message);
    assert!(d.message.contains("secret"), "{}", d.message);
    assert_eq!(d.span, Span::new(0, 4 + priv_use.len()));

    // Missing item at 261-byte use path reports E_UNKNOWN_MODULE with the byte-length message.
    let app_miss = ws.path().join("app_miss");
    let miss_use = format!("{dep_joined}::missing");
    assert_eq!(miss_use.len(), 261);
    write_file(&app_miss, "ker.toml", app_manifest);
    write_file(&app_miss, "src/lib.ker", &format!("use {miss_use}\n"));
    let mut coord = BuildCoordinator::new(&ws.path().join("target_miss"));
    let (_, c_miss, _) = coord.check_root(&app_miss).unwrap();
    assert_eq!(c_miss.diagnostics.len(), 1, "{}", c_miss.render());
    let d = &c_miss.diagnostics[0];
    assert_eq!(d.code, "E_UNKNOWN_MODULE");
    assert_eq!(d.message, "This module path is 261 bytes long. A module's path can be at most 255 bytes.");
    assert_eq!(d.span, Span::new(0, 4 + miss_use.len()));
}

#[test]
fn use_missing_module_within_limit_keeps_not_found_message() {
    let p255 = make_path(&[], LIMIT);
    let joined = p255.join("::");
    let slashed = p255.join("/");
    let c255 = driver::check(driver::load("entry.ker", &format!("use {joined}\n"), &driver::no_loader));
    assert_eq!(c255.diagnostics.len(), 1, "{}", c255.render());
    let d = &c255.diagnostics[0];
    assert_eq!(d.code, "E_UNKNOWN_MODULE");
    assert_eq!(d.message, format!("I can't find the module `{joined}` (looked for `{slashed}.ker`)."));
    assert!(!d.message.contains("bytes long"));
    assert_eq!(d.span, Span::new(0, 4 + LIMIT));

    let c_short = driver::check(driver::load("entry.ker", "use a::b::c\n", &driver::no_loader));
    assert_eq!(c_short.diagnostics.len(), 1, "{}", c_short.render());
    let d = &c_short.diagnostics[0];
    assert_eq!(d.code, "E_UNKNOWN_MODULE");
    assert_eq!(d.message, "I can't find the module `a::b::c` (looked for `a/b/c.ker`).");
    assert!(!d.message.contains("bytes long"));
    assert_eq!(d.span, Span::new(0, 11));
}

#[test]
fn kiface_template_module_path_limit_counts_utf8_bytes() {
    let base = extract_kiface_from_source("lib", "lib", "pub fn f() -> Int { 1 }\n").unwrap();

    // Three parts of 43 two-byte UTF-8 chars (`é`): 262 bytes, 133 chars, each part 86 bytes (<= 255).
    let part43 = "é".repeat(43);
    let over_utf8 = format!("{part43}::{part43}::{part43}");
    assert_eq!(over_utf8.len(), 262);
    assert_eq!(over_utf8.chars().count(), 133);
    let mut bad = base.clone();
    bad.templates[0].module = over_utf8;
    let err = Kiface::decode(&bad.encode()).expect_err("262-byte UTF-8 template module path must fail");
    assert_eq!(err.code, "E_KIFACE_CORRUPT");
    assert!(err.message.contains("module path"), "{}", err.message);
    assert!(!err.message.contains("name segment"), "{}", err.message);

    // Same three-part shape at exactly 255 bytes (84 + 2 + 84 + 2 + 83 = 255 bytes, 130 chars) decodes.
    let part42 = "é".repeat(42);
    let part41a = format!("{}a", "é".repeat(41));
    let at_utf8 = format!("{part42}::{part42}::{part41a}");
    assert_eq!(at_utf8.len(), LIMIT);
    let mut ok = base;
    ok.templates[0].module = at_utf8;
    assert!(Kiface::decode(&ok.encode()).is_ok());
}

#[test]
fn use_missing_item_under_module_with_pkg_private_reexport_prefix() {
    let ws = TempDir::new("pkg-priv-prefix");
    let dep_dir = ws.path().join("dep");
    write_file(&dep_dir, "ker.toml", "[package]\nname = \"dep\"\nversion = \"0.1.0\"\nedition = \"2026\"\n");
    write_file(&dep_dir, "src/lib.ker", "pub(pkg) use dep::a\n");
    write_file(&dep_dir, "src/a.ker", "pub fn other() -> Int { 1 }\n");

    let app_manifest = "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\ndep = { path = \"../dep\" }\n";

    // At 256 bytes: dep::a::(248 x's) -> E_UNKNOWN_MODULE with the byte-length message.
    let x248 = "x".repeat(248);
    let path_256 = format!("dep::a::{x248}");
    assert_eq!(path_256.len(), LIMIT + 1);
    let app_256 = ws.path().join("app256");
    write_file(&app_256, "ker.toml", app_manifest);
    write_file(&app_256, "src/lib.ker", &format!("use dep\nuse {path_256}\n"));
    let mut coord = BuildCoordinator::new(&ws.path().join("target_256"));
    let (_, c256, _) = coord.check_root(&app_256).unwrap();
    assert_eq!(c256.diagnostics.len(), 1, "{}", c256.render());
    let d = &c256.diagnostics[0];
    assert_eq!(d.code, "E_UNKNOWN_MODULE");
    assert_eq!(d.message, OVER_MSG_256);
    assert_eq!(d.span, Span::new(8, 8 + 4 + path_256.len()));

    // At 255 bytes: dep::a::(247 x's) -> E_UNKNOWN_IMPORT naming the missing item.
    let x247 = "x".repeat(247);
    let path_255 = format!("dep::a::{x247}");
    assert_eq!(path_255.len(), LIMIT);
    let app_255 = ws.path().join("app255");
    write_file(&app_255, "ker.toml", app_manifest);
    write_file(&app_255, "src/lib.ker", &format!("use dep\nuse {path_255}\n"));
    let mut coord = BuildCoordinator::new(&ws.path().join("target_255"));
    let (_, c255, _) = coord.check_root(&app_255).unwrap();
    assert_eq!(c255.diagnostics.len(), 1, "{}", c255.render());
    let d = &c255.diagnostics[0];
    assert_eq!(d.code, "E_UNKNOWN_IMPORT");
    assert!(d.message.contains("has no public item named"), "{}", d.message);
    assert_eq!(d.span, Span::new(8, 8 + 4 + path_255.len()));
}

#[test]
fn use_over_limit_braced_and_deeper_through_pkg_private_step() {
    let ws = TempDir::new("pkg-priv-step");
    let dep_dir = ws.path().join("dep");
    write_file(&dep_dir, "ker.toml", "[package]\nname = \"dep\"\nversion = \"0.1.0\"\nedition = \"2026\"\n");
    write_file(&dep_dir, "src/lib.ker", "pub(pkg) use dep::a\n");
    write_file(&dep_dir, "src/a.ker", "pub fn other() -> Int { 1 }\n");

    let app_manifest = "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\ndep = { path = \"../dep\" }\n";
    let x248 = "x".repeat(248);

    // Braced form: use dep::a::X::{y} -> E_UNKNOWN_MODULE with pkg_private message for `a` in `dep`.
    let app_braced = ws.path().join("app_braced");
    write_file(&app_braced, "ker.toml", app_manifest);
    write_file(&app_braced, "src/lib.ker", &format!("use dep\nuse dep::a::{x248}::{{y}}\n"));
    let mut coord = BuildCoordinator::new(&ws.path().join("target_braced"));
    let (_, c_braced, _) = coord.check_root(&app_braced).unwrap();
    assert_eq!(c_braced.diagnostics.len(), 1, "{}", c_braced.render());
    let d = &c_braced.diagnostics[0];
    assert_eq!(d.code, "E_UNKNOWN_MODULE");
    assert!(d.message.contains("`a` in `dep` is `pub(pkg)`"), "{}", d.message);
    assert!(!d.message.contains("bytes long"), "{}", d.message);

    // Deeper form: use dep::a::X::y -> E_UNKNOWN_MODULE with pkg_private message for `a` in `dep`.
    let app_deeper = ws.path().join("app_deeper");
    write_file(&app_deeper, "ker.toml", app_manifest);
    write_file(&app_deeper, "src/lib.ker", &format!("use dep\nuse dep::a::{x248}::y\n"));
    let mut coord = BuildCoordinator::new(&ws.path().join("target_deeper"));
    let (_, c_deeper, _) = coord.check_root(&app_deeper).unwrap();
    assert_eq!(c_deeper.diagnostics.len(), 1, "{}", c_deeper.render());
    let d = &c_deeper.diagnostics[0];
    assert_eq!(d.code, "E_UNKNOWN_MODULE");
    assert!(d.message.contains("`a` in `dep` is `pub(pkg)`"), "{}", d.message);
    assert!(!d.message.contains("bytes long"), "{}", d.message);
}

#[test]
fn use_braced_missing_item_under_within_limit_module() {
    let mod_path = make_path(&[], LIMIT - 5); // 250 bytes
    let joined = mod_path.join("::");
    assert!(joined.len() + 2 + "missing".len() > LIMIT);
    let prefix = format!("use {joined}::{{ok, ");
    let start = prefix.len();
    let entry = format!("{prefix}missing}}\n");
    let loader = driver::memory_loader(vec![(format!("{}.ker", mod_path.join("/")), "pub fn ok() -> Int { 1 }\n".into())]);
    let c = driver::check(driver::load("entry.ker", &entry, &loader));
    assert_eq!(c.diagnostics.len(), 1, "{}", c.render());
    let d = &c.diagnostics[0];
    assert_eq!(d.code, "E_UNKNOWN_IMPORT");
    assert!(d.message.contains("has no public item named `missing`"), "{}", d.message);
    assert_eq!(d.span, Span::new(start, start + "missing".len()));
}
