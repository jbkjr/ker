//! Module path byte-length limit across loading, packages, `.kiface` decoding and resolution.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use ker::driver::{self, ModuleSource};

const LIMIT: usize = 255;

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
    assert!(bad.errors().any(|d| d.code == "E_UNKNOWN_MODULE"), "{}", bad.render());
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
    assert!(bad.errors().any(|d| d.code == "E_UNKNOWN_MODULE"), "{}", bad.render());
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
    assert!(bad.errors().any(|d| d.code == "E_UNKNOWN_MODULE"), "{}", bad.render());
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
    assert!(bad.errors().any(|d| d.code == "E_UNKNOWN_MODULE"), "{}", bad.render());
}
