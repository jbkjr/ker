use ker::os_fs::*;
use std::fs;
use std::os::unix::fs::symlink;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        loop {
            let p = std::env::temp_dir().join(format!(
                "ker-os-fs-{}-{}",
                std::process::id(),
                COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::create_dir(&p) {
                Ok(()) => return Self(p),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("create fixture: {e}"),
            }
        }
    }

    fn root(&self) -> PathBuf {
        let p = self.0.join("root");
        fs::create_dir_all(&p).unwrap();
        p
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn nested_operations() {
    let f = Fixture::new();
    let root = f.root();
    let w = WriteDir::open(&root).unwrap();
    w.create_dir("one").unwrap();
    w.create_dir("one/two").unwrap();
    w.write_text("one/two/z.txt", "long text").unwrap();
    w.write_text("one/two/z.txt", "short").unwrap();
    w.write_bytes("one/two/a.bin", &[0, 255]).unwrap();
    let r = ReadDir::open(&root).unwrap();
    assert_eq!(r.read_text("one/two/z.txt").unwrap(), "short");
    assert_eq!(r.read_bytes("one/two/a.bin").unwrap(), [0, 255]);
    assert_eq!(r.list_dir(".").unwrap(), ["one"]);
    for _ in 0..3 {
        assert_eq!(r.list_dir("one/two").unwrap(), ["a.bin", "z.txt"]);
    }
    assert!(r.exists("one/two").unwrap());
    assert!(!r.exists("one/missing/leaf").unwrap());
    assert_eq!(
        r.read_bytes("one").unwrap_err().kind,
        OsFsErrorKind::IsDirectory
    );
    assert_eq!(
        w.write_text("one", "x").unwrap_err().kind,
        OsFsErrorKind::IsDirectory
    );
    w.rename("one/two/z.txt", "one/z.txt").unwrap();
    assert!(!r.exists("one/two/z.txt").unwrap());
    assert_eq!(r.read_text("one/z.txt").unwrap(), "short");
    w.remove_file("one/z.txt").unwrap();
    w.remove_file("one/two/a.bin").unwrap();
    w.remove_dir("one/two").unwrap();
    w.remove_dir("one").unwrap();
    assert!(w.list_dir(".").unwrap().is_empty());
}

#[test]
fn invalid_relative_paths() {
    let f = Fixture::new();
    let root = f.root();
    let w = WriteDir::open(&root).unwrap();
    for path in [
        "",
        ".",
        "../",
        "/etc/passwd",
        "a/../../etc/passwd",
        "a\0b",
        "a//b",
        "a/",
        "a/./b",
    ] {
        assert_eq!(
            w.read_bytes(path).unwrap_err().kind,
            OsFsErrorKind::InvalidPath,
            "{path:?}"
        );
        assert_eq!(
            w.write_text(path, "x").unwrap_err().kind,
            OsFsErrorKind::InvalidPath
        );
        assert_eq!(w.exists(path).unwrap_err().kind, OsFsErrorKind::InvalidPath);
        assert_eq!(
            w.create_dir(path).unwrap_err().kind,
            OsFsErrorKind::InvalidPath
        );
        assert_eq!(
            w.remove_file(path).unwrap_err().kind,
            OsFsErrorKind::InvalidPath
        );
        assert_eq!(
            w.remove_dir(path).unwrap_err().kind,
            OsFsErrorKind::InvalidPath
        );
        if path != "." {
            assert_eq!(
                w.list_dir(path).unwrap_err().kind,
                OsFsErrorKind::InvalidPath
            );
        }
    }
    w.write_text("valid", "ok").unwrap();
    assert_eq!(
        w.rename("valid", "../bad").unwrap_err().kind,
        OsFsErrorKind::InvalidPath
    );
    assert_eq!(
        w.rename("../bad", "valid").unwrap_err().kind,
        OsFsErrorKind::InvalidPath
    );
    assert_eq!(w.read_text("valid").unwrap(), "ok");
}

#[test]
fn fixed_symlinks_are_rejected() {
    let f = Fixture::new();
    let root = f.root();
    let w = WriteDir::open(&root).unwrap();
    w.create_dir("dir").unwrap();
    w.write_text("dir/normal", "inside").unwrap();
    let external = f.0.join("external-fixture");
    fs::create_dir(&external).unwrap();
    fs::write(external.join("sentinel"), "unchanged").unwrap();
    symlink(external.join("sentinel"), root.join("dir/leaf")).unwrap();
    symlink(&external, root.join("dir/linked-dir")).unwrap();
    symlink(external.join("missing"), root.join("dir/dangling")).unwrap();
    for path in ["dir/leaf", "dir/linked-dir/sentinel", "dir/dangling"] {
        assert_eq!(
            w.read_text(path).unwrap_err().kind,
            OsFsErrorKind::SymlinkEscape
        );
        assert_eq!(
            w.write_text(path, "replacement").unwrap_err().kind,
            OsFsErrorKind::SymlinkEscape
        );
        assert_eq!(
            w.exists(path).unwrap_err().kind,
            OsFsErrorKind::SymlinkEscape
        );
        assert_eq!(
            w.rename(path, "dir/other").unwrap_err().kind,
            OsFsErrorKind::SymlinkEscape
        );
        assert_eq!(
            w.rename("dir/normal", path).unwrap_err().kind,
            OsFsErrorKind::SymlinkEscape
        );
        assert_eq!(
            w.remove_file(path).unwrap_err().kind,
            OsFsErrorKind::SymlinkEscape
        );
    }
    assert_eq!(
        w.list_dir("dir/linked-dir").unwrap_err().kind,
        OsFsErrorKind::SymlinkEscape
    );
    assert_eq!(
        w.create_dir("dir/linked-dir/new").unwrap_err().kind,
        OsFsErrorKind::SymlinkEscape
    );
    assert_eq!(
        w.remove_dir("dir/linked-dir").unwrap_err().kind,
        OsFsErrorKind::SymlinkEscape
    );
    assert_eq!(
        fs::read_to_string(external.join("sentinel")).unwrap(),
        "unchanged"
    );
    assert_eq!(fs::read_dir(external).unwrap().count(), 1);
    assert_eq!(w.read_text("dir/normal").unwrap(), "inside");
}

#[test]
fn device_validation() {
    assert!(check_same_device(7, 7).is_ok());
    assert_eq!(
        check_same_device(7, 8).unwrap_err().kind,
        OsFsErrorKind::MountCrossing
    );
}

#[test]
fn shared_handle_concurrent_operations() {
    let f = Fixture::new();
    let root = f.root();
    let w = WriteDir::open(&root).unwrap();
    std::thread::scope(|scope| {
        for worker in 0..5 {
            let w = &w;
            scope.spawn(move || {
                let sub = format!("worker-{worker}");
                w.create_dir(&sub).unwrap();
                for n in 0..100 {
                    let a = format!("{sub}/a");
                    let b = format!("{sub}/b");
                    w.write_text(&a, &n.to_string()).unwrap();
                    assert_eq!(w.read_text(&a).unwrap(), n.to_string());
                    w.rename(&a, &b).unwrap();
                    assert_eq!(w.list_dir(&sub).unwrap(), ["b"]);
                    w.remove_file(&b).unwrap();
                }
                w.remove_dir(&sub).unwrap();
            });
        }
    });
    assert!(w.list_dir(".").unwrap().is_empty());
}

#[test]
fn concurrent_symlink_swap_race_never_escapes() {
    let f = Fixture::new();
    let root = f.root();
    let external = f.0.join("outside-race");
    fs::create_dir(&external).unwrap();
    let secret = external.join("secret.txt");
    fs::write(&secret, "TOP-SECRET-OUTSIDE").unwrap();

    let sub_path = root.join("sub");
    let tmp_link = f.0.join("tmp-link");
    let tmp_real = f.0.join("tmp-real");
    fs::create_dir(&sub_path).unwrap();
    fs::write(sub_path.join("inside.txt"), "safe-inside").unwrap();

    let w = WriteDir::open(&root).unwrap();
    let done = std::sync::atomic::AtomicBool::new(false);
    struct StopOnDrop<'a>(&'a std::sync::atomic::AtomicBool);
    impl Drop for StopOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }

    std::thread::scope(|scope| {
        let _stop = StopOnDrop(&done);
        let done_ref = &done;
        let root_ref = &root;
        let ext_ref = &external;
        let tmp_link_ref = &tmp_link;
        let tmp_real_ref = &tmp_real;
        scope.spawn(move || {
            let sub = root_ref.join("sub");
            while !done_ref.load(Ordering::Relaxed) {
                let _ = fs::remove_file(tmp_link_ref);
                if symlink(ext_ref, tmp_link_ref).is_ok() {
                    let _ = fs::rename(&sub, tmp_real_ref);
                    let _ = fs::rename(tmp_link_ref, &sub);
                }
                std::thread::yield_now();
                let _ = fs::remove_file(&sub);
                let _ = fs::rename(tmp_real_ref, &sub);
                std::thread::yield_now();
            }
            let _ = fs::remove_file(&sub);
            let _ = fs::rename(tmp_real_ref, &sub);
            let _ = fs::remove_file(tmp_link_ref);
        });

        for i in 0..500 {
            if let Ok(text) = w.read_text("sub/secret.txt") {
                assert_ne!(text, "TOP-SECRET-OUTSIDE", "escaped and read outside secret!");
            }
            let _ = w.write_text("sub/probe.txt", &format!("inside-{i}"));
            let _ = w.create_dir("sub/inner-dir");
            let _ = w.rename("sub/probe.txt", "sub/renamed.txt");
            let _ = w.remove_file("sub/secret.txt");
            let _ = w.remove_file("sub/renamed.txt");
            let _ = w.remove_dir("sub/inner-dir");
        }
    });

    assert_eq!(fs::read_to_string(&secret).unwrap(), "TOP-SECRET-OUTSIDE");
    let outside_entries: Vec<String> = fs::read_dir(&external)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(outside_entries, vec!["secret.txt".to_string()]);
}
