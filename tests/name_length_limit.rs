//! Name byte-length limit across the lexer, checker, formatter and entry readers.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use ker::cli;
use ker::driver;
use ker::fmt;
use ker::pkg::caps::{parse_trust, TrustRecord};
use ker::pkg::kiface::{extract_kiface_from_source, Kiface};
use ker::span::Span;

const LIMIT: usize = 255;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempFile(PathBuf);

impl TempFile {
    fn new(name: &str, content: &str) -> TempFile {
        let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("ker-name-limit-{}-{}", std::process::id(), n));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(name);
        std::fs::write(&path, content).unwrap();
        TempFile(path)
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        if let Some(dir) = self.0.parent() {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

#[test]
fn check_refuses_name_over_255_bytes_alone() {
    let ok_name = "a".repeat(LIMIT);
    let ok_src = format!("fn {ok_name}() -> Int {{ 1 }}\n");
    let ok = driver::check_str("ok.ker", &ok_src);
    assert!(ok.ok(), "{}", ok.render());
    assert!(ok.diagnostics.is_empty(), "{}", ok.render());

    let bad_name = "a".repeat(LIMIT + 1);
    let bad_src = format!("fn {bad_name}() -> Int {{ 1 }}\n");
    let bad = driver::check_str("bad.ker", &bad_src);
    assert!(!bad.ok(), "expected 256-byte function name to be refused");
    assert_eq!(bad.diagnostics.len(), 1, "{}", bad.render());
    assert_eq!(bad.user_diagnostics().count(), 1, "{}", bad.render());
    let d = &bad.diagnostics[0];
    assert_eq!(d.code, "E_LEX");
    assert_eq!(d.span, Span::new(3, 3 + LIMIT + 1));
    assert_eq!(d.message, "This name is 256 bytes long. A name can be at most 255 bytes.");
}

#[test]
fn fmt_leaves_file_with_overlong_name_unchanged() {
    let ok_name = "a".repeat(LIMIT);
    let ok_src = format!("fn {ok_name}() -> Int {{ 1 }}\n");
    assert!(fmt::format_source(&ok_src).is_ok());

    let bad_name = "a".repeat(LIMIT + 1);
    let unformatted = format!("fn   {bad_name}( ) -> Int {{1}}");
    let err = fmt::format_source(&unformatted).expect_err("format_source must refuse 256-byte name");
    assert!(err.iter().any(|d| d.code == "E_LEX" && d.message == "This name is 256 bytes long. A name can be at most 255 bytes."));

    let file = TempFile::new("overlong.ker", &unformatted);
    let path = file.0.to_str().unwrap().to_string();

    let mut out = Vec::new();
    let mut err_buf = Vec::new();
    let rc_write = cli::run(&["fmt".into(), "--write".into(), path.clone()], &mut out, &mut err_buf);
    assert_eq!(rc_write, 1, "stderr: {}", String::from_utf8_lossy(&err_buf));
    assert!(String::from_utf8_lossy(&err_buf).contains("This name is 256 bytes long. A name can be at most 255 bytes."));
    assert_eq!(std::fs::read_to_string(&file.0).unwrap(), unformatted);

    let mut out = Vec::new();
    let mut err_buf = Vec::new();
    let rc_check = cli::run(&["fmt".into(), "--check".into(), path], &mut out, &mut err_buf);
    assert_eq!(rc_check, 1, "stderr: {}", String::from_utf8_lossy(&err_buf));
    assert_eq!(std::fs::read_to_string(&file.0).unwrap(), unformatted);
}

#[test]
fn kiface_decode_rejects_name_over_255_bytes() {
    let base = extract_kiface_from_source("lib", "lib", "pub fn f() -> Int { 1 }\n").unwrap();

    let mut ok_mod = base.clone();
    ok_mod.templates[0].module = format!("lib::{}", "a".repeat(LIMIT));
    assert!(Kiface::decode(&ok_mod.encode()).is_ok());

    let mut bad_mod = base.clone();
    bad_mod.templates[0].module = format!("lib::{}", "a".repeat(LIMIT + 1));
    let err = Kiface::decode(&bad_mod.encode()).expect_err("256-byte module segment in .kiface must fail");
    assert_eq!(err.code, "E_KIFACE_CORRUPT");

    let mut bad_pkg = base.clone();
    bad_pkg.pkg_id = "a".repeat(LIMIT + 1);
    bad_pkg.abi_iface_hash = bad_pkg.compute_abi_hash();
    let err = Kiface::decode(&bad_pkg.encode()).expect_err("256-byte pkg_id in .kiface must fail");
    assert_eq!(err.code, "E_KIFACE_CORRUPT");
}

#[test]
fn trust_file_rejects_wrapper_name_over_255_bytes() {
    let digest = format!("sha256:{}", "a".repeat(64));
    let trust_doc = |wrapper: &str| {
        format!(
            "trusted pure {wrapper} {{\n  symbol = \"c_f\"\n  foreign_lib_digest = \"{digest}\"\n  source_digest = \"{digest}\"\n  reviewer = \"alice\"\n  note = \"pure\"\n}}\n"
        )
    };

    let ok_name = "a".repeat(LIMIT);
    assert!(parse_trust(&trust_doc(&ok_name)).is_ok());
    assert!(parse_trust(&trust_doc(&format!("pkg::{ok_name}"))).is_ok());

    let bad_name = "a".repeat(LIMIT + 1);
    let err = parse_trust(&trust_doc(&bad_name)).expect_err("256-byte wrapper name must fail");
    assert_eq!(err.code, "E_TRUST_SYNTAX");
    let err = parse_trust(&trust_doc(&format!("pkg::{bad_name}"))).expect_err("256-byte qualified wrapper segment must fail");
    assert_eq!(err.code, "E_TRUST_SYNTAX");
}

#[test]
fn kiface_decode_limits_only_loaded_names() {
    let base = extract_kiface_from_source("lib", "lib", "pub fn f(x: a) -> a { x }\n").unwrap();
    let digest = format!("sha256:{}", "a".repeat(64));
    let mk_trust = |wrapper: String| TrustRecord {
        wrapper,
        symbol: "c_f".into(),
        foreign_lib_digest: digest.clone(),
        source_digest: digest.clone(),
        reviewer: "alice".into(),
        note: "pure".into(),
        thread_safe: false,
        line: 0,
    };

    // 1. pkg_id: 255 accepted, 256 refused.
    let mut k = base.clone();
    k.pkg_id = "a".repeat(LIMIT);
    k.abi_iface_hash = k.compute_abi_hash();
    assert!(Kiface::decode(&k.encode()).is_ok());

    let mut k = base.clone();
    k.pkg_id = "a".repeat(LIMIT + 1);
    k.abi_iface_hash = k.compute_abi_hash();
    let err = Kiface::decode(&k.encode()).expect_err("256-byte pkg_id must fail");
    assert_eq!(err.code, "E_KIFACE_CORRUPT");

    // 2. templates[].module segment: 255 accepted, 256 refused.
    let mut k = base.clone();
    k.templates[0].module = format!("lib::{}", "a".repeat(LIMIT));
    assert!(Kiface::decode(&k.encode()).is_ok());

    let mut k = base.clone();
    k.templates[0].module = format!("lib::{}", "a".repeat(LIMIT + 1));
    let err = Kiface::decode(&k.encode()).expect_err("256-byte template module segment must fail");
    assert_eq!(err.code, "E_KIFACE_CORRUPT");

    // 3. trusted[].wrapper segment: 255 accepted, 256 refused.
    let mut k = base.clone();
    k.trusted.push(mk_trust(format!("lib::{}", "a".repeat(LIMIT))));
    assert!(Kiface::decode(&k.encode()).is_ok());

    let mut k = base.clone();
    k.trusted.push(mk_trust(format!("lib::{}", "a".repeat(LIMIT + 1))));
    let err = Kiface::decode(&k.encode()).expect_err("256-byte trusted wrapper segment must fail");
    assert_eq!(err.code, "E_KIFACE_CORRUPT");

    // Descriptive fields decode even above 255 bytes.
    let mut k = base.clone();
    k.exports[0].type_params = vec!["a".repeat(300)];
    k.abi_iface_hash = k.compute_abi_hash();
    let decoded = Kiface::decode(&k.encode()).expect("300-byte export type parameter must decode");
    assert_eq!(decoded.exports[0].type_params[0].len(), 300);

    let mut k = base.clone();
    k.exports[0].id.module = format!("lib::{}", "a".repeat(300));
    k.abi_iface_hash = k.compute_abi_hash();
    let decoded = Kiface::decode(&k.encode()).expect("300-byte SymbolId module segment must decode");
    assert_eq!(decoded.exports[0].id.module, format!("lib::{}", "a".repeat(300)));
}
