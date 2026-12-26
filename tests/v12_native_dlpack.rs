//! v1.2 Wave 2 Integration Gate:
//!   1. Platform-aware `[native]` (`[native.macos]`, `[native.linux]`, macOS-only
//!      `frameworks` & zero-subprocess `homebrew`, built-in safe `.pc` fallback,
//!      portable `native_digest` & `NativeFFI`, `.kiface`, `ker audit`, live macOS
//!      OpenSSL + Security.framework link).
//!   2. Per-`KtCtx` device state isolation & zero-bloat non-Device `--shared` linkage.
//!   3. `KerDeviceSession` / `KerDeviceTensor` DLPack v1.0 C ABI & Python bridge on
//!      `"reference"` (macOS + Linux) and live Apple Silicon `kDLMetal` (`device_type = 8`)
//!      with real `id<MTLBuffer>` round-trip, `copy=True`/`copy=False` pin semantics,
//!      donation blocking/unblocking, cross-thread deleter after `sess`+`ctx` close,
//!      and C11 ASan+UBSan 0-leak verification.

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use common::BuiltCommandExt;

use ker::native::link::{
    compile_native_sources, resolve_homebrew_in, resolve_pkg_config_from_pc_dirs, CSourceInput,
    NativeCompileInput, PkgConfigFlags,
};
use ker::native::NativeOptions;
use ker::pkg::hash::native_digest;
use ker::pkg::kiface::{BuildCoordinator, NativeIface};
use ker::pkg::lock::{resolve_workspace, ResolveOptions};
use ker::pkg::manifest::{load_manifest, parse_manifest};

#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;

const KER: &str = env!("CARGO_BIN_EXE_ker");

static NEXT: AtomicU64 = AtomicU64::new(0);

struct Temp(PathBuf);

impl Temp {
    fn new(tag: &str) -> Self {
        let base = std::env::temp_dir()
            .canonicalize()
            .unwrap_or_else(|_| std::env::temp_dir());
        let p = base.join(format!(
            "ker-v12-w2-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&p).unwrap();
        #[cfg(unix)]
        fs::set_permissions(&p, fs::Permissions::from_mode(0o700)).unwrap();
        Self(p.canonicalize().unwrap())
    }

    fn write(&self, rel: &str, text: &str) -> PathBuf {
        let p = self.0.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).unwrap();
            #[cfg(unix)]
            let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
        }
        fs::write(&p, text).unwrap();
        p
    }

    fn path(&self, rel: &str) -> PathBuf {
        self.0.join(rel)
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[cfg(target_os = "macos")]
fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn dylib_ext() -> &'static str {
    if cfg!(target_os = "macos") {
        "dylib"
    } else {
        "so"
    }
}

fn run_ker(cwd: &Path, args: &[&str]) -> Output {
    Command::new(KER)
        .current_dir(cwd)
        .env("KER_MEM_LIMIT_MB", "1024")
        .args(args)
        .output()
        .expect("spawn ker")
}

fn write_lock_and_grant(t: &Temp, app_rel: &str, dep: &str, caps: &str) {
    let app_dir = t.path(app_rel);
    let resolved = resolve_workspace(&app_dir, &ResolveOptions::default()).expect("resolve_workspace");
    resolved.to_lockfile().write(&app_dir).expect("write ker.lock");
    let digest = &resolved.packages[dep].digest;
    t.write(
        &format!("{app_rel}/ker.caps"),
        &format!("[grant.{dep}]\ndigest = \"{digest}\"\ncaps = [{caps}]\n"),
    );
}

fn cc_cmd() -> (String, Vec<String>) {
    let raw = std::env::var("CC")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "cc".to_string());
    let mut parts = raw.split_ascii_whitespace().map(str::to_string);
    let bin = parts.next().unwrap_or_else(|| "cc".into());
    (bin, parts.collect())
}

// ===========================================================================
// Deliverable 1: Platform-Aware [native]
// ===========================================================================

#[test]
fn native_platform_manifest_parsing_and_validation() {
    let toml = r#"
[package]
name = "tls_demo"
version = "0.1.0"
edition = "2026"

[native]
c_sources = ["csrc/common.c"]
include_dirs = ["csrc"]
headers = ["csrc/common.h"]

[native.macos]
c_sources = ["csrc/mac.c"]
frameworks = ["Security", "CoreFoundation"]
homebrew = ["openssl@3"]
libs = ["crypto"]

[native.linux]
c_sources = ["csrc/lin.c"]
libs = ["ssl", "crypto"]
pkg_config = ["openssl"]
"#;
    let m = parse_manifest(toml).expect("valid platform [native] manifest");
    let n = m.native.as_ref().expect("[native] present");
    assert!(n.requires_native_ffi());
    assert_eq!(n.macos.frameworks, vec!["Security", "CoreFoundation"]);
    assert_eq!(n.macos.homebrew, vec!["openssl@3"]);
    assert_eq!(n.linux.libs, vec!["ssl", "crypto"]);

    // Round-trip through to_toml()
    let rt = parse_manifest(&m.to_toml()).expect("round-trip manifest");
    assert_eq!(rt.native, m.native);

    // Host merging
    let mac = n.for_os("macos");
    assert_eq!(mac.c_sources, vec!["csrc/common.c", "csrc/mac.c"]);
    assert_eq!(mac.frameworks, vec!["Security", "CoreFoundation"]);
    assert_eq!(mac.homebrew, vec!["openssl@3"]);
    assert_eq!(mac.libs, vec!["crypto"]);
    assert!(mac.pkg_config.is_empty());

    let lin = n.for_os("linux");
    assert_eq!(lin.c_sources, vec!["csrc/common.c", "csrc/lin.c"]);
    assert!(lin.frameworks.is_empty());
    assert!(lin.homebrew.is_empty());
    assert_eq!(lin.libs, vec!["ssl", "crypto"]);
    assert_eq!(lin.pkg_config.0, vec!["openssl"]);

    // Unknown OS section -> E_MANIFEST_UNKNOWN_SECTION
    let bad_os = r#"
[package]
name = "bad_os"
version = "0.1.0"
edition = "2026"

[native.windows]
libs = ["bcrypt"]
"#;
    let err = parse_manifest(bad_os).unwrap_err();
    assert_eq!(err.code, "E_MANIFEST_UNKNOWN_SECTION", "got {err:?}");

    // macOS-only keys outside [native.macos] -> E_NATIVE_INVALID
    for (label, snippet) in [
        ("frameworks in [native]", "[native]\nframeworks = [\"Security\"]\n"),
        ("homebrew in [native]", "[native]\nhomebrew = [\"openssl@3\"]\n"),
        ("frameworks in [native.linux]", "[native.linux]\nframeworks = [\"Security\"]\n"),
        ("homebrew in [native.linux]", "[native.linux]\nhomebrew = [\"openssl@3\"]\n"),
    ] {
        let doc = format!("[package]\nname = \"x\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n{snippet}");
        let err = parse_manifest(&doc).unwrap_err();
        assert_eq!(err.code, "E_NATIVE_INVALID", "{label}: got {err:?}");
    }

    // Flag injection / traversal in frameworks & homebrew -> E_NATIVE_INVALID
    for bad_fw in ["-framework", "Foo Bar", "1Bad", "../Security", "Sec;rm"] {
        let doc = format!(
            "[package]\nname = \"x\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[native.macos]\nframeworks = [\"{bad_fw}\"]\n"
        );
        let err = parse_manifest(&doc).unwrap_err();
        assert_eq!(err.code, "E_NATIVE_INVALID", "framework `{bad_fw}`: got {err:?}");
    }
    for bad_hb in ["-L/evil", "../openssl@3", "openssl/3", ".hidden", "foo bar", "a..b"] {
        let doc = format!(
            "[package]\nname = \"x\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[native.macos]\nhomebrew = [\"{bad_hb}\"]\n"
        );
        let err = parse_manifest(&doc).unwrap_err();
        assert_eq!(err.code, "E_NATIVE_INVALID", "homebrew `{bad_hb}`: got {err:?}");
    }
}

#[test]
fn native_linux_only_requires_ffi_portable_digest_kiface_and_audit() {
    let t = Temp::new("portable");
    // A package whose ONLY native declaration is under [native.linux]
    t.write(
        "linpkg/ker.toml",
        r#"[package]
name = "linpkg"
version = "0.1.0"
edition = "2026"

[native.linux]
c_sources = ["csrc/lin_only.c"]
libs = ["m"]
"#,
    );
    t.write("linpkg/src/lib.ker", "pub fn answer() -> Int { 42 }\n");
    t.write("linpkg/csrc/lin_only.c", "int lin_only_helper(void) { return 7; }\n");

    let spec = load_manifest(&t.path("linpkg")).unwrap().native.unwrap();
    // Critical invariant: [native.linux]-only package MUST still require NativeFFI on macOS!
    assert!(spec.requires_native_ffi(), "[native.linux]-only package must require NativeFFI on every host");

    // Portable digest MUST hash [native.linux] on macOS (and vice versa).
    let d1 = native_digest(&t.path("linpkg"), &spec).unwrap();
    assert!(!d1.linux.c_sources.is_empty(), "linux sources hashed canonically");
    assert_eq!(d1.source_digest("csrc/lin_only.c").is_some(), true);

    t.write("linpkg/csrc/lin_only.c", "int lin_only_helper(void) { return 8; }\n");
    let d2 = native_digest(&t.path("linpkg"), &spec).unwrap();
    assert_ne!(d1.digest, d2.digest, "mutating [native.linux] source must change portable native_digest on macOS");

    // NativeIface includes both macos & linux in JSON
    let iface = NativeIface::from_digest(&d2);
    let iface_json = iface.to_json().to_pretty();
    assert!(iface_json.contains("lin_only.c"), "NativeIface JSON missing linux source:\n{iface_json}");

    // BuildCoordinator refuses app without NativeFFI grant, even on macOS!
    t.write(
        "app/ker.toml",
        r#"[package]
name = "app"
version = "0.1.0"
edition = "2026"

[dependencies]
linpkg = { path = "../linpkg" }
"#,
    );
    t.write("app/src/main.ker", "use linpkg\nfn main() ! Console { println(show(linpkg::answer())) }\n");
    write_lock_and_grant(&t, "app", "linpkg", "");

    let mut co = BuildCoordinator::new(&t.path("app/target"));
    let nopts = NativeOptions {
        output: t.path("app-bin"),
        opt_level: 0,
        ..NativeOptions::default()
    };
    let denied = co.build_native(&t.path("app"), &nopts).unwrap_err();
    assert_eq!(denied.code, "E_CAPS_UNGRANTED", "expected E_CAPS_UNGRANTED without NativeFFI, got {denied:?}");

    // Grant NativeFFI -> builds and runs cleanly!
    write_lock_and_grant(&t, "app", "linpkg", "\"NativeFFI\"");
    let built = co.build_native(&t.path("app"), &nopts).expect("build with NativeFFI grant");
    let out = Command::new(&built.binary.as_ref().unwrap().binary_path)
        .env("KER_MEM_LIMIT_MB", "1024")
        .output_built()
        .expect("run app-bin");
    assert!(out.status.success(), "app-bin failed: {}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "42");

    // `ker audit --json` reports platform native subtables
    let audit = run_ker(&t.path("app"), &["audit", "--json", "."]);
    assert!(
        audit.status.success(),
        "ker audit failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&audit.stdout),
        String::from_utf8_lossy(&audit.stderr)
    );
    let audit_out = String::from_utf8_lossy(&audit.stdout);
    assert!(audit_out.contains("\"linux\""), "ker audit missing linux subtable:\n{audit_out}");
    assert!(audit_out.contains("lin_only.c"), "ker audit missing linux c_source:\n{audit_out}");
}

#[test]
fn builtin_safe_pc_reader_fallback_expands_vars_and_rejects_injection() {
    let t = Temp::new("pc");
    let root = t.path("prefix");
    fs::create_dir_all(root.join("include")).unwrap();
    fs::create_dir_all(root.join("lib/pkgconfig")).unwrap();

    // Base dependency `.pc` with trailing whitespace and `${pcfiledir}`
    let dep_pc = format!(
        "prefix={}\nexec_prefix=${{prefix}}\nlibdir=${{exec_prefix}}/lib\nincludedir=${{prefix}}/include \n\nName: dep\nVersion: 1.0\nLibs: -L${{libdir}} -ldep\nCflags: -I${{includedir}}\n",
        root.display()
    );
    t.write("prefix/lib/pkgconfig/dep.pc", &dep_pc);
    // Top-level `.pc` referencing `dep` via Requires:
    t.write(
        "prefix/lib/pkgconfig/top.pc",
        "prefix=${pcfiledir}/../..\nName: top\nRequires: dep >= 1.0\nLibs: -L${prefix}/lib -ltop\n",
    );

    let dirs = vec![root.join("lib/pkgconfig")];
    let flags = resolve_pkg_config_from_pc_dirs("top", &dirs).expect("resolve builtin .pc");
    assert_eq!(flags.libs, vec!["top", "dep"]);
    assert!(flags.include_dirs.iter().any(|p| p == &root.join("include")), "inc={:?}", flags.include_dirs);
    assert!(flags.lib_dirs.iter().any(|p| p == &root.join("lib")), "lib={:?}", flags.lib_dirs);

    // A6: `.pc` Requires / Requires.private version predicates MUST be enforced!
    t.write(
        "prefix/lib/pkgconfig/need_v2.pc",
        "prefix=${pcfiledir}/../..\nName: need_v2\nRequires: dep >= 2.0\nLibs: -L${prefix}/lib -lneed\n",
    );
    let err_v1 = resolve_pkg_config_from_pc_dirs("need_v2", &dirs).unwrap_err();
    assert_eq!(err_v1.code, "E_NATIVE_PKG_CONFIG", "dep >= 2.0 must fail against Version: 1.0, got {err_v1:?}");
    assert!(err_v1.message.contains("1.0") && err_v1.message.contains("2.0"), "clear version error: {err_v1:?}");

    // Requires.private version predicate also enforced (and merges Cflags only, not Libs)
    t.write(
        "prefix/lib/pkgconfig/priv_need_v2.pc",
        "prefix=${pcfiledir}/../..\nName: priv_need_v2\nRequires.private: dep >= 2.0\nLibs: -L${prefix}/lib -lpriv\n",
    );
    let err_priv = resolve_pkg_config_from_pc_dirs("priv_need_v2", &dirs).unwrap_err();
    assert_eq!(err_priv.code, "E_NATIVE_PKG_CONFIG", "Requires.private dep >= 2.0 must fail against 1.0: {err_priv:?}");

    // Unsupported version operator (`!=`) rejected cleanly
    t.write(
        "prefix/lib/pkgconfig/bad_op.pc",
        "Name: bad_op\nRequires: dep != 1.0\nLibs: -lbadop\n",
    );
    let err_op = resolve_pkg_config_from_pc_dirs("bad_op", &dirs).unwrap_err();
    assert_eq!(err_op.code, "E_NATIVE_PKG_CONFIG", "unsupported operator != must fail: {err_op:?}");

    // Upgrading dep.pc to 2.0 and 2.1 satisfies `dep >= 2.0` (and Requires.private merges Cflags only)
    for ver in ["2.0", "2.1"] {
        let dep_v = format!(
            "prefix={}\nexec_prefix=${{prefix}}\nlibdir=${{exec_prefix}}/lib\nincludedir=${{prefix}}/include\n\nName: dep\nVersion: {ver}\nLibs: -L${{libdir}} -ldep\nCflags: -I${{includedir}}\n",
            root.display()
        );
        t.write("prefix/lib/pkgconfig/dep.pc", &dep_v);
        let ok_flags = resolve_pkg_config_from_pc_dirs("need_v2", &dirs)
            .unwrap_or_else(|e| panic!("dep >= 2.0 should succeed for Version: {ver}: {e:?}"));
        assert_eq!(ok_flags.libs, vec!["need", "dep"]);
        let ok_priv = resolve_pkg_config_from_pc_dirs("priv_need_v2", &dirs)
            .unwrap_or_else(|e| panic!("Requires.private dep >= 2.0 should succeed for Version: {ver}: {e:?}"));
        assert_eq!(ok_priv.libs, vec!["priv"], "Requires.private must not leak Libs");
        assert!(ok_priv.include_dirs.iter().any(|p| p == &root.join("include")));
    }

    // Multiple constraints on the same package (`dep >= 2.0, dep < 2.1` fails against 2.1, succeeds against 2.0)
    t.write(
        "prefix/lib/pkgconfig/range_dep.pc",
        "Name: range_dep\nRequires: dep >= 2.0, dep < 2.1\nLibs: -lrng\n",
    );
    assert!(resolve_pkg_config_from_pc_dirs("range_dep", &dirs).is_err(), "2.1 must fail `< 2.1`");
    t.write(
        "prefix/lib/pkgconfig/dep.pc",
        &format!(
            "prefix={}\nName: dep\nVersion: 2.0\nLibs: -L${{prefix}}/lib -ldep\nCflags: -I${{prefix}}/include\n",
            root.display()
        ),
    );
    assert!(resolve_pkg_config_from_pc_dirs("range_dep", &dirs).is_ok(), "2.0 must satisfy `>= 2.0, < 2.1`");

    // Untrusted `.pc` attempting `-framework`, `-Wl,...`, or shell `$(...)` is rejected!
    for (name, bad_line) in [
        ("bad_fw", "Libs: -framework Security\n"),
        ("bad_wl", "Libs: -Wl,--export-dynamic\n"),
        ("bad_sh", "Cflags: -I$(id)\n"),
    ] {
        t.write(&format!("prefix/lib/pkgconfig/{name}.pc"), &format!("Name: {name}\n{bad_line}"));
        let err = resolve_pkg_config_from_pc_dirs(name, &dirs).unwrap_err();
        assert_eq!(err.code, "E_NATIVE_PKG_CONFIG_FLAG", "{name}: got {err:?}");
    }

    // Zero-subprocess Homebrew prefix resolver against synthetic opt root
    let hb_opt = t.path("hb/opt");
    let cell = t.path("hb/Cellar/demo@1/1.0.0");
    fs::create_dir_all(&hb_opt).unwrap();
    fs::create_dir_all(cell.join("include")).unwrap();
    fs::create_dir_all(cell.join("lib")).unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(&cell, hb_opt.join("demo@1")).unwrap();
    let hb = resolve_homebrew_in(&["demo@1".into()], &[hb_opt.as_path()]).expect("resolve synthetic homebrew");
    assert!(hb.include_dirs.iter().any(|p| p == &cell.join("include")));
    assert!(hb.lib_dirs.iter().any(|p| p == &cell.join("lib")));
    assert!(hb.allowed_inc_dirs.iter().any(|p| p == &cell.join("include")));
    assert!(!hb.prefixes.is_empty());

    // Missing Homebrew formula -> E_NATIVE_HOMEBREW
    let miss = resolve_homebrew_in(&["definitely_missing_formula".into()], &[hb_opt.as_path()]).unwrap_err();
    assert_eq!(miss.code, "E_NATIVE_HOMEBREW", "got {miss:?}");

    // Resolved Homebrew prefix is part of the build-profile cache key (changing the
    // prefix changes the content-addressed .o filename / recompiles cleanly).
    let cell2 = t.path("hb2/Cellar/demo@1/2.0.0");
    let hb_opt2 = t.path("hb2/opt");
    fs::create_dir_all(&hb_opt2).unwrap();
    fs::create_dir_all(cell2.join("include")).unwrap();
    fs::create_dir_all(cell2.join("lib")).unwrap();
    fs::write(cell.join("include/demo_ver.h"), "#define DEMO_VER 1\n").unwrap();
    fs::write(cell2.join("include/demo_ver.h"), "#define DEMO_VER 2\n").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(&cell2, hb_opt2.join("demo@1")).unwrap();
    let hb2 = resolve_homebrew_in(&["demo@1".into()], &[hb_opt2.as_path()]).expect("resolve synthetic homebrew v2");

    t.write("cache_pkg/ker.toml", "[package]\nname = \"cache_pkg\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[native]\nc_sources = [\"csrc/v.c\"]\n");
    t.write("cache_pkg/csrc/v.c", "#include <demo_ver.h>\nint ker_demo_ver(void) { return DEMO_VER; }\n");
    let cspec = load_manifest(&t.path("cache_pkg")).unwrap().native.unwrap();
    let cnd = native_digest(&t.path("cache_pkg"), &cspec).unwrap();
    let out_obj = t.path("hb-cache-out");
    let in1 = NativeCompileInput {
        pkg: "cache_pkg".into(),
        sources: vec![CSourceInput {
            rel: "csrc/v.c".into(),
            path: t.path("cache_pkg/csrc/v.c"),
            digest: cnd.source_digest("csrc/v.c").unwrap().to_string(),
        }],
        include_dirs: vec![],
        native_digest: cnd.digest.clone(),
        pkg_config: PkgConfigFlags::default(),
        homebrew: hb,
    };
    let in2 = NativeCompileInput { homebrew: hb2, ..in1.clone() };
    let o1 = compile_native_sources(&in1, &NativeOptions::default(), &out_obj).expect("compile with hb1");
    let o2 = compile_native_sources(&in2, &NativeOptions::default(), &out_obj).expect("compile with hb2");
    assert_ne!(o1[0].object_path, o2[0].object_path, "resolved Homebrew prefix must enter the object cache key");
    assert!(o2[0].compiled, "different Homebrew prefix must not reuse stale .o");
}

#[cfg(target_os = "macos")]
#[test]
fn live_macos_homebrew_openssl_security_framework_and_builtin_pc() {
    assert!(
        Path::new("/opt/homebrew/opt/openssl@3/include/openssl/opensslv.h").is_file()
            || Path::new("/usr/local/opt/openssl@3/include/openssl/opensslv.h").is_file(),
        "expected Homebrew openssl@3 installed on this Mac"
    );

    // 1. Verify built-in `.pc` fallback resolves real Homebrew `openssl` with zero `pkg-config` binary
    let pc = ker::native::link::resolve_pkg_config_builtin("openssl")
        .expect("built-in .pc reader must resolve Homebrew openssl");
    assert!(pc.libs.iter().any(|l| l == "crypto"), "openssl .pc libs={:?}", pc.libs);
    assert!(pc.libs.iter().any(|l| l == "ssl"), "openssl .pc libs={:?}", pc.libs);
    assert!(!pc.include_dirs.is_empty(), "openssl .pc include_dirs empty");

    // 2. Build & link a real Ker package using `[native.macos]` `homebrew = ["openssl@3"]`,
    //    `libs = ["crypto"]`, and `frameworks = ["Security"]`!
    let t = Temp::new("mac-native");
    t.write(
        "crypto_pkg/ker.toml",
        r#"[package]
name = "crypto_pkg"
version = "0.1.0"
edition = "2026"

[native]
c_sources = ["csrc/mac_probe.c"]
headers = ["csrc/mac_probe.h"]

[native.macos]
homebrew = ["openssl@3"]
libs = ["crypto"]
frameworks = ["Security"]
"#,
    );
    t.write("crypto_pkg/src/lib.ker", "pub fn tag() -> String { \"openssl-security-ok\" }\n");
    t.write("crypto_pkg/csrc/mac_probe.h", "int ker_mac_openssl_security_probe(void);\n");
    // Exercise a real OpenSSL 3 symbol + header AND a real Security.framework symbol + header!
    // Mark `used` so the macOS linker retains the object & pulls in libcrypto + Security.framework.
    t.write(
        "crypto_pkg/csrc/mac_probe.c",
        r#"#include "mac_probe.h"
#include <openssl/crypto.h>
#include <openssl/evp.h>
#include <Security/Security.h>
#include <stdint.h>

__attribute__((used))
int ker_mac_openssl_security_probe(void) {
    unsigned char rnd[16];
    if (SecRandomCopyBytes(kSecRandomDefault, sizeof rnd, rnd) != errSecSuccess) {
        return -1;
    }
    unsigned char digest[EVP_MAX_MD_SIZE];
    unsigned int dlen = 0;
    if (EVP_Digest(rnd, sizeof rnd, digest, &dlen, EVP_sha256(), NULL) != 1 || dlen != 32u) {
        return -2;
    }
    return OpenSSL_version_num() != 0 ? (int)dlen : -3;
}
"#,
    );

    t.write(
        "app/ker.toml",
        r#"[package]
name = "app"
version = "0.1.0"
edition = "2026"

[dependencies]
crypto_pkg = { path = "../crypto_pkg" }
"#,
    );
    t.write("app/src/main.ker", "use crypto_pkg\nfn main() ! Console { println(crypto_pkg::tag()) }\n");
    write_lock_and_grant(&t, "app", "crypto_pkg", "\"NativeFFI\"");

    let mut co = BuildCoordinator::new(&t.path("app/target"));
    let bin = t.path("app-mac-bin");
    let nopts = NativeOptions {
        output: bin.clone(),
        opt_level: 1,
        ..NativeOptions::default()
    };
    let report = co
        .build_native(&t.path("app"), &nopts)
        .expect("live macOS homebrew=[\"openssl@3\"] + frameworks=[\"Security\"] build");
    assert_eq!(report.binary.as_ref().unwrap().native_frameworks, vec!["Security".to_string()]);

    // Confirm linked binary executes cleanly
    let run = Command::new(&bin)
        .env("KER_MEM_LIMIT_MB", "1024")
        .output_built()
        .expect("run app-mac-bin");
    assert!(run.status.success(), "stderr={}", String::from_utf8_lossy(&run.stderr));
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "openssl-security-ok");

    // Confirm `otool -L` shows real Security.framework & OpenSSL libcrypto linked!
    let otool = Command::new("otool").args(["-L"]).arg(&bin).output().expect("otool -L");
    let otool_txt = String::from_utf8_lossy(&otool.stdout);
    assert!(otool_txt.contains("Security.framework"), "expected Security.framework in otool -L:\n{otool_txt}");
    assert!(otool_txt.contains("libcrypto"), "expected libcrypto in otool -L:\n{otool_txt}");

    // Confirm ker.lock stays 100% portable (never leaks `/opt/homebrew`!)
    let lock_path = t.path("app/ker.lock");
    if lock_path.is_file() {
        let lock_txt = fs::read_to_string(&lock_path).unwrap();
        assert!(!lock_txt.contains("/opt/homebrew"), "ker.lock must not embed host Homebrew paths:\n{lock_txt}");
    }

    // Confirm depfile confinement STILL rejects out-of-package `../../secret.h` even with Homebrew allowlisted
    t.write("outside_secret.h", "#define SECRET 1\n");
    t.write("bad_esc/ker.toml", "[package]\nname = \"bad_esc\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[native]\nc_sources = [\"csrc/e.c\"]\n[native.macos]\nhomebrew = [\"openssl@3\"]\n");
    t.write("bad_esc/csrc/e.c", "#include \"../../outside_secret.h\"\nint f(void){return SECRET;}\n");
    let esc_spec = load_manifest(&t.path("bad_esc")).unwrap().native.unwrap();
    let esc_nd = native_digest(&t.path("bad_esc"), &esc_spec).unwrap();
    let hb = ker::native::link::resolve_homebrew(&["openssl@3".into()]).unwrap();
    let esc_in = NativeCompileInput {
        pkg: "bad_esc".into(),
        sources: vec![CSourceInput {
            rel: "csrc/e.c".into(),
            path: t.path("bad_esc/csrc/e.c"),
            digest: esc_nd.source_digest("csrc/e.c").unwrap().to_string(),
        }],
        include_dirs: vec![],
        native_digest: esc_nd.digest,
        pkg_config: PkgConfigFlags::default(),
        homebrew: hb,
    };
    let err = compile_native_sources(&esc_in, &NativeOptions::default(), &t.path("esc-out")).unwrap_err();
    assert_eq!(err.code, "E_NATIVE_PATH_ESCAPE", "expected E_NATIVE_PATH_ESCAPE, got {err:?}");
}

// ===========================================================================
// Deliverable 2: Zero-Bloat Non-Device Gate & Per-KtCtx Isolation
// ===========================================================================

#[test]
fn non_device_shared_library_links_zero_device_or_dlopen_symbols() {
    let t = Temp::new("non-dev-shared");
    t.write(
        "pure_math.ker",
        "pub fn add_ints(a: Int, b: Int) -> Int {\n  a + b\n}\n",
    );
    let lib = t.path(&format!("libpure_math.{}", dylib_ext()));
    let hdr = t.path("pure_math.h");
    let py = t.path("pure_math.py");
    let o = run_ker(
        &t.0,
        &[
            "build",
            "--shared",
            "-o",
            lib.to_str().unwrap(),
            "--emit-header",
            hdr.to_str().unwrap(),
            "--emit-python",
            py.to_str().unwrap(),
            "pure_math.ker",
        ],
    );
    assert!(
        o.status.success(),
        "ker build --shared failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
    let hdr_txt = fs::read_to_string(&hdr).unwrap();
    let py_txt = fs::read_to_string(&py).unwrap();
    assert!(!hdr_txt.contains("KtDeviceSessionHandle"), "non-device header leaked device decls");
    assert!(!py_txt.contains("KerDeviceSession"), "non-device python leaked KerDeviceSession");

    let nm = Command::new("nm").arg(&lib).output().expect("nm");
    let nm_txt = String::from_utf8_lossy(&nm.stdout);
    for forbidden in ["kt_device_open", "kt_device_run", "dlopen", "MTLCreateSystemDefaultDevice"] {
        assert!(!nm_txt.contains(forbidden), "non-device shared lib unexpectedly references `{forbidden}`:\n{nm_txt}");
    }
}

#[test]
fn per_ktctx_device_isolation_on_single_thread() {
    let t = Temp::new("ctx-iso");
    // Mix Ker-side `device::open("reference")` (exercises KtC11Dev on KtCtx::device_state!),
    // a direct `@kernel`, and a trapping `boom` function in one `--shared` library.
    t.write(
        "iso.ker",
        r#"@kernel
pub total fn scale_add(x: Tensor[F32, Fin[4]], y: Tensor[F32, Fin[4]]) -> Tensor[F32, Fin[4]] {
  x + y
}

pub fn run_ref_ker(a: Tensor[F32, Fin[4]], b: Tensor[F32, Fin[4]]) -> Tensor[F32, Fin[4]] ! {DeviceOpen} {
  handle {
    with dev <- device::open("reference")
    let k = device::compile(dev, scale_add)
    let da = device::to_device(dev, a)
    let db = device::to_device(dev, b)
    let dc = k(da, db)
    device::to_host(dev, dc)
  } {
    throw(_) => a,
  }
}

pub fn boom(x: Int) -> Int {
  floor_div(100, x)
}
"#,
    );
    let lib = t.path(&format!("libiso.{}", dylib_ext()));
    let hdr = t.path("iso.h");
    let py = t.path("iso.py");
    let o = run_ker(
        &t.0,
        &[
            "build",
            "--shared",
            "-o",
            lib.to_str().unwrap(),
            "--emit-header",
            hdr.to_str().unwrap(),
            "--emit-python",
            py.to_str().unwrap(),
            "iso.ker",
        ],
    );
    assert!(
        o.status.success(),
        "ker build --shared failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );

    let py_script = r#"
import ctypes, sys
sys.path.insert(0, sys.argv[1])
import iso

class CpuF32Producer(bytearray):
    def __init__(self, values):
        super().__init__(bytes((ctypes.c_float * len(values))(*values)))
        self._arr = (ctypes.c_float * len(values)).from_buffer(self)
        self._shape = (ctypes.c_int64 * 1)(len(values))
        self._strides = (ctypes.c_int64 * 1)(1)
        self._refs = []

    def __dlpack_device__(self):
        return (iso.K_DL_CPU, 0)

    def __dlpack__(self, stream=None, *, max_version=None, dl_device=None, copy=None):
        dlm = iso._DLManagedTensorVersioned()
        dlm.version.major = 1
        dlm.version.minor = 0
        dlm.manager_ctx = None
        dlm.deleter = None
        dlm.flags = 0
        dlm.dl_tensor.data = ctypes.cast(self._arr, ctypes.c_void_p)
        dlm.dl_tensor.device.device_type = iso.K_DL_CPU
        dlm.dl_tensor.device.device_id = 0
        dlm.dl_tensor.ndim = 1
        dlm.dl_tensor.dtype.code = iso.K_DL_FLOAT
        dlm.dl_tensor.dtype.bits = 32
        dlm.dl_tensor.dtype.lanes = 1
        dlm.dl_tensor.shape = self._shape
        dlm.dl_tensor.strides = self._strides
        dlm.dl_tensor.byte_offset = 0
        self._refs.append(dlm)
        return iso._PyCapsule_New(ctypes.addressof(dlm), b"dltensor_versioned", None)

def read_ker_f32(t):
    cap = t.__dlpack__(max_version=(1, 0), copy=True)
    ptr = iso._PyCapsule_GetPointer_obj(cap, b"dltensor_versioned")
    dlm = iso._DLManagedTensorVersioned.from_address(ptr)
    data = ctypes.cast(dlm.dl_tensor.data, ctypes.POINTER(ctypes.c_float))
    return [float(data[i]) for i in range(4)]

# Two simultaneous KtCtx + KerDeviceSession instances on ONE thread!
with iso.KerContext() as ctx_a, iso.KerContext() as ctx_b:
    with ctx_a.device("reference") as dev_a, ctx_b.device("reference") as dev_b:
        # Interleave Ker-side device::open("reference") calls across both contexts
        ta = ctx_a.tensor_from_dlpack(CpuF32Producer([1.0, 2.0, 3.0, 4.0]))
        tb = ctx_a.tensor_from_dlpack(CpuF32Producer([10.0, 20.0, 30.0, 40.0]))
        tc = ctx_b.tensor_from_dlpack(CpuF32Producer([5.0, 6.0, 7.0, 8.0]))
        td = ctx_b.tensor_from_dlpack(CpuF32Producer([100.0, 200.0, 300.0, 400.0]))

        ra = ctx_a.run_ref_ker(ta, tb)
        rb = ctx_b.run_ref_ker(tc, td)
        assert read_ker_f32(ra) == [11.0, 22.0, 33.0, 44.0], read_ker_f32(ra)
        assert read_ker_f32(rb) == [105.0, 206.0, 307.0, 408.0], read_ker_f32(rb)

        # Interleave direct KerDeviceSession calls across both contexts
        da = dev_a.from_dlpack(CpuF32Producer([2.0, 4.0, 6.0, 8.0]))
        db = dev_b.from_dlpack(CpuF32Producer([3.0, 5.0, 7.0, 9.0]))
        out_a = dev_a.kernel_scale_add(da, da)
        out_b = dev_b.kernel_scale_add(db, db)
        assert read_ker_f32(out_a.to_host()) == [4.0, 8.0, 12.0, 16.0]
        assert read_ker_f32(out_b.to_host()) == [6.0, 10.0, 14.0, 18.0]

        # Poison ctx_a via division-by-zero trap: ctx_b & dev_b MUST remain 100% healthy!
        trapped = False
        try:
            ctx_a.boom(0)
        except iso.KerTrapError:
            trapped = True
        assert trapped and ctx_a.poisoned
        assert not ctx_b.poisoned

        out_b2 = dev_b.kernel_scale_add(out_b, db)
        assert read_ker_f32(out_b2.to_host()) == [9.0, 15.0, 21.0, 27.0]
        rb2 = ctx_b.run_ref_ker(tc, td)
        assert read_ker_f32(rb2) == [105.0, 206.0, 307.0, 408.0]

print("PER_CTX_ISOLATION_OK")
"#;
    let run = Command::new("python3")
        .env("KER_MEM_LIMIT_MB", "1024")
        .args(["-c", py_script])
        .arg(&t.0)
        .output()
        .expect("python3 per_ctx isolation");
    assert!(
        run.status.success() && String::from_utf8_lossy(&run.stdout).contains("PER_CTX_ISOLATION_OK"),
        "per-ctx isolation failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
}

// ===========================================================================
// Deliverable 2: Reference Device DLPack Python + C ASan Round-Trip (All OS)
// ===========================================================================

#[test]
fn reference_device_dlpack_python_and_c_asan() {
    let t = Temp::new("ref-dlpack");
    // Standalone @kernel module (NO Ker-side `device::open`!)
    t.write(
        "refkern.ker",
        r#"@kernel
pub total fn affine_f32(x: Tensor[F32, Fin[4]], y: Tensor[F32, Fin[4]]) -> Tensor[F32, Fin[4]] {
  x * y + y
}
"#,
    );

    // 1. Build normal shared library for Python ctypes + header
    let lib = t.path(&format!("librefkern.{}", dylib_ext()));
    let hdr = t.path("refkern.h");
    let py = t.path("refkern.py");
    let b = run_ker(
        &t.0,
        &[
            "build",
            "--shared",
            "-o",
            lib.to_str().unwrap(),
            "--emit-header",
            hdr.to_str().unwrap(),
            "--emit-python",
            py.to_str().unwrap(),
            "refkern.ker",
        ],
    );
    assert!(
        b.status.success(),
        "ker build --shared failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&b.stdout),
        String::from_utf8_lossy(&b.stderr)
    );

    // Verify generated C header declarations & opacity
    let hdr_txt = fs::read_to_string(&hdr).unwrap();
    assert!(!hdr_txt.contains("KtHeader"), "KtHeader must stay opaque in header");
    for needle in [
        "typedef struct KtDeviceSessionHandle KtDeviceSessionHandle;",
        "typedef struct KtDeviceTensorHandle KtDeviceTensorHandle;",
        "refkern_device_open(",
        "refkern_device_close(",
        "refkern_device_info(",
        "refkern_device_sync(",
        "refkern_device_dlpack_device(",
        "refkern_device_tensor_from_dlpack_versioned(",
        "refkern_device_tensor_from_dlpack_versioned_bounded(",
        "refkern_device_tensor_to_dlpack_versioned(",
        "refkern_device_tensor_to_host(",
        "refkern_device_tensor_drop(",
        "refkern_kernel_affine_f32(",
    ] {
        assert!(hdr_txt.contains(needle), "header missing `{needle}`:\n{hdr_txt}");
    }

    // 2. Drive Python KerDeviceSession + KerDeviceTensor thoroughly
    let py_script = format!(
        r#"
import ctypes, sys, threading
sys.path.insert(0, sys.argv[1])
import refkern

assert refkern.K_DL_CPU == 1
assert refkern.K_DL_METAL == 8

DELETER_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p)

class TrackedCpuTensor(bytearray):
    def __init__(self, values, *, dtype_code=refkern.K_DL_FLOAT, bits=32, dev=(1, 0)):
        super().__init__(bytes((ctypes.c_float * len(values))(*values)))
        self._arr = (ctypes.c_float * len(values)).from_buffer(self)
        self._shape = (ctypes.c_int64 * 1)(len(values))
        self._strides = (ctypes.c_int64 * 1)(1)
        self._dtype_code = dtype_code
        self._bits = bits
        self._dev = dev
        self.deleter_calls = 0
        self.requested_dl_device = None
        self.requested_max_version = None
        self._live = []

    def __dlpack_device__(self):
        return self._dev

    def __dlpack__(self, stream=None, *, max_version=None, dl_device=None, copy=None):
        self.requested_max_version = max_version
        self.requested_dl_device = dl_device
        if dl_device is not None and tuple(dl_device) != self._dev:
            raise BufferError(f"cannot export to {{dl_device}}")
        dlm = refkern._DLManagedTensorVersioned()
        def _del(ptr):
            self.deleter_calls += 1
        cb = DELETER_FN(_del)
        dlm.version.major = 1
        dlm.version.minor = 0
        dlm.manager_ctx = None
        dlm.deleter = ctypes.cast(cb, ctypes.c_void_p).value
        dlm.flags = 0
        dlm.dl_tensor.data = ctypes.cast(self._arr, ctypes.c_void_p)
        dlm.dl_tensor.device.device_type = self._dev[0]
        dlm.dl_tensor.device.device_id = self._dev[1]
        dlm.dl_tensor.ndim = 1
        dlm.dl_tensor.dtype.code = self._dtype_code
        dlm.dl_tensor.dtype.bits = self._bits
        dlm.dl_tensor.dtype.lanes = 1
        dlm.dl_tensor.shape = self._shape
        dlm.dl_tensor.strides = self._strides
        dlm.dl_tensor.byte_offset = 0
        self._live.append((dlm, cb))
        return refkern._PyCapsule_New(ctypes.addressof(dlm), b"dltensor_versioned", None)

def read_versioned_cap(cap):
    ptr = refkern._PyCapsule_GetPointer_obj(cap, b"dltensor_versioned")
    dlm = refkern._DLManagedTensorVersioned.from_address(ptr)
    dt = (int(dlm.dl_tensor.device.device_type), int(dlm.dl_tensor.device.device_id))
    flags = int(dlm.flags)
    arr = ctypes.cast(dlm.dl_tensor.data, ctypes.POINTER(ctypes.c_float))
    vals = [float(arr[i]) for i in range(4)]
    return dt, flags, vals, arr

# Test standalone `with refkern.device("reference") as dev:` + cross-thread release after close!
cap_ro_holder = []
cap_copy_holder = []

with refkern.device("reference") as dev:
    assert dev.dlpack_device == (1, 0)
    assert "reference" in dev.info().lower(), dev.info()
    dev.sync()

    src_a = TrackedCpuTensor([1.0, 2.0, 3.0, 4.0])
    src_b = TrackedCpuTensor([10.0, 20.0, 30.0, 40.0])
    a = dev.from_dlpack(src_a)
    b = dev.from_dlpack(src_b)
    assert src_a.deleter_calls == 1, src_a.deleter_calls
    assert src_b.deleter_calls == 1, src_b.deleter_calls
    assert src_a.requested_max_version == (1, 0)
    assert src_a.requested_dl_device == (1, 0)
    assert a.__dlpack_device__() == (1, 0)
    assert a.shape == (4,) and a.dtype == "float32" and a.ndim == 1

    # Mutation isolation on import: mutating source buffer does not affect device tensor
    src_a._arr[0] = -999.0

    # Invalid dtype import still consumes foreign deleter EXACTLY ONCE!
    bad = TrackedCpuTensor([1.0, 2.0, 3.0, 4.0], dtype_code=99)
    try:
        dev.from_dlpack(bad)
        raise AssertionError("expected bad dtype rejection")
    except refkern.KerError:
        pass
    assert bad.deleter_calls == 1, f"expected deleter_calls==1 on error, got {{bad.deleter_calls}}"

    # Execute @kernel directly on device (zero host round-trips)
    out = dev.kernel_affine_f32(a, b)
    assert out.__dlpack_device__() == (1, 0)
    # Expected: [1*10+10, 2*20+20, 3*30+30, 4*40+40] = [20, 60, 120, 200]
    host = out.to_host()
    hcap = host.__dlpack__(max_version=(1, 0), copy=True)
    _, _, hvals, _ = read_versioned_cap(hcap)
    assert hvals == [20.0, 60.0, 120.0, 200.0], hvals

    # Default __dlpack__ (copy=None) MUST default to copy=True (IS_COPIED) & isolate mutations!
    cap_def = out.__dlpack__(max_version=(1, 0))
    dt_d, flags_d, vals_d, ptr_d = read_versioned_cap(cap_def)
    assert dt_d == (1, 0)
    assert (flags_d & refkern.DLPACK_FLAG_BITMASK_IS_COPIED) != 0, flags_d
    assert vals_d == [20.0, 60.0, 120.0, 200.0]
    ptr_d[0] = 7777.0  # mutating exported copy must NOT mutate `out`!
    cap_check = out.__dlpack__(max_version=(1, 0), copy=True)
    _, _, vals_check, _ = read_versioned_cap(cap_check)
    assert vals_check == [20.0, 60.0, 120.0, 200.0], vals_check
    cap_copy_holder.append(cap_check)

    # Mismatched dl_device / legacy max_version raises BufferError
    try:
        out.__dlpack__(max_version=(1, 0), dl_device=(refkern.K_DL_METAL, 0))
        raise AssertionError("expected BufferError on mismatched dl_device")
    except BufferError:
        pass
    try:
        out.__dlpack__(max_version=(0, 8))
        raise AssertionError("expected BufferError on legacy max_version")
    except BufferError:
        pass

    # Verified KerDeviceTensor / KerTensor kDLCPU import + raw unbounded kDLCPU refusal
    reimp_dev = dev.from_dlpack(out)
    assert reimp_dev.shape == (4,)
    reimp_host = dev.from_dlpack(host)
    assert reimp_host.shape == (4,)

    # Raw bare kDLCPU PyCapsule has no verified backing byte extent -> BufferError
    raw_cpu_cap = out.__dlpack__(max_version=(1, 0), copy=True)
    try:
        dev.from_dlpack(raw_cpu_cap)
        raise AssertionError("expected raw unverified kDLCPU capsule rejection")
    except BufferError:
        pass

    # Already-consumed capsule still rejected cleanly
    consumed_cap = out.__dlpack__(max_version=(1, 0), copy=True)
    _ = dev._ctx.tensor_from_dlpack(consumed_cap)
    try:
        dev.from_dlpack(consumed_cap)
        raise AssertionError("expected single-consume rejection")
    except refkern.KerError as e:
        assert "already been consumed" in str(e), e

    # Lying kDLCPU producer (1-float backing buffer advertising 4 floats) -> KerError + 1 deleter call
    class LyingCpuTensor(TrackedCpuTensor):
        def __init__(self):
            super().__init__([1.0])
            self._shape = (ctypes.c_int64 * 1)(4)
            self._strides = (ctypes.c_int64 * 1)(1)
    lying = LyingCpuTensor()
    try:
        dev.from_dlpack(lying)
        raise AssertionError("expected under-sized kDLCPU rejection")
    except refkern.KerError:
        pass
    assert lying.deleter_calls == 1, f"expected lying.deleter_calls==1, got {{lying.deleter_calls}}"

    # copy=False returns READ_ONLY pinned view and BLOCKS donation until released!
    cap_ro = out.__dlpack__(max_version=(1, 0), copy=False)
    dt_r, flags_r, vals_r, _ = read_versioned_cap(cap_ro)
    assert dt_r == (1, 0)
    assert (flags_r & refkern.DLPACK_FLAG_BITMASK_READ_ONLY) != 0, flags_r
    assert vals_r == [20.0, 60.0, 120.0, 200.0]

    st_before = dev.stats()
    out2 = dev.kernel_affine_f32(dev.donate(out), b)
    st_after = dev.stats()
    assert out.closed
    assert st_after["donations_miss"] > st_before["donations_miss"], (st_before, st_after)
    assert st_after["donations_hit"] == st_before["donations_hit"], (st_before, st_after)
    # Pinned buffer values stay completely untouched even after donating `out`!
    _, _, vals_r_after, _ = read_versioned_cap(cap_ro)
    assert vals_r_after == [20.0, 60.0, 120.0, 200.0], vals_r_after
    # And out2 has the right result: [20*10+10, 60*20+20, 120*30+30, 200*40+40]
    _, _, o2_vals, _ = read_versioned_cap(out2.__dlpack__(max_version=(1, 0), copy=True))
    assert o2_vals == [210.0, 1220.0, 3630.0, 8040.0], o2_vals

    # Releasing a copy=False pin UNBLOCKS donation on the next donated call!
    cap_tmp = out2.__dlpack__(max_version=(1, 0), copy=False)
    del cap_tmp
    st_pre_hit = dev.stats()
    out3 = dev.kernel_affine_f32(dev.donate(out2), b)
    st_post_hit = dev.stats()
    assert st_post_hit["donations_hit"] > st_pre_hit["donations_hit"], (st_pre_hit, st_post_hit)

    # Keep cap_ro alive PAST dev.close() + ctx.close()!
    cap_ro_holder.append(cap_ro)

# Session AND its owned KtCtx are now CLOSED!
assert dev.closed

# Read values and destroy capsules on a SECOND thread!
thread_err = []
def worker():
    try:
        _, _, v1, _ = read_versioned_cap(cap_ro_holder[0])
        _, _, v2, _ = read_versioned_cap(cap_copy_holder[0])
        assert v1 == [20.0, 60.0, 120.0, 200.0], v1
        assert v2 == [20.0, 60.0, 120.0, 200.0], v2
        cap_ro_holder.clear()
        cap_copy_holder.clear()
    except BaseException as exc:
        thread_err.append(exc)

th = threading.Thread(target=worker)
th.start()
th.join()
assert not thread_err, thread_err

# Session mismatch rejection (both Python AND direct C ABI!)
with refkern.KerContext() as ctx:
    with ctx.device("reference") as s1, ctx.device("reference") as s2:
        t1 = s1.from_dlpack(TrackedCpuTensor([1.0, 2.0, 3.0, 4.0]))
        t2 = s2.from_dlpack(TrackedCpuTensor([5.0, 6.0, 7.0, 8.0]))
        # Python rejection
        try:
            s2.kernel_affine_f32(t1, t2)
            raise AssertionError("expected session mismatch rejection in Python")
        except refkern.KerError:
            pass
        # Direct C ABI rejection (bypassing Python wrapper check!)
        out_p = ctypes.c_void_p(0)
        st_k = ctx._lib.refkern_kernel_affine_f32(ctx._ctx, s2._sess, t1._ptr, t2._ptr, ctypes.byref(out_p))
        assert st_k == refkern.KT_STATUS_INVALID, st_k
        out_dlm = ctypes.c_void_p(0)
        st_e = ctx._lib.refkern_device_tensor_to_dlpack_versioned(ctx._ctx, s2._sess, t1._ptr, 1, ctypes.byref(out_dlm))
        assert st_e == refkern.KT_STATUS_INVALID, st_e
        out_h = ctypes.c_void_p(0)
        st_h = ctx._lib.refkern_device_tensor_to_host(ctx._ctx, s2._sess, t1._ptr, ctypes.byref(out_h))
        assert st_h == refkern.KT_STATUS_INVALID, st_h

# Unpinned "metal" returns explicit unavailable/unpinned error!
with refkern.KerContext() as ctx:
    try:
        ctx.device("metal")
        raise AssertionError("expected unpinned metal to fail")
    except refkern.KerError as e:
        msg = str(e).lower()
        assert ("unpinned" in msg or "unavailable" in msg), e

print("REF_DLPACK_PY_OK")
"#
    );
    let py_run = Command::new("python3")
        .env("KER_MEM_LIMIT_MB", "1024")
        .args(["-c", &py_script])
        .arg(&t.0)
        .output()
        .expect("python3 ref dlpack");
    assert!(
        py_run.status.success() && String::from_utf8_lossy(&py_run.stdout).contains("REF_DLPACK_PY_OK"),
        "python ref dlpack failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&py_run.stdout),
        String::from_utf8_lossy(&py_run.stderr)
    );

    // 3. Strict C11 ASan+UBSan embedder harness against `--shared --asan` (0 leaks!)
    let lib_asan = t.path(&format!("librefkern_asan.{}", dylib_ext()));
    let hdr_asan = t.path("refkern_asan.h");
    let ba = run_ker(
        &t.0,
        &[
            "build",
            "--shared",
            "--asan",
            "-o",
            lib_asan.to_str().unwrap(),
            "--emit-header",
            hdr_asan.to_str().unwrap(),
            "refkern.ker",
        ],
    );
    assert!(
        ba.status.success(),
        "ker build --shared --asan failed:\n{}",
        String::from_utf8_lossy(&ba.stderr)
    );

    let harness_c = t.write(
        "harness_ref_asan.c",
        r#"#include "refkern_asan.h"
#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    DLManagedTensorVersioned dlm;
    float data[4];
    int64_t shape[1];
    int64_t strides[1];
    _Atomic int *del_count;
} ForeignCpu;

static void foreign_del(DLManagedTensorVersioned *self) {
    ForeignCpu *f = (ForeignCpu *)self->manager_ctx;
    atomic_fetch_add(f->del_count, 1);
    free(f);
}

static DLManagedTensorVersioned *make_cpu(const float v[4], _Atomic int *cnt) {
    ForeignCpu *f = (ForeignCpu *)calloc(1, sizeof *f);
    assert(f != NULL);
    for (int i = 0; i < 4; i++) f->data[i] = v[i];
    f->shape[0] = 4;
    f->strides[0] = 1;
    f->del_count = cnt;
    f->dlm.version.major = 1u;
    f->dlm.version.minor = 0u;
    f->dlm.manager_ctx = f;
    f->dlm.deleter = foreign_del;
    f->dlm.dl_tensor.data = f->data;
    f->dlm.dl_tensor.device.device_type = kDLCPU;
    f->dlm.dl_tensor.device.device_id = 0;
    f->dlm.dl_tensor.ndim = 1;
    f->dlm.dl_tensor.dtype = (DLDataType){ (uint8_t)kDLFloat, 32u, 1u };
    f->dlm.dl_tensor.shape = f->shape;
    f->dlm.dl_tensor.strides = f->strides;
    return &f->dlm;
}

typedef struct {
    DLManagedTensorVersioned dlm;
    float *one_float;
    int64_t shape[1];
    int64_t strides[1];
    _Atomic int *del_count;
} ShortCpu;

static void short_cpu_del(DLManagedTensorVersioned *self) {
    ShortCpu *s = (ShortCpu *)self->manager_ctx;
    atomic_fetch_add(s->del_count, 1);
    free(s->one_float);
    free(s);
}

static DLManagedTensorVersioned *make_cpu_short_lying(_Atomic int *cnt, int64_t stride0) {
    ShortCpu *s = (ShortCpu *)calloc(1, sizeof *s);
    assert(s != NULL);
    s->one_float = (float *)malloc(sizeof(float));
    assert(s->one_float != NULL);
    *s->one_float = 7.0f;
    s->shape[0] = 4;
    s->strides[0] = stride0;
    s->del_count = cnt;
    s->dlm.version.major = 1u;
    s->dlm.version.minor = 0u;
    s->dlm.manager_ctx = s;
    s->dlm.deleter = short_cpu_del;
    s->dlm.dl_tensor.data = s->one_float;
    s->dlm.dl_tensor.device.device_type = kDLCPU;
    s->dlm.dl_tensor.device.device_id = 0;
    s->dlm.dl_tensor.ndim = 1;
    s->dlm.dl_tensor.dtype = (DLDataType){ (uint8_t)kDLFloat, 32u, 1u };
    s->dlm.dl_tensor.shape = s->shape;
    s->dlm.dl_tensor.strides = s->strides;
    return &s->dlm;
}

typedef struct {
    DLManagedTensorVersioned *ro;
    DLManagedTensorVersioned *cp;
} ThreadCaps;

static void *release_thread(void *arg) {
    ThreadCaps *tc = (ThreadCaps *)arg;
    const float *r = (const float *)tc->ro->dl_tensor.data;
    const float *c = (const float *)tc->cp->dl_tensor.data;
    assert(r[0] == 20.0f && r[1] == 60.0f && r[2] == 120.0f && r[3] == 200.0f);
    assert(c[0] == 20.0f && c[1] == 60.0f && c[2] == 120.0f && c[3] == 200.0f);
    tc->ro->deleter(tc->ro);
    tc->cp->deleter(tc->cp);
    return NULL;
}

int main(void) {
    KtCtx *ctx1 = kt_ctx_new();
    KtCtx *ctx2 = kt_ctx_new();
    assert(ctx1 && ctx2);

    KtDeviceSessionHandle *s1 = NULL, *s2 = NULL;
    assert(refkern_asan_device_open(ctx1, "reference", &s1) == KT_STATUS_OK);
    assert(refkern_asan_device_open(ctx2, "reference", &s2) == KT_STATUS_OK);

    int32_t dt = 0, did = -1;
    assert(refkern_asan_device_dlpack_device(ctx1, s1, &dt, &did) == KT_STATUS_OK);
    assert(dt == (int32_t)kDLCPU && did == 0);

    _Atomic int dels = 0;
    const float va[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float vb[4] = {10.0f, 20.0f, 30.0f, 40.0f};
    KtDeviceTensorHandle *a = NULL, *b = NULL, *out = NULL;
    assert(refkern_asan_device_tensor_from_dlpack_versioned_bounded(ctx1, s1, make_cpu(va, &dels), 4u * sizeof(float), &a) == KT_STATUS_OK);
    assert(refkern_asan_device_tensor_from_dlpack_versioned_bounded(ctx1, s1, make_cpu(vb, &dels), 4u * sizeof(float), &b) == KT_STATUS_OK);
    assert(atomic_load(&dels) == 2);

    /* DB-2: 1-float heap allocation advertising 4 floats MUST be rejected without ASan overflow:
     * (a) bounded import with backing_bytes=4 vs nbytes=16,
     * (b) unbounded import with kDLCPU,
     * (c) negative stride even when backing_bytes is generous.
     * Every rejected import must invoke foreign deleter EXACTLY ONCE! */
    _Atomic int bad_dels = 0;
    KtDeviceTensorHandle *bad_t = NULL;
    assert(refkern_asan_device_tensor_from_dlpack_versioned_bounded(ctx1, s1, make_cpu_short_lying(&bad_dels, 1), sizeof(float), &bad_t) == KT_STATUS_INVALID);
    assert(bad_t == NULL && atomic_load(&bad_dels) == 1);
    assert(refkern_asan_device_tensor_from_dlpack_versioned(ctx1, s1, make_cpu_short_lying(&bad_dels, 1), &bad_t) == KT_STATUS_INVALID);
    assert(bad_t == NULL && atomic_load(&bad_dels) == 2);
    assert(refkern_asan_device_tensor_from_dlpack_versioned_bounded(ctx1, s1, make_cpu_short_lying(&bad_dels, -1), 1024u, &bad_t) == KT_STATUS_INVALID);
    assert(bad_t == NULL && atomic_load(&bad_dels) == 3);

    /* Session mismatch rejected cleanly */
    KtDeviceTensorHandle *bad_out = NULL;
    assert(refkern_asan_kernel_affine_f32(ctx2, s2, a, b, &bad_out) == KT_STATUS_INVALID);

    assert(refkern_asan_kernel_affine_f32(ctx1, s1, a, b, &out) == KT_STATUS_OK);
    DLManagedTensorVersioned *cap_ro = NULL, *cap_cp = NULL;
    assert(refkern_asan_device_tensor_to_dlpack_versioned(ctx1, s1, out, 0, &cap_ro) == KT_STATUS_OK);
    assert(refkern_asan_device_tensor_to_dlpack_versioned(ctx1, s1, out, 1, &cap_cp) == KT_STATUS_OK);
    assert((cap_ro->flags & DLPACK_FLAG_BITMASK_READ_ONLY) != 0);
    assert((cap_cp->flags & DLPACK_FLAG_BITMASK_IS_COPIED) != 0);

    /* Close tensors, sessions AND verify DB-3/F5 stale-session rejection (0 ASan UAF!) before ctx_free! */
    refkern_asan_device_tensor_drop(ctx1, a);
    refkern_asan_device_tensor_drop(ctx1, b);
    refkern_asan_device_tensor_drop(ctx1, out);
    refkern_asan_device_close(ctx1, s1);
    refkern_asan_device_close(ctx2, s2);
    assert(refkern_asan_device_dlpack_device(ctx1, s1, &dt, &did) == KT_STATUS_INVALID);
    assert(refkern_asan_device_dlpack_device(ctx1, NULL, &dt, &did) == KT_STATUS_INVALID);
    kt_ctx_free(ctx1);
    kt_ctx_free(ctx2);

    /* Read and release capsules from a second thread! */
    ThreadCaps tc = { cap_ro, cap_cp };
    pthread_t th;
    assert(pthread_create(&th, NULL, release_thread, &tc) == 0);
    assert(pthread_join(th, NULL) == 0);

    puts("REF_ASAN_HARNESS_OK");
    return 0;
}
"#,
    );

    let (cc_bin, cc_extra) = cc_cmd();
    let harness_bin = t.path("harness_ref_asan");
    let mut cmd = Command::new(&cc_bin);
    cmd.args(&cc_extra)
        .args([
            "-std=c11",
            "-O1",
            "-g",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsanitize=address,undefined",
            "-fno-sanitize-recover=all",
            "-I",
        ])
        .arg(&t.0)
        .arg(&harness_c)
        .arg(&lib_asan)
        .arg(format!("-Wl,-rpath,{}", t.0.display()))
        .arg("-lpthread")
        .arg("-o")
        .arg(&harness_bin);
    let comp = cmd.output().expect("compile ref ASan harness");
    assert!(
        comp.status.success(),
        "compile ref ASan harness failed:\n{}",
        String::from_utf8_lossy(&comp.stderr)
    );

    let hrun = Command::new(&harness_bin)
        .env("KER_MEM_LIMIT_MB", "1024")
        .output()
        .expect("run ref ASan harness");
    assert!(
        hrun.status.success() && String::from_utf8_lossy(&hrun.stdout).contains("REF_ASAN_HARNESS_OK"),
        "ref ASan harness failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&hrun.stdout),
        String::from_utf8_lossy(&hrun.stderr)
    );
}

// ===========================================================================
// Deliverable 2: LIVE Apple Silicon kDLMetal (device_type = 8) Round-Trip!
// ===========================================================================

#[cfg(target_os = "macos")]
#[test]
fn live_macos_kdlmetal_dlpack_python_and_c_asan() {
    // 1. Build fresh Metal plugin into an isolated temp dir & write verified ker.caps
    let t = Temp::new("kdlmetal");
    let plug_out = t.path("plugins_built");
    fs::create_dir_all(&plug_out).unwrap();
    fs::set_permissions(&plug_out, fs::Permissions::from_mode(0o700)).unwrap();

    let pb = Command::new("python3")
        .arg(repo_root().join("plugins/build_plugins.py"))
        .arg("--out")
        .arg(&plug_out)
        .output()
        .expect("build_plugins.py");
    assert!(
        pb.status.success(),
        "build_plugins.py failed:\n{}",
        String::from_utf8_lossy(&pb.stderr)
    );

    let metal_so = plug_out.join("libker_metal.dylib").canonicalize().unwrap();
    let metal_manifest = t.path("plugins_built/ker_metal.accel.toml");
    fs::copy(repo_root().join("plugins/ker_metal/ker_metal.accel.toml"), &metal_manifest).unwrap();
    fs::set_permissions(&metal_so, fs::Permissions::from_mode(0o644)).unwrap();
    fs::set_permissions(&metal_manifest, fs::Permissions::from_mode(0o644)).unwrap();

    let metal_sha = ker::sha256::sha256_hex(&fs::read(&metal_so).unwrap());
    let man_sha = ker::sha256::sha256_hex(&fs::read(&metal_manifest).unwrap());
    t.write(
        "ker.caps",
        &format!(
            "[device.metal]\n\
             plugin = \"{}\"\n\
             digest = \"sha256:{metal_sha}\"\n\
             manifest = \"{}\"\n\
             manifest_digest = \"sha256:{man_sha}\"\n\
             abi = 1\n\
             target = \"metal:0\"\n",
            metal_so.display(),
            metal_manifest.display(),
        ),
    );

    // 2. Write a pure @kernel module (ZERO Ker-side device::open!) and compile with --shared
    t.write(
        "metal_k.ker",
        r#"@kernel
pub total fn saxpy_f32(a: Tensor[F32, Fin[4]], b: Tensor[F32, Fin[4]]) -> Tensor[F32, Fin[4]] {
  a * b + b
}
"#,
    );

    let lib = t.path("libmetal_k.dylib");
    let hdr = t.path("metal_k.h");
    let py = t.path("metal_k.py");
    let b = run_ker(
        &t.0,
        &[
            "build",
            "--shared",
            "-o",
            lib.to_str().unwrap(),
            "--emit-header",
            hdr.to_str().unwrap(),
            "--emit-python",
            py.to_str().unwrap(),
            "metal_k.ker",
        ],
    );
    assert!(
        b.status.success(),
        "ker build --shared metal_k.ker failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&b.stdout),
        String::from_utf8_lossy(&b.stderr)
    );

    // 3. Compile tiny ObjC helper `.dylib` that allocates REAL `id<MTLBuffer>`s,
    //    wraps them as `kDLMetal` (device_type = 8) `DLManagedTensorVersioned*`,
    //    and reads back exported `kDLMetal` `id<MTLBuffer>` contents!
    let helper_m = t.write(
        "mtl_dlpack_helper.m",
        r#"#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal_k.h"
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    DLManagedTensorVersioned dlm;
    int64_t shape[1];
    int64_t strides[1];
    void *mtl_buf_retained;
    _Atomic int32_t *del_counter;
} MtlWrap;

static void mtl_wrap_deleter(DLManagedTensorVersioned *self) {
    if (!self) return;
    MtlWrap *w = (MtlWrap *)self->manager_ctx;
    if (!w) return;
    if (w->del_counter) {
        atomic_fetch_add_explicit(w->del_counter, 1, memory_order_acq_rel);
    }
    if (w->mtl_buf_retained) {
        @autoreleasepool {
            id<MTLBuffer> tmp = CFBridgingRelease(w->mtl_buf_retained);
            (void)tmp;
        }
    }
    free(w);
}

DLManagedTensorVersioned *mtl_make_f32_dlpack(const float *vals, int64_t n, int32_t *del_counter) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return NULL;
        NSUInteger nbytes = (NSUInteger)(n > 0 ? n : 1) * sizeof(float);
        id<MTLBuffer> mb = [dev newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
        if (!mb) return NULL;
        if (n > 0 && vals) {
            memcpy([mb contents], vals, (size_t)n * sizeof(float));
        }
        MtlWrap *w = (MtlWrap *)calloc(1u, sizeof *w);
        if (!w) return NULL;
        w->shape[0] = n;
        w->strides[0] = 1;
        w->mtl_buf_retained = (void *)CFBridgingRetain(mb);
        w->del_counter = (_Atomic int32_t *)del_counter;
        w->dlm.version.major = DLPACK_MAJOR_VERSION;
        w->dlm.version.minor = DLPACK_MINOR_VERSION;
        w->dlm.manager_ctx = w;
        w->dlm.deleter = mtl_wrap_deleter;
        w->dlm.flags = 0u;
        w->dlm.dl_tensor.data = w->mtl_buf_retained;
        w->dlm.dl_tensor.device.device_type = kDLMetal;
        w->dlm.dl_tensor.device.device_id = 0;
        w->dlm.dl_tensor.ndim = 1;
        w->dlm.dl_tensor.dtype = (DLDataType){ (uint8_t)kDLFloat, 32u, 1u };
        w->dlm.dl_tensor.shape = w->shape;
        w->dlm.dl_tensor.strides = w->strides;
        w->dlm.dl_tensor.byte_offset = 0u;
        return &w->dlm;
    }
}

int32_t mtl_read_f32_dlpack(const DLManagedTensorVersioned *dlm, float *out, int64_t n,
                            int32_t *out_dev_type, int32_t *out_dev_id, uint64_t *out_flags) {
    if (!dlm || !out) return -1;
    if (out_dev_type) *out_dev_type = (int32_t)dlm->dl_tensor.device.device_type;
    if (out_dev_id) *out_dev_id = dlm->dl_tensor.device.device_id;
    if (out_flags) *out_flags = dlm->flags;
    if (dlm->dl_tensor.device.device_type != kDLMetal) return -2;
    @autoreleasepool {
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)dlm->dl_tensor.data;
        if (!mb) return -3;
        NSUInteger want = (NSUInteger)n * sizeof(float);
        if (dlm->dl_tensor.byte_offset + want > [mb length]) return -4;
        const uint8_t *base = (const uint8_t *)[mb contents] + dlm->dl_tensor.byte_offset;
        memcpy(out, base, (size_t)want);
        return 0;
    }
}
"#,
    );
    let helper_dylib = t.path("libmtl_dlpack_helper.dylib");
    let ch = Command::new("clang")
        .args([
            "-fobjc-arc",
            "-shared",
            "-fPIC",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
        ])
        .arg(&t.0)
        .arg(&helper_m)
        .args(["-framework", "Foundation", "-framework", "Metal", "-o"])
        .arg(&helper_dylib)
        .output()
        .expect("compile mtl_dlpack_helper.dylib");
    assert!(
        ch.status.success(),
        "compile mtl_dlpack_helper.dylib failed:\n{}",
        String::from_utf8_lossy(&ch.stderr)
    );

    // 4. Drive Python KerDeviceSession on REAL Apple Silicon Metal GPU (`kDLMetal = 8`)!
    let py_script = r#"
import ctypes, sys, threading
sys.path.insert(0, sys.argv[1])
import metal_k

helper = ctypes.CDLL(sys.argv[2])
helper.mtl_make_f32_dlpack.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int64, ctypes.POINTER(ctypes.c_int32)]
helper.mtl_make_f32_dlpack.restype = ctypes.c_void_p
helper.mtl_read_f32_dlpack.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_uint64),
]
helper.mtl_read_f32_dlpack.restype = ctypes.c_int32

class RealMetalProducer:
    def __init__(self, vals):
        self._arr = (ctypes.c_float * len(vals))(*vals)
        self._n = len(vals)
        self.del_counter = ctypes.c_int32(0)
        self.saw_dl_device = None
        self.saw_max_version = None

    def __dlpack_device__(self):
        return (metal_k.K_DL_METAL, 0)

    def __dlpack__(self, stream=None, *, max_version=None, dl_device=None, copy=None):
        self.saw_max_version = max_version
        self.saw_dl_device = dl_device
        # MUST request Metal (8, 0) directly with ZERO CPU fallback!
        assert dl_device == (metal_k.K_DL_METAL, 0), f"unexpected dl_device={dl_device}"
        assert max_version == (1, 0), f"unexpected max_version={max_version}"
        dlm_ptr = helper.mtl_make_f32_dlpack(self._arr, self._n, ctypes.byref(self.del_counter))
        assert dlm_ptr, "mtl_make_f32_dlpack failed"
        return metal_k._PyCapsule_New(dlm_ptr, b"dltensor_versioned", None)

def read_metal_cap(cap):
    ptr = metal_k._PyCapsule_GetPointer_obj(cap, b"dltensor_versioned")
    assert ptr
    out = (ctypes.c_float * 4)()
    dt = ctypes.c_int32(0)
    did = ctypes.c_int32(-1)
    flags = ctypes.c_uint64(0)
    rc = helper.mtl_read_f32_dlpack(ptr, out, 4, ctypes.byref(dt), ctypes.byref(did), ctypes.byref(flags))
    assert rc == 0, f"mtl_read_f32_dlpack failed: {rc}"
    return (int(dt.value), int(did.value)), int(flags.value), [float(out[i]) for i in range(4)]

cap_ro_holder = []
cap_copy_holder = []

with metal_k.device("metal") as dev:
    assert dev.dlpack_device == (metal_k.K_DL_METAL, 0) == (8, 0), dev.dlpack_device
    assert "metal" in dev.info().lower(), dev.info()

    pa = RealMetalProducer([1.0, 2.0, 3.0, 4.0])
    pb = RealMetalProducer([10.0, 20.0, 30.0, 40.0])
    da = dev.from_dlpack(pa)
    db = dev.from_dlpack(pb)
    assert pa.del_counter.value == 1, pa.del_counter.value
    assert pb.del_counter.value == 1, pb.del_counter.value
    assert da.__dlpack_device__() == (8, 0)
    assert db.__dlpack_device__() == (8, 0)

    # Execute Metal @kernel on Apple Silicon GPU!
    out = dev.kernel_saxpy_f32(da, db)
    assert out.__dlpack_device__() == (8, 0)

    # Default export (copy=None -> copy=True): kDLMetal (8, 0), IS_COPIED, exact GPU result!
    cap_copy = out.__dlpack__(max_version=(1, 0))
    dt_c, flags_c, vals_c = read_metal_cap(cap_copy)
    assert dt_c == (8, 0), dt_c
    assert (flags_c & metal_k.DLPACK_FLAG_BITMASK_IS_COPIED) != 0, flags_c
    assert vals_c == [20.0, 60.0, 120.0, 200.0], vals_c
    cap_copy_holder.append(cap_copy)

    # Single-consume capsule check on kDLMetal (OS-bounded [MTLBuffer length] accepts raw capsule once!)
    metal_once_cap = out.__dlpack__(max_version=(1, 0), copy=True)
    reimp_m = dev.from_dlpack(metal_once_cap)
    assert reimp_m.__dlpack_device__() == (8, 0) and reimp_m.shape == (4,)
    try:
        dev.from_dlpack(metal_once_cap)
        raise AssertionError("expected single-consume rejection on Metal capsule")
    except metal_k.KerError as e:
        assert "already been consumed" in str(e), e

    # Pinned zero-copy export (copy=False): kDLMetal (8, 0), READ_ONLY, blocks donation!
    cap_ro = out.__dlpack__(max_version=(1, 0), copy=False)
    dt_r, flags_r, vals_r = read_metal_cap(cap_ro)
    assert dt_r == (8, 0), dt_r
    assert (flags_r & metal_k.DLPACK_FLAG_BITMASK_READ_ONLY) != 0, flags_r
    assert vals_r == [20.0, 60.0, 120.0, 200.0], vals_r

    st0 = dev.stats()
    out2 = dev.kernel_saxpy_f32(dev.donate(out), db)
    st1 = dev.stats()
    assert out.closed
    assert st1["donations_miss"] > st0["donations_miss"], (st0, st1)
    assert st1["donations_hit"] == st0["donations_hit"], (st0, st1)
    # Pinned Metal buffer STILL intact!
    _, _, vals_r_after = read_metal_cap(cap_ro)
    assert vals_r_after == [20.0, 60.0, 120.0, 200.0], vals_r_after
    # GPU result of second run exact: [210, 1220, 3630, 8040]
    _, _, vals_o2 = read_metal_cap(out2.__dlpack__(max_version=(1, 0)))
    assert vals_o2 == [210.0, 1220.0, 3630.0, 8040.0], vals_o2

    # Unpinned donation succeeds on Metal GPU!
    cap_tmp = out2.__dlpack__(max_version=(1, 0), copy=False)
    del cap_tmp
    st2 = dev.stats()
    out3 = dev.kernel_saxpy_f32(dev.donate(out2), db)
    st3 = dev.stats()
    assert st3["donations_hit"] > st2["donations_hit"], (st2, st3)

    # Host download works too
    h = out3.to_host()
    assert h.shape == (4,) and h.dtype == "float32"

    # Keep capsules alive PAST dev.close() + ctx.close()!
    cap_ro_holder.append(cap_ro)

assert dev.closed

# Verify values and release Metal capsules from a SECOND thread after sess + ctx closed!
errs = []
def worker():
    try:
        dt1, _, v1 = read_metal_cap(cap_ro_holder[0])
        dt2, _, v2 = read_metal_cap(cap_copy_holder[0])
        assert dt1 == (8, 0) and v1 == [20.0, 60.0, 120.0, 200.0], (dt1, v1)
        assert dt2 == (8, 0) and v2 == [20.0, 60.0, 120.0, 200.0], (dt2, v2)
        cap_ro_holder.clear()
        cap_copy_holder.clear()
    except BaseException as exc:
        errs.append(exc)

th = threading.Thread(target=worker)
th.start()
th.join()
assert not errs, errs

print("LIVE_KDLMETAL_PY_OK")
"#;
    let py_run = Command::new("python3")
        .env("KER_MEM_LIMIT_MB", "1024")
        .args(["-c", py_script])
        .arg(&t.0)
        .arg(&helper_dylib)
        .output()
        .expect("python3 live kDLMetal");
    assert!(
        py_run.status.success() && String::from_utf8_lossy(&py_run.stdout).contains("LIVE_KDLMETAL_PY_OK"),
        "live kDLMetal python test failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&py_run.stdout),
        String::from_utf8_lossy(&py_run.stderr)
    );

    // 5. Strict ASan+UBSan C/ObjC embedder harness against `--shared --asan` proving 0 ASan leaks on Metal!
    let lib_asan = t.path("libmetal_k_asan.dylib");
    let hdr_asan = t.path("metal_k_asan.h");
    let ba = run_ker(
        &t.0,
        &[
            "build",
            "--shared",
            "--asan",
            "-o",
            lib_asan.to_str().unwrap(),
            "--emit-header",
            hdr_asan.to_str().unwrap(),
            "metal_k.ker",
        ],
    );
    assert!(
        ba.status.success(),
        "ker build --shared --asan metal_k.ker failed:\n{}",
        String::from_utf8_lossy(&ba.stderr)
    );

    let harness_m = t.write(
        "harness_metal_asan.m",
        r#"#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal_k_asan.h"
#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    DLManagedTensorVersioned dlm;
    int64_t shape[1];
    int64_t strides[1];
    void *mtl_buf_retained;
    _Atomic int32_t *dels;
} MtlIn;

static void mtl_in_del(DLManagedTensorVersioned *self) {
    MtlIn *w = (MtlIn *)self->manager_ctx;
    atomic_fetch_add(w->dels, 1);
    @autoreleasepool {
        id<MTLBuffer> tmp = CFBridgingRelease(w->mtl_buf_retained);
        (void)tmp;
    }
    free(w);
}

static DLManagedTensorVersioned *make_mtl(id<MTLDevice> dev, const float v[4], _Atomic int32_t *dels) {
    id<MTLBuffer> mb = [dev newBufferWithLength:4 * sizeof(float) options:MTLResourceStorageModeShared];
    assert(mb != nil);
    memcpy([mb contents], v, 4 * sizeof(float));
    MtlIn *w = (MtlIn *)calloc(1u, sizeof *w);
    assert(w != NULL);
    w->shape[0] = 4;
    w->strides[0] = 1;
    w->mtl_buf_retained = (void *)CFBridgingRetain(mb);
    w->dels = dels;
    w->dlm.version = (DLPackVersion){ 1u, 0u };
    w->dlm.manager_ctx = w;
    w->dlm.deleter = mtl_in_del;
    w->dlm.dl_tensor.data = w->mtl_buf_retained;
    w->dlm.dl_tensor.device = (DLDevice){ kDLMetal, 0 };
    w->dlm.dl_tensor.ndim = 1;
    w->dlm.dl_tensor.dtype = (DLDataType){ (uint8_t)kDLFloat, 32u, 1u };
    w->dlm.dl_tensor.shape = w->shape;
    w->dlm.dl_tensor.strides = w->strides;
    return &w->dlm;
}

typedef struct {
    DLManagedTensorVersioned dlm;
    float *one_float;
    int64_t shape[1];
    int64_t strides[1];
    _Atomic int32_t *dels;
} CpuShortIn;

static void cpu_short_in_del(DLManagedTensorVersioned *self) {
    CpuShortIn *w = (CpuShortIn *)self->manager_ctx;
    atomic_fetch_add(w->dels, 1);
    free(w->one_float);
    free(w);
}

static DLManagedTensorVersioned *make_cpu_short_in(_Atomic int32_t *dels) {
    CpuShortIn *w = (CpuShortIn *)calloc(1u, sizeof *w);
    assert(w != NULL);
    w->one_float = (float *)malloc(sizeof(float));
    assert(w->one_float != NULL);
    *w->one_float = 3.0f;
    w->shape[0] = 4;
    w->strides[0] = 1;
    w->dels = dels;
    w->dlm.version = (DLPackVersion){ 1u, 0u };
    w->dlm.manager_ctx = w;
    w->dlm.deleter = cpu_short_in_del;
    w->dlm.dl_tensor.data = w->one_float;
    w->dlm.dl_tensor.device = (DLDevice){ kDLCPU, 0 };
    w->dlm.dl_tensor.ndim = 1;
    w->dlm.dl_tensor.dtype = (DLDataType){ (uint8_t)kDLFloat, 32u, 1u };
    w->dlm.dl_tensor.shape = w->shape;
    w->dlm.dl_tensor.strides = w->strides;
    return &w->dlm;
}

static DLManagedTensorVersioned *make_mtl_custom(id<MTLDevice> dev, NSUInteger buf_bytes, int64_t dim0, int64_t stride0, _Atomic int32_t *dels) {
    id<MTLBuffer> mb = [dev newBufferWithLength:buf_bytes options:MTLResourceStorageModeShared];
    assert(mb != nil);
    MtlIn *w = (MtlIn *)calloc(1u, sizeof *w);
    assert(w != NULL);
    w->shape[0] = dim0;
    w->strides[0] = stride0;
    w->mtl_buf_retained = (void *)CFBridgingRetain(mb);
    w->dels = dels;
    w->dlm.version = (DLPackVersion){ 1u, 0u };
    w->dlm.manager_ctx = w;
    w->dlm.deleter = mtl_in_del;
    w->dlm.dl_tensor.data = w->mtl_buf_retained;
    w->dlm.dl_tensor.device = (DLDevice){ kDLMetal, 0 };
    w->dlm.dl_tensor.ndim = 1;
    w->dlm.dl_tensor.dtype = (DLDataType){ (uint8_t)kDLFloat, 32u, 1u };
    w->dlm.dl_tensor.shape = w->shape;
    w->dlm.dl_tensor.strides = w->strides;
    return &w->dlm;
}

typedef struct {
    DLManagedTensorVersioned *ro;
    DLManagedTensorVersioned *cp;
} MetalCaps;

static void *metal_release_thread(void *arg) {
    MetalCaps *mc = (MetalCaps *)arg;
    @autoreleasepool {
        assert(mc->ro->dl_tensor.device.device_type == kDLMetal);
        assert(mc->cp->dl_tensor.device.device_type == kDLMetal);
        id<MTLBuffer> mb_r = (__bridge id<MTLBuffer>)mc->ro->dl_tensor.data;
        id<MTLBuffer> mb_c = (__bridge id<MTLBuffer>)mc->cp->dl_tensor.data;
        const float *r = (const float *)[mb_r contents];
        const float *c = (const float *)[mb_c contents];
        assert(r[0] == 20.0f && r[1] == 60.0f && r[2] == 120.0f && r[3] == 200.0f);
        assert(c[0] == 20.0f && c[1] == 60.0f && c[2] == 120.0f && c[3] == 200.0f);
        mc->ro->deleter(mc->ro);
        mc->cp->deleter(mc->cp);
    }
    return NULL;
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> mdev = MTLCreateSystemDefaultDevice();
        assert(mdev != nil);

        KtCtx *ctx = kt_ctx_new();
        assert(ctx != NULL);
        KtDeviceSessionHandle *sess = NULL;
        assert(metal_k_asan_device_open(ctx, "metal", &sess) == KT_STATUS_OK);

        int32_t dt = 0, did = -1;
        assert(metal_k_asan_device_dlpack_device(ctx, sess, &dt, &did) == KT_STATUS_OK);
        assert(dt == (int32_t)kDLMetal && did == 0);

        _Atomic int32_t dels = 0;
        const float va[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        const float vb[4] = {10.0f, 20.0f, 30.0f, 40.0f};
        KtDeviceTensorHandle *a = NULL, *b = NULL, *out = NULL;
        assert(metal_k_asan_device_tensor_from_dlpack_versioned(ctx, sess, make_mtl(mdev, va, &dels), &a) == KT_STATUS_OK);
        assert(metal_k_asan_device_tensor_from_dlpack_versioned(ctx, sess, make_mtl(mdev, vb, &dels), &b) == KT_STATUS_OK);
        assert(atomic_load(&dels) == 2);

        /* DB-2 on Metal: reject under-sized kDLCPU (bounded & unbounded), under-sized kDLMetal, and negative-stride kDLMetal! */
        _Atomic int32_t bad_dels = 0;
        KtDeviceTensorHandle *bad_t = NULL;
        assert(metal_k_asan_device_tensor_from_dlpack_versioned_bounded(ctx, sess, make_cpu_short_in(&bad_dels), sizeof(float), &bad_t) == KT_STATUS_INVALID);
        assert(bad_t == NULL && atomic_load(&bad_dels) == 1);
        assert(metal_k_asan_device_tensor_from_dlpack_versioned(ctx, sess, make_cpu_short_in(&bad_dels), &bad_t) == KT_STATUS_INVALID);
        assert(bad_t == NULL && atomic_load(&bad_dels) == 2);
        assert(metal_k_asan_device_tensor_from_dlpack_versioned(ctx, sess, make_mtl_custom(mdev, sizeof(float), 4, 1, &bad_dels), &bad_t) == KT_STATUS_INVALID);
        assert(bad_t == NULL && atomic_load(&bad_dels) == 3);
        assert(metal_k_asan_device_tensor_from_dlpack_versioned(ctx, sess, make_mtl_custom(mdev, 16u, 4, -1, &bad_dels), &bad_t) == KT_STATUS_INVALID);
        assert(bad_t == NULL && atomic_load(&bad_dels) == 4);

        assert(metal_k_asan_kernel_saxpy_f32(ctx, sess, a, b, &out) == KT_STATUS_OK);
        DLManagedTensorVersioned *cap_ro = NULL, *cap_cp = NULL;
        assert(metal_k_asan_device_tensor_to_dlpack_versioned(ctx, sess, out, 0, &cap_ro) == KT_STATUS_OK);
        assert(metal_k_asan_device_tensor_to_dlpack_versioned(ctx, sess, out, 1, &cap_cp) == KT_STATUS_OK);

        /* Close tensors & session, verify DB-3/F5 stale-session rejection (0 ASan UAF!), then free ctx! */
        metal_k_asan_device_tensor_drop(ctx, a);
        metal_k_asan_device_tensor_drop(ctx, b);
        metal_k_asan_device_tensor_drop(ctx, out);
        metal_k_asan_device_close(ctx, sess);
        assert(metal_k_asan_device_dlpack_device(ctx, sess, &dt, &did) == KT_STATUS_INVALID);
        kt_ctx_free(ctx);

        /* Verify values and destroy Metal capsules from a second thread! */
        MetalCaps mc = { cap_ro, cap_cp };
        pthread_t th;
        assert(pthread_create(&th, NULL, metal_release_thread, &mc) == 0);
        assert(pthread_join(th, NULL) == 0);
    }
    puts("METAL_ASAN_HARNESS_OK");
    return 0;
}
"#,
    );
    let harness_bin = t.path("harness_metal_asan");
    let cm = Command::new("clang")
        .args([
            "-fobjc-arc",
            "-O1",
            "-g",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsanitize=address,undefined",
            "-fno-sanitize-recover=all",
            "-I",
        ])
        .arg(&t.0)
        .arg(&harness_m)
        .arg(&lib_asan)
        .arg(format!("-Wl,-rpath,{}", t.0.display()))
        .args(["-framework", "Foundation", "-framework", "Metal", "-lpthread", "-o"])
        .arg(&harness_bin)
        .output()
        .expect("compile metal ASan harness");
    assert!(
        cm.status.success(),
        "compile metal ASan harness failed:\n{}",
        String::from_utf8_lossy(&cm.stderr)
    );

    let mrun = Command::new(&harness_bin)
        .env("KER_MEM_LIMIT_MB", "1024")
        .output()
        .expect("run metal ASan harness");
    assert!(
        mrun.status.success() && String::from_utf8_lossy(&mrun.stdout).contains("METAL_ASAN_HARNESS_OK"),
        "metal ASan harness failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&mrun.stdout),
        String::from_utf8_lossy(&mrun.stderr)
    );
}
