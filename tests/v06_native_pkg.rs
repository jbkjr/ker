//! v0.6 Wave 6-1C: declarative `[native]` C packaging, end to end.
//!
//! An `app` depends on `c_math`, whose `[native]` table ships
//! `csrc/fast_add.c`. The C file carries a constructor that prints a
//! banner, so the binary's output proves the object was linked in. The
//! test shows that the build refuses C code until `ker.caps` grants
//! `NativeFFI` for the package's exact digest; that a granted build
//! compiles a content-addressed `fast_add-<key>.o`, links it, and reuses it
//! while nothing changes; that editing the C file invalidates the grant, the
//! lock and the object (a new review, a new object, the new code running);
//! and that `[native]` paths escaping the package, symlinked sources and
//! flag-shaped libraries are all refused.

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use common::BuiltCommandExt;

use ker::native::NativeOptions;
use ker::pkg::kiface::{native_audit, BuildCoordinator, Kiface, NativeWorkspaceBuild};
use ker::pkg::lock::{resolve_workspace, Lockfile, ResolveOptions};
use ker::pkg::PkgError;

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("ker-v06-native-{}-{}-{}", tag, std::process::id(), n));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p.canonicalize().unwrap())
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

const FAST_ADD_C: &str = r#"#include <stdio.h>

long ker_fast_add(long a, long b) { return a + b; }

__attribute__((constructor)) static void ker_fast_add_banner(void) {
    printf("fast_add v1 linked\n");
    fflush(stdout);
}
"#;

const APP_MAIN: &str = "use c_math\n\nfn main() -> () ! Console {\n  let s = c_math::add(2, 3)\n  println(\"sum={s}\")\n}\n";

fn c_math_manifest(native: &str) -> String {
    format!("[package]\nname = \"c_math\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[native]\n{native}\n")
}

/// `app` → `c_math` with the given `[native]` body.
fn workspace(tag: &str, native: &str) -> TempDir {
    let t = TempDir::new(tag);
    t.write("c_math/ker.toml", &c_math_manifest(native));
    t.write("c_math/src/lib.ker", "pub fn add(a: Int, b: Int) -> Int { a + b }\n");
    t.write("c_math/csrc/fast_add.c", FAST_ADD_C);
    t.write("app/ker.toml", "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\nc_math = { path = \"../c_math\" }\n");
    t.write("app/src/main.ker", APP_MAIN);
    t
}

fn opts(t: &TempDir) -> NativeOptions {
    NativeOptions { output: t.0.join("app-bin"), opt_level: 1, ..NativeOptions::default() }
}

fn build(t: &TempDir) -> Result<(BuildCoordinator, NativeWorkspaceBuild), PkgError> {
    let mut co = BuildCoordinator::new(&t.0.join("app/target"));
    let nb = co.build_native(&t.0.join("app"), &opts(t))?;
    Ok((co, nb))
}

fn c_math_digest(t: &TempDir) -> String {
    resolve_workspace(&t.0.join("app"), &ResolveOptions::default()).unwrap().packages["c_math"].digest.clone()
}

fn grant(t: &TempDir, caps: &str) {
    t.write("app/ker.caps", &format!("[grant.c_math]\ndigest = \"{}\"\ncaps = [{}]\n", c_math_digest(t), caps));
}

fn write_lock(t: &TempDir) {
    resolve_workspace(&t.0.join("app"), &ResolveOptions::default()).unwrap().to_lockfile().write(&t.0.join("app")).unwrap();
}

fn objects_under(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|x| x == "o") && p.file_name().is_some_and(|n| n.to_string_lossy().contains("fast_add-")) {
                out.push(p);
            }
        }
    }
    out
}

fn run(bin: &Path) -> String {
    let o = Command::new(bin).output_built().unwrap();
    assert!(o.status.success(), "{} failed: {}", bin.display(), String::from_utf8_lossy(&o.stderr));
    String::from_utf8(o.stdout).unwrap()
}

#[test]
fn a_native_c_package_needs_a_grant_links_its_object_and_rebuilds_on_edit() {
    let t = workspace("e2e", "c_sources = [\"csrc/fast_add.c\"]");
    let target = t.0.join("app/target");

    // 1. No grant: refused before any C is compiled.
    let Err(e) = build(&t) else { panic!("built C code without a NativeFFI grant") };
    assert_eq!(e.code, "E_CAPS_UNGRANTED", "{e:?}");
    assert!(e.message.contains("NativeFFI") && e.message.contains("c_math"), "{}", e.message);
    assert!(objects_under(&target).is_empty(), "compiled C before the grant");
    let audit = native_audit(&t.0.join("app"), &ResolveOptions::default()).unwrap();
    assert_eq!(audit.len(), 1);
    assert_eq!((audit[0].package.as_str(), audit[0].granted, audit[0].root), ("c_math", false, false));
    assert_eq!(audit[0].native.c_sources[0].0, "csrc/fast_add.c");
    let audit_json = audit[0].to_json().to_compact();
    assert!(audit_json.contains("\"capability\":\"NativeFFI\"") && audit_json.contains("\"granted\":false"), "{audit_json}");

    // A grant without NativeFFI is not enough either.
    grant(&t, "");
    assert_eq!(build(&t).err().map(|e| e.code), Some("E_CAPS_UNGRANTED"));

    // 2. Granted: one content-addressed object, linked into the binary.
    grant(&t, "\"NativeFFI\"");
    write_lock(&t);
    let lock = std::fs::read_to_string(t.0.join("app/ker.lock")).unwrap();
    assert!(lock.contains("native_digest = \"sha256:"), "{lock}");
    let (co, nb) = build(&t).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(nb.native_c.len(), 1);
    let v1 = nb.native_c[0].objects[0].clone();
    assert!(v1.compiled && v1.object_path.is_file());
    let v1_name = v1.object_path.file_name().unwrap().to_string_lossy().to_string();
    // `<path with / flattened>-<key16>.o`: same-stem sources in different
    // directories never share an object.
    assert!(v1_name.starts_with("csrc_fast_add-") && v1_name.ends_with(".o") && v1_name.len() == "csrc_fast_add-".len() + 16 + 2, "{v1_name}");
    assert_eq!(co.native_c_build_count("c_math"), 1);
    let bin = nb.binary.as_ref().expect("app has a main");
    assert!(bin.native_objects.contains(&v1.object_path), "{:?}", bin.native_objects);
    let out = run(&bin.binary_path);
    assert!(out.contains("fast_add v1 linked") && out.contains("sum=5"), "{out}");

    // The digest flows into .kiface and ker.lock; the audit sees the grant.
    let k = Kiface::read(&co.kiface_path("c_math")).unwrap();
    let native = k.native.clone().expect(".kiface records [native]");
    assert!(k.capabilities.iter().any(|c| c == "NativeFFI"));
    let locked = Lockfile::load(&t.0.join("app")).unwrap();
    let entry = &locked.packages["c_math"];
    assert_eq!(entry.native_digest.as_deref(), Some(native.digest.as_str()));
    assert!(native_audit(&t.0.join("app"), &ResolveOptions::default()).unwrap()[0].granted);

    // 3. Nothing changed: the object is reused, not recompiled.
    let (co, nb) = build(&t).unwrap();
    assert!(!nb.native_c[0].objects[0].compiled);
    assert_eq!(nb.native_c[0].objects[0].object_path, v1.object_path);
    assert_eq!(co.native_c_build_count("c_math"), 0);

    // 4. Edit the C file: the pinned grant and lock no longer match, so the
    //    edit must be reviewed again before it is compiled.
    t.write("c_math/csrc/fast_add.c", &FAST_ADD_C.replace("v1", "v2"));
    let Err(e) = build(&t) else { panic!("an edited C file built under the old grant") };
    assert!(e.code.starts_with("E_LOCK") || e.code == "E_CAPS_DIGEST_MISMATCH", "{e:?}");
    write_lock(&t);
    let Err(e) = build(&t) else { panic!("an edited C file built under the old grant") };
    assert_eq!(e.code, "E_CAPS_DIGEST_MISMATCH", "{e:?}");
    grant(&t, "\"NativeFFI\"");
    let (co, nb) = build(&t).unwrap_or_else(|e| panic!("{e:?}"));
    let v2 = &nb.native_c[0].objects[0];
    assert!(v2.compiled && v2.object_path != v1.object_path && v2.key != v1.key);
    assert_eq!(co.native_c_build_count("c_math"), 1);
    let out = run(&nb.binary.as_ref().unwrap().binary_path);
    assert!(out.contains("fast_add v2 linked") && !out.contains("v1"), "{out}");
    let k2 = Kiface::read(&co.kiface_path("c_math")).unwrap();
    assert_ne!(k2.native.unwrap().digest, native.digest);
}

#[test]
fn native_paths_symlinks_and_flag_libraries_are_refused() {
    // `../evil.c` climbs out of the package.
    let t = workspace("escape", "c_sources = [\"../evil.c\"]");
    t.write("evil.c", "int evil;\n");
    assert_eq!(build(&t).err().map(|e| e.code), Some("E_NATIVE_PATH_ESCAPE"));

    // An absolute path is no better.
    let t = workspace("absolute", "c_sources = [\"/etc/passwd.c\"]");
    assert_eq!(build(&t).err().map(|e| e.code), Some("E_NATIVE_PATH_ESCAPE"));

    // A symlinked C source, even one named in [native], never enters a
    // package tree.
    let t = workspace("symlink", "c_sources = [\"csrc/link.c\"]");
    t.write("outside/evil.c", "int evil;\n");
    std::os::unix::fs::symlink(t.0.join("outside/evil.c"), t.0.join("c_math/csrc/link.c")).unwrap();
    assert_eq!(build(&t).err().map(|e| e.code), Some("E_TREE_SYMLINK"));

    // Linker flags dressed as libraries.
    for lib in ["-Wl,--evil", "-lfoo", "m -Wl,-rpath", "../libevil"] {
        let t = workspace("flaglib", &format!("c_sources = [\"csrc/fast_add.c\"]\nlibs = [\"{lib}\"]"));
        assert_eq!(build(&t).err().map(|e| e.code), Some("E_NATIVE_INVALID_LIB"), "{lib}");
    }

    // Tool-command keys are not [native] keys at all.
    let t = workspace("cflags", "c_sources = [\"csrc/fast_add.c\"]\ncflags = [\"-O3\"]");
    assert_eq!(build(&t).err().map(|e| e.code), Some("E_NATIVE_EXEC_FORBIDDEN"));
}

#[test]
fn a_granted_plain_library_is_linked_with_dash_l() {
    // `libs = ["m"]` links libm with `-lm`; the C file calls into it.
    let t = workspace("libm", "c_sources = [\"csrc/fast_add.c\"]\nlibs = [\"m\"]");
    t.write("c_math/csrc/fast_add.c", "#include <math.h>\n#include <stdio.h>\n\nvolatile double ker_arg = 2.0;\n\n__attribute__((constructor)) static void banner(void) {\n    printf(\"sqrt=%.3f\\n\", sqrt(ker_arg));\n    fflush(stdout);\n}\n");
    grant(&t, "\"NativeFFI\"");
    let (_, nb) = build(&t).unwrap_or_else(|e| panic!("{e:?}"));
    let bin = nb.binary.unwrap();
    assert_eq!(bin.native_libs, vec!["m".to_string()]);
    let out = run(&bin.binary_path);
    assert!(out.contains("sqrt=1.414") && out.contains("sum=5"), "{out}");

    // A C compile error is reported, not ignored.
    t.write("c_math/csrc/fast_add.c", "this is not C\n");
    grant(&t, "\"NativeFFI\"");
    assert_eq!(build(&t).err().map(|e| e.code), Some("E_NATIVE_C_COMPILE"));
}

/// An error inside a macro is reported at the macro's use in the C source,
/// with its definition.
#[test]
fn a_c_error_names_the_macro_it_comes_from() {
    let t = workspace("cmacro", "c_sources = [\"csrc/fast_add.c\"]");
    t.write("c_math/csrc/fast_add.c", "#define BAD nonexistent_token\nint f(void);\nint f(void) { return BAD; }\n");
    grant(&t, "\"NativeFFI\"");
    let e = build(&t).err().expect("the C file does not compile");
    assert_eq!(e.code, "E_NATIVE_C_COMPILE");
    for text in ["nonexistent_token", "return BAD;", "#define BAD nonexistent_token"] {
        assert!(e.message.contains(text), "{}", e.message);
    }
}

/// A line is a directive only if it is one in the source. Text that a macro
/// produces is C, so a `#` or `%:` line made by one does not compile.
#[test]
fn text_that_a_macro_produces_is_not_a_directive() {
    let t = workspace("cdirective", "c_sources = [\"csrc/fast_add.c\"]");
    t.write("c_math/csrc/more.h", "#define MORE 1\n");
    for hash in ["#", "%:"] {
        for line in ["include \"more.h\"", "define MORE 1"] {
            let source = |start: &str| format!("#define HASH {hash}\n{start} {line}\nint f(void);\nint f(void) {{ return MORE; }}\n");
            t.write("c_math/csrc/fast_add.c", &source(hash));
            grant(&t, "\"NativeFFI\"");
            assert_eq!(build(&t).err().map(|e| (e.code, e.message)), None, "{hash} {line}");
            t.write("c_math/csrc/fast_add.c", &source("HASH"));
            grant(&t, "\"NativeFFI\"");
            assert_eq!(build(&t).err().map(|e| e.code), Some("E_NATIVE_C_COMPILE"), "{hash} {line}");
        }
    }
}

/// Run-time dispatch as C libraries write it: a function with a CPU feature
/// of its own (`i8mm` on arm64, `avx2` on x86-64), called only where a probe
/// finds the feature. Both paths compute 192, so the output says that the
/// file builds and its object runs; on any other CPU, or with a compiler
/// that does not know the feature, only the plain function is compiled.
#[test]
fn a_c_source_that_marks_a_function_with_a_cpu_feature_builds_and_runs() {
    let t = workspace("cpufeature", "c_sources = [\"csrc/fast_add.c\"]");
    t.write(
        "c_math/csrc/fast_add.c",
        r#"#include <stdio.h>
#include <stdint.h>

static int64_t dot_plain(int8_t n) { return 32 * 2 * (int64_t)n; }

#if defined(__clang__)
#define KNOWS_I8MM (__clang_major__ >= 13)
#else
#define KNOWS_I8MM (__GNUC__ >= 10)
#endif
#if defined(__aarch64__) && KNOWS_I8MM
#include <arm_neon.h>
#ifdef __clang__
__attribute__((noinline, target("i8mm")))
#else
__attribute__((noinline, target("+i8mm")))
#endif
static int64_t dot_wide(int8_t n) {
    return vaddvq_s32(vmmlaq_s32(vdupq_n_s32(0), vdupq_n_s8(n), vdupq_n_s8(2)));
}
#ifdef __APPLE__
#include <sys/sysctl.h>
static int has_wide(void) {
    int v = 0;
    size_t n = sizeof v;
    return sysctlbyname("hw.optional.arm.FEAT_I8MM", &v, &n, NULL, 0) == 0 && v;
}
#else
#include <sys/auxv.h>
static int has_wide(void) { return (getauxval(AT_HWCAP2) >> 13) & 1; }
#endif
#elif defined(__x86_64__)
#include <immintrin.h>
__attribute__((noinline, target("avx2")))
static int64_t dot_wide(int8_t n) {
    __m256i p = _mm256_mullo_epi16(_mm256_set1_epi16(n), _mm256_set1_epi16(4));
    int16_t v[16];
    _mm256_storeu_si256((__m256i *)v, p);
    int64_t sum = 0;
    for (int i = 0; i < 16; i++) sum += v[i];
    return sum;
}
static int has_wide(void) { return __builtin_cpu_supports("avx2"); }
#else
static int64_t dot_wide(int8_t n) { return dot_plain(n); }
static int has_wide(void) { return 0; }
#endif

volatile int8_t ker_arg = 3;

__attribute__((constructor)) static void banner(void) {
    printf("dot=%lld\n", (long long)(has_wide() ? dot_wide(ker_arg) : dot_plain(ker_arg)));
    fflush(stdout);
}
"#,
    );
    grant(&t, "\"NativeFFI\"");
    let (_, nb) = build(&t).unwrap_or_else(|e| panic!("{e:?}"));
    let out = run(&nb.binary.unwrap().binary_path);
    assert!(out.contains("dot=192") && out.contains("sum=5"), "{out}");
}
