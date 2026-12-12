//! v1.2 Wave 3 integration gate: language-level `extern "C"`, the
//! handle-table FFI runtime, the header prototype check and verified
//! `trust.ker`.
//!
//! Every scenario writes real packages to a temporary directory and drives
//! the `ker` binary (always under `KER_MEM_LIMIT_MB=1024`):
//!
//!  1. Marshaling across packages: every scalar, `Unit`, `String` (with an
//!     embedded NUL) and `Bytes` (empty, binary), `out` buffers, handles
//!     (`Option` ↔ NULL, Perceus drop, idempotent `ffi::close`), and the
//!     runtime traps (use after close, required NULL, bad `Bool`, `out`
//!     overflow, negative capacity).
//!  2. A trap after a handle exists drops it exactly once (ASan run, and a
//!     macOS `leaks --atExit` check with a leaking negative control).
//!  3. Compile-time rules: handle types are distinct and opaque,
//!     `E_EXTERN_NO_NATIVE`, `E_EXTERN_ABI`, `E_EXTERN_SYMBOL`,
//!     `E_EXTERN_DUPLICATE`, `E_EXTERN_TYPE`, the header check
//!     (`E_EXTERN_SIG_MISMATCH`, `E_EXTERN_NO_HEADER`) and `ker.caps`
//!     (`E_CAPS_UNGRANTED` for `NativeFFI` and `Foreign`).
//!  4. Cross-package re-export, generic specialization and latent closures.
//!  5. Warm and clean builds agree after editing C source, a header, an
//!     alias, a grant and `trust.ker`.
//!  6. `trust.ker`: certified `total` wrappers erase `Foreign` (audit still
//!     lists them), tampering is rejected, handles cannot be certified,
//!     `thread_safe` gates `par_map`, `@exact` refuses foreign code, `total`
//!     refuses uncertified externs, hermetic tests reach C only through
//!     certified wrappers (natively, cached), `itest`s run natively and are
//!     never cached.
//!  7. `ker audit` text and JSON report `Foreign` + `NativeFFI`.
//!  8. `--eval`, `--record`, `--replay` and the REPL refuse foreign code
//!     upfront (`E_EVAL_FOREIGN`, exit 2); plain `ker run` goes native.
//!  9. `ker fmt` round-trips extern blocks.
//! 10. macOS: a live OpenSSL 3 shim through `[native.macos] homebrew`.

use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use ker::pkg::lock::{resolve_workspace, ResolveOptions};

const KER: &str = env!("CARGO_BIN_EXE_ker");

static NEXT: AtomicU64 = AtomicU64::new(0);

struct Temp(PathBuf);

impl Temp {
    fn new(tag: &str) -> Self {
        let base = std::env::temp_dir().canonicalize().unwrap_or_else(|_| std::env::temp_dir());
        let p = base.join(format!("ker-v12-w3-{tag}-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Self(p.canonicalize().unwrap())
    }

    fn write(&self, rel: &str, text: &str) -> PathBuf {
        let p = self.0.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(&p, text).unwrap();
        p
    }

    fn read(&self, rel: &str) -> String {
        fs::read_to_string(self.0.join(rel)).unwrap()
    }

    fn path(&self, rel: &str) -> PathBuf {
        self.0.join(rel)
    }

    /// Replaces `from` (which must occur) by `to` in a file.
    fn edit(&self, rel: &str, from: &str, to: &str) {
        let s = self.read(rel);
        assert!(s.contains(from), "{rel} does not contain {from:?}:\n{s}");
        self.write(rel, &s.replacen(from, to, 1));
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct Run {
    code: i32,
    out: String,
    err: String,
}

impl Run {
    fn dump(&self) -> String {
        format!("exit {}\n--- stdout ---\n{}\n--- stderr ---\n{}", self.code, self.out, self.err)
    }

    #[track_caller]
    fn ok(&self) -> &Self {
        assert_eq!(self.code, 0, "expected success:\n{}", self.dump());
        self
    }

    /// Fails with exit code `code` and the error code `ecode`, which a
    /// package error prints as `error[E_X_Y]` and a source diagnostic as
    /// its title `-- X Y ---`.
    #[track_caller]
    fn fails(&self, code: i32, ecode: &str) -> &Self {
        assert_eq!(self.code, code, "expected exit {code} with {ecode}:\n{}", self.dump());
        assert!(self.has_code(ecode), "expected {ecode}:\n{}", self.dump());
        self
    }

    fn has_code(&self, ecode: &str) -> bool {
        let title = format!("-- {} -", ecode.trim_start_matches("E_").replace('_', " "));
        self.all().contains(ecode) || self.all().contains(&title)
    }

    #[track_caller]
    fn mentions(&self, needle: &str) -> &Self {
        assert!(self.all().contains(needle), "expected {needle:?}:\n{}", self.dump());
        self
    }

    fn all(&self) -> String {
        format!("{}{}", self.out, self.err)
    }

    /// How many lines of stderr are exactly `line`.
    fn err_lines(&self, line: &str) -> usize {
        self.err.lines().filter(|l| *l == line).count()
    }
}

fn ker(cwd: &Path, args: &[&str]) -> Run {
    ker_stdin(cwd, args, None)
}

fn ker_stdin(cwd: &Path, args: &[&str], input: Option<&str>) -> Run {
    let mut cmd = Command::new(KER);
    cmd.current_dir(cwd).env("KER_MEM_LIMIT_MB", "1024").args(args);
    cmd.stdin(if input.is_some() { Stdio::piped() } else { Stdio::null() });
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn().expect("spawn ker");
    if let Some(text) = input {
        child.stdin.take().unwrap().write_all(text.as_bytes()).unwrap();
    }
    let o = child.wait_with_output().expect("wait for ker");
    Run { code: o.status.code().unwrap_or(-1), out: String::from_utf8_lossy(&o.stdout).into_owned(), err: String::from_utf8_lossy(&o.stderr).into_owned() }
}

// ---------------------------------------------------------------------------
// Fixtures: the `c_math` package (C code behind `extern "C"`) and its clients

const CM_TOML: &str = r#"[package]
name = "c_math"
version = "0.1.0"
edition = "2026"

[native]
c_sources = ["csrc/cm.c"]
headers = ["csrc/cm.h"]
"#;

const CM_H: &str = r#"#ifndef CM_H
#define CM_H
#include <stddef.h>
#include <stdint.h>

int64_t cm_add(int64_t a, int64_t b);
int32_t cm_mul32(int32_t a, int32_t b);
int32_t cm_mul32_alt(int32_t a, int32_t b);
uint8_t cm_inc_u8(uint8_t x);
int64_t cm_mix(int8_t a, int16_t b, uint16_t c, uint32_t d, uint64_t e);
uint64_t cm_u64_top(void);
uint8_t cm_not(uint8_t b);
uint8_t cm_two(void);
double cm_half(double x);
float cm_twice_f32(float x);
void cm_note(int64_t x);
int64_t cm_noted(void);
int64_t cm_str_len(const uint8_t *p, size_t n);
int64_t cm_count_nul(const uint8_t *p, size_t n);
uint64_t cm_bytes_sum(const uint8_t *p, size_t n);
int32_t cm_fill(int64_t k, uint8_t *buf, size_t cap, size_t *out_len);
void cm_overfill(uint8_t *buf, size_t cap, size_t *out_len);
void *cm_counter_new(int64_t start);
void *cm_counter_maybe(int64_t start);
void *cm_null_counter(void);
int64_t cm_counter_bump(void *c);
void cm_counter_free(void *c);
int64_t cm_live(void);
int64_t cm_freed(void);
void *cm_other_new(void);
void cm_other_free(void *o);
void cm_leak(void);

#endif
"#;

const CM_C: &str = r#"#include "cm.h"
#include <stdio.h>
#include <stdlib.h>

static int64_t g_noted, g_live, g_freed;
void *volatile g_leak;

int64_t cm_add(int64_t a, int64_t b) { return a + b; }
int32_t cm_mul32(int32_t a, int32_t b) { return a * b; }
int32_t cm_mul32_alt(int32_t a, int32_t b) { return a * b + 1; }
uint8_t cm_inc_u8(uint8_t x) { return (uint8_t)(x + 1u); }
int64_t cm_mix(int8_t a, int16_t b, uint16_t c, uint32_t d, uint64_t e) {
    return (int64_t)a + (int64_t)b + (int64_t)c + (int64_t)d + (int64_t)e;
}
uint64_t cm_u64_top(void) { return UINT64_C(1) << 63; }
uint8_t cm_not(uint8_t b) { return (uint8_t)!b; }
uint8_t cm_two(void) { return 2; }
double cm_half(double x) { return x / 2.0; }
float cm_twice_f32(float x) { return x * 2.0f; }
void cm_note(int64_t x) { g_noted += x; }
int64_t cm_noted(void) { return g_noted; }
int64_t cm_str_len(const uint8_t *p, size_t n) { (void)p; return (int64_t)n; }
int64_t cm_count_nul(const uint8_t *p, size_t n) {
    int64_t k = 0;
    for (size_t i = 0; i < n; i++) k += p[i] == 0;
    return k;
}
uint64_t cm_bytes_sum(const uint8_t *p, size_t n) {
    uint64_t s = 0;
    for (size_t i = 0; i < n; i++) s += p[i];
    return s;
}
int32_t cm_fill(int64_t k, uint8_t *buf, size_t cap, size_t *out_len) {
    size_t n = (size_t)k < cap ? (size_t)k : cap;
    for (size_t i = 0; i < n; i++) buf[i] = (uint8_t)(0xF0u + i);
    *out_len = n;
    return (int32_t)n;
}
void cm_overfill(uint8_t *buf, size_t cap, size_t *out_len) {
    (void)buf;
    *out_len = cap + 1u;
}

typedef struct { int64_t v; } Counter;
void *cm_counter_new(int64_t start) {
    Counter *c = malloc(sizeof *c);
    if (!c) return NULL;
    c->v = start;
    g_live++;
    return c;
}
void *cm_counter_maybe(int64_t start) { return start < 0 ? NULL : cm_counter_new(start); }
void *cm_null_counter(void) { return NULL; }
int64_t cm_counter_bump(void *c) { return ++((Counter *)c)->v; }
void cm_counter_free(void *c) {
    g_live--;
    g_freed++;
    fprintf(stderr, "cm_counter_free %lld\n", (long long)((Counter *)c)->v);
    free(c);
}
int64_t cm_live(void) { return g_live; }
int64_t cm_freed(void) { return g_freed; }
void *cm_other_new(void) { return malloc(1); }
void cm_other_free(void *o) { free(o); }
void cm_leak(void) {
    g_leak = malloc(64);
    g_leak = NULL;
}
"#;

const CM_EXTERNS: &str = r#"pub extern "C" {
  type Counter drop cm_counter_free
  type Other drop cm_other_free
  fn cm_add(a: Int, b: Int) -> Int ! Foreign
  fn mul32(a: I32, b: I32) -> I32 = "cm_mul32" ! Foreign
  fn cm_inc_u8(x: U8) -> U8 ! Foreign
  fn cm_mix(a: I8, b: I16, c: U16, d: U32, e: U64) -> Int ! Foreign
  fn cm_u64_top() -> U64 ! Foreign
  fn cm_not(b: Bool) -> Bool ! Foreign
  fn cm_two() -> Bool ! Foreign
  fn cm_half(x: Float) -> Float ! Foreign
  fn cm_twice_f32(x: F32) -> F32 ! Foreign
  fn cm_note(x: Int) ! Foreign
  fn cm_noted() -> Int ! Foreign
  fn cm_str_len(s: String) -> Int ! Foreign
  fn cm_count_nul(s: String) -> Int ! Foreign
  fn cm_bytes_sum(b: Bytes) -> U64 ! Foreign
  fn cm_fill(k: Int, out buf: Bytes) -> I32 ! Foreign
  fn cm_overfill(out buf: Bytes) ! Foreign
  fn cm_counter_new(start: Int) -> Counter ! Foreign
  fn cm_counter_maybe(start: Int) -> Option[Counter] ! Foreign
  fn cm_null_counter() -> Counter ! Foreign
  fn cm_counter_bump(c: Counter) -> Int ! Foreign
  fn cm_live() -> Int ! Foreign
  fn cm_freed() -> Int ! Foreign
  fn cm_other_new() -> Other ! Foreign
  fn cm_leak() ! Foreign
}
"#;

const CM_WRAPPERS: &str = r#"
pub fn version() -> Int {
  3
}

pub fn add(a: Int, b: Int) -> Int ! {Foreign, Diverge} {
  cm_add(a, b)
}

pub fn adder(k: Int) -> (Int) -> Int ! {Foreign, Diverge} {
  fn(x) { cm_add(x, k) }
}

pub fn measure(x: a, f: (a) -> Int) -> Int ! {Foreign, Diverge} {
  cm_add(f(x), 1000)
}
"#;

/// The `total` wrappers `trust.ker` certifies (`certify_c_math`).
const CM_CERTIFIED: &str = r#"
pub total fn safe_add(a: Int, b: Int) -> Int {
  cm_add(a, b)
}

pub total fn fast_half(x: Float) -> Float {
  cm_half(x)
}
"#;

const FFI: &[&str] = &["NativeFFI", "Foreign"];

/// `c_math` with `extra` appended to its `src/lib.ker`.
fn write_c_math(t: &Temp, extra: &str) {
    t.write("c_math/ker.toml", CM_TOML);
    t.write("c_math/csrc/cm.h", CM_H);
    t.write("c_math/csrc/cm.c", CM_C);
    t.write("c_math/src/lib.ker", &format!("{CM_EXTERNS}{CM_WRAPPERS}{extra}"));
}

/// A binary package `rel` (named after its directory) depending on `deps`
/// (sibling path dependencies).
fn write_app(t: &Temp, rel: &str, deps: &[&str], main: &str) {
    let name = Path::new(rel).file_name().unwrap().to_str().unwrap();
    let mut toml = format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\n");
    for d in deps {
        toml.push_str(&format!("{d} = {{ path = \"../{d}\" }}\n"));
    }
    t.write(&format!("{rel}/ker.toml"), &toml);
    t.write(&format!("{rel}/src/main.ker"), main);
}

/// Writes `rel/ker.caps` granting each dependency its capabilities, pinned
/// to the dependency's current digest.
fn grant(t: &Temp, rel: &str, grants: &[(&str, &[&str])]) {
    let resolved = resolve_workspace(&t.path(rel), &ResolveOptions::default()).expect("resolve_workspace");
    let mut s = String::new();
    for (dep, caps) in grants {
        let digest = &resolved.packages[*dep].digest;
        let caps: Vec<String> = caps.iter().map(|c| format!("\"{c}\"")).collect();
        s.push_str(&format!("[grant.{dep}]\ndigest = \"{digest}\"\ncaps = [{}]\n\n", caps.join(", ")));
    }
    t.write(&format!("{rel}/ker.caps"), &s);
}

fn native_digest_of(t: &Temp, app: &str, pkg: &str) -> String {
    let resolved = resolve_workspace(&t.path(app), &ResolveOptions::default()).expect("resolve_workspace");
    resolved.packages[pkg].native_digest.clone().expect("a [native] package has a native digest")
}

const UNREVIEWED: &str = "sha256:0000000000000000000000000000000000000000000000000000000000000000";

#[derive(Clone)]
struct Cert {
    wrapper: &'static str,
    symbol: &'static str,
    thread_safe: bool,
    native: String,
    source: String,
}

fn trust_text(certs: &[Cert]) -> String {
    let mut s = String::new();
    for c in certs {
        s.push_str(&format!(
            "trusted pure {} {{\n  symbol = \"{}\"\n  foreign_lib_digest = \"{}\"\n  source_digest = \"{}\"\n  reviewer = \"jack\"\n  note = \"reviewed for the v1.2 gate\"\n{}}}\n",
            c.wrapper,
            c.symbol,
            c.native,
            c.source,
            if c.thread_safe { "  thread_safe = true\n" } else { "" }
        ));
    }
    s
}

/// `sha256:<64 hex>` right after the first `marker` in `s`.
fn digest_after(s: &str, marker: &str) -> Option<String> {
    let i = s.find(marker)? + marker.len();
    let hex: String = s[i..].strip_prefix("sha256:")?.chars().take_while(|c| c.is_ascii_hexdigit()).collect();
    (hex.len() == 64).then(|| format!("sha256:{hex}"))
}

/// Reviews `(wrapper, symbol, thread_safe)` records into `pkg/trust.ker`
/// the way a reviewer does: start from unreviewed digests and record what
/// `ker check` reports each one is now, until the package checks.
fn certify(t: &Temp, pkg: &str, records: &[(&'static str, &'static str, bool)]) -> Vec<Cert> {
    let mut certs: Vec<Cert> = records
        .iter()
        .map(|&(wrapper, symbol, thread_safe)| Cert { wrapper, symbol, thread_safe, native: UNREVIEWED.into(), source: UNREVIEWED.into() })
        .collect();
    for _ in 0..=2 * certs.len() {
        t.write(&format!("{pkg}/trust.ker"), &trust_text(&certs));
        let r = ker(&t.path(pkg), &["check", "."]);
        if r.code == 0 {
            return certs;
        }
        assert!(r.err.contains("E_TRUST_DIGEST_MISMATCH"), "certify {pkg}: unexpected failure:\n{}", r.dump());
        let now = digest_after(&r.err, "is now ").unwrap_or_else(|| panic!("no digest to record:\n{}", r.dump()));
        let c = certs.iter_mut().find(|c| r.err.contains(&format!("`{}`", c.wrapper))).unwrap_or_else(|| panic!("which record?\n{}", r.dump()));
        if r.err.contains("[native] digest is now") {
            c.native = now;
        } else {
            c.source = now;
        }
    }
    panic!("certify {pkg} did not converge");
}

/// `c_math` plus its certified wrappers: `safe_add` (`thread_safe`) and
/// `fast_half` (pure only).
fn certify_c_math(t: &Temp) -> Vec<Cert> {
    certify(t, "c_math", &[("safe_add", "cm_add", true), ("fast_half", "cm_half", false)])
}

const BS_HELPER: &str = r#"
fn bs(xs: Array[Int]) -> Bytes {
  match bytes::from_array(xs) {
    Some(b) => b,
    None => bytes::from_string(""),
  }
}
"#;

// ---------------------------------------------------------------------------
// 1. Marshaling and handles

const MARSHAL_MAIN: &str = r#"use c_math

fn main() -> () ! {Console, Foreign, Diverge} {
  println("add={c_math::cm_add(40, 2)} wrap={c_math::add(1, 2)} neg={c_math::cm_add(-5, -6)}")
  println("mul32={c_math::mul32(-6, 7)}")
  println("u8={c_math::cm_inc_u8(255)} {c_math::cm_inc_u8(7)}")
  println("mix={c_math::cm_mix(-3, -300, 60000, 4000000000, 5)} top={c_math::cm_u64_top()}")
  println("not={c_math::cm_not(true)} {c_math::cm_not(false)}")
  println("half={c_math::cm_half(5.0)} f32={c_math::cm_twice_f32(1.5)}")
  c_math::cm_note(3)
  c_math::cm_note(4)
  println("noted={c_math::cm_noted()}")
  let s = match bytes::to_string(bs([97, 0, 98, 0])) {
    Some(x) => x,
    None => "",
  }
  println("strlen={c_math::cm_str_len(s)} nul={c_math::cm_count_nul(s)} empty={c_math::cm_str_len("")}")
  println("bsum={c_math::cm_bytes_sum(bs([0, 255, 1, 128]))} empty={c_math::cm_bytes_sum(bs([]))}")
  let (n, b) = c_math::cm_fill(3, 8)
  println("fill n={n} b={bytes::to_array(b)}")
  let (z, e) = c_math::cm_fill(3, 0)
  println("fill0 n={z} b={bytes::to_array(e)}")
  let c = c_math::cm_counter_new(10)
  println("bump={c_math::cm_counter_bump(c)} {c_math::cm_counter_bump(c)} live={c_math::cm_live()}")
  match c_math::cm_counter_maybe(-1) {
    Some(_) => println("maybe=some"),
    None => println("maybe=none"),
  }
  match c_math::cm_counter_maybe(5) {
    Some(k) => println("maybe=some {c_math::cm_counter_bump(k)}"),
    None => println("maybe=none"),
  }
  let d = c_math::cm_counter_new(20)
  ffi::close(d)
  ffi::close(d)
  println("closed live={c_math::cm_live()} freed={c_math::cm_freed()}")
}
"#;

const MARSHAL_OUT: &str = "add=42 wrap=3 neg=-11
mul32=-42
u8=0 8
mix=4000059702 top=9223372036854775808
not=false true
half=2.5 f32=3.0
noted=7
strlen=4 nul=2 empty=0
bsum=384 empty=0
fill n=3 b=[240, 241, 242]
fill0 n=0 b=[]
bump=11 12 live=0
maybe=none
maybe=some 6
closed live=0 freed=3
";

#[test]
fn marshals_every_abi_type_across_packages_and_drops_handles_once() {
    let t = Temp::new("marshal");
    write_c_math(&t, "");
    write_app(&t, "app", &["c_math"], &format!("{MARSHAL_MAIN}{BS_HELPER}"));
    grant(&t, "app", &[("c_math", FFI)]);
    for args in [&["run", "."][..], &["run", "--asan", "."][..]] {
        let r = ker(&t.path("app"), args);
        r.ok();
        assert_eq!(r.out, MARSHAL_OUT, "{args:?}:\n{}", r.dump());
        // Perceus drop at last use, `Some` handle drop, and explicit close:
        // each C drop runs exactly once; the second close is a no-op.
        for line in ["cm_counter_free 12", "cm_counter_free 6", "cm_counter_free 20"] {
            assert_eq!(r.err_lines(line), 1, "{args:?} {line}:\n{}", r.dump());
        }
        assert_eq!(r.err.lines().filter(|l| l.starts_with("cm_counter_free")).count(), 3, "{}", r.dump());
    }
}

#[test]
fn runtime_traps_fire_before_c_sees_a_bad_value() {
    let t = Temp::new("traps");
    write_c_math(&t, "");
    write_app(&t, "app", &["c_math"], "fn main() {}\n");
    grant(&t, "app", &[("c_math", FFI)]);
    let cases: &[(&str, &str)] = &[
        ("let d = c_math::cm_counter_new(1)\n  ffi::close(d)\n  println(\"v={c_math::cm_counter_bump(d)}\")", "foreign handle is closed"),
        ("println(\"v={c_math::cm_counter_bump(c_math::cm_null_counter())}\")", "returned NULL for a non-optional handle"),
        ("println(\"b={c_math::cm_two()}\")", "a Bool other than 0 or 1"),
        ("println(\"b={bytes::to_array(c_math::cm_overfill(4))}\")", "more bytes than its `out` buffer holds"),
        ("let (n, b) = c_math::cm_fill(1, -1)\n  println(\"n={n} {bytes::to_array(b)}\")", "negative capacity for a foreign `out` buffer"),
    ];
    for (body, needle) in cases {
        t.write("app/src/main.ker", &format!("use c_math\n\nfn main() -> () ! {{Console, Foreign, Diverge}} {{\n  {body}\n}}\n"));
        let r = ker(&t.path("app"), &["run", "."]);
        assert_eq!(r.code, 3, "{body}: expected a trap:\n{}", r.dump());
        r.mentions(needle);
        assert!(!r.out.contains("v=") && !r.out.contains("b="), "{body}: the trapping call returned:\n{}", r.dump());
    }
    // The closed handle was dropped by `ffi::close` only, not again at exit.
    t.write("app/src/main.ker", &format!("use c_math\n\nfn main() -> () ! {{Console, Foreign, Diverge}} {{\n  {}\n}}\n", cases[0].0));
    let r = ker(&t.path("app"), &["run", "."]);
    assert_eq!(r.err_lines("cm_counter_free 1"), 1, "{}", r.dump());
}

const TRAP_AFTER_HANDLE_MAIN: &str = r#"use c_math

fn main() -> () ! {Console, Foreign, Diverge} {
  let c = c_math::cm_counter_new(100)
  println("bump={c_math::cm_counter_bump(c)} live={c_math::cm_live()}")
  let xs = [1, 2, 3]
  println("boom={xs[c_math::cm_counter_bump(c)]}")
  println("unreachable {c_math::cm_counter_bump(c)}")
}
"#;

#[test]
fn trap_after_handle_creation_drops_it_exactly_once() {
    let t = Temp::new("trapdrop");
    write_c_math(&t, "");
    write_app(&t, "app", &["c_math"], TRAP_AFTER_HANDLE_MAIN);
    grant(&t, "app", &[("c_math", FFI)]);
    let r = ker(&t.path("app"), &["run", "--asan", "."]);
    assert_eq!(r.code, 3, "{}", r.dump());
    assert_eq!(r.out, "bump=101 live=1\n", "{}", r.dump());
    r.mentions("bounds");
    assert_eq!(r.err_lines("cm_counter_free 102"), 1, "the trap drains the live handle once:\n{}", r.dump());
    assert!(!r.err.contains("AddressSanitizer"), "{}", r.dump());

    #[cfg(target_os = "macos")]
    {
        // LeakSanitizer is unavailable on macOS: check the plain binary with
        // `leaks`, and prove the check can fail with a leaking control.
        let leaks = |main: &str, tag: &str| -> Run {
            t.write("app/src/main.ker", main);
            let bin = t.path(&format!("bin-{tag}"));
            ker(&t.path("app"), &["build", ".", "--out", bin.to_str().unwrap()]).ok();
            let o = Command::new("/usr/bin/leaks").args(["--atExit", "--"]).arg(&bin).env("KER_MEM_LIMIT_MB", "1024").output().expect("run leaks");
            Run { code: o.status.code().unwrap_or(-1), out: String::from_utf8_lossy(&o.stdout).into_owned(), err: String::from_utf8_lossy(&o.stderr).into_owned() }
        };
        let clean = leaks(TRAP_AFTER_HANDLE_MAIN, "trap");
        assert_eq!(clean.code, 0, "leaks found a leak after the trap drain:\n{}", clean.dump());
        clean.mentions(" 0 leaks for 0 total leaked bytes");
        let control = leaks("use c_math\n\nfn main() -> () ! {Foreign, Diverge} {\n  c_math::cm_leak()\n}\n", "control");
        assert_ne!(control.code, 0, "the negative control must leak:\n{}", control.dump());
        control.mentions(": 1 leak for ").mentions("ROOT LEAK: <malloc in cm_leak");
    }
}

#[test]
fn handle_types_are_distinct_and_opaque() {
    let t = Temp::new("handletypes");
    write_c_math(&t, "");
    write_app(&t, "app", &["c_math"], "fn main() {}\n");
    grant(&t, "app", &[("c_math", FFI)]);
    let cases: &[(&str, &str)] = &[
        // A handle of another foreign type.
        ("let v = c_math::cm_counter_bump(c_math::cm_other_new())\n  println(\"{v}\")", "E_TYPE_MISMATCH"),
        // A handle is not an Int (no forging, no pointer arithmetic, no
        // equality on C state).
        ("let v = c_math::cm_counter_bump(42)\n  println(\"{v}\")", "E_TYPE_MISMATCH"),
        ("let c = c_math::cm_counter_new(1)\n  println(\"{c + 1}\")", "E_TYPE_MISMATCH"),
        ("let c = c_math::cm_counter_new(1)\n  println(\"{c == c}\")", "E_NOT_COMPARABLE"),
        // `ffi::close` takes only a handle.
        ("ffi::close(42)", "E_EXTERN_TYPE"),
    ];
    for (body, code) in cases {
        t.write("app/src/main.ker", &format!("use c_math\n\nfn main() -> () ! {{Console, Foreign, Diverge}} {{\n  {body}\n}}\n"));
        let r = ker(&t.path("app"), &["check", "."]);
        assert!(r.code == 1 && r.has_code(code), "{body}: expected {code}:\n{}", r.dump());
    }
}

// ---------------------------------------------------------------------------
// 3. Placement, symbols, types, header check, capabilities

/// A package with a `[native]` table (`native_c` and its header `native_h`)
/// and `lib` as its source.
fn write_native_pkg(t: &Temp, name: &str, lib: &str, native_h: &str, native_c: &str) {
    t.write(&format!("{name}/ker.toml"), &format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[native]\nc_sources = [\"csrc/x.c\"]\nheaders = [\"csrc/x.h\"]\n"));
    t.write(&format!("{name}/csrc/x.h"), native_h);
    t.write(&format!("{name}/csrc/x.c"), native_c);
    t.write(&format!("{name}/src/lib.ker"), lib);
}

#[cfg(unix)]
#[test]
fn native_test_cache_tracks_compiler_backend_and_resolved_defines() {
    use std::os::unix::fs::PermissionsExt;
    let t = Temp::new("native-test-cache");
    write_native_pkg(
        &t, "demo",
        "pub extern \"C\" {\n  fn const_one() -> Int ! Foreign\n}\npub total fn one() -> Int {\n  const_one()\n}\ntest \"native\" {\n  let x = one()\n  assert(x == 1)\n}\ntest \"plain\" { assert(true) }\n",
        "#include <stdint.h>\n#if WIDTH == 64\ntypedef int64_t result_t;\n#else\ntypedef int32_t result_t;\n#endif\nresult_t const_one(void);\n",
        "#include \"x.h\"\nresult_t const_one(void) { return VALUE; }\n",
    );
    let manifest = format!("{}pkg_config = [\"fixture\"]\n", t.read("demo/ker.toml"));
    t.write("demo/ker.toml", &manifest);
    certify(&t, "demo", &[("one", "const_one", false)]);
    let pc = t.write("bin/pkg-config", "#!/bin/sh\necho \"-DWIDTH=$WIDTH\"\n");
    fs::set_permissions(&pc, fs::Permissions::from_mode(0o755)).unwrap();
    let path = std::env::join_paths(std::iter::once(t.path("bin")).chain(std::env::split_paths(&std::env::var_os("PATH").unwrap()))).unwrap();
    let run = |cc: &str, width: &str, extra: &[&str]| {
        let o = Command::new(KER).current_dir(t.path("demo")).args(["test", "."]).args(extra)
            .env("PATH", &path).env("CC", cc).env("WIDTH", width).env("KER_MEM_LIMIT_MB", "1024").env_remove("KER_TARGET_DIR").output().unwrap();
        Run { code: o.status.code().unwrap_or(-1), out: String::from_utf8_lossy(&o.stdout).into_owned(), err: String::from_utf8_lossy(&o.stderr).into_owned() }
    };
    let cc = "cc -DVALUE=1";
    run(cc, "64", &[]).ok().mentions("0 hit(s), 2 ran");
    run(cc, "64", &[]).ok().mentions("2 hit(s), 0 ran");
    run("cc -DVALUE=2", "64", &[]).mentions("1 hit(s), 1 ran").mentions("1 failed");
    run(cc, "32", &[]).mentions("1 hit(s), 1 ran").mentions("E_EXTERN_SIG_MISMATCH");
    for profile in fs::read_dir(t.path("demo/target/demo/native")).unwrap().flatten() {
        for f in fs::read_dir(profile.path().join("c")).unwrap().flatten() {
            assert_ne!(f.path().extension().unwrap_or_default(), "c", "leftover check source: {:?}", f.path());
        }
    }
    t.write("demo/ker.toml", &format!("{manifest}\n[numerical]\nbackend = \"accelerate\"\n"));
    run("ker-no-such-compiler", "32", &["--filter", "plain"]).ok().mentions("1 hit(s), 0 ran");
    run(cc, "64", &[]).ok().mentions("1 hit(s), 1 ran");
}

#[test]
fn native_test_asan_instruments_c_and_separates_cached_passes() {
    let t = Temp::new("native-asan");
    write_native_pkg(
        &t, "demo",
        r#"pub extern "C" {
  fn const_one() -> Int ! Foreign
}
pub total fn one() -> Int { const_one() }
test "native" { assert(one() == 1) }
test "plain" { assert(true) }
"#,
        "#include <stdint.h>\nint64_t const_one(void);\n",
        r#"#include "x.h"
#include <stdio.h>
#ifndef __has_feature
#define __has_feature(x) 0
#endif
int64_t const_one(void) {
#if defined(__SANITIZE_ADDRESS__) || __has_feature(address_sanitizer)
    fputs("asan-on\n", stderr);
#else
    fputs("asan-off\n", stderr);
#endif
    return 1;
}
"#,
    );
    certify(&t, "demo", &[("one", "const_one", false)]);
    let demo = t.path("demo");
    let run = |args: &[&str]| ker(&demo, args);
    run(&["test"]).ok().mentions("0 hit(s), 2 ran").mentions("asan-off");
    run(&["test", "--asan"]).ok().mentions("1 hit(s), 1 ran").mentions("asan-on");
    run(&["test", "--asan"]).ok().mentions("2 hit(s), 0 ran");
    run(&["test"]).ok().mentions("2 hit(s), 0 ran");
    run(&["test", "--asan", "--no-cache"]).ok().mentions("asan-on");
    run(&["test", "--no-cache"]).ok().mentions("asan-off");
    run(&["test", "--asan", "--filter", "plain"]).fails(1, "E_NO_NATIVE_TESTS");
    let file = run(&["test", "--asan", "src/lib.ker"]);
    assert_eq!(file.code, 2, "{}", file.dump());
    file.mentions("needs a package directory");
}

#[test]
fn native_test_rejects_selected_c_properties_before_sampling() {
    let t = Temp::new("native-property");
    write_native_pkg(
        &t, "demo",
        r#"pub extern "C" {
  fn const_one() -> Int ! Foreign
}
pub total fn one() -> Int { const_one() }
test "foreign" (x: Int) { if x == x { true } else { one() == 1 } }
test "plain" (x: Int) { x == x }
"#,
        "#include <stdint.h>\nint64_t const_one(void);\n",
        "#include \"x.h\"\nint64_t const_one(void) { return 1; }\n",
    );
    certify(&t, "demo", &[("one", "const_one", false)]);
    let demo = t.path("demo");
    ker(&demo, &["test", "--filter", "plain", "--exact", "--samples", "3"]).ok().mentions("1 ran");
    let code = "E_NATIVE_PROPERTY_UNSUPPORTED";
    ker(&demo, &["test"]).fails(1, code).mentions("foreign").mentions("shrinking");
    let r = ker(&demo, &["test", "--asan", "--filter", "fore", "--no-cache", "--json"]);
    r.fails(1, code);
    let doc = ker::json::Json::parse(&r.out).unwrap();
    assert_eq!(doc.get("code").unwrap().as_str(), Some(code));
    assert_eq!(doc.get("ok").unwrap().as_bool(), Some(false));
}

#[test]
fn externs_need_a_native_package() {
    let t = Temp::new("nonative");
    t.write("one.ker", "extern \"C\" {\n  fn cm_add(a: Int, b: Int) -> Int ! Foreign\n}\n\nfn main() -> () ! {Console, Foreign, Diverge} {\n  println(\"{cm_add(1, 2)}\")\n}\n");
    for cmd in ["check", "run"] {
        ker(&t.0, &[cmd, "one.ker"]).fails(1, "E_EXTERN_NO_NATIVE").mentions("this program");
    }
    t.write("plain/ker.toml", "[package]\nname = \"plain\"\nversion = \"0.1.0\"\nedition = \"2026\"\n");
    t.write("plain/src/lib.ker", "pub extern \"C\" {\n  fn cm_add(a: Int, b: Int) -> Int ! Foreign\n}\n");
    ker(&t.path("plain"), &["check", "."]).fails(1, "E_EXTERN_NO_NATIVE").mentions("package `plain`");
}

#[test]
fn extern_symbols_abi_and_types_are_checked() {
    let t = Temp::new("rules");
    let h = "#include <stdint.h>\nint64_t ok_fn(void);\n";
    let c = "#include \"x.h\"\nint64_t ok_fn(void) { return 1; }\n";

    // Reserved, runtime and C/POSIX library symbols (for functions and drops).
    write_native_pkg(
        &t,
        "syms",
        "pub extern \"C\" {\n  type Raw drop free\n  fn a1() -> Int = \"main\" ! Foreign\n  fn a2() -> Int = \"kt_foo\" ! Foreign\n  fn a3(n: Int) -> Int = \"malloc\" ! Foreign\n  fn a4(s: String) -> Int = \"getenv\" ! Foreign\n  fn a5(s: String) -> Int = \"system\" ! Foreign\n  fn a6() -> Int = \"_hidden\" ! Foreign\n  fn a7() -> Int = \"bad-name\" ! Foreign\n}\n",
        h,
        c,
    );
    let r = ker(&t.path("syms"), &["check", "."]);
    r.fails(1, "E_EXTERN_SYMBOL");
    for sym in ["free", "main", "kt_foo", "malloc", "getenv", "system", "_hidden", "bad-name"] {
        r.mentions(&format!("`{sym}` cannot be a C symbol"));
    }
    assert_eq!(r.all().matches("-- EXTERN SYMBOL -").count(), 8, "{}", r.dump());

    // A C symbol declared twice in a package.
    write_native_pkg(&t, "dup", "pub extern \"C\" {\n  fn ok_fn() -> Int ! Foreign\n  fn again() -> Int = \"ok_fn\" ! Foreign\n}\n", h, c);
    ker(&t.path("dup"), &["check", "."]).fails(1, "E_EXTERN_DUPLICATE").mentions("`ok_fn`");

    // Only `extern "C"`.
    write_native_pkg(&t, "abi", "pub extern \"Rust\" {\n  fn ok_fn() -> Int ! Foreign\n}\n", h, c);
    ker(&t.path("abi"), &["check", "."]).fails(1, "E_EXTERN_ABI").mentions("extern \"Rust\"");

    // Types that cannot cross the C ABI.
    let bad_types: &[(&str, &str)] = &[
        ("fn cb(f: (Int) -> Int) -> Int ! Foreign", "callback"),
        ("fn st(p: Pt) -> Int ! Foreign", "struct"),
        ("fn sr() -> String ! Foreign", "String result"),
        ("fn ge(x: a) -> Int ! Foreign", "generic"),
        ("fn ar(xs: Array[Int]) -> Int ! Foreign", "array"),
        ("fn tu() -> (Int, Int) ! Foreign", "tuple result"),
        ("fn op(x: Option[Int]) -> Int ! Foreign", "Option of a non-handle"),
        ("fn ou(out n: Int) ! Foreign", "out non-Bytes"),
        ("fn ef() -> Int ! Console", "effect other than Foreign"),
    ];
    for (decl, what) in bad_types {
        write_native_pkg(&t, "types", &format!("pub struct Pt {{ x: Int }}\n\npub extern \"C\" {{\n  {decl}\n}}\n"), h, c);
        let r = ker(&t.path("types"), &["check", "."]);
        assert!(r.code == 1 && r.has_code("E_EXTERN_TYPE"), "{what} ({decl}) must be E_EXTERN_TYPE:\n{}", r.dump());
    }
    write_native_pkg(&t, "types", "pub extern \"C\" {\n  type Gen[a] drop ok_free\n}\n", h, c);
    ker(&t.path("types"), &["check", "."]).fails(1, "E_EXTERN_TYPE").mentions("type parameters");
}

#[test]
fn header_prototype_check_rejects_mismatches() {
    let t = Temp::new("hdrchk");
    write_c_math(&t, "");
    write_app(&t, "app", &["c_math"], "use c_math\n\nfn main() -> () ! {Console, Foreign, Diverge} {\n  println(\"{c_math::cm_add(1, 2)}\")\n}\n");
    grant(&t, "app", &[("c_math", FFI)]);
    ker(&t.path("app"), &["run", "."]).ok();

    // The header returns `int32_t` where Ker says `Int` (`int64_t`); the C
    // compiles against its own header, so only the check can see it.
    t.edit("c_math/csrc/cm.h", "int64_t cm_add(int64_t a, int64_t b);", "int32_t cm_add(int64_t a, int64_t b);");
    t.edit("c_math/csrc/cm.c", "int64_t cm_add(int64_t a, int64_t b) { return a + b; }", "int32_t cm_add(int64_t a, int64_t b) { return (int32_t)(a + b); }");
    grant(&t, "app", &[("c_math", FFI)]);
    ker(&t.path("app"), &["run", "."]).fails(1, "E_EXTERN_SIG_MISMATCH").mentions("cm_add");
    write_c_math(&t, "");

    // A parameter type mismatch (int32_t vs int64_t).
    t.edit("c_math/csrc/cm.h", "int64_t cm_noted(void);", "int64_t cm_noted(void);\nint64_t cm_extra(int32_t x);");
    t.edit("c_math/csrc/cm.c", "int64_t cm_noted(void) { return g_noted; }", "int64_t cm_noted(void) { return g_noted; }\nint64_t cm_extra(int32_t x) { return x; }");
    t.edit("c_math/src/lib.ker", "  fn cm_leak() ! Foreign\n", "  fn cm_leak() ! Foreign\n  fn cm_extra(x: Int) -> Int ! Foreign\n");
    grant(&t, "app", &[("c_math", FFI)]);
    ker(&t.path("app"), &["run", "."]).fails(1, "E_EXTERN_SIG_MISMATCH").mentions("cm_extra");
    write_c_math(&t, "");

    // A drop function whose prototype differs.
    t.edit("c_math/csrc/cm.h", "void cm_counter_free(void *c);", "void cm_counter_free(int64_t *c);");
    t.edit("c_math/csrc/cm.c", "void cm_counter_free(void *c) {", "void cm_counter_free(int64_t *c) {");
    grant(&t, "app", &[("c_math", FFI)]);
    ker(&t.path("app"), &["run", "."]).fails(1, "E_EXTERN_SIG_MISMATCH").mentions("cm_counter_free");
    write_c_math(&t, "");

    // A symbol the headers do not declare (defined in C, though).
    t.edit("c_math/csrc/cm.c", "void cm_leak(void) {", "int64_t cm_secret(void) { return 7; }\nvoid cm_leak(void) {");
    t.edit("c_math/src/lib.ker", "  fn cm_leak() ! Foreign\n", "  fn cm_leak() ! Foreign\n  fn cm_secret() -> Int ! Foreign\n");
    grant(&t, "app", &[("c_math", FFI)]);
    ker(&t.path("app"), &["run", "."]).fails(1, "E_EXTERN_SIG_MISMATCH").mentions("cm_secret");
    write_c_math(&t, "");

    // No headers to check against at all.
    t.write("c_math/ker.toml", &CM_TOML.replace("headers = [\"csrc/cm.h\"]\n", ""));
    grant(&t, "app", &[("c_math", FFI)]);
    ker(&t.path("app"), &["run", "."]).fails(1, "E_EXTERN_NO_HEADER");
    write_c_math(&t, "");
    grant(&t, "app", &[("c_math", FFI)]);
    assert_eq!(ker(&t.path("app"), &["run", "."]).ok().out, "3\n");
}

#[test]
fn consumers_must_grant_native_ffi_and_foreign() {
    let t = Temp::new("caps");
    write_c_math(&t, "");
    write_app(&t, "app", &["c_math"], "use c_math\n\nfn main() -> () ! {Console, Foreign, Diverge} {\n  println(\"{c_math::cm_add(1, 2)}\")\n}\n");
    for (caps, missing) in [(&["NativeFFI"][..], "Foreign"), (&["Foreign"][..], "NativeFFI"), (&[][..], "NativeFFI")] {
        grant(&t, "app", &[("c_math", caps)]);
        let r = ker(&t.path("app"), &["run", "."]);
        r.fails(1, "E_CAPS_UNGRANTED");
        assert!(r.err.lines().any(|l| l.contains("E_CAPS_UNGRANTED") && l.contains(missing)), "{caps:?} must report {missing}:\n{}", r.dump());
    }
    // A grant pinned to an older digest of the C code is stale.
    grant(&t, "app", &[("c_math", FFI)]);
    t.edit("c_math/csrc/cm.c", "return a + b; }", "return b + a; }");
    ker(&t.path("app"), &["run", "."]).fails(1, "E_CAPS_DIGEST_MISMATCH");
    grant(&t, "app", &[("c_math", FFI)]);
    assert_eq!(ker(&t.path("app"), &["run", "."]).ok().out, "3\n");
}

// ---------------------------------------------------------------------------
// 4. Cross-package provenance

const MID_LIB: &str = r#"use c_math
pub use c_math::{cm_add}

pub fn via_mid(a: Int) -> Int ! {Foreign, Diverge} {
  c_math::measure("abc", fn(s) { str::len(s) }) + cm_add(a, 1)
}
"#;

#[test]
fn reexports_specializations_and_latent_closures_run_natively() {
    let t = Temp::new("xpkg");
    write_c_math(&t, "");
    t.write("mid/ker.toml", "[package]\nname = \"mid\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\nc_math = { path = \"../c_math\" }\n");
    t.write("mid/src/lib.ker", MID_LIB);
    write_app(
        &t,
        "app",
        &["c_math", "mid"],
        "use c_math\nuse mid\n\nfn main() -> () ! {Console, Foreign, Diverge} {\n  let f = c_math::adder(5)\n  println(\"reexport={mid::cm_add(2, 3)} via={mid::via_mid(10)} latent={f(1)} generic={c_math::measure(7, fn(x) { x * 2 })}\")\n}\n",
    );
    // `mid` declares no C code: it needs only `Foreign`.
    grant(&t, "app", &[("c_math", &["NativeFFI"]), ("mid", &["Foreign"])]);
    ker(&t.path("app"), &["run", "."]).fails(1, "E_CAPS_UNGRANTED");
    grant(&t, "app", &[("c_math", FFI), ("mid", &[])]);
    let r = ker(&t.path("app"), &["run", "."]);
    r.fails(1, "E_CAPS_UNGRANTED").mentions("mid");
    grant(&t, "app", &[("c_math", FFI), ("mid", &["Foreign"])]);
    let r = ker(&t.path("app"), &["run", "."]);
    assert_eq!(r.ok().out, "reexport=5 via=1014 latent=6 generic=1014\n", "{}", r.dump());
    // Reached only through `mid`'s re-export, the extern still keeps the
    // program off the evaluator.
    t.write("app/src/main.ker", "use mid\n\nfn main() -> () ! {Console, Foreign, Diverge} {\n  println(\"{mid::cm_add(2, 3)}\")\n}\n");
    ker(&t.path("app"), &["run", "--eval", "."]).fails(2, "E_EVAL_FOREIGN").mentions("c_math::cm_add");
    // A program that depends on c_math but never reaches C still evaluates.
    t.write("app/src/main.ker", "use c_math\n\nfn main() -> () ! Console {\n  println(\"v={c_math::version()}\")\n}\n");
    assert_eq!(ker(&t.path("app"), &["run", "--eval", "."]).ok().out, "v=3\n");
}

// ---------------------------------------------------------------------------
// 5. Incremental builds

/// The comparable part of a run: exit code, stdout and stderr.
fn outcome(r: &Run) -> (i32, String, String) {
    (r.code, r.out.clone(), r.err.clone())
}

/// Runs `args` warm, then again after deleting every build directory, and
/// requires the same outcome. Returns the clean run.
#[track_caller]
fn warm_equals_clean(t: &Temp, app: &str, args: &[&str]) -> Run {
    let warm = ker(&t.path(app), args);
    for dir in [format!("{app}/target"), "c_math/target".to_string()] {
        let _ = fs::remove_dir_all(t.path(&dir));
    }
    let clean = ker(&t.path(app), args);
    assert_eq!(outcome(&warm), outcome(&clean), "warm:\n{}\nclean:\n{}", warm.dump(), clean.dump());
    clean
}

#[test]
fn warm_and_clean_builds_agree_after_every_edit() {
    let t = Temp::new("incr");
    write_c_math(&t, CM_CERTIFIED);
    let main = "use c_math\n\nfn main() -> () ! {Console, Foreign, Diverge} {\n  println(\"add={c_math::cm_add(40, 2)} mul={c_math::mul32(6, 7)} sum={c_math::safe_add(1, 2)}\")\n}\n";
    write_app(&t, "app", &["c_math"], main);
    let certs = certify_c_math(&t);
    grant(&t, "app", &[("c_math", FFI)]);
    assert_eq!(warm_equals_clean(&t, "app", &["run", "."]).ok().out, "add=42 mul=42 sum=3\n");
    ker(&t.path("app"), &["run", "."]).ok();

    // C source: the [native] digest moves, so the grant and the review must
    // be renewed, and the new code runs.
    t.edit("c_math/csrc/cm.c", "int64_t cm_add(int64_t a, int64_t b) { return a + b; }", "int64_t cm_add(int64_t a, int64_t b) { return a + b + 1000; }");
    grant(&t, "app", &[("c_math", FFI)]);
    warm_equals_clean(&t, "app", &["run", "."]).fails(1, "E_TRUST_DIGEST_MISMATCH").mentions("[native] digest is now");
    certify_c_math(&t);
    grant(&t, "app", &[("c_math", FFI)]);
    ker(&t.path("app"), &["run", "."]).ok();
    assert_eq!(warm_equals_clean(&t, "app", &["run", "."]).ok().out, "add=1042 mul=42 sum=1003\n");

    // Header: a prototype mismatch appears and disappears with the header.
    t.edit("c_math/csrc/cm.h", "int32_t cm_mul32(int32_t a, int32_t b);", "int64_t cm_mul32(int32_t a, int32_t b);");
    t.edit("c_math/csrc/cm.c", "int32_t cm_mul32(int32_t a, int32_t b) { return a * b; }", "int64_t cm_mul32(int32_t a, int32_t b) { return a * b; }");
    certify_c_math(&t);
    grant(&t, "app", &[("c_math", FFI)]);
    warm_equals_clean(&t, "app", &["run", "."]).fails(1, "E_EXTERN_SIG_MISMATCH");
    t.edit("c_math/csrc/cm.h", "int64_t cm_mul32(int32_t a, int32_t b);", "int32_t cm_mul32(int32_t a, int32_t b);");
    t.edit("c_math/csrc/cm.c", "int64_t cm_mul32(int32_t a, int32_t b) { return a * b; }", "int32_t cm_mul32(int32_t a, int32_t b) { return a * b; }");
    certify_c_math(&t);
    grant(&t, "app", &[("c_math", FFI)]);
    ker(&t.path("app"), &["run", "."]).ok();
    assert_eq!(warm_equals_clean(&t, "app", &["run", "."]).ok().out, "add=1042 mul=42 sum=1003\n");

    // Alias: the same Ker name now calls another C symbol.
    t.edit("c_math/src/lib.ker", "= \"cm_mul32\"", "= \"cm_mul32_alt\"");
    certify_c_math(&t);
    grant(&t, "app", &[("c_math", FFI)]);
    assert_eq!(warm_equals_clean(&t, "app", &["run", "."]).ok().out, "add=1042 mul=43 sum=1003\n");

    // Grant: dropping `Foreign` refuses the build; restoring it runs again.
    grant(&t, "app", &[("c_math", &["NativeFFI"])]);
    warm_equals_clean(&t, "app", &["run", "."]).fails(1, "E_CAPS_UNGRANTED");
    grant(&t, "app", &[("c_math", FFI)]);
    assert_eq!(warm_equals_clean(&t, "app", &["run", "."]).ok().out, "add=1042 mul=43 sum=1003\n");

    // trust.ker: a stale review refuses the package; a fresh one runs.
    let mut stale = certify_c_math(&t);
    assert_ne!(stale[0].native, certs[0].native, "the C edits moved the [native] digest");
    stale[0].source = UNREVIEWED.into();
    t.write("c_math/trust.ker", &trust_text(&stale));
    grant(&t, "app", &[("c_math", FFI)]);
    warm_equals_clean(&t, "app", &["run", "."]).fails(1, "E_TRUST_DIGEST_MISMATCH").mentions("it is now");
    certify_c_math(&t);
    grant(&t, "app", &[("c_math", FFI)]);
    assert_eq!(warm_equals_clean(&t, "app", &["run", "."]).ok().out, "add=1042 mul=43 sum=1003\n");
}

// ---------------------------------------------------------------------------
// 6. trust.ker

#[test]
fn trust_ker_certifies_total_wrappers_and_rejects_tampering() {
    let t = Temp::new("trust");
    write_c_math(&t, CM_CERTIFIED);
    let certs = certify_c_math(&t);
    write_app(
        &t,
        "app",
        &["c_math"],
        "use c_math\n\ntotal fn pure_sum(a: Int, b: Int) -> Int {\n  c_math::safe_add(a, b)\n}\n\nfn main() -> () ! {Console, Diverge} {\n  println(\"sum={pure_sum(40, 2)} half={c_math::fast_half(9.0)}\")\n  println(\"par={par_map([1, 2, 3], fn(x) { c_math::safe_add(x, 10) })}\")\n}\n",
    );
    grant(&t, "app", &[("c_math", FFI)]);
    // `main` performs no `Foreign` in its row, yet runs the C natively.
    let r = ker(&t.path("app"), &["run", "."]);
    assert_eq!(r.ok().out, "sum=42 half=4.5\npar=[11, 12, 13]\n", "{}", r.dump());
    ker(&t.path("app"), &["run", "--eval", "."]).fails(2, "E_EVAL_FOREIGN");

    // The audit still reports the certified wrappers' foreign code.
    let a = ker(&t.path("app"), &["audit", "."]);
    a.ok();
    let foreign_line = a.out.lines().find(|l| l.starts_with("foreign: Foreign (TCB, non-erasable):")).unwrap_or_else(|| panic!("{}", a.dump()));
    for name in ["safe_add", "fast_half", "pure_sum", "main"] {
        assert!(foreign_line.contains(name), "{name} missing from {foreign_line}");
    }
    a.mentions("trusted pure via `safe_add` (reviewed by jack, thread_safe): Foreign erased from the wrapper's row, still reported here");
    a.mentions("trusted pure via `fast_half` (reviewed by jack): Foreign erased");
    let row = |name: &str| a.out.lines().find(|l| l.trim_start().starts_with(&format!("{name} "))).map(str::to_string).unwrap_or_default();
    assert!(!row("pure_sum").contains("Foreign") && !row("pure_sum").contains("Diverge"), "pure_sum row: {}\n{}", row("pure_sum"), a.dump());

    // Rule checks on the client.
    let rejects: &[(&str, &str)] = &[
        // pure is not thread-safe.
        ("fn main() -> () ! {Console, Diverge} {\n  println(\"{par_map([1.0, 2.0], fn(x) { c_math::fast_half(x) })}\")\n}\n", "E_FOREIGN_NOT_THREAD_SAFE"),
        // `@exact` refuses foreign code even when certified.
        ("@exact\nfn ex(x: Float) -> Float {\n  c_math::fast_half(x)\n}\n\nfn main() -> () ! {Console, Diverge} {\n  println(\"{ex(1.0)}\")\n}\n", "E_EXACT_FOREIGN"),
        // An uncertified extern may diverge.
        ("total fn live() -> Int ! Foreign {\n  c_math::cm_live()\n}\n\nfn main() -> () ! {Console, Foreign, Diverge} {\n  println(\"{live()}\")\n}\n", "E_DIVERGENCE"),
        // ... and keeps `Foreign` in the row.
        ("fn quiet() -> Int {\n  c_math::cm_live()\n}\n\nfn main() -> () ! {Console, Diverge} {\n  println(\"{quiet()}\")\n}\n", "E_UNHANDLED_EFFECT"),
        // A hermetic test cannot reach uncertified C.
        ("fn main() {}\n\ntest \"uncertified\" {\n  let v = c_math::cm_live()\n  assert(v == 0)\n}\n", "E_NONHERMETIC_TEST"),
    ];
    for (src, code) in rejects {
        t.write("app/src/main.ker", &format!("use c_math\n\n{src}"));
        let cmd = if src.contains("test \"") { "test" } else { "check" };
        ker(&t.path("app"), &[cmd, "."]).fails(1, code);
    }

    // Tests: a hermetic test of a certified wrapper runs natively and is
    // cached; an `itest` runs natively every time.
    t.write(
        "app/src/main.ker",
        "use c_math\n\nfn main() {}\n\ntest \"certified\" {\n  let v = c_math::safe_add(1, 2)\n  assert(v == 3)\n}\n\nitest \"live\" {\n  let c = c_math::cm_counter_new(1)\n  let v = c_math::cm_counter_bump(c)\n  assert(v == 2)\n  println(\"itest ran natively\")\n}\n\ntest \"evaluated\" {\n  assert(1 + 1 == 2)\n}\n",
    );
    let first = ker(&t.path("app"), &["test", "."]);
    first.ok().mentions("result: 3 passed (0 cached)").mentions("cache: 0 hit(s), 3 ran, 1 itest (never cached)").mentions("itest ran natively");
    assert_eq!(first.err_lines("cm_counter_free 2"), 1, "{}", first.dump());
    let second = ker(&t.path("app"), &["test", "."]);
    second.ok().mentions("ok    test \"certified\" (cached: ok)").mentions("result: 3 passed (2 cached)").mentions("cache: 2 hit(s), 1 ran, 1 itest (never cached)").mentions("itest ran natively");
    assert!(!second.out.contains("test \"live\" (cached"), "{}", second.dump());
    // A failing native test reports, with the trap.
    t.edit("app/src/main.ker", "assert(v == 2)", "assert(v == 5)");
    ker(&t.path("app"), &["test", "."])
        .fails(1, "E_NATIVE_TEST_FAILED")
        .mentions("assertion failed: v == 5")
        .mentions("(trap category: contract:assert, code: E_NATIVE_TEST_FAILED)")
        .mentions("1 failed");

    // Tampering, on the package side.
    let check = |certs: &[Cert]| {
        t.write("c_math/trust.ker", &trust_text(certs));
        ker(&t.path("c_math"), &["check", "."])
    };
    check(&certs).ok();
    let mut bad = certs.to_vec();
    bad[0].native = UNREVIEWED.into();
    check(&bad).fails(1, "E_TRUST_DIGEST_MISMATCH").mentions("[native] digest is now");
    let mut bad = certs.to_vec();
    bad[1].source = UNREVIEWED.into();
    check(&bad).fails(1, "E_TRUST_DIGEST_MISMATCH").mentions("it is now");
    let mut bad = certs.to_vec();
    bad[0].symbol = "cm_half";
    check(&bad).fails(1, "E_TRUST_SYMBOL_MISMATCH").mentions("C symbol `cm_add`");
    let mut bad = certs.to_vec();
    bad[0].wrapper = "no_such_fn";
    check(&bad).fails(1, "E_TRUST_UNKNOWN");
    // Editing the reviewed C code (or the wrapper) invalidates the review.
    check(&certs).ok();
    t.edit("c_math/csrc/cm.c", "return x / 2.0; }", "return x * 0.5; }");
    ker(&t.path("c_math"), &["check", "."]).fails(1, "E_TRUST_DIGEST_MISMATCH").mentions("[native] digest is now");
    t.write("c_math/csrc/cm.c", CM_C);
    check(&certs).ok();
    t.edit("c_math/src/lib.ker", "  cm_half(x)\n", "  cm_half(x + 0.0)\n");
    ker(&t.path("c_math"), &["check", "."]).fails(1, "E_TRUST_DIGEST_MISMATCH").mentions("the source of `fast_half` changed");

    // A wrapper that hands out a handle, or calls two externs, cannot be
    // certified.
    write_c_math(&t, "\npub total fn fresh(s: Int) -> Counter {\n  cm_counter_new(s)\n}\n\npub total fn both(a: Int) -> Int {\n  cm_add(cm_live(), a)\n}\n");
    let one = |w: &'static str, s: &'static str| vec![Cert { wrapper: w, symbol: s, thread_safe: false, native: native_digest_of(&t, "app", "c_math"), source: UNREVIEWED.into() }];
    check(&one("fresh", "cm_counter_new")).fails(1, "E_TRUST_FOREIGN_HANDLE");
    check(&one("both", "cm_add")).fails(1, "E_TRUST_FOREIGN").mentions("exactly one extern");
}

#[test]
fn thread_safe_certificate_admits_par_map() {
    let t = Temp::new("par");
    write_c_math(&t, CM_CERTIFIED);
    certify_c_math(&t);
    write_app(&t, "app", &["c_math"], "use c_math\n\nfn main() -> () ! {Console, Diverge} {\n  let xs = par_map([1, 2, 3, 4, 5, 6, 7, 8], fn(x) { c_math::safe_add(x, x) })\n  println(\"{xs}\")\n}\n");
    grant(&t, "app", &[("c_math", FFI)]);
    assert_eq!(ker(&t.path("app"), &["run", "--asan", "."]).ok().out, "[2, 4, 6, 8, 10, 12, 14, 16]\n");
    // Only `safe_add` is `thread_safe`: a non-thread-safe extern reached
    // directly, through a definition, or through a closure held in a local
    // is refused.
    for body in [
        "par_map([1.0, 2.0], c_math::fast_half)",
        "par_map([1.0, 2.0], fn(x) { c_math::fast_half(x) })",
        "{\n    let g = fn(x) { c_math::fast_half(x) }\n    par_map([1.0, 2.0], g)\n  }",
    ] {
        t.write("app/src/main.ker", &format!("use c_math\n\nfn main() -> () ! {{Console, Diverge}} {{\n  let ys = {body}\n  println(\"{{ys}}\")\n}}\n"));
        ker(&t.path("app"), &["check", "."]).fails(1, "E_FOREIGN_NOT_THREAD_SAFE").mentions("c_math::cm_half");
    }
    // Without `thread_safe = true` the original program is refused.
    t.write("app/src/main.ker", "use c_math\n\nfn main() -> () ! {Console, Diverge} {\n  let xs = par_map([1, 2, 3, 4, 5, 6, 7, 8], fn(x) { c_math::safe_add(x, x) })\n  println(\"{xs}\")\n}\n");
    let mut certs = certify_c_math(&t);
    certs[0].thread_safe = false;
    t.write("c_math/trust.ker", &trust_text(&certs));
    grant(&t, "app", &[("c_math", FFI)]);
    ker(&t.path("app"), &["run", "."]).fails(1, "E_FOREIGN_NOT_THREAD_SAFE").mentions("c_math::cm_add");
}

// ---------------------------------------------------------------------------
// Wave 6A: audit fixes (A1, F2, F3, F4, F10)

/// A1: one `out` buffer per extern, so the length the C side writes back
/// always belongs to the one `Bytes` it filled.
#[test]
fn extern_rejects_a_second_out_parameter() {
    let t = Temp::new("twoout");
    let h = "#include <stddef.h>\n#include <stdint.h>\nvoid cm_pair(uint8_t *a, size_t acap, size_t *alen, uint8_t *b, size_t bcap, size_t *blen);\n";
    let c = "#include \"x.h\"\nvoid cm_pair(uint8_t *a, size_t acap, size_t *alen, uint8_t *b, size_t bcap, size_t *blen) {\n    (void)a; (void)acap; (void)b; (void)bcap;\n    *alen = 0;\n    *blen = 0;\n}\n";
    write_native_pkg(&t, "pair", "pub extern \"C\" {\n  fn cm_pair(out a: Bytes, out b: Bytes) ! Foreign\n}\n", h, c);
    ker(&t.path("pair"), &["check", "."]).fails(1, "E_EXTERN_TYPE").mentions("at most one `out` parameter").mentions("`out b`");
}

/// The single-threaded uses of a wrapper `trust.ker` certifies pure but not
/// `thread_safe` (F2): none of them changes.
const UNSYNC_SINGLE_THREADED: &str = r#"use c_math

total fn halve_total(x: Float) -> Float {
  c_math::fast_half(x)
}

pub fn halve_pub(x: Float) -> Float {
  halve_total(x)
}

fn twice(f: (Float) -> Float ! e, x: Float) -> Float ! e {
  f(f(x))
}

fn main() -> () ! {Console, Diverge} {
  let ys = map([3.0, 5.0], c_math::fast_half)
  let zs = map([7.0], fn(x) { c_math::fast_half(x) + 0.5 })
  println("{halve_total(9.0)} {halve_pub(5.0)} {twice(c_math::fast_half, 18.0)} {ys} {zs}")
}

test "single-threaded" {
  assert(c_math::fast_half(9.0) == 4.5)
  assert(halve_total(5.0) == 2.5)
}
"#;

/// F2: thread safety is type-directed. A `trusted pure` wrapper without
/// `thread_safe = true` carries a hidden marker in its type, so no route to
/// a thread (a direct argument, method syntax, an alias of `par_map`, a
/// named function, a parameter, a record field, a closure, an isolate)
/// accepts it; with `thread_safe = true` every route runs.
#[test]
fn non_thread_safe_wrappers_reach_no_thread_by_any_route() {
    let t = Temp::new("unsync");
    write_c_math(&t, CM_CERTIFIED);
    let mut certs = certify_c_math(&t);
    write_app(&t, "app", &["c_math"], UNSYNC_SINGLE_THREADED);
    grant(&t, "app", &[("c_math", FFI)]);
    assert_eq!(ker(&t.path("app"), &["run", "."]).ok().out, "4.5 2.5 4.5 [1.5, 2.5] [4.0]\n");
    ker(&t.path("app"), &["test", "."]).ok().mentions("1 passed");

    let routes: &[(&str, &str, &str)] = &[
        ("direct", "par_map(xs, c_math::fast_half)", "[1.5, 2.5, 4.5]"),
        ("method", "xs.par_map(c_math::fast_half)", "[1.5, 2.5, 4.5]"),
        ("alias", "{\n    let pm = par_map\n    pm(xs, c_math::fast_half)\n  }", "[1.5, 2.5, 4.5]"),
        ("named", "par_map(xs, halve)", "[1.5, 2.5, 4.5]"),
        ("param", "apply(xs, c_math::fast_half)", "[1.5, 2.5, 4.5]"),
        ("field", "{\n    let f = c_math::fast_half\n    par_map(xs, { f: f }.f)\n  }", "[1.5, 2.5, 4.5]"),
        ("closure", "par_map(xs, fn(x) { halve(x) })", "[1.5, 2.5, 4.5]"),
        ("isolate", "match isolate::run(fn() { c_math::fast_half(9.0) }) {\n    Ok(v) => [v],\n    Err(_) => [],\n  }", "[4.5]"),
        ("isolate var", "{\n    let g = fn() { halve(9.0) }\n    match isolate::run(g) {\n      Ok(v) => [v],\n      Err(_) => [],\n    }\n  }", "[4.5]"),
    ];
    let program = |body: &str| {
        format!(
            "use c_math\n\nfn halve(x: Float) -> Float {{\n  c_math::fast_half(x)\n}}\n\nfn apply(xs: Array[Float], f) -> Array[Float] {{\n  par_map(xs, f)\n}}\n\nfn main() -> () ! {{Console, Diverge}} {{\n  let xs = [3.0, 5.0, 9.0]\n  let ys = {body}\n  println(\"{{ys}}\")\n}}\n"
        )
    };
    for (route, body, _) in routes {
        t.write("app/src/main.ker", &program(body));
        let r = ker(&t.path("app"), &["check", "."]);
        assert!(r.code == 1 && r.has_code("E_FOREIGN_NOT_THREAD_SAFE"), "route `{route}` must be refused:\n{}", r.dump());
    }

    // Certified `thread_safe = true`, every route checks and runs.
    certs[1].thread_safe = true;
    t.write("c_math/trust.ker", &trust_text(&certs));
    grant(&t, "app", &[("c_math", FFI)]);
    for (route, body, want) in routes {
        t.write("app/src/main.ker", &program(body));
        let r = ker(&t.path("app"), &["run", "."]);
        assert!(r.code == 0 && r.out == format!("{want}\n"), "route `{route}` must run:\n{}", r.dump());
    }
}

/// F3: a certificate covers the wrapper's one call of its extern, never a
/// callback it takes (whose `Foreign` would be laundered) or the extern
/// handed out as a value.
#[test]
fn certificates_never_absorb_callbacks() {
    let t = Temp::new("launder");
    write_app(&t, "app", &["c_math"], "use c_math\n\nfn main() {}\n");
    let launder = "\npub total fn launder(f: () -> Int ! Foreign, x: Int) -> Int {\n  cm_add(f(), x)\n}\n";
    write_c_math(&t, launder);
    let record = |w: &'static str| vec![Cert { wrapper: w, symbol: "cm_add", thread_safe: true, native: native_digest_of(&t, "app", "c_math"), source: UNREVIEWED.into() }];
    // The callback's `Foreign` is not absorbed by the wrapper's review ...
    let r = ker(&t.path("c_math"), &["check", "."]);
    assert!(r.code == 1 && r.has_code("E_UNHANDLED_EFFECT"), "an uncertified wrapper must not absorb its callback's Foreign:\n{}", r.dump());
    t.write("c_math/trust.ker", &trust_text(&record("launder")));
    ker(&t.path("c_math"), &["check", "."]).fails(1, "E_TRUST_FOREIGN").mentions("cannot certify `launder`: it takes or returns a function");
    // ... and the extern itself never escapes as a value.
    write_c_math(&t, "\npub total fn leak() -> (Int, Int) -> Int {\n  cm_add\n}\n");
    t.write("c_math/trust.ker", &trust_text(&record("leak")));
    ker(&t.path("c_math"), &["check", "."]).fails(1, "E_TRUST_FOREIGN").mentions("cannot certify `leak`");
}

/// F4: certifying a wrapper drops `Diverge` only for the wrapper's own call;
/// the raw extern may still diverge for every other caller.
#[test]
fn certified_externs_keep_diverge_outside_their_wrapper() {
    let t = Temp::new("spin");
    let h = "#include <stdint.h>\nint64_t cm_spin(int64_t n);\n";
    let c = "#include \"x.h\"\nint64_t cm_spin(int64_t n) {\n    volatile int64_t i = 0;\n    while (i != n) i++;\n    return i;\n}\n";
    let lib = "pub extern \"C\" {\n  fn cm_spin(n: Int) -> Int ! Foreign\n}\n\npub total fn spin_to(n: Int) -> Int {\n  cm_spin(n)\n}\n";
    write_native_pkg(&t, "spin", lib, h, c);
    write_app(&t, "app", &["spin"], "use spin\n\ntotal fn three() -> Int {\n  spin::spin_to(3)\n}\n\nfn main() -> () ! {Console, Diverge} {\n  println(\"{three()}\")\n}\n");
    certify(&t, "spin", &[("spin_to", "cm_spin", true)]);
    grant(&t, "app", &[("spin", FFI)]);
    assert_eq!(ker(&t.path("app"), &["run", "."]).ok().out, "3\n");
    // The raw extern from a client's `total fn` ...
    t.write("app/src/main.ker", "use spin\n\ntotal fn hang() -> Int ! Foreign {\n  spin::cm_spin(-1)\n}\n\nfn main() -> () ! {Console, Foreign, Diverge} {\n  println(\"{hang()}\")\n}\n");
    ker(&t.path("app"), &["check", "."]).fails(1, "E_DIVERGENCE");
    // ... and next to its certified wrapper.
    t.write("spin/src/lib.ker", &format!("{lib}\ntotal fn hang() -> Int ! Foreign {{\n  cm_spin(-1)\n}}\n"));
    ker(&t.path("spin"), &["check", "."]).fails(1, "E_DIVERGENCE");
}

/// F10: a wrapper's source digest covers the same-package helpers it
/// reaches, so editing a helper invalidates the review; a wrapper without
/// helpers keeps the digest of its own text (existing records stay valid).
#[test]
fn trust_digest_covers_same_package_helpers() {
    let t = Temp::new("helpers");
    let extra = format!("{CM_CERTIFIED}\ntotal fn prescale(x: Float) -> Float {{\n  x * 1.0\n}}\n\npub total fn helped_half(x: Float) -> Float {{\n  cm_half(prescale(x))\n}}\n");
    write_c_math(&t, &extra);
    write_app(&t, "app", &["c_math"], "use c_math\n\nfn main() -> () ! {Console, Diverge} {\n  println(\"{c_math::helped_half(9.0)}\")\n}\n");
    let certs = certify(&t, "c_math", &[("safe_add", "cm_add", true), ("fast_half", "cm_half", false), ("helped_half", "cm_half", false)]);
    let own = |s: &str| ker::pkg::digest_of(s.as_bytes());
    let fast_half = "total fn fast_half(x: Float) -> Float {\n  cm_half(x)\n}";
    assert!(certs[1].source == own(fast_half) || certs[1].source == own(&format!("pub {fast_half}")), "a wrapper without helpers keeps its own text's digest");
    let helped = "total fn helped_half(x: Float) -> Float {\n  cm_half(prescale(x))\n}";
    assert!(certs[2].source != own(helped) && certs[2].source != own(&format!("pub {helped}")), "a wrapper's digest covers its helpers");
    grant(&t, "app", &[("c_math", FFI)]);
    assert_eq!(ker(&t.path("app"), &["run", "."]).ok().out, "4.5\n");
    // Editing the helper invalidates the review, on both sides.
    t.edit("c_math/src/lib.ker", "  x * 1.0\n", "  x * 2.0\n");
    ker(&t.path("c_math"), &["check", "."]).fails(1, "E_TRUST_DIGEST_MISMATCH").mentions("`helped_half`").mentions("prescale");
    let r = ker(&t.path("app"), &["run", "."]);
    assert!(r.code != 0 && r.has_code("E_TRUST_DIGEST_MISMATCH"), "{}", r.dump());
}

// ---------------------------------------------------------------------------
// 7. Audit

#[test]
fn audit_reports_foreign_and_native_ffi_for_calls_and_latent_closures() {
    let t = Temp::new("audit");
    write_c_math(&t, "");
    write_app(
        &t,
        "app",
        &["c_math"],
        "use c_math\n\nfn mk(k: Int) -> ((Int) -> Int ! {Foreign, Diverge}) {\n  fn(x) { c_math::cm_add(x, k) }\n}\n\nfn main() -> () ! {Console, Foreign, Diverge} {\n  let f = mk(1)\n  println(\"v={f(2)} live={c_math::cm_live()}\")\n}\n",
    );
    grant(&t, "app", &[("c_math", FFI)]);
    assert_eq!(ker(&t.path("app"), &["run", "."]).ok().out, "v=3 live=0\n");
    let native = native_digest_of(&t, "app", "c_math");

    let a = ker(&t.path("app"), &["audit", "."]);
    a.ok();
    let mk_row = a.out.lines().find(|l| l.trim_start().starts_with("mk ")).unwrap_or_else(|| panic!("{}", a.dump()));
    assert!(mk_row.contains("RETURNS CLOSURE WITH Diverge, Foreign"), "{mk_row}");
    a.mentions("extern \"C\" (Foreign + NativeFFI, non-erasable):")
        .mentions("  c_math::cm_add  C symbol `cm_add`: int64_t cm_add(int64_t, int64_t)")
        .mentions("  c_math::cm_fill  C symbol `cm_fill`: int32_t cm_fill(int64_t, uint8_t *, size_t, size_t *)")
        .mentions("  c_math::cm_counter_new  C symbol `cm_counter_new`: void *cm_counter_new(int64_t)")
        .mentions(&format!("    package c_math native_digest {native}; uncertified"))
        .mentions("      NativeFFI: granted");
    let foreign_line = a.out.lines().find(|l| l.starts_with("foreign:")).unwrap_or_default();
    assert!(foreign_line.contains("mk") && foreign_line.contains("main"), "{foreign_line}");

    let j = ker(&t.path("app"), &["audit", "--json", "."]);
    j.ok();
    for needle in [
        "\"protocol\": 2",
        "\"erasable\": false",
        "\"native_ffi\": true",
        "\"name\": \"c_math::cm_add\"",
        "\"symbol\": \"cm_add\"",
        "\"prototype\": \"int64_t cm_add(int64_t, int64_t)\"",
        "\"package\": \"c_math\"",
        &format!("\"native_digest\": \"{native}\""),
        "\"certified\": false",
        "\"trust\": null",
        "\"NativeFFI\"",
        "\"mk\"",
    ] {
        j.mentions(needle);
    }
}

// ---------------------------------------------------------------------------
// 8. The evaluator refuses foreign code upfront

#[test]
fn evaluator_modes_and_repl_refuse_foreign_code() {
    let t = Temp::new("eval");
    write_c_math(&t, "");
    write_app(&t, "app", &["c_math"], "use c_math\n\nfn main() -> () ! {Console, Foreign, Diverge} {\n  println(\"native {c_math::cm_add(20, 22)}\")\n}\n");
    grant(&t, "app", &[("c_math", FFI)]);
    let rec = t.path("rec.json");
    let rec = rec.to_str().unwrap();
    for args in [&["run", "--eval", "."][..], &["run", "--record", rec, "."][..], &["run", "--replay", rec, "."][..]] {
        ker(&t.path("app"), args).fails(2, "E_EVAL_FOREIGN").mentions("`main` reaches the foreign function `c_math::cm_add` (C symbol `cm_add`)");
        assert!(!t.path("rec.json").exists(), "{args:?} wrote a recording");
    }
    assert_eq!(ker(&t.path("app"), &["run", "."]).ok().out, "native 42\n");

    let r = ker_stdin(&t.0, &["repl"], Some("extern \"C\" { fn cm_add(a: Int, b: Int) -> Int ! Foreign }\n1 + 2\ncm_add(1, 2)\n"));
    r.mentions("error[E_EVAL_FOREIGN]: the REPL runs on the reference evaluator").mentions("Nothing was defined.").mentions("3 : Int");
    assert!(!r.all().contains("3 : Int\n3"), "the extern must not be callable:\n{}", r.dump());
}

// ---------------------------------------------------------------------------
// 9. Formatting

const FMT_MESSY: &str = r#"// leading comment
pub   extern"C"{
  // the handle
  type Counter   drop cm_counter_free
  fn cm_add( a:Int,b : Int )->Int!Foreign
  fn mul32(a: I32, b: I32) -> I32 =   "cm_mul32" ! Foreign   // aliased
  fn cm_fill(k: Int,   out buf: Bytes) -> I32 ! Foreign
  fn cm_note(x: Int)   ! Foreign
}

extern "C" {
  pub type Other drop cm_other_free
  pub fn cm_other_new() -> Other ! Foreign
  fn cm_hidden() -> Int ! Foreign
}
pub fn add(a: Int, b: Int) -> Int ! {Foreign, Diverge} { cm_add(a, b) }
"#;

const FMT_CANON: &str = r#"// leading comment
pub extern "C" {
  // the handle
  type Counter drop cm_counter_free
  fn cm_add(a: Int, b: Int) -> Int ! Foreign
  fn mul32(a: I32, b: I32) -> I32 = "cm_mul32" ! Foreign // aliased
  fn cm_fill(k: Int, out buf: Bytes) -> I32 ! Foreign
  fn cm_note(x: Int) ! Foreign
}

extern "C" {
  pub type Other drop cm_other_free
  pub fn cm_other_new() -> Other ! Foreign
  fn cm_hidden() -> Int ! Foreign
}

pub fn add(a: Int, b: Int) -> Int ! {Foreign, Diverge} {
  cm_add(a, b)
}
"#;

#[test]
fn fmt_round_trips_extern_blocks() {
    let t = Temp::new("fmt");
    t.write("messy.ker", FMT_MESSY);
    t.write("canon.ker", FMT_CANON);
    ker(&t.0, &["fmt", "--check", "messy.ker"]).fails(1, "not formatted");
    assert_eq!(ker(&t.0, &["fmt", "messy.ker"]).ok().out, FMT_CANON);
    ker(&t.0, &["fmt", "--check", "canon.ker"]).ok();
    assert_eq!(ker(&t.0, &["fmt", "canon.ker"]).ok().out, FMT_CANON);
    ker(&t.0, &["fmt", "--write", "messy.ker"]).ok();
    assert_eq!(t.read("messy.ker"), FMT_CANON);
    ker(&t.0, &["fmt", "--check", "messy.ker"]).ok();
    // The canonical c_math library is a fixed point too.
    t.write("lib.ker", &format!("{CM_EXTERNS}{CM_WRAPPERS}{CM_CERTIFIED}"));
    ker(&t.0, &["fmt", "--check", "lib.ker"]).ok();
}

// ---------------------------------------------------------------------------
// 10. Live OpenSSL 3 through a shim

#[cfg(target_os = "macos")]
#[test]
fn live_openssl3_through_extern_c() {
    assert!(
        Path::new("/opt/homebrew/opt/openssl@3/include/openssl/ssl.h").is_file() || Path::new("/usr/local/opt/openssl@3/include/openssl/ssl.h").is_file(),
        "expected Homebrew openssl@3 on this Mac"
    );
    let t = Temp::new("openssl");
    t.write(
        "tlsv/ker.toml",
        "[package]\nname = \"tlsv\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[native]\nc_sources = [\"csrc/ktls.c\"]\nheaders = [\"csrc/ktls.h\"]\n\n[native.macos]\nhomebrew = [\"openssl@3\"]\nlibs = [\"ssl\", \"crypto\"]\n\n[native.linux]\nlibs = [\"ssl\", \"crypto\"]\n",
    );
    t.write(
        "tlsv/csrc/ktls.h",
        "#ifndef KTLS_H\n#define KTLS_H\n#include <stddef.h>\n#include <stdint.h>\nuint64_t ktls_version_num(void);\nvoid ktls_version_text(uint8_t *buf, size_t cap, size_t *out_len);\nvoid *ktls_ctx_new(void);\nvoid ktls_ctx_free(void *ctx);\nuint8_t ktls_ctx_set_min_tls12(void *ctx);\nint64_t ktls_ctx_min_proto(void *ctx);\n#endif\n",
    );
    t.write(
        "tlsv/csrc/ktls.c",
        r#"#include "ktls.h"
#include <openssl/crypto.h>
#include <openssl/ssl.h>
#include <string.h>

uint64_t ktls_version_num(void) { return (uint64_t)OpenSSL_version_num(); }
void ktls_version_text(uint8_t *buf, size_t cap, size_t *out_len) {
    const char *s = OpenSSL_version(OPENSSL_VERSION);
    size_t n = strlen(s);
    if (n > cap) n = cap;
    memcpy(buf, s, n);
    *out_len = n;
}
void *ktls_ctx_new(void) { return SSL_CTX_new(TLS_client_method()); }
void ktls_ctx_free(void *ctx) { SSL_CTX_free((SSL_CTX *)ctx); }
uint8_t ktls_ctx_set_min_tls12(void *ctx) { return SSL_CTX_set_min_proto_version((SSL_CTX *)ctx, TLS1_2_VERSION) == 1; }
int64_t ktls_ctx_min_proto(void *ctx) { return (int64_t)SSL_CTX_get_min_proto_version((SSL_CTX *)ctx); }
"#,
    );
    t.write(
        "tlsv/src/lib.ker",
        "pub extern \"C\" {\n  type SslCtx drop ktls_ctx_free\n  fn ktls_version_num() -> U64 ! Foreign\n  fn ktls_version_text(out buf: Bytes) ! Foreign\n  fn ktls_ctx_new() -> Option[SslCtx] ! Foreign\n  fn ktls_ctx_set_min_tls12(c: SslCtx) -> Bool ! Foreign\n  fn ktls_ctx_min_proto(c: SslCtx) -> Int ! Foreign\n}\n\npub fn min_tls() -> Int ! {Foreign, Diverge} {\n  match ktls_ctx_new() {\n    Some(c) => {\n      let ok = ktls_ctx_set_min_tls12(c)\n      if ok { ktls_ctx_min_proto(c) } else { -1 }\n    },\n    None => -2,\n  }\n}\n",
    );
    write_app(
        &t,
        "app",
        &["tlsv"],
        "use tlsv\n\nfn main() -> () ! {Console, Foreign, Diverge} {\n  let text = match bytes::to_string(tlsv::ktls_version_text(128)) {\n    Some(s) => s,\n    None => \"?\",\n  }\n  println(\"text={text}\")\n  println(\"v3={tlsv::ktls_version_num() >= 805306368}\")\n  println(\"min={tlsv::min_tls()}\")\n}\n",
    );
    grant(&t, "app", &[("tlsv", FFI)]);
    for args in [&["run", "."][..], &["run", "--asan", "."][..]] {
        let r = ker(&t.path("app"), args);
        r.ok();
        let lines: Vec<&str> = r.out.lines().collect();
        assert_eq!(lines.len(), 3, "{}", r.dump());
        assert!(lines[0].starts_with("text=OpenSSL 3."), "{}", r.dump());
        assert_eq!(lines[1], "v3=true", "{}", r.dump());
        // TLS1_2_VERSION
        assert_eq!(lines[2], "min=771", "{}", r.dump());
    }
    let a = ker(&t.path("app"), &["audit", "."]);
    a.ok().mentions("  tlsv::ktls_ctx_new  C symbol `ktls_ctx_new`: void *ktls_ctx_new(void)").mentions("homebrew");
}

#[cfg(unix)]
#[test]
fn external_headers_invalidate_prototypes_and_native_test_results() {
    use std::os::unix::fs::PermissionsExt;
    let t = Temp::new("external-headers");
    write_native_pkg(
        &t, "demo",
        "pub extern \"C\" {\n  fn const_one() -> Int ! Foreign\n}\npub total fn one() -> Int {\n  const_one()\n}\ntest \"native\" {\n  let x = one()\n  assert(x == 1)\n}\n",
        "#include <stdint.h>\n#include <external.h>\nresult_t const_one(void);\n",
        "#include <stdint.h>\n#include <value.h>\nint64_t const_one(void) { return VALUE; }\n",
    );
    t.write("demo/ker.toml", &format!("{}pkg_config = [\"fixture\"]\n", t.read("demo/ker.toml")));
    t.write("include/external.h", "#include \"types.h\"\n");
    t.write("include/types.h", "typedef int64_t result_t;\n");
    t.write("include/value.h", "#define VALUE 1\n");
    certify(&t, "demo", &[("one", "const_one", false)]);
    let pc = t.write("bin/pkg-config", "#!/bin/sh\necho \"-I$INCLUDE\"\n");
    fs::set_permissions(&pc, fs::Permissions::from_mode(0o755)).unwrap();
    let path = std::env::join_paths(std::iter::once(t.path("bin")).chain(std::env::split_paths(&std::env::var_os("PATH").unwrap()))).unwrap();
    let run = |cmd: &str, target: &str| {
        let o = Command::new(KER).current_dir(t.path("demo")).args([cmd, "."])
            .env("PATH", &path).env("INCLUDE", t.path("include")).env("KER_TARGET_DIR", t.path(target)).output().unwrap();
        Run { code: o.status.code().unwrap_or(-1), out: String::from_utf8_lossy(&o.stdout).into_owned(), err: String::from_utf8_lossy(&o.stderr).into_owned() }
    };
    run("test", "warm").ok().mentions("0 hit(s), 1 ran");
    run("test", "warm").ok().mentions("1 hit(s), 0 ran");
    run("build", "warm").ok();
    t.write("include/types.h", "typedef int32_t result_t;\n");
    for cmd in ["build", "test"] {
        let warm = run(cmd, "warm");
        let clean = run(cmd, "clean");
        clean.fails(1, "E_EXTERN_SIG_MISMATCH");
        warm.fails(1, "E_EXTERN_SIG_MISMATCH");
    }
    t.write("include/types.h", "typedef int64_t result_t;\n");
    t.write("include/value.h", "#define VALUE 2\n");
    for target in ["warm", "clean"] {
        run("test", target).mentions("0 hit(s), 1 ran").mentions("1 failed");
    }
}
