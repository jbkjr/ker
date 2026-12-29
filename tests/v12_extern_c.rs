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
    ker(&t.path("dup"), &["check", "."]).fails(1, "E_EXTERN_DUPLICATE").mentions("`ok_fn`").mentions("lib.ker:3:");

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
        // ... and `ffi::close`, which runs the handle's C drop function.
        ("@exact\nfn fin(c: c_math::Counter) -> () ! Foreign {\n  ffi::close(c)\n}\n\nfn main() -> () ! {Foreign, Diverge} {\n  fin(c_math::cm_counter_new(1))\n}\n", "E_EXACT_FOREIGN"),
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
    // A handle dropped at the end of an `@exact` function's scope is memory
    // management.
    t.write("app/src/main.ker", "use c_math\n\n@exact\nfn keep(c: c_math::Counter) -> Int {\n  1\n}\n\nfn main() -> () ! {Console, Foreign, Diverge} {\n  println(\"{keep(c_math::cm_counter_new(1))}\")\n}\n");
    ker(&t.path("app"), &["check", "."]).ok();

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
        ker(&t.path("app"), &["check", "."]).fails(1, "E_FOREIGN_NOT_THREAD_SAFE").mentions("thread_safe = true").mentions("`c_math::cm_half`").mentions("`c_math::fast_half`");
    }
    // An uncertified extern performs `Foreign`, which no function that runs
    // on another thread may perform: a callback, a closure bound to a name,
    // an isolate or a task's cleanup function.
    for body in [
        "par_map([1.0, 2.0], c_math::cm_half)",
        "{\n    let g = fn(x) { c_math::cm_half(x) }\n    par_map([1.0, 2.0], g)\n  }",
        "match isolate::run(fn() { c_math::cm_half(9.0) }) {\n    Ok(v) => [v],\n    Err(_) => [],\n  }",
        "{\n    let (_, _) = task::group(fn() {\n      let t = task::spawn_finally(fn() { 1.0 }, fn() { c_math::cm_half(9.0) })\n      task::join(t)\n    })\n    [1.0]\n  }",
    ] {
        t.write("app/src/main.ker", &format!("use c_math\n\nfn main() -> () ! {{Console, Diverge, Foreign}} {{\n  let ys = {body}\n  println(\"{{ys}}\")\n}}\n"));
        let r = ker(&t.path("app"), &["check", "."]);
        assert!(r.code == 1 && (r.has_code("E_EFFECT_MISMATCH") || r.has_code("E_UNHANDLED_EFFECT")) && r.all().contains("`Foreign`"), "must be refused:\n{}", r.dump());
    }
    // Only the callback crosses to the pool: an argument computed before
    // the map starts runs on this thread.
    t.write("app/src/main.ker", "use c_math\n\nfn main() -> () ! {Console, Diverge} {\n  let ys = par_map([c_math::fast_half(4.0), 1.0], fn(x) { x + 1.0 })\n  println(\"{ys}\")\n}\n");
    assert_eq!(ker(&t.path("app"), &["run", "."]).ok().out, "[3.0, 2.0]\n");
    // Without `thread_safe = true` the original program is refused.
    t.write("app/src/main.ker", "use c_math\n\nfn main() -> () ! {Console, Diverge} {\n  let xs = par_map([1, 2, 3, 4, 5, 6, 7, 8], fn(x) { c_math::safe_add(x, x) })\n  println(\"{xs}\")\n}\n");
    let mut certs = certify_c_math(&t);
    certs[0].thread_safe = false;
    t.write("c_math/trust.ker", &trust_text(&certs));
    grant(&t, "app", &[("c_math", FFI)]);
    ker(&t.path("app"), &["run", "."]).fails(1, "E_FOREIGN_NOT_THREAD_SAFE").mentions("thread_safe = true");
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
        // Through a recursive group, and through a caller of one.
        ("mutual", "par_map(xs, mc)", "[1.5, 2.5, 4.5]"),
        ("mutual, a hop further", "par_map(xs, fd)", "[1.5, 2.5, 4.5]"),
    ];
    let program = |body: &str| {
        format!(
            "use c_math\n\nfn halve(x: Float) -> Float {{\n  c_math::fast_half(x)\n}}\n\nfn apply(xs: Array[Float], f) -> Array[Float] {{\n  par_map(xs, f)\n}}\n\n\
fn ma(x: Float, n: Int) -> Float {{\n  if n <= 0 {{ c_math::fast_half(x) }} else {{ mb(x, n - 1) }}\n}}\n\nfn mb(x: Float, n: Int) -> Float {{\n  ma(x, n - 1)\n}}\n\nfn mc(x: Float) -> Float {{\n  mb(x, 2)\n}}\n\n\
fn fa(x: Float, n: Int) -> Float {{\n  if n <= 0 {{ halve(x) }} else {{ fb(x, n - 1) }}\n}}\n\nfn fb(x: Float, n: Int) -> Float {{\n  fa(x, n - 1)\n}}\n\nfn fc(x: Float) -> Float {{\n  fb(x, 2)\n}}\n\nfn fd(x: Float) -> Float {{\n  fc(x)\n}}\n\nfn main() -> () ! {{Console, Diverge}} {{\n  let xs = [3.0, 5.0, 9.0]\n  let ys = {body}\n  println(\"{{ys}}\")\n}}\n"
        )
    };
    for (route, body, _) in routes {
        t.write("app/src/main.ker", &program(body));
        let r = ker(&t.path("app"), &["check", "."]);
        assert!(r.code == 1 && r.has_code("E_FOREIGN_NOT_THREAD_SAFE"), "route `{route}` must be refused:\n{}", r.dump());
        assert!(r.all().contains("through the wrapper `c_math::fast_half`"), "route `{route}` must name the wrapper:\n{}", r.dump());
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

/// A recursive group `r` that calls the pure-only `fast_half` on this
/// thread, and is given `f`, does not stop `m` from also handing `f` to
/// `par_map`: the marker stays with `r`, not with the functions it takes.
#[test]
fn a_function_given_to_a_group_reaching_a_pure_only_wrapper_may_still_go_to_par_map() {
    let t = Temp::new("unsync_arg");
    write_c_math(&t, CM_CERTIFIED);
    certify_c_math(&t);
    write_app(&t, "app", &["c_math"], "fn main() {}\n");
    grant(&t, "app", &[("c_math", FFI)]);
    let head = "use c_math\nfn halve(x: Float) -> Float { c_math::fast_half(x) }\n";
    let tail = "fn m(f) { r(f, 1.0) + par_map([1.0], f)[0] }\nfn main() -> () ! {Console, Diverge} { println(\"{m(fn(y) { y + 1.0 })}\") }\n";
    let cases = [
        ("alias of itself", "fn r(g, x) { if x <= 0.0 { let h = r; h(g, x - 1.0) } else { g(x) + halve(x) } }\n", "4.5"),
        ("calls itself", "fn r(g, x) { if x <= 0.0 { r(g, x - 1.0) } else { g(x) + halve(x) } }\n", "4.5"),
        (
            "mutual, through map and a lambda",
            "fn s(x: Float) -> Float { if x <= 0.0 { map([x], fn(y) { r(fn(z) { z }, y) })[0] } else { halve(x) } }\nfn r(g, x) { if x <= 0.0 { g(x) } else { s(x - 1.0) } }\n",
            "2.0",
        ),
        (
            "mutual, through map",
            "fn s(x: Float) -> Float { if x <= 0.0 { halve(x) } else { r(fn(y) { y }, x - 1.0) } }\nfn r(g, x) { if x <= 0.0 { g(x) } else { map([x], s)[0] } }\n",
            "2.0",
        ),
    ];
    for (label, group, want) in cases {
        t.write("app/src/main.ker", &format!("{head}{group}{tail}"));
        let r = ker(&t.path("app"), &["check", "."]);
        assert_eq!(r.code, 0, "{label} must check:\n{}", r.dump());
        let r = ker(&t.path("app"), &["run", "--native", "."]);
        assert!(r.code == 0 && r.out == format!("{want}\n"), "{label} must print {want}:\n{}", r.dump());
    }
}

/// A closure that reaches the pure-only `fast_half`, sent to `par_map` as
/// a value, is `NOT SEND`; the message says why in the user's terms and
/// names the trust.ker entry to review.
#[test]
fn not_send_for_a_closure_reaching_a_pure_only_wrapper_names_its_trust_entry() {
    let t = Temp::new("unsync_msg");
    write_c_math(&t, CM_CERTIFIED);
    certify_c_math(&t);
    write_app(&t, "app", &["c_math"], "fn main() {}\n");
    grant(&t, "app", &[("c_math", FFI)]);
    for main in [
        "use c_math\nfn main() -> () ! {Console, Diverge} {\n  let fs = [fn(x: Float) { c_math::fast_half(x) }]\n  let ys = par_map(fs, fn(f) { 1.0 })\n  println(\"{ys}\")\n}\n",
        "use c_math\nfn halve(x: Float) -> Float { c_math::fast_half(x) }\nfn main() -> () ! {Console, Diverge} {\n  let ys = par_map([halve], fn(f) { 1.0 })\n  println(\"{ys}\")\n}\n",
    ] {
        t.write("app/src/main.ker", main);
        let r = ker(&t.path("app"), &["check", "."]);
        r.fails(1, "E_NOT_SEND")
            .mentions("it is a closure that calls foreign code that trust.ker does not certify `thread_safe = true`")
            .mentions("add `thread_safe = true` to the entry `trusted pure fast_half` in the trust.ker of package `c_math`");
        assert!(!r.all().contains("Foreign~unsync"), "an internal label leaked:\n{}", r.dump());
    }
}

/// An extern is thread-safe only when every trust.ker entry for it says so.
/// When the wrapper sent to `par_map` says so and another of the same extern
/// does not, the message and the hint name that other entry, the hint as
/// trust.ker spells it, and following the hint makes the program run.
#[test]
fn thread_safety_of_a_shared_extern_names_the_entry_that_lacks_it() {
    const NEXT: &str = "pub total fn next(a: Int) -> Int {\n  cm_add(a, 1)\n}\n";
    for (entry, wrapper) in [("next", "c_math::next"), ("c_math::steps::next", "c_math::steps::next")] {
        let t = Temp::new("unsync_shared");
        let (in_lib, import) = if entry == "next" { (NEXT, "") } else { ("", "use c_math::steps\n") };
        write_c_math(&t, &format!("\npub total fn safe_add(a: Int, b: Int) -> Int {{\n  cm_add(a, b)\n}}\n\n{in_lib}"));
        if in_lib.is_empty() {
            t.write("c_math/src/steps.ker", &format!("use c_math::{{cm_add}}\n\n{NEXT}"));
        }
        let mut certs = certify(&t, "c_math", &[("safe_add", "cm_add", true), (entry, "cm_add", false)]);
        write_app(&t, "app", &["c_math"], &format!("use c_math\n{import}\nfn main() -> () ! {{Console, Diverge}} {{\n  let xs = par_map([1, 2], fn(x) {{ c_math::safe_add(x, x) }})\n  println(\"{{xs}}\")\n}}\n"));
        grant(&t, "app", &[("c_math", FFI)]);
        let r = ker(&t.path("app"), &["check", "."]);
        r.fails(1, "E_FOREIGN_NOT_THREAD_SAFE")
            .mentions("the extern `c_math::cm_add`, through the wrapper `c_math::safe_add`")
            .mentions(&format!("see `{wrapper}`"))
            .mentions(&format!("add `thread_safe = true` to the entry `trusted pure {entry}` in the trust.ker of package `c_math`"));
        assert!(!r.all().contains("trusted pure safe_add"), "`safe_add` already says `thread_safe = true`:\n{}", r.dump());

        certs[1].thread_safe = true;
        t.write("c_math/trust.ker", &trust_text(&certs));
        grant(&t, "app", &[("c_math", FFI)]);
        assert_eq!(ker(&t.path("app"), &["run", "."]).ok().out, "[2, 4]\n");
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

#[test]
fn native_tests_never_drop_their_sibling_tests() {
    // In a module with a test that runs natively, the evaluator's tests and
    // properties still run, in either order.
    let t = Temp::new("dup-native");
    write_native_pkg(
        &t,
        "dup1",
        "extern \"C\" {\n  fn c_id(x: Int) -> Int ! Foreign\n}\nitest \"native\" {\n  let v = c_id(1)\n  assert(v == 1)\n}\ntest \"pure\" {\n  assert(false)\n}\ntest \"prop\" (x: Int) {\n  false\n}\n",
        "#include <stdint.h>\nint64_t c_id(int64_t x);\n",
        "#include \"x.h\"\nint64_t c_id(int64_t x) { return x; }\n",
    );
    let r1 = ker(&t.path("dup1"), &["test", "--no-cache", "."]);
    assert_eq!(r1.code, 1, "sibling failing test & prop must run and fail:\n{}", r1.dump());
    r1.mentions("1 passed").mentions("2 failed");

    // Reverse order: passing pure test first, failing native itest second.
    write_native_pkg(
        &t,
        "dup2",
        "extern \"C\" {\n  fn c_id(x: Int) -> Int ! Foreign\n}\ntest \"pure\" {\n  assert(true)\n}\nitest \"native\" {\n  let v = c_id(1)\n  assert(v == 2)\n}\n",
        "#include <stdint.h>\nint64_t c_id(int64_t x);\n",
        "#include \"x.h\"\nint64_t c_id(int64_t x) { return x; }\n",
    );
    let r2 = ker(&t.path("dup2"), &["test", "--no-cache", "."]);
    assert_eq!(r2.code, 1, "failing native itest after passing pure test must fail:\n{}", r2.dump());
    r2.mentions("1 passed").mentions("1 failed");
}

/// A caller's time limit often kills only the process it started. The native
/// test program it leaves behind must end too.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn a_native_test_ends_with_the_ker_test_that_started_it() {
    use std::io::Read as _;
    use std::sync::mpsc::{channel, RecvTimeoutError};
    use std::time::Duration;
    let t = Temp::new("test-ends");
    // Holds a FIFO open for half a minute and ends by itself: it cannot be
    // left behind. Opening it for reading as well does not wait for a reader.
    write_native_pkg(
        &t,
        "demo",
        "extern \"C\" {\n  fn hold() -> Int ! Foreign\n}\nitest \"holds\" {\n  let v = hold()\n  assert(v == 1)\n}\n",
        "#include <stdint.h>\nint64_t hold(void);\n",
        r#"#include "x.h"
#include <fcntl.h>
#include <stdlib.h>
#include <unistd.h>
int64_t hold(void) {
    if (open(getenv("HOLD_FIFO"), O_RDWR) < 0) return 0;
    sleep(30);
    return 1;
}
"#,
    );
    let fifo = t.path("fifo");
    assert!(Command::new("mkfifo").arg(&fifo).status().unwrap().success());
    fs::create_dir(t.path("tmp")).unwrap();
    // An `itest` is never cached, so this run starts the program.
    let mut ker = Command::new(KER)
        .args(["test", "."])
        .current_dir(t.path("demo"))
        .env("KER_MEM_LIMIT_MB", "1024")
        .env("TMPDIR", t.path("tmp"))
        .env("HOLD_FIFO", &fifo)
        .env_remove("KER_TARGET_DIR")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // One message when the program has opened the FIFO, and one when nothing
    // holds it any more.
    let (tx, rx) = channel();
    std::thread::spawn(move || {
        let mut fifo = fs::File::open(fifo).unwrap();
        let _ = tx.send(());
        let _ = fifo.read_to_end(&mut Vec::new());
        let _ = tx.send(());
    });
    while let Err(e) = rx.recv_timeout(Duration::from_millis(100)) {
        assert_eq!(e, RecvTimeoutError::Timeout);
        if ker.try_wait().unwrap().is_some() {
            panic!("`ker test` ended before its test ran: {:?}", ker.wait_with_output().unwrap());
        }
    }
    ker.kill().unwrap();
    ker.wait().unwrap();
    // Well before the program ends by itself.
    assert!(rx.recv_timeout(Duration::from_secs(15)).is_ok(), "the test program outlived `ker test`");
}

#[test]
fn a_foreign_parameter_default_runs_only_where_a_call_omits_the_argument() {
    // The function answers for its default (the wrapper's certificate covers
    // it), but a run that passes every argument never executes it, so the
    // evaluator runs the program and samples the property.
    let t = Temp::new("foreign-default");
    let lib = "extern \"C\" {\n  fn c_id(x: Int) -> Int ! Foreign\n}\ntotal fn safe_id(x: Int) -> Int = c_id(x)\npub total fn choose(n: Int = safe_id(5)) -> Int { n }\ntest \"explicit\" (x: Int) { choose(x) == x }\n";
    write_native_pkg(&t, "dflt", lib, "#include <stdint.h>\nint64_t c_id(int64_t x);\n", "#include \"x.h\"\nint64_t c_id(int64_t x) { return x; }\n");
    certify(&t, "dflt", &[("safe_id", "c_id", true)]);
    let pkg = t.path("dflt");
    t.write("dflt/src/main.ker", "use dflt::choose\nfn main() ! Console { println(show(choose(31))) }\n");
    for args in [&["run", "--eval", "."][..], &["run", "--record", "trace.ndjson", "."]] {
        ker(&pkg, args).ok().mentions("31");
    }
    ker(&pkg, &["test", "--no-cache", "."]).ok().mentions("1 passed");

    // A call that omits the argument runs the default, so it runs natively.
    t.write("dflt/src/main.ker", "use dflt::choose\nfn main() ! Console { println(show(choose())) }\n");
    ker(&pkg, &["run", "--eval", "."]).fails(2, "E_EVAL_FOREIGN").mentions("dflt::c_id");
    ker(&pkg, &["run", "."]).ok().mentions("5");
    t.write("dflt/src/lib.ker", &format!("{lib}test \"omitted\" (x: Int) {{ choose() == 5 }}\n"));
    ker(&pkg, &["test", "--no-cache", "."]).fails(1, "E_NATIVE_PROPERTY_UNSUPPORTED").mentions("omitted");
}

#[test]
fn a_run_reaches_the_impls_its_own_uses_select_through_generic_code() {
    // `Val[Bool]` calls C and `Val[Int]` does not. Each program uses `Val`
    // through generic code at one type: at `Bool` it reaches C (the
    // evaluator refuses it), at `Int` it does not, so it runs on the
    // evaluator although the generic code could dispatch to the foreign impl.
    let t = Temp::new("foreign-dispatch");
    let lib = "extern \"C\" {\n  fn c_id(x: Int) -> Int ! Foreign\n}\npub total fn safe_id(x: Int) -> Int = c_id(x)\n";
    write_native_pkg(&t, "fx", lib, "#include <stdint.h>\nint64_t c_id(int64_t x);\n", "#include \"x.h\"\nint64_t c_id(int64_t x) { return x; }\n");
    certify(&t, "fx", &[("safe_id", "c_id", true)]);
    let head = "use fx::safe_id\ntrait Val[a] { total fn val(x: a) -> Int }\nimpl Val[Int] { total fn val(x: Int) -> Int { x } }\nimpl Val[Bool] { total fn val(x: Bool) -> Int { safe_id(7) } }\n";
    let get = "fn get(x: a) -> Int where Val[a] { val(x) }\n";
    let main = |e: &str| format!("fn main() ! Console {{ println(show({e})) }}\n");
    let boxed = "type Box[a] = Box(a)\nimpl Val[Box[a]] where Val[a] { total fn val(x: Box[a]) -> Int { match x { Box(y) => val(y) } } }\n";
    let chain = "trait D[a] {\n  total fn base(x: a) -> Int\n  total fn mid(x: a) -> Int { base(x) }\n  total fn outer(x: a) -> Int { mid(x) }\n}\nimpl D[Int] { total fn base(x: Int) -> Int { x } }\nimpl D[Bool] { total fn base(x: Bool) -> Int { safe_id(7) } }\n";
    let sub = "trait Sub[a] : Val[a] { total fn outer(x: a) -> Int { val(x) } }\nimpl Sub[Int] {}\nimpl Sub[Bool] {}\n";
    let cases: Vec<(&str, String)> = vec![
        ("an inferred bound", format!("fn get(x) {{ val(x) }}\n{}", main("get({V})"))),
        ("a supertrait method through a subtrait bound", format!("{sub}fn get(x: a) -> Int where Sub[a] {{ val(x) }}\n{}", main("get({V})"))),
        ("a conditional impl two deep", format!("{boxed}{get}{}", main("get(Box(Box({V})))"))),
        ("an associated type's bound", format!("trait Holder[h] {{\n  type Elem\n  total fn first(x: h) -> Elem\n}}\ntype Cell[a] = Cell(a)\nimpl Holder[Cell[a]] {{\n  type Elem = a\n  total fn first(x: Cell[a]) -> a {{ match x {{ Cell(y) => y }} }}\n}}\nfn get(x: h) -> Int where Holder[h, Elem = e], Val[e] {{ val(first(x)) }}\n{}", main("get(Cell({V}))"))),
        ("an inherited default calling its own trait's inherited default", format!("{chain}fn get(x: a) -> Int where D[a] {{ outer(x) }}\n{}", main("get({V}) + outer({V})"))),
        ("an inherited default calling another trait", format!("{sub}fn get(x: a) -> Int where Sub[a] {{ outer(x) }}\n{}", main("get({V}) + outer({V})"))),
        ("a generic function as a value", format!("{get}fn main() ! Console {{ let f = get; println(show(f({{V}}))) }}\n")),
        ("a generic function passed to a higher-order function", format!("{get}fn apply(f: (b) -> Int, x: b) -> Int {{ f(x) }}\n{}", main("apply(get, {V})"))),
        ("a generic function stored in data", format!("{get}struct H[b] {{ f: (b) -> Int }}\nfn main() ! Console {{ let h = H {{ f: get }}; let g = h.f; println(show(g({{V}}))) }}\n")),
        ("polymorphic recursion", format!("fn pr(x: a, n: Int) -> Int where Val[a] {{ if n <= 0 {{ val(x) }} else {{ pr(n, n - 1) + val(x) }} }}\n{}", main("pr({V}, 2)"))),
        ("a handler clause in generic code", format!("effect Ask[a] {{ ask(x: a) -> Int }}\nfn handled(x: a) -> Int where Val[a] {{ handle ask(x) {{ ask(y) => resume(val(y)) }} }}\n{}", main("handled({V})"))),
        ("a handler for an operation performed elsewhere", format!("effect Ask[a] {{ ask(x: a) -> Int }}\nfn asker(x: a) -> Int ! Ask[a] {{ ask(x) }}\nfn handler(f: () -> Int ! Ask[a]) -> Int where Val[a] {{ handle f() {{ ask(y) => resume(val(y)) }} }}\n{}", main("handler(fn() { asker({V}) })"))),
        ("a std trait's generic impl", format!("struct W[a] {{ v: a }}\nimpl Eq[W[a]] where Val[a] {{ fn eq(p: W[a], q: W[a]) -> Bool {{ val(p.v) == val(q.v) }} }}\nfn same(x: a) -> Bool where Eq[a] {{ x == x }}\n{}", main("same(W { v: {V} })"))),
        ("a generic local fn", format!("fn main() ! Console {{\n  fn loc(x: b) -> Int where Val[b] {{ val(x) }}\n  println(show(loc({{V}})))\n}}\n")),
        ("an unannotated local fn", format!("fn main() ! Console {{\n  fn loc(x) {{ val(x) }}\n  println(show(loc({{V}})))\n}}\n")),
        ("a generic local fn of a generic function", format!("fn get(x: a) -> Int where Val[a] {{\n  fn loc(y: b) -> Int where Val[b] {{ val(y) }}\n  loc(x)\n}}\n{}", main("get({V})"))),
        ("a local fn in a generic function", format!("fn get(x: a) -> Int where Val[a] {{\n  fn loc() -> Int {{ val(x) }}\n  loc()\n}}\n{}", main("get({V})"))),
        ("a generic function's parameter default", format!("trait Mk[a] {{ total fn mk() -> a }}\nimpl Mk[Int] {{ total fn mk() -> Int {{ 0 }} }}\nimpl Mk[Bool] {{ total fn mk() -> Bool {{ safe_id(7) == 7 }} }}\nfn get(x: a, n: a = mk()) -> Int where Mk[a] {{ 1 }}\n{}", main("get({V})"))),
    ];
    let pkg = t.path("fx");
    for (what, code) in &cases {
        for (ty, v, foreign) in [("Bool", "true", true), ("Int", "31", false)] {
            t.write("fx/src/main.ker", &format!("{head}{}", code.replace("{V}", v)));
            let r = ker(&pkg, &["run", "--eval", "."]);
            if foreign {
                assert!(r.code == 2 && r.has_code("E_EVAL_FOREIGN"), "{what} at {ty} reaches C, so the evaluator must refuse it:\n{}", r.dump());
            } else {
                assert_eq!(r.code, 0, "{what} at {ty} does not reach C, so the evaluator must run it:\n{}", r.dump());
            }
        }
    }
    // What a selected impl runs that its own bounds don't name: a
    // supertrait method through an impl with a predicate, and the iterator
    // of a `for` at an inferred type.
    for (body, foreign) in [("safe_id(77)", true), ("77", false)] {
        let sup = format!("struct W[a] {{ x: a }}\ntrait Base[a] {{ total fn value(x: a) -> Int }}\ntrait Sub[a] : Base[a] {{ total fn ok(x: a) -> Bool }}\nimpl Base[W[a]] {{ total fn value(x: W[a]) -> Int {{ {body} }} }}\nimpl Sub[W[a]] where Send[a] {{ total fn ok(x: W[a]) -> Bool {{ true }} }}\nfn work(y: a) -> Int where Sub[a] {{ value(y) }}\n{}", main("work(W { x: 1 })"));
        let iter = format!("struct It {{ n: Int }}\nstruct Bag[a] {{ x: a }}\nimpl Iterator[It] {{\n  type Item = Int\n  fn next(it: It) -> Option[(Int, It)] {{ if it.n < 2 {{ Some(({body}, It {{ n: 2 }})) }} else {{ None }} }}\n}}\nimpl Iterable[Bag[a]] {{\n  type Item = Int\n  type Iter = It\n  total fn iter(c: Bag[a]) -> It {{ It {{ n: 1 }} }}\n}}\nfn count(x) {{ var n = 0; for v in (Bag {{ x: x }}) {{ n += v }}; n }}\n{}", main("count(1)"));
        for (what, code) in [("a supertrait method through an impl with a predicate", sup), ("the iterator a `for` runs at an inferred type", iter)] {
            t.write("fx/src/main.ker", &format!("{head}{code}"));
            let r = ker(&pkg, &["run", "--eval", "."]);
            if foreign {
                assert!(r.code == 2 && r.has_code("E_EVAL_FOREIGN"), "{what} reaches C, so the evaluator must refuse it:\n{}", r.dump());
            } else {
                assert_eq!(r.code, 0, "{what} does not reach C, so the evaluator must run it:\n{}", r.dump());
            }
        }
    }
    // Checking a property also builds its generated collections, which
    // compares their elements. An effect law's comparison runs on the
    // evaluator, which can't call C.
    for (ty, v, foreign) in [("Bool", "true", true), ("Int", "31", false)] {
        let x = format!("struct X {{ x: Int }}\nimpl Ord[X] {{ total fn cmp(a: X, b: X) -> Ordering {{ cmp(val({v}) + a.x, val({v}) + b.x) }} }}\nimpl Eq[X] {{ total fn eq(a: X, b: X) -> Bool {{ val({v}) + a.x == val({v}) + b.x }} }}\nfn main() ! Console {{ println(\"x\") }}\n");
        let law = "effect E {\n  op() -> X\n  law same() { op() } == { op() }\n}\nfn run_e(body: () -> a ! {E | e}) -> a ! e = handle body() { op() => resume(X { x: 1 }) }\ntest laws E for run_e\n";
        for (what, prop) in [("a generated set", "test \"set\" (xs: Set[X]) { true }\n"), ("an effect law's observations", law)] {
            t.write("fx/src/main.ker", &format!("{head}{x}{prop}"));
            let r = ker(&pkg, &["test", "--no-cache", "."]);
            if foreign {
                let code = if prop.contains("law") { "E_EVAL_FOREIGN" } else { "E_NATIVE_PROPERTY_UNSUPPORTED" };
                assert!(r.code == 1 && r.has_code(code), "{what} at {ty} compares through C:\n{}", r.dump());
            } else {
                assert_eq!(r.code, 0, "{what} at {ty} runs on the evaluator:\n{}", r.dump());
            }
        }
    }
    // A law is a generic function that each impl's property runs.
    for (ty, foreign) in [("Bool", true), ("Int", false)] {
        let law = format!("fn get(x: a) -> Int where Val[a] {{ val(x) }}\ntrait L[a] : Val[a] {{\n  total fn l(x: a) -> Int\n  law same(x: a) {{ get(x) == get(x) }}\n}}\nimpl L[{ty}] {{ total fn l(x: {ty}) -> Int {{ 0 }} }}\nfn main() ! Console {{ println(\"x\") }}\n");
        t.write("fx/src/main.ker", &format!("{head}{law}"));
        let r = ker(&pkg, &["test", "--no-cache", "."]);
        if foreign {
            r.fails(1, "E_NATIVE_PROPERTY_UNSUPPORTED");
        } else {
            r.ok().mentions("1 passed");
        }
    }
}

#[test]
fn an_effect_law_runs_the_eq_impls_of_what_it_compares_only() {
    // `Eq[X]` calls C, and the unselected test compares an `X`. A law runs
    // it only where it compares an `X`: in the default handler state, or
    // in what a closure in that state captured. It does so on the
    // evaluator, which can't call C.
    let t = Temp::new("foreign-law");
    let lib = "extern \"C\" {\n  fn c_id(x: Int) -> Int ! Foreign\n}\npub total fn safe_id(x: Int) -> Int = c_id(x)\n";
    write_native_pkg(&t, "fl", lib, "#include <stdint.h>\nint64_t c_id(int64_t x);\n", "#include \"x.h\"\nint64_t c_id(int64_t x) { return x; }\n");
    certify(&t, "fl", &[("safe_id", "c_id", true)]);
    let pkg = t.path("fl");
    let head = "use fl::safe_id\nstruct X { x: Int }\ntest \"other\" { assert([X { x: 0 }] != [X { x: 1 }]) }\neffect E {\n  op(x: X) -> Int\n  law same() { op(X { x: 1 }) } == { op(X { x: 1 }) }\n}\nfn main() ! Console { println(\"x\") }\n";
    let state = "fn run_e(body: () -> a ! {E | e}) -> a ! e = handle body() state st = (X { x: 1 }) { op(x) => resume(st.x) }\n";
    let held = "fn hold(x: X) -> () -> X { fn() { x } }\nfn run_e(body: () -> a ! {E | e}) -> a ! e = handle body() state st = hold(X { x: 1 }) { op(x) => resume(st().x) }\n";
    let stateless = "fn run_e(body: () -> a ! {E | e}) -> a ! e = handle body() { op(x) => resume(x.x) }\n";
    let cases = [
        ("the final state", format!("{state}test laws E for run_e\n"), true),
        ("a closure's captures in the final state", format!("{held}test laws E for run_e\n"), true),
        ("a state left out", format!("{state}test laws E for run_e without state\n"), false),
        ("a state observed through obs", format!("{state}fn obs() -> Int ! E {{ op(X {{ x: 2 }}) }}\ntest laws E for run_e by obs\n"), false),
        ("the recorded operation arguments", format!("{stateless}test laws E for run_e\n"), false),
    ];
    for (eq, foreign_eq) in [("safe_id(a.x) == b.x", true), ("a.x == b.x", false)] {
        for (what, code, compares_x) in &cases {
            t.write("fl/src/main.ker", &format!("{head}impl Eq[X] {{ total fn eq(a: X, b: X) -> Bool {{ {eq} }} }}\n{code}"));
            let r = ker(&pkg, &["test", "--no-cache", "--filter", "law", "."]);
            if foreign_eq && *compares_x {
                assert!(r.code == 1 && r.has_code("E_EVAL_FOREIGN"), "a law comparing {what} runs `Eq[X]`:\n{}", r.dump());
            } else {
                assert!(r.code == 0 && r.out.contains("1 passed"), "a law comparing {what} runs on the evaluator:\n{}", r.dump());
            }
        }
    }
}

#[test]
fn a_comparison_stops_at_a_fields_override_inside_a_generic_type() {
    // `Boxed[X]` holds only a `Wrap[X]`, whose own `Eq` never looks at the
    // `X`, so the property never runs `Eq[X]` (which calls C and which the
    // unselected test compares with).
    let t = Temp::new("foreign-override");
    let lib = "extern \"C\" {\n  fn c_id(x: Int) -> Int ! Foreign\n}\npub total fn safe_id(x: Int) -> Int = c_id(x)\n";
    write_native_pkg(&t, "fo", lib, "#include <stdint.h>\nint64_t c_id(int64_t x);\n", "#include \"x.h\"\nint64_t c_id(int64_t x) { return x; }\n");
    certify(&t, "fo", &[("safe_id", "c_id", true)]);
    let pkg = t.path("fo");
    let head = "use fo::safe_id\nstruct X { x: Int }\nimpl Eq[X] { total fn eq(a: X, b: X) -> Bool { safe_id(a.x) == b.x } }\nstruct Wrap[a] { v: a }\nstruct Boxed[a] { value: Wrap[a] }\ntest \"other\" { assert([X { x: 2 }] != [X { x: 3 }]) }\ntest \"pure\" (n: Int) { let b = Boxed { value: Wrap { v: X { x: n } } }; [b] == [b] }\nfn main() ! Console { println(\"x\") }\n";
    t.write("fo/src/main.ker", &format!("{head}impl Eq[Wrap[X]] {{ total fn eq(a: Wrap[X], b: Wrap[X]) -> Bool {{ true }} }}\n"));
    ker(&pkg, &["test", "--no-cache", "--filter", "pure", "."]).ok().mentions("1 passed");
    t.write("fo/src/main.ker", &head);
    ker(&pkg, &["test", "--no-cache", "--filter", "pure", "."]).fails(1, "E_NATIVE_PROPERTY_UNSUPPORTED");
}

#[test]
fn a_property_runs_the_invariants_of_its_inputs() {
    // The property itself calls no C. Each `X` it is given is checked first.
    let t = Temp::new("foreign-invariant");
    let lib = "extern \"C\" {\n  fn c_id(x: Int) -> Int ! Foreign\n}\npub total fn safe_id(x: Int) -> Int = c_id(x)\n";
    write_native_pkg(&t, "fi", lib, "#include <stdint.h>\nint64_t c_id(int64_t x);\n", "#include \"x.h\"\nint64_t c_id(int64_t x) { return x; }\n");
    certify(&t, "fi", &[("safe_id", "c_id", true)]);
    let pkg = t.path("fi");
    let test = "test \"held\" (x: X) { 1 < 2 }\ntest \"other\" { assert(X { x: 1 }.x == 1) }\nfn main() ! Console { println(\"x\") }\n";
    t.write("fi/src/main.ker", &format!("use fi::safe_id\nstruct X {{ x: Int }}\n  invariant safe_id(x) == x\n{test}"));
    ker(&pkg, &["test", "--no-cache", "--filter", "held", "."]).fails(1, "E_NATIVE_PROPERTY_UNSUPPORTED");
    t.write("fi/src/main.ker", &format!("struct X {{ x: Int }}\n  invariant x == x + 0\n{test}"));
    ker(&pkg, &["test", "--no-cache", "--filter", "held", "."]).ok().mentions("1 passed");
}

#[test]
fn a_local_fn_declared_in_an_assignment_index_is_code_its_function_runs() {
    let t = Temp::new("foreign-place");
    let lib = "extern \"C\" {\n  fn c_id(x: Int) -> Int ! Foreign\n}\ntotal fn safe_id(x: Int) -> Int = c_id(x)\npub fn setval(x: Int) -> Int {\n  var xs = [0, 0]\n  xs[{ fn idx(n: Int) -> Int { safe_id(n) }; idx(x) }] = 7\n  xs[0]\n}\ntest \"index\" {\n  let v = setval(0)\n  assert(v == 7)\n}\n";
    write_native_pkg(&t, "place", lib, "#include <stdint.h>\nint64_t c_id(int64_t x);\n", "#include \"x.h\"\nint64_t c_id(int64_t x) { return x; }\n");
    certify(&t, "place", &[("safe_id", "c_id", true)]);
    let pkg = t.path("place");
    t.write("place/src/main.ker", "use place::setval\nfn main() ! Console { println(show(setval(0))) }\n");
    ker(&pkg, &["run", "--eval", "."]).fails(2, "E_EVAL_FOREIGN").mentions("place::c_id");
    ker(&pkg, &["run", "."]).ok().mentions("7");
    ker(&pkg, &["test", "--no-cache", "."]).ok().mentions("1 passed");
}

#[test]
fn the_audit_lists_every_definition_that_may_run_foreign_code() {
    // `Val.outer` reaches C through the default it calls; `generic` and
    // `via_local` (through its local fn) through whichever impl of `D` their
    // caller picks; `pure_use` and `local_at_int` pick one that does not.
    let t = Temp::new("foreign-audit");
    let lib = "extern \"C\" {\n  fn c_id(x: Int) -> Int ! Foreign\n}\ntotal fn safe_id(x: Int) -> Int = c_id(x)\n\
pub trait Val[a] {\n  total fn val(x: a) -> Int { safe_id(7) }\n  total fn outer(x: a) -> Int { val(x) }\n}\nimpl Val[Int] {}\npub total fn get(x: Int) -> Int { outer(x) }\n\
pub trait D[a] {\n  total fn base(x: a) -> Int\n  total fn mid(x: a) -> Int { base(x) }\n  total fn top(x: a) -> Int { mid(x) }\n}\n\
impl D[Int] { total fn base(x: Int) -> Int { x } }\nimpl D[Bool] { total fn base(x: Bool) -> Int { safe_id(7) } }\n\
pub total fn generic(x: a) -> Int where D[a] { top(x) }\npub total fn pure_use(x: Int) -> Int { top(x) }\n\
pub total fn via_local(x: a) -> Int where D[a] {\n  total fn loc() -> Int { top(x) }\n  loc()\n}\npub total fn local_at_int(x: Int) -> Int {\n  total fn loc(y: b) -> Int where D[b] { top(y) }\n  loc(x)\n}\n";
    write_native_pkg(&t, "fa", lib, "#include <stdint.h>\nint64_t c_id(int64_t x);\n", "#include \"x.h\"\nint64_t c_id(int64_t x) { return x; }\n");
    certify(&t, "fa", &[("safe_id", "c_id", true)]);
    let r = ker(&t.path("fa"), &["audit", "--json", "."]);
    r.ok();
    let j = ker::json::Json::parse(&r.out).unwrap();
    let foreign: Vec<&str> = j.get("foreign").and_then(|f| f.get("definitions")).and_then(|a| a.as_array()).unwrap().iter().filter_map(|v| v.as_str()).collect();
    assert_eq!(foreign, ["D.mid", "D.top", "D[Bool].base", "Val.outer", "Val.val", "c_id", "generic", "get", "safe_id", "via_local"]);
}

#[test]
fn top_level_let_calling_trusted_pure_extern_c_does_not_break_tests() {
    // A top-level `let` calling a certified `trusted pure`
    // extern "C" wrapper must not break native-only runs or pure tests.
    let t = Temp::new("global-extern");
    write_native_pkg(
        &t,
        "global_let",
        "extern \"C\" {\n  fn c_id(x: Int) -> Int ! Foreign\n}\nfn safe_id(x: Int) -> Int { c_id(x) }\nlet g: Int = safe_id(10)\n\ntest \"pure_test\" { assert(1 + 1 == 2) }\ntest \"native_test\" { assert(g == 10) }\n",
        "#include <stdint.h>\nint64_t c_id(int64_t x);\n",
        "#include \"x.h\"\nint64_t c_id(int64_t x) { return x; }\n",
    );
    certify(&t, "global_let", &[("safe_id", "c_id", false)]);
    ker(&t.path("global_let"), &["test", "--no-cache", "--filter", "native_test", "."]).ok().mentions("1 passed");
    ker(&t.path("global_let"), &["test", "--no-cache", "."]).ok().mentions("2 passed");
}

#[test]
fn tests_reaching_extern_c_via_eq_ord_or_interpolation_route_natively() {
    // Tests reaching extern "C" through `==`, `<`, or string
    // interpolation (`Show`) must route natively, and props must report
    // `E_NATIVE_PROPERTY_UNSUPPORTED`.
    let t = Temp::new("op-interp-extern");
    write_native_pkg(
        &t,
        "op_interp",
        r#"extern "C" {
  fn c_id(x: Int) -> Int ! Foreign
}
fn safe_id(x: Int) -> Int { c_id(x) }

struct Boxed { v: Int }
impl Eq[Boxed] { fn eq(a: Boxed, b: Boxed) -> Bool { safe_id(a.v) == safe_id(b.v) } }
impl Ord[Boxed] { fn cmp(a: Boxed, b: Boxed) -> Ordering { cmp(safe_id(a.v), safe_id(b.v)) } }
impl Show[Boxed] { fn show(a: Boxed) -> String { show(safe_id(a.v)) } }

test "eq_uses_c" { assert(Boxed { v: 1 } == Boxed { v: 1 }) }
test "lt_uses_c" { assert(Boxed { v: 1 } < Boxed { v: 2 }) }
test "interp_uses_c" { let s = "{Boxed { v: 5 }}"; assert(s == "5") }
"#,
        "#include <stdint.h>\nint64_t c_id(int64_t x);\n",
        "#include \"x.h\"\nint64_t c_id(int64_t x) { return x; }\n",
    );
    certify(&t, "op_interp", &[("safe_id", "c_id", true)]);
    ker(&t.path("op_interp"), &["test", "--no-cache", "."]).ok().mentions("3 passed");
    ker(&t.path("op_interp"), &["test", "--asan", "--no-cache", "."]).ok().mentions("3 passed");

    // A property reaching C via `==` must be rejected upfront as unsupported natively.
    t.write(
        "op_interp/src/lib.ker",
        &format!("{}\ntest \"prop_uses_c\" (b: Boxed) {{ b == b }}\n", t.read("op_interp/src/lib.ker")),
    );
    ker(&t.path("op_interp"), &["test", "--no-cache", "."]).fails(1, "E_NATIVE_PROPERTY_UNSUPPORTED");
}

#[test]
fn trust_ker_refuses_externs_reached_through_closures_first_class_values_and_boxes() {
    let t = Temp::new("trust-closures");
    let h = "#include <stdint.h>\nint64_t tp_bump(int64_t x);\n";
    let c = "#include \"x.h\"\nstatic int64_t g = 0;\nint64_t tp_bump(int64_t x) { g += x; return g; }\n";

    // (a) Single package, no struct: a `thread_safe = false`
    // wrapper passing `fn(x) { tp_bump(x) }` to a fixed-pure helper calling `par_map`
    // must be rejected with `E_FOREIGN_NOT_THREAD_SAFE`.
    let lib_par = r#"extern "C" {
  fn tp_bump(x: Int) -> Int ! Foreign
}

fn run_it(f: (Int) -> Int) -> Array[Int] ! {Diverge} {
  par_map([1, 2, 3, 4], f)
}

pub fn leak_par() -> Array[Int] ! {Diverge} {
  run_it(fn(x: Int) { tp_bump(x) })
}
"#;
    write_native_pkg(&t, "p_par", lib_par, h, c);
    let native_par = {
        let resolved = resolve_workspace(&t.path("p_par"), &ResolveOptions::default()).unwrap();
        resolved.packages["p_par"].native_digest.clone().unwrap()
    };
    let leak_par_src = "pub fn leak_par() -> Array[Int] ! {Diverge} {\n  run_it(fn(x: Int) { tp_bump(x) })\n}";
    let run_it_src = "fn run_it(f: (Int) -> Int) -> Array[Int] ! {Diverge} {\n  par_map([1, 2, 3, 4], f)\n}";
    let mut buf = String::from(leak_par_src);
    buf.push_str("\n\0ker.trust.helpers/v1\0");
    buf.push_str("p_par::run_it\0");
    buf.push_str(run_it_src);
    buf.push('\0');
    let src_par = ker::pkg::digest_of(buf.as_bytes());
    t.write(
        "p_par/trust.ker",
        &trust_text(&[Cert { wrapper: "leak_par", symbol: "tp_bump", thread_safe: false, native: native_par.clone(), source: src_par }]),
    );
    ker(&t.path("p_par"), &["check", "."]).fails(1, "E_FOREIGN_NOT_THREAD_SAFE");

    // (b) First-class extern value inside a `thread_safe = true` wrapper must NOT
    // strip `Foreign`/`Diverge`.
    let lib_fc = r#"extern "C" {
  fn tp_bump(x: Int) -> Int ! Foreign
}

fn apply_pure(f: (Int) -> Int) -> Int {
  f(1)
}

pub fn leak_fc() -> Int {
  apply_pure(tp_bump)
}
"#;
    write_native_pkg(&t, "p_fc", lib_fc, h, c);
    let native_fc = {
        let resolved = resolve_workspace(&t.path("p_fc"), &ResolveOptions::default()).unwrap();
        resolved.packages["p_fc"].native_digest.clone().unwrap()
    };
    let leak_fc_src = "pub fn leak_fc() -> Int {\n  apply_pure(tp_bump)\n}";
    let apply_src = "fn apply_pure(f: (Int) -> Int) -> Int {\n  f(1)\n}";
    let mut buf_fc = String::from(leak_fc_src);
    buf_fc.push_str("\n\0ker.trust.helpers/v1\0");
    buf_fc.push_str("p_fc::apply_pure\0");
    buf_fc.push_str(apply_src);
    buf_fc.push('\0');
    let src_fc = ker::pkg::digest_of(buf_fc.as_bytes());
    t.write(
        "p_fc/trust.ker",
        &trust_text(&[Cert { wrapper: "leak_fc", symbol: "tp_bump", thread_safe: true, native: native_fc, source: src_fc }]),
    );
    let r_fc = ker(&t.path("p_fc"), &["check", "."]);
    assert!(r_fc.code == 1 && (r_fc.has_code("E_EFFECT_MISMATCH") || r_fc.has_code("E_UNHANDLED_EFFECT")), "first-class extern must keep Foreign/Diverge:\n{}", r_fc.dump());

    // (c) Struct / alias wrapping a function in a `trusted pure` wrapper signature
    // must be rejected with `E_TRUST_FOREIGN`.
    let lib_box = r#"extern "C" {
  fn tp_bump(x: Int) -> Int ! Foreign
}

pub struct FnBox { f: (Int) -> Int }
pub alias FnAlias = FnBox

pub total fn leak_box() -> FnAlias {
  let _ = tp_bump(0)
  FnBox { f: fn(x) { x } }
}
"#;
    write_native_pkg(&t, "p_box", lib_box, h, c);
    let native_box = {
        let resolved = resolve_workspace(&t.path("p_box"), &ResolveOptions::default()).unwrap();
        resolved.packages["p_box"].native_digest.clone().unwrap()
    };
    let leak_box_src = "pub total fn leak_box() -> FnAlias {\n  let _ = tp_bump(0)\n  FnBox { f: fn(x) { x } }\n}";
    let src_box = ker::pkg::digest_of(leak_box_src.as_bytes());
    t.write(
        "p_box/trust.ker",
        &trust_text(&[Cert { wrapper: "leak_box", symbol: "tp_bump", thread_safe: false, native: native_box, source: src_box }]),
    );
    ker(&t.path("p_box"), &["check", "."]).fails(1, "E_TRUST_FOREIGN");

    // (d) Control: ordinary `thread_safe = false` wrapper calling C through
    // effect-polymorphic `list::map(xs, fn(x) { tp_bump(x) })` must still compile and run.
    let lib_ok = r#"use std::list::{List}

extern "C" {
  fn tp_bump(x: Int) -> Int ! Foreign
}

pub fn map_bump(xs: List[Int]) -> List[Int] ! {Diverge} {
  list::map(xs, fn(x) { tp_bump(x) })
}

test "map_bump works" {
  let out = map_bump([1, 2, 3].to_list())
  assert(out.to_array() == [1, 3, 6])
}
"#;
    write_native_pkg(&t, "p_ok", lib_ok, h, c);
    certify(&t, "p_ok", &[("map_bump", "tp_bump", false)]);
    ker(&t.path("p_ok"), &["test", "--no-cache", "."]).ok().mentions("1 passed");
}

#[test]
fn an_extern_drop_cannot_be_a_callable_fn_but_handles_may_share_one() {
    let t = Temp::new("drop-dup");
    let h = "#include <stdint.h>\nvoid *de_new(void);\nvoid de_free(void *p);\n";
    let c = "#include \"x.h\"\n#include <stdlib.h>\nvoid *de_new(void) { return malloc(8); }\nvoid de_free(void *p) { free(p); }\n";

    // Declaring a handle's `drop` symbol as a callable `extern "C" fn` must fail `E_EXTERN_DUPLICATE`.
    let lib_bad1 = r#"extern "C" {
  type H drop de_free
  fn de_new() -> H ! Foreign
  fn de_free(h: H) -> Unit ! Foreign
}
"#;
    write_native_pkg(&t, "bad1", lib_bad1, h, c);
    ker(&t.path("bad1"), &["check", "."]).fails(1, "E_EXTERN_DUPLICATE").mentions("lib.ker:4:");

    // Same in reverse order (`fn` declared before `type ... drop`).
    let lib_bad2 = r#"extern "C" {
  fn de_free(h: H) -> Unit ! Foreign
  type H drop de_free
  fn de_new() -> H ! Foreign
}
"#;
    write_native_pkg(&t, "bad2", lib_bad2, h, c);
    ker(&t.path("bad2"), &["check", "."]).fails(1, "E_EXTERN_DUPLICATE").mentions("lib.ker:3:");

    // Control: two handle types sharing one `drop` function remain valid and memory-safe.
    let h_ok = "#include <stdint.h>\nvoid *de_new1(void);\nvoid *de_new2(void);\nvoid de_free(void *p);\n";
    let c_ok = "#include \"x.h\"\n#include <stdlib.h>\nvoid *de_new1(void) { return malloc(8); }\nvoid *de_new2(void) { return malloc(8); }\nvoid de_free(void *p) { free(p); }\n";
    let lib_ok = r#"extern "C" {
  type H1 drop de_free
  type H2 drop de_free
  fn de_new1() -> H1 ! Foreign
  fn de_new2() -> H2 ! Foreign
}

itest "shared drop runs cleanly" {
  let _a = de_new1()
  let _b = de_new2()
  assert(true)
}
"#;
    write_native_pkg(&t, "ok_shared", lib_ok, h_ok, c_ok);
    ker(&t.path("ok_shared"), &["test", "--asan", "--no-cache", "."]).ok().mentions("1 passed");
}

#[test]
fn an_object_like_macro_in_a_header_is_not_an_extern_function() {
    let t = Temp::new("macro");
    let h = "#include <stdint.h>\nint64_t real_fn(int64_t x);\n#define fake_fn real_fn\n";
    let c = "#include <stdint.h>\nint64_t real_fn(int64_t x) { return x + 100; }\nint64_t fake_fn(int64_t a, int64_t b, int64_t c, int64_t d) { return a + b + c + d; }\n";
    let lib = r#"extern "C" {
  fn fake_fn(x: Int) -> Int ! Foreign
}

itest "calls fake_fn" {
  let v = fake_fn(42)
  assert(v == 142)
}
"#;
    write_native_pkg(&t, "macro_pkg", lib, h, c);
    ker(&t.path("macro_pkg"), &["test", "--no-cache", "."]).fails(1, "E_EXTERN_SIG_MISMATCH");

    // Even when the macro redirects to a same-ABI function, reject it because
    // `__asm__` binds the raw symbol name rather than the macro target.
    let h_same = "#include <stdint.h>\nint64_t real_fn(int64_t x);\n#define alias_fn real_fn\n";
    let c_same = "#include <stdint.h>\nint64_t real_fn(int64_t x) { return x + 100; }\nint64_t alias_fn(int64_t x) { return x - 100; }\n";
    let lib_same = r#"extern "C" {
  fn alias_fn(x: Int) -> Int ! Foreign
}

itest "calls alias_fn" {
  let v = alias_fn(42)
  assert(v == 142)
}
"#;
    write_native_pkg(&t, "macro_same", lib_same, h_same, c_same);
    ker(&t.path("macro_same"), &["test", "--no-cache", "."]).fails(1, "E_EXTERN_SIG_MISMATCH");

    // A macro next to a real declaration is ordinary C: the function is called.
    let h_fn = "#include <stdint.h>\nint64_t both(int64_t x);\n#define both(x) (both(x) + 1)\n";
    let c_fn = "#include \"x.h\"\n#undef both\nint64_t both(int64_t x) { return x * 2; }\n";
    let lib_fn = "extern \"C\" {\n  fn both(x: Int) -> Int ! Foreign\n}\n\nitest \"calls the function\" {\n  let v = both(21)\n  assert(v == 42)\n}\n";
    write_native_pkg(&t, "macro_fn", lib_fn, h_fn, c_fn);
    ker(&t.path("macro_fn"), &["test", "--no-cache", "."]).ok();
}

#[test]
fn trust_ker_refuses_foreign_handles_wrapped_in_types() {
    let t = Temp::new("handle-wrap");
    let h = "#include <stdint.h>\nvoid *hp_new(int64_t x);\nint64_t hp_bump(void *p);\nvoid hp_free(void *p);\n";
    let c = "#include \"x.h\"\n#include <stdlib.h>\nvoid *hp_new(int64_t x) { int64_t *p = malloc(sizeof *p); *p = x; return p; }\nint64_t hp_bump(void *p) { return ++(*(int64_t *)p); }\nvoid hp_free(void *p) { free(p); }\n";
    let lib = r#"extern "C" {
  type Boxed drop hp_free
  fn hp_new(x: Int) -> Boxed ! Foreign
  fn hp_bump(p: Boxed) -> Int ! Foreign
}

pub struct HWrap { h: Boxed }
pub struct Outer { w: HWrap }
pub enum MaybeH { Yes(Boxed), No }
pub struct GenWrap[a] { v: a }

pub total fn mk_wrap(x: Int) -> HWrap {
  HWrap { h: hp_new(x) }
}

pub total fn bump_wrap(w: HWrap) -> Int {
  hp_bump(w.h)
}

pub total fn mk_outer(x: Int) -> Outer {
  Outer { w: HWrap { h: hp_new(x) } }
}

pub total fn mk_maybe(x: Int) -> MaybeH {
  MaybeH::Yes(hp_new(x))
}

pub total fn mk_gen(x: Int) -> GenWrap[Boxed] {
  GenWrap { v: hp_new(x) }
}
"#;
    write_native_pkg(&t, "hpkg", lib, h, c);
    let native = {
        let resolved = resolve_workspace(&t.path("hpkg"), &ResolveOptions::default()).unwrap();
        resolved.packages["hpkg"].native_digest.clone().unwrap()
    };
    for (wrapper, symbol) in [
        ("mk_wrap", "hp_new"),
        ("bump_wrap", "hp_bump"),
        ("mk_outer", "hp_new"),
        ("mk_maybe", "hp_new"),
        ("mk_gen", "hp_new"),
    ] {
        t.write(
            "hpkg/trust.ker",
            &trust_text(&[Cert { wrapper, symbol, thread_safe: false, native: native.clone(), source: UNREVIEWED.into() }]),
        );
        ker(&t.path("hpkg"), &["check", "."]).fails(1, "E_TRUST_FOREIGN_HANDLE");
    }
}

#[test]
fn cross_package_extern_mismatches_and_drop_collisions_are_rejected() {
    let t = Temp::new("cross-pkg");

    // (a) Incompatible C prototypes across two dependency packages -> E_EXTERN_SIG_MISMATCH.
    write_native_pkg(
        &t,
        "pkg_a",
        "pub extern \"C\" {\n  fn collide_sym(x: Int) -> Int ! Foreign\n}\n",
        "#include <stdint.h>\nint64_t collide_sym(int64_t x);\n",
        "#include \"x.h\"\nint64_t collide_sym(int64_t x) { return x + 1; }\n",
    );
    t.write(
        "pkg_b/ker.toml",
        "[package]\nname = \"pkg_b\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[native]\nheaders = [\"csrc/b.h\"]\nc_sources = [\"csrc/b.c\"]\n",
    );
    t.write("pkg_b/csrc/b.h", "#include <stdint.h>\nvoid *collide_sym(int64_t x);\nvoid b_drop(void *p);\n");
    t.write("pkg_b/csrc/b.c", "#include <stdlib.h>\nvoid b_drop(void *p) { free(p); }\n");
    t.write(
        "pkg_b/src/lib.ker",
        "pub extern \"C\" {\n  type FakePtr drop b_drop\n  fn collide_sym(x: Int) -> FakePtr ! Foreign\n}\n",
    );
    write_app(
        &t,
        "app_mismatch",
        &["pkg_a", "pkg_b"],
        "use pkg_a\nuse pkg_b\nfn main() -> () ! {Foreign, Diverge} {\n  let _ = pkg_a::collide_sym(1)\n  let _ = pkg_b::collide_sym(2)\n}\n",
    );
    grant(&t, "app_mismatch", &[("pkg_a", FFI), ("pkg_b", FFI)]);
    ker(&t.path("app_mismatch"), &["check", "."]).fails(1, "E_EXTERN_SIG_MISMATCH");

    // (b) Private externs colliding across two dependency packages -> still E_EXTERN_SIG_MISMATCH.
    write_native_pkg(
        &t,
        "priv_a",
        "extern \"C\" {\n  fn priv_collide(x: Int) -> Int ! Foreign\n}\npub fn call_a(x: Int) -> Int ! {Foreign, Diverge} { priv_collide(x) }\n",
        "#include <stdint.h>\nint64_t priv_collide(int64_t x);\n",
        "#include \"x.h\"\nint64_t priv_collide(int64_t x) { return x; }\n",
    );
    write_native_pkg(
        &t,
        "priv_b",
        "extern \"C\" {\n  fn priv_collide(x: Float) -> Float ! Foreign\n}\npub fn call_b(x: Float) -> Float ! {Foreign, Diverge} { priv_collide(x) }\n",
        "#include <stdint.h>\ndouble priv_collide(double x);\n",
        "#include \"x.h\"\ndouble priv_collide(double x) { return x; }\n",
    );
    write_app(
        &t,
        "app_priv",
        &["priv_a", "priv_b"],
        "use priv_a\nuse priv_b\nfn main() -> () ! {Foreign, Diverge} {\n  let _ = priv_a::call_a(1)\n  let _ = priv_b::call_b(1.0)\n}\n",
    );
    grant(&t, "app_priv", &[("priv_a", FFI), ("priv_b", FFI)]);
    ker(&t.path("app_priv"), &["check", "."]).fails(1, "E_EXTERN_SIG_MISMATCH");

    // (c) Cross-package `fn`-vs-`drop` collision -> E_EXTERN_DUPLICATE.
    write_native_pkg(
        &t,
        "drop_a",
        "pub extern \"C\" {\n  type H drop cross_free\n  fn cross_new() -> H ! Foreign\n}\n",
        "#include <stdint.h>\nvoid *cross_new(void);\nvoid cross_free(void *p);\n",
        "#include \"x.h\"\n#include <stdlib.h>\nvoid *cross_new(void) { return malloc(8); }\nvoid cross_free(void *p) { free(p); }\n",
    );
    write_native_pkg(
        &t,
        "drop_b",
        "pub extern \"C\" {\n  fn cross_free(x: Int) -> Unit ! Foreign\n}\n",
        "#include <stdint.h>\nvoid cross_free(int64_t x);\n",
        "#include \"x.h\"\nvoid cross_free(int64_t x) { (void)x; }\n",
    );
    write_app(
        &t,
        "app_drop",
        &["drop_a", "drop_b"],
        "use drop_a\nuse drop_b\nfn main() -> () ! {Foreign, Diverge} {\n  let _ = drop_a::cross_new()\n  drop_b::cross_free(0)\n}\n",
    );
    grant(&t, "app_drop", &[("drop_a", FFI), ("drop_b", FFI)]);
    ker(&t.path("app_drop"), &["check", "."]).fails(1, "E_EXTERN_DUPLICATE");

    // (d) Control: two packages declaring the same C symbol with IDENTICAL prototypes remain valid.
    write_native_pkg(
        &t,
        "same_a",
        "pub extern \"C\" {\n  fn shared_ext(x: Int) -> Int ! Foreign\n}\n",
        "#include <stdint.h>\nint64_t shared_ext(int64_t x);\n",
        "#include \"x.h\"\nint64_t shared_ext(int64_t x) { return x * 2; }\n",
    );
    t.write(
        "same_b/ker.toml",
        "[package]\nname = \"same_b\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[native]\nheaders = [\"csrc/b.h\"]\n",
    );
    t.write("same_b/csrc/b.h", "#include <stdint.h>\nint64_t shared_ext(int64_t x);\n");
    t.write(
        "same_b/src/lib.ker",
        "pub extern \"C\" {\n  fn shared_ext(x: Int) -> Int ! Foreign\n}\n",
    );
    write_app(
        &t,
        "app_same",
        &["same_a", "same_b"],
        "use same_a\nuse same_b\nfn main() -> () ! {Console, Foreign, Diverge} {\n  println(\"{same_a::shared_ext(3) + same_b::shared_ext(4)}\")\n}\n",
    );
    grant(&t, "app_same", &[("same_a", FFI), ("same_b", FFI)]);
    assert_eq!(ker(&t.path("app_same"), &["run", "."]).ok().out, "14\n");
}

#[test]
fn a_top_level_let_calling_extern_c_runs_natively_and_eval_refuses_it_upfront() {
    let t = Temp::new("top-let");
    write_native_pkg(
        &t,
        "c_dep",
        "extern \"C\" {\n  fn g_inc(x: Int) -> Int ! Foreign\n}\npub total fn inc(x: Int) -> Int {\n  g_inc(x)\n}\n",
        "#include <stdint.h>\nint64_t g_inc(int64_t x);\n",
        "#include \"x.h\"\nint64_t g_inc(int64_t x) { return x + 1; }\n",
    );
    certify(&t, "c_dep", &[("inc", "g_inc", true)]);

    // `main` does not reference `side`, yet `side` is initialized before `main`.
    write_app(
        &t,
        "app",
        &["c_dep"],
        "use c_dep\n\nlet side: Int = c_dep::inc(41)\n\nfn main() -> () ! Console {\n  println(\"ok\")\n}\n\ntest \"pure\" {\n  assert(1 + 1 == 2)\n}\n\ntest \"uses_side\" {\n  assert(side == 42)\n}\n",
    );
    grant(&t, "app", &[("c_dep", FFI)]);

    // Plain `ker run` must route natively and exit 0 (not trap E_EVAL_FOREIGN).
    assert_eq!(ker(&t.path("app"), &["run", "."]).ok().out, "ok\n");
    // `--eval` must refuse upfront with exit 2 (E_EVAL_FOREIGN), not runtime trap exit 3.
    ker(&t.path("app"), &["run", "--eval", "."]).fails(2, "E_EVAL_FOREIGN");
    // `ker test` runs pure tests in the evaluator and native tests natively.
    ker(&t.path("app"), &["test", "--no-cache", "."]).ok().mentions("2 passed");
}

#[test]
fn doc_tests_defer_foreign_globals_of_unrelated_packages() {
    let t = Temp::new("doc-foreign");
    let h = "#include <stdint.h>\nint64_t c_id(int64_t x);\n";
    let c = "#include \"x.h\"\nint64_t c_id(int64_t x) { return x; }\n";

    // 1. Unrelated foreign top-level lets (including transitive) do not break pure main/let/test doctests.
    let lib_ok = r#"extern "C" { fn c_id(x: Int) -> Int ! Foreign }
pub total fn safe_id(x: Int) -> Int = c_id(x)
pub let g: Int = safe_id(10)
let g2: Int = g + 1

/// ```ker
/// use docok::{pure_fn}
/// fn main() { let _ = pure_fn(); () }
/// ```
///
/// ```ker
/// use docok::{pure_fn}
/// let x: Int = pure_fn()
/// ```
///
/// ```ker
/// use docok::{pure_fn}
/// test "doc_t" { assert(pure_fn() == 42) }
/// ```
pub total fn pure_fn() -> Int = 42
"#;
    write_native_pkg(&t, "docok", lib_ok, h, c);
    certify(&t, "docok", &[("safe_id", "c_id", true)]);
    ker(&t.path("docok"), &["doc", "--test", "."]).ok().mentions("3 passed, 0 failed");

    // 2. Doctests that read the package's foreign global or define their own foreign global MUST fail E_EVAL_FOREIGN.
    let lib_bad = r#"extern "C" { fn c_id(x: Int) -> Int ! Foreign }
pub total fn safe_id(x: Int) -> Int = c_id(x)
pub let g: Int = safe_id(10)

/// ```ker
/// use docbad::{g}
/// fn main() { assert(g == 10) }
/// ```
///
/// ```ker
/// use docbad::{g}
/// let x: Int = g
/// ```
///
/// ```ker
/// use docbad::{safe_id}
/// let x: Int = safe_id(1)
/// ```
pub total fn pure_fn() -> Int = 42
"#;
    write_native_pkg(&t, "docbad", lib_bad, h, c);
    certify(&t, "docbad", &[("safe_id", "c_id", true)]);
    ker(&t.path("docbad"), &["doc", "--test", "."]).fails(1, "E_EVAL_FOREIGN").mentions("0 passed, 3 failed");

    // 3. A pure trapping top-level let in the package still fails main and let doctests.
    let lib_trap = r#"let boom: Int = 1 % 0

/// ```ker
/// use doctrap::{pure_fn}
/// fn main() { let _ = pure_fn(); () }
/// ```
///
/// ```ker
/// use doctrap::{pure_fn}
/// let x: Int = pure_fn()
/// ```
pub total fn pure_fn() -> Int = 42
"#;
    t.write("doctrap/ker.toml", "[package]\nname = \"doctrap\"\nversion = \"0.1.0\"\nedition = \"2026\"\n");
    t.write("doctrap/src/lib.ker", lib_trap);
    ker(&t.path("doctrap"), &["doc", "--test", "."]).fails(1, "0 passed, 2 failed");
}

#[test]
fn an_asm_redirect_in_a_header_is_an_extern_signature_mismatch() {
    let t = Temp::new("asm");
    let pfx = if cfg!(target_os = "macos") { "_" } else { "" };

    // 1. Header redirects `api_fn` via `__asm__` to a different linker symbol.
    let h_fn = format!("#include <stdint.h>\nint64_t api_fn(int64_t x) __asm__(\"{pfx}api_fn_v2\");\n");
    let c_fn = "#include <stdint.h>\nint64_t api_fn_v2(int64_t x) { return x + 100; }\nint64_t api_fn(int64_t a, int64_t b, int64_t c, int64_t d) { return a + b + c + d; }\n";
    let lib_fn = "extern \"C\" {\n  fn api_fn(x: Int) -> Int ! Foreign\n}\nitest \"calls api_fn\" {\n  let v = api_fn(42)\n  assert(v == 142)\n}\n";
    write_native_pkg(&t, "asm_fn", lib_fn, &h_fn, c_fn);
    ker(&t.path("asm_fn"), &["test", "--no-cache", "."]).fails(1, "E_EXTERN_SIG_MISMATCH");

    // 2. Header redirects a foreign type's `drop` function via `__asm__`.
    let h_drop = format!("#include <stdint.h>\nvoid *mk_h(void);\nvoid drop_h(void *p) __asm__(\"{pfx}drop_h_v2\");\n");
    let c_drop = "#include <stdlib.h>\nvoid *mk_h(void) { return malloc(8); }\nvoid drop_h_v2(void *p) { free(p); }\nvoid drop_h(void *p, int64_t extra) { (void)extra; free(p); }\n";
    let lib_drop = "extern \"C\" {\n  type H drop drop_h\n  fn mk_h() -> H ! Foreign\n}\nitest \"uses H\" {\n  let _ = mk_h()\n  assert(true)\n}\n";
    write_native_pkg(&t, "asm_drop", lib_drop, &h_drop, c_drop);
    ker(&t.path("asm_drop"), &["test", "--no-cache", "."]).fails(1, "E_EXTERN_SIG_MISMATCH");

    // 3. Swapped `__asm__` labels between two declared externs.
    let h_swap = format!("#include <stdint.h>\nint64_t fa(int64_t x) __asm__(\"{pfx}fb\");\nint64_t fb(int64_t x) __asm__(\"{pfx}fa\");\n");
    let c_swap = "#include <stdint.h>\nint64_t fa(int64_t x) { return x + 1; }\nint64_t fb(int64_t x) { return x + 2; }\n";
    let lib_swap = "extern \"C\" {\n  fn fa(x: Int) -> Int ! Foreign\n  fn fb(x: Int) -> Int ! Foreign\n}\nitest \"calls both\" {\n  let v = fa(1) + fb(1)\n  assert(v == 5)\n}\n";
    write_native_pkg(&t, "asm_swap", lib_swap, &h_swap, c_swap);
    ker(&t.path("asm_swap"), &["test", "--no-cache", "."]).fails(1, "E_EXTERN_SIG_MISMATCH");

    // 4. Control: `static inline` helper calling `ok_fn` plus identity `__asm__` label must still pass.
    let h_ok = format!(
        "#include <stdint.h>\n\
int64_t ok_fn(int64_t x);\n\
static inline int64_t ok_helper(int64_t x) {{ return ok_fn(x) + 1; }}\n\
int64_t id_fn(int64_t x) __asm__(\"{pfx}id_fn\");\n"
    );
    let c_ok = "#include \"x.h\"\nint64_t ok_fn(int64_t x) { return x * 2; }\nint64_t id_fn(int64_t x) { return x + 3; }\n";
    let lib_ok = "extern \"C\" {\n  fn ok_fn(x: Int) -> Int ! Foreign\n  fn id_fn(x: Int) -> Int ! Foreign\n}\nitest \"ok controls\" {\n  let a = ok_fn(20)\n  let b = id_fn(2)\n  assert(a == 40 and b == 5)\n}\n";
    write_native_pkg(&t, "asm_ok", lib_ok, &h_ok, c_ok);
    ker(&t.path("asm_ok"), &["test", "--no-cache", "."]).ok().mentions("1 passed");
}

#[cfg(unix)]
#[test]
fn native_test_cache_keys_include_preload_and_framework_env_vars() {
    let t = Temp::new("preload-cache");
    write_native_pkg(
        &t,
        "demo",
        "pub extern \"C\" {\n  fn get_one() -> Int ! Foreign\n}\npub total fn one() -> Int { get_one() }\ntest \"one\" {\n  let x = one()\n  assert(x == 1)\n}\n",
        "#include <stdint.h>\nint64_t get_one(void);\n",
        "#include \"x.h\"\nint64_t get_one(void) { return 1; }\n",
    );
    certify(&t, "demo", &[("one", "get_one", false)]);

    // A library that exists and does nothing: preloading it must still miss
    // the cache, because what is preloaded can change the test.
    let empty_c = t.write("empty.c", "int ker_test_preload_empty;\n");
    let lib_ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
    let lib = t.path(&format!("libempty.{lib_ext}"));
    let mut cc = Command::new("cc");
    if cfg!(target_os = "macos") {
        cc.arg("-dynamiclib");
    } else {
        cc.args(["-shared", "-fPIC"]);
    }
    let cc_out = cc.arg(&empty_c).arg("-o").arg(&lib).output().unwrap();
    assert!(cc_out.status.success(), "cc libempty failed: {}", String::from_utf8_lossy(&cc_out.stderr));

    let run_env = |envs: &[(&str, &str)]| {
        let mut cmd = Command::new(KER);
        cmd.current_dir(t.path("demo"))
            .args(["test", "."])
            .env("KER_MEM_LIMIT_MB", "1024")
            .env_remove("KER_TARGET_DIR")
            .env_remove("DYLD_INSERT_LIBRARIES")
            .env_remove("LD_PRELOAD")
            .env_remove("DYLD_FRAMEWORK_PATH")
            .env_remove("DYLD_FALLBACK_FRAMEWORK_PATH");
        for (k, v) in envs {
            cmd.env(k, v);
        }
        let o = cmd.output().unwrap();
        Run {
            code: o.status.code().unwrap_or(-1),
            out: String::from_utf8_lossy(&o.stdout).into_owned(),
            err: String::from_utf8_lossy(&o.stderr).into_owned(),
        }
    };

    // Warm the cache cleanly.
    run_env(&[]).ok().mentions("0 hit(s), 1 ran");
    run_env(&[]).ok().mentions("1 hit(s), 0 ran");

    // Each variable the dynamic loader reads is part of the key.
    let (preload, other_preload) = if cfg!(target_os = "macos") { ("DYLD_INSERT_LIBRARIES", "LD_PRELOAD") } else { ("LD_PRELOAD", "DYLD_INSERT_LIBRARIES") };
    let lib = lib.to_string_lossy();
    for (var, val) in [
        (preload, &*lib),
        (other_preload, "/nonexistent/preload"),
        ("DYLD_FRAMEWORK_PATH", "/nonexistent/fw"),
        ("DYLD_FALLBACK_FRAMEWORK_PATH", "/nonexistent/fbfw"),
    ] {
        let r = run_env(&[(var, val)]);
        // Where the loader inserts the library into the compiler as well
        // (macOS with System Integrity Protection off, as on hosted
        // runners), a compiler built for another architecture cannot load
        // it and the build fails. The cache has been missed by then.
        if var == preload && r.code != 0 && r.out.contains("E_CC_FAILED") && r.out.contains("could not be loaded") {
            r.mentions("0 hit(s), 1 ran");
            continue;
        }
        r.ok().mentions("0 hit(s), 1 ran");
    }
}

#[cfg(unix)]
#[test]
fn native_test_cache_keys_the_working_directory_from_the_package_root() {
    let t = Temp::new("native-cache-cwd");
    write_native_pkg(
        &t,
        "demo",
        "pub extern \"C\" {\n  fn get_one() -> Int ! Foreign\n}\npub total fn one() -> Int { get_one() }\ntest \"one\" {\n  let x = one()\n  assert(x == 1)\n}\n",
        "#include <stdint.h>\nint64_t get_one(void);\n",
        "#include \"x.h\"\nint64_t get_one(void) { return 1; }\n",
    );
    certify(&t, "demo", &[("one", "get_one", false)]);
    let run = |cwd: &Path, pkg: &Path| {
        let o = Command::new(KER).current_dir(cwd).arg("test").arg(pkg).env("KER_MEM_LIMIT_MB", "1024").env_remove("KER_TARGET_DIR").output().unwrap();
        Run { code: o.status.code().unwrap_or(-1), out: String::from_utf8_lossy(&o.stdout).into_owned(), err: String::from_utf8_lossy(&o.stderr).into_owned() }
    };
    run(&t.path("demo"), Path::new(".")).ok().mentions("0 hit(s), 1 ran");
    // C code may open paths relative to the working directory.
    run(&t.path("demo/src"), Path::new("..")).ok().mentions("0 hit(s), 1 ran");
    run(&t.path("demo"), &t.path("demo")).ok().mentions("1 hit(s), 0 ran");
    run(&t.path("demo/src"), &t.path("demo")).ok().mentions("1 hit(s), 0 ran");
}
