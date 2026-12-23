//! Intraprocedural Perceus reuse across control flow, and unboxed
//! tuple-literal `match` scrutinees.
//!
//! Every program runs on both back ends: the reference evaluator
//! (`run --eval`) and native code under AddressSanitizer/UBSan
//! (`run --native-only --asan --stats`). The program output and exit code
//! must agree, and the native heap must be empty at exit.
//!
//!  1. A rebuild inside both arms of an `if` in a `match` arm reuses the
//!     matched cell (unique input: no fresh cells); a shared input is
//!     copied and stays intact.
//!  2. Asymmetric branches: the branch that builds nothing (returns `Nil`,
//!     returns the matched value, or throws through `attempt`) frees the
//!     token; a deep structure under the freed cell is released iteratively.
//!  3. `if` / `else if` / `else` chains and a `match` nested in an `if`
//!     arm: each path consumes a token at most once.
//!  4. `match (e1, .., ek)` builds no tuple, evaluates the components left
//!     to right (effects and traps in order), and still binds the whole
//!     tuple (`w =>`, `.. as w`) and runs guards.
//!  5. `@fbip(0)` accepts the conditional rebuild and still rejects a
//!     branch that allocates and a call with a shared list (`E_FBIP`).
//!  6. Okasaki's red-black tree (the example and the benchmark's code,
//!     verbatim): parity on unique and snapshot-aliased trees, about half
//!     the cells of the compiler before this change.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

const KER: &str = env!("CARGO_BIN_EXE_ker");

static NEXT: AtomicU64 = AtomicU64::new(0);

/// A scratch directory removed on drop.
struct Temp(PathBuf);
impl Temp {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!("ker-v12-reuse-{tag}-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
    fn file(&self, name: &str, src: &str) -> PathBuf {
        let p = self.0.join(name);
        std::fs::write(&p, src).unwrap();
        p
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

fn ker(args: &[&str], file: &Path) -> Output {
    Command::new(KER)
        .args(args)
        .arg(file)
        .env("KER_MEM_LIMIT_MB", "1024")
        .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=0")
        .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
        .output()
        .unwrap()
}

fn assert_clean(what: &str, err: &str) {
    for bad in ["AddressSanitizer", "runtime error:", "LeakSanitizer", "UndefinedBehaviorSanitizer"] {
        assert!(!err.contains(bad), "{what}: sanitizer report:\n{err}");
    }
}

/// Remove explicit `STATS label=...` lines without altering trailing newlines.
fn strip_stats_lines(stdout: &str) -> String {
    let mut out = String::with_capacity(stdout.len());
    for chunk in stdout.split_inclusive('\n') {
        if !chunk.starts_with("STATS ") && !chunk.starts_with("[stats ") {
            out.push_str(chunk);
        }
    }
    out
}

/// The counters of the `STATS label=<label>` line.
fn stats(stdout: &str, label: &str) -> BTreeMap<String, i64> {
    let head = format!("STATS label={label} ");
    let line = stdout.lines().find(|l| l.starts_with(&head)).unwrap_or_else(|| panic!("no STATS line for `{label}` in:\n{stdout}"));
    line[head.len()..]
        .split_whitespace()
        .filter_map(|kv| kv.split_once('='))
        .map(|(k, v)| (k.to_string(), v.parse().unwrap()))
        .collect()
}

struct Run {
    code: i32,
    /// Program output (identical on both back ends).
    out: String,
    /// Native stdout, `STATS` lines included.
    native: String,
}

/// Run `file` on the evaluator and natively under ASan/UBSan (plus any
/// `extra` native flags): compare raw program output without `--stats`,
/// then collect exit stats in a separate `--stats` run and verify an empty
/// native heap at exit.
fn both(file: &Path, extra: &[&str]) -> Run {
    let e = ker(&["run", "--eval"], file);
    let mut plain_args = vec!["run", "--native-only", "--asan"];
    plain_args.extend_from_slice(extra);
    let np = ker(&plain_args, file);
    let (po, pe) = (text(&np.stdout), text(&np.stderr));
    assert_clean(&file.display().to_string(), &pe);
    let (ec, pc) = (e.status.code().unwrap_or(-1), np.status.code().unwrap_or(-1));
    let eo = text(&e.stdout);
    assert_eq!(ec, pc, "{}: exit codes differ (eval {ec}, native {pc}):\neval: {}\nnative: {po}\n{pe}", file.display(), text(&e.stderr));
    assert_eq!(strip_stats_lines(&eo), strip_stats_lines(&po), "{}: eval and native disagree\nnative stderr: {pe}", file.display());

    let mut stats_args = vec!["run", "--native-only", "--asan", "--stats"];
    stats_args.extend_from_slice(extra);
    let n = ker(&stats_args, file);
    let (no, ne) = (text(&n.stdout), text(&n.stderr));
    assert_clean(&file.display().to_string(), &ne);
    assert_eq!(ec, n.status.code().unwrap_or(-1), "{}: exit code changed under --stats", file.display());
    assert_eq!(stats(&no, "exit")["live_bytes"], 0, "{}: native leaked:\n{no}", file.display());
    Run { code: ec, out: strip_stats_lines(&eo), native: no }
}

/// `both`, and the program must succeed.
fn ok(file: &Path, extra: &[&str]) -> Run {
    let r = both(file, extra);
    assert_eq!(r.code, 0, "{}: failed:\n{}", file.display(), r.native);
    r
}

/// Native-only compile errors carry `E_FBIP` naming `who`.
fn fbip_error(file: &Path, who: &str, why: &str) {
    let o = ker(&["run", "--native-only", "--asan", "--stats"], file);
    let err = text(&o.stderr);
    assert_ne!(o.status.code(), Some(0), "{}: compiled:\n{}", file.display(), text(&o.stdout));
    assert!(err.contains("error[E_FBIP]") && err.contains(&format!("`{who}`")) && err.contains(why), "{}: expected E_FBIP ({why}) at `{who}`:\n{err}", file.display());
}

const COMMON: &str = r#"use std::list::{List, Cons, Nil}

fn build(n: Int, acc: List[Int]) -> List[Int] {
  if n <= 0 { acc } else { build(n - 1, Cons(n, acc)) }
}

fn with_neg(n: Int, at: Int, acc: List[Int]) -> List[Int] {
  if n <= 0 { acc } else { with_neg(n - 1, at, Cons(if n == at { 0 - n } else { n }, acc)) }
}

fn total(xs: List[Int]) -> Int {
  var cur = xs
  var acc = 0
  var done = false
  while not done {
    match cur {
      Nil => { done = true },
      Cons(h, t) => {
        acc = wrapping_add(wrapping_mul(acc, 31), h)
        cur = t
      }
    }
  }
  acc
}
"#;

fn program(body: &str) -> String {
    format!("{COMMON}\n{body}")
}

// ============================================================================
// 1. `if` inside a `match` arm: both branches rebuild from the matched cell
// ============================================================================

const IF_REBUILD: &str = r#"
fn bump(xs: List[Int], c: Bool) -> List[Int] {
  match xs {
    Nil => Nil,
    Cons(h, t) => if c { Cons(h + 1, bump(t, c)) } else { Cons(h + 2, bump(t, c)) },
  }
}

fn main() ! {Console, RuntimeStats} {
  let u = build(10000, Nil)
  bench_reset_stats()
  let ru = bump(u, true)
  bench_report_stats("unique")
  println("unique {total(ru)}")
  let w = build(10000, Nil)
  bench_reset_stats()
  let rw = bump(w, false)
  bench_report_stats("unique_else")
  println("unique_else {total(rw)}")
  let a = build(10000, Nil)
  bench_reset_stats()
  let ra = bump(a, false)
  bench_report_stats("aliased")
  println("aliased {total(a)} {total(ra)}")
}
"#;

#[test]
fn if_branches_in_a_match_arm_reuse_the_matched_cell() {
    let t = Temp::new("if");
    let f = t.file("if_rebuild.ker", &program(IF_REBUILD));
    let r = ok(&f, &[]);
    assert_eq!(r.out, "unique 7972943295341700488\nunique_else -2923813438289725816\naliased 422955955263575176 -2923813438289725816\n");
    for label in ["unique", "unique_else"] {
        let s = stats(&r.native, label);
        assert_eq!((s["adt_allocs"], s["adt_reuses"]), (0, 10000), "{label}: {s:?}");
    }
    // Shared input: every cell is copied, the original list is untouched.
    let s = stats(&r.native, "aliased");
    assert_eq!((s["adt_allocs"], s["adt_reuses"]), (10000, 0), "aliased: {s:?}");

    // With reuse turned off the same tokens are null: fresh cells, same
    // output, nothing leaked.
    let r = ok(&f, &["--no-reuse"]);
    let s = stats(&r.native, "unique");
    assert_eq!((s["adt_allocs"], s["adt_reuses"]), (10000, 0), "--no-reuse: {s:?}");
}

// ============================================================================
// 2. Asymmetric branches: the branch that builds nothing frees the token
// ============================================================================

const ASYMMETRIC: &str = r#"
fn keep_pos(xs: List[Int]) -> List[Int] {
  match xs {
    Nil => Nil,
    Cons(h, t) => if h > 0 { Cons(h * 2, keep_pos(t)) } else { Nil },
  }
}

fn bump_until(xs: List[Int], lim: Int) -> List[Int] {
  match xs {
    Nil => Nil,
    Cons(h, t) => if h <= lim { Cons(h + 1, bump_until(t, lim)) } else { xs },
  }
}

fn checked_inc(xs: List[Int]) -> List[Int] ! Throw[String] {
  match xs {
    Nil => Nil,
    Cons(h, t) => if h >= 0 { Cons(h + 1, checked_inc(t)) } else { throw("negative {h}") },
  }
}

fn main() ! {Console, RuntimeStats} {
  let a = with_neg(10000, 5000, Nil)
  bench_reset_stats()
  let ka = keep_pos(a)
  bench_report_stats("keep_unique")
  println("keep {total(ka)}")
  let b = with_neg(10000, 5000, Nil)
  let kb = keep_pos(b)
  println("keep_shared {total(b)} {total(kb)}")

  let c = build(10000, Nil)
  bench_reset_stats()
  let bc = bump_until(c, 6000)
  bench_report_stats("until_unique")
  println("until {total(bc)}")
  let d = build(10000, Nil)
  let bd = bump_until(d, 6000)
  println("until_shared {total(d)} {total(bd)}")

  bench_reset_stats()
  let re = attempt(fn() { checked_inc(with_neg(10000, 5000, Nil)) })
  bench_report_stats("throw_unique")
  match re { Ok(xs) => println("ok {total(xs)}"), Err(m) => println("err {m}") }
  let f = with_neg(10000, 5000, Nil)
  let rf = attempt(fn() { checked_inc(f) })
  match rf { Ok(xs) => println("ok {total(xs)}"), Err(m) => println("err {m} {total(f)}") }
  bench_reset_stats()
  let rg = attempt(fn() { checked_inc(build(10000, Nil)) })
  bench_report_stats("nothrow_unique")
  match rg { Ok(xs) => println("ok {total(xs)}"), Err(m) => println("err {m}") }
  let g = build(10000, Nil)
  let rh = attempt(fn() { checked_inc(g) })
  match rh { Ok(xs) => println("ok {total(xs)} {total(g)}"), Err(m) => println("err {m}") }

  // The freed cell holds a million-cell tail: released iteratively.
  bench_reset_stats()
  let k = keep_pos(with_neg(1000000, 1, Nil))
  bench_report_stats("deep")
  println("deep {total(k)}")
}
"#;

#[test]
fn asymmetric_branches_free_the_unused_token() {
    let t = Temp::new("asym");
    let f = t.file("asymmetric.ker", &program(ASYMMETRIC));
    let r = ok(&f, &[]);
    assert_eq!(
        r.out,
        "keep -3326089955326213240\n\
         keep_shared -6218322911194382984 -3326089955326213240\n\
         until -4509132357734470776\n\
         until_shared 422955955263575176 -4509132357734470776\n\
         err negative -5000\n\
         err negative -5000 -6218322911194382984\n\
         ok 7972943295341700488\n\
         ok 7972943295341700488 422955955263575176\n\
         deep 0\n"
    );
    // `else { Nil }`: the 4,999 cells before the negative one are reused.
    let s = stats(&r.native, "keep_unique");
    assert_eq!((s["adt_allocs"], s["adt_reuses"]), (0, 4999), "keep_unique: {s:?}");
    // `else { xs }`: the matched cell dies on entry to the `then` branch.
    let s = stats(&r.native, "until_unique");
    assert_eq!((s["adt_allocs"], s["adt_reuses"]), (0, 6000), "until_unique: {s:?}");
    // A throw unwinds through every pending token: the 10,000 cells
    // `with_neg` builds inside the closure (plus the `Err` and its
    // payload), 4,999 of them rebuilt in place before the throw.
    let s = stats(&r.native, "throw_unique");
    assert_eq!((s["adt_allocs"], s["adt_reuses"]), (10002, 4999), "throw_unique: {s:?}");
    let s = stats(&r.native, "nothrow_unique");
    assert_eq!((s["adt_allocs"], s["adt_reuses"]), (10001, 10000), "nothrow_unique: {s:?}");
    let s = stats(&r.native, "deep");
    assert_eq!((s["adt_allocs"], s["adt_reuses"], s["frees"]), (1000000, 0, 1000000), "deep: {s:?}");
}

// ============================================================================
// 3. `if` / `else if` / `else` chains and a `match` nested in an `if` arm
// ============================================================================

const NESTED: &str = r#"
type T = L | N(T, Int, T)

fn ins(t: T, x: Int) -> T {
  match t {
    L => N(L, x, L),
    N(l, v, r) => if x < v { N(ins(l, x), v, r) } else if x > v { N(l, v, ins(r, x)) } else { t },
  }
}

fn to_list(t: T, acc: List[Int]) -> List[Int] {
  match t {
    L => acc,
    N(l, v, r) => to_list(l, Cons(v, to_list(r, acc))),
  }
}

fn pairs(xs: List[Int], c: Bool) -> List[Int] {
  match xs {
    Nil => Nil,
    Cons(h, t) => if c {
      match t {
        Nil => Cons(h, Nil),
        Cons(h2, t2) => Cons(h2, Cons(h, pairs(t2, c))),
      }
    } else {
      Cons(h + 1, pairs(t, c))
    },
  }
}

fn key(i: Int) -> Int { bit_and(wrapping_mul(i, 2654435761), 1048575) }

fn main() ! {Console, RuntimeStats} {
  var t = L
  var i = 0
  while i < 2000 {
    t = ins(t, key(i))
    i += 1
  }
  bench_reset_stats()
  var j = 0
  while j < 2000 {
    t = ins(t, key(j + 7))
    j += 1
  }
  bench_report_stats("ins_unique")
  println("ins {total(to_list(t, Nil))}")
  var s = L
  var snaps: Array[T] = []
  var k = 0
  while k < 2000 {
    s = ins(s, key(k))
    snaps = push(snaps, s)
    k += 1
  }
  println("snaps {total(to_list(snaps[10], Nil))} {total(to_list(s, Nil))}")

  let p = build(10000, Nil)
  bench_reset_stats()
  let q = pairs(p, true)
  bench_report_stats("pairs_unique")
  println("pairs {total(q)}")
  let p2 = build(9999, Nil)
  bench_reset_stats()
  let q2 = pairs(p2, true)
  bench_report_stats("pairs_odd")
  println("pairs_odd {total(q2)}")
  let p3 = build(9999, Nil)
  let q3 = pairs(p3, true)
  println("pairs_shared {total(p3)} {total(q3)}")
}
"#;

#[test]
fn nested_if_chains_and_matches_reuse_once_per_path() {
    let t = Temp::new("nested");
    let f = t.file("nested.ker", &program(NESTED));
    let r = ok(&f, &[]);
    assert_eq!(
        r.out,
        "ins -9186849738706908335\n\
         snaps 5932283898155394705 1130713743334869230\n\
         pairs 2889383068159429752\n\
         pairs_odd 4258599728520202614\n\
         pairs_shared -7127031384814550136 4258599728520202614\n"
    );
    // Every node on the search path is rebuilt in place, through whichever
    // branch of the chain the key takes; only the 8 new keys get cells.
    let s = stats(&r.native, "ins_unique");
    assert_eq!((s["adt_allocs"], s["adt_reuses"]), (8, 34624), "ins_unique: {s:?}");
    // The outer cell's token and the inner one each build one cell of the
    // swapped pair; the odd tail (`Nil => Cons(h, Nil)`) takes the outer.
    for label in ["pairs_unique", "pairs_odd"] {
        let s = stats(&r.native, label);
        assert_eq!(s["adt_allocs"], 0, "{label}: {s:?}");
    }
    assert_eq!(stats(&r.native, "pairs_unique")["adt_reuses"], 10000);
    assert_eq!(stats(&r.native, "pairs_odd")["adt_reuses"], 9999);
    let r2 = ok(&f, &["--no-reuse"]);
    assert_eq!(r2.out, r.out);
}

// ============================================================================
// 4. Tuple-literal scrutinees
// ============================================================================

const TUPLES: &str = r#"
fn tag(s: String, v: Int) -> Int ! Console {
  println(s)
  v
}

fn classify(a: Int, b: Int) -> String ! Console {
  match (tag("a{a}", a), tag("b{b}", b), tag("c", a + b), tag("d", a - b)) {
    (0, _, _, _) => "a zero",
    (_, 0, s, _) if s > 10 => "b zero big {s}",
    (x, y, _, d) if x == y => "eq {d}",
    whole => "other {whole}",
  }
}

fn pair_sum(a: List[Int], b: List[Int]) -> Int {
  match (a, b) {
    (Nil, Nil) => 0,
    (Cons(x, _), Nil) => x,
    (Nil, Cons(y, _)) => y,
    (Cons(x, _), Cons(y, _)) => x + y,
  }
}

fn as_whole(a: List[Int], b: List[Int]) -> Int {
  match (a, b) {
    (Cons(x, _), Cons(y, _)) as w if x > y => {
      let (l, _) = w
      total(l)
    },
    (Nil, _) => -1,
    (_, Nil) as w2 => {
      let (_, r) = w2
      total(r) - 2
    },
    w3 => {
      let (p, q) = w3
      total(p) + total(q)
    },
  }
}

fn nested(a: (Int, Int), b: List[Int]) -> Int {
  match ((a, b), 3) {
    ((_, Nil), k) => k,
    (((x, y), Cons(h, _)), k) => x * y + h + k,
  }
}

fn main() ! {Console, RuntimeStats} {
  println(classify(0, 1))
  println(classify(12, 0))
  println(classify(5, 0))
  println(classify(3, 3))
  println(classify(1, 2))
  let l1 = build(3, Nil)
  let l2 = build(4, Nil)
  bench_reset_stats()
  var acc = 0
  var i = 0
  while i < 1000 {
    acc = acc + pair_sum(l1, l2) + pair_sum(Nil, l2) + pair_sum(l1, Nil) + pair_sum(Nil, Nil)
    i += 1
  }
  bench_report_stats("tuple_match")
  println("pairs {acc}")
  println("whole {as_whole(build(2, Nil), build(1, Nil))} {as_whole(Cons(5, Nil), Cons(1, Nil))} {as_whole(Nil, l2)} {as_whole(build(1, Nil), Nil)} {as_whole(l1, l2)}")
  println("nested {nested((2, 3), Nil)} {nested((2, 3), l2)}")
}
"#;

const TUPLE_TRAP: &str = r#"
fn tag(s: String, v: Int) -> Int ! Console {
  println(s)
  v
}

fn div_order(z: Int) -> Int ! Console {
  match (tag("first", 1), int::quot(10, z), tag("third", 3)) {
    (a, b, c) => a + b + c,
  }
}

fn main() ! Console {
  println("ok {div_order(5)}")
  println("never {div_order(0)}")
}
"#;

#[test]
fn tuple_literal_scrutinees_are_never_built() {
    let t = Temp::new("tuple");
    let f = t.file("tuples.ker", &program(TUPLES));
    let r = ok(&f, &[]);
    assert_eq!(
        r.out,
        "a0\nb1\nc\nd\na zero\n\
         a12\nb0\nc\nd\nb zero big 12\n\
         a5\nb0\nc\nd\nother (5, 0, 5, 5)\n\
         a3\nb3\nc\nd\neq 0\n\
         a1\nb2\nc\nd\nother (1, 2, 3, -1)\n\
         pairs 4000\n\
         whole 34 5 -1 -2 32836\n\
         nested 3 10\n"
    );
    // 4,000 two-list matches: no tuple cells (the compiler before this
    // change built 4,000).
    let s = stats(&r.native, "tuple_match");
    assert_eq!(s["adt_allocs"], 0, "tuple_match: {s:?}");
    assert!(s["allocs"] <= 1, "tuple_match: {s:?}");

    // A trap in the second component: the first ran, the third never did,
    // and both back ends fail the same way.
    let f = t.file("tuple_trap.ker", &program(TUPLE_TRAP));
    let r = both(&f, &[]);
    assert_ne!(r.code, 0);
    assert_eq!(r.out, "first\nthird\nok 6\nfirst\n");
}

// ============================================================================
// 5. `@fbip(0)` stays sound
// ============================================================================

const FBIP: &str = r#"
@fbip(0)
fn bump_fbip(xs: List[Int], c: Bool) -> List[Int] {
  match xs {
    Nil => Nil,
    Cons(h, t) => if c { Cons(h + 1, bump_fbip(t, c)) } else { Cons(h + 2, bump_fbip(t, c)) },
  }
}

fn main() ! {Console, RuntimeStats} {
  let u = build(10000, Nil)
  bench_reset_stats()
  let r = bump_fbip(u, true)
  bench_report_stats("fbip_unique")
  println("fbip {total(r)}")
}
"#;

#[test]
fn fbip0_accepts_conditional_rebuild_and_rejects_allocation_and_sharing() {
    let t = Temp::new("fbip");
    let f = t.file("fbip.ker", &program(FBIP));
    let r = ok(&f, &[]);
    assert_eq!(r.out, "fbip 7972943295341700488\n");
    let s = stats(&r.native, "fbip_unique");
    assert_eq!((s["allocs"], s["adt_allocs"], s["adt_reuses"]), (1, 0, 10000), "fbip_unique: {s:?}");

    // A branch that builds nothing frees its token: still zero-allocation.
    let asym = FBIP.replace("} else { Cons(h + 2, bump_fbip(t, c)) },", "} else { Nil },");
    assert_ne!(asym, FBIP);
    let f = t.file("fbip_asym.ker", &program(&asym));
    let r = ok(&f, &[]);
    let s = stats(&r.native, "fbip_unique");
    assert_eq!((s["adt_allocs"], s["adt_reuses"]), (0, 10000), "fbip_asym: {s:?}");

    // One branch builds a second cell: a fresh allocation.
    let alloc = FBIP.replace("if c { Cons(h + 1, bump_fbip(t, c)) }", "if c { Cons(h + 1, Cons(0, bump_fbip(t, c))) }");
    assert_ne!(alloc, FBIP);
    fbip_error(&t.file("fbip_alloc.ker", &program(&alloc)), "bump_fbip", "fresh allocation");

    // A `Nil` arm that builds a cell has no cell to reuse.
    let nil_arm = FBIP.replace("    Nil => Nil,\n    Cons(h, t) => if c", "    Nil => Cons(0, Nil),\n    Cons(h, t) => if c");
    assert_ne!(nil_arm, FBIP);
    fbip_error(&t.file("fbip_nil_arm.ker", &program(&nil_arm)), "bump_fbip", "@fbip");

    // The caller keeps the list: the argument is shared.
    let shared = FBIP.replace("  let r = bump_fbip(u, true)\n", "  let r = bump_fbip(u, true)\n  println(\"orig {total(u)}\")\n");
    assert_ne!(shared, FBIP);
    fbip_error(&t.file("fbip_shared.ker", &program(&shared)), "main", "unique");
}

// ============================================================================
// 6. Okasaki's red-black tree
// ============================================================================

/// `adt_allocs` of 5,000 inserts (the program below) with the compiler
/// before this change (ee329df): every `balance` call built a 4-tuple, and
/// the rotations' cells were never reused.
const RB_BASELINE_ADT_ALLOCS: i64 = 121_229;

const RB_MAIN: &str = r#"
fn key(i: Int) -> Int { bit_and(wrapping_mul(i + 1, 2654435761), 268435455) }

fn main() ! {Console, RuntimeStats} {
  let n = 5000
  bench_reset_stats()
  var t = Leaf
  var i = 0
  while i < n {
    t = rb_insert(t, key(i))
    i += 1
  }
  bench_report_stats("rb_unique")
  let (ucnt, uchk) = rb_list_checksum(rb_to_list(t, Nil))
  println("unique count={ucnt} checksum={uchk}")
  bench_reset_stats()
  var s = Leaf
  var snaps: Array[Tree] = []
  var j = 0
  while j < n {
    s = rb_insert(s, key(j))
    snaps = push(snaps, s)
    j += 1
  }
  bench_report_stats("rb_aliased")
  let (scnt, schk) = rb_list_checksum(rb_to_list(s, Nil))
  let (mcnt, mchk) = rb_list_checksum(rb_to_list(snaps[2500], Nil))
  let (fcnt, _) = rb_list_checksum(rb_to_list(snaps[0], Nil))
  println("aliased count={scnt} checksum={schk} mid={mcnt}/{mchk} first={fcnt} snaps={len(snaps)}")
}
"#;

#[test]
fn okasaki_red_black_tree_parity_and_fewer_cells() {
    // The flagship example, unchanged: same output on both back ends, and
    // its tests pass.
    let example = root().join("examples/02_red_black_fbip.ker");
    let r = ok(&example, &[]);
    assert_eq!(r.out, "black_height = 2\nsorted = Cons(2, Cons(4, Cons(7, Cons(10, Cons(12, Cons(15, Cons(20, Nil)))))))\n");
    let o = ker(&["test"], &example);
    assert!(o.status.success() && text(&o.stdout).contains("3 passed, 0 failed"), "{}{}", text(&o.stdout), text(&o.stderr));

    // The benchmark's tree code, verbatim (`rb_balance` through
    // `rb_list_checksum`), with a deterministic 5,000-insert driver.
    let bench = std::fs::read_to_string(root().join("benches/v10/ker_effects_fbip.ker")).unwrap();
    let (a, b) = (bench.find("type Color = Red | Black").unwrap(), bench.find("fn sm_mix").unwrap());
    let src = format!("use std::list::{{List, Cons, Nil}}\n\n{}{RB_MAIN}", &bench[a..b]);
    let t = Temp::new("rb");
    let f = t.file("rb.ker", &src);
    let r = ok(&f, &[]);
    assert_eq!(
        r.out,
        "unique count=5000 checksum=3028216673646\n\
         aliased count=5000 checksum=3028216673646 mid=2501/1514495427033 first=1 snaps=5000\n"
    );
    let u = stats(&r.native, "rb_unique");
    let s = stats(&r.native, "rb_aliased");
    for (label, st) in [("rb_unique", &u), ("rb_aliased", &s)] {
        assert!(st["adt_allocs"] * 100 <= RB_BASELINE_ADT_ALLOCS * 55, "{label}: {st:?} (before: {RB_BASELINE_ADT_ALLOCS})");
        // Rotations rebuild in the cells they take apart.
        assert!(st["adt_reuses"] > 5000, "{label}: {st:?}");
    }
}

#[test]
fn fbip0_inner_matched_cell_beats_outer_nullable_token() {
    let src = r#"use std::list::{List, Cons, Nil}

@fbip(0)
fn bump_or_spare(keep: Bool, spare: List[Int], xs: List[Int]) -> List[Int] {
  if keep {
    spare
  } else {
    match xs {
      Nil => Nil,
      Cons(h, t) => Cons(h + 1, t),
    }
  }
}

@fbip(0)
fn bump_cond_or_spare(keep: Bool, flag: Bool, spare: List[Int], xs: List[Int]) -> List[Int] {
  if keep {
    spare
  } else {
    match xs {
      Nil => Nil,
      Cons(h, t) => if flag { Cons(h + 1, t) } else { Cons(h + 2, t) },
    }
  }
}

fn head_or(xs: List[Int], d: Int) -> Int {
  match xs {
    Nil => d,
    Cons(h, _) => h,
  }
}

fn main() ! {Console, RuntimeStats} {
  bench_reset_stats()
  let a = bump_or_spare(false, Nil, Cons(10, Nil))
  bench_report_stats("direct")
  bench_reset_stats()
  let b = bump_cond_or_spare(false, false, Nil, Cons(20, Nil))
  bench_report_stats("nested_if")
  let c = bump_or_spare(true, Cons(99, Nil), Cons(10, Nil))
  println("a={head_or(a, 0)} b={head_or(b, 0)} c={head_or(c, 0)}")
}
"#;
    let t = Temp::new("fbip-inner-wins");
    let f = t.file("choice.ker", src);
    let r = ok(&f, &[]);
    assert_eq!(r.out, "a=11 b=22 c=99\n");
    let d = stats(&r.native, "direct");
    assert_eq!(d["adt_allocs"], 1, "expected only input Cons(10, Nil) allocated: {d:?}");
    assert_eq!(d["adt_reuses"], 1, "expected inner xs reused, not nullable spare: {d:?}");
    let n = stats(&r.native, "nested_if");
    assert_eq!(n["adt_allocs"], 1, "expected only input Cons(20, Nil) allocated: {n:?}");
    assert_eq!(n["adt_reuses"], 1, "expected inner xs reused across nested if: {n:?}");
}

#[test]
fn failed_whole_tuple_guard_materializes_tuple_once() {
    let src = r#"use std::list::{List, Cons, Nil}

fn first_head(w: (List[Int], List[Int])) -> Int {
  let (xs, _) = w
  match xs {
    Nil => 0,
    Cons(h, _) => h,
  }
}

fn pick(xs: List[Int]) -> Int {
  match (xs, xs) {
    w if first_head(w) == 1 => 10,
    w if first_head(w) == 2 => 20,
    w if first_head(w) == 3 => 30,
    w => first_head(w),
  }
}

fn main() ! {Console, RuntimeStats} {
  let xs = Cons(7, Nil)
  bench_reset_stats()
  let r = pick(xs)
  bench_report_stats("guarded")
  println("r={r}")
}
"#;
    let t = Temp::new("tuple-guard-once");
    let f = t.file("guard.ker", src);
    let r = ok(&f, &[]);
    assert_eq!(r.out, "r=7\n");
    let st = stats(&r.native, "guarded");
    assert_eq!(st["adt_allocs"], 1, "expected exactly 1 tuple allocation across 4 guarded whole-tuple arms: {st:?}");
}

#[test]
fn raw_stdout_without_trailing_newline_matches_both_backends() {
    let src = r#"fn main() ! Console {
  print("tail")
}
"#;
    let t = Temp::new("raw-tail");
    let f = t.file("tail.ker", src);
    let e = ker(&["run", "--eval"], &f);
    let n = ker(&["run", "--native-only", "--asan"], &f);
    assert!(e.status.success() && n.status.success());
    assert_eq!(text(&e.stdout), "tail");
    assert_eq!(text(&n.stdout), "tail");
    assert_clean("tail", &text(&n.stderr));
}

#[test]
fn adts_with_mixed_arity_and_field_types_reuse_cells() {
    let t = Temp::new("mixed_layout");

    // 1. Tree = Leaf(Int) | Branch(Tree, Tree): unified layout has 3 slots [Ref, Ref, I64],
    //    so neither Leaf (1 field) nor Branch (2 fields) fills all slots.
    //    Must pass @fbip(0) with 0 allocs and 100% reuse, plus cross-variant reuse
    //    (Branch -> Leaf with String fields to catch any unzeroed stale strong pointers under ASan).
    let src = r#"type Tree = Leaf(Int) | Branch(Tree, Tree)
type Expr = Zero | Neg(Expr) | Add(Expr, Expr)
type MixedTree = OneT(Tree) | PairT(Tree, Tree)
type MixedStr = OneS(String) | PairS(String, String)

@fbip(0)
fn inc_tree(t: Tree) -> Tree {
  match t {
    Leaf(x) => Leaf(x + 1),
    Branch(l, r) => Branch(inc_tree(l), inc_tree(r)),
  }
}

@fbip(0)
fn neg_chain(e: Expr) -> Expr {
  match e {
    Zero => Zero,
    Neg(inner) => Neg(neg_chain(inner)),
    Add(l, r) => Add(neg_chain(l), neg_chain(r)),
  }
}

@fbip(0)
fn flip_mixed_tree(m: MixedTree, spare: Tree) -> MixedTree {
  match m {
    PairT(a, _b) => OneT(a),
    OneT(a) => PairT(a, spare),
  }
}

fn flip_mixed_str(m: MixedStr) -> MixedStr {
  match m {
    PairS(a, _b) => OneS(a),
    OneS(a) => PairS(a, "tag"),
  }
}

fn sum_tree(t: Tree) -> Int {
  match t {
    Leaf(x) => x,
    Branch(l, r) => sum_tree(l) + sum_tree(r),
  }
}

fn depth_expr(e: Expr) -> Int {
  match e {
    Zero => 0,
    Neg(x) => 1 + depth_expr(x),
    Add(l, r) => 1 + depth_expr(l) + depth_expr(r),
  }
}

fn main() ! {Console, RuntimeStats} {
  let tr = Branch(Branch(Leaf(1), Leaf(2)), Branch(Leaf(3), Leaf(4)))
  let lbl_t = "tree"
  bench_reset_stats()
  let tr2 = inc_tree(tr)
  bench_report_stats(lbl_t)

  let ex = Neg(Neg(Neg(Add(Neg(Zero), Zero))))
  let lbl_e = "expr"
  bench_reset_stats()
  let ex2 = neg_chain(ex)
  bench_report_stats(lbl_e)

  let mt1 = PairT(Leaf(10), Leaf(20))
  let mt2 = OneT(Leaf(30))
  let sp1 = Leaf(99)
  let sp2 = Leaf(40)
  let lbl_mt = "mixed_tree"
  bench_reset_stats()
  let mt1_out = flip_mixed_tree(mt1, sp1)
  let mt2_out = flip_mixed_tree(mt2, sp2)
  bench_report_stats(lbl_mt)

  let ms1 = PairS("hello" ++ "!", "world" ++ "!")
  let ms2 = OneS("hi" ++ "!")
  let lbl_ms = "mixed_str"
  bench_reset_stats()
  let ms1_out = flip_mixed_str(ms1)
  let ms2_out = flip_mixed_str(ms2)
  bench_report_stats(lbl_ms)

  println("{sum_tree(tr2)} {depth_expr(ex2)} {show(mt1_out)} {show(mt2_out)} {show(ms1_out)} {show(ms2_out)}")
}
"#;
    let f = t.file("mixed_layout.ker", src);
    let r = ok(&f, &[]);
    assert_eq!(
        r.out,
        "14 5 OneT(Leaf(10)) PairT(Leaf(30), Leaf(40)) OneS(\"hello!\") PairS(\"hi!\", \"tag\")\n"
    );
    let st_t = stats(&r.native, "tree");
    assert_eq!((st_t["adt_allocs"], st_t["adt_reuses"]), (0, 7), "tree: {st_t:?}");
    let st_e = stats(&r.native, "expr");
    assert_eq!((st_e["adt_allocs"], st_e["adt_reuses"]), (0, 5), "expr: {st_e:?}");
    let st_mt = stats(&r.native, "mixed_tree");
    assert_eq!((st_mt["adt_allocs"], st_mt["adt_reuses"]), (0, 2), "mixed_tree: {st_mt:?}");
    let st_ms = stats(&r.native, "mixed_str");
    assert_eq!((st_ms["adt_allocs"], st_ms["adt_reuses"]), (0, 2), "mixed_str: {st_ms:?}");
    let r2 = ok(&f, &["--no-reuse"]);
    assert_eq!(r2.out, r.out);
}

#[test]
fn a_nested_match_on_an_adt_with_immortal_tags_passes_fbip0() {
    let t = Temp::new("immortal_tags");

    let src = r#"use std::list::{List, Cons, Nil}

type BTree = Empty | Node(BTree, Int, BTree)

@fbip(0)
fn rot2(xs: List[Int]) -> List[Int] {
  match xs {
    Cons(a, Cons(b, rest)) => Cons(b, Cons(a, rot2(rest))),
    other => other,
  }
}

@fbip(0)
fn rot3(xs: List[Int]) -> List[Int] {
  match xs {
    Cons(a, Cons(b, Cons(c, rest))) => Cons(c, Cons(b, Cons(a, rot3(rest)))),
    other => other,
  }
}

@fbip(0)
fn rot_right(tr: BTree) -> BTree {
  match tr {
    Node(Node(a, x, b), y, c) => Node(a, x, Node(b, y, c)),
    other => other,
  }
}

fn main() ! {Console, RuntimeStats} {
  let xs2 = Cons(1, Cons(2, Cons(3, Cons(4, Nil))))
  let l2 = "rot2"
  bench_reset_stats()
  let r2 = rot2(xs2)
  bench_report_stats(l2)

  let xs3 = Cons(1, Cons(2, Cons(3, Cons(4, Cons(5, Cons(6, Nil))))))
  let l3 = "rot3"
  bench_reset_stats()
  let r3 = rot3(xs3)
  bench_report_stats(l3)

  let bt = Node(Node(Empty, 1, Empty), 2, Empty)
  let lb = "btree"
  bench_reset_stats()
  let rb = rot_right(bt)
  bench_report_stats(lb)

  println("{show(r2)} | {show(r3)} | {show(rb)}")
}
"#;
    let f = t.file("immortal_tags.ker", src);
    let r = ok(&f, &[]);
    assert_eq!(
        r.out,
        "Cons(2, Cons(1, Cons(4, Cons(3, Nil)))) | \
         Cons(3, Cons(2, Cons(1, Cons(6, Cons(5, Cons(4, Nil)))))) | \
         Node(Empty, 1, Node(Empty, 2, Empty))\n"
    );
    let s2 = stats(&r.native, "rot2");
    assert_eq!((s2["adt_allocs"], s2["adt_reuses"]), (0, 4), "rot2: {s2:?}");
    let s3 = stats(&r.native, "rot3");
    assert_eq!((s3["adt_allocs"], s3["adt_reuses"]), (0, 6), "rot3: {s3:?}");
    let sb = stats(&r.native, "btree");
    assert_eq!((sb["adt_allocs"], sb["adt_reuses"]), (0, 2), "btree: {sb:?}");
    let r_no = ok(&f, &["--no-reuse"]);
    assert_eq!(r_no.out, r.out);

    // Soundness control: passing a shared list to @fbip(0) rot2 must still fail.
    let shared_src = r#"use std::list::{List, Cons, Nil}

@fbip(0)
fn rot2(xs: List[Int]) -> List[Int] {
  match xs {
    Cons(a, Cons(b, rest)) => Cons(b, Cons(a, rot2(rest))),
    other => other,
  }
}

fn main() ! Console {
  let xs = Cons(1, Cons(2, Nil))
  let ys = rot2(xs)
  println("{show(xs)} {show(ys)}")
}
"#;
    fbip_error(&t.file("immortal_tags_shared.ker", shared_src), "main", "unique");
}
