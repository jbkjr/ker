//! Perceus reuse across calls to small helpers.
//!
//! A cell that dies in a caller can be rebuilt by a helper the caller
//! calls: the native compiler copies small non-recursive helpers that build
//! heap cells into their callers before reuse analysis, so `rb_ins`'s dead
//! node is the cell `rb_balance` builds.
//!
//! Every program runs on both back ends: the reference evaluator
//! (`run --eval`) and native code under AddressSanitizer/UBSan
//! (`run --native-only --asan --stats`). The program output and exit code
//! must agree, and the native heap must be empty at exit.
//!
//!  1. Okasaki's red-black tree (the benchmark's code, verbatim): 5,000
//!     inserts into a unique tree allocate one cell per key; a snapshot
//!     taken half way and a tree whose every version is kept stay intact.
//!  2. A helper-factored `@fbip(0)` map and reverse compile, allocate
//!     nothing on a unique list (the reverse stays a loop), and copy a
//!     shared list; a helper that allocates more than it is given is still
//!     rejected.
//!  3. A throw or a trap at the bottom of a search path, with a reuse token
//!     held across the recursive call in every frame above: nothing leaks.
//!  4. Callees that are not copied (recursive, mutually recursive,
//!     performing an effect, installing a handler, called through a
//!     function value, over the size budget, `@fbip` themselves) behave as
//!     before.
//!  5. A chain of helpers, helpers with two exits, a branch that returns
//!     the matched value, a helper in another package, and the nullable
//!     token of an outer variable.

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
        let p = std::env::temp_dir().join(format!("ker-v12-xcall-{tag}-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Self(p.canonicalize().unwrap())
    }
    fn file(&self, name: &str, src: &str) -> PathBuf {
        let p = self.0.join(name);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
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

/// `ker <args> <target>` run in `target`'s directory (`target` is a source
/// file, or a package directory given as itself).
fn ker(args: &[&str], target: &Path) -> Output {
    let (dir, arg) = if target.is_dir() { (target, Path::new(".")) } else { (target.parent().unwrap(), target) };
    Command::new(KER)
        .args(args)
        .arg(arg)
        .current_dir(dir)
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

/// Remove `STATS label=...` lines without altering trailing newlines.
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

/// `(adt_allocs, adt_reuses)` of the `STATS label=<label>` line.
fn cells(stdout: &str, label: &str) -> (i64, i64) {
    let s = stats(stdout, label);
    (s["adt_allocs"], s["adt_reuses"])
}

struct Run {
    code: i32,
    /// Program output (identical on both back ends).
    out: String,
    /// Evaluator stderr (for asserting matching trap category/message).
    eval_err: String,
    /// Native stderr (for asserting matching trap category/message).
    native_err: String,
    /// Native stdout, `STATS` lines included.
    native: String,
}

/// Run `target` on the evaluator and natively under ASan/UBSan (plus any
/// `extra` native flags): compare the program output without `--stats`,
/// then collect the counters in a `--stats` run and require an empty native
/// heap at exit.
fn both(target: &Path, extra: &[&str]) -> Run {
    let what = target.display().to_string();
    let e = ker(&["run", "--eval"], target);
    let mut plain_args = vec!["run", "--native-only", "--asan"];
    plain_args.extend_from_slice(extra);
    let np = ker(&plain_args, target);
    let (po, pe) = (text(&np.stdout), text(&np.stderr));
    assert_clean(&what, &pe);
    let (ec, pc) = (e.status.code().unwrap_or(-1), np.status.code().unwrap_or(-1));
    let eo = text(&e.stdout);
    assert_eq!(ec, pc, "{what}: exit codes differ (eval {ec}, native {pc}):\neval: {}\nnative: {po}\n{pe}", text(&e.stderr));
    assert_eq!(strip_stats_lines(&eo), strip_stats_lines(&po), "{what}: eval and native disagree\nnative stderr: {pe}");

    let mut stats_args = vec!["run", "--native-only", "--asan", "--stats"];
    stats_args.extend_from_slice(extra);
    let n = ker(&stats_args, target);
    let (no, ne) = (text(&n.stdout), text(&n.stderr));
    assert_clean(&what, &ne);
    assert_eq!(ec, n.status.code().unwrap_or(-1), "{what}: exit code changed under --stats");
    assert_eq!(stats(&no, "exit")["live_bytes"], 0, "{what}: native leaked:\n{no}");
    Run { code: ec, out: strip_stats_lines(&eo), eval_err: text(&e.stderr), native_err: pe, native: no }
}

/// `both`, and the program must succeed.
fn ok(target: &Path, extra: &[&str]) -> Run {
    let r = both(target, extra);
    assert_eq!(r.code, 0, "{}: failed:\n{}", target.display(), r.native);
    r
}

/// The native build fails with `E_FBIP` naming `who`.
fn fbip_error(file: &Path, who: &str) {
    let o = ker(&["run", "--native-only", "--asan", "--stats"], file);
    let err = text(&o.stderr);
    assert_ne!(o.status.code(), Some(0), "{}: compiled:\n{}", file.display(), text(&o.stdout));
    assert!(err.contains("error[E_FBIP]") && err.contains(&format!("`{who}`")), "{}: expected E_FBIP at `{who}`:\n{err}", file.display());
}

const COMMON: &str = r#"use std::list::{List, Cons, Nil}

fn build(n: Int, acc: List[Int]) -> List[Int] {
  if n <= 0 { acc } else { build(n - 1, Cons(n, acc)) }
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
// 1. Okasaki's red-black tree: `rb_ins`'s node is rebuilt by `rb_balance`
// ============================================================================

const RB_N: i64 = 5000;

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

  // A snapshot taken half way keeps every cell it reaches.
  var s = Leaf
  var j = 0
  while j < 2500 {
    s = rb_insert(s, key(j))
    j += 1
  }
  let snap = s
  let (bcnt, bchk) = rb_list_checksum(rb_to_list(snap, Nil))
  bench_reset_stats()
  while j < n {
    s = rb_insert(s, key(j))
    j += 1
  }
  bench_report_stats("rb_snapshot")
  let (acnt, achk) = rb_list_checksum(rb_to_list(snap, Nil))
  let (scnt, schk) = rb_list_checksum(rb_to_list(s, Nil))
  println("snapshot before={bcnt}/{bchk} after={acnt}/{achk} full={scnt}/{schk}")

  // Every intermediate tree kept alive: each insert copies its path.
  bench_reset_stats()
  var a = Leaf
  var snaps: Array[Tree] = []
  var k = 0
  while k < n {
    a = rb_insert(a, key(k))
    snaps = push(snaps, a)
    k += 1
  }
  bench_report_stats("rb_aliased")
  let (lcnt, lchk) = rb_list_checksum(rb_to_list(a, Nil))
  let (mcnt, mchk) = rb_list_checksum(rb_to_list(snaps[2499], Nil))
  let (fcnt, _) = rb_list_checksum(rb_to_list(snaps[0], Nil))
  println("aliased count={lcnt} checksum={lchk} mid={mcnt}/{mchk} first={fcnt} snaps={len(snaps)}")
}
"#;

#[test]
fn red_black_insert_allocates_one_cell_per_key() {
    // The benchmark's tree code, verbatim (`rb_balance` through
    // `rb_list_checksum`), with a deterministic 5,000-insert driver.
    let bench = std::fs::read_to_string(root().join("benches/v10/ker_effects_fbip.ker")).unwrap();
    let (a, b) = (bench.find("type Color = Red | Black").unwrap(), bench.find("fn sm_mix").unwrap());
    let src = format!("use std::list::{{List, Cons, Nil}}\n\n{}{RB_MAIN}", &bench[a..b]);
    assert!(src.contains("fn rb_balance(") && src.contains("rb_balance(color, rb_ins(l, x), v, r)"), "the benchmark's tree code moved");
    let t = Temp::new("rb");
    let f = t.file("rb.ker", &src);
    let r = ok(&f, &[]);
    assert_eq!(
        r.out,
        "unique count=5000 checksum=3028216673646\n\
         snapshot before=2500/1514060638768 after=2500/1514060638768 full=5000/3028216673646\n\
         aliased count=5000 checksum=3028216673646 mid=2500/1514060638768 first=1 snaps=5000\n"
    );

    // Unique tree: every node on the search path, and every node a
    // rotation takes apart, is rebuilt in place. Only the new key's node
    // is a fresh cell (the compiler before this change: 60,867 cells), plus
    // the 1 initial empty-tree/benchmark setup cell (zero-insert control = 1).
    let (allocs, reuses) = cells(&r.native, "rb_unique");
    assert_eq!(allocs, RB_N + 1, "rb_unique: {:?}", stats(&r.native, "rb_unique"));
    assert!(reuses >= 60_000, "rb_unique: {:?}", stats(&r.native, "rb_unique"));

    // 2,500 more inserts after the snapshot: each of the snapshot's 2,500
    // cells is copied at most once, then the copies are reused.
    let (allocs, reuses) = cells(&r.native, "rb_snapshot");
    assert!((2500..=2 * 2500 + 50).contains(&allocs), "rb_snapshot: {:?}", stats(&r.native, "rb_snapshot"));
    assert!(reuses >= 20_000, "rb_snapshot: {:?}", stats(&r.native, "rb_snapshot"));

    // Every version kept: each insert copies its whole path.
    let (allocs, _) = cells(&r.native, "rb_aliased");
    assert!(allocs >= 10 * RB_N, "rb_aliased: {:?}", stats(&r.native, "rb_aliased"));

    // With reuse turned off every token is null: same trees, fresh cells.
    let r2 = ok(&f, &["--no-reuse"]);
    assert_eq!(r2.out, r.out);
    let (allocs, reuses) = cells(&r2.native, "rb_unique");
    assert!(allocs >= 10 * RB_N && reuses == 0, "--no-reuse: {:?}", stats(&r2.native, "rb_unique"));
}

// ============================================================================
// 2. Helper-factored `@fbip(0)` map and reverse
// ============================================================================

const FBIP_HELPERS: &str = r#"
fn rebuild(h: Int, t: List[Int]) -> List[Int] { Cons(h + 1, t) }

fn push_front(h: Int, acc: List[Int]) -> List[Int] { Cons(h, acc) }

@fbip(0)
fn map_inc(xs: List[Int]) -> List[Int] {
  match xs {
    Nil => Nil,
    Cons(h, t) => rebuild(h, map_inc(t)),
  }
}

@fbip(0)
fn rev_onto(xs: List[Int], acc: List[Int]) -> List[Int] {
  match xs {
    Nil => acc,
    Cons(h, t) => rev_onto(t, push_front(h, acc)),
  }
}

// The same two functions without the contract, for lists that are shared.
fn map_inc_any(xs: List[Int]) -> List[Int] {
  match xs {
    Nil => Nil,
    Cons(h, t) => rebuild(h, map_inc_any(t)),
  }
}

fn rev_onto_any(xs: List[Int], acc: List[Int]) -> List[Int] {
  match xs {
    Nil => acc,
    Cons(h, t) => rev_onto_any(t, push_front(h, acc)),
  }
}

fn main() ! {Console, RuntimeStats} {
  let u = build(3000, Nil)
  bench_reset_stats()
  let mu = map_inc(u)
  bench_report_stats("map_unique")
  println("map_unique {total(mu)}")
  let v = build(3000, Nil)
  bench_reset_stats()
  let rv = rev_onto(v, Nil)
  bench_report_stats("rev_unique")
  println("rev_unique {total(rv)}")

  // Deep enough that the reverse must still run as a loop.
  let big = build(200000, Nil)
  bench_reset_stats()
  let rbig = rev_onto(big, Nil)
  bench_report_stats("rev_big")
  println("rev_big {total(rbig)}")

  let a = build(3000, Nil)
  bench_reset_stats()
  let ma = map_inc_any(a)
  bench_report_stats("map_aliased")
  println("map_aliased {total(a)} {total(ma)}")
  let b = build(3000, Nil)
  bench_reset_stats()
  let rb = rev_onto_any(b, Nil)
  bench_report_stats("rev_aliased")
  println("rev_aliased {total(b)} {total(rb)}")

  let c = build(3000, Nil)
  bench_reset_stats()
  let mc = map_inc_any(c)
  bench_report_stats("map_any_unique")
  println("map_any_unique {total(mc)}")
}
"#;

#[test]
fn helper_factored_fbip0_map_and_reverse_allocate_nothing() {
    let t = Temp::new("fbip");
    let f = t.file("fbip_helpers.ker", &program(FBIP_HELPERS));
    let r = ok(&f, &[]);
    let lines: Vec<&str> = r.out.lines().collect();
    assert_eq!(
        lines[..2],
        ["map_unique -4035831045769902884", "rev_unique 3557269704591889956"],
        "{}",
        r.out
    );
    assert!(lines[2].starts_with("rev_big "), "{}", r.out);
    assert_eq!(
        lines[3..],
        [
            "map_aliased -6284675072963946148 -4035831045769902884",
            "rev_aliased -6284675072963946148 3557269704591889956",
            "map_any_unique -4035831045769902884",
        ],
        "{}",
        r.out
    );
    // Unique lists: the cell taken apart in the `@fbip(0)` function is the
    // one its helper builds.
    assert_eq!(cells(&r.native, "map_unique"), (0, 3000));
    assert_eq!(cells(&r.native, "rev_unique"), (0, 3000));
    assert_eq!(cells(&r.native, "rev_big"), (0, 200_000));
    assert_eq!(cells(&r.native, "map_any_unique"), (0, 3000));
    // Shared lists: every cell is copied, the original is untouched.
    assert_eq!(cells(&r.native, "map_aliased"), (3000, 0));
    assert_eq!(cells(&r.native, "rev_aliased"), (3000, 0));

    // A helper that builds two cells from one: the second is a fresh
    // allocation, so the contract still fails.
    let two = FBIP_HELPERS.replace("{ Cons(h + 1, t) }", "{ Cons(h + 1, Cons(h, t)) }");
    assert_ne!(two, FBIP_HELPERS);
    fbip_error(&t.file("fbip_two.ker", &program(&two)), "map_inc");

    // A shared argument to the `@fbip(0)` function is still refused.
    let shared = FBIP_HELPERS.replace("  let mu = map_inc(u)\n", "  let mu = map_inc(u)\n  println(\"orig {total(u)}\")\n");
    assert_ne!(shared, FBIP_HELPERS);
    fbip_error(&t.file("fbip_shared.ker", &program(&shared)), "main");
}

// ============================================================================
// 3. A throw or a trap while tokens are held across calls
// ============================================================================

const TREE: &str = r#"
type T = L | N(T, Int, T)

fn mk(l: T, v: Int, r: T) -> T { N(l, v, r) }

fn to_list(t: T, acc: List[Int]) -> List[Int] {
  match t {
    L => acc,
    N(l, v, r) => to_list(l, Cons(v, to_list(r, acc))),
  }
}

fn key(i: Int) -> Int { bit_and(wrapping_mul(i, 2654435761), 1048575) }
"#;

const THROW: &str = r#"
// The matched cell's token is held across the recursive call; a duplicate
// key throws from the bottom of the search path.
fn ins_new(t: T, x: Int) -> T ! Throw[String] {
  match t {
    L => N(L, x, L),
    N(l, v, r) => if x < v { mk(ins_new(l, x), v, r) } else if x > v { mk(l, v, ins_new(r, x)) } else { throw("duplicate {x}") },
  }
}

fn grow(n: Int) -> T ! Throw[String] {
  var t = L
  var i = 0
  while i < n {
    t = ins_new(t, key(i))
    i += 1
  }
  t
}

fn main() ! {Console, RuntimeStats} {
  bench_reset_stats()
  let a = attempt(fn() { grow(1500) })
  bench_report_stats("no_throw")
  match a { Ok(t) => println("ok {total(to_list(t, Nil))}"), Err(m) => println("err {m}") }

  // Unique tree, duplicate key: the throw unwinds through every node on
  // the search path, each holding a token.
  bench_reset_stats()
  let b = attempt(fn() { ins_new(grow(1500), key(777)) })
  bench_report_stats("throw_unique")
  match b { Ok(t) => println("ok {total(to_list(t, Nil))}"), Err(m) => println("err {m}") }

  // Shared tree, duplicate key: the original survives the throw intact.
  let keep = match attempt(fn() { grow(1500) }) { Ok(t) => t, Err(_) => L }
  let before = total(to_list(keep, Nil))
  let c = attempt(fn() { ins_new(keep, key(42)) })
  match c { Ok(t) => println("ok {total(to_list(t, Nil))}"), Err(m) => println("err {m} {before} {total(to_list(keep, Nil))}") }

  // The same shared tree takes a new key by copying one path.
  let d = attempt(fn() { ins_new(keep, 5) })
  match d { Ok(t) => println("ok {total(to_list(t, Nil))} {total(to_list(keep, Nil))}"), Err(m) => println("err {m}") }
}
"#;

const TRAP: &str = r#"
// A duplicate key divides by zero at the bottom of the search path, while
// every node above it holds a reuse token across its recursive call.
fn ins_or_trap(t: T, x: Int) -> T {
  match t {
    L => N(L, x, L),
    N(l, v, r) => if x < v { mk(ins_or_trap(l, x), v, r) } else if x > v { mk(l, v, ins_or_trap(r, x)) } else { N(l, int::quot(v, x - v), r) },
  }
}

fn size(t: T) -> Int {
  match t {
    L => 0,
    N(l, _, r) => size(l) + 1 + size(r),
  }
}

fn main() ! Console {
  var t = L
  var i = 0
  while i < 500 {
    t = ins_or_trap(t, key(i))
    i += 1
  }
  println("built {size(t)}")
  let u = ins_or_trap(t, key(123))
  println("never {size(u)}")
}
"#;

#[test]
fn throw_and_trap_release_tokens_held_across_calls() {
    let t = Temp::new("abort");
    let f = t.file("throw.ker", &program(&format!("{TREE}{THROW}")));
    let r = ok(&f, &[]);
    assert_eq!(
        r.out,
        "ok -3944643819890073144\n\
         err duplicate 23097\n\
         err duplicate 653066 -3944643819890073144 -3944643819890073144\n\
         ok -4420675006296203613 -3944643819890073144\n"
    );
    // 1,500 new keys: one cell each (plus the closure's and `Ok`'s); every
    // node on a search path is rebuilt in place by the helper.
    let (allocs, reuses) = cells(&r.native, "no_throw");
    assert!((1500..=1510).contains(&allocs) && reuses >= 20_000, "no_throw: {:?}", stats(&r.native, "no_throw"));
    // The failed insert allocates nothing for the tree, and the tree it was
    // given is freed with the tokens taken on the way down (`both` checked
    // that the heap is empty at exit).
    let s = stats(&r.native, "throw_unique");
    assert!((1500..=1512).contains(&s["adt_allocs"]) && s["frees"] >= 1500, "throw_unique: {s:?}");

    // A trap unwinds the same frames: both back ends fail alike, and the
    // native heap is empty at exit.
    let f = t.file("trap.ker", &program(&format!("{TREE}{TRAP}")));
    let r = both(&f, &[]);
    assert_ne!(r.code, 0);
    assert_eq!(r.out, "built 500\n");
    assert!(
        r.eval_err.contains("division by zero") || r.eval_err.contains("div") || r.eval_err.contains("quot"),
        "expected division-by-zero trap in eval stderr:\n{}",
        r.eval_err
    );
    assert!(
        r.native_err.contains("division by zero") || r.native_err.contains("div"),
        "expected division-by-zero trap in native stderr:\n{}",
        r.native_err
    );
    let s = stats(&r.native, "exit");
    assert!(s["adt_reuses"] >= 4000, "trap: the 500 inserts before it reuse their paths: {s:?}");
}

// ============================================================================
// 4. Callees that are not copied into their callers
// ============================================================================

const NOT_COPIED: &str = r#"
// Recursive: counts `k` down before it builds.
fn cons_rec(h: Int, t: List[Int], k: Int) -> List[Int] {
  if k <= 0 { Cons(h, t) } else { cons_rec(h + 1, t, k - 1) }
}

fn map_rec(xs: List[Int]) -> List[Int] {
  match xs {
    Nil => Nil,
    Cons(h, t) => cons_rec(h, map_rec(t), 2),
  }
}

// Mutually recursive.
fn cons_even(h: Int, t: List[Int], k: Int) -> List[Int] {
  if k <= 0 { Cons(h, t) } else { cons_odd(h + 1, t, k - 1) }
}

fn cons_odd(h: Int, t: List[Int], k: Int) -> List[Int] {
  if k <= 0 { Cons(0 - h, t) } else { cons_even(h + 1, t, k - 1) }
}

fn map_mutual(xs: List[Int]) -> List[Int] {
  match xs {
    Nil => Nil,
    Cons(h, t) => cons_even(h, map_mutual(t), 3),
  }
}

// Performs an effect before it builds.
effect Tick { tick(n: Int) -> Int }

fn cons_tick(h: Int, t: List[Int]) -> List[Int] ! Tick {
  Cons(tick(h), t)
}

fn map_tick(xs: List[Int]) -> List[Int] ! Tick {
  match xs {
    Nil => Nil,
    Cons(h, t) => cons_tick(h, map_tick(t)),
  }
}

fn ticking(body: () -> a ! {Tick | e}) -> (a, Int) ! e {
  handle body() state seen = 0 {
    return(x) => (x, seen),
    tick(n) => {
      seen = seen + 1
      resume(n + seen)
    }
  }
}

// Installs a handler around its own work.
fn cons_guarded(h: Int, t: List[Int]) -> List[Int] {
  match attempt(fn() { if h < 0 { throw("negative") } else { h * 3 } }) {
    Ok(v) => Cons(v, t),
    Err(_) => Cons(0, t),
  }
}

fn map_guarded(xs: List[Int]) -> List[Int] {
  match xs {
    Nil => Nil,
    Cons(h, t) => cons_guarded(h, map_guarded(t)),
  }
}

// Called through a function value.
fn cons_plain(h: Int, t: List[Int]) -> List[Int] { Cons(h + 5, t) }

fn map_with(xs: List[Int], f: (Int, List[Int]) -> List[Int]) -> List[Int] {
  match xs {
    Nil => Nil,
    Cons(h, t) => f(h, map_with(t, f)),
  }
}

// Its own `@fbip(0)` contract: it rebuilds what it is given.
@fbip(0)
fn bump_head(xs: List[Int]) -> List[Int] {
  match xs {
    Nil => Nil,
    Cons(h, t) => Cons(h + 1, t),
  }
}

fn main() ! {Console, RuntimeStats} {
  let a = build(2000, Nil)
  bench_reset_stats()
  let ra = map_rec(a)
  bench_report_stats("recursive")
  println("recursive {total(ra)}")

  let b = build(2000, Nil)
  bench_reset_stats()
  let rb = map_mutual(b)
  bench_report_stats("mutual")
  println("mutual {total(rb)}")

  let c = build(2000, Nil)
  bench_reset_stats()
  let (rc, seen) = ticking(fn() { map_tick(c) })
  bench_report_stats("perform")
  println("perform {total(rc)} {seen}")

  let d = build(2000, Nil)
  bench_reset_stats()
  let rd = map_guarded(d)
  bench_report_stats("handler")
  println("handler {total(rd)}")

  let e = build(2000, Nil)
  bench_reset_stats()
  let re = map_with(e, cons_plain)
  bench_report_stats("indirect")
  println("indirect {total(re)}")
  let e2 = build(2000, Nil)
  let k = 7
  bench_reset_stats()
  let re2 = map_with(e2, fn(h: Int, t: List[Int]) { Cons(h + k, t) })
  bench_report_stats("closure")
  println("closure {total(re2)}")

  let g = build(2000, Nil)
  bench_reset_stats()
  let rg = bump_head(g)
  bench_report_stats("fbip_callee")
  println("fbip_callee {total(rg)}")

  let s = build(2000, Nil)
  let rs = (map_rec(s), map_mutual(s), map_guarded(s), map_with(s, cons_plain))
  let (s1, s2, s3, s4) = rs
  println("shared {total(s)} {total(s1)} {total(s2)} {total(s3)} {total(s4)}")
}
"#;

/// An `@fbip(0)` map over a unique list whose cell is built by `call`
/// (a call of one of `helpers`).
fn fbip_caller(helpers: &str, call: &str) -> String {
    program(&format!(
        r#"
{helpers}
@fbip(0)
fn map_f(xs: List[Int]) -> List[Int] {{
  match xs {{
    Nil => Nil,
    Cons(h, t) => {call},
  }}
}}

fn main() ! {{Console, RuntimeStats}} {{
  let a = build(500, Nil)
  bench_reset_stats()
  let ra = map_f(a)
  bench_report_stats("map_f")
  println("map_f {{total(ra)}}")
}}
"#
    ))
}

const REC_HELPER: &str = r#"fn cons_rec(h: Int, t: List[Int], k: Int) -> List[Int] {
  if k <= 0 { Cons(h, t) } else { cons_rec(h + 1, t, k - 1) }
}
"#;

const MUTUAL_HELPERS: &str = r#"fn cons_even(h: Int, t: List[Int], k: Int) -> List[Int] {
  if k <= 0 { Cons(h, t) } else { cons_odd(h + 1, t, k - 1) }
}

fn cons_odd(h: Int, t: List[Int], k: Int) -> List[Int] {
  if k <= 0 { Cons(0 - h, t) } else { cons_even(h + 1, t, k - 1) }
}
"#;

/// `cons_mix` with `lines` statements before its `Cons`, mapped over a list.
fn sized_helper(lines: usize, fbip: bool) -> String {
    let body: Vec<String> = (1..=lines).map(|i| format!("  let a{i} = wrapping_add(wrapping_mul(a{}, 3), {i})\n", i - 1)).collect();
    let contract = if fbip { "@fbip(0)\n" } else { "" };
    program(&format!(
        r#"
fn cons_mix(a0: Int, t: List[Int]) -> List[Int] {{
{}  Cons(a{lines}, t)
}}

{contract}fn map_mix(xs: List[Int]) -> List[Int] {{
  match xs {{
    Nil => Nil,
    Cons(h, t) => cons_mix(h, map_mix(t)),
  }}
}}

fn main() ! {{Console, RuntimeStats}} {{
  let a = build(2000, Nil)
  bench_reset_stats()
  let ra = map_mix(a)
  bench_report_stats("mix")
  println("mix {{total(ra)}}")
}}
"#,
        body.concat()
    ))
}

#[test]
fn callees_that_are_not_copied_behave_as_before() {
    let t = Temp::new("not-copied");
    let f = t.file("not_copied.ker", &program(NOT_COPIED));
    let r = ok(&f, &[]);
    assert_eq!(
        r.out,
        "recursive 2885584099589491432\n\
         mutual 7109543999230629912\n\
         perform -3980749837908857600 2000\n\
         handler -5159455403149004104\n\
         indirect -8653056123161320984\n\
         closure 8250175826617539560\n\
         fbip_callee 3087179257950185159\n\
         shared 4429096223520182504 2885584099589491432 7109543999230629912 -5159455403149004104 -8653056123161320984\n"
    );
    // The caller's cell is released before the call and the callee builds a
    // fresh one: no reuse reaches across these calls.
    assert_eq!(cells(&r.native, "recursive"), (2000, 0));
    assert_eq!(cells(&r.native, "mutual"), (2000, 0));
    assert_eq!(cells(&r.native, "indirect"), (2000, 0));
    for label in ["perform", "closure"] {
        let (allocs, reuses) = cells(&r.native, label);
        assert!(allocs >= 2000 && reuses == 0, "{label}: {:?}", stats(&r.native, label));
    }
    assert!(cells(&r.native, "handler").0 >= 2000, "handler: {:?}", stats(&r.native, "handler"));
    // The `@fbip(0)` callee reuses the one cell it rewrites.
    assert_eq!(cells(&r.native, "fbip_callee"), (0, 1));

    // An `@fbip(0)` caller of a helper that is not copied has no
    // zero-allocation proof for the call, as before; with a helper that is
    // copied, the same caller is accepted.
    fbip_error(&t.file("rec_fbip.ker", &fbip_caller(REC_HELPER, "cons_rec(h, map_f(t), 2)")), "map_f");
    fbip_error(&t.file("mutual_fbip.ker", &fbip_caller(MUTUAL_HELPERS, "cons_even(h, map_f(t), 3)")), "map_f");
    fbip_error(
        &t.file("indirect_fbip.ker", &fbip_caller("fn apply2(f: (Int, List[Int]) -> List[Int], h: Int, t: List[Int]) -> List[Int] { f(h, t) }\nfn cons_plain(h: Int, t: List[Int]) -> List[Int] { Cons(h, t) }\n", "apply2(cons_plain, h, map_f(t))")),
        "map_f",
    );
    let plain = ok(&t.file("plain_fbip.ker", &fbip_caller("fn cons_plain(h: Int, t: List[Int]) -> List[Int] { Cons(h + 5, t) }\n", "cons_plain(h, map_f(t))")), &[]);
    assert_eq!(cells(&plain.native, "map_f"), (0, 500));

    // The size budget: a 20-statement helper is copied (its caller's cell
    // is reused, and an `@fbip(0)` caller is accepted); a 300-statement one
    // is called (fresh cells; an `@fbip(0)` caller is rejected).
    let small = ok(&t.file("small.ker", &sized_helper(20, false)), &[]);
    assert_eq!(cells(&small.native, "mix"), (0, 2000));
    let small_fbip = ok(&t.file("small_fbip.ker", &sized_helper(20, true)), &[]);
    assert_eq!(small_fbip.out, small.out);
    assert_eq!(cells(&small_fbip.native, "mix"), (0, 2000));
    let large = ok(&t.file("large.ker", &sized_helper(300, false)), &[]);
    assert_eq!(large.out, "mix 2444202545069468776\n");
    assert_eq!(cells(&large.native, "mix"), (2000, 0));
    fbip_error(&t.file("large_fbip.ker", &sized_helper(300, true)), "map_mix");
}

// ============================================================================
// 5. Chains, helpers with two exits, a branch that returns the matched
//    value, another package's helper, and the outer nullable token
// ============================================================================

const SHAPES: &str = r#"
// f1 -> g2 -> h3: the cell `f1` takes apart is rebuilt two calls down.
fn h3(a: Int, t: List[Int]) -> List[Int] { Cons(a, t) }
fn g2(a: Int, t: List[Int]) -> List[Int] { h3(a * 2, t) }
fn f1(xs: List[Int]) -> List[Int] {
  match xs {
    Nil => Nil,
    Cons(a, t) => g2(a + 1, f1(t)),
  }
}

// A helper with two exits: either one rebuilds the caller's cell.
fn mk_if(swap: Bool, l: T, v: Int, r: T) -> T {
  if swap { N(r, v, l) } else { N(l, v, r) }
}

// `rb_ins`'s shape: two branches call the helper, the third returns `t`.
fn ins(t: T, x: Int) -> T {
  match t {
    L => N(L, x, L),
    N(l, v, r) => if x < v { mk(ins(l, x), v, r) } else if x > v { mk(l, v, ins(r, x)) } else { t },
  }
}

fn ins2(t: T, x: Int) -> T {
  match t {
    L => mk_if(false, L, x, L),
    N(l, v, r) => if x < v { mk_if(false, ins2(l, x), v, r) } else if x > v { mk_if(false, l, v, ins2(r, x)) } else { t },
  }
}

fn mirror(t: T) -> T {
  match t {
    L => L,
    N(l, v, r) => mk_if(true, mirror(l), v, mirror(r)),
  }
}

// The helper's result is wrapped again: two cells built, one token.
fn wrap(t: T, x: Int) -> T {
  match t {
    L => L,
    N(l, v, r) => N(mk_if(x > v, l, v, r), x, L),
  }
}

fn main() ! {Console, RuntimeStats} {
  let u = build(3000, Nil)
  bench_reset_stats()
  let fu = f1(u)
  bench_report_stats("chain_unique")
  println("chain_unique {total(fu)}")
  let a = build(3000, Nil)
  bench_reset_stats()
  let fa = f1(a)
  bench_report_stats("chain_aliased")
  println("chain_aliased {total(a)} {total(fa)}")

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

  var t2 = L
  var i2 = 0
  while i2 < 2000 {
    t2 = ins2(t2, key(i2))
    i2 += 1
  }
  bench_reset_stats()
  var j2 = 0
  while j2 < 2000 {
    t2 = ins2(t2, key(j2 + 7))
    j2 += 1
  }
  bench_report_stats("ins2_unique")
  println("ins2 {total(to_list(t2, Nil))}")

  var s = L
  var k = 0
  while k < 1000 {
    s = ins(s, key(k))
    k += 1
  }
  let snap = s
  let before = total(to_list(snap, Nil))
  bench_reset_stats()
  while k < 2000 {
    s = ins(s, key(k))
    k += 1
  }
  bench_report_stats("ins_snapshot")
  println("snapshot {before} {total(to_list(snap, Nil))} {total(to_list(s, Nil))}")

  bench_reset_stats()
  let m = mirror(t2)
  bench_report_stats("mirror_unique")
  println("mirror {total(to_list(m, Nil))}")
  let keep = ins(ins(ins(L, 2), 1), 3)
  bench_reset_stats()
  let mk2 = mirror(keep)
  bench_report_stats("mirror_aliased")
  println("mirror_aliased {total(to_list(keep, Nil))} {total(to_list(mk2, Nil))}")

  let w0 = ins(ins(ins(L, 2), 1), 3)
  bench_reset_stats()
  let w = wrap(w0, 9)
  bench_report_stats("wrap_unique")
  println("wrap {total(to_list(w, Nil))}")
}
"#;

#[test]
fn helper_chains_and_two_exit_helpers_rebuild_the_callers_cell() {
    let t = Temp::new("shapes");
    let f = t.file("shapes.ker", &program(&format!("{TREE}{SHAPES}")));
    let r = ok(&f, &[]);
    assert_eq!(
        r.out,
        "chain_unique -8071662091539805768\n\
         chain_aliased -6284675072963946148 -8071662091539805768\n\
         ins -9186849738706908335\n\
         ins2 -9186849738706908335\n\
         snapshot 5617311137790051296 5617311137790051296 1130713743334869230\n\
         mirror 2126682679423942545\n\
         mirror_aliased 1026 2946\n\
         wrap 91335\n"
    );
    // Two calls down, the bottom helper builds in the top caller's cell.
    assert_eq!(cells(&r.native, "chain_unique"), (0, 3000));
    assert_eq!(cells(&r.native, "chain_aliased"), (3000, 0));
    // 2,000 more keys, 8 of them new: one cell per new key, every node on
    // a search path rebuilt in place; a duplicate key (the branch that
    // returns `t`) frees its token and builds nothing. The same counts as
    // the tree written without a helper (`v12_reuse_intraproc`).
    assert_eq!(cells(&r.native, "ins_unique"), (8, 34624));
    assert_eq!(cells(&r.native, "ins2_unique"), (8, 34624));
    // A snapshot's 1,000 cells are copied at most once each.
    let (allocs, reuses) = cells(&r.native, "ins_snapshot");
    assert!((1000..=2001).contains(&allocs) && reuses >= 10_000, "ins_snapshot: {:?}", stats(&r.native, "ins_snapshot"));
    // Both exits of the helper build in the caller's cell.
    assert_eq!(cells(&r.native, "mirror_unique"), (0, 2007));
    assert_eq!(cells(&r.native, "mirror_aliased"), (3, 0));
    // One dead cell, two cells built: one reuse, one fresh cell.
    assert_eq!(cells(&r.native, "wrap_unique"), (1, 1));

    let r2 = ok(&f, &["--no-reuse"]);
    assert_eq!(r2.out, r.out);
    assert_eq!(cells(&r2.native, "chain_unique"), (3000, 0));
}

#[test]
fn a_helper_in_another_package_rebuilds_the_callers_cell() {
    let t = Temp::new("pkg");
    t.file("treelib/ker.toml", "[package]\nname = \"treelib\"\nversion = \"0.1.0\"\nedition = \"2026\"\n");
    t.file(
        "treelib/src/lib.ker",
        r#"pub type T = L | N(T, Int, T)

pub fn mk(l: T, v: Int, r: T) -> T { N(l, v, r) }

pub fn ins(t: T, x: Int) -> T {
  match t {
    L => N(L, x, L),
    N(l, v, r) => if x < v { mk(ins(l, x), v, r) } else if x > v { mk(l, v, ins(r, x)) } else { t },
  }
}

pub fn sum(t: T) -> Int {
  match t {
    L => 0,
    N(l, v, r) => sum(l) + v + sum(r),
  }
}
"#,
    );
    t.file("app/ker.toml", "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\ntreelib = { path = \"../treelib\" }\n");
    t.file(
        "app/src/main.ker",
        r#"use treelib
use treelib::{T, L, N}

fn mirror(t: T) -> T {
  match t {
    L => L,
    N(l, v, r) => treelib::mk(mirror(r), v, mirror(l)),
  }
}

fn key(i: Int) -> Int { bit_and(wrapping_mul(i, 2654435761), 1048575) }

fn main() ! {Console, RuntimeStats} {
  var t = L
  var i = 0
  while i < 1000 {
    t = treelib::ins(t, key(i))
    i += 1
  }
  bench_reset_stats()
  var j = 0
  while j < 1000 {
    t = treelib::ins(t, key(j + 7))
    j += 1
  }
  bench_report_stats("pkg_ins")
  println("ins {treelib::sum(t)}")
  bench_reset_stats()
  let m = mirror(t)
  bench_report_stats("pkg_mirror")
  println("mirror {treelib::sum(m)}")
}
"#,
    );
    let r = ok(&t.0.join("app"), &[]);
    assert_eq!(r.out, "ins 529093833\nmirror 529093833\n");
    // The library's own caller and the application's caller both build in
    // the cell they take apart.
    assert_eq!(cells(&r.native, "pkg_ins"), (8, 13205));
    assert_eq!(cells(&r.native, "pkg_mirror"), (0, 1007));
}

const NULLABLE: &str = r#"
fn bump_cell(h: Int, t: List[Int]) -> List[Int] { Cons(h + 1, t) }

// Written out: the matched `xs` cell, not the possibly-`Nil` `spare`,
// builds the result.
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

// The same through a helper.
@fbip(0)
fn bump_or_spare_via(keep: Bool, spare: List[Int], xs: List[Int]) -> List[Int] {
  if keep {
    spare
  } else {
    match xs {
      Nil => Nil,
      Cons(h, t) => bump_cell(h, t),
    }
  }
}

@fbip(0)
fn bump_cond_or_spare_via(keep: Bool, flag: Bool, spare: List[Int], xs: List[Int]) -> List[Int] {
  if keep {
    spare
  } else {
    match xs {
      Nil => Nil,
      Cons(h, t) => if flag { bump_cell(h, t) } else { bump_cell(h + 1, t) },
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
  let b = bump_or_spare_via(false, Nil, Cons(20, Nil))
  bench_report_stats("via_helper")
  bench_reset_stats()
  let c = bump_cond_or_spare_via(false, false, Nil, Cons(30, Nil))
  bench_report_stats("via_helper_if")
  let d = bump_or_spare_via(true, Cons(99, Nil), Cons(10, Nil))
  println("a={head_or(a, 0)} b={head_or(b, 0)} c={head_or(c, 0)} d={head_or(d, 0)}")
}
"#;

#[test]
fn inner_matched_cell_still_beats_the_outer_nullable_token() {
    let t = Temp::new("nullable");
    let f = t.file("nullable.ker", &program(NULLABLE));
    let r = ok(&f, &[]);
    assert_eq!(r.out, "a=11 b=21 c=32 d=99\n");
    // In each case the only fresh cell is the argument `Cons(_, Nil)`, and
    // the result is built in it.
    for label in ["direct", "via_helper", "via_helper_if"] {
        assert_eq!(cells(&r.native, label), (1, 1), "{label}: {:?}", stats(&r.native, label));
    }
}

#[test]
fn fallback_does_not_blame_valid_helper_factored_fbip_function() {
    let t = Temp::new("fallback-blame");
    let src = r#"use std::list::{List, Cons, Nil}

fn rebuild_good(h: Int, t: List[Int]) -> List[Int] {
  Cons(h + 1, t)
}

@fbip(0)
fn good_fbip(xs: List[Int]) -> List[Int] {
  match xs {
    Nil => Nil,
    Cons(h, t) => rebuild_good(h, t),
  }
}

@fbip(0)
fn bad_fbip(x: Int) -> List[Int] {
  Cons(x, Nil)
}

fn main() ! Console {
  let _ = good_fbip(Cons(1, Nil))
  let _ = bad_fbip(2)
  println("ok")
}
"#;
    let f = t.file("blame.ker", src);
    let o = ker(&["run", "--native-only", "--asan"], &f);
    let err = text(&o.stderr);
    assert_ne!(o.status.code(), Some(0), "expected bad_fbip to fail:\n{}", text(&o.stdout));
    assert!(err.contains("error[E_FBIP]") && err.contains("bad_fbip"), "expected E_FBIP blaming bad_fbip:\n{err}");
    assert!(!err.contains("good_fbip"), "valid helper-factored good_fbip must not be blamed:\n{err}");
}

#[test]
fn single_block_straight_helper_respects_cumulative_instruction_budget() {
    let t = Temp::new("inst-budget");
    // A 40-step single-block helper that builds a cell, called 40 times in one caller.
    let mut helper = String::from("fn step40(x: Int) -> List[Int] {\n  let v0 = x + 1\n");
    for i in 1..40 {
        helper.push_str(&format!("  let v{i} = v{} + 1\n", i - 1));
    }
    helper.push_str("  Cons(v39, Nil)\n}\n\nfn caller(x: Int) -> Int {\n  var acc = 0\n");
    for _ in 0..40 {
        helper.push_str("  match step40(x + acc) { Nil => {}, Cons(h, _) => { acc = acc + h } }\n");
    }
    helper.push_str("  acc\n}\n\nfn main() ! Console {\n  println(\"{caller(1)}\")\n}\n");
    let src = format!("use std::list::{{List, Cons, Nil}}\n\n{helper}");
    let f = t.file("straight.ker", &src);
    let r = ok(&f, &[]);
    assert!(!r.out.is_empty());
    // Build with `--keep-c --opt 0` and verify cumulative per-caller instruction cap keeps generated C compact.
    let bin = t.0.join("straight_bin");
    let bin_s = bin.to_string_lossy().into_owned();
    let emit = ker(&["build", "--keep-c", "--opt", "0", "-o", &bin_s], &f);
    assert_eq!(emit.status.code(), Some(0), "build --keep-c failed:\n{}", text(&emit.stderr));
    let c_path = bin.with_extension("c");
    assert!(c_path.exists(), "expected emitted C at {}", c_path.display());
    let bytes = std::fs::metadata(&c_path).unwrap().len();
    assert!(bytes < 350_000, "single-block helper escaped instruction budget: emitted C was {bytes} bytes");
}
