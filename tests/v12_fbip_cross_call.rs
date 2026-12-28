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

#[test]
fn mutual_tail_calls_do_not_infer_an_unprovable_unique_result() {
    let t = Temp::new("mutual-tailcall");
    let src = r#"use std::list::{List, Cons, Nil}

effect Ping { ping() -> Unit }

fn peek(xs: List[Int]) -> Int {
  match xs {
    Nil => 0,
    Cons(h, _) => h,
  }
}

fn step_a(n: Int, acc: List[Int]) -> List[Int] ! Ping {
  ping()
  if n <= 0 {
    let _ = peek(acc)
    acc
  } else {
    step_b(n - 1, Cons(n, acc))
  }
}

fn step_b(n: Int, acc: List[Int]) -> List[Int] ! Ping {
  ping()
  if n <= 0 { acc } else { step_a(n - 1, Cons(n, acc)) }
}

fn tri_a(n: Int, acc: List[Int]) -> List[Int] ! Ping {
  ping()
  if n <= 0 {
    let _ = peek(acc)
    acc
  } else {
    tri_b(n - 1, Cons(n, acc))
  }
}

fn tri_b(n: Int, acc: List[Int]) -> List[Int] ! Ping {
  ping()
  if n <= 0 { acc } else { tri_c(n - 1, Cons(n, acc)) }
}

fn tri_c(n: Int, acc: List[Int]) -> List[Int] ! Ping {
  ping()
  if n <= 0 { acc } else { tri_a(n - 1, Cons(n, acc)) }
}

fn tri_entry(n: Int) -> List[Int] ! Ping {
  tri_b(n, Nil)
}

fn main() ! Console {
  let r1 = handle step_b(4, Nil) { ping() => resume() }
  let r2 = handle step_a(3, Nil) { ping() => resume() }
  let r3 = handle tri_entry(5) { ping() => resume() }
  println(show(r1))
  println(show(r2))
  println(show(r3))
}
"#;
    let f = t.file("mutual_tailcall.ker", src);
    let r = ok(&f, &[]);
    assert_eq!(
        r.out,
        "Cons(1, Cons(2, Cons(3, Cons(4, Nil))))\n\
         Cons(1, Cons(2, Cons(3, Nil)))\n\
         Cons(1, Cons(2, Cons(3, Cons(4, Cons(5, Nil)))))\n"
    );
}

#[test]
fn fbip0_refuses_allocating_list_sort_and_parse_float() {
    let t = Temp::new("fbip-alloc");
    let cases = [
        (
            "sort_int",
            r#"use std::list::{List, Cons, Nil}
@fbip(0)
fn sort_shared(xs: List[Int]) -> Int {
  let s = list::sort(xs)
  list::len(s) + list::len(xs)
}
fn main() ! Console {
  let xs = Cons(3, Cons(1, Cons(2, Nil)))
  println(show(sort_shared(xs)))
}
"#,
            "sort_shared",
        ),
        (
            "sort_float",
            r#"use std::list::{List, Cons, Nil}
@fbip(0)
fn sort_shared(xs: List[Float]) -> Int {
  let s = list::sort(xs)
  list::len(s) + list::len(xs)
}
fn main() ! Console {
  let xs = Cons(3.0, Cons(1.0, Cons(2.0, Nil)))
  println(show(sort_shared(xs)))
}
"#,
            "sort_shared",
        ),
        (
            "sort_string",
            r#"use std::list::{List, Cons, Nil}
@fbip(0)
fn sort_shared(p: (List[String], Int)) -> Int {
  let s = list::sort(p.0)
  list::len(s) + list::len(p.0)
}
fn main() ! Console {
  let p = (Cons("b", Cons("a", Nil)), 1)
  println(show(sort_shared(p)))
}
"#,
            "sort_shared",
        ),
        (
            "sort_bytes",
            r#"use std::list::{List, Cons, Nil}
@fbip(0)
fn sort_shared(p: (List[Bytes], Int)) -> Int {
  let s = list::sort(p.0)
  list::len(s) + list::len(p.0)
}
fn main() ! Console {
  let p = (Cons(bytes::from_string("b"), Cons(bytes::from_string("a"), Nil)), 1)
  println(show(sort_shared(p)))
}
"#,
            "sort_shared",
        ),
        (
            "sort_wrapper",
            r#"use std::list::{List, Cons, Nil}
fn sort_wrap(xs: List[Int]) -> List[Int] { list::sort(xs) }
@fbip(0)
fn caller(xs: List[Int]) -> Int {
  let s = sort_wrap(xs)
  list::len(s) + list::len(xs)
}
fn main() ! Console {
  let xs = Cons(3, Cons(1, Cons(2, Nil)))
  println(show(caller(xs)))
}
"#,
            "caller",
        ),
        (
            "parse_float_reuse",
            r#"@fbip(0)
fn sneaky_parse(opt: Option[Float], s: String) -> Option[Float] {
  match opt {
    Some(_) => match str::parse_float(s) {
      Ok(x) => Some(x),
      Err(_) => None,
    },
    None => None,
  }
}
fn main() ! Console {
  let s = "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000001.5"
  println(show(sneaky_parse(Some(0.0), s)))
}
"#,
            "sneaky_parse",
        ),
    ];
    for (name, src, fn_name) in cases {
        let f = t.file(&format!("{name}.ker"), src);
        let o = ker(&["run", "--native-only", "--asan"], &f);
        let err = text(&o.stderr);
        assert_ne!(
            o.status.code(),
            Some(0),
            "{name}: allocating call inside @fbip(0) unexpectedly compiled:\nstdout:\n{}\nstderr:\n{err}",
            text(&o.stdout)
        );
        assert!(
            err.contains("error[E_FBIP]") && err.contains(fn_name),
            "{name}: expected E_FBIP blaming {fn_name}:\n{err}"
        );
    }
}

#[test]
fn fbip_is_enforced_on_trait_default_methods() {
    let t = Temp::new("trait-default-fbip");

    let alloc_direct = r#"type L = Nil | Cons(Int, L)

trait T[a] {
  @fbip(0)
  fn make(x: a) -> L {
    Cons(1, Cons(2, Nil))
  }
}

struct S {}
impl T[S] {}

fn main() ! Console {
  match (S {}).make() {
    Nil => println("0"),
    Cons(h, _) => println(show(h)),
  }
}
"#;
    let f = t.file("alloc_direct.ker", alloc_direct);
    let o = ker(&["run", "--native-only", "--asan"], &f);
    let err = text(&o.stderr);
    assert_ne!(o.status.code(), Some(0), "allocating @fbip(0) trait default compiled:\n{err}");
    assert!(err.contains("error[E_FBIP]") && err.contains("T.make"), "expected E_FBIP on T.make:\n{err}");

    let alloc_generic = r#"type L = Nil | Cons(Int, L)

trait T[a] {
  @fbip(0)
  fn make(x: a) -> L {
    Cons(1, Cons(2, Nil))
  }
}

impl T[Int] {}

fn call_it(x: a) -> L where T[a] { x.make() }

fn main() ! Console {
  println(show(call_it(1)))
}
"#;
    let f2 = t.file("alloc_generic.ker", alloc_generic);
    let o2 = ker(&["run", "--native-only", "--asan"], &f2);
    let err2 = text(&o2.stderr);
    assert_ne!(o2.status.code(), Some(0), "generic call to allocating @fbip(0) trait default compiled:\n{err2}");
    assert!(err2.contains("error[E_FBIP]") && err2.contains("T.make"), "expected E_FBIP on T.make:\n{err2}");

    let reuse_shared = r#"use std::list::{List, Cons, Nil}

trait Bump[a] {
  @fbip(0)
  fn bump_head(x: a, xs: List[Int]) -> List[Int] {
    match xs {
      Nil => Nil,
      Cons(h, rest) => Cons(h + 1, rest),
    }
  }
}

struct S {}
impl Bump[S] {}

fn main() ! Console {
  let xs = Cons(10, Cons(20, Nil))
  let ys = (S {}).bump_head(xs)
  println(show(list::len(xs) + list::len(ys)))
}
"#;
    let f3 = t.file("reuse_shared.ker", reuse_shared);
    let o3 = ker(&["run", "--native-only", "--asan"], &f3);
    let err3 = text(&o3.stderr);
    assert_ne!(o3.status.code(), Some(0), "shared arg to @fbip(0) trait default compiled:\n{err3}");
    assert!(err3.contains("error[E_FBIP]"), "expected E_FBIP on shared call:\n{err3}");

    let reuse_unique = r#"use std::list::{List, Cons, Nil}

trait Bump[a] {
  @fbip(0)
  fn bump_head(x: a, xs: List[Int]) -> List[Int] {
    match xs {
      Nil => Nil,
      Cons(h, rest) => Cons(h + 1, rest),
    }
  }
}

struct S {}
impl Bump[S] {}

fn main() ! {Console, RuntimeStats} {
  let xs = Cons(10, Cons(20, Nil))
  let lbl = "trait_bump"
  bench_reset_stats()
  let ys = (S {}).bump_head(xs)
  bench_report_stats(lbl)
  println(show(ys))
}
"#;
    let f4 = t.file("reuse_unique.ker", reuse_unique);
    let r4 = ok(&f4, &[]);
    assert_eq!(r4.out, "Cons(11, Cons(20, Nil))\n");
    assert_eq!(cells(&r4.native, "trait_bump"), (0, 1));
}

#[test]
fn slot_updates_stay_correct_across_a_multi_resume() {
    let t = Temp::new("slot_multi");

    // 1. Smallest case (Array[Bool]) with effectful helper between ArrayGet and ArraySet.
    let bool_slot = r#"effect Flip { multi flip() -> Bool }
fn f() -> Bool ! Flip { flip() }
fn step(a: Array[Bool]) -> Int ! Flip {
  let _ = a[0]
  let b = f()
  if set_at(a, 0, b)[0] { 1 } else { 2 }
}
fn main() ! Console {
  println(show(handle step([false]) { flip() => resume(true) + resume(false) }))
}
"#;
    let r1 = ok(&t.file("bool_slot.ker", bool_slot), &[]);
    assert_eq!(r1.out, "3\n");

    // 2. Nested Array[Array[Int]] and Array[String] mutated across multi resume (0 leaks).
    let nested_slot = r#"effect Flip { multi flip() -> Int }
fn pick() -> Int ! Flip { flip() }
fn update_grid(g: Array[Array[Int]]) -> Int ! Flip {
  let row = g[0]
  let delta = pick()
  let row2 = set_at(row, 0, row[0] + delta)
  let g2 = set_at(g, 0, row2)
  g2[0][0]
}
fn update_strs(xs: Array[String]) -> String ! Flip {
  let old = xs[0]
  let tag = show(pick())
  let xs2 = set_at(xs, 0, old ++ ":" ++ tag)
  xs2[0]
}
fn main() ! Console {
  let n = handle update_grid([[10, 20]]) { flip() => resume(1) + resume(100) }
  let s = handle update_strs(["hi"]) { flip() => resume(1) ++ "|" ++ resume(2) }
  println("{n} {s}")
}
"#;
    let r2 = ok(&t.file("nested_slot.ker", nested_slot), &[]);
    assert_eq!(r2.out, "121 hi:1|hi:2\n");

    // A resume between or after the takes of a nested update: each
    // resumption writes back into its own copy of every taken array.
    let nested_take = r#"effect Flip { multi flip() -> Int }
fn pick() -> Int ! Flip { flip() }
fn inner_then_resume(g: Array[Array[Array[Int]]]) -> Int ! Flip {
  let row = g[0]
  let cell = row[1]
  let d = pick()
  let g2 = set_at(g, 0, set_at(row, 1, set_at(cell, 0, cell[0] + d)))
  g2[0][1][0] * 1000 + g2[0][0][0]
}
fn resume_then_inner(g: Array[Array[Array[Int]]]) -> Int ! Flip {
  let row = g[0]
  let d = pick()
  let cell = row[1]
  let g2 = set_at(g, 0, set_at(row, 1, set_at(cell, 0, cell[0] + d)))
  g2[0][1][0] * 1000 + g2[0][0][0]
}
fn main() ! Console {
  let a = handle inner_then_resume([[[1], [10]]]) { flip() => resume(1) + resume(100) }
  let b = handle resume_then_inner([[[2], [20]]]) { flip() => resume(1) + resume(100) }
  println("{a} {b}")
}
"#;
    let r_nested = ok(&t.file("nested_take.ker", nested_take), &[]);
    assert_eq!(r_nested.out, "121002 141004\n");

    // 3. Control: pure helper between ArrayGet and ArraySet still reuses nested array in place (0 allocs).
    let pure_ctrl = r#"fn inc(x: Int) -> Int { x + 1 }
fn bump_row(g: Array[Array[Int]]) -> Array[Array[Int]] {
  let row = g[0]
  let row2 = set_at(row, 0, inc(row[0]))
  set_at(g, 0, row2)
}
fn main() ! {Console, RuntimeStats} {
  let g = [[10, 20], [30, 40]]
  let lbl = "pure_slot"
  bench_reset_stats()
  let g2 = bump_row(g)
  bench_report_stats(lbl)
  println(show(g2[0][0]))
}
"#;
    let r3 = ok(&t.file("pure_ctrl.ker", pure_ctrl), &[]);
    assert_eq!(r3.out, "11\n");
    assert_eq!(stats(&r3.native, "pure_slot")["allocs"], 0, "pure slot_update should keep 0 allocs: {:?}", stats(&r3.native, "pure_slot"));
}

#[test]
fn chained_fbip0_calls_keep_a_unique_result() {
    let t = Temp::new("fbip_chain");

    // 1. Positive cases: chaining @fbip(0) recursive `bump`, `@fbip(0)` identity `id_l`,
    //    `@fbip(0)` tail-recursive `rev(xs, acc)`, unannotated `rev_plain` -> `@fbip(0) rev`,
    //    recursive builder `make(3)` -> `@fbip(0) rev`, and mixed-arity `Tree` `inc_tree(inc_tree(tr))`.
    let ok_src = r#"use std::list::{List, Cons, Nil}

type Tree = Leaf(Int) | Branch(Tree, Tree)

@fbip(0)
fn id_l(xs: List[Int]) -> List[Int] { xs }

@fbip(0)
fn bump(xs: List[Int]) -> List[Int] {
  match xs {
    Nil => Nil,
    Cons(h, t) => Cons(h + 1, bump(t)),
  }
}

@fbip(0)
fn rev(xs: List[Int], acc: List[Int]) -> List[Int] {
  match xs {
    Nil => acc,
    Cons(h, t) => rev(t, Cons(h, acc)),
  }
}

fn rev_plain(xs: List[Int], acc: List[Int]) -> List[Int] {
  match xs {
    Nil => acc,
    Cons(h, t) => rev_plain(t, Cons(h, acc)),
  }
}

fn make_list(n: Int) -> List[Int] {
  if n <= 0 { Nil } else { Cons(n, make_list(n - 1)) }
}

@fbip(0)
fn inc_tree(tr: Tree) -> Tree {
  match tr {
    Leaf(x) => Leaf(x + 1),
    Branch(l, r) => Branch(inc_tree(l), inc_tree(r)),
  }
}

fn main() ! {Console, RuntimeStats} {
  let a0 = Cons(1, Cons(2, Nil))
  let lbl_a = "bump_chain"
  bench_reset_stats()
  let a = bump(bump(id_l(a0)))
  bench_report_stats(lbl_a)

  let b0 = Cons(1, Cons(2, Cons(3, Nil)))
  let lbl_b = "rev_chain"
  bench_reset_stats()
  let b = rev(rev(b0, Nil), Nil)
  bench_report_stats(lbl_b)

  let c0 = Cons(10, Cons(20, Cons(30, Nil)))
  let lbl_c = "plain_to_fbip"
  bench_reset_stats()
  let c = rev(rev_plain(c0, Nil), Nil)
  bench_report_stats(lbl_c)

  let d = rev(make_list(3), Nil)

  let t0 = Branch(Leaf(1), Leaf(2))
  let lbl_t = "tree_chain"
  bench_reset_stats()
  let t1 = inc_tree(inc_tree(t0))
  bench_report_stats(lbl_t)

  println("{show(a)} | {show(b)} | {show(c)} | {show(d)} | {show(t1)}")
}
"#;
    let f = t.file("chain_ok.ker", ok_src);
    let r = ok(&f, &[]);
    assert_eq!(
        r.out,
        "Cons(3, Cons(4, Nil)) | \
         Cons(1, Cons(2, Cons(3, Nil))) | \
         Cons(10, Cons(20, Cons(30, Nil))) | \
         Cons(1, Cons(2, Cons(3, Nil))) | \
         Branch(Leaf(3), Leaf(4))\n"
    );
    assert_eq!(cells(&r.native, "bump_chain"), (0, 4));
    assert_eq!(cells(&r.native, "rev_chain"), (0, 6));
    assert_eq!(cells(&r.native, "plain_to_fbip"), (0, 6));
    assert_eq!(cells(&r.native, "tree_chain"), (0, 6));

    // 2. Soundness negative controls: shared accumulator or shared intermediate must still fail.
    let bad_cases = [
        (
            "shared_acc",
            r#"use std::list::{List, Cons, Nil}
@fbip(0)
fn bump(xs: List[Int]) -> List[Int] {
  match xs { Nil => Nil, Cons(h, t) => Cons(h + 1, bump(t)) }
}
@fbip(0)
fn rev(xs: List[Int], acc: List[Int]) -> List[Int] {
  match xs { Nil => acc, Cons(h, t) => rev(t, Cons(h, acc)) }
}
fn main() ! Console {
  let xs = Cons(1, Nil)
  let acc = Cons(9, Nil)
  let r = bump(rev(xs, acc))
  println("{show(r)} {show(acc)}")
}
"#,
        ),
        (
            "shared_intermediate",
            r#"use std::list::{List, Cons, Nil}
@fbip(0)
fn bump(xs: List[Int]) -> List[Int] {
  match xs { Nil => Nil, Cons(h, t) => Cons(h + 1, bump(t)) }
}
fn main() ! Console {
  let y = bump(Cons(1, Nil))
  let z = bump(y)
  println("{show(y)} {show(z)}")
}
"#,
        ),
    ];
    for (name, src) in bad_cases {
        let bf = t.file(&format!("{name}.ker"), src);
        let o = ker(&["run", "--native-only", "--asan"], &bf);
        let err = text(&o.stderr);
        assert_ne!(o.status.code(), Some(0), "{name}: shared chain unexpectedly compiled:\n{err}");
        assert!(err.contains("error[E_FBIP]"), "{name}: expected E_FBIP:\n{err}");
    }
}

#[test]
fn nested_array_updates_stay_in_place_across_calls_that_keep_their_effects() {
    let t = Temp::new("slot_pure_calls");
    let program = |decls: &str, step: &str, main: &str| {
        format!(
            "{decls}\nfn bump(g: Array[Array[Int]], n: Int) -> Int {{\n  if n <= 0 {{ g[0][0] }} else {{\n    let row = g[0]\n    let v = {step}\n    bump(set_at(g, 0, set_at(row, 0, v)), n - 1)\n  }}\n}}\nfn main() ! {{Console, RuntimeStats}} {{\n  {main}\n  let g = [array::range(0, 8)]\n  bench_reset_stats()\n  let ans = bump(g, 50)\n  bench_report_stats(\"loop\")\n  println(show(ans))\n}}\n"
        )
    };
    let handled = program("fn helper(x: Int) -> Int { handle { x + 1 } { throw(_) => 0 } }", "helper(row[0])", "");
    let other_eq = program(
        "struct Foo { x: Int }\nimpl Eq[Foo] { fn eq(a: Foo, b: Foo) -> Bool { handle { a.x == b.x } { throw(_) => false } } }\nfn one(b: Bool) -> Int { 1 }",
        "row[0] + one(row[0] == 0)",
        "let _ = [Foo { x: 1 }] == [Foo { x: 1 }]",
    );
    let unrelated_multi = program(
        "effect Choice { multi branch() -> Bool }\nfn helper(x: Int) -> Int { handle { x + 1 } { throw(_) => 0 } }",
        "helper(row[0])",
        "let _ = handle { branch() } { branch() => resume(true) or resume(false) }",
    );
    for (name, src) in [("handled", handled), ("other_eq", other_eq), ("unrelated_multi", unrelated_multi)] {
        let r = both(&t.file(&format!("{name}.ker"), &src), &[]);
        assert_eq!((r.code, strip_stats_lines(&r.out).trim()), (0, "50"), "{name}");
        // At most the first update copies a row.
        assert!(stats(&r.native, "loop")["allocs"] <= 1, "{name}: {:?}", stats(&r.native, "loop"));
    }
}

#[test]
fn a_dropped_continuation_without_finally_leaves_callers_as_loops() {
    let t = Temp::new("clause_end_loop");
    let src = r#"use std::list::{List, Cons, Nil}
effect Pick { ctl pick() -> Int }
effect Other { ctl oth() -> Int }
effect Esc { esc() -> Never }
fn other() -> Int { handle { oth() } { oth() => resume(1) + 1 } }
fn drop_k(k: (Int) -> Int ! {Esc, Diverge}) -> Int { 99 }
fn no_pick(x: Int) -> Int ! {Pick, Esc} { if x == -99 { esc() } else { x + 1 } }
fn wrap(x: Int) -> Int ! Esc { handle { no_pick(x) } { pick() => drop_k(fn(v) { resume(v) }) } }
@tco
fn build(n: Int) -> List[Int] ! Esc { if n <= 0 { Nil } else { Cons(wrap(n), build(n - 1)) } }
fn main() ! Console {
  println(show(other()))
  println(show(handle { list::len(build(2000)) } { esc() => -1 }))
}
"#;
    let r = both(&t.file("main.ker", src), &[]);
    assert_eq!((r.code, r.out.as_str()), (0, "2\n2000\n"));
}

#[test]
fn a_regular_recursive_type_may_hold_a_large_finite_type() {
    let t = Temp::new("wide_arg");
    let wide = r#"use std::list::{List, Cons, Nil}
struct P[a, b] { l: a, r: b }
fn dup(x: a) -> P[a, a] { P { l: x, r: x } }
type Even[x] = EZero | ESucc(x, Odd[x])
type Odd[x] = OSucc(x, Even[x])
fn main() ! Console {
  let big = dup(dup(dup(dup(dup(dup(dup(dup(dup(dup(1))))))))))
  let ev = ESucc(big, OSucc(big, EZero))
  println(show((list::len(Cons(big, Nil)), match ev { EZero => 0, ESucc(_, _) => 1 })))
}
"#;
    let r = both(&t.file("wide.ker", wide), &[]);
    assert_eq!((r.code, r.out.as_str()), (0, "(1, 1)\n"));
    // One that keeps growing is still refused.
    let nest = "type Nest[a] = Flat(a) | Deep(Nest[(a, a)])\nfn f(n: Nest[Int]) -> Int { match n { Flat(x) => x, Deep(_) => 0 } }\nfn main() ! Console { println(show(f(Flat(3)))) }\n";
    let o = ker(&["run", "--native-only"], &t.file("nest.ker", nest));
    assert!(text(&o.stderr).contains("(a nested data type); native code cannot specialize it"), "{}", text(&o.stderr));
    // So is a regular family with too many instantiations to specialize
    // (named at the first level past the bound), which the evaluator runs.
    let mut tower = String::from("type T0[a] = A0(a)\n");
    for k in 1..=24 {
        tower.push_str(&format!("type T{k}[a] = A{k}(T{}[(a, a)]) | B{k}(T{}[Array[a]])\n", k - 1, k - 1));
    }
    let mut value = format!("A0({}1{})", "[".repeat(24), "]".repeat(24));
    for k in 1..=24 {
        value = format!("B{k}({value})");
    }
    tower.push_str(&format!("fn f(t: T24[Int]) -> Int {{ match t {{ A24(_) => 0, B24(_) => 1 }} }}\nfn main() ! Console {{ println(show(f({value}))) }}\n"));
    let f = t.file("tower.ker", &tower);
    let o = ker(&["run", "--native-only"], &f);
    assert!(text(&o.stderr).contains("`T10[a]` can hold too many differently instantiated data types; native code cannot specialize it"), "{}", text(&o.stderr));
    let o = ker(&["run", "--eval"], &f);
    assert_eq!(text(&o.stdout), "1\n", "{}", text(&o.stderr));
}

#[test]
fn nonregular_recursive_adt_with_large_sibling_type_arg_is_refused_without_hanging() {
    let t = Temp::new("nonreg_large_arg");
    let run_timed = |file: &Path, secs: u64| -> Result<Output, String> {
        let mut child = Command::new(KER)
            .args(["run", "--native-only"])
            .arg(file)
            .current_dir(root())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let start = std::time::Instant::now();
        loop {
            if child.try_wait().unwrap().is_some() {
                return Ok(child.wait_with_output().unwrap());
            }
            if start.elapsed() > std::time::Duration::from_secs(secs) {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("ker run --native-only timed out after {secs}s"));
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
    };

    // 1. Trailing >1024-node type arg must not mask growth in the first arg.
    let boom = r#"struct P[a, b] { l: a, r: b }
fn dup(x: a) -> P[a, a] { P { l: x, r: x } }
type Boom[a, b] = End(a, b) | Grow(Boom[(a, a), b])

fn main() ! Console {
  let big = dup(dup(dup(dup(dup(dup(dup(dup(dup(dup(1))))))))))
  let x: Boom[Int, _] = End(42, big)
  println(show(match x { End(n, _) => n, Grow(_) => 0 }))
}
"#;
    let f_boom = t.file("boom.ker", boom);
    let o1 = run_timed(&f_boom, 5).expect("Boom[Int, big] must be refused cleanly, not hang");
    assert_ne!(o1.status.code(), Some(0), "Boom[Int, big] must be rejected natively");
    assert!(
        text(&o1.stderr).contains("(a nested data type); native code cannot specialize it"),
        "expected E_NATIVE_UNSUPPORTED:\n{}",
        text(&o1.stderr)
    );

    // 2. Two >1024-node type args where the first still grows must also be refused cleanly.
    let boom2 = r#"struct P[a, b] { l: a, r: b }
fn dup(x: a) -> P[a, a] { P { l: x, r: x } }
type Boom[a, b] = End(a, b) | Grow(Boom[(a, a), b])

fn main() ! Console {
  let big = dup(dup(dup(dup(dup(dup(dup(dup(dup(dup(1))))))))))
  let x: Boom[_, _] = End(big, big)
  println(show(match x { End(_, _) => 42, Grow(_) => 0 }))
}
"#;
    let f_boom2 = t.file("boom2.ker", boom2);
    let o2 = run_timed(&f_boom2, 5).expect("Boom[big, big] must be refused cleanly, not hang");
    assert_ne!(o2.status.code(), Some(0), "Boom[big, big] must be rejected natively");
    assert!(
        text(&o2.stderr).contains("(a nested data type); native code cannot specialize it"),
        "expected E_NATIVE_UNSUPPORTED:\n{}",
        text(&o2.stderr)
    );

    // 3. Regular finite permutation with a >1024-node arg still compiles and runs natively.
    let swap = r#"struct P[a, b] { l: a, r: b }
fn dup(x: a) -> P[a, a] { P { l: x, r: x } }
type Swap[a, b] = Done(a, b) | Flip(Swap[b, a])

fn main() ! Console {
  let big = dup(dup(dup(dup(dup(dup(dup(dup(dup(dup(1))))))))))
  let x: Swap[_, Int] = Flip(Done(7, big))
  println(show(match x { Done(_, n) => n, Flip(Done(n, _)) => n, Flip(Flip(_)) => 0 }))
}
"#;
    let r3 = both(&t.file("swap.ker", swap), &[]);
    assert_eq!((r3.code, r3.out.as_str()), (0, "7\n"));
}

#[test]
fn fbip_on_trait_method_is_enforced_on_impls_and_overrides() {
    let t = Temp::new("fbip_trait_impl");

    // 1. Overriding a trait method with `@fbip(0)` default must still enforce `@fbip(0)`.
    let override_alloc = r#"type L = Nil | Cons(Int, L)

trait Make[a] {
  @fbip(0)
  fn make(x: a) -> L { Nil }
}

impl Make[Int] {
  fn make(x: Int) -> L { Cons(x, Cons(x, Nil)) }
}

fn main() ! Console {
  match make(1) { Cons(v, _) => println(show(v)), Nil => println("0") }
}
"#;
    let o1 = ker(&["run", "--native-only", "--asan"], &t.file("override_alloc.ker", override_alloc));
    let err1 = text(&o1.stderr);
    assert_ne!(o1.status.code(), Some(0), "allocating impl override of @fbip(0) trait method compiled:\n{err1}");
    assert!(err1.contains("error[E_FBIP]"), "expected E_FBIP on allocating override:\n{err1}");

    // 2. Implementing a bodyless `@fbip(0)` trait method with allocations must fail `E_FBIP`.
    let bodyless_alloc = r#"type L = Nil | Cons(Int, L)

trait Make[a] {
  @fbip(0)
  fn make(x: a) -> L
}

impl Make[Int] {
  fn make(x: Int) -> L { Cons(x, Cons(x, Nil)) }
}

fn main() ! Console {
  match make(1) { Cons(v, _) => println(show(v)), Nil => println("0") }
}
"#;
    let o2 = ker(&["run", "--native-only", "--asan"], &t.file("bodyless_alloc.ker", bodyless_alloc));
    let err2 = text(&o2.stderr);
    assert_ne!(o2.status.code(), Some(0), "allocating impl of bodyless @fbip(0) trait method compiled:\n{err2}");
    assert!(err2.contains("error[E_FBIP]"), "expected E_FBIP on allocating impl:\n{err2}");

    // 3. Valid zero-alloc in-place reuse impl of a bodyless `@fbip(0)` trait method compiles and reuses.
    let bodyless_ok = r#"use std::list::{List, Cons, Nil}

trait Bump[a] {
  @fbip(0)
  fn bump_head(x: a, xs: List[Int]) -> List[Int]
}

struct S {}
impl Bump[S] {
  fn bump_head(x: S, xs: List[Int]) -> List[Int] {
    match xs {
      Nil => Nil,
      Cons(h, rest) => Cons(h + 1, rest),
    }
  }
}

fn main() ! {Console, RuntimeStats} {
  let xs = Cons(10, Cons(20, Nil))
  let lbl = "impl_bump"
  bench_reset_stats()
  let ys = (S {}).bump_head(xs)
  bench_report_stats(lbl)
  println(show(ys))
}
"#;
    let r3 = ok(&t.file("bodyless_ok.ker", bodyless_ok), &[]);
    assert_eq!(r3.out, "Cons(11, Cons(20, Nil))\n");
    assert_eq!(cells(&r3.native, "impl_bump"), (0, 1));
}
