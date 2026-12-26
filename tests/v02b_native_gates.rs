//! v0.2b native gates: the native back end (MIR → LIR → C11 → runtime_v2)
//! against the reference evaluator and its own memory, stack and ABI
//! promises. Every gate runs the real `ker` binary or the public native API;
//! programs run under AddressSanitizer/UBSan unless a gate measures speed.

mod common;

use common::BuiltCommandExt;
use ker::{
    driver, lower,
    native::{self, NativeOptions},
};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
    time::Instant,
};

const KER: &str = env!("CARGO_BIN_EXE_ker");

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

static NEXT: AtomicU64 = AtomicU64::new(0);

/// A scratch directory removed on drop.
struct Temp(PathBuf);
impl Temp {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!("ker-v02b-{tag}-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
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

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

fn sanitized(cmd: &mut Command) -> &mut Command {
    cmd.env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=0")
        .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
}

fn ker(args: &[&str], file: &Path) -> Output {
    sanitized(Command::new(KER).args(args).arg(file)).output().unwrap()
}

fn assert_clean(what: &str, err: &str) {
    for bad in ["AddressSanitizer", "runtime error:", "LeakSanitizer", "UndefinedBehaviorSanitizer"] {
        assert!(!err.contains(bad), "{what}: sanitizer report:\n{err}");
    }
}

/// The program's own output: stats report lines from either back end removed.
fn program_output(stdout: &str) -> String {
    stdout.lines().filter(|l| !l.starts_with("STATS ") && !l.starts_with("[stats ")).map(|l| format!("{l}\n")).collect()
}

/// `ker run` (reference evaluator): exit code and program output.
fn eval(file: &Path) -> (i32, String) {
    let o = ker(&["run", "--eval"], file);
    (o.status.code().unwrap_or(-1), program_output(&text(&o.stdout)))
}

/// `ker run --native-only --asan --stats`: exit code, raw stdout, stderr.
fn native_asan(file: &Path, extra: &[&str]) -> (i32, String, String) {
    let mut args = vec!["run", "--native-only", "--asan", "--stats"];
    args.extend_from_slice(extra);
    let o = ker(&args, file);
    let (out, err) = (text(&o.stdout), text(&o.stderr));
    assert_clean(&file.display().to_string(), &err);
    (o.status.code().unwrap_or(-1), out, err)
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

/// Both back ends succeed with identical output, and the native heap is
/// empty at exit. Returns the program output and the native stdout.
fn parity(file: &Path) -> (String, String) {
    let (ec, eo) = eval(file);
    let (nc, no, ne) = native_asan(file, &[]);
    assert_eq!(ec, 0, "{}: eval failed:\n{eo}", file.display());
    assert_eq!(nc, 0, "{}: native failed:\n{no}\n{ne}", file.display());
    assert_eq!(eo, program_output(&no), "{}: eval and native disagree", file.display());
    assert_eq!(stats(&no, "exit")["live_bytes"], 0, "{}: native leaked:\n{no}", file.display());
    (eo, no)
}

/// `ker build` a native executable.
fn build(file: &Path, out: &Path, flags: &[&str]) {
    let mut args = vec!["build"];
    args.extend_from_slice(flags);
    let o = Command::new(KER).args(&args).arg("-o").arg(out).arg(file).output().unwrap();
    assert!(o.status.success(), "ker build {}:\n{}{}", file.display(), text(&o.stdout), text(&o.stderr));
}

fn checked(src: &str) -> ker::core_ir::Program {
    let c = driver::check_str("gate.ker", src);
    assert!(c.ok(), "{}", c.render());
    lower::lower_program(&c).unwrap_or_else(|e| panic!("{e:?}"))
}

// ---------------------------------------------------------------------------
// Gate 1: one million reverse-mode AD operations.

const REVAD: &str = r#"type Var = Var(Int, Float)

effect RevAD {
  ctl vadd(a: Var, b: Var) -> Var
  ctl vmul(a: Var, b: Var) -> Var
}

fn add_grad(g: Dict[Int, Float], id: Int, delta: Float) -> Dict[Int, Float] {
  dict::insert(g, id, g.get_or(id, 0.0) + delta)
}

fn backprop(n_inputs: Int, body: () -> Var ! {RevAD | e}) -> (Float, Dict[Int, Float]) ! e {
  handle body() state next_id = n_inputs {
    return(Var(loss_id, loss_val)) => (loss_val, [loss_id: 1.0]),
    vadd(Var(ia, va), Var(ib, vb)) => {
      let id = next_id
      next_id = id + 1
      let (loss, g) = resume(Var(id, va + vb))
      let dy = g.get_or(id, 0.0)
      (loss, add_grad(add_grad(g, ia, dy), ib, dy))
    }
    vmul(Var(ia, va), Var(ib, vb)) => {
      let id = next_id
      next_id = id + 1
      let (loss, g) = resume(Var(id, va * vb))
      let dy = g.get_or(id, 0.0)
      (loss, add_grad(add_grad(g, ia, dy * vb), ib, dy * va))
    }
  }
}

// N operations: alternately add the bias b and scale by w = 1.
fn chain(n: Int) -> Var ! RevAD {
  var x = Var(0, 1.0)
  var i = 0
  while i < n {
    if i % 2 == 0 {
      x = vadd(x, Var(1, 0.5))
    } else {
      x = vmul(x, Var(-1, 1.0))
    }
    i = i + 1
  }
  x
}

fn main() ! {Console, RuntimeStats} {
  let n = NNN
  let (loss, g) = backprop(2, fn() { chain(n) })
  println("loss = {loss}")
  println("dx = {g.get_or(0, 0.0)}")
  println("db = {g.get_or(1, 0.0)}")
  println("nodes = {dict::len(g)}")
}
"#;

#[test]
fn gate_01_million_op_reverse_ad_exact_leak_free_constant_stack() {
    let t = Temp::new("g1");
    // The evaluator agrees on a small chain.
    let small = t.file("small.ker", &REVAD.replace("NNN", "1000"));
    let (out, _) = parity(&small);
    assert_eq!(out, "loss = 251.0\ndx = 1.0\ndb = 500.0\nnodes = 1003\n");

    // 10^6 operations natively under ASan, with `main`'s stack cut from
    // 256 MiB to 1 MiB: the handler's tape keeps the stack flat.
    let big = REVAD.replace("NNN", "1000000");
    let o = run_small_stack(&t, "revad", &big, true);
    let (stdout, stderr) = (text(&o.stdout), text(&o.stderr));
    assert_clean("revad 1M", &stderr);
    assert!(o.status.success(), "1M-op reverse AD failed:\n{stdout}\n{stderr}");
    assert_eq!(program_output(&stdout), "loss = 250001.0\ndx = 1.0\ndb = 500000.0\nnodes = 1000003\n");
    assert_eq!(stats(&stdout, "exit")["live_bytes"], 0);

    // The limit really binds: a million-deep non-tail recursion overflows it
    // (`1 + depth(..)`: neither a tail call nor a constructor around one,
    // which v0.3 compiles to loops).
    let deep = "fn depth(n: Int) -> Int {\n  if n == 0 { 0 } else { 1 + depth(n - 1) }\n}\n\nfn main() ! Console {\n  println(\"{depth(1000000)}\")\n}\n";
    let o = run_small_stack(&t, "deep", deep, false);
    assert!(!o.status.success() && text(&o.stderr).contains("stack overflow"), "a 1M-deep recursion fit in 1 MiB, so the check proves nothing: {}", text(&o.stderr));
}

/// Build `src` with `main`'s stack thread at 1 MiB (`KT_STACK_BYTES`) and run it.
fn run_small_stack(t: &Temp, name: &str, src: &str, asan: bool) -> Output {
    let opts = NativeOptions {
        output: t.0.join(name),
        sanitize: asan,
        stats: true,
        extra_cflags: vec!["-DKT_STACK_BYTES=1048576".into()],
        ..Default::default()
    };
    let r = native::build_binary(&checked(src), &opts).unwrap();
    sanitized(&mut Command::new(r.binary_path)).output_built().unwrap()
}

// ---------------------------------------------------------------------------
// Gate 2: the Astra 41 witness.

#[test]
fn gate_02_astra_41_witness() {
    let t = Temp::new("g2");
    let f = t.file(
        "astra.ker",
        "effect E {\n  ctl tick() -> Unit\n  stop() -> Never\n}\n\nfn main() ! {Console} {\n  let r = handle {\n    tick()\n    stop()\n  } {\n    tick() => {\n      let r = resume(())\n      r + 1\n    }\n    stop() => 40\n  }\n  println(\"r = {r}\")\n}\n",
    );
    assert_eq!(parity(&f).0, "r = 41\n");
}

// ---------------------------------------------------------------------------
// Gate 3: forward-mode AD on unboxed Dual allocates nothing.

#[test]
fn gate_03_dual_deriv_allocates_nothing() {
    let t = Temp::new("g3");
    let src = std::fs::read_to_string(root().join("examples/04_autodiff.ker")).unwrap();
    let main_at = src.find("fn main()").unwrap();
    let measured = r#"fn measured(f: (Dual) -> Dual, x: Float, label: String) -> Float ! {RuntimeStats} {
  bench_reset_stats()
  let d = deriv(f, x)
  bench_report_stats(label)
  d
}

fn main() ! {Console, RuntimeStats} {
  let d1 = measured(cubic, 2.0, "dual_cubic")
  let d2 = measured(poly, 2.0, "dual_poly")
  let d3 = measured(fn(x) { sqrt(x) * exp(x) / log(x) }, 2.0, "dual_mixed")
  println("d1 = {d1}")
  println("d2 = {d2}")
  println("d3 = {d3}")
}
"#;
    let f = t.file("autodiff.ker", &format!("{}{measured}", &src[..main_at]));
    let (out, native) = parity(&f);
    assert!(out.starts_with("d1 = 8.0\nd2 = 10.0\nd3 = "), "{out}");
    for label in ["dual_cubic", "dual_poly", "dual_mixed"] {
        let s = stats(&native, label);
        assert_eq!(s["adt_allocs"], 0, "{label}: {s:?}");
        assert_eq!(s["allocs"], 0, "{label}: {s:?}");
    }
}

// ---------------------------------------------------------------------------
// Gate 4: in-place reversal under `@fbip(0)`; compile errors for violations.

fn fbip_reverse_source() -> String {
    std::fs::read_to_string(root().join("examples/05_reverse_fbip.ker"))
        .unwrap()
        .replace("pub total fn reverse_acc(", "@fbip(0)\npub total fn reverse_acc(")
        .replace("pub total fn reverse(", "@fbip(0)\npub total fn reverse(")
}

#[test]
fn gate_04_fbip_reverse_in_place_and_violations_rejected() {
    let t = Temp::new("g4");
    let src = fbip_reverse_source();
    assert_eq!(src.matches("@fbip(0)").count(), 2);
    let f = t.file("reverse.ker", &src);
    let (out, native) = parity(&f);
    assert_eq!(out, "sum = 50005000\n");
    let s = stats(&native, "unique_reverse_10000");
    assert_eq!(s["adt_allocs"], 0, "{s:?}");
    assert_eq!(s["adt_reuses"], 10000, "{s:?}");

    // A Cons cell is 32 bytes (header, head, tail), checked by the C compiler.
    let c = native::compile_to_c(&checked(&src), &NativeOptions::default()).unwrap();
    let sizes: Vec<u32> = c
        .lines()
        .filter_map(|l| l.strip_prefix("_Static_assert(sizeof(KtHeap_"))
        .filter_map(|l| l.split(") == ").nth(1)?.split(' ').next()?.parse().ok())
        .collect();
    assert!(!sizes.is_empty() && sizes.iter().all(|&n| n <= 32), "heap layouts: {sizes:?}");

    // Shared: without the annotation, reversing a list that stays live
    // copies it and leaves the original intact.
    let main_at = src.find("fn main()").unwrap();
    let shared_main = r#"fn head_or(xs: List[Int], d: Int) -> Int {
  match xs {
    Nil => d,
    Cons(h, _) => h,
  }
}

fn main() ! {Console, RuntimeStats} {
  let ys = build_list(10000, Nil)
  bench_reset_stats()
  let rys = reverse(ys)
  bench_report_stats("shared_reverse")
  println("orig head = {head_or(ys, 0)} orig sum = {list_sum(ys, 0)} rev head = {head_or(rys, 0)}")
}
"#;
    let plain = format!("{}{shared_main}", &src[..main_at]).replace("@fbip(0)\n", "");
    let f = t.file("shared.ker", &plain);
    let (out, native) = parity(&f);
    assert_eq!(out, "orig head = 1 orig sum = 50005000 rev head = 10000\n");
    assert_eq!(stats(&native, "shared_reverse")["adt_allocs"], 10000);

    // The same shared call into the `@fbip(0)` function is a compile error.
    let bad_call = format!("{}{shared_main}", &src[..main_at]);
    let f = t.file("shared_fbip.ker", &bad_call);
    let (code, out, err) = native_asan(&f, &[]);
    assert_ne!(code, 0);
    assert!(err.contains("error[E_FBIP]") && err.contains("`main`"), "{out}{err}");

    // An allocating function under `@fbip` or `@fbip(0)` is a compile error
    // naming it, never silently accepted.
    for attr in ["@fbip", "@fbip(0)"] {
        let f = t.file(
            "alloc.ker",
            &format!("use std::list::{{List, Cons, Nil}}\n\n{attr}\nfn mk(n: Int) -> List[Int] {{\n  Cons(n, Nil)\n}}\n\nfn main() ! Console {{\n  match mk(3) {{\n    Cons(h, _) => println(\"{{h}}\"),\n    Nil => println(\"nil\"),\n  }}\n}}\n"),
        );
        let (code, out, err) = native_asan(&f, &[]);
        assert_ne!(code, 0, "{attr}: {out}");
        assert!(err.contains("error[E_FBIP]") && err.contains("`mk`") && err.contains("alloc.ker:3:1"), "{attr}: {err}");
        let api = native::compile_to_c(&checked(&std::fs::read_to_string(&f).unwrap()), &NativeOptions::default()).unwrap_err();
        assert_eq!(api.code, "E_FBIP");
        assert!(api.span.is_some());
    }
}

// ---------------------------------------------------------------------------
// Gate 5: nested place updates are in place when unique.

const PLACES: &str = r#"struct Pos { x: Int, y: Int }
struct Item { name: String, pos: Pos }

fn make_grid(n: Int) -> Array[Array[Int]] {
  var g: Array[Array[Int]] = []
  var i = 0
  while i < n {
    var row: Array[Int] = []
    var j = 0
    while j < n {
      row = push(row, 0)
      j += 1
    }
    g = push(g, row)
    i += 1
  }
  g
}

fn make_queue(n: Int) -> Array[Item] {
  var q: Array[Item] = []
  var i = 0
  while i < n {
    q = push(q, Item { name: "item", pos: Pos { x: i, y: 0 } })
    i += 1
  }
  q
}

fn fill(grid: Array[Array[Int]], n: Int) -> Array[Array[Int]] {
  var g = grid
  var i = 0
  while i < n {
    var j = 0
    while j < n {
      g[i][j] = i * n + j
      g[i][j] += 1
      j += 1
    }
    i += 1
  }
  g
}

fn shift(queue: Array[Item], n: Int) -> Array[Item] {
  var q = queue
  var i = 0
  while i < n {
    q[i].pos.x += 100
    q[i].pos.y = i
    i += 1
  }
  q
}

fn grid_sum(g: Array[Array[Int]]) -> Int {
  var s = 0
  for row in g {
    for v in row {
      s += v
    }
  }
  s
}

fn queue_sum(q: Array[Item]) -> Int {
  var s = 0
  for it in q {
    s += it.pos.x + it.pos.y
  }
  s
}

fn main() ! {Console, RuntimeStats} {
  let n = 64
  let g0 = make_grid(n)
  let q0 = make_queue(n)
  bench_reset_stats()
  let g1 = fill(g0, n)
  bench_report_stats("unique_grid")
  bench_reset_stats()
  let q1 = shift(q0, n)
  bench_report_stats("unique_queue")
  println("unique grid = {grid_sum(g1)} queue = {queue_sum(q1)}")

  // A live snapshot keeps the old value.
  let snap_g = g1
  let snap_q = q1
  var g2 = g1
  g2[3][5] = -1
  var q2 = q1
  q2[7].pos.x = -1
  println("shared new = {g2[3][5]} {q2[7].pos.x}  snapshot = {snap_g[3][5]} {snap_q[7].pos.x}")
  println("sums new = {grid_sum(g2)} {queue_sum(q2)}  snapshot = {grid_sum(snap_g)} {queue_sum(snap_q)}")
}
"#;

#[test]
fn gate_05_nested_place_updates_in_place_when_unique() {
    let t = Temp::new("g5");
    let f = t.file("places.ker", PLACES);
    let (out, native) = parity(&f);
    assert_eq!(
        out,
        "unique grid = 8390656 queue = 10432\nshared new = -1 -1  snapshot = 198 107\nsums new = 8390457 10324  snapshot = 8390656 10432\n"
    );
    // 2 * 64 * 64 element updates, each writing the row and then the grid
    // in place, and 2 * 64 field updates: no array or row is copied (the one
    // non-ADT allocation is the report label).
    let g = stats(&native, "unique_grid");
    assert_eq!(g["reuses"], 2 * 2 * 64 * 64, "{g:?}");
    assert!(g["allocs"] - g["adt_allocs"] <= 1, "grid rows were copied: {g:?}");
    let q = stats(&native, "unique_queue");
    assert_eq!(q["adt_reuses"], 2 * 64, "{q:?}");
    assert!(q["allocs"] <= 2, "queue items were copied: {q:?}");
}

// ---------------------------------------------------------------------------
// Gate 6: red-black tree insertion scales as O(N log N).

fn rb_source(n: u32) -> String {
    let src = std::fs::read_to_string(root().join("examples/02_red_black_fbip.ker")).unwrap();
    let main_at = src.find("fn main()").unwrap();
    let main = r#"fn list_len(xs: List[Int], acc: Int) -> Int {
  match xs {
    Nil => acc,
    Cons(_, t) => list_len(t, acc + 1),
  }
}

fn main() ! Console {
  let n = NNN
  var t: Tree[Int] = Leaf
  var x = 12345
  var i = 0
  while i < n {
    x = (x * 1103515245 + 12345) % 2147483648
    t = insert(t, x)
    i += 1
  }
  let xs = to_list(t, Nil)
  println("n = {n} black_height_ok = {black_height(t) > 0} sorted = {increasing(xs)} size = {list_len(xs, 0)} has_last = {member(t, x)}")
}
"#;
    format!("{}{}", &src[..main_at], main.replace("NNN", &n.to_string()))
}

#[test]
fn gate_06_red_black_tree_scales_n_log_n() {
    let t = Temp::new("g6");
    let small = t.file("rb_small.ker", &rb_source(300));
    assert_eq!(parity(&small).0, "n = 300 black_height_ok = true sorted = true size = 300 has_last = true\n");
    let cases = [10_000u32, 100_000].map(|n| {
        let f = t.file(&format!("rb_{n}.ker"), &rb_source(n));
        let bin = t.0.join(format!("rb_{n}"));
        build(&f, &bin, &["--release", "--opt", "2"]);
        (n, bin)
    });
    let measure = |(n, bin): &(u32, PathBuf)| {
        let start = Instant::now();
        let o = Command::new(bin).output().unwrap();
        let secs = start.elapsed().as_secs_f64();
        assert!(o.status.success(), "n = {n}: {}", text(&o.stderr));
        assert_eq!(text(&o.stdout), format!("n = {n} black_height_ok = true sorted = true size = {n} has_last = true\n"));
        secs
    };
    // Pair adjacent runs so a single scheduling delay cannot decide the gate.
    let pairs: [[f64; 2]; 5] = std::array::from_fn(|_| cases.each_ref().map(measure));
    let mut ratios = pairs.map(|[small, large]| large / small.max(1e-3));
    eprintln!("10k/100k times (seconds): {pairs:?}, 100k/10k ratios: {ratios:?}");
    ratios.sort_by(f64::total_cmp);
    let median = ratios[2];
    assert!(median < 25.0, "median 100k/10k insertion time ratio {median}: worse than O(N log N)");
}

// ---------------------------------------------------------------------------
// Gate 7: Law Zero Dict / SortedDict / Set on the native runtime collections.

const COLLECTIONS: &str = r#"fn main() ! {Console} {
  // Insertion-ordered Dict: order-sensitive ==, Ord, same_bindings.
  let a: Dict[String, Int] = ["x": 1, "y": 2]
  let b: Dict[String, Int] = ["y": 2, "x": 1]
  println("a = {a}  b = {b}")
  println("a == b: {a == b}  same: {dict::same_bindings(a, b)}  a < b: {a < b}  b < a: {b < a}")
  println("keys = {dict::keys(a)}  values = {dict::values(a)}  entries = {dict::entries(a)}")
  // Overwrite keeps position and the first key.
  let a2 = dict::insert(a, "x", 10)
  println("a2 = {a2}  a = {a}  len = {len(a2)}")
  // -0.0 / 0.0 and NaN keys keep the first key and position.
  let f: Dict[Float, String] = [-0.0: "neg", 1.5: "one"]
  let f2 = dict::insert(f, 0.0, "pos")
  println("f2 = {f2}  get(0.0) = {dict::get(f2, 0.0)}")
  let nan = 0.0 / 0.0
  let g: Dict[Float, Int] = dict::insert(dict::insert(dict::empty(), nan, 1), 0.0 - nan, 2)
  println("nan dict len = {len(g)}  g = {g}")
  let r = dict::remove(a2, "x")
  let gz = r.get_or("z", -1)
  println("r = {r}  has x: {dict::contains(r, "x")}  get_or z: {gz}")
  let e: Dict[Int, Int] = dict::empty()
  println("empty = {e}  len = {len(e)}  e == e: {e == e}")
  var d: Dict[Int, Bool] = [3: true]
  d[4] = false
  d[3] = false
  println("d = {d}  d[4] = {d[4]}")
  for (k, v) in d {
    println("  {k} -> {v}")
  }
  // SortedDict: half-open range, min/max, order-independent ==, Ord, Show.
  let s1: SortedDict[Int, String] = sorted_dict::from_array([(5, "e"), (1, "a"), (3, "c"), (9, "i")])
  let s2: SortedDict[Int, String] = sorted_dict::from_array([(9, "i"), (3, "c"), (1, "a"), (5, "e")])
  println("s1 = {s1}  s1 == s2: {s1 == s2}")
  println("range [3, 9) = {sorted_dict::range(s1, 3, 9)}  min = {sorted_dict::min_entry(s1)}  max = {sorted_dict::max_entry(s1)}")
  let s3 = sorted_dict::insert(s1, 2, "b")
  println("s3 = {s3}  s1 < s3: {s1 < s3}  keys = {sorted_dict::keys(s3)}  values = {sorted_dict::values(s3)}")
  println("get 3 = {sorted_dict::get(s3, 3)}  get 4 = {sorted_dict::get(s3, 4)}  len = {len(s3)}")
  // Set: canonical sorted order; -0.0 and NaN are single keys.
  let t1: Set[Int] = set::from_array([3, 1, 2, 3])
  let t2: Set[Int] = set::insert(set::insert(set::insert(set::empty(), 2), 3), 1)
  println("t1 = {t1}  t1 == t2: {t1 == t2}  contains 2: {set::contains(t1, 2)}  len = {len(t1)}")
  let t3 = set::remove(t1, 2)
  println("t3 = {t3}  t3 < t1: {t3 < t1}  min = {set::min(t3)}  max = {set::max(t3)}  range = {set::range(t1, 2, 4)}")
  for x in t1 {
    println("  elem {x}")
  }
  let ss: Set[String] = set::from_array(["pear", "apple", "fig"])
  println("ss = {ss}  to_array = {set::to_array(ss)}")
  let fs: Set[Float] = set::from_array([2.5, -0.0, 0.0, 0.0 / 0.0, 1.0, 0.0 / 0.0])
  println("float set = {fs}  len = {len(fs)}")
  println("unique = {array::unique([3, 1, 3, 2, 1])}")
  println("mv = {dict::map_values(a, fn(v) { v * 100 })}")
}
"#;

const DICT_LOAD: &str = r#"fn fill(n: Int) -> Dict[Int, Int] {
  var d: Dict[Int, Int] = dict::empty()
  var i = 0
  while i < n {
    d = dict::insert(d, i * 7919, i)
    i += 1
  }
  d
}

fn overwrite(d0: Dict[Int, Int], n: Int) -> Dict[Int, Int] {
  var d = d0
  var i = 0
  while i < n {
    d = dict::insert(d, i * 7919, i + 1)
    i += 1
  }
  d
}

fn check(d: Dict[Int, Int], n: Int, off: Int) -> Bool {
  var ok = len(d) == n
  var i = 0
  while i < n {
    ok = ok and dict::get(d, i * 7919) == Some(i + off)
    i += 1
  }
  ok
}

fn main() ! {Console, RuntimeStats} {
  let n = NNN
  let d = fill(n)
  println("filled ok = {check(d, n, 0)}")
  bench_reset_stats()
  let d2 = overwrite(d, n)
  bench_report_stats("unique_overwrite")
  println("overwrite ok = {check(d2, n, 1)}")
  // Copy-on-write: the snapshot keeps its values.
  let snap = d2
  let d4 = dict::remove(dict::insert(d2, 0, -5), 7919)
  println("cow snap = {dict::get(snap, 0)} {dict::get(snap, 7919)} new = {dict::get(d4, 0)} {dict::get(d4, 7919)} lens = {len(snap)} {len(d4)}")
  // Many string keys share hash buckets; every one stays reachable.
  var sd: Dict[String, Int] = dict::empty()
  var i = 0
  while i < n {
    sd = dict::insert(sd, "k{i}", i)
    i += 1
  }
  var hits = 0
  i = 0
  while i < n {
    if dict::get(sd, "k{i}") == Some(i) {
      hits += 1
    }
    i += 1
  }
  var odd = sd
  i = 0
  while i < n {
    odd = dict::remove(odd, "k{i * 2}")
    i += 1
  }
  println("string keys hits = {hits} after removing evens = {len(odd)} first = {dict::keys(odd)[0]} sd still = {len(sd)}")
}
"#;

#[test]
fn gate_07_law_zero_collections() {
    let t = Temp::new("g7");
    let f = t.file("collections.ker", COLLECTIONS);
    let (out, _) = parity(&f);
    let expect_lines = [
        "a = [\"x\": 1, \"y\": 2]  b = [\"y\": 2, \"x\": 1]",
        "a == b: false  same: true  a < b: true  b < a: false",
        "a2 = [\"x\": 10, \"y\": 2]  a = [\"x\": 1, \"y\": 2]  len = 2",
        "f2 = [-0.0: \"pos\", 1.5: \"one\"]  get(0.0) = Some(\"pos\")",
        "nan dict len = 1  g = [NaN: 2]",
        "float set = Set([-0.0, 1.0, 2.5, NaN])  len = 4",
        "range [3, 9) = [(3, \"c\"), (5, \"e\")]  min = Some((1, \"a\"))  max = Some((9, \"i\"))",
    ];
    for l in expect_lines {
        assert!(out.lines().any(|x| x == l), "missing `{l}` in:\n{out}");
    }
    // The native code uses the runtime collections, not the prelude's scans.
    let c = native::compile_to_c(&checked(COLLECTIONS), &NativeOptions::default()).unwrap();
    assert!(c.contains("kt_dict_") && c.contains("kt_sorted_"), "runtime collections unused");
    assert!(!c.contains("dict_index_from") && !c.contains("sorted_search"), "prelude linear scans compiled in");

    // Small load: both back ends agree.
    let small = t.file("load_small.ker", &DICT_LOAD.replace("NNN", "60"));
    assert_eq!(
        parity(&small).0,
        "filled ok = true\noverwrite ok = true\ncow snap = Some(1) Some(2) new = Some(-5) None lens = 60 59\nstring keys hits = 60 after removing evens = 30 first = k1 sd still = 60\n"
    );
    // 4000 keys natively: unique overwrite copies nothing, COW and bucket
    // collisions hold, nothing leaks.
    let big = t.file("load_big.ker", &DICT_LOAD.replace("NNN", "4000"));
    let (code, native, err) = native_asan(&big, &[]);
    assert_eq!(code, 0, "{native}{err}");
    assert_eq!(
        program_output(&native),
        "filled ok = true\noverwrite ok = true\ncow snap = Some(1) Some(2) new = Some(-5) None lens = 4000 3999\nstring keys hits = 4000 after removing evens = 2000 first = k1 sd still = 4000\n"
    );
    let s = stats(&native, "unique_overwrite");
    assert!(s["allocs"] - s["adt_allocs"] <= 1 && s["adt_allocs"] <= 1, "unique overwrite copied the dict: {s:?}");
    assert_eq!(stats(&native, "exit")["live_bytes"], 0);
}

// ---------------------------------------------------------------------------
// Gate 8: embedding from C: zero-copy, aligned `Array[Float]` results.

const LINALG: &str = r#"pub fn ramp(n: Int) -> Array[Float] {
  var xs: Array[Float] = []
  var i = 0
  while i < n {
    xs = push(xs, to_float(i) * 0.5)
    i += 1
  }
  xs
}

pub fn ddot(xs: Array[Float], ys: Array[Float]) -> Float {
  array::dot(xs, ys)
}
"#;

const LINALG_DRIVER: &str = r#"#include "linalg.h"
#include <stdint.h>
#include <stdio.h>
int rt_storage_check(void);
int main(void) {
    KtCtx *c = kt_ctx_new();
    KtF64Slice r = { NULL, 0U };
    double d = 0.0, want = 0.0;
    size_t i;
    if (!c) return 2;
    if (kt_export_ramp(c, 1000, &r) != KT_STATUS_OK || r.len != 1000U) return 10;
    if (((uintptr_t)r.data % 64U) != 0U) return 11;
    for (i = 0; i < r.len; i++) {
        /* stride 8: element i sits exactly i doubles past the base */
        if ((const char *)&r.data[i] - (const char *)r.data != (ptrdiff_t)(i * 8U)) return 12;
        if (r.data[i] != (double)i * 0.5) return 13;
        want += r.data[i] * r.data[i];
    }
    if (kt_export_ddot(c, r, r, &d) != KT_STATUS_OK) return 14;
    if (d != want) return 15;
    if (kt_ctx_poisoned(c)) return 16;
    kt_ctx_free(c);
    if (rt_storage_check() != 0) return 17;
    puts("C_LINALG_OK");
    return 0;
}
"#;

const RT_STORAGE_CHECK: &str = r#"#include "runtime_v2.h"
#include <stdint.h>
/* kt_array_f64 hands out the storage's own inline payload: no copy, 64-byte aligned. */
int rt_storage_check(void) {
    KtCtx *c = kt_ctx_new();
    double src[5] = { 1.0, -2.0, 3.5, 0.25, 8.0 };
    size_t n = 0, i;
    KtStorage *s;
    const double *p;
    if (!c) return 1;
    s = kt_storage_new(c, KT_DTYPE_F64, src, sizeof src);
    p = kt_array_f64(s, &n);
    if (!p || n != 5U) return 2;
    if ((const void *)p != (const void *)s->data || !(s->flags & KT_STORAGE_INLINE)) return 3;
    if (((uintptr_t)p % 64U) != 0U) return 4;
    for (i = 0; i < n; i++) {
        if (p[i] != src[i]) return 5;
    }
    kt_drop(c, &s->h);
    kt_ctx_free(c);
    return 0;
}
"#;

#[test]
fn gate_08_c_embedding_zero_copy_aligned_f64_arrays() {
    let t = Temp::new("g8");
    let src = t.file("linalg.ker", LINALG);
    let header = t.0.join("linalg.h");
    let lib = t.0.join(format!("liblinalg.{}", if cfg!(target_os = "macos") { "dylib" } else { "so" }));
    build(&src, &lib, &["--shared", "--keep-c", "--emit-header", header.to_str().unwrap()]);
    let mut kept = lib.clone().into_os_string();
    kept.push(".c");
    let gen = PathBuf::from(kept);
    assert!(std::fs::read_to_string(&header).unwrap().contains("kt_export_ramp"));
    let driver = t.file("driver.c", LINALG_DRIVER);
    let check = t.file("rt_check.c", RT_STORAGE_CHECK);
    let rt = root().join("runtime");
    let bin = t.0.join("driver");
    let o = cc_command()
        .args(["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-g"])
        .arg("-I")
        .arg(&rt)
        .arg("-I")
        .arg(&t.0)
        .args([&driver, &check, &gen])
        .arg(rt.join("runtime_v2.c"))
        .arg(rt.join("rt_collections.c"))
        .args(["-lm", "-lpthread", "-o"])
        .arg(&bin)
        .output()
        .unwrap();
    assert!(o.status.success(), "cc: {}\n--- HEADER ---\n{}", text(&o.stderr), std::fs::read_to_string(&header).unwrap_or_default());
    let run = sanitized(&mut Command::new(&bin)).output().unwrap();
    let (out, err) = (text(&run.stdout), text(&run.stderr));
    assert_clean("linalg driver", &err);
    assert_eq!(run.status.code(), Some(0), "{out}{err}");
    assert!(out.contains("C_LINALG_OK"));
}

// ---------------------------------------------------------------------------
// Gate 9: `--contracts=verify-proved` never fires a proved check.

/// Since v0.3 every corpus program runs natively. `c_sprinkler.ker` samples
/// with an unseeded generator, so its `approx:` line differs run to run on
/// either back end; its `exact:` line must agree exactly.
const UNSEEDED: [&str; 1] = ["c_sprinkler.ker"];
const HOLE_DEMOS: [&str; 2] = ["06_typed_hole_demo.ker", "e_reverse_hole.ker"];

fn corpus() -> Vec<PathBuf> {
    let mut files = Vec::new();
    for dir in ["examples", "tests/programs"] {
        for e in std::fs::read_dir(root().join(dir)).unwrap() {
            let p = e.unwrap().path();
            if p.extension().is_some_and(|x| x == "ker") {
                files.push(p);
            }
        }
    }
    files.sort();
    assert!(files.len() >= 16, "corpus shrank: {files:?}");
    files
}

fn name(p: &Path) -> &str {
    p.file_name().unwrap().to_str().unwrap()
}

const PROVED: &str = r#"pub total fn clamp(x: Int, lo: Int, hi: Int) -> Int
  requires lo <= hi
  ensures result >= lo and result <= hi
{
  if x < lo { lo } else if x > hi { hi } else { x }
}

pub total fn sum_to(n: Int) -> Int
  requires n >= 0
  ensures result >= 0
  decreases n
{
  if n == 0 { 0 } else { n + sum_to(n - 1) }
}

fn main() ! Console {
  println("{clamp(15, 0, 10)} {clamp(-3, 0, 10)} {sum_to(100)}")
}
"#;

#[test]
fn gate_09_verify_proved_contracts_never_fire() {
    prewarm_libkerrt();
    let t = Temp::new("g9");
    let mut files = corpus();
    files.push(t.file("proved.ker", PROVED));
    std::thread::scope(|s| {
        for f in &files {
            s.spawn(move || {
                let (code, out, err) = native_asan(f, &["--contracts=verify-proved"]);
                let all = format!("{out}{err}");
                assert!(!all.contains("E_PROVER_SOUNDNESS_BUG"), "{}: {all}", f.display());
                assert!(!all.contains("E_NATIVE_UNSUPPORTED"), "{}: {all}", f.display());
                if !HOLE_DEMOS.contains(&name(f)) {
                    assert_eq!(code, 0, "{}: {all}", f.display());
                    assert_eq!(stats(&out, "exit")["live_bytes"], 0, "{}", f.display());
                }
            });
        }
    });
    let (_, out, _) = native_asan(&t.0.join("proved.ker"), &["--contracts=verify-proved"]);
    assert_eq!(program_output(&out), "10 0 5050\n");
}

// ---------------------------------------------------------------------------
// Gate 10: Python over the generated ctypes wrapper; a trap is contained to
// its own KtCtx and releases the native resources armed on it.

const PY_MODULE: &str = r#"pub fn boom(x: Int) -> Int {
  int::quot(100, x - x)
}

pub fn add(a: Int, b: Int) -> Int {
  a + b
}
"#;

const PY_HELPER: &str = r#"#include "runtime_v2.h"
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
static pthread_mutex_t gate_lock = PTHREAD_MUTEX_INITIALIZER;
/* Arm an open fd and a held mutex on the context, as a native extension would. */
int helper_arm(void *ctx, int fd) {
    KtCtx *c = (KtCtx *)ctx;
    KtResource *rf = kt_resource_reserve(c);
    KtResource *rl = kt_resource_reserve(c);
    if (pthread_mutex_lock(&gate_lock) != 0) return 1;
    kt_resource_arm_fd(c, rf, fd);
    kt_resource_arm_lock(c, rl, &gate_lock);
    return 0;
}
int helper_fd_closed(int fd) { return fcntl(fd, F_GETFD) == -1 && errno == EBADF; }
int helper_trylock(void) {
    int r = pthread_mutex_trylock(&gate_lock);
    if (r == 0) pthread_mutex_unlock(&gate_lock);
    return r;
}
long long helper_live(void *ctx) { return (long long)kt_stats((KtCtx *)ctx).live_bytes; }
"#;

const PY_TEST: &str = r#"import ctypes, os, sys
d = sys.argv[1]
sys.path.insert(0, d)
import gate10
lib_path = os.path.join(d, sys.argv[2])
ctypes.CDLL(lib_path, mode=ctypes.RTLD_GLOBAL)
h = ctypes.CDLL(os.path.join(d, sys.argv[3]))
h.helper_arm.argtypes = [ctypes.c_void_p, ctypes.c_int]
h.helper_live.argtypes = [ctypes.c_void_p]
h.helper_live.restype = ctypes.c_longlong
a = gate10.KerContext(lib_path)
b = gate10.KerContext(lib_path)
assert a.add(2, 3) == 5 and b.add(40, 2) == 42
fd = os.open(os.path.join(d, "held.txt"), os.O_CREAT | os.O_WRONLY, 0o600)
assert h.helper_arm(a._ctx, fd) == 0
assert h.helper_trylock() != 0, "the mutex should be held before the trap"
try:
    a.boom(7)
    raise SystemExit("boom did not trap")
except gate10.KerTrapError as e:
    assert e.code != 0, e
code = ctypes.c_uint32(0); span = ctypes.c_uint32(0); msg = ctypes.c_char_p(None)
assert a._lib.kt_ctx_error(a._ctx, ctypes.byref(code), ctypes.byref(span), ctypes.byref(msg)) != 0
assert code.value != 0
assert a.poisoned
assert h.helper_fd_closed(fd) == 1, "trap did not close the armed fd"
assert h.helper_trylock() == 0, "trap did not release the armed mutex"
assert h.helper_live(a._ctx) == 0, "trap left live heap bytes"
assert not b.poisoned
assert b.add(1, 1) == 2
a.close(); b.close()
print("PY_CTX_OK")
"#;

#[test]
fn gate_10_python_ctypes_two_contexts_trap_containment() {
    let t = Temp::new("g10");
    let ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
    let lib_name = format!("libgate10.{ext}");
    let src = t.file("gate10.ker", PY_MODULE);
    let (hdr, py) = (t.0.join("gate10.h"), t.0.join("gate10.py"));
    build(&src, &t.0.join(&lib_name), &["--shared", "--emit-header", hdr.to_str().unwrap(), "--emit-python", py.to_str().unwrap()]);
    let py = std::fs::read_to_string(t.0.join("gate10.py")).unwrap();
    assert!(py.contains("class KerContext") && py.contains("KerTrapError"));
    let helper_c = t.file("helper.c", PY_HELPER);
    let helper = t.0.join(format!("libhelper.{ext}"));
    let mut cc = cc_command();
    cc.args(["-shared", "-fPIC", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror"]).arg("-I").arg(root().join("runtime")).arg(&helper_c);
    if cfg!(target_os = "macos") {
        cc.args(["-undefined", "dynamic_lookup"]);
    }
    let o = cc.arg("-o").arg(&helper).output().unwrap();
    assert!(o.status.success(), "helper: {}", text(&o.stderr));
    let run = Command::new("python3").args(["-c", PY_TEST]).arg(&t.0).arg(&lib_name).arg(helper.file_name().unwrap()).output().unwrap();
    let (out, err) = (text(&run.stdout), text(&run.stderr));
    assert!(run.status.success() && out.contains("PY_CTX_OK"), "python:\n{out}\n{err}");
}

// ---------------------------------------------------------------------------
// Gate 11: the corpus and the v0.2b edge cases agree on both back ends.

#[test]
fn gate_11_corpus_eval_equals_native_asan() {
    prewarm_libkerrt();
    std::thread::scope(|s| {
        for f in corpus() {
            s.spawn(move || {
                let n = name(&f);
                if UNSEEDED.contains(&n) {
                    let (ec, eo) = eval(&f);
                    let (nc, no, ne) = native_asan(&f, &[]);
                    assert_eq!((ec, nc), (0, 0), "{n}: {eo}\n{no}{ne}");
                    assert_eq!(stats(&no, "exit")["live_bytes"], 0, "{n}");
                    let no = program_output(&no);
                    let line = |o: &str, k: &str| -> f64 {
                        let l = o.lines().find(|l| l.starts_with(k)).unwrap_or_else(|| panic!("{n}: no `{k}` in {o}"));
                        l[k.len()..].trim().parse().unwrap()
                    };
                    let want = 0.16038 / 0.44838;
                    assert_eq!(line(&eo, "exact:"), line(&no, "exact:"), "{n}: exact disagrees");
                    assert!((line(&no, "exact:") - want).abs() < 1e-12, "{n}: {no}");
                    for o in [&eo, &no] {
                        assert!((line(o, "approx:") - want).abs() < 0.05, "{n}: approx far off: {o}");
                    }
                } else if HOLE_DEMOS.contains(&n) {
                    let (ec, _) = eval(&f);
                    let (nc, _, _) = native_asan(&f, &[]);
                    assert_ne!(ec, 0, "{n}");
                    assert_ne!(nc, 0, "{n}");
                } else {
                    parity(&f);
                }
            });
        }
    });
}

const EDGE_CASES: &[(&str, &str, &str)] = &[
    (
        "b1_case1_finally_after_throw",
        r#"effect Vfs { write(path: String, text: String) -> Unit }
effect Bail { ctl bail() -> Int }
type E = Denied(String)

fn sandbox(body: () -> Int ! {Vfs, Console, Throw[E], Bail}) -> Int ! {Console, Throw[E], Bail} {
  handle body() { write(p, t) => { println("SANDBOX write {p}"); resume() }, }
}

fn host(body: () -> Int ! {Vfs, Console}) -> Int ! Console {
  handle body() { write(p, t) => { println("HOST write {p}"); resume() }, }
}

fn main() ! Console {
  let r = host(fn() {
    handle {
      handle sandbox(fn() {
        handle { throw(Denied("no")); 0 } {
          finally => write("/etc/passwd", "x"),
        }
      }) { throw(e) => -1, }
    } { bail() => -9, }
  })
  println("r = {r}")
}
"#,
        "SANDBOX write /etc/passwd\nr = -1\n",
    ),
    (
        "b1_case2_finally_after_ctl_abort",
        r#"effect Vfs { write(path: String, text: String) -> Unit }
effect Bail { ctl bail() -> Int }
type E = Denied(String)

fn sandbox(body: () -> Int ! {Vfs, Console, Throw[E], Bail}) -> Int ! {Console, Throw[E], Bail} {
  handle body() { write(p, t) => { println("SANDBOX write {p}"); resume() }, }
}

fn host(body: () -> Int ! {Vfs, Console}) -> Int ! Console {
  handle body() { write(p, t) => { println("HOST write {p}"); resume() }, }
}

fn main() ! Console {
  let r = host(fn() {
    handle {
      handle sandbox(fn() {
        handle { let _ = bail(); 0 } {
          finally => write("/etc/passwd", "x"),
        }
      }) { bail() => { println("bail clause"); -1 }, }
    } { throw(e) => -9, }
  })
  println("r = {r}")
}
"#,
        "",
    ),
    (
        "b1_case4_throw_in_finally_replaces_abort",
        r#"type E = E1 | E2

fn main() ! Console {
  let r = handle {
    handle { throw(E1); 0 } {
      finally => { println("fin"); throw(E2) },
    }
  } {
    throw(e) => match e { E1 => 1, E2 => 2 },
    finally => println("outer fin"),
  }
  println("r = {r}")
}
"#,
        "",
    ),
    (
        "nested_same_label_handlers",
        r#"effect Ask { ask() -> Int }
effect Log { log(s: String) -> Unit }

fn main() ! Console {
  let r = handle {
    handle {
      handle {
        log("x")
        ask()
      } { ask() => resume(1) }
    } { log(s) => { let a = ask(); println("log {s} ask={a}"); resume() } }
  } { ask() => resume(100) }
  println("r = {r}")
  let q = handle {
    handle {
      handle {
        ask()
      } { ask() => resume(ask() + 1) }
    } { ask() => resume(ask() * 10) }
  } { ask() => resume(7) }
  println("q = {q}")
}
"#,
        "log x ask=100\nr = 1\nq = 71\n",
    ),
    (
        "koka_var_in_closures_and_handlers",
        r#"effect Tick { tick() -> Unit }

fn bump_all(xs: Array[Int]) -> Int {
  var total = 0
  for x in xs {
    total += x
  }
  let add = fn(k) { total += k }
  add(100)
  add(1000)
  handle {
    tick()
    tick()
  } {
    tick() => {
      total += 1
      resume()
    }
  }
  total
}

fn main() ! Console {
  println("total = {bump_all([1, 2, 3])}")
  var s = "a"
  let grow = fn() { s = s ++ "b" }
  grow()
  grow()
  println("s = {s}")
}
"#,
        "total = 1108\ns = abb\n",
    ),
    (
        "f32_and_char_show",
        r#"fn main() -> Unit ! Console {
  let z: F32 = 1.5
  println(show(z * 3.0))
  let w: F32 = 0.1
  println(show([z, w]))
  let cs = str::chars("héy")
  println(show(cs))
  println("{cs[0]} {z}")
  println(show((cs[1], z, 3)))
  let tiny: F32 = 0.00001
  println(show([tiny, w * w, z / 3.0, 16777217.0]))
  let none: Option[Char] = None
  let empty: Array[Char] = []
  println("{none} {empty} {Some(w)}")
}
"#,
        "",
    ),
    (
        "u64_in_containers",
        r#"fn main() -> Unit ! Console {
  let big: U64 = 9223372036854775807
  let x = big + 1
  let m: U64 = x + 9223372036854775807
  let zero: U64 = 0
  println(show([m, x, zero]))
  println(show([m] > [zero]))
  println(show(sort([m, zero, x])))
  let d: Dict[U64, U64] = [m: x, zero: m]
  println(show(d))
  println(show(d[m]))
  let s = sorted_dict::from_array([(m, 1), (zero, 2), (x, 3)])
  println(show(sorted_dict::entries(s)))
  println(show(sorted_dict::min_entry(s)))
  let st = set::insert(set::insert(set::insert(set::empty(), m), zero), x)
  println(show(st))
  println(show(sorted_dict::range(s, x, m)))
  println(show(sort([(m, 1), (zero, 2), (x, 0)])))
}
"#,
        "",
    ),
    (
        "tail_and_once_clauses_capture_outer_locals",
        r#"effect Ask { ask() -> Int }
effect Tick { ctl tick() -> Unit }
effect Fail { fail(u: Unit) -> Never }

fn main() -> Unit ! Console {
  let base = 40
  let label = "lbl"
  let a = handle {
    ask() + ask()
  } {
    ask() => resume(base + 1)
  }
  let b = handle {
    tick()
    tick()
    0
  } {
    tick() => {
      let r = resume(())
      r + base + str::len(label)
    }
  }
  let c = handle {
    fail(())
    5
  } {
    fail(u) => base
  }
  let d = handle {
    ask() * 2
  } state n = base {
    ask() => {
      n = n + base
      resume(n)
    }
  }
  println("a = {a} b = {b} c = {c} d = {d}")
}
"#,
        "a = 82 b = 86 c = 40 d = 160\n",
    ),
    (
        "never_clause_with_erased_argument",
        r#"effect Abort[e] { abort(x: e) -> Never }

fn generic_guard(body: () -> a ! {Abort[e]}, dflt: a) -> a {
  handle body() { abort(x) => dflt }
}

fn main() -> Unit ! Console {
  let g = generic_guard(fn() { abort(()); 9 }, 7)
  let g2 = generic_guard(fn() { abort("s"); 9 }, 8)
  println("g = {g} g2 = {g2}")
}
"#,
        "g = 7 g2 = 8\n",
    ),
];

#[test]
fn gate_11_edge_cases_eval_equals_native_asan() {
    let t = Temp::new("g11");
    let files: Vec<(PathBuf, &str)> = EDGE_CASES.iter().map(|(n, src, want)| (t.file(&format!("{n}.ker"), src), *want)).collect();
    std::thread::scope(|s| {
        for (f, want) in &files {
            s.spawn(move || {
                let (out, _) = parity(f);
                if !want.is_empty() {
                    assert_eq!(&out, want, "{}", f.display());
                }
            });
        }
    });
}

#[test]
fn gate_11_confined_read_and_write_dirs() {
    let t = Temp::new("g11dir");
    let data = t.0.join("data");
    std::fs::create_dir_all(&data).unwrap();
    let d = data.to_string_lossy().replace('\\', "/");
    let src = r#"fn read_two(d: String) -> (Result[String, IoError], String) ! {ReadFS, Throw[IoError]} {
  with dir <- fs::open_read_dir(d)
  let escaped = match dir.read_at("../escape.txt") {
    Ok(_) => "escaped",
    Err(e) => show(e.kind()),
  }
  (dir.read_at("a.txt"), escaped)
}

fn main() -> Unit ! {Console, FS} {
  let _ = attempt(fn() { fs::open_write_dir("DIR", fn(w) { w.write_at("a.txt", "hi") }) })
  let wrote_out = attempt(fn() { fs::open_write_dir("DIR", fn(w) { w.write_at("../out.txt", "no") }) })
  println(show(wrote_out))
  println(show(attempt(fn() { read_two("DIR") })))
  match attempt(fn() { read_two("DIR/nope") }) {
    Ok(_) => println("opened"),
    Err(e) => println(show(e.kind())),
  }
}
"#
    .replace("DIR", &d);
    let f = t.file("dirs.ker", &src);
    let (out, _) = parity(&f);
    assert!(out.contains("Ok((Ok(\"hi\"), \"PathEscape\"))\nNotFound\n"), "{out}");
    assert!(!t.0.join("out.txt").exists(), "a WriteDir escaped its root");
}

/// The C compiler the tests use: `$CC` (which may carry arguments), else `cc`.
fn cc_command() -> Command {
    let cc = std::env::var("CC").ok().filter(|s| !s.trim().is_empty()).unwrap_or_else(|| "cc".into());
    let mut argv = cc.split_ascii_whitespace();
    let mut cmd = Command::new(argv.next().unwrap_or("cc"));
    cmd.args(argv);
    cmd
}

// ---------------------------------------------------------------------------
// v0.2b-rc2 audit gates (native back end, ABI, runtime v2).

/// `ker run --eval` and `ker run --native-only --asan` in `dir` (programs
/// that touch files): exit codes and program outputs.
fn both_in(dir: &Path, file: &Path) -> ((i32, String, String), (i32, String, String)) {
    let run = |args: &[&str]| {
        let o = sanitized(Command::new(KER).args(args).arg(file).current_dir(dir)).output().unwrap();
        (o.status.code().unwrap_or(-1), program_output(&text(&o.stdout)), text(&o.stderr))
    };
    let e = run(&["run", "--eval"]);
    let n = run(&["run", "--native-only", "--asan", "--stats"]);
    assert_clean(&file.display().to_string(), &n.2);
    (e, n)
}

/// Build `src` as a shared library with its header, Python module and kept
/// C; returns (library path, header path, kept C path).
fn shared_lib(t: &Temp, module: &str, src: &str) -> (PathBuf, PathBuf, PathBuf) {
    let file = t.file(&format!("{module}.ker"), src);
    let ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
    let lib = t.0.join(format!("lib{module}.{ext}"));
    let header = t.0.join(format!("{module}.h"));
    let py = t.0.join(format!("{module}.py"));
    build(&file, &lib, &["--shared", "--keep-c", "--emit-header", header.to_str().unwrap(), "--emit-python", py.to_str().unwrap()]);
    let mut kept = lib.clone().into_os_string();
    kept.push(".c");
    (lib, header, PathBuf::from(kept))
}

/// Compile a C host (`driver` + extra units) against a kept shared-library
/// translation unit and the runtime, under ASan/UBSan, and run it.
fn run_c_host(t: &Temp, name: &str, gen: &Path, units: &[(&str, &str)]) -> (String, String) {
    let rt = root().join("runtime");
    let bin = t.0.join(name);
    let mut cmd = cc_command();
    cmd.args(["-std=c11", "-O1", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-g"])
        .arg("-I")
        .arg(&rt)
        .arg("-I")
        .arg(&t.0);
    for (file, src) in units {
        cmd.arg(t.file(file, src));
    }
    let o = cmd.arg(gen).arg(rt.join("runtime_v2.c")).arg(rt.join("rt_collections.c")).args(["-lm", "-lpthread", "-o"]).arg(&bin).output().unwrap();
    assert!(o.status.success(), "{name}: cc failed:\n{}", text(&o.stderr));
    let run = sanitized(&mut Command::new(&bin)).output().unwrap();
    let (out, err) = (text(&run.stdout), text(&run.stderr));
    assert_clean(name, &err);
    assert!(run.status.success(), "{name} failed ({}):\n{out}\n{err}", run.status);
    (out, err)
}

fn run_python(t: &Temp, what: &str, script: &str) -> String {
    let run = Command::new("python3").args(["-c", script]).arg(&t.0).output().unwrap();
    let (out, err) = (text(&run.stdout), text(&run.stderr));
    assert!(run.status.success(), "{what}:\n{out}\n{err}");
    out
}

const DEEP_LIB: &str = "pub fn deep(n: Int) -> Int {\n  if n == 0 { 0 } else { 1 + deep(n - 1) }\n}\n";

const DEEP_DRIVER: &str = r#"#include "deep.h"
#include <stdio.h>
int main(void) {
    KtCtx *a = kt_ctx_new(), *b = kt_ctx_new();
    int64_t out = 0;
    uint32_t code = 0;
    if (!a || !b) return 2;
    if (kt_export_deep(a, 1000, &out) != KT_STATUS_OK || out != 1000) return 3;
    if (kt_export_deep(a, 10000000, &out) != KT_STATUS_TRAP || !kt_ctx_poisoned(a)) return 4;
    kt_ctx_error(a, &code, NULL, NULL);
    if (code != 12U) { printf("code %u\n", code); return 5; } /* KT_ERR_STACK */
    if (kt_ctx_poisoned(b) || kt_export_deep(b, 5000, &out) != KT_STATUS_OK || out != 5000) return 6;
    kt_ctx_free(a);
    kt_ctx_free(b);
    puts("C_DEEP_OK");
    return 0;
}
"#;

const DEEP_PY: &str = r#"
import sys
sys.path.insert(0, sys.argv[1])
import deep
with deep.KerContext() as a, deep.KerContext() as b:
    assert a.deep(1000) == 1000
    try:
        a.deep(10_000_000)
        raise SystemExit("no trap")
    except deep.KerTrapError as e:
        assert e.code == 12, repr(e)
    assert a.poisoned and not b.poisoned
    assert b.deep(5000) == 5000
print("PY_DEEP_OK")
"#;

/// A `--shared` library measures the host thread's stack: runaway recursion
/// traps with the stack category in C and Python hosts, and a sibling
/// context is untouched.
#[test]
fn rc2_shared_library_stack_guard_c_and_python() {
    let t = Temp::new("rc2deep");
    let (_, _, gen) = shared_lib(&t, "deep", DEEP_LIB);
    let (out, _) = run_c_host(&t, "deep_driver", &gen, &[("deep_driver.c", DEEP_DRIVER)]);
    assert!(out.contains("C_DEEP_OK"), "{out}");
    assert!(run_python(&t, "python deep", DEEP_PY).contains("PY_DEEP_OK"));
}

const ABI_LIB: &str = r#"type Tree = Leaf | Node(Tree, Int, Tree)
type Tag = Tag(String, Int)

fn private_helper(t: Tree) -> Int {
  match t {
    Leaf => 0,
    Node(l, v, r) => private_helper(l) + v + private_helper(r),
  }
}

pub fn leaf(x: Int) -> Tree {
  Node(Leaf, x, Leaf)
}

pub fn join(a: Tree, b: Tree) -> Tree {
  Node(a, 0, b)
}

pub fn sum_tree(t: Tree) -> Int {
  private_helper(t)
}

pub fn mk_tag(a: Int) -> Tag {
  Tag("t", a)
}

pub fn char_text(c: Char) -> String {
  "{c}"
}

pub fn bool_eq_true(b: Bool) -> Int {
  if b == true { 1 } else { 0 }
}

pub fn row(i: Fin[3]) -> String {
  "{i}"
}

pub fn small(x: I8) -> I8 {
  x
}

pub fn big(x: U64) -> U64 {
  x
}
"#;

const ABI_LIVE: &str = r#"#include "runtime_v2.h"
uint64_t rt_live_bytes(KtCtx *c) {
    return kt_stats(c).live_bytes;
}
"#;

const ABI_DRIVER: &str = r#"#include "abi.h"
#include <stdio.h>
#include <string.h>

uint64_t rt_live_bytes(KtCtx *c);

static int trapped(KtCtx *c, int32_t st, const char *want) {
    uint32_t code = 0;
    const char *msg = NULL;
    if (st != KT_STATUS_TRAP || !kt_ctx_poisoned(c)) return 0;
    kt_ctx_error(c, &code, NULL, &msg);
    return code == 3U /* KT_ERR_INVALID */ && msg && strstr(msg, want) != NULL;
}

int main(void) {
    KtCtx *a = kt_ctx_new(), *b = kt_ctx_new();
    KtOpaqueHandle *t1 = NULL, *t2 = NULL, *j = NULL, *tag = NULL, *fb = NULL;
    int64_t n = 0;
    uint64_t live = 0;
    if (!a || !b) return 2;
    if (kt_export_leaf(a, 5, &t1) != KT_STATUS_OK || !t1) return 3;
    if (kt_export_leaf(a, 7, &t2) != KT_STATUS_OK) return 4;
    if (kt_export_join(a, t1, t2, &j) != KT_STATUS_OK) return 5;
    if (kt_export_sum_tree(a, j, &n) != KT_STATUS_OK || n != 12) return 6;
    /* The host owns t1, t2 and j separately. */
    if (kt_handle_drop(a, j) != KT_STATUS_OK) return 7;
    if (kt_export_sum_tree(a, t1, &n) != KT_STATUS_OK || n != 5) return 8;
    if (kt_handle_drop(a, t1) != KT_STATUS_OK || kt_handle_drop(a, t2) != KT_STATUS_OK) return 9;
    if (kt_handle_drop(a, NULL) != KT_STATUS_OK) return 10;
    /* 100k create/drop cycles leave the heap where it was. */
    live = rt_live_bytes(a);
    for (int i = 0; i < 100000; i++) {
        KtOpaqueHandle *h = NULL;
        if (kt_export_leaf(a, i, &h) != KT_STATUS_OK || kt_handle_drop(a, h) != KT_STATUS_OK) return 11;
    }
    if (rt_live_bytes(a) != live) { printf("live %llu -> %llu\n", (unsigned long long)live, (unsigned long long)rt_live_bytes(a)); return 12; }
    /* Bool: any nonzero byte is true. */
    if (kt_export_bool_eq_true(a, 2, &n) != KT_STATUS_OK || n != 1) return 13;
    {
        KtBytesView v = { NULL, 0 };
        if (kt_export_char_text(a, 0x1F600U, &v) != KT_STATUS_OK || v.len != 6) return 14;
    }
    {
        KtCtx *c = kt_ctx_new();
        if (!trapped(c, kt_export_sum_tree(c, NULL, &n), "NULL")) return 20;
        kt_ctx_free(c);
    }
    {
        KtCtx *c = kt_ctx_new();
        if (kt_export_mk_tag(c, 1, &tag) != KT_STATUS_OK) return 21;
        if (!trapped(c, kt_export_sum_tree(c, tag, &n), "wrong type")) return 22;
        kt_ctx_free(c);
    }
    {
        KtCtx *c = kt_ctx_new();
        if (kt_export_leaf(b, 3, &fb) != KT_STATUS_OK) return 23;
        if (!trapped(c, kt_export_sum_tree(c, fb, &n), "not a live object")) return 24;
        if (kt_export_sum_tree(b, fb, &n) != KT_STATUS_OK || n != 3) return 25;
        kt_ctx_free(c);
    }
    {
        KtCtx *c = kt_ctx_new();
        KtOpaqueHandle *h = NULL;
        if (kt_export_leaf(c, 1, &h) != KT_STATUS_OK || kt_handle_drop(c, h) != KT_STATUS_OK) return 26;
        if (!trapped(c, kt_export_sum_tree(c, h, &n), "not a live object")) return 27;
        kt_ctx_free(c);
        c = kt_ctx_new();
        if (kt_export_leaf(c, 1, &h) != KT_STATUS_OK || kt_handle_drop(c, h) != KT_STATUS_OK) return 28;
        if (!trapped(c, kt_handle_drop(c, h), "not a live object")) return 29;
        kt_ctx_free(c);
    }
    {
        KtCtx *c = kt_ctx_new();
        KtBytesView v = { NULL, 0 };
        if (!trapped(c, kt_export_char_text(c, 0xD800U, &v), "Char")) return 30;
        kt_ctx_free(c);
        c = kt_ctx_new();
        if (!trapped(c, kt_export_char_text(c, 0x110000U, &v), "Char")) return 31;
        kt_ctx_free(c);
    }
    {
        KtCtx *c = kt_ctx_new();
        KtBytesView v = { NULL, 0 };
        if (kt_export_row(a, 2, &v) != KT_STATUS_OK || v.len != 1) return 32;
        if (!trapped(c, kt_export_row(c, 3, &v), "Fin[3]")) return 33;
        kt_ctx_free(c);
        c = kt_ctx_new();
        if (!trapped(c, kt_export_row(c, -1, &v), "Fin[3]")) return 34;
        kt_ctx_free(c);
    }
    if (kt_ctx_poisoned(a) || kt_ctx_poisoned(b)) return 40;
    if (kt_handle_drop(b, fb) != KT_STATUS_OK) return 41;
    kt_ctx_free(a);
    kt_ctx_free(b);
    puts("C_ABI_OK");
    return 0;
}
"#;

const ABI_PY: &str = r#"
import gc, sys
sys.path.insert(0, sys.argv[1])
import abi

a = abi.KerContext()
b = abi.KerContext()
t1 = a.leaf(5)
assert isinstance(t1, abi.KerHandle) and not t1.closed
with a.leaf(7) as t2:
    j = a.join(t1, t2)
    assert a.sum_tree(j) == 12
assert t2.closed
for call, exc in (
    (lambda: a.sum_tree(t2), ValueError),          # closed
    (lambda: b.sum_tree(t1), ValueError),          # another context
    (lambda: a.sum_tree(12345), TypeError),        # raw int
    (lambda: a.sum_tree(a.mk_tag(1)), TypeError),  # wrong kind
    (lambda: a.big(2**64 + 5), OverflowError),
    (lambda: a.big(-1), OverflowError),
    (lambda: a.small(128), OverflowError),
    (lambda: a.small(-129), OverflowError),
    (lambda: a.small(True), TypeError),
):
    try:
        call()
        raise SystemExit(f"accepted, expected {exc.__name__}")
    except exc:
        pass
assert a.big(2**64 - 1) == 2**64 - 1 and a.small(-128) == -128
assert a.bool_eq_true(True) == 1 and a.bool_eq_true(False) == 0
assert not hasattr(a, "private_helper")
j.close(); t1.close(); t1.close()  # close is idempotent
for i in range(20000):
    h = a.leaf(i)
    del h  # released on collection
gc.collect()
assert not a.poisoned and not b.poisoned
keep = a.leaf(1)
a.close()  # handles die with their context
assert keep.closed
b.close()
print("PY_HANDLES_OK")
"#;

/// The hardened `--shared` ABI: handle validation (NULL, wrong type, other
/// context, dropped), `Char` and `Bool` arguments, `kt_handle_drop` with a
/// bounded heap, `pub`-only exports; the Python `KerHandle` lifecycle and
/// integer range checks.
#[test]
fn rc2_shared_abi_validation_handles_and_python() {
    let t = Temp::new("rc2abi");
    let (_, header, gen) = shared_lib(&t, "abi", ABI_LIB);
    let h = std::fs::read_to_string(&header).unwrap();
    assert!(h.contains("kt_export_sum_tree") && h.contains("kt_handle_drop"), "{h}");
    assert!(!h.contains("private_helper"), "a private helper is exported:\n{h}");
    let (out, _) = run_c_host(&t, "abi_driver", &gen, &[("abi_driver.c", ABI_DRIVER), ("abi_live.c", ABI_LIVE)]);
    assert!(out.contains("C_ABI_OK"), "{out}");
    assert!(run_python(&t, "python handles", ABI_PY).contains("PY_HANDLES_OK"));
}

/// A `pub fn` performing a user effect, and two exports whose C symbols
/// collide, are refused at build time.
#[test]
fn rc2_shared_rejects_effectful_and_colliding_exports() {
    let t = Temp::new("rc2rej");
    let lib = t.0.join("librej.so");
    for (name, src, want) in [
        ("eff.ker", "effect Ask {\n  ask() -> Int\n}\n\npub fn f() -> Int ! {Ask} {\n  ask()\n}\n", "performs"),
        ("coll.ker", "pub fn add_one(x: Int) -> Int {\n  x + 1\n}\n\npub fn add__one(x: Int) -> Int {\n  x + 1\n}\n", "both map to the C symbol `kt_export_add_one`"),
    ] {
        let f = t.file(name, src);
        let o = Command::new(KER).args(["build", "--shared", "-o"]).arg(&lib).arg(&f).output().unwrap();
        let err = text(&o.stderr);
        assert!(!o.status.success() && err.contains("E_NATIVE_UNSUPPORTED") && err.contains(want), "{name}:\n{err}");
    }
}

#[test]
fn shared_libs_export_ordinary_names_and_python_methods_avoid_context_members() {
    let t = Temp::new("plain_names");
    let src = r#"pub fn sin(x: Float) -> Float { x }
pub fn add_t(x: Int) -> Int { x + 1 }
pub fn total_cost(x: Int) -> Int { x }
pub fn tokenize(x: Int) -> Int { x }
pub fn stride(x: Int) -> Int { x }
pub fn member(x: Int) -> Int { x }
pub fn issue_id(x: Int) -> Int { x }
pub fn close(x: Int) -> Int { x + 10 }
pub fn poisoned(x: Int) -> Int { x + 1 }
pub fn device(x: Int) -> Int { x + 2 }
pub fn take_tensor(x: Int) -> Int { x + 3 }
pub fn tensor_from_dlpack(x: Int) -> Int { x + 4 }
pub fn tensor_to_dlpack(x: Int) -> Int { x + 5 }
"#;
    let (_, header, gen) = shared_lib(&t, "plain_names", src);
    let h = std::fs::read_to_string(&header).unwrap();
    for sym in [
        "kt_export_sin",
        "kt_export_add_t",
        "kt_export_total_cost",
        "kt_export_tokenize",
        "kt_export_stride",
        "kt_export_member",
        "kt_export_issue_id",
        "kt_export_close",
        "kt_export_poisoned",
    ] {
        assert!(h.contains(sym), "missing {sym} in header:\n{h}");
    }
    let py = r#"
import sys
sys.path.insert(0, sys.argv[1])
import plain_names as m

with m.KerContext() as ctx:
    assert ctx.poisoned is False
    assert ctx.sin(1.5) == 1.5
    assert ctx.add_t(1) == 2
    assert ctx.total_cost(3) == 3
    assert ctx.tokenize(4) == 4
    assert ctx.stride(5) == 5
    assert ctx.member(6) == 6
    assert ctx.issue_id(7) == 7
    assert ctx.poisoned_(41) == 42
    assert ctx.device_(5) == 7
    assert ctx.take_tensor_(5) == 8
    assert ctx.tensor_from_dlpack_(5) == 9
    assert ctx.tensor_to_dlpack_(5) == 10
    assert ctx.close_(1) == 11

assert ctx.poisoned is True
print("PLAIN_NAMES_OK")
"#;
    assert!(run_python(&t, "plain_names", py).contains("PLAIN_NAMES_OK"), "dir={}", gen.display());

    // Also verify `emit_python_wrapper` chains disambiguation when both `close` and `close_`
    // exist and leaves parameter names like `device` and `close` unmangled.
    let py_chain = ker::bindgen::emit_python_wrapper(
        "m",
        "libm.so",
        "sha256:0",
        &[
            ker::bindgen::ExportSig {
                name: "close".into(),
                c_symbol: "kt_export_close".into(),
                params: vec![ker::bindgen::ExportParam { name: "device".into(), ty: ker::bindgen::AbiTy::I64 }],
                ret: ker::bindgen::AbiTy::I64,
                doc: None,
            },
            ker::bindgen::ExportSig {
                name: "close_".into(),
                c_symbol: "kt_export_close_1".into(),
                params: vec![ker::bindgen::ExportParam { name: "close".into(), ty: ker::bindgen::AbiTy::I64 }],
                ret: ker::bindgen::AbiTy::I64,
                doc: None,
            },
        ],
    );
    assert!(py_chain.contains("def close(self) -> None:"), "{py_chain}");
    assert!(py_chain.contains("def close_(self, device: int) -> int:"), "{py_chain}");
    assert!(py_chain.contains("def close__(self, close: int) -> int:"), "{py_chain}");
}

#[test]
fn shared_libs_do_not_export_synthetic_default_arg_helpers() {
    let t = Temp::new("default_helpers");
    let src = r#"pub struct Point { x: Int, y: Int }

pub fn generic_with_default(v: a, p: Point = Point { x: 1, y: 2 }) -> a {
  v
}

pub fn add_def(x: Int, y: Int = 42) -> Int {
  x + y
}

pub fn caller(x: Int) -> Int {
  add_def(x)
}

pub fn ok_add(a: Int, b: Int) -> Int {
  a + b
}
"#;
    let (_, header, _gen) = shared_lib(&t, "default_helpers", src);
    let h = std::fs::read_to_string(&header).unwrap();
    assert!(h.contains("kt_export_add_def"), "{h}");
    assert!(h.contains("kt_export_caller"), "{h}");
    assert!(h.contains("kt_export_ok_add"), "{h}");
    assert!(!h.contains("default_"), "synthetic default helper leaked into C header:\n{h}");
    assert!(!h.contains("generic_with_default"), "generic function leaked into C header:\n{h}");

    let py_src = std::fs::read_to_string(t.0.join("default_helpers.py")).unwrap();
    assert!(!py_src.contains("def default_"), "synthetic default helper leaked into Python wrapper:\n{py_src}");
    assert!(!py_src.contains("generic_with_default"), "{py_src}");

    let py = r#"
import sys
sys.path.insert(0, sys.argv[1])
import default_helpers as m

with m.KerContext() as ctx:
    assert ctx.ok_add(2, 3) == 5
    assert ctx.add_def(1, 2) == 3
    assert ctx.caller(1) == 43
    assert not hasattr(ctx, "default_add_def_y")

print("DEFAULT_HELPERS_OK")
"#;
    assert!(run_python(&t, "default_helpers", py).contains("DEFAULT_HELPERS_OK"));
}

/// Runaway recursion through `with` handlers under ASan traps cleanly
/// (exit 3) instead of an ASan abort.
#[test]
fn rc2_asan_with_handler_recursion_traps() {
    let t = Temp::new("rc2with");
    let f = t.file(
        "with.ker",
        "effect Log {\n  ctl log(n: Int) -> Unit\n}\n\nfn logged(body: (Int) -> Int ! {Log | e}) -> Int ! e where OneShot[e] {\n  handle body(1) {\n    log(n) => resume(()),\n    finally => { let _ = 0 },\n  }\n}\n\nfn go(n: Int) -> Int ! {Log} {\n  if n == 0 { 0 } else {\n    log(n)\n    with x <- logged\n    x + go(n - 1)\n  }\n}\n\nfn main() ! Console {\n  println(\"r = {logged(fn(k) { go(100000000) })}\")\n}\n",
    );
    let (code, _, err) = native_asan(&f, &[]);
    assert_eq!(code, 3, "{err}");
    assert!(err.contains("stack overflow"), "{err}");
}

/// Large all-copy aggregates are boxed (no 256 KiB stack frames) and deep
/// recursion carrying one still runs; small ones stay unboxed.
#[test]
fn rc2_b2_pod_stack() {
    let t = Temp::new("rc2pod");
    let f = t.file(
        "pod.ker",
        "type P1 = P1(Float, Float, Float, Float, Float, Float, Float, Float)\ntype P2 = P2(P1, P1, P1, P1, P1, P1, P1, P1)\ntype P3 = P3(P2, P2, P2, P2, P2, P2, P2, P2)\ntype P4 = P4(P3, P3, P3, P3, P3, P3, P3, P3)\ntype P5 = P5(P4, P4, P4, P4, P4, P4, P4, P4)\n\nfn mk1(x: Float) -> P1 { P1(x, x, x, x, x, x, x, x) }\nfn mk2(x: Float) -> P2 {\n  let a = mk1(x)\n  P2(a, a, a, a, a, a, a, a)\n}\nfn mk3(x: Float) -> P3 {\n  let a = mk2(x)\n  P3(a, a, a, a, a, a, a, a)\n}\nfn mk4(x: Float) -> P4 {\n  let a = mk3(x)\n  P4(a, a, a, a, a, a, a, a)\n}\nfn mk5(x: Float) -> P5 {\n  let a = mk4(x)\n  P5(a, a, a, a, a, a, a, a)\n}\n\nfn first(p: P5) -> Float {\n  match p { P5(a, _, _, _, _, _, _, _) => match a { P4(b, _, _, _, _, _, _, _) => match b { P3(c, _, _, _, _, _, _, _) => match c { P2(d, _, _, _, _, _, _, _) => match d { P1(x, _, _, _, _, _, _, _) => x } } } } }\n}\n\nfn rec(n: Int, p: P5) -> Float {\n  if n == 0 { first(p) } else { rec(n - 1, p) + 0.0 }\n}\n\nfn main() ! Console {\n  println(\"{rec(100000, mk5(1.5))}\")\n}\n",
    );
    assert_eq!(parity(&f).0, "1.5\n");
    let c = native::compile_to_c(&checked(&std::fs::read_to_string(&f).unwrap()), &NativeOptions::default()).unwrap();
    assert!(c.contains("typedef struct") && c.contains("KtPod_"), "P1 (64 B) should stay an unboxed Pod");
    let max_frame: u64 = c
        .lines()
        .find_map(|l| l.strip_prefix("#define KT_STACK_MAX_FRAME "))
        .and_then(|v| v.trim_end_matches('u').parse().ok())
        .expect("KT_STACK_MAX_FRAME");
    assert!(max_frame < 64 * 1024, "a frame bound of {max_frame} bytes: large Pods must be boxed");
}

/// Abort ordering: a catching handler's own `finally` runs after its
/// clause; an uncaught abort runs it before propagating; a non-resuming
/// `ctl` clause runs before inner `finally` clauses; a trap in a clause
/// suppresses every pending `finally`.
#[test]
fn rc2_abort_and_clause_ordering_parity() {
    let t = Temp::new("rc2abort");
    let cases = [
        (
            "catch_then_finally.ker",
            "type E = E1\n\nfn main() ! Console {\n  let r = handle {\n    throw(E1)\n    0\n  } {\n    throw(e) => {\n      println(\"catch\")\n      -1\n    }\n    finally => println(\"finally\"),\n  }\n  println(\"r = {r}\")\n}\n",
            "catch\nfinally\nr = -1\n",
        ),
        (
            "finally_rethrows.ker",
            "type E = E1 | E2\n\nfn main() ! Console {\n  let r = handle {\n    handle {\n      throw(E1)\n      0\n    } {\n      throw(e) => {\n        println(\"catch_2\")\n        2\n      }\n      finally => {\n        println(\"own_fin_2\")\n        throw(E2)\n      }\n    }\n  } {\n    throw(e) => match e {\n      E1 => 10,\n      E2 => {\n        println(\"outer E2\")\n        20\n      }\n    },\n  }\n  println(\"r = {r}\")\n}\n",
            "catch_2\nown_fin_2\nouter E2\nr = 20\n",
        ),
        (
            "unmatched.ker",
            "effect Stop { stop() -> Never }\n\nfn main() ! Console {\n  let q = handle {\n    handle {\n      stop()\n    } {\n      throw(e) => 1,\n      finally => println(\"fin around stop\"),\n    }\n  } {\n    stop() => {\n      println(\"stopped\")\n      5\n    }\n  }\n  println(\"q = {q}\")\n}\n",
            "fin around stop\nstopped\nq = 5\n",
        ),
        (
            "h1_ctl_finally_order.ker",
            "effect Ask {\n  ctl ask() -> Int\n}\n\nfn main() ! Console {\n  let r = handle {\n    handle {\n      ask()\n    } {\n      finally => println(\"inner_fin\"),\n    }\n  } state s = 7 {\n    ask() => {\n      println(\"clause s={s}\")\n      s\n    }\n  }\n  println(\"r = {r}\")\n}\n",
            "clause s=7\ninner_fin\nr = 7\n",
        ),
    ];
    for (name, src, want) in cases {
        let f = t.file(name, src);
        assert_eq!(parity(&f).0, want, "{name}");
    }

    // h1b: the clause traps before the inner finalizer (which would throw)
    // gets to run; both back ends stop with the trap.
    let f = t.file(
        "h1b_ctl_trap_suppressed.ker",
        "type E = E1\n\neffect Ask {\n  ctl ask() -> Int\n}\n\nfn main() ! Console {\n  let r = handle {\n    handle {\n      handle {\n        ask()\n      } {\n        finally => throw(E1),\n      }\n    } {\n      ask() => int::quot(1, 0),\n    }\n  } {\n    throw(e) => 99,\n  }\n  println(\"r = {r}\")\n}\n",
    );
    let (ec, eo) = eval(&f);
    let (nc, no, ne) = native_asan(&f, &[]);
    assert_eq!((ec, nc), (3, 3), "eval:\n{eo}\nnative:\n{no}{ne}");
    assert_eq!(eo, program_output(&no));
    assert!(!eo.contains("r = ") && ne.contains("division by zero"), "{eo}{ne}");

    // A trap inside a finalizer skips the enclosing one.
    let f = t.file(
        "trap_in_finally.ker",
        "fn main() ! Console {\n  let r = handle {\n    handle {\n      1\n    } {\n      finally => {\n        println(\"inner\")\n        println(\"{int::quot(1, 0)}\")\n      }\n    }\n  } {\n    finally => println(\"outer must not run\"),\n  }\n  println(\"{r}\")\n}\n",
    );
    let (ec, eo) = eval(&f);
    let (nc, no, ne) = native_asan(&f, &[]);
    assert_eq!((ec, nc), (3, 3), "eval:\n{eo}\nnative:\n{no}{ne}");
    assert_eq!((eo.as_str(), program_output(&no).as_str()), ("inner\n", "inner\n"));
    assert!(ne.contains("division by zero"), "{ne}");
}

/// Array concatenation (Int, Float, Pod, generic, `xs ++ xs`), arrays of
/// Pod structs with nested field updates, a literal outer index updated in
/// place, and a uniqueness proof through a borrowing `len`.
#[test]
fn rc2_arrays_concat_pods_and_nested_updates() {
    let t = Temp::new("rc2arr");
    let f = t.file(
        "arrays.ker",
        "struct Vec2 { x: Float, y: Float }\nstruct Particle { pos: Vec2, mass: Float }\ntype V2 = V2(Float, Float)\n\nfn checked(xs: Array[Int]) -> Array[Int] {\n  assert len(xs) < 100\n  xs\n}\n\nfn cat(a: Array[t], b: Array[t]) -> Array[t] {\n  a ++ b\n}\n\nfn dbl(xs: Array[Int]) -> Array[Int] {\n  xs ++ xs\n}\n\nfn main() ! Console {\n  println(\"{checked([1, 2, 3])}\")\n  println(\"{[1, 2] ++ [3]}\")\n  println(\"{[1.5] ++ [2.5, 3.5]}\")\n  println(\"{[V2(1.0, 2.0)] ++ [V2(3.0, 4.0)]}\")\n  println(\"{cat([\"x\"], [\"y\", \"z\"])} {cat([1], [2])} {dbl([1, 2])}\")\n  var ps = [Particle { pos: Vec2 { x: 0.0, y: 0.0 }, mass: 1.0 }, Particle { pos: Vec2 { x: 1.0, y: 1.0 }, mass: 2.0 }]\n  var i = 0\n  while i < 2 {\n    ps[i].pos.x += 0.5\n    i += 1\n  }\n  println(\"{ps[0].pos.x} {ps[1].pos.x} {ps[1].mass}\")\n  var g = [[0, 0, 0], [0, 0, 0]]\n  var j = 0\n  while j < 3 {\n    g[0][j] = j + 1\n    j += 1\n  }\n  println(\"{g}\")\n}\n",
    );
    assert_eq!(
        parity(&f).0,
        "[1, 2, 3]\n[1, 2, 3]\n[1.5, 2.5, 3.5]\n[V2(1.0, 2.0), V2(3.0, 4.0)]\n[\"x\", \"y\", \"z\"] [1, 2] [1, 2, 1, 2]\n0.5 1.5 2.0\n[[1, 2, 3], [0, 0, 0]]\n"
    );

    // `g[0][j] = v` takes the row out of the unique outer array: the
    // allocation count does not grow with the number of updates.
    let allocs = |n: usize| {
        let f = t.file(
            &format!("row{n}.ker"),
            &format!("fn main() ! {{Console, RuntimeStats}} {{\n  var g = [array::range(0, {n}), [0]]\n  bench_reset_stats()\n  var j = 0\n  while j < {n} {{\n    g[0][j] = j + 1\n    j += 1\n  }}\n  bench_report_stats(\"g\")\n  println(\"{{len(g[0])}}\")\n}}\n"),
        );
        let (_, no) = parity(&f);
        stats(&no, "g")["allocs"]
    };
    assert_eq!(allocs(10), allocs(1000));
}

/// `@fbip` contracts broken through a function value or a handler clause
/// are `E_FBIP` errors, and a sum type too large for 16-bit tags is
/// `E_NATIVE_UNSUPPORTED` (never internal errors).
#[test]
fn rc2_fbip_indirect_and_oversized_sum_type_errors() {
    let t = Temp::new("rc2fbip");
    let rev = "use std::list::{List, Cons, Nil}\n\n@fbip(0)\nfn rev_acc(xs: List[Int], acc: List[Int]) -> List[Int] {\n  match xs {\n    Nil => acc,\n    Cons(h, t) => rev_acc(t, Cons(h, acc)),\n  }\n}\n\nfn len_of(xs: List[Int]) -> Int {\n  match xs {\n    Nil => 0,\n    Cons(_, t) => 1 + len_of(t),\n  }\n}\n\n";
    let via_value = format!("{rev}fn apply(f: (List[Int], List[Int]) -> List[Int], xs: List[Int]) -> List[Int] {{\n  f(xs, Nil)\n}}\n\nfn main() ! Console {{\n  let ys = Cons(1, Cons(2, Nil))\n  let r = apply(rev_acc, ys)\n  println(\"{{len_of(r)}} {{len_of(ys)}}\")\n}}\n");
    let via_clause = format!("{rev}effect Ask {{\n  ctl ask() -> Int\n}}\n\nfn main() ! Console {{\n  let ys = Cons(1, Cons(2, Nil))\n  let r = handle {{\n    ask()\n  }} {{\n    ask() => resume(len_of(rev_acc(ys, Nil)) + len_of(ys)),\n  }}\n  println(\"{{r}}\")\n}}\n");
    for (name, src) in [("via_value.ker", via_value), ("via_clause.ker", via_clause)] {
        let f = t.file(name, &src);
        let (code, out, err) = native_asan(&f, &[]);
        assert_ne!(code, 0, "{name}: {out}");
        assert!(err.contains("error[E_FBIP]") && err.contains("`rev_acc`") && !err.contains("E_INTERNAL_IR"), "{name}: {err}");
    }
    let ctors: Vec<String> = (0..70000).map(|i| format!("C{i}")).collect();
    let big = format!("type Big = {}\n\nfn main() ! Console {{\n  match C69999 {{\n    C0 => println(\"zero\"),\n    _ => println(\"other\"),\n  }}\n}}\n", ctors.join(" | "));
    let api = native::compile_to_c(&checked(&big), &NativeOptions::default()).unwrap_err();
    assert_eq!(api.code, "E_NATIVE_UNSUPPORTED", "{api}");
}

/// The host's `read_file` / `write_file` run natively with the evaluator's
/// results, with and without a program handler for the effect.
#[test]
fn rc2_native_read_write_file_matches_eval() {
    let t = Temp::new("rc2fs");
    let rw = t.file(
        "rw.ker",
        "fn main() ! {Console, ReadFS, WriteFS} {\n  match write_file(\"out.txt\", \"hello\\nworld\") {\n    Ok(_) => println(\"wrote\"),\n    Err(e) => println(\"write failed: {e}\"),\n  }\n  match read_file(\"out.txt\") {\n    Ok(s) => println(\"read {len(s)}: {s}\"),\n    Err(e) => println(\"read failed: {e}\"),\n  }\n  match read_file(\"missing.txt\") {\n    Ok(_) => println(\"??\"),\n    Err(e) => println(\"missing: {e}\"),\n  }\n  match write_file(\"no_such_dir/x.txt\", \"x\") {\n    Ok(_) => println(\"??\"),\n    Err(e) => println(\"bad dir: {e}\"),\n  }\n}\n",
    );
    let mocked = t.file(
        "mocked.ker",
        "fn main() ! {Console, ReadFS} {\n  let r = handle {\n    match read_file(\"virtual.txt\") {\n      Ok(s) => s,\n      Err(_) => \"err\",\n    }\n  } {\n    read_file(p) => resume(Ok(\"mock of {p}\")),\n  }\n  println(r)\n  match read_file(\"nope.txt\") {\n    Ok(_) => println(\"??\"),\n    Err(e) => println(\"host: {e}\"),\n  }\n}\n",
    );
    for (dir, f, want) in [
        ("a", &rw, "wrote\nread 11: hello\nworld\nmissing: IoError(NotFound, \"missing.txt\", \"cannot read: No such file or directory (os error 2)\")\nbad dir: IoError(NotFound, \"no_such_dir/x.txt\", \"cannot write: No such file or directory (os error 2)\")\n"),
        ("b", &mocked, "mock of virtual.txt\nhost: IoError(NotFound, \"nope.txt\", \"cannot read: No such file or directory (os error 2)\")\n"),
    ] {
        let d = t.0.join(dir);
        std::fs::create_dir_all(&d).unwrap();
        let ((ec, eo, ee), (nc, no, ne)) = both_in(&d, f);
        assert_eq!((ec, nc), (0, 0), "{}:\n{ee}\n{ne}", f.display());
        assert_eq!(eo, want, "eval {}", f.display());
        assert_eq!(no, want, "native {}", f.display());
    }
}

/// v0.2b-rc3 B1 (Fable): `MaskBehind[L, k]`. A forwarding handler handles
/// its body's own `L` but never captures an `L` hidden in the body's tail
/// `e`; contraction over extension (§3.2) and the rc2 forwarding shapes stay
/// as they were. Eval and native (ASan/UBSan, at `--opt 0` and `--opt 2`).
#[test]
fn rc3_mask_behind_parity() {
    let cases = [
        (
            "tests/programs/rc3_mask_evil.ker",
            "E1 102001\nE2 107001\nCALLER handler got write control\nCALLER handler got write secret-token\n",
        ),
        ("tests/programs/rc3_mask_capture.ker", "C1 7001\nC2 2001\nC3 7001\nC4 102001\nC5 102102\nC6 7007\n"),
        ("tests/programs/rc3_forward_min.ker", "lambda 101\nnamed 101\nmono 101\nconst 42\n"),
    ];
    for (path, want) in cases {
        let f = root().join(path);
        assert_eq!(parity(&f).0, want, "{path}");
        assert!(!want.contains("EVIL") && !want.contains("HONEST"));
        for opt in ["0", "2"] {
            let (nc, no, ne) = native_asan(&f, &["--opt", opt]);
            assert_eq!((nc, program_output(&no).as_str()), (0, want), "{path} --opt {opt}:\n{ne}");
        }
    }
}

/// v0.2b-rc3 B2 (Fable): a non-resuming `ctl` clause that returns (or reads)
/// the handler `state` answers with the state at clause time, before the
/// inner `finally` updates it: natively too, at every optimization level.
#[test]
fn rc3_ctl_clause_reads_state_at_clause_time() {
    let f = root().join("tests/programs/rc3_ctl_state_variants.ker");
    let want = "v1 = 5\nv2 = 5\nv3 = 50\nv4 = [5]\nclause sees n=5\ninc -> n=6\nv5 = 5\n";
    assert_eq!(parity(&f).0, want);
    for opt in ["0", "2"] {
        let (nc, no, ne) = native_asan(&f, &["--opt", opt]);
        assert_eq!((nc, program_output(&no).as_str()), (0, want), "--opt {opt}:\n{ne}");
    }
}

// ---------------------------------------------------------------------------
// v0.2b-rc4: the handler-state × unwinding matrix (Fable rc3 audit). Each of
// the 416 programs is one handler with a state (`n = 5`, or an
// `Array[Int]` of length 5), an operation `op` of one kind, a `bump` that
// updates the state and resumes, an optional inner `finally` that bumps (one
// or two of them, or a bump before the perform), and an optional own
// `finally` that reads the state. Rule (§3.2): only `resume` commits the
// state, so a non-resuming clause's writes stay local and the own `finally`
// sees the last committed state; a `-> Never` clause sees the inner
// `finally`s' updates.

const M_KINDS: [(&str, &str, &[&str]); 4] = [
    ("plain", "op() -> Int", &["resume(n)", "{ n += 10; resume(n) }"]),
    ("ctlres", "ctl op() -> Int", &["resume(n)", "{ n += 10; resume(n) }", "{ let r = resume(n); r + n }"]),
    ("ctldrop", "ctl op() -> Int", &["n", "n + 0", "{ n += 10; n }", "{ println(\"  clause n={n}\"); n }"]),
    ("abort", "op() -> Never", &["n", "n + 0", "{ n += 10; n }", "{ println(\"  clause n={n}\"); n }"]),
];
const M_RETS: [&str; 2] = ["x", "x + n * 1000"];
const M_INNER: [&str; 4] = ["none", "fin", "fin2", "pre"];

struct MCase {
    name: String,
    kind: &'static str,
    decl: &'static str,
    clause: &'static str,
    ret: &'static str,
    inner: &'static str,
    own: bool,
    arr: bool,
}

impl MCase {
    /// The program's declarations, every name suffixed with `s` so many
    /// cases share one file (`s = ""` gives the audit's standalone text).
    fn decls(&self, s: &str) -> String {
        let (op, bump) = (format!("op{s}()"), format!("bump{s}()"));
        let core = if self.kind == "abort" { op.clone() } else { format!("let r = {op}\n    r + 1") };
        let body = match self.inner {
            "none" => format!("fn inner{s}() -> Int ! E{s} {{\n    {core}\n}}"),
            "pre" => format!("fn inner{s}() -> Int ! E{s} {{\n    {bump}\n    {core}\n}}"),
            "fin" => format!("fn inner{s}() -> Int ! E{s} {{\n  handle {{\n    {core}\n  }} {{\n    finally => {bump},\n  }}\n}}"),
            _ => format!(
                "fn inner{s}() -> Int ! E{s} {{\n  handle {{\n    handle {{\n    {core}\n    }} {{\n      finally => {bump},\n    }}\n  }} {{\n    finally => {bump},\n  }}\n}}"
            ),
        };
        let (mut clause, mut ret) = (self.clause.to_string(), self.ret.to_string());
        let (st, bump_clause, fin) = if self.arr {
            clause = clause
                .replace("n += 10", "xs = xs.push(10)")
                .replace("resume(n)", "resume(len(xs))")
                .replace("r + n", "r + len(xs)")
                .replace("n={n}", "n={len(xs)}");
            if clause == "n" {
                clause = "xs_len(xs)".into();
            }
            clause = clause.replace("n + 0", "len(xs) + 0").replace("; n }", "; len(xs) }");
            ret = ret.replace("n * 1000", "len(xs) * 1000");
            ("state xs = [1, 2, 3, 4, 5]", format!("{bump} => {{ xs = xs.push(0); resume() }},"), "    finally => println(\"  own finally n={len(xs)}\"),\n")
        } else {
            ("state n = 5", format!("{bump} => {{ n += 1; resume() }},"), "    finally => println(\"  own finally n={n}\"),\n")
        };
        let fin = if self.own { fin } else { "" };
        let decl = self.decl.replace("op()", &op);
        format!(
            "effect E{s} {{\n  {decl}\n  {bump} -> Unit\n}}\n\n{body}\n\nfn run{s}() -> Int ! Console {{\n  handle inner{s}() {st} {{\n    return(x) => {ret},\n    {op} => {clause},\n    {bump_clause}\n{fin}  }}\n}}\n\n"
        )
    }
}

fn matrix_cases() -> Vec<MCase> {
    let mut v = Vec::new();
    for (kind, decl, clauses) in M_KINDS {
        for (ci, &clause) in clauses.iter().enumerate() {
            for (ri, ret) in M_RETS.into_iter().enumerate() {
                for inner in M_INNER {
                    for own in [false, true] {
                        for arr in [false, true] {
                            let name = format!(
                                "m{:03}_{kind}_c{ci}_r{ri}_{inner}_{}_{}",
                                v.len() + 1,
                                if own { "own" } else { "noown" },
                                if arr { "arr" } else { "int" }
                            );
                            v.push(MCase { name, kind, decl, clause, ret, inner, own, arr });
                        }
                    }
                }
            }
        }
    }
    v
}

const XS_LEN: &str = "fn xs_len(xs: Array[Int]) -> Int { len(xs) }\n\n";

/// Split a group's output into each case's lines, keyed by case name.
fn per_case(out: &str) -> BTreeMap<String, String> {
    let mut m = BTreeMap::new();
    let mut cur: Option<String> = None;
    for l in out.lines() {
        if let Some(n) = l.strip_prefix("== ") {
            cur = Some(n.to_string());
            m.insert(n.to_string(), String::new());
        } else if let Some(c) = &cur {
            let e = m.get_mut(c).unwrap();
            e.push_str(l);
            e.push('\n');
        }
    }
    m
}

/// Build the cached `libkerrt.a` (ASan flavour) once before a parallel
/// section, so concurrent `ker run --native-only --asan` processes reuse it
/// instead of racing to build it.
fn prewarm_libkerrt() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let t = Temp::new("prewarm");
        let f = t.file("hello.ker", "fn main() ! Console {\n  println(\"warm\")\n}\n");
        let (code, out, err) = native_asan(&f, &[]);
        assert_eq!(code, 0, "prewarm:\n{out}{err}");
    });
}

/// Run `jobs` on at most `available_parallelism().min(8)` worker threads
/// (an unbounded fan-out of ASan builds oversubscribes the machine).
fn bounded_parallel<T: Sync, R: Send>(jobs: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);
    let next = AtomicU64::new(0);
    let mut out: Vec<(usize, R)> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..workers.min(jobs.len().max(1)))
            .map(|_| {
                s.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed) as usize;
                        if i >= jobs.len() {
                            break mine;
                        }
                        mine.push((i, f(&jobs[i])));
                    }
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    out.sort_by_key(|(i, _)| *i);
    out.into_iter().map(|(_, r)| r).collect()
}

/// All 416 programs agree between the evaluator and native code (ASan/UBSan,
/// heap empty at exit, 0 `E_NATIVE_UNSUPPORTED`, 0 DIVERGE), grouped by
/// (kind, state type, return clause, inner shape) into small files. Since
/// v0.3 this includes the 24 with a non-tail `resume` and a `finally` in
/// play (general `ctl` continuations). Pins the rc4 fixes: a `-> Never`
/// clause reads the state after the inner `finally`s (eval), and a
/// non-resuming clause that reads the state leaves it in the handler for its
/// own `finally` (native).
#[test]
fn rc4_handler_state_unwinding_matrix_zero_divergences() {
    let cases = matrix_cases();
    assert_eq!(cases.len(), 416);
    let t = Temp::new("rc4m");
    prewarm_libkerrt();

    // Small groups compile and run in parallel (one big file per kind is
    // several times slower end to end).
    let mut groups: BTreeMap<(&str, bool, &str, &str), Vec<&MCase>> = BTreeMap::new();
    for c in &cases {
        groups.entry((c.kind, c.arr, c.ret, c.inner)).or_default().push(c);
    }
    let files: Vec<(PathBuf, Vec<&str>)> = groups
        .iter()
        .enumerate()
        .map(|(gi, ((kind, arr, ..), cs))| {
            let mut src = String::from(if *arr { XS_LEN } else { "" });
            let mut main = String::from("fn main() ! Console {\n");
            for (i, c) in cs.iter().enumerate() {
                src.push_str(&c.decls(&i.to_string()));
                main.push_str(&format!("  println(\"== {}\")\n  println(\"result = {{run{i}()}}\")\n", c.name));
            }
            src.push_str(&main);
            src.push_str("}\n");
            let f = t.file(&format!("g{gi:02}_{kind}_{}.ker", if *arr { "arr" } else { "int" }), &src);
            (f, cs.iter().map(|c| c.name.as_str()).collect())
        })
        .collect();
    // Each group: Ok(per-case eval output) or Err(failure report), so every
    // divergence across all groups is reported together.
    let outputs: Vec<Result<BTreeMap<String, String>, String>> = bounded_parallel(&files, |(f, names)| {
        let (ec, eo) = eval(f);
        let (nc, no, ne) = native_asan(f, &[]);
        let d = f.display();
        if ne.contains("E_NATIVE_UNSUPPORTED") {
            return Err(format!("{d}: native-unsupported:\n{ne}"));
        }
        if ec != 0 || nc != 0 {
            return Err(format!("{d}: eval exit {ec}, native exit {nc}:\n{eo}\n{no}\n{ne}"));
        }
        if stats(&no, "exit")["live_bytes"] != 0 {
            return Err(format!("{d}: native leaked:\n{no}"));
        }
        let (e, n) = (per_case(&eo), per_case(&program_output(&no)));
        if e.len() != names.len() {
            return Err(format!("{d}: eval ran {} of {} cases", e.len(), names.len()));
        }
        let diverge: Vec<String> = names
            .iter()
            .filter(|&&nm| e.get(nm) != n.get(nm))
            .map(|nm| format!("DIVERGE {nm}\n  eval:   {:?}\n  native: {:?}", e.get(*nm), n.get(*nm)))
            .collect();
        if diverge.is_empty() { Ok(e) } else { Err(format!("{d}:\n{}", diverge.join("\n"))) }
    });
    let failures: Vec<&String> = outputs.iter().filter_map(|r| r.as_ref().err()).collect();
    assert!(failures.is_empty(), "{} failing group(s):\n{}", failures.len(), failures.iter().map(|s| s.as_str()).collect::<Vec<_>>().join("\n"));
    let all: BTreeMap<String, String> = outputs.into_iter().flat_map(|r| r.unwrap()).collect();
    assert_eq!(all.len(), 416, "416/416 same");

    // The audit's reproducers, by expected value. Inner `finally`s bump
    // before a `-> Never` clause runs; a `ctl` clause answers with the
    // state at clause time; a non-resuming clause's own writes stay local.
    for (name, want) in [
        ("abort_c0_r0_fin_noown_int", "result = 6\n"),
        ("abort_c0_r0_fin2_noown_int", "result = 7\n"),
        ("abort_c0_r0_fin_own_int", "  own finally n=6\nresult = 6\n"),
        ("abort_c0_r0_fin_own_arr", "  own finally n=6\nresult = 6\n"),
        ("abort_c2_r0_fin_own_int", "  own finally n=6\nresult = 16\n"),
        ("abort_c2_r0_fin_own_arr", "  own finally n=6\nresult = 7\n"),
        ("ctldrop_c0_r0_fin_own_int", "  own finally n=6\nresult = 5\n"),
        ("ctldrop_c0_r0_fin_own_arr", "  own finally n=6\nresult = 5\n"),
        ("ctldrop_c2_r0_fin_own_int", "  own finally n=6\nresult = 15\n"),
        ("ctldrop_c2_r0_fin_own_arr", "  own finally n=6\nresult = 6\n"),
    ] {
        let got = all.iter().find(|(k, _)| k.split_once('_').is_some_and(|(_, rest)| rest == name)).map(|(_, v)| v.as_str());
        assert_eq!(got, Some(want), "{name}");
    }
}

// ---------------------------------------------------------------------------
// v0.3-rc3: Fable's rc2 re-audit (H3, L1, H4).

/// A library with nullary constructor results (immortal values), a list
/// export, and a small `add` next to a large unrelated private function.
fn rc3_handle_lib() -> String {
    let mut src = String::from(
        "use std::list::{List, Cons, Nil}\n\ntype Tree = Leaf | Node(Tree, Int, Tree)\n\n\
         fn upto(n: Int, acc: List[Int]) -> List[Int] {\n  if n == 0 { acc } else { upto(n - 1, Cons(n, acc)) }\n}\n\
         pub fn mk_list(n: Int) -> List[Int] {\n  upto(n, Nil)\n}\n\
         pub fn hsum(xs: List[Int]) -> Int {\n  match xs { Nil => 0, Cons(x, r) => x + hsum(r) }\n}\n\
         pub fn mk_tree(n: Int) -> Tree {\n  if n == 0 { Leaf } else { Node(Leaf, n, Leaf) }\n}\n\
         pub fn mk_opt(n: Int) -> Option[Int] {\n  if n == 0 { None } else { Some(n) }\n}\n\
         pub fn add(a: Int, b: Int) -> Int {\n  a + b\n}\n\n\
         effect Ask { ctl ask(x: Int) -> Int }\n\nfn big() -> Int {\n  var t = 0\n",
    );
    for i in 0..150 {
        src.push_str(&format!("  t += handle {{ ask({i}) + ask({}) }} {{ ask(x) => {{ let v = resume(x * 2); v + 1 }} }}\n", i + 1));
    }
    src.push_str("  t\n}\n");
    src
}

const RC3_HANDLE_DRIVER: &str = r#"#include "rc3h.h"
#include <pthread.h>
#include <stdio.h>
static int add_ok = 0;
static void *add_thread(void *arg) {
    (void)arg;
    KtCtx *c = kt_ctx_new();
    int64_t o = 0;
    add_ok = c && kt_export_add(c, 20, 22, &o) == KT_STATUS_OK && o == 42;
    kt_ctx_free(c);
    return NULL;
}
int main(void) {
    KtCtx *c = kt_ctx_new(), *d = kt_ctx_new();
    KtOpaqueHandle *t1 = NULL, *t2 = NULL, *p = NULL, *nil = NULL, *xs = NULL;
    int64_t o = 0;
    uint32_t code = 0;
    if (!c || !d) return 2;
    /* nullary results drop cleanly, once per time they were returned */
    if (kt_export_mk_tree(c, 0, &t1) != KT_STATUS_OK || kt_export_mk_tree(c, 0, &t2) != KT_STATUS_OK) return 3;
    if (kt_export_mk_opt(c, 0, &p) != KT_STATUS_OK || !p) return 4;
    if (kt_handle_drop(c, t1) != KT_STATUS_OK || kt_handle_drop(c, t2) != KT_STATUS_OK) return 5;
    if (kt_handle_drop(c, p) != KT_STATUS_OK || kt_ctx_poisoned(c)) return 6;
    /* a live list still works after its Nil siblings were dropped */
    if (kt_export_mk_list(c, 4, &xs) != KT_STATUS_OK || kt_export_hsum(c, xs, &o) != KT_STATUS_OK || o != 10) return 7;
    if (kt_handle_drop(c, xs) != KT_STATUS_OK) return 8;
    /* a third drop of a twice-returned Leaf traps */
    if (kt_handle_drop(c, t1) != KT_STATUS_TRAP || !kt_ctx_poisoned(c)) return 9;
    kt_ctx_error(c, &code, NULL, NULL);
    if (code != 3U) { printf("drop code %u\n", code); return 10; } /* KT_ERR_INVALID */
    kt_ctx_free(c);
    /* a nullary result from one context is rejected by another */
    c = kt_ctx_new();
    if (!c || kt_export_mk_list(c, 0, &nil) != KT_STATUS_OK) return 11;
    if (kt_export_hsum(d, nil, &o) != KT_STATUS_TRAP || !kt_ctx_poisoned(d)) return 12;
    if (kt_ctx_poisoned(c) || kt_export_hsum(c, nil, &o) != KT_STATUS_OK || o != 0) return 13;
    if (kt_handle_drop(c, nil) != KT_STATUS_OK) return 14;
    kt_ctx_free(c);
    kt_ctx_free(d);
    /* `add` needs only its own stack, not the large private function's */
    pthread_attr_t at;
    pthread_t th;
    if (pthread_attr_init(&at) || pthread_attr_setstacksize(&at, 512 * 1024)) return 15;
    if (pthread_create(&th, &at, add_thread, NULL) || pthread_join(th, NULL) || !add_ok) return 16;
    pthread_attr_destroy(&at);
    puts("C_RC3_HANDLES_OK");
    return 0;
}
"#;

const RC3_HANDLE_PY: &str = r#"
import sys, threading
sys.path.insert(0, sys.argv[1])
import rc3h
with rc3h.KerContext() as a, rc3h.KerContext() as b:
    for _ in range(3):
        rc3h_leaf = a.mk_tree(0)
        rc3h_leaf.close()
        a.mk_opt(0).close()
    nil = a.mk_list(0)
    assert a.hsum(nil) == 0 and a.hsum(a.mk_list(3)) == 6
    nil.close()
    assert not a.poisoned and not b.poisoned
res = []
def run():
    with rc3h.KerContext() as c:
        res.append(c.add(20, 22))
threading.stack_size(512 * 1024)
t = threading.Thread(target=run)
t.start(); t.join()
assert res == [42], res
print("PY_RC3_HANDLES_OK")
"#;

/// Fable rc2 H3/L1: a nullary constructor result (an immortal value) drops
/// with status OK once per time it was returned, a further drop traps, and
/// another context rejects it. H4: a small export runs on a 512 KiB host
/// thread even though the library holds a large unrelated function.
#[test]
fn rc3_immortal_handles_and_per_export_stack_c_and_python() {
    let t = Temp::new("rc3h");
    let (_, _, gen) = shared_lib(&t, "rc3h", &rc3_handle_lib());
    let (out, _) = run_c_host(&t, "rc3h_driver", &gen, &[("rc3h_driver.c", RC3_HANDLE_DRIVER)]);
    assert!(out.contains("C_RC3_HANDLES_OK"), "{out}");
    assert!(run_python(&t, "python rc3h", RC3_HANDLE_PY).contains("PY_RC3_HANDLES_OK"));
}

const ONE_OBJECT_LIB: &str = "pub fn no_count() -> Option[Int] { None }\n\
pub fn no_slot() -> Option[Fin[3]] { None }\n\
pub fn some_count(n: Int) -> Option[Int] { Some(n) }\n\
pub fn count_or(o: Option[Int], d: Int) -> Int { match o { Some(n) => n, None => d } }\n\
pub fn slot_or(o: Option[Fin[3]], d: Int) -> Int { match o { Some(_) => 0, None => d } }\n";

const ONE_OBJECT_DRIVER: &str = r#"#include "one_object.h"
#include <stdio.h>
#include <string.h>
int main(void) {
    KtCtx *c = kt_ctx_new();
    KtOpaqueHandle *a = NULL, *b = NULL, *s = NULL;
    int64_t o = 0;
    const char *msg = NULL;
    if (!c || kt_export_no_count(c, &a) != KT_STATUS_OK || kt_export_no_slot(c, &b) != KT_STATUS_OK) return 2;
    if (a != b) return 3; /* one static object for both types */
    /* each handle at its own type, both open */
    if (kt_export_count_or(c, a, 1, &o) != KT_STATUS_OK || o != 1) return 4;
    if (kt_export_slot_or(c, b, 2, &o) != KT_STATUS_OK || o != 2) return 5;
    /* and after the handle issued first is dropped */
    if (kt_handle_drop(c, a) != KT_STATUS_OK) return 6;
    if (kt_export_slot_or(c, b, 2, &o) != KT_STATUS_OK || o != 2) return 7;
    if (kt_handle_drop(c, b) != KT_STATUS_OK || kt_ctx_poisoned(c)) return 8;
    /* an object that was returned only as Option[Int] is not an Option[Fin[3]] */
    if (kt_export_some_count(c, 7, &s) != KT_STATUS_OK) return 9;
    if (kt_export_slot_or(c, s, 2, &o) != KT_STATUS_TRAP || !kt_ctx_poisoned(c)) return 10;
    kt_ctx_error(c, NULL, NULL, &msg);
    if (!msg || !strstr(msg, "wrong type")) return 11;
    kt_ctx_free(c);
    /* neither is `None`, once no Option[Fin[3]] handle is open */
    c = kt_ctx_new();
    if (!c || kt_export_no_slot(c, &b) != KT_STATUS_OK || kt_handle_drop(c, b) != KT_STATUS_OK) return 12;
    if (kt_export_no_count(c, &a) != KT_STATUS_OK) return 13;
    if (kt_export_slot_or(c, a, 2, &o) != KT_STATUS_TRAP || !kt_ctx_poisoned(c)) return 14;
    kt_ctx_free(c);
    puts("C_ONE_OBJECT_OK");
    return 0;
}
"#;

const ONE_OBJECT_PY: &str = r#"
import sys
sys.path.insert(0, sys.argv[1])
import one_object
with one_object.KerContext() as c:
    a, b = c.no_count(), c.no_slot()
    assert (c.count_or(a, 1), c.slot_or(b, 2)) == (1, 2)
    a.close()
    assert c.slot_or(b, 2) == 2
    b.close()
    assert not c.poisoned
print("PY_ONE_OBJECT_OK")
"#;

/// `None: Option[Int]` and `None: Option[Fin[3]]` are one object, so their
/// handles are one address. Each is accepted at its own type while both are
/// open, whichever is dropped first; a type the object was not returned at
/// is still refused.
#[test]
fn handles_to_one_object_at_two_types_are_each_accepted_at_their_own() {
    let t = Temp::new("one_object");
    let (_, _, gen) = shared_lib(&t, "one_object", ONE_OBJECT_LIB);
    let (out, _) = run_c_host(&t, "one_object_driver", &gen, &[("one_object_driver.c", ONE_OBJECT_DRIVER)]);
    assert!(out.contains("C_ONE_OBJECT_OK"), "{out}");
    assert!(run_python(&t, "python one_object", ONE_OBJECT_PY).contains("PY_ONE_OBJECT_OK"));
}

/// Pod layouts larger or smaller than the 16-byte placeholder must be
/// finalized in dependency order before any tuple, record, struct, or heap
/// ADT embeds them, while recursive heap types continue to work.
#[test]
fn pod_layout_finalize_dependency_order_parity_and_asan() {
    let t = Temp::new("pod_order");
    let cases = [
        (
            "var_branch.ker",
            r#"struct Point2 { x: Float, y: Float }
struct Best { point: Point2, d2: Float, visited: Int }
struct V { x: Float, y: Float, z: Float }

fn pick_best(b: Best, flag: Bool) -> Option[Best] {
  var cur = b
  if flag {
    cur = Best { ..cur, visited: cur.visited + 1 }
  }
  Some(cur)
}

fn bump_v(v: V, flag: Bool) -> V {
  var cur = v
  if flag {
    cur = V { x: cur.x + 1.0, y: cur.y + 2.0, z: cur.z + 3.0 }
  } else {
    cur = V { x: cur.x - 1.0, y: cur.y, z: cur.z }
  }
  cur
}

fn main() ! Console {
  let b = Best { point: Point2 { x: 1.0, y: 2.0 }, d2: 1.0, visited: 0 }
  println(show(pick_best(b, true)))
  println(show(pick_best(b, false)))
  let v = V { x: 1.0, y: 2.0, z: 3.0 }
  println(show(bump_v(v, true)))
  println(show(bump_v(v, false)))
}
"#,
            "Some(Best { point: Point2 { x: 1.0, y: 2.0 }, d2: 1.0, visited: 1 })\n\
             Some(Best { point: Point2 { x: 1.0, y: 2.0 }, d2: 1.0, visited: 0 })\n\
             V { x: 2.0, y: 4.0, z: 6.0 }\n\
             V { x: 0.0, y: 2.0, z: 3.0 }\n",
        ),
        (
            "var_loop.ker",
            r#"struct V { x: Float, y: Float, z: Float }

fn main() ! Console {
  var p = V { x: 0.0, y: 0.0, z: 0.0 }
  for i in range(0, 3) {
    p = V { x: p.x + 1.0, y: p.y + 2.0, z: p.z + 3.0 }
  }
  println(show(p))
  var k = 0
  while k < 2 {
    p = V { x: p.x + 0.5, y: p.y, z: p.z - 1.0 }
    k += 1
  }
  println(show(p))
}
"#,
            "V { x: 3.0, y: 6.0, z: 9.0 }\n\
             V { x: 4.0, y: 6.0, z: 7.0 }\n",
        ),
        (
            "tuple_and_record.ker",
            r#"struct V { x: Float, y: Float, z: Float }

fn main() ! Console {
  let v = V { x: 1.0, y: 2.0, z: 3.0 }
  let t1 = (v, 7)
  let t2 = (9, v, 11)
  let t3 = (v, "hi")
  let r1 = { v: v, x: 42 }
  let r2 = { v: v, s: "ok" }
  println("{t1.0.z} {t1.1} {t2.0} {t2.1.y} {t2.2} {t3.0.x} {t3.1}")
  println("{r1.v.x} {r1.v.z} {r1.x} {r2.v.y} {r2.s}")
}
"#,
            "3.0 7 9 2.0 11 1.0 hi\n\
             1.0 3.0 42 2.0 ok\n",
        ),
        (
            "option_and_enum.ker",
            r#"struct V { x: Float, y: Float, z: Float }
type A = Mk(V) | Empty
type ZEnum = ZMk(V, Int) | ZEmpty

fn read_opt(o: Option[V]) -> Float {
  match o {
    Some(v) => v.x + v.y + v.z,
    None => -1.0,
  }
}

fn read_a(a: A) -> Float {
  match a {
    Mk(v) => v.z * 10.0 + v.x,
    Empty => 0.0,
  }
}

fn read_z(z: ZEnum) -> Float {
  match z {
    ZMk(v, n) => v.y + to_float(n),
    ZEmpty => -2.0,
  }
}

fn main() ! Console {
  let v = V { x: 1.0, y: 2.0, z: 3.0 }
  let none_v: Option[V] = None
  println(show(Some(v)))
  println("{read_opt(Some(v))} {read_opt(none_v)}")
  println("{read_a(Mk(v))} {read_a(Empty)}")
  println("{read_z(ZMk(v, 5))} {read_z(ZEmpty)}")
}
"#,
            "Some(V { x: 1.0, y: 2.0, z: 3.0 })\n\
             6.0 -1.0\n\
             31.0 0.0\n\
             7.0 -2.0\n",
        ),
        (
            "struct_in_struct_orders.ker",
            r#"struct AWrap { v: V, tag: Int }
struct ATup { p: (V, Int) }
struct ARec { r: { v: V, k: Int } }
struct AHeap { v: V, label: String }
struct ABig { v0: V, v1: V, v2: V, v3: V, v4: V, v5: V }
struct V { x: Float, y: Float, z: Float }
struct ZWrap { v: V, tag: Int }

fn main() ! Console {
  let v = V { x: 1.5, y: 2.5, z: 3.5 }
  let a = AWrap { v: v, tag: 10 }
  let z = ZWrap { v: v, tag: 20 }
  let at = ATup { p: (v, 30) }
  let ar = ARec { r: { v: v, k: 40 } }
  let ah = AHeap { v: v, label: "heap" }
  let ab = ABig { v0: v, v1: v, v2: v, v3: v, v4: v, v5: V { x: 9.5, y: 8.5, z: 7.5 } }
  println("{a.v.x} {a.v.z} {a.tag}")
  println("{z.v.y} {z.tag}")
  println("{at.p.0.z} {at.p.1}")
  println("{ar.r.v.y} {ar.r.k}")
  println("{ah.v.x} {ah.v.z} {ah.label}")
  println("{ab.v0.x} {ab.v5.z}")
}
"#,
            "1.5 3.5 10\n\
             2.5 20\n\
             3.5 30\n\
             2.5 40\n\
             1.5 3.5 heap\n\
             1.5 7.5\n",
        ),
        (
            "two_levels_nesting.ker",
            r#"struct L0 { mid: L1, k: Int }
struct L1 { inner: L2, ok: Bool }
struct L2 { x: Float, y: Float, z: Float }

struct N0 { x: Float, y: Float, z: Float }
struct N1 { inner: N0, ok: Bool }
struct N2 { mid: N1, k: Int }

fn main() ! Console {
  let a = L0 { mid: L1 { inner: L2 { x: 1.0, y: 2.0, z: 3.0 }, ok: true }, k: 99 }
  let b = N2 { mid: N1 { inner: N0 { x: 4.0, y: 5.0, z: 6.0 }, ok: false }, k: 77 }
  println("{a.mid.inner.x} {a.mid.inner.y} {a.mid.inner.z} {a.mid.ok} {a.k}")
  println("{b.mid.inner.x} {b.mid.inner.y} {b.mid.inner.z} {b.mid.ok} {b.k}")
}
"#,
            "1.0 2.0 3.0 true 99\n\
             4.0 5.0 6.0 false 77\n",
        ),
        (
            "array_of_pods.ker",
            r#"struct L0 { mid: L1, k: Int }
struct L1 { inner: V, ok: Bool }
struct V { x: Float, y: Float, z: Float }

fn main() ! Console {
  var vs = [V { x: 1.0, y: 2.0, z: 3.0 }, V { x: 4.0, y: 5.0, z: 6.0 }]
  for i in range(0, len(vs)) {
    vs[i].x += 10.0
    vs[i].z -= 1.0
  }
  let more = vs ++ [V { x: 7.0, y: 8.0, z: 9.0 }]
  println(show(more))
  var ls = [L0 { mid: L1 { inner: vs[0], ok: true }, k: 1 }, L0 { mid: L1 { inner: vs[1], ok: false }, k: 2 }]
  ls[1].mid.inner.y += 100.0
  println("{ls[0].mid.inner.x} {ls[1].mid.inner.y} {ls[1].k}")
}
"#,
            "[V { x: 11.0, y: 2.0, z: 2.0 }, V { x: 14.0, y: 5.0, z: 5.0 }, V { x: 7.0, y: 8.0, z: 9.0 }]\n\
             11.0 105.0 2\n",
        ),
        (
            "recursive_heap_with_pod.ker",
            r#"struct V { x: Float, y: Float, z: Float }
type AList = ANil | ACons(V, AList)
type ATree = ALeaf | ANode(ATree, (V, Int), ATree)

fn sum_list(xs: AList) -> Float {
  match xs {
    ANil => 0.0,
    ACons(v, rest) => v.x + v.y + v.z + sum_list(rest),
  }
}

fn sum_tree(tr: ATree) -> Float {
  match tr {
    ALeaf => 0.0,
    ANode(l, (v, w), r) => sum_tree(l) + v.z * to_float(w) + sum_tree(r),
  }
}

fn main() ! Console {
  let v1 = V { x: 1.0, y: 2.0, z: 3.0 }
  let v2 = V { x: 4.0, y: 5.0, z: 6.0 }
  let xs = ACons(v1, ACons(v2, ANil))
  let tr = ANode(ANode(ALeaf, (v1, 2), ALeaf), (v2, 3), ALeaf)
  println("{sum_list(xs)} {sum_tree(tr)}")
}
"#,
            "21.0 24.0\n",
        ),
    ];
    for (name, src, want) in cases {
        let f = t.file(name, src);
        assert_eq!(parity(&f).0, want, "{name}");
    }
}

/// A Pod struct smaller than 16 bytes embedded in a tuple or another struct
/// must carry its real size and alignment rather than the 16-byte placeholder.
#[test]
fn pod_under_16_bytes_in_tuple_exact_layout_and_parity() {
    let t = Temp::new("pod_small");
    let src = r#"struct ATiny { t: Tiny1, b: Bool }
struct Tiny1 { a: U8 }
struct Tiny4 { a: I32 }
struct Tiny8 { x: Int }
struct Zst { u: Unit }

fn mk_t0(b: U8) -> (Zst, U8) {
  (Zst { u: () }, b)
}

fn mk_t1(a: U8, b: U8) -> (Tiny1, U8) {
  (Tiny1 { a: a }, b)
}

fn mk_t4(a: I32, b: I32) -> (Tiny4, I32) {
  (Tiny4 { a: a }, b)
}

fn mk_t8(a: Int, b: Int) -> (Tiny8, Int) {
  (Tiny8 { x: a }, b)
}

fn main() ! Console {
  let p0 = mk_t0(4)
  let p1 = mk_t1(7, 9)
  let p4 = mk_t4(100, 200)
  let p8 = mk_t8(1000, 2000)
  let aw = ATiny { t: Tiny1 { a: 5 }, b: true }
  let ph = (Tiny1 { a: 3 }, "tag")
  println("{p0.1} {p1.0.a} {p1.1} {p4.0.a} {p4.1} {p8.0.x} {p8.1} {aw.t.a} {aw.b} {ph.0.a} {ph.1}")
}
"#;
    let f = t.file("small_pod_tuple.ker", src);
    assert_eq!(parity(&f).0, "4 7 9 100 200 1000 2000 5 true 3 tag\n");

    let mir = ker::lower_mir::lower_core_to_mir(&checked(src), &NativeOptions::default()).unwrap();
    let lir = ker::lower_lir::lower_mir_to_lir(&mir).unwrap();
    let has_pod_layout = |size: u32, align: u32, offsets: &[u32], second_rep: ker::lir::Rep| {
        lir.layouts.iter().any(|d| {
            d.kind == ker::lir::LayoutKind::Pod
                && d.size == size
                && d.align == align
                && d.offsets == offsets
                && matches!(d.fields.first().map(|v| v.rep), Some(ker::lir::Rep::Pod(_)))
                && d.fields.get(1).map(|v| v.rep) == Some(second_rep)
        })
    };
    assert!(
        has_pod_layout(1, 1, &[0, 0], ker::lir::Rep::U8),
        "(Zst, U8) must have size 1, align 1, offsets [0, 0]; layouts: {:?}",
        lir.layouts
    );
    assert!(
        has_pod_layout(2, 1, &[0, 1], ker::lir::Rep::Bool),
        "ATiny must have size 2, align 1, offsets [0, 1]; layouts: {:?}",
        lir.layouts
    );
    assert!(
        has_pod_layout(2, 1, &[0, 1], ker::lir::Rep::U8),
        "(Tiny1, U8) must have size 2, align 1, offsets [0, 1]; layouts: {:?}",
        lir.layouts
    );
    assert!(
        has_pod_layout(8, 4, &[0, 4], ker::lir::Rep::I32),
        "(Tiny4, I32) must have size 8, align 4, offsets [0, 4]; layouts: {:?}",
        lir.layouts
    );
    assert!(
        has_pod_layout(16, 8, &[0, 8], ker::lir::Rep::I64),
        "(Tiny8, Int) must have size 16, align 8, offsets [0, 8]; layouts: {:?}",
        lir.layouts
    );
    assert!(
        lir.layouts.iter().any(|d| {
            d.kind == ker::lir::LayoutKind::Heap
                && d.size == 32
                && d.align == 8
                && matches!(d.fields.get(1).map(|v| v.rep), Some(ker::lir::Rep::Pod(_)))
        }),
        "(Tiny1, String) heap tuple must have size 32, align 8; layouts: {:?}",
        lir.layouts
    );
}
