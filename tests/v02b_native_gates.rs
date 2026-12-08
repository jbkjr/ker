//! v0.2b native gates: the native back end (MIR → LIR → C11 → runtime_v2)
//! against the reference evaluator and its own memory, stack and ABI
//! promises. Every gate runs the real `ker` binary or the public native API;
//! programs run under AddressSanitizer/UBSan unless a gate measures speed.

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

    // The limit really binds: a million-deep non-tail recursion overflows it.
    let deep = "type L = Nil | Cons(Int, L)\n\nfn mk(n: Int) -> L {\n  if n == 0 { Nil } else { Cons(n, mk(n - 1)) }\n}\n\nfn size(l: L, acc: Int) -> Int {\n  match l {\n    Nil => acc,\n    Cons(_, t) => size(t, acc + 1),\n  }\n}\n\nfn main() ! Console {\n  println(\"{size(mk(1000000), 0)}\")\n}\n";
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
    sanitized(&mut Command::new(r.binary_path)).output().unwrap()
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
    // 2 * 64 * 64 element updates and 2 * 64 field updates: no array or
    // row is copied (the one non-ADT allocation is the report label).
    let g = stats(&native, "unique_grid");
    assert_eq!(g["reuses"], 2 * 64 * 64, "{g:?}");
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
    let mut secs = Vec::new();
    for n in [10_000u32, 100_000] {
        let f = t.file(&format!("rb_{n}.ker"), &rb_source(n));
        let bin = t.0.join(format!("rb_{n}"));
        build(&f, &bin, &["--release", "--opt", "2"]);
        let start = Instant::now();
        let o = Command::new(&bin).output().unwrap();
        secs.push(start.elapsed().as_secs_f64());
        assert!(o.status.success(), "{}", text(&o.stderr));
        assert_eq!(text(&o.stdout), format!("n = {n} black_height_ok = true sorted = true size = {n} has_last = true\n"));
    }
    let ratio = secs[1] / secs[0].max(1e-3);
    assert!(ratio < 25.0, "100k/10k insertion time ratio {ratio:.1} (times {secs:?}): worse than O(N log N)");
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
    let o = Command::new("clang")
        .args(["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-g"])
        .arg("-I")
        .arg(&rt)
        .arg("-I")
        .arg(&t.0)
        .args([&driver, &check, &gen])
        .arg(rt.join("runtime_v2.c"))
        .args(["-lm", "-lpthread", "-o"])
        .arg(&bin)
        .output()
        .unwrap();
    assert!(o.status.success(), "clang: {}\n--- HEADER ---\n{}", text(&o.stderr), std::fs::read_to_string(&header).unwrap_or_default());
    let run = sanitized(&mut Command::new(&bin)).output().unwrap();
    let (out, err) = (text(&run.stdout), text(&run.stderr));
    assert_clean("linalg driver", &err);
    assert_eq!(run.status.code(), Some(0), "{out}{err}");
    assert!(out.contains("C_LINALG_OK"));
}

// ---------------------------------------------------------------------------
// Gate 9: `--contracts=verify-proved` never fires a proved check.

const SKIP_NATIVE: [&str; 2] = ["03_bayesian_inference.ker", "c_sprinkler.ker"];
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
    let t = Temp::new("g9");
    let mut files = corpus();
    files.push(t.file("proved.ker", PROVED));
    std::thread::scope(|s| {
        for f in &files {
            s.spawn(move || {
                let (code, out, err) = native_asan(f, &["--contracts=verify-proved"]);
                let all = format!("{out}{err}");
                assert!(!all.contains("E_PROVER_SOUNDNESS_BUG"), "{}: {all}", f.display());
                if SKIP_NATIVE.contains(&name(f)) {
                    assert!(err.contains("E_NATIVE_UNSUPPORTED"), "{}: {all}", f.display());
                } else if !HOLE_DEMOS.contains(&name(f)) {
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
    let mut cc = Command::new("clang");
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
    std::thread::scope(|s| {
        for f in corpus() {
            s.spawn(move || {
                let n = name(&f);
                if SKIP_NATIVE.contains(&n) {
                    let (code, out, err) = native_asan(&f, &[]);
                    assert_ne!(code, 0);
                    assert!(err.contains("E_NATIVE_UNSUPPORTED"), "{n}: {out}{err}");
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
