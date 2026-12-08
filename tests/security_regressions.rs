//! Stage M4 hardening: one or more permanent regression tests per finding
//! in `REVIEW_FINDINGS.md` (M4B `S*`, M4A `F*` front-end/CLI items, the
//! Neon `N4`/`N6` query fixes, and the Daybreak Blue `D1`–`D3` fixes). Each
//! test is named after its finding.
//!
//! Library tests check snippets with `driver::check_str`; anything that
//! needs deep recursion, big inputs, stdin or the native back end drives
//! the real `ker` binary (which runs the pipeline on a 32 MiB thread).
//! Scratch files live in per-test directories under the system temp dir and
//! are removed with `std::fs` when the test ends.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use ker::contracts::ContractStatus;
use ker::driver::{self, Checked};
use ker::eval::{self, CaptureHost, EvalError};
use ker::json::Json;
use ker::{hash, lower, tools, totality};

// ---------------------------------------------------------------------------
// Helpers

fn check(src: &str) -> Checked {
    driver::check_str("regression.ker", src)
}

fn codes(c: &Checked) -> Vec<String> {
    c.user_diagnostics().map(|d| d.code.clone()).collect()
}

/// The program is rejected with (at least) `code`.
fn rejects(src: &str, code: &str) -> Checked {
    let c = check(src);
    assert!(codes(&c).iter().any(|x| x == code), "expected {}, got {:?}:\n{}\n--- source ---\n{}", code, codes(&c), c.render(), src);
    c
}

fn accepts(src: &str) -> Checked {
    let c = check(src);
    assert!(c.ok(), "expected the program to check:\n{}\n--- source ---\n{}", c.render(), src);
    c
}

fn run_host(src: &str, host: &mut CaptureHost) -> Result<String, EvalError> {
    let c = accepts(src);
    let p = lower::lower_program(&c).unwrap_or_else(|d| panic!("lowering failed: {:?}", d.iter().map(|x| x.message.clone()).collect::<Vec<_>>()));
    eval::run_main_with(&p, host).map(|o| o.value)
}

/// `Show` of `main`'s result on the reference evaluator.
fn value(src: &str) -> String {
    run_host(src, &mut CaptureHost::new()).unwrap_or_else(|e| panic!("unexpected trap: {}\n--- source ---\n{}", e, src))
}

fn trap(src: &str) -> EvalError {
    match run_host(src, &mut CaptureHost::new()) {
        Ok(v) => panic!("expected a trap, but main returned {}\n--- source ---\n{}", v, src),
        Err(e) => e,
    }
}

fn def_id(c: &Checked, name: &str) -> ker::resolve::DefId {
    c.resolved.defs.iter().find(|d| !d.is_std && d.name == name).unwrap_or_else(|| panic!("no definition `{}`", name)).id
}

fn contract_statuses(c: &Checked, fn_name: &str) -> Vec<ContractStatus> {
    c.contracts.iter().filter(|r| r.fn_name == fn_name).map(|r| r.status).collect()
}

static NEXT: AtomicU64 = AtomicU64::new(0);

/// A scratch directory unique to this test, removed when dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Scratch {
        let dir = std::env::temp_dir().join(format!("ker-security-{}-{}-{}", std::process::id(), tag, NEXT.fetch_add(1, Ordering::Relaxed)));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }

    fn write(&self, name: &str, text: &str) -> PathBuf {
        let p = self.0.join(name);
        std::fs::write(&p, text).unwrap();
        p
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn ker_in(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ker")).args(args).current_dir(dir).output().expect("failed to start ker")
}

fn ker_stdin(dir: &Path, args: &[&str], input: &[u8]) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_ker")).args(args).current_dir(dir).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().expect("failed to start ker");
    child.stdin.take().unwrap().write_all(input).unwrap();
    child.wait_with_output().unwrap()
}

/// Run `ker` and fail the test if it takes longer than `limit` (the
/// process is killed). Output is drained on threads so a full pipe never
/// stalls the child.
fn ker_timed(dir: &Path, args: &[&str], limit: Duration) -> (Output, Duration) {
    use std::io::Read;
    let start = Instant::now();
    let mut child = Command::new(env!("CARGO_BIN_EXE_ker")).args(args).current_dir(dir).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().expect("failed to start ker");
    let drain = |mut r: Box<dyn Read + Send>| {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = r.read_to_end(&mut buf);
            buf
        })
    };
    let out = drain(Box::new(child.stdout.take().unwrap()));
    let err = drain(Box::new(child.stderr.take().unwrap()));
    let status = loop {
        if let Some(st) = child.try_wait().unwrap() {
            break st;
        }
        if start.elapsed() > limit {
            let _ = child.kill();
            let _ = child.wait();
            panic!("`ker {}` took longer than {:?}", args.join(" "), limit);
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    let elapsed = start.elapsed();
    (Output { status, stdout: out.join().unwrap(), stderr: err.join().unwrap() }, elapsed)
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn code(o: &Output) -> i32 {
    o.status.code().unwrap_or(-1)
}

fn json_of(o: &Output) -> Json {
    Json::parse(&stdout(o)).unwrap_or_else(|e| panic!("stdout is not JSON ({}):\n{}\nstderr:\n{}", e, stdout(o), stderr(o)))
}

fn diag_codes(j: &Json) -> Vec<String> {
    j.get("diagnostics").and_then(|d| d.as_array()).map(|ds| ds.iter().filter_map(|d| d.get("code").and_then(|c| c.as_str()).map(str::to_string)).collect()).unwrap_or_default()
}

/// Run `f` on a thread with a large stack (deeply nested test inputs).
fn big_stack<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    std::thread::Builder::new().stack_size(64 * 1024 * 1024).spawn(f).unwrap().join().unwrap()
}

// ---------------------------------------------------------------------------
// S1: malformed type arity

#[test]
fn s1_bare_generic_type_in_alias_or_field_is_e_type_arity() {
    rejects("use std::list::{List}\nalias X = List\nfn get(x: X) -> Bool = x\nfn main() -> Unit ! Console = println(show(get(7)))\n", "E_TYPE_ARITY");
    rejects("use std::list::{List}\ntype T = K((List, Int))\nfn f(x: T) -> Bool { let K((y, _)) = x; y }\nfn main() -> Unit ! Console = println(show(f(K((1, 2)))))\n", "E_TYPE_ARITY");
    // Even an unused malformed alias is reported.
    rejects("use std::list::{List}\nalias X = List\nfn main() -> Int = 1\n", "E_TYPE_ARITY");
    accepts("use std::list::{List, Cons, Nil}\nalias X = List[Int]\nfn get(x: X) -> X = x\nfn main() -> Int = len_list(get(Cons(1, Nil)))\nfn len_list(xs: List[Int]) -> Int = match xs { Nil => 0, Cons(_, t) => 1 + len_list(t), }\n");
}

// ---------------------------------------------------------------------------
// S2: rem magnitude bound

#[test]
fn s2_rem_bound_does_not_prove_a_false_postcondition() {
    let src = "fn f() -> Int ensures result < 9223372036854775807 = int::rem(9223372036854775807, -9223372036854775807 - 1)\nfn main() -> Int = f()\n";
    let c = accepts(src);
    assert_eq!(contract_statuses(&c, "f"), vec![ContractStatus::RuntimeCheck]);
    assert_eq!(trap(src).category.as_str(), "contract:ensures");
    // A true bound is still proved: |int::rem(a, b)| < |b|.
    let ok = accepts("fn g(a: Int) -> Int ensures result < 10 and result > -10 = int::rem(a, 10)\nfn main() -> Int = g(25)\n");
    assert_eq!(contract_statuses(&ok, "g"), vec![ContractStatus::Proved]);
}

// ---------------------------------------------------------------------------
// S3: trait dispatch is a call of the selected impl method

// v0.2a (hidden `Diverge`, PLAN_V1 §1.3): an unmarked trait method may
// diverge, so the v0.1 premise "trait methods are total" is now written
// `@total` on the method; the impls must then prove termination.
#[test]
fn s3_recursion_through_trait_dispatch_needs_div() {
    rejects("type T = K\ntrait Go[a] { total fn go(x: a) -> Int }\nimpl Go[T] { fn go(x) { go(x) } }\nfn main() -> Int { go(K) }\n", "E_DIVERGENCE");
    // Operators dispatch too.
    rejects("type V = V(Int)\nimpl Add[V] {\n  fn add(a, b) = a + b\n}\nfn main() -> Int { match V(1) + V(2) { V(n) => n, } }\n", "E_DIVERGENCE");
    // Through a generic helper whose bound selects the impl.
    rejects("type T = K\ntrait Go[a] { total fn go(x: a) -> Int }\nfn helper(x: a) -> Int where Go[a] = go(x)\nimpl Go[T] { fn go(x) = helper(x) }\nfn main() -> Int { go(K) }\n", "E_DIVERGENCE");
    // A `decreases` measure is only checked on direct calls.
    rejects("type T = K\ntrait Go[a] { total fn go(x: a, n: Int) -> Int }\nimpl Go[T] { fn go(x, n) decreases n { if n <= 0 { 0 } else { go(x, n - 1) } } }\nfn main() -> Int { go(K, 3) }\n", "E_DIVERGENCE");
}

#[test]
fn s3_dispatch_recursion_with_div_is_not_audited_pure_total() {
    let c = accepts("type T = K\ntrait Go[a] { fn go(x: a) -> Int ! {Div} }\nimpl Go[T] { fn go(x) { go(x) } }\nfn main() -> Int ! {Div} { go(K) }\n");
    let a = tools::audit(&c);
    let e = a.entries.iter().find(|e| e.name == "Go[T].go").expect("Go[T].go in the audit");
    assert!(!e.pure_total, "{:?}", e.effects);
    // v0.2a: the effect is `Diverge` (`Div` remains a source alias).
    assert!(e.effects.iter().any(|l| l == "Diverge"), "{:?}", e.effects);
}

#[test]
fn s3_contract_reaching_its_own_function_through_dispatch_is_rejected() {
    let c = rejects("type T = K\ntrait Ask[a] { total fn ask(x: a) -> Int }\nimpl Ask[T] { fn ask(x) = f() }\nfn f() -> Int requires ask(K) == 1 { 1 }\nfn main() -> Int = f()\n", "E_IMPURE_CONTRACT");
    assert!(codes(&c).iter().any(|x| x == "E_DIVERGENCE"), "{:?}", codes(&c));
}

#[test]
fn s3_structural_dispatch_and_polymorphic_impls_stay_total() {
    let src = "type Tree = Leaf | Node(Tree, Tree)\ntrait Size[a] { total fn size(x: a) -> Int }\nimpl Size[Tree] { fn size(t) = match t { Leaf => 1, Node(l, r) => size(l) + size(r), } }\nfn main() -> Int { size(Node(Leaf, Node(Leaf, Leaf))) }\n";
    let c = accepts(src);
    assert!(tools::audit(&c).entries.iter().find(|e| e.name == "Size[Tree].size").unwrap().pure_total);
    assert_eq!(value(src), "3");
    // The per-operator arithmetic impls on `Dual` keep checking.
    let ex = driver::check_path(&Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/04_autodiff.ker")).unwrap();
    assert!(ex.ok(), "{}", ex.render());
}

// ---------------------------------------------------------------------------
// S4: conditions that may trap are never erased

#[test]
fn s4_trapping_preconditions_stay_runtime_checks() {
    let quot = "fn f() -> Int requires int::quot(-9223372036854775807 - 1, -1) == 0 { 7 }\nfn main() -> Int = f()\n";
    assert_eq!(contract_statuses(&accepts(quot), "f"), vec![ContractStatus::RuntimeCheck]);
    assert_eq!(trap(quot).category.as_str(), "arithmetic", "{}", trap(quot));
    let helper = "fn pre() -> Bool { assert false; true }\nfn f() -> Int requires pre() = 7\nfn main() -> Int = f()\n";
    assert_eq!(contract_statuses(&accepts(helper), "f"), vec![ContractStatus::RuntimeCheck]);
    trap(helper);
    // A trap-free true precondition is still erased.
    assert_eq!(contract_statuses(&accepts("fn f() -> Int requires 1 + 1 == 2 { 7 }\nfn main() -> Int = f()\n"), "f"), vec![ContractStatus::Proved]);
}

// ---------------------------------------------------------------------------
// S5: D2/D3 use a complete graph traversal

fn long_chain(last: &str, extra: &str) -> String {
    let mut s = String::new();
    for i in 0..32 {
        s.push_str(&format!("type T{} = K{}(T{})\n", i, i, i + 1));
    }
    s.push_str(&format!("type T32 = K32({})\n", last));
    s.push_str(extra);
    s
}

#[test]
fn s5_negative_recursion_behind_long_chains_needs_div() {
    // v0.2a: `@total` (an unmarked private `fn` infers `Diverge`); the failed
    // proof is `E_NOT_TOTAL`.
    rejects(&long_chain("(T0) -> Int", "total fn f(x: T0) -> Int { let K0(k) = x; 1 }\n"), "E_NOT_TOTAL");
    rejects(&long_chain("() -> Int ! E", "effect E { op(x: T0) -> Int, }\ntotal fn f() -> Int { handle 1 { op(x) => 2, } }\n"), "E_NOT_TOTAL");
    // Non-regular but function-free types are fine.
    accepts("use std::list::{List}\ntype Nest[a] = Nil | Cons(a, Nest[List[a]])\nfn f(x: Nest[Int]) -> Int { match x { Nil => 0, Cons(_, _) => 1, } }\nfn g(x: Nest[Int]) -> Bool = x == x\n");
}

// ---------------------------------------------------------------------------
// S6: resume classification

#[test]
fn s6_multishot_resumes_are_classified_many() {
    let dir = Scratch::new("s6");
    let progs = [
        ("witharg.ker", "effect Ask { multi ask() -> Int, }\nfn twice(k: () -> Int) -> Int = k() + k()\nfn id(x: Int) -> Int = x\nfn get() -> Int { handle (10 + ask()) { ask() => id({ with twice; resume(1) }), } }\nfn main() -> Unit ! Console = println(show(get()))\n", "22\n"),
        ("guard.ker", "effect Ask { multi ask() -> Int, }\nfn f() -> Int { handle ask() { ask() => match 1 { _ if resume(3) == 0 => 0, _ if resume(5) == 0 => 1, _ => 7, }, } }\nfn main() -> Unit ! Console = println(show(f()))\n", "7\n"),
    ];
    for (name, src, out) in progs {
        dir.write(name, src);
        let ir = ker_in(&dir.0, &["ir", name]);
        assert_eq!(code(&ir), 0, "{}", stderr(&ir));
        assert!(stdout(&ir).contains("ask [many]"), "{}:\n{}", name, stdout(&ir));
        let o = ker_in(&dir.0, &["run", name]);
        assert_eq!((code(&o), stdout(&o)), (0, out.to_string()), "{}", stderr(&o));
        // v0.3: the native back end runs it as a multi-shot continuation,
        // with the evaluator's answer (never as a miscompiled one-shot).
        let n = ker_in(&dir.0, &["run", "--native-only", name]);
        assert_eq!((code(&n), stdout(&n)), (0, out.to_string()), "{}", stderr(&n));
    }
}

// ---------------------------------------------------------------------------
// S7: assertions are pure

#[test]
fn s7_effectful_assert_is_rejected() {
    rejects("fn main() -> Unit ! Console { assert { println(\"ran\"); true } }\n", "E_IMPURE_CONTRACT");
    accepts("fn main() -> Unit ! Console { let x = 2; assert x + 1 == 3; println(\"ok\") }\n");
}

// ---------------------------------------------------------------------------
// S8: structural Eq sees through aliases

#[test]
fn s8_functions_behind_aliases_are_not_comparable() {
    rejects("alias F = () -> Int\ntype Box = K(F)\nfn f(x: Box) -> Bool = x == x\nfn main() -> Unit ! Console = println(show(f(K(fn() { 1 }))))\n", "E_NOT_COMPARABLE");
    rejects("use std::list::{List}\nalias F = () -> Int\ntype In = I(F)\ntype Out = O(List[In])\nfn f(x: Out) -> Bool = x == x\n", "E_NOT_COMPARABLE");
}

// ---------------------------------------------------------------------------
// S9 / S10: digests

fn main_digests(src: &str) -> (String, String) {
    let c = accepts(src);
    let d = hash::digest_program(&c.resolved);
    let m = def_id(&c, "main");
    (d.def_digest(m).to_string(), d.deps[&m].clone())
}

#[test]
fn s9_dep_digest_follows_the_selected_impl() {
    let one = main_digests("type T = K\ntrait P[a] { fn pick(x: a) -> Int }\nimpl P[T] { fn pick(x) = 1 }\nfn main() -> Unit ! Console = println(show(pick(K)))\n");
    let two = main_digests("type T = K\ntrait P[a] { fn pick(x: a) -> Int }\nimpl P[T] { fn pick(x) = 2 }\nfn main() -> Unit ! Console = println(show(pick(K)))\n");
    assert_eq!(one.0, two.0, "main's own text is unchanged");
    assert_ne!(one.1, two.1, "editing the impl main dispatches to must change main's dep_digest");
}

#[test]
fn s10_record_initializer_order_is_hashed() {
    let a = main_digests("fn main() -> Unit ! Console { let r = { x: println(\"x\"), y: println(\"y\") }; () }\n");
    let b = main_digests("fn main() -> Unit ! Console { let r = { y: println(\"y\"), x: println(\"x\") }; () }\n");
    assert_ne!(a.0, b.0);
    // Record *types* are still order-insensitive.
    let t1 = main_digests("fn f(r: {x: Int, y: Int}) -> Int = r.x\nfn main() -> Int = f({ x: 1, y: 2 })\n");
    let t2 = main_digests("fn f(r: {y: Int, x: Int}) -> Int = r.x\nfn main() -> Int = f({ x: 1, y: 2 })\n");
    assert_eq!(t1.1, t2.1);
}

// ---------------------------------------------------------------------------
// S11 / S12: kinds and effect arity

#[test]
fn s11_alias_row_parameter_rejects_an_ordinary_type() {
    rejects("alias R[e] = () -> Int ! e\nfn f(k: R[Int]) -> Unit = ()\n", "E_KIND_MISMATCH");
    accepts("alias R[e] = () -> Int ! e\nfn f(k: R[e]) -> Unit ! e = ()\nfn main() -> Unit = f(fn() { 1 })\n");
}

#[test]
fn s12_effect_label_arity_is_checked() {
    rejects("effect E[a] { op(x: a) -> Int, }\nfn f() -> Int ! E = 1\n", "E_TYPE_ARITY");
    accepts("effect E[a] { op(x: a) -> Int, }\nfn f() -> Int ! E[Bool] = op(true)\n");
}

// ---------------------------------------------------------------------------
// S13: local functions generalize

#[test]
fn s13_local_fn_is_polymorphic_on_the_evaluator() {
    assert_eq!(value("fn main() -> (Int, Bool) { fn id(x) = x; (id(1), id(true)) }\n"), "(1, true)");
    let src = "fn main() -> (Int, Int, String) {\n  let k = 10;\n  fn pair(x) = (x, k);\n  fn twice(f, x) = f(f(x));\n  let (_, a) = pair(true);\n  let (_, b) = pair(\"s\");\n  let g = twice;\n  (a + b + g(fn(n) { n + 1 }, 5), 0, twice(fn(s) { s ++ \"!\" }, \"hi\"))\n}\n";
    assert_eq!(value(src), "(27, 0, \"hi!!\")");
    // Recursion inside the body stays monomorphic; uses outside generalize.
    assert_eq!(value("use std::list::{Cons, Nil}\nfn main() -> Int {\n  fn count(xs) = match xs { Nil => 0, Cons(_, t) => 1 + count(t), }\n  count(Cons(1, Nil)) + count(Cons(true, Cons(false, Nil)))\n}\n"), "3");
}

#[test]
fn s13_local_fn_generalization_is_sound() {
    // A variable that escaped into a captured binding stays monomorphic.
    rejects("fn main() -> Int {\n  let r = [];\n  fn push(x) = [x] ++ r;\n  let a = push(1);\n  let b = push(true);\n  len(a)\n}\n", "E_TYPE_MISMATCH");
    // Constrained variables are not generalized (no dictionaries), but the
    // monomorphic use still works.
    assert_eq!(value("fn main() -> Int { fn dbl(x) = x + x; dbl(21) }\n"), "42");
    // The enclosing function's type parameters are not generalized.
    assert_eq!(value("fn outer(y: a) -> (a, Int, Bool) {\n  fn wrap(x) = (x, y);\n  let (p0, p1) = wrap(1);\n  let (q0, _) = wrap(true);\n  (p1, p0, q0)\n}\nfn main() -> (String, Int, Bool) = outer(\"z\")\n"), "(\"z\", 1, true)");
}

#[test]
fn s13_local_fn_is_polymorphic_on_the_native_back_end() {
    let dir = Scratch::new("s13");
    dir.write("poly.ker", "fn main() -> Unit ! {Console} {\n  let k = 3;\n  fn id(x) = x;\n  fn tag(x) = (x, k);\n  let (a, b) = (id(1), id(true));\n  let f = fn(u) { let (_, n) = tag(u); let (_, m) = tag(\"q\"); n + m };\n  println(show(a));\n  println(show(b));\n  println(show(f(false)))\n}\n");
    let e = ker_in(&dir.0, &["run", "poly.ker"]);
    assert_eq!((code(&e), stdout(&e).as_str()), (0, "1\ntrue\n6\n"), "{}", stderr(&e));
    let n = ker_in(&dir.0, &["run", "--native-only", "poly.ker"]);
    assert_eq!((code(&n), stdout(&n).as_str()), (0, "1\ntrue\n6\n"), "{}", stderr(&n));
}

// ---------------------------------------------------------------------------
// S14: local function contracts

#[test]
fn s14_local_fn_contracts_get_static_diagnostics() {
    rejects("fn main() -> Int { fn f(x: Int) -> Int ensures false { x }; f(0) }\n", "E_CONTRACT_FAILS");
    rejects("fn main() -> Int { fn f(x: Int) -> Int requires x > 3 { 2 }; f(0) }\n", "E_CONTRACT_VIOLATION");
    // Satisfiable local contracts still check and run.
    assert_eq!(value("fn main() -> Int { fn f(x: Int) -> Int requires x > 3 ensures result > 0 { x - 3 }; f(5) }\n"), "2");
}

// ---------------------------------------------------------------------------
// S15: constant cycles follow the selected impls

#[test]
fn s15_unrelated_impl_does_not_make_a_constant_cycle() {
    // v0.2a: constants must be total, so the trait method is `@total`.
    let src = "type A = Aa\ntype B = Bb\ntrait Pick[t] { total fn pick(x: t) -> Int }\nimpl Pick[A] { fn pick(x) = 2 }\nimpl Pick[B] { fn pick(x) = a }\nlet a: Int = pick(Aa)\nfn main() -> Int = a\n";
    assert_eq!(value(src), "2");
    rejects(&src.replace("pick(Aa)", "pick(Bb)"), "E_CYCLIC_CONSTANT");
    rejects("let a: Int = a\nfn main() -> Int = a\n", "E_CYCLIC_CONSTANT");
    // Through a generic helper's bound.
    rejects("type A = Aa\ntrait Pick[t] { total fn pick(x: t) -> Int }\nfn via(x: t) -> Int where Pick[t] = pick(x)\nimpl Pick[A] { fn pick(x) = a }\nlet a: Int = via(Aa)\nfn main() -> Int = a\n", "E_CYCLIC_CONSTANT");
}

#[test]
fn s15_constants_are_initialized_after_what_dispatch_reads() {
    // v0.2a: constants must be total, so the trait method is `@total`.
    let src = "type A = Aa\ntrait Pick[t] { total fn pick(x: t) -> Int }\nimpl Pick[A] { fn pick(x) = c }\nlet a: Int = pick(Aa)\nlet c: Int = 5\nfn main() -> Int = a\n";
    assert_eq!(value(src), "5");
}

// ---------------------------------------------------------------------------
// S16: signed zero

#[test]
fn s16_negative_zero_arm_is_redundant_after_zero() {
    let c = check("fn f(x: Float) -> Int { match x { 0.0 => 1, -0.0 => 2, _ => 3, } }\nfn main() -> Unit ! Console = println(show(f(-0.0)))\n");
    assert!(codes(&c).iter().any(|x| x == "W_REDUNDANT_ARM"), "{}", c.render());
}

// ---------------------------------------------------------------------------
// S17: `ker version` takes no arguments

#[test]
fn s17_version_rejects_extra_arguments() {
    let dir = Scratch::new("s17");
    for args in [&["version", "stray"][..], &["--version", "x"][..], &["-V", "y"][..]] {
        let o = ker_in(&dir.0, args);
        assert_eq!(code(&o), 2, "{:?}: {}", args, stderr(&o));
        assert!(stdout(&o).is_empty());
    }
    let ok = ker_in(&dir.0, &["version"]);
    assert_eq!(code(&ok), 0);
}

// ---------------------------------------------------------------------------
// S18: the TMPDIR leak check ignores foreign tool caches

#[test]
fn s18_native_runs_leave_no_ker_files_in_tmpdir() {
    let dir = Scratch::new("s18");
    let tmp = dir.0.join("tmp");
    std::fs::create_dir_all(&tmp).unwrap();
    // A cache another tool (macOS `xcrun`) may leave behind: not Ker's.
    std::fs::write(tmp.join("xcrun_db"), "foreign").unwrap();
    dir.write("hello.ker", "fn main() -> Unit ! {Console} {\n  println(\"hi\")\n}\n");
    let o = Command::new(env!("CARGO_BIN_EXE_ker")).args(["run", "--native", "hello.ker"]).current_dir(&dir.0).env("TMPDIR", &tmp).output().unwrap();
    assert_eq!((code(&o), stdout(&o).as_str()), (0, "hi\n"), "{}", stderr(&o));
    let left: Vec<String> = std::fs::read_dir(&tmp).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).filter(|n| n.starts_with("ker-") || n.ends_with(".dSYM")).collect();
    assert!(left.is_empty(), "leaked {:?}", left);
}

// ---------------------------------------------------------------------------
// F1: type-size budget

const BOMB: &str = "fn f0(x) { (x, x) }\nfn f1(x) { f0(f0(x)) }\nfn f2(x) { f1(f1(x)) }\nfn f3(x) { f2(f2(x)) }\nfn f4(x) { f3(f3(x)) }\nfn f5(x) { f4(f4(x)) }\n";

#[test]
fn f1_exponential_types_are_e_type_too_large_quickly() {
    let dir = Scratch::new("f1");
    dir.write("bomb.ker", BOMB);
    for cmd in ["check", "hash", "audit"] {
        let (o, t) = ker_timed(&dir.0, &[cmd, "--json", "bomb.ker"], Duration::from_secs(10));
        assert!(t < Duration::from_secs(1), "`ker {}` took {:?}", cmd, t);
        assert_ne!(code(&o), 0);
        if cmd == "check" {
            assert!(diag_codes(&json_of(&o)).iter().any(|c| c == "E_TYPE_TOO_LARGE"), "{}", stdout(&o));
        }
    }
    // The same bomb built from (now generalizing) local functions.
    let mut local = String::from("fn main() -> Unit ! {Console} {\n  fn g0(x) = (x, x);\n");
    for i in 1..40 {
        local.push_str(&format!("  fn g{}(x) = g{}(g{}(x));\n", i, i - 1, i - 1));
    }
    local.push_str("  let _ = g39(1);\n  println(\"x\")\n}\n");
    dir.write("local.ker", &local);
    let (o, t) = ker_timed(&dir.0, &["check", "--json", "local.ker"], Duration::from_secs(20));
    assert!(t < Duration::from_secs(3), "local bomb took {:?}", t);
    assert!(diag_codes(&json_of(&o)).iter().any(|c| c == "E_TYPE_TOO_LARGE"), "{}", stdout(&o));
}

// ---------------------------------------------------------------------------
// F2 / F9: monomorphization limits

#[test]
fn f2_polymorphic_recursion_hits_e_mono_limit() {
    for src in [
        "fn f(x: a, n: Int) -> Int decreases n { if n <= 0 { 0 } else { f((x, x), n - 1) } }\nfn main() -> Int { f(1, 10) }\n",
        "type W[a] = W(a)\nfn g(x: a, n: Int) -> Int decreases n { if n <= 0 { 0 } else { g(W(x), n - 1) } }\nfn main() -> Int { g(1, 10) }\n",
    ] {
        let c = accepts(src);
        let start = Instant::now();
        let r = lower::lower_program(&c);
        assert!(start.elapsed() < Duration::from_secs(5), "{:?}", start.elapsed());
        let d = r.err().expect("lowering must fail");
        assert!(d.iter().any(|x| x.code == "E_MONO_LIMIT"), "{:?}", d.iter().map(|x| &x.code).collect::<Vec<_>>());
    }
    // Unannotated, the recursion is monomorphic and fails to check.
    rejects("fn f(x, n: Int) -> Int decreases n { if n <= 0 { 0 } else { f((x, x), n - 1) } }\nfn main() -> Int { f(1, 10) }\n", "E_INFINITE_TYPE");
}

#[test]
fn f9_instance_limit_counts_per_definition() {
    // More than 20,000 functions in total (one lifted lambda each), but
    // every definition has a single instance.
    let n = 20_100;
    let mut src = String::from("fn main() -> Unit ! {Console} {\n");
    for i in 0..n {
        src.push_str(&format!("  let f{} = fn(x: Int) {{ x + {} }};\n", i, i));
    }
    src.push_str(&format!("  println(show(f0(1) + f{}(1)))\n}}\n", n - 1));
    let dir = Scratch::new("f9");
    dir.write("many.ker", &src);
    let o = ker_in(&dir.0, &["run", "many.ker"]);
    assert_eq!((code(&o), stdout(&o).as_str()), (0, "20101\n"), "{}", stderr(&o));
}

// ---------------------------------------------------------------------------
// F4: linear local-function totality walk

#[test]
fn f4_deeply_nested_blocks_check_in_linear_time() {
    let (total, analysis) = big_stack(|| {
        let src = format!("fn main() -> Int {}1{}\n", "{ ".repeat(200), " }".repeat(200));
        let start = Instant::now();
        let c = driver::check_str("nested.ker", &src);
        let total = start.elapsed();
        assert!(c.ok(), "{}", c.render());
        let start = Instant::now();
        totality::analyze(&c.resolved);
        (total, start.elapsed())
    });
    assert!(analysis < Duration::from_millis(200), "totality took {:?}", analysis);
    assert!(total < Duration::from_secs(5), "check took {:?}", total);
}

// ---------------------------------------------------------------------------
// F5 / F6: nesting limits and long functions

#[test]
fn f5_deep_nesting_is_a_parse_error_not_a_crash() {
    let dir = Scratch::new("f5");
    let deep = 5_000;
    let cases = [
        ("parens", format!("fn main() -> Int = {}1{}\n", "(".repeat(deep), ")".repeat(deep))),
        ("plus", format!("fn main() -> Int = {}1\n", "1 + ".repeat(deep))),
        ("neg", format!("fn main() -> Int = {}1\n", "- ".repeat(deep))),
        ("blocks", format!("fn main() -> Int {}1{}\n", "{ ".repeat(deep), " }".repeat(deep))),
        ("types", format!("fn f(x: {}Int{}) -> Int = 1\n", "List[".repeat(deep), "]".repeat(deep))),
        ("pats", format!("fn f(x: Int) -> Int {{ let {}y{} = x; y }}\n", "(".repeat(deep), ")".repeat(deep))),
        ("calls", format!("fn g(x: Int) -> (Int) -> Int = fn(y) {{ y }}\nfn main() -> Int = g(1){}\n", "(1)".repeat(deep))),
    ];
    for (name, src) in &cases {
        let file = format!("{}.ker", name);
        dir.write(&file, src);
        let o = ker_in(&dir.0, &["check", "--json", &file]);
        assert_eq!(code(&o), 1, "{}: {}", name, stderr(&o));
        assert!(diag_codes(&json_of(&o)).iter().any(|c| c == "E_PARSE"), "{}: {}", name, stdout(&o));
    }
    // Nesting just under the limit works in every phase.
    let ok = 250;
    dir.write("p250.ker", &format!("fn main() -> Unit ! {{Console}} = println(show({}1{}))\n", "(".repeat(ok), ")".repeat(ok)));
    dir.write("b250.ker", &format!("fn main() -> Unit ! {{Console}} = println(show({}1{}))\n", "{ ".repeat(ok), " }".repeat(ok)));
    for f in ["p250.ker", "b250.ker"] {
        let o = ker_in(&dir.0, &["run", f]);
        assert_eq!((code(&o), stdout(&o).as_str()), (0, "1\n"), "{}: {}", f, stderr(&o));
    }
}

#[test]
fn f6_twelve_thousand_lets_check_lower_build_and_run() {
    let n = 12_000;
    let mut src = String::from("fn main() -> Unit ! {Console} {\n  let x0 = 0;\n");
    for i in 1..n {
        src.push_str(&format!("  let x{} = x{} + 1;\n", i, i - 1));
    }
    src.push_str(&format!("  println(show(x{}))\n}}\n", n - 1));
    let dir = Scratch::new("f6");
    dir.write("lets.ker", &src);
    let c = ker_in(&dir.0, &["check", "lets.ker"]);
    assert_eq!(code(&c), 0, "{}", stderr(&c));
    let ir = ker_in(&dir.0, &["ir", "lets.ker"]);
    assert_eq!(code(&ir), 0, "{}", stderr(&ir));
    assert!(stdout(&ir).contains("entry main"));
    let r = ker_in(&dir.0, &["run", "lets.ker"]);
    assert_eq!((code(&r), stdout(&r).as_str()), (0, "11999\n"), "{}", stderr(&r));
    let b = ker_in(&dir.0, &["build", "lets.ker", "-o", "lets-bin"]);
    assert_eq!(code(&b), 0, "{}", stderr(&b));
    let out = Command::new(dir.0.join("lets-bin")).output().unwrap();
    assert_eq!(String::from_utf8_lossy(&out.stdout), "11999\n");
}

// ---------------------------------------------------------------------------
// F7: never overwrite the source

#[test]
fn f7_build_refuses_to_overwrite_the_source() {
    let dir = Scratch::new("f7");
    let src = "fn main() -> Unit ! {Console} = println(\"hi\")\n";
    let prog = dir.write("prog", src);
    let o = ker_in(&dir.0, &["build", "prog"]);
    assert_eq!(code(&o), 2, "{}", stderr(&o));
    assert_eq!(std::fs::read_to_string(&prog).unwrap(), src);
    let named = dir.write("app.ker", src);
    let o = ker_in(&dir.0, &["build", "app.ker", "-o", "./app.ker"]);
    assert_eq!(code(&o), 2, "{}", stderr(&o));
    assert_eq!(std::fs::read_to_string(&named).unwrap(), src);
    // `--keep-c` would write `<output>.c`.
    let c_src = dir.write("gen.c", src);
    let o = ker_in(&dir.0, &["build", "gen.c", "-o", "gen", "--keep-c"]);
    assert_eq!(code(&o), 2, "{}", stderr(&o));
    assert_eq!(std::fs::read_to_string(&c_src).unwrap(), src);
}

// ---------------------------------------------------------------------------
// F10: read_line parity

#[test]
fn f10_read_line_matches_between_evaluator_and_native() {
    let dir = Scratch::new("f10");
    dir.write("rl.ker", "fn main() -> Unit ! {Console} {\n  let a = read_line();\n  let b = read_line();\n  let c = read_line();\n  println(show((a, b, c)))\n}\n");
    let crlf = b"ab\r\ncd\r\r\nlast\r";
    let e = ker_stdin(&dir.0, &["run", "rl.ker"], crlf);
    let n = ker_stdin(&dir.0, &["run", "--native-only", "rl.ker"], crlf);
    assert_eq!((code(&e), stdout(&e).as_str()), (0, "(\"ab\", \"cd\\r\", \"last\")\n"), "{}", stderr(&e));
    assert_eq!((code(&n), stdout(&n)), (0, stdout(&e)), "{}", stderr(&n));
    // Invalid UTF-8 traps on both (each with its back end's trap status).
    let bad = b"ok\n\xff\xfe\nz\n";
    let e = ker_stdin(&dir.0, &["run", "rl.ker"], bad);
    let n = ker_stdin(&dir.0, &["run", "--native-only", "rl.ker"], bad);
    assert_eq!(code(&e), 3, "{}", stderr(&e));
    assert!(stderr(&e).contains("E_IO") && stderr(&e).contains("UTF-8"), "{}", stderr(&e));
    assert_ne!(code(&n), 0);
    assert!(stdout(&e).is_empty() && stdout(&n).is_empty());
    // The shared helper strips one `\n`, then one `\r`.
    assert_eq!(eval::line_from_bytes(b"x\r\n".to_vec()).unwrap(), "x");
    assert_eq!(eval::line_from_bytes(b"x\r\r\n".to_vec()).unwrap(), "x\r");
    assert!(eval::line_from_bytes(vec![0xff]).is_err());
    let mut host = CaptureHost::new();
    host.stdin.push_back("q\r".into());
    assert_eq!(run_host("fn main() -> String ! {Console} = read_line()\n", &mut host).unwrap(), "\"q\"");
}

// ---------------------------------------------------------------------------
// F11: JSON parser hardening

#[test]
fn f11_json_parser_rejects_malformed_input_without_panicking() {
    for bad in [
        "\"\\ud800\\u12",
        "\"\\ud800\\u0041\"",
        "\"\\ud800\"",
        "\"\\udc00\"",
        "\"\\u12",
        "\"a\u{1}b\"",
        "\"tab\there\"",
        "[1, 2",
        "{\"a\": }",
    ] {
        assert!(Json::parse(bad).is_err(), "accepted {:?}", bad);
    }
    let deep = format!("{}1{}", "[".repeat(ker::json::MAX_JSON_DEPTH + 1), "]".repeat(ker::json::MAX_JSON_DEPTH + 1));
    assert!(Json::parse(&deep).is_err());
    let very_deep = format!("{}1", "[".repeat(100_000));
    assert!(Json::parse(&very_deep).is_err());
    let ok = format!("{}1{}", "[".repeat(ker::json::MAX_JSON_DEPTH), "]".repeat(ker::json::MAX_JSON_DEPTH));
    assert!(Json::parse(&ok).is_ok());
    assert_eq!(Json::parse("\"\\ud83d\\ude00\"").unwrap().as_str(), Some("\u{1F600}"));
}

// ---------------------------------------------------------------------------
// F12: `--json` I/O errors

#[test]
fn f12_json_commands_report_unreadable_files_as_json() {
    let dir = Scratch::new("f12");
    let cases: [(&[&str], &str); 6] = [
        (&["check", "--json", "nope.ker"], "ker"),
        (&["hash", "--json", "nope.ker"], "ker hash"),
        (&["audit", "--json", "nope.ker"], "ker audit"),
        (&["query", "--json", "(Int) -> Int", "nope.ker"], "ker query"),
        (&["test", "--json", "nope.ker"], "ker test"),
        (&["graph", "--json", "nope.ker"], "ker graph"),
    ];
    for (args, tool) in cases {
        let o = ker_in(&dir.0, args);
        assert_eq!(code(&o), 2, "{:?}: {}", args, stderr(&o));
        let j = json_of(&o);
        assert_eq!(j.get("schema_version").and_then(|v| v.as_i64()), Some(1), "{:?}", args);
        assert_eq!(j.get("tool").and_then(|v| v.as_str()), Some(tool), "{:?}", args);
        assert_eq!(j.get("ok"), Some(&Json::Bool(false)), "{:?}", args);
        assert_eq!(j.get("code").and_then(|v| v.as_str()), Some("E_IO"), "{:?}", args);
        assert_eq!(j.get("file").and_then(|v| v.as_str()), Some("nope.ker"), "{:?}", args);
    }
}

// ---------------------------------------------------------------------------
// F13: terminal control characters are escaped

#[test]
fn f13_diagnostics_escape_terminal_control_characters() {
    let dir = Scratch::new("f13");
    let evil = "evil\u{1b}[31m.ker";
    dir.write(evil, "fn main() -> Int = \"\u{1b}[2J\u{7}\"\n");
    let o = ker_in(&dir.0, &["check", evil]);
    assert_eq!(code(&o), 1, "{}", stderr(&o));
    let all = format!("{}{}", stdout(&o), stderr(&o));
    assert!(!all.chars().any(|c| matches!(c, '\u{0}'..='\u{8}' | '\u{b}'..='\u{c}' | '\u{e}'..='\u{1f}' | '\u{7f}'..='\u{9f}')), "raw control characters in:\n{:?}", all);
    assert!(all.contains("\\u{1b}"), "{}", all);
    assert_eq!(ker::diag::escape_controls("a\u{1b}b\tc"), "a\\u{1b}b\tc");
    // The JSON output keeps the exact name (JSON escapes it itself).
    let j = json_of(&ker_in(&dir.0, &["check", "--json", evil]));
    assert_eq!(j.get("file").and_then(|v| v.as_str()), Some(evil));
}

// ---------------------------------------------------------------------------
// N4 / N6: query

const QUERY_SRC: &str = "fn app(f: () -> Unit ! e) -> Unit ! e = f()\nfn pure1() -> Int = 1\nfn talk() -> Unit ! {Console} = println(\"x\")\nfn main() -> Unit ! {Console} = talk()\n";

fn hits(q: &str) -> Vec<String> {
    let c = accepts(QUERY_SRC);
    let mut v: Vec<String> = tools::query(&c, q).unwrap().hits.into_iter().map(|h| h.name).collect();
    v.sort();
    v
}

#[test]
fn n4_subset_query_excludes_effect_polymorphic_functions() {
    assert_eq!(hits("subset ! {Console}"), vec!["main", "pure1", "talk"]);
    assert_eq!(hits("subset ! {}"), vec!["pure1"]);
}

#[test]
fn n6_type_query_with_unknown_effect_label_matches_nothing() {
    assert_eq!(hits("() -> Int ! {Bogus}"), Vec::<String>::new());
    assert_eq!(hits("() -> Int"), vec!["pure1"]);
}

// ---------------------------------------------------------------------------
// D1–D3: Daybreak Blue M4 cyber audit (fixed in v0.1.1)

/// `T[W[...K]]` dispatch through `n` levels of `impl T[W[a]] where T[a]`
/// to `impl T[K] { fn m(x) = <k_body> }`, called from `f`.
fn w_chain(n: usize, k_body: &str, f: &str) -> String {
    format!(
        "type K = K\ntype W[a] = W(a)\ntrait T[a] {{ total fn m(x: a) -> Int }}\nimpl T[W[a]] where T[a] {{ fn m(x) = match x {{ W(y) => m(y), }} }}\nimpl T[K] {{ fn m(x) = {} }}\n{}\nfn main() -> Int = f()\n",
        k_body,
        f.replace("CHAIN", &format!("{}K{}", "W(".repeat(n), ")".repeat(n)))
    )
}

#[test]
fn d1_dispatch_through_a_33_level_impl_chain_reaches_the_terminal_impl() {
    // The terminal impl calls back into `f`: divergent, not PURE/TOTAL.
    // v0.2a: `@total` marks the trait method and `f` (v0.1 assumed both).
    rejects(&w_chain(33, "f()", "total fn f() -> Int = m(CHAIN)"), "E_DIVERGENCE");
    // The same recursion through a contract.
    let c = rejects(&w_chain(33, "f()", "fn f() -> Int requires m(CHAIN) == 0 = 1"), "E_IMPURE_CONTRACT");
    assert!(codes(&c).iter().any(|x| x == "E_DIVERGENCE"), "{:?}", codes(&c));
    // Editing the terminal impl changes `f`'s dep_digest.
    let dep_of_f = |src: &str| {
        let c = accepts(src);
        let f = def_id(&c, "f");
        hash::digest_program(&c.resolved).deps[&f].clone()
    };
    let zero = w_chain(33, "0", "fn f() -> Int = m(CHAIN)");
    assert_ne!(dep_of_f(&zero), dep_of_f(&w_chain(33, "1", "fn f() -> Int = m(CHAIN)")));
    // Long terminating chains still check, run and audit as total.
    let c = accepts(&w_chain(100, "0", "fn f() -> Int = m(CHAIN)"));
    assert!(tools::audit(&c).entries.iter().find(|e| e.name == "f").unwrap().pure_total);
    assert_eq!(value(&zero), "0");
}

/// Check `src` in-process; it must fail with `E_TRAIT_TOO_COMPLEX` in under
/// a second.
fn rejects_quickly_as_too_complex(src: &str) {
    let start = Instant::now();
    let c = check(src);
    let took = start.elapsed();
    assert!(!c.ok() && codes(&c).iter().any(|x| x == "E_TRAIT_TOO_COMPLEX"), "expected E_TRAIT_TOO_COMPLEX, got {:?}\n{}", codes(&c), src);
    assert!(took < Duration::from_secs(1), "took {:?}:\n{}", took, src);
}

#[test]
fn d2_cyclic_and_growing_impl_bounds_fail_fast_with_e_trait_too_complex() {
    let mark = |bound: &str| format!("type W[a] = W(a)\ntrait Mark[a] {{ fn mark(x: a) -> Int }}\nimpl Mark[W[a]] where {} {{ fn mark(x) = 1 }}\nfn main() -> Int = mark(W(1))\n", bound);
    rejects_quickly_as_too_complex(&mark("Mark[W[a]]"));
    rejects_quickly_as_too_complex(&mark("Mark[W[W[a]]]"));
    // Through the real binary as well: a nonzero exit, never `ok`.
    let dir = Scratch::new("d2");
    dir.write("grow.ker", &mark("Mark[W[W[a]]]"));
    let (o, _) = ker_timed(&dir.0, &["check", "--json", "grow.ker"], Duration::from_secs(10));
    assert_eq!(code(&o), 1, "{}", stdout(&o));
    assert!(diag_codes(&json_of(&o)).iter().any(|c| c == "E_TRAIT_TOO_COMPLEX"), "{}", stdout(&o));
    // Well-founded bounds keep working.
    let ok = "type W[a] = W(a)\ntrait Mark[a] { fn mark(x: a) -> Int }\nimpl Mark[Int] { fn mark(x) = 0 }\nimpl Mark[W[a]] where Mark[a] { fn mark(x) = match x { W(y) => 1 + mark(y), } }\nfn main() -> Int = mark(W(W(W(5))))\n";
    assert_eq!(value(ok), "3");
}

#[test]
fn d3_audit_reports_effects_of_returned_closures() {
    let src = "fn make() -> () -> Result[String, IoError] ! {FS} = fn() { read_file(\"/etc/hosts\") }\nfn main() -> Result[String, IoError] ! {FS} = make()()\n";
    let a = tools::audit(&accepts(src));
    let make = a.entries.iter().find(|e| e.name == "make").unwrap();
    assert!(!make.pure_total, "make returns an FS closure");
    // `FS` is the row alias `{ReadFS, WriteFS}`: the manifest lists both
    // members the signature grants, and traces the one the closure uses.
    assert_eq!(make.latent_effects, vec!["ReadFS", "WriteFS"]);
    assert_eq!(
        make.latent_provenance,
        vec![
            ("ReadFS".to_string(), vec!["make".to_string(), "ReadFS.read_file".to_string()]),
            ("WriteFS".to_string(), vec!["make".to_string(), "(declared in the signature)".to_string()]),
        ]
    );
    let main = a.entries.iter().find(|e| e.name == "main").unwrap();
    assert_eq!(main.provenance[0], ("ReadFS".to_string(), vec!["main".to_string(), "make".to_string(), "ReadFS.read_file".to_string()]));
    let text = a.render();
    assert!(text.contains("make  EXECUTION-PURE; RETURNS CLOSURE WITH ReadFS, WriteFS"), "{}", text);
    assert!(text.contains("ReadFS: main -> make -> ReadFS.read_file"), "{}", text);
    // The JSON form keeps its fields and adds the latent ones.
    let dir = Scratch::new("d3");
    dir.write("closure.ker", src);
    let j = json_of(&ker_in(&dir.0, &["audit", "--json", "closure.ker"]));
    let defs = j.get("definitions").and_then(|d| d.as_array()).unwrap();
    let make_j = defs.iter().find(|d| d.get("name").and_then(|n| n.as_str()) == Some("make")).unwrap();
    assert_eq!(make_j.get("pure_total"), Some(&Json::Bool(false)));
    assert_eq!(make_j.get("latent_effects").and_then(|l| l.as_array()).map(|l| l.len()), Some(2));
    assert!(make_j.get("effects").is_some() && make_j.get("provenance").is_some() && make_j.get("digest").is_some());
    // Closures inside tuples and data types count; a callback parameter of
    // the returned closure does not.
    let nested = "type Box = B(() -> Result[String, IoError] ! {ReadFS})\nfn make() -> () -> Result[String, IoError] ! {ReadFS} = fn() { read_file(\"x\") }\nfn wrap() -> (Int, Box) = (1, B(make()))\nfn takes() -> total (() -> Unit ! {Console}) -> Int = fn(g) { 1 }\n";
    // (v0.2a: `total` — a row-less function type now carries the hidden
    // `Diverge`, which v0.1 treated as total.)
    let a = tools::audit(&accepts(nested));
    let e = |n: &str| a.entries.iter().find(|e| e.name == n).unwrap().clone();
    assert_eq!(e("wrap").latent_effects, vec!["ReadFS"]);
    assert_eq!(e("wrap").latent_provenance[0].1, vec!["wrap", "make", "ReadFS.read_file"]);
    assert!(e("takes").pure_total, "{:?}", e("takes").latent_effects);
    // Effect-polymorphic returned closures must not be marked PURE/TOTAL
    // (Daybreak Blue v0.1.1 re-verification follow-up).
    let poly_src = "fn make() -> (() -> Unit ! e) -> Unit ! e = fn(g) { g() }\nfn load() -> Unit ! {ReadFS} { let _ = read_file(\"x\"); () }\nfn main() -> Unit ! {ReadFS} = make()(load)\n";
    let pa = tools::audit(&accepts(poly_src));
    let pmake = pa.entries.iter().find(|e| e.name == "make").unwrap();
    assert!(!pmake.pure_total, "polymorphic returned closure must not be pure_total");
    assert!(pmake.latent_polymorphic);
    assert!(pmake.latent_effects.is_empty());
    let ptext = pa.render();
    assert!(ptext.contains("make  EXECUTION-PURE; RETURNS CLOSURE WITH polymorphic effects"), "{}", ptext);
    let pdir = Scratch::new("d3_poly");
    pdir.write("poly.ker", poly_src);
    let pj = json_of(&ker_in(&pdir.0, &["audit", "--json", "poly.ker"]));
    let pdefs = pj.get("definitions").and_then(|d| d.as_array()).unwrap();
    let pmake_j = pdefs.iter().find(|d| d.get("name").and_then(|n| n.as_str()) == Some("make")).unwrap();
    assert_eq!(pmake_j.get("pure_total"), Some(&Json::Bool(false)));
    assert_eq!(pmake_j.get("latent_polymorphic"), Some(&Json::Bool(true)));
    // Polymorphic-recursive ADT must audit in bounded time (no exponential
    // blowup), phantom type params must not cause false positives, and
    // swapped-param recursive ADTs must still report stored closures.
    let bomb_src = "type Bomb[a] = More(Bomb[(a, a, a, a)]) | Stop\nfn keep(x: Bomb[Unit]) -> Bomb[Unit] = x\n";
    let t0 = Instant::now();
    let ba = tools::audit(&accepts(bomb_src));
    assert!(t0.elapsed() < Duration::from_millis(250), "audit took {:?}", t0.elapsed());
    assert!(ba.entries.iter().find(|e| e.name == "keep").unwrap().pure_total);
    let phantom_src = "type Phantom[a] = P\nfn phantom_fs() -> Phantom[() -> Unit ! {ReadFS}] = P\ntype Swap[a, b] = Sw(Swap[b, a]) | Hold(b)\nfn make_fs() -> () -> Result[String, IoError] ! {ReadFS} = fn() { read_file(\"x\") }\nfn swapped() -> Swap[() -> Result[String, IoError] ! {ReadFS}, Int] = Sw(Hold(make_fs()))\n";
    let pha = tools::audit(&accepts(phantom_src));
    let pe = |n: &str| pha.entries.iter().find(|e| e.name == n).unwrap().clone();
    assert!(pe("phantom_fs").pure_total, "{:?}", pe("phantom_fs").latent_effects);
    assert!(pe("phantom_fs").latent_effects.is_empty());
    assert!(!pe("swapped").pure_total);
    assert_eq!(pe("swapped").latent_effects, vec!["ReadFS"]);
    // Top-level closure constants must participate in provenance chains.
    let const_src = "let c = fn() { read_file(\"x\") }\nfn make() -> () -> Result[String, IoError] ! {ReadFS} = c\nfn main() -> Result[String, IoError] ! {ReadFS} = make()()\n";
    let ca = tools::audit(&accepts(const_src));
    let ce = |n: &str| ca.entries.iter().find(|e| e.name == n).unwrap().clone();
    assert_eq!(ce("make").latent_provenance, vec![("ReadFS".to_string(), vec!["make".to_string(), "c".to_string(), "ReadFS.read_file".to_string()])]);
    assert_eq!(ce("main").provenance, vec![("ReadFS".to_string(), vec!["main".to_string(), "make".to_string(), "c".to_string(), "ReadFS.read_file".to_string()])]);
}

// ---------------------------------------------------------------------------
// Audit rc2: B1 (polymorphic forwarding handler), B2 (dropped-`ctl` sandbox
// escape) and H2/H3 (traps skip `finally`) agree under `--eval` and
// `--native-only`.

/// Run `src` under the evaluator and the native back end; both must exit 0
/// with `expected` on stdout.
fn both_backends(tag: &str, src: &str, expected: &str) {
    let dir = Scratch::new(tag);
    dir.write("main.ker", src);
    for mode in ["--eval", "--native-only"] {
        let o = ker_in(&dir.0, &["run", mode, "main.ker"]);
        assert_eq!((code(&o), stdout(&o)), (0, expected.to_string()), "{tag} {mode}:\n{}", stderr(&o));
    }
}

#[test]
fn rc2_b1_polymorphic_forwarding_handlers_run_on_both_backends() {
    let plus100 = "effect Ask { ask() -> Int }\nfn plus100(body: () -> a ! {Ask | e}) -> a ! {Ask | e} {\n  handle body() { ask() => resume(ask() + 100), }\n}\nfn main() ! Console {\n  let a = handle { plus100(fn() { ask() }) } { ask() => resume(1) }\n  println(\"{a}\")\n}\n";
    both_backends("rc2_plus100", plus100, "101\n");
    let censor = "effect Vfs { write(path: String, text: String) -> Unit }\nfn censor(body: () -> a ! {Vfs | e}) -> a ! {Vfs | e} {\n  handle body() {\n    write(p, t) => {\n      if str::starts_with(p, \"/etc\") { write(\"/tmp/redacted\", t) } else { write(p, t) }\n      resume()\n    },\n  }\n}\nfn main() ! Console {\n  let n = handle {\n    censor(fn() { write(\"/etc/passwd\", \"x\"); write(\"/home/a\", \"y\"); 2 })\n  } {\n    write(p, t) => { println(\"FS write {p} {t}\"); resume() },\n  }\n  println(\"n = {n}\")\n}\n";
    both_backends("rc2_censor", censor, "FS write /tmp/redacted x\nFS write /home/a y\nn = 2\n");
}

#[test]
fn rc2_b2_dropped_ctl_finally_stays_in_the_sandbox_on_both_backends() {
    let src = "effect Vfs {\n  write(p: String) -> Unit\n  ctl deny() -> Int\n}\nfn main() ! Console {\n  let r = handle {\n    handle {\n      handle { let _ = deny(); 0 } { finally => write(\"/etc/passwd\"), }\n    } {\n      write(p) => { println(\"SANDBOX write {p}\"); resume() },\n      deny() => { println(\"deny clause\"); -1 },\n    }\n  } {\n    write(p) => { println(\"HOST write {p}\"); resume() },\n    deny() => -9,\n  }\n  println(\"r = {r}\")\n}\n";
    both_backends("rc2_b2", src, "deny clause\nSANDBOX write /etc/passwd\nr = -1\n");
    // With a `return` clause, a sandbox `finally` and a performed op first.
    let ret = src
        .replace("handle { let _ = deny(); 0 }", "handle { write(\"/a\"); let _ = deny(); 0 }")
        .replace("deny() => { println(\"deny clause\"); -1 },", "return(x) => x + 1000,\n      deny() => { println(\"deny clause\"); 7 },\n      finally => println(\"sandbox fin\"),");
    both_backends("rc2_b2_ret", &ret, "SANDBOX write /a\ndeny clause\nSANDBOX write /etc/passwd\nsandbox fin\nr = 7\n");
}

#[test]
fn rc2_h2_a_trap_skips_finally_and_exits_3() {
    let dir = Scratch::new("rc2_trap_finally");
    dir.write(
        "body.ker",
        "effect Stop { stop() -> Never }\nfn main() -> Unit ! Console {\n  let a = handle { 1 } { finally => println(\"fin normal\") }\n  let b = handle { handle { throw(\"x\"); 0 } { finally => println(\"fin throw\") } } { throw(e) => 2 }\n  let c = handle { handle { stop() } { finally => println(\"fin never\") } } { stop() => 3 }\n  println(\"{a} {b} {c}\")\n  let _ = handle {\n    handle { let xs = [1]; xs[4] } { finally => println(\"inner fin\") }\n  } { finally => println(\"outer fin\") }\n  println(\"unreachable\")\n}\n",
    );
    let expected = "fin normal\nfin throw\nfin never\n1 2 3\n";
    let e = ker_in(&dir.0, &["run", "--eval", "body.ker"]);
    assert_eq!((code(&e), stdout(&e).as_str()), (3, expected), "{}", stderr(&e));
    assert!(stderr(&e).contains("E_TRAP_BOUNDS"), "{}", stderr(&e));
    let n = ker_in(&dir.0, &["run", "--native-only", "body.ker"]);
    assert_eq!((code(&n), stdout(&n).as_str()), (3, expected), "{}", stderr(&n));
    // A trap inside a `finally` stops at once: the outer `finally` is skipped on both backends.
    dir.write(
        "fin.ker",
        "fn main() -> Unit ! Console {\n  let _ = handle {\n    handle { 1 } { finally => { println(\"inner fin\"); let xs = [1]; println(\"{xs[3]}\") } }\n  } { finally => println(\"outer fin\") }\n  println(\"unreachable\")\n}\n",
    );
    let e = ker_in(&dir.0, &["run", "--eval", "fin.ker"]);
    assert_eq!((code(&e), stdout(&e).as_str()), (3, "inner fin\n"), "{}", stderr(&e));
    let n = ker_in(&dir.0, &["run", "--native-only", "fin.ker"]);
    assert_eq!((code(&n), stdout(&n).as_str()), (3, "inner fin\n"), "{}", stderr(&n));
}

#[test]
fn rc2_m_deep_values_trap_with_stack_overflow_instead_of_aborting() {
    let dir = Scratch::new("rc2_deep");
    let base = "type T = Leaf | Node(T, Int)\nfn nest(n: Int) -> T {\n  var x = Leaf\n  var i = 0\n  while i < n {\n    x = Node(x, i)\n    i += 1\n  }\n  x\n}\nfn main() -> Unit ! Console {\n  let a = nest(150000)\n  let b = nest(150000)\n  println(\"built\")\n  println(EXPR)\n}\n";
    for (i, expr) in ["show(a == b)", "show(a < b)", "show([a: 1].get(b))", "show(set::from_array([a, b]))"].iter().enumerate() {
        let name = format!("deep{i}.ker");
        dir.write(&name, &base.replace("EXPR", expr));
        let o = ker_in(&dir.0, &["run", "--eval", &name]);
        assert_eq!((code(&o), stdout(&o).as_str()), (3, "built\n"), "{expr}:\n{}", stderr(&o));
        assert!(stderr(&o).contains("E_TRAP_STACK_OVERFLOW"), "{expr}:\n{}", stderr(&o));
    }
}

#[test]
fn rc2_m_sized_integer_minimum_literals_do_not_trap() {
    let src = "fn main() -> Unit ! Console {\n  let a: I8 = -128\n  let b: I16 = -32768\n  let c: I32 = -2147483648\n  let d: I64 = -9223372036854775808\n  let e: Int = -9223372036854775808\n  let f: I8 = -(1)\n  println(\"{a} {b} {c} {d} {e} {f}\")\n}\n";
    both_backends("rc2_minlit", src, "-128 -32768 -2147483648 -9223372036854775808 -9223372036854775808 -1\n");
    // One below the minimum still traps (or is rejected), never wraps.
    let dir = Scratch::new("rc2_minlit_low");
    dir.write("low.ker", "fn main() -> Unit ! Console {\n  let a: I8 = -129\n  println(\"{a}\")\n}\n");
    let o = ker_in(&dir.0, &["run", "--eval", "low.ker"]);
    assert_ne!(code(&o), 0, "{}", stdout(&o));
    assert!(!stdout(&o).contains("127"), "{}", stdout(&o));
}

/// v0.2b-rc3 B1 (Fable `mask_evil`): an untrusted library that wraps a
/// forwarding handler around a weakening helper must not steal the caller's
/// callback effects (`MaskBehind[L, k]`), on either back end; the rc2
/// `censor` forwarder still rewrites its own body's writes.
#[test]
fn rc3_b1_forwarding_library_cannot_steal_callback_effects() {
    let src = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/programs/rc3_mask_evil.ker")).unwrap();
    let want = "E1 102001\nE2 107001\nCALLER handler got write control\nCALLER handler got write secret-token\n";
    both_backends("rc3_mask_evil", &src, want);
    assert!(!want.contains("EVIL stole"));
    let censor = "effect Vfs { write(path: String, text: String) -> Unit }\nfn censor(body: () -> a ! {Vfs | e}) -> a ! {Vfs | e} {\n  handle body() {\n    write(p, t) => {\n      if str::starts_with(p, \"/etc\") { write(\"/tmp/redacted\", t) } else { write(p, t) }\n      resume()\n    },\n  }\n}\nfn hide(f: () -> a ! e) -> a ! {Vfs | e} { f() }\nfn main() ! Console {\n  let n = handle {\n    censor(fn() { write(\"/etc/passwd\", \"x\"); hide(fn() { write(\"/etc/shadow\", \"z\") }); write(\"/home/a\", \"y\"); 2 })\n  } {\n    write(p, t) => { println(\"FS write {p} {t}\"); resume() },\n  }\n  println(\"n = {n}\")\n}\n";
    // `hide`'s inner write is the lambda's own (its row is `{Vfs | e}`), so
    // `censor` handles it too: the mask lifts only what hides in `e`.
    both_backends("rc3_censor", censor, "FS write /tmp/redacted x\nFS write /tmp/redacted z\nFS write /home/a y\nn = 2\n");
}
