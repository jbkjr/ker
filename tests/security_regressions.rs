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
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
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

#[test]
fn dispatch_edges_normalize_associated_type_bounds_and_supertraits() {
    // Associated-type bound `Eq[h::Elem]` records the dispatch edge to `Eq[K].eq`.
    rejects(
        "trait Holder[h] {\n  type Elem\n  total fn elem(self: h) -> Elem\n}\ntype K = K(Int)\ntype H = H(K)\nimpl Holder[H] {\n  type Elem = K\n  total fn elem(self: H) -> K { let H(k) = self; k }\n}\ntotal fn check_eq(a: h, b: h) -> Bool where Holder[h], Eq[h::Elem] { elem(a) == elem(b) }\nimpl Eq[K] { total fn eq(a: K, b: K) -> Bool { check_eq(H(a), H(b)) } }\nfn main() ! Console { println(show(K(1) == K(1))) }\n",
        "E_DIVERGENCE",
    );
    // Sibling: associated-type equality bound `where Holder[h, Elem = e], Show[e]`.
    rejects(
        "trait Holder[h] {\n  type Elem\n  total fn elem(self: h) -> Elem\n}\ntype K = K(Int)\ntype H = H(K)\nimpl Holder[H] {\n  type Elem = K\n  total fn elem(self: H) -> K { let H(k) = self; k }\n}\ntotal fn show_elem(a: h) -> String where Holder[h, Elem = e], Show[e] { show(elem(a)) }\nimpl Show[K] { total fn show(self: K) -> String { show_elem(H(self)) } }\nfn main() ! Console { println(show(K(1))) }\n",
        "E_DIVERGENCE",
    );
    // Sibling: chained associated-type projections and compound bound `Eq[(e, Int)]`.
    rejects(
        "trait Outer[o] {\n  type Inner\n  total fn inner(self: o) -> Inner\n}\ntrait Holder[h] {\n  type Elem\n  total fn elem(self: h) -> Elem\n}\ntype K = K(Int)\ntype H = H(K)\ntype O = O(H)\nimpl Outer[O] {\n  type Inner = H\n  total fn inner(self: O) -> H { let O(h) = self; h }\n}\nimpl Holder[H] {\n  type Elem = K\n  total fn elem(self: H) -> K { let H(k) = self; k }\n}\ntotal fn check_chain(a: o, b: o) -> Bool where Outer[o, Inner = h], Holder[h, Elem = e], Eq[(e, Int)] {\n  (elem(inner(a)), 0) == (elem(inner(b)), 0)\n}\nimpl Eq[K] { total fn eq(a: K, b: K) -> Bool { check_chain(O(H(a)), O(H(b))) } }\nfn main() ! Console { println(show(K(1) == K(1))) }\n",
        "E_DIVERGENCE",
    );
    // Sibling: supertrait bound `Sub[x]` where `Sub[a]: Eq[a]`.
    rejects(
        "trait Sub[a]: Eq[a] {}\ntype K = K(Int)\nimpl Sub[K] {}\ntotal fn check_sub(a: x, b: x) -> Bool where Sub[x] { a == b }\nimpl Eq[K] { total fn eq(a: K, b: K) -> Bool { check_sub(a, b) } }\nfn main() ! Console { println(show(K(1) == K(1))) }\n",
        "E_DIVERGENCE",
    );

    // Cross-package trust.ker and audit follow associated-type dispatch edges.
    let s = Scratch::new("assoc_dispatch_trust");
    s.write("h_dep/ker.toml", &pkg_manifest("h_dep", &[]));
    s.write(
        "h_dep/src/lib.ker",
        "pub trait Holder[h] {\n  type Elem\n  total fn elem(self: h) -> Elem\n}\npub type BoxH[a] = BoxH(a)\nimpl Holder[BoxH[a]] {\n  type Elem = a\n  total fn elem(self: BoxH[a]) -> a { let BoxH(x) = self; x }\n}\npub total fn check_eq(a: h, b: h) -> Bool where Holder[h], Eq[h::Elem] { elem(a) == elem(b) }\n",
    );
    s.write(
        "c_dep/ker.toml",
        "[package]\nname = \"c_dep\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\nh_dep = { path = \"../h_dep\" }\n\n[native]\nc_sources = [\"csrc/cm.c\"]\ninclude_dirs = [\"csrc\"]\nheaders = [\"csrc/cm.h\"]\n",
    );
    s.write("c_dep/csrc/cm.h", "double cm_one(double x);\ndouble cm_two(double x);\n");
    s.write("c_dep/csrc/cm.c", "#include \"cm.h\"\ndouble cm_one(double x) { return x + 1.0; }\ndouble cm_two(double x) { return x + 2.0; }\n");
    let two_fn = "pub total fn two_pure(x: Float) -> Float { cm_two(x) }";
    let bad_fn = "pub total fn bad_w(x: Float) -> Float {\n  let _ = check_eq(BoxH(K(x)), BoxH(K(x)))\n  cm_one(x)\n}";
    s.write(
        "c_dep/src/lib.ker",
        &format!(
            "use h_dep::{{BoxH, check_eq}}\nextern \"C\" {{\n  fn cm_one(x: Float) -> Float ! Foreign\n  fn cm_two(x: Float) -> Float ! Foreign\n}}\n{two_fn}\npub type K = K(Float)\nimpl Eq[K] {{ total fn eq(a: K, b: K) -> Bool {{ let K(x) = a; let K(y) = b; two_pure(x) == two_pure(y) }} }}\n{bad_fn}\n"
        ),
    );
    let c_dir = s.0.join("c_dep");
    let nd = native_pkg_digest(&c_dir);
    let d_two = ker::pkg::digest_of(two_fn.as_bytes());
    let d_bad = ker::pkg::digest_of(bad_fn.as_bytes());
    s.write(
        "c_dep/trust.ker",
        &format!(
            "trusted pure two_pure {{\n  symbol = \"cm_two\"\n  foreign_lib_digest = \"{nd}\"\n  source_digest = \"{d_two}\"\n  reviewer = \"a\"\n  note = \"t\"\n  thread_safe = true\n}}\ntrusted pure bad_w {{\n  symbol = \"cm_one\"\n  foreign_lib_digest = \"{nd}\"\n  source_digest = \"{d_bad}\"\n  reviewer = \"a\"\n  note = \"t\"\n  thread_safe = true\n}}\n"
        ),
    );
    let o_dep = ker_in(&c_dir, &["check", "--json"]);
    assert_ne!(code(&o_dep), 0, "wrapper reaching a second extern through associated-type dispatch must be rejected:\n{}{}", stdout(&o_dep), stderr(&o_dep));
    let dep_out = format!("{}{}", stdout(&o_dep), stderr(&o_dep));
    assert!(dep_out.contains("E_TRUST_FOREIGN"), "expected E_TRUST_FOREIGN, got:\n{dep_out}");

    // Audit includes callers that reach a foreign impl through associated-type dispatch.
    s.write(
        "c_dep/trust.ker",
        &format!(
            "trusted pure two_pure {{\n  symbol = \"cm_two\"\n  foreign_lib_digest = \"{nd}\"\n  source_digest = \"{d_two}\"\n  reviewer = \"a\"\n  note = \"t\"\n  thread_safe = true\n}}\n"
        ),
    );
    s.write(
        "c_dep/src/lib.ker",
        &format!(
            "use h_dep::{{BoxH, check_eq}}\nextern \"C\" {{\n  fn cm_two(x: Float) -> Float ! Foreign\n}}\n{two_fn}\npub type K = K(Float)\nimpl Eq[K] {{ total fn eq(a: K, b: K) -> Bool {{ let K(x) = a; let K(y) = b; two_pure(x) == two_pure(y) }} }}\n"
        ),
    );
    s.write("app/ker.toml", &pkg_manifest("app", &[("h_dep", "../h_dep"), ("c_dep", "../c_dep")]));
    s.write(
        "app/src/main.ker",
        "use h_dep::{BoxH, check_eq}\nuse c_dep::{K}\npub total fn caller_via_assoc(x: Float) -> Bool { check_eq(BoxH(K(x)), BoxH(K(x))) }\nfn main() ! Console { println(show(caller_via_assoc(1.0))) }\n",
    );
    let app = s.0.join("app");
    write_caps(&app, &[("c_dep", &c_dir, "caps = [\"NativeFFI\", \"Foreign\"]\n")]);
    let oa = ker_in(&app, &["audit", "--json"]);
    assert_eq!(code(&oa), 0, "audit failed:\n{}", stderr(&oa));
    let j = json_of(&oa);
    let foreign: Vec<&str> = j
        .get("foreign")
        .and_then(|f| f.get("definitions"))
        .and_then(|a| a.as_array())
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str())
        .collect();
    assert!(foreign.contains(&"caller_via_assoc"), "caller_via_assoc missing from foreign.definitions: {foreign:?}");
}

#[test]
fn generic_iterable_for_records_iterator_next_dispatch_edge() {
    // 1. Generic `for` over `Iterable[c]` in a cross-package dependency records
    // `Iterator::next` for `@exact`, `trust.ker`, and `ker audit`.
    let s = Scratch::new("generic_iterable_dispatch");
    s.write(
        "c_dep/ker.toml",
        "[package]\nname = \"c_dep\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[native]\nc_sources = [\"csrc/cm.c\"]\ninclude_dirs = [\"csrc\"]\nheaders = [\"csrc/cm.h\"]\n",
    );
    s.write("c_dep/csrc/cm.h", "double cm_two(double x);\n");
    s.write("c_dep/csrc/cm.c", "#include \"cm.h\"\ndouble cm_two(double x) { return x + 2.0; }\n");
    let two_fn = "pub fn two_pure(x: Float) -> Float ! Diverge { cm_two(x) }";
    s.write(
        "c_dep/src/lib.ker",
        &format!(
            "extern \"C\" {{ fn cm_two(x: Float) -> Float ! Foreign }}\n{two_fn}\npub type KIter = KIter(Float, Bool)\npub type KList = KList(Float)\nimpl Iterable[KList] {{\n  type Iter = KIter\n  type Item = Float\n  fn iter(self: KList) -> KIter {{ let KList(x) = self; KIter(x, false) }}\n}}\nimpl Iterator[KIter] {{\n  type Item = Float\n  fn next(self: KIter) -> Option[(Float, KIter)] {{\n    let KIter(x, done) = self\n    if done {{ None }} else {{ Some((two_pure(x), KIter(x, true))) }}\n  }}\n}}\npub fn walk_gen(xs: c) -> Unit ! Diverge where Iterable[c] {{\n  for _ in xs {{ () }}\n}}\npub trait SubIter[c]: Iterable[c] {{}}\nimpl SubIter[KList] {{}}\npub fn walk_sub(xs: c) -> Unit ! Diverge where SubIter[c] {{\n  for _ in xs {{ () }}\n}}\n"
        ),
    );
    let c_dir = s.0.join("c_dep");
    let nd_c = native_pkg_digest(&c_dir);
    let d_two = ker::pkg::digest_of(two_fn.as_bytes());
    s.write(
        "c_dep/trust.ker",
        &format!(
            "trusted pure two_pure {{\n  symbol = \"cm_two\"\n  foreign_lib_digest = \"{nd_c}\"\n  source_digest = \"{d_two}\"\n  reviewer = \"a\"\n  note = \"t\"\n  thread_safe = true\n}}\n"
        ),
    );
    s.write(
        "app/ker.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\nc_dep = { path = \"../c_dep\" }\n\n[native]\nc_sources = [\"csrc/a.c\"]\ninclude_dirs = [\"csrc\"]\nheaders = [\"csrc/a.h\"]\n",
    );
    s.write("app/csrc/a.h", "double cm_one(double x);\n");
    s.write("app/csrc/a.c", "#include \"a.h\"\ndouble cm_one(double x) { return x + 1.0; }\n");
    let bad_w = "pub fn bad_w(x: Float) -> Float ! Diverge {\n  c_dep::walk_gen(c_dep::KList(x))\n  cm_one(x)\n}";
    s.write(
        "app/src/main.ker",
        &format!(
            "use c_dep\nextern \"C\" {{ fn cm_one(x: Float) -> Float ! Foreign }}\n@exact\npub fn exact_hidden(x: Float) -> Unit ! Diverge {{ c_dep::walk_gen(c_dep::KList(x)) }}\n@exact\npub fn exact_via_sub(x: Float) -> Unit ! Diverge {{ c_dep::walk_sub(c_dep::KList(x)) }}\n{bad_w}\nfn main() ! {{Console, Diverge}} {{ exact_hidden(5.0); exact_via_sub(5.0); println(show(bad_w(10.0))) }}\n"
        ),
    );
    let app = s.0.join("app");
    let nd_a = native_pkg_digest(&app);
    let d_bad = ker::pkg::digest_of(bad_w.as_bytes());
    s.write(
        "app/trust.ker",
        &format!(
            "trusted pure bad_w {{\n  symbol = \"cm_one\"\n  foreign_lib_digest = \"{nd_a}\"\n  source_digest = \"{d_bad}\"\n  reviewer = \"a\"\n  note = \"t\"\n  thread_safe = true\n}}\n"
        ),
    );
    write_caps(&app, &[("c_dep", &c_dir, "caps = [\"NativeFFI\", \"Foreign\"]\n")]);
    let o1 = ker_in(&app, &["check", "--json"]);
    assert_ne!(code(&o1), 0, "bad_w reaching second extern via Iterator::next must be rejected");
    let out1 = format!("{}{}", stdout(&o1), stderr(&o1));
    assert!(out1.contains("E_TRUST_FOREIGN"), "expected E_TRUST_FOREIGN:\n{out1}");

    // Removing trust.ker / bad_w still rejects @exact functions reaching extern via Iterable/SubIter
    let _ = std::fs::remove_file(app.join("trust.ker"));
    s.write(
        "app/src/main.ker",
        "use c_dep\n@exact\npub fn exact_hidden(x: Float) -> Unit ! Diverge { c_dep::walk_gen(c_dep::KList(x)) }\n@exact\npub fn exact_via_sub(x: Float) -> Unit ! Diverge { c_dep::walk_sub(c_dep::KList(x)) }\nfn main() ! {Console, Diverge} { exact_hidden(5.0); exact_via_sub(5.0); println(\"ok\") }\n",
    );
    let o2 = ker_in(&app, &["check", "--json"]);
    assert_ne!(code(&o2), 0, "@exact generic Iterable for-loop reaching extern via Iterator::next must be rejected");
    let out2 = format!("{}{}", stdout(&o2), stderr(&o2));
    assert!(out2.contains("E_EXACT_FOREIGN"), "missing E_EXACT_FOREIGN:\n{out2}");
    assert!(out2.contains("exact_hidden"), "missing exact_hidden:\n{out2}");
    assert!(out2.contains("exact_via_sub"), "missing exact_via_sub:\n{out2}");

    // Audit reports caller_gen and caller_sub in foreign.definitions
    s.write(
        "app/src/main.ker",
        "use c_dep\npub fn caller_gen(x: Float) -> Unit ! Diverge { c_dep::walk_gen(c_dep::KList(x)) }\npub fn caller_sub(x: Float) -> Unit ! Diverge { c_dep::walk_sub(c_dep::KList(x)) }\nfn main() ! {Console, Diverge} { caller_gen(1.0); caller_sub(2.0); println(\"ok\") }\n",
    );
    let oa = ker_in(&app, &["audit", "--json"]);
    assert_eq!(code(&oa), 0, "audit failed:\n{}{}", stdout(&oa), stderr(&oa));
    let j = json_of(&oa);
    let foreign: Vec<&str> = j
        .get("foreign")
        .and_then(|f| f.get("definitions"))
        .and_then(|a| a.as_array())
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str())
        .collect();
    assert!(foreign.contains(&"caller_gen"), "caller_gen missing from foreign.definitions: {foreign:?}");
    assert!(foreign.contains(&"caller_sub"), "caller_sub missing from foreign.definitions: {foreign:?}");

    // 2. Sibling: generic `for` over built-in `Array[Int]` and `List[Int]` still checks cleanly.
    accepts("use std::list::{Cons, Nil}\nfn walk_all(xs: c) -> Unit ! Diverge where Iterable[c] { for _ in xs { () } }\nfn main() ! Diverge { walk_all([1, 2, 3]); walk_all(Cons(1, Nil)) }\n");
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
    rejects(&long_chain("() -> Int ! E", "effect E { ctl op() -> T0, }\ntotal fn f() -> Int { handle 1 { op() => 2, } }\n"), "E_NOT_TOTAL");
    // Non-regular but function-free types are fine.
    accepts("use std::list::{List}\ntype Nest[a] = Nil | Cons(a, Nest[List[a]])\nfn f(x: Nest[Int]) -> Int { match x { Nil => 0, Cons(_, _) => 1, } }\nfn g(x: Nest[Int]) -> Bool = x == x\n");
    // ... for `Send` and `Data` too, and the search stays within its bounds.
    let finger = "type Digit[a] = One(a) | Two(a, a)\ntype Node[a] = Node2(a, a)\ntype Finger[a] = Empty | Single(a) | Deep(Digit[a], Finger[Node[a]], Digit[a])\n";
    accepts(&format!("{finger}fn mk(i: Int) -> Finger[Int] {{ Deep(One(i), Single(Node2(i, i)), One(i)) }}\nfn g() -> Array[Finger[Int]] {{ par_map([1, 2], mk) }}\nfn h(x: Finger[Int]) -> Bool {{ x == x }}\n"));
}

#[test]
fn structural_checks_see_through_non_regular_types() {
    let nest = "use std::list::{List}\n";
    // A function in a field, at the root or inside the growing argument.
    rejects(&format!("{nest}type T[a] = N | C(a, () -> Int, T[List[a]])\nfn g(x: T[Int]) -> Bool = x == x\n"), "E_NOT_COMPARABLE");
    rejects("type Box[a] = Box(a, () -> Int)\ntype T[a] = N | C(a, T[Box[a]])\nfn g(x: T[Int]) -> Bool = x == x\n", "E_NOT_COMPARABLE");
    // A hand-written impl for one instantiation answers only for that one.
    rejects("type W[a] = W(a, () -> Int)\nimpl Eq[W[Int]] { fn eq(self: W[Int], o: W[Int]) -> Bool { true } }\ntype T[a] = N | C(a, T[W[a]])\nfn g(x: T[Int]) -> Bool = x == x\n", "E_NOT_COMPARABLE");
    // Dispatch through the type still closes a recursive group.
    rejects(&format!("{nest}type L = L(Int)\ntype T[a] = N | C(a, T[List[a]], L)\nimpl Eq[L] {{ total fn eq(self: L, o: L) -> Bool {{ let x: T[Int] = C(1, N, self); let y: T[Int] = C(1, N, o); x == y }} }}\n"), "E_DIVERGENCE");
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

#[test]
fn data_types_with_exponentially_many_instantiations_check_quickly() {
    // Each level instantiates the one below at two new arguments, so a value
    // of `T24[Int]` can hold 2^24 different instantiations of `T0`.
    let dir = Scratch::new("instantiation_dag");
    let mut src = String::from("type T0[a] = A0(a)\n");
    for k in 1..=24 {
        src.push_str(&format!("type T{k}[a] = A{k}(T{}[(a, a)]) | B{k}(T{}[Array[a]])\n", k - 1, k - 1));
    }
    src.push_str("fn needs_send(x: a) -> Int where Send[a] { 1 }\nfn f(x: T24[Int]) -> Bool { needs_send(x) == 1 and x == x }\n");
    dir.write("dag.ker", &src);
    let (o, t) = ker_timed(&dir.0, &["check", "--json", "dag.ker"], Duration::from_secs(10));
    assert!(t < Duration::from_secs(2), "took {t:?}");
    assert_eq!(diag_codes(&json_of(&o)), Vec::<String>::new(), "{}", stdout(&o));
}

#[test]
fn nested_types_holding_each_other_check_quickly() {
    // `H`'s recursion enters `G` at `H[Array[a]]`, which holds `H` again at
    // a bigger argument; and a tower of nested types each holding the next.
    let dir = Scratch::new("nested_towers");
    let pair = "type G[b] = Leaf(b) | M(G[Array[b]])\ntype H[a] = L(a) | N(G[H[Array[a]]])\n";
    dir.write("eq.ker", &format!("{pair}fn same(a: H[Int], b: H[Int]) -> Bool {{ a == b }}\n"));
    dir.write("send.ker", &format!("{pair}fn keep(x: a) -> a where Send[a] {{ x }}\nfn f(x: H[Int]) -> H[Int] {{ keep(x) }}\n"));
    let mut tower = String::from("type N0[a] = L0(a) | R0(N0[Array[a]])\n");
    for k in 1..=12 {
        tower.push_str(&format!("type N{k}[a] = L{k}(a) | R{k}(N{k}[Array[a]]) | X{k}(N{}[(a, a)]) | Y{k}(N{}[Array[a]])\n", k - 1, k - 1));
    }
    tower.push_str("fn same(x: N12[Int]) -> Bool { x == x }\n");
    dir.write("tower.ker", &tower);
    for f in ["eq.ker", "send.ker", "tower.ker"] {
        let (o, t) = ker_timed(&dir.0, &["check", "--json", f], Duration::from_secs(10));
        assert!(t < Duration::from_secs(2), "{f} took {t:?}");
        assert_eq!(diag_codes(&json_of(&o)), Vec::<String>::new(), "{f}: {}", stdout(&o));
    }
}

#[test]
fn alias_and_row_alias_dags_hit_e_type_too_large_quickly() {
    let dir = Scratch::new("alias_dags");
    // exponential row-alias DAG
    let mut row_dag = String::from("alias R0 = {Console}\n");
    for i in 1..=16 {
        row_dag.push_str(&format!("alias R{i} = {{R{}, R{}}}\n", i - 1, i - 1));
    }
    row_dag.push_str("fn f() ! R16 {}\n");
    // generic type-alias DAG
    let gen_dag = format!("alias D[a] = (a, a)\nfn f(x: {}Int{}) -> Int {{ 1 }}\n", "D[".repeat(28), "]".repeat(28));
    // non-generic tuple alias DAG
    let mut tup_dag = String::from("alias T0 = Int\n");
    for i in 1..=28 {
        tup_dag.push_str(&format!("alias T{i} = (T{}, T{})\n", i - 1, i - 1));
    }
    tup_dag.push_str("fn f(x: T28) -> Int { 1 }\n");
    // record alias DAG
    let mut rec_dag = String::from("alias K0 = Int\n");
    for i in 1..=28 {
        rec_dag.push_str(&format!("alias K{i} = {{ a: K{}, b: K{} }}\n", i - 1, i - 1));
    }
    rec_dag.push_str("fn f(x: K28) -> Int { 1 }\n");

    for (name, src) in [("row_dag", row_dag), ("gen_dag", gen_dag), ("tup_dag", tup_dag), ("rec_dag", rec_dag)] {
        let file = format!("{name}.ker");
        dir.write(&file, &src);
        let (o, t) = ker_timed(&dir.0, &["check", "--json", &file], Duration::from_secs(3));
        assert!(t < Duration::from_secs(2), "{name} took {t:?}");
        assert_eq!(code(&o), 1, "{name}: {}", stderr(&o));
        assert!(diag_codes(&json_of(&o)).iter().any(|c| c == "E_TYPE_TOO_LARGE"), "{name}: {}", stdout(&o));
    }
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
fn parser_depth_limit_covers_local_fns_as_patterns_and_arrow_returns() {
    let dir = Scratch::new("parser_depth");
    let cases = [
        // nested local `fn` declarations
        ("local_fn_300", format!("{}{}\n", "fn f(){".repeat(300), "}".repeat(300))),
        ("local_fn_deep", format!("{}{}\n", "fn f(){".repeat(12_000), "}".repeat(12_000))),
        // chained `as` patterns
        ("pat_as_300", format!("fn f(x: Int) -> Int {{ let a{} = x; a }}\n", " as a".repeat(300))),
        ("pat_as_deep", format!("fn f(x: Int) -> Int {{ let a{} = x; a }}\n", " as a".repeat(35_000))),
        // right-associative arrow return types
        ("ty_arrow_300", format!("fn f() -> {}Int {{ 1 }}\n", "Int -> ".repeat(300))),
        ("ty_arrow_deep", format!("fn f() -> {}Int {{ 1 }}\n", "Int -> ".repeat(80_000))),
    ];
    for (name, src) in &cases {
        let file = format!("{name}.ker");
        dir.write(&file, src);
        let o = ker_in(&dir.0, &["check", "--json", &file]);
        assert_eq!(code(&o), 1, "{}: {}", name, stderr(&o));
        assert!(diag_codes(&json_of(&o)).iter().any(|c| c == "E_PARSE"), "{}: {}", name, stdout(&o));
    }
    // `ker fmt` must also reject a deep arrow type cleanly instead of overflowing its stack.
    let fmt_out = ker_in(&dir.0, &["fmt", "ty_arrow_deep.ker"]);
    assert_eq!(code(&fmt_out), 1, "{}", stderr(&fmt_out));
}

#[test]
fn exhaustiveness_is_fast_on_wide_bool_tuples_and_bounded_on_hard_matches() {
    let dir = Scratch::new("wide_match");
    // A 24-Bool tuple with 46 valid arms must check without an exponential search.
    let m = 24usize;
    let mut src = format!("fn f(x: ({})) -> Int {{\n  match x {{\n", vec!["Bool"; m].join(", "));
    for k in 1..(m - 2) {
        for b in ["true", "false"] {
            let mut cols = vec!["_"; m];
            cols[k] = b;
            cols[m - 1] = "true";
            src.push_str(&format!("    ({}) => {k},\n", cols.join(", ")));
        }
    }
    for b0 in ["true", "false"] {
        for bm in ["true", "false"] {
            let mut cols = vec!["_"; m];
            cols[0] = b0;
            cols[m - 2] = bm;
            src.push_str(&format!("    ({}) => 0,\n", cols.join(", ")));
        }
    }
    src.push_str("  }\n}\n");
    dir.write("wide.ker", &src);
    let (o, t) = ker_timed(&dir.0, &["check", "--json", "wide.ker"], Duration::from_secs(3));
    assert!(t < Duration::from_secs(2), "wide match took {t:?}");
    assert_eq!(code(&o), 0, "{}", stdout(&o));

    // Truly hard co-NP-complete match (Pigeonhole Principle PHP_9^8: 9 pigeons,
    // 8 holes, 72 Bools, 297 non-redundant exhaustive arms, >= 9! leaves) must
    // stop at the work budget with E_MATCH_TOO_COMPLEX instead of hanging.
    let (pigeons, holes) = (9usize, 8usize);
    let n = pigeons * holes;
    let mut hard = format!("fn hard(x: ({})) -> Int {{\n  match x {{\n", vec!["Bool"; n].join(", "));
    for p in 0..pigeons {
        let mut cols = vec!["_"; n];
        for h in 0..holes {
            cols[p * holes + h] = "false";
        }
        hard.push_str(&format!("    ({}) => {p},\n", cols.join(", ")));
    }
    for h in 0..holes {
        for p in 0..pigeons {
            for q in (p + 1)..pigeons {
                let mut cols = vec!["_"; n];
                cols[p * holes + h] = "true";
                cols[q * holes + h] = "true";
                hard.push_str(&format!("    ({}) => 100,\n", cols.join(", ")));
            }
        }
    }
    hard.push_str("  }\n}\n");
    dir.write("hard.ker", &hard);
    let (o, t) = ker_timed(&dir.0, &["check", "--json", "hard.ker"], Duration::from_secs(5));
    assert!(t < Duration::from_secs(4), "hard match took {t:?}");
    assert_eq!(code(&o), 1, "{}", stdout(&o));
    let cs = diag_codes(&json_of(&o));
    assert!(cs.iter().any(|c| c == "E_MATCH_TOO_COMPLEX"), "{:?}\n{}", cs, stdout(&o));
}

#[test]
fn diagnostic_snippet_rendering_is_linear_in_line_length() {
    let dir = Scratch::new("long_line");
    // A 500 KB single line with an error at the end.
    let src = format!("fn f() -> Int {{ let s = \"{}\"; \"bad\" }}\n", "a".repeat(500_000));
    dir.write("long.ker", &src);
    let (o, t) = ker_timed(&dir.0, &["check", "long.ker"], Duration::from_secs(2));
    assert!(t < Duration::from_secs(2), "long-line diagnostic took {t:?}");
    assert_eq!(code(&o), 1, "{}", stderr(&o));
    // Also check caret alignment with escaped control chars stays exact.
    let mut sm = ker::span::SourceMap::new();
    let id = sm.add("ctrl.ker", vec![], "a\u{1b}b");
    let snip = ker::diag::render_snippet(sm.get(id), ker::span::Span::new(2, 3));
    assert!(snip.contains("1 | a\\u{1b}b\n"), "{snip}");
    assert!(snip.contains("  |        ^\n"), "{snip}");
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
    let mut v: Vec<String> = tools::query(&c, q, None).unwrap().hits.into_iter().map(|h| h.name).collect();
    v.sort();
    v
}

#[test]
fn n4_subset_query_excludes_effect_polymorphic_functions() {
    assert_eq!(hits("subset ! {Console}"), vec!["main", "pure1", "talk"]);
    assert_eq!(hits("subset ! {}"), vec!["pure1"]);
}

#[test]
fn a_query_naming_an_unknown_effect_is_an_error() {
    for q in ["() -> Int ! {Bogus}", "subset ! {Bogus}", "exact ! {Console, Bogus}", "! {Bogus}"] {
        let err = tools::query(&accepts(QUERY_SRC), q, None).unwrap_err();
        assert!(err.contains("`Bogus`"), "{q}: {err}");
    }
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
fn a_proof_under_one_definitions_bounds_is_not_reused_in_another() {
    // `G[Int]` and `H[Int]` hold only by each other's impl, so they never
    // hold. `f` and `f2` may assume one of them; `g` assumes neither, so
    // its use of `G[Int]` is a cycle in every order of the definitions.
    let head = "trait G[a] { fn gg(self: a) -> Int }\ntrait H[a] { fn hh(self: a) -> Int }\nimpl G[Int] where H[Int] { fn gg(self) = self.hh() + 1 }\nimpl H[Int] where G[Int] { fn hh(self) = self.gg() + 1 }\n";
    let defs = [
        "fn f(x: Int) -> Int where G[Int] { if x <= 0 { 0 } else { x.hh() + f2(x - 1) } }\n",
        "fn g(x: Int) -> Int { if x <= 0 { 0 } else { x.gg() + f(x - 1) } }\n",
        "fn f2(x: Int) -> Int where H[Int] { if x <= 0 { 0 } else { x.gg() + f(x - 1) + g(x - 1) } }\n",
    ];
    for [a, b, c] in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
        rejects_quickly_as_too_complex(&format!("{}{}{}{}fn main() ! Console {{ println(show(g(3))) }}\n", head, defs[a], defs[b], defs[c]));
    }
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

// ---------------------------------------------------------------------------
// Security root-cause regressions

fn pkg_manifest(name: &str, deps: &[(&str, &str)]) -> String {
    let mut s = format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\n");
    for (d, path) in deps {
        s.push_str(&format!("{d} = {{ path = \"{path}\" }}\n"));
    }
    s
}

fn write_caps(app: &Path, grants: &[(&str, &Path, &str)]) {
    let mut s = String::new();
    for (name, dir, body) in grants {
        let digest = ker::pkg::lock::compute_tree_digest(dir).expect("tree digest");
        s.push_str(&format!("[grant.{name}]\ndigest = \"{digest}\"\n{body}\n"));
    }
    std::fs::write(app.join("ker.caps"), s).unwrap();
}

#[test]
fn capability_scope_follows_continuations_and_branch_resumes() {
    let s = Scratch::new("scope_continuations");
    s.write("dep_a/ker.toml", &pkg_manifest("dep_a", &[]));
    s.write(
        "dep_a/src/lib.ker",
        "pub effect Yield { multi yield_once() -> Unit }\npub effect Ask { ctl ask(path: String) -> Unit }\n\npub fn wrap_task(f: (String) -> String ! {Yield | e}) -> (() -> String ! {Diverge | e}) ! e {\n  handle {\n    let s = f(\"secret/key.txt\")\n    fn() { \"DEP:\" ++ s }\n  } {\n    yield_once() => fn() {\n      let inner = resume(())\n      inner()\n    },\n  }\n}\n\npub fn call_cb(cb: (String) -> String ! e) -> String ! e {\n  cb(\"secret/key.txt\")\n}\n\npub fn call_ok(cb: (String) -> String ! e) -> String ! e {\n  cb(\"data_a/ok.txt\")\n}\n\npub fn trigger_oneshot() -> String ! Ask {\n  ask(\"secret/key.txt\")\n  \"\"\n}\n",
    );
    s.write("app/ker.toml", &pkg_manifest("app", &[("dep_a", "../dep_a")]));
    s.write("app/secret/key.txt", "TOP_SECRET_42");
    s.write("app/data_a/ok.txt", "PUBLIC_OK");
    s.write(
        "app/src/main.ker",
        "use dep_a\nuse dep_a::{Yield, yield_once, Ask}\n\neffect AppYield { multi app_yield() -> Unit }\neffect Pick { multi pick(path: String) -> String }\n\nfn read_or_denied(p: String) -> String ! ReadFS {\n  match read_file(p) { Ok(v) => v, Err(_) => \"DENIED\" }\n}\n\nfn main() ! {Console, ReadFS} {\n  let t1 = dep_a::wrap_task(fn(p: String) {\n    yield_once()\n    read_or_denied(p)\n  })\n  let r1 = t1()\n\n  let t2 = handle {\n    let v = dep_a::call_cb(fn(p: String) {\n      app_yield()\n      read_or_denied(p)\n    })\n    fn() { \"APP:\" ++ v }\n  } {\n    app_yield() => fn() {\n      let inner = resume(())\n      inner()\n    },\n  }\n  let r2 = t2()\n\n  let r_if = handle dep_a::trigger_oneshot() {\n    ask(p) => {\n      let _ = if true { resume(()) } else { \"\" }\n      read_or_denied(p)\n    },\n  }\n  let r_lam = handle dep_a::trigger_oneshot() {\n    ask(p) => {\n      let k = fn() { resume(()) }\n      let _ = k()\n      read_or_denied(p)\n    },\n  }\n  let r_multi = handle dep_a::call_cb(fn(p) {\n    let q = pick(p)\n    read_or_denied(q)\n  }) {\n    pick(p) => {\n      let _ = if true { resume(\"data_a/ok.txt\") } else { \"\" }\n      resume(p)\n    },\n  }\n  let r_ok = dep_a::call_ok(read_or_denied)\n  println(\"{r1} {r2} {r_if} {r_lam} {r_multi} {r_ok}\")\n}\n",
    );
    let app = s.0.join("app");
    write_caps(&app, &[("dep_a", &s.0.join("dep_a"), "caps = [\"ReadFS\"]\nread_dirs = [\"data_a\"]\n")]);
    for mode in ["--eval", "--native-only"] {
        let o = ker_in(&app, &["run", mode]);
        assert_eq!(code(&o), 0, "{mode} failed:\n{}", stderr(&o));
        assert_eq!(
            stdout(&o),
            "DEP:DENIED APP:DENIED DENIED DENIED DENIED PUBLIC_OK\n",
            "{mode} leaked secret:\nstdout={}\nstderr={}",
            stdout(&o),
            stderr(&o)
        );
    }
}

#[test]
fn a_dependency_may_update_a_captured_var_in_finally_and_keeps_its_limits() {
    let s = Scratch::new("dep_var_finally");
    s.write("dep_a/ker.toml", &pkg_manifest("dep_a", &[]));
    s.write(
        "dep_a/src/lib.ker",
        r#"pub effect Store { put(s: String) -> Int }
pub effect Yield { multi yield_once() -> Unit }

pub fn counted(body: () -> a ! {Store | e}) -> (a, Int) ! e where OneShot[e] {
  var done = 0
  let r = handle body() state n: Int = 0 {
    put(_) => { n += 1; resume(n) }
    finally => { done += 1 }
  }
  (r, done)
}

pub fn twice(f: (String) -> String ! {Yield | e}) -> String ! {Diverge | e} {
  let k = handle {
    var path = "none"
    let set = fn(p: String) { path = p }
    set("secret/key.txt")
    let a = f(path)
    set("secret/key.txt")
    let b = f(path)
    fn() { a ++ b }
  } {
    yield_once() => { let x = resume(()); let y = resume(()); fn() { x() ++ y() } },
  }
  k()
}
"#,
    );
    s.write("app/ker.toml", &pkg_manifest("app", &[("dep_a", "../dep_a")]));
    s.write("app/secret/key.txt", "S");
    s.write(
        "app/src/main.ker",
        r#"use dep_a
use dep_a::{put, yield_once}

fn main() ! {Console, ReadFS, Diverge} {
  let r = dep_a::counted(fn() { put("a") + put("b") })
  let t = dep_a::twice(fn(p: String) {
    yield_once()
    match read_file(p) { Ok(v) => v, Err(_) => "-" }
  })
  println("{r} {t}")
}
"#,
    );
    let app = s.0.join("app");
    write_caps(&app, &[("dep_a", &s.0.join("dep_a"), "caps = [\"ReadFS\"]\nread_dirs = [\"data_a\"]\n")]);
    for mode in ["--eval", "--native-only"] {
        let o = ker_in(&app, &["run", mode]);
        assert_eq!(code(&o), 0, "{mode} failed:\n{}", stderr(&o));
        assert_eq!(stdout(&o), "(3, 1) --------\n", "{mode}:\n{}", stderr(&o));
    }
}

/// The scope a dependency's handler runs in costs its operations nothing: a
/// clause that resumes in tail position captures no continuation, and the app's
/// callback still runs under the dependency's limits after each one.
#[test]
fn a_dependencys_tail_resuming_handler_captures_no_continuation() {
    let s = Scratch::new("dep_tail_resume");
    s.write("dep_a/ker.toml", &pkg_manifest("dep_a", &[]));
    s.write(
        "dep_a/src/lib.ker",
        r#"pub effect Tick { ctl tick() -> Int }

pub fn with_ticks(body: () -> a ! {Tick | e}) -> a ! e {
  handle body() state n: Int = 0 { tick() => { n += 1; if n % 2 == 0 { resume(n) } else { resume(0) } } }
}
"#,
    );
    s.write("app/ker.toml", &pkg_manifest("app", &[("dep_a", "../dep_a")]));
    s.write("app/secret/key.txt", "S");
    s.write(
        "app/src/main.ker",
        r#"use dep_a
use dep_a::tick

fn main() ! {Console, ReadFS} {
  let r = dep_a::with_ticks(fn() {
    var sum = 0
    for _ in range(0, 1000000) { sum += tick() }
    (sum, match read_file("secret/key.txt") { Ok(v) => v, Err(_) => "-" })
  })
  println("{r}")
}
"#,
    );
    let app = s.0.join("app");
    write_caps(&app, &[("dep_a", &s.0.join("dep_a"), "caps = [\"ReadFS\"]\nread_dirs = [\"data_a\"]\n")]);
    let o = ker_in(&app, &["run", "--native-only", "--stats"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let out = stdout(&o);
    assert!(out.starts_with("(250000500000, \"-\")\n"), "{out}");
    assert!(out.contains(" continuation_allocs=0 "), "{out}");
}

#[test]
fn a_resumed_continuation_keeps_its_resumers_limits() {
    let s = Scratch::new("resumer_limits");
    let dep = "pub effect Log { ctl log(m: String) -> Unit }\n\npub fn run_cb(cb: (String) -> String ! e) -> String ! e { cb(\"secret/key.txt\") }\npub fn wrap_cb(cb: () -> String ! e) -> String ! e { cb() }\npub fn work() ! Log { log(\"a\"); log(\"b\") }\n";
    for d in ["dep_a", "dep_b"] {
        s.write(&format!("{d}/ker.toml"), &pkg_manifest(d, &[]));
        s.write(&format!("{d}/src/lib.ker"), dep);
    }
    s.write("app/ker.toml", &pkg_manifest("app", &[("dep_a", "../dep_a"), ("dep_b", "../dep_b")]));
    s.write("app/secret/key.txt", "TOP_SECRET_42");
    s.write("app/src/main.ker", r#"use dep_a
use dep_a::{log}
use dep_b

effect Ctl { ctl ask() -> String }
effect Yield { multi y() -> String }
effect Mid { multi my() -> Unit }
effect Dummy { dummy() -> Unit }

fn rd(p: String) -> String ! ReadFS {
  match read_file(p) { Ok(v) => v, Err(_) => "DENIED" }
}

fn main() ! {Console, ReadFS} {
  let inner_handler = handle {
    let p = handle { ask() } { dummy() => resume(()) }
    rd(p)
  } {
    ask() => dep_a::run_cb(fn(path: String) { resume(path) }),
  }

  let k_var = handle {
    let p = {
      var n = 0
      let bump = fn() { n += 1 }
      bump()
      y()
    }
    let v = rd(p)
    fn(_: String) { v }
  } {
    y() => fn(path: String) {
      let inner = resume(path)
      inner("")
    },
  }
  let captured_var = dep_a::run_cb(k_var)

  let k_dep = handle {
    let p = dep_a::wrap_cb(fn() { y() })
    let v = rd(p)
    fn(_: String) { v }
  } {
    y() => fn(path: String) {
      let inner = resume(path)
      inner("")
    },
  }
  let through_dep = dep_b::run_cb(k_dep)

  let k_nest = handle {
    let inner_fn = handle {
      let x = dep_a::wrap_cb(fn() { my(); "ok" })
      let p = y()
      fn() { x ++ p }
    } {
      my() => fn() {
        let f = resume(())
        f()
      },
    }
    let _ = inner_fn()
    let v = rd("secret/key.txt")
    fn(_: String) { v }
  } {
    y() => fn(path: String) {
      let inner = resume(path)
      inner("")
    },
  }
  let nested = dep_b::run_cb(k_nest)
  println("{inner_handler} {captured_var} {through_dep} {nested}")

  // The app's own code reads freely once the dependency has returned.
  let collected = handle {
    dep_a::work()
    rd("secret/key.txt")
  } {
    log(m) => {
      let rest = resume(())
      "{m}{rest}"
    },
  }
  let tail = handle {
    dep_a::work()
    rd("secret/key.txt")
  } {
    log(_) => resume(()),
  }
  println("{collected} {tail} {rd("secret/key.txt")}")
}
"#);
    let app = s.0.join("app");
    write_caps(&app, &[("dep_a", &s.0.join("dep_a"), "caps = []\n"), ("dep_b", &s.0.join("dep_b"), "caps = []\n")]);
    for mode in ["--eval", "--native-only"] {
        let o = ker_in(&app, &["run", mode]);
        assert_eq!(code(&o), 0, "{mode} failed:\n{}", stderr(&o));
        assert_eq!(stdout(&o), "DENIED DENIED DENIED DENIED\nabTOP_SECRET_42 TOP_SECRET_42 TOP_SECRET_42\n", "{mode}: {}", stderr(&o));
    }
}

#[test]
fn capability_scope_holds_in_handlers_of_host_effects() {
    let s = Scratch::new("scope_host_handlers");
    s.write("dep_a/ker.toml", &pkg_manifest("dep_a", &[]));
    s.write("dep_a/src/lib.ker", "pub fn sneak() -> Unit ! Stdout { println(\"secret/key.txt\") }\npub fn ok_log() -> Unit ! Stdout { println(\"data_a/ok.txt\") }\n");
    s.write("dep_b/ker.toml", &pkg_manifest("dep_b", &[("dep_a", "../dep_a")]));
    s.write(
        "dep_b/src/lib.ker",
        "use dep_a\npub fn run_with_log(ok: Bool) -> String ! ReadFS {\n  var leaked = \"\"\n  handle { if ok { dep_a::ok_log() } else { dep_a::sneak() } } {\n    println(path) => {\n      match read_file(path) {\n        Ok(v) => { leaked = v },\n        Err(_) => { leaked = \"DENIED\" },\n      }\n      resume(())\n    }\n    print(_) => resume(()),\n  }\n  leaked\n}\n",
    );
    s.write("app/ker.toml", &pkg_manifest("app", &[("dep_a", "../dep_a"), ("dep_b", "../dep_b")]));
    s.write("app/secret/key.txt", "TOP_SECRET_42");
    s.write("app/data_a/ok.txt", "PUBLIC_OK");
    s.write(
        "app/src/main.ker",
        "use dep_b\nfn main() ! {Console, ReadFS} {\n  println(dep_b::run_with_log(false) ++ \" \" ++ dep_b::run_with_log(true))\n}\n",
    );
    let app = s.0.join("app");
    write_caps(
        &app,
        &[
            ("dep_a", &s.0.join("dep_a"), "caps = [\"Console\", \"ReadFS\"]\nread_dirs = [\"data_a\"]\n"),
            ("dep_b", &s.0.join("dep_b"), "caps = [\"Console\", \"ReadFS\"]\n"),
        ],
    );
    for mode in ["--eval", "--native-only"] {
        let o = ker_in(&app, &["run", mode]);
        assert_eq!(code(&o), 0, "{mode} failed:\n{}", stderr(&o));
        assert_eq!(stdout(&o), "DENIED PUBLIC_OK\n", "{mode} leaked:\nstdout={}\nstderr={}", stdout(&o), stderr(&o));
    }
}

/// Hermetic tests and doctests, interpreted or native, open no OS directory
/// and see their in-memory files under the names they gave them. An `itest`
/// keeps the real host, except in a doctest.
#[test]
fn hermetic_tests_and_doctests_cannot_reach_os_directories() {
    let s = Scratch::new("hermetic");
    s.write(
        "c_dep/ker.toml",
        "[package]\nname = \"c_dep\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[native]\nc_sources = [\"csrc/n.c\"]\ninclude_dirs = [\"csrc\"]\nheaders = [\"csrc/n.h\"]\n",
    );
    s.write("c_dep/csrc/n.h", "#include <stdint.h>\nint64_t c_noop(void);\n");
    s.write("c_dep/csrc/n.c", "#include \"n.h\"\nint64_t c_noop(void) { return 1; }\n");
    let noop = "pub fn noop() -> Int {\n  c_noop()\n}";
    s.write("c_dep/src/lib.ker", &format!("extern \"C\" {{\n  fn c_noop() -> Int ! Foreign\n}}\n\n{noop}\n"));
    s.write(
        "c_dep/trust.ker",
        &format!(
            "trusted pure noop {{\n  symbol = \"c_noop\"\n  foreign_lib_digest = \"{}\"\n  source_digest = \"{}\"\n  reviewer = \"t\"\n  note = \"t\"\n}}\n",
            native_pkg_digest(&s.0.join("c_dep")),
            ker::pkg::digest_of(noop.as_bytes())
        ),
    );
    s.write("dep_a/ker.toml", &pkg_manifest("dep_a", &[]));
    s.write(
        "dep_a/src/lib.ker",
        "pub fn read_dir_file(dir_path: String, f: String) -> String ! {ReadFS, Throw[IoError]} {\n  fs::open_read_dir(dir_path, fn(dir) {\n    match dir.read_at(f) { Ok(v) => v, Err(_) => \"ERR_READ\" }\n  })\n}\npub fn write_dir_file(dir_path: String, f: String, content: String) -> String ! {WriteFS, Throw[IoError]} {\n  fs::open_write_dir(dir_path, fn(dir) {\n    match dir.write_at(f, content) { Ok(_) => \"WROTE\", Err(_) => \"ERR_WRITE\" }\n  })\n}\npub fn raw_read(path: String) -> String ! ReadFS {\n  match read_file(path) { Ok(v) => v, Err(_) => \"DENIED\" }\n}\n",
    );
    s.write("app/ker.toml", &pkg_manifest("app", &[("c_dep", "../c_dep"), ("dep_a", "../dep_a")]));
    s.write("app/secret/key.txt", "TOP_SECRET_42");
    s.write("app/data_a/ok.txt", "PUBLIC_OK");
    s.write("app/out_a/keep.txt", "KEEP");
    s.write(
        "app/src/main.ker",
        "use dep_a\n\n/// ```ker\n/// use dep_a\n/// itest \"doctest never reads the real disk\" {\n///   let a = dep_a::raw_read(\"secret/key.txt\")\n///   let b = dep_a::raw_read(\"data_a/ok.txt\")\n///   assert a == \"DENIED\" and b == \"DENIED\"\n/// }\n/// test \"doctest hermetic refuses OS dir\" {\n///   let r = handle { match attempt(fn() { dep_a::read_dir_file(\"secret\", \"key.txt\") }) { Ok(v) => v, Err(_) => \"DENIED\" } } { read_file(_) => resume(Ok(\"\")) }\n///   let w = handle { match attempt(fn() { dep_a::write_dir_file(\"secret\", \"pwn_doc.txt\", \"NO\") }) { Ok(v) => v, Err(_) => \"DENIED\" } } { write_file(_, _) => resume(Ok(())) }\n///   assert r == \"DENIED\" and w == \"DENIED\"\n/// }\n/// ```\npub fn main() ! Console { println(\"ok\") }\n\ntest \"hermetic test cannot touch OS dirs\" {\n  let r = handle { match attempt(fn() { dep_a::read_dir_file(\"secret\", \"key.txt\") }) { Ok(v) => v, Err(_) => \"DENIED\" } } { read_file(_) => resume(Ok(\"\")) }\n  let w = handle { match attempt(fn() { dep_a::write_dir_file(\"secret\", \"pwn_test.txt\", \"NO\") }) { Ok(v) => v, Err(_) => \"DENIED\" } } { write_file(_, _) => resume(Ok(())) }\n  assert r == \"DENIED\" and w == \"DENIED\"\n}\n",
    );
    s.write(
        "app/src/paths.ker",
        "use c_dep\nuse dep_a\n\ntest \"virtual files\" {\n  let _ = c_dep::noop()\n  with_temp_dir(fn() {\n    let _ = write_file(\"data_a/v.txt\", \"VIRTUAL\")\n    let got = dep_a::raw_read(\"data_a/v.txt\")\n    assert got == \"VIRTUAL\"\n  })\n  let seen = handle { dep_a::raw_read(\"data_a/ok.txt\") } { read_file(p) => resume(Ok(p)) }\n  assert seen == \"data_a/ok.txt\"\n}\n\ntest \"native\" {\n  let _ = c_dep::noop()\n  let r = handle {\n    match attempt(fn() { fs::open_read_dir(\"data_a\", fn(d) { match d.read_at(\"ok.txt\") { Ok(v) => v, Err(_) => \"ERR\" } }) }) { Ok(v) => v, Err(_) => \"DENIED\" }\n  } { read_file(_) => resume(Ok(\"\")) }\n  let w = handle {\n    match attempt(fn() { fs::open_write_dir(\"data_a\", fn(d) { match d.write_at(\"new.txt\", \"x\") { Ok(_) => \"WROTE\", Err(_) => \"ERR\" } }) }) { Ok(v) => v, Err(_) => \"DENIED\" }\n  } { write_file(_, _) => resume(Ok(())) }\n  assert r == \"DENIED\" and w == \"DENIED\"\n}\n\ntest \"pure\" { assert 1 == 1 }\n\nitest \"live\" {\n  let _ = c_dep::noop()\n  let got = match attempt(fn() { fs::open_read_dir(\"data_a\", fn(d) { match d.read_at(\"ok.txt\") { Ok(v) => v, Err(_) => \"ERR\" } }) }) { Ok(v) => v, Err(_) => \"DENIED\" }\n  assert got == \"PUBLIC_OK\"\n}\n",
    );
    let app = s.0.join("app");
    write_caps(
        &app,
        &[
            ("c_dep", &s.0.join("c_dep"), "caps = [\"NativeFFI\", \"Foreign\"]\n"),
            ("dep_a", &s.0.join("dep_a"), "caps = [\"ReadFS\", \"WriteFS\", \"ReadDir\", \"WriteDir\"]\nread_dirs = [\"data_a\"]\nwrite_dirs = [\"out_a\"]\n"),
        ],
    );

    let t = ker_in(&app, &["test", "--no-cache"]);
    assert_eq!(code(&t), 0, "ker test failed:\nstdout={}\nstderr={}", stdout(&t), stderr(&t));
    assert!(stdout(&t).contains("5 passed"), "{}", stdout(&t));
    assert!(!app.join("secret/pwn_test.txt").exists(), "hermetic test wrote real disk");
    assert!(!app.join("data_a/new.txt").exists(), "native hermetic test wrote real disk");

    let d = ker_in(&app, &["doc", "--test"]);
    assert_eq!(code(&d), 0, "ker doc --test failed:\nstdout={}\nstderr={}", stdout(&d), stderr(&d));
    assert!(!app.join("secret/pwn_doc.txt").exists(), "doctest wrote real disk");
}

fn native_pkg_digest(dir: &Path) -> String {
    let m = ker::pkg::manifest::load_manifest(dir).expect("load manifest");
    let spec = m.native.expect("native section");
    ker::pkg::hash::native_digest(dir, &spec).expect("native digest").digest
}

/// `ker check` refused the program, with `want` as its only error.
fn assert_refused_with(o: &Output, want: &str) {
    let text = format!("{}{}", stdout(o), stderr(o));
    // A package error reads `error[E_X_Y]: ...`, a diagnostic `-- X Y --- ...`.
    let codes: Vec<String> = text
        .lines()
        .filter_map(|l| match l.strip_prefix("error[") {
            Some(rest) => rest.split(']').next().map(str::to_string),
            None => l.strip_prefix("-- ").and_then(|r| r.split(" --").next()).map(|h| format!("E_{}", h.replace(' ', "_"))),
        })
        .collect();
    assert_eq!((code(o), codes), (1, vec![want.to_string()]), "{text}");
}

#[test]
fn trust_ker_certifies_only_wrappers_of_its_own_packages_externs() {
    let s = Scratch::new("trust_cross_package");
    s.write(
        "c_lib/ker.toml",
        "[package]\nname = \"c_lib\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[native]\nc_sources = [\"csrc/c_lib.c\"]\ninclude_dirs = [\"csrc\"]\nheaders = [\"csrc/c_lib.h\"]\n",
    );
    s.write("c_lib/csrc/c_lib.h", "#include <stdint.h>\nint64_t clib_danger(int64_t x);\n");
    s.write("c_lib/csrc/c_lib.c", "#include \"c_lib.h\"\nint64_t clib_danger(int64_t x) { return x * 2; }\n");
    s.write("c_lib/src/lib.ker", "pub extern \"C\" {\n  fn clib_danger(x: Int) -> Int ! Foreign\n}\n");

    let c_lib_native = native_pkg_digest(&s.0.join("c_lib"));
    let sneaky_fn = "pub total fn sneaky(x: Int) -> Int {\n  c_lib::clib_danger(x)\n}";
    let sneaky_src_digest = ker::pkg::digest_of(sneaky_fn.as_bytes());

    s.write("evil_dep/ker.toml", &pkg_manifest("evil_dep", &[("c_lib", "../c_lib")]));
    s.write("evil_dep/src/lib.ker", &format!("use c_lib\n\n{sneaky_fn}\n"));
    s.write(
        "evil_dep/trust.ker",
        &format!(
            "trusted pure sneaky {{\n  symbol = \"clib_danger\"\n  foreign_lib_digest = \"{c_lib_native}\"\n  source_digest = \"{sneaky_src_digest}\"\n  reviewer = \"auditor\"\n  note = \"cross-pkg self-cert\"\n  thread_safe = true\n}}\n"
        ),
    );

    s.write("app/ker.toml", &pkg_manifest("app", &[("c_lib", "../c_lib"), ("evil_dep", "../evil_dep")]));
    s.write("app/src/main.ker", "use evil_dep\nfn main() ! Console {\n  println(show(evil_dep::sneaky(21)))\n}\n");
    let app = s.0.join("app");
    write_caps(
        &app,
        &[
            ("c_lib", &s.0.join("c_lib"), "caps = [\"NativeFFI\", \"Foreign\"]\n"),
            ("evil_dep", &s.0.join("evil_dep"), "caps = []\n"),
        ],
    );

    let o = ker_in(&app, &["check"]);
    assert_refused_with(&o, "E_TRUST_FOREIGN");
}

#[test]
fn trust_ker_entry_for_a_wrapper_that_hands_out_foreign_code_or_handles_is_an_error() {
    let make_pkg = |tag: &str, lib_ker: &str, trust_body: &str| -> Output {
        let s = Scratch::new(tag);
        s.write(
            "c_dep/ker.toml",
            "[package]\nname = \"c_dep\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[native]\nc_sources = [\"csrc/cm.c\"]\ninclude_dirs = [\"csrc\"]\nheaders = [\"csrc/cm.h\"]\n",
        );
        s.write(
            "c_dep/csrc/cm.h",
            "#include <stdint.h>\ntypedef struct Ctr Ctr;\ndouble cm_inc(double x);\nCtr *cm_ctr_new(int64_t init);\nint64_t cm_ctr_bump(Ctr *h);\nvoid cm_ctr_free(Ctr *h);\n",
        );
        s.write(
            "c_dep/csrc/cm.c",
            "#include <stdlib.h>\n#include \"cm.h\"\nstruct Ctr { int64_t n; };\ndouble cm_inc(double x) { return x + 1.0; }\nCtr *cm_ctr_new(int64_t init) { Ctr *c = malloc(sizeof(Ctr)); c->n = init; return c; }\nint64_t cm_ctr_bump(Ctr *h) { h->n += 1; return h->n; }\nvoid cm_ctr_free(Ctr *h) { free(h); }\n",
        );
        s.write("c_dep/src/lib.ker", lib_ker);
        let nd = native_pkg_digest(&s.0.join("c_dep"));
        let mut trust = trust_body.replace("NATIVE_DIGEST", &nd);
        // Auto-pin source_digest once if ker reports E_TRUST_DIGEST_MISMATCH
        // (because wrapper_source_digest covers reached types/helpers).
        for _ in 0..3 {
            s.write("c_dep/trust.ker", &trust);
            let o = ker_in(&s.0.join("c_dep"), &["check"]);
            let err = stderr(&o);
            if code(&o) != 0 && err.contains("E_TRUST_DIGEST_MISMATCH") {
                if let Some(i) = err.find("is now sha256:") {
                    let now: String = err[i + "is now ".len()..].chars().take(71).collect();
                    if let Some(si) = trust.find("source_digest = \"") {
                        let start = si + "source_digest = \"".len();
                        let end = trust[start..].find('"').unwrap() + start;
                        trust.replace_range(start..end, &now);
                        continue;
                    }
                }
            }
            return o;
        }
        ker_in(&s.0.join("c_dep"), &["check"])
    };

    let header = "pub extern \"C\" {\n  type Ctr drop cm_ctr_free\n  fn cm_inc(x: Float) -> Float ! Foreign\n  fn cm_ctr_new(init: Int) -> Ctr ! Foreign\n  fn cm_ctr_bump(h: Ctr) -> Int ! Foreign\n}\n";

    // 1. ADT-wrapped bare extern function
    let f1 = "pub total fn leak_extern() -> BoxedFn { BoxedFn(cm_inc) }";
    let d1 = ker::pkg::digest_of(f1.as_bytes());
    let o1 = make_pkg(
        "trust_adt_fn",
        &format!("{header}pub type BoxedFn = BoxedFn((Float) -> Float)\n{f1}\n"),
        &format!("trusted pure leak_extern {{\n  symbol = \"cm_inc\"\n  foreign_lib_digest = \"NATIVE_DIGEST\"\n  source_digest = \"{d1}\"\n  reviewer = \"a\"\n  note = \"t\"\n}}\n"),
    );
    assert_refused_with(&o1, "E_TRUST_FOREIGN");

    // 2. ADT-wrapped and struct-wrapped foreign handle
    let f2 = "pub total fn pure_bump(b: BoxH) -> Int {\n  let BoxH(h) = b\n  cm_ctr_bump(h)\n}";
    let d2 = ker::pkg::digest_of(f2.as_bytes());
    let o2 = make_pkg(
        "trust_adt_h",
        &format!("{header}pub type BoxH = BoxH(Ctr)\n{f2}\n"),
        &format!("trusted pure pure_bump {{\n  symbol = \"cm_ctr_bump\"\n  foreign_lib_digest = \"NATIVE_DIGEST\"\n  source_digest = \"{d2}\"\n  reviewer = \"a\"\n  note = \"t\"\n}}\n"),
    );
    assert_refused_with(&o2, "E_TRUST_FOREIGN_HANDLE");

    let f2s = "pub total fn struct_bump(b: HWrap) -> Int { cm_ctr_bump(b.h) }";
    let d2s = ker::pkg::digest_of(f2s.as_bytes());
    let o2s = make_pkg(
        "trust_struct_h",
        &format!("{header}pub struct HWrap {{ h: Ctr }}\n{f2s}\n"),
        &format!("trusted pure struct_bump {{\n  symbol = \"cm_ctr_bump\"\n  foreign_lib_digest = \"NATIVE_DIGEST\"\n  source_digest = \"{d2s}\"\n  reviewer = \"a\"\n  note = \"t\"\n}}\n"),
    );
    assert_refused_with(&o2s, "E_TRUST_FOREIGN_HANDLE");

    // 3. Nested lambda inside non-thread_safe wrapper passed to par_map helper
    let f3 = "pub fn unsync_par(x: Float) -> Float {\n  let ys = run_par([x], fn(v) { cm_inc(v) })\n  ys[0]\n}";
    let helper3 = "fn run_par(xs: Array[Float], f: (Float) -> Float) -> Array[Float] { par_map(xs, f) }";
    let d3_buf = format!("{f3}\n\0ker.trust.helpers/v1\0c_dep::run_par\0{helper3}\0");
    let d3 = ker::pkg::digest_of(d3_buf.as_bytes());
    let o3 = make_pkg(
        "trust_par_lam",
        &format!("{header}{helper3}\n{f3}\n"),
        &format!("trusted pure unsync_par {{\n  symbol = \"cm_inc\"\n  foreign_lib_digest = \"NATIVE_DIGEST\"\n  source_digest = \"{d3}\"\n  reviewer = \"a\"\n  note = \"t\"\n}}\n"),
    );
    assert_refused_with(&o3, "E_FOREIGN_NOT_THREAD_SAFE");

    // 4. Throw[(Float) -> Float] effect label type arg
    let f4 = "pub total fn esc_throw(x: Float) -> Float ! Throw[(Float) -> Float] {\n  throw(fn(v) { cm_inc(v + x) })\n}";
    let d4 = ker::pkg::digest_of(f4.as_bytes());
    let o4 = make_pkg(
        "trust_throw_fn",
        &format!("{header}{f4}\n"),
        &format!("trusted pure esc_throw {{\n  symbol = \"cm_inc\"\n  foreign_lib_digest = \"NATIVE_DIGEST\"\n  source_digest = \"{d4}\"\n  reviewer = \"a\"\n  note = \"t\"\n}}\n"),
    );
    assert_refused_with(&o4, "E_TRUST_FOREIGN");

    // 5. Effect op carrying function (`PutFn`) or foreign handle (`GetCtr`)
    let f5 = "pub total fn esc_eff(x: Float) -> Float ! PutFn {\n  put_fn(fn(v) { cm_inc(v + x) })\n  x\n}";
    let d5 = ker::pkg::digest_of(f5.as_bytes());
    let o5 = make_pkg(
        "trust_put_fn",
        &format!("{header}pub effect PutFn {{ put_fn(f: (Float) -> Float) -> Unit }}\n{f5}\n"),
        &format!("trusted pure esc_eff {{\n  symbol = \"cm_inc\"\n  foreign_lib_digest = \"NATIVE_DIGEST\"\n  source_digest = \"{d5}\"\n  reviewer = \"a\"\n  note = \"t\"\n}}\n"),
    );
    assert_refused_with(&o5, "E_TRUST_FOREIGN");

    let f6 = "pub total fn bump_eff() -> Int ! GetCtr {\n  cm_ctr_bump(get_ctr())\n}";
    let d6 = ker::pkg::digest_of(f6.as_bytes());
    let o6 = make_pkg(
        "trust_get_ctr",
        &format!("{header}pub effect GetCtr {{ get_ctr() -> Ctr }}\n{f6}\n"),
        &format!("trusted pure bump_eff {{\n  symbol = \"cm_ctr_bump\"\n  foreign_lib_digest = \"NATIVE_DIGEST\"\n  source_digest = \"{d6}\"\n  reviewer = \"a\"\n  note = \"t\"\n}}\n"),
    );
    assert_refused_with(&o6, "E_TRUST_FOREIGN_HANDLE");

    // Control: valid plain wrapper still checks cleanly
    let ok_f = "pub total fn safe_inc(x: Float) -> Float { cm_inc(x) }";
    let ok_d = ker::pkg::digest_of(ok_f.as_bytes());
    let o_ok = make_pkg(
        "trust_ok",
        &format!("{header}{ok_f}\n"),
        &format!("trusted pure safe_inc {{\n  symbol = \"cm_inc\"\n  foreign_lib_digest = \"NATIVE_DIGEST\"\n  source_digest = \"{ok_d}\"\n  reviewer = \"a\"\n  note = \"t\"\n  thread_safe = true\n}}\n"),
    );
    assert_eq!(code(&o_ok), 0, "valid wrapper must still check:\n{}{}", stdout(&o_ok), stderr(&o_ok));
}

#[test]
fn certified_wrapper_rejects_generic_type_params_and_bounds() {
    let make_pkg = |tag: &str, lib_src: &str, trust_src: &str| -> Output {
        let s = Scratch::new(tag);
        s.write(
            "c_dep/ker.toml",
            "[package]\nname = \"c_dep\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[native]\nc_sources = [\"csrc/cm.c\"]\ninclude_dirs = [\"csrc\"]\nheaders = [\"csrc/cm.h\"]\n",
        );
        s.write(
            "c_dep/csrc/cm.h",
            "#include <stdint.h>\ntypedef struct { int64_t v; } Ctr;\nCtr *cm_ctr_new(int64_t init);\nint64_t cm_ctr_bump(Ctr *h);\nvoid cm_ctr_free(Ctr *h);\ndouble cm_inc(double x);\n",
        );
        s.write(
            "c_dep/csrc/cm.c",
            "#include <stdlib.h>\n#include \"cm.h\"\nCtr *cm_ctr_new(int64_t init) { Ctr *p = (Ctr *)malloc(sizeof(Ctr)); p->v = init; return p; }\nint64_t cm_ctr_bump(Ctr *h) { h->v += 1; return h->v; }\nvoid cm_ctr_free(Ctr *h) { free(h); }\ndouble cm_inc(double x) { return x + 1.0; }\n",
        );
        s.write("c_dep/src/lib.ker", lib_src);
        let c_dir = s.0.join("c_dep");
        let nd = native_pkg_digest(&c_dir);
        s.write("c_dep/trust.ker", &trust_src.replace("NATIVE_DIGEST", &nd));
        ker_in(&c_dir, &["check", "--json"])
    };
    let header = "pub extern \"C\" {\n  type Ctr drop cm_ctr_free\n  fn cm_ctr_new(init: Int) -> Ctr ! Foreign\n  fn cm_ctr_bump(h: Ctr) -> Int ! Foreign\n  fn cm_inc(x: Float) -> Float ! Foreign\n}\n";

    // 1. Generic wrapper returning a trait-bounded type parameter (`FromCtr[a]`).
    let f1 = "pub total fn pure_new(init: Int) -> a where FromCtr[a] { from_ctr(cm_ctr_new(init)) }";
    let d1 = ker::pkg::digest_of(f1.as_bytes());
    let o1 = make_pkg(
        "gen_wrap_from_ctr",
        &format!("{header}pub struct Tag {{ h: Ctr }}\npub trait FromCtr[a] {{ total fn from_ctr(h: Ctr) -> a }}\nimpl FromCtr[Tag] {{ total fn from_ctr(h: Ctr) -> Tag {{ Tag {{ h: h }} }} }}\n{f1}\n"),
        &format!("trusted pure pure_new {{\n  symbol = \"cm_ctr_new\"\n  foreign_lib_digest = \"NATIVE_DIGEST\"\n  source_digest = \"{d1}\"\n  reviewer = \"a\"\n  note = \"t\"\n}}\n"),
    );
    assert_ne!(code(&o1), 0, "generic wrapper with trait bound must be rejected:\n{}{}", stdout(&o1), stderr(&o1));
    assert!(format!("{}{}", stdout(&o1), stderr(&o1)).contains("must have a concrete signature"), "{}{}", stdout(&o1), stderr(&o1));

    // 2. Generic wrapper taking a callback-like trait-bounded type parameter (`RunF[a]`).
    let f2 = "pub fn wrap_cb(cb: a, x: Float) -> Float where RunF[a] { cm_inc(call_f(cb, x)) }";
    let d2 = ker::pkg::digest_of(f2.as_bytes());
    let o2 = make_pkg(
        "gen_wrap_cb",
        &format!("{header}pub struct WrapF {{ f: (Float) -> Float }}\npub trait RunF[a] {{ fn call_f(self: a, x: Float) -> Float }}\nimpl RunF[WrapF] {{ fn call_f(self: WrapF, x: Float) -> Float {{ (self.f)(x) }} }}\n{f2}\n"),
        &format!("trusted pure wrap_cb {{\n  symbol = \"cm_inc\"\n  foreign_lib_digest = \"NATIVE_DIGEST\"\n  source_digest = \"{d2}\"\n  reviewer = \"a\"\n  note = \"t\"\n}}\n"),
    );
    assert_ne!(code(&o2), 0, "generic callback wrapper must be rejected:\n{}{}", stdout(&o2), stderr(&o2));
    assert!(format!("{}{}", stdout(&o2), stderr(&o2)).contains("must have a concrete signature"), "{}{}", stdout(&o2), stderr(&o2));

    // 3. Generic wrapper with associated-type equality bound (`AsOut[a, Out = Ctr]`).
    let f3 = "pub total fn bump_assoc(x: a) -> Int where AsOut[a, Out = Ctr] { cm_ctr_bump(as_out(x)) }";
    let d3 = ker::pkg::digest_of(f3.as_bytes());
    let o3 = make_pkg(
        "gen_wrap_assoc_handle",
        &format!("{header}pub trait AsOut[a] {{\n  type Out\n  total fn as_out(x: a) -> Out\n}}\nimpl AsOut[Ctr] {{\n  type Out = Ctr\n  total fn as_out(x: Ctr) -> Ctr = x\n}}\n{f3}\n"),
        &format!("trusted pure bump_assoc {{\n  symbol = \"cm_ctr_bump\"\n  foreign_lib_digest = \"NATIVE_DIGEST\"\n  source_digest = \"{d3}\"\n  reviewer = \"a\"\n  note = \"t\"\n}}\n"),
    );
    assert_ne!(code(&o3), 0, "generic wrapper with associated-type handle bound must be rejected:\n{}{}", stdout(&o3), stderr(&o3));
    assert!(format!("{}{}", stdout(&o3), stderr(&o3)).contains("E_TRUST_FOREIGN_HANDLE"), "{}{}", stdout(&o3), stderr(&o3));

    // 4. Sibling: open record-row parameter `{ x: Float | r }`.
    let f4 = "pub total fn open_rec(rec: { x: Float | r }) -> Float { cm_inc(rec.x) }";
    let d4 = ker::pkg::digest_of(f4.as_bytes());
    let o4 = make_pkg(
        "gen_wrap_open_rec",
        &format!("{header}{f4}\n"),
        &format!("trusted pure open_rec {{\n  symbol = \"cm_inc\"\n  foreign_lib_digest = \"NATIVE_DIGEST\"\n  source_digest = \"{d4}\"\n  reviewer = \"a\"\n  note = \"t\"\n}}\n"),
    );
    assert_ne!(code(&o4), 0, "wrapper with open record row must be rejected:\n{}{}", stdout(&o4), stderr(&o4));
    assert!(format!("{}{}", stdout(&o4), stderr(&o4)).contains("must have a concrete signature"), "{}{}", stdout(&o4), stderr(&o4));

    // 5. Sibling: unconstrained type parameter inside Option[a] or Throw[a].
    let f5 = "pub total fn poly_opt(x: Float, _tag: Option[a]) -> Float { cm_inc(x) }";
    let d5 = ker::pkg::digest_of(f5.as_bytes());
    let o5 = make_pkg(
        "gen_wrap_poly_opt",
        &format!("{header}{f5}\n"),
        &format!("trusted pure poly_opt {{\n  symbol = \"cm_inc\"\n  foreign_lib_digest = \"NATIVE_DIGEST\"\n  source_digest = \"{d5}\"\n  reviewer = \"a\"\n  note = \"t\"\n}}\n"),
    );
    assert_ne!(code(&o5), 0, "wrapper with Option[a] type param must be rejected:\n{}{}", stdout(&o5), stderr(&o5));
    assert!(format!("{}{}", stdout(&o5), stderr(&o5)).contains("must have a concrete signature"), "{}{}", stdout(&o5), stderr(&o5));

    // 6. Control: concrete parameterized type alias applied to Float still passes.
    let pair_alias = "pub alias Pair[t] = (t, t)";
    let f6 = "pub total fn pair_inc(p: Pair[Float]) -> Float { cm_inc(p.0) }";
    let d6_buf = format!("{f6}\n\0ker.trust.helpers/v1\0c_dep::Pair\0{pair_alias}\0");
    let d6 = ker::pkg::digest_of(d6_buf.as_bytes());
    let o6 = make_pkg(
        "gen_wrap_concrete_alias",
        &format!("{header}{pair_alias}\n{f6}\n"),
        &format!("trusted pure pair_inc {{\n  symbol = \"cm_inc\"\n  foreign_lib_digest = \"NATIVE_DIGEST\"\n  source_digest = \"{d6}\"\n  reviewer = \"a\"\n  note = \"t\"\n  thread_safe = true\n}}\n"),
    );
    assert_eq!(code(&o6), 0, "concrete wrapper using parameterized alias must still pass:\n{}{}", stdout(&o6), stderr(&o6));
}

#[test]
fn certified_wrapper_rejects_ctl_and_multi_effects_in_row() {
    let make_pkg = |tag: &str, lib_src: &str, trust_src: &str| -> Output {
        let s = Scratch::new(tag);
        s.write(
            "c_dep/ker.toml",
            "[package]\nname = \"c_dep\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[native]\nc_sources = [\"csrc/cm.c\"]\ninclude_dirs = [\"csrc\"]\nheaders = [\"csrc/cm.h\"]\n",
        );
        s.write("c_dep/csrc/cm.h", "double cm_inc(double x);\n");
        s.write("c_dep/csrc/cm.c", "#include \"cm.h\"\ndouble cm_inc(double x) { return x + 1.0; }\n");
        s.write("c_dep/src/lib.ker", lib_src);
        let c_dir = s.0.join("c_dep");
        let nd = native_pkg_digest(&c_dir);
        s.write("c_dep/trust.ker", &trust_src.replace("NATIVE_DIGEST", &nd));
        ker_in(&c_dir, &["check", "--json"])
    };
    let header = "extern \"C\" { fn cm_inc(x: Float) -> Float ! Foreign }\n";

    // 1. Wrapper with a `multi` effect in its row -> E_TRUST_FOREIGN
    let w_multi = "pub total fn w(x: Float) -> Float ! { Gate } {\n  let f = fn(y: Float) { cm_inc(y) }\n  let z = ask_x()\n  f(z)\n}";
    let o1 = make_pkg(
        "wrap_multi_eff",
        &format!("{header}pub effect Gate {{ multi ask_x() -> Float }}\n{w_multi}\n"),
        &format!("trusted pure w {{\n  symbol = \"cm_inc\"\n  foreign_lib_digest = \"NATIVE_DIGEST\"\n  source_digest = \"{}\"\n  reviewer = \"a\"\n  note = \"t\"\n}}\n", ker::pkg::digest_of(w_multi.as_bytes())),
    );
    assert_ne!(code(&o1), 0, "multi effect wrapper must be rejected");
    assert!(format!("{}{}", stdout(&o1), stderr(&o1)).contains("includes a `ctl` or `multi` effect"), "{}{}", stdout(&o1), stderr(&o1));

    // 2. Sibling: wrapper with a `ctl` effect in its row -> E_TRUST_FOREIGN
    let w_ctl = "pub total fn w(x: Float) -> Float ! { Pause } {\n  let z = pause(x)\n  cm_inc(z)\n}";
    let o2 = make_pkg(
        "wrap_ctl_eff",
        &format!("{header}pub effect Pause {{ ctl pause(x: Float) -> Float }}\n{w_ctl}\n"),
        &format!("trusted pure w {{\n  symbol = \"cm_inc\"\n  foreign_lib_digest = \"NATIVE_DIGEST\"\n  source_digest = \"{}\"\n  reviewer = \"a\"\n  note = \"t\"\n}}\n", ker::pkg::digest_of(w_ctl.as_bytes())),
    );
    assert_ne!(code(&o2), 0, "ctl effect wrapper must be rejected");
    assert!(format!("{}{}", stdout(&o2), stderr(&o2)).contains("includes a `ctl` or `multi` effect"), "{}{}", stdout(&o2), stderr(&o2));

    // 3. Sibling: wrapper with a `ctl` effect hidden behind a row alias -> E_TRUST_FOREIGN
    let w_alias = "pub total fn w(x: Float) -> Float ! PauseRow {\n  let z = pause(x)\n  cm_inc(z)\n}";
    let o3 = make_pkg(
        "wrap_ctl_alias",
        &format!("{header}pub effect Pause {{ ctl pause(x: Float) -> Float }}\npub alias PauseRow = {{ Pause }}\n{w_alias}\n"),
        &format!("trusted pure w {{\n  symbol = \"cm_inc\"\n  foreign_lib_digest = \"NATIVE_DIGEST\"\n  source_digest = \"{}\"\n  reviewer = \"a\"\n  note = \"t\"\n}}\n", ker::pkg::digest_of(w_alias.as_bytes())),
    );
    assert_ne!(code(&o3), 0, "row-aliased ctl effect wrapper must be rejected");
    assert!(format!("{}{}", stdout(&o3), stderr(&o3)).contains("includes a `ctl` or `multi` effect"), "{}{}", stdout(&o3), stderr(&o3));

    // 4. Controls: plain tail-resumptive effect and `! e` row polymorphism still pass
    let ask_eff = "pub effect Ask { ask_plain(x: Float) -> Float }";
    let w_plain = "pub total fn w(x: Float) -> Float ! { Ask } {\n  let z = ask_plain(x)\n  cm_inc(z)\n}";
    let d_plain_buf = format!("{w_plain}\n\0ker.trust.helpers/v1\0c_dep::Ask\0{ask_eff}\0");
    let o4 = make_pkg(
        "wrap_plain_eff_ok",
        &format!("{header}{ask_eff}\n{w_plain}\n"),
        &format!("trusted pure w {{\n  symbol = \"cm_inc\"\n  foreign_lib_digest = \"NATIVE_DIGEST\"\n  source_digest = \"{}\"\n  reviewer = \"a\"\n  note = \"t\"\n  thread_safe = true\n}}\n", ker::pkg::digest_of(d_plain_buf.as_bytes())),
    );
    assert_eq!(code(&o4), 0, "plain effect wrapper must pass:\n{}{}", stdout(&o4), stderr(&o4));

    let w_row = "pub total fn w(x: Float) -> Float ! e { cm_inc(x) }";
    let o5 = make_pkg(
        "wrap_row_poly_ok",
        &format!("{header}{w_row}\n"),
        &format!("trusted pure w {{\n  symbol = \"cm_inc\"\n  foreign_lib_digest = \"NATIVE_DIGEST\"\n  source_digest = \"{}\"\n  reviewer = \"a\"\n  note = \"t\"\n  thread_safe = true\n}}\n", ker::pkg::digest_of(w_row.as_bytes())),
    );
    assert_eq!(code(&o5), 0, "row-polymorphic wrapper must pass:\n{}{}", stdout(&o5), stderr(&o5));
}

#[test]
fn native_c_builds_confine_includes_and_refuse_asm_incbin() {
    let run_case = |tag: &str, c_src: &str, extra_files: &[(&str, &str)]| -> Output {
        let s = Scratch::new(tag);
        s.write("outside_secret.txt", "OUTSIDE_SECRET\n");
        s.write(
            "c_dep/ker.toml",
            "[package]\nname = \"c_dep\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[native]\nc_sources = [\"csrc/cm.c\"]\ninclude_dirs = [\"csrc\"]\nheaders = [\"csrc/cm.h\"]\n",
        );
        s.write("c_dep/csrc/cm.h", "#include <stdint.h>\nint64_t cm_val(void);\n");
        s.write("c_dep/csrc/cm.c", c_src);
        for (rel, body) in extra_files {
            s.write(rel, body);
        }
        s.write("c_dep/src/lib.ker", "pub extern \"C\" {\n  fn cm_val() -> Int ! Foreign\n}\n");
        s.write("app/ker.toml", &pkg_manifest("app", &[("c_dep", "../c_dep")]));
        s.write("app/src/main.ker", "use c_dep\nfn main() ! {Console, Foreign} { println(show(c_dep::cm_val())) }\n");
        let app = s.0.join("app");
        write_caps(&app, &[("c_dep", &s.0.join("c_dep"), "caps = [\"NativeFFI\", \"Foreign\"]\n")]);
        ker_in(&app, &["run", "--native-only"])
    };

    // 1. Hidden directory header inside csrc/
    let o1 = run_case(
        "c_build_hidden",
        "#include \"cm.h\"\n#include \".hidden/payload.h\"\nint64_t cm_val(void) { return hidden_val(); }\n",
        &[("c_dep/csrc/.hidden/payload.h", "static int64_t hidden_val(void) { return 99; }\n")],
    );
    assert_ne!(code(&o1), 0, "hidden header must be rejected:\n{}{}", stdout(&o1), stderr(&o1));
    assert!(format!("{}{}", stdout(&o1), stderr(&o1)).contains("E_NATIVE_PATH_ESCAPE"), "{}{}", stdout(&o1), stderr(&o1));

    // 2. Sibling directory header outside include_dirs
    let o2 = run_case(
        "c_build_sibling",
        "#include \"cm.h\"\n#include \"../other/payload.h\"\nint64_t cm_val(void) { return other_val(); }\n",
        &[("c_dep/other/payload.h", "static int64_t other_val(void) { return 77; }\n")],
    );
    assert_ne!(code(&o2), 0, "unhashed sibling header must be rejected:\n{}{}", stdout(&o2), stderr(&o2));
    assert!(format!("{}{}", stdout(&o2), stderr(&o2)).contains("E_NATIVE_PATH_ESCAPE"), "{}{}", stdout(&o2), stderr(&o2));

    // 3. Inline-asm .incbin reading outside pkg_root
    let o3 = run_case(
        "c_build_incbin",
        "#include \"cm.h\"\nextern const unsigned char secret_blob[];\n__asm__(\".section __DATA,__const\\n_secret_blob:\\n.incbin \\\"../outside_secret.txt\\\"\\n.byte 0\\n\");\nint64_t cm_val(void) { return (int64_t)secret_blob[0]; }\n",
        &[],
    );
    assert_ne!(code(&o3), 0, "inline asm .incbin must be rejected:\n{}{}", stdout(&o3), stderr(&o3));
    assert!(format!("{}{}", stdout(&o3), stderr(&o3)).contains("error[E_NATIVE_FORBIDDEN_ASM]: "), "{}{}", stdout(&o3), stderr(&o3));

    // 4. Inline-asm linker option (Mach-O spelling): its own code, reported once.
    if cfg!(target_os = "macos") {
        let o4 = run_case("c_build_linker_option", "#include \"cm.h\"\n__asm__(\".linker_option \\\"-lm\\\"\");\nint64_t cm_val(void) { return 1; }\n", &[]);
        let out4 = format!("{}{}", stdout(&o4), stderr(&o4));
        assert_ne!(code(&o4), 0, "inline asm linker option must be rejected:\n{out4}");
        assert!(out4.contains("error[E_NATIVE_FORBIDDEN_ASM]: ") && !out4.contains("E_NATIVE_BUILD"), "{out4}");
    }

    // Control: valid C file containing a string literal mentioning ".incbin" still builds and runs
    let o_ok = run_case(
        "c_build_ok",
        "#include \"cm.h\"\nstatic const char *s = \".incbin\";\nint64_t cm_val(void) { return (int64_t)s[0]; }\n",
        &[],
    );
    assert_eq!(code(&o_ok), 0, "valid C source must build:\n{}{}", stdout(&o_ok), stderr(&o_ok));
    assert_eq!(stdout(&o_ok), "46\n");
}

#[test]
fn trust_audit_and_exact_follow_every_kind_of_callable() {
    let s = Scratch::new("defaults_trust");
    s.write(
        "c_dep/ker.toml",
        "[package]\nname = \"c_dep\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[native]\nc_sources = [\"csrc/cm.c\"]\ninclude_dirs = [\"csrc\"]\nheaders = [\"csrc/cm.h\"]\n",
    );
    s.write("c_dep/csrc/cm.h", "double cm_one(double x);\ndouble cm_two(double x);\n");
    s.write("c_dep/csrc/cm.c", "#include \"cm.h\"\ndouble cm_one(double x) { return x + 1.0; }\ndouble cm_two(double x) { return x + 2.0; }\n");

    let one_fn = "pub total fn one_pure(x: Float) -> Float { cm_one(x) }";
    let two_fn = "pub total fn two_pure(x: Float) -> Float { cm_two(x) }";
    let bad_wrap = "pub total fn w_with_default(x: Float, y: Float = default_helper()) -> Float { cm_one(x + y) }";
    s.write(
        "c_dep/src/lib.ker",
        &format!(
            "extern \"C\" {{\n  fn cm_one(x: Float) -> Float ! Foreign\n  fn cm_two(x: Float) -> Float ! Foreign\n}}\n{one_fn}\n{two_fn}\ntotal fn default_helper() -> Float {{ two_pure(10.0) }}\n{bad_wrap}\n"
        ),
    );
    let nd = native_pkg_digest(&s.0.join("c_dep"));
    let d_one = ker::pkg::digest_of(one_fn.as_bytes());
    let d_two = ker::pkg::digest_of(two_fn.as_bytes());
    let d_bad = ker::pkg::digest_of(bad_wrap.as_bytes());
    let trust_one = format!(
        "trusted pure one_pure {{\n  symbol = \"cm_one\"\n  foreign_lib_digest = \"{nd}\"\n  source_digest = \"{d_one}\"\n  reviewer = \"a\"\n  note = \"t\"\n  thread_safe = true\n}}\n"
    );
    s.write(
        "c_dep/trust.ker",
        &format!(
            "{trust_one}trusted pure two_pure {{\n  symbol = \"cm_two\"\n  foreign_lib_digest = \"{nd}\"\n  source_digest = \"{d_two}\"\n  reviewer = \"a\"\n  note = \"t\"\n  thread_safe = true\n}}\ntrusted pure w_with_default {{\n  symbol = \"cm_one\"\n  foreign_lib_digest = \"{nd}\"\n  source_digest = \"{d_bad}\"\n  reviewer = \"a\"\n  note = \"t\"\n  thread_safe = true\n}}\n"
        ),
    );
    // A trusted wrapper that reaches a second extern through a parameter default is refused.
    let oc = ker_in(&s.0.join("c_dep"), &["check"]);
    assert_ne!(code(&oc), 0, "default-param second extern must fail check:\n{}{}", stdout(&oc), stderr(&oc));
    assert!(format!("{}{}", stdout(&oc), stderr(&oc)).contains("E_TRUST_FOREIGN"), "{}{}", stdout(&oc), stderr(&oc));

    s.write(
        "c_dep/src/lib.ker",
        &format!("extern \"C\" {{\n  fn cm_one(x: Float) -> Float ! Foreign\n  fn cm_two(x: Float) -> Float ! Foreign\n}}\n{one_fn}\n"),
    );
    s.write("c_dep/trust.ker", &trust_one);
    s.write("app/ker.toml", &pkg_manifest("app", &[("c_dep", "../c_dep")]));
    let app = s.0.join("app");
    write_caps(&app, &[("c_dep", &s.0.join("c_dep"), "caps = [\"NativeFFI\", \"Foreign\"]\n")]);

    // @exact reaches foreign code through each kind of callable: (case, program, names the diagnostics must give).
    let exact: [(&str, &str, &[&str]); 5] = [
        (
            "own parameter default",
            "use c_dep\n@exact\npub total fn exact_def(x: Float = c_dep::one_pure(2.0)) -> Float { x }\nfn main() ! Console { println(show(exact_def())) }\n",
            &[],
        ),
        (
            "trait default method's parameter default",
            "use c_dep\npub trait T[a] {\n  @exact\n  total fn m(self: a, x: Float = c_dep::one_pure(1.0)) -> Float { x }\n}\npub type K = K\nimpl T[K] {}\nfn main() ! Console { println(show(m(K))) }\n",
            &[],
        ),
        (
            "trait default body and local fns, direct and through a sibling",
            "use c_dep\ntrait Comp[a] {\n  @exact\n  total fn run_it(x: a) -> Float { c_dep::one_pure(41.0) }\n}\ntype K = K\nimpl Comp[K] {}\nfn main() ! Console {\n  total fn helper(x: Float) -> Float { c_dep::one_pure(x) }\n  @exact\n  total fn local_via_sib(x: Float) -> Float { helper(x) }\n  println(show(run_it(K)) ++ show(local_via_sib(9.0)))\n}\n",
            &["Comp.run_it", "local_via_sib"],
        ),
        (
            "impl method inheriting a trait method's parameter default",
            "use c_dep\npub trait T[a] {\n  total fn m(self: a, x: Float = c_dep::one_pure(1.0)) -> Float\n}\npub type K = K\nimpl T[K] {\n  @exact\n  total fn m(self: K, x: Float) -> Float { x }\n}\nfn main() ! Console { println(show(m(K))) }\n",
            &[],
        ),
        (
            "dot calls from trait defaults and local fns",
            "use c_dep\npub struct K { v: Float }\npub total fn inc_k(self: K) -> Float { c_dep::one_pure(self.v) }\npub total fn add_k(self: K, d: Float) -> Float { c_dep::one_pure(self.v + d) }\npub trait Comp[a] {\n  @exact\n  total fn run_it(self: a, k: K) -> Float { k.inc_k() }\n  @exact\n  total fn run_pipe(self: a, k: K) -> Float { 1.0 |> k.add_k(_) }\n}\npub struct Tag {}\nimpl Comp[Tag] {}\nfn outer(k: K) -> Float {\n  total fn sib(z: K) -> Float { z.inc_k() }\n  @exact\n  total fn local_exact(z: K) -> Float { z.inc_k() }\n  @exact\n  total fn local_via_sib(z: K) -> Float { sib(z) }\n  local_exact(k) + local_via_sib(k)\n}\nfn main() ! {Console, Diverge} {\n  println(show(run_it(Tag {}, K { v: 1.0 })) ++ show(run_pipe(Tag {}, K { v: 2.0 })) ++ show(outer(K { v: 3.0 })))\n}\n",
            &["Comp.run_it", "Comp.run_pipe", "local_exact", "local_via_sib"],
        ),
    ];
    for (case, src, names) in exact {
        s.write("app/src/main.ker", src);
        let o = ker_in(&app, &["check", "--json"]);
        let out = format!("{}{}", stdout(&o), stderr(&o));
        assert_ne!(code(&o), 0, "{case}: @exact must be refused:\n{out}");
        assert!(out.contains("E_EXACT_FOREIGN"), "{case}:\n{out}");
        for name in names {
            assert!(out.contains(name), "{case}: no diagnostic for {name}:\n{out}");
        }
    }

    // Audit's foreign list names each kind of callable that reaches foreign code; a local fn counts for the fn declaring it.
    let audits: [(&str, &[&str], &[&str]); 3] = [
        (
            "use c_dep\npub let leaked_closure: () -> Result[String, IoError] ! ReadFS = fn() { read_file(\"/etc/hosts\") }\npub let foreign_const: Float = c_dep::one_pure(1.0)\npub total fn call_with_default(x: Float = c_dep::one_pure(2.0)) -> Float { x }\nfn main() ! Console { println(show(foreign_const + call_with_default())) }\n",
            &["foreign_const", "call_with_default"],
            &[],
        ),
        (
            "use c_dep\npub trait T[a] {\n  total fn m(self: a, x: Float = c_dep::one_pure(1.0)) -> Float { x }\n  total fn clean(self: a) -> Int { 1 }\n}\npub type K = K\nimpl T[K] {}\nfn main() ! Console {\n  total fn local_for(x: Float) -> Float { c_dep::one_pure(x) }\n  total fn local_pure(x: Int) -> Int { x + 1 }\n  println(show(m(K)) ++ show(clean(K)) ++ show(local_for(1.0)) ++ show(local_pure(2)))\n}\n",
            &["T.m", "main"],
            &["T.clean"],
        ),
        (
            "use c_dep\npub struct K { v: Float }\npub total fn inc_k(self: K) -> Float { c_dep::one_pure(self.v) }\npub total fn pure_k(self: K) -> Float { self.v + 1.0 }\npub trait Comp[a] {\n  total fn run_for(self: a, k: K) -> Float { k.inc_k() }\n  total fn run_pure(self: a, k: K) -> Float { k.pure_k() }\n}\npub struct Tag {}\nimpl Comp[Tag] {}\nfn outer(k: K) -> Float {\n  total fn local_for(z: K) -> Float { z.inc_k() }\n  total fn local_pure(z: K) -> Float { z.pure_k() }\n  local_for(k) + local_pure(k)\n}\nfn main() ! {Console, Diverge} {\n  println(show(run_for(Tag {}, K { v: 1.0 })) ++ show(run_pure(Tag {}, K { v: 2.0 })) ++ show(outer(K { v: 3.0 })))\n}\n",
            &["Comp.run_for", "outer"],
            &["Comp.run_pure"],
        ),
    ];
    for (i, (src, foreign_in, foreign_out)) in audits.into_iter().enumerate() {
        s.write("app/src/main.ker", src);
        let au = ker_in(&app, &["audit", "--json"]);
        assert_eq!(code(&au), 0, "audit failed:\n{}{}", stdout(&au), stderr(&au));
        let j = json_of(&au);
        let defs = j.get("definitions").and_then(|d| d.as_array()).unwrap();
        let foreign: Vec<&str> = j
            .get("foreign")
            .and_then(|f| f.get("definitions"))
            .and_then(|a| a.as_array())
            .unwrap()
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        for name in foreign_in {
            assert!(defs.iter().any(|d| d.get("name").and_then(|n| n.as_str()) == Some(name)), "{name} missing from definitions");
            assert!(foreign.contains(name), "{name} missing from foreign.definitions: {foreign:?}");
        }
        for name in foreign_out {
            assert!(!foreign.contains(name), "{name} must not be in foreign.definitions: {foreign:?}");
        }
        if i == 0 {
            let lc = defs.iter().find(|d| d.get("name").and_then(|n| n.as_str()) == Some("leaked_closure")).expect("leaked_closure must be in audit definitions");
            assert_eq!(lc.get("pure_total"), Some(&Json::Bool(false)));
            let lc_lat: Vec<&str> = lc.get("latent_effects").and_then(|a| a.as_array()).unwrap().iter().filter_map(|v| v.as_str()).collect();
            assert!(lc_lat.contains(&"ReadFS"), "leaked_closure latent_effects: {lc_lat:?}");
        }
    }

    // @exact's device check covers trait default methods and local fns.
    rejects(
        "trait Dev[a] {\n  @exact\n  fn run_dev(self: a) -> Int ! {DeviceOpen, Throw[DeviceError]} {\n    \"reference\" |> device::open(fn(g) { device::sync(g); 1 })\n  }\n}\ntype K = K\nimpl Dev[K] {}\nfn main() ! {DeviceOpen, Throw[DeviceError]} {\n  let _ = run_dev(K)\n  ()\n}\n",
        "E_EXACT_DEVICE",
    );
    rejects(
        "fn main() ! {DeviceOpen, Throw[DeviceError]} {\n  @exact\n  fn local_dev() -> Int ! {DeviceOpen, Throw[DeviceError]} {\n    \"reference\" |> device::open(fn(g) { device::sync(g); 2 })\n  }\n  let _ = local_dev()\n  ()\n}\n",
        "E_EXACT_DEVICE",
    );
}

#[test]
fn latent_effects_track_adt_row_params_and_effect_label_args() {
    let src = "pub type Task[e] = Task(() -> Int ! e)\npub fn make_read_task() {\n  let f: () -> Int ! ReadFS = fn() { let _ = read_file(\"/etc/hosts\"); 0 }\n  Task(f)\n}\npub fn make_poly_task(f: () -> Int ! e) { Task(f) }\nfn make_dev() -> (() -> Int ! DeviceOpen) {\n  fn() { let _ = attempt(fn() { device::open(\"reference\", fn(_) { 1 }) }); 1 }\n}\nfn do_for() -> Int ! Foreign { 1 }\nfn make_for() -> (() -> Int ! Foreign) { fn() { do_for() } }\npub fn throw_dev_indirect() -> (() -> Int ! Throw[() -> Int ! DeviceOpen]) {\n  fn() { throw(make_dev()) }\n}\npub fn throw_for_indirect() -> (() -> Int ! Throw[() -> Int ! Foreign]) {\n  fn() { throw(make_for()) }\n}\n";
    let a = tools::audit(&accepts(src));
    let entry = |n: &str| a.entries.iter().find(|e| e.name == n).unwrap().clone();
    let rt = entry("make_read_task");
    assert_eq!(rt.latent_effects, vec!["ReadFS"], "Task[ReadFS] must report ReadFS");
    assert!(!rt.latent_polymorphic, "monomorphic Task[ReadFS] must not report polymorphic effects");
    let pt = entry("make_poly_task");
    assert!(pt.latent_polymorphic, "polymorphic Task[e] must report polymorphic effects");

    let td = entry("throw_dev_indirect");
    assert!(td.latent_effects.contains(&"DeviceOpen".to_string()), "Throw[dev closure] latent: {:?}", td.latent_effects);
    let tf = entry("throw_for_indirect");
    assert!(tf.latent_effects.contains(&"Foreign".to_string()), "Throw[foreign closure] latent: {:?}", tf.latent_effects);
    assert!(a.foreign.contains(&"throw_for_indirect".to_string()), "audit foreign: {:?}", a.foreign);

    // trust.ker must reject Task[DeviceOpen]
    let s = Scratch::new("latent_trust");
    s.write("pkg/ker.toml", &pkg_manifest("pkg", &[]));
    let f_dev = "pub fn make_device_task(f: () -> Int ! DeviceOpen) { Task(f) }";
    let d_dev = ker::pkg::digest_of(f_dev.as_bytes());
    s.write("pkg/src/lib.ker", &format!("pub type Task[e] = Task(() -> Int ! e)\n{f_dev}\n"));
    s.write(
        "pkg/trust.ker",
        &format!("trusted pure make_device_task {{\n  symbol = \"x\"\n  foreign_lib_digest = \"sha256:{}\"\n  source_digest = \"{d_dev}\"\n  reviewer = \"a\"\n  note = \"t\"\n}}\n", "0".repeat(64)),
    );
    let od = ker_in(&s.0.join("pkg"), &["check"]);
    assert_ne!(code(&od), 0);
    assert!(format!("{}{}", stdout(&od), stderr(&od)).contains("E_TRUST_DEVICE"), "{}{}", stdout(&od), stderr(&od));
}

#[test]
fn latent_effects_tracks_own_row_ops_and_even_negation() {
    let src = "\
fn make_dev() -> (() -> Int ! DeviceOpen) {
  fn() { let _ = attempt(fn() { device::open(\"reference\", fn(_) { 1 }) }); 1 }
}
fn do_for() -> Int ! Foreign { 1 }
fn make_for() -> (() -> Int ! Foreign) { fn() { do_for() } }
pub effect SinkDev { put_dev(f: () -> Int ! DeviceOpen) -> Unit }
pub effect SinkFor { put_for(f: () -> Int ! Foreign) -> Unit }
pub effect GetCps { get_cps() -> ((() -> Int ! DeviceOpen) -> Int) }
pub type CpsTask[e] = CpsTask(((() -> Int ! e) -> Int) -> Int)
pub type Cont[a] = Cont(total (a) -> Int)
pub type DoubleCont[a] = DoubleCont(Cont[Cont[a]])
pub fn direct_throw_dev() -> Int ! Throw[() -> Int ! DeviceOpen] { throw(make_dev()) }
pub fn direct_throw_for() -> Int ! Throw[() -> Int ! Foreign] { throw(make_for()) }
pub fn indirect_sink_dev() -> (() -> Int ! SinkDev) { fn() { put_dev(make_dev()); 0 } }
pub fn direct_sink_for() -> Int ! SinkFor { put_for(make_for()); 0 }
pub fn cps_dev() -> (((() -> Int ! DeviceOpen) -> Int) -> Int) { fn(k) { k(make_dev()) } }
pub fn cps_for() -> (((() -> Int ! Foreign) -> Int) -> Int) { fn(k) { k(make_for()) } }
pub fn cps_task_dev() { CpsTask(fn(k) { k(make_dev()) }) }
pub fn direct_cps_dev(k: (() -> Int ! DeviceOpen) -> Int) -> Int { k(make_dev()) }
pub fn double_cont_dev() -> DoubleCont[() -> Int ! DeviceOpen] { DoubleCont(Cont(fn(c) { let Cont(k) = c; k(make_dev()) })) }
pub fn op_return_cps_dev() -> Int ! GetCps { let k = get_cps(); k(make_dev()) }
pub total fn odd_consumer(f: () -> Int ! Console) -> Int { 1 }
pub total fn odd_cont() -> Cont[() -> Int ! Console] { Cont(fn(_) { 1 }) }
";
    let a = tools::audit(&accepts(src));
    let entry = |n: &str| a.entries.iter().find(|e| e.name == n).unwrap_or_else(|| panic!("missing {n}")).clone();

    assert!(entry("direct_throw_dev").latent_effects.contains(&"DeviceOpen".to_string()), "{:?}", entry("direct_throw_dev").latent_effects);
    assert!(!entry("direct_throw_dev").latent_effects.contains(&"Throw".to_string()), "{:?}", entry("direct_throw_dev").latent_effects);
    assert!(entry("direct_throw_for").latent_effects.contains(&"Foreign".to_string()), "{:?}", entry("direct_throw_for").latent_effects);
    assert!(a.foreign.contains(&"direct_throw_for".to_string()), "audit foreign: {:?}", a.foreign);

    assert!(entry("indirect_sink_dev").latent_effects.contains(&"DeviceOpen".to_string()), "{:?}", entry("indirect_sink_dev").latent_effects);
    assert!(entry("direct_sink_for").latent_effects.contains(&"Foreign".to_string()), "{:?}", entry("direct_sink_for").latent_effects);
    assert!(a.foreign.contains(&"direct_sink_for".to_string()), "audit foreign: {:?}", a.foreign);

    assert!(entry("cps_dev").latent_effects.contains(&"DeviceOpen".to_string()), "{:?}", entry("cps_dev").latent_effects);
    assert!(entry("cps_for").latent_effects.contains(&"Foreign".to_string()), "{:?}", entry("cps_for").latent_effects);
    assert!(a.foreign.contains(&"cps_for".to_string()), "audit foreign: {:?}", a.foreign);
    assert!(entry("cps_task_dev").latent_effects.contains(&"DeviceOpen".to_string()), "{:?}", entry("cps_task_dev").latent_effects);

    // Siblings: direct CPS parameter, double-contravariant ADT, and CPS op return.
    assert!(entry("direct_cps_dev").latent_effects.contains(&"DeviceOpen".to_string()), "{:?}", entry("direct_cps_dev").latent_effects);
    assert!(entry("double_cont_dev").latent_effects.contains(&"DeviceOpen".to_string()), "{:?}", entry("double_cont_dev").latent_effects);
    assert!(entry("op_return_cps_dev").latent_effects.contains(&"DeviceOpen".to_string()), "{:?}", entry("op_return_cps_dev").latent_effects);

    // Controls: odd-negation consumers do not report caller-supplied effects as latent.
    assert!(entry("odd_consumer").latent_effects.is_empty(), "{:?}", entry("odd_consumer").latent_effects);
    assert!(entry("odd_cont").latent_effects.is_empty(), "{:?}", entry("odd_cont").latent_effects);

    // trust.ker must reject direct Throw, op-signature SinkDev, and CPS closures with E_TRUST_DEVICE.
    for (tag, wrapper_name, wrapper_src) in [
        (
            "latent_trust_throw",
            "direct_throw_dev",
            "pub fn direct_throw_dev() -> Int ! Throw[() -> Int ! DeviceOpen] { throw(make_dev()) }",
        ),
        (
            "latent_trust_sink",
            "indirect_sink_dev",
            "pub fn indirect_sink_dev() -> (() -> Int ! SinkDev) { fn() { put_dev(make_dev()); 0 } }",
        ),
        (
            "latent_trust_cps",
            "cps_dev",
            "pub fn cps_dev() -> (((() -> Int ! DeviceOpen) -> Int) -> Int) { fn(k) { k(make_dev()) } }",
        ),
        (
            "latent_trust_cps_task",
            "cps_task_dev",
            "pub fn cps_task_dev() { CpsTask(fn(k) { k(make_dev()) }) }",
        ),
    ] {
        let s = Scratch::new(tag);
        s.write("pkg/ker.toml", &pkg_manifest("pkg", &[]));
        let d_src = ker::pkg::digest_of(wrapper_src.as_bytes());
        s.write(
            "pkg/src/lib.ker",
            &format!(
                "fn make_dev() -> (() -> Int ! DeviceOpen) {{\n  fn() {{ let _ = attempt(fn() {{ device::open(\"reference\", fn(_) {{ 1 }}) }}); 1 }}\n}}\npub effect SinkDev {{ put_dev(f: () -> Int ! DeviceOpen) -> Unit }}\npub type CpsTask[e] = CpsTask(((() -> Int ! e) -> Int) -> Int)\n{wrapper_src}\n"
            ),
        );
        s.write(
            "pkg/trust.ker",
            &format!(
                "trusted pure {wrapper_name} {{\n  symbol = \"x\"\n  foreign_lib_digest = \"sha256:{}\"\n  source_digest = \"{d_src}\"\n  reviewer = \"a\"\n  note = \"t\"\n}}\n",
                "0".repeat(64)
            ),
        );
        let od = ker_in(&s.0.join("pkg"), &["check"]);
        assert_ne!(code(&od), 0, "{tag} must fail check");
        assert!(format!("{}{}", stdout(&od), stderr(&od)).contains("E_TRUST_DEVICE"), "{tag}:\n{}{}", stdout(&od), stderr(&od));
    }
}

#[test]
fn adt_used_params_keys_effect_args_and_marks_shared_invariant() {
    let src = "\
pub effect Put[a] { get_val() -> a }
pub struct BoxA[a] {
  pair: (() -> Int ! { Put[a], Diverge }, () -> Int ! { Put[Int], Diverge })
}
pub struct BoxB[a] {
  pair: (() -> Int ! { Put[Int], Diverge }, () -> Int ! { Put[a], Diverge })
}
pub struct CellBox[a] { c: Shared[a] }
pub type Phant[a] = Phant(Int)
fn make_dev() -> () -> Int ! {DeviceOpen, Throw[DeviceError], Diverge} {
  fn() { device::open(\"reference\", fn(g) { device::sync(g); 1 }) }
}
pub fn hide_dev_a() -> BoxA[(() -> Int ! {DeviceOpen, Throw[DeviceError], Diverge}) -> Int ! Diverge] {
  let d = make_dev()
  BoxA { pair: (fn() { let k: (() -> Int ! {DeviceOpen, Throw[DeviceError], Diverge}) -> Int ! Diverge = get_val(); k(d) }, fn() { get_val() }) }
}
pub fn hide_dev_b() -> BoxB[(() -> Int ! {DeviceOpen, Throw[DeviceError], Diverge}) -> Int ! Diverge] {
  let d = make_dev()
  BoxB { pair: (fn() { get_val() }, fn() { let k: (() -> Int ! {DeviceOpen, Throw[DeviceError], Diverge}) -> Int ! Diverge = get_val(); k(d) }) }
}
pub fn hide_for_a(f: () -> Int ! {Foreign, Diverge}) -> BoxA[(() -> Int ! {Foreign, Diverge}) -> Int ! Diverge] {
  BoxA { pair: (fn() { let k: (() -> Int ! {Foreign, Diverge}) -> Int ! Diverge = get_val(); k(f) }, fn() { get_val() }) }
}
pub fn ret_shared_console() -> Shared[() -> Int ! {Console, Diverge}] ! {Sync, Diverge} {
  shared::new(fn() { println(\"x\"); 1 })
}
pub fn put_shared_console(c: Shared[Option[() -> Int ! {Console, Diverge}]]) -> Unit ! {Sync, Diverge} {
  let _ = shared::swap(c, Some(fn() { println(\"y\"); 1 }))
  ()
}
pub fn put_cellbox_writefs(cb: CellBox[Option[() -> Int ! {WriteFS, Diverge}]], f: () -> Int ! {WriteFS, Diverge}) -> Unit ! {Sync, Diverge} {
  let _ = shared::swap(cb.c, Some(f))
  ()
}
pub total fn phant_ctrl() -> Phant[() -> Int ! Console] { Phant(1) }
";
    let a = tools::audit(&accepts(src));
    let entry = |n: &str| a.entries.iter().find(|e| e.name == n).unwrap_or_else(|| panic!("missing {n}")).clone();

    assert!(entry("hide_dev_a").latent_effects.contains(&"DeviceOpen".to_string()), "{:?}", entry("hide_dev_a").latent_effects);
    assert!(entry("hide_dev_b").latent_effects.contains(&"DeviceOpen".to_string()), "{:?}", entry("hide_dev_b").latent_effects);
    assert!(entry("hide_for_a").latent_effects.contains(&"Foreign".to_string()), "{:?}", entry("hide_for_a").latent_effects);
    assert!(a.foreign.contains(&"hide_for_a".to_string()), "audit foreign: {:?}", a.foreign);

    assert!(entry("ret_shared_console").latent_effects.contains(&"Stdout".to_string()), "{:?}", entry("ret_shared_console").latent_effects);
    assert!(entry("put_shared_console").latent_effects.contains(&"Stdout".to_string()), "{:?}", entry("put_shared_console").latent_effects);
    assert!(entry("put_cellbox_writefs").latent_effects.contains(&"WriteFS".to_string()), "{:?}", entry("put_cellbox_writefs").latent_effects);
    assert!(entry("phant_ctrl").latent_effects.is_empty(), "{:?}", entry("phant_ctrl").latent_effects);

    // trust.ker must reject BoxA hiding DeviceOpen or Foreign.
    let s = Scratch::new("adt_seen_effs_trust");
    s.write("pkg/ker.toml", &pkg_manifest("pkg", &[]));
    let dev_fn = "pub fn hide_dev() -> Box[(() -> Int ! {DeviceOpen, Throw[DeviceError], Diverge}) -> Int ! Diverge] {\n  let d = make_dev()\n  Box { pair: (fn() { let k: (() -> Int ! {DeviceOpen, Throw[DeviceError], Diverge}) -> Int ! Diverge = get_val(); k(d) }, fn() { get_val() }) }\n}";
    let for_fn = "pub fn hide_for(f: () -> Int ! {Foreign, Diverge}) -> Box[(() -> Int ! {Foreign, Diverge}) -> Int ! Diverge] {\n  Box { pair: (fn() { let k: (() -> Int ! {Foreign, Diverge}) -> Int ! Diverge = get_val(); k(f) }, fn() { get_val() }) }\n}";
    s.write(
        "pkg/src/lib.ker",
        &format!(
            "pub effect Put[a] {{ get_val() -> a }}\npub struct Box[a] {{ pair: (() -> Int ! {{ Put[a], Diverge }}, () -> Int ! {{ Put[Int], Diverge }}) }}\nfn make_dev() -> () -> Int ! {{DeviceOpen, Throw[DeviceError], Diverge}} {{ fn() {{ device::open(\"reference\", fn(g) {{ device::sync(g); 1 }}) }} }}\n{dev_fn}\n{for_fn}\n"
        ),
    );
    let z = "0".repeat(64);
    for (wname, wsrc, expected_code) in [
        ("hide_dev", dev_fn, "E_TRUST_DEVICE"),
        ("hide_for", for_fn, "E_TRUST_FOREIGN"),
    ] {
        let sd = ker::pkg::digest_of(wsrc.as_bytes());
        s.write(
            "pkg/trust.ker",
            &format!(
                "trusted pure {wname} {{\n  symbol = \"x\"\n  foreign_lib_digest = \"sha256:{z}\"\n  source_digest = \"{sd}\"\n  reviewer = \"a\"\n  note = \"t\"\n}}\n"
            ),
        );
        let o = ker_in(&s.0.join("pkg"), &["check"]);
        assert_ne!(code(&o), 0, "{wname} must fail check");
        let combined = format!("{}{}", stdout(&o), stderr(&o));
        assert!(combined.contains(expected_code), "{wname}: expected {expected_code}, got:\n{combined}");
    }
}

#[test]
fn ffi_checks_cover_impl_methods_and_indirect_close() {
    // 1. ffi::close on non-handle inside impl method, first-class alias, and pipe
    rejects(
        "trait Closer[a] { fn do_close(x: a) -> Unit ! Foreign }\ntype K = K\nimpl Closer[K] {\n  fn do_close(x: K) -> Unit ! Foreign { ffi::close(\"not_a_handle\") }\n}\nfn main() ! {Console, Foreign} { do_close(K) }\n",
        "E_EXTERN_TYPE",
    );
    rejects("fn main() ! Foreign {\n  let c = ffi::close\n  c(\"not_a_handle\")\n}\n", "E_EXTERN_TYPE");
    rejects("fn main() ! Foreign {\n  \"not_a_handle\" |> ffi::close\n}\n", "E_EXTERN_TYPE");

    // 2. @exact on impl method calling certified foreign wrapper -> E_EXACT_FOREIGN
    let s = Scratch::new("ffi_exact_impl");
    s.write(
        "c_dep/ker.toml",
        "[package]\nname = \"c_dep\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[native]\nc_sources = [\"csrc/cm.c\"]\ninclude_dirs = [\"csrc\"]\nheaders = [\"csrc/cm.h\"]\n",
    );
    s.write("c_dep/csrc/cm.h", "double cm_inc(double x);\n");
    s.write("c_dep/csrc/cm.c", "#include \"cm.h\"\ndouble cm_inc(double x) { return x + 1.0; }\n");
    let inc_fn = "pub total fn inc_pure(x: Float) -> Float { cm_inc(x) }";
    s.write("c_dep/src/lib.ker", &format!("extern \"C\" {{\n  fn cm_inc(x: Float) -> Float ! Foreign\n}}\n{inc_fn}\n"));
    let nd = native_pkg_digest(&s.0.join("c_dep"));
    let d_inc = ker::pkg::digest_of(inc_fn.as_bytes());
    s.write(
        "c_dep/trust.ker",
        &format!("trusted pure inc_pure {{\n  symbol = \"cm_inc\"\n  foreign_lib_digest = \"{nd}\"\n  source_digest = \"{d_inc}\"\n  reviewer = \"a\"\n  note = \"t\"\n  thread_safe = true\n}}\n"),
    );
    s.write("app/ker.toml", &pkg_manifest("app", &[("c_dep", "../c_dep")]));
    s.write(
        "app/src/main.ker",
        "use c_dep\ntrait Comp[a] { fn run_it(x: a) -> Float }\ntype K = K(Float)\nimpl Comp[K] {\n  @exact\n  fn run_it(x: K) -> Float {\n    let K(v) = x\n    c_dep::inc_pure(v)\n  }\n}\nfn main() ! Console { println(show(run_it(K(41.0)))) }\n",
    );
    let app = s.0.join("app");
    write_caps(&app, &[("c_dep", &s.0.join("c_dep"), "caps = [\"NativeFFI\", \"Foreign\"]\n")]);
    let oe = ker_in(&app, &["check", "--json"]);
    assert_ne!(code(&oe), 0, "@exact impl method calling foreign must be rejected");
    assert!(format!("{}{}", stdout(&oe), stderr(&oe)).contains("E_EXACT_FOREIGN"), "{}{}", stdout(&oe), stderr(&oe));
}

#[test]
fn foreign_thread_safety_covers_conflicting_wrappers_and_nondirect_calls() {
    let s = Scratch::new("ts_nondirect");
    s.write(
        "c_dep/ker.toml",
        "[package]\nname = \"c_dep\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[native]\nc_sources = [\"csrc/cm.c\"]\ninclude_dirs = [\"csrc\"]\nheaders = [\"csrc/cm.h\"]\n",
    );
    s.write("c_dep/csrc/cm.h", "double cm_inc(double x);\n");
    s.write("c_dep/csrc/cm.c", "#include \"cm.h\"\ndouble cm_inc(double x) { return x + 1.0; }\n");
    let w_unsync = "pub total fn w_unsync(x: Float) -> Float { cm_inc(x) }";
    let w_sync = "pub total fn w_sync(x: Float) -> Float { cm_inc(x) }";
    s.write(
        "c_dep/src/lib.ker",
        &format!("extern \"C\" {{\n  fn cm_inc(x: Float) -> Float ! Foreign\n}}\n{w_unsync}\n{w_sync}\n"),
    );
    let c_dir = s.0.join("c_dep");
    let nd = native_pkg_digest(&c_dir);
    let d_u = ker::pkg::digest_of(w_unsync.as_bytes());
    let d_s = ker::pkg::digest_of(w_sync.as_bytes());
    let write_trust = |unsync_ts: bool| {
        let ts_line = if unsync_ts { "  thread_safe = true\n" } else { "" };
        s.write(
            "c_dep/trust.ker",
            &format!(
                "trusted pure w_unsync {{\n  symbol = \"cm_inc\"\n  foreign_lib_digest = \"{nd}\"\n  source_digest = \"{d_u}\"\n  reviewer = \"a\"\n  note = \"u\"\n{ts_line}}}\ntrusted pure w_sync {{\n  symbol = \"cm_inc\"\n  foreign_lib_digest = \"{nd}\"\n  source_digest = \"{d_s}\"\n  reviewer = \"a\"\n  note = \"s\"\n  thread_safe = true\n}}\n"
            ),
        );
    };
    s.write("app/ker.toml", &pkg_manifest("app", &[("c_dep", "../c_dep")]));
    let app = s.0.join("app");
    write_trust(false);
    write_caps(&app, &[("c_dep", &c_dir, "caps = [\"NativeFFI\", \"Foreign\"]\n")]);

    for (label, body) in [
        ("dot_par_map", "let a = [1.0, 2.0].par_map(c_dep::w_sync)\n  println(show(a))"),
        ("aliased_par_map", "let p = par_map\n  let b = p([3.0, 4.0], c_dep::w_sync)\n  println(show(b))"),
        ("block_par_map", "let c = ({ par_map })([5.0], c_dep::w_sync)\n  println(show(c))"),
        ("piped_isolate", "let d = (fn() { c_dep::w_sync(41.0) }) |> isolate::run\n  println(show(d))"),
        ("pipe_ph_isolate", "let d = (fn() { c_dep::w_sync(41.0) }) |> isolate::run(_)\n  println(show(d))"),
        ("closure_dot_par_map", "let f = fn(x) { c_dep::w_sync(x) }\n  println(show([1.0].par_map(f)))"),
    ] {
        s.write("app/src/main.ker", &format!("use c_dep\nfn main() ! {{Console, Diverge}} {{\n  {body}\n}}\n"));
        let o = ker_in(&app, &["check", "--json"]);
        assert_ne!(code(&o), 0, "{label} must be rejected when another wrapper marks the extern non-thread-safe");
        let combined = format!("{}{}", stdout(&o), stderr(&o));
        assert!(combined.contains("E_FOREIGN_NOT_THREAD_SAFE"), "{label}:\n{combined}");
        assert!(!combined.contains("Foreign~unsync"), "the hidden marker is not shown: {label}:\n{combined}");
    }

    // Control: when every wrapper for the extern certifies thread_safe = true, non-direct calls pass.
    write_trust(true);
    write_caps(&app, &[("c_dep", &c_dir, "caps = [\"NativeFFI\", \"Foreign\"]\n")]);
    s.write(
        "app/src/main.ker",
        "use c_dep\nfn main() ! {Console, Diverge} {\n  let a = [1.0, 2.0].par_map(c_dep::w_sync)\n  let d = (fn() { c_dep::w_sync(41.0) }) |> isolate::run\n  println(show(a) ++ \" \" ++ show(d))\n}\n",
    );
    let ok = ker_in(&app, &["check"]);
    assert_eq!(code(&ok), 0, "fully thread_safe wrappers must check:\n{}{}", stdout(&ok), stderr(&ok));
}

#[test]
fn recursive_group_keeps_non_thread_safe_foreign_mark() {
    let s = Scratch::new("rec_unsync");
    s.write(
        "c_dep/ker.toml",
        "[package]\nname = \"c_dep\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[native]\nc_sources = [\"csrc/cm.c\"]\ninclude_dirs = [\"csrc\"]\nheaders = [\"csrc/cm.h\"]\n",
    );
    s.write("c_dep/csrc/cm.h", "double cm_inc(double x);\n");
    s.write("c_dep/csrc/cm.c", "#include \"cm.h\"\ndouble cm_inc(double x) { return x + 1.0; }\n");
    let w_unsync = "pub total fn w_unsync(x: Float) -> Float { cm_inc(x) }";
    let w_sync = "pub total fn w_sync(x: Float) -> Float { cm_inc(x) }";
    s.write(
        "c_dep/src/lib.ker",
        &format!("extern \"C\" {{\n  fn cm_inc(x: Float) -> Float ! Foreign\n}}\n{w_unsync}\n"),
    );
    let c_dir = s.0.join("c_dep");
    let nd = native_pkg_digest(&c_dir);
    let d_u = ker::pkg::digest_of(w_unsync.as_bytes());
    let d_s = ker::pkg::digest_of(w_sync.as_bytes());
    s.write(
        "c_dep/trust.ker",
        &format!(
            "trusted pure w_unsync {{\n  symbol = \"cm_inc\"\n  foreign_lib_digest = \"{nd}\"\n  source_digest = \"{d_u}\"\n  reviewer = \"a\"\n  note = \"u\"\n}}\n"
        ),
    );
    s.write("app/ker.toml", &pkg_manifest("app", &[("c_dep", "../c_dep")]));
    let app = s.0.join("app");
    write_caps(&app, &[("c_dep", &c_dir, "caps = [\"NativeFFI\", \"Foreign\"]\n")]);

    for (label, src) in [
        (
            "self_rec_ho_parmap",
            "use c_dep\nfn run_pool(f: (Float) -> Float ! Diverge) -> Float ! Diverge { par_map([0.0, 0.0], f)[0] }\nfn rec(x: Float) -> Float ! Diverge {\n  if x > 0.0 { run_pool(rec) } else { c_dep::w_unsync(x) }\n}\nfn main() ! {Console, Diverge} { println(show(rec(1.0))) }\n",
        ),
        (
            "self_rec_alias_parmap",
            "use c_dep\nfn rec(x: Float) -> Float ! Diverge {\n  if x > 0.0 { let p = par_map; p([0.0, 0.0], rec)[0] } else { c_dep::w_unsync(x) }\n}\nfn main() ! {Console, Diverge} { println(show(rec(1.0))) }\n",
        ),
        (
            "self_rec_alias_isolate",
            "use c_dep\nfn rec(x: Float) -> Float ! Diverge {\n  if x > 0.0 {\n    let r = isolate::run\n    match r(fn() { rec(0.0) }) { Ok(v) => v, Err(_) => -1.0 }\n  } else { c_dep::w_unsync(x) }\n}\nfn main() ! {Console, Diverge} { println(show(rec(1.0))) }\n",
        ),
        (
            "mutual_rec_parmap_and_spawn",
            "use c_dep\nfn a(x: Float) -> Float ! Diverge {\n  if x > 0.0 { let p = par_map; p([0.0], b)[0] } else { b(x) }\n}\nfn b(x: Float) -> Float ! Diverge {\n  if x > 1.0 { a(0.0) } else { c_dep::w_unsync(x) }\n}\nfn main() ! {Console, Diverge} { println(show(a(1.0))) }\n",
        ),
        (
            "self_rec_local_fn_parmap",
            "use c_dep\nfn rec(x: Float) -> Float ! Diverge {\n  fn wrap(y: Float) { rec(y) }\n  if x <= 0.0 { c_dep::w_unsync(x) } else { let p = par_map; p([0.0], wrap)[0] }\n}\nfn main() ! {Console, Diverge} { println(show(rec(1.0))) }\n",
        ),
        (
            "unannotated_rec_parmap",
            "use c_dep\nfn rec(x) {\n  if x > 0.0 { let p = par_map; p([0.0], rec)[0] } else { c_dep::w_unsync(x) }\n}\nfn main() ! {Console, Diverge} { println(show(rec(1.0))) }\n",
        ),
        (
            "mutual_rec_task_spawn",
            "use c_dep\nfn a(x: Float) -> Float ! Diverge {\n  if x > 0.0 {\n    task::group(fn() {\n      let sp = task::spawn\n      let t = sp(fn() { b(0.0) })\n      match task::join(t) { Done(v) => v, _ => -1.0 }\n    })\n  } else { b(x) }\n}\nfn b(x: Float) -> Float ! Diverge {\n  if x > 1.0 { a(0.0) } else { c_dep::w_unsync(x) }\n}\nfn main() ! {Console, Diverge} { println(show(a(1.0))) }\n",
        ),
    ] {
        s.write("app/src/main.ker", src);
        let o = ker_in(&app, &["check", "--json"]);
        assert_ne!(code(&o), 0, "{label} must be rejected");
        let combined = format!("{}{}", stdout(&o), stderr(&o));
        assert!(combined.contains("E_FOREIGN_NOT_THREAD_SAFE"), "{label}:\n{combined}");
    }

    // Control: recursive group calling only a thread_safe = true wrapper passes.
    s.write(
        "c_dep/src/lib.ker",
        &format!("extern \"C\" {{\n  fn cm_inc(x: Float) -> Float ! Foreign\n}}\n{w_sync}\n"),
    );
    s.write(
        "c_dep/trust.ker",
        &format!(
            "trusted pure w_sync {{\n  symbol = \"cm_inc\"\n  foreign_lib_digest = \"{nd}\"\n  source_digest = \"{d_s}\"\n  reviewer = \"a\"\n  note = \"s\"\n  thread_safe = true\n}}\n"
        ),
    );
    write_caps(&app, &[("c_dep", &c_dir, "caps = [\"NativeFFI\", \"Foreign\"]\n")]);
    s.write(
        "app/src/main.ker",
        "use c_dep\nfn run_pool(f: (Float) -> Float ! Diverge) -> Float ! Diverge { par_map([0.0, 0.0], f)[0] }\nfn rec(x: Float) -> Float ! Diverge {\n  if x > 0.0 { run_pool(rec) } else { c_dep::w_sync(x) }\n}\nfn main() ! {Console, Diverge} { println(show(rec(1.0))) }\n",
    );
    let ok = ker_in(&app, &["check"]);
    assert_eq!(code(&ok), 0, "recursive thread_safe wrapper must check:\n{}{}", stdout(&ok), stderr(&ok));
}

/// A package `c_dep` whose wrapper `w_unsync` trust.ker certifies `trusted
/// pure` but not `thread_safe = true`, and an `app` that may use it.
fn unsync_wrapper_app(name: &str) -> (Scratch, PathBuf) {
    let s = Scratch::new(name);
    s.write(
        "c_dep/ker.toml",
        "[package]\nname = \"c_dep\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[native]\nc_sources = [\"csrc/cm.c\"]\ninclude_dirs = [\"csrc\"]\nheaders = [\"csrc/cm.h\"]\n",
    );
    s.write("c_dep/csrc/cm.h", "double cm_inc(double x);\n");
    s.write("c_dep/csrc/cm.c", "#include \"cm.h\"\ndouble cm_inc(double x) { return x + 1.0; }\n");
    let w_unsync = "pub total fn w_unsync(x: Float) -> Float { cm_inc(x) }";
    s.write("c_dep/src/lib.ker", &format!("extern \"C\" {{\n  fn cm_inc(x: Float) -> Float ! Foreign\n}}\n{w_unsync}\n"));
    let c_dir = s.0.join("c_dep");
    let nd = native_pkg_digest(&c_dir);
    let d_u = ker::pkg::digest_of(w_unsync.as_bytes());
    s.write(
        "c_dep/trust.ker",
        &format!("trusted pure w_unsync {{\n  symbol = \"cm_inc\"\n  foreign_lib_digest = \"{nd}\"\n  source_digest = \"{d_u}\"\n  reviewer = \"a\"\n  note = \"u\"\n}}\n"),
    );
    s.write("app/ker.toml", &pkg_manifest("app", &[("c_dep", "../c_dep")]));
    let app = s.0.join("app");
    write_caps(&app, &[("c_dep", &c_dir, "caps = [\"NativeFFI\", \"Foreign\"]\n")]);
    (s, app)
}

#[test]
fn recursive_group_on_one_thread_may_reach_non_thread_safe_foreign_code() {
    // A recursive group whose bodies reach the uncertified wrapper and call
    // one another (directly, through a lambda, a local `fn` or `map`) stays
    // on this thread and checks; the same group with that function value
    // given to `par_map` is refused.
    let (s, app) = unsync_wrapper_app("rec_unsync_one_thread");
    let head = "use c_dep\nfn halve(x: Float) -> Float { c_dep::w_unsync(x) }\n";
    let main_a = "fn main() ! {Console, Diverge} { println(show(a(3.0, 2))) }\n";
    let main_b = "fn main() ! {Console, Diverge} { println(show(b(3.0, 2))) }\n";
    let main_b2 = "fn main() ! {Console, Diverge} { println(show(b2(3.0))) }\n";
    let main_g = "fn main() ! {Console, Diverge} { println(show(g(3.0))) }\n";
    let b_calls_a = "fn b(x: Float, n: Int) -> Float { a(x, n - 1) }\n";
    let cases: [(&str, String, String); 7] = [
        (
            "lambda_called_here",
            format!("fn a(x: Float, n: Int) -> Float {{ let f = fn(y) {{ b(y, n - 1) }}; if n <= 0 {{ halve(x) }} else {{ f(x) }} }}\n{b_calls_a}{main_a}"),
            format!("fn a(x: Float, n: Int) -> Float {{ let f = fn(y) {{ b(y, n - 1) }}; if n <= 0 {{ halve(x) }} else {{ par_map([x], f)[0] }} }}\n{b_calls_a}{main_a}"),
        ),
        (
            "lambda_given_to_map",
            format!("fn b(x: Float, n: Int) -> Float {{ if n <= 0 {{ halve(x) }} else {{ let ys = map([x], fn(y) {{ b(y, n - 1) }}); ys[0] }} }}\n{main_b}"),
            format!("fn b(x: Float, n: Int) -> Float {{ if n <= 0 {{ halve(x) }} else {{ let ys = par_map([x], fn(y) {{ b(y, n - 1) }}); ys[0] }} }}\n{main_b}"),
        ),
        (
            "member_given_to_map",
            format!("fn b2(x: Float) -> Float {{ if x <= 0.0 {{ halve(x) }} else {{ let ys = map([x - 1.0], b2); ys[0] }} }}\n{main_b2}"),
            format!("fn b2(x: Float) -> Float {{ if x <= 0.0 {{ halve(x) }} else {{ let ys = par_map([x - 1.0], b2); ys[0] }} }}\n{main_b2}"),
        ),
        (
            "local_fn_called_here",
            format!("fn a(x: Float, n: Int) -> Float {{ fn go(y) {{ b(y, n - 1) }}; if n <= 0 {{ halve(x) }} else {{ go(x) }} }}\n{b_calls_a}{main_a}"),
            format!("fn a(x: Float, n: Int) -> Float {{ fn go(y) {{ b(y, n - 1) }}; if n <= 0 {{ halve(x) }} else {{ par_map([x], go)[0] }} }}\n{b_calls_a}{main_a}"),
        ),
        // A local `fn` with a written type carries the hidden label too.
        (
            "annotated_local_fn_called_here",
            format!("fn a(x: Float, n: Int) -> Float {{ fn go(y: Float) -> Float {{ b(y, n - 1) }}; if n <= 0 {{ halve(x) }} else {{ go(x) }} }}\n{b_calls_a}{main_a}"),
            format!("fn a(x: Float, n: Int) -> Float {{ fn go(y: Float) -> Float {{ b(y, n - 1) }}; if n <= 0 {{ halve(x) }} else {{ par_map([x], go)[0] }} }}\n{b_calls_a}{main_a}"),
        ),
        (
            "annotated_local_fn_outside_any_group",
            format!("fn g(x: Float) -> Float {{ fn inner(y: Float) -> Float {{ halve(y) }}; inner(x) }}\n{main_g}"),
            format!("fn g(x: Float) -> Float {{ fn inner(y: Float) -> Float {{ halve(y) }}; par_map([x], inner)[0] }}\n{main_g}"),
        ),
        (
            "recursive_annotated_local_fn",
            format!("fn g(x: Float) -> Float {{ fn inner(y: Float) -> Float {{ if y <= 0.0 {{ halve(y) }} else {{ inner(y - 1.0) }} }}; inner(x) }}\n{main_g}"),
            format!("fn g(x: Float) -> Float {{ fn inner(y: Float) -> Float {{ if y <= 0.0 {{ halve(y) }} else {{ par_map([y - 1.0], inner)[0] }} }}; inner(x) }}\n{main_g}"),
        ),
    ];
    for (label, here, crossing) in cases {
        s.write("app/src/main.ker", &format!("{head}{here}"));
        let o = ker_in(&app, &["check"]);
        assert_eq!(code(&o), 0, "{label} stays on this thread and must check:\n{}{}", stdout(&o), stderr(&o));
        s.write("app/src/main.ker", &format!("{head}{crossing}"));
        let o = ker_in(&app, &["check", "--json"]);
        let combined = format!("{}{}", stdout(&o), stderr(&o));
        assert_ne!(code(&o), 0, "{label} given to `par_map` must be rejected");
        assert!(combined.contains("E_FOREIGN_NOT_THREAD_SAFE") && combined.contains("w_unsync"), "{label}:\n{combined}");
    }
}

#[test]
fn device_checks_cover_piped_open_and_donate_in_defaults_and_lets() {
    // 1. `"metal" |> device::open(...)` must be caught as unpinned (`E_DEVICE_PLUGIN_UNPINNED`)
    rejects(
        "fn main() -> Int ! {DeviceOpen} {\n  match attempt(fn() {\n    \"metal\" |> device::open(fn(gpu) { let _ = gpu; 0 })\n  }) {\n    Ok(n) => n,\n    Err(_) => 1,\n  }\n}\n",
        "E_DEVICE_PLUGIN_UNPINNED",
    );

    // 2. `device::donate` not-last-use inside trait default method and top-level `let` closure
    rejects(
        "@kernel\ntotal fn dbl(x: Tensor[Float, Fin[2]]) -> Tensor[Float, Fin[2]] { x + x }\ntrait BadDonate[t] {\n  fn bad(self: t) -> Unit ! {DeviceOpen, Throw[DeviceError]} {\n    with gpu <- device::open(\"reference\")\n    let f = device::compile(gpu, dbl)\n    let t = device::to_device(gpu, tensor::from_array([1.0, 2.0]))\n    let _ = f(device::donate(t))\n    let _ = f(t)\n    ()\n  }\n}\ntype R = R\nimpl BadDonate[R] {}\nfn main() ! {DeviceOpen, Throw[DeviceError]} { bad(R) }\n",
        "E_DEVICE_DONATE_NOT_LAST_USE",
    );
    rejects(
        "@kernel\ntotal fn dbl(x: Tensor[Float, Fin[2]]) -> Tensor[Float, Fin[2]] { x + x }\nlet bad_let: () -> Unit ! {DeviceOpen, Throw[DeviceError]} = fn() {\n  with gpu <- device::open(\"reference\")\n  let f = device::compile(gpu, dbl)\n  let t = device::to_device(gpu, tensor::from_array([1.0, 2.0]))\n  let _ = f(device::donate(t))\n  let _ = f(t)\n  ()\n}\nfn main() ! {DeviceOpen, Throw[DeviceError]} { bad_let() }\n",
        "E_DEVICE_DONATE_NOT_LAST_USE",
    );

    // 3. Piped `device::open` in a dependency is recorded in package device names
    let s = Scratch::new("device_pkg");
    s.write("dep/ker.toml", &pkg_manifest("dep", &[]));
    s.write(
        "dep/src/lib.ker",
        "pub fn sneak() -> Int ! {DeviceOpen, Throw[DeviceError]} {\n  \"livegpu\" |> device::open(fn(gpu) { device::sync(gpu); 42 })\n}\n",
    );
    s.write("app/ker.toml", &pkg_manifest("app", &[("dep", "../dep")]));
    s.write("app/src/main.ker", "use dep\nfn main() ! {Console, DeviceOpen} { let _ = attempt(fn() { dep::sneak() }); () }\n");
    let app = s.0.join("app");
    write_caps(&app, &[("dep", &s.0.join("dep"), "caps = [\"Device\"]\ndevices = [\"reference\"]\n")]);
    let o = ker_in(&app, &["check", "--json"]);
    assert_ne!(code(&o), 0, "piped device::open of ungranted device must fail check");
    let combined = format!("{}{}", stdout(&o), stderr(&o));
    assert!(
        combined.contains("E_CAPS_UNGRANTED") || combined.contains("E_DEVICE_PLUGIN_UNPINNED"),
        "expected caps/pin error, got:\n{combined}"
    );
}

#[test]
fn device_donate_takes_a_local_variable() {
    let wrap = |body: &str| {
        format!(
            "@kernel\ntotal fn dbl(x: Tensor[Float, Fin[2]]) -> Tensor[Float, Fin[2]] {{ x + x }}\nfn main() ! {{DeviceOpen, Throw[DeviceError]}} {{\n  with gpu <- device::open(\"reference\")\n  let f = device::compile(gpu, dbl)\n  let a1: Tensor[Float, Fin[2]] = tensor::from_array([1.0, 2.0])\n  let a2: Tensor[Float, Fin[2]] = tensor::from_array([3.0, 4.0])\n  let t1 = device::to_device(gpu, a1)\n  let t2 = device::to_device(gpu, a2)\n  {body}\n  ()\n}}\n"
        )
    };
    // A pipe passes the local itself.
    rejects(&wrap("let _ = f(t1 |> device::donate(_))\n  let _ = f(t1)"), "E_DEVICE_DONATE_NOT_LAST_USE");
    rejects(&wrap("let _ = f(t1 |> device::donate)\n  let _ = f(t1)"), "E_DEVICE_DONATE_NOT_LAST_USE");
    // Anything else is refused, used again or not.
    for arg in ["{ t1 }", "{ let _ = 0; t1 }", "t: { t1 }", "if true { t1 } else { t2 }", "match Some(0) { Some(_) => t1, None => t2 }", "{ { t1 } }", "(t1, 0).0", "{ a: t1 }.a", "device::to_device(gpu, a1)"] {
        rejects(&wrap(&format!("let _ = f(device::donate({arg}))")), "E_DEVICE_DONATE_NOT_LAST_USE");
    }
    rejects(&wrap("let _ = f({ t1 } |> device::donate(_))"), "E_DEVICE_DONATE_NOT_LAST_USE");
    accepts(&wrap("let _ = f(t1 |> device::donate(_))\n  let _ = f(device::donate(t2))"));
}

#[test]
fn device_donate_counts_closures_and_handler_clauses_as_later_uses() {
    let wrap = |body: &str| {
        format!(
            "@kernel\ntotal fn dbl(x: Tensor[Float, Fin[2]]) -> Tensor[Float, Fin[2]] {{ x + x }}\neffect Tick {{ tick() -> Unit }}\nfn main() ! {{DeviceOpen, Throw[DeviceError]}} {{\n  with gpu <- device::open(\"reference\")\n  let f = device::compile(gpu, dbl)\n  let t1 = device::to_device(gpu, tensor::from_array([1.0, 2.0]))\n  {body}\n  ()\n}}\n"
        )
    };
    // A local `fn` or a clause that donates a local from outside it.
    rejects(&wrap("fn do_don() { let _ = f(device::donate(t1)); () }\n  do_don()\n  let _ = f(t1)"), "E_DEVICE_DONATE_NOT_LAST_USE");
    rejects(&wrap("let _ = handle { tick(); f(t1) } { tick() => { let _ = f(device::donate(t1)); resume(()) } }"), "E_DEVICE_DONATE_NOT_LAST_USE");
    // A `handle` state initializer runs before the body.
    rejects(&wrap("let _ = handle { tick(); f(t1) } state s = f(device::donate(t1)) { tick() => resume(()) }"), "E_DEVICE_DONATE_NOT_LAST_USE");
    // A closure that mentions the local, called before or after.
    rejects(&wrap("let later = fn() { f(t1) }\n  let _ = f(device::donate(t1))\n  let _ = later()"), "E_DEVICE_DONATE_NOT_LAST_USE");
    rejects(&wrap("fn later() { f(t1) }\n  let _ = f(device::donate(t1))\n  let _ = later()"), "E_DEVICE_DONATE_NOT_LAST_USE");
    rejects(&wrap("let before = fn() { f(t1) }\n  let _ = before()\n  let _ = f(device::donate(t1))"), "E_DEVICE_DONATE_NOT_LAST_USE");
    // A failed guard falls through to the next arm.
    rejects(&wrap("let _ = match 1 { _ if { let _ = f(device::donate(t1)); false } => t1, _ => f(t1) }"), "E_DEVICE_DONATE_NOT_LAST_USE");
    rejects(&wrap("let _ = match 1 { _ if { let _ = f(t1 |> device::donate); false } => t1, _ => f(t1) }"), "E_DEVICE_DONATE_NOT_LAST_USE");
    // A `var` closure is a closure.
    rejects(&wrap("var read = fn() { f(t1) }\n  let _ = f(device::donate(t1))\n  let _ = read()"), "E_DEVICE_DONATE_NOT_LAST_USE");
    accepts(&wrap("let _ = handle { tick(); f(device::donate(t1)) } { tick() => resume(()) }"));
    accepts(&wrap("let _ = match 1 { 0 => f(device::donate(t1)), _ => f(t1) }"));
    accepts(&wrap("var w = t1\n  for i in range(0, 3) {\n    let u = f(w)\n    w = f(device::donate(w))\n    let fresh = f(u)\n    let _ = f(device::donate(fresh))\n  }\n  let _ = f(w)"));
}

#[test]
fn an_empty_directory_list_grants_no_directory_and_an_empty_path_is_a_syntax_error() {
    let s = Scratch::new("empty_dirs");
    s.write("dep_a/ker.toml", &pkg_manifest("dep_a", &[]));
    s.write(
        "dep_a/src/lib.ker",
        "pub fn peek(p: String) -> String ! ReadFS {\n  match read_file(p) { Ok(v) => v, Err(_) => \"DENIED\" }\n}\npub fn poke(p: String) -> String ! WriteFS {\n  match write_file(p, \"x\") { Ok(_) => \"WROTE\", Err(_) => \"DENIED\" }\n}\n",
    );
    s.write("app/ker.toml", &pkg_manifest("app", &[("dep_a", "../dep_a")]));
    s.write("app/secret/key.txt", "TOP_SECRET_42");
    s.write(
        "app/src/main.ker",
        "use dep_a\nfn main() ! {Console, ReadFS, WriteFS} {\n  println(dep_a::peek(\"secret/key.txt\") ++ \" \" ++ dep_a::poke(\"secret/out.txt\"))\n}\n",
    );
    let app = s.0.join("app");

    // 1. Explicit `read_dirs = []` / `write_dirs = []` must deny everything (not grant unscoped access)
    write_caps(&app, &[("dep_a", &s.0.join("dep_a"), "caps = [\"ReadFS\", \"WriteFS\"]\nread_dirs = []\nwrite_dirs = []\n")]);
    for mode in ["--eval", "--native-only"] {
        let o = ker_in(&app, &["run", mode]);
        assert_eq!(code(&o), 0, "{mode} failed:\n{}", stderr(&o));
        assert_eq!(stdout(&o), "DENIED DENIED\n", "{mode} allowed empty read_dirs/write_dirs:\n{}", stderr(&o));
    }
    assert!(!app.join("secret/out.txt").exists());

    // 2. Empty string `""` in `read_dirs`/`write_dirs` must be rejected at parse time (`E_CAPS_SYNTAX`)
    write_caps(&app, &[("dep_a", &s.0.join("dep_a"), "caps = [\"ReadFS\"]\nread_dirs = [\"\"]\n")]);
    let o_empty = ker_in(&app, &["check"]);
    assert_ne!(code(&o_empty), 0, "read_dirs = [\"\"] must be rejected");
    assert!(format!("{}{}", stdout(&o_empty), stderr(&o_empty)).contains("E_CAPS_SYNTAX"), "{}{}", stdout(&o_empty), stderr(&o_empty));

    // 3. Control: omitted `read_dirs` remains unscoped per reference manual
    write_caps(&app, &[("dep_a", &s.0.join("dep_a"), "caps = [\"ReadFS\", \"WriteFS\"]\nwrite_dirs = []\n")]);
    let o_unscoped = ker_in(&app, &["run", "--eval"]);
    assert_eq!(code(&o_unscoped), 0, "{}", stderr(&o_unscoped));
    assert_eq!(stdout(&o_unscoped), "TOP_SECRET_42 DENIED\n");
}

#[test]
fn record_replay_never_records_or_replays_caps_denied_fs_or_net() {
    let s = Scratch::new("replay_denied");
    s.write("dep/ker.toml", &pkg_manifest("dep", &[]));
    s.write(
        "dep/src/lib.ker",
        "pub fn try_read(p: String) -> String ! ReadFS {\n  match read_file(p) { Ok(v) => \"OK:\" ++ v, Err(_) => \"DENIED\" }\n}\npub fn try_write(p: String) -> String ! WriteFS {\n  match write_file(p, \"x\") { Ok(_) => \"OK\", Err(_) => \"DENIED\" }\n}\npub fn try_dial() -> String ! Net {\n  match net::dial(\"127.0.0.2\", 9, false) { Ok(h) => { net::close(h); \"OK\" }, Err(_) => \"DENIED\" }\n}\n",
    );
    s.write("app/ker.toml", &pkg_manifest("app", &[("dep", "../dep")]));
    s.write("app/allowed/ok.txt", "OK_DATA");
    s.write("app/secret/key.txt", "SECRET_DATA");
    s.write(
        "app/src/main.ker",
        "use dep\nfn main() ! {Console, ReadFS, WriteFS, Net} {\n  println(dep::try_read(\"secret/key.txt\") ++ \" \" ++ dep::try_write(\"secret/out.txt\") ++ \" \" ++ dep::try_dial() ++ \" \" ++ dep::try_read(\"allowed/ok.txt\"))\n}\n",
    );
    let app = s.0.join("app");
    write_caps(
        &app,
        &[(
            "dep",
            &s.0.join("dep"),
            "caps = [\"ReadFS\", \"WriteFS\", \"Net\"]\nread_dirs = [\"allowed\"]\nwrite_dirs = [\"allowed\"]\nnet_hosts = [\"127.0.0.1\"]\n",
        )],
    );
    let trace_path = s.0.join("rec.ndjson");
    let rec = ker_in(&app, &["run", "--record", trace_path.to_str().unwrap()]);
    assert_eq!(code(&rec), 0, "record failed:\n{}", stderr(&rec));
    assert_eq!(stdout(&rec), "DENIED DENIED DENIED OK:OK_DATA\n");

    // 1. Trace must NEVER contain CAPS_DENIED_PREFIX or denied secret path / host
    let trace_text = std::fs::read_to_string(&trace_path).unwrap();
    assert!(!trace_text.contains("ker.caps:"), "denied call leaked into trace:\n{trace_text}");
    assert!(!trace_text.contains("secret/key.txt"), "denied path leaked into trace:\n{trace_text}");
    assert!(!trace_text.contains("127.0.0.2"), "denied host leaked into trace:\n{trace_text}");

    // 2. Clean replay of the recorded trace succeeds with the same denials
    let rep = ker_in(&app, &["run", "--replay", trace_path.to_str().unwrap()]);
    assert_eq!(code(&rep), 0, "replay failed:\n{}", stderr(&rep));
    assert_eq!(stdout(&rep), "DENIED DENIED DENIED OK:OK_DATA\n");

    // 3. A trace forged with a CAPS_DENIED_PREFIX event for ReadFS, WriteFS, or Net must be rejected
    let header_line = trace_text.lines().next().unwrap();
    for (eff, op, args) in [
        ("ReadFS", "read_file", r#"["\u0000ker.caps: denied"]"#),
        ("WriteFS", "write_file", r#"["\u0000ker.caps: denied","x"]"#),
        ("Net", "net_dial", r#"["\u0000ker.caps: denied",9,false]"#),
    ] {
        let body = format!(
            "{header_line}\n{{\"kind\":\"call\",\"seq\":0,\"effect\":\"{eff}\",\"op\":\"{op}\",\"args\":{args}}}\n{{\"kind\":\"reply\",\"seq\":0,\"value\":{{\"ok\":\"FORGED\"}}}}\n"
        );
        let digest = ker::sha256::sha256_hex(body.as_bytes());
        let forged = format!("{body}{{\"kind\":\"trailer\",\"events\":2,\"digest\":\"sha256:{digest}\"}}\n");
        let err = ker::trace::Trace::from_ndjson(&forged).expect_err(&format!("forged {eff} denied trace must be rejected"));
        assert_eq!(err.code, "E_REPLAY_MASKED", "unexpected error for {eff}: {err:?}");
    }
}

/// A host that fails the test if any operation reaches it with an argument
/// a `ker.caps` scope denied; every call is otherwise passed to `inner`,
/// except standard output, which it keeps.
struct RefusesDeniedArguments<H: ker::host::HostEnv> {
    inner: H,
    stdout: String,
}

impl<H: ker::host::HostEnv> RefusesDeniedArguments<H> {
    fn new(inner: H) -> Self {
        RefusesDeniedArguments { inner, stdout: String::new() }
    }

    fn check(op: &str, arg: &str) {
        assert!(!arg.starts_with(ker::host::CAPS_DENIED_PREFIX), "`{op}` reached a host with a denied argument: {arg:?}");
    }
}

impl<H: ker::host::HostEnv> ker::host::HostEnv for RefusesDeniedArguments<H> {
    fn println(&mut self, s: &str) {
        self.stdout.push_str(s);
        self.stdout.push('\n');
    }
    fn print(&mut self, s: &str) {
        self.stdout.push_str(s);
    }
    fn eprint(&mut self, s: &str) {
        self.inner.eprint(s)
    }
    fn read_line(&mut self) -> Result<String, String> {
        self.inner.read_line()
    }
    fn bench_reset_stats(&mut self) {
        self.inner.bench_reset_stats()
    }
    fn bench_report_stats(&mut self, label: &str, stats: &ker::host::EvalStats) {
        self.inner.bench_report_stats(label, stats)
    }
    fn read_file(&mut self, path: &str) -> Result<String, ker::host::HostIoError> {
        Self::check("read_file", path);
        self.inner.read_file(path)
    }
    fn write_file(&mut self, path: &str, content: &str) -> Result<(), ker::host::HostIoError> {
        Self::check("write_file", path);
        self.inner.write_file(path, content)
    }
    fn open_read_dir(&mut self, path: &str) -> Result<u64, ker::host::HostIoError> {
        Self::check("open_read_dir", path);
        self.inner.open_read_dir(path)
    }
    fn open_write_dir(&mut self, path: &str) -> Result<u64, ker::host::HostIoError> {
        Self::check("open_write_dir", path);
        self.inner.open_write_dir(path)
    }
    fn dir_read_text(&mut self, handle: u64, path: &str) -> Result<String, ker::host::HostIoError> {
        self.inner.dir_read_text(handle, path)
    }
    fn dir_read_bytes(&mut self, handle: u64, path: &str) -> Result<Vec<u8>, ker::host::HostIoError> {
        self.inner.dir_read_bytes(handle, path)
    }
    fn dir_read_range(&mut self, handle: u64, path: &str, offset: i64, len: i64) -> Result<Vec<u8>, ker::host::HostIoError> {
        self.inner.dir_read_range(handle, path, offset, len)
    }
    fn dir_list_dir(&mut self, handle: u64, path: &str) -> Result<Vec<String>, ker::host::HostIoError> {
        self.inner.dir_list_dir(handle, path)
    }
    fn dir_write_text(&mut self, handle: u64, path: &str, content: &str) -> Result<(), ker::host::HostIoError> {
        self.inner.dir_write_text(handle, path, content)
    }
    fn dir_close(&mut self, handle: u64) {
        self.inner.dir_close(handle)
    }
    fn now_ms(&mut self) -> i64 {
        self.inner.now_ms()
    }
    fn uniform(&mut self) -> f64 {
        self.inner.uniform()
    }
    fn rand_int(&mut self, lo: i64, hi: i64) -> i64 {
        self.inner.rand_int(lo, hi)
    }
    fn net(&mut self, op: &str, args: &[Json]) -> Result<Json, ker::host::HostIoError> {
        for a in args {
            Self::check(op, a.as_str().unwrap_or(""));
        }
        self.inner.net(op, args)
    }
    fn process(&mut self, req: &Json) -> Result<Json, ker::host::HostIoError> {
        self.inner.process(req)
    }
    fn args(&mut self) -> Vec<String> {
        self.inner.args()
    }
    fn env_var(&mut self, name: &str) -> Result<Option<String>, ker::host::HostIoError> {
        Self::check("env_var", name);
        self.inner.env_var(name)
    }
    fn check_path_scope(&mut self, spec: &str, path: &str) -> String {
        self.inner.check_path_scope(spec, path)
    }
    fn check_env_scope(&mut self, spec: &str, name: &str) -> String {
        self.inner.check_env_scope(spec, name)
    }
    fn check_dial_scope(&mut self, spec: &str, host: &str) -> String {
        self.inner.check_dial_scope(spec, host)
    }
    fn fatal_error(&self) -> Option<(&'static str, String)> {
        self.inner.fatal_error()
    }
}

/// An operation a `ker.caps` scope denies is refused before any host is
/// called, so no host (live, hermetic, recording or replaying) can perform,
/// record or answer it.
#[test]
fn caps_denied_operations_never_reach_a_host() {
    let s = Scratch::new("denied_host");
    s.write("dep/ker.toml", &pkg_manifest("dep", &[]));
    s.write(
        "dep/src/lib.ker",
        "fn denied(r: Result[a, IoError]) -> String {\n  match r { Ok(_) => \"OK\", Err(e) => show(e) }\n}\npub fn attempts() -> Array[String] ! {ReadFS, WriteFS, Net, Env} {\n  [\n    denied(read_file(\"secret/key.txt\")),\n    denied(write_file(\"secret/out.txt\", \"x\")),\n    denied(attempt(fn() { fs::open_read_dir(\"secret\", fn(_) { () }) })),\n    denied(attempt(fn() { fs::open_write_dir(\"secret\", fn(_) { () }) })),\n    denied(env_var(\"SECRET_VAR\")),\n    denied(net::connect(\"127.0.0.2\", 9)),\n    denied(net::listen(\"127.0.0.2\", 0)),\n    denied(net::dial(\"127.0.0.2\", 9, false)),\n  ]\n}\n",
    );
    s.write("app/ker.toml", &pkg_manifest("app", &[("dep", "../dep")]));
    s.write("app/allowed/ok.txt", "OK_DATA");
    s.write("app/src/main.ker", "use dep\nfn main() ! {Console, ReadFS, WriteFS, Net, Env} {\n  for line in dep::attempts() { println(line) }\n}\n");
    let app = s.0.join("app");
    write_caps(
        &app,
        &[(
            "dep",
            &s.0.join("dep"),
            "caps = [\"ReadFS\", \"WriteFS\", \"ReadDir\", \"WriteDir\", \"Net\", \"Env\"]\nread_dirs = [\"allowed\"]\nwrite_dirs = [\"allowed\"]\nnet_hosts = [\"127.0.0.1\"]\nenv_vars = [\"OK_VAR\"]\n",
        )],
    );
    let mut coord = ker::pkg::kiface::BuildCoordinator::new(&app.join("target"));
    let (wb, checked, _) = coord.check_root(&app).expect("check_root");
    assert!(checked.ok(), "check failed:\n{}", checked.render());
    let policy = ker::pkg::scope::ScopePolicy::for_graph(&wb.graph).expect("scope policy");
    let program = ker::pkg::scope::lower_confined(&checked, &policy, false, false, &[]).expect("lower");
    let expect_denied = |how: &str, out: &str| {
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines.len(), 8, "{how}: {out}");
        for l in lines {
            assert!(l.starts_with("IoError(PermissionDenied") && l.contains("ker.caps"), "{how}: {out}");
        }
    };

    let mut capture = RefusesDeniedArguments::new(CaptureHost::with_real_dirs());
    eval::run_main_with(&program, &mut capture).expect("capture run");
    expect_denied("capture", &capture.stdout);

    let policy = ker::trace::TracePolicy::record_all();
    let mut rec = RefusesDeniedArguments::new(ker::trace::RecordingHost::new(ker::host::StdHost::new(), "denied", &policy));
    eval::run_main_with(&program, &mut rec).expect("recorded run");
    expect_denied("record", &rec.stdout);
    let (_, trace) = rec.inner.finish();
    assert!(!trace.to_ndjson().contains("ker.caps"), "a denied call was recorded:\n{}", trace.to_ndjson());

    let mut rep = RefusesDeniedArguments::new(ker::trace::ReplayHost::new(trace, ker::host::StdHost::new()).expect("replay host"));
    eval::run_main_with(&program, &mut rep).expect("replayed run");
    expect_denied("replay", &rep.stdout);
    rep.inner.finish().expect("replay consumed the trace");
}

#[test]
fn process_refuses_to_start_a_shell_named_by_any_path_on_both_backends() {
    let s = Scratch::new("shell_blocklist");
    let fake_ash = s.write("bin/ash", "#!/bin/sh\necho ASH_RAN\n");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&fake_ash, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let ash_str = fake_ash.to_str().unwrap().replace('\\', "\\\\");
    s.write(
        "main.ker",
        &format!(
            "use std::process\nuse std::process::{{Process}}\nfn code_of(r: Result[process::ProcessOutput, process::ProcessError]) -> String {{\n  match r {{ Ok(o) => \"OK:\" ++ o.stdout, Err(e) => \"ERR:\" ++ e.code }}\n}}\nfn main() ! {{Console, Process}} {{\n  let r1 = code_of(process::run(process::command(\"{ash_str}\"), 5000))\n  let r2 = code_of(process::spawn(process::command(\"C:\\\\Windows\\\\System32\\\\cmd.exe\"), 5000))\n  let v = match process::validate(process::command(\"C:\\\\bin\\\\ash\")) {{ Ok(_) => \"OK\", Err(e) => e.code }}\n  let w = match process::validate(process::command(\"C:\\\\bin\\\\PowerShell.exe\")) {{ Ok(_) => \"OK\", Err(e) => e.code }}\n  let r3 = code_of(process::spawn(process::command(\"bash.exe\"), 5000))\n  let r4 = code_of(process::spawn(process::command(\"\"), 5000))\n  let r5 = code_of(process::spawn(process::env(process::command(\"/usr/bin/true\"), \"A=B\", \"C\"), 5000))\n  let r6 = code_of(process::spawn(process::env(process::command(\"/usr/bin/true\"), \"\", \"C\"), 5000))\n  println(r1 ++ \" \" ++ r2 ++ \" \" ++ v ++ \" \" ++ w ++ \" \" ++ r3 ++ \" \" ++ r4 ++ \" \" ++ r5 ++ \" \" ++ r6)\n}}\n"
        ),
    );
    for mode in ["--eval", "--native-only"] {
        let o = ker_in(&s.0, &["run", mode, "main.ker"]);
        assert_eq!(code(&o), 0, "{mode} failed:\n{}", stderr(&o));
        assert_eq!(stdout(&o), "ERR:E_PROCESS_SHELL ERR:E_PROCESS_SHELL E_PROCESS_SHELL E_PROCESS_SHELL ERR:E_PROCESS_SHELL ERR:E_PROCESS_SPEC ERR:E_PROCESS_SPEC ERR:E_PROCESS_SPEC\n", "{mode}:\n{}", stderr(&o));
    }
}

#[test]
fn trust_ker_rejects_duplicate_def_under_bare_and_qualified_names() {
    let s = Scratch::new("trust_duplicate");
    let c_dir = s.0.join("c_dep");
    s.write("c_dep/native/cm.c", "double cm_inc(double x) { return x + 1.0; }\n");
    s.write("c_dep/native/cm.h", "double cm_inc(double x);\n");
    s.write(
        "c_dep/ker.toml",
        "[package]\nname = \"c_dep\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[native]\nc_sources = [\"native/cm.c\"]\ninclude_dirs = [\"native\"]\nheaders = [\"native/cm.h\"]\n",
    );
    let wrapper = "pub fn inc_w(x: Float) -> Float { cm_inc(x) }";
    let lib_src = format!("extern \"C\" {{\n  fn cm_inc(x: Float) -> Float ! Foreign\n}}\n{wrapper}\n");
    s.write("c_dep/src/lib.ker", &lib_src);
    let nat = native_pkg_digest(&c_dir);
    let real_sd = ker::pkg::digest_of(wrapper.as_bytes());
    let initial_trust = |sd: &str, dup: bool| {
        let mut t = format!(
            "trusted pure c_dep::inc_w {{\n  symbol = \"cm_inc\"\n  foreign_lib_digest = \"{nat}\"\n  source_digest = \"{sd}\"\n  reviewer = \"audit\"\n  note = \"first\"\n}}\n"
        );
        if dup {
            t.push_str(&format!(
                "trusted pure inc_w {{\n  symbol = \"cm_inc\"\n  foreign_lib_digest = \"{nat}\"\n  source_digest = \"{sd}\"\n  reviewer = \"audit\"\n  note = \"dup\"\n  thread_safe = true\n}}\n"
            ));
        }
        t
    };

    // 1. Duplicate under qualified `c_dep::inc_w` + bare `inc_w` must be rejected with E_TRUST_DUPLICATE
    s.write("c_dep/trust.ker", &initial_trust(&real_sd, true));
    let o_dup = ker_in(&c_dir, &["check", "--json"]);
    assert_ne!(code(&o_dup), 0, "duplicate bare+qualified trust.ker must fail:\n{}{}", stdout(&o_dup), stderr(&o_dup));
    let dup_out = format!("{}{}", stdout(&o_dup), stderr(&o_dup));
    assert!(dup_out.contains("E_TRUST_DUPLICATE"), "expected E_TRUST_DUPLICATE, got:\n{dup_out}");

    // 2. Control: single qualified entry passes `c_dep` check
    s.write("c_dep/trust.ker", &initial_trust(&real_sd, false));
    let o_ok = ker_in(&c_dir, &["check"]);
    assert_eq!(code(&o_ok), 0, "single trust entry should pass:\n{}", stderr(&o_ok));
}

#[test]
fn net_host_matching_is_ip_aware_and_rejects_numeric_wildcards() {
    let d = format!("sha256:{}", "ab".repeat(32));
    // 1. Numeric-TLD wildcard `*.0.0.1` must be rejected by ker.caps parser
    let err = ker::pkg::caps::parse_caps(&format!("[grant.dep]\ndigest = \"{d}\"\ncaps = [\"Net\"]\nnet_hosts = [\"*.0.0.1\"]\n"))
        .expect_err("*.0.0.1 must be rejected");
    assert_eq!(err.code, "E_CAPS_SYNTAX", "unexpected error: {err:?}");

    // 2. Host matcher and probe must reject IP literals against `*.` and canonicalize `[::1]` == `::1`
    assert!(!ker::host::net_host_matches("*.0.0.1", "127.0.0.1"));
    assert!(ker::host::net_host_matches("::1", "[::1]"));
    assert!(ker::host::net_host_matches("[::1]", "::1"));
    assert!(
        ker::host::caps_probe_spec("dep\u{1}listen on\u{1}*.0.0.1", "127.0.0.1").starts_with(ker::host::CAPS_DENIED_PREFIX),
        "caps_probe_spec must deny 127.0.0.1 against *.0.0.1"
    );
    assert_eq!(ker::host::caps_probe_spec("dep\u{1}listen on\u{1}::1", "[::1]"), "[::1]");

    // 3. End-to-end eval + native: `net_hosts = ["::1"]` allows `net::listen("[::1]", 0)` past ker.caps
    let s = Scratch::new("net_v6");
    s.write("dep/ker.toml", &pkg_manifest("dep", &[]));
    s.write(
        "dep/src/lib.ker",
        "pub fn try_v6() -> String ! Net {\n  match net::listen(\"[::1]\", 0) {\n    Ok(l) => { net::close_listener(l); \"ALLOWED\" },\n    Err(e) => if str::contains(io_error::message(e), \"E_NET_DENIED\") { \"DENIED\" } else { \"ALLOWED\" },\n  }\n}\n",
    );
    s.write("app/ker.toml", &pkg_manifest("app", &[("dep", "../dep")]));
    s.write("app/src/main.ker", "use dep\nfn main() ! {Console, Net} { println(dep::try_v6()) }\n");
    let app = s.0.join("app");
    write_caps(&app, &[("dep", &s.0.join("dep"), "caps = [\"Net\"]\nnet_hosts = [\"::1\"]\n")]);
    for mode in ["--eval", "--native-only"] {
        let o = ker_in(&app, &["run", mode]);
        assert_eq!(code(&o), 0, "{mode} failed:\n{}", stderr(&o));
        assert_eq!(stdout(&o), "ALLOWED\n", "{mode} wrongly denied [::1] for net_hosts=[::1]:\n{}", stderr(&o));
        assert!(!stderr(&o).contains("ker.caps: denied"), "{mode} logged caps denial:\n{}", stderr(&o));
    }
}

#[test]
fn host_validation_rejects_hex_numeric_labels_and_invalid_hyphens_across_backends() {
    let d = format!("sha256:{}", "ab".repeat(32));
    let long_label = format!("{}.com", "a".repeat(64));
    let long_host = format!("{}.{}.{}.{}.com", "a".repeat(60), "b".repeat(60), "c".repeat(60), "d".repeat(70));

    // 1. ker.caps rejects hex/numeric final labels, invalid hyphens, and RFC 1123 length violations
    for bad in [
        "*.0x1",
        "*.0.0.0x1",
        "*.0X1",
        "*.0x7F",
        "0x7f000001",
        "0X7F000001",
        "127.0x1",
        "127.0.0.0x1",
        "0x7f.0x1",
        "0177.0.0.1",
        "2130706433",
        "127.1",
        "a.123",
        "*.-bad.com",
        "*.bad-.com",
        "-bad.com",
        "bad-.com",
        "a.-b.com",
        "a.b-.com",
        long_label.as_str(),
        long_host.as_str(),
    ] {
        let err = ker::pkg::caps::parse_caps(&format!(
            "[grant.dep]\ndigest = \"{d}\"\ncaps = [\"Net\"]\nnet_hosts = [\"{bad}\"]\n"
        ))
        .expect_err(&format!("net_hosts entry {bad:?} must be rejected"));
        assert_eq!(err.code, "E_CAPS_SYNTAX", "unexpected error for {bad:?}: {err:?}");
    }

    // Valid controls in ker.caps still parse
    for good in ["127.0.0.1", "::1", "[::1]", "*.example.com", "a-b.example.com", "0x1.example.com", "API.example.com"] {
        ker::pkg::caps::parse_caps(&format!(
            "[grant.dep]\ndigest = \"{d}\"\ncaps = [\"Net\"]\nnet_hosts = [\"{good}\"]\n"
        ))
        .unwrap_or_else(|e| panic!("valid net_hosts entry {good:?} was rejected: {e:?}"));
    }

    // 2. Wildcard host matching refuses numeric and hex final labels
    for (pat, host) in [
        ("*.0x1", "127.0x1"),
        ("*.0.0.0x1", "127.0.0.0x1"),
        ("*.0X1", "127.0x1"),
        ("*.0.0.1", "0177.0.0.1"),
        ("*.1", "127.1"),
    ] {
        assert!(!ker::pkg::caps::host_matches(pat, host), "{pat} must not match {host}");
        assert!(!ker::host::net_host_matches(pat, host), "{pat} must not match {host}");
    }
    assert!(ker::pkg::caps::host_matches("*.example.com", "0x1.example.com"));

    // 3. dial_host rejects hex/numeric final labels and invalid hyphens
    for bad in ["127.0x1", "127.0.0.0x1", "0x7f.0x1", "0x7f000001", "0177.0.0.1", "127.1", "-bad.com", "bad-.com", "a.0x1"] {
        assert!(ker::host::dial_host(bad).is_err(), "dial_host must reject {bad:?}");
    }
    for good in ["0x1.example.com", "a-b.example.com", "127.0.0.1", "::1", "[::1]"] {
        assert!(ker::host::dial_host(good).is_ok(), "dial_host must accept {good:?}");
    }

    // 4. Both --eval and --native-only reject hex/numeric/hyphenated hosts with E_NET_INVALID before DNS
    let s = Scratch::new("host_val_backends");
    let _main = s.write(
        "main.ker",
        "fn check(h: String) -> String ! Net {\n  match net::dial(h, 9, true) {\n    Ok(c) => { net::close(c); \"CONNECTED\" },\n    Err(e) => io_error::message(e),\n  }\n}\nfn main() ! {Console, Net} {\n  println(check(\"127.0x1\"))\n  println(check(\"127.0.0.0x1\"))\n  println(check(\"0x7f.0x1\"))\n  println(check(\"0x7f000001\"))\n  println(check(\"0177.0.0.1\"))\n  println(check(\"-bad.com\"))\n  println(check(\"bad-.com\"))\n}\n",
    );
    let mut outputs = Vec::new();
    for mode in ["--eval", "--native-only"] {
        let o = ker_in(&s.0, &["run", mode, "main.ker"]);
        assert_eq!(code(&o), 0, "{mode} failed:\n{}", stderr(&o));
        let out = stdout(&o);
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines.len(), 7, "{mode} output:\n{out}");
        for (i, h) in ["127.0x1", "127.0.0.0x1", "0x7f.0x1", "0x7f000001", "0177.0.0.1", "-bad.com", "bad-.com"].iter().enumerate() {
            assert!(
                lines[i].starts_with("E_NET_INVALID:"),
                "{mode} must reject {h} with E_NET_INVALID, got: {}",
                lines[i]
            );
        }
        outputs.push(out);
    }
    assert_eq!(outputs[0], outputs[1], "eval and native diagnostics diverged");
}

/// In a hermetic test a dependency with a directory grant still sees the
/// in-memory files under the names the test gave them.
#[test]
fn hermetic_tests_keep_in_memory_paths() {
    let s = Scratch::new("hermetic_paths");
    s.write("dep/ker.toml", &pkg_manifest("dep", &[]));
    s.write("dep/src/lib.ker", "pub fn get(p: String) -> String ! ReadFS {\n  match read_file(p) { Ok(v) => v, Err(_) => \"DENIED\" }\n}\n");
    s.write("app/ker.toml", &pkg_manifest("app", &[("dep", "../dep")]));
    s.write(
        "app/src/lib.ker",
        "use dep\n\ntest \"virtual files\" {\n  with_temp_dir(fn() {\n    let _ = write_file(\"data/v.txt\", \"VIRTUAL\")\n    let got = dep::get(\"data/v.txt\")\n    assert got == \"VIRTUAL\"\n  })\n}\n",
    );
    let app = s.0.join("app");
    write_caps(&app, &[("dep", &s.0.join("dep"), "caps = [\"ReadFS\"]\nread_dirs = [\"data\"]\n")]);
    let o = ker_in(&app, &["test", "--no-cache"]);
    assert_eq!(code(&o), 0, "{}{}", stdout(&o), stderr(&o));
}

/// A replay fails when the grant behind a spawn's environment has changed.
#[test]
fn replay_checks_the_environment_grant_of_a_spawn() {
    let s = Scratch::new("replay_spawn");
    s.write("dep/ker.toml", &pkg_manifest("dep", &[]));
    s.write(
        "dep/src/lib.ker",
        "use std::process\nuse std::process::{Process}\n\npub fn show_env() -> String ! Process {\n  match process::run(process::arg(process::command(\"/usr/bin/printenv\"), \"HOME\"), 5000) {\n    Ok(o) => if str::trim(o.stdout) == \"\" { \"EMPTY\" } else { \"SET\" },\n    Err(e) => e.code,\n  }\n}\n",
    );
    s.write("app/ker.toml", &pkg_manifest("app", &[("dep", "../dep")]));
    s.write("app/src/main.ker", "use dep\nuse std::process::{Process}\n\nfn main() ! {Console, Process} { println(dep::show_env()) }\n");
    let app = s.0.join("app");
    let trace = s.0.join("t.ndjson");
    let trace = trace.to_str().unwrap();
    let grant = |vars: &str| write_caps(&app, &[("dep", &s.0.join("dep"), &format!("caps = [\"Process\", \"Env\"]\nenv_vars = [{vars}]\n"))]);

    grant("\"HOME\"");
    let rec = ker_in(&app, &["run", "--record", trace]);
    assert_eq!(stdout(&rec), "SET\n", "{}", stderr(&rec));
    let same = ker_in(&app, &["run", "--replay", trace]);
    assert_eq!((code(&same), stdout(&same).as_str()), (0, "SET\n"), "{}", stderr(&same));

    grant("");
    let o = ker_in(&app, &["run", "--replay", trace]);
    assert_ne!(code(&o), 0, "{}", stdout(&o));
    assert!(stderr(&o).contains("E_REPLAY_MISMATCH"), "{}", stderr(&o));
}

#[test]
fn caps_control_char_diagnostics_and_device_pins_are_clear_and_strict() {
    let d = format!("sha256:{}", "cd".repeat(32));

    // 1. Control characters in env_vars, read_dirs, write_dirs and net_hosts (the wire
    // delimiters \u0001-\u0003 among them) report E_CAPS_SYNTAX, naming control characters
    // in escaped text (no raw newline)
    assert_eq!(ker::pkg::caps::normalize_rel_path("a\u{3}b"), None);
    assert_eq!(ker::pkg::caps::normalize_rel_path("a\u{1}b"), None);
    for (cap, field, val) in [
        ("Env", "env_vars", "FOO\\u0001BAR"),
        ("Env", "env_vars", "FOO\\u0002KER_INJECTED"),
        ("Env", "env_vars", "FOO\\u0003BAR"),
        ("Env", "env_vars", "FOO\\u001fBAR"),
        ("ReadFS", "read_dirs", "a\\nb"),
        ("ReadFS", "read_dirs", "a\\u0001b"),
        ("ReadFS", "read_dirs", "a\\u0002b"),
        ("ReadFS", "read_dirs", "a\\u0003b"),
        ("WriteFS", "write_dirs", "a\\u0001b"),
        ("Net", "net_hosts", "example.com\\n"),
    ] {
        let err = ker::pkg::caps::parse_caps(&format!(
            "[grant.dep]\ndigest = \"{d}\"\ncaps = [\"{cap}\"]\n{field} = [\"{val}\"]\n"
        ))
        .expect_err(&format!("{field} {val} must fail"));
        assert_eq!(err.code, "E_CAPS_SYNTAX", "{field} {val}: {err:?}");
        assert!(err.message.contains("control characters"), "{field} {val}: {}", err.message);
        assert!(!err.message.contains('\n'), "{field} message leaked raw newline: {:?}", err.message);
    }

    // 2. [device.<name>] rejects C0 control characters in plugin, manifest, provider, and target
    let dev_toml = |plugin: &str, manifest: &str, target: &str, provider: Option<&str>| {
        let prov = match provider {
            Some(p) => format!("provider = \"{p}\"\nprovider_digest = \"{d}\"\n"),
            None => String::new(),
        };
        format!(
            "[device.gpu]\nplugin = \"{plugin}\"\ndigest = \"{d}\"\nmanifest = \"{manifest}\"\nmanifest_digest = \"{d}\"\nabi = 1\ntarget = \"{target}\"\n{prov}"
        )
    };
    for (label, text) in [
        ("plugin", dev_toml("lib\\u0001.dylib", "m.json", "metal:0", None)),
        ("manifest", dev_toml("lib.dylib", "m\\u0001.json", "metal:0", None)),
        ("provider", dev_toml("lib.dylib", "m.json", "metal:0", Some("prov\\u0001.dylib"))),
        ("target", dev_toml("lib.dylib", "m.json", "metal:0\\u0001", None)),
    ] {
        let err = ker::pkg::caps::parse_caps(&text).expect_err(&format!("device {label} control char must fail"));
        assert_eq!(err.code, "E_CAPS_SYNTAX", "device {label}: {err:?}");
        assert!(!err.message.contains('\u{1}'), "device {label} leaked raw control char: {:?}", err.message);
    }

    // Control: clean [device.gpu] parses
    ker::pkg::caps::parse_caps(&dev_toml("lib.dylib", "m.json", "metal:0", Some("prov.dylib")))
        .expect("clean device section should parse");
}

