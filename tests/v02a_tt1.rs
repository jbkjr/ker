//! Pass TT-1 (Tool-of-Thought v0.2a): the surface, Law Zero and the
//! subtractions. Effect operations are call-like by default (`ctl`/`multi`
//! opt into control, `-> Never` aborts); `Float` comparisons and every
//! collection `==` follow one total order (NumPy's, NaN last and equal to
//! itself); `Dict ==` sees insertion order and `Set` is the one canonical
//! sorted set; `prop`, `row`, `SortedSet`, bare `quot`/`rem`/`floor_mod`,
//! the bare `List` constructors and the head-type magic of bare
//! `map`/`filter` are gone (each with a migration hint); `Len` is a trait;
//! `law` and typed index comprehensions are reserved.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use ker::contracts::ContractStatus;
use ker::diag::Severity;
use ker::driver::{self, Checked};
use ker::eval::{self, CaptureHost};
use ker::lower;

// ---------------------------------------------------------------------------
// Helpers

fn check(src: &str) -> Checked {
    driver::check_str("test.ker", src)
}

fn codes(c: &Checked) -> Vec<String> {
    c.errors().map(|d| d.code.clone()).collect()
}

fn ok(src: &str) -> Checked {
    let c = check(src);
    assert!(c.ok(), "expected no errors for:\n{}\n{}", src, c.render());
    c
}

/// Rejected with `code`, and the diagnostic's message or hint mentions `needle`.
fn rejects(src: &str, code: &str, needle: &str) -> Checked {
    let c = check(src);
    let d = c.diagnostics.iter().find(|d| d.code == code);
    assert!(d.is_some(), "expected {} for:\n{}\ngot {:?}\n{}", code, src, codes(&c), c.render());
    let d = d.unwrap();
    let text = format!("{} {}", d.message, d.hint.clone().unwrap_or_default());
    assert!(text.contains(needle), "{} should mention {:?}, got: {}", code, needle, text);
    c
}

fn warnings(c: &Checked) -> Vec<String> {
    c.diagnostics.iter().filter(|d| d.severity == Severity::Warning).map(|d| d.code.clone()).collect()
}

fn run(src: &str) -> Result<String, String> {
    let c = ok(src);
    let p = lower::lower_program(&c).unwrap_or_else(|ds| panic!("lowering failed: {:?}", ds.iter().map(|d| d.message.clone()).collect::<Vec<_>>()));
    let mut host = CaptureHost::default();
    match eval::run_main_with(&p, &mut host) {
        Ok(_) => Ok(host.stdout),
        Err(e) => Err(e.to_string()),
    }
}

/// The evaluator's output.
fn output(src: &str) -> String {
    run(src).unwrap_or_else(|e| panic!("trap: {}\n--- source ---\n{}", e, src))
}

struct Temp(PathBuf);

impl Temp {
    fn new(tag: &str) -> Temp {
        static N: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!("ker-tt1-{}-{}-{}", std::process::id(), tag, N.fetch_add(1, Ordering::SeqCst)));
        std::fs::create_dir_all(&p).unwrap();
        Temp(p)
    }
    fn file(&self, name: &str, text: &str) -> PathBuf {
        let p = self.0.join(name);
        std::fs::write(&p, text).unwrap();
        p
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn ker(args: &[&str]) -> (i32, String, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_ker")).args(args).output().unwrap();
    (o.status.code().unwrap_or(-1), String::from_utf8_lossy(&o.stdout).into_owned(), String::from_utf8_lossy(&o.stderr).into_owned())
}

/// The evaluator and the native back end print the same thing; return it.
fn both(tag: &str, src: &str) -> String {
    let t = Temp::new(tag);
    let f = t.file("main.ker", src);
    let f = f.to_str().unwrap();
    let (ec, eo, ee) = ker(&["run", f, "--eval"]);
    assert_eq!(ec, 0, "eval failed:\n{}", ee);
    let (nc, no, ne) = ker(&["run", f, "--native", "--native-only"]);
    assert_eq!(nc, 0, "native failed:\n{}", ne);
    assert_eq!(eo, no, "eval (left) and native (right) disagree for:\n{}", src);
    eo
}

// ---------------------------------------------------------------------------
// 1. Effect operations: call-like by default, `ctl`/`multi` opt in, `-> Never` aborts

const ASK: &str = "effect Ask {\n  ask() -> Int\n}\n";
const FAIL: &str = "effect Fail {\n  fail(msg: String) -> Never\n}\n";

#[test]
fn bare_ops_are_call_like_and_their_clauses_must_resume_in_tail_position() {
    // Omitting `resume`, or working after it, needs `ctl`.
    rejects(&format!("{ASK}fn f() -> Int {{\n  handle ask() {{\n    ask() => 1,\n  }}\n}}\n"), "E_NOT_TAIL_RESUMPTIVE", "ctl");
    rejects(&format!("{ASK}fn f() -> Int {{\n  handle ask() + 1 {{\n    ask() => resume(1) + 1,\n  }}\n}}\n"), "E_NOT_TAIL_RESUMPTIVE", "ctl");
    // `resume` may appear only as the clause's tail call.
    rejects(&format!("{ASK}fn f() -> Int {{\n  handle ask() {{\n    ask() => {{ let k = resume; k(1) }},\n  }}\n}}\n"), "E_NOT_TAIL_RESUMPTIVE", "ctl");
    // Every path ends in a tail `resume`, or in a `Never` expression.
    let src = format!(
        "{ASK}{FAIL}fn f(flag: Bool) -> Int ! {{Fail}} {{\n  handle ask() * 2 {{\n    ask() => if flag {{ resume(21) }} else {{ fail(\"no answer\") }},\n  }}\n}}\n\
fn main() -> Unit ! {{Console}} {{\n  let r = handle (f(true), f(false)) {{\n    fail(m) => (0, -1),\n  }}\n  println(show(r))\n}}\n"
    );
    assert_eq!(output(&src), "(0, -1)\n");
    let src = format!(
        "{ASK}fn main() -> Unit ! {{Console}} {{\n  let x = handle ask() * 2 {{\n    ask() => {{\n      let base = 20\n      fn bump(n: Int) -> Int = n + 1\n      if base > 0 {{ resume(bump(base)) }} else {{ resume(0) }}\n    }},\n  }}\n  println(show(x))\n}}\n"
    );
    assert_eq!(output(&src), "42\n");
    // A nested handler's own `resume` is not the outer clause's.
    ok(&format!(
        "{ASK}effect Tick {{\n  tick() -> Unit\n}}\nfn f() -> Int ! {{Tick}} {{\n  handle ask() {{\n    ask() => {{\n      let n = handle {{ tick(); 1 }} {{\n        tick() => resume(()),\n      }}\n      resume(n)\n    }},\n  }}\n}}\n"
    ));
}

#[test]
fn ctl_and_multi_opt_into_control() {
    let ctl = "effect Ask {\n  ctl ask() -> Int\n}\n";
    let src = format!(
        "{ctl}fn main() -> Unit ! {{Console}} {{\n  let a = handle ask() + 1 {{\n    ask() => resume(1) * 10,\n  }}\n  let b = handle ask() + 1 {{\n    ask() => 0,\n  }}\n  println(show((a, b)))\n}}\n"
    );
    assert_eq!(output(&src), "(20, 0)\n");
    // `multi` may resume twice.
    let amb = "use std::list::{List, Cons, Nil}\neffect Amb {\n  multi flip() -> Bool\n}\n";
    let src = format!(
        "{amb}fn main() -> Unit ! {{Console}} {{\n  let n = handle (if flip() {{ 1 }} else {{ 2 }}) {{\n    flip() => resume(true) + resume(false),\n  }}\n  println(show(n))\n}}\n"
    );
    assert_eq!(output(&src), "3\n");
}

#[test]
fn never_ops_abort_and_their_clauses_cannot_resume() {
    let src = format!(
        "{FAIL}fn safe_div(a: Int, b: Int) -> Int ! {{Fail}} {{\n  if b == 0 {{ fail(\"div by zero\") }} else {{ int::quot(a, b) }}\n}}\n\
fn main() -> Unit ! {{Console}} {{\n  let r = handle Ok(safe_div(7, 0)) {{\n    fail(m) => Err(m),\n  }}\n  println(show(r))\n}}\n"
    );
    assert_eq!(output(&src), "Err(\"div by zero\")\n");
    rejects(&format!("{FAIL}fn f() -> Int {{\n  handle fail(\"x\") {{\n    fail(m) => resume(1),\n  }}\n}}\n"), "E_RESUME_IN_ABORT", "`Never`");
    // The parsed kind: explicit modifier, else `-> Never` aborts, else plain.
    let p = ker::parser::parse_module(
        "effect E {\n  a() -> Int\n  b() -> Never\n  ctl c() -> Int\n  multi d() -> Bool\n}\n",
        ker::span::SourceId(0),
        &mut 0,
    );
    assert!(p.diagnostics.is_empty(), "{:?}", p.diagnostics.iter().map(|d| d.message.clone()).collect::<Vec<_>>());
    let ker::ast::ItemKind::Effect(e) = &p.module.items[0].kind else { panic!("not an effect") };
    let kinds: Vec<&str> = e.ops.iter().map(|o| o.op_mod().kind_name()).collect();
    assert_eq!(kinds, ["plain", "never", "ctl", "multi"]);
}

#[test]
fn old_op_modifiers_and_free_result_variables_migrate() {
    rejects("effect E {\n  abort boom() -> Never\n}\n", "E_PARSE", "-> Never");
    rejects("effect E {\n  tail ask() -> Int\n}\n", "E_PARSE", "tail-resumptive by default");
    rejects("effect E {\n  ctl boom() -> Never\n}\n", "E_PARSE", "drop `ctl`");
    rejects("effect E {\n  boom() -> a\n}\n", "E_OP_RESULT_VAR", "-> Never");
    // A result variable bound by the effect or by a parameter is fine.
    ok("effect Get[a] {\n  get() -> a\n}\neffect Id {\n  id(x: a) -> a\n}\n");
}

#[test]
fn the_op_kind_is_part_of_the_semantic_hash() {
    let digest = |src: &str| {
        let c = ok(src);
        let d = ker::hash::digest_program(&c.resolved);
        ker::hash::module_hash(&c.resolved, c.resolved.defs.iter().find(|x| !x.is_std).unwrap().module, &d)
    };
    let body = "fn g() -> Int ! {Ask} { ask() }\n";
    let plain = digest(&format!("effect Ask {{\n  ask() -> Int\n}}\n{body}"));
    let ctl = digest(&format!("effect Ask {{\n  ctl ask() -> Int\n}}\n{body}"));
    let multi = digest(&format!("effect Ask {{\n  multi ask() -> Int\n}}\n{body}"));
    assert_ne!(plain, ctl);
    assert_ne!(ctl, multi);
    assert_eq!(plain, digest(&format!("effect Ask {{\n  ask() -> Int\n}}\n{body}")));
}

// ---------------------------------------------------------------------------
// 2. Law Zero for Float

const FLOATS: &str = "fn main() -> Unit ! {Console} {\n  let nan = 0.0 / 0.0\n  let inf = 1.0 / 0.0\n  let other = 0.0 / 0.0\n\
  println(show((nan == other, nan != other, nan < 1.0, 1.0 < nan, nan > inf, -0.0 == 0.0, [nan, 1.0] == [other, 1.0])))\n\
  println(show(sort([nan, 2.0, -inf, 1.0])))\n\
  println(show((float::ieee_eq(nan, other), float::ieee_ne(nan, other), float::ieee_lt(nan, 1.0), float::ieee_le(1.0, nan), float::ieee_gt(nan, 1.0), float::ieee_ge(1.0, 1.0))))\n\
  println(show((float::is_nan(nan), float::is_nan(inf), float::is_finite(inf), float::is_finite(2.5), float::is_finite(nan))))\n}\n";

#[test]
fn float_comparisons_use_the_numpy_total_order_on_both_back_ends() {
    let expected = "(true, false, false, true, true, true, true)\n[-inf, 1.0, 2.0, NaN]\n(false, true, false, false, false, true)\n(true, false, false, true, false)\n";
    assert_eq!(output(FLOATS), expected);
    assert_eq!(both("floats", FLOATS), expected);
}

#[test]
fn comparing_a_float_with_itself_is_linted() {
    let c = ok("fn f(x: Float) -> Bool { x == x }\nfn g(x: F32) -> Bool { x != x }\n");
    assert_eq!(warnings(&c), ["W_FLOAT_SELF_CMP", "W_FLOAT_SELF_CMP"]);
    let d = c.diagnostics.iter().find(|d| d.code == "W_FLOAT_SELF_CMP").unwrap();
    assert!(d.hint.as_deref().unwrap_or("").contains("float::is_nan"));
    // Not on other types, and not on different operands.
    let c = ok("fn f(x: Int) -> Bool { x == x }\nfn g(x: Float, y: Float) -> Bool { x == y }\n");
    assert!(warnings(&c).is_empty(), "{:?}", warnings(&c));
}

// ---------------------------------------------------------------------------
// 3. Law Zero for collections

#[test]
fn dict_equality_is_order_sensitive_and_ordered() {
    let src = "fn main() -> Unit ! {Console} {\n  let a = dict::from_array([(1, \"a\"), (2, \"b\")])\n  let b = dict::from_array([(2, \"b\"), (1, \"a\")])\n\
  println(show((a == b, dict::same_bindings(a, b), a < b or b < a, a == dict::from_array([(1, \"a\"), (2, \"b\")]))))\n\
  println(show(dict::same_bindings(a, dict::from_array([(1, \"a\"), (2, \"c\")]))))\n}\n";
    assert_eq!(output(src), "(false, true, true, true)\nfalse\n");
    ok("fn f(a: Dict[Int, String], b: Dict[Int, String]) -> Ordering { cmp(a, b) }\n");
}

#[test]
fn a_failing_dict_assert_explains_order_only_differences() {
    let order = run("fn main() -> Unit {\n  let a = dict::from_array([(1, 10), (2, 20)])\n  let b = dict::from_array([(2, 20), (1, 10)])\n  assert a == b\n}\n").unwrap_err();
    assert!(order.contains("same entries in a different order") && order.contains("dict::same_bindings"), "{}", order);
    let values = run("fn main() -> Unit {\n  let a = dict::from_array([(1, 10)])\n  let b = dict::from_array([(1, 11)])\n  assert a == b\n}\n").unwrap_err();
    assert!(!values.contains("different order"), "{}", values);
    output("fn main() -> Unit {\n  let a = dict::from_array([(1, 10)])\n  assert a == dict::from_array([(1, 10)])\n}\n");
}

#[test]
fn set_is_the_one_canonical_sorted_set() {
    let src = "fn main() -> Unit ! {Console} {\n  let s = set::from_array([3, 1, 2, 3])\n\
  println(show(s))\n  println(show((s == set::from_array([2, 3, 1]), set::to_array(s), set::min(s), set::max(s), set::contains(s, 2), len(s))))\n\
  println(show(array::unique([3, 1, 3, 2, 1])))\n}\n";
    assert_eq!(output(src), "Set([1, 2, 3])\n(true, [1, 2, 3], Some(1), Some(3), true, 3)\n[3, 1, 2]\n");
    // Native `show` prints a collection's representation (`SetRepr([...])`),
    // a known v0.1-prototype gap; compare everything else.
    let src = src.replace("println(show(s))\n", "");
    assert_eq!(both("set", &src), "(true, [1, 2, 3], Some(1), Some(3), true, 3)\n[3, 1, 2]\n");
}

#[test]
fn sorted_set_is_gone_with_hints() {
    rejects("fn f(s: SortedSet[Int]) -> Int { 0 }\n", "E_UNKNOWN_TYPE", "canonical sorted set");
    rejects("fn f() -> Set[Int] { sorted_set::empty() }\n", "E_UNBOUND", "set::empty");
    rejects("use std::sorted_set\n", "E_UNKNOWN_MODULE", "std::set");
}

// ---------------------------------------------------------------------------
// 4. Subtractions

#[test]
fn a_test_with_parameters_is_a_property_and_prop_migrates() {
    rejects("prop \"p\" (x: Int) { true }\n", "E_PARSE", "test \"name\" (params)");
    let t = Temp::new("prop");
    let f = t.file("p.ker", "test \"plain\" {\n  assert 1 + 1 == 2\n}\n\ntest \"commutes\" (x: Int, y: Int) {\n  x + y == y + x\n}\n");
    let (code, out, err) = ker(&["test", f.to_str().unwrap()]);
    assert_eq!(code, 0, "{}{}", out, err);
    assert!(out.contains("ok    test \"plain\"\n"), "{}", out);
    assert!(out.contains("ok    test \"commutes\" (100 samples)"), "{}", out);
}

#[test]
fn row_aliases_are_spelled_alias_and_row_migrates() {
    rejects("row Io = {Console}\n", "E_PARSE", "alias Name = { ... }");
    assert_eq!(output("alias Io = {Console}\nfn greet() -> Unit ! Io { println(\"hi\") }\nfn main() -> Unit ! {Console} { greet() }\n"), "hi\n");
    // `{` after `alias X =` is a row; anything else is a type.
    ok("alias Pair = (Int, Int)\nalias Ints = Array[Int]\nfn f(p: Pair, xs: Ints) -> Int { p.0 + len(xs) }\n");
}

#[test]
fn list_lives_in_std_list() {
    rejects("fn f(xs: List[Int]) -> Int { 0 }\n", "E_UNKNOWN_TYPE", "std::list");
    rejects("fn f() -> Int { match Cons(1, Nil) { _ => 0 } }\n", "E_UNBOUND", "use std::list::{List, Cons, Nil}");
    let src = "use std::list::{List, Cons, Nil}\nfn sum(xs: List[Int]) -> Int {\n  match xs {\n    Nil => 0,\n    Cons(x, rest) => x + sum(rest),\n  }\n}\n\
fn main() -> Unit ! {Console} { println(show(sum(Cons(1, Cons(2, Nil))))) }\n";
    assert_eq!(output(src), "3\n");
    // The qualified form works without importing the names.
    assert_eq!(output("fn main() -> Unit ! {Console} { println(show(list::len(to_list([1, 2, 3])))) }\n"), "3\n");
}

#[test]
fn quot_and_rem_move_to_std_int_and_floor_mod_is_gone() {
    rejects("fn f() -> Int { quot(7, 2) }\n", "E_UNBOUND", "int::quot");
    rejects("fn f() -> Int { rem(7, 2) }\n", "E_UNBOUND", "int::rem");
    rejects("fn f() -> Int { floor_mod(7, 2) }\n", "E_UNBOUND", "`%`");
    assert_eq!(output("fn main() -> Unit ! {Console} { println(show((int::quot(-7, 2), int::rem(-7, 2), -7 % 2, floor_div(-7, 2)))) }\n"), "(-3, -1, 1, -4)\n");
    assert!(run("fn main() -> Unit ! {Console} { let z = 0\n println(show(int::quot(1, z))) }\n").unwrap_err().contains("int::quot"));
}

const LEN: &str = "use std::list::{List, Cons, Nil}\ntype Bag = Bag(Array[Int])\nimpl Len[Bag] {\n  fn len(self) {\n    let Bag(items) = self\n    len(items) * 2\n  }\n}\n\
fn sizes(c: c) -> Int where Len[c] {\n  len(c) + c.len()\n}\n\
fn main() -> Unit ! {Console} {\n  let d = dict::from_array([(1, \"a\"), (2, \"b\")])\n  let l: List[Int] = Cons(1, Cons(2, Cons(3, Nil)))\n\
  println(show((len([1, 2]), len(\"héllo\"), len(d), len(set::from_array([3, 1, 3])), len(l), len(range(2, 9)), len(Bag([1])))))\n\
  println(show((sizes([1, 2, 3]), sizes(l), sizes(\"ab\"), [1, 2].len(), l.len(), d.len(), array::len([7]))))\n}\n";

#[test]
fn len_is_a_trait_with_builtin_and_prelude_instances() {
    let expected = "(2, 6, 2, 2, 3, 7, 2)\n(6, 6, 4, 2, 3, 2, 1)\n";
    assert_eq!(output(LEN), expected);
    assert_eq!(both("len", LEN), expected);
    rejects("fn f(x: Int) -> Int { len(x) }\n", "E_NO_IMPL", "Len");
}

#[test]
fn len_keeps_its_contract_facts_only_on_builtin_collections() {
    let c = ok("fn a(xs: Array[Int]) -> Int\n  ensures result >= 0\n{\n  len(xs)\n}\n\
fn s(d: Dict[Int, Int]) -> Int\n  ensures result >= 0\n{\n  len(d)\n}\n\
struct Neg { n: Int }\nimpl Len[Neg] {\n  fn len(self) {\n    self.n\n  }\n}\n\
fn u(x: Neg) -> Int\n  ensures result >= 0\n{\n  len(x)\n}\n");
    let status = |f: &str| c.contracts.iter().find(|r| r.fn_name == f && r.kind.is_ensures()).unwrap().status;
    assert_eq!(status("a"), ContractStatus::Proved);
    assert_eq!(status("s"), ContractStatus::Proved);
    assert_eq!(status("u"), ContractStatus::RuntimeCheck, "a user `Len` impl is unknown code");
}

#[test]
fn bare_map_and_filter_are_array_functions_and_dot_calls_dispatch() {
    rejects("use std::list::{List}\nfn f(l: List[Int]) -> List[Int] { map(l, fn(x) { x }) }\n", "E_TYPE_MISMATCH", "xs.map(f)");
    rejects("fn f(o: Option[Int]) -> Option[Int] { filter(o, fn(x) { x > 0 }) }\n", "E_TYPE_MISMATCH", "option::filter");
    let src = "fn main() -> Unit ! {Console} {\n  let l = to_list([1, 2, 3])\n\
  println(show((map([1, 2], fn(x) { x + 1 }), filter([1, 2, 3], fn(x) { x > 1 }), [1, 2].map(fn(x) { x * 3 }))))\n\
  println(show((l.map(fn(x) { x * 10 }), l.filter(fn(x) { x != 2 }), Some(2).map(fn(x) { x + 1 }), range(0, 5).filter(fn(x) { x > 2 }), list::map(l, fn(x) { -x }))))\n}\n";
    assert_eq!(output(src), "([2, 3], [2, 3], [3, 6])\n(Cons(10, Cons(20, Cons(30, Nil))), Cons(1, Cons(3, Nil)), Some(3), [3, 4], Cons(-1, Cons(-2, Cons(-3, Nil))))\n");
}

// ---------------------------------------------------------------------------
// 5. Reservations

#[test]
fn laws_are_executable_since_v0_4() {
    // v0.4 Track 4-1A made `law` items executable (tests/v04_laws_and_args.rs).
    ok("trait Mon[a] {\n  fn op(x: a, y: a) -> a\n  law assoc(x: a, y: a, z: a) { op(op(x, y), z) == op(x, op(y, z)) }\n}\n");
    rejects("effect E {\n  law \"get is stable\" { true }\n  get() -> Int\n}\n", "E_PARSE", "lowercase name");
    // An operation or method that is merely named `law` is fine.
    ok("effect E {\n  law(x: Int) -> Int\n}\n");
    ok("trait T[a] {\n  fn law(self: a) -> Int\n}\n");
}

#[test]
fn typed_index_comprehensions_build_tensors_in_v0_8() {
    // v0.8: `[i => e]` builds a `Tensor` over the index set `i` ranges
    // over (an `Array` result is a type error), and a generator `for i => e`
    // is only the argument of `sum` / `reduce_sum`.
    rejects("fn f() -> Array[Int] { [i => i * 2] }\n", "E_TYPE_MISMATCH", "Tensor");
    rejects("fn f() -> Unit { for i => i }\n", "E_UNSUPPORTED", "sum");
    assert_eq!(
        output("fn main() -> Unit ! {Console} {\n  let t: Tensor[Int, (Fin[2], Fin[3])] = [i, j => ix::ordinal(i) * 3 + ix::ordinal(j)]\n  println(show(t))\n  println(show(sum(for i, j => t[i, j])))\n}\n"),
        "tensor([[0, 1, 2], [3, 4, 5]])\n15\n"
    );
    // Ordinary arrays, dict literals and `for ... in` loops are undisturbed.
    assert_eq!(
        output("fn main() -> Unit ! {Console} {\n  let i = 2\n  let j = 3\n  let xs = [i, j]\n  let d = [i: j]\n  var t = 0\n  for x in xs { t += x }\n  for (k, v) in d { t += k * v }\n  println(show((xs, t, [:] == d)))\n}\n"),
        "([2, 3], 11, false)\n"
    );
    // `t[i, j]` still parses (tensor indexing).
    let p = ker::parser::parse_module("fn f(t: T, i: Int, j: Int) -> Int { t[i, j] }\n", ker::span::SourceId(0), &mut 0);
    assert!(p.diagnostics.is_empty(), "{:?}", p.diagnostics.iter().map(|d| d.message.clone()).collect::<Vec<_>>());
}
