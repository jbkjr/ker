//! A type's `invariant`: where it is checked, what its clauses may do, what
//! the prover makes of them, and what `ker test` generates for the type.

use std::io::Read;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ker::diag::Diagnostic;
use ker::driver::{self, Checked};
use ker::resolve::CallableId;
use ker::tools;

fn check(src: &str) -> Checked {
    driver::check_str("test.ker", src)
}

fn ok(src: &str) -> Checked {
    let c = check(src);
    assert!(c.ok(), "expected no errors for:\n{src}\n{}", c.render());
    c
}

/// The one error of `src`, which has the code `code`.
fn rejects(src: &str, code: &str) -> Diagnostic {
    let c = check(src);
    let errors: Vec<&Diagnostic> = c.errors().collect();
    assert!(errors.len() == 1 && errors[0].code == code, "expected {code} alone for:\n{src}\n{}", c.render());
    errors[0].clone()
}

/// The text `d` points at.
fn at<'a>(src: &'a str, d: &Diagnostic) -> &'a str {
    &src[d.span.start..d.span.end]
}

/// `ker audit`'s entry for `name`.
fn audited(c: &Checked, name: &str) -> tools::AuditEntry {
    tools::audit(c).entries.into_iter().find(|e| e.name == name).unwrap_or_else(|| panic!("no audit entry for `{name}`"))
}

/// The types whose invariants the function `name` runs itself, sorted.
fn invariants_run_by(c: &Checked, name: &str) -> Vec<String> {
    let r = &c.resolved;
    let f = r.defs.iter().find(|d| d.name == name && d.module == r.entry_module()).unwrap_or_else(|| panic!("no `{name}`")).id;
    let types = |d| r.types.iter().find(|t| t.def == Some(d)).map(|t| t.name.clone());
    let mut out: Vec<String> = r.callables.calls(CallableId::Def(f)).iter().filter_map(|(x, _)| if let CallableId::Def(d) = x { types(*d) } else { None }).collect();
    out.sort();
    out
}

/// A directory of the test's own, removed at the end.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        static N: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!("ker-type-invariants-{tag}-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p.canonicalize().unwrap())
    }

    fn write(&self, rel: &str, text: &str) {
        let p = self.0.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, text).unwrap();
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Run `program` in `dir`, for a minute at most: then it is stopped, with
/// every program it started (a C compiler, what that compiled).
fn run_in(dir: &Path, program: &Path, args: &[&str]) -> Output {
    let mut child = Command::new(program).args(args).current_dir(dir).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).process_group(0).spawn().unwrap();
    // A pipe that nobody reads holds only so much, and then its writer waits.
    let (out, err) = (read_all(child.stdout.take().unwrap()), read_all(child.stderr.take().unwrap()));
    let deadline = Instant::now() + Duration::from_secs(60);
    while child.try_wait().unwrap().is_none() || !out.is_finished() || !err.is_finished() {
        if Instant::now() >= deadline {
            // The group has the number of the child that started it.
            let _ = Command::new("/bin/kill").args(["-KILL", &format!("-{}", child.id())]).status();
            let _ = child.wait();
            panic!("{} {args:?} did not finish", program.display());
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    Output { status: child.wait().unwrap(), stdout: out.join().unwrap(), stderr: err.join().unwrap() }
}

/// Read `pipe` to its end on a thread of its own.
fn read_all(mut pipe: impl Read + Send + 'static) -> JoinHandle<Vec<u8>> {
    std::thread::spawn(move || {
        let mut bytes = Vec::new();
        pipe.read_to_end(&mut bytes).unwrap();
        bytes
    })
}

fn ker(dir: &Path, args: &[&str]) -> Output {
    run_in(dir, Path::new(env!("CARGO_BIN_EXE_ker")), args)
}

fn code(o: &Output) -> i32 {
    o.status.code().unwrap_or(-1)
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

/// `src` run by the evaluator, as a debug build and as a `--release` build.
fn run_three_ways(src: &str) -> [(&'static str, Output); 3] {
    let t = TempDir::new("run");
    t.write("p.ker", src);
    let eval = ker(&t.0, &["run", "--eval", "p.ker"]);
    let built = |out: &str, extra: &[&str]| {
        let o = ker(&t.0, &[&["build", "-o", out][..], extra, &["p.ker"]].concat());
        assert_eq!(code(&o), 0, "build {extra:?}:\n{src}\n{}{}", stdout(&o), stderr(&o));
        run_in(&t.0, &t.0.join(out), &[])
    };
    [("the evaluator", eval), ("a debug build", built("debug", &[])), ("a release build", built("release", &["--release"]))]
}

/// `src` prints `want` and ends well, all three ways.
fn prints(src: &str, want: &str) {
    for (how, o) in run_three_ways(src) {
        assert_eq!((code(&o), stdout(&o).as_str()), (0, want), "{how}:\n{src}\n{}", stderr(&o));
    }
}

/// `src` prints `printed` and stops in `o` because `clause` (what the
/// message says after "invariant of") fails, at the text `points_at`.
fn stopped(how: &str, o: &Output, src: &str, printed: &str, clause: &str, points_at: &str) {
    let err = stderr(o);
    assert_eq!((code(o), stdout(o).as_str()), (3, printed), "{how}:\n{src}\n{err}");
    assert!(err.contains(&format!("invariant of {clause}")), "{how}: expected {clause}:\n{src}\n{err}");
    let start = src.rfind(points_at).unwrap_or_else(|| panic!("no `{points_at}` in:\n{src}"));
    let shown = if how == "the evaluator" {
        let line = src[..start].matches('\n').count() + 1;
        assert!(err.contains("E_CONTRACT_INVARIANT"), "{how}:\n{src}\n{err}");
        format!("p.ker:{line}:{}", start - src[..start].rfind('\n').map_or(0, |n| n + 1) + 1)
    } else {
        format!("[p.ker:{start}..{}]", start + points_at.len())
    };
    assert!(err.contains(&shown), "{how}: expected it at {shown}:\n{src}\n{err}");
}

/// [`stopped`], all three ways.
fn stops(src: &str, printed: &str, clause: &str, points_at: &str) {
    for (how, o) in run_three_ways(src) {
        stopped(how, &o, src, printed, clause, points_at);
    }
}

// ---------------------------------------------------------------------------
// What makes a value of a type

const NESTED: &str = "\
struct Pos { n: Int }
  invariant n > 0
struct Pair { p: Pos, m: Int }
  invariant m >= 0
struct Plain { n: Int, q: Pair }
";

#[test]
fn assigning_a_field_runs_the_invariant_of_each_type_around_it() {
    let c = ok(&format!(
        "{NESTED}\
fn inner(q0: Pair, v: Int) -> Pair {{ var q = q0; q.p.n = v; q }}
fn outer(q0: Pair, v: Pos) -> Pair {{ var q = q0; q.p = v; q }}
fn from_plain(a0: Plain, v: Int) -> Plain {{ var a = a0; a.q.m = v; a }}
fn in_array(xs0: Array[Pos], v: Int) -> Array[Pos] {{ var xs = xs0; xs[0].n = v; xs }}
fn in_lambda(p: Pos) -> (Int) -> Pos {{ fn(v: Int) {{ var q = p; q.n = v; q }} }}
fn no_invariant(a0: Plain, v: Int) -> Plain {{ var a = a0; a.n = v; a }}
fn whole(p: Pos, v: Pos) -> Pos {{ var q = p; q = v; q }}
"
    ));
    assert_eq!(invariants_run_by(&c, "inner"), ["Pair", "Pos"]);
    assert_eq!(invariants_run_by(&c, "outer"), ["Pair"]);
    assert_eq!(invariants_run_by(&c, "from_plain"), ["Pair"]);
    assert_eq!(invariants_run_by(&c, "in_array"), ["Pos"]);
    assert_eq!(invariants_run_by(&c, "in_lambda"), ["Pos"]);
    assert!(invariants_run_by(&c, "no_invariant").is_empty());
    assert!(invariants_run_by(&c, "whole").is_empty());
}

#[test]
fn a_local_fn_runs_the_invariants_of_its_own_assignments() {
    let c = ok(&format!("{NESTED}fn f(p: Pos) -> Pos {{\n  fn set(v: Int) -> Pos {{ var q = p; q.n = v; q }}\n  set(3)\n}}\n"));
    assert!(invariants_run_by(&c, "f").is_empty());
    let r = &c.resolved;
    let local = *r.local_fns.keys().find(|b| r.local_fn(**b).is_some_and(|f| f.name == "set")).expect("the local `fn`");
    let pos = r.types.iter().find(|t| t.name == "Pos").and_then(|t| t.def).unwrap();
    assert!(r.callables.calls(CallableId::Local(local)).iter().any(|(x, _)| *x == CallableId::Def(pos)));
}

#[test]
fn audit_says_an_assignment_that_runs_an_invariant_may_trap() {
    let c = ok(&format!(
        "{NESTED}\
fn set_pos(p: Pos, v: Int) -> Pos {{ var q = p; q.n = v; q }}
fn set_inner(q0: Pair, v: Int) -> Pair {{ var q = q0; q.p.n = v; q }}
fn set_plain(a0: Plain, v: Int) -> Plain {{ var a = a0; a.n = v; a }}
"
    ));
    assert!(audited(&c, "set_pos").may_trap);
    assert!(audited(&c, "set_inner").may_trap);
    assert!(!audited(&c, "set_plain").may_trap);
}

#[test]
fn audit_says_a_constructor_that_runs_an_invariant_may_trap() {
    let c = ok("\
let limit: Int = 0
type S = A | B derive(Ix)
  invariant limit > 0
type W = Wrap(Int)
  invariant limit > 0
type Free = C | D(Int)
fn no_fields(k: Int) -> S { A }
fn called(k: Int) -> W { Wrap(k) }
fn held(k: Int) -> (Int) -> W { Wrap }
fn read(s: S) -> Int { match s { A => 1, B => 2 } }
fn free(k: Int) -> Free { C }
");
    for (name, may_trap) in [("no_fields", true), ("called", true), ("held", true), ("read", false), ("free", false)] {
        assert_eq!(audited(&c, name).may_trap, may_trap, "{name}");
    }
}

// ---------------------------------------------------------------------------
// An invariant makes no value of its own type

#[test]
fn an_invariant_may_not_make_a_value_of_its_own_type() {
    // (program, what the error points at, what the message says)
    for (src, points_at, says) in [
        ("struct P { n: Int }\n  invariant P { n: 1 }.n <= n\n", "P { n: 1 }", "makes a value of `P`"),
        ("struct P { n: Int }\n  spec invariant P { n: 1 }.n <= n\n", "P { n: 1 }", "makes a value of `P`"),
        ("type P = Mk { n: Int }\n  spec invariant len(map([n], Mk)) == 1\n", "Mk", "makes a value of `P`"),
        ("struct P { n: Int }\n  invariant n > 0\n  invariant same(n)\ntotal fn same(n: Int) -> Bool { P { n }.n == n }\n", "same", "calls `same`, which makes a value of `P`"),
        (
            "struct P { n: Int, kids: Array[P] }\n  invariant first(kids)\ntotal fn first(ps: Array[P]) -> Bool { if len(ps) > 0 { var p = ps[0]; p.n = 1; p.n > 0 } else { true } }\n",
            "first",
            "calls `first`, which makes a value of `P`",
        ),
        (
            "struct P { n: Int }\n  invariant far(n)\ntotal fn far(n: Int) -> Bool { near(n) == n }\ntotal fn near(n: Int) -> Int { P { n }.n }\n",
            "far",
            "calls `far`, which leads to making a value of `P`",
        ),
    ] {
        let d = rejects(src, "E_IMPURE_CONTRACT");
        assert_eq!(at(src, &d), points_at, "{src}");
        assert!(d.message.contains(says), "{src}\n{}", d.message);
    }
}

#[test]
fn two_types_may_not_make_each_other_in_their_invariants() {
    let src = "struct P { n: Int }\n  invariant Q { n }.n == n\nstruct Q { n: Int }\n  invariant P { n }.n == n\n";
    let c = check(src);
    let errors: Vec<&Diagnostic> = c.errors().collect();
    assert!(errors.len() == 2 && errors.iter().all(|d| d.code == "E_IMPURE_CONTRACT"), "{}", c.render());
    assert!(errors[0].message.contains("makes a value of `Q`, whose invariant makes a value of `P`"), "{}", errors[0].message);
}

#[test]
fn an_invariant_may_not_read_a_constant_that_makes_its_type() {
    let c = check("struct P { n: Int }\n  invariant n <= top.n\nlet top: P = P { n: 10 }\n");
    let mut codes: Vec<&str> = c.errors().map(|d| d.code.as_str()).collect();
    codes.sort();
    assert_eq!(codes, ["E_CYCLIC_CONSTANT", "E_IMPURE_CONTRACT"], "{}", c.render());
    assert!(c.errors().any(|d| d.message.contains("reads `top`, which makes a value of `P`")), "{}", c.render());
}

#[test]
fn an_invariant_answers_for_the_impls_its_calls_select() {
    let bounds = "trait Mk[a] { total fn ok(self: a) -> Bool }\ntotal fn good(x: a) -> Bool where Mk[a] { ok(x) }\nimpl Mk[Int] { total fn ok(self) { P { n: 1 }.n == self } }\nimpl Mk[Bool] { total fn ok(self) { self } }\n";
    let d = rejects(&format!("{bounds}struct P {{ n: Int }}\n  invariant good(n)\n"), "E_IMPURE_CONTRACT");
    assert!(d.message.contains("which makes a value of `P`"), "{}", d.message);
    // The impl it selects here makes no `P`.
    ok(&format!("{bounds}struct P {{ n: Int }}\n  invariant good(true) and n > 0\n"));
    let shown = "struct Q { k: Int }\nimpl Show[Q] { fn show(self) -> String { \"{P { n: 1, q: self }.n}\" } }\n";
    rejects(&format!("{shown}struct P {{ n: Int, q: Q }}\n  spec invariant show(q) != \"\"\n"), "E_IMPURE_CONTRACT");
}

#[test]
fn an_invariant_may_read_its_own_type_and_make_values_of_others() {
    ok("struct P { n: Int, next: Option[P] }\n  invariant match next { Some(P { n: m, .. }) => m < n, None => true }\n");
    ok("struct P { n: Int }\n  invariant Q { k: n }.k > 0\nstruct Q { k: Int }\n  invariant k > 0\n");
    // Assigning a whole variable makes nothing.
    ok("struct P { n: Int, kids: Array[P] }\n  spec invariant swap(kids)\ntotal fn swap(ps: Array[P]) -> Bool { if len(ps) > 0 { var p = ps[0]; p = ps[0]; p.n > 0 } else { true } }\n");
}

// ---------------------------------------------------------------------------
// The cost rule of contracts

#[test]
fn an_impure_clause_is_named_by_its_keyword() {
    let t = "fn spin(n: Int) -> Int { var i = n; while i != 1 { i += 1 }; i }\nfn says() -> Int ! Console { println(\"x\"); 1 }\n";
    for (src, says) in [
        ("struct P { n: Int }\n  spec invariant spin(n) == 1", "Invariants must be pure, but this `spec invariant` calls `spin`"),
        ("struct P { n: Int }\n  invariant says() == n", "Invariants must be pure, but this `invariant` calls `says`"),
        ("fn f(n: Int) { assert spin(n) == 1 }", "Assertions must be pure, but this `assert` calls `spin`"),
        ("fn f(n: Int) -> Int\n  spec requires spin(n) == 1\n{ n }", "Contracts must be pure, but this `spec requires` calls `spin`"),
    ] {
        let d = rejects(&format!("{t}{src}\n"), "E_IMPURE_CONTRACT");
        assert!(d.message.starts_with(says), "{src}: {}", d.message);
    }
}

#[test]
fn an_invariant_obeys_the_cost_rule_of_contracts() {
    let helpers = "\
fn all_pos(xs: Array[Int]) -> Bool { var ok = true; for x in xs { if x <= 0 { ok = false } }; ok }
fn quick(xs: Array[Int]) -> Bool { all_pos(xs) }
total fn small(xs: Array[Int]) -> Bool { len(xs) < 9 }
";
    // (clause, what the error points at, what the message says)
    for (clause, points_at, says) in [
        ("all_pos(xs)", "all_pos(xs)", "calls `all_pos`"),
        ("quick(xs)", "quick(xs)", "calls `quick`"),
        ("{ for x in xs { let _ = x }; true }", "for x in xs { let _ = x }", "contains a `for` loop"),
        ("xs == ys", "xs == ys", "structural comparison"),
        ("len(xs ++ ys) < 9", "xs ++ ys", "uses `++`"),
        ("{ let f = fn(x: Int) { x }; len(xs) < 9 }", "fn(x: Int) { x }", "makes a lambda"),
        ("{ fn f(x: Int) -> Int { x }; len(xs) < 9 }", "{ fn f(x: Int) -> Int { x }; len(xs) < 9 }", "declares a local `fn`"),
    ] {
        let src = format!("{helpers}struct S {{ xs: Array[Int], ys: Array[Int] }}\n  invariant {clause}\n");
        let d = rejects(&src, "E_INVARIANT_NOT_O1");
        assert_eq!(at(&src, &d), points_at, "{src}");
        assert!(d.message.contains(says) && d.message.contains("`invariant` on `S`"), "{src}\n{}", d.message);
        assert!(d.hint.as_deref().is_some_and(|h| h.contains("`spec invariant`")), "{src}");
        ok(&src.replace("  invariant", "  spec invariant"));
    }
    ok(&format!("{helpers}struct S {{ xs: Array[Int], ys: Array[Int] }}\n  invariant small(xs) and len(xs) == len(ys)\n"));
    // A helper may read other values of the type.
    ok("struct P { n: Int, kids: Array[P] }\n  invariant first(kids)\ntotal fn first(ps: Array[P]) -> Bool { if len(ps) > 0 { ps[0].n > 0 } else { true } }\n");
}

/// An index set whose invariant calls `count`, code that lists index sets
/// for a caller, and `count`.
fn index_set(count: &str) -> String {
    format!(
        "type S = A | B derive(Ix)
  invariant count(1) > 0
trait All[s]: Ix[s] {{
  fn all(x: s) -> Tensor[Float, s] {{ [i => 1.0] }}
}}
impl All[S] {{}}
fn ones(k: Int) -> Tensor[Float, s] where Ix[s] {{ [i => 1.0] }}
fn more(k: Int, x: s) -> Tensor[Float, s] where All[s] {{ ones(k) }}
fn count(n: Int) -> Int {{ {count} }}
"
    )
}

#[test]
fn listing_an_index_set_makes_its_values() {
    for lists in [
        "let t: Tensor[Float, S] = [i => 1.0]; n",
        "let t: Tensor[Float, (Fin[2], S)] = [i, j => 1.0]; n",
        "let x: Option[S] = ix::from_int(n); n",
        "let t: Tensor[Float, S] = ones(n); n",
        "let f: (Int) -> Tensor[Float, S] = ones; n",
        "let f: (S) -> Tensor[Float, S] = all; n",
        "let f: (Int, S) -> Tensor[Float, S] = more; n",
    ] {
        let src = index_set(lists);
        assert_eq!(at(&src, &rejects(&src, "E_IMPURE_CONTRACT")), "count", "{src}");
    }
    ok(&index_set("let t: Tensor[Float, Fin[2]] = ones(n); n"));
    ok(&format!("{}fn f(x: S) -> Tensor[Float, S] {{ more(1, x) }}\n", index_set("n")));

    let c = ok(&format!("{}fn at_enum(k: Int) -> Option[S] {{ ix::from_int(k) }}\nfn at_fin(k: Int) -> Option[Fin[2]] {{ ix::from_int(k) }}\n", index_set("n")));
    assert_eq!([invariants_run_by(&c, "at_enum"), invariants_run_by(&c, "at_fin")], [vec!["S".to_string()], vec![]]);
}

// ---------------------------------------------------------------------------
// The check

/// `Pos`, and a number the prover does not know.
const POS: &str = "struct Pos { n: Int }\n  invariant n > 0\nfn id(x: Int) -> Int { x }\n";
const POS_FAILS: &str = "`Pos` failed: invariant n > 0";

fn main_of(body: &str) -> String {
    format!("fn main() ! Console {{ {body} }}\n")
}

#[test]
fn a_struct_literal_checks_the_invariant() {
    prints(&format!("{POS}{}", main_of("println(show(Pos { n: id(5) }.n))")), "5\n");
    stops(&format!("{POS}{}", main_of("println(show(Pos { n: id(0) }.n))")), "", POS_FAILS, "Pos { n: id(0) }");
    stops(&format!("{POS}{}", main_of("let p = Pos { n: id(2) }; println(show(p.n)); println(show(Pos { ..p, n: id(0) }.n))")), "2\n", POS_FAILS, "Pos { ..p, n: id(0) }");
}

#[test]
fn a_constructor_checks_the_invariant() {
    let t = "type T = Mk { n: Int }\n  invariant n > 0\nfn id(x: Int) -> Int { x }\nfn num(t: T) -> Int { match t { Mk { n } => n } }\n";
    let fails = "`T` failed: invariant n > 0";
    prints(&format!("{t}{}", main_of("println(show(num(Mk(id(1))) + num(id(2) |> Mk)))")), "3\n");
    stops(&format!("{t}{}", main_of("println(show(num(Mk(id(0)))))")), "", fails, "Mk(id(0))");
    stops(&format!("{t}{}", main_of("println(show(num(id(0) |> Mk)))")), "", fails, "id(0) |> Mk");
}

#[test]
fn a_constructor_used_as_a_value_checks_the_invariant() {
    // Its uses share one function, so the message points at the clause.
    let t = "type T = Mk { n: Int, m: Int }\n  invariant n > 0\n  invariant m > n\nfn id(x: Int) -> Int { x }\nfn num(t: T) -> Int { match t { Mk { n, .. } => n } }\nfn call(f: (Int, Int) -> T, x: Int) -> Int { num(f(x, 7)) }\n";
    prints(&format!("{t}{}", main_of("println(show(call(Mk, id(3))))")), "3\n");
    stops(&format!("{t}{}", main_of("println(show(call(Mk, id(0))))")), "", "`T` failed: invariant n > 0", "invariant n > 0");
    stops(&format!("{t}{}", main_of("println(show(call(Mk, id(8))))")), "", "`T` failed: invariant m > n", "invariant m > n");
}

#[test]
fn a_constructor_without_fields_checks_the_invariant() {
    let t = "let limit: Int = 0\ntype T = Alone | With(Int)\n  invariant limit > 0\nfn name(t: T) -> String { \"made\" }\n";
    stops(&format!("{t}{}", main_of("println(name(Alone))")), "", "`T` failed: invariant limit > 0", "Alone");
}

#[test]
fn a_field_assignment_checks_the_invariant() {
    prints(&format!("{POS}{}", main_of("var p = Pos { n: id(1) }; p.n = id(4); p.n += 1; println(show(p.n))")), "5\n");
    stops(&format!("{POS}{}", main_of("var p = Pos { n: id(1) }; p.n = id(0); println(show(p.n))")), "", POS_FAILS, "p.n = id(0)");
    stops(&format!("{POS}{}", main_of("var p = Pos { n: id(1) }; p.n -= 1; println(show(p.n))")), "", POS_FAILS, "p.n -= 1");
    stops(&format!("{POS}{}", main_of("var a = [Pos { n: id(1) }]; a[0].n = id(0); println(show(a[0].n))")), "", POS_FAILS, "a[0].n = id(0)");
}

#[test]
fn a_field_assignment_checks_every_type_around_the_field() {
    let q = format!("{POS}struct Q {{ p: Pos, m: Int }}\n  invariant m >= p.n\n");
    let set = |v: &str| format!("{q}{}", main_of(&format!("var q = Q {{ p: Pos {{ n: id(3) }}, m: 5 }}; q.p.n = id({v}); println(show(q.p.n))")));
    prints(&set("4"), "4\n");
    stops(&set("9"), "", "`Q` failed: invariant m >= p.n", "q.p.n = id(9)");
    // The inner value is made first.
    stops(&set("0"), "", POS_FAILS, "q.p.n = id(0)");
}

#[test]
fn two_field_assignments_make_two_values() {
    let r = "struct R { lo: Int, hi: Int }\n  invariant lo <= hi\nfn id(x: Int) -> Int { x }\n";
    let from = "let r = R { lo: id(1), hi: 2 }; ";
    stops(&format!("{r}{}", main_of(&format!("{from}var q = r; q.lo = id(5); q.hi = 9; println(show(q.hi))"))), "", "`R` failed: invariant lo <= hi", "q.lo = id(5)");
    prints(&format!("{r}{}", main_of(&format!("{from}println(show(R {{ ..r, lo: id(5), hi: 9 }}.hi))"))), "9\n");
}

#[test]
fn every_field_is_computed_before_the_check() {
    let src = format!("struct P {{ n: Int, m: Int }}\n  invariant n > 0\nfn say(x: Int) -> Int ! Console {{ println(\"{{x}}\"); x }}\n{}", main_of("println(show(P { n: say(0), m: say(1) }.m))"));
    stops(&src, "0\n1\n", "`P` failed: invariant n > 0", "P { n: say(0), m: say(1) }");
}

#[test]
fn a_default_is_checked_where_the_value_is_made() {
    let p = "fn id(x: Int) -> Int { x }\nstruct P { n: Int = id(0), m: Int = 1 }\n  invariant n > 0\nfn get(p: P = P { n: id(0 - 1) }) -> Int { p.n }\n";
    prints(&format!("{p}{}", main_of("println(show(get(P { n: 2 })))")), "2\n");
    stops(&format!("{p}{}", main_of("println(show(P { m: 3 }.m))")), "", "`P` failed: invariant n > 0", "P { m: 3 }");
    stops(&format!("{p}{}", main_of("println(show(get()))")), "", "`P` failed: invariant n > 0", "P { n: id(0 - 1) }");
}

#[test]
fn a_generic_type_is_checked_at_each_instance() {
    let b = "struct B[a] { xs: Array[a], cap: Int }\n  invariant len(xs) <= cap\nfn mk(xs: Array[a], cap: Int) -> B[a] { B { xs, cap } }\n";
    stops(&format!("{b}{}", main_of("println(show(mk([\"a\", \"b\"], 2).cap)); println(show(mk([1, 2, 3], 2).cap))")), "2\n", "`B` failed: invariant len(xs) <= cap", "B { xs, cap }");
}

#[test]
fn a_constant_is_computed_before_an_invariant_reads_it() {
    // `first` is written before `limit`, which its type's invariant reads.
    let p = "let first: P = P { n: 5 }\nstruct P { n: Int }\n  invariant n <= limit\nlet limit: Int = small(3)\nfn small(n: Int) -> Int { n * 2 }\n";
    prints(&format!("{p}{}", main_of("println(show(first.n))")), "5\n");
    let set = p.replace("P { n: 5 }", "{ var q = P { n: 1 }; q.n = 7; q }");
    stops(&format!("{set}{}", main_of("println(show(first.n))")), "", "`P` failed: invariant n <= limit", "q.n = 7");
}

#[test]
fn the_values_of_an_index_enum_are_checked() {
    let s = "let limit: Int = 0\ntype S = A | B derive(Ix)\n  invariant limit > 0\n";
    stops(&format!("{s}{}", main_of("let t: Tensor[Float, S] = [i => 1.0]; println(show(tensor::sum_strict(t)))")), "", "`S` failed: invariant limit > 0", "[i => 1.0]");
}

#[test]
fn a_generic_function_that_lists_an_index_set_checks_its_values() {
    let t = "type S = A | B derive(Ix)\n  invariant limit > 0\nfn ones(k: Int) -> Tensor[Float, s] where Ix[s] { [i => 1.0] }\n";
    let main = main_of("let t: Tensor[Float, S] = ones(1); println(show(tensor::sum_strict(t)))");
    prints(&format!("let limit: Int = 1\n{t}{main}"), "2.0\n");
    stops(&format!("let limit: Int = 0\n{t}{main}"), "", "`S` failed: invariant limit > 0", "[i => 1.0]");
}

#[test]
fn a_spec_invariant_is_checked_except_in_a_release_build() {
    let src = format!("{}{}", POS.replace("  invariant", "  spec invariant"), main_of("println(show(Pos { n: id(0) }.n))"));
    let [eval, debug, release] = run_three_ways(&src);
    for (how, o) in [&eval, &debug] {
        stopped(how, o, &src, "", "`Pos` failed: spec invariant n > 0", "Pos { n: id(0) }");
    }
    assert_eq!((code(&release.1), stdout(&release.1).as_str()), (0, "0\n"), "{}", stderr(&release.1));

    let t = TempDir::new("spec-test");
    t.write("t.ker", &format!("{}test \"zero\" {{ assert(Pos {{ n: id(0) }}.n == 0) }}\n", POS.replace("  invariant", "  spec invariant")));
    let o = ker(&t.0, &["test", "--no-cache", "t.ker"]);
    assert!(code(&o) == 1 && stdout(&o).contains("`Pos` failed: spec invariant n > 0"), "{}{}", stdout(&o), stderr(&o));
    assert_eq!(code(&ker(&t.0, &["test", "--no-cache", "--release", "t.ker"])), 0);
}

#[test]
fn an_exact_function_answers_for_the_invariants_of_the_values_it_makes() {
    let t = "total fn pos(t: Tensor[Float, Fin[2]]) -> Bool { tensor::reduce_sum(t) > 0.0 }\nstruct W { t: Tensor[Float, Fin[2]] }\n  spec invariant pos(t)\n";
    rejects(&format!("{t}@exact\nfn make(t: Tensor[Float, Fin[2]]) -> W {{ W {{ t }} }}\n"), "E_EXACT_FAST_OP");
    rejects(&format!("{t}@exact\nfn set(w: W, t: Tensor[Float, Fin[2]]) -> W {{ var x = w; x.t = t; x }}\n"), "E_EXACT_FAST_OP");
    ok(&format!("{t}@exact\nfn get(w: W) -> Tensor[Float, Fin[2]] {{ w.t }}\n"));
    ok("total fn pos(x: Float) -> Bool { x * 2.0 >= 0.0 }\nstruct W { x: Float }\n  invariant pos(x)\n@exact\nfn make(x: Float) -> W { W { x } }\n");
}

#[test]
fn a_recursive_call_inside_a_checked_constructor_is_not_a_tail_call() {
    // `up` is never called, so only the source can say so.
    let up = "type L = E | N { v: Int, next: L }\n  invariant limit > 0\nlet limit: Int = 1\n@tco\nfn up(k: Int) -> L { if k <= 0 { E } else { N(k, up(k - 1)) } }\n";
    let d = rejects(up, "E_TCO");
    assert_eq!(at(up, &d), "up(k - 1)");
    let why = "this recursive call is not in tail position (the `invariant` of `L` is checked after the call returns): it would use";
    assert!(d.message.starts_with(&format!("`up` is marked `@tco`, but {why}")), "{}", d.message);
    assert_eq!(d.hint.as_deref(), Some("Make the recursive call the last thing the function does (pass an accumulator); otherwise remove `@tco`."));
    ok(&up.replace("  invariant limit > 0\n", ""));
    // `--release` erases a `spec` clause, and then the call is a loop.
    ok(&up.replace("  invariant", "  spec invariant"));
    // In a function with an `ensures`, each call says which check comes after it.
    let both = up.replace("fn up(k: Int) -> L { if k <= 0 { E } else { N(k, up(k - 1)) } }", "fn up(k: Int) -> L\n  ensures limit > 0\n{ fn step(j: Int) -> L { N(j, up(j - 1)) }; if k <= 0 { E } else { step(k) } }");
    let c = check(&both);
    let said: Vec<(&str, bool, bool)> = c.errors().map(|d| (at(&both, d), d.message.contains(why), d.message.contains("(`ensures` is checked after the call returns)"))).collect();
    assert_eq!(said, [("up(j - 1)", true, false), ("step(k)", false, true)], "{}", c.render());
    // Before the last argument the call is no loop, invariant or not.
    let first = "type L = E | N { next: L, v: Int }\n  invariant limit > 0\nlet limit: Int = 1\n@tco\nfn up(k: Int) -> L { if k <= 0 { E } else { N(up(k - 1), k) } }\n";
    for src in [first.to_string(), first.replace("  invariant limit > 0\n", "")] {
        let d = rejects(&src, "E_TCO");
        assert!(d.message.contains("this recursive call is not in tail position: it would use"), "{}", d.message);
    }
}

// ---------------------------------------------------------------------------
// What the prover decides

/// How many invariant checks `src` lowers to.
fn checks_of(src: &str, verify_proved: bool) -> usize {
    let p = ker::lower::lower_program_with(&ok(src), false, verify_proved).unwrap_or_else(|d| panic!("{src}\n{d:?}"));
    p.to_string().matches("invariant of `Pos` failed").count()
}

#[test]
fn an_invariant_that_always_holds_needs_no_check() {
    let src = |clause: &str| format!("struct Pos {{ n: Int }}\n  {clause}\n  invariant n > 0\nfn id(x: Int) -> Int {{ x }}\n{}", main_of("println(show(Pos { n: id(5) }.n))"));
    assert_eq!(checks_of(&src("invariant 1 < 2"), false), 1);
    assert_eq!(checks_of(&src("invariant 1 < 2"), true), 2);
    // A `spec` clause is only ever checked.
    assert_eq!(checks_of(&src("spec invariant 1 < 2"), false), 2);
    // Whether a condition that may trap holds is known once it ran.
    assert_eq!(checks_of(&src("invariant n + 1 > n or true"), false), 2);
    prints(&src("invariant 1 < 2"), "5\n");
}

#[test]
fn an_invariant_that_never_holds_is_refused() {
    for kw in ["invariant", "spec invariant"] {
        let src = format!("struct Pos {{ n: Int }}\n  {kw} n > 0 and 1 > 2\n");
        assert_eq!(at(&src, &rejects(&src, "E_CONTRACT_FAILS")), format!("{kw} n > 0 and 1 > 2"));
    }
}

#[test]
fn a_value_known_to_break_the_invariant_is_refused() {
    let t = "struct R { lo: Int, hi: Int }\n  invariant lo <= hi\ntype T = Mk { n: Int }\n  invariant n > 0\nstruct Box { t: T, r: R }\n  invariant r.lo > 0\n";
    for (body, made) in [
        ("fn f() -> T { Mk(0) }", "Mk(0)"),
        ("fn f() -> T { -3 |> Mk }", "-3 |> Mk"),
        ("fn f(x: Int) -> T { if x < 0 { Mk { n: x } } else { Mk(1) } }", "Mk { n: x }"),
        ("fn f(x: Int) -> R { R { hi: x, lo: x + 1 } }", "R { hi: x, lo: x + 1 }"),
        ("fn f(r: R) -> R { R { ..r, lo: 5, hi: 4 } }", "R { ..r, lo: 5, hi: 4 }"),
        ("fn f(t: T) -> T { var x = t; x.n = 0; x }", "x.n = 0"),
        ("fn f(b: Box) -> Box { var x = b; x.t.n = -1; x }", "x.t.n = -1"),
    ] {
        let src = format!("{t}{body}\n");
        assert_eq!(at(&src, &rejects(&src, "E_CONTRACT_VIOLATION")), made, "{src}");
    }
    // What one field says is no reason to refuse.
    ok(&format!("{t}fn f(r: R, x: Int) -> R {{ var y = R {{ ..r, lo: 5 }}; y.hi = 4; y.lo = x; y }}\nfn g(b: Box) -> Box {{ var x = b; x.r.lo = 0; x }}\nfn h(t: T) -> T {{ var x = t; x.n -= 1; x }}\n"));
    // Nor is what a `spec` clause says.
    let src = format!("{}{}", POS.replace("  invariant", "  spec invariant"), main_of("println(show(Pos { n: 0 }.n))"));
    ok(&src);
    let t = TempDir::new("spec-known");
    t.write("p.ker", &src);
    stopped("the evaluator", &ker(&t.0, &["run", "--eval", "p.ker"]), &src, "", "`Pos` failed: spec invariant n > 0", "Pos { n: 0 }");
}

#[test]
fn a_constructor_called_with_labels_has_one_error() {
    let t = "type T = Mk { a: Int, n: Int }\n  invariant n > 0\n";
    for make in ["Mk(n: 5, a: 0)", "Mk(0, n: 0)", "0 |> Mk(n: 0)"] {
        rejects(&format!("{t}fn f() -> T {{ {make} }}\n"), "E_ARG_NAMED_INDIRECT");
    }
}

/// Types whose invariant divides by a field.
const DIVIDES: &str = "\
type Q = Mk { n: Int, m: Int }
  invariant 10 % n == 0
type One = Only { n: Int }
  invariant 10 % n == 0
type Safe = Tested { n: Int }
  invariant n != 0 and 10 % n == 0
fn plain(x: Int) -> One { Only(x) }
";

#[test]
fn a_total_fn_may_make_a_value_whose_invariant_may_fail() {
    let total = "total fn make(x: Int) -> Pos { Pos { n: x } }\ntotal fn set(p: Pos, x: Int) -> Pos { var q = p; q.n = x; q }\n";
    prints(&format!("{POS}{total}{}", main_of("println(show(set(make(id(1)), 2).n))")), "2\n");
    stops(&format!("{POS}{total}{}", main_of("println(show(set(make(id(1)), 0).n))")), "", POS_FAILS, "q.n = x");
}

#[test]
fn a_total_fn_may_not_make_a_value_whose_invariant_may_trap() {
    for (body, points_at) in [
        ("total fn u(x: Int) -> One { Only(x) }", "Only(x)"),
        ("total fn u(x: Int) -> One { Only { n: x } }", "Only { n: x }"),
        ("total fn u(q: One, x: Int) -> One { var p = q; p.n = x; p }", "p.n = x"),
        ("total fn u(x: Int) -> One { plain(x) }", "plain(x)"),
        ("total fn u() -> (Int) -> One { fn(x) { Only(x) } }", "Only(x)"),
        ("total fn u(xs: Array[Int]) -> Array[One] { xs.map(Only) }", "Only"),
        ("total fn u(xs: Array[Int]) -> Array[One] { xs.map(plain) }", "plain"),
        ("total fn u() -> (Int) -> One { Only }", "Only"),
        // Another field, or a value that is not the field's any more, says nothing.
        ("total fn u(x: Int, y: Int) -> Q { if y != 0 { Mk(x, y) } else { Mk(1, y) } }", "Mk(x, y)"),
        ("total fn u(q: Q, y: Int) -> Q { var p = q; if y != 0 { p.m = y }; p }", "p.m = y"),
        ("total fn u(q: One, x: Int) -> One { var p = q; if x != 0 { p.n += x }; p }", "p.n += x"),
        ("total fn u(x0: Int, y: Int) -> One { var x = x0; if x != 0 { x = y; Only(x) } else { Only(1) } }", "Only(x)"),
        // The 5 is written when the first field has been read.
        ("total fn u(x0: Int) -> Q { var x = x0; Mk(x, { x = 5; 1 }) }", "Mk(x, { x = 5; 1 })"),
    ] {
        let src = format!("{DIVIDES}{body}\n");
        assert_eq!(at(&src, &rejects(&src, "E_TOTAL_OBLIGATION")), points_at, "{src}");
    }
    // Through a constant that holds the constructor.
    let src = format!("{DIVIDES}let make = Only\ntotal fn u(xs: Array[Int]) -> Array[One] {{ xs.map(make) }}\n");
    assert_eq!(at(&src, &rejects(&src, "E_TOTAL_OBLIGATION")), "make");
    // A function of a clause traps like the clause, and a broken `requires` traps.
    rejects("fn divides(n: Int) -> Bool { 10 % n == 0 }\nstruct A { n: Int }\n  invariant divides(n)\ntotal fn u(x: Int) -> A { A { n: x } }\n", "E_TOTAL_OBLIGATION");
    rejects("fn need(n: Int) -> Bool\n  requires n > 0\n{ true }\nstruct A { n: Int }\n  invariant need(n)\ntotal fn u(x: Int) -> A { A { n: x } }\n", "E_TOTAL_OBLIGATION");
}

/// `n` types, each of whose invariants makes `values` values of the one
/// before; `first` is the invariant of `A0`.
fn nested_types(n: usize, first: &str, values: usize) -> String {
    let made = |k: usize| (0..values).map(|i| format!("A{k} {{ n: n + {i} }}.n > {i}")).collect::<Vec<_>>().join(" or ");
    let rest: String = (1..n).map(|k| format!("struct A{k} {{ n: Int }}\n  invariant {}\n", made(k - 1))).collect();
    format!("struct A0 {{ n: Int }}\n  invariant {first}\n{rest}")
}

#[test]
fn a_total_fn_may_make_a_value_whose_invariant_traps_for_no_fields() {
    // That `A10` traps for none is known when `g` asks, or the types would
    // nest too deep to follow for an `x` of which something is known.
    let types = nested_types(20, "n != 0 and 10 % n == 0", 1);
    ok(&format!("{types}total fn f(x: Int) -> A10 {{ A10 {{ n: x }} }}\ntotal fn g(x: Int) -> A19\n  requires x > 3\n{{ A19 {{ n: x }} }}\n"));
}

#[test]
fn types_that_make_several_of_each_other_are_checked_in_little_time() {
    let t = TempDir::new("nested");
    t.write("p.ker", &format!("{}total fn f(x: Int) -> A14\n  requires x > 3\n{{ A14 {{ n: x }} }}\n", nested_types(15, "10 % (n + 1) != 11", 6)));
    let o = ker(&t.0, &["check", "p.ker"]);
    assert_eq!(code(&o), 0, "{}{}", stdout(&o), stderr(&o));
}

#[test]
fn a_total_fn_may_make_a_value_whose_invariant_can_be_computed() {
    for body in [
        // The clause tests what it divides by.
        "total fn u(x: Int) -> Safe { Tested(x) }",
        "total fn u(q: Safe, x: Int) -> Safe { var p = q; p.n = x; p }",
        "total fn u(xs: Array[Int]) -> Array[Safe] { xs.map(Tested) }",
        // The field is known not to be zero.
        "total fn u() -> One { Only(5) }",
        "total fn u(x: Int) -> One { if x != 0 { Only(x) } else { Only { n: 1 } } }",
        "total fn u(x: Int) -> Q\n  requires x > 3\n{ Mk { m: 0, n: x } }",
        "total fn u(q: One, x: Int) -> One { var p = q; if x != 0 { p.n = x }; p }",
        "fn some(x: Int) -> One { if x == 0 { Only(1) } else { Only(x) } }\ntotal fn u(x: Int) -> One { some(x) }",
        "total fn u(xs: Array[Int]) -> Array[One] { xs.map(fn(x) { if x != 0 { Only(x) } else { Only(1) } }) }",
    ] {
        ok(&format!("{DIVIDES}{body}\n"));
    }
    ok("fn need(n: Int) -> Bool\n  requires n > 0\n{ true }\nstruct A { n: Int }\n  invariant n > 0 and need(n)\ntotal fn u(x: Int) -> A { A { n: x } }\n");
    // A `spec` clause is no part of a `total fn`'s promise, as in a signature.
    ok(&format!("{}total fn u(x: Int) -> One {{ Only(x) }}\n", DIVIDES.replace("  invariant", "  spec invariant")));
}

#[test]
fn a_total_fn_may_not_list_an_index_set_whose_invariant_may_trap() {
    let t = "type S = A | B derive(Ix)\n  invariant 10 % low(1) == 0\nfn low(n: Int) -> Int { n }\ntotal fn ones(k: Int) -> Tensor[Float, s] where Ix[s] { [i => 1.0] }\ntotal fn same(t: Tensor[Float, s]) -> Tensor[Float, s] { t }\n";
    for (body, points_at) in [
        ("total fn u() -> S { A }", "A"),
        ("total fn u(x: Float) -> Tensor[Float, S] { [i => x] }", "[i => x]"),
        ("total fn u(x: Float) -> Tensor[Float, (S, Fin[2])] { [i, j => x] }", "[i, j => x]"),
        ("total fn u(k: Int) -> Option[S] { ix::from_int(k) }", "ix::from_int(k)"),
        ("total fn u(k: Int) -> Tensor[Float, S] { ones(k) }", "ones(k)"),
        ("total fn u(ks: Array[Int]) -> Array[Option[S]] { ks.map(ix::from_int) }", "ix::from_int"),
        ("total fn u(ks: Array[Int]) -> Array[Tensor[Float, S]] { ks.map(ones) }", "ones"),
    ] {
        let src = format!("{t}{body}\n");
        assert_eq!(at(&src, &rejects(&src, "E_TOTAL_OBLIGATION")), points_at, "{src}");
    }
    ok(&format!("{t}total fn u(t: Tensor[Float, S]) -> Tensor[Float, S] {{ same(t) }}\ntotal fn v(k: Int) -> Tensor[Float, Fin[2]] {{ ones(k) }}\n"));
}

#[test]
fn a_condition_that_makes_a_value_is_not_proved() {
    // What it makes breaks a clause that the prover can't decide.
    let t = "fn low() -> Int { floor_div(1, 1) }\ntype W = Wrap(Int)\n  invariant low() > 1\nstruct Pos { n: Int }\n  invariant n > 0\nfn id(x: Int) -> Int { x }\n";
    for (makes, clause, points_at) in [
        ("let w = Wrap(x); true", "`W` failed: invariant low() > 1", "Wrap(x)"),
        ("let w = x |> Wrap; true", "`W` failed: invariant low() > 1", "x |> Wrap"),
        ("let p = Pos { n: x }; true", POS_FAILS, "Pos { n: x }"),
        ("var p = q; p.n = x; true", POS_FAILS, "p.n = x"),
    ] {
        let src = format!("{t}fn f(x: Int, q: Pos) -> Int\n  ensures {{ {makes} }}\n{{ x }}\n{}", main_of("println(show(f(id(0), Pos { n: 1 })))"));
        stops(&src, "", clause, points_at);
        let d = TempDir::new("verify-proved");
        d.write("p.ker", &src);
        stopped("the evaluator", &ker(&d.0, &["run", "--eval", "--contracts=verify-proved", "p.ker"]), &src, "", clause, points_at);
    }
}

// ---------------------------------------------------------------------------
// The values `ker test` generates

/// `ker test` of `src`: its exit code and its report.
fn tested(src: &str, args: &[&str]) -> (i32, String) {
    let t = TempDir::new("props");
    t.write("t.ker", src);
    let o = ker(&t.0, &[&["test", "--no-cache"][..], args, &["t.ker"]].concat());
    (code(&o), format!("{}{}", stdout(&o), stderr(&o)))
}

#[test]
fn a_property_gets_values_that_keep_their_invariants() {
    let src = "\
struct Pos { n: Int }
  invariant n > 0
struct Three { a: Int, b: Int, c: Int }
  invariant a > 0 and b > 0
  invariant c > a
struct Bag[a] { xs: Array[a], cap: Int }
  invariant len(xs) <= cap
struct Tree { kids: Array[Tree], n: Int }
  invariant n > 0
struct Part { n: Int }
  invariant 10 % n == 0
type Shape = Dot | Line(Pos) | Box { w: Pos, h: Pos }
fn holds(t: Tree) -> Bool { t.n > 0 and len(t.kids) >= 0 }
test \"one\" (p: Pos) { p.n > 0 }
test \"inside\" (ps: Array[(Pos, Bool)], o: Option[Pos]) {
  let kept = match o { Some(p) => p.n > 0, None => true }
  kept and ps.map(fn(q) { q.0.n > 0 }).fold(true, fn(a, b) { a and b })
}
test \"three\" (t: Three) { t.a > 0 and t.b > 0 and t.c > t.a }
test \"generic\" (b: Bag[Pos], c: Bag[Int]) { len(b.xs) <= b.cap and len(c.xs) <= c.cap and b.xs.map(fn(p) { p.n > 0 }).fold(true, fn(a, b) { a and b }) }
test \"nested\" (t: Tree) { holds(t) and t.kids.map(holds).fold(true, fn(a, b) { a and b }) }
test \"may trap\" (p: Part) { 10 % p.n == 0 }
test \"sum\" (s: Shape) { match s { Dot => true, Line(p) => p.n > 0, Box { w, h } => w.n > 0 and h.n > 0 } }
";
    let (code, out) = tested(src, &[]);
    assert!(code == 0 && out.contains("7 passed, 0 failed"), "{out}");
}

#[test]
fn a_property_gets_values_that_few_fields_make() {
    let src = "\
struct Counted { xs: Array[Int], n: Int }
  invariant len(xs) == n
struct Four { a: Int, b: Int, c: Int, d: Int }
  invariant a > 0 and b > 0 and c > 0 and d > 0
struct Rising { a: Int, b: Int, c: Int }
  invariant a > 0 and b > 0 and c > a
test \"counted\" (x: Counted) { len(x.xs) == x.n }
test \"four\" (x: Four) { x.a > 0 and x.b > 0 and x.c > 0 and x.d > 0 }
test \"rising\" (x: Rising) { x.a > 0 and x.b > 0 and x.c > x.a }
";
    for seed in ["1", "7", "42"] {
        let (code, out) = tested(src, &["--seed", seed]);
        assert!(code == 0 && out.contains("3 passed, 0 failed"), "seed {seed}:\n{out}");
    }
}

#[test]
fn a_counterexample_keeps_the_invariants_of_its_types() {
    let t = "struct Pos { n: Int }\n  invariant n > 0\ntype S = Zero | One(Pos) | Two { a: Int, p: Pos }\n";
    for (prop, shrunk) in [
        ("(p: Pos) { p.n < 5 }", "p = Pos { n: 5 }"),
        ("(p: Pos) { false }", "p = Pos { n: 1 }"),
        ("(s: S) { match s { Zero => true, _ => false } }", "s = One(Pos { n: 1 })"),
        ("(ps: Array[Pos]) { len(ps) < 1 }", "ps = [Pos { n: 1 }]"),
    ] {
        let (code, out) = tested(&format!("{t}test \"t\" {prop}\n"), &[]);
        let last = out.lines().find_map(|l| l.trim().strip_prefix("shrunk (")).and_then(|l| l.split_once("): ")).map(|x| x.1);
        // A sample may be the smallest one already.
        let last = last.or_else(|| out.lines().find_map(|l| l.trim().strip_prefix("counterexample:")).map(str::trim));
        assert!(code == 1 && last == Some(shrunk), "{prop}: expected {shrunk}:\n{out}");
    }
}

/// Three types, each of which counts the values of the one before.
const BOOK: &str = "struct Row { n: Int, cells: Array[Int] }\n  invariant len(cells) == n\nstruct Table { rows: Array[Row], h: Int }\n  invariant len(rows) == h\nstruct Book { tables: Array[Table], k: Int }\n  invariant len(tables) == k";

#[test]
fn a_property_gets_values_whose_parts_keep_invariants_too() {
    let all = "total fn all(xs: Array[Bool]) -> Bool { xs.fold(true, fn(a, b) { a and b }) }\n";
    let book = format!("{BOOK}\n{all}fn row(r: Row) -> Bool {{ len(r.cells) == r.n }}\nfn table(t: Table) -> Bool {{ len(t.rows) == t.h and all(t.rows.map(row)) }}\ntest \"t\" (b: Book) {{ len(b.tables) == b.k and all(b.tables.map(table)) }}\n");
    let few_kids = format!("struct Rose {{ val: Int, kids: Array[Rose] }}\n  invariant len(kids) <= 3\n{all}total fn kept(r: Rose) -> Bool {{ len(r.kids) <= 3 and all(r.kids.map(fn(k) {{ kept(k) }})) }}\ntest \"t\" (r: Rose) {{ kept(r) }}\n");
    let counts_kids = format!("struct Node {{ n: Int, kids: Array[Node] }}\n  invariant n == len(kids)\n{all}total fn kept(t: Node) -> Bool {{ t.n == len(t.kids) and all(t.kids.map(fn(k) {{ kept(k) }})) }}\ntest \"t\" (t: Node) {{ kept(t) }}\n");
    let keeps_size = "\
type Tree = Leaf | Fork(Cell)
struct Cell { size: Int, l: Tree, r: Tree }
  invariant size == 1 + size_of(l) + size_of(r)
total fn size_of(t: Tree) -> Int { match t { Leaf => 0, Fork(c) => c.size } }
total fn count(t: Tree) -> Int { match t { Leaf => 0, Fork(Cell { l, r, .. }) => 1 + count(l) + count(r) } }
total fn kept(t: Tree) -> Bool { match t { Leaf => true, Fork(Cell { size, l, r }) => size == 1 + count(l) + count(r) and kept(l) and kept(r) } }
test \"t\" (t: Tree) { kept(t) }
";
    let sorted = "\
struct Link { v: Int, next: Option[Link] }
  invariant match next { None => true, Some(Link { v: w, .. }) => v <= w }
total fn kept(l: Link) -> Bool { match l { Link { next: None, .. } => true, Link { v, next: Some(m) } => v <= m.v and kept(m) } }
test \"t\" (l: Link) { kept(l) }
";
    // Few fields make a `Mat`, and a `Net` holds as many as it says.
    let net = "\
struct Mat { rows: Int, cols: Int, data: Array[Float] }
  invariant rows > 0 and cols > 0 and len(data) == rows * cols
struct Net { layers: Array[Mat], n: Int }
  invariant n > 0 and len(layers) == n
test \"t\" (n: Net) { n.n > 0 and len(n.layers) == n.n and n.layers.map(fn(m) { len(m.data) == m.rows * m.cols }).fold(true, fn(a, b) { a and b }) }
";
    // Small fields never make a `Long`, and thirty take too many tries.
    let long = "\
struct Long { n: Int, xs: Array[Int] }
  invariant n >= 12 and len(xs) == n
total fn kept(l: Long) -> Bool { l.n >= 12 and len(l.xs) == l.n }
test \"t\" (a: Long, b: Long, ls: Array[Long]) { kept(a) and kept(b) and ls.map(kept).fold(true, fn(x, y) { x and y }) }
";
    // Trees that took many tries leave some for the ones around them.
    let search = "\
type Tree = Leaf | Fork(Cell)
struct Cell { l: Tree, key: Int, r: Tree, h: Int }
  invariant h == 1 + larger(height(l), height(r)) and height(l) - height(r) <= 1 and height(r) - height(l) <= 1
  spec invariant below(l, key) and above(r, key)
total fn larger(a: Int, b: Int) -> Int { if a > b { a } else { b } }
total fn height(t: Tree) -> Int { match t { Leaf => 0, Fork(c) => c.h } }
total fn below(t: Tree, k: Int) -> Bool { match t { Leaf => true, Fork(Cell { l, key, r, .. }) => key < k and below(l, k) and below(r, k) } }
total fn above(t: Tree, k: Int) -> Bool { match t { Leaf => true, Fork(Cell { l, key, r, .. }) => key > k and above(l, k) and above(r, k) } }
total fn deep(t: Tree) -> Int { match t { Leaf => 0, Fork(Cell { l, r, .. }) => 1 + larger(deep(l), deep(r)) } }
total fn kept(t: Tree) -> Bool { match t { Leaf => true, Fork(Cell { l, key, r, h }) => h == deep(t) and below(l, key) and above(r, key) and kept(l) and kept(r) } }
struct Three { a: Tree, b: Tree, c: Tree }
test \"t\" (t: Three) { kept(t.a) and kept(t.b) and kept(t.c) }
";
    for src in [&book, &few_kids, &counts_kids, keeps_size, sorted, net, long, search] {
        for seed in ["1", "42"] {
            let (code, out) = tested(src, &["--seed", seed]);
            assert!(code == 0 && out.contains("1 passed, 0 failed"), "seed {seed}:\n{src}\n{out}");
        }
    }
}

#[test]
fn a_property_that_fails_shows_a_value_whose_parts_keep_invariants_too() {
    let (code, out) = tested(&format!("{BOOK}\ntest \"t\" (b: Book) {{ b.k < 1 or b.tables[0].h != 1 }}\n"), &["--seed", "1"]);
    assert!(code == 1 && out.contains("returned false") && out.contains("Table { rows: [Row { n: "), "{out}");
}

#[test]
fn a_property_of_a_type_whose_nested_values_are_rare_gives_up() {
    // No `k` is found that keeps the last clause, however often the tables
    // that keep theirs are generated again.
    let src = format!("total fn odd(k: Int) -> Bool {{ k * 7919 % 1000003 == 5 and k % 1009 == 7 }}\n{BOOK} and odd(k)\ntest \"t\" (b: Book) {{ b.k > 0 }}\n");
    for seed in ["1", "42"] {
        let (code, out) = tested(&src, &["--seed", seed]);
        assert!(code == 1 && out.contains("gave up generating a value of `Book`: after 1000 tries, the `invariant` of `") && out.contains("E_PROP_GEN"), "seed {seed}:\n{out}");
    }
}

#[test]
fn a_property_does_not_pass_without_the_values_that_are_rare() {
    // Each property is false, and holds for the inputs that have no `Rare`.
    let rare = "struct Rare { n: Int }\n  invariant n * 7919 % 1000003 == 5 and n % 1009 == 7\nstruct Held { rs: Array[Rare], k: Int }\n";
    for (ty, none) in [("Array[Rare]", "len(x) == 0"), ("Option[Rare]", "x == None"), ("Held", "len(x.rs) == 0"), ("Dict[Int, Rare]", "len(x) == 0")] {
        let src = format!("{rare}test \"none\" (x: {ty}) {{ {none} }}\n");
        for seed in ["1", "42"] {
            let (code, out) = tested(&src, &["--seed", seed]);
            let gave_up = format!("gave up generating a value of `{ty}`: after 1000 tries, the `invariant` of `Rare` is still broken");
            assert!(code == 1 && out.contains(&gave_up) && out.contains("E_PROP_GEN"), "seed {seed}:\n{src}\n{out}");
        }
    }
}

#[test]
fn a_property_of_a_type_whose_values_are_rare_gives_up() {
    let rare = "struct Rare { n: Int, m: Int }\n  invariant n == m * 1000 + 7\ntest \"rare\" (p: Rare) { p.n != 1 }\n";
    let (code, out) = tested(rare, &[]);
    assert!(code == 1 && out.contains("gave up generating a value of `Rare`: after 1000 tries, the `invariant` of `Rare` is still broken") && out.contains("E_PROP_GEN"), "{out}");
    let never = "let limit: Int = 0\ntype T = A | B(Int)\n  invariant limit > 0\ntest \"never\" (t: T) { true }\n";
    let (code, out) = tested(never, &[]);
    assert!(code == 1 && out.contains("gave up generating a value of `T`: the `invariant` of `T` never holds"), "{out}");
}

#[test]
fn a_property_gets_values_that_break_a_spec_invariant_in_a_release_build_only() {
    let src = "struct Pos { n: Int }\n  spec invariant n > 0\ntest \"kept\" (p: Pos) { p.n > 0 }\n";
    let (code, out) = tested(src, &[]);
    assert_eq!(code, 0, "{out}");
    let (code, out) = tested(src, &["--release"]);
    assert!(code == 1 && out.contains("p = Pos { n: 0 }"), "{out}");
}

#[test]
fn a_property_of_a_type_that_grows_as_it_nests() {
    let grows = |held: &str| {
        format!("struct Pos {{ n: Int }}\n  invariant n > 0\nstruct Box[a] {{ xs: Array[a], n: Int }}\n  invariant n > 0\ntype Tg[a] = W(a) | O({held}) | D(Tg[Array[a]])\ntest \"held\" (x: Tg[Int]) {{ match x {{ O(p) => p.n > 0, _ => true }} }}\n")
    };
    let (code, out) = tested(&grows("Pos"), &[]);
    assert_eq!(code, 0, "{out}");
    ok(&grows("{ n: Int }"));
    let src = grows("Box[a]");
    let d = rejects(&src, "E_PROP_GEN");
    assert!(d.message.contains("it holds a `Box`, which has an `invariant`"), "{}", d.message);
    // One whose arguments are known is no obstacle.
    let (code, out) = tested(&grows("Box[Bool]"), &[]);
    assert_eq!(code, 0, "{out}");
}

// ---------------------------------------------------------------------------
// Across packages

#[test]
fn a_package_checks_the_invariants_of_the_types_it_imports() {
    let t = TempDir::new("packages");
    let manifest = |name: &str, deps: &str| format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\n{deps}");
    let lib = "total fn fits(n: Int) -> Bool { n > 0 }\npub struct Pos { n: Int }\n  invariant fits(n)\npub fn mk(n: Int) -> Pos { Pos { n } }\n";
    t.write("dep/ker.toml", &manifest("dep", ""));
    t.write("dep/src/lib.ker", lib);
    t.write("app/ker.toml", &manifest("app", "dep = { path = \"../dep\" }\n"));
    let app = |make: &str| {
        // `app` has a type of the same name, with a clause of its own.
        t.write(
            "app/src/main.ker",
            &format!("use dep\nstruct Pos {{ n: Int }}\n  invariant n > 1\nfn id(x: Int) -> Int {{ x }}\nfn main() ! Console {{ println(show(Pos {{ n: id(2) }}.n)); println(show({make}.n)) }}\ntest \"made\" {{ let n = {make}.n; assert(n == 1) }}\n"),
        );
    };
    let built = |release: bool| {
        let o = ker(&t.0, &[&["build", "-o", "bin"][..], if release { &["--release"] } else { &[] }, &["app"]].concat());
        assert_eq!(code(&o), 0, "{}{}", stdout(&o), stderr(&o));
        run_in(&t.0, &t.0.join("bin"), &[])
    };
    let test = || ker(&t.0, &["test", "app"]);
    for make in ["dep::Pos { n: id(1) }", "dep::mk(id(1))"] {
        t.write("dep/src/lib.ker", lib);
        app(make);
        for o in [ker(&t.0, &["run", "app"]), built(false), built(true)] {
            assert_eq!((code(&o), stdout(&o).as_str()), (0, "2\n1\n"), "{make}: {}", stderr(&o));
        }
        assert_eq!(code(&test()), 0, "{make}");
        // A private helper of `dep` changes what `app` may make.
        t.write("dep/src/lib.ker", &lib.replace("n > 0", "n > 5"));
        for o in [ker(&t.0, &["run", "app"]), built(false), built(true)] {
            assert!(code(&o) == 3 && stdout(&o) == "2\n" && stderr(&o).contains("`Pos` failed: invariant fits(n)"), "{make}: {}{}", stdout(&o), stderr(&o));
        }
        assert_eq!(code(&test()), 1, "{make}: the passing test ran with the old helper");
    }
}
