//! Formatting must preserve the parsed program even where whitespace is significant.

use ker::eval::{self, CaptureHost};
use ker::{driver, fmt, hash, lower};

fn formatted(src: &str) -> String {
    let out = fmt::format_source(src).unwrap();
    assert_eq!(fmt::format_source(&out).unwrap(), out, "second pass changed the output");
    out
}

fn round_trip(src: &str, stdout: Option<&str>) {
    let check = |text: &str| {
        let c = driver::check_str("snippet.ker", text);
        assert!(c.ok(), "{}\n{text}", c.render());
        if let Some(want) = stdout {
            let program = lower::lower_program(&c).unwrap();
            let mut host = CaptureHost::new();
            eval::run_main_with(&program, &mut host).unwrap();
            assert_eq!(host.stdout, want, "{text}");
        }
        hash::module_hash(&c.resolved, c.resolved.entry_module(), &hash::digest_program(&c.resolved))
    };
    let out = formatted(src);
    assert_eq!(check(src), check(&out), "semantic hash changed:\n{out}");
}

#[test]
fn attribute_after_constant_is_not_matrix_multiplication() {
    round_trip(
        r#"alias M = Tensor[Float, (Fin[1], Fin[1])]
let kernel: M = tensor::full(3.0)
let x: M = tensor::full(2.0); // keep this boundary
@kernel total fn f(a: M) -> M = a
fn main() ! Console { println(show(x)) }"#,
        Some("tensor([[2.0]])\n"),
    );
}

#[test]
fn singleton_tuples_survive_projection_and_indexing() {
    round_trip(
        r#"fn main() ! Console {
  let x = (42,)
  var d = [(1,): 2]
  d[(1,)] = x.0
  println(show(x))
  println(show(d[(1,)]))
}"#,
        Some("(42,)\n42\n"),
    );
}

#[test]
fn singleton_tuple_types_are_distinct_from_grouping_and_unary_parameters() {
    let src = r#"alias Solo[a] = (a,)
fn unary(x: (Int)) -> Int = x + 1
fn take(x: (Int,)) -> Int = x.0
fn apply(f: (Int,) -> Int, g: ((Int,)) -> Int, x: Solo[Int]) -> (Int,) {
    let (n,) = x
    let y: (Int,) = (f(n),)
    (g(y),)
}
fn main() ! Console {
    let x = apply(unary, take, ((41,): (Int,)))
    println(show((x, x.0, ((x,),).0.0.0)))
}"#;
    round_trip(src, Some("((42,), 42, 42)\n"));
    assert!(formatted(src).contains("f: (Int) -> Int, g: ((Int,)) -> Int"));
    let bad = driver::check_str("bad.ker", "fn wrong(x: (Int,)) -> Int = x");
    assert!(bad.errors().any(|d| d.actual.as_deref() == Some("(Int,)")), "{}", bad.render());
    let bad = driver::check_str("bad.ker", "fn wrong(x: (Int,)) -> Int = x.1");
    assert!(bad.errors().any(|d| d.code == "E_TUPLE_INDEX"), "{}", bad.render());
}

#[test]
fn row_and_empty_record_aliases_stay_distinct() {
    round_trip(
        r#"alias Output = {Stdout}
alias Empty = ({})
fn id(x: Empty) -> Empty { x }
fn main() ! Output { println("ok") }"#,
        Some("ok\n"),
    );
    assert_eq!(formatted("alias R[e] = {| e}\nalias T[r] = ({| r})"), "alias R[e] = {| e}\n\nalias T[r] = ({| r})\n");
}

#[test]
fn constructor_does_not_consume_the_function_body() {
    round_trip(
        "fn f(x: Option[Int]) -> Bool requires true and x != None = true\n\
         fn g() -> Option[Int] ensures result == None = None",
        None,
    );
}

#[test]
fn block_arm_cannot_call_or_subtract_the_next_pattern() {
    round_trip(
        r#"fn f(t: (Int, Int)) -> Int { match t { (0, _) => { 1 }, (_, x) => x } }
fn g(x: Int) -> Int { match x { 1 => { 3 }, -1 as n => n, _ => 1 } }
fn h(x: ()) -> Int { match x { _ if false => { 3 }, () => 7 } }
fn main() ! Console { println(show((f((1, 2)), g(-1), h(())))) }"#,
        Some("(2, -1, 7)\n"),
    );
}

#[test]
fn interpolation_keeps_block_separators_on_one_line() {
    round_trip(
        r#"fn main() ! Console { println("x={match 2 { 2 => { let x = 1; x + 1 }, _ => 1 }:04d} { { let x = 1; x }}") }"#,
        Some("x=0002 1\n"),
    );
}

#[test]
fn minimum_integer_receiver_keeps_parentheses() {
    round_trip("fn main() ! Console { println((-9223372036854775808).show()) }", Some("-9223372036854775808\n"));
}

#[test]
fn empty_named_variant_keeps_metadata() {
    round_trip("type Event = @tag(7) Idle {} | @tag(9) Busy { n: Int }", None);
}

#[test]
fn final_statement_does_not_become_a_tail_expression() {
    round_trip("fn main() ! Console { println(\"ok\"); // no tail\n}", Some("ok\n"));
    let src = "fn f() { 1; }";
    for text in [src, &formatted(src)] {
        let c = driver::check_str("snippet.ker", text);
        assert!(c.user_diagnostics().any(|d| d.code == "E_UNUSED_VALUE"), "{text}");
    }
}
