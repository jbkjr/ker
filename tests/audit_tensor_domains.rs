use ker::driver::check_str;
use ker::lower::lower_program;

fn rejects(src: &str, code: &str, name: &str) {
    let c = check_str("tensor.ker", src);
    assert!(
        c.diagnostics.iter().any(|d| d.code == code && d.message.contains(name)),
        "{src}\n{}",
        c.render()
    );
}

#[test]
fn total_rearrangements_need_a_proof_for_each_axis_and_the_result() {
    for (op, expr) in [
        ("permute", "tensor::permute(x, axes)"),
        ("permute", "axes |> tensor::permute(x, _)"),
        ("permute", "x |> tensor::permute([0, 0])"),
        ("permute", "tensor::permute(x, [1, 0])"),
        ("permute", "tensor::permute(x, [-1, 0])"),
        ("permute", "tensor::permute(x, [0])"),
        ("permute", "var p = [0,1]\n p = [1,0]\n tensor::permute(x, p)"),
        ("slice", "tensor::slice(x, [i, 0], [2, 3])"),
        ("slice", "x |> tensor::slice([0, 1], [2, 3])"),
        ("slice", "[0, -1] |> tensor::slice(x, _, [2, 3])"),
        ("slice", "tensor::slice(x, [0, 0], [2, 2])"),
        ("slice", "tensor::slice(x, [0], [2, 3])"),
        ("slice", "tensor::slice(x, [0, 0], [2, -3])"),
    ] {
        let src = format!(
            "total fn f(x: Tensor[Int, (Fin[2], Fin[3])], axes: Array[Int], i: Int) -> Tensor[Int, (Fin[2], Fin[3])] {{ {expr} }}"
        );
        rejects(&src, "E_TOTAL_OBLIGATION", op);
    }
    rejects("total fn f(x: Tensor[Int, Fin[2]]) { tensor::permute(x, [0]) }", "E_TOTAL_OBLIGATION", "permute");
}

#[test]
fn total_wire_decode_checks_size_and_bool_contents() {
    for src in [
        "total fn f(b: Bytes) -> Tensor[Float, Fin[2]] { b |> tensor::from_bytes }",
        "total fn f() -> Tensor[F16, Fin[2]] { tensor::from_bytes(bytes::from_string(\"ab\")) }",
        "total fn f() -> Tensor[Bool, Fin[2]] { tensor::from_bytes(bytes::from_string(\"ab\")) }",
        "total fn f(b: Bytes) -> Tensor[Bool, Fin[2]] requires len(b) == 2 { tensor::from_bytes(b) }",
        "total fn f(t: Tensor[I32, Fin[1]]) -> Tensor[Bool, Fin[4]] { tensor::from_bytes(tensor::to_bytes(t)) }",
    ] {
        rejects(src, "E_TOTAL_OBLIGATION", "from_bytes");
    }
}

#[test]
fn total_domains_apply_to_indirect_uses_and_partial_helpers() {
    for (op, args) in [
        ("permute", "x, axes"),
        ("slice", "x, axes, [2]"),
        ("from_bytes", "b"),
    ] {
        let params = "x: Tensor[Int, Fin[2]], axes: Array[Int], b: Bytes";
        let sig = format!("({params}) -> Tensor[Int, Fin[2]]");
        let indirect = format!("total fn f{sig} {{ let g = tensor::{op}\n g({args}) }}");
        rejects(&indirect, "E_TOTAL_OBLIGATION", "used as a value");
        let helper = format!("fn g{sig} {{ tensor::{op}({args}) }}\ntotal fn f{sig} {{ g(x, axes, b) }}");
        rejects(&helper, "E_TOTAL_OBLIGATION", "g");
    }
}

#[test]
fn proven_tensor_domains_still_check() {
    let src = r#"
total fn rearrange(x: Tensor[Int, (Fin[2], Fin[3])]) -> Tensor[Int, (Fin[2], Fin[1])] {
  let axes = [1, 0]
  let y: Tensor[Int, (Fin[3], Fin[2])] = axes |> tensor::permute(x, _)
  let starts = [1, 1]
  y |> tensor::slice(starts, [2, 1])
}
total fn empty(x: Tensor[Int, Fin[2]]) -> Tensor[Int, Fin[0]] { tensor::slice(x, [2], [0]) }
fn helper(x: Tensor[Int, Fin[2]]) -> Tensor[Int, Fin[2]] {
  let axes = [0]
  tensor::permute(x, axes)
}
total fn via_helper(x: Tensor[Int, Fin[2]]) -> Tensor[Int, Fin[2]] { helper(x) }
total fn decode(b: Bytes) -> Tensor[F32, Fin[2]] requires len(b) == 8 { tensor::from_bytes(b) }
total fn literal() -> Tensor[F16, Fin[1]] { tensor::from_bytes(bytes::from_string("é")) }
total fn bits(t: Tensor[Bool, Fin[2]]) -> Tensor[Bool, Fin[2]] { tensor::from_bytes(tensor::to_bytes(t)) }
fn partial(x: Tensor[Int, Fin[2]], i: Int) -> Tensor[Int, Fin[2]] { tensor::slice(x, [i], [2]) }
"#;
    let c = check_str("valid.ker", src);
    assert!(c.ok(), "{}", c.render());
}

#[test]
fn float_only_builtins_check_concrete_operands_and_specializations() {
    for op in ["exp", "log", "sqrt", "tanh", "softmax", "layernorm"] {
        let args = if op == "layernorm" { "x, x, x, eps" } else { "x" };
        let function = |t: &str| format!(
            "fn f(x: Tensor[{t}, Fin[2]], eps: {t}) -> Tensor[{t}, Fin[2]] {{ tensor::{op}({args}) }}"
        );
        rejects(&function("Int"), "E_TENSOR_DTYPE", op);
        let src = format!("{}\nfn main() ! Console {{ println(show(f(tensor::ones(), true))) }}", function("t"));
        rejects(&src, "E_TENSOR_DTYPE", op);
    }
    rejects("fn f(x: Tensor[I32, Fin[2]]) -> Tensor[I32, Fin[2]] { x |> tensor::log }", "E_TENSOR_DTYPE", "log");
    rejects("fn f(x: Tensor[Bool, Fin[2]]) -> Tensor[Bool, Fin[2]] { let g = tensor::tanh\n g(x) }", "E_TENSOR_DTYPE", "tanh");
}

#[test]
fn all_supported_float_specializations_lower() {
    let src = r#"
fn mean(x: Tensor[t, s], tag: a) -> (Option[t], a) { (tensor::mean_opt(x), tag) }
fn f(x: Tensor[t, s]) -> Tensor[t, s] { x |> tensor::exp |> tensor::log |> tensor::sqrt |> tensor::tanh |> tensor::softmax }
fn main() ! Console {
  let x: Tensor[Float, Fin[2]] = f(tensor::ones())
  let y: Tensor[F32, Fin[2]] = f(tensor::ones())
  let z: Tensor[F16, Fin[2]] = f(tensor::ones())
  let w: Tensor[BF16, Fin[2]] = f(tensor::ones())
  println(show((mean(x, 1), mean(y, true), mean(z, "ok"), mean(w, 0))))
}
"#;
    let c = check_str("floats.ker", src);
    assert!(c.ok(), "{}", c.render());
    lower_program(&c).unwrap();
}

#[test]
fn float_constraints_follow_generic_values_and_wrappers() {
    for elem in ["Int", "I32", "Bool"] {
        for body in ["tensor::mean_opt(x)", "let m = tensor::mean_opt\n m(x)"] {
            rejects(&format!("fn bad(x: Tensor[{elem}, Fin[2]]) -> Option[{elem}] {{ {body} }}"), "E_TENSOR_DTYPE", "mean_opt");
        }
        let src = format!(r#"
fn bad(x: Tensor[{elem}, Fin[2]]) -> Option[{elem}] {{
  let g = wrap
  g(x)
}}
fn wrap(x: Tensor[t, s]) -> Option[t] {{ x |> helper }}
fn helper(x) {{ tensor::mean_opt(x) }}
"#);
        rejects(&src, "E_TENSOR_DTYPE", "mean_opt");
    }
    rejects("fn bad(x: Tensor[Int, Fin[2]]) { fn local(y) { tensor::exp(y) }\n local(x) }", "E_TENSOR_DTYPE", "exp");
    rejects("fn bad(x: Tensor[Int, (Fin[2], Fin[3])]) { tensor::row_max_detached(x) }", "E_TENSOR_DTYPE", "row_max_detached");
    rejects(r#"
fn use_fn(f: (Tensor[Int, Fin[2]]) -> Tensor[Int, Fin[2]], x: Tensor[Int, Fin[2]]) { f(x) }
fn generic(x: Tensor[t, s]) -> Tensor[t, s] { tensor::log(x) }
fn bad(x: Tensor[Int, Fin[2]]) { use_fn(generic, x) }
"#, "E_TENSOR_DTYPE", "log");
}

#[test]
fn partial_slices_reject_only_static_contradictions() {
    for expr in [
        "tensor::slice(x, [1], [2])",
        "x |> tensor::slice([1], [2])",
        "[1] |> tensor::slice(x, _, [2])",
        "let starts = [1]\n let copied = starts\n tensor::slice(x, copied, [2])",
        "let f = tensor::slice\n f(x, [1], [2])",
        "let y = tensor::slice(x, [0], [1])\n y",
        "tensor::slice(x, [i], [-1])",
        "tensor::slice(x, [i, 0], [2])",
        "tensor::slice(x, [1], lens)",
    ] {
        let src = format!("fn f(x: Tensor[Int, Fin[2]], i: Int, lens: Array[Int]) -> Tensor[Int, Fin[2]] {{ {expr} }}");
        rejects(&src, "E_TYPE_MISMATCH", "tensor::slice");
    }
    let src = r#"
fn dynamic(x: Tensor[Int, Fin[2]], i: Int) -> Tensor[Int, Fin[2]] {
  var starts = [1]
  starts = [i]
  tensor::slice(x, starts, [2])
}
fn generic(x: Tensor[t, s]) -> Tensor[t, (Fin[2], Fin[1])] {
  tensor::slice(x, [0, 1], [2, 1])
}
fn end(x: Tensor[Int, Fin[2]]) -> Tensor[Int, Fin[0]] { tensor::slice(x, [2], [0]) }
"#;
    let c = check_str("dynamic.ker", src);
    assert!(c.ok(), "{}", c.render());
}
