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

#[test]
fn first_class_trapping_tensor_builtins_and_rank0_softmax_and_fin0_conv2d() {
    // First-class trapping tensor builtins must be rejected in `total fn`.
    for (name, src) in [
        ("div", "total fn f(a: Tensor[Int, Fin[2]], b: Tensor[Int, Fin[2]]) -> Tensor[Int, Fin[2]] { let g = tensor::div; g(a, b) }"),
        ("reshape", "total fn f(x: Tensor[Float, Fin[4]]) -> Tensor[Float, (Fin[2], Fin[2])] { let g = tensor::reshape; g(x) }"),
        ("broadcast", "total fn f(x: Tensor[Float, Fin[2]]) -> Tensor[Float, (Fin[2], Fin[2])] { let g = tensor::broadcast; g(x) }"),
        ("concatenate", "total fn f(a: Tensor[Float, Fin[2]], b: Tensor[Float, Fin[2]]) -> Tensor[Float, Fin[4]] { let g = tensor::concatenate; g(a, b) }"),
        ("layernorm", "total fn f(x: Tensor[Float, Fin[2]], g: Tensor[Float, Fin[2]], b: Tensor[Float, Fin[2]]) -> Tensor[Float, Fin[2]] { let h = tensor::layernorm; h(x, g, b, 1e-5) }"),
        ("conv2d", "total fn f(x: Tensor[Float, (Fin[1], Fin[1], Fin[3], Fin[3])], w: Tensor[Float, (Fin[1], Fin[1], Fin[2], Fin[2])]) -> Tensor[Float, (Fin[1], Fin[1], Fin[2], Fin[2])] { let h = tensor::conv2d; h(x, w) }"),
        ("softmax", "total fn f(x: Tensor[Float, ()]) -> Tensor[Float, ()] { let g = tensor::softmax; g(x) }"),
    ] {
        rejects(src, "E_TOTAL_OBLIGATION", name);
    }
    // Rank-0 softmax and generic-shape softmax rejected in `total fn`; rank >= 1 stays ok.
    rejects("total fn f(x: Tensor[Float, ()]) -> Tensor[Float, ()] { tensor::softmax(x) }", "E_TOTAL_OBLIGATION", "softmax");
    rejects("total fn f(x: Tensor[Float, s]) -> Tensor[Float, s] { tensor::softmax(x) }", "E_TOTAL_OBLIGATION", "softmax");
    let ok_sm = check_str(
        "sm.ker",
        "total fn ok1(x: Tensor[Float, Fin[3]]) -> Tensor[Float, Fin[3]] { tensor::softmax(x) }\n\
total fn ok2(x: Tensor[Float, (a, b)]) -> Tensor[Float, (a, b)] { tensor::softmax(x) }\n\
total fn ok3(xs: Array[Float]) -> Array[Float] { with x <- tensor::sized(xs); tensor::to_array(tensor::softmax(x)) }\n",
    );
    assert!(ok_sm.ok(), "{}", ok_sm.render());

    // Fin[0] conv2d kernel rejected in `total fn` and rejected statically during lowering.
    rejects(
        "total fn f(x: Tensor[Float, (Fin[1], Fin[1], Fin[2], Fin[2])], w: Tensor[Float, (Fin[1], Fin[1], Fin[0], Fin[2])]) -> Tensor[Float, (Fin[1], Fin[1], Fin[3], Fin[1])] { tensor::conv2d(x, w) }",
        "E_TOTAL_OBLIGATION",
        "conv2d",
    );
    let c_low = check_str(
        "conv0.ker",
        "fn main() { let x: Tensor[Float, (Fin[1], Fin[1], Fin[2], Fin[2])] = tensor::zeros(); let w: Tensor[Float, (Fin[1], Fin[1], Fin[0], Fin[2])] = tensor::zeros(); let _y: Tensor[Float, (Fin[1], Fin[1], Fin[3], Fin[1])] = tensor::conv2d(x, w) }\n",
    );
    assert!(c_low.ok(), "{}", c_low.render());
    let lowered = ker::lower::lower_program(&c_low);
    assert!(lowered.is_err(), "lowering should reject Fin[0] conv2d kernel");
}

#[test]
fn cast_i64_checks_range_after_dtype_rounding() {
    // 9223371800000000000 rounds up to 2^63 in F32 (out of i64 range),
    // whether written as a float literal, int literal, from_array, or full.
    rejects(
        "total fn f() -> Tensor[Int, Fin[1]] { let x: Tensor[F32, Fin[1]] = tensor::from_array([(9223371800000000000.0 : F32)]); tensor::cast_i64(x) }",
        "E_TOTAL_OBLIGATION",
        "cast_i64",
    );
    rejects(
        "total fn f() -> Tensor[Int, Fin[1]] { let x: Tensor[F32, Fin[1]] = tensor::from_array([(9223371800000000000 : F32)]); tensor::cast_i64(x) }",
        "E_TOTAL_OBLIGATION",
        "cast_i64",
    );
    rejects(
        "total fn f() -> Tensor[Int, Fin[1]] { let x: Tensor[F32, Fin[1]] = tensor::full((9223371800000000000.0 : F32)); tensor::cast_i64(x) }",
        "E_TOTAL_OBLIGATION",
        "cast_i64",
    );
    rejects(
        "total fn f() -> Tensor[Int, Fin[1]] { let x: Tensor[F32, Fin[1]] = tensor::full((9223371800000000000 : F32)); tensor::cast_i64(x) }",
        "E_TOTAL_OBLIGATION",
        "cast_i64",
    );
    // Controls: the same value fits in F64; smaller values and -2^63 fit in F32.
    let ok = check_str(
        "cast_ok.ker",
        "total fn f64_ok() -> Tensor[Int, Fin[1]] { let x: Tensor[F64, Fin[1]] = tensor::from_array([9223371800000000000.0]); tensor::cast_i64(x) }\n\
total fn f32_ok() -> Tensor[Int, Fin[2]] { let x: Tensor[F32, Fin[2]] = tensor::from_array([(1000.0 : F32), (-9223372036854775808.0 : F32)]); tensor::cast_i64(x) }\n",
    );
    assert!(ok.ok(), "{}", ok.render());
}

#[test]
fn numeric_tensor_builtins_reject_bool() {
    for (name, src) in [
        ("add", "total fn f(a: Tensor[Bool, Fin[2]], b: Tensor[Bool, Fin[2]]) { tensor::add(a, b) }"),
        ("sub", "total fn f(a: Tensor[Bool, Fin[2]], b: Tensor[Bool, Fin[2]]) { tensor::sub(a, b) }"),
        ("mul", "total fn f(a: Tensor[Bool, Fin[2]], b: Tensor[Bool, Fin[2]]) { tensor::mul(a, b) }"),
        ("div", "total fn f(a: Tensor[Bool, Fin[2]], b: Tensor[Bool, Fin[2]]) { tensor::div(a, b) }"),
        ("scale", "total fn f(a: Tensor[Bool, Fin[2]]) { tensor::scale(true, a) }"),
        ("neg", "total fn f(a: Tensor[Bool, Fin[2]]) { tensor::neg(a) }"),
        ("abs", "total fn f(a: Tensor[Bool, Fin[2]]) { tensor::abs(a) }"),
        ("relu", "total fn f(a: Tensor[Bool, Fin[2]]) { tensor::relu(a) }"),
        ("matmul", "total fn f(a: Tensor[Bool, (Fin[2], Fin[2])], b: Tensor[Bool, (Fin[2], Fin[2])]) { tensor::matmul(a, b) }"),
        ("matmul", "total fn f(a: Tensor[Bool, (Fin[2], Fin[2])], b: Tensor[Bool, (Fin[2], Fin[2])]) { a @ b }"),
        ("bmm", "total fn f(a: Tensor[Bool, (Fin[1], Fin[2], Fin[2])], b: Tensor[Bool, (Fin[1], Fin[2], Fin[2])]) { tensor::bmm(a, b) }"),
        ("dot", "total fn f(a: Tensor[Bool, Fin[2]], b: Tensor[Bool, Fin[2]]) { tensor::dot(a, b) }"),
        ("sum_strict", "total fn f(a: Tensor[Bool, Fin[2]]) { tensor::sum_strict(a) }"),
        ("reduce_sum", "total fn f(a: Tensor[Bool, Fin[2]]) { tensor::reduce_sum(a) }"),
        ("conv2d", "total fn f(a: Tensor[Bool, (Fin[1], Fin[1], Fin[2], Fin[2])], w: Tensor[Bool, (Fin[1], Fin[1], Fin[1], Fin[1])]) -> Tensor[Bool, (Fin[1], Fin[1], Fin[2], Fin[2])] { tensor::conv2d(a, w) }"),
        // Scatter_add, sum(for ...), and reduce_sum(for ...) must also reject Bool tensors.
        ("scatter_add", "total fn f() -> Tensor[Bool, (Fin[2], Fin[2])] {\n  let b: Tensor[Bool, (Fin[2], Fin[2])] = tensor::from_array([true, false, false, true])\n  let i: Tensor[Int, Fin[1]] = tensor::from_array([0])\n  let u: Tensor[Bool, (Fin[1], Fin[2])] = tensor::from_array([true, true])\n  tensor::scatter_add(b, i, u)\n}"),
        ("sum", "total fn f(a: Tensor[Bool, Fin[2]]) -> Bool { sum(for i => a[i]) }"),
        ("sum", "total fn f(a: Tensor[Bool, (Fin[2], Fin[2])]) -> Bool { sum(for i, j => a[i, j]) }"),
        ("reduce_sum", "total fn f(a: Tensor[Bool, Fin[2]]) -> Bool { reduce_sum(for i => a[i]) }"),
        ("reduce_sum", "total fn f(a: Tensor[Bool, (Fin[2], Fin[2])]) -> Bool { reduce_sum(for i, j => a[i, j]) }"),
        // Generic wrapper & first-class value paths.
        ("abs", "fn g(x: Tensor[t, s]) -> Tensor[t, s] { tensor::abs(x) }\nfn bad(a: Tensor[Bool, Fin[2]]) { g(a) }"),
        ("sum_strict", "fn bad(a: Tensor[Bool, Fin[2]]) { let f = tensor::sum_strict; f(a) }"),
        ("scatter_add", "fn bad(b: Tensor[Bool, (Fin[2], Fin[2])], i: Tensor[Int, Fin[1]], u: Tensor[Bool, (Fin[1], Fin[2])]) { let f = tensor::scatter_add; f(b, i, u) }"),
    ] {
        rejects(src, "E_TENSOR_DTYPE", name);
    }
    // Controls: Int and Float tensors remain accepted on numeric builtins; Bool stays accepted on select/lt/gt/max_opt.
    let ok = check_str(
        "num_ok.ker",
        "total fn ok_int(a: Tensor[Int, Fin[2]], b: Tensor[Int, Fin[2]]) -> Int {\n\
  let c = tensor::relu(tensor::abs(tensor::neg(tensor::scale(2, tensor::add(a, b)))));\n\
  tensor::sum_strict(c) + tensor::reduce_sum(c) + tensor::dot(a, b)\n\
}\n\
total fn ok_bool(a: Tensor[Bool, Fin[2]], b: Tensor[Bool, Fin[2]]) -> Tensor[Bool, Fin[2]] {\n\
  let _ = tensor::max_opt(a);\n\
  tensor::select(tensor::lt(a, b), a, b)\n\
}\n",
    );
    assert!(ok.ok(), "{}", ok.render());
}

#[test]
fn non_kernel_total_fn_cannot_call_kernel_with_unproved_gather_or_scatter() {
    let k_gather = "@kernel\ntotal fn k_gather(t: Tensor[Float, (Fin[2], Fin[1])], idx: Tensor[Int, Fin[1]]) -> Tensor[Float, (Fin[1], Fin[1])] {\n  tensor::gather(t, idx)\n}\n";
    let k_scatter = "@kernel\ntotal fn k_scatter(t: Tensor[Float, (Fin[2], Fin[1])], idx: Tensor[Int, Fin[1]], u: Tensor[Float, (Fin[1], Fin[1])]) -> Tensor[Float, (Fin[2], Fin[1])] {\n  tensor::scatter_add(t, idx, u)\n}\n";
    // Direct call from non-kernel total fn.
    rejects(
        &format!("{k_gather}total fn host_total(t: Tensor[Float, (Fin[2], Fin[1])], idx: Tensor[Int, Fin[1]]) -> Tensor[Float, (Fin[1], Fin[1])] {{ k_gather(t, idx) }}\n"),
        "E_TOTAL_OBLIGATION",
        "k_gather",
    );
    rejects(
        &format!("{k_scatter}total fn host_total(t: Tensor[Float, (Fin[2], Fin[1])], idx: Tensor[Int, Fin[1]], u: Tensor[Float, (Fin[1], Fin[1])]) -> Tensor[Float, (Fin[2], Fin[1])] {{ k_scatter(t, idx, u) }}\n"),
        "E_TOTAL_OBLIGATION",
        "k_scatter",
    );
    // Indirect first-class value, top-level let alias, and plain helper wrapper.
    rejects(
        &format!("{k_gather}total fn host_val(t: Tensor[Float, (Fin[2], Fin[1])], idx: Tensor[Int, Fin[1]]) -> Tensor[Float, (Fin[1], Fin[1])] {{ let f = k_gather; f(t, idx) }}\n"),
        "E_TOTAL_OBLIGATION",
        "k_gather",
    );
    rejects(
        &format!("{k_gather}let f_ref = k_gather\ntotal fn host_let(t: Tensor[Float, (Fin[2], Fin[1])], idx: Tensor[Int, Fin[1]]) -> Tensor[Float, (Fin[1], Fin[1])] {{ f_ref(t, idx) }}\n"),
        "E_TOTAL_OBLIGATION",
        "f_ref",
    );
    rejects(
        &format!("{k_gather}fn helper(t: Tensor[Float, (Fin[2], Fin[1])], idx: Tensor[Int, Fin[1]]) -> Tensor[Float, (Fin[1], Fin[1])] {{ k_gather(t, idx) }}\ntotal fn host_wrap(t: Tensor[Float, (Fin[2], Fin[1])], idx: Tensor[Int, Fin[1]]) -> Tensor[Float, (Fin[1], Fin[1])] {{ helper(t, idx) }}\n"),
        "E_TOTAL_OBLIGATION",
        "helper",
    );
    // Controls: @kernel calling @kernel, plain fn calling @kernel, and safe @kernel called from total fn stay accepted.
    let ok = check_str(
        "kern_ok.ker",
        &format!(
            "{k_gather}\
@kernel\ntotal fn k_outer(t: Tensor[Float, (Fin[2], Fin[1])], idx: Tensor[Int, Fin[1]]) -> Tensor[Float, (Fin[1], Fin[1])] {{ k_gather(t, idx) }}\n\
@kernel\ntotal fn k_safe(a: Tensor[Float, Fin[2]], b: Tensor[Float, Fin[2]]) -> Tensor[Float, Fin[2]] {{ a + b }}\n\
total fn host_safe(a: Tensor[Float, Fin[2]], b: Tensor[Float, Fin[2]]) -> Tensor[Float, Fin[2]] {{ k_safe(a, b) }}\n\
@kernel\ntotal fn k_literal(t: Tensor[Float, (Fin[2], Fin[1])]) -> Tensor[Float, (Fin[2], Fin[1])] {{\n  let ids: Tensor[Int, Fin[2]] = tensor::from_array([1, 0])\n  tensor::gather(t, ids)\n}}\n\
total fn host_literal(t: Tensor[Float, (Fin[2], Fin[1])]) -> Tensor[Float, (Fin[2], Fin[1])] {{ k_literal(t) }}\n\
fn host_plain(t: Tensor[Float, (Fin[2], Fin[1])], idx: Tensor[Int, Fin[1]]) -> Tensor[Float, (Fin[1], Fin[1])] {{ k_gather(t, idx) }}\n"
        ),
    );
    assert!(ok.ok(), "{}", ok.render());
}

#[test]
fn tensor_shapes_reject_nested_unit_and_non_axis_components() {
    for src in [
        // 2D gather indices instantiate `(m, d)` to `((Fin[1], Fin[1]), Fin[1])`.
        "total fn boom(t: Tensor[Float, (Fin[1], Fin[1])]) -> Float {\n  let ids: Tensor[Int, (Fin[1], Fin[1])] = tensor::from_array([0])\n  let g = tensor::gather(t, ids)\n  g[(0, 0), 0]\n}\n",
        // Generic wrapper instantiating `(s, Fin[2])` with a tuple.
        "total fn wrap(x: Tensor[Float, s]) -> Tensor[Float, (s, Fin[2])] { tensor::ones() }\nfn main() { let m: Tensor[Float, (Fin[2], Fin[3])] = tensor::zeros(); let _ = wrap(m) }\n",
        // Transitive generic wrapper whose return type does not mention the nested shape.
        "fn wrap(x: Tensor[Float, s]) -> Tensor[Float, (s, Fin[2])] { tensor::ones() }\nfn outer(x: Tensor[Float, s]) -> Int { let _ = wrap(x); 0 }\nfn main() { let m: Tensor[Float, (Fin[2], Fin[3])] = tensor::zeros(); let _ = outer(m) }\n",
        // Rank-0 gather indices instantiate `(m, d)` to `((), Fin[1])`.
        "total fn gather_r0(tbl: Tensor[Float, (Fin[1], Fin[1])]) -> Float {\n  let ids: Tensor[Int, ()] = tensor::full(0)\n  tensor::gather(tbl, ids)[(), 0]\n}\n",
        "total fn gather_r0_mm(tbl: Tensor[Float, (Fin[1], Fin[1])]) -> Array[Int] {\n  let ids: Tensor[Int, ()] = tensor::full(0)\n  tensor::shape(tensor::gather(tbl, ids) @ tbl)\n}\n",
        // Syntactic Unit or non-index-set axis inside a tensor shape.
        "fn bad_unit(x: Tensor[Float, ((), Fin[2])]) -> Int { tensor::len(x) }\n",
        "fn bad_str_tuple(x: Tensor[Float, (String, Fin[2])]) -> Int { tensor::len(x) }\n",
        "fn bad_str(x: Tensor[Float, String]) -> Int { tensor::len(x) }\n",
    ] {
        let c = check_str("bad_shape.ker", src);
        assert!(
            c.diagnostics.iter().any(|d| d.code == "E_NESTED_INDEX_SET"),
            "expected E_NESTED_INDEX_SET for:\n{src}\ngot:\n{}",
            c.render()
        );
    }

    // Controls: rank-0 bare `()`, 1D gather, flat tuples, derive(Ix), and valid generic instantiations stay accepted.
    let ok = check_str(
        "ok_shapes.ker",
        "type Axis = A | B derive(Ix)\n\
total fn r0() -> Float { let x: Tensor[Float, ()] = tensor::full(1.0); x[()] }\n\
fn id_t(x: Tensor[Float, s]) -> Tensor[Float, s] { x }\n\
fn tr_t(x: Tensor[Float, (m, n)]) -> Tensor[Float, (n, m)] { tensor::transpose(x) }\n\
fn ok_all() -> Int {\n\
  let a: Tensor[Float, ()] = id_t(tensor::full(1.0))\n\
  let b: Tensor[Float, (Fin[2], Axis)] = id_t(tensor::ones())\n\
  let c = tr_t(b)\n\
  let tbl: Tensor[Float, (Fin[2], Fin[3])] = tensor::ones()\n\
  let ids: Tensor[Int, Fin[2]] = tensor::from_array([0, 1])\n\
  let g = tensor::gather(tbl, ids)\n\
  tensor::len(a) + tensor::len(c) + tensor::len(g)\n\
}\n",
    );
    assert!(ok.ok(), "{}", ok.render());
}

#[test]
fn undetermined_tensor_shapes_are_rejected_where_the_result_depends_on_them() {
    // Unannotated slice/permute/concatenate in total fn must fail check.
    for (op, src) in [
        (
            "slice",
            "total fn boom() -> Array[Int] {\n  let x: Tensor[Float, Fin[3]] = tensor::ones()\n  tensor::shape(tensor::slice(x, [0], [2]) + tensor::slice(x, [0], [3]))\n}\n",
        ),
        (
            "permute",
            "total fn boom(m: Tensor[Float, (Fin[2], Fin[3])]) -> Array[Int] {\n  tensor::shape(tensor::permute(m, [1, 0]))\n}\n",
        ),
        (
            "concatenate",
            "total fn boom(a: Tensor[Float, Fin[2]], b: Tensor[Float, Fin[3]]) -> Array[Int] {\n  tensor::shape(tensor::concatenate(a, b))\n}\n",
        ),
    ] {
        rejects(src, "E_TOTAL_OBLIGATION", op);
    }

    // In a plain fn too, a constructor that takes its shape from its type needs
    // one, and layernorm needs the axis its gamma and beta scale.
    for src in [
        "fn slice_and_ones() -> Array[Int] {\n  let x: Tensor[Float, Fin[3]] = tensor::ones()\n  tensor::shape(tensor::slice(x, [0], [2]) + tensor::ones())\n}\n",
        "fn wrong_ln(m: Tensor[Float, (Fin[2], Fin[3])]) -> Array[Float] {\n  let p = tensor::permute(m, [1, 0])\n  tensor::to_array(tensor::layernorm(p, p, p, 1.0e-5))\n}\n",
        "fn free_zeros() { let _ = tensor::zeros() }\n",
        "fn free_from_array(xs: Array[Float]) { let _ = tensor::from_array(xs) }\n",
        "fn free_reshape(x: Tensor[Float, Fin[2]]) { let _ = tensor::reshape(x) }\n",
        "fn free_conv(x: Tensor[Float, (Fin[1], Fin[1], Fin[3], Fin[3])], w: Tensor[Float, (Fin[1], Fin[1], Fin[2], Fin[2])]) { let _ = tensor::conv2d(x, w) }\n",
    ] {
        let c = check_str("free_shape.ker", src);
        assert!(
            c.diagnostics.iter().any(|d| d.code == "E_TYPE_MISMATCH"),
            "expected E_TYPE_MISMATCH for:\n{src}\ngot:\n{}",
            c.render()
        );
    }

    // Controls: single unannotated concatenate/slice into shape-agnostic to_array/shape in plain fn,
    // annotated ops in total fn, and polymorphic helpers instantiated at concrete shapes stay ok.
    let ok = check_str(
        "ok_free.ker",
        "fn dyn_concat(xs: Array[Float], ys: Array[Float]) -> Array[Float] {\n\
  with x <- tensor::sized(xs)\n\
  with y <- tensor::sized(ys)\n\
  tensor::to_array(tensor::concatenate(x, y))\n\
}\n\
fn mk_zeros() -> Tensor[Float, s] { tensor::zeros() }\n\
total fn ok_annotated(m: Tensor[Float, (Fin[2], Fin[3])]) -> Array[Float] {\n\
  let p: Tensor[Float, (Fin[3], Fin[2])] = tensor::permute(m, [1, 0])\n\
  let z: Tensor[Float, (Fin[3], Fin[2])] = mk_zeros()\n\
  tensor::to_array(tensor::softmax(p + z))\n\
}\n",
    );
    assert!(ok.ok(), "{}", ok.render());
}

#[test]
fn dot_window_and_layernorm_require_single_axis_rank_shapes() {
    // Tensor::dot requires rank-1 operands in check, total fn, and AD/StableHLO.
    for src in [
        "total fn dot_col(a: Tensor[Float, (Fin[2], Fin[1])]) -> Float { tensor::dot(a, a) }\n",
        "@kernel\ntotal fn k_dot(a: Tensor[F32, (Fin[2], Fin[2])]) -> F32 { tensor::dot(a, a) }\n",
        "fn dot_r0(a: Tensor[Float, ()]) -> Float { tensor::dot(a, a) }\n",
        "fn wrap_dot(a: Tensor[Float, s]) -> Float { tensor::dot(a, a) }\nfn bad(m: Tensor[Float, (Fin[2], Fin[1])]) -> Float { wrap_dot(m) }\n",
    ] {
        let c = check_str("bad_dot.ker", src);
        assert!(
            c.diagnostics.iter().any(|d| d.code == "E_TYPE_MISMATCH"),
            "expected E_TYPE_MISMATCH for:\n{src}\ngot:\n{}",
            c.render()
        );
    }
    rejects(
        "total fn dot_gen(a: Tensor[Float, s]) -> Float { tensor::dot(a, a) }\n",
        "E_TOTAL_OBLIGATION",
        "dot",
    );

    // Direct DiffGraph::dot must reject non-rank-1 operands.
    let mut g = ker::tensor::DiffGraph::new("dot_rank");
    let a = g.input("a", ker::tensor::DType::F32, &[2, 2]);
    let b = g.input("b", ker::tensor::DType::F32, &[2, 2]);
    assert!(g.dot(a, b).is_err(), "DiffGraph::dot must reject rank-2 inputs");

    // Tensor::window requires rank-1 operands in check and total fn.
    rejects(
        "total fn gen_win(x: Tensor[Float, s]) -> Float {\n  if 1 <= tensor::len(x) {\n    with w <- tensor::window(x, 0, 1)\n    tensor::sum_strict(w)\n  } else { 0.0 }\n}\n",
        "E_TOTAL_OBLIGATION",
        "window",
    );
    for src in [
        "fn win_2d(m: Tensor[Float, (Fin[1], Fin[1])]) -> Float { with w <- tensor::window(m, 0, 1); tensor::sum_strict(w) }\n",
        "fn win_r0(m: Tensor[Float, ()]) -> Float { with w <- tensor::window(m, 0, 0); tensor::sum_strict(w) }\n",
        "fn wrap_win(x: Tensor[Float, s]) -> Float { with w <- tensor::window(x, 0, 1); tensor::sum_strict(w) }\nfn bad(m: Tensor[Float, (Fin[1], Fin[1])]) -> Float { wrap_win(m) }\n",
    ] {
        let c = check_str("bad_win.ker", src);
        assert!(
            c.diagnostics.iter().any(|d| d.code == "E_TYPE_MISMATCH"),
            "expected E_TYPE_MISMATCH for:\n{src}\ngot:\n{}",
            c.render()
        );
    }

    // Layernorm must not treat bare generic `s` as rank-1 or accept non-rank-1 gamma/beta.
    rejects(
        "total fn gen_ln(x: Tensor[Float, s]) -> Tensor[Float, s] {\n  tensor::layernorm(x, x, x, 1.0e-5)\n}\n",
        "E_TOTAL_OBLIGATION",
        "layernorm",
    );
    for src in [
        "fn bad_ln_2d(x: Tensor[Float, (r, c)]) -> Tensor[Float, (r, c)] where Ix[r], Ix[c] {\n  tensor::layernorm(x, x, x, 1.0e-5)\n}\n",
        "fn wrap_ln(x: Tensor[Float, s]) -> Tensor[Float, s] { tensor::layernorm(x, x, x, 1.0e-5) }\nfn bad() {\n  with m <- tensor::refine_shape([1.0], (1, 1))\n  let _ = wrap_ln(m)\n}\n",
        "fn bad_ln_r0(x: Tensor[Float, ()]) -> Tensor[Float, ()] { tensor::layernorm(x, x, x, 1.0e-5) }\n",
        "fn bad_ln_dim(x: Tensor[Float, (Fin[2], Fin[3])], g: Tensor[Float, Fin[4]]) -> Tensor[Float, (Fin[2], Fin[3])] { tensor::layernorm(x, g, g, 1.0e-5) }\n",
    ] {
        let c = check_str("bad_ln.ker", src);
        assert!(
            c.diagnostics.iter().any(|d| d.code == "E_TYPE_MISMATCH"),
            "expected E_TYPE_MISMATCH for:\n{src}\ngot:\n{}",
            c.render()
        );
    }

    // Controls: rank-1 dot/window and valid rank-1/rank-2 layernorm stay accepted.
    let ok = check_str(
        "ok_rank1.ker",
        "type Axis = A | B derive(Ix)\n\
total fn ok_dot_fin(a: Tensor[Float, Fin[3]], b: Tensor[Float, Fin[3]]) -> Float { tensor::dot(a, b) }\n\
total fn ok_dot_enum(a: Tensor[Float, Axis], b: Tensor[Float, Axis]) -> Float { tensor::dot(a, b) }\n\
total fn ok_sized(xs: Array[Float]) -> Float requires len(xs) >= 2 {\n\
  with x <- tensor::sized(xs)\n\
  let d = tensor::dot(x, x)\n\
  with w <- tensor::window(x, 0, 2)\n\
  d + tensor::sum_strict(w)\n\
}\n\
total fn ok_ln1(x: Tensor[Float, Fin[3]], g: Tensor[Float, Fin[3]], b: Tensor[Float, Fin[3]]) -> Tensor[Float, Fin[3]] { tensor::layernorm(x, g, b, 1.0e-5) }\n\
total fn ok_ln2(x: Tensor[Float, (m, d)], g: Tensor[Float, d], b: Tensor[Float, d]) -> Tensor[Float, (m, d)] { tensor::layernorm(x, g, b, 1.0e-5) }\n\
total fn ok_ln_sized(xs: Array[Float]) -> Array[Float] { with x <- tensor::sized(xs); tensor::to_array(tensor::layernorm(x, x, x, 1.0e-5)) }\n",
    );
    assert!(ok.ok(), "{}", ok.render());
}

#[test]
fn a_runtime_index_compares_inside_a_data_type() {
    let ok = check_str(
        "ok_dynfin_field.ker",
        "total fn f(xs: Array[Float]) -> Array[Float] {\n  with v <- tensor::sized(xs)\n  let t = [i => if Some(i) == Some(i) { v[i] } else { 0.0 }]\n  tensor::to_array(t)\n}\n",
    );
    assert!(ok.ok(), "{}", ok.render());
}

#[test]
fn concatenate_checks_axis0_sum_with_runtime_trailing_axes() {
    // Concatenate must check axis-0 sum even when trailing axes are rigid/runtime.
    rejects(
        "total fn bad_concat(a: Tensor[Float, (Fin[1], r)], b: Tensor[Float, (Fin[1], r)]) -> Array[Int] where Ix[r] {\n  let c: Tensor[Float, (Fin[3], r)] = tensor::concatenate(a, b)\n  tensor::shape(c)\n}\n",
        "E_TOTAL_OBLIGATION",
        "concatenate",
    );
    for src in [
        "fn bad_concat_plain(a: Tensor[Float, (Fin[1], r)], b: Tensor[Float, (Fin[1], r)]) -> Array[Int] where Ix[r] {\n  let c: Tensor[Float, (Fin[3], r)] = tensor::concatenate(a, b)\n  tensor::shape(c)\n}\n",
        "fn bad_concat_dyn() -> Array[Int] {\n  with v <- tensor::sized([1.0])\n  let z: Tensor[Float, Fin[1]] = tensor::zeros()\n  let a = [i, j => z[i] + v[j]]\n  let c: Tensor[Float, (Fin[3], _)] = tensor::concatenate(a, a)\n  tensor::shape(c)\n}\n",
    ] {
        let c = check_str("bad_concat.ker", src);
        assert!(
            c.diagnostics.iter().any(|d| d.code == "E_TYPE_MISMATCH"),
            "expected E_TYPE_MISMATCH for:\n{src}\ngot:\n{}",
            c.render()
        );
    }

    let ok = check_str(
        "ok_concat.ker",
        "total fn ok_concat(a: Tensor[Float, (Fin[1], r)], b: Tensor[Float, (Fin[2], r)]) -> Tensor[Float, (Fin[3], r)] where Ix[r] {\n  tensor::concatenate(a, b)\n}\n",
    );
    assert!(ok.ok(), "{}", ok.render());
}

#[test]
fn piped_kernel_into_device_compile_allows_kernel_gather() {
    // `k |> device::compile(gpu, _)` feeds
    // `@kernel` `k` into slot 1 of `device::compile`, so its unproved gather is
    // guarded by the kernel export just like `device::compile(gpu, k)`.
    let hdr = "@kernel\n\
               total fn gk(t: Tensor[Float, (Fin[2], Fin[1])], ix: Tensor[Int, Fin[2]]) -> Tensor[Float, (Fin[2], Fin[1])] {\n\
                 tensor::gather(t, ix)\n\
               }\n";
    let ok = check_str(
        "pipe_compile_ok.ker",
        &format!(
            "{hdr}\
             total fn ok_pipe_k() -> String ! {{DeviceOpen, Throw[DeviceError]}} {{\n\
               with gpu <- device::open(\"reference\")\n\
               let _ = gk |> device::compile(gpu, _)\n\
               device::info(gpu)\n\
             }}\n\
             total fn ok_pipe_gpu() -> String ! {{DeviceOpen, Throw[DeviceError]}} {{\n\
               with gpu <- device::open(\"reference\")\n\
               let _ = gpu |> device::compile(_, gk)\n\
               device::info(gpu)\n\
             }}\n"
        ),
    );
    assert!(ok.ok(), "{}", ok.render());

    // Negative controls: piping `gk` into a non-compile function or invoking it
    // in a block before piping must still be refused.
    rejects(
        &format!(
            "{hdr}\
             total fn id(f: a) -> a = f\n\
             total fn bad_pipe() -> (Tensor[Float, (Fin[2], Fin[1])], Tensor[Int, Fin[2]]) -> Tensor[Float, (Fin[2], Fin[1])] = gk |> id\n"
        ),
        "E_TOTAL_OBLIGATION",
        "gk",
    );
    rejects(
        &format!(
            "{hdr}\
             total fn bad_block(t: Tensor[Float, (Fin[2], Fin[1])], ix: Tensor[Int, Fin[2]]) -> String ! {{DeviceOpen, Throw[DeviceError]}} {{\n\
               with gpu <- device::open(\"reference\")\n\
               let _ = {{ let _ = gk(t, ix); gk }} |> device::compile(gpu, _)\n\
               device::info(gpu)\n\
             }}\n"
        ),
        "E_TOTAL_OBLIGATION",
        "gk",
    );
}

#[test]
fn one_tuple_rank1_shapes_work_in_layernorm_dot_and_window() {
    // 1-tuple shapes `(Fin[n],)` are valid rank-1 shapes
    // (documented in docs/reference/01-surface-and-effects.md), so layernorm,
    // dot, and window must accept them through inference, totality, and lowering.
    let src = r#"
total fn norm1(
  x: Tensor[F32, (Fin[3],)],
  g: Tensor[F32, (Fin[3],)],
  b: Tensor[F32, (Fin[3],)],
) -> Tensor[F32, (Fin[3],)] = tensor::layernorm(x, g, b, 0.00001)

total fn norm2(
  x: Tensor[F32, (Fin[2], Fin[3])],
  g: Tensor[F32, (Fin[3],)],
  b: Tensor[F32, (Fin[3],)],
) -> Tensor[F32, (Fin[2], Fin[3])] = tensor::layernorm(x, g, b, 0.00001)

total fn dot1(
  a: Tensor[F32, (Fin[3],)],
  b: Tensor[F32, (Fin[3],)],
) -> F32 = tensor::dot(a, b)

total fn win1(x: Tensor[F32, (Fin[4],)]) -> Array[F32] {
  with w <- tensor::window(x, 1, 2)
  tensor::to_array(w)
}

fn main() ! Console {
  let x: Tensor[F32, (Fin[3],)] = tensor::zeros()
  let g: Tensor[F32, (Fin[3],)] = tensor::ones()
  let x2: Tensor[F32, (Fin[2], Fin[3])] = tensor::zeros()
  let w: Tensor[F32, (Fin[4],)] = tensor::ones()
  println(show(tensor::shape(norm1(x, g, x))))
  println(show(tensor::shape(norm2(x2, g, x))))
  println(show(dot1(x, g)))
  println(show(len(win1(w))))
}
"#;
    let c = check_str("one_tuple_rank1.ker", src);
    assert!(c.ok(), "{}", c.render());
    lower_program(&c).expect("1-tuple rank-1 tensor ops should lower cleanly");

    // Negative controls: mismatched 1-tuple size, rank-2 dot/window, and OOB window.
    rejects(
        "fn bad_ln(x: Tensor[F32, (Fin[3],)], g: Tensor[F32, (Fin[4],)], b: Tensor[F32, (Fin[4],)]) -> Tensor[F32, (Fin[3],)] = tensor::layernorm(x, g, b, 0.00001)",
        "E_TYPE_MISMATCH",
        "layernorm",
    );
    rejects(
        "fn bad_dot(a: Tensor[F32, (Fin[2], Fin[3])], b: Tensor[F32, (Fin[2], Fin[3])]) -> F32 = tensor::dot(a, b)",
        "E_TYPE_MISMATCH",
        "dot",
    );
    rejects(
        "fn bad_win(x: Tensor[F32, (Fin[2], Fin[3])]) -> Array[F32] { with w <- tensor::window(x, 0, 1); tensor::to_array(w) }",
        "E_TYPE_MISMATCH",
        "window",
    );
    rejects(
        "total fn bad_win_oob(x: Tensor[F32, (Fin[4],)]) -> Array[F32] { with w <- tensor::window(x, 2, 3); tensor::to_array(w) }",
        "E_TOTAL_OBLIGATION",
        "window",
    );
}

#[test]
fn partial_tuple_unconstrained_slice_or_permute_fails_check() {
    for src in [
        "fn slice_mm() -> Float {\n  let m: Tensor[Float, (Fin[3], Fin[2])] = tensor::ones()\n  let w: Tensor[Float, (Fin[2], Fin[2])] = tensor::ones()\n  let s = tensor::slice(m, [0, 0], [1, 2])\n  tensor::sum_strict(tensor::matmul(s, w))\n}\n",
        "fn permute_mm() -> Float {\n  let m: Tensor[Float, (Fin[2], Fin[3])] = tensor::ones()\n  let w: Tensor[Float, (Fin[2], Fin[2])] = tensor::ones()\n  let p = tensor::permute(m, [1, 0])\n  tensor::sum_strict(tensor::matmul(p, w))\n}\n",
        "fn slice_at() -> Float {\n  let m: Tensor[Float, (Fin[3], Fin[2])] = tensor::ones()\n  let w: Tensor[Float, (Fin[2], Fin[2])] = tensor::ones()\n  let s = tensor::slice(m, [0, 0], [1, 2])\n  tensor::sum_strict(s @ w)\n}\n",
    ] {
        let c = check_str("partial_shape.ker", src);
        assert!(
            c.diagnostics.iter().any(|d| d.code == "E_TYPE_MISMATCH"),
            "expected E_TYPE_MISMATCH for:\n{src}\ngot:\n{}",
            c.render()
        );
        assert!(
            !c.diagnostics.iter().any(|d| d.code == "E_NESTED_INDEX_SET"),
            "unexpected E_NESTED_INDEX_SET for:\n{src}\ngot:\n{}",
            c.render()
        );
    }

    let ok = check_str(
        "partial_shape_ok.ker",
        "fn mm(a: Tensor[Float, (m, k)], b: Tensor[Float, (k, n)]) -> Tensor[Float, (m, n)] { tensor::matmul(a, b) }\n\
fn annotated_mm() -> Float {\n\
  let m: Tensor[Float, (Fin[3], Fin[2])] = tensor::ones()\n\
  let w: Tensor[Float, (Fin[2], Fin[2])] = tensor::ones()\n\
  let s: Tensor[Float, (Fin[1], Fin[2])] = tensor::slice(m, [0, 0], [1, 2])\n\
  tensor::sum_strict(mm(s, w))\n\
}\n",
    );
    assert!(ok.ok(), "{}", ok.render());
}

#[test]
fn generic_layernorm_wrapper_checks_rank0_and_last_axis_at_instantiations() {
    let hdr = "fn wrap_ln(x: Tensor[Float, s], g: Tensor[Float, u], b: Tensor[Float, u]) -> Tensor[Float, s] {\n  tensor::layernorm(x, g, b, 1.0e-5)\n}\n";
    for src in [
        format!(
            "{hdr}fn bad_r0() -> Float {{\n  let r0: Tensor[Float, ()] = tensor::zeros()\n  let g2: Tensor[Float, Fin[2]] = tensor::ones()\n  tensor::sum_strict(wrap_ln(r0, g2, g2))\n}}\n"
        ),
        format!(
            "{hdr}fn bad_last() -> Float {{\n  let m23: Tensor[Float, (Fin[2], Fin[3])] = tensor::ones()\n  let g2: Tensor[Float, Fin[2]] = tensor::ones()\n  tensor::sum_strict(wrap_ln(m23, g2, g2))\n}}\n"
        ),
        format!(
            "{hdr}fn wrap2(x: Tensor[Float, a], g: Tensor[Float, b]) -> Tensor[Float, a] {{ wrap_ln(x, g, g) }}\nfn bad_nested() -> Float {{\n  let m23: Tensor[Float, (Fin[2], Fin[3])] = tensor::ones()\n  let g2: Tensor[Float, Fin[2]] = tensor::ones()\n  tensor::sum_strict(wrap2(m23, g2))\n}}\n"
        ),
    ] {
        let c = check_str("bad_wrap_ln.ker", &src);
        assert!(
            c.diagnostics.iter().any(|d| d.code == "E_TYPE_MISMATCH"),
            "expected E_TYPE_MISMATCH for:\n{src}\ngot:\n{}",
            c.render()
        );
    }

    // Through a trait impl the size is checked when the call is
    // specialized, and the message is the same.
    let via_impl = "trait Norm[a] { fn norm(x: a, g: Tensor[Float, Fin[2]]) -> a }\nimpl Norm[Tensor[Float, s]] { fn norm(x, g) { tensor::layernorm(x, g, g, 1.0e-5) } }\nfn main() ! Console {\n  let m23: Tensor[Float, (Fin[2], Fin[3])] = tensor::ones()\n  let g2: Tensor[Float, Fin[2]] = tensor::ones()\n  println(show(tensor::sum_strict(norm(m23, g2))))\n}\n";
    let c = check_str("ln_impl.ker", via_impl);
    assert!(c.ok(), "{}", c.render());
    let errs = lower_program(&c).err().expect("refused when specialized");
    let text: String = errs.iter().map(|d| d.message.clone()).collect();
    assert!(text.contains("over last axis `Fin[3]` (size 3) does not match gamma/beta shape `Fin[2]` (size 2)"), "{}", text);

    let ok = check_str(
        "ok_wrap_ln.ker",
        &format!(
            "{hdr}fn ok_calls() -> Float {{\n  let m23: Tensor[Float, (Fin[2], Fin[3])] = tensor::ones()\n  let g3: Tensor[Float, Fin[3]] = tensor::ones()\n  let v2: Tensor[Float, Fin[2]] = tensor::ones()\n  let g2: Tensor[Float, Fin[2]] = tensor::ones()\n  tensor::sum_strict(wrap_ln(m23, g3, g3)) + tensor::sum_strict(wrap_ln(v2, g2, g2))\n}}\n"
        ),
    );
    assert!(ok.ok(), "{}", ok.render());
}
