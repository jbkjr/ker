//! The built-in prelude: compiler-provided types, the may-diverge effect,
//! structural traits and kind-general predicates, first-order builtin
//! functions, and the `std` sub-module tables.

use crate::ast::*;
use crate::ids::*;
use crate::span::Span;
use crate::types::Kind;

use super::model::*;

/// Every built-in function: (name, module, signature, bounds, doc).
pub const BUILTINS: &[(&str, Option<&str>, &str, &[(&str, &str)], &str)] = &[
    ("show", None, "(a) -> String", &[("Show", "a")], "Render any function-free value as text."),
    ("cmp", None, "(a, a) -> Ordering", &[("Ord", "a")], "Total order (NumPy order on Float leaves at any depth: `-0.0` equals `0.0`, `NaN` equals `NaN` and sorts last)."),
    ("approx", None, "(Float, Float, Float) -> Bool", &[], "approx(a, b, tol): |a - b| <= tol."),
    ("to_float", None, "(Int) -> Float", &[], "Convert an Int to a Float."),
    ("to_int", None, "(Float) -> Int", &[], "Truncate toward zero; traps on NaN or overflow."),
    ("quot", Some("int"), "(Int, Int) -> Int", &[], "int::quot(a, b): integer division truncating toward zero; traps on zero."),
    ("rem", Some("int"), "(Int, Int) -> Int", &[], "int::rem(a, b): remainder with the sign of the dividend; traps on zero."),
    ("bit_xor", None, "(Int, Int) -> Int", &[], "Bitwise exclusive or."),
    ("bit_and", None, "(Int, Int) -> Int", &[], "Bitwise and."),
    ("bit_shr", None, "(Int, Int) -> Int", &[], "Logical shift right; traps unless 0 <= n < 64."),
    ("bit_shl", None, "(Int, Int) -> Int", &[], "Shift left; traps unless 0 <= n < 64."),
    ("len", Some("array"), "(Array[a]) -> Int", &[], "Number of elements (bare `len(x)` is the `Len` trait method)."),
    ("range", Some("array"), "(Int, Int) -> Array[Int]", &[], "array::range(lo, hi) = [lo, lo + 1, ..., hi - 1] (the eager form of the lazy `range`)."),
    ("sum", Some("array"), "(Array[Float]) -> Float", &[], "Sum of a Float array."),
    ("dot", Some("array"), "(Array[Float], Array[Float]) -> Float", &[], "Dot product; traps on length mismatch."),
    ("scale", Some("array"), "(Float, Array[Float]) -> Array[Float]", &[], "Multiply every element by a factor."),
    ("len", Some("str"), "(String) -> Int", &[], "Length in UTF-8 bytes (O(1))."),
    ("char_len", Some("str"), "(String) -> Int", &[], "Number of Unicode scalar values."),
    ("chars", Some("str"), "(String) -> Array[String]", &[], "The Unicode scalar values, each as a one-character string."),
    ("slice", Some("str"), "(String, Int, Int) -> String", &[], "str::slice(s, start, end): the Unicode scalar values [start, end); traps when out of range."),
    ("starts_with", Some("str"), "(String, String) -> Bool", &[], "Whether the string begins with `prefix`."),
    ("ends_with", Some("str"), "(String, String) -> Bool", &[], "Whether the string ends with `suffix`."),
    ("contains", Some("str"), "(String, String) -> Bool", &[], "Whether `sub` occurs in the string."),
    ("trim", Some("str"), "(String) -> String", &[], "The string without leading and trailing whitespace."),
    ("split", Some("str"), "(String, String) -> Array[String]", &[], "The pieces between occurrences of `sep` (Python `str.split(sep)`; traps on an empty `sep`)."),
    ("join", Some("str"), "(Array[String], String) -> String", &[], "str::join(xs, sep): the strings with `sep` between them."),
    ("parse_int", Some("prim"), "(String) -> Option[Int]", &[], "Internal: the decimal Int in the (trimmed) string, if any."),
    ("parse_float", Some("prim"), "(String) -> Option[Float]", &[], "Internal: the Float in the (trimmed) string, if any."),
    ("set", Some("prim"), "(Array[a], Int, a) -> Array[a]", &[], "Internal: a copy with one element replaced (in place when unique); traps when out of range."),
    ("debug_trace", None, "(String, a) -> a", &[("Show", "a")], "Dev-only: print `label: value` to stderr and return the value (a compile error in `--release`)."),
    ("open_read_dir", Some("fs"), "(String, (Unit) -> a) -> a", &[], "with dir <- fs::open_read_dir(path); scoped read-only directory capability `ReadDir@s`."),
    ("open_write_dir", Some("fs"), "(String, (Unit) -> a) -> a", &[], "with dir <- fs::open_write_dir(path); scoped writable directory capability `WriteDir@s`."),
    ("push", None, "(Array[a], a) -> Array[a]", &[], "Copy with one element appended (in place when unique)."),
    ("codepoint_str", Some("prim"), "(Int) -> String", &[], "Internal: the one-character string of a Unicode scalar value, or \"\" (behind `str::from_codepoint`)."),
    ("panic", Some("prim"), "(String) -> Unit", &[], "Internal: trap with category `panic` (behind `panic`)."),
    ("bounds_trap", Some("prim"), "(String) -> Unit", &[], "Internal: trap with category `bounds`."),
    // ---- v1.2: `Bytes` ------------------------------------------------------
    ("bytes_from_array", Some("prim"), "(Array[Int]) -> Bytes", &[], "Internal: the bytes of an array of byte values (behind `bytes::from_array`, which checks the range)."),
    ("bytes_get", Some("prim"), "(Bytes, Int) -> Int", &[], "Internal: a byte value, or -1 if out of bounds."),
    ("bytes_slice", Some("prim"), "(Bytes, Int, Int) -> Bytes", &[], "Internal: copy a validated byte range."),
    ("bytes_to_array", Some("prim"), "(Bytes) -> Array[Int]", &[], "Internal: the byte values (behind `bytes::to_array`)."),
    ("bytes_from_str", Some("prim"), "(String) -> Bytes", &[], "Internal: the UTF-8 bytes of a string (behind `bytes::from_string`)."),
    ("bytes_is_utf8", Some("prim"), "(Bytes) -> Bool", &[], "Internal: whether the bytes are valid UTF-8 (behind `bytes::to_string`)."),
    ("bytes_to_str", Some("prim"), "(Bytes) -> String", &[], "Internal: valid UTF-8 bytes as text (behind `bytes::to_string`)."),
    ("isolate_run", Some("prim"), "(() -> a ! e) -> Result[a, (String, String)] ! e", &[], "Internal: run the thunk under a trap boundary; a trap becomes `Err((category, message))` (behind `isolate::run`)."),
    ("task_scope", Some("prim"), "() -> Int", &[], "Internal: fresh identity for one task group."),
    ("shared_new", Some("prim"), "(a) -> Bytes ! {Sync}", &[], "Internal: a new RCU cell holding the value; its handle (behind `shared::new`)."),
    ("shared_read", Some("prim"), "(Bytes) -> a ! {Sync}", &[], "Internal: the current value of an RCU cell (behind `shared::read`)."),
    ("shared_swap", Some("prim"), "(Bytes, a) -> a ! {Sync}", &[], "Internal: atomically install a value in an RCU cell and return the one it replaced (behind `shared::swap`)."),
    // ---- v0.8: std::tensor, std::ad, std::ix -------------------------------
    ("zeros", Some("tensor"), "() -> Tensor[t, s]", &[], "A tensor of zeros; its dtype and shape come from its type."),
    ("ones", Some("tensor"), "() -> Tensor[t, s]", &[], "A tensor of ones."),
    ("full", Some("tensor"), "(t) -> Tensor[t, s]", &[], "A tensor with every element `x`."),
    ("from_bytes", Some("tensor"), "(Bytes) -> Tensor[t, s]", &[], "Decode little-endian raw bytes (safetensors wire layout) into a tensor whose dtype and shape come from its type; traps `E_TENSOR_SHAPE` on byte-length mismatch or invalid Bool byte."),
    ("to_bytes", Some("tensor"), "(Tensor[t, s]) -> Bytes", &[], "Encode contiguous row-major tensor elements as little-endian raw bytes."),
    ("from_array", Some("tensor"), "(Array[t]) -> Tensor[t, s]", &[], "The elements in row-major order; traps unless the length is the shape's size."),
    ("to_array", Some("tensor"), "(Tensor[t, s]) -> Array[t]", &[], "The elements in row-major order."),
    ("sized", Some("tensor"), "(Array[t], (Tensor[t, n]) -> a ! e) -> a ! e", &[], "with x <- tensor::sized(xs): a rank-1 tensor over a fresh runtime index set."),
    ("refine_shape", Some("tensor"), "(Array[t], (Int, Int), (Tensor[t, (r, c)]) -> a ! e) -> a ! e", &[], "with x <- tensor::refine_shape(xs, (r, c)): a matrix over fresh runtime index sets; traps unless r * c = len(xs)."),
    ("window", Some("tensor"), "(Tensor[t, s], Int, Int, (Tensor[t, w]) -> a ! e) -> a ! e", &[], "with x <- tensor::window(t, start, len): elements start..start+len of a rank-1 tensor over a fresh index set; traps when out of range."),
    ("shape", Some("tensor"), "(Tensor[t, s]) -> Array[Int]", &[], "The dims, row-major."),
    ("len", Some("tensor"), "(Tensor[t, s]) -> Int", &[], "The number of elements."),
    ("cast_f32", Some("tensor"), "(Tensor[t, s]) -> Tensor[F32, s]", &[], "Every element as F32 (round to nearest even)."),
    ("cast_f64", Some("tensor"), "(Tensor[t, s]) -> Tensor[Float, s]", &[], "Every element as Float."),
    ("cast_bf16", Some("tensor"), "(Tensor[t, s]) -> Tensor[BF16, s]", &[], "Every element as BF16 (round to nearest even)."),
    ("cast_f16", Some("tensor"), "(Tensor[t, s]) -> Tensor[F16, s]", &[], "Every element as F16 (round to nearest even)."),
    ("cast_i64", Some("tensor"), "(Tensor[t, s]) -> Tensor[Int, s]", &[], "Every element as Int (truncating; traps on NaN or overflow)."),
    ("reshape", Some("tensor"), "(Tensor[t, s]) -> Tensor[t, s2]", &[], "The same elements at the result shape (sizes must agree)."),
    ("permute", Some("tensor"), "(Tensor[t, s], Array[Int]) -> Tensor[t, s2]", &[], "Reorder axes according to permutation `perm` (e.g. `[0, 2, 1, 3]`)."),
    ("slice", Some("tensor"), "(Tensor[t, s], Array[Int], Array[Int]) -> Tensor[t, s2]", &[], "Sub-tensor starting at `starts` with lengths `lens` along each axis."),
    ("transpose", Some("tensor"), "(Tensor[t, (m, n)]) -> Tensor[t, (n, m)]", &[], "The matrix transpose."),
    ("broadcast", Some("tensor"), "(Tensor[t, s]) -> Tensor[t, s2]", &[], "NumPy right-aligned broadcast to the result shape."),
    ("concatenate", Some("tensor"), "(Tensor[t, a], Tensor[t, b]) -> Tensor[t, c]", &[], "Join along the first axis."),
    ("gather", Some("tensor"), "(Tensor[t, (v, d)], Tensor[Int, m]) -> Tensor[t, (m, d)]", &[], "Rows by index (an embedding lookup); traps on an out-of-range index."),
    ("scatter_add", Some("tensor"), "(Tensor[t, (v, d)], Tensor[Int, m], Tensor[t, (m, d)]) -> Tensor[t, (v, d)]", &[], "Add each update row into the row its index names."),
    ("select", Some("tensor"), "(Tensor[Bool, s], Tensor[t, s], Tensor[t, s]) -> Tensor[t, s]", &[], "Elementwise `if c { a } else { b }`; the unselected side never leaks (no `0 * inf`)."),
    ("lt", Some("tensor"), "(Tensor[t, s], Tensor[t, s]) -> Tensor[Bool, s]", &[], "Elementwise `<`."),
    ("gt", Some("tensor"), "(Tensor[t, s], Tensor[t, s]) -> Tensor[Bool, s]", &[], "Elementwise `>`."),
    ("add", Some("tensor"), "(Tensor[t, s], Tensor[t, s]) -> Tensor[t, s]", &[], "Elementwise `+` (also `a + b`)."),
    ("sub", Some("tensor"), "(Tensor[t, s], Tensor[t, s]) -> Tensor[t, s]", &[], "Elementwise `-`."),
    ("mul", Some("tensor"), "(Tensor[t, s], Tensor[t, s]) -> Tensor[t, s]", &[], "Elementwise `*`."),
    ("div", Some("tensor"), "(Tensor[t, s], Tensor[t, s]) -> Tensor[t, s]", &[], "Elementwise `/`."),
    ("scale", Some("tensor"), "(t, Tensor[t, s]) -> Tensor[t, s]", &[], "Every element times `k`."),
    ("neg", Some("tensor"), "(Tensor[t, s]) -> Tensor[t, s]", &[], "Elementwise negation."),
    ("abs", Some("tensor"), "(Tensor[t, s]) -> Tensor[t, s]", &[], "Elementwise absolute value."),
    ("exp", Some("tensor"), "(Tensor[t, s]) -> Tensor[t, s]", &[], "Elementwise e^x."),
    ("log", Some("tensor"), "(Tensor[t, s]) -> Tensor[t, s]", &[], "Elementwise natural logarithm."),
    ("sqrt", Some("tensor"), "(Tensor[t, s]) -> Tensor[t, s]", &[], "Elementwise square root."),
    ("tanh", Some("tensor"), "(Tensor[t, s]) -> Tensor[t, s]", &[], "Elementwise tanh."),
    ("relu", Some("tensor"), "(Tensor[t, s]) -> Tensor[t, s]", &[], "Elementwise max(x, 0)."),
    ("row_max_detached", Some("tensor"), "(Tensor[t, (m, n)]) -> Tensor[t, (m, n)]", &[], "Each matrix row filled with its maximum, with zero derivative. NaN propagates."),
    ("softmax", Some("tensor"), "(Tensor[t, s]) -> Tensor[t, s]", &[], "Numerically stable softmax over the last axis."),
    ("layernorm", Some("tensor"), "(Tensor[t, s], Tensor[t, d], Tensor[t, d], t) -> Tensor[t, s]", &[], "layernorm(x, gamma, beta, eps) over the last axis."),
    ("matmul", Some("tensor"), "(Tensor[t, (m, k)], Tensor[t, (k, n)]) -> Tensor[t, (m, n)]", &[], "Matrix product (also `a @ b`); a fast reassociating contraction."),
    ("bmm", Some("tensor"), "(Tensor[t, (b, m, k)], Tensor[t, (b, k, n)]) -> Tensor[t, (b, m, n)]", &[], "Batched matrix product (fast)."),
    ("dot", Some("tensor"), "(Tensor[t, n], Tensor[t, n]) -> t", &[], "Inner product (fast)."),
    ("conv2d", Some("tensor"), "(Tensor[t, (n, c, h, w)], Tensor[t, (o, c, kh, kw)]) -> Tensor[t, (n, o, oh, ow)]", &[], "NCHW convolution, stride 1, no padding (fast)."),
    ("sum_strict", Some("tensor"), "(Tensor[t, s]) -> t", &[], "Strict left-to-right row-major sum from -0.0 (bit-reproducible)."),
    ("reduce_sum", Some("tensor"), "(Tensor[t, s]) -> t", &[], "Fast (reassociating, pairwise) sum."),
    ("max_opt", Some("tensor"), "(Tensor[t, s]) -> Option[t]", &[], "The largest element (NaN-aware total order), `None` when empty."),
    ("argmax_opt", Some("tensor"), "(Tensor[t, s]) -> Option[Int]", &[], "The row-major position of the largest element, `None` when empty."),
    ("mean_opt", Some("tensor"), "(Tensor[t, s]) -> Option[t]", &[], "The strict mean of a floating-point tensor, `None` when empty."),
    ("__comp1", Some("tensor"), "((i) -> t ! e) -> Tensor[t, i] ! e", &[("Ix", "i")], "Internal: `[i => e]`."),
    ("__comp2", Some("tensor"), "((i, j) -> t ! e) -> Tensor[t, (i, j)] ! e", &[("Ix", "i"), ("Ix", "j")], "Internal: `[i, j => e]`."),
    ("__comp3", Some("tensor"), "((i, j, k) -> t ! e) -> Tensor[t, (i, j, k)] ! e", &[("Ix", "i"), ("Ix", "j"), ("Ix", "k")], "Internal: `[i, j, k => e]`."),
    ("__sum_for1", Some("tensor"), "((i) -> t ! e) -> t ! e", &[("Ix", "i")], "Internal: `sum(for i => e)`."),
    ("__sum_for2", Some("tensor"), "((i, j) -> t ! e) -> t ! e", &[("Ix", "i"), ("Ix", "j")], "Internal: `sum(for i, j => e)`."),
    ("__sum_for3", Some("tensor"), "((i, j, k) -> t ! e) -> t ! e", &[("Ix", "i"), ("Ix", "j"), ("Ix", "k")], "Internal: `sum(for i, j, k => e)`."),
    ("__reduce_sum_for1", Some("tensor"), "((i) -> t ! e) -> t ! e", &[("Ix", "i")], "Internal: `reduce_sum(for i => e)`."),
    ("__reduce_sum_for2", Some("tensor"), "((i, j) -> t ! e) -> t ! e", &[("Ix", "i"), ("Ix", "j")], "Internal: `reduce_sum(for i, j => e)`."),
    ("__reduce_sum_for3", Some("tensor"), "((i, j, k) -> t ! e) -> t ! e", &[("Ix", "i"), ("Ix", "j"), ("Ix", "k")], "Internal: `reduce_sum(for i, j, k => e)`."),
    ("grad", Some("ad"), "((p) -> l ! e) -> total (p) -> p", &[], "The gradient of a scalar function of tensors (compile-time reverse mode); the loss is a `Float`, `F32`, `F16` or `BF16` scalar."),
    ("value_and_grad", Some("ad"), "((p) -> l ! e) -> total (p) -> (l, p)", &[], "The value (at the loss's own scalar dtype) and the gradient."),
    ("jvp", Some("ad"), "((p) -> q ! e, p, p) -> (q, q)", &[], "jvp(f, x, v): f(x) and the forward-mode derivative along v."),
    ("vjp", Some("ad"), "((p) -> q ! e, p, q) -> (q, p)", &[], "vjp(f, x, ct): f(x) and the reverse-mode cotangent pullback."),
    ("stop_gradient", Some("ad"), "(a) -> a", &[], "The identity, with no gradient flowing through it."),
    ("ordinal", Some("ix"), "(i) -> Int", &[("Ix", "i")], "The position of an index in its index set."),
    ("from_int", Some("ix"), "(Int) -> Option[i]", &[("Ix", "i")], "The index at a position, `None` when out of range."),
    ("same_bits", Some("float"), "(Float, Float) -> Bool", &[], "Bitwise equality (tells -0.0 from 0.0 and NaN payloads apart)."),
    // ---- v1.1: std::device ------------------------------------------------
    // The surface operations are typed by the checker itself (the session
    // handle `Device[d]` and the scoped effect `Device@d` have no surface
    // syntax); these signatures only name their arity and are never used
    // for a first-class value (`E_DEVICE_VALUE`).
    ("open", Some("device"), "(String, (Unit) -> a) -> a", &[], "with gpu <- device::open(\"metal\"): a scoped accelerator session `Device@d` (the name is a string literal; anything but the built-in \"reference\" is pinned in `ker.caps`)."),
    ("compile", Some("device"), "(a, b) -> c", &[], "device::compile(gpu, k): the `@kernel` `k` (or `ad::grad` / `ad::value_and_grad` of a kernel-eligible `total fn`) as a callable over `DeviceTensor`s on `gpu`."),
    ("to_device", Some("device"), "(a, Tensor[t, s]) -> b", &[], "device::to_device(gpu, t): a copy of a host tensor on the device."),
    ("to_host", Some("device"), "(a, b) -> Tensor[t, s]", &[], "device::to_host(gpu, dt): a host copy of a device tensor (waits for it)."),
    ("sync", Some("device"), "(a) -> Unit", &[], "device::sync(gpu): wait for every pending command on the session."),
    ("info", Some("device"), "(a) -> String", &[], "device::info(gpu): the session's verified capability string."),
    // The host primitives behind them (status-returning: 0 is success, 1..6
    // a `DeviceError` tag whose message `device_take_err` returns).
    ("device_open", Some("prim"), "(String) -> Int ! {DeviceOpen}", &[], "Internal: open a device session (status)."),
    ("device_close", Some("prim"), "(Int) -> Unit", &[], "Internal: close a device session (releasing what is still on it)."),
    ("device_take_handle", Some("prim"), "() -> Int", &[], "Internal: the handle the last device primitive produced."),
    ("device_take_err", Some("prim"), "() -> String", &[], "Internal: the message of the last device failure."),
    ("device_take_tensor", Some("prim"), "() -> Tensor[t, s]", &[], "Internal: the host tensor the last download produced."),
    ("device_take_outputs", Some("prim"), "() -> Array[a]", &[], "Internal: the output device tensors of the last kernel run."),
    ("device_upload", Some("prim"), "(Int, Tensor[t, s]) -> Int", &[], "Internal: copy a host tensor to a session (status)."),
    ("device_take_dev", Some("prim"), "() -> a", &[], "Internal: the device tensor the last upload produced."),
    ("device_download", Some("prim"), "(Int, a) -> Int", &[], "Internal: copy a device tensor to the host (status)."),
    ("device_sync", Some("prim"), "(Int) -> Int", &[], "Internal: drain a session (status)."),
    ("device_info", Some("prim"), "(Int) -> String", &[], "Internal: a session's capability string."),
    ("device_kernel", Some("prim"), "(a, String) -> Int", &[], "Internal: the evaluator's handle on a compiled kernel's function (0 natively)."),
    ("device_compile", Some("prim"), "(Int, String, Int) -> Int", &[], "Internal: compile a baked kernel spec on a session (status)."),
    ("device_run", Some("prim"), "(Int, Int, Array[a]) -> Int", &[], "Internal: run a compiled kernel on input device tensors (status); a uniquely referenced input is handed to the run."),
    // v1.2 Wave 3: foreign handles (`type T drop f` in `extern \"C\"`).
    ("close", Some("ffi"), "(a) -> Unit ! {Foreign}", &[], "ffi::close(h): run the foreign handle's C drop function now; a second close and the handle's later drop do nothing, and any other use of it traps."),
];

/// The built-ins and built-in instances the recursion check trusts to
/// return only what they are given: every value of a type variable one
/// hands back (in its result) is a value of that variable in one of its
/// arguments. The recursion check relies on it twice: a function using one
/// can still only hand back what it is given, and a value a use makes holds
/// what its arguments hold (`map(ls ++ rs, show)` calls `show` on elements
/// of `ls` and `rs`), so an entry is a claim about the
/// implementation on both back ends, which its type cannot show: any other
/// use of a built-in, a trait method or an operation counts as code that may
/// hand back a value it was not given whenever its type at the use lets it
/// (a type variable in its result, its effects, or a parameter otherwise
/// than as plain data), including anything added later, until someone
/// checks it and lists it here. A listed entry is trusted for its result
/// only: a use of it is still tested at its parameters and effects, since
/// an entry that runs an impl (`debug_trace` runs `Show`) hands that impl
/// whatever its arguments hold. A listed entry must also be honest by its
/// type: no effects, no function-typed parameter, and each variable it
/// hands back held as plain data in a parameter (tested).
pub const TRUSTED: &[Trusted] = &[
    Trusted::Builtin("push", None),
    Trusted::Builtin("set", Some("prim")),
    Trusted::Builtin("debug_trace", None),
    Trusted::Builtin("stop_gradient", Some("ad")),
    Trusted::Instance("Concat", "Array"),
];

/// An entry of [`TRUSTED`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trusted {
    /// A built-in, by name and module.
    Builtin(&'static str, Option<&'static str>),
    /// The built-in instance of a `std` trait, by name, at a built-in type
    /// constructor, by name (`++` on arrays).
    Instance(&'static str, &'static str),
}

/// v1.1: the `std::device` operations the checker types itself.
pub fn is_device_op(module: Option<&str>, name: &str) -> bool {
    module == Some("device") && matches!(name, "open" | "compile" | "to_device" | "to_host" | "sync" | "info")
}

/// The `std` sub-modules. Their functions are prelude definitions named
/// `<sub>__<name>` (or builtins with `module: Some(sub)`).
pub const STD_SUBS: &[&str] = &["array", "dict", "set", "sorted_dict", "fs", "float", "int", "list", "option", "result", "range", "runtime_stats", "str", "error", "io_error", "isolate", "shared", "task", "net", "tensor", "ad", "ix", "device", "bytes", "env", "ffi"];

/// Prelude types (with their constructors) that live in a `std` sub-module
/// rather than the bare prelude: `use std::list::{List, Cons, Nil}`.
pub const STD_SUB_TYPES: &[(&str, &str)] = &[("List", "list")];

/// A `std` sub-module only the prelude itself can name (compiler helpers
/// behind public prelude functions, such as `prim::parse_int`).
pub const STD_PRIVATE_SUB: &str = "prim";

/// The one method a hand-written impl of a core trait provides (v0.2a): the
/// owner of a nominal type may replace the derived `Eq`, `Ord`, `Show`,
/// `Display` or `Arbitrary` with its own. These methods are not values in
/// scope (`eq`, `cmp`, `show` stay the prelude's generic functions); `==`,
/// `<`, `show(...)` and friends dispatch to them. Each is `total`, and
/// `arbitrary` is always passed a `size` of at least 0, which its impls may
/// assume.
fn core_trait_methods(name: &str) -> Vec<OpSig> {
    let (m, params, ret, row): (&str, &[(&str, &str)], &str, Option<&str>) = match name {
        "Eq" => ("eq", &[("x", "a"), ("y", "a")], "Bool", None),
        "Ord" => ("cmp", &[("x", "a"), ("y", "a")], "Ordering", None),
        "Show" => ("show", &[("x", "a")], "String", None),
        "Display" => ("display", &[("x", "a")], "String", None),
        _ => ("arbitrary", &[("size", "Int")], "a", Some("{Rand}")),
    };
    let mut next = 0u32;
    let ty = |t: &str, next: &mut u32| crate::parser::parse_type_str(t, next).expect("core trait signature");
    vec![OpSig {
        name: m.into(),
        name_span: Span::DUMMY,
        params: params.iter().map(|(n, t)| (n.to_string(), ty(t, &mut next))).collect(),
        ret: ty(ret, &mut next),
        row: row.map(|rw| crate::parser::parse_row_str(rw, &mut next).expect("core trait row")),
        span: Span::DUMMY,
        modifier: None,
        attrs: vec![],
        is_total: true,
        default_body: None,
        defaults: Vec::new(),
    }]
}

/// Every type name the prelude binds (`I64`/`F64` are `Int`/`Float`): it
/// names the built-in unless a module declares or imports its own.
pub(super) const BUILTIN_TYPE_NAMES: &[&str] = &["Int", "Float", "I8", "I16", "I32", "F32", "U8", "U16", "U32", "U64", "Char", "Bytes", "Never", "Bool", "String", "Unit", "Array", "I64", "F64", "Tensor", "Fin", "BF16", "F16"];

/// Register the built-in types, effects, traits and functions in `r`, and
/// return the prelude layer every module scope starts from.
pub(super) fn register_prelude(r: &mut Resolved) -> ModScope {
    // Built-in types.
    let builtin_types = [
        ("Int", BuiltinType::Int, 0),
        ("Float", BuiltinType::Float, 0),
        ("I8", BuiltinType::I8, 0),
        ("I16", BuiltinType::I16, 0),
        ("I32", BuiltinType::I32, 0),
        ("F32", BuiltinType::F32, 0),
        ("U8", BuiltinType::U8, 0),
        ("U16", BuiltinType::U16, 0),
        ("U32", BuiltinType::U32, 0),
        ("U64", BuiltinType::U64, 0),
        ("Char", BuiltinType::Char, 0),
        ("Bytes", BuiltinType::Bytes, 0),
        ("Never", BuiltinType::Never, 0),
        ("Bool", BuiltinType::Bool, 0),
        ("String", BuiltinType::String, 0),
        ("Unit", BuiltinType::Unit, 0),
        ("Array", BuiltinType::Array, 1),
        ("Tensor", BuiltinType::Tensor, 2),
        ("Fin", BuiltinType::Fin, 1),
        ("BF16", BuiltinType::BF16, 0),
        ("F16", BuiltinType::F16, 0),
    ];
    let mut prelude = ModScope::default();
    for (name, bt, arity) in builtin_types {
        let id = TypeId(r.types.len() as u32);
        let params = match arity {
            0 => vec![],
            1 => vec!["a".to_string()],
            _ if bt == BuiltinType::Tensor => vec!["t".to_string(), "s".to_string()],
            _ => vec!["k".to_string(), "v".to_string()],
        };
        let param_kinds = vec![Kind::Type; params.len()];
        r.types.push(TypeInfo { id, def: None, name: name.to_string(), params, param_kinds, is_struct: false, ctors: vec![], opaque: false, module: r.std_module, builtin: Some(bt), derives: vec![], foreign: None });
        prelude.types.insert(name.to_string(), TypeRef::Type(id));
        match bt {
            BuiltinType::Int => r.ty_int = id,
            BuiltinType::Float => r.ty_float = id,
            BuiltinType::Bool => r.ty_bool = id,
            BuiltinType::String => r.ty_string = id,
            BuiltinType::Unit => r.ty_unit = id,
            BuiltinType::Array => r.ty_array = id,
            BuiltinType::I8
            | BuiltinType::I16
            | BuiltinType::I32
            | BuiltinType::F32
            | BuiltinType::U8
            | BuiltinType::U16
            | BuiltinType::U32
            | BuiltinType::U64
            | BuiltinType::Char
            | BuiltinType::Bytes
            | BuiltinType::Never
            | BuiltinType::Tensor
            | BuiltinType::Fin
            | BuiltinType::BF16
            | BuiltinType::F16 => {}
        }
    }
    // `I64` and `F64` are the same types as `Int` and `Float`.
    prelude.types.insert("I64".into(), TypeRef::Type(r.ty_int));
    prelude.types.insert("F64".into(), TypeRef::Type(r.ty_float));
    debug_assert!(prelude.types.len() == BUILTIN_TYPE_NAMES.len() && prelude.types.keys().all(|k| BUILTIN_TYPE_NAMES.contains(&k.as_str())));
    // Diverge: the hidden may-diverge effect. Unhandleable, no operations;
    // `Div` is the legacy v0.1 spelling.
    let div = EffectId(0);
    r.effects.push(EffectInfo {
        id: div,
        def: None,
        name: crate::types::DIVERGE.into(),
        label: crate::types::DIVERGE.into(),
        params: vec![],
        param_kinds: vec![],
        ops: vec![],
        is_div: true,
        host: false,
        is_cap: false,
        thread_safe: true,
        module: r.std_module,
    });
    r.div_effect = div;
    prelude.effects.insert("Div".into(), div);
    prelude.effects.insert(crate::types::DIVERGE.into(), div);
    // Structural traits.
    for name in ["Eq", "Ord", "Show", "Display", "Arbitrary"] {
        let id = TraitId(r.traits.len() as u32);
        let methods = core_trait_methods(name);
        r.traits.push(TraitInfo { id, def: None, name: name.into(), param: "a".into(), methods, structural: true, param_kinds: vec![Kind::Type], builtin_pred: None, module: r.std_module, supertraits: vec![], assoc_types: vec![] });
        prelude.traits.insert(name.into(), id);
    }
    // Built-in kind-general predicates (sealed: no user impls).
    for (name, pred, kind) in [
        ("OneShot", BuiltinPred::OneShot, Kind::EffectRow),
        ("ThreadSafe", BuiltinPred::ThreadSafe, Kind::EffectRow),
        ("Pure", BuiltinPred::Pure, Kind::EffectRow),
        ("Send", BuiltinPred::Send, Kind::Type),
        ("Data", BuiltinPred::Data, Kind::Type),
    ] {
        let id = TraitId(r.traits.len() as u32);
        r.traits.push(TraitInfo { id, def: None, name: name.into(), param: "a".into(), methods: vec![], structural: false, param_kinds: vec![kind], builtin_pred: Some(pred), module: r.std_module, supertraits: vec![], assoc_types: vec![] });
        prelude.traits.insert(name.into(), id);
    }
    // Builtin functions.
    for (name, module, sig, bounds, doc) in BUILTINS {
        let id = BuiltinId(r.builtins.len() as u32);
        r.builtins.push(BuiltinFn { id, name, module: *module, sig, bounds, doc });
        match module {
            None => {
                prelude.values.insert(name.to_string(), ValueRef::Builtin(id));
            }
            Some(sub) => {
                let i = std_sub_index(r, sub);
                r.std_subs[i].1.values.insert(name.to_string(), ValueRef::Builtin(id));
            }
        }
    }
    for sub in STD_SUBS {
        let i = std_sub_index(r, sub);
        prelude.modules.insert(sub.to_string(), ModRef::StdSub(i as u32));
    }
    prelude
}

/// TT-2B: register the compiler-internal `cap effect LocalState[a]` that a
/// captured `var` is handled by (`LocalState@x` for the `var`'s own skolem
/// `x`). It has no operations a program can name, its label cannot be
/// written in source, and it is thread-affine, so a closure that captures
/// a `var` is never `ThreadSafe`. Registered after every declared effect so
/// existing effect ids are unchanged.
pub(super) fn register_local_state(r: &mut Resolved) {
    let id = EffectId(r.effects.len() as u32);
    r.effects.push(EffectInfo {
        id,
        def: None,
        name: "LocalState".into(),
        label: "LocalState#var".into(),
        params: vec!["a".into()],
        param_kinds: vec![Kind::Type],
        ops: vec![],
        is_div: false,
        host: false,
        is_cap: true,
        thread_safe: false,
        module: r.std_module,
    });
    r.local_state_effect = id;
}

/// Index of the `std` sub-module `name` in [`Resolved::std_subs`] (created
/// on first use).
pub(super) fn std_sub_index(r: &mut Resolved, name: &str) -> usize {
    match r.std_subs.iter().position(|(n, _)| n == name) {
        Some(i) => i,
        None => {
            r.std_subs.push((name.to_string(), ModScope::default()));
            r.std_subs.len() - 1
        }
    }
}
