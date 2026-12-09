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
    ("isolate_run", Some("prim"), "(() -> a) -> Result[a, (String, String)]", &[], "Internal: run the thunk under a trap boundary; a trap becomes `Err((category, message))` (behind `isolate::run`)."),
    ("shared_new", Some("prim"), "(a) -> Int ! {Sync}", &[], "Internal: a new RCU cell holding the value; its handle (behind `shared::new`)."),
    ("shared_read", Some("prim"), "(Int) -> a ! {Sync}", &[], "Internal: the current value of an RCU cell (behind `shared::read`)."),
    ("shared_swap", Some("prim"), "(Int, a) -> a ! {Sync}", &[], "Internal: atomically install a value in an RCU cell and return the one it replaced (behind `shared::swap`)."),
];

/// The `std` sub-modules. Their functions are prelude definitions named
/// `<sub>__<name>` (or builtins with `module: Some(sub)`).
pub const STD_SUBS: &[&str] = &["array", "dict", "set", "sorted_dict", "fs", "float", "int", "list", "option", "result", "range", "runtime_stats", "str", "error", "io_error", "isolate", "shared", "task", "net"];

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
/// `<`, `show(...)` and friends dispatch to them.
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
pub(super) const BUILTIN_TYPE_NAMES: &[&str] = &["Int", "Float", "I8", "I16", "I32", "F32", "U8", "U16", "U32", "U64", "Char", "Bytes", "Never", "Bool", "String", "Unit", "Array", "I64", "F64"];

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
    ];
    let mut prelude = ModScope::default();
    for (name, bt, arity) in builtin_types {
        let id = TypeId(r.types.len() as u32);
        let params = match arity {
            0 => vec![],
            1 => vec!["a".to_string()],
            _ => vec!["k".to_string(), "v".to_string()],
        };
        let param_kinds = vec![Kind::Type; params.len()];
        r.types.push(TypeInfo { id, def: None, name: name.to_string(), params, param_kinds, is_struct: false, ctors: vec![], opaque: false, module: r.std_module, builtin: Some(bt), derives: vec![] });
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
            | BuiltinType::Never => {}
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
