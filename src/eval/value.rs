//! Runtime values, structural equality and comparison, `key_cmp`, `show`,
//! and type-name rendering.

use std::cmp::Ordering;
use std::rc::Rc;

use crate::core_ir::{FnId, IrType, Program, TypeIdx};
use crate::host::DirValue;

use super::machine::ContValue;

/// A runtime value. Borrows names from the program it runs.
#[derive(Clone, Debug, Default)]
pub enum Value<'p> {
    /// An uninitialized or moved-out slot. Never observable by a checked
    /// program: reading one is an internal error, so a hole left by a move
    /// (or by an abort / multi-shot replay) can never leak as `()`.
    #[default]
    Poison,
    Int(i64),
    Float(f64),
    Bool(bool),
    Unit,
    /// `U64` (the other fixed-width integers are range-checked `Int`s).
    U64(u64),
    /// `F32` (IEEE single precision).
    F32(f32),
    /// A scoped handler's handle (`handle ... as h`, an internal prompt):
    /// performs targeting it reach exactly that installation.
    Prompt(u64),
    /// A confined directory capability (`fs::open_read_dir` /
    /// `fs::open_write_dir`), backed by an OS directory descriptor.
    Dir(Rc<DirValue>),
    Str(Rc<str>),
    Tuple(Rc<[Value<'p>]>),
    /// Fields sorted by label.
    Record(Rc<[(&'p str, Value<'p>)]>),
    /// Type, constructor tag, fields.
    Ctor(TypeIdx, u32, Rc<[Value<'p>]>),
    Array(Rc<Vec<Value<'p>>>),
    Closure(Rc<ClosureValue<'p>>),
    Cont(Rc<ContValue<'p>>),
    /// Text a hand-written `Show` impl produced for a value nested inside
    /// the one being shown (printed as is).
    Shown(Rc<str>),
}

/// A closure: an IR function plus the values of its captures.
#[derive(Clone, Debug)]
pub struct ClosureValue<'p> {
    pub func: FnId,
    pub captures: Vec<Value<'p>>,
}

fn first_unequal(a: &Value, b: &Value, total: bool) -> Option<Option<Ordering>> {
    match compare(a, b, total) {
        Some(Ordering::Equal) => None,
        other => Some(other),
    }
}

fn compare_seq(xs: &[Value], ys: &[Value], total: bool) -> Option<Ordering> {
    for (x, y) in xs.iter().zip(ys) {
        if let Some(o) = first_unequal(x, y, total) {
            return o;
        }
    }
    Some(xs.len().cmp(&ys.len()))
}

/// Structural comparison (DESIGN.md §6.3.2). Numbers numerically,
/// `false < true`, strings bytewise (= by Unicode scalar values), sequences
/// lexicographically, constructors by tag then fields, records by sorted
/// labels, maps by their sorted entries. With `total`, Floats use IEEE
/// totalOrder (map keys); otherwise an ordering decided by a pair involving
/// NaN is unordered (`None`). Functions and continuations are unordered.
pub fn compare(a: &Value, b: &Value, total: bool) -> Option<Ordering> {
    let (mut a, mut b) = (a, b);
    loop {
        match (a, b) {
            (Value::Int(x), Value::Int(y)) => return Some(x.cmp(y)),
            (Value::Float(x), Value::Float(y)) => return if total { Some(x.total_cmp(y)) } else { x.partial_cmp(y) },
            (Value::U64(x), Value::U64(y)) => return Some(x.cmp(y)),
            (Value::F32(x), Value::F32(y)) => return if total { Some(x.total_cmp(y)) } else { x.partial_cmp(y) },
            (Value::Bool(x), Value::Bool(y)) => return Some(x.cmp(y)),
            (Value::Unit, Value::Unit) => return Some(Ordering::Equal),
            (Value::Str(x), Value::Str(y)) => return Some(x.as_bytes().cmp(y.as_bytes())),
            (Value::Tuple(xs), Value::Tuple(ys)) => return compare_seq(xs, ys, total),
            (Value::Array(xs), Value::Array(ys)) => return compare_seq(xs, ys, total),
            (Value::Record(xs), Value::Record(ys)) => {
                for ((_, x), (_, y)) in xs.iter().zip(ys.iter()) {
                    if let Some(o) = first_unequal(x, y, total) {
                        return o;
                    }
                }
                return Some(xs.len().cmp(&ys.len()));
            }
            (Value::Ctor(ty, _, f1), Value::Ctor(_, _, f2)) if !total && is_unordered(*ty) => return Some(unordered_eq(f1, f2)).filter(|eq| *eq).map(|_| Ordering::Equal),
            (Value::Ctor(_, t1, f1), Value::Ctor(_, t2, f2)) => {
                if t1 != t2 {
                    return Some(t1.cmp(t2));
                }
                let n = f1.len();
                if n == 0 || f2.len() != n {
                    return compare_seq(f1, f2, total);
                }
                for i in 0..n - 1 {
                    if let Some(o) = first_unequal(&f1[i], &f2[i], total) {
                        return o;
                    }
                }
                // Loop on the last field instead of recursing (long lists).
                a = &f1[n - 1];
                b = &f2[n - 1];
            }
            _ => return None,
        }
    }
}

thread_local! {
    /// Types whose `==` ignores entry order (`Dict`, `Set`): their single
    /// constructor wraps an insertion-ordered array.
    static UNORDERED: std::cell::RefCell<Vec<TypeIdx>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Program types that `Show` renders specially (`Dict`, `SortedDict`,
    /// `Set`, `SortedSet`).
    static COLLECTIONS: std::cell::RefCell<Vec<(TypeIdx, &'static str)>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub(super) fn is_unordered(t: TypeIdx) -> bool {
    UNORDERED.with(|u| u.borrow().contains(&t))
}

pub(crate) fn collection_kind(t: TypeIdx) -> Option<&'static str> {
    COLLECTIONS.with(|c| c.borrow().iter().find(|(i, _)| *i == t).map(|(_, k)| *k))
}

/// Register the `std::dict` collection types of `prog` for this thread.
pub(super) fn register_collections(prog: &Program) {
    let mut unordered = Vec::new();
    let mut kinds = Vec::new();
    for t in &prog.types {
        let base = t.name.rsplit("::").next().unwrap_or(&t.name);
        let kind = match base {
            "Dict" => "Dict",
            "Set" => "Set",
            "SortedDict" => "SortedDict",
            "SortedSet" => "SortedSet",
            _ => continue,
        };
        // Only the prelude's opaque representation (one ctor, one array).
        if t.ctors.len() != 1 || t.ctors[0].fields.len() != 1 || !t.ctors[0].name.ends_with("Repr") {
            continue;
        }
        if matches!(kind, "Dict" | "Set") {
            unordered.push(t.id);
        }
        kinds.push((t.id, kind));
    }
    UNORDERED.with(|u| *u.borrow_mut() = unordered);
    COLLECTIONS.with(|c| *c.borrow_mut() = kinds);
}

/// `Dict`/`Set` equality: the same entries in any order. Keys match by the
/// NumPy total order (`-0.0` equals `0.0`, every `NaN` equals every `NaN`);
/// values by IEEE `==` (so a `NaN` value is never equal).
fn unordered_eq(f1: &[Value], f2: &[Value]) -> bool {
    let (Some(Value::Array(a)), Some(Value::Array(b))) = (f1.first(), f2.first()) else { return false };
    if a.len() != b.len() {
        return false;
    }
    a.iter().all(|x| match x {
        Value::Tuple(kv) if kv.len() == 2 => b.iter().any(|y| match y {
            Value::Tuple(kv2) if kv2.len() == 2 => key_cmp(&kv[0], &kv2[0]) == Ordering::Equal && compare(&kv[1], &kv2[1], false) == Some(Ordering::Equal),
            _ => false,
        }),
        k => b.iter().any(|y| key_cmp(k, y) == Ordering::Equal),
    })
}

/// The NumPy total order used for `Dict`/`SortedDict` keys: IEEE order on
/// numbers except that `-0.0 == 0.0` and `NaN` (any payload) equals itself
/// and sorts after everything; structural elsewhere.
pub fn key_cmp(a: &Value, b: &Value) -> Ordering {
    fn f(x: f64, y: f64) -> Ordering {
        match (x.is_nan(), y.is_nan()) {
            (true, true) => Ordering::Equal,
            (true, false) => Ordering::Greater,
            (false, true) => Ordering::Less,
            _ => x.partial_cmp(&y).unwrap_or(Ordering::Equal),
        }
    }
    match (a, b) {
        (Value::Float(x), Value::Float(y)) => f(*x, *y),
        (Value::F32(x), Value::F32(y)) => f(*x as f64, *y as f64),
        (Value::Tuple(xs), Value::Tuple(ys)) | (Value::Ctor(_, _, xs), Value::Ctor(_, _, ys)) => {
            if let (Value::Ctor(_, t1, _), Value::Ctor(_, t2, _)) = (a, b) {
                if t1 != t2 {
                    return t1.cmp(t2);
                }
            }
            for (x, y) in xs.iter().zip(ys.iter()) {
                let o = key_cmp(x, y);
                if o != Ordering::Equal {
                    return o;
                }
            }
            xs.len().cmp(&ys.len())
        }
        (Value::Array(xs), Value::Array(ys)) => {
            for (x, y) in xs.iter().zip(ys.iter()) {
                let o = key_cmp(x, y);
                if o != Ordering::Equal {
                    return o;
                }
            }
            xs.len().cmp(&ys.len())
        }
        (Value::Record(xs), Value::Record(ys)) => {
            for ((_, x), (_, y)) in xs.iter().zip(ys.iter()) {
                let o = key_cmp(x, y);
                if o != Ordering::Equal {
                    return o;
                }
            }
            xs.len().cmp(&ys.len())
        }
        _ => compare(a, b, true).unwrap_or(Ordering::Equal),
    }
}

/// `Show` for a Float: the shortest round-tripping digits, positional when
/// `1e-4 <= |x| < 1e16`, scientific otherwise (exactly Rust's `{:?}`).
pub fn show_float(x: f64) -> String {
    format!("{:?}", x)
}

fn quote_into(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// `Show` (DESIGN.md §6.3.1): render a value structurally as Ker-like
/// source. Iterative, so very long lists render without deep recursion.
pub fn show(prog: &Program, v: &Value) -> String {
    enum W<'a, 'p> {
        V(&'a Value<'p>),
        S(&'static str),
        Label(&'a str),
    }
    fn items<'a, 'p>(work: &mut Vec<W<'a, 'p>>, xs: &'a [Value<'p>]) {
        for i in (0..xs.len()).rev() {
            work.push(W::V(&xs[i]));
            if i > 0 {
                work.push(W::S(", "));
            }
        }
    }
    let mut out = String::new();
    let mut work: Vec<W> = vec![W::V(v)];
    while let Some(w) = work.pop() {
        match w {
            W::S(s) => out.push_str(s),
            W::Label(l) => {
                out.push_str(l);
                out.push_str(": ");
            }
            W::V(v) => match v {
                Value::Poison => out.push_str("<poison>"),
                Value::U64(n) => out.push_str(&n.to_string()),
                Value::F32(x) => out.push_str(&format!("{:?}", x)),
                Value::Prompt(_) => out.push_str("<handle>"),
                Value::Shown(s) => out.push_str(s),
                Value::Dir(_) => out.push_str("<dir>"),
                Value::Ctor(ty, _, fields) if collection_kind(*ty).is_some() && matches!(fields.first(), Some(Value::Array(_))) => {
                    let Some(Value::Array(es)) = fields.first() else { unreachable!() };
                    match collection_kind(*ty) {
                        Some("Dict" | "SortedDict") => {
                            if es.is_empty() {
                                out.push_str("[:]");
                            } else {
                                out.push('[');
                                work.push(W::S("]"));
                                for i in (0..es.len()).rev() {
                                    match &es[i] {
                                        Value::Tuple(kv) if kv.len() == 2 => {
                                            work.push(W::V(&kv[1]));
                                            work.push(W::S(": "));
                                            work.push(W::V(&kv[0]));
                                        }
                                        other => work.push(W::V(other)),
                                    }
                                    if i > 0 {
                                        work.push(W::S(", "));
                                    }
                                }
                            }
                        }
                        kind => {
                            out.push_str(if kind == Some("Set") { "Set([" } else { "SortedSet([" });
                            work.push(W::S("])"));
                            items(&mut work, es);
                        }
                    }
                }
                Value::Ctor(ty, tag, fields) if prog.types.get(ty.index()).and_then(|t| t.ctors.get(*tag as usize)).is_some_and(|c| c.field_names.is_some() && !fields.is_empty()) => {
                    let c = &prog.types[ty.index()].ctors[*tag as usize];
                    let names = c.field_names.as_ref().unwrap();
                    out.push_str(&c.name);
                    out.push_str(" { ");
                    work.push(W::S(" }"));
                    for i in (0..fields.len()).rev() {
                        work.push(W::V(&fields[i]));
                        work.push(W::Label(names.get(i).map(|s| s.as_str()).unwrap_or("?")));
                        if i > 0 {
                            work.push(W::S(", "));
                        }
                    }
                }
                Value::Int(n) => out.push_str(&n.to_string()),
                Value::Float(x) => out.push_str(&show_float(*x)),
                Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
                Value::Unit => out.push_str("()"),
                Value::Str(s) => quote_into(&mut out, s),
                Value::Tuple(xs) => {
                    out.push('(');
                    work.push(W::S(")"));
                    items(&mut work, xs);
                }
                Value::Array(xs) => {
                    out.push('[');
                    work.push(W::S("]"));
                    items(&mut work, xs);
                }
                Value::Record(fs) => {
                    out.push('{');
                    work.push(W::S("}"));
                    for i in (0..fs.len()).rev() {
                        work.push(W::V(&fs[i].1));
                        work.push(W::Label(fs[i].0));
                        if i > 0 {
                            work.push(W::S(", "));
                        }
                    }
                }
                Value::Ctor(ty, tag, fields) => {
                    let name = prog.types.get(ty.index()).and_then(|t| t.ctors.get(*tag as usize)).map(|c| c.name.as_str()).unwrap_or("?");
                    out.push_str(name);
                    if !fields.is_empty() {
                        out.push('(');
                        work.push(W::S(")"));
                        items(&mut work, fields);
                    }
                }
                Value::Closure(_) => out.push_str("<fn>"),
                Value::Cont(_) => out.push_str("<continuation>"),
            },
        }
    }
    out
}

/// A readable name for an IR type (`Option[Int]`, `(Int) -> Bool`).
pub fn type_name(prog: &Program, t: &IrType) -> String {
    let list = |ts: &[IrType]| ts.iter().map(|t| type_name(prog, t)).collect::<Vec<_>>().join(", ");
    match t {
        IrType::Int => "Int".into(),
        IrType::Float => "Float".into(),
        IrType::Bool => "Bool".into(),
        IrType::String => "String".into(),
        IrType::Unit => "Unit".into(),
        IrType::Array(t) => format!("Array[{}]", type_name(prog, t)),
        IrType::Tuple(ts) => format!("({})", list(ts)),
        IrType::Record(fs) => format!("{{{}}}", fs.iter().map(|(n, t)| format!("{}: {}", n, type_name(prog, t))).collect::<Vec<_>>().join(", ")),
        IrType::Adt(i, args) => {
            let name = prog.types.get(i.index()).map(|t| t.name.clone()).unwrap_or_else(|| format!("T{}", i.0));
            if args.is_empty() {
                name
            } else {
                format!("{}[{}]", name, list(args))
            }
        }
        IrType::Fn(ps, r) => format!("({}) -> {}", list(ps), type_name(prog, r)),
        IrType::Cont(ps, r) => format!("Cont[({}) -> {}]", list(ps), type_name(prog, r)),
        IrType::Param(i) => format!("t{}", i),
        IrType::Erased => "_".into(),
        IrType::Cap(e) => format!("Cap[{}]", prog.effects.get(e.index()).map(|e| e.name.as_str()).unwrap_or("?")),
        other => other.to_string(),
    }
}
