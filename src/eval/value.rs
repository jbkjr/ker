//! Runtime values, structural equality and comparison, `key_cmp_checked`, `show`,
//! and type-name rendering.

use std::cell::{Cell, RefCell};
use std::cmp::Ordering;
use std::collections::HashSet;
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
    /// `fs::open_write_dir`), routed through [`crate::host::HostEnv`].
    Dir(DirValue),
    Str(Rc<str>),
    /// v1.2 `Bytes`: an immutable byte string (any byte values).
    Bytes(Rc<[u8]>),
    Shared(Rc<SharedValue<'p>>),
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
    /// v0.8: a pure value tensor (`Tensor[T, Shape]`).
    Tensor(Rc<crate::tensor::TensorVal>),
    /// v0.8: a value under compile-time AD tracing (a node of the graph
    /// being recorded); never reaches a running program.
    Traced(crate::tensor::NodeId),
}

pub(super) type SharedStats = Rc<Cell<(u64, u64)>>;

#[derive(Debug)]
pub struct SharedValue<'p> {
    value: RefCell<Value<'p>>,
    stats: SharedStats,
    bytes: Cell<u64>,
}

impl<'p> SharedValue<'p> {
    pub(super) fn new(value: Value<'p>, stats: SharedStats) -> Option<Rc<Self>> {
        let bytes = snapshot_bytes(&value, None)?;
        let (count, total) = stats.get();
        stats.set((count + 1, total + bytes));
        Some(Rc::new(Self { value: RefCell::new(value), stats, bytes: Cell::new(bytes) }))
    }

    pub(super) fn read(&self) -> Value<'p> {
        self.value.borrow().clone()
    }

    pub(super) fn swap(&self, value: Value<'p>) -> Option<Value<'p>> {
        let bytes = snapshot_bytes(&value, Some(self))?;
        let (count, total) = self.stats.get();
        self.stats.set((count, total - self.bytes.replace(bytes) + bytes));
        Some(self.value.replace(value))
    }
}

impl Drop for SharedValue<'_> {
    fn drop(&mut self) {
        let (count, total) = self.stats.get();
        self.stats.set((count - 1, total - self.bytes.get()));
    }
}

/// Logical payload per snapshot: value slots and string/byte/tensor data,
/// visiting each backing allocation once. Other cells account for their own
/// snapshots. On swap also walk through them to reject reference cycles.
fn snapshot_bytes<'p>(root: &Value<'p>, target: Option<&SharedValue<'p>>) -> Option<u64> {
    let mut seen = HashSet::new();
    let mut children = Vec::new();
    let mut visit = |value: &Value<'p>, children: &mut Vec<Rc<SharedValue<'p>>>| {
        let mut bytes = 0;
        let mut work = vec![value];
        while let Some(v) = work.pop() {
            bytes += std::mem::size_of::<Value>() as u64;
            match v {
                Value::Shared(cell) => {
                    if target.is_some_and(|t| std::ptr::eq(t, cell.as_ref())) {
                        return None;
                    }
                    if target.is_some() && seen.insert(Rc::as_ptr(cell).cast::<()>()) {
                        children.push(cell.clone());
                    }
                }
                Value::Cont(_) => return None,
                Value::Tuple(xs) | Value::Ctor(_, _, xs) if seen.insert(Rc::as_ptr(xs) as *const ()) => work.extend(xs.iter()),
                Value::Array(xs) if seen.insert(Rc::as_ptr(xs).cast()) => work.extend(xs.iter()),
                Value::Record(fs) if seen.insert(Rc::as_ptr(fs) as *const ()) => work.extend(fs.iter().map(|(_, v)| v)),
                Value::Closure(c) if seen.insert(Rc::as_ptr(c).cast()) => work.extend(c.captures.iter()),
                Value::Str(s) if seen.insert(Rc::as_ptr(s) as *const ()) => bytes += s.len() as u64,
                Value::Bytes(b) if seen.insert(Rc::as_ptr(b) as *const ()) => bytes += b.len() as u64,
                Value::Tensor(t) if seen.insert(Rc::as_ptr(t).cast()) => {
                    bytes += t.numel() as u64 * if t.dtype() == crate::tensor::DType::Bool { 1 } else { 8 };
                }
                _ => {}
            }
        }
        Some(bytes)
    };
    let bytes = visit(root, &mut children)?;
    while let Some(cell) = children.pop() {
        visit(&cell.value.borrow(), &mut children)?;
    }
    Some(bytes)
}

/// Whether dropping `v` would recurse into a nested value only it owns.
fn owns_nested(v: &Value) -> bool {
    match v {
        Value::Tuple(xs) | Value::Ctor(_, _, xs) => Rc::strong_count(xs) == 1 && xs.iter().any(is_nesting),
        Value::Record(fs) => Rc::strong_count(fs) == 1 && fs.iter().any(|(_, x)| is_nesting(x)),
        Value::Array(xs) => Rc::strong_count(xs) == 1 && xs.iter().any(is_nesting),
        Value::Shared(c) => Rc::strong_count(c) == 1 && is_nesting(&c.value.borrow()),
        Value::Closure(c) => Rc::strong_count(c) == 1 && c.captures.iter().any(is_nesting),
        // rc2 (Neon LOW): a continuation's frames hold values too.
        Value::Cont(k) => Rc::strong_count(k) == 1 && k.holds_frames(),
        _ => false,
    }
}

/// A value whose drop may recurse into further values.
fn is_nesting(x: &Value) -> bool {
    matches!(x, Value::Tuple(_) | Value::Record(_) | Value::Ctor(_, _, _) | Value::Array(_) | Value::Closure(_) | Value::Shared(_) | Value::Cont(_))
}

/// v0.3: dropping a value is iterative (an explicit stack), so a uniquely
/// owned chain of any depth (a 10-million-node list, `N([N([...])])`,
/// nested tuples or closures capturing closures) is freed without
/// recursing on the evaluator's host stack (Fable v0.2b audit: `exit 134`).
/// Each popped value moves its uniquely owned nested children onto the
/// stack (leaving `Poison`), so the fields it then drops itself are
/// shallow; shared children only lose a reference.
impl<'p> Drop for Value<'p> {
    fn drop(&mut self) {
        if !owns_nested(self) {
            return;
        }
        let mut stack: Vec<Value<'p>> = vec![std::mem::take(self)];
        while let Some(mut v) = stack.pop() {
            let mut keep = |x: &mut Value<'p>| {
                if is_nesting(x) {
                    stack.push(std::mem::take(x));
                }
            };
            match &mut v {
                Value::Tuple(xs) | Value::Ctor(_, _, xs) => {
                    if let Some(m) = Rc::get_mut(xs) {
                        m.iter_mut().for_each(&mut keep);
                    }
                }
                Value::Record(fs) => {
                    if let Some(m) = Rc::get_mut(fs) {
                        m.iter_mut().for_each(|(_, x)| keep(x));
                    }
                }
                Value::Array(xs) => {
                    if let Some(m) = Rc::get_mut(xs) {
                        m.iter_mut().for_each(&mut keep);
                    }
                }
                Value::Shared(c) => {
                    if let Some(m) = Rc::get_mut(c) {
                        keep(m.value.get_mut());
                    }
                }
                Value::Closure(c) => {
                    if let Some(m) = Rc::get_mut(c) {
                        m.captures.iter_mut().for_each(&mut keep);
                    }
                }
                Value::Cont(k) => {
                    if let Some(m) = Rc::get_mut(k) {
                        let mut vs = Vec::new();
                        m.take_values(&mut vs);
                        vs.iter_mut().for_each(&mut keep);
                    }
                }
                _ => {}
            }
            // `v` drops here, shallowly: its owned children are on the stack.
        }
    }
}

/// A closure: an IR function plus the values of its captures.
#[derive(Clone, Debug)]
pub struct ClosureValue<'p> {
    pub func: FnId,
    pub captures: Vec<Value<'p>>,
    /// v0.4-rc3 (Astra M8): the code's equivalence class. Lambdas whose
    /// lowered bodies are alpha-equivalent (two lambda sites written the
    /// same way) share a class, so closures over equal captures compare
    /// equal even though their `FnId`s differ; named functions are their
    /// own class.
    pub class: u32,
}

/// How deeply values may nest (counting only the levels that compare,
/// `Show` and key ordering recurse into; the last constructor field is a
/// loop) before those operations trap `stack overflow` instead of
/// overflowing the evaluator's host stack (Fable Medium).
pub const MAX_VALUE_DEPTH: usize = 100_000;

/// A value nested deeper than [`MAX_VALUE_DEPTH`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TooDeep;

fn first_unequal(a: &Value, b: &Value, total: bool, depth: usize) -> Result<Option<Option<Ordering>>, TooDeep> {
    Ok(match compare_at(a, b, total, depth + 1)? {
        Some(Ordering::Equal) => None,
        other => Some(other),
    })
}

fn compare_seq(xs: &[Value], ys: &[Value], total: bool, depth: usize) -> Result<Option<Ordering>, TooDeep> {
    for (x, y) in xs.iter().zip(ys) {
        if let Some(o) = first_unequal(x, y, total, depth)? {
            return Ok(o);
        }
    }
    Ok(Some(xs.len().cmp(&ys.len())))
}

/// Structural comparison (DESIGN.md §6.3.2). Numbers numerically,
/// `false < true`, strings bytewise (= by Unicode scalar values), sequences
/// lexicographically, constructors by tag then fields, records by sorted
/// labels. Law Zero (Tool-of-Thought v0.2a): Floats compare by the same
/// NumPy total order as `cmp` (`-0.0 == 0.0`, every `NaN` equals every
/// `NaN` and sorts last), so `==`/`<` agree with `Ord::cmp`. Functions and
/// continuations are unordered (`None`). Values nested past
/// [`MAX_VALUE_DEPTH`] compare as unordered; [`compare_checked`] reports them.
pub fn compare(a: &Value, b: &Value, total: bool) -> Option<Ordering> {
    compare_checked(a, b, total).unwrap_or(None)
}

/// [`compare`], failing on values nested past [`MAX_VALUE_DEPTH`].
pub fn compare_checked(a: &Value, b: &Value, total: bool) -> Result<Option<Ordering>, TooDeep> {
    compare_at(a, b, total, 0)
}

fn compare_at(a: &Value, b: &Value, total: bool, depth: usize) -> Result<Option<Ordering>, TooDeep> {
    if depth > MAX_VALUE_DEPTH {
        return Err(TooDeep);
    }
    let (mut a, mut b) = (a, b);
    loop {
        match (a, b) {
            (Value::Int(x), Value::Int(y)) => return Ok(Some(x.cmp(y))),
            (Value::Float(x), Value::Float(y)) => return Ok(Some(numpy_cmp(*x, *y))),
            (Value::U64(x), Value::U64(y)) => return Ok(Some(x.cmp(y))),
            (Value::F32(x), Value::F32(y)) => return Ok(Some(numpy_cmp(*x as f64, *y as f64))),
            (Value::Bool(x), Value::Bool(y)) => return Ok(Some(x.cmp(y))),
            (Value::Tensor(x), Value::Tensor(y)) => return Ok(Some(x.as_ref().cmp(y.as_ref()))),
            (Value::Unit, Value::Unit) => return Ok(Some(Ordering::Equal)),
            (Value::Str(x), Value::Str(y)) => return Ok(Some(x.as_bytes().cmp(y.as_bytes()))),
            (Value::Bytes(x), Value::Bytes(y)) => return Ok(Some(x.as_ref().cmp(y.as_ref()))),
            (Value::Tuple(xs), Value::Tuple(ys)) => return compare_seq(xs, ys, total, depth),
            (Value::Array(xs), Value::Array(ys)) => return compare_seq(xs, ys, total, depth),
            (Value::Record(xs), Value::Record(ys)) => {
                for ((_, x), (_, y)) in xs.iter().zip(ys.iter()) {
                    if let Some(o) = first_unequal(x, y, total, depth)? {
                        return Ok(o);
                    }
                }
                return Ok(Some(xs.len().cmp(&ys.len())));
            }
            (Value::Ctor(_, t1, f1), Value::Ctor(_, t2, f2)) => {
                if t1 != t2 {
                    return Ok(Some(t1.cmp(t2)));
                }
                let n = f1.len();
                if n == 0 || f2.len() != n {
                    return compare_seq(f1, f2, total, depth);
                }
                for i in 0..n - 1 {
                    if let Some(o) = first_unequal(&f1[i], &f2[i], total, depth)? {
                        return Ok(o);
                    }
                }
                // Loop on the last field instead of recursing (long lists).
                a = &f1[n - 1];
                b = &f2[n - 1];
            }
            _ => return Ok(None),
        }
    }
}

thread_local! {
    /// Program types that `Show` renders specially (`Dict`, `SortedDict`,
    /// `Set`).
    static COLLECTIONS: std::cell::RefCell<Vec<(TypeIdx, &'static str)>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub(crate) fn collection_kind(t: TypeIdx) -> Option<&'static str> {
    COLLECTIONS.with(|c| c.borrow().iter().find(|(i, _)| *i == t).map(|(_, k)| *k))
}

/// Register the `std::dict` collection types of `prog` for this thread.
pub(super) fn register_collections(prog: &Program) {
    let mut kinds = Vec::new();
    for t in &prog.types {
        if !t.is_std {
            continue;
        }
        let kind = match t.name.as_str() {
            "Dict" => "Dict",
            "Set" => "Set",
            "SortedDict" => "SortedDict",
            _ => continue,
        };
        // Only the prelude's opaque representation (one ctor, one array).
        if t.ctors.len() != 1 || t.ctors[0].fields.len() != 1 || !t.ctors[0].name.ends_with("Repr") {
            continue;
        }
        kinds.push((t.id, kind));
    }
    COLLECTIONS.with(|c| *c.borrow_mut() = kinds);
}

/// The NumPy total order on floats: IEEE order except that `-0.0 == 0.0`
/// and `NaN` (any payload) equals itself and sorts after everything.
pub fn numpy_cmp(x: f64, y: f64) -> Ordering {
    match (x.is_nan(), y.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        _ => x.partial_cmp(&y).unwrap_or(Ordering::Equal),
    }
}

/// The NumPy total order used for `Dict`/`SortedDict` keys: IEEE order on
/// numbers except that `-0.0 == 0.0` and `NaN` (any payload) equals itself
/// and sorts after everything; structural elsewhere. Fails on values nested
/// past [`MAX_VALUE_DEPTH`].
pub fn key_cmp_checked(a: &Value, b: &Value) -> Result<Ordering, TooDeep> {
    key_cmp_at(a, b, 0)
}

fn key_cmp_at(a: &Value, b: &Value, depth: usize) -> Result<Ordering, TooDeep> {
    if depth > MAX_VALUE_DEPTH {
        return Err(TooDeep);
    }
    let f = numpy_cmp;
    let seq = |xs: &[Value], ys: &[Value]| -> Result<Ordering, TooDeep> {
        for (x, y) in xs.iter().zip(ys.iter()) {
            let o = key_cmp_at(x, y, depth + 1)?;
            if o != Ordering::Equal {
                return Ok(o);
            }
        }
        Ok(xs.len().cmp(&ys.len()))
    };
    let (mut a, mut b) = (a, b);
    loop {
        return match (a, b) {
            (Value::Float(x), Value::Float(y)) => Ok(f(*x, *y)),
            (Value::F32(x), Value::F32(y)) => Ok(f(*x as f64, *y as f64)),
            (Value::Ctor(_, t1, _), Value::Ctor(_, t2, _)) if t1 != t2 => Ok(t1.cmp(t2)),
            (Value::Ctor(_, _, xs), Value::Ctor(_, _, ys)) if !xs.is_empty() && xs.len() == ys.len() => {
                let n = xs.len();
                let o = seq(&xs[..n - 1], &ys[..n - 1])?;
                if o != Ordering::Equal {
                    return Ok(o);
                }
                // Loop on the last field instead of recursing (long lists).
                a = &xs[n - 1];
                b = &ys[n - 1];
                continue;
            }
            (Value::Tuple(xs), Value::Tuple(ys)) | (Value::Ctor(_, _, xs), Value::Ctor(_, _, ys)) => seq(xs, ys),
            (Value::Array(xs), Value::Array(ys)) => seq(xs, ys),
            (Value::Record(xs), Value::Record(ys)) => {
                for ((_, x), (_, y)) in xs.iter().zip(ys.iter()) {
                    let o = key_cmp_at(x, y, depth + 1)?;
                    if o != Ordering::Equal {
                        return Ok(o);
                    }
                }
                Ok(xs.len().cmp(&ys.len()))
            }
            // v0.4-rc2 (Fable B9): two closures are never silently equal.
            // They are the same value only when they run the same code over
            // equal captures (extensionally equal); otherwise they order by
            // code, then captures, so an executable law whose sides return
            // different functions is observed as different. v0.4-rc3 (Astra
            // M8): "the same code" is the code's class (alpha-equivalent
            // lambda bodies), not the lambda site.
            (Value::Closure(x), Value::Closure(y)) => {
                if std::ptr::eq(Rc::as_ptr(x) as *const u8, Rc::as_ptr(y) as *const u8) {
                    return Ok(Ordering::Equal);
                }
                match x.class.cmp(&y.class) {
                    Ordering::Equal => {
                        for (cx, cy) in x.captures.iter().zip(y.captures.iter()) {
                            let o = key_cmp_at(cx, cy, depth + 1)?;
                            if o != Ordering::Equal {
                                return Ok(o);
                            }
                        }
                        Ok(x.captures.len().cmp(&y.captures.len()))
                    }
                    o => Ok(o),
                }
            }
            // A continuation is equal only to itself.
            (Value::Cont(x), Value::Cont(y)) => Ok((Rc::as_ptr(x) as *const u8 as usize).cmp(&(Rc::as_ptr(y) as *const u8 as usize))),
            _ => Ok(compare_at(a, b, true, depth)?.unwrap_or(Ordering::Equal)),
        };
    }
}

/// v0.8 `Show` for a tensor: `tensor(x)` at rank 0, otherwise nested
/// row-major brackets, `tensor([[1.0, 2.0], [3.0, 4.0]])`; elements as their
/// scalar `Show` (`F32`/`BF16`/`F16` as `F32`).
pub fn show_tensor(out: &mut String, t: &crate::tensor::TensorVal) {
    use crate::tensor::DType;
    let shape = t.shape().to_vec();
    let flat = t.to_f64_vec();
    let elem = |out: &mut String, i: usize| match t.dtype() {
        DType::F64 => out.push_str(&show_float(flat[i])),
        DType::F32 | DType::BF16 | DType::F16 => out.push_str(&format!("{:?}", flat[i] as f32)),
        DType::I64 | DType::I32 => out.push_str(&t.i64_data().map(|d| d[i]).unwrap_or(0).to_string()),
        DType::Bool => out.push_str(if flat[i] != 0.0 { "true" } else { "false" }),
    };
    out.push_str("tensor(");
    if shape.is_empty() {
        elem(out, 0);
    } else {
        fn rec(out: &mut String, shape: &[usize], base: usize, elem: &dyn Fn(&mut String, usize)) {
            out.push('[');
            let inner: usize = shape[1..].iter().product();
            for i in 0..shape[0] {
                if i > 0 {
                    out.push_str(", ");
                }
                if shape.len() == 1 {
                    elem(out, base + i);
                } else {
                    rec(out, &shape[1..], base + i * inner, elem);
                }
            }
            out.push(']');
        }
        rec(out, &shape, 0, &elem);
    }
    out.push(')');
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
/// v1.2 `show` of a `Bytes` value: `b"..."` with printable ASCII as is
/// (`"` and `\\` escaped) and every other byte as `\xHH` (the native
/// runtime prints the same text).
pub fn show_bytes(b: &[u8]) -> String {
    let mut out = String::with_capacity(b.len() + 3);
    out.push_str("b\"");
    for &x in b {
        match x {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            0x20..=0x7e => out.push(x as char),
            _ => out.push_str(&format!("\\x{:02x}", x)),
        }
    }
    out.push('"');
    out
}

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
                Value::Prompt(_) | Value::Shared(_) => out.push_str("<handle>"),
                Value::Shown(s) => out.push_str(s),
                Value::Dir(_) => out.push_str("<dir>"),
                Value::Bytes(b) => out.push_str(&show_bytes(b)),
                Value::Tensor(t) => show_tensor(&mut out, t),
                Value::Traced(_) => out.push_str("<traced>"),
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
                        _ => {
                            out.push_str("Set([");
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
                    work.push(W::S(crate::fmt::tuple_end(xs.len())));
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
        IrType::Never => "Never".into(),
        IrType::Array(t) => format!("Array[{}]", type_name(prog, t)),
        IrType::Tuple(ts) => format!("({}{}", list(ts), crate::fmt::tuple_end(ts.len())),
        IrType::Record(fs) => format!("{{{}}}", fs.iter().map(|(n, t)| format!("{}: {}", n, type_name(prog, t))).collect::<Vec<_>>().join(", ")),
        IrType::OpenRecord(fs, i) => {
            let fields = fs.iter().map(|(n, t)| format!("{}: {}", n, type_name(prog, t))).collect::<Vec<_>>().join(", ");
            if fields.is_empty() { format!("{{| t{}}}", i) } else { format!("{{{} | t{}}}", fields, i) }
        }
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
        IrType::IndexSet(n, v) if **v == IrType::Int => if *n < 0 { "Fin[?]".into() } else { format!("Fin[{}]", n) },
        IrType::IndexSet(_, v) => type_name(prog, v),
        IrType::Dtype(crate::tensor::DType::F64) => "Float".into(),
        IrType::Dtype(crate::tensor::DType::I64) => "Int".into(),
        IrType::Dtype(d) => d.name().into(),
        IrType::Cap(e) => format!("Cap[{}]", prog.effects.get(e.index()).map(|e| e.name.as_str()).unwrap_or("?")),
        other => other.to_string(),
    }
}
