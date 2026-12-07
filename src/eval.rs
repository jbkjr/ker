//! Reference evaluator over the frozen Core IR — Ker's semantic oracle.
//!
//! The evaluator runs a [`Program`] directly. It is a small-step abstract
//! machine with an explicit continuation stack, not a recursive interpreter,
//! so effect handlers get their formal *deep* semantics:
//!
//! * The machine state is the current activation (function, locals, and
//!   whether the current expression is in tail position) plus a stack of
//!   frames. A `Let` frame says what to do with the value of a pending call
//!   or nested expression; a `Handler` frame is the delimiter installed by
//!   `handle`, carrying a fresh prompt id, the evaluated clause closures and
//!   the handler state.
//! * `perform` finds the innermost handler frame for its effect, moves every
//!   frame from the top of the stack down to and including that handler into
//!   a continuation value, and runs the clause on the remaining stack — that
//!   is, *outside* the handler, so operations performed by a clause reach the
//!   enclosing handlers. `resume(k, v[, s])` pushes the captured frames back
//!   (reinstalling the handler, with the new state for stateful handlers) and
//!   returns `v` into them. A continuation can be resumed zero, one or many
//!   times; each resume copies the captured frames, except that a
//!   continuation at its last use is moved, so one-shot handlers copy nothing.
//! * When the handled computation returns normally its handler frame is
//!   popped and the `return` clause (if any) runs with the value (and the
//!   final state).
//! * Calls in tail position replace the current activation, so loops written
//!   as tail recursion (and tail-resumptive handlers) run in constant stack.
//!
//! A liveness pre-pass marks the last use of each local; such values are
//! moved out of the activation instead of copied, so `push`, `xs[i] = v`
//! and `dict::insert` on a uniquely referenced collection update it in place (the
//! observable semantics stay purely functional).
//!
//! Builtins follow DESIGN.md §6.3 exactly (`Show` is Rust's `{:?}` for
//! `Float`; `Compare` is structural with IEEE NaN at the leaves; `Dict` and
//! `SortedDict` keys use the NumPy total order (`key_cmp`); checked `Int` arithmetic). Runtime errors carry
//! a [`TrapCategory`] (§6.4) shared with the native back end:
//!
//! | category | codes |
//! |---|---|
//! | `arithmetic` | `E_TRAP_OVERFLOW`, `E_TRAP_DIV_ZERO` |
//! | `bounds` | `E_TRAP_BOUNDS` (array index, string slice, `dot`, `range`, `rand_int`), `E_TRAP_SHIFT` |
//! | `conversion` | `E_TRAP_CONVERSION` (`to_int` of NaN / out of range) |
//! | `contract:requires` … `contract:decreases` | `E_CONTRACT_REQUIRES`, `E_CONTRACT_ENSURES`, `E_CONTRACT_ASSERT`, `E_CONTRACT_DECREASES` |
//! | `hole` | `E_HOLE` |
//! | `unhandled-effect` | `E_UNHANDLED_EFFECT` |
//! | `io` | `E_IO` (a failed `Stdin` read; file-system failures are `Err(IoError)` values, never traps) |
//! | `key` | `E_KEY_NOT_FOUND` (`d[k]` of a missing `Dict`/`SortedDict` key) |
//! | `continuation` | `E_ONESHOT_VIOLATED`, `E_PROMPT_EXITED` |
//! | `internal` | `E_TRAP` (IR `Trap`), `E_TRAP_INTERNAL`, `E_NO_MAIN`, `E_PROP_GEN` |
//!
//! Builtin traps carry the source and span of the enclosing IR function (the
//! IR records no finer location for primitives); contract traps carry the
//! contract's blame span; holes and `Trap`s carry their own spans.
//!
//! Host effects (`Stdout`, `Stderr`, `Stdin`, `ReadFS`, `WriteFS`, `Clock`,
//! `Rand`, `RuntimeStats`) that no handler intercepts
//! go to a [`HostEnv`]: [`StdHost`] uses the real process, [`CaptureHost`] is
//! an in-memory double for tests and hermetic runs.
//!
//! [`run_tests`] runs every `test` and `prop`: properties use seeded,
//! size-bounded generation (recursive data types terminate), deterministic
//! shrinking and report a replay command.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fmt;
use std::rc::Rc;

use crate::core_ir::*;
use crate::json::Json;
use crate::span::{SourceMap, Span};

/// Stack size of the evaluation thread. The machine itself is iterative, but
/// dropping, comparing and rendering deeply nested values recurses.
const EVAL_STACK_BYTES: usize = 512 << 20;

/// Default number of samples per `prop`.
pub const DEFAULT_SAMPLES: u32 = 100;
/// Default property-testing seed.
pub const DEFAULT_SEED: u64 = 42;

// ===========================================================================
// Values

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

/// A directory capability: read-only or writable, confined beneath its root
/// by [`crate::os_fs`] (no `..`, no symlinks, no mount crossings).
pub enum DirValue {
    Read(crate::os_fs::ReadDir),
    Write(crate::os_fs::WriteDir),
}

impl fmt::Debug for DirValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DirValue::Read(_) => write!(f, "<ReadDir>"),
            DirValue::Write(_) => write!(f, "<WriteDir>"),
        }
    }
}

/// The life cycle of a continuation, tracked explicitly (never inferred
/// from `Rc` counts, so an aliased one-shot continuation can't be resumed
/// twice).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContState {
    /// Not resumed yet.
    Live,
    /// Resumed (a one-shot continuation can't be resumed again).
    Used,
    /// Its handler was left without resuming it (`finally` ran): its
    /// prompt no longer exists.
    Unwound,
}

/// A captured delimited continuation: the frames from a `perform` up to and
/// including the handler that caught it.
pub struct ContValue<'p> {
    frames: std::cell::RefCell<Vec<Frame<'p>>>,
    /// May be resumed more than once (the operation is `multi`).
    multi: bool,
    state: std::cell::Cell<ContState>,
}

impl fmt::Debug for ContValue<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<continuation of {} frames, {:?}>", self.frames.borrow().len(), self.state.get())
    }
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

fn is_unordered(t: TypeIdx) -> bool {
    UNORDERED.with(|u| u.borrow().contains(&t))
}

fn collection_kind(t: TypeIdx) -> Option<&'static str> {
    COLLECTIONS.with(|c| c.borrow().iter().find(|(i, _)| *i == t).map(|(_, k)| *k))
}

/// Register the `std::dict` collection types of `prog` for this thread.
fn register_collections(prog: &Program) {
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

/// Format a `U64` above `i64::MAX` with a Python format spec (the integer
/// rules of `fmt_spec::format_value`, on the unsigned magnitude).
fn format_wide_u64(n: u64, spec_str: &str) -> Result<String, String> {
    use crate::fmt_spec::{Align, Sign};
    let spec = crate::fmt_spec::parse_format_spec(spec_str)?;
    if let Some('f' | 'e' | 'E' | 'g' | 'G' | '%') = spec.ty {
        return crate::fmt_spec::format_value(crate::fmt_spec::FmtVal::Float(n as f64), spec_str);
    }
    if spec.precision.is_some() {
        return Err("precision not allowed on integer format".into());
    }
    let ty = spec.ty.unwrap_or('d');
    let (base, raw, group_len) = match ty {
        'd' => ("", format!("{n}"), 3),
        'x' => (if spec.alt { "0x" } else { "" }, format!("{n:x}"), 4),
        'X' => (if spec.alt { "0X" } else { "" }, format!("{n:X}"), 4),
        'b' => (if spec.alt { "0b" } else { "" }, format!("{n:b}"), 4),
        'o' => (if spec.alt { "0o" } else { "" }, format!("{n:o}"), 4),
        _ => return Err(format!("format type `{ty}` not supported for Int")),
    };
    let digits = match spec.grouping {
        Some(',') if ty != 'd' => return Err("`,` grouping is only valid for decimal formats".into()),
        Some(sep) => {
            let lead = raw.len() % group_len;
            let mut out = String::from(&raw[..lead]);
            for (i, chunk) in raw.as_bytes()[lead..].chunks(group_len).enumerate() {
                if lead > 0 || i > 0 {
                    out.push(sep);
                }
                out.push_str(std::str::from_utf8(chunk).unwrap_or_default());
            }
            out
        }
        None => raw,
    };
    let sign = match spec.sign {
        Some(Sign::Plus) => "+",
        Some(Sign::Space) => " ",
        _ => "",
    };
    let body = format!("{sign}{base}{digits}");
    let pad = spec.width.unwrap_or(0).saturating_sub(body.chars().count());
    if pad == 0 {
        return Ok(body);
    }
    if spec.zero_pad && spec.align.is_none() && spec.fill.is_none() {
        return Ok(format!("{sign}{base}{}{digits}", "0".repeat(pad)));
    }
    let fill = spec.fill.unwrap_or(' ').to_string();
    Ok(match spec.align.unwrap_or(Align::Right) {
        Align::Left => format!("{body}{}", fill.repeat(pad)),
        Align::Right => format!("{}{body}", fill.repeat(pad)),
        Align::Center => format!("{}{body}{}", fill.repeat(pad / 2), fill.repeat(pad - pad / 2)),
    })
}

// ===========================================================================
// Errors

/// The message prefix of the IR `Trap` that `d[k]` lowers to for a missing
/// key (category `key`, code `E_KEY_NOT_FOUND`).
pub const KEY_ERROR_PREFIX: &str = "KeyError:";

/// Runtime trap categories shared by both back ends (DESIGN.md §6.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrapCategory {
    /// Integer overflow, division by zero.
    Arithmetic,
    /// Array index, string slice, shift amount, length mismatch.
    Bounds,
    /// `to_int` of NaN or an out-of-range Float.
    Conversion,
    /// A failed `requires` / `ensures` / `assert` / `decreases`.
    Contract(ContractKind),
    /// A typed hole was reached.
    Hole,
    /// An operation with no handler (impossible in checked programs).
    UnhandledEffect,
    /// A host file-system operation failed.
    Io,
    /// A `Dict`/`SortedDict` lookup `d[k]` of a key that is not present.
    Key,
    /// A continuation misuse: a one-shot continuation resumed twice, or a
    /// continuation resumed after its handler was left.
    Continuation,
    /// An IR `Trap` (unreachable code) or an evaluator invariant violation.
    Internal,
}

impl TrapCategory {
    pub fn as_str(self) -> &'static str {
        match self {
            TrapCategory::Arithmetic => "arithmetic",
            TrapCategory::Bounds => "bounds",
            TrapCategory::Conversion => "conversion",
            TrapCategory::Contract(ContractKind::Requires) => "contract:requires",
            TrapCategory::Contract(ContractKind::Ensures) => "contract:ensures",
            TrapCategory::Contract(ContractKind::Assert) => "contract:assert",
            TrapCategory::Contract(ContractKind::Decreases) => "contract:decreases",
            TrapCategory::Contract(ContractKind::Invariant) => "contract:invariant",
            TrapCategory::Continuation => "continuation",
            TrapCategory::Hole => "hole",
            TrapCategory::UnhandledEffect => "unhandled-effect",
            TrapCategory::Io => "io",
            TrapCategory::Key => "key",
            TrapCategory::Internal => "internal",
        }
    }

    fn title(self) -> String {
        match self {
            TrapCategory::Arithmetic => "RUNTIME ERROR: ARITHMETIC".into(),
            TrapCategory::Bounds => "RUNTIME ERROR: OUT OF BOUNDS".into(),
            TrapCategory::Conversion => "RUNTIME ERROR: CONVERSION".into(),
            TrapCategory::Contract(k) => format!("CONTRACT FAILED: {}", k.as_str().to_uppercase()),
            TrapCategory::Hole => "TYPED HOLE REACHED".into(),
            TrapCategory::UnhandledEffect => "UNHANDLED EFFECT".into(),
            TrapCategory::Io => "RUNTIME ERROR: I/O".into(),
            TrapCategory::Key => "RUNTIME ERROR: KEY NOT FOUND".into(),
            TrapCategory::Continuation => "RUNTIME ERROR: CONTINUATION".into(),
            TrapCategory::Internal => "RUNTIME ERROR".into(),
        }
    }

    fn hint(self) -> Option<&'static str> {
        match self {
            TrapCategory::Contract(ContractKind::Requires) => Some("A caller passed arguments that break this precondition; check the call site."),
            TrapCategory::Contract(ContractKind::Ensures) => Some("This function returned a value that breaks its own postcondition."),
            TrapCategory::Contract(ContractKind::Decreases) => Some("A recursive call did not make the termination measure smaller (or it went negative)."),
            TrapCategory::Hole => Some("Fill the hole; `ker check` lists ranked candidates for it."),
            TrapCategory::Key => Some("Use `dict::get` (an `Option`) or `dict::get_or` when the key may be absent."),
            TrapCategory::Arithmetic => Some("Int arithmetic is checked. Use `wrapping_add`/`wrapping_mul` for modular arithmetic, or test the divisor first."),
            _ => None,
        }
    }
}

impl fmt::Display for TrapCategory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A runtime failure: a trap, a failed contract, a reached hole, ...
#[derive(Clone, Debug, PartialEq)]
pub struct EvalError {
    pub category: TrapCategory,
    pub code: String,
    pub message: String,
    /// Index into [`Program::sources`] (equal to the checker's `SourceId`).
    pub source: Option<u32>,
    pub span: Option<Span>,
    /// A `Throw` that no handler caught (`main` let an error escape): a
    /// program failure (exit code 1), not a trap (exit code 3).
    pub is_unhandled_throw: bool,
}

impl EvalError {
    pub fn new(category: TrapCategory, code: &str, message: impl Into<String>) -> EvalError {
        EvalError { category, code: code.to_string(), message: message.into(), source: None, span: None, is_unhandled_throw: false }
    }

    /// The process exit code for this failure: `1` for an uncaught `Throw`
    /// (an error the program reported), `3` for a trap.
    pub fn exit_code(&self) -> i32 {
        if self.is_unhandled_throw {
            1
        } else {
            3
        }
    }

    /// `file:line:col` (or just the file) for this error.
    pub fn location(&self, prog_sources: &[String], sources: Option<&SourceMap>) -> Option<String> {
        let src = self.source?;
        let name = prog_sources.get(src as usize).cloned().unwrap_or_else(|| format!("<source {}>", src));
        match (sources.and_then(|sm| sm.files().get(src as usize)), self.span) {
            (Some(file), Some(span)) => {
                let lc = file.line_col(span.start);
                Some(format!("{}:{}:{}", file.name, lc.line, lc.col))
            }
            _ => Some(name),
        }
    }

    /// Plain-English rendering, with a source snippet when `sources` is given.
    pub fn render(&self, prog_sources: &[String], sources: Option<&SourceMap>) -> String {
        let mut out = String::new();
        let header = format!("-- {} ", self.category.title());
        let loc = self.location(prog_sources, sources).map(|l| format!(" {}", crate::diag::escape_controls(&l))).unwrap_or_default();
        let dashes = 72usize.saturating_sub(header.len() + loc.len()).max(3);
        out.push_str(&header);
        out.push_str(&"-".repeat(dashes));
        out.push_str(&loc);
        out.push_str("\n\n");
        out.push_str(&self.message);
        out.push('\n');
        if let (Some(src), Some(span), Some(sm)) = (self.source, self.span, sources) {
            if let Some(file) = sm.files().get(src as usize) {
                out.push('\n');
                out.push_str(&crate::diag::render_snippet(file, span));
            }
        }
        if let Some(h) = self.category.hint() {
            out.push_str(&format!("\nhint: {}\n", h));
        }
        out.push_str(&format!("\n(trap category: {}, code: {})\n", self.category, self.code));
        out
    }

    pub fn to_json(&self, prog_sources: &[String], sources: Option<&SourceMap>) -> Json {
        let file = self.source.map(|s| prog_sources.get(s as usize).cloned().unwrap_or_default());
        let span = match (self.source, self.span) {
            (Some(src), Some(span)) => {
                let mut o = Json::obj().with("start", span.start).with("end", span.end);
                if let Some(f) = sources.and_then(|sm| sm.files().get(src as usize)) {
                    let a = f.line_col(span.start);
                    let b = f.line_col(span.end);
                    o = o.with("line", a.line).with("col", a.col).with("end_line", b.line).with("end_col", b.col);
                }
                o
            }
            _ => Json::Null,
        };
        Json::obj().with("category", self.category.as_str()).with("code", self.code.as_str()).with("message", self.message.as_str()).with("file", file).with("span", span)
    }
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} [{}]: {}", self.code, self.category, self.message)
    }
}

impl std::error::Error for EvalError {}

// ===========================================================================
// Host environment

/// Evaluator counters, reported by `RuntimeStats.bench_report_stats`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EvalStats {
    /// Machine steps (IR expressions evaluated).
    pub steps: u64,
    pub calls: u64,
    /// Heap values built (constructors with fields, tuples, records, arrays, closures).
    pub allocs: u64,
    pub performs: u64,
    pub resumes: u64,
    pub handlers: u64,
}

impl EvalStats {
    fn since(&self, mark: &EvalStats) -> EvalStats {
        EvalStats {
            steps: self.steps - mark.steps,
            calls: self.calls - mark.calls,
            allocs: self.allocs - mark.allocs,
            performs: self.performs - mark.performs,
            resumes: self.resumes - mark.resumes,
            handlers: self.handlers - mark.handlers,
        }
    }

    /// One line: `[stats label] mode=eval steps=… calls=… …`.
    pub fn report_line(&self, label: &str) -> String {
        format!(
            "[stats {}] mode=eval (reference evaluator; reuse counters need --native) steps={} calls={} allocs={} performs={} resumes={} handlers={}",
            label, self.steps, self.calls, self.allocs, self.performs, self.resumes, self.handlers
        )
    }
}

/// The `std::IoErrorKind` of a failed file operation (constructor tags in
/// declaration order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IoKind {
    NotFound,
    PermissionDenied,
    PathEscape,
    AlreadyExists,
    InvalidInput,
    Other,
}

impl IoKind {
    pub fn name(self) -> &'static str {
        match self {
            IoKind::NotFound => "NotFound",
            IoKind::PermissionDenied => "PermissionDenied",
            IoKind::PathEscape => "PathEscape",
            IoKind::AlreadyExists => "AlreadyExists",
            IoKind::InvalidInput => "InvalidInput",
            IoKind::Other => "Other",
        }
    }

    fn tag(self) -> u32 {
        self as u32
    }
}

/// A failed host file operation, surfaced to the program as `Err(IoError)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostIoError {
    pub kind: IoKind,
    pub message: String,
}

impl HostIoError {
    pub fn from_io(e: &std::io::Error, message: String) -> HostIoError {
        use std::io::ErrorKind as K;
        let kind = match e.kind() {
            K::NotFound => IoKind::NotFound,
            K::PermissionDenied => IoKind::PermissionDenied,
            K::AlreadyExists => IoKind::AlreadyExists,
            K::InvalidInput | K::InvalidData => IoKind::InvalidInput,
            _ => IoKind::Other,
        };
        HostIoError { kind, message }
    }

    /// A confined-directory failure on `path`: a path that leaves the
    /// directory (`..`, an absolute path, a symlink or mount crossing) is
    /// `PathEscape`.
    pub fn from_os_fs(e: &crate::os_fs::OsFsError, path: &str) -> HostIoError {
        use crate::os_fs::OsFsErrorKind as K;
        let kind = match e.kind {
            K::InvalidPath if path.starts_with('/') || path.split('/').any(|c| c == "..") => IoKind::PathEscape,
            K::SymlinkEscape | K::MountCrossing => IoKind::PathEscape,
            K::InvalidPath => IoKind::InvalidInput,
            K::NotFound => IoKind::NotFound,
            K::PermissionDenied => IoKind::PermissionDenied,
            K::AlreadyExists => IoKind::AlreadyExists,
            K::IsDirectory | K::NotDirectory | K::Unsupported | K::Other(_) => IoKind::Other,
        };
        HostIoError { kind, message: e.message.clone() }
    }
}

/// The world outside the program: what unhandled host operations do.
pub trait HostEnv: Send {
    fn println(&mut self, s: &str);
    fn print(&mut self, s: &str);
    /// Text for standard error (`Stderr.eprint`; `eprintln` adds the
    /// newline). Defaults to the process's standard error.
    fn eprint(&mut self, s: &str) {
        use std::io::Write;
        let _ = write!(std::io::stderr().lock(), "{}", s);
    }
    /// One line of input without its terminator (`\n`, and one `\r` before
    /// it or before end of input), or an error for unreadable or non-UTF-8
    /// input (the evaluator traps on it, like the native runtime).
    fn read_line(&mut self) -> Result<String, String>;
    fn bench_reset_stats(&mut self) {}
    /// `stats` counts from the last `bench_reset_stats` (or program start).
    fn bench_report_stats(&mut self, label: &str, stats: &EvalStats);
    /// A failure becomes the program's `Err(IoError)` (never a trap).
    fn read_file(&mut self, path: &str) -> Result<String, HostIoError>;
    fn write_file(&mut self, path: &str, content: &str) -> Result<(), HostIoError>;
    fn now_ms(&mut self) -> i64;
    /// Uniform in `[0, 1)`.
    fn uniform(&mut self) -> f64;
    /// Uniform in `[lo, hi]` (`lo <= hi` is checked by the evaluator).
    fn rand_int(&mut self, lo: i64, hi: i64) -> i64;
}

/// SplitMix64: the generator behind host randomness and property tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitMix64(pub u64);

impl SplitMix64 {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Uniform in `[0, n)` (`0` when `n == 0`).
    pub fn below(&mut self, n: u64) -> u64 {
        if n == 0 {
            0
        } else {
            self.next_u64() % n
        }
    }

    /// Uniform in `[lo, hi]`.
    pub fn range_i64(&mut self, lo: i64, hi: i64) -> i64 {
        if lo >= hi {
            return lo;
        }
        let span = (hi as i128 - lo as i128 + 1) as u128;
        if span > u64::MAX as u128 {
            return self.next_u64() as i64;
        }
        (lo as i128 + (self.next_u64() as u128 % span) as i128) as i64
    }
}

/// The real process: stdout, stdin, the file system, the wall clock and a
/// time-seeded generator. Stats lines go to stderr.
pub struct StdHost {
    rng: SplitMix64,
}

impl StdHost {
    pub fn new() -> StdHost {
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0);
        StdHost { rng: SplitMix64(nanos ^ ((std::process::id() as u64) << 32)) }
    }
}

impl Default for StdHost {
    fn default() -> Self {
        StdHost::new()
    }
}

impl HostEnv for StdHost {
    fn println(&mut self, s: &str) {
        use std::io::Write;
        let out = std::io::stdout();
        let mut l = out.lock();
        let _ = writeln!(l, "{}", s);
    }

    fn print(&mut self, s: &str) {
        use std::io::Write;
        let out = std::io::stdout();
        let mut l = out.lock();
        let _ = write!(l, "{}", s);
        let _ = l.flush();
    }

    fn read_line(&mut self) -> Result<String, String> {
        use std::io::{BufRead, Write};
        let _ = std::io::stdout().flush();
        // Review F10: raw bytes up to `\n`, validated as UTF-8 (never lossily
        // dropped), with the same terminator rule as the native runtime.
        let mut buf = Vec::new();
        std::io::stdin().lock().read_until(b'\n', &mut buf).map_err(|e| format!("read_line: {}", e))?;
        line_from_bytes(buf)
    }

    fn bench_report_stats(&mut self, label: &str, stats: &EvalStats) {
        eprintln!("{}", stats.report_line(label));
    }

    fn read_file(&mut self, path: &str) -> Result<String, HostIoError> {
        std::fs::read_to_string(path).map_err(|e| HostIoError::from_io(&e, format!("cannot read: {}", e)))
    }

    fn write_file(&mut self, path: &str, content: &str) -> Result<(), HostIoError> {
        std::fs::write(path, content).map_err(|e| HostIoError::from_io(&e, format!("cannot write: {}", e)))
    }

    fn now_ms(&mut self) -> i64 {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as i64).unwrap_or(0)
    }

    fn uniform(&mut self) -> f64 {
        self.rng.next_f64()
    }

    fn rand_int(&mut self, lo: i64, hi: i64) -> i64 {
        self.rng.range_i64(lo, hi)
    }
}

/// A line read by `read_line`: drop the `\n` terminator and at most one
/// `\r` before it (or before end of input), then require UTF-8. Shared by
/// every host so the evaluator matches the native runtime byte for byte.
pub fn line_from_bytes(mut buf: Vec<u8>) -> Result<String, String> {
    if buf.last() == Some(&b'\n') {
        buf.pop();
    }
    if buf.last() == Some(&b'\r') {
        buf.pop();
    }
    String::from_utf8(buf).map_err(|_| "read_line: the input is not valid UTF-8".to_string())
}

/// An in-memory host: captured stdout, scripted stdin, a virtual file
/// system, a deterministic clock (advancing 1 ms per read) and a seeded
/// generator.
#[derive(Clone, Debug)]
pub struct CaptureHost {
    pub stdout: String,
    /// Text written through `Stderr`.
    pub stderr: String,
    /// Lines written by `bench_report_stats`.
    pub stats_log: Vec<String>,
    pub stdin: VecDeque<String>,
    pub files: BTreeMap<String, String>,
    pub clock_ms: i64,
    pub rng: SplitMix64,
}

impl CaptureHost {
    pub fn new() -> CaptureHost {
        CaptureHost { stdout: String::new(), stderr: String::new(), stats_log: Vec::new(), stdin: VecDeque::new(), files: BTreeMap::new(), clock_ms: 0, rng: SplitMix64(DEFAULT_SEED) }
    }

    pub fn with_stdin(lines: &[&str]) -> CaptureHost {
        let mut h = CaptureHost::new();
        h.stdin = lines.iter().map(|s| s.to_string()).collect();
        h
    }
}

impl Default for CaptureHost {
    fn default() -> Self {
        CaptureHost::new()
    }
}

impl HostEnv for CaptureHost {
    fn println(&mut self, s: &str) {
        self.stdout.push_str(s);
        self.stdout.push('\n');
    }

    fn print(&mut self, s: &str) {
        self.stdout.push_str(s);
    }

    fn eprint(&mut self, s: &str) {
        self.stderr.push_str(s);
    }

    fn read_line(&mut self) -> Result<String, String> {
        line_from_bytes(self.stdin.pop_front().unwrap_or_default().into_bytes())
    }

    fn bench_report_stats(&mut self, label: &str, stats: &EvalStats) {
        self.stats_log.push(stats.report_line(label));
    }

    fn read_file(&mut self, path: &str) -> Result<String, HostIoError> {
        self.files.get(path).cloned().ok_or_else(|| HostIoError { kind: IoKind::NotFound, message: "no such file".into() })
    }

    fn write_file(&mut self, path: &str, content: &str) -> Result<(), HostIoError> {
        self.files.insert(path.to_string(), content.to_string());
        Ok(())
    }

    fn now_ms(&mut self) -> i64 {
        let t = self.clock_ms;
        self.clock_ms += 1;
        t
    }

    fn uniform(&mut self) -> f64 {
        self.rng.next_f64()
    }

    fn rand_int(&mut self, lo: i64, hi: i64) -> i64 {
        self.rng.range_i64(lo, hi)
    }
}

// ===========================================================================
// Liveness: which locals die at each right-hand side (moved, not copied)

#[derive(Default)]
struct Moves {
    map: HashMap<usize, Vec<u32>>,
}

impl Moves {
    fn build(prog: &Program) -> Moves {
        let mut m = Moves::default();
        let empty = HashSet::new();
        for f in &prog.functions {
            live(&f.body, &empty, &mut m.map, &mut Vec::new());
        }
        m
    }

    fn get(&self, r: &IrRhs) -> Option<&[u32]> {
        self.map.get(&(r as *const IrRhs as usize)).map(|v| v.as_slice())
    }
}

fn atom_local(a: &Atom, out: &mut Vec<u32>) {
    if let Atom::Local(l) = a {
        out.push(l.0);
    }
}

/// Every local an rhs reads directly (with repetitions).
fn rhs_locals(r: &IrRhs, out: &mut Vec<u32>) {
    let all = |xs: &[Atom], out: &mut Vec<u32>| xs.iter().for_each(|a| atom_local(a, out));
    match r {
        IrRhs::Atom(a) | IrRhs::FieldGet { base: a, .. } | IrRhs::ContractCheck { cond: a, .. } | IrRhs::Assign { value: a, .. } | IrRhs::Break { value: a, .. } => atom_local(a, out),
        IrRhs::Construct { args, .. } | IrRhs::Tuple(args) | IrRhs::ArrayLit(args) | IrRhs::CallDirect { args, .. } | IrRhs::Builtin { args, .. } => all(args, out),
        IrRhs::Perform { args, target, .. } => {
            all(args, out);
            if let Some(t) = target {
                atom_local(t, out);
            }
        }
        IrRhs::Mask { body, .. } | IrRhs::Dup { body, .. } => rhs_locals(body, out),
        IrRhs::Loop { .. } | IrRhs::Continue { .. } => {}
        IrRhs::Record(fs) => fs.iter().for_each(|(_, a)| atom_local(a, out)),
        IrRhs::RecordUpdate { base, fields } => {
            atom_local(base, out);
            fields.iter().for_each(|(_, a)| atom_local(a, out));
        }
        IrRhs::MakeClosure { captures, .. } => all(captures, out),
        IrRhs::CallIndirect { callee, args } => {
            atom_local(callee, out);
            all(args, out);
        }
        IrRhs::Handle(h) => {
            if let Some((_, init)) = &h.state {
                atom_local(init, out);
            }
            if let Some(f) = &h.finally {
                all(&f.captures, out);
            }
            all(&h.body.captures, out);
            if let Some(r) = &h.ret {
                all(&r.captures, out);
            }
            for c in &h.clauses {
                all(&c.handler.captures, out);
            }
        }
        IrRhs::Resume { k, args } => {
            atom_local(k, out);
            all(args, out);
        }
        IrRhs::Expr(_) => {}
    }
}

/// Enclosing loops during liveness: id, live at the loop head, live after
/// the loop.
type LoopCx = Vec<(u32, HashSet<u32>, HashSet<u32>)>;

/// Live-variable analysis over one expression: returns the locals live on
/// entry and records, for each rhs, the locals it reads for the last time.
/// `Assign` kills its target; loops iterate to a fixpoint (a value read in
/// the next iteration is never moved out).
fn live(e: &IrExpr, after: &HashSet<u32>, out: &mut HashMap<usize, Vec<u32>>, cx: &mut LoopCx) -> HashSet<u32> {
    let mut chain: Vec<(LocalId, &IrRhs)> = Vec::new();
    let mut cur = e;
    while let IrExpr::Let { var, rhs, body, .. } = cur {
        chain.push((*var, rhs));
        cur = body;
    }
    let mut set: HashSet<u32> = match cur {
        IrExpr::Atom(a) => {
            let mut s = after.clone();
            if let Atom::Local(l) = a {
                s.insert(l.0);
            }
            s
        }
        IrExpr::Switch { scrut, arms, default, .. } => {
            let mut s = HashSet::new();
            if let Atom::Local(l) = scrut {
                s.insert(l.0);
            }
            for arm in arms {
                let mut a = live(&arm.body, after, out, cx);
                for (l, _) in &arm.bindings {
                    a.remove(&l.0);
                }
                s.extend(a);
            }
            if let Some(d) = default {
                s.extend(live(d, after, out, cx));
            }
            s
        }
        IrExpr::Trap { .. } | IrExpr::Hole { .. } => HashSet::new(),
        IrExpr::Let { .. } => unreachable!("let chains are unrolled above"),
    };
    for (var, rhs) in chain.into_iter().rev() {
        set.remove(&var.0);
        match rhs {
            IrRhs::Expr(inner) => {
                set = live(inner, &set, out, cx);
                continue;
            }
            IrRhs::Loop { id, body } => {
                let after_loop = set.clone();
                let mut head: HashSet<u32> = HashSet::new();
                loop {
                    cx.push((*id, head.clone(), after_loop.clone()));
                    let mut next = live(body, &head, out, cx);
                    cx.pop();
                    next.extend(head.iter().copied());
                    if next == head {
                        break;
                    }
                    head = next;
                }
                set = head;
                continue;
            }
            IrRhs::Break { id, .. } => {
                // What follows a `break` is dead; control goes past its loop.
                set = cx.iter().rev().find(|(l, _, _)| l == id).map(|(_, _, a)| a.clone()).unwrap_or_default();
            }
            IrRhs::Continue { id } => {
                set = cx.iter().rev().find(|(l, _, _)| l == id).map(|(_, h, _)| h.clone()).unwrap_or_default();
            }
            IrRhs::Assign { var: target, .. } => {
                set.remove(&target.0);
            }
            _ => {}
        }
        let mut uses = Vec::new();
        rhs_locals(rhs, &mut uses);
        let dead: Vec<u32> = uses.iter().copied().filter(|l| !set.contains(l) && uses.iter().filter(|x| *x == l).count() == 1).collect();
        // A masked call reads its operands through the inner rhs.
        let mut r = rhs;
        loop {
            let key = r as *const IrRhs as usize;
            if !dead.is_empty() {
                out.insert(key, dead.clone());
            } else {
                out.remove(&key);
            }
            match r {
                IrRhs::Mask { body, .. } | IrRhs::Dup { body, .. } => r = body,
                _ => break,
            }
        }
        set.extend(uses);
    }
    set
}

// ===========================================================================
// The machine

#[derive(Clone)]
enum Frame<'p> {
    /// When the pending call / nested expression returns `v`: bind it to
    /// `var` and continue with `body`. `env` is the suspended activation's
    /// locals; `None` means "the activation that is current when control
    /// returns here" (a nested non-tail expression of the same function).
    Let { var: LocalId, body: &'p IrExpr, env: Option<Vec<Value<'p>>>, func: FnId, tail: bool },
    /// A handler installation: the delimiter for `perform`.
    Handler(HandlerFrame<'p>),
    /// `let var = loop id { body } in after`, in the current activation:
    /// a value returned here finishes one iteration (start the next).
    Loop { id: u32, var: LocalId, body: &'p IrExpr, after: &'p IrExpr, tail: bool },
    /// Evidence: performs of this label from above skip one more handler.
    Mask(&'p EffectKey),
    /// Evidence: cancels one pending `Mask` skip of this label.
    Dup(&'p EffectKey),
    /// Running `finally` clauses: when the current one returns, run the
    /// next of `pending` (the last entry first), then `then`.
    Drain { pending: Vec<Fin<'p>>, then: Then<'p> },
    /// A clause that may abort a continuation holding `finally` clauses:
    /// when the clause returns and the continuation was never resumed, it
    /// is unwound (its `finally` clauses run, innermost first).
    ClauseEnd(Rc<ContValue<'p>>),
}

/// What to do after a drain of `finally` clauses.
#[derive(Clone)]
enum Then<'p> {
    Return(Value<'p>),
    Call(FnId, Vec<Value<'p>>),
}

/// A pending `finally`: the shared once-only clause and the handler state
/// it sees.
type Fin<'p> = (Rc<FinState<'p>>, Option<Value<'p>>);

/// A handler installation's `finally` clause. Shared by every copy of the
/// installation (multi-shot resumes), so it runs once per dynamic entry.
struct FinState<'p> {
    func: FnId,
    caps: Vec<Value<'p>>,
    done: std::cell::Cell<bool>,
}

#[derive(Clone)]
struct HandlerFrame<'p> {
    /// Fresh per installation, so nested installations of the same effect
    /// are distinct; scoped performs name it.
    prompt: u64,
    effect: EffectIdx,
    /// The effect's type arguments (part of its identity).
    args: &'p [IrType],
    /// Reached only by performs that target `prompt`.
    scoped: bool,
    caps: Rc<HandlerCaps<'p>>,
    state: Option<Value<'p>>,
    fin: Option<Rc<FinState<'p>>>,
}

/// Collect the not-yet-run `finally` clauses of `frames` (bottom to top),
/// marking them done, into `out` (whose last entry runs first). Live
/// continuations held by `ClauseEnd` frames are unwound with them.
fn collect_fins<'p>(frames: &[Frame<'p>], out: &mut Vec<Fin<'p>>) {
    for f in frames {
        match f {
            Frame::Handler(h) => {
                if let Some(fin) = &h.fin {
                    if !fin.done.get() {
                        fin.done.set(true);
                        out.push((fin.clone(), h.state.clone()));
                    }
                }
            }
            Frame::Drain { pending, .. } => out.extend(pending.iter().cloned()),
            Frame::ClauseEnd(k) => {
                if k.state.get() == ContState::Live {
                    k.state.set(ContState::Unwound);
                    let inner = std::mem::take(&mut *k.frames.borrow_mut());
                    collect_fins(&inner, out);
                }
            }
            _ => {}
        }
    }
}

fn has_fins(frames: &[Frame]) -> bool {
    frames.iter().any(|f| match f {
        Frame::Handler(h) => h.fin.as_ref().is_some_and(|f| !f.done.get()),
        Frame::Drain { pending, .. } => !pending.is_empty(),
        Frame::ClauseEnd(k) => k.state.get() == ContState::Live,
        _ => false,
    })
}

struct HandlerCaps<'p> {
    ret: Option<(FnId, Vec<Value<'p>>)>,
    /// Indexed by operation (clauses are sorted and complete).
    clauses: Vec<(FnId, Vec<Value<'p>>)>,
}

enum Step<'p> {
    Eval(&'p IrExpr),
    Return(Value<'p>),
}

struct Machine<'p, 'h> {
    prog: &'p Program,
    moves: &'p Moves,
    host: &'h mut dyn HostEnv,
    /// `None` until the global's initializer has run.
    globals: Vec<Option<Value<'p>>>,
    /// Set when an operand reads a global before its initializer finished
    /// (impossible in checked programs: cyclic constants are rejected
    /// statically); the run loop turns it into a trap.
    uninit_read: std::cell::Cell<Option<GlobalId>>,
    stack: Vec<Frame<'p>>,
    env: Vec<Value<'p>>,
    func: FnId,
    tail: bool,
    next_prompt: u64,
    /// Evidence frames for the call being set up (pushed after its return
    /// frame).
    pending_ev: Vec<Frame<'p>>,
    stats: EvalStats,
    bench_mark: EvalStats,
    empty: Rc<[Value<'p>]>,
    option_ty: Option<TypeIdx>,
    ordering_ty: Option<TypeIdx>,
    /// Hand-written core-trait impls by type (`Program::core_impls`).
    core: HashMap<(TypeIdx, CoreTrait), FnId>,
}

type R<T> = Result<T, EvalError>;

impl<'p, 'h> Machine<'p, 'h> {
    fn new(prog: &'p Program, moves: &'p Moves, host: &'h mut dyn HostEnv) -> Machine<'p, 'h> {
        register_collections(prog);
        let option_ty = prog.types.iter().find(|t| t.name == "Option" || t.name == "std::Option").map(|t| t.id);
        let ordering_ty = prog.types.iter().find(|t| t.name == "Ordering" || t.name == "std::Ordering").map(|t| t.id);
        Machine {
            prog,
            moves,
            host,
            globals: Vec::new(),
            uninit_read: std::cell::Cell::new(None),
            stack: Vec::new(),
            env: Vec::new(),
            func: FnId(0),
            tail: true,
            next_prompt: 0,
            pending_ev: Vec::new(),
            stats: EvalStats::default(),
            bench_mark: EvalStats::default(),
            empty: Rc::from(Vec::new()),
            option_ty,
            ordering_ty,
            core: prog.core_impls.iter().map(|c| ((c.ty, c.trait_), c.func)).collect(),
        }
    }

    /// Call `func(args)` from inside a builtin, on a stack of its own (the
    /// current activation is restored afterwards).
    fn call_nested(&mut self, func: FnId, args: Vec<Value<'p>>) -> R<Value<'p>> {
        let stack = std::mem::take(&mut self.stack);
        let env = std::mem::take(&mut self.env);
        let ev = std::mem::take(&mut self.pending_ev);
        let (f, tail) = (self.func, self.tail);
        let r = self.enter(func, args).and_then(|s| self.run(s));
        self.stack = stack;
        self.env = env;
        self.pending_ev = ev;
        self.func = f;
        self.tail = tail;
        r
    }

    /// `v` with every nested value whose type has a hand-written `Show`
    /// replaced by that impl's text.
    fn shown(&mut self, v: &Value<'p>) -> R<Value<'p>> {
        Ok(match v {
            Value::Ctor(ty, tag, fs) => {
                if let Some(f) = self.core.get(&(*ty, CoreTrait::Show)).copied() {
                    match self.call_nested(f, vec![v.clone()])? {
                        Value::Str(s) => return Ok(Value::Shown(s)),
                        other => return Ok(other),
                    }
                }
                let fs: Vec<Value<'p>> = fs.iter().map(|x| self.shown(x)).collect::<R<_>>()?;
                Value::Ctor(*ty, *tag, Rc::from(fs))
            }
            Value::Tuple(xs) => Value::Tuple(Rc::from(xs.iter().map(|x| self.shown(x)).collect::<R<Vec<_>>>()?)),
            Value::Array(xs) => Value::Array(Rc::new(xs.iter().map(|x| self.shown(x)).collect::<R<Vec<_>>>()?)),
            Value::Record(fs) => Value::Record(Rc::from(fs.iter().map(|(l, x)| Ok((*l, self.shown(x)?))).collect::<R<Vec<_>>>()?)),
            other => other.clone(),
        })
    }

    /// Structural comparison that calls hand-written `Eq` (when `eq_only`)
    /// or `Ord` impls on the values nested inside.
    fn compare_hooked(&mut self, a: &Value<'p>, b: &Value<'p>, eq_only: bool) -> R<Option<Ordering>> {
        let seq = |m: &mut Self, xs: &[Value<'p>], ys: &[Value<'p>]| -> R<Option<Ordering>> {
            for (x, y) in xs.iter().zip(ys) {
                match m.compare_hooked(x, y, eq_only)? {
                    Some(Ordering::Equal) => {}
                    other => return Ok(other),
                }
            }
            Ok(Some(xs.len().cmp(&ys.len())))
        };
        match (a, b) {
            (Value::Ctor(t1, _, _), Value::Ctor(t2, _, _)) if t1 == t2 && (self.core.contains_key(&(*t1, CoreTrait::Eq)) || self.core.contains_key(&(*t1, CoreTrait::Ord))) => {
                let prog = self.prog;
                if eq_only {
                    if let Some(f) = self.core.get(&(*t1, CoreTrait::Eq)).copied() {
                        let r = self.call_nested(f, vec![a.clone(), b.clone()])?;
                        // Unequal values have no order here: only `==`/`!=` ask.
                        return Ok(Some(if matches!(r, Value::Bool(true)) { Ordering::Equal } else { Ordering::Less }));
                    }
                }
                match self.core.get(&(*t1, CoreTrait::Ord)).copied() {
                    Some(f) => match self.call_nested(f, vec![a.clone(), b.clone()])? {
                        Value::Ctor(ot, tag, _) => {
                            let name = prog.types.get(ot.index()).and_then(|t| t.ctors.get(tag as usize)).map(|c| c.name.as_str()).unwrap_or("");
                            Ok(Some(match name {
                                "Less" => Ordering::Less,
                                "Greater" => Ordering::Greater,
                                _ => Ordering::Equal,
                            }))
                        }
                        _ => Ok(compare(a, b, false)),
                    },
                    None => Ok(compare(a, b, false)),
                }
            }
            (Value::Ctor(ty, _, _), Value::Ctor(..)) if is_unordered(*ty) => Ok(compare(a, b, false)),
            (Value::Ctor(_, t1, f1), Value::Ctor(_, t2, f2)) => {
                if t1 != t2 {
                    return Ok(Some(t1.cmp(t2)));
                }
                seq(self, f1, f2)
            }
            (Value::Tuple(xs), Value::Tuple(ys)) => seq(self, xs, ys),
            (Value::Array(xs), Value::Array(ys)) => seq(self, xs, ys),
            (Value::Record(xs), Value::Record(ys)) => {
                let xv: Vec<Value<'p>> = xs.iter().map(|(_, v)| v.clone()).collect();
                let yv: Vec<Value<'p>> = ys.iter().map(|(_, v)| v.clone()).collect();
                seq(self, &xv, &yv)
            }
            _ => Ok(compare(a, b, false)),
        }
    }

    /// `cmp` with hand-written `Ord` impls nested inside the values: the
    /// NumPy total order at the leaves, the impls where a type has one.
    fn total_cmp_hooked(&mut self, a: &Value<'p>, b: &Value<'p>) -> R<Ordering> {
        let seq = |m: &mut Self, xs: &[Value<'p>], ys: &[Value<'p>]| -> R<Ordering> {
            for (x, y) in xs.iter().zip(ys) {
                match m.total_cmp_hooked(x, y)? {
                    Ordering::Equal => {}
                    other => return Ok(other),
                }
            }
            Ok(xs.len().cmp(&ys.len()))
        };
        match (a, b) {
            (Value::Ctor(t1, _, _), Value::Ctor(t2, _, _)) if t1 == t2 && self.core.contains_key(&(*t1, CoreTrait::Ord)) => {
                let o = self.compare_hooked(a, b, false)?;
                Ok(o.unwrap_or(Ordering::Equal))
            }
            (Value::Ctor(_, t1, f1), Value::Ctor(_, t2, f2)) => {
                if t1 != t2 {
                    return Ok(t1.cmp(t2));
                }
                seq(self, f1, f2)
            }
            (Value::Tuple(xs), Value::Tuple(ys)) => seq(self, xs, ys),
            (Value::Array(xs), Value::Array(ys)) => seq(self, xs, ys),
            (Value::Record(xs), Value::Record(ys)) => {
                let xv: Vec<Value<'p>> = xs.iter().map(|(_, v)| v.clone()).collect();
                let yv: Vec<Value<'p>> = ys.iter().map(|(_, v)| v.clone()).collect();
                seq(self, &xv, &yv)
            }
            _ => Ok(key_cmp(a, b)),
        }
    }

    fn init_globals(&mut self) -> R<()> {
        let prog = self.prog;
        self.globals = vec![None; prog.globals.len()];
        for g in &prog.globals {
            let v = self.call(g.init, Vec::new())?;
            if let Some(slot) = self.globals.get_mut(g.id.index()) {
                *slot = Some(v);
            }
        }
        Ok(())
    }

    /// Run `func(args)` to completion on a fresh stack.
    fn call(&mut self, func: FnId, args: Vec<Value<'p>>) -> R<Value<'p>> {
        self.stack.clear();
        let r = self.enter(func, args).and_then(|s| self.run(s));
        self.stack.clear();
        self.env.clear();
        r
    }

    fn run(&mut self, mut step: Step<'p>) -> R<Value<'p>> {
        loop {
            let r = match step {
                Step::Eval(e) => {
                    self.stats.steps += 1;
                    let r = self.eval(e);
                    if let Some(g) = self.uninit_read.take() {
                        Err(self.uninit_global(g))
                    } else {
                        r
                    }
                }
                Step::Return(v) => match self.stack.pop() {
                    None => return Ok(v),
                    Some(f) => self.pop_frame(f, v),
                },
            };
            step = match r {
                Ok(s) => s,
                Err(e) => return Err(self.unwind(e)),
            };
        }
    }

    /// Deliver `v` to the frame `f` just popped.
    fn pop_frame(&mut self, f: Frame<'p>, v: Value<'p>) -> R<Step<'p>> {
        match f {
            Frame::Let { var, body, env, func, tail } => {
                if let Some(env) = env {
                    self.env = env;
                    self.func = func;
                }
                self.tail = tail;
                self.bind(var, v);
                Ok(Step::Eval(body))
            }
            Frame::Handler(h) => {
                // The handled computation returned normally: `finally`
                // (once), then the `return` clause outside the handler.
                let then = match &h.caps.ret {
                    Some((f, caps)) => {
                        let mut args = caps.clone();
                        args.push(v);
                        if let Some(s) = h.state.clone() {
                            args.push(s);
                        }
                        Then::Call(*f, args)
                    }
                    None => Then::Return(v),
                };
                match h.fin {
                    Some(fin) if !fin.done.get() => {
                        fin.done.set(true);
                        self.drain(vec![(fin, h.state)], then)
                    }
                    _ => self.then(then),
                }
            }
            Frame::Loop { id, var, body, after, tail } => {
                // The body finished an iteration normally: the next one.
                self.stack.push(Frame::Loop { id, var, body, after, tail });
                self.tail = false;
                Ok(Step::Eval(body))
            }
            Frame::Mask(_) | Frame::Dup(_) => Ok(Step::Return(v)),
            Frame::Drain { pending, then } => self.drain(pending, then),
            Frame::ClauseEnd(k) => {
                if k.state.get() == ContState::Live {
                    k.state.set(ContState::Unwound);
                    let frames = std::mem::take(&mut *k.frames.borrow_mut());
                    let mut fins = Vec::new();
                    collect_fins(&frames, &mut fins);
                    drop(frames);
                    // `collect_fins` lists bottom to top; the innermost runs first.
                    self.drain(fins, Then::Return(v))
                } else {
                    Ok(Step::Return(v))
                }
            }
        }
    }

    /// Run the pending `finally` clauses (last entry first), then `then`.
    fn drain(&mut self, mut pending: Vec<Fin<'p>>, then: Then<'p>) -> R<Step<'p>> {
        match pending.pop() {
            None => self.then(then),
            Some((fin, state)) => {
                self.stack.push(Frame::Drain { pending, then });
                let mut args = fin.caps.clone();
                if let Some(s) = state {
                    args.push(s);
                }
                self.enter(fin.func, args)
            }
        }
    }

    fn then(&mut self, then: Then<'p>) -> R<Step<'p>> {
        match then {
            Then::Return(v) => Ok(Step::Return(v)),
            Then::Call(f, args) => self.enter(f, args),
        }
    }

    /// A trap unwinds the whole stack: every pending `finally` still runs
    /// (innermost first, each on its own stack); the first error wins.
    fn unwind(&mut self, err: EvalError) -> EvalError {
        let frames = std::mem::take(&mut self.stack);
        self.pending_ev.clear();
        let mut fins = Vec::new();
        collect_fins(&frames, &mut fins);
        drop(frames);
        while let Some((fin, state)) = fins.pop() {
            let mut args = fin.caps.clone();
            if let Some(s) = state {
                args.push(s);
            }
            // A trap in a `finally` is dropped: the first error wins.
            let _ = self.enter(fin.func, args).and_then(|s| self.run(s));
            self.stack.clear();
        }
        err
    }

    // ---- errors ---------------------------------------------------------

    fn trap(&self, category: TrapCategory, code: &str, message: impl Into<String>) -> EvalError {
        let f = self.prog.functions.get(self.func.index());
        EvalError { category, code: code.to_string(), message: message.into(), source: f.map(|f| f.source), span: f.map(|f| f.span), is_unhandled_throw: false }
    }

    fn uninit_global(&self, g: GlobalId) -> EvalError {
        let name = self.prog.globals.get(g.index()).map(|g| g.name.as_str()).unwrap_or("?");
        self.trap(TrapCategory::Internal, "E_TRAP_UNINIT_GLOBAL", format!("the top-level constant `{}` was read before its initializer finished", name))
    }

    fn internal(&self, message: impl Into<String>) -> EvalError {
        self.trap(TrapCategory::Internal, "E_TRAP_INTERNAL", format!("internal evaluator error: {}", message.into()))
    }

    // ---- locals ---------------------------------------------------------

    fn bind(&mut self, var: LocalId, v: Value<'p>) {
        if let Some(slot) = self.env.get_mut(var.index()) {
            *slot = v;
        }
    }

    fn atom(&self, a: &Atom) -> Value<'p> {
        match a {
            Atom::Local(l) => self.env.get(l.index()).cloned().unwrap_or_default(),
            Atom::Global(g) => match self.globals.get(g.index()) {
                Some(Some(v)) => v.clone(),
                _ => {
                    self.uninit_read.set(Some(*g));
                    Value::Unit
                }
            },
            Atom::Int(n) => Value::Int(*n),
            Atom::Float(x) => Value::Float(*x),
            Atom::Bool(b) => Value::Bool(*b),
            Atom::Str(s) => Value::Str(Rc::from(s.as_str())),
            Atom::Unit => Value::Unit,
        }
    }

    /// An operand: moved out of the activation at its last use.
    fn arg(&mut self, a: &Atom, mv: Option<&[u32]>) -> Value<'p> {
        if let (Atom::Local(l), Some(m)) = (a, mv) {
            if m.contains(&l.0) {
                if let Some(slot) = self.env.get_mut(l.index()) {
                    return std::mem::take(slot);
                }
            }
        }
        self.atom(a)
    }

    fn args(&mut self, xs: &[Atom], mv: Option<&[u32]>) -> Vec<Value<'p>> {
        xs.iter().map(|a| self.arg(a, mv)).collect()
    }

    // ---- control --------------------------------------------------------

    fn enter(&mut self, func: FnId, args: Vec<Value<'p>>) -> R<Step<'p>> {
        let prog = self.prog;
        let Some(f) = prog.functions.get(func.index()) else {
            return Err(self.internal(format!("call to unknown function {}", func.0)));
        };
        if f.captures.len() + f.params.len() != args.len() {
            return Err(self.internal(format!("`{}` expects {} arguments, got {}", f.name, f.captures.len() + f.params.len(), args.len())));
        }
        let mut env = vec![Value::Poison; f.num_locals as usize];
        for ((l, _), v) in f.captures.iter().chain(&f.params).zip(args) {
            if let Some(slot) = env.get_mut(l.index()) {
                *slot = v;
            }
        }
        self.env = env;
        self.func = func;
        self.tail = true;
        self.stats.calls += 1;
        Ok(Step::Eval(&f.body))
    }

    /// Suspend the current activation until the pending value arrives.
    fn push_ret(&mut self, var: LocalId, body: &'p IrExpr) {
        let env = std::mem::take(&mut self.env);
        self.stack.push(Frame::Let { var, body, env: Some(env), func: self.func, tail: self.tail });
        self.stack.append(&mut self.pending_ev);
    }

    /// Unwind nested-expression frames of the current activation to loop
    /// `id`; then leave it with `value` (`break`) or start its next
    /// iteration (`continue`).
    fn break_to(&mut self, id: u32, value: Option<Value<'p>>) -> R<Step<'p>> {
        loop {
            match self.stack.pop() {
                Some(Frame::Let { env: None, .. }) => {}
                Some(Frame::Loop { id: lid, var, body, after, tail }) if lid == id => {
                    return match value {
                        Some(v) => {
                            self.tail = tail;
                            self.bind(var, v);
                            Ok(Step::Eval(after))
                        }
                        None => {
                            self.stack.push(Frame::Loop { id, var, body, after, tail });
                            self.tail = false;
                            Ok(Step::Eval(body))
                        }
                    };
                }
                Some(Frame::Loop { .. }) => {}
                _ => return Err(self.internal(format!("break/continue of loop {} outside it", id))),
            }
        }
    }

    fn eval(&mut self, e: &'p IrExpr) -> R<Step<'p>> {
        match e {
            IrExpr::Atom(a) => Ok(Step::Return(self.atom(a))),
            IrExpr::Let { var, rhs, body, .. } => self.eval_let(*var, rhs, body),
            IrExpr::Switch { scrut, arms, default, .. } => {
                let v = self.atom(scrut);
                for arm in arms {
                    let hit = match (&arm.pat, &v) {
                        (SwitchPat::Ctor { tag, .. }, Value::Ctor(_, t, fields)) => {
                            if t == tag {
                                for ((l, _), fv) in arm.bindings.iter().zip(fields.iter()) {
                                    self.bind(*l, fv.clone());
                                }
                                true
                            } else {
                                false
                            }
                        }
                        (SwitchPat::Int(n), Value::Int(m)) => n == m,
                        (SwitchPat::Float(x), Value::Float(y)) => x == y,
                        (SwitchPat::Str(s), Value::Str(t)) => s.as_str() == &**t,
                        (SwitchPat::Bool(b), Value::Bool(c)) => b == c,
                        _ => return Err(self.internal("switch on a value of the wrong shape")),
                    };
                    if hit {
                        return Ok(Step::Eval(&arm.body));
                    }
                }
                match default {
                    Some(d) => Ok(Step::Eval(d)),
                    None => Err(self.internal("no switch arm matched")),
                }
            }
            IrExpr::Trap { message, source, span } => {
                // `d[k]` of a missing key is a user-reachable failure with
                // its own category (Fable #5); every other IR `Trap` marks
                // code a checked program cannot reach.
                let mut err = if message.starts_with(KEY_ERROR_PREFIX) {
                    self.trap(TrapCategory::Key, "E_KEY_NOT_FOUND", message.clone())
                } else {
                    self.trap(TrapCategory::Internal, "E_TRAP", message.clone())
                };
                if *span != Span::DUMMY {
                    err.source = Some(*source);
                    err.span = Some(*span);
                }
                Err(err)
            }
            IrExpr::Hole { name, ty, source, span } => Err(EvalError {
                category: TrapCategory::Hole,
                code: "E_HOLE".into(),
                message: format!("The program reached the typed hole `?{}`, which still needs a value of type `{}`.", name, type_name(self.prog, ty)),
                source: Some(*source),
                span: Some(*span),
                is_unhandled_throw: false,
            }),
        }
    }

    fn eval_let(&mut self, var: LocalId, rhs: &'p IrRhs, body: &'p IrExpr) -> R<Step<'p>> {
        let tail_ret = self.tail && self.pending_ev.is_empty() && matches!(body, IrExpr::Atom(Atom::Local(l)) if *l == var);
        self.eval_rhs(var, rhs, body, tail_ret)
    }

    fn eval_rhs(&mut self, var: LocalId, rhs: &'p IrRhs, body: &'p IrExpr, tail_ret: bool) -> R<Step<'p>> {
        let moves = self.moves;
        let mv = moves.get(rhs);
        let v = match rhs {
            IrRhs::Atom(a) => self.arg(a, mv),
            IrRhs::Construct { ty, tag, args } => {
                if args.is_empty() {
                    Value::Ctor(*ty, *tag, self.empty.clone())
                } else {
                    self.stats.allocs += 1;
                    let fields = self.args(args, mv);
                    Value::Ctor(*ty, *tag, Rc::from(fields))
                }
            }
            IrRhs::Tuple(xs) => {
                self.stats.allocs += 1;
                let xs = self.args(xs, mv);
                Value::Tuple(Rc::from(xs))
            }
            IrRhs::Record(fs) => {
                self.stats.allocs += 1;
                let fields: Vec<(&'p str, Value<'p>)> = fs.iter().map(|(n, a)| (n.as_str(), self.arg(a, mv))).collect();
                Value::Record(Rc::from(fields))
            }
            IrRhs::RecordUpdate { base, fields } => {
                self.stats.allocs += 1;
                let Value::Record(old) = self.arg(base, mv) else { return Err(self.internal("record update on a non-record")) };
                let mut new: Vec<(&'p str, Value<'p>)> = old.to_vec();
                for (label, a) in fields {
                    let v = self.arg(a, mv);
                    match new.iter_mut().find(|(n, _)| *n == label.as_str()) {
                        Some(slot) => slot.1 = v,
                        None => return Err(self.internal(format!("record has no field `{}`", label))),
                    }
                }
                Value::Record(Rc::from(new))
            }
            IrRhs::ArrayLit(xs) => {
                self.stats.allocs += 1;
                Value::Array(Rc::new(self.args(xs, mv)))
            }
            IrRhs::FieldGet { base, field } => {
                let b = self.arg(base, mv);
                match (&b, field) {
                    (Value::Tuple(xs), Field::Index(i)) => xs.get(*i as usize).cloned().ok_or_else(|| self.internal("tuple index out of range"))?,
                    (Value::Record(fs), Field::Label(l)) => fs.iter().find(|(n, _)| *n == l.as_str()).map(|(_, v)| v.clone()).ok_or_else(|| self.internal(format!("record has no field `{}`", l)))?,
                    (Value::Ctor(_, _, fs), Field::Ctor(i)) => fs.get(*i as usize).cloned().ok_or_else(|| self.internal("constructor field out of range"))?,
                    _ => return Err(self.internal("field access on a value of the wrong shape")),
                }
            }
            IrRhs::MakeClosure { func, captures } => {
                self.stats.allocs += 1;
                let captures = self.args(captures, mv);
                Value::Closure(Rc::new(ClosureValue { func: *func, captures }))
            }
            IrRhs::Builtin { op, args, .. } => self.builtin(*op, args, mv)?,
            IrRhs::ContractCheck { kind, cond, message, source, blame, proved, .. } => match self.atom(cond) {
                Value::Bool(true) => Value::Unit,
                Value::Bool(false) => {
                    let code = match kind {
                        _ if *proved => "E_PROVER_SOUNDNESS_BUG",
                        ContractKind::Requires => "E_CONTRACT_REQUIRES",
                        ContractKind::Ensures => "E_CONTRACT_ENSURES",
                        ContractKind::Assert => "E_CONTRACT_ASSERT",
                        ContractKind::Decreases => "E_CONTRACT_DECREASES",
                        ContractKind::Invariant => "E_CONTRACT_INVARIANT",
                    };
                    let message = if *proved { format!("{} (this check was statically proved, so the prover is unsound here; please report it)", message) } else { message.clone() };
                    return Err(EvalError { category: TrapCategory::Contract(*kind), code: code.into(), message, source: Some(*source), span: Some(*blame), is_unhandled_throw: false });
                }
                _ => return Err(self.internal("contract condition is not a Bool")),
            },
            IrRhs::CallDirect { func, args } => {
                let argv = self.args(args, mv);
                if !tail_ret {
                    self.push_ret(var, body);
                }
                return self.enter(*func, argv);
            }
            IrRhs::CallIndirect { callee, args } => {
                let Value::Closure(c) = self.arg(callee, mv) else { return Err(self.internal("call of a non-function")) };
                let mut argv = c.captures.clone();
                argv.extend(self.args(args, mv));
                if !tail_ret {
                    self.push_ret(var, body);
                }
                return self.enter(c.func, argv);
            }
            IrRhs::Perform { effect, op, args, effect_args, target } => {
                let argv = self.args(args, mv);
                let target = target.as_ref().map(|t| self.arg(t, mv));
                return self.perform(var, body, *effect, *op, effect_args, target, argv, tail_ret);
            }
            IrRhs::Handle(h) => return self.handle(var, body, h, mv, tail_ret),
            IrRhs::Resume { k, args } => {
                let kv = self.arg(k, mv);
                let argv = self.args(args, mv);
                return self.resume(var, body, kv, argv, tail_ret);
            }
            IrRhs::Expr(inner) => {
                self.stack.push(Frame::Let { var, body, env: None, func: self.func, tail: self.tail });
                self.stack.append(&mut self.pending_ev);
                self.tail = false;
                return Ok(Step::Eval(inner));
            }
            IrRhs::Loop { id, body: lb } => {
                self.stack.push(Frame::Loop { id: *id, var, body: lb, after: body, tail: self.tail });
                self.tail = false;
                return Ok(Step::Eval(lb));
            }
            IrRhs::Assign { var: target, value } => {
                let v = self.arg(value, mv);
                self.bind(*target, v);
                Value::Unit
            }
            IrRhs::Break { id, value } => {
                let v = self.arg(value, mv);
                return self.break_to(*id, Some(v));
            }
            IrRhs::Continue { id } => return self.break_to(*id, None),
            IrRhs::Mask { label, body: inner } | IrRhs::Dup { label, body: inner } => {
                if matches!(**inner, IrRhs::CallDirect { .. } | IrRhs::CallIndirect { .. } | IrRhs::Perform { .. } | IrRhs::Handle(_) | IrRhs::Resume { .. } | IrRhs::Mask { .. } | IrRhs::Dup { .. }) {
                    self.pending_ev.push(if matches!(rhs, IrRhs::Mask { .. }) { Frame::Mask(label) } else { Frame::Dup(label) });
                    return self.eval_rhs(var, inner, body, false);
                }
                return self.eval_rhs(var, inner, body, tail_ret);
            }
        };
        self.bind(var, v);
        Ok(Step::Eval(body))
    }

    fn handle(&mut self, var: LocalId, body: &'p IrExpr, h: &'p Handler, mv: Option<&[u32]>, tail_ret: bool) -> R<Step<'p>> {
        let state = h.state.as_ref().map(|(_, a)| self.arg(a, mv));
        let ret = h.ret.as_ref().map(|c| (c.func, self.args(&c.captures, mv)));
        let mut clauses = Vec::with_capacity(h.clauses.len());
        for c in &h.clauses {
            clauses.push((c.handler.func, self.args(&c.handler.captures, mv)));
        }
        let fin = match &h.finally {
            Some(c) => Some(Rc::new(FinState { func: c.func, caps: self.args(&c.captures, mv), done: std::cell::Cell::new(false) })),
            None => None,
        };
        let mut body_caps = self.args(&h.body.captures, mv);
        if !tail_ret {
            self.push_ret(var, body);
        }
        self.next_prompt += 1;
        self.stats.handlers += 1;
        let prompt = self.next_prompt;
        self.stack.push(Frame::Handler(HandlerFrame { prompt, effect: h.effect, args: &h.effect_args, scoped: h.scoped, caps: Rc::new(HandlerCaps { ret, clauses }), state, fin }));
        if h.scoped {
            body_caps.push(Value::Prompt(prompt));
        }
        self.enter(h.body.func, body_caps)
    }

    /// The handler a perform of `(effect, args)` reaches: the innermost
    /// matching ambient handler, after the pending `Mask` skips (each
    /// cancelled by a `Dup` above it) pass over handlers.
    fn find_handler(&self, effect: EffectIdx, args: &[IrType]) -> Option<usize> {
        let mut skip = 0u32;
        let mut look = |f: &Frame<'p>| -> bool {
            match f {
                Frame::Mask(k) if k.matches(effect, args) => skip += 1,
                Frame::Dup(k) if k.matches(effect, args) => skip = skip.saturating_sub(1),
                Frame::Handler(h) if !h.scoped && h.effect == effect && type_args_match(h.args, args) => {
                    if skip == 0 {
                        return true;
                    }
                    skip -= 1;
                }
                _ => {}
            }
            false
        };
        for f in self.pending_ev.iter().rev() {
            look(f);
        }
        (0..self.stack.len()).rev().find(|&i| look(&self.stack[i]))
    }

    #[allow(clippy::too_many_arguments)]
    fn perform(&mut self, var: LocalId, body: &'p IrExpr, effect: EffectIdx, op: u32, effect_args: &'p [IrType], target: Option<Value<'p>>, args: Vec<Value<'p>>, tail_ret: bool) -> R<Step<'p>> {
        self.stats.performs += 1;
        let prog = self.prog;
        let Some(e) = prog.effects.get(effect.index()) else { return Err(self.internal("unknown effect")) };
        let opname = e.ops.get(op as usize).map(|o| o.name.as_str()).unwrap_or("?");
        let found = match &target {
            None => self.find_handler(effect, effect_args),
            Some(Value::Prompt(p)) => {
                let found = self.stack.iter().rposition(|f| matches!(f, Frame::Handler(h) if h.prompt == *p));
                if found.is_none() {
                    self.pending_ev.clear();
                    return Err(self.trap(TrapCategory::Continuation, "E_PROMPT_EXITED", format!("`{}.{}` was performed through a handle whose handler has already returned.", e.name, opname)));
                }
                found
            }
            Some(Value::Dir(d)) => {
                self.pending_ev.clear();
                let d = d.clone();
                let v = self.dir_op(&d, opname, args)?;
                self.bind(var, v);
                return Ok(Step::Eval(body));
            }
            Some(_) => return Err(self.internal("perform through a value that is not a handle")),
        };
        let Some(i) = found else {
            self.pending_ev.clear();
            if e.host {
                let v = self.host_op(e, op, args)?;
                self.bind(var, v);
                return Ok(Step::Eval(body));
            }
            let base = e.name.rsplit("::").next().unwrap_or(&e.name);
            if base == "Throw" && opname == "throw" {
                let shown = args.first().map(|v| match v {
                    Value::Str(s) => s.to_string(),
                    v => show(prog, v),
                });
                let mut err = self.trap(TrapCategory::UnhandledEffect, "E_UNHANDLED_THROW", format!("Uncaught error: {}", shown.unwrap_or_default()));
                err.is_unhandled_throw = true;
                return Err(err);
            }
            return Err(self.trap(TrapCategory::UnhandledEffect, "E_UNHANDLED_EFFECT", format!("`{}.{}` was performed, but no handler for `{}` is installed.", e.name, opname, e.name)));
        };
        if !tail_ret {
            self.push_ret(var, body);
        }
        let frames = self.stack.split_off(i);
        let (func, mut argv, state) = match &frames[0] {
            Frame::Handler(h) => match h.caps.clauses.get(op as usize) {
                Some((f, caps)) => (*f, caps.clone(), h.state.clone()),
                None => return Err(self.internal("handler has no clause for this operation")),
            },
            _ => return Err(self.internal("continuation does not start at a handler")),
        };
        let multi = e.ops.get(op as usize).is_some_and(|o| o.multi);
        // A one-shot continuation always gets a `ClauseEnd`: when the clause
        // returns without resuming it, it is unwound (running any `finally`
        // clauses it holds), so resuming it later — after it escaped the
        // clause — traps `E_PROMPT_EXITED` instead of re-entering a handler
        // that has already returned (Sol H4). A `multi` continuation is only
        // tracked when it holds `finally` clauses.
        let track = !multi || has_fins(&frames);
        let k = Rc::new(ContValue { frames: std::cell::RefCell::new(frames), multi, state: std::cell::Cell::new(ContState::Live) });
        if track {
            self.stack.push(Frame::ClauseEnd(k.clone()));
        }
        argv.extend(args);
        argv.push(Value::Cont(k));
        if let Some(s) = state {
            argv.push(s);
        }
        self.enter(func, argv)
    }

    fn resume(&mut self, var: LocalId, body: &'p IrExpr, k: Value<'p>, mut args: Vec<Value<'p>>, tail_ret: bool) -> R<Step<'p>> {
        let Value::Cont(c) = k else { return Err(self.internal("resume of a non-continuation")) };
        if args.is_empty() || args.len() > 2 {
            return Err(self.internal("resume takes a value and an optional state"));
        }
        match c.state.get() {
            ContState::Used if !c.multi => {
                return Err(self.trap(TrapCategory::Continuation, "E_ONESHOT_VIOLATED", "A one-shot continuation was resumed a second time. Only an operation declared `multi` may resume its continuation more than once."));
            }
            ContState::Unwound => {
                return Err(self.trap(TrapCategory::Continuation, "E_PROMPT_EXITED", "A continuation was resumed after the handler clause that captured it returned (any `finally` clauses it held already ran)."));
            }
            _ => {}
        }
        let new_state = if args.len() == 2 { args.pop() } else { None };
        let v = args.pop().unwrap_or_default();
        if tail_ret {
            // A tail resume makes the clause's own `ClauseEnd` a no-op.
            if let Some(Frame::ClauseEnd(top)) = self.stack.last() {
                if Rc::ptr_eq(top, &c) {
                    self.stack.pop();
                }
            }
        } else {
            self.push_ret(var, body);
        }
        self.stats.resumes += 1;
        c.state.set(ContState::Used);
        // One-shot continuations are moved out; a multi-shot one is copied
        // unless this is its last reference.
        let mut frames = if c.multi && Rc::strong_count(&c) > 1 { c.frames.borrow().clone() } else { std::mem::take(&mut *c.frames.borrow_mut()) };
        match frames.first_mut() {
            Some(Frame::Handler(h)) => {
                if let Some(s) = new_state {
                    h.state = Some(s);
                }
            }
            _ => return Err(self.internal("continuation does not start at a handler")),
        }
        self.stack.extend(frames);
        Ok(Step::Return(v))
    }

    // ---- host effects ---------------------------------------------------

    fn host_op(&mut self, e: &'p EffectDef, op: u32, args: Vec<Value<'p>>) -> R<Value<'p>> {
        let ename = e.name.rsplit("::").next().unwrap_or(&e.name);
        let oname = e.ops.get(op as usize).map(|o| o.name.as_str()).unwrap_or("?");
        let str_arg = |i: usize| -> Option<Rc<str>> {
            match args.get(i) {
                Some(Value::Str(s)) => Some(s.clone()),
                _ => None,
            }
        };
        let int_arg = |i: usize| -> Option<i64> {
            match args.get(i) {
                Some(Value::Int(n)) => Some(*n),
                _ => None,
            }
        };
        let bad = |m: &Self| m.internal(format!("`{}.{}` received arguments of the wrong type", ename, oname));
        match (ename, oname) {
            ("Stdout", "println") => {
                let s = str_arg(0).ok_or_else(|| bad(self))?;
                self.host.println(&s);
                Ok(Value::Unit)
            }
            ("Stdout", "print") => {
                let s = str_arg(0).ok_or_else(|| bad(self))?;
                self.host.print(&s);
                Ok(Value::Unit)
            }
            ("Stderr", "eprintln") => {
                let s = str_arg(0).ok_or_else(|| bad(self))?;
                self.host.eprint(&format!("{}\n", s));
                Ok(Value::Unit)
            }
            ("Stderr", "eprint") => {
                let s = str_arg(0).ok_or_else(|| bad(self))?;
                self.host.eprint(&s);
                Ok(Value::Unit)
            }
            ("Stdin", "read_line") => match self.host.read_line() {
                Ok(line) => Ok(Value::Str(Rc::from(line))),
                Err(m) => Err(self.trap(TrapCategory::Io, "E_IO", m)),
            },
            ("RuntimeStats", "bench_reset_stats") => {
                self.bench_mark = self.stats;
                self.host.bench_reset_stats();
                Ok(Value::Unit)
            }
            ("RuntimeStats", "bench_report_stats") => {
                let label = str_arg(0).ok_or_else(|| bad(self))?;
                let stats = self.stats.since(&self.bench_mark);
                self.host.bench_report_stats(&label, &stats);
                Ok(Value::Unit)
            }
            ("ReadFS", "read_file") => {
                let p = str_arg(0).ok_or_else(|| bad(self))?;
                let r = self.host.read_file(&p).map(|s| Value::Str(Rc::from(s)));
                self.io_result(r, &p)
            }
            ("WriteFS", "write_file") => {
                let (p, c) = (str_arg(0).ok_or_else(|| bad(self))?, str_arg(1).ok_or_else(|| bad(self))?);
                let r = self.host.write_file(&p, &c).map(|()| Value::Unit);
                self.io_result(r, &p)
            }
            ("Clock", "now_ms") => Ok(Value::Int(self.host.now_ms())),
            ("Rand", "uniform") => Ok(Value::Float(self.host.uniform())),
            ("Rand", "rand_int") => {
                let (lo, hi) = (int_arg(0).ok_or_else(|| bad(self))?, int_arg(1).ok_or_else(|| bad(self))?);
                if lo > hi {
                    return Err(self.trap(TrapCategory::Bounds, "E_TRAP_BOUNDS", format!("rand_int({}, {}): the range is empty (lo > hi).", lo, hi)));
                }
                Ok(Value::Int(self.host.rand_int(lo, hi)))
            }
            _ => Err(self.trap(TrapCategory::UnhandledEffect, "E_UNHANDLED_EFFECT", format!("the runtime does not provide `{}.{}`", e.name, oname))),
        }
    }

    // ---- builtins -------------------------------------------------------

    fn int(&self, v: &Value) -> R<i64> {
        match v {
            Value::Int(n) => Ok(*n),
            _ => Err(self.internal("expected an Int")),
        }
    }

    fn float(&self, v: &Value) -> R<f64> {
        match v {
            Value::Float(x) => Ok(*x),
            _ => Err(self.internal("expected a Float")),
        }
    }

    fn string(&self, v: &Value) -> R<Rc<str>> {
        match v {
            Value::Str(s) => Ok(s.clone()),
            _ => Err(self.internal("expected a String")),
        }
    }

    fn array(&self, v: Value<'p>) -> R<Rc<Vec<Value<'p>>>> {
        match v {
            Value::Array(a) => Ok(a),
            _ => Err(self.internal("expected an Array")),
        }
    }

    fn checked(&self, r: Option<i64>, what: impl FnOnce() -> String) -> R<Value<'p>> {
        match r {
            Some(n) => Ok(Value::Int(n)),
            None => Err(self.trap(TrapCategory::Arithmetic, "E_TRAP_OVERFLOW", format!("Integer overflow: {} does not fit in a 64-bit Int.", what()))),
        }
    }

    fn div_zero(&self, what: String) -> EvalError {
        self.trap(TrapCategory::Arithmetic, "E_TRAP_DIV_ZERO", format!("Division by zero: {}.", what))
    }

    fn index(&self, i: i64, len: usize, what: &str) -> R<usize> {
        if i < 0 || i as u64 >= len as u64 {
            Err(self.trap(TrapCategory::Bounds, "E_TRAP_BOUNDS", format!("{}: index {} is out of bounds for length {}.", what, i, len)))
        } else {
            Ok(i as usize)
        }
    }

    fn shift(&self, n: i64, what: &str) -> R<u32> {
        if (0..64).contains(&n) {
            Ok(n as u32)
        } else {
            Err(self.trap(TrapCategory::Bounds, "E_TRAP_SHIFT", format!("{}: shift amount {} is outside 0..64.", what, n)))
        }
    }

    fn option(&self, v: Option<Value<'p>>) -> R<Value<'p>> {
        let Some(ty) = self.option_ty else { return Err(self.internal("std Option is missing")) };
        Ok(match v {
            Some(v) => Value::Ctor(ty, 1, Rc::from(vec![v])),
            None => Value::Ctor(ty, 0, self.empty.clone()),
        })
    }

    fn builtin(&mut self, op: BuiltinOp, args: &'p [Atom], mv: Option<&[u32]>) -> R<Value<'p>> {
        use BuiltinOp::*;
        let mut operands: [Value<'p>; 3] = Default::default();
        for (i, x) in args.iter().enumerate().take(3) {
            operands[i] = self.arg(x, mv);
        }
        let [a, b, c] = operands;
        Ok(match op {
            IntAdd => {
                let (x, y) = (self.int(&a)?, self.int(&b)?);
                self.checked(x.checked_add(y), || format!("{} + {}", x, y))?
            }
            IntSub => {
                let (x, y) = (self.int(&a)?, self.int(&b)?);
                self.checked(x.checked_sub(y), || format!("{} - {}", x, y))?
            }
            IntMul => {
                let (x, y) = (self.int(&a)?, self.int(&b)?);
                self.checked(x.checked_mul(y), || format!("{} * {}", x, y))?
            }
            IntNeg => {
                let x = self.int(&a)?;
                self.checked(x.checked_neg(), || format!("-({})", x))?
            }
            IntQuot => {
                let (x, y) = (self.int(&a)?, self.int(&b)?);
                if y == 0 {
                    return Err(self.div_zero(format!("quot({}, 0)", x)));
                }
                self.checked(x.checked_div(y), || format!("quot({}, {})", x, y))?
            }
            IntRem => {
                let (x, y) = (self.int(&a)?, self.int(&b)?);
                if y == 0 {
                    return Err(self.div_zero(format!("rem({}, 0)", x)));
                }
                Value::Int(x.wrapping_rem(y))
            }
            WrappingAdd => Value::Int(self.int(&a)?.wrapping_add(self.int(&b)?)),
            WrappingSub => Value::Int(self.int(&a)?.wrapping_sub(self.int(&b)?)),
            WrappingMul => Value::Int(self.int(&a)?.wrapping_mul(self.int(&b)?)),
            BitXor => Value::Int(self.int(&a)? ^ self.int(&b)?),
            BitAnd => Value::Int(self.int(&a)? & self.int(&b)?),
            BitShr => {
                let (x, n) = (self.int(&a)?, self.int(&b)?);
                let n = self.shift(n, "bit_shr")?;
                Value::Int(((x as u64) >> n) as i64)
            }
            BitShl => {
                let (x, n) = (self.int(&a)?, self.int(&b)?);
                let n = self.shift(n, "bit_shl")?;
                Value::Int(((x as u64) << n) as i64)
            }
            FloatAdd => Value::Float(self.float(&a)? + self.float(&b)?),
            FloatSub => Value::Float(self.float(&a)? - self.float(&b)?),
            FloatMul => Value::Float(self.float(&a)? * self.float(&b)?),
            FloatDiv => Value::Float(self.float(&a)? / self.float(&b)?),
            FloatNeg => Value::Float(-self.float(&a)?),
            Sqrt => Value::Float(self.float(&a)?.sqrt()),
            Exp => Value::Float(self.float(&a)?.exp()),
            Log => Value::Float(self.float(&a)?.ln()),
            ToFloat => Value::Float(self.int(&a)? as f64),
            ToInt => {
                let x = self.float(&a)?;
                let t = x.trunc();
                if t.is_nan() || !(-9_223_372_036_854_775_808.0..9_223_372_036_854_775_808.0).contains(&t) {
                    return Err(self.trap(TrapCategory::Conversion, "E_TRAP_CONVERSION", format!("to_int({}): the value is NaN or outside the Int range.", show_float(x))));
                }
                Value::Int(t as i64)
            }
            Approx => {
                let (x, y, tol) = (self.float(&a)?, self.float(&b)?, self.float(&c)?);
                Value::Bool((x - y).abs() <= tol)
            }
            Compare(cmp) => {
                let o = if self.core.is_empty() { compare(&a, &b, false) } else { self.compare_hooked(&a, &b, matches!(cmp, CmpOp::Eq | CmpOp::Ne))? };
                Value::Bool(match cmp {
                    CmpOp::Eq => o == Some(Ordering::Equal),
                    CmpOp::Ne => o != Some(Ordering::Equal),
                    CmpOp::Lt => o == Some(Ordering::Less),
                    CmpOp::Le => matches!(o, Some(Ordering::Less | Ordering::Equal)),
                    CmpOp::Gt => o == Some(Ordering::Greater),
                    CmpOp::Ge => matches!(o, Some(Ordering::Greater | Ordering::Equal)),
                })
            }
            TotalCmp => {
                let o = if self.core.is_empty() { key_cmp(&a, &b) } else { self.total_cmp_hooked(&a, &b)? };
                let Some(ty) = self.ordering_ty else { return Err(self.internal("std Ordering is missing")) };
                let tag = match o {
                    Ordering::Less => 0,
                    Ordering::Equal => 1,
                    Ordering::Greater => 2,
                };
                Value::Ctor(ty, tag, self.empty.clone())
            }
            Show if !self.core.is_empty() => {
                let v = self.shown(&a)?;
                Value::Str(Rc::from(show(self.prog, &v)))
            }
            Show => Value::Str(Rc::from(show(self.prog, &a))),
            StrConcat => {
                let (x, y) = (self.string(&a)?, self.string(&b)?);
                let mut s = String::with_capacity(x.len() + y.len());
                s.push_str(&x);
                s.push_str(&y);
                Value::Str(Rc::from(s))
            }
            StrStartsWith => Value::Bool(self.string(&a)?.starts_with(&*self.string(&b)?)),
            StrEndsWith => Value::Bool(self.string(&a)?.ends_with(&*self.string(&b)?)),
            StrContains => Value::Bool(self.string(&a)?.contains(&*self.string(&b)?)),
            StrTrim => Value::Str(Rc::from(self.string(&a)?.trim())),
            StrSplit => {
                let (s, sep) = (self.string(&a)?, self.string(&b)?);
                if sep.is_empty() {
                    return Err(self.trap(TrapCategory::Bounds, "E_TRAP_EMPTY_SEPARATOR", "str::split: the separator is empty."));
                }
                self.stats.allocs += 1;
                Value::Array(Rc::new(s.split(&*sep).map(|p| Value::Str(Rc::from(p))).collect()))
            }
            StrJoin => {
                let xs = self.array(a)?;
                let sep = self.string(&b)?;
                let mut parts = Vec::with_capacity(xs.len());
                for x in xs.iter() {
                    parts.push(self.string(x)?);
                }
                Value::Str(Rc::from(parts.iter().map(|p| &**p).collect::<Vec<&str>>().join(&*sep)))
            }
            ParseInt => {
                let s = self.string(&a)?;
                self.option(s.trim().parse::<i64>().ok().map(Value::Int))?
            }
            ParseFloat => {
                let s = self.string(&a)?;
                self.option(s.trim().parse::<f64>().ok().map(Value::Float))?
            }
            StrSlice => {
                let s = self.string(&a)?;
                let (start, end) = (self.int(&b)?, self.int(&c)?);
                let n = s.chars().count() as i64;
                if start < 0 || end < start || end > n {
                    return Err(self.trap(TrapCategory::Bounds, "E_TRAP_BOUNDS", format!("str::slice: range [{}, {}) is out of bounds for a string of {} characters.", start, end, n)));
                }
                let byte = |ci: i64| s.char_indices().nth(ci as usize).map(|(b, _)| b).unwrap_or(s.len());
                let (bs, be) = (byte(start), byte(end));
                Value::Str(Rc::from(&s[bs..be]))
            }
            ArrayConcat => {
                let x = self.array(a)?;
                let y = self.array(b)?;
                let mut v = Rc::try_unwrap(x).unwrap_or_else(|rc| (*rc).clone());
                v.extend(y.iter().cloned());
                self.stats.allocs += 1;
                Value::Array(Rc::new(v))
            }
            ArrayLen => Value::Int(self.array(a)?.len() as i64),
            ArrayGet => {
                let arr = self.array(a)?;
                let i = self.index(self.int(&b)?, arr.len(), "array access")?;
                arr[i].clone()
            }
            ArraySet => {
                let mut arr = self.array(a)?;
                let i = self.index(self.int(&b)?, arr.len(), "set")?;
                Rc::make_mut(&mut arr)[i] = c;
                Value::Array(arr)
            }
            ArrayPush => {
                let mut arr = self.array(a)?;
                Rc::make_mut(&mut arr).push(b);
                Value::Array(arr)
            }
            Range => {
                let (lo, hi) = (self.int(&a)?, self.int(&b)?);
                let len = (hi as i128 - lo as i128).max(0);
                if len > (1 << 28) {
                    return Err(self.trap(TrapCategory::Bounds, "E_TRAP_BOUNDS", format!("range({}, {}) would have {} elements (the limit is 2^28).", lo, hi, len)));
                }
                self.stats.allocs += 1;
                Value::Array(Rc::new((lo..hi.max(lo)).map(Value::Int).collect()))
            }
            Sum => {
                let arr = self.array(a)?;
                let mut s = 0.0;
                for x in arr.iter() {
                    s += self.float(x)?;
                }
                Value::Float(s)
            }
            Dot => {
                let (x, y) = (self.array(a)?, self.array(b)?);
                if x.len() != y.len() {
                    return Err(self.trap(TrapCategory::Bounds, "E_TRAP_BOUNDS", format!("dot: the arrays have different lengths ({} and {}).", x.len(), y.len())));
                }
                let mut s = 0.0;
                for (p, q) in x.iter().zip(y.iter()) {
                    s += self.float(p)? * self.float(q)?;
                }
                Value::Float(s)
            }
            Scale => {
                let k = self.float(&a)?;
                let arr = self.array(b)?;
                let mut out = Vec::with_capacity(arr.len());
                for x in arr.iter() {
                    out.push(Value::Float(k * self.float(x)?));
                }
                self.stats.allocs += 1;
                Value::Array(Rc::new(out))
            }
            Num(op, kind) => self.num(op, kind, a, b)?,
            StrByteLen => Value::Int(self.string(&a)?.len() as i64),
            StrCharLen => Value::Int(self.string(&a)?.chars().count() as i64),
            StrChars => {
                let s = self.string(&a)?;
                self.stats.allocs += 1;
                Value::Array(Rc::new(s.chars().map(|c| Value::Str(Rc::from(c.to_string()))).collect()))
            }
            FormatSpec => {
                let spec = self.string(&b)?;
                let shown;
                let formatted = match &a {
                    // Above `i64::MAX` an `Int` would wrap negative (Sol M3):
                    // format the unsigned magnitude here. (Post-merge glue:
                    // a `FmtVal::UInt(u64)` in `fmt_spec.rs` replaces
                    // `format_wide_u64`.)
                    Value::U64(n) if *n > i64::MAX as u64 => format_wide_u64(*n, &spec),
                    _ => {
                        let fv = match &a {
                            Value::Int(n) => crate::fmt_spec::FmtVal::Int(*n),
                            Value::U64(n) => crate::fmt_spec::FmtVal::Int(*n as i64),
                            Value::Float(x) => crate::fmt_spec::FmtVal::Float(*x),
                            Value::F32(x) => crate::fmt_spec::FmtVal::Float(*x as f64),
                            Value::Bool(b) => crate::fmt_spec::FmtVal::Bool(*b),
                            Value::Str(s) => crate::fmt_spec::FmtVal::Str(s),
                            other => {
                                shown = show(self.prog, other);
                                crate::fmt_spec::FmtVal::Str(&shown)
                            }
                        };
                        crate::fmt_spec::format_value(fv, &spec)
                    }
                };
                match formatted {
                    Ok(s) => Value::Str(Rc::from(s)),
                    Err(m) => return Err(self.trap(TrapCategory::Conversion, "E_FORMAT_SPEC", m)),
                }
            }
            DebugTrace => {
                let label = self.string(&a)?;
                let line = format!("[debug_trace] {}: {}\n", label, show(self.prog, &b));
                self.host.eprint(&line);
                b
            }
            OpenReadDir | OpenWriteDir => {
                let path = self.string(&a)?;
                let p = std::path::Path::new(&*path);
                let d = if op == OpenReadDir { crate::os_fs::ReadDir::open(p).map(DirValue::Read) } else { crate::os_fs::WriteDir::open(p).map(DirValue::Write) };
                // `Err(IoError)` on failure: the lowering throws it.
                let r = d.map(|d| Value::Dir(Rc::new(d))).map_err(|e| {
                    let mut he = HostIoError::from_os_fs(&e, &path);
                    if he.kind == IoKind::PathEscape {
                        // The root itself may be any path.
                        he.kind = IoKind::InvalidInput;
                    }
                    he.message = format!("cannot open directory: {}", he.message);
                    he
                });
                self.io_result(r, &path)?
            }
            FloorMod => {
                let (x, y) = (self.int(&a)?, self.int(&b)?);
                if y == 0 {
                    return Err(self.div_zero(format!("{} % 0", x)));
                }
                let r = x.wrapping_rem(y);
                Value::Int(if r != 0 && ((r < 0) != (y < 0)) { r + y } else { r })
            }
        })
    }

    /// Fixed-width scalar arithmetic: checked ops trap outside the type's
    /// range (`E_TRAP_OVERFLOW`); `wrapping_*` wrap; `checked_*` return an
    /// `Option`; `saturating_*` clamp.
    fn num(&self, op: NumOp, kind: ScalarKind, a: Value<'p>, b: Value<'p>) -> R<Value<'p>> {
        if kind.is_float() {
            let f = |v: &Value| -> R<f64> {
                match v {
                    Value::Float(x) => Ok(*x),
                    Value::F32(x) => Ok(*x as f64),
                    Value::Int(n) => Ok(*n as f64),
                    _ => Err(self.internal("expected a float")),
                }
            };
            let r = match op {
                NumOp::FromInt => f(&a)?,
                NumOp::FromFloat => f(&a)?,
                NumOp::Neg => -f(&a)?,
                NumOp::Sqrt => f(&a)?.sqrt(),
                NumOp::Exp => f(&a)?.exp(),
                NumOp::Log => f(&a)?.ln(),
                NumOp::Add | NumOp::WrappingAdd | NumOp::SaturatingAdd => f(&a)? + f(&b)?,
                NumOp::Sub | NumOp::WrappingSub | NumOp::SaturatingSub => f(&a)? - f(&b)?,
                NumOp::Mul | NumOp::WrappingMul | NumOp::SaturatingMul => f(&a)? * f(&b)?,
                NumOp::Div => f(&a)? / f(&b)?,
                NumOp::CheckedAdd | NumOp::CheckedSub | NumOp::CheckedMul => return Err(self.internal("checked arithmetic on a float")),
            };
            return Ok(if kind == ScalarKind::F32 { Value::F32(r as f32) } else { Value::Float(r) });
        }
        let i = |v: &Value| -> R<i128> {
            match v {
                Value::Int(n) => Ok(*n as i128),
                Value::U64(n) => Ok(*n as i128),
                Value::Float(x) if x.fract() == 0.0 => Ok(*x as i128),
                _ => Err(self.internal("expected an integer")),
            }
        };
        let (lo, hi) = kind.int_range();
        let width: u32 = match kind {
            ScalarKind::I8 | ScalarKind::U8 => 8,
            ScalarKind::I16 | ScalarKind::U16 => 16,
            ScalarKind::I32 | ScalarKind::U32 => 32,
            _ => 64,
        };
        let signed = lo < 0;
        let wrap = |r: i128| -> i128 {
            let m = 1i128 << width;
            let mut x = r.rem_euclid(m);
            if signed && x > hi {
                x -= m;
            }
            x
        };
        let make = |r: i128| -> Value<'p> {
            if kind == ScalarKind::U64 {
                Value::U64(r as u64)
            } else {
                Value::Int(r as i64)
            }
        };
        let exact = |r: Option<i128>, what: &str| -> R<Value<'p>> {
            match r {
                Some(r) if r >= lo && r <= hi => Ok(make(r)),
                _ => Err(self.trap(TrapCategory::Arithmetic, "E_TRAP_OVERFLOW", format!("Integer overflow: {} does not fit in {}.", what, kind.name()))),
            }
        };
        match op {
            NumOp::FromInt | NumOp::FromFloat => {
                let x = i(&a)?;
                exact(Some(x), &x.to_string())
            }
            NumOp::Neg => {
                let x = i(&a)?;
                exact(Some(-x), &format!("-({})", x))
            }
            NumOp::Add | NumOp::Sub | NumOp::Mul | NumOp::Div => {
                let (x, y) = (i(&a)?, i(&b)?);
                let (r, sym) = match op {
                    NumOp::Add => (x.checked_add(y), "+"),
                    NumOp::Sub => (x.checked_sub(y), "-"),
                    NumOp::Mul => (x.checked_mul(y), "*"),
                    _ => {
                        if y == 0 {
                            return Err(self.div_zero(format!("{} / 0", x)));
                        }
                        (x.checked_div(y), "/")
                    }
                };
                exact(r, &format!("{} {} {}", x, sym, y))
            }
            NumOp::WrappingAdd => Ok(make(wrap(i(&a)? + i(&b)?))),
            NumOp::WrappingSub => Ok(make(wrap(i(&a)? - i(&b)?))),
            NumOp::WrappingMul => Ok(make(wrap(i(&a)?.wrapping_mul(i(&b)?)))),
            NumOp::CheckedAdd | NumOp::CheckedSub | NumOp::CheckedMul => {
                let (x, y) = (i(&a)?, i(&b)?);
                let r = match op {
                    NumOp::CheckedAdd => x.checked_add(y),
                    NumOp::CheckedSub => x.checked_sub(y),
                    _ => x.checked_mul(y),
                };
                self.option(r.filter(|r| *r >= lo && *r <= hi).map(make))
            }
            NumOp::SaturatingAdd | NumOp::SaturatingSub | NumOp::SaturatingMul => {
                let (x, y) = (i(&a)?, i(&b)?);
                let r = match op {
                    NumOp::SaturatingAdd => x.saturating_add(y),
                    NumOp::SaturatingSub => x.saturating_sub(y),
                    _ => x.saturating_mul(y),
                };
                Ok(make(r.clamp(lo, hi)))
            }
            NumOp::Sqrt | NumOp::Exp | NumOp::Log => Err(self.internal("float operation on an integer")),
        }
    }

    /// A scoped directory-capability operation, confined by `os_fs`.
    fn dir_op(&mut self, d: &DirValue, op: &str, args: Vec<Value<'p>>) -> R<Value<'p>> {
        let s = |i: usize| -> R<Rc<str>> {
            match args.get(i) {
                Some(Value::Str(s)) => Ok(s.clone()),
                _ => Err(self.internal(format!("`{}` received arguments of the wrong type", op))),
            }
        };
        let p = s(0)?;
        let io = |e: crate::os_fs::OsFsError| HostIoError::from_os_fs(&e, &p);
        let r = match (d, op) {
            (DirValue::Read(r), "read_at") => r.read_text(&p).map(|t| Value::Str(Rc::from(t))).map_err(io),
            (DirValue::Read(r), "list_at") => r.list_dir(&p).map(|xs| Value::Array(Rc::new(xs.into_iter().map(|x| Value::Str(Rc::from(x))).collect()))).map_err(io),
            (DirValue::Write(w), "write_at") => {
                let c = s(1)?;
                w.write_text(&p, &c).map(|_| Value::Unit).map_err(io)
            }
            _ => return Err(self.trap(TrapCategory::UnhandledEffect, "E_UNHANDLED_EFFECT", format!("this directory handle does not provide `{}`", op))),
        };
        self.io_result(r, &p)
    }

    /// A host I/O outcome as the program's `Result[_, IoError]`.
    fn io_result(&self, r: Result<Value<'p>, HostIoError>, path: &str) -> R<Value<'p>> {
        let prog = self.prog;
        let (Some(rt), Some(et), Some(kt)) = (prog.std_type("Result"), prog.std_type("IoError"), prog.std_type("IoErrorKind")) else {
            return Err(self.internal("std Result / IoError is missing"));
        };
        Ok(match r {
            Ok(v) => Value::Ctor(rt, 0, Rc::from(vec![v])),
            Err(e) => {
                let kind = Value::Ctor(kt, e.kind.tag(), self.empty.clone());
                let err = Value::Ctor(et, 0, Rc::from(vec![kind, Value::Str(Rc::from(path)), Value::Str(Rc::from(e.message))]));
                Value::Ctor(rt, 1, Rc::from(vec![err]))
            }
        })
    }
}

/// Run `f` on a thread with a large stack (deep values drop, compare and
/// render recursively).
fn on_big_stack<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    std::thread::scope(|s| match std::thread::Builder::new().name("ker-eval".into()).stack_size(EVAL_STACK_BYTES).spawn_scoped(s, f) {
        Ok(h) => h.join().unwrap_or_else(|p| std::panic::resume_unwind(p)),
        Err(e) => panic!("cannot start the evaluator thread: {}", e),
    })
}

// ===========================================================================
// Running programs

/// What a completed run produced.
#[derive(Clone, Debug, PartialEq)]
pub struct RunOutcome {
    /// The entry function's return value, rendered with `Show`.
    pub value: String,
    /// Counters for the whole run.
    pub stats: EvalStats,
}

/// Run `main` with the real process as host.
pub fn run_main(program: &Program) -> Result<(), EvalError> {
    let mut host = StdHost::new();
    run_main_with(program, &mut host).map(|_| ())
}

/// Run `main` against `host`.
pub fn run_main_with(program: &Program, host: &mut dyn HostEnv) -> Result<RunOutcome, EvalError> {
    let Some(entry) = program.entry else {
        return Err(EvalError::new(TrapCategory::Internal, "E_NO_MAIN", "This program has no `main` function to run."));
    };
    run_function_with(program, entry, host)
}

/// Initialize every top-level constant (on a capture host) and discard the
/// values: whether the program's globals can all be built. The REPL runs this
/// on a candidate session before committing a redefinition (Review C6).
pub fn init_globals_only(program: &Program) -> Result<(), EvalError> {
    on_big_stack(move || {
        let moves = Moves::build(program);
        let mut host = CaptureHost::new();
        let mut m = Machine::new(program, &moves, &mut host);
        m.init_globals()
    })
}

/// Run a zero-parameter function (after initializing globals) against `host`.
pub fn run_function_with(program: &Program, func: FnId, host: &mut dyn HostEnv) -> Result<RunOutcome, EvalError> {
    on_big_stack(move || {
        let moves = Moves::build(program);
        let mut m = Machine::new(program, &moves, host);
        m.init_globals()?;
        let v = m.call(func, Vec::new())?;
        Ok(RunOutcome { value: show(program, &v), stats: m.stats })
    })
}

// ===========================================================================
// Tests and properties

/// Options for [`run_tests`].
#[derive(Clone, Debug, PartialEq)]
pub struct TestOptions {
    pub seed: u64,
    /// Samples per `prop`.
    pub samples: u32,
    /// Run only tests whose name contains this text.
    pub filter: Option<String>,
    /// Match `filter` against the whole name instead of a substring (replay
    /// commands use this, so `--filter one` cannot also select `one more`).
    pub exact: bool,
    /// Phrase replay hints as REPL `:test` commands instead of `ker test`.
    pub repl_replay: bool,
    /// Source path used in replay commands.
    pub file: Option<String>,
    /// Parameter names of each `prop`, in [`Program::props`] order.
    pub prop_param_names: Vec<Vec<String>>,
    /// Upper bound on shrinking attempts per failing property.
    pub max_shrinks: u32,
}

impl Default for TestOptions {
    fn default() -> Self {
        TestOptions { seed: DEFAULT_SEED, samples: DEFAULT_SAMPLES, filter: None, exact: false, repl_replay: false, file: None, prop_param_names: Vec::new(), max_shrinks: 2000 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TestKind {
    Test,
    Prop,
}

impl TestKind {
    pub fn as_str(self) -> &'static str {
        match self {
            TestKind::Test => "test",
            TestKind::Prop => "prop",
        }
    }
}

/// A failing property's counterexample.
#[derive(Clone, Debug, PartialEq)]
pub struct Counterexample {
    pub seed: u64,
    /// Samples that passed before the failure.
    pub passed_samples: u32,
    pub params: Vec<String>,
    /// The generated failing input, one rendered value per parameter.
    pub raw_counterexample: Vec<String>,
    /// The input after shrinking.
    pub shrunk_counterexample: Vec<String>,
    pub shrink_steps: u32,
    /// `returned false`, or the trap the shrunk input causes.
    pub failure: String,
    pub replay_cmd: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TestOutcome {
    pub kind: TestKind,
    pub name: String,
    pub passed: bool,
    pub source: u32,
    pub span: Span,
    /// Samples run (properties).
    pub samples_run: u32,
    /// The trap that failed a test (or the shrunk property input).
    pub error: Option<EvalError>,
    pub counterexample: Option<Counterexample>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TestReport {
    pub seed: u64,
    pub samples: u32,
    pub file: Option<String>,
    pub outcomes: Vec<TestOutcome>,
    /// Initializing top-level constants failed (nothing ran).
    pub setup_error: Option<EvalError>,
}

fn fnv1a(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// The command that reruns exactly one property with the same inputs.
fn replay_command(opts: &TestOptions, name: &str) -> String {
    let samples = if opts.samples != DEFAULT_SAMPLES { format!(" --samples {}", opts.samples) } else { String::new() };
    if opts.repl_replay {
        // The REPL takes the rest of the line as the name, so it needs no quoting.
        format!(":test --seed {}{} --exact {}", opts.seed, samples, name)
    } else {
        format!("ker test --seed {}{} --exact --filter {} {}", opts.seed, samples, shell_quote(name), shell_quote(opts.file.as_deref().unwrap_or("FILE.ker")))
    }
}

fn shell_quote(s: &str) -> String {
    if !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || "-_./:".contains(c)) {
        s.to_string()
    } else {
        format!("'{}'", s.replace('\'', "'\\''"))
    }
}

/// Run every `test` and `prop` of `program` hermetically.
pub fn run_tests(program: &Program, opts: &TestOptions) -> TestReport {
    on_big_stack(move || {
        let moves = Moves::build(program);
        let mut host = CaptureHost::new();
        let mut m = Machine::new(program, &moves, &mut host);
        let mut report = TestReport { seed: opts.seed, samples: opts.samples, file: opts.file.clone(), outcomes: Vec::new(), setup_error: None };
        if let Err(e) = m.init_globals() {
            report.setup_error = Some(e);
            return report;
        }
        let wanted = |name: &str| opts.filter.as_ref().map(|f| if opts.exact { name == f } else { name.contains(f.as_str()) }).unwrap_or(true);
        for t in &program.tests {
            if !wanted(&t.name) {
                continue;
            }
            let r = m.call(t.func, Vec::new());
            report.outcomes.push(TestOutcome { kind: TestKind::Test, name: t.name.clone(), passed: r.is_ok(), source: t.source, span: t.span, samples_run: 0, error: r.err(), counterexample: None });
        }
        for (pi, p) in program.props.iter().enumerate() {
            if !wanted(&p.name) {
                continue;
            }
            let names = opts.prop_param_names.get(pi).cloned().unwrap_or_default();
            report.outcomes.push(run_prop(&mut m, p, opts, names));
        }
        report
    })
}

enum PropRun {
    Pass,
    False,
    Trap(EvalError),
}

fn check_once<'p>(m: &mut Machine<'p, '_>, func: FnId, args: Vec<Value<'p>>) -> PropRun {
    match m.call(func, args) {
        Ok(Value::Bool(true)) => PropRun::Pass,
        Ok(Value::Bool(false)) => PropRun::False,
        Ok(_) => PropRun::Trap(EvalError::new(TrapCategory::Internal, "E_TRAP_INTERNAL", "property did not return a Bool")),
        Err(e) => PropRun::Trap(e),
    }
}

fn run_prop<'p>(m: &mut Machine<'p, '_>, p: &'p PropDef, opts: &TestOptions, names: Vec<String>) -> TestOutcome {
    let prog = m.prog;
    let samples = opts.samples.max(1);
    let mut rng = SplitMix64(opts.seed ^ fnv1a(&p.name));
    let mut outcome = TestOutcome { kind: TestKind::Prop, name: p.name.clone(), passed: true, source: p.source, span: p.span, samples_run: 0, error: None, counterexample: None };
    let names: Vec<String> = if names.len() == p.params.len() { names } else { (1..=p.params.len()).map(|i| format!("arg{}", i)).collect() };
    let inhabit = Inhabit::new(prog);
    for i in 0..samples {
        let size = ((i as u64 * 31) / samples as u64).min(30) as u32;
        let mut gen = Gen { prog, rng: &mut rng, depth: 0, inhabit: &inhabit };
        let args: Result<Vec<Value<'p>>, String> = p.params.iter().map(|t| gen.gen(t, size)).collect();
        let args = match args {
            Ok(a) => a,
            Err(msg) => {
                outcome.passed = false;
                outcome.error = Some(EvalError { category: TrapCategory::Internal, code: "E_PROP_GEN".into(), message: msg, source: Some(p.source), span: Some(p.span), is_unhandled_throw: false });
                return outcome;
            }
        };
        outcome.samples_run = i + 1;
        let first = check_once(m, p.func, args.clone());
        if matches!(first, PropRun::Pass) {
            continue;
        }
        // Shrink greedily: accept the first simpler input that still fails.
        let raw: Vec<String> = args.iter().map(|v| show(prog, v)).collect();
        let mut cur = args;
        let mut failure = first;
        let mut steps = 0u32;
        let mut attempts = 0u32;
        'outer: loop {
            for j in 0..cur.len() {
                for cand in shrink_value(&inhabit, &cur[j], &p.params[j]) {
                    if attempts >= opts.max_shrinks {
                        break 'outer;
                    }
                    attempts += 1;
                    let mut trial = cur.clone();
                    trial[j] = cand;
                    let r = check_once(m, p.func, trial.clone());
                    if !matches!(r, PropRun::Pass) {
                        cur = trial;
                        failure = r;
                        steps += 1;
                        continue 'outer;
                    }
                }
            }
            break;
        }
        let failure_text = match &failure {
            PropRun::False => "returned false".to_string(),
            PropRun::Trap(e) => format!("trapped: {} [{}]", e.message, e.category),
            PropRun::Pass => String::new(),
        };
        let replay = replay_command(opts, &p.name);
        outcome.passed = false;
        outcome.error = match failure {
            PropRun::Trap(e) => Some(e),
            _ => None,
        };
        outcome.counterexample = Some(Counterexample {
            seed: opts.seed,
            passed_samples: i,
            params: names,
            raw_counterexample: raw,
            shrunk_counterexample: cur.iter().map(|v| show(prog, v)).collect(),
            shrink_steps: steps,
            failure: failure_text,
            replay_cmd: replay,
        });
        return outcome;
    }
    outcome
}

// ---- generation -----------------------------------------------------------

const STRING_ALPHABET: &[char] = &[
    'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z', 'A', 'B', 'Z', '0', '1', '2', '9', ' ', '_', '-', '.', ',', '!', '/', '"', '\\',
];
const STRING_EXOTIC: &[char] = &['é', 'λ', 'ß', '中', '🙂', '\n', '\t'];

struct Gen<'p, 'r> {
    prog: &'p Program,
    rng: &'r mut SplitMix64,
    depth: u32,
    inhabit: &'r Inhabit<'p>,
}

/// Whether values of `t` can contain a value of the ADT `idx`, directly or
/// through other ADTs' constructor fields (mutual recursion).
fn type_reaches(prog: &Program, t: &IrType, idx: TypeIdx) -> bool {
    let mut seen: HashSet<TypeIdx> = HashSet::new();
    let mut stack: Vec<&IrType> = vec![t];
    while let Some(t) = stack.pop() {
        match t {
            IrType::Adt(i, args) => {
                if *i == idx {
                    return true;
                }
                stack.extend(args.iter());
                if seen.insert(*i) {
                    if let Some(td) = prog.types.get(i.index()) {
                        stack.extend(td.ctors.iter().flat_map(|c| c.fields.iter()));
                    }
                }
            }
            IrType::Array(t) => stack.push(t),
            IrType::Tuple(ts) => stack.extend(ts.iter()),
            IrType::Record(fs) => stack.extend(fs.iter().map(|(_, t)| t)),
            IrType::Fn(ps, r) | IrType::Cont(ps, r) => {
                stack.extend(ps.iter());
                stack.push(r);
            }
            _ => {}
        }
    }
    false
}

/// The program's own copy of a record label (values borrow labels from the
/// program, while generated types may be substituted copies).
fn program_label<'p>(prog: &'p Program, n: &str) -> &'p str {
    fn find<'a>(t: &'a IrType, n: &str) -> Option<&'a str> {
        match t {
            IrType::Record(fs) => fs.iter().find(|(l, _)| l == n).map(|(l, _)| l.as_str()).or_else(|| fs.iter().find_map(|(_, t)| find(t, n))),
            IrType::Array(t) => find(t, n),
            IrType::Tuple(ts) | IrType::Adt(_, ts) => ts.iter().find_map(|t| find(t, n)),
            IrType::Fn(ps, r) | IrType::Cont(ps, r) => ps.iter().find_map(|t| find(t, n)).or_else(|| find(r, n)),
            _ => None,
        }
    }
    prog.props
        .iter()
        .flat_map(|p| p.params.iter())
        .chain(prog.types.iter().flat_map(|t| t.ctors.iter().flat_map(|c| c.fields.iter())))
        .chain(prog.functions.iter().flat_map(|f| f.params.iter().map(|(_, t)| t)))
        .find_map(|t| find(t, n))
        .unwrap_or("?")
}

/// Instances the inhabitability analysis explores before treating the rest
/// as not finitely inhabitable (polymorphic recursion can reach infinitely
/// many instances; this under-approximates, which stays sound).
const INHABIT_CAP: usize = 512;
/// Hard nesting limit for generated values, independent of the rank-guided
/// descent (which already terminates).
const GEN_MAX_DEPTH: u32 = 512;

/// Least-fixed-point finite inhabitability of ADT instances (Review C2).
///
/// A constructor is finitely inhabitable when every field type is; its rank
/// is one more than the largest rank among its fields (scalars, arrays and
/// maps rank 0, since arrays and maps can be empty). An instance's rank is
/// its smallest constructor rank. Ranks start at infinity and only decrease,
/// so the iteration reaches the least fixed point; at that point a
/// minimum-rank constructor's fields all have strictly smaller ranks, which
/// is what makes base-case generation and [`minimal`] terminate even through
/// mutual recursion (`type A = Aa(B)`, `type B = Bb(A) | Bz`).
struct Inhabit<'p> {
    prog: &'p Program,
    /// Instance key → (instance, per-constructor rank; `None` = no finite value).
    ranks: std::cell::RefCell<HashMap<String, (IrType, Vec<Option<u32>>)>>,
}

fn inst_key(idx: TypeIdx, args: &[IrType]) -> String {
    format!("{}:{:?}", idx.0, args)
}

impl<'p> Inhabit<'p> {
    fn new(prog: &'p Program) -> Inhabit<'p> {
        Inhabit { prog, ranks: std::cell::RefCell::new(HashMap::new()) }
    }

    /// Analyse every ADT instance reachable from `t` (no-op when known).
    fn ensure(&self, t: &IrType) {
        let mut fresh = Vec::new();
        {
            let ranks = self.ranks.borrow();
            let mut stack = vec![t.clone()];
            let mut seen: HashSet<String> = HashSet::new();
            while let Some(t) = stack.pop() {
                match &t {
                    IrType::Adt(idx, args) => {
                        let key = inst_key(*idx, args);
                        if ranks.contains_key(&key) || !seen.insert(key) || ranks.len() + fresh.len() >= INHABIT_CAP {
                            continue;
                        }
                        if let Some(td) = self.prog.types.get(idx.index()) {
                            for c in &td.ctors {
                                for f in &c.fields {
                                    stack.push(f.subst(args));
                                }
                            }
                            fresh.push(t.clone());
                        }
                    }
                    IrType::Array(e) => stack.push((**e).clone()),
                    IrType::Tuple(ts) => stack.extend(ts.iter().cloned()),
                    IrType::Record(fs) => stack.extend(fs.iter().map(|(_, t)| t.clone())),
                    _ => {}
                }
            }
        }
        if fresh.is_empty() {
            return;
        }
        let mut ranks = self.ranks.borrow_mut();
        for t in fresh {
            if let IrType::Adt(idx, args) = &t {
                let n = self.prog.types.get(idx.index()).map(|td| td.ctors.len()).unwrap_or(0);
                ranks.insert(inst_key(*idx, args), (t.clone(), vec![None; n]));
            }
        }
        // Bellman-Ford style relaxation to the least fixed point.
        loop {
            let mut changed = false;
            let keys: Vec<String> = ranks.keys().cloned().collect();
            for key in keys {
                let (inst, cur) = ranks[&key].clone();
                let IrType::Adt(idx, args) = &inst else { continue };
                let Some(td) = self.prog.types.get(idx.index()) else { continue };
                for (j, c) in td.ctors.iter().enumerate() {
                    let mut worst = Some(0u32);
                    for f in &c.fields {
                        worst = match (worst, type_rank(&ranks, &f.subst(args))) {
                            (Some(a), Some(b)) => Some(a.max(b)),
                            _ => None,
                        };
                    }
                    if let Some(r) = worst.map(|w| w + 1) {
                        if cur[j].is_none_or(|old| r < old) {
                            if let Some(e) = ranks.get_mut(&key) {
                                e.1[j] = Some(r);
                            }
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    /// Per-constructor ranks of an ADT instance.
    fn ctor_ranks(&self, idx: TypeIdx, args: &[IrType]) -> Vec<Option<u32>> {
        self.ensure(&IrType::Adt(idx, args.to_vec()));
        let n = self.prog.types.get(idx.index()).map(|td| td.ctors.len()).unwrap_or(0);
        self.ranks.borrow().get(&inst_key(idx, args)).map(|e| e.1.clone()).unwrap_or_else(|| vec![None; n])
    }

    /// Whether `t` has a finite value the generator can build.
    fn finite(&self, t: &IrType) -> bool {
        self.ensure(t);
        type_rank(&self.ranks.borrow(), t).is_some()
    }
}

/// The rank of a type under the current (partial) analysis.
fn type_rank(ranks: &HashMap<String, (IrType, Vec<Option<u32>>)>, t: &IrType) -> Option<u32> {
    match t {
        IrType::Int | IrType::Float | IrType::Bool | IrType::Unit | IrType::String | IrType::Array(_) => Some(0),
        IrType::Tuple(ts) => ts.iter().try_fold(0u32, |a, t| type_rank(ranks, t).map(|b| a.max(b))),
        IrType::Record(fs) => fs.iter().try_fold(0u32, |a, (_, t)| type_rank(ranks, t).map(|b| a.max(b))),
        IrType::Adt(idx, args) => ranks.get(&inst_key(*idx, args)).and_then(|e| e.1.iter().flatten().min().copied()),
        _ => None,
    }
}

impl<'p> Gen<'p, '_> {
    fn gen(&mut self, ty: &IrType, size: u32) -> Result<Value<'p>, String> {
        if self.depth > GEN_MAX_DEPTH {
            return Err(format!("`prop` gave up generating a value of `{}`: values nest more than {} levels deep.", type_name(self.prog, ty), GEN_MAX_DEPTH));
        }
        let s = size as i64;
        Ok(match ty {
            IrType::Int => Value::Int(match self.rng.below(10) {
                0 => [0, 1, -1, 2, -2][self.rng.below(5) as usize],
                1 => self.rng.range_i64(-1_000_000, 1_000_000),
                _ => self.rng.range_i64(-s, s),
            }),
            IrType::Float => Value::Float(match self.rng.below(10) {
                0 => [0.0, 1.0, -1.0, 0.5, -0.5][self.rng.below(5) as usize],
                1 => (self.rng.next_f64() * 2.0 - 1.0) * 1e6,
                _ => (self.rng.next_f64() * 2.0 - 1.0) * (s.max(1) as f64),
            }),
            IrType::Bool => Value::Bool(self.rng.below(2) == 1),
            IrType::Unit => Value::Unit,
            IrType::String => {
                let len = self.rng.below(size.min(16) as u64 + 1);
                let mut out = String::new();
                for _ in 0..len {
                    if self.rng.below(16) == 0 {
                        out.push(STRING_EXOTIC[self.rng.below(STRING_EXOTIC.len() as u64) as usize]);
                    } else {
                        out.push(STRING_ALPHABET[self.rng.below(STRING_ALPHABET.len() as u64) as usize]);
                    }
                }
                Value::Str(Rc::from(out))
            }
            IrType::Tuple(ts) => {
                let mut xs = Vec::with_capacity(ts.len());
                for t in ts {
                    xs.push(self.gen(t, size)?);
                }
                Value::Tuple(Rc::from(xs))
            }
            IrType::Record(fs) => {
                let mut xs: Vec<(&'p str, Value<'p>)> = Vec::with_capacity(fs.len());
                for (n, t) in fs {
                    let v = self.gen(t, size)?;
                    xs.push((program_label(self.prog, n), v));
                }
                Value::Record(Rc::from(xs))
            }
            IrType::Array(t) => {
                let len = if self.depth > 6 || !self.inhabit.finite(t) { 0 } else { self.rng.below(size.min(32) as u64 + 1) };
                self.depth += 1;
                let mut xs = Vec::with_capacity(len as usize);
                for _ in 0..len {
                    xs.push(self.gen(t, size)?);
                }
                self.depth -= 1;
                Value::Array(Rc::new(xs))
            }
            IrType::Adt(idx, args) => self.gen_adt(*idx, args, size)?,
            other => return Err(format!("`prop` cannot generate values of type `{}`; take data parameters and build functions inside the property.", type_name(self.prog, other))),
        })
    }

    fn gen_adt(&mut self, idx: TypeIdx, args: &[IrType], size: u32) -> Result<Value<'p>, String> {
        let prog = self.prog;
        let td = prog.types.get(idx.index()).ok_or("unknown type")?;
        if td.ctors.is_empty() {
            return Err(format!("`prop` cannot generate a value of `{}`: it has no constructors.", td.name));
        }
        let ranks = self.inhabit.ctor_ranks(idx, args);
        let Some(min_rank) = ranks.iter().flatten().min().copied() else {
            return Err(format!("`prop` cannot generate a finite value of `{}`: every constructor needs another value of a type with no finite values.", type_name(prog, &IrType::Adt(idx, args.to_vec()))));
        };
        let rec: Vec<usize> = td.ctors.iter().map(|c| c.fields.iter().filter(|f| type_reaches(prog, f, idx)).count()).collect();
        let choice = if size == 0 || self.depth > 24 {
            // Minimum-rank constructors: their fields strictly descend in rank.
            let base: Vec<usize> = (0..td.ctors.len()).filter(|&i| ranks[i] == Some(min_rank)).collect();
            base[self.rng.below(base.len() as u64) as usize]
        } else {
            // Only finitely inhabitable constructors can be completed.
            let weights: Vec<u64> = (0..td.ctors.len()).map(|i| if ranks[i].is_none() { 0 } else if rec[i] == 0 { 1 } else { 1 + size as u64 / 2 }).collect();
            let total: u64 = weights.iter().sum();
            let mut pick = self.rng.below(total);
            let mut chosen = 0;
            for (i, w) in weights.iter().enumerate() {
                if *w == 0 {
                    continue;
                }
                if pick < *w {
                    chosen = i;
                    break;
                }
                pick -= w;
            }
            chosen
        };
        let ctor = &td.ctors[choice];
        let r = rec[choice].max(1) as u32;
        self.depth += 1;
        let mut fields = Vec::with_capacity(ctor.fields.len());
        for f in &ctor.fields {
            let ft = f.subst(args);
            let fsize = if type_reaches(prog, f, idx) { size.saturating_sub(1) / r } else { size };
            fields.push(self.gen(&ft, fsize)?);
        }
        self.depth -= 1;
        Ok(normalize_collection(Value::Ctor(idx, choice as u32, Rc::from(fields))))
    }
}

/// Restore the `std::dict` invariants on a generated or shrunk collection:
/// keys are distinct under `key_cmp` (the first occurrence wins), and the
/// sorted kinds keep them in `key_cmp` order. Without this a `prop` over
/// `Dict[k, v]` could see `[0: false, 0: false]`, a value no program can build.
fn normalize_collection(v: Value<'_>) -> Value<'_> {
    let Value::Ctor(idx, tag, fields) = &v else { return v };
    let Some(kind) = collection_kind(*idx) else { return v };
    let Some(Value::Array(es)) = fields.first() else { return v };
    fn key<'a, 'p>(e: &'a Value<'p>) -> &'a Value<'p> {
        match e {
            Value::Tuple(kv) if kv.len() == 2 => &kv[0],
            other => other,
        }
    }
    let mut out: Vec<Value> = Vec::with_capacity(es.len());
    for e in es.iter() {
        if !out.iter().any(|o| key_cmp(key(o), key(e)) == Ordering::Equal) {
            out.push(e.clone());
        }
    }
    if matches!(kind, "SortedDict" | "SortedSet") {
        out.sort_by(|a, b| key_cmp(key(a), key(b)));
    }
    Value::Ctor(*idx, *tag, Rc::from(vec![Value::Array(Rc::new(out))]))
}

// ---- shrinking ------------------------------------------------------------

fn shrink_int(n: i64) -> Vec<i64> {
    if n == 0 {
        return vec![];
    }
    let mut out = vec![0];
    if n < 0 && n != i64::MIN {
        out.push(-n);
    }
    let mut i = n / 2;
    while i != 0 {
        let c = n - i;
        if !out.contains(&c) {
            out.push(c);
        }
        i /= 2;
    }
    out
}

fn shrink_float(x: f64) -> Vec<f64> {
    if x == 0.0 {
        return vec![];
    }
    if !x.is_finite() {
        return vec![0.0];
    }
    let mut out = vec![0.0];
    if x.trunc() != x {
        out.push(x.trunc());
    }
    if x.abs() >= 2.0 {
        out.push((x / 2.0).trunc());
    }
    if x < 0.0 {
        out.push(-x);
    }
    out
}

fn shrink_seq<'p>(xs: &[Value<'p>], shrink_elem: &dyn Fn(&Value<'p>) -> Vec<Value<'p>>) -> Vec<Vec<Value<'p>>> {
    let n = xs.len();
    let mut out = Vec::new();
    if n == 0 {
        return out;
    }
    out.push(Vec::new());
    if n > 1 {
        out.push(xs[..n / 2].to_vec());
        out.push(xs[n / 2..].to_vec());
        for i in 0..n.min(32) {
            let mut v = xs.to_vec();
            v.remove(i);
            out.push(v);
        }
    }
    for i in 0..n.min(32) {
        for c in shrink_elem(&xs[i]) {
            let mut v = xs.to_vec();
            v[i] = c;
            out.push(v);
        }
    }
    out
}

/// A smallest value of a type (for shrinking a constructor toward a smaller
/// one): a minimum-rank constructor at every ADT, so it always terminates
/// and is `None` exactly when the type has no finite value.
fn minimal<'p>(inh: &Inhabit<'p>, t: &IrType) -> Option<Value<'p>> {
    let prog = inh.prog;
    Some(match t {
        IrType::Int => Value::Int(0),
        IrType::Float => Value::Float(0.0),
        IrType::Bool => Value::Bool(false),
        IrType::String => Value::Str(Rc::from("")),
        IrType::Unit => Value::Unit,
        IrType::Tuple(ts) => Value::Tuple(Rc::from(ts.iter().map(|t| minimal(inh, t)).collect::<Option<Vec<_>>>()?)),
        IrType::Record(fs) => {
            let vals = fs.iter().map(|(n, t)| Some((program_label(prog, n), minimal(inh, t)?))).collect::<Option<Vec<_>>>()?;
            Value::Record(Rc::from(vals))
        }
        IrType::Array(_) => Value::Array(Rc::new(Vec::new())),
        IrType::Adt(idx, args) => {
            let td = prog.types.get(idx.index())?;
            let ranks = inh.ctor_ranks(*idx, args);
            let min = ranks.iter().flatten().min().copied()?;
            let i = ranks.iter().position(|r| *r == Some(min))?;
            let fields = td.ctors[i].fields.iter().map(|f| minimal(inh, &f.subst(args))).collect::<Option<Vec<_>>>()?;
            Value::Ctor(*idx, i as u32, Rc::from(fields))
        }
        _ => return None,
    })
}

/// Strictly simpler candidates for `v`, most aggressive first.
fn shrink_value<'p>(inh: &Inhabit<'p>, v: &Value<'p>, ty: &IrType) -> Vec<Value<'p>> {
    let prog = inh.prog;
    match (v, ty) {
        (Value::Int(n), _) => shrink_int(*n).into_iter().map(Value::Int).collect(),
        (Value::Float(x), _) => shrink_float(*x).into_iter().map(Value::Float).collect(),
        (Value::Bool(true), _) => vec![Value::Bool(false)],
        (Value::Str(s), _) => {
            let chars: Vec<char> = s.chars().collect();
            let n = chars.len();
            let mut out: Vec<String> = Vec::new();
            if n > 0 {
                out.push(String::new());
            }
            if n > 1 {
                out.push(chars[..n / 2].iter().collect());
                out.push(chars[n / 2..].iter().collect());
                for i in 0..n.min(32) {
                    let mut c = chars.clone();
                    c.remove(i);
                    out.push(c.into_iter().collect());
                }
            }
            for i in 0..n.min(32) {
                if chars[i] != 'a' {
                    let mut c = chars.clone();
                    c[i] = 'a';
                    out.push(c.into_iter().collect());
                }
            }
            out.into_iter().map(|s| Value::Str(Rc::from(s))).collect()
        }
        (Value::Tuple(xs), IrType::Tuple(ts)) => {
            let mut out = Vec::new();
            for (i, t) in ts.iter().enumerate().take(xs.len()) {
                for c in shrink_value(inh, &xs[i], t) {
                    let mut v = xs.to_vec();
                    v[i] = c;
                    out.push(Value::Tuple(Rc::from(v)));
                }
            }
            out
        }
        (Value::Record(fs), IrType::Record(ts)) => {
            let mut out = Vec::new();
            for (i, (_, t)) in ts.iter().enumerate().take(fs.len()) {
                for c in shrink_value(inh, &fs[i].1, t) {
                    let mut v = fs.to_vec();
                    v[i].1 = c;
                    out.push(Value::Record(Rc::from(v)));
                }
            }
            out
        }
        (Value::Array(xs), IrType::Array(t)) => {
            let t: &IrType = t;
            shrink_seq(xs, &|e| shrink_value(inh, e, t)).into_iter().map(|v| Value::Array(Rc::new(v))).collect()
        }
        (Value::Ctor(_, tag, fields), IrType::Adt(idx, args)) => {
            let Some(td) = prog.types.get(idx.index()) else { return vec![] };
            let mut out = Vec::new();
            // 1. A smaller (earlier, non-recursive) constructor. Recursion is
            // transitive: under `type A = Aa(B) | Az; type B = Bb(A)`, `Aa`
            // is recursive, and offering `Aa(Bb(Az))` for `Az` would grow it.
            for (i, c) in td.ctors.iter().enumerate().take(*tag as usize) {
                if c.fields.iter().any(|f| type_reaches(prog, f, *idx)) {
                    continue;
                }
                if let Some(fs) = c.fields.iter().map(|f| minimal(inh, &f.subst(args))).collect::<Option<Vec<_>>>() {
                    out.push(Value::Ctor(*idx, i as u32, Rc::from(fs)));
                }
            }
            let Some(ctor) = td.ctors.get(*tag as usize) else { return out };
            // 2. A sub-term of the same type (`Cons(x, rest)` → `rest`).
            for (f, fv) in ctor.fields.iter().zip(fields.iter()) {
                if f.subst(args) == *ty {
                    out.push(fv.clone());
                }
            }
            // 3. Shrink one field in place.
            for (i, f) in ctor.fields.iter().enumerate().take(fields.len()) {
                let ft = f.subst(args);
                for c in shrink_value(inh, &fields[i], &ft) {
                    let mut v = fields.to_vec();
                    v[i] = c;
                    out.push(normalize_collection(Value::Ctor(*idx, *tag, Rc::from(v))));
                }
            }
            out
        }
        _ => vec![],
    }
}

// ---- reporting ------------------------------------------------------------

fn span_json(sources: Option<&SourceMap>, source: u32, span: Span) -> Json {
    let mut o = Json::obj().with("start", span.start).with("end", span.end);
    if let Some(f) = sources.and_then(|sm| sm.files().get(source as usize)) {
        let a = f.line_col(span.start);
        o = o.with("line", a.line).with("col", a.col);
    }
    o
}

fn seed_json(seed: u64) -> Json {
    if seed <= i64::MAX as u64 {
        Json::Int(seed as i64)
    } else {
        Json::Str(seed.to_string())
    }
}

impl TestReport {
    pub fn passed(&self) -> usize {
        self.outcomes.iter().filter(|o| o.passed).count()
    }

    pub fn failed(&self) -> usize {
        self.outcomes.iter().filter(|o| !o.passed).count() + self.setup_error.is_some() as usize
    }

    pub fn ok(&self) -> bool {
        self.failed() == 0
    }

    /// Human-readable summary.
    pub fn render(&self, prog_sources: &[String], sources: Option<&SourceMap>) -> String {
        let mut out = String::new();
        let file = self.file.as_deref().unwrap_or("program");
        out.push_str(&format!("running {} test(s) from {} (seed {}, {} samples per prop)\n", self.outcomes.len(), file, self.seed, self.samples));
        if let Some(e) = &self.setup_error {
            out.push_str("\nInitializing top-level constants failed, so no test ran:\n\n");
            out.push_str(&e.render(prog_sources, sources));
        }
        for o in &self.outcomes {
            let label = match o.kind {
                TestKind::Test => format!("test {:?}", o.name),
                TestKind::Prop => format!("prop {:?} ({} samples)", o.name, o.samples_run),
            };
            if o.passed {
                out.push_str(&format!("  ok    {}\n", label));
                continue;
            }
            out.push_str(&format!("  FAIL  {}\n", label));
            if let Some(cx) = &o.counterexample {
                let fmt_args = |vals: &[String]| cx.params.iter().zip(vals).map(|(n, v)| format!("{} = {}", n, v)).collect::<Vec<_>>().join(", ");
                out.push_str(&format!("        failed after {} passing sample(s): {}\n", cx.passed_samples, cx.failure));
                out.push_str(&format!("        counterexample:  {}\n", fmt_args(&cx.raw_counterexample)));
                out.push_str(&format!("        shrunk ({} step(s)): {}\n", cx.shrink_steps, fmt_args(&cx.shrunk_counterexample)));
                out.push_str(&format!("        replay: {}\n", cx.replay_cmd));
            }
            if let Some(e) = &o.error {
                for line in e.render(prog_sources, sources).lines() {
                    out.push_str("        ");
                    out.push_str(line);
                    out.push('\n');
                }
            }
        }
        out.push_str(&format!("\nresult: {} passed, {} failed\n", self.passed(), self.failed()));
        out
    }

    /// Versioned JSON report (`schema_version: 1`).
    pub fn to_json(&self, prog_sources: &[String], sources: Option<&SourceMap>) -> Json {
        let tests: Vec<Json> = self
            .outcomes
            .iter()
            .map(|o| {
                let cx = o.counterexample.as_ref().map(|c| {
                    Json::obj()
                        .with("seed", seed_json(c.seed))
                        .with("passed_samples", c.passed_samples)
                        .with("params", c.params.clone())
                        .with("raw_counterexample", c.raw_counterexample.clone())
                        .with("shrunk_counterexample", c.shrunk_counterexample.clone())
                        .with("shrink_steps", c.shrink_steps)
                        .with("failure", c.failure.as_str())
                        .with("replay_cmd", c.replay_cmd.as_str())
                });
                Json::obj()
                    .with("kind", o.kind.as_str())
                    .with("name", o.name.as_str())
                    .with("status", if o.passed { "passed" } else { "failed" })
                    .with("file", prog_sources.get(o.source as usize).cloned())
                    .with("span", span_json(sources, o.source, o.span))
                    .with("samples", o.samples_run)
                    .with("error", o.error.as_ref().map(|e| e.to_json(prog_sources, sources)).unwrap_or(Json::Null))
                    .with("counterexample", cx.unwrap_or(Json::Null))
            })
            .collect();
        Json::obj()
            .with("schema_version", 1i64)
            .with("tool", "ker test")
            .with("tool_version", env!("CARGO_PKG_VERSION"))
            .with("file", self.file.clone())
            .with("seed", seed_json(self.seed))
            .with("samples", self.samples)
            .with("ok", self.ok())
            .with("passed", self.passed())
            .with("failed", self.failed())
            .with("setup_error", self.setup_error.as_ref().map(|e| e.to_json(prog_sources, sources)).unwrap_or(Json::Null))
            .with("tests", Json::Array(tests))
    }
}

/// Parameter names of every `prop` of a checked program, in the order the
/// lowering emits them ([`Program::props`]).
pub fn prop_param_names(c: &crate::driver::Checked) -> Vec<Vec<String>> {
    let r = &c.resolved;
    r.defs
        .iter()
        .filter(|d| !d.is_std && d.kind == crate::resolve::DefKind::Prop)
        .filter_map(|d| match &r.item(d.id).kind {
            crate::ast::ItemKind::Prop(p) => Some(p.params.iter().map(|x| x.name.clone()).collect()),
            _ => None,
        })
        .collect()
}
