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
//! moved out of the activation instead of copied, so `push`, `set` and
//! `map::insert` on a uniquely referenced collection update it in place (the
//! observable semantics stay purely functional).
//!
//! Builtins follow DESIGN.md §6.3 exactly (`Show` is Rust's `{:?}` for
//! `Float`; `Compare` is structural with IEEE NaN at the leaves; map keys use
//! IEEE totalOrder for Floats; checked `Int` arithmetic). Runtime errors carry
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
//! | `io` | `E_IO` (host file system) |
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
    Int(i64),
    Float(f64),
    Bool(bool),
    #[default]
    Unit,
    Str(Rc<str>),
    Tuple(Rc<[Value<'p>]>),
    /// Fields sorted by label.
    Record(Rc<[(&'p str, Value<'p>)]>),
    /// Type, constructor tag, fields.
    Ctor(TypeIdx, u32, Rc<[Value<'p>]>),
    Array(Rc<Vec<Value<'p>>>),
    Map(Rc<BTreeMap<MapKey<'p>, Value<'p>>>),
    Closure(Rc<ClosureValue<'p>>),
    Cont(Rc<ContValue<'p>>),
}

/// A closure: an IR function plus the values of its captures.
#[derive(Clone, Debug)]
pub struct ClosureValue<'p> {
    pub func: FnId,
    pub captures: Vec<Value<'p>>,
}

/// A captured delimited continuation: the frames from a `perform` up to and
/// including the handler that caught it.
pub struct ContValue<'p> {
    frames: Vec<Frame<'p>>,
}

impl fmt::Debug for ContValue<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<continuation of {} frames>", self.frames.len())
    }
}

/// A map key: ordered structurally, with IEEE totalOrder for Floats.
#[derive(Clone, Debug)]
pub struct MapKey<'p>(pub Value<'p>);

impl PartialEq for MapKey<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for MapKey<'_> {}

impl PartialOrd for MapKey<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MapKey<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        compare(&self.0, &other.0, true).unwrap_or(Ordering::Equal)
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
            (Value::Map(x), Value::Map(y)) => {
                for ((k1, v1), (k2, v2)) in x.iter().zip(y.iter()) {
                    if let Some(o) = first_unequal(&k1.0, &k2.0, total) {
                        return o;
                    }
                    if let Some(o) = first_unequal(v1, v2, total) {
                        return o;
                    }
                }
                return Some(x.len().cmp(&y.len()));
            }
            _ => return None,
        }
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
                out.push_str(" = ");
            }
            W::V(v) => match v {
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
                Value::Map(m) => {
                    out.push_str("map{");
                    work.push(W::S("}"));
                    let entries: Vec<(&MapKey, &Value)> = m.iter().collect();
                    for i in (0..entries.len()).rev() {
                        work.push(W::V(entries[i].1));
                        work.push(W::S(" => "));
                        work.push(W::V(&entries[i].0 .0));
                        if i > 0 {
                            work.push(W::S(", "));
                        }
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
        IrType::Map(k, v) => format!("Map[{}, {}]", type_name(prog, k), type_name(prog, v)),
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
    }
}

// ===========================================================================
// Errors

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
            TrapCategory::Hole => "hole",
            TrapCategory::UnhandledEffect => "unhandled-effect",
            TrapCategory::Io => "io",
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
            TrapCategory::Internal => "RUNTIME ERROR".into(),
        }
    }

    fn hint(self) -> Option<&'static str> {
        match self {
            TrapCategory::Contract(ContractKind::Requires) => Some("A caller passed arguments that break this precondition; check the call site."),
            TrapCategory::Contract(ContractKind::Ensures) => Some("This function returned a value that breaks its own postcondition."),
            TrapCategory::Contract(ContractKind::Decreases) => Some("A recursive call did not make the termination measure smaller (or it went negative)."),
            TrapCategory::Hole => Some("Fill the hole; `ker check` lists ranked candidates for it."),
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
}

impl EvalError {
    pub fn new(category: TrapCategory, code: &str, message: impl Into<String>) -> EvalError {
        EvalError { category, code: code.to_string(), message: message.into(), source: None, span: None }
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
    fn read_file(&mut self, path: &str) -> Result<String, String>;
    fn write_file(&mut self, path: &str, content: &str) -> Result<(), String>;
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

    fn read_file(&mut self, path: &str) -> Result<String, String> {
        std::fs::read_to_string(path).map_err(|e| format!("cannot read {}: {}", path, e))
    }

    fn write_file(&mut self, path: &str, content: &str) -> Result<(), String> {
        std::fs::write(path, content).map_err(|e| format!("cannot write {}: {}", path, e))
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

    fn read_file(&mut self, path: &str) -> Result<String, String> {
        self.files.get(path).cloned().ok_or_else(|| format!("cannot read {}: no such file", path))
    }

    fn write_file(&mut self, path: &str, content: &str) -> Result<(), String> {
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
            live(&f.body, &empty, &mut m.map);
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
        IrRhs::Atom(a) | IrRhs::FieldGet { base: a, .. } | IrRhs::ContractCheck { cond: a, .. } => atom_local(a, out),
        IrRhs::Construct { args, .. } | IrRhs::Tuple(args) | IrRhs::ArrayLit(args) | IrRhs::CallDirect { args, .. } | IrRhs::Builtin { args, .. } | IrRhs::Perform { args, .. } => all(args, out),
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

/// Live-variable analysis over one expression: returns the locals live on
/// entry and records, for each rhs, the locals it reads for the last time.
fn live(e: &IrExpr, after: &HashSet<u32>, out: &mut HashMap<usize, Vec<u32>>) -> HashSet<u32> {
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
                let mut a = live(&arm.body, after, out);
                for (l, _) in &arm.bindings {
                    a.remove(&l.0);
                }
                s.extend(a);
            }
            if let Some(d) = default {
                s.extend(live(d, after, out));
            }
            s
        }
        IrExpr::Trap { .. } | IrExpr::Hole { .. } => HashSet::new(),
        IrExpr::Let { .. } => unreachable!("let chains are unrolled above"),
    };
    for (var, rhs) in chain.into_iter().rev() {
        set.remove(&var.0);
        if let IrRhs::Expr(inner) = rhs {
            set = live(inner, &set, out);
            continue;
        }
        let mut uses = Vec::new();
        rhs_locals(rhs, &mut uses);
        let dead: Vec<u32> = uses.iter().copied().filter(|l| !set.contains(l) && uses.iter().filter(|x| *x == l).count() == 1).collect();
        if !dead.is_empty() {
            out.insert(rhs as *const IrRhs as usize, dead);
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
}

#[derive(Clone)]
struct HandlerFrame<'p> {
    /// Fresh per installation, so nested installations of the same effect
    /// are distinct (lookup itself is by innermost effect).
    #[allow(dead_code)]
    prompt: u64,
    effect: EffectIdx,
    caps: Rc<HandlerCaps<'p>>,
    state: Option<Value<'p>>,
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
    stats: EvalStats,
    bench_mark: EvalStats,
    empty: Rc<[Value<'p>]>,
    option_ty: Option<TypeIdx>,
}

type R<T> = Result<T, EvalError>;

impl<'p, 'h> Machine<'p, 'h> {
    fn new(prog: &'p Program, moves: &'p Moves, host: &'h mut dyn HostEnv) -> Machine<'p, 'h> {
        let option_ty = prog.types.iter().find(|t| t.name == "Option" || t.name == "std::Option").map(|t| t.id);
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
            stats: EvalStats::default(),
            bench_mark: EvalStats::default(),
            empty: Rc::from(Vec::new()),
            option_ty,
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
            step = match step {
                Step::Eval(e) => {
                    self.stats.steps += 1;
                    let r = self.eval(e);
                    if let Some(g) = self.uninit_read.take() {
                        return Err(self.uninit_global(g));
                    }
                    r?
                }
                Step::Return(v) => match self.stack.pop() {
                    None => return Ok(v),
                    Some(Frame::Let { var, body, env, func, tail }) => {
                        if let Some(env) = env {
                            self.env = env;
                            self.func = func;
                        }
                        self.tail = tail;
                        self.bind(var, v);
                        Step::Eval(body)
                    }
                    Some(Frame::Handler(h)) => {
                        // The handled computation returned normally.
                        match &h.caps.ret {
                            Some((f, caps)) => {
                                let mut args = caps.clone();
                                args.push(v);
                                if let Some(s) = h.state {
                                    args.push(s);
                                }
                                self.enter(*f, args)?
                            }
                            None => Step::Return(v),
                        }
                    }
                },
            };
        }
    }

    // ---- errors ---------------------------------------------------------

    fn trap(&self, category: TrapCategory, code: &str, message: impl Into<String>) -> EvalError {
        let f = self.prog.functions.get(self.func.index());
        EvalError { category, code: code.to_string(), message: message.into(), source: f.map(|f| f.source), span: f.map(|f| f.span) }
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
        let mut env = vec![Value::Unit; f.num_locals as usize];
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
                let mut err = self.trap(TrapCategory::Internal, "E_TRAP", message.clone());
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
            }),
        }
    }

    fn eval_let(&mut self, var: LocalId, rhs: &'p IrRhs, body: &'p IrExpr) -> R<Step<'p>> {
        let moves = self.moves;
        let mv = moves.get(rhs);
        let tail_ret = self.tail && matches!(body, IrExpr::Atom(Atom::Local(l)) if *l == var);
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
                    _ => return Err(self.internal("field access on a value of the wrong shape")),
                }
            }
            IrRhs::MakeClosure { func, captures } => {
                self.stats.allocs += 1;
                let captures = self.args(captures, mv);
                Value::Closure(Rc::new(ClosureValue { func: *func, captures }))
            }
            IrRhs::Builtin { op, args, .. } => self.builtin(*op, args, mv)?,
            IrRhs::ContractCheck { kind, cond, message, source, blame } => match self.atom(cond) {
                Value::Bool(true) => Value::Unit,
                Value::Bool(false) => {
                    let code = match kind {
                        ContractKind::Requires => "E_CONTRACT_REQUIRES",
                        ContractKind::Ensures => "E_CONTRACT_ENSURES",
                        ContractKind::Assert => "E_CONTRACT_ASSERT",
                        ContractKind::Decreases => "E_CONTRACT_DECREASES",
                    };
                    return Err(EvalError { category: TrapCategory::Contract(*kind), code: code.into(), message: message.clone(), source: Some(*source), span: Some(*blame) });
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
            IrRhs::Perform { effect, op, args } => {
                let argv = self.args(args, mv);
                return self.perform(var, body, *effect, *op, argv, tail_ret);
            }
            IrRhs::Handle(h) => return self.handle(var, body, h, mv, tail_ret),
            IrRhs::Resume { k, args } => {
                let kv = self.arg(k, mv);
                let argv = self.args(args, mv);
                return self.resume(var, body, kv, argv, tail_ret);
            }
            IrRhs::Expr(inner) => {
                self.stack.push(Frame::Let { var, body, env: None, func: self.func, tail: self.tail });
                self.tail = false;
                return Ok(Step::Eval(inner));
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
        let body_caps = self.args(&h.body.captures, mv);
        if !tail_ret {
            self.push_ret(var, body);
        }
        self.next_prompt += 1;
        self.stats.handlers += 1;
        self.stack.push(Frame::Handler(HandlerFrame { prompt: self.next_prompt, effect: h.effect, caps: Rc::new(HandlerCaps { ret, clauses }), state }));
        self.enter(h.body.func, body_caps)
    }

    fn perform(&mut self, var: LocalId, body: &'p IrExpr, effect: EffectIdx, op: u32, args: Vec<Value<'p>>, tail_ret: bool) -> R<Step<'p>> {
        self.stats.performs += 1;
        let found = self.stack.iter().rposition(|f| matches!(f, Frame::Handler(h) if h.effect == effect));
        let Some(i) = found else {
            let prog = self.prog;
            let Some(e) = prog.effects.get(effect.index()) else { return Err(self.internal("unknown effect")) };
            if e.host {
                let v = self.host_op(e, op, args)?;
                self.bind(var, v);
                return Ok(Step::Eval(body));
            }
            let opname = e.ops.get(op as usize).map(|o| o.name.as_str()).unwrap_or("?");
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
            Frame::Let { .. } => return Err(self.internal("continuation does not start at a handler")),
        };
        argv.extend(args);
        argv.push(Value::Cont(Rc::new(ContValue { frames })));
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
        let new_state = if args.len() == 2 { args.pop() } else { None };
        let v = args.pop().unwrap_or_default();
        if !tail_ret {
            self.push_ret(var, body);
        }
        self.stats.resumes += 1;
        // A continuation at its last use is moved; otherwise copied (multi-shot).
        let mut frames = match Rc::try_unwrap(c) {
            Ok(cv) => cv.frames,
            Err(shared) => shared.frames.clone(),
        };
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
                match self.host.read_file(&p) {
                    Ok(s) => Ok(Value::Str(Rc::from(s))),
                    Err(m) => Err(self.trap(TrapCategory::Io, "E_IO", m)),
                }
            }
            ("WriteFS", "write_file") => {
                let (p, c) = (str_arg(0).ok_or_else(|| bad(self))?, str_arg(1).ok_or_else(|| bad(self))?);
                match self.host.write_file(&p, &c) {
                    Ok(()) => Ok(Value::Unit),
                    Err(m) => Err(self.trap(TrapCategory::Io, "E_IO", m)),
                }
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

    fn map(&self, v: Value<'p>) -> R<Rc<BTreeMap<MapKey<'p>, Value<'p>>>> {
        match v {
            Value::Map(m) => Ok(m),
            _ => Err(self.internal("expected a Map")),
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
            IntAbs => {
                let x = self.int(&a)?;
                self.checked(x.checked_abs(), || format!("abs_int({})", x))?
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
            IntMin => Value::Int(self.int(&a)?.min(self.int(&b)?)),
            IntMax => Value::Int(self.int(&a)?.max(self.int(&b)?)),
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
            FloatAbs => Value::Float(self.float(&a)?.abs()),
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
                let o = compare(&a, &b, false);
                Value::Bool(match cmp {
                    CmpOp::Eq => o == Some(Ordering::Equal),
                    CmpOp::Ne => o != Some(Ordering::Equal),
                    CmpOp::Lt => o == Some(Ordering::Less),
                    CmpOp::Le => matches!(o, Some(Ordering::Less | Ordering::Equal)),
                    CmpOp::Gt => o == Some(Ordering::Greater),
                    CmpOp::Ge => matches!(o, Some(Ordering::Greater | Ordering::Equal)),
                })
            }
            Show => Value::Str(Rc::from(show(self.prog, &a))),
            StrConcat => {
                let (x, y) = (self.string(&a)?, self.string(&b)?);
                let mut s = String::with_capacity(x.len() + y.len());
                s.push_str(&x);
                s.push_str(&y);
                Value::Str(Rc::from(s))
            }
            StrLen => Value::Int(self.string(&a)?.chars().count() as i64),
            StrSlice => {
                let s = self.string(&a)?;
                let (start, end) = (self.int(&b)?, self.int(&c)?);
                let n = s.chars().count() as i64;
                if start < 0 || end < start || end > n {
                    return Err(self.trap(TrapCategory::Bounds, "E_TRAP_BOUNDS", format!("str_slice: range [{}, {}) is out of bounds for a string of {} characters.", start, end, n)));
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
            MapEmpty => Value::Map(Rc::new(BTreeMap::new())),
            MapFromArray => {
                let arr = self.array(a)?;
                let mut m = BTreeMap::new();
                for pair in arr.iter() {
                    match pair {
                        Value::Tuple(kv) if kv.len() == 2 => {
                            m.insert(MapKey(kv[0].clone()), kv[1].clone());
                        }
                        _ => return Err(self.internal("map::from_array expects pairs")),
                    }
                }
                self.stats.allocs += 1;
                Value::Map(Rc::new(m))
            }
            MapInsert => {
                let mut m = self.map(a)?;
                Rc::make_mut(&mut m).insert(MapKey(b), c);
                Value::Map(m)
            }
            MapGet => {
                let m = self.map(a)?;
                let found = m.get(&MapKey(b)).cloned();
                self.option(found)?
            }
            MapFindOr => {
                let m = self.map(a)?;
                m.get(&MapKey(b)).cloned().unwrap_or(c)
            }
            MapRemove => {
                let mut m = self.map(a)?;
                let key = MapKey(b);
                if m.contains_key(&key) {
                    Rc::make_mut(&mut m).remove(&key);
                }
                Value::Map(m)
            }
            MapLen => Value::Int(self.map(a)?.len() as i64),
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
                outcome.error = Some(EvalError { category: TrapCategory::Internal, code: "E_PROP_GEN".into(), message: msg, source: Some(p.source), span: Some(p.span) });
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
            IrType::Map(k, v) => {
                stack.push(k);
                stack.push(v);
            }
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
            IrType::Map(k, v) => find(k, n).or_else(|| find(v, n)),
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
                    IrType::Map(k, v) => {
                        stack.push((**k).clone());
                        stack.push((**v).clone());
                    }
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
        IrType::Int | IrType::Float | IrType::Bool | IrType::Unit | IrType::String | IrType::Array(_) | IrType::Map(..) => Some(0),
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
            IrType::Map(k, v) => {
                let n = if self.depth > 6 || !self.inhabit.finite(k) || !self.inhabit.finite(v) { 0 } else { self.rng.below(size.min(16) as u64 + 1) };
                self.depth += 1;
                let mut m = BTreeMap::new();
                for _ in 0..n {
                    let kv = self.gen(k, size)?;
                    let vv = self.gen(v, size)?;
                    m.insert(MapKey(kv), vv);
                }
                self.depth -= 1;
                Value::Map(Rc::new(m))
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
        Ok(Value::Ctor(idx, choice as u32, Rc::from(fields)))
    }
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
        IrType::Map(..) => Value::Map(Rc::new(BTreeMap::new())),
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
        (Value::Map(m), IrType::Map(kt, vt)) => {
            let mut out = Vec::new();
            if !m.is_empty() {
                out.push(Value::Map(Rc::new(BTreeMap::new())));
            }
            if m.len() > 1 {
                for k in m.keys().take(32) {
                    let mut c = (**m).clone();
                    c.remove(k);
                    out.push(Value::Map(Rc::new(c)));
                }
            }
            // Shrink a key in place (Review C9); a candidate key that collides
            // with another entry would drop an entry, which the removal
            // candidates above already cover, so it is skipped.
            for (k, val) in m.iter().take(32) {
                for cand in shrink_value(inh, &k.0, kt) {
                    let ck = MapKey(cand);
                    if m.contains_key(&ck) {
                        continue;
                    }
                    let mut c = (**m).clone();
                    c.remove(k);
                    c.insert(ck, val.clone());
                    out.push(Value::Map(Rc::new(c)));
                }
            }
            for (k, val) in m.iter().take(32) {
                for cand in shrink_value(inh, val, vt) {
                    let mut c = (**m).clone();
                    c.insert(k.clone(), cand);
                    out.push(Value::Map(Rc::new(c)));
                }
            }
            out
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
                    out.push(Value::Ctor(*idx, *tag, Rc::from(v)));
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
