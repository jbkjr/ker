//! Runtime traps, trap categories, and diagnostic rendering.

use std::fmt;

use crate::core_ir::ContractKind;
use crate::json::Json;
use crate::span::{SourceMap, Span};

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
    /// A value nested too deeply to compare, show or use as a key (as the
    /// native `stack overflow` trap), instead of overflowing the host stack.
    StackOverflow,
    /// An IR `Trap` (unreachable code) or an evaluator invariant violation.
    Internal,
    /// v0.6: `panic(msg)`.
    Panic,
}

/// The `TrapInfo.category` text `isolate::run` reports for a trap (one word
/// per family, shared by the evaluator and the native runtime).
pub fn trap_info_category(c: TrapCategory) -> &'static str {
    match c {
        TrapCategory::Contract(_) => "contract",
        other => other.as_str(),
    }
}

impl TrapCategory {
    pub fn as_str(self) -> &'static str {
        match self {
            TrapCategory::Panic => "panic",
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
            TrapCategory::StackOverflow => "stack-overflow",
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
            TrapCategory::StackOverflow => "RUNTIME ERROR: STACK OVERFLOW".into(),
            TrapCategory::Internal => "RUNTIME ERROR".into(),
            TrapCategory::Panic => "PANIC".into(),
        }
    }

    fn hint(self) -> Option<&'static str> {
        match self {
            TrapCategory::Contract(ContractKind::Requires) => Some("A caller passed arguments that break this precondition; check the call site."),
            TrapCategory::Contract(ContractKind::Ensures) => Some("This function returned a value that breaks its own postcondition."),
            TrapCategory::Contract(ContractKind::Invariant) => Some("A type's invariant is checked each time a value of the type is made. To change several fields together, make the value once: `P { ..p, a: 1, b: 2 }`."),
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
    /// Index into [`crate::core_ir::Program::sources`] (equal to the checker's `SourceId`).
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

    /// The heading of the rendered error. A tensor shape mismatch shares the
    /// category `bounds` with an index out of range, not its heading.
    fn title(&self) -> String {
        match self.code.as_str() {
            "E_TENSOR_SHAPE" => "RUNTIME ERROR: TENSOR SHAPE".into(),
            _ => self.category.title(),
        }
    }

    /// Plain-English rendering, with a source snippet when `sources` is given.
    pub fn render(&self, prog_sources: &[String], sources: Option<&SourceMap>) -> String {
        let mut out = String::new();
        let header = format!("-- {} ", self.title());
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
