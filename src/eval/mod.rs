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
//! `SortedDict` keys use the NumPy total order (`key_cmp_checked`); checked `Int` arithmetic). Runtime errors carry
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
//! | `continuation` | `E_ONESHOT_VIOLATED`, `E_PROMPT_EXITED`, `E_CONT_THREAD` (a continuation or device tensor reaching `par_map`'s pool threads) |
//! | `internal` | `E_TRAP` (IR `Trap`), `E_TRAP_INTERNAL`, `E_NO_MAIN`, `E_PROP_GEN`, `E_PROP_REJECTED` (a law's discarded sample; never a failure) |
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

mod builtins;
mod device;
mod tensor_ops;
pub(crate) mod trace;
mod closure_key;
pub(crate) mod machine;
mod trap;
pub(crate) mod value;

pub use crate::host::*;
pub use crate::proptest::*;
pub use machine::*;
pub use trap::*;
pub use value::*;

use crate::core_ir::{FnId, Program};
use machine::{Machine, Moves};

/// Stack size of the evaluation thread. The machine itself is iterative and
/// so is dropping values (any depth) and walking the last-field spine of
/// constructors when comparing, keying and rendering (long lists); other
/// nesting recurses, bounded by [`MAX_VALUE_DEPTH`].
const EVAL_STACK_BYTES: usize = 512 << 20;

/// Default number of samples per `prop`.
pub const DEFAULT_SAMPLES: u32 = 100;
/// Default property-testing seed.
pub const DEFAULT_SEED: u64 = 42;

/// Run `f` on a thread with a large stack (values nested off their spine
/// compare and render recursively, up to [`MAX_VALUE_DEPTH`]).
pub(crate) fn on_big_stack<T: Send>(f: impl FnOnce() -> T + Send) -> T {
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

/// Run a documentation example on a capture host, with its globals
/// initialized as `ker test` initializes them
/// ([`Machine::init_globals_for_tests`]): its `main` if it has one, else
/// the top-level constants it declares itself (those lowered from
/// `opts.source_prefixes`), each of which it reads.
pub fn run_doc_example(program: &Program, opts: &TestOptions) -> Result<(), EvalError> {
    on_big_stack(move || {
        let moves = Moves::build(program);
        let mut host = CaptureHost::new();
        let mut m = Machine::new(program, &moves, &mut host);
        m.init_globals_for_tests()?;
        match program.entry {
            Some(entry) => m.call(entry, Vec::new()).map(drop),
            None => program.globals.iter().filter(|g| program.functions.get(g.init.index()).is_some_and(|f| opts.covers_source(program, f.source))).try_for_each(|g| m.read_global(g.id)),
        }
    })
}

/// Run a zero-parameter function (after initializing globals) against `host`.
pub fn run_function_with(program: &Program, func: FnId, host: &mut dyn HostEnv) -> Result<RunOutcome, EvalError> {
    on_big_stack(move || {
        let moves = Moves::build(program);
        let mut m = Machine::new(program, &moves, host);
        m.init_globals()?;
        let v = m.call(func, Vec::new())?;
        let value = show(program, &v);
        drop(v);
        (m.stats.shared_cells, m.stats.snapshot_bytes) = m.shared_stats.get();
        Ok(RunOutcome { value, stats: m.stats })
    })
}
