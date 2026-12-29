//! Small-step abstract machine, frames, delimited continuations, effect
//! handling (`perform`/`resume`/`handle`/`mask`/`dup`), and the liveness
//! pre-pass.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::rc::Rc;

use crate::caps_scope::{CapsScope, CapsSlice};
use crate::core_ir::*;
use crate::host::{EvalStats, HostEnv};
use crate::span::Span;

use super::trap::{EvalError, TrapCategory, KEY_ERROR_PREFIX};
/// The deepest the evaluator's continuation stack may grow before it traps
/// with `E_TRAP_STACK_OVERFLOW`; a few frames per pending call, so roughly a
/// million nested calls.
pub(crate) const MAX_EVAL_FRAMES: usize = 2_000_000;

use super::value::{key_cmp_checked, register_collections, show, type_name, ClosureValue, Value, MAX_VALUE_DEPTH};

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
    /// The dynamic `ker.caps` scope of `frames`.
    caps: CapsSlice,
}

impl<'p> ContValue<'p> {
    /// Moves the values this (uniquely owned, dropping) continuation's
    /// frames hold into `out`, so dropping it does not recurse into them
    /// (see `Value`'s iterative drop).
    /// Whether any frames are left to drop (`take_values` empties them).
    pub(super) fn holds_frames(&self) -> bool {
        self.frames.try_borrow().map_or(true, |f| !f.is_empty())
    }

    pub(super) fn take_values(&mut self, out: &mut Vec<Value<'p>>) {
        for f in self.frames.get_mut().drain(..) {
            match f {
                Frame::Let { env: Some(env), .. } => out.extend(env),
                Frame::Handler(h) => out.extend(h.state),
                Frame::Fin(_, v) => out.extend(v),
                Frame::ClauseEnd(k) => out.push(Value::Cont(k)),
                _ => {}
            }
        }
    }
}

impl fmt::Debug for ContValue<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<continuation of {} frames, {:?}>", self.frames.borrow().len(), self.state.get())
    }
}

// ===========================================================================
// Liveness: which locals die at each right-hand side (moved, not copied)

#[derive(Default)]
pub(crate) struct Moves {
    map: HashMap<usize, Vec<u32>>,
}

impl Moves {
    pub(crate) fn build(prog: &Program) -> Moves {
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
        IrRhs::Mask { body, .. } | IrRhs::Reindex { body, .. } => rhs_locals(body, out),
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
                IrRhs::Mask { body, .. } | IrRhs::Reindex { body, .. } => r = body,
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
    /// Evidence: performs of this label from above skip one more handler;
    /// with `behind = k > 0` (`MaskBehind`), only those that already carry
    /// at least `k` pending skips here.
    Mask(&'p EffectKey, u32),
    /// Evidence: general per-label depth reindexing `d -> map[d]` (for
    /// `d < map.len()`) or `tail_base + (d - map.len())` (otherwise).
    Reindex(&'p EffectKey, &'p [u32], u32),
    /// A `finally` that no longer belongs to an installed handler: the
    /// own `finally` of a handler whose clause is running (or of the head
    /// handler of a dropped continuation). A value returning through it, or
    /// an unwind passing it, runs the clause first (once).
    Fin(Rc<FinState<'p>>, Option<Value<'p>>),
    /// A `finally` clause is running on top of this frame on a normal exit:
    /// when it returns (its value is discarded), do `then`. An unwind
    /// passing it abandons `then`.
    AfterFin(Then<'p>),
    /// A `finally` clause is running on top of this frame in the middle of
    /// an unwind: when it returns (its value is discarded), the unwind goes
    /// on. Every frame below is still installed, so the clause runs under
    /// its own enclosing handlers. A later unwind passing it supersedes it.
    /// (A trap never unwinds: it ends the program without running user
    /// `finally` clauses.)
    UnwindTo(Box<Unwind<'p>>),
    /// The bottom of the unwind of a dropped continuation (`Unwind::Mark`).
    Mark(u64),
    /// A clause that may abort a continuation holding `finally` clauses:
    /// when the clause returns and the continuation was never resumed, it
    /// is unwound (its `finally` clauses run, innermost first, each under
    /// its own enclosing handlers).
    ClauseEnd(Rc<ContValue<'p>>),
    /// Return boundary of a non-empty `par_map`: verify the result carries
    /// no captured continuation, matching native `kt_par_map`'s transfer check.
    ParMapResult,
}

/// An unwind in progress: frames are popped one at a time from the top,
/// and every not-yet-run `finally` met on the way runs with the frames
/// below it still installed.
#[derive(Clone)]
enum Unwind<'p> {
    /// A `-> Never` operation: unwind to the handler `prompt`, pop it, and
    /// run its clause (`func` applied to `args`); the handler's own
    /// `finally` runs when the clause exits. A stateful handler's state is
    /// appended to `args` only when the unwind reaches the handler, so the
    /// clause sees every update the inner `finally` clauses committed on
    /// the way (each `resume`s its own operation), not the state at the
    /// perform.
    Prompt(u64, FnId, Vec<Value<'p>>),
    /// A dropped continuation: unwind to `Frame::Mark(id)`, then `then`.
    Mark(u64, Then<'p>),
}

/// What to do after a drain of `finally` clauses.
#[derive(Clone)]
enum Then<'p> {
    Return(Value<'p>),
    Call(FnId, Vec<Value<'p>>),
}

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
    /// Where it sits in the dynamic `ker.caps` scope.
    scope: u64,
    caps: Rc<HandlerCaps<'p>>,
    state: Option<Value<'p>>,
    state_ty: Option<&'p IrType>,
    fin: Option<Rc<FinState<'p>>>,
}

/// A frame that only wraps constructors around the value it receives and
/// returns the result (`let r = call g(..); let c = Cons(n, r); ret c`):
/// the evaluator's form of tail recursion modulo cons, which native code
/// runs as a loop, so it does not count toward [`MAX_EVAL_FRAMES`].
fn is_trmc_frame(f: &Frame) -> bool {
    let Frame::Let { var, body, .. } = f else { return false };
    let mut uses = false;
    let mut cur: &IrExpr = body;
    let mut last = *var;
    loop {
        match cur {
            IrExpr::Let { var: v, rhs: IrRhs::Construct { args, .. } | IrRhs::Tuple(args), body, .. } => {
                uses |= args.iter().any(|a| matches!(a, Atom::Local(l) if *l == last || *l == *var));
                last = *v;
                cur = body;
            }
            IrExpr::Atom(Atom::Local(l)) => return uses && *l == last,
            _ => return false,
        }
    }
}

/// Whether dropping a continuation made of `frames` has work to do: a
/// `finally` still to run or a live continuation of its own.
fn has_fins(frames: &[Frame]) -> bool {
    frames.iter().any(|f| match f {
        Frame::Handler(h) => h.fin.as_ref().is_some_and(|f| !f.done.get()),
        Frame::Fin(fin, _) => !fin.done.get(),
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

pub(crate) struct Machine<'p, 'h> {
    pub(crate) prog: &'p Program,
    moves: &'p Moves,
    pub(super) host: &'h mut dyn HostEnv,
    /// v1.2 Wave 6A (DB-1): the dynamic `ker.caps` scope, the restricted
    /// packages whose code is active on the stack (see `crate::pkg::scope`).
    pub(super) caps_scope: CapsScope,
    /// `None` until the global's initializer has run.
    globals: Vec<Option<Value<'p>>>,
    /// Globals whose initializers trapped with `E_EVAL_FOREIGN` during
    /// `init_globals_for_tests`, so pure tests can still run while any test
    /// reading one of them traps with `E_EVAL_FOREIGN`.
    foreign_globals: HashSet<GlobalId>,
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
    pub(crate) stats: EvalStats,
    pub(super) bench_mark: EvalStats,
    pub(super) empty: Rc<[Value<'p>]>,
    pub(super) option_ty: Option<TypeIdx>,
    pub(super) ordering_ty: Option<TypeIdx>,
    /// The environment variables the `Process.spawn` that follows a
    /// restricted package's `CapsScope.scope_spawn` may pass on (see
    /// [`crate::host::caps_scope_spawn`]). The instrumentation performs only
    /// `CapsScope` operations between the two, so the next other operation,
    /// whoever handles it, consumes the list.
    pub(super) spawn_inherit: Option<Vec<String>>,
    /// v0.8: the compile-time AD tracer, while one is recording.
    pub(crate) tracer: Option<Box<super::trace::Tracer>>,
    /// Step count at which a trace gives up (`E_AD_UNBOUNDED_MULTI`).
    pub(crate) trace_budget: u64,
    /// Hand-written core-trait impls by data type and trait, each with the
    /// type arguments it is registered at (`Program::core_impls`).
    pub(super) core: HashMap<(TypeIdx, CoreTrait), Vec<&'p CoreImpl>>,
    /// v0.4-rc3: the law harness's evaluator intrinsics (functions the
    /// resolver generates as `$law::begin` / `$law::snapshot` /
    /// `$law::reject`), by function.
    law_fns: Vec<(FnId, LawIntrinsic)>,
    /// The stack depth `$law::begin` recorded (`None` outside a law observation).
    law_base: Option<usize>,
    /// Prompts of handlers enclosing the law body (marked by `$law::mark`),
    /// outermost first, excluding `E::record` and handlers local to the law side.
    law_prompts: Vec<u64>,
    /// Final states (and their concrete `IrType`s) of marked handlers, recorded as each exits.
    law_states: HashMap<u64, Vec<(Value<'p>, Option<&'p IrType>)>>,
    /// Unresumed `multi` continuations that left their clause while still `ContState::Live`:
    /// recorded at `LawIntrinsic::Snapshot` only if never resumed before the snapshot.
    law_unresumed_multi: Vec<Rc<ContValue<'p>>>,
    /// Per-snapshot state type lists captured during one effect-law run
    /// (`[0]` = LHS, `[1]` = RHS), used by `law_equal_for`.
    law_snapshots: Vec<Vec<Option<&'p IrType>>>,
    /// The stack length at which the depth limit is checked next (see
    /// `run`): [`MAX_EVAL_FRAMES`] until constructor-continuation frames
    /// push the stack past it.
    depth_limit: usize,
    /// Each function's code class (see `ClosureValue::class`), computed on
    /// first use; `u32::MAX` until then.
    fn_class: Vec<u32>,
    class_ids: HashMap<String, u32>,
    pub(super) task_scope: i64,
    /// Counters only. Handles own the cells, including across nested calls.
    pub(super) shared_stats: super::value::SharedStats,
    /// v1.1: the `std::device` sessions, tensors and kernels.
    pub(super) device: super::device::DeviceState<'p>,
    /// v1.0-final (Fable H1): the prelude's `par_map` instances (the
    /// functions native lowering replaces with `kt_par_map`), whose
    /// arguments may not hold a continuation, as on native.
    par_map_fns: Vec<FnId>,
}

/// Whether `v` holds a value bound to its thread anywhere, through data and
/// closures' captures: a continuation, or a device tensor (`device_tensor`
/// is its type). Native `kt_header_mark_shared` and `kt_xfer_pack` refuse to
/// move such a value to another thread. Each shared node is visited once.
pub(super) fn holds_thread_bound(v: &Value, device_tensor: Option<TypeIdx>) -> bool {
    let mut seen: HashSet<*const ()> = HashSet::new();
    let mut work: Vec<&Value> = vec![v];
    while let Some(v) = work.pop() {
        match v {
            Value::Cont(_) => return true,
            Value::Ctor(t, _, _) if Some(*t) == device_tensor => return true,
            Value::Tuple(xs) | Value::Ctor(_, _, xs) => {
                if seen.insert(Rc::as_ptr(xs) as *const ()) {
                    work.extend(xs.iter());
                }
            }
            Value::Array(xs) => {
                if seen.insert(Rc::as_ptr(xs) as *const ()) {
                    work.extend(xs.iter());
                }
            }
            Value::Record(fs) => {
                if seen.insert(Rc::as_ptr(fs) as *const ()) {
                    work.extend(fs.iter().map(|(_, x)| x));
                }
            }
            Value::Closure(c) => {
                if seen.insert(Rc::as_ptr(c) as *const ()) {
                    work.extend(c.captures.iter());
                }
            }
            _ => {}
        }
    }
    false
}

/// The evaluator intrinsics of the effect-law harness (v0.4-rc3, Fable
/// N3/N4): a law side is observed by the final state of the handlers it
/// ran under, read straight from their frames, never by performing
/// operations of the effect after the side.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum LawIntrinsic {
    /// Mark the stack depth below which handlers are the harness's own.
    Begin,
    /// Record prompts of all handler frames installed above `law_base`.
    Mark,
    /// Return the recorded final states of marked handlers after the handler exits.
    Snapshot,
    /// `reject()`: a `requires` guard rejected the sample, which is
    /// discarded (the trap the property runner counts as a rejection; Astra
    /// rc3 H2: explicit, never found by searching the compiled guard).
    Reject,
}

/// The trap code of a sample the law harness discarded (`reject()`):
/// `proptest` counts it as a rejection, not a failure. Only the intrinsic
/// raises it.
pub const PROP_REJECTED: &str = "E_PROP_REJECTED";

pub(super) type R<T> = Result<T, EvalError>;

impl<'p, 'h> Machine<'p, 'h> {
    pub(crate) fn new(prog: &'p Program, moves: &'p Moves, host: &'h mut dyn HostEnv) -> Machine<'p, 'h> {
        register_collections(prog);
        let option_ty = prog.std_type("Option");
        let ordering_ty = prog.std_type("Ordering");
        Machine {
            prog,
            moves,
            host,
            caps_scope: CapsScope::default(),
            globals: Vec::new(),
            foreign_globals: HashSet::new(),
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
            spawn_inherit: None,
            tracer: None,
            trace_budget: u64::MAX,
            core: {
                let mut map: HashMap<(TypeIdx, CoreTrait), Vec<&'p CoreImpl>> = HashMap::new();
                for c in &prog.core_impls {
                    map.entry((c.ty, c.trait_)).or_default().push(c);
                }
                map
            },
            law_fns: prog
                .functions
                .iter()
                .filter_map(|f| {
                    let k = if f.name.contains("$law::begin") {
                        LawIntrinsic::Begin
                    } else if f.name.contains("$law::mark") {
                        LawIntrinsic::Mark
                    } else if f.name.contains("$law::snapshot") {
                        LawIntrinsic::Snapshot
                    } else if f.name.contains("$law::reject") {
                        LawIntrinsic::Reject
                    } else {
                        return None;
                    };
                    Some((f.id, k))
                })
                .collect(),
            law_base: None,
            law_prompts: Vec::new(),
            law_states: HashMap::new(),
            law_unresumed_multi: Vec::new(),
            law_snapshots: Vec::new(),
            depth_limit: MAX_EVAL_FRAMES,
            fn_class: vec![u32::MAX; prog.functions.len()],
            class_ids: HashMap::new(),
            task_scope: 0,
            shared_stats: Default::default(),
            device: Default::default(),
            // The same test as native `par_map_prim`.
            par_map_fns: prog
                .functions
                .iter()
                .filter(|f| {
                    f.captures.is_empty()
                        && f.params.len() == 2
                        && f.name.split('<').next() == Some("par_map")
                        && prog.sources.get(f.source as usize).map(String::as_str) == Some(crate::driver::PRELUDE_NAME)
                })
                .map(|f| f.id)
                .collect(),
        }
    }

    /// [`holds_thread_bound`] for this program's device tensor type.
    pub(super) fn thread_bound(&self, v: &Value<'p>) -> bool {
        holds_thread_bound(v, self.prog.std_type("DeviceTensor"))
    }

    /// v0.6 `prim::isolate_run`: call closure `f` with no arguments under a
    /// trap boundary. A trap (any category but an uncaught `Throw`, which
    /// a pure thunk cannot raise) becomes `Err((category, message))`; the
    /// machine's own stack is restored either way.
    pub(super) fn isolate_call(&mut self, f: &Value<'p>) -> R<Result<Value<'p>, (String, String)>> {
        let Value::Closure(c) = f else { return Err(self.internal("isolate::run: not a closure")) };
        // A value bound to its thread cannot cross to the isolate, as native
        // `kt_xfer_pack` refuses it.
        if self.thread_bound(f) {
            return Ok(Err(("internal".to_string(), "the input cannot cross the isolate boundary".to_string())));
        }
        let (func, caps) = (c.func, c.captures.clone());
        match self.call_nested(func, caps) {
            Ok(v) => {
                if self.thread_bound(&v) {
                    return Ok(Err(("internal".to_string(), "the result cannot cross the isolate boundary".to_string())));
                }
                Ok(Ok(v))
            }
            Err(e) if e.is_unhandled_throw || self.host.fatal_error().is_some() => Err(e),
            Err(e) => Ok(Err((crate::eval::trap::trap_info_category(e.category).to_string(), e.message))),
        }
    }

    /// The code class of `func` (see [`ClosureValue::class`]): named
    /// functions (definitions, methods, tests, properties) are their own
    /// class; a lifted lambda, local `fn` or handler piece is classed by its
    /// lowered code with spans dropped and the functions it names replaced
    /// by their classes, so two lambda sites written the same way agree.
    fn class_of(&mut self, func: FnId) -> u32 {
        let mut visiting = Vec::new();
        self.class_rec(func, &mut visiting)
    }

    fn class_rec(&mut self, func: FnId, visiting: &mut Vec<FnId>) -> u32 {
        let i = func.index();
        if let Some(&c) = self.fn_class.get(i) {
            if c != u32::MAX {
                return c;
            }
        }
        let prog = self.prog;
        let Some(f) = prog.functions.get(i) else { return u32::MAX - 1 };
        let structural = matches!(f.kind, FnKind::Lambda | FnKind::Local | FnKind::HandlerBody | FnKind::HandlerReturn | FnKind::HandlerClause | FnKind::Join | FnKind::HandlerFinally);
        let key = if !structural {
            format!("#fn{}", i)
        } else if let Some(pos) = visiting.iter().position(|g| *g == func) {
            // A cycle back to a function being classed: name it by its
            // distance on the path, which is the same in equivalent copies.
            return u32::MAX - 2 - (visiting.len() - pos) as u32;
        } else {
            visiting.push(func);
            // v0.4-rc4b (Fable B1, Astra H3): a typed key over the IR,
            // never a rewrite of its printed text.
            let key = super::closure_key::key(f, &mut |g| self.class_rec(g, visiting));
            visiting.pop();
            key
        };
        let next = self.class_ids.len() as u32;
        let c = *self.class_ids.entry(key).or_insert(next);
        // A class found while a cycle was open depends on the path; only
        // cache classes computed from the top.
        if visiting.is_empty() || !structural {
            if let Some(slot) = self.fn_class.get_mut(i) {
                *slot = c;
            }
        }
        c
    }

    /// Whether `f` is a handler whose final state the running law compares.
    fn law_marked(&self, f: &Frame<'p>) -> bool {
        self.law_base.is_some() && matches!(f, Frame::Handler(h) if self.law_prompts.contains(&h.prompt))
    }

    /// Mark the handlers installed above the running law's base.
    fn mark_law_handlers(&mut self) {
        let Some(base) = self.law_base else { return };
        for f in &self.stack[base.min(self.stack.len())..] {
            if let Frame::Handler(h) = f {
                if !self.law_prompts.contains(&h.prompt) {
                    self.law_prompts.push(h.prompt);
                }
            }
        }
    }

    fn record_law_handler_state(&mut self, h: &HandlerFrame<'p>) {
        if self.law_base.is_some() && self.law_prompts.contains(&h.prompt) {
            if let Some(s) = &h.state {
                self.law_states.entry(h.prompt).or_default().push((s.clone(), h.state_ty));
            }
        }
    }

    /// Run a law-harness intrinsic in place of entering its function.
    fn law_intrinsic(&mut self, k: LawIntrinsic) -> R<Step<'p>> {
        match k {
            LawIntrinsic::Begin => {
                // The call's own return frame (if any) is popped on return.
                let base = self.stack.len().saturating_sub(usize::from(matches!(self.stack.last(), Some(Frame::Let { .. }))));
                self.law_base = Some(base);
                self.law_prompts.clear();
                self.law_states.clear();
                self.law_unresumed_multi.clear();
                Ok(Step::Return(Value::Unit))
            }
            LawIntrinsic::Mark => {
                self.mark_law_handlers();
                Ok(Step::Return(Value::Unit))
            }
            LawIntrinsic::Snapshot => {
                let unresumed = std::mem::take(&mut self.law_unresumed_multi);
                for k in unresumed {
                    if k.state.get() == ContState::Live {
                        for f in k.frames.borrow().iter().rev() {
                            if let Frame::Handler(h) = f {
                                self.record_law_handler_state(h);
                            }
                        }
                    }
                }
                self.law_base = None;
                let prompts = std::mem::take(&mut self.law_prompts);
                let mut recorded = std::mem::take(&mut self.law_states);
                let mut states = Vec::with_capacity(prompts.len());
                let mut tys = Vec::with_capacity(prompts.len());
                for p in prompts {
                    for (v, t) in recorded.remove(&p).unwrap_or_default() {
                        states.push(v);
                        tys.push(t);
                    }
                }
                self.law_snapshots.push(tys);
                Ok(Step::Return(Value::Array(Rc::new(states))))
            }
            LawIntrinsic::Reject => Err(self.trap(TrapCategory::Internal, PROP_REJECTED, "a law's sample was rejected")),
        }
    }

    /// Call `func(args)` from inside a builtin, on a stack of its own (the
    /// current activation is restored afterwards).
    pub(super) fn call_nested(&mut self, func: FnId, args: Vec<Value<'p>>) -> R<Value<'p>> {
        let stack = std::mem::take(&mut self.stack);
        let env = std::mem::take(&mut self.env);
        let ev = std::mem::take(&mut self.pending_ev);
        let (f, tail) = (self.func, self.tail);
        // The nested call (an isolate, a builtin's callback) starts in the
        // caller's dynamic `ker.caps` scope; a trap inside it never leaves
        // its packages behind.
        let caps_scope = self.caps_scope.clone();
        let r = self.enter(func, args).and_then(|s| self.run(s));
        self.caps_scope = caps_scope;
        self.stack = stack;
        self.env = env;
        self.pending_ev = ev;
        self.func = f;
        self.tail = tail;
        r
    }

    /// `v`, a value of static type `ty`, with every nested value whose type
    /// has a hand-written `Show` replaced by that impl's text.
    pub(super) fn shown(&mut self, v: &Value<'p>, ty: Option<&IrType>) -> R<Value<'p>> {
        self.shown_at(v, ty, 0)
    }

    /// The trap for a continuation stack past [`MAX_EVAL_FRAMES`] (Fable
    /// F-H11: unbounded recursion used to grow the heap until the OS killed
    /// the process); exit code 3 like every runtime trap.
    fn call_too_deep(&mut self) -> EvalError {
        self.stack.clear();
        self.pending_ev.clear();
        self.trap(TrapCategory::StackOverflow, "E_TRAP_STACK_OVERFLOW", format!("stack overflow: the evaluation is nested more than {} frames deep (unbounded recursion?).", MAX_EVAL_FRAMES))
    }

    /// The trap for a value nested past [`MAX_VALUE_DEPTH`] (Fable Medium:
    /// it used to overflow the host stack and abort the process).
    pub(super) fn too_deep(&self) -> EvalError {
        self.trap(TrapCategory::StackOverflow, "E_TRAP_STACK_OVERFLOW", format!("stack overflow: a value is nested more than {} levels deep to compare, show or use as a key.", MAX_VALUE_DEPTH))
    }

    fn shown_at(&mut self, v: &Value<'p>, ty: Option<&IrType>, depth: usize) -> R<Value<'p>> {
        if depth > MAX_VALUE_DEPTH {
            return Err(self.too_deep());
        }
        let d = depth + 1;
        Ok(match v {
            Value::Ctor(..) => {
                // Walk the spine of last fields iteratively (long lists),
                // recursing only into the other fields; rebuild bottom-up.
                let mut spine: Vec<(TypeIdx, u32, Vec<Value<'p>>)> = Vec::new();
                let (mut cur, mut cur_ty) = (v, ty.cloned());
                let mut acc = loop {
                    let Value::Ctor(t, tag, fs) = cur else { break self.shown_at(cur, cur_ty.as_ref(), d)? };
                    if let Some(f) = self.core_impl(*t, CoreTrait::Show, cur_ty.as_ref(), false)? {
                        let r = self.call_nested(f, vec![cur.clone()])?;
                        break match &r {
                            Value::Str(s) => Value::Shown(s.clone()),
                            _ => r,
                        };
                    }
                    let Some(n) = fs.len().checked_sub(1) else { break cur.clone() };
                    let mut ftys = self.field_tys(cur_ty.as_ref(), *t, *tag);
                    let prefix: Vec<Value<'p>> = fs[..n].iter().enumerate().map(|(i, x)| self.shown_at(x, ftys.get(i), d)).collect::<R<_>>()?;
                    spine.push((*t, *tag, prefix));
                    cur_ty = (ftys.len() > n).then(|| ftys.swap_remove(n));
                    cur = &fs[n];
                };
                while let Some((ty, tag, mut fields)) = spine.pop() {
                    fields.push(acc);
                    acc = Value::Ctor(ty, tag, Rc::from(fields));
                }
                acc
            }
            Value::Tuple(xs) => {
                let ts = match ty {
                    Some(IrType::Tuple(ts)) => ts.as_slice(),
                    _ => &[],
                };
                Value::Tuple(Rc::from(xs.iter().enumerate().map(|(i, x)| self.shown_at(x, ts.get(i), d)).collect::<R<Vec<_>>>()?))
            }
            Value::Array(xs) => {
                let et = match ty {
                    Some(IrType::Array(e)) => Some(&**e),
                    _ => None,
                };
                Value::Array(Rc::new(xs.iter().map(|x| self.shown_at(x, et, d)).collect::<R<Vec<_>>>()?))
            }
            Value::Record(fs) => {
                let fts = match ty {
                    Some(IrType::Record(fts)) => fts.as_slice(),
                    _ => &[],
                };
                Value::Record(Rc::from(fs.iter().enumerate().map(|(i, (l, x))| Ok((*l, self.shown_at(x, fts.get(i).map(|(_, t)| t), d)?))).collect::<R<Vec<_>>>()?))
            }
            other => other.clone(),
        })
    }

    /// The field types of constructor `tag` of data type `t` at static type
    /// `ty` (empty when `ty` does not name `t`'s arguments).
    fn field_tys(&self, ty: Option<&IrType>, t: TypeIdx, tag: u32) -> Vec<IrType> {
        match ty {
            Some(IrType::Adt(at, args)) if *at == t => self.prog.types.get(t.index()).and_then(|td| td.ctors.get(tag as usize)).map(|c| c.fields.iter().map(|f| f.subst(args)).collect()).unwrap_or_default(),
            _ => Vec::new(),
        }
    }

    /// Are two effect-law observations the same? A law compares values
    /// structurally, except that a value of a data type with a hand-written
    /// `Eq` impl that has no type parameters is compared with that impl.
    /// The result is compared at the law function's result type, each
    /// handler state at the type its handler declared (`law_snapshots`).
    pub(crate) fn law_equal_for(&mut self, a: &Value<'p>, b: &Value<'p>, func: FnId) -> R<bool> {
        let part_ty = self.prog.functions.get(func.index()).and_then(|f| match &f.ret {
            IrType::Tuple(ts) => ts.first(),
            _ => None,
        });
        // An equivalence law with handler state: each side is
        // `(result, entered, finished, states)`.
        if let ([snap_l, snap_r], Value::Tuple(oa), Value::Tuple(ob)) = (self.law_snapshots.as_slice(), a, b) {
            if let (4, 4, Value::Array(sa), Value::Array(sb)) = (oa.len(), ob.len(), &oa[3], &ob[3]) {
                let (snap_l, snap_r) = (snap_l.clone(), snap_r.clone());
                let tys = match part_ty {
                    Some(IrType::Tuple(ts)) => Some(ts.as_slice()),
                    _ => None,
                };
                for i in 0..3 {
                    if !self.law_same(&oa[i], &ob[i], tys.and_then(|t| t.get(i)))? {
                        return Ok(false);
                    }
                }
                if sa.len() != sb.len() {
                    return Ok(false);
                }
                for (i, (x, y)) in sa.iter().zip(sb.iter()).enumerate() {
                    // States of handlers of different state types differ.
                    let ty = match (snap_l.get(i).copied().flatten(), snap_r.get(i).copied().flatten()) {
                        (Some(tl), Some(tr)) if tl == tr => tl,
                        _ => return Ok(false),
                    };
                    if !self.law_same(x, y, Some(ty))? {
                        return Ok(false);
                    }
                }
                return Ok(true);
            }
        }
        self.law_same(a, b, part_ty)
    }

    /// [`Machine::law_equal_for`] of two values of static type `ty`.
    fn law_same(&mut self, a: &Value<'p>, b: &Value<'p>, ty: Option<&IrType>) -> R<bool> {
        if self.core.is_empty() {
            return Ok(key_cmp_checked(a, b).map_err(|_| self.too_deep())? == Ordering::Equal);
        }
        Ok(self.cmp_hooked_at(a, b, CoreTrait::Eq, true, ty, 0)? == Ordering::Equal)
    }

    /// The structural order of `a` and `b`, values of static type `ty`,
    /// calling the hand-written `hook` impl (`Eq` or `Ord`, never the other)
    /// registered for each data-type instantiation inside them. An `Eq`
    /// impl gives `Equal` or `Less` (unequal values have no order; only
    /// equality asks). Leaves compare by the total order of `cmp`, closures
    /// by their code, then their captures at their types.
    pub(crate) fn cmp_hooked(&mut self, a: &Value<'p>, b: &Value<'p>, hook: CoreTrait, ty: Option<&IrType>) -> R<Ordering> {
        if self.core.is_empty() {
            return key_cmp_checked(a, b).map_err(|_| self.too_deep());
        }
        self.cmp_hooked_at(a, b, hook, false, ty, 0)
    }

    /// [`Machine::cmp_hooked`], with only the impls an effect law uses when `law`.
    fn cmp_hooked_at(&mut self, a: &Value<'p>, b: &Value<'p>, hook: CoreTrait, law: bool, ty: Option<&IrType>, depth: usize) -> R<Ordering> {
        if depth > MAX_VALUE_DEPTH {
            return Err(self.too_deep());
        }
        let (mut a, mut b, mut ty) = (a, b, ty.map(Cow::Borrowed));
        // Loop on a constructor's last field instead of recursing (long lists).
        while let (Value::Ctor(t, c1, f1), Value::Ctor(_, c2, f2)) = (a, b) {
            if let Some(f) = self.core_impl(*t, hook, ty.as_deref(), law)? {
                let r = self.call_nested(f, vec![a.clone(), b.clone()])?;
                return match hook {
                    CoreTrait::Eq => Ok(if matches!(r, Value::Bool(true)) { Ordering::Equal } else { Ordering::Less }),
                    _ => self.ordering_of(&r),
                };
            }
            if c1 != c2 {
                return Ok(c1.cmp(c2));
            }
            let mut fields = self.field_tys(ty.as_deref(), *t, *c1);
            let n = f1.len();
            if n == 0 || n != f2.len() {
                return self.cmp_hooked_seq(f1, f2, hook, law, &|i| fields.get(i), depth);
            }
            match self.cmp_hooked_seq(&f1[..n - 1], &f2[..n - 1], hook, law, &|i| fields.get(i), depth)? {
                Ordering::Equal => {}
                other => return Ok(other),
            }
            (a, b) = (&f1[n - 1], &f2[n - 1]);
            ty = (fields.len() >= n).then(|| Cow::Owned(fields.swap_remove(n - 1)));
        }
        let ty = ty.as_deref();
        match (a, b) {
            (Value::Tuple(xs), Value::Tuple(ys)) => {
                let ts = if let Some(IrType::Tuple(ts)) = ty { ts.as_slice() } else { &[] };
                self.cmp_hooked_seq(xs, ys, hook, law, &|i| ts.get(i), depth)
            }
            (Value::Array(xs), Value::Array(ys)) => {
                let et = if let Some(IrType::Array(e)) = ty { Some(&**e) } else { None };
                self.cmp_hooked_seq(xs, ys, hook, law, &|_| et, depth)
            }
            (Value::Record(xs), Value::Record(ys)) => {
                let fts = if let Some(IrType::Record(fs)) = ty { fs.as_slice() } else { &[] };
                let xv: Vec<Value<'p>> = xs.iter().map(|(_, v)| v.clone()).collect();
                let yv: Vec<Value<'p>> = ys.iter().map(|(_, v)| v.clone()).collect();
                self.cmp_hooked_seq(&xv, &yv, hook, law, &|i| fts.get(i).map(|(_, t)| t), depth)
            }
            // Closures of one class whose captures have the same types;
            // others compare as `key_cmp_checked` does.
            (Value::Closure(x), Value::Closure(y)) if x.class == y.class && !Rc::ptr_eq(x, y) && self.capture_tys(x.func) == self.capture_tys(y.func) => {
                let prog = self.prog;
                let xf = x.func;
                self.cmp_hooked_seq(&x.captures, &y.captures, hook, law, &|i| prog.functions.get(xf.index()).and_then(|f| f.captures.get(i)).map(|(_, t)| t), depth)
            }
            _ => key_cmp_checked(a, b).map_err(|_| self.too_deep()),
        }
    }

    fn capture_tys(&self, f: FnId) -> Option<Vec<&'p IrType>> {
        self.prog.functions.get(f.index()).map(|f| f.captures.iter().map(|(_, t)| t).collect())
    }

    /// Lexicographic [`Machine::cmp_hooked_at`] of two sequences, then by length.
    fn cmp_hooked_seq<'t>(&mut self, xs: &[Value<'p>], ys: &[Value<'p>], hook: CoreTrait, law: bool, ty_at: &dyn Fn(usize) -> Option<&'t IrType>, depth: usize) -> R<Ordering> {
        for (i, (x, y)) in xs.iter().zip(ys).enumerate() {
            match self.cmp_hooked_at(x, y, hook, law, ty_at(i), depth + 1)? {
                Ordering::Equal => {}
                other => return Ok(other),
            }
        }
        Ok(xs.len().cmp(&ys.len()))
    }

    /// The hand-written `tr` impl for a value of data type `t` whose static
    /// type is `ty`: the one registered at its type arguments. Every
    /// structural site passes its operands' types, so a value of a data type
    /// with impls reached without its type is an internal error, never a
    /// guess between them. An effect law's comparison (`law`) uses only an
    /// impl with no type parameters, and compares structurally what it
    /// can't match to one.
    fn core_impl(&self, t: TypeIdx, tr: CoreTrait, ty: Option<&IrType>, law: bool) -> R<Option<FnId>> {
        let Some(entries) = self.core.get(&(t, tr)) else { return Ok(None) };
        let used = |c: &&&CoreImpl| !(law && c.generic);
        match ty {
            Some(IrType::Adt(at, args)) if *at == t => Ok(entries.iter().find(|c| type_args_match(&c.args, args)).filter(used).map(|c| c.func)),
            _ if law => Ok(entries.iter().find(|c| c.args.is_empty()).filter(used).map(|c| c.func)),
            _ => {
                let name = self.prog.types.get(t.index()).map_or("?", |td| td.name.as_str());
                Err(self.internal(format!("a `{name}` value reached a structural comparison or `show` without its static type")))
            }
        }
    }

    /// The result of a hand-written `Ord::cmp`: the prelude's `Ordering`,
    /// whose constructors are `Less | Equal | Greater` in that order.
    fn ordering_of(&self, v: &Value<'p>) -> R<Ordering> {
        match v {
            Value::Ctor(_, 0, _) => Ok(Ordering::Less),
            Value::Ctor(_, 1, _) => Ok(Ordering::Equal),
            Value::Ctor(_, 2, _) => Ok(Ordering::Greater),
            _ => Err(self.internal("Ord::cmp did not return an Ordering")),
        }
    }

    /// Run every top-level constant's initializer, in order; the first trap
    /// fails the run.
    pub(crate) fn init_globals(&mut self) -> R<()> {
        self.run_initializers(false)
    }

    /// [`Self::init_globals`] for a test run (`ker test`, documentation
    /// examples): a constant whose initializer calls `extern "C"`, which the
    /// evaluator cannot run (`E_EVAL_FOREIGN`), is deferred instead, so the
    /// tests that never read it still run; reading it traps with that code.
    /// Any other trap still fails the run.
    pub(crate) fn init_globals_for_tests(&mut self) -> R<()> {
        self.run_initializers(true)
    }

    fn run_initializers(&mut self, defer_foreign: bool) -> R<()> {
        let prog = self.prog;
        self.globals = vec![None; prog.globals.len()];
        self.foreign_globals.clear();
        for g in &prog.globals {
            match self.call(g.init, Vec::new()) {
                Ok(v) => {
                    if let Some(slot) = self.globals.get_mut(g.id.index()) {
                        *slot = Some(v);
                    }
                }
                Err(e) if defer_foreign && e.code == "E_EVAL_FOREIGN" => {
                    self.foreign_globals.insert(g.id);
                }
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    /// Read the top-level constant `g` as a program does: one that was never
    /// initialized (deferred by [`Self::init_globals_for_tests`]) traps.
    pub(crate) fn read_global(&self, g: GlobalId) -> R<()> {
        match self.globals.get(g.index()) {
            Some(Some(_)) => Ok(()),
            _ => Err(self.uninit_global(g)),
        }
    }

    /// Run `func(args)` to completion on a fresh stack.
    pub(crate) fn call(&mut self, func: FnId, args: Vec<Value<'p>>) -> R<Value<'p>> {
        self.stack.clear();
        // Each entry (`main`, a test, a global's initializer) starts with no
        // restricted package active (a trapped test leaves none behind).
        self.caps_scope.clear();
        self.law_base = None;
        self.law_prompts.clear();
        self.law_states.clear();
        self.law_snapshots.clear();
        self.depth_limit = MAX_EVAL_FRAMES;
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
                    if self.tracer.is_some() {
                        self.trace_step(e)?;
                    }
                    let len = self.stack.len();
                    if len > self.depth_limit {
                        // v0.4-rc3 (Fable High): only real nesting counts. A
                        // frame waiting to wrap a constructor around a
                        // recursive call's result (`Cons(n, g(n - 1))`, tail
                        // recursion modulo cons, a loop on native) does not.
                        let deep = self.stack.iter().filter(|f| !is_trmc_frame(f)).count();
                        if deep > MAX_EVAL_FRAMES {
                            return Err(self.call_too_deep());
                        }
                        self.depth_limit = len + (MAX_EVAL_FRAMES - deep).max(len / 4);
                    } else if self.depth_limit > MAX_EVAL_FRAMES && len < MAX_EVAL_FRAMES / 2 {
                        self.depth_limit = MAX_EVAL_FRAMES;
                    }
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
                // A fatal trap ends the program (exit code 3, as native's
                // poisoned `KtCtx`): no further Ker code runs, so no user
                // `finally` either. The stack is dropped whole; host
                // resources are released by their Rust owners.
                Err(e) => {
                    self.stack.clear();
                    self.pending_ev.clear();
                    return Err(e);
                }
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
                self.record_law_handler_state(&h);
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
                        self.stack.push(Frame::AfterFin(then));
                        self.enter_fin(&fin, h.state)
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
            Frame::Mask(..) | Frame::Reindex(..) | Frame::Mark(_) => Ok(Step::Return(v)),
            Frame::ParMapResult => {
                if self.thread_bound(&v) {
                    return Err(self.trap(TrapCategory::Internal, "E_CONT_THREAD", "par_map: a result cannot cross threads"));
                }
                Ok(Step::Return(v))
            }
            Frame::Fin(fin, state) => {
                if fin.done.get() {
                    return Ok(Step::Return(v));
                }
                fin.done.set(true);
                self.stack.push(Frame::AfterFin(Then::Return(v)));
                self.enter_fin(&fin, state)
            }
            Frame::AfterFin(then) => self.then(then),
            Frame::UnwindTo(u) => self.unwind_to(*u),
            Frame::ClauseEnd(k) => {
                if k.state.get() != ContState::Live {
                    return Ok(Step::Return(v));
                }
                if !has_fins(&k.frames.borrow()) {
                    if k.multi {
                        if self.law_base.is_some() && k.frames.borrow().iter().any(|f| self.law_marked(f)) {
                            self.law_unresumed_multi.push(k);
                        }
                    } else {
                        for f in k.frames.borrow().iter().rev() {
                            if let Frame::Handler(h) = f {
                                self.record_law_handler_state(h);
                            }
                        }
                        k.state.set(ContState::Unwound);
                        k.frames.borrow_mut().clear();
                    }
                    return Ok(Step::Return(v));
                }
                k.state.set(ContState::Unwound);
                let frames = std::mem::take(&mut *k.frames.borrow_mut());
                // The dropped continuation goes back on the stack above a
                // mark and is unwound frame by frame: each of its `finally`
                // clauses runs under its own enclosing handlers.
                self.next_prompt += 1;
                let id = self.next_prompt;
                self.stack.push(Frame::Mark(id));
                self.caps_scope.resume(&k.caps);
                self.push_dropped(frames);
                self.unwind_to(Unwind::Mark(id, Then::Return(v)))
            }
        }
    }

    /// Enter a `finally` clause with the handler state it sees.
    fn enter_fin(&mut self, fin: &FinState<'p>, state: Option<Value<'p>>) -> R<Step<'p>> {
        let mut args = fin.caps.clone();
        if let Some(s) = state {
            args.push(s);
        }
        self.enter(fin.func, args)
    }

    /// Put the frames of a dropped continuation back on the stack to be
    /// unwound, head handler included (Fable B2): every `finally` inside
    /// the continuation runs under the handlers that enclosed it when it
    /// was captured, so an operation it performs reaches the handler that
    /// dropped the continuation (a sandbox), never an outer one (the host).
    /// The head handler's own `finally` runs when the unwind passes it,
    /// after the frames above it.
    fn push_dropped(&mut self, frames: Vec<Frame<'p>>) {
        self.stack.extend(frames);
    }

    /// Unwind the stack one frame at a time toward `u`'s target. A
    /// not-yet-run `finally` met on the way runs right there, with every
    /// frame below it still installed (so an operation it performs reaches
    /// the handlers that enclose it, never an outer one), under a
    /// `Frame::UnwindTo` that resumes this unwind when it returns.
    fn unwind_to(&mut self, u: Unwind<'p>) -> R<Step<'p>> {
        self.pending_ev.clear();
        loop {
            let Some(f) = self.stack.pop() else {
                return Err(self.internal("the target of an unwind is not on the stack"));
            };
            match f {
                Frame::Handler(h) => {
                    self.record_law_handler_state(&h);
                    if matches!(&u, Unwind::Prompt(p, ..) if *p == h.prompt) {
                        let Unwind::Prompt(_, func, mut args) = u else { unreachable!() };
                        // The clause gets the state the handler holds now.
                        // Its own writes to it are local: with no `resume`,
                        // nothing commits them back, so the handler's own
                        // `finally` sees `h.state` as it stands here.
                        if let Some(s) = &h.state {
                            args.push(s.clone());
                        }
                        // The handler's own `finally` belongs to the
                        // clause's exit.
                        if let Some(fin) = h.fin {
                            if !fin.done.get() {
                                self.stack.push(Frame::Fin(fin, h.state));
                            }
                        }
                        return self.enter(func, args);
                    }
                    if let Some(fin) = h.fin {
                        if !fin.done.get() {
                            fin.done.set(true);
                            self.stack.push(Frame::UnwindTo(Box::new(u)));
                            return self.enter_fin(&fin, h.state);
                        }
                    }
                }
                Frame::Fin(fin, state) => {
                    if !fin.done.get() {
                        fin.done.set(true);
                        self.stack.push(Frame::UnwindTo(Box::new(u)));
                        return self.enter_fin(&fin, state);
                    }
                }
                Frame::Mark(id) => {
                    if matches!(&u, Unwind::Mark(m, _) if *m == id) {
                        let Unwind::Mark(_, then) = u else { unreachable!() };
                        return self.then(then);
                    }
                }
                // An abort out of a `finally` supersedes the unwind it
                // interrupted.
                Frame::UnwindTo(_) => {}
                Frame::ClauseEnd(k) => {
                    if k.state.get() == ContState::Live {
                        k.state.set(ContState::Unwound);
                        let frames = std::mem::take(&mut *k.frames.borrow_mut());
                        self.caps_scope.resume(&k.caps);
                        self.push_dropped(frames);
                    }
                }
                Frame::AfterFin(_) | Frame::Let { .. } | Frame::Loop { .. } | Frame::Mask(..) | Frame::Reindex(..) | Frame::ParMapResult => {}
            }
        }
    }

    fn then(&mut self, then: Then<'p>) -> R<Step<'p>> {
        match then {
            Then::Return(v) => Ok(Step::Return(v)),
            Then::Call(f, args) => self.enter(f, args),
        }
    }

    // ---- errors ---------------------------------------------------------

    pub(super) fn trap(&self, category: TrapCategory, code: &str, message: impl Into<String>) -> EvalError {
        let f = self.prog.functions.get(self.func.index());
        EvalError { category, code: code.to_string(), message: message.into(), source: f.map(|f| f.source), span: f.map(|f| f.span), is_unhandled_throw: false }
    }

    fn uninit_global(&self, g: GlobalId) -> EvalError {
        let name = self.prog.globals.get(g.index()).map(|g| g.name.as_str()).unwrap_or("?");
        if self.foreign_globals.contains(&g) {
            return self.trap(
                TrapCategory::Internal,
                "E_EVAL_FOREIGN",
                format!("the top-level constant `{}` calls `extern \"C\"` code, which the reference evaluator cannot execute", name),
            );
        }
        self.trap(TrapCategory::Internal, "E_TRAP_UNINIT_GLOBAL", format!("the top-level constant `{}` was read before its initializer finished", name))
    }

    pub(super) fn internal(&self, message: impl Into<String>) -> EvalError {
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
    pub(super) fn arg(&mut self, a: &Atom, mv: Option<&[u32]>) -> Value<'p> {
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
        if !self.law_fns.is_empty() {
            if let Some(&(_, k)) = self.law_fns.iter().find(|(g, _)| *g == func) {
                self.stats.calls += 1;
                return self.law_intrinsic(k);
            }
        }
        // `par_map`'s elements and closure cross to pool threads on native,
        // which refuses a value bound to its thread among them (a non-empty
        // input only, as `kt_par_map`); the evaluator traps the same way
        // instead of running it in place.
        if self.par_map_fns.contains(&func) && matches!(args.first(), Some(Value::Array(xs)) if !xs.is_empty()) {
            if args.iter().any(|a| self.thread_bound(a)) {
                return Err(self.trap(TrapCategory::Continuation, "E_CONT_THREAD", "par_map: a continuation cannot cross threads (nor can a device tensor or foreign handle)"));
            }
            self.stack.push(Frame::ParMapResult);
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

    /// The innermost contract clause or invariant whose condition is being
    /// computed: in the running function, which is about to bind `at`, or in
    /// one that waits for it.
    pub(super) fn check_around(&self, at: Option<LocalId>) -> Option<&'p str> {
        let waiting = self.stack.iter().rev().filter_map(|f| if let Frame::Let { var, func, .. } = f { Some((*func, *var)) } else { None });
        at.map(|var| (self.func, var)).into_iter().chain(waiting).find_map(|(f, var)| {
            let checks = self.prog.checks.get(&self.prog.functions[f.index()].name)?;
            checks.iter().find(|(locals, _)| locals.contains(&var.0)).map(|(_, check)| check.as_str())
        })
    }

    fn eval(&mut self, e: &'p IrExpr) -> R<Step<'p>> {
        match e {
            IrExpr::Atom(a) => Ok(Step::Return(self.atom(a))),
            IrExpr::Let { var, rhs, body, .. } => self.eval_let(*var, rhs, body),
            IrExpr::Switch { scrut, arms, default, .. } => {
                let v = self.atom(scrut);
                // rc2 (Neon M6): `match` on a differentiated value.
                if self.tracer.is_some() && !arms.is_empty() && matches!(v, Value::Traced(_)) {
                    return Err(self.ad_unsupported("a `match` (or `if`) on a differentiated value is data-dependent control flow, which cannot be differentiated".into()));
                }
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

    // Integers own no references. Copy them straight from the activation
    // without consulting the last-use map or building temporary Values.
    fn local_int(&self, atom: &Atom) -> Option<i64> {
        match atom {
            Atom::Int(i) => Some(*i),
            Atom::Local(l) => match self.env.get(l.index())? {
                Value::Int(i) => Some(*i),
                _ => None,
            },
            _ => None,
        }
    }

    fn eval_let(&mut self, var: LocalId, rhs: &'p IrRhs, body: &'p IrExpr) -> R<Step<'p>> {
        let scalar = match rhs {
            IrRhs::Atom(a) => self.local_int(a).map(Value::Int),
            IrRhs::Assign { var: dst, value } => self.local_int(value).map(|n| {
                self.bind(*dst, Value::Int(n));
                Value::Unit
            }),
            IrRhs::Builtin { op, args, .. } => match args.as_slice() {
                [a, b] => match (self.local_int(a), self.local_int(b)) {
                    (Some(x), Some(y)) => self.int_binary(*op, x, y)?,
                    _ => None,
                },
                _ => None,
            },
            _ => None,
        };
        if let Some(v) = scalar {
            self.bind(var, v);
            return Ok(Step::Eval(body));
        }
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
                let old = self.arg(base, mv);
                let Value::Record(fs) = &old else { return Err(self.internal("record update on a non-record")) };
                let mut new: Vec<(&'p str, Value<'p>)> = fs.to_vec();
                drop(old);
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
                let class = self.class_of(*func);
                Value::Closure(Rc::new(ClosureValue { func: *func, captures, class }))
            }
            IrRhs::Builtin { op: BuiltinOp::Tensor(t), args, .. } => self.tensor_builtin(*t, args, mv)?,
            IrRhs::Builtin { op, args, arg_types } => self.builtin(*op, args, arg_types, mv)?,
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
                let callee_v = self.arg(callee, mv);
                let Value::Closure(c) = &callee_v else { return Err(self.internal("call of a non-function")) };
                let c = c.clone();
                drop(callee_v);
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
            IrRhs::Mask { label, body: inner, .. }
            | IrRhs::Reindex { label, body: inner, .. } => {
                if matches!(**inner, IrRhs::CallDirect { .. } | IrRhs::CallIndirect { .. } | IrRhs::Perform { .. } | IrRhs::Handle(_) | IrRhs::Resume { .. } | IrRhs::Mask { .. } | IrRhs::Reindex { .. }) {
                    self.pending_ev.push(match rhs {
                        IrRhs::Reindex { map, tail_base, .. } => Frame::Reindex(label, map, *tail_base),
                        IrRhs::Mask { behind, .. } => Frame::Mask(label, *behind),
                        _ => unreachable!("matched Mask or Reindex above"),
                    });
                    return self.eval_rhs(var, inner, body, false);
                }
                return self.eval_rhs(var, inner, body, tail_ret);
            }
        };
        self.bind(var, v);
        Ok(Step::Eval(body))
    }

    fn handle(&mut self, var: LocalId, body: &'p IrExpr, h: &'p Handler, mv: Option<&[u32]>, tail_ret: bool) -> R<Step<'p>> {
        let state_ty = h.state.as_ref().map(|(t, _)| t);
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
        self.stack.push(Frame::Handler(HandlerFrame { prompt, effect: h.effect, args: &h.effect_args, scoped: h.scoped, scope: self.caps_scope.mark(), caps: Rc::new(HandlerCaps { ret, clauses }), state, state_ty, fin }));
        if h.scoped {
            body_caps.push(Value::Prompt(prompt));
        }
        self.enter(h.body.func, body_caps)
    }

    /// Handler routing rule (identical to `kt_prompt_find_ev` in `runtime_v2.c`):
    ///
    /// A perform of `(effect, args)` starts at skip-depth `skip = 0` and walks
    /// outward through pending evidence frames and the evaluation stack:
    /// - `Frame::Reindex(k, map, tail_base)` on a matching key maps `skip` to
    ///   `map[skip]` if `skip < map.len()`, else `tail_base + (skip - map.len())`.
    /// - `Frame::Mask(k, behind)` is the special case `map = [0..behind]`,
    ///   `tail_base = behind + 1` (lifting only `skip >= behind` by +1).
    /// - Each matching ambient `Frame::Handler` handles the operation if
    ///   `skip == 0`, otherwise decrements `skip` by 1 and continues outward.
    fn find_handler(&self, effect: EffectIdx, args: &[IrType]) -> Option<usize> {
        let mut skip = 0u32;
        let mut look = |f: &Frame<'p>| -> bool {
            match f {
                Frame::Reindex(k, map, tail_base) if k.matches(effect, args) => {
                    skip = map.get(skip as usize).copied().unwrap_or_else(|| tail_base.saturating_add(skip - map.len() as u32));
                }
                Frame::Mask(k, behind) if k.matches(effect, args) => {
                    if skip >= *behind {
                        skip = skip.saturating_add(1);
                    }
                }
                Frame::Handler(h) if !h.scoped && same_label(h.effect, h.args, effect, args) => {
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
        let spawn_inherit = if e.host && e.name == "CapsScope" { None } else { self.spawn_inherit.take() };
        let opname = e.ops.get(op as usize).map(|o| o.name.as_str()).unwrap_or("?");
        let found = match &target {
            None => self.find_handler(effect, effect_args),
            Some(Value::Prompt(p)) => {
                // A `par_map` task sees no handler outside it.
                let found = self
                    .stack
                    .iter()
                    .enumerate()
                    .rev()
                    .take_while(|(_, f)| !matches!(f, Frame::ParMapResult))
                    .find(|(_, f)| matches!(f, Frame::Handler(h) if h.prompt == *p))
                    .map(|(i, _)| i);
                if found.is_none() {
                    self.pending_ev.clear();
                    let msg = prog.prompt_exited_message(effect, op);
                    return Err(self.trap(TrapCategory::Continuation, "E_PROMPT_EXITED", msg));
                }
                found
            }
            Some(Value::Dir(d)) => {
                self.pending_ev.clear();
                let d = *d;
                let v = self.dir_op(d, opname, args)?;
                self.bind(var, v);
                return Ok(Step::Eval(body));
            }
            Some(_) => return Err(self.internal("perform through a value that is not a handle")),
        };
        let Some(i) = found else {
            self.pending_ev.clear();
            if e.host {
                let v = self.host_op(e, op, args, spawn_inherit)?;
                self.bind(var, v);
                return Ok(Step::Eval(body));
            }
            if prog.throw_effect == Some(effect) {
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
        let (func, mut argv, state, prompt, scope) = match &self.stack[i] {
            Frame::Handler(h) => match h.caps.clauses.get(op as usize) {
                Some((f, caps)) => (*f, caps.clone(), h.state.clone(), h.prompt, h.scope),
                None => return Err(self.internal("handler has no clause for this operation")),
            },
            _ => return Err(self.internal("continuation does not start at a handler")),
        };
        let multi = e.ops.get(op as usize).is_some_and(|o| o.multi);
        if e.ops.get(op as usize).is_some_and(|o| o.abort) {
            // A `-> Never` operation unwinds the handled computation first,
            // one frame at a time: the `finally` clauses strictly inside the
            // handler run, innermost first, *before* the clause, each with
            // the frames below it (the catching handler included) still
            // installed. The handler's own `finally` belongs to the
            // clause's exit.
            self.pending_ev.clear();
            // The clause has no `resume`; what it receives is already unwound.
            let k = Rc::new(ContValue { frames: std::cell::RefCell::new(Vec::new()), multi: false, state: std::cell::Cell::new(ContState::Unwound), caps: CapsSlice::default() });
            argv.extend(args);
            argv.push(Value::Cont(k));
            // The handler state is appended when the unwind reaches the
            // handler (see `Unwind::Prompt`), after the inner `finally`s.
            return self.unwind_to(Unwind::Prompt(prompt, func, argv));
        }
        if !tail_ret {
            self.push_ret(var, body);
        }
        let frames = self.stack.split_off(i);
        // A one-shot continuation always gets a `ClauseEnd`: when the clause
        // returns without resuming it, it is unwound (running any `finally`
        // clauses it holds), so resuming it later — after it escaped the
        // clause — traps `E_PROMPT_EXITED` instead of re-entering a handler
        // that has already returned (Sol H4). A `multi` continuation is only
        // tracked when it holds `finally` clauses or a handler whose final
        // state an effect law compares.
        let track = !multi || has_fins(&frames) || frames.iter().any(|f| self.law_marked(f));
        let k = Rc::new(ContValue { frames: std::cell::RefCell::new(frames), multi, state: std::cell::Cell::new(ContState::Live), caps: self.caps_scope.capture(scope) });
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
        let Value::Cont(c) = &k else { return Err(self.internal("resume of a non-continuation")) };
        let c = c.clone();
        drop(k);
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
        self.caps_scope.resume(&c.caps);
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
        // Handlers a clause installed around `resume` hold the body too.
        if frames.iter().any(|f| self.law_marked(f)) {
            self.mark_law_handlers();
        }
        self.stack.extend(frames);
        Ok(Step::Return(v))
    }

}
