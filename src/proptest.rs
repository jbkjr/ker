//! Property-based testing and unit test runner (`run_tests`), seeded
//! size-bounded generators, deterministic shrinking, and replay formatting.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use crate::core_ir::{FnId, IrType, Program, PropDef, TypeIdx};
use crate::eval::machine::{Machine, Moves};
use crate::eval::value::{collection_kind, key_cmp_checked};
use crate::eval::{key_cmp, on_big_stack, show, type_name, EvalError, TrapCategory, Value, DEFAULT_SAMPLES, DEFAULT_SEED};
use crate::host::{CaptureHost, SplitMix64};
use crate::json::Json;
use crate::span::{SourceMap, Span};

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
    /// v0.4: names of tests and properties not to run (hermetic cache hits).
    pub skip: Vec<String>,
    /// v0.4-rc2 A3: tests and properties not to run, by identity
    /// `(source name, test name)` ([`test_identity`]): two modules may each
    /// have a test of the same name.
    pub skip_ids: Vec<(String, String)>,
    /// v0.4-rc2 A14: `itest`s, by identity. They run on the real host
    /// (`StdHost`) instead of the hermetic one, and are never skipped.
    pub live_ids: Vec<(String, String)>,
    /// v0.4-rc2 F-M2: `(owner, law)` of every law with a `requires` guard. A
    /// sample the guard rejects does not count, and a law whose guard
    /// accepts none of the samples fails (it was never exercised).
    pub guarded_laws: Vec<(String, String)>,
    /// v0.4-rc3: when non-empty, only tests and properties lowered from a
    /// source whose name starts with one of these prefixes run (`ker test`
    /// on a package passes `pkg:<root>/`: a dependency's tests and `itest`s
    /// run only under `ker test` of that dependency).
    pub source_prefixes: Vec<String>,
}

impl Default for TestOptions {
    fn default() -> Self {
        TestOptions {
            seed: DEFAULT_SEED,
            samples: DEFAULT_SAMPLES,
            filter: None,
            exact: false,
            repl_replay: false,
            file: None,
            prop_param_names: Vec::new(),
            max_shrinks: 2000,
            skip: Vec::new(),
            skip_ids: Vec::new(),
            live_ids: Vec::new(),
            guarded_laws: Vec::new(),
            source_prefixes: Vec::new(),
        }
    }
}

impl TestOptions {
    /// Whether a test or property lowered from `source` belongs to the
    /// tests this run covers ([`TestOptions::source_prefixes`]).
    pub fn covers_source(&self, program: &Program, source: u32) -> bool {
        self.source_prefixes.is_empty() || program.sources.get(source as usize).is_some_and(|s| self.source_prefixes.iter().any(|p| s.starts_with(p.as_str())))
    }
}

/// A test's identity across modules: the name of the source it was lowered
/// from (its module) and its name.
pub fn test_identity(program: &Program, source: u32, name: &str) -> (String, String) {
    (program.sources.get(source as usize).cloned().unwrap_or_default(), name.to_string())
}

/// The trap message a rejected `requires` guard raises in a law property
/// marked by [`mark_requires_guards`]. Public so a law expansion can raise
/// it explicitly (any guard shape): the runner counts every trap with this
/// exact message as a rejected sample, never as a pass or a failure.
pub const REQUIRES_REJECTED: &str = "ker:requires-rejected";

/// A copy of `program` in which the `requires` guard of every law listed in
/// `guarded` traps with [`REQUIRES_REJECTED`] instead of passing vacuously.
/// The guard is desugared to `if !(guard) { true } else { body }`, which
/// lowers to a `switch` on `compare==(guard, false)` whose `true` arm
/// returns `true`; the first such switch in the property (or a function of
/// the same source it calls or creates) is the guard.
fn mark_requires_guards(program: &Program, guarded: &[(String, String)]) -> Program {
    use crate::core_ir::{Atom, BuiltinOp, CmpOp, IrExpr, IrRhs, SwitchPat};
    fn mark(e: &mut IrExpr, source: u32, negs: &mut Vec<crate::core_ir::LocalId>) -> bool {
        match e {
            IrExpr::Let { var, rhs, body, .. } => {
                if let IrRhs::Builtin { op: BuiltinOp::Compare(CmpOp::Eq), args, .. } = rhs {
                    if matches!(args.get(1), Some(Atom::Bool(false))) {
                        negs.push(*var);
                    }
                }
                if let IrRhs::Expr(inner) = rhs {
                    if mark(inner, source, negs) {
                        return true;
                    }
                }
                mark(body, source, negs)
            }
            IrExpr::Switch { scrut: Atom::Local(l), arms, .. } if negs.contains(l) => {
                for a in arms.iter_mut() {
                    if matches!(a.pat, SwitchPat::Bool(true)) && matches!(a.body, IrExpr::Atom(Atom::Bool(true))) {
                        a.body = IrExpr::Trap { message: REQUIRES_REJECTED.to_string(), source, span: crate::span::Span::default() };
                        return true;
                    }
                }
                false
            }
            _ => false,
        }
    }
    let mut p = program.clone();
    for prop in &program.props {
        let Some(law) = &prop.law else { continue };
        if !guarded.iter().any(|(o, l)| *o == law.owner && *l == law.law) {
            continue;
        }
        // The property itself, then the functions of its source it calls or
        // creates (an effect law observes its side inside a handler).
        let mut todo = vec![prop.func];
        let mut seen = HashSet::new();
        while let Some(f) = todo.pop() {
            if !seen.insert(f) {
                continue;
            }
            let func = &mut p.functions[f.index()];
            let source = func.source;
            if mark(&mut func.body, source, &mut Vec::new()) {
                break;
            }
            let mut refs = Vec::new();
            collect_closures(&p.functions[f.index()].body, &mut refs);
            todo.extend(refs.into_iter().filter(|g| p.functions.get(g.index()).is_some_and(|gf| gf.source == source)));
        }
    }
    p
}

fn collect_closures(e: &crate::core_ir::IrExpr, out: &mut Vec<FnId>) {
    use crate::core_ir::{IrExpr, IrRhs};
    match e {
        IrExpr::Let { rhs, body, .. } => {
            match rhs {
                IrRhs::MakeClosure { func, .. } | IrRhs::CallDirect { func, .. } => out.push(*func),
                IrRhs::Handle(h) => {
                    out.push(h.body.func);
                    out.extend(h.clauses.iter().map(|c| c.handler.func));
                }
                IrRhs::Expr(inner) | IrRhs::Loop { body: inner, .. } => collect_closures(inner, out),
                _ => {}
            }
            collect_closures(body, out);
        }
        IrExpr::Switch { arms, default, .. } => {
            arms.iter().for_each(|a| collect_closures(&a.body, out));
            if let Some(d) = default {
                collect_closures(d, out);
            }
        }
        _ => {}
    }
}

/// `(owner, law)` of every law with a `requires` guard in a checked program
/// (for [`TestOptions::guarded_laws`]).
pub fn guarded_laws(c: &crate::driver::Checked) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for m in &c.resolved.modules {
        for item in &m.ast.items {
            let (owner, laws) = match &item.kind {
                crate::ast::ItemKind::Trait(t) => (&t.name, &t.laws),
                crate::ast::ItemKind::Effect(e) => (&e.name, &e.laws),
                _ => continue,
            };
            for l in laws.iter().filter(|l| l.requires.is_some()) {
                out.push((owner.clone(), l.name.clone()));
            }
        }
    }
    out
}

/// Identities ([`test_identity`]) of the `itest`s of a checked and lowered
/// program (for [`TestOptions::live_ids`]).
pub fn itest_ids(c: &crate::driver::Checked, program: &Program) -> Vec<(String, String)> {
    let mut live = HashSet::new();
    for m in &c.resolved.modules {
        let src = c.sources.get(m.source).name.clone();
        for item in &m.ast.items {
            if let crate::ast::ItemKind::Test(t) = &item.kind {
                if t.itest {
                    live.insert((src.clone(), t.name.clone()));
                }
            }
        }
    }
    program.tests.iter().map(|t| test_identity(program, t.source, &t.name)).filter(|id| live.contains(id)).collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TestKind {
    Test,
    Prop,
    /// A property generated from a trait or effect `law` (v0.4 L1).
    Law,
}

impl TestKind {
    pub fn as_str(self) -> &'static str {
        match self {
            TestKind::Test => "test",
            TestKind::Prop => "prop",
            TestKind::Law => "law",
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
    /// The law a `Law` outcome checks.
    pub law: Option<crate::ast::LawMeta>,
    /// How the law was verified: sampling gives `Tested`, never `Proved`.
    pub law_status: Option<crate::ast::LawStatus>,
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
    let marked = if opts.guarded_laws.is_empty() { None } else { Some(mark_requires_guards(program, &opts.guarded_laws)) };
    let program = marked.as_ref().unwrap_or(program);
    on_big_stack(move || {
        let moves = Moves::build(program);
        let mut host = CaptureHost::new();
        let mut m = Machine::new(program, &moves, &mut host);
        let mut report = TestReport { seed: opts.seed, samples: opts.samples, file: opts.file.clone(), outcomes: Vec::new(), setup_error: None };
        if let Err(e) = m.init_globals() {
            report.setup_error = Some(e);
            return report;
        }
        let live = |source: u32, name: &str| opts.live_ids.contains(&test_identity(program, source, name));
        let wanted = |source: u32, name: &str| {
            if !opts.covers_source(program, source) {
                return false;
            }
            let skipped = !live(source, name) && (opts.skip.iter().any(|s| s == name) || opts.skip_ids.contains(&test_identity(program, source, name)));
            !skipped && opts.filter.as_ref().map(|f| if opts.exact { name == f } else { name.contains(f.as_str()) }).unwrap_or(true)
        };
        // `itest`s run on the real host, in a machine of their own; their stdout
        // goes to stderr so the report (or `--json` document) stays parseable.
        let mut std_host = crate::host::StdHost::for_tests();
        let any_live = program.tests.iter().any(|t| live(t.source, &t.name) && wanted(t.source, &t.name));
        let mut live_m: Option<Result<Machine, EvalError>> = if any_live {
            let mut lm = Machine::new(program, &moves, &mut std_host);
            Some(lm.init_globals().map(|()| lm))
        } else {
            None
        };
        for t in &program.tests {
            if !wanted(t.source, &t.name) {
                continue;
            }
            let r = match live_m.as_mut() {
                Some(Ok(lm)) if live(t.source, &t.name) => lm.call(t.func, Vec::new()),
                Some(Err(e)) if live(t.source, &t.name) => Err(e.clone()),
                _ => m.call(t.func, Vec::new()),
            };
            report.outcomes.push(TestOutcome { kind: TestKind::Test, name: t.name.clone(), passed: r.is_ok(), source: t.source, span: t.span, samples_run: 0, error: r.err(), counterexample: None, law: None, law_status: None });
        }
        for (pi, p) in program.props.iter().enumerate() {
            if !wanted(p.source, &p.name) {
                continue;
            }
            let names = opts.prop_param_names.get(pi).cloned().unwrap_or_default();
            report.outcomes.push(run_prop(&mut m, p, opts, names));
        }
        report
    })
}

enum PropRun<'p> {
    Pass,
    False,
    Trap(EvalError),
    /// A `requires` guard rejected the input (see [`mark_requires_guards`]).
    Rejected,
    /// An effect law whose two sides were observably different:
    /// `(lhs, rhs, lhs_trace, rhs_trace)`.
    Unequal(Vec<Value<'p>>),
}

fn check_once<'p>(m: &mut Machine<'p, '_>, func: FnId, args: Vec<Value<'p>>, effect_law: bool) -> PropRun<'p> {
    match &m.call(func, args) {
        Ok(Value::Bool(true)) if !effect_law => PropRun::Pass,
        Ok(Value::Bool(false)) if !effect_law => PropRun::False,
        Ok(Value::Tuple(parts)) if effect_law && parts.len() == 4 => match key_cmp_checked(&parts[0], &parts[1]) {
            Ok(Ordering::Equal) => PropRun::Pass,
            _ => PropRun::Unequal(parts.to_vec()),
        },
        Ok(_) => PropRun::Trap(EvalError::new(TrapCategory::Internal, "E_TRAP_INTERNAL", "property did not return a Bool")),
        Err(e) if e.message == REQUIRES_REJECTED => PropRun::Rejected,
        Err(e) => PropRun::Trap(e.clone()),
    }
}

fn run_prop<'p>(m: &mut Machine<'p, '_>, p: &'p PropDef, opts: &TestOptions, names: Vec<String>) -> TestOutcome {
    let prog = m.prog;
    let samples = opts.samples.max(1);
    let mut rng = SplitMix64(opts.seed ^ fnv1a(&p.name));
    let kind = if p.law.is_some() { TestKind::Law } else { TestKind::Prop };
    let law_status = p.law.as_ref().map(|_| crate::ast::LawStatus::Tested);
    let effect_law = p.law.as_ref().is_some_and(|l| l.is_effect);
    let mut outcome = TestOutcome { kind, name: p.name.clone(), passed: true, source: p.source, span: p.span, samples_run: 0, error: None, counterexample: None, law: p.law.clone(), law_status };
    let names: Vec<String> = if names.len() == p.params.len() { names } else { (1..=p.params.len()).map(|i| format!("arg{}", i)).collect() };
    let inhabit = Inhabit::new(prog);
    let guarded = p.law.as_ref().is_some_and(|l| opts.guarded_laws.iter().any(|(o, n)| *o == l.owner && *n == l.law));
    let mut accepted = 0u32;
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
        let first = check_once(m, p.func, args.clone(), effect_law);
        if matches!(first, PropRun::Rejected) {
            continue;
        }
        accepted += 1;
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
                    let r = check_once(m, p.func, trial.clone(), effect_law);
                    if !matches!(r, PropRun::Pass | PropRun::Rejected) {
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
            PropRun::False if p.law.is_some() => "the law returned false".to_string(),
            PropRun::False => "returned false".to_string(),
            PropRun::Unequal(parts) => effect_law_failure(prog, p.law.as_ref(), parts),
            PropRun::Trap(e) => format!("trapped: {} [{}]", e.message, e.category),
            PropRun::Pass | PropRun::Rejected => String::new(),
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
    if guarded && accepted == 0 {
        outcome.passed = false;
        outcome.error = Some(EvalError { category: TrapCategory::Internal, code: VACUOUS.into(), message: format!("the `requires` guard rejected all {} samples, so the law was never exercised (vacuous)", samples), source: Some(p.source), span: Some(p.span), is_unhandled_throw: false });
    }
    outcome
}

/// The code of a guarded law whose `requires` accepted no sample.
const VACUOUS: &str = "E_PROP_VACUOUS";

/// An outcome's error as JSON. A vacuous law is a failed property, not an
/// evaluator fault: its category is `property` (Astra rc2 L13), not the
/// `internal` the evaluator's trap categories would give it.
fn outcome_error_json(e: &EvalError, prog_sources: &[String], sources: Option<&SourceMap>) -> Json {
    let j = e.to_json(prog_sources, sources);
    if e.code == VACUOUS {
        j.with("category", "property")
    } else {
        j
    }
}

/// Why an effect law failed: the two observations, then each side's
/// `(Call, Reply)` transcript (a `Bool` law has one side).
fn effect_law_failure<'p>(prog: &'p Program, law: Option<&crate::ast::LawMeta>, parts: &[Value<'p>]) -> String {
    let s = |i: usize| parts.get(i).map(|v| show(prog, v)).unwrap_or_default();
    if law.is_some_and(|l| l.equivalence) {
        format!(
            "the two sides are observably different: left (handler result, stdout, stderr) = {}, right = {}; left transcript (Call, Reply) = {}, right transcript = {}",
            s(0),
            s(1),
            s(2),
            s(3)
        )
    } else {
        let obs = match parts.first() {
            Some(Value::Tuple(t)) if t.len() == 2 => show(prog, &t[1]),
            _ => s(0),
        };
        format!("the law returned false under the handler: (handler result, stdout, stderr) = {}; transcript (Call, Reply) = {}", obs, s(2))
    }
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
    if matches!(kind, "SortedDict" | "Set") {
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
                TestKind::Prop => format!("test {:?} ({} samples)", o.name, o.samples_run),
                TestKind::Law => format!("{} ({} samples, {})", o.name, o.samples_run, o.law_status.as_ref().map(|s| s.as_str()).unwrap_or("tested")),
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
            if let Some(e) = o.error.as_ref().filter(|e| e.code == VACUOUS) {
                out.push_str(&format!("        PROPERTY NEVER EXERCISED [{}]: {}\n", e.code, e.message));
            } else if let Some(e) = &o.error {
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
                    .with("error", o.error.as_ref().map(|e| outcome_error_json(e, prog_sources, sources)).unwrap_or(Json::Null))
                    .with("counterexample", cx.unwrap_or(Json::Null))
                    .with(
                        "law",
                        o.law
                            .as_ref()
                            .map(|l| Json::obj().with("owner", l.owner.as_str()).with("instance", l.instance.as_str()).with("law", l.law.as_str()).with("effect", l.is_effect))
                            .unwrap_or(Json::Null),
                    )
                    .with("law_status", o.law_status.as_ref().map(|s| Json::from(s.as_str())).unwrap_or(Json::Null))
            })
            .collect();
        Json::obj()
            .with("schema_version", 1i64).with("protocol", crate::json::PROTOCOL_VERSION)
            .with("tool", "ker test")
            .with("tool_version", crate::pkg::TOOL_VERSION)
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
