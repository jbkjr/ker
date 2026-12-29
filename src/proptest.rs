//! Property-based testing and unit test runner (`run_tests`), seeded
//! size-bounded generators, deterministic shrinking, and replay formatting.

use std::collections::{HashMap, HashSet, VecDeque};
use std::rc::Rc;

use crate::core_ir::{FnId, IrType, Program, PropDef, TypeIdx};
use crate::eval::machine::{Machine, Moves, PROP_REJECTED};
use crate::eval::value::collection_kind;
use crate::eval::{on_big_stack, show, type_name, EvalError, TrapCategory, Value, DEFAULT_SAMPLES, DEFAULT_SEED};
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
    /// Run only tests lowered from the source of this name (`--in`): the
    /// module that tells apart tests of the same name in different modules.
    pub in_source: Option<String>,
    /// How a failing property's replay command is phrased.
    pub replay: Replay,
    /// Source path used in replay commands.
    pub file: Option<String>,
    /// Upper bound on shrinking attempts per failing property.
    pub max_shrinks: u32,
    /// Run `itest`s on the real host (`StdHost`); otherwise they run
    /// hermetically like every other test (doctests).
    pub live_itests: bool,
    /// Tests and properties not to run, by identity `(source name, test
    /// name)` ([`test_identity`]): cache hits, and tests that run natively.
    pub skip_ids: Vec<(String, String)>,
    /// v0.4-rc3: when non-empty, only tests and properties lowered from a
    /// source whose name starts with one of these prefixes run (`ker test`
    /// on a package passes `pkg:<root>/`: a dependency's tests and `itest`s
    /// run only under `ker test` of that dependency).
    pub source_prefixes: Vec<String>,
    /// Include `--release` in printed `replay:` commands.
    pub release: bool,
    /// Include `--contracts=verify-proved` in printed `replay:` commands.
    pub contracts_verify_proved: bool,
}

impl Default for TestOptions {
    fn default() -> Self {
        TestOptions {
            seed: DEFAULT_SEED,
            samples: DEFAULT_SAMPLES,
            filter: None,
            exact: false,
            in_source: None,
            replay: Replay::KerTest,
            file: None,
            max_shrinks: 2000,
            live_itests: false,
            skip_ids: Vec::new(),
            source_prefixes: Vec::new(),
            release: false,
            contracts_verify_proved: false,
        }
    }
}

impl TestOptions {
    /// Whether a test or property lowered from `source` belongs to the
    /// tests this run covers ([`TestOptions::source_prefixes`]).
    pub fn covers_source(&self, program: &Program, source: u32) -> bool {
        self.source_prefixes.is_empty() || program.sources.get(source as usize).is_some_and(|s| self.source_prefixes.iter().any(|p| s.starts_with(p.as_str())))
    }

    /// Why `in_source` selects nothing: it names none of `sources` (the
    /// program's source names, as reports and replays print them).
    pub fn unknown_in_source(&self, sources: &[String]) -> Option<String> {
        let want = self.in_source.as_deref().filter(|w| !sources.iter().any(|s| s == w))?;
        let near: Vec<&str> = sources.iter().map(String::as_str).filter(|s| s.ends_with(&format!("/{want}"))).collect();
        Some(match near.as_slice() {
            [] => format!("`--in {want}` names no source of this program; name a source as test reports and replays print it."),
            _ => format!("`--in {want}` names no source of this program; did you mean `{}`?", near.join("` or `")),
        })
    }

    /// Whether `filter`, `exact` and `in_source` select the test `name`
    /// lowered from the source named `source`.
    pub fn selects(&self, source: &str, name: &str) -> bool {
        self.in_source.as_ref().is_none_or(|m| m == source) && self.filter.as_ref().is_none_or(|f| if self.exact { name == f } else { name.contains(f.as_str()) })
    }
}

/// Names that tests or properties in more than one module of the run share.
/// The report names their module, and their replay commands pass `--in`.
pub fn shared_test_names(program: &Program, opts: &TestOptions) -> HashSet<String> {
    let mut first: HashMap<&str, u32> = HashMap::new();
    let mut shared = HashSet::new();
    let all = program.tests.iter().map(|t| (t.name.as_str(), t.source)).chain(program.props.iter().map(|p| (p.name.as_str(), p.source)));
    for (name, source) in all.filter(|(_, s)| opts.covers_source(program, *s)) {
        if *first.entry(name).or_insert(source) != source {
            shared.insert(name.to_string());
        }
    }
    shared
}

/// The command a failing property's report gives to rerun it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Replay {
    /// `ker test --seed ... --exact --filter NAME FILE`.
    KerTest,
    /// The REPL's `:test --seed ... --exact NAME`.
    Repl,
    /// None: a doctest's report already names its example, and
    /// `ker doc --test` reruns it with the same seed.
    None,
}

/// A test's identity across modules: the name of the source it was lowered
/// from (its module) and its name.
pub fn test_identity(program: &Program, source: u32, name: &str) -> (String, String) {
    (program.sources.get(source as usize).cloned().unwrap_or_default(), name.to_string())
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
    pub replay_cmd: Option<String>,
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
    /// [`shared_test_names`]: the report names these tests' modules.
    pub shared_names: HashSet<String>,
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
/// `in_source` names its module when another module has a test of the same name.
fn replay_command(opts: &TestOptions, name: &str, in_source: Option<&str>) -> Option<String> {
    let samples = if opts.samples != DEFAULT_SAMPLES { format!(" --samples {}", opts.samples) } else { String::new() };
    let module = in_source.map(|s| format!(" --in {}", shell_quote(s))).unwrap_or_default();
    match opts.replay {
        // The REPL takes the rest of the line as the name, so it needs no quoting.
        Replay::Repl => Some(format!(":test --seed {}{}{} --exact {}", opts.seed, samples, module, name)),
        Replay::KerTest => {
            let release = if opts.release { " --release" } else { "" };
            let contracts = if opts.contracts_verify_proved { " --contracts=verify-proved" } else { "" };
            Some(format!("ker test --seed {}{}{}{}{} --exact --filter {} {}", opts.seed, samples, release, contracts, module, shell_quote(name), shell_quote(opts.file.as_deref().unwrap_or("FILE.ker"))))
        }
        Replay::None => None,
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
        let shared_names = shared_test_names(program, opts);
        let mut report = TestReport { seed: opts.seed, samples: opts.samples, file: opts.file.clone(), outcomes: Vec::new(), setup_error: None, shared_names };
        let wanted = |source: u32, name: &str| {
            let id = test_identity(program, source, name);
            opts.covers_source(program, source) && !opts.skip_ids.contains(&id) && opts.selects(&id.0, name)
        };
        let moves = Moves::build(program);
        let mut host = CaptureHost::new();
        let mut m = Machine::new(program, &moves, &mut host);
        if let Err(e) = m.init_globals_for_tests() {
            report.setup_error = Some(e);
            return report;
        }
        // `itest`s run on the real host, in a machine of their own; their stdout
        // goes to stderr so the report (or `--json` document) stays parseable.
        let mut std_host = crate::host::StdHost::for_tests();
        let any_live = opts.live_itests && program.tests.iter().any(|t| t.itest && wanted(t.source, &t.name));
        let mut live_m: Option<Result<Machine, EvalError>> = if any_live {
            let mut lm = Machine::new(program, &moves, &mut std_host);
            Some(lm.init_globals_for_tests().map(|()| lm))
        } else {
            None
        };
        for t in &program.tests {
            if !wanted(t.source, &t.name) {
                continue;
            }
            let r = match live_m.as_mut() {
                Some(Ok(lm)) if t.itest => lm.call(t.func, Vec::new()),
                Some(Err(e)) if t.itest => Err(e.clone()),
                _ => m.call(t.func, Vec::new()),
            };
            report.outcomes.push(TestOutcome { kind: TestKind::Test, name: t.name.clone(), passed: r.is_ok(), source: t.source, span: t.span, samples_run: 0, error: r.err(), counterexample: None, law: None, law_status: None });
        }
        for p in &program.props {
            if !wanted(p.source, &p.name) {
                continue;
            }
            let in_source = report.shared_names.contains(&p.name).then(|| test_identity(program, p.source, &p.name).0);
            report.outcomes.push(run_prop(&mut m, p, opts, in_source.as_deref()));
        }
        report
    })
}

enum PropRun<'p> {
    Pass,
    False,
    Trap(EvalError),
    /// The law harness discarded the input (`$law::reject()` trapped with
    /// [`PROP_REJECTED`]): a `requires` guard refused it, or the handler
    /// never ran the law body.
    Rejected,
    /// An effect law whose two sides were observably different:
    /// `(lhs, rhs, lhs_trace, rhs_trace)`.
    Unequal(Vec<Value<'p>>),
}

fn check_once<'p>(m: &mut Machine<'p, '_>, func: FnId, args: Vec<Value<'p>>, effect_law: bool) -> PropRun<'p> {
    match &m.call(func, args) {
        Ok(Value::Bool(true)) if !effect_law => PropRun::Pass,
        Ok(Value::Bool(false)) if !effect_law => PropRun::False,
        Ok(Value::Tuple(parts)) if effect_law && parts.len() == 4 => match m.law_equal_for(&parts[0], &parts[1], func) {
            Ok(true) => PropRun::Pass,
            Ok(false) => PropRun::Unequal(parts.to_vec()),
            Err(e) => PropRun::Trap(e),
        },
        Ok(_) => PropRun::Trap(EvalError::new(TrapCategory::Internal, "E_TRAP_INTERNAL", "property did not return a Bool")),
        Err(e) if e.code == PROP_REJECTED => PropRun::Rejected,
        Err(e) => PropRun::Trap(e.clone()),
    }
}

fn run_prop<'p>(m: &mut Machine<'p, '_>, p: &'p PropDef, opts: &TestOptions, in_source: Option<&str>) -> TestOutcome {
    let prog = m.prog;
    let samples = opts.samples.max(1);
    let mut rng = SplitMix64(opts.seed ^ fnv1a(&p.name));
    let kind = if p.law.is_some() { TestKind::Law } else { TestKind::Prop };
    let law_status = p.law.as_ref().map(|_| crate::ast::LawStatus::Tested);
    let effect_law = p.law.as_ref().is_some_and(|l| l.is_effect);
    let mut outcome = TestOutcome { kind, name: p.name.clone(), passed: true, source: p.source, span: p.span, samples_run: 0, error: None, counterexample: None, law: p.law.clone(), law_status };
    let inhabit = Inhabit::new(prog);
    let mut accepted = 0u32;
    let max_attempts = samples.saturating_mul(20).max(samples);
    let mut attempts_total = 0u32;
    while accepted < samples && attempts_total < max_attempts {
        let size = ((attempts_total as u64 * 31) / samples as u64).min(MAX_SIZE.into()) as u32;
        attempts_total += 1;
        let mut gen = Gen { m, rng: &mut rng, depth: 0, input: &IrType::Unit, tries: 0, inhabit: &inhabit, prop: p, trap: None };
        let inputs = p.params.iter().map(|t| {
            (gen.input, gen.tries) = (t, 0);
            gen.gen(t, size)
        });
        let args: Result<Vec<Value<'p>>, String> = inputs.collect();
        let args = match args {
            Ok(a) => a,
            Err(msg) => {
                outcome.passed = false;
                outcome.error = Some(gen.trap.take().unwrap_or(EvalError { category: TrapCategory::Internal, code: "E_PROP_GEN".into(), message: msg, source: Some(p.source), span: Some(p.span), is_unhandled_throw: false }));
                return outcome;
            }
        };
        let first = check_once(m, p.func, args.clone(), effect_law);
        if matches!(first, PropRun::Rejected) {
            continue;
        }
        accepted += 1;
        outcome.samples_run = accepted;
        if matches!(first, PropRun::Pass) {
            continue;
        }
        // Shrink greedily: accept the first simpler input that still fails.
        let raw: Vec<String> = args.iter().zip(&p.params).map(|(v, t)| show_input(prog, v, t)).collect();
        let mut cur = args;
        let mut failure = first;
        let mut steps = 0u32;
        let mut attempts = 0u32;
        'outer: loop {
            for j in 0..cur.len() {
                for cand in shrink_value(m, &inhabit, p, &cur[j], &p.params[j]) {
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
        let replay = replay_command(opts, &p.name, in_source);
        outcome.passed = false;
        outcome.error = match failure {
            PropRun::Trap(e) => Some(e),
            _ => None,
        };
        outcome.counterexample = Some(Counterexample {
            seed: opts.seed,
            passed_samples: accepted - 1,
            params: p.param_names.clone(),
            raw_counterexample: raw,
            shrunk_counterexample: cur.iter().zip(&p.params).map(|(v, t)| show_input(prog, v, t)).collect(),
            shrink_steps: steps,
            failure: failure_text,
            replay_cmd: replay,
        });
        return outcome;
    }
    if accepted == 0 {
        outcome.passed = false;
        outcome.error = Some(EvalError {
            category: TrapCategory::Internal,
            code: VACUOUS.into(),
            message: format!("all {} attempts were rejected (by the `requires` guard, or because the handler never ran the law body), so the law was never exercised (vacuous)", attempts_total),
            source: Some(p.source),
            span: Some(p.span),
            is_unhandled_throw: false,
        });
    }
    outcome
}

/// The code of a property that accepted no sample.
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
            "the two sides are observably different: left ((handler result, stdout, stderr), entered the body, finished it, final state) = {}, right = {}; left transcript (Call, Reply) = {}, right transcript = {}",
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

/// The size of the largest inputs: samples start at 0 and grow to it.
const MAX_SIZE: u32 = 30;

const STRING_ALPHABET: &[char] = &[
    'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z', 'A', 'B', 'Z', '0', '1', '2', '9', ' ', '_', '-', '.', ',', '!', '/', '"', '\\',
];
const STRING_EXOTIC: &[char] = &['é', 'λ', 'ß', '中', '🙂', '\n', '\t'];

/// How many times one input may break an invariant before the property gives
/// up. All the values the input holds count together, so this bounds the work
/// for one input whatever its type: between two broken clauses, the fields of
/// one value at most are generated again. No smaller input is taken when they
/// run out: it could lack the very value that can't be made (an empty array of
/// them, a `None`), and the property would pass without having seen one.
const GEN_TRIES: u32 = 1000;

/// The fields of a value that hold invariants of their own are kept for as
/// many tries as they took to make, and this many more.
const KEEP_TRIES: u32 = 5;

/// The clauses that a value made with constructor `tag` of `ty` keeps, each
/// with the fields it takes.
fn clauses<'p>(p: &'p PropDef, ty: &IrType, tag: usize) -> &'p [(FnId, Vec<usize>)] {
    p.invariants.iter().find(|i| i.tag as usize == tag && i.ty == *ty).map_or(&[], |i| &i.clauses)
}

/// The fields that the first of `clauses` that `fields` break takes. One
/// that traps is broken: no program can make the value.
fn broken<'p, 'c>(m: &mut Machine<'p, '_>, clauses: &'c [(FnId, Vec<usize>)], fields: &[Value<'p>]) -> Option<&'c [usize]> {
    let mut holds = |(f, takes): &&(FnId, Vec<usize>)| matches!(m.call(*f, takes.iter().map(|&i| fields[i].clone()).collect()), Ok(Value::Bool(true)));
    clauses.iter().find(|c| !holds(c)).map(|(_, takes)| &takes[..])
}

struct Gen<'p, 'r, 'h> {
    m: &'r mut Machine<'p, 'h>,
    rng: &'r mut SplitMix64,
    depth: u32,
    /// The type of the input being generated.
    input: &'p IrType,
    /// How many clauses the input has broken so far.
    tries: u32,
    inhabit: &'r Inhabit<'p>,
    /// The property, which knows the `from_array` that builds each
    /// collection type and the invariants of the types generated.
    prop: &'p PropDef,
    /// What a collection's `from_array` trapped with (a user's `Ord`).
    trap: Option<EvalError>,
}

/// Whether `found` holds for `t` or for a type that a value of `t` can hold,
/// directly or through other ADTs' constructor fields.
fn holds_type(prog: &Program, t: &IrType, mut found: impl FnMut(&IrType) -> bool) -> bool {
    let mut seen: HashSet<TypeIdx> = HashSet::new();
    let mut stack: Vec<&IrType> = vec![t];
    while let Some(t) = stack.pop() {
        if found(t) {
            return true;
        }
        match t {
            IrType::Adt(i, args) => {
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

/// Whether values of `t` can contain a value of the ADT `idx` (mutual
/// recursion).
fn type_reaches(prog: &Program, t: &IrType, idx: TypeIdx) -> bool {
    holds_type(prog, t, |t| matches!(t, IrType::Adt(i, _) if *i == idx))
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

    /// Analyse every ADT instance reachable from `t` (no-op when known),
    /// nearest first, so that an instance chain that grows without end
    /// (`Nest[Array[a]]`) does not use up the cap before the fixed types
    /// beside it.
    fn ensure(&self, t: &IrType) {
        let mut fresh = Vec::new();
        {
            let ranks = self.ranks.borrow();
            let mut queue = VecDeque::from([t.clone()]);
            let mut seen: HashSet<String> = HashSet::new();
            while let Some(t) = queue.pop_front() {
                match &t {
                    IrType::Adt(idx, args) => {
                        let key = inst_key(*idx, args);
                        if ranks.contains_key(&key) || !seen.insert(key) || ranks.len() + fresh.len() >= INHABIT_CAP {
                            continue;
                        }
                        if let Some(td) = self.prog.types.get(idx.index()) {
                            for c in &td.ctors {
                                for f in &c.fields {
                                    queue.push_back(f.subst(args));
                                }
                            }
                            fresh.push(t.clone());
                        }
                    }
                    IrType::Array(e) => queue.push_back((**e).clone()),
                    IrType::Tuple(ts) => queue.extend(ts.iter().cloned()),
                    IrType::Record(fs) => queue.extend(fs.iter().map(|(_, t)| t.clone())),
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
        IrType::Int
        | IrType::Float
        | IrType::Bool
        | IrType::Unit
        | IrType::String
        | IrType::I8
        | IrType::I16
        | IrType::I32
        | IrType::U8
        | IrType::U16
        | IrType::U32
        | IrType::U64
        | IrType::F32
        | IrType::Char
        | IrType::Bytes
        | IrType::Array(_) => Some(0),
        IrType::Tuple(ts) => ts.iter().try_fold(0u32, |a, t| type_rank(ranks, t).map(|b| a.max(b))),
        IrType::Record(fs) => fs.iter().try_fold(0u32, |a, (_, t)| type_rank(ranks, t).map(|b| a.max(b))),
        IrType::Adt(idx, args) => ranks.get(&inst_key(*idx, args)).and_then(|e| e.1.iter().flatten().min().copied()),
        _ => None,
    }
}

impl<'p> Gen<'p, '_, '_> {
    /// Whether a value of `t` can contain one whose type has an invariant.
    fn checked(&self, t: &IrType) -> bool {
        let has = |t: &IrType| self.prop.invariants.iter().any(|c| matches!((&c.ty, t), (IrType::Adt(i, _), IrType::Adt(j, _)) if i == j));
        !self.prop.invariants.is_empty() && holds_type(self.m.prog, t, has)
    }

    fn gen(&mut self, ty: &IrType, size: u32) -> Result<Value<'p>, String> {
        let prog = self.m.prog;
        if self.depth > GEN_MAX_DEPTH {
            return Err(format!("`prop` gave up generating a value of `{}`: values nest more than {} levels deep.", type_name(prog, ty), GEN_MAX_DEPTH));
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
            t if int_bounds(t).is_some() => {
                let (lo, hi) = int_bounds(t).unwrap_or_default();
                let mut specials: Vec<i64> = [0, 1, -1, 2, lo, hi].into_iter().filter(|v| (lo..=hi).contains(v)).collect();
                specials.sort_unstable();
                specials.dedup();
                Value::Int(match self.rng.below(10) {
                    0 => specials[self.rng.below(specials.len() as u64) as usize],
                    1 => self.rng.range_i64(lo.max(-1_000_000), hi.min(1_000_000)),
                    _ => self.rng.range_i64((-s).max(lo), s.min(hi)),
                })
            }
            IrType::U64 => Value::U64(match self.rng.below(10) {
                0 => [0, 1, 2, u64::MAX][self.rng.below(4) as usize],
                1 => self.rng.below(1_000_001),
                _ => self.rng.below(size as u64 + 1),
            }),
            IrType::F32 => Value::F32(match self.rng.below(10) {
                0 => [0.0f32, 1.0, -1.0, 0.5, -0.5][self.rng.below(5) as usize],
                1 => ((self.rng.next_f64() * 2.0 - 1.0) * 1e6) as f32,
                _ => ((self.rng.next_f64() * 2.0 - 1.0) * (s.max(1) as f64)) as f32,
            }),
            IrType::Char => {
                let ch = if self.rng.below(16) == 0 {
                    STRING_EXOTIC[self.rng.below(STRING_EXOTIC.len() as u64) as usize]
                } else {
                    STRING_ALPHABET[self.rng.below(STRING_ALPHABET.len() as u64) as usize]
                };
                Value::Int(ch as u32 as i64)
            }
            IrType::Bytes => {
                let len = self.rng.below(size.min(32) as u64 + 1);
                let mut out = Vec::with_capacity(len as usize);
                for _ in 0..len {
                    out.push(self.rng.below(256) as u8);
                }
                Value::Bytes(Rc::from(out))
            }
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
                    xs.push((program_label(prog, n), v));
                }
                Value::Record(Rc::from(xs))
            }
            IrType::Array(t) => {
                let len = if self.depth > 6 || !self.inhabit.finite(t) { 0 } else { self.rng.below(size.min(32) as u64 + 1) };
                self.depth += 1;
                let before = self.tries;
                let mut xs = Vec::with_capacity(len as usize);
                for _ in 0..len {
                    // Once they took more than half as many tries as are left
                    // for the rest of the input, there are enough of them.
                    if self.tries - before > (GEN_TRIES - self.tries) / 2 {
                        break;
                    }
                    xs.push(self.gen(t, size)?);
                }
                self.depth -= 1;
                Value::Array(Rc::new(xs))
            }
            IrType::Adt(idx, args) if collection_kind(*idx).is_some() => self.gen_collection(ty, *idx, args, size)?,
            IrType::Adt(idx, args) => self.gen_adt(*idx, args, size)?,
            other => return Err(format!("`prop` cannot generate values of type `{}`; take data parameters and build functions inside the property.", type_name(prog, other))),
        })
    }

    /// A `std` collection: exactly what its `from_array` returns for a
    /// generated array of entries.
    fn gen_collection(&mut self, ty: &IrType, idx: TypeIdx, args: &[IrType], size: u32) -> Result<Value<'p>, String> {
        let prog = self.m.prog;
        let (Some(&(_, ctor)), Some(entries)) = (self.prop.collections.iter().find(|(t, _)| t == ty), prog.types[idx.index()].ctors.first().and_then(|c| c.fields.first())) else {
            return Err(format!("`prop` has no constructor for `{}`.", type_name(prog, ty)));
        };
        let es = self.gen(&entries.subst(args), size)?;
        self.m.call(ctor, vec![es]).map_err(|e| {
            let msg = e.message.clone();
            self.trap = Some(e);
            msg
        })
    }

    fn gen_adt(&mut self, idx: TypeIdx, args: &[IrType], size: u32) -> Result<Value<'p>, String> {
        let prog = self.m.prog;
        let td = prog.types.get(idx.index()).ok_or("unknown type")?;
        if td.ctors.is_empty() {
            return Err(format!("`prop` cannot generate a value of `{}`: it has no constructors.", td.name));
        }
        let ranks = self.inhabit.ctor_ranks(idx, args);
        let Some(min_rank) = ranks.iter().flatten().min().copied() else {
            return Err(format!("`prop` cannot generate a finite value of `{}`: every constructor needs another value of a type with no finite values.", type_name(prog, &IrType::Adt(idx, args.to_vec()))));
        };
        let rec: Vec<usize> = td.ctors.iter().map(|c| c.fields.iter().filter(|f| type_reaches(prog, &f.subst(args), idx)).count()).collect();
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
        let field = |s: &mut Self, i: usize, size: u32| {
            let ft = ctor.fields[i].subst(args);
            let fsize = if type_reaches(prog, &ft, idx) { size.saturating_sub(1) / r } else { size };
            s.gen(&ft, fsize)
        };
        let ty = IrType::Adt(idx, args.to_vec());
        // With half of the tries used up, the fields of what is still to be
        // made start small, so that the values around it get their tries.
        let size = if self.tries > GEN_TRIES / 2 && self.checked(&ty) { 0 } else { size };
        let before = self.tries;
        let mut fields = Vec::with_capacity(ctor.fields.len());
        for i in 0..ctor.fields.len() {
            fields.push(field(self, i, size)?);
        }
        // A broken clause has only the fields it takes generated again, and
        // first those that hold no invariant, with the others as they are:
        // the others took tries of their own, which would multiply with each
        // level of nesting if every try of this value made them again. They
        // are kept for as many tries as they took (and a few more, but no more
        // than a quarter of those that are left), so the levels add up: a
        // count has the time to match an array that was hard to make, and an
        // empty array that no index fits is soon dropped.
        // Then all of the fields are generated again, at half the size, since
        // small values keep more clauses, and once that is 1, at sizes that
        // grow, for the clauses that small values can't keep.
        let clauses = clauses(self.prop, &ty, choice);
        let (mut size, mut largest) = (size, size);
        let (mut cost, mut tries) = (self.tries - before, 0);
        while let Some(takes) = broken(self.m, clauses, &fields) {
            if self.tries == GEN_TRIES || takes.is_empty() {
                let (input, shown) = (type_name(prog, self.input), type_name(prog, &ty));
                let broke = if takes.is_empty() { format!("the `invariant` of `{shown}` never holds") } else { format!("after {GEN_TRIES} tries, the `invariant` of `{shown}` is still broken") };
                return Err(format!("`prop` gave up generating a value of `{input}`: {broke}. Take fields that keep it as inputs, and make the `{shown}` inside the property."));
            }
            self.tries += 1;
            tries += 1;
            let mut again: Vec<usize> = takes.iter().copied().filter(|&i| !self.checked(&ctor.fields[i].subst(args))).collect();
            let mut at = if self.rng.below(2) == 0 { size } else { MAX_SIZE };
            let all = again.is_empty() || tries >= cost.min((GEN_TRIES - self.tries) / 4) + KEEP_TRIES;
            if all {
                if size > 1 {
                    size /= 2;
                } else {
                    largest = (2 * largest + 1).min(MAX_SIZE);
                    size = largest;
                }
                (again, at) = (takes.to_vec(), size);
            }
            let before = self.tries;
            for i in again {
                fields[i] = match field(self, i, at)? {
                    // Clauses mostly ask for counts, so few stay negative.
                    Value::Int(n) if ctor.fields[i].subst(args) == IrType::Int && self.rng.below(4) != 0 => Value::Int(n.abs()),
                    v => v,
                };
            }
            if all {
                (cost, tries) = (self.tries - before, 0);
            }
        }
        self.depth -= 1;
        Ok(Value::Ctor(idx, choice as u32, Rc::from(fields)))
    }
}

// ---- shrinking ------------------------------------------------------------

/// The range of a fixed-width integer type whose values are `Value::Int`
/// (`U64` values are `Value::U64`; `Int` is the whole `i64` range).
fn int_bounds(t: &IrType) -> Option<(i64, i64)> {
    Some(match t {
        IrType::I8 => (i8::MIN.into(), i8::MAX.into()),
        IrType::I16 => (i16::MIN.into(), i16::MAX.into()),
        IrType::I32 => (i32::MIN.into(), i32::MAX.into()),
        IrType::U8 => (0, u8::MAX.into()),
        IrType::U16 => (0, u16::MAX.into()),
        IrType::U32 => (0, u32::MAX.into()),
        _ => return None,
    })
}

/// Integers in `lo..=hi` simpler than `n`: 0, then `-n`, then `n` moved
/// half, a quarter, ... of the way to 0.
fn shrink_int(n: i128, lo: i128, hi: i128) -> Vec<i128> {
    if n == 0 {
        return vec![];
    }
    let mut out = vec![0];
    if n < 0 {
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
    out.retain(|c| (lo..=hi).contains(c));
    out
}

/// A property input as the counterexample shows it: a `Char` (a code point
/// at run time) as a character.
fn show_input(prog: &Program, v: &Value, ty: &IrType) -> String {
    match (v, ty) {
        (Value::Int(n), IrType::Char) => u32::try_from(*n).ok().and_then(char::from_u32).map(|c| format!("{:?}", c)).unwrap_or_else(|| show(prog, v)),
        _ => show(prog, v),
    }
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

fn shrink_seq<'p>(xs: &[Value<'p>], shrink_elem: &mut dyn FnMut(&Value<'p>) -> Vec<Value<'p>>) -> Vec<Vec<Value<'p>>> {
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
/// one): a minimum-rank constructor at every ADT, so it always terminates;
/// `None` when the type has no finite value, or that one breaks an invariant.
fn minimal<'p>(m: &mut Machine<'p, '_>, inh: &Inhabit<'p>, p: &PropDef, t: &IrType) -> Option<Value<'p>> {
    let prog = inh.prog;
    Some(match t {
        IrType::Int => Value::Int(0),
        IrType::Float => Value::Float(0.0),
        IrType::Bool => Value::Bool(false),
        IrType::String => Value::Str(Rc::from("")),
        IrType::Unit => Value::Unit,
        t if int_bounds(t).is_some() => Value::Int(0),
        IrType::U64 => Value::U64(0),
        IrType::F32 => Value::F32(0.0),
        IrType::Char => Value::Int('a' as i64),
        IrType::Bytes => Value::Bytes(Rc::from(Vec::new())),
        IrType::Tuple(ts) => Value::Tuple(Rc::from(ts.iter().map(|t| minimal(m, inh, p, t)).collect::<Option<Vec<_>>>()?)),
        IrType::Record(fs) => {
            let vals = fs.iter().map(|(n, t)| Some((program_label(prog, n), minimal(m, inh, p, t)?))).collect::<Option<Vec<_>>>()?;
            Value::Record(Rc::from(vals))
        }
        IrType::Array(_) => Value::Array(Rc::new(Vec::new())),
        IrType::Adt(idx, args) => {
            let td = prog.types.get(idx.index())?;
            let ranks = inh.ctor_ranks(*idx, args);
            let i = (0..td.ctors.len())
                .filter_map(|j| ranks.get(j).copied().flatten().map(|r| ((r, td.ctors[j].fields.len(), j), j)))
                .min_by_key(|(k, _)| *k)?
                .1;
            let fields = minimal_fields(m, inh, p, t, args, &td.ctors[i].fields, i)?;
            Value::Ctor(*idx, i as u32, Rc::from(fields))
        }
        _ => return None,
    })
}

/// The smallest values of the fields `fields` of constructor `tag` of `ty`,
/// a data type at `args`, when they keep its invariants.
fn minimal_fields<'p>(m: &mut Machine<'p, '_>, inh: &Inhabit<'p>, p: &PropDef, ty: &IrType, args: &[IrType], fields: &[IrType], tag: usize) -> Option<Vec<Value<'p>>> {
    let vals = fields.iter().map(|f| minimal(m, inh, p, &f.subst(args))).collect::<Option<Vec<_>>>()?;
    broken(m, clauses(p, ty, tag), &vals).is_none().then_some(vals)
}

/// Strictly simpler candidates for `v`, most aggressive first, that keep the
/// invariants of their types.
fn shrink_value<'p>(m: &mut Machine<'p, '_>, inh: &Inhabit<'p>, p: &PropDef, v: &Value<'p>, ty: &IrType) -> Vec<Value<'p>> {
    let prog = inh.prog;
    match (v, ty) {
        (Value::Int(n), IrType::Char) => {
            if *n != 'a' as i64 {
                vec![Value::Int('a' as i64)]
            } else {
                vec![]
            }
        }
        (Value::Int(n), t) => {
            let (lo, hi) = int_bounds(t).unwrap_or((i64::MIN, i64::MAX));
            shrink_int((*n).into(), lo.into(), hi.into()).into_iter().map(|c| Value::Int(c as i64)).collect()
        }
        (Value::U64(n), _) => shrink_int((*n).into(), 0, u64::MAX.into()).into_iter().map(|c| Value::U64(c as u64)).collect(),
        (Value::Float(x), _) => shrink_float(*x).into_iter().map(Value::Float).collect(),
        (Value::F32(x), _) => {
            let mut out = Vec::new();
            for c in shrink_float(*x as f64) {
                let f = c as f32;
                if f.to_bits() != x.to_bits() && !out.iter().any(|u: &f32| u.to_bits() == f.to_bits()) {
                    out.push(f);
                }
            }
            out.into_iter().map(Value::F32).collect()
        }
        (Value::Bytes(bs), _) => {
            let n = bs.len();
            let mut out: Vec<Vec<u8>> = Vec::new();
            if n > 0 {
                out.push(Vec::new());
            }
            if n > 1 {
                out.push(bs[..n / 2].to_vec());
                out.push(bs[n / 2..].to_vec());
                for i in 0..n.min(32) {
                    let mut v = bs.to_vec();
                    v.remove(i);
                    out.push(v);
                }
            }
            for i in 0..n.min(32) {
                if bs[i] != 0 {
                    let mut v = bs.to_vec();
                    v[i] = 0;
                    out.push(v);
                }
            }
            out.into_iter().map(|b| Value::Bytes(Rc::from(b))).collect()
        }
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
                for c in shrink_value(m, inh, p, &xs[i], t) {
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
                for c in shrink_value(m, inh, p, &fs[i].1, t) {
                    let mut v = fs.to_vec();
                    v[i].1 = c;
                    out.push(Value::Record(Rc::from(v)));
                }
            }
            out
        }
        (Value::Array(xs), IrType::Array(t)) => {
            let t: &IrType = t;
            shrink_seq(xs, &mut |e| shrink_value(m, inh, p, e, t)).into_iter().map(|v| Value::Array(Rc::new(v))).collect()
        }
        (Value::Ctor(_, tag, fields), IrType::Adt(idx, args)) => {
            let Some(td) = prog.types.get(idx.index()) else { return vec![] };
            let mut out = Vec::new();
            // 1. A strictly smaller (lower `(rank, arity, tag)` and non-recursive)
            // constructor. Recursion is checked on substituted field types so
            // parameterized wrappers like `Result[Node, Int]` do not grow into
            // recursive towers, and lower arity beats earlier declaration order.
            let ranks = inh.ctor_ranks(*idx, args);
            let cur_key = td
                .ctors
                .get(*tag as usize)
                .and_then(|c| ranks.get(*tag as usize).copied().flatten().map(|r| (r, c.fields.len(), *tag as usize)));
            if let Some(cur_key) = cur_key {
                let mut smaller: Vec<((u32, usize, usize), usize)> = td
                    .ctors
                    .iter()
                    .enumerate()
                    .filter_map(|(i, c)| {
                        let r = ranks.get(i).copied().flatten()?;
                        let k = (r, c.fields.len(), i);
                        if k >= cur_key || c.fields.iter().any(|f| type_reaches(prog, &f.subst(args), *idx)) {
                            return None;
                        }
                        Some((k, i))
                    })
                    .collect();
                smaller.sort_by_key(|(k, _)| *k);
                for (_, i) in smaller {
                    if let Some(fs) = minimal_fields(m, inh, p, ty, args, &td.ctors[i].fields, i) {
                        out.push(Value::Ctor(*idx, i as u32, Rc::from(fs)));
                    }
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
                for c in shrink_value(m, inh, p, &fields[i], &ft) {
                    let mut v = fields.to_vec();
                    v[i] = c;
                    // A collection is rebuilt by its `from_array`.
                    match p.collections.iter().find(|(t, _)| t == ty) {
                        Some(&(_, ctor)) => out.extend(m.call(ctor, v).ok()),
                        None if broken(m, clauses(p, ty, *tag as usize), &v).is_none() => out.push(Value::Ctor(*idx, *tag, Rc::from(v))),
                        None => {}
                    }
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
            let mut label = match o.kind {
                TestKind::Test | TestKind::Prop => format!("test {:?}", o.name),
                TestKind::Law => o.name.clone(),
            };
            if self.shared_names.contains(&o.name) {
                label.push_str(&format!(" in {}", prog_sources.get(o.source as usize).map(String::as_str).unwrap_or("?")));
            }
            match o.kind {
                TestKind::Test => {}
                TestKind::Prop => label.push_str(&format!(" ({} samples)", o.samples_run)),
                TestKind::Law => label.push_str(&format!(" ({} samples, {})", o.samples_run, o.law_status.as_ref().map(|s| s.as_str()).unwrap_or("tested"))),
            }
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
                if let Some(cmd) = &cx.replay_cmd {
                    out.push_str(&format!("        replay: {}\n", cmd));
                }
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
                        .with("replay_cmd", c.replay_cmd.as_deref().map(Json::from).unwrap_or(Json::Null))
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
