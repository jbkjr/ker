//! `ker mutate`: mutation testing for Ker test suites.
//!
//! [`mutants`] parses a file and walks the AST of its functions and
//! top-level constants (never its `test` blocks or properties), proposing
//! one small semantic change per site:
//!
//! - **arithmetic**: `+`↔`-`, `*`↔`/`, `%`→`*`, compound `+=`↔`-=`, `*=`↔`/=`,
//!   and dropping a unary `-`;
//! - **comparison**: `<`↔`<=`, `>`↔`>=` (boundary) and `<`↔`>=`, `>`↔`<=`,
//!   `==`↔`!=` (negation);
//! - **logic**: `and`↔`or`, dropping `not`, `true`↔`false`;
//! - **boundary literals**: `0`↔`1`;
//! - **branch/return inversion**: `if c` → `if not (c)`, a match guard `g` →
//!   `not (g)`, `return e` → `return not (e)`.
//!
//! Each mutant is the original text with one span replaced. [`run`] first
//! runs the unmutated suite on both the target and a scratch copy (both must
//! pass), then for each mutant writes the mutated file into a scratch
//! directory, type-checks it (a mutant that no longer checks is *unviable*
//! and not counted), and runs `ker test` on it with a timeout. A failing
//! suite or a timeout kills the mutant; a passing suite lets it survive. The
//! kill rate is killed / (killed + survived), and the report lists every
//! survivor: each one is a behaviour change no test noticed. If mutants were
//! generated but none were viable, `run` fails with `E_MUTATE_ALL_UNVIABLE`.

use std::fmt::Write as _;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::ast::{AssignOp, BinOp, Block, ExprKind, ItemKind, Stmt, UnOp};
use crate::json::Json;
use crate::lexer::{lex, Kw, Tok, Token};
use crate::span::{SourceId, Span};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum MutationKind {
    Arithmetic,
    Comparison,
    Logic,
    Boundary,
    Branch,
}

impl MutationKind {
    pub fn as_str(self) -> &'static str {
        match self {
            MutationKind::Arithmetic => "arithmetic",
            MutationKind::Comparison => "comparison",
            MutationKind::Logic => "logic",
            MutationKind::Boundary => "boundary",
            MutationKind::Branch => "branch",
        }
    }
}

/// One proposed change: replace `span` (whose text is `original`) with
/// `replacement`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mutant {
    pub id: usize,
    pub kind: MutationKind,
    pub span: Span,
    pub original: String,
    pub replacement: String,
    pub line: usize,
    pub col: usize,
    /// The enclosing top-level function or constant.
    pub item: String,
}

impl Mutant {
    pub fn describe(&self) -> String {
        let shown = |s: &str| if s.is_empty() { "(nothing)".to_string() } else { format!("`{}`", one_line(s)) };
        format!("[{}] {} -> {} in {}", self.kind.as_str(), shown(&self.original), shown(&self.replacement), self.item)
    }
}

fn one_line(s: &str) -> String {
    let flat: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() > 60 {
        format!("{}…", flat.chars().take(60).collect::<String>())
    } else {
        flat
    }
}

/// The source with one mutant applied.
pub fn apply(src: &str, m: &Mutant) -> String {
    format!("{}{}{}", &src[..m.span.start], m.replacement, &src[m.span.end..])
}

struct Collector<'a> {
    src: &'a str,
    tokens: &'a [Token],
    item: String,
    out: Vec<Mutant>,
}

fn line_col(src: &str, at: usize) -> (usize, usize) {
    let before = &src[..at];
    let line = before.matches('\n').count() + 1;
    let col = before.rsplit('\n').next().map(|l| l.chars().count()).unwrap_or(0) + 1;
    (line, col)
}

impl Collector<'_> {
    fn push(&mut self, kind: MutationKind, span: Span, replacement: impl Into<String>) {
        let (line, col) = line_col(self.src, span.start);
        self.out.push(Mutant { id: 0, kind, span, original: self.src[span.start..span.end].to_string(), replacement: replacement.into(), line, col, item: self.item.clone() });
    }

    /// The first token inside `[lo, hi)` that satisfies `want`.
    fn token_in(&self, lo: usize, hi: usize, want: impl Fn(&Tok) -> bool) -> Option<Span> {
        let first = self.tokens.partition_point(|t| t.span.start < lo);
        self.tokens[first..].iter().take_while(|t| t.span.end <= hi).find(|t| want(&t.tok)).map(|t| t.span)
    }

    fn invert(&mut self, span: Span) {
        let text = &self.src[span.start..span.end];
        self.push(MutationKind::Branch, span, format!("not ({text})"));
    }

    fn binary(&mut self, op: BinOp, lo: usize, hi: usize) {
        let (tok, swaps): (Tok, &[(MutationKind, &str)]) = match op {
            BinOp::Add => (Tok::Plus, &[(MutationKind::Arithmetic, "-")]),
            BinOp::Sub => (Tok::Minus, &[(MutationKind::Arithmetic, "+")]),
            BinOp::Mul => (Tok::Star, &[(MutationKind::Arithmetic, "/")]),
            BinOp::Div => (Tok::Slash, &[(MutationKind::Arithmetic, "*")]),
            BinOp::Mod => (Tok::Percent, &[(MutationKind::Arithmetic, "*")]),
            BinOp::Lt => (Tok::Lt, &[(MutationKind::Comparison, "<="), (MutationKind::Comparison, ">=")]),
            BinOp::Le => (Tok::Le, &[(MutationKind::Comparison, "<"), (MutationKind::Comparison, ">")]),
            BinOp::Gt => (Tok::Gt, &[(MutationKind::Comparison, ">="), (MutationKind::Comparison, "<=")]),
            BinOp::Ge => (Tok::Ge, &[(MutationKind::Comparison, ">"), (MutationKind::Comparison, "<")]),
            BinOp::Eq => (Tok::EqEq, &[(MutationKind::Comparison, "!=")]),
            BinOp::Ne => (Tok::Ne, &[(MutationKind::Comparison, "==")]),
            BinOp::And => (Tok::Kw(Kw::And), &[(MutationKind::Logic, "or")]),
            BinOp::Or => (Tok::Kw(Kw::Or), &[(MutationKind::Logic, "and")]),
            BinOp::Pipe | BinOp::Concat | BinOp::MatMul => return,
        };
        if let Some(span) = self.token_in(lo, hi, |t| *t == tok) {
            for (kind, to) in swaps {
                self.push(*kind, span, *to);
            }
        }
    }

    /// Compound assignments directly in `b` (nested blocks are reached
    /// through their expressions).
    fn assignments(&mut self, b: &Block) {
        for s in &b.stmts {
            if let Stmt::Assign { op: Some(op), value, span, .. } = s {
                let (tok, to) = match op {
                    AssignOp::Add => (Tok::PlusEq, "-="),
                    AssignOp::Sub => (Tok::MinusEq, "+="),
                    AssignOp::Mul => (Tok::StarEq, "/="),
                    AssignOp::Div => (Tok::SlashEq, "*="),
                };
                if let Some(at) = self.token_in(span.start, value.span.start, |t| *t == tok) {
                    self.push(MutationKind::Arithmetic, at, to);
                }
            }
        }
    }

    fn block(&mut self, b: &Block) {
        self.assignments(b);
        crate::totality::visit_block(b, &mut |e| self.expr(e.span, &e.kind));
    }

    fn expr(&mut self, span: Span, kind: &ExprKind) {
        match kind {
            ExprKind::Binary(op, l, r) => self.binary(*op, l.span.end, r.span.start),
            ExprKind::Unary(UnOp::Not, x) => {
                if let Some(at) = self.token_in(span.start, x.span.start, |t| *t == Tok::Kw(Kw::Not)) {
                    self.push(MutationKind::Logic, Span { start: at.start, end: x.span.start }, "");
                }
            }
            ExprKind::Unary(UnOp::Neg, x) => {
                if let Some(at) = self.token_in(span.start, x.span.start, |t| *t == Tok::Minus) {
                    self.push(MutationKind::Arithmetic, Span { start: at.start, end: x.span.start }, "");
                }
            }
            ExprKind::Int(n @ (0 | 1)) => {
                if self.src[span.start..span.end].trim() == n.to_string() {
                    self.push(MutationKind::Boundary, span, if *n == 0 { "1" } else { "0" });
                }
            }
            ExprKind::Bool(b) => self.push(MutationKind::Logic, span, if *b { "false" } else { "true" }),
            ExprKind::If(c, ..) => self.invert(c.span),
            ExprKind::Match(_, arms) => {
                for g in arms.iter().filter_map(|a| a.guard.as_ref()) {
                    self.invert(g.span);
                }
            }
            ExprKind::Return(Some(x)) => self.invert(x.span),
            ExprKind::Block(b) | ExprKind::Lambda(_, b) | ExprKind::For { body: b, .. } | ExprKind::While { body: b, .. } => self.assignments(b),
            _ => {}
        }
    }
}

/// Every mutant of `src`, in source order. Fails if `src` does not parse.
pub fn mutants(src: &str) -> Result<Vec<Mutant>, String> {
    let mut next_id = 0;
    let parsed = crate::parser::parse_module(src, SourceId(0), &mut next_id);
    if let Some(d) = parsed.diagnostics.first() {
        return Err(format!("the file does not parse: {}", d.message));
    }
    let lexed = lex(src, SourceId(0));
    let mut c = Collector { src, tokens: &lexed.tokens, item: String::new(), out: Vec::new() };
    for item in &parsed.module.items {
        match &item.kind {
            ItemKind::Fn(f) => {
                c.item = format!("fn {}", f.name);
                c.block(&f.body);
            }
            ItemKind::Impl(i) => {
                for f in &i.methods {
                    c.item = format!("fn {}", f.name);
                    c.block(&f.body);
                }
            }
            ItemKind::Let(l) => {
                c.item = format!("let {}", l.name);
                let b = Block { stmts: vec![], tail: Some(Box::new(l.value.clone())), span: l.value.span };
                c.block(&b);
            }
            _ => {}
        }
    }
    let mut out = c.out;
    out.sort_by_key(|m| (m.span.start, m.span.end, m.replacement.clone()));
    out.dedup_by(|a, b| a.span == b.span && a.replacement == b.replacement);
    for (i, m) in out.iter_mut().enumerate() {
        m.id = i + 1;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Running
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct MutateOptions {
    /// The `ker` executable that runs each suite.
    pub ker: PathBuf,
    /// Per-mutant limit; `None` derives one from the baseline run
    /// (10x, at least 5 s).
    pub timeout: Option<Duration>,
    pub jobs: usize,
    /// Passed to `ker test` (`--seed`, `--samples`), so every run draws
    /// the same property inputs.
    pub seed: u64,
    pub samples: Option<u32>,
    /// Scratch space for mutated copies (default: the system temp dir).
    pub scratch: Option<PathBuf>,
}

impl MutateOptions {
    pub fn new(ker: impl Into<PathBuf>) -> MutateOptions {
        let jobs = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2).min(8);
        MutateOptions { ker: ker.into(), timeout: None, jobs, seed: 0, samples: None, scratch: None }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// The suite failed (exit code shown).
    Killed(i32),
    /// The suite ran past the limit and was stopped: counted as killed.
    TimedOut,
    Survived,
    /// The mutated program no longer type-checks: not counted.
    Unviable(String),
}

#[derive(Clone, Debug)]
pub struct MutantResult {
    pub mutant: Mutant,
    pub outcome: Outcome,
}

#[derive(Clone, Debug)]
pub struct MutationReport {
    pub file: PathBuf,
    pub results: Vec<MutantResult>,
    pub baseline: Duration,
    pub timeout: Duration,
}

impl MutationReport {
    fn count(&self, f: impl Fn(&Outcome) -> bool) -> usize {
        self.results.iter().filter(|r| f(&r.outcome)).count()
    }

    pub fn killed(&self) -> usize {
        self.count(|o| matches!(o, Outcome::Killed(_) | Outcome::TimedOut))
    }

    pub fn timed_out(&self) -> usize {
        self.count(|o| matches!(o, Outcome::TimedOut))
    }

    pub fn unviable(&self) -> usize {
        self.count(|o| matches!(o, Outcome::Unviable(_)))
    }

    pub fn survivors(&self) -> Vec<&Mutant> {
        self.results.iter().filter(|r| r.outcome == Outcome::Survived).map(|r| &r.mutant).collect()
    }

    /// killed / (killed + survived); 1.0 when no mutants were proposed, 0.0
    /// when mutants were proposed but none were viable.
    pub fn kill_rate(&self) -> f64 {
        let k = self.killed();
        let viable = k + self.survivors().len();
        if viable == 0 {
            if self.results.is_empty() { 1.0 } else { 0.0 }
        } else {
            k as f64 / viable as f64
        }
    }

    pub fn render(&self) -> String {
        let name = self.file.display();
        let mut s = String::new();
        let _ = writeln!(s, "mutate: {name}: {} mutants: {} killed ({} by timeout), {} survived, {} unviable", self.results.len(), self.killed(), self.timed_out(), self.survivors().len(), self.unviable());
        let _ = writeln!(s, "kill rate: {:.1}% ({}/{})", self.kill_rate() * 100.0, self.killed(), self.killed() + self.survivors().len());
        let survivors = self.survivors();
        if !survivors.is_empty() {
            let _ = writeln!(s, "survivors (behaviour changes no test noticed):");
            for m in survivors {
                let _ = writeln!(s, "  {name}:{}:{}: {}", m.line, m.col, m.describe());
            }
        }
        s
    }

    pub fn to_json(&self) -> Json {
        let results = self
            .results
            .iter()
            .map(|r| {
                let (outcome, detail) = match &r.outcome {
                    Outcome::Killed(code) => ("killed", Json::Int(*code as i64)),
                    Outcome::TimedOut => ("timeout", Json::Null),
                    Outcome::Survived => ("survived", Json::Null),
                    Outcome::Unviable(why) => ("unviable", Json::Str(why.clone())),
                };
                let m = &r.mutant;
                Json::obj().with("id", m.id).with("kind", m.kind.as_str()).with("line", m.line).with("col", m.col).with("item", m.item.as_str()).with("original", m.original.as_str()).with("replacement", m.replacement.as_str()).with("outcome", outcome).with("detail", detail)
            })
            .collect();
        Json::obj()
            .with("schema_version", 1i64)
            .with("protocol", crate::json::PROTOCOL_VERSION)
            .with("tool", "ker mutate")
            .with("tool_version", crate::pkg::TOOL_VERSION)
            .with("file", self.file.display().to_string())
            .with("mutants", self.results.len())
            .with("killed", self.killed())
            .with("timed_out", self.timed_out())
            .with("survived", self.survivors().len())
            .with("unviable", self.unviable())
            .with("kill_rate", self.kill_rate())
            .with("results", Json::Array(results))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MutateError {
    /// `E_MUTATE_IO`, `E_MUTATE_PARSE`, `E_MUTATE_BASELINE`, `E_MUTATE_SPAWN`,
    /// `E_MUTATE_ALL_UNVIABLE`.
    pub code: &'static str,
    pub message: String,
}

impl std::fmt::Display for MutateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "error[{}]: {}", self.code, self.message)
    }
}

impl std::error::Error for MutateError {}

fn err(code: &'static str, message: impl Into<String>) -> MutateError {
    MutateError { code, message: message.into() }
}

enum RunEnd {
    Exit(i32),
    TimedOut,
}

fn resolve_ker_exe(ker: &Path) -> PathBuf {
    if ker.is_absolute() || ker.components().count() <= 1 {
        ker.to_path_buf()
    } else {
        std::env::current_dir().map(|d| d.join(ker)).unwrap_or_else(|_| ker.to_path_buf())
    }
}

fn suite_cmd(opts: &MutateOptions, file: &Path) -> Command {
    let mut cmd = Command::new(resolve_ker_exe(&opts.ker));
    cmd.arg("test").arg("--seed").arg(opts.seed.to_string());
    if let Some(n) = opts.samples {
        cmd.arg("--samples").arg(n.to_string());
    }
    if file.is_dir() {
        // A package: never answer from the hermetic test cache.
        cmd.arg("--no-cache");
    }
    cmd
}

/// `ker test FILE` with a deadline. Output is discarded.
fn run_suite(opts: &MutateOptions, file: &Path, limit: Duration) -> Result<RunEnd, MutateError> {
    run_ker(suite_cmd(opts, file), file, limit)
}

/// Run `ker test --no-cache --json DIR` on a mutated package copy, classifying
/// compile/lowering/package-check failures (including in `tests/`) as `Unviable`.
fn run_package_mutant(opts: &MutateOptions, dir: &Path, limit: Duration) -> Result<Outcome, MutateError> {
    let mut cmd = suite_cmd(opts, dir);
    cmd.arg("--json");
    match run_ker_stdio(cmd, dir, limit)? {
        (RunEnd::Exit(0), _, _) => Ok(Outcome::Survived),
        (RunEnd::TimedOut, _, _) => Ok(Outcome::TimedOut),
        (RunEnd::Exit(code), stdout, _) => {
            if let Ok(doc) = crate::json::Json::parse(&stdout) {
                if let Some(phase) = doc.get("phase").and_then(crate::json::Json::as_str) {
                    if matches!(phase, "check" | "lower" | "package") {
                        let reason = doc
                            .get("diagnostics")
                            .and_then(crate::json::Json::as_array)
                            .and_then(|ds| ds.first())
                            .and_then(|d| d.get("message"))
                            .and_then(crate::json::Json::as_str)
                            .or_else(|| doc.get("error").and_then(crate::json::Json::as_str))
                            .unwrap_or("the mutated package does not check");
                        return Ok(Outcome::Unviable(reason.to_string()));
                    }
                }
            }
            Ok(Outcome::Killed(code))
        }
    }
}

#[cfg(unix)]
mod sig {
    use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};

    static STOP: AtomicI32 = AtomicI32::new(0);
    static DEPTH: AtomicUsize = AtomicUsize::new(0);

    const SIGINT: i32 = 2;
    const SIGTERM: i32 = 15;
    const SIG_DFL: usize = 0;

    extern "C" {
        fn signal(sig: i32, handler: usize) -> usize;
        fn raise(sig: i32) -> i32;
    }

    extern "C" fn on_signal(sig: i32) {
        STOP.store(sig, Ordering::SeqCst);
    }

    pub struct Guard {
        prev_int: usize,
        prev_term: usize,
        installed: bool,
    }

    impl Guard {
        pub fn install() -> Self {
            if DEPTH.fetch_add(1, Ordering::SeqCst) == 0 {
                STOP.store(0, Ordering::SeqCst);
                // SAFETY: `on_signal` only performs an atomic store (async-signal-safe).
                unsafe {
                    let prev_int = signal(SIGINT, on_signal as *const () as usize);
                    let prev_term = signal(SIGTERM, on_signal as *const () as usize);
                    Self { prev_int, prev_term, installed: true }
                }
            } else {
                Self { prev_int: SIG_DFL, prev_term: SIG_DFL, installed: false }
            }
        }
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            if self.installed {
                unsafe {
                    signal(SIGINT, self.prev_int);
                    signal(SIGTERM, self.prev_term);
                }
            }
            DEPTH.fetch_sub(1, Ordering::SeqCst);
        }
    }

    pub fn stopped() -> Option<i32> {
        let s = STOP.load(Ordering::Relaxed);
        (s != 0).then_some(s)
    }

    pub fn reraise(sig: i32) -> ! {
        unsafe {
            signal(sig, SIG_DFL);
            raise(sig);
        }
        std::process::exit(128 + sig);
    }
}

#[cfg(not(unix))]
mod sig {
    pub struct Guard;
    impl Guard {
        pub fn install() -> Self {
            Self
        }
    }
    pub fn stopped() -> Option<i32> {
        None
    }
    pub fn reraise(_sig: i32) -> ! {
        std::process::exit(130);
    }
}

fn kill_child_tree(child: &mut std::process::Child) {
    #[cfg(unix)]
    crate::host::kill_process_group(child.id());
    let _ = child.kill();
    let _ = child.wait();
}

fn prepare_ker_target(cmd: &mut Command, file: &Path) {
    if file.is_dir() {
        cmd.current_dir(file).arg(".");
    } else {
        cmd.arg(file);
    }
    crate::host::own_process_group(cmd);
}

fn run_ker(mut cmd: Command, file: &Path, limit: Duration) -> Result<RunEnd, MutateError> {
    if sig::stopped().is_some() {
        return Err(err("E_MUTATE_INTERRUPTED", "mutation testing interrupted"));
    }
    prepare_ker_target(&mut cmd, file);
    cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    let mut child = cmd.spawn().map_err(|e| err("E_MUTATE_SPAWN", format!("cannot run {}: {e}", cmd.get_program().to_string_lossy())))?;
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Ok(RunEnd::Exit(status.code().unwrap_or(-1))),
            Ok(None) if sig::stopped().is_some() => {
                kill_child_tree(&mut child);
                return Err(err("E_MUTATE_INTERRUPTED", "mutation testing interrupted"));
            }
            Ok(None) if start.elapsed() >= limit => {
                kill_child_tree(&mut child);
                return Ok(RunEnd::TimedOut);
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(5)),
            Err(e) => {
                kill_child_tree(&mut child);
                return Err(err("E_MUTATE_SPAWN", format!("waiting for ker test: {e}")));
            }
        }
    }
}

/// Run a `ker` command capturing stdout and stderr separately.
fn run_ker_stdio(mut cmd: Command, file: &Path, limit: Duration) -> Result<(RunEnd, String, String), MutateError> {
    use std::io::Read;
    if sig::stopped().is_some() {
        return Err(err("E_MUTATE_INTERRUPTED", "mutation testing interrupted"));
    }
    prepare_ker_target(&mut cmd, file);
    cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn().map_err(|e| err("E_MUTATE_SPAWN", format!("cannot run {}: {e}", cmd.get_program().to_string_lossy())))?;
    let drain = |r: Option<Box<dyn Read + Send>>| {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(mut r) = r {
                let _ = r.read_to_end(&mut buf);
            }
            String::from_utf8_lossy(&buf).into_owned()
        })
    };
    let out_t = drain(child.stdout.take().map(|x| Box::new(x) as Box<dyn Read + Send>));
    let err_t = drain(child.stderr.take().map(|x| Box::new(x) as Box<dyn Read + Send>));
    let start = Instant::now();
    let end = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Ok(RunEnd::Exit(status.code().unwrap_or(-1))),
            Ok(None) if sig::stopped().is_some() => {
                kill_child_tree(&mut child);
                break Err(err("E_MUTATE_INTERRUPTED", "mutation testing interrupted"));
            }
            Ok(None) if start.elapsed() >= limit => {
                kill_child_tree(&mut child);
                break Ok(RunEnd::TimedOut);
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(5)),
            Err(e) => {
                kill_child_tree(&mut child);
                break Err(err("E_MUTATE_SPAWN", format!("waiting for ker: {e}")));
            }
        }
    };
    let stdout = out_t.join().unwrap_or_default();
    let stderr = err_t.join().unwrap_or_default();
    Ok((end?, stdout, stderr))
}

/// Run a `ker` command for baseline validation, capturing stderr/stdout so a
/// failing baseline reports the underlying diagnostic.
fn run_ker_captured(cmd: Command, file: &Path, limit: Duration) -> Result<(RunEnd, String), MutateError> {
    let (end, stdout, stderr) = run_ker_stdio(cmd, file, limit)?;
    let detail = if !stderr.trim().is_empty() { stderr.trim().to_string() } else { stdout.trim().to_string() };
    Ok((end, detail))
}

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The `.ker` sources under a package's `src/`, or under a plain directory
/// (relative path, text), excluding hidden entries, in path order. Package tests (`tests/`) and nested dependencies or
/// examples outside `src/` are not mutated as part of the package's sources.
fn package_sources(root: &Path) -> Result<Vec<(PathBuf, String)>, MutateError> {
    fn walk(root: &Path, dir: &Path, out: &mut Vec<(PathBuf, String)>) -> Result<(), MutateError> {
        let rd = std::fs::read_dir(dir).map_err(|e| err("E_MUTATE_IO", format!("{}: {e}", dir.display())))?;
        for entry in rd.flatten() {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().into_owned();
            let Ok(ft) = entry.file_type() else { continue };
            if crate::cli::skip_source_entry(root, dir, &name, ft.is_dir()) {
                continue;
            }
            if ft.is_dir() {
                walk(root, &path, out)?;
            } else if ft.is_file() && name.ends_with(".ker") {
                let text = std::fs::read_to_string(&path).map_err(|e| err("E_MUTATE_IO", format!("{}: {e}", path.display())))?;
                out.push((path.strip_prefix(root).unwrap_or(&path).to_path_buf(), text));
            }
        }
        Ok(())
    }
    let mut out = Vec::new();
    let package = root.join("ker.toml").is_file();
    let start = if package { root.join("src") } else { root.to_path_buf() };
    if start.is_dir() {
        walk(root, &start, &mut out)?;
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}

/// Lexically normalize an absolute path (resolving `.` and `..`) when
/// `canonicalize()` cannot reach a missing target.
fn normalize_abs(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other),
        }
    }
    out
}

/// Relative path from canonical `base` to canonical `target` (matching
/// `crate::pkg::lock::relative_path`, keeping manifest path dependencies
/// relative as `manifest.rs` requires while still resolving to the exact
/// canonical dependency directory from inside scratch).
fn relative_path(base: &Path, target: &Path) -> String {
    let b: Vec<Component> = base.components().collect();
    let t: Vec<Component> = target.components().collect();
    let common = b.iter().zip(&t).take_while(|(x, y)| x == y).count();
    let mut parts: Vec<String> = Vec::new();
    for _ in common..b.len() {
        parts.push("..".into());
    }
    for c in &t[common..] {
        parts.push(c.as_os_str().to_string_lossy().to_string());
    }
    if parts.is_empty() {
        ".".into()
    } else {
        parts.join("/")
    }
}

/// Rebase a relative path from `from_canon` so it resolves to the same
/// canonical directory when interpreted relative to `to_canon`.
fn rebase_rel_path(from_canon: &Path, to_canon: &Path, rel: &str) -> String {
    let joined = from_canon.join(rel);
    let target = joined.canonicalize().unwrap_or_else(|_| normalize_abs(&joined));
    relative_path(to_canon, &target)
}

/// Copy a package (without root `target/`/`ker-target/` and hidden entries)
/// to `to`, rebasing relative `path = "..."` / `registry = "..."` entries in
/// the copied `ker.toml` (and `ker.lock` when present) so dependencies
/// resolve cleanly from inside the scratch directory.
fn copy_package(from: &Path, to: &Path) -> std::io::Result<()> {
    fn copy_tree(root: &Path, cur: &Path, dst: &Path) -> std::io::Result<()> {
        std::fs::create_dir_all(dst)?;
        for entry in std::fs::read_dir(cur)?.flatten() {
            let name = entry.file_name();
            let lossy = name.to_string_lossy();
            if lossy.starts_with('.') || (cur == root && (lossy == "target" || lossy == "ker-target")) {
                continue;
            }
            let ft = entry.file_type()?;
            if ft.is_dir() {
                copy_tree(root, &entry.path(), &dst.join(&name))?;
            } else if ft.is_file() {
                std::fs::copy(entry.path(), dst.join(&name))?;
            }
        }
        Ok(())
    }
    copy_tree(from, from, to)?;
    let from_canon = from.canonicalize()?;
    let to_canon = to.canonicalize()?;
    if let Ok(mut manifest) = crate::pkg::manifest::load_manifest(to) {
        let mut changed = false;
        for dep in manifest.dependencies.values_mut().chain(manifest.dev_dependencies.values_mut()) {
            match &mut dep.source {
                crate::pkg::manifest::DepSource::Path(p) => {
                    *p = rebase_rel_path(&from_canon, &to_canon, p);
                    changed = true;
                }
                crate::pkg::manifest::DepSource::Registry { registry, .. } if !Path::new(registry).is_absolute() => {
                    *registry = rebase_rel_path(&from_canon, &to_canon, registry);
                    changed = true;
                }
                _ => {}
            }
        }
        if changed {
            std::fs::write(to.join(crate::pkg::manifest::MANIFEST_FILE), manifest.to_toml())?;
        }
    }
    if to.join(crate::pkg::lock::LOCK_FILE).is_file() {
        if let Ok(mut lock) = crate::pkg::lock::Lockfile::load(to) {
            let mut changed = false;
            for lp in lock.packages.values_mut() {
                match &mut lp.source {
                    crate::pkg::lock::LockSource::Path(p) => {
                        *p = rebase_rel_path(&from_canon, &to_canon, p);
                        changed = true;
                    }
                    crate::pkg::lock::LockSource::Registry(p) if !Path::new(p).is_absolute() => {
                        *p = rebase_rel_path(&from_canon, &to_canon, p);
                        changed = true;
                    }
                    _ => {}
                }
            }
            if changed {
                lock.write(to).map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.message))?;
            }
        }
    }
    Ok(())
}

/// Prepare a worker scratch directory for single-file mutation testing,
/// preserving any sibling/nested `.ker` modules imported by the target file.
fn prepare_single_dir(dir: &Path, name: &str, src: &str, extras: &[(PathBuf, String)]) -> Result<PathBuf, MutateError> {
    std::fs::create_dir_all(dir).map_err(|e| err("E_MUTATE_IO", format!("{}: {e}", dir.display())))?;
    for (rel, text) in extras {
        let dst = dir.join(rel);
        if let Some(p) = dst.parent() {
            std::fs::create_dir_all(p).map_err(|e| err("E_MUTATE_IO", format!("{}: {e}", p.display())))?;
        }
        std::fs::write(&dst, text).map_err(|e| err("E_MUTATE_IO", format!("{}: {e}", dst.display())))?;
    }
    let path = dir.join(name);
    std::fs::write(&path, src).map_err(|e| err("E_MUTATE_IO", format!("{}: {e}", path.display())))?;
    Ok(path)
}

/// Fail loudly when mutants were generated but zero were viable.
fn ensure_any_viable(target: &Path, results: &[MutantResult]) -> Result<(), MutateError> {
    let viable = results.iter().filter(|r| !matches!(r.outcome, Outcome::Unviable(_))).count();
    if !results.is_empty() && viable == 0 {
        return Err(err(
            "E_MUTATE_ALL_UNVIABLE",
            format!("{}: all {} mutant(s) were unviable (0 viable mutants tested)", target.display(), results.len()),
        ));
    }
    Ok(())
}

/// Mutation-test a package directory: every `.ker` source is mutated in a
/// private copy of the package; a mutant that makes `ker check` fail is
/// unviable, otherwise `ker test --no-cache` judges it. Each mutant's
/// `item` names its file (`src/util.ker: fn clamp`).
fn run_package(root: &Path, opts: &MutateOptions) -> Result<MutationReport, MutateError> {
    let _sig = sig::Guard::install();
    let files = package_sources(root)?;
    let mut all: Vec<(usize, Mutant)> = Vec::new();
    for (fi, (rel, src)) in files.iter().enumerate() {
        for mut m in mutants(src).map_err(|e| err("E_MUTATE_PARSE", format!("{}: {e}", rel.display())))? {
            m.item = format!("{}: {}", rel.display(), m.item);
            all.push((fi, m));
        }
    }
    for (i, (_, m)) in all.iter_mut().enumerate() {
        m.id = i + 1;
    }
    let started = Instant::now();
    match run_ker_captured(suite_cmd(opts, root), root, Duration::from_secs(600))? {
        (RunEnd::Exit(0), _) => {}
        (RunEnd::Exit(code), detail) => {
            let extra = if detail.is_empty() { String::new() } else { format!("\n{detail}") };
            return Err(err("E_MUTATE_BASELINE", format!("`ker test {}` fails before any mutation (exit {code}); mutation testing needs a passing suite{extra}", root.display())));
        }
        (RunEnd::TimedOut, _) => return Err(err("E_MUTATE_BASELINE", "the unmutated suite did not finish in 600 s")),
    }
    let baseline = started.elapsed();
    let timeout = opts.timeout.unwrap_or_else(|| (baseline * 10).max(Duration::from_secs(5)));
    let scratch_root = opts.scratch.clone().unwrap_or_else(std::env::temp_dir);
    static PKG_RUNS: AtomicUsize = AtomicUsize::new(0);
    let scratch = Scratch(scratch_root.join(format!("ker-mutate-pkg-{}-{}", std::process::id(), PKG_RUNS.fetch_add(1, Ordering::SeqCst))));

    // Verify the unmutated scratch copy once before mutating so broken path
    // deps or scratch setup fail loudly instead of marking every mutant unviable.
    let w0 = scratch.0.join("w0");
    copy_package(root, &w0).map_err(|e| err("E_MUTATE_IO", format!("{}: {e}", w0.display())))?;
    let mut check_cmd = Command::new(resolve_ker_exe(&opts.ker));
    check_cmd.arg("check");
    match run_ker_captured(check_cmd, &w0, timeout)? {
        (RunEnd::Exit(0), _) => {}
        (RunEnd::Exit(code), detail) => {
            let extra = if detail.is_empty() { String::new() } else { format!("\n{detail}") };
            return Err(err("E_MUTATE_BASELINE", format!("scratch copy of `{}` fails `ker check` before any mutation (exit {code}){extra}", root.display())));
        }
        (RunEnd::TimedOut, _) => return Err(err("E_MUTATE_BASELINE", format!("scratch copy of `{}` timed out during `ker check`", root.display()))),
    }
    match run_ker_captured(suite_cmd(opts, &w0), &w0, timeout)? {
        (RunEnd::Exit(0), _) => {}
        (RunEnd::Exit(code), detail) => {
            let extra = if detail.is_empty() { String::new() } else { format!("\n{detail}") };
            return Err(err("E_MUTATE_BASELINE", format!("scratch copy of `{}` fails `ker test` before any mutation (exit {code}){extra}", root.display())));
        }
        (RunEnd::TimedOut, _) => return Err(err("E_MUTATE_BASELINE", format!("scratch copy of `{}` timed out during baseline `ker test`", root.display()))),
    }

    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<MutantResult>> = Mutex::new(Vec::new());
    let failure: Mutex<Option<MutateError>> = Mutex::new(None);
    std::thread::scope(|s| {
        for worker in 0..opts.jobs.max(1) {
            let (next, results, failure, all, files, scratch) = (&next, &results, &failure, &all, &files, &scratch.0);
            s.spawn(move || {
                let dir = scratch.join(format!("w{worker}"));
                if worker != 0 {
                    if let Err(e) = copy_package(root, &dir) {
                        *failure.lock().unwrap() = Some(err("E_MUTATE_IO", format!("{}: {e}", dir.display())));
                        return;
                    }
                }
                loop {
                    let i = next.fetch_add(1, Ordering::SeqCst);
                    let Some((fi, m)) = all.get(i) else { break };
                    if failure.lock().unwrap().is_some() {
                        break;
                    }
                    let (rel, src) = &files[*fi];
                    let path = dir.join(rel);
                    let judged = std::fs::write(&path, apply(src, m))
                        .map_err(|e| err("E_MUTATE_IO", format!("{}: {e}", path.display())))
                        .and_then(|_| run_package_mutant(opts, &dir, timeout));
                    let restored = std::fs::write(&path, src);
                    match (judged, restored) {
                        (Ok(outcome), Ok(())) => results.lock().unwrap().push(MutantResult { mutant: m.clone(), outcome }),
                        (Err(e), _) => {
                            *failure.lock().unwrap() = Some(e);
                            break;
                        }
                        (_, Err(e)) => {
                            *failure.lock().unwrap() = Some(err("E_MUTATE_IO", format!("{}: {e}", path.display())));
                            break;
                        }
                    }
                }
            });
        }
    });
    if let Some(e) = failure.into_inner().unwrap() {
        return Err(e);
    }
    let mut results = results.into_inner().unwrap();
    results.sort_by_key(|r| r.mutant.id);
    ensure_any_viable(root, &results)?;
    Ok(MutationReport { file: root.to_path_buf(), results, baseline, timeout })
}

/// Mutation-test `file` (a single-file Ker program with tests), or every
/// module of a package when `file` is a package directory.
pub fn run(file: &Path, opts: &MutateOptions) -> Result<MutationReport, MutateError> {
    if file.is_dir() {
        return run_package(file, opts);
    }
    let _sig = sig::Guard::install();
    let src = std::fs::read_to_string(file).map_err(|e| err("E_MUTATE_IO", format!("{}: {e}", file.display())))?;
    let all = mutants(&src).map_err(|e| err("E_MUTATE_PARSE", e))?;
    let name = file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "main.ker".into());

    // Discover transitively imported sibling / nested `.ker` modules so they
    // are copied into each worker's scratch directory alongside the target.
    let mut extra_modules: Vec<(PathBuf, String)> = Vec::new();
    let parent = file.parent().map(|p| p.to_path_buf()).unwrap_or_default();
    if let Ok(front) = crate::driver::load_path(file) {
        for sf in front.sources.files() {
            if sf.id == front.entry || sf.name.starts_with('<') {
                continue;
            }
            let p = Path::new(&sf.name);
            let rel = if parent.as_os_str().is_empty() {
                p.to_path_buf()
            } else if let Ok(r) = p.strip_prefix(&parent) {
                r.to_path_buf()
            } else {
                continue;
            };
            extra_modules.push((rel, sf.text.clone()));
        }
    }

    let started = Instant::now();
    match run_ker_captured(suite_cmd(opts, file), file, Duration::from_secs(600))? {
        (RunEnd::Exit(0), _) => {}
        (RunEnd::Exit(code), detail) => {
            let extra = if detail.is_empty() { String::new() } else { format!("\n{detail}") };
            return Err(err("E_MUTATE_BASELINE", format!("`ker test {}` fails before any mutation (exit {code}); mutation testing needs a passing suite{extra}", file.display())));
        }
        (RunEnd::TimedOut, _) => return Err(err("E_MUTATE_BASELINE", "the unmutated suite did not finish in 600 s")),
    }
    let baseline = started.elapsed();
    let timeout = opts.timeout.unwrap_or_else(|| (baseline * 10).max(Duration::from_secs(5)));

    let root = opts.scratch.clone().unwrap_or_else(std::env::temp_dir);
    static RUNS: AtomicUsize = AtomicUsize::new(0);
    let unique = format!("ker-mutate-{}-{}-{}", std::process::id(), RUNS.fetch_add(1, Ordering::SeqCst), crate::sha256::sha256_hex(src.as_bytes()).get(..12).unwrap_or("0"));
    let scratch = Scratch(root.join(unique));
    std::fs::create_dir_all(&scratch.0).map_err(|e| err("E_MUTATE_IO", format!("{}: {e}", scratch.0.display())))?;

    // Verify the unmutated scratch copy once before mutating so missing
    // sibling imports or scratch issues fail loudly instead of yielding 0 viable.
    let w0 = scratch.0.join("w0");
    let w0_path = prepare_single_dir(&w0, &name, &src, &extra_modules)?;
    let w0_checked = crate::driver::check(crate::driver::load(&w0_path.display().to_string(), &src, &crate::driver::dir_loader(w0.clone())));
    if let Some(d) = w0_checked.errors().next() {
        return Err(err("E_MUTATE_BASELINE", format!("scratch copy of `{}` fails to check before any mutation: {}", file.display(), d.message)));
    }
    match run_ker_captured(suite_cmd(opts, &w0_path), &w0_path, timeout)? {
        (RunEnd::Exit(0), _) => {}
        (RunEnd::Exit(code), detail) => {
            let extra = if detail.is_empty() { String::new() } else { format!("\n{detail}") };
            return Err(err("E_MUTATE_BASELINE", format!("scratch copy of `{}` fails `ker test` before any mutation (exit {code}){extra}", file.display())));
        }
        (RunEnd::TimedOut, _) => return Err(err("E_MUTATE_BASELINE", format!("scratch copy of `{}` timed out during baseline `ker test`", file.display()))),
    }

    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<MutantResult>> = Mutex::new(Vec::new());
    let failure: Mutex<Option<MutateError>> = Mutex::new(None);
    std::thread::scope(|s| {
        for worker in 0..opts.jobs.max(1) {
            let (next, results, failure, all, src, scratch, name, extras) = (&next, &results, &failure, &all, &src, &scratch.0, &name, &extra_modules);
            s.spawn(move || {
                let dir = scratch.join(format!("w{worker}"));
                let path = if worker == 0 {
                    dir.join(name)
                } else {
                    match prepare_single_dir(&dir, name, src, extras) {
                        Ok(p) => p,
                        Err(e) => {
                            *failure.lock().unwrap() = Some(e);
                            return;
                        }
                    }
                };
                let loader = crate::driver::dir_loader(dir.clone());
                loop {
                    let i = next.fetch_add(1, Ordering::SeqCst);
                    let Some(m) = all.get(i) else { break };
                    if failure.lock().unwrap().is_some() {
                        break;
                    }
                    let text = apply(src, m);
                    let checked = crate::driver::check(crate::driver::load(&path.display().to_string(), &text, &loader));
                    let outcome = if let Some(d) = checked.errors().next() {
                        Outcome::Unviable(d.message.clone())
                    } else if let Err(e) = std::fs::write(&path, &text) {
                        *failure.lock().unwrap() = Some(err("E_MUTATE_IO", format!("{}: {e}", path.display())));
                        break;
                    } else {
                        match run_suite(opts, &path, timeout) {
                            Ok(RunEnd::Exit(0)) => Outcome::Survived,
                            Ok(RunEnd::Exit(code)) => Outcome::Killed(code),
                            Ok(RunEnd::TimedOut) => Outcome::TimedOut,
                            Err(e) => {
                                *failure.lock().unwrap() = Some(e);
                                break;
                            }
                        }
                    };
                    results.lock().unwrap().push(MutantResult { mutant: m.clone(), outcome });
                }
            });
        }
    });
    if let Some(e) = failure.into_inner().unwrap() {
        return Err(e);
    }
    let mut results = results.into_inner().unwrap();
    results.sort_by_key(|r| r.mutant.id);
    ensure_any_viable(file, &results)?;
    Ok(MutationReport { file: file.to_path_buf(), results, baseline, timeout })
}

/// `ker mutate FILE [--timeout-ms N] [--jobs N] [--seed N] [--samples N]
/// [--min-kill-rate PCT] [--json] [--list]`. Exit 0 when the kill rate
/// meets the minimum (default 0), 1 when it does not, 2 on usage or
/// setup errors (including `E_MUTATE_ALL_UNVIABLE`).
pub fn run_cli(ker: &Path, args: &[String], out: &mut dyn std::io::Write, errw: &mut dyn std::io::Write) -> i32 {
    let mut opts = MutateOptions::new(ker);
    let (mut file, mut json, mut list, mut min_rate) = (None, false, false, 0.0f64);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut num = |flag: &str| -> Result<u64, i32> {
            match it.next().map(|v| v.parse::<u64>()) {
                Some(Ok(n)) => Ok(n),
                _ => {
                    let _ = writeln!(errw, "error: {flag} takes a non-negative integer");
                    Err(2)
                }
            }
        };
        let parsed = match a.as_str() {
            "--json" => Ok(json = true),
            "--list" => Ok(list = true),
            "--timeout-ms" => num(a).map(|n| opts.timeout = Some(Duration::from_millis(n))),
            "--timeout" => num(a).map(|n| opts.timeout = Some(Duration::from_secs(n))),
            "--min-kill" => num(a).map(|n| min_rate = n.min(100) as f64 / 100.0),
            "--jobs" => num(a).map(|n| opts.jobs = n.max(1) as usize),
            "--seed" => num(a).map(|n| opts.seed = n),
            "--samples" => num(a).map(|n| opts.samples = Some(n.clamp(1, u32::MAX as u64) as u32)),
            "--min-kill-rate" => num(a).map(|n| min_rate = n.min(100) as f64 / 100.0),
            f if f.starts_with("--") => {
                let _ = writeln!(errw, "error: unknown flag {f}");
                Err(2)
            }
            f => Ok(file = Some(PathBuf::from(f))),
        };
        if let Err(code) = parsed {
            return code;
        }
    }
    let Some(file) = file else {
        let _ = writeln!(errw, "usage: ker mutate FILE|PACKAGE_DIR [--timeout SECS | --timeout-ms N] [--jobs N] [--seed N] [--samples N] [--min-kill PCT] [--json] [--list]");
        return 2;
    };
    if list {
        let sources = if file.is_dir() {
            package_sources(&file).map_err(|e| e.to_string())
        } else {
            std::fs::read_to_string(&file).map(|s| vec![(file.clone(), s)]).map_err(|e| format!("error[E_MUTATE_IO]: {}: {e}", file.display()))
        };
        let sources = match sources {
            Ok(s) => s,
            Err(e) => {
                let _ = writeln!(errw, "{e}");
                return 2;
            }
        };
        for (path, src) in sources {
            match mutants(&src) {
                Ok(ms) => {
                    for m in ms {
                        let _ = writeln!(out, "{}:{}:{}: #{} {}", path.display(), m.line, m.col, m.id, m.describe());
                    }
                }
                Err(e) => {
                    let _ = writeln!(errw, "error[E_MUTATE_PARSE]: {}: {e}", path.display());
                    return 2;
                }
            }
        }
        return 0;
    }
    match run(&file, &opts) {
        Ok(report) => {
            if json {
                let _ = writeln!(out, "{}", report.to_json().to_pretty());
            } else {
                let _ = write!(out, "{}", report.render());
            }
            if report.kill_rate() + 1e-9 >= min_rate {
                0
            } else {
                1
            }
        }
        Err(e) => {
            if e.code == "E_MUTATE_INTERRUPTED" {
                if let Some(sig_num) = sig::stopped() {
                    sig::reraise(sig_num);
                }
            }
            let _ = writeln!(errw, "{e}");
            2
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SRC: &str = "fn clamp(x: Int, lo: Int, hi: Int) -> Int {\n    if x < lo { lo } else if x > hi { hi } else { x }\n}\n\nfn step(n: Int) -> Int {\n    var acc = 0;\n    acc += n * 2;\n    return acc - 1\n}\n\nfn both(a: Bool, b: Bool) -> Bool { a and not b }\n\ntest \"clamp\" {\n    assert clamp(5, 0, 3) == 3\n}\n";

    #[test]
    fn mutants_cover_operators_literals_and_branches_but_not_tests() {
        let ms = mutants(SRC).unwrap();
        let has = |orig: &str, rep: &str| ms.iter().any(|m| m.original == orig && m.replacement == rep);
        assert!(has("<", "<=") && has("<", ">=") && has(">", ">=") && has(">", "<="));
        assert!(has("*", "/") && has("-", "+") && has("+=", "-="));
        assert!(has("0", "1"), "boundary literal");
        assert!(has("and", "or") && ms.iter().any(|m| m.original.starts_with("not") && m.replacement.is_empty()));
        assert!(has("x < lo", "not (x < lo)") && has("acc - 1", "not (acc - 1)"));
        let test_at = SRC.find("test \"clamp\"").unwrap();
        assert!(ms.iter().all(|m| m.span.start < test_at), "test blocks are never mutated");
        assert!(ms.windows(2).all(|w| w[0].id < w[1].id));
        let m = ms.iter().find(|m| m.original == "<" && m.replacement == "<=").unwrap();
        assert_eq!((m.line, m.item.as_str()), (2, "fn clamp"));
        assert!(apply(SRC, m).contains("if x <= lo"));
    }

    #[test]
    fn unparsable_sources_are_refused() {
        assert!(mutants("fn f( {").is_err());
    }
}
