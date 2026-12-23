//! L5 record/replay: a canonical, digest-verified trace of every host
//! effect a run performs, and a strict replayer.
//!
//! A run talks to the outside world only through host effects (`Stdout`,
//! `Stderr`, `Stdin`, `ReadFS`, `WriteFS`, `Clock`, `Rand`, `Net`,
//! `Process`). Recording wraps the real host ([`RecordingHost`]) and logs
//! each operation as a pair of events in the E::Call / E::Reply model: the
//! [`Event::Call`] (effect, operation, arguments) and the
//! [`Event::Reply`] the host gave. Replaying ([`ReplayHost`]) answers the
//! same run from the trace alone, with no host access, so a failure
//! reproduces bit for bit.
//!
//! The replayer is strict: every call must match the next recorded call
//! exactly, or replay stops immediately with `E_REPLAY_MISMATCH` (naming the
//! sequence number, what was recorded and what the run asked); a run that
//! stops early leaves `E_REPLAY_UNCONSUMED`. A trace is canonical text
//! (NDJSON, one event per line, or one JSON document) whose last line
//! carries the SHA-256 of everything before it; a trace that does not match
//! its digest is refused (`E_TRACE_DIGEST`). Floats are stored as their
//! IEEE-754 bits, so values survive exactly.
//!
//! **Masked effects** ([`TracePolicy::masked`]) are outside the trace
//! boundary: recording passes them to the live host without logging them,
//! replay serves them from the live host only when the replay policy names
//! the exact same masked set (`E_REPLAY_MASK_MISMATCH` otherwise), and a
//! trace that contains an event for a masked effect is refused
//! (`E_REPLAY_MASKED`) rather than allowed to answer it. `ker.caps` scope
//! probes are never recorded or replayed; they always run live against the
//! policy host.
//!
//! **v2** (`ker-trace/v2`, v1.2) adds `Args` and `Env`. Replies are exact:
//! `env_var` records `{"ok":null}` (unset), `{"ok":{"some":v}}` (set, maybe
//! empty) or `{"err":..}`. The v1.2 `ker.caps` checks (`env_vars`,
//! `net_dial` hosts) run live before replay answers, and a lookup they deny
//! is never recorded or answered from a trace, so a revoked grant makes the
//! replay diverge (fail closed). A masked `Args` or `Env` is never served
//! live on replay: it fails with `E_REPLAY_MASKED` rather than reading the
//! replaying machine's arguments or secrets. v1 traces still load.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::host::{EvalStats, HostEnv, HostIoError, IoKind, CAPS_DENIED_PREFIX};
use crate::json::Json;
use crate::stdlib::json_codec;

/// The format new traces are written in.
pub const TRACE_FORMAT: &str = "ker-trace/v2";
/// The v1.0 format (no `Args` / `Env`), still read.
pub const TRACE_FORMAT_V1: &str = "ker-trace/v1";

/// Tag bit distinguishing live (masked) directory handles from virtual
/// trace-recorded directory handles so `dir_close` never confuses them.
const MASKED_DIR_BIT: u64 = 1u64 << 62;

/// A `read_file` of a path with this prefix stands for a `ker.caps` scope
/// probe, which no trace may hold.
const CAPS_PROBE_MAGIC: &str = "\u{1}kercaps\u{1}";

/// The host effects a trace covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EffectKind {
    Stdout,
    Stderr,
    Stdin,
    ReadFS,
    WriteFS,
    Clock,
    Rand,
    Net,
    Process,
    /// v1.2 (trace v2): the command-line arguments.
    Args,
    /// v1.2 (trace v2): environment variable lookups.
    Env,
}

impl EffectKind {
    pub const ALL: [EffectKind; 11] = [
        EffectKind::Stdout,
        EffectKind::Stderr,
        EffectKind::Stdin,
        EffectKind::ReadFS,
        EffectKind::WriteFS,
        EffectKind::Clock,
        EffectKind::Rand,
        EffectKind::Net,
        EffectKind::Process,
        EffectKind::Args,
        EffectKind::Env,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            EffectKind::Stdout => "Stdout",
            EffectKind::Stderr => "Stderr",
            EffectKind::Stdin => "Stdin",
            EffectKind::ReadFS => "ReadFS",
            EffectKind::WriteFS => "WriteFS",
            EffectKind::Clock => "Clock",
            EffectKind::Rand => "Rand",
            EffectKind::Net => "Net",
            EffectKind::Process => "Process",
            EffectKind::Args => "Args",
            EffectKind::Env => "Env",
        }
    }

    pub fn parse(s: &str) -> Option<EffectKind> {
        EffectKind::ALL.iter().copied().find(|k| k.as_str() == s)
    }
}

impl fmt::Display for EffectKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One trace event.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// E::Call: the run asked `effect.op(args)`.
    Call { seq: u64, effect: EffectKind, op: String, args: Vec<Json> },
    /// E::Reply: the host's answer to call `seq`.
    Reply { seq: u64, value: Json },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceError {
    /// `E_TRACE_SYNTAX`, `E_TRACE_DIGEST`, `E_TRACE_FORMAT`, `E_REPLAY_MISMATCH`,
    /// `E_REPLAY_UNCONSUMED`, `E_REPLAY_MASKED`, `E_REPLAY_MASK_MISMATCH`,
    /// `E_REPLAY_PROGRAM_MISMATCH`.
    pub code: &'static str,
    /// The call sequence number involved, when there is one.
    pub seq: Option<u64>,
    pub message: String,
}

impl TraceError {
    fn new(code: &'static str, seq: Option<u64>, message: impl Into<String>) -> TraceError {
        TraceError { code, seq, message: message.into() }
    }
}

impl fmt::Display for TraceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.seq {
            Some(s) => write!(f, "error[{}] at call #{}: {}", self.code, s, self.message),
            None => write!(f, "error[{}]: {}", self.code, self.message),
        }
    }
}

impl std::error::Error for TraceError {}

/// Which effects stay outside the trace.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TracePolicy {
    pub masked: BTreeSet<EffectKind>,
}

impl TracePolicy {
    pub fn record_all() -> TracePolicy {
        TracePolicy::default()
    }

    pub fn masking(kinds: &[EffectKind]) -> TracePolicy {
        TracePolicy { masked: kinds.iter().copied().collect() }
    }

    pub fn is_masked(&self, k: EffectKind) -> bool {
        self.masked.contains(&k)
    }
}

/// A recorded run.
#[derive(Clone, Debug, PartialEq)]
pub struct Trace {
    /// The format the trace was written in ([`TRACE_FORMAT`] for new ones,
    /// [`TRACE_FORMAT_V1`] for a loaded v1 trace; part of its digest).
    pub format: &'static str,
    /// Identifies the program the trace belongs to (e.g. its entry path).
    pub program: String,
    /// SHA-256 digest of the source/package input (`sha256:...`), when known.
    pub program_hash: Option<String>,
    pub masked: BTreeSet<EffectKind>,
    pub events: Vec<Event>,
}

fn event_json(e: &Event) -> Json {
    match e {
        Event::Call { seq, effect, op, args } => Json::obj().with("kind", "call").with("seq", *seq as i64).with("effect", effect.as_str()).with("op", op.as_str()).with("args", Json::Array(args.clone())),
        Event::Reply { seq, value } => Json::obj().with("kind", "reply").with("seq", *seq as i64).with("value", value.clone()),
    }
}

/// Canonical text of a trace value. [`exact`] has already replaced every
/// float, so formatting cannot fail; the fallback keeps that an invariant
/// rather than a panic.
fn canon(j: &Json) -> String {
    json_codec::format(j).unwrap_or_else(|_| json_codec::format(&exact(j.clone())).unwrap_or_default())
}

/// `j` with every float replaced by its exact bits ([`f64_value`]), so
/// traces never round floats and never hold a non-finite number.
pub fn exact(j: Json) -> Json {
    match j {
        Json::Float(x) => f64_value(x),
        Json::Array(xs) => Json::Array(xs.into_iter().map(exact).collect()),
        Json::Object(fs) => Json::Object(fs.into_iter().map(|(k, v)| (k, exact(v))).collect()),
        other => other,
    }
}

fn syntax(line: usize, why: impl Into<String>) -> TraceError {
    TraceError::new("E_TRACE_SYNTAX", None, format!("line {line}: {}", why.into()))
}

fn format_mask_set(s: &BTreeSet<EffectKind>) -> String {
    if s.is_empty() {
        "none".to_string()
    } else {
        s.iter().map(|k| k.as_str()).collect::<Vec<_>>().join(",")
    }
}

impl Trace {
    pub fn new(program: &str, policy: &TracePolicy) -> Trace {
        Trace { format: TRACE_FORMAT, program: program.to_string(), program_hash: None, masked: policy.masked.clone(), events: Vec::new() }
    }

    pub fn new_with_hash(program: &str, program_hash: impl Into<String>, policy: &TracePolicy) -> Trace {
        Trace { format: TRACE_FORMAT, program: program.to_string(), program_hash: Some(program_hash.into()), masked: policy.masked.clone(), events: Vec::new() }
    }

    /// Verify that the replay CLI's `--trace-mask` policy matches the trace
    /// header's `"masked"` set before running any live effects.
    pub fn check_policy(&self, policy: &TracePolicy) -> Result<(), TraceError> {
        if self.masked != policy.masked {
            return Err(TraceError::new(
                "E_REPLAY_MASK_MISMATCH",
                None,
                format!(
                    "trace masks [{}], but replay was configured with --trace-mask [{}]; pass matching --trace-mask flags explicitly before running live effects",
                    format_mask_set(&self.masked),
                    format_mask_set(&policy.masked)
                ),
            ));
        }
        Ok(())
    }

    /// Verify that the trace's `program_hash` matches the current program.
    pub fn check_program_hash(&self, actual: &str) -> Result<(), TraceError> {
        match self.program_hash.as_deref() {
            Some(want) if want == actual => Ok(()),
            Some(want) => Err(TraceError::new(
                "E_REPLAY_PROGRAM_MISMATCH",
                None,
                format!("trace was recorded for program_hash `{want}`, but the current program hashes to `{actual}`"),
            )),
            None => Err(TraceError::new(
                "E_REPLAY_PROGRAM_MISMATCH",
                None,
                format!("trace header has no `program_hash` (current program hashes to `{actual}`)"),
            )),
        }
    }

    fn header(&self) -> Json {
        let mut h = Json::obj()
            .with("kind", "header")
            .with("format", self.format)
            .with("program", self.program.as_str())
            .with("masked", Json::Array(self.masked.iter().map(|k| Json::Str(k.as_str().into())).collect()));
        if let Some(ph) = &self.program_hash {
            h = h.with("program_hash", ph.as_str());
        }
        h
    }

    /// The canonical lines before the trailer.
    fn body_lines(&self) -> Vec<String> {
        let mut lines = vec![canon(&self.header())];
        lines.extend(self.events.iter().map(|e| canon(&event_json(e))));
        lines
    }

    /// SHA-256 over the canonical body (each line plus `\n`).
    pub fn digest(&self) -> String {
        let mut text = String::new();
        for l in self.body_lines() {
            text.push_str(&l);
            text.push('\n');
        }
        format!("sha256:{}", crate::sha256::sha256_hex(text.as_bytes()))
    }

    /// Canonical NDJSON: a header, one line per event, and a trailer with
    /// the event count and digest.
    pub fn to_ndjson(&self) -> String {
        let mut out = String::new();
        for l in self.body_lines() {
            out.push_str(&l);
            out.push('\n');
        }
        out.push_str(&canon(&Json::obj().with("kind", "trailer").with("events", self.events.len() as i64).with("digest", self.digest())));
        out.push('\n');
        out
    }

    /// The same content as one JSON document.
    pub fn to_json(&self) -> String {
        canon(&Json::obj().with("header", self.header()).with("events", Json::Array(self.events.iter().map(event_json).collect())).with("digest", self.digest()))
    }

    fn from_parts(header: &Json, events: &[Json], digest: &str, line_of: impl Fn(usize) -> usize) -> Result<Trace, TraceError> {
        let format = match header.get("format").and_then(Json::as_str) {
            Some(f) if f == TRACE_FORMAT => TRACE_FORMAT,
            Some(f) if f == TRACE_FORMAT_V1 => TRACE_FORMAT_V1,
            _ => return Err(TraceError::new("E_TRACE_FORMAT", None, format!("not a {TRACE_FORMAT} (or {TRACE_FORMAT_V1}) trace"))),
        };
        if header.get("kind").and_then(Json::as_str) != Some("header") {
            return Err(TraceError::new("E_TRACE_FORMAT", None, format!("not a {TRACE_FORMAT} trace")));
        }
        let program = header.get("program").and_then(Json::as_str).ok_or_else(|| syntax(1, "header has no program"))?.to_string();
        let program_hash = match header.get("program_hash") {
            None | Some(Json::Null) => None,
            Some(Json::Str(s)) => Some(s.clone()),
            Some(_) => return Err(syntax(1, "header program_hash must be a string")),
        };
        let mut masked = BTreeSet::new();
        for m in header.get("masked").and_then(Json::as_array).ok_or_else(|| syntax(1, "header has no masked list"))? {
            masked.insert(m.as_str().and_then(EffectKind::parse).ok_or_else(|| syntax(1, "unknown masked effect"))?);
        }
        if format == TRACE_FORMAT_V1 && masked.iter().any(|k| matches!(k, EffectKind::Args | EffectKind::Env)) {
            return Err(syntax(1, "a ker-trace/v1 trace cannot mask Args or Env"));
        }
        let mut out = Trace { format, program, program_hash, masked, events: Vec::new() };
        for (i, e) in events.iter().enumerate() {
            let line = line_of(i);
            let seq = e.get("seq").and_then(Json::as_i64).filter(|s| *s >= 0).ok_or_else(|| syntax(line, "event without a sequence number"))? as u64;
            match e.get("kind").and_then(Json::as_str) {
                Some("call") => {
                    let effect = e.get("effect").and_then(Json::as_str).and_then(EffectKind::parse).ok_or_else(|| syntax(line, "unknown effect"))?;
                    if format == TRACE_FORMAT_V1 && matches!(effect, EffectKind::Args | EffectKind::Env) {
                        return Err(syntax(line, "a ker-trace/v1 trace cannot hold Args or Env events"));
                    }
                    let op = e.get("op").and_then(Json::as_str).ok_or_else(|| syntax(line, "call without op"))?.to_string();
                    let args = e.get("args").and_then(Json::as_array).ok_or_else(|| syntax(line, "call without args"))?.to_vec();
                    out.events.push(Event::Call { seq, effect, op, args });
                }
                Some("reply") => out.events.push(Event::Reply { seq, value: e.get("value").cloned().ok_or_else(|| syntax(line, "reply without value"))? }),
                _ => return Err(syntax(line, "unknown event kind")),
            }
        }
        out.check_shape()?;
        if out.digest() != digest {
            return Err(TraceError::new("E_TRACE_DIGEST", None, format!("trace content hashes to {}, but its trailer records {digest}: it was edited or truncated", out.digest())));
        }
        Ok(out)
    }

    /// Calls and replies alternate with consecutive sequence numbers, no
    /// event belongs to a masked effect, and no event carries a `ker.caps`
    /// scope probe.
    fn check_shape(&self) -> Result<(), TraceError> {
        let mut want = 0u64;
        let mut open: Option<u64> = None;
        for e in &self.events {
            match e {
                Event::Call { seq, effect, op, args } => {
                    if self.masked.contains(effect) {
                        return Err(TraceError::new("E_REPLAY_MASKED", Some(*seq), format!("the trace holds a `{effect}` event, but `{effect}` is masked: a trace may not answer a masked effect")));
                    }
                    if *effect == EffectKind::ReadFS
                        && op == "read_file"
                        && args.first().and_then(Json::as_str).is_some_and(|s| s.starts_with(CAPS_PROBE_MAGIC))
                    {
                        return Err(TraceError::new("E_REPLAY_MASKED", Some(*seq), "the trace holds a `ker.caps` scope probe, which is never recorded or replayed"));
                    }
                    if matches!(*effect, EffectKind::Env | EffectKind::ReadFS | EffectKind::WriteFS | EffectKind::Net)
                        && args.first().and_then(Json::as_str).is_some_and(|s| s.starts_with(CAPS_DENIED_PREFIX))
                    {
                        return Err(TraceError::new(
                            "E_REPLAY_MASKED",
                            Some(*seq),
                            format!("the trace answers a `{effect}` call `ker.caps` denied, which is never recorded or replayed"),
                        ));
                    }
                    if open.is_some() || *seq != want {
                        return Err(TraceError::new("E_TRACE_SYNTAX", Some(*seq), format!("expected call #{want}")));
                    }
                    open = Some(*seq);
                }
                Event::Reply { seq, .. } => {
                    if open != Some(*seq) {
                        return Err(TraceError::new("E_TRACE_SYNTAX", Some(*seq), "a reply without its call"));
                    }
                    open = None;
                    want += 1;
                }
            }
        }
        if let Some(s) = open {
            return Err(TraceError::new("E_TRACE_SYNTAX", Some(s), "the last call has no reply"));
        }
        Ok(())
    }

    /// Parse and verify canonical NDJSON.
    pub fn from_ndjson(text: &str) -> Result<Trace, TraceError> {
        let lines: Vec<&str> = text.lines().collect();
        let Some((last, body)) = lines.split_last() else { return Err(syntax(1, "empty trace")) };
        let parse = |i: usize, l: &str| json_codec::parse(l).map_err(|e| syntax(i + 1, e.message));
        let trailer = parse(lines.len() - 1, last)?;
        if trailer.get("kind").and_then(Json::as_str) != Some("trailer") {
            return Err(TraceError::new("E_TRACE_DIGEST", None, "the trace has no trailer (truncated?)"));
        }
        let digest = trailer.get("digest").and_then(Json::as_str).ok_or_else(|| syntax(lines.len(), "trailer without digest"))?;
        let Some((head, events)) = body.split_first() else { return Err(syntax(1, "no header")) };
        let header = parse(0, head)?;
        let parsed: Vec<Json> = events.iter().enumerate().map(|(i, l)| parse(i + 1, l)).collect::<Result<_, _>>()?;
        let t = Trace::from_parts(&header, &parsed, digest, |i| i + 2)?;
        if trailer.get("events").and_then(Json::as_i64) != Some(t.events.len() as i64) {
            return Err(TraceError::new("E_TRACE_DIGEST", None, "the trailer's event count does not match"));
        }
        Ok(t)
    }

    pub fn from_json(text: &str) -> Result<Trace, TraceError> {
        let j = json_codec::parse(text).map_err(|e| syntax(e.line, e.message))?;
        let header = j.get("header").ok_or_else(|| syntax(1, "no header"))?;
        let events = j.get("events").and_then(Json::as_array).ok_or_else(|| syntax(1, "no events"))?;
        let digest = j.get("digest").and_then(Json::as_str).ok_or_else(|| syntax(1, "no digest"))?;
        Trace::from_parts(header, events, digest, |_| 1)
    }

    /// The number of recorded calls.
    pub fn calls(&self) -> usize {
        self.events.iter().filter(|e| matches!(e, Event::Call { .. })).count()
    }
}

// ---------------------------------------------------------------------------
// Value encoding
// ---------------------------------------------------------------------------

/// An `f64`, exactly: its IEEE-754 bits.
pub fn f64_value(x: f64) -> Json {
    Json::obj().with("f64", format!("{:016x}", x.to_bits()))
}

pub fn value_f64(j: &Json) -> Option<f64> {
    j.get("f64").and_then(Json::as_str).and_then(|h| u64::from_str_radix(h, 16).ok()).map(f64::from_bits)
}

fn io_result<T>(r: &Result<T, HostIoError>, ok: impl Fn(&T) -> Json) -> Json {
    match r {
        Ok(v) => Json::obj().with("ok", ok(v)),
        Err(e) => Json::obj().with("err", Json::obj().with("kind", e.kind.name()).with("message", e.message.as_str())),
    }
}

fn io_kind(name: &str) -> IoKind {
    [IoKind::NotFound, IoKind::PermissionDenied, IoKind::PathEscape, IoKind::AlreadyExists, IoKind::InvalidInput].into_iter().find(|k| k.name() == name).unwrap_or(IoKind::Other)
}

fn result_from(j: &Json) -> Option<Result<Json, HostIoError>> {
    if let Some(v) = j.get("ok") {
        return Some(Ok(v.clone()));
    }
    let e = j.get("err")?;
    Some(Err(HostIoError { kind: io_kind(e.get("kind")?.as_str()?), message: e.get("message")?.as_str()?.to_string() }))
}

// ---------------------------------------------------------------------------
// Recording and replay
// ---------------------------------------------------------------------------

/// Appends call/reply pairs.
#[derive(Clone, Debug)]
pub struct Recorder {
    pub trace: Trace,
    next: u64,
}

impl Recorder {
    pub fn new(program: &str, policy: &TracePolicy) -> Recorder {
        Recorder { trace: Trace::new(program, policy), next: 0 }
    }

    pub fn new_with_hash(program: &str, program_hash: impl Into<String>, policy: &TracePolicy) -> Recorder {
        Recorder { trace: Trace::new_with_hash(program, program_hash, policy), next: 0 }
    }

    pub fn is_masked(&self, effect: EffectKind) -> bool {
        self.trace.masked.contains(&effect)
    }

    /// Run `live` for `effect.op(args)` and log the pair. A masked effect
    /// runs live and is not logged.
    pub fn call(&mut self, effect: EffectKind, op: &str, args: Vec<Json>, live: impl FnOnce() -> Json) -> Json {
        if self.trace.masked.contains(&effect) {
            return live();
        }
        let seq = self.next;
        self.next += 1;
        self.trace.events.push(Event::Call { seq, effect, op: op.to_string(), args: args.into_iter().map(exact).collect() });
        let value = live();
        self.trace.events.push(Event::Reply { seq, value: exact(value.clone()) });
        value
    }

    pub fn finish(self) -> Trace {
        self.trace
    }
}

/// Answers calls from a trace, strictly in order.
#[derive(Clone, Debug)]
pub struct Replayer {
    trace: Trace,
    pos: usize,
    failure: Option<TraceError>,
}

impl Replayer {
    pub fn new(trace: Trace) -> Result<Replayer, TraceError> {
        trace.check_shape()?;
        Ok(Replayer { trace, pos: 0, failure: None })
    }

    pub fn is_masked(&self, effect: EffectKind) -> bool {
        self.trace.masked.contains(&effect)
    }

    pub fn failure(&self) -> Option<&TraceError> {
        self.failure.as_ref()
    }

    /// The recorded reply to `effect.op(args)`, which must be the next
    /// recorded call. After the first failure every call fails the same way.
    pub fn call(&mut self, effect: EffectKind, op: &str, args: &[Json]) -> Result<Json, TraceError> {
        if let Some(f) = &self.failure {
            return Err(f.clone());
        }
        if self.is_masked(effect) {
            let e = TraceError::new("E_REPLAY_MASKED", None, format!("`{effect}` is masked: replay may not answer it from the trace"));
            self.failure = Some(e.clone());
            return Err(e);
        }
        let args: Vec<Json> = args.iter().cloned().map(exact).collect();
        let args = args.as_slice();
        let shown = |effect: &EffectKind, op: &str, args: &[Json]| format!("{effect}.{op}({})", args.iter().map(canon).collect::<Vec<_>>().join(", "));
        let result = match (self.trace.events.get(self.pos), self.trace.events.get(self.pos + 1)) {
            (Some(Event::Call { seq, effect: re, op: rop, args: rargs }), Some(Event::Reply { value, .. })) => {
                if *re == effect && rop == op && rargs.as_slice() == args {
                    self.pos += 2;
                    Ok(value.clone())
                } else {
                    Err(TraceError::new("E_REPLAY_MISMATCH", Some(*seq), format!("the run asked {}, but the trace recorded {}", shown(&effect, op, args), shown(re, rop, rargs))))
                }
            }
            _ => Err(TraceError::new("E_REPLAY_MISMATCH", Some(self.pos as u64 / 2), format!("the run asked {} after the trace ended", shown(&effect, op, args)))),
        };
        if let Err(e) = &result {
            self.failure = Some(e.clone());
        }
        result
    }

    /// The first failure, or `E_REPLAY_UNCONSUMED` if recorded calls are
    /// left over.
    pub fn finish(&self) -> Result<(), TraceError> {
        if let Some(f) = &self.failure {
            return Err(f.clone());
        }
        let left = (self.trace.events.len() - self.pos) / 2;
        if left > 0 {
            let seq = match &self.trace.events[self.pos] {
                Event::Call { seq, .. } | Event::Reply { seq, .. } => *seq,
            };
            return Err(TraceError::new("E_REPLAY_UNCONSUMED", Some(seq), format!("the run ended with {left} recorded call(s) not replayed")));
        }
        Ok(())
    }
}

/// A host that records every effect it forwards to `inner`.
pub struct RecordingHost<H: HostEnv> {
    pub inner: H,
    pub recorder: Recorder,
    next_dir_id: u64,
    dir_to_inner: BTreeMap<u64, u64>,
}

/// The arguments of a recorded `Process.spawn`: the spec, then, for a spawn
/// by a restricted dependency, the environment variables its child may
/// inherit (the request's `inherit`), so a replay under another grant is a
/// mismatch.
fn spawn_args(req: &Json) -> Vec<Json> {
    match req {
        Json::Object(fields) => {
            let spec = Json::Object(fields.iter().filter(|(k, _)| k != "inherit").cloned().collect());
            std::iter::once(spec).chain(req.get("inherit").cloned()).collect()
        }
        _ => vec![req.clone()],
    }
}

fn binary_read_call(handle: u64, path: &str, range: Option<(i64, i64)>) -> (&'static str, Vec<Json>) {
    let mut args = vec![Json::Int(handle as i64), Json::Str(path.into())];
    let op = if let Some((offset, len)) = range {
        args.extend([Json::Int(offset), Json::Int(len)]);
        "DirReadRangeAt"
    } else {
        "DirReadBytesAt"
    };
    (op, args)
}

fn read_dir_binary(host: &mut impl HostEnv, handle: u64, path: &str, range: Option<(i64, i64)>) -> Result<Vec<u8>, HostIoError> {
    match range {
        Some((offset, len)) => host.dir_read_range(handle, path, offset, len),
        None => host.dir_read_bytes(handle, path),
    }
}

impl<H: HostEnv> RecordingHost<H> {
    pub fn new(inner: H, program: &str, policy: &TracePolicy) -> RecordingHost<H> {
        RecordingHost { inner, recorder: Recorder::new(program, policy), next_dir_id: 1, dir_to_inner: BTreeMap::new() }
    }

    pub fn new_with_hash(inner: H, program: &str, program_hash: impl Into<String>, policy: &TracePolicy) -> RecordingHost<H> {
        RecordingHost { inner, recorder: Recorder::new_with_hash(program, program_hash, policy), next_dir_id: 1, dir_to_inner: BTreeMap::new() }
    }

    fn dir_binary(&mut self, handle: u64, path: &str, range: Option<(i64, i64)>) -> Result<Vec<u8>, HostIoError> {
        if self.recorder.is_masked(EffectKind::ReadFS) {
            return read_dir_binary(&mut self.inner, handle & !MASKED_DIR_BIT, path, range);
        }
        let (op, args) = binary_read_call(handle, path, range);
        let inner_h = self.dir_to_inner.get(&handle).copied();
        let inner = &mut self.inner;
        let mut out = Err(HostIoError { kind: IoKind::InvalidInput, message: "unknown or closed read directory handle".into() });
        self.recorder.call(EffectKind::ReadFS, op, args, || {
            if let Some(h) = inner_h {
                out = read_dir_binary(inner, h, path, range);
            }
            io_result(&out, |b| Json::Str(crate::host::bytes_hex(b)))
        });
        out
    }

    pub fn finish(self) -> (H, Trace) {
        (self.inner, self.recorder.finish())
    }
}

impl<H: HostEnv> HostEnv for RecordingHost<H> {
    fn println(&mut self, s: &str) {
        let inner = &mut self.inner;
        self.recorder.call(EffectKind::Stdout, "println", vec![Json::Str(s.into())], || {
            inner.println(s);
            Json::Null
        });
    }

    fn print(&mut self, s: &str) {
        let inner = &mut self.inner;
        self.recorder.call(EffectKind::Stdout, "print", vec![Json::Str(s.into())], || {
            inner.print(s);
            Json::Null
        });
    }

    fn eprint(&mut self, s: &str) {
        let inner = &mut self.inner;
        self.recorder.call(EffectKind::Stderr, "eprint", vec![Json::Str(s.into())], || {
            inner.eprint(s);
            Json::Null
        });
    }

    fn read_line(&mut self) -> Result<String, String> {
        let inner = &mut self.inner;
        let mut out = Err(String::new());
        self.recorder.call(EffectKind::Stdin, "read_line", vec![], || {
            out = inner.read_line();
            match &out {
                Ok(l) => Json::obj().with("ok", l.as_str()),
                Err(e) => Json::obj().with("trap", e.as_str()),
            }
        });
        out
    }

    fn bench_reset_stats(&mut self) {
        self.inner.bench_reset_stats()
    }

    fn bench_report_stats(&mut self, label: &str, stats: &EvalStats) {
        self.inner.bench_report_stats(label, stats)
    }

    fn read_file(&mut self, path: &str) -> Result<String, HostIoError> {
        let inner = &mut self.inner;
        let mut out = Err(HostIoError { kind: IoKind::Other, message: String::new() });
        self.recorder.call(EffectKind::ReadFS, "read_file", vec![Json::Str(path.into())], || {
            out = inner.read_file(path);
            io_result(&out, |s| Json::Str(s.clone()))
        });
        out
    }

    fn write_file(&mut self, path: &str, content: &str) -> Result<(), HostIoError> {
        let inner = &mut self.inner;
        let mut out = Ok(());
        self.recorder.call(EffectKind::WriteFS, "write_file", vec![Json::Str(path.into()), Json::Str(content.into())], || {
            out = inner.write_file(path, content);
            io_result(&out, |_| Json::Null)
        });
        out
    }

    fn open_read_dir(&mut self, path: &str) -> Result<u64, HostIoError> {
        if self.recorder.is_masked(EffectKind::ReadFS) {
            return self.inner.open_read_dir(path).map(|h| h | MASKED_DIR_BIT);
        }
        let inner = &mut self.inner;
        let next_dir_id = &mut self.next_dir_id;
        let dir_to_inner = &mut self.dir_to_inner;
        let mut out = Err(HostIoError { kind: IoKind::Other, message: String::new() });
        self.recorder.call(EffectKind::ReadFS, "DirOpenRead", vec![Json::Str(path.into())], || {
            out = inner.open_read_dir(path).map(|inner_h| {
                let vh = *next_dir_id;
                *next_dir_id += 1;
                dir_to_inner.insert(vh, inner_h);
                vh
            });
            io_result(&out, |h| Json::Int(*h as i64))
        });
        out
    }

    fn open_write_dir(&mut self, path: &str) -> Result<u64, HostIoError> {
        if self.recorder.is_masked(EffectKind::WriteFS) {
            return self.inner.open_write_dir(path).map(|h| h | MASKED_DIR_BIT);
        }
        let inner = &mut self.inner;
        let next_dir_id = &mut self.next_dir_id;
        let dir_to_inner = &mut self.dir_to_inner;
        let mut out = Err(HostIoError { kind: IoKind::Other, message: String::new() });
        self.recorder.call(EffectKind::WriteFS, "DirOpenWrite", vec![Json::Str(path.into())], || {
            out = inner.open_write_dir(path).map(|inner_h| {
                let vh = *next_dir_id;
                *next_dir_id += 1;
                dir_to_inner.insert(vh, inner_h);
                vh
            });
            io_result(&out, |h| Json::Int(*h as i64))
        });
        out
    }

    fn dir_read_text(&mut self, handle: u64, path: &str) -> Result<String, HostIoError> {
        if self.recorder.is_masked(EffectKind::ReadFS) {
            return self.inner.dir_read_text(handle & !MASKED_DIR_BIT, path);
        }
        let inner_h = self.dir_to_inner.get(&handle).copied();
        let inner = &mut self.inner;
        let mut out = Err(HostIoError { kind: IoKind::Other, message: String::new() });
        self.recorder.call(EffectKind::ReadFS, "DirReadAt", vec![Json::Int(handle as i64), Json::Str(path.into())], || {
            out = match inner_h {
                Some(h) => inner.dir_read_text(h, path),
                None => Err(HostIoError { kind: IoKind::InvalidInput, message: "unknown or closed read directory handle".into() }),
            };
            io_result(&out, |s| Json::Str(s.clone()))
        });
        out
    }

    fn dir_read_bytes(&mut self, handle: u64, path: &str) -> Result<Vec<u8>, HostIoError> {
        self.dir_binary(handle, path, None)
    }

    fn dir_read_range(&mut self, handle: u64, path: &str, offset: i64, len: i64) -> Result<Vec<u8>, HostIoError> {
        self.dir_binary(handle, path, Some((offset, len)))
    }

    fn dir_list_dir(&mut self, handle: u64, path: &str) -> Result<Vec<String>, HostIoError> {
        if self.recorder.is_masked(EffectKind::ReadFS) {
            return self.inner.dir_list_dir(handle & !MASKED_DIR_BIT, path);
        }
        let inner_h = self.dir_to_inner.get(&handle).copied();
        let inner = &mut self.inner;
        let mut out = Err(HostIoError { kind: IoKind::Other, message: String::new() });
        self.recorder.call(EffectKind::ReadFS, "DirListAt", vec![Json::Int(handle as i64), Json::Str(path.into())], || {
            out = match inner_h {
                Some(h) => inner.dir_list_dir(h, path),
                None => Err(HostIoError { kind: IoKind::InvalidInput, message: "unknown or closed read directory handle".into() }),
            };
            io_result(&out, |xs| Json::Array(xs.iter().map(|s| Json::Str(s.clone())).collect()))
        });
        out
    }

    fn dir_write_text(&mut self, handle: u64, path: &str, content: &str) -> Result<(), HostIoError> {
        if self.recorder.is_masked(EffectKind::WriteFS) {
            return self.inner.dir_write_text(handle & !MASKED_DIR_BIT, path, content);
        }
        let inner_h = self.dir_to_inner.get(&handle).copied();
        let inner = &mut self.inner;
        let mut out = Ok(());
        self.recorder.call(EffectKind::WriteFS, "DirWriteAt", vec![Json::Int(handle as i64), Json::Str(path.into()), Json::Str(content.into())], || {
            out = match inner_h {
                Some(h) => inner.dir_write_text(h, path, content),
                None => Err(HostIoError { kind: IoKind::InvalidInput, message: "unknown or closed write directory handle".into() }),
            };
            io_result(&out, |_| Json::Null)
        });
        out
    }

    fn dir_close(&mut self, handle: u64) {
        if handle & MASKED_DIR_BIT != 0 {
            self.inner.dir_close(handle & !MASKED_DIR_BIT);
        } else if let Some(inner_h) = self.dir_to_inner.remove(&handle) {
            self.inner.dir_close(inner_h);
        }
    }

    fn now_ms(&mut self) -> i64 {
        let inner = &mut self.inner;
        let mut out = 0;
        self.recorder.call(EffectKind::Clock, "now_ms", vec![], || {
            out = inner.now_ms();
            Json::Int(out)
        });
        out
    }

    fn uniform(&mut self) -> f64 {
        let inner = &mut self.inner;
        let mut out = 0.0;
        self.recorder.call(EffectKind::Rand, "uniform", vec![], || {
            out = inner.uniform();
            f64_value(out)
        });
        out
    }

    fn rand_int(&mut self, lo: i64, hi: i64) -> i64 {
        let inner = &mut self.inner;
        let mut out = lo;
        self.recorder.call(EffectKind::Rand, "rand_int", vec![Json::Int(lo), Json::Int(hi)], || {
            out = inner.rand_int(lo, hi);
            Json::Int(out)
        });
        out
    }

    fn net(&mut self, op: &str, args: &[Json]) -> Result<Json, HostIoError> {
        let inner = &mut self.inner;
        let mut out = Ok(Json::Null);
        self.recorder.call(EffectKind::Net, op, args.to_vec(), || {
            out = inner.net(op, args);
            io_result(&out, |j| j.clone())
        });
        out
    }

    fn process(&mut self, req: &Json) -> Result<Json, HostIoError> {
        let args = spawn_args(req);
        let inner = &mut self.inner;
        let mut out = Ok(Json::Null);
        self.recorder.call(EffectKind::Process, "spawn", args, || {
            out = inner.process(req);
            io_result(&out, |j| j.clone())
        });
        out
    }

    fn args(&mut self) -> Vec<String> {
        let inner = &mut self.inner;
        let mut out = Vec::new();
        self.recorder.call(EffectKind::Args, "args", vec![], || {
            out = inner.args();
            Json::Array(out.iter().map(|a| Json::Str(a.clone())).collect())
        });
        out
    }

    fn env_var(&mut self, name: &str) -> Result<Option<String>, HostIoError> {
        let inner = &mut self.inner;
        let mut out = Ok(None);
        self.recorder.call(EffectKind::Env, "env_var", vec![Json::Str(name.into())], || {
            out = inner.env_var(name);
            io_result(&out, env_reply)
        });
        out
    }

    fn check_path_scope(&mut self, spec: &str, path: &str) -> String {
        self.inner.check_path_scope(spec, path)
    }

    fn check_env_scope(&mut self, spec: &str, name: &str) -> String {
        self.inner.check_env_scope(spec, name)
    }

    fn check_dial_scope(&mut self, spec: &str, host: &str) -> String {
        self.inner.check_dial_scope(spec, host)
    }
}

/// The exact JSON of an `env_var` answer: `null` (unset) or `{"some": v}`.
fn env_reply(v: &Option<String>) -> Json {
    match v {
        None => Json::Null,
        Some(s) => Json::obj().with("some", s.as_str()),
    }
}

/// A host that answers every recorded effect from a trace. Masked effects
/// (and runtime statistics, and live `ker.caps` scope probes) go to `live`.
/// On the first mismatch [`HostEnv::fatal_error`] reports the divergence so
/// evaluation aborts immediately instead of running on placeholder values.
pub struct ReplayHost<H: HostEnv> {
    pub live: H,
    pub replayer: Replayer,
    /// What the replayed run printed (its stdout, from the trace's replies).
    pub stdout: String,
    pub stderr: String,
    /// When `true`, verified `Stdout` and `Stderr` events are emitted directly
    /// to `live` as they happen so stdout and stderr interleave in exact
    /// recorded order.
    pub stream_output: bool,
}

impl<H: HostEnv> ReplayHost<H> {
    pub fn new(trace: Trace, live: H) -> Result<ReplayHost<H>, TraceError> {
        Ok(ReplayHost { live, replayer: Replayer::new(trace)?, stdout: String::new(), stderr: String::new(), stream_output: false })
    }

    /// Construct a replay host only if `policy.masked` matches `trace.masked`.
    pub fn with_policy(trace: Trace, policy: &TracePolicy, live: H) -> Result<ReplayHost<H>, TraceError> {
        trace.check_policy(policy)?;
        ReplayHost::new(trace, live)
    }

    pub fn finish(&self) -> Result<(), TraceError> {
        self.replayer.finish()
    }

    fn dir_binary(&mut self, handle: u64, path: &str, range: Option<(i64, i64)>) -> Result<Vec<u8>, HostIoError> {
        if self.replayer.is_masked(EffectKind::ReadFS) {
            return read_dir_binary(&mut self.live, handle & !MASKED_DIR_BIT, path, range);
        }
        let (op, args) = binary_read_call(handle, path, range);
        let failed = || HostIoError { kind: IoKind::Other, message: "replay mismatch".into() };
        match self.answer(EffectKind::ReadFS, op, args).as_ref().and_then(result_from) {
            Some(Ok(v)) => v.as_str().and_then(crate::host::hex_bytes).ok_or_else(failed),
            Some(Err(e)) => Err(e),
            None => Err(failed()),
        }
    }

    fn answer(&mut self, effect: EffectKind, op: &str, args: Vec<Json>) -> Option<Json> {
        self.replayer.call(effect, op, &args).ok()
    }
}

impl<H: HostEnv> HostEnv for ReplayHost<H> {
    fn println(&mut self, s: &str) {
        if self.replayer.is_masked(EffectKind::Stdout) {
            return self.live.println(s);
        }
        if self.answer(EffectKind::Stdout, "println", vec![Json::Str(s.into())]).is_some() {
            self.stdout.push_str(s);
            self.stdout.push('\n');
            if self.stream_output {
                self.live.println(s);
            }
        }
    }

    fn print(&mut self, s: &str) {
        if self.replayer.is_masked(EffectKind::Stdout) {
            return self.live.print(s);
        }
        if self.answer(EffectKind::Stdout, "print", vec![Json::Str(s.into())]).is_some() {
            self.stdout.push_str(s);
            if self.stream_output {
                self.live.print(s);
            }
        }
    }

    fn eprint(&mut self, s: &str) {
        if self.replayer.is_masked(EffectKind::Stderr) {
            return self.live.eprint(s);
        }
        if self.answer(EffectKind::Stderr, "eprint", vec![Json::Str(s.into())]).is_some() {
            self.stderr.push_str(s);
            if self.stream_output {
                self.live.eprint(s);
            }
        }
    }

    fn read_line(&mut self) -> Result<String, String> {
        if self.replayer.is_masked(EffectKind::Stdin) {
            return self.live.read_line();
        }
        match self.answer(EffectKind::Stdin, "read_line", vec![]) {
            Some(v) => match (v.get("ok").and_then(Json::as_str), v.get("trap").and_then(Json::as_str)) {
                (Some(l), _) => Ok(l.to_string()),
                (_, Some(t)) => Err(t.to_string()),
                _ => Err("replay: malformed read_line reply".into()),
            },
            None => Err(self.replayer.finish().err().map(|e| e.to_string()).unwrap_or_default()),
        }
    }

    fn bench_reset_stats(&mut self) {
        self.live.bench_reset_stats()
    }

    fn bench_report_stats(&mut self, label: &str, stats: &EvalStats) {
        self.live.bench_report_stats(label, stats)
    }

    fn read_file(&mut self, path: &str) -> Result<String, HostIoError> {
        if self.replayer.is_masked(EffectKind::ReadFS) {
            return self.live.read_file(path);
        }
        let failed = || HostIoError { kind: IoKind::Other, message: "replay mismatch".into() };
        match self.answer(EffectKind::ReadFS, "read_file", vec![Json::Str(path.into())]).as_ref().and_then(result_from) {
            Some(Ok(v)) => v.as_str().map(str::to_string).ok_or_else(failed),
            Some(Err(e)) => Err(e),
            None => Err(failed()),
        }
    }

    fn write_file(&mut self, path: &str, content: &str) -> Result<(), HostIoError> {
        if self.replayer.is_masked(EffectKind::WriteFS) {
            return self.live.write_file(path, content);
        }
        match self.answer(EffectKind::WriteFS, "write_file", vec![Json::Str(path.into()), Json::Str(content.into())]).as_ref().and_then(result_from) {
            Some(Ok(_)) => Ok(()),
            Some(Err(e)) => Err(e),
            None => Err(HostIoError { kind: IoKind::Other, message: "replay mismatch".into() }),
        }
    }

    fn open_read_dir(&mut self, path: &str) -> Result<u64, HostIoError> {
        if self.replayer.is_masked(EffectKind::ReadFS) {
            return self.live.open_read_dir(path).map(|h| h | MASKED_DIR_BIT);
        }
        let failed = || HostIoError { kind: IoKind::Other, message: "replay mismatch".into() };
        match self.answer(EffectKind::ReadFS, "DirOpenRead", vec![Json::Str(path.into())]).as_ref().and_then(result_from) {
            Some(Ok(v)) => v.as_i64().and_then(|n| u64::try_from(n).ok()).ok_or_else(failed),
            Some(Err(e)) => Err(e),
            None => Err(failed()),
        }
    }

    fn open_write_dir(&mut self, path: &str) -> Result<u64, HostIoError> {
        if self.replayer.is_masked(EffectKind::WriteFS) {
            return self.live.open_write_dir(path).map(|h| h | MASKED_DIR_BIT);
        }
        let failed = || HostIoError { kind: IoKind::Other, message: "replay mismatch".into() };
        match self.answer(EffectKind::WriteFS, "DirOpenWrite", vec![Json::Str(path.into())]).as_ref().and_then(result_from) {
            Some(Ok(v)) => v.as_i64().and_then(|n| u64::try_from(n).ok()).ok_or_else(failed),
            Some(Err(e)) => Err(e),
            None => Err(failed()),
        }
    }

    fn dir_read_text(&mut self, handle: u64, path: &str) -> Result<String, HostIoError> {
        if self.replayer.is_masked(EffectKind::ReadFS) {
            return self.live.dir_read_text(handle & !MASKED_DIR_BIT, path);
        }
        let failed = || HostIoError { kind: IoKind::Other, message: "replay mismatch".into() };
        match self.answer(EffectKind::ReadFS, "DirReadAt", vec![Json::Int(handle as i64), Json::Str(path.into())]).as_ref().and_then(result_from) {
            Some(Ok(v)) => v.as_str().map(str::to_string).ok_or_else(failed),
            Some(Err(e)) => Err(e),
            None => Err(failed()),
        }
    }

    fn dir_read_bytes(&mut self, handle: u64, path: &str) -> Result<Vec<u8>, HostIoError> {
        self.dir_binary(handle, path, None)
    }

    fn dir_read_range(&mut self, handle: u64, path: &str, offset: i64, len: i64) -> Result<Vec<u8>, HostIoError> {
        self.dir_binary(handle, path, Some((offset, len)))
    }

    fn dir_list_dir(&mut self, handle: u64, path: &str) -> Result<Vec<String>, HostIoError> {
        if self.replayer.is_masked(EffectKind::ReadFS) {
            return self.live.dir_list_dir(handle & !MASKED_DIR_BIT, path);
        }
        let failed = || HostIoError { kind: IoKind::Other, message: "replay mismatch".into() };
        match self.answer(EffectKind::ReadFS, "DirListAt", vec![Json::Int(handle as i64), Json::Str(path.into())]).as_ref().and_then(result_from) {
            Some(Ok(v)) => v
                .as_array()
                .and_then(|xs| xs.iter().map(|x| x.as_str().map(str::to_string)).collect::<Option<Vec<_>>>())
                .ok_or_else(failed),
            Some(Err(e)) => Err(e),
            None => Err(failed()),
        }
    }

    fn dir_write_text(&mut self, handle: u64, path: &str, content: &str) -> Result<(), HostIoError> {
        if self.replayer.is_masked(EffectKind::WriteFS) {
            return self.live.dir_write_text(handle & !MASKED_DIR_BIT, path, content);
        }
        match self
            .answer(EffectKind::WriteFS, "DirWriteAt", vec![Json::Int(handle as i64), Json::Str(path.into()), Json::Str(content.into())])
            .as_ref()
            .and_then(result_from)
        {
            Some(Ok(_)) => Ok(()),
            Some(Err(e)) => Err(e),
            None => Err(HostIoError { kind: IoKind::Other, message: "replay mismatch".into() }),
        }
    }

    fn dir_close(&mut self, handle: u64) {
        if handle & MASKED_DIR_BIT != 0 {
            self.live.dir_close(handle & !MASKED_DIR_BIT);
        }
    }

    fn now_ms(&mut self) -> i64 {
        if self.replayer.is_masked(EffectKind::Clock) {
            return self.live.now_ms();
        }
        self.answer(EffectKind::Clock, "now_ms", vec![]).and_then(|v| v.as_i64()).unwrap_or(0)
    }

    fn uniform(&mut self) -> f64 {
        if self.replayer.is_masked(EffectKind::Rand) {
            return self.live.uniform();
        }
        self.answer(EffectKind::Rand, "uniform", vec![]).as_ref().and_then(value_f64).unwrap_or(0.0)
    }

    fn rand_int(&mut self, lo: i64, hi: i64) -> i64 {
        if self.replayer.is_masked(EffectKind::Rand) {
            return self.live.rand_int(lo, hi);
        }
        self.answer(EffectKind::Rand, "rand_int", vec![Json::Int(lo), Json::Int(hi)]).and_then(|v| v.as_i64()).unwrap_or(lo)
    }

    fn net(&mut self, op: &str, args: &[Json]) -> Result<Json, HostIoError> {
        if self.replayer.is_masked(EffectKind::Net) {
            return self.live.net(op, args);
        }
        let failed = || HostIoError { kind: IoKind::Other, message: "replay mismatch".into() };
        self.answer(EffectKind::Net, op, args.to_vec()).as_ref().and_then(result_from).unwrap_or_else(|| Err(failed()))
    }

    fn process(&mut self, req: &Json) -> Result<Json, HostIoError> {
        if self.replayer.is_masked(EffectKind::Process) {
            return self.live.process(req);
        }
        let args = spawn_args(req);
        let failed = || HostIoError { kind: IoKind::Other, message: "replay mismatch".into() };
        self.answer(EffectKind::Process, "spawn", args).as_ref().and_then(result_from).unwrap_or_else(|| Err(failed()))
    }

    // A masked `Args` / `Env` fails closed (`E_REPLAY_MASKED` from the
    // replayer) instead of reading the replaying machine's arguments or
    // environment.
    fn args(&mut self) -> Vec<String> {
        self.answer(EffectKind::Args, "args", vec![])
            .and_then(|v| v.as_array().and_then(|xs| xs.iter().map(|x| x.as_str().map(str::to_string)).collect::<Option<Vec<_>>>()))
            .unwrap_or_default()
    }

    fn env_var(&mut self, name: &str) -> Result<Option<String>, HostIoError> {
        let failed = || HostIoError { kind: IoKind::Other, message: "replay mismatch".into() };
        match self.answer(EffectKind::Env, "env_var", vec![Json::Str(name.into())]).as_ref().and_then(result_from) {
            Some(Ok(Json::Null)) => Ok(None),
            Some(Ok(v)) => v.get("some").and_then(Json::as_str).map(|s| Some(s.to_string())).ok_or_else(failed),
            Some(Err(e)) => Err(e),
            None => Err(failed()),
        }
    }

    fn check_path_scope(&mut self, spec: &str, path: &str) -> String {
        self.live.check_path_scope(spec, path)
    }

    fn check_env_scope(&mut self, spec: &str, name: &str) -> String {
        self.live.check_env_scope(spec, name)
    }

    fn check_dial_scope(&mut self, spec: &str, host: &str) -> String {
        self.live.check_dial_scope(spec, host)
    }

    fn fatal_error(&self) -> Option<(&'static str, String)> {
        self.replayer.failure().map(|e| (e.code, e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Trace {
        let mut r = Recorder::new("sha256:prog", &TracePolicy::masking(&[EffectKind::Rand]));
        r.call(EffectKind::Stdout, "println", vec![Json::Str("hi \"there\"\n".into())], || Json::Null);
        r.call(EffectKind::Clock, "now_ms", vec![], || Json::Int(1_700_000_000_000));
        r.call(EffectKind::Rand, "uniform", vec![], || f64_value(0.5));
        r.call(EffectKind::Net, "request", vec![Json::Str("GET".into()), Json::Str("https://example.com".into())], || Json::obj().with("status", 200i64));
        r.call(EffectKind::Process, "spawn", vec![Json::Array(vec![Json::Str("/bin/echo".into())])], || Json::obj().with("status", 0i64));
        r.finish()
    }

    #[test]
    fn ndjson_and_json_round_trip_with_a_verified_digest() {
        let t = sample();
        assert_eq!(t.calls(), 4, "the masked Rand call is not recorded");
        let text = t.to_ndjson();
        assert_eq!(text.lines().count(), 1 + 8 + 1);
        assert_eq!(Trace::from_ndjson(&text).unwrap(), t);
        assert_eq!(Trace::from_json(&t.to_json()).unwrap(), t);
        assert_eq!(text, Trace::from_ndjson(&text).unwrap().to_ndjson(), "canonical");
        let tampered = text.replace("1700000000000", "1700000000001");
        assert_eq!(Trace::from_ndjson(&tampered).unwrap_err().code, "E_TRACE_DIGEST");
        let truncated: String = text.lines().take(5).map(|l| format!("{l}\n")).collect();
        assert_eq!(Trace::from_ndjson(&truncated).unwrap_err().code, "E_TRACE_DIGEST");
        assert_eq!(value_f64(&f64_value(0.1)), Some(0.1));

        // Floats anywhere in a call are stored as exact bits, NaN included,
        // and replay compares them the same way.
        let mut r = Recorder::new("p", &TracePolicy::record_all());
        r.call(EffectKind::Net, "send", vec![Json::Float(f64::NAN), Json::obj().with("x", 0.1)], || Json::Float(f64::INFINITY));
        let t = Trace::from_ndjson(&r.finish().to_ndjson()).unwrap();
        let mut rep = Replayer::new(t).unwrap();
        let v = rep.call(EffectKind::Net, "send", &[Json::Float(f64::NAN), Json::obj().with("x", 0.1)]).unwrap();
        assert_eq!(value_f64(&v), Some(f64::INFINITY));
        rep.finish().unwrap();
    }

    #[test]
    fn replay_is_strict() {
        let t = sample();
        let mut ok = Replayer::new(t.clone()).unwrap();
        ok.call(EffectKind::Stdout, "println", &[Json::Str("hi \"there\"\n".into())]).unwrap();
        assert_eq!(ok.call(EffectKind::Clock, "now_ms", &[]).unwrap(), Json::Int(1_700_000_000_000));
        assert_eq!(ok.call(EffectKind::Rand, "uniform", &[]).unwrap_err().code, "E_REPLAY_MASKED");

        let mut early = Replayer::new(t.clone()).unwrap();
        early.call(EffectKind::Stdout, "println", &[Json::Str("hi \"there\"\n".into())]).unwrap();
        let e = early.finish().unwrap_err();
        assert_eq!((e.code, e.seq), ("E_REPLAY_UNCONSUMED", Some(1)));

        let mut wrong = Replayer::new(t.clone()).unwrap();
        let e = wrong.call(EffectKind::Stdout, "println", &[Json::Str("bye".into())]).unwrap_err();
        assert_eq!((e.code, e.seq), ("E_REPLAY_MISMATCH", Some(0)));
        assert_eq!(wrong.finish().unwrap_err().code, "E_REPLAY_MISMATCH", "the first failure sticks");

        let mut full = Replayer::new(t).unwrap();
        full.call(EffectKind::Stdout, "println", &[Json::Str("hi \"there\"\n".into())]).unwrap();
        full.call(EffectKind::Clock, "now_ms", &[]).unwrap();
        full.call(EffectKind::Net, "request", &[Json::Str("GET".into()), Json::Str("https://example.com".into())]).unwrap();
        full.call(EffectKind::Process, "spawn", &[Json::Array(vec![Json::Str("/bin/echo".into())])]).unwrap();
        full.finish().unwrap();
        assert_eq!(full.call(EffectKind::Clock, "now_ms", &[]).unwrap_err().code, "E_REPLAY_MISMATCH", "past the end");
    }

    #[test]
    fn a_trace_may_not_answer_a_masked_effect() {
        // Forge a trace whose header masks Rand but which carries a Rand
        // answer, with a correct digest: it is still refused.
        let mut t = sample();
        t.events.push(Event::Call { seq: 4, effect: EffectKind::Rand, op: "uniform".into(), args: vec![] });
        t.events.push(Event::Reply { seq: 4, value: f64_value(0.0) });
        let text = t.to_ndjson();
        assert_eq!(Trace::from_ndjson(&text).unwrap_err().code, "E_REPLAY_MASKED");
        assert_eq!(Replayer::new(t).unwrap_err().code, "E_REPLAY_MASKED");
    }

    #[test]
    fn forged_caps_probe_in_trace_is_refused() {
        let mut r = Recorder::new("p", &TracePolicy::record_all());
        r.call(EffectKind::ReadFS, "read_file", vec![Json::Str(format!("{}dep\u{1}read\u{1}/tmp\u{1}/etc/passwd", CAPS_PROBE_MAGIC))], || Json::obj().with("ok", "/etc/passwd"));
        let t = r.finish();
        let text = t.to_ndjson();
        assert_eq!(Trace::from_ndjson(&text).unwrap_err().code, "E_REPLAY_MASKED");
        assert_eq!(Replayer::new(t).unwrap_err().code, "E_REPLAY_MASKED");
    }
}
