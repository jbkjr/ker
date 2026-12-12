//! `std::time`, `std::process` and `std::cli`.
//!
//! - **time**: [`Instant`] (milliseconds since the Unix epoch, UTC) and
//!   [`Duration`], with exact ISO-8601 / RFC 3339 formatting and parsing
//!   (proleptic Gregorian calendar, no leap seconds, years 0000-9999).
//! - **process**: a [`ProcessSpec`] is an argv vector, never a shell
//!   string. Running one needs a [`ProcessGrant`], which only a granted
//!   `Process` capability can mint, and the program must be on the grant's
//!   allowlist; a wall-clock timeout kills the child.
//! - **cli**: a declarative [`CliSpec`] of flags, options and positionals,
//!   parsed strictly (unknown flags and missing values are errors), with
//!   generated `--help`.

use std::collections::BTreeMap;
use std::fmt;
use std::time::Duration as StdDuration;

// ===========================================================================
// time
// ===========================================================================

/// A point in time: milliseconds since 1970-01-01T00:00:00Z.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Instant {
    pub unix_ms: i64,
}

/// A signed span of milliseconds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Duration {
    pub ms: i64,
}

impl Duration {
    pub fn ms(ms: i64) -> Duration {
        Duration { ms }
    }

    pub fn seconds(s: i64) -> Duration {
        Duration { ms: s * 1000 }
    }

    pub fn minutes(m: i64) -> Duration {
        Duration::seconds(m * 60)
    }

    pub fn hours(h: i64) -> Duration {
        Duration::minutes(h * 60)
    }

    pub fn days(d: i64) -> Duration {
        Duration::hours(d * 24)
    }

    /// `1h2m3.004s` style (`0s` for zero, `-` prefix when negative).
    pub fn display(&self) -> String {
        if self.ms == 0 {
            return "0s".into();
        }
        let neg = self.ms < 0;
        let mut ms = self.ms.unsigned_abs();
        let h = ms / 3_600_000;
        ms %= 3_600_000;
        let m = ms / 60_000;
        ms %= 60_000;
        let (s, frac) = (ms / 1000, ms % 1000);
        let mut out = String::new();
        if neg {
            out.push('-');
        }
        if h > 0 {
            out.push_str(&format!("{h}h"));
        }
        if m > 0 {
            out.push_str(&format!("{m}m"));
        }
        if s > 0 || frac > 0 {
            if frac > 0 {
                out.push_str(&format!("{s}.{frac:03}s"));
            } else {
                out.push_str(&format!("{s}s"));
            }
        }
        out
    }
}

impl Instant {
    pub fn from_unix_ms(unix_ms: i64) -> Instant {
        Instant { unix_ms }
    }

    /// The host clock (what the `Clock` effect answers).
    pub fn now() -> Instant {
        let ms = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as i64).unwrap_or(0);
        Instant { unix_ms: ms }
    }

    pub fn add(self, d: Duration) -> Instant {
        Instant { unix_ms: self.unix_ms + d.ms }
    }

    pub fn since(self, earlier: Instant) -> Duration {
        Duration { ms: self.unix_ms - earlier.unix_ms }
    }

    /// `YYYY-MM-DDTHH:MM:SS.mmmZ`.
    pub fn to_iso8601(self) -> String {
        format_iso8601(self.unix_ms)
    }

    pub fn parse_iso8601(s: &str) -> Result<Instant, TimeError> {
        parse_iso8601(s).map(Instant::from_unix_ms)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TimeError {
    pub message: String,
}

impl fmt::Display for TimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "error[E_TIME_PARSE]: {}", self.message)
    }
}

impl std::error::Error for TimeError {}

/// Days since 1970-01-01 of a proleptic Gregorian date (H. Hinnant).
pub fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// The `(year, month, day)` of a day count since 1970-01-01.
pub fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m, d)
}

fn days_in_month(y: i64, m: i64) -> i64 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        _ if (y % 4 == 0 && y % 100 != 0) || y % 400 == 0 => 29,
        _ => 28,
    }
}

/// `YYYY-MM-DDTHH:MM:SS.mmmZ` for a Unix millisecond timestamp.
pub fn format_iso8601(unix_ms: i64) -> String {
    let days = unix_ms.div_euclid(86_400_000);
    let rem = unix_ms.rem_euclid(86_400_000);
    let (y, mo, d) = civil_from_days(days);
    let (h, mi, s, ms) = (rem / 3_600_000, rem / 60_000 % 60, rem / 1000 % 60, rem % 1000);
    format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{s:02}.{ms:03}Z")
}

/// Parse an RFC 3339 timestamp (`2026-12-09T10:00:00Z`,
/// `2026-12-09T10:00:00.5-07:00`, or a bare date `2026-12-09`) to Unix
/// milliseconds. Fractions beyond milliseconds are truncated.
pub fn parse_iso8601(s: &str) -> Result<i64, TimeError> {
    let bad = |why: &str| TimeError { message: format!("`{s}`: {why}") };
    let b = s.as_bytes();
    let num = |from: usize, len: usize| -> Result<i64, TimeError> {
        let part = b.get(from..from + len).ok_or_else(|| bad("too short"))?;
        if !part.iter().all(u8::is_ascii_digit) {
            return Err(bad("expected digits"));
        }
        Ok(std::str::from_utf8(part).expect("digits").parse().expect("digits"))
    };
    let (y, mo, d) = (num(0, 4)?, num(5, 2)?, num(8, 2)?);
    if b.get(4) != Some(&b'-') || b.get(7) != Some(&b'-') {
        return Err(bad("expected YYYY-MM-DD"));
    }
    if !(1..=12).contains(&mo) || d < 1 || d > days_in_month(y, mo) {
        return Err(bad("no such date"));
    }
    let date_ms = days_from_civil(y, mo, d) * 86_400_000;
    if b.len() == 10 {
        return Ok(date_ms);
    }
    if !matches!(b.get(10), Some(b'T' | b't' | b' ')) || b.get(13) != Some(&b':') || b.get(16) != Some(&b':') {
        return Err(bad("expected THH:MM:SS"));
    }
    let (h, mi, sec) = (num(11, 2)?, num(14, 2)?, num(17, 2)?);
    if h > 23 || mi > 59 || sec > 59 {
        return Err(bad("time out of range"));
    }
    let mut i = 19;
    let mut frac_ms = 0;
    if b.get(i) == Some(&b'.') {
        i += 1;
        let start = i;
        while b.get(i).is_some_and(u8::is_ascii_digit) {
            i += 1;
        }
        if i == start {
            return Err(bad("empty fraction"));
        }
        let digits = &s[start..i.min(start + 3)];
        frac_ms = digits.parse::<i64>().expect("digits") * 10i64.pow(3 - digits.len() as u32);
    }
    let offset_ms = match b.get(i) {
        Some(b'Z' | b'z') if i + 1 == b.len() => 0,
        Some(sign @ (b'+' | b'-')) if i + 6 == b.len() && b[i + 3] == b':' => {
            let (oh, om) = (num(i + 1, 2)?, num(i + 4, 2)?);
            if oh > 23 || om > 59 {
                return Err(bad("offset out of range"));
            }
            let off = (oh * 60 + om) * 60_000;
            if *sign == b'+' {
                off
            } else {
                -off
            }
        }
        _ => return Err(bad("expected `Z` or a `+HH:MM` offset")),
    };
    Ok(date_ms + ((h * 60 + mi) * 60 + sec) * 1000 + frac_ms - offset_ms)
}

// ===========================================================================
// process
// ===========================================================================

/// A program run: an argv vector (never parsed by a shell).
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct ProcessSpec {
    /// The program, as an absolute path or a bare name looked up on `PATH`.
    pub program: String,
    pub args: Vec<String>,
    /// Variables set for the child. With `clear_env`, the only ones it sees.
    pub env: Vec<(String, String)>,
    pub clear_env: bool,
    pub cwd: Option<String>,
    /// Bytes written to the child's stdin.
    pub stdin: Vec<u8>,
}

impl ProcessSpec {
    pub fn new(program: &str) -> ProcessSpec {
        ProcessSpec { program: program.to_string(), ..ProcessSpec::default() }
    }

    pub fn arg(mut self, a: &str) -> ProcessSpec {
        self.args.push(a.to_string());
        self
    }

    pub fn args<S: AsRef<str>>(mut self, xs: &[S]) -> ProcessSpec {
        self.args.extend(xs.iter().map(|s| s.as_ref().to_string()));
        self
    }
}

/// Proof that the `Process` capability was granted, scoped to an allowlist
/// of programs. Only [`ProcessGrant::from_capabilities`] mints one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProcessGrant {
    allowed: Vec<String>,
}

impl ProcessGrant {
    /// A grant for `allowed` programs, when `granted` includes
    /// [`crate::pkg::caps::Capability::Process`].
    pub fn from_capabilities(granted: &[crate::pkg::caps::Capability], allowed: &[&str]) -> Result<ProcessGrant, ProcessError> {
        if !granted.contains(&crate::pkg::caps::Capability::Process) {
            return Err(ProcessError::new("E_CAPS_UNGRANTED", "running a program needs the `Process` capability"));
        }
        Ok(ProcessGrant { allowed: allowed.iter().map(|s| s.to_string()).collect() })
    }

    pub fn allows(&self, program: &str) -> bool {
        self.allowed.iter().any(|a| a == program)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProcessError {
    /// `E_CAPS_UNGRANTED`, `E_PROCESS_NOT_ALLOWED`, `E_PROCESS_SHELL`, `E_PROCESS_SPEC`, `E_PROCESS_SPAWN`, `E_PROCESS_TIMEOUT`.
    pub code: &'static str,
    pub message: String,
}

impl ProcessError {
    fn new(code: &'static str, message: impl Into<String>) -> ProcessError {
        ProcessError { code, message: message.into() }
    }
}

impl fmt::Display for ProcessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "error[{}]: {}", self.code, self.message)
    }
}

impl std::error::Error for ProcessError {}

/// Programs that interpret a string as code: an argv runner refuses them,
/// so no spec can smuggle a shell command line.
pub const SHELLS: &[&str] = &["sh", "bash", "zsh", "dash", "ksh", "fish", "csh", "tcsh", "cmd", "cmd.exe", "powershell", "pwsh", "env"];

fn base_name(p: &str) -> &str {
    p.rsplit('/').next().unwrap_or(p)
}

/// Check `spec` against `grant` without running it.
pub fn validate(spec: &ProcessSpec, grant: &ProcessGrant) -> Result<(), ProcessError> {
    let nul = |s: &str| s.contains('\0');
    if spec.program.is_empty() || nul(&spec.program) || spec.args.iter().any(|a| nul(a)) || spec.env.iter().any(|(k, v)| nul(k) || nul(v) || k.is_empty() || k.contains('=')) {
        return Err(ProcessError::new("E_PROCESS_SPEC", "empty program, NUL byte, or malformed environment variable"));
    }
    if SHELLS.contains(&base_name(&spec.program)) {
        return Err(ProcessError::new("E_PROCESS_SHELL", format!("`{}` interprets its arguments as code; run the program directly with an argv", spec.program)));
    }
    if !grant.allows(&spec.program) {
        return Err(ProcessError::new("E_PROCESS_NOT_ALLOWED", format!("`{}` is not on the Process grant's allowlist", spec.program)));
    }
    Ok(())
}

/// What a finished program returned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProcessOutput {
    /// `None` when a signal ended it.
    pub status: Option<i32>,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
}

/// Run `spec` under `grant`, killing it after `timeout`.
pub fn run(spec: &ProcessSpec, grant: &ProcessGrant, timeout: StdDuration) -> Result<ProcessOutput, ProcessError> {
    use std::io::{Read, Write};
    use std::process::{Command, Stdio};
    validate(spec, grant)?;
    let mut cmd = Command::new(&spec.program);
    cmd.args(&spec.args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    if spec.clear_env {
        cmd.env_clear();
    }
    for (k, v) in &spec.env {
        cmd.env(k, v);
    }
    if let Some(d) = &spec.cwd {
        cmd.current_dir(d);
    }
    let mut child = cmd.spawn().map_err(|e| ProcessError::new("E_PROCESS_SPAWN", format!("{}: {e}", spec.program)))?;
    let stdin_bytes = spec.stdin.clone();
    let mut stdin = child.stdin.take();
    let feeder = std::thread::spawn(move || {
        if let Some(s) = stdin.as_mut() {
            let _ = s.write_all(&stdin_bytes);
        }
    });
    let mut out_pipe = child.stdout.take().expect("piped stdout");
    let mut err_pipe = child.stderr.take().expect("piped stderr");
    let out_t = std::thread::spawn(move || {
        let mut b = Vec::new();
        let _ = out_pipe.read_to_end(&mut b);
        b
    });
    let err_t = std::thread::spawn(move || {
        let mut b = Vec::new();
        let _ = err_pipe.read_to_end(&mut b);
        b
    });
    let start = std::time::Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) if start.elapsed() >= timeout => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = feeder.join();
                return Err(ProcessError::new("E_PROCESS_TIMEOUT", format!("`{}` ran longer than {} ms and was killed", spec.program, timeout.as_millis())));
            }
            Ok(None) => std::thread::sleep(StdDuration::from_millis(5)),
            Err(e) => return Err(ProcessError::new("E_PROCESS_SPAWN", e.to_string())),
        }
    };
    let _ = feeder.join();
    Ok(ProcessOutput { status: status.code(), stdout: out_t.join().unwrap_or_default(), stderr: err_t.join().unwrap_or_default() })
}

// ===========================================================================
// cli
// ===========================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArgKind {
    /// `--name` / `-n`, no value.
    Flag,
    /// `--name VALUE`, `--name=VALUE`, `-n VALUE`; may repeat when `multiple`.
    Option { default: Option<String>, required: bool, multiple: bool },
    /// A positional argument, in declaration order.
    Positional { required: bool },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArgSpec {
    pub name: String,
    pub short: Option<char>,
    pub help: String,
    pub kind: ArgKind,
}

impl ArgSpec {
    pub fn flag(name: &str, short: Option<char>, help: &str) -> ArgSpec {
        ArgSpec { name: name.into(), short, help: help.into(), kind: ArgKind::Flag }
    }

    pub fn option(name: &str, short: Option<char>, help: &str, default: Option<&str>) -> ArgSpec {
        ArgSpec { name: name.into(), short, help: help.into(), kind: ArgKind::Option { default: default.map(Into::into), required: false, multiple: false } }
    }

    pub fn positional(name: &str, help: &str, required: bool) -> ArgSpec {
        ArgSpec { name: name.into(), short: None, help: help.into(), kind: ArgKind::Positional { required } }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CliSpec {
    pub name: String,
    pub about: String,
    pub version: Option<String>,
    pub args: Vec<ArgSpec>,
}

#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Matches {
    pub flags: Vec<String>,
    pub values: BTreeMap<String, Vec<String>>,
    /// Positionals beyond the declared ones, after `--`.
    pub rest: Vec<String>,
}

impl Matches {
    pub fn flag(&self, name: &str) -> bool {
        self.flags.iter().any(|f| f == name)
    }

    pub fn value(&self, name: &str) -> Option<&str> {
        self.values.get(name).and_then(|v| v.last()).map(String::as_str)
    }

    pub fn values(&self, name: &str) -> &[String] {
        self.values.get(name).map_or(&[], Vec::as_slice)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CliOutcome {
    Matches(Matches),
    /// `--help` / `-h`: print this and exit 0.
    Help(String),
    /// `--version`.
    Version(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CliError {
    /// `E_CLI_UNKNOWN`, `E_CLI_MISSING_VALUE`, `E_CLI_MISSING`, `E_CLI_EXTRA`, `E_CLI_REPEAT`, `E_CLI_SPEC`.
    pub code: &'static str,
    pub message: String,
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "error[{}]: {}", self.code, self.message)
    }
}

impl std::error::Error for CliError {}

fn cli_err(code: &'static str, message: impl Into<String>) -> CliError {
    CliError { code, message: message.into() }
}

impl CliSpec {
    pub fn new(name: &str, about: &str) -> CliSpec {
        CliSpec { name: name.into(), about: about.into(), version: None, args: Vec::new() }
    }

    pub fn arg(mut self, a: ArgSpec) -> CliSpec {
        self.args.push(a);
        self
    }

    fn check(&self) -> Result<(), CliError> {
        let mut names = std::collections::BTreeSet::new();
        let mut shorts = std::collections::BTreeSet::new();
        for a in &self.args {
            if a.name.is_empty() || a.name.starts_with('-') || !names.insert(a.name.as_str()) || matches!(a.name.as_str(), "help" | "version") {
                return Err(cli_err("E_CLI_SPEC", format!("argument name `{}` is empty, reserved, flag-shaped or repeated", a.name)));
            }
            if let Some(s) = a.short {
                if s == 'h' || !s.is_ascii_alphanumeric() || !shorts.insert(s) {
                    return Err(cli_err("E_CLI_SPEC", format!("short flag `-{s}` is reserved, invalid or repeated")));
                }
            }
        }
        Ok(())
    }

    /// `--help` text.
    pub fn help(&self) -> String {
        let pos: Vec<&ArgSpec> = self.args.iter().filter(|a| matches!(a.kind, ArgKind::Positional { .. })).collect();
        let mut usage = format!("usage: {} [OPTIONS]", self.name);
        for p in &pos {
            let req = matches!(p.kind, ArgKind::Positional { required: true });
            usage.push_str(&if req { format!(" <{}>", p.name) } else { format!(" [{}]", p.name) });
        }
        let mut out = format!("{} - {}\n\n{}\n", self.name, self.about, usage);
        if !pos.is_empty() {
            out.push_str("\narguments:\n");
            for p in &pos {
                out.push_str(&format!("  {:<22} {}\n", p.name, p.help));
            }
        }
        out.push_str("\noptions:\n");
        let mut rows: Vec<(String, String)> = Vec::new();
        for a in &self.args {
            let short = a.short.map(|s| format!("-{s}, ")).unwrap_or_default();
            match &a.kind {
                ArgKind::Flag => rows.push((format!("{short}--{}", a.name), a.help.clone())),
                ArgKind::Option { default, required, multiple } => {
                    let mut h = a.help.clone();
                    if let Some(d) = default {
                        h.push_str(&format!(" [default: {d}]"));
                    }
                    if *required {
                        h.push_str(" (required)");
                    }
                    if *multiple {
                        h.push_str(" (repeatable)");
                    }
                    rows.push((format!("{short}--{} <{}>", a.name, a.name.to_uppercase()), h));
                }
                ArgKind::Positional { .. } => {}
            }
        }
        rows.push(("-h, --help".into(), "print this help".into()));
        if self.version.is_some() {
            rows.push(("--version".into(), "print the version".into()));
        }
        for (l, r) in rows {
            out.push_str(&format!("  {l:<22} {r}\n"));
        }
        out
    }

    /// Parse `argv` (without the program name).
    pub fn parse<S: AsRef<str>>(&self, argv: &[S]) -> Result<CliOutcome, CliError> {
        self.check()?;
        let mut m = Matches::default();
        let mut positionals: Vec<String> = Vec::new();
        let mut i = 0;
        // Only the suffix after `--` may supply undeclared positionals.
        let mut after_separator = 0;
        let lookup_long = |n: &str| self.args.iter().find(|a| a.name == n && !matches!(a.kind, ArgKind::Positional { .. }));
        let lookup_short = |c: char| self.args.iter().find(|a| a.short == Some(c));
        while i < argv.len() {
            let a = argv[i].as_ref();
            i += 1;
            if after_separator > 0 || a == "-" || !a.starts_with('-') {
                positionals.push(a.to_string());
                continue;
            }
            if a == "--" {
                after_separator = argv.len() - i;
                continue;
            }
            if a == "--help" || a == "-h" {
                return Ok(CliOutcome::Help(self.help()));
            }
            if a == "--version" {
                if let Some(v) = &self.version {
                    return Ok(CliOutcome::Version(format!("{} {}", self.name, v)));
                }
            }
            let (spec, inline) = if let Some(long) = a.strip_prefix("--") {
                let (n, v) = match long.split_once('=') {
                    Some((n, v)) => (n, Some(v.to_string())),
                    None => (long, None),
                };
                (lookup_long(n).ok_or_else(|| cli_err("E_CLI_UNKNOWN", format!("unknown option `--{n}`")))?, v)
            } else {
                let mut cs = a[1..].chars();
                let c = cs.next().expect("non-empty after `-`");
                let rest: String = cs.collect();
                let spec = lookup_short(c).ok_or_else(|| cli_err("E_CLI_UNKNOWN", format!("unknown option `-{c}`")))?;
                (spec, if rest.is_empty() { None } else { Some(rest) })
            };
            match &spec.kind {
                ArgKind::Flag => {
                    if inline.is_some() {
                        return Err(cli_err("E_CLI_UNKNOWN", format!("`--{}` takes no value", spec.name)));
                    }
                    if m.flag(&spec.name) {
                        return Err(cli_err("E_CLI_REPEAT", format!("`--{}` given twice", spec.name)));
                    }
                    m.flags.push(spec.name.clone());
                }
                ArgKind::Option { multiple, .. } => {
                    let v = match inline {
                        Some(v) => v,
                        None => {
                            let v = argv.get(i).map(|s| s.as_ref().to_string()).ok_or_else(|| cli_err("E_CLI_MISSING_VALUE", format!("`--{}` needs a value", spec.name)))?;
                            i += 1;
                            v
                        }
                    };
                    let slot = m.values.entry(spec.name.clone()).or_default();
                    if !slot.is_empty() && !multiple {
                        return Err(cli_err("E_CLI_REPEAT", format!("`--{}` given twice", spec.name)));
                    }
                    slot.push(v);
                }
                ArgKind::Positional { .. } => unreachable!("positionals are not looked up by name"),
            }
        }
        let mut pos = positionals.into_iter();
        for a in &self.args {
            match &a.kind {
                ArgKind::Positional { required } => match pos.next() {
                    Some(v) => {
                        m.values.insert(a.name.clone(), vec![v]);
                    }
                    None if *required => return Err(cli_err("E_CLI_MISSING", format!("missing <{}>", a.name))),
                    None => {}
                },
                ArgKind::Option { default, required, .. } if !m.values.contains_key(&a.name) => {
                    if *required {
                        return Err(cli_err("E_CLI_MISSING", format!("`--{}` is required", a.name)));
                    }
                    if let Some(d) = default {
                        m.values.insert(a.name.clone(), vec![d.clone()]);
                    }
                }
                _ => {}
            }
        }
        m.rest = pos.collect();
        if m.rest.len() > after_separator {
            return Err(cli_err("E_CLI_EXTRA", format!("unexpected argument `{}`", m.rest[0])));
        }
        Ok(CliOutcome::Matches(m))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pkg::caps::Capability;

    #[test]
    fn iso8601_round_trips_and_validates() {
        assert_eq!(format_iso8601(0), "1970-01-01T00:00:00.000Z");
        assert_eq!(format_iso8601(-1), "1969-12-31T23:59:59.999Z");
        assert_eq!(format_iso8601(951_782_400_000), "2000-02-29T00:00:00.000Z");
        assert_eq!(parse_iso8601("2026-12-09T10:30:00Z").unwrap(), 1_796_812_200_000);
        assert_eq!(parse_iso8601("2026-12-09T03:30:00-07:00").unwrap(), parse_iso8601("2026-12-09T10:30:00Z").unwrap());
        assert_eq!(parse_iso8601("2026-12-09T10:30:00.123456Z").unwrap() % 1000, 123);
        assert_eq!(parse_iso8601("2026-12-09").unwrap(), days_from_civil(2026, 12, 9) * 86_400_000);
        for bad in ["2026-02-29", "2026-13-01", "2026-12-09T24:00:00Z", "2026-12-09T10:30:00", "2026-12-09T10:30:00+7", "26-12-09", "2026-12-09T10:30:00.Z"] {
            assert!(parse_iso8601(bad).is_err(), "{bad}");
        }
        for ms in [-62_135_596_800_000i64, -1, 0, 1, 1_796_812_200_123, 253_402_300_799_999] {
            assert_eq!(parse_iso8601(&format_iso8601(ms)).unwrap(), ms);
        }
        for z in -800_000..800_000i64 {
            if z % 997 == 0 {
                let (y, m, d) = civil_from_days(z);
                assert_eq!(days_from_civil(y, m, d), z);
            }
        }
        assert_eq!(Duration::ms(3_723_004).display(), "1h2m3.004s");
        assert_eq!(Duration::seconds(-90).display(), "-1m30s");
        assert_eq!(Instant::from_unix_ms(5).add(Duration::seconds(1)).since(Instant::from_unix_ms(5)), Duration::ms(1000));
    }

    #[test]
    fn process_needs_the_capability_an_allowlist_and_no_shell() {
        assert_eq!(ProcessGrant::from_capabilities(&[Capability::Clock], &["echo"]).unwrap_err().code, "E_CAPS_UNGRANTED");
        let g = ProcessGrant::from_capabilities(&[Capability::Process], &["/bin/echo", "/bin/sh", "/bin/sleep", "/bin/cat"]).unwrap();
        assert_eq!(validate(&ProcessSpec::new("/bin/sh").arg("-c").arg("id"), &g).unwrap_err().code, "E_PROCESS_SHELL");
        assert_eq!(validate(&ProcessSpec::new("/usr/bin/id"), &g).unwrap_err().code, "E_PROCESS_NOT_ALLOWED");
        assert_eq!(validate(&ProcessSpec::new("/bin/echo").arg("a\0b"), &g).unwrap_err().code, "E_PROCESS_SPEC");
        let out = run(&ProcessSpec::new("/bin/echo").args(&["hello", "$(id)", "; rm -rf /"]), &g, StdDuration::from_secs(10)).unwrap();
        assert_eq!((out.status, String::from_utf8_lossy(&out.stdout).to_string()), (Some(0), "hello $(id) ; rm -rf /\n".to_string()));
        let cat = run(&ProcessSpec { stdin: b"piped".to_vec(), ..ProcessSpec::new("/bin/cat") }, &g, StdDuration::from_secs(10)).unwrap();
        assert_eq!(cat.stdout, b"piped");
        let e = run(&ProcessSpec::new("/bin/sleep").arg("5"), &g, StdDuration::from_millis(100)).unwrap_err();
        assert_eq!(e.code, "E_PROCESS_TIMEOUT");
    }

    fn spec() -> CliSpec {
        let mut s = CliSpec::new("tool", "does things")
            .arg(ArgSpec::flag("verbose", Some('v'), "say more"))
            .arg(ArgSpec::option("out", Some('o'), "output file", Some("a.out")))
            .arg(ArgSpec { name: "tag".into(), short: Some('t'), help: "a tag".into(), kind: ArgKind::Option { default: None, required: false, multiple: true } })
            .arg(ArgSpec::positional("input", "input file", true))
            .arg(ArgSpec::positional("extra", "extra file", false));
        s.version = Some("1.2.3".into());
        s
    }

    fn matches(argv: &[&str]) -> Matches {
        match spec().parse(argv).unwrap() {
            CliOutcome::Matches(m) => m,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn cli_only_accepts_surplus_positionals_after_the_separator() {
        for argv in [&["a", "b", "c", "--"][..], &["a", "-v", "b", "c", "--", "d"]] {
            let err = spec().parse(argv).unwrap_err();
            assert_eq!(err.code, "E_CLI_EXTRA");
            assert_eq!(err.message, "unexpected argument `c`");
        }
        let m = matches(&["a", "--", "-b", "c", "--"]);
        assert_eq!(m.value("extra"), Some("-b"));
        assert_eq!(m.rest, ["c", "--"]);
    }

    #[test]
    fn cli_parses_strictly() {
        let m = matches(&["-v", "--out=x.bin", "-t", "a", "--tag", "b", "in.txt"]);
        assert!(m.flag("verbose"));
        assert_eq!((m.value("out"), m.values("tag"), m.value("input"), m.value("extra")), (Some("x.bin"), &["a".to_string(), "b".to_string()][..], Some("in.txt"), None));
        let m = matches(&["in", "-ofile", "more"]);
        assert_eq!((m.value("out"), m.value("extra")), (Some("file"), Some("more")));
        assert_eq!(matches(&["in"]).value("out"), Some("a.out"), "default");
        assert_eq!(matches(&["in", "e", "--", "-x", "--y"]).rest, vec!["-x".to_string(), "--y".to_string()]);
        let err = |argv: &[&str]| spec().parse(argv).unwrap_err().code;
        assert_eq!(err(&["--nope", "in"]), "E_CLI_UNKNOWN");
        assert_eq!(err(&["in", "--out"]), "E_CLI_MISSING_VALUE");
        assert_eq!(err(&[]), "E_CLI_MISSING");
        assert_eq!(err(&["a", "b", "c"]), "E_CLI_EXTRA");
        assert_eq!(err(&["-v", "-v", "in"]), "E_CLI_REPEAT");
        assert_eq!(err(&["--verbose=1", "in"]), "E_CLI_UNKNOWN");
        match spec().parse(&["--help"]).unwrap() {
            CliOutcome::Help(h) => {
                assert!(h.starts_with("tool - does things\n\nusage: tool [OPTIONS] <input> [extra]\n"), "{h}");
                assert!(h.contains("-o, --out <OUT>") && h.contains("[default: a.out]") && h.contains("(repeatable)") && h.contains("-h, --help"));
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(spec().parse(&["--version"]).unwrap(), CliOutcome::Version("tool 1.2.3".into()));
        let dup = CliSpec::new("x", "y").arg(ArgSpec::flag("a", Some('a'), "")).arg(ArgSpec::flag("b", Some('a'), ""));
        assert_eq!(dup.parse(&[] as &[&str]).unwrap_err().code, "E_CLI_SPEC");
    }
}
