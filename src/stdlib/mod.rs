//! The v0.6 standard library modules.
//!
//! Each module has two halves:
//!
//! - a **pure-Ker source** (`ker/<name>.ker`, embedded here with
//!   `include_str!`), self-contained and carrying its own `test` blocks, which
//!   the compiler can load as `std::<name>` ([`module`], [`MODULES`]);
//! - a **host-side Rust twin** (`bigint`, `regex`, ...) with the same
//!   semantics, for the toolchain itself (`ker` subcommands, the package
//!   manager, the trace engine) and as the parity oracle the pure-Ker code is
//!   tested against.
//!
//! Wiring `use std::bigint` into the resolver is Wave 6-2's job; this module
//! only exposes the sources and a way to check and test them
//! ([`check_module`], [`test_module`]).

#[cfg(test)]
pub mod arena;
pub mod bigint;
#[cfg(test)]
pub mod bytes_pack;
#[cfg(test)]
pub mod csv;
pub mod json_codec;
#[cfg(test)]
pub mod regex;
#[cfg(test)]
pub mod time_proc_cli;

use crate::driver::{self, Checked};

/// One embedded pure-Ker standard-library module.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StdModule {
    /// The path user code imports (`std::bigint`).
    pub path: &'static str,
    /// The file name it is checked under (`std/bigint.ker`).
    pub file: &'static str,
    /// The module source.
    pub source: &'static str,
    /// Effects its public functions may perform (empty: pure).
    pub effects: &'static [&'static str],
    /// One line for `ker doc` and the registry listing.
    pub summary: &'static str,
}

/// Every embedded module, by import path.
pub const MODULES: &[StdModule] = &[
    StdModule { path: "std::bigint", file: "std/bigint.ker", source: include_str!("ker/bigint.ker"), effects: &[], summary: "arbitrary-precision integers: add, sub, mul, div_rem, pow, gcd, compare, sort_numeric, decimal and hex" },
    StdModule { path: "std::regex", file: "std/regex.ker", source: include_str!("ker/regex.ker"), effects: &[], summary: "linear-time Thompson-NFA regular expressions: compile, is_match, find, find_all, captures, replace_all" },
    StdModule { path: "std::arena", file: "std/arena.ker", source: include_str!("ker/arena.ker"), effects: &[], summary: "Arena[T] with typed Id[T] handles for graphs and cyclic structures" },
    StdModule { path: "std::csv", file: "std/csv.ker", source: include_str!("ker/csv.ker"), effects: &[], summary: "RFC 4180 CSV parsing, writing and streaming folds" },
    StdModule { path: "std::json", file: "std/json.ker", source: include_str!("ker/json.ker"), effects: &[], summary: "RFC 8259 JSON values: parse, format, typed field decoding" },
    StdModule { path: "std::bytes", file: "std/bytes.ker", source: include_str!("ker/bytes.ker"), effects: &[], summary: "bounds-checked packing of I8..U64 in big and little endian" },
    StdModule { path: "std::fs", file: "std/fs.ker", source: include_str!("ker/fs.ker"), effects: &["ReadFS", "WriteFS"], summary: "path helpers and typed-error file reads and writes over ReadFS / WriteFS" },
    StdModule { path: "std::time", file: "std/time.ker", source: include_str!("ker/time.ker"), effects: &["Clock"], summary: "instants, durations and ISO-8601 UTC formatting and parsing" },
    StdModule { path: "std::process", file: "std/process.ker", source: include_str!("ker/process.ker"), effects: &[], summary: "capability-gated argv-only process specifications (no shell)" },
    StdModule { path: "std::cli", file: "std/cli.ker", source: include_str!("ker/cli.ker"), effects: &["Args", "Env"], summary: "declarative command-line parsing and --help (parse_args, with_args, with_env)" },
];

/// The module imported as `path` (`std::bigint`), or a bare name (`bigint`).
pub fn module(path: &str) -> Option<&'static StdModule> {
    MODULES.iter().find(|m| m.path == path || m.path.strip_prefix("std::") == Some(path))
}

/// Type-check a module's source on its own.
pub fn check_module(m: &StdModule) -> Checked {
    driver::check_str(m.file, m.source)
}

/// Run a module's own `test` blocks on the reference evaluator. `Err` when
/// it does not check or lower.
pub fn test_module(m: &StdModule, seed: u64, samples: u32) -> Result<crate::proptest::TestReport, String> {
    let c = check_module(m);
    if !c.ok() {
        return Err(c.render());
    }
    let p = crate::lower::lower_program(&c).map_err(|d| d.iter().map(|d| d.render(&c.sources)).collect::<Vec<_>>().join("\n"))?;
    let opts = crate::proptest::TestOptions { seed, samples, file: Some(m.file.to_string()), prop_param_names: crate::eval::prop_param_names(&c), ..crate::proptest::TestOptions::default() };
    Ok(crate::proptest::run_tests(&p, &opts))
}

/// Run `main_src` (a `fn main() ! Console { ... }` and any helpers) appended
/// to a module's source, returning what it printed: the parity tests drive
/// the pure-Ker module this way.
pub fn run_with_module(m: &StdModule, main_src: &str) -> Result<String, String> {
    let src = format!("{}\n{}\n", m.source, main_src);
    let c = driver::check_str(m.file, &src);
    if !c.ok() {
        return Err(c.render());
    }
    let p = crate::lower::lower_program(&c).map_err(|d| d.iter().map(|d| d.render(&c.sources)).collect::<Vec<_>>().join("\n"))?;
    let mut host = crate::eval::CaptureHost::new();
    crate::eval::run_main_with(&p, &mut host).map_err(|e| e.to_string())?;
    Ok(host.stdout)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_paths_are_unique_and_resolvable() {
        let mut seen = std::collections::BTreeSet::new();
        for m in MODULES {
            assert!(seen.insert(m.path), "duplicate {}", m.path);
            assert_eq!(module(m.path).map(|x| x.path), Some(m.path));
            assert!(m.file.starts_with("std/") && m.file.ends_with(".ker"));
        }
        for name in ["bigint", "regex", "arena", "csv", "json", "bytes", "fs", "time", "process", "cli"] {
            assert!(module(name).is_some(), "{name}");
        }
    }

    #[test]
    fn every_module_checks_and_passes_its_own_tests() {
        for m in MODULES {
            let report = test_module(m, 42, 50).unwrap_or_else(|e| panic!("{} does not check:\n{}", m.path, e));
            assert!(report.setup_error.is_none(), "{}: setup failed", m.path);
            assert!(!report.outcomes.is_empty(), "{} has no tests", m.path);
            assert!(report.ok(), "{}: {} test(s) failed", m.path, report.failed());
        }
    }

    #[test]
    fn regex_oracle_is_linear_on_catastrophic_patterns() {
        use std::time::{Duration, Instant};
        let hay = "a".repeat(50_000);
        for pat in ["(a+)+b", "(a|aa)*c", "(a*)*b"] {
            let re = regex::Regex::new(pat).unwrap();
            let t = Instant::now();
            assert!(!re.is_match(&hay));
            let took = t.elapsed();
            let limit = if cfg!(debug_assertions) { Duration::from_millis(500) } else { Duration::from_millis(50) };
            assert!(took < limit, "{pat} on 50k a's took {took:?}");
        }
        let re = regex::Regex::new(r"(\w+)@(\w+)\.com").unwrap();
        let hay2 = "mail ada@example.com now";
        let caps = re.captures(hay2).unwrap();
        assert_eq!((caps.text(hay2, 1), caps.text(hay2, 2)), (Some("ada"), Some("example")));
    }
}
