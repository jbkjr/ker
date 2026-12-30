//! Development-only target that prints the three termination-pass answers
//! (`M`, `J`, `S`) for one `.ker` file or a package directory (`ker.toml`).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

#[global_allocator]
static ALLOC: ker::alloc_meter::Counting = ker::alloc_meter::Counting;

use ker::driver::{self, Checked};
use ker::pkg::kiface::BuildCoordinator;
use ker::pkg::manifest::MANIFEST_FILE;
use ker::span::{SourceId, SourceMap};
use ker::termination::{self, CheckResult};

fn code_heading(code: &str) -> String {
    code.trim_start_matches("E_")
        .trim_start_matches("W_")
        .trim_start_matches("H_")
        .trim_start_matches("I_")
        .replace('_', " ")
}

fn headings(c: &Checked) -> String {
    c.errors().map(|d| code_heading(&d.code)).collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>().join("|")
}

fn print_pass_result(tag: &str, res: &CheckResult, sources: &SourceMap, show_files: bool) {
    if res.is_unsupported() {
        println!("{tag} unsupported");
        for u in &res.unsupported {
            println!("{tag}-UNSUPPORTED {} {}", u.kind, u.line);
        }
    } else if !res.objections.is_empty() {
        println!("{tag} objection");
        let loc = |src: SourceId, line: usize| {
            if show_files { format!("{}:{line}", sources.get(src).name) } else { line.to_string() }
        };
        for o in &res.objections {
            println!(
                "{tag}-OBJECTION {} {} {} {}",
                o.owner_name(),
                loc(o.owner_source, o.owner_line),
                o.seed.kind.as_str(),
                loc(o.seed.source, o.seed_line)
            );
        }
    } else {
        println!("{tag} accepted");
    }
}

struct TempTarget(PathBuf);

impl Drop for TempTarget {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

enum CheckOutcome {
    Checked(Box<Checked>),
    Refused(String),
    IoError(String),
}

fn check_target(path: &Path, target: Option<&Path>, labels_off: bool) -> CheckOutcome {
    if let Some(t) = target {
        let mut coord = BuildCoordinator::new(t);
        coord.root_mode.labels_off = labels_off;
        match coord.check_root(path) {
            Ok((_, c, _)) => CheckOutcome::Checked(Box::new(c)),
            Err(e) if e.code == "E_IO" => CheckOutcome::IoError(e.to_string()),
            Err(e) => CheckOutcome::Refused(code_heading(e.code)),
        }
    } else {
        match driver::load_path(path) {
            Ok(f) => CheckOutcome::Checked(Box::new(if labels_off {
                driver::check_labels_off(f)
            } else {
                driver::check(f)
            })),
            Err(e) => CheckOutcome::IoError(e),
        }
    }
}

fn run() -> i32 {
    let Some(path_str) = std::env::args().nth(1) else {
        eprintln!("usage: term_answers <file.ker|package_dir>");
        return 2;
    };
    let path = Path::new(&path_str);
    let tmp = if path.is_dir() {
        if !path.join(MANIFEST_FILE).is_file() {
            eprintln!("error: `{}` is a directory without a {}", path.display(), MANIFEST_FILE);
            return 2;
        }
        let dir = std::env::temp_dir().join(format!("ker-term-answers-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        Some(TempTarget(dir))
    } else {
        None
    };
    let target = tmp.as_ref().map(|t| t.0.as_path());
    let show_files = target.is_some();

    // M: standard inference and backend checks.
    match check_target(path, target, false) {
        CheckOutcome::Checked(mut cm) => {
            driver::check_backend(&mut cm);
            if cm.ok() {
                println!("M ok");
                let j = termination::check(&cm.resolved, &cm.typed, &cm.sources, false);
                print_pass_result("J", &j, &cm.sources, show_files);
            } else {
                println!("M refused {}", headings(&cm));
                println!("J skipped");
            }
        }
        CheckOutcome::Refused(h) => {
            println!("M refused {h}");
            println!("J skipped");
        }
        CheckOutcome::IoError(e) => {
            eprintln!("{e}");
            return 2;
        }
    }

    // S: inference with Diverge labels omitted from effect rows, the pass, then backend checks.
    match check_target(path, target, true) {
        CheckOutcome::Checked(mut cs) => {
            if cs.ok() {
                let skip_s = matches!(
                    std::env::var("KER_TERM_SKIP").as_deref(),
                    Ok(v) if !v.is_empty() && v != "0"
                );
                if skip_s {
                    driver::check_backend(&mut cs);
                    println!("S skipped");
                } else {
                    let (s, run) =
                        termination::check_with_units(&cs.resolved, &cs.typed, &cs.sources, true);
                    if std::env::var_os("KER_TERM_UNITS").is_some() {
                        eprintln!(
                            "S-UNITS nodes={} limit={} units={}",
                            run.type_nodes, run.limit, run.used
                        );
                        eprintln!(
                            "S-BYTES requested={} peak={} limit_requested={} limit_peak={}",
                            run.requested, run.peak, run.limit_requested, run.limit_peak
                        );
                    }
                    if !s.is_unsupported() && !s.objections.is_empty() {
                        print_pass_result("S", &s, &cs.sources, show_files);
                    } else {
                        driver::check_backend(&mut cs);
                        if cs.ok() {
                            print_pass_result("S", &s, &cs.sources, show_files);
                        } else {
                            println!("S refused {}", headings(&cs));
                        }
                    }
                }
            } else {
                driver::check_backend(&mut cs);
                println!("S refused {}", headings(&cs));
            }
        }
        CheckOutcome::Refused(h) => println!("S refused {h}"),
        CheckOutcome::IoError(e) => {
            eprintln!("{e}");
            return 2;
        }
    }
    0
}

const STACK_BYTES: usize = 256 * 1024 * 1024;

fn main() {
    let code = std::thread::Builder::new()
        .name("term_answers".into())
        .stack_size(STACK_BYTES)
        .spawn(run)
        .expect("spawn the term_answers thread")
        .join()
        .unwrap_or(101);
    std::process::exit(code);
}
