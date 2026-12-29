//! Development-only target that prints the three termination-pass answers
//! (`M`, `J`, `S`) for one `.ker` file.

use std::collections::BTreeSet;
use std::path::Path;

use ker::driver::{self, Checked};
use ker::termination::{self, CheckResult};

fn headings(c: &Checked) -> String {
    let mut hs: BTreeSet<String> = BTreeSet::new();
    for d in c.errors() {
        let trimmed = d
            .code
            .trim_start_matches("E_")
            .trim_start_matches("W_")
            .trim_start_matches("H_")
            .trim_start_matches("I_");
        hs.insert(trimmed.replace('_', " "));
    }
    hs.into_iter().collect::<Vec<_>>().join("|")
}

fn print_pass_result(tag: &str, res: &CheckResult) {
    if res.is_unsupported() {
        println!("{tag} unsupported");
        for u in &res.unsupported {
            println!("{tag}-UNSUPPORTED {} {}", u.kind, u.line);
        }
    } else if !res.objections.is_empty() {
        println!("{tag} objection");
        for o in &res.objections {
            println!(
                "{tag}-OBJECTION {} {} {} {}",
                o.owner_name(),
                o.owner_line,
                o.seed.kind.as_str(),
                o.seed_line
            );
        }
    } else {
        println!("{tag} accepted");
    }
}

fn main() {
    let path_str = match std::env::args().nth(1) {
        Some(p) => p,
        None => {
            eprintln!("usage: term_answers <file.ker>");
            std::process::exit(2);
        }
    };
    let path = Path::new(&path_str);

    // M: standard inference and backend checks.
    let front_m = match driver::load_path(path) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    };
    let mut cm = driver::check(front_m);
    driver::check_backend(&mut cm);

    if cm.ok() {
        println!("M ok");
        let j = termination::check(&cm.resolved, &cm.typed, &cm.sources, false);
        print_pass_result("J", &j);
    } else {
        println!("M refused {}", headings(&cm));
        println!("J skipped");
    }

    // S: inference with Diverge labels omitted from effect rows, the pass, then backend checks.
    let front_s = match driver::load_path(path) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    };
    let mut cs = driver::check_labels_off(front_s);
    if cs.ok() {
        let s = termination::check(&cs.resolved, &cs.typed, &cs.sources, true);
        if !s.is_unsupported() && !s.objections.is_empty() {
            print_pass_result("S", &s);
        } else {
            driver::check_backend(&mut cs);
            if cs.ok() {
                print_pass_result("S", &s);
            } else {
                println!("S refused {}", headings(&cs));
            }
        }
    } else {
        driver::check_backend(&mut cs);
        println!("S refused {}", headings(&cs));
    }
}
