//! The dynamic `ker.caps` scope: which restricted packages have code active
//! on the stack (see [`crate::pkg::scope`]).
//!
//! The scope mirrors the call stack. Entering restricted code pushes an entry
//! and leaving pops it, found by its token, so a frame can only ever remove
//! what it added itself. A continuation carries the entries above its handler,
//! as it carries the frames above it, and resuming puts them on top of the
//! resumer's: whoever resumes a continuation stays in force while it runs.
//! `runtime/runtime_v2.c` (`caps_scope_*`) keeps the same stack.

use std::rc::Rc;

#[derive(Clone, Debug)]
struct Entry {
    token: u64,
    /// The performer's entry (see [`CapsScope::capture`]) this entry sets
    /// aside; 0 for none.
    suspends: u64,
    /// `\u{1}`-separated packages.
    pkgs: Rc<str>,
}

#[derive(Clone, Debug, Default)]
pub struct CapsScope {
    entries: Vec<Entry>,
    last: u64,
}

/// The entries a captured continuation puts back when it is resumed. The
/// first stands for its handler.
#[derive(Clone, Debug, Default)]
pub struct CapsSlice(Vec<Entry>);

impl CapsScope {
    /// Push the packages of `spec` (`\u{1}`-separated, possibly none) and
    /// return the token to leave with.
    pub fn enter(&mut self, spec: impl Into<Rc<str>>) -> u64 {
        self.last += 1;
        self.entries.push(Entry { token: self.last, suspends: 0, pkgs: spec.into() });
        self.last
    }

    /// Pop the innermost entry `token` and everything above it, which belongs
    /// to frames that are gone (an abort skips their own leave).
    pub fn leave(&mut self, token: u64) {
        if let Some(i) = self.position(token) {
            self.entries.truncate(i);
        }
    }

    /// The innermost entry's token: where a handler installed now sits.
    pub fn mark(&self) -> u64 {
        self.entries.last().map_or(0, |e| e.token)
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    fn position(&self, token: u64) -> Option<usize> {
        self.entries.iter().rposition(|e| e.token == token)
    }

    /// Take the entries above the handler installed at `mark` for a
    /// continuation. The handler's clause runs for whoever performed the
    /// operation, so those packages stay in force for it, as one entry that
    /// resuming the continuation sets aside: the performer is then back on
    /// the stack itself, or has returned.
    pub fn capture(&mut self, mark: u64) -> CapsSlice {
        if self.entries.is_empty() {
            return CapsSlice::default();
        }
        let from = self.position(mark).map_or(0, |i| i + 1);
        let performer = active(&self.entries[from..]).join("\u{1}");
        let mut slice = vec![Entry { token: mark, suspends: 0, pkgs: "".into() }];
        if mark == 0 || from > 0 {
            slice.extend(self.entries.drain(from..));
        } else {
            // Not our handler's stack: keep every entry.
            slice.extend(self.entries.iter().cloned());
        }
        if !performer.is_empty() {
            slice[0].suspends = self.enter(performer);
        }
        CapsSlice(slice)
    }

    /// Put a continuation's entries on top. A clause that resumes in tail
    /// position is done: its handler's entry is on top again, and the
    /// continuation goes on from there.
    pub fn resume(&mut self, k: &CapsSlice) {
        let Some(handler) = k.0.first() else { return };
        let mut n = self.entries.len();
        if handler.suspends != 0 && n > 0 && self.entries[n - 1].token == handler.suspends {
            n -= 1;
        }
        if n > 0 && self.entries[n - 1].token == handler.token {
            self.entries.truncate(n);
            self.entries.extend(k.0[1..].iter().cloned());
        } else {
            self.entries.extend(k.0.iter().cloned());
        }
    }

    /// The active packages, outermost first, each once.
    pub fn packages(&self) -> Vec<&str> {
        active(&self.entries)
    }
}

fn active(entries: &[Entry]) -> Vec<&str> {
    let mut aside = Vec::new();
    let mut specs = Vec::new();
    for e in entries.iter().rev() {
        if let Some(i) = aside.iter().rposition(|t| *t == e.token) {
            aside.remove(i);
        } else if !e.pkgs.is_empty() {
            specs.push(&*e.pkgs);
        }
        if e.suspends != 0 {
            aside.push(e.suspends);
        }
    }
    let mut out: Vec<&str> = Vec::new();
    for p in specs.iter().rev().flat_map(|s| s.split('\u{1}')) {
        if !p.is_empty() && !out.contains(&p) {
            out.push(p);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leaving_removes_only_its_own_entry() {
        let mut s = CapsScope::default();
        let a = s.enter("a");
        let b = s.enter("b\u{1}a");
        assert_eq!(s.packages(), ["a", "b"]);
        s.enter("c");
        s.leave(b);
        assert_eq!(s.packages(), ["a"]);
        s.leave(b);
        assert_eq!(s.packages(), ["a"]);
        s.leave(a);
        assert!(s.packages().is_empty());
    }

    #[test]
    fn a_continuation_runs_under_its_resumer() {
        let mut s = CapsScope::default();
        let h = s.enter("");
        let inner = s.enter("a");
        let k = s.capture(h);
        // The clause runs for the performer.
        assert_eq!(s.packages(), ["a"]);
        s.leave(h);
        let d = s.enter("d");
        let r = s.enter("");
        s.resume(&k);
        assert_eq!(s.packages(), ["d", "a"]);
        s.leave(inner);
        assert_eq!(s.packages(), ["d"]);
        s.leave(r);
        s.leave(d);
        assert!(s.packages().is_empty());
    }

    #[test]
    fn a_clause_resumes_code_its_performer_returned_to() {
        let mut s = CapsScope::default();
        let h = s.enter("");
        let a = s.enter("a");
        let k = s.capture(h);
        let r = s.enter("");
        s.resume(&k);
        assert_eq!(s.packages(), ["a"]);
        s.leave(a);
        assert!(s.packages().is_empty());
        // After the resume the clause still runs for `a`.
        s.leave(r);
        assert_eq!(s.packages(), ["a"]);
        s.leave(h);
        assert!(s.packages().is_empty());
    }

    #[test]
    fn tail_resumes_do_not_grow_the_scope() {
        let mut s = CapsScope::default();
        let h = s.enter("");
        let a = s.enter("a");
        for _ in 0..100 {
            let k = s.capture(h);
            s.resume(&k);
            assert_eq!(s.entries.len(), 2);
        }
        s.leave(a);
        assert!(s.packages().is_empty());
    }
}
