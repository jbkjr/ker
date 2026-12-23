//! Typed `?hole` goal recording, candidate ranking and repair-edit synthesis.

use std::collections::HashSet;

use crate::ast::*;
use crate::diag::{Diagnostic, HoleCandidate, HoleGoal, RepairEdit, Severity};
use crate::resolve::*;
use crate::span::{SourceId, Span};
use crate::types::*;

use super::{HoleRec, Infer, Wanted, SOURCE_TEXT};

impl<'r> Infer<'r> {
    /// Whether `d` is an impl's method for a method its trait declares
    /// `total`.
    pub(super) fn implements_total_method(&self, d: DefId) -> bool {
        let r = self.r;
        r.def(d).kind == DefKind::ImplMethod
            && r.impls.iter().any(|i| i.trait_id.is_some_and(|t| i.methods.iter().any(|(n, m)| *m == d && r.trait_(t).methods.iter().any(|tm| tm.name == *n && tm.is_total))))
    }

    /// Repair edit that adds `labels` to a function's declared row; `None`
    /// when it allows them all already, since then no edit of the row
    /// helps.
    pub(super) fn row_repair(&self, ret_span: Option<Span>, wrap_parens: bool, declared: Option<&RowExpr>, labels: &[String]) -> Option<RepairEdit> {
        let ret_span = ret_span?;
        let (start, end, text) = match declared {
            None if wrap_parens => {
                let inner = self.slice(ret_span);
                if inner.is_empty() {
                    return None;
                }
                (ret_span.start, ret_span.end, format!("({}) ! {{{}}}", inner, labels.join(", ")))
            }
            None => (ret_span.end, ret_span.end, format!(" ! {{{}}}", labels.join(", "))),
            Some(rw) => {
                let mut names: Vec<String> = rw.labels.iter().map(|l| crate::fmt::row_to_string(&RowExpr { labels: vec![l.clone()], rest: None, span: l.span }).trim_matches(|c| c == '{' || c == '}').to_string()).collect();
                if labels.iter().all(|l| names.contains(l)) {
                    return None;
                }
                for l in labels {
                    if !names.contains(l) {
                        names.push(l.clone());
                    }
                }
                let rest = rw.rest.as_ref().map(|v| format!(" | {}", v)).unwrap_or_default();
                (rw.span.start, rw.span.end, format!("{{{}{}}}", names.join(", "), rest))
            }
        };
        Some(RepairEdit {
            description: format!("allow {} in the signature", labels.join(", ")),
            start,
            end,
            replacement: text,
            required_digest: String::new(),
            applicability: "authority-change".into(),
        })
    }


    pub(super) fn after_comma(&self, source: SourceId, end: usize) -> usize {
        SOURCE_TEXT.with(|t| {
            let t = t.borrow();
            let Some(text) = t.get(&source) else { return end };
            let rest = &text[end.min(text.len())..];
            let trimmed = rest.trim_start_matches([' ', '\t']);
            if trimmed.starts_with(',') {
                end + (rest.len() - trimmed.len()) + 1
            } else {
                end
            }
        })
    }

    pub(super) fn arm_insert_repair(&self, source: SourceId, last_end: usize, text: &str) -> Option<RepairEdit> {
        SOURCE_TEXT.with(|t| {
            let t = t.borrow();
            let src = t.get(&source)?;
            let line_start = src[..last_end.min(src.len())].rfind('\n').map(|i| i + 1).unwrap_or(0);
            let indent: String = src[line_start..].chars().take_while(|c| *c == ' ' || *c == '\t').collect();
            let rest = &src[last_end.min(src.len())..];
            let trimmed = rest.trim_start_matches([' ', '\t']);
            let (at, replacement) = if trimmed.starts_with(',') {
                let comma = last_end + (rest.len() - trimmed.len()) + 1;
                (comma, format!("\n{}{},", indent, text))
            } else {
                (last_end, format!(",\n{}{},", indent, text))
            };
            Some(RepairEdit { description: format!("add an arm for `{}`", text.trim_end_matches(" => ?todo")), start: at, end: at, replacement, required_digest: String::new(), applicability: "has-placeholders".into() })
        })
    }


    // -----------------------------------------------------------------------
    // Typed holes

    pub(super) fn hole_goal(&mut self, h: HoleRec) {
        let r = self.r;
        let mut pr = TyPrinter::new(r, &self.s);
        let expected_s = pr.ty(&h.ty);
        let allowed = pr.row(&h.ambient);
        let mut scope_desc = Vec::new();
        let mut seen = HashSet::new();
        for (b, n) in h.scope.iter().rev() {
            if seen.insert(n.clone()) {
                let t = self.out.binder_types.get(b).cloned().unwrap_or(Ty::Error);
                scope_desc.push((n.clone(), *b, t));
            }
        }
        scope_desc.reverse();
        let scope_out: Vec<(String, String)> = scope_desc.iter().map(|(n, _, t)| (n.clone(), pr.ty(t))).collect();
        drop(pr);
        // Candidates: (tier, name-bonus, holes, expr, type, effects, remaining)
        let mut cands: Vec<(u32, u32, usize, String, String, Vec<String>, Vec<String>)> = Vec::new();
        let hole_lc = h.name.to_lowercase();
        // The IDE re-checks hole fills with its own search and validation;
        // there, the goal is recorded without this candidate search.
        let quiet = crate::ide::holes::quiet_holes();
        for (n, _, t) in scope_desc.iter().filter(|_| !quiet) {
            if n == "_" || n == "resume" {
                continue;
            }
            let saved = self.s.clone();
            let t2 = self.open_row(t.clone());
            if self.s.unify(&h.ty, &t2).is_ok() {
                let shown = self.show(&h.ty);
                let bonus = if hole_lc.contains(&n.to_lowercase()) { 0 } else { 1 };
                cands.push((0, bonus, 0, n.clone(), shown, vec![], vec![]));
            }
            self.s = saved;
        }
        // Constructors and functions in scope.
        let scope = &r.scopes[h.module];
        let mut names: Vec<(&String, &ValueRef)> = if quiet { Vec::new() } else { scope.values.iter().collect() };
        names.sort_by(|a, b| a.0.cmp(b.0));
        for (name, v) in names {
            match v {
                ValueRef::Def(d) if r.def(*d).is_std && !r.def(*d).is_pub => continue,
                ValueRef::Op(_) => continue,
                // v0.8 `ad::*` are program transformations (and
                // `stop_gradient` an identity at every type): never a fill.
                ValueRef::Builtin(b) if r.builtins[b.index()].module == Some("ad") => continue,
                _ => {}
            }
            // Fable F-H9 / F-L3: never offer a hidden definition
            // (`$default:f.x`, derived effect helpers) or a global that a
            // local of the same name shadows at the hole.
            if crate::resolve::is_synthetic_name(name) || scope_desc.iter().any(|(n, _, _)| n == name) {
                continue;
            }
            // The definition the hole sits in: as a value it is a cyclic
            // constant or the function itself, and a call with no arguments
            // recurses forever (`fn f() -> Never { f() }`).
            let is_self = matches!(v, ValueRef::Def(d) if Some(*d) == h.def);
            let sc = match v {
                ValueRef::Def(d) => match self.out.schemes.get(d) {
                    Some(s) => s.clone(),
                    None => match self.out.def_types.get(d) {
                        Some(t) => Scheme::mono(t.clone()),
                        None => continue,
                    },
                },
                other => match self.out.scheme_of(*other) {
                    Some(s) => s.clone(),
                    None => continue,
                },
            };
            let tier_value = 1;
            // As a value.
            let saved = self.s.clone();
            let saved_wanted = self.wanted.len();
            // Instantiation adds predicates containing fresh substitution IDs.
            // Roll those back along with the substitution and trait goals.
            let saved_preds = self.pending_preds.len();
            let ty = self.instantiate(&sc, h.span, name, true);
            let ok_value = !matches!(ty, Ty::Fn(..)) || matches!(self.s.shallow(&h.ty), Ty::Fn(..));
            if !is_self && ok_value && self.s.unify(&h.ty, &ty).is_ok() && self.bounds_ok(saved_wanted) {
                let shown = self.show(&h.ty);
                cands.push((tier_value, 1, 0, name.clone(), shown, vec![], vec![]));
            }
            self.wanted.truncate(saved_wanted);
            self.pending_preds.truncate(saved_preds);
            self.s = saved;
            // As a one-step application with argument holes.
            let saved = self.s.clone();
            let ty = self.instantiate(&sc, h.span, name, true);
            if let Ty::Fn(params, ret, row) = self.s.shallow(&ty) {
                if !(is_self && params.is_empty()) && self.s.unify(&h.ty, &ret).is_ok() && self.s.unify(&row, &h.ambient).is_ok() && self.bounds_ok(saved_wanted) {
                    let mut pr = TyPrinter::new(r, &self.s);
                    let arg_names: Vec<String> = params.iter().enumerate().map(|(i, _)| format!("?{}", arg_hole_name(r, *v, i))).collect();
                    let remaining: Vec<String> = arg_names.iter().zip(&params).map(|(n, t)| format!("{} : {}", n, pr.ty(t))).collect();
                    let effects: Vec<String> = row.row_parts().0.into_iter().map(|(l, _)| l).collect();
                    let effects: Vec<String> = self.labels_of(&row).0.into_iter().filter(|l| effects.contains(l) || true).collect();
                    let shown = pr.ty(&h.ty);
                    let qualified = match v {
                        ValueRef::Builtin(b) => match r.builtins[b.index()].module {
                            Some(m) => format!("{}::{}", m, name),
                            None => name.clone(),
                        },
                        _ => name.clone(),
                    };
                    cands.push((2, 1, params.len(), format!("{}({})", qualified, arg_names.join(", ")), shown, effects, remaining));
                }
            }
            self.wanted.truncate(saved_wanted);
            self.pending_preds.truncate(saved_preds);
            self.s = saved;
        }
        cands.sort_by(|a, b| (a.0, a.1, a.2, &a.3).cmp(&(b.0, b.1, b.2, &b.3)));
        cands.dedup_by(|a, b| a.3 == b.3);
        cands.truncate(12);
        let candidates: Vec<HoleCandidate> = cands
            .into_iter()
            .enumerate()
            .map(|(i, c)| HoleCandidate { expr: c.3, ty: c.4, required_effects: c.5, remaining_holes: c.6, rank: (i + 1) as u32 })
            .collect();
        let mut d = Diagnostic::new("H_HOLE", Severity::Warning, h.source, h.span, format!("Found the hole `?{}`: it needs a value of type `{}`.", h.name, expected_s));
        let complete: Vec<&HoleCandidate> = candidates.iter().filter(|c| c.remaining_holes.is_empty()).collect();
        if complete.len() == 1 {
            let c = complete[0];
            d.hint = Some(format!("Try `{}`.", c.expr));
            d.repairs.push(RepairEdit {
                description: format!("fill with `{}`", c.expr),
                start: h.span.start,
                end: h.span.end,
                replacement: c.expr.clone(),
                required_digest: String::new(),
                applicability: "maybe-incorrect".into(),
            });
        } else if !candidates.is_empty() {
            d.hint = Some(format!(
                "{} candidates match (top: `{}`); inspect `holes` in `ker check --json` before choosing.",
                candidates.len(),
                candidates[0].expr
            ));
        }
        self.diags.push(d);
        self.out.holes.push(HoleGoal { name: h.name, source: h.source, span: h.span, expected_type: expected_s, allowed_row: allowed, scope: scope_out, candidates });
    }

    /// Check (in the current snapshot) that constraints added since `from` are satisfiable.
    fn bounds_ok(&mut self, from: usize) -> bool {
        let new: Vec<Wanted> = self.wanted[from..].to_vec();
        for w in new {
            let t = self.s.zonk(&w.ty);
            match &t {
                Ty::Var(_) | Ty::Error => {}
                Ty::Rigid(_) => {
                    if !self.givens.iter().any(|(gt, gty)| *gt == w.tr && self.s.zonk(gty) == t) {
                        return false;
                    }
                }
                _ => {
                    if self.instance_goals(w.tr, &t).is_err() {
                        return false;
                    }
                }
            }
        }
        true
    }

}

fn arg_hole_name(r: &Resolved, v: ValueRef, i: usize) -> String {
    let from_sig = |sig: &OpSig| sig.params.get(i).map(|(n, _)| n.clone());
    let name = match v {
        ValueRef::Def(d) => r.fn_decl(d).and_then(|f| f.params.get(i).map(|p| p.name.clone())),
        ValueRef::Op(o) => from_sig(&r.op(o).sig),
        ValueRef::Method(t, m) => r.trait_(t).methods.get(m as usize).and_then(from_sig),
        _ => None,
    };
    name.unwrap_or_else(|| format!("arg{}", i + 1))
}

