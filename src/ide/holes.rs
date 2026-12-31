//! Bounded type-directed, backtracking synthesis over the actual inferred types.
//! Every completed expression is rechecked by the frontend before publication.
use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

use super::kerd::{self, Nodes};
use crate::diag::{HoleCandidate, HoleGoal, RepairEdit};
use crate::driver::{self, Checked};
use crate::resolve::ValueRef;
use crate::span::Span;
use crate::types::{Pred, Scheme, Subst, Ty, TyCon, TyPrinter};

const MAX_STEPS: usize = 12_000;
const MAX_RESULTS: usize = 64;

#[derive(Clone, Debug, PartialEq)]
pub struct HoleCandidates {
    pub name: String,
    pub span: Span,
    pub expected_type: String,
    pub candidates: Vec<HoleCandidate>,
    pub single_repair_edit: Option<RepairEdit>,
    /// A bounded search is not a proof of uniqueness when it ran out of budget.
    pub truncated: bool,
}

#[derive(Clone, Debug)]
pub struct Binding {
    pub name: String,
    pub scheme: Scheme,
    pub is_local: bool,
    /// Named-field constructors require a different syntax than ordinary calls.
    pub fields: Option<Vec<String>>,
    // Implicit standard helpers may use existing scoped values but are not
    // used to invent intermediate expressions for their own arguments.
    implicit_helper: bool,
}

#[derive(Clone)]
struct Expr {
    text: String,
    cost: usize,
    local_cost: usize,
    effects: Vec<Ty>,
    subst: Subst,
}

// TyCon is not Ord; use its debug spelling for stable type indexing.
fn head(ty: &Ty) -> String {
    match ty {
        Ty::Con(c, _) => format!("C:{c:?}"),
        Ty::Fn(ps, _, _) => format!("fn:{}", ps.len()),
        Ty::Tuple(ts) => format!("tuple:{}", ts.len()),
        Ty::Record(..) => "record".into(),
        Ty::Var(_) | Ty::Gen(_) => "*".into(),
        _ => format!("{ty:?}"),
    }
}

/// Fast zero-allocation conservative pre-filter before cloning `Subst`:
/// returns `false` only when `goal` (already zonked) and `pat` cannot unify
/// under any instantiation of `Var`/`Gen`.
fn may_match(goal: &Ty, pat: &Ty) -> bool {
    match (goal, pat) {
        (Ty::Var(_) | Ty::Gen(_) | Ty::Error, _)
        | (_, Ty::Var(_) | Ty::Gen(_) | Ty::Error) => true,
        (Ty::Rigid(a), Ty::Rigid(b)) => a == b,
        (Ty::Con(c1, a1), Ty::Con(c2, a2)) => {
            c1 == c2 && a1.len() == a2.len() && a1.iter().zip(a2).all(|(x, y)| may_match(x, y))
        }
        (Ty::Fn(p1, r1, _), Ty::Fn(p2, r2, _)) => {
            p1.len() == p2.len()
                && may_match(r1, r2)
                && p1.iter().zip(p2).all(|(x, y)| may_match(x, y))
        }
        (Ty::Tuple(a1), Ty::Tuple(a2)) => {
            a1.len() == a2.len() && a1.iter().zip(a2).all(|(x, y)| may_match(x, y))
        }
        (Ty::Record(_), Ty::Record(_)) => true,
        (Ty::RowEmpty, Ty::RowEmpty)
        | (Ty::RowExt(..), Ty::RowExt(..) | Ty::RowEmpty | Ty::Rigid(_))
        | (Ty::RowEmpty | Ty::Rigid(_), Ty::RowExt(..)) => true,
        _ => false,
    }
}

struct Search<'a> {
    bindings: &'a [Binding],
    checked: &'a Checked,
    allowed: BTreeSet<(String, String)>,
    values: BTreeMap<String, Vec<usize>>,
    calls: BTreeMap<String, Vec<usize>>,
    steps: usize,
    truncated: bool,
    /// Wall-clock budget: synthesis runs inside an editor request, and
    /// each step clones the program's substitution (Fable F-H8).
    deadline: Instant,
}
impl<'a> Search<'a> {
    fn new(
        bindings: &'a [Binding],
        checked: &'a Checked,
        allowed: BTreeSet<(String, String)>,
        deadline: Instant,
    ) -> Self {
        let mut s = Self {
            bindings,
            checked,
            allowed,
            values: BTreeMap::new(),
            calls: BTreeMap::new(),
            steps: 0,
            truncated: false,
            deadline,
        };
        for (i, b) in bindings.iter().enumerate() {
            s.values.entry(head(&b.scheme.ty)).or_default().push(i);
            if let Ty::Fn(_, ret, _) = &b.scheme.ty {
                s.calls.entry(head(ret)).or_default().push(i);
            }
        }
        s
    }
    fn indices(index: &BTreeMap<String, Vec<usize>>, goal: &Ty) -> Vec<usize> {
        let key = head(goal);
        if key == "*" {
            return index.values().flatten().copied().collect();
        }
        index
            .get(&key)
            .into_iter()
            .flatten()
            .chain(index.get("*").into_iter().flatten())
            .copied()
            .collect()
    }
    fn budget(&mut self) -> bool {
        self.steps += 1;
        if self.steps > MAX_STEPS || (self.steps % 16 == 0 && Instant::now() > self.deadline) {
            self.steps = MAX_STEPS + 1;
            self.truncated = true;
            false
        } else {
            true
        }
    }
    fn add(&mut self, out: &mut Vec<Expr>, expr: Expr) {
        if out.len() < MAX_RESULTS {
            out.push(expr);
        } else {
            self.truncated = true;
        }
    }
    fn solve(
        &mut self,
        goal: &Ty,
        subst: &Subst,
        depth: usize,
        constraints: &Constraints,
    ) -> Vec<Expr> {
        if !self.budget() {
            return vec![];
        }
        let goal = subst.zonk(goal);
        if matches!(goal, Ty::Error) {
            return vec![];
        }
        let mut out = Vec::new();
        for (text, ty) in [
            ("()", Ty::unit()),
            ("0", Ty::int()),
            ("0.0", Ty::float()),
            ("false", Ty::bool()),
            ("\"\"", Ty::string()),
        ] {
            if !may_match(&goal, &ty) {
                continue;
            }
            let mut s = subst.clone();
            if s.unify(&goal, &ty).is_ok()
                && constraints_possible(self.checked, &mut s, constraints)
            {
                self.add(
                    &mut out,
                    Expr {
                        text: text.into(),
                        cost: 1,
                        local_cost: 1,
                        effects: vec![],
                        subst: s,
                    },
                );
            }
        }
        for i in Self::indices(&self.values, &goal) {
            if !self.budget() {
                break;
            }
            let b = &self.bindings[i];
            if !may_match(&goal, &b.scheme.ty) {
                continue;
            }
            let mut s = subst.clone();
            let (ty, bounds) = instantiate(&b.scheme, &mut s);
            if s.unify(&goal, &ty).is_ok()
                && constraints_possible(self.checked, &mut s, &bounds)
                && constraints_possible(self.checked, &mut s, constraints)
            {
                self.add(
                    &mut out,
                    Expr {
                        text: b.name.clone(),
                        cost: 1,
                        local_cost: usize::from(!b.is_local),
                        effects: vec![],
                        subst: s,
                    },
                );
            }
        }
        // Indexing a local `Tensor[elem, shape]` or `Array[elem]` with a local
        // index (e.g. `t[i]` inside `sum(for i => ?v)` or a `for` loop).
        for b in self.bindings {
            if !b.is_local || !self.budget() {
                continue;
            }
            let (elem, idx_ty) = match subst.zonk(&b.scheme.ty) {
                Ty::Con(TyCon::Tensor, args) if args.len() == 2 => (args[0].clone(), args[1].clone()),
                Ty::Con(TyCon::Array, args) if args.len() == 1 => (args[0].clone(), Ty::int()),
                _ => continue,
            };
            if !may_match(&goal, &elem) {
                continue;
            }
            let mut s0 = subst.clone();
            if s0.unify(&goal, &elem).is_err() {
                continue;
            }
            for idx in self.bindings {
                if !idx.is_local || idx.name == b.name || !self.budget() {
                    continue;
                }
                let mut s = s0.clone();
                let (ity, _) = instantiate(&idx.scheme, &mut s);
                let zity = s.zonk(&ity);
                let unifies = s.unify(&idx_ty, &ity).is_ok()
                    || (matches!(b.scheme.ty, Ty::Con(TyCon::Tensor, _)) && (matches!(zity, Ty::Error) || zity == Ty::unit()));
                if unifies && constraints_possible(self.checked, &mut s, constraints) {
                    self.add(
                        &mut out,
                        Expr {
                            text: format!("{}[{}]", b.name, idx.name),
                            cost: 2,
                            local_cost: 0,
                            effects: vec![],
                            subst: s,
                        },
                    );
                }
            }
        }
        // A type-indexed search composes expressions only for a known type
        // head. For an unconstrained generic argument, select a value that
        // already exists in scope rather than inventing arbitrarily typed
        // intermediate containers or functions.
        if depth == 0 || matches!(goal, Ty::Var(_) | Ty::Gen(_)) {
            return out;
        }
        for i in Self::indices(&self.calls, &goal) {
            if !self.budget() {
                break;
            }
            let b = &self.bindings[i];
            let Ty::Fn(scheme_params, scheme_ret, _) = &b.scheme.ty else {
                continue;
            };
            if scheme_params.len() > 2 || !may_match(&goal, scheme_ret) {
                continue;
            }
            let mut s = subst.clone();
            let (ty, bounds) = instantiate(&b.scheme, &mut s);
            let Ty::Fn(params, ret, row) = ty else {
                continue;
            };
            if params.len() > 2
                || s.unify(&goal, &ret).is_err()
                || !constraints_possible(self.checked, &mut s, &bounds)
                || !constraints_possible(self.checked, &mut s, constraints)
            {
                continue;
            }
            // Prune calls with a known unauthorized effect before exploring arguments.
            if s.zonk(&row)
                .row_parts()
                .0
                .iter()
                .any(|(label, _)| !self.allowed.iter().any(|(a, _)| a == label))
            {
                continue;
            }
            // Solve the most constrained argument first. This is important for
            // polymorphic functions such as (String, (Unit)->a)->a: don't
            // enumerate every String when no callback can produce the goal.
            let mut order: Vec<_> = (0..params.len()).collect();
            order.sort_by_key(|i| {
                let ty = s.zonk(&params[*i]);
                match ty {
                    Ty::Fn(ref ps, ref ret, _) => {
                        let mut vars = 0;
                        for p in ps.iter().chain(std::iter::once(ret.as_ref())) {
                            p.walk(&mut |t| {
                                vars += usize::from(matches!(t, Ty::Var(_) | Ty::Gen(_)))
                            });
                        }
                        (if vars == 0 { 0 } else { 2 }, vars)
                    }
                    Ty::Con(_, ref args) if !args.is_empty() => (1, 0),
                    Ty::Var(_) | Ty::Gen(_) => (3, usize::MAX),
                    _ => (
                        2,
                        Self::indices(&self.values, &ty).len()
                            + Self::indices(&self.calls, &ty).len(),
                    ),
                }
            });
            let mut partial = vec![(
                vec![String::new(); params.len()],
                Expr {
                    text: String::new(),
                    cost: 1,
                    local_cost: usize::from(!b.is_local),
                    effects: vec![*row],
                    subst: s,
                },
            )];
            let all_bounds = constraints.join(&bounds);
            for i in order {
                let p = &params[i];
                let mut next = Vec::new();
                for (args, base) in partial {
                    for arg in self.solve(
                        p,
                        &base.subst,
                        if b.implicit_helper { 0 } else { depth - 1 },
                        &all_bounds,
                    ) {
                        if !self.budget() {
                            break;
                        }

                        let mut args = args.clone();
                        args[i] = arg.text;
                        let mut effects = base.effects.clone();
                        effects.extend(arg.effects);
                        if next.len() == MAX_RESULTS {
                            self.truncated = true;
                            break;
                        }
                        next.push((
                            args,
                            Expr {
                                text: String::new(),
                                cost: base.cost + arg.cost,
                                local_cost: base.local_cost + arg.local_cost,
                                effects,
                                subst: arg.subst,
                            },
                        ));
                    }
                }
                partial = next;
                if partial.is_empty() {
                    break;
                }
            }
            for (args, mut expr) in partial {
                expr.text = if let Some(fields) = &b.fields {
                    if fields.len() != args.len() {
                        continue;
                    }
                    format!(
                        "{} {{ {} }}",
                        b.name,
                        fields
                            .iter()
                            .zip(args)
                            .map(|(n, a)| format!("{n}: {a}"))
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                } else {
                    format!("{}({})", b.name, args.join(", "))
                };
                self.add(&mut out, expr);
            }
        }
        out
    }
}

#[derive(Default, Clone)]
struct Constraints {
    bounds: Vec<(crate::resolve::TraitId, Ty)>,
    preds: Vec<Pred>,
}
impl Constraints {
    fn join(&self, other: &Self) -> Self {
        Self {
            bounds: self.bounds.iter().chain(&other.bounds).cloned().collect(),
            preds: self.preds.iter().chain(&other.preds).cloned().collect(),
        }
    }
}
fn instantiate(scheme: &Scheme, subst: &mut Subst) -> (Ty, Constraints) {
    let vars: Vec<_> = scheme.kinds.iter().map(|k| subst.fresh(*k)).collect();
    (
        scheme.ty.instantiate(&vars),
        Constraints {
            bounds: scheme
                .bounds
                .iter()
                .map(|(tr, t)| (*tr, t.instantiate(&vars)))
                .collect(),
            preds: scheme
                .preds
                .iter()
                .map(|p| p.map(&mut |t| t.instantiate(&vars)))
                .collect(),
        },
    )
}

// Propagate builtin associated types during argument search; user-defined
// equations and all remaining predicates are checked by the real frontend
// when validating each complete candidate.
fn constraints_possible(c: &Checked, subst: &mut Subst, constraints: &Constraints) -> bool {
    if !bounds_possible(c, subst, &constraints.bounds) {
        return false;
    }
    for pred in &constraints.preds {
        if let Pred::AssocEq(tr, subject, name, target) = pred {
            let ty = subst.zonk(subject);
            if let Some(assoc) = builtin_assoc(c, *tr, name, &ty) {
                if subst.unify(&assoc, target).is_err() {
                    return false;
                }
            }
        }
    }
    true
}
fn builtin_assoc(c: &Checked, tr: crate::resolve::TraitId, name: &str, ty: &Ty) -> Option<Ty> {
    let r = &c.resolved;
    let trait_info = r.trait_(tr);
    if !r.modules[trait_info.module].is_std() {
        return None;
    }
    let Ty::Con(con, args) = ty else {
        return None;
    };
    let std_name = match con {
        TyCon::Adt(id) if r.modules[r.ty(*id).module].is_std() => r.ty(*id).name.as_str(),
        _ => "",
    };
    match (trait_info.name.as_str(), name, con, std_name) {
        ("Index" | "IndexSet", "Key", TyCon::Array, _) => Some(Ty::int()),
        ("Index" | "IndexSet", "Val", TyCon::Array, _) => args.first().cloned(),
        ("Index" | "IndexSet", "Key", _, "Dict" | "SortedDict") => args.first().cloned(),
        ("Index" | "IndexSet", "Val", _, "Dict" | "SortedDict") => args.get(1).cloned(),
        _ => None,
    }
}
fn bounds_possible(c: &Checked, subst: &Subst, bounds: &[(crate::resolve::TraitId, Ty)]) -> bool {
    for (tr, ty) in bounds {
        let ty = subst.zonk(ty);
        let mut unknown = false;
        ty.walk(&mut |t| {
            unknown |= matches!(t, Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) | Ty::Error)
        });
        if matches!(ty, Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_)) {
            continue;
        }
        if let Ty::Con(crate::types::TyCon::Adt(id), _) = &ty {
            let info = c.resolved.ty(*id);
            let trait_info = c.resolved.trait_(*tr);
            if trait_info.structural
                && info.opaque
                && info.module != c.resolved.entry_module()
                && !info.derives.contains(&trait_info.name)
            {
                return false;
            }
        }
        if c.typed.instance_for(&c.resolved, *tr, &ty).is_none() {
            // A partially known type may still match a concrete impl head;
            // try unification before rejecting it. Merely containing a type
            // variable is not a reason to accept an incompatible head.
            if !unknown
                || !c
                    .resolved
                    .impls
                    .iter()
                    .filter(|imp| imp.trait_id == Some(*tr))
                    .any(|imp| {
                        let Some(head) = c.typed.impl_heads.get(&imp.id) else {
                            return false;
                        };
                        if !may_match(&ty, &head.ty) {
                            return false;
                        }
                        let mut s = subst.clone();
                        let (instance, _) = instantiate(head, &mut s);
                        s.unify(&ty, &instance).is_ok()
                    })
            {
                return false;
            }
        }
    }
    true
}

// The current HoleGoal exposes the ambient row's display rather than its
// internal identity. Only permit explicit concrete labels, and refuse an
// ambiguous spelling (e.g. a shadowed effect with an identical display).
fn allowed_rows(c: &Checked, h: &HoleGoal) -> BTreeSet<(String, String)> {
    let mut allowed = BTreeSet::new();
    let mut next = 0;
    if let Ok(row) = crate::parser::parse_row_str(&h.allowed_row, &mut next) {
        for l in row.labels {
            let r = &c.resolved;
            let module = r.entry_module();
            if let Some(e) = r.lookup_effect(module, &l.name) {
                let info = r.effect(e);
                if r.effects
                    .iter()
                    .filter(|other| {
                        crate::types::label_name(&other.label)
                            == crate::types::label_name(&info.label)
                    })
                    .count()
                    == 1
                {
                    let mut text = crate::fmt::row_to_string(&crate::ast::RowExpr {
                        labels: vec![l],
                        rest: None,
                        span: Span::DUMMY,
                    });
                    text = text.trim_matches(|ch| ch == '{' || ch == '}').to_string();
                    allowed.insert((info.label.clone(), text));
                }
            } else if let Some(a) = r.lookup_row_alias(module, &l.name) {
                let alias = r.row_alias(a);
                if alias.params.is_empty() && l.args.is_empty() && alias.row.rest.is_none() {
                    for m in &alias.row.labels {
                        if let Some(e) = r.lookup_effect(alias.module, &m.name) {
                            let info = r.effect(e);
                            if m.args.is_empty() && m.instance.is_none() {
                                allowed.insert((info.label.clone(), info.name.clone()));
                            }
                        }
                    }
                }
            }
        }
    }
    allowed
}

fn allowed_effects(
    c: &Checked,
    allowed: &BTreeSet<(String, String)>,
    expr: &Expr,
) -> Option<Vec<String>> {
    let mut used = BTreeSet::new();
    // Fresh row variables from polymorphic calls can be instantiated at the
    // empty row. Do not constrain pre-existing ambient or local row variables.
    let mut subst = expr.subst.clone();
    for row in &expr.effects {
        let (_, tail) = subst.zonk(row).row_parts();
        if let Ty::Var(id) = tail {
            if id >= c.typed.subst.var_count() && subst.unify(&Ty::Var(id), &Ty::RowEmpty).is_err()
            {
                return None;
            }
        }
    }
    for row in &expr.effects {
        let (labels, tail) = subst.zonk(row).row_parts();
        if tail != Ty::RowEmpty {
            return None;
        }
        for (label, args) in labels {
            let single = Ty::row(vec![(label.clone(), args)], Ty::RowEmpty);
            let name = TyPrinter::new(&c.resolved, &subst)
                .row(&single)
                .trim_matches(|ch| ch == '{' || ch == '}')
                .to_string();
            if !allowed.contains(&(label, name.clone())) {
                return None;
            }
            used.insert(name);
        }
    }
    Some(used.into_iter().collect())
}

fn scope(c: &Checked, nodes: &Nodes, hole: &HoleGoal) -> Vec<Binding> {
    let mut values = BTreeMap::new();
    let r = &c.resolved;
    let imports: BTreeSet<_> = r.modules[r.entry_module()]
        .ast
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            crate::ast::ItemKind::Use(u) => Some(u),
            _ => None,
        })
        .flat_map(|u| u.path.iter().chain(u.items.iter().map(|(n, _)| n)))
        .map(String::as_str)
        .collect();
    for (name, v) in kerd::visible_values(c) {
        // v0.8 `ad::*` are program transformations (and `stop_gradient`
        // an identity at every type): never a fill.
        // v1.1: `device::*` are scoped capability operations typed by the
        // checker, whose placeholder schemes (`(a, b) -> c`) would match
        // every goal: never a fill either.
        if matches!(v, ValueRef::Builtin(b) if matches!(r.builtins[b.index()].module, Some("ad" | "device"))) {
            continue;
        }
        let implicit_helper = match v {
            ValueRef::Def(d) => r.def(d).is_std,
            ValueRef::Builtin(_) => true,
            _ => false,
        } && !name.split("::").any(|segment| imports.contains(segment));
        // The current function is not a productive candidate for its own
        // hole. Recursive repairs need a distinct recursion proof.
        if let ValueRef::Def(d) = v {
            let def = c.resolved.def(d);
            if def.source == hole.source
                && c.resolved.item(d).span.start <= hole.span.start
                && hole.span.end <= c.resolved.item(d).span.end
            {
                continue;
            }
        }
        let Some(scheme) = kerd::scheme(c, v) else {
            continue;
        };
        let fields = match v {
            ValueRef::Ctor(id) => c.resolved.ctor(id).field_names.clone(),
            _ => None,
        };
        values.insert(
            name.clone(),
            Binding {
                name,
                scheme,
                is_local: false,
                fields,
                implicit_helper,
            },
        );
    }
    let visible: BTreeSet<_> = hole.scope.iter().map(|(n, _)| n.as_str()).collect();
    for b in nodes.locals(hole.span.start) {
        if !visible.contains(b.name.as_str()) || b.name == "_" || b.name == "resume" {
            continue;
        }
        if let Some(ty) = c.typed.binder_types.get(&b.id) {
            values.insert(
                b.name.clone(),
                Binding {
                    name: b.name.clone(),
                    scheme: Scheme::mono(c.typed.subst.zonk(ty)),
                    is_local: true,
                    fields: None,
                    implicit_helper: false,
                },
            );
        }
    }
    values.into_values().collect()
}

fn validate(c: &Checked, h: &HoleGoal, expr: &str) -> bool {
    let file = c.sources.get(h.source);
    let Some(before) = file.text.get(..h.span.start) else {
        return false;
    };
    let Some(after) = file.text.get(h.span.end..) else {
        return false;
    };
    let text = format!("{before}{expr}{after}");
    let loader = kerd::sources_loader(c);
    let mut new = quietly(|| driver::check(driver::load_entry(kerd::edited_entry(c, h.source, text), &loader)));
    driver::check_backend(&mut new);
    if !new.ok() {
        return false;
    }
    // A repair may not widen any existing function's inferred effect row.
    // The explicit row gate above also constrains holes under handlers.
    let old = &c.resolved;
    let nr = &new.resolved;
    for d in old.defs.iter().filter(|d| !d.is_std) {
        let Some(row) = c.typed.fn_rows.get(&d.id) else {
            continue;
        };
        let Some(other) = nr
            .defs
            .iter()
            .find(|n| n.qualified == d.qualified && n.kind == d.kind)
        else {
            return false;
        };
        let Some(next) = new.typed.fn_rows.get(&other.id) else {
            return false;
        };
        let old = TyPrinter::new(&c.resolved, &c.typed.subst).row(row);
        let next = TyPrinter::new(nr, &new.typed.subst).row(next);
        if old != next {
            return false;
        }
    }
    true
}

/// Wall-clock search budget of one synthesis request, shared by its holes,
/// each getting at least [`MIN_HOLE_BUDGET`].
const SEARCH_BUDGET: Duration = Duration::from_millis(800);
const MIN_HOLE_BUDGET: Duration = Duration::from_millis(40);
/// At most this many ranked candidates per hole are validated and offered.
const MAX_VALIDATED: usize = 24;
/// A hole outside a plain top-level function, or one whose function's
/// callers read the filled body, needs one full check per candidate, so only
/// the best few are tried.
const MAX_SINGLY_VALIDATED: usize = 4;

/// A hole's ranked, not yet validated candidates: (text, effects).
struct Pending {
    report: HoleCandidates,
    ranked: Vec<(String, Vec<String>)>,
}

fn search(c: &Checked, nodes: &Nodes, h: &HoleGoal, budget: Duration) -> Pending {
    let deadline = Instant::now() + budget;
    let mut report = HoleCandidates {
        name: h.name.clone(),
        span: h.span,
        expected_type: h.expected_type.clone(),
        candidates: vec![],
        single_repair_edit: None,
        truncated: false,
    };
    let Some(ty) = nodes
        .nodes
        .iter()
        .filter(|n| n.span == h.span)
        .find_map(|n| c.typed.expr_types.get(&n.id))
    else {
        return Pending { report, ranked: vec![] };
    };
    let bindings = scope(c, nodes, h);
    let allowed = allowed_rows(c, h);
    let mut search = Search::new(&bindings, c, allowed.clone(), deadline);
    let mut candidates = search.solve(ty, &c.typed.subst, 2, &Constraints::default());
    report.truncated = search.truncated;
    let mut ranked: Vec<_> = candidates
        .drain(..)
        .filter_map(|e| allowed_effects(c, &allowed, &e).map(|effects| (e, effects)))
        .collect();
    ranked.sort_by(|(a, ae), (b, be)| {
        (a.cost, a.local_cost, ae.len(), &a.text).cmp(&(b.cost, b.local_cost, be.len(), &b.text))
    });
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for (e, effects) in ranked {
        if seen.insert(e.text.clone()) {
            out.push((e.text, effects));
        }
    }
    if out.len() > MAX_VALIDATED {
        out.truncate(MAX_VALIDATED);
        report.truncated = true;
    }
    Pending { report, ranked: out }
}

fn finish(c: &Checked, h: &HoleGoal, p: Pending, valid: &[bool]) -> HoleCandidates {
    let mut report = p.report;
    for ((text, effects), ok) in p.ranked.into_iter().zip(valid) {
        if !ok {
            continue;
        }
        report.candidates.push(HoleCandidate {
            expr: text,
            ty: h.expected_type.clone(),
            required_effects: effects,
            remaining_holes: vec![],
            rank: (report.candidates.len() + 1) as u32,
        });
    }
    settle(&mut report, c.sources.get(h.source).sha256_digest());
    report
}

/// Keep only the candidates `keep` accepts, renumbering their ranks and
/// re-deriving the single repair edit (Fable xcontract: a fill breaking
/// an open importer is not offered).
pub(crate) fn retain(report: &mut HoleCandidates, digest: &str, mut keep: impl FnMut(&str) -> bool) {
    report.candidates.retain(|cand| keep(&cand.expr));
    settle(report, digest);
}

/// Number the candidates by rank and offer the one-edit repair only for a
/// unique candidate of a complete search.
fn settle(report: &mut HoleCandidates, digest: &str) {
    for (i, cand) in report.candidates.iter_mut().enumerate() {
        cand.rank = (i + 1) as u32;
    }
    report.single_repair_edit = None;
    if report.candidates.len() == 1 && !report.truncated {
        let candidate = &report.candidates[0];
        report.single_repair_edit = Some(RepairEdit {
            description: format!("fill with `{}`", candidate.expr),
            start: report.span.start,
            end: report.span.end,
            replacement: candidate.expr.clone(),
            required_digest: digest.into(),
            applicability: "maybe-incorrect".into(),
        });
    }
}

/// The top-level function whose source holds `h`, when its copies can stand
/// in for the filled function: (function, item span).
fn enclosing_fn<'c>(c: &'c Checked, h: &HoleGoal) -> Option<(&'c crate::ast::FnDecl, Span)> {
    let m = c.resolved.modules.iter().find(|m| m.source == h.source)?;
    m.ast.items.iter().find_map(|item| match &item.kind {
        crate::ast::ItemKind::Fn(f)
            if item.span.start <= f.name_span.start && f.name_span.end <= h.span.start && h.span.end <= item.span.end =>
        {
            Some((f, item.span))
        }
        _ => None,
    })
}

thread_local! {
    static QUIET: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the frontend should skip its own per-hole candidate search: the
/// IDE never shows those candidates, and for validation re-checks with
/// many hole copies in a large file they dominated the cost (Astra M11,
/// Fable `one:6`).
pub(crate) fn quiet_holes() -> bool {
    QUIET.with(|q| q.get())
}

/// Run `f` with the frontend's hole candidate search off (see [`quiet_holes`]).
pub(crate) fn quietly<T>(f: impl FnOnce() -> T) -> T {
    let before = QUIET.with(|q| q.replace(true));
    let out = f();
    QUIET.with(|q| q.set(before));
    out
}

pub(crate) fn type_has_infer(t: &crate::ast::TypeExpr) -> bool {
    use crate::ast::TypeExpr;
    match t {
        TypeExpr::Infer(_) => true,
        TypeExpr::Var(..) | TypeExpr::Nat(..) => false,
        TypeExpr::Named { args, .. } => args.iter().any(type_has_infer),
        TypeExpr::Tuple(ts, _) => ts.iter().any(type_has_infer),
        TypeExpr::Fn { params, ret, .. } => params.iter().any(type_has_infer) || type_has_infer(ret),
        TypeExpr::Record { fields, .. } => fields.iter().any(|(_, ft)| type_has_infer(ft)),
    }
}

/// True when `f`'s signature omits a parameter/return annotation or uses `_`,
/// so filling a hole in its body can narrow or constrain its inferred scheme.
pub(crate) fn has_inferred_sig(f: &crate::ast::FnDecl) -> bool {
    !f.fully_annotated()
        || f.ret.as_ref().is_some_and(type_has_infer)
        || f.params.iter().any(|p| p.ty.as_ref().is_some_and(type_has_infer))
}

/// Whether filling a hole of `f` can change another function's check: some
/// function that (transitively) calls `f` has contracts, obligations, a
/// `total` or `@tco` marker, or `f` itself has an inferred signature, a
/// `total`/`@tco`/contract marker, or is mutually recursive. Copies of `f`
/// cannot show that; the fill must then be checked in place (Fable rc2
/// "Hole fills break callers").
fn callers_sensitive(c: &Checked, f: &crate::ast::FnDecl) -> bool {
    use crate::resolve::{Res, ValueRef};
    let r = &c.resolved;
    let m = r.entry_module();
    let items = &r.modules[m].ast.items;
    let defs: Vec<_> = r.defs.iter().filter(|d| d.source == c.entry).collect();
    // The item index holding each entry definition.
    let item_of = |span: Span| items.iter().position(|it| it.span.start <= span.start && span.end <= it.span.end);
    let target = defs.iter().find(|d| d.kind == crate::resolve::DefKind::Fn && d.name == f.name).map(|d| d.id);
    let Some(target) = target else { return true };
    let Some(target_item) = item_of(r.def(target).span) else { return true };
    // Which items each item references, from resolved names in its span.
    let mut nodes = super::kerd::Nodes::default();
    for it in items {
        nodes.item(it);
    }
    let mut calls: Vec<std::collections::BTreeSet<usize>> = vec![Default::default(); items.len()];
    for n in &nodes.nodes {
        let Some(Res::Value(ValueRef::Def(d))) = r.res.get(&n.id) else { continue };
        let d = r.def(*d);
        if d.source != c.entry {
            continue;
        }
        if let (Some(from), Some(to)) = (item_of(n.span), item_of(d.span)) {
            if from != to {
                calls[from].insert(to);
            }
        }
    }
    // Items that reach `f`'s item through calls.
    let mut reach = BTreeSet::new();
    let mut changed = true;
    while changed {
        changed = false;
        for (i, cs) in calls.iter().enumerate() {
            if !reach.contains(&i) && cs.iter().any(|t| *t == target_item || reach.contains(t)) {
                reach.insert(i);
                changed = true;
            }
        }
    }
    if reach.is_empty() {
        return false;
    }
    let sensitive_item = |i: usize| match &items[i].kind {
        crate::ast::ItemKind::Fn(g) => g.is_total || !g.contracts.is_empty() || !g.attrs.is_empty(),
        crate::ast::ItemKind::Impl(_) | crate::ast::ItemKind::Let(_) | crate::ast::ItemKind::Struct(_) | crate::ast::ItemKind::Type(_) => true,
        _ => false,
    };
    has_inferred_sig(f)
        || sensitive_item(target_item)
        || reach.contains(&target_item)
        || reach.iter().any(|i| sensitive_item(*i))
        || c.obligations.sites.iter().any(|s| r.def(s.def).source == c.entry && item_of(r.def(s.def).span).is_some_and(|i| reach.contains(&i)))
        || c.contracts.iter().any(|k| k.source == c.entry && item_of(k.span).is_some_and(|i| reach.contains(&i)))
}

/// `item` (the source of function `name`) with every reference to `name`
/// renamed to `copy`, so a copy's self-recursion stays self-recursion for
/// the termination and `@tco` checks. Field names (`x.name`) are kept.
fn rename_self(item: &str, name: &str, copy: &str) -> String {
    use crate::lexer::Tok;
    let toks = crate::lexer::lex(item, crate::span::SourceId(0)).tokens;
    let mut out = String::with_capacity(item.len() + 16);
    let mut at = 0;
    for (idx, t) in toks.iter().enumerate() {
        let is_name = matches!(t.tok, Tok::Lower(ref n) if n == name);
        let prev = idx.checked_sub(1).map(|i| &toks[i].tok);
        let next = toks.get(idx + 1).map(|t| &t.tok);
        let skip = matches!(prev, Some(Tok::Dot))
            || (matches!(next, Some(Tok::Colon)) && matches!(prev, Some(Tok::LBrace | Tok::LParen | Tok::Comma)));
        if is_name && !skip && t.span.end <= item.len() {
            out.push_str(&item[at..t.span.start]);
            out.push_str(copy);
            at = t.span.end;
        }
    }
    out.push_str(&item[at..]);
    out
}

/// Which candidates type-check when filled in (Fable F-H8). Candidates of
/// holes inside top-level functions are all checked by ONE frontend run:
/// each becomes a renamed copy of its function, with the hole filled,
/// appended to the file, and a copy is valid when no error falls inside it
/// and its effect row equals the original function's. When a caller's
/// check could depend on the filled body, the copy survivors are then
/// re-checked in place, best first. Other holes fall back to one full
/// check per candidate for the best few. The frontend's own hole candidate
/// search is off throughout.
fn validate_all(c: &Checked, jobs: &[(&HoleGoal, Vec<String>)]) -> Vec<Vec<bool>> {
    quietly(|| validate_jobs(c, jobs))
}

/// Choose a `kerd_fill_<n>` stem in one pass over `text` so `text` holds
/// `{stem}_` nowhere and every `{stem}_{k}_{i}` copy name is at most 52
/// bytes (within [`crate::lexer::MAX_IDENT_BYTES`]).
fn copy_stem(text: &str) -> String {
    let mut used = std::collections::HashSet::new();
    for (idx, _) in text.match_indices("kerd_fill_") {
        let rest = &text[idx + "kerd_fill_".len()..];
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        if digits > 0 {
            if let Ok(n) = rest[..digits].parse::<usize>() {
                used.insert(n);
            }
        }
    }
    let mut n = 0usize;
    while used.contains(&n) {
        n += 1;
    }
    format!("kerd_fill_{n}")
}

fn validate_jobs(c: &Checked, jobs: &[(&HoleGoal, Vec<String>)]) -> Vec<Vec<bool>> {
    let mut out: Vec<Vec<bool>> = jobs.iter().map(|(_, cs)| vec![false; cs.len()]).collect();
    let mut batched: Vec<(usize, &HoleGoal, &crate::ast::FnDecl, Span)> = Vec::new();
    for (k, (h, cands)) in jobs.iter().enumerate() {
        match enclosing_fn(c, h) {
            Some((f, span)) if h.source == c.entry => batched.push((k, h, f, span)),
            _ => {
                for (i, text) in cands.iter().enumerate().take(MAX_SINGLY_VALIDATED) {
                    out[k][i] = validate(c, h, text);
                }
            }
        }
    }
    if batched.is_empty() {
        return out;
    }
    let file = c.sources.get(c.entry);
    let mut text = file.text.clone();
    // A copy name whose `{stem}_` appears nowhere in the file's text.
    let stem = copy_stem(&file.text);
    // (job, candidate, copy start, copy end, copy name, original name)
    let mut copies: Vec<(usize, usize, usize, usize, String, String)> = Vec::new();
    for &(k, h, f, span) in &batched {
        let item = &file.text[span.start..span.end];
        let rel = |o: usize| o - span.start;
        for (i, cand) in jobs[k].1.iter().enumerate() {
            let name = format!("{stem}_{k}_{i}");
            debug_assert!(crate::lexer::ident_within_limit(&name));
            let filled = format!("{}{}{}", &item[..rel(h.span.start)], cand, &item[rel(h.span.end)..]);
            let copy = rename_self(&filled, &f.name, &name);
            text.push_str("\n\n");
            let start = text.len();
            text.push_str(&copy);
            copies.push((k, i, start, text.len(), name, f.name.clone()));
        }
    }
    text.push('\n');
    let loader = kerd::sources_loader(c);
    let mut new = driver::check(driver::load_entry(kerd::edited_entry(c, file.id, text), &loader));
    driver::check_backend(&mut new);
    let mut bad = vec![false; copies.len()];
    for d in new.diagnostics.iter().filter(|d| d.is_error()) {
        let at = copies.iter().position(|cp| d.source == new.entry && cp.2 <= d.span.start && d.span.start < cp.3);
        match at {
            Some(j) => bad[j] = true,
            // An error inside the original unfilled function is expected when
            // the hole itself caused an ambiguity (e.g. `sum(for i => ?v)`);
            // any unrelated error inside `f` will also trigger inside every copy.
            None if batched.iter().any(|(_, _, _, fspan)| d.source == new.entry && fspan.start <= d.span.start && d.span.start < fspan.end) => {}
            // An error outside every copy and original hole function: nothing can be trusted.
            None => return out,
        }
    }
    let def_of = |r: &crate::resolve::Resolved, src, name: &str| {
        r.defs.iter().find(|d| d.source == src && d.name == name && d.kind == crate::resolve::DefKind::Fn).map(|d| d.id)
    };
    for (j, (k, i, _, _, name, original)) in copies.iter().enumerate() {
        if bad[j] {
            continue;
        }
        // A fill may not widen its function's inferred effect row.
        let old = def_of(&c.resolved, c.entry, original).and_then(|d| c.typed.fn_rows.get(&d));
        let next = def_of(&new.resolved, new.entry, name).and_then(|d| new.typed.fn_rows.get(&d));
        let same = match (old, next) {
            (Some(o), Some(n)) => TyPrinter::new(&c.resolved, &c.typed.subst).row(o) == TyPrinter::new(&new.resolved, &new.typed.subst).row(n),
            (None, _) => true,
            (Some(_), None) => false,
        };
        out[*k][*i] = same;
    }
    // Callers whose checks read the filled body or its inferred signature:
    // confirm in place.
    for &(k, h, f, _) in &batched {
        if !callers_sensitive(c, f) {
            continue;
        }
        let mut tried = 0;
        for (i, text) in jobs[k].1.iter().enumerate() {
            if !out[k][i] {
                continue;
            }
            out[k][i] = tried < MAX_SINGLY_VALIDATED && validate(c, h, text);
            tried += 1;
        }
    }
    out
}

/// Synthesize and validate the candidates of `holes` together.
pub(crate) fn synthesize_these(c: &Checked, nodes: &Nodes, holes: &[&HoleGoal]) -> Vec<HoleCandidates> {
    // One request shares the search budget between its holes.
    let each = (SEARCH_BUDGET / holes.len().max(1) as u32).max(MIN_HOLE_BUDGET);
    let pending: Vec<Pending> = holes.iter().map(|h| search(c, nodes, h, each)).collect();
    let jobs: Vec<(&HoleGoal, Vec<String>)> =
        holes.iter().zip(&pending).map(|(h, p)| (*h, p.ranked.iter().map(|(t, _)| t.clone()).collect())).collect();
    let valid = validate_all(c, &jobs);
    holes.iter().zip(pending).zip(valid).map(|((h, p), v)| finish(c, h, p, &v)).collect()
}

pub(crate) fn synthesize(c: &Checked, nodes: &Nodes, h: &HoleGoal) -> HoleCandidates {
    synthesize_these(c, nodes, &[h]).pop().expect("one hole")
}

pub(crate) fn synthesize_all(c: &Checked, nodes: &Nodes) -> Vec<HoleCandidates> {
    let holes: Vec<&HoleGoal> = c.holes().iter().filter(|h| h.source == c.entry).collect();
    synthesize_these(c, nodes, &holes)
}

#[cfg(test)]
mod tests {
    use super::copy_stem;

    #[test]
    fn copy_stem_avoids_every_occurrence_in_text() {
        let many: String = (0..300).map(|n| format!("kerd_fill_{n}_0_0 ")).collect();
        let thirty_digits = format!("kerd_fill_{}_0", "9".repeat(30));
        let long_underscores = format!("kerd_fill{}", "_".repeat(242));
        let cases: [(&str, &str); 12] = [
            ("", "kerd_fill_0"),
            ("kerd_fill_0_0_0", "kerd_fill_1"),
            ("0kerd_fill_0_0_0", "kerd_fill_1"),
            ("xkerd_fill_0_1_2", "kerd_fill_1"),
            ("// xkerd_fill_0_1_2\n", "kerd_fill_1"),
            ("\"xkerd_fill_0_1_2\"", "kerd_fill_1"),
            ("kerd_fill_000_1", "kerd_fill_1"),
            (&many, "kerd_fill_300"),
            (&thirty_digits, "kerd_fill_0"),
            (&long_underscores, "kerd_fill_0"),
            ("let a = kerd_fill_", "kerd_fill_0"),
            ("kerd_fill_1_", "kerd_fill_0"),
        ];
        for (text, want) in cases {
            let stem = copy_stem(text);
            assert_eq!(stem, want, "text={text:?}");
            assert!(!text.contains(&format!("{stem}_")), "stem `{stem}_` found in {text:?}");
            assert!(crate::lexer::ident_within_limit(&format!("{stem}_0_0")));
        }
    }
}
