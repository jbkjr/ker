//! Static contract analysis: a small interval/constant abstract interpreter.
//!
//! Every `requires`/`ensures` gets a [`ContractStatus`]:
//! * `Proved`: always true under the function's preconditions; erased.
//! * `RuntimeCheck`: unknown statically; checked at run time.
//! * `FailedStatic`: provably false; reported as an error.
//!
//! Call sites are checked too: a call whose constant arguments violate the
//! callee's `requires` is an error at the call (the caller is to blame).

use std::collections::{HashMap, HashSet};

use crate::ast::*;
use crate::diag::Diagnostic;
use crate::infer::Typed;
use crate::resolve::{DefId, DefKind, LocalId, Res, Resolved, ValueRef};
use crate::span::{SourceId, SourceMap, Span};
use crate::totality::Child;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContractStatus {
    Proved,
    RuntimeCheck,
    FailedStatic,
}

impl ContractStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            ContractStatus::Proved => "proved",
            ContractStatus::RuntimeCheck => "runtime-check",
            ContractStatus::FailedStatic => "failed-static",
        }
    }
}

#[derive(Clone, Debug)]
pub struct ContractReport {
    pub def: DefId,
    pub fn_name: String,
    /// Index into the function's `contracts`.
    pub index: usize,
    pub kind: ContractKind,
    pub source: SourceId,
    pub span: Span,
    pub status: ContractStatus,
    pub detail: String,
}

/// Closed interval over i64; `None` is unbounded.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Iv {
    lo: Option<i64>,
    hi: Option<i64>,
}

impl Iv {
    const TOP: Iv = Iv { lo: None, hi: None };
    fn konst(n: i64) -> Iv {
        Iv { lo: Some(n), hi: Some(n) }
    }
    fn is_empty(&self) -> bool {
        matches!((self.lo, self.hi), (Some(l), Some(h)) if l > h)
    }
    fn join(self, o: Iv) -> Iv {
        Iv {
            lo: match (self.lo, o.lo) {
                (Some(a), Some(b)) => Some(a.min(b)),
                _ => None,
            },
            hi: match (self.hi, o.hi) {
                (Some(a), Some(b)) => Some(a.max(b)),
                _ => None,
            },
        }
    }
    fn meet(self, o: Iv) -> Iv {
        Iv {
            lo: match (self.lo, o.lo) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (a, None) => a,
                (None, b) => b,
            },
            hi: match (self.hi, o.hi) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, None) => a,
                (None, b) => b,
            },
        }
    }
    fn add(self, o: Iv) -> Iv {
        Iv { lo: opt2(self.lo, o.lo, i64::checked_add), hi: opt2(self.hi, o.hi, i64::checked_add) }
    }
    fn neg(self) -> Iv {
        Iv { lo: self.hi.and_then(i64::checked_neg), hi: self.lo.and_then(i64::checked_neg) }
    }
    fn sub(self, o: Iv) -> Iv {
        self.add(o.neg())
    }
    fn mul(self, o: Iv) -> Iv {
        match (self.lo, self.hi, o.lo, o.hi) {
            (Some(a), Some(b), Some(c), Some(d)) => {
                let ps = [a.checked_mul(c), a.checked_mul(d), b.checked_mul(c), b.checked_mul(d)];
                if ps.iter().any(|p| p.is_none()) {
                    return Iv::TOP;
                }
                let ps: Vec<i64> = ps.iter().map(|p| p.unwrap()).collect();
                Iv { lo: ps.iter().min().copied(), hi: ps.iter().max().copied() }
            }
            _ => {
                // Sign reasoning for half-bounded intervals.
                let nonneg = |i: Iv| i.lo.map(|l| l >= 0).unwrap_or(false);
                if nonneg(self) && nonneg(o) {
                    Iv { lo: Some(0), hi: None }
                } else {
                    Iv::TOP
                }
            }
        }
    }
}

fn opt2(a: Option<i64>, b: Option<i64>, f: fn(i64, i64) -> Option<i64>) -> Option<i64> {
    match (a, b) {
        (Some(x), Some(y)) => f(x, y),
        _ => None,
    }
}

#[derive(Clone, Debug, PartialEq)]
enum AV {
    Int(Iv),
    Bool(Option<bool>),
    Top,
}

impl AV {
    fn join(self, o: AV) -> AV {
        match (self, o) {
            (AV::Int(a), AV::Int(b)) => AV::Int(a.join(b)),
            (AV::Bool(a), AV::Bool(b)) => AV::Bool(if a == b { a } else { None }),
            _ => AV::Top,
        }
    }
    fn iv(&self) -> Iv {
        match self {
            AV::Int(i) => *i,
            _ => Iv::TOP,
        }
    }
}

/// Symbolic integer quantity for lightweight difference-logic constraints.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Atom {
    Zero,
    Local(NodeId),
    Len(NodeId),
    Expr(NodeId),
}

/// Pure key atom for collection membership (`d.contains(k)` / `c.has(k)`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum KeyAtom {
    Local(NodeId),
    Int(i64),
    Str(String),
    Bool(bool),
}

/// Linear integer expression over [`Atom`]s: `c`, `a + c`, or `a - b + c`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Linear {
    Const(i128),
    Single(Atom, i128),
    Diff(Atom, Atom, i128),
}

impl Linear {
    fn as_atom_offset(self) -> Option<(Atom, i128)> {
        match self {
            Linear::Const(c) => Some((Atom::Zero, c)),
            Linear::Single(a, c) => Some((a, c)),
            Linear::Diff(..) => None,
        }
    }

    fn neg(self) -> Linear {
        match self {
            Linear::Const(c) => Linear::Const(-c),
            Linear::Single(a, c) => Linear::Diff(Atom::Zero, a, -c),
            Linear::Diff(a, b, c) => Linear::Diff(b, a, -c),
        }
    }

    fn add_const(self, k: i128) -> Linear {
        match self {
            Linear::Const(c) => Linear::Const(c.saturating_add(k)),
            Linear::Single(a, c) => Linear::Single(a, c.saturating_add(k)),
            Linear::Diff(a, b, c) => Linear::Diff(a, b, c.saturating_add(k)),
        }
    }

    fn add(self, o: Linear) -> Option<Linear> {
        match (self, o) {
            (x, Linear::Const(k)) | (Linear::Const(k), x) => Some(x.add_const(k)),
            (Linear::Single(a, c1), Linear::Diff(x, b, c2)) if a == b => {
                Some(Linear::Single(x, c1.saturating_add(c2)))
            }
            (Linear::Diff(x, b, c2), Linear::Single(a, c1)) if a == b => {
                Some(Linear::Single(x, c1.saturating_add(c2)))
            }
            (Linear::Single(a, c1), Linear::Diff(Atom::Zero, b, c2)) => {
                if a == b {
                    Some(Linear::Const(c1.saturating_add(c2)))
                } else {
                    Some(Linear::Diff(a, b, c1.saturating_add(c2)))
                }
            }
            (Linear::Diff(Atom::Zero, b, c2), Linear::Single(a, c1)) => {
                if a == b {
                    Some(Linear::Const(c1.saturating_add(c2)))
                } else {
                    Some(Linear::Diff(a, b, c1.saturating_add(c2)))
                }
            }
            (Linear::Diff(a1, b1, c1), Linear::Diff(a2, b2, c2)) => {
                if a1 == b2 && a2 == b1 {
                    Some(Linear::Const(c1.saturating_add(c2)))
                } else if a1 == b2 {
                    Some(Linear::Diff(a2, b1, c1.saturating_add(c2)))
                } else if a2 == b1 {
                    Some(Linear::Diff(a1, b2, c1.saturating_add(c2)))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn sub(self, o: Linear) -> Option<Linear> {
        match (self, o) {
            (x, Linear::Const(k)) => Some(x.add_const(-k)),
            (Linear::Const(k), x) => Some(x.neg().add_const(k)),
            (Linear::Single(a, c1), Linear::Single(b, c2)) => {
                if a == b {
                    Some(Linear::Const(c1.saturating_sub(c2)))
                } else {
                    Some(Linear::Diff(a, b, c1.saturating_sub(c2)))
                }
            }
            (Linear::Diff(a, b, c1), Linear::Single(x, c2)) if a == x => {
                Some(Linear::Diff(Atom::Zero, b, c1.saturating_sub(c2)))
            }
            (Linear::Single(x, c1), Linear::Diff(a, b, c2)) if x == a => {
                Some(Linear::Single(b, c1.saturating_sub(c2)))
            }
            (Linear::Diff(a1, b1, c1), Linear::Diff(a2, b2, c2)) => {
                if a1 == a2 && b1 == b2 {
                    Some(Linear::Const(c1.saturating_sub(c2)))
                } else if a1 == a2 {
                    Some(Linear::Diff(b2, b1, c1.saturating_sub(c2)))
                } else if b1 == b2 {
                    Some(Linear::Diff(a1, a2, c1.saturating_sub(c2)))
                } else {
                    None
                }
            }
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
enum EnvUndo {
    Val(NodeId, Option<AV>),
    Edge((Atom, Atom), Option<i128>),
    NeqZero(Atom, bool),
    HasKey((NodeId, KeyAtom), bool),
}

/// Abstract values and symbolic relational facts of locals, with an undo
/// journal: a nested block, a branch or a lambda body marks the journal and
/// undoes its bindings and refinements afterwards.
#[derive(Clone, Debug, Default)]
struct Env {
    map: HashMap<NodeId, AV>,
    /// Difference constraints `(u, v) -> w` meaning `u - v <= w`.
    edges: HashMap<(Atom, Atom), i128>,
    /// Atoms known to be non-zero (`a != 0`).
    neq_zero: HashSet<Atom>,
    /// Collection membership `(coll_local, key)` known to hold.
    has_key: HashSet<(NodeId, KeyAtom)>,
    journal: Vec<EnvUndo>,
    /// Every outer local the walk has seen written (an assignment, a call
    /// that may write a captured `var`, a `with` or handler crossing), in
    /// order. Never undone: [`Prover::eval_tracked`] slices it to learn
    /// which locals evaluating a condition may have changed. Merge points
    /// that merely re-invalidate (joins after branches) do not log.
    mutations: Vec<NodeId>,
}

impl Env {
    fn new() -> Env {
        Env::default()
    }

    fn get(&self, k: &NodeId) -> Option<&AV> {
        self.map.get(k)
    }

    fn insert(&mut self, k: NodeId, v: AV) {
        let old = self.map.insert(k, v);
        self.journal.push(EnvUndo::Val(k, old));
    }

    fn add_edge(&mut self, u: Atom, v: Atom, mut w: i128) {
        if u == v {
            return;
        }
        if u == Atom::Zero && w == 0 && self.neq_zero.contains(&v) {
            w = -1;
        } else if v == Atom::Zero && w == 0 && self.neq_zero.contains(&u) {
            w = -1;
        }
        if let Some(&old) = self.edges.get(&(u, v)) {
            if old <= w {
                return;
            }
        }
        let prev = self.edges.insert((u, v), w);
        self.journal.push(EnvUndo::Edge((u, v), prev));
    }

    fn add_eq(&mut self, u: Atom, v: Atom, offset: i128) {
        self.add_edge(u, v, offset);
        self.add_edge(v, u, -offset);
    }

    fn add_neq_zero(&mut self, a: Atom) {
        if a == Atom::Zero {
            return;
        }
        if self.neq_zero.insert(a) {
            self.journal.push(EnvUndo::NeqZero(a, false));
        }
        if self.diff_ub(Atom::Zero, a).is_some_and(|w| w <= 0) {
            self.add_edge(Atom::Zero, a, -1);
        }
        if self.diff_ub(a, Atom::Zero).is_some_and(|w| w <= 0) {
            self.add_edge(a, Atom::Zero, -1);
        }
    }

    fn add_has_key(&mut self, coll: NodeId, key: KeyAtom) {
        if self.has_key.insert((coll, key.clone())) {
            self.journal.push(EnvUndo::HasKey((coll, key), false));
        }
    }

    fn has_membership(&self, coll: NodeId, key: &KeyAtom) -> bool {
        self.has_key.contains(&(coll, key.clone()))
    }

    fn invalidate_expr_atoms(&mut self) {
        let drop_edges: Vec<(Atom, Atom)> = self
            .edges
            .keys()
            .copied()
            .filter(|(u, v)| matches!(u, Atom::Expr(_)) || matches!(v, Atom::Expr(_)))
            .collect();
        for k in drop_edges {
            if let Some(prev) = self.edges.remove(&k) {
                self.journal.push(EnvUndo::Edge(k, Some(prev)));
            }
        }
        let drop_nz: Vec<Atom> = self.neq_zero.iter().copied().filter(|a| matches!(a, Atom::Expr(_))).collect();
        for a in drop_nz {
            if self.neq_zero.remove(&a) {
                self.journal.push(EnvUndo::NeqZero(a, true));
            }
        }
    }

    fn invalidate_local(&mut self, id: NodeId) {
        let target = Atom::Local(id);
        let drop_edges: Vec<(Atom, Atom)> = self
            .edges
            .keys()
            .copied()
            .filter(|(u, v)| *u == target || *v == target || matches!(u, Atom::Expr(_)) || matches!(v, Atom::Expr(_)))
            .collect();
        for k in drop_edges {
            if let Some(prev) = self.edges.remove(&k) {
                self.journal.push(EnvUndo::Edge(k, Some(prev)));
            }
        }
        if self.neq_zero.remove(&target) {
            self.journal.push(EnvUndo::NeqZero(target, true));
        }
        let drop_keys: Vec<(NodeId, KeyAtom)> = self
            .has_key
            .iter()
            .filter(|(_, ka)| *ka == KeyAtom::Local(id))
            .cloned()
            .collect();
        for k in drop_keys {
            if self.has_key.remove(&k) {
                self.journal.push(EnvUndo::HasKey(k, true));
            }
        }
        self.invalidate_expr_atoms();
    }

    fn invalidate_len(&mut self, id: NodeId) {
        let target = Atom::Len(id);
        let drop_edges: Vec<(Atom, Atom)> = self
            .edges
            .keys()
            .copied()
            .filter(|(u, v)| *u == target || *v == target || matches!(u, Atom::Expr(_)) || matches!(v, Atom::Expr(_)))
            .collect();
        for k in drop_edges {
            if let Some(prev) = self.edges.remove(&k) {
                self.journal.push(EnvUndo::Edge(k, Some(prev)));
            }
        }
        if self.neq_zero.remove(&target) {
            self.journal.push(EnvUndo::NeqZero(target, true));
        }
        self.invalidate_expr_atoms();
    }

    fn invalidate_keys(&mut self, id: NodeId) {
        let drop_keys: Vec<(NodeId, KeyAtom)> = self
            .has_key
            .iter()
            .filter(|(c, _)| *c == id)
            .cloned()
            .collect();
        for k in drop_keys {
            if self.has_key.remove(&k) {
                self.journal.push(EnvUndo::HasKey(k, true));
            }
        }
    }

    fn invalidate_var_full(&mut self, id: NodeId) {
        self.insert(id, AV::Top);
        self.invalidate_local(id);
        self.invalidate_len(id);
        self.invalidate_keys(id);
    }

    /// Shortest-path upper bound `w` such that `src - dst <= w` (i.e. `src <= dst + w`).
    fn diff_ub(&self, src: Atom, dst: Atom) -> Option<i128> {
        if src == dst {
            return Some(0);
        }
        let mut nodes: HashSet<Atom> = HashSet::new();
        nodes.insert(Atom::Zero);
        nodes.insert(src);
        nodes.insert(dst);
        let mut edge_list: Vec<(Atom, Atom, i128)> = Vec::with_capacity(self.edges.len() + 8);
        for (&(u, v), &w) in &self.edges {
            nodes.insert(u);
            nodes.insert(v);
            edge_list.push((u, v, w));
        }
        let mut extra_atoms: Vec<Atom> = nodes.iter().copied().collect();
        for a in extra_atoms.drain(..) {
            match a {
                Atom::Len(_) => {
                    let w = if self.neq_zero.contains(&a) { -1 } else { 0 };
                    edge_list.push((Atom::Zero, a, w));
                }
                Atom::Local(id) => {
                    if let Some(AV::Int(iv)) = self.map.get(&id) {
                        if let Some(lo) = iv.lo {
                            let mut w = -(lo as i128);
                            if w == 0 && self.neq_zero.contains(&a) {
                                w = -1;
                            }
                            edge_list.push((Atom::Zero, a, w));
                        }
                        if let Some(hi) = iv.hi {
                            let mut w = hi as i128;
                            if w == 0 && self.neq_zero.contains(&a) {
                                w = -1;
                            }
                            edge_list.push((a, Atom::Zero, w));
                        }
                    }
                }
                Atom::Zero | Atom::Expr(_) => {}
            }
        }
        let mut dist: HashMap<Atom, i128> = HashMap::new();
        dist.insert(src, 0);
        let max_passes = nodes.len().min(32);
        for _ in 0..max_passes {
            let mut changed = false;
            for &(u, v, w) in &edge_list {
                if let Some(&du) = dist.get(&u) {
                    let cand = du.saturating_add(w);
                    if dist.get(&v).is_none_or(|&dv| cand < dv) {
                        dist.insert(v, cand);
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        let mut ans = dist.get(&dst).copied();
        if ans == Some(0) {
            if (src == Atom::Zero && self.neq_zero.contains(&dst))
                || (dst == Atom::Zero && self.neq_zero.contains(&src))
            {
                ans = Some(-1);
            }
        }
        ans
    }

    fn is_neq_zero(&self, a: Atom) -> bool {
        if a == Atom::Zero {
            return false;
        }
        self.neq_zero.contains(&a)
            || self.diff_ub(Atom::Zero, a).is_some_and(|w| w <= -1)
            || self.diff_ub(a, Atom::Zero).is_some_and(|w| w <= -1)
    }

    fn mark(&self) -> usize {
        self.journal.len()
    }

    /// Drop every binding and fact added since `mark`.
    fn undo(&mut self, mark: usize) {
        while self.journal.len() > mark {
            let Some(entry) = self.journal.pop() else { break };
            match entry {
                EnvUndo::Val(k, old) => {
                    match old {
                        Some(v) => self.map.insert(k, v),
                        None => self.map.remove(&k),
                    };
                }
                EnvUndo::Edge(k, old) => {
                    match old {
                        Some(w) => self.edges.insert(k, w),
                        None => self.edges.remove(&k),
                    };
                }
                EnvUndo::NeqZero(a, was_present) => {
                    if was_present {
                        self.neq_zero.insert(a);
                    } else {
                        self.neq_zero.remove(&a);
                    }
                }
                EnvUndo::HasKey(k, was_present) => {
                    if was_present {
                        self.has_key.insert(k);
                    } else {
                        self.has_key.remove(&k);
                    }
                }
            }
        }
    }
}

#[derive(Clone)]
struct TotalDecreases<'r> {
    def: Option<DefId>,
    local_id: Option<NodeId>,
    fn_name: String,
    params: &'r [Param],
    measure: &'r Expr,
}

struct Prover<'r> {
    r: &'r Resolved,
    typed: &'r Typed,
    sources: &'r SourceMap,
    /// Definitions that are recursive, contain loops, call O(n) builtins, or
    /// transitively reach one. Ordinary (non-`spec`) contracts cannot call them.
    non_o1: HashSet<DefId>,
    /// Local `fn` declarations that are recursive (directly or mutually),
    /// contain loops, call O(n) builtins/helpers, or make higher-order calls.
    non_o1_locals: HashSet<NodeId>,
    /// Result value of a non-recursive function, and whether running its
    /// body (or checking its contracts) may trap.
    summaries: HashMap<DefId, (AV, bool)>,
    in_progress: Vec<DefId>,
    diags: Vec<Diagnostic>,
    source: SourceId,
    /// Collect call-site violations and `total fn` obligations only during the main walk.
    report_calls: bool,
    /// Currently checking the body of a `total fn` (enforces `E_TOTAL_OBLIGATION`).
    in_total: bool,
    /// Enclosing function name (used in `E_TOTAL_OBLIGATION` diagnostics).
    cur_fn_name: String,
    /// Active `total fn` termination measure being statically proved.
    cur_decreases: Option<TotalDecreases<'r>>,
    /// Whether every recursive call of the active `total fn` statically proved `decreases`.
    decreases_all_proved: bool,
    /// Review S4: set when the expression being evaluated may trap
    /// (overflow, division by zero, a failing `assert` or callee contract,
    /// an unknown callee, ...). A condition that may trap is never `Proved`:
    /// erasing it would erase the trap.
    trap: bool,
    /// Joined abstract value of every `return` executed in the current
    /// function body (reset per function and saved/restored across nested
    /// lambdas, local `fn`s, summaries and condition checks).
    returned: Option<AV>,
    /// Whether the current control-flow path has definitely exited via `return`.
    diverged: bool,
    /// Local `fn` declarations by binder (review S14), with their defining source.
    local_fns: HashMap<NodeId, (&'r FnDecl, SourceId)>,
    /// Functions whose preconditions are being evaluated (a contract that
    /// reaches its own function is rejected elsewhere; here it is unknown).
    checking: Vec<NodeId>,
    /// Locals a condition being assumed may have changed while it was
    /// evaluated (Fable H1): `assume` derives no fact from a comparison or
    /// membership test that mentions one, since re-reading it in the
    /// post-condition environment would describe the new value, not the
    /// one the test saw.
    stale: HashSet<NodeId>,
    /// Fable H2: whether a non-`total` function's body may trap on an
    /// unproved domain obligation (see [`Prover::domain_traps`]), by its
    /// declaration.
    domain_cache: HashMap<NodeId, bool>,
    /// Functions whose bodies are being probed for domain traps.
    domain_probing: Vec<NodeId>,
    /// A probe reached a function already being probed: its result is
    /// provisional and is not cached.
    domain_cycle: bool,
    /// Fable B2: impl methods of a trait method declared `total fn`. Their
    /// bodies carry the `total fn` obligations whether or not the impl
    /// repeats `total` (callers rely on the trait's promise).
    total_impl_methods: HashSet<DefId>,
}

pub fn analyze(r: &Resolved, typed: &Typed, sources: &SourceMap) -> (Vec<ContractReport>, Vec<Diagnostic>) {
    let mut local_fns: HashMap<NodeId, (&FnDecl, SourceId)> = HashMap::new();
    for d in &r.defs {
        let mut found = HashMap::new();
        collect_local_fns(r.item(d.id), &mut found);
        for (id, f) in found {
            local_fns.insert(id, (f, d.source));
        }
    }
    let (non_o1, non_o1_locals) = compute_non_o1(r, typed, &local_fns);
    let mut total_impl_methods = HashSet::new();
    for imp in &r.impls {
        let Some(tr) = imp.trait_id else { continue };
        let methods = &r.trait_(tr).methods;
        for (name, md) in &imp.methods {
            if methods.iter().any(|m| m.name == *name && m.is_total) {
                total_impl_methods.insert(*md);
            }
        }
    }
    let mut p = Prover {
        r,
        typed,
        sources,
        non_o1,
        non_o1_locals,
        summaries: HashMap::new(),
        in_progress: Vec::new(),
        diags: Vec::new(),
        source: SourceId(0),
        report_calls: false,
        in_total: false,
        cur_fn_name: String::new(),
        cur_decreases: None,
        decreases_all_proved: true,
        trap: false,
        returned: None,
        diverged: false,
        local_fns,
        checking: Vec::new(),
        stale: HashSet::new(),
        domain_cache: HashMap::new(),
        domain_probing: Vec::new(),
        domain_cycle: false,
        total_impl_methods,
    };
    let mut reports = Vec::new();
    for d in &r.defs {
        // Vacuous invariant lint on user structs and sum types.
        if !d.is_std {
            match &r.item(d.id).kind {
                ItemKind::Struct(st) => {
                    for inv in &st.invariants {
                        let kind_label = if inv.is_spec { "spec invariant" } else { "invariant" };
                        p.check_vacuous(kind_label, &st.name, &inv.expr, inv.span, d.source);
                    }
                }
                ItemKind::Type(t) => {
                    for inv in &t.invariants {
                        let kind_label = if inv.is_spec { "spec invariant" } else { "invariant" };
                        p.check_vacuous(kind_label, &t.name, &inv.expr, inv.span, d.source);
                    }
                }
                _ => {}
            }
        }
        if !matches!(d.kind, DefKind::Fn | DefKind::ImplMethod) {
            continue;
        }
        let Some(f) = r.fn_decl(d.id) else { continue };
        p.source = d.source;
        let mut env = Env::new();
        for prm in &f.params {
            env.insert(prm.id, AV::Top);
        }
        // Preconditions: `requires` (O(1), may be proved and assumed) and
        // `spec requires` (arbitrary pure predicate, NEVER proved, NEVER assumed).
        for (i, c) in f.contracts.iter().enumerate() {
            match c.kind {
                ContractKind::Requires => {
                    if !d.is_std {
                        p.check_o1_contract(&f.name, Some(d.id), None, c, d.source);
                        p.check_vacuous(c.kind.as_str(), &f.name, &c.expr, c.span, d.source);
                    }
                    let (v, may_trap) = p.eval_cond(&c.expr, &mut env.clone());
                    let status = status_of(&v, may_trap);
                    if status == ContractStatus::FailedStatic && !d.is_std {
                        p.diags.push(
                            Diagnostic::error(
                                "E_CONTRACT_FAILS",
                                d.source,
                                c.span,
                                format!("This precondition of `{}` is always false, so `{}` can never be called.", f.name, f.name),
                            )
                            .with_hint("Fix the condition, or remove the function."),
                        );
                    }
                    reports.push(ContractReport {
                        def: d.id,
                        fn_name: f.name.clone(),
                        index: i,
                        kind: c.kind,
                        source: d.source,
                        span: c.span,
                        status,
                        detail: describe(status, "precondition"),
                    });
                    p.assume(&c.expr, true, &mut env);
                }
                ContractKind::SpecRequires => {
                    if !d.is_std {
                        p.check_vacuous(c.kind.as_str(), &f.name, &c.expr, c.span, d.source);
                    }
                    // Never mark `spec` contracts as Proved and NEVER assume them!
                    let (v, _) = p.eval_cond(&c.expr, &mut env.clone());
                    let status = if v == AV::Bool(Some(false)) { ContractStatus::FailedStatic } else { ContractStatus::RuntimeCheck };
                    if status == ContractStatus::FailedStatic && !d.is_std {
                        p.diags.push(
                            Diagnostic::error(
                                "E_CONTRACT_FAILS",
                                d.source,
                                c.span,
                                format!("This spec precondition of `{}` is always false, so `{}` can never be called.", f.name, f.name),
                            )
                            .with_hint("Fix the `spec requires` condition, or remove the function."),
                        );
                    }
                    reports.push(ContractReport {
                        def: d.id,
                        fn_name: f.name.clone(),
                        index: i,
                        kind: c.kind,
                        source: d.source,
                        span: c.span,
                        status,
                        detail: describe(status, "spec precondition"),
                    });
                }
                ContractKind::Ensures | ContractKind::SpecEnsures | ContractKind::Decreases => {}
            }
        }
        let ensures: Vec<(usize, &Contract)> = f.contracts.iter().enumerate().filter(|(_, c)| !c.kind.is_requires()).collect();
        if ensures.is_empty() {
            continue;
        }
        let result = p.eval_fn_body(&f.body, &mut env.clone());
        for (i, c) in ensures {
            let (status, what) = match c.kind {
                ContractKind::Decreases => (ContractStatus::RuntimeCheck, "termination measure"),
                ContractKind::Ensures => {
                    if !d.is_std {
                        p.check_o1_contract(&f.name, Some(d.id), None, c, d.source);
                        p.check_vacuous(c.kind.as_str(), &f.name, &c.expr, c.span, d.source);
                    }
                    let mut e2 = env.clone();
                    e2.insert(c.result_id, result.clone());
                    let (v, may_trap) = p.eval_cond(&c.expr, &mut e2);
                    (status_of(&v, may_trap), "postcondition")
                }
                ContractKind::SpecEnsures => {
                    if !d.is_std {
                        p.check_vacuous(c.kind.as_str(), &f.name, &c.expr, c.span, d.source);
                    }
                    let mut e2 = env.clone();
                    e2.insert(c.result_id, result.clone());
                    let (v, _) = p.eval_cond(&c.expr, &mut e2);
                    // Never mark `spec` contracts as Proved.
                    let st = if v == AV::Bool(Some(false)) { ContractStatus::FailedStatic } else { ContractStatus::RuntimeCheck };
                    (st, "spec postcondition")
                }
                ContractKind::Requires | ContractKind::SpecRequires => unreachable!(),
            };
            if status == ContractStatus::FailedStatic && !d.is_std {
                let loc = format_loc(p.sources, d.source, c.span);
                p.diags.push(
                    Diagnostic::error(
                        "E_CONTRACT_FAILS",
                        d.source,
                        c.span,
                        format!("This {} of `{}` can never hold for the value the body returns.", what, f.name),
                    )
                    .with_hint(format!("Fix the body or the `{}` condition.", c.kind.as_str()))
                    .with_note(format!("The {} is declared on `{}` at {}; the callee `{}` is to blame.", what, f.name, loc, f.name)),
                );
            }
            reports.push(ContractReport {
                def: d.id,
                fn_name: f.name.clone(),
                index: i,
                kind: c.kind,
                source: d.source,
                span: c.span,
                status,
                detail: describe(status, what),
            });
        }
    }
    // Review S14: local functions get the same static contract diagnostics
    // (their checks always stay at run time: lowering never erases them).
    let mut locals: Vec<(&FnDecl, SourceId, bool)> = Vec::new();
    let mut seen_locals = std::collections::HashSet::new();
    for d in &r.defs {
        let mut found = HashMap::new();
        collect_local_fns(r.item(d.id), &mut found);
        let mut fs: Vec<&FnDecl> = found.into_values().filter(|f| seen_locals.insert(f.id)).collect();
        fs.sort_by_key(|f| f.span.start);
        locals.extend(fs.into_iter().map(|f| (f, d.source, d.is_std)));
    }
    for (f, source, is_std) in locals {
        if is_std {
            continue;
        }
        p.source = source;
        static_contracts(&mut p, f, source);
    }
    // Call-site checks and `total fn` obligations over every body.
    p.report_calls = true;
    for d in &r.defs {
        if d.is_std {
            continue;
        }
        p.source = d.source;
        let mut env = Env::new();
        match (&d.kind, &r.item(d.id).kind) {
            (DefKind::Fn | DefKind::ImplMethod, _) => {
                if let Some(f) = r.fn_decl(d.id) {
                    for prm in &f.params {
                        env.insert(prm.id, AV::Top);
                    }
                    for c in &f.contracts {
                        // NEVER assume `SpecRequires`!
                        if c.kind == ContractKind::Requires {
                            p.assume(&c.expr, true, &mut env);
                        }
                    }
                    let is_total = f.is_total || p.total_impl_methods.contains(&d.id);
                    p.in_total = is_total;
                    p.cur_fn_name = f.name.clone();
                    let dec_entry = if is_total {
                        f.contracts.iter().enumerate().find(|(_, c)| c.kind == ContractKind::Decreases)
                    } else {
                        None
                    };
                    p.decreases_all_proved = true;
                    p.cur_decreases = dec_entry.map(|(_, dc)| TotalDecreases {
                        def: Some(d.id),
                        local_id: None,
                        fn_name: f.name.clone(),
                        params: &f.params,
                        measure: &dc.expr,
                    });
                    p.eval_fn_body(&f.body, &mut env);
                    if let Some((dc_idx, _)) = dec_entry {
                        if p.decreases_all_proved {
                            if let Some(rep) = reports.iter_mut().find(|rep| rep.def == d.id && rep.index == dc_idx) {
                                rep.status = ContractStatus::Proved;
                                rep.detail = "termination measure proved statically".to_string();
                            }
                        }
                    }
                    p.in_total = false;
                    p.cur_fn_name.clear();
                    p.cur_decreases = None;
                }
            }
            (DefKind::Let, ItemKind::Let(l)) => {
                p.eval(&l.value, &mut env);
            }
            (DefKind::Test, ItemKind::Test(t)) => {
                p.eval_block(&t.body, &mut env);
            }
            (DefKind::Prop, ItemKind::Prop(pr)) => {
                p.eval_block(&pr.body, &mut env);
            }
            _ => {}
        }
    }
    (reports, p.diags)
}

/// Status of a contract condition: `Proved` only when it is always true and
/// evaluating it can never trap (review S4).
fn status_of(v: &AV, may_trap: bool) -> ContractStatus {
    match v {
        AV::Bool(Some(true)) if !may_trap => ContractStatus::Proved,
        AV::Bool(Some(false)) => ContractStatus::FailedStatic,
        _ => ContractStatus::RuntimeCheck,
    }
}

/// `E_CONTRACT_FAILS`, `E_RECURSIVE_CONTRACT`, and `W_VACUOUS_CONTRACT` for a local function.
fn static_contracts<'r>(p: &mut Prover<'r>, f: &'r FnDecl, source: SourceId) {
    let mut env = Env::new();
    for prm in &f.params {
        env.insert(prm.id, AV::Top);
    }
    for c in &f.contracts {
        match c.kind {
            ContractKind::Requires => {
                p.check_o1_contract(&f.name, None, Some(f.id), c, source);
                p.check_vacuous(c.kind.as_str(), &f.name, &c.expr, c.span, source);
                let (v, _) = p.eval_cond(&c.expr, &mut env.clone());
                if v == AV::Bool(Some(false)) {
                    p.diags.push(Diagnostic::error("E_CONTRACT_FAILS", source, c.span, format!("This precondition of `{}` is always false, so `{}` can never be called.", f.name, f.name)).with_hint("Fix the condition, or remove the function."));
                }
                p.assume(&c.expr, true, &mut env);
            }
            ContractKind::SpecRequires => {
                p.check_vacuous(c.kind.as_str(), &f.name, &c.expr, c.span, source);
                let (v, _) = p.eval_cond(&c.expr, &mut env.clone());
                if v == AV::Bool(Some(false)) {
                    p.diags.push(Diagnostic::error("E_CONTRACT_FAILS", source, c.span, format!("This spec precondition of `{}` is always false, so `{}` can never be called.", f.name, f.name)).with_hint("Fix the `spec requires` condition, or remove the function."));
                }
            }
            _ => {}
        }
    }
    if !f.contracts.iter().any(|c| c.kind.is_ensures()) {
        return;
    }
    let result = p.eval_fn_body(&f.body, &mut env.clone());
    for c in &f.contracts {
        if !c.kind.is_ensures() {
            continue;
        }
        if c.kind == ContractKind::Ensures {
            p.check_o1_contract(&f.name, None, Some(f.id), c, source);
        }
        p.check_vacuous(c.kind.as_str(), &f.name, &c.expr, c.span, source);
        let mut e2 = env.clone();
        e2.insert(c.result_id, result.clone());
        let (v, _) = p.eval_cond(&c.expr, &mut e2);
        if v == AV::Bool(Some(false)) {
            let loc = format_loc(p.sources, source, c.span);
            let what = if c.kind.is_spec() { "spec postcondition" } else { "postcondition" };
            p.diags.push(
                Diagnostic::error("E_CONTRACT_FAILS", source, c.span, format!("This {} of `{}` can never hold for the value the body returns.", what, f.name))
                    .with_hint(format!("Fix the body or the `{}` condition.", c.kind.as_str()))
                    .with_note(format!("The {} is declared on `{}` at {}; the callee `{}` is to blame.", what, f.name, loc, f.name)),
            );
        }
    }
}

fn format_loc(sources: &SourceMap, source: SourceId, span: Span) -> String {
    let file = sources.get(source);
    let lc = file.line_col(span.start);
    format!("{}:{}:{}", crate::diag::escape_controls(&file.name), lc.line, lc.col)
}

/// Builtins whose runtime cost is O(n) in a collection or string length.
fn is_on_builtin(name: &str, module: Option<&str>) -> bool {
    match (module, name) {
        (Some("array"), "sum" | "dot" | "scale" | "range" | "sort") => true,
        (Some("dict" | "sorted_dict" | "set"), "from_array" | "keys" | "values" | "entries" | "range") => true,
        (Some("str"), "slice" | "chars" | "char_len" | "split" | "join" | "trim" | "contains" | "starts_with" | "ends_with" | "parse_int" | "parse_float") => true,
        (_, "map" | "filter" | "fold" | "reduce" | "sum" | "dot" | "scale" | "sort" | "reverse" | "to_array" | "to_list" | "concat" | "join" | "chars" | "char_len" | "char_count" | "slice") => true,
        _ => false,
    }
}

/// Standard-library definitions that traverse collections in O(n) time
/// (defense-in-depth alongside transitive recursion / loop detection).
fn is_on_std_name(name: &str) -> bool {
    matches!(
        name,
        "map"
            | "filter"
            | "fold"
            | "reduce"
            | "sum"
            | "dot"
            | "scale"
            | "sort"
            | "reverse"
            | "to_array"
            | "to_list"
            | "concat"
            | "join"
            | "chars"
            | "char_len"
            | "char_count"
            | "str_slice"
            | "str__slice"
            | "slice"
            | "all"
            | "any"
            | "zip_with"
            | "tabulate"
    )
}

/// Stdlib collection membership / domain predicates (`dict::contains`,
/// `sorted_dict::contains`, `set::contains`, `array::has`, `dict::has`,
/// `sorted_dict::has`) permitted in ordinary `requires`/`ensures` contracts.
fn is_std_domain_pred(r: &Resolved, d: DefId) -> bool {
    let di = r.def(d);
    di.is_std
        && matches!(
            di.name.as_str(),
            "dict::contains"
                | "sorted_dict::contains"
                | "set::contains"
                | "dict::has"
                | "sorted_dict::has"
                | "array::has"
                | "dict__contains"
                | "sorted_dict__contains"
                | "set__contains"
                | "dict__has"
                | "sorted_dict__has"
                | "array__has"
        )
}

/// Is `x` a call to the `Index::has` trait method (permitted as an explicit
/// domain predicate in ordinary contracts)?
fn is_index_has_expr(r: &Resolved, typed: &Typed, x: &Expr) -> bool {
    let is_has_method = |tr: crate::resolve::TraitId, idx: u32| {
        let ti = r.trait_(tr);
        ti.name == "Index"
            && r.modules[ti.module].is_std()
            && ti.methods.get(idx as usize).is_some_and(|m| m.name == "has")
    };
    if let Some(crate::infer::DotCall::Method(tr, idx)) = typed.dot_calls.get(&x.id) {
        if is_has_method(*tr, *idx) {
            return true;
        }
    }
    if let Some((callee, _)) = x.call_parts() {
        if let Some(Res::Value(ValueRef::Method(tr, idx))) = r.res.get(&callee.id) {
            if is_has_method(*tr, *idx) {
                return true;
            }
        }
    }
    if let Some(Res::Value(ValueRef::Method(tr, idx))) = r.res.get(&x.id) {
        if is_has_method(*tr, *idx) {
            return true;
        }
    }
    false
}

/// Stdlib polymorphic comparison helpers whose O(1) cost depends on the
/// instantiated argument type at the call site.
fn is_std_compare_wrapper(r: &Resolved, d: DefId) -> bool {
    let di = r.def(d);
    di.is_std && matches!(di.name.as_str(), "eq" | "cmp" | "lt" | "le" | "gt" | "ge")
}

/// Is `ty` a fixed-size scalar or non-recursive flat value whose structural
/// `==`/`!=`/`<`/`<=`/`>`/`>=` comparison is O(1)?
fn is_o1_comparable_ty(
    r: &Resolved,
    typed: &Typed,
    ty: &crate::types::Ty,
    non_o1: Option<&HashSet<DefId>>,
    visiting: &mut HashSet<crate::resolve::TypeId>,
) -> bool {
    use crate::types::{Ty, TyCon};
    let z = typed.subst.zonk(ty);
    match &z {
        Ty::Con(c, args) => match c {
            TyCon::Int
            | TyCon::Float
            | TyCon::I8
            | TyCon::I16
            | TyCon::I32
            | TyCon::F32
            | TyCon::U8
            | TyCon::U16
            | TyCon::U32
            | TyCon::U64
            | TyCon::Char
            | TyCon::Bool
            | TyCon::Unit
            | TyCon::Never => true,
            TyCon::String | TyCon::Bytes | TyCon::Array | TyCon::Cont | TyCon::Cap(_) => false,
            TyCon::Adt(tid) => {
                if !visiting.insert(*tid) {
                    return false;
                }
                let tinfo = r.ty(*tid);
                if tinfo.module == r.std_module && tinfo.ctors.is_empty() && tinfo.name != "Range" {
                    visiting.remove(tid);
                    return false;
                }
                if let Some(non_o1_set) = non_o1 {
                    for tr_name in ["Eq", "Ord"] {
                        if let Some(tr) = r.trait_named(tr_name) {
                            if let Some(crate::infer::Instance::Impl(imp, _)) = typed.instance_for(r, tr, &z) {
                                if r.impls[imp.index()].methods.iter().any(|(_, md)| non_o1_set.contains(md)) {
                                    visiting.remove(tid);
                                    return false;
                                }
                            }
                        }
                    }
                }
                let ok = r.ty(*tid).ctors.iter().all(|cid| {
                    let Some(sc) = typed.ctor_schemes.get(cid.index()) else {
                        return true;
                    };
                    match &sc.ty {
                        Ty::Fn(fields, _, _) => fields.iter().all(|ft| {
                            let inst = ft.instantiate(args);
                            is_o1_comparable_ty(r, typed, &inst, non_o1, visiting)
                        }),
                        _ => true,
                    }
                });
                visiting.remove(tid);
                ok
            }
        },
        Ty::Tuple(ts) => ts.iter().all(|t| is_o1_comparable_ty(r, typed, t, non_o1, visiting)),
        Ty::Record(row) => {
            let (fields, tail) = row.row_parts();
            tail == Ty::RowEmpty && fields.iter().all(|(_, fts)| fts.iter().all(|t| is_o1_comparable_ty(r, typed, t, non_o1, visiting)))
        }
        Ty::Error => true,
        Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) | Ty::Fn(..) | Ty::RowEmpty | Ty::RowExt(..) => false,
    }
}

/// Is `ty` statically guaranteed reflexive for `==` / `<=` / `>=`?
/// `Float`/`F32` are (Law Zero: the total order makes `NaN == NaN`).
/// Excludes type variables, containers/fields containing them, recursive
/// ADTs, and any type with a hand-written `Eq`/`Ord` impl.
fn is_reflexive_ty(
    r: &Resolved,
    typed: &Typed,
    tr_id: Option<crate::resolve::TraitId>,
    ty: &crate::types::Ty,
    visiting: &mut HashSet<crate::resolve::TypeId>,
) -> bool {
    use crate::types::{Ty, TyCon};
    let z = typed.subst.zonk(ty);
    match &z {
        Ty::Con(c, args) => match c {
            TyCon::Int
            | TyCon::I8
            | TyCon::I16
            | TyCon::I32
            | TyCon::U8
            | TyCon::U16
            | TyCon::U32
            | TyCon::U64
            | TyCon::Bool
            | TyCon::String
            | TyCon::Char
            | TyCon::Unit
            | TyCon::Bytes
            | TyCon::Float
            | TyCon::F32
            | TyCon::Never => true,
            TyCon::Cont | TyCon::Cap(_) => false,
            TyCon::Array => args.iter().all(|a| is_reflexive_ty(r, typed, tr_id, a, visiting)),
            TyCon::Adt(tid) => {
                if let Some(tr) = tr_id {
                    if matches!(typed.instance_for(r, tr, &z), Some(crate::infer::Instance::Impl(..))) {
                        return false;
                    }
                }
                let tinfo = r.ty(*tid);
                if tinfo.module == r.std_module && tinfo.ctors.is_empty() {
                    return match tinfo.name.as_str() {
                        "Dict" | "SortedDict" | "Set" => {
                            args.iter().all(|a| is_reflexive_ty(r, typed, tr_id, a, visiting))
                        }
                        "Error" | "IoError" | "Range" => true,
                        _ => false,
                    };
                }
                if !visiting.insert(*tid) {
                    return false;
                }
                let ok = r.ty(*tid).ctors.iter().all(|cid| {
                    let Some(sc) = typed.ctor_schemes.get(cid.index()) else {
                        return true;
                    };
                    match &sc.ty {
                        Ty::Fn(fields, _, _) => fields.iter().all(|ft| {
                            let inst = ft.instantiate(args);
                            is_reflexive_ty(r, typed, tr_id, &inst, visiting)
                        }),
                        _ => true,
                    }
                });
                visiting.remove(tid);
                ok
            }
        },
        Ty::Tuple(ts) => ts.iter().all(|t| is_reflexive_ty(r, typed, tr_id, t, visiting)),
        Ty::Record(row) => {
            let (fields, tail) = row.row_parts();
            tail == Ty::RowEmpty && fields.iter().all(|(_, fts)| fts.iter().all(|t| is_reflexive_ty(r, typed, tr_id, t, visiting)))
        }
        Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) | Ty::Fn(..) | Ty::RowEmpty | Ty::RowExt(..) | Ty::Error => false,
    }
}

/// Does a call expression invoke an unknown/first-class callee (function
/// parameter, closure variable, or computed expression) rather than a static
/// def, constructor, builtin, trait method, dot-call, or known local `fn`?
fn is_higher_order_call(r: &Resolved, typed: &Typed, local_fns: &HashMap<NodeId, (&FnDecl, SourceId)>, e: &Expr) -> bool {
    if typed.dot_calls.contains_key(&e.id) {
        return false;
    }
    let Some((callee, _)) = e.call_parts() else {
        return false;
    };
    match r.res.get(&callee.id) {
        Some(Res::Value(_)) => false,
        Some(Res::Local(LocalId(b))) if local_fns.contains_key(b) => false,
        _ => true,
    }
}

/// Operand type of a comparison operator or a call to a std comparison helper,
/// builtin `cmp`, or `Eq`/`Ord` trait method.
/// `len(x)` through the `std` `Len` trait on a built-in collection (an
/// `Array`, `String`, `Bytes` or a `std` collection type): a non-negative
/// count that never traps. A user `Len` impl, or a receiver whose type is
/// still a variable, is unknown code.
pub(crate) fn is_builtin_len_call(r: &Resolved, typed: &Typed, tr: crate::resolve::TraitId, arg: Option<&Expr>) -> bool {
    let t = r.trait_(tr);
    if t.name != "Len" || !r.modules[t.module].is_std() {
        return false;
    }
    let Some(ty) = arg.and_then(|a| typed.expr_types.get(&a.id)) else {
        return false;
    };
    match typed.subst.zonk(ty) {
        crate::types::Ty::Con(crate::types::TyCon::Array | crate::types::TyCon::String | crate::types::TyCon::Bytes, _) => true,
        crate::types::Ty::Con(crate::types::TyCon::Adt(tid), _) => {
            r.modules[r.ty(tid).module].is_std() && matches!(r.ty(tid).name.as_str(), "List" | "Dict" | "SortedDict" | "Set" | "Range")
        }
        _ => false,
    }
}

fn compare_call_arg_ty<'a>(r: &Resolved, typed: &'a Typed, e: &Expr) -> Option<&'a crate::types::Ty> {
    let is_cmp_builtin = |b: crate::resolve::BuiltinId| {
        let bi = &r.builtins[b.index()];
        bi.module.is_none() && bi.name == "cmp"
    };
    let is_cmp_trait = |tr: crate::resolve::TraitId| matches!(r.trait_(tr).name.as_str(), "Eq" | "Ord");
    if let Some(dc) = typed.dot_calls.get(&e.id) {
        let is_cmp = match dc {
            crate::infer::DotCall::Fn(ValueRef::Def(cd)) => is_std_compare_wrapper(r, *cd),
            crate::infer::DotCall::Fn(ValueRef::Builtin(b)) => is_cmp_builtin(*b),
            crate::infer::DotCall::Method(tr, _) => is_cmp_trait(*tr),
            _ => false,
        };
        if is_cmp {
            if let ExprKind::Call(callee, _) = &e.kind {
                if let ExprKind::Field(base, _, _) = &callee.kind {
                    return typed.expr_types.get(&base.id);
                }
            }
        }
        return None;
    }
    let (callee, args) = e.call_parts()?;
    let target_val = match r.res.get(&callee.id) {
        Some(Res::Value(v)) => Some(*v),
        _ => match typed.insts.get(&callee.id).map(|i| i.target) {
            Some(crate::infer::Target::Value(v)) => Some(v),
            _ => None,
        },
    };
    let is_cmp = match target_val {
        Some(ValueRef::Def(cd)) => is_std_compare_wrapper(r, cd),
        Some(ValueRef::Builtin(b)) => is_cmp_builtin(b),
        Some(ValueRef::Method(tr, _)) => is_cmp_trait(tr),
        _ => false,
    };
    if is_cmp {
        return args.first().and_then(|a| typed.expr_types.get(&a.id));
    }
    None
}

/// Collect custom `Eq`/`Ord` impl methods reachable through structural comparison on `ty`.
fn collect_compare_impl_defs(
    r: &Resolved,
    typed: &Typed,
    ty: &crate::types::Ty,
    out: &mut Vec<DefId>,
    visiting: &mut HashSet<crate::resolve::TypeId>,
) {
    use crate::types::{Ty, TyCon};
    let z = typed.subst.zonk(ty);
    match &z {
        Ty::Con(TyCon::Adt(tid), args) => {
            for tr_name in ["Eq", "Ord"] {
                if let Some(tr) = r.trait_named(tr_name) {
                    if let Some(crate::infer::Instance::Impl(imp, _)) = typed.instance_for(r, tr, &z) {
                        out.extend(r.impls[imp.index()].methods.iter().map(|(_, md)| *md));
                    }
                }
            }
            for a in args {
                collect_compare_impl_defs(r, typed, a, out, visiting);
            }
            if visiting.insert(*tid) {
                for cid in &r.ty(*tid).ctors {
                    if let Some(sc) = typed.ctor_schemes.get(cid.index()) {
                        if let Ty::Fn(fields, _, _) = &sc.ty {
                            for ft in fields {
                                let inst = ft.instantiate(args);
                                collect_compare_impl_defs(r, typed, &inst, out, visiting);
                            }
                        }
                    }
                }
                visiting.remove(tid);
            }
        }
        Ty::Con(_, args) | Ty::Tuple(args) => {
            for a in args {
                collect_compare_impl_defs(r, typed, a, out, visiting);
            }
        }
        Ty::Record(row) => {
            let (fields, _) = row.row_parts();
            for (_, fts) in fields {
                for ft in fts {
                    collect_compare_impl_defs(r, typed, &ft, out, visiting);
                }
            }
        }
        _ => {}
    }
}

/// Precompute every top-level definition and local `fn` that is recursive
/// (directly or mutually), contains a loop, calls an O(n) builtin/std helper,
/// performs a higher-order call or O(n) structural comparison, or transitively
/// reaches one.
fn compute_non_o1(
    r: &Resolved,
    typed: &Typed,
    local_fns: &HashMap<NodeId, (&FnDecl, SourceId)>,
) -> (HashSet<DefId>, HashSet<NodeId>) {
    let g = r.graph_with_dispatch();
    let mut non_o1: HashSet<DefId> = HashSet::new();
    let mut non_o1_locals: HashSet<NodeId> = HashSet::new();
    let mut local_to_local: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
    let mut local_to_def: HashMap<NodeId, Vec<DefId>> = HashMap::new();
    let mut def_to_local: HashMap<DefId, Vec<NodeId>> = HashMap::new();
    let mut extra_def_deps: HashMap<DefId, Vec<DefId>> = HashMap::new();

    let scan_body = |b: &Block,
                     is_std: bool,
                     direct_hit: &mut bool,
                     loc_deps: &mut Vec<NodeId>,
                     def_deps: &mut Vec<DefId>| {
        crate::totality::visit_block(b, &mut |x| {
            if let Some(u) = r.dispatch_uses.get(&x.id) {
                def_deps.extend(u.all.iter().copied());
            }
            match &x.kind {
                ExprKind::For { .. } | ExprKind::While { .. } | ExprKind::Binary(BinOp::Concat, ..) => {
                    *direct_hit = true;
                }
                ExprKind::Binary(BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge, a, _) => {
                    if let Some(ty) = typed.expr_types.get(&a.id) {
                        if !is_std && !is_o1_comparable_ty(r, typed, ty, None, &mut HashSet::new()) {
                            *direct_hit = true;
                        }
                        collect_compare_impl_defs(r, typed, ty, def_deps, &mut HashSet::new());
                    }
                }
                ExprKind::Call(..) | ExprKind::Binary(BinOp::Pipe, ..) => {
                    if is_higher_order_call(r, typed, local_fns, x) {
                        *direct_hit = true;
                    }
                    if let Some(crate::infer::DotCall::Fn(vref)) = typed.dot_calls.get(&x.id) {
                        match vref {
                            ValueRef::Builtin(bi_id) => {
                                let bi = &r.builtins[bi_id.index()];
                                if is_on_builtin(bi.name, bi.module) {
                                    *direct_hit = true;
                                }
                            }
                            ValueRef::Def(cd) => def_deps.push(*cd),
                            _ => {}
                        }
                    }
                    if let Some(arg_ty) = compare_call_arg_ty(r, typed, x) {
                        if !is_std && !is_o1_comparable_ty(r, typed, arg_ty, None, &mut HashSet::new()) {
                            *direct_hit = true;
                        }
                        collect_compare_impl_defs(r, typed, arg_ty, def_deps, &mut HashSet::new());
                    }
                    if let Some((callee, _)) = x.call_parts() {
                        if let Some(inst) = typed.insts.get(&callee.id) {
                            match inst.target {
                                crate::infer::Target::Value(ValueRef::Builtin(bi_id)) => {
                                    let bi = &r.builtins[bi_id.index()];
                                    if is_on_builtin(bi.name, bi.module) {
                                        *direct_hit = true;
                                    }
                                }
                                crate::infer::Target::Value(ValueRef::Def(cd)) => def_deps.push(cd),
                                _ => {}
                            }
                        }
                    }
                }
                ExprKind::Block(inner) => {
                    for s in &inner.stmts {
                        if let Stmt::Fn(lf) = s {
                            loc_deps.push(lf.id);
                        }
                    }
                }
                ExprKind::Var(_) => match r.res.get(&x.id) {
                    Some(Res::Value(ValueRef::Builtin(bi_id))) => {
                        let bi = &r.builtins[bi_id.index()];
                        if is_on_builtin(bi.name, bi.module) {
                            *direct_hit = true;
                        }
                    }
                    Some(Res::Value(ValueRef::Def(cd))) => def_deps.push(*cd),
                    Some(Res::Local(LocalId(lb))) if local_fns.contains_key(lb) => loc_deps.push(*lb),
                    _ => {}
                },
                _ => {}
            }
        });
        for s in &b.stmts {
            if let Stmt::Fn(lf) = s {
                loc_deps.push(lf.id);
            }
        }
    };

    // 1. Local functions: direct triggers and call edges.
    for (&lid, (lf, _)) in local_fns {
        let mut hit = false;
        let mut ldeps = Vec::new();
        let mut ddeps = Vec::new();
        scan_body(&lf.body, false, &mut hit, &mut ldeps, &mut ddeps);
        if hit {
            non_o1_locals.insert(lid);
        }
        local_to_local.insert(lid, ldeps);
        local_to_def.insert(lid, ddeps);
    }

    // Detect direct and mutual recursion among local `fn`s.
    for &start in local_fns.keys() {
        if non_o1_locals.contains(&start) {
            continue;
        }
        let mut seen = HashSet::new();
        let mut stack: Vec<NodeId> = local_to_local.get(&start).cloned().unwrap_or_default();
        while let Some(cur) = stack.pop() {
            if cur == start {
                non_o1_locals.insert(start);
                break;
            }
            if seen.insert(cur) {
                if let Some(nexts) = local_to_local.get(&cur) {
                    stack.extend(nexts.iter().copied());
                }
            }
        }
    }

    // 2. Top-level definitions: direct triggers and call edges.
    for d in &r.defs {
        if g.is_recursive(d.id) {
            non_o1.insert(d.id);
            continue;
        }
        if d.is_std && is_on_std_name(&d.name) {
            non_o1.insert(d.id);
            continue;
        }
        if is_std_compare_wrapper(r, d.id) || is_std_domain_pred(r, d.id) {
            continue;
        }
        if let Some(f) = r.fn_decl(d.id) {
            let mut hit = false;
            let mut ldeps = Vec::new();
            let mut ddeps = Vec::new();
            scan_body(&f.body, d.is_std, &mut hit, &mut ldeps, &mut ddeps);
            if hit {
                non_o1.insert(d.id);
            }
            if !ldeps.is_empty() {
                def_to_local.insert(d.id, ldeps);
            }
            if !ddeps.is_empty() {
                extra_def_deps.insert(d.id, ddeps);
            }
        }
    }

    // 3. Joint fixed-point propagation across top-level defs and local `fn`s.
    loop {
        let mut changed = false;
        for (&lid, ldeps) in &local_to_local {
            if non_o1_locals.contains(&lid) {
                continue;
            }
            let reaches_loc = ldeps.iter().any(|x| non_o1_locals.contains(x));
            let reaches_def = local_to_def.get(&lid).is_some_and(|ds| ds.iter().any(|d| non_o1.contains(d)));
            if reaches_loc || reaches_def {
                non_o1_locals.insert(lid);
                changed = true;
            }
        }
        for d in &r.defs {
            if non_o1.contains(&d.id) || is_std_compare_wrapper(r, d.id) || is_std_domain_pred(r, d.id) {
                continue;
            }
            let reaches_graph = g.deps(d.id).iter().any(|dep| non_o1.contains(dep));
            let reaches_extra = extra_def_deps.get(&d.id).is_some_and(|ds| ds.iter().any(|dep| non_o1.contains(dep)));
            let reaches_local = def_to_local.get(&d.id).is_some_and(|ls| ls.iter().any(|lid| non_o1_locals.contains(lid)));
            if reaches_graph || reaches_extra || reaches_local {
                non_o1.insert(d.id);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    (non_o1, non_o1_locals)
}

fn unwrap_trivial<'a>(mut e: &'a Expr) -> &'a Expr {
    loop {
        match &e.kind {
            ExprKind::Block(b) if b.stmts.is_empty() => {
                if let Some(t) = &b.tail {
                    e = t;
                } else {
                    return e;
                }
            }
            ExprKind::Ascribe(inner, _) => e = inner,
            _ => return e,
        }
    }
}

fn same_pure_atom(r: &Resolved, a: &Expr, b: &Expr) -> bool {
    let a = unwrap_trivial(a);
    let b = unwrap_trivial(b);
    match (&a.kind, &b.kind) {
        (ExprKind::Int(x), ExprKind::Int(y)) => x == y,
        (ExprKind::Bool(x), ExprKind::Bool(y)) => x == y,
        (ExprKind::Str(x), ExprKind::Str(y)) => x == y,
        (ExprKind::Unit, ExprKind::Unit) => true,
        (ExprKind::Var(pa), ExprKind::Var(pb)) => match (r.res.get(&a.id), r.res.get(&b.id)) {
            (Some(ra), Some(rb)) => ra == rb,
            _ => pa.qual == pb.qual && pa.name == pb.name,
        },
        _ => false,
    }
}

/// Every local `fn` declared anywhere inside an item, by binder.
fn collect_local_fns<'a>(item: &'a Item, out: &mut HashMap<NodeId, &'a FnDecl>) {
    fn block<'a>(b: &'a Block, out: &mut HashMap<NodeId, &'a FnDecl>) {
        for s in &b.stmts {
            match s {
                Stmt::Fn(f) => {
                    out.insert(f.id, f);
                    for c in &f.contracts {
                        expr(&c.expr, out);
                    }
                    block(&f.body, out);
                }
                Stmt::Let { value, .. } | Stmt::Var { value, .. } => expr(value, out),
                Stmt::Assign { target, value, .. } => {
                    for seg in &target.segs {
                        if let PlaceSeg::Index(i) = seg {
                            expr(i, out);
                        }
                    }
                    expr(value, out);
                }
                Stmt::With { expr: e, .. } | Stmt::Expr(e) => expr(e, out),
            }
        }
        if let Some(t) = &b.tail {
            expr(t, out);
        }
    }
    fn expr<'a>(e: &'a Expr, out: &mut HashMap<NodeId, &'a FnDecl>) {
        crate::totality::for_each_child(e, &mut |c| match c {
            Child::Expr(x) => expr(x, out),
            Child::Block(b) => block(b, out),
        });
    }
    match &item.kind {
        ItemKind::Fn(f) => {
            for c in &f.contracts {
                expr(&c.expr, out);
            }
            block(&f.body, out);
        }
        ItemKind::Impl(i) => {
            for f in &i.methods {
                for c in &f.contracts {
                    expr(&c.expr, out);
                }
                block(&f.body, out);
            }
        }
        ItemKind::Let(l) => expr(&l.value, out),
        ItemKind::Test(t) => block(&t.body, out),
        ItemKind::Prop(pr) => block(&pr.body, out),
        _ => {}
    }
}

/// Collect every local `var` binder mutated anywhere inside `b`, including
/// any in-scope captured `var` that a call, handler, or `with` block could
/// mutate indirectly (TT-2B soundness).
fn collect_assigned_vars_block(r: &Resolved, b: &Block, out: &mut HashSet<NodeId>) {
    for s in &b.stmts {
        match s {
            Stmt::Let { value, .. } | Stmt::Var { value, .. } => collect_assigned_vars_expr(r, value, out),
            Stmt::Assign { target, value, .. } => {
                if let Some(Res::Local(LocalId(id))) = r.res.get(&target.id) {
                    out.insert(*id);
                }
                for seg in &target.segs {
                    if let PlaceSeg::Index(i) = seg {
                        collect_assigned_vars_expr(r, i, out);
                    }
                }
                collect_assigned_vars_expr(r, value, out);
            }
            Stmt::With { expr, .. } => {
                if let Some(wc) = r.with_crossings.get(&expr.id) {
                    out.extend(wc.vars.iter().copied());
                }
                out.extend(r.captured_vars.iter().copied());
                collect_assigned_vars_expr(r, expr, out);
            }
            Stmt::Fn(_) => {}
            Stmt::Expr(e) => collect_assigned_vars_expr(r, e, out),
        }
    }
    if let Some(t) = &b.tail {
        collect_assigned_vars_expr(r, t, out);
    }
}

fn collect_assigned_vars_expr(r: &Resolved, e: &Expr, out: &mut HashSet<NodeId>) {
    if matches!(e.kind, ExprKind::Lambda(..)) {
        return;
    }
    if matches!(e.kind, ExprKind::Call(..) | ExprKind::Handle(..)) {
        out.extend(r.captured_vars.iter().copied());
    }
    crate::totality::for_each_child(e, &mut |c| match c {
        Child::Expr(x) => collect_assigned_vars_expr(r, x, out),
        Child::Block(b) => collect_assigned_vars_block(r, b, out),
    });
}

/// Classify mutated outer `var`s inside `b` into `(mut_val, mut_len, mut_keys)`
/// so loop analysis preserves `len(xs)` for element-only array updates `xs[i] = v`
/// while soundly invalidating lengths/keys on whole reassignments.
fn collect_mutated_kinds_block(r: &Resolved, typed: &Typed, b: &Block) -> (HashSet<NodeId>, HashSet<NodeId>, HashSet<NodeId>) {
    let mut mut_val = HashSet::new();
    let mut mut_len = HashSet::new();
    let mut mut_keys = HashSet::new();
    fn visit_b(r: &Resolved, typed: &Typed, b: &Block, mv: &mut HashSet<NodeId>, ml: &mut HashSet<NodeId>, mk: &mut HashSet<NodeId>) {
        for s in &b.stmts {
            match s {
                Stmt::Let { value, .. } | Stmt::Var { value, .. } => visit_e(r, typed, value, mv, ml, mk),
                Stmt::Assign { target, op, value, .. } => {
                    if let Some(Res::Local(LocalId(id))) = r.res.get(&target.id) {
                        let root_ty = typed.binder_types.get(id).map(|t| typed.subst.zonk(t));
                        let is_arr = matches!(root_ty, Some(crate::types::Ty::Con(crate::types::TyCon::Array, _)));
                        let is_dict = matches!(
                            root_ty,
                            Some(crate::types::Ty::Con(crate::types::TyCon::Adt(tid), _))
                                if r.modules[r.ty(tid).module].is_std()
                                    && matches!(r.ty(tid).name.as_str(), "Dict" | "SortedDict")
                        );
                        if op.is_none() && target.segs.len() == 1 && matches!(target.segs[0], PlaceSeg::Index(_)) {
                            if is_arr {
                                mv.insert(*id);
                            } else if is_dict {
                                mv.insert(*id);
                                ml.insert(*id);
                            } else {
                                mv.insert(*id);
                                ml.insert(*id);
                                mk.insert(*id);
                            }
                        } else {
                            mv.insert(*id);
                            ml.insert(*id);
                            mk.insert(*id);
                        }
                    }
                    for seg in &target.segs {
                        if let PlaceSeg::Index(i) = seg {
                            visit_e(r, typed, i, mv, ml, mk);
                        }
                    }
                    visit_e(r, typed, value, mv, ml, mk);
                }
                Stmt::With { expr, .. } => {
                    if let Some(wc) = r.with_crossings.get(&expr.id) {
                        for &v in &wc.vars {
                            mv.insert(v);
                            ml.insert(v);
                            mk.insert(v);
                        }
                    }
                    for &v in &r.captured_vars {
                        mv.insert(v);
                        ml.insert(v);
                        mk.insert(v);
                    }
                    visit_e(r, typed, expr, mv, ml, mk);
                }
                Stmt::Fn(_) => {}
                Stmt::Expr(e) => visit_e(r, typed, e, mv, ml, mk),
            }
        }
        if let Some(t) = &b.tail {
            visit_e(r, typed, t, mv, ml, mk);
        }
    }
    fn visit_e(r: &Resolved, typed: &Typed, e: &Expr, mv: &mut HashSet<NodeId>, ml: &mut HashSet<NodeId>, mk: &mut HashSet<NodeId>) {
        if matches!(e.kind, ExprKind::Lambda(..)) {
            return;
        }
        if matches!(e.kind, ExprKind::Call(..) | ExprKind::Handle(..)) {
            for &v in &r.captured_vars {
                mv.insert(v);
                ml.insert(v);
                mk.insert(v);
            }
        }
        crate::totality::for_each_child(e, &mut |c| match c {
            Child::Expr(x) => visit_e(r, typed, x, mv, ml, mk),
            Child::Block(b) => visit_b(r, typed, b, mv, ml, mk),
        });
    }
    visit_b(r, typed, b, &mut mut_val, &mut mut_len, &mut mut_keys);
    (mut_val, mut_len, mut_keys)
}

fn describe(s: ContractStatus, what: &str) -> String {
    match s {
        ContractStatus::Proved => format!("{} proved statically; check erased", what),
        ContractStatus::RuntimeCheck => format!("{} checked at run time", what),
        ContractStatus::FailedStatic => format!("{} is statically false", what),
    }
}

impl<'r> Prover<'r> {
    /// TT-2B soundness: any call, closure, local `fn`, handler, or `with`
    /// continuation can mutate any in-scope captured `var` (`LocalState@sk`),
    /// so its abstract value, length, and key facts must be invalidated.
    fn invalidate_captured_vars(&self, env: &mut Env) {
        if self.r.captured_vars.is_empty() {
            return;
        }
        let live: Vec<NodeId> = self
            .r
            .captured_vars
            .iter()
            .copied()
            .filter(|id| env.get(id).is_some())
            .collect();
        for id in live {
            env.mutations.push(id);
            env.invalidate_var_full(id);
        }
    }
    /// Reject non-O(1) constructs in ordinary (non-`spec`) `requires`/`ensures`:
    /// loops, recursive functions (including transitive and local recursion),
    /// higher-order calls, O(n) collection/string builtins, and structural
    /// comparisons on non-scalar or recursive types.
    fn check_o1_contract(&mut self, fn_name: &str, enclosing_def: Option<DefId>, enclosing_local: Option<NodeId>, c: &Contract, source: SourceId) {
        let r = self.r;
        let g = r.graph_with_dispatch();
        let mut violation: Option<(Span, String)> = None;
        crate::totality::visit_expr(&c.expr, &mut |x| {
            if violation.is_some() {
                return;
            }
            if !is_index_has_expr(r, self.typed, x) {
                if let Some(u) = r.dispatch_uses.get(&x.id) {
                    if let Some(y) = u.all.iter().find(|y| self.non_o1.contains(y) && !enclosing_def.is_some_and(|ed| g.scc(ed).contains(y))) {
                        violation = Some((x.span, format!("calls `{}` (recursive or O(n))", r.def(*y).name)));
                        return;
                    }
                }
            }
            match &x.kind {
                ExprKind::For { .. } => {
                    violation = Some((x.span, "contains a `for` loop".into()));
                }
                ExprKind::While { .. } => {
                    violation = Some((x.span, "contains a `while` loop".into()));
                }
                ExprKind::Binary(BinOp::Concat, ..) => {
                    violation = Some((x.span, "uses `++` (O(n) concatenation)".into()));
                }
                ExprKind::Binary(op @ (BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge), a, _) => {
                    if let Some(ty) = self.typed.expr_types.get(&a.id) {
                        if !is_o1_comparable_ty(r, self.typed, ty, Some(&self.non_o1), &mut HashSet::new()) {
                            violation = Some((x.span, format!("uses `{}` on a non-scalar or recursive type (O(n) structural comparison)", op.as_str())));
                        }
                    }
                }
                ExprKind::Call(..) | ExprKind::Binary(BinOp::Pipe, ..) => {
                    if is_higher_order_call(r, self.typed, &self.local_fns, x) {
                        violation = Some((x.span, "calls a higher-order function parameter or closure (unbounded cost)".into()));
                        return;
                    }
                    if let Some(arg_ty) = compare_call_arg_ty(r, self.typed, x) {
                        if !is_o1_comparable_ty(r, self.typed, arg_ty, Some(&self.non_o1), &mut HashSet::new()) {
                            violation = Some((x.span, "compares a non-scalar or recursive type (O(n) structural comparison)".into()));
                            return;
                        }
                    }
                    if let Some(crate::infer::DotCall::Fn(vref)) = self.typed.dot_calls.get(&x.id) {
                        match vref {
                            ValueRef::Builtin(b) => {
                                let bi = &r.builtins[b.index()];
                                if is_on_builtin(bi.name, bi.module) {
                                    let full = match bi.module {
                                        Some(m) => format!("{}::{}", m, bi.name),
                                        None => bi.name.to_string(),
                                    };
                                    violation = Some((x.span, format!("calls `{}` (an O(n) operation)", full)));
                                    return;
                                }
                            }
                            ValueRef::Def(callee) => {
                                if self.non_o1.contains(callee) && !enclosing_def.is_some_and(|ed| g.scc(ed).contains(callee)) {
                                    violation = Some((x.span, format!("calls `{}` (recursive or O(n))", r.def(*callee).name)));
                                    return;
                                }
                            }
                            _ => {}
                        }
                    }
                    if let Some((callee, _)) = x.call_parts() {
                        if let Some(inst) = self.typed.insts.get(&callee.id) {
                            match inst.target {
                                crate::infer::Target::Value(ValueRef::Builtin(b)) => {
                                    let bi = &r.builtins[b.index()];
                                    if is_on_builtin(bi.name, bi.module) {
                                        let full = match bi.module {
                                            Some(m) => format!("{}::{}", m, bi.name),
                                            None => bi.name.to_string(),
                                        };
                                        violation = Some((x.span, format!("calls `{}` (an O(n) operation)", full)));
                                    }
                                }
                                crate::infer::Target::Value(ValueRef::Def(cd)) => {
                                    if self.non_o1.contains(&cd) && !enclosing_def.is_some_and(|ed| g.scc(ed).contains(&cd)) {
                                        violation = Some((x.span, format!("calls `{}` (recursive or O(n))", r.def(cd).name)));
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
                ExprKind::Block(b) => {
                    for s in &b.stmts {
                        if let Stmt::Fn(lf) = s {
                            if self.non_o1_locals.contains(&lf.id) {
                                violation = Some((lf.span, format!("defines recursive or O(n) local function `{}`", lf.name)));
                                return;
                            }
                        }
                    }
                }
                ExprKind::Var(_) => match r.res.get(&x.id) {
                    Some(Res::Value(ValueRef::Builtin(b))) => {
                        let bi = &r.builtins[b.index()];
                        if is_on_builtin(bi.name, bi.module) {
                            let full = match bi.module {
                                Some(m) => format!("{}::{}", m, bi.name),
                                None => bi.name.to_string(),
                            };
                            violation = Some((x.span, format!("calls `{}` (an O(n) operation)", full)));
                        }
                    }
                    Some(Res::Value(ValueRef::Def(callee))) => {
                        if self.non_o1.contains(callee) && !enclosing_def.is_some_and(|ed| g.scc(ed).contains(callee)) {
                            violation = Some((x.span, format!("calls `{}` (recursive or O(n))", r.def(*callee).name)));
                        }
                    }
                    Some(Res::Local(LocalId(b))) => {
                        if Some(*b) != enclosing_local {
                            if let Some((lf, _)) = self.local_fns.get(b) {
                                if self.non_o1_locals.contains(b) {
                                    violation = Some((x.span, format!("calls local function `{}` (recursive or O(n))", lf.name)));
                                }
                            }
                        }
                    }
                    _ => {}
                },
                _ => {}
            }
        });
        if let Some((vspan, why)) = violation {
            let spec_kw = match c.kind {
                ContractKind::Requires => "spec requires",
                ContractKind::Ensures => "spec ensures",
                _ => "spec requires",
            };
            self.diags.push(
                Diagnostic::error(
                    "E_RECURSIVE_CONTRACT",
                    source,
                    vspan,
                    format!(
                        "This `{}` on `{}` {} — ordinary contracts must be non-recursive O(1) pure predicates.",
                        c.kind.as_str(),
                        fn_name,
                        why
                    ),
                )
                .with_hint(format!(
                    "Use `{}` for recursive or O(n) specifications (checked in `ker test`, `ker prop`, and debug builds; erased in `--release` and never assumed by the prover).",
                    spec_kw
                )),
            );
        }
    }

    /// Warn (`W_VACUOUS_CONTRACT`) on trivially vacuous contracts such as
    /// `requires true`, `ensures true`, `ensures result == result`, `invariant true`.
    fn check_vacuous(&mut self, kind_label: &str, owner: &str, expr: &Expr, span: Span, source: SourceId) {
        let e = unwrap_trivial(expr);
        let why = match &e.kind {
            ExprKind::Bool(true) => Some("it is literally `true`"),
            ExprKind::Unary(UnOp::Not, inner) if matches!(unwrap_trivial(inner).kind, ExprKind::Bool(false)) => Some("`not false` is always `true`"),
            ExprKind::Binary(op @ (BinOp::Eq | BinOp::Le | BinOp::Ge), a, b) if same_pure_atom(self.r, a, b) => {
                // Only warn when the operand's type is statically known reflexive
                // (`Float`/`F32` included under Law Zero): excludes type
                // variables and any type with a custom `Eq`/`Ord` impl.
                let tr_id = self.r.trait_named(if *op == BinOp::Eq { "Eq" } else { "Ord" });
                let reflexive = self.typed.expr_types.get(&a.id).is_some_and(|t| {
                    is_reflexive_ty(self.r, self.typed, tr_id, t, &mut HashSet::new())
                });
                if reflexive { Some("comparing a pure value to itself is always `true`") } else { None }
            }
            _ => None,
        };
        if let Some(why) = why {
            self.diags.push(
                Diagnostic::warning(
                    "W_VACUOUS_CONTRACT",
                    source,
                    span,
                    format!("This `{}` on `{}` is vacuous ({}).", kind_label, owner, why),
                )
                .with_hint("Write a meaningful property or remove this vacuous contract."),
            );
        }
    }

    fn local(&self, e: &Expr) -> Option<NodeId> {
        match self.r.res.get(&e.id) {
            Some(Res::Local(LocalId(b))) => Some(*b),
            _ => None,
        }
    }

    /// Fable H2: whether running non-`total` `f` may trap on a *domain*
    /// obligation it does not prove: an index or key, a divisor, a callee's
    /// `requires`, an `assert`, or a call to another such function (Int
    /// overflow is not a domain obligation). The body is walked exactly as
    /// a `total fn` body would be, and any `E_TOTAL_OBLIGATION` it raises
    /// is the answer; those diagnostics are then discarded.
    fn domain_traps(&mut self, f: &'r FnDecl, source: SourceId) -> bool {
        if let Some(&b) = self.domain_cache.get(&f.id) {
            return b;
        }
        if self.domain_probing.contains(&f.id) {
            // Recursion adds no obligation site the probe in progress
            // won't see; the answer is just not final yet.
            self.domain_cycle = true;
            return false;
        }
        if self.domain_probing.len() > 16 {
            return true;
        }
        self.domain_probing.push(f.id);
        let outer_cycle = std::mem::replace(&mut self.domain_cycle, false);
        let n_diags = self.diags.len();
        let outer_report = std::mem::replace(&mut self.report_calls, true);
        let outer_total = std::mem::replace(&mut self.in_total, true);
        let outer_name = std::mem::replace(&mut self.cur_fn_name, f.name.clone());
        let outer_dec = self.cur_decreases.take();
        let outer_dec_ok = std::mem::replace(&mut self.decreases_all_proved, true);
        let outer_source = std::mem::replace(&mut self.source, source);
        let outer_trap = std::mem::replace(&mut self.trap, false);
        let outer_stale = std::mem::take(&mut self.stale);
        let outer_checking = std::mem::take(&mut self.checking);
        let mut env = Env::new();
        for prm in &f.params {
            env.insert(prm.id, AV::Top);
        }
        for c in &f.contracts {
            if c.kind == ContractKind::Requires {
                self.assume(&c.expr, true, &mut env);
            }
        }
        self.eval_fn_body(&f.body, &mut env);
        let traps = self.diags[n_diags..].iter().any(|d| d.code == "E_TOTAL_OBLIGATION");
        self.diags.truncate(n_diags);
        self.report_calls = outer_report;
        self.in_total = outer_total;
        self.cur_fn_name = outer_name;
        self.cur_decreases = outer_dec;
        self.decreases_all_proved = outer_dec_ok;
        self.source = outer_source;
        self.trap = outer_trap;
        self.stale = outer_stale;
        self.checking = outer_checking;
        self.domain_probing.pop();
        let cycle = std::mem::replace(&mut self.domain_cycle, outer_cycle);
        if traps || !cycle || self.domain_probing.is_empty() {
            self.domain_cache.insert(f.id, traps);
        } else {
            self.domain_cycle = true;
        }
        traps
    }

    /// Fable H2: inside a `total fn`, a call to non-`total` `f` whose body
    /// may trap on an unproved domain obligation.
    fn check_total_callee(&mut self, span: Span, f: &'r FnDecl, source: SourceId) {
        if !(self.report_calls && self.in_total) || f.is_total || !self.domain_traps(f, source) {
            return;
        }
        self.diags.push(
            Diagnostic::error(
                "E_TOTAL_OBLIGATION",
                self.source,
                span,
                format!(
                    "Cannot prove that `{}` does not trap inside `total fn {}`: `{}` is not `total` and has an unproved domain obligation (an index, key, divisor, precondition or `assert`).",
                    f.name, self.cur_fn_name, f.name
                ),
            )
            .with_hint(format!("Mark `{}` as `total fn` so its preconditions are checked statically, or guard the domain condition directly.", f.name)),
        );
    }

    /// Fable M3: inside a `total fn`, a callable used as a first-class value
    /// (passed to `map`, bound with `let`, put in an array, ...) whose domain
    /// obligations cannot be discharged at indirect call sites:
    /// - a function (even `total fn`) with a non-spec `requires` precondition,
    /// - a non-`total` function whose body has an unproved domain obligation,
    /// - a domain-trapping builtin (`int::quot`, `int::rem`, `array::dot`,
    ///   `str::slice`, `str::split`, `set`) or `Index::index` / `IndexSet::set_at`.
    /// Direct calls never evaluate their callee here; they are checked in `call`.
    fn check_total_fn_value(&mut self, e: &Expr) {
        if !(self.report_calls && self.in_total) {
            return;
        }
        let (f, source, is_total_impl) = match self.r.res.get(&e.id) {
            Some(Res::Value(ValueRef::Def(d))) if matches!(self.r.def(*d).kind, DefKind::Fn) => match self.r.fn_decl(*d) {
                Some(f) => (f, self.r.def(*d).source, self.total_impl_methods.contains(d)),
                None => return,
            },
            Some(Res::Local(LocalId(b))) => match self.local_fns.get(b) {
                Some(&(f, source)) => (f, source, false),
                None => return,
            },
            Some(Res::Value(ValueRef::Builtin(b))) => {
                let bi = &self.r.builtins[b.index()];
                let domain_builtin = matches!(
                    (bi.module, bi.name),
                    (Some("int"), "quot" | "rem")
                        | (Some("array"), "dot")
                        | (Some("str"), "slice" | "split")
                        | (None, "set")
                );
                if domain_builtin {
                    let full = match bi.module {
                        Some(m) => format!("{m}::{}", bi.name),
                        None => bi.name.to_string(),
                    };
                    self.diags.push(
                        Diagnostic::error(
                            "E_TOTAL_OBLIGATION",
                            self.source,
                            e.span,
                            format!(
                                "Cannot prove that `{full}` does not trap inside `total fn {}`: `{full}` is used as a value and has a domain precondition that cannot be checked at indirect call sites.",
                                self.cur_fn_name
                            ),
                        )
                        .with_hint(format!("Wrap `{full}` in a lambda that checks its domain precondition before calling `{full}` directly.")),
                    );
                }
                return;
            }
            Some(Res::Value(ValueRef::Method(tr, idx))) => {
                let ti = self.r.trait_(*tr);
                let is_domain_method = self.r.modules[ti.module].is_std()
                    && ((ti.name == "Index" && ti.methods.get(*idx as usize).is_some_and(|m| m.name == "index"))
                        || (ti.name == "IndexSet" && ti.methods.get(*idx as usize).is_some_and(|m| m.name == "set_at")));
                if is_domain_method {
                    let mname = &ti.methods[*idx as usize].name;
                    self.diags.push(
                        Diagnostic::error(
                            "E_TOTAL_OBLIGATION",
                            self.source,
                            e.span,
                            format!(
                                "Cannot prove that `{mname}` does not trap inside `total fn {}`: `{mname}` is used as a value and has an indexing precondition that cannot be checked at indirect call sites.",
                                self.cur_fn_name
                            ),
                        )
                        .with_hint(format!("Wrap `{mname}` in a lambda that checks `.has(...)` before calling it directly.")),
                    );
                }
                return;
            }
            _ => return,
        };
        if f.contracts.iter().any(|c| c.kind == ContractKind::Requires) {
            self.diags.push(
                Diagnostic::error(
                    "E_TOTAL_OBLIGATION",
                    self.source,
                    e.span,
                    format!(
                        "Cannot prove that `{}` does not trap inside `total fn {}`: `{}` is used as a value and has a `requires` precondition that cannot be checked at indirect call sites.",
                        f.name, self.cur_fn_name, f.name
                    ),
                )
                .with_hint(format!("Wrap `{}` in a lambda that checks its `requires` condition before calling `{}` directly.", f.name, f.name)),
            );
            return;
        }
        if f.is_total || is_total_impl || !self.domain_traps(f, source) {
            return;
        }
        self.diags.push(
            Diagnostic::error(
                "E_TOTAL_OBLIGATION",
                self.source,
                e.span,
                format!(
                    "Cannot prove that `{}` does not trap inside `total fn {}`: `{}` is used as a value, is not `total`, and has an unproved domain obligation (an index, key, divisor, precondition or `assert`).",
                    f.name, self.cur_fn_name, f.name
                ),
            )
            .with_hint(format!("Mark `{}` as `total fn` so its preconditions are checked statically, or guard the domain condition inside it.", f.name)),
        );
    }

    /// Fable M2: an `assert` inside a `total fn` must be proved statically.
    fn check_total_assert(&mut self, span: Span, cond: &Expr, v: &AV) {
        if !(self.report_calls && self.in_total) || *v == AV::Bool(Some(true)) {
            return;
        }
        let c_s = crate::fmt::expr_to_string(cond);
        self.diags.push(
            Diagnostic::error(
                "E_TOTAL_OBLIGATION",
                self.source,
                span,
                format!("Cannot prove `assert {c_s}` inside `total fn {}`: a `total fn` may not trap on unproved assertions.", self.cur_fn_name),
            )
            .with_hint("Lift the condition into `requires`, handle it with `if`, or remove `total`."),
        );
    }

    /// Evaluate `e`, also returning every outer local the evaluation may
    /// have mutated (assignments in a block, calls that may write a
    /// captured `var`, ...).
    fn eval_tracked(&mut self, e: &'r Expr, env: &mut Env) -> (AV, HashSet<NodeId>) {
        let start = env.mutations.len();
        let v = self.eval(e, env);
        let mutated = env.mutations[start..].iter().copied().collect();
        (v, mutated)
    }

    /// [`Prover::assume`] for a condition whose evaluation mutated
    /// `mutated` (from [`Prover::eval_tracked`]): facts that mention a
    /// mutated local are not derived, since they would be stale.
    fn assume_guarded(&mut self, cond: &'r Expr, truth: bool, env: &mut Env, mutated: &HashSet<NodeId>) {
        if mutated.is_empty() {
            return self.assume(cond, truth, env);
        }
        let mut stale = self.stale.clone();
        stale.extend(mutated.iter().copied());
        let outer = std::mem::replace(&mut self.stale, stale);
        self.assume(cond, truth, env);
        self.stale = outer;
    }

    /// Whether `e` reads a local in `self.stale` (conservatively true for
    /// anything containing a block or lambda body).
    fn mentions_stale(&self, e: &Expr) -> bool {
        if self.stale.is_empty() {
            return false;
        }
        if self.local(e).is_some_and(|id| self.stale.contains(&id)) {
            return true;
        }
        let mut hit = false;
        crate::totality::for_each_child(e, &mut |c| match c {
            Child::Expr(x) => hit = hit || self.mentions_stale(x),
            Child::Block(_) => hit = true,
        });
        hit
    }

    /// Evaluate a contract condition: its abstract value and whether
    /// evaluating it may trap.
    fn eval_cond(&mut self, e: &'r Expr, env: &mut Env) -> (AV, bool) {
        let outer_trap = std::mem::replace(&mut self.trap, false);
        let outer_ret = self.returned.take();
        let outer_div = std::mem::replace(&mut self.diverged, false);
        let v = self.eval(e, env);
        let may_trap = std::mem::replace(&mut self.trap, outer_trap);
        self.returned = outer_ret;
        self.diverged = outer_div;
        (v, may_trap)
    }

    /// Run `f` without letting traps, returns or divergence inside it count
    /// (code that is only defined here, such as a lambda or local function body).
    fn not_run<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        let outer_trap = self.trap;
        let outer_ret = self.returned.take();
        let outer_div = std::mem::replace(&mut self.diverged, false);
        let v = f(self);
        self.trap = outer_trap;
        self.returned = outer_ret;
        self.diverged = outer_div;
        v
    }

    /// Evaluate a function body, joining any early `return` values with the
    /// fallthrough result (or returning the joined `return` values alone when
    /// the body cannot fall through).
    fn eval_fn_body(&mut self, b: &'r Block, env: &mut Env) -> AV {
        let outer_ret = self.returned.take();
        let outer_div = std::mem::replace(&mut self.diverged, false);
        let fallthrough = self.eval_block(b, env);
        let body_div = std::mem::replace(&mut self.diverged, outer_div);
        let ret = std::mem::replace(&mut self.returned, outer_ret);
        match (body_div, ret) {
            (true, Some(r)) => r,
            (true, None) => AV::Top,
            (false, Some(r)) => fallthrough.join(r),
            (false, None) => fallthrough,
        }
    }

    /// The (zonked) type a built-in operator is used at, when known.
    fn operand_ty(&self, e: &Expr) -> Option<crate::types::Ty> {
        use crate::infer::Target;
        use crate::types::Ty;
        let inst = self.typed.insts.get(&e.id)?;
        match (&inst.target, self.typed.subst.zonk(&inst.ty)) {
            (Target::Value(_), Ty::Fn(ps, _, _)) => ps.first().cloned(),
            _ => None,
        }
    }

    /// Refine `env` assuming `cond` evaluates to `truth`.
    fn assume(&mut self, cond: &'r Expr, truth: bool, env: &mut Env) {
        let cond = unwrap_trivial(cond);
        match &cond.kind {
            ExprKind::Unary(UnOp::Not, x) => self.assume(x, !truth, env),
            ExprKind::Binary(BinOp::And, a, b) if truth => {
                self.assume(a, true, env);
                self.assume(b, true, env);
            }
            ExprKind::Binary(BinOp::Or, a, b) if !truth => {
                self.assume(a, false, env);
                self.assume(b, false, env);
            }
            ExprKind::Binary(op @ (BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne), a, b) => {
                let op = if truth { *op } else { negate(*op) };
                // Handle `cond == true` / `cond == false` / `cond != true` / `cond != false`.
                if matches!(op, BinOp::Eq | BinOp::Ne) {
                    if let ExprKind::Bool(bv) = unwrap_trivial(b).kind {
                        let want = if op == BinOp::Eq { bv } else { !bv };
                        self.assume(a, want, env);
                        return;
                    }
                    if let ExprKind::Bool(av) = unwrap_trivial(a).kind {
                        let want = if op == BinOp::Eq { av } else { !av };
                        self.assume(b, want, env);
                        return;
                    }
                }
                if self.mentions_stale(a) || self.mentions_stale(b) {
                    return;
                }
                let quiet = self.report_calls;
                self.report_calls = false;
                let m = env.mark();
                let av = self.eval(a, env).iv();
                env.undo(m);
                let bv = self.eval(b, env).iv();
                env.undo(m);
                self.report_calls = quiet;
                if let Some(x) = self.local(a) {
                    let cur = env.get(&x).cloned().unwrap_or(AV::Top);
                    if let Some(r) = refine_with_cur(op, cur.iv(), bv) {
                        env.insert(x, AV::Int(cur.iv().meet(r)));
                    }
                }
                if let Some(y) = self.local(b) {
                    let cur = env.get(&y).cloned().unwrap_or(AV::Top);
                    if let Some(r) = refine_with_cur(flip(op), cur.iv(), av) {
                        env.insert(y, AV::Int(cur.iv().meet(r)));
                    }
                }
                // Symbolic difference-logic refinement.
                self.assume_relational(op, a, b, env);
            }
            _ => {
                if truth && !self.mentions_stale(cond) {
                    if let Some((coll, key, is_array_has)) = self.membership_call(cond) {
                        if let Some(cid) = self.local(coll) {
                            if let Some(ka) = self.key_atom(key) {
                                env.add_has_key(cid, ka);
                            }
                            env.add_edge(Atom::Zero, Atom::Len(cid), -1);
                            if is_array_has {
                                if let Some((u, c)) = self.eval_linear(key, env).and_then(Linear::as_atom_offset) {
                                    env.add_edge(Atom::Zero, u, c);
                                    env.add_edge(u, Atom::Len(cid), -1 - c);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn assume_relational(&self, op: BinOp, a: &Expr, b: &Expr, env: &mut Env) {
        let (Some(la), Some(lb)) = (self.eval_linear(a, env), self.eval_linear(b, env)) else {
            return;
        };
        let Some(diff) = la.sub(lb) else { return };
        // `a op b`  <==>  `diff op 0`.
        let (u, v, c) = match diff {
            Linear::Const(_) => return,
            Linear::Single(u, c) => (u, Atom::Zero, c),
            Linear::Diff(u, v, c) => (u, v, c),
        };
        // `(u - v) + c op 0`  <==>  `u - v op -c`.
        let rhs = -c;
        match op {
            BinOp::Lt => env.add_edge(u, v, rhs.saturating_sub(1)),
            BinOp::Le => env.add_edge(u, v, rhs),
            BinOp::Gt => env.add_edge(v, u, (-rhs).saturating_sub(1)),
            BinOp::Ge => env.add_edge(v, u, -rhs),
            BinOp::Eq => env.add_eq(u, v, rhs),
            BinOp::Ne => {
                if v == Atom::Zero && rhs == 0 {
                    env.add_neq_zero(u);
                } else if u == Atom::Zero && rhs == 0 {
                    env.add_neq_zero(v);
                } else {
                    if env.diff_ub(u, v).is_some_and(|w| w == rhs) {
                        env.add_edge(u, v, rhs.saturating_sub(1));
                    }
                    if env.diff_ub(v, u).is_some_and(|w| w == -rhs) {
                        env.add_edge(v, u, (-rhs).saturating_sub(1));
                    }
                }
            }
            _ => {}
        }
    }

    fn key_atom(&self, e: &Expr) -> Option<KeyAtom> {
        let e = unwrap_trivial(e);
        match &e.kind {
            ExprKind::Var(_) => self.local(e).map(KeyAtom::Local),
            ExprKind::Int(n) => Some(KeyAtom::Int(*n)),
            ExprKind::Str(s) => Some(KeyAtom::Str(s.clone())),
            ExprKind::Bool(b) => Some(KeyAtom::Bool(*b)),
            _ => None,
        }
    }

    /// Extract the receiver collection of a built-in `len(x)` / `x.len()` /
    /// `array::len(x)` / `dict::len(x)` / ... call.
    fn len_target<'a>(&self, e: &'a Expr) -> Option<&'a Expr> {
        let e = unwrap_trivial(e);
        let (callee, args) = e.call_parts()?;
        if let Some(dc) = self.typed.dot_calls.get(&e.id) {
            let base = match &callee.kind {
                ExprKind::Field(base, _, _) => base.as_ref(),
                _ => return None,
            };
            if !args.is_empty() {
                return None;
            }
            return match dc {
                crate::infer::DotCall::Method(tr, _) if is_builtin_len_call(self.r, self.typed, *tr, Some(base)) => Some(base),
                crate::infer::DotCall::Fn(ValueRef::Builtin(b)) if self.r.builtins[b.index()].name == "len" => Some(base),
                crate::infer::DotCall::Fn(ValueRef::Def(d))
                    if self.r.def(*d).is_std
                        && matches!(
                            self.r.def(*d).name.as_str(),
                            "dict::len"
                                | "sorted_dict::len"
                                | "set::len"
                                | "list::len"
                                | "range::len"
                                | "dict__len"
                                | "sorted_dict__len"
                                | "set__len"
                                | "list__len"
                                | "range__len"
                        ) =>
                {
                    Some(base)
                }
                _ => None,
            };
        }
        if args.len() != 1 {
            return None;
        }
        match self.r.res.get(&callee.id) {
            Some(Res::Value(ValueRef::Method(tr, _))) if is_builtin_len_call(self.r, self.typed, *tr, Some(args[0])) => Some(args[0]),
            Some(Res::Value(ValueRef::Builtin(b))) => {
                let bi = &self.r.builtins[b.index()];
                if bi.name == "str_len" || (bi.module.is_some() && bi.name == "len") {
                    Some(args[0])
                } else {
                    None
                }
            }
            Some(Res::Value(ValueRef::Def(d)))
                if self.r.def(*d).is_std
                    && matches!(
                        self.r.def(*d).name.as_str(),
                        "dict::len"
                            | "sorted_dict::len"
                            | "set::len"
                            | "list::len"
                            | "range::len"
                            | "dict__len"
                            | "sorted_dict__len"
                            | "set__len"
                            | "list__len"
                            | "range__len"
                    ) =>
            {
                Some(args[0])
            }
            _ => None,
        }
    }

    /// Recognize collection membership predicates: `d.contains(k)`,
    /// `dict::contains(d, k)`, `sorted_dict::contains(d, k)`, `set::contains(s, k)`,
    /// `c.has(k)`, `array::has(xs, i)`, `dict::has(d, k)`, `sorted_dict::has(d, k)`,
    /// `Index::has(c, k)`. Returns `(coll_expr, key_expr, is_array_has)`.
    fn membership_call<'a>(&self, e: &'a Expr) -> Option<(&'a Expr, &'a Expr, bool)> {
        let e = unwrap_trivial(e);
        let (callee, args) = e.call_parts()?;
        let is_array = |expr: &Expr| {
            self.typed
                .expr_types
                .get(&expr.id)
                .is_some_and(|t| matches!(self.typed.subst.zonk(t), crate::types::Ty::Con(crate::types::TyCon::Array, _)))
        };
        let is_index_has = |tr: crate::resolve::TraitId, idx: u32| {
            let ti = self.r.trait_(tr);
            ti.name == "Index"
                && self.r.modules[ti.module].is_std()
                && ti.methods.get(idx as usize).is_some_and(|m| m.name == "has")
        };
        if let Some(dc) = self.typed.dot_calls.get(&e.id) {
            let base = match &callee.kind {
                ExprKind::Field(base, _, _) => base.as_ref(),
                _ => return None,
            };
            if args.len() != 1 {
                return None;
            }
            return match dc {
                crate::infer::DotCall::Fn(ValueRef::Def(d)) if is_std_domain_pred(self.r, *d) => {
                    let arr = matches!(self.r.def(*d).name.as_str(), "array::has" | "array__has") || is_array(base);
                    Some((base, args[0], arr))
                }
                crate::infer::DotCall::Method(tr, idx) if is_index_has(*tr, *idx) => {
                    Some((base, args[0], is_array(base)))
                }
                _ => None,
            };
        }
        if args.len() != 2 {
            return None;
        }
        match self.r.res.get(&callee.id) {
            Some(Res::Value(ValueRef::Def(d))) if is_std_domain_pred(self.r, *d) => {
                let arr = matches!(self.r.def(*d).name.as_str(), "array::has" | "array__has") || is_array(args[0]);
                Some((args[0], args[1], arr))
            }
            Some(Res::Value(ValueRef::Method(tr, idx))) if is_index_has(*tr, *idx) => {
                Some((args[0], args[1], is_array(args[0])))
            }
            _ => None,
        }
    }

    /// Recognize `push(arr, v)` / `arr.push(v)`. Returns `arr`.
    fn array_push_target<'a>(&self, e: &'a Expr) -> Option<&'a Expr> {
        let e = unwrap_trivial(e);
        let (callee, args) = e.call_parts()?;
        if let Some(crate::infer::DotCall::Fn(ValueRef::Builtin(b))) = self.typed.dot_calls.get(&e.id) {
            let bi = &self.r.builtins[b.index()];
            if bi.name == "push" && args.len() == 1 {
                if let ExprKind::Field(base, _, _) = &callee.kind {
                    return Some(base);
                }
            }
        }
        if let Some(Res::Value(ValueRef::Builtin(b))) = self.r.res.get(&callee.id) {
            let bi = &self.r.builtins[b.index()];
            if bi.name == "push" && args.len() == 2 {
                return Some(args[0]);
            }
        }
        None
    }

    /// Recognize `dict::insert(d, k, v)` / `d.insert(k, v)` / `sorted_dict::insert(d, k, v)`.
    /// Returns `(d_expr, k_expr)`.
    fn dict_insert_target<'a>(&self, e: &'a Expr) -> Option<(&'a Expr, &'a Expr)> {
        let e = unwrap_trivial(e);
        let (callee, args) = e.call_parts()?;
        let is_ins = |d: DefId| {
            self.r.def(d).is_std
                && matches!(
                    self.r.def(d).name.as_str(),
                    "dict::insert" | "sorted_dict::insert" | "dict__insert" | "sorted_dict__insert"
                )
        };
        if let Some(crate::infer::DotCall::Fn(ValueRef::Def(d))) = self.typed.dot_calls.get(&e.id) {
            if is_ins(*d) && args.len() == 2 {
                if let ExprKind::Field(base, _, _) = &callee.kind {
                    return Some((base, args[0]));
                }
            }
        }
        if let Some(Res::Value(ValueRef::Def(d))) = self.r.res.get(&callee.id) {
            if is_ins(*d) && args.len() == 3 {
                return Some((args[0], args[1]));
            }
        }
        None
    }

    /// Recognize integer division `floor_div(a, b)` or `int::quot(a, b)` -> `(a, b)`.
    fn int_div_args<'a>(&self, e: &'a Expr) -> Option<(&'a Expr, &'a Expr)> {
        let e = unwrap_trivial(e);
        let (callee, args) = e.call_parts()?;
        if args.len() != 2 {
            return None;
        }
        match self.r.res.get(&callee.id) {
            Some(Res::Value(ValueRef::Def(d))) if self.r.def(*d).is_std && self.r.def(*d).name == "floor_div" => {
                Some((args[0], args[1]))
            }
            Some(Res::Value(ValueRef::Builtin(b))) => {
                let bi = &self.r.builtins[b.index()];
                if (bi.module == Some("int") && bi.name == "quot") || (bi.module.is_none() && bi.name == "floor_div") {
                    Some((args[0], args[1]))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Extract a linear integer expression over [`Atom`]s, if representable.
    fn eval_linear(&self, e: &Expr, env: &Env) -> Option<Linear> {
        let e = unwrap_trivial(e);
        if env.edges.keys().any(|(u, v)| *u == Atom::Expr(e.id) || *v == Atom::Expr(e.id)) {
            return Some(Linear::Single(Atom::Expr(e.id), 0));
        }
        if let Some(target) = self.len_target(e) {
            let target = unwrap_trivial(target);
            if let Some(id) = self.local(target) {
                return Some(Linear::Single(Atom::Len(id), 0));
            }
            if let ExprKind::Array(xs) = &target.kind {
                return Some(Linear::Const(xs.len() as i128));
            }
            if let ExprKind::Str(s) = &target.kind {
                return Some(Linear::Const(s.len() as i128));
            }
            return None;
        }
        match &e.kind {
            ExprKind::Int(n) => Some(Linear::Const(*n as i128)),
            ExprKind::Var(_) => self.local(e).map(|id| Linear::Single(Atom::Local(id), 0)),
            ExprKind::Unary(UnOp::Neg, x) => self.eval_linear(x, env).map(Linear::neg),
            ExprKind::Binary(BinOp::Add, a, b) => {
                let la = self.eval_linear(a, env)?;
                let lb = self.eval_linear(b, env)?;
                la.add(lb)
            }
            ExprKind::Binary(BinOp::Sub, a, b) => {
                let la = self.eval_linear(a, env)?;
                let lb = self.eval_linear(b, env)?;
                la.sub(lb)
            }
            _ => None,
        }
    }

    /// Extract `m` as a [`Linear`] expression after substituting formal `params`
    /// with actual call `args`.
    fn eval_linear_subst(&self, e: &Expr, params: &[Param], args: &[&Expr], env: &Env) -> Option<Linear> {
        let e = unwrap_trivial(e);
        if let Some(target) = self.len_target(e) {
            let target = unwrap_trivial(target);
            if let Some(pid) = self.local(target) {
                if let Some(idx) = params.iter().position(|p| p.id == pid) {
                    let arg = unwrap_trivial(args[idx]);
                    if let Some(aid) = self.local(arg) {
                        return Some(Linear::Single(Atom::Len(aid), 0));
                    }
                    if let ExprKind::Array(xs) = &arg.kind {
                        return Some(Linear::Const(xs.len() as i128));
                    }
                    return None;
                }
            }
            return self.eval_linear(e, env);
        }
        match &e.kind {
            ExprKind::Int(n) => Some(Linear::Const(*n as i128)),
            ExprKind::Var(_) => {
                if let Some(pid) = self.local(e) {
                    if let Some(idx) = params.iter().position(|p| p.id == pid) {
                        return self.eval_linear(args[idx], env);
                    }
                }
                self.eval_linear(e, env)
            }
            ExprKind::Unary(UnOp::Neg, x) => self.eval_linear_subst(x, params, args, env).map(Linear::neg),
            ExprKind::Binary(BinOp::Add, a, b) => {
                let la = self.eval_linear_subst(a, params, args, env)?;
                let lb = self.eval_linear_subst(b, params, args, env)?;
                la.add(lb)
            }
            ExprKind::Binary(BinOp::Sub, a, b) => {
                let la = self.eval_linear_subst(a, params, args, env)?;
                let lb = self.eval_linear_subst(b, params, args, env)?;
                la.sub(lb)
            }
            _ => self.eval_linear(e, env),
        }
    }

    /// Record relational facts for `id = rhs` (from `let`, `var`, or whole `=`).
    fn bind_expr_facts(&self, id: NodeId, rhs: &Expr, env: &mut Env) {
        let rhs = unwrap_trivial(rhs);
        // Transfer any synthetic Expr-atom bounds computed during evaluation of `rhs`.
        let expr_atom = Atom::Expr(rhs.id);
        let to_copy: Vec<(Atom, Atom, i128)> = env
            .edges
            .iter()
            .filter_map(|(&(u, v), &w)| {
                if u == expr_atom {
                    Some((Atom::Local(id), v, w))
                } else if v == expr_atom {
                    Some((u, Atom::Local(id), w))
                } else {
                    None
                }
            })
            .collect();
        let copied_expr_bounds = !to_copy.is_empty();
        for (u, v, w) in to_copy {
            env.add_edge(u, v, w);
        }
        if !copied_expr_bounds {
            if let Some(Linear::Single(a, c)) = self.eval_linear(rhs, env) {
                if a != Atom::Local(id) {
                    env.add_eq(Atom::Local(id), a, c);
                    if c == 0 {
                        if env.is_neq_zero(a) {
                            env.add_neq_zero(Atom::Local(id));
                        }
                        if let Atom::Local(src_id) = a {
                            env.add_eq(Atom::Len(id), Atom::Len(src_id), 0);
                            let keys: Vec<KeyAtom> = env
                                .has_key
                                .iter()
                                .filter_map(|(c_id, ka)| if *c_id == src_id { Some(ka.clone()) } else { None })
                                .collect();
                            for ka in keys {
                                env.add_has_key(id, ka);
                            }
                        }
                    }
                }
            }
        }
        if let ExprKind::Array(elems) = &rhs.kind {
            env.add_eq(Atom::Len(id), Atom::Zero, elems.len() as i128);
        } else if let ExprKind::Dict(entries) = &rhs.kind {
            for (k, _) in entries {
                if let Some(ka) = self.key_atom(k) {
                    env.add_has_key(id, ka);
                }
            }
        } else if let Some(arr) = self.array_push_target(rhs) {
            env.add_edge(Atom::Zero, Atom::Len(id), -1);
            if let Some(arr_id) = self.local(arr) {
                if arr_id != id {
                    env.add_eq(Atom::Len(id), Atom::Len(arr_id), 1);
                }
            }
        } else if let Some((d_expr, k_expr)) = self.dict_insert_target(rhs) {
            env.add_edge(Atom::Zero, Atom::Len(id), -1);
            if let Some(d_id) = self.local(d_expr) {
                if d_id != id {
                    let keys: Vec<KeyAtom> = env
                        .has_key
                        .iter()
                        .filter_map(|(c_id, ka)| if *c_id == d_id { Some(ka.clone()) } else { None })
                        .collect();
                    for ka in keys {
                        env.add_has_key(id, ka);
                    }
                }
            }
            if let Some(ka) = self.key_atom(k_expr) {
                env.add_has_key(id, ka);
            }
        }
    }

    /// Record relational bounds on `Atom::Expr(e.id)` when `e` is a halving expression:
    /// - `floor_div(lo + hi, 2)` or `int::quot(lo + hi, 2)` (with `lo < hi`, and `0 <= lo` for `quot`)
    /// - `floor_div(n, k)` / `int::quot(n, k)` with constant `k >= 2` and `n > 0`
    fn record_div_expr_bounds(&self, e: &Expr, num: &Expr, den: &Expr, is_floor: bool, env: &mut Env) {
        let den_c = match unwrap_trivial(den).kind {
            ExprKind::Int(k) => Some(k),
            _ => None,
        };
        let Some(k) = den_c else { return };
        if k < 2 {
            return;
        }
        let num_u = unwrap_trivial(num);
        if k == 2 {
            if let ExprKind::Binary(BinOp::Add, lo_e, hi_e) = &num_u.kind {
                if let (Some((u, cu)), Some((v, cv))) = (
                    self.eval_linear(lo_e, env).and_then(Linear::as_atom_offset),
                    self.eval_linear(hi_e, env).and_then(Linear::as_atom_offset),
                ) {
                    // Check `lo < hi` (i.e. `u - v <= cv - cu - 1`).
                    let lo_lt_hi = env.diff_ub(u, v).is_some_and(|w| w <= cv - cu - 1);
                    let lo_nonneg = is_floor || env.diff_ub(Atom::Zero, u).is_some_and(|w| w <= cu);
                    if lo_lt_hi && lo_nonneg {
                        // `lo <= mid` and `mid < hi`.
                        env.add_edge(u, Atom::Expr(e.id), -cu);
                        env.add_edge(Atom::Expr(e.id), v, cv - 1);
                        return;
                    }
                }
            }
        }
        // General `floor_div(n, k)` / `int::quot(n, k)` with `k >= 2` and `n > 0` -> `0 <= q < n`.
        if let Some((u, cu)) = self.eval_linear(num_u, env).and_then(Linear::as_atom_offset) {
            if env.diff_ub(Atom::Zero, u).is_some_and(|w| w <= cu - 1) {
                env.add_edge(Atom::Zero, Atom::Expr(e.id), 0);
                env.add_edge(Atom::Expr(e.id), u, cu - 1);
            }
        }
    }

    /// Record bounds for `lo + int::quot(hi - lo, 2)` / `lo + floor_div(hi - lo, 2)` when `lo < hi`.
    fn record_midpoint_add_bounds(&self, e: &Expr, a: &Expr, b: &Expr, env: &mut Env) {
        let Some((num, den)) = self.int_div_args(b) else { return };
        if !matches!(unwrap_trivial(den).kind, ExprKind::Int(2)) {
            return;
        }
        let ExprKind::Binary(BinOp::Sub, hi_e, lo2_e) = &unwrap_trivial(num).kind else {
            return;
        };
        let (Some((u1, cu1)), Some((u2, cu2)), Some((v, cv))) = (
            self.eval_linear(a, env).and_then(Linear::as_atom_offset),
            self.eval_linear(lo2_e, env).and_then(Linear::as_atom_offset),
            self.eval_linear(hi_e, env).and_then(Linear::as_atom_offset),
        ) else {
            return;
        };
        if u1 == u2 && cu1 == cu2 && env.diff_ub(u1, v).is_some_and(|w| w <= cv - cu1 - 1) {
            // `lo <= mid < hi`!
            env.add_edge(u1, Atom::Expr(e.id), -cu1);
            env.add_edge(Atom::Expr(e.id), v, cv - 1);
        }
    }

    fn prove_linear_nonneg(&self, lin: Linear, env: &Env) -> bool {
        match lin {
            Linear::Const(c) => c >= 0,
            Linear::Single(a, c) => env.diff_ub(Atom::Zero, a).is_some_and(|w| w <= c),
            Linear::Diff(a, b, c) => env.diff_ub(b, a).is_some_and(|w| w <= c),
        }
    }

    fn prove_linear_pos(&self, lin: Linear, env: &Env) -> bool {
        match lin {
            Linear::Const(c) => c > 0,
            Linear::Single(a, c) => env.diff_ub(Atom::Zero, a).is_some_and(|w| w <= c - 1),
            Linear::Diff(a, b, c) => env.diff_ub(b, a).is_some_and(|w| w <= c - 1),
        }
    }

    fn prove_linear_lt(&self, lhs: Linear, rhs: Linear, env: &Env) -> bool {
        if let Some(diff) = lhs.sub(rhs) {
            return match diff {
                Linear::Const(c) => c <= -1,
                Linear::Single(a, c) => env.diff_ub(a, Atom::Zero).is_some_and(|w| w <= -1 - c),
                Linear::Diff(a, b, c) => env.diff_ub(a, b).is_some_and(|w| w <= -1 - c),
            };
        }
        // Two 4-atom diffs: `(a1 - b1 + c1) < (a2 - b2 + c2)`  <==>  `(a1 - a2) + (b2 - b1) + (c1 - c2) <= -1`.
        if let (Linear::Diff(a1, b1, c1), Linear::Diff(a2, b2, c2)) = (lhs, rhs) {
            if let (Some(d1), Some(d2)) = (env.diff_ub(a1, a2), env.diff_ub(b2, b1)) {
                return d1.saturating_add(d2).saturating_add(c1 - c2) <= -1;
            }
        }
        false
    }

    fn prove_nonneg(&self, e: &Expr, av: &AV, env: &Env) -> bool {
        if av.iv().lo.is_some_and(|l| l >= 0) {
            return true;
        }
        self.eval_linear(e, env).is_some_and(|lin| self.prove_linear_nonneg(lin, env))
    }

    fn prove_pos(&self, e: &Expr, av: &AV, env: &Env) -> bool {
        if av.iv().lo.is_some_and(|l| l > 0) {
            return true;
        }
        self.eval_linear(e, env).is_some_and(|lin| self.prove_linear_pos(lin, env))
    }

    fn prove_neq_zero(&self, e: &Expr, av: &AV, env: &Env) -> bool {
        let iv = av.iv();
        if iv.lo.is_some_and(|l| l > 0) || iv.hi.is_some_and(|h| h < 0) {
            return true;
        }
        let Some(lin) = self.eval_linear(e, env) else { return false };
        match lin {
            Linear::Const(c) => c != 0,
            Linear::Single(a, 0) => env.is_neq_zero(a),
            Linear::Single(a, c) => {
                env.diff_ub(Atom::Zero, a).is_some_and(|w| w <= c - 1)
                    || env.diff_ub(a, Atom::Zero).is_some_and(|w| w <= -c - 1)
            }
            Linear::Diff(a, b, c) => {
                env.diff_ub(b, a).is_some_and(|w| w <= c - 1)
                    || env.diff_ub(a, b).is_some_and(|w| w <= -c - 1)
            }
        }
    }

    fn prove_lt_len(&self, idx: &Expr, idx_av: &AV, base: &Expr, env: &Env) -> bool {
        let base = unwrap_trivial(base);
        if let ExprKind::Array(elems) = &base.kind {
            let n = elems.len() as i128;
            if idx_av.iv().hi.is_some_and(|h| (h as i128) < n) {
                return true;
            }
            return self
                .eval_linear(idx, env)
                .is_some_and(|lin| self.prove_linear_lt(lin, Linear::Const(n), env));
        }
        let Some(bid) = self.local(base) else { return false };
        let len_lin = Linear::Single(Atom::Len(bid), 0);
        if let Some(idx_lin) = self.eval_linear(idx, env) {
            if self.prove_linear_lt(idx_lin, len_lin, env) {
                return true;
            }
        }
        if let Some(hi) = idx_av.iv().hi {
            if env.diff_ub(Atom::Zero, Atom::Len(bid)).is_some_and(|w| w <= -(hi as i128) - 1) {
                return true;
            }
        }
        false
    }

    fn prove_has_key(&self, base: &Expr, key: &Expr, env: &Env) -> bool {
        let base = unwrap_trivial(base);
        if let ExprKind::Dict(entries) = &base.kind {
            if let Some(ka) = self.key_atom(key) {
                return entries.iter().any(|(ek, _)| self.key_atom(ek).as_ref() == Some(&ka));
            }
        }
        let Some(bid) = self.local(base) else { return false };
        let Some(ka) = self.key_atom(key) else { return false };
        env.has_membership(bid, &ka)
    }

    fn compare_symbolic(&self, op: BinOp, a: &Expr, b: &Expr, env: &Env) -> Option<bool> {
        let (Some(la), Some(lb)) = (self.eval_linear(a, env), self.eval_linear(b, env)) else {
            return None;
        };
        let diff = la.sub(lb)?;
        let (u, v, c) = match diff {
            Linear::Const(k) => {
                return Some(match op {
                    BinOp::Lt => k < 0,
                    BinOp::Le => k <= 0,
                    BinOp::Gt => k > 0,
                    BinOp::Ge => k >= 0,
                    BinOp::Eq => k == 0,
                    BinOp::Ne => k != 0,
                    _ => return None,
                });
            }
            Linear::Single(u, c) => (u, Atom::Zero, c),
            Linear::Diff(u, v, c) => (u, v, c),
        };
        let rhs = -c;
        let ub_uv = env.diff_ub(u, v); // u - v <= ub_uv
        let ub_vu = env.diff_ub(v, u); // v - u <= ub_vu  <==>  u - v >= -ub_vu
        let lb_uv = ub_vu.map(|w| -w);
        match op {
            BinOp::Lt => {
                if ub_uv.is_some_and(|w| w <= rhs - 1) {
                    Some(true)
                } else if lb_uv.is_some_and(|l| l >= rhs) {
                    Some(false)
                } else {
                    None
                }
            }
            BinOp::Le => {
                if ub_uv.is_some_and(|w| w <= rhs) {
                    Some(true)
                } else if lb_uv.is_some_and(|l| l >= rhs + 1) {
                    Some(false)
                } else {
                    None
                }
            }
            BinOp::Gt => {
                if lb_uv.is_some_and(|l| l >= rhs + 1) {
                    Some(true)
                } else if ub_uv.is_some_and(|w| w <= rhs) {
                    Some(false)
                } else {
                    None
                }
            }
            BinOp::Ge => {
                if lb_uv.is_some_and(|l| l >= rhs) {
                    Some(true)
                } else if ub_uv.is_some_and(|w| w <= rhs - 1) {
                    Some(false)
                } else {
                    None
                }
            }
            BinOp::Eq => {
                if ub_uv.is_some_and(|w| w <= rhs) && lb_uv.is_some_and(|l| l >= rhs) {
                    Some(true)
                } else if ub_uv.is_some_and(|w| w <= rhs - 1)
                    || lb_uv.is_some_and(|l| l >= rhs + 1)
                    || (v == Atom::Zero && rhs == 0 && env.is_neq_zero(u))
                    || (u == Atom::Zero && rhs == 0 && env.is_neq_zero(v))
                {
                    Some(false)
                } else {
                    None
                }
            }
            BinOp::Ne => self.compare_symbolic(BinOp::Eq, a, b, env).map(|b| !b),
            _ => None,
        }
    }

    /// Enforce indexing domain obligation inside a `total fn`.
    fn check_index_obligation(&mut self, span: Span, base: &Expr, base_ty: Option<crate::types::Ty>, idx: &Expr, idx_av: &AV, env: &Env) {
        if !(self.report_calls && self.in_total) {
            return;
        }
        use crate::types::{Ty, TyCon};
        let b_s = crate::fmt::expr_to_string(base);
        let i_s = crate::fmt::expr_to_string(idx);
        match base_ty {
            Some(Ty::Con(TyCon::Array, _)) => {
                if self.prove_has_key(base, idx, env) {
                    return;
                }
                let nonneg = self.prove_nonneg(idx, idx_av, env);
                let upper = self.prove_lt_len(idx, idx_av, base, env);
                if nonneg && upper {
                    return;
                }
                let missing = match (nonneg, upper) {
                    (false, false) => format!("0 <= {i_s} and {i_s} < len({b_s})"),
                    (false, true) => format!("0 <= {i_s}"),
                    (true, false) => format!("{i_s} < len({b_s})"),
                    (true, true) => unreachable!(),
                };
                self.diags.push(
                    Diagnostic::error(
                        "E_TOTAL_OBLIGATION",
                        self.source,
                        span,
                        format!(
                            "Cannot prove array index `{b_s}[{i_s}]` is in bounds inside `total fn {}` (missing `{missing}`).",
                            self.cur_fn_name
                        ),
                    )
                    .with_hint(format!(
                        "Add a guard (`if 0 <= {i_s} and {i_s} < len({b_s}) {{ ... }}`), loop with `for i in {b_s}.indices()`, lift `requires 0 <= {i_s} and {i_s} < len({b_s})` into the signature, or drop `total`."
                    )),
                );
            }
            Some(Ty::Con(TyCon::Adt(tid), _))
                if self.r.modules[self.r.ty(tid).module].is_std()
                    && matches!(self.r.ty(tid).name.as_str(), "Dict" | "SortedDict") =>
            {
                if self.prove_has_key(base, idx, env) {
                    return;
                }
                self.diags.push(
                    Diagnostic::error(
                        "E_TOTAL_OBLIGATION",
                        self.source,
                        span,
                        format!(
                            "Cannot prove key `{i_s}` is present in `{b_s}` for `{b_s}[{i_s}]` inside `total fn {}` (missing `{b_s}.contains({i_s})`).",
                            self.cur_fn_name
                        ),
                    )
                    .with_hint(format!(
                        "Add a guard (`if {b_s}.contains({i_s}) {{ ... }}`), use `{b_s}.get({i_s})` or `{b_s}.get_or({i_s}, default)`, lift `requires {b_s}.contains({i_s})` into the signature, or drop `total`."
                    )),
                );
            }
            _ => {
                if self.prove_has_key(base, idx, env) {
                    return;
                }
                self.diags.push(
                    Diagnostic::error(
                        "E_TOTAL_OBLIGATION",
                        self.source,
                        span,
                        format!(
                            "Cannot prove key `{i_s}` is present in `{b_s}` for `{b_s}[{i_s}]` inside `total fn {}` (missing `{b_s}.has({i_s})`).",
                            self.cur_fn_name
                        ),
                    )
                    .with_hint(format!(
                        "Add a guard (`if {b_s}.has({i_s}) {{ ... }}`), lift `requires {b_s}.has({i_s})` into the signature, or drop `total`."
                    )),
                );
            }
        }
    }

    /// Enforce non-zero divisor obligation inside a `total fn`.
    fn check_nonzero_divisor(&mut self, span: Span, op_label: &str, denom: &Expr, denom_av: &AV, env: &Env) {
        if !(self.report_calls && self.in_total) {
            return;
        }
        if self.prove_neq_zero(denom, denom_av, env) {
            return;
        }
        let d_s = crate::fmt::expr_to_string(denom);
        self.diags.push(
            Diagnostic::error(
                "E_TOTAL_OBLIGATION",
                self.source,
                span,
                format!(
                    "Cannot prove divisor `{d_s}` is non-zero in `{op_label}` inside `total fn {}` (missing `{d_s} != 0`).",
                    self.cur_fn_name
                ),
            )
            .with_hint(format!(
                "Add a guard (`if {d_s} != 0 {{ ... }}`), lift `requires {d_s} != 0` into the signature, or drop `total`."
            )),
        );
    }

    /// Enforce static `decreases` proof on a recursive call inside a `total fn`.
    fn check_total_decreases_call(&mut self, span: Span, dec: &TotalDecreases<'r>, args: &[&Expr], env: &Env) {
        if !(self.report_calls && self.in_total) {
            return;
        }
        if args.len() != dec.params.len() {
            self.decreases_all_proved = false;
            return;
        }
        let m_entry = self.eval_linear(dec.measure, env);
        let m_call = self.eval_linear_subst(dec.measure, dec.params, args, env);
        let ok = match (m_entry, m_call) {
            (Some(me), Some(mc)) => self.prove_linear_nonneg(mc, env) && self.prove_linear_lt(mc, me, env),
            _ => false,
        };
        if !ok {
            self.decreases_all_proved = false;
            let m_s = crate::fmt::expr_to_string(dec.measure);
            self.diags.push(
                Diagnostic::error(
                    "E_TOTAL_OBLIGATION",
                    self.source,
                    span,
                    format!(
                        "Cannot statically prove termination measure `decreases {m_s}` stays non-negative and strictly decreases at this recursive call in `total fn {}`.",
                        dec.fn_name
                    ),
                )
                .with_hint("Guard the recursive call with a base check (e.g. `if n <= 0 { ... }`), strengthen `requires`, use structural recursion, or drop `total` if a runtime-guarded `decreases` check is intended."),
            );
        }
    }

    /// Check `for` loop iterator pattern (`range(lo, hi)`, `xs.indices()`, `xs.enumerate()`)
    /// and inject sound loop-variable bounds into `env`.
    fn inject_for_bounds(
        &self,
        pat: &Pat,
        iter: &Expr,
        mut_val: &HashSet<NodeId>,
        mut_len: &HashSet<NodeId>,
        env: &mut Env,
    ) {
        let iter = unwrap_trivial(iter);
        let Some((callee, args)) = iter.call_parts() else { return };
        let atom_invariant = |a: Atom| match a {
            Atom::Zero => true,
            Atom::Local(id) => !mut_val.contains(&id),
            Atom::Len(id) => !mut_len.contains(&id),
            Atom::Expr(_) => false,
        };
        let first_var_in_pat = |p: &Pat| -> Option<NodeId> {
            match &p.kind {
                PatKind::Var(_) => Some(p.id),
                PatKind::As(_, _) => Some(p.id),
                _ => None,
            }
        };
        let tuple_first_var = |p: &Pat| -> Option<NodeId> {
            match &p.kind {
                PatKind::Tuple(ps) => ps.first().and_then(first_var_in_pat),
                PatKind::As(_, inner) => match &inner.kind {
                    PatKind::Tuple(ps) => ps.first().and_then(first_var_in_pat),
                    _ => None,
                },
                _ => None,
            }
        };
        // 1. `xs.indices()` / `array::indices(xs)` -> `0 <= i < len(xs)`
        // 2. `xs.enumerate()` / `array::enumerate(xs)` -> `0 <= i < len(xs)` for `(i, _)`
        let mut indices_arr: Option<&Expr> = None;
        let mut enum_arr: Option<&Expr> = None;
        if let Some(crate::infer::DotCall::Fn(ValueRef::Def(d))) = self.typed.dot_calls.get(&iter.id) {
            if self.r.def(*d).is_std && args.is_empty() {
                if let ExprKind::Field(base, _, _) = &callee.kind {
                    match self.r.def(*d).name.as_str() {
                        "array::indices" | "array__indices" => indices_arr = Some(base),
                        "array::enumerate" | "array__enumerate" => enum_arr = Some(base),
                        _ => {}
                    }
                }
            }
        } else if let Some(Res::Value(ValueRef::Def(d))) = self.r.res.get(&callee.id) {
            if self.r.def(*d).is_std && args.len() == 1 {
                match self.r.def(*d).name.as_str() {
                    "array::indices" | "array__indices" => indices_arr = Some(args[0]),
                    "array::enumerate" | "array__enumerate" => enum_arr = Some(args[0]),
                    _ => {}
                }
            }
        }
        if let Some(arr) = indices_arr {
            if let Some(idx_id) = first_var_in_pat(pat) {
                env.insert(idx_id, AV::Int(Iv { lo: Some(0), hi: None }));
                env.add_edge(Atom::Zero, Atom::Local(idx_id), 0);
                if let Some(aid) = self.local(arr) {
                    if !mut_len.contains(&aid) {
                        env.add_edge(Atom::Local(idx_id), Atom::Len(aid), -1);
                    }
                } else if let ExprKind::Array(xs) = &unwrap_trivial(arr).kind {
                    env.add_edge(Atom::Local(idx_id), Atom::Zero, (xs.len() as i128) - 1);
                }
            }
            return;
        }
        if let Some(arr) = enum_arr {
            if let Some(idx_id) = tuple_first_var(pat) {
                env.insert(idx_id, AV::Int(Iv { lo: Some(0), hi: None }));
                env.add_edge(Atom::Zero, Atom::Local(idx_id), 0);
                if let Some(aid) = self.local(arr) {
                    if !mut_len.contains(&aid) {
                        env.add_edge(Atom::Local(idx_id), Atom::Len(aid), -1);
                    }
                } else if let ExprKind::Array(xs) = &unwrap_trivial(arr).kind {
                    env.add_edge(Atom::Local(idx_id), Atom::Zero, (xs.len() as i128) - 1);
                }
            }
            return;
        }
        // 3. `range(lo, hi)` / `array::range(lo, hi)` -> `lo <= i` and `i < hi`
        let is_range = args.len() == 2
            && match self.r.res.get(&callee.id) {
                Some(Res::Value(ValueRef::Def(d))) => self.r.def(*d).is_std && self.r.def(*d).name == "range",
                Some(Res::Value(ValueRef::Builtin(b))) => {
                    let bi = &self.r.builtins[b.index()];
                    bi.module == Some("array") && bi.name == "range"
                }
                _ => false,
            };
        if is_range {
            if let Some(idx_id) = first_var_in_pat(pat) {
                let mut iv_lo: Option<i64> = None;
                let mut iv_hi: Option<i64> = None;
                if let Some((u, cu)) = self.eval_linear(args[0], env).and_then(Linear::as_atom_offset) {
                    if atom_invariant(u) {
                        // `u + cu <= i`  <==>  `u - i <= -cu`.
                        env.add_edge(u, Atom::Local(idx_id), -cu);
                        if u == Atom::Zero {
                            iv_lo = i64::try_from(cu).ok();
                        } else if let Some(w) = env.diff_ub(Atom::Zero, u) {
                            // `0 - u <= w` => `u >= -w` => `u + cu >= cu - w`.
                            iv_lo = i64::try_from(cu.saturating_sub(w)).ok();
                        }
                    }
                }
                if let Some((v, cv)) = self.eval_linear(args[1], env).and_then(Linear::as_atom_offset) {
                    if atom_invariant(v) {
                        // `i < v + cv`  <==>  `i - v <= cv - 1`.
                        env.add_edge(Atom::Local(idx_id), v, cv - 1);
                        if v == Atom::Zero {
                            iv_hi = i64::try_from(cv - 1).ok();
                        } else if let Some(w) = env.diff_ub(v, Atom::Zero) {
                            iv_hi = i64::try_from(w.saturating_add(cv).saturating_sub(1)).ok();
                        }
                    }
                }
                if iv_lo.is_some() || iv_hi.is_some() {
                    env.insert(idx_id, AV::Int(Iv { lo: iv_lo, hi: iv_hi }));
                }
            }
        }
    }

    fn eval_block(&mut self, b: &'r Block, env: &mut Env) -> AV {
        let mut assigned = HashSet::new();
        collect_assigned_vars_block(self.r, b, &mut assigned);
        let outer_mut: Vec<NodeId> = assigned.into_iter().filter(|id| env.get(id).is_some()).collect();
        let outer_set: HashSet<NodeId> = env.map.keys().copied().collect();
        let mark = env.mark();
        let v = self.eval_block_in(b, env);
        let after: Vec<(NodeId, AV)> = outer_mut.iter().map(|id| (*id, env.get(id).cloned().unwrap_or(AV::Top))).collect();
        let mut saved_edges: Vec<(Atom, Atom, i128)> = Vec::new();
        let mut saved_nz: Vec<Atom> = Vec::new();
        let mut saved_keys: Vec<(NodeId, KeyAtom)> = Vec::new();
        if !outer_mut.is_empty() {
            let mut_set: HashSet<NodeId> = outer_mut.iter().copied().collect();
            let is_outer_atom = |a: Atom| match a {
                Atom::Zero => true,
                Atom::Local(id) | Atom::Len(id) => outer_set.contains(&id),
                Atom::Expr(_) => false,
            };
            let touches_mut = |a: Atom| match a {
                Atom::Local(id) | Atom::Len(id) => mut_set.contains(&id),
                _ => false,
            };
            for (&(u, w), &wt) in &env.edges {
                if is_outer_atom(u) && is_outer_atom(w) && (touches_mut(u) || touches_mut(w)) {
                    saved_edges.push((u, w, wt));
                }
            }
            for &a in &env.neq_zero {
                if touches_mut(a) {
                    saved_nz.push(a);
                }
            }
            for (c_id, ka) in &env.has_key {
                let key_outer = match ka {
                    KeyAtom::Local(kid) => outer_set.contains(kid),
                    _ => true,
                };
                if key_outer && (mut_set.contains(c_id) || matches!(ka, KeyAtom::Local(kid) if mut_set.contains(kid))) {
                    saved_keys.push((*c_id, ka.clone()));
                }
            }
        }
        env.undo(mark);
        for (id, val) in after {
            env.invalidate_var_full(id);
            env.insert(id, val);
        }
        for (u, w, wt) in saved_edges {
            env.add_edge(u, w, wt);
        }
        for a in saved_nz {
            env.add_neq_zero(a);
        }
        for (c_id, ka) in saved_keys {
            env.add_has_key(c_id, ka);
        }
        v
    }

    /// [`Prover::eval_block`] leaving the block's bindings in `env`.
    fn eval_block_in(&mut self, b: &'r Block, env2: &mut Env) -> AV {
        // After `with f(args);` the rest of the block is a lambda passed to
        // `f`: its tail is not the block's value (`f` decides what to
        // return), so the block's value is unknown.
        let mut after_with = false;
        let mut with_vars: Vec<NodeId> = Vec::new();
        for s in &b.stmts {
            if self.diverged {
                break;
            }
            match s {
                Stmt::Let { pat, value, .. } => {
                    let v = self.eval(value, env2);
                    match &pat.kind {
                        PatKind::Var(_) => {
                            env2.insert(pat.id, v);
                            self.bind_expr_facts(pat.id, value, env2);
                        }
                        _ => bind_top(pat, env2),
                    }
                }
                Stmt::With { pat, expr, .. } => {
                    self.eval(expr, env2);
                    if let Some(p) = pat {
                        bind_top(p, env2);
                    }
                    if let Some(wc) = self.r.with_crossings.get(&expr.id) {
                        for &v in &wc.vars {
                            if env2.get(&v).is_some() {
                                env2.mutations.push(v);
                                env2.invalidate_var_full(v);
                                with_vars.push(v);
                            }
                        }
                    }
                    self.invalidate_captured_vars(env2);
                    after_with = true;
                }
                Stmt::Var { id, value, .. } => {
                    let v = self.eval(value, env2);
                    env2.insert(*id, v);
                    self.bind_expr_facts(*id, value, env2);
                }
                Stmt::Assign { target, op, value, span } => {
                    let mut seg_idx_vals: Vec<(usize, &Expr, AV)> = Vec::new();
                    for (si, seg) in target.segs.iter().enumerate() {
                        if let PlaceSeg::Index(i) = seg {
                            let iv = self.eval(i, env2);
                            seg_idx_vals.push((si, i, iv));
                        }
                    }
                    let v = self.eval(value, env2);
                    let root_base = match self.r.res.get(&target.id) {
                        Some(Res::Local(LocalId(base))) => Some(*base),
                        _ => None,
                    };
                    let root_ty = root_base
                        .and_then(|base| self.typed.binder_types.get(&base))
                        .map(|t| self.typed.subst.zonk(t));
                    let is_root_array = matches!(&root_ty, Some(crate::types::Ty::Con(crate::types::TyCon::Array, _)));
                    let is_root_dict = matches!(&root_ty, Some(crate::types::Ty::Con(crate::types::TyCon::Adt(tid), _)) if self.r.modules[self.r.ty(*tid).module].is_std() && matches!(self.r.ty(*tid).name.as_str(), "Dict" | "SortedDict"));
                    // Check indexing obligations for place assignments inside `total fn`.
                    if self.report_calls && self.in_total && !seg_idx_vals.is_empty() {
                        for (si, ix, iv) in &seg_idx_vals {
                            if *si == 0 {
                                if root_base.is_some() {
                                    // `d[k] = v` on Dict/SortedDict is a total upsert!
                                    let dict_upsert = is_root_dict && op.is_none() && target.segs.len() == 1;
                                    if !dict_upsert {
                                        let synthetic_base = Expr {
                                            id: target.id,
                                            kind: ExprKind::Var(Path::simple(target.name.clone(), target.name_span)),
                                            span: target.name_span,
                                        };
                                        self.check_index_obligation(*span, &synthetic_base, root_ty.clone(), ix, iv, env2);
                                    }
                                }
                            } else {
                                self.diags.push(
                                    Diagnostic::error(
                                        "E_TOTAL_OBLIGATION",
                                        self.source,
                                        *span,
                                        format!("Cannot prove nested index assignment is in bounds inside `total fn {}`.", self.cur_fn_name),
                                    )
                                    .with_hint("Guard the index check first, bind the inner collection separately, or drop `total`."),
                                );
                            }
                        }
                    }
                    if let Some(base) = root_base {
                        env2.mutations.push(base);
                        if op.is_none() && target.segs.is_empty() {
                            // Whole reassignment: handle `xs = xs.push(v)` / `d = d.insert(k, v)` cleanly.
                            let push_self = self.array_push_target(value).and_then(|a| self.local(a)) == Some(base);
                            let ins_self = self.dict_insert_target(value).and_then(|(d, k)| {
                                if self.local(d) == Some(base) {
                                    Some(k)
                                } else {
                                    None
                                }
                            });
                            if push_self {
                                env2.insert(base, AV::Top);
                                env2.invalidate_local(base);
                                env2.invalidate_len(base);
                                env2.invalidate_keys(base);
                                env2.add_edge(Atom::Zero, Atom::Len(base), -1);
                            } else if let Some(k_expr) = ins_self {
                                let ka = self.key_atom(k_expr);
                                env2.insert(base, AV::Top);
                                env2.invalidate_local(base);
                                env2.invalidate_len(base);
                                env2.add_edge(Atom::Zero, Atom::Len(base), -1);
                                if let Some(ka) = ka {
                                    env2.add_has_key(base, ka);
                                }
                            } else {
                                env2.invalidate_var_full(base);
                                env2.insert(base, v);
                                self.bind_expr_facts(base, value, env2);
                            }
                        } else if op.is_none() && target.segs.len() == 1 && matches!(target.segs[0], PlaceSeg::Index(_)) {
                            if is_root_array {
                                // `xs[i] = v` preserves `len(xs)`!
                                env2.insert(base, AV::Top);
                                env2.invalidate_local(base);
                            } else if is_root_dict {
                                // `d[k] = v` preserves existing keys and establishes `d.contains(k)` & `len(d) >= 1`!
                                let ka = match &target.segs[0] {
                                    PlaceSeg::Index(k_expr) => self.key_atom(k_expr),
                                    _ => None,
                                };
                                env2.insert(base, AV::Top);
                                env2.invalidate_local(base);
                                env2.invalidate_len(base);
                                env2.add_edge(Atom::Zero, Atom::Len(base), -1);
                                if let Some(ka) = ka {
                                    env2.add_has_key(base, ka);
                                }
                            } else {
                                env2.invalidate_var_full(base);
                            }
                        } else {
                            env2.invalidate_var_full(base);
                        }
                    }
                    self.trap = true;
                }
                Stmt::Fn(f) => {
                    let m = env2.mark();
                    self.invalidate_captured_vars(env2);
                    for p in &f.params {
                        env2.insert(p.id, AV::Top);
                    }
                    for c in &f.contracts {
                        if c.kind == ContractKind::Requires {
                            self.assume(&c.expr, true, env2);
                        }
                    }
                    let outer_total = std::mem::replace(&mut self.in_total, f.is_total);
                    let outer_fn = std::mem::replace(&mut self.cur_fn_name, f.name.clone());
                    let outer_dec = self.cur_decreases.take();
                    let outer_dec_ok = std::mem::replace(&mut self.decreases_all_proved, true);
                    if f.is_total {
                        if let Some(dc) = f.contracts.iter().find(|c| c.kind == ContractKind::Decreases) {
                            self.cur_decreases = Some(TotalDecreases {
                                def: None,
                                local_id: Some(f.id),
                                fn_name: f.name.clone(),
                                params: &f.params,
                                measure: &dc.expr,
                            });
                        }
                    }
                    self.not_run(|p| p.eval_block(&f.body, env2));
                    self.in_total = outer_total;
                    self.cur_fn_name = outer_fn;
                    self.cur_decreases = outer_dec;
                    self.decreases_all_proved = outer_dec_ok;
                    env2.undo(m);
                }
                Stmt::Expr(x) => {
                    if let ExprKind::Assert(c) = &x.kind {
                        let (cv, c_mut) = self.eval_tracked(c, env2);
                        self.check_total_assert(x.span, c, &cv);
                        if cv != AV::Bool(Some(true)) {
                            self.trap = true;
                        }
                        if !self.diverged {
                            self.assume_guarded(c, true, env2, &c_mut);
                        }
                    } else {
                        self.eval(x, env2);
                    }
                }
            }
        }
        let v = if self.diverged {
            AV::Top
        } else {
            match &b.tail {
                Some(t) => self.eval(t, env2),
                None => AV::Top,
            }
        };
        if after_with {
            for v in with_vars {
                env2.invalidate_var_full(v);
            }
            self.diverged = false;
            AV::Top
        } else {
            v
        }
    }

    fn eval(&mut self, e: &'r Expr, env: &mut Env) -> AV {
        match &e.kind {
            ExprKind::Int(n) => AV::Int(Iv::konst(*n)),
            ExprKind::Bool(b) => AV::Bool(Some(*b)),
            ExprKind::BigInt(_) | ExprKind::Float(_) | ExprKind::Str(_) | ExprKind::Unit => AV::Top,
            ExprKind::Hole(_) => {
                // Running into a hole traps.
                self.trap = true;
                AV::Top
            }
            ExprKind::Var(_) => {
                self.check_total_fn_value(e);
                match self.local(e) {
                    Some(b) => env.get(&b).cloned().unwrap_or(AV::Top),
                    None => AV::Top,
                }
            }
            ExprKind::Ctor(_) => AV::Top,
            ExprKind::Unary(UnOp::Neg, x) => {
                let v = self.eval(x, env);
                match self.operand_ty(e) {
                    Some(t) if t == crate::types::Ty::int() => {
                        // `-x` overflows only for the minimum Int.
                        if v.iv().lo.is_none_or(|l| l == i64::MIN) {
                            self.trap = true;
                        }
                    }
                    Some(t) if t == crate::types::Ty::float() => {}
                    _ => self.trap = true,
                }
                match v {
                    AV::Int(i) => AV::Int(i.neg()),
                    _ => AV::Top,
                }
            }
            ExprKind::Unary(UnOp::Not, x) => match self.eval(x, env) {
                AV::Bool(b) => AV::Bool(b.map(|v| !v)),
                _ => AV::Top,
            },
            ExprKind::Binary(BinOp::Pipe, ..) | ExprKind::Call(..) => {
                let (callee, args) = e.call_parts().unwrap();
                self.call(e, callee, &args, env)
            }
            ExprKind::Binary(op, a, b) => {
                match op {
                    BinOp::And | BinOp::Or => return self.eval_short_circuit(op, a, b, env),
                    _ => {}
                }
                let x = self.eval(a, env);
                let y = self.eval(b, env);
                if *op == BinOp::Mod {
                    self.check_nonzero_divisor(e.span, "%", b, &y, env);
                    if self.prove_pos(b, &y, env) {
                        env.add_edge(Atom::Zero, Atom::Expr(e.id), 0);
                        if let Some((ba, bc)) = self.eval_linear(b, env).and_then(Linear::as_atom_offset) {
                            env.add_edge(Atom::Expr(e.id), ba, bc.saturating_sub(1));
                        }
                        return AV::Int(Iv { lo: Some(0), hi: y.iv().hi.and_then(|h| h.checked_sub(1)) });
                    }
                    // Modulo by zero traps.
                    self.trap = true;
                    return AV::Top;
                }
                if *op == BinOp::Add {
                    self.record_midpoint_add_bounds(e, a, b, env);
                }
                if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Concat) {
                    use crate::types::{Ty, TyCon};
                    match self.operand_ty(e) {
                        // Checked Int arithmetic traps on overflow.
                        Some(t) if t == Ty::int() => {
                            if int_may_overflow(*op, x.iv(), y.iv()) {
                                self.trap = true;
                            }
                        }
                        // IEEE Float arithmetic and String/Array `++` never trap.
                        Some(Ty::Con(TyCon::Float | TyCon::String | TyCon::Array, _)) => {}
                        // A user `impl` (or an unknown instance) may do anything.
                        _ => self.trap = true,
                    }
                }
                match (op, x, y) {
                    (BinOp::Add, AV::Int(p), AV::Int(q)) => AV::Int(p.add(q)),
                    (BinOp::Sub, AV::Int(p), AV::Int(q)) => AV::Int(p.sub(q)),
                    (BinOp::Mul, AV::Int(p), AV::Int(q)) => AV::Int(p.mul(q)),
                    (BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne, AV::Int(p), AV::Int(q)) => {
                        AV::Bool(compare(*op, p, q).or_else(|| self.compare_symbolic(*op, a, b, env)))
                    }
                    (BinOp::Eq, AV::Bool(Some(p)), AV::Bool(Some(q))) => AV::Bool(Some(p == q)),
                    (BinOp::Ne, AV::Bool(Some(p)), AV::Bool(Some(q))) => AV::Bool(Some(p != q)),
                    (BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne, _, _) => {
                        AV::Bool(self.compare_symbolic(*op, a, b, env))
                    }
                    _ => AV::Top,
                }
            }
            ExprKind::If(c, then, els) => self.eval_if(c, then, els.as_deref(), env),
            ExprKind::Match(s, arms) => self.eval_match(s, arms, env),
            ExprKind::Block(b) => self.eval_block(b, env),
            ExprKind::Lambda(params, body) => {
                let m = env.mark();
                self.invalidate_captured_vars(env);
                for p in params {
                    env.insert(p.id, AV::Top);
                }
                self.not_run(|p| p.eval_block(body, env));
                env.undo(m);
                AV::Top
            }
            ExprKind::Handle(body, h) => {
                // Handlers run arbitrary clauses; assume the worst and
                // invalidate any outer `var` mutated inside the handler.
                self.trap = true;
                self.invalidate_captured_vars(env);
                let mut mutated = HashSet::new();
                collect_assigned_vars_expr(self.r, body, &mut mutated);
                if let Some((_, rb)) = &h.ret {
                    collect_assigned_vars_expr(self.r, rb, &mut mutated);
                }
                for c in &h.clauses {
                    collect_assigned_vars_expr(self.r, &c.body, &mut mutated);
                }
                if let Some(fin) = &h.finally {
                    collect_assigned_vars_expr(self.r, &fin.body, &mut mutated);
                }
                let outer_mut: Vec<NodeId> = mutated.into_iter().filter(|id| env.get(id).is_some()).collect();
                for &id in &outer_mut {
                    env.mutations.push(id);
                    env.invalidate_var_full(id);
                }
                if let Some((id, _, init)) = &h.state {
                    self.eval(init, env);
                    env.insert(*id, AV::Top);
                }
                self.diverged = false;
                self.eval(body, env);
                if let Some((p, rb)) = &h.ret {
                    let m = env.mark();
                    self.diverged = false;
                    bind_top(p, env);
                    self.eval(rb, env);
                    env.undo(m);
                }
                for c in &h.clauses {
                    let m = env.mark();
                    self.diverged = false;
                    for p in &c.params {
                        bind_top(p, env);
                    }
                    self.eval(&c.body, env);
                    env.undo(m);
                }
                if let Some(fin) = &h.finally {
                    let m = env.mark();
                    self.diverged = false;
                    self.eval(&fin.body, env);
                    env.undo(m);
                }
                for &id in &outer_mut {
                    env.invalidate_var_full(id);
                }
                self.diverged = false;
                AV::Top
            }
            ExprKind::Field(b, _, _) => {
                self.eval(b, env);
                AV::Top
            }
            ExprKind::Index(a, i) => {
                self.eval(a, env);
                let iv = self.eval(i, env);
                let base_ty = self.typed.expr_types.get(&a.id).map(|t| self.typed.subst.zonk(t));
                self.check_index_obligation(e.span, a, base_ty, i, &iv, env);
                // Out-of-bounds indexing traps.
                self.trap = true;
                AV::Top
            }
            ExprKind::Record(fs) => {
                for f in fs {
                    self.eval(&f.value, env);
                }
                AV::Top
            }
            ExprKind::RecordUpdate(b, fs) => {
                self.eval(b, env);
                for f in fs {
                    self.eval(&f.value, env);
                }
                AV::Top
            }
            ExprKind::Array(xs) | ExprKind::Tuple(xs) | ExprKind::Resume(xs) => {
                for x in xs {
                    self.eval(x, env);
                }
                if matches!(e.kind, ExprKind::Resume(_)) {
                    self.trap = true;
                }
                AV::Top
            }
            ExprKind::Ascribe(x, _) => self.eval(x, env),
            ExprKind::Assert(c) => {
                let cv = self.eval(c, env);
                self.check_total_assert(e.span, c, &cv);
                if cv != AV::Bool(Some(true)) {
                    self.trap = true;
                }
                AV::Top
            }
            ExprKind::Return(opt_e) => {
                let rv = match opt_e {
                    Some(x) => self.eval(x, env),
                    None => AV::Top,
                };
                self.returned = Some(match self.returned.take() {
                    Some(prev) => prev.join(rv),
                    None => rv,
                });
                self.diverged = true;
                AV::Top
            }
            ExprKind::While { cond, body } => self.eval_while(cond, body, env),
            ExprKind::For { pat, iter, body } => {
                self.eval(iter, env);
                if self.diverged {
                    return AV::Top;
                }
                let (mut_val, mut_len, mut_keys) = collect_mutated_kinds_block(self.r, self.typed, body);
                let invalidate_loop_vars = |env: &mut Env| {
                    for &id in &mut_val {
                        if env.get(&id).is_some() {
                            env.insert(id, AV::Top);
                            env.invalidate_local(id);
                        }
                    }
                    for &id in &mut_len {
                        env.invalidate_len(id);
                    }
                    for &id in &mut_keys {
                        env.invalidate_keys(id);
                    }
                };
                invalidate_loop_vars(env);
                let m = env.mark();
                bind_top(pat, env);
                self.inject_for_bounds(pat, iter, &mut_val, &mut_len, env);
                self.diverged = false;
                self.eval_block(body, env);
                env.undo(m);
                invalidate_loop_vars(env);
                self.diverged = false;
                self.trap = true;
                AV::Top
            }
            ExprKind::Interp(parts) => {
                for part in parts {
                    if let InterpPart::Expr { expr, .. } = part {
                        self.eval(expr, env);
                    }
                }
                self.trap = true;
                AV::Top
            }
            ExprKind::Try(x) => {
                self.eval(x, env);
                self.trap = true;
                AV::Top
            }
            ExprKind::StructLit { base, fields, .. } => {
                if let Some(b) = base {
                    self.eval(b, env);
                }
                for f in fields {
                    self.eval(&f.value, env);
                }
                self.trap = true;
                AV::Top
            }
            ExprKind::Dict(entries) => {
                for (k, v) in entries {
                    self.eval(k, env);
                    self.eval(v, env);
                }
                self.trap = true;
                AV::Top
            }
            ExprKind::Break | ExprKind::Continue | ExprKind::Placeholder => AV::Top,
        }
    }

    /// `a and b` / `a or b`: `b` runs only when `a` does not decide the result.
    fn eval_short_circuit(&mut self, op: &BinOp, a: &'r Expr, b: &'r Expr, env: &mut Env) -> AV {
        let (x, a_mut) = self.eval_tracked(a, env);
        if self.diverged {
            return AV::Top;
        }
        let mut b_mut = HashSet::new();
        collect_assigned_vars_expr(self.r, b, &mut b_mut);
        let outer_mut: Vec<NodeId> = b_mut.into_iter().filter(|id| env.get(id).is_some()).collect();
        let pre_mut: Vec<(NodeId, AV)> = outer_mut.iter().map(|id| (*id, env.get(id).cloned().unwrap_or(AV::Top))).collect();
        let m = env.mark();
        self.assume_guarded(a, *op == BinOp::And, env, &a_mut);
        // `b` runs only when `a` does not decide the result.
        let skipped = x == AV::Bool(Some(*op == BinOp::Or));
        let guaranteed = x == AV::Bool(Some(*op == BinOp::And));
        let before_trap = self.trap;
        let before_ret = if skipped { Some(self.returned.clone()) } else { None };
        let y = self.eval(b, env);
        let b_div = self.diverged;
        let post_mut: Vec<(NodeId, AV)> = outer_mut.iter().map(|id| (*id, env.get(id).cloned().unwrap_or(AV::Top))).collect();
        env.undo(m);
        if skipped {
            self.trap = before_trap;
            self.diverged = false;
            if let Some(r) = before_ret {
                self.returned = r;
            }
        } else if guaranteed {
            self.diverged = b_div;
            if !b_div {
                for (id, v) in post_mut {
                    env.invalidate_var_full(id);
                    env.insert(id, v);
                }
            }
        } else {
            self.diverged = false;
            for ((id, pre), (_, post)) in pre_mut.into_iter().zip(post_mut) {
                env.invalidate_var_full(id);
                env.insert(id, pre.join(post));
            }
        }
        return match (op, x, y) {
            (BinOp::And, AV::Bool(Some(false)), _) | (BinOp::And, _, AV::Bool(Some(false))) => AV::Bool(Some(false)),
            (BinOp::And, AV::Bool(Some(true)), AV::Bool(Some(true))) => AV::Bool(Some(true)),
            (BinOp::Or, AV::Bool(Some(true)), _) | (BinOp::Or, _, AV::Bool(Some(true))) => AV::Bool(Some(true)),
            (BinOp::Or, AV::Bool(Some(false)), AV::Bool(Some(false))) => AV::Bool(Some(false)),
            _ => AV::Bool(None),
        };
    }

    fn eval_if(&mut self, c: &'r Expr, then: &'r Block, els: Option<&'r Expr>, env: &mut Env) -> AV {
        let (cv, c_mut) = self.eval_tracked(c, env);
        if self.diverged {
            return AV::Top;
        }
        let mut mutated = HashSet::new();
        collect_assigned_vars_block(self.r, then, &mut mutated);
        if let Some(x) = els {
            collect_assigned_vars_expr(self.r, x, &mut mutated);
        }
        let outer_mut: Vec<NodeId> = mutated.into_iter().filter(|id| env.get(id).is_some()).collect();
        let pre_mut: Vec<(NodeId, AV)> = outer_mut.iter().map(|id| (*id, env.get(id).cloned().unwrap_or(AV::Top))).collect();
        let run_then = |p: &mut Self, env: &mut Env| -> (AV, bool, Vec<(NodeId, AV)>) {
            let m = env.mark();
            p.diverged = false;
            p.assume_guarded(c, true, env, &c_mut);
            let v = p.eval_block(then, env);
            let div = p.diverged;
            let after: Vec<(NodeId, AV)> = outer_mut.iter().map(|id| (*id, env.get(id).cloned().unwrap_or(AV::Top))).collect();
            env.undo(m);
            (v, div, after)
        };
        let run_else = |p: &mut Self, env: &mut Env, x: &'r Expr| -> (AV, bool, Vec<(NodeId, AV)>) {
            let m = env.mark();
            p.diverged = false;
            p.assume_guarded(c, false, env, &c_mut);
            let v = p.eval(x, env);
            let div = p.diverged;
            let after: Vec<(NodeId, AV)> = outer_mut.iter().map(|id| (*id, env.get(id).cloned().unwrap_or(AV::Top))).collect();
            env.undo(m);
            (v, div, after)
        };
        match cv {
            AV::Bool(Some(true)) => {
                let (v, div, after) = run_then(self, env);
                self.diverged = div;
                if !div {
                    for (id, val) in after {
                        env.invalidate_var_full(id);
                        env.insert(id, val);
                    }
                }
                v
            }
            AV::Bool(Some(false)) => match els {
                Some(x) => {
                    let (v, div, after) = run_else(self, env, x);
                    self.diverged = div;
                    if !div {
                        for (id, val) in after {
                            env.invalidate_var_full(id);
                            env.insert(id, val);
                        }
                    }
                    v
                }
                None => {
                    self.diverged = false;
                    AV::Top
                }
            },
            _ => {
                let (a, then_div, then_after) = run_then(self, env);
                let (b, else_div, else_after) = match els {
                    Some(x) => run_else(self, env, x),
                    None => (AV::Top, false, pre_mut),
                };
                match (then_div, else_div) {
                    (true, true) => {
                        self.diverged = true;
                        AV::Top
                    }
                    (true, false) => {
                        self.diverged = false;
                        if els.is_none() {
                            // `if cond { return ... }` fell through: `cond` is false!
                            self.assume_guarded(c, false, env, &c_mut);
                        } else {
                            self.assume_guarded(c, false, env, &c_mut);
                            for (id, val) in else_after {
                                env.invalidate_var_full(id);
                                env.insert(id, val);
                            }
                        }
                        b
                    }
                    (false, true) => {
                        self.diverged = false;
                        self.assume_guarded(c, true, env, &c_mut);
                        for (id, val) in then_after {
                            env.invalidate_var_full(id);
                            env.insert(id, val);
                        }
                        a
                    }
                    (false, false) => {
                        self.diverged = false;
                        for ((id, tv), (_, ev)) in then_after.into_iter().zip(else_after) {
                            env.invalidate_var_full(id);
                            env.insert(id, tv.join(ev));
                        }
                        if els.is_some() { a.join(b) } else { AV::Top }
                    }
                }
            }
        }
    }

    fn eval_match(&mut self, s: &'r Expr, arms: &'r [Arm], env: &mut Env) -> AV {
        self.eval(s, env);
        if self.diverged {
            return AV::Top;
        }
        let scrut_local = self.local(s);
        let mut mutated = HashSet::new();
        for a in arms {
            if let Some(g) = &a.guard {
                collect_assigned_vars_expr(self.r, g, &mut mutated);
            }
            collect_assigned_vars_expr(self.r, &a.body, &mut mutated);
        }
        let outer_mut: Vec<NodeId> = mutated.into_iter().filter(|id| env.get(id).is_some()).collect();
        let match_mark = env.mark();
        let mut acc: Option<AV> = None;
        let mut mut_acc: Option<Vec<(NodeId, AV)>> = None;
        let mut all_div = !arms.is_empty();
        for a in arms {
            let m = env.mark();
            self.diverged = false;
            bind_top(&a.pat, env);
            if let (Some(sid), PatKind::Int(k)) = (scrut_local, &a.pat.kind) {
                env.insert(sid, AV::Int(Iv::konst(*k)));
                env.add_eq(Atom::Local(sid), Atom::Zero, *k as i128);
            }
            let mut guard_after: Option<Vec<(NodeId, AV)>> = None;
            let mut guard_div = false;
            if let Some(g) = &a.guard {
                let (_, g_mut) = self.eval_tracked(g, env);
                guard_div = self.diverged;
                if !guard_div {
                    guard_after = Some(
                        outer_mut
                            .iter()
                            .map(|id| (*id, env.get(id).cloned().unwrap_or(AV::Top)))
                            .collect(),
                    );
                    self.assume_guarded(g, true, env, &g_mut);
                }
            }
            let v = if self.diverged { AV::Top } else { self.eval(&a.body, env) };
            let arm_div = self.diverged;
            let arm_after: Vec<(NodeId, AV)> = outer_mut.iter().map(|id| (*id, env.get(id).cloned().unwrap_or(AV::Top))).collect();
            env.undo(m);
            // A failed guard still runs before subsequent arms are tried:
            // join its mutations into the fallthrough environment for later arms.
            if !guard_div {
                if let Some(g_vals) = guard_after {
                    for (id, gv) in g_vals {
                        let prev = env.get(&id).cloned().unwrap_or(AV::Top);
                        env.invalidate_var_full(id);
                        env.insert(id, prev.join(gv));
                    }
                } else if let (Some(sid), PatKind::Int(k)) = (scrut_local, &a.pat.kind) {
                    // Unconditional integer literal arm didn't match: refine `sid != k` for later arms.
                    if *k == 0 {
                        env.add_neq_zero(Atom::Local(sid));
                    }
                    let cur = env.get(&sid).cloned().unwrap_or(AV::Top).iv();
                    if let Some(r) = refine_with_cur(BinOp::Ne, cur, Iv::konst(*k)) {
                        env.insert(sid, AV::Int(cur.meet(r)));
                    }
                }
            }
            if !arm_div {
                all_div = false;
                acc = Some(match acc {
                    None => v,
                    Some(p) => p.join(v),
                });
                mut_acc = Some(match mut_acc {
                    None => arm_after,
                    Some(prev) => prev.into_iter().zip(arm_after).map(|((id, p), (_, q))| (id, p.join(q))).collect(),
                });
            }
        }
        env.undo(match_mark);
        if all_div {
            self.diverged = true;
            AV::Top
        } else {
            self.diverged = false;
            if let Some(joined) = mut_acc {
                for (id, val) in joined {
                    env.invalidate_var_full(id);
                    env.insert(id, val);
                }
            }
            acc.unwrap_or(AV::Top)
        }
    }

    fn eval_while(&mut self, cond: &'r Expr, body: &'r Block, env: &mut Env) -> AV {
        let mut mutated = HashSet::new();
        collect_assigned_vars_expr(self.r, cond, &mut mutated);
        collect_assigned_vars_block(self.r, body, &mut mutated);
        let outer_mut: Vec<NodeId> = mutated.into_iter().filter(|id| env.get(id).is_some()).collect();
        for &id in &outer_mut {
            env.invalidate_var_full(id);
        }
        let (_, cond_mut) = self.eval_tracked(cond, env);
        if !self.diverged {
            let m = env.mark();
            self.assume_guarded(cond, true, env, &cond_mut);
            self.eval_block(body, env);
            env.undo(m);
            for &id in &outer_mut {
                env.invalidate_var_full(id);
            }
            self.diverged = false;
        }
        self.trap = true;
        AV::Top
    }

    fn call(&mut self, e: &'r Expr, callee: &'r Expr, args: &[&'r Expr], env: &mut Env) -> AV {
        // Resolve receiver dot-calls (`x.foo(a, b)`) into `(target, all_args)` first.
        let mut all_args: Vec<&Expr> = Vec::with_capacity(args.len() + 1);
        let mut vals: Vec<AV> = Vec::with_capacity(args.len() + 1);
        let target: Option<ValueRef> = if let Some(dc) = self.typed.dot_calls.get(&e.id).copied() {
            if let ExprKind::Field(base, _, _) = &callee.kind {
                all_args.push(base);
                vals.push(self.eval(base, env));
            }
            for &a in args {
                all_args.push(a);
                vals.push(self.eval(a, env));
            }
            match dc {
                crate::infer::DotCall::Fn(v) => Some(v),
                crate::infer::DotCall::Method(tr, idx) => Some(ValueRef::Method(tr, idx)),
            }
        } else {
            for &a in args {
                all_args.push(a);
                vals.push(self.eval(a, env));
            }
            match (&callee.kind, self.r.res.get(&callee.id)) {
                (ExprKind::Var(_) | ExprKind::Ctor(_), Some(Res::Value(v))) => Some(*v),
                (ExprKind::Var(_), Some(Res::Local(LocalId(b)))) if self.local_fns.contains_key(b) => {
                    if let Some(dec) = self.cur_decreases.clone() {
                        if dec.local_id == Some(*b) {
                            self.check_total_decreases_call(e.span, &dec, &all_args, env);
                        }
                    }
                    // Review S14: call-site checks for local functions too.
                    let (f, f_src) = self.local_fns[b];
                    self.check_call_site(e, f, f_src, &all_args, &vals, env);
                    self.check_total_callee(e.span, f, f_src);
                    self.invalidate_captured_vars(env);
                    // Its body is not summarized (it may capture); assume a trap.
                    self.trap = true;
                    return AV::Top;
                }
                _ => {
                    self.eval(callee, env);
                    // An unknown (first-class) callee may do anything.
                    self.trap = true;
                    None
                }
            }
        };

        // Check collection membership predicates (`d.contains(k)`, `c.has(k)`, `xs.has(i)`).
        if let Some((coll, key, is_array_has)) = self.membership_call(e) {
            let is_std_pred = matches!(target, Some(ValueRef::Def(d)) if is_std_domain_pred(self.r, d));
            if !is_std_pred {
                // Custom `Index::has` impl may trap or mutate captured vars.
                self.invalidate_captured_vars(env);
                self.trap = true;
            }
            if is_array_has {
                let key_av = vals.get(1).cloned().unwrap_or(AV::Top);
                if self.prove_has_key(coll, key, env)
                    || (self.prove_nonneg(key, &key_av, env) && self.prove_lt_len(key, &key_av, coll, env))
                {
                    return AV::Bool(Some(true));
                }
            } else if self.prove_has_key(coll, key, env) {
                return AV::Bool(Some(true));
            }
            return AV::Bool(None);
        }

        match target {
            Some(ValueRef::Builtin(b)) => {
                let (name, module) = (self.r.builtins[b.index()].name, self.r.builtins[b.index()].module);
                if module == Some("int") && matches!(name, "quot" | "rem") && all_args.len() == 2 {
                    let op_lbl = if name == "quot" { "int::quot" } else { "int::rem" };
                    self.check_nonzero_divisor(e.span, op_lbl, all_args[1], &vals[1], env);
                    if name == "quot" {
                        self.record_div_expr_bounds(e, all_args[0], all_args[1], false, env);
                    }
                }
                if module == Some("array") && name == "dot" && all_args.len() == 2 && self.report_calls && self.in_total {
                    let proved = match (self.local(all_args[0]), self.local(all_args[1])) {
                        (Some(a), Some(b)) => {
                            env.diff_ub(Atom::Len(a), Atom::Len(b)).is_some_and(|w| w <= 0)
                                && env.diff_ub(Atom::Len(b), Atom::Len(a)).is_some_and(|w| w <= 0)
                        }
                        _ => match (&unwrap_trivial(all_args[0]).kind, &unwrap_trivial(all_args[1]).kind) {
                            (ExprKind::Array(xs), ExprKind::Array(ys)) => xs.len() == ys.len(),
                            _ => false,
                        },
                    };
                    if !proved {
                        let a_s = crate::fmt::expr_to_string(all_args[0]);
                        let b_s = crate::fmt::expr_to_string(all_args[1]);
                        self.diags.push(
                            Diagnostic::error(
                                "E_TOTAL_OBLIGATION",
                                self.source,
                                e.span,
                                format!(
                                    "Cannot prove `len({a_s}) == len({b_s})` for `array::dot({a_s}, {b_s})` inside `total fn {}`.",
                                    self.cur_fn_name
                                ),
                            )
                            .with_hint(format!(
                                "Add a guard (`if len({a_s}) == len({b_s}) {{ ... }}`), lift `requires len({a_s}) == len({b_s})` into the signature, or drop `total`."
                            )),
                        );
                    }
                }
                if builtin_may_trap(name, module, &vals) {
                    self.trap = true;
                }
                if (name == "str_len" || (module.is_some() && name == "len")) && all_args.len() == 1 {
                    match &unwrap_trivial(all_args[0]).kind {
                        ExprKind::Array(xs) => return AV::Int(Iv::konst(xs.len() as i64)),
                        ExprKind::Str(s) => return AV::Int(Iv::konst(s.len() as i64)),
                        _ => {}
                    }
                }
                builtin(name, module, &vals)
            }
            Some(ValueRef::Ctor(_)) => AV::Top,
            Some(ValueRef::Method(tr, idx)) => {
                if is_builtin_len_call(self.r, self.typed, tr, all_args.first().copied()) {
                    if let Some(arg0) = all_args.first() {
                        match &unwrap_trivial(arg0).kind {
                            ExprKind::Array(xs) => return AV::Int(Iv::konst(xs.len() as i64)),
                            ExprKind::Str(s) => return AV::Int(Iv::konst(s.len() as i64)),
                            _ => {}
                        }
                    }
                    return AV::Int(Iv { lo: Some(0), hi: None });
                }
                let ti = self.r.trait_(tr);
                if ti.name == "Index"
                    && self.r.modules[ti.module].is_std()
                    && ti.methods.get(idx as usize).is_some_and(|m| m.name == "index")
                    && all_args.len() == 2
                {
                    let base_ty = self.typed.expr_types.get(&all_args[0].id).map(|t| self.typed.subst.zonk(t));
                    self.check_index_obligation(e.span, all_args[0], base_ty, all_args[1], &vals[1], env);
                }
                self.invalidate_captured_vars(env);
                self.trap = true;
                AV::Top
            }
            Some(ValueRef::Def(d)) if matches!(self.r.def(d).kind, DefKind::Fn) => {
                if let Some(dec) = self.cur_decreases.clone() {
                    if dec.def == Some(d) {
                        self.check_total_decreases_call(e.span, &dec, &all_args, env);
                    }
                }
                let Some(f) = self.r.fn_decl(d) else {
                    self.invalidate_captured_vars(env);
                    self.trap = true;
                    return AV::Top;
                };
                if f.params.len() != vals.len() {
                    self.invalidate_captured_vars(env);
                    self.trap = true;
                    return AV::Top;
                }
                self.check_call_site(e, f, self.r.def(d).source, &all_args, &vals, env);
                self.check_total_callee(e.span, f, self.r.def(d).source);
                if self.r.def(d).is_std && self.r.def(d).name == "floor_div" && all_args.len() == 2 {
                    self.record_div_expr_bounds(e, all_args[0], all_args[1], true, env);
                }
                if self.r.def(d).is_std
                    && matches!(
                        self.r.def(d).name.as_str(),
                        "dict::len"
                            | "sorted_dict::len"
                            | "set::len"
                            | "list::len"
                            | "range::len"
                            | "dict__len"
                            | "sorted_dict__len"
                            | "set__len"
                            | "list__len"
                            | "range__len"
                    )
                {
                    return AV::Int(Iv { lo: Some(0), hi: None });
                }
                let is_pure_first_order_std = self.r.def(d).is_std
                    && (self.r.def(d).name == "floor_div" || is_std_domain_pred(self.r, d));
                if !is_pure_first_order_std {
                    self.invalidate_captured_vars(env);
                }
                let (v, body_traps) = self.summary(d);
                if body_traps {
                    self.trap = true;
                }
                v
            }
            _ => {
                // Trait methods, operations, impl methods and constants used
                // as functions: unknown code.
                self.invalidate_captured_vars(env);
                self.trap = true;
                AV::Top
            }
        }
    }

    /// Check `f`'s preconditions at a call with argument values `vals`:
    /// report a certain violation (during the main walk) and record that the
    /// call may trap unless every precondition is known to hold. A callee
    /// with postconditions may trap on them too.
    fn check_call_site(&mut self, e: &'r Expr, f: &'r FnDecl, callee_source: SourceId, args: &[&'r Expr], vals: &[AV], caller_env: &Env) {
        if self.checking.contains(&f.id) || self.checking.len() > 16 {
            self.trap = true;
            return;
        }
        self.checking.push(f.id);
        self.check_call_site_inner(e, f, callee_source, args, vals, caller_env);
        self.checking.pop();
    }

    fn check_call_site_inner(&mut self, e: &'r Expr, f: &'r FnDecl, callee_source: SourceId, args: &[&'r Expr], vals: &[AV], caller_env: &Env) {
        let mut callee_env = Env::new();
        for (p, v) in f.params.iter().zip(vals) {
            callee_env.insert(p.id, v.clone());
        }
        // Transfer symbolic relational, length, non-zero, and membership facts
        // from the caller's arguments to the callee's parameters.
        let arg_lins: Vec<Option<(Atom, i128)>> = args
            .iter()
            .map(|a| self.eval_linear(a, caller_env).and_then(Linear::as_atom_offset))
            .collect();
        let arg_locals: Vec<Option<NodeId>> = args.iter().map(|a| self.local(a)).collect();
        for (j, p) in f.params.iter().enumerate() {
            let arg = unwrap_trivial(args[j]);
            if self.prove_neq_zero(arg, &vals[j], caller_env) {
                callee_env.add_neq_zero(Atom::Local(p.id));
            }
            if let Some((u, c)) = arg_lins[j] {
                if let Some(w) = caller_env.diff_ub(Atom::Zero, u) {
                    // `0 - u <= w` => `0 - (u + c) <= w - c`.
                    callee_env.add_edge(Atom::Zero, Atom::Local(p.id), w.saturating_sub(c));
                }
                if let Some(w) = caller_env.diff_ub(u, Atom::Zero) {
                    // `u - 0 <= w` => `(u + c) - 0 <= w + c`.
                    callee_env.add_edge(Atom::Local(p.id), Atom::Zero, w.saturating_add(c));
                }
            }
            if let Some(aid) = arg_locals[j] {
                if let Some(w) = caller_env.diff_ub(Atom::Zero, Atom::Len(aid)) {
                    callee_env.add_edge(Atom::Zero, Atom::Len(p.id), w);
                }
                if let Some(w) = caller_env.diff_ub(Atom::Len(aid), Atom::Zero) {
                    callee_env.add_edge(Atom::Len(p.id), Atom::Zero, w);
                }
                if caller_env.is_neq_zero(Atom::Len(aid)) {
                    callee_env.add_neq_zero(Atom::Len(p.id));
                }
                for (cid, ka) in &caller_env.has_key {
                    if *cid == aid && !matches!(ka, KeyAtom::Local(_)) {
                        callee_env.add_has_key(p.id, ka.clone());
                    }
                }
            } else if let ExprKind::Array(elems) = &arg.kind {
                callee_env.add_eq(Atom::Len(p.id), Atom::Zero, elems.len() as i128);
            } else if let ExprKind::Dict(entries) = &arg.kind {
                for (ek, _) in entries {
                    if let Some(ka) = self.key_atom(ek) {
                        if !matches!(ka, KeyAtom::Local(_)) {
                            callee_env.add_has_key(p.id, ka);
                        }
                    }
                }
            }
        }
        // Pairwise relations between arguments `(j, k)`.
        for j in 0..f.params.len() {
            for k in 0..f.params.len() {
                if j == k {
                    continue;
                }
                let pj = f.params[j].id;
                let pk = f.params[k].id;
                if let (Some((uj, cj)), Some((uk, ck))) = (arg_lins[j], arg_lins[k]) {
                    if let Some(w) = caller_env.diff_ub(uj, uk) {
                        // `(uj + cj) - (uk + ck) <= w + cj - ck`.
                        callee_env.add_edge(Atom::Local(pj), Atom::Local(pk), w.saturating_add(cj - ck));
                    }
                }
                if let (Some((uj, cj)), Some(ak)) = (arg_lins[j], arg_locals[k]) {
                    if let Some(w) = caller_env.diff_ub(uj, Atom::Len(ak)) {
                        callee_env.add_edge(Atom::Local(pj), Atom::Len(pk), w.saturating_add(cj));
                    }
                    if let Some(w) = caller_env.diff_ub(Atom::Len(ak), uj) {
                        callee_env.add_edge(Atom::Len(pk), Atom::Local(pj), w.saturating_sub(cj));
                    }
                }
                if let (Some(aj), Some(ak)) = (arg_locals[j], arg_locals[k]) {
                    if let Some(w) = caller_env.diff_ub(Atom::Len(aj), Atom::Len(ak)) {
                        callee_env.add_edge(Atom::Len(pj), Atom::Len(pk), w);
                    }
                    if caller_env.has_membership(aj, &KeyAtom::Local(ak)) {
                        callee_env.add_has_key(pj, KeyAtom::Local(pk));
                    }
                }
                if let (Some(aj), Some(ka)) = (arg_locals[j], self.key_atom(args[k])) {
                    if caller_env.has_membership(aj, &ka) {
                        callee_env.add_has_key(pj, KeyAtom::Local(pk));
                    }
                }
            }
        }

        for c in &f.contracts {
            match c.kind {
                ContractKind::Ensures => {
                    self.trap = true;
                    continue;
                }
                ContractKind::Decreases => continue,
                // `spec` contracts are checked only in test/debug runs and
                // are never assumed: treat them as possible traps.
                ContractKind::SpecRequires | ContractKind::SpecEnsures => {
                    self.trap = true;
                    continue;
                }
                ContractKind::Requires => {}
            }
            let quiet = std::mem::replace(&mut self.report_calls, false);
            let outer_total = std::mem::replace(&mut self.in_total, false);
            let (v, may_trap) = self.eval_cond(&c.expr, &mut callee_env.clone());
            self.in_total = outer_total;
            self.report_calls = quiet;
            if may_trap || v != AV::Bool(Some(true)) {
                self.trap = true;
            }
            if self.report_calls {
                if v == AV::Bool(Some(false)) {
                    let cond = crate::fmt::expr_to_string(&c.expr);
                    let callee_loc = format_loc(self.sources, callee_source, c.span);
                    let d = Diagnostic::error(
                        "E_CONTRACT_VIOLATION",
                        self.source,
                        e.span,
                        format!("This call to `{}` always breaks its precondition `requires {}`.", f.name, cond),
                    )
                    .with_hint(format!("Pass arguments that satisfy `{}`.", cond))
                    .with_note(format!(
                        "Precondition `requires {}` is declared on `{}` at {} (bytes {}..{}); the caller is to blame.",
                        cond, f.name, callee_loc, c.span.start, c.span.end
                    ));
                    self.diags.push(d);
                } else if self.in_total && v != AV::Bool(Some(true)) {
                    let cond = crate::fmt::expr_to_string(&c.expr);
                    let callee_loc = format_loc(self.sources, callee_source, c.span);
                    let d = Diagnostic::error(
                        "E_TOTAL_OBLIGATION",
                        self.source,
                        e.span,
                        format!(
                            "Cannot prove precondition `requires {}` of `{}` inside `total fn {}`.",
                            cond, f.name, self.cur_fn_name
                        ),
                    )
                    .with_hint("Add a guard (`if ... { ... }`), lift the precondition into `requires`, or drop `total`.")
                    .with_note(format!(
                        "Precondition `requires {}` is declared on `{}` at {}.",
                        cond, f.name, callee_loc
                    ));
                    self.diags.push(d);
                }
            }
        }
    }

    /// Result interval of a non-recursive function with unknown arguments,
    /// and whether its body may trap (recursive or too deep: unknown, so
    /// assume it may).
    fn summary(&mut self, d: DefId) -> (AV, bool) {
        if let Some(v) = self.summaries.get(&d) {
            return v.clone();
        }
        if self.in_progress.contains(&d) || self.in_progress.len() > 16 || self.r.graph_with_dispatch().is_recursive(d) {
            return (AV::Top, true);
        }
        let Some(f) = self.r.fn_decl(d) else { return (AV::Top, true) };
        self.in_progress.push(d);
        let quiet = std::mem::replace(&mut self.report_calls, false);
        let outer_trap = std::mem::replace(&mut self.trap, false);
        let mut env = Env::new();
        for p in &f.params {
            env.insert(p.id, AV::Top);
        }
        for c in &f.contracts {
            if c.kind == ContractKind::Requires {
                self.assume(&c.expr, true, &mut env);
            }
        }
        let v = self.eval_fn_body(&f.body, &mut env);
        let traps = std::mem::replace(&mut self.trap, outer_trap) || f.contracts.iter().any(|c| c.kind.is_spec());
        self.report_calls = quiet;
        self.in_progress.pop();
        // Summaries computed under requires-assumptions are only valid when
        // there are none.
        let v = if f.contracts.iter().any(|c| c.kind == ContractKind::Requires) { AV::Top } else { v };
        self.summaries.insert(d, (v.clone(), traps));
        (v, traps)
    }
}

fn bind_top(p: &Pat, env: &mut Env) {
    for (id, _) in p.binders() {
        env.insert(id, AV::Top);
    }
}

fn builtin(name: &str, module: Option<&str>, vals: &[AV]) -> AV {
    let iv = |i: usize| vals.get(i).map(|v| v.iv()).unwrap_or(Iv::TOP);
    let nonneg = AV::Int(Iv { lo: Some(0), hi: None });
    match (module, name) {
        (None, "str_len") | (Some(_), "len") => nonneg,
        (None, "abs_int") => {
            let a = iv(0);
            match a.lo {
                Some(l) if l > i64::MIN => {
                    let hi = match (a.lo, a.hi) {
                        (Some(l), Some(h)) => Some(l.abs().max(h.abs())),
                        _ => None,
                    };
                    let lo = if l >= 0 { Some(l) } else if a.hi.map(|h| h <= 0).unwrap_or(false) { a.hi.map(|h| -h) } else { Some(0) };
                    AV::Int(Iv { lo, hi })
                }
                _ => AV::Top,
            }
        }
        (None, "min_int") => {
            let (a, b) = (iv(0), iv(1));
            AV::Int(Iv { lo: opt2(a.lo, b.lo, |x, y| Some(x.min(y))), hi: match (a.hi, b.hi) {
                (Some(x), Some(y)) => Some(x.min(y)),
                (Some(x), None) | (None, Some(x)) => Some(x),
                _ => None,
            } })
        }
        (None, "max_int") => {
            let (a, b) = (iv(0), iv(1));
            AV::Int(Iv { lo: match (a.lo, b.lo) {
                (Some(x), Some(y)) => Some(x.max(y)),
                (Some(x), None) | (None, Some(x)) => Some(x),
                _ => None,
            }, hi: opt2(a.hi, b.hi, |x, y| Some(x.max(y))) })
        }
        // Review S4: a constant division that traps (`/ 0`, `MIN / -1`) has
        // no value; never fold it to a number.
        (Some("int"), "quot") => match (iv(0), iv(1)) {
            (a, b) if a.lo.is_some() && a.lo == a.hi && b.lo.is_some() && b.lo == b.hi => match a.lo.unwrap().checked_div(b.lo.unwrap()) {
                Some(q) => AV::Int(Iv::konst(q)),
                None => AV::Top,
            },
            _ => AV::Top,
        },
        (Some("int"), "rem") => match iv(1) {
            b if b.lo.is_some() && b.lo == b.hi && b.lo != Some(0) => {
                // Review S2: |rem(a, b)| <= |b| - 1, computed without
                // overflow (|i64::MIN| - 1 is i64::MAX).
                let m = (b.lo.unwrap().unsigned_abs() - 1) as i64;
                let a = iv(0);
                let lo = if a.lo.map(|l| l >= 0).unwrap_or(false) { 0 } else { -m };
                let hi = if a.hi.map(|h| h <= 0).unwrap_or(false) { 0 } else { m };
                AV::Int(Iv { lo: Some(lo), hi: Some(hi) })
            }
            _ => AV::Top,
        },
        _ => AV::Top,
    }
}

/// Lowest and highest possible value of an interval (unbounded ends are the
/// extremes of `Int`), widened so that arithmetic on them cannot overflow.
fn bounds(i: Iv) -> (i128, i128) {
    (i.lo.unwrap_or(i64::MIN) as i128, i.hi.unwrap_or(i64::MAX) as i128)
}

fn fits(x: i128) -> bool {
    x >= i64::MIN as i128 && x <= i64::MAX as i128
}

/// Can checked Int `a op b` overflow for some values in the intervals?
fn int_may_overflow(op: BinOp, a: Iv, b: Iv) -> bool {
    let ((al, ah), (bl, bh)) = (bounds(a), bounds(b));
    match op {
        BinOp::Add => !fits(al + bl) || !fits(ah + bh),
        BinOp::Sub => !fits(al - bh) || !fits(ah - bl),
        BinOp::Mul => [al * bl, al * bh, ah * bl, ah * bh].iter().any(|p| !fits(*p)),
        // `/` is not defined on Int (rejected by the type checker).
        _ => true,
    }
}

/// Can this built-in trap for some arguments in `vals`? (Review S4.)
fn builtin_may_trap(name: &str, module: Option<&str>, vals: &[AV]) -> bool {
    let iv = |i: usize| vals.get(i).map(|v| v.iv()).unwrap_or(Iv::TOP);
    let may_be = |i: Iv, x: i64| {
        let (lo, hi) = bounds(i);
        lo <= x as i128 && x as i128 <= hi
    };
    if module == Some("int") && matches!(name, "quot" | "rem") {
        return may_be(iv(1), 0) || (may_be(iv(0), i64::MIN) && may_be(iv(1), -1));
    }
    if let Some(m) = module {
        return !matches!(
            (m, name),
            (
                "dict" | "sorted_dict" | "set",
                "empty" | "len" | "get" | "get_or" | "insert" | "remove" | "contains" | "keys" | "values" | "entries" | "min_entry" | "max_entry" | "range"
            ) | (
                "str",
                "len" | "char_len" | "chars" | "parse_int" | "parse_float" | "starts_with" | "ends_with" | "trim" | "contains" | "join"
            ) | ("array", "len" | "scale" | "sum" | "sort")
        );
    }
    match name {
        "floor_div" => may_be(iv(1), 0) || (may_be(iv(0), i64::MIN) && may_be(iv(1), -1)),
        "bit_shl" | "bit_shr" => {
            let (lo, hi) = bounds(iv(1));
            lo < 0 || hi > 63
        }
        "show" | "cmp" | "approx" | "to_float" | "sqrt" | "exp" | "log" | "wrapping_add" | "wrapping_sub" | "wrapping_mul" | "bit_xor" | "bit_and" | "len" | "push" => false,
        // `to_int`, `abs` (i64::MIN overflows), `range`, `dot`, `set`, and anything unknown.
        _ => true,
    }
}

fn negate(op: BinOp) -> BinOp {
    match op {
        BinOp::Lt => BinOp::Ge,
        BinOp::Le => BinOp::Gt,
        BinOp::Gt => BinOp::Le,
        BinOp::Ge => BinOp::Lt,
        BinOp::Eq => BinOp::Ne,
        BinOp::Ne => BinOp::Eq,
        o => o,
    }
}

/// `a op b` ⇔ `b flip(op) a`.
fn flip(op: BinOp) -> BinOp {
    match op {
        BinOp::Lt => BinOp::Gt,
        BinOp::Le => BinOp::Ge,
        BinOp::Gt => BinOp::Lt,
        BinOp::Ge => BinOp::Le,
        o => o,
    }
}

/// Interval of `x` such that `x op b` for some value of `b`, also tightening
/// endpoints for `x != k` when `cur` touches `k`.
fn refine_with_cur(op: BinOp, cur: Iv, b: Iv) -> Option<Iv> {
    let dec = |v: Option<i64>| v.and_then(|x| x.checked_sub(1));
    let inc = |v: Option<i64>| v.and_then(|x| x.checked_add(1));
    match op {
        BinOp::Lt => Some(Iv { lo: None, hi: dec(b.hi) }),
        BinOp::Le => Some(Iv { lo: None, hi: b.hi }),
        BinOp::Gt => Some(Iv { lo: inc(b.lo), hi: None }),
        BinOp::Ge => Some(Iv { lo: b.lo, hi: None }),
        BinOp::Eq => Some(b),
        BinOp::Ne => {
            if b.lo.is_some() && b.lo == b.hi {
                let k = b.lo.unwrap();
                if cur.lo == Some(k) {
                    return Some(Iv { lo: k.checked_add(1), hi: None });
                }
                if cur.hi == Some(k) {
                    return Some(Iv { lo: None, hi: k.checked_sub(1) });
                }
            }
            None
        }
        _ => None,
    }
}

fn compare(op: BinOp, a: Iv, b: Iv) -> Option<bool> {
    if a.is_empty() || b.is_empty() {
        return None;
    }
    // a < b definitely when a.hi < b.lo, definitely not when a.lo >= b.hi.
    let lt = |a: Iv, b: Iv| -> Option<bool> {
        match (a.hi, b.lo) {
            (Some(ah), Some(bl)) if ah < bl => return Some(true),
            _ => {}
        }
        match (a.lo, b.hi) {
            (Some(al), Some(bh)) if al >= bh => Some(false),
            _ => None,
        }
    };
    let le = |a: Iv, b: Iv| -> Option<bool> {
        match (a.hi, b.lo) {
            (Some(ah), Some(bl)) if ah <= bl => return Some(true),
            _ => {}
        }
        match (a.lo, b.hi) {
            (Some(al), Some(bh)) if al > bh => Some(false),
            _ => None,
        }
    };
    match op {
        BinOp::Lt => lt(a, b),
        BinOp::Le => le(a, b),
        BinOp::Gt => lt(b, a),
        BinOp::Ge => le(b, a),
        BinOp::Eq => {
            if a.lo.is_some() && a.lo == a.hi && a == b {
                Some(true)
            } else if lt(a, b) == Some(true) || lt(b, a) == Some(true) {
                Some(false)
            } else {
                None
            }
        }
        BinOp::Ne => compare(BinOp::Eq, a, b).map(|v| !v),
        _ => None,
    }
}
