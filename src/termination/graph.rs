//! Directed qualifier constraint graph (`Finishes <= MayLoop`) and the searches
//! over it.

use std::cell::Cell;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::rc::Rc;

use crate::ast::NodeId;
use crate::ids::DefId;
use crate::infer::{HandlerPart, LoopKind};
use crate::resolve::ValueRef;
use crate::span::{SourceId, Span};

/// A node in the termination constraint graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct QId(pub u32);

impl QId {
    /// Bottom element: guaranteed to finish (never seeded).
    pub const FINISHES: QId = QId(0);
    /// Top seed root: every primitive source of possible non-termination flows
    /// out of `MAY_LOOP`.
    pub const MAY_LOOP: QId = QId(1);

    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// What primitive source seeded `MayLoop` onto a qualifier node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SeedKind {
    While,
    ForLoop,
    Recursion,
    NegativeType,
    SelfRefEffect,
    OneShotClosure,
    WrittenFn,
    WrittenDiverge,
    PubFn,
    LocalFn,
    TraitMethod,
    ExternFn,
}

impl SeedKind {
    pub fn from_loop_kind(k: LoopKind) -> Option<SeedKind> {
        match k {
            LoopKind::While => Some(SeedKind::While),
            LoopKind::Recursion => Some(SeedKind::Recursion),
            LoopKind::NegativeType => Some(SeedKind::NegativeType),
            LoopKind::SelfRefEffect => Some(SeedKind::SelfRefEffect),
            LoopKind::OneShotClosure => Some(SeedKind::OneShotClosure),
            LoopKind::SccCall => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            SeedKind::While => "while",
            SeedKind::ForLoop => "for_loop",
            SeedKind::Recursion => "recursion",
            SeedKind::NegativeType => "negative_type",
            SeedKind::SelfRefEffect => "self_ref_effect",
            SeedKind::OneShotClosure => "oneshot_closure",
            SeedKind::WrittenFn => "written_fn",
            SeedKind::WrittenDiverge => "written_diverge",
            SeedKind::PubFn => "pub_fn",
            SeedKind::LocalFn => "local_fn",
            SeedKind::TraitMethod => "trait_method",
            SeedKind::ExternFn => "extern_fn",
        }
    }
}

/// Source location and kind of a `MayLoop` seed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SeedInfo {
    pub kind: SeedKind,
    pub source: SourceId,
    pub span: Span,
}

/// Which callable a solved summary belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SummaryOrigin {
    Def(DefId),
    Local(NodeId),
    Value(ValueRef),
}

/// Why a directed flow edge `from -> to` was added to the graph.
#[derive(Clone, Copy, Debug)]
pub enum EdgeWhy {
    Seed(SeedInfo),
    Call(Span),
    Arg(Span),
    Ret(Span),
    Choice(Span),
    ArrayElem(Span),
    DictKey(Span),
    DictVal(Span),
    TuplePart(Span),
    FieldInit(Span),
    RecordUpdate(Span),
    StructUpdate(Span),
    VarInit(Span),
    Assign(Span),
    Return(Span),
    WrittenMark(Span),
    ClosedOwner(Span),
    Handle(Span),
    HandlerPart(HandlerPart, Span),
    Resume(Span),
    Summary(SummaryOrigin, Span),
}

#[derive(Debug)]
struct BudgetInner {
    used: Cell<u64>,
    limit: u64,
}

/// Shared budget for one run of the termination pass.
///
/// 1. **Charged (1 unit each):**
///    - allocating a graph node other than each graph's two sentinel slots
///      `FINISHES` and `MAY_LOOP` ([`Graph::fresh`]),
///    - requesting an edge ([`Graph::edge`], including [`Graph::seed`]) and
///      scanning existing neighbors in `out`/`into` while checking for
///      duplicates,
///    - looking along an edge during a graph walk: each neighbor scanned in
///      [`Search::run`], each search notified in `Searches::announce`, and
///      each out-edge scanned from a queued node in [`LoopReach::catch_up`],
///    - taking a goal from any of the three goal queues (`meet_goals`,
///      `search_marked_impls`, `goal_proved_in_scope`).
///
///    Loops that read each edge of a graph once since the last read
///    ([`Graph::edges_since`] and the initial edge scan of
///    [`LoopReach::catch_up`]) are not charged again. Type trees are already
///    built and capped by inference, and the per-search goal limits stay
///    intact.
/// 2. **Limit:** [`super::UNITS_PER_TYPE_NODE`] times the number of type nodes
///    recorded by inference across all loaded modules, the library included
///    ([`super::typed_type_nodes`]), each type counted as a tree after
///    substitution without building copies.
/// 3. **Spent means one answer:** as soon as a charge would pass the limit,
///    no further allocation or walk occurs, every caller checks the limit and
///    returns at once without reading a cut-short search as unreachable, and
///    `termination::check` returns only one `Unsupported` (`too_large`, line 1
///    of the entry file) with no objection and no other report.
/// 4. **Canonical order and report:** externs, SCCs, group members, invariant
///    types, impls, impl methods, traits, trait default bodies, and unseen-impl
///    search queues are walked in a canonical order independent of source order
///    (by module, name, and canonical type structure), so units and stops do
///    not depend on definition order. When multiple independent definitions
///    have no answer, the canonically first one is reported.
/// 5. **No honest program stops:** `UNITS_PER_TYPE_NODE` is the smallest power
///    of two keeping every measured honest program at or under one eighth of
///    its limit.
#[derive(Clone, Debug)]
pub struct Budget(Rc<BudgetInner>);

impl Budget {
    pub fn new(limit: u64) -> Self { Self(Rc::new(BudgetInner { used: Cell::new(0), limit })) }
    pub fn unbounded() -> Self { Self::new(u64::MAX) }
    pub fn used(&self) -> u64 { self.0.used.get() }
    pub fn limit(&self) -> u64 { self.0.limit }
    #[inline]
    pub fn over_limit(&self) -> bool { self.0.used.get() > self.0.limit }

    #[inline]
    pub(crate) fn step(&self) -> bool {
        let used = self.0.used.get();
        if used < self.0.limit {
            self.0.used.set(used + 1);
            true
        } else {
            if used == self.0.limit {
                self.0.used.set(used.saturating_add(1));
            }
            false
        }
    }

    #[inline]
    pub(crate) fn set_used(&self, used: u64) {
        self.0.used.set(used);
    }
}

/// Directed constraint graph for one SCC (and its local functions/closures).
///
/// Edges are only ever added. They are numbered in the order they were added,
/// so "the first `n` edges" names an earlier state of the graph.
#[derive(Debug)]
pub struct Graph {
    /// Every edge, in the order it was added.
    edges: Vec<(QId, QId, EdgeWhy)>,
    /// Targets of the edges leaving each node.
    out: Vec<Vec<QId>>,
    /// Sources and numbers of the edges entering each node, in ascending order
    /// of their numbers.
    into: Vec<Vec<(QId, usize)>>,
    /// Shared allocation budget for the pass run.
    budget: Budget,
}

impl Default for Graph {
    fn default() -> Self {
        Self::new()
    }
}

impl Graph {
    pub fn new() -> Self { Self::with_budget(Budget::unbounded()) }

    pub fn with_budget(budget: Budget) -> Self {
        // Reserve node 0 (FINISHES) and node 1 (MAY_LOOP).
        Self { edges: Vec::new(), out: vec![Vec::new(); 2], into: vec![Vec::new(); 2], budget }
    }

    pub fn budget(&self) -> &Budget { &self.budget }
    #[inline]
    pub fn over_limit(&self) -> bool { self.budget.over_limit() }

    /// Number of allocated nodes (used as a watermark to identify captured
    /// outer nodes when summarizing local functions and closures).
    pub fn len(&self) -> u32 {
        self.out.len() as u32
    }

    pub fn is_empty(&self) -> bool {
        self.out.is_empty()
    }

    pub fn fresh(&mut self) -> QId {
        if !self.budget.step() { return QId::FINISHES; }
        let id = QId(self.out.len() as u32);
        self.out.push(Vec::new());
        self.into.push(Vec::new());
        id
    }

    pub fn edge(&mut self, from: QId, to: QId, why: EdgeWhy) -> bool {
        if !self.budget.step() { return false; }
        if from == QId::FINISHES || to == QId::FINISHES || from == to {
            return false;
        }
        // Look for the edge at whichever end has fewer: one node can have an
        // edge to or from nearly every other. Charge each existing neighbor
        // checked so dense graphs cannot scan adjacency lists uncharged.
        let out = &mut self.out[from.index()];
        let into = &mut self.into[to.index()];
        let used = self.budget.used();
        let limit = self.budget.limit();
        let rem = limit.saturating_sub(used);
        let known = if out.len() <= into.len() {
            let check_len = out.len().min(rem as usize);
            if let Some(pos) = out[..check_len].iter().position(|&dst| dst == to) {
                self.budget.set_used(used + pos as u64 + 1);
                true
            } else if (out.len() as u64) > rem {
                self.budget.set_used(limit.saturating_add(1));
                return false;
            } else {
                self.budget.set_used(used + out.len() as u64);
                false
            }
        } else {
            let check_len = into.len().min(rem as usize);
            if let Some(pos) = into[..check_len].iter().position(|&(src, _)| src == from) {
                self.budget.set_used(used + pos as u64 + 1);
                true
            } else if (into.len() as u64) > rem {
                self.budget.set_used(limit.saturating_add(1));
                return false;
            } else {
                self.budget.set_used(used + into.len() as u64);
                false
            }
        };
        if known {
            return false;
        }
        out.push(to);
        into.push((from, self.edges.len()));
        self.edges.push((from, to, why));
        true
    }

    pub fn seed(&mut self, to: QId, info: SeedInfo) -> bool {
        self.edge(QId::MAY_LOOP, to, EdgeWhy::Seed(info))
    }

    /// Number of edges added so far.
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// End points of the edges added after the first `n`. Callers advance `n`
    /// after reading so each edge is visited once; no extra walk charge is
    /// taken here.
    pub fn edges_since(&self, n: usize) -> impl Iterator<Item = (QId, QId)> + '_ {
        self.edges[n..].iter().map(|&(from, to, _)| (from, to))
    }
}

/// How `MAY_LOOP` reaches a node: over a path with the fewest edges and, among
/// those, one whose first edge was added earliest.
#[derive(Clone, Copy)]
struct Arrival {
    steps: u32,
    /// Number of the path's first edge.
    first_edge: usize,
    /// The seed on the path's first edge.
    seed: Option<SeedInfo>,
}

impl Arrival {
    fn rank(&self) -> (u32, usize) {
        (self.steps, self.first_edge)
    }
}

/// Reachability from `MAY_LOOP` over the first [`Self::edges_read`] edges of a
/// graph, with the seed that each reached node is blamed on.
#[derive(Default)]
pub struct LoopReach {
    edges_read: usize,
    arrivals: Vec<Option<Arrival>>,
}

impl LoopReach {
    /// Reachability over all edges of `g`.
    pub fn of(g: &Graph) -> Self {
        let mut reach = Self::default();
        reach.catch_up(g);
        reach
    }

    /// Read the edges added to `g` since the last call. Returns the nodes that
    /// had no seed before and were reached now (a node may be listed twice).
    pub fn catch_up(&mut self, g: &Graph) -> Vec<QId> {
        if g.over_limit() { return Vec::new(); }
        self.arrivals.resize(g.out.len(), None);
        let mut newly = Vec::new();
        // Nodes whose arrival improved, best first. The entry of a node that
        // improved again before its turn is out of date and skipped.
        let mut queue = BinaryHeap::new();
        // Each edge of `g` is read once here as `self.edges_read` advances,
        // so this scan needs no charge.
        for (n, &(from, to, why)) in g.edges.iter().enumerate().skip(self.edges_read) {
            let arrival = if from == QId::MAY_LOOP {
                let seed = match why {
                    EdgeWhy::Seed(info) => Some(info),
                    _ => None,
                };
                Some(Arrival { steps: 1, first_edge: n, seed })
            } else {
                self.arrivals[from.index()].map(|a| Arrival { steps: a.steps + 1, ..a })
            };
            if let Some(a) = arrival {
                self.improve(to, a, &mut newly, &mut queue);
            }
        }
        while let Some(Reverse((rank, u))) = queue.pop() {
            let Some(a) = self.arrivals[u.index()].filter(|a| a.rank() == rank) else {
                continue;
            };
            for &v in &g.out[u.index()] {
                if !g.budget.step() {
                    return Vec::new();
                }
                self.improve(v, Arrival { steps: a.steps + 1, ..a }, &mut newly, &mut queue);
            }
        }
        self.edges_read = g.edges.len();
        newly
    }

    /// Record `new` as the arrival at `q` if it is better than the known one.
    fn improve(
        &mut self,
        q: QId,
        new: Arrival,
        newly: &mut Vec<QId>,
        queue: &mut BinaryHeap<Reverse<((u32, usize), QId)>>,
    ) {
        if q == QId::MAY_LOOP {
            return;
        }
        let known = &mut self.arrivals[q.index()];
        if known.is_some_and(|k| k.rank() <= new.rank()) {
            return;
        }
        if known.and_then(|k| k.seed).is_none() {
            newly.push(q);
        }
        *known = Some(new);
        queue.push(Reverse((new.rank(), q)));
    }

    /// Number of edges this reachability was computed over.
    pub fn edges_read(&self) -> usize {
        self.edges_read
    }

    /// The seed that `target` is blamed on, if one reaches it.
    pub fn first_seed_to(&self, target: QId) -> Option<SeedInfo> {
        self.arrivals.get(target.index()).copied().flatten()?.seed
    }
}

/// A search over the edges from one node that can be continued when the graph
/// has grown. However often it is continued, it follows each node once.
#[derive(Debug)]
pub struct Search {
    /// Nodes to reach in the next run: at first the start, later the other ends
    /// of edges added at nodes that the search has followed.
    ahead: Vec<QId>,
    /// The nodes reached so far, while they are few.
    few: Vec<QId>,
    /// The nodes reached so far, one bit each, once they are many.
    many: Vec<u64>,
}

/// What one run of a [`Search`] reached that no earlier run had.
#[derive(Default)]
pub struct Reached {
    /// Nodes whose edges the search follows, with its start in the first run.
    pub followed: Vec<QId>,
    /// Nodes the search stopped at.
    pub stopped: Vec<QId>,
}

impl Search {
    /// How many nodes are kept without a bit for each.
    const FEW: usize = 24;

    pub fn new(start: QId) -> Self {
        Self { ahead: vec![start], few: Vec::new(), many: Vec::new() }
    }

    fn has_reached(&self, q: QId) -> bool {
        if self.many.is_empty() {
            return self.few.contains(&q);
        }
        self.many.get(q.index() / 64).is_some_and(|bits| bits >> (q.0 % 64) & 1 == 1)
    }

    /// Mark `q` as reached. Returns whether it was not before.
    fn mark_reached(&mut self, q: QId) -> bool {
        if !self.many.is_empty() {
            return self.set_bit(q);
        }
        if self.few.contains(&q) {
            return false;
        }
        self.few.push(q);
        if self.few.len() > Self::FEW {
            for q in std::mem::take(&mut self.few) {
                self.set_bit(q);
            }
        }
        true
    }

    fn set_bit(&mut self, q: QId) -> bool {
        let (word, bit) = (q.index() / 64, 1 << (q.0 % 64));
        if word >= self.many.len() {
            self.many.resize(word + 1, 0);
        }
        let new = self.many[word] & bit == 0;
        self.many[word] |= bit;
        new
    }

    /// Tell the search that an edge was added between a node it has followed
    /// and `q`. Returns whether that takes the search further.
    pub fn extend_to(&mut self, q: QId) -> bool {
        let further = !self.has_reached(q);
        if further {
            self.ahead.push(q);
        }
        further
    }

    /// Continue forward over all edges of `g`, stopping at each node for which
    /// `stop` returns `true`. `new` is set to what the search reached by this.
    /// Callers must check `g.over_limit()` before reading `new`.
    pub fn run_forward(&mut self, g: &Graph, stop: impl Fn(QId) -> bool, new: &mut Reached) {
        self.run(g.budget(), |u| g.out[u.index()].iter().copied(), stop, new);
    }

    /// Continue backward over the first `edge_count` edges of `g`, stopping at
    /// each node for which `stop` returns `true`. `new` is set to what the
    /// search reached by this. Callers must check `g.over_limit()` before
    /// reading `new`.
    pub fn run_backward(
        &mut self,
        g: &Graph,
        edge_count: usize,
        stop: impl Fn(QId) -> bool,
        new: &mut Reached,
    ) {
        let sources = |u: QId| {
            let into = g.into[u.index()].iter();
            into.take_while(move |&&(_, n)| n < edge_count).map(|&(src, _)| src)
        };
        self.run(g.budget(), sources, stop, new);
    }

    fn run<I: Iterator<Item = QId>>(
        &mut self,
        budget: &Budget,
        neighbors: impl Fn(QId) -> I,
        stop: impl Fn(QId) -> bool,
        new: &mut Reached,
    ) {
        new.followed.clear();
        new.stopped.clear();
        let mut used = budget.used();
        let limit = budget.limit();
        if used > limit {
            return;
        }
        for q in std::mem::take(&mut self.ahead) {
            self.reach(q, &stop, new);
        }
        let mut done = 0;
        while let Some(&u) = new.followed.get(done) {
            done += 1;
            for v in neighbors(u) {
                if used < limit {
                    used += 1;
                } else {
                    budget.set_used(limit.saturating_add(1));
                    return;
                }
                self.reach(v, &stop, new);
            }
        }
        budget.set_used(used);
    }

    fn reach(&mut self, q: QId, stop: impl Fn(QId) -> bool, new: &mut Reached) {
        if !self.mark_reached(q) {
            return;
        }
        if stop(q) {
            new.stopped.push(q);
        } else {
            new.followed.push(q);
        }
    }
}
