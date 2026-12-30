//! Directed qualifier constraint graph (`Finishes <= MayLoop`) and the searches
//! over it.

use std::cell::{Cell, RefCell};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet};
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
    limit_requested: u64,
    limit_peak: u64,
    requested: Cell<u64>,
    peak: Cell<u64>,
    byte_spent: Cell<bool>,
    count: RefCell<Option<crate::alloc_meter::Count>>,
}

/// Shared budget for one run of the termination pass.
///
/// The pass is spent, with the one answer `too_large` at line 1 of the entry
/// file (no objection and no other report), when any of three counts passes its
/// limit:
///
/// 1. **Units** (`super::UNITS_PER_TYPE_NODE * T`), 1 unit each for:
///    - allocating a graph node other than each graph's two sentinel slots
///      `FINISHES` and `MAY_LOOP` ([`Graph::fresh`]),
///    - requesting an edge ([`Graph::edge`], including [`Graph::seed`]),
///    - looking along an edge during a graph walk: each neighbor scanned in
///      [`Search::run`], each search notified in `Searches::announce`, each
///      edge scanned from a reached node in [`RoundReach::catch_up`], and each
///      out-edge scanned from a settled node in [`LoopReach`],
///    - taking a goal from any of the three goal queues (`meet_goals`,
///      `search_marked_impls`, `goal_proved_in_scope`), visiting a node in
///      `walk_derived_payload`, instantiating a goal, expanding supertraits
///      (`with_supers`), scanning duplicate clause entries or enclosing bound
///      frames, matching `_` effect-row patterns, and walking enclosing
///      handlers per loop site.
///
///    Loops that read each edge of a graph once since the last read
///    ([`Graph::edges_since`] and the initial edge scan of
///    [`RoundReach::catch_up`] and [`LoopReach::of_with_links`]) are not
///    charged again.
/// 2. **Bytes requested** (`super::BYTES_REQUESTED_PER_TYPE_NODE * T`): every
///    `alloc`, `alloc_zeroed`, and `realloc` (new size) on the pass's thread
///    while the pass runs adds the size asked for. It never goes down.
/// 3. **Peak live bytes** (`super::BYTES_LIVE_PER_TYPE_NODE * T`): highest
///    net live bytes above the level at which the pass began (`alloc` adds,
///    `dealloc` subtracts, `realloc` adds the difference).
///
/// `T` is [`super::typed_type_nodes`]: the number of type nodes recorded by
/// inference across all loaded modules (the library included), counted as a
/// tree after substitution without building copies. Because bytes requested and
/// the peak never go down, whether a run is spent does not depend on where the
/// pass reads its limit, only how soon it stops: the last read, at the end of
/// `termination::check`, sees the whole run.
///
/// Units are canonical: independent of definition order (walked in canonical
/// order by module, name, and canonical type structure) and build. The two byte
/// counts are those of this build of the compiler on this target: the same
/// binary on the same file always gives the same counts, while definition order
/// can move both byte counts slightly (for example, local callables solved in a
/// different round order can change temporary container growth and peak live
/// memory). At today's constants (`8` units, `4096` requested bytes, and `512`
/// live bytes per type node), ordinary programs stay under a fifth of the unit
/// limit and well below each byte limit, so only a synthetic program can
/// approach one.
#[derive(Clone, Debug)]
pub struct Budget(Rc<BudgetInner>);

/// RAII guard that finishes the [`Budget`]'s active byte count on every return
/// path, snapshotting `requested` and `peak` before dropping the allocator
/// [`Count`](crate::alloc_meter::Count).
pub(crate) struct BudgetCountGuard<'a>(&'a Budget);

impl Drop for BudgetCountGuard<'_> {
    fn drop(&mut self) {
        self.0.finish_count();
    }
}

impl Budget {
    pub fn new(limit: u64) -> Self {
        Self::with_byte_limits(limit, u64::MAX, u64::MAX)
    }

    pub fn with_byte_limits(limit: u64, limit_requested: u64, limit_peak: u64) -> Self {
        Self(Rc::new(BudgetInner {
            used: Cell::new(0),
            limit,
            limit_requested,
            limit_peak,
            requested: Cell::new(0),
            peak: Cell::new(0),
            byte_spent: Cell::new(false),
            count: RefCell::new(None),
        }))
    }

    pub fn unbounded() -> Self {
        Self::new(u64::MAX)
    }

    pub(crate) fn begin_count(&self) -> BudgetCountGuard<'_> {
        *self.0.count.borrow_mut() = Some(crate::alloc_meter::Count::begin());
        BudgetCountGuard(self)
    }

    fn finish_count(&self) {
        if let Some(c) = self.0.count.borrow_mut().take() {
            self.0.requested.set(c.requested());
            self.0.peak.set(c.peak());
            drop(c);
        }
    }

    pub fn used(&self) -> u64 { self.0.used.get() }
    pub fn limit(&self) -> u64 { self.0.limit }
    pub fn limit_requested(&self) -> u64 { self.0.limit_requested }
    pub fn limit_peak(&self) -> u64 { self.0.limit_peak }

    #[inline]
    pub fn requested(&self) -> u64 {
        match self.0.count.borrow().as_ref() {
            Some(c) => c.requested(),
            None => self.0.requested.get(),
        }
    }

    #[inline]
    pub fn peak(&self) -> u64 {
        match self.0.count.borrow().as_ref() {
            Some(c) => c.peak(),
            None => self.0.peak.get(),
        }
    }

    #[inline]
    pub fn has_byte_limits(&self) -> bool {
        self.0.limit_requested != u64::MAX || self.0.limit_peak != u64::MAX
    }

    /// Pre-check whether allocating `bytes` additional bytes would pass either
    /// byte limit. If so, mark the budget spent without charging any units and
    /// return `false`.
    pub fn reserve_bytes(&self, bytes: u64) -> bool {
        if self.over_limit() {
            return false;
        }
        if !self.has_byte_limits() {
            return true;
        }
        let (req, live) = match self.0.count.borrow().as_ref() {
            Some(c) => (c.requested(), c.live()),
            None => (self.0.requested.get(), self.0.peak.get()),
        };
        if req.saturating_add(bytes) > self.0.limit_requested
            || live.saturating_add(bytes) > self.0.limit_peak
        {
            self.0.byte_spent.set(true);
            return false;
        }
        true
    }

    #[inline]
    fn bytes_over_limit(&self) -> bool {
        if self.0.byte_spent.get() {
            return true;
        }
        if self.0.limit_requested == u64::MAX && self.0.limit_peak == u64::MAX {
            return false;
        }
        self.requested() > self.0.limit_requested || self.peak() > self.0.limit_peak
    }

    #[inline]
    pub fn over_limit(&self) -> bool {
        self.0.used.get() > self.0.limit || self.bytes_over_limit()
    }

    #[inline]
    pub(crate) fn step(&self) -> bool {
        if self.bytes_over_limit() {
            return false;
        }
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
    /// Deduplication set for `(from, to)` pairs; never iterated.
    edge_set: HashSet<(QId, QId)>,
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
        Self {
            edges: Vec::new(),
            out: vec![Vec::new(); 2],
            into: vec![Vec::new(); 2],
            edge_set: HashSet::new(),
            budget,
        }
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
        if !self.edge_set.insert((from, to)) {
            return false;
        }
        self.out[from.index()].push(to);
        self.into[to.index()].push((from, self.edges.len()));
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

/// Incremental reachability from `MAY_LOOP` used during `close_group` rounds.
///
/// Tracks only whether each node is reached (never a seed or step count). Every
/// non-`MAY_LOOP` edge leaving a reached node in the finished graph is scanned
/// and charged once across all rounds, regardless of when the edge was added.
#[derive(Default)]
pub struct RoundReach {
    edges_read: usize,
    reached: Vec<bool>,
}

impl RoundReach {
    /// Advance reachability over edges added to `g` since the last call.
    /// Returns nodes newly reached from `MAY_LOOP`.
    pub fn catch_up(&mut self, g: &Graph) -> Vec<QId> {
        if g.over_limit() {
            return Vec::new();
        }
        self.reached.resize(g.out.len(), false);
        let mut pending = Vec::new();
        for &(from, to, _) in &g.edges[self.edges_read..] {
            if from == QId::MAY_LOOP {
                pending.push(to);
            } else if self.reached[from.index()] {
                if !g.budget.step() {
                    return Vec::new();
                }
                pending.push(to);
            }
        }
        let mut newly = Vec::new();
        let mut queue = Vec::new();
        for to in pending {
            if to != QId::MAY_LOOP && !self.reached[to.index()] {
                self.reached[to.index()] = true;
                queue.push(to);
                newly.push(to);
            }
        }
        while let Some(u) = queue.pop() {
            for &v in &g.out[u.index()] {
                if !g.budget.step() {
                    return Vec::new();
                }
                if v != QId::MAY_LOOP && !self.reached[v.index()] {
                    self.reached[v.index()] = true;
                    queue.push(v);
                    newly.push(v);
                }
            }
        }
        self.edges_read = g.edges.len();
        newly
    }

    /// Number of edges this reachability was computed over.
    pub fn edges_read(&self) -> usize {
        self.edges_read
    }

    /// Whether `target` is reached from `MAY_LOOP`.
    pub fn is_reached(&self, target: QId) -> bool {
        self.reached.get(target.index()).copied().unwrap_or(false)
    }
}

/// Tie-break key among equally near loops: source file, start byte offset
/// (line then column within a file), end offset, and seed kind.
type ArrivalRank = (u32, u8, u32, usize, usize, u8);

/// How `MAY_LOOP` reaches a node: over a path with the fewest edges and, among
/// those, the seed written earliest in source order.
#[derive(Clone, Copy)]
struct Arrival {
    steps: u32,
    /// The seed on the path's first edge.
    seed: Option<SeedInfo>,
}

impl Arrival {
    fn rank(&self) -> ArrivalRank {
        match self.seed {
            Some(s) => (self.steps, 0, s.source.0, s.span.start, s.span.end, s.kind as u8),
            None => (self.steps, 1, u32::MAX, usize::MAX, usize::MAX, u8::MAX),
        }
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
    /// Reachability over all edges of a finished graph `g`.
    pub fn of(g: &Graph) -> Self {
        Self::of_with_links(g, &[])
    }

    /// One best-first pass over the finished graph `g` together with
    /// `(callee_output_slot, copy_slot)` seed links collected during
    /// `close_group`. Each settled node's out-edges and links are scanned and
    /// charged once.
    pub fn of_with_links(g: &Graph, extra_links: &[(QId, QId)]) -> Self {
        let mut reach = Self::default();
        if g.over_limit() {
            return reach;
        }
        let n_nodes = g.out.len();
        reach.arrivals.resize(n_nodes, None);
        let mut extra_out: Vec<Vec<QId>> = if extra_links.is_empty() {
            Vec::new()
        } else {
            let mut adj = vec![Vec::new(); n_nodes];
            for &(from, to) in extra_links {
                if from.index() < n_nodes {
                    adj[from.index()].push(to);
                }
            }
            adj
        };
        let mut queue = BinaryHeap::new();
        for &(from, to, why) in &g.edges {
            if from == QId::MAY_LOOP {
                if let EdgeWhy::Seed(info) = why {
                    reach.improve(to, Arrival { steps: 1, seed: Some(info) }, &mut queue);
                }
            }
        }
        let mut settled = vec![false; n_nodes];
        while let Some(Reverse((rank, u))) = queue.pop() {
            if settled[u.index()] {
                continue;
            }
            let Some(a) = reach.arrivals[u.index()].filter(|a| a.rank() == rank) else {
                continue;
            };
            settled[u.index()] = true;
            for &v in &g.out[u.index()] {
                if !g.budget.step() {
                    return reach;
                }
                reach.improve(v, Arrival { steps: a.steps + 1, ..a }, &mut queue);
            }
            if !extra_out.is_empty() {
                for &v in &extra_out[u.index()] {
                    if !g.budget.step() {
                        return reach;
                    }
                    reach.improve(v, Arrival { steps: a.steps + 1, ..a }, &mut queue);
                }
                extra_out[u.index()].clear();
            }
        }
        reach.edges_read = g.edges.len();
        reach
    }

    /// Record `new` as the arrival at `q` if it is better than the known one.
    fn improve(
        &mut self,
        q: QId,
        new: Arrival,
        queue: &mut BinaryHeap<Reverse<(ArrivalRank, QId)>>,
    ) {
        if q == QId::MAY_LOOP {
            return;
        }
        let known = &mut self.arrivals[q.index()];
        if known.is_some_and(|k| k.rank() <= new.rank()) {
            return;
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
