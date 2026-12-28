//! Directed qualifier constraint graph (`Finishes <= MayLoop`) and shortest-path
//! reachability with remembered parent steps for diagnostics.

use std::collections::VecDeque;

use crate::ast::NodeId;
use crate::ids::DefId;
use crate::infer::LoopKind;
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
    Recursion,
    NegativeType,
    SelfRefEffect,
    OneShotClosure,
    WrittenFn,
    WrittenDiverge,
    PubFn,
    LocalFn,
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
            SeedKind::Recursion => "recursion",
            SeedKind::NegativeType => "negative_type",
            SeedKind::SelfRefEffect => "self_ref_effect",
            SeedKind::OneShotClosure => "oneshot_closure",
            SeedKind::WrittenFn => "written_fn",
            SeedKind::WrittenDiverge => "written_diverge",
            SeedKind::PubFn => "pub_fn",
            SeedKind::LocalFn => "local_fn",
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
    Summary(SummaryOrigin, Span),
}

/// Directed constraint graph for one SCC (and its local functions/closures).
#[derive(Debug)]
pub struct Graph {
    edges: Vec<Vec<(QId, EdgeWhy)>>,
}

impl Default for Graph {
    fn default() -> Self {
        Self::new()
    }
}

impl Graph {
    pub fn new() -> Self {
        // Reserve node 0 (FINISHES) and node 1 (MAY_LOOP).
        Self { edges: vec![Vec::new(), Vec::new()] }
    }

    /// Number of allocated nodes (used as a watermark to identify captured
    /// outer nodes when summarizing local functions and closures).
    pub fn len(&self) -> u32 {
        self.edges.len() as u32
    }

    pub fn is_empty(&self) -> bool {
        self.edges.is_empty()
    }

    pub fn fresh(&mut self) -> QId {
        let id = QId(self.edges.len() as u32);
        self.edges.push(Vec::new());
        id
    }

    pub fn edge(&mut self, from: QId, to: QId, why: EdgeWhy) -> bool {
        if from == QId::FINISHES || to == QId::FINISHES || from == to {
            return false;
        }
        let adj = &mut self.edges[from.index()];
        if adj.iter().any(|(dst, _)| *dst == to) {
            return false;
        }
        adj.push((to, why));
        true
    }

    pub fn seed(&mut self, to: QId, info: SeedInfo) -> bool {
        self.edge(QId::MAY_LOOP, to, EdgeWhy::Seed(info))
    }

    /// Breadth-first search forward from `start`, remembering one parent step
    /// per visited node so shortest paths can be reconstructed.
    pub fn bfs_from(&self, start: QId) -> BfsTree {
        let n = self.edges.len();
        let mut visited = vec![false; n];
        let mut parent: Vec<Option<(QId, EdgeWhy)>> = vec![None; n];
        let mut q = VecDeque::new();
        visited[start.index()] = true;
        q.push_back(start);
        while let Some(u) = q.pop_front() {
            for &(v, why) in &self.edges[u.index()] {
                if !visited[v.index()] {
                    visited[v.index()] = true;
                    parent[v.index()] = Some((u, why));
                    q.push_back(v);
                }
            }
        }
        BfsTree { start, visited, parent }
    }

    /// Build reverse adjacency lists for nodes `0..self.len()`, used to find
    /// captured outer nodes that flow into a local summary's interface.
    pub fn reverse_adj(&self) -> Vec<Vec<QId>> {
        let mut rev = vec![Vec::new(); self.edges.len()];
        for (u, adj) in self.edges.iter().enumerate() {
            for &(v, _) in adj {
                rev[v.index()].push(QId(u as u32));
            }
        }
        rev
    }
}

/// Reusable stamped BFS workspace avoiding per-query allocations during
/// summary solving.
pub struct StampBfs {
    stamp: Vec<u32>,
    gen: u32,
    queue: VecDeque<QId>,
    stopped: Vec<QId>,
}

impl StampBfs {
    pub fn new(node_count: usize) -> Self {
        Self {
            stamp: vec![0; node_count],
            gen: 0,
            queue: VecDeque::new(),
            stopped: Vec::new(),
        }
    }

    fn reset(&mut self, node_count: usize) {
        if self.stamp.len() < node_count {
            self.stamp.resize(node_count, 0);
        }
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            self.stamp.fill(0);
            self.gen = 1;
        }
        self.queue.clear();
        self.stopped.clear();
    }

    fn drain<N, I, S>(&mut self, mut neighbors: N, mut stop: S)
    where
        N: FnMut(QId) -> I,
        I: IntoIterator<Item = QId>,
        S: FnMut(QId) -> bool,
    {
        let mark = self.gen;
        while let Some(u) = self.queue.pop_front() {
            for v in neighbors(u) {
                if self.stamp[v.index()] != mark {
                    self.stamp[v.index()] = mark;
                    if stop(v) {
                        self.stopped.push(v);
                    } else {
                        self.queue.push_back(v);
                    }
                }
            }
        }
    }

    fn run_with<N, I, S>(&mut self, node_count: usize, start: QId, neighbors: N, stop: S)
    where
        N: FnMut(QId) -> I,
        I: IntoIterator<Item = QId>,
        S: FnMut(QId) -> bool,
    {
        self.reset(node_count);
        self.stamp[start.index()] = self.gen;
        self.queue.push_back(start);
        self.drain(neighbors, stop);
    }

    /// Run a forward BFS from `start`, stopping at (and recording in
    /// [`Self::stopped`]) any newly reached node for which `stop` returns `true`.
    pub fn run_forward(&mut self, g: &Graph, start: QId, stop: impl FnMut(QId) -> bool) {
        self.run_with(g.edges.len(), start, |u| g.edges[u.index()].iter().map(|&(v, _)| v), stop);
    }

    /// Resume the last forward BFS from its [`Self::stopped`] nodes without
    /// stopping, extending [`Self::reached`] to full forward reachability while
    /// leaving [`Self::stopped`] unchanged.
    pub fn continue_forward(&mut self, g: &Graph) {
        if self.stopped.is_empty() {
            return;
        }
        self.queue.extend(self.stopped.iter().copied());
        self.drain(|u| g.edges[u.index()].iter().map(|&(v, _)| v), |_| false);
    }

    /// Run a reverse BFS from `target` over `rev`, stopping at (and recording in
    /// [`Self::stopped`]) any newly reached node for which `stop` returns `true`.
    pub fn run_reverse(&mut self, rev: &[Vec<QId>], target: QId, stop: impl FnMut(QId) -> bool) {
        self.run_with(rev.len(), target, |u| rev[u.index()].iter().copied(), stop);
    }

    pub fn reached(&self, q: QId) -> bool {
        self.stamp.get(q.index()).copied() == Some(self.gen)
    }

    /// Nodes reached during the last search where the `stop` predicate returned `true`.
    pub fn stopped(&self) -> &[QId] {
        &self.stopped
    }
}

/// Shortest-path tree rooted at `start`.
pub struct BfsTree {
    start: QId,
    visited: Vec<bool>,
    parent: Vec<Option<(QId, EdgeWhy)>>,
}

impl BfsTree {
    pub fn reaches(&self, target: QId) -> bool {
        self.visited.get(target.index()).copied().unwrap_or(false)
    }

    /// Walk back from `target` to `start` and return the `SeedInfo` on the
    /// first edge leaving `QId::MAY_LOOP`, if any.
    pub fn first_seed_to(&self, target: QId) -> Option<SeedInfo> {
        if !self.reaches(target) {
            return None;
        }
        let mut cur = target;
        while cur != self.start {
            let (prev, why) = self.parent[cur.index()]?;
            if prev == self.start {
                if let EdgeWhy::Seed(info) = why {
                    return Some(info);
                }
                return None;
            }
            cur = prev;
        }
        None
    }
}
