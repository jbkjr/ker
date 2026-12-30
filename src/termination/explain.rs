//! Shortest-way search over finished termination graphs.
//!
//! After every group has been solved and judged, [`Explainer`] finds for each
//! judged objection the shortest expanded way from the exact [`SeedInfo`] named
//! by the judge to the objection's judged target, breaking equal-length ties
//! from the last step backwards using only program locations and step words.

use std::cell::OnceCell;
use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};
use std::rc::Rc;

use crate::resolve::{Resolved, ValueRef};
use crate::span::{SourceId, SourceMap, Span};

use super::graph::{Budget, Callee, EdgeWhy, End, QId, SeedInfo};
use super::judge::Step;
use super::solve::Solved;
use super::walk::CallableId;
use super::DetHashMap;

/// Word for a step. Exhaustive so every new [`EdgeWhy`] variant must be named.
pub fn edge_word(why: EdgeWhy, entering: bool) -> &'static str {
    match why {
        EdgeWhy::Seed(info) => info.kind.as_str(),
        EdgeWhy::Call(_) => "runs",
        EdgeWhy::Arg(_) => "handed over",
        EdgeWhy::Ret(_) => "given back",
        EdgeWhy::Choice(_) => "one of the choices",
        EdgeWhy::ArrayElem(_) => "put in an array",
        EdgeWhy::DictKey(_) => "a key",
        EdgeWhy::DictVal(_) => "put in a dictionary",
        EdgeWhy::FieldInit(_) => "put in a field",
        EdgeWhy::RecordUpdate(_) | EdgeWhy::StructUpdate(_) => "part of an update",
        EdgeWhy::VarInit(_) => "first value of a var",
        EdgeWhy::Assign(_) => "assigned",
        EdgeWhy::Return(_) => "returned",
        EdgeWhy::WrittenMark(_) => "must finish by its written type",
        EdgeWhy::Annotation(_) => "held to a written type",
        EdgeWhy::ClosedOwner(_) => "must finish",
        EdgeWhy::Handle(_) => "run by a handle",
        EdgeWhy::HandlerPart(_, _) => "in a part of a handle",
        EdgeWhy::Resume(_) => "resumed",
        EdgeWhy::Effect(_) => "through an effect",
        EdgeWhy::Summary(_, _) | EdgeWhy::Through { .. } => if entering { "into" } else { "out of" },
    }
}

/// One judged objection waiting for its shortest way from `seed` to `target`.
pub struct PendingWay {
    pub obj_index: usize,
    pub target: QId,
    pub seed: SeedInfo,
    pub solved: Rc<Solved>,
}

/// `(edge_idx, inner)` where `inner` is `Some((inner_search, inner_end))` for a `Through` edge.
type Via = (usize, Option<(usize, QId)>);
/// `(outer_search, outer_from, outer_edge, outer_to, extra_steps)`.
type Waiter = (usize, QId, usize, QId, u32);
type QueueItem = Reverse<(u32, usize, QId, Option<Via>)>;
/// `(source, start, end, prefix_max_end, qualified)` for one resolved definition.
type DefSpan<'a> = (SourceId, usize, usize, usize, &'a str);

struct OpenedGraph {
    solved: Rc<Solved>,
    out: Vec<Vec<usize>>,
}

struct Start {
    graph: usize,
    from: QId,
    done: DetHashMap<QId, (u32, Option<Via>)>,
    settled_sinks: Vec<QId>,
    waiting_node: DetHashMap<QId, Vec<Waiter>>,
    waiting_sink: Vec<(CallableId, Waiter)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Frame {
    Walk(usize, QId),
    Into(usize, usize, usize),
}

/// Iterative backwards walker over expanded steps, shared by tie-breaking and materialization.
struct RevCursor {
    pending: Option<(usize, Via)>,
    stack: Vec<Frame>,
}

impl RevCursor {
    fn from_via(s: usize, via: Via) -> Self {
        Self { pending: Some((s, via)), stack: Vec::new() }
    }

    /// Expand one settled edge backwards: a `Through` edge emits `"out of"` at
    /// the use site, walks the inner search, and queues `"into"` unless `from`
    /// is `End::Loop`; a plain edge emits its own step.
    fn expand(&mut self, ex: &Explainer<'_>, s: usize, (edge, inner): Via) -> Step {
        let g = ex.starts[s].graph;
        let graph = &ex.graphs[g].solved.graph;
        let e = graph.edge_at(edge);
        if e.from != ex.starts[s].from {
            self.stack.push(Frame::Walk(s, e.from));
        }
        match (e.why, inner) {
            (EdgeWhy::Through { site, from, .. }, Some((inner_s, inner_end))) => {
                if !matches!(from, End::Loop) {
                    self.stack.push(Frame::Into(g, edge, inner_s));
                }
                if inner_end != ex.starts[inner_s].from {
                    self.stack.push(Frame::Walk(inner_s, inner_end));
                }
                let u = graph.use_site(site);
                Step {
                    word: edge_word(e.why, false),
                    source: u.source,
                    span: u.span,
                    from: (ex.starts[inner_s].graph, inner_end),
                    to: (g, e.to),
                }
            }
            (why, None) => Step {
                word: edge_word(why, false),
                source: e.source,
                span: why.span(graph),
                from: (g, e.from),
                to: (g, e.to),
            },
            _ => unreachable!("Through edge must carry inner search and plain edge must not"),
        }
    }

    /// Yield the next step backwards and the stack depth right after popping.
    fn next(&mut self, ex: &Explainer<'_>) -> Option<(Step, usize)> {
        if let Some((s, via)) = self.pending.take() {
            let step = self.expand(ex, s, via);
            return Some((step, 0));
        }
        let frame = self.stack.pop()?;
        let low = self.stack.len();
        match frame {
            Frame::Into(g, edge, inner_s) => {
                let graph = &ex.graphs[g].solved.graph;
                let e = graph.edge_at(edge);
                let EdgeWhy::Through { site, .. } = e.why else { unreachable!() };
                let u = graph.use_site(site);
                let step = Step {
                    word: edge_word(e.why, true),
                    source: u.source,
                    span: u.span,
                    from: (g, e.from),
                    to: (ex.starts[inner_s].graph, ex.starts[inner_s].from),
                };
                Some((step, low))
            }
            Frame::Walk(s, at) => {
                let via = ex.starts[s].done[&at].1.expect("Walk frame is never a start node");
                let step = self.expand(ex, s, via);
                Some((step, low))
            }
        }
    }
}

/// Shared shortest-way search state across the objections of one pass run.
pub struct Explainer<'a> {
    r: &'a Resolved,
    sources: &'a SourceMap,
    solved_summaries: &'a HashMap<ValueRef, (Rc<Solved>, CallableId)>,
    budget: &'a Budget,
    /// Definitions sorted by `(source, start, Reverse(end), qualified)` with
    /// each entry carrying `(source, start, end, prefix_max_end, qualified)`,
    /// built lazily on the first equal-length tie comparison.
    defs: OnceCell<Vec<DefSpan<'a>>>,
    graphs: Vec<OpenedGraph>,
    graph_ids: DetHashMap<u32, usize>,
    /// The seed that current `starts` and `heap` filter `MAY_LOOP` edges to.
    active_seed: Option<SeedInfo>,
    starts: Vec<Start>,
    start_ids: DetHashMap<(usize, QId), usize>,
    heap: BinaryHeap<QueueItem>,
}

impl<'a> Explainer<'a> {
    /// Prepare a shared shortest-way explainer; definition spans for tie
    /// breaking are indexed on first use.
    pub fn new(
        r: &'a Resolved,
        sources: &'a SourceMap,
        solved_summaries: &'a HashMap<ValueRef, (Rc<Solved>, CallableId)>,
        budget: &'a Budget,
    ) -> Self {
        Self {
            r,
            sources,
            solved_summaries,
            budget,
            defs: OnceCell::new(),
            graphs: Vec::new(),
            graph_ids: DetHashMap::default(),
            active_seed: None,
            starts: Vec::new(),
            start_ids: DetHashMap::default(),
            heap: BinaryHeap::new(),
        }
    }

    /// Sort resolved definitions once by `(source, start, Reverse(end), qualified)`
    /// with a per-file running maximum `end` so step keys find the innermost
    /// enclosing definition, charging one budget unit per resolved definition.
    fn defs(&self) -> &[DefSpan<'a>] {
        self.defs.get_or_init(|| {
            let mut defs = Vec::with_capacity(self.r.defs.len());
            for d in &self.r.defs {
                if !self.budget.step() {
                    return Vec::new();
                }
                defs.push((d.source, d.span.start, d.span.end, 0usize, d.qualified.as_str()));
            }
            defs.sort_unstable_by(|a, b| {
                (a.0, a.1, Reverse(a.2), a.4).cmp(&(b.0, b.1, Reverse(b.2), b.4))
            });
            let mut cur_source: Option<SourceId> = None;
            let mut max_end = 0usize;
            for entry in &mut defs {
                max_end = if cur_source == Some(entry.0) { max_end.max(entry.2) } else { entry.2 };
                cur_source = Some(entry.0);
                entry.3 = max_end;
            }
            defs
        })
    }

    /// Assign `solved` a stable graph index and index all outgoing edges once,
    /// charging one budget unit per indexed edge.
    fn intern_graph(&mut self, solved: &Rc<Solved>) -> usize {
        if let Some(&id) = self.graph_ids.get(&solved.id) {
            return id;
        }
        let mut out = vec![Vec::new(); solved.graph.len() as usize];
        for (idx, edge) in solved.graph.all_edges() {
            if !self.budget.step() {
                break;
            }
            out[edge.from.index()].push(idx);
        }
        let id = self.graphs.len();
        self.graphs.push(OpenedGraph { solved: Rc::clone(solved), out });
        self.graph_ids.insert(solved.id, id);
        id
    }

    /// Open or reuse the shared search for `(graph, from)`, queuing `from` at 0.
    fn open_search(&mut self, graph: usize, from: QId) -> usize {
        if let Some(&id) = self.start_ids.get(&(graph, from)) {
            return id;
        }
        let id = self.starts.len();
        self.starts.push(Start {
            graph,
            from,
            done: DetHashMap::default(),
            settled_sinks: Vec::new(),
            waiting_node: DetHashMap::default(),
            waiting_sink: Vec::new(),
        });
        self.start_ids.insert((graph, from), id);
        self.heap.push(Reverse((0, id, from, None)));
        id
    }

    /// Tie-break key of one expanded step: innermost enclosing definition's
    /// qualified name (empty if outside every definition), offset from its
    /// start, span length, word, file name, start in file. Charges one budget
    /// unit for each enclosing definition inspected.
    fn step_key(
        &self,
        source: SourceId,
        span: Span,
        word: &'static str,
    ) -> (&'a str, usize, usize, &'static str, &'a str, usize) {
        let defs = self.defs();
        let mut k =
            defs.partition_point(|&(s, start, _, _, _)| (s, start) <= (source, span.start));
        let mut found = ("", span.start);
        while let Some(j) = k.checked_sub(1) {
            if !self.budget.step() {
                break;
            }
            let (s, start, end, max_end, name) = defs[j];
            if s != source || max_end <= span.start {
                break;
            }
            if span.start < end {
                found = (name, span.start - start);
                break;
            }
            k = j;
        }
        (found.0, found.1, span.len(), word, self.sources.get(source).name.as_str(), span.start)
    }

    /// Compare two equal-length ways lazily from their last step backwards,
    /// stopping early once both cursors stand at the same stack state.
    fn cmp_ways(&self, sa: usize, a: Via, sb: usize, b: Via) -> Ordering {
        let (mut ca, mut cb, mut common) =
            (RevCursor::from_via(sa, a), RevCursor::from_via(sb, b), 0);
        loop {
            if !self.budget.step() {
                return Ordering::Equal;
            }
            if ca.pending.is_none()
                && cb.pending.is_none()
                && common == ca.stack.len()
                && common == cb.stack.len()
            {
                return Ordering::Equal;
            }
            match (ca.next(self), cb.next(self)) {
                (Some((a, low_a)), Some((b, low_b))) => {
                    let ord = self
                        .step_key(a.source, a.span, a.word)
                        .cmp(&self.step_key(b.source, b.span, b.word));
                    if ord != Ordering::Equal {
                        return ord;
                    }
                    common = common.min(low_a).min(low_b);
                    while common < ca.stack.len()
                        && common < cb.stack.len()
                        && ca.stack[common] == cb.stack[common]
                    {
                        common += 1;
                    }
                }
                (None, None) => return Ordering::Equal,
                (None, Some(_)) => return Ordering::Less,
                (Some(_), None) => return Ordering::Greater,
            }
        }
    }

    /// Queue a use candidate at `outer + inner + extra`, strictly longer than
    /// both settled dependencies (`extra >= 1`).
    fn push_waiter(
        &mut self,
        (os, ofrom, oedge, oto, extra): Waiter,
        inner_s: usize,
        end: QId,
        icost: u32,
    ) {
        if self.starts[os].done.contains_key(&oto) {
            return;
        }
        let ocost = self.starts[os].done[&ofrom].0;
        self.heap.push(Reverse((
            ocost + icost + extra,
            os,
            oto,
            Some((oedge, Some((inner_s, end)))),
        )));
    }

    /// Settle `(s, q)` at `cost`, wake waiters on `q` (and any nested sink if
    /// `q` is a sink), and expand outgoing edges: plain edges at `cost + 1`
    /// (filtering `EdgeWhy::Seed` edges leaving `MAY_LOOP` strictly to
    /// `want_seed`), and `Through` edges uniformly across local, earlier, and
    /// declared callables (+1 from `End::Loop`, +2 otherwise, matching any
    /// nested sink for `End::MustFinish`).
    fn settle(&mut self, s: usize, q: QId, cost: u32, via: Option<Via>, want_seed: SeedInfo) {
        self.starts[s].done.insert(q, (cost, via));
        let g = self.starts[s].graph;
        if let Some(waiters) = self.starts[s].waiting_node.remove(&q) {
            for w in waiters {
                if !self.budget.step() {
                    return;
                }
                self.push_waiter(w, s, q, cost);
            }
        }
        if self.graphs[g].solved.sinks.is_any_sink(q) {
            self.starts[s].settled_sinks.push(q);
            for pos in 0..self.starts[s].waiting_sink.len() {
                if !self.budget.step() {
                    return;
                }
                let (cid, w) = self.starts[s].waiting_sink[pos];
                if self.graphs[g].solved.sinks.is_nested(cid, q) {
                    self.push_waiter(w, s, q, cost);
                }
            }
        }
        for pos in 0..self.graphs[g].out[q.index()].len() {
            if !self.budget.step() {
                return;
            }
            let edge_idx = self.graphs[g].out[q.index()][pos];
            let e = self.graphs[g].solved.graph.edge_at(edge_idx);
            if e.to == QId::MAY_LOOP || self.starts[s].done.contains_key(&e.to) {
                continue;
            }
            let EdgeWhy::Through { site, from, to } = e.why else {
                if q == QId::MAY_LOOP {
                    match e.why {
                        EdgeWhy::Seed(info) if info == want_seed => {}
                        _ => continue,
                    }
                }
                self.heap.push(Reverse((cost + 1, s, e.to, Some((edge_idx, None)))));
                continue;
            };
            let (cg, cid) = match self.graphs[g].solved.graph.use_site(site).callee {
                Callee::Here(cid) => (g, cid),
                Callee::Earlier(v) => match self.solved_summaries.get(&v) {
                    Some((inside, cid)) => {
                        let inside = Rc::clone(inside);
                        let cid = *cid;
                        let cg = self.intern_graph(&inside);
                        if self.budget.over_limit() {
                            return;
                        }
                        (cg, cid)
                    }
                    None => continue,
                },
            };
            let inner_start = match from {
                End::Loop => QId::MAY_LOOP,
                End::Slot(i) => self.graphs[cg].solved.slots[cid.0][i as usize],
                End::Around(cap) => cap,
                End::MustFinish => unreachable!("MustFinish is never a use source"),
            };
            let extra = if matches!(from, End::Loop) { 1 } else { 2 };
            let inner_s = self.open_search(cg, inner_start);
            let waiter = (s, q, edge_idx, e.to, extra);
            match to {
                End::Slot(j) => {
                    let tq = self.graphs[cg].solved.slots[cid.0][j as usize];
                    self.watch_node(inner_s, tq, waiter);
                }
                End::Around(tq) => self.watch_node(inner_s, tq, waiter),
                End::MustFinish => {
                    for pos in 0..self.starts[inner_s].settled_sinks.len() {
                        if !self.budget.step() {
                            return;
                        }
                        let t = self.starts[inner_s].settled_sinks[pos];
                        if self.graphs[cg].solved.sinks.is_nested(cid, t) {
                            let icost = self.starts[inner_s].done[&t].0;
                            self.push_waiter(waiter, inner_s, t, icost);
                        }
                    }
                    self.starts[inner_s].waiting_sink.push((cid, waiter));
                }
                End::Loop => unreachable!("Loop is never a use target"),
            }
        }
    }

    /// Queue `waiter` now if `tq` is settled in `inner_s`, else register it.
    fn watch_node(&mut self, inner_s: usize, tq: QId, waiter: Waiter) {
        if let Some(&(icost, _)) = self.starts[inner_s].done.get(&tq) {
            self.push_waiter(waiter, inner_s, tq, icost);
        } else {
            self.starts[inner_s].waiting_node.entry(tq).or_default().push(waiter);
        }
    }

    /// Walk the settled way to `target` backwards without recursion and reverse
    /// it into forward order.
    fn materialize(&self, s: usize, target: QId) -> Vec<Step> {
        let Some(via) = self.starts[s].done.get(&target).and_then(|x| x.1) else {
            return Vec::new();
        };
        let (mut cursor, mut steps) = (RevCursor::from_via(s, via), Vec::new());
        while let Some((step, _)) = cursor.next(self) {
            if !self.budget.step() {
                return Vec::new();
            }
            steps.push(step);
        }
        steps.reverse();
        steps
    }

    /// Pop one entry from the search heap, charging one budget unit.
    fn pop_heap(&mut self) -> Option<(u32, usize, QId, Option<Via>)> {
        if !self.budget.step() {
            return None;
        }
        self.heap.pop().map(|Reverse(item)| item)
    }

    /// Find the shortest expanded way from `pending.seed` to `pending.target`.
    /// Returns an empty vector if no way from `pending.seed` reaches
    /// `pending.target` or if the budget is spent.
    pub fn explain(&mut self, pending: &PendingWay) -> Vec<Step> {
        if self.budget.over_limit() {
            return Vec::new();
        }
        if self.active_seed != Some(pending.seed) {
            self.active_seed = Some(pending.seed);
            self.starts.clear();
            self.start_ids.clear();
            self.heap.clear();
        }
        let g = self.intern_graph(&pending.solved);
        if self.budget.over_limit() {
            return Vec::new();
        }
        let first_search = self.open_search(g, QId::MAY_LOOP);
        let mut best_len = self.starts[first_search].done.get(&pending.target).map(|x| x.0);

        while let Some(&Reverse((cost, s, q, _))) = self.heap.peek() {
            if self.budget.over_limit() || best_len.is_some_and(|limit| cost > limit) {
                break;
            }
            let Some((_, _, _, via)) = self.pop_heap() else {
                return Vec::new();
            };
            let done = self.starts[s].done.contains_key(&q);
            let mut best_via = via;
            while let Some(&Reverse((nc, ns, nq, _))) = self.heap.peek() {
                if (nc, ns, nq) != (cost, s, q) {
                    break;
                }
                let Some((_, _, _, nvia)) = self.pop_heap() else {
                    return Vec::new();
                };
                if !done {
                    if let (Some(cur), Some(cand)) = (best_via, nvia) {
                        if self.cmp_ways(s, cand, s, cur) == Ordering::Less {
                            best_via = Some(cand);
                        }
                        if self.budget.over_limit() {
                            return Vec::new();
                        }
                    }
                }
            }
            if done {
                continue;
            }
            self.settle(s, q, cost, best_via, pending.seed);
            if self.budget.over_limit() {
                return Vec::new();
            }
            if s == first_search && q == pending.target {
                best_len = Some(best_len.map_or(cost, |l| l.min(cost)));
            }
        }

        if self.budget.over_limit() || best_len.is_none() {
            return Vec::new();
        }
        self.materialize(first_search, pending.target)
    }

    /// Return the opened graph index assigned to `solved` (if interned).
    pub(crate) fn graph_index(&self, solved: &Solved) -> Option<usize> {
        self.graph_ids.get(&solved.id).copied()
    }

    /// Format all edges, slots, and nested sinks of every opened graph for
    /// external breadth-first verification.
    pub(crate) fn dump_graphs(&self, out: &mut Vec<String>) {
        for (gid, og) in self.graphs.iter().enumerate() {
            for (cid, slot_qs) in og.solved.slots.iter().enumerate() {
                for (si, &q) in slot_qs.iter().enumerate() {
                    out.push(format!("SLOT {gid} {cid} {si} {}", q.0));
                }
            }
            for cid in 0..og.solved.slots.len() {
                for q in 0..og.solved.graph.len() {
                    if og.solved.sinks.is_nested(CallableId(cid), QId(q)) {
                        out.push(format!("SINK {gid} {cid} {q}"));
                    }
                }
            }
            for (_, e) in og.solved.graph.all_edges() {
                match e.why {
                    EdgeWhy::Seed(info) => {
                        out.push(format!(
                            "SEED {gid} {} {} {} {} {} {}",
                            e.from.0,
                            e.to.0,
                            info.kind.as_str(),
                            info.source.0,
                            info.span.start,
                            info.span.end
                        ));
                    }
                    EdgeWhy::Through { site, from, to } => {
                        let callee = og.solved.graph.use_site(site).callee;
                        let Some((cg, cid)) = (match callee {
                            Callee::Here(cid) => Some((gid, cid)),
                            Callee::Earlier(v) => self
                                .solved_summaries
                                .get(&v)
                                .and_then(|(s, cid)| self.graph_ids.get(&s.id).map(|&cg| (cg, *cid))),
                        }) else {
                            continue;
                        };
                        let fmt_end = |end: End| match end {
                            End::Loop => "L".to_string(),
                            End::Slot(i) => format!("S{i}"),
                            End::Around(q) => format!("A{}", q.0),
                            End::MustFinish => "M".to_string(),
                        };
                        out.push(format!(
                            "THROUGH {gid} {} {} {cg} {} {} {}",
                            e.from.0,
                            e.to.0,
                            cid.0,
                            fmt_end(from),
                            fmt_end(to)
                        ));
                    }
                    _ => {
                        out.push(format!("EDGE {gid} {} {}", e.from.0, e.to.0));
                    }
                }
            }
        }
    }
}
