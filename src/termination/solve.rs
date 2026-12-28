//! Closing a group: every callable's summary is recomputed from the graph and
//! applied to the recorded uses of the callable until no edge is missing.

use std::collections::{BTreeSet, HashMap};

use super::graph::{Graph, LoopReach, QId};
use super::summary::{apply_summary, solve_summary_edges, SearchKind, SlotSearches};
use super::walk::{CallableId, CallableRecord, GroupState};

/// Says of a node whether it is the sink of a callable or of one nested in it.
pub struct NestedSinks {
    /// The callables are numbered so that those nested in one follow it
    /// directly. This is the range of numbers of each callable and those
    /// nested in it.
    ranges: Vec<std::ops::Range<usize>>,
    /// For a node that is a sink, the numbers of the callables it is the sink
    /// of. Callables may share a sink.
    numbers_of_sink: Vec<Vec<usize>>,
}

impl NestedSinks {
    /// `callables` gives, for each callable in the order they were registered,
    /// the callable it is nested in and its sink. `node_count` is the number of
    /// nodes of the graph.
    pub fn new(callables: &[(Option<CallableId>, QId)], node_count: usize) -> Self {
        // A callable is registered before those nested in it.
        let mut sizes = vec![1; callables.len()];
        for (id, &(parent, _)) in callables.iter().enumerate().rev() {
            if let Some(p) = parent {
                sizes[p.0] += sizes[id];
            }
        }
        let mut ranges = Vec::with_capacity(callables.len());
        let mut numbers_of_sink = vec![Vec::new(); node_count];
        let mut next_top = 0;
        // Per callable, the first number not yet given to one nested in it.
        let mut next_nested: Vec<usize> = Vec::with_capacity(callables.len());
        for (id, &(parent, sink)) in callables.iter().enumerate() {
            let next = match parent {
                Some(p) => &mut next_nested[p.0],
                None => &mut next_top,
            };
            let number = *next;
            *next += sizes[id];
            ranges.push(number..number + sizes[id]);
            next_nested.push(number + 1);
            numbers_of_sink[sink.index()].push(number);
        }
        Self { ranges, numbers_of_sink }
    }

    /// The table for the callables of a group.
    pub fn of_group(callables: &[CallableRecord], g: &Graph) -> Self {
        let nesting: Vec<_> = callables.iter().map(|rec| (rec.parent, rec.sink)).collect();
        Self::new(&nesting, g.len() as usize)
    }

    /// Whether `q` is the sink of `callable` or of a callable nested in it.
    pub fn is_nested(&self, callable: CallableId, q: QId) -> bool {
        let range = &self.ranges[callable.0];
        self.numbers_of_sink[q.index()].iter().any(|n| range.contains(n))
    }
}

/// Recompute the summaries of the group's callables and apply them to the
/// recorded uses until nothing is added. Returns the reachability from
/// `MAY_LOOP` in the finished graph.
///
/// This goes in rounds over the callables in the order they were registered. A
/// round leaves out each callable whose summary cannot have grown since it was
/// last solved, and a solve continues the searches of the one before. So what
/// the rounds cost depends on what they add, not on how many there are.
///
/// A solve reads two states of the graph (see [`solve_summary_edges`]): the
/// graph as it is, and the graph as it was when the round began, which `loops`
/// stands for. An edge is therefore announced twice: when it is added, to the
/// searches that went forward through its source, and when the next round
/// begins, to those that went backward through its target. A callable with an
/// output that a seed newly reaches is also told when a round begins. The loop
/// ends when a round begins with no callable to solve. Every summary has then
/// been read from the finished graph and applied.
///
/// Which seed a function is blamed on depends on the order in which seeds are
/// added. Leaving out a callable leaves that order alone, because its solve
/// would add no edge. Another order of the callables, or a fresher `loops`
/// within a round, would reach the same edges but could blame other seeds.
pub fn close_group(group: &GroupState, sinks: &NestedSinks, g: &mut Graph) -> LoopReach {
    let mut uses_of = vec![Vec::new(); group.callables.len()];
    for u in &group.uses {
        uses_of[u.callee.0].push(u);
    }
    // The searches of the callables that are used, slot after slot, and the
    // first slot of each callable.
    let mut searches = Searches { by_slot: Vec::new(), callable_of_slot: Vec::new() };
    let mut first_slot = Vec::with_capacity(group.callables.len());
    // The callable that an output belongs to.
    let mut owner_of_output = HashMap::new();
    // Callables to solve, in this round (those from `next` on) or the next one.
    let mut waiting = BTreeSet::new();
    for rec in &group.callables {
        first_slot.push(searches.by_slot.len());
        if !rec.has_use {
            continue;
        }
        waiting.insert(rec.id.0);
        for slot in &rec.slots {
            searches.by_slot.push(SlotSearches::new(slot));
            searches.callable_of_slot.push(rec.id.0);
            if slot.gives {
                owner_of_output.insert(slot.q, rec.id.0);
            }
        }
    }
    // For each node, the searches that follow the edges leaving it, and those
    // that follow the edges entering it.
    let mut forward: Vec<Vec<SearchId>> = vec![Vec::new(); g.len() as usize];
    let mut backward: Vec<Vec<SearchId>> = vec![Vec::new(); g.len() as usize];

    let mut loops = LoopReach::default();
    loop {
        for (from, to) in g.edges_since(loops.edges_read()) {
            searches.announce(&backward[to.index()], from, &mut waiting);
        }
        waiting.extend(loops.catch_up(g).iter().filter_map(|q| owner_of_output.get(q)));
        if waiting.is_empty() {
            return loops;
        }

        let mut next = 0;
        while let Some(&c) = waiting.range(next..).next() {
            waiting.remove(&c);
            next = c + 1;
            let rec = &group.callables[c];
            let first = first_slot[c];
            let solved = solve_summary_edges(
                rec.origin,
                &rec.slots,
                rec.own,
                rec.is_total,
                &rec.handed_in,
                |q| sinks.is_nested(rec.id, q),
                rec.mark,
                &loops,
                g,
                &mut searches.by_slot[first..first + rec.slots.len()],
                |q, slot, kind| {
                    let at = match kind {
                        SearchKind::All | SearchKind::ToCaptured => &mut forward,
                        SearchKind::FromCaptured => &mut backward,
                    };
                    at[q.index()].push(SearchId::new(first + slot, kind));
                },
            );
            let known = g.edge_count();
            for u in &uses_of[c] {
                apply_summary(&solved, &u.fresh_slots, u.sink, u.span, g);
            }
            for (from, to) in g.edges_since(known) {
                searches.announce(&forward[from.index()], to, &mut waiting);
            }
        }
    }
}

/// Names one of a group's searches: three times the place of its slot, plus its
/// kind. A search is named at every node it follows, so names are kept small.
#[derive(Clone, Copy)]
struct SearchId(u32);

impl SearchId {
    fn new(slot: usize, kind: SearchKind) -> Self {
        Self(u32::try_from(3 * slot + kind as usize).expect("too many searches in one group"))
    }
}

struct Searches {
    by_slot: Vec<SlotSearches>,
    callable_of_slot: Vec<usize>,
}

impl Searches {
    /// Tell the searches in `at` of an edge between the node they followed and
    /// `q`, and let the callables of those it takes further wait for a solve.
    fn announce(&mut self, at: &[SearchId], q: QId, waiting: &mut BTreeSet<usize>) {
        for &SearchId(id) in at {
            let (slot, kind) = (id as usize / 3, id as usize % 3);
            if self.by_slot[slot].by_kind[kind].extend_to(q) {
                waiting.insert(self.callable_of_slot[slot]);
            }
        }
    }
}
