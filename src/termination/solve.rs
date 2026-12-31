//! Closing a group: every callable's summary is recomputed from the graph and
//! applied to the recorded uses of the callable until no edge is missing.

use std::collections::{BTreeSet, HashMap};

use super::graph::{Budget, Graph, LoopReach, QId, RoundReach, UseId};
use super::summary::{apply_round_summary, solve_round_edges, SearchKind, SlotSearches};
use super::walk::{CallableId, CallableRecord, GroupState};

/// Says of a node whether it is the sink of a callable or of one nested in it,
/// and whether it is an input slot of a callable strictly enclosing another.
#[derive(Debug)]
pub struct NestedSinks {
    /// The callables are numbered so that those nested in one follow it
    /// directly. This is the range of numbers of each callable and those
    /// nested in it.
    ranges: Vec<std::ops::Range<usize>>,
    /// For a node that is a sink, the numbers of the callables it is the sink
    /// of. Callables may share a sink.
    numbers_of_sink: Vec<Vec<usize>>,
    /// For each graph node that is an input (`takes`) slot of a callable's
    /// interface, the owning callable.
    input_owner: Vec<Option<CallableId>>,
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
        for nums in &mut numbers_of_sink {
            if nums.len() > 1 {
                nums.sort_unstable();
            }
        }
        Self { ranges, numbers_of_sink, input_owner: Vec::new() }
    }

    /// The table for the callables of a group.
    pub fn of_group(callables: &[CallableRecord], g: &Graph) -> Self {
        let node_count = g.len() as usize;
        let nesting: Vec<_> = callables.iter().map(|rec| (rec.parent, rec.sink)).collect();
        let mut table = Self::new(&nesting, node_count);
        let mut input_owner = vec![None; node_count];
        for rec in callables {
            for slot in &rec.slots {
                if slot.takes && slot.q.index() < node_count {
                    input_owner[slot.q.index()] = Some(rec.id);
                }
            }
        }
        table.input_owner = input_owner;
        table
    }

    /// Whether `q` is the sink of `callable` or of a callable nested in it.
    pub fn is_nested(&self, callable: CallableId, q: QId) -> bool {
        let range = &self.ranges[callable.0];
        let nums = &self.numbers_of_sink[q.index()];
        let idx = nums.partition_point(|&n| n < range.start);
        nums.get(idx).is_some_and(|&n| n < range.end)
    }

    /// Whether `q` is an input (`takes`) slot of a callable strictly enclosing `callable`.
    pub fn is_handed_in(&self, callable: CallableId, q: QId) -> bool {
        let Some(owner) = self.input_owner.get(q.index()).copied().flatten() else {
            return false;
        };
        owner != callable && self.ranges[owner.0].contains(&self.ranges[callable.0].start)
    }

    /// Whether `q` is the sink of any callable in this group.
    pub fn is_any_sink(&self, q: QId) -> bool {
        !self.numbers_of_sink[q.index()].is_empty()
    }

    /// Release the `input_owner` table once summary extraction has finished.
    pub fn release_solver_tables(&mut self) {
        self.input_owner = Vec::new();
    }
}

/// A finished graph with what is needed to look inside its callables.
#[derive(Debug)]
pub struct Solved {
    pub id: u32,
    pub graph: Graph,
    pub sinks: NestedSinks,
    /// Interface slot nodes indexed by [`CallableId`].
    pub slots: Vec<Vec<QId>>,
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
/// During the rounds, reachability from `MAY_LOOP` is tracked only as reached
/// or not (`RoundReach`), so each out-edge of a reached node is scanned and
/// charged once. Once no callable waits, one best-first pass (`LoopReach`)
/// over the finished graph assigns the nearest seed (breaking ties by source
/// position) to every reached node.
pub fn close_group(group: &GroupState, sinks: &NestedSinks, g: &mut Graph) -> LoopReach {
    let mut uses_of = vec![Vec::new(); group.callables.len()];
    for u in &group.uses {
        uses_of[u.callee.0].push(u);
    }
    let mut sites_of: Vec<Vec<UseId>> = Vec::new();
    if g.recording_ways() {
        sites_of = vec![Vec::new(); group.callables.len()];
        for (u, &site) in group.uses.iter().zip(&group.use_sites) {
            sites_of[u.callee.0].push(site);
        }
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
    if g.over_limit() {
        return LoopReach::default();
    }
    if waiting.is_empty() {
        return LoopReach::of(g);
    }
    // For each kind of search and each node, the slots whose search of that
    // kind follows the node's edges: those leaving it for the two kinds that go
    // forward, those entering it for the kind that goes backward.
    let slot_count = searches.by_slot.len();
    let mut followers: [Vec<Followers>; 3] =
        std::array::from_fn(|_| vec![Followers::default(); g.len() as usize]);

    let mut reach = RoundReach::default();
    let mut summary_seeds: Vec<(QId, QId)> = Vec::new();
    loop {
        // Reads each edge of `g` once since `reach.edges_read()`, so this
        // outer loop needs no charge; `announce` charges each search notified.
        for (from, to) in g.edges_since(reach.edges_read()) {
            let at = &followers[SearchKind::FromCaptured as usize][to.index()];
            searches.announce(at, SearchKind::FromCaptured, from, &mut waiting, g.budget());
            if g.over_limit() {
                return LoopReach::default();
            }
        }
        let newly = reach.catch_up(g);
        if g.over_limit() {
            return LoopReach::default();
        }
        waiting.extend(newly.iter().filter_map(|q| owner_of_output.get(q)));
        if waiting.is_empty() {
            return LoopReach::of_with_links(g, &summary_seeds);
        }

        let mut next = 0;
        while let Some(&c) = waiting.range(next..).next() {
            waiting.remove(&c);
            next = c + 1;
            let rec = &group.callables[c];
            let first = first_slot[c];
            let solved = solve_round_edges(
                rec.origin,
                &rec.slots,
                rec.own,
                rec.is_total,
                |u| sinks.is_handed_in(rec.id, u),
                |q| sinks.is_nested(rec.id, q),
                rec.mark,
                &reach,
                g,
                &mut searches.by_slot[first..first + rec.slots.len()],
                |q, slot, kind| followers[kind as usize][q.index()].add(first + slot, slot_count),
            );
            if g.over_limit() {
                return LoopReach::default();
            }
            let known = g.edge_count();
            for (ui, u) in uses_of[c].iter().enumerate() {
                let site = sites_of.get(c).map(|s| s[ui]);
                apply_round_summary(
                    &solved,
                    &rec.slots,
                    &u.fresh_slots,
                    u.sink,
                    u.span,
                    site,
                    g,
                    &mut summary_seeds,
                );
                if g.over_limit() {
                    return LoopReach::default();
                }
            }
            // Reads each edge added by `apply_round_summary` once since `known`, so
            // this outer loop needs no charge; `announce` charges each search.
            for (from, to) in g.edges_since(known) {
                for kind in [SearchKind::All, SearchKind::ToCaptured] {
                    let at = &followers[kind as usize][from.index()];
                    searches.announce(at, kind, to, &mut waiting, g.budget());
                    if g.over_limit() {
                        return LoopReach::default();
                    }
                }
            }
        }
    }
}

/// The slots whose search of one kind follows one node. A search follows a node
/// once, so no slot is added twice.
///
/// Many searches can follow one node, and one search many nodes. The slots are
/// kept by number while that takes less room than one bit for every slot of
/// the group, and as those bits from then on.
#[derive(Clone, Debug)]
pub enum Followers {
    Numbers(Vec<u32>),
    Bits(Box<[u64]>),
}

impl Default for Followers {
    fn default() -> Self {
        Self::Numbers(Vec::new())
    }
}

impl Followers {
    /// Add `slot`, one of the `slot_count` slots of the group.
    pub fn add(&mut self, slot: usize, slot_count: usize) {
        match self {
            Self::Bits(bits) => bits[slot / 64] |= 1 << (slot % 64),
            Self::Numbers(numbers) => {
                numbers.push(u32::try_from(slot).expect("too many slots in one group"));
                // A number takes 32 bits.
                if numbers.len() * 32 > slot_count {
                    let mut bits = vec![0u64; slot_count.div_ceil(64)].into_boxed_slice();
                    for &slot in numbers.iter() {
                        bits[slot as usize / 64] |= 1 << (slot % 64);
                    }
                    *self = Self::Bits(bits);
                }
            }
        }
    }

    /// The slots, in no particular order.
    pub fn slots(&self) -> impl Iterator<Item = usize> + '_ {
        let (numbers, bits): (&[u32], &[u64]) = match self {
            Self::Numbers(numbers) => (numbers, &[]),
            Self::Bits(bits) => (&[], bits),
        };
        let from_bits = bits.iter().enumerate().flat_map(|(word, &bits)| {
            let mut left = bits;
            std::iter::from_fn(move || {
                let bit = left.checked_ilog2()? as usize;
                left &= !(1 << bit);
                Some(word * 64 + bit)
            })
        });
        numbers.iter().map(|&slot| slot as usize).chain(from_bits)
    }
}

struct Searches {
    by_slot: Vec<SlotSearches>,
    callable_of_slot: Vec<usize>,
}

impl Searches {
    /// Tell the searches of `kind` of the slots in `at` of an edge between the
    /// node they followed and `q`, and let the callables of those it takes
    /// further wait for a solve. Charges one unit per search notified and
    /// stops at once if `budget` passes its limit.
    fn announce(
        &mut self,
        at: &Followers,
        kind: SearchKind,
        q: QId,
        waiting: &mut BTreeSet<usize>,
        budget: &Budget,
    ) {
        for slot in at.slots() {
            if !budget.step() {
                return;
            }
            if self.by_slot[slot].by_kind[kind as usize].extend_to(q) {
                waiting.insert(self.callable_of_slot[slot]);
            }
        }
    }
}
