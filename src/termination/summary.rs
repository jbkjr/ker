//! Solved function summaries for top-level definitions, local `fn`s, and
//! lambdas.

use std::collections::{HashMap, HashSet};

use crate::span::Span;
use crate::types::{Kind, Ty};

use super::graph::{BfsTree, EdgeWhy, Graph, QId, SeedInfo, StampBfs, SummaryOrigin};
use super::qty::{qualify_type_args, QTy, QualCtx, SlotPol};
use super::Unsupported;

/// Solved summary edges of a callable over its `slots`, without repeating the
/// interface structure.
#[derive(Clone, Debug)]
pub struct SummaryEdges {
    pub origin: SummaryOrigin,
    /// Output interface slot indices reachable from `MAY_LOOP`, with witness seed.
    pub from_may_loop: Vec<(usize, SeedInfo)>,
    /// Directed reachability edges `(from_slot, to_slot)` within `slots`.
    pub edges: Vec<(usize, usize)>,
    /// Input slot indices that reach the callable's sink or any nested sink.
    pub to_must_finish: Vec<usize>,
    /// Nearest recordable captured outer nodes (`2..mark`) that flow into an
    /// interface slot without passing through another recordable captured node.
    pub from_captured: Vec<(QId, usize)>,
    /// Interface slots paired with the nearest captured outer nodes (`2..mark`)
    /// they reach without passing through another captured node.
    pub to_captured: Vec<(usize, QId)>,
}

/// Solved summary of a callable over its interface.
#[derive(Clone, Debug)]
pub struct Summary {
    /// Interface type (`QTy::Fn { params, ret, own }`), referencing `Param(idx)`
    /// for quantified `Kind::Type` parameters and the `QId`s listed in `slots`.
    pub interface: QTy,
    /// Quantified `(param_idx, kind)` pairs owned by this callable, in
    /// instantiation argument order.
    pub params: Vec<(u32, Kind)>,
    /// Unique `QId`s owned by this callable's interface (`>= mark`), paired
    /// with whether the slot occurs in an input (contravariant) position.
    pub slots: Vec<(QId, bool)>,
    /// Solved reachability edges over `slots`.
    pub solved: SummaryEdges,
}

/// Collect unique `(QId, is_input)` entries from `interface` whose node id is
/// at least `mark` (excluding `FINISHES` and `MAY_LOOP`).
pub fn collect_interface_slots(interface: &QTy, mark: u32) -> Vec<(QId, bool)> {
    let mut raw = Vec::new();
    interface.collect_slots(SlotPol::Pos, &mut raw);
    let mut slots: Vec<(QId, bool)> = Vec::new();
    let mut index: HashMap<QId, usize> = HashMap::new();
    for (q, pol) in raw {
        if q.0 < mark || q == QId::FINISHES || q == QId::MAY_LOOP {
            continue;
        }
        let is_input = pol == SlotPol::Neg;
        if let Some(&idx) = index.get(&q) {
            slots[idx].1 |= is_input;
        } else {
            index.insert(q, slots.len());
            slots.push((q, is_input));
        }
    }
    slots
}

/// Solve the summary edges of a callable from the current constraint graph.
///
/// - No summary seeds an input slot (`from_may_loop` records output slots only).
/// - `edges` and `to_must_finish` record full reachability from each interface
///   slot, including paths through captured outer nodes. `to_must_finish`
///   records input slots reaching any sink in `nested_sinks` (the callable's
///   own sink and every sink nested inside it).
/// - `to_captured` records only the nearest captured outer nodes (`2..mark`)
///   reachable from each interface slot without passing through an earlier
///   captured node.
/// - `from_captured` records only the nearest recordable captured outer nodes
///   reaching each interface slot without passing through an earlier recordable
///   node. Every captured node is recordable except for a `total` callable's
///   own slot, where `from_may_loop` is omitted and only captured nodes in
///   `handed_in` (inputs of enclosing callables) are recordable; other captured
///   nodes are traversed without being recorded.
#[allow(clippy::too_many_arguments)]
pub fn solve_summary_edges(
    origin: SummaryOrigin,
    slots: &[(QId, bool)],
    own: QId,
    is_total: bool,
    handed_in: &HashSet<QId>,
    nested_sinks: &[QId],
    mark: u32,
    may_loop_bfs: &BfsTree,
    rev: Option<&[Vec<QId>]>,
    g: &Graph,
    scratch: &mut StampBfs,
) -> SummaryEdges {
    let mut from_may_loop = Vec::new();
    for (j, &(q, is_input)) in slots.iter().enumerate() {
        if is_input {
            continue;
        }
        if is_total && q == own {
            continue;
        }
        if let Some(seed) = may_loop_bfs.first_seed_to(q) {
            from_may_loop.push((j, seed));
        }
    }

    let is_captured = |u: QId| u.0 >= 2 && u.0 < mark;

    let mut edges = Vec::new();
    let mut to_must_finish = Vec::new();
    let mut to_captured = Vec::new();
    for (i, &(src, is_input)) in slots.iter().enumerate() {
        scratch.run_forward(g, src, is_captured);
        for &u in scratch.stopped() {
            to_captured.push((i, u));
        }
        scratch.continue_forward(g);
        for (j, &(dst, _)) in slots.iter().enumerate() {
            if i != j && scratch.reached(dst) {
                edges.push((i, j));
            }
        }
        if is_input && nested_sinks.iter().any(|&sink| scratch.reached(sink)) {
            to_must_finish.push(i);
        }
    }

    let mut from_captured = Vec::new();
    if mark > 2 && !slots.is_empty() {
        let rev = rev.expect("reverse adjacency required when mark > 2");
        for (j, &(dst, _)) in slots.iter().enumerate() {
            let only_handed_in = is_total && dst == own;
            scratch.run_reverse(rev, dst, |u| {
                is_captured(u) && (!only_handed_in || handed_in.contains(&u))
            });
            for &u in scratch.stopped() {
                from_captured.push((u, j));
            }
        }
    }

    SummaryEdges {
        origin,
        from_may_loop,
        edges,
        to_must_finish,
        from_captured,
        to_captured,
    }
}

/// Build a full [`Summary`] for a callable (used to save top-level summaries
/// after their group finishes closing).
#[allow(clippy::too_many_arguments)]
pub fn solve_summary(
    origin: SummaryOrigin,
    interface: QTy,
    params: Vec<(u32, Kind)>,
    slots: Vec<(QId, bool)>,
    own: QId,
    is_total: bool,
    handed_in: &HashSet<QId>,
    nested_sinks: &[QId],
    mark: u32,
    may_loop_bfs: &BfsTree,
    rev: Option<&[Vec<QId>]>,
    g: &Graph,
    scratch: &mut StampBfs,
) -> Summary {
    let solved = solve_summary_edges(
        origin,
        &slots,
        own,
        is_total,
        handed_in,
        nested_sinks,
        mark,
        may_loop_bfs,
        rev,
        g,
        scratch,
    );
    Summary { interface, params, slots, solved }
}

/// Allocate fresh qualifier nodes for a use of a callable, qualify its
/// `Kind::Type` arguments once, and return `(instantiated_qty, fresh_slots)`.
pub fn allocate_copy(
    interface: &QTy,
    slots: &[(QId, bool)],
    params: &[(u32, Kind)],
    inst_args: &[Ty],
    ctx: &mut QualCtx<'_>,
    g: &mut Graph,
) -> Result<(QTy, Vec<QId>), Unsupported> {
    let ty_args = qualify_type_args(params, inst_args, ctx, g)?;

    let fresh: Vec<QId> = slots.iter().map(|_| g.fresh()).collect();
    let mut slot_map = HashMap::with_capacity(slots.len());
    for ((old_q, _), &new_q) in slots.iter().zip(&fresh) {
        slot_map.insert(*old_q, new_q);
    }

    let qty = interface.instantiate(&slot_map, &ty_args, params, ctx.line)?;
    Ok((qty, fresh))
}

/// Apply a callable's solved summary edges to a previously allocated copy.
/// Returns `true` if at least one new edge was added to `g`.
pub fn apply_summary(
    solved: &SummaryEdges,
    fresh: &[QId],
    use_sink: QId,
    use_span: Span,
    g: &mut Graph,
) -> bool {
    let mut changed = false;
    let why = EdgeWhy::Summary(solved.origin, use_span);
    for &(j, seed) in &solved.from_may_loop {
        changed |= g.seed(fresh[j], seed);
    }
    for &(i, j) in &solved.edges {
        changed |= g.edge(fresh[i], fresh[j], why);
    }
    for &i in &solved.to_must_finish {
        changed |= g.edge(fresh[i], use_sink, why);
    }
    for &(cap, j) in &solved.from_captured {
        changed |= g.edge(cap, fresh[j], why);
    }
    for &(i, cap) in &solved.to_captured {
        changed |= g.edge(fresh[i], cap, why);
    }
    changed
}

/// Instantiate a finalized [`Summary`] from an earlier group at a use site by
/// allocating its copy and immediately applying its edges.
pub fn instantiate_summary(
    summary: &Summary,
    inst_args: &[Ty],
    use_span: Span,
    ctx: &mut QualCtx<'_>,
    g: &mut Graph,
) -> Result<QTy, Unsupported> {
    let (qty, fresh) = allocate_copy(
        &summary.interface,
        &summary.slots,
        &summary.params,
        inst_args,
        ctx,
        g,
    )?;
    apply_summary(&summary.solved, &fresh, ctx.must_finish, use_span, g);
    Ok(qty)
}
