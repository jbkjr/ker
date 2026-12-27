//! Solved function summaries for top-level definitions, local `fn`s, and
//! `let`-bound lambdas or function aliases.

use std::collections::HashMap;

use crate::ast::NodeId;
use crate::ids::DefId;
use crate::span::Span;
use crate::types::{Kind, Ty};

use super::graph::{BfsTree, EdgeWhy, Graph, QId, SeedInfo, SummaryOrigin};
use super::qty::{qualify_type_args, QTy, QualCtx, SlotPol};
use super::Unsupported;

/// Solved summary of any callable over its interface.
///
/// A top-level definition is simply the case with `mark == 2`, which captures
/// no outer nodes (`from_captured` and `to_captured` are empty). A local `fn`
/// or `let`-bound lambda keeps captured outer nodes (`2..mark`) shared while
/// allocating fresh nodes for its own interface at each use.
#[derive(Clone, Debug)]
pub struct Summary {
    pub origin: SummaryOrigin,
    /// Interface type (`QTy::Fn { params, ret, own }`), referencing `Param(idx)`
    /// for quantified `Kind::Type` parameters and the `QId`s listed in `slots`.
    pub interface: QTy,
    /// Quantified `(param_idx, kind)` pairs owned by this callable, in
    /// instantiation argument order.
    pub params: Vec<(u32, Kind)>,
    /// Unique `QId`s owned by this callable's interface (`>= mark`), paired
    /// with whether the slot occurs in an input (contravariant) position.
    pub slots: Vec<(QId, bool)>,
    /// Interface slot indices reachable from `MAY_LOOP`, with witness seed.
    pub from_may_loop: Vec<(usize, SeedInfo)>,
    /// Directed reachability edges `(from_slot, to_slot)` within `slots`.
    pub edges: Vec<(usize, usize)>,
    /// Input slot indices that reach a must-finish sink.
    pub to_must_finish: Vec<usize>,
    /// Captured outer nodes (`2..mark`) that flow into an interface slot.
    pub from_captured: Vec<(QId, usize)>,
    /// Interface slots that flow into a captured outer node (`2..mark`).
    pub to_captured: Vec<(usize, QId)>,
}

/// A `let`-bound alias to an already-summarized function so each use receives
/// its own copy of the function's interface qualifiers.
#[derive(Clone, Debug)]
pub enum FnAlias {
    /// `let w = top_level_fn`: instantiate `def`'s summary fresh at each use
    /// with the type arguments recorded on `val_expr_id`.
    Def { def: DefId, val_expr_id: NodeId },
    /// `let w = local_fn_or_lam`: instantiate `binder`'s summary fresh at each
    /// use with the type arguments recorded on `val_expr_id`.
    Local { binder: NodeId, val_expr_id: NodeId },
}

/// Collect unique `(QId, is_input)` entries from `interface` whose node id is
/// at least `mark` (excluding `FINISHES` and `MAY_LOOP`).
fn collect_interface_slots(interface: &QTy, mark: u32) -> Vec<(QId, bool)> {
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

/// Solve a [`Summary`] for any callable (top-level definition with `mark == 2`,
/// or local `fn` / `let`-bound lambda with `mark >= 2`).
#[allow(clippy::too_many_arguments)]
pub fn solve_summary(
    origin: SummaryOrigin,
    interface: QTy,
    params: Vec<(u32, Kind)>,
    own: QId,
    must_finish_sinks: &[QId],
    mark: u32,
    refused: bool,
    may_loop_bfs: &BfsTree,
    g: &Graph,
) -> Summary {
    let slots = collect_interface_slots(&interface, mark);

    let mut from_may_loop = Vec::new();
    for (j, &(q, _)) in slots.iter().enumerate() {
        // A refused must-finish owner counts as finishing for its callers.
        if refused && q == own {
            continue;
        }
        if let Some(seed) = may_loop_bfs.first_seed_to(q) {
            from_may_loop.push((j, seed));
        }
    }

    let mut edges = Vec::new();
    let mut to_must_finish = Vec::new();
    let mut to_captured = Vec::new();
    for (i, &(src, is_input)) in slots.iter().enumerate() {
        let bfs = g.bfs_from(src);
        for (j, &(dst, _)) in slots.iter().enumerate() {
            if i != j && bfs.reaches(dst) {
                edges.push((i, j));
            }
        }
        if is_input && must_finish_sinks.iter().any(|&sink| bfs.reaches(sink)) {
            to_must_finish.push(i);
        }
        for c in 2..mark {
            let cap = QId(c);
            if bfs.reaches(cap) {
                to_captured.push((i, cap));
            }
        }
    }

    let mut from_captured = Vec::new();
    if mark > 2 && !slots.is_empty() {
        let rev = g.reverse_adj();
        for (j, &(dst, _)) in slots.iter().enumerate() {
            let vis = Graph::bfs_reverse(&rev, dst);
            for c in 2..mark {
                if vis[c as usize] {
                    from_captured.push((QId(c), j));
                }
            }
        }
    }

    Summary {
        origin,
        interface,
        params,
        slots,
        from_may_loop,
        edges,
        to_must_finish,
        from_captured,
        to_captured,
    }
}

/// Instantiate a [`Summary`] at a use site, allocating fresh nodes for its own
/// interface, keeping any captured outer nodes shared, and qualifying each
/// `Kind::Type` argument once.
pub fn instantiate_summary(
    summary: &Summary,
    inst_args: &[Ty],
    use_span: Span,
    ctx: &mut QualCtx<'_>,
    g: &mut Graph,
) -> Result<QTy, Unsupported> {
    let ty_args = qualify_type_args(&summary.params, inst_args, ctx, g)?;

    let fresh: Vec<QId> = summary.slots.iter().map(|_| g.fresh()).collect();
    let mut slot_map = HashMap::with_capacity(summary.slots.len());
    for ((old_q, _), &new_q) in summary.slots.iter().zip(&fresh) {
        slot_map.insert(*old_q, new_q);
    }

    let why = EdgeWhy::Summary(summary.origin, use_span);
    for &(j, seed) in &summary.from_may_loop {
        g.seed(fresh[j], seed);
    }
    for &(i, j) in &summary.edges {
        g.edge(fresh[i], fresh[j], why);
    }
    for &i in &summary.to_must_finish {
        g.edge(fresh[i], ctx.must_finish, why);
    }
    for &(cap, j) in &summary.from_captured {
        g.edge(cap, fresh[j], why);
    }
    for &(i, cap) in &summary.to_captured {
        g.edge(fresh[i], cap, why);
    }

    summary
        .interface
        .instantiate(&slot_map, &ty_args, &summary.params, ctx.line)
}
