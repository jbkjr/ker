//! Solved function summaries for top-level definitions, local `fn`s, and
//! lambdas.

use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

use crate::ids::{BuiltinId, CtorId, DefId, OpId, TraitId};
use crate::infer::{ParamFlow, Typed, WrittenKey, WrittenRow, WrittenTy};
use crate::resolve::{
    split_default_helper_name, BuiltinFn, Resolved, ValueRef, STD_PRIVATE_SUB,
};
use crate::span::{SourceId, Span};
use crate::types::{Kind, Scheme, Ty, TyCon};

use super::goals::{scheme_goals, Clause, Goal};
use super::graph::{
    Budget, Callee, EdgeWhy, End, Graph, LoopReach, QId, Reached, RoundReach, Search, SeedInfo,
    SeedKind, SummaryOrigin, UseId, UseSite,
};
use super::qty::{
    classify_written_mark, declared_field, declared_op_type, qualify_effect_row, qualify_ty,
    qualify_type_args, zonk_ty, zonk_tys, Dir, ELabel, ERow, OpSlot, QArg, QArgs, QRow, QTy,
    QualCtx, SlotMap,
};
use super::solve::{NestedSinks, Solved};
use super::Unsupported;

/// One interface qualifier slot of a callable summary, recording whether the
/// interface gives it out, takes it in, or both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slot {
    pub q: QId,
    pub gives: bool,
    pub takes: bool,
}

/// Summary edges discovered during one `close_group` round: identical to
/// [`SummaryEdges`] except that `from_may_loop` records only slot indices
/// without selecting a seed yet.
#[derive(Clone, Debug)]
pub(crate) struct RoundEdges {
    pub origin: SummaryOrigin,
    pub from_may_loop: Vec<usize>,
    pub edges: Vec<(usize, usize)>,
    pub to_must_finish: Vec<usize>,
    pub from_captured: Vec<(QId, usize)>,
    pub to_captured: Vec<(usize, QId)>,
}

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
    /// Trait goals belonging to this callable's scheme, over the scheme's `Gen`
    /// variables and interface nodes.
    pub goals: Vec<Goal>,
    /// Quantified `(param_idx, kind)` pairs owned by this callable, in
    /// instantiation argument order.
    pub params: Vec<(u32, Kind)>,
    /// Unique `QId`s owned by this callable's interface and goals (`>= mark`),
    /// each with whether the interface gives it out, takes it in, or both.
    pub slots: Vec<Slot>,
    /// Solved reachability edges over `slots`.
    pub solved: SummaryEdges,
}

/// Collect unique [`Slot`] entries from `interface` and `goals` whose node id
/// is at least `mark` (excluding `FINISHES` and `MAY_LOOP`). Goal nodes are
/// appended after interface nodes with `Dir::Both`. A node met more than once
/// gets the union of its `gives` and `takes` flags.
pub fn collect_interface_slots(
    interface: &QTy,
    goals: &[Goal],
    mark: u32,
    param_flow: &[Vec<ParamFlow>],
) -> Vec<Slot> {
    let mut raw = Vec::new();
    interface.collect_slots_from(mark, Dir::Forward, param_flow, &mut raw);
    for goal in goals {
        goal.collect_slots_from(mark, param_flow, &mut raw);
    }
    let mut slots: Vec<Slot> = Vec::new();
    let mut index: HashMap<QId, usize> = HashMap::new();
    for (q, dir) in raw {
        if q.0 < mark || q == QId::FINISHES || q == QId::MAY_LOOP {
            continue;
        }
        let (gives, takes) = dir.flags();
        if let Some(&idx) = index.get(&q) {
            slots[idx].gives |= gives;
            slots[idx].takes |= takes;
        } else {
            index.insert(q, slots.len());
            slots.push(Slot { q, gives, takes });
        }
    }
    slots
}

/// The searches from one slot of a callable, kept so that a later solve
/// continues them without re-emitting already-reported summary facts.
#[derive(Debug)]
pub struct SlotSearches {
    /// One search of each kind, in the order of [`SearchKind`].
    pub by_kind: [Search; 3],
    /// Whether `from_may_loop` has already been reported for this slot.
    pub sent_seed: bool,
    /// Whether `to_must_finish` has already been reported for this slot.
    pub sent_to_must_finish: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchKind {
    /// Forward, through every node.
    All,
    /// Forward, as far as the nearest captured nodes.
    ToCaptured,
    /// Backward, as far as the nearest recordable captured nodes.
    FromCaptured,
}

impl SlotSearches {
    pub fn new(slot: &Slot) -> Self {
        Self {
            by_kind: std::array::from_fn(|_| Search::new(slot.q)),
            sent_seed: false,
            sent_to_must_finish: false,
        }
    }
}

/// Solve the summary edges of a callable from the current constraint graph.
///
/// `searches` holds, per slot, what earlier solves of the callable searched. The
/// result has every edge of the summary that they did not return, so the first
/// solve returns all of them. `followed` is told each node whose edges a search
/// follows from now on, with the slot and the kind of the search. When an edge
/// is added at such a node, the search has to be told of it
/// ([`Search::extend_to`]) before the next solve.
///
/// The forward searches follow every edge of `g`. What reaches a slot, from
/// `MAY_LOOP` or from a captured node, is read from the state of the graph that
/// `loops` was computed over.
///
/// - `from_may_loop` records slots with `gives` (outputs and two-way slots),
///   skipping the own slot of a `total` callable.
/// - `edges` and `to_must_finish` record full reachability from each interface
///   slot, including paths through captured outer nodes. `to_must_finish`
///   records slots with `takes` reaching a node for which `is_nested_sink`
///   holds (the callable's own sink and every sink nested inside it).
/// - `to_captured` records only the nearest captured outer nodes (`2..mark`)
///   reachable from each interface slot without passing through an earlier
///   captured node.
/// - `from_captured` records only the nearest recordable captured outer nodes
///   reaching each interface slot without passing through an earlier recordable
///   node. Every captured node is recordable except for a `total` callable's
///   own slot, where `from_may_loop` is omitted and only captured nodes in
///   `is_handed_in` (inputs of enclosing callables) are recordable; other
///   captured nodes are traversed without being recorded.
#[allow(clippy::too_many_arguments)]
pub fn solve_summary_edges(
    origin: SummaryOrigin,
    slots: &[Slot],
    own: QId,
    is_total: bool,
    is_handed_in: impl Fn(QId) -> bool,
    is_nested_sink: impl Fn(QId) -> bool,
    mark: u32,
    loops: &LoopReach,
    g: &Graph,
    searches: &mut [SlotSearches],
    followed: impl FnMut(QId, usize, SearchKind),
) -> SummaryEdges {
    let mut from_may_loop = Vec::new();
    let round = solve_edges_core(
        origin,
        slots,
        own,
        is_total,
        is_handed_in,
        is_nested_sink,
        mark,
        loops.edges_read(),
        |q| {
            if let Some(seed) = loops.first_seed_to(q) {
                from_may_loop.push(seed);
                true
            } else {
                false
            }
        },
        g,
        searches,
        followed,
    );
    SummaryEdges {
        origin: round.origin,
        from_may_loop: round.from_may_loop.into_iter().zip(from_may_loop).collect(),
        edges: round.edges,
        to_must_finish: round.to_must_finish,
        from_captured: round.from_captured,
        to_captured: round.to_captured,
    }
}

/// Incremental summary solve used inside `close_group` rounds, reading only
/// boolean reachability from `reach`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_round_edges(
    origin: SummaryOrigin,
    slots: &[Slot],
    own: QId,
    is_total: bool,
    is_handed_in: impl Fn(QId) -> bool,
    is_nested_sink: impl Fn(QId) -> bool,
    mark: u32,
    reach: &RoundReach,
    g: &Graph,
    searches: &mut [SlotSearches],
    followed: impl FnMut(QId, usize, SearchKind),
) -> RoundEdges {
    solve_edges_core(
        origin,
        slots,
        own,
        is_total,
        is_handed_in,
        is_nested_sink,
        mark,
        reach.edges_read(),
        |q| reach.is_reached(q),
        g,
        searches,
        followed,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_edges_core(
    origin: SummaryOrigin,
    slots: &[Slot],
    own: QId,
    is_total: bool,
    is_handed_in: impl Fn(QId) -> bool,
    is_nested_sink: impl Fn(QId) -> bool,
    mark: u32,
    edges_read: usize,
    mut on_reached_output: impl FnMut(QId) -> bool,
    g: &Graph,
    searches: &mut [SlotSearches],
    mut followed: impl FnMut(QId, usize, SearchKind),
) -> RoundEdges {
    let mut solved = RoundEdges {
        origin,
        from_may_loop: Vec::new(),
        edges: Vec::new(),
        to_must_finish: Vec::new(),
        from_captured: Vec::new(),
        to_captured: Vec::new(),
    };
    if g.over_limit() {
        return solved;
    }
    let is_captured = |u: QId| u.0 >= 2 && u.0 < mark;
    let first_slot = slots.iter().map(|s| s.q).min().unwrap_or(QId::FINISHES);
    let last_slot = slots.iter().map(|s| s.q).max().unwrap_or(QId::FINISHES);
    // The slots in the order of their nodes, made when a search first reaches a
    // node that may be one. Of slots at one node the first is kept.
    let mut slots_by_node: Option<Vec<(QId, usize)>> = None;
    let mut new = Reached::default();
    for (i, (slot, searches)) in slots.iter().zip(searches).enumerate() {
        let is_total_own = is_total && slot.q == own;
        if slot.gives && !is_total_own && !searches.sent_seed && on_reached_output(slot.q) {
            searches.sent_seed = true;
            solved.from_may_loop.push(i);
        }

        let [all, to_captured, from_captured] = &mut searches.by_kind;
        all.run_forward(g, |_| false, &mut new);
        if g.over_limit() {
            return solved;
        }
        let mut reaches_sink = false;
        for &q in &new.followed {
            followed(q, i, SearchKind::All);
            // A sink may be a captured node: a callable can have the sink of
            // the callable around it.
            reaches_sink |= slot.takes && is_nested_sink(q);
            if q < first_slot || last_slot < q {
                continue;
            }
            let by_node = slots_by_node.get_or_insert_with(|| {
                let mut by_node: Vec<_> = slots.iter().enumerate().map(|(j, s)| (s.q, j)).collect();
                by_node.sort_unstable();
                by_node.dedup_by_key(|&mut (q, _)| q);
                by_node
            });
            if let Ok(at) = by_node.binary_search_by_key(&q, |&(q, _)| q) {
                let j = by_node[at].1;
                if j != i {
                    solved.edges.push((i, j));
                }
            }
        }
        if reaches_sink && !searches.sent_to_must_finish {
            searches.sent_to_must_finish = true;
            solved.to_must_finish.push(i);
        }

        // A top-level callable captures nothing.
        if mark == 2 {
            continue;
        }
        to_captured.run_forward(g, is_captured, &mut new);
        if g.over_limit() {
            return solved;
        }
        for &q in &new.followed {
            followed(q, i, SearchKind::ToCaptured);
        }
        solved.to_captured.extend(new.stopped.iter().map(|&u| (i, u)));
        let is_recordable =
            |u: QId| is_captured(u) && (!is_total_own || is_handed_in(u));
        from_captured.run_backward(g, edges_read, is_recordable, &mut new);
        if g.over_limit() {
            return solved;
        }
        for &q in &new.followed {
            followed(q, i, SearchKind::FromCaptured);
        }
        solved.from_captured.extend(new.stopped.iter().map(|&u| (u, i)));
    }
    solved
}

/// Build a full [`Summary`] for a callable (used to save top-level summaries
/// after their group finishes closing).
#[allow(clippy::too_many_arguments)]
pub fn solve_summary(
    origin: SummaryOrigin,
    interface: QTy,
    goals: Vec<Goal>,
    params: Vec<(u32, Kind)>,
    slots: Vec<Slot>,
    own: QId,
    is_total: bool,
    is_handed_in: impl Fn(QId) -> bool,
    is_nested_sink: impl Fn(QId) -> bool,
    mark: u32,
    loops: &LoopReach,
    g: &Graph,
) -> Summary {
    let solved = solve_summary_edges(
        origin,
        &slots,
        own,
        is_total,
        is_handed_in,
        is_nested_sink,
        mark,
        loops,
        g,
        &mut slots.iter().map(SlotSearches::new).collect::<Vec<_>>(),
        |_, _, _| {},
    );
    Summary { interface, goals, params, slots, solved }
}

/// Allocate fresh qualifier nodes for a use of a callable, qualify its
/// instantiation arguments once, and return `(instantiated_qty, fresh_slots,
/// copy_goals)`.
///
/// Each goal of the callable is instantiated with the copy's own slot map and
/// qualified arguments so trait goals link directly against the nodes of this
/// copy.
#[allow(clippy::too_many_arguments)]
pub fn allocate_copy(
    interface: &QTy,
    goals: &[Goal],
    slots: &[Slot],
    params: &[(u32, Kind)],
    inst_args: &[Ty],
    ctx: &mut QualCtx<'_>,
    g: &mut Graph,
) -> Result<(QTy, Vec<QId>, Vec<Goal>), Unsupported> {
    let use_args = qualify_type_args(params, inst_args, ctx, g)?;
    let mut fresh = Vec::with_capacity(slots.len());
    for _ in slots {
        fresh.push(g.fresh());
        if g.over_limit() { return Err(Unsupported::new("too_large", 1)); }
    }
    let slot_map: SlotMap = slots.iter().map(|s| s.q).zip(fresh.iter().copied()).collect();
    let qty = interface.instantiate(&slot_map, &use_args, params, ctx.line, g)?;
    let mut copy_goals = Vec::with_capacity(goals.len());
    for goal in goals {
        copy_goals.push(goal.instantiate(&slot_map, &use_args, params, inst_args, ctx.t, ctx.line, g)?);
    }
    Ok((qty, fresh, copy_goals))
}

/// Apply a callable's round edges to a copy during `close_group`. Reachability
/// from `MAY_LOOP` is propagated via an unseeded summary edge and recorded in
/// `summary_seeds` as `(callee_slot, copy_slot)` for the finished-graph seed
/// pass.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_round_summary(
    solved: &RoundEdges,
    callee_slots: &[Slot],
    fresh: &[QId],
    use_sink: QId,
    use_span: Span,
    site: Option<UseId>,
    g: &mut Graph,
    summary_seeds: &mut Vec<(QId, QId)>,
) {
    if g.over_limit() {
        return;
    }
    let why = EdgeWhy::Summary(solved.origin, use_span);
    let site_source = site.map(|s| g.use_site(s).source);
    for &j in &solved.from_may_loop {
        let through = site.zip(site_source).map(|(site, source)| {
            (source, EdgeWhy::Through { site, from: End::Loop, to: End::Slot(j as u32) })
        });
        g.edge_through(QId::MAY_LOOP, fresh[j], why, through);
        summary_seeds.push((callee_slots[j].q, fresh[j]));
        if g.over_limit() {
            return;
        }
    }
    for &(i, j) in &solved.edges {
        let through = site.zip(site_source).map(|(site, source)| {
            (source, EdgeWhy::Through { site, from: End::Slot(i as u32), to: End::Slot(j as u32) })
        });
        g.edge_through(fresh[i], fresh[j], why, through);
        if g.over_limit() {
            return;
        }
    }
    for &i in &solved.to_must_finish {
        let through = site.zip(site_source).map(|(site, source)| {
            (source, EdgeWhy::Through { site, from: End::Slot(i as u32), to: End::MustFinish })
        });
        g.edge_through(fresh[i], use_sink, why, through);
        if g.over_limit() {
            return;
        }
    }
    for &(cap, j) in &solved.from_captured {
        let through = site.zip(site_source).map(|(site, source)| {
            (source, EdgeWhy::Through { site, from: End::Around(cap), to: End::Slot(j as u32) })
        });
        g.edge_through(cap, fresh[j], why, through);
        if g.over_limit() {
            return;
        }
    }
    for &(i, cap) in &solved.to_captured {
        let through = site.zip(site_source).map(|(site, source)| {
            (source, EdgeWhy::Through { site, from: End::Slot(i as u32), to: End::Around(cap) })
        });
        g.edge_through(fresh[i], cap, why, through);
        if g.over_limit() {
            return;
        }
    }
}

/// Apply a callable's solved summary edges to a previously allocated copy.
pub fn apply_summary(
    solved: &SummaryEdges,
    fresh: &[QId],
    use_sink: QId,
    use_span: Span,
    g: &mut Graph,
) {
    apply_summary_edges(solved, fresh, use_sink, use_span, None, false, g);
}

/// Apply `solved` to `fresh`. When `certified` is true (a verified wrapper's
/// direct call of its certified `extern "C"` function), `ExternFn` seeds are
/// omitted on this copy.
fn apply_summary_edges(
    solved: &SummaryEdges,
    fresh: &[QId],
    use_sink: QId,
    use_span: Span,
    site: Option<UseId>,
    certified: bool,
    g: &mut Graph,
) {
    if g.over_limit() { return; }
    let why = EdgeWhy::Summary(solved.origin, use_span);
    let site_source = site.map(|s| g.use_site(s).source);
    for &(j, seed) in &solved.from_may_loop {
        // Net: `certified` is only true for a copy of an extern's summary,
        // whose sole seed is `ExternFn`; checking the kind ensures no other
        // seed is dropped on a certified copy.
        if certified && seed.kind == SeedKind::ExternFn {
            continue;
        }
        let through = site.zip(site_source).map(|(site, source)| {
            (source, EdgeWhy::Through { site, from: End::Loop, to: End::Slot(j as u32) })
        });
        g.edge_through(QId::MAY_LOOP, fresh[j], EdgeWhy::Seed(seed), through);
        if g.over_limit() { return; }
    }
    for &(i, j) in &solved.edges {
        let through = site.zip(site_source).map(|(site, source)| {
            (source, EdgeWhy::Through { site, from: End::Slot(i as u32), to: End::Slot(j as u32) })
        });
        g.edge_through(fresh[i], fresh[j], why, through);
        if g.over_limit() { return; }
    }
    for &i in &solved.to_must_finish {
        let through = site.zip(site_source).map(|(site, source)| {
            (source, EdgeWhy::Through { site, from: End::Slot(i as u32), to: End::MustFinish })
        });
        g.edge_through(fresh[i], use_sink, why, through);
        if g.over_limit() { return; }
    }
    for &(cap, j) in &solved.from_captured {
        let through = site.zip(site_source).map(|(site, source)| {
            (source, EdgeWhy::Through { site, from: End::Around(cap), to: End::Slot(j as u32) })
        });
        g.edge_through(cap, fresh[j], why, through);
        if g.over_limit() { return; }
    }
    for &(i, cap) in &solved.to_captured {
        let through = site.zip(site_source).map(|(site, source)| {
            (source, EdgeWhy::Through { site, from: End::Slot(i as u32), to: End::Around(cap) })
        });
        g.edge_through(fresh[i], cap, why, through);
        if g.over_limit() { return; }
    }
}

/// Build `(param_idx, kind)` pairs and `QArgs` for the quantified variables of
/// a declaration. When `row_sink` is `Some((sink, span))`, every
/// `Kind::EffectRow` variable's qualifier node gets an edge into `sink` (used
/// when checking an impl's method or a default body against its trait
/// declaration).
///
/// If `cg` passes its budget limit while allocating effect-row nodes, the loop
/// stops immediately and returns shortened parallel vectors; callers must
/// check `cg.over_limit()` before indexing or reading the result.
pub fn init_decl_params(
    param_kinds: &[Kind],
    row_sink: Option<(QId, Span)>,
    cg: &mut Graph,
) -> (Vec<(u32, Kind)>, QArgs) {
    let mut params = Vec::with_capacity(param_kinds.len());
    let mut nodes = Vec::with_capacity(param_kinds.len());
    let mut tys = Vec::with_capacity(param_kinds.len());
    for (i, &kind) in param_kinds.iter().enumerate() {
        let idx = i as u32;
        params.push((idx, kind));
        tys.push(Ty::Gen(idx));
        match kind {
            Kind::Type => nodes.push(QArg::Ty(QTy::param(idx, cg))),
            Kind::EffectRow => {
                let q = cg.fresh();
                if let Some((sink, span)) = row_sink {
                    cg.edge(q, sink, EdgeWhy::WrittenMark(span));
                }
                if cg.over_limit() { break; }
                nodes.push(QArg::EffectRow(
                    q,
                    Rc::new(ERow::new(Vec::new(), Some(idx))),
                ));
            }
            Kind::RecordRow => nodes.push(QArg::RecordRow(QRow {
                fields: BTreeMap::new(),
                tail: Some(idx),
            })),
        }
    }
    (params, QArgs { nodes: Rc::from(nodes), tys: Rc::from(tys) })
}

#[allow(clippy::too_many_arguments)]
fn finish_decl_summary(
    origin: SummaryOrigin,
    interface: QTy,
    goals: Vec<Goal>,
    params: Vec<(u32, Kind)>,
    own: QId,
    is_total: bool,
    sink: QId,
    mut cg: Graph,
    param_flow: &[Vec<ParamFlow>],
    seed_to_sink_kind: &'static str,
    line: usize,
) -> Result<(Summary, Option<Rc<Solved>>), Unsupported> {
    if cg.over_limit() {
        return Err(Unsupported::new("too_large", 1));
    }
    let slots = collect_interface_slots(&interface, &goals, 2, param_flow);
    let loops = LoopReach::of(&cg);
    if cg.over_limit() {
        return Err(Unsupported::new("too_large", 1));
    }
    let summary = solve_summary(
        origin,
        interface,
        goals,
        params,
        slots,
        own,
        is_total,
        |_| false,
        |q| q == sink,
        2,
        &loops,
        &cg,
    );
    if cg.over_limit() {
        return Err(Unsupported::new("too_large", 1));
    }
    // Inference refuses a written `total` combined with `Diverge`, so report
    // rather than assume if a seed reaches the declaration's sink.
    if loops.first_seed_to(sink).is_some() {
        return Err(Unsupported::new(seed_to_sink_kind, line));
    }
    let solved = if cg.recording_ways() {
        let sinks = NestedSinks::new(&[(None, sink)], cg.len() as usize);
        let slot_qs = vec![summary.slots.iter().map(|s| s.q).collect()];
        let id = cg.budget().next_solved_id();
        cg.release_solver_tables();
        Some(Rc::new(Solved { id, graph: cg, sinks, slots: slot_qs }))
    } else {
        None
    };
    Ok((summary, solved))
}

struct FnDeclSpec<'a> {
    origin: SummaryOrigin,
    scheme: &'a Scheme,
    param_kinds: &'a [Kind],
    param_tys: &'a [Ty],
    param_spans: Vec<Span>,
    ret_ty: &'a Ty,
    ret_span: Span,
    /// The effect row of the declared scheme.
    row_ty: &'a Ty,
    wparams: Vec<Option<&'a WrittenTy>>,
    wret: Option<&'a WrittenTy>,
    is_total: bool,
    /// Seed kind for `!is_total` when the written row does not name `Diverge`.
    non_total_seed: SeedKind,
    wrow: Option<&'a WrittenRow>,
    row_span: Span,
    gen_map: HashMap<Ty, u32>,
    source: SourceId,
    name_span: Span,
}

/// Read the qualified interface type of a declared callable (a library
/// function, a built-in, an `extern "C"` function, or a trait method) at
/// `decl_args`, holding its written marks and (when `total`) its own qualifier
/// against `sink`.
///
/// A `total` declaration with a closed row gets a fresh own qualifier with an
/// edge into `sink`, never `QId::FINISHES`: `Graph::edge` drops edges into
/// `FINISHES`, whereas fitting an impl's method or a default body into the
/// declared type needs its own qualifier to flow into `sink`. For a caller's
/// summary nothing flows into that node and the summary is unchanged.
fn read_fn_decl(
    r: &Resolved,
    t: &Typed,
    spec: &FnDeclSpec<'_>,
    decl_args: &QArgs,
    sink: QId,
    line: usize,
    cg: &mut Graph,
) -> Result<QTy, Unsupported> {
    let mut qparams = Vec::with_capacity(spec.param_tys.len());
    for ((pt, wp), &pspan) in spec
        .param_tys
        .iter()
        .zip(spec.wparams.iter())
        .zip(spec.param_spans.iter())
    {
        let mut ctx = QualCtx {
            r,
            t,
            gen_map: &spec.gen_map,
            must_finish: sink,
            source: spec.source,
            span: pspan,
            line,
            decl_args: Some(decl_args),
            from_two_decls: false,
        };
        qparams.push(qualify_ty(pt, *wp, &mut ctx, cg)?);
    }

    let qret = {
        let mut ctx = QualCtx {
            r,
            t,
            gen_map: &spec.gen_map,
            must_finish: sink,
            source: spec.source,
            span: spec.ret_span,
            line,
            decl_args: Some(decl_args),
            from_two_decls: false,
        };
        qualify_ty(spec.ret_ty, spec.wret, &mut ctx, cg)?
    };

    let (own, qrow) = {
        let mut ctx = QualCtx {
            r,
            t,
            gen_map: &spec.gen_map,
            must_finish: sink,
            source: spec.source,
            span: spec.row_span,
            line,
            decl_args: Some(decl_args),
            from_two_decls: false,
        };
        let qrow = Rc::new(qualify_effect_row(spec.row_ty, spec.wrow, &mut ctx, cg)?);
        let mark = classify_written_mark(spec.is_total, spec.wrow, true)
            .map_err(|kind| Unsupported::new(kind, line))?;
        let open_tail = match spec.wrow {
            Some(wr) => wr.tail.clone(),
            None => match spec.row_ty.row_parts().1 {
                Ty::RowEmpty => None,
                tail => Some(tail),
            },
        };
        let own = if !spec.is_total {
            let q = cg.fresh();
            let (kind, span) = if spec.wrow.is_some_and(|wr| wr.has_diverge) {
                (SeedKind::WrittenDiverge, spec.row_span)
            } else {
                (spec.non_total_seed, spec.name_span)
            };
            cg.seed(q, SeedInfo { kind, source: spec.source, span });
            if let Some(tail) = open_tail {
                let row_q = ctx.decl_effect_row(&tail)?.0;
                cg.edge_in(spec.source, row_q, q, EdgeWhy::Call(spec.row_span));
            }
            q
        } else if let Some(kind) = mark.seed {
            let q = cg.fresh();
            cg.seed(q, SeedInfo { kind, source: spec.source, span: spec.row_span });
            if mark.must_finish {
                cg.edge_in(spec.source, q, sink, EdgeWhy::WrittenMark(spec.row_span));
            }
            q
        } else if let Some(tail) = open_tail {
            ctx.decl_effect_row(&tail)?.0
        } else {
            let q = cg.fresh();
            let span = if spec.wrow.is_some() { spec.row_span } else { spec.name_span };
            cg.edge_in(spec.source, q, sink, EdgeWhy::WrittenMark(span));
            q
        };
        if cg.over_limit() { return Err(Unsupported::new("too_large", 1)); }
        (own, qrow)
    };

    Ok(QTy::fn_ty(qparams, qret, own, qrow))
}

/// Build the solved summary of a bodyless callable (a library function, a
/// built-in, an `extern "C"` function, or a trait method) from its declared
/// scheme and written marks.
fn build_fn_decl_summary(
    r: &Resolved,
    t: &Typed,
    spec: FnDeclSpec<'_>,
    line: usize,
    budget: Budget,
) -> Result<(Summary, Option<Rc<Solved>>), Unsupported> {
    let mut cg = Graph::with_budget(budget);
    cg.set_source(spec.source);
    let sink = cg.fresh();
    let (params, decl_args) = init_decl_params(spec.param_kinds, None, &mut cg);
    if cg.over_limit() { return Err(Unsupported::new("too_large", 1)); }
    let interface = read_fn_decl(r, t, &spec, &decl_args, sink, line, &mut cg)?;
    let own = match &interface {
        QTy::Fn(f) => f.own(),
        _ => unreachable!("read_fn_decl always returns QTy::Fn"),
    };
    let clause = Clause {
        scheme: Some(spec.scheme),
        written: &[],
        written_in_gen: false,
        body_vars: Vec::new(),
        source: Some(spec.source),
    };
    let mut goal_ctx = QualCtx {
        r,
        t,
        gen_map: &spec.gen_map,
        must_finish: sink,
        source: spec.source,
        span: spec.name_span,
        line,
        decl_args: Some(&decl_args),
        from_two_decls: false,
    };
    let goals = scheme_goals(&clause, &decl_args.tys, &mut goal_ctx, &mut cg)?.scheme;
    finish_decl_summary(
        spec.origin,
        interface,
        goals,
        params,
        own,
        spec.is_total,
        sink,
        cg,
        &t.param_flow,
        "decl_total_diverge",
        line,
    )
}

/// The declaration, resolved function scheme, and zonked parameter, return, and
/// row types of a bodyless top-level function, produced by [`fn_decl_head`] for
/// [`build_extern_fn_summary`] and [`build_lib_fn_summary`].
struct FnDeclHead<'a> {
    f: &'a crate::ast::FnDecl,
    sc: &'a crate::types::Scheme,
    param_tys: Vec<Ty>,
    ret_ty: Ty,
    row_ty: Ty,
}

/// Read the declaration, resolved function scheme, and parameter/return/row
/// types of a bodyless top-level function (`extern "C"` or library function),
/// checking that parameter arity matches the declaration.
fn fn_decl_head<'a>(
    r: &'a Resolved,
    t: &'a Typed,
    d: DefId,
    line: usize,
) -> Result<FnDeclHead<'a>, Unsupported> {
    let Some(f) = r.fn_decl(d) else {
        return Err(Unsupported::new("missing_fn_decl", line));
    };
    let Some(sc) = t.schemes.get(&d) else {
        return Err(Unsupported::new("missing_scheme", line));
    };
    // `schemes` and `generic_vars` are not resolved at the end of inference.
    let Ty::Fn(param_tys, ret_ty, row_ty) = zonk_ty(t, &sc.ty) else {
        return Err(Unsupported::new("non_fn_scheme", line));
    };
    if f.params.len() != param_tys.len() {
        return Err(Unsupported::new("callable_param_arity_mismatch", line));
    }
    Ok(FnDeclHead { f, sc, param_tys, ret_ty: *ret_ty, row_ty: *row_ty })
}

/// Build the solved summary of an `extern "C"` function from its declared
/// scheme, charging graph allocations against the pass's shared `budget`. An
/// extern has no Ker body and may run for ever unless its certified wrapper
/// calls it, so its own qualifier carries a [`SeedKind::ExternFn`] seed at its
/// declaration name. The C destructor named in `type T drop f` is trusted to
/// return (declaring the handle is its certificate), so dropping a foreign
/// handle adds no seed and a `total fn`, check, or certified wrapper may hold
/// a handle and let it go. Written types and rows are omitted because an `out`
/// parameter reshapes the scheme's parameter and return types, and externs
/// carry no function types or written marks.
pub fn build_extern_fn_summary(
    r: &Resolved,
    t: &Typed,
    d: DefId,
    line: usize,
    budget: Budget,
) -> Result<Summary, Unsupported> {
    build_extern_fn_summary_solved(r, t, d, line, budget).map(|(s, _)| s)
}

pub(crate) fn build_extern_fn_summary_solved(
    r: &Resolved,
    t: &Typed,
    d: DefId,
    line: usize,
    budget: Budget,
) -> Result<(Summary, Option<Rc<Solved>>), Unsupported> {
    let di = r.def(d);
    let head = fn_decl_head(r, t, d, line)?;
    let f = head.f;
    let param_spans = f.params.iter().map(|p| p.span).collect();
    let ret_span = f.ret.as_ref().map_or(f.name_span, |te| te.span());
    let row_span = f.row.as_ref().map_or(f.name_span, |rw| rw.span);
    build_fn_decl_summary(
        r,
        t,
        FnDeclSpec {
            origin: SummaryOrigin::Def(d),
            scheme: head.sc,
            param_kinds: &head.sc.kinds,
            param_tys: &head.param_tys,
            param_spans,
            ret_ty: &head.ret_ty,
            ret_span,
            row_ty: &head.row_ty,
            wparams: vec![None; head.param_tys.len()],
            wret: None,
            is_total: false,
            non_total_seed: SeedKind::ExternFn,
            wrow: None,
            row_span,
            gen_map: HashMap::new(),
            source: di.source,
            name_span: f.name_span,
        },
        line,
        budget,
    )
}

/// Build the solved summary of a library function from its declared signature
/// without walking its body.
pub fn build_lib_fn_summary(
    r: &Resolved,
    t: &Typed,
    d: DefId,
    line: usize,
) -> Result<Summary, Unsupported> {
    build_lib_fn_summary_solved(r, t, d, line, Budget::unbounded()).map(|(s, _)| s)
}

/// Build the solved summary of a library function from its declared signature
/// without walking its body, charging allocations against the pass's shared
/// `budget`.
pub(crate) fn build_lib_fn_summary_solved(
    r: &Resolved,
    t: &Typed,
    d: DefId,
    line: usize,
    budget: Budget,
) -> Result<(Summary, Option<Rc<Solved>>), Unsupported> {
    let di = r.def(d);
    let head = fn_decl_head(r, t, d, line)?;
    let f = head.f;
    // Net: no standard-library module declares an `extern "C"` block; if one
    // did, this hands it to `build_extern_fn_summary` so it is summarized like
    // any other extern.
    if f.ext.is_some() {
        return build_extern_fn_summary_solved(r, t, d, line, budget);
    }

    let mut gen_map = HashMap::new();
    if let Some(vs) = t.generic_vars.get(&d) {
        for (i, v) in zonk_tys(t, vs).into_iter().enumerate() {
            gen_map.insert(v, i as u32);
        }
    }

    let mut wparams = Vec::with_capacity(f.params.len());
    let mut param_spans = Vec::with_capacity(f.params.len());
    for p in &f.params {
        let wp = match &p.ty {
            Some(_) => Some(
                t.written_types
                    .get(&WrittenKey::Param(p.id))
                    .ok_or_else(|| Unsupported::new("missing_written_type", line))?,
            ),
            None => None,
        };
        wparams.push(wp);
        param_spans.push(p.span);
    }

    let (wret, ret_span) = match &f.ret {
        Some(te) => {
            let wr = t
                .written_types
                .get(&WrittenKey::FnRet(f.id))
                .ok_or_else(|| Unsupported::new("missing_written_type", line))?;
            (Some(wr), te.span())
        }
        None => (None, f.name_span),
    };

    let (wrow, row_span) = match &f.row {
        Some(rw) => {
            let wr = t
                .written_rows
                .get(&WrittenKey::FnRow(f.id))
                .ok_or_else(|| Unsupported::new("missing_written_row", line))?;
            (Some(wr), rw.span)
        }
        None => (None, f.name_span),
    };

    let is_total = r.must_finish(f).is_some();
    if !is_total && split_default_helper_name(&di.name).is_some() {
        // No program gets here: the standard library has no default parameters
        // or fields, so this net guards against a non-total library default
        // helper whose body is not walked here.
        return Err(Unsupported::new("library_default_helper", line));
    }
    build_fn_decl_summary(
        r,
        t,
        FnDeclSpec {
            origin: SummaryOrigin::Def(d),
            scheme: head.sc,
            param_kinds: &head.sc.kinds,
            param_tys: &head.param_tys,
            param_spans,
            ret_ty: &head.ret_ty,
            ret_span,
            row_ty: &head.row_ty,
            wparams,
            wret,
            is_total,
            non_total_seed: SeedKind::PubFn,
            wrow,
            row_span,
            gen_map,
            source: di.source,
            name_span: f.name_span,
        },
        line,
        budget,
    )
}

/// How a specially checked built-in handles its callback argument, if any.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallbackBuiltin {
    /// Runs its last parameter during the call, returns its result, and
    /// propagates its non-instanced effect labels (`tensor::sized`,
    /// `refine_shape`, `window`; `fs::open_read_dir`, `open_write_dir`;
    /// `device::open`).
    RunLastInCall,
    /// Runs its first parameter during the call (`ad::jvp`, `ad::vjp`), without
    /// linking the callback's effect row because lowering refuses outer effects
    /// on differentiated functions.
    RunFirstInCall,
    /// Returns a function whose execution counts as running parameter `usize`
    /// (`ad::grad`, `ad::value_and_grad` for `0`; `device::compile` for `1`),
    /// without linking the callback's effect row because lowering and kernel
    /// checks refuse outer effects on differentiated or compiled functions.
    RunInResult(usize),
    /// Runs no callback and returns its sole argument unchanged
    /// (`ad::stop_gradient`).
    Identity,
    /// Runs no Ker callback (`device::to_device`, `to_host`, `sync`, `info`;
    /// `ffi::close`).
    NoCallback,
}

/// Look up the callback rule for built-in `bf`, if it is handled from its
/// recorded use type rather than a declared summary.
pub fn callback_builtin(bf: &BuiltinFn) -> Option<CallbackBuiltin> {
    match (bf.module?, bf.name) {
        ("tensor", "sized" | "refine_shape" | "window")
        | ("fs", "open_read_dir" | "open_write_dir")
        | ("device", "open") => Some(CallbackBuiltin::RunLastInCall),
        ("ad", "jvp" | "vjp") => Some(CallbackBuiltin::RunFirstInCall),
        ("ad", "grad" | "value_and_grad") => Some(CallbackBuiltin::RunInResult(0)),
        ("device", "compile") => Some(CallbackBuiltin::RunInResult(1)),
        ("ad", "stop_gradient") => Some(CallbackBuiltin::Identity),
        ("device", "to_device" | "to_host" | "sync" | "info") | ("ffi", "close") => {
            Some(CallbackBuiltin::NoCallback)
        }
        _ => None,
    }
}

/// Whether built-in `bf` with declared type `ty` belongs to a callback-checked
/// module (`ad`, `device`, `ffi`, `fs`, or a public `tensor` built-in taking a
/// function parameter) and must have an entry in [`callback_builtin`] instead
/// of falling back to an ordinary declaration.
pub fn requires_callback_entry(bf: &BuiltinFn, ty: &Ty) -> bool {
    match bf.module {
        Some("ad" | "device" | "ffi" | "fs") => true,
        Some("tensor") if !bf.name.starts_with("__") => {
            let mut has_fn = false;
            if let Ty::Fn(ps, _, _) = ty {
                for p in ps {
                    p.walk(&mut |t| has_fn |= matches!(t, Ty::Fn(..)));
                }
            }
            has_fn
        }
        _ => false,
    }
}

/// Build the solved summary of an ordinary built-in function from its
/// recorded scheme (`Typed.builtin_schemes`) and written marks
/// (`Typed.written_builtins`). Built-ins handled by [`callback_builtin`], and
/// unlisted built-ins in their modules, report `callback_builtin`.
pub fn build_builtin_summary(
    r: &Resolved,
    t: &Typed,
    b: BuiltinId,
    line: usize,
) -> Result<Summary, Unsupported> {
    build_builtin_summary_solved(r, t, b, line, Budget::unbounded()).map(|(s, _)| s)
}

/// Build the solved summary of an ordinary built-in function from its recorded
/// scheme and written marks, charging allocations against the pass's shared
/// `budget`.
pub(crate) fn build_builtin_summary_solved(
    r: &Resolved,
    t: &Typed,
    b: BuiltinId,
    line: usize,
    budget: Budget,
) -> Result<(Summary, Option<Rc<Solved>>), Unsupported> {
    let Some(bf) = r.builtins.get(b.index()) else {
        return Err(Unsupported::new("missing_builtin", line));
    };
    // A private built-in is the library's own plumbing: its declared type
    // need not say where a value it is given ends up. Only the prelude can
    // name it, because `std` does not export its module, and the library
    // function in front of it carries the declaration.
    if bf.module == Some(STD_PRIVATE_SUB) {
        return Err(Unsupported::new("private_builtin", line));
    }
    let Some(wty) = t.written_builtins.get(b.index()) else {
        return Err(Unsupported::new("missing_written_type", line));
    };
    let Some(sc) = t.builtin_schemes.get(b.index()) else {
        return Err(Unsupported::new("missing_builtin_scheme", line));
    };
    if requires_callback_entry(bf, &sc.ty) {
        return Err(Unsupported::new("callback_builtin", line));
    }
    let WrittenTy::Fn { params: wparams, ret: wret, is_total, row: wrow } = wty else {
        return Err(Unsupported::new("builtin_non_fn", line));
    };
    let (param_tys, ret_ty, row_ty) = match &sc.ty {
        Ty::Fn(ps, rt, row) => (ps.as_slice(), rt.as_ref(), row.as_ref()),
        _ => return Err(Unsupported::new("builtin_non_fn", line)),
    };
    if wparams.len() != param_tys.len() {
        return Err(Unsupported::new("callable_param_arity_mismatch", line));
    }
    build_fn_decl_summary(
        r,
        t,
        FnDeclSpec {
            origin: SummaryOrigin::Value(ValueRef::Builtin(b)),
            scheme: sc,
            param_kinds: &sc.kinds,
            param_tys,
            param_spans: vec![Span::DUMMY; param_tys.len()],
            ret_ty,
            ret_span: Span::DUMMY,
            row_ty,
            wparams: wparams.iter().map(Some).collect(),
            wret: Some(wret.as_ref()),
            is_total: *is_total,
            non_total_seed: SeedKind::PubFn,
            wrow: wrow.as_ref(),
            row_span: Span::DUMMY,
            gen_map: HashMap::new(),
            source: r.modules[r.std_module].source,
            name_span: Span::DUMMY,
        },
        line,
        budget,
    )
}

/// Build the solved summary of a constructor with fields from its declared
/// field types (`declared_field`), charging allocations against the pass's
/// shared `budget`.
pub fn build_ctor_summary(
    r: &Resolved,
    t: &Typed,
    ctor: CtorId,
    line: usize,
    budget: Budget,
) -> Result<Summary, Unsupported> {
    build_ctor_summary_solved(r, t, ctor, line, budget).map(|(s, _)| s)
}

pub(crate) fn build_ctor_summary_solved(
    r: &Resolved,
    t: &Typed,
    ctor: CtorId,
    line: usize,
    budget: Budget,
) -> Result<(Summary, Option<Rc<Solved>>), Unsupported> {
    let ci = r.ctor(ctor);
    let ti = r.ty(ci.type_id);
    let mut cg = Graph::with_budget(budget);
    cg.set_source(r.modules[ti.module].source);
    let sink = cg.fresh();
    let (params, decl_args) = init_decl_params(&ti.param_kinds, None, &mut cg);
    if cg.over_limit() { return Err(Unsupported::new("too_large", 1)); }

    let empty_gen = HashMap::new();
    let ctx = QualCtx {
        r,
        t,
        gen_map: &empty_gen,
        must_finish: sink,
        source: r.modules[ti.module].source,
        span: ci.span,
        line,
        decl_args: None,
        from_two_decls: false,
    };
    let mut qfields = Vec::with_capacity(ci.fields.len());
    for fi in 0..ci.fields.len() {
        qfields.push(declared_field(ctor, fi, &decl_args, &ctx, &mut cg)?);
    }

    let interface = QTy::fn_ty(
        qfields,
        QTy::con(TyCon::Adt(ci.type_id), decl_args, &mut cg),
        QId::FINISHES,
        Rc::new(ERow::default()),
    );
    finish_decl_summary(
        SummaryOrigin::Value(ValueRef::Ctor(ctor)),
        interface,
        Vec::new(),
        params,
        QId::FINISHES,
        true,
        sink,
        cg,
        &t.param_flow,
        "ctor_decl_total_diverge",
        line,
    )
}

/// Build the solved summary of an effect operation from its declared scheme
/// (`Typed.op_schemes`) and written marks (`Typed.written_ops`), charging
/// allocations against the pass's shared `budget`. Its own qualifier finishes:
/// performing adds no loop to the performer. Its effect row carries one label
/// for the effect when the effect has parameters.
pub fn build_op_summary(
    r: &Resolved,
    t: &Typed,
    op: OpId,
    line: usize,
    budget: Budget,
) -> Result<Summary, Unsupported> {
    build_op_summary_solved(r, t, op, line, budget).map(|(s, _)| s)
}

pub(crate) fn build_op_summary_solved(
    r: &Resolved,
    t: &Typed,
    op: OpId,
    line: usize,
    budget: Budget,
) -> Result<(Summary, Option<Rc<Solved>>), Unsupported> {
    let op_info = r.op(op);
    let eff = r.effect(op_info.effect);
    let Some(sc) = t.op_schemes.get(op.index()) else {
        return Err(Unsupported::new("missing_op_scheme", line));
    };
    let mut cg = Graph::with_budget(budget);
    cg.set_source(r.modules[eff.module].source);
    let sink = cg.fresh();
    let (params, decl_args) = init_decl_params(&sc.kinds, None, &mut cg);
    if cg.over_limit() { return Err(Unsupported::new("too_large", 1)); }

    let empty_gen = HashMap::new();
    let ctx = QualCtx {
        r,
        t,
        gen_map: &empty_gen,
        must_finish: sink,
        source: r.modules[eff.module].source,
        span: op_info.sig.name_span,
        line,
        decl_args: None,
        from_two_decls: false,
    };
    let mut qparams = Vec::with_capacity(op_info.sig.params.len());
    for i in 0..op_info.sig.params.len() {
        qparams.push(declared_op_type(op, OpSlot::Operand(i), &decl_args, &ctx, &mut cg)?);
    }
    let qret = declared_op_type(op, OpSlot::Result, &decl_args, &ctx, &mut cg)?;

    let np = eff.param_kinds.len();
    let row = if np == 0 {
        Rc::new(ERow::default())
    } else {
        let label_args = QArgs {
            nodes: Rc::from(&decl_args.nodes[..np]),
            tys: Rc::from(&decl_args.tys[..np]),
        };
        Rc::new(ERow::new(vec![ELabel { effect: op_info.effect, args: label_args }], None))
    };
    let interface = QTy::fn_ty(qparams, qret, QId::FINISHES, row);
    finish_decl_summary(
        SummaryOrigin::Value(ValueRef::Op(op)),
        interface,
        Vec::new(),
        params,
        QId::FINISHES,
        true,
        sink,
        cg,
        &t.param_flow,
        "op_decl_total_diverge",
        line,
    )
}

fn method_decl_spec<'a>(
    r: &'a Resolved,
    t: &'a Typed,
    tr: TraitId,
    mi: u32,
    line: usize,
) -> Result<FnDeclSpec<'a>, Unsupported> {
    let ti = r.trait_(tr);
    let Some(m) = ti.methods.get(mi as usize) else {
        return Err(Unsupported::new("missing_trait_method", line));
    };
    let Some(sc) = t.method_schemes.get(&(tr, mi)) else {
        return Err(Unsupported::new("missing_method_scheme", line));
    };
    let Some(wm) = t.written_methods.get(&(tr, mi)) else {
        return Err(Unsupported::new("missing_written_type", line));
    };
    let (param_tys, ret_ty, row_ty) = match &sc.ty {
        Ty::Fn(ps, rt, row) => (ps.as_slice(), rt.as_ref(), row.as_ref()),
        _ => return Err(Unsupported::new("non_fn_scheme", line)),
    };
    if wm.params.len() != param_tys.len() || m.params.len() != param_tys.len() {
        return Err(Unsupported::new("callable_param_arity_mismatch", line));
    }
    let param_spans = m.params.iter().map(|(_, te)| te.span()).collect();
    let row_span = m.row.as_ref().map_or(m.name_span, |rw| rw.span);
    Ok(FnDeclSpec {
        origin: SummaryOrigin::Value(ValueRef::Method(tr, mi)),
        scheme: sc,
        param_kinds: &sc.kinds,
        param_tys,
        param_spans,
        ret_ty,
        ret_span: m.ret.span(),
        row_ty,
        wparams: wm.params.iter().map(Some).collect(),
        wret: Some(&wm.ret),
        is_total: m.is_total,
        non_total_seed: SeedKind::TraitMethod,
        wrow: wm.row.as_ref(),
        row_span,
        gen_map: HashMap::new(),
        source: r.modules[ti.module].source,
        name_span: m.name_span,
    })
}

/// Read the declared type of trait method `(tr, mi)` at `decl_args`, holding
/// its written marks and (when `total`) its own qualifier against `sink`.
#[allow(clippy::too_many_arguments)]
pub fn read_method_decl(
    r: &Resolved,
    t: &Typed,
    tr: TraitId,
    mi: u32,
    decl_args: &QArgs,
    sink: QId,
    line: usize,
    cg: &mut Graph,
) -> Result<QTy, Unsupported> {
    let spec = method_decl_spec(r, t, tr, mi, line)?;
    read_fn_decl(r, t, &spec, decl_args, sink, line, cg)
}

/// Build the solved summary of a trait method from its declared scheme
/// (`Typed.method_schemes`) and written marks (`Typed.written_methods`).
/// A method that is not `total` carries a `TraitMethod` seed on its own
/// qualifier (or `WrittenDiverge` if its row names `Diverge`).
pub fn build_method_summary(
    r: &Resolved,
    t: &Typed,
    tr: TraitId,
    mi: u32,
    line: usize,
) -> Result<Summary, Unsupported> {
    build_method_summary_solved(r, t, tr, mi, line, Budget::unbounded()).map(|(s, _)| s)
}

/// Build the solved summary of a trait method from its declared scheme and
/// written marks, charging allocations against the pass's shared `budget`.
pub(crate) fn build_method_summary_solved(
    r: &Resolved,
    t: &Typed,
    tr: TraitId,
    mi: u32,
    line: usize,
    budget: Budget,
) -> Result<(Summary, Option<Rc<Solved>>), Unsupported> {
    let spec = method_decl_spec(r, t, tr, mi, line)?;
    build_fn_decl_summary(r, t, spec, line, budget)
}

/// Instantiate a finalized [`Summary`] from an earlier group at a use site by
/// allocating its copy and immediately applying its edges. Returns the
/// instantiated type together with the copy's own instantiated [`Goal`]s. When
/// `certified` is true (a verified wrapper's direct call of its certified
/// `extern "C"` function), the extern's `ExternFn` seed is omitted on this
/// copy.
pub fn instantiate_summary(
    summary: &Summary,
    inst_args: &[Ty],
    use_span: Span,
    certified: bool,
    ctx: &mut QualCtx<'_>,
    g: &mut Graph,
) -> Result<(QTy, Vec<Goal>), Unsupported> {
    let (qty, fresh, copy_goals) = allocate_copy(
        &summary.interface,
        &summary.goals,
        &summary.slots,
        &summary.params,
        inst_args,
        ctx,
        g,
    )?;
    let site = if g.recording_ways() {
        let callee = match summary.solved.origin {
            SummaryOrigin::Def(d) => Callee::Earlier(ValueRef::Def(d)),
            SummaryOrigin::Value(v) => Callee::Earlier(v),
            SummaryOrigin::Local(_) => unreachable!("an earlier summary is never local"),
        };
        Some(g.add_use(UseSite { callee, source: ctx.source, span: use_span }))
    } else {
        None
    };
    apply_summary_edges(&summary.solved, &fresh, ctx.must_finish, use_span, site, certified, g);
    Ok((qty, copy_goals))
}
