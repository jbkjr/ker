//! Solved function summaries for top-level definitions, local `fn`s, and
//! lambdas.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::ids::{BuiltinId, CtorId, DefId};
use crate::infer::{ParamFlow, Typed, WrittenKey, WrittenRow, WrittenTy};
use crate::resolve::{BuiltinFn, Resolved, ValueRef, DEFAULT_PREFIX, STD_PRIVATE_SUB};
use crate::span::{SourceId, Span};
use crate::types::{Kind, Ty, TyCon};

use super::graph::{BfsTree, EdgeWhy, Graph, QId, SeedInfo, SeedKind, StampBfs, SummaryOrigin};
use super::qty::{
    check_effect_row_ty, classify_written_mark, declared_field, qualify_ty, qualify_type_args,
    zonk_ty, zonk_tys, Dir, QArg, QRow, QTy, QualCtx,
};
use super::Unsupported;

/// One interface qualifier slot of a callable summary, recording whether the
/// interface gives it out, takes it in, or both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slot {
    pub q: QId,
    pub gives: bool,
    pub takes: bool,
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
    /// Quantified `(param_idx, kind)` pairs owned by this callable, in
    /// instantiation argument order.
    pub params: Vec<(u32, Kind)>,
    /// Unique `QId`s owned by this callable's interface (`>= mark`), each with
    /// whether the interface gives it out, takes it in, or both.
    pub slots: Vec<Slot>,
    /// Solved reachability edges over `slots`.
    pub solved: SummaryEdges,
}

/// Collect unique [`Slot`] entries from `interface` whose node id is at least
/// `mark` (excluding `FINISHES` and `MAY_LOOP`). A node met more than once
/// gets the union of its `gives` and `takes` flags.
pub fn collect_interface_slots(
    interface: &QTy,
    mark: u32,
    param_flow: &[Vec<ParamFlow>],
) -> Vec<Slot> {
    let mut raw = Vec::new();
    interface.collect_slots(Dir::Forward, param_flow, &mut raw);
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

/// Solve the summary edges of a callable from the current constraint graph.
///
/// - `from_may_loop` records slots with `gives` (outputs and two-way slots),
///   skipping the own slot of a `total` callable.
/// - `edges` and `to_must_finish` record full reachability from each interface
///   slot, including paths through captured outer nodes. `to_must_finish`
///   records slots with `takes` reaching any sink in `nested_sinks` (the
///   callable's own sink and every sink nested inside it).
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
    slots: &[Slot],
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
    for (j, slot) in slots.iter().enumerate() {
        if !slot.gives {
            continue;
        }
        if is_total && slot.q == own {
            continue;
        }
        if let Some(seed) = may_loop_bfs.first_seed_to(slot.q) {
            from_may_loop.push((j, seed));
        }
    }

    let is_captured = |u: QId| u.0 >= 2 && u.0 < mark;

    let mut edges = Vec::new();
    let mut to_must_finish = Vec::new();
    let mut to_captured = Vec::new();
    for (i, slot) in slots.iter().enumerate() {
        scratch.run_forward(g, slot.q, is_captured);
        for &u in scratch.stopped() {
            to_captured.push((i, u));
        }
        scratch.continue_forward(g);
        for (j, dst) in slots.iter().enumerate() {
            if i != j && scratch.reached(dst.q) {
                edges.push((i, j));
            }
        }
        if slot.takes && nested_sinks.iter().any(|&sink| scratch.reached(sink)) {
            to_must_finish.push(i);
        }
    }

    let mut from_captured = Vec::new();
    if mark > 2 && !slots.is_empty() {
        let rev = rev.expect("reverse adjacency required when mark > 2");
        for (j, dst) in slots.iter().enumerate() {
            let only_handed_in = is_total && dst.q == own;
            scratch.run_reverse(rev, dst.q, |u| {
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
    slots: Vec<Slot>,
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
/// `Kind::Type` and `Kind::RecordRow` arguments once, and return
/// `(instantiated_qty, fresh_slots)`.
pub fn allocate_copy(
    interface: &QTy,
    slots: &[Slot],
    params: &[(u32, Kind)],
    inst_args: &[Ty],
    ctx: &mut QualCtx<'_>,
    g: &mut Graph,
) -> Result<(QTy, Vec<QId>), Unsupported> {
    let ty_args = qualify_type_args(params, inst_args, ctx, g)?;

    let fresh: Vec<QId> = slots.iter().map(|_| g.fresh()).collect();
    let mut slot_map = HashMap::with_capacity(slots.len());
    for (slot, &new_q) in slots.iter().zip(&fresh) {
        slot_map.insert(slot.q, new_q);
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

fn init_decl_params(param_kinds: &[Kind], cg: &mut Graph) -> (Vec<(u32, Kind)>, Vec<QArg>) {
    let mut params = Vec::with_capacity(param_kinds.len());
    let mut decl_args = Vec::with_capacity(param_kinds.len());
    for (i, &kind) in param_kinds.iter().enumerate() {
        params.push((i as u32, kind));
        match kind {
            Kind::Type => decl_args.push(QArg::Ty(QTy::Param(i as u32))),
            Kind::EffectRow => decl_args.push(QArg::EffectRow(cg.fresh())),
            Kind::RecordRow => decl_args.push(QArg::RecordRow(QRow {
                fields: BTreeMap::new(),
                tail: Some(i as u32),
            })),
        }
    }
    (params, decl_args)
}

#[allow(clippy::too_many_arguments)]
fn finish_decl_summary(
    origin: SummaryOrigin,
    interface: QTy,
    params: Vec<(u32, Kind)>,
    own: QId,
    is_total: bool,
    sink: QId,
    cg: &Graph,
    param_flow: &[Vec<ParamFlow>],
    seed_to_sink_kind: &'static str,
    line: usize,
) -> Result<Summary, Unsupported> {
    let slots = collect_interface_slots(&interface, 2, param_flow);
    let may_loop_bfs = cg.bfs_from(QId::MAY_LOOP);
    let empty_handed = HashSet::new();
    let mut scratch = StampBfs::new(cg.len() as usize);
    let summary = solve_summary(
        origin,
        interface,
        params,
        slots,
        own,
        is_total,
        &empty_handed,
        &[sink],
        2,
        &may_loop_bfs,
        None,
        cg,
        &mut scratch,
    );
    // Inference refuses a written `total` combined with `Diverge`, so report
    // rather than assume if a seed reaches the declaration's sink.
    if may_loop_bfs.first_seed_to(sink).is_some() {
        return Err(Unsupported::new(seed_to_sink_kind, line));
    }
    Ok(summary)
}

struct FnDeclSpec<'a> {
    origin: SummaryOrigin,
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
    wrow: Option<&'a WrittenRow>,
    row_span: Span,
    gen_map: HashMap<Ty, u32>,
    source: SourceId,
    name_span: Span,
}

/// Build the solved summary of a bodyless function (a library function or a
/// built-in) from its declared scheme and written marks.
fn build_fn_decl_summary(
    r: &Resolved,
    t: &Typed,
    spec: FnDeclSpec<'_>,
    line: usize,
) -> Result<Summary, Unsupported> {
    let mut cg = Graph::new();
    let sink = cg.fresh();
    let (params, decl_args) = init_decl_params(spec.param_kinds, &mut cg);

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
            decl_args: Some(&decl_args),
        };
        qparams.push(qualify_ty(pt, *wp, &mut ctx, &mut cg)?);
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
            decl_args: Some(&decl_args),
        };
        qualify_ty(spec.ret_ty, spec.wret, &mut ctx, &mut cg)?
    };

    let own = {
        let ctx = QualCtx {
            r,
            t,
            gen_map: &spec.gen_map,
            must_finish: sink,
            source: spec.source,
            span: spec.row_span,
            line,
            decl_args: Some(&decl_args),
        };
        // The declaration's whole row, written or inferred.
        check_effect_row_ty(r, spec.row_ty, line)?;
        let mark = classify_written_mark(spec.is_total, spec.wrow, true)
            .map_err(|kind| Unsupported::new(kind, line))?;
        if !spec.is_total {
            let q = cg.fresh();
            let (kind, span) = if spec.wrow.is_some_and(|wr| wr.has_diverge) {
                (SeedKind::WrittenDiverge, spec.row_span)
            } else {
                (SeedKind::PubFn, spec.name_span)
            };
            cg.seed(q, SeedInfo { kind, source: spec.source, span });
            q
        } else if let Some(kind) = mark.seed {
            let q = cg.fresh();
            cg.seed(q, SeedInfo { kind, source: spec.source, span: spec.row_span });
            if mark.must_finish {
                cg.edge(q, sink, EdgeWhy::WrittenMark(spec.row_span));
            }
            q
        } else if mark.is_open {
            ctx.decl_effect_row(spec.wrow.and_then(|wr| wr.tail.as_ref()))?
        } else if spec.wrow.is_some() {
            QId::FINISHES
        } else {
            // No written row: the declaration has the row inference gave it.
            // An open one ends in one of the declaration's own effect-row
            // parameters, and the function runs what that parameter stands for.
            match spec.row_ty.row_parts().1 {
                Ty::RowEmpty => QId::FINISHES,
                tail => ctx.decl_effect_row(Some(&tail))?,
            }
        }
    };

    let interface = QTy::Fn { params: qparams, ret: Box::new(qret), own };
    finish_decl_summary(
        spec.origin,
        interface,
        params,
        own,
        spec.is_total,
        sink,
        &cg,
        &t.param_flow,
        "decl_total_diverge",
        line,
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
    let di = r.def(d);
    if di.name.starts_with(DEFAULT_PREFIX) {
        return Err(Unsupported::new("default_param", line));
    }
    let Some(f) = r.fn_decl(d) else {
        return Err(Unsupported::new("missing_fn_decl", line));
    };
    if f.ext.is_some() {
        return Err(Unsupported::new("extern_fn", line));
    }
    for p in &f.params {
        if p.default.is_some() {
            return Err(Unsupported::new("default_param", line));
        }
    }
    let Some(sc) = t.schemes.get(&d) else {
        return Err(Unsupported::new("missing_scheme", line));
    };
    // `schemes` and `generic_vars` are not resolved at the end of inference.
    let sc_ty = zonk_ty(t, &sc.ty);
    let (param_tys, ret_ty, row_ty) = match &sc_ty {
        Ty::Fn(ps, rt, row) => (ps.as_slice(), rt.as_ref(), row.as_ref()),
        _ => return Err(Unsupported::new("non_fn_scheme", line)),
    };
    if f.params.len() != param_tys.len() {
        return Err(Unsupported::new("callable_param_arity_mismatch", line));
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
    build_fn_decl_summary(
        r,
        t,
        FnDeclSpec {
            origin: SummaryOrigin::Def(d),
            param_kinds: &sc.kinds,
            param_tys,
            param_spans,
            ret_ty,
            ret_span,
            row_ty,
            wparams,
            wret,
            is_total,
            wrow,
            row_span,
            gen_map,
            source: di.source,
            name_span: f.name_span,
        },
        line,
    )
}

/// Whether built-in `bf` is a specially checked scoped or domain-specific
/// built-in whose termination rule is deferred (`callback_builtin`).
pub fn is_special_builtin(bf: &BuiltinFn) -> bool {
    matches!(
        (bf.module, bf.name),
        (Some("fs"), "open_read_dir" | "open_write_dir")
            | (Some("device"), _)
            | (Some("ad"), _)
            | (Some("tensor"), "sized" | "refine_shape" | "window")
            | (Some("ffi"), "close")
    )
}

/// Build the solved summary of an ordinary built-in function from its
/// recorded scheme (`Typed.builtin_schemes`) and written marks
/// (`Typed.written_builtins`). Specially checked built-ins report
/// `callback_builtin`.
pub fn build_builtin_summary(
    r: &Resolved,
    t: &Typed,
    b: BuiltinId,
    line: usize,
) -> Result<Summary, Unsupported> {
    let Some(bf) = r.builtins.get(b.index()) else {
        return Err(Unsupported::new("missing_builtin", line));
    };
    if is_special_builtin(bf) {
        return Err(Unsupported::new("callback_builtin", line));
    }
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
            param_kinds: &sc.kinds,
            param_tys,
            param_spans: vec![Span::DUMMY; param_tys.len()],
            ret_ty,
            ret_span: Span::DUMMY,
            row_ty,
            wparams: wparams.iter().map(Some).collect(),
            wret: Some(wret.as_ref()),
            is_total: *is_total,
            wrow: wrow.as_ref(),
            row_span: Span::DUMMY,
            gen_map: HashMap::new(),
            source: r.modules[r.std_module].source,
            name_span: Span::DUMMY,
        },
        line,
    )
}

/// Build the solved summary of a constructor with fields from its declared
/// field types (`declared_field`).
pub fn build_ctor_summary(
    r: &Resolved,
    t: &Typed,
    ctor: CtorId,
    line: usize,
) -> Result<Summary, Unsupported> {
    let ci = r.ctor(ctor);
    let ti = r.ty(ci.type_id);
    let mut cg = Graph::new();
    let sink = cg.fresh();
    let (params, decl_args) = init_decl_params(&ti.param_kinds, &mut cg);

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
    };
    let mut qfields = Vec::with_capacity(ci.fields.len());
    for fi in 0..ci.fields.len() {
        qfields.push(declared_field(ctor, fi, &decl_args, &ctx, &mut cg)?);
    }

    let interface = QTy::Fn {
        params: qfields,
        ret: Box::new(QTy::Con { con: TyCon::Adt(ci.type_id), args: decl_args }),
        own: QId::FINISHES,
    };
    finish_decl_summary(
        SummaryOrigin::Value(ValueRef::Ctor(ctor)),
        interface,
        params,
        QId::FINISHES,
        true,
        sink,
        &cg,
        &t.param_flow,
        "ctor_decl_total_diverge",
        line,
    )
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
