//! AST walk and shared callable analysis for the termination pass.
//!
//! Top-level `fn`, local `fn`, `let`-bound lambda, anonymous lambda, the rest
//! of a `with` statement, and the operation clauses and `return` clause of a
//! `handle` all go through the same preparation, body walk, and group-level
//! summary closure. Each is judged by itself except a clause of a `handle`,
//! whose marks belong to the function around it. Every match over
//! `ExprKind`, `Stmt`, and `PatKind` is exhaustive with no wildcard arm so
//! every unhandled construct reports an explicit `Unsupported`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::rc::Rc;

use crate::ast::*;
use crate::ids::{BuiltinId, CtorId, DefId, OpId, TypeId};
use crate::infer::{LoopOwner, LoopSite, ParamFlow, Target, Typed, WrittenKey, WrittenTy};
use crate::resolve::{DefKind, LocalId, Res, Resolved, UseAt, ValueRef};
use crate::span::{SourceId, SourceMap, Span};
use crate::types::{field_label, Kind, Ty, TyCon};

use super::graph::{EdgeWhy, Graph, HandlerPart, QId, SeedInfo, SeedKind, SummaryOrigin};
use super::qty::{
    classify_written_mark, declared_field, declared_op_type, qualify_args, qualify_effect_row,
    qualify_ty, qualify_type_args, zonk_ty, zonk_tys, Dir, ELabel, ERow, OpSlot, QArg, QArgs,
    QRow, QTy, QualCtx, UseArgs,
};
use super::sub::{link_effect_row, sub, sub_label_args, RowIndex};
use super::summary::{
    allocate_copy, apply_summary, build_builtin_summary, build_ctor_summary, build_lib_fn_summary,
    build_op_summary, collect_interface_slots, copy_with, instantiate_summary, Slot, Summary,
};
use super::{is_library_def, Unsupported};

/// Index of a callable record inside one SCC's [`GroupState`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CallableId(pub usize);

/// Recorded callable in the current recursive group (top-level `fn`, local
/// `fn`, `let`-bound lambda, anonymous lambda, rest of a `with`, or operation
/// or `return` clause of a `handle`).
pub struct CallableRecord {
    pub id: CallableId,
    pub origin: SummaryOrigin,
    pub name: String,
    pub name_span: Span,
    pub source: SourceId,
    pub is_total: bool,
    pub interface: QTy,
    /// Unique interface qualifier slots (`>= mark`), with `gives` and `takes` flags.
    pub slots: Vec<Slot>,
    pub own: QId,
    pub sink: QId,
    pub mark: u32,
    pub own_params: Vec<(u32, Kind)>,
    pub parent: Option<CallableId>,
    /// Input slots of the real interfaces of every enclosing callable.
    pub handed_in: HashSet<QId>,
    /// Whether this callable is judged as an owner in its own right (false for
    /// handler clauses and `return` clauses, which share the enclosing sink).
    pub judge: bool,
    /// Whether at least one use of this callable was recorded in the group.
    pub has_use: bool,
}

/// One recorded use of a callable in the current group, whose fresh slot copy
/// receives summary edges during iterative group closure.
pub struct RecordedUse {
    pub callee: CallableId,
    pub fresh_slots: Vec<QId>,
    pub sink: QId,
    pub span: Span,
}

/// All callables and uses recorded while walking one recursive group.
#[derive(Default)]
pub struct GroupState {
    pub callables: Vec<CallableRecord>,
    pub uses: Vec<RecordedUse>,
    /// Top-level members of the current SCC -> their [`CallableId`].
    pub scc_defs: HashMap<DefId, CallableId>,
    /// Local `fn` binders in the current SCC -> their [`CallableId`].
    pub local_fns: HashMap<NodeId, CallableId>,
}

impl GroupState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register_callable(
        &mut self,
        spec: &CallableSpec<'_>,
        prep: &PreparedCallable,
        parent: Option<CallableId>,
        handed_in: HashSet<QId>,
        param_flow: &[Vec<ParamFlow>],
    ) -> CallableId {
        let id = CallableId(self.callables.len());
        let slots = collect_interface_slots(&prep.interface, prep.mark, param_flow);
        self.callables.push(CallableRecord {
            id,
            origin: spec.origin,
            name: spec.name.to_string(),
            name_span: spec.name_span,
            source: spec.source,
            is_total: spec.is_total,
            interface: prep.interface.clone(),
            slots,
            own: prep.own,
            sink: prep.must_finish,
            mark: prep.mark,
            own_params: prep.own_params.clone(),
            parent,
            handed_in,
            judge: spec.shares_sink.is_none(),
            has_use: false,
        });
        id
    }
}

/// Target of a `let`-bound function or lambda so each use allocates its own copy.
#[derive(Clone, Debug)]
pub enum FnTarget {
    /// Callable with a finalized or declared summary (definition of an earlier
    /// group, library function, built-in, constructor, or effect operation).
    /// When `cap_args` is `Some`, this is `h.op` on a named handler whose
    /// capability type carries the handler's label arguments and instance.
    PrevDef { target: ValueRef, val_expr_id: NodeId, cap_args: Option<QArgs> },
    /// Callable in the current group (top-level peer, local `fn`, or `let`-lambda).
    Group { id: CallableId, val_expr_id: Option<NodeId>, is_local: bool },
}

/// Type annotation written on a `let`-bound function or lambda, re-applied
/// afresh at the `let` and at every use, judged in the callable holding the `let`.
#[derive(Clone, Debug)]
pub struct LetAnn {
    pub pat_ty: Ty,
    pub written: WrittenTy,
    pub ann_span: Span,
    pub let_span: Span,
    pub let_sink: QId,
    pub let_source: SourceId,
    pub let_gen_map: HashMap<Ty, u32>,
}

/// A `let`-bound lambda or function alias, optionally wrapped in one or more
/// `let` annotations.
#[derive(Clone, Debug)]
pub struct FnBinding {
    pub target: FnTarget,
    pub anns: Vec<LetAnn>,
}

/// One parameter of a callable analyzed by [`prepare_callable`]: either a
/// declared parameter (with optional written type and default) or a plain
/// pattern (as in `with p <- ...`).
pub enum SpecParam<'a> {
    Decl(&'a Param),
    Pat(&'a Pat),
}

/// Body walked for a callable: a whole block, the remainder of a block
/// starting after a `with` statement, or a single expression (handler clauses).
pub enum SpecBody<'a> {
    Block(&'a Block),
    Rest(&'a Block, usize),
    Expr(&'a Expr),
}

/// Where `return` statements inside a callable's body send their value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Returns {
    Own,
    Enclosing,
}

/// Parameter types of a callable analyzed by [`prepare_callable`]: either
/// recorded types (qualified against optional written marks) or types already
/// qualified from an operation declaration.
pub enum SpecParamTypes {
    Tys(Vec<Ty>),
    Qtys(Vec<QTy>),
}

/// Effect row of a callable analyzed by [`prepare_callable`]: either a recorded
/// row type (qualified against an optional written row) or an already-built row
/// shared with an enclosing scope (handler clauses and `return` clauses).
pub enum SpecRow {
    Own(Ty),
    Of(Rc<ERow>),
}

/// Description of one callable (top-level `fn`, local `fn`, `let`-bound
/// lambda, anonymous lambda, rest of a `with`, or operation or `return` clause
/// of a `handle`) fed into the shared analysis pipeline.
pub struct CallableSpec<'a> {
    pub origin: SummaryOrigin,
    pub name: &'a str,
    pub name_span: Span,
    pub source: SourceId,
    pub params: Vec<SpecParam<'a>>,
    pub body: SpecBody<'a>,
    /// Final parameter types (in body variable space) or pre-qualified
    /// parameter types for operation clauses.
    pub param_types: SpecParamTypes,
    pub ret_ty: Ty,
    pub row: SpecRow,
    pub ret_written: Option<(WrittenKey, Span)>,
    pub row_written: Option<(WrittenKey, Span)>,
    pub is_total: bool,
    /// Unconditional seed on the callable's own qualifier (e.g. an unmarked
    /// `pub fn` or unmarked local `fn`).
    pub implicit_seed: Option<SeedInfo>,
    pub loop_owner: Option<LoopOwner>,
    /// Quantified variables owned by this callable: `(body_var, param_idx, kind)`.
    pub own_params: Vec<(Option<Ty>, u32, Kind)>,
    pub next_param_idx: u32,
    /// Watermark below which nodes are captured outer nodes (`2` for top-level
    /// definitions, `g.len()` before preparation for local callables).
    pub capture_mark: u32,
    /// Whether `return` leaves this callable (`Own`) or the enclosing function
    /// (`Enclosing`, as in the rest of a `with` or a handler clause).
    pub returns: Returns,
    /// Shared sink of the enclosing function for handler clauses and `return`
    /// clauses (not judged on their own).
    pub shares_sink: Option<QId>,
}

/// Qualified interface and metadata prepared for one callable before walking
/// its body.
pub struct PreparedCallable {
    pub mark: u32,
    pub interface: QTy,
    pub params: Vec<QTy>,
    pub ret: QTy,
    pub row: Rc<ERow>,
    pub own: QId,
    pub must_finish: QId,
    pub own_params: Vec<(u32, Kind)>,
    pub gen_map: HashMap<Ty, u32>,
    pub next_param_idx: u32,
}

/// The seeds of the loop sites recorded for the innermost callable `owner`, in
/// the order they were recorded.
fn recorded_seeds<'s>(
    loop_sites_by_owner: &'s HashMap<LoopOwner, Vec<&LoopSite>>,
    owner: LoopOwner,
) -> impl Iterator<Item = SeedInfo> + 's {
    loop_sites_by_owner.get(&owner).into_iter().flatten().filter_map(|site| {
        let kind = SeedKind::from_loop_kind(site.kind)?;
        Some(SeedInfo { kind, source: site.source, span: site.span })
    })
}

/// Prepare a callable's qualified interface, `must_finish` sink, own
/// qualifier, written-row seeds, and recorded loop-site seeds.
#[allow(clippy::too_many_arguments)]
pub fn prepare_callable(
    spec: &CallableSpec<'_>,
    base_gen_map: &HashMap<Ty, u32>,
    r: &Resolved,
    t: &Typed,
    sources: &SourceMap,
    loop_sites_by_owner: &HashMap<LoopOwner, Vec<&LoopSite>>,
    visited_owners: &mut HashSet<LoopOwner>,
    g: &mut Graph,
) -> Result<PreparedCallable, Unsupported> {
    if let Some(owner) = spec.loop_owner {
        visited_owners.insert(owner);
    }
    let line_of = |span: Span| sources.get(spec.source).line_col(span.start).line;
    for p in &spec.params {
        if let SpecParam::Decl(p) = p {
            if p.default.is_some() {
                return Err(Unsupported::new("default_param", line_of(p.span)));
            }
        }
    }
    let must_finish = spec.shares_sink.unwrap_or_else(|| g.fresh());
    let mut gen_map = base_gen_map.clone();
    let mut own_params = Vec::with_capacity(spec.own_params.len());
    for (body_var, idx, kind) in &spec.own_params {
        if let Some(v) = body_var {
            gen_map.insert(v.clone(), *idx);
        }
        own_params.push((*idx, *kind));
    }

    let qparams = match &spec.param_types {
        SpecParamTypes::Qtys(pqs) => {
            if spec.params.len() != pqs.len() {
                return Err(Unsupported::new("callable_param_arity_mismatch", line_of(spec.name_span)));
            }
            pqs.clone()
        }
        SpecParamTypes::Tys(param_tys) => {
            if spec.params.len() != param_tys.len() {
                return Err(Unsupported::new("callable_param_arity_mismatch", line_of(spec.name_span)));
            }
            let mut qparams = Vec::with_capacity(spec.params.len());
            for (p, pt) in spec.params.iter().zip(param_tys.iter()) {
                let (span, written) = match p {
                    SpecParam::Decl(p) => {
                        let w = match &p.ty {
                            Some(te) => Some(
                                t.written_types
                                    .get(&WrittenKey::Param(p.id))
                                    .ok_or_else(|| {
                                        Unsupported::new("missing_written_type", line_of(te.span()))
                                    })?,
                            ),
                            None => None,
                        };
                        (p.span, w)
                    }
                    SpecParam::Pat(pat) => (pat.span, None),
                };
                let mut ctx = QualCtx {
                    r,
                    t,
                    gen_map: &gen_map,
                    must_finish,
                    source: spec.source,
                    span,
                    line: line_of(span),
                    decl_args: None,
                };
                qparams.push(qualify_ty(pt, written, &mut ctx, g)?);
            }
            qparams
        }
    };

    let ret_written = match spec.ret_written {
        Some((key, sp)) => Some(
            t.written_types
                .get(&key)
                .ok_or_else(|| Unsupported::new("missing_written_type", line_of(sp)))?,
        ),
        None => None,
    };
    let ret_span = spec.ret_written.map(|(_, sp)| sp).unwrap_or(spec.name_span);
    let qret = {
        let mut ctx = QualCtx {
            r,
            t,
            gen_map: &gen_map,
            must_finish,
            source: spec.source,
            span: ret_span,
            line: line_of(ret_span),
            decl_args: None,
        };
        qualify_ty(&spec.ret_ty, ret_written, &mut ctx, g)?
    };

    let qown = g.fresh();
    // Stays true without a written row: nothing is left open.
    let mut row_is_closed = true;
    let written_row = match spec.row_written {
        Some((key, rw_span)) => {
            let wr = t
                .written_rows
                .get(&key)
                .ok_or_else(|| Unsupported::new("missing_written_row", line_of(rw_span)))?;
            let mark = classify_written_mark(spec.is_total, Some(wr), true)
                .map_err(|kind| Unsupported::new(kind, line_of(rw_span)))?;
            if let Some(kind) = mark.seed {
                g.seed(qown, SeedInfo { kind, source: spec.source, span: rw_span });
            }
            row_is_closed = !mark.is_open;
            Some((wr, rw_span))
        }
        None => None,
    };
    let qrow = match &spec.row {
        SpecRow::Of(erow) => Rc::clone(erow),
        SpecRow::Own(row_ty) => {
            let row_span = written_row.map(|(_, sp)| sp).unwrap_or(spec.name_span);
            let mut ctx = QualCtx {
                r,
                t,
                gen_map: &gen_map,
                must_finish,
                source: spec.source,
                span: row_span,
                line: line_of(row_span),
                decl_args: None,
            };
            Rc::new(qualify_effect_row(row_ty, written_row.map(|(wr, _)| wr), &mut ctx, g)?)
        }
    };

    if let Some(seed) = spec.implicit_seed {
        g.seed(qown, seed);
    }
    if let Some(owner) = spec.loop_owner {
        for seed in recorded_seeds(loop_sites_by_owner, owner) {
            g.seed(qown, seed);
        }
    }
    // A closed must-finish owner: `total`, a written return type, and no open
    // `! e` row tail.
    if spec.is_total && spec.ret_written.is_some() && row_is_closed {
        g.edge(qown, must_finish, EdgeWhy::ClosedOwner(spec.name_span));
    }

    let interface = QTy::Fn {
        params: qparams.clone(),
        ret: Box::new(qret.clone()),
        own: qown,
        row: Rc::clone(&qrow),
    };
    Ok(PreparedCallable {
        mark: spec.capture_mark,
        interface,
        params: qparams,
        ret: qret,
        row: qrow,
        own: qown,
        must_finish,
        own_params,
        gen_map,
        next_param_idx: spec.next_param_idx,
    })
}

/// Handler context stored per clause `resume_id` so each mention of `resume`
/// builds its continuation function anew with the current function's sink.
#[derive(Clone, Debug)]
pub struct ResumeInfo {
    /// Own qualifier of `resume`, which the `handle`'s node reaches.
    pub k: QId,
    /// Result of the `handle`.
    pub ret: QTy,
    /// Handler's qualified label arguments (nodes and recorded identities).
    pub label_args: QArgs,
    /// Outer effect row of the `handle`, shared with the clauses' `ambient_row`.
    pub outer_row: Rc<ERow>,
    /// Recorded identities of the operation's own quantified variables in this clause.
    pub op_own_tys: Vec<Ty>,
}

/// Walk the body of one definition (and any nested local `fn`s or lambdas)
/// within the current SCC's graph.
pub struct BodyWalker<'a> {
    pub r: &'a Resolved,
    pub t: &'a Typed,
    pub sources: &'a SourceMap,
    pub source: SourceId,
    pub summaries: &'a mut HashMap<ValueRef, Summary>,
    pub group: &'a mut GroupState,
    pub loop_sites_by_owner: &'a HashMap<LoopOwner, Vec<&'a LoopSite>>,
    pub visited_owners: &'a mut HashSet<LoopOwner>,
    pub g: &'a mut Graph,
    pub current_callable: Option<CallableId>,
    pub current_owner: Option<LoopOwner>,
    pub current_handed_in: HashSet<QId>,
    pub active_local_fns: HashMap<CallableId, NodeId>,
    pub gen_map: HashMap<Ty, u32>,
    pub next_param_idx: u32,
    pub ambient: QId,
    pub ambient_row: Rc<ERow>,
    pub ambient_row_index: Option<RowIndex>,
    pub ret_target: QTy,
    pub must_finish: QId,
    pub env: HashMap<NodeId, QTy>,
    pub let_fn_bindings: HashMap<NodeId, FnBinding>,
    pub resume_handlers: HashMap<NodeId, ResumeInfo>,
    pub ctor_field_index: HashMap<CtorId, HashMap<&'a str, usize>>,
    pub unsupported: &'a mut Vec<Unsupported>,
}

impl<'a> BodyWalker<'a> {
    fn line(&self, span: Span) -> usize {
        self.sources.get(self.source).line_col(span.start).line
    }

    fn note_unsupported(&mut self, kind: &'static str, span: Span) {
        self.unsupported.push(Unsupported::new(kind, self.line(span)));
    }

    fn set_ambient_row(&mut self, row: Rc<ERow>) -> (Rc<ERow>, Option<RowIndex>) {
        let prev_row = std::mem::replace(&mut self.ambient_row, row);
        let prev_idx = self.ambient_row_index.take();
        (prev_row, prev_idx)
    }

    fn restore_ambient_row(&mut self, saved: (Rc<ERow>, Option<RowIndex>)) {
        self.ambient_row = saved.0;
        self.ambient_row_index = saved.1;
    }

    /// Link `callee_row`'s labels into the current ambient row at a call,
    /// indexing `self.ambient_row` lazily and applying any recorded coercions.
    fn link_row(&mut self, call_id: Option<NodeId>, callee_row: &ERow, span: Span) {
        if callee_row.labels.is_empty() {
            return;
        }
        let coercions = call_id
            .and_then(|id| self.t.coercions.get(&id))
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let amb_idx = self
            .ambient_row_index
            .get_or_insert_with(|| RowIndex::of(&self.ambient_row));
        let line = self.sources.get(self.source).line_col(span.start).line;
        let ctx = QualCtx {
            r: self.r,
            t: self.t,
            gen_map: &self.gen_map,
            must_finish: self.must_finish,
            source: self.source,
            span,
            line,
            decl_args: None,
        };
        if let Err(kind) = link_effect_row(
            callee_row,
            &self.ambient_row,
            amb_idx,
            coercions,
            &|ty| ctx.recorded(ty),
            &self.t.param_flow,
            EdgeWhy::Call(span),
            self.g,
        ) {
            self.note_unsupported(kind, span);
        }
    }

    fn fit(&mut self, actual: &QTy, expected: &QTy, why: EdgeWhy, span: Span) {
        if let Err(kind) = sub(actual, expected, Dir::Forward, &self.t.param_flow, why, self.g) {
            self.note_unsupported(kind, span);
        }
    }

    fn expr_ty(&mut self, id: NodeId, span: Span) -> Option<Ty> {
        match self.t.expr_types.get(&id) {
            Some(ty) => Some(ty.clone()),
            None => {
                self.note_unsupported("missing_expr_type", span);
                None
            }
        }
    }

    fn qualify(&mut self, ty: &Ty, written: Option<&WrittenTy>, span: Span) -> QTy {
        let line = self.line(span);
        let mut ctx = QualCtx {
            r: self.r,
            t: self.t,
            gen_map: &self.gen_map,
            must_finish: self.must_finish,
            source: self.source,
            span,
            line,
            decl_args: None,
        };
        match qualify_ty(ty, written, &mut ctx, self.g) {
            Ok(q) => q,
            Err(u) => {
                self.unsupported.push(u);
                QTy::Plain
            }
        }
    }

    /// Walk `spec.body` in the prepared callable's environment, fit its tail
    /// into `prep.ret`, and restore the enclosing walker state.
    pub fn walk_callable_body(
        &mut self,
        cid: CallableId,
        spec: &CallableSpec<'_>,
        prep: &PreparedCallable,
    ) {
        let saved_callable = self.current_callable;
        let saved_owner = self.current_owner;
        let saved_handed_in = self.current_handed_in.clone();
        let saved_ambient = self.ambient;
        let saved_ambient_row = self.set_ambient_row(Rc::clone(&prep.row));
        let saved_ret = match spec.returns {
            Returns::Own => Some(std::mem::replace(&mut self.ret_target, prep.ret.clone())),
            Returns::Enclosing => None,
        };
        let saved_must_finish = self.must_finish;
        let saved_gen_map = std::mem::replace(&mut self.gen_map, prep.gen_map.clone());
        let saved_next_param = self.next_param_idx;

        self.current_callable = Some(cid);
        if let Some(owner) = spec.loop_owner {
            self.current_owner = Some(owner);
        }
        for slot in &self.group.callables[cid.0].slots {
            if slot.takes {
                self.current_handed_in.insert(slot.q);
            }
        }
        self.ambient = prep.own;
        self.must_finish = prep.must_finish;
        self.next_param_idx = prep.next_param_idx;

        let mut saved_params = Vec::with_capacity(spec.params.len());
        for (p, pq) in spec.params.iter().zip(prep.params.iter()) {
            match p {
                SpecParam::Decl(p) => {
                    saved_params.push((p.id, self.env.insert(p.id, pq.clone())));
                    if let Some(pat) = &p.pat {
                        self.bind_pat(pat, pq);
                    }
                }
                SpecParam::Pat(pat) => {
                    self.bind_pat(pat, pq);
                }
            }
        }

        let (body_qty, body_span) = match spec.body {
            SpecBody::Block(b) => (self.walk_block(b), b.span),
            SpecBody::Rest(b, start) => (self.walk_block_from(b, start), b.span),
            SpecBody::Expr(ex) => (self.walk_expr(ex), ex.span),
        };
        self.fit(&body_qty, &prep.ret, EdgeWhy::Ret(body_span), body_span);

        for (id, old) in saved_params {
            match old {
                Some(q) => {
                    self.env.insert(id, q);
                }
                None => {
                    self.env.remove(&id);
                }
            }
        }
        self.current_callable = saved_callable;
        self.current_owner = saved_owner;
        self.current_handed_in = saved_handed_in;
        self.ambient = saved_ambient;
        self.restore_ambient_row(saved_ambient_row);
        if let Some(ret) = saved_ret {
            self.ret_target = ret;
        }
        self.must_finish = saved_must_finish;
        self.gen_map = saved_gen_map;
        self.next_param_idx = saved_next_param;
    }

    /// Shared preparation, registration, and body walk for any local callable
    /// (local `fn`, `let`-bound lambda, anonymous lambda, rest of a `with`, or
    /// operation or `return` clause of a `handle`). Returns its recorded
    /// [`CallableId`]; the caller decides when copies are allocated.
    fn analyze_local_callable(
        &mut self,
        spec: &CallableSpec<'_>,
        local_fn_binder: Option<NodeId>,
    ) -> Option<CallableId> {
        let prep = match prepare_callable(
            spec,
            &self.gen_map,
            self.r,
            self.t,
            self.sources,
            self.loop_sites_by_owner,
            self.visited_owners,
            self.g,
        ) {
            Ok(p) => p,
            Err(u) => {
                self.unsupported.push(u);
                return None;
            }
        };

        let cid = self.group.register_callable(
            spec,
            &prep,
            self.current_callable,
            self.current_handed_in.clone(),
            &self.t.param_flow,
        );
        if let Some(binder) = local_fn_binder {
            self.group.local_fns.insert(binder, cid);
            self.active_local_fns.insert(cid, binder);
        }
        self.walk_callable_body(cid, spec, &prep);
        if local_fn_binder.is_some() {
            self.active_local_fns.remove(&cid);
        }
        Some(cid)
    }

    /// Allocate a fresh interface copy for a callable in the current group and
    /// record the use so iterative closure applies its summary edges.
    fn use_group_callable(
        &mut self,
        callee: CallableId,
        inst_args: &[Ty],
        use_sink: QId,
        span: Span,
    ) -> QTy {
        let line = self.line(span);
        let mut ctx = QualCtx {
            r: self.r,
            t: self.t,
            gen_map: &self.gen_map,
            must_finish: use_sink,
            source: self.source,
            span,
            line,
            decl_args: None,
        };
        let rec = &self.group.callables[callee.0];
        match allocate_copy(&rec.interface, &rec.slots, &rec.own_params, inst_args, &mut ctx, self.g)
        {
            Ok((qty, fresh_slots)) => {
                self.group.callables[callee.0].has_use = true;
                self.group.uses.push(RecordedUse { callee, fresh_slots, sink: use_sink, span });
                qty
            }
            Err(u) => {
                self.unsupported.push(u);
                QTy::Plain
            }
        }
    }

    fn local_fn_inst_args(&self, callee: CallableId, expr_id: NodeId) -> Vec<Ty> {
        if let Some(vs) = self.t.local_insts.get(&expr_id) {
            return zonk_tys(self.t, vs);
        }
        // A recursive self-use inside a generalized local `fn`'s own body is
        // monomorphic at that function's own body variables (recorded in
        // `local_schemes` rather than `local_insts`).
        if let Some(&binder) = self.active_local_fns.get(&callee) {
            if let Some(gens) = self.t.local_schemes.get(&binder) {
                return gens.iter().map(|&v| zonk_ty(self.t, &Ty::Var(v))).collect();
            }
        }
        Vec::new()
    }

    pub fn walk_block(&mut self, b: &Block) -> QTy {
        self.walk_block_from(b, 0)
    }

    pub fn walk_block_from(&mut self, b: &Block, start: usize) -> QTy {
        for (i, s) in b.stmts.iter().enumerate().skip(start) {
            match s {
                Stmt::Let { pat, ty, value, span } => self.walk_let(pat, ty.as_ref(), value, *span),
                Stmt::Var { id, ty, value, span, .. } => {
                    self.walk_var_stmt(*id, ty.as_ref(), value, *span)
                }
                Stmt::Assign { target, op, value, span } => {
                    self.walk_assign(target, *op, value, *span)
                }
                Stmt::Fn(f) => self.walk_local_fn(f),
                Stmt::Expr(x) => {
                    let _ = self.walk_expr(x);
                }
                Stmt::With { pat, expr, span } => {
                    return self.walk_with(pat.as_ref(), expr, *span, b, i + 1);
                }
            }
        }
        match &b.tail {
            Some(tail) => self.walk_expr(tail),
            None => QTy::Plain,
        }
    }

    /// Analyze `with [pat <-] expr; rest` as the call `callee(args..., fn([pat]) { rest })`.
    /// The rest of the block is its own callable (`<with>`) whose `return` leaves the
    /// enclosing function and whose value is one copy fitted into the callee's last parameter.
    fn walk_with(
        &mut self,
        pat: Option<&Pat>,
        expr: &Expr,
        span: Span,
        block: &Block,
        rest: usize,
    ) -> QTy {
        if self.t.dot_calls.contains_key(&expr.id) {
            self.note_unsupported("dot_call", expr.span);
            return QTy::Plain;
        }
        if self.t.dot_args.contains_key(&expr.id) {
            self.note_unsupported("default_or_named_args", expr.span);
            return QTy::Plain;
        }
        let (callee, args): (&Expr, &[Expr]) = if let ExprKind::Call(f, a) = &expr.kind {
            (f, a.as_slice())
        } else {
            (expr, &[])
        };
        let prev_unsup = self.unsupported.len();
        let callee_qty = self.walk_expr(callee);
        let mut arg_qtys: Vec<(QTy, Span)> = Vec::with_capacity(args.len() + 1);
        for a in args {
            arg_qtys.push((self.walk_expr(a), a.span));
        }
        if self.unsupported.len() > prev_unsup {
            return QTy::Plain;
        }
        let Some((rest_ty, _)) = self.t.with_info.get(&expr.id).cloned() else {
            self.note_unsupported("with_without_info", span);
            return QTy::Plain;
        };
        let (param_tys, ret_ty, row_ty) = match rest_ty {
            Ty::Fn(ps, rt, row) => (ps, *rt, *row),
            _ => {
                self.note_unsupported("with_non_fn", span);
                return QTy::Plain;
            }
        };
        let params: Vec<SpecParam<'_>> = pat.into_iter().map(SpecParam::Pat).collect();
        let spec = CallableSpec {
            origin: SummaryOrigin::Local(expr.id),
            name: "<with>",
            name_span: span,
            source: self.source,
            params,
            body: SpecBody::Rest(block, rest),
            param_types: SpecParamTypes::Tys(param_tys),
            ret_ty,
            row: SpecRow::Own(row_ty),
            ret_written: None,
            row_written: None,
            is_total: false,
            implicit_seed: None,
            loop_owner: Some(LoopOwner::With(expr.id)),
            own_params: Vec::new(),
            next_param_idx: self.next_param_idx,
            capture_mark: self.g.len(),
            returns: Returns::Enclosing,
            shares_sink: None,
        };
        let Some(cid) = self.analyze_local_callable(&spec, None) else {
            return QTy::Plain;
        };
        let rest_qty = self.use_group_callable(cid, &[], self.must_finish, span);
        arg_qtys.push((rest_qty, span));
        self.finish_call(Some(expr.id), callee_qty, &arg_qtys, expr.span)
    }

    fn walk_let(&mut self, pat: &Pat, ty: Option<&TypeExpr>, value: &Expr, span: Span) {
        // A `Var`-pattern `let` bound to a lambda or a function name keeps
        // per-use copies even when annotated: each use (and the `let` itself
        // once, when annotated) gets a fresh copy fitted into a fresh reading
        // of the annotation against the enclosing callable's sink.
        if let PatKind::Var(_) = &pat.kind {
            let prev_unsup = self.unsupported.len();
            let fn_binding = match &value.kind {
                ExprKind::Lambda(params, body) => self.walk_lambda_def(value, params, body).map(|id| {
                    FnBinding {
                        target: FnTarget::Group { id, val_expr_id: None, is_local: true },
                        anns: Vec::new(),
                    }
                }),
                ExprKind::Var(_) | ExprKind::Ctor(_) | ExprKind::Field(..) => {
                    self.fn_named_by(value)
                }
                _ => None,
            };
            if fn_binding.is_none() && self.unsupported.len() > prev_unsup {
                return;
            }
            if let Some(mut binding) = fn_binding {
                if let Some(te) = ty {
                    let Some(pat_ty) = self.t.pat_types.get(&pat.id).cloned() else {
                        self.note_unsupported("missing_pat_type", pat.span);
                        return;
                    };
                    let Some(written) = self.t.written_types.get(&WrittenKey::LocalLet(pat.id)).cloned()
                    else {
                        self.note_unsupported("missing_written_type", te.span());
                        return;
                    };
                    if !matches!(written, WrittenTy::Infer) {
                        binding.anns.push(LetAnn {
                            pat_ty,
                            written,
                            ann_span: te.span(),
                            let_span: span,
                            let_sink: self.must_finish,
                            let_source: self.source,
                            let_gen_map: self.gen_map.clone(),
                        });
                        // Check the annotation once at the `let`, used or not.
                        let _ = self.instantiate_fn_binding(&binding, span);
                    }
                }
                self.let_fn_bindings.insert(pat.id, binding);
                return;
            }
        }

        let val_qty = self.walk_expr(value);
        let bound_qty = if let Some(te) = ty {
            let Some(pat_ty) = self.t.pat_types.get(&pat.id).cloned() else {
                self.note_unsupported("missing_pat_type", pat.span);
                return;
            };
            let Some(written) = self.t.written_types.get(&WrittenKey::LocalLet(pat.id)).cloned() else {
                self.note_unsupported("missing_written_type", te.span());
                return;
            };
            let ann_qty = self.qualify(&pat_ty, Some(&written), te.span());
            self.fit(&val_qty, &ann_qty, EdgeWhy::WrittenMark(span), span);
            ann_qty
        } else {
            val_qty
        };
        self.bind_pat(pat, &bound_qty);
    }

    fn walk_var_stmt(&mut self, id: NodeId, ty: Option<&TypeExpr>, value: &Expr, span: Span) {
        let prev_unsup = self.unsupported.len();
        let val_qty = self.walk_expr(value);
        if self.unsupported.len() > prev_unsup {
            return;
        }
        let Some(binder_ty) = self.t.binder_types.get(&id).cloned() else {
            self.note_unsupported("missing_binder_type", span);
            return;
        };
        let cell_qty = if let Some(te) = ty {
            let Some(written) = self.t.written_types.get(&WrittenKey::LocalVar(id)).cloned() else {
                self.note_unsupported("missing_written_type", te.span());
                return;
            };
            self.qualify(&binder_ty, Some(&written), te.span())
        } else {
            self.qualify(&binder_ty, None, span)
        };
        if self.unsupported.len() > prev_unsup {
            return;
        }
        self.fit(&val_qty, &cell_qty, EdgeWhy::VarInit(span), span);
        self.env.insert(id, cell_qty);
    }

    fn walk_assign(&mut self, target: &Place, op: Option<AssignOp>, value: &Expr, span: Span) {
        let prev_unsup = self.unsupported.len();
        let root_binder = match self.r.res.get(&target.id).copied() {
            Some(Res::Local(LocalId(b))) => b,
            _ => {
                self.note_unsupported("unresolved_assign_target", target.name_span);
                return;
            }
        };
        let Some(mut cur) = self.env.get(&root_binder).cloned() else {
            self.note_unsupported("unknown_local", target.name_span);
            return;
        };
        for seg in &target.segs {
            match seg {
                PlaceSeg::Field(name, sp) => {
                    cur = self.step_field(&cur, name, *sp);
                    if self.unsupported.len() > prev_unsup {
                        return;
                    }
                }
                PlaceSeg::Index(ix) => {
                    let ix_qty = self.walk_expr(ix);
                    if self.unsupported.len() > prev_unsup {
                        return;
                    }
                    cur = self.step_index(&cur, Some((&ix_qty, ix.span)), ix.span, "index_set_trait");
                    if self.unsupported.len() > prev_unsup {
                        return;
                    }
                }
            }
        }
        let val_qty = self.walk_expr(value);
        if self.unsupported.len() > prev_unsup {
            return;
        }
        let rhs_qty = match op {
            None => val_qty,
            Some(AssignOp::Add | AssignOp::Sub | AssignOp::Mul | AssignOp::Div) => {
                let res =
                    self.walk_trait_op(target.id, span, &[&cur, &val_qty], "binary_trait_fn_type");
                if self.unsupported.len() > prev_unsup {
                    return;
                }
                res
            }
        };
        self.fit(&rhs_qty, &cur, EdgeWhy::Assign(span), span);
    }

    /// The value a name resolves to once inference has redirected it by the
    /// head type of its use.
    fn value_ref_at(&self, e: &Expr, v: ValueRef) -> ValueRef {
        match self.t.insts.get(&e.id).map(|i| i.target) {
            Some(Target::Value(actual)) => actual,
            _ => v,
        }
    }

    /// Build and cache the declared summary of a constructor with fields on
    /// first use. Returns `false` if building it reported an `Unsupported`.
    fn ensure_ctor_summary(&mut self, ctor: CtorId, span: Span) -> bool {
        let key = ValueRef::Ctor(ctor);
        if self.summaries.contains_key(&key) {
            return true;
        }
        match build_ctor_summary(self.r, self.t, ctor, self.line(span)) {
            Ok(summary) => {
                self.summaries.insert(key, summary);
                true
            }
            Err(u) => {
                self.unsupported.push(u);
                false
            }
        }
    }

    /// Build and cache the declared summary of a library function on first
    /// use. Returns `false` if building it reported an `Unsupported`.
    fn ensure_lib_fn_summary(&mut self, d: DefId, span: Span) -> bool {
        let key = ValueRef::Def(d);
        if self.summaries.contains_key(&key) {
            return true;
        }
        match build_lib_fn_summary(self.r, self.t, d, self.line(span)) {
            Ok(summary) => {
                self.summaries.insert(key, summary);
                true
            }
            Err(u) => {
                self.unsupported.push(u);
                false
            }
        }
    }

    /// Build and cache the declared summary of a built-in function on first
    /// use. Returns `false` if building it reported an `Unsupported`.
    fn ensure_builtin_summary(&mut self, b: BuiltinId, span: Span) -> bool {
        let key = ValueRef::Builtin(b);
        if self.summaries.contains_key(&key) {
            return true;
        }
        match build_builtin_summary(self.r, self.t, b, self.line(span)) {
            Ok(summary) => {
                self.summaries.insert(key, summary);
                true
            }
            Err(u) => {
                self.unsupported.push(u);
                false
            }
        }
    }

    /// Build and cache the declared summary of an effect operation on first
    /// use. Returns `false` if building it reported an `Unsupported`.
    fn ensure_op_summary(&mut self, op: OpId, span: Span) -> bool {
        let key = ValueRef::Op(op);
        if self.summaries.contains_key(&key) {
            return true;
        }
        match build_op_summary(self.r, self.t, op, self.line(span)) {
            Ok(summary) => {
                self.summaries.insert(key, summary);
                true
            }
            Err(u) => {
                self.unsupported.push(u);
                false
            }
        }
    }

    /// Qualify an effect's type/row arguments in the current scope, recording
    /// any unsupported error and returning empty arguments on failure.
    fn qualify_effect_args(&mut self, args: &[Ty], kinds: &[Kind], span: Span) -> QArgs {
        let line = self.line(span);
        let mut ctx = QualCtx {
            r: self.r,
            t: self.t,
            gen_map: &self.gen_map,
            must_finish: self.must_finish,
            source: self.source,
            span,
            line,
            decl_args: None,
        };
        match qualify_args(args, kinds, None, &mut ctx, self.g) {
            Ok(qargs) => qargs,
            Err(u) => {
                self.unsupported.push(u);
                QArgs::default()
            }
        }
    }

    /// The function an expression names, if it names one this pass has a
    /// summary or a record for: a definition of an earlier group, a library
    /// function, an ordinary built-in, a constructor with fields, an effect
    /// operation (`op`, or `h.op` on a named handler), a member of the current
    /// group, a local `fn`, or a `let` bound to one of these or to a lambda.
    /// Both a use of the name and a `let` that aliases it read this.
    ///
    /// For `h.op` the base `h` is walked here, once, so a caller that gets a
    /// binding must not walk it again.
    fn fn_named_by(&mut self, value: &Expr) -> Option<FnBinding> {
        if let ExprKind::Field(base, ..) = &value.kind {
            let op @ ValueRef::Op(op_id) = self.cap_op(value)? else {
                return None;
            };
            let prev_unsup = self.unsupported.len();
            let mut base_qty = self.walk_expr(base);
            if self.unsupported.len() > prev_unsup {
                return None;
            }
            let expected_eff = self.r.op(op_id).effect;
            if matches!(base_qty, QTy::Plain) {
                if let Some(bt @ Ty::Con(TyCon::Cap(eff), _)) =
                    self.t.expr_types.get(&base.id).cloned()
                {
                    if eff == expected_eff {
                        base_qty = self.qualify(&bt, None, base.span);
                        if self.unsupported.len() > prev_unsup {
                            return None;
                        }
                    }
                }
            }
            let cap_args = match base_qty {
                QTy::Con { con: TyCon::Cap(eff), args } if eff == expected_eff => args,
                _ => {
                    self.note_unsupported("cap_op_mismatch", value.span);
                    return None;
                }
            };
            return self.fn_of_value(op, value.id, value.span, Some(cap_args));
        }
        match self.r.res.get(&value.id).copied()? {
            Res::Value(v) => {
                self.fn_of_value(self.value_ref_at(value, v), value.id, value.span, None)
            }
            Res::Local(LocalId(b)) => {
                if let Some(&id) = self.group.local_fns.get(&b) {
                    return Some(FnBinding {
                        target: FnTarget::Group {
                            id,
                            val_expr_id: Some(value.id),
                            is_local: true,
                        },
                        anns: Vec::new(),
                    });
                }
                self.let_fn_bindings.get(&b).cloned()
            }
        }
    }

    /// The operation that the field expression `e` names, if it is `h.op` on a
    /// named handler `h`.
    fn cap_op(&self, e: &Expr) -> Option<ValueRef> {
        match self.t.insts.get(&e.id)?.target {
            Target::Value(v @ ValueRef::Op(_)) => Some(v),
            _ => None,
        }
    }

    /// The binding for a use at expression `id` of the function that `v` is.
    fn fn_of_value(
        &mut self,
        v: ValueRef,
        id: NodeId,
        span: Span,
        cap_args: Option<QArgs>,
    ) -> Option<FnBinding> {
        let has_summary = match v {
            ValueRef::Def(_) if self.summaries.contains_key(&v) => true,
            ValueRef::Def(d) if is_library_def(self.r, d) && self.r.def(d).kind == DefKind::Fn => {
                self.ensure_lib_fn_summary(d, span)
            }
            ValueRef::Def(d) => {
                let &callee = self.group.scc_defs.get(&d)?;
                return Some(FnBinding {
                    target: FnTarget::Group { id: callee, val_expr_id: Some(id), is_local: false },
                    anns: Vec::new(),
                });
            }
            ValueRef::Ctor(c) => {
                !self.r.ctor(c).fields.is_empty() && self.ensure_ctor_summary(c, span)
            }
            ValueRef::Builtin(b) => self.ensure_builtin_summary(b, span),
            ValueRef::Op(o) => self.ensure_op_summary(o, span),
            ValueRef::Method(..) => false,
        };
        has_summary.then(|| FnBinding {
            target: FnTarget::PrevDef { target: v, val_expr_id: id, cap_args },
            anns: Vec::new(),
        })
    }

    fn struct_field_index(&mut self, ctor: CtorId, name: &str) -> Option<usize> {
        let map = self.ctor_field_index.entry(ctor).or_insert_with(|| {
            self.r
                .ctor(ctor)
                .field_names
                .as_deref()
                .unwrap_or(&[])
                .iter()
                .enumerate()
                .map(|(i, n)| (n.as_str(), i))
                .collect()
        });
        map.get(name).copied()
    }

    fn open_struct_field(&mut self, tid: TypeId, args: &QArgs, name: &str, span: Span) -> QTy {
        let [ctor] = self.r.ty(tid).ctors.as_slice() else {
            self.note_unsupported("struct_field_multi_ctor", span);
            return QTy::Plain;
        };
        let ctor = *ctor;
        if self.r.ctor(ctor).field_names.is_none() {
            self.note_unsupported("missing_ctor_field_names", span);
            return QTy::Plain;
        }
        let Some(fi) = self.struct_field_index(ctor, name) else {
            self.note_unsupported("missing_struct_field", span);
            return QTy::Plain;
        };
        self.open_ctor_field(ctor, fi, args, span)
    }

    /// Step into one field (tuple position, record field, or struct field) of
    /// `base_qty`. Shared by field reads and place field segments.
    fn step_field(&mut self, base_qty: &QTy, name: &str, span: Span) -> QTy {
        match base_qty {
            QTy::Tuple(elems) => match name.parse::<usize>() {
                Ok(idx) if idx < elems.len() => elems[idx].clone(),
                _ => {
                    self.note_unsupported("tuple_field_mismatch", span);
                    QTy::Plain
                }
            },
            QTy::Record(row) => match row.fields.get(&field_label(name)) {
                Some(ft) => ft.clone(),
                None => {
                    self.note_unsupported("record_field_missing", span);
                    QTy::Plain
                }
            },
            QTy::Con { con: TyCon::Adt(tid), args } => {
                self.open_struct_field(*tid, args, name, span)
            }
            QTy::Plain | QTy::Param(_) | QTy::Fn { .. } | QTy::Array(_) | QTy::Con { .. } => {
                self.note_unsupported("field_access_mismatch", span);
                QTy::Plain
            }
        }
    }

    /// Extract `(key_qty, val_qty)` from the arguments of a prelude `Dict[k, v]`,
    /// reporting `malformed_dict_type` if they do not hold two type entries.
    fn dict_key_val(&mut self, args: &QArgs, span: Span) -> Option<(QTy, QTy)> {
        match (args.nodes.first(), args.nodes.get(1)) {
            (Some(QArg::Ty(k)), Some(QArg::Ty(v))) => Some((k.clone(), v.clone())),
            _ => {
                self.note_unsupported("malformed_dict_type", span);
                None
            }
        }
    }

    /// Extract `(key_qty, val_qty)` from a qualified prelude `Dict[k, v]`,
    /// returning `None` if `qty` is not a prelude `Dict`.
    fn dict_parts(&mut self, qty: &QTy, span: Span) -> Option<(QTy, QTy)> {
        match qty {
            QTy::Con { con: TyCon::Adt(tid), args } if is_prelude_dict(self.r, *tid) => {
                self.dict_key_val(args, span)
            }
            QTy::Plain
            | QTy::Param(_)
            | QTy::Fn { .. }
            | QTy::Tuple(_)
            | QTy::Array(_)
            | QTy::Record(_)
            | QTy::Con { .. } => None,
        }
    }

    /// Record flow of a stored key into a `Dict`'s key argument. Shared by
    /// `Dict` literals and `Dict` place writes (`m[k] = v`).
    fn fit_dict_key(&mut self, key_qty: &QTy, dict_key: &QTy, span: Span) {
        self.fit(key_qty, dict_key, EdgeWhy::DictKey(span), span);
    }

    /// Step into an indexed container: array element or prelude `Dict` value
    /// argument. When `stored_key` is `Some` (a place write), also fits the
    /// key into the `Dict`'s key argument. Any other indexed type reports
    /// `non_index_kind`.
    fn step_index(
        &mut self,
        base_qty: &QTy,
        stored_key: Option<(&QTy, Span)>,
        span: Span,
        non_index_kind: &'static str,
    ) -> QTy {
        match base_qty {
            QTy::Array(elem) => (**elem).clone(),
            QTy::Con { con: TyCon::Adt(tid), args } if is_prelude_dict(self.r, *tid) => {
                let Some((key, val)) = self.dict_key_val(args, span) else {
                    return QTy::Plain;
                };
                if let Some((kq, kspan)) = stored_key {
                    self.fit_dict_key(kq, &key, kspan);
                }
                val
            }
            QTy::Plain
            | QTy::Param(_)
            | QTy::Fn { .. }
            | QTy::Tuple(_)
            | QTy::Record(_)
            | QTy::Con { .. } => {
                self.note_unsupported(non_index_kind, span);
                QTy::Plain
            }
        }
    }

    fn open_ctor_field(&mut self, ctor: CtorId, field: usize, args: &QArgs, span: Span) -> QTy {
        let line = self.line(span);
        let ctx = QualCtx {
            r: self.r,
            t: self.t,
            gen_map: &self.gen_map,
            must_finish: self.must_finish,
            source: self.source,
            span,
            line,
            decl_args: None,
        };
        match declared_field(ctor, field, args, &ctx, self.g) {
            Ok(q) => q,
            Err(u) => {
                self.unsupported.push(u);
                QTy::Plain
            }
        }
    }

    /// Open a compound pattern against its own recorded type in
    /// `Typed.pat_types` when the matched value qualified as `QTy::Plain`
    /// (for example a `Never` scrutinee such as `match return 1 { .. }`).
    /// Reports `plain_scrutinee` if the pattern's own type is also `Plain`.
    fn bind_pat_from_pat_type(&mut self, pat: &Pat) {
        let Some(ty) = self.t.pat_types.get(&pat.id).cloned() else {
            self.note_unsupported("missing_pat_type", pat.span);
            return;
        };
        let prev_unsup = self.unsupported.len();
        match self.qualify(&ty, None, pat.span) {
            QTy::Plain => {
                if self.unsupported.len() == prev_unsup {
                    self.note_unsupported("plain_scrutinee", pat.span);
                }
            }
            q => self.bind_pat(pat, &q),
        }
    }

    fn bind_pat(&mut self, pat: &Pat, val: &QTy) {
        match &pat.kind {
            PatKind::Wild
            | PatKind::Unit
            | PatKind::Int(_)
            | PatKind::Float(_)
            | PatKind::Str(_)
            | PatKind::Bool(_) => {}
            PatKind::Var(_) => {
                self.env.insert(pat.id, val.clone());
            }
            PatKind::As(_, inner) => {
                self.env.insert(pat.id, val.clone());
                self.bind_pat(inner, val);
            }
            PatKind::Tuple(ps) => match val {
                QTy::Tuple(elems) if elems.len() == ps.len() => {
                    for (p, el) in ps.iter().zip(elems.iter()) {
                        self.bind_pat(p, el);
                    }
                }
                QTy::Plain => self.bind_pat_from_pat_type(pat),
                _ => {
                    self.note_unsupported("tuple_pat_mismatch", pat.span);
                }
            },
            PatKind::Ctor(_, ps) => {
                let Some(&ctor) = self.r.pat_ctor.get(&pat.id) else {
                    self.note_unsupported("missing_pat_ctor", pat.span);
                    return;
                };
                match val {
                    QTy::Plain => self.bind_pat_from_pat_type(pat),
                    QTy::Con { con: TyCon::Adt(tid), args }
                        if *tid == self.r.ctor(ctor).type_id =>
                    {
                        if ps.len() != self.r.ctor(ctor).fields.len() {
                            self.note_unsupported("ctor_pat_arity_mismatch", pat.span);
                            return;
                        }
                        for (fi, sub_pat) in ps.iter().enumerate() {
                            let field_qty = self.open_ctor_field(ctor, fi, args, sub_pat.span);
                            self.bind_pat(sub_pat, &field_qty);
                        }
                    }
                    _ => {
                        self.note_unsupported("ctor_pat_mismatch", pat.span);
                    }
                }
            }
            PatKind::Struct(_, fields, _) => {
                let Some(&ctor) = self.r.pat_ctor.get(&pat.id) else {
                    self.note_unsupported("missing_pat_ctor", pat.span);
                    return;
                };
                match val {
                    QTy::Plain => self.bind_pat_from_pat_type(pat),
                    QTy::Con { con: TyCon::Adt(tid), args }
                        if *tid == self.r.ctor(ctor).type_id =>
                    {
                        if self.r.ctor(ctor).field_names.is_none() {
                            self.note_unsupported("missing_ctor_field_names", pat.span);
                            return;
                        }
                        for (fname, sub_pat, binder_id) in fields {
                            let Some(fi) = self.struct_field_index(ctor, fname) else {
                                self.note_unsupported("missing_struct_pat_field", pat.span);
                                return;
                            };
                            let field_span = sub_pat.as_ref().map(|p| p.span).unwrap_or(pat.span);
                            let field_qty = self.open_ctor_field(ctor, fi, args, field_span);
                            match sub_pat {
                                Some(sp) => self.bind_pat(sp, &field_qty),
                                None => {
                                    self.env.insert(*binder_id, field_qty);
                                }
                            }
                        }
                    }
                    _ => {
                        self.note_unsupported("struct_pat_mismatch", pat.span);
                    }
                }
            }
            PatKind::Record(fields, _rest) => match val {
                QTy::Plain => self.bind_pat_from_pat_type(pat),
                QTy::Record(row) => {
                    for (fname, sub_pat, binder_id) in fields {
                        let label = field_label(fname);
                        let field_span = sub_pat.as_ref().map(|p| p.span).unwrap_or(pat.span);
                        let Some(field_qty) = row.fields.get(&label) else {
                            self.note_unsupported("record_pat_missing_field", field_span);
                            return;
                        };
                        match sub_pat {
                            Some(sp) => self.bind_pat(sp, field_qty),
                            None => {
                                self.env.insert(*binder_id, field_qty.clone());
                            }
                        }
                    }
                }
                _ => {
                    self.note_unsupported("record_pat_mismatch", pat.span);
                }
            },
        }
    }

    fn walk_lambda_def(&mut self, lam_expr: &Expr, params: &[Param], body: &Block) -> Option<CallableId> {
        let lam_ty = self.expr_ty(lam_expr.id, lam_expr.span)?;
        let (param_tys, ret_ty, row_ty) = match lam_ty {
            Ty::Fn(ps, rt, row) => (ps, *rt, *row),
            _ => {
                self.note_unsupported("lambda_non_fn", lam_expr.span);
                return None;
            }
        };
        let spec = CallableSpec {
            origin: SummaryOrigin::Local(lam_expr.id),
            name: "<lambda>",
            name_span: lam_expr.span,
            source: self.source,
            params: params.iter().map(SpecParam::Decl).collect(),
            body: SpecBody::Block(body),
            param_types: SpecParamTypes::Tys(param_tys),
            ret_ty,
            row: SpecRow::Own(row_ty),
            ret_written: None,
            row_written: None,
            is_total: false,
            implicit_seed: None,
            loop_owner: Some(LoopOwner::Lambda(lam_expr.id)),
            own_params: Vec::new(),
            next_param_idx: self.next_param_idx,
            capture_mark: self.g.len(),
            returns: Returns::Own,
            shares_sink: None,
        };
        self.analyze_local_callable(&spec, None)
    }

    fn walk_local_fn(&mut self, f: &FnDecl) {
        if !f.contracts.is_empty() {
            self.note_unsupported("contract", f.span);
            return;
        }

        let Some(bty) = self.t.binder_types.get(&f.id).cloned() else {
            self.note_unsupported("missing_binder_type", f.name_span);
            return;
        };
        let (param_tys, ret_ty, row_ty) = match bty {
            Ty::Fn(ps, rt, row) => (ps, *rt, *row),
            _ => {
                self.note_unsupported("local_fn_non_fn", f.name_span);
                return;
            }
        };

        let mut own_params = Vec::new();
        let mut next_param_idx = self.next_param_idx;
        if let Some(gens) = self.t.local_schemes.get(&f.id) {
            for &var_id in gens {
                let kind = self.t.subst.var_kind(var_id);
                own_params.push((Some(zonk_ty(self.t, &Ty::Var(var_id))), next_param_idx, kind));
                next_param_idx += 1;
            }
        }

        let is_total = self.r.must_finish(f).is_some();
        let implicit_seed = (!is_total).then_some(SeedInfo {
            kind: SeedKind::LocalFn,
            source: self.source,
            span: f.name_span,
        });
        let spec = CallableSpec {
            origin: SummaryOrigin::Local(f.id),
            name: &f.name,
            name_span: f.name_span,
            source: self.source,
            params: f.params.iter().map(SpecParam::Decl).collect(),
            body: SpecBody::Block(&f.body),
            param_types: SpecParamTypes::Tys(param_tys),
            ret_ty,
            row: SpecRow::Own(row_ty),
            ret_written: f.ret.as_ref().map(|t| (WrittenKey::FnRet(f.id), t.span())),
            row_written: f.row.as_ref().map(|rw| (WrittenKey::FnRow(f.id), rw.span)),
            is_total,
            implicit_seed,
            loop_owner: Some(LoopOwner::LocalFn(f.id)),
            own_params,
            next_param_idx,
            capture_mark: self.g.len(),
            returns: Returns::Own,
            shares_sink: None,
        };
        let _ = self.analyze_local_callable(&spec, Some(f.id));
    }

    pub fn walk_expr(&mut self, e: &Expr) -> QTy {
        match &e.kind {
            ExprKind::Int(_) | ExprKind::Float(_) => {
                if let Some(proof) = self.t.proofs.get(&(e.id, UseAt::Expr)) {
                    if !proof.steps.is_empty() {
                        self.note_unsupported("literal_trait_impl", e.span);
                    }
                }
                QTy::Plain
            }
            ExprKind::Str(_) | ExprKind::Bool(_) | ExprKind::Unit => QTy::Plain,
            ExprKind::Break | ExprKind::Continue => QTy::Plain,
            ExprKind::Var(_) | ExprKind::Ctor(_) => self.walk_var(e),
            ExprKind::Call(callee, args) => {
                let arg_refs: Vec<&Expr> = args.iter().collect();
                self.walk_call(e, callee, &arg_refs)
            }
            ExprKind::Binary(BinOp::Pipe, lhs, rhs) => self.walk_pipe(e, lhs, rhs),
            ExprKind::Binary(op, lhs, rhs) => self.walk_binary(e, *op, lhs, rhs),
            ExprKind::Unary(op, inner) => self.walk_unary(e, *op, inner),
            ExprKind::Lambda(params, body) => match self.walk_lambda_def(e, params, body) {
                Some(cid) => self.use_group_callable(cid, &[], self.must_finish, e.span),
                None => QTy::Plain,
            },
            ExprKind::If(cond, then_b, else_e) => {
                let _ = self.walk_expr(cond);
                let Some(res_ty) = self.expr_ty(e.id, e.span) else {
                    return QTy::Plain;
                };
                let res = self.qualify(&res_ty, None, e.span);
                let t_qty = self.walk_block(then_b);
                self.fit(&t_qty, &res, EdgeWhy::Choice(e.span), e.span);
                if let Some(el) = else_e {
                    let e_qty = self.walk_expr(el);
                    self.fit(&e_qty, &res, EdgeWhy::Choice(e.span), e.span);
                }
                res
            }
            ExprKind::Match(scrut, arms) => {
                let scrut_qty = self.walk_expr(scrut);
                let Some(res_ty) = self.expr_ty(e.id, e.span) else {
                    return QTy::Plain;
                };
                let res = self.qualify(&res_ty, None, e.span);
                for arm in arms {
                    self.bind_pat(&arm.pat, &scrut_qty);
                    if let Some(guard) = &arm.guard {
                        let _ = self.walk_expr(guard);
                    }
                    let body_qty = self.walk_expr(&arm.body);
                    self.fit(&body_qty, &res, EdgeWhy::Choice(arm.span), arm.span);
                }
                res
            }
            ExprKind::Block(b) => self.walk_block(b),
            ExprKind::Array(items) => {
                let Some(res_ty) = self.expr_ty(e.id, e.span) else {
                    return QTy::Plain;
                };
                let prev_unsup = self.unsupported.len();
                let res = self.qualify(&res_ty, None, e.span);
                let elem_qty = match &res {
                    QTy::Array(el) => (**el).clone(),
                    _ => {
                        if self.unsupported.len() == prev_unsup {
                            self.note_unsupported("array_non_array_type", e.span);
                        }
                        return QTy::Plain;
                    }
                };
                for it in items {
                    let iq = self.walk_expr(it);
                    self.fit(&iq, &elem_qty, EdgeWhy::ArrayElem(it.span), it.span);
                }
                res
            }
            ExprKind::Index(base, idx) => {
                let prev_unsup = self.unsupported.len();
                let mut base_qty = self.walk_expr(base);
                let _ = self.walk_expr(idx);
                if self.unsupported.len() > prev_unsup {
                    return QTy::Plain;
                }
                if !self.t.part_reads.contains(&e.id) {
                    self.note_unsupported("index_trait", e.span);
                    return QTy::Plain;
                }
                if matches!(base_qty, QTy::Plain) {
                    // A base with parts that never arrives (`(return 1)["k"]`,
                    // `(return 1)[0]`) is read through the type recorded for it.
                    let base_ty = self.t.expr_types.get(&base.id).cloned();
                    let is_indexable = match &base_ty {
                        Some(Ty::Con(TyCon::Array, _)) => true,
                        Some(Ty::Con(TyCon::Adt(tid), _)) => is_prelude_dict(self.r, *tid),
                        Some(
                            Ty::Error
                            | Ty::Var(_)
                            | Ty::Rigid(_)
                            | Ty::Gen(_)
                            | Ty::Fn(..)
                            | Ty::Tuple(_)
                            | Ty::Record(_)
                            | Ty::RowEmpty
                            | Ty::RowExt(..)
                            | Ty::Con(
                                TyCon::Int
                                | TyCon::Float
                                | TyCon::I8
                                | TyCon::I16
                                | TyCon::I32
                                | TyCon::F32
                                | TyCon::U8
                                | TyCon::U16
                                | TyCon::U32
                                | TyCon::U64
                                | TyCon::Char
                                | TyCon::Bytes
                                | TyCon::Never
                                | TyCon::Bool
                                | TyCon::String
                                | TyCon::Unit
                                | TyCon::BF16
                                | TyCon::F16
                                | TyCon::Fin(_)
                                | TyCon::Cont
                                | TyCon::Cap(_)
                                | TyCon::Tensor
                                | TyCon::DynFin,
                                _,
                            ),
                        )
                        | None => false,
                    };
                    if let Some(bt) = base_ty.filter(|_| is_indexable) {
                        base_qty = self.qualify(&bt, None, e.span);
                        if self.unsupported.len() > prev_unsup {
                            return QTy::Plain;
                        }
                    }
                }
                self.step_index(&base_qty, None, e.span, "index_non_array")
            }
            ExprKind::Tuple(items) => {
                if items.is_empty() {
                    return QTy::Plain;
                }
                let qtys = items.iter().map(|it| self.walk_expr(it)).collect();
                QTy::Tuple(qtys)
            }
            ExprKind::Field(base, name, _nspan) => {
                let prev_unsup = self.unsupported.len();
                if let Some(binding) = self.fn_named_by(e) {
                    return self.instantiate_fn_binding(&binding, e.span);
                }
                if self.unsupported.len() > prev_unsup {
                    return QTy::Plain;
                }
                let mut base_qty = self.walk_expr(base);
                if self.unsupported.len() > prev_unsup {
                    return QTy::Plain;
                }
                if !self.t.part_reads.contains(&e.id) {
                    self.note_unsupported("field_not_part_read", e.span);
                    return QTy::Plain;
                }
                if matches!(base_qty, QTy::Plain) {
                    // A base with parts that never arrives (`(return 1).x`)
                    // is read through the type recorded for it.
                    let Some(base_ty @ (Ty::Tuple(_) | Ty::Record(_) | Ty::Con(TyCon::Adt(_), _))) =
                        self.t.expr_types.get(&base.id).cloned()
                    else {
                        self.note_unsupported("field_access_mismatch", e.span);
                        return QTy::Plain;
                    };
                    base_qty = self.qualify(&base_ty, None, e.span);
                    if self.unsupported.len() > prev_unsup {
                        return QTy::Plain;
                    }
                }
                self.step_field(&base_qty, name, e.span)
            }
            ExprKind::Record(fields) => {
                let mut map = BTreeMap::new();
                for f in fields {
                    let fq = self.walk_expr(&f.value);
                    if map.insert(field_label(&f.name), fq).is_some() {
                        self.note_unsupported("duplicate_record_field", f.name_span);
                    }
                }
                QTy::Record(Rc::new(QRow { fields: map, tail: None }))
            }
            ExprKind::RecordUpdate(base, fields) => {
                let base_qty = self.walk_expr(base);
                let field_qtys: Vec<(String, Span, QTy)> = fields
                    .iter()
                    .map(|f| (field_label(&f.name), f.value.span, self.walk_expr(&f.value)))
                    .collect();
                let Some(res_ty) = self.expr_ty(e.id, e.span) else {
                    return QTy::Plain;
                };
                let prev_unsup = self.unsupported.len();
                let res = self.qualify(&res_ty, None, e.span);
                if self.unsupported.len() > prev_unsup {
                    return QTy::Plain;
                }
                self.fit(&base_qty, &res, EdgeWhy::RecordUpdate(base.span), base.span);
                match &res {
                    QTy::Record(row) => {
                        for (label, fspan, fq) in &field_qtys {
                            match row.fields.get(label) {
                                Some(dst) => {
                                    self.fit(fq, dst, EdgeWhy::RecordUpdate(*fspan), *fspan);
                                }
                                None => {
                                    self.note_unsupported("record_update_missing_field", *fspan);
                                }
                            }
                        }
                    }
                    _ => {
                        self.note_unsupported("record_update_non_record_type", e.span);
                        return QTy::Plain;
                    }
                }
                res
            }
            ExprKind::StructLit { base, fields, .. } => {
                let prev_unsup = self.unsupported.len();
                let base_qty = base.as_deref().map(|b| (b.span, self.walk_expr(b)));
                let field_qtys: Vec<(&str, Span, QTy)> = fields
                    .iter()
                    .map(|f| (f.name.as_str(), f.value.span, self.walk_expr(&f.value)))
                    .collect();
                if self.unsupported.len() > prev_unsup {
                    return QTy::Plain;
                }
                let Some(&ctor) = self.r.struct_ctor.get(&e.id) else {
                    self.note_unsupported("missing_struct_ctor", e.span);
                    return QTy::Plain;
                };
                let Some(res_ty) = self.expr_ty(e.id, e.span) else {
                    return QTy::Plain;
                };
                let res = self.qualify(&res_ty, None, e.span);
                if self.unsupported.len() > prev_unsup {
                    return QTy::Plain;
                }
                let args = match &res {
                    QTy::Con { con: TyCon::Adt(tid), args }
                        if *tid == self.r.ctor(ctor).type_id =>
                    {
                        args.clone()
                    }
                    _ => {
                        self.note_unsupported("struct_lit_type_mismatch", e.span);
                        return QTy::Plain;
                    }
                };
                if let Some((bspan, bq)) = base_qty {
                    self.fit(&bq, &res, EdgeWhy::StructUpdate(bspan), bspan);
                }
                if self.r.ctor(ctor).field_names.is_none() {
                    self.note_unsupported("missing_ctor_field_names", e.span);
                    return QTy::Plain;
                }
                for (fname, fspan, fq) in &field_qtys {
                    let Some(fi) = self.struct_field_index(ctor, fname) else {
                        self.note_unsupported("missing_struct_lit_field", *fspan);
                        return QTy::Plain;
                    };
                    let declared = self.open_ctor_field(ctor, fi, &args, *fspan);
                    self.fit(fq, &declared, EdgeWhy::FieldInit(*fspan), *fspan);
                }
                res
            }
            ExprKind::While { cond, body } => {
                // Loop seed comes from `Typed.loop_sites`, not re-derived here.
                let _ = self.walk_expr(cond);
                let _ = self.walk_block(body);
                QTy::Plain
            }
            ExprKind::For { pat, iter, body } => self.walk_for(e, pat, iter, body),
            ExprKind::Return(val) => {
                if let Some(x) = val {
                    let xq = self.walk_expr(x);
                    let target = self.ret_target.clone();
                    self.fit(&xq, &target, EdgeWhy::Return(e.span), e.span);
                }
                QTy::Plain
            }
            ExprKind::Ascribe(x, te) => {
                let xq = self.walk_expr(x);
                let Some(res_ty) = self.expr_ty(e.id, e.span) else {
                    return QTy::Plain;
                };
                let Some(written) = self.t.written_types.get(&WrittenKey::Ascribe(e.id)).cloned() else {
                    self.note_unsupported("missing_written_type", te.span());
                    return QTy::Plain;
                };
                let ann_qty = self.qualify(&res_ty, Some(&written), te.span());
                self.fit(&xq, &ann_qty, EdgeWhy::WrittenMark(e.span), e.span);
                ann_qty
            }
            // Explicit unsupported arms (no wildcard): every deferred construct
            // is named so new AST variants cannot slip past unchecked.
            ExprKind::BigInt(_) => {
                self.note_unsupported("big_int", e.span);
                QTy::Plain
            }
            ExprKind::Hole(_) => {
                self.note_unsupported("hole_expr", e.span);
                QTy::Plain
            }
            ExprKind::Handle(body, h) => self.walk_handle(e, body, h),
            ExprKind::Assert(_) => {
                self.note_unsupported("assert_expr", e.span);
                QTy::Plain
            }
            ExprKind::Resume(args) => self.walk_resume(e, args),
            ExprKind::Interp(_) => {
                self.note_unsupported("interp_expr", e.span);
                QTy::Plain
            }
            ExprKind::Try(_) => {
                self.note_unsupported("try_expr", e.span);
                QTy::Plain
            }
            ExprKind::Placeholder => {
                self.note_unsupported("placeholder", e.span);
                QTy::Plain
            }
            ExprKind::Dict(entries) => {
                let Some(res_ty) = self.expr_ty(e.id, e.span) else {
                    return QTy::Plain;
                };
                let prev_unsup = self.unsupported.len();
                let res = self.qualify(&res_ty, None, e.span);
                if self.unsupported.len() > prev_unsup {
                    return QTy::Plain;
                }
                let Some((key_qty, val_qty)) = self.dict_parts(&res, e.span) else {
                    if self.unsupported.len() == prev_unsup {
                        self.note_unsupported("dict_lit_non_dict", e.span);
                    }
                    return QTy::Plain;
                };
                for (kx, vx) in entries {
                    let kq = self.walk_expr(kx);
                    let vq = self.walk_expr(vx);
                    self.fit_dict_key(&kq, &key_qty, kx.span);
                    self.fit(&vq, &val_qty, EdgeWhy::DictVal(vx.span), vx.span);
                }
                res
            }
            ExprKind::NamedArg { .. } => {
                self.note_unsupported("named_arg", e.span);
                QTy::Plain
            }
            ExprKind::Comprehension { .. } => {
                self.note_unsupported("comprehension", e.span);
                QTy::Plain
            }
        }
    }

    fn walk_var(&mut self, e: &Expr) -> QTy {
        let Some(res) = self.r.res.get(&e.id).copied() else {
            self.note_unsupported("unresolved_var", e.span);
            return QTy::Plain;
        };
        if let Res::Local(LocalId(b)) = res {
            if self.r.clause_op.contains_key(&b) {
                let Some(resume_fn) = self.build_resume_fn(b, e.span) else {
                    return QTy::Plain;
                };
                let ctx = QualCtx {
                    r: self.r,
                    t: self.t,
                    gen_map: &self.gen_map,
                    must_finish: self.must_finish,
                    source: self.source,
                    span: e.span,
                    line: self.line(e.span),
                    decl_args: None,
                };
                let tys: Rc<[Ty]> = match self.t.expr_types.get(&e.id) {
                    Some(Ty::Con(TyCon::Cont, inner)) => {
                        inner.iter().map(|t| ctx.recorded(t)).collect()
                    }
                    _ => Rc::from([]),
                };
                return QTy::Con {
                    con: TyCon::Cont,
                    args: QArgs { nodes: vec![QArg::Ty(resume_fn)], tys },
                };
            }
        }
        let prev_unsup = self.unsupported.len();
        if let Some(binding) = self.fn_named_by(e) {
            return self.instantiate_fn_binding(&binding, e.span);
        }
        if self.unsupported.len() > prev_unsup {
            return QTy::Plain;
        }
        match res {
            Res::Local(LocalId(b)) => {
                if let Some(q) = self.env.get(&b) {
                    return q.clone();
                }
                self.note_unsupported("unknown_local", e.span);
                QTy::Plain
            }
            Res::Value(v) => self.walk_value_ref(e, v),
        }
    }

    fn inst_summary(&mut self, summary: &Summary, args: &[Ty], use_sink: QId, span: Span) -> QTy {
        let line = self.line(span);
        let mut ctx = QualCtx {
            r: self.r,
            t: self.t,
            gen_map: &self.gen_map,
            must_finish: use_sink,
            source: self.source,
            span,
            line,
            decl_args: None,
        };
        match instantiate_summary(summary, args, span, &mut ctx, self.g) {
            Ok(q) => q,
            Err(u) => {
                self.unsupported.push(u);
                QTy::Plain
            }
        }
    }

    /// Instantiate an operation `h.op` on a named handler: take the effect's
    /// parameters directly from `h`'s capability arguments (nodes and recorded
    /// identities), qualify only the operation's own variables from `inst_args`,
    /// link any effect-row parameter slots with `cap_args`, and clear the copy's
    /// row since named labels live in no row.
    fn inst_cap_op_summary(
        &mut self,
        summary: &Summary,
        op: OpId,
        cap_args: &QArgs,
        inst_args: &[Ty],
        use_sink: QId,
        use_span: Span,
    ) -> QTy {
        let eff = self.r.op(op).effect;
        let np = self.r.effect(eff).param_kinds.len();
        if cap_args.nodes.len() != np || cap_args.tys.len() != np + 1 {
            self.note_unsupported("malformed_cap_type", use_span);
            return QTy::Plain;
        }
        if summary.params.len() < np || inst_args.len() < np {
            self.note_unsupported("missing_inst_arg", use_span);
            return QTy::Plain;
        }
        let line = self.line(use_span);
        let mut ctx = QualCtx {
            r: self.r,
            t: self.t,
            gen_map: &self.gen_map,
            must_finish: use_sink,
            source: self.source,
            span: use_span,
            line,
            decl_args: None,
        };
        let mut use_args =
            match qualify_type_args(&summary.params[np..], &inst_args[np..], &mut ctx, self.g) {
                Ok(u) => u,
                Err(u) => {
                    self.unsupported.push(u);
                    return QTy::Plain;
                }
            };
        for i in 0..np {
            let param_idx = summary.params[i].0;
            use_args.tys.insert(param_idx, cap_args.tys[i].clone());
            match &cap_args.nodes[i] {
                QArg::Ty(_) | QArg::RecordRow(_) => {
                    use_args.nodes.insert(param_idx, cap_args.nodes[i].clone());
                }
                QArg::EffectRow(_, row) => {
                    use_args.rows.insert(param_idx, Rc::clone(row));
                }
            }
        }
        let (qty, fresh) = match copy_with(
            &summary.interface,
            &summary.slots,
            &summary.params,
            &use_args,
            line,
            self.g,
        ) {
            Ok(pair) => pair,
            Err(u) => {
                self.unsupported.push(u);
                return QTy::Plain;
            }
        };
        apply_summary(&summary.solved, &fresh, use_sink, use_span, self.g);
        match qty {
            QTy::Fn { params, ret, own, row } => {
                if np > 0 {
                    if let Some(label) = row.labels.first() {
                        if let Err(kind) = sub_label_args(
                            &label.args,
                            cap_args,
                            &self.t.param_flow,
                            EdgeWhy::Arg(use_span),
                            self.g,
                        ) {
                            self.note_unsupported(kind, use_span);
                        }
                    }
                }
                QTy::Fn { params, ret, own, row: Rc::new(ERow::default()) }
            }
            other => other,
        }
    }

    fn instantiate_fn_binding(&mut self, binding: &FnBinding, use_span: Span) -> QTy {
        let copy_sink = binding
            .anns
            .first()
            .map(|a| a.let_sink)
            .unwrap_or(self.must_finish);
        let mut cur = match &binding.target {
            FnTarget::PrevDef { target, val_expr_id, cap_args } => {
                let target = *target;
                let val_expr_id = *val_expr_id;
                let Some(summary) = self.summaries.get(&target).cloned() else {
                    self.note_unsupported("unsummarized_alias_def", use_span);
                    return QTy::Plain;
                };
                let args: Vec<Ty> = match target {
                    ValueRef::Def(_) | ValueRef::Op(_) => self
                        .t
                        .insts
                        .get(&val_expr_id)
                        .map(|i| i.args.clone())
                        .unwrap_or_default(),
                    ValueRef::Ctor(_) | ValueRef::Builtin(_) => self
                        .t
                        .extra_inst_args
                        .get(&val_expr_id)
                        .map(|vs| zonk_tys(self.t, vs))
                        .unwrap_or_default(),
                    _ => Vec::new(),
                };
                match (target, cap_args) {
                    (ValueRef::Op(op), Some(cargs)) => {
                        self.inst_cap_op_summary(&summary, op, cargs, &args, copy_sink, use_span)
                    }
                    _ => self.inst_summary(&summary, &args, copy_sink, use_span),
                }
            }
            FnTarget::Group { id, val_expr_id, is_local } => {
                let (id, val_expr_id, is_local) = (*id, *val_expr_id, *is_local);
                let args: Vec<Ty> = match (val_expr_id, is_local) {
                    (Some(eid), true) => self.local_fn_inst_args(id, eid),
                    (Some(eid), false) => self
                        .t
                        .insts
                        .get(&eid)
                        .map(|i| i.args.clone())
                        .unwrap_or_default(),
                    (None, _) => Vec::new(),
                };
                self.use_group_callable(id, &args, copy_sink, use_span)
            }
        };
        for ann in &binding.anns {
            let line = self.sources.get(ann.let_source).line_col(ann.ann_span.start).line;
            let mut ctx = QualCtx {
                r: self.r,
                t: self.t,
                gen_map: &ann.let_gen_map,
                must_finish: ann.let_sink,
                source: ann.let_source,
                span: ann.ann_span,
                line,
                decl_args: None,
            };
            let ann_qty = match qualify_ty(&ann.pat_ty, Some(&ann.written), &mut ctx, self.g) {
                Ok(q) => q,
                Err(u) => {
                    self.unsupported.push(u);
                    return QTy::Plain;
                }
            };
            self.fit(&cur, &ann_qty, EdgeWhy::WrittenMark(ann.let_span), ann.let_span);
            cur = ann_qty;
        }
        cur
    }

    /// A use of a top-level name that `fn_named_by` does not know as a
    /// function of this or an earlier group.
    fn walk_value_ref(&mut self, e: &Expr, v: ValueRef) -> QTy {
        match self.value_ref_at(e, v) {
            ValueRef::Def(d) => {
                let di = self.r.def(d);
                if di.kind == DefKind::Let {
                    self.note_unsupported("top_level_let_use", e.span);
                } else {
                    self.note_unsupported("def_without_summary", e.span);
                }
                QTy::Plain
            }
            ValueRef::Builtin(_) => {
                self.note_unsupported("builtin_without_summary", e.span);
                QTy::Plain
            }
            ValueRef::Op(_) => {
                self.note_unsupported("op_without_summary", e.span);
                QTy::Plain
            }
            ValueRef::Ctor(c) => {
                // Constructors with fields are handled by `fn_named_by` via
                // their declared summary; nullary constructors are values of
                // their type with arguments qualified fresh from `extra_inst_args`.
                let ci = self.r.ctor(c);
                if !ci.fields.is_empty() {
                    self.note_unsupported("ctor_without_summary", e.span);
                    return QTy::Plain;
                }
                let type_id = ci.type_id;
                let inst_args = self
                    .t
                    .extra_inst_args
                    .get(&e.id)
                    .map(|vs| zonk_tys(self.t, vs))
                    .unwrap_or_default();
                let ty = Ty::Con(TyCon::Adt(type_id), inst_args);
                self.qualify(&ty, None, e.span)
            }
            ValueRef::Method(..) => {
                self.note_unsupported("trait_method_value", e.span);
                QTy::Plain
            }
        }
    }

    fn walk_pipe(&mut self, e: &Expr, lhs: &Expr, rhs: &Expr) -> QTy {
        if self.t.dot_calls.contains_key(&e.id) {
            self.note_unsupported("dot_call", e.span);
            return QTy::Plain;
        }
        if self.r.pipe_placeholders.contains(&e.id) {
            if let ExprKind::Call(f, args) = &rhs.kind {
                let all: Vec<&Expr> = args
                    .iter()
                    .map(|a| if matches!(a.kind, ExprKind::Placeholder) { lhs } else { a })
                    .collect();
                return self.walk_call(e, f, &all);
            }
        }
        match &rhs.kind {
            ExprKind::Call(f, args) => {
                let mut all = Vec::with_capacity(args.len() + 1);
                all.push(lhs);
                all.extend(args.iter());
                self.walk_call(e, f, &all)
            }
            _ => self.walk_call(e, rhs, &[lhs]),
        }
    }

    fn walk_call(&mut self, e: &Expr, callee: &Expr, args: &[&Expr]) -> QTy {
        if self.t.dot_calls.contains_key(&e.id) {
            self.note_unsupported("dot_call", e.span);
            return QTy::Plain;
        }
        if self.t.dot_args.contains_key(&e.id) {
            self.note_unsupported("default_or_named_args", e.span);
            return QTy::Plain;
        }
        let callee_qty = self.walk_expr(callee);
        let arg_qtys: Vec<(QTy, Span)> = args.iter().map(|a| (self.walk_expr(a), a.span)).collect();
        self.finish_call(Some(e.id), callee_qty, &arg_qtys, e.span)
    }

    /// Shared tail of a call (direct call, pipe, `resume`, `with`, or the one
    /// use of a handler clause): unwrap a continuation value if needed, check
    /// arity, fit each argument into its parameter, link the callee's effect
    /// row with the ambient row, add the callee's own qualifier into the
    /// ambient, and return the result type.
    fn finish_call(
        &mut self,
        call_id: Option<NodeId>,
        callee_qty: QTy,
        args: &[(QTy, Span)],
        call_span: Span,
    ) -> QTy {
        let callee_qty = match callee_qty {
            QTy::Con { con: TyCon::Cont, mut args } if args.nodes.len() == 1 => {
                match args.nodes.pop() {
                    Some(QArg::Ty(inner)) => inner,
                    _ => {
                        self.note_unsupported("malformed_cont_type", call_span);
                        return QTy::Plain;
                    }
                }
            }
            other => other,
        };
        match callee_qty {
            QTy::Fn { params, ret, own, row } => {
                if args.len() != params.len() {
                    self.note_unsupported("call_arity_mismatch", call_span);
                    return QTy::Plain;
                }
                for ((aq, arg_span), pq) in args.iter().zip(params.iter()) {
                    self.fit(aq, pq, EdgeWhy::Arg(*arg_span), *arg_span);
                }
                self.link_row(call_id, &row, call_span);
                self.g.edge(own, self.ambient, EdgeWhy::Call(call_span));
                *ret
            }
            _ => {
                if self.unsupported.is_empty() {
                    self.note_unsupported("indirect_call_shape", call_span);
                }
                QTy::Plain
            }
        }
    }

    fn walk_binary(&mut self, e: &Expr, op: BinOp, lhs: &Expr, rhs: &Expr) -> QTy {
        let lq = self.walk_expr(lhs);
        let rq = self.walk_expr(rhs);
        match op {
            BinOp::And | BinOp::Or => QTy::Plain,
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                if lq.contains_fn() || rq.contains_fn() {
                    self.note_unsupported("binary_non_plain", e.span);
                }
                QTy::Plain
            }
            BinOp::Mod => {
                // Floored `%` is a primitive `Int` operator (no trait instance).
                if lq.contains_fn() || rq.contains_fn() {
                    self.note_unsupported("binary_non_plain", e.span);
                }
                QTy::Plain
            }
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Concat => {
                self.walk_trait_op(e.id, e.span, &[&lq, &rq], "binary_trait_fn_type")
            }
            BinOp::MatMul => {
                self.note_unsupported("matmul", e.span);
                QTy::Plain
            }
            BinOp::Pipe => unreachable!("handled in walk_expr"),
        }
    }

    fn walk_unary(&mut self, e: &Expr, op: UnOp, inner: &Expr) -> QTy {
        let iq = self.walk_expr(inner);
        match op {
            UnOp::Not => QTy::Plain,
            UnOp::Neg => self.walk_trait_op(e.id, e.span, &[&iq], "unary_trait_fn_type"),
        }
    }

    /// Check an operator resolved through a trait method (arithmetic, `++`,
    /// unary `-`, or compound assignment `op=`): reject function-typed
    /// operands, missing or non-method instances, and non-total trait methods,
    /// then return the qualified result type from `insts[id]`.
    fn walk_trait_op(
        &mut self,
        id: NodeId,
        span: Span,
        operands: &[&QTy],
        fn_type_kind: &'static str,
    ) -> QTy {
        if operands.iter().any(|q| q.contains_fn()) {
            self.note_unsupported(fn_type_kind, span);
            return QTy::Plain;
        }
        let Some(inst) = self.t.insts.get(&id) else {
            self.note_unsupported("op_missing_trait_inst", span);
            return QTy::Plain;
        };
        let Target::Value(ValueRef::Method(tr, mi)) = inst.target else {
            self.note_unsupported("op_missing_trait_inst", span);
            return QTy::Plain;
        };
        let is_total = self
            .r
            .trait_(tr)
            .methods
            .get(mi as usize)
            .is_some_and(|m| m.is_total);
        if !is_total {
            self.note_unsupported("op_non_total_trait", span);
            return QTy::Plain;
        }
        let res_ty = match &inst.ty {
            Ty::Fn(_, ret, _) => (**ret).clone(),
            Ty::Var(_)
            | Ty::Rigid(_)
            | Ty::Gen(_)
            | Ty::Con(..)
            | Ty::Tuple(_)
            | Ty::Record(_)
            | Ty::RowEmpty
            | Ty::RowExt(..)
            | Ty::Error => {
                self.note_unsupported("op_non_fn_inst", span);
                return QTy::Plain;
            }
        };
        self.qualify(&res_ty, None, span)
    }

    /// Recorded identities of an operation's own quantified variables in one
    /// handler clause, found by matching `op_schemes[op]` against the clause's
    /// pattern types and `resume`'s parameter type. Any variable not met stands
    /// in no label and gets `Unit`.
    fn clause_op_tys(&self, op: OpId, clause: &OpClause, span: Span) -> Vec<Ty> {
        let Some(sc) = self.t.op_schemes.get(op.index()) else {
            return Vec::new();
        };
        let eff_params = self.r.effect(self.r.op(op).effect).param_kinds.len();
        let own_count = sc.kinds.len().saturating_sub(eff_params);
        if own_count == 0 {
            return Vec::new();
        }
        let mut found: Vec<Option<Ty>> = vec![None; own_count];
        if let Ty::Fn(param_tys, ret_ty, _) = &sc.ty {
            for (scheme_p, pat) in param_tys.iter().zip(&clause.params) {
                if let Some(actual_p) = self.t.pat_types.get(&pat.id) {
                    match_gen_tys(scheme_p, actual_p, eff_params, &mut found);
                }
            }
            if let Some(Ty::Fn(rparams, _, _)) = self.t.binder_types.get(&clause.resume_id) {
                if let Some(actual_ret) = rparams.first() {
                    match_gen_tys(ret_ty, actual_ret, eff_params, &mut found);
                }
            }
        }
        let ctx = QualCtx {
            r: self.r,
            t: self.t,
            gen_map: &self.gen_map,
            must_finish: self.must_finish,
            source: self.source,
            span,
            line: self.line(span),
            decl_args: None,
        };
        found
            .into_iter()
            .map(|opt| opt.map(|ty| ctx.recorded(&ty)).unwrap_or_else(Ty::unit))
            .collect()
    }

    /// Build declaration arguments for an operation's scheme as seen from a
    /// handler clause or a `resume` mention: the effect's parameters come from
    /// `label_args`, and the operation's own variables get `Plain` (for types)
    /// or fresh row nodes (unseeded in an operand, directed into the holding
    /// function's sink in a `resume` result) paired with `op_own_tys`.
    fn op_clause_decl_args(
        &mut self,
        op: OpId,
        label_args: &QArgs,
        op_own_tys: &[Ty],
        sink_for_row: Option<QId>,
        span: Span,
    ) -> Option<QArgs> {
        let Some(sc) = self.t.op_schemes.get(op.index()) else {
            self.note_unsupported("missing_op_scheme", span);
            return None;
        };
        let np = self.r.effect(self.r.op(op).effect).param_kinds.len();
        if label_args.nodes.len() != np || label_args.tys.len() != np {
            self.note_unsupported("malformed_effect_label", span);
            return None;
        }
        let mut nodes = Vec::with_capacity(sc.kinds.len());
        nodes.extend(label_args.nodes.iter().cloned());
        let mut tys = Vec::with_capacity(sc.kinds.len());
        tys.extend(label_args.tys.iter().cloned());
        for (j, &kind) in sc.kinds.iter().skip(np).enumerate() {
            tys.push(op_own_tys.get(j).cloned().unwrap_or_else(Ty::unit));
            match kind {
                Kind::Type => nodes.push(QArg::Ty(QTy::Plain)),
                Kind::EffectRow => {
                    let q = self.g.fresh();
                    if let Some(sink) = sink_for_row {
                        self.g.edge(q, sink, EdgeWhy::WrittenMark(span));
                    }
                    nodes.push(QArg::EffectRow(q, Rc::new(ERow::default())));
                }
                Kind::RecordRow => {
                    self.note_unsupported("op_own_record_row", span);
                    return None;
                }
            }
        }
        Some(QArgs { nodes, tys: Rc::from(tys) })
    }

    fn read_op_clause_params(
        &mut self,
        op: OpId,
        label_args: &QArgs,
        op_own_tys: &[Ty],
        span: Span,
    ) -> Option<Vec<QTy>> {
        let decl_args = self.op_clause_decl_args(op, label_args, op_own_tys, None, span)?;
        let line = self.line(span);
        let ctx = QualCtx {
            r: self.r,
            t: self.t,
            gen_map: &self.gen_map,
            must_finish: self.must_finish,
            source: self.source,
            span,
            line,
            decl_args: None,
        };
        let params = (0..self.r.op(op).sig.params.len())
            .map(|i| declared_op_type(op, OpSlot::Operand(i), &decl_args, &ctx, self.g))
            .collect();
        match params {
            Ok(ps) => Some(ps),
            Err(u) => {
                self.unsupported.push(u);
                None
            }
        }
    }

    /// Make one node for each of `parts`, meaning "running this part of the
    /// `handle` may loop", with an edge into the `handle`'s own node `handler`
    /// and a seed for each loop site recorded inside the part's span.
    ///
    /// Inference records a loop site under the callable around it and says
    /// nothing about handlers, so the site's span decides which part it is in.
    /// That relies on three things:
    /// - A part's span covers its patterns, where a site can lie as well.
    /// - A site in a callable nested in the part has another owner. It is not
    ///   looked at here, and counts where that callable is called.
    /// - All parts of a `handle` that the compiler wrote may have one span, so
    ///   a site with exactly a part's span lies in it, and a site in several
    ///   parts seeds each.
    ///
    /// The sites are taken in the order they were recorded, whatever part they
    /// are in: of loops equally far away, the first one seeded is reported.
    fn handler_parts(
        &mut self,
        handler: QId,
        parts: &[(HandlerPart, Span)],
    ) -> HashMap<HandlerPart, QId> {
        let nodes: Vec<QId> = parts
            .iter()
            .map(|&(part, span)| {
                let node = self.g.fresh();
                self.g.edge(node, handler, EdgeWhy::HandlerPart(part, span));
                node
            })
            .collect();
        if let Some(owner) = self.current_owner {
            for seed in recorded_seeds(self.loop_sites_by_owner, owner) {
                for (&node, &(_, span)) in nodes.iter().zip(parts) {
                    if span_contains(span, seed.span) {
                        self.g.seed(node, seed);
                    }
                }
            }
        }
        parts.iter().map(|&(part, _)| part).zip(nodes).collect()
    }

    /// Run `walk` with the node `part` of a `handle` as the ambient.
    fn in_part<T>(&mut self, part: QId, walk: impl FnOnce(&mut Self) -> T) -> T {
        let saved_ambient = std::mem::replace(&mut self.ambient, part);
        let out = walk(self);
        self.ambient = saved_ambient;
        out
    }

    /// The one use of an operation clause or `return` clause: a call with
    /// `args` that runs in `part` and gives the handler's result `r_qty`.
    /// When `label_link` is given, links the handler's own label argument nodes
    /// both ways with the copy's corresponding nodes from the clause's fresh
    /// label arguments (carrying what performers pass without re-reading the
    /// operation's declaration).
    #[allow(clippy::too_many_arguments)]
    fn run_handler_callable(
        &mut self,
        cid: CallableId,
        args: &[(QTy, Span)],
        label_link: Option<(&QArgs, &QArgs)>,
        part: QId,
        r_qty: &QTy,
        span: Span,
    ) {
        let copy = self.use_group_callable(cid, &[], self.must_finish, span);
        if let Some((handler_args, clause_args)) = label_link {
            if let Some(use_rec) = self.group.uses.last().filter(|u| u.callee == cid) {
                let rec = &self.group.callables[cid.0];
                let mut slot_map = HashMap::with_capacity(rec.slots.len());
                for (slot, &fresh_q) in rec.slots.iter().zip(&use_rec.fresh_slots) {
                    slot_map.insert(slot.q, fresh_q);
                }
                match clause_args.instantiate(&slot_map, &UseArgs::default(), &[], self.line(span))
                {
                    Ok(copy_args) => {
                        if let Err(kind) = sub_label_args(
                            handler_args,
                            &copy_args,
                            &self.t.param_flow,
                            EdgeWhy::Arg(span),
                            self.g,
                        ) {
                            self.note_unsupported(kind, span);
                        }
                    }
                    Err(u) => self.unsupported.push(u),
                }
            }
        }
        let value = self.in_part(part, |w| w.finish_call(None, copy, args, span));
        self.fit(&value, r_qty, EdgeWhy::Ret(span), span);
    }

    /// Analyze `handle body { clauses }`.
    ///
    /// Running a `handle` may loop if running any part of it may: the handled
    /// body, an operation clause, `return`, or `finally`. So the `handle` has a
    /// node of its own (`h_node`) with an edge into the ambient, and each part
    /// has a node with an edge into that one.
    ///
    /// `resume` runs the rest of the handled body, from which every part can be
    /// reached: a later operation runs its clause, and the end runs `return` and
    /// `finally`. So the own qualifier of `resume` (`k_node`) may loop if the
    /// `handle` may. That is one edge from `h_node`, with a reason of its own
    /// (`EdgeWhy::Resume`), and nothing else says so.
    ///
    /// The body (or `return`), every clause, and every `resume` give one result,
    /// `r_qty`, which is the value of the `handle`. The state is one cell that
    /// all clauses, `return`, and `finally` share.
    fn walk_handle(&mut self, e: &Expr, body: &Expr, h: &Handler) -> QTy {
        let Some(info) = self.t.handlers.get(&e.id).cloned() else {
            self.note_unsupported("handler_without_info", e.span);
            return QTy::Plain;
        };

        let prev_unsup = self.unsupported.len();
        // The state's initial expression runs outside the handler, under the
        // enclosing ambient.
        let state_init = if let Some((state_id, _, init)) = &h.state {
            let init_qty = self.walk_expr(init);
            if self.unsupported.len() > prev_unsup {
                return QTy::Plain;
            }
            Some((*state_id, init.span, init_qty))
        } else {
            None
        };

        // All nodes of the `handle` itself are made before the first clause is
        // prepared, so that every clause sees them as captured outer nodes.
        let h_node = self.g.fresh();
        self.g.edge(h_node, self.ambient, EdgeWhy::Handle(e.span));
        let k_node = self.g.fresh();
        self.g.edge(h_node, k_node, EdgeWhy::Resume(e.span));
        let r_qty = self.qualify(&info.result_ty, None, e.span);
        let handler_label_args = if let Some(eff) = info.effect {
            let param_kinds = &self.r.effect(eff).param_kinds;
            if info.effect_args.len() != param_kinds.len() {
                self.note_unsupported("malformed_effect_label", e.span);
                return QTy::Plain;
            }
            if param_kinds.is_empty() {
                QArgs::default()
            } else {
                self.qualify_effect_args(&info.effect_args, param_kinds, e.span)
            }
        } else {
            QArgs::default()
        };

        let state_cell = if let Some((state_id, init_span, init_qty)) = state_init {
            let Some(state_ty) = info.state_ty.as_ref() else {
                self.note_unsupported("missing_handler_state_type", init_span);
                return QTy::Plain;
            };
            let cell = self.qualify(state_ty, None, init_span);
            if self.unsupported.len() > prev_unsup {
                return QTy::Plain;
            }
            self.fit(&init_qty, &cell, EdgeWhy::VarInit(init_span), init_span);
            Some((state_id, cell))
        } else {
            None
        };

        let mut clause_ops: Vec<OpId> = Vec::with_capacity(h.clauses.len());
        for c in &h.clauses {
            let Some(&op) = self.r.clause_op.get(&c.resume_id) else {
                self.note_unsupported("missing_clause_op", c.span);
                return QTy::Plain;
            };
            clause_ops.push(op);
        }
        let ret_span = h.ret.as_ref().map(|(pat, ret_expr)| {
            Span::new(
                pat.span.start.min(ret_expr.span.start),
                pat.span.end.max(ret_expr.span.end),
            )
        });
        let mut parts = vec![(HandlerPart::Body, body.span)];
        parts.extend(
            h.clauses.iter().zip(&clause_ops).map(|(c, &op)| (HandlerPart::Clause(op), c.span)),
        );
        parts.extend(ret_span.map(|span| (HandlerPart::Return, span)));
        parts.extend(h.finally.as_ref().map(|fin| (HandlerPart::Finally, fin.span)));
        let parts = self.handler_parts(h_node, &parts);

        if self.unsupported.len() > prev_unsup {
            return QTy::Plain;
        }

        // Handling an effect that can carry itself is recorded as a loop of the
        // whole `handle`.
        if let Some(owner) = self.current_owner {
            for seed in recorded_seeds(self.loop_sites_by_owner, owner) {
                if seed.kind == SeedKind::SelfRefEffect && seed.span == e.span {
                    self.g.seed(h_node, seed);
                }
            }
        }

        // Bind every name the `handle` brings into scope. Where a name can be
        // used was settled when names were resolved, and each has an id of its
        // own, so all of them can stay bound from here on.
        if let (Some(eff), Some((as_id, _, _))) = (info.effect, &h.as_name) {
            let np = self.r.effect(eff).param_kinds.len();
            let Some(Ty::Con(TyCon::Cap(e2), cargs)) = self.t.binder_types.get(as_id).cloned()
            else {
                self.note_unsupported("malformed_cap_type", e.span);
                return QTy::Plain;
            };
            if e2 != eff || cargs.len() != np + 1 {
                self.note_unsupported("malformed_cap_type", e.span);
                return QTy::Plain;
            }
            let ctx = QualCtx {
                r: self.r,
                t: self.t,
                gen_map: &self.gen_map,
                must_finish: self.must_finish,
                source: self.source,
                span: e.span,
                line: self.line(e.span),
                decl_args: None,
            };
            let mut cap_tys: Vec<Ty> = handler_label_args.tys.to_vec();
            cap_tys.push(ctx.recorded(&cargs[np]));
            self.env.insert(
                *as_id,
                QTy::Con {
                    con: TyCon::Cap(eff),
                    args: QArgs {
                        nodes: handler_label_args.nodes.clone(),
                        tys: Rc::from(cap_tys),
                    },
                },
            );
        }
        if let Some((state_id, cell)) = state_cell {
            for c in &h.clauses {
                self.env.insert(c.state_id, cell.clone());
            }
            self.env.insert(state_id, cell);
        }
        let outer_row = Rc::clone(&self.ambient_row);
        let clause_own_tys: Vec<Vec<Ty>> = h
            .clauses
            .iter()
            .zip(&clause_ops)
            .map(|(c, &op)| self.clause_op_tys(op, c, c.span))
            .collect();
        for (c, own_tys) in h.clauses.iter().zip(&clause_own_tys) {
            self.resume_handlers.insert(
                c.resume_id,
                ResumeInfo {
                    k: k_node,
                    ret: r_qty.clone(),
                    label_args: handler_label_args.clone(),
                    outer_row: Rc::clone(&outer_row),
                    op_own_tys: own_tys.clone(),
                },
            );
        }

        let body_row = match info.effect {
            Some(eff) if h.as_name.is_none() && !handler_label_args.nodes.is_empty() => {
                let mut labels = Vec::with_capacity(outer_row.labels.len() + 1);
                labels.push(ELabel { effect: eff, args: handler_label_args.clone() });
                labels.extend(outer_row.labels.iter().cloned());
                Rc::new(ERow { labels, tail: outer_row.tail })
            }
            _ => Rc::clone(&outer_row),
        };
        let saved_body_row = self.set_ambient_row(body_row);
        let body_qty = self.in_part(parts[&HandlerPart::Body], |w| w.walk_expr(body));
        self.restore_ambient_row(saved_body_row);

        // `return` clause as a small callable used once, or fit the body into the result.
        if let (Some((pat, ret_expr)), Some(ret_span)) = (&h.ret, ret_span) {
            let spec = CallableSpec {
                origin: SummaryOrigin::Local(pat.id),
                name: "<return>",
                name_span: ret_span,
                source: self.source,
                params: vec![SpecParam::Pat(pat)],
                body: SpecBody::Expr(ret_expr),
                param_types: SpecParamTypes::Tys(vec![info.body_ty.clone()]),
                ret_ty: info.result_ty.clone(),
                row: SpecRow::Of(Rc::clone(&outer_row)),
                ret_written: None,
                row_written: None,
                is_total: false,
                implicit_seed: None,
                loop_owner: None,
                own_params: Vec::new(),
                next_param_idx: self.next_param_idx,
                capture_mark: self.g.len(),
                returns: Returns::Enclosing,
                shares_sink: Some(self.must_finish),
            };
            let cid = self.analyze_local_callable(&spec, None);
            if let Some(cid) = cid {
                let part = parts[&HandlerPart::Return];
                self.run_handler_callable(
                    cid,
                    &[(body_qty, ret_span)],
                    None,
                    part,
                    &r_qty,
                    ret_span,
                );
            }
        } else {
            self.fit(&body_qty, &r_qty, EdgeWhy::Ret(body.span), body.span);
        }

        // Each operation clause is a callable used once, here. It is a callable
        // so that its operands are inputs, as a function's parameters are: what
        // an operand carries is handed in to the functions nested in the clause.
        // The use hands over nothing (`Plain` fits every operand) because the
        // declaration is read once for the clause's own parameters. What a
        // performer passes through the effect's arguments arrives by linking the
        // handler's label argument nodes with the copy's nodes for the clause's
        // fresh label arguments.
        for ((c, &op), own_tys) in h.clauses.iter().zip(&clause_ops).zip(&clause_own_tys) {
            // Take `capture_mark` before qualifying the clause's label arguments
            // and reading its operand types so they count as the clause's own
            // inputs rather than captured outer nodes.
            let capture_mark = self.g.len();
            let clause_label_args = match info.effect {
                Some(eff)
                    if !handler_label_args.nodes.is_empty()
                        && !self.r.op(op).sig.params.is_empty() =>
                {
                    let param_kinds = &self.r.effect(eff).param_kinds;
                    Some(self.qualify_effect_args(&info.effect_args, param_kinds, c.span))
                }
                _ => None,
            };
            let op_label_args = clause_label_args.as_ref().unwrap_or(&handler_label_args);
            let clause_param_qtys = self.read_op_clause_params(op, op_label_args, own_tys, c.span);
            let cid = if let Some(pqs) = clause_param_qtys {
                let spec = CallableSpec {
                    origin: SummaryOrigin::Local(c.resume_id),
                    name: &self.r.op(op).name,
                    name_span: c.span,
                    source: self.source,
                    params: c.params.iter().map(SpecParam::Pat).collect(),
                    body: SpecBody::Expr(&c.body),
                    param_types: SpecParamTypes::Qtys(pqs),
                    ret_ty: info.result_ty.clone(),
                    row: SpecRow::Of(Rc::clone(&outer_row)),
                    ret_written: None,
                    row_written: None,
                    is_total: false,
                    implicit_seed: None,
                    loop_owner: None,
                    own_params: Vec::new(),
                    next_param_idx: self.next_param_idx,
                    capture_mark,
                    returns: Returns::Enclosing,
                    shares_sink: Some(self.must_finish),
                };
                self.analyze_local_callable(&spec, None)
            } else {
                None
            };
            if let Some(cid) = cid {
                let args = vec![(QTy::Plain, c.span); c.params.len()];
                let part = parts[&HandlerPart::Clause(op)];
                let label_link = clause_label_args.as_ref().map(|ca| (&handler_label_args, ca));
                self.run_handler_callable(cid, &args, label_link, part, &r_qty, c.span);
            }
        }

        if let Some(fin) = &h.finally {
            let _ = self.in_part(parts[&HandlerPart::Finally], |w| w.walk_expr(&fin.body));
        }

        r_qty
    }

    /// Build the function value of `resume` anew at one mention: parameter from
    /// the operation's declared result type (marks held against the current
    /// function's sink, own row variables directed into that sink), result and
    /// own qualifier from the `handle`.
    fn build_resume_fn(&mut self, resume_id: NodeId, span: Span) -> Option<QTy> {
        let (Some(info), Some(&op)) =
            (self.resume_handlers.get(&resume_id).cloned(), self.r.clause_op.get(&resume_id))
        else {
            self.note_unsupported("unknown_resume", span);
            return None;
        };
        let decl_args = self.op_clause_decl_args(
            op,
            &info.label_args,
            &info.op_own_tys,
            Some(self.must_finish),
            span,
        )?;
        let line = self.line(span);
        let ctx = QualCtx {
            r: self.r,
            t: self.t,
            gen_map: &self.gen_map,
            must_finish: self.must_finish,
            source: self.source,
            span,
            line,
            decl_args: None,
        };
        let res_param = match declared_op_type(op, OpSlot::Result, &decl_args, &ctx, self.g) {
            Ok(q) => q,
            Err(u) => {
                self.unsupported.push(u);
                return None;
            }
        };
        Some(QTy::Fn {
            params: vec![res_param],
            ret: Box::new(info.ret),
            own: info.k,
            row: info.outer_row,
        })
    }

    fn walk_resume(&mut self, e: &Expr, args: &[Expr]) -> QTy {
        let Some(&resume_id) = self.r.resume_of.get(&e.id) else {
            self.note_unsupported("unknown_resume", e.span);
            return QTy::Plain;
        };
        let Some(resume_fn) = self.build_resume_fn(resume_id, e.span) else {
            return QTy::Plain;
        };
        let arg_qtys: Vec<(QTy, Span)> = if args.is_empty() {
            vec![(QTy::Plain, e.span)]
        } else {
            args.iter().map(|a| (self.walk_expr(a), a.span)).collect()
        };
        self.finish_call(Some(e.id), resume_fn, &arg_qtys, e.span)
    }

    fn walk_for(&mut self, e: &Expr, pat: &Pat, iter: &Expr, body: &Block) -> QTy {
        let prev_unsup = self.unsupported.len();
        let mut iter_qty = self.walk_expr(iter);
        if self.unsupported.len() > prev_unsup {
            return QTy::Plain;
        }
        let Some(iter_ty) = self.expr_ty(iter.id, iter.span) else {
            return QTy::Plain;
        };
        let elem_qty = match &iter_ty {
            Ty::Error => {
                self.note_unsupported("error_type", iter.span);
                return QTy::Plain;
            }
            Ty::Con(TyCon::Array, _) => {
                if matches!(iter_qty, QTy::Plain) {
                    // An array value that never arrives (`for f in return 1 { .. }`)
                    // is opened from the type recorded for the iterated expression.
                    iter_qty = self.qualify(&iter_ty, None, iter.span);
                    if self.unsupported.len() > prev_unsup {
                        return QTy::Plain;
                    }
                }
                match iter_qty {
                    QTy::Array(el) => *el,
                    QTy::Plain
                    | QTy::Param(_)
                    | QTy::Fn { .. }
                    | QTy::Tuple(_)
                    | QTy::Con { .. }
                    | QTy::Record(_) => {
                        self.note_unsupported("for_array_mismatch", iter.span);
                        return QTy::Plain;
                    }
                }
            }
            Ty::Con(TyCon::Adt(tid), _) if is_prelude_finite_collection(self.r, *tid) => {
                let Some(raw_item_ty) = self.t.for_items.get(&e.id) else {
                    self.note_unsupported("missing_for_item", e.span);
                    return QTy::Plain;
                };
                // `for_items` is not resolved at the end of inference.
                let item_ty = zonk_ty(self.t, raw_item_ty);
                let item_qty = self.qualify(&item_ty, None, e.span);
                if self.unsupported.len() > prev_unsup {
                    return QTy::Plain;
                }
                if !item_qty.is_plain() {
                    self.note_unsupported("for_item", e.span);
                    return QTy::Plain;
                }
                item_qty
            }
            Ty::Var(_)
            | Ty::Rigid(_)
            | Ty::Gen(_)
            | Ty::Con(
                TyCon::Int
                | TyCon::Float
                | TyCon::I8
                | TyCon::I16
                | TyCon::I32
                | TyCon::F32
                | TyCon::U8
                | TyCon::U16
                | TyCon::U32
                | TyCon::U64
                | TyCon::Char
                | TyCon::Bytes
                | TyCon::Never
                | TyCon::Bool
                | TyCon::String
                | TyCon::Unit
                | TyCon::BF16
                | TyCon::F16
                | TyCon::Fin(_)
                | TyCon::Adt(_)
                | TyCon::Cont
                | TyCon::Cap(_)
                | TyCon::Tensor
                | TyCon::DynFin,
                _,
            )
            | Ty::Fn(..)
            | Ty::Tuple(_)
            | Ty::Record(_)
            | Ty::RowEmpty
            | Ty::RowExt(..) => {
                self.note_unsupported("for_item", e.span);
                return QTy::Plain;
            }
        };
        self.bind_pat(pat, &elem_qty);
        let _ = self.walk_block(body);
        QTy::Plain
    }
}

/// Match an operation scheme type against its concrete clause type to record
/// what each of the operation's own quantified variables (`Gen(i)` with
/// `i >= eff_params`) stands for in that clause.
fn match_gen_tys(scheme: &Ty, actual: &Ty, eff_params: usize, out: &mut [Option<Ty>]) {
    match (scheme, actual) {
        (Ty::Gen(i), _) => {
            if let Some(slot) = (*i as usize).checked_sub(eff_params).and_then(|j| out.get_mut(j)) {
                if slot.is_none() {
                    *slot = Some(actual.clone());
                }
            }
        }
        (Ty::Tuple(ss), Ty::Tuple(aa)) if ss.len() == aa.len() => {
            for (s, a) in ss.iter().zip(aa) {
                match_gen_tys(s, a, eff_params, out);
            }
        }
        (Ty::Con(sc, sa), Ty::Con(ac, aa)) if sc == ac && sa.len() == aa.len() => {
            for (s, a) in sa.iter().zip(aa) {
                match_gen_tys(s, a, eff_params, out);
            }
        }
        (Ty::Fn(sp, sr, srow), Ty::Fn(ap, ar, arow)) if sp.len() == ap.len() => {
            for (s, a) in sp.iter().zip(ap) {
                match_gen_tys(s, a, eff_params, out);
            }
            match_gen_tys(sr, ar, eff_params, out);
            match_gen_tys(srow, arow, eff_params, out);
        }
        (Ty::Record(sr), Ty::Record(ar)) => match_gen_tys(sr, ar, eff_params, out),
        (Ty::RowExt(..), Ty::RowExt(..))
        | (Ty::RowExt(..), Ty::RowEmpty)
        | (Ty::RowEmpty, Ty::RowExt(..)) => {
            let (slabels, stail) = scheme.row_parts();
            let (alabels, atail) = actual.row_parts();
            let mut used = vec![false; alabels.len()];
            for (sl, sargs) in &slabels {
                if let Some((idx, (_, aargs))) = alabels
                    .iter()
                    .enumerate()
                    .find(|(idx, (al, aa))| !used[*idx] && al == sl && aa.len() == sargs.len())
                {
                    used[idx] = true;
                    for (s, a) in sargs.iter().zip(aargs) {
                        match_gen_tys(s, a, eff_params, out);
                    }
                }
            }
            match_gen_tys(&stail, &atail, eff_params, out);
        }
        _ => {}
    }
}

fn span_contains(outer: Span, inner: Span) -> bool {
    outer.start <= inner.start && inner.end <= outer.end
}

fn is_prelude_dict(r: &Resolved, tid: TypeId) -> bool {
    let ti = r.ty(tid);
    r.modules[ti.module].is_std() && ti.name == "Dict"
}

fn is_prelude_finite_collection(r: &Resolved, tid: TypeId) -> bool {
    let ti = r.ty(tid);
    r.modules[ti.module].is_std()
        && matches!(ti.name.as_str(), "Range" | "List" | "Dict" | "SortedDict" | "Set")
}
