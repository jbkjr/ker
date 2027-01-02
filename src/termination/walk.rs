//! AST walk and shared callable analysis for the termination pass.
//!
//! Top-level `fn` (including law functions), top-level `let`, `test`,
//! properties (including law properties), impl methods, trait default bodies,
//! local `fn`, `let`-bound lambdas, anonymous lambdas, checks (`assert`,
//! contract clauses, and type invariants), the rest of a `with` statement, and
//! the operation clauses and `return` clause of a `handle` all go through the
//! same preparation, body walk, and group-level summary closure. Each is judged
//! by itself except a clause of a `handle`, whose marks belong to the function
//! around it. Every match over `ExprKind`, `Stmt`, and `PatKind` is exhaustive
//! with no wildcard arm so every unhandled construct reports an explicit
//! `Unsupported`.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::rc::Rc;

use crate::ast::*;
use crate::ids::{CtorId, DefId, OpId, TraitId, TypeId};
use crate::infer::{
    ArgSource, DefaultArg, HandlerPart, LoopOwner, ParamFlow, Target, Typed, WhereKey, WrittenKey,
    WrittenRow, WrittenTy,
};
use crate::resolve::{DefKind, LocalId, Res, Resolved, UseAt, ValueRef};
use crate::span::{SourceId, SourceMap, Span};
use crate::types::{field_label, label_base, Kind, Scheme, Ty, TyCon, FIELD_PREFIX};

use super::goals::{
    frame_assoc_ty, goal_proved_in_scope, has_matching_frame, meet_goals, scheme_goals,
    scheme_scope_bounds, ty_has_var, BoundFrame, Clause, Goal, GoalState, SchemeGoals, ScopeBounds,
};
use super::graph::{
    Callee, EdgeWhy, Graph, QId, SeedInfo, SeedKind, SummaryOrigin, UseId, UseSite,
};
use super::judge::{CheckKind, OwnerKind};
use super::qty::{
    classify_written_mark, declared_field, declared_op_type, head_ty, identity,
    is_ignored_effect_label, qualify_args, qualify_effect_row, qualify_impl_effect_row, qualify_ty,
    zonk_ty, zonk_tys, ArgsOf, Dir, ELabel, ERow, OpSlot, QArg, QArgs,
    QRow, QTy, QualCtx,
};
use super::sub::{link_effect_row, sub, sub_effect_row, AmbientRow};
use super::summary::{
    allocate_copy, build_builtin_summary_solved, build_ctor_summary_solved,
    build_lib_fn_summary_solved, build_method_summary_solved, build_op_summary_solved,
    callback_builtin, collect_interface_slots, instantiate_summary, CallbackBuiltin, Slot, Summary,
};
use super::{is_library_def, DetHashMap, LoopSites, Unsupported, WayState};

/// Index of a callable record inside one SCC's [`GroupState`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CallableId(pub usize);

/// Recorded callable in the current recursive group (top-level `fn`, top-level
/// `let`, `test`, property, impl method, trait default body, local `fn`,
/// `let`-bound lambda, anonymous lambda, check (`assert`, contract clause, or
/// type invariant), rest of a `with`, or operation or `return` clause of a
/// `handle`).
pub struct CallableRecord {
    pub id: CallableId,
    pub origin: SummaryOrigin,
    pub owner: OwnerKind,
    pub name_span: Span,
    pub source: SourceId,
    pub is_total: bool,
    pub interface: QTy,
    /// Trait goals belonging to this callable's scheme, over the scheme's `Gen`
    /// variables and interface nodes.
    pub goals: Vec<Goal>,
    /// Unique interface qualifier slots (`>= mark`), with `gives` and `takes` flags.
    pub slots: Vec<Slot>,
    pub own: QId,
    pub sink: QId,
    pub mark: u32,
    pub own_params: Vec<(u32, Kind)>,
    pub parent: Option<CallableId>,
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
    /// Parallel [`UseId`] per entry in `uses`, populated only when way
    /// recording is enabled.
    pub use_sites: Vec<UseId>,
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
        param_flow: &[Vec<ParamFlow>],
    ) -> CallableId {
        let id = CallableId(self.callables.len());
        let slots = collect_interface_slots(&prep.interface, &prep.goals, prep.mark, param_flow);
        self.callables.push(CallableRecord {
            id,
            origin: spec.origin,
            owner: spec.owner.clone(),
            name_span: spec.name_span,
            source: spec.source,
            is_total: spec.is_total,
            interface: prep.interface.clone(),
            goals: prep.goals.clone(),
            slots,
            own: prep.own,
            sink: prep.must_finish,
            mark: prep.mark,
            own_params: prep.own_params.clone(),
            parent,
            judge: spec.shares_sink.is_none(),
            has_use: false,
        });
        id
    }
}

/// Target of a `let`-bound function, lambda, or top-level `let` so each use
/// allocates its own copy.
#[derive(Clone, Debug)]
pub enum FnTarget {
    /// Callable with a finalized or declared summary (definition of an earlier
    /// group, `extern "C"` function, library function, built-in, constructor,
    /// effect operation, or trait method). `handle` is the type of `h` if this
    /// is `h.op` on a named handler `h`.
    PrevDef { target: ValueRef, val_expr_id: NodeId, handle: Option<QTy> },
    /// Callable in the current group (top-level peer, local `fn`, or `let`-lambda).
    Group { id: CallableId, val_expr_id: Option<NodeId>, is_local: bool },
    /// Specially checked built-in whose callback flow is read from its recorded
    /// use type (`Typed.insts`) on each use.
    CallbackBuiltin { rule: CallbackBuiltin, val_expr_id: NodeId },
}

/// Type annotation written on a `let`-bound function, lambda, or local alias of
/// a top-level `let` constant, re-applied afresh at the `let` and at every use,
/// judged in the callable holding the `let`.
#[derive(Clone, Debug)]
pub struct LetAnn {
    pub pat_ty: Ty,
    pub written: WrittenTy,
    pub ann_span: Span,
    pub let_span: Span,
    pub let_sink: QId,
    pub let_source: SourceId,
    pub let_gen_map: Rc<HashMap<Ty, u32>>,
}

/// A `let`-bound lambda, function alias, or top-level `let` alias, optionally
/// wrapped in one or more `let` annotations.
#[derive(Clone, Debug)]
pub struct FnBinding {
    pub target: FnTarget,
    pub anns: Vec<Rc<LetAnn>>,
}

/// One parameter of a callable analyzed by [`prepare_callable`]: a declared
/// parameter (with optional written type and default), a plain pattern (as in
/// `with p <- ...`), a synthetic binder for a trait default method parameter
/// (no written marks of its own; marks stand in the declared type it is fitted
/// into), or the label an operation clause is handed by its handler
/// (`label_value`), which has no name in the program and binds nothing.
pub enum SpecParam<'a> {
    Decl(&'a Param),
    Pat(&'a Pat),
    Binder(NodeId, Span),
    Label,
}

/// Body walked for a callable: a whole block, the remainder of a block
/// starting after a `with` statement, or a single expression (top-level `let`,
/// checks, and handler clauses).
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
    /// A check (`assert`, contract clause, or type invariant): `return` cannot leave it.
    Check,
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

/// Description of one callable (top-level `fn`, top-level `let`, `test`,
/// property, impl method, trait default body, local `fn`, `let`-bound lambda,
/// anonymous lambda, check (`assert`, contract clause, or type invariant), rest
/// of a `with`, or operation or `return` clause of a `handle`) fed into the
/// shared analysis pipeline.
pub struct CallableSpec<'a> {
    pub origin: SummaryOrigin,
    pub owner: OwnerKind,
    pub name_span: Span,
    pub source: SourceId,
    pub params: Vec<SpecParam<'a>>,
    /// When `Some(tid)`, `walk_callable_body` opens and binds the named fields
    /// of type `tid` against this callable's own `must_finish` sink after
    /// registration, so they are not interface parameters and do not enter
    /// `handed_in`.
    pub fields_of: Option<TypeId>,
    /// Contract clauses walked as nested checks before the body. Every
    /// callable kind must state its clauses explicitly when building a spec.
    pub contracts: &'a [Contract],
    pub body: SpecBody<'a>,
    /// Final parameter types (in body variable space) or pre-qualified
    /// parameter types for operation clauses.
    pub param_types: SpecParamTypes,
    pub ret_ty: Ty,
    pub row: SpecRow,
    pub ret_written: Option<(WrittenKey, Span)>,
    pub row_written: Option<(WrittenKey, Span)>,
    pub is_total: bool,
    /// Whether this owner's promise is unconditional (adds `own -> sink`),
    /// as for a closed `total fn` or a check.
    pub closed: bool,
    /// Unconditional seed on the callable's own qualifier (e.g. an unmarked
    /// `pub fn` or unmarked local `fn`).
    pub implicit_seed: Option<SeedInfo>,
    pub loop_owner: Option<LoopOwner>,
    /// Quantified variables owned by this callable: `(body_var, param_idx, kind)`.
    pub own_params: Vec<(Option<Ty>, u32, Kind)>,
    pub next_param_idx: u32,
    /// The callable's `where` clause (scheme and written bounds), or empty.
    pub clause: Clause<'a>,
    /// Trait bounds introduced by this callable's scheme in body-variable space.
    pub scope_bounds: Vec<(TraitId, Ty)>,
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
    pub goals: Vec<Goal>,
    pub body_goals: Vec<Goal>,
    pub unproved: Vec<Goal>,
    pub params: Vec<QTy>,
    pub ret: QTy,
    pub row: Rc<ERow>,
    pub own: QId,
    pub must_finish: QId,
    pub own_params: Vec<(u32, Kind)>,
    pub gen_map: Rc<HashMap<Ty, u32>>,
    pub next_param_idx: u32,
}

/// The seeds of the loop sites recorded for the innermost callable `owner`, in
/// the order they were recorded.
fn recorded_seeds<'s>(
    loop_sites: &'s LoopSites<'_>,
    owner: LoopOwner,
) -> impl Iterator<Item = SeedInfo> + 's {
    loop_sites.by_owner.get(&owner).into_iter().flatten().filter_map(|site| {
        let kind = SeedKind::from_loop_kind(site.kind)?;
        Some(SeedInfo { kind, source: site.source, span: site.span })
    })
}

/// Whether a callable is a closed must-finish owner: marked `total`, with a
/// written return type and no open `! e` tail on its written row.
pub fn owner_is_closed(is_total: bool, ret_written: bool, row: Option<&WrittenRow>) -> bool {
    is_total && ret_written && !row.is_some_and(|wr| wr.tail.is_some())
}

/// Prepare a callable's qualified interface, `must_finish` sink, own
/// qualifier, written-row seeds, and recorded loop-site seeds.
#[allow(clippy::too_many_arguments)]
pub fn prepare_callable(
    spec: &CallableSpec<'_>,
    base_gen_map: &Rc<HashMap<Ty, u32>>,
    r: &Resolved,
    t: &Typed,
    sources: &SourceMap,
    loop_sites: &LoopSites<'_>,
    visited_owners: &mut HashSet<LoopOwner>,
    g: &mut Graph,
) -> Result<PreparedCallable, Unsupported> {
    if let Some(owner) = spec.loop_owner {
        visited_owners.insert(owner);
    }
    g.set_source(spec.source);
    let line_of = |span: Span| sources.get(spec.source).line(span.start);
    let impl_method = match spec.origin {
        SummaryOrigin::Def(d) if r.def(d).kind == DefKind::ImplMethod => Some(d),
        _ => None,
    };
    let from_two_decls = impl_method.is_some();
    let must_finish = spec.shares_sink.unwrap_or_else(|| g.fresh());
    if g.over_limit() { return Err(Unsupported::new("too_large", 1)); }
    let mut gen_map = Rc::clone(base_gen_map);
    let mut own_params = Vec::with_capacity(spec.own_params.len());
    for (body_var, idx, kind) in &spec.own_params {
        if let Some(v) = body_var {
            Rc::make_mut(&mut gen_map).insert(v.clone(), *idx);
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
                    SpecParam::Binder(_, span) => (*span, None),
                    SpecParam::Label => (spec.name_span, None),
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
                    from_two_decls,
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
            from_two_decls,
        };
        qualify_ty(&spec.ret_ty, ret_written, &mut ctx, g)?
    };

    let qown = g.fresh();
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
            Some((wr, rw_span))
        }
        None => None,
    };
    if g.over_limit() { return Err(Unsupported::new("too_large", 1)); }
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
                from_two_decls,
            };
            let erow = if let Some(d) = impl_method {
                let row_expr = r.fn_decl(d).and_then(|f| f.row.as_ref());
                qualify_impl_effect_row(
                    row_ty,
                    written_row.map(|(wr, _)| wr),
                    row_expr,
                    &mut ctx,
                    g,
                )?
            } else {
                qualify_effect_row(row_ty, written_row.map(|(wr, _)| wr), &mut ctx, g)?
            };
            Rc::new(erow)
        }
    };

    if let Some(seed) = spec.implicit_seed {
        g.seed(qown, seed);
    }
    if let Some(owner) = spec.loop_owner {
        for seed in recorded_seeds(loop_sites, owner) {
            g.seed(qown, seed);
            if g.over_limit() { return Err(Unsupported::new("too_large", 1)); }
        }
    }
    if spec.closed {
        g.edge(qown, must_finish, EdgeWhy::ClosedOwner(spec.name_span));
    }
    if g.over_limit() { return Err(Unsupported::new("too_large", 1)); }

    let interface = QTy::fn_ty(qparams.clone(), qret.clone(), qown, Rc::clone(&qrow));
    if !spec.own_params.is_empty() && spec.clause.scheme.is_none() {
        return Err(Unsupported::new("missing_scheme", line_of(spec.name_span)));
    }
    let SchemeGoals { scheme: goals, unproved } = {
        let mut clause_ctx = QualCtx {
            r,
            t,
            gen_map: &gen_map,
            must_finish,
            source: spec.source,
            span: spec.name_span,
            line: line_of(spec.name_span),
            decl_args: None,
            from_two_decls: false,
        };
        scheme_goals(&spec.clause, &[], &mut clause_ctx, g)?
    };
    let body_goals = if spec.clause.body_vars.is_empty() {
        goals.clone()
    } else {
        goals
            .iter()
            .map(|goal| Goal {
                tr: goal.tr,
                ty: zonk_ty(t, &goal.ty.instantiate(&spec.clause.body_vars)),
                at: goal.at.clone(),
                assoc: goal
                    .assoc
                    .iter()
                    .map(|(n, aty, aq)| {
                        (n.clone(), zonk_ty(t, &aty.instantiate(&spec.clause.body_vars)), aq.clone())
                    })
                    .collect(),
                written_carries: goal.written_carries,
            })
            .collect()
    };
    Ok(PreparedCallable {
        mark: spec.capture_mark,
        interface,
        goals,
        body_goals,
        unproved,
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

/// A step `[k]` of a place into a container that calls `Index` and `IndexSet`.
/// Once the place is written, `IndexSet.set_at` puts `slot` back into `container`.
struct WriteBack {
    /// Index expression id keying this place step in `Typed::proofs`.
    index_id: NodeId,
    /// The types of the container, the key and the slot: the type arguments of
    /// both traits' methods.
    args: [Ty; 3],
    container: (QTy, Span),
    key: (QTy, Span),
    slot: QTy,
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
}

/// Target of a check walked by [`BodyWalker::walk_check`], pairing a type
/// invariant with the type whose declared fields are bound inside it.
#[derive(Clone, Copy)]
enum CheckOf {
    Assert,
    Contract(ContractKind),
    Invariant(TypeId),
}

/// State tracked while walking directly inside a check (`walk_check`) to detect
/// control transfers or unhandled effects that inference refuses in checks.
pub struct DirectCheck {
    loop_depth: usize,
    /// Effect labels handled inside this check, by a `handle` or by the function
    /// of a `with`:
    /// `(effect_base_label, None)` for unnamed handlers, or
    /// `(effect_base_label, Some(skolem))` for named handlers.
    handled: Vec<(String, Option<Ty>)>,
    /// Row variables of the rests of the `with`s around this place in the check.
    tails: Vec<Ty>,
}

/// Walk the body of one definition (and any nested local `fn`s, lambdas, or
/// checks) within the current SCC's graph.
pub struct BodyWalker<'a> {
    pub r: &'a Resolved,
    pub t: &'a Typed,
    pub sources: &'a SourceMap,
    pub source: SourceId,
    pub summaries: &'a mut HashMap<ValueRef, Summary>,
    pub(crate) ways: Option<&'a mut WayState>,
    pub group: &'a mut GroupState,
    pub loop_sites: &'a LoopSites<'a>,
    pub visited_owners: &'a mut HashSet<LoopOwner>,
    pub goals: &'a mut GoalState,
    pub g: &'a mut Graph,
    pub current_callable: Option<CallableId>,
    pub active_local_fns: DetHashMap<CallableId, NodeId>,
    pub gen_map: Rc<HashMap<Ty, u32>>,
    pub next_param_idx: u32,
    pub scope_bounds: ScopeBounds,
    pub bound_frames: Vec<BoundFrame>,
    pub ambient: QId,
    pub ambient_row: AmbientRow,
    pub ret_target: QTy,
    pub must_finish: QId,
    pub env: DetHashMap<NodeId, QTy>,
    pub let_fn_bindings: HashMap<NodeId, FnBinding>,
    pub resume_handlers: HashMap<NodeId, ResumeInfo>,
    pub ctor_field_index: HashMap<CtorId, HashMap<&'a str, usize>>,
    pub direct_check: Option<DirectCheck>,
    pub check_local_vars: Option<HashSet<NodeId>>,
    pub unsupported: &'a mut Vec<Unsupported>,
}

impl<'a> BodyWalker<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        r: &'a Resolved,
        t: &'a Typed,
        sources: &'a SourceMap,
        source: SourceId,
        summaries: &'a mut HashMap<ValueRef, Summary>,
        ways: Option<&'a mut WayState>,
        group: &'a mut GroupState,
        loop_sites: &'a LoopSites<'a>,
        visited_owners: &'a mut HashSet<LoopOwner>,
        goals: &'a mut GoalState,
        g: &'a mut Graph,
        must_finish: QId,
        unsupported: &'a mut Vec<Unsupported>,
    ) -> Self {
        g.set_source(source);
        Self {
            r,
            t,
            sources,
            source,
            summaries,
            ways,
            group,
            loop_sites,
            visited_owners,
            goals,
            g,
            current_callable: None,
            active_local_fns: DetHashMap::default(),
            gen_map: Rc::new(HashMap::new()),
            next_param_idx: 0,
            scope_bounds: ScopeBounds::default(),
            bound_frames: Vec::new(),
            ambient: QId::FINISHES,
            ambient_row: AmbientRow::default(),
            ret_target: QTy::Plain,
            must_finish,
            env: DetHashMap::default(),
            let_fn_bindings: HashMap::new(),
            resume_handlers: HashMap::new(),
            ctor_field_index: HashMap::new(),
            direct_check: None,
            check_local_vars: None,
            unsupported,
        }
    }

    fn line(&self, span: Span) -> usize {
        self.sources.get(self.source).line(span.start)
    }

    fn note_unsupported(&mut self, kind: &'static str, span: Span) {
        self.unsupported.push(Unsupported::new(kind, self.line(span)));
    }

    /// Run `walk` with `label` pushed onto the front of `self.ambient_row` in O(1),
    /// then pop it.
    fn with_ambient_label<T>(
        &mut self,
        label: Option<ELabel>,
        walk: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let pushed = label.map(|l| self.ambient_row.push_label(l, self.g.len()));
        let out = walk(self);
        if let Some((prev, id)) = pushed {
            self.ambient_row.pop_label(prev, &id);
        }
        out
    }

    /// Link `callee_row`'s labels into the current ambient row at a call or
    /// `?`, as the table recorded for the expression says (`link_effect_row`),
    /// and call `ToError.to_error` for each converted `Throw` label.
    fn link_row(&mut self, call_id: Option<NodeId>, callee_row: &ERow, span: Span) {
        if callee_row.is_empty() {
            return;
        }
        let coercions = call_id
            .and_then(|id| self.t.coercions.get(&id))
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let line = self.sources.get(self.source).line(span.start);
        let ctx = QualCtx {
            r: self.r,
            t: self.t,
            gen_map: &self.gen_map,
            must_finish: self.must_finish,
            source: self.source,
            span,
            line,
            decl_args: None,
            from_two_decls: false,
        };
        let converted = match link_effect_row(
            callee_row,
            &self.ambient_row,
            coercions,
            &|ty| ctx.recorded(ty),
            &self.t.param_flow,
            EdgeWhy::Effect(span),
            self.g,
        ) {
            Ok(c) => c,
            Err(kind) => {
                self.note_unsupported(kind, span);
                return;
            }
        };
        let proof_key = call_id.map(|id| (id, UseAt::Expr));
        for (thrown_ty, thrown_qty) in converted {
            if self.g.over_limit() { return; }
            let _ = self.call_std_method(
                "ToError",
                "to_error",
                &[thrown_ty],
                &[(thrown_qty, span)],
                None,
                proof_key,
                span,
            );
        }
    }

    pub(crate) fn fit(&mut self, actual: &QTy, expected: &QTy, why: EdgeWhy, span: Span) {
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
            from_two_decls: false,
        };
        match qualify_ty(ty, written, &mut ctx, self.g) {
            Ok(q) => q,
            Err(u) => {
                self.unsupported.push(u);
                QTy::Plain
            }
        }
    }

    /// Walk `spec.contracts`, any property input generators, and `spec.body`
    /// in the prepared callable's environment, fit its tail into `prep.ret`,
    /// and restore the enclosing walker state.
    pub fn walk_callable_body(
        &mut self,
        cid: CallableId,
        spec: &CallableSpec<'_>,
        prep: &PreparedCallable,
    ) {
        let saved_callable = self.current_callable;
        let saved_ambient = self.ambient;
        let saved_ambient_row =
            std::mem::replace(&mut self.ambient_row, AmbientRow::of(Rc::clone(&prep.row)));
        let saved_ret = match spec.returns {
            Returns::Own => Some(std::mem::replace(&mut self.ret_target, prep.ret.clone())),
            Returns::Enclosing | Returns::Check => None,
        };
        let saved_direct_check = match spec.returns {
            Returns::Own => Some(self.direct_check.take()),
            Returns::Check => Some(self.direct_check.replace(DirectCheck {
                loop_depth: 0,
                handled: Vec::new(),
                tails: Vec::new(),
            })),
            Returns::Enclosing => None,
        };
        let saved_handled_len = match (self.direct_check.is_some(), spec.returns, &spec.row) {
            (true, Returns::Enclosing, SpecRow::Own(row_ty)) => {
                let (labels, tail) = zonk_ty(self.t, row_ty).row_parts();
                let added: Vec<_> = labels
                    .iter()
                    .filter_map(|(label, args)| self.direct_effect_key(label, args))
                    .collect();
                let dc = self.direct_check.as_mut().expect("checked above");
                let len = dc.handled.len();
                dc.handled.extend(added);
                dc.tails.push(tail);
                Some(len)
            }
            _ => None,
        };
        let saved_check_vars = match spec.returns {
            Returns::Check => Some(self.check_local_vars.replace(HashSet::new())),
            Returns::Own | Returns::Enclosing => None,
        };
        let saved_must_finish = self.must_finish;
        let saved_gen_map = std::mem::replace(&mut self.gen_map, Rc::clone(&prep.gen_map));
        let saved_next_param = self.next_param_idx;
        let saved_bounds_len = self.scope_bounds.len();
        self.scope_bounds.extend_slice(&spec.scope_bounds);

        self.current_callable = Some(cid);
        self.ambient = prep.own;
        self.must_finish = prep.must_finish;
        self.next_param_idx = prep.next_param_idx;
        let pushed_frame = if !prep.body_goals.is_empty() {
            self.bound_frames.push(BoundFrame::new(prep.body_goals.clone()));
            true
        } else {
            false
        };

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
                SpecParam::Binder(id, _) => {
                    saved_params.push((*id, self.env.insert(*id, pq.clone())));
                }
                SpecParam::Label => {}
            }
        }

        // Type invariant fields are bound here, after registration, so they
        // open against this check's `must_finish` sink without becoming
        // interface parameters or entering `handed_in`.
        let prev_unsup = self.unsupported.len();
        if !prep.unproved.is_empty() {
            self.meet_goals(prep.unproved.clone(), prep.must_finish, None, spec.name_span);
        }
        if self.unsupported.len() == prev_unsup {
            if let Some(tid) = spec.fields_of {
                self.bind_invariant_fields(tid, spec.name_span, &mut saved_params);
            }
        }
        if self.unsupported.len() == prev_unsup {
            self.walk_contracts(spec.contracts, &prep.ret);

            let prev_prop_unsup = self.unsupported.len();
            if let (SummaryOrigin::Def(d), SpecParamTypes::Tys(param_tys)) =
                (spec.origin, &spec.param_types)
            {
                if self.r.def(d).kind == DefKind::Prop {
                    self.walk_prop_inputs(d, &spec.params, param_tys, &prep.params, spec.name_span);
                }
            }
            if self.unsupported.len() == prev_prop_unsup {
                let (body_qty, body_span) = match spec.body {
                    SpecBody::Block(b) => (self.walk_block(b), b.span),
                    SpecBody::Rest(b, start) => (self.walk_block_from(b, start), b.span),
                    SpecBody::Expr(ex) => {
                        let qty = if matches!(
                            spec.owner,
                            OwnerKind::Check { kind: CheckKind::Assert, .. }
                        ) {
                            if let ExprKind::Binary(BinOp::Eq, lhs, rhs) = &ex.kind {
                                self.walk_assert_eq(ex, lhs, rhs)
                            } else {
                                self.walk_expr(ex)
                            }
                        } else {
                            self.walk_expr(ex)
                        };
                        (qty, ex.span)
                    }
                };
                self.fit(&body_qty, &prep.ret, EdgeWhy::Ret(body_span), body_span);
            }
        }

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
        self.ambient = saved_ambient;
        self.ambient_row = saved_ambient_row;
        if let Some(ret) = saved_ret {
            self.ret_target = ret;
        }
        if let (Some(dc), Some(len)) = (&mut self.direct_check, saved_handled_len) {
            dc.handled.truncate(len);
            dc.tails.pop();
        }
        if let Some(dc) = saved_direct_check {
            self.direct_check = dc;
        }
        if let Some(vars) = saved_check_vars {
            self.check_local_vars = vars;
        }
        self.must_finish = saved_must_finish;
        self.gen_map = saved_gen_map;
        self.next_param_idx = saved_next_param;
        self.scope_bounds.truncate(saved_bounds_len);
        if pushed_frame {
            self.bound_frames.pop();
        }
    }

    /// Shared preparation, registration, and body walk for any local callable
    /// (local `fn`, `let`-bound lambda, anonymous lambda, check, rest of a
    /// `with`, or operation or `return` clause of a `handle`). Returns its
    /// recorded [`CallableId`]; the caller decides when copies are allocated.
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
            self.loop_sites,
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

    /// Bind the named fields of a single-constructor type `tid` into `self.env`
    /// for one invariant check (recording prior bindings in `saved`), opening
    /// each field via `open_ctor_field` against the active `self.must_finish`.
    /// Called from `walk_callable_body` after registration so fields are not
    /// parameters and do not enter `handed_in`. Type parameters are plain,
    /// record-row parameters have no further fields, and effect-row parameters
    /// are seeded as may-loop. `missing_invariant_vars` and
    /// `missing_field_binder` are defensive nets: no program that passed
    /// inference is known to reach them.
    fn bind_invariant_fields(
        &mut self,
        tid: TypeId,
        span: Span,
        saved: &mut Vec<(NodeId, Option<QTy>)>,
    ) {
        let ti = self.r.ty(tid);
        let [ctor] = ti.ctors.as_slice() else { return };
        let ctor = *ctor;
        let Some(field_names) = self.r.ctor(ctor).field_names.as_deref() else { return };
        let Some(rig) = self.t.invariant_vars.get(&tid).filter(|vs| vs.len() == ti.param_kinds.len())
        else {
            self.note_unsupported("missing_invariant_vars", span);
            return;
        };
        let ctor_span = self.r.ctor(ctor).span;
        let mut nodes = Vec::with_capacity(ti.param_kinds.len());
        let mut tys = Vec::with_capacity(ti.param_kinds.len());
        for (i, &kind) in ti.param_kinds.iter().enumerate() {
            tys.push(identity(&zonk_ty(self.t, &rig[i])));
            let arg = match kind {
                Kind::Type => QArg::Ty(QTy::Plain),
                Kind::EffectRow => {
                    let q = self.g.fresh();
                    let seed =
                        SeedInfo { kind: SeedKind::WrittenFn, source: self.source, span: ctor_span };
                    self.g.seed(q, seed);
                    if self.g.over_limit() { return; }
                    QArg::EffectRow(q, Rc::new(ERow::default()))
                }
                Kind::RecordRow => QArg::RecordRow(QRow { fields: BTreeMap::new(), tail: None }),
            };
            nodes.push(arg);
        }
        let type_args = QArgs { nodes: Rc::from(nodes), tys: Rc::from(tys) };
        let prev_unsup = self.unsupported.len();
        saved.reserve(field_names.len());
        for fi in 0..field_names.len() {
            let Some(&binder_id) = self.r.field_binders.get(&(ctor, fi)) else {
                self.note_unsupported("missing_field_binder", span);
                break;
            };
            let field_qty = self.open_ctor_field(ctor, fi, &type_args, span);
            if self.g.over_limit() || self.unsupported.len() > prev_unsup {
                break;
            }
            saved.push((binder_id, self.env.insert(binder_id, field_qty)));
        }
    }

    /// Walk each `invariant` or `spec invariant` clause of type `tid` as an
    /// independent closed check over the type's declared fields.
    pub fn walk_type_invariants(&mut self, tid: TypeId, invs: &[Invariant]) {
        let prev_unsup = self.unsupported.len();
        for inv in invs {
            self.walk_check(&inv.expr, CheckOf::Invariant(tid), inv.expr.span);
            if self.g.over_limit() || self.unsupported.len() > prev_unsup {
                return;
            }
        }
    }

    /// Walk each contract clause of a function as a check. `ret` is the value
    /// the function gives back, which an `ensures` reads as `result`. Each
    /// clause has a `result` id of its own, so the name can stay bound.
    fn walk_contracts(&mut self, contracts: &[Contract], ret: &QTy) {
        for c in contracts {
            if self.g.over_limit() { return; }
            if c.kind.is_ensures() {
                self.env.insert(c.result_id, ret.clone());
            }
            self.walk_check(&c.expr, CheckOf::Contract(c.kind), c.expr.span);
        }
    }

    /// Populate each of a property's inputs from `Arbitrary.arbitrary`, and
    /// for each collection in `Typed.prop_collections`, take a key from
    /// `Arbitrary.arbitrary` for the key type and meet `Ord` at that key. A
    /// collection inside a type with an `Arbitrary` impl of its own gets its
    /// keys from that impl, which meets `Ord` where it builds the collection;
    /// the key taken here is met as well. Every input is generated because a
    /// type whose arguments show no function can hold one in a field.
    fn walk_prop_inputs(
        &mut self,
        def: DefId,
        params: &[SpecParam<'_>],
        param_tys: &[Ty],
        prep_params: &[QTy],
        prop_span: Span,
    ) {
        for ((p, pt), pq) in params.iter().zip(param_tys).zip(prep_params) {
            if self.g.over_limit() { return; }
            let (span, proof_key) = match p {
                SpecParam::Decl(p) => (p.span, Some((p.id, UseAt::Expr))),
                SpecParam::Pat(pat) => (pat.span, None),
                SpecParam::Binder(_, span) => (*span, None),
                SpecParam::Label => (prop_span, None),
            };
            let prev_unsup = self.unsupported.len();
            let generated = self.call_std_method(
                "Arbitrary",
                "arbitrary",
                std::slice::from_ref(pt),
                &[(QTy::Plain, span)],
                None,
                proof_key,
                span,
            );
            if self.unsupported.len() > prev_unsup {
                return;
            }
            self.fit(&generated, pq, EdgeWhy::Arg(span), span);
        }
        let Some(collections) = self.t.prop_collections.get(&def) else {
            return;
        };
        let Some(ord_tr) = self.r.trait_named("Ord") else {
            self.note_unsupported("missing_trait", prop_span);
            return;
        };
        for coll in collections {
            if self.g.over_limit() { return; }
            let key_ty = match coll {
                Ty::Con(_, args) if !args.is_empty() => zonk_ty(self.t, &args[0]),
                _ => {
                    // Net: no program is known to reach this.
                    self.note_unsupported("malformed_prop_collection", prop_span);
                    return;
                }
            };
            let prev_unsup = self.unsupported.len();
            let key_qty = self.call_std_method(
                "Arbitrary",
                "arbitrary",
                std::slice::from_ref(&key_ty),
                &[(QTy::Plain, prop_span)],
                None,
                None,
                prop_span,
            );
            if self.unsupported.len() > prev_unsup {
                return;
            }
            let goal = Goal {
                tr: ord_tr,
                ty: key_ty,
                at: key_qty,
                assoc: Vec::new(),
                written_carries: false,
            };
            self.meet_goals(vec![goal], self.must_finish, None, prop_span);
            if self.unsupported.len() > prev_unsup {
                return;
            }
        }
    }

    /// Walk `e` as a check: a callable of its own that runs where it stands
    /// and must finish, whoever calls.
    fn walk_check(&mut self, e: &Expr, what: CheckOf, span: Span) {
        let Some(ret_ty) = self.expr_ty(e.id, span) else {
            return;
        };
        let (kind, fields_of, enclosing) = match what {
            CheckOf::Assert => (CheckKind::Assert, None, None),
            CheckOf::Contract(k) => (CheckKind::Contract(k), None, None),
            CheckOf::Invariant(tid) => {
                (CheckKind::Invariant, Some(tid), Some(OwnerKind::Type(self.r.ty(tid).name.clone())))
            }
        };
        let enclosing = enclosing
            .or_else(|| self.current_callable.map(|c| self.group.callables[c.0].owner.clone()))
            .map(Box::new);
        let spec = CallableSpec {
            origin: SummaryOrigin::Local(e.id),
            owner: OwnerKind::Check { kind, enclosing },
            name_span: span,
            source: self.source,
            params: Vec::new(),
            fields_of,
            contracts: &[],
            body: SpecBody::Expr(e),
            param_types: SpecParamTypes::Tys(Vec::new()),
            ret_ty,
            row: SpecRow::Own(Ty::RowEmpty),
            ret_written: None,
            row_written: None,
            is_total: true,
            closed: true,
            implicit_seed: None,
            loop_owner: Some(LoopOwner::Check(e.id)),
            own_params: Vec::new(),
            next_param_idx: self.next_param_idx,
            clause: Clause::empty(),
            scope_bounds: Vec::new(),
            capture_mark: self.g.len(),
            returns: Returns::Check,
            shares_sink: None,
        };
        let _ = self.analyze_local_callable(&spec, None);
    }

    /// Extract `(ret, row)` from `callee_id`'s recorded function or continuation
    /// type, if present.
    fn callee_fn_parts(&self, callee_id: NodeId) -> Option<(Ty, Ty)> {
        let ty = zonk_ty(self.t, self.t.expr_types.get(&callee_id)?);
        match ty {
            Ty::Fn(_, ret, row) => Some((*ret, *row)),
            Ty::Con(TyCon::Cont, mut args) => match args.drain(..).next()? {
                Ty::Fn(_, ret, row) => Some((*ret, *row)),
                _ => None,
            },
            _ => None,
        }
    }

    /// Whether `callee_id`'s recorded type at this use has result `Never`
    /// (including a polymorphic callee whose result type variable settled to
    /// `Never` at this call site). Every call asks, so only the variables on
    /// the way to the result are followed, and nothing is copied.
    fn callee_returns_never(&self, callee_id: NodeId) -> bool {
        let Some(ty) = self.t.expr_types.get(&callee_id) else {
            return false;
        };
        let callee = match head_ty(self.t, ty) {
            Ty::Con(TyCon::Cont, args) => match args.first() {
                Some(f) => head_ty(self.t, f),
                None => return false,
            },
            ty => ty,
        };
        matches!(callee, Ty::Fn(_, ret, _) if matches!(head_ty(self.t, ret), Ty::Con(TyCon::Never, _)))
    }

    /// Qualify an expression that never produces a value (`?name`, `return`,
    /// `break`, `continue`, or a call whose callee has result `Never`) from its
    /// recorded type, with no flow into it.
    fn never_arrives(&mut self, e: &Expr) -> QTy {
        let Some(ty) = self.expr_ty(e.id, e.span) else {
            return QTy::Plain;
        };
        self.qualify(&ty, None, e.span)
    }

    /// Normalize an effect label for direct-in-check checking, returning
    /// `None` for labels ignored by the termination pass.
    fn direct_effect_key(&self, label: &str, args: &[Ty]) -> Option<(String, Option<Ty>)> {
        if is_ignored_effect_label(self.r, label) {
            return None;
        }
        let (base, is_instanced) = label_base(label);
        let inst = is_instanced.then(|| args.last().map(|a| zonk_ty(self.t, a))).flatten();
        Some((base.to_string(), inst))
    }

    /// When standing directly inside a check, verify that calling `callee_id`
    /// performs no effect that the check does not handle; report
    /// `disallowed_in_check` if it does.
    fn check_direct_effects(&mut self, callee_id: NodeId, span: Span) -> bool {
        let Some(dc) = &self.direct_check else {
            return true;
        };
        let Some((_, row)) = self.callee_fn_parts(callee_id) else {
            return true;
        };
        let (labels, tail) = zonk_ty(self.t, &row).row_parts();
        if matches!(tail, Ty::Rigid(_)) && !dc.tails.contains(&tail) {
            self.note_unsupported("disallowed_in_check", span);
            return false;
        }
        for (label, args) in labels {
            if !self.check_direct_effect_label(&label, &args, span) {
                return false;
            }
        }
        true
    }

    /// When standing directly inside a check, verify that performing `label`
    /// with `args` is handled inside the check; report `disallowed_in_check`
    /// otherwise.
    fn check_direct_effect_label(&mut self, label: &str, args: &[Ty], span: Span) -> bool {
        if self.direct_check.is_none() {
            return true;
        }
        let Some((base, inst)) = self.direct_effect_key(label, args) else {
            return true;
        };
        let handled = self
            .direct_check
            .as_ref()
            .is_some_and(|dc| dc.handled.iter().any(|(b, h_inst)| b == &base && h_inst == &inst));
        if !handled {
            self.note_unsupported("disallowed_in_check", span);
            return false;
        }
        true
    }

    /// Allocate a fresh interface copy for a callable in the current group,
    /// record the use so iterative closure applies its summary edges, and meet
    /// the goals of its scheme. Only a callable without type variables of its own
    /// may have none (a lambda, a local `fn` that is not generalized): its body
    /// stands at final types, and what it uses meets its goals there.
    pub(crate) fn use_group_callable(
        &mut self,
        callee: CallableId,
        inst_args: &[Ty],
        use_sink: QId,
        proof_key: Option<(NodeId, UseAt)>,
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
            from_two_decls: false,
        };
        let rec = &self.group.callables[callee.0];
        let own_params = rec.own_params.clone();
        match allocate_copy(
            &rec.interface,
            &rec.goals,
            &rec.slots,
            &own_params,
            inst_args,
            &mut ctx,
            self.g,
        ) {
            Ok((qty, fresh_slots, copy_goals)) => {
                self.group.callables[callee.0].has_use = true;
                self.group.uses.push(RecordedUse { callee, fresh_slots, sink: use_sink, span });
                if self.g.recording_ways() {
                    let site = self.g.add_use(UseSite {
                        callee: Callee::Here(callee),
                        source: self.source,
                        span,
                    });
                    self.group.use_sites.push(site);
                }
                if !copy_goals.is_empty() || proof_key.is_some() {
                    self.meet_goals(copy_goals, use_sink, proof_key, span);
                }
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
            if self.g.over_limit() { return QTy::Plain; }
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
        if self.g.over_limit() { return QTy::Plain; }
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
        let (callee, args): (&Expr, &[Expr]) = if let ExprKind::Call(f, a) = &expr.kind {
            (f, a.as_slice())
        } else {
            (expr, &[])
        };
        let prev_unsup = self.unsupported.len();
        let callee_qty = self.walk_expr(callee);
        let arg_refs: Vec<&Expr> = args.iter().collect();
        let mut arg_qtys = self.plan_args(expr.id, None, &arg_refs, expr.span);
        if self.g.over_limit() || self.unsupported.len() > prev_unsup {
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
            owner: OwnerKind::With,
            name_span: span,
            source: self.source,
            params,
            fields_of: None,
            contracts: &[],
            body: SpecBody::Rest(block, rest),
            param_types: SpecParamTypes::Tys(param_tys),
            ret_ty,
            row: SpecRow::Own(row_ty),
            ret_written: None,
            row_written: None,
            is_total: false,
            closed: false,
            implicit_seed: None,
            loop_owner: Some(LoopOwner::With(expr.id)),
            own_params: Vec::new(),
            next_param_idx: self.next_param_idx,
            clause: Clause::empty(),
            scope_bounds: Vec::new(),
            capture_mark: self.g.len(),
            returns: Returns::Enclosing,
            shares_sink: None,
        };
        let Some(cid) = self.analyze_local_callable(&spec, None) else {
            return QTy::Plain;
        };
        let rest_qty = self.use_group_callable(cid, &[], self.must_finish, None, span);
        arg_qtys.push((rest_qty, span));
        if !self.check_direct_effects(callee.id, expr.span) {
            return QTy::Plain;
        }
        self.finish_call(Some(expr.id), callee_qty, &arg_qtys, expr.span)
    }

    fn walk_let(&mut self, pat: &Pat, ty: Option<&TypeExpr>, value: &Expr, span: Span) {
        // A `Var`-pattern `let` bound to a lambda, a function name, or a
        // top-level `let` keeps per-use copies even when annotated: each use
        // (and the `let` itself once, when annotated) gets a fresh copy fitted
        // into a fresh reading of the annotation against the enclosing
        // callable's sink.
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
                        binding.anns.push(Rc::new(LetAnn {
                            pat_ty,
                            written,
                            ann_span: te.span(),
                            let_span: span,
                            let_sink: self.must_finish,
                            let_source: self.source,
                            let_gen_map: Rc::clone(&self.gen_map),
                        }));
                        // Check the annotation once at the `let`, used or not.
                        let _ = self.instantiate_fn_binding(&binding, span);
                    }
                }
                self.let_fn_bindings.insert(pat.id, binding);
                return;
            }
        }

        let prev_unsup = self.unsupported.len();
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
            if self.unsupported.len() == prev_unsup {
                self.fit(&val_qty, &ann_qty, EdgeWhy::Annotation(span), span);
            }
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
        if let Some(vars) = &mut self.check_local_vars {
            vars.insert(id);
        }
        self.env.insert(id, cell_qty);
    }

    /// Walk `p = v` or `p op= v` for a place `p` such as `x.f[k].g`.
    ///
    /// Each step from the variable to the end of the place gives a slot, and `v`,
    /// or the result of the operator, is fitted into the last one. A step into a
    /// field, an array or a `Dict` goes to the part itself, so a write into its
    /// slot is a write into the container. Any other `[k]` is a call: its slot is a
    /// copy of the part that `Index.index` read (a new one, if this is the last step
    /// of a plain `=`, which reads nothing). So afterwards, from the last such step
    /// to the first, `IndexSet.set_at` is called with the slot, and what it returns
    /// is fitted into the container the step started from.
    fn walk_assign(&mut self, target: &Place, op: Option<AssignOp>, value: &Expr, span: Span) {
        let prev_unsup = self.unsupported.len();
        let root_binder = match self.r.res.get(&target.id).copied() {
            Some(Res::Local(LocalId(b))) => b,
            _ => {
                self.note_unsupported("unresolved_assign_target", target.name_span);
                return;
            }
        };
        if self.check_local_vars.as_ref().is_some_and(|vars| !vars.contains(&root_binder)) {
            self.note_unsupported("disallowed_in_check", target.name_span);
            return;
        }
        let Some(mut slot) = self.env.get(&root_binder).cloned() else {
            self.note_unsupported("unknown_local", target.name_span);
            return;
        };
        let Some(root_ty) = self.t.binder_types.get(&root_binder) else {
            self.note_unsupported("missing_binder_type", target.name_span);
            return;
        };
        let mut slot_ty: Cow<'a, Ty> = Cow::Borrowed(root_ty);
        let mut write_backs: Vec<WriteBack> = Vec::new();
        for (i, seg) in target.segs.iter().enumerate() {
            let is_last = i + 1 == target.segs.len();
            let (part_ty, unknown, at) = match seg {
                PlaceSeg::Field(name, at) => {
                    slot = self.step_field(&slot_ty, &slot, name, *at);
                    (self.place_field_ty(slot_ty, name), "place_field_unknown", *at)
                }
                PlaceSeg::Index(k) => {
                    let key = (self.walk_expr(k), k.span);
                    if self.unsupported.len() > prev_unsup {
                        return;
                    }
                    let val_ty = match self.index_val_ty(&slot_ty) {
                        // The `Val` of a type variable is known from `v` alone.
                        None if is_last => self.expr_ty(value.id, value.span),
                        known => known,
                    };
                    if self.is_indexed_directly(&slot_ty) {
                        slot = self.step_direct_index(
                            &slot_ty,
                            &slot,
                            (&key.0, key.1),
                            Some((k.id, UseAt::Place)),
                            k.span,
                        );
                    } else if let (Some(val_ty), Some(key_ty)) =
                        (&val_ty, self.expr_ty(k.id, k.span))
                    {
                        let step_span = Span::new(target.name_span.start, k.span.end);
                        let args = [slot_ty.into_owned(), key_ty, val_ty.clone()];
                        let container = (slot, step_span);
                        let proof_key = Some((k.id, UseAt::Place));
                        slot = if op.is_some() || !is_last {
                            let operands = [container.clone(), key.clone()];
                            self.call_std_method(
                                "Index",
                                "index",
                                &args,
                                &operands,
                                None,
                                proof_key,
                                step_span,
                            )
                        } else {
                            self.qualify(val_ty, None, value.span)
                        };
                        write_backs.push(WriteBack {
                            index_id: k.id,
                            args,
                            container,
                            key,
                            slot: slot.clone(),
                        });
                    }
                    (val_ty.map(Cow::Owned), "place_index_val_unknown", k.span)
                }
            };
            if self.unsupported.len() > prev_unsup {
                return;
            }
            let Some(part_ty) = part_ty else {
                self.note_unsupported(unknown, at);
                return;
            };
            slot_ty = part_ty;
        }

        let val_qty = self.walk_expr(value);
        if self.unsupported.len() > prev_unsup {
            return;
        }
        let written = match op {
            None => val_qty,
            Some(AssignOp::Add | AssignOp::Sub | AssignOp::Mul | AssignOp::Div) => {
                let operands = [(slot.clone(), target.span), (val_qty, value.span)];
                self.call_inst_method(target.id, &operands, span)
            }
        };
        if self.unsupported.len() > prev_unsup {
            return;
        }
        self.fit(&written, &slot, EdgeWhy::Assign(span), span);
        for WriteBack { index_id, args, container, key, slot } in write_backs.into_iter().rev() {
            if self.g.over_limit() { return; }
            let at = container.1;
            let operands = [container.clone(), key, (slot, at)];
            let updated = self.call_std_method(
                "IndexSet",
                "set_at",
                &args,
                &operands,
                None,
                Some((index_id, UseAt::Place)),
                at,
            );
            self.fit(&updated, &container.0, EdgeWhy::Assign(at), at);
        }
    }

    /// The value a name resolves to once inference has redirected it by the
    /// head type of its use.
    fn value_ref_at(&self, e: &Expr, v: ValueRef) -> ValueRef {
        match self.t.insts.get(&e.id).map(|i| i.target) {
            Some(Target::Value(actual)) => actual,
            _ => v,
        }
    }

    /// Build and cache the declared summary of a library function, constructor
    /// with fields, built-in, effect operation, or trait method on first use.
    /// Returns `false` if building it reported an `Unsupported` or if `v` has
    /// no declared summary to build here.
    fn ensure_summary(&mut self, v: ValueRef, span: Span) -> bool {
        if self.summaries.contains_key(&v) {
            return true;
        }
        let line = self.line(span);
        let budget = self.g.budget().clone();
        let built = match v {
            ValueRef::Def(d) if is_library_def(self.r, d) && self.r.def(d).kind == DefKind::Fn => {
                build_lib_fn_summary_solved(self.r, self.t, d, line, budget)
            }
            ValueRef::Def(_) => return false,
            ValueRef::Ctor(c) => build_ctor_summary_solved(self.r, self.t, c, line, budget),
            ValueRef::Builtin(b) => build_builtin_summary_solved(self.r, self.t, b, line, budget),
            ValueRef::Op(o) => build_op_summary_solved(self.r, self.t, o, line, budget),
            ValueRef::Method(tr, mi) => {
                build_method_summary_solved(self.r, self.t, tr, mi, line, budget)
            }
        };
        match built {
            Ok((summary, solved)) => {
                self.summaries.insert(v, summary);
                if let (Some(ways), Some(solved)) = (&mut self.ways, solved) {
                    ways.record_summary(v, solved, CallableId(0));
                }
                true
            }
            Err(u) => {
                self.unsupported.push(u);
                false
            }
        }
    }

    /// Qualify the arguments of a handler's label in the current scope. Returns
    /// `None` if that reported an `Unsupported`.
    fn qualify_label_args(&mut self, args: &[Ty], kinds: &[Kind], span: Span) -> Option<QArgs> {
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
            from_two_decls: false,
        };
        match qualify_args(ArgsOf::Label, args, kinds, None, &mut ctx, self.g) {
            Ok(qargs) => Some(qargs),
            Err(u) => {
                self.unsupported.push(u);
                None
            }
        }
    }

    /// The function or top-level `let` an expression names, if it names one
    /// this pass has a summary, callback rule, or record for: a definition of
    /// an earlier group, an `extern "C"` function, a library function, a
    /// built-in, a constructor with fields, an effect operation (`op`, or
    /// `h.op` on a named handler), a trait method, a dot-call target (`x.f`), a
    /// member of the current group, a local `fn`, or a `let` bound to one of
    /// these or to a lambda. Both a use of the name and a `let` that aliases it
    /// read this.
    ///
    /// For `h.op` the handle `h` is walked here, once, so a caller that gets a
    /// binding must not walk it again. For any other dot-call `x.f`, the
    /// receiver `x` is not walked here; [`Self::walk_call`] walks it once as
    /// argument 0. A `Field` without an entry in `Typed.insts` is a field read
    /// and returns `None`.
    fn fn_named_by(&mut self, value: &Expr) -> Option<FnBinding> {
        if let ExprKind::Field(base, ..) = &value.kind {
            let Target::Value(v) = self.t.insts.get(&value.id)?.target else {
                return None;
            };
            let ValueRef::Op(op_id) = v else {
                return self.fn_of_value(v, value.id, value.span, None);
            };
            let prev_unsup = self.unsupported.len();
            let base_qty = self.walk_expr(base);
            if self.unsupported.len() > prev_unsup {
                return None;
            }
            let expected_eff = self.r.op(op_id).effect;
            return match base_qty {
                QTy::Con(ref c) if c.con() == TyCon::Cap(expected_eff) => {
                    self.fn_of_value(v, value.id, value.span, Some(base_qty))
                }
                // A value that never arrives carries nothing, whatever type a
                // later use settles for it: `let k = { return 1 }; [h, k]; k.op(x)`.
                // Whether the operation needs a handle is settled where its
                // label is handed over (`op_at_handle`).
                QTy::Plain => self.fn_of_value(v, value.id, value.span, Some(base_qty)),
                _ => {
                    self.note_unsupported("cap_op_mismatch", value.span);
                    None
                }
            };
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

    /// The binding for a use at expression `id` of the function that `v` is, or
    /// of `h.op` if `v` is an operation and `handle` the type of `h`.
    fn fn_of_value(
        &mut self,
        v: ValueRef,
        id: NodeId,
        span: Span,
        handle: Option<QTy>,
    ) -> Option<FnBinding> {
        if let ValueRef::Def(d) = v {
            if let Some(&callee) = self.group.scc_defs.get(&d) {
                return Some(FnBinding {
                    target: FnTarget::Group { id: callee, val_expr_id: Some(id), is_local: false },
                    anns: Vec::new(),
                });
            }
        }
        if let ValueRef::Builtin(b) = v {
            if let Some(rule) = self.r.builtins.get(b.index()).and_then(callback_builtin) {
                return Some(FnBinding {
                    target: FnTarget::CallbackBuiltin { rule, val_expr_id: id },
                    anns: Vec::new(),
                });
            }
        }
        let has_summary = match v {
            ValueRef::Ctor(c) if self.r.ctor(c).fields.is_empty() => false,
            _ => self.ensure_summary(v, span),
        };
        has_summary.then(|| FnBinding {
            target: FnTarget::PrevDef { target: v, val_expr_id: id, handle },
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
    fn step_field(&mut self, base_ty: &Ty, base_qty: &QTy, name: &str, span: Span) -> QTy {
        match base_qty {
            QTy::Tuple(t) => match name.parse::<usize>() {
                Ok(idx) if idx < t.items().len() => t.items()[idx].clone(),
                _ => {
                    self.note_unsupported("tuple_field_mismatch", span);
                    QTy::Plain
                }
            },
            QTy::Record(r) => match r.row().fields.get(&field_label(name)) {
                Some(ft) => ft.clone(),
                None => {
                    self.note_unsupported("record_field_missing", span);
                    QTy::Plain
                }
            },
            QTy::Con(c) => match c.con() {
                TyCon::Adt(tid) => self.open_struct_field(tid, c.args(), name, span),
                _ => {
                    if self.unsupported.is_empty() {
                        self.note_unsupported("field_access_mismatch", span);
                    }
                    QTy::Plain
                }
            },
            // `Plain` arm: reads `head_ty(base_ty)` as `Ty::Tuple` or `Ty::Record`,
            // reporting `tuple_field_mismatch`, `record_field_missing`, or `field_access_mismatch`.
            QTy::Plain => match head_ty(self.t, base_ty) {
                Ty::Tuple(_) => {
                    if ref_field_ty(self.t, base_ty, name).is_none() {
                        self.note_unsupported("tuple_field_mismatch", span);
                    }
                    QTy::Plain
                }
                Ty::Record(_) => {
                    if ref_field_ty(self.t, base_ty, name).is_none() {
                        self.note_unsupported("record_field_missing", span);
                    }
                    QTy::Plain
                }
                _ => {
                    if self.unsupported.is_empty() {
                        self.note_unsupported("field_access_mismatch", span);
                    }
                    QTy::Plain
                }
            },
            QTy::Param(_) | QTy::Fn(_) | QTy::Array(_) => {
                if self.unsupported.is_empty() {
                    self.note_unsupported("field_access_mismatch", span);
                }
                QTy::Plain
            }
        }
    }

    /// Extract `(key_qty, val_qty)` from the arguments of a map type (`Dict` or
    /// `SortedDict`), reporting `malformed_dict_type` if they do not hold two
    /// type entries.
    fn dict_key_val(&mut self, args: &QArgs, span: Span) -> Option<(QTy, QTy)> {
        match (args.nodes.first(), args.nodes.get(1)) {
            (Some(QArg::Ty(k)), Some(QArg::Ty(v))) => Some((k.clone(), v.clone())),
            _ => {
                self.note_unsupported("malformed_dict_type", span);
                None
            }
        }
    }

    /// Extract argument 0 (the key type) from the recorded type of a `Dict` or
    /// `SortedDict`, reporting `malformed_dict_type` if absent.
    fn dict_key_ty(&mut self, dict_ty: &Ty, span: Span) -> Option<Ty> {
        match zonk_ty(self.t, dict_ty) {
            Ty::Con(TyCon::Adt(_), args) if !args.is_empty() => Some(args[0].clone()),
            _ => {
                self.note_unsupported("malformed_dict_type", span);
                None
            }
        }
    }

    /// Meet the `Ord` goal of a `Dict`'s key type at its recorded type and nodes.
    fn meet_dict_key_goal(
        &mut self,
        key_ty: &Ty,
        dict_key: &QTy,
        proof_key: Option<(NodeId, UseAt)>,
        span: Span,
    ) {
        let Some(ord) = self.r.trait_named("Ord") else {
            self.note_unsupported("missing_trait_method", span);
            return;
        };
        let goal = Goal {
            tr: ord,
            ty: key_ty.clone(),
            at: dict_key.clone(),
            assoc: Vec::new(),
            written_carries: false,
        };
        self.meet_goals(vec![goal], self.must_finish, proof_key, span);
    }

    /// Hand a `Dict` the key of an entry, a lookup or a write. The `Dict` compares
    /// it with the keys it holds, so its key type has an `Ord` goal here.
    fn fit_dict_key(
        &mut self,
        key: (&QTy, Span),
        key_ty: &Ty,
        dict_key: &QTy,
        proof_key: Option<(NodeId, UseAt)>,
        span: Span,
    ) {
        self.fit(key.0, dict_key, EdgeWhy::DictKey(key.1), key.1);
        self.meet_dict_key_goal(key_ty, dict_key, proof_key, span);
    }

    /// Whether `[k]` on a `ty` goes to a part of it (an array or a prelude `Dict`).
    /// On every other type it calls `Index` and `IndexSet`.
    fn is_indexed_directly(&self, ty: &Ty) -> bool {
        match ty {
            Ty::Con(TyCon::Array, _) => true,
            Ty::Con(TyCon::Adt(tid), _) => is_prelude_dict(self.r, *tid),
            _ => false,
        }
    }

    /// The type that `[k]` on a `ty` gives, however it is indexed. A type variable
    /// has none here: only a bound says what it gives.
    fn index_val_ty(&self, ty: &Ty) -> Option<Ty> {
        self.t.assoc_type(self.r, self.r.trait_named("Index")?, "Val", ty)
    }

    /// Instantiate the declared type of struct field `name` when `base` is an
    /// ADT constructor type.
    fn struct_field_ty(&mut self, base: &Ty, name: &str) -> Option<Ty> {
        let Ty::Con(TyCon::Adt(tid), args) = head_ty(self.t, base) else {
            return None;
        };
        let &ctor = self.r.ty(*tid).ctors.first()?;
        let field = self.struct_field_index(ctor, name)?;
        let Ty::Fn(fields, _, _) = &self.t.ctor_schemes.get(ctor.index())?.ty else {
            return None;
        };
        Some(fields.get(field)?.instantiate(args))
    }

    /// The type of the field `name` of `base`, borrowing tuple elements and
    /// record fields from `base` when `base` is borrowed and instantiating
    /// struct fields into an owned `Ty`. [`Self::step_field`] gives the
    /// qualified one and reports a field that is not there.
    fn place_field_ty(&mut self, base: Cow<'a, Ty>, name: &str) -> Option<Cow<'a, Ty>> {
        match base {
            Cow::Borrowed(ty) => ref_field_ty(self.t, ty, name)
                .map(Cow::Borrowed)
                .or_else(|| self.struct_field_ty(ty, name).map(Cow::Owned)),
            Cow::Owned(ty) => ref_field_ty(self.t, &ty, name)
                .cloned()
                .or_else(|| self.struct_field_ty(&ty, name))
                .map(Cow::Owned),
        }
    }

    /// Step into a directly indexed container (`Array` element or prelude
    /// `Dict` value). For a `Dict`, fits the lookup or written key into the
    /// key argument and meets its `Ord` goal via [`Self::fit_dict_key`].
    fn step_direct_index(
        &mut self,
        base_ty: &Ty,
        base_qty: &QTy,
        key: (&QTy, Span),
        proof_key: Option<(NodeId, UseAt)>,
        span: Span,
    ) -> QTy {
        match base_qty {
            QTy::Array(a) => a.elem().clone(),
            // `Plain` arm: reads `base_ty` as `TyCon::Array`; non-arrays fall through to `index_shape_mismatch`.
            QTy::Plain if matches!(base_ty, Ty::Con(TyCon::Array, _)) => QTy::Plain,
            QTy::Con(c)
                if matches!(c.con(), TyCon::Adt(tid) if is_prelude_dict(self.r, tid)) =>
            {
                let Some((dict_key, val)) = self.dict_key_val(c.args(), span) else {
                    return QTy::Plain;
                };
                let Some(key_ty) = self.dict_key_ty(base_ty, span) else {
                    return QTy::Plain;
                };
                self.fit_dict_key(key, &key_ty, &dict_key, proof_key, span);
                val
            }
            QTy::Plain
            | QTy::Param(_)
            | QTy::Fn(_)
            | QTy::Tuple(_)
            | QTy::Record(_)
            | QTy::Con(_) => {
                if self.unsupported.is_empty() {
                    self.note_unsupported("index_shape_mismatch", span);
                }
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
            from_two_decls: false,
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
    /// (either a collapsed plain compound or a `Never` scrutinee such as
    /// `match return 1 { .. }`). When the pattern's type also qualifies as
    /// `QTy::Plain`, tuple and record patterns bind sub-patterns to `QTy::Plain`
    /// using the zonked inference type and non-matching shapes report
    /// `record_pat_missing_field` or `plain_scrutinee`.
    fn bind_pat_from_pat_type(&mut self, pat: &Pat) {
        let Some(ty) = self.t.pat_types.get(&pat.id).cloned() else {
            self.note_unsupported("missing_pat_type", pat.span);
            return;
        };
        let prev_unsup = self.unsupported.len();
        match self.qualify(&ty, None, pat.span) {
            // `Plain` arm: reads `zonk_ty(&ty)` as `Ty::Tuple` or `Ty::Record`,
            // reporting `record_pat_missing_field` or `plain_scrutinee`.
            QTy::Plain => {
                if self.g.over_limit() || self.unsupported.len() > prev_unsup {
                    return;
                }
                match (&pat.kind, zonk_ty(self.t, &ty)) {
                    (PatKind::Tuple(ps), Ty::Tuple(ts)) if ts.len() == ps.len() => {
                        for p in ps {
                            self.bind_pat(p, &QTy::Plain);
                        }
                    }
                    (PatKind::Record(fields, _), Ty::Record(row)) => {
                        let row_labels = row.row_parts().0;
                        for (fname, sub_pat, binder_id) in fields {
                            let label = field_label(fname);
                            let field_span = sub_pat.as_ref().map(|p| p.span).unwrap_or(pat.span);
                            if !row_labels.iter().any(|(l, _)| *l == label) {
                                self.note_unsupported("record_pat_missing_field", field_span);
                                return;
                            }
                            match sub_pat {
                                Some(sp) => self.bind_pat(sp, &QTy::Plain),
                                None => {
                                    self.env.insert(*binder_id, QTy::Plain);
                                }
                            }
                        }
                    }
                    _ => self.note_unsupported("plain_scrutinee", pat.span),
                }
            }
            q => self.bind_pat(pat, &q),
        }
    }

    fn bind_pat(&mut self, pat: &Pat, val: &QTy) {
        if self.g.over_limit() { return; }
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
                QTy::Tuple(t) if t.items().len() == ps.len() => {
                    for (p, el) in ps.iter().zip(t.items().iter()) {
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
                    QTy::Con(c) if c.con() == TyCon::Adt(self.r.ctor(ctor).type_id) => {
                        if ps.len() != self.r.ctor(ctor).fields.len() {
                            self.note_unsupported("ctor_pat_arity_mismatch", pat.span);
                            return;
                        }
                        for (fi, sub_pat) in ps.iter().enumerate() {
                            let field_qty = self.open_ctor_field(ctor, fi, c.args(), sub_pat.span);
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
                    QTy::Con(c) if c.con() == TyCon::Adt(self.r.ctor(ctor).type_id) => {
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
                            let field_qty = self.open_ctor_field(ctor, fi, c.args(), field_span);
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
                QTy::Record(r) => {
                    for (fname, sub_pat, binder_id) in fields {
                        let label = field_label(fname);
                        let field_span = sub_pat.as_ref().map(|p| p.span).unwrap_or(pat.span);
                        let Some(field_qty) = r.row().fields.get(&label) else {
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
            owner: OwnerKind::Lambda,
            name_span: lam_expr.span,
            source: self.source,
            params: params.iter().map(SpecParam::Decl).collect(),
            fields_of: None,
            contracts: &[],
            body: SpecBody::Block(body),
            param_types: SpecParamTypes::Tys(param_tys),
            ret_ty,
            row: SpecRow::Own(row_ty),
            ret_written: None,
            row_written: None,
            is_total: false,
            closed: false,
            implicit_seed: None,
            loop_owner: Some(LoopOwner::Lambda(lam_expr.id)),
            own_params: Vec::new(),
            next_param_idx: self.next_param_idx,
            clause: Clause::empty(),
            scope_bounds: Vec::new(),
            capture_mark: self.g.len(),
            returns: Returns::Own,
            shares_sink: None,
        };
        self.analyze_local_callable(&spec, None)
    }

    fn walk_local_fn(&mut self, f: &FnDecl) {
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
        let mut local_gvs = Vec::new();
        let mut next_param_idx = self.next_param_idx;
        if let Some(gens) = self.t.local_schemes.get(&f.id) {
            for &var_id in gens {
                let kind = self.t.subst.var_kind(var_id);
                let var_ty = zonk_ty(self.t, &Ty::Var(var_id));
                local_gvs.push(var_ty.clone());
                own_params.push((Some(var_ty), next_param_idx, kind));
                next_param_idx += 1;
            }
        }
        let scope_bounds = self
            .t
            .local_fn_schemes
            .get(&f.id)
            .map(|sc| scheme_scope_bounds(self.r, self.t, sc, &local_gvs, self.g.budget()))
            .unwrap_or_default();

        let is_total = self.r.must_finish(f).is_some();
        let implicit_seed = (!is_total).then_some(SeedInfo {
            kind: SeedKind::LocalFn,
            source: self.source,
            span: f.name_span,
        });
        let spec = CallableSpec {
            origin: SummaryOrigin::Local(f.id),
            owner: OwnerKind::Fn(f.name.clone()),
            name_span: f.name_span,
            source: self.source,
            params: f.params.iter().map(SpecParam::Decl).collect(),
            fields_of: None,
            contracts: &f.contracts,
            body: SpecBody::Block(&f.body),
            param_types: SpecParamTypes::Tys(param_tys),
            ret_ty,
            row: SpecRow::Own(row_ty),
            ret_written: f.ret.as_ref().map(|t| (WrittenKey::FnRet(f.id), t.span())),
            row_written: f.row.as_ref().map(|rw| (WrittenKey::FnRow(f.id), rw.span)),
            is_total,
            closed: owner_is_closed(
                is_total,
                f.ret.is_some(),
                self.t.written_rows.get(&WrittenKey::FnRow(f.id)),
            ),
            implicit_seed,
            loop_owner: Some(LoopOwner::LocalFn(f.id)),
            own_params,
            next_param_idx,
            clause: Clause {
                scheme: self.t.local_fn_schemes.get(&f.id),
                written: self.t.written_where.get(&WhereKey::Fn(f.id)).map_or(&[], Vec::as_slice),
                written_in_gen: false,
                body_vars: local_gvs,
                source: Some(self.source),
            },
            scope_bounds,
            capture_mark: self.g.len(),
            returns: Returns::Own,
            shares_sink: None,
        };
        if self.analyze_local_callable(&spec, Some(f.id)).is_none() {
            self.env.insert(f.id, QTy::Plain);
        }
    }

    pub fn walk_expr(&mut self, e: &Expr) -> QTy {
        if self.g.over_limit() { return QTy::Plain; }
        match &e.kind {
            ExprKind::Int(_) | ExprKind::Float(_) => {
                if self.t.insts.contains_key(&e.id) {
                    self.call_inst_method(e.id, &[(QTy::Plain, e.span)], e.span)
                } else {
                    QTy::Plain
                }
            }
            ExprKind::Str(_) | ExprKind::Bool(_) | ExprKind::Unit => QTy::Plain,
            ExprKind::Break => {
                if self.direct_check.as_ref().is_some_and(|dc| dc.loop_depth == 0) {
                    self.note_unsupported("disallowed_in_check", e.span);
                    return QTy::Plain;
                }
                self.never_arrives(e)
            }
            ExprKind::Continue => {
                if self.direct_check.as_ref().is_some_and(|dc| dc.loop_depth == 0) {
                    self.note_unsupported("disallowed_in_check", e.span);
                    return QTy::Plain;
                }
                self.never_arrives(e)
            }
            ExprKind::Var(_) | ExprKind::Ctor(_) => self.walk_var(e),
            ExprKind::Call(callee, args) => {
                let arg_refs: Vec<&Expr> = args.iter().collect();
                self.walk_call(e, callee, &arg_refs)
            }
            ExprKind::Binary(BinOp::Pipe, lhs, rhs) => self.walk_pipe(e, lhs, rhs),
            ExprKind::Binary(op, lhs, rhs) => self.walk_binary(e, *op, lhs, rhs),
            ExprKind::Unary(op, inner) => self.walk_unary(e, *op, inner),
            ExprKind::Lambda(params, body) => match self.walk_lambda_def(e, params, body) {
                Some(cid) => self.use_group_callable(cid, &[], self.must_finish, None, e.span),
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
                    if self.g.over_limit() { return QTy::Plain; }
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
                    QTy::Array(a) => a.elem().clone(),
                    // `Plain` arm: reads `head_ty(&res_ty)` as `TyCon::Array`; non-arrays report `array_non_array_type`.
                    QTy::Plain if matches!(head_ty(self.t, &res_ty), Ty::Con(TyCon::Array, _)) => {
                        QTy::Plain
                    }
                    _ => {
                        if !self.g.over_limit() && self.unsupported.len() == prev_unsup {
                            self.note_unsupported("array_non_array_type", e.span);
                        }
                        return QTy::Plain;
                    }
                };
                for it in items {
                    if self.g.over_limit() { return QTy::Plain; }
                    let iq = self.walk_expr(it);
                    self.fit(&iq, &elem_qty, EdgeWhy::ArrayElem(it.span), it.span);
                }
                res
            }
            ExprKind::Index(base, idx) => {
                let prev_unsup = self.unsupported.len();
                let base_qty = self.walk_expr(base);
                let idx_qty = self.walk_expr(idx);
                if self.unsupported.len() > prev_unsup {
                    return QTy::Plain;
                }
                let Some(base_ty) = self.expr_ty(base.id, base.span) else {
                    return QTy::Plain;
                };
                if self.is_indexed_directly(&base_ty) {
                    return self.step_direct_index(
                        &base_ty,
                        &base_qty,
                        (&idx_qty, idx.span),
                        Some((e.id, UseAt::Expr)),
                        e.span,
                    );
                }
                let Some(idx_ty) = self.expr_ty(idx.id, idx.span) else {
                    return QTy::Plain;
                };
                let Some(res_ty) = self.expr_ty(e.id, e.span) else {
                    return QTy::Plain;
                };
                self.call_std_method(
                    "Index",
                    "index",
                    &[base_ty, idx_ty, res_ty],
                    &[(base_qty, base.span), (idx_qty, idx.span)],
                    Some(e.id),
                    Some((e.id, UseAt::Expr)),
                    e.span,
                )
            }
            ExprKind::Tuple(items) => {
                if items.is_empty() {
                    return QTy::Plain;
                }
                let mut qtys = Vec::with_capacity(items.len());
                for it in items {
                    if self.g.over_limit() { return QTy::Plain; }
                    qtys.push(self.walk_expr(it));
                }
                QTy::tuple(qtys, self.g)
            }
            ExprKind::Field(base, name, _nspan) => {
                let prev_unsup = self.unsupported.len();
                if let Some(binding) = self.fn_named_by(e) {
                    return self.instantiate_fn_binding(&binding, e.span);
                }
                if self.unsupported.len() > prev_unsup {
                    return QTy::Plain;
                }
                let base_qty = self.walk_expr(base);
                if self.unsupported.len() > prev_unsup {
                    return QTy::Plain;
                }
                if !self.t.part_reads.contains(&e.id) {
                    self.note_unsupported("field_not_part_read", e.span);
                    return QTy::Plain;
                }
                let Some(base_ty) = self.expr_ty(base.id, base.span) else {
                    return QTy::Plain;
                };
                self.step_field(&base_ty, &base_qty, name, e.span)
            }
            ExprKind::Record(fields) => {
                let mut map = BTreeMap::new();
                for f in fields {
                    if self.g.over_limit() { return QTy::Plain; }
                    let fq = self.walk_expr(&f.value);
                    if map.insert(field_label(&f.name), fq).is_some() {
                        self.note_unsupported("duplicate_record_field", f.name_span);
                    }
                }
                QTy::record(QRow { fields: map, tail: None }, self.g)
            }
            ExprKind::RecordUpdate(base, fields) => {
                let base_qty = self.walk_expr(base);
                if self.g.over_limit() { return QTy::Plain; }
                let mut field_qtys: Vec<(String, Span, QTy)> = Vec::with_capacity(fields.len());
                for f in fields {
                    let fq = self.walk_expr(&f.value);
                    if self.g.over_limit() { return QTy::Plain; }
                    field_qtys.push((field_label(&f.name), f.value.span, fq));
                }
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
                    QTy::Record(r) => {
                        for (label, fspan, fq) in &field_qtys {
                            if self.g.over_limit() { return QTy::Plain; }
                            match r.row().fields.get(label) {
                                Some(dst) => {
                                    self.fit(fq, dst, EdgeWhy::RecordUpdate(*fspan), *fspan);
                                }
                                None => {
                                    self.note_unsupported("record_update_missing_field", *fspan);
                                }
                            }
                        }
                    }
                    // `Plain` arm: reads `head_ty`/`zonk_ty` of `res_ty` as `Ty::Record`,
                    // reporting `record_update_missing_field` or `record_update_non_record_type`.
                    QTy::Plain if matches!(head_ty(self.t, &res_ty), Ty::Record(_)) => {
                        let Ty::Record(row) = zonk_ty(self.t, &res_ty) else { unreachable!() };
                        let row_labels = row.row_parts().0;
                        for (label, fspan, fq) in &field_qtys {
                            if self.g.over_limit() { return QTy::Plain; }
                            if row_labels.iter().any(|(l, _)| l == label) {
                                self.fit(fq, &QTy::Plain, EdgeWhy::RecordUpdate(*fspan), *fspan);
                            } else {
                                self.note_unsupported("record_update_missing_field", *fspan);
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
                let base_qty = match base.as_deref() {
                    Some(b) => {
                        let q = self.walk_expr(b);
                        if self.g.over_limit() { return QTy::Plain; }
                        Some((b.span, q))
                    }
                    None => None,
                };
                let mut field_qtys: Vec<(&str, Span, QTy)> = Vec::with_capacity(fields.len());
                for f in fields {
                    let fq = self.walk_expr(&f.value);
                    if self.g.over_limit() { return QTy::Plain; }
                    field_qtys.push((f.name.as_str(), f.value.span, fq));
                }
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
                let QTy::Con(c) = &res else {
                    self.note_unsupported("struct_lit_type_mismatch", e.span);
                    return QTy::Plain;
                };
                if c.con() != TyCon::Adt(self.r.ctor(ctor).type_id) {
                    self.note_unsupported("struct_lit_type_mismatch", e.span);
                    return QTy::Plain;
                }
                if let Some((bspan, bq)) = base_qty {
                    self.fit(&bq, &res, EdgeWhy::StructUpdate(bspan), bspan);
                }
                if self.r.ctor(ctor).field_names.is_none() {
                    self.note_unsupported("missing_ctor_field_names", e.span);
                    return QTy::Plain;
                }
                for (fname, fspan, fq) in &field_qtys {
                    if self.g.over_limit() { return QTy::Plain; }
                    let Some(fi) = self.struct_field_index(ctor, fname) else {
                        self.note_unsupported("missing_struct_lit_field", *fspan);
                        return QTy::Plain;
                    };
                    let declared = self.open_ctor_field(ctor, fi, c.args(), *fspan);
                    self.fit(fq, &declared, EdgeWhy::FieldInit(*fspan), *fspan);
                }
                res
            }
            ExprKind::While { cond, body } => {
                // Loop seed comes from `Typed.loop_sites`, not re-derived here.
                let _ = self.walk_expr(cond);
                if let Some(dc) = &mut self.direct_check {
                    dc.loop_depth += 1;
                }
                let _ = self.walk_block(body);
                if let Some(dc) = &mut self.direct_check {
                    dc.loop_depth -= 1;
                }
                QTy::Plain
            }
            ExprKind::For { pat, iter, body } => self.walk_for(e, pat, iter, body),
            ExprKind::Return(val) => {
                if self.direct_check.is_some() {
                    self.note_unsupported("disallowed_in_check", e.span);
                    return QTy::Plain;
                }
                if let Some(x) = val {
                    let xq = self.walk_expr(x);
                    let target = self.ret_target.clone();
                    self.fit(&xq, &target, EdgeWhy::Return(e.span), e.span);
                }
                self.never_arrives(e)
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
                self.fit(&xq, &ann_qty, EdgeWhy::Annotation(e.span), e.span);
                ann_qty
            }
            // Explicit unsupported arms (no wildcard): every deferred construct
            // is named so new AST variants cannot slip past unchecked.
            ExprKind::BigInt(_) => {
                self.note_unsupported("big_int", e.span);
                QTy::Plain
            }
            ExprKind::Hole(_) => self.never_arrives(e),
            ExprKind::Handle(body, h) => self.walk_handle(e, body, h),
            ExprKind::Assert(cond) => {
                self.walk_check(cond, CheckOf::Assert, cond.span);
                QTy::Plain
            }
            ExprKind::Resume(args) => self.walk_resume(e, args),
            ExprKind::Interp(parts) => {
                for part in parts {
                    if self.g.over_limit() { return QTy::Plain; }
                    match part {
                        InterpPart::Lit(_) => {}
                        InterpPart::Expr { expr: x, .. } => {
                            let xq = self.walk_expr(x);
                            let Some(x_ty) = self.expr_ty(x.id, x.span) else {
                                continue;
                            };
                            self.meet_display(&x_ty, xq, Some((x.id, UseAt::Interp)), x.span);
                        }
                    }
                }
                QTy::Plain
            }
            ExprKind::Try(x) => self.walk_try(e, x),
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
                let Some((key_qty, val_qty)) = (match &res {
                    QTy::Con(c) if matches!(c.con(), TyCon::Adt(_)) => {
                        self.dict_key_val(c.args(), e.span)
                    }
                    QTy::Plain
                    | QTy::Param(_)
                    | QTy::Fn(_)
                    | QTy::Tuple(_)
                    | QTy::Array(_)
                    | QTy::Record(_)
                    | QTy::Con(_) => {
                        self.note_unsupported("malformed_dict_type", e.span);
                        None
                    }
                }) else {
                    return QTy::Plain;
                };
                let Some(key_ty) = self.dict_key_ty(&res_ty, e.span) else {
                    return QTy::Plain;
                };
                let proof_key = Some((e.id, UseAt::Expr));
                if entries.is_empty() {
                    // Without a key to hand over, the type has the goal by itself.
                    self.meet_dict_key_goal(&key_ty, &key_qty, proof_key, e.span);
                }
                for (kx, vx) in entries {
                    if self.g.over_limit() { return QTy::Plain; }
                    let kq = self.walk_expr(kx);
                    let vq = self.walk_expr(vx);
                    self.fit_dict_key((&kq, kx.span), &key_ty, &key_qty, proof_key, kx.span);
                    self.fit(&vq, &val_qty, EdgeWhy::DictVal(vx.span), vx.span);
                }
                res
            }
            ExprKind::NamedArg { value, .. } => self.walk_expr(value),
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
                // Without recorded identities: only those of effect labels and of
                // the arguments of data types are ever read.
                return QTy::con(
                    TyCon::Cont,
                    QArgs { nodes: Rc::from([QArg::Ty(resume_fn)]), tys: Rc::from([]) },
                    self.g,
                );
            }
        }
        let prev_unsup = self.unsupported.len();
        if let Some(binding) = self.fn_named_by(e) {
            return self.instantiate_fn_binding(&binding, e.span);
        }
        if self.g.over_limit() || self.unsupported.len() > prev_unsup {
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

    /// Meet trait goals of a use via [`meet_goals`].
    fn meet_goals(
        &mut self,
        goals: Vec<Goal>,
        sink: QId,
        proof_key: Option<(NodeId, UseAt)>,
        span: Span,
    ) {
        let ctx = QualCtx {
            r: self.r,
            t: self.t,
            gen_map: &self.gen_map,
            must_finish: sink,
            source: self.source,
            span,
            line: self.line(span),
            decl_args: None,
            from_two_decls: false,
        };
        if let Err(u) =
            meet_goals(goals, sink, &self.bound_frames, proof_key, &ctx, self.goals, self.g)
        {
            self.unsupported.push(u);
        }
    }

    /// A copy of `summary` for a use with the type arguments `args`, with the
    /// copy's own goals met. An `extern "C"` function may run for ever unless
    /// its certified wrapper calls it directly: when `use_expr` is in
    /// [`Typed::certified_calls`], the extern's `ExternFn` seed is omitted on
    /// this copy.
    fn inst_summary(
        &mut self,
        summary: &Summary,
        args: &[Ty],
        use_expr: Option<NodeId>,
        use_sink: QId,
        proof_key: Option<(NodeId, UseAt)>,
        span: Span,
    ) -> QTy {
        let line = self.line(span);
        let certified = use_expr.is_some_and(|id| self.t.certified_calls.contains(&id));
        let mut ctx = QualCtx {
            r: self.r,
            t: self.t,
            gen_map: &self.gen_map,
            must_finish: use_sink,
            source: self.source,
            span,
            line,
            decl_args: None,
            from_two_decls: false,
        };
        match instantiate_summary(summary, args, span, certified, &mut ctx, self.g) {
            Ok((q, copy_goals)) => {
                if !copy_goals.is_empty() || proof_key.is_some() {
                    self.meet_goals(copy_goals, use_sink, proof_key, span);
                }
                q
            }
            Err(u) => {
                self.unsupported.push(u);
                QTy::Plain
            }
        }
    }

    /// `h.op`, given a copy of `op` and the type `handle` of `h`: a function that
    /// passes the arguments of its label through `h` and not through a row. So
    /// the label is handed to `h`, and the row is left without it.
    ///
    /// An operation of an effect without parameters has no label to hand over
    /// and asks nothing of `h`. One that has a label needs a handle to take it:
    /// a plain `handle` here means the pass and inference disagree on the
    /// handle's type, which is reported (`cap_op_without_handle`) unless an
    /// earlier report already explains why the value is plain.
    fn op_at_handle(&mut self, op_copy: QTy, handle: &QTy, span: Span) -> QTy {
        match op_copy {
            QTy::Fn(f) if !f.row().is_empty() && matches!(handle, QTy::Plain) => {
                if self.unsupported.is_empty() {
                    self.note_unsupported("cap_op_without_handle", span);
                }
                QTy::Plain
            }
            QTy::Fn(f) => {
                for label in f.row().iter_labels() {
                    if self.g.over_limit() { return QTy::Plain; }
                    let lv = label_value(label.clone(), self.g);
                    self.fit(&lv, handle, EdgeWhy::Arg(span), span);
                }
                QTy::fn_ty(f.params().to_vec(), f.ret().clone(), f.own(), Rc::new(ERow::default()))
            }
            // The copy could not be made, which is reported.
            other => other,
        }
    }

    /// Build a fresh qualified function type for one use of a specially checked
    /// built-in from its recorded use type (`Typed.insts`) and link its
    /// callback parameter according to `rule`:
    /// - `RunLastInCall`: callback's own qualifier flows into the built-in's
    ///   own, callback's result flows into the built-in's result, and the
    ///   callback's non-instanced effect labels link with their partners in
    ///   the built-in's row.
    /// - `RunFirstInCall`: callback's own qualifier flows into the built-in's
    ///   own.
    /// - `RunInResult(idx)`: parameter `idx`'s own qualifier flows into the
    ///   own qualifier of the function returned by the built-in (ignoring any
    ///   written `total` on the built-in's declared return type).
    /// - `Identity`: sole parameter flows into the result.
    /// - `NoCallback`: no callback edges.
    ///
    /// Every parameter or result position of the qualified use type that `rule`
    /// leaves unlinked (not including the callback's effect row) must hold no
    /// function type (`QTy::contains_fn`); otherwise the call reports
    /// `callback_builtin_shape`.
    fn instantiate_callback_builtin(
        &mut self,
        rule: CallbackBuiltin,
        val_expr_id: NodeId,
        span: Span,
    ) -> QTy {
        let Some(ty) = self.t.insts.get(&val_expr_id).map(|i| i.ty.clone()) else {
            self.note_unsupported("missing_builtin_inst", span);
            return QTy::Plain;
        };
        let prev_unsup = self.unsupported.len();
        let qty = self.qualify(&ty, None, span);
        if self.g.over_limit() || self.unsupported.len() > prev_unsup {
            return QTy::Plain;
        }
        let QTy::Fn(ref f) = qty else {
            self.note_unsupported("builtin_non_fn", span);
            return QTy::Plain;
        };
        let (params, ret, own, row) = (f.params(), f.ret(), f.own(), f.row());
        let unlinked: Vec<&QTy> = match rule {
            CallbackBuiltin::RunLastInCall => {
                let Some((QTy::Fn(cb), other_params)) = params.split_last() else {
                    self.note_unsupported("callback_builtin_shape", span);
                    return QTy::Plain;
                };
                self.g.edge(cb.own(), own, EdgeWhy::Call(span));
                self.fit(cb.ret(), ret, EdgeWhy::Ret(span), span);
                if let Err(kind) = sub_effect_row(
                    cb.row(),
                    row,
                    Dir::Forward,
                    &self.t.param_flow,
                    EdgeWhy::Effect(span),
                    self.g,
                ) {
                    self.note_unsupported(kind, span);
                }
                other_params.iter().chain(cb.params().iter()).collect()
            }
            CallbackBuiltin::RunFirstInCall => {
                // The callback's effect row is deliberately not linked: `ad::jvp`
                // and `ad::vjp` leave it out of the built-in's type, and lowering
                // refuses every live use whose differentiated function performs an
                // outer effect (`E_AD_OUTER_EFFECT`) or takes or calls a function
                // not known at compile time (`E_AD_UNSUPPORTED`). If lowering ever
                // stops refusing such uses, this arm must link the callback's row
                // as `RunLastInCall` does.
                let Some((QTy::Fn(cb), other_params)) = params.split_first() else {
                    self.note_unsupported("callback_builtin_shape", span);
                    return QTy::Plain;
                };
                self.g.edge(cb.own(), own, EdgeWhy::Call(span));
                other_params
                    .iter()
                    .chain(cb.params().iter())
                    .chain([cb.ret(), ret])
                    .collect()
            }
            CallbackBuiltin::RunInResult(idx) => {
                // The callback's effect row is deliberately not linked. For
                // `ad::grad` and `ad::value_and_grad`, lowering refuses every live
                // use whose differentiated function performs an outer effect
                // (`E_AD_OUTER_EFFECT`) or takes or calls a function not known at
                // compile time (`E_AD_UNSUPPORTED`). For `device::compile`,
                // inference requires a statically named `@kernel` or gradient of a
                // `total fn` (`E_DEVICE_KERNEL_VALUE`), `@kernel` declarations
                // must be pure (`E_KERNEL_NOT_PURE`), and compiled gradients are
                // refused on outer effects at lowering (`E_AD_OUTER_EFFECT`,
                // `E_STABLEHLO_UNSUPPORTED`). If the compiler ever stops refusing
                // such uses, this arm must link the callback's row as
                // `RunLastInCall` does.
                let (Some(QTy::Fn(cb)), QTy::Fn(ret_fn)) = (params.get(idx), ret) else {
                    self.note_unsupported("callback_builtin_shape", span);
                    return QTy::Plain;
                };
                self.g.edge(cb.own(), ret_fn.own(), EdgeWhy::Call(span));
                params
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| i != idx)
                    .map(|(_, p)| p)
                    .chain(cb.params().iter())
                    .chain(ret_fn.params().iter())
                    .chain([cb.ret(), ret_fn.ret()])
                    .collect()
            }
            CallbackBuiltin::Identity => {
                let Some((arg, other_params)) = params.split_first() else {
                    self.note_unsupported("callback_builtin_shape", span);
                    return QTy::Plain;
                };
                self.fit(arg, ret, EdgeWhy::Ret(span), span);
                other_params.iter().collect()
            }
            CallbackBuiltin::NoCallback => {
                params.iter().chain(std::iter::once(ret)).collect()
            }
        };
        // Reject a function type in any parameter or result part of the use
        // type that no arm linked. The callback's effect row is not among
        // `unlinked`: `RunLastInCall` links it, while `RunFirstInCall` and
        // `RunInResult` leave it unlinked under the compiler refusals above.
        if unlinked.into_iter().any(QTy::contains_fn) {
            self.note_unsupported("callback_builtin_shape", span);
            return QTy::Plain;
        }
        qty
    }

    /// Allocate a fresh copy for a use of a named callable, `let`-bound
    /// lambda/alias, or top-level `let` constant, then apply any `let`
    /// annotations carried by `binding`.
    ///
    /// A top-level `let` is summarized as a zero-parameter `total` callable
    /// `() -> T`; each use (direct or through a local `let` alias) gets its
    /// own copy of that summary and takes its result `T` without linking the
    /// constant's own qualifier into the caller.
    fn instantiate_fn_binding(&mut self, binding: &FnBinding, use_span: Span) -> QTy {
        let prev_unsup = self.unsupported.len();
        let copy_sink = binding
            .anns
            .first()
            .map(|a| a.let_sink)
            .unwrap_or(self.must_finish);
        let mut cur = match &binding.target {
            FnTarget::PrevDef { target, val_expr_id, handle } => {
                let target = *target;
                let val_expr_id = *val_expr_id;
                let Some(summary) = self.summaries.get(&target).cloned() else {
                    self.note_unsupported("unsummarized_alias_def", use_span);
                    return QTy::Plain;
                };
                let args: Vec<Ty> = match target {
                    ValueRef::Def(_) | ValueRef::Op(_) | ValueRef::Method(..) => self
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
                };
                let copy = self.inst_summary(
                    &summary,
                    &args,
                    Some(val_expr_id),
                    copy_sink,
                    Some((val_expr_id, UseAt::Expr)),
                    use_span,
                );
                match handle {
                    Some(handle) => self.op_at_handle(copy, handle, use_span),
                    None => copy,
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
                self.use_group_callable(
                    id,
                    &args,
                    copy_sink,
                    val_expr_id.map(|eid| (eid, UseAt::Expr)),
                    use_span,
                )
            }
            FnTarget::CallbackBuiltin { rule, val_expr_id } => {
                self.instantiate_callback_builtin(*rule, *val_expr_id, use_span)
            }
        };
        let is_const = matches!(
            &binding.target,
            FnTarget::PrevDef { target: ValueRef::Def(d), .. }
                if self.r.def(*d).kind == DefKind::Let
        );
        if is_const {
            cur = match cur {
                QTy::Fn(f) if f.params().is_empty() => f.ret().clone(),
                _ => {
                    // Net: every `DefKind::Let` summary is a zero-parameter
                    // `QTy::Fn`; no program is known to get here.
                    if self.unsupported.len() == prev_unsup {
                        self.note_unsupported("const_summary_shape", use_span);
                    }
                    QTy::Plain
                }
            };
        }
        for ann in &binding.anns {
            if self.g.over_limit() { return QTy::Plain; }
            let line = self.sources.get(ann.let_source).line(ann.ann_span.start);
            let mut ctx = QualCtx {
                r: self.r,
                t: self.t,
                gen_map: &ann.let_gen_map,
                must_finish: ann.let_sink,
                source: ann.let_source,
                span: ann.ann_span,
                line,
                decl_args: None,
                from_two_decls: false,
            };
            let ann_qty = match qualify_ty(&ann.pat_ty, Some(&ann.written), &mut ctx, self.g) {
                Ok(q) => q,
                Err(u) => {
                    self.unsupported.push(u);
                    return QTy::Plain;
                }
            };
            self.fit(&cur, &ann_qty, EdgeWhy::Annotation(ann.let_span), ann.let_span);
            cur = ann_qty;
        }
        cur
    }

    /// A use of a top-level name that `fn_named_by` does not know as a
    /// callable or constant of this or an earlier group.
    fn walk_value_ref(&mut self, e: &Expr, v: ValueRef) -> QTy {
        match self.value_ref_at(e, v) {
            ValueRef::Def(_) => {
                // Net: every walked top-level `fn` and `let` is summarized
                // before use; no program is known to get here.
                self.note_unsupported("def_without_summary", e.span);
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
                self.note_unsupported("method_without_summary", e.span);
                QTy::Plain
            }
        }
    }

    fn walk_pipe(&mut self, e: &Expr, lhs: &Expr, rhs: &Expr) -> QTy {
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

    /// Call the default-value helper for one omitted argument (`ArgSource::Default`)
    /// with its recorded type arguments (`d.callee`), direct-in-check guard, and
    /// effect coercions (`d.call`).
    fn call_default_arg(&mut self, d: DefaultArg) -> QTy {
        let prev_unsup = self.unsupported.len();
        let Some(binding) = self.fn_of_value(ValueRef::Def(d.helper), d.callee, d.span, None)
        else {
            if self.unsupported.len() == prev_unsup {
                // No program gets here: `graph_with_dispatch` places every
                // default helper in an earlier group or this one via
                // `Typed.default_args`.
                self.note_unsupported("default_helper_without_summary", d.span);
            }
            return QTy::Plain;
        };
        let callee_qty = self.instantiate_fn_binding(&binding, d.span);
        if self.g.over_limit() || self.unsupported.len() > prev_unsup {
            return QTy::Plain;
        }
        // No program gets here: every default helper is created with the closed
        // empty row `! {}`, so an impure default is refused before the pass.
        if !self.check_direct_effects(d.callee, d.span) {
            return QTy::Plain;
        }
        self.finish_call(Some(d.call), callee_qty, &[], d.span)
    }

    /// The qualified arguments of call `id`, in the order of the callee's
    /// parameters.
    ///
    /// Walks `receiver` (if any: argument 0 for a dot-call of a function,
    /// built-in, or trait method; absent for a capability operation, whose
    /// handle is not an argument), followed by `args` in call-parts order.
    /// Without an entry in `Typed.dot_args` those are the arguments; with one,
    /// each `Arg(i)` takes the `i`-th walked value and each `Default(d)` calls
    /// the default helper. For `with`, the continuation callback is not listed
    /// and is appended afterwards by the caller.
    fn plan_args(
        &mut self,
        id: NodeId,
        receiver: Option<(QTy, Span)>,
        args: &[&Expr],
        call_span: Span,
    ) -> Vec<(QTy, Span)> {
        let mut written: Vec<(QTy, Span)> =
            Vec::with_capacity(usize::from(receiver.is_some()) + args.len());
        if let Some(recv) = receiver {
            written.push(recv);
        }
        for a in args {
            if self.g.over_limit() { return Vec::new(); }
            written.push((self.walk_expr(a), a.span));
        }
        let Some(plan) = self.t.dot_args.get(&id).cloned() else {
            return written;
        };
        let mut ordered = Vec::with_capacity(plan.len());
        for src in plan {
            if self.g.over_limit() { return Vec::new(); }
            match src {
                ArgSource::Arg(i) => match written.get(i) {
                    Some(arg) => ordered.push(arg.clone()),
                    None => {
                        // No program gets here: `Typed.dot_args` is recorded
                        // only for an unfailed match whose `Arg(i)` indices
                        // come from the receiver and arguments list.
                        self.note_unsupported("dot_arg_index_out_of_bounds", call_span);
                        ordered.push((QTy::Plain, call_span));
                    }
                },
                ArgSource::Default(d) => {
                    let val = self.call_default_arg(d);
                    ordered.push((val, d.span));
                }
            }
        }
        ordered
    }

    fn walk_call(&mut self, e: &Expr, callee: &Expr, args: &[&Expr]) -> QTy {
        let receiver = if self.t.dot_calls.contains_key(&e.id) {
            let ExprKind::Field(base, ..) = &callee.kind else {
                // No program gets here: `Typed.dot_calls` is recorded only
                // where `Expr::as_method` matched a field expression.
                self.note_unsupported("dot_call_not_field", e.span);
                return QTy::Plain;
            };
            Some((self.walk_expr(base), base.span))
        } else {
            None
        };
        let callee_qty = self.walk_expr(callee);
        let arg_qtys = self.plan_args(e.id, receiver, args, e.span);
        if !self.check_direct_effects(callee.id, e.span) {
            return QTy::Plain;
        }
        let ret = self.finish_call(Some(e.id), callee_qty, &arg_qtys, e.span);
        if self.callee_returns_never(callee.id) {
            return self.never_arrives(e);
        }
        ret
    }

    /// Shared tail of a call (direct call, dot-call, pipe, default-value helper
    /// call, `resume`, `with`, a method spelling via `call_method`, or the one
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
            QTy::Con(c) if c.con() == TyCon::Cont && c.args().nodes.len() == 1 => {
                match c.args().nodes.first() {
                    Some(QArg::Ty(inner)) => inner.clone(),
                    _ => {
                        self.note_unsupported("malformed_cont_type", call_span);
                        return QTy::Plain;
                    }
                }
            }
            other => other,
        };
        match callee_qty {
            QTy::Fn(f) => {
                if args.len() != f.params().len() {
                    self.note_unsupported("call_arity_mismatch", call_span);
                    return QTy::Plain;
                }
                for ((aq, arg_span), pq) in args.iter().zip(f.params().iter()) {
                    self.fit(aq, pq, EdgeWhy::Arg(*arg_span), *arg_span);
                    if self.g.over_limit() { return QTy::Plain; }
                }
                self.link_row(call_id, f.row(), call_span);
                if self.g.over_limit() { return QTy::Plain; }
                self.g.edge(f.own(), self.ambient, EdgeWhy::Call(call_span));
                f.ret().clone()
            }
            _ => {
                if self.unsupported.is_empty() {
                    self.note_unsupported("indirect_call_shape", call_span);
                }
                QTy::Plain
            }
        }
    }

    fn walk_compare(
        &mut self,
        e: &Expr,
        op: BinOp,
        lhs: (QTy, Span),
        rhs: (QTy, Span),
    ) -> Option<Ty> {
        // Both sides have the one type they were compared at.
        let Some(Ty::Fn(sides, _, _)) = self.t.insts.get(&e.id).map(|inst| &inst.ty) else {
            self.note_unsupported("op_missing_trait_inst", e.span);
            return None;
        };
        let (tr, method) =
            if matches!(op, BinOp::Eq | BinOp::Ne) { ("Eq", "eq") } else { ("Ord", "cmp") };
        let operands = [lhs, rhs];
        self.call_std_method(
            tr,
            method,
            &sides[..1],
            &operands,
            Some(e.id),
            Some((e.id, UseAt::Expr)),
            e.span,
        );
        Some(sides[0].clone())
    }

    /// Walk `x == y` at the top of an `assert`, meeting its `Eq` goal and
    /// applying [`Self::meet_assert_eq_ord`] for the key `Ord` that `Dict`
    /// equality assertions may run.
    fn walk_assert_eq(&mut self, e: &Expr, lhs: &Expr, rhs: &Expr) -> QTy {
        let lq = self.walk_expr(lhs);
        let rq = self.walk_expr(rhs);
        if let Some(cmp_ty) =
            self.walk_compare(e, BinOp::Eq, (lq.clone(), lhs.span), (rq.clone(), rhs.span))
        {
            self.meet_assert_eq_ord(
                e,
                (&lq, lhs.span),
                (&rq, rhs.span),
                &cmp_ty,
                Some((e.id, UseAt::Expr)),
            );
        }
        QTy::Plain
    }

    /// Meet the `Ord` goal of a `Dict` key at an `assert x == y`:
    /// - When the compared type is a prelude `Dict` whose key type holds no
    ///   type variable, or a bound in scope gives `Ord` for that key type,
    ///   meet `Ord` of the key as proved through [`Self::meet_dict_key_goal`].
    /// - Otherwise, when the compared type is a type variable or a prelude
    ///   `Dict` whose key type holds one, ask `Ord` as unproved (unless a
    ///   bound in scope gives `Ord` for the compared variable).
    /// - Any other compared type (including a `Dict` nested in a tuple,
    ///   record, or `Option`) needs no extra `Ord` goal.
    fn meet_assert_eq_ord(
        &mut self,
        e: &Expr,
        lhs: (&QTy, Span),
        rhs: (&QTy, Span),
        cmp_ty: &Ty,
        proof_key: Option<(NodeId, UseAt)>,
    ) {
        let cmp_ty = zonk_ty(self.t, cmp_ty);
        match &cmp_ty {
            Ty::Con(TyCon::Adt(tid), _) if is_prelude_dict(self.r, *tid) => {
                let Some(key_ty) = self.dict_key_ty(&cmp_ty, e.span) else {
                    return;
                };
                let Some(ord) = self.r.trait_named("Ord") else {
                    self.note_unsupported("missing_trait_method", e.span);
                    return;
                };
                let proved = !ty_has_var(&key_ty)
                    || goal_proved_in_scope(
                        self.r,
                        self.t,
                        ord,
                        &key_ty,
                        &self.scope_bounds,
                        self.g.budget(),
                    );
                if self.g.over_limit() {
                    return;
                }
                if proved {
                    let prev_unsup = self.unsupported.len();
                    let key_qty = self.qualify(&key_ty, None, e.span);
                    if self.unsupported.len() > prev_unsup {
                        return;
                    }
                    for (side_q, side_span) in [lhs, rhs] {
                        if let QTy::Con(c) = side_q {
                            if matches!(c.con(), TyCon::Adt(_)) {
                                if let Some((side_key, _)) = self.dict_key_val(c.args(), side_span) {
                                    self.fit(
                                        &side_key,
                                        &key_qty,
                                        EdgeWhy::DictKey(side_span),
                                        side_span,
                                    );
                                }
                            }
                        }
                    }
                    self.meet_dict_key_goal(&key_ty, &key_qty, proof_key, e.span);
                } else {
                    match self.goals.may_run_marked_unproved(self.r, self.t, ord, &key_ty) {
                        Ok(true) => self.note_unsupported("derived_fn_instance", e.span),
                        Ok(false) => {}
                        Err(kind) => self.note_unsupported(kind, e.span),
                    }
                }
            }
            Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) => {
                let Some(ord) = self.r.trait_named("Ord") else {
                    self.note_unsupported("missing_trait_method", e.span);
                    return;
                };
                let proved = goal_proved_in_scope(
                    self.r,
                    self.t,
                    ord,
                    &cmp_ty,
                    &self.scope_bounds,
                    self.g.budget(),
                );
                if self.g.over_limit() {
                    return;
                }
                if !proved {
                    match self.goals.may_run_marked_unproved(self.r, self.t, ord, &cmp_ty) {
                        Ok(true) => self.note_unsupported("derived_fn_instance", e.span),
                        Ok(false) => {}
                        Err(kind) => self.note_unsupported(kind, e.span),
                    }
                }
            }
            _ => {}
        }
    }

    fn walk_binary(&mut self, e: &Expr, op: BinOp, lhs: &Expr, rhs: &Expr) -> QTy {
        let lq = self.walk_expr(lhs);
        let rq = self.walk_expr(rhs);
        match op {
            BinOp::And | BinOp::Or | BinOp::Mod => QTy::Plain,
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                let _ = self.walk_compare(e, op, (lq, lhs.span), (rq, rhs.span));
                QTy::Plain
            }
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Concat => {
                self.call_inst_method(e.id, &[(lq, lhs.span), (rq, rhs.span)], e.span)
            }
            BinOp::MatMul => {
                self.note_unsupported("matmul", e.span);
                QTy::Plain
            }
            BinOp::Pipe => unreachable!("handled in walk_expr"),
        }
    }

    /// A call of a library trait's method that the program spells without naming
    /// it: [`Self::call_method`] of `method` of `trait_name`.
    #[allow(clippy::too_many_arguments)]
    fn call_std_method(
        &mut self,
        trait_name: &str,
        method: &str,
        args: &[Ty],
        operands: &[(QTy, Span)],
        call_id: Option<NodeId>,
        proof_key: Option<(NodeId, UseAt)>,
        span: Span,
    ) -> QTy {
        let found = self.r.trait_named(trait_name).and_then(|tr| {
            let mi = self.r.trait_(tr).methods.iter().position(|m| m.name == method)?;
            Some((tr, mi as u32))
        });
        let Some((tr, mi)) = found else {
            self.note_unsupported("missing_trait_method", span);
            return QTy::Plain;
        };
        self.call_method(tr, mi, args, operands, call_id, proof_key, span)
    }

    /// Format a value of type `ty` through `Display.display`, meeting its
    /// `Display` goal against `self.must_finish`. Used both for a written
    /// `"{x}"` interpolation and for each error type the entry formats.
    pub(crate) fn meet_display(
        &mut self,
        ty: &Ty,
        val: QTy,
        proof_key: Option<(NodeId, UseAt)>,
        span: Span,
    ) {
        let part = [(val, span)];
        self.call_std_method(
            "Display",
            "display",
            std::slice::from_ref(ty),
            &part,
            None,
            proof_key,
            span,
        );
    }

    fn walk_unary(&mut self, e: &Expr, op: UnOp, inner: &Expr) -> QTy {
        let iq = self.walk_expr(inner);
        match op {
            UnOp::Not => QTy::Plain,
            UnOp::Neg => self.call_inst_method(e.id, &[(iq, inner.span)], e.span),
        }
    }

    /// A call of method `mi` of `tr` that the program spells as an operator, a
    /// literal, an index, a comparison, an interpolation, a conversion, or a
    /// `for` loop: a copy of the method's declared summary at `args`, its goals
    /// met, then the shared tail of any call.
    #[allow(clippy::too_many_arguments)]
    fn call_method(
        &mut self,
        tr: TraitId,
        mi: u32,
        args: &[Ty],
        operands: &[(QTy, Span)],
        call_id: Option<NodeId>,
        proof_key: Option<(NodeId, UseAt)>,
        span: Span,
    ) -> QTy {
        let v = ValueRef::Method(tr, mi);
        if !self.ensure_summary(v, span) {
            return QTy::Plain;
        }
        let summary = self.summaries[&v].clone();
        let prev_unsup = self.unsupported.len();
        let callee = self.inst_summary(&summary, args, None, self.must_finish, proof_key, span);
        if self.g.over_limit() || self.unsupported.len() > prev_unsup {
            return QTy::Plain;
        }
        self.finish_call(call_id, callee, operands, span)
    }

    /// Read the trait method recorded in `Typed.insts` for `id` (an operator,
    /// `op=`, or polymorphic literal) and call it via [`Self::call_method`].
    fn call_inst_method(
        &mut self,
        id: NodeId,
        operands: &[(QTy, Span)],
        span: Span,
    ) -> QTy {
        let Some(inst) = self.t.insts.get(&id) else {
            self.note_unsupported("op_missing_trait_inst", span);
            return QTy::Plain;
        };
        let Target::Value(ValueRef::Method(tr, mi)) = inst.target else {
            self.note_unsupported("op_missing_trait_inst", span);
            return QTy::Plain;
        };
        let args = inst.args.clone();
        self.call_method(tr, mi, &args, operands, Some(id), Some((id, UseAt::Expr)), span)
    }

    /// The declared scheme of `op`, or a report that there is none.
    fn op_scheme(&mut self, op: OpId, span: Span) -> Option<&'a Scheme> {
        let scheme = self.t.op_schemes.get(op.index());
        if scheme.is_none() {
            self.note_unsupported("missing_op_scheme", span);
        }
        scheme
    }

    /// What each type variable that an operation has of its own stands for in
    /// the clause with `resume_id`, from [`Typed::clause_op_vars`].
    fn clause_op_vars(&mut self, resume_id: NodeId, span: Span) -> Option<&'a [Ty]> {
        match self.t.clause_op_vars.get(&resume_id) {
            Some(vars) => Some(vars.as_slice()),
            None => {
                self.note_unsupported("missing_clause_op_vars", span);
                None
            }
        }
    }

    /// Build declaration arguments for an operation's scheme as seen from a
    /// handler clause or a `resume` mention: the effect's parameters come from
    /// `label_args`, and the operation's own variables get `Plain` (for types),
    /// fresh row nodes (unseeded in an operand, directed into the holding
    /// function's sink in a `resume` result) for effect rows, or empty record
    /// rows (no further fields) for record rows, paired with `op_own_tys`,
    /// which has one type for each of them ([`Typed::clause_op_vars`]).
    fn op_clause_decl_args(
        &mut self,
        op: OpId,
        label_args: &QArgs,
        op_own_tys: &[Ty],
        sink_for_row: Option<QId>,
        span: Span,
    ) -> Option<QArgs> {
        let scheme = self.op_scheme(op, span)?;
        if op_own_tys.is_empty() && scheme.kinds.len() == label_args.nodes.len() {
            return Some(label_args.clone());
        }
        let tys = label_args.tys.iter().chain(op_own_tys).cloned().collect();
        let mut nodes = label_args.nodes.to_vec();
        for &kind in scheme.kinds.iter().skip(label_args.nodes.len()) {
            match kind {
                Kind::Type => nodes.push(QArg::Ty(QTy::Plain)),
                Kind::EffectRow => {
                    let q = self.g.fresh();
                    if let Some(sink) = sink_for_row {
                        self.g.edge(q, sink, EdgeWhy::WrittenMark(span));
                    }
                    if self.g.over_limit() { return None; }
                    nodes.push(QArg::EffectRow(q, Rc::new(ERow::default())));
                }
                Kind::RecordRow => {
                    nodes.push(QArg::RecordRow(QRow { fields: BTreeMap::new(), tail: None }));
                }
            }
        }
        Some(QArgs { nodes: Rc::from(nodes), tys })
    }

    /// The types of the operands of `op` as its clause sees them: the declared
    /// ones, at the clause's own `label_args` for the effect's parameters and at
    /// `op_own_tys` (from [`Typed::clause_op_vars`]) for the operation's own
    /// variables. This is the only place a clause's operand types are read.
    /// Returns `None` if that reported an `Unsupported`.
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
            from_two_decls: false,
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
    /// and a seed for each loop site recorded in `handle_id` (seeding `handler`
    /// itself for [`HandlerPart::Whole`]).
    ///
    /// The sites are taken in the order they were recorded, whatever part they
    /// are in: of two sites that seed one node, the first one seeded is kept.
    /// A recorded part that matches no node in `parts` reports
    /// `handle_part_not_found` as a safety net; no program is known to reach it.
    fn handler_parts(
        &mut self,
        handle_id: NodeId,
        handler: QId,
        parts: &[(HandlerPart, Span)],
    ) -> HashMap<HandlerPart, QId> {
        let mut map = HashMap::with_capacity(parts.len());
        for &(part, span) in parts {
            let node = self.g.fresh();
            self.g.edge(node, handler, EdgeWhy::HandlerPart(part, span));
            if self.g.over_limit() { return HashMap::new(); }
            map.insert(part, node);
        }
        if let Some(entries) = self.loop_sites.by_handle.get(&handle_id) {
            for &(part, seed) in entries {
                let target = match part {
                    HandlerPart::Whole => Some(handler),
                    other => map.get(&other).copied(),
                };
                match target {
                    Some(node) => {
                        self.g.seed(node, seed);
                        if self.g.over_limit() { return HashMap::new(); }
                    }
                    None => self.note_unsupported("handle_part_not_found", seed.span),
                }
            }
        }
        map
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
    fn run_handler_callable(
        &mut self,
        cid: CallableId,
        args: &[(QTy, Span)],
        part: QId,
        r_qty: &QTy,
        span: Span,
    ) {
        let copy = self.use_group_callable(cid, &[], self.must_finish, None, span);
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
        if self.g.over_limit() { return QTy::Plain; }
        let r_qty = self.qualify(&info.result_ty, None, e.span);
        // Without an effect there is no operation clause and no label.
        let param_kinds: &[Kind] =
            info.effect.map_or(&[], |effect| self.r.effect(effect).param_kinds.as_slice());
        let Some(handler_label_args) =
            self.qualify_label_args(&info.effect_args, param_kinds, e.span)
        else {
            return QTy::Plain;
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
        let parts = self.handler_parts(e.id, h_node, &parts);

        if self.g.over_limit() || self.unsupported.len() > prev_unsup {
            return QTy::Plain;
        }

        // Bind every name the `handle` brings into scope. Where a name can be
        // used was settled when names were resolved, and each has an id of its
        // own, so all of them can stay bound from here on.
        if let (Some(effect), Some((as_id, _, _))) = (info.effect, &h.as_name) {
            let Some(handle_ty) = self.t.binder_types.get(as_id) else {
                self.note_unsupported("missing_binder_type", e.span);
                return QTy::Plain;
            };
            let handle = self.qualify(handle_ty, None, e.span);
            if self.unsupported.len() > prev_unsup {
                return QTy::Plain;
            }
            let label = ELabel { effect, args: handler_label_args.clone() };
            let lv = label_value(label, self.g);
            self.fit(&lv, &handle, EdgeWhy::Arg(e.span), e.span);
            self.env.insert(*as_id, handle);
        }
        if let Some((state_id, cell)) = state_cell {
            if let Some(vars) = &mut self.check_local_vars {
                vars.insert(state_id);
                for c in &h.clauses {
                    vars.insert(c.state_id);
                }
            }
            for c in &h.clauses {
                self.env.insert(c.state_id, cell.clone());
            }
            self.env.insert(state_id, cell);
        }
        let outer_row = Rc::clone(self.ambient_row.row());
        for c in &h.clauses {
            self.resume_handlers.insert(
                c.resume_id,
                ResumeInfo {
                    k: k_node,
                    ret: r_qty.clone(),
                    label_args: handler_label_args.clone(),
                    outer_row: Rc::clone(&outer_row),
                },
            );
        }

        let body_label = match info.effect {
            Some(eff) if h.as_name.is_none() && !handler_label_args.nodes.is_empty() => {
                Some(ELabel { effect: eff, args: handler_label_args.clone() })
            }
            _ => None,
        };
        let handled_in_check = info.effect.map(|effect| {
            let base = self.r.effect(effect).label.clone();
            let inst = h.as_name.as_ref().and_then(|(as_id, _, _)| {
                match self.t.binder_types.get(as_id) {
                    Some(Ty::Con(TyCon::Cap(_), args)) => args.last().map(|a| zonk_ty(self.t, a)),
                    _ => None,
                }
            });
            (base, inst)
        });
        let saved_check_loop = self.direct_check.as_mut().map(|dc| {
            let prev = std::mem::replace(&mut dc.loop_depth, 0);
            if let Some(entry) = handled_in_check.clone() {
                dc.handled.push(entry);
            }
            prev
        });
        let body_qty = self.with_ambient_label(body_label, |w| {
            w.in_part(parts[&HandlerPart::Body], |w| w.walk_expr(body))
        });
        if let Some(dc) = &mut self.direct_check {
            if handled_in_check.is_some() {
                dc.handled.pop();
            }
        }

        // `return` clause as a small callable used once, or fit the body into the result.
        if let (Some((pat, ret_expr)), Some(ret_span)) = (&h.ret, ret_span) {
            let spec = CallableSpec {
                origin: SummaryOrigin::Local(pat.id),
                owner: OwnerKind::HandlerClause("<return>".to_string()),
                name_span: ret_span,
                source: self.source,
                params: vec![SpecParam::Pat(pat)],
                fields_of: None,
                contracts: &[],
                body: SpecBody::Expr(ret_expr),
                param_types: SpecParamTypes::Tys(vec![info.body_ty.clone()]),
                ret_ty: info.result_ty.clone(),
                row: SpecRow::Of(Rc::clone(&outer_row)),
                ret_written: None,
                row_written: None,
                is_total: false,
                closed: false,
                implicit_seed: None,
                loop_owner: None,
                own_params: Vec::new(),
                next_param_idx: self.next_param_idx,
                clause: Clause::empty(),
                scope_bounds: Vec::new(),
                capture_mark: self.g.len(),
                returns: Returns::Enclosing,
                shares_sink: Some(self.must_finish),
            };
            let cid = self.analyze_local_callable(&spec, None);
            if let Some(cid) = cid {
                let part = parts[&HandlerPart::Return];
                self.run_handler_callable(cid, &[(body_qty, ret_span)], part, &r_qty, ret_span);
            }
        } else {
            self.fit(&body_qty, &r_qty, EdgeWhy::Ret(body.span), body.span);
        }

        // Each operation clause is a callable used once, here. It is a callable
        // so that its operands are inputs, as a function's parameters are: what
        // an operand carries is handed in to the functions nested in the clause.
        //
        // The use hands over nothing for an operand the program names (`Plain`
        // fits every one), because the declaration is read once, for the clause's
        // own parameters, and says all there is to know about them. Only what the
        // effect's parameters stand for can bring something new: what performers
        // pass through them is in the arguments of the handler's label. The
        // clause's operand types are read at label arguments of its own, and the
        // handler's label is handed over as one more operand, so that this too
        // reaches the clause as an input, by the same rule as every argument of a
        // call.
        for (c, &op) in h.clauses.iter().zip(&clause_ops) {
            if self.g.over_limit() { break; }
            // Taken before the clause's label arguments are made, so that they
            // count as the clause's own inputs and not as captured nodes.
            let capture_mark = self.g.len();
            let Some(label_args) = self.qualify_label_args(&info.effect_args, param_kinds, c.span)
            else {
                continue;
            };
            let Some(own_tys) = self.clause_op_vars(c.resume_id, c.span) else {
                continue;
            };
            let Some(mut param_qtys) = self.read_op_clause_params(op, &label_args, own_tys, c.span)
            else {
                continue;
            };
            let effect = self.r.op(op).effect;
            let mut params: Vec<SpecParam<'_>> = c.params.iter().map(SpecParam::Pat).collect();
            let mut args = vec![(QTy::Plain, c.span); c.params.len()];
            params.push(SpecParam::Label);
            param_qtys.push(label_value(ELabel { effect, args: label_args }, self.g));
            args.push((label_value(ELabel { effect, args: handler_label_args.clone() }, self.g), c.span));
            let spec = CallableSpec {
                origin: SummaryOrigin::Local(c.resume_id),
                owner: OwnerKind::HandlerClause(self.r.op(op).name.clone()),
                name_span: c.span,
                source: self.source,
                params,
                fields_of: None,
                contracts: &[],
                body: SpecBody::Expr(&c.body),
                param_types: SpecParamTypes::Qtys(param_qtys),
                ret_ty: info.result_ty.clone(),
                row: SpecRow::Of(Rc::clone(&outer_row)),
                ret_written: None,
                row_written: None,
                is_total: false,
                closed: false,
                implicit_seed: None,
                loop_owner: None,
                own_params: Vec::new(),
                next_param_idx: self.next_param_idx,
                clause: Clause::empty(),
                scope_bounds: Vec::new(),
                capture_mark,
                returns: Returns::Enclosing,
                shares_sink: Some(self.must_finish),
            };
            if let Some(cid) = self.analyze_local_callable(&spec, None) {
                let part = parts[&HandlerPart::Clause(op)];
                self.run_handler_callable(cid, &args, part, &r_qty, c.span);
            }
        }

        if !self.g.over_limit() {
            if let Some(fin) = &h.finally {
                let _ = self.in_part(parts[&HandlerPart::Finally], |w| w.walk_expr(&fin.body));
            }
        }
        if let (Some(dc), Some(prev)) = (&mut self.direct_check, saved_check_loop) {
            dc.loop_depth = prev;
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
        let op_own_tys = self.clause_op_vars(resume_id, span)?;
        let decl_args = self.op_clause_decl_args(
            op,
            &info.label_args,
            op_own_tys,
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
            from_two_decls: false,
        };
        let res_param = match declared_op_type(op, OpSlot::Result, &decl_args, &ctx, self.g) {
            Ok(q) => q,
            Err(u) => {
                self.unsupported.push(u);
                return None;
            }
        };
        Some(QTy::fn_ty(vec![res_param], info.ret, info.k, info.outer_row))
    }

    fn walk_resume(&mut self, e: &Expr, args: &[Expr]) -> QTy {
        let Some(&resume_id) = self.r.resume_of.get(&e.id) else {
            self.note_unsupported("unknown_resume", e.span);
            return QTy::Plain;
        };
        let Some(resume_fn) = self.build_resume_fn(resume_id, e.span) else {
            return QTy::Plain;
        };
        let mut arg_qtys: Vec<(QTy, Span)> = Vec::with_capacity(args.len().max(1));
        if args.is_empty() {
            arg_qtys.push((QTy::Plain, e.span));
        } else {
            for a in args {
                if self.g.over_limit() { return QTy::Plain; }
                arg_qtys.push((self.walk_expr(a), a.span));
            }
        }
        self.finish_call(Some(e.id), resume_fn, &arg_qtys, e.span)
    }

    /// `x?`: the value is the `Ok` part of the `Result`. The `Err` part is
    /// thrown, as by a call whose row is the one label `Throw[err]`, so it goes
    /// where the table recorded for the `?` says (`link_row`) and nowhere else.
    fn walk_try(&mut self, e: &Expr, x: &Expr) -> QTy {
        let prev_unsup = self.unsupported.len();
        let operand = self.walk_expr(x);
        if self.g.over_limit() || self.unsupported.len() > prev_unsup {
            return QTy::Plain;
        }
        let parts = match &operand {
            QTy::Con(c)
                if matches!(c.con(), TyCon::Adt(tid) if self.r.std_type("Result") == Some(tid)) =>
            {
                let args = c.args();
                match (&args.nodes[..], &args.tys[..]) {
                    ([QArg::Ty(ok), err @ QArg::Ty(_)], [_, err_ty]) => Some((ok, err, err_ty)),
                    _ => None,
                }
            }
            QTy::Plain
            | QTy::Param(_)
            | QTy::Fn(_)
            | QTy::Tuple(_)
            | QTy::Array(_)
            | QTy::Con(_)
            | QTy::Record(_) => None,
        };
        let Some((ok, err, err_ty)) = parts else {
            if self.unsupported.is_empty() {
                self.note_unsupported("try_non_result", e.span);
            }
            return QTy::Plain;
        };
        let Some(&effect) = self.r.scopes[self.r.std_module].effects.get("Throw") else {
            self.note_unsupported("missing_throw_effect", e.span);
            return QTy::Plain;
        };
        let throw_label = self.r.effect(effect).label.clone();
        if !self.check_direct_effect_label(&throw_label, &[], e.span) {
            return QTy::Plain;
        }
        let thrown = QArgs { nodes: Rc::from([err.clone()]), tys: Rc::from([err_ty.clone()]) };
        let row = ERow::new(vec![ELabel { effect, args: thrown }], None);
        self.link_row(Some(e.id), &row, e.span);
        ok.clone()
    }

    /// Walk a `for` over a non-array, non-prelude-finite-collection type:
    /// seed `SeedKind::ForLoop` onto `self.ambient` (the same place a `while`
    /// seeds `While`), run `Iterable.iter` and `Iterator.next` through
    /// [`Self::call_std_method`], and return the item extracted from `next`'s
    /// result via [`Self::extract_next_item`].
    fn walk_for_loop(
        &mut self,
        e: &Expr,
        iter: &Expr,
        iter_ty: &Ty,
        iter_qty: QTy,
    ) -> Option<QTy> {
        let Some(raw_item_ty) = self.t.for_items.get(&e.id) else {
            self.note_unsupported("missing_for_item", e.span);
            return None;
        };
        // `for_items` is not resolved at the end of inference.
        let item_ty = zonk_ty(self.t, raw_item_ty);
        let Some(iterable_tr) = self.r.trait_named("Iterable") else {
            self.note_unsupported("missing_trait_method", e.span);
            return None;
        };
        // Check enclosing `Iterable` bounds first (matching `meet_goals` order),
        // then the concrete instance (`assoc_type`). When a matching frame names
        // no `Iter`, or no instance gives one, link `Item` against `Iterable`
        // directly and let whoever meets that bound meet the `Iterator` instance
        // at its concrete `Iter`.
        let iter_ty_z = zonk_ty(self.t, iter_ty);
        let has_frame = match has_matching_frame(
            &self.bound_frames,
            iterable_tr,
            &iter_ty_z,
            self.g.budget(),
        ) {
            Ok(b) => b,
            Err(u) => {
                self.unsupported.push(u);
                return None;
            }
        };
        let iterator_ty = if has_frame {
            match frame_assoc_ty(&self.bound_frames, iterable_tr, &iter_ty_z, "Iter", self.g.budget())
            {
                Ok(it) => it,
                Err(u) => {
                    self.unsupported.push(u);
                    return None;
                }
            }
        } else {
            self.t
                .assoc_type(self.r, iterable_tr, "Iter", &iter_ty_z)
                .map(|it| zonk_ty(self.t, &it))
        };

        // Seed `for_loop` on `self.ambient` before calling `next` so
        // `LoopReach` attributes the loop to `for_loop` rather than
        // `Iterator.next`'s 2-hop `trait_method` seed.
        self.g.seed(
            self.ambient,
            SeedInfo { kind: SeedKind::ForLoop, source: self.source, span: e.span },
        );
        if self.g.over_limit() { return None; }

        let prev_unsup = self.unsupported.len();
        let proof_key = Some((e.id, UseAt::Expr));
        let Some(iterator_ty) = iterator_ty else {
            let item_qty = self.qualify(&item_ty, None, e.span);
            if self.unsupported.len() > prev_unsup {
                return None;
            }
            let goal = Goal {
                tr: iterable_tr,
                ty: zonk_ty(self.t, iter_ty),
                at: iter_qty,
                assoc: vec![("Item".to_string(), item_ty, item_qty.clone())],
                written_carries: false,
            };
            self.meet_goals(vec![goal], self.must_finish, proof_key, e.span);
            if self.unsupported.len() > prev_unsup {
                return None;
            }
            return Some(item_qty);
        };
        let iterator_qty = self.call_std_method(
            "Iterable",
            "iter",
            &[iter_ty.clone(), item_ty.clone(), iterator_ty.clone()],
            &[(iter_qty, iter.span)],
            None,
            proof_key,
            e.span,
        );
        if self.unsupported.len() > prev_unsup {
            return None;
        }
        let next_ret = self.call_std_method(
            "Iterator",
            "next",
            &[iterator_ty, item_ty],
            &[(iterator_qty, iter.span)],
            None,
            proof_key,
            e.span,
        );
        if self.unsupported.len() > prev_unsup {
            return None;
        }
        self.extract_next_item(next_ret, e.span)
    }

    /// Extract the `Item` element from the `Option[(Item, it)]` returned by
    /// `Iterator.next`, reporting `for_next_shape` if the return shape differs.
    fn extract_next_item(&mut self, next_ret: QTy, span: Span) -> Option<QTy> {
        if let QTy::Con(c) = &next_ret {
            let args = c.args();
            match args.nodes.first() {
                Some(QArg::Ty(QTy::Tuple(pair))) if pair.items().len() == 2 => {
                    return Some(pair.items()[0].clone());
                }
                // `Plain` arm: reads `args.tys[0]` as a 2-tuple; other shapes report `for_next_shape`.
                Some(QArg::Ty(QTy::Plain))
                    if matches!(args.tys.first(), Some(Ty::Tuple(ts)) if ts.len() == 2) =>
                {
                    return Some(QTy::Plain);
                }
                _ => {}
            }
        }
        if self.unsupported.is_empty() {
            self.note_unsupported("for_next_shape", span);
        }
        None
    }

    /// Walk `for pat in iter { body }`: arrays and the prelude's five finite
    /// collections end without a loop seed and bind `pat` from the collection's
    /// element; every other iterated type is a `for_loop` that runs
    /// `Iterable.iter` and `Iterator.next` via [`Self::walk_for_loop`].
    fn walk_for(&mut self, e: &Expr, pat: &Pat, iter: &Expr, body: &Block) -> QTy {
        let prev_unsup = self.unsupported.len();
        let iter_qty = self.walk_expr(iter);
        if self.g.over_limit() || self.unsupported.len() > prev_unsup {
            return QTy::Plain;
        }
        let Some(iter_ty) = self.expr_ty(iter.id, iter.span) else {
            return QTy::Plain;
        };
        let (elem_qty, finite_collection) = match &iter_ty {
            Ty::Error => {
                self.note_unsupported("error_type", iter.span);
                return QTy::Plain;
            }
            Ty::RowEmpty | Ty::RowExt(..) => {
                self.note_unsupported("row_in_value_position", iter.span);
                return QTy::Plain;
            }
            Ty::Con(TyCon::Array, args) => {
                let item_ty = args.first().map(|a| zonk_ty(self.t, a)).unwrap_or_else(Ty::unit);
                match &iter_qty {
                    QTy::Array(a) => (a.elem().clone(), Some((iter_qty, item_ty))),
                    // `Plain` arm: `iter_ty` is `TyCon::Array` (matched above); other shapes report `for_array_mismatch`.
                    QTy::Plain => (QTy::Plain, Some((QTy::Plain, item_ty))),
                    QTy::Param(_)
                    | QTy::Fn(_)
                    | QTy::Tuple(_)
                    | QTy::Con(_)
                    | QTy::Record(_) => {
                        if self.unsupported.is_empty() {
                            self.note_unsupported("for_array_mismatch", iter.span);
                        }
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
                (item_qty, Some((iter_qty, item_ty)))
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
            | Ty::Record(_) => {
                let Some(elem) = self.walk_for_loop(e, iter, &iter_ty, iter_qty) else {
                    return QTy::Plain;
                };
                (elem, None)
            }
        };
        if let Some((at, item_ty)) = finite_collection {
            let Some(tr) = self.r.trait_named("Iterable") else {
                self.note_unsupported("missing_trait", e.span);
                return QTy::Plain;
            };
            let goal = Goal {
                tr,
                ty: zonk_ty(self.t, &iter_ty),
                at,
                assoc: vec![("Item".to_string(), item_ty, elem_qty.clone())],
                written_carries: false,
            };
            self.meet_goals(vec![goal], self.must_finish, Some((e.id, UseAt::Expr)), e.span);
            if self.unsupported.len() > prev_unsup {
                return QTy::Plain;
            }
        }
        self.bind_pat(pat, &elem_qty);
        if let Some(dc) = &mut self.direct_check {
            dc.loop_depth += 1;
        }
        let _ = self.walk_block(body);
        if let Some(dc) = &mut self.direct_check {
            dc.loop_depth -= 1;
        }
        QTy::Plain
    }
}

/// An effect label as a value: a handle of the effect, without an instance.
///
/// A handler's label is handed to `h`, to each clause, and by `h.op` to `h`. As a
/// value it is fitted like any argument. A handle both gives and takes what the
/// effect's parameters stand for (`con_param_dir`), so the arguments of the two
/// labels are linked in both directions, as where two rows meet.
fn label_value(label: ELabel, g: &mut Graph) -> QTy {
    QTy::con(TyCon::Cap(label.effect), label.args, g)
}

fn is_prelude_dict(r: &Resolved, tid: TypeId) -> bool {
    let ti = r.ty(tid);
    r.modules[ti.module].is_std() && ti.name == "Dict"
}

/// Whether `tid` is one of `std`'s five finite collection types (`Range`,
/// `List`, `Dict`, `SortedDict`, `Set`) whose `for` loops lower to a bounded
/// counter or snapshot-array walk and finish without seeding
/// [`SeedKind::ForLoop`] (alongside `Array` in [`BodyWalker::walk_for`]). Every
/// other iterated type walks through `Iterable.iter` and `Iterator.next` with
/// `SeedKind::ForLoop`.
fn is_prelude_finite_collection(r: &Resolved, tid: TypeId) -> bool {
    let ti = r.ty(tid);
    r.modules[ti.module].is_std()
        && matches!(ti.name.as_str(), "Range" | "List" | "Dict" | "SortedDict" | "Set")
}

/// Select the type of tuple element or record field `name` from `base` by
/// reference, following bound type variables at the head and along record rows.
fn ref_field_ty<'t>(t: &'t Typed, base: &'t Ty, name: &str) -> Option<&'t Ty> {
    match head_ty(t, base) {
        Ty::Tuple(items) => items.get(name.parse::<usize>().ok()?),
        Ty::Record(row) => {
            let mut cur = head_ty(t, row);
            while let Ty::RowExt(label, args, rest) = cur {
                if label.strip_prefix(FIELD_PREFIX) == Some(name) {
                    return args.last();
                }
                cur = head_ty(t, rest);
            }
            None
        }
        _ => None,
    }
}
