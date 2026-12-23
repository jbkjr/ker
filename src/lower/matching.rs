//! Decision-tree compilation of pattern matches (`match`, irrefutable
//! parameter patterns, guards, join points).

use super::*;
use super::expr::{bool_switch, has_control_or_assign};

pub(super) enum ArmBody<'r> {
    Expr(&'r Expr),
    Rest(&'r Block, usize),
    Cont(Box<dyn FnOnce(&mut Lowerer<'r>, &mut FnCx) -> IrExpr + 'r>),
}

enum ArmState<'r> {
    Inline(Option<ArmBody<'r>>),
    Join { func: FnId, captures: Vec<Atom>, params: Vec<NodeId> },
    /// Lowered again at each use (it transfers control or assigns, so it
    /// can't move into a join function).
    Reuse(&'r Expr),
}

#[derive(Clone)]
struct MRow<'r> {
    cols: Vec<Option<&'r Pat>>,
    binds: Vec<(NodeId, LocalId, IrType)>,
    arm: usize,
    guard: Option<&'r Expr>,
}

#[derive(Clone)]
struct Occ {
    local: LocalId,
    ty: Ty,
}

/// The whole of an unboxed tuple scrutinee: `local` stands for it in leaf
/// bindings and is never defined; a leaf that binds it builds the tuple
/// from `comps`.
pub(super) struct VirtTuple {
    local: LocalId,
    ty: IrType,
    comps: Vec<Atom>,
}

enum DTree<'r> {
    Fail,
    Leaf { arm: usize, binds: Vec<(NodeId, LocalId, IrType)> },
    Guard { arm: usize, binds: Vec<(NodeId, LocalId, IrType)>, guard: &'r Expr, else_: Box<DTree<'r>> },
    Project { var: LocalId, ty: IrType, base: LocalId, field: Field, then: Box<DTree<'r>> },
    Switch { scrut: LocalId, ty: IrType, arms: Vec<(SwitchPat, Vec<(LocalId, IrType)>, DTree<'r>)>, default: Option<Box<DTree<'r>>> },
}

impl<'r> Lowerer<'r> {
    /// Bind each pattern to the corresponding parameter, then continue.
    pub(super) fn bind_params_then(&mut self, cx: &mut FnCx, pats: &'r [Pat], locals: &[LocalId], tys: Vec<Ty>, body: ArmBody<'r>) -> IrExpr {
        if pats.is_empty() {
            return self.arm_body(cx, body);
        }
        let p = &pats[0];
        let ty = tys.first().cloned().unwrap_or(Ty::Error);
        let rest_pats = &pats[1..];
        let rest_locals: Vec<LocalId> = locals[1..].to_vec();
        let rest_tys: Vec<Ty> = tys.into_iter().skip(1).collect();
        let k: ArmBody<'r> = ArmBody::Cont(Box::new(move |s: &mut Lowerer<'r>, c: &mut FnCx| s.bind_params_then(c, rest_pats, &rest_locals, rest_tys, body)));
        self.compile_match(cx, locals[0], ty, vec![(p, None, k)])
    }

    fn arm_body(&mut self, cx: &mut FnCx, body: ArmBody<'r>) -> IrExpr {
        let out = match body {
            ArmBody::Expr(e) => self.tail(cx, e),
            ArmBody::Rest(blk, i) => self.block_tail(cx, blk, i),
            ArmBody::Cont(k) => k(self, cx),
        };
        out
    }

    // -----------------------------------------------------------------------
    // Pattern matching

    pub(super) fn compile_match(&mut self, cx: &mut FnCx, scrut: LocalId, sty: Ty, arms: Vec<(&'r Pat, Option<&'r Expr>, ArmBody<'r>)>) -> IrExpr {
        let rows: Vec<MRow<'r>> = arms.iter().enumerate().map(|(i, (p, g, _))| MRow { cols: vec![Some(*p)], binds: vec![], arm: i, guard: *g }).collect();
        let occs = vec![Occ { local: scrut, ty: sty }];
        self.compile_rows(cx, rows, occs, arms, None)
    }

    /// `match (e1, .., ek) { .. }` without building the tuple: the
    /// components (already evaluated, left to right, into `comps`) are the
    /// columns of the pattern matrix; `split` is each arm's pattern split
    /// by [`split_tuple_pat`]. A binder of the whole tuple (`w`,
    /// `(a, b) as w`) gets a tuple built from the components in its own
    /// arm only.
    #[allow(clippy::type_complexity)]
    pub(super) fn compile_match_tuple(&mut self, cx: &mut FnCx, comps: Vec<(LocalId, Ty)>, sty: Ty, split: Vec<(Vec<Option<&'r Pat>>, Vec<NodeId>)>, arms: Vec<(&'r Pat, Option<&'r Expr>, ArmBody<'r>)>) -> IrExpr {
        let whole_ty = self.ir(&sty);
        let whole = VirtTuple { local: cx.fresh_typed(whole_ty.clone()), ty: whole_ty, comps: comps.iter().map(|(l, _)| Atom::Local(*l)).collect() };
        let rows: Vec<MRow<'r>> = split
            .into_iter()
            .zip(&arms)
            .enumerate()
            .map(|(i, ((cols, binders), (_, g, _)))| MRow { cols, binds: binders.into_iter().map(|id| (id, whole.local, whole.ty.clone())).collect(), arm: i, guard: *g })
            .collect();
        let occs = comps.into_iter().map(|(local, ty)| Occ { local, ty }).collect();
        self.compile_rows(cx, rows, occs, arms, Some(whole))
    }

    fn compile_rows(&mut self, cx: &mut FnCx, rows: Vec<MRow<'r>>, occs: Vec<Occ>, arms: Vec<(&'r Pat, Option<&'r Expr>, ArmBody<'r>)>, whole: Option<VirtTuple>) -> IrExpr {
        let tree = self.dtree(cx, rows, occs);
        let mut counts = vec![0usize; arms.len()];
        count_leaves(&tree, &mut counts);
        let mut states: Vec<ArmState<'r>> = Vec::new();
        for (i, (p, _, body)) in arms.into_iter().enumerate() {
            match body {
                ArmBody::Expr(e) if counts[i] > 1 && (has_control_or_assign(e) || small_arm(e, counts[i])) => states.push(ArmState::Reuse(e)),
                ArmBody::Expr(e) if counts[i] > 1 => {
                    let caps = self.captures_of(cx, &|v| crate::totality::visit_expr(e, v));
                    let binders: Vec<NodeId> = p.binders().into_iter().map(|(id, _)| id).collect();
                    let params: Vec<(Option<NodeId>, IrType)> = binders.iter().map(|id| (Some(*id), self.binder_ty(cx, *id))).collect();
                    let ty = self.ety(cx, e);
                    let (f, fc) = self.lift(cx, FnKind::Join, "arm", &caps, params, ty, e.span, |s, c, _, _| s.tail(c, e));
                    states.push(ArmState::Join { func: f, captures: fc, params: binders });
                }
                other => states.push(ArmState::Inline(Some(other))),
            }
        }
        self.emit(cx, tree, &mut states, whole.as_ref(), None)
    }

    /// Bind a leaf's pattern variables. A binder of an unboxed tuple
    /// scrutinee reuses `mat` if an enclosing failed guard already built the
    /// tuple; otherwise it builds the tuple once here (the returned binding
    /// wraps the arm and any guard failure subtree).
    fn bind_leaf(&mut self, cx: &mut FnCx, binds: Vec<(NodeId, LocalId, IrType)>, whole: Option<&VirtTuple>, mut mat: Option<LocalId>) -> (Binds, Option<LocalId>) {
        let mut built: Binds = Vec::new();
        for (id, l, t) in binds {
            let l = match whole {
                Some(w) if w.local == l => match mat {
                    Some(existing) => existing,
                    None => {
                        let nl = cx.fresh_typed(w.ty.clone());
                        built.push((nl, w.ty.clone(), IrRhs::Tuple(w.comps.clone())));
                        mat = Some(nl);
                        nl
                    }
                },
                _ => l,
            };
            cx.env.insert(id, Bind::Local(l, t));
        }
        (built, mat)
    }

    fn emit(&mut self, cx: &mut FnCx, tree: DTree<'r>, states: &mut Vec<ArmState<'r>>, whole: Option<&VirtTuple>, mat: Option<LocalId>) -> IrExpr {
        match tree {
            DTree::Fail => IrExpr::Trap { message: "no match arm matched".into(), source: cx.source, span: Span::DUMMY },
            DTree::Leaf { arm, binds } => {
                let (built, _) = self.bind_leaf(cx, binds, whole, mat);
                let body = self.leaf(cx, arm, states);
                wrap(built, body)
            }
            DTree::Guard { arm, binds, guard, else_ } => {
                let (built, next_mat) = self.bind_leaf(cx, binds, whole, mat);
                let mut b = Vec::new();
                let g = self.atom(cx, guard, &mut b);
                let yes = self.leaf(cx, arm, states);
                let no = self.emit(cx, *else_, states, whole, next_mat);
                wrap(built, wrap(b, bool_switch(g, yes, no)))
            }
            DTree::Project { var, ty, base, field, then } => {
                let rest = self.emit(cx, *then, states, whole, mat);
                IrExpr::Let { var, ty, rhs: IrRhs::FieldGet { base: Atom::Local(base), field }, body: Box::new(rest) }
            }
            DTree::Switch { scrut, ty, arms, default } => {
                let mut out = Vec::new();
                for (pat, bindings, sub) in arms {
                    let body = self.emit(cx, sub, states, whole, mat);
                    out.push(SwitchArm { pat, bindings, body });
                }
                let default = default.map(|d| Box::new(self.emit(cx, *d, states, whole, mat)));
                IrExpr::Switch { scrut: Atom::Local(scrut), ty, arms: out, default }
            }
        }
    }

    fn leaf(&mut self, cx: &mut FnCx, arm: usize, states: &mut [ArmState<'r>]) -> IrExpr {
        match &mut states[arm] {
            ArmState::Inline(body) => match body.take() {
                Some(b) => self.arm_body(cx, b),
                None => IrExpr::Trap { message: "internal: match arm lowered twice".into(), source: cx.source, span: Span::DUMMY },
            },
            ArmState::Reuse(e) => {
                let e = *e;
                self.arm_body(cx, ArmBody::Expr(e))
            }
            ArmState::Join { func, captures, params } => {
                let mut args = captures.clone();
                let ps = params.clone();
                let func = *func;
                let mut b = Vec::new();
                args.extend(self.capture_atoms(cx, &ps, &mut b));
                let ret = self.prog.functions[func.index()].ret.clone();
                let l = cx.fresh_typed(ret.clone());
                wrap(b, IrExpr::Let { var: l, ty: ret, rhs: IrRhs::CallDirect { func, args }, body: Box::new(IrExpr::Atom(Atom::Local(l))) })
            }
        }
    }

    pub(super) fn fields_of(&self, c: CtorId, args: &[Ty]) -> Vec<Ty> {
        match self.t.ctor_schemes[c.index()].ty.instantiate(args) {
            Ty::Fn(f, _, _) => f,
            _ => vec![],
        }
    }

    fn dtree(&mut self, cx: &mut FnCx, mut rows: Vec<MRow<'r>>, occs: Vec<Occ>) -> DTree<'r> {
        if rows.is_empty() {
            return DTree::Fail;
        }
        // Peel variables, wildcards, `as` and unit patterns.
        for row in rows.iter_mut() {
            for (j, col) in row.cols.iter_mut().enumerate() {
                while let Some(p) = *col {
                    match &p.kind {
                        PatKind::Wild | PatKind::Unit => *col = None,
                        PatKind::Var(_) => {
                            row.binds.push((p.id, occs[j].local, self.ir(&occs[j].ty)));
                            *col = None;
                        }
                        PatKind::As(_, inner) => {
                            row.binds.push((p.id, occs[j].local, self.ir(&occs[j].ty)));
                            *col = Some(inner);
                        }
                        _ => break,
                    }
                }
            }
        }
        if rows[0].cols.iter().all(|c| c.is_none()) {
            let row = rows.remove(0);
            return match row.guard {
                None => DTree::Leaf { arm: row.arm, binds: row.binds },
                Some(g) => DTree::Guard { arm: row.arm, binds: row.binds, guard: g, else_: Box::new(self.dtree(cx, rows, occs)) },
            };
        }
        let j = rows[0].cols.iter().position(|c| c.is_some()).unwrap();
        let head = rows[0].cols[j].unwrap();
        let occ = occs[j].clone();
        match &head.kind {
            PatKind::Tuple(items) => {
                let n = items.len();
                let tys = match &occ.ty {
                    Ty::Tuple(ts) if ts.len() == n => ts.clone(),
                    _ => vec![Ty::Error; n],
                };
                let comps: Vec<Occ> = tys.into_iter().map(|t| { let it = self.ir(&t); Occ { local: cx.fresh_typed(it), ty: t } }).collect();
                let new_rows = rows
                    .into_iter()
                    .map(|mut row| {
                        let sub: Vec<Option<&'r Pat>> = match row.cols[j].map(|p| &p.kind) {
                            Some(PatKind::Tuple(ps)) => ps.iter().map(Some).collect(),
                            _ => vec![None; n],
                        };
                        row.cols.splice(j..j + 1, sub);
                        row
                    })
                    .collect();
                let mut new_occs = occs.clone();
                new_occs.splice(j..j + 1, comps.clone());
                let mut tree = self.dtree(cx, new_rows, new_occs);
                for (i, c) in comps.into_iter().enumerate().rev() {
                    tree = DTree::Project { var: c.local, ty: self.ir(&c.ty), base: occ.local, field: Field::Index(i as u32), then: Box::new(tree) };
                }
                tree
            }
            PatKind::Record(..) => {
                let fields: Vec<(String, Ty)> = match &occ.ty {
                    Ty::Record(row) => {
                        let mut fs: Vec<(String, Ty)> = row.row_parts().0.into_iter().map(|(l, a)| (label_display(&l).to_string(), a.into_iter().next().unwrap_or(Ty::Error))).collect();
                        fs.sort_by(|a, b| a.0.cmp(&b.0));
                        fs
                    }
                    _ => vec![],
                };
                let comps: Vec<Occ> = fields.iter().map(|(_, t)| { let it = self.ir(t); Occ { local: cx.fresh_typed(it), ty: t.clone() } }).collect();
                let new_rows = rows
                    .into_iter()
                    .map(|mut row| {
                        let sub: Vec<Option<&'r Pat>> = match row.cols[j].map(|p| &p.kind) {
                            Some(PatKind::Record(fps, _)) => fields
                                .iter()
                                .enumerate()
                                .map(|(fi, (name, _))| match fps.iter().find(|(n, _, _)| n == name) {
                                    Some((_, Some(sp), _)) => Some(sp),
                                    Some((_, None, id)) => {
                                        row.binds.push((*id, comps[fi].local, self.ir(&comps[fi].ty)));
                                        None
                                    }
                                    None => None,
                                })
                                .collect(),
                            _ => vec![None; fields.len()],
                        };
                        row.cols.splice(j..j + 1, sub);
                        row
                    })
                    .collect();
                let mut new_occs = occs.clone();
                new_occs.splice(j..j + 1, comps.clone());
                let mut tree = self.dtree(cx, new_rows, new_occs);
                for (c, (name, _)) in comps.into_iter().zip(fields).rev() {
                    tree = DTree::Project { var: c.local, ty: self.ir(&c.ty), base: occ.local, field: Field::Label(name), then: Box::new(tree) };
                }
                tree
            }
            PatKind::Ctor(..) | PatKind::Struct(..) => {
                let (tid, targs) = match &occ.ty {
                    Ty::Con(TyCon::Adt(t), a) => (*t, a.clone()),
                    _ => return DTree::Fail,
                };
                let all = self.r.ty(tid).ctors.clone();
                let present: Vec<CtorId> = all.iter().copied().filter(|c| rows.iter().any(|row| matches!(row.cols[j], Some(p) if self.r.pat_ctor.get(&p.id) == Some(c)))).collect();
                let mut arms = Vec::new();
                for c in &present {
                    let ftys = self.fields_of(*c, &targs);
                    let n = ftys.len();
                    let focc: Vec<Occ> = ftys.into_iter().map(|t| { let it = self.ir(&t); Occ { local: cx.fresh_typed(it), ty: t } }).collect();
                    let sub_rows: Vec<MRow<'r>> = rows
                        .iter()
                        .filter_map(|row| {
                            let mut r2 = row.clone();
                            let sub: Vec<Option<&'r Pat>> = match row.cols[j] {
                                Some(p) => match (&p.kind, self.r.pat_ctor.get(&p.id)) {
                                    (PatKind::Ctor(_, args), Some(pc)) if pc == c => args.iter().map(Some).collect(),
                                    // Named fields by position; a punned field
                                    // binds the field's occurrence directly.
                                    (PatKind::Struct(_, fps, _), Some(pc)) if pc == c => {
                                        let names = self.r.ctor(*c).field_names.clone().unwrap_or_default();
                                        (0..n)
                                            .map(|fi| match names.get(fi).and_then(|nm| fps.iter().find(|(f, _, _)| f == nm)) {
                                                Some((_, Some(sp), _)) => Some(sp),
                                                Some((_, None, id)) => {
                                                    r2.binds.push((*id, focc[fi].local, self.ir(&focc[fi].ty)));
                                                    None
                                                }
                                                None => None,
                                            })
                                            .collect()
                                    }
                                    _ => return None,
                                },
                                None => vec![None; n],
                            };
                            r2.cols.splice(j..j + 1, sub);
                            Some(r2)
                        })
                        .collect();
                    let mut sub_occs = occs.clone();
                    sub_occs.splice(j..j + 1, focc.clone());
                    let tree = self.dtree(cx, sub_rows, sub_occs);
                    let ci = self.r.ctor(*c);
                    let bindings = focc.iter().map(|o| (o.local, self.ir(&o.ty))).collect();
                    arms.push((SwitchPat::Ctor { ty: self.type_map[&tid], tag: ci.tag as u32 }, bindings, tree));
                }
                let default = if present.len() < all.len() { Some(Box::new(self.default_tree(cx, &rows, &occs, j))) } else { None };
                DTree::Switch { scrut: occ.local, ty: self.ir(&occ.ty), arms, default }
            }
            PatKind::Bool(_) | PatKind::Int(_) | PatKind::Float(_) | PatKind::Str(_) => {
                let mut lits: Vec<SwitchPat> = Vec::new();
                for row in &rows {
                    if let Some(p) = row.cols[j] {
                        if let Some(sp) = lit_pat(p) {
                            if !lits.contains(&sp) {
                                lits.push(sp);
                            }
                        }
                    }
                }
                let mut arms = Vec::new();
                for lit in &lits {
                    let sub_rows: Vec<MRow<'r>> = rows
                        .iter()
                        .filter_map(|row| {
                            match row.cols[j] {
                                Some(p) if lit_pat(p).as_ref() != Some(lit) => return None,
                                _ => {}
                            }
                            let mut r2 = row.clone();
                            r2.cols.remove(j);
                            Some(r2)
                        })
                        .collect();
                    let mut sub_occs = occs.clone();
                    sub_occs.remove(j);
                    let tree = self.dtree(cx, sub_rows, sub_occs);
                    arms.push((lit.clone(), vec![], tree));
                }
                let bool_complete = lits.contains(&SwitchPat::Bool(true)) && lits.contains(&SwitchPat::Bool(false));
                let default = if bool_complete { None } else { Some(Box::new(self.default_tree(cx, &rows, &occs, j))) };
                DTree::Switch { scrut: occ.local, ty: self.ir(&occ.ty), arms, default }
            }
            _ => DTree::Fail,
        }
    }

    fn default_tree(&mut self, cx: &mut FnCx, rows: &[MRow<'r>], occs: &[Occ], j: usize) -> DTree<'r> {
        let def_rows: Vec<MRow<'r>> = rows
            .iter()
            .filter(|row| row.cols[j].is_none())
            .map(|row| {
                let mut r2 = row.clone();
                r2.cols.remove(j);
                r2
            })
            .collect();
        let mut def_occs = occs.to_vec();
        def_occs.remove(j);
        self.dtree(cx, def_rows, def_occs)
    }

    /// Destructure the parameters written as patterns (`fn((a, b)) { .. }`),
    /// then continue with `k`.
    #[allow(clippy::type_complexity)]
    pub(super) fn with_param_pats(&mut self, cx: &mut FnCx, ps: &'r [Param], k: Box<dyn FnOnce(&mut Lowerer<'r>, &mut FnCx) -> IrExpr + 'r>) -> IrExpr {
        let Some(j) = ps.iter().position(|p| p.pat.is_some()) else { return k(self, cx) };
        let p = &ps[j];
        let Some(Bind::Local(l, _)) = cx.env.get(&p.id).cloned() else { return k(self, cx) };
        let ty = self.t.binder_types.get(&p.id).map(|t| self.conc(cx, t)).unwrap_or(Ty::Error);
        let rest = &ps[j + 1..];
        let pat = p.pat.as_ref().unwrap();
        self.compile_match(cx, l, ty, vec![(pat, None, ArmBody::Cont(Box::new(move |s: &mut Lowerer<'r>, c: &mut FnCx| s.with_param_pats(c, rest, k))))])
    }
}

/// The columns of a tuple-literal scrutinee's arm pattern (`k` of them)
/// and the binders of the whole tuple: `(p1, .., pk)`, `_`, `x`, or any of
/// these under `as`. `None` for anything else.
pub(super) fn split_tuple_pat(p: &Pat, k: usize) -> Option<(Vec<Option<&Pat>>, Vec<NodeId>)> {
    let mut whole = Vec::new();
    let mut p = p;
    loop {
        match &p.kind {
            PatKind::Wild => return Some((vec![None; k], whole)),
            PatKind::Var(_) => {
                whole.push(p.id);
                return Some((vec![None; k], whole));
            }
            PatKind::As(_, inner) => {
                whole.push(p.id);
                p = inner;
            }
            PatKind::Tuple(ps) if ps.len() == k => return Some((ps.iter().map(Some).collect(), whole)),
            _ => return None,
        }
    }
}

/// Body size (expression nodes) up to which an arm reached from several
/// leaves of the decision tree is lowered at each of them instead of
/// lifted into a join function, and the most copies of it.
const SMALL_ARM_NODES: usize = 24;
const SMALL_ARM_COPIES: usize = 16;

/// A small arm that only computes a value from its binders (calls,
/// constructors, operators): copying it into each leaf keeps the cells its
/// pattern took apart in the same function as the cells it builds, so
/// Perceus can reuse them (Okasaki's `balance`).
fn small_arm(e: &Expr, copies: usize) -> bool {
    if copies > SMALL_ARM_COPIES {
        return false;
    }
    let mut nodes = 0usize;
    let mut simple = true;
    crate::totality::visit_expr(e, &mut |x: &Expr| {
        nodes += 1;
        // A continuation (`resume` as a value) stays in one place.
        simple &= !matches!(&x.kind, ExprKind::Var(p) if p.name == "resume");
        simple &= matches!(
            x.kind,
            ExprKind::Var(_)
                | ExprKind::Ctor(_)
                | ExprKind::Int(_)
                | ExprKind::Float(_)
                | ExprKind::Bool(_)
                | ExprKind::Str(_)
                | ExprKind::Unit
                | ExprKind::Call(..)
                | ExprKind::Tuple(_)
                | ExprKind::Unary(..)
                | ExprKind::Binary(..)
                | ExprKind::Field(..)
                | ExprKind::Ascribe(..)
        );
    });
    simple && nodes <= SMALL_ARM_NODES
}

fn lit_pat(p: &Pat) -> Option<SwitchPat> {
    match &p.kind {
        PatKind::Bool(b) => Some(SwitchPat::Bool(*b)),
        PatKind::Int(n) => Some(SwitchPat::Int(*n)),
        PatKind::Float(f) => Some(SwitchPat::Float(*f)),
        PatKind::Str(s) => Some(SwitchPat::Str(s.clone())),
        _ => None,
    }
}

fn count_leaves(t: &DTree, counts: &mut [usize]) {
    match t {
        DTree::Fail => {}
        DTree::Leaf { arm, .. } => counts[*arm] += 1,
        DTree::Guard { arm, else_, .. } => {
            counts[*arm] += 1;
            count_leaves(else_, counts);
        }
        DTree::Project { then, .. } => count_leaves(then, counts),
        DTree::Switch { arms, default, .. } => {
            for (_, _, s) in arms {
                count_leaves(s, counts);
            }
            if let Some(d) = default {
                count_leaves(d, counts);
            }
        }
    }
}
