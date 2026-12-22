//! v0.8 compile-time automatic differentiation.
//!
//! `ad::grad(f)`, `ad::value_and_grad(f)`, `ad::jvp(f, x, t)` and
//! `ad::vjp(f, x, ct)` are resolved after lowering, before any back end
//! runs: the evaluator traces `f` (a named function or a lambda, its
//! captured tensors becoming extra inputs) into a [`DiffGraph`], the graph
//! is differentiated, and the result is emitted as an ordinary Core IR
//! function of `std::tensor` primitives. The evaluator and the native back
//! end therefore run the very same derivative code, and `grad(grad(f))`
//! differentiates the emitted derivative again.

use std::collections::HashSet;

use crate::core_ir::{Atom, BuiltinOp, EffectIdx, Field, FnId, FnKind, Function, IrExpr, IrRhs, IrType, LocalId, Program, TensorOp};
use crate::diag::Diagnostic;
use crate::eval::trace::{trace_call, ArgTree};
use crate::span::SourceId;
use crate::tensor::ad::{jvp_graph, value_and_grad_graph, vjp_graph};
use crate::tensor::{DType, DiffGraph, DiffOp};

/// One `ad::*` call left in the program.
struct Site {
    func: usize,
    var: LocalId,
    op: BuiltinOp,
    args: Vec<Atom>,
}

/// The function a site differentiates.
struct Target {
    func: FnId,
    captures: Vec<Atom>,
}

/// v1.1: where an `F16` / `BF16` scalar sits inside a lowered function's
/// capture, parameter or result type. Core IR carries both at their
/// run-time carrier `F32`; the AD pass and kernel export read this so a
/// half-precision scalar is traced at its own dtype (a `BF16` learning
/// rate is a `tensor<bf16>`, never an `f32` that then fails to multiply a
/// `bf16` tensor).
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) enum Half {
    #[default]
    No,
    Scalar(DType),
    Tuple(Vec<Half>),
}

impl Half {
    /// A tuple of `parts`, or `No` when none of them is half precision.
    pub(crate) fn tuple(parts: Vec<Half>) -> Half {
        if parts.iter().all(|h| *h == Half::No) {
            Half::No
        } else {
            Half::Tuple(parts)
        }
    }

    fn part(&self, i: usize) -> &Half {
        match self {
            Half::Tuple(ps) => ps.get(i).unwrap_or(&Half::No),
            _ => &Half::No,
        }
    }
}

/// The half-precision positions of one lowered function.
#[derive(Clone, Debug, Default)]
pub(crate) struct FnHalf {
    pub caps: Vec<Half>,
    pub params: Vec<Half>,
    pub ret: Half,
}

impl FnHalf {
    pub(crate) fn is_empty(&self) -> bool {
        self.caps.iter().chain(self.params.iter()).all(|h| *h == Half::No) && self.ret == Half::No
    }

    pub(crate) fn param(&self, i: usize) -> &Half {
        self.params.get(i).unwrap_or(&Half::No)
    }

    fn cap(&self, i: usize) -> &Half {
        self.caps.get(i).unwrap_or(&Half::No)
    }
}

/// Every function with a half-precision scalar in its signature.
pub(crate) type HalfTable = std::collections::HashMap<FnId, FnHalf>;

/// Resolve every `ad::*` call, or report each one that cannot be (but not
/// those that differentiate code with such a call in it, which wait on it).
/// `unbounded_multi` lists the `multi` operations (effect, op) whose result
/// ranges over an unbounded type; `exact_roots` are the functions `@exact`
/// instances answer for, their own parameter defaults included
/// (`tensor_attrs::roots`).
pub(super) fn resolve_ad(prog: &mut Program, unbounded_multi: &HashSet<(u32, u32)>, spans: &std::collections::HashMap<(String, u32), crate::span::Span>, exact_roots: &[FnId], halves: &mut HalfTable) -> Vec<Diagnostic> {
    let mut diags: Vec<Diagnostic> = Vec::new();
    let mut counter = 0usize;
    // The calls that cannot be resolved: the function each is in, its local.
    let mut failed: HashSet<(usize, LocalId)> = HashSet::new();
    loop {
        let mut sites = collect_sites(prog);
        let site_funcs: HashSet<usize> = sites.iter().map(|s| s.func).collect();
        sites.retain(|s| !failed.contains(&(s.func, s.var)));
        if sites.is_empty() {
            break;
        }
        // The functions an `@exact` instance runs.
        let exact_reach: HashSet<FnId> = prog.runs(exact_roots).functions().iter().copied().collect();
        let mut progressed = false;
        // The first call that waits on others, none of them a failed one.
        let mut stuck: Option<&Site> = None;
        for s in &sites {
            let fault = match resolve_target(&prog.functions[s.func], &s.args[0]) {
                None => Some((
                    "E_AD_UNSUPPORTED".to_string(),
                    format!("`ad::{}` needs the function it differentiates at compile time: pass a named function or a lambda, not a function-typed parameter or a value chosen at run time.", ad_name(s.op)),
                )),
                Some(target) => {
                    let reach = prog.runs(&[target.func]);
                    if reach.functions().iter().any(|f| site_funcs.contains(&f.index())) {
                        if stuck.is_none() && !reach.functions().iter().any(|f| failed.iter().any(|(g, _)| *g == f.index())) {
                            stuck = Some(s);
                        }
                        continue;
                    }
                    if let Some((e, o)) = reach.functions().iter().find_map(|f| unbounded_perform(&prog.functions[f.index()].body, unbounded_multi)) {
                        let op = &prog.effects[e.0 as usize].ops[o as usize].name;
                        Some((
                            "E_AD_UNBOUNDED_MULTI".to_string(),
                            format!("`ad::{}` differentiates a computation that performs `multi` operation `{}` over an unbounded type; exact differentiation enumerates every branch, so its result must range over a finite index set (`Bool`, `Fin[K]` or a `derive(Ix)` enum).", ad_name(s.op), op),
                        ))
                    } else {
                        counter += 1;
                        let exact = exact_reach.contains(&FnId(s.func as u32));
                        differentiate(prog, s, &target, counter, exact, halves).err().map(|(code, msg)| (code, format!("`ad::{}`: {}", ad_name(s.op), msg)))
                    }
                }
            };
            progressed = true;
            if let Some((code, msg)) = fault {
                failed.insert((s.func, s.var));
                let f = &prog.functions[s.func];
                let span = spans.get(&(f.name.clone(), s.var.0)).copied().unwrap_or(f.span);
                let d = Diagnostic::error(&code, SourceId(f.source), span, msg);
                // Two instances of a generic function report one error.
                if !diags.iter().any(|x| x.code == d.code && x.source == d.source && x.span == d.span && x.message == d.message) {
                    diags.push(d);
                }
            }
            break;
        }
        if !progressed {
            if let Some(s) = stuck {
                let f = &prog.functions[s.func];
                diags.push(Diagnostic::error(
                    "E_AD_UNSUPPORTED",
                    SourceId(f.source),
                    f.span,
                    format!("`ad::{}` differentiates a function that (directly or through its callees) differentiates itself; differentiation must be resolvable at compile time.", ad_name(s.op)),
                ));
            }
            break;
        }
    }
    crate::diag::sort_diagnostics(&mut diags);
    diags
}

fn ad_name(op: BuiltinOp) -> &'static str {
    match op {
        BuiltinOp::AdGrad => "grad",
        BuiltinOp::AdValueAndGrad => "value_and_grad",
        BuiltinOp::AdJvp => "jvp",
        _ => "vjp",
    }
}

fn is_ad(op: BuiltinOp) -> bool {
    matches!(op, BuiltinOp::AdGrad | BuiltinOp::AdValueAndGrad | BuiltinOp::AdJvp | BuiltinOp::AdVjp)
}

// ---- walking ---------------------------------------------------------------

pub(super) fn walk_expr<'a>(e: &'a IrExpr, f: &mut dyn FnMut(&'a IrExpr)) {
    f(e);
    match e {
        IrExpr::Let { rhs, body, .. } => {
            walk_rhs(rhs, f);
            walk_expr(body, f);
        }
        IrExpr::Switch { arms, default, .. } => {
            for a in arms {
                walk_expr(&a.body, f);
            }
            if let Some(d) = default {
                walk_expr(d, f);
            }
        }
        _ => {}
    }
}

fn walk_rhs<'a>(r: &'a IrRhs, f: &mut dyn FnMut(&'a IrExpr)) {
    match r {
        IrRhs::Expr(e) | IrRhs::Loop { body: e, .. } => walk_expr(e, f),
        IrRhs::Mask { body, .. } | IrRhs::Reindex { body, .. } => walk_rhs(body, f),
        _ => {}
    }
}

fn walk_expr_mut(e: &mut IrExpr, f: &mut dyn FnMut(&mut IrExpr)) {
    f(e);
    match e {
        IrExpr::Let { rhs, body, .. } => {
            walk_rhs_mut(rhs, f);
            walk_expr_mut(body, f);
        }
        IrExpr::Switch { arms, default, .. } => {
            for a in arms {
                walk_expr_mut(&mut a.body, f);
            }
            if let Some(d) = default {
                walk_expr_mut(d, f);
            }
        }
        _ => {}
    }
}

fn walk_rhs_mut(r: &mut IrRhs, f: &mut dyn FnMut(&mut IrExpr)) {
    match r {
        IrRhs::Expr(e) | IrRhs::Loop { body: e, .. } => walk_expr_mut(e, f),
        IrRhs::Mask { body, .. } | IrRhs::Reindex { body, .. } => walk_rhs_mut(body, f),
        _ => {}
    }
}

fn collect_sites(prog: &Program) -> Vec<Site> {
    let mut out = Vec::new();
    for (i, f) in prog.functions.iter().enumerate() {
        walk_expr(&f.body, &mut |e| {
            if let IrExpr::Let { var, rhs: IrRhs::Builtin { op, args, .. }, .. } = e {
                if is_ad(*op) {
                    out.push(Site { func: i, var: *var, op: *op, args: args.clone() });
                }
            }
        });
    }
    out
}

/// The closure bound to `a` in `f` (following local copies).
fn resolve_target(f: &Function, a: &Atom) -> Option<Target> {
    let mut cur = match a {
        Atom::Local(l) => *l,
        _ => return None,
    };
    for _ in 0..64 {
        let mut found: Option<IrRhs> = None;
        walk_expr(&f.body, &mut |e| {
            if let IrExpr::Let { var, rhs, .. } = e {
                if *var == cur && found.is_none() {
                    found = Some(rhs.clone());
                }
            }
        });
        match found? {
            IrRhs::MakeClosure { func, captures } => return Some(Target { func, captures }),
            IrRhs::Atom(Atom::Local(l)) => cur = l,
            _ => return None,
        }
    }
    None
}

fn unbounded_perform(body: &IrExpr, unbounded: &HashSet<(u32, u32)>) -> Option<(EffectIdx, u32)> {
    let mut hit = None;
    walk_expr(body, &mut |e| {
        if let IrExpr::Let { rhs: IrRhs::Perform { effect, op, .. }, .. } = e {
            if hit.is_none() && unbounded.contains(&(effect.0, *op)) {
                hit = Some((*effect, *op));
            }
        }
    });
    hit
}

// ---- argument shapes -------------------------------------------------------

/// The graph leaves of a value of type `t`; `h` names the `F32`-carried
/// scalars that are really `F16` / `BF16` (v1.1: kept at their own dtype).
/// A differentiated function's leaves are floats; see [`kernel_tree_h`].
pub(super) fn arg_tree_h(t: &IrType, h: &Half) -> Result<ArgTree, String> {
    tree_h(t, h, false)
}

/// [`arg_tree_h`] for a device or exported kernel's own signature (v1.1-rc2,
/// Fable H6): `Int` and `Bool` scalars are rank-0 `I64` / `Bool` tensors
/// too (data, never differentiated: `ad::grad` still rejects them).
pub(super) fn kernel_tree_h(t: &IrType, h: &Half) -> Result<ArgTree, String> {
    tree_h(t, h, true)
}

fn tree_h(t: &IrType, h: &Half, kernel: bool) -> Result<ArgTree, String> {
    Ok(match t {
        IrType::Int if kernel => ArgTree::Leaf { dtype: DType::I64, shape: vec![], scalar: true },
        IrType::Bool if kernel => ArgTree::Leaf { dtype: DType::Bool, shape: vec![], scalar: true },
        IrType::Tensor(dt, dims) => {
            if dims.iter().any(|d| *d < 0) {
                return Err("a differentiated function's tensors need static shapes (a runtime index set from `with x <- tensor::sized(..)` has no compile-time size)".into());
            }
            ArgTree::Leaf { dtype: *dt, shape: dims.iter().map(|d| *d as usize).collect(), scalar: false }
        }
        IrType::Float => ArgTree::Leaf { dtype: DType::F64, shape: vec![], scalar: true },
        IrType::F32 => {
            let dtype = match h {
                Half::Scalar(d @ (DType::F16 | DType::BF16)) => *d,
                _ => DType::F32,
            };
            ArgTree::Leaf { dtype, shape: vec![], scalar: true }
        }
        IrType::Tuple(ts) => ArgTree::Tuple(ts.iter().enumerate().map(|(i, x)| tree_h(x, h.part(i), kernel)).collect::<Result<_, _>>()?),
        other if kernel => return Err(format!("a kernel may take and return only tensors, `Float` / `F32` / `F16` / `BF16` / `Int` / `Bool` scalars and tuples of them (found `{}`)", other)),
        other => return Err(format!("a differentiated function may take and capture only tensors, `Float` / `F32` / `F16` / `BF16` scalars and tuples of them (found `{}`)", other)),
    })
}

/// The half-precision positions of an [`ArgTree`] (the inverse of
/// [`arg_tree_h`] for the emitted derivative's own signature).
fn tree_half(t: &ArgTree) -> Half {
    match t {
        ArgTree::Leaf { dtype: d @ (DType::F16 | DType::BF16), scalar: true, .. } => Half::Scalar(*d),
        ArgTree::Leaf { .. } => Half::No,
        ArgTree::Tuple(ts) => Half::tuple(ts.iter().map(tree_half).collect()),
    }
}

fn leaf_count(t: &ArgTree) -> usize {
    let mut v = Vec::new();
    t.leaves(&mut v);
    v.len()
}

// ---- differentiation and emission -------------------------------------------

/// rc2 (Fable H1): a derivative an `@exact` function runs may not contain a
/// fast contraction (the backward pass of `softmax`, `layernorm` or a
/// broadcast sums in a backend-chosen order).
fn exact_ok(d: DiffGraph, exact: bool) -> Result<DiffGraph, (String, String)> {
    if exact {
        if let Err(crate::tensor::ad::ExactError::FastContraction { op, .. }) = crate::tensor::ad::validate_exact(&d) {
            return Err(("E_EXACT_FAST_OP".into(), format!("the derivative runs `{}`, a fast contraction that may reassociate its additions, inside an `@exact` function (write the derivative by hand with strict `sum(for ...)`, or remove `@exact`)", op)));
        }
    }
    Ok(d)
}

fn differentiate(prog: &mut Program, s: &Site, target: &Target, counter: usize, exact: bool, halves: &mut HalfTable) -> Result<(), (String, String)> {
    let unsupported = |m: String| ("E_AD_UNSUPPORTED".to_string(), m);
    let tf = &prog.functions[target.func.0 as usize];
    if tf.params.len() != 1 {
        return Err(unsupported(format!("`{}` must take exactly one parameter (pass several tensors as a tuple)", tf.name)));
    }
    let th = halves.get(&target.func).cloned().unwrap_or_default();
    let cap_trees: Vec<ArgTree> = tf.captures.iter().enumerate().map(|(i, (_, t))| arg_tree_h(t, th.cap(i))).collect::<Result<_, _>>().map_err(unsupported)?;
    let p_ty = tf.params[0].1.clone();
    let q_ty = tf.ret.clone();
    let p_tree = arg_tree_h(&p_ty, th.param(0)).map_err(unsupported)?;
    let q_tree = arg_tree_h(&q_ty, &th.ret).map_err(unsupported)?;
    let base = tf.name.clone();
    let (src, span) = (tf.source, tf.span);
    let cap_tys: Vec<IrType> = tf.captures.iter().map(|(_, t)| t.clone()).collect();
    let mut args: Vec<ArgTree> = cap_trees.clone();
    args.push(p_tree.clone());
    let g = trace_call(prog, target.func, &base, &args, &q_tree)?;
    let ae = |e: crate::tensor::AdError| (e.code().to_string(), e.to_string());
    let n_cap: usize = cap_trees.iter().map(leaf_count).sum();
    let n_p = leaf_count(&p_tree);
    let n_q = leaf_count(&q_tree);
    let name = format!("{}#{}{}", base, ad_name(s.op), counter);

    // The derivative graph and how the emitted function feeds its inputs:
    // each graph input is a leaf of a capture/parameter, or zeros.
    let mut em = Emitter::new(cap_tys.len() as u32);
    // Parameters are numbered right after the captures, before any `Let`.
    let two = matches!(s.op, BuiltinOp::AdJvp | BuiltinOp::AdVjp);
    let p0 = em.param();
    let p1 = if two { Some(em.param()) } else { None };
    let caps: Vec<Atom> = (0..cap_tys.len() as u32).map(|i| Atom::Local(LocalId(i))).collect();
    let mut cap_leaves = Vec::new();
    for (a, t) in caps.iter().zip(&cap_trees) {
        em.leaf_atoms(a.clone(), t, &mut cap_leaves);
    }
    let (params, ret_ty, body) = match s.op {
        BuiltinOp::AdGrad | BuiltinOp::AdValueAndGrad => {
            if !matches!(&q_tree, ArgTree::Leaf { shape, .. } if shape.is_empty()) || !matches!(q_ty, IrType::Float | IrType::F32 | IrType::Tensor(..)) {
                return Err(("E_AD_NOT_SCALAR".into(), "the differentiated function must return a floating scalar (`Float`, `F32`, `F16` or `BF16`)".into()));
            }
            let d = exact_ok(value_and_grad_graph(&g).map_err(ae)?, exact)?;
            let x = p0.clone();
            let mut ins = cap_leaves.clone();
            em.leaf_atoms(x, &p_tree, &mut ins);
            let outs = em.graph(&d, &ins)?;
            let grads: Vec<Atom> = outs[1 + n_cap..1 + n_cap + n_p].to_vec();
            let g_atom = em.assemble(&p_tree, &p_ty, &mut grads.into_iter());
            if s.op == BuiltinOp::AdGrad {
                (vec![p_ty.clone()], p_ty.clone(), g_atom)
            } else {
                let loss = em.assemble(&q_tree, &q_ty, &mut vec![outs[0].clone()].into_iter());
                let rt = IrType::Tuple(vec![q_ty.clone(), p_ty.clone()]);
                let t = em.bind(rt.clone(), IrRhs::Tuple(vec![loss, g_atom]));
                (vec![p_ty.clone()], rt, t)
            }
        }
        BuiltinOp::AdJvp => {
            let d = exact_ok(jvp_graph(&g).map_err(ae)?, exact)?;
            let x = p0.clone();
            let t = p1.clone().expect("tangent parameter");
            let mut ins = cap_leaves.clone();
            em.leaf_atoms(x, &p_tree, &mut ins);
            // Captures are constants of `f`: zero tangents.
            for k in 0..n_cap {
                let n = g.inputs()[k];
                let z = em.zeros(g.dtype(n), &g.shape(n).to_vec());
                ins.push(z);
            }
            em.leaf_atoms(t, &p_tree, &mut ins);
            let outs = em.graph(&d, &ins)?;
            let y = em.assemble(&q_tree, &q_ty, &mut outs[..n_q].to_vec().into_iter());
            let dy = em.assemble(&q_tree, &q_ty, &mut outs[n_q..2 * n_q].to_vec().into_iter());
            let rt = IrType::Tuple(vec![q_ty.clone(), q_ty.clone()]);
            let r = em.bind(rt.clone(), IrRhs::Tuple(vec![y, dy]));
            (vec![p_ty.clone(), p_ty.clone()], rt, r)
        }
        _ => {
            let d = exact_ok(vjp_graph(&g).map_err(ae)?, exact)?;
            let x = p0.clone();
            let ct = p1.clone().expect("cotangent parameter");
            let mut ins = cap_leaves.clone();
            em.leaf_atoms(x, &p_tree, &mut ins);
            em.leaf_atoms(ct, &q_tree, &mut ins);
            let outs = em.graph(&d, &ins)?;
            let y = em.assemble(&q_tree, &q_ty, &mut outs[..n_q].to_vec().into_iter());
            let dx = em.assemble(&p_tree, &p_ty, &mut outs[n_q + n_cap..n_q + n_cap + n_p].to_vec().into_iter());
            let rt = IrType::Tuple(vec![q_ty.clone(), p_ty.clone()]);
            let r = em.bind(rt.clone(), IrRhs::Tuple(vec![y, dx]));
            (vec![p_ty.clone(), q_ty.clone()], rt, r)
        }
    };
    let id = FnId(prog.functions.len() as u32);
    let mut fun = Function {
        id,
        name,
        origin: None,
        kind: FnKind::Lambda,
        captures: cap_tys.iter().enumerate().map(|(i, t)| (LocalId(i as u32), t.clone())).collect(),
        params: params.iter().enumerate().map(|(i, t)| (LocalId(cap_tys.len() as u32 + i as u32), t.clone())).collect(),
        ret: ret_ty,
        body: em.finish(body),
        num_locals: 0,
        source: src,
        span,
        fbip: None,
        tco: false,
    };
    fun.num_locals = count_locals(&fun);
    prog.functions.push(fun);
    // v1.1: the derivative's own half-precision positions (so `grad(grad(f))`
    // and a kernel that runs it trace its `F16` / `BF16` scalars at their
    // dtype too).
    let (ph, qh) = (tree_half(&p_tree), tree_half(&q_tree));
    let (params_h, ret_h) = match s.op {
        BuiltinOp::AdGrad => (vec![ph.clone()], ph.clone()),
        BuiltinOp::AdValueAndGrad => (vec![ph.clone()], Half::tuple(vec![qh.clone(), ph.clone()])),
        BuiltinOp::AdJvp => (vec![ph.clone(), ph.clone()], Half::tuple(vec![qh.clone(), qh.clone()])),
        _ => (vec![ph.clone(), qh.clone()], Half::tuple(vec![qh.clone(), ph.clone()])),
    };
    let fh = FnHalf { caps: cap_trees.iter().map(tree_half).collect(), params: params_h, ret: ret_h };
    if !fh.is_empty() {
        halves.insert(id, fh);
    }

    // Replace the call site.
    let new_rhs = match s.op {
        BuiltinOp::AdGrad | BuiltinOp::AdValueAndGrad => IrRhs::MakeClosure { func: id, captures: target.captures.clone() },
        _ => {
            let mut a = target.captures.clone();
            a.extend(s.args[1..].iter().cloned());
            IrRhs::CallDirect { func: id, args: a }
        }
    };
    let var = s.var;
    let mut new_rhs = Some(new_rhs);
    walk_expr_mut(&mut prog.functions[s.func].body, &mut |e| {
        if let IrExpr::Let { var: v, rhs, .. } = e {
            if *v == var {
                if let Some(r) = new_rhs.take() {
                    *rhs = r;
                }
            }
        }
    });
    Ok(())
}

fn count_locals(f: &Function) -> u32 {
    let mut m = f.captures.len() as u32 + f.params.len() as u32;
    walk_expr(&f.body, &mut |e| {
        if let IrExpr::Let { var, .. } = e {
            m = m.max(var.0 + 1);
        }
    });
    m
}

/// Builds the straight-line body of an emitted derivative.
struct Emitter {
    next: u32,
    binds: Vec<(LocalId, IrType, IrRhs)>,
}

fn tensor_ty(dt: DType, shape: &[usize]) -> IrType {
    IrType::Tensor(dt, shape.iter().map(|d| *d as i64).collect())
}

impl Emitter {
    fn new(captures: u32) -> Self {
        Emitter { next: captures, binds: Vec::new() }
    }

    /// The next parameter (parameters are numbered right after captures,
    /// before any `Let`).
    fn param(&mut self) -> Atom {
        let l = LocalId(self.next);
        self.next += 1;
        Atom::Local(l)
    }

    fn bind(&mut self, t: IrType, rhs: IrRhs) -> Atom {
        let l = LocalId(self.next);
        self.next += 1;
        self.binds.push((l, t, rhs));
        Atom::Local(l)
    }

    fn op(&mut self, t: IrType, op: TensorOp, args: Vec<Atom>) -> Atom {
        self.bind(t, IrRhs::Builtin { op: BuiltinOp::Tensor(op), args, arg_types: vec![] })
    }

    fn ints(&mut self, xs: &[usize]) -> Atom {
        self.bind(IrType::Array(Box::new(IrType::Int)), IrRhs::ArrayLit(xs.iter().map(|x| Atom::Int(*x as i64)).collect()))
    }

    /// Zeros at `dt` itself (v1.1: never an `F64` tensor cast down, so an
    /// `F32` / `F16` / `BF16` derivative carries no `f64` node).
    fn zeros(&mut self, dt: DType, shape: &[usize]) -> Atom {
        let dims = self.ints(shape);
        let z = match dt {
            DType::Bool => Atom::Bool(false),
            DType::I64 | DType::I32 => Atom::Int(0),
            _ => Atom::Float(0.0),
        };
        self.op(tensor_ty(dt, shape), TensorOp::Full(dt), vec![z, dims])
    }

    /// The graph-input atoms of a value of shape `t` (scalars become rank-0
    /// tensors).
    fn leaf_atoms(&mut self, a: Atom, t: &ArgTree, out: &mut Vec<Atom>) {
        match t {
            ArgTree::Leaf { dtype, shape, scalar } => {
                if *scalar {
                    let x = self.op(tensor_ty(*dtype, shape), TensorOp::FromScalar(*dtype), vec![a]);
                    out.push(x);
                } else {
                    out.push(a);
                }
            }
            ArgTree::Tuple(ts) => {
                for (i, s) in ts.iter().enumerate() {
                    let ty = tree_ty(s);
                    let c = self.bind(ty, IrRhs::FieldGet { base: a.clone(), field: Field::Index(i as u32) });
                    self.leaf_atoms(c, s, out);
                }
            }
        }
    }

    /// A value of shape `t` from graph-output atoms.
    fn assemble(&mut self, t: &ArgTree, ty: &IrType, outs: &mut dyn Iterator<Item = Atom>) -> Atom {
        match (t, ty) {
            (ArgTree::Leaf { dtype, scalar, .. }, _) => {
                let x = outs.next().expect("derivative output");
                if *scalar {
                    self.op(IrType::elem(*dtype), TensorOp::ToScalar, vec![x])
                } else {
                    x
                }
            }
            (ArgTree::Tuple(ts), IrType::Tuple(tys)) => {
                let parts: Vec<Atom> = ts.iter().zip(tys).map(|(s, y)| self.assemble(s, y, outs)).collect();
                self.bind(ty.clone(), IrRhs::Tuple(parts))
            }
            (ArgTree::Tuple(ts), _) => {
                let parts: Vec<Atom> = ts.iter().map(|s| self.assemble(s, &tree_ty(s), outs)).collect();
                self.bind(ty.clone(), IrRhs::Tuple(parts))
            }
        }
    }

    /// Emit `g`'s live nodes with its inputs bound to `ins`; its outputs.
    fn graph(&mut self, g: &DiffGraph, ins: &[Atom]) -> Result<Vec<Atom>, (String, String)> {
        let live = g.live();
        let mut at: Vec<Option<Atom>> = vec![None; g.nodes().len()];
        for (id, n) in g.nodes().iter().enumerate() {
            if !live[id] {
                continue;
            }
            let x = |k: usize, at: &Vec<Option<Atom>>| -> Atom { at[n.inputs[k].0].clone().expect("operand emitted") };
            let ty = tensor_ty(n.dtype, &n.shape);
            let a = match &n.op {
                DiffOp::Input { index, .. } => ins[*index].clone(),
                DiffOp::Const(t) => self.constant(t),
                DiffOp::Unary(u) => self.op(ty, TensorOp::Unary(*u), vec![x(0, &at)]),
                DiffOp::Binary(_) | DiffOp::Compare(_) | DiffOp::Select => {
                    let op = match &n.op {
                        DiffOp::Binary(b) => TensorOp::Binary(*b),
                        DiffOp::Compare(d) => TensorOp::Compare(*d),
                        _ => TensorOp::Select,
                    };
                    let xs = (0..n.inputs.len()).map(|k| self.stretched(g, n.inputs[k], x(k, &at), &n.shape)).collect();
                    self.op(ty, op, xs)
                }
                // rc2 (Fable FB3 / Astra H4): kept as the barrier builtin
                // (the identity at run time), so differentiating the
                // emitted derivative again still sees it.
                DiffOp::StopGradient => {
                    let v = x(0, &at);
                    self.bind(ty.clone(), IrRhs::Builtin { op: BuiltinOp::AdStopGradient, args: vec![v], arg_types: vec![ty] })
                }
                DiffOp::Cast(dt) => self.op(ty, TensorOp::Cast(*dt), vec![x(0, &at)]),
                DiffOp::Reshape(s) => {
                    let d = self.ints(s);
                    self.op(ty, TensorOp::Reshape, vec![x(0, &at), d])
                }
                DiffOp::Transpose(p) => {
                    let d = self.ints(p);
                    self.op(ty, TensorOp::Permute, vec![x(0, &at), d])
                }
                DiffOp::Window { starts, lens } => {
                    let (s, l) = (self.ints(starts), self.ints(lens));
                    self.op(ty, TensorOp::Slice, vec![x(0, &at), s, l])
                }
                DiffOp::Pad { lo, hi } => {
                    let (l, h) = (self.ints(lo), self.ints(hi));
                    self.op(ty, TensorOp::Pad, vec![x(0, &at), l, h])
                }
                DiffOp::BroadcastTo(s) => {
                    let d = self.ints(s);
                    self.op(ty, TensorOp::BroadcastTo, vec![x(0, &at), d])
                }
                DiffOp::UnbroadcastTo(s) => {
                    let d = self.ints(s);
                    self.op(ty, TensorOp::UnbroadcastTo, vec![x(0, &at), d])
                }
                DiffOp::Concatenate { axis } => {
                    let mut acc = x(0, &at);
                    let mut shape = g.shape(n.inputs[0]).to_vec();
                    for k in 1..n.inputs.len() {
                        shape[*axis] += g.shape(n.inputs[k])[*axis];
                        acc = self.op(tensor_ty(n.dtype, &shape), TensorOp::Concat, vec![acc, x(k, &at), Atom::Int(*axis as i64)]);
                    }
                    acc
                }
                DiffOp::SumStrict { axes } => {
                    let d = self.ints(axes);
                    self.op(ty, TensorOp::SumAxes(true), vec![x(0, &at), d])
                }
                DiffOp::ReduceSum { axes } => {
                    let d = self.ints(axes);
                    self.op(ty, TensorOp::SumAxes(false), vec![x(0, &at), d])
                }
                DiffOp::RowMaxDetached => self.op(ty, TensorOp::RowMaxDetached, vec![x(0, &at)]),
                DiffOp::Softmax { axis } => self.op(ty, TensorOp::Softmax, vec![x(0, &at), Atom::Int(*axis as i64)]),
                DiffOp::LayerNorm { eps } => self.op(ty, TensorOp::LayerNorm, vec![x(0, &at), x(1, &at), x(2, &at), Atom::Float(*eps)]),
                DiffOp::DotGeneral(d) => {
                    let (lc, rc, lb, rb) = (self.ints(&d.lhs_contract), self.ints(&d.rhs_contract), self.ints(&d.lhs_batch), self.ints(&d.rhs_batch));
                    self.op(ty, TensorOp::DotGeneral, vec![x(0, &at), x(1, &at), lc, rc, lb, rb])
                }
                DiffOp::Conv2d(cfg) => {
                    let c = self.conv(cfg);
                    self.op(ty, TensorOp::Conv2d, vec![x(0, &at), x(1, &at), c])
                }
                DiffOp::Conv2dBackInput { cfg, input_hw } => {
                    let (c, hw) = (self.conv(cfg), self.ints(input_hw));
                    self.op(ty, TensorOp::Conv2dBackInput, vec![x(0, &at), x(1, &at), c, hw])
                }
                DiffOp::Conv2dBackWeight { cfg, kernel_hw } => {
                    let (c, hw) = (self.conv(cfg), self.ints(kernel_hw));
                    self.op(ty, TensorOp::Conv2dBackWeight, vec![x(0, &at), x(1, &at), c, hw])
                }
                DiffOp::Gather { axis } => self.op(ty, TensorOp::Gather, vec![x(0, &at), x(1, &at), Atom::Int(*axis as i64)]),
                DiffOp::ScatterAdd { axis, shape } => {
                    let d = self.ints(shape);
                    self.op(ty, TensorOp::ScatterAdd, vec![x(0, &at), x(1, &at), Atom::Int(*axis as i64), d])
                }
                DiffOp::ScatterAddInto { axis } => self.op(ty, TensorOp::ScatterAddInto, vec![x(0, &at), x(1, &at), x(2, &at), Atom::Int(*axis as i64)]),
                DiffOp::FiniteEnum { .. } => {
                    let w = x(0, &at);
                    let out = self.ints(&n.shape);
                    let mut acc: Option<Atom> = None;
                    for k in 0..n.inputs.len() - 1 {
                        let (s, l) = (self.ints(&[k]), self.ints(&[1]));
                        let wk = self.op(tensor_ty(n.dtype, &[1]), TensorOp::Slice, vec![w.clone(), s, l]);
                        let e = self.ints(&[]);
                        let wk = self.op(tensor_ty(n.dtype, &[]), TensorOp::Reshape, vec![wk, e]);
                        let wk = self.op(ty.clone(), TensorOp::BroadcastTo, vec![wk, out.clone()]);
                        let bk = self.stretched(g, n.inputs[k + 1], x(k + 1, &at), &n.shape);
                        let term = self.op(ty.clone(), TensorOp::Binary(crate::tensor::ad::BinaryOp::Mul), vec![wk, bk]);
                        acc = Some(match acc {
                            None => term,
                            Some(a) => self.op(ty.clone(), TensorOp::Binary(crate::tensor::ad::BinaryOp::Add), vec![a, term]),
                        });
                    }
                    acc.ok_or_else(|| ("E_AD_GRAPH".to_string(), "finite enumeration without branches".to_string()))?
                }
                DiffOp::Scan(_) | DiffOp::OuterEffect { .. } => {
                    return Err(("E_AD_UNSUPPORTED".into(), format!("`{}` has no compiled form", n.op.name())));
                }
            };
            at[id] = Some(a);
        }
        g.outputs().iter().map(|o| at[o.0].clone().ok_or_else(|| ("E_AD_GRAPH".to_string(), "internal: output not emitted".to_string()))).collect()
    }

    /// Operand `a`, the value of node `id`, at `shape`. A graph's
    /// elementwise node broadcasts its operands; the IR's elementwise
    /// operations take one shape, so the broadcast is an operation there.
    fn stretched(&mut self, g: &DiffGraph, id: crate::tensor::NodeId, a: Atom, shape: &[usize]) -> Atom {
        if g.shape(id) == shape {
            return a;
        }
        let d = self.ints(shape);
        self.op(tensor_ty(g.dtype(id), shape), TensorOp::BroadcastTo, vec![a, d])
    }

    fn conv(&mut self, cfg: &crate::tensor::ConvCfg) -> Atom {
        self.ints(&[cfg.stride[0], cfg.stride[1], cfg.padding[0].0, cfg.padding[0].1, cfg.padding[1].0, cfg.padding[1].1])
    }

    /// A constant at its own dtype: `FromArray(dt)` straight from the
    /// literal elements (v1.1: never `FromArray(F64)` + `Cast`, which put a
    /// `tensor<f64>` into every `F32` / `F16` / `BF16` derivative a kernel
    /// re-traced). The elements are exact at `dt` (they were read from a
    /// `dt` tensor), so building at `dt` rounds nothing.
    fn constant(&mut self, t: &crate::tensor::TensorVal) -> Atom {
        let shape = t.shape().to_vec();
        let dims = self.ints(&shape);
        let dt = t.dtype();
        let n = t.numel();
        // Uniform (splat) constant tensors — e.g. relu's zero mask or broadcast
        // scale factors in large AD graphs — emit a single `TensorOp::Full(dt)`
        // instead of an N-element `ArrayLit`, keeping large models O(1) to emit.
        if n > 0 && (1..n).all(|i| t.bits(i) == t.bits(0)) {
            // Element 0 alone: never materialise the whole splat as `f64`s.
            use crate::tensor::Scalar;
            let v = match t.get(&vec![0; shape.len()]) {
                Ok(Scalar::B(b)) => Atom::Bool(b),
                Ok(Scalar::I(i)) => Atom::Int(i),
                Ok(Scalar::F(x)) if dt.is_int() => Atom::Int(x as i64),
                Ok(Scalar::F(x)) => Atom::Float(x),
                Err(_) => unreachable!("a non-empty tensor has an element at the zero index"),
            };
            return self.op(tensor_ty(dt, &shape), TensorOp::Full(dt), vec![v, dims]);
        }
        let (elems, ety) = if let Some(b) = t.bool_data() {
            (b.iter().map(|x| Atom::Bool(*x)).collect::<Vec<_>>(), IrType::Bool)
        } else if let Some(i) = t.i64_data() {
            (i.iter().map(|x| Atom::Int(*x)).collect(), IrType::Int)
        } else if dt.is_int() {
            (t.to_f64_vec().into_iter().map(|x| Atom::Int(x as i64)).collect(), IrType::Int)
        } else {
            (t.to_f64_vec().into_iter().map(Atom::Float).collect(), IrType::Float)
        };
        let xs = self.bind(IrType::Array(Box::new(ety)), IrRhs::ArrayLit(elems));
        self.op(tensor_ty(dt, &shape), TensorOp::FromArray(dt), vec![xs, dims])
    }

    fn finish(self, result: Atom) -> IrExpr {
        let mut e = IrExpr::Atom(result);
        for (var, ty, rhs) in self.binds.into_iter().rev() {
            e = IrExpr::Let { var, ty, rhs, body: Box::new(e) };
        }
        e
    }
}

fn tree_ty(t: &ArgTree) -> IrType {
    match t {
        ArgTree::Leaf { dtype, shape, scalar } => {
            if *scalar {
                IrType::elem(*dtype)
            } else {
                tensor_ty(*dtype, shape)
            }
        }
        ArgTree::Tuple(ts) => IrType::Tuple(ts.iter().map(tree_ty).collect()),
    }
}
