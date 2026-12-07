//! Lowering a checked program to the frozen [`core_ir`](crate::core_ir):
//! monomorphization, A-normalization, closure conversion (lambdas, local
//! functions, handler bodies and clauses), decision-tree compilation of
//! pattern matches, trait-method resolution and contract checks.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::ast::{self, *};
use crate::contracts::ContractStatus;
use crate::core_ir::*;
use crate::core_ir::{ContractKind, Handler as IrHandler, OpClause};
use crate::ast::Handler;
use crate::diag::Diagnostic;
use crate::driver::Checked;
use crate::infer::{match_gen, Instance, Target, Typed};
use crate::resolve::{CtorId, DefId, DefKind, EffectId, LocalId as RLocal, Res, Resolved, TraitId, TypeId, ValueRef};
use crate::span::Span;
use crate::types::{label_display, Kind, Ty, TyCon};

/// Maximum number of instances of one definition (guards polymorphic
/// recursion; review F9: counted per definition, not program-wide).
const MAX_INSTANCES: usize = 20_000;
/// Maximum nesting depth and size of one instance's type arguments
/// (review F2: `f((x, x), n - 1)` doubles its argument type at every level).
const MAX_MONO_TYPE_DEPTH: usize = 64;
const MAX_MONO_TYPE_NODES: usize = 4_096;

/// Lower a checked program. Fails when the program has errors.
pub fn lower_program(c: &Checked) -> Result<Program, Vec<Diagnostic>> {
    lower_program_with(c, false, false)
}

/// Lower a checked program for a build profile: `release` erases `spec`
/// contracts; `verify_proved` keeps the checks the prover discharged (as
/// `proved` checks, whose failure is a prover soundness bug).
pub fn lower_program_with(c: &Checked, release: bool, verify_proved: bool) -> Result<Program, Vec<Diagnostic>> {
    if !c.ok() {
        return Err(c.errors().cloned().collect());
    }
    let mut l = Lowerer::new(c);
    l.release = release;
    l.verify_proved = verify_proved;
    l.declare();
    l.roots();
    l.drain();
    if !l.diags.is_empty() {
        return Err(l.diags);
    }
    let prog = l.prog;
    if let Err(errs) = verify(&prog) {
        let entry = c.entry;
        return Err(errs.into_iter().map(|e| Diagnostic::error("E_INTERNAL_IR", entry, Span::DUMMY, format!("internal error: invalid Core IR: {}", e))).collect());
    }
    Ok(prog)
}

type Binds = Vec<(LocalId, IrType, IrRhs)>;

fn wrap(binds: Binds, tail: IrExpr) -> IrExpr {
    binds.into_iter().rev().fold(tail, |body, (var, ty, rhs)| IrExpr::Let { var, ty, rhs, body: Box::new(body) })
}

#[derive(Clone, Debug)]
enum Bind {
    Local(LocalId, IrType),
    LocalFn { func: FnId, captures: Vec<NodeId> },
    /// A generalized local `fn` (review S13): lifted once per distinct
    /// instantiation, when first used. `token` identifies this binding
    /// (the same declaration lowered in another instance of the enclosing
    /// function gets a new one).
    PolyLocalFn { captures: Vec<NodeId>, token: u32 },
    /// A `var` crossing a `with` continuation (Fable Twist B): read and
    /// written through the scoped state handler whose handle is bound at
    /// `key`.
    Cell { key: NodeId, effect: EffectIdx, get: u32, set: u32, ty: IrType },
}

/// How control leaves a `with` continuation (`break`, `continue`,
/// `return`): the abortive operation `op` of the site's scoped handler.
#[derive(Clone, Debug)]
struct Escape {
    key: NodeId,
    effect: EffectIdx,
    op: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum RecTarget {
    Def(DefId),
    Local(NodeId),
}

#[derive(Clone, Debug)]
struct Measure {
    func: FnId,
    /// Env key holding the current measure value.
    key: NodeId,
    target: RecTarget,
    captures: Vec<NodeId>,
    message: String,
    blame: Span,
}

struct FnCx {
    name: String,
    def: DefId,
    source: u32,
    next: u32,
    env: HashMap<NodeId, Bind>,
    /// Generic variable (rigid?, id) → concrete type for this instance.
    mono: HashMap<(bool, u32), Ty>,
    measure: Option<Measure>,
    /// Keys of the local-`fn` bindings in `env` (possibly repeated), so a
    /// lifted child copies them without scanning every local (each lift
    /// would otherwise cost O(locals): quadratic in long functions).
    fn_keys: Vec<NodeId>,
    /// `var` binders (and handler clause state): every read copies.
    vars: HashSet<NodeId>,
    /// Enclosing structured loops, innermost last.
    loops: Vec<u32>,
    /// The loop a `return` breaks out of.
    ret_loop: Option<u32>,
    /// Inside a `with` continuation that control may leave.
    escape: Option<Escape>,
    /// Keys of the `Bind::Cell` bindings in `env` (copied into lifted
    /// children like `fn_keys`).
    cell_keys: Vec<NodeId>,
}

impl FnCx {
    fn fresh(&mut self) -> LocalId {
        let l = LocalId(self.next);
        self.next += 1;
        l
    }
}

enum ArmBody<'r> {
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

enum DTree<'r> {
    Fail,
    Leaf { arm: usize, binds: Vec<(NodeId, LocalId, IrType)> },
    Guard { arm: usize, binds: Vec<(NodeId, LocalId, IrType)>, guard: &'r Expr, else_: Box<DTree<'r>> },
    Project { var: LocalId, ty: IrType, base: LocalId, field: Field, then: Box<DTree<'r>> },
    Switch { scrut: LocalId, ty: IrType, arms: Vec<(SwitchPat, Vec<(LocalId, IrType)>, DTree<'r>)>, default: Option<Box<DTree<'r>>> },
}

struct Pending {
    fid: FnId,
    def: DefId,
    args: Vec<Ty>,
}

pub struct Lowerer<'r> {
    r: &'r Resolved,
    t: &'r Typed,
    prog: Program,
    type_map: HashMap<TypeId, TypeIdx>,
    effect_map: HashMap<EffectId, EffectIdx>,
    instances: HashMap<String, FnId>,
    wrappers: HashMap<String, FnId>,
    globals: HashMap<DefId, GlobalId>,
    queue: VecDeque<Pending>,
    names: HashMap<String, u32>,
    status: HashMap<(DefId, usize), ContractStatus>,
    diags: Vec<Diagnostic>,
    /// Instances created per definition (review F9).
    instance_counts: HashMap<DefId, usize>,
    /// Stand-in returned once instantiation has failed (lowering then stops).
    mono_failed: Option<FnId>,
    /// Generalized local `fn` binder → its declaration (review S13).
    poly_decls: HashMap<NodeId, &'r FnDecl>,
    /// (binding token, instantiation) → lifted instance.
    poly_insts: HashMap<(u32, String), FnId>,
    poly_tokens: u32,
    /// Handler state: each operation clause's `resume` binder → that
    /// clause's state binder (a clause-scoped `var`: SSA-rebound when only
    /// the clause's top-level statements assign it, a mutable slot
    /// otherwise; `resume(v)` passes its current value on).
    resume_state: HashMap<NodeId, NodeId>,
    /// Release build: `spec` contracts are erased.
    release: bool,
    /// Keep statically proved checks (marked `proved`).
    verify_proved: bool,
    /// Next structured-loop id.
    next_loop: u32,
    /// Synthetic binder keys (counting down from `u32::MAX`).
    next_synth: u32,
    /// Lowered trait default methods, by trait, method and instance.
    defaults: HashMap<String, FnId>,
}

impl<'r> Lowerer<'r> {
    fn new(c: &'r Checked) -> Lowerer<'r> {
        let status = c.contracts.iter().map(|x| ((x.def, x.index), x.status)).collect();
        Lowerer {
            r: &c.resolved,
            t: &c.typed,
            prog: Program {
                types: vec![],
                effects: vec![],
                functions: vec![],
                globals: vec![],
                tests: vec![],
                props: vec![],
                entry: None,
                source_digest: c.sources.get(c.entry).sha256_digest().to_string(),
                sources: c.sources.files().iter().map(|f| f.name.clone()).collect(),
                core_impls: vec![],
            },
            type_map: HashMap::new(),
            effect_map: HashMap::new(),
            instances: HashMap::new(),
            wrappers: HashMap::new(),
            globals: HashMap::new(),
            queue: VecDeque::new(),
            names: HashMap::new(),
            status,
            diags: Vec::new(),
            instance_counts: HashMap::new(),
            mono_failed: None,
            poly_decls: HashMap::new(),
            poly_insts: HashMap::new(),
            poly_tokens: 0,
            resume_state: HashMap::new(),
            release: false,
            verify_proved: false,
            next_loop: 0,
            next_synth: 0,
            defaults: HashMap::new(),
        }
    }

    // -----------------------------------------------------------------------
    // Declarations

    fn declare(&mut self) {
        let r = self.r;
        for ti in &r.types {
            if ti.builtin.is_some() {
                continue;
            }
            let id = TypeIdx(self.prog.types.len() as u32);
            self.type_map.insert(ti.id, id);
            self.prog.types.push(TypeDef { id, name: ti.name.clone(), params: ti.params.clone(), ctors: vec![] });
        }
        for ti in &r.types {
            let Some(&id) = self.type_map.get(&ti.id) else { continue };
            let ctors = ti
                .ctors
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    let fields = match &self.t.ctor_schemes[c.index()].ty {
                        Ty::Fn(fs, _, _) => fs.iter().map(|f| self.decl_ty(f, usize::MAX)).collect(),
                        _ => vec![],
                    };
                    CtorDef { name: r.ctor(*c).name.clone(), tag: i as u32, fields, field_names: r.ctor(*c).field_names.clone(), is_struct: ti.is_struct }
                })
                .collect();
            self.prog.types[id.index()].ctors = ctors;
        }
        for e in &r.effects {
            if e.is_div {
                continue;
            }
            let id = EffectIdx(self.prog.effects.len() as u32);
            self.effect_map.insert(e.id, id);
            let np = e.params.len();
            let ops = e
                .ops
                .iter()
                .map(|o| {
                    let (params, ret) = match &self.t.op_schemes[o.index()].ty {
                        Ty::Fn(ps, ret, _) => (ps.iter().map(|p| self.decl_ty(p, np)).collect(), self.decl_ty(ret, np)),
                        _ => (vec![], IrType::Erased),
                    };
                    OpDef { name: r.op(*o).name.clone(), params, ret, multi: r.op(*o).sig.op_mod() == crate::ast::OpMod::Multi }
                })
                .collect();
            self.prog.effects.push(EffectDef { id, name: e.name.clone(), params: e.params.clone(), ops, host: e.host, cap: e.is_cap });
        }
    }

    /// Declaration types: `Gen(i)` becomes `Param(i)` when `i < params`.
    fn decl_ty(&self, t: &Ty, params: usize) -> IrType {
        let mapped = t.map_vars(&mut |x| match x {
            Ty::Gen(i) if (*i as usize) < params => None,
            Ty::Gen(_) => Some(Ty::Error),
            _ => None,
        });
        self.ir_gen(&mapped)
    }

    fn ir_gen(&self, t: &Ty) -> IrType {
        match t {
            Ty::Gen(i) => IrType::Param(*i),
            other => self.ir_with(other, &|t| match t {
                Ty::Gen(i) => Some(IrType::Param(*i)),
                _ => None,
            }),
        }
    }

    fn roots(&mut self) {
        let r = self.r;
        // Globals in dependency order (including what trait dispatch runs).
        for scc in &r.graph_with_dispatch().sccs {
            for d in scc {
                if r.def(*d).kind == DefKind::Let && !r.def(*d).is_std {
                    self.global(*d);
                }
            }
        }
        let entry = r.entry_module();
        if let Some(ValueRef::Def(m)) = r.scopes[entry].values.get("main").copied() {
            if r.def(m).kind == DefKind::Fn && r.def(m).module == entry {
                let args = self.default_args(m);
                let fid = self.instance(m, args);
                self.prog.entry = Some(fid);
            }
        }
        for d in &r.defs {
            if d.is_std {
                continue;
            }
            match (&d.kind, &r.item(d.id).kind) {
                (DefKind::Test, ItemKind::Test(t)) => {
                    let mut cx = self.root_cx(d.id, "test");
                    let fid = self.alloc_fn();
                    let name = self.unique(&format!("test#{}", self.prog.tests.len()));
                    cx.name = name.clone();
                    let body = self.block_tail(&mut cx, &t.body, 0);
                    self.set_fn(fid, name, Some(format!("test {:?}", t.name)), FnKind::Test, vec![], vec![], IrType::Unit, body, &cx, d.span);
                    self.prog.tests.push(TestDef { name: t.name.clone(), func: fid, source: d.source.0, span: d.span });
                }
                (DefKind::Prop, ItemKind::Prop(p)) => {
                    let mut cx = self.root_cx(d.id, "prop");
                    let fid = self.alloc_fn();
                    let name = self.unique(&format!("prop#{}", self.prog.props.len()));
                    cx.name = name.clone();
                    let mut params = Vec::new();
                    for prm in &p.params {
                        if let (Some(tr), Some(st)) = (self.r.trait_named("Arbitrary"), self.t.binder_types.get(&prm.id)) {
                            if self.t.mentions_core_override(self.r, tr, &self.t.subst.zonk(st), false) {
                                self.core_override_unsupported(d.id, prm.span, "Generating a property input with a hand-written `Arbitrary` impl");
                            }
                        }
                        let ty = self.binder_ty(&cx, prm.id);
                        let l = cx.fresh();
                        cx.env.insert(prm.id, Bind::Local(l, ty.clone()));
                        params.push((l, ty));
                    }
                    let body = self.with_param_pats(&mut cx, &p.params, Box::new(move |s: &mut Lowerer<'r>, c: &mut FnCx| s.block_tail(c, &p.body, 0)));
                    let ptys = params.iter().map(|(_, t)| t.clone()).collect();
                    self.set_fn(fid, name, Some(format!("prop {:?}", p.name)), FnKind::Prop, vec![], params, IrType::Bool, body, &cx, d.span);
                    self.prog.props.push(PropDef { name: p.name.clone(), func: fid, params: ptys, source: d.source.0, span: d.span });
                }
                _ => {}
            }
        }
    }

    fn drain(&mut self) {
        while let Some(p) = self.queue.pop_front() {
            if !self.diags.is_empty() {
                return;
            }
            self.lower_instance(p);
        }
    }

    /// Report `E_MONO_LIMIT` for `d` (once) and return a stand-in function;
    /// the program is rejected, so no further instances are created.
    fn mono_limit(&mut self, d: DefId, why: String) -> FnId {
        if let Some(f) = self.mono_failed {
            return f;
        }
        let di = self.r.def(d);
        self.diags.push(
            Diagnostic::error("E_MONO_LIMIT", di.source, di.span, format!("`{}` {}. Ker compiles generic code by specialization, so recursion must call itself at the same (or bounded) types.", di.name, why))
                .with_hint("Make the recursion monomorphic (call itself at the same types), or wrap the growing value in a data type."),
        );
        self.queue.clear();
        let f = self.alloc_fn();
        self.mono_failed = Some(f);
        f
    }

    fn root_cx(&self, d: DefId, name: &str) -> FnCx {
        FnCx { name: name.to_string(), def: d, source: self.r.def(d).source.0, next: 0, env: HashMap::new(), mono: HashMap::new(), measure: None, fn_keys: Vec::new(), vars: HashSet::new(), loops: Vec::new(), ret_loop: None, escape: None, cell_keys: Vec::new() }
    }

    fn alloc_fn(&mut self) -> FnId {
        let id = FnId(self.prog.functions.len() as u32);
        self.prog.functions.push(Function {
            id,
            name: String::new(),
            origin: None,
            kind: FnKind::Def,
            captures: vec![],
            params: vec![],
            ret: IrType::Unit,
            body: IrExpr::Atom(Atom::Unit),
            num_locals: 0,
            source: 0,
            span: Span::DUMMY,
        });
        id
    }

    #[allow(clippy::too_many_arguments)]
    fn set_fn(&mut self, fid: FnId, name: String, origin: Option<String>, kind: FnKind, captures: Vec<(LocalId, IrType)>, params: Vec<(LocalId, IrType)>, ret: IrType, body: IrExpr, cx: &FnCx, span: Span) {
        self.prog.functions[fid.index()] = Function { id: fid, name, origin, kind, captures, params, ret, body, num_locals: cx.next, source: cx.source, span };
    }

    fn unique(&mut self, base: &str) -> String {
        let n = self.names.entry(base.to_string()).or_insert(0);
        *n += 1;
        if *n == 1 {
            base.to_string()
        } else {
            format!("{}~{}", base, *n - 1)
        }
    }

    fn child_name(&mut self, parent: &str, suffix: &str) -> String {
        let key = format!("{}#{}", parent, suffix);
        let n = self.names.entry(key.clone()).or_insert(0);
        *n += 1;
        format!("{}{}", key, *n)
    }

    // -----------------------------------------------------------------------
    // Types

    /// Apply the instance substitution; leftover unification variables
    /// default to `Unit` (rows to `{}`); leftover rigid variables stay (they
    /// become `Erased`).
    fn conc(&self, cx: &FnCx, t: &Ty) -> Ty {
        let s = &self.t.subst;
        let z = s.zonk(t);
        z.map_vars(&mut |x| match x {
            Ty::Var(v) => Some(match cx.mono.get(&(false, *v)) {
                Some(t) => t.clone(),
                None => match s.var_kind(*v) {
                    Kind::RecordRow | Kind::EffectRow => Ty::RowEmpty,
                    Kind::Type => Ty::unit(),
                },
            }),
            Ty::Rigid(v) => cx.mono.get(&(true, *v)).cloned(),
            _ => None,
        })
    }

    fn ir(&self, t: &Ty) -> IrType {
        self.ir_with(t, &|_| None)
    }

    fn ir_with(&self, t: &Ty, leaf: &dyn Fn(&Ty) -> Option<IrType>) -> IrType {
        if let Some(x) = leaf(t) {
            return x;
        }
        match t {
            Ty::Con(c, args) => {
                let a = |i: usize| args.get(i).map(|x| self.ir_with(x, leaf)).unwrap_or(IrType::Erased);
                match c {
                    TyCon::Int => IrType::Int,
                    TyCon::Float => IrType::Float,
                    TyCon::Bool => IrType::Bool,
                    TyCon::String => IrType::String,
                    TyCon::Unit => IrType::Unit,
                    TyCon::Array => IrType::Array(Box::new(a(0))),
                    TyCon::Adt(tid) => match self.type_map.get(tid) {
                        Some(id) => IrType::Adt(*id, args.iter().map(|x| self.ir_with(x, leaf)).collect()),
                        None => IrType::Erased,
                    },
                    TyCon::I8 => IrType::I8,
                    TyCon::I16 => IrType::I16,
                    TyCon::I32 => IrType::I32,
                    TyCon::U8 => IrType::U8,
                    TyCon::U16 => IrType::U16,
                    TyCon::U32 => IrType::U32,
                    TyCon::U64 => IrType::U64,
                    TyCon::F32 => IrType::F32,
                    // `Never`, continuations and capability handles are
                    // statically known only (handles are opaque at run time).
                    TyCon::Char | TyCon::Bytes | TyCon::Never | TyCon::Cont | TyCon::Cap(_) => IrType::Erased,
                }
            }
            Ty::Tuple(items) if items.is_empty() => IrType::Unit,
            Ty::Tuple(items) => IrType::Tuple(items.iter().map(|x| self.ir_with(x, leaf)).collect()),
            Ty::Record(row) => {
                let (labels, _) = row.row_parts();
                let mut fs: Vec<(String, IrType)> = labels.into_iter().map(|(l, a)| (label_display(&l).to_string(), a.first().map(|x| self.ir_with(x, leaf)).unwrap_or(IrType::Erased))).collect();
                fs.sort_by(|a, b| a.0.cmp(&b.0));
                IrType::Record(fs)
            }
            Ty::Fn(ps, r, _) => IrType::Fn(ps.iter().map(|x| self.ir_with(x, leaf)).collect(), Box::new(self.ir_with(r, leaf))),
            _ => IrType::Erased,
        }
    }

    fn cty(&self, cx: &FnCx, t: &Ty) -> IrType {
        self.ir(&self.conc(cx, t))
    }

    fn ety(&self, cx: &FnCx, e: &Expr) -> IrType {
        match self.t.expr_types.get(&e.id) {
            Some(t) => self.cty(cx, t),
            None => IrType::Erased,
        }
    }

    fn ety_surface(&self, cx: &FnCx, e: &Expr) -> Ty {
        match self.t.expr_types.get(&e.id) {
            Some(t) => self.conc(cx, t),
            None => Ty::Error,
        }
    }

    fn binder_ty(&self, cx: &FnCx, id: NodeId) -> IrType {
        match self.t.binder_types.get(&id) {
            Some(t) => self.cty(cx, t),
            None => IrType::Erased,
        }
    }

    /// The effect's type arguments at a use of operation `o` (instantiated
    /// at `inst`): part of the perform's runtime identity.
    fn op_effect_args(&self, cx: &FnCx, o: crate::resolve::OpId, inst: &Ty) -> Vec<IrType> {
        let r = self.r;
        let np = r.effect(r.op(o).effect).params.len();
        if np == 0 {
            return vec![];
        }
        let sc = &self.t.op_schemes[o.index()];
        let cinst = self.conc(cx, inst);
        let mut out = Vec::new();
        match_gen(&sc.ty, &cinst, &mut out);
        (0..np).map(|i| out.get(i).cloned().flatten().map(|t| self.ir(&t)).unwrap_or(IrType::Erased)).collect()
    }

    /// A readable rendering of an IR type for instance names.
    fn type_name(&self, t: &IrType) -> String {
        let list = |ts: &[IrType]| ts.iter().map(|x| self.type_name(x)).collect::<Vec<_>>().join(", ");
        match t {
            IrType::Adt(id, args) => {
                let n = self.prog.types[id.index()].name.clone();
                if args.is_empty() {
                    n
                } else {
                    format!("{}[{}]", n, list(args))
                }
            }
            IrType::Array(x) => format!("Array[{}]", self.type_name(x)),
            IrType::Tuple(ts) => format!("({})", list(ts)),
            IrType::Record(fs) => format!("{{{}}}", fs.iter().map(|(n, x)| format!("{}: {}", n, self.type_name(x))).collect::<Vec<_>>().join(", ")),
            IrType::Fn(ps, r) => format!("({}) -> {}", list(ps), self.type_name(r)),
            IrType::Cont(ps, r) => format!("cont({}) -> {}", list(ps), self.type_name(r)),
            other => other.to_string(),
        }
    }

    // -----------------------------------------------------------------------
    // Instances

    fn default_args(&self, d: DefId) -> Vec<Ty> {
        match self.t.schemes.get(&d) {
            Some(sc) => sc.kinds.iter().map(|k| if k.is_row() { Ty::RowEmpty } else { Ty::unit() }).collect(),
            None => vec![],
        }
    }

    /// Type arguments of definition `d` used at (caller-relative) type `inst`.
    fn inst_args(&self, cx: &FnCx, d: DefId, inst: &Ty) -> Vec<Ty> {
        let Some(sc) = self.t.schemes.get(&d) else { return vec![] };
        let cty = self.conc(cx, inst);
        let mut out = Vec::new();
        match_gen(&sc.ty, &cty, &mut out);
        sc.kinds
            .iter()
            .enumerate()
            .map(|(i, k)| match k {
                Kind::RecordRow | Kind::EffectRow => Ty::RowEmpty,
                Kind::Type => out.get(i).cloned().flatten().filter(|t| !matches!(t, Ty::RowEmpty | Ty::RowExt(..))).unwrap_or(Ty::unit()),
            })
            .collect()
    }

    fn instance(&mut self, d: DefId, args: Vec<Ty>) -> FnId {
        if let Some(f) = self.mono_failed {
            return f;
        }
        // Review F2: bound the type arguments before rendering or storing
        // them (polymorphic recursion can grow them exponentially).
        let (mut depth, mut nodes) = (0usize, 0usize);
        for a in &args {
            let (dd, nn) = ty_extent(a, MAX_MONO_TYPE_NODES + 1);
            depth = depth.max(dd);
            nodes += nn;
        }
        if depth > MAX_MONO_TYPE_DEPTH || nodes > MAX_MONO_TYPE_NODES {
            return self.mono_limit(d, format!("is instantiated at types too large to specialize (more than {} levels or {} nodes; polymorphic recursion?)", MAX_MONO_TYPE_DEPTH, MAX_MONO_TYPE_NODES));
        }
        let kinds = self.t.schemes.get(&d).map(|s| s.kinds.clone()).unwrap_or_default();
        let targs: Vec<IrType> = args.iter().zip(kinds.iter().chain(std::iter::repeat(&Kind::Type))).filter(|(_, k)| **k == Kind::Type).map(|(t, _)| self.ir(t)).collect();
        let key = format!("{}|{}", d.0, targs.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","));
        if let Some(f) = self.instances.get(&key) {
            return *f;
        }
        let count = self.instance_counts.entry(d).or_insert(0);
        *count += 1;
        if *count > MAX_INSTANCES {
            return self.mono_limit(d, format!("needs more than {} type instances (polymorphic recursion?)", MAX_INSTANCES));
        }
        let fid = self.alloc_fn();
        let base = self.r.def(d).name.clone();
        let name = if targs.is_empty() { base } else { format!("{}<{}>", base, targs.iter().map(|t| self.type_name(t)).collect::<Vec<_>>().join(", ")) };
        let name = self.unique(&name);
        self.prog.functions[fid.index()].name = name;
        self.instances.insert(key, fid);
        self.queue.push_back(Pending { fid, def: d, args });
        fid
    }

    fn lower_instance(&mut self, p: Pending) {
        let r = self.r;
        let d = p.def;
        let Some(f) = r.fn_decl(d) else { return };
        let mut mono = HashMap::new();
        if let Some(vars) = self.t.generic_vars.get(&d) {
            for (v, a) in vars.iter().zip(&p.args) {
                match v {
                    Ty::Var(x) => {
                        mono.insert((false, *x), a.clone());
                    }
                    Ty::Rigid(x) => {
                        mono.insert((true, *x), a.clone());
                    }
                    _ => {}
                }
            }
        }
        let name = self.prog.functions[p.fid.index()].name.clone();
        let mut cx = FnCx { name: name.clone(), def: d, source: r.def(d).source.0, next: 0, env: HashMap::new(), mono, measure: None, fn_keys: Vec::new(), vars: HashSet::new(), loops: Vec::new(), ret_loop: None, escape: None, cell_keys: Vec::new() };
        let fty = match self.t.schemes.get(&d) {
            Some(sc) => sc.ty.instantiate(&p.args),
            None => Ty::Error,
        };
        let (ptys, ret) = match self.conc(&cx, &fty) {
            Ty::Fn(ps, ret, _) => (ps.iter().map(|x| self.ir(x)).collect::<Vec<_>>(), self.ir(&ret)),
            _ => (f.params.iter().map(|p| self.binder_ty(&cx, p.id)).collect(), IrType::Erased),
        };
        let mut params = Vec::new();
        for (prm, ty) in f.params.iter().zip(ptys) {
            let l = cx.fresh();
            cx.env.insert(prm.id, Bind::Local(l, ty.clone()));
            params.push((l, ty));
        }
        let plocals: Vec<LocalId> = params.iter().map(|(l, _)| *l).collect();
        let witnesses: Vec<Ty> = self.t.throw_witnesses.get(&d).map(|ws| ws.iter().map(|t| self.conc(&cx, t)).collect()).unwrap_or_default();
        let body = if witnesses.is_empty() {
            self.fn_body(&mut cx, f, &plocals, &params, &ret, RecTarget::Def(d), Some(d), &[])
        } else {
            // Fable Twist C: one `Throw[t]` → `Throw[Error]` conversion
            // handler per witness, at this function's boundary.
            let ids: Vec<NodeId> = f.params.iter().map(|p| p.id).collect();
            let ptys: Vec<IrType> = params.iter().map(|(_, t)| t.clone()).collect();
            let ret2 = ret.clone();
            let ids2 = ids.clone();
            self.throw_boundary(&mut cx, witnesses, ids, ret.clone(), f.span, Box::new(move |s: &mut Lowerer<'r>, c: &mut FnCx| {
                let pl: Vec<LocalId> = ids2.iter().map(|id| match c.env.get(id) {
                    Some(Bind::Local(l, _)) => *l,
                    _ => LocalId(0),
                }).collect();
                let ps: Vec<(LocalId, IrType)> = pl.iter().copied().zip(ptys).collect();
                s.fn_body(c, f, &pl, &ps, &ret2, RecTarget::Def(d), Some(d), &[])
            }))
        };
        let kind = if r.def(d).kind == DefKind::ImplMethod { FnKind::Method } else { FnKind::Def };
        let origin = Some(r.def(d).qualified.clone());
        let span = f.span;
        self.set_fn(p.fid, name, origin, kind, vec![], params, ret, body, &cx, span);
    }

    fn global(&mut self, d: DefId) -> GlobalId {
        if let Some(g) = self.globals.get(&d) {
            return *g;
        }
        let r = self.r;
        let id = GlobalId(self.prog.globals.len() as u32);
        self.globals.insert(d, id);
        let ItemKind::Let(l) = &r.item(d).kind else {
            return id;
        };
        let mut cx = self.root_cx(d, &format!("{}#init", l.name));
        let ty = self.t.def_types.get(&d).map(|t| self.cty(&cx, t)).unwrap_or(IrType::Erased);
        let fid = self.alloc_fn();
        self.prog.globals.push(Global { id, name: r.def(d).qualified.clone(), ty: ty.clone(), init: fid });
        let name = self.unique(&format!("{}#init", r.def(d).qualified));
        cx.name = name.clone();
        let body = self.tail(&mut cx, &l.value);
        self.set_fn(fid, name, Some(r.def(d).qualified.clone()), FnKind::Def, vec![], vec![], ty, body, &cx, r.def(d).span);
        id
    }

    // -----------------------------------------------------------------------
    // Function bodies and contracts

    #[allow(clippy::too_many_arguments)]
    fn fn_body(&mut self, cx: &mut FnCx, f: &'r FnDecl, plocals: &[LocalId], params: &[(LocalId, IrType)], ret: &IrType, target: RecTarget, def: Option<DefId>, own_captures: &[NodeId]) -> IrExpr {
        if f.params.iter().all(|p| p.pat.is_none()) {
            return self.fn_body_core(cx, f, plocals, params, ret, target, def, own_captures);
        }
        let (pl, ps, rt, oc) = (plocals.to_vec(), params.to_vec(), ret.clone(), own_captures.to_vec());
        self.with_param_pats(cx, &f.params, Box::new(move |s: &mut Lowerer<'r>, c: &mut FnCx| s.fn_body_core(c, f, &pl, &ps, &rt, target, def, &oc)))
    }

    #[allow(clippy::too_many_arguments)]
    fn fn_body_core(&mut self, cx: &mut FnCx, f: &'r FnDecl, plocals: &[LocalId], params: &[(LocalId, IrType)], ret: &IrType, target: RecTarget, def: Option<DefId>, own_captures: &[NodeId]) -> IrExpr {
        let mut b: Binds = Vec::new();
        let status = |s: &Self, i: usize| def.and_then(|d| s.status.get(&(d, i)).copied()).unwrap_or(ContractStatus::RuntimeCheck);
        for (i, c) in f.contracts.iter().enumerate() {
            match c.kind {
                ast::ContractKind::Requires | ast::ContractKind::SpecRequires => {
                    let is_spec = c.kind.is_spec();
                    if is_spec && self.release {
                        continue;
                    }
                    let is_proved = !is_spec && status(self, i) == ContractStatus::Proved;
                    if is_proved && !self.verify_proved {
                        continue;
                    }
                    let a = self.atom(cx, &c.expr, &mut b);
                    let msg = format!("precondition of `{}` failed: {} {}", f.name, c.kind.as_str(), crate::fmt::expr_to_string(&c.expr));
                    self.check_with(cx, ContractKind::Requires, a, msg, c.span, is_spec, is_proved, &mut b);
                }
                ast::ContractKind::Decreases => {
                    // Measure function over the same parameters (and captures).
                    let ptys: Vec<(Option<NodeId>, IrType)> = f.params.iter().zip(params).map(|(p, (_, t))| (Some(p.id), t.clone())).collect();
                    let (mf, mcaps) = self.lift(cx, FnKind::Measure, "measure", own_captures, ptys, IrType::Int, c.span, |s, mc, _, _| s.tail(mc, &c.expr));
                    let m = cx.fresh();
                    let mut args = mcaps;
                    args.extend(plocals.iter().map(|l| Atom::Local(*l)));
                    b.push((m, IrType::Int, IrRhs::CallDirect { func: mf, args }));
                    cx.env.insert(c.result_id, Bind::Local(m, IrType::Int));
                    cx.measure = Some(Measure {
                        func: mf,
                        key: c.result_id,
                        target,
                        captures: own_captures.to_vec(),
                        message: format!("termination measure of `{}` did not decrease: decreases {}", f.name, crate::fmt::expr_to_string(&c.expr)),
                        blame: c.span,
                    });
                }
                _ => {}
            }
        }
        let ensures: Vec<(usize, &Contract, bool, bool)> = f
            .contracts
            .iter()
            .enumerate()
            .filter_map(|(i, c)| {
                if !c.kind.is_ensures() {
                    return None;
                }
                let is_spec = c.kind.is_spec();
                if is_spec && self.release {
                    return None;
                }
                let is_proved = !is_spec && status(self, i) == ContractStatus::Proved;
                if is_proved && !self.verify_proved {
                    return None;
                }
                Some((i, c, is_spec, is_proved))
            })
            .collect();
        if ensures.is_empty() {
            let tail = self.fn_block(cx, &f.body, ret.clone());
            return wrap(b, tail);
        }
        let body = self.fn_block(cx, &f.body, ret.clone());
        let res = self.bind_expr(cx, body, ret.clone(), &mut b);
        let res_local = self.as_local(cx, res.clone(), ret.clone(), &mut b);
        for (_, c, is_spec, is_proved) in ensures {
            cx.env.insert(c.result_id, Bind::Local(res_local, ret.clone()));
            let a = self.atom(cx, &c.expr, &mut b);
            let msg = format!("postcondition of `{}` failed: {} {}", f.name, c.kind.as_str(), crate::fmt::expr_to_string(&c.expr));
            self.check_with(cx, ContractKind::Ensures, a, msg, c.span, is_spec, is_proved, &mut b);
        }
        wrap(b, IrExpr::Atom(res))
    }

    fn check(&mut self, cx: &mut FnCx, kind: ContractKind, cond: Atom, message: String, blame: Span, b: &mut Binds) {
        self.check_with(cx, kind, cond, message, blame, false, false, b);
    }

    fn check_with(&mut self, cx: &mut FnCx, kind: ContractKind, cond: Atom, message: String, blame: Span, spec: bool, proved: bool, b: &mut Binds) {
        let l = cx.fresh();
        b.push((l, IrType::Unit, IrRhs::ContractCheck { kind, cond, message, source: cx.source, blame, caller: None, spec, proved }));
    }

    /// Bind a nested expression, splicing a plain `Let` chain.
    fn bind_expr(&mut self, cx: &mut FnCx, e: IrExpr, ty: IrType, b: &mut Binds) -> Atom {
        let mut cur = e;
        loop {
            match cur {
                IrExpr::Let { var, ty: t, rhs, body } => {
                    b.push((var, t, rhs));
                    cur = *body;
                }
                IrExpr::Atom(a) => return a,
                other => {
                    let l = cx.fresh();
                    b.push((l, ty, IrRhs::Expr(Box::new(other))));
                    return Atom::Local(l);
                }
            }
        }
    }

    fn bind_rhs(&mut self, cx: &mut FnCx, rhs: IrRhs, ty: IrType, b: &mut Binds) -> Atom {
        let l = cx.fresh();
        b.push((l, ty, rhs));
        Atom::Local(l)
    }

    fn as_local(&mut self, cx: &mut FnCx, a: Atom, ty: IrType, b: &mut Binds) -> LocalId {
        match a {
            Atom::Local(l) => l,
            other => {
                let l = cx.fresh();
                b.push((l, ty, IrRhs::Atom(other)));
                l
            }
        }
    }

    // -----------------------------------------------------------------------
    // Free variables and lifting

    /// Surface binders bound outside a region and referenced inside it.
    fn captures_of(&self, cx: &FnCx, visit: &dyn Fn(&mut dyn FnMut(&Expr))) -> Vec<NodeId> {
        let r = self.r;
        let mut refs: Vec<NodeId> = Vec::new();
        let measure_target = cx.measure.as_ref().map(|m| (m.target, m.key));
        visit(&mut |e: &Expr| {
            let b = match &e.kind {
                ExprKind::Var(_) => match r.res.get(&e.id) {
                    Some(Res::Local(RLocal(b))) => Some(*b),
                    Some(Res::Value(ValueRef::Def(d))) => {
                        if let Some((RecTarget::Def(t), key)) = measure_target {
                            if t == *d {
                                refs.push(key);
                            }
                        }
                        None
                    }
                    _ => None,
                },
                ExprKind::Resume(_) => {
                    let k = r.resume_of.get(&e.id).copied();
                    if let Some(st) = k.and_then(|k| self.resume_state.get(&k)) {
                        refs.push(*st);
                    }
                    k
                }
                _ => None,
            };
            if let Some(b) = b {
                if let Some((RecTarget::Local(t), key)) = measure_target {
                    if t == b {
                        refs.push(key);
                    }
                }
                refs.push(b);
            }
        });
        let mut out: Vec<NodeId> = Vec::new();
        let mut stack = refs;
        stack.reverse();
        while let Some(b) = stack.pop() {
            match cx.env.get(&b) {
                Some(Bind::Local(..)) => {
                    if !out.contains(&b) {
                        out.push(b);
                    }
                }
                Some(Bind::LocalFn { captures, .. } | Bind::PolyLocalFn { captures, .. }) => {
                    for c in captures.iter().rev() {
                        if !out.contains(c) {
                            stack.push(*c);
                        }
                    }
                }
                Some(Bind::Cell { key, .. }) => {
                    if !out.contains(key) {
                        stack.push(*key);
                    }
                }
                None => {}
            }
        }
        out
    }

    /// Lift a region into a new function. `params` may name the surface
    /// binders they bind. Returns the function and the capture atoms.
    #[allow(clippy::too_many_arguments)]
    fn lift(
        &mut self,
        cx: &FnCx,
        kind: FnKind,
        suffix: &str,
        captures: &[NodeId],
        params: Vec<(Option<NodeId>, IrType)>,
        ret: IrType,
        span: Span,
        body: impl FnOnce(&mut Self, &mut FnCx, &[LocalId], FnId) -> IrExpr,
    ) -> (FnId, Vec<Atom>) {
        let fid = self.alloc_fn();
        let name = self.child_name(&cx.name, suffix);
        let mut child = FnCx { name: name.clone(), def: cx.def, source: cx.source, next: 0, env: HashMap::new(), mono: cx.mono.clone(), measure: cx.measure.clone(), fn_keys: Vec::new(), vars: HashSet::new(), loops: Vec::new(), ret_loop: None, escape: None, cell_keys: Vec::new() };
        for k in &cx.fn_keys {
            if let Some(v @ (Bind::LocalFn { .. } | Bind::PolyLocalFn { .. })) = cx.env.get(k) {
                if child.env.insert(*k, v.clone()).is_none() {
                    child.fn_keys.push(*k);
                }
            }
        }
        for k in &cx.cell_keys {
            if let Some(v @ Bind::Cell { .. }) = cx.env.get(k) {
                if child.env.insert(*k, v.clone()).is_none() {
                    child.cell_keys.push(*k);
                }
            }
        }
        let mut caps = Vec::new();
        let mut cap_atoms = Vec::new();
        for id in captures {
            if let Some(Bind::Local(l, t)) = cx.env.get(id) {
                let nl = child.fresh();
                child.env.insert(*id, Bind::Local(nl, t.clone()));
                caps.push((nl, t.clone()));
                cap_atoms.push(Atom::Local(*l));
            }
        }
        let mut ps = Vec::new();
        let mut plocals = Vec::new();
        for (id, t) in params {
            let nl = child.fresh();
            if let Some(id) = id {
                child.env.insert(id, Bind::Local(nl, t.clone()));
            }
            ps.push((nl, t));
            plocals.push(nl);
        }
        let b = body(self, &mut child, &plocals, fid);
        let origin = Some(self.r.def(cx.def).qualified.clone());
        self.set_fn(fid, name, origin, kind, caps, ps, ret, b, &child, span);
        (fid, cap_atoms)
    }

    // -----------------------------------------------------------------------
    // Expressions

    fn tail(&mut self, cx: &mut FnCx, e: &'r Expr) -> IrExpr {
        match &e.kind {
            ExprKind::If(c, then, els) => {
                let mut b = Vec::new();
                let a = self.atom(cx, c, &mut b);
                let yes = self.block_tail(cx, then, 0);
                let no = match els {
                    Some(x) => self.tail(cx, x),
                    None => IrExpr::Atom(Atom::Unit),
                };
                wrap(b, bool_switch(a, yes, no))
            }
            ExprKind::Match(s, arms) => {
                let mut b = Vec::new();
                let a = self.atom(cx, s, &mut b);
                let sty = self.ety_surface(cx, s);
                let l = self.as_local(cx, a, self.ir(&sty), &mut b);
                let rows: Vec<(&'r Pat, Option<&'r Expr>, ArmBody<'r>)> = arms.iter().map(|arm| (&arm.pat, arm.guard.as_ref(), ArmBody::Expr(&arm.body))).collect();
                let m = self.compile_match(cx, l, sty, rows);
                wrap(b, m)
            }
            ExprKind::Block(blk) => self.block_tail(cx, blk, 0),
            ExprKind::Binary(op @ (BinOp::And | BinOp::Or), l, rhs) => {
                let mut b = Vec::new();
                let a = self.atom(cx, l, &mut b);
                let other = self.tail(cx, rhs);
                let sw = if *op == BinOp::And { bool_switch(a, other, IrExpr::Atom(Atom::Bool(false))) } else { bool_switch(a, IrExpr::Atom(Atom::Bool(true)), other) };
                wrap(b, sw)
            }
            ExprKind::Hole(name) => IrExpr::Hole { name: name.clone(), ty: self.ety(cx, e), source: cx.source, span: e.span },
            ExprKind::Ascribe(x, _) => self.tail(cx, x),
            _ => {
                let mut b = Vec::new();
                let a = self.atom(cx, e, &mut b);
                wrap(b, IrExpr::Atom(a))
            }
        }
    }

    fn block_tail(&mut self, cx: &mut FnCx, blk: &'r Block, start: usize) -> IrExpr {
        let mut b: Binds = Vec::new();
        for i in start..blk.stmts.len() {
            match &blk.stmts[i] {
                Stmt::Let { pat, value, .. } => {
                    let a = self.atom(cx, value, &mut b);
                    let sty = self.ety_surface(cx, value);
                    match &pat.kind {
                        PatKind::Var(_) => {
                            let ty = self.ir(&sty);
                            let l = self.as_local(cx, a, ty.clone(), &mut b);
                            cx.env.insert(pat.id, Bind::Local(l, ty));
                        }
                        PatKind::Wild => {}
                        _ => {
                            let ty = self.ir(&sty);
                            let l = self.as_local(cx, a, ty, &mut b);
                            let rest = self.compile_match(cx, l, sty, vec![(pat, None, ArmBody::Rest(blk, i + 1))]);
                            return wrap(b, rest);
                        }
                    }
                }
                Stmt::Var { id, value, .. } => self.var_stmt(cx, *id, value, &mut b),
                Stmt::Assign { target, op, value, span } => self.assign_stmt(cx, target, *op, value, *span, &mut b),
                Stmt::With { expr, pat, .. } => {
                    let r = self.r;
                    let wc = self.t.with_crossings.get(&expr.id).or(r.with_crossings.get(&expr.id)).cloned().unwrap_or_default();
                    if !wc.vars.is_empty() || wc.breaks || wc.continues || wc.returns {
                        let res = self.with_crossing(cx, blk, i, expr, pat.as_ref(), &wc, &mut b);
                        return wrap(b, IrExpr::Atom(res));
                    }
                    let (callee, args): (&'r Expr, Vec<&'r Expr>) = match &expr.kind {
                        ExprKind::Call(f, a) => (f, a.iter().collect()),
                        _ => (expr, vec![]),
                    };
                    let (lam_ty, ret_ty) = match self.t.with_info.get(&expr.id) {
                        Some((l, rt)) => (self.cty(cx, l), self.cty(cx, rt)),
                        None => (IrType::Erased, IrType::Erased),
                    };
                    let lam_ret = match &lam_ty {
                        IrType::Fn(_, rt) => (**rt).clone(),
                        _ => IrType::Erased,
                    };
                    let caps = self.captures_of(cx, &|f| {
                        for s in &blk.stmts[i + 1..] {
                            visit_stmt(s, f);
                        }
                        if let Some(t) = &blk.tail {
                            crate::totality::visit_expr(t, f);
                        }
                    });
                    // Evaluate the explicit arguments before building the closure.
                    let mut arg_atoms = Vec::new();
                    let mut arg_tys = Vec::new();
                    for a in &args {
                        arg_atoms.push(self.atom(cx, a, &mut b));
                        arg_tys.push(self.ety(cx, a));
                    }
                    let (lam_params, pat_ty) = match self.t.with_info.get(&expr.id).map(|(l, _)| self.conc(cx, l)) {
                        Some(Ty::Fn(ps, ..)) if pat.is_some() => {
                            let pt = ps.first().cloned().unwrap_or(Ty::Error);
                            (vec![(None, self.ir(&pt))], pt)
                        }
                        _ => (vec![], Ty::Error),
                    };
                    let (fid, cap_atoms) = self.lift(cx, FnKind::Lambda, "with", &caps, lam_params, lam_ret, expr.span, |s, c, ps, _| match pat {
                        Some(p) => s.compile_match(c, ps[0], pat_ty, vec![(p, None, ArmBody::Rest(blk, i + 1))]),
                        None => s.block_tail(c, blk, i + 1),
                    });
                    let clo = self.bind_rhs(cx, IrRhs::MakeClosure { func: fid, captures: cap_atoms }, lam_ty.clone(), &mut b);
                    arg_atoms.push(clo);
                    arg_tys.push(lam_ty);
                    let res = self.call_resolved(cx, callee, arg_atoms, arg_tys, ret_ty, expr.span, &mut b);
                    self.evidence_last(cx, expr.id, &res, &mut b);
                    return wrap(b, IrExpr::Atom(res));
                }
                Stmt::Fn(f) => self.local_fn(cx, f),
                Stmt::Expr(x) => {
                    self.atom(cx, x, &mut b);
                }
            }
        }
        match &blk.tail {
            Some(t) => {
                let tail = self.tail(cx, t);
                wrap(b, tail)
            }
            None => wrap(b, IrExpr::Atom(Atom::Unit)),
        }
    }

    fn local_fn(&mut self, cx: &mut FnCx, f: &'r FnDecl) {
        let caps = self.captures_of(cx, &|v| {
            for c in &f.contracts {
                crate::totality::visit_expr(&c.expr, v);
            }
            crate::totality::visit_block(&f.body, v);
        });
        if self.t.local_schemes.contains_key(&f.id) {
            // Generalized: each use picks (and lifts) its own instance.
            self.poly_decls.insert(f.id, f);
            self.poly_tokens += 1;
            cx.env.insert(f.id, Bind::PolyLocalFn { captures: caps, token: self.poly_tokens });
            cx.fn_keys.push(f.id);
            return;
        }
        let fid = self.lift_local_fn(cx, f, &caps);
        cx.env.insert(f.id, Bind::LocalFn { func: fid, captures: caps });
        cx.fn_keys.push(f.id);
    }

    /// Lift local `fn` `f` at the types `cx.mono` gives it.
    fn lift_local_fn(&mut self, cx: &mut FnCx, f: &'r FnDecl, caps: &[NodeId]) -> FnId {
        let (ptys, ret) = match self.t.binder_types.get(&f.id).map(|t| self.conc(cx, t)) {
            Some(Ty::Fn(ps, r, _)) => (ps.iter().map(|x| self.ir(x)).collect::<Vec<_>>(), self.ir(&r)),
            _ => (f.params.iter().map(|_| IrType::Erased).collect(), IrType::Erased),
        };
        let params: Vec<(Option<NodeId>, IrType)> = f.params.iter().zip(&ptys).map(|(p, t)| (Some(p.id), t.clone())).collect();
        let caps2 = caps.to_vec();
        let fid_slot = FnId(self.prog.functions.len() as u32);
        // The binding is visible inside its own body (recursion) and after it.
        let outer = cx.env.insert(f.id, Bind::LocalFn { func: fid_slot, captures: caps.to_vec() });
        cx.fn_keys.push(f.id);
        let (fid, _) = self.lift(cx, FnKind::Local, &f.name, caps, params, ret.clone(), f.span, move |s, c, plocals, fid| {
            c.env.insert(f.id, Bind::LocalFn { func: fid, captures: caps2.clone() });
            c.fn_keys.push(f.id);
            c.measure = None;
            let ps: Vec<(LocalId, IrType)> = plocals.iter().copied().zip(ptys.iter().cloned()).collect();
            s.fn_body(c, f, plocals, &ps, &ret, RecTarget::Local(f.id), None, &caps2)
        });
        debug_assert_eq!(fid, fid_slot);
        match outer {
            Some(b) => cx.env.insert(f.id, b),
            None => cx.env.remove(&f.id),
        };
        fid
    }

    /// The instance of generalized local `fn` `b` used by expression `use_id`.
    fn poly_instance(&mut self, cx: &mut FnCx, b: NodeId, token: u32, captures: &[NodeId], use_id: NodeId) -> FnId {
        let f = self.poly_decls[&b];
        let gens = self.t.local_schemes.get(&b).cloned().unwrap_or_default();
        let args: Vec<Ty> = match self.t.local_insts.get(&use_id) {
            Some(a) => a.iter().map(|t| self.conc(cx, t)).collect(),
            None => gens.iter().map(|v| self.conc(cx, &Ty::Var(*v))).collect(),
        };
        let key = (token, format!("{:?}", args));
        if let Some(fid) = self.poly_insts.get(&key) {
            return *fid;
        }
        let saved: Vec<(u32, Option<Ty>)> = gens.iter().zip(&args).map(|(v, a)| (*v, cx.mono.insert((false, *v), a.clone()))).collect();
        let fid = self.lift_local_fn(cx, f, captures);
        for (v, old) in saved {
            match old {
                Some(t) => cx.mono.insert((false, v), t),
                None => cx.mono.remove(&(false, v)),
            };
        }
        self.poly_insts.insert(key, fid);
        fid
    }

    fn atom(&mut self, cx: &mut FnCx, e: &'r Expr, b: &mut Binds) -> Atom {
        let r = self.r;
        match &e.kind {
            ExprKind::Int(n) => self.literal(cx, e, Atom::Int(*n), b),
            ExprKind::BigInt(_) => unreachable!("an out-of-range integer literal reached lowering; the checker rejects it"),
            ExprKind::Float(x) => self.literal(cx, e, Atom::Float(*x), b),
            ExprKind::Str(s) => Atom::Str(s.clone()),
            ExprKind::Bool(v) => Atom::Bool(*v),
            ExprKind::Unit => Atom::Unit,
            ExprKind::Var(_) | ExprKind::Ctor(_) => self.var_ref(cx, e, b),
            ExprKind::If(..) | ExprKind::Match(..) | ExprKind::Block(_) | ExprKind::Binary(BinOp::And | BinOp::Or, ..) | ExprKind::Hole(_) => {
                let ty = self.ety(cx, e);
                let t = self.tail(cx, e);
                self.bind_expr(cx, t, ty, b)
            }
            ExprKind::Ascribe(x, _) => self.atom(cx, x, b),
            ExprKind::Call(..) | ExprKind::Binary(BinOp::Pipe, ..) => {
                if let Some(a) = self.special_call(cx, e, b) {
                    self.evidence_last(cx, e.id, &a, b);
                    return a;
                }
                let (callee, args) = e.call_parts().unwrap();
                let mut atoms = Vec::new();
                let mut tys = Vec::new();
                let callee_is_name = matches!(callee.kind, ExprKind::Var(_) | ExprKind::Ctor(_));
                let pre_callee = if callee_is_name { None } else { Some(self.atom(cx, callee, b)) };
                for a in &args {
                    atoms.push(self.atom(cx, a, b));
                    tys.push(self.ety(cx, a));
                }
                let ret = self.ety(cx, e);
                let res = match pre_callee {
                    Some(c) => self.bind_rhs(cx, IrRhs::CallIndirect { callee: c, args: atoms }, ret, b),
                    None => self.call_resolved(cx, callee, atoms, tys, ret, e.span, b),
                };
                self.evidence_last(cx, e.id, &res, b);
                res
            }
            ExprKind::Binary(BinOp::Mod, l, rhs) => {
                let x = self.atom(cx, l, b);
                let y = self.atom(cx, rhs, b);
                let lt = self.ety(cx, l);
                let ret = self.ety(cx, e);
                self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::FloorMod, args: vec![x, y], arg_types: vec![lt.clone(), lt] }, ret, b)
            }
            ExprKind::Binary(op, l, rhs) => {
                let x = self.atom(cx, l, b);
                let y = self.atom(cx, rhs, b);
                let lt = self.ety(cx, l);
                let ret = self.ety(cx, e);
                match self.t.insts.get(&e.id).cloned() {
                    Some(inst) => match inst.target {
                        Target::Compare(_) => {
                            if let Some(a) = self.core_compare(cx, *op, &x, &y, l, e.span, b) {
                                return a;
                            }
                            let cmp = match op {
                                BinOp::Eq => CmpOp::Eq,
                                BinOp::Ne => CmpOp::Ne,
                                BinOp::Lt => CmpOp::Lt,
                                BinOp::Le => CmpOp::Le,
                                BinOp::Gt => CmpOp::Gt,
                                _ => CmpOp::Ge,
                            };
                            self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::Compare(cmp), args: vec![x, y], arg_types: vec![lt.clone(), lt] }, IrType::Bool, b)
                        }
                        Target::Value(ValueRef::Method(tr, i)) => {
                            let rhs = self.method_call(cx, tr, i, &inst.ty, vec![x, y], vec![lt.clone(), lt]);
                            self.bind_rhs(cx, rhs, ret, b)
                        }
                        _ => Atom::Unit,
                    },
                    None => Atom::Unit,
                }
            }
            ExprKind::Unary(UnOp::Neg, x) => {
                // Fold `-literal` at the literal's own type.
                if !self.t.insts.contains_key(&x.id) {
                    match &x.kind {
                        ExprKind::Int(n) => return Atom::Int(n.wrapping_neg()),
                        ExprKind::Float(f) => return Atom::Float(-f),
                        _ => {}
                    }
                }
                let a = self.atom(cx, x, b);
                let ty = self.ety(cx, x);
                match self.t.insts.get(&e.id).cloned() {
                    Some(Inst { target: Target::Value(ValueRef::Method(tr, i)), ty: ity }) => {
                        let rhs = self.method_call(cx, tr, i, &ity, vec![a], vec![ty.clone()]);
                        self.bind_rhs(cx, rhs, ty, b)
                    }
                    _ => a,
                }
            }
            ExprKind::Unary(UnOp::Not, x) => {
                let a = self.atom(cx, x, b);
                self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::Compare(CmpOp::Eq), args: vec![a, Atom::Bool(false)], arg_types: vec![IrType::Bool, IrType::Bool] }, IrType::Bool, b)
            }
            ExprKind::Field(base, name, _) => {
                let a = self.atom(cx, base, b);
                let bt = self.ety_surface(cx, base);
                let field = match &bt {
                    Ty::Tuple(_) => Field::Index(name.parse().unwrap_or(0)),
                    Ty::Con(TyCon::Adt(_), _) => match self.field_step(&bt, name).0 {
                        PlaceStep::CtorField { index, .. } => Field::Ctor(index),
                        _ => Field::Label(name.clone()),
                    },
                    _ => Field::Label(name.clone()),
                };
                let ty = self.ety(cx, e);
                self.bind_rhs(cx, IrRhs::FieldGet { base: a, field }, ty, b)
            }
            ExprKind::Index(base, idx) => {
                if !matches!(self.ety_surface(cx, base), Ty::Con(TyCon::Array, _) | Ty::Error) {
                    return self.index_read(cx, e, base, idx, b);
                }
                let x = self.atom(cx, base, b);
                let i = self.atom(cx, idx, b);
                let at = self.ety(cx, base);
                let ty = self.ety(cx, e);
                self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::ArrayGet, args: vec![x, i], arg_types: vec![at, IrType::Int] }, ty, b)
            }
            ExprKind::Lambda(params, body) => {
                let caps = self.captures_of(cx, &|v| crate::totality::visit_block(body, v));
                let fty = self.ety(cx, e);
                let (ptys, ret) = match &fty {
                    IrType::Fn(ps, rt) => (ps.clone(), (**rt).clone()),
                    _ => (params.iter().map(|_| IrType::Erased).collect(), IrType::Erased),
                };
                let ps: Vec<(Option<NodeId>, IrType)> = params.iter().zip(ptys).map(|(p, t)| (Some(p.id), t)).collect();
                let ret2 = ret.clone();
                let (fid, cap_atoms) = self.lift(cx, FnKind::Lambda, "lambda", &caps, ps, ret, e.span, |s, c, _, _| s.with_param_pats(c, params, Box::new(move |s2: &mut Lowerer<'r>, c2: &mut FnCx| s2.fn_block(c2, body, ret2))));
                self.bind_rhs(cx, IrRhs::MakeClosure { func: fid, captures: cap_atoms }, fty, b)
            }
            ExprKind::Handle(body, h) => self.handle(cx, e, body, h, b),
            ExprKind::Record(fields) => {
                let mut fs: Vec<(String, Atom)> = fields.iter().map(|f| (f.name.clone(), self.atom(cx, &f.value, b))).collect();
                fs.sort_by(|a, b| a.0.cmp(&b.0));
                let ty = self.ety(cx, e);
                self.bind_rhs(cx, IrRhs::Record(fs), ty, b)
            }
            ExprKind::RecordUpdate(base, fields) => {
                let a = self.atom(cx, base, b);
                let mut fs: Vec<(String, Atom)> = fields.iter().map(|f| (f.name.clone(), self.atom(cx, &f.value, b))).collect();
                fs.sort_by(|a, b| a.0.cmp(&b.0));
                let ty = self.ety(cx, e);
                self.bind_rhs(cx, IrRhs::RecordUpdate { base: a, fields: fs }, ty, b)
            }
            ExprKind::Array(items) => {
                let xs = items.iter().map(|x| self.atom(cx, x, b)).collect();
                let ty = self.ety(cx, e);
                self.bind_rhs(cx, IrRhs::ArrayLit(xs), ty, b)
            }
            ExprKind::Tuple(items) => {
                let xs = items.iter().map(|x| self.atom(cx, x, b)).collect();
                let ty = self.ety(cx, e);
                self.bind_rhs(cx, IrRhs::Tuple(xs), ty, b)
            }
            ExprKind::Assert(x) => {
                let a = self.atom(cx, x, b);
                let msg = format!("assertion failed: {}", crate::fmt::expr_to_string(x));
                self.check(cx, ContractKind::Assert, a, msg, e.span, b);
                Atom::Unit
            }
            ExprKind::Interp(parts) => self.interp(cx, parts, b),
            ExprKind::For { pat, iter, body } => self.for_loop(cx, e, pat, iter, body, b),
            ExprKind::While { cond, body } => self.while_loop(cx, cond, body, b),
            ExprKind::Break | ExprKind::Continue => {
                self.emit_loop_exit(cx, matches!(e.kind, ExprKind::Break), b);
                Atom::Unit
            }
            ExprKind::Return(x) => {
                let v = match x {
                    Some(x) => self.atom(cx, x, b),
                    None => Atom::Unit,
                };
                self.emit_return(cx, v, b);
                Atom::Unit
            }
            ExprKind::Try(x) => self.try_expr(cx, e, x, b),
            ExprKind::Placeholder => Atom::Unit,
            ExprKind::StructLit { base, fields, .. } => self.struct_lit(cx, e, base.as_deref(), fields, b),
            ExprKind::Dict(entries) => self.dict_lit(cx, e, entries, b),
            ExprKind::Resume(args) => {
                let k = match r.resume_of.get(&e.id).and_then(|id| cx.env.get(id)) {
                    Some(Bind::Local(l, _)) => Atom::Local(*l),
                    _ => Atom::Unit,
                };
                let mut xs: Vec<Atom> = args.iter().map(|x| self.atom(cx, x, b)).collect();
                // `resume()` is `resume(())`.
                if xs.is_empty() {
                    xs.push(Atom::Unit);
                }
                // C1: pass the clause's current state on to the continuation.
                if let Some(st) = r.resume_of.get(&e.id).and_then(|k| self.resume_state.get(k)) {
                    match cx.env.get(st) {
                        Some(Bind::Local(l, _)) => xs.push(Atom::Local(*l)),
                        _ => xs.push(Atom::Unit),
                    }
                }
                let ty = self.ety(cx, e);
                self.bind_rhs(cx, IrRhs::Resume { k, args: xs }, ty, b)
            }
        }
    }

    // -----------------------------------------------------------------------
    // Names and calls

    fn var_ref(&mut self, cx: &mut FnCx, e: &'r Expr, b: &mut Binds) -> Atom {
        let r = self.r;
        match r.res.get(&e.id).copied() {
            Some(Res::Local(RLocal(id))) if r.clause_op.contains_key(&id) => self.resume_value(cx, e, id, b),
            Some(Res::Local(RLocal(id))) => match cx.env.get(&id).cloned() {
                Some(Bind::Local(..) | Bind::Cell { .. }) => self.read_binder(cx, id, b),
                Some(Bind::LocalFn { func, captures }) => {
                    let caps = self.capture_atoms(cx, &captures);
                    let ty = self.ety(cx, e);
                    self.bind_rhs(cx, IrRhs::MakeClosure { func, captures: caps }, ty, b)
                }
                Some(Bind::PolyLocalFn { captures, token }) => {
                    let func = self.poly_instance(cx, id, token, &captures, e.id);
                    let caps = self.capture_atoms(cx, &captures);
                    let ty = self.ety(cx, e);
                    self.bind_rhs(cx, IrRhs::MakeClosure { func, captures: caps }, ty, b)
                }
                None => Atom::Unit,
            },
            Some(Res::Value(v)) => {
                let ty = self.ety(cx, e);
                let inst = self.t.insts.get(&e.id).map(|i| i.ty.clone()).unwrap_or(Ty::Error);
                match v {
                    ValueRef::Def(d) if r.def(d).kind == DefKind::Let => Atom::Global(self.global(d)),
                    ValueRef::Def(d) => {
                        let args = self.inst_args(cx, d, &inst);
                        let fid = self.instance(d, args);
                        self.bind_rhs(cx, IrRhs::MakeClosure { func: fid, captures: vec![] }, ty, b)
                    }
                    ValueRef::Ctor(c) => {
                        let (tyidx, tag, nfields) = self.ctor_info(c);
                        if nfields == 0 {
                            self.bind_rhs(cx, IrRhs::Construct { ty: tyidx, tag, args: vec![] }, ty, b)
                        } else {
                            let f = self.wrapper_for(cx, v, &inst, &ty);
                            self.bind_rhs(cx, IrRhs::MakeClosure { func: f, captures: vec![] }, ty, b)
                        }
                    }
                    _ => {
                        let f = self.wrapper_for(cx, v, &inst, &ty);
                        self.bind_rhs(cx, IrRhs::MakeClosure { func: f, captures: vec![] }, ty, b)
                    }
                }
            }
            None => Atom::Unit,
        }
    }

    fn capture_atoms(&self, cx: &FnCx, ids: &[NodeId]) -> Vec<Atom> {
        ids.iter()
            .map(|id| match cx.env.get(id) {
                Some(Bind::Local(l, _)) => Atom::Local(*l),
                _ => Atom::Unit,
            })
            .collect()
    }

    fn ctor_info(&self, c: CtorId) -> (TypeIdx, u32, usize) {
        let ci = self.r.ctor(c);
        (self.type_map[&ci.type_id], ci.tag as u32, ci.fields.len())
    }

    /// Call a named callee with evaluated arguments.
    #[allow(clippy::too_many_arguments)]
    fn call_resolved(&mut self, cx: &mut FnCx, callee: &'r Expr, args: Vec<Atom>, arg_tys: Vec<IrType>, ret: IrType, span: Span, b: &mut Binds) -> Atom {
        let r = self.r;
        match r.res.get(&callee.id).copied() {
            Some(Res::Local(RLocal(id))) => match cx.env.get(&id).cloned() {
                Some(Bind::LocalFn { func, captures }) => {
                    let mut all = self.capture_atoms(cx, &captures);
                    all.extend(args.iter().cloned());
                    self.decreases_check(cx, RecTarget::Local(id), &args, b);
                    self.bind_rhs(cx, IrRhs::CallDirect { func, args: all }, ret, b)
                }
                Some(Bind::PolyLocalFn { captures, token }) => {
                    let func = self.poly_instance(cx, id, token, &captures, callee.id);
                    let mut all = self.capture_atoms(cx, &captures);
                    all.extend(args.iter().cloned());
                    self.bind_rhs(cx, IrRhs::CallDirect { func, args: all }, ret, b)
                }
                Some(Bind::Local(..) | Bind::Cell { .. }) => {
                    let f = self.read_binder(cx, id, b);
                    self.bind_rhs(cx, IrRhs::CallIndirect { callee: f, args }, ret, b)
                }
                None => Atom::Unit,
            },
            Some(Res::Value(v)) => self.call_value(cx, callee, v, args, arg_tys, ret, span, b),
            None => Atom::Unit,
        }
    }

    /// Call value `v` named by `callee` (whose instantiation the checker
    /// recorded) with evaluated arguments.
    #[allow(clippy::too_many_arguments)]
    fn call_value(&mut self, cx: &mut FnCx, callee: &'r Expr, v: ValueRef, args: Vec<Atom>, arg_tys: Vec<IrType>, ret: IrType, span: Span, b: &mut Binds) -> Atom {
        let r = self.r;
        let inst = self.t.insts.get(&callee.id).map(|i| i.ty.clone()).unwrap_or(Ty::Error);
        // A head-type `std` call (`map` on a `List`) runs the
        // variant the checker selected (`list::map`).
        let v = match self.t.insts.get(&callee.id).map(|i| i.target) {
            Some(Target::Value(t)) => t,
            _ => v,
        };
        match v {
            ValueRef::Def(d) if r.def(d).kind == DefKind::Let => {
                let g = self.global(d);
                self.bind_rhs(cx, IrRhs::CallIndirect { callee: Atom::Global(g), args }, ret, b)
            }
            ValueRef::Def(d) => {
                let targs = self.inst_args(cx, d, &inst);
                let fid = self.instance(d, targs);
                self.decreases_check(cx, RecTarget::Def(d), &args, b);
                self.bind_rhs(cx, IrRhs::CallDirect { func: fid, args }, ret, b)
            }
            ValueRef::Ctor(c) => {
                let (ty, tag, _) = self.ctor_info(c);
                self.bind_rhs(cx, IrRhs::Construct { ty, tag, args }, ret, b)
            }
            ValueRef::Op(o) => {
                let op = r.op(o);
                let eff = self.effect_map[&op.effect];
                let effect_args = self.op_effect_args(cx, o, &inst);
                self.bind_rhs(cx, IrRhs::Perform { effect: eff, op: op.index as u32, args, effect_args, target: None }, ret, b)
            }
            ValueRef::Builtin(bi) if matches!(r.builtins[bi.index()].name, "open_read_dir" | "open_write_dir") && args.len() == 2 => {
                // `match open(path) { Ok(dir) => k(dir), Err(e) => throw(e) }`:
                // a directory that cannot be opened throws its `IoError`.
                let op = builtin_op(r.builtins[bi.index()].name, r.builtins[bi.index()].module);
                let (Some(rtid), Some(etid)) = (self.std_tid("Result"), self.std_tid("IoError")) else { return Atom::Unit };
                let ridx = self.type_map[&rtid];
                let io_ty = IrType::Adt(self.type_map[&etid], vec![]);
                let res_ty = IrType::Adt(ridx, vec![IrType::Erased, io_ty.clone()]);
                let opened = self.bind_rhs(cx, IrRhs::Builtin { op, args: vec![args[0].clone()], arg_types: vec![IrType::String] }, res_ty.clone(), b);
                let l = self.as_local(cx, opened, res_ty.clone(), b);
                let throw_eff = r.effects.iter().find(|ef| ef.name == "Throw" && r.modules[ef.module].is_std()).map(|ef| ef.id);
                let Some(teff) = throw_eff.and_then(|t| self.effect_map.get(&t).copied()) else { return Atom::Unit };
                let (dv, ev) = (cx.fresh(), cx.fresh());
                let mut okb = Vec::new();
                let called = self.bind_rhs(cx, IrRhs::CallIndirect { callee: args[1].clone(), args: vec![Atom::Local(dv)] }, ret.clone(), &mut okb);
                let mut errb = Vec::new();
                let thrown = self.bind_rhs(cx, IrRhs::Perform { effect: teff, op: 0, args: vec![Atom::Local(ev)], effect_args: vec![io_ty.clone()], target: None }, ret.clone(), &mut errb);
                let sw = IrExpr::Switch {
                    scrut: Atom::Local(l),
                    ty: res_ty,
                    arms: vec![
                        SwitchArm { pat: SwitchPat::Ctor { ty: ridx, tag: 0 }, bindings: vec![(dv, IrType::Erased)], body: wrap(okb, IrExpr::Atom(called)) },
                        SwitchArm { pat: SwitchPat::Ctor { ty: ridx, tag: 1 }, bindings: vec![(ev, io_ty)], body: wrap(errb, IrExpr::Atom(thrown)) },
                    ],
                    default: None,
                };
                self.bind_expr(cx, sw, ret, b)
            }
            ValueRef::Builtin(bi) => {
                if let Some(f) = self.core_builtin(cx, bi, &inst, span) {
                    return self.bind_rhs(cx, IrRhs::CallDirect { func: f, args }, ret, b);
                }
                let op = builtin_op(r.builtins[bi.index()].name, r.builtins[bi.index()].module);
                self.bind_rhs(cx, IrRhs::Builtin { op, args, arg_types: arg_tys }, ret, b)
            }
            ValueRef::Method(tr, i) => {
                let rhs = self.method_call(cx, tr, i, &inst, args, arg_tys);
                self.bind_rhs(cx, rhs, ret, b)
            }
        }
    }

    fn decreases_check(&mut self, cx: &mut FnCx, target: RecTarget, args: &[Atom], b: &mut Binds) {
        let Some(m) = cx.measure.clone() else { return };
        if m.target != target {
            return;
        }
        let Some(Bind::Local(cur, _)) = cx.env.get(&m.key).cloned() else { return };
        let mut margs = self.capture_atoms(cx, &m.captures);
        margs.extend(args.iter().cloned());
        let m2 = self.bind_rhs(cx, IrRhs::CallDirect { func: m.func, args: margs }, IrType::Int, b);
        let nonneg = self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::Compare(CmpOp::Ge), args: vec![m2.clone(), Atom::Int(0)], arg_types: vec![IrType::Int, IrType::Int] }, IrType::Bool, b);
        self.check(cx, ContractKind::Decreases, nonneg, format!("{} (measure became negative)", m.message), m.blame, b);
        let smaller = self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::Compare(CmpOp::Lt), args: vec![m2, Atom::Local(cur)], arg_types: vec![IrType::Int, IrType::Int] }, IrType::Bool, b);
        self.check(cx, ContractKind::Decreases, smaller, m.message.clone(), m.blame, b);
    }

    /// Instantiation of a trait method's own type variables at a use (they
    /// follow the impl head's variables in an impl method's scheme).
    fn method_extra_args(&self, cx: &FnCx, tr: TraitId, i: u32, inst: &Ty) -> Vec<Ty> {
        let Some(sc) = self.t.method_schemes.get(&(tr, i)) else { return vec![] };
        let cty = self.conc(cx, inst);
        let mut out = Vec::new();
        match_gen(&sc.ty, &cty, &mut out);
        (1..sc.kinds.len())
            .map(|j| match sc.kinds[j] {
                Kind::RecordRow | Kind::EffectRow => Ty::RowEmpty,
                Kind::Type => out.get(j).cloned().flatten().filter(|t| !matches!(t, Ty::RowEmpty | Ty::RowExt(..))).unwrap_or(Ty::unit()),
            })
            .collect()
    }

    /// The type a trait method is used at (the trait's parameter).
    fn method_self_ty(&self, cx: &FnCx, tr: TraitId, i: u32, inst: &Ty) -> Ty {
        let cty = self.conc(cx, inst);
        match self.t.method_schemes.get(&(tr, i)) {
            Some(sc) => {
                let mut out = Vec::new();
                match_gen(&sc.ty, &cty, &mut out);
                out.first().cloned().flatten().unwrap_or(Ty::unit())
            }
            None => Ty::unit(),
        }
    }

    /// A numeric literal: itself at its own type, otherwise its recorded
    /// `from_int`/`from_float` conversion (folded for `Float`, an impl call
    /// for a user type such as `Dual`).
    fn literal(&mut self, cx: &mut FnCx, e: &'r Expr, lit: Atom, b: &mut Binds) -> Atom {
        let Some(Inst { target: Target::Value(ValueRef::Method(tr, i)), ty }) = self.t.insts.get(&e.id).cloned() else { return lit };
        let self_ty = self.method_self_ty(cx, tr, i, &ty);
        match (&lit, &self_ty) {
            (Atom::Int(n), Ty::Con(TyCon::Float, _)) => return Atom::Float(*n as f64),
            (_, Ty::Con(TyCon::Int | TyCon::Float, _)) => return lit,
            _ => {}
        }
        let (lit_ty, ret) = (if matches!(lit, Atom::Float(_)) { IrType::Float } else { IrType::Int }, self.ety(cx, e));
        let rhs = self.method_call(cx, tr, i, &ty, vec![lit], vec![lit_ty]);
        self.bind_rhs(cx, rhs, ret, b)
    }

    /// Report that a use of a derived core trait can't run because a type
    /// inside it has a hand-written impl the structural runtime can't call.
    fn core_override_unsupported(&mut self, d: DefId, span: Span, what: &str) {
        self.diags.push(
            Diagnostic::error("E_UNSUPPORTED_RUNTIME", self.r.def(d).source, span, format!("{} type-checks in Ker v0.2a, but running it is not supported yet (the evaluator support lands in Wave 3).", what))
                .with_hint("Hand-written `Eq`/`Ord`/`Show` impls run when the value itself is compared or shown; inside a container or a built-in collection they need Wave 3. Use `ker check` for now."),
        );
    }

    /// `==`, `!=`, `<`, ... at a type whose owner wrote `impl Eq` / `impl
    /// Ord`: call that impl (`<` is `cmp(x, y) == Less`, `<=` is
    /// `cmp(x, y) != Greater`, ...). `None` means the derived structural
    /// comparison applies.
    #[allow(clippy::too_many_arguments)]
    fn core_compare(&mut self, cx: &mut FnCx, op: BinOp, x: &Atom, y: &Atom, l: &Expr, span: Span, b: &mut Binds) -> Option<Atom> {
        let r = self.r;
        let is_eq = matches!(op, BinOp::Eq | BinOp::Ne);
        let tr = r.trait_named(if is_eq { "Eq" } else { "Ord" })?;
        let lt_s = self.ety_surface(cx, l);
        let lt = self.ety(cx, l);
        if !matches!(self.t.instance_for(r, tr, &lt_s), Some(Instance::Impl(..))) {
            let ct = if is_eq { CoreTrait::Eq } else { CoreTrait::Ord };
            if self.t.mentions_core_override(r, tr, &lt_s, true) && !self.register_core_impls(tr, ct, &lt_s) {
                let what = if is_eq { "Comparing values that contain a type with a hand-written `Eq` impl" } else { "Ordering values that contain a type with a hand-written `Ord` impl" };
                self.core_override_unsupported(cx.def, span, what);
            }
            return None;
        }
        let ord = match r.lookup_type(r.std_module, &Path::simple("Ordering", Span::DUMMY)) {
            Some(crate::resolve::TypeRef::Type(tid)) => Ty::Con(TyCon::Adt(tid), vec![]),
            _ => return None,
        };
        let ret = if is_eq { Ty::bool() } else { ord.clone() };
        let fty = Ty::Fn(vec![lt_s.clone(), lt_s], Box::new(ret.clone()), Box::new(Ty::RowEmpty));
        let rhs = self.method_call(cx, tr, 0, &fty, vec![x.clone(), y.clone()], vec![lt.clone(), lt]);
        let ret_ir = self.cty(cx, &ret);
        let res = self.bind_rhs(cx, rhs, ret_ir.clone(), b);
        let (want, cmp) = match op {
            BinOp::Eq => return Some(res),
            BinOp::Ne => return Some(self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::Compare(CmpOp::Eq), args: vec![res, Atom::Bool(false)], arg_types: vec![IrType::Bool, IrType::Bool] }, IrType::Bool, b)),
            BinOp::Lt => ("Less", CmpOp::Eq),
            BinOp::Gt => ("Greater", CmpOp::Eq),
            BinOp::Le => ("Greater", CmpOp::Ne),
            _ => ("Less", CmpOp::Ne),
        };
        let Some(ValueRef::Ctor(c)) = r.lookup_value(r.std_module, &Path::simple(want, Span::DUMMY)) else { return None };
        let (ty, tag, _) = self.ctor_info(c);
        let k = self.bind_rhs(cx, IrRhs::Construct { ty, tag, args: vec![] }, ret_ir.clone(), b);
        Some(self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::Compare(cmp), args: vec![res, k], arg_types: vec![ret_ir.clone(), ret_ir] }, IrType::Bool, b))
    }

    /// `show(x)` where `x`'s type has a hand-written `impl Show`: the impl's
    /// function (called instead of the builtin). Any other builtin bounded
    /// by `Eq`/`Ord`/`Show` (maps, sorting, ...) at a type that mentions
    /// such an impl is reported as not runnable yet.
    fn core_builtin(&mut self, cx: &FnCx, bi: crate::resolve::BuiltinId, inst: &Ty, span: Span) -> Option<FnId> {
        let r = self.r;
        let bf = &r.builtins[bi.index()];
        if bf.bounds.is_empty() {
            return None;
        }
        let cinst = self.conc(cx, inst);
        // `show(x)` / `cmp(x, y)` where `x`'s type has a hand-written `Show`
        // / `Ord` impl: call it. With such impls only nested inside `x`, the
        // builtin runs and calls them through the registered core impls.
        for (bname, trn, ct) in [("show", "Show", CoreTrait::Show), ("cmp", "Ord", CoreTrait::Ord)] {
            if bf.name != bname || bf.module.is_some() {
                continue;
            }
            let (Some(tr), Ty::Fn(ps, ..)) = (r.trait_named(trn), &cinst) else { continue };
            let Some(p) = ps.first() else { continue };
            if let Some(Instance::Impl(imp, iargs)) = self.t.instance_for(r, tr, p) {
                if let Some((_, md)) = r.impls[imp.index()].methods.iter().find(|(n, _)| n == bname) {
                    return Some(self.instance(*md, iargs));
                }
            }
            if !self.t.mentions_core_override(r, tr, p, false) || self.register_core_impls(tr, ct, p) {
                return None;
            }
        }
        for (trn, _) in bf.bounds {
            let Some(tr) = r.trait_named(trn) else { continue };
            if r.trait_(tr).structural && self.t.mentions_core_override(r, tr, &cinst, false) {
                self.core_override_unsupported(cx.def, span, "This built-in, at a type with a hand-written core-trait impl,");
                break;
            }
        }
        None
    }

    fn method_call(&mut self, cx: &FnCx, tr: TraitId, i: u32, inst: &Ty, args: Vec<Atom>, arg_tys: Vec<IrType>) -> IrRhs {
        let r = self.r;
        let self_ty = self.method_self_ty(cx, tr, i, inst);
        let mname = r.trait_(tr).methods.get(i as usize).map(|m| m.name.clone()).unwrap_or_default();
        match self.t.instance_for(r, tr, &self_ty) {
            Some(Instance::Builtin) => {
                let tn = r.trait_(tr).name.as_str();
                // `from_int` at `Int` and `from_float` at `Float` are the
                // identity.
                let identity = matches!((tn, &self_ty), ("FromInt", Ty::Con(TyCon::Int, _)) | ("FromFloat", Ty::Con(TyCon::Float, _)));
                if identity && args.len() == 1 {
                    return IrRhs::Atom(args[0].clone());
                }
                let op = builtin_method_op(tn, &mname, &self_ty);
                IrRhs::Builtin { op, args, arg_types: arg_tys }
            }
            Some(Instance::Impl(imp, mut iargs)) => match r.impls[imp.index()].methods.iter().find(|(n, _)| *n == mname) {
                Some((_, md)) => {
                    iargs.extend(self.method_extra_args(cx, tr, i, inst));
                    let fid = self.instance(*md, iargs);
                    IrRhs::CallDirect { func: fid, args }
                }
                None => match self.default_method(cx, tr, i, inst) {
                    Some(fid) => IrRhs::CallDirect { func: fid, args },
                    None => IrRhs::Atom(Atom::Unit),
                },
            },
            None => IrRhs::Atom(Atom::Unit),
        }
    }

    /// A closure-ready function for a constructor, operation, builtin or
    /// trait method used as a value.
    fn wrapper_for(&mut self, cx: &FnCx, v: ValueRef, inst: &Ty, fty: &IrType) -> FnId {
        let r = self.r;
        let (ptys, ret) = match fty {
            IrType::Fn(ps, rt) => (ps.clone(), (**rt).clone()),
            _ => (vec![], fty.clone()),
        };
        if let ValueRef::Builtin(bi) = v {
            if let Some(f) = self.core_builtin(cx, bi, inst, Span::DUMMY) {
                return f;
            }
        }
        if let ValueRef::Method(tr, i) = v {
            let self_ty = self.method_self_ty(cx, tr, i, inst);
            if let Some(Instance::Impl(imp, mut iargs)) = self.t.instance_for(r, tr, &self_ty) {
                let mname = r.trait_(tr).methods.get(i as usize).map(|m| m.name.clone()).unwrap_or_default();
                if let Some((_, md)) = r.impls[imp.index()].methods.iter().find(|(n, _)| *n == mname) {
                    iargs.extend(self.method_extra_args(cx, tr, i, inst));
                    return self.instance(*md, iargs);
                }
                if let Some(f) = self.default_method(cx, tr, i, inst) {
                    return f;
                }
            }
        }
        let key = format!("{:?}|{}", v, fty);
        if let Some(f) = self.wrappers.get(&key) {
            return *f;
        }
        let label = match v {
            ValueRef::Ctor(c) => format!("ctor#{}", r.ctor(c).name),
            ValueRef::Op(o) => format!("op#{}.{}", r.effect(r.op(o).effect).name, r.op(o).name),
            ValueRef::Builtin(bi) => format!("builtin#{}", r.builtins[bi.index()].name),
            ValueRef::Method(tr, i) => format!("method#{}.{}", r.trait_(tr).name, r.trait_(tr).methods.get(i as usize).map(|m| m.name.as_str()).unwrap_or("?")),
            ValueRef::Def(d) => format!("def#{}", r.def(d).name),
        };
        let name = self.unique(&format!("{}<{}>", label, self.type_name(fty)));
        let fid = self.alloc_fn();
        self.wrappers.insert(key, fid);
        let mut wcx = FnCx { name: name.clone(), def: cx.def, source: cx.source, next: 0, env: HashMap::new(), mono: cx.mono.clone(), measure: None, fn_keys: Vec::new(), vars: HashSet::new(), loops: Vec::new(), ret_loop: None, escape: None, cell_keys: Vec::new() };
        let params: Vec<(LocalId, IrType)> = ptys.iter().map(|t| (wcx.fresh(), t.clone())).collect();
        let args: Vec<Atom> = params.iter().map(|(l, _)| Atom::Local(*l)).collect();
        let rhs = match v {
            ValueRef::Ctor(c) => {
                let (ty, tag, _) = self.ctor_info(c);
                IrRhs::Construct { ty, tag, args }
            }
            ValueRef::Op(o) => {
                let op = r.op(o);
                let effect_args = self.op_effect_args(cx, o, inst);
                IrRhs::Perform { effect: self.effect_map[&op.effect], op: op.index as u32, args, effect_args, target: None }
            }
            ValueRef::Builtin(bi) => IrRhs::Builtin { op: builtin_op(r.builtins[bi.index()].name, r.builtins[bi.index()].module), args, arg_types: ptys.clone() },
            ValueRef::Method(tr, i) => self.method_call(cx, tr, i, inst, args, ptys.clone()),
            ValueRef::Def(_) => IrRhs::Atom(Atom::Unit),
        };
        let res = wcx.fresh();
        let body = IrExpr::Let { var: res, ty: ret.clone(), rhs, body: Box::new(IrExpr::Atom(Atom::Local(res))) };
        let origin = Some(label);
        let span = r.def(cx.def).span;
        self.set_fn(fid, name, origin, FnKind::Lambda, vec![], params, ret, body, &wcx, span);
        fid
    }

    // -----------------------------------------------------------------------
    // Handlers

    fn handle(&mut self, cx: &mut FnCx, e: &'r Expr, body: &'r Expr, h: &'r Handler, b: &mut Binds) -> Atom {
        let r = self.r;
        let Some(info) = self.t.handlers.get(&e.id) else { return Atom::Unit };
        let result_ty = self.cty(cx, &info.result_ty);
        let body_ty = self.cty(cx, &info.body_ty);
        let body_sty = self.conc(cx, &info.body_ty);
        let state = match (&h.state, &info.state_ty) {
            (Some((_, _, init)), Some(st)) => {
                let a = self.atom(cx, init, b);
                Some((self.cty(cx, st), a))
            }
            _ => None,
        };
        let state_ty = state.as_ref().map(|(t, _)| t.clone());
        if h.state.is_some() {
            for c in &h.clauses {
                self.resume_state.insert(c.resume_id, c.state_id);
            }
        }
        let Some(eff) = info.effect else {
            // No operation clauses: run the body, then the return clause.
            let v = self.atom(cx, body, b);
            return match &h.ret {
                Some((p, rb)) => {
                    if let (Some((id, _, _)), Some((t, a))) = (&h.state, &state) {
                        let l = self.as_local(cx, a.clone(), t.clone(), b);
                        cx.env.insert(*id, Bind::Local(l, t.clone()));
                    }
                    let l = self.as_local(cx, v, body_ty.clone(), b);
                    let m = self.compile_match(cx, l, body_sty, vec![(p, None, ArmBody::Expr(rb))]);
                    self.bind_expr(cx, m, result_ty, b)
                }
                None => v,
            };
        };
        let n = self.child_name(&cx.name, "handle");
        let suffix = n.rsplit('#').next().unwrap_or("handle").to_string();
        // Body thunk.
        let caps = self.captures_of(cx, &|v| crate::totality::visit_expr(body, v));
        // A named handler's body takes its handle.
        let scoped = h.as_name.is_some() || r.effect(eff).is_cap;
        let bparams: Vec<(Option<NodeId>, IrType)> = if scoped { vec![(h.as_name.as_ref().map(|(id, _, _)| *id), IrType::Erased)] } else { vec![] };
        let (bf, bcaps) = self.lift(cx, FnKind::HandlerBody, &format!("{}.body", suffix), &caps, bparams, body_ty.clone(), body.span, |s, c, _, _| s.tail(c, body));
        // `finally`: `fn(captures [, state]) -> Unit`.
        let finally = h.finally.as_ref().map(|fin| {
            let caps = self.captures_of(cx, &|v| crate::totality::visit_expr(&fin.body, v));
            let mut params = Vec::new();
            if let (Some((id, _, _)), Some(st)) = (&h.state, &state_ty) {
                params.push((Some(*id), st.clone()));
            }
            let (f, fc) = self.lift(cx, FnKind::HandlerFinally, &format!("{}.finally", suffix), &caps, params, IrType::Unit, fin.span, |s, c, _, _| {
                let mut b = Vec::new();
                s.atom(c, &fin.body, &mut b);
                wrap(b, IrExpr::Atom(Atom::Unit))
            });
            Closure { func: f, captures: fc }
        });
        // Return clause.
        let ret = h.ret.as_ref().map(|(p, rb)| {
            let caps = self.captures_of(cx, &|v| crate::totality::visit_expr(rb, v));
            let mut params = vec![(None, body_ty.clone())];
            if let (Some((id, _, _)), Some(st)) = (&h.state, &state_ty) {
                params.push((Some(*id), st.clone()));
            }
            let bsty = body_sty.clone();
            let (f, fc) = self.lift(cx, FnKind::HandlerReturn, &format!("{}.return", suffix), &caps, params, result_ty.clone(), rb.span, move |s, c, ps, _| {
                let v = ps[0];
                s.compile_match(c, v, bsty, vec![(p, None, ArmBody::Expr(rb))])
            });
            Closure { func: f, captures: fc }
        });
        // Operation clauses, in operation order.
        let mut clauses = Vec::new();
        for (oi, o) in r.effect(eff).ops.iter().enumerate() {
            let Some(c) = h.clauses.iter().find(|c| r.clause_op.get(&c.resume_id) == Some(o)) else { continue };
            let caps = self.captures_of(cx, &|v| crate::totality::visit_expr(&c.body, v));
            let mut params: Vec<(Option<NodeId>, IrType)> = Vec::new();
            let mut psty: Vec<Ty> = Vec::new();
            for p in &c.params {
                let st = self.t.pat_types.get(&p.id).map(|t| self.conc(cx, t)).unwrap_or(Ty::Error);
                params.push((None, self.ir(&st)));
                psty.push(st);
            }
            let mut kty = match self.t.binder_types.get(&c.resume_id).map(|t| self.cty(cx, t)) {
                Some(IrType::Fn(ps, rt)) => IrType::Cont(ps, rt),
                _ => IrType::Cont(vec![IrType::Erased], Box::new(result_ty.clone())),
            };
            // The surface `resume(v)` takes only the result; in Core IR the
            // continuation also takes the clause's final state.
            if let (IrType::Cont(ps, _), Some(st)) = (&mut kty, &state_ty) {
                ps.push(st.clone());
            }
            params.push((Some(c.resume_id), kty));
            if let Some(st) = &state_ty {
                params.push((Some(c.state_id), st.clone()));
            }
            let resume = resume_kind(&c.body);
            let opname = r.op(*o).name.clone();
            let has_state = state_ty.is_some();
            let (f, fc) = self.lift(cx, FnKind::HandlerClause, &format!("{}.{}", suffix, opname), &caps, params, result_ty.clone(), c.span, move |s, lc, ps, _| {
                // State assigned only by the clause's own top-level
                // statements stays SSA (rebound); assigned anywhere deeper
                // (a branch, a loop) it is a mutable slot.
                if has_state && state_assigned_nested(&c.body, c.state_id, s.r) {
                    lc.vars.insert(c.state_id);
                }
                s.bind_params_then(lc, &c.params, ps, psty, ArmBody::Expr(&c.body))
            });
            clauses.push(OpClause { op: oi as u32, handler: Closure { func: f, captures: fc }, resume });
        }
        let effect_args: Vec<IrType> = info.effect_args.iter().map(|t| self.cty(cx, t)).collect();
        let handler = IrHandler { effect: self.effect_map[&eff], effect_args, scoped, finally, state, body: Closure { func: bf, captures: bcaps }, body_ty, ret, clauses, result_ty: result_ty.clone() };
        self.bind_rhs(cx, IrRhs::Handle(Box::new(handler)), result_ty, b)
    }

    /// Bind each pattern to the corresponding parameter, then continue.
    fn bind_params_then(&mut self, cx: &mut FnCx, pats: &'r [Pat], locals: &[LocalId], tys: Vec<Ty>, body: ArmBody<'r>) -> IrExpr {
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

    fn compile_match(&mut self, cx: &mut FnCx, scrut: LocalId, sty: Ty, arms: Vec<(&'r Pat, Option<&'r Expr>, ArmBody<'r>)>) -> IrExpr {
        let rows: Vec<MRow<'r>> = arms.iter().enumerate().map(|(i, (p, g, _))| MRow { cols: vec![Some(*p)], binds: vec![], arm: i, guard: *g }).collect();
        let occs = vec![Occ { local: scrut, ty: sty }];
        let tree = self.dtree(cx, rows, occs);
        let mut counts = vec![0usize; arms.len()];
        count_leaves(&tree, &mut counts);
        let mut states: Vec<ArmState<'r>> = Vec::new();
        for (i, (p, _, body)) in arms.into_iter().enumerate() {
            match body {
                ArmBody::Expr(e) if counts[i] > 1 && has_control_or_assign(e) => states.push(ArmState::Reuse(e)),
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
        self.emit(cx, tree, &mut states)
    }

    fn emit(&mut self, cx: &mut FnCx, tree: DTree<'r>, states: &mut Vec<ArmState<'r>>) -> IrExpr {
        match tree {
            DTree::Fail => IrExpr::Trap { message: "no match arm matched".into(), source: cx.source, span: Span::DUMMY },
            DTree::Leaf { arm, binds } => {
                for (id, l, t) in binds {
                    cx.env.insert(id, Bind::Local(l, t));
                }
                self.leaf(cx, arm, states)
            }
            DTree::Guard { arm, binds, guard, else_ } => {
                for (id, l, t) in binds {
                    cx.env.insert(id, Bind::Local(l, t));
                }
                let mut b = Vec::new();
                let g = self.atom(cx, guard, &mut b);
                let yes = self.leaf(cx, arm, states);
                let no = self.emit(cx, *else_, states);
                wrap(b, bool_switch(g, yes, no))
            }
            DTree::Project { var, ty, base, field, then } => {
                let rest = self.emit(cx, *then, states);
                IrExpr::Let { var, ty, rhs: IrRhs::FieldGet { base: Atom::Local(base), field }, body: Box::new(rest) }
            }
            DTree::Switch { scrut, ty, arms, default } => {
                let mut out = Vec::new();
                for (pat, bindings, sub) in arms {
                    let body = self.emit(cx, sub, states);
                    out.push(SwitchArm { pat, bindings, body });
                }
                let default = default.map(|d| Box::new(self.emit(cx, *d, states)));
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
                args.extend(self.capture_atoms(cx, &ps));
                let ret = self.prog.functions[func.index()].ret.clone();
                let l = cx.fresh();
                IrExpr::Let { var: l, ty: ret, rhs: IrRhs::CallDirect { func, args }, body: Box::new(IrExpr::Atom(Atom::Local(l))) }
            }
        }
    }

    fn fields_of(&self, c: CtorId, args: &[Ty]) -> Vec<Ty> {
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
                let comps: Vec<Occ> = tys.into_iter().map(|t| Occ { local: cx.fresh(), ty: t }).collect();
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
                let comps: Vec<Occ> = fields.iter().map(|(_, t)| Occ { local: cx.fresh(), ty: t.clone() }).collect();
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
                    let focc: Vec<Occ> = ftys.into_iter().map(|t| Occ { local: cx.fresh(), ty: t }).collect();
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
}

use crate::infer::Inst;

/// Nesting depth and node count of a type, counting stops after `cap` nodes.
fn ty_extent(t: &Ty, cap: usize) -> (usize, usize) {
    let mut nodes = 0usize;
    let mut depth = 0usize;
    let mut stack: Vec<(&Ty, usize)> = vec![(t, 1)];
    while let Some((t, d)) = stack.pop() {
        nodes += 1;
        depth = depth.max(d);
        if nodes > cap {
            break;
        }
        match t {
            Ty::Con(_, a) | Ty::Tuple(a) => stack.extend(a.iter().map(|x| (x, d + 1))),
            Ty::Fn(p, r, e) => {
                stack.extend(p.iter().map(|x| (x, d + 1)));
                stack.push((r, d + 1));
                stack.push((e, d + 1));
            }
            Ty::Record(r) => stack.push((r, d + 1)),
            Ty::RowExt(_, a, r) => {
                stack.extend(a.iter().map(|x| (x, d + 1)));
                stack.push((r, d));
            }
            _ => {}
        }
    }
    (depth, nodes)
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

fn bool_switch(cond: Atom, yes: IrExpr, no: IrExpr) -> IrExpr {
    IrExpr::Switch {
        scrut: cond,
        ty: IrType::Bool,
        arms: vec![SwitchArm { pat: SwitchPat::Bool(true), bindings: vec![], body: yes }, SwitchArm { pat: SwitchPat::Bool(false), bindings: vec![], body: no }],
        default: None,
    }
}

fn visit_stmt(s: &Stmt, f: &mut dyn FnMut(&Expr)) {
    let blk = Block { stmts: vec![s.clone()], tail: None, span: Span::DUMMY };
    crate::totality::visit_block(&blk, f);
}

fn builtin_op(name: &str, module: Option<&str>) -> BuiltinOp {
    use BuiltinOp::*;
    match (module, name) {
        (Some("str"), "len") => StrByteLen,
        (Some("str"), "char_len") => StrCharLen,
        (Some("str"), "chars") => StrChars,
        (Some("str"), "slice") => StrSlice,
        (Some("str"), "starts_with") => StrStartsWith,
        (Some("str"), "ends_with") => StrEndsWith,
        (Some("str"), "contains") => StrContains,
        (Some("str"), "trim") => StrTrim,
        (Some("str"), "split") => StrSplit,
        (Some("str"), "join") => StrJoin,
        (Some("prim"), "parse_int") => ParseInt,
        (Some("prim"), "parse_float") => ParseFloat,
        (Some("prim"), "set") => ArraySet,
        (_, "show") => Show,
        (None, "cmp") => TotalCmp,
        (_, "approx") => Approx,
        (_, "to_float") => ToFloat,
        (_, "to_int") => ToInt,
        (_, "quot") => IntQuot,
        (_, "rem") => IntRem,
        (_, "sqrt") => Sqrt,
        (_, "exp") => Exp,
        (_, "log") => Log,
        (_, "wrapping_add") => WrappingAdd,
        (_, "wrapping_sub") => WrappingSub,
        (_, "wrapping_mul") => WrappingMul,
        (_, "bit_xor") => BitXor,
        (_, "bit_and") => BitAnd,
        (_, "bit_shr") => BitShr,
        (_, "bit_shl") => BitShl,
        (_, "debug_trace") => DebugTrace,
        (Some("fs"), "open_read_dir") => OpenReadDir,
        (Some("fs"), "open_write_dir") => OpenWriteDir,
        (_, "len") => ArrayLen,
        (_, "range") => Range,
        (_, "sum") => Sum,
        (_, "dot") => Dot,
        (_, "scale") => Scale,
        (_, "push") => ArrayPush,
        _ => Show,
    }
}

fn scalar_kind(t: &Ty) -> Option<ScalarKind> {
    Some(match t {
        Ty::Con(TyCon::I8, _) => ScalarKind::I8,
        Ty::Con(TyCon::I16, _) => ScalarKind::I16,
        Ty::Con(TyCon::I32, _) => ScalarKind::I32,
        Ty::Con(TyCon::U8, _) => ScalarKind::U8,
        Ty::Con(TyCon::U16, _) => ScalarKind::U16,
        Ty::Con(TyCon::U32, _) => ScalarKind::U32,
        Ty::Con(TyCon::U64, _) => ScalarKind::U64,
        Ty::Con(TyCon::F32, _) => ScalarKind::F32,
        _ => return None,
    })
}

fn builtin_method_op(trait_name: &str, method: &str, t: &Ty) -> BuiltinOp {
    use BuiltinOp::*;
    if let Some(k) = scalar_kind(t) {
        let op = match method {
            "add" => NumOp::Add,
            "sub" => NumOp::Sub,
            "mul" => NumOp::Mul,
            "div" => NumOp::Div,
            "neg" => NumOp::Neg,
            "from_int" => NumOp::FromInt,
            "from_float" => NumOp::FromFloat,
            "wrapping_add" => NumOp::WrappingAdd,
            "wrapping_sub" => NumOp::WrappingSub,
            "wrapping_mul" => NumOp::WrappingMul,
            "checked_add" => NumOp::CheckedAdd,
            "checked_sub" => NumOp::CheckedSub,
            "checked_mul" => NumOp::CheckedMul,
            "saturating_add" => NumOp::SaturatingAdd,
            "saturating_sub" => NumOp::SaturatingSub,
            "saturating_mul" => NumOp::SaturatingMul,
            "sqrt" => NumOp::Sqrt,
            "exp" => NumOp::Exp,
            "log" => NumOp::Log,
            _ => return Show,
        };
        let _ = trait_name;
        return Num(op, k);
    }
    let float = matches!(t, Ty::Con(TyCon::Float, _));
    match (trait_name, method) {
        ("Add", "add") => if float { FloatAdd } else { IntAdd },
        ("Sub", "sub") => if float { FloatSub } else { IntSub },
        ("Mul", "mul") => if float { FloatMul } else { IntMul },
        ("Neg", "neg") => if float { FloatNeg } else { IntNeg },
        ("Div", "div") => FloatDiv,
        ("Real", "sqrt") => Sqrt,
        ("Real", "exp") => Exp,
        ("Real", "log") => Log,
        ("FromInt", "from_int") => ToFloat,
        ("Wrapping", "wrapping_add") => WrappingAdd,
        ("Wrapping", "wrapping_sub") => WrappingSub,
        ("Wrapping", "wrapping_mul") => WrappingMul,
        ("Concat", _) => if matches!(t, Ty::Con(TyCon::Array, _)) { ArrayConcat } else { StrConcat },
        _ => Show,
    }
}

/// How an operation clause uses `resume` (syntactic and conservative).
fn resume_kind(body: &Expr) -> ResumeKind {
    let (max, stored) = resume_count(body);
    if stored || max > 1 {
        return ResumeKind::Many;
    }
    if max == 0 {
        return ResumeKind::Never;
    }
    if resume_tail(body) {
        ResumeKind::Tail
    } else {
        ResumeKind::Once
    }
}

/// (maximum resumes along any path, continuation used inside a lambda).
fn resume_count(e: &Expr) -> (usize, bool) {
    let mut stored = false;
    let n = rc_expr(e, &mut stored);
    (n, stored)
}

/// Most resumes along any path through `e` (review S6: every
/// sub-expression is walked structurally, so a `resume` inside a call
/// argument, a `with` block or a lambda is seen and classified).
fn rc_expr(e: &Expr, stored: &mut bool) -> usize {
    match &e.kind {
        ExprKind::Resume(args) => 1 + args.iter().map(|a| rc_expr(a, stored)).sum::<usize>(),
        // `resume` as a first-class value may be called any number of times.
        ExprKind::Var(p) if p.qual.is_empty() && p.name == "resume" => {
            *stored = true;
            0
        }
        // A closure that uses the continuation may be called any number of
        // times (or kept): multi-shot, wherever the closure appears.
        ExprKind::Lambda(_, b) => {
            if rc_block(b, stored) > 0 {
                *stored = true;
            }
            0
        }
        ExprKind::If(c, t, els) => rc_expr(c, stored) + rc_block(t, stored).max(els.as_ref().map(|x| rc_expr(x, stored)).unwrap_or(0)),
        // Guards run in order until one succeeds, so a path through arm `i`
        // may have run the guards of every earlier arm too.
        ExprKind::Match(s, arms) => {
            let mut guards = 0;
            let mut best = 0;
            for a in arms {
                if let Some(g) = &a.guard {
                    guards += rc_expr(g, stored);
                }
                best = best.max(guards + rc_expr(&a.body, stored));
            }
            rc_expr(s, stored) + best.max(guards)
        }
        ExprKind::Block(b) => rc_block(b, stored),
        // Inside a nested handler, code may be re-entered through that
        // handler's continuations: any use there counts as multi-shot.
        ExprKind::Handle(..) => {
            let mut inner = 0;
            crate::totality::for_each_child(e, &mut |c| {
                inner += match c {
                    crate::totality::Child::Expr(x) => rc_expr(x, stored),
                    crate::totality::Child::Block(b) => rc_block(b, stored),
                }
            });
            if inner > 0 {
                *stored = true;
            }
            0
        }
        // Everything else evaluates its children once, in order.
        _ => {
            let mut n = 0;
            crate::totality::for_each_child(e, &mut |c| {
                n += match c {
                    crate::totality::Child::Expr(x) => rc_expr(x, stored),
                    crate::totality::Child::Block(b) => rc_block(b, stored),
                }
            });
            n
        }
    }
}

fn rc_block(b: &Block, stored: &mut bool) -> usize {
    let mut n = 0;
    for (i, s) in b.stmts.iter().enumerate() {
        n += match s {
            Stmt::Let { value, .. } | Stmt::Var { value, .. } => rc_expr(value, stored),
            Stmt::Assign { target, value, .. } => {
                target
                    .segs
                    .iter()
                    .filter_map(|seg| match seg {
                        PlaceSeg::Index(i) => Some(rc_expr(i, stored)),
                        PlaceSeg::Field(..) => None,
                    })
                    .sum::<usize>()
                    + rc_expr(value, stored)
            }
            Stmt::With { expr, .. } => {
                // The rest of the block becomes a lambda handed to `expr`,
                // which may call it any number of times (or keep it): a
                // `resume` in there is a captured continuation (A6).
                let rest = Block { stmts: b.stmts[i + 1..].to_vec(), tail: b.tail.clone(), span: b.span };
                let inner = rc_expr(expr, stored);
                if rc_block(&rest, stored) > 0 {
                    *stored = true;
                }
                return n + inner;
            }
            Stmt::Expr(x) => rc_expr(x, stored),
            Stmt::Fn(f) => {
                if rc_block(&f.body, stored) > 0 {
                    *stored = true;
                }
                0
            }
        };
    }
    n + b.tail.as_ref().map(|t| rc_expr(t, stored)).unwrap_or(0)
}

fn resume_tail(e: &Expr) -> bool {
    let none = |x: &Expr| resume_count(x) == (0, false);
    match &e.kind {
        ExprKind::Resume(args) => args.iter().all(none),
        ExprKind::Block(b) => {
            let stmts_free = b.stmts.iter().all(|s| {
                let mut st = false;
                let blk = Block { stmts: vec![s.clone()], tail: None, span: Span::DUMMY };
                rc_block(&blk, &mut st) == 0 && !st
            });
            stmts_free && b.tail.as_ref().map(|t| resume_tail(t)).unwrap_or(false)
        }
        ExprKind::If(c, t, Some(els)) => none(c) && t.stmts.is_empty() && t.tail.as_ref().map(|x| resume_tail(x)).unwrap_or(false) && resume_tail(els),
        ExprKind::Match(s, arms) => none(s) && arms.iter().all(|a| a.guard.as_ref().map(|g| none(g)).unwrap_or(true) && resume_tail(&a.body)),
        _ => false,
    }
}


// ===========================================================================
// v0.2a forms (Core IR v2): mutable locals, loops, places, literals, ...

/// Is handler state `st` assigned anywhere but a top-level statement of
/// clause body `body`?
fn state_assigned_nested(body: &Expr, st: NodeId, r: &Resolved) -> bool {
    let assigns = |b: &Block| b.stmts.iter().any(|s| matches!(s, Stmt::Assign { target, .. } if r.res.get(&target.id) == Some(&Res::Local(RLocal(st)))));
    let top: Option<&Block> = match &body.kind {
        ExprKind::Block(b) => Some(b),
        _ => None,
    };
    let mut found = false;
    crate::totality::visit_expr(body, &mut |x: &Expr| {
        if let ExprKind::Block(b) | ExprKind::If(_, b, _) | ExprKind::Lambda(_, b) | ExprKind::For { body: b, .. } | ExprKind::While { body: b, .. } = &x.kind {
            if !top.is_some_and(|t| std::ptr::eq(t, b)) && assigns(b) {
                found = true;
            }
        }
    });
    found
}

/// Does `b` contain a `return` of its own function (not inside a nested
/// lambda or local `fn`)?
fn block_has_return(b: &Block) -> bool {
    fn expr(e: &Expr) -> bool {
        match &e.kind {
            ExprKind::Return(_) => true,
            ExprKind::Lambda(..) => false,
            _ => {
                let mut found = false;
                crate::totality::for_each_child(e, &mut |c| {
                    found |= match c {
                        crate::totality::Child::Expr(x) => expr(x),
                        crate::totality::Child::Block(b) => block(b),
                    }
                });
                found
            }
        }
    }
    fn block(b: &Block) -> bool {
        b.stmts.iter().any(|s| match s {
            Stmt::Let { value, .. } | Stmt::Var { value, .. } => expr(value),
            Stmt::Assign { target, value, .. } => expr(value) || target.segs.iter().any(|g| matches!(g, PlaceSeg::Index(i) if expr(i))),
            Stmt::With { expr: x, .. } => expr(x),
            Stmt::Expr(x) => expr(x),
            Stmt::Fn(_) => false,
        }) || b.tail.as_ref().is_some_and(|t| expr(t))
    }
    block(b)
}

/// Does `e` transfer control (`break`/`continue`/`return`) or assign a
/// variable? Such a match arm is inlined at each use instead of lifted
/// into a join function.
fn has_control_or_assign(e: &Expr) -> bool {
    let mut found = false;
    crate::totality::visit_expr(e, &mut |x: &Expr| {
        found |= matches!(x.kind, ExprKind::Break | ExprKind::Continue | ExprKind::Return(_));
        if let ExprKind::Block(b) | ExprKind::If(_, b, _) | ExprKind::For { body: b, .. } | ExprKind::While { body: b, .. } = &x.kind {
            found |= b.stmts.iter().any(|s| matches!(s, Stmt::Assign { .. } | Stmt::With { .. }));
        }
    });
    found
}

/// One step of an assignable place, with the types it moves between.
enum PlaceStep {
    /// `xs[i]` on an `Array`.
    ArrayIndex(Atom),
    /// `d[k]` on a `Dict` / `SortedDict` (std function names).
    DictIndex { key: Atom, get: &'static str, insert: &'static str },
    /// `.f` on a record.
    Label(String),
    /// `.0` on a tuple of `n` components.
    TupleIndex(u32, usize),
    /// `.f` on the single constructor of a nominal type: field `i` of `n`.
    CtorField { ty: TypeIdx, tag: u32, index: u32, n: usize },
}

impl<'r> Lowerer<'r> {
    fn new_loop(&mut self) -> u32 {
        self.next_loop += 1;
        self.next_loop
    }

    /// A std definition by its prelude name (`dict__get`).
    fn std_def(&self, name: &str) -> Option<DefId> {
        let r = self.r;
        match r.scopes[r.std_module].values.get(name) {
            Some(ValueRef::Def(d)) => Some(*d),
            _ => r.defs.iter().find(|d| d.is_std && d.name == name).map(|d| d.id),
        }
    }

    /// The std type named `name` (`Option`, `Result`, `Ordering`).
    fn std_tid(&self, name: &str) -> Option<TypeId> {
        let r = self.r;
        match r.lookup_type(r.std_module, &Path::simple(name, Span::DUMMY)) {
            Some(crate::resolve::TypeRef::Type(t)) => Some(t),
            _ => r.types.iter().find(|t| t.name == name && r.modules[t.module].is_std()).map(|t| t.id),
        }
    }

    /// Call std function `name` at the (concrete) function type `fty`.
    fn std_call(&mut self, cx: &mut FnCx, name: &str, fty: Ty, args: Vec<Atom>, b: &mut Binds) -> Atom {
        let ret = match &fty {
            Ty::Fn(_, r, _) => self.ir(r),
            _ => IrType::Erased,
        };
        let Some(d) = self.std_def(name) else {
            return self.bind_rhs(cx, IrRhs::Atom(Atom::Unit), ret, b);
        };
        let targs = self.inst_args(cx, d, &fty);
        let fid = self.instance(d, targs);
        self.bind_rhs(cx, IrRhs::CallDirect { func: fid, args }, ret, b)
    }

    /// The name of the std data type at the head of `t`.
    fn std_head<'a>(&'a self, t: &Ty) -> Option<&'a str> {
        let r = self.r;
        match t {
            Ty::Con(TyCon::Adt(tid), _) if r.modules[r.ty(*tid).module].is_std() => Some(r.ty(*tid).name.as_str()),
            _ => None,
        }
    }

    /// `opt` (an `Option[v]`) unwrapped, trapping with `message` on `None`.
    fn unwrap_or_trap(&mut self, cx: &mut FnCx, opt: Atom, vty: IrType, message: String, span: Span, b: &mut Binds) -> Atom {
        let Some(otid) = self.std_tid("Option") else { return opt };
        let oidx = self.type_map[&otid];
        let l = self.as_local(cx, opt, IrType::Adt(oidx, vec![vty.clone()]), b);
        let x = cx.fresh();
        let sw = IrExpr::Switch {
            scrut: Atom::Local(l),
            ty: IrType::Adt(oidx, vec![vty.clone()]),
            arms: vec![SwitchArm { pat: SwitchPat::Ctor { ty: oidx, tag: 1 }, bindings: vec![(x, vty.clone())], body: IrExpr::Atom(Atom::Local(x)) }],
            default: Some(Box::new(IrExpr::Trap { message, source: cx.source, span })),
        };
        self.bind_expr(cx, sw, vty, b)
    }

    // ---- variables ------------------------------------------------------

    /// Read binder `id` (a `var` is copied, so later assignments don't
    /// change an operand already computed).
    fn read_binder(&mut self, cx: &mut FnCx, id: NodeId, b: &mut Binds) -> Atom {
        match cx.env.get(&id).cloned() {
            Some(Bind::Local(l, t)) => {
                if cx.vars.contains(&id) {
                    self.bind_rhs(cx, IrRhs::Atom(Atom::Local(l)), t, b)
                } else {
                    Atom::Local(l)
                }
            }
            Some(Bind::Cell { key, effect, get, ty, .. }) => {
                let h = self.cell_handle(cx, key);
                self.bind_rhs(cx, IrRhs::Perform { effect, op: get, args: vec![], effect_args: vec![], target: Some(h) }, ty, b)
            }
            _ => Atom::Unit,
        }
    }

    fn cell_handle(&self, cx: &FnCx, key: NodeId) -> Atom {
        match cx.env.get(&key) {
            Some(Bind::Local(l, _)) => Atom::Local(*l),
            _ => Atom::Unit,
        }
    }

    /// Overwrite binder `id` with `v`.
    fn write_binder(&mut self, cx: &mut FnCx, id: NodeId, v: Atom, b: &mut Binds) {
        match cx.env.get(&id).cloned() {
            // A handler clause's SSA state: rebind it.
            Some(Bind::Local(_, t)) if !cx.vars.contains(&id) => {
                let l = self.as_local(cx, v, t.clone(), b);
                cx.env.insert(id, Bind::Local(l, t));
            }
            Some(Bind::Local(l, _)) => {
                self.bind_rhs(cx, IrRhs::Assign { var: l, value: v }, IrType::Unit, b);
            }
            Some(Bind::Cell { key, effect, set, .. }) => {
                let h = self.cell_handle(cx, key);
                self.bind_rhs(cx, IrRhs::Perform { effect, op: set, args: vec![v], effect_args: vec![], target: Some(h) }, IrType::Unit, b);
            }
            _ => {}
        }
    }

    fn var_stmt(&mut self, cx: &mut FnCx, id: NodeId, value: &'r Expr, b: &mut Binds) {
        let a = self.atom(cx, value, b);
        let ty = self.binder_ty(cx, id);
        // A fresh slot of its own (never an alias of the initializer's local).
        let l = cx.fresh();
        b.push((l, ty.clone(), IrRhs::Atom(a)));
        cx.env.insert(id, Bind::Local(l, ty));
        cx.vars.insert(id);
    }

    /// `x = v`, `x op= v`, `xs[i] = v`, `q[i].pos.x += dx`, `cfg.port = p`:
    /// read the path, compute the new leaf, rebuild each level bottom-up
    /// (value semantics: nothing else sharing a level sees the change) and
    /// store the root.
    fn assign_stmt(&mut self, cx: &mut FnCx, target: &'r Place, op: Option<AssignOp>, value: &'r Expr, span: Span, b: &mut Binds) {
        let r = self.r;
        let Some(Res::Local(RLocal(root))) = r.res.get(&target.id).copied() else { return };
        let root_ty = self.t.binder_types.get(&root).map(|t| self.conc(cx, t)).unwrap_or(Ty::Error);
        // Index operands first, left to right, then the value.
        let mut steps: Vec<(PlaceStep, Ty, Ty)> = Vec::new();
        let mut cur_ty = root_ty.clone();
        for seg in &target.segs {
            let (step, next) = match seg {
                PlaceSeg::Index(ix) => {
                    let k = self.atom(cx, ix, b);
                    match &cur_ty {
                        Ty::Con(TyCon::Array, a) => (PlaceStep::ArrayIndex(k), a.first().cloned().unwrap_or(Ty::Error)),
                        t => {
                            let sorted = self.std_head(t) == Some("SortedDict");
                            let v = match t {
                                Ty::Con(_, a) => a.get(1).cloned().unwrap_or(Ty::Error),
                                _ => Ty::Error,
                            };
                            let (get, insert) = if sorted { ("sorted_dict__get", "sorted_dict__insert") } else { ("dict__get", "dict__insert") };
                            (PlaceStep::DictIndex { key: k, get, insert }, v)
                        }
                    }
                }
                PlaceSeg::Field(name, _) => self.field_step(&cur_ty, name),
            };
            steps.push((step, cur_ty.clone(), next.clone()));
            cur_ty = next;
        }
        let v = self.atom(cx, value, b);
        // Read down the path.
        let mut levels: Vec<Atom> = vec![self.read_binder(cx, root, b)];
        for (i, (step, from, to)) in steps.iter().enumerate() {
            // The leaf is read only for a compound assignment.
            if i + 1 == steps.len() && op.is_none() {
                break;
            }
            let base = levels[i].clone();
            let x = self.place_get(cx, step, base, from, to, span, b);
            levels.push(x);
        }
        let leaf_ty = cur_ty.clone();
        let mut new = match op {
            None => v,
            Some(op) => {
                let cur = levels.last().cloned().unwrap_or(Atom::Unit);
                self.compound(cx, op, cur, v, &leaf_ty, b)
            }
        };
        // Rebuild bottom-up.
        for (i, (step, from, to)) in steps.iter().enumerate().rev() {
            let base = levels[i].clone();
            new = self.place_set(cx, step, base, new, from, to, b);
        }
        self.write_binder(cx, root, new, b);
    }

    fn field_step(&self, t: &Ty, name: &str) -> (PlaceStep, Ty) {
        let r = self.r;
        match t {
            Ty::Tuple(ts) => {
                let i: u32 = name.parse().unwrap_or(0);
                (PlaceStep::TupleIndex(i, ts.len()), ts.get(i as usize).cloned().unwrap_or(Ty::Error))
            }
            Ty::Record(row) => {
                let (labels, _) = row.row_parts();
                let ft = labels.into_iter().find(|(l, _)| label_display(l) == name).and_then(|(_, a)| a.into_iter().next()).unwrap_or(Ty::Error);
                (PlaceStep::Label(name.to_string()), ft)
            }
            Ty::Con(TyCon::Adt(tid), args) => {
                let c = r.ty(*tid).ctors.first().copied();
                match c {
                    Some(c) => {
                        let names = r.ctor(c).field_names.clone().unwrap_or_default();
                        let i = names.iter().position(|n| n == name).unwrap_or(0);
                        let fields = self.fields_of(c, args);
                        let (ty, tag, n) = self.ctor_info(c);
                        (PlaceStep::CtorField { ty, tag, index: i as u32, n }, fields.get(i).cloned().unwrap_or(Ty::Error))
                    }
                    None => (PlaceStep::Label(name.to_string()), Ty::Error),
                }
            }
            _ => (PlaceStep::Label(name.to_string()), Ty::Error),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn place_get(&mut self, cx: &mut FnCx, step: &PlaceStep, base: Atom, from: &Ty, to: &Ty, span: Span, b: &mut Binds) -> Atom {
        let (fty, tty) = (self.ir(from), self.ir(to));
        match step {
            PlaceStep::ArrayIndex(i) => self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::ArrayGet, args: vec![base, i.clone()], arg_types: vec![fty, IrType::Int] }, tty, b),
            PlaceStep::DictIndex { key, get, .. } => {
                let kt = match from {
                    Ty::Con(_, a) => a[0].clone(),
                    _ => Ty::Error,
                };
                let opt = self.option_ty(to.clone());
                let f = Ty::Fn(vec![from.clone(), kt], Box::new(opt), Box::new(Ty::RowEmpty));
                let o = self.std_call(cx, get, f, vec![base, key.clone()], b);
                self.unwrap_or_trap(cx, o, tty, "KeyError: the key is not in the dict".into(), span, b)
            }
            PlaceStep::Label(l) => self.bind_rhs(cx, IrRhs::FieldGet { base, field: Field::Label(l.clone()) }, tty, b),
            PlaceStep::TupleIndex(i, _) => self.bind_rhs(cx, IrRhs::FieldGet { base, field: Field::Index(*i) }, tty, b),
            PlaceStep::CtorField { index, .. } => self.bind_rhs(cx, IrRhs::FieldGet { base, field: Field::Ctor(*index) }, tty, b),
        }
    }

    fn place_set(&mut self, cx: &mut FnCx, step: &PlaceStep, base: Atom, v: Atom, from: &Ty, to: &Ty, b: &mut Binds) -> Atom {
        let fty = self.ir(from);
        match step {
            PlaceStep::ArrayIndex(i) => self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::ArraySet, args: vec![base, i.clone(), v], arg_types: vec![fty.clone(), IrType::Int, self.ir(to)] }, fty, b),
            PlaceStep::DictIndex { key, insert, .. } => {
                let kt = match from {
                    Ty::Con(_, a) => a[0].clone(),
                    _ => Ty::Error,
                };
                let f = Ty::Fn(vec![from.clone(), kt, to.clone()], Box::new(from.clone()), Box::new(Ty::RowEmpty));
                self.std_call(cx, insert, f, vec![base, key.clone(), v], b)
            }
            PlaceStep::Label(l) => self.bind_rhs(cx, IrRhs::RecordUpdate { base, fields: vec![(l.clone(), v)] }, fty, b),
            PlaceStep::TupleIndex(i, n) => {
                let mut items = Vec::new();
                for j in 0..*n as u32 {
                    if j == *i {
                        items.push(v.clone());
                    } else {
                        items.push(self.bind_rhs(cx, IrRhs::FieldGet { base: base.clone(), field: Field::Index(j) }, IrType::Erased, b));
                    }
                }
                self.bind_rhs(cx, IrRhs::Tuple(items), fty, b)
            }
            PlaceStep::CtorField { ty, tag, index, n } => {
                let mut items = Vec::new();
                for j in 0..*n as u32 {
                    if j == *index {
                        items.push(v.clone());
                    } else {
                        items.push(self.bind_rhs(cx, IrRhs::FieldGet { base: base.clone(), field: Field::Ctor(j) }, IrType::Erased, b));
                    }
                }
                self.bind_rhs(cx, IrRhs::Construct { ty: *ty, tag: *tag, args: items }, fty, b)
            }
        }
    }

    fn option_ty(&self, t: Ty) -> Ty {
        match self.std_tid("Option") {
            Some(o) => Ty::Con(TyCon::Adt(o), vec![t]),
            None => Ty::Error,
        }
    }

    /// `cur op v` through the operator's trait at type `t`.
    fn compound(&mut self, cx: &mut FnCx, op: AssignOp, cur: Atom, v: Atom, t: &Ty, b: &mut Binds) -> Atom {
        let r = self.r;
        let ty = self.ir(t);
        let trn = match op {
            AssignOp::Add => "Add",
            AssignOp::Sub => "Sub",
            AssignOp::Mul => "Mul",
            AssignOp::Div => "Div",
        };
        match r.trait_named(trn) {
            Some(tr) => {
                let fty = Ty::Fn(vec![t.clone(), t.clone()], Box::new(t.clone()), Box::new(Ty::RowEmpty));
                let rhs = self.method_call(cx, tr, 0, &fty, vec![cur, v], vec![ty.clone(), ty.clone()]);
                self.bind_rhs(cx, rhs, ty, b)
            }
            None => v,
        }
    }

    // ---- control --------------------------------------------------------

    /// Leave the function with `v` (`return v`).
    fn emit_return(&mut self, cx: &mut FnCx, v: Atom, b: &mut Binds) {
        if let Some(id) = cx.ret_loop {
            self.bind_rhs(cx, IrRhs::Break { id, value: v }, IrType::Unit, b);
        } else if let Some(esc) = cx.escape.clone() {
            self.escape(cx, &esc, 1, v, b);
        }
    }

    /// `break` / `continue` of the innermost loop (`kind` 2 / 3 when it is
    /// outside a `with` continuation).
    fn emit_loop_exit(&mut self, cx: &mut FnCx, is_break: bool, b: &mut Binds) {
        match cx.loops.last().copied() {
            Some(id) => {
                let rhs = if is_break { IrRhs::Break { id, value: Atom::Unit } } else { IrRhs::Continue { id } };
                self.bind_rhs(cx, rhs, IrType::Unit, b);
            }
            None => {
                if let Some(esc) = cx.escape.clone() {
                    self.escape(cx, &esc, if is_break { 2 } else { 3 }, Atom::Unit, b);
                }
            }
        }
    }

    fn escape(&mut self, cx: &mut FnCx, esc: &Escape, tag: i64, v: Atom, b: &mut Binds) {
        let h = self.cell_handle(cx, esc.key);
        self.bind_rhs(cx, IrRhs::Perform { effect: esc.effect, op: esc.op, args: vec![Atom::Int(tag), v], effect_args: vec![], target: Some(h) }, IrType::Erased, b);
    }

    /// A function body block, wrapped in the `return` loop when it returns
    /// early.
    fn fn_block(&mut self, cx: &mut FnCx, blk: &'r Block, ret: IrType) -> IrExpr {
        if !block_has_return(blk) {
            return self.block_tail(cx, blk, 0);
        }
        let id = self.new_loop();
        let saved = cx.ret_loop.replace(id);
        let saved_loops = std::mem::take(&mut cx.loops);
        let inner = self.block_tail(cx, blk, 0);
        cx.loops = saved_loops;
        cx.ret_loop = saved;
        let mut lb = Vec::new();
        let v = self.bind_expr(cx, inner, ret.clone(), &mut lb);
        self.bind_rhs(cx, IrRhs::Break { id, value: v }, IrType::Unit, &mut lb);
        let body = wrap(lb, IrExpr::Atom(Atom::Unit));
        let l = cx.fresh();
        IrExpr::Let { var: l, ty: ret, rhs: IrRhs::Loop { id, body: Box::new(body) }, body: Box::new(IrExpr::Atom(Atom::Local(l))) }
    }

    fn while_loop(&mut self, cx: &mut FnCx, cond: &'r Expr, body: &'r Block, b: &mut Binds) -> Atom {
        let id = self.new_loop();
        cx.loops.push(id);
        let mut lb = Vec::new();
        let c = self.atom(cx, cond, &mut lb);
        let yes = self.block_tail(cx, body, 0);
        let mut nb = Vec::new();
        self.bind_rhs(cx, IrRhs::Break { id, value: Atom::Unit }, IrType::Unit, &mut nb);
        let no = wrap(nb, IrExpr::Atom(Atom::Unit));
        cx.loops.pop();
        let lbody = wrap(lb, bool_switch(c, yes, no));
        self.bind_rhs(cx, IrRhs::Loop { id, body: Box::new(lbody) }, IrType::Unit, b)
    }

    /// `for pat in iter { body }`: arrays (and maps, lists, dicts, sets,
    /// through a snapshot of their elements) by index; ranges by counter;
    /// anything else through `Iterable::iter` / `Iterator::next`.
    fn for_loop(&mut self, cx: &mut FnCx, e: &'r Expr, pat: &'r Pat, iter: &'r Expr, body: &'r Block, b: &mut Binds) -> Atom {
        let it_ty = self.ety_surface(cx, iter);
        let item_ty = self.t.for_items.get(&e.id).map(|t| self.conc(cx, t)).unwrap_or(Ty::Error);
        let item_ir = self.ir(&item_ty);
        let coll = self.atom(cx, iter, b);
        let head = self.std_head(&it_ty).map(|s| s.to_string());
        let id = self.new_loop();
        // Counter loops over a snapshot array or a range.
        let counter = |s: &mut Self, cx: &mut FnCx, b: &mut Binds, arr: Option<Atom>, lo: Atom, hi: Atom| -> Atom {
            let i = cx.fresh();
            b.push((i, IrType::Int, IrRhs::Atom(lo)));
            cx.loops.push(id);
            let mut lb = Vec::new();
            let c = s.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::Compare(CmpOp::Lt), args: vec![Atom::Local(i), hi], arg_types: vec![IrType::Int, IrType::Int] }, IrType::Bool, &mut lb);
            let mut yb = Vec::new();
            let x = match &arr {
                Some(a) => s.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::ArrayGet, args: vec![a.clone(), Atom::Local(i)], arg_types: vec![IrType::Array(Box::new(item_ir.clone())), IrType::Int] }, item_ir.clone(), &mut yb),
                None => s.bind_rhs(cx, IrRhs::Atom(Atom::Local(i)), IrType::Int, &mut yb),
            };
            let i1 = s.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::IntAdd, args: vec![Atom::Local(i), Atom::Int(1)], arg_types: vec![IrType::Int, IrType::Int] }, IrType::Int, &mut yb);
            s.bind_rhs(cx, IrRhs::Assign { var: i, value: i1 }, IrType::Unit, &mut yb);
            let xl = s.as_local(cx, x, item_ir.clone(), &mut yb);
            let m = s.compile_match(cx, xl, item_ty.clone(), vec![(pat, None, ArmBody::Rest(body, 0))]);
            let yes = wrap(yb, m);
            let mut nb = Vec::new();
            s.bind_rhs(cx, IrRhs::Break { id, value: Atom::Unit }, IrType::Unit, &mut nb);
            let no = wrap(nb, IrExpr::Atom(Atom::Unit));
            cx.loops.pop();
            let lbody = wrap(lb, bool_switch(c, yes, no));
            s.bind_rhs(cx, IrRhs::Loop { id, body: Box::new(lbody) }, IrType::Unit, b)
        };
        let to_array = |s: &mut Self, cx: &mut FnCx, b: &mut Binds, name: &str| -> Atom {
            let f = Ty::Fn(vec![it_ty.clone()], Box::new(Ty::array(item_ty.clone())), Box::new(Ty::RowEmpty));
            s.std_call(cx, name, f, vec![coll.clone()], b)
        };
        let arr = match (&it_ty, head.as_deref()) {
            (Ty::Con(TyCon::Array, _), _) => Some(coll.clone()),
            (_, Some("Dict")) => Some(to_array(self, cx, b, "dict__entries")),
            (_, Some("SortedDict")) => Some(to_array(self, cx, b, "sorted_dict__entries")),
            (_, Some("Set")) => Some(to_array(self, cx, b, "set__to_array")),
            (_, Some("SortedSet")) => Some(to_array(self, cx, b, "sorted_set__to_array")),
            (_, Some("List")) => Some(to_array(self, cx, b, "list__to_array")),
            _ => None,
        };
        if let Some(arr) = arr {
            let n = self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::ArrayLen, args: vec![arr.clone()], arg_types: vec![IrType::Array(Box::new(item_ir.clone()))] }, IrType::Int, b);
            return counter(self, cx, b, Some(arr), Atom::Int(0), n);
        }
        if head.as_deref() == Some("Range") {
            let lo = self.bind_rhs(cx, IrRhs::FieldGet { base: coll.clone(), field: Field::Ctor(0) }, IrType::Int, b);
            let hi = self.bind_rhs(cx, IrRhs::FieldGet { base: coll.clone(), field: Field::Ctor(1) }, IrType::Int, b);
            return counter(self, cx, b, None, lo, hi);
        }
        // The general protocol: `var it = iter(c); loop { match next(it) ... }`.
        let r = self.r;
        let (Some(itr), Some(nxt)) = (r.trait_named("Iterable"), r.trait_named("Iterator")) else { return Atom::Unit };
        let Some(Instance::Impl(imp, iargs)) = self.t.instance_for(r, itr, &it_ty) else { return Atom::Unit };
        let Some((_, iter_md)) = r.impls[imp.index()].methods.iter().find(|(n, _)| n == "iter").cloned() else { return Atom::Unit };
        let iter_ret = match self.t.schemes.get(&iter_md).map(|sc| sc.ty.instantiate(&iargs)) {
            Some(Ty::Fn(_, rt, _)) => self.conc(cx, &rt),
            _ => Ty::Error,
        };
        let iter_fid = self.instance(iter_md, iargs);
        let it0 = self.bind_rhs(cx, IrRhs::CallDirect { func: iter_fid, args: vec![coll] }, self.ir(&iter_ret), b);
        let Some(Instance::Impl(nimp, nargs)) = self.t.instance_for(r, nxt, &iter_ret) else { return Atom::Unit };
        let Some((_, next_md)) = r.impls[nimp.index()].methods.iter().find(|(n, _)| n == "next").cloned() else { return Atom::Unit };
        let next_fid = self.instance(next_md, nargs);
        let it = cx.fresh();
        b.push((it, self.ir(&iter_ret), IrRhs::Atom(it0)));
        cx.loops.push(id);
        let mut lb = Vec::new();
        let o = self.bind_rhs(cx, IrRhs::CallDirect { func: next_fid, args: vec![Atom::Local(it)] }, IrType::Erased, &mut lb);
        let ol = self.as_local(cx, o, IrType::Erased, &mut lb);
        let Some(otid) = self.std_tid("Option") else { return Atom::Unit };
        let oidx = self.type_map[&otid];
        let pair = cx.fresh();
        let mut yb = Vec::new();
        let x = self.bind_rhs(cx, IrRhs::FieldGet { base: Atom::Local(pair), field: Field::Index(0) }, item_ir.clone(), &mut yb);
        let nx = self.bind_rhs(cx, IrRhs::FieldGet { base: Atom::Local(pair), field: Field::Index(1) }, self.ir(&iter_ret), &mut yb);
        self.bind_rhs(cx, IrRhs::Assign { var: it, value: nx }, IrType::Unit, &mut yb);
        let xl = self.as_local(cx, x, item_ir.clone(), &mut yb);
        let m = self.compile_match(cx, xl, item_ty.clone(), vec![(pat, None, ArmBody::Rest(body, 0))]);
        let yes = wrap(yb, m);
        let mut nb = Vec::new();
        self.bind_rhs(cx, IrRhs::Break { id, value: Atom::Unit }, IrType::Unit, &mut nb);
        let no = wrap(nb, IrExpr::Atom(Atom::Unit));
        cx.loops.pop();
        let sw = IrExpr::Switch {
            scrut: Atom::Local(ol),
            ty: IrType::Erased,
            arms: vec![SwitchArm { pat: SwitchPat::Ctor { ty: oidx, tag: 1 }, bindings: vec![(pair, IrType::Erased)], body: yes }],
            default: Some(Box::new(no)),
        };
        let lbody = wrap(lb, sw);
        self.bind_rhs(cx, IrRhs::Loop { id, body: Box::new(lbody) }, IrType::Unit, b)
    }

    // ---- literals and reads ---------------------------------------------

    fn struct_lit(&mut self, cx: &mut FnCx, e: &'r Expr, base: Option<&'r Expr>, fields: &'r [FieldInit], b: &mut Binds) -> Atom {
        let r = self.r;
        let ty = self.ety(cx, e);
        let Some(c) = r.struct_ctor.get(&e.id).copied() else { return Atom::Unit };
        let (tyidx, tag, n) = self.ctor_info(c);
        let names = r.ctor(c).field_names.clone().unwrap_or_default();
        let base_atom = base.map(|x| self.atom(cx, x, b));
        let mut given: Vec<(usize, Atom)> = Vec::new();
        for f in fields {
            let a = self.atom(cx, &f.value, b);
            given.push((names.iter().position(|n| *n == f.name).unwrap_or(0), a));
        }
        let mut args = Vec::with_capacity(n);
        for i in 0..n {
            match given.iter().rev().find(|(j, _)| *j == i) {
                Some((_, a)) => args.push(a.clone()),
                None => match &base_atom {
                    Some(ba) => args.push(self.bind_rhs(cx, IrRhs::FieldGet { base: ba.clone(), field: Field::Ctor(i as u32) }, IrType::Erased, b)),
                    None => args.push(Atom::Unit),
                },
            }
        }
        self.bind_rhs(cx, IrRhs::Construct { ty: tyidx, tag, args }, ty, b)
    }

    fn dict_lit(&mut self, cx: &mut FnCx, e: &'r Expr, entries: &'r [(Expr, Expr)], b: &mut Binds) -> Atom {
        let ty = self.ety_surface(cx, e);
        let (kt, vt) = match &ty {
            Ty::Con(_, a) if a.len() == 2 => (a[0].clone(), a[1].clone()),
            _ => (Ty::Error, Ty::Error),
        };
        let pair_ty = Ty::Tuple(vec![kt.clone(), vt.clone()]);
        let mut pairs = Vec::new();
        for (k, v) in entries {
            let ka = self.atom(cx, k, b);
            let va = self.atom(cx, v, b);
            pairs.push(self.bind_rhs(cx, IrRhs::Tuple(vec![ka, va]), self.ir(&pair_ty), b));
        }
        let arr = self.bind_rhs(cx, IrRhs::ArrayLit(pairs), IrType::Array(Box::new(self.ir(&pair_ty))), b);
        let name = if self.std_head(&ty) == Some("SortedDict") { "sorted_dict__from_array" } else { "dict__from_array" };
        let f = Ty::Fn(vec![Ty::array(pair_ty)], Box::new(ty.clone()), Box::new(Ty::RowEmpty));
        self.std_call(cx, name, f, vec![arr], b)
    }

    /// `c[k]` on a dict (an array index is a plain `ArrayGet`).
    fn index_read(&mut self, cx: &mut FnCx, e: &'r Expr, base: &'r Expr, idx: &'r Expr, b: &mut Binds) -> Atom {
        let bt = self.ety_surface(cx, base);
        let x = self.atom(cx, base, b);
        let i = self.atom(cx, idx, b);
        let vt = self.ety_surface(cx, e);
        let step = match &bt {
            Ty::Con(TyCon::Array, _) | Ty::Error => PlaceStep::ArrayIndex(i),
            t => {
                let sorted = self.std_head(t) == Some("SortedDict");
                PlaceStep::DictIndex { key: i, get: if sorted { "sorted_dict__get" } else { "dict__get" }, insert: "" }
            }
        };
        self.place_get(cx, &step, x, &bt, &vt, e.span, b)
    }

    /// `"text {x} more {y:.2f}"`.
    fn interp(&mut self, cx: &mut FnCx, parts: &'r [InterpPart], b: &mut Binds) -> Atom {
        let mut acc: Option<Atom> = None;
        for p in parts {
            let piece = match p {
                InterpPart::Lit(s) => Atom::Str(s.clone()),
                InterpPart::Expr { expr, spec } => {
                    let v = self.atom(cx, expr, b);
                    let t = self.ety_surface(cx, expr);
                    let ty = self.ir(&t);
                    match spec {
                        Some(sp) => self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::FormatSpec, args: vec![v, Atom::Str(sp.clone())], arg_types: vec![ty, IrType::String] }, IrType::String, b),
                        None => self.display(cx, v, &t, b),
                    }
                }
            };
            acc = Some(match acc {
                None => piece,
                Some(a) => self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::StrConcat, args: vec![a, piece], arg_types: vec![IrType::String, IrType::String] }, IrType::String, b),
            });
        }
        acc.unwrap_or(Atom::Str(String::new()))
    }

    /// `Display` of a value: a hand-written `display`, the text itself for a
    /// `String`, otherwise `show`.
    fn display(&mut self, cx: &mut FnCx, v: Atom, t: &Ty, b: &mut Binds) -> Atom {
        let r = self.r;
        if let Ty::Con(TyCon::String, _) = t {
            return v;
        }
        let ty = self.ir(t);
        for (trn, m) in [("Display", "display"), ("Show", "show")] {
            if let Some(tr) = r.trait_named(trn) {
                if let Some(Instance::Impl(imp, iargs)) = self.t.instance_for(r, tr, t) {
                    if let Some((_, md)) = r.impls[imp.index()].methods.iter().find(|(n, _)| n == m).cloned() {
                        let f = self.instance(md, iargs);
                        return self.bind_rhs(cx, IrRhs::CallDirect { func: f, args: vec![v] }, IrType::String, b);
                    }
                }
            }
        }
        if let Some(tr) = r.trait_named("Show") {
            if self.t.mentions_core_override(r, tr, t, false) && !self.register_core_impls(tr, CoreTrait::Show, t) {
                self.core_override_unsupported(cx.def, Span::DUMMY, "Showing a value that contains a generic type with a hand-written `Show` impl");
            }
        }
        self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::Show, args: vec![v], arg_types: vec![ty] }, IrType::String, b)
    }

    /// `x?` on a `Result[a, e]`: `Ok(v)` gives `v`, `Err(err)` performs
    /// `Throw[e].throw(err)`.
    fn try_expr(&mut self, cx: &mut FnCx, e: &'r Expr, x: &'r Expr, b: &mut Binds) -> Atom {
        let r = self.r;
        let rt = self.ety_surface(cx, x);
        let a = self.atom(cx, x, b);
        let (ok_t, err_t) = match &rt {
            Ty::Con(_, args) if args.len() == 2 => (args[0].clone(), args[1].clone()),
            _ => (Ty::Error, Ty::Error),
        };
        let (ok_ir, err_ir) = (self.ir(&ok_t), self.ir(&err_t));
        let Some(rtid) = self.std_tid("Result") else { return Atom::Unit };
        let ridx = self.type_map[&rtid];
        let throw_eff = r.effects.iter().find(|ef| ef.name == "Throw" && r.modules[ef.module].is_std()).map(|ef| ef.id);
        let Some(teff) = throw_eff.and_then(|t| self.effect_map.get(&t).copied()) else { return Atom::Unit };
        let l = self.as_local(cx, a, self.ir(&rt), b);
        let (okv, errv) = (cx.fresh(), cx.fresh());
        let mut eb = Vec::new();
        let perform = IrRhs::Perform { effect: teff, op: 0, args: vec![Atom::Local(errv)], effect_args: vec![err_ir.clone()], target: None };
        let perform = self.with_evidence(cx, e.id, perform);
        let res = self.bind_rhs(cx, perform, ok_ir.clone(), &mut eb);
        let sw = IrExpr::Switch {
            scrut: Atom::Local(l),
            ty: self.ir(&rt),
            arms: vec![
                SwitchArm { pat: SwitchPat::Ctor { ty: ridx, tag: 0 }, bindings: vec![(okv, ok_ir.clone())], body: IrExpr::Atom(Atom::Local(okv)) },
                SwitchArm { pat: SwitchPat::Ctor { ty: ridx, tag: 1 }, bindings: vec![(errv, err_ir)], body: wrap(eb, IrExpr::Atom(res)) },
            ],
            default: None,
        };
        self.bind_expr(cx, sw, ok_ir, b)
    }

    /// Wrap a call `rhs` of expression `id` in its `Mask` / `Dup` evidence.
    fn with_evidence(&self, cx: &FnCx, id: NodeId, rhs: IrRhs) -> IrRhs {
        let key = |s: &Self, l: &crate::types::EffectLabel| -> Option<EffectKey> {
            let effect = *s.effect_map.get(&l.effect)?;
            Some(EffectKey { effect, args: l.args.iter().map(|t| s.cty(cx, t)).collect() })
        };
        let mut out = rhs;
        if let Some(ms) = self.t.masks.get(&id) {
            for l in ms {
                if let Some(k) = key(self, l) {
                    out = IrRhs::Mask { label: k, body: Box::new(out) };
                }
            }
        }
        if let Some(ds) = self.t.dups.get(&id) {
            for l in ds {
                if let Some(k) = key(self, l) {
                    out = IrRhs::Dup { label: k, body: Box::new(out) };
                }
            }
        }
        out
    }

    /// Apply the evidence of call expression `id` to the call just bound
    /// as `res` (the last binding of `b`).
    fn evidence_last(&self, cx: &FnCx, id: NodeId, res: &Atom, b: &mut Binds) {
        if !self.t.masks.contains_key(&id) && !self.t.dups.contains_key(&id) {
            return;
        }
        let Atom::Local(l) = res else { return };
        let Some(last) = b.iter_mut().rev().find(|(v, _, _)| v == l) else { return };
        if matches!(last.2, IrRhs::CallDirect { .. } | IrRhs::CallIndirect { .. } | IrRhs::Perform { .. } | IrRhs::Handle(_) | IrRhs::Resume { .. }) {
            let rhs = std::mem::replace(&mut last.2, IrRhs::Atom(Atom::Unit));
            last.2 = self.with_evidence(cx, id, rhs);
        }
    }

}

impl<'r> Lowerer<'r> {
    /// Calls with v0.2a shapes: `x |> f(a, _)`, a capability operation
    /// `h.op(args)` (performed at the handle), a receiver dot-call
    /// `x.f(args)`.
    fn special_call(&mut self, cx: &mut FnCx, e: &'r Expr, b: &mut Binds) -> Option<Atom> {
        let r = self.r;
        if let ExprKind::Binary(BinOp::Pipe, lhs, rhs) = &e.kind {
            if !r.pipe_placeholders.contains(&e.id) {
                return None;
            }
            let ExprKind::Call(f, args) = &rhs.kind else { return None };
            let la = self.atom(cx, lhs, b);
            let lt = self.ety(cx, lhs);
            let is_name = matches!(f.kind, ExprKind::Var(_) | ExprKind::Ctor(_));
            let pre = if is_name { None } else { Some(self.atom(cx, f, b)) };
            let (mut atoms, mut tys) = (Vec::new(), Vec::new());
            for a in args {
                if matches!(a.kind, ExprKind::Placeholder) {
                    atoms.push(la.clone());
                    tys.push(lt.clone());
                } else {
                    atoms.push(self.atom(cx, a, b));
                    tys.push(self.ety(cx, a));
                }
            }
            let ret = self.ety(cx, e);
            return Some(match pre {
                Some(c) => self.bind_rhs(cx, IrRhs::CallIndirect { callee: c, args: atoms }, ret, b),
                None => self.call_resolved(cx, f, atoms, tys, ret, e.span, b),
            });
        }
        let ExprKind::Call(callee, args) = &e.kind else { return None };
        let ExprKind::Field(base, _, _) = &callee.kind else { return None };
        if let Some(Inst { target: Target::Value(ValueRef::Op(o)), ty }) = self.t.insts.get(&callee.id).cloned() {
            let h = self.atom(cx, base, b);
            let atoms: Vec<Atom> = args.iter().map(|a| self.atom(cx, a, b)).collect();
            let op = r.op(o);
            let effect = self.effect_map[&op.effect];
            let effect_args = self.op_effect_args(cx, o, &ty);
            let ret = self.ety(cx, e);
            return Some(self.bind_rhs(cx, IrRhs::Perform { effect, op: op.index as u32, args: atoms, effect_args, target: Some(h) }, ret, b));
        }
        let dc = self.t.dot_calls.get(&e.id).copied()?;
        let mut atoms = vec![self.atom(cx, base, b)];
        let mut tys = vec![self.ety(cx, base)];
        for a in args {
            atoms.push(self.atom(cx, a, b));
            tys.push(self.ety(cx, a));
        }
        let ret = self.ety(cx, e);
        let v = match dc {
            crate::infer::DotCall::Fn(v) => v,
            crate::infer::DotCall::Method(tr, i) => ValueRef::Method(tr, i),
        };
        Some(self.call_value(cx, callee, v, atoms, tys, ret, e.span, b))
    }
}

impl<'r> Lowerer<'r> {
    /// The std `Throw` effect.
    fn throw_effect(&self) -> Option<EffectIdx> {
        let r = self.r;
        let id = r.effects.iter().find(|ef| ef.name == "Throw" && r.modules[ef.module].is_std()).map(|ef| ef.id)?;
        self.effect_map.get(&id).copied()
    }

    /// Run `inner` under one handler per witness `t`, each converting
    /// `Throw[t].throw(err)` to `Throw[Error].throw(to_error(err))`.
    #[allow(clippy::type_complexity)]
    fn throw_boundary(&mut self, cx: &mut FnCx, ws: Vec<Ty>, caps: Vec<NodeId>, ret: IrType, span: Span, inner: Box<dyn FnOnce(&mut Lowerer<'r>, &mut FnCx) -> IrExpr + 'r>) -> IrExpr {
        let r = self.r;
        let (Some(t), Some(throw), Some(tr), Some(err_tid)) = (ws.first().cloned(), self.throw_effect(), r.trait_named("ToError"), self.std_tid("Error")) else {
            return inner(self, cx);
        };
        let rest = ws[1..].to_vec();
        let (caps2, ret2) = (caps.clone(), ret.clone());
        let (bf, bcaps) = self.lift(cx, FnKind::HandlerBody, "throw.body", &caps, vec![], ret.clone(), span, move |s, c, _, _| s.throw_boundary(c, rest, caps2, ret2, span, inner));
        let tt = self.ir(&t);
        let err = Ty::Con(TyCon::Adt(err_tid), vec![]);
        let err_ir = self.ir(&err);
        let kty = IrType::Cont(vec![IrType::Erased], Box::new(ret.clone()));
        let (tt2, ret3) = (tt.clone(), ret.clone());
        let (cf, ccaps) = self.lift(cx, FnKind::HandlerClause, "throw.convert", &[], vec![(None, tt.clone()), (None, kty)], ret.clone(), span, move |s, c, ps, _| {
            let mut b = Vec::new();
            let fty = Ty::Fn(vec![t], Box::new(err), Box::new(Ty::RowEmpty));
            let rhs = s.method_call(c, tr, 0, &fty, vec![Atom::Local(ps[0])], vec![tt2]);
            let e2 = s.bind_rhs(c, rhs, err_ir.clone(), &mut b);
            let res = s.bind_rhs(c, IrRhs::Perform { effect: throw, op: 0, args: vec![e2], effect_args: vec![err_ir], target: None }, ret3, &mut b);
            wrap(b, IrExpr::Atom(res))
        });
        let h = IrHandler {
            effect: throw,
            effect_args: vec![tt],
            state: None,
            scoped: false,
            body: Closure { func: bf, captures: bcaps },
            body_ty: ret.clone(),
            ret: None,
            clauses: vec![OpClause { op: 0, handler: Closure { func: cf, captures: ccaps }, resume: ResumeKind::Never }],
            finally: None,
            result_ty: ret.clone(),
        };
        let l = cx.fresh();
        IrExpr::Let { var: l, ty: ret, rhs: IrRhs::Handle(Box::new(h)), body: Box::new(IrExpr::Atom(Atom::Local(l))) }
    }
}

impl<'r> Lowerer<'r> {
    fn synth_key(&mut self) -> NodeId {
        self.next_synth += 1;
        NodeId(u32::MAX - self.next_synth)
    }

    /// Fable Twist B: `with [pat <-] f(args); rest` where `var`s declared
    /// outside cross into `rest`, or `break` / `continue` / `return` leave
    /// it. A scoped handler of a synthetic effect (`get_i` / `set_i` per
    /// var, an abortive `escape`) holds the vars as its state while `f`
    /// runs the continuation; afterwards the vars are written back and the
    /// escape (if any) is replayed here.
    #[allow(clippy::too_many_arguments)]
    fn with_crossing(&mut self, cx: &mut FnCx, blk: &'r Block, i: usize, expr: &'r Expr, pat: Option<&'r Pat>, wc: &crate::resolve::WithCrossing, b: &mut Binds) -> Atom {
        let (callee, args): (&'r Expr, Vec<&'r Expr>) = match &expr.kind {
            ExprKind::Call(f, a) => (f, a.iter().collect()),
            _ => (expr, vec![]),
        };
        let (lam_sty, ret_ty) = match self.t.with_info.get(&expr.id) {
            Some((l, rt)) => (self.conc(cx, l), self.cty(cx, rt)),
            None => (Ty::Error, IrType::Erased),
        };
        let lam_ty = self.ir(&lam_sty);
        let lam_ret = match &lam_ty {
            IrType::Fn(_, rt) => (**rt).clone(),
            _ => IrType::Erased,
        };
        // The synthetic effect.
        let var_tys: Vec<IrType> = wc.vars.iter().map(|v| match cx.env.get(v) {
            Some(Bind::Local(_, t)) | Some(Bind::Cell { ty: t, .. }) => t.clone(),
            _ => self.binder_ty(cx, *v),
        }).collect();
        let n = wc.vars.len() as u32;
        let effect = EffectIdx(self.prog.effects.len() as u32);
        let mut ops = Vec::new();
        for (j, t) in var_tys.iter().enumerate() {
            ops.push(OpDef { name: format!("get_{}", j), params: vec![], ret: t.clone(), multi: false });
            ops.push(OpDef { name: format!("set_{}", j), params: vec![t.clone()], ret: IrType::Unit, multi: false });
        }
        ops.push(OpDef { name: "escape".into(), params: vec![IrType::Int, IrType::Erased], ret: IrType::Erased, multi: false });
        let ename = format!("{}#with", cx.name);
        self.prog.effects.push(EffectDef { id: effect, name: ename, params: vec![], ops, host: false, cap: true });
        let st_ty = IrType::Tuple(var_tys.clone());
        let res_ty = IrType::Tuple(vec![IrType::Int, IrType::Erased, st_ty.clone()]);
        // Initial state: the vars' current values; explicit arguments next.
        let init: Vec<Atom> = wc.vars.iter().map(|v| self.read_binder(cx, *v, b)).collect();
        let init = self.bind_rhs(cx, IrRhs::Tuple(init), st_ty.clone(), b);
        let mut arg_keys = Vec::new();
        let mut arg_tys = Vec::new();
        for a in &args {
            let at = self.atom(cx, a, b);
            let ty = self.ety(cx, a);
            let l = self.as_local(cx, at, ty.clone(), b);
            let k = self.synth_key();
            cx.env.insert(k, Bind::Local(l, ty.clone()));
            arg_keys.push(k);
            arg_tys.push(ty);
        }
        let mut caps = self.captures_of(cx, &|f| {
            crate::totality::visit_expr(callee, f);
            for s in &blk.stmts[i + 1..] {
                visit_stmt(s, f);
            }
            if let Some(t) = &blk.tail {
                crate::totality::visit_expr(t, f);
            }
        });
        caps.retain(|c| !wc.vars.contains(c));
        let rest_caps = caps.clone();
        caps.extend(arg_keys.iter().copied());
        let hkey = self.synth_key();
        let crossing = wc.vars.clone();
        let var_tys2 = var_tys.clone();
        let (pat_ty, lam_params) = match &lam_sty {
            Ty::Fn(ps, ..) if pat.is_some() => {
                let pt = ps.first().cloned().unwrap_or(Ty::Error);
                let it = self.ir(&pt);
                (pt, vec![(None, it)])
            }
            _ => (Ty::Error, vec![]),
        };
        let span = expr.span;
        let ret_ty2 = ret_ty.clone();
        // Body thunk: build the continuation closure and make the call.
        let (bf, bcaps) = self.lift(cx, FnKind::HandlerBody, "with.body", &caps, vec![(Some(hkey), IrType::Erased)], ret_ty.clone(), span, move |s, c, _, _| {
            let mut bb = Vec::new();
            let mut kcaps = rest_caps.clone();
            kcaps.push(hkey);
            let (kf, kc) = s.lift(c, FnKind::Lambda, "with", &kcaps, lam_params, lam_ret, span, move |s2, k, ps, _| {
                for (j, v) in crossing.iter().enumerate() {
                    k.env.insert(*v, Bind::Cell { key: hkey, effect, get: 2 * j as u32, set: 2 * j as u32 + 1, ty: var_tys2[j].clone() });
                    k.cell_keys.push(*v);
                }
                k.escape = Some(Escape { key: hkey, effect, op: 2 * n });
                match pat {
                    Some(p) => s2.compile_match(k, ps[0], pat_ty, vec![(p, None, ArmBody::Rest(blk, i + 1))]),
                    None => s2.block_tail(k, blk, i + 1),
                }
            });
            let clo = s.bind_rhs(c, IrRhs::MakeClosure { func: kf, captures: kc }, lam_ty.clone(), &mut bb);
            let mut atoms: Vec<Atom> = arg_keys.iter().map(|k| s.cell_handle(c, *k)).collect();
            atoms.push(clo);
            let mut tys = arg_tys.clone();
            tys.push(lam_ty);
            let res = s.call_resolved(c, callee, atoms, tys, ret_ty2, span, &mut bb);
            s.evidence_last(c, expr.id, &res, &mut bb);
            wrap(bb, IrExpr::Atom(res))
        });
        // Clauses: fn(captures, op args..., k, state) -> result.
        let kty = IrType::Cont(vec![IrType::Erased, st_ty.clone()], Box::new(res_ty.clone()));
        let mut clauses = Vec::new();
        for j in 0..n {
            let (st, rt, kt) = (st_ty.clone(), res_ty.clone(), kty.clone());
            let (gf, _) = self.lift(cx, FnKind::HandlerClause, &format!("with.get_{}", j), &[], vec![(None, kt.clone()), (None, st.clone())], rt.clone(), span, move |s, c, ps, _| {
                let mut bb = Vec::new();
                let x = s.bind_rhs(c, IrRhs::FieldGet { base: Atom::Local(ps[1]), field: Field::Index(j) }, IrType::Erased, &mut bb);
                let r2 = s.bind_rhs(c, IrRhs::Resume { k: Atom::Local(ps[0]), args: vec![x, Atom::Local(ps[1])] }, rt, &mut bb);
                wrap(bb, IrExpr::Atom(r2))
            });
            clauses.push(OpClause { op: 2 * j, handler: Closure { func: gf, captures: vec![] }, resume: ResumeKind::Tail });
            let (st, rt, nv) = (st_ty.clone(), res_ty.clone(), n);
            let (sf, _) = self.lift(cx, FnKind::HandlerClause, &format!("with.set_{}", j), &[], vec![(None, IrType::Erased), (None, kt), (None, st.clone())], rt.clone(), span, move |s, c, ps, _| {
                let mut bb = Vec::new();
                let mut items = Vec::new();
                for q in 0..nv {
                    if q == j {
                        items.push(Atom::Local(ps[0]));
                    } else {
                        items.push(s.bind_rhs(c, IrRhs::FieldGet { base: Atom::Local(ps[2]), field: Field::Index(q) }, IrType::Erased, &mut bb));
                    }
                }
                let ns = s.bind_rhs(c, IrRhs::Tuple(items), st, &mut bb);
                let r2 = s.bind_rhs(c, IrRhs::Resume { k: Atom::Local(ps[1]), args: vec![Atom::Unit, ns] }, rt, &mut bb);
                wrap(bb, IrExpr::Atom(r2))
            });
            clauses.push(OpClause { op: 2 * j + 1, handler: Closure { func: sf, captures: vec![] }, resume: ResumeKind::Tail });
        }
        let rt = res_ty.clone();
        let (ef, _) = self.lift(cx, FnKind::HandlerClause, "with.escape", &[], vec![(None, IrType::Int), (None, IrType::Erased), (None, kty), (None, st_ty.clone())], res_ty.clone(), span, move |s, c, ps, _| {
            let mut bb = Vec::new();
            let r2 = s.bind_rhs(c, IrRhs::Tuple(vec![Atom::Local(ps[0]), Atom::Local(ps[1]), Atom::Local(ps[3])]), rt, &mut bb);
            wrap(bb, IrExpr::Atom(r2))
        });
        clauses.push(OpClause { op: 2 * n, handler: Closure { func: ef, captures: vec![] }, resume: ResumeKind::Never });
        let rt = res_ty.clone();
        let (rf, _) = self.lift(cx, FnKind::HandlerReturn, "with.return", &[], vec![(None, ret_ty.clone()), (None, st_ty.clone())], res_ty.clone(), span, move |s, c, ps, _| {
            let mut bb = Vec::new();
            let r2 = s.bind_rhs(c, IrRhs::Tuple(vec![Atom::Int(0), Atom::Local(ps[0]), Atom::Local(ps[1])]), rt, &mut bb);
            wrap(bb, IrExpr::Atom(r2))
        });
        let h = IrHandler {
            effect,
            effect_args: vec![],
            state: Some((st_ty.clone(), init)),
            scoped: true,
            body: Closure { func: bf, captures: bcaps },
            body_ty: ret_ty.clone(),
            ret: Some(Closure { func: rf, captures: vec![] }),
            clauses,
            finally: None,
            result_ty: res_ty.clone(),
        };
        let out = self.bind_rhs(cx, IrRhs::Handle(Box::new(h)), res_ty, b);
        // Write the vars back.
        let st = self.bind_rhs(cx, IrRhs::FieldGet { base: out.clone(), field: Field::Index(2) }, st_ty, b);
        for (j, v) in wc.vars.iter().enumerate() {
            let x = self.bind_rhs(cx, IrRhs::FieldGet { base: st.clone(), field: Field::Index(j as u32) }, var_tys[j].clone(), b);
            self.write_binder(cx, *v, x, b);
        }
        let val = self.bind_rhs(cx, IrRhs::FieldGet { base: out.clone(), field: Field::Index(1) }, ret_ty.clone(), b);
        if !(wc.breaks || wc.continues || wc.returns) {
            return val;
        }
        let tag = self.bind_rhs(cx, IrRhs::FieldGet { base: out, field: Field::Index(0) }, IrType::Int, b);
        let mut arms = Vec::new();
        for (t, want) in [(1i64, wc.returns), (2, wc.breaks), (3, wc.continues)] {
            if !want {
                continue;
            }
            let mut ab = Vec::new();
            match t {
                1 => self.emit_return(cx, val.clone(), &mut ab),
                _ => self.emit_loop_exit(cx, t == 2, &mut ab),
            }
            arms.push(SwitchArm { pat: SwitchPat::Int(t), bindings: vec![], body: wrap(ab, IrExpr::Atom(val.clone())) });
        }
        let sw = IrExpr::Switch { scrut: tag, ty: IrType::Int, arms, default: Some(Box::new(IrExpr::Atom(val))) };
        self.bind_expr(cx, sw, ret_ty, b)
    }
}

impl<'r> Lowerer<'r> {
    /// `resume` used as a value: a closure that resumes the continuation
    /// (passing the clause's current state along, as `resume(v)` does).
    fn resume_value(&mut self, cx: &mut FnCx, e: &'r Expr, k: NodeId, b: &mut Binds) -> Atom {
        let fty = self.ety(cx, e);
        let (ptys, ret) = match &fty {
            IrType::Fn(ps, rt) => (ps.clone(), (**rt).clone()),
            _ => (vec![IrType::Erased], IrType::Erased),
        };
        let st = self.resume_state.get(&k).copied();
        let mut caps = vec![k];
        caps.extend(st);
        let params: Vec<(Option<NodeId>, IrType)> = ptys.iter().map(|t| (None, t.clone())).collect();
        let (f, fc) = self.lift(cx, FnKind::Lambda, "resume", &caps, params, ret.clone(), e.span, move |s, c, ps, _| {
            let mut bb = Vec::new();
            let mut args: Vec<Atom> = ps.iter().map(|l| Atom::Local(*l)).collect();
            if args.is_empty() {
                args.push(Atom::Unit);
            }
            let kv = s.cell_handle(c, k);
            if let Some(st) = st {
                args.push(s.cell_handle(c, st));
            }
            let r = s.bind_rhs(c, IrRhs::Resume { k: kv, args }, ret, &mut bb);
            wrap(bb, IrExpr::Atom(r))
        });
        self.bind_rhs(cx, IrRhs::MakeClosure { func: f, captures: fc }, fty, b)
    }
}

impl<'r> Lowerer<'r> {
    /// The default body of trait method `i` of `tr`, lowered at the
    /// instance type the use `inst` gives it (an impl that doesn't write
    /// the method inherits it).
    fn default_method(&mut self, cx: &FnCx, tr: TraitId, i: u32, inst: &Ty) -> Option<FnId> {
        let r = self.r;
        let td = r.trait_(tr).def?;
        let ItemKind::Trait(decl) = &r.item(td).kind else { return None };
        let op = decl.methods.get(i as usize)?;
        let body = op.default_body.as_ref()?;
        let ids = r.default_params.get(&(tr, i)).cloned().unwrap_or_default();
        let ms = self.t.method_schemes.get(&(tr, i))?;
        let cinst = self.conc(cx, inst);
        let mut targs = Vec::new();
        match_gen(&ms.ty, &cinst, &mut targs);
        // The generic body's own rigid variables: match the scheme against
        // the parameter types it was checked at.
        let pts: Vec<Ty> = ids.iter().map(|id| self.t.binder_types.get(id).map(|t| self.t.subst.zonk(t)).unwrap_or(Ty::Error)).collect();
        let mut rigid = Vec::new();
        if let Ty::Fn(sps, ..) = &ms.ty {
            for (sp, pt) in sps.iter().zip(&pts) {
                match_gen(sp, pt, &mut rigid);
            }
        }
        let mut mono = cx.mono.clone();
        for (j, rv) in rigid.iter().enumerate() {
            if let (Some(Ty::Rigid(v)), Some(Some(t))) = (rv, targs.get(j)) {
                mono.insert((true, *v), t.clone());
            }
        }
        let (ptys, ret) = match &cinst {
            Ty::Fn(ps, rt, _) => (ps.iter().map(|x| self.ir(x)).collect::<Vec<_>>(), self.ir(rt)),
            _ => (ids.iter().map(|_| IrType::Erased).collect(), IrType::Erased),
        };
        let key = format!("{}#{}|{}", tr.0, i, IrType::Fn(ptys.clone(), Box::new(ret.clone())));
        if let Some(f) = self.defaults.get(&key) {
            return Some(*f);
        }
        let fid = self.alloc_fn();
        self.defaults.insert(key, fid);
        let name = self.unique(&format!("{}.{}<{}>", r.trait_(tr).name, op.name, self.type_name(ptys.first().unwrap_or(&IrType::Unit))));
        let mut dcx = FnCx { name: name.clone(), def: td, source: r.def(td).source.0, next: 0, env: HashMap::new(), mono, measure: None, fn_keys: Vec::new(), vars: HashSet::new(), loops: Vec::new(), ret_loop: None, escape: None, cell_keys: Vec::new() };
        let mut params = Vec::new();
        for (id, t) in ids.iter().zip(&ptys) {
            let l = dcx.fresh();
            dcx.env.insert(*id, Bind::Local(l, t.clone()));
            params.push((l, t.clone()));
        }
        let b = self.fn_block(&mut dcx, body, ret.clone());
        self.set_fn(fid, name, Some(format!("{}.{} (default)", r.trait_(tr).name, op.name)), FnKind::Method, vec![], params, ret, b, &dcx, op.span);
        Some(fid)
    }
}

impl<'r> Lowerer<'r> {
    /// Destructure the parameters written as patterns (`fn((a, b)) { .. }`),
    /// then continue with `k`.
    #[allow(clippy::type_complexity)]
    fn with_param_pats(&mut self, cx: &mut FnCx, ps: &'r [Param], k: Box<dyn FnOnce(&mut Lowerer<'r>, &mut FnCx) -> IrExpr + 'r>) -> IrExpr {
        let Some(j) = ps.iter().position(|p| p.pat.is_some()) else { return k(self, cx) };
        let p = &ps[j];
        let Some(Bind::Local(l, _)) = cx.env.get(&p.id).cloned() else { return k(self, cx) };
        let ty = self.t.binder_types.get(&p.id).map(|t| self.conc(cx, t)).unwrap_or(Ty::Error);
        let rest = &ps[j + 1..];
        let pat = p.pat.as_ref().unwrap();
        self.compile_match(cx, l, ty, vec![(pat, None, ArmBody::Cont(Box::new(move |s: &mut Lowerer<'r>, c: &mut FnCx| s.with_param_pats(c, rest, k))))])
    }
}

impl<'r> Lowerer<'r> {
    /// Record the hand-written impls of core trait `tr` on the data types
    /// inside `t` (for the evaluator's structural comparison / `show`).
    /// False when one is generic (its instance depends on type arguments
    /// the runtime doesn't carry).
    fn register_core_impls(&mut self, tr: TraitId, ct: CoreTrait, t: &Ty) -> bool {
        let r = self.r;
        let mut found: Vec<Ty> = Vec::new();
        t.walk(&mut |x| {
            if let Ty::Con(TyCon::Adt(_), _) = x {
                if !found.contains(x) {
                    found.push(x.clone());
                }
            }
        });
        let mname = match ct {
            CoreTrait::Eq => "eq",
            CoreTrait::Ord => "cmp",
            CoreTrait::Show => "show",
        };
        let mut ok = true;
        for x in found {
            let Ty::Con(TyCon::Adt(tid), _) = &x else { continue };
            let Some(Instance::Impl(imp, iargs)) = self.t.instance_for(r, tr, &x) else { continue };
            let Some((_, md)) = r.impls[imp.index()].methods.iter().find(|(n, _)| n == mname).cloned() else { continue };
            if !iargs.is_empty() {
                ok = false;
                continue;
            }
            let Some(ty) = self.type_map.get(tid).copied() else { continue };
            if self.prog.core_impls.iter().any(|c| c.ty == ty && c.trait_ == ct) {
                continue;
            }
            let func = self.instance(md, iargs);
            self.prog.core_impls.push(CoreImpl { ty, trait_: ct, func });
        }
        ok
    }
}
