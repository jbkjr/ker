//! Core IR → MIR lowering (v0.2b Wave 2b-3B).
//!
//! Turns the monomorphic, closure-converted, A-normal-form [`core_ir`]
//! program into the verified [`Mir`] that `lower_lir` consumes:
//!
//! * **Types.** Core IR erases some types to `?` ([`IrType::Erased`]) even
//!   where they are known (struct field reads, handler-state plumbing). A
//!   refinement pass recovers them from data flow; what stays genuinely
//!   dynamic (operation-polymorphic effect positions such as `fail(m) -> a`)
//!   becomes the erased runtime `Value`, boxed and unboxed (checked) at the
//!   boundary. ADT instances and effect instances are monomorphized to one
//!   MIR symbol each; ADTs get a [`AdtRepr`] (Dual / Pod / Heap).
//! * **Mutable locals** (`var`, IR `Assign`) become SSA: loops thread their
//!   assigned variables as loop parameters, and nested non-tail expressions
//!   return them alongside their value.
//! * **Closures** become `Lambda`s over direct calls of the lifted function;
//!   every first-class function type is effect-polymorphic (takes evidence).
//! * **Handlers.** Body, return, `Never` and `finally` pieces are inlined;
//!   `Tail`/`Once` clauses are inlined with their captures packed into the
//!   handler state (clause functions cannot capture natively). Clause shapes
//!   are re-checked here, independently of the front end's hint.
//! * **Builtins** map to MIR primitives, typed runtime ops ([`RtOp`]) and
//!   synthesized per-type `show` / `compare` helpers.
//!
//! Nothing falls back silently: anything this lowering cannot express is
//! `E_NATIVE_UNSUPPORTED` with the responsible source location. Every walk
//! over a `let` chain is a loop, so stack use is bounded by expression
//! nesting, never by function length.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::core_ir::{self as ir, Atom, FnId, IrExpr, IrRhs, IrType, LocalId};
use crate::lir::{self, RtOp, TrapCode};
use crate::mir::{
    AdtDecl, AdtRepr, Arg, BuiltinOp, CheckKind, Clause, Contract, Def, DefPath, EffectDecl, EffectOpDecl, Expr, FileId, GlobalDef, Handler, Instance, Label, Literal, Local, LoopId,
    Mir, Pattern, PromptId, ResumeKind, Row, Scheme, SpanId, SrcSpan, Sym, Ty, E, M, T,
};
use crate::native::{NativeError, NativeOptions};
use crate::span::Span;

const PKG: &str = "ker";

/// The result of lowering: the program plus the symbols the C back end
/// needs (the executable entry and, for `--shared`, the exports).
pub struct LoweredProgram {
    pub mir: Mir,
    pub entry: Option<Sym>,
    pub exports: Vec<Sym>,
    /// v0.4: the MIR symbol of each core IR function (by `FnId` index),
    /// `None` for functions the lowering dropped.
    pub fn_syms: Vec<Option<Sym>>,
}

/// Lower a verified core IR program to MIR.
pub fn lower_core_to_mir(program: &ir::Program, opts: &NativeOptions) -> Result<Mir, NativeError> {
    lower_core_to_mir_full(program, opts).map(|l| l.mir)
}

/// [`lower_core_to_mir`], also returning the entry and export symbols.
pub fn lower_core_to_mir_full(program: &ir::Program, opts: &NativeOptions) -> Result<LoweredProgram, NativeError> {
    let mut lx = Lx::new(program, opts);
    lx.run()?;
    let entry = program.entry.and_then(|f| lx.fsym[f.index()].clone());
    let exports = lx.exports.clone();
    let fn_syms = lx.fsym.clone();
    let mir = lx.finish();
    Ok(LoweredProgram { mir, entry, exports, fn_syms })
}

// ---------------------------------------------------------------------------
// Small helpers

fn sym(ns: &str, path: Vec<String>) -> Sym {
    Sym(PKG.into(), vec!["prog".into()], DefPath { namespace: ns.into(), path, disambiguator: 0 })
}

fn prim_sym(name: &str) -> Sym {
    Sym(PKG.into(), vec![], DefPath { namespace: "type".into(), path: vec![name.into()], disambiguator: 0 })
}

fn has_erased(t: &IrType) -> bool {
    match t {
        IrType::Erased => true,
        IrType::Array(x) => has_erased(x),
        IrType::Tuple(ts) | IrType::Adt(_, ts) => ts.iter().any(has_erased),
        IrType::Record(fs) => fs.iter().any(|(_, t)| has_erased(t)),
        IrType::Fn(ps, r) | IrType::Cont(ps, r) => ps.iter().any(has_erased) || has_erased(r),
        _ => false,
    }
}

/// Combine two descriptions of the same value's type, preferring concrete
/// information over `Erased`. On a structural conflict the first wins.
fn merge(a: &IrType, b: &IrType) -> IrType {
    match (a, b) {
        (IrType::Erased, x) | (x, IrType::Erased) => x.clone(),
        (IrType::Array(x), IrType::Array(y)) => IrType::Array(Box::new(merge(x, y))),
        (IrType::Tuple(x), IrType::Tuple(y)) if x.len() == y.len() => IrType::Tuple(x.iter().zip(y).map(|(p, q)| merge(p, q)).collect()),
        (IrType::Adt(i, x), IrType::Adt(j, y)) if i == j && x.len() == y.len() => IrType::Adt(*i, x.iter().zip(y).map(|(p, q)| merge(p, q)).collect()),
        (IrType::Record(x), IrType::Record(y)) if x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.0 == q.0) => {
            IrType::Record(x.iter().zip(y).map(|(p, q)| (p.0.clone(), merge(&p.1, &q.1))).collect())
        }
        (IrType::Fn(p1, r1), IrType::Fn(p2, r2)) if p1.len() == p2.len() => IrType::Fn(p1.iter().zip(p2).map(|(p, q)| merge(p, q)).collect(), Box::new(merge(r1, r2))),
        (IrType::Cont(p1, r1), IrType::Cont(p2, r2)) if p1.len() == p2.len() => IrType::Cont(p1.iter().zip(p2).map(|(p, q)| merge(p, q)).collect(), Box::new(merge(r1, r2))),
        (x, _) => x.clone(),
    }
}

fn atom_key(a: &Atom) -> Option<LocalId> {
    match a {
        Atom::Local(l) => Some(*l),
        _ => None,
    }
}

/// The refined signature of a function: captures, params, result.
#[derive(Clone, Debug, PartialEq)]
struct FnSig {
    caps: Vec<IrType>,
    params: Vec<IrType>,
    ret: IrType,
}

/// How a value of some type is represented natively (mirrors `lower_lir`'s
/// type mapping, which decides copy vs owned).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    I64,
    F64,
    Unit,
    Bool,
    /// Sized integer / char scalar (converted through `I64` when erased).
    Sized(lir::ScalarKind),
    F32,
    /// Copy aggregate (Pod/Dual ADT, all-copy tuple or record).
    Pod,
    /// Refcounted reference.
    Ref,
    /// Erased runtime value.
    Val,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArrKind {
    F64,
    I64,
    Val,
}

// ---------------------------------------------------------------------------
// The lowering context

struct Lx<'p> {
    p: &'p ir::Program,
    shared: bool,
    mir: Mir,
    ty_intern: HashMap<String, T>,
    /// Reachable functions (from `main`, globals, and exports).
    reach: Vec<bool>,
    /// MIR symbol of each lowered (non-inlined) function.
    fsym: Vec<Option<Sym>>,
    /// Functions that may perform effects (take evidence).
    effectful: Vec<bool>,
    /// Refined signatures.
    sigs: Vec<FnSig>,
    /// Refined local types per function.
    ltys: Vec<Vec<IrType>>,
    exports: Vec<Sym>,
    /// ADT instances: key → (type sym, ctor syms, ir type).
    adts: HashMap<String, (Sym, Vec<Sym>)>,
    adt_order: Vec<String>,
    /// Effect instances: key → effect sym.
    effs: HashMap<String, (Sym, Vec<Sym>)>,
    /// Boxing ADTs for copy aggregates stored in erased slots.
    boxes: HashMap<String, (Sym, Sym)>,
    eff_label: Label,
    spans: HashMap<(u32, usize, usize), SpanId>,
    next_local: u32,
    next_loop: u32,
    next_prompt: u32,
    /// Synthesized helpers: key → sym; queued bodies to build.
    helpers: HashMap<String, Sym>,
    helper_queue: Vec<(u32, Span, Sym, Helper, IrType)>,
    /// Cache of type classes by key.
    class_cache: HashMap<String, Class>,
    /// Scoped handler sites whose enclosing function is recursive.
    recursive: Vec<bool>,
    /// Functions whose body is inlined into a handler (handler pieces).
    inlined: Vec<bool>,
    /// Global index → MIR global slot.
    globals: Vec<u32>,
    /// Usage-refined effect operation slot types.
    slots: HashMap<String, Slot>,
    /// Scoped handler sites: (effect, effect args); positional cap
    /// provenance of each function's captures ++ params.
    sites: Vec<(ir::EffectIdx, Vec<IrType>)>,
    site_of: HashMap<(u32, usize), usize>,
    site_eff: HashMap<usize, (Sym, Vec<Sym>)>,
    /// Effects some `handle` in the program handles (by effect index).
    handled_effects: HashSet<u32>,
    /// MIR `Check` sites that trap with a specific code and message.
    traps: BTreeMap<SpanId, (TrapCode, String)>,
    /// Symbols of definitions that never perform effects.
    pure_syms: HashSet<Sym>,
    /// Scoped-handle provenance: (function, local) → site (`usize::MAX`
    /// when ambiguous).
    cap_site: HashMap<(u32, u32), usize>,
    /// Synthesized helpers call effectful user `Show`/`Eq`/`Ord` impls.
    helpers_eff: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Helper {
    Show,
    /// Structural three-way comparison (`-1`/`0`/`1`).
    Cmp,
    /// Like `Cmp`, but for `==`/`!=` (prefers a user `Eq` impl).
    Eq,
    /// Three-way comparison (`-1`/`0`/`1`) over any comparable element type
    /// (scalars, Pods, ADTs, collections) for native `kt_v6_list_sort`.
    ListCmp,
    /// Direct user `impl Ord[T]` three-way comparison (`-1`/`0`/`1`) for
    /// native `kt_v6_list_sort` when `merge_sorted<T>` calls `FnId` directly.
    ListOrd(FnId),
}

impl<'p> Lx<'p> {
    fn new(p: &'p ir::Program, opts: &NativeOptions) -> Self {
        let n = p.functions.len();
        let mut mir = Mir { files: p.sources.clone(), ..Mir::default() };
        if mir.files.is_empty() {
            mir.files.push("<unknown>".into());
        }
        Lx {
            p,
            shared: opts.shared,
            mir,
            ty_intern: HashMap::new(),
            reach: vec![false; n],
            fsym: vec![None; n],
            effectful: vec![false; n],
            sigs: p.functions.iter().map(|f| FnSig { caps: f.captures.iter().map(|c| c.1.clone()).collect(), params: f.params.iter().map(|c| c.1.clone()).collect(), ret: f.ret.clone() }).collect(),
            ltys: vec![Vec::new(); n],
            exports: Vec::new(),
            adts: HashMap::new(),
            adt_order: Vec::new(),
            effs: HashMap::new(),
            boxes: HashMap::new(),
            eff_label: Label { effect: sym("effect", vec!["Effects".into()]), args: vec![], instance: Instance::Ambient },
            spans: HashMap::new(),
            next_local: 0,
            next_loop: 0,
            next_prompt: 0,
            helpers: HashMap::new(),
            helper_queue: Vec::new(),
            class_cache: HashMap::new(),
            recursive: vec![false; n],
            inlined: vec![false; n],
            globals: Vec::new(),
            slots: HashMap::new(),
            sites: Vec::new(),
            site_of: HashMap::new(),
            site_eff: HashMap::new(),
            handled_effects: {
                let mut set = HashSet::new();
                for f in &p.functions {
                    each_handler(&f.body, &mut |h| {
                        set.insert(h.effect.index() as u32);
                    });
                }
                set
            },
            traps: BTreeMap::new(),
            pure_syms: HashSet::new(),
            cap_site: HashMap::new(),
            helpers_eff: false,
        }
    }

    fn unsupported(&self, src: u32, span: Span, msg: impl Into<String>) -> NativeError {
        NativeError { code: "E_NATIVE_UNSUPPORTED".into(), message: msg.into(), source: Some(src), span: Some(span) }
    }

    fn internal(&self, src: u32, span: Span, msg: impl Into<String>) -> NativeError {
        NativeError { code: "E_INTERNAL_IR".into(), message: msg.into(), source: Some(src), span: Some(span) }
    }

    fn fresh_local(&mut self) -> Local {
        let l = Local(self.next_local);
        self.next_local += 1;
        l
    }

    fn fresh_loop(&mut self) -> LoopId {
        let l = LoopId(self.next_loop);
        self.next_loop += 1;
        l
    }

    fn span(&mut self, src: u32, s: Span) -> SpanId {
        let key = (src, s.start, s.end);
        if let Some(&id) = self.spans.get(&key) {
            return id;
        }
        let file = if (src as usize) < self.mir.files.len() { src } else { 0 };
        let (a, b) = (s.start.min(u32::MAX as usize) as u32, s.end.min(u32::MAX as usize) as u32);
        let id = SpanId(self.mir.spans.len() as u32);
        self.mir.spans.push(SrcSpan { file: FileId(file), start_byte: a.min(b), end_byte: b.max(a) });
        self.spans.insert(key, id);
        id
    }

    /// A fresh span id (distinct trap sites need distinct ids).
    fn unique_span(&mut self, src: u32, s: Span) -> SpanId {
        let file = if (src as usize) < self.mir.files.len() { src } else { 0 };
        let (a, b) = (s.start.min(u32::MAX as usize) as u32, s.end.min(u32::MAX as usize) as u32);
        let id = SpanId(self.mir.spans.len() as u32);
        self.mir.spans.push(SrcSpan { file: FileId(file), start_byte: a.min(b), end_byte: b.max(a) });
        id
    }

    // ---- types ------------------------------------------------------------

    fn intern(&mut self, ty: Ty) -> T {
        let key = format!("{ty:?}");
        if let Some(&t) = self.ty_intern.get(&key) {
            return t;
        }
        let t = T(self.mir.types.len() as u32);
        self.mir.types.push(ty);
        self.ty_intern.insert(key, t);
        t
    }

    fn t_prim(&mut self, name: &str) -> T {
        self.intern(Ty::App(prim_sym(name), vec![]))
    }

    fn t_unit(&mut self) -> T {
        self.t_prim("Unit")
    }

    fn t_value(&mut self) -> T {
        self.t_prim("Value")
    }

    fn row(&self, effectful: bool) -> Row {
        if effectful {
            Row { labels: vec![self.eff_label.clone()], tail: None }
        } else {
            Row::default()
        }
    }

    /// The MIR type of a (refined) IR type. `Erased` is `Value`; tuples,
    /// records and arrays may have `Value` components, but nominal and
    /// function types with an erased part cannot be represented natively.
    fn ty(&mut self, t: &IrType) -> Result<T, String> {
        Ok(match t {
            IrType::Int => self.t_prim("Int"),
            IrType::Float => self.t_prim("Float"),
            IrType::Bool => self.t_prim("Bool"),
            IrType::Cap(e) if self.is_dir_effect(*e) => self.t_prim("Dir"),
            IrType::Tensor(..) => self.t_prim("Tensor"),
            // v1.1: a `DeviceTensor[t, s, d]` (its type arguments phantom)
            // is a reference-counted `KtDevBox` runtime object.
            IrType::Adt(..) if self.is_device_tensor(t) => self.t_prim("DevBox"),
            // v1.2 Wave 3: a foreign handle is a `KtForeign` runtime object.
            IrType::Adt(..) if self.is_foreign(t) => self.t_prim("Foreign"),
            IrType::Unit | IrType::Cap(_) => self.t_unit(),
            IrType::I8 => self.t_prim("I8"),
            IrType::I16 => self.t_prim("I16"),
            IrType::I32 => self.t_prim("I32"),
            IrType::U8 => self.t_prim("U8"),
            IrType::U16 => self.t_prim("U16"),
            IrType::U32 => self.t_prim("U32"),
            IrType::U64 => self.t_prim("U64"),
            IrType::F32 => self.t_prim("F32"),
            IrType::Char => self.t_prim("Char"),
            IrType::String => self.intern(Ty::App(prim_sym("String"), vec![])),
            IrType::Bytes => self.intern(Ty::App(prim_sym("Bytes"), vec![])),
            IrType::Erased => self.t_value(),
            // Aggregates may carry dynamic (`Value`) components, converted at
            // their boundaries by `coerce`; a nominal or function type with an
            // erased part has no single native layout.
            IrType::Adt(..) | IrType::Fn(..) | IrType::Cont(..) if has_erased(t) => {
                return Err(format!("a value of partially erased type `{}`", self.type_name(t)))
            }
            IrType::Array(e) => {
                let et = self.ty(e)?;
                self.intern(Ty::App(prim_sym("Array"), vec![Arg::Type(et)]))
            }
            IrType::Tuple(ts) if ts.is_empty() => self.t_unit(),
            IrType::Tuple(ts) => {
                let mut v = Vec::with_capacity(ts.len());
                for x in ts {
                    v.push(self.ty(x)?);
                }
                self.intern(Ty::Tuple(v))
            }
            IrType::Record(fs) if fs.is_empty() => self.t_unit(),
            IrType::Record(fs) => {
                let mut v = Vec::with_capacity(fs.len());
                for (n, x) in fs {
                    v.push((n.clone(), self.ty(x)?));
                }
                self.intern(Ty::Record((v, None)))
            }
            IrType::Adt(..) if self.rt_coll(t).is_some() => {
                let c = self.rt_coll(t).expect("checked");
                self.coll_ty(&c)?
            }
            IrType::Adt(..) => {
                let s = self.adt(t)?;
                self.intern(Ty::App(s, vec![]))
            }
            IrType::Fn(ps, r) => {
                let mut v = Vec::with_capacity(ps.len());
                for x in ps {
                    v.push(self.ty(x)?);
                }
                let rt = self.ty(r)?;
                let row = self.row(true);
                self.intern(Ty::Fn(v, rt, row))
            }
            // A first-class continuation is a closure over its resume value
            // (v0.3): `k(v)` resumes it. A stateful handler's continuation
            // also takes the new state, which only its own clause passes.
            IrType::Cont(ps, r) => {
                let Some(p0) = ps.first() else { return Err("a continuation without a resume value".into()) };
                let v = vec![self.ty(p0)?];
                let rt = self.ty(r)?;
                let row = self.row(true);
                self.intern(Ty::Fn(v, rt, row))
            }
            IrType::Param(_) => return Err("an unsubstituted type parameter".into()),
        })
    }

    fn type_name(&self, t: &IrType) -> String {
        crate::eval::type_name(self.p, t)
    }

    /// The MIR symbol of an ADT instance, declaring it on first use.
    fn adt(&mut self, t: &IrType) -> Result<Sym, String> {
        let IrType::Adt(idx, args) = t else { return Err("not a data type".into()) };
        if self.rt_coll(t).is_some() {
            return Err(format!("the representation of the runtime collection `{}`", self.type_name(t)));
        }
        let key = format!("{t:?}");
        if let Some((s, _)) = self.adts.get(&key) {
            return Ok(s.clone());
        }
        let td = &self.p.types[idx.index()];
        // Constructor tags are 16-bit in the native object header.
        if td.ctors.len() > usize::from(u16::MAX) + 1 {
            return Err(format!("the data type `{}` with {} constructors (at most 65536)", td.name, td.ctors.len()));
        }
        let n = self.adts.len();
        let base = format!("{}#{}", td.name, n);
        let tsym = sym("type", vec![base.clone()]);
        let ctor_syms: Vec<Sym> = td.ctors.iter().map(|c| sym("ctor", vec![base.clone(), format!("{}#c", c.name)])).collect();
        // Reserve before resolving fields (recursive types).
        self.adts.insert(key.clone(), (tsym.clone(), ctor_syms.clone()));
        self.adt_order.push(key.clone());
        let mut variants = Vec::with_capacity(td.ctors.len());
        for (c, cs) in td.ctors.iter().zip(&ctor_syms) {
            let mut fields = Vec::with_capacity(c.fields.len());
            for f in &c.fields {
                let ft = f.subst(args);
                fields.push(self.ty(&ft)?);
            }
            variants.push(crate::mir::VariantDecl { name: cs.clone(), tag: c.tag as u16, fields });
        }
        self.mir.adts.insert(tsym.clone(), AdtDecl { repr: AdtRepr::Heap, variants });
        Ok(tsym)
    }

    fn ctor_sym(&mut self, t: &IrType, tag: u32) -> Result<Sym, String> {
        self.adt(t)?;
        let key = format!("{t:?}");
        Ok(self.adts[&key].1[tag as usize].clone())
    }

    /// Field types of constructor `tag` of ADT instance `t`.
    fn ctor_fields(&self, t: &IrType, tag: u32) -> Vec<IrType> {
        let IrType::Adt(idx, args) = t else { return vec![] };
        self.p.types[idx.index()].ctors.get(tag as usize).map(|c| c.fields.iter().map(|f| f.subst(args)).collect()).unwrap_or_default()
    }

    /// Decide every ADT's representation (after all instances are known).
    fn classify_adts(&mut self) {
        // Least fixpoint: a single-constructor type is Pod when all its
        // fields are copy; zero-field types stay Heap (immortal singletons).
        let keys = self.adt_order.clone();
        let mut pod: HashSet<Sym> = HashSet::new();
        let mut pod_bytes: HashMap<Sym, u64> = HashMap::new();
        loop {
            let mut changed = false;
            for k in &keys {
                let s = self.adts[k].0.clone();
                if pod.contains(&s) {
                    continue;
                }
                let decl = &self.mir.adts[&s];
                if decl.variants.len() != 1 || decl.variants[0].fields.is_empty() {
                    continue;
                }
                if decl.variants[0].fields.iter().all(|&f| self.t_is_copy(f, &pod)) {
                    // Bounded Pod size: a Pod lives in C stack frames and is
                    // copied by value, so a large all-copy struct (e.g. 2 MiB
                    // of nested `Float`s) is boxed on the heap instead.
                    let size = decl.variants[0].fields.iter().map(|&f| self.t_pod_bytes(f, &pod_bytes)).fold(Some(0u64), |a, b| Some(a?.checked_add(b?)?));
                    match size {
                        Some(n) if n <= MAX_POD_BYTES => {
                            pod_bytes.insert(s.clone(), n);
                            pod.insert(s);
                            changed = true;
                        }
                        _ => {}
                    }
                }
            }
            if !changed {
                break;
            }
        }
        for k in &keys {
            let s = self.adts[k].0.clone();
            if !pod.contains(&s) {
                continue;
            }
            let f64t = self.ty_intern.get(&format!("{:?}", Ty::App(prim_sym("Float"), vec![]))).copied();
            let decl = self.mir.adts.get_mut(&s).unwrap();
            let fs = &decl.variants[0].fields;
            decl.repr = if fs.len() == 2 && f64t.is_some() && fs.iter().all(|&f| Some(f) == f64t) { AdtRepr::Dual } else { AdtRepr::Pod };
        }
        self.class_cache.clear();
    }

    /// Byte size (8-byte slots, an upper bound on the C layout) of a copy
    /// type whose Pod components are sized in `sizes`.
    fn t_pod_bytes(&self, t: T, sizes: &HashMap<Sym, u64>) -> Option<u64> {
        match &self.mir.types[t.index()] {
            Ty::App(s, args) if args.is_empty() && s.0 == PKG && s.1.is_empty() && matches!(s.2.path[0].as_str(), "Int" | "Float" | "Bool" | "Unit" | "I8" | "I16" | "I32" | "U8" | "U16" | "U32" | "U64" | "F32" | "Char") => Some(8),
            Ty::App(s, _) => sizes.get(s).copied(),
            Ty::Tuple(ts) => ts.iter().map(|&x| self.t_pod_bytes(x, sizes)).fold(Some(0u64), |a, b| Some(a?.checked_add(b?)?)),
            Ty::Record((fs, _)) => fs.iter().map(|(_, x)| self.t_pod_bytes(*x, sizes)).fold(Some(0u64), |a, b| Some(a?.checked_add(b?)?)),
            _ => None,
        }
    }

    fn t_is_copy(&self, t: T, pod: &HashSet<Sym>) -> bool {
        match &self.mir.types[t.index()] {
            Ty::App(s, args) if args.is_empty() && s.0 == PKG && s.1.is_empty() => {
                matches!(s.2.path[0].as_str(), "Int" | "Float" | "Bool" | "Unit" | "I8" | "I16" | "I32" | "U8" | "U16" | "U32" | "U64" | "F32" | "Char")
            }
            Ty::App(s, _) => pod.contains(s),
            Ty::Tuple(ts) => ts.iter().all(|&x| self.t_is_copy(x, pod)),
            Ty::Record((fs, _)) => fs.iter().all(|(_, x)| self.t_is_copy(*x, pod)),
            _ => false,
        }
    }

    /// Native representation class of a (refined) IR type.
    fn class(&mut self, t: &IrType) -> Class {
        match t {
            IrType::Int => Class::I64,
            IrType::Float => Class::F64,
            IrType::Cap(e) if self.is_dir_effect(*e) => Class::Ref,
            IrType::Tensor(..) => Class::Ref,
            IrType::Adt(..) if self.is_device_tensor(t) || self.is_foreign(t) => Class::Ref,
            IrType::Unit | IrType::Cap(_) => Class::Unit,
            IrType::Bool => Class::Bool,
            IrType::I8 => Class::Sized(lir::ScalarKind::I8),
            IrType::I16 => Class::Sized(lir::ScalarKind::I16),
            IrType::I32 => Class::Sized(lir::ScalarKind::I32),
            IrType::U8 => Class::Sized(lir::ScalarKind::U8),
            IrType::U16 => Class::Sized(lir::ScalarKind::U16),
            IrType::U32 => Class::Sized(lir::ScalarKind::U32),
            IrType::U64 => Class::Sized(lir::ScalarKind::U64),
            IrType::Char => Class::Sized(lir::ScalarKind::Char),
            IrType::F32 => Class::F32,
            IrType::Erased => Class::Val,
            IrType::Tuple(ts) if ts.is_empty() => Class::Unit,
            IrType::Record(fs) if fs.is_empty() => Class::Unit,
            _ => {
                let key = format!("{t:?}");
                if let Some(&c) = self.class_cache.get(&key) {
                    return c;
                }
                let c = match self.ty(t) {
                    Ok(mt) => {
                        let pod: HashSet<Sym> = self.mir.adts.iter().filter(|(_, d)| d.repr != AdtRepr::Heap).map(|(s, _)| s.clone()).collect();
                        if self.t_is_copy(mt, &pod) {
                            Class::Pod
                        } else {
                            Class::Ref
                        }
                    }
                    Err(_) => Class::Ref,
                };
                self.class_cache.insert(key, c);
                c
            }
        }
    }

    fn arr_kind(&mut self, elem: &IrType) -> ArrKind {
        match self.class(elem) {
            Class::F64 => ArrKind::F64,
            Class::I64 => ArrKind::I64,
            _ => ArrKind::Val,
        }
    }

    /// The MIR effect symbol of an effect instance and its op symbols.
    fn effect(&mut self, eff: ir::EffectIdx, args: &[IrType]) -> Result<(Sym, Vec<Sym>), String> {
        let key = format!("{}:{:?}", eff.0, args);
        if let Some(x) = self.effs.get(&key) {
            return Ok(x.clone());
        }
        let ed = &self.p.effects[eff.index()];
        let n = self.effs.len();
        let base = format!("{}#{}", ed.name, n);
        let esym = sym("effect", vec![base.clone()]);
        let ops: Vec<Sym> = ed.ops.iter().map(|o| sym("op", vec![base.clone(), o.name.clone()])).collect();
        self.effs.insert(key, (esym.clone(), ops.clone()));
        let mut decls = Vec::with_capacity(ed.ops.len());
        for (oi, (o, os)) in ed.ops.iter().zip(&ops).enumerate() {
            let (pts, rt) = self.op_types(eff, args, oi as u32);
            let mut params = Vec::with_capacity(o.params.len());
            for pt in &pts {
                params.push(self.ty(pt)?);
            }
            let result = self.ty(&rt)?;
            decls.push(EffectOpDecl { name: os.clone(), params, result, abort: o.abort });
        }
        self.mir.effects.insert(esym.clone(), EffectDecl { ops: decls });
        if ed.host {
            let table: Vec<Option<RtOp>> = ed
                .ops
                .iter()
                .map(|o| match o.name.as_str() {
                    "println" => Some(RtOp::HostPrintln),
                    "print" => Some(RtOp::HostPrint),
                    "eprintln" => Some(RtOp::HostEprintln),
                    "eprint" => Some(RtOp::HostEprint),
                    "read_line" => Some(RtOp::HostReadLine),
                    "now_ms" => Some(RtOp::HostNowMs),
                    "uniform" => Some(RtOp::HostRandUniform),
                    "rand_int" => Some(RtOp::HostRandInt),
                    "bench_reset_stats" => Some(RtOp::HostBenchResetStats),
                    "bench_report_stats" if self.p.device.used => Some(RtOp::Device(lir::DevRt::ReportStats)),
                    "bench_report_stats" => Some(RtOp::HostBenchReportStats),
                    _ => None,
                })
                .collect();
            self.mir.host_effects.insert(esym.clone(), table);
        }
        Ok((esym, ops))
    }

    /// The MIR signature types of effect op `op` of an instance (params,
    /// result), as IR types (erased positions are `Value`).
    fn op_types(&self, eff: ir::EffectIdx, args: &[IrType], op: u32) -> (Vec<IrType>, IrType) {
        let o = &self.p.effects[eff.index()].ops[op as usize];
        let n = o.params.len();
        ((0..n).map(|i| slot_ty(self.p, &self.slots, eff, args, op, i)).collect(), slot_ty(self.p, &self.slots, eff, args, op, n))
    }

    /// A heap ADT boxing a copy aggregate for storage in an erased slot.
    fn box_adt(&mut self, t: &IrType) -> Result<(Sym, Sym, IrType), String> {
        let key = format!("{t:?}");
        let mt = self.ty(t)?;
        if let Some((a, c)) = self.boxes.get(&key) {
            return Ok((a.clone(), c.clone(), t.clone()));
        }
        let n = self.boxes.len();
        let a = sym("type", vec![format!("Box#{n}")]);
        let c = sym("ctor", vec![format!("Box#{n}"), "Box#c".into()]);
        // Never classified (not in `adt_order`): always a heap cell.
        self.mir.adts.insert(a.clone(), AdtDecl { repr: AdtRepr::Heap, variants: vec![crate::mir::VariantDecl { name: c.clone(), tag: 0, fields: vec![mt] }] });
        self.boxes.insert(key, (a.clone(), c.clone()));
        Ok((a, c, t.clone()))
    }

    fn finish(mut self) -> Mir {
        self.mir.traps = std::mem::take(&mut self.traps);
        compact(&mut self.mir);
        foreign_closure(&mut self.mir);
        self.mir
    }
}

/// v1.2 Wave 3: each definition's `foreign` set, the externs it calls
/// directly or through the definitions it references (the verifier checks
/// this transitive closure).
fn foreign_closure(mir: &mut Mir) {
    if mir.externs.is_empty() {
        return;
    }
    let mut direct: BTreeMap<Sym, (BTreeSet<Sym>, BTreeSet<Sym>)> = BTreeMap::new();
    for (s, d) in &mir.defs {
        let (mut fx, mut refs) = (BTreeSet::new(), BTreeSet::new());
        let mut stack: Vec<E> = vec![d.body];
        stack.extend(d.contracts.iter().map(|c| c.pred));
        let mut seen = BTreeSet::new();
        while let Some(e) = stack.pop() {
            if !seen.insert(e) {
                continue;
            }
            match &mir.exprs[e.index()].op {
                M::CallExtern(x, _) => {
                    fx.insert(x.clone());
                }
                M::Ref(r, _) => {
                    refs.insert(r.clone());
                }
                _ => {}
            }
            each_child(&mir.exprs[e.index()].op, &mut |c| stack.push(c));
        }
        direct.insert(s.clone(), (fx, refs));
    }
    let mut closure: BTreeMap<Sym, BTreeSet<Sym>> = direct.iter().map(|(s, (f, _))| (s.clone(), f.clone())).collect();
    for (s, i) in &mir.imports {
        closure.insert(s.clone(), i.executed_foreign.union(&i.latent_foreign).cloned().collect());
    }
    loop {
        let old = closure.clone();
        for (s, (_, refs)) in &direct {
            for r in refs {
                if let Some(f) = old.get(r) {
                    closure.get_mut(s).unwrap().extend(f.iter().cloned());
                }
            }
        }
        if old == closure {
            break;
        }
    }
    for (s, d) in mir.defs.iter_mut() {
        d.foreign = closure.remove(s).unwrap_or_default();
    }
}

/// Drop unreferenced type and expression arena entries (the verifier
/// rejects them) and renumber the survivors.
fn compact(mir: &mut Mir) {
    // Expressions: mark from defs (iteratively).
    let ne = mir.exprs.len();
    let mut live_e = vec![false; ne];
    let mut stack: Vec<E> = Vec::new();
    for d in mir.defs.values() {
        stack.push(d.body);
        for c in &d.contracts {
            stack.push(c.pred);
        }
    }
    while let Some(e) = stack.pop() {
        if live_e[e.index()] {
            continue;
        }
        live_e[e.index()] = true;
        each_child(&mir.exprs[e.index()].op, &mut |c| stack.push(c));
    }
    let mut emap = vec![E(u32::MAX); ne];
    let mut new_exprs = Vec::with_capacity(ne);
    for (i, ex) in std::mem::take(&mut mir.exprs).into_iter().enumerate() {
        if live_e[i] {
            emap[i] = E(new_exprs.len() as u32);
            new_exprs.push(ex);
        }
    }
    for ex in &mut new_exprs {
        remap_children(&mut ex.op, &|e| emap[e.index()]);
    }
    for d in mir.defs.values_mut() {
        d.body = emap[d.body.index()];
        for c in &mut d.contracts {
            c.pred = emap[c.pred.index()];
        }
    }
    mir.exprs = new_exprs;

    // Types: mark from every root.
    let nt = mir.types.len();
    let mut live_t = vec![false; nt];
    let mut tstack: Vec<T> = Vec::new();
    for ex in &mir.exprs {
        tstack.push(ex.ty);
        if let M::Handle(h) = &ex.op {
            label_types(&h.label, &mut tstack);
        }
        if let M::Perform(l, _, _) | M::Mask(l, _, _) | M::Dup(l, _) = &ex.op {
            label_types(l, &mut tstack);
        }
        if let M::Ref(_, args) = &ex.op {
            args_types(args, &mut tstack);
        }
    }
    for d in mir.defs.values() {
        tstack.push(d.sig.ty);
    }
    for x in mir.externs.values() {
        tstack.push(x.sig.ty);
    }
    for a in mir.adts.values() {
        for v in &a.variants {
            tstack.extend(v.fields.iter().copied());
        }
    }
    for e in mir.effects.values() {
        for o in &e.ops {
            tstack.extend(o.params.iter().copied());
            tstack.push(o.result);
        }
    }
    for g in &mir.globals {
        tstack.push(g.ty);
    }
    while let Some(t) = tstack.pop() {
        if live_t[t.index()] {
            continue;
        }
        live_t[t.index()] = true;
        match &mir.types[t.index()] {
            Ty::Var(_) => {}
            Ty::App(_, a) => args_types(a, &mut tstack),
            Ty::Tuple(ts) => tstack.extend(ts.iter().copied()),
            Ty::Record((fs, _)) => tstack.extend(fs.iter().map(|f| f.1)),
            Ty::Fn(ps, r, row) => {
                tstack.extend(ps.iter().copied());
                tstack.push(*r);
                for l in &row.labels {
                    label_types(l, &mut tstack);
                }
            }
            Ty::Assoc(_, x) => tstack.push(*x),
            Ty::Cont(a, b, _, _, _) => {
                tstack.push(*a);
                tstack.push(*b);
            }
        }
    }
    let mut tmap = vec![T(u32::MAX); nt];
    let mut new_types = Vec::with_capacity(nt);
    for (i, ty) in std::mem::take(&mut mir.types).into_iter().enumerate() {
        if live_t[i] {
            tmap[i] = T(new_types.len() as u32);
            new_types.push(ty);
        }
    }
    let m = |t: T| tmap[t.index()];
    for ty in &mut new_types {
        remap_ty(ty, &m);
    }
    mir.types = new_types;
    for ex in &mut mir.exprs {
        ex.ty = m(ex.ty);
        match &mut ex.op {
            M::Handle(h) => remap_label(&mut h.label, &m),
            M::Perform(l, _, _) | M::Mask(l, _, _) | M::Dup(l, _) => remap_label(l, &m),
            M::Ref(_, args) => remap_args(args, &m),
            _ => {}
        }
    }
    for d in mir.defs.values_mut() {
        d.sig.ty = m(d.sig.ty);
    }
    for x in mir.externs.values_mut() {
        x.sig.ty = m(x.sig.ty);
    }
    for a in mir.adts.values_mut() {
        for v in &mut a.variants {
            for f in &mut v.fields {
                *f = m(*f);
            }
        }
    }
    for e in mir.effects.values_mut() {
        for o in &mut e.ops {
            for p in &mut o.params {
                *p = m(*p);
            }
            o.result = m(o.result);
        }
    }
    for g in &mut mir.globals {
        g.ty = m(g.ty);
    }
}

fn label_types(l: &Label, out: &mut Vec<T>) {
    args_types(&l.args, out);
}

fn args_types(a: &[Arg], out: &mut Vec<T>) {
    for x in a {
        match x {
            Arg::Type(t) => out.push(*t),
            Arg::Record((fs, _)) => out.extend(fs.iter().map(|f| f.1)),
            Arg::Effects(r) => {
                for l in &r.labels {
                    label_types(l, out);
                }
            }
        }
    }
}

fn remap_args(a: &mut [Arg], m: &dyn Fn(T) -> T) {
    for x in a {
        match x {
            Arg::Type(t) => *t = m(*t),
            Arg::Record((fs, _)) => {
                for f in fs {
                    f.1 = m(f.1);
                }
            }
            Arg::Effects(r) => {
                for l in &mut r.labels {
                    remap_label(l, m);
                }
            }
        }
    }
}

fn remap_label(l: &mut Label, m: &dyn Fn(T) -> T) {
    remap_args(&mut l.args, m);
}

fn remap_ty(ty: &mut Ty, m: &dyn Fn(T) -> T) {
    match ty {
        Ty::Var(_) => {}
        Ty::App(_, a) => remap_args(a, m),
        Ty::Tuple(ts) => {
            for t in ts {
                *t = m(*t);
            }
        }
        Ty::Record((fs, _)) => {
            for f in fs {
                f.1 = m(f.1);
            }
        }
        Ty::Fn(ps, r, row) => {
            for t in ps {
                *t = m(*t);
            }
            *r = m(*r);
            for l in &mut row.labels {
                remap_label(l, m);
            }
        }
        Ty::Assoc(_, x) => *x = m(*x),
        Ty::Cont(a, b, _, _, _) => {
            *a = m(*a);
            *b = m(*b);
        }
    }
}

/// Visit the direct child expressions of an op.
fn each_child(op: &M, f: &mut dyn FnMut(E)) {
    match op {
        M::Lit(_) | M::Var(_) | M::Ref(..) | M::GetGlobal(_) => {}
        M::Let(_, a, b) => {
            f(*a);
            f(*b);
        }
        M::Lambda(_, b) | M::Field(b, _) | M::Break(_, b) | M::Mask(_, _, b) | M::Dup(_, b) => f(*b),
        M::Call(g, args) => {
            f(*g);
            args.iter().for_each(|a| f(*a));
        }
        M::Prim(_, args) | M::Construct(_, args) | M::Continue(_, args) | M::Perform(_, _, args) | M::CallExtern(_, args) | M::Rt(_, args) => args.iter().for_each(|a| f(*a)),
        M::Match(s, arms) => {
            f(*s);
            arms.iter().for_each(|(_, b)| f(*b));
        }
        M::Loop(_, bs, b) => {
            bs.iter().for_each(|(_, a)| f(*a));
            f(*b);
        }
        M::Handle(h) => {
            if let Some((_, i)) = h.state {
                f(i);
            }
            f(h.body);
            f(h.ret.1);
            h.clauses.iter().for_each(|c| f(c.body));
            if let Some(x) = h.finally {
                f(x);
            }
        }
        M::Resume(_, a, b) => {
            f(*a);
            if let Some(b) = b {
                f(*b);
            }
        }
        M::Check(c) => f(c.pred),
    }
}

fn remap_children(op: &mut M, m: &dyn Fn(E) -> E) {
    match op {
        M::Lit(_) | M::Var(_) | M::Ref(..) | M::GetGlobal(_) => {}
        M::Let(_, a, b) => {
            *a = m(*a);
            *b = m(*b);
        }
        M::Lambda(_, b) | M::Field(b, _) | M::Break(_, b) | M::Mask(_, _, b) | M::Dup(_, b) => *b = m(*b),
        M::Call(g, args) => {
            *g = m(*g);
            args.iter_mut().for_each(|a| *a = m(*a));
        }
        M::Prim(_, args) | M::Construct(_, args) | M::Continue(_, args) | M::Perform(_, _, args) | M::CallExtern(_, args) | M::Rt(_, args) => args.iter_mut().for_each(|a| *a = m(*a)),
        M::Match(s, arms) => {
            *s = m(*s);
            arms.iter_mut().for_each(|(_, b)| *b = m(*b));
        }
        M::Loop(_, bs, b) => {
            bs.iter_mut().for_each(|(_, a)| *a = m(*a));
            *b = m(*b);
        }
        M::Handle(h) => {
            if let Some((_, i)) = &mut h.state {
                *i = m(*i);
            }
            h.body = m(h.body);
            h.ret.1 = m(h.ret.1);
            h.clauses.iter_mut().for_each(|c| c.body = m(c.body));
            if let Some(x) = &mut h.finally {
                *x = m(*x);
            }
        }
        M::Resume(_, a, b) => {
            *a = m(*a);
            if let Some(b) = b {
                *b = m(*b);
            }
        }
        M::Check(c) => c.pred = m(c.pred),
    }
}

// ---------------------------------------------------------------------------
// Analysis: reachability, effects, type refinement

/// Conflict-detecting merge: `None` when the two types disagree.
fn merge_checked(a: &IrType, b: &IrType) -> Option<IrType> {
    match (a, b) {
        (IrType::Erased, x) | (x, IrType::Erased) => Some(x.clone()),
        (IrType::Array(x), IrType::Array(y)) => Some(IrType::Array(Box::new(merge_checked(x, y)?))),
        (IrType::Tuple(x), IrType::Tuple(y)) if x.len() == y.len() => Some(IrType::Tuple(x.iter().zip(y).map(|(p, q)| merge_checked(p, q)).collect::<Option<_>>()?)),
        (IrType::Adt(i, x), IrType::Adt(j, y)) if i == j && x.len() == y.len() => Some(IrType::Adt(*i, x.iter().zip(y).map(|(p, q)| merge_checked(p, q)).collect::<Option<_>>()?)),
        (IrType::Record(x), IrType::Record(y)) if x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.0 == q.0) => {
            Some(IrType::Record(x.iter().zip(y).map(|(p, q)| merge_checked(&p.1, &q.1).map(|t| (p.0.clone(), t))).collect::<Option<_>>()?))
        }
        (IrType::Fn(p1, r1), IrType::Fn(p2, r2)) if p1.len() == p2.len() => {
            Some(IrType::Fn(p1.iter().zip(p2).map(|(p, q)| merge_checked(p, q)).collect::<Option<_>>()?, Box::new(merge_checked(r1, r2)?)))
        }
        (IrType::Cont(p1, r1), IrType::Cont(p2, r2)) if p1.len() == p2.len() => {
            Some(IrType::Cont(p1.iter().zip(p2).map(|(p, q)| merge_checked(p, q)).collect::<Option<_>>()?, Box::new(merge_checked(r1, r2)?)))
        }
        (x, y) if x == y => Some(x.clone()),
        _ => None,
    }
}

/// Solve the type parameters of a declared field type against an actual
/// argument type.
fn solve_params(decl: &IrType, actual: &IrType, out: &mut Vec<IrType>) {
    match (decl, actual) {
        (IrType::Param(i), a) => {
            let i = *i as usize;
            if i < out.len() {
                out[i] = merge(&out[i], a);
            }
        }
        (IrType::Array(x), IrType::Array(y)) => solve_params(x, y, out),
        (IrType::Tuple(x), IrType::Tuple(y)) | (IrType::Adt(_, x), IrType::Adt(_, y)) if x.len() == y.len() => {
            for (p, q) in x.iter().zip(y) {
                solve_params(p, q, out);
            }
        }
        (IrType::Record(x), IrType::Record(y)) if x.len() == y.len() => {
            for (p, q) in x.iter().zip(y) {
                solve_params(&p.1, &q.1, out);
            }
        }
        (IrType::Fn(p1, r1), IrType::Fn(p2, r2)) | (IrType::Cont(p1, r1), IrType::Cont(p2, r2)) if p1.len() == p2.len() => {
            for (p, q) in p1.iter().zip(p2) {
                solve_params(p, q, out);
            }
            solve_params(r1, r2, out);
        }
        _ => {}
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Slot {
    Unknown,
    Ty(IrType),
    Dyn,
}

impl Slot {
    fn add(&mut self, t: &IrType) -> bool {
        let new = match self {
            Slot::Dyn => return false,
            Slot::Unknown => Slot::Ty(t.clone()),
            Slot::Ty(a) => match merge_checked(a, t) {
                Some(m) => Slot::Ty(m),
                None => Slot::Dyn,
            },
        };
        if *self != new {
            *self = new;
            true
        } else {
            false
        }
    }
}

/// Per-iteration refinement state.
struct Refine<'a> {
    p: &'a ir::Program,
    sigs: &'a [FnSig],
    /// Evidence for callee signatures gathered this iteration.
    ev: Vec<Option<FnSig>>,
    slots: &'a mut HashMap<String, Slot>,
    slots_changed: bool,
    /// Local types of the function being refined.
    lt: Vec<IrType>,
    loops: HashMap<u32, IrType>,
    /// Locals bound to a `MakeClosure` of a known function.
    clo: HashMap<LocalId, FnId>,
}

fn slot_key(eff: ir::EffectIdx, args: &[IrType], op: u32, pos: usize) -> String {
    format!("{}:{:?}:{}:{}", eff.0, args, op, pos)
}

impl<'a> Refine<'a> {
    fn atom(&self, a: &Atom) -> IrType {
        match a {
            Atom::Local(l) => self.lt.get(l.index()).cloned().unwrap_or(IrType::Erased),
            Atom::Global(g) => self.p.globals[g.index()].ty.clone(),
            Atom::Int(_) => IrType::Int,
            Atom::Float(_) => IrType::Float,
            Atom::Bool(_) => IrType::Bool,
            Atom::Str(_) => IrType::String,
            Atom::Unit => IrType::Unit,
        }
    }

    fn evidence(&mut self, f: FnId, caps: Vec<IrType>, params: Option<Vec<IrType>>, ret: Option<IrType>) {
        let i = f.index();
        let cur = self.ev[i].get_or_insert_with(|| FnSig { caps: self.sigs[i].caps.clone(), params: self.sigs[i].params.clone(), ret: self.sigs[i].ret.clone() });
        for (c, t) in cur.caps.iter_mut().zip(&caps) {
            *c = merge(c, t);
        }
        if let Some(ps) = params {
            for (c, t) in cur.params.iter_mut().zip(&ps) {
                *c = merge(c, t);
            }
        }
        if let Some(r) = ret {
            cur.ret = merge(&cur.ret, &r);
        }
    }

    fn slot(&mut self, eff: ir::EffectIdx, args: &[IrType], op: u32, pos: usize, t: &IrType) {
        if matches!(t, IrType::Erased) {
            return;
        }
        let k = slot_key(eff, args, op, pos);
        if self.slots.entry(k).or_insert(Slot::Unknown).add(t) {
            self.slots_changed = true;
        }
    }

    /// The current type of an op slot (declared type, refined by usage).
    fn op_slot_ty(&self, eff: ir::EffectIdx, args: &[IrType], op: u32, pos: usize) -> IrType {
        slot_ty(self.p, self.slots, eff, args, op, pos)
    }

    fn call_indirect_ty(&self, callee: &Atom) -> IrType {
        match self.atom(callee) {
            IrType::Fn(_, r) => *r,
            _ => IrType::Erased,
        }
    }

    /// Seed the locals a function returns with its expected return type
    /// (iteratively along the let spine): a value built only from erased
    /// parts, such as a handler clause's answer, takes its type from how the
    /// answer is used.
    fn tail_hint(&mut self, e: &IrExpr, t: &IrType) {
        let mut stack = vec![e];
        while let Some(mut cur) = stack.pop() {
            while let IrExpr::Let { body, .. } = cur {
                cur = body;
            }
            match cur {
                IrExpr::Atom(Atom::Local(l)) => self.set(*l, t.clone()),
                IrExpr::Switch { arms, default, .. } => {
                    stack.extend(arms.iter().map(|a| &a.body));
                    stack.extend(default.as_deref());
                }
                _ => {}
            }
        }
    }

    fn set(&mut self, l: LocalId, t: IrType) {
        if let Some(x) = self.lt.get_mut(l.index()) {
            *x = merge(&t, x);
        }
    }

    /// Refine an expression; returns its result type.
    fn expr(&mut self, e: &IrExpr) -> IrType {
        let mut cur = e;
        loop {
            match cur {
                IrExpr::Let { var, ty, rhs, body } => {
                    if let IrRhs::MakeClosure { func, .. } = rhs {
                        self.clo.insert(*var, *func);
                    }
                    let rt = self.rhs(rhs, ty);
                    let t = merge(ty, &rt);
                    if let Some(x) = self.lt.get_mut(var.index()) {
                        *x = merge(&t, x);
                    }
                    // Backwards: a tuple whose type is known refines the
                    // components it was built from.
                    if let (IrRhs::Tuple(xs), Some(IrType::Tuple(ts))) = (rhs, self.lt.get(var.index()).cloned()) {
                        if xs.len() == ts.len() {
                            for (a, t) in xs.iter().zip(ts) {
                                if let Atom::Local(l) = a {
                                    self.set(*l, t);
                                }
                            }
                        }
                    }
                    cur = body;
                }
                IrExpr::Atom(a) => return self.atom(a),
                IrExpr::Switch { scrut, arms, default, .. } => {
                    let st = self.atom(scrut);
                    let mut out = IrType::Erased;
                    for arm in arms {
                        if let ir::SwitchPat::Ctor { ty, tag } = &arm.pat {
                            let st = match &st {
                                IrType::Adt(i, _) if i == ty => st.clone(),
                                _ => IrType::Adt(*ty, vec![IrType::Erased; self.p.types[ty.index()].params.len()]),
                            };
                            let fields: Vec<IrType> = match &st {
                                IrType::Adt(_, args) => self.p.types[ty.index()].ctors[*tag as usize].fields.iter().map(|f| f.subst(args)).collect(),
                                _ => vec![],
                            };
                            for (i, (l, bt)) in arm.bindings.iter().enumerate() {
                                let ft = fields.get(i).cloned().unwrap_or(IrType::Erased);
                                self.set(*l, merge(bt, &ft));
                            }
                        } else {
                            for (l, bt) in &arm.bindings {
                                self.set(*l, bt.clone());
                            }
                        }
                        let t = self.expr(&arm.body);
                        out = merge(&out, &t);
                    }
                    if let Some(d) = default {
                        let t = self.expr(d);
                        out = merge(&out, &t);
                    }
                    return out;
                }
                IrExpr::Trap { .. } | IrExpr::Hole { .. } => return IrType::Erased,
            }
        }
    }

    fn rhs(&mut self, rhs: &IrRhs, ann: &IrType) -> IrType {
        match rhs {
            IrRhs::Atom(a) => self.atom(a),
            IrRhs::Construct { ty, tag, args } => {
                let td = &self.p.types[ty.index()];
                let mut solved = vec![IrType::Erased; td.params.len()];
                if let IrType::Adt(i, a) = ann {
                    if i == ty && a.len() == solved.len() {
                        solved = a.clone();
                    }
                }
                let c = &td.ctors[*tag as usize];
                for (f, a) in c.fields.iter().zip(args) {
                    let at = self.atom(a);
                    solve_params(f, &at, &mut solved);
                }
                IrType::Adt(*ty, solved)
            }
            IrRhs::Tuple(xs) => IrType::Tuple(xs.iter().map(|a| self.atom(a)).collect()),
            IrRhs::Record(fs) => IrType::Record(fs.iter().map(|(n, a)| (n.clone(), self.atom(a))).collect()),
            IrRhs::RecordUpdate { base, .. } => self.atom(base),
            IrRhs::ArrayLit(xs) => {
                let mut e = match ann {
                    IrType::Array(t) => (**t).clone(),
                    _ => IrType::Erased,
                };
                for a in xs {
                    e = merge(&e, &self.atom(a));
                }
                IrType::Array(Box::new(e))
            }
            IrRhs::FieldGet { base, field } => {
                let bt = self.atom(base);
                match (field, &bt) {
                    (ir::Field::Index(i), IrType::Tuple(ts)) => ts.get(*i as usize).cloned().unwrap_or(IrType::Erased),
                    (ir::Field::Label(n), IrType::Record(fs)) => fs.iter().find(|f| &f.0 == n).map(|f| f.1.clone()).unwrap_or(IrType::Erased),
                    (ir::Field::Ctor(i), IrType::Adt(t, args)) => self.p.types[t.index()].ctors.first().and_then(|c| c.fields.get(*i as usize)).map(|f| f.subst(args)).unwrap_or(IrType::Erased),
                    _ => IrType::Erased,
                }
            }
            IrRhs::MakeClosure { func, captures } => {
                let caps = captures.iter().map(|a| self.atom(a)).collect();
                let (ps, r) = match ann {
                    IrType::Fn(ps, r) => (Some(ps.clone()), Some((**r).clone())),
                    _ => (None, None),
                };
                self.evidence(*func, caps, ps, r);
                let s = &self.sigs[func.index()];
                merge(ann, &IrType::Fn(s.params.clone(), Box::new(s.ret.clone())))
            }
            IrRhs::CallDirect { func, args } => {
                let f = &self.p.functions[func.index()];
                let at: Vec<IrType> = args.iter().map(|a| self.atom(a)).collect();
                let nc = f.captures.len();
                self.evidence(*func, at[..nc.min(at.len())].to_vec(), Some(at[nc.min(at.len())..].to_vec()), None);
                self.sigs[func.index()].ret.clone()
            }
            IrRhs::CallIndirect { callee, args } => {
                if let Some(f) = atom_key(callee).and_then(|c| self.clo.get(&c).copied()) {
                    let at: Vec<IrType> = args.iter().map(|a| self.atom(a)).collect();
                    self.evidence(f, Vec::new(), Some(at), None);
                }
                self.call_indirect_ty(callee)
            }
            IrRhs::Builtin { op: ir::BuiltinOp::OpenReadDir | ir::BuiltinOp::OpenWriteDir, .. } => {
                let IrRhs::Builtin { op, .. } = rhs else { unreachable!() };
                dir_result_ty(self.p, *op == ir::BuiltinOp::OpenWriteDir).unwrap_or(IrType::Erased)
            }
            IrRhs::Builtin { op, args, .. } => self.builtin(*op, args, ann),
            IrRhs::Perform { effect, op, args, effect_args, .. } => {
                for (i, a) in args.iter().enumerate() {
                    let t = self.atom(a);
                    self.slot(*effect, effect_args, *op, i, &t);
                }
                let n = args.len();
                self.slot(*effect, effect_args, *op, n, ann);
                self.op_slot_ty(*effect, effect_args, *op, n)
            }
            IrRhs::Handle(h) => self.handle(h, ann),
            IrRhs::Resume { k, args } => match self.atom(k) {
                IrType::Cont(ps, r) => {
                    let _ = ps;
                    *r
                }
                _ => {
                    let _ = args;
                    IrType::Erased
                }
            },
            IrRhs::ContractCheck { .. } | IrRhs::Assign { .. } | IrRhs::Break { .. } | IrRhs::Continue { .. } => {
                if let IrRhs::Assign { var, value } = rhs {
                    let t = self.atom(value);
                    self.set(*var, t);
                }
                if let IrRhs::Break { id, value } = rhs {
                    let t = self.atom(value);
                    let e = self.loops.entry(*id).or_insert(IrType::Erased);
                    *e = merge(e, &t);
                }
                IrType::Unit
            }
            IrRhs::Expr(inner) => self.expr(inner),
            IrRhs::Loop { id, body } => {
                self.loops.insert(*id, ann.clone());
                self.expr(body);
                self.loops.get(id).cloned().unwrap_or(IrType::Erased)
            }
            IrRhs::Mask { body, .. } | IrRhs::Dup { body, .. } => self.rhs(body, ann),
        }
    }

    fn handle(&mut self, h: &ir::Handler, ann: &IrType) -> IrType {
        let caps = |s: &Self, c: &ir::Closure| c.captures.iter().map(|a| s.atom(a)).collect::<Vec<_>>();
        let st_ty = h.state.as_ref().map(|(t, a)| merge(t, &self.atom(a)));
        let bc = caps(self, &h.body);
        let bparams = if h.scoped { Some(vec![IrType::Cap(h.effect)]) } else { None };
        self.evidence(h.body.func, bc, bparams, Some(h.body_ty.clone()));
        let body_ret = merge(&h.body_ty, &self.sigs[h.body.func.index()].ret);
        let mut result = merge(ann, &h.result_ty);
        if let Some(r) = &h.ret {
            let rc = caps(self, r);
            let mut ps = vec![body_ret.clone()];
            if let Some(st) = &st_ty {
                ps.push(st.clone());
            }
            self.evidence(r.func, rc, Some(ps), Some(result.clone()));
            result = merge(&result, &self.sigs[r.func.index()].ret);
        } else {
            result = merge(&result, &body_ret);
        }
        let ed = &self.p.effects[h.effect.index()];
        for c in &h.clauses {
            let cc = caps(self, &c.handler);
            let n = ed.ops[c.op as usize].params.len();
            let mut ps: Vec<IrType> = (0..n).map(|i| self.op_slot_ty(h.effect, &h.effect_args, c.op, i)).collect();
            let opr = self.op_slot_ty(h.effect, &h.effect_args, c.op, n);
            let mut kargs = vec![opr];
            if let Some(st) = &st_ty {
                kargs.push(st.clone());
            }
            ps.push(IrType::Cont(kargs, Box::new(result.clone())));
            if let Some(st) = &st_ty {
                ps.push(st.clone());
            }
            self.evidence(c.handler.func, cc, Some(ps), Some(result.clone()));
            result = merge(&result, &self.sigs[c.handler.func.index()].ret);
            // Op argument and resume-value evidence from the clause itself.
            let cs = &self.sigs[c.handler.func.index()];
            let cparams = cs.params.clone();
            for i in 0..n.min(cparams.len()) {
                let t = cparams[i].clone();
                self.slot(h.effect, &h.effect_args, c.op, i, &t);
            }
            if let Some(IrType::Cont(kps, _)) = cparams.get(n) {
                if let Some(t) = kps.first() {
                    let t = t.clone();
                    self.slot(h.effect, &h.effect_args, c.op, n, &t);
                }
            }
        }
        if let Some(fin) = &h.finally {
            let fc = caps(self, fin);
            let ps = st_ty.clone().map(|s| vec![s]).unwrap_or_default();
            self.evidence(fin.func, fc, Some(ps), Some(IrType::Unit));
        }
        result
    }

    fn builtin(&mut self, op: ir::BuiltinOp, args: &[Atom], ann: &IrType) -> IrType {
        use ir::BuiltinOp as B;
        let a0 = args.first().map(|a| self.atom(a)).unwrap_or(IrType::Erased);
        let t = match op {
            B::IntAdd | B::IntSub | B::IntMul | B::IntNeg | B::IntQuot | B::IntRem | B::WrappingAdd | B::WrappingSub | B::WrappingMul | B::BitXor | B::BitAnd | B::BitShr | B::BitShl | B::ToInt | B::ArrayLen => IrType::Int,
            B::FloorMod | B::StrByteLen | B::StrCharLen => IrType::Int,
            B::BytesFromArray | B::BytesFromStr => IrType::Bytes,
            B::BytesToArray => IrType::Array(Box::new(IrType::Int)),
            B::BytesGet => IrType::Int,
            B::BytesSlice => IrType::Bytes,
            B::BytesIsUtf8 => IrType::Bool,
            B::BytesToStr => IrType::String,
            B::FloatAdd | B::FloatSub | B::FloatMul | B::FloatDiv | B::FloatNeg | B::Sqrt | B::Exp | B::Log | B::ToFloat | B::Dot => IrType::Float,
            B::Approx | B::Compare(_) | B::StrStartsWith | B::StrEndsWith | B::StrContains => IrType::Bool,
            B::Show | B::StrConcat | B::StrSlice | B::FormatSpec | B::StrTrim | B::StrFromCodepoint | B::StrJoin => IrType::String,
            B::StrChars | B::StrSplit => IrType::Array(Box::new(IrType::String)),
            B::Range => IrType::Array(Box::new(IrType::Int)),
            B::Scale => IrType::Array(Box::new(IrType::Float)),
            B::ArrayConcat | B::ArraySet | B::ArrayPush => {
                let mut t = a0.clone();
                if let (B::ArrayPush, Some(x)) = (op, args.get(1)) {
                    t = merge(&t, &IrType::Array(Box::new(self.atom(x))));
                }
                if let (B::ArraySet, Some(x)) = (op, args.get(2)) {
                    t = merge(&t, &IrType::Array(Box::new(self.atom(x))));
                }
                if let (B::ArrayConcat, Some(x)) = (op, args.get(1)) {
                    t = merge(&t, &self.atom(x));
                }
                t
            }
            B::ArrayGet | B::Sum => match a0 {
                IrType::Array(e) => *e,
                _ => IrType::Erased,
            },
            B::DebugTrace => args.get(1).map(|a| self.atom(a)).unwrap_or(IrType::Erased),
            B::Num(nop, k) => {
                let kt = match k {
                    ir::ScalarKind::I8 => IrType::I8,
                    ir::ScalarKind::I16 => IrType::I16,
                    ir::ScalarKind::I32 => IrType::I32,
                    ir::ScalarKind::I64 => IrType::Int,
                    ir::ScalarKind::U8 => IrType::U8,
                    ir::ScalarKind::U16 => IrType::U16,
                    ir::ScalarKind::U32 => IrType::U32,
                    ir::ScalarKind::U64 => IrType::U64,
                    ir::ScalarKind::F32 => IrType::F32,
                    ir::ScalarKind::F64 => IrType::Float,
                };
                if matches!(nop, ir::NumOp::CheckedAdd | ir::NumOp::CheckedSub | ir::NumOp::CheckedMul) {
                    ann.clone()
                } else {
                    kt
                }
            }
            _ => ann.clone(),
        };
        merge(ann, &t)
    }
}

fn slot_ty(p: &ir::Program, slots: &HashMap<String, Slot>, eff: ir::EffectIdx, args: &[IrType], op: u32, pos: usize) -> IrType {
    let o = &p.effects[eff.index()].ops[op as usize];
    let decl = if pos < o.params.len() { o.params[pos].subst(args) } else { o.ret.subst(args) };
    if !has_erased(&decl) || p.effects[eff.index()].host {
        return decl;
    }
    match slots.get(&slot_key(eff, args, op, pos)) {
        Some(Slot::Ty(t)) if !has_erased(t) => merge(&decl, t),
        _ => IrType::Erased,
    }
}

impl<'p> Lx<'p> {
    fn run(&mut self) -> Result<(), NativeError> {
        let p = self.p;
        self.reachability();
        if self.shared {
            let mut c_names: HashMap<String, String> = HashMap::new();
            for &f in &p.exports {
                if self.reach[f.index()] {
                    let name = p.functions[f.index()].name.clone();
                    let c_name = export_name(&name);
                    if c_name.is_empty() {
                        return Err(NativeError::new("E_NATIVE_UNSUPPORTED", format!("shared-library export `{name}` has no portable C name")));
                    }
                    if let Some(other) = c_names.insert(c_name.clone(), name.clone()) {
                        return Err(NativeError::new(
                            "E_NATIVE_UNSUPPORTED",
                            format!("shared-library exports `{other}` and `{name}` both map to the C symbol `kt_export_{c_name}`; rename one of them"),
                        ));
                    }
                    self.exports.push(Sym(PKG.into(), vec!["prog".into()], DefPath { namespace: "value".into(), path: vec![export_name(&name)], disambiguator: 0 }));
                }
            }
        }
        self.mark_inlined();
        self.refine();
        self.effects_analysis();
        self.recursion_analysis();
        self.cap_flow();
        self.helpers_eff = p.core_impls.iter().any(|c| self.reach[c.func.index()] && self.effectful[c.func.index()]);
        for f in &p.functions {
            let i = f.id.index();
            if self.reach[i] && !self.inlined[i] {
                if let Some((el, direct_ord)) = self.list_sort_prim(f.id) {
                    if (direct_ord.is_some() || !matches!(el, IrType::Int | IrType::Float | IrType::String | IrType::Bytes)) && self.helpers_eff {
                        self.effectful[i] = true;
                    }
                }
            }
        }
        // Symbols for every lowered (non-inlined) function.
        let mut used_names: HashSet<String> = self.exports.iter().map(|s| s.2.path[0].clone()).collect();
        for f in &p.functions {
            let i = f.id.index();
            if !self.reach[i] || self.inlined[i] {
                continue;
            }
            let s = if self.shared && p.exports.contains(&f.id) {
                Sym(PKG.into(), vec!["prog".into()], DefPath { namespace: "value".into(), path: vec![export_name(&f.name)], disambiguator: 0 })
            } else {
                let mut base = if self.list_sort_prim(f.id).is_some() {
                    format!("f{}_$ker_native_list_sort_{}", i, f.name)
                } else {
                    format!("f{}_{}", i, f.name)
                };
                while used_names.contains(&base) {
                    base.push('_');
                }
                used_names.insert(base.clone());
                Sym(PKG.into(), vec!["prog".into()], DefPath { namespace: "value".into(), path: vec![base], disambiguator: 0 })
            };
            if !self.effectful[i] {
                self.pure_syms.insert(s.clone());
            }
            self.fsym[i] = Some(s);
        }
        // Globals.
        for (gi, g) in p.globals.iter().enumerate() {
            let init = self.fsym[g.init.index()].clone().ok_or_else(|| NativeError::new("E_INTERNAL_IR", format!("global {} has no lowered initializer", g.name)))?;
            let gt = self.sigs[g.init.index()].ret.clone();
            let t = self.ty(&gt).map_err(|m| self.unsupported(p.functions[g.init.index()].source, p.functions[g.init.index()].span, format!("native code cannot represent global `{}`: {m}", g.name)))?;
            self.globals.push(gi as u32);
            self.mir.globals.push(GlobalDef { init, ty: t });
        }
        // Lower every function.
        for f in &p.functions {
            let i = f.id.index();
            if self.reach[i] && !self.inlined[i] {
                self.lower_function(f.id)?;
            }
        }
        while let Some((src, span, s, kind, t)) = self.helper_queue.pop() {
            self.build_helper(src, span, s, kind, &t)?;
        }
        // Representation decisions need every instance.
        self.classify_adts();
        // `@fbip` definitions: violations are compile errors in lower_lir.
        for f in &p.functions {
            let i = f.id.index();
            if !self.reach[i] || self.inlined[i] {
                continue;
            }
            if let Some(None) = f.fbip {
                if let Some(s) = &self.fsym[i] {
                    let uniq: BTreeSet<usize> = (0..f.captures.len() + f.params.len()).filter(|&k| {
                        let t = if k < f.captures.len() { &self.sigs[i].caps[k] } else { &self.sigs[i].params[k - f.captures.len()] };
                        matches!(self.class_of_static(t), Some(Class::Ref))
                    }).collect();
                    self.mir.fbip_defs.insert(s.clone(), uniq);
                }
            }
            if f.tco {
                if let Some(s) = &self.fsym[i] {
                    self.mir.tco_defs.insert(s.clone());
                }
            }
        }
        Ok(())
    }

    fn class_of_static(&self, t: &IrType) -> Option<Class> {
        match t {
            IrType::Adt(..) => {
                let key = format!("{t:?}");
                let (s, _) = self.adts.get(&key)?;
                Some(if self.mir.adts.get(s)?.repr == AdtRepr::Heap { Class::Ref } else { Class::Pod })
            }
            _ => None,
        }
    }

    fn reachability(&mut self) {
        let p = self.p;
        let mut work: Vec<FnId> = Vec::new();
        if let Some(e) = p.entry {
            work.push(e);
        }
        for g in &p.globals {
            work.push(g.init);
        }
        // v0.4: a package object (no `main`) roots its exported functions.
        if self.shared || p.entry.is_none() {
            work.extend(p.exports.iter().copied());
        }
        for ci in &p.core_impls {
            work.push(ci.func);
        }
        while let Some(f) = work.pop() {
            if self.reach[f.index()] {
                continue;
            }
            self.reach[f.index()] = true;
            // A runtime-collection primitive gets a runtime body: what its
            // prelude body calls is not needed.
            let any_ord_impl = p.core_impls.iter().any(|c| c.trait_ == ir::CoreTrait::Ord);
            if self.coll_prim(f).is_some()
                || self.sort_prim(f).is_some()
                || self.par_map_prim(f)
                || self.list_sort_prim(f).is_some_and(|(el, direct_ord)| {
                    direct_ord.is_none()
                        && (!any_ord_impl || matches!(el, IrType::Int | IrType::Float | IrType::String | IrType::Bytes))
                })
            {
                continue;
            }
            each_fn_ref(&p.functions[f.index()].body, &mut |g| work.push(g));
        }
    }

    /// Handler pieces are inlined into their handler (never lowered alone).
    fn mark_inlined(&mut self) {
        let p = self.p;
        for f in &p.functions {
            if !self.reach[f.id.index()] {
                continue;
            }
            each_handler(&f.body, &mut |h| {
                for c in std::iter::once(&h.body).chain(h.ret.iter()).chain(h.clauses.iter().map(|c| &c.handler)).chain(h.finally.iter()) {
                    if matches!(p.functions[c.func.index()].kind, ir::FnKind::HandlerBody | ir::FnKind::HandlerReturn | ir::FnKind::HandlerClause | ir::FnKind::HandlerFinally) {
                        self.inlined[c.func.index()] = true;
                    }
                }
            });
        }
    }

    fn refine(&mut self) {
        let p = self.p;
        let mut slots: HashMap<String, Slot> = HashMap::new();
        for _round in 0..12 {
            let mut ev: Vec<Option<FnSig>> = vec![None; p.functions.len()];
            let mut changed = false;
            let mut new_ltys = vec![Vec::new(); p.functions.len()];
            let mut new_rets = vec![None; p.functions.len()];
            let mut slots_changed = false;
            for f in &p.functions {
                let i = f.id.index();
                if !self.reach[i] {
                    continue;
                }
                let mut r = Refine { p, sigs: &self.sigs, ev: std::mem::take(&mut ev), slots: &mut slots, slots_changed: false, lt: vec![IrType::Erased; f.num_locals as usize], loops: HashMap::new(), clo: HashMap::new() };
                for ((l, t), s) in f.captures.iter().zip(&self.sigs[i].caps) {
                    r.set(*l, merge(s, t));
                }
                for ((l, t), s) in f.params.iter().zip(&self.sigs[i].params) {
                    r.set(*l, merge(s, t));
                }
                let hint = match &r.ev[i] {
                    Some(e) => merge(&self.sigs[i].ret, &e.ret),
                    None => self.sigs[i].ret.clone(),
                };
                if has_erased(&hint) || matches!(hint, IrType::Erased) {
                    // Nothing to learn from an erased expectation.
                } else {
                    r.tail_hint(&f.body, &hint);
                }
                // Two passes: loops and joins can use locals before their
                // last refinement.
                let mut bt = r.expr(&f.body);
                bt = merge(&bt, &r.expr(&f.body));
                new_rets[i] = Some(bt);
                new_ltys[i] = std::mem::take(&mut r.lt);
                slots_changed |= r.slots_changed;
                ev = r.ev;
            }
            for f in &p.functions {
                let i = f.id.index();
                if !self.reach[i] {
                    continue;
                }
                let mut s = self.sigs[i].clone();
                if let Some(e) = &ev[i] {
                    for (a, b) in s.caps.iter_mut().zip(&e.caps) {
                        *a = merge(a, b);
                    }
                    for (a, b) in s.params.iter_mut().zip(&e.params) {
                        *a = merge(a, b);
                    }
                    s.ret = merge(&s.ret, &e.ret);
                }
                if let Some(bt) = &new_rets[i] {
                    s.ret = merge(&s.ret, bt);
                }
                // Parameters refined by their uses inside the function.
                for ((l, _), sp) in f.params.iter().zip(s.params.iter_mut()) {
                    if let Some(t) = new_ltys[i].get(l.index()) {
                        *sp = merge(sp, t);
                    }
                }
                if s != self.sigs[i] {
                    changed = true;
                    self.sigs[i] = s;
                }
                if new_ltys[i] != self.ltys[i] {
                    changed = true;
                    self.ltys[i] = std::mem::take(&mut new_ltys[i]);
                }
            }
            if !changed && !slots_changed {
                break;
            }
        }
        self.slots = slots;
    }

    /// Which lowered functions may perform effects (fixpoint over calls).
    fn effects_analysis(&mut self) {
        let p = self.p;
        let n = p.functions.len();
        let mut direct = vec![false; n];
        let mut calls: Vec<Vec<FnId>> = vec![Vec::new(); n];
        for f in &p.functions {
            let i = f.id.index();
            if !self.reach[i] {
                continue;
            }
            let mut eff = false;
            each_rhs(&f.body, &mut |r| match r {
                IrRhs::Perform { .. } | IrRhs::Handle(_) | IrRhs::Resume { .. } | IrRhs::CallIndirect { .. } | IrRhs::Mask { .. } | IrRhs::Dup { .. } => eff = true,
                IrRhs::CallDirect { func, .. } => calls[i].push(*func),
                _ => {}
            });
            direct[i] = eff;
        }
        let mut e = direct;
        loop {
            let mut changed = false;
            for i in 0..n {
                if !e[i] && calls[i].iter().any(|c| e[c.index()]) {
                    e[i] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        self.effectful = e;
    }

    /// Functions on a cycle of the conservative call graph (indirect calls
    /// may reach any closure body).
    fn recursion_analysis(&mut self) {
        let p = self.p;
        let n = p.functions.len();
        let mut closures: Vec<FnId> = Vec::new();
        let mut succ: Vec<Vec<FnId>> = vec![Vec::new(); n];
        let mut indirect = vec![false; n];
        for f in &p.functions {
            let i = f.id.index();
            if !self.reach[i] {
                continue;
            }
            each_rhs(&f.body, &mut |r| match r {
                IrRhs::MakeClosure { func, .. } => closures.push(*func),
                IrRhs::CallIndirect { .. } => indirect[i] = true,
                _ => {}
            });
            each_fn_ref(&f.body, &mut |g| succ[i].push(g));
        }
        for i in 0..n {
            if indirect[i] {
                succ[i].extend(closures.iter().copied());
            }
        }
        for s in 0..n {
            if !self.reach[s] {
                continue;
            }
            // Is `s` reachable from its own successors?
            let mut seen = vec![false; n];
            let mut work: Vec<usize> = succ[s].iter().map(|f| f.index()).collect();
            while let Some(x) = work.pop() {
                if x == s {
                    self.recursive[s] = true;
                    break;
                }
                if seen[x] {
                    continue;
                }
                seen[x] = true;
                work.extend(succ[x].iter().map(|f| f.index()));
            }
        }
    }
}

fn export_name(name: &str) -> String {
    let mut s: String = name.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
    while s.contains("__") {
        s = s.replace("__", "_");
    }
    s.trim_matches('_').to_string()
}

/// The largest single-constructor all-copy ADT kept unboxed (`AdtRepr::Pod`):
/// `Dual`, `Vec2`..`Vec4`, `Mat2x2`, `Mat4x4` (128 B) stay by-value structs.
const MAX_POD_BYTES: u64 = 128;

/// Visit every function referenced by an expression (calls, closures,
/// handler pieces).
fn each_fn_ref(e: &IrExpr, f: &mut dyn FnMut(FnId)) {
    each_rhs(e, &mut |r| match r {
        IrRhs::MakeClosure { func, .. } | IrRhs::CallDirect { func, .. } => f(*func),
        IrRhs::Handle(h) => {
            f(h.body.func);
            if let Some(r) = &h.ret {
                f(r.func);
            }
            for c in &h.clauses {
                f(c.handler.func);
            }
            if let Some(x) = &h.finally {
                f(x.func);
            }
        }
        _ => {}
    });
}

fn each_handler(e: &IrExpr, f: &mut dyn FnMut(&ir::Handler)) {
    each_rhs(e, &mut |r| {
        if let IrRhs::Handle(h) = r {
            f(h)
        }
    });
}

/// Visit every right-hand side in an expression (iteratively).
fn each_rhs(e: &IrExpr, f: &mut dyn FnMut(&IrRhs)) {
    let mut work: Vec<&IrExpr> = vec![e];
    while let Some(mut cur) = work.pop() {
        loop {
            match cur {
                IrExpr::Let { rhs, body, .. } => {
                    let mut r = rhs;
                    loop {
                        f(r);
                        match r {
                            IrRhs::Expr(inner) | IrRhs::Loop { body: inner, .. } => {
                                work.push(inner);
                                break;
                            }
                            IrRhs::Mask { body, .. } | IrRhs::Dup { body, .. } => r = body,
                            _ => break,
                        }
                    }
                    cur = body;
                }
                IrExpr::Switch { arms, default, .. } => {
                    for a in arms {
                        work.push(&a.body);
                    }
                    if let Some(d) = default {
                        work.push(d);
                    }
                    break;
                }
                _ => break,
            }
        }
    }
}

/// `Result[Dir-capability, IoError]`, the type of `fs::open_*_dir`.
fn dir_result_ty(p: &ir::Program, writable: bool) -> Option<IrType> {
    let eff = p.find_effect(if writable { "WriteDir" } else { "ReadDir" })?.id;
    let res = p.std_type("Result")?;
    let ioe = p.std_type("IoError")?;
    Some(IrType::Adt(res, vec![IrType::Cap(eff), IrType::Adt(ioe, vec![])]))
}

/// Visit every atom an rhs reads directly (not nested expressions).
fn rhs_atoms(r: &IrRhs, f: &mut dyn FnMut(&Atom)) {
    match r {
        IrRhs::Atom(a) | IrRhs::FieldGet { base: a, .. } | IrRhs::ContractCheck { cond: a, .. } | IrRhs::Assign { value: a, .. } | IrRhs::Break { value: a, .. } => f(a),
        IrRhs::Construct { args, .. } | IrRhs::Tuple(args) | IrRhs::ArrayLit(args) | IrRhs::CallDirect { args, .. } | IrRhs::Builtin { args, .. } | IrRhs::MakeClosure { captures: args, .. } => args.iter().for_each(f),
        IrRhs::Record(fs) => fs.iter().for_each(|(_, a)| f(a)),
        IrRhs::RecordUpdate { base, fields } => {
            f(base);
            fields.iter().for_each(|(_, a)| f(a));
        }
        IrRhs::CallIndirect { callee, args } => {
            f(callee);
            args.iter().for_each(f);
        }
        IrRhs::Perform { args, target, .. } => {
            args.iter().for_each(&mut *f);
            if let Some(t) = target {
                f(t);
            }
        }
        IrRhs::Handle(h) => {
            if let Some((_, a)) = &h.state {
                f(a);
            }
            for c in std::iter::once(&h.body).chain(h.ret.iter()).chain(h.clauses.iter().map(|c| &c.handler)).chain(h.finally.iter()) {
                c.captures.iter().for_each(&mut *f);
            }
        }
        IrRhs::Resume { k, args } => {
            f(k);
            args.iter().for_each(f);
        }
        IrRhs::Mask { body, .. } | IrRhs::Dup { body, .. } => rhs_atoms(body, f),
        IrRhs::Expr(_) | IrRhs::Loop { .. } | IrRhs::Continue { .. } => {}
    }
}

/// How a clause body uses its continuation `k`: (most resumes on one
/// path, whether `k` escapes, whether every path ends in a tail resume).
/// rc2 (Fable H3): `let f = closure L[caps]; let r = f(args); r`, the
/// closure called once, in tail position, and nowhere else: its call is
/// lowered by inlining `L` (see `Lx::seq`), so a clause that resumes inside
/// it (`let f = fn() { resume() }; f()`) is a tail resume, with no
/// continuation captured and no C stack per operation.
fn tail_closure_call<'e>(var: LocalId, body: &'e IrExpr) -> Option<&'e [Atom]> {
    let IrExpr::Let { var: r, rhs: IrRhs::CallIndirect { callee: Atom::Local(c), args }, body: rest, .. } = body else { return None };
    let is_var = |a: &Atom| matches!(a, Atom::Local(l) if *l == var);
    (*c == var && !args.iter().any(is_var) && matches!(&**rest, IrExpr::Atom(Atom::Local(x)) if x == r)).then_some(args.as_slice())
}

fn k_usage(p: &ir::Program, e: &IrExpr, k: LocalId, aborts: &dyn Fn(ir::EffectIdx, u32) -> bool) -> (u32, bool, bool) {
    let is_k = |a: &Atom| matches!(a, Atom::Local(l) if *l == k);
    let mut count = 0u32;
    let mut escapes = false;
    let mut cur = e;
    loop {
        match cur {
            IrExpr::Let { var, rhs, body, .. } => {
                match rhs {
                    // rc2 (Fable H4): an abortive operation (`-> Never`, such
                    // as `throw`) ends the path: the rest is unreachable, and
                    // a clause whose other paths end in a tail `resume` is
                    // still tail-resumptive.
                    IrRhs::Perform { effect, op, args, .. } if aborts(*effect, *op) => {
                        return (count, escapes || args.iter().any(is_k), count == 0);
                    }
                    IrRhs::MakeClosure { func, captures } if tail_closure_call(*var, body).is_some_and(|a| !a.iter().any(is_k)) && captures.iter().filter(|a| is_k(a)).count() == 1 => {
                        let f = &p.functions[func.index()];
                        let i = captures.iter().position(is_k).unwrap_or(0);
                        let (m, esc, t) = match f.captures.get(i) {
                            Some((kl, _)) => k_usage(p, &f.body, *kl, aborts),
                            None => (0, true, false),
                        };
                        return (count + m, escapes || esc, t && count == 0);
                    }
                    IrRhs::Resume { k: kk, args } if is_k(kk) => {
                        if args.iter().any(is_k) {
                            escapes = true;
                        }
                        let tail = matches!(&**body, IrExpr::Atom(Atom::Local(l)) if l == var);
                        if tail {
                            return (count + 1, escapes, count == 0);
                        }
                        count += 1;
                    }
                    IrRhs::Expr(inner) => {
                        let (m, esc, _) = k_usage(p, inner, k, aborts);
                        count += m;
                        escapes |= esc;
                    }
                    IrRhs::Loop { body: inner, .. } => {
                        let (m, esc, _) = k_usage(p, inner, k, aborts);
                        if m > 0 {
                            count += 2;
                        }
                        escapes |= esc;
                    }
                    _ => {
                        let mut hit = false;
                        rhs_atoms(rhs, &mut |a| hit |= is_k(a));
                        escapes |= hit;
                    }
                }
                cur = body;
            }
            IrExpr::Atom(a) => return (count, escapes || is_k(a), false),
            IrExpr::Switch { scrut, arms, default, .. } => {
                escapes |= is_k(scrut);
                let mut best = 0;
                let mut tail = true;
                for b in arms.iter().map(|a| &a.body).chain(default.iter().map(|d| &**d)) {
                    let (m, esc, t) = k_usage(p, b, k, aborts);
                    best = best.max(m);
                    escapes |= esc;
                    tail &= t;
                }
                return (count + best, escapes, tail && count == 0);
            }
            IrExpr::Trap { .. } | IrExpr::Hole { .. } => return (count, escapes, count == 0),
        }
    }
}

// ---------------------------------------------------------------------------
// Expression lowering

type R<X> = Result<X, NativeError>;

/// An element taken out of a uniquely owned array by [`Lower::slot_update`],
/// waiting for its write-back.
struct SlotTake {
    arr: LocalId,
    /// The index: a local or an integer literal (`g[0][j] = v`).
    idx: Atom,
    /// The array with the slot emptied.
    taken: Local,
    mt: T,
    at: IrType,
    el: IrType,
}

/// Whether `body` (the rest of the let spine after `let r = a[i]`) writes
/// `a[i]` back with plain steps that leave `a` and `i` alone, and never
/// mentions `a` afterwards: only then does taking the element out of `a`
/// save a copy (a later read of `a` would make it shared anyway).
fn slot_written_back(body: &IrExpr, a: LocalId, i: &Atom) -> bool {
    let is_a = |x: &Atom| matches!(x, Atom::Local(l) if *l == a);
    let mut cur = body;
    while let IrExpr::Let { rhs, body, .. } = cur {
        match rhs {
            IrRhs::Builtin { op: ir::BuiltinOp::ArraySet, args, .. }
                if args.first().is_some_and(is_a) && args.get(1) == Some(i) =>
            {
                return !args.get(2).is_some_and(is_a) && !ir_mentions(body, a);
            }
            IrRhs::Atom(_)
            | IrRhs::Construct { .. }
            | IrRhs::Tuple(_)
            | IrRhs::Record(_)
            | IrRhs::RecordUpdate { .. }
            | IrRhs::ArrayLit(_)
            | IrRhs::FieldGet { .. }
            | IrRhs::Builtin { .. }
            | IrRhs::CallDirect { .. }
            | IrRhs::ContractCheck { .. } => {
                let mut hit = false;
                rhs_atoms(rhs, &mut |x| hit |= is_a(x));
                if hit {
                    return false;
                }
            }
            _ => return false,
        }
        cur = body;
    }
    false
}

/// Whether local `l` occurs anywhere in `e`.
fn ir_mentions(e: &IrExpr, l: LocalId) -> bool {
    let is = |x: &Atom| matches!(x, Atom::Local(y) if *y == l);
    let mut hit = false;
    each_rhs(e, &mut |r| rhs_atoms(r, &mut |x| hit |= is(x)));
    let mut work = vec![e];
    while let Some(cur) = work.pop() {
        match cur {
            IrExpr::Let { rhs, body, .. } => {
                if let IrRhs::Expr(inner) | IrRhs::Loop { body: inner, .. } = rhs {
                    work.push(inner);
                }
                work.push(body);
            }
            IrExpr::Switch { scrut, arms, default, .. } => {
                hit |= is(scrut);
                work.extend(arms.iter().map(|a| &a.body));
                work.extend(default.as_deref());
            }
            IrExpr::Atom(x) => hit |= is(x),
            IrExpr::Trap { .. } | IrExpr::Hole { .. } => {}
        }
    }
    hit
}

#[derive(Clone)]
struct LoopFrame {
    ir: u32,
    lid: LoopId,
    threaded: Vec<LocalId>,
    val_ty: IrType,
    mir_ty: T,
}

#[derive(Clone)]
struct ContInfo {
    k: Local,
    val: IrType,
    state: Option<IrType>,
    result: IrType,
}

/// The lowering state of one IR function body (or an inlined handler
/// piece).
struct Scope {
    fid: usize,
    src: u32,
    span: Span,
    sp: SpanId,
    vars: HashMap<LocalId, (Local, IrType)>,
    log: Vec<(LocalId, Option<(Local, IrType)>)>,
    conts: HashMap<LocalId, ContInfo>,
    loops: Vec<LoopFrame>,
    /// `fs::open_*_dir` results, kept as the runtime op's (status, dir,
    /// message) instead of a `Result` cell: a directory capability is never
    /// stored in the heap, so the result must be matched directly.
    opens: HashMap<LocalId, DirOpen>,
}

#[derive(Clone)]
struct DirOpen {
    status: Local,
    dir: Local,
    err: Local,
    path: Local,
    res_ty: IrType,
}

impl Scope {
    fn bind(&mut self, l: LocalId, ml: Local, t: IrType) {
        let old = self.vars.insert(l, (ml, t));
        self.log.push((l, old));
    }

    fn mark(&self) -> usize {
        self.log.len()
    }

    fn undo(&mut self, m: usize) {
        while self.log.len() > m {
            let (l, old) = self.log.pop().unwrap();
            match old {
                Some(v) => {
                    self.vars.insert(l, v);
                }
                None => {
                    self.vars.remove(&l);
                }
            }
        }
    }
}

/// Where the value of an expression goes.
#[derive(Clone)]
enum Exit {
    /// Produce the value at this type.
    Value(IrType),
    /// Produce `(value, current values of these mutable locals)`.
    Join(IrType, Vec<LocalId>),
    /// Loop body: finishing normally starts the next iteration.
    Body(usize),
}

enum Frame {
    Let(Local, E),
    Match(E, Pattern),
}

/// How an inlined handler piece's parameter is bound.
enum PBind {
    Alias(Local, IrType),
    Unit(IrType),
    Cont(ContInfo),
    Skip,
    /// Bind to a fresh copy of the given local (a `Once` clause reads its
    /// entry state through a copy, so a postlude after `resume` captures an
    /// ordinary value rather than the handler's live state).
    Copy(Local, IrType),
}

impl<'p> Lx<'p> {
    fn is_dir_effect(&self, e: ir::EffectIdx) -> bool {
        let ed = &self.p.effects[e.index()];
        ed.cap && (ed.name == "ReadDir" || ed.name == "WriteDir")
    }

    fn scope(&mut self, f: usize) -> Scope {
        let func = &self.p.functions[f];
        let sp = self.span(func.source, func.span);
        Scope { fid: f, src: func.source, span: func.span, sp, vars: HashMap::new(), log: Vec::new(), conts: HashMap::new(), loops: Vec::new(), opens: HashMap::new() }
    }

    fn uns(&self, sc: &Scope, msg: impl Into<String>) -> NativeError {
        self.unsupported(sc.src, sc.span, msg)
    }

    fn tyx(&mut self, sc: &Scope, t: &IrType) -> R<T> {
        self.ty(t).map_err(|m| self.unsupported(sc.src, sc.span, format!("native code cannot represent {m}")))
    }

    fn mk(&mut self, t: T, op: M, sp: SpanId) -> E {
        let eff = match &op {
            // A resume returns to the perform site: it has no effect of its own.
            M::Perform(..) | M::Mask(..) | M::Dup(..) | M::Handle(..) => true,
            M::Call(f, _) => match &self.mir.exprs[f.index()].op {
                M::Ref(s, _) => !self.pure_syms.contains(s),
                _ => true,
            },
            M::Rt(o, _) => o.is_effectful(),
            M::CallExtern(..) => true,
            _ => false,
        };
        let row = self.row(eff);
        let e = E(self.mir.exprs.len() as u32);
        self.mir.exprs.push(Expr { ty: t, row, span: sp, op });
        e
    }

    fn ety(&self, e: E) -> T {
        self.mir.exprs[e.index()].ty
    }

    fn lit(&mut self, l: Literal, sp: SpanId) -> E {
        let t = match &l {
            Literal::Unit => self.t_unit(),
            Literal::I64(_) => self.t_prim("Int"),
            Literal::F64(_) => self.t_prim("Float"),
            Literal::Bool(_) => self.t_prim("Bool"),
            Literal::String(_) => self.t_prim("String"),
            Literal::I32(_) => self.t_prim("I32"),
            Literal::U8(_) => self.t_prim("U8"),
            _ => self.t_unit(),
        };
        self.mk(t, M::Lit(l), sp)
    }

    fn int(&mut self, n: i64, sp: SpanId) -> E {
        self.lit(Literal::I64(n), sp)
    }

    fn str_lit(&mut self, s: &str, sp: SpanId) -> E {
        self.lit(Literal::String(s.into()), sp)
    }

    fn var(&mut self, l: Local, t: T, sp: SpanId) -> E {
        self.mk(t, M::Var(l), sp)
    }

    fn prim(&mut self, name: &str, t: T, args: Vec<E>, sp: SpanId) -> E {
        self.mk(t, M::Prim(BuiltinOp(name.into()), args), sp)
    }

    fn rt(&mut self, op: RtOp, t: T, args: Vec<E>, sp: SpanId) -> E {
        self.mk(t, M::Rt(op, args), sp)
    }

    fn let_(&mut self, l: Local, rhs: E, body: E, sp: SpanId) -> E {
        let t = self.ety(body);
        self.mk(t, M::Let(l, rhs, body), sp)
    }

    fn if_(&mut self, c: E, a: E, b: E, sp: SpanId) -> E {
        let t = self.ety(a);
        self.mk(t, M::Match(c, vec![(Pattern::Lit(Literal::Bool(true)), a), (Pattern::Wild, b)]), sp)
    }

    fn wrap_lets(&mut self, lets: Vec<(Local, E)>, body: E, sp: SpanId) -> E {
        let mut out = body;
        for (l, e) in lets.into_iter().rev() {
            out = self.let_(l, e, out, sp);
        }
        out
    }

    fn concat(&mut self, a: E, b: E, sp: SpanId) -> E {
        let st = self.t_prim("String");
        self.rt(RtOp::StrConcat, st, vec![a, b], sp)
    }

    /// Bind `e` to a fresh local (pushed onto `lets`).
    fn tmp(&mut self, lets: &mut Vec<(Local, E)>, e: E) -> (Local, T) {
        let l = self.fresh_local();
        let t = self.ety(e);
        lets.push((l, e));
        (l, t)
    }

    // ---- coercions ---------------------------------------------------------

    /// Convert `e` from IR type `from` to IR type `to` (boxing to and from
    /// `Value`, rebuilding aggregates whose components convert).
    fn coerce(&mut self, sc: &Scope, e: E, from: &IrType, to: &IrType) -> R<E> {
        if from == to {
            return Ok(e);
        }
        let tt = self.tyx(sc, to)?;
        if self.ety(e) == tt {
            return Ok(e);
        }
        let sp = sc.sp;
        match (from, to) {
            (IrType::Erased, _) => return self.unbox(sc, e, to),
            (_, IrType::Erased) => return self.boxv(sc, e, from),
            _ => {}
        }
        match (from, to) {
            (IrType::Tuple(a), IrType::Tuple(b)) if a.len() == b.len() => {
                let mut pats = Vec::new();
                let mut parts = Vec::new();
                for (x, y) in a.iter().zip(b) {
                    let l = self.fresh_local();
                    pats.push(Pattern::Bind(l));
                    let xt = self.tyx(sc, x)?;
                    let v = self.var(l, xt, sp);
                    parts.push(self.coerce(sc, v, x, y)?);
                }
                let body = self.prim("tuple", tt, parts, sp);
                Ok(self.mk(tt, M::Match(e, vec![(Pattern::Tuple(pats), body)]), sp))
            }
            (IrType::Record(a), IrType::Record(b)) if a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.0 == y.0) => {
                let mut lets = Vec::new();
                let (base, bt) = self.tmp(&mut lets, e);
                let mut parts = Vec::new();
                for (i, (x, y)) in a.iter().zip(b).enumerate() {
                    let xt = self.tyx(sc, &x.1)?;
                    let bv = self.var(base, bt, sp);
                    let f = self.mk(xt, M::Field(bv, i as u32), sp);
                    parts.push(self.coerce(sc, f, &x.1, &y.1)?);
                }
                let body = self.prim("tuple", tt, parts, sp);
                Ok(self.wrap_lets(lets, body, sp))
            }
            (IrType::Fn(pa, ra), IrType::Fn(pb, rb)) if pa.len() == pb.len() => {
                let mut lets = Vec::new();
                let (fl, ft) = self.tmp(&mut lets, e);
                let mut params = Vec::new();
                let mut args = Vec::new();
                for (x, y) in pa.iter().zip(pb) {
                    let l = self.fresh_local();
                    params.push(l);
                    let yt = self.tyx(sc, y)?;
                    let v = self.var(l, yt, sp);
                    args.push(self.coerce(sc, v, y, x)?);
                }
                let fv = self.var(fl, ft, sp);
                let rat = self.tyx(sc, ra)?;
                let call = self.mk(rat, M::Call(fv, args), sp);
                let body = self.coerce(sc, call, ra, rb)?;
                let lam = self.mk(tt, M::Lambda(params, body), sp);
                Ok(self.wrap_lets(lets, lam, sp))
            }
            (IrType::Adt(i, _), IrType::Adt(j, _)) if i == j => {
                let n = self.p.types[i.index()].ctors.len();
                let mut arms = Vec::new();
                for tag in 0..n as u32 {
                    let fa = self.ctor_fields(from, tag);
                    let fb = self.ctor_fields(to, tag);
                    let ca = self.ctor_sym(from, tag).map_err(|m| self.uns(sc, m))?;
                    let cb = self.ctor_sym(to, tag).map_err(|m| self.uns(sc, m))?;
                    let mut pats = Vec::new();
                    let mut parts = Vec::new();
                    for (x, y) in fa.iter().zip(&fb) {
                        let l = self.fresh_local();
                        pats.push(Pattern::Bind(l));
                        let xt = self.tyx(sc, x)?;
                        let v = self.var(l, xt, sp);
                        parts.push(self.coerce(sc, v, x, y)?);
                    }
                    let body = self.mk(tt, M::Construct(cb, parts), sp);
                    arms.push((Pattern::Construct(ca, pats), body));
                }
                Ok(self.mk(tt, M::Match(e, arms), sp))
            }
            _ => Err(self.uns(sc, format!("native code cannot convert a value of type `{}` to `{}`", self.type_name(from), self.type_name(to)))),
        }
    }

    /// Box a value into the erased runtime `Value`.
    fn boxv(&mut self, sc: &Scope, e: E, from: &IrType) -> R<E> {
        let vt = self.t_value();
        let sp = sc.sp;
        Ok(match self.class(from) {
            Class::I64 | Class::F64 | Class::Unit | Class::Ref => self.rt(RtOp::ValCast, vt, vec![e], sp),
            Class::Val => e,
            Class::Bool => {
                let one = self.int(1, sp);
                let zero = self.int(0, sp);
                let i = self.if_(e, one, zero, sp);
                self.rt(RtOp::ValCast, vt, vec![i], sp)
            }
            Class::Sized(k) => {
                let it = self.t_prim("Int");
                // A boxed `U64` keeps its bits (values >= 2^63 included).
                let conv = if k == lir::ScalarKind::U64 { lir::NumOp::BitsToI64 } else { lir::NumOp::ToI64 };
                let i = self.rt(RtOp::Num(conv, k), it, vec![e], sp);
                self.rt(RtOp::ValCast, vt, vec![i], sp)
            }
            Class::F32 => {
                let ft = self.t_prim("Float");
                let f = self.rt(RtOp::Num(lir::NumOp::ToF64, lir::ScalarKind::F32), ft, vec![e], sp);
                self.rt(RtOp::ValCast, vt, vec![f], sp)
            }
            Class::Pod => {
                let (a, c, _) = self.box_adt(from).map_err(|m| self.uns(sc, m))?;
                let bt = self.intern(Ty::App(a, vec![]));
                let b = self.mk(bt, M::Construct(c, vec![e]), sp);
                self.rt(RtOp::ValCast, vt, vec![b], sp)
            }
        })
    }

    /// Unbox an erased runtime `Value` (checked) to `to`.
    fn unbox(&mut self, sc: &Scope, e: E, to: &IrType) -> R<E> {
        let tt = self.tyx(sc, to)?;
        let sp = sc.sp;
        Ok(match self.class(to) {
            Class::I64 | Class::F64 | Class::Unit | Class::Ref => self.rt(RtOp::ValCast, tt, vec![e], sp),
            Class::Val => e,
            Class::Bool => {
                let it = self.t_prim("Int");
                let i = self.rt(RtOp::ValCast, it, vec![e], sp);
                let zero = self.int(0, sp);
                self.prim("ne_i64", tt, vec![i, zero], sp)
            }
            Class::Sized(k) => {
                let it = self.t_prim("Int");
                let i = self.rt(RtOp::ValCast, it, vec![e], sp);
                let conv = if k == lir::ScalarKind::U64 { lir::NumOp::BitsFromI64 } else { lir::NumOp::FromI64 };
                self.rt(RtOp::Num(conv, k), tt, vec![i], sp)
            }
            Class::F32 => {
                let ft = self.t_prim("Float");
                let f = self.rt(RtOp::ValCast, ft, vec![e], sp);
                self.rt(RtOp::Num(lir::NumOp::FromF64, lir::ScalarKind::F32), tt, vec![f], sp)
            }
            Class::Pod => {
                let (a, _, _) = self.box_adt(to).map_err(|m| self.uns(sc, m))?;
                let bt = self.intern(Ty::App(a, vec![]));
                let b = self.rt(RtOp::ValCast, bt, vec![e], sp);
                self.mk(tt, M::Field(b, 0), sp)
            }
        })
    }

    // ---- atoms ------------------------------------------------------------

    fn atom(&mut self, sc: &Scope, a: &Atom) -> R<(E, IrType)> {
        let sp = sc.sp;
        Ok(match a {
            Atom::Local(l) => match sc.vars.get(l) {
                Some((ml, t)) => {
                    let (ml, t) = (*ml, t.clone());
                    let mt = self.tyx(sc, &t)?;
                    (self.var(ml, mt, sp), t)
                }
                None if sc.conts.contains_key(l) => {
                    let ci = sc.conts[l].clone();
                    let mut kps = vec![ci.val.clone()];
                    kps.extend(ci.state.clone());
                    let t = IrType::Cont(kps, Box::new(ci.result.clone()));
                    let mt = self.tyx(sc, &t)?;
                    (self.var(ci.k, mt, sp), t)
                }
                None if sc.opens.contains_key(l) => return Err(self.uns(sc, "native code needs a directory open result to be matched directly (a capability cannot be stored)")),
                None => return Err(self.internal(sc.src, sc.span, format!("native lowering: unbound local %{}", l.0))),
            },
            Atom::Global(g) => {
                let t = self.sigs[self.p.globals[g.index()].init.index()].ret.clone();
                let mt = self.tyx(sc, &t)?;
                (self.mk(mt, M::GetGlobal(self.globals[g.index()]), sp), t)
            }
            Atom::Int(n) => (self.int(*n, sp), IrType::Int),
            Atom::Float(x) => (self.lit(Literal::F64(x.to_bits()), sp), IrType::Float),
            Atom::Bool(b) => (self.lit(Literal::Bool(*b), sp), IrType::Bool),
            Atom::Str(s) => (self.str_lit(s, sp), IrType::String),
            Atom::Unit => (self.lit(Literal::Unit, sp), IrType::Unit),
        })
    }

    fn atom_as(&mut self, sc: &Scope, a: &Atom, to: &IrType) -> R<E> {
        let (e, t) = self.atom(sc, a)?;
        self.coerce(sc, e, &t, to)
    }

    fn lty(&self, sc: &Scope, l: LocalId) -> IrType {
        self.ltys[sc.fid].get(l.index()).cloned().unwrap_or(IrType::Erased)
    }

    // ---- functions --------------------------------------------------------

    fn def_ty(&mut self, sc: &Scope, f: FnId) -> R<T> {
        let s = self.sigs[f.index()].clone();
        let mut ps = Vec::new();
        for t in s.caps.iter().chain(&s.params) {
            ps.push(self.tyx(sc, t)?);
        }
        let rt = self.tyx(sc, &s.ret)?;
        let row = self.row(self.effectful[f.index()]);
        Ok(self.intern(Ty::Fn(ps, rt, row)))
    }

    fn fn_ref(&mut self, sc: &Scope, f: FnId) -> R<E> {
        let Some(s) = self.fsym[f.index()].clone() else {
            return Err(self.internal(sc.src, sc.span, format!("native lowering: `{}` has no definition", self.p.functions[f.index()].name)));
        };
        let t = self.def_ty(sc, f)?;
        Ok(self.mk(t, M::Ref(s, vec![]), sc.sp))
    }

    fn lower_function(&mut self, f: FnId) -> R<()> {
        let p = self.p;
        let func = &p.functions[f.index()];
        let sig = self.sigs[f.index()].clone();
        let mut sc = self.scope(f.index());
        let mut params = Vec::new();
        for ((l, _), t) in func.captures.iter().zip(&sig.caps).chain(func.params.iter().zip(&sig.params)) {
            let ml = self.fresh_local();
            params.push(ml);
            sc.bind(*l, ml, t.clone());
        }
        let prim_body = match (self.coll_prim(f), self.sort_prim(f), self.list_sort_prim(f)) {
            (Some((op, c)), _, _) => self.coll_body(&sc, f, &op, &c, &params)?,
            (None, Some(op), _) => {
                let sp = sc.sp;
                let at = self.tyx(&sc, &sig.ret)?;
                let xs = self.var(params[0], at, sp);
                Some(self.rt(op, at, vec![xs], sp))
            }
            (None, None, Some((el, direct_ord))) => Some(self.list_sort_body(&sc, f, &el, direct_ord, &params)?),
            (None, None, None) if self.par_map_prim(f) => Some(self.par_map_body(&sc, f, &params)?),
            (None, None, None) => None,
        };
        let body = match prim_body {
            Some(b) => b,
            None => self.seq(&mut sc, &func.body, &Exit::Value(sig.ret.clone()))?,
        };
        let body = if p.entry == Some(f) { self.with_host_fs_handlers(&sc, body, &sig.ret)? } else { body };
        let fty = self.def_ty(&sc, f)?;
        let s = self.fsym[f.index()].clone().expect("lowered function has a symbol");
        self.mir.defs.insert(s, Def { sig: Scheme { binders: vec![], bounds: vec![], ty: fty }, params, body, contracts: vec![], content: [0; 32], foreign: BTreeSet::new() });
        Ok(())
    }

    /// Lower an inlined handler piece: its captures are the closure's
    /// capture atoms (evaluated in `outer`), its parameters per `params`.
    fn inline(&mut self, outer: &Scope, clo: &ir::Closure, params: Vec<PBind>, exit: Exit) -> R<E> {
        let p = self.p;
        let f = &p.functions[clo.func.index()];
        let mut caps = Vec::new();
        for a in &clo.captures {
            caps.push(self.atom(outer, a)?);
        }
        let mut sc = self.scope(clo.func.index());
        let mut lets = Vec::new();
        for ((l, _), (e, t)) in f.captures.iter().zip(caps) {
            let ml = self.fresh_local();
            lets.push((ml, e));
            sc.bind(*l, ml, t);
        }
        for ((l, _), pb) in f.params.iter().zip(params) {
            match pb {
                PBind::Alias(ml, t) => sc.bind(*l, ml, t),
                PBind::Unit(t) => {
                    let ml = self.fresh_local();
                    let u = self.lit(Literal::Unit, sc.sp);
                    lets.push((ml, u));
                    sc.bind(*l, ml, t);
                }
                PBind::Cont(ci) => {
                    sc.conts.insert(*l, ci);
                }
                PBind::Skip => {}
                PBind::Copy(src, t) => {
                    let ml = self.fresh_local();
                    let tt = self.tyx(&sc, &t)?;
                    let v = self.var(src, tt, sc.sp);
                    lets.push((ml, v));
                    sc.bind(*l, ml, t);
                }
            }
        }
        let body = self.seq(&mut sc, &f.body, &exit)?;
        let sp = sc.sp;
        Ok(self.wrap_lets(lets, body, sp))
    }

    /// Lower `f(args)` for `f = closure func[captures]` (see
    /// [`tail_closure_call`]) by inlining `func`'s body: a captured clause
    /// continuation stays the clause's continuation.
    fn inline_tail_closure(&mut self, outer: &Scope, func: FnId, captures: &[Atom], args: &[Atom], exit: &Exit) -> R<E> {
        let p = self.p;
        let f = &p.functions[func.index()];
        let mut sc = self.scope(func.index());
        let mut lets = Vec::new();
        for ((l, t), a) in f.captures.iter().zip(captures) {
            if let Atom::Local(ol) = a {
                if let Some(ci) = outer.conts.get(ol) {
                    sc.conts.insert(*l, ci.clone());
                    continue;
                }
            }
            let e = self.atom_as(outer, a, t)?;
            let ml = self.fresh_local();
            lets.push((ml, e));
            sc.bind(*l, ml, t.clone());
        }
        for ((l, t), a) in f.params.iter().zip(args) {
            let e = self.atom_as(outer, a, t)?;
            let ml = self.fresh_local();
            lets.push((ml, e));
            sc.bind(*l, ml, t.clone());
        }
        // The inlined body delivers the call's value to the clause's exit
        // (its value type is the function's return type).
        let body = self.seq(&mut sc, &f.body, &Exit::Value(f.ret.clone()))?;
        let (bt, sp) = (f.ret.clone(), sc.sp);
        let e = self.wrap_lets(lets, body, sp);
        self.deliver(outer, e, &bt, exit)
    }

    // ---- the let spine ----------------------------------------------------

    fn exit_ty(&mut self, sc: &Scope, x: &Exit) -> R<T> {
        match x {
            Exit::Value(t) => self.tyx(sc, t),
            Exit::Join(t, vs) => {
                let mut ts = vec![self.tyx(sc, t)?];
                for v in vs {
                    let vt = sc.vars[v].1.clone();
                    ts.push(self.tyx(sc, &vt)?);
                }
                Ok(self.intern(Ty::Tuple(ts)))
            }
            Exit::Body(i) => Ok(sc.loops[*i].mir_ty),
        }
    }

    fn cur_vars(&mut self, sc: &Scope, vs: &[LocalId]) -> R<Vec<E>> {
        let mut out = Vec::new();
        for v in vs {
            let (ml, t) = sc.vars[v].clone();
            let mt = self.tyx(sc, &t)?;
            out.push(self.var(ml, mt, sc.sp));
        }
        Ok(out)
    }

    /// Deliver a finished value to its exit.
    fn deliver(&mut self, sc: &Scope, e: E, t: &IrType, x: &Exit) -> R<E> {
        match x {
            Exit::Value(to) => self.coerce(sc, e, t, to),
            Exit::Join(to, vs) => {
                let v = self.coerce(sc, e, t, to)?;
                let mut args = vec![v];
                args.extend(self.cur_vars(sc, vs)?);
                let jt = self.exit_ty(sc, x)?;
                Ok(self.prim("tuple", jt, args, sc.sp))
            }
            Exit::Body(i) => {
                let fr = sc.loops[*i].clone();
                let args = self.cur_vars(sc, &fr.threaded)?;
                Ok(self.mk(fr.mir_ty, M::Continue(fr.lid, args), sc.sp))
            }
        }
    }

    /// A place update `a[i] = f(a[i])` (from `grid[i][j] = v`,
    /// `q[i].pos.x += 1`, ...) on an array of boxed elements: rather than
    /// borrow the element (leaving it shared, so its own update copies),
    /// take it out of the uniquely owned array (`ArrayEnsureUniqueVal` copies
    /// only when the array really is shared) and put the new element back.
    /// Handles the read when its matching write follows on the same let
    /// spine, and then that write. Returns whether it lowered `rhs`.
    #[allow(clippy::too_many_arguments)]
    fn slot_update(&mut self, sc: &mut Scope, frames: &mut Vec<Frame>, slots: &mut Vec<SlotTake>, var: LocalId, rhs: &IrRhs, body: &IrExpr, vty: &IrType) -> R<bool> {
        use ir::BuiltinOp as B;
        let sp = sc.sp;
        let IrRhs::Builtin { op: op @ (B::ArrayGet | B::ArraySet), args, arg_types } = rhs else {
            return Ok(false);
        };
        let (Some(Atom::Local(a)), Some(i @ (Atom::Local(_) | Atom::Int(_)))) = (args.first(), args.get(1)) else {
            return Ok(false);
        };
        if *op == B::ArraySet {
            let Some(k) = slots.iter().position(|t| t.arr == *a && t.idx == *i) else {
                return Ok(false);
            };
            let t = slots.remove(k);
            let ie = self.atom_as(sc, &args[1], &IrType::Int)?;
            let (ve, vt) = self.atom(sc, &args[2])?;
            let vt = match arg_types.get(2) {
                Some(d) => merge(&vt, d),
                None => vt,
            };
            let v = self.coerce(sc, ve, &vt, &t.el)?;
            let v = self.coerce(sc, v, &t.el, &IrType::Erased)?;
            let base = self.var(t.taken, t.mt, sp);
            let put = self.rt(RtOp::ArrayPutSlotVal, t.mt, vec![base, ie, v], sp);
            let ce = self.coerce(sc, put, &t.at, vty)?;
            let x = self.fresh_local();
            frames.push(Frame::Let(x, ce));
            sc.bind(var, x, vty.clone());
            return Ok(true);
        }
        let (ae, at0) = self.atom(sc, &args[0])?;
        let at = match arg_types.first() {
            Some(d) => merge(&at0, d),
            None => at0.clone(),
        };
        let IrType::Array(el) = &at else {
            return Ok(false);
        };
        if self.arr_kind(el) != ArrKind::Val || !slot_written_back(body, *a, i) {
            return Ok(false);
        }
        let el = (**el).clone();
        let mt = self.tyx(sc, &at)?;
        let x = self.coerce(sc, ae, &at0, &at)?;
        let ie = self.atom_as(sc, &args[1], &IrType::Int)?;
        let u = self.rt(RtOp::ArrayEnsureUniqueVal, mt, vec![x], sp);
        let vt = self.t_value();
        let tt = self.intern(Ty::Tuple(vec![mt, vt]));
        let take = self.rt(RtOp::ArrayTakeSlotVal, tt, vec![u, ie], sp);
        let (taken, elem) = (self.fresh_local(), self.fresh_local());
        frames.push(Frame::Match(take, Pattern::Tuple(vec![Pattern::Bind(taken), Pattern::Bind(elem)])));
        let ev = self.var(elem, vt, sp);
        let ce = self.coerce(sc, ev, &IrType::Erased, &el)?;
        let ce = self.coerce(sc, ce, &el, vty)?;
        let x = self.fresh_local();
        frames.push(Frame::Let(x, ce));
        sc.bind(var, x, vty.clone());
        slots.push(SlotTake { arr: *a, idx: i.clone(), taken, mt, at, el });
        Ok(true)
    }

    /// Mutable locals assigned inside `e` that are live (bound) here.
    fn join_vars(&self, sc: &Scope, e: &IrExpr) -> Vec<LocalId> {
        let mut set = BTreeSet::new();
        each_rhs(e, &mut |r| {
            if let IrRhs::Assign { var, .. } = r {
                if sc.vars.contains_key(var) {
                    set.insert(*var);
                }
            }
        });
        set.into_iter().collect()
    }

    /// Lower an expression whose value goes to `exit` (iterative over the
    /// let spine).
    fn seq(&mut self, sc: &mut Scope, e: &IrExpr, exit: &Exit) -> R<E> {
        let mut frames: Vec<Frame> = Vec::new();
        let mut slots: Vec<SlotTake> = Vec::new();
        let mut cur = e;
        let sp = sc.sp;
        let tail = loop {
            match cur {
                IrExpr::Let { var, rhs, body, .. } => {
                    let vty = self.lty(sc, *var);
                    if self.slot_update(sc, &mut frames, &mut slots, *var, rhs, body, &vty)? {
                        cur = body;
                        continue;
                    }
                    match rhs {
                        IrRhs::Break { .. } | IrRhs::Continue { .. } => break self.jump(sc, rhs, exit)?,
                        IrRhs::MakeClosure { func, captures }
                            if captures.iter().any(|a| matches!(a, Atom::Local(l) if sc.conts.contains_key(l))) && tail_closure_call(*var, body).is_some() =>
                        {
                            let args = tail_closure_call(*var, body).unwrap_or(&[]);
                            break self.inline_tail_closure(sc, *func, captures, args, exit)?;
                        }
                        IrRhs::Resume { k: Atom::Local(kl), args } if matches!(&**body, IrExpr::Atom(Atom::Local(l)) if l == var) && sc.conts.contains_key(kl) => {
                            let (r, rt) = self.resume(sc, *kl, args)?;
                            break self.deliver(sc, r, &rt, exit)?;
                        }
                        IrRhs::Builtin { op: op @ (ir::BuiltinOp::OpenReadDir | ir::BuiltinOp::OpenWriteDir), args, .. } => {
                            let w = *op == ir::BuiltinOp::OpenWriteDir;
                            let Some(res_ty) = dir_result_ty(self.p, w) else { return Err(self.internal(sc.src, sc.span, "native lowering: directory capabilities are missing")) };
                            let pe = self.atom_as(sc, &args[0], &IrType::String)?;
                            let path = self.fresh_local();
                            frames.push(Frame::Let(path, pe));
                            let strt = self.t_prim("String");
                            let pv = self.var(path, strt, sp);
                            let st_t = self.t_prim("I32");
                            let dt = self.t_prim("Dir");
                            let tt = self.intern(Ty::Tuple(vec![st_t, dt, strt]));
                            let call = self.rt(RtOp::DirOpen { writable: w }, tt, vec![pv], sp);
                            let (status, dir, err) = (self.fresh_local(), self.fresh_local(), self.fresh_local());
                            frames.push(Frame::Match(call, Pattern::Tuple(vec![Pattern::Bind(status), Pattern::Bind(dir), Pattern::Bind(err)])));
                            sc.opens.insert(*var, DirOpen { status, dir, err, path, res_ty });
                        }
                        IrRhs::Assign { var: v, value } => {
                            let target = sc.vars.get(v).map(|x| x.1.clone()).unwrap_or_else(|| self.lty(sc, *v));
                            let ce = self.atom_as(sc, value, &target)?;
                            let nl = self.fresh_local();
                            frames.push(Frame::Let(nl, ce));
                            sc.bind(*v, nl, target);
                            let u = self.lit(Literal::Unit, sp);
                            let ul = self.fresh_local();
                            frames.push(Frame::Let(ul, u));
                            sc.bind(*var, ul, IrType::Unit);
                        }
                        IrRhs::Expr(inner) => {
                            let vs = self.join_vars(sc, inner);
                            let m = sc.mark();
                            let x = if vs.is_empty() { Exit::Value(vty.clone()) } else { Exit::Join(vty.clone(), vs.clone()) };
                            let ie = self.seq(sc, inner, &x)?;
                            sc.undo(m);
                            self.bind_result(sc, &mut frames, *var, vty, ie, &vs)?;
                        }
                        IrRhs::Loop { id, body: lb } => {
                            let vs = self.join_vars(sc, lb);
                            let m = sc.mark();
                            let vt = self.tyx(sc, &vty)?;
                            let mir_ty = if vs.is_empty() {
                                vt
                            } else {
                                let mut ts = vec![vt];
                                for v in &vs {
                                    let t = sc.vars[v].1.clone();
                                    ts.push(self.tyx(sc, &t)?);
                                }
                                self.intern(Ty::Tuple(ts))
                            };
                            let lid = self.fresh_loop();
                            let mut params = Vec::new();
                            for v in &vs {
                                let (ml, t) = sc.vars[v].clone();
                                let mt = self.tyx(sc, &t)?;
                                let init = self.var(ml, mt, sp);
                                let pl = self.fresh_local();
                                params.push((pl, init));
                                sc.bind(*v, pl, t);
                            }
                            sc.loops.push(LoopFrame { ir: *id, lid, threaded: vs.clone(), val_ty: vty.clone(), mir_ty });
                            let fi = sc.loops.len() - 1;
                            let be = self.seq(sc, lb, &Exit::Body(fi))?;
                            sc.loops.pop();
                            sc.undo(m);
                            let le = self.mk(mir_ty, M::Loop(lid, params, be), sp);
                            self.bind_result(sc, &mut frames, *var, vty, le, &vs)?;
                        }
                        _ => {
                            let (re, rt) = self.rhs(sc, rhs, &vty)?;
                            let ce = self.coerce(sc, re, &rt, &vty)?;
                            let x = self.fresh_local();
                            frames.push(Frame::Let(x, ce));
                            sc.bind(*var, x, vty);
                        }
                    }
                    cur = body;
                }
                IrExpr::Atom(a) => {
                    let (ae, at) = self.atom(sc, a)?;
                    break self.deliver(sc, ae, &at, exit)?;
                }
                IrExpr::Switch { .. } => break self.switch(sc, cur, exit)?,
                IrExpr::Trap { message, source, span } => {
                    let code = if message.starts_with(crate::eval::KEY_ERROR_PREFIX) { TrapCode::Key } else { TrapCode::Internal };
                    break self.bottom(sc, exit, code, message.clone(), *source, *span)?;
                }
                IrExpr::Hole { name, source, span, .. } => {
                    break self.bottom(sc, exit, TrapCode::Hole, format!("reached typed hole `?{name}`"), *source, *span)?;
                }
            }
        };
        let mut out = tail;
        let t = self.ety(tail);
        for f in frames.into_iter().rev() {
            out = match f {
                Frame::Let(l, rhs) => self.mk(t, M::Let(l, rhs, out), sp),
                Frame::Match(rhs, pat) => self.mk(t, M::Match(rhs, vec![(pat, out)]), sp),
            };
        }
        Ok(out)
    }

    /// Bind the result of a nested expression (and rebind the mutable
    /// locals it threads back).
    fn bind_result(&mut self, sc: &mut Scope, frames: &mut Vec<Frame>, var: LocalId, vty: IrType, e: E, vs: &[LocalId]) -> R<()> {
        let x = self.fresh_local();
        if vs.is_empty() {
            frames.push(Frame::Let(x, e));
            sc.bind(var, x, vty);
            return Ok(());
        }
        let mut pats = vec![Pattern::Bind(x)];
        let mut binds = Vec::new();
        for v in vs {
            let t = sc.vars[v].1.clone();
            let nl = self.fresh_local();
            pats.push(Pattern::Bind(nl));
            binds.push((*v, nl, t));
        }
        frames.push(Frame::Match(e, Pattern::Tuple(pats)));
        sc.bind(var, x, vty);
        for (v, nl, t) in binds {
            sc.bind(v, nl, t);
        }
        Ok(())
    }

    fn find_loop(&self, sc: &Scope, id: u32) -> R<usize> {
        sc.loops.iter().rposition(|f| f.ir == id).ok_or_else(|| self.internal(sc.src, sc.span, format!("native lowering: loop #{id} is not active")))
    }

    fn jump(&mut self, sc: &Scope, rhs: &IrRhs, exit: &Exit) -> R<E> {
        let t = self.exit_ty(sc, exit)?;
        let sp = sc.sp;
        match rhs {
            IrRhs::Break { id, value } => {
                let fr = sc.loops[self.find_loop(sc, *id)?].clone();
                let v = self.atom_as(sc, value, &fr.val_ty)?;
                let payload = if fr.threaded.is_empty() {
                    v
                } else {
                    let mut args = vec![v];
                    args.extend(self.cur_vars(sc, &fr.threaded)?);
                    self.prim("tuple", fr.mir_ty, args, sp)
                };
                Ok(self.mk(t, M::Break(fr.lid, payload), sp))
            }
            IrRhs::Continue { id } => {
                let fr = sc.loops[self.find_loop(sc, *id)?].clone();
                let args = self.cur_vars(sc, &fr.threaded)?;
                Ok(self.mk(t, M::Continue(fr.lid, args), sp))
            }
            _ => unreachable!(),
        }
    }

    /// A trap (never returns) standing for a value of the exit's type.
    fn bottom(&mut self, sc: &Scope, exit: &Exit, code: TrapCode, msg: String, src: u32, span: Span) -> R<E> {
        let t = self.exit_ty(sc, exit)?;
        let sp = sc.sp;
        let caller = self.unique_span(src, span);
        self.traps.insert(caller, (code, msg));
        let f = self.lit(Literal::Bool(false), sp);
        let ut = self.t_unit();
        let check = self.mk(ut, M::Check(Contract { kind: CheckKind::Assert, pred: f, proved: false, caller, callee: caller }), sp);
        let lid = self.fresh_loop();
        let c = self.mk(t, M::Continue(lid, vec![]), sp);
        let u = self.fresh_local();
        let body = self.let_(u, check, c, sp);
        Ok(self.mk(t, M::Loop(lid, vec![], body), sp))
    }

    fn switch(&mut self, sc: &mut Scope, e: &IrExpr, exit: &Exit) -> R<E> {
        let IrExpr::Switch { scrut, arms, default, .. } = e else { unreachable!() };
        let sp = sc.sp;
        let rt = self.exit_ty(sc, exit)?;
        if let Atom::Local(l) = scrut {
            if let Some(o) = sc.opens.get(l).cloned() {
                return self.switch_open(sc, &o, arms, default.as_deref(), exit, rt);
            }
        }
        let (se, st) = self.atom(sc, scrut)?;
        // Float / String scrutinees: an if-chain.
        if matches!(st, IrType::Float | IrType::String) {
            let mut lets = Vec::new();
            let (sl, stt) = self.tmp(&mut lets, se);
            let mut out = match default {
                Some(d) => {
                    let m = sc.mark();
                    let r = self.seq(sc, d, exit)?;
                    sc.undo(m);
                    r
                }
                None => self.bottom(sc, exit, TrapCode::Internal, "no switch arm matched".into(), sc.src, sc.span)?,
            };
            for arm in arms.iter().rev() {
                let m = sc.mark();
                let body = self.seq(sc, &arm.body, exit)?;
                sc.undo(m);
                let bt = self.t_prim("Bool");
                let sv = self.var(sl, stt, sp);
                let cond = match &arm.pat {
                    ir::SwitchPat::Float(x) => {
                        let lx = self.lit(Literal::F64(x.to_bits()), sp);
                        self.prim("eq_f64", bt, vec![sv, lx], sp)
                    }
                    ir::SwitchPat::Str(s) => {
                        let lx = self.str_lit(s, sp);
                        self.rt(RtOp::StrEq, bt, vec![sv, lx], sp)
                    }
                    _ => return Err(self.internal(sc.src, sc.span, "native lowering: mismatched switch pattern")),
                };
                out = self.if_(cond, body, out, sp);
            }
            return Ok(self.wrap_lets(lets, out, sp));
        }
        let scrut_e = match self.class(&st) {
            Class::Sized(k) => {
                let it = self.t_prim("Int");
                self.rt(RtOp::Num(lir::NumOp::ToI64, k), it, vec![se], sp)
            }
            _ => se,
        };
        // An irrefutable match on a single-constructor type (a destructuring
        // `let` or clause parameter) binds its fields with projections: no
        // branch, and the clause shapes the LIR lowering recognizes stay
        // straight-line.
        if let ([arm], None, IrType::Adt(i, _)) = (arms.as_slice(), default, &st) {
            if let ir::SwitchPat::Ctor { ty, tag } = &arm.pat {
            if i == ty && self.p.types[ty.index()].ctors.len() == 1 {
                let m = sc.mark();
                let fields = self.ctor_fields(&st, *tag);
                let mut lets = Vec::new();
                let (sl, stt) = self.tmp(&mut lets, scrut_e);
                for (fi, (l, _)) in arm.bindings.iter().enumerate() {
                    let ft = fields.get(fi).cloned().unwrap_or(IrType::Erased);
                    let want = self.lty(sc, *l);
                    let ftt = self.tyx(sc, &ft)?;
                    let sv = self.var(sl, stt, sp);
                    let fe = self.mk(ftt, M::Field(sv, fi as u32), sp);
                    let wt = self.tyx(sc, &want)?;
                    let pl = self.fresh_local();
                    lets.push((pl, fe));
                    if ftt == wt {
                        sc.bind(*l, pl, ft);
                    } else {
                        let v = self.var(pl, ftt, sp);
                        let c = self.coerce(sc, v, &ft, &want)?;
                        let nl = self.fresh_local();
                        lets.push((nl, c));
                        sc.bind(*l, nl, want);
                    }
                }
                let body = self.seq(sc, &arm.body, exit)?;
                sc.undo(m);
                return Ok(self.wrap_lets(lets, body, sp));
            }
            }
        }
        let mut marms = Vec::new();
        for arm in arms {
            let m = sc.mark();
            let mut inner_lets = Vec::new();
            let pat = match &arm.pat {
                ir::SwitchPat::Ctor { ty, tag } => {
                    let inst = match &st {
                        IrType::Adt(i, _) if i == ty => st.clone(),
                        _ => return Err(self.uns(sc, format!("native code cannot match on a value of type `{}`", self.type_name(&st)))),
                    };
                    let fields = self.ctor_fields(&inst, *tag);
                    let cs = self.ctor_sym(&inst, *tag).map_err(|m| self.uns(sc, m))?;
                    let mut pats = Vec::new();
                    for (i, (l, _)) in arm.bindings.iter().enumerate() {
                        let ft = fields.get(i).cloned().unwrap_or(IrType::Erased);
                        let want = self.lty(sc, *l);
                        let pl = self.fresh_local();
                        pats.push(Pattern::Bind(pl));
                        let ftt = self.tyx(sc, &ft)?;
                        let wt = self.tyx(sc, &want)?;
                        if ftt == wt {
                            sc.bind(*l, pl, ft);
                        } else {
                            let v = self.var(pl, ftt, sp);
                            let c = self.coerce(sc, v, &ft, &want)?;
                            let nl = self.fresh_local();
                            inner_lets.push((nl, c));
                            sc.bind(*l, nl, want);
                        }
                    }
                    Pattern::Construct(cs, pats)
                }
                ir::SwitchPat::Int(n) => Pattern::Lit(Literal::I64(*n)),
                ir::SwitchPat::Bool(b) => Pattern::Lit(Literal::Bool(*b)),
                _ => return Err(self.internal(sc.src, sc.span, "native lowering: mismatched switch pattern")),
            };
            let body = self.seq(sc, &arm.body, exit)?;
            let body = self.wrap_lets(inner_lets, body, sp);
            sc.undo(m);
            marms.push((pat, body));
        }
        if let Some(d) = default {
            let m = sc.mark();
            let body = self.seq(sc, d, exit)?;
            sc.undo(m);
            marms.push((Pattern::Wild, body));
        }
        Ok(self.mk(rt, M::Match(scrut_e, marms), sp))
    }
}

impl<'p> Lx<'p> {
    /// `switch` on a directory open: branch on the runtime status, binding
    /// the capability (`Ok`) or the `IoError` (`Err`) directly.
    fn switch_open(&mut self, sc: &mut Scope, o: &DirOpen, arms: &[ir::SwitchArm], default: Option<&IrExpr>, exit: &Exit, rt: T) -> R<E> {
        let sp = sc.sp;
        let IrType::Adt(_, rargs) = &o.res_ty else { return Err(self.internal(sc.src, sc.span, "native lowering: bad directory result type")) };
        let (cap_ty, ioe_ty) = (rargs[0].clone(), rargs[1].clone());
        let mut bodies = [None, None];
        for arm in arms {
            let ir::SwitchPat::Ctor { tag, .. } = arm.pat else { return Err(self.internal(sc.src, sc.span, "native lowering: mismatched switch pattern")) };
            if tag > 1 || bodies[tag as usize].is_some() {
                continue;
            }
            let m = sc.mark();
            let mut lets = Vec::new();
            if let Some((l, _)) = arm.bindings.first() {
                let (bl, bt) = if tag == 0 {
                    (o.dir, cap_ty.clone())
                } else {
                    let ie = self.io_error_value(sc, &ioe_ty, o.status, o.err, o.path, true)?;
                    let il = self.fresh_local();
                    lets.push((il, ie));
                    (il, ioe_ty.clone())
                };
                let want = self.lty(sc, *l);
                let (bm, wm) = (self.tyx(sc, &bt)?, self.tyx(sc, &want)?);
                if bm == wm {
                    sc.bind(*l, bl, bt);
                } else {
                    let v = self.var(bl, bm, sp);
                    let c = self.coerce(sc, v, &bt, &want)?;
                    let nl = self.fresh_local();
                    lets.push((nl, c));
                    sc.bind(*l, nl, want);
                }
            }
            let body = self.seq(sc, &arm.body, exit)?;
            sc.undo(m);
            bodies[tag as usize] = Some(self.wrap_lets(lets, body, sp));
        }
        let mut out = Vec::new();
        for b in &mut bodies {
            out.push(match b.take() {
                Some(b) => b,
                None => match default {
                    Some(d) => {
                        let m = sc.mark();
                        let r = self.seq(sc, d, exit)?;
                        sc.undo(m);
                        r
                    }
                    None => self.bottom(sc, exit, TrapCode::Internal, "no switch arm matched".into(), sc.src, sc.span)?,
                },
            });
        }
        let err_b = out.pop().unwrap();
        let ok_b = out.pop().unwrap();
        let st_t = self.t_prim("I32");
        let sv = self.var(o.status, st_t, sp);
        Ok(self.mk(rt, M::Match(sv, vec![(Pattern::Lit(Literal::I32(0)), ok_b), (Pattern::Wild, err_b)]), sp))
    }

    /// Lower a right-hand side; returns the expression and its IR type.
    fn rhs(&mut self, sc: &mut Scope, rhs: &IrRhs, vty: &IrType) -> R<(E, IrType)> {
        let p = self.p;
        let sp = sc.sp;
        match rhs {
            IrRhs::Atom(a) => self.atom(sc, a),
            IrRhs::Construct { ty, tag, args } => {
                let t = match vty {
                    IrType::Adt(i, _) if i == ty => vty.clone(),
                    _ => return Err(self.uns(sc, format!("native code cannot represent a `{}` value of unknown instance", p.types[ty.index()].name))),
                };
                let fields = self.ctor_fields(&t, *tag);
                let mut es = Vec::new();
                for (a, ft) in args.iter().zip(&fields) {
                    es.push(self.atom_as(sc, a, ft)?);
                }
                let cs = self.ctor_sym(&t, *tag).map_err(|m| self.uns(sc, m))?;
                let mt = self.tyx(sc, &t)?;
                Ok((self.mk(mt, M::Construct(cs, es), sp), t))
            }
            IrRhs::Tuple(xs) => {
                if xs.is_empty() {
                    return Ok((self.lit(Literal::Unit, sp), IrType::Unit));
                }
                let ts: Vec<IrType> = match vty {
                    IrType::Tuple(ts) if ts.len() == xs.len() => ts.clone(),
                    _ => {
                        let mut v = Vec::new();
                        for a in xs {
                            v.push(self.atom(sc, a)?.1);
                        }
                        v
                    }
                };
                let mut es = Vec::new();
                for (a, t) in xs.iter().zip(&ts) {
                    es.push(self.atom_as(sc, a, t)?);
                }
                let t = IrType::Tuple(ts);
                let mt = self.tyx(sc, &t)?;
                Ok((self.prim("tuple", mt, es, sp), t))
            }
            IrRhs::Record(fs) => {
                if fs.is_empty() {
                    return Ok((self.lit(Literal::Unit, sp), IrType::Unit));
                }
                let ts: Vec<(String, IrType)> = match vty {
                    IrType::Record(ts) if ts.len() == fs.len() => ts.clone(),
                    _ => {
                        let mut v = Vec::new();
                        for (n, a) in fs {
                            v.push((n.clone(), self.atom(sc, a)?.1));
                        }
                        v
                    }
                };
                let mut es = Vec::new();
                for ((_, a), (_, t)) in fs.iter().zip(&ts) {
                    es.push(self.atom_as(sc, a, t)?);
                }
                let t = IrType::Record(ts);
                let mt = self.tyx(sc, &t)?;
                Ok((self.prim("tuple", mt, es, sp), t))
            }
            IrRhs::RecordUpdate { base, fields } => {
                let (be, bt) = self.atom(sc, base)?;
                let IrType::Record(fs) = bt.clone() else { return Err(self.uns(sc, "native code cannot update a record of unknown shape")) };
                let mut lets = Vec::new();
                let (bl, btt) = self.tmp(&mut lets, be);
                let mut es = Vec::new();
                for (i, (n, ft)) in fs.iter().enumerate() {
                    match fields.iter().find(|(m, _)| m == n) {
                        Some((_, a)) => es.push(self.atom_as(sc, a, ft)?),
                        None => {
                            let fmt = self.tyx(sc, ft)?;
                            let bv = self.var(bl, btt, sp);
                            es.push(self.mk(fmt, M::Field(bv, i as u32), sp));
                        }
                    }
                }
                let r = self.prim("tuple", btt, es, sp);
                Ok((self.wrap_lets(lets, r, sp), bt))
            }
            IrRhs::ArrayLit(xs) => {
                let t = match vty {
                    IrType::Array(_) => vty.clone(),
                    _ => return Err(self.uns(sc, "native code cannot represent an array of unknown element type")),
                };
                let IrType::Array(el) = &t else { unreachable!() };
                let el = (**el).clone();
                let mt = self.tyx(sc, &t)?;
                let k = self.arr_kind(&el);
                let (new, push) = match k {
                    ArrKind::F64 => (RtOp::ArrayNewF64, RtOp::ArrayPushF64),
                    ArrKind::I64 => (RtOp::ArrayNewI64, RtOp::ArrayPushI64),
                    ArrKind::Val => (RtOp::ArrayNewVal, RtOp::ArrayPushVal),
                };
                let slot = if k == ArrKind::Val { IrType::Erased } else { el.clone() };
                let mut lets = Vec::new();
                let e0 = self.rt(new, mt, vec![], sp);
                let (mut acc, _) = self.tmp(&mut lets, e0);
                for a in xs {
                    let (ae, at) = self.atom(sc, a)?;
                    let ae = self.coerce(sc, ae, &at, &el)?;
                    let ae = self.coerce(sc, ae, &el, &slot)?;
                    let av = self.var(acc, mt, sp);
                    let pe = self.rt(push, mt, vec![av, ae], sp);
                    acc = self.tmp(&mut lets, pe).0;
                }
                let r = self.var(acc, mt, sp);
                Ok((self.wrap_lets(lets, r, sp), t))
            }
            IrRhs::FieldGet { base, field } => {
                let (be, bt) = self.atom(sc, base)?;
                let (i, ft) = match (field, &bt) {
                    (ir::Field::Index(i), IrType::Tuple(ts)) if (*i as usize) < ts.len() => (*i, ts[*i as usize].clone()),
                    (ir::Field::Label(n), IrType::Record(fs)) => match fs.iter().position(|f| &f.0 == n) {
                        Some(i) => (i as u32, fs[i].1.clone()),
                        None => return Err(self.internal(sc.src, sc.span, format!("native lowering: no field `{n}`"))),
                    },
                    (ir::Field::Ctor(i), IrType::Adt(..)) => {
                        let fs = self.ctor_fields(&bt, 0);
                        match fs.get(*i as usize) {
                            Some(t) => (*i, t.clone()),
                            None => return Err(self.internal(sc.src, sc.span, "native lowering: bad constructor field")),
                        }
                    }
                    _ => return Err(self.uns(sc, format!("native code cannot read a field of a value of type `{}`", self.type_name(&bt)))),
                };
                let mt = self.tyx(sc, &ft)?;
                Ok((self.mk(mt, M::Field(be, i), sp), ft))
            }
            IrRhs::MakeClosure { func, captures } => {
                let s = self.sigs[func.index()].clone();
                let fty = match vty {
                    IrType::Fn(ps, _) if ps.len() == s.params.len() && !has_erased(vty) => vty.clone(),
                    _ => IrType::Fn(s.params.clone(), Box::new(s.ret.clone())),
                };
                let IrType::Fn(ps, r) = &fty else { unreachable!() };
                let mut args = Vec::new();
                for (a, ct) in captures.iter().zip(&s.caps) {
                    args.push(self.atom_as(sc, a, ct)?);
                }
                let mut params = Vec::new();
                for (pt, st) in ps.iter().zip(&s.params) {
                    let l = self.fresh_local();
                    params.push(l);
                    let ptt = self.tyx(sc, pt)?;
                    let pe = self.var(l, ptt, sp);
                    args.push(self.coerce(sc, pe, pt, st)?);
                }
                let callee = self.fn_ref(sc, *func)?;
                let rt = self.tyx(sc, &s.ret)?;
                let call = self.mk(rt, M::Call(callee, args), sp);
                let body = self.coerce(sc, call, &s.ret, r)?;
                let lt = self.tyx(sc, &fty)?;
                Ok((self.mk(lt, M::Lambda(params, body), sp), fty.clone()))
            }
            IrRhs::CallDirect { func, args } => {
                let s = self.sigs[func.index()].clone();
                let mut es = Vec::new();
                for (a, t) in args.iter().zip(s.caps.iter().chain(&s.params)) {
                    es.push(self.atom_as(sc, a, t)?);
                }
                let callee = self.fn_ref(sc, *func)?;
                let rt = self.tyx(sc, &s.ret)?;
                Ok((self.mk(rt, M::Call(callee, es), sp), s.ret))
            }
            IrRhs::CallIndirect { callee, args } => {
                let (ce, ct) = self.atom(sc, callee)?;
                // A continuation stored and read back (`resume` as a value)
                // is called like any closure.
                let (IrType::Fn(ps, r) | IrType::Cont(ps, r)) = &ct else { return Err(self.uns(sc, "native code cannot call a function value of unknown type")) };
                let mut es = Vec::new();
                for (a, t) in args.iter().zip(ps) {
                    es.push(self.atom_as(sc, a, t)?);
                }
                let rt = self.tyx(sc, r)?;
                Ok((self.mk(rt, M::Call(ce, es), sp), (**r).clone()))
            }
            IrRhs::Builtin { op, args, arg_types } => self.builtin(sc, *op, args, arg_types, vty),
            IrRhs::Perform { effect, op, args, effect_args, target } => self.perform(sc, *effect, *op, args, effect_args, target.as_ref()),
            IrRhs::Handle(h) => self.handle(sc, h, vty),
            IrRhs::Resume { k, args } => match k {
                Atom::Local(kl) if sc.conts.contains_key(kl) => self.resume(sc, *kl, args),
                // A first-class continuation (an alias, a capture or a
                // parameter) is called like a closure.
                _ => {
                    let (ke, kt) = self.atom(sc, k)?;
                    let IrType::Cont(kps, r) = kt else {
                        return Err(self.uns(sc, "native code resumes a value that is not a continuation"));
                    };
                    if args.len() != 1 || kps.len() != 1 {
                        return Err(self.uns(sc, "native code resumes a first-class continuation of a stateful handler (only its own clause can pass the new state)"));
                    }
                    let v = self.atom_as(sc, &args[0], &kps[0])?;
                    let rt = self.tyx(sc, &r)?;
                    Ok((self.mk(rt, M::Call(ke, vec![v]), sp), *r))
                }
            },
            IrRhs::ContractCheck { kind, cond, message, source, blame, caller, proved, .. } => {
                let ce = self.atom_as(sc, cond, &IrType::Bool)?;
                let code = if *proved {
                    TrapCode::ProverSoundness
                } else {
                    match kind {
                        ir::ContractKind::Requires => TrapCode::ContractRequires,
                        ir::ContractKind::Ensures => TrapCode::ContractEnsures,
                        ir::ContractKind::Assert => TrapCode::ContractAssert,
                        ir::ContractKind::Decreases => TrapCode::ContractDecreases,
                        ir::ContractKind::Invariant => TrapCode::ContractInvariant,
                    }
                };
                let caller_sp = self.unique_span(*source, caller.unwrap_or(*blame));
                let callee_sp = self.span(*source, *blame);
                let file = self.mir.files.get(*source as usize).cloned().unwrap_or_default();
                let mut detail = message.clone();
                if *proved {
                    detail.push_str(" (this check was statically proved, so the prover is unsound here; please report it)");
                }
                detail.push_str(&format!(" [{}:{}..{}]", file, blame.start, blame.end));
                self.traps.insert(caller_sp, (code, detail));
                let ck = match kind {
                    ir::ContractKind::Requires => CheckKind::Requires,
                    ir::ContractKind::Ensures => CheckKind::Ensures,
                    ir::ContractKind::Assert => CheckKind::Assert,
                    ir::ContractKind::Decreases => CheckKind::Decreases,
                    ir::ContractKind::Invariant => CheckKind::Invariant,
                };
                let ut = self.t_unit();
                Ok((self.mk(ut, M::Check(Contract { kind: ck, pred: ce, proved: false, caller: caller_sp, callee: callee_sp }), sp), IrType::Unit))
            }
            IrRhs::Mask { label, body, .. } | IrRhs::Dup { label, body } => {
                let (esym, _) = self.effect(label.effect, &label.args).map_err(|m| self.uns(sc, m))?;
                let l = Label { effect: esym, args: vec![], instance: Instance::Ambient };
                let (be, bt) = self.rhs(sc, body, vty)?;
                let t = self.ety(be);
                let op = match rhs {
                    IrRhs::Mask { behind, .. } => M::Mask(l, *behind, be),
                    _ => M::Dup(l, be),
                };
                Ok((self.mk(t, op, sp), bt))
            }
            IrRhs::Expr(_) | IrRhs::Loop { .. } | IrRhs::Assign { .. } | IrRhs::Break { .. } | IrRhs::Continue { .. } => {
                Err(self.internal(sc.src, sc.span, "native lowering: control right-hand side outside a let spine"))
            }
        }
    }

    fn resume(&mut self, sc: &Scope, k: LocalId, args: &[Atom]) -> R<(E, IrType)> {
        let ci = sc.conts[&k].clone();
        let v = match args.first() {
            Some(a) => self.atom_as(sc, a, &ci.val)?,
            None => self.lit(Literal::Unit, sc.sp),
        };
        let st = match (&ci.state, args.get(1)) {
            (Some(t), Some(a)) => Some(self.atom_as(sc, a, t)?),
            (None, None) => None,
            _ => return Err(self.uns(sc, "native handler clause resumes with the wrong handler state")),
        };
        let rt = self.tyx(sc, &ci.result)?;
        Ok((self.mk(rt, M::Resume(ci.k, v, st), sc.sp), ci.result))
    }

    /// The effect instance of a scoped handler site (one MIR effect per
    /// site, so a targeted perform reaches exactly that handler).
    fn site_effect(&mut self, sc: &Scope, s: usize) -> R<(Sym, Vec<Sym>)> {
        if let Some(x) = self.site_eff.get(&s) {
            return Ok(x.clone());
        }
        let (eff, args) = self.sites[s].clone();
        let ed = &self.p.effects[eff.index()];
        let base = format!("{}@{}", ed.name, s);
        let esym = sym("effect", vec![base.clone()]);
        let ops: Vec<Sym> = ed.ops.iter().map(|o| sym("op", vec![base.clone(), o.name.clone()])).collect();
        let mut decls = Vec::new();
        for (oi, os) in ops.iter().enumerate() {
            let (pts, rt) = self.op_types(eff, &args, oi as u32);
            let mut params = Vec::new();
            for pt in &pts {
                params.push(self.tyx(sc, pt)?);
            }
            let result = self.tyx(sc, &rt)?;
            decls.push(EffectOpDecl { name: os.clone(), params, result, abort: ed.ops[oi].abort });
        }
        self.mir.effects.insert(esym.clone(), EffectDecl { ops: decls });
        self.site_eff.insert(s, (esym.clone(), ops.clone()));
        Ok((esym, ops))
    }

    fn perform(&mut self, sc: &Scope, effect: ir::EffectIdx, op: u32, args: &[Atom], effect_args: &[IrType], target: Option<&Atom>) -> R<(E, IrType)> {
        let sp = sc.sp;
        let (esym, ops) = match target {
            Some(t) => {
                let (te, tt) = self.atom(sc, t)?;
                if let IrType::Cap(e) = &tt {
                    if self.is_dir_effect(*e) {
                        return self.dir_perform(sc, *e, op, te, args);
                    }
                }
                let site = match t {
                    Atom::Local(l) => self.cap_site.get(&(sc.fid as u32, l.0)).copied(),
                    _ => None,
                };
                match site {
                    Some(s) if s != usize::MAX => self.site_effect(sc, s)?,
                    _ => return Err(self.uns(sc, format!("native code cannot tell statically which handler a scoped `{}` operation reaches", self.p.effects[effect.index()].name))),
                }
            }
            None => {
                let ed = &self.p.effects[effect.index()];
                let fs_op = ed.ops.get(op as usize).map(|o| o.name.as_str());
                if ed.host
                    && matches!((ed.name.as_str(), fs_op), ("ReadFS", Some("read_file")) | ("WriteFS", Some("write_file")))
                    && !self.handled_effects.contains(&(effect.index() as u32))
                {
                    // Nothing in the program handles the effect, so every
                    // perform reaches the host: call the runtime directly.
                    return self.host_fs_perform(sc, effect, op, args);
                }
                if ed.host && ed.name == "Net" && !self.handled_effects.contains(&(effect.index() as u32)) {
                    return self.host_net_perform(sc, effect, op, args);
                }
                if ed.host && matches!(ed.name.as_str(), "Args" | "Env" | "CapsScope") && !self.handled_effects.contains(&(effect.index() as u32)) {
                    let (pts, _) = self.op_types(effect, &[], op);
                    let mut lets = Vec::new();
                    let mut ls = Vec::with_capacity(args.len());
                    for (a, t) in args.iter().zip(&pts) {
                        let e = self.atom_as(sc, a, t)?;
                        let (l, _) = self.tmp(&mut lets, e);
                        ls.push(l);
                    }
                    let (m, res_ty) = self.host_ctx_call(sc, effect, op, &ls)?;
                    return Ok((self.wrap_lets(lets, m, sp), res_ty));
                }
                if ed.host && ed.name == "Process" && !self.handled_effects.contains(&(effect.index() as u32)) {
                    let (pts, _) = self.op_types(effect, &[], op);
                    let mut es = Vec::with_capacity(args.len());
                    for (a, t) in args.iter().zip(&pts) {
                        es.push(self.atom_as(sc, a, t)?);
                    }
                    return self.host_process_call(sc, effect, op, es);
                }
                self.effect(effect, effect_args).map_err(|m| self.uns(sc, m))?
            }
        };
        let (pts, rt) = self.op_types(effect, effect_args, op);
        let mut es = Vec::new();
        for (a, t) in args.iter().zip(&pts) {
            es.push(self.atom_as(sc, a, t)?);
        }
        let mt = self.tyx(sc, &rt)?;
        let l = Label { effect: esym, args: vec![], instance: Instance::Ambient };
        Ok((self.mk(mt, M::Perform(l, ops[op as usize].clone(), es), sp), rt))
    }

    /// `Result[x, IoError]` from an I/O status, an ok value and an error
    /// message.
    fn io_result(&mut self, sc: &Scope, res_ty: &IrType, status: Local, ok: E, err: Local, path: Local, opening: bool) -> R<E> {
        let sp = sc.sp;
        let rt = self.tyx(sc, res_ty)?;
        let IrType::Adt(_, rargs) = res_ty else { return Err(self.internal(sc.src, sc.span, "native lowering: bad I/O result type")) };
        let ioe_ty = rargs.get(1).cloned().unwrap_or(IrType::Erased);
        let okc = self.ctor_sym(res_ty, 0).map_err(|m| self.uns(sc, m))?;
        let errc = self.ctor_sym(res_ty, 1).map_err(|m| self.uns(sc, m))?;
        let ioe_v = self.io_error_value(sc, &ioe_ty, status, err, path, opening)?;
        let err_v = self.mk(rt, M::Construct(errc, vec![ioe_v]), sp);
        let ok_v = self.mk(rt, M::Construct(okc, vec![ok]), sp);
        let st_t = self.t_prim("I32");
        let sv = self.var(status, st_t, sp);
        Ok(self.mk(rt, M::Match(sv, vec![(Pattern::Lit(Literal::I32(0)), ok_v), (Pattern::Wild, err_v)]), sp))
    }

    /// The `IoError` for a failed runtime I/O operation (status code, path,
    /// and the runtime's message).
    fn io_error_value(&mut self, sc: &Scope, ioe_ty: &IrType, status: Local, err: Local, path: Local, opening: bool) -> R<E> {
        let sp = sc.sp;
        let IrType::Adt(ioe, _) = ioe_ty else { return Err(self.internal(sc.src, sc.span, "native lowering: bad IoError type")) };
        let kind_ty = self.p.types[ioe.index()].ctors[0].fields[0].clone();
        let ioec = self.ctor_sym(ioe_ty, 0).map_err(|m| self.uns(sc, m))?;
        let kt = self.tyx(sc, &kind_ty)?;
        let st_t = self.t_prim("I32");
        let mut karms = Vec::new();
        for (code, tag) in [(1, 0u32), (2, 1), (3, if opening { 4 } else { 2 }), (4, 3), (5, 4)] {
            let c = self.ctor_sym(&kind_ty, tag).map_err(|m| self.uns(sc, m))?;
            karms.push((Pattern::Lit(Literal::I32(code)), self.mk(kt, M::Construct(c, vec![]), sp)));
        }
        let other = self.ctor_sym(&kind_ty, 5).map_err(|m| self.uns(sc, m))?;
        karms.push((Pattern::Wild, self.mk(kt, M::Construct(other, vec![]), sp)));
        let sv = self.var(status, st_t, sp);
        let kind = self.mk(kt, M::Match(sv, karms), sp);
        let strt = self.t_prim("String");
        let pv = self.var(path, strt, sp);
        let ev = self.var(err, strt, sp);
        let ev = if opening {
            let pre = self.str_lit("cannot open directory: ", sp);
            self.concat(pre, ev, sp)
        } else {
            ev
        };
        let iet = self.tyx(sc, ioe_ty)?;
        Ok(self.mk(iet, M::Construct(ioec, vec![kind, pv, ev]), sp))
    }

    /// The host's `read_file` / `write_file` (paths relative to the working
    /// directory, as for the evaluator's host), as a runtime call building
    /// the `Result[_, IoError]`.
    fn host_fs_perform(&mut self, sc: &Scope, eff: ir::EffectIdx, op: u32, args: &[Atom]) -> R<(E, IrType)> {
        let sp = sc.sp;
        let writes = self.p.effects[eff.index()].ops[op as usize].name == "write_file";
        let mut lets = Vec::new();
        let pe = self.atom_as(sc, &args[0], &IrType::String)?;
        let (path, _) = self.tmp(&mut lets, pe);
        let content = if writes { Some(self.atom_as(sc, &args[1], &IrType::String)?) } else { None };
        let (m, res_ty) = self.host_fs_call(sc, eff, op, path, content)?;
        Ok((self.wrap_lets(lets, m, sp), res_ty))
    }

    /// The runtime call behind the host's `read_file` (`content` = `None`)
    /// or `write_file` of the string in local `path`.
    fn host_fs_call(&mut self, sc: &Scope, eff: ir::EffectIdx, op: u32, path: Local, content: Option<E>) -> R<(E, IrType)> {
        let sp = sc.sp;
        let res_ty = self.p.effects[eff.index()].ops[op as usize].ret.clone();
        let strt = self.t_prim("String");
        let mut rargs = vec![self.var(path, strt, sp)];
        let writes = content.is_some();
        rargs.extend(content);
        let st_t = self.t_prim("I32");
        let st = self.fresh_local();
        let err = self.fresh_local();
        let (rop, mt, pats, ok) = if writes {
            let tt = self.intern(Ty::Tuple(vec![st_t, strt]));
            let u = self.lit(Literal::Unit, sp);
            (RtOp::HostWriteFile, tt, vec![Pattern::Bind(st), Pattern::Bind(err)], u)
        } else {
            let v = self.fresh_local();
            let tt = self.intern(Ty::Tuple(vec![st_t, strt, strt]));
            let okv = self.var(v, strt, sp);
            (RtOp::HostReadFile, tt, vec![Pattern::Bind(st), Pattern::Bind(v), Pattern::Bind(err)], okv)
        };
        let call = self.rt(rop, mt, rargs, sp);
        let body = self.io_result(sc, &res_ty, st, ok, err, path, false)?;
        let rt = self.ety(body);
        Ok((self.mk(rt, M::Match(call, vec![(Pattern::Tuple(pats), body)]), sp), res_ty))
    }

    /// A host `Net` operation that no handler in the program can reach, as
    /// a direct runtime call.
    fn host_net_perform(&mut self, sc: &Scope, eff: ir::EffectIdx, op: u32, args: &[Atom]) -> R<(E, IrType)> {
        let sp = sc.sp;
        let (pts, _) = self.op_types(eff, &[], op);
        let mut lets = Vec::new();
        let mut ls = Vec::with_capacity(args.len());
        for (a, t) in args.iter().zip(&pts) {
            let e = self.atom_as(sc, a, t)?;
            let (l, _) = self.tmp(&mut lets, e);
            ls.push(l);
        }
        let (m, res_ty) = self.host_net_call(sc, eff, op, &ls)?;
        Ok((self.wrap_lets(lets, m, sp), res_ty))
    }

    /// The runtime call behind host `Net` operation `op` on the argument
    /// locals `args` (as `NetTable` in src/host.rs): the fallible operations
    /// build their `Result[_, IoError]` from the runtime's status, value,
    /// message and error path.
    fn host_net_call(&mut self, sc: &Scope, eff: ir::EffectIdx, op: u32, args: &[Local]) -> R<(E, IrType)> {
        let sp = sc.sp;
        let od = &self.p.effects[eff.index()].ops[op as usize];
        let name = od.name.clone();
        let res_ty = od.ret.clone();
        let strt = self.t_prim("String");
        let it = self.t_prim("Int");
        let bt = self.t_prim("Bool");
        let byt = self.tyx(sc, &IrType::Bytes)?;
        // Argument kinds: `s` String, `i` Int, `b` Bool, `y` Bytes.
        let (rop, kinds): (RtOp, &[u8]) = match name.as_str() {
            "net_listen" => (RtOp::NetListen, b"si"),
            "net_connect" => (RtOp::NetConnect, b"si"),
            "net_accept" => (RtOp::NetAccept, b"i"),
            "net_read" => (RtOp::NetRead, b"ii"),
            "net_write" => (RtOp::NetWrite, b"is"),
            "net_port" => (RtOp::NetPort, b"i"),
            "net_close" => (RtOp::NetClose, b"i"),
            "net_dial" => (RtOp::NetDial, b"sib"),
            "net_read_bytes" => (RtOp::NetReadBytes, b"ii"),
            "net_write_bytes" => (RtOp::NetWriteBytes, b"iy"),
            other => return Err(self.uns(sc, format!("native code has no host `Net.{other}`"))),
        };
        if args.len() != kinds.len() {
            return Err(self.internal(sc.src, sc.span, "native lowering: bad `Net` operation arity"));
        }
        let mut rargs = Vec::with_capacity(args.len());
        for (l, k) in args.iter().zip(kinds) {
            let t = match k {
                b's' => strt,
                b'b' => bt,
                b'y' => byt,
                _ => it,
            };
            rargs.push(self.var(*l, t, sp));
        }
        match rop {
            RtOp::NetPort => return Ok((self.rt(rop, it, rargs, sp), res_ty)),
            RtOp::NetClose => {
                let ut = self.t_prim("Unit");
                return Ok((self.rt(rop, ut, rargs, sp), res_ty));
            }
            _ => {}
        }
        let st_t = self.t_prim("I32");
        let vt = match rop {
            RtOp::NetRead => strt,
            RtOp::NetReadBytes => byt,
            _ => it,
        };
        let (st, v, err, path) = (self.fresh_local(), self.fresh_local(), self.fresh_local(), self.fresh_local());
        let tt = self.intern(Ty::Tuple(vec![st_t, vt, strt, strt]));
        let call = self.rt(rop, tt, rargs, sp);
        let okv = self.var(v, vt, sp);
        let body = self.io_result(sc, &res_ty, st, okv, err, path, false)?;
        let rt = self.ety(body);
        let pat = Pattern::Tuple(vec![Pattern::Bind(st), Pattern::Bind(v), Pattern::Bind(err), Pattern::Bind(path)]);
        Ok((self.mk(rt, M::Match(call, vec![(pat, body)]), sp), res_ty))
    }

    /// v1.2 host `Args.args()`, `Env.env_var(name)` and the synthetic
    /// `CapsScope` checks (src/pkg/scope.rs) on the argument locals `args`,
    /// as runtime calls on the context's argument and environment snapshot.
    /// `env_var` builds its `Result[Option[String], IoError]` from the
    /// runtime's status, presence, value, message and error path.
    fn host_ctx_call(&mut self, sc: &Scope, eff: ir::EffectIdx, op: u32, args: &[Local]) -> R<(E, IrType)> {
        let sp = sc.sp;
        let ed = &self.p.effects[eff.index()];
        let od = &ed.ops[op as usize];
        let (ename, name, res_ty) = (ed.name.clone(), od.name.clone(), od.ret.clone());
        let strt = self.t_prim("String");
        let sv = |me: &mut Self, i: usize| me.var(args[i], strt, sp);
        let simple = |me: &mut Self, rop: RtOp, n: usize, rt: &IrType| -> R<(E, IrType)> {
            if args.len() != n {
                return Err(me.internal(sc.src, sc.span, "native lowering: bad host operation arity"));
            }
            let rargs: Vec<E> = (0..n).map(|i| me.var(args[i], strt, sp)).collect();
            let mt = me.tyx(sc, rt)?;
            Ok((me.rt(rop, mt, rargs, sp), rt.clone()))
        };
        match (ename.as_str(), name.as_str()) {
            ("Args", "args") => simple(self, RtOp::HostArgs, 0, &res_ty),
            ("CapsScope", "scope_env") => simple(self, RtOp::CapsScopeEnv, 2, &res_ty),
            ("CapsScope", "scope_dial") => simple(self, RtOp::CapsScopeDial, 2, &res_ty),
            ("CapsScope", "scope_spawn") => simple(self, RtOp::CapsScopeSpawn, 1, &res_ty),
            ("CapsScope", "scope_enter") => simple(self, RtOp::CapsScopeEnter, 1, &res_ty),
            ("CapsScope", "scope_leave") => simple(self, RtOp::CapsScopeLeave, 1, &res_ty),
            ("CapsScope", "scope_path") => simple(self, RtOp::CapsScopePath, 3, &res_ty),
            ("CapsScope", "scope_view") => simple(self, RtOp::CapsScopeView, 1, &res_ty),
            ("Env", "env_var") if args.len() == 1 => {
                let IrType::Adt(_, rargs) = &res_ty else { return Err(self.internal(sc.src, sc.span, "native lowering: bad `env_var` result type")) };
                let opt_ty = rargs.first().cloned().unwrap_or(IrType::Erased);
                let (st_t, bt) = (self.t_prim("I32"), self.t_prim("Bool"));
                let (st, pr, v, err, path) = (self.fresh_local(), self.fresh_local(), self.fresh_local(), self.fresh_local(), self.fresh_local());
                let tt = self.intern(Ty::Tuple(vec![st_t, bt, strt, strt, strt]));
                let nv = sv(self, 0);
                let call = self.rt(RtOp::HostEnvVar, tt, vec![nv], sp);
                let ot = self.tyx(sc, &opt_ty)?;
                let none = self.ctor_sym(&opt_ty, 0).map_err(|m| self.uns(sc, m))?;
                let some = self.ctor_sym(&opt_ty, 1).map_err(|m| self.uns(sc, m))?;
                let vv = self.var(v, strt, sp);
                let somev = self.mk(ot, M::Construct(some, vec![vv]), sp);
                let nonev = self.mk(ot, M::Construct(none, vec![]), sp);
                let prv = self.var(pr, bt, sp);
                let okv = self.if_(prv, somev, nonev, sp);
                let body = self.io_result(sc, &res_ty, st, okv, err, path, false)?;
                let rt = self.ety(body);
                let pat = Pattern::Tuple(vec![Pattern::Bind(st), Pattern::Bind(pr), Pattern::Bind(v), Pattern::Bind(err), Pattern::Bind(path)]);
                Ok((self.mk(rt, M::Match(call, vec![(pat, body)]), sp), res_ty))
            }
            _ => Err(self.uns(sc, format!("native code has no host `{ename}.{name}`"))),
        }
    }

    /// The host's `std::process` `Process.spawn(spec, timeout_ms)` as a
    /// runtime call (`kt_host_process_spawn`): the `ProcessSpec` fields
    /// (`program`, `args`, `env`, `clear_env`, `cwd`, `stdin`) are projected
    /// here, the runtime reads the `env` pairs, and the reply becomes the
    /// `Result[ProcessOutput, ProcessError]`.
    fn host_process_call(&mut self, sc: &Scope, eff: ir::EffectIdx, op: u32, args: Vec<E>) -> R<(E, IrType)> {
        let sp = sc.sp;
        let od = &self.p.effects[eff.index()].ops[op as usize];
        let (name, res_ty) = (od.name.clone(), od.ret.clone());
        let (pts, _) = self.op_types(eff, &[], op);
        let spec_ty = pts.first().cloned().unwrap_or(IrType::Erased);
        let fields = if matches!(spec_ty, IrType::Adt(..)) { self.ctor_fields(&spec_ty, 0) } else { vec![] };
        let IrType::Adt(_, rtargs) = &res_ty else { return Err(self.uns(sc, format!("native code has no host `Process.{name}`"))) };
        let (Some(out_ty), Some(err_ty)) = (rtargs.first().cloned(), rtargs.get(1).cloned()) else {
            return Err(self.uns(sc, format!("native code has no host `Process.{name}`")));
        };
        if name != "spawn" || args.len() != 2 || fields.len() != 6 {
            return Err(self.uns(sc, format!("native code has no host `Process.{name}`")));
        }
        let (bt, it, strt) = (self.t_prim("Bool"), self.t_prim("Int"), self.t_prim("String"));
        let mut lets = Vec::new();
        let mut ai = args.into_iter();
        let (spec_e, timeout_e) = (ai.next().unwrap(), ai.next().unwrap());
        let (sl, stt) = self.tmp(&mut lets, spec_e);
        let mut fe = Vec::with_capacity(6);
        for (fi, ft) in fields.iter().enumerate() {
            let ftt = self.tyx(sc, ft)?;
            let sv = self.var(sl, stt, sp);
            fe.push(self.mk(ftt, M::Field(sv, fi as u32), sp));
        }
        // `cwd: Option[String]` as (given?, directory).
        let (cl, ctt) = self.tmp(&mut lets, fe[4]);
        let some = self.ctor_sym(&fields[4], 1).map_err(|m| self.uns(sc, m))?;
        let (tv, fv) = (self.lit(Literal::Bool(true), sp), self.lit(Literal::Bool(false), sp));
        let cv = self.var(cl, ctt, sp);
        let has_cwd = self.mk(bt, M::Match(cv, vec![(Pattern::Construct(some.clone(), vec![Pattern::Wild]), tv), (Pattern::Wild, fv)]), sp);
        let d = self.fresh_local();
        let (cv2, dv, empty) = (self.var(cl, ctt, sp), self.var(d, strt, sp), self.str_lit("", sp));
        let dir = self.mk(strt, M::Match(cv2, vec![(Pattern::Construct(some, vec![Pattern::Bind(d)]), dv), (Pattern::Wild, empty)]), sp);
        let rargs = vec![fe[0], fe[1], fe[2], fe[3], has_cwd, dir, fe[5], timeout_e];
        let tt = self.intern(Ty::Tuple(vec![bt, it, strt, strt, strt, strt]));
        let call = self.rt(RtOp::ProcessSpawn, tt, rargs, sp);
        let ls: Vec<Local> = (0..6).map(|_| self.fresh_local()).collect();
        let (rmt, omt, emt) = (self.tyx(sc, &res_ty)?, self.tyx(sc, &out_ty)?, self.tyx(sc, &err_ty)?);
        let okc = self.ctor_sym(&res_ty, 0).map_err(|m| self.uns(sc, m))?;
        let errc = self.ctor_sym(&res_ty, 1).map_err(|m| self.uns(sc, m))?;
        let outc = self.ctor_sym(&out_ty, 0).map_err(|m| self.uns(sc, m))?;
        let pec = self.ctor_sym(&err_ty, 0).map_err(|m| self.uns(sc, m))?;
        let (st, so, se) = (self.var(ls[1], it, sp), self.var(ls[2], strt, sp), self.var(ls[3], strt, sp));
        let outv = self.mk(omt, M::Construct(outc, vec![st, so, se]), sp);
        let okv = self.mk(rmt, M::Construct(okc, vec![outv]), sp);
        let (cd, ms) = (self.var(ls[4], strt, sp), self.var(ls[5], strt, sp));
        let pev = self.mk(emt, M::Construct(pec, vec![cd, ms]), sp);
        let errv = self.mk(rmt, M::Construct(errc, vec![pev]), sp);
        let ran = self.var(ls[0], bt, sp);
        let body = self.if_(ran, okv, errv, sp);
        let pat = Pattern::Tuple(ls.into_iter().map(Pattern::Bind).collect());
        let m = self.mk(rmt, M::Match(call, vec![(pat, body)]), sp);
        Ok((self.wrap_lets(lets, m, sp), res_ty))
    }

    /// `main`'s body under the host's file effects. When the program handles
    /// `ReadFS` / `WriteFS` itself somewhere, a perform may or may not reach
    /// such a handler, so the host's implementation becomes an outermost
    /// (tail-resuming) handler around `main` instead of a direct call.
    fn with_host_fs_handlers(&mut self, sc: &Scope, mut body: E, ret: &IrType) -> R<E> {
        let sp = sc.sp;
        let p = self.p;
        for (ei, ed) in p.effects.iter().enumerate() {
            // `Net` and `Process` get a clause for every operation (v0.6).
            let fs_op = match ed.name.as_str() {
                "ReadFS" => Some("read_file"),
                "WriteFS" => Some("write_file"),
                "Net" | "Process" | "Args" | "Env" | "CapsScope" => None,
                _ => continue,
            };
            if !ed.host || !self.handled_effects.contains(&(ei as u32)) {
                continue;
            }
            let eff = ir::EffectIdx(ei as u32);
            let (esym, ops) = self.effect(eff, &[]).map_err(|m| self.uns(sc, m))?;
            let mut clauses = Vec::new();
            for (oi, o) in ed.ops.iter().enumerate() {
                if fs_op.is_some_and(|f| o.name != f) {
                    continue;
                }
                let (pts, _) = self.op_types(eff, &[], oi as u32);
                let args: Vec<Local> = pts.iter().map(|_| self.fresh_local()).collect();
                if fs_op.is_none() {
                    let (call, _) = if ed.name == "Net" {
                        self.host_net_call(sc, eff, oi as u32, &args)?
                    } else if ed.name != "Process" {
                        self.host_ctx_call(sc, eff, oi as u32, &args)?
                    } else {
                        let mut es = Vec::with_capacity(args.len());
                        for (l, t) in args.iter().zip(&pts) {
                            let mt = self.tyx(sc, t)?;
                            es.push(self.var(*l, mt, sp));
                        }
                        self.host_process_call(sc, eff, oi as u32, es)?
                    };
                    let k = self.fresh_local();
                    let rt = self.tyx(sc, ret)?;
                    let resume = self.mk(rt, M::Resume(k, call, None), sp);
                    clauses.push(Clause { op: ops[oi].clone(), args, k: Some(k), shape: ResumeKind::Tail, body: resume });
                    continue;
                }
                let content = match (args.get(1), pts.get(1)) {
                    (Some(c), Some(ct)) => {
                        let mt = self.tyx(sc, ct)?;
                        let ce = self.var(*c, mt, sp);
                        Some(self.coerce(sc, ce, ct, &IrType::String)?)
                    }
                    _ => None,
                };
                let (call, _) = self.host_fs_call(sc, eff, oi as u32, args[0], content)?;
                let k = self.fresh_local();
                let rt = self.tyx(sc, ret)?;
                let resume = self.mk(rt, M::Resume(k, call, None), sp);
                clauses.push(Clause { op: ops[oi].clone(), args, k: Some(k), shape: ResumeKind::Tail, body: resume });
            }
            let rt = self.tyx(sc, ret)?;
            let rl = self.fresh_local();
            let rv = self.var(rl, rt, sp);
            let prompt = PromptId(self.next_prompt);
            self.next_prompt += 1;
            let label = Label { effect: esym, args: vec![], instance: Instance::Ambient };
            let h = Handler { prompt, fresh: None, label, state: None, body, ret: (rl, rv), clauses, finally: None };
            body = self.mk(rt, M::Handle(h), sp);
        }
        Ok(body)
    }

    /// An operation on a confined directory capability.
    fn dir_perform(&mut self, sc: &Scope, eff: ir::EffectIdx, op: u32, dir: E, args: &[Atom]) -> R<(E, IrType)> {
        let sp = sc.sp;
        let od = &self.p.effects[eff.index()].ops[op as usize];
        let name = od.name.clone();
        let res_ty = od.ret.clone();
        let mut lets = Vec::new();
        let pe = self.atom_as(sc, &args[0], &IrType::String)?;
        let (path, strt) = self.tmp(&mut lets, pe);
        let (rop, okty) = match name.as_str() {
            "read_at" => (RtOp::DirReadText, Some(IrType::String)),
            "read_bytes_at" => (RtOp::DirReadBytes, Some(IrType::Bytes)),
            "read_range_at" => (RtOp::DirReadRange, Some(IrType::Bytes)),
            "list_at" => (RtOp::DirList, Some(IrType::Array(Box::new(IrType::String)))),
            "write_at" => (RtOp::DirWriteText, None),
            _ => return Err(self.uns(sc, format!("native code does not support the directory operation `{name}`"))),
        };
        let mut rargs = vec![dir, self.var(path, strt, sp)];
        match rop {
            RtOp::DirWriteText => rargs.push(self.atom_as(sc, &args[1], &IrType::String)?),
            RtOp::DirReadRange => {
                rargs.push(self.atom_as(sc, &args[1], &IrType::Int)?);
                rargs.push(self.atom_as(sc, &args[2], &IrType::Int)?);
            }
            _ => {}
        }
        let st_t = self.t_prim("I32");
        let st = self.fresh_local();
        let err = self.fresh_local();
        let (mt, pats, ok) = match &okty {
            Some(t) => {
                let vt = self.tyx(sc, t)?;
                let v = self.fresh_local();
                let tt = self.intern(Ty::Tuple(vec![st_t, vt, strt]));
                let okv = self.var(v, vt, sp);
                (tt, vec![Pattern::Bind(st), Pattern::Bind(v), Pattern::Bind(err)], okv)
            }
            None => {
                let tt = self.intern(Ty::Tuple(vec![st_t, strt]));
                let u = self.lit(Literal::Unit, sp);
                (tt, vec![Pattern::Bind(st), Pattern::Bind(err)], u)
            }
        };
        let call = self.rt(rop, mt, rargs, sp);
        let body = self.io_result(sc, &res_ty, st, ok, err, path, false)?;
        let rt = self.ety(body);
        let m = self.mk(rt, M::Match(call, vec![(Pattern::Tuple(pats), body)]), sp);
        Ok((self.wrap_lets(lets, m, sp), res_ty))
    }

    fn handle(&mut self, sc: &mut Scope, h: &ir::Handler, vty: &IrType) -> R<(E, IrType)> {
        let p = self.p;
        let sp = sc.sp;
        let (esym, ops) = if h.scoped {
            if self.is_dir_effect(h.effect) {
                return Err(self.uns(sc, "native code does not support user handlers for directory capabilities"));
            }
            let Some(&s) = self.site_of.get(&(h.body.func.0, 0)) else { return Err(self.internal(sc.src, sc.span, "native lowering: unknown scoped handler site")) };
            self.site_effect(sc, s)?
        } else {
            self.effect(h.effect, &h.effect_args).map_err(|m| self.uns(sc, m))?
        };
        let label = Label { effect: esym, args: vec![], instance: Instance::Ambient };
        let prompt = PromptId(self.next_prompt);
        self.next_prompt += 1;
        // State.
        let (state, st_ty) = match &h.state {
            Some((t, a)) => {
                let (ae, at) = self.atom(sc, a)?;
                let mut st = merge(t, &at);
                for c in h.clauses.iter().map(|c| &c.handler).chain(h.ret.iter()).chain(h.finally.iter()) {
                    if let Some(x) = self.sigs[c.func.index()].params.last() {
                        st = merge(&st, x);
                    }
                }
                let sl = self.fresh_local();
                let init = self.coerce(sc, ae, &at, &st)?;
                (Some((sl, init)), Some(st))
            }
            None => (None, None),
        };
        let st_alias = |sl: &Option<(Local, E)>, st: &Option<IrType>| match (sl, st) {
            (Some((l, _)), Some(t)) => Some(PBind::Alias(*l, t.clone())),
            _ => None,
        };
        // Body.
        let body_ret = merge(&h.body_ty, &self.sigs[h.body.func.index()].ret);
        let mut bp = Vec::new();
        if h.scoped {
            bp.push(PBind::Unit(IrType::Cap(h.effect)));
        }
        let body = self.inline(sc, &h.body, bp, Exit::Value(body_ret.clone()))?;
        // Return.
        let rl = self.fresh_local();
        let ret_e = match &h.ret {
            Some(r) => {
                let mut ps = vec![PBind::Alias(rl, body_ret.clone())];
                ps.extend(st_alias(&state, &st_ty));
                self.inline(sc, r, ps, Exit::Value(vty.clone()))?
            }
            None => {
                let bt = self.tyx(sc, &body_ret)?;
                let v = self.var(rl, bt, sp);
                self.coerce(sc, v, &body_ret, vty)?
            }
        };
        // Clauses.
        let mut clauses = Vec::new();
        for c in &h.clauses {
            let shape = self.clause_shape(h, c)?;
            let n = p.effects[h.effect.index()].ops[c.op as usize].params.len();
            let (pts, opr) = self.op_types(h.effect, &h.effect_args, c.op);
            let args: Vec<Local> = (0..n).map(|_| self.fresh_local()).collect();
            let mut ps: Vec<PBind> = args.iter().zip(&pts).map(|(l, t)| PBind::Alias(*l, t.clone())).collect();
            let k = if shape == ResumeKind::Never {
                ps.push(PBind::Skip);
                None
            } else {
                let kl = self.fresh_local();
                ps.push(PBind::Cont(ContInfo { k: kl, val: opr.clone(), state: st_ty.clone(), result: vty.clone() }));
                Some(kl)
            };
            match (&state, &st_ty) {
                (Some((l, _)), Some(t)) if shape == ResumeKind::Once => ps.push(PBind::Copy(*l, t.clone())),
                _ => ps.extend(st_alias(&state, &st_ty)),
            }
            let body = self.inline(sc, &c.handler, ps, Exit::Value(vty.clone()))?;
            clauses.push(Clause { op: ops[c.op as usize].clone(), args, k, shape, body });
        }
        // Finally.
        let fin = match &h.finally {
            Some(fc) => {
                let ps: Vec<PBind> = st_alias(&state, &st_ty).into_iter().collect();
                Some(self.inline(sc, fc, ps, Exit::Value(IrType::Unit))?)
            }
            None => None,
        };
        let t = self.tyx(sc, vty)?;
        let hh = Handler { prompt, fresh: None, label, state, body, ret: (rl, ret_e), clauses, finally: fin };
        Ok((self.mk(t, M::Handle(hh), sp), vty.clone()))
    }

    /// Re-derive a clause's continuation shape (independently of the front
    /// end's hint) and reject what native code cannot run.
    fn clause_shape(&self, h: &ir::Handler, c: &ir::OpClause) -> R<ResumeKind> {
        let p = self.p;
        let f = &p.functions[c.handler.func.index()];
        let op = &p.effects[h.effect.index()].ops[c.op as usize];
        let err = |why: &str| self.unsupported(f.source, f.span, format!("native handler clause `{}` {}; run it with the evaluator (`ker run --eval`)", op.name, why));
        let Some((k, _)) = f.params.get(op.params.len()) else { return Ok(ResumeKind::Never) };
        let aborts = |e: ir::EffectIdx, o: u32| p.effects[e.index()].ops.get(o as usize).is_some_and(|x| x.abort);
        let (max, escapes, tail) = k_usage(p, &f.body, *k, &aborts);
        // v0.3: a continuation that escapes or may resume more than once is
        // captured (`Many` for a `multi` operation; a one-shot one traps at
        // run time on a second resume).
        let shape = if max == 0 && !escapes {
            ResumeKind::Never
        } else if tail && !escapes && max == 1 {
            ResumeKind::Tail
        } else if op.multi && (escapes || max > 1) {
            ResumeKind::Many
        } else {
            ResumeKind::Once
        };
        if c.resume == ir::ResumeKind::Never && shape != ResumeKind::Never {
            return Err(err("resumes although it is marked as never resuming"));
        }
        Ok(shape)
    }

    /// Where scoped handles flow: each handler site's handle parameter,
    /// through copies, closure captures and direct calls.
    fn cap_flow(&mut self) {
        let p = self.p;
        let mut map: HashMap<(u32, u32), usize> = HashMap::new();
        for f in &p.functions {
            if !self.reach[f.id.index()] {
                continue;
            }
            let mut found = Vec::new();
            each_handler(&f.body, &mut |h| {
                if h.scoped {
                    found.push((h.effect, h.effect_args.clone(), h.body.func));
                }
            });
            for (e, a, bf) in found {
                let s = self.sites.len();
                self.sites.push((e, a));
                self.site_of.insert((bf.0, 0), s);
                if let Some((l, _)) = p.functions[bf.index()].params.first() {
                    map.insert((bf.0, l.0), s);
                }
            }
        }
        if self.sites.is_empty() {
            return;
        }
        fn put(map: &mut HashMap<(u32, u32), usize>, k: (u32, u32), s: usize, changed: &mut bool) {
            match map.get(&k) {
                Some(&x) if x == s || x == usize::MAX => {}
                Some(_) => {
                    map.insert(k, usize::MAX);
                    *changed = true;
                }
                None => {
                    map.insert(k, s);
                    *changed = true;
                }
            }
        }
        loop {
            let mut changed = false;
            for f in &p.functions {
                let fi = f.id.0;
                if !self.reach[f.id.index()] {
                    continue;
                }
                let mut clo: HashMap<LocalId, FnId> = HashMap::new();
                let mut work: Vec<&IrExpr> = vec![&f.body];
                while let Some(mut cur) = work.pop() {
                    loop {
                        match cur {
                            IrExpr::Let { var, rhs, body, .. } => {
                                let mut r = rhs;
                                while let IrRhs::Mask { body, .. } | IrRhs::Dup { body, .. } = r {
                                    r = body;
                                }
                                let get = |map: &HashMap<(u32, u32), usize>, a: &Atom| atom_key(a).and_then(|l| map.get(&(fi, l.0)).copied());
                                match r {
                                    IrRhs::Atom(a) => {
                                        if let Some(s) = get(&map, a) {
                                            put(&mut map, (fi, var.0), s, &mut changed);
                                        }
                                    }
                                    IrRhs::MakeClosure { func, captures } => {
                                        clo.insert(*var, *func);
                                        let g = &p.functions[func.index()];
                                        for (a, (l, _)) in captures.iter().zip(&g.captures) {
                                            if let Some(s) = get(&map, a) {
                                                put(&mut map, (func.0, l.0), s, &mut changed);
                                            }
                                        }
                                    }
                                    IrRhs::CallDirect { func, args } => {
                                        let g = &p.functions[func.index()];
                                        for (a, (l, _)) in args.iter().zip(g.captures.iter().chain(&g.params)) {
                                            if let Some(s) = get(&map, a) {
                                                put(&mut map, (func.0, l.0), s, &mut changed);
                                            }
                                        }
                                    }
                                    IrRhs::CallIndirect { callee, args } => {
                                        if let Some(g) = atom_key(callee).and_then(|c| clo.get(&c).copied()) {
                                            let gf = &p.functions[g.index()];
                                            for (a, (l, _)) in args.iter().zip(&gf.params) {
                                                if let Some(s) = get(&map, a) {
                                                    put(&mut map, (g.0, l.0), s, &mut changed);
                                                }
                                            }
                                        }
                                    }
                                    IrRhs::Handle(h) => {
                                        for c in std::iter::once(&h.body).chain(h.ret.iter()).chain(h.clauses.iter().map(|c| &c.handler)).chain(h.finally.iter()) {
                                            let g = &p.functions[c.func.index()];
                                            for (a, (l, _)) in c.captures.iter().zip(&g.captures) {
                                                if let Some(s) = get(&map, a) {
                                                    put(&mut map, (c.func.0, l.0), s, &mut changed);
                                                }
                                            }
                                        }
                                    }
                                    IrRhs::Expr(inner) | IrRhs::Loop { body: inner, .. } => work.push(inner),
                                    _ => {}
                                }
                                cur = body;
                            }
                            IrExpr::Switch { arms, default, .. } => {
                                for a in arms {
                                    work.push(&a.body);
                                }
                                if let Some(d) = default {
                                    work.push(d);
                                }
                                break;
                            }
                            _ => break,
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
        // A recursive function could install the same site twice while an
        // outer handle is still reachable: refuse when its handle escapes.
        for (s, (_, _)) in self.sites.clone().iter().enumerate() {
            let Some((bf, _)) = self.site_of.iter().find(|(_, &v)| v == s).map(|(k, _)| *k) else { continue };
            let owner = p.functions.iter().position(|f| {
                let mut hit = false;
                each_handler(&f.body, &mut |h| hit |= h.scoped && h.body.func.0 == bf);
                hit
            });
            if let Some(o) = owner {
                let escapes = map.iter().any(|(k, &v)| v == s && k.0 != bf);
                if self.recursive[o] && escapes {
                    for v in map.values_mut() {
                        if *v == s {
                            *v = usize::MAX;
                        }
                    }
                }
            }
        }
        self.cap_site = map;
    }
}

fn lir_kind(k: ir::ScalarKind) -> Option<lir::ScalarKind> {
    Some(match k {
        ir::ScalarKind::I8 => lir::ScalarKind::I8,
        ir::ScalarKind::I16 => lir::ScalarKind::I16,
        ir::ScalarKind::I32 => lir::ScalarKind::I32,
        ir::ScalarKind::U8 => lir::ScalarKind::U8,
        ir::ScalarKind::U16 => lir::ScalarKind::U16,
        ir::ScalarKind::U32 => lir::ScalarKind::U32,
        ir::ScalarKind::U64 => lir::ScalarKind::U64,
        ir::ScalarKind::F32 => lir::ScalarKind::F32,
        ir::ScalarKind::I64 | ir::ScalarKind::F64 => return None,
    })
}

fn kind_ty(k: ir::ScalarKind) -> IrType {
    match k {
        ir::ScalarKind::I8 => IrType::I8,
        ir::ScalarKind::I16 => IrType::I16,
        ir::ScalarKind::I32 => IrType::I32,
        ir::ScalarKind::I64 => IrType::Int,
        ir::ScalarKind::U8 => IrType::U8,
        ir::ScalarKind::U16 => IrType::U16,
        ir::ScalarKind::U32 => IrType::U32,
        ir::ScalarKind::U64 => IrType::U64,
        ir::ScalarKind::F32 => IrType::F32,
        ir::ScalarKind::F64 => IrType::Float,
    }
}

fn cmp_prim(op: ir::CmpOp, suffix: &str) -> String {
    let n = match op {
        ir::CmpOp::Eq => "eq",
        ir::CmpOp::Ne => "ne",
        ir::CmpOp::Lt => "lt",
        ir::CmpOp::Le => "le",
        ir::CmpOp::Gt => "gt",
        ir::CmpOp::Ge => "ge",
    };
    format!("{n}_{suffix}")
}

fn lir_cmp(op: ir::CmpOp) -> lir::CmpOp {
    match op {
        ir::CmpOp::Eq => lir::CmpOp::Eq,
        ir::CmpOp::Ne => lir::CmpOp::Ne,
        ir::CmpOp::Lt => lir::CmpOp::Lt,
        ir::CmpOp::Le => lir::CmpOp::Le,
        ir::CmpOp::Gt => lir::CmpOp::Gt,
        ir::CmpOp::Ge => lir::CmpOp::Ge,
    }
}

impl<'p> Lx<'p> {
    fn std_ty(&self, sc: &Scope, name: &str, args: Vec<IrType>) -> R<IrType> {
        match self.p.std_type(name) {
            Some(i) => Ok(IrType::Adt(i, args)),
            None => Err(self.internal(sc.src, sc.span, format!("native lowering: std `{name}` is missing"))),
        }
    }

    /// `match rt(..) { (ok, v) => if ok { Some(v) } else { None } }`.
    fn option_of(&mut self, sc: &Scope, call_op: RtOp, args: Vec<E>, vt: &IrType) -> R<(E, IrType)> {
        let sp = sc.sp;
        let ot = self.std_ty(sc, "Option", vec![vt.clone()])?;
        let omt = self.tyx(sc, &ot)?;
        let vmt = self.tyx(sc, vt)?;
        let bt = self.t_prim("Bool");
        let tt = self.intern(Ty::Tuple(vec![bt, vmt]));
        let call = self.rt(call_op, tt, args, sp);
        let (b, v) = (self.fresh_local(), self.fresh_local());
        let none = self.ctor_sym(&ot, 0).map_err(|m| self.uns(sc, m))?;
        let some = self.ctor_sym(&ot, 1).map_err(|m| self.uns(sc, m))?;
        let vv = self.var(v, vmt, sp);
        let s = self.mk(omt, M::Construct(some, vec![vv]), sp);
        let n = self.mk(omt, M::Construct(none, vec![]), sp);
        let bv = self.var(b, bt, sp);
        let body = self.if_(bv, s, n, sp);
        Ok((self.mk(omt, M::Match(call, vec![(Pattern::Tuple(vec![Pattern::Bind(b), Pattern::Bind(v)]), body)]), sp), ot))
    }

    fn arr_ops(&mut self, sc: &Scope, at: &IrType) -> R<(IrType, ArrKind)> {
        match at {
            IrType::Array(e) => {
                let k = self.arr_kind(e);
                Ok(((**e).clone(), k))
            }
            _ => Err(self.uns(sc, format!("native code cannot use a value of type `{}` as an array", self.type_name(at)))),
        }
    }

    fn builtin(&mut self, sc: &mut Scope, op: ir::BuiltinOp, args: &[Atom], arg_types: &[IrType], vty: &IrType) -> R<(E, IrType)> {
        use ir::BuiltinOp as B;
        let sp = sc.sp;
        let mut vals: Vec<(E, IrType)> = Vec::new();
        for (i, a) in args.iter().enumerate() {
            let (e, t) = self.atom(sc, a)?;
            let t = match arg_types.get(i) {
                Some(d) => merge(&t, d),
                None => t,
            };
            vals.push((e, t));
        }
        let it = self.t_prim("Int");
        let ft = self.t_prim("Float");
        let bt = self.t_prim("Bool");
        let strt = self.t_prim("String");
        macro_rules! a {
            ($i:expr, $t:expr) => {{
                let (e, t) = vals[$i].clone();
                self.coerce(sc, e, &t, &$t)?
            }};
        }
        let r = match op {
            B::Tensor(_) | B::FloatSameBits | B::AdGrad | B::AdValueAndGrad | B::AdJvp | B::AdVjp | B::AdStopGradient => {
                return self.tensor_builtin(sc, op, vals, vty);
            }
            B::DeviceOpen
            | B::DeviceClose
            | B::DeviceTakeHandle
            | B::DeviceTakeErr
            | B::DeviceTakeTensor
            | B::DeviceTakeOutputs
            | B::DeviceUpload
            | B::DeviceDownload
            | B::DeviceSync
            | B::DeviceInfo
            | B::DeviceKernel
            | B::DeviceCompile
            | B::DeviceRun
            | B::DeviceTakeDev => return self.device_builtin(sc, op, args, vals, vty),
            B::FfiCall(_) | B::FfiOutAlloc | B::FfiIsNull | B::FfiClose => return self.ffi_builtin(sc, op, vals, vty),
            B::IntAdd | B::IntSub | B::IntMul => {
                let n = match op {
                    B::IntAdd => "add_i64",
                    B::IntSub => "sub_i64",
                    _ => "mul_i64",
                };
                let (x, y) = (a!(0, IrType::Int), a!(1, IrType::Int));
                (self.prim(n, it, vec![x, y], sp), IrType::Int)
            }
            B::IntNeg => {
                let x = a!(0, IrType::Int);
                (self.rt(RtOp::I64Neg, it, vec![x], sp), IrType::Int)
            }
            B::IntQuot | B::IntRem | B::WrappingAdd | B::WrappingSub | B::WrappingMul | B::BitXor | B::BitAnd | B::BitShr | B::BitShl | B::FloorMod => {
                let o = match op {
                    B::IntQuot => RtOp::I64Quot,
                    B::IntRem => RtOp::I64Rem,
                    B::WrappingAdd => RtOp::I64WrappingAdd,
                    B::WrappingSub => RtOp::I64WrappingSub,
                    B::WrappingMul => RtOp::I64WrappingMul,
                    B::BitXor => RtOp::I64Xor,
                    B::BitAnd => RtOp::I64And,
                    B::BitShr => RtOp::I64Shr,
                    B::BitShl => RtOp::I64Shl,
                    _ => RtOp::I64FloorMod,
                };
                let (x, y) = (a!(0, IrType::Int), a!(1, IrType::Int));
                (self.rt(o, it, vec![x, y], sp), IrType::Int)
            }
            B::FloatAdd | B::FloatSub | B::FloatMul | B::FloatDiv => {
                let n = match op {
                    B::FloatAdd => "add_f64",
                    B::FloatSub => "sub_f64",
                    B::FloatMul => "mul_f64",
                    _ => "div_f64",
                };
                let (x, y) = (a!(0, IrType::Float), a!(1, IrType::Float));
                (self.prim(n, ft, vec![x, y], sp), IrType::Float)
            }
            B::FloatNeg => {
                let x = a!(0, IrType::Float);
                (self.prim("neg_f64", ft, vec![x], sp), IrType::Float)
            }
            B::Sqrt | B::Exp | B::Log => {
                let o = match op {
                    B::Sqrt => RtOp::F64Sqrt,
                    B::Exp => RtOp::F64Exp,
                    _ => RtOp::F64Log,
                };
                let x = a!(0, IrType::Float);
                (self.rt(o, ft, vec![x], sp), IrType::Float)
            }
            B::ToFloat => {
                let x = a!(0, IrType::Int);
                (self.rt(RtOp::I64ToF64, ft, vec![x], sp), IrType::Float)
            }
            B::ToInt => {
                let x = a!(0, IrType::Float);
                (self.rt(RtOp::F64ToI64, it, vec![x], sp), IrType::Int)
            }
            B::Approx => {
                let (x, y, z) = (a!(0, IrType::Float), a!(1, IrType::Float), a!(2, IrType::Float));
                (self.rt(RtOp::F64Approx, bt, vec![x, y, z], sp), IrType::Bool)
            }
            B::Compare(c) => {
                let t = vals[0].1.clone();
                let (x, y) = (a!(0, t), a!(1, t));
                (self.compare(sc, c, x, y, &t)?, IrType::Bool)
            }
            B::TotalCmp => {
                let t = vals[0].1.clone();
                let (x, y) = (a!(0, t), a!(1, t));
                let mut lets = Vec::new();
                let (xl, _) = self.tmp(&mut lets, x);
                let (yl, _) = self.tmp(&mut lets, y);
                let c = self.cmp_locals(sc, xl, yl, &t, false)?;
                let ot = self.std_ty(sc, "Ordering", vec![])?;
                let omt = self.tyx(sc, &ot)?;
                let mut arms = Vec::new();
                for (lit, tag) in [(-1i64, 0u32), (0, 1)] {
                    let cs = self.ctor_sym(&ot, tag).map_err(|m| self.uns(sc, m))?;
                    arms.push((Pattern::Lit(Literal::I64(lit)), self.mk(omt, M::Construct(cs, vec![]), sp)));
                }
                let gs = self.ctor_sym(&ot, 2).map_err(|m| self.uns(sc, m))?;
                arms.push((Pattern::Wild, self.mk(omt, M::Construct(gs, vec![]), sp)));
                let m = self.mk(omt, M::Match(c, arms), sp);
                (self.wrap_lets(lets, m, sp), ot)
            }
            B::Show => {
                let t = vals[0].1.clone();
                let x = a!(0, t);
                (self.show(sc, x, &t)?, IrType::String)
            }
            B::StrConcat => {
                let (x, y) = (a!(0, IrType::String), a!(1, IrType::String));
                (self.concat(x, y, sp), IrType::String)
            }
            B::StrSlice => {
                let (x, y, z) = (a!(0, IrType::String), a!(1, IrType::Int), a!(2, IrType::Int));
                (self.rt(RtOp::StrSlice, strt, vec![x, y, z], sp), IrType::String)
            }
            // v1.2: `len(b)` on `Bytes`.
            B::StrByteLen if vals[0].1 == IrType::Bytes => {
                let x = a!(0, IrType::Bytes);
                (self.rt(RtOp::BytesLen, it, vec![x], sp), IrType::Int)
            }
            B::StrByteLen | B::StrCharLen => {
                let x = a!(0, IrType::String);
                let o = if op == B::StrByteLen { RtOp::StrByteLen } else { RtOp::StrCharLen };
                (self.rt(o, it, vec![x], sp), IrType::Int)
            }
            B::BytesFromArray => {
                let at = IrType::Array(Box::new(IrType::Int));
                let x = a!(0, at);
                let bty = self.tyx(sc, &IrType::Bytes)?;
                (self.rt(RtOp::BytesFromArray, bty, vec![x], sp), IrType::Bytes)
            }
            B::BytesGet => {
                let (x, idx) = (a!(0, IrType::Bytes), a!(1, IrType::Int));
                (self.rt(RtOp::BytesGet, it, vec![x, idx], sp), IrType::Int)
            }
            B::BytesSlice => {
                let (x, start, len) = (a!(0, IrType::Bytes), a!(1, IrType::Int), a!(2, IrType::Int));
                let bty = self.tyx(sc, &IrType::Bytes)?;
                (self.rt(RtOp::BytesSlice, bty, vec![x, start, len], sp), IrType::Bytes)
            }
            B::BytesToArray => {
                let x = a!(0, IrType::Bytes);
                let at = IrType::Array(Box::new(IrType::Int));
                let mt = self.tyx(sc, &at)?;
                (self.rt(RtOp::BytesToArray, mt, vec![x], sp), at)
            }
            B::BytesFromStr => {
                let x = a!(0, IrType::String);
                let bty = self.tyx(sc, &IrType::Bytes)?;
                (self.rt(RtOp::BytesFromStr, bty, vec![x], sp), IrType::Bytes)
            }
            B::BytesIsUtf8 => {
                let x = a!(0, IrType::Bytes);
                (self.rt(RtOp::BytesIsUtf8, bt, vec![x], sp), IrType::Bool)
            }
            B::BytesToStr => {
                let x = a!(0, IrType::Bytes);
                (self.rt(RtOp::BytesToStr, strt, vec![x], sp), IrType::String)
            }
            B::StrChars => {
                let x = a!(0, IrType::String);
                let t = IrType::Array(Box::new(IrType::String));
                let mt = self.tyx(sc, &t)?;
                (self.rt(RtOp::StrChars, mt, vec![x], sp), t)
            }
            B::StrStartsWith | B::StrEndsWith | B::StrContains => {
                let o = match op {
                    B::StrStartsWith => RtOp::StrStartsWith,
                    B::StrEndsWith => RtOp::StrEndsWith,
                    _ => RtOp::StrContains,
                };
                let (x, y) = (a!(0, IrType::String), a!(1, IrType::String));
                (self.rt(o, bt, vec![x, y], sp), IrType::Bool)
            }
            B::StrTrim => {
                let x = a!(0, IrType::String);
                (self.rt(RtOp::StrTrim, strt, vec![x], sp), IrType::String)
            }
            B::StrFromCodepoint => {
                let x = a!(0, IrType::Int);
                (self.rt(RtOp::StrFromCodepoint, strt, vec![x], sp), IrType::String)
            }
            B::StrSplit => {
                let (x, y) = (a!(0, IrType::String), a!(1, IrType::String));
                let t = IrType::Array(Box::new(IrType::String));
                let mt = self.tyx(sc, &t)?;
                (self.rt(RtOp::StrSplit, mt, vec![x, y], sp), t)
            }
            B::StrJoin => {
                let t = IrType::Array(Box::new(IrType::String));
                let (x, y) = (a!(0, t), a!(1, IrType::String));
                (self.rt(RtOp::StrJoin, strt, vec![x, y], sp), IrType::String)
            }
            B::Panic => {
                let x = a!(0, IrType::String);
                let ut = self.t_prim("Unit");
                (self.rt(RtOp::Panic, ut, vec![x], sp), IrType::Unit)
            }
            B::TaskScope => (self.rt(RtOp::TaskScope, it, vec![], sp), IrType::Int),
            B::SharedNew => {
                let (e, t) = vals[0].clone();
                let x = self.boxv(sc, e, &t)?;
                let bt = self.tyx(sc, &IrType::Bytes)?;
                (self.rt(RtOp::SharedNew, bt, vec![x], sp), IrType::Bytes)
            }
            B::SharedRead | B::SharedSwap => {
                let h = a!(0, IrType::Bytes);
                let mut args = vec![h];
                if op == B::SharedSwap {
                    let (e, t) = vals[1].clone();
                    args.push(self.boxv(sc, e, &t)?);
                }
                let vt = self.t_value();
                let o = if op == B::SharedRead { RtOp::SharedRead } else { RtOp::SharedSwap };
                let r = self.rt(o, vt, args, sp);
                (self.unbox(sc, r, vty)?, vty.clone())
            }
            B::IsolateRun => {
                // `f` as a value: the runtime calls it in a fresh context
                // through the zero-argument closure trampoline.
                let (f, ft) = vals[0].clone();
                let IrType::Adt(_, targs) = vty else { return Err(self.uns(sc, "isolate::run: unexpected result type")) };
                let elt = targs.first().cloned().unwrap_or(IrType::Unit);
                let f = self.erase_pod_closure(sc, f, &ft)?;
                let fv = self.boxv(sc, f, &ft)?;
                let vt = self.t_value();
                let bt2 = self.t_prim("Bool");
                let tt = self.intern(Ty::Tuple(vec![bt2, vt, strt, strt]));
                let call = self.rt(RtOp::IsolateRun, tt, vec![fv], sp);
                let rmt = self.tyx(sc, vty)?;
                let ok = self.ctor_sym(vty, 0).map_err(|m| self.uns(sc, m))?;
                let err = self.ctor_sym(vty, 1).map_err(|m| self.uns(sc, m))?;
                let (b, v, c, m) = (self.fresh_local(), self.fresh_local(), self.fresh_local(), self.fresh_local());
                let vv = self.var(v, vt, sp);
                let x = self.unbox(sc, vv, &elt)?;
                let okv = self.mk(rmt, M::Construct(ok, vec![x]), sp);
                let pt = self.intern(Ty::Tuple(vec![strt, strt]));
                let (cv, mv2) = (self.var(c, strt, sp), self.var(m, strt, sp));
                let pair = self.prim("tuple", pt, vec![cv, mv2], sp);
                let errv = self.mk(rmt, M::Construct(err, vec![pair]), sp);
                let bv = self.var(b, bt2, sp);
                let body = self.if_(bv, okv, errv, sp);
                let pat = Pattern::Tuple(vec![Pattern::Bind(b), Pattern::Bind(v), Pattern::Bind(c), Pattern::Bind(m)]);
                (self.mk(rmt, M::Match(call, vec![(pat, body)]), sp), vty.clone())
            }
            B::ParseInt => {
                let x = a!(0, IrType::String);
                self.option_of(sc, RtOp::ParseInt, vec![x], &IrType::Int)?
            }
            B::ParseFloat => {
                let x = a!(0, IrType::String);
                self.option_of(sc, RtOp::ParseFloat, vec![x], &IrType::Float)?
            }
            B::ArrayLen => {
                let at = vals[0].1.clone();
                let (_, k) = self.arr_ops(sc, &at)?;
                let x = a!(0, at);
                let o = match k {
                    ArrKind::F64 => RtOp::ArrayLenF64,
                    ArrKind::I64 => RtOp::ArrayLenI64,
                    ArrKind::Val => RtOp::ArrayLenVal,
                };
                (self.rt(o, it, vec![x], sp), IrType::Int)
            }
            B::ArrayGet => {
                let at = vals[0].1.clone();
                let (el, k) = self.arr_ops(sc, &at)?;
                let (x, i) = (a!(0, at), a!(1, IrType::Int));
                let (o, rt, slot) = match k {
                    ArrKind::F64 => (RtOp::ArrayGetF64, ft, el.clone()),
                    ArrKind::I64 => (RtOp::ArrayGetI64, it, el.clone()),
                    ArrKind::Val => (RtOp::ArrayGetVal, self.t_value(), IrType::Erased),
                };
                let g = self.rt(o, rt, vec![x, i], sp);
                (self.coerce(sc, g, &slot, &el)?, el)
            }
            B::ArraySet | B::ArrayPush => {
                let at = merge(&vals[0].1, vty);
                let (el, k) = self.arr_ops(sc, &at)?;
                let mt = self.tyx(sc, &at)?;
                let slot = if k == ArrKind::Val { IrType::Erased } else { el.clone() };
                let x = a!(0, at);
                if op == B::ArraySet {
                    let i = a!(1, IrType::Int);
                    let v = a!(2, el);
                    let v = self.coerce(sc, v, &el, &slot)?;
                    let o = match k {
                        ArrKind::F64 => RtOp::ArraySetF64,
                        ArrKind::I64 => RtOp::ArraySetI64,
                        ArrKind::Val => RtOp::ArraySetVal,
                    };
                    (self.rt(o, mt, vec![x, i, v], sp), at)
                } else {
                    let v = a!(1, el);
                    let v = self.coerce(sc, v, &el, &slot)?;
                    let o = match k {
                        ArrKind::F64 => RtOp::ArrayPushF64,
                        ArrKind::I64 => RtOp::ArrayPushI64,
                        ArrKind::Val => RtOp::ArrayPushVal,
                    };
                    (self.rt(o, mt, vec![x, v], sp), at)
                }
            }
            B::ArrayConcat => {
                let at = merge(&merge(&vals[0].1, &vals[1].1), vty);
                let (_, k) = self.arr_ops(sc, &at)?;
                let mt = self.tyx(sc, &at)?;
                let (x, y) = (a!(0, at), a!(1, at));
                let o = match k {
                    ArrKind::F64 => RtOp::ArrayConcatF64,
                    ArrKind::I64 => RtOp::ArrayConcatI64,
                    ArrKind::Val => RtOp::ArrayConcatVal,
                };
                (self.rt(o, mt, vec![x, y], sp), at)
            }
            B::Range => {
                let (x, y) = (a!(0, IrType::Int), a!(1, IrType::Int));
                let t = IrType::Array(Box::new(IrType::Int));
                let mt = self.tyx(sc, &t)?;
                (self.rt(RtOp::ArrayRange, mt, vec![x, y], sp), t)
            }
            B::Sum => {
                let at = vals[0].1.clone();
                let (el, k) = self.arr_ops(sc, &at)?;
                let x = a!(0, at);
                match k {
                    ArrKind::F64 => (self.rt(RtOp::ArraySumF64, ft, vec![x], sp), el),
                    ArrKind::I64 => (self.rt(RtOp::ArraySumI64, it, vec![x], sp), el),
                    ArrKind::Val => return Err(self.uns(sc, format!("native code cannot sum an array of `{}`", self.type_name(&el)))),
                }
            }
            B::Dot => {
                let t = IrType::Array(Box::new(IrType::Float));
                let (x, y) = (a!(0, t), a!(1, t));
                (self.rt(RtOp::ArrayDotF64, ft, vec![x, y], sp), IrType::Float)
            }
            B::Scale => {
                let t = IrType::Array(Box::new(IrType::Float));
                let mt = self.tyx(sc, &t)?;
                let (k, x) = (a!(0, IrType::Float), a!(1, t));
                (self.rt(RtOp::ArrayScaleF64, mt, vec![x, k], sp), t)
            }
            B::Num(nop, k) => return self.num(sc, nop, k, vals),
            B::FormatSpec => {
                let t = vals[0].1.clone();
                let spec = a!(1, IrType::String);
                let x = a!(0, t);
                let e = match &t {
                    IrType::Int => self.rt(RtOp::FormatSpecI64, strt, vec![x, spec], sp),
                    IrType::U64 => self.rt(RtOp::FormatSpecU64, strt, vec![x, spec], sp),
                    IrType::Float => self.rt(RtOp::FormatSpecF64, strt, vec![x, spec], sp),
                    IrType::F32 => {
                        let f = self.rt(RtOp::Num(lir::NumOp::ToF64, lir::ScalarKind::F32), ft, vec![x], sp);
                        self.rt(RtOp::FormatSpecF64, strt, vec![f, spec], sp)
                    }
                    IrType::Bool => self.rt(RtOp::FormatSpecBool, strt, vec![x, spec], sp),
                    IrType::String => self.rt(RtOp::FormatSpecStr, strt, vec![x, spec], sp),
                    IrType::I8 | IrType::I16 | IrType::I32 | IrType::U8 | IrType::U16 | IrType::U32 => {
                        let Class::Sized(k) = self.class(&t) else { unreachable!() };
                        let i = self.rt(RtOp::Num(lir::NumOp::ToI64, k), it, vec![x], sp);
                        self.rt(RtOp::FormatSpecI64, strt, vec![i, spec], sp)
                    }
                    _ => {
                        let s = self.show(sc, x, &t)?;
                        self.rt(RtOp::FormatSpecStr, strt, vec![s, spec], sp)
                    }
                };
                (e, IrType::String)
            }
            B::DebugTrace => {
                let t = vals[1].1.clone();
                let label = a!(0, IrType::String);
                let x = a!(1, t);
                let mut lets = Vec::new();
                let (xl, xt) = self.tmp(&mut lets, x);
                let xv = self.var(xl, xt, sp);
                let s = self.show(sc, xv, &t)?;
                let ut = self.t_unit();
                let tr = self.rt(RtOp::HostDebugTrace, ut, vec![label, s], sp);
                self.tmp(&mut lets, tr);
                let r = self.var(xl, xt, sp);
                (self.wrap_lets(lets, r, sp), t)
            }
            B::OpenReadDir | B::OpenWriteDir => {
                return Err(self.uns(sc, "native code needs a directory open result to be matched directly (a capability cannot be stored)"));
            }
        };
        Ok(r)
    }

    fn num(&mut self, sc: &Scope, nop: ir::NumOp, k: ir::ScalarKind, vals: Vec<(E, IrType)>) -> R<(E, IrType)> {
        use ir::NumOp as N;
        let sp = sc.sp;
        let kt = kind_ty(k);
        let kmt = self.tyx(sc, &kt)?;
        let arg = |s: &mut Self, i: usize, t: &IrType| -> R<E> {
            let (e, at) = vals[i].clone();
            s.coerce(sc, e, &at, t)
        };
        match k {
            ir::ScalarKind::I64 => {
                let e = match nop {
                    N::FromInt => arg(self, 0, &IrType::Int)?,
                    N::FromFloat => {
                        let x = arg(self, 0, &IrType::Float)?;
                        self.rt(RtOp::F64ToI64, kmt, vec![x], sp)
                    }
                    N::Add | N::Sub | N::Mul => {
                        let n = match nop {
                            N::Add => "add_i64",
                            N::Sub => "sub_i64",
                            _ => "mul_i64",
                        };
                        let (x, y) = (arg(self, 0, &kt)?, arg(self, 1, &kt)?);
                        self.prim(n, kmt, vec![x, y], sp)
                    }
                    N::Neg => {
                        let x = arg(self, 0, &kt)?;
                        self.rt(RtOp::I64Neg, kmt, vec![x], sp)
                    }
                    N::WrappingAdd | N::WrappingSub | N::WrappingMul | N::SaturatingAdd | N::SaturatingSub | N::SaturatingMul => {
                        let o = match nop {
                            N::WrappingAdd => RtOp::I64WrappingAdd,
                            N::WrappingSub => RtOp::I64WrappingSub,
                            N::WrappingMul => RtOp::I64WrappingMul,
                            N::SaturatingAdd => RtOp::I64SaturatingAdd,
                            N::SaturatingSub => RtOp::I64SaturatingSub,
                            _ => RtOp::I64SaturatingMul,
                        };
                        let (x, y) = (arg(self, 0, &kt)?, arg(self, 1, &kt)?);
                        self.rt(o, kmt, vec![x, y], sp)
                    }
                    N::CheckedAdd | N::CheckedSub | N::CheckedMul => {
                        let o = match nop {
                            N::CheckedAdd => RtOp::I64CheckedAdd,
                            N::CheckedSub => RtOp::I64CheckedSub,
                            _ => RtOp::I64CheckedMul,
                        };
                        let (x, y) = (arg(self, 0, &kt)?, arg(self, 1, &kt)?);
                        return self.option_of(sc, o, vec![x, y], &kt);
                    }
                    N::Div | N::Sqrt | N::Exp | N::Log => return Err(self.internal(sc.src, sc.span, "native lowering: float operation on Int")),
                };
                Ok((e, kt))
            }
            ir::ScalarKind::F64 => {
                let e = match nop {
                    N::FromFloat => arg(self, 0, &IrType::Float)?,
                    N::FromInt => {
                        let x = arg(self, 0, &IrType::Int)?;
                        self.rt(RtOp::I64ToF64, kmt, vec![x], sp)
                    }
                    N::Neg => {
                        let x = arg(self, 0, &kt)?;
                        self.prim("neg_f64", kmt, vec![x], sp)
                    }
                    N::Sqrt | N::Exp | N::Log => {
                        let o = match nop {
                            N::Sqrt => RtOp::F64Sqrt,
                            N::Exp => RtOp::F64Exp,
                            _ => RtOp::F64Log,
                        };
                        let x = arg(self, 0, &kt)?;
                        self.rt(o, kmt, vec![x], sp)
                    }
                    N::CheckedAdd | N::CheckedSub | N::CheckedMul => return Err(self.internal(sc.src, sc.span, "native lowering: checked arithmetic on Float")),
                    _ => {
                        let n = match nop {
                            N::Add | N::WrappingAdd | N::SaturatingAdd => "add_f64",
                            N::Sub | N::WrappingSub | N::SaturatingSub => "sub_f64",
                            N::Mul | N::WrappingMul | N::SaturatingMul => "mul_f64",
                            _ => "div_f64",
                        };
                        let (x, y) = (arg(self, 0, &kt)?, arg(self, 1, &kt)?);
                        self.prim(n, kmt, vec![x, y], sp)
                    }
                };
                Ok((e, kt))
            }
            _ => {
                let lk = lir_kind(k).unwrap();
                let lop = match nop {
                    N::Add => lir::NumOp::Add,
                    N::Sub => lir::NumOp::Sub,
                    N::Mul => lir::NumOp::Mul,
                    N::Div => lir::NumOp::Div,
                    N::Neg => lir::NumOp::Neg,
                    N::FromInt => lir::NumOp::FromI64,
                    N::FromFloat => lir::NumOp::FromF64,
                    N::WrappingAdd if k == ir::ScalarKind::F32 => lir::NumOp::Add,
                    N::WrappingSub if k == ir::ScalarKind::F32 => lir::NumOp::Sub,
                    N::WrappingMul if k == ir::ScalarKind::F32 => lir::NumOp::Mul,
                    N::SaturatingAdd if k == ir::ScalarKind::F32 => lir::NumOp::Add,
                    N::SaturatingSub if k == ir::ScalarKind::F32 => lir::NumOp::Sub,
                    N::SaturatingMul if k == ir::ScalarKind::F32 => lir::NumOp::Mul,
                    N::WrappingAdd => lir::NumOp::WrappingAdd,
                    N::WrappingSub => lir::NumOp::WrappingSub,
                    N::WrappingMul => lir::NumOp::WrappingMul,
                    N::SaturatingAdd => lir::NumOp::SaturatingAdd,
                    N::SaturatingSub => lir::NumOp::SaturatingSub,
                    N::SaturatingMul => lir::NumOp::SaturatingMul,
                    N::CheckedAdd => lir::NumOp::CheckedAdd,
                    N::CheckedSub => lir::NumOp::CheckedSub,
                    N::CheckedMul => lir::NumOp::CheckedMul,
                    N::Sqrt => lir::NumOp::Sqrt,
                    N::Exp => lir::NumOp::Exp,
                    N::Log => lir::NumOp::Log,
                };
                let mut es = Vec::new();
                for i in 0..nop.arity() {
                    let want = match (nop, i) {
                        (N::FromInt, _) => IrType::Int,
                        (N::FromFloat, _) => IrType::Float,
                        _ => kt.clone(),
                    };
                    es.push(arg(self, i, &want)?);
                }
                if matches!(nop, N::CheckedAdd | N::CheckedSub | N::CheckedMul) {
                    return self.option_of(sc, RtOp::Num(lop, lk), es, &kt);
                }
                Ok((self.rt(RtOp::Num(lop, lk), kmt, es, sp), kt))
            }
        }
    }

    // ---- structural comparison and show -------------------------------------

    fn core_impl(&self, t: &IrType, tr: ir::CoreTrait) -> Option<FnId> {
        let IrType::Adt(i, _) = t else { return None };
        self.p.core_impls.iter().find(|c| c.ty == *i && c.trait_ == tr && self.reach[c.func.index()]).map(|c| c.func)
    }

    fn helper(&mut self, sc: &Scope, kind: Helper, t: &IrType) -> R<(Sym, T)> {
        let key = format!("{kind:?}:{t:?}");
        let mt = self.tyx(sc, t)?;
        let (ps, rt) = match kind {
            Helper::Show => (vec![mt], self.t_prim("String")),
            Helper::Cmp | Helper::Eq | Helper::ListCmp | Helper::ListOrd(_) => (vec![mt, mt], self.t_prim("Int")),
        };
        let row = self.row(self.helpers_eff);
        let fty = self.intern(Ty::Fn(ps, rt, row));
        if let Some(s) = self.helpers.get(&key) {
            return Ok((s.clone(), fty));
        }
        let n = self.helpers.len();
        let name = match kind {
            Helper::Show => "show",
            Helper::Cmp => "cmp",
            Helper::Eq => "eq",
            Helper::ListCmp => "list_cmp",
            Helper::ListOrd(_) => "list_ord",
        };
        let s = Sym(PKG.into(), vec!["prog".into()], DefPath { namespace: "value".into(), path: vec![format!("{name}#h{n}")], disambiguator: 0 });
        self.helpers.insert(key, s.clone());
        if !self.helpers_eff {
            self.pure_syms.insert(s.clone());
        }
        self.helper_queue.push((sc.src, sc.span, s.clone(), kind, t.clone()));
        Ok((s, fty))
    }

    fn call_helper(&mut self, sc: &Scope, kind: Helper, t: &IrType, args: Vec<E>) -> R<E> {
        let (s, fty) = self.helper(sc, kind, t)?;
        let rt = match &self.mir.types[fty.index()] {
            Ty::Fn(_, r, _) => *r,
            _ => unreachable!(),
        };
        let callee = self.mk(fty, M::Ref(s, vec![]), sc.sp);
        Ok(self.mk(rt, M::Call(callee, args), sc.sp))
    }

    /// `x <op> y` for two values of type `t`.
    fn compare(&mut self, sc: &Scope, c: ir::CmpOp, x: E, y: E, t: &IrType) -> R<E> {
        let sp = sc.sp;
        let bt = self.t_prim("Bool");
        let it = self.t_prim("Int");
        Ok(match self.class(t) {
            Class::I64 => self.prim(&cmp_prim(c, "i64"), bt, vec![x, y], sp),
            Class::F64 => self.prim(&cmp_prim(c, "f64"), bt, vec![x, y], sp),
            Class::Unit => self.lit(Literal::Bool(matches!(c, ir::CmpOp::Eq | ir::CmpOp::Le | ir::CmpOp::Ge)), sp),
            Class::Bool => {
                let mut ints = Vec::new();
                for e in [x, y] {
                    let one = self.int(1, sp);
                    let zero = self.int(0, sp);
                    ints.push(self.if_(e, one, zero, sp));
                }
                self.prim(&cmp_prim(c, "i64"), bt, ints, sp)
            }
            Class::Sized(k) => self.rt(RtOp::Cmp(lir_cmp(c), k), bt, vec![x, y], sp),
            Class::F32 => self.rt(RtOp::Cmp(lir_cmp(c), lir::ScalarKind::F32), bt, vec![x, y], sp),
            _ if matches!(t, IrType::Tensor(..)) => match c {
                ir::CmpOp::Eq => self.rt(RtOp::Tensor(lir::TRt::Eq), bt, vec![x, y], sp),
                ir::CmpOp::Ne => {
                    let e = self.rt(RtOp::Tensor(lir::TRt::Eq), bt, vec![x, y], sp);
                    self.prim("not", bt, vec![e], sp)
                }
                _ => {
                    let r = self.rt(RtOp::Tensor(lir::TRt::Cmp), it, vec![x, y], sp);
                    let zero = self.int(0, sp);
                    self.prim(&cmp_prim(c, "i64"), bt, vec![r, zero], sp)
                }
            },
            _ if *t == IrType::String => match c {
                ir::CmpOp::Eq => self.rt(RtOp::StrEq, bt, vec![x, y], sp),
                ir::CmpOp::Ne => {
                    let e = self.rt(RtOp::StrEq, bt, vec![x, y], sp);
                    self.prim("not", bt, vec![e], sp)
                }
                _ => {
                    let r = self.rt(RtOp::StrCmp, it, vec![x, y], sp);
                    let zero = self.int(0, sp);
                    self.prim(&cmp_prim(c, "i64"), bt, vec![r, zero], sp)
                }
            },
            _ if *t == IrType::Bytes => match c {
                ir::CmpOp::Eq => self.rt(RtOp::BytesEq, bt, vec![x, y], sp),
                ir::CmpOp::Ne => {
                    let e = self.rt(RtOp::BytesEq, bt, vec![x, y], sp);
                    self.prim("not", bt, vec![e], sp)
                }
                _ => {
                    let r = self.rt(RtOp::BytesCmp, it, vec![x, y], sp);
                    let zero = self.int(0, sp);
                    self.prim(&cmp_prim(c, "i64"), bt, vec![r, zero], sp)
                }
            },
            Class::Val => return Err(self.uns(sc, "native code cannot compare dynamically typed values")),
            _ => {
                let kind = if matches!(c, ir::CmpOp::Eq | ir::CmpOp::Ne) { Helper::Eq } else { Helper::Cmp };
                let r = self.call_helper(sc, kind, t, vec![x, y])?;
                let zero = self.int(0, sp);
                self.prim(&cmp_prim(c, "i64"), bt, vec![r, zero], sp)
            }
        })
    }

    /// Three-way comparison (`-1`/`0`/`1`) of two locals of type `t`.
    fn cmp_locals(&mut self, sc: &Scope, a: Local, b: Local, t: &IrType, eq_only: bool) -> R<E> {
        let sp = sc.sp;
        let mt = self.tyx(sc, t)?;
        let it = self.t_prim("Int");
        let bt = self.t_prim("Bool");
        if matches!(t, IrType::Tensor(..)) {
            // Law Zero total order: -1 / 0 / 1 (0 iff equal, as `Helper::Eq` reports).
            let (x, y) = (self.var(a, mt, sp), self.var(b, mt, sp));
            let _ = (bt, eq_only);
            return Ok(self.rt(RtOp::Tensor(lir::TRt::Cmp), it, vec![x, y], sp));
        }
        let simple = !matches!(self.class(t), Class::Pod | Class::Ref | Class::Val) || *t == IrType::String || *t == IrType::Bytes;
        if !simple {
            let (x, y) = (self.var(a, mt, sp), self.var(b, mt, sp));
            return self.call_helper(sc, if eq_only { Helper::Eq } else { Helper::Cmp }, t, vec![x, y]);
        }
        if *t == IrType::String || *t == IrType::Bytes {
            let (x, y) = (self.var(a, mt, sp), self.var(b, mt, sp));
            let op = if *t == IrType::Bytes { RtOp::BytesCmp } else { RtOp::StrCmp };
            let r = self.rt(op, it, vec![x, y], sp);
            let mut lets = Vec::new();
            let (rl, _) = self.tmp(&mut lets, r);
            let rv = self.var(rl, it, sp);
            let zero = self.int(0, sp);
            let lt = self.prim("lt_i64", bt, vec![rv, zero], sp);
            let rv = self.var(rl, it, sp);
            let zero = self.int(0, sp);
            let gt = self.prim("gt_i64", bt, vec![rv, zero], sp);
            let (m1, p1, z) = (self.int(-1, sp), self.int(1, sp), self.int(0, sp));
            let inner = self.if_(gt, p1, z, sp);
            let e = self.if_(lt, m1, inner, sp);
            return Ok(self.wrap_lets(lets, e, sp));
        }
        let (x, y) = (self.var(a, mt, sp), self.var(b, mt, sp));
        let lt = self.compare(sc, ir::CmpOp::Lt, x, y, t)?;
        let (x, y) = (self.var(a, mt, sp), self.var(b, mt, sp));
        let eq = self.compare(sc, ir::CmpOp::Eq, x, y, t)?;
        let (m1, p1, z) = (self.int(-1, sp), self.int(1, sp), self.int(0, sp));
        let inner = self.if_(eq, z, p1, sp);
        Ok(self.if_(lt, m1, inner, sp))
    }

    /// `show(x)` for `x: t`.
    fn show(&mut self, sc: &Scope, x: E, t: &IrType) -> R<E> {
        let sp = sc.sp;
        let st = self.t_prim("String");
        Ok(match t {
            IrType::Int => self.rt(RtOp::ShowInt, st, vec![x], sp),
            IrType::Float => self.rt(RtOp::ShowFloat, st, vec![x], sp),
            IrType::String => self.rt(RtOp::ShowStr, st, vec![x], sp),
            IrType::Bytes => self.rt(RtOp::ShowBytes, st, vec![x], sp),
            IrType::U64 => self.rt(RtOp::ShowU64, st, vec![x], sp),
            IrType::F32 => self.rt(RtOp::ShowF32, st, vec![x], sp),
            IrType::Tensor(..) => self.rt(RtOp::Tensor(lir::TRt::Show), st, vec![x], sp),
            IrType::Char => self.rt(RtOp::ShowChar, st, vec![x], sp),
            IrType::Bool => {
                let (a, b) = (self.str_lit("true", sp), self.str_lit("false", sp));
                self.if_(x, a, b, sp)
            }
            IrType::Unit => self.str_lit("()", sp),
            IrType::Cap(e) if self.is_dir_effect(*e) => self.str_lit("<dir>", sp),
            IrType::Cap(_) => self.str_lit("<handle>", sp),
            IrType::Fn(..) => self.str_lit("<fn>", sp),
            IrType::I8 | IrType::I16 | IrType::I32 | IrType::U8 | IrType::U16 | IrType::U32 => {
                let Class::Sized(k) = self.class(t) else { unreachable!() };
                let it = self.t_prim("Int");
                let i = self.rt(RtOp::Num(lir::NumOp::ToI64, k), it, vec![x], sp);
                self.rt(RtOp::ShowInt, st, vec![i], sp)
            }
            IrType::Tuple(ts) if ts.is_empty() => self.str_lit("()", sp),
            IrType::Record(fs) if fs.is_empty() => self.str_lit("{}", sp),
            IrType::Tuple(_) | IrType::Record(_) | IrType::Array(_) | IrType::Adt(..) => self.call_helper(sc, Helper::Show, t, vec![x])?,
            _ => return Err(self.uns(sc, format!("native code cannot show a value of type `{}`", self.type_name(t)))),
        })
    }

    /// `acc ++ s` chains.
    fn cat_all(&mut self, parts: Vec<E>, sp: SpanId) -> E {
        let mut it = parts.into_iter();
        let mut acc = it.next().expect("non-empty");
        for p in it {
            acc = self.concat(acc, p, sp);
        }
        acc
    }

    /// Render the elements of array local `arr` (element type `el`) with
    /// `item` between `open` and `close`.
    fn show_array(&mut self, sc: &Scope, arr: Local, at: &IrType, open: &str, close: &str, empty: Option<&str>, item: &mut dyn FnMut(&mut Self, Local, &IrType) -> R<E>) -> R<E> {
        let sp = sc.sp;
        let (el, k) = self.arr_ops(sc, at)?;
        let amt = self.tyx(sc, at)?;
        let it = self.t_prim("Int");
        let bt = self.t_prim("Bool");
        let st = self.t_prim("String");
        let (lenop, getop, gt, slot) = match k {
            ArrKind::F64 => (RtOp::ArrayLenF64, RtOp::ArrayGetF64, self.t_prim("Float"), el.clone()),
            ArrKind::I64 => (RtOp::ArrayLenI64, RtOp::ArrayGetI64, it, el.clone()),
            ArrKind::Val => (RtOp::ArrayLenVal, RtOp::ArrayGetVal, self.t_value(), IrType::Erased),
        };
        let mut lets = Vec::new();
        let av = self.var(arr, amt, sp);
        let ne = self.rt(lenop, it, vec![av], sp);
        let (n, _) = self.tmp(&mut lets, ne);
        let lid = self.fresh_loop();
        let (i, acc) = (self.fresh_local(), self.fresh_local());
        // Loop body.
        let mut body_lets = Vec::new();
        let av = self.var(arr, amt, sp);
        let iv = self.var(i, it, sp);
        let g = self.rt(getop, gt, vec![av, iv], sp);
        let g = self.coerce(sc, g, &slot, &el)?;
        let (xl, _) = self.tmp(&mut body_lets, g);
        let s = item(self, xl, &el)?;
        let (sl, _) = self.tmp(&mut body_lets, s);
        let iv = self.var(i, it, sp);
        let zero = self.int(0, sp);
        let first = self.prim("gt_i64", bt, vec![iv, zero], sp);
        let accv = self.var(acc, st, sp);
        let sep = self.str_lit(", ", sp);
        let with_sep = self.concat(accv, sep, sp);
        let accv = self.var(acc, st, sp);
        let pre = self.if_(first, with_sep, accv, sp);
        let sv = self.var(sl, st, sp);
        let acc2 = self.concat(pre, sv, sp);
        let iv = self.var(i, it, sp);
        let one = self.int(1, sp);
        let i2 = self.prim("add_i64", it, vec![iv, one], sp);
        let cont = self.mk(st, M::Continue(lid, vec![i2, acc2]), sp);
        let step = self.wrap_lets(body_lets, cont, sp);
        let accv = self.var(acc, st, sp);
        let cl = self.str_lit(close, sp);
        let fin = self.concat(accv, cl, sp);
        let brk = self.mk(st, M::Break(lid, fin), sp);
        let iv = self.var(i, it, sp);
        let nv = self.var(n, it, sp);
        let more = self.prim("lt_i64", bt, vec![iv, nv], sp);
        let lbody = self.if_(more, step, brk, sp);
        let zero = self.int(0, sp);
        let op = self.str_lit(open, sp);
        let lp = self.mk(st, M::Loop(lid, vec![(i, zero), (acc, op)], lbody), sp);
        let out = match empty {
            Some(e) => {
                let nv = self.var(n, it, sp);
                let zero = self.int(0, sp);
                let is_empty = self.prim("eq_i64", bt, vec![nv, zero], sp);
                let el = self.str_lit(e, sp);
                self.if_(is_empty, el, lp, sp)
            }
            None => lp,
        };
        Ok(self.wrap_lets(lets, out, sp))
    }

    fn build_helper(&mut self, src: u32, span: Span, s: Sym, kind: Helper, t: &IrType) -> R<()> {
        let p = self.p;
        let spid = self.span(src, span);
        let sc = Scope { fid: 0, src, span, sp: spid, vars: HashMap::new(), log: Vec::new(), conts: HashMap::new(), loops: Vec::new(), opens: HashMap::new() };
        let sp = sc.sp;
        let mt = self.tyx(&sc, t)?;
        let st = self.t_prim("String");
        let it = self.t_prim("Int");
        let bt = self.t_prim("Bool");
        let a = self.fresh_local();
        let (params, body) = match kind {
            Helper::Show => {
                let body = match t {
                    IrType::Adt(..) if self.core_impl(t, ir::CoreTrait::Show).is_some() => {
                        let f = self.core_impl(t, ir::CoreTrait::Show).unwrap();
                        let s = self.sigs[f.index()].clone();
                        let av = self.var(a, mt, sp);
                        let arg = self.coerce(&sc, av, t, s.params.first().unwrap_or(t))?;
                        let callee = self.fn_ref(&sc, f)?;
                        let rt = self.tyx(&sc, &s.ret)?;
                        let c = self.mk(rt, M::Call(callee, vec![arg]), sp);
                        self.coerce(&sc, c, &s.ret, &IrType::String)?
                    }
                    IrType::Tuple(ts) => {
                        let mut parts = vec![self.str_lit("(", sp)];
                        for (i, x) in ts.iter().enumerate() {
                            if i > 0 {
                                parts.push(self.str_lit(", ", sp));
                            }
                            let xt = self.tyx(&sc, x)?;
                            let av = self.var(a, mt, sp);
                            let f = self.mk(xt, M::Field(av, i as u32), sp);
                            parts.push(self.show(&sc, f, x)?);
                        }
                        parts.push(self.str_lit(crate::fmt::tuple_end(ts.len()), sp));
                        self.cat_all(parts, sp)
                    }
                    IrType::Record(fs) => {
                        let mut parts = vec![self.str_lit("{", sp)];
                        for (i, (n, x)) in fs.iter().enumerate() {
                            parts.push(self.str_lit(&format!("{}{}: ", if i > 0 { ", " } else { "" }, n), sp));
                            let xt = self.tyx(&sc, x)?;
                            let av = self.var(a, mt, sp);
                            let f = self.mk(xt, M::Field(av, i as u32), sp);
                            parts.push(self.show(&sc, f, x)?);
                        }
                        parts.push(self.str_lit("}", sp));
                        self.cat_all(parts, sp)
                    }
                    IrType::Array(_) => self.show_array(&sc, a, t, "[", "]", None, &mut |s: &mut Self, x, el| {
                        let et = s.tyx(&sc, el)?;
                        let xv = s.var(x, et, sp);
                        s.show(&sc, xv, el)
                    })?,
                    IrType::Adt(idx, _) => {
                        let td = &p.types[idx.index()];
                        let base = td.name.rsplit("::").next().unwrap_or(&td.name).to_string();
                        let coll = matches!(base.as_str(), "Dict" | "Set" | "SortedDict") && td.ctors.len() == 1 && matches!(self.ctor_fields(t, 0).first(), Some(IrType::Array(_)));
                        if coll {
                            let at = self.ctor_fields(t, 0)[0].clone();
                            let amt = self.tyx(&sc, &at)?;
                            let arr = self.fresh_local();
                            let av = self.var(a, mt, sp);
                            let fe = match self.rt_coll(t) {
                                Some(c) => self.coll_show_array(&sc, &c, av)?,
                                None => self.mk(amt, M::Field(av, 0), sp),
                            };
                            let inner = if base == "Set" {
                                self.show_array(&sc, arr, &at, "Set([", "])", None, &mut |s: &mut Self, x, el| {
                                    let et = s.tyx(&sc, el)?;
                                    let xv = s.var(x, et, sp);
                                    s.show(&sc, xv, el)
                                })?
                            } else {
                                self.show_array(&sc, arr, &at, "[", "]", Some("[:]"), &mut |s: &mut Self, x, el| {
                                    let et = s.tyx(&sc, el)?;
                                    match el {
                                        IrType::Tuple(kv) if kv.len() == 2 => {
                                            let kt = s.tyx(&sc, &kv[0])?;
                                            let vt = s.tyx(&sc, &kv[1])?;
                                            let xv = s.var(x, et, sp);
                                            let k = s.mk(kt, M::Field(xv, 0), sp);
                                            let ks = s.show(&sc, k, &kv[0])?;
                                            let sep = s.str_lit(": ", sp);
                                            let xv = s.var(x, et, sp);
                                            let v = s.mk(vt, M::Field(xv, 1), sp);
                                            let vs = s.show(&sc, v, &kv[1])?;
                                            Ok(s.cat_all(vec![ks, sep, vs], sp))
                                        }
                                        _ => {
                                            let xv = s.var(x, et, sp);
                                            s.show(&sc, xv, el)
                                        }
                                    }
                                })?
                            };
                            self.let_(arr, fe, inner, sp)
                        } else {
                            let mut arms = Vec::new();
                            for (tag, c) in td.ctors.iter().enumerate() {
                                let fts = self.ctor_fields(t, tag as u32);
                                let cs = self.ctor_sym(t, tag as u32).map_err(|m| self.uns(&sc, m))?;
                                let ls: Vec<Local> = fts.iter().map(|_| self.fresh_local()).collect();
                                let body = if fts.is_empty() {
                                    self.str_lit(&c.name, sp)
                                } else {
                                    let named = c.field_names.clone();
                                    let mut parts = vec![self.str_lit(&format!("{}{}", c.name, if named.is_some() { " { " } else { "(" }), sp)];
                                    for (i, (l, ft)) in ls.iter().zip(&fts).enumerate() {
                                        let lead = if i > 0 { ", " } else { "" };
                                        let label = match &named {
                                            Some(ns) => format!("{lead}{}: ", ns.get(i).map(|s| s.as_str()).unwrap_or("?")),
                                            None => lead.to_string(),
                                        };
                                        if !label.is_empty() {
                                            parts.push(self.str_lit(&label, sp));
                                        }
                                        let ftt = self.tyx(&sc, ft)?;
                                        let fv = self.var(*l, ftt, sp);
                                        parts.push(self.show(&sc, fv, ft)?);
                                    }
                                    parts.push(self.str_lit(if named.is_some() { " }" } else { ")" }, sp));
                                    self.cat_all(parts, sp)
                                };
                                arms.push((Pattern::Construct(cs, ls.into_iter().map(Pattern::Bind).collect()), body));
                            }
                            let av = self.var(a, mt, sp);
                            self.mk(st, M::Match(av, arms), sp)
                        }
                    }
                    _ => return Err(self.uns(&sc, format!("native code cannot show a value of type `{}`", self.type_name(t)))),
                };
                (vec![a], body)
            }
            Helper::ListCmp => {
                let b = self.fresh_local();
                let body = self.cmp_locals(&sc, a, b, t, false)?;
                (vec![a, b], body)
            }
            Helper::ListOrd(ord_fn) => {
                let b = self.fresh_local();
                let s = self.sigs[ord_fn.index()].clone();
                let mut args = Vec::new();
                for (l, pt) in [a, b].iter().zip(s.params.iter()) {
                    let v = self.var(*l, mt, sp);
                    args.push(self.coerce(&sc, v, t, pt)?);
                }
                let callee = self.fn_ref(&sc, ord_fn)?;
                let rt = self.tyx(&sc, &s.ret)?;
                let c = self.mk(rt, M::Call(callee, args), sp);
                let IrType::Adt(oi, _) = &s.ret else {
                    return Err(self.uns(&sc, "a user `Ord` impl must return `Ordering`"));
                };
                let mut arms = Vec::new();
                for (tag, ctor) in p.types[oi.index()].ctors.iter().enumerate() {
                    let cs = self.ctor_sym(&s.ret, tag as u32).map_err(|m| self.uns(&sc, m))?;
                    let v = match ctor.name.as_str() {
                        "Less" => -1,
                        "Greater" => 1,
                        _ => 0,
                    };
                    arms.push((Pattern::Construct(cs, vec![]), self.int(v, sp)));
                }
                let body = self.mk(it, M::Match(c, arms), sp);
                (vec![a, b], body)
            }
            Helper::Cmp | Helper::Eq => {
                let eq_only = kind == Helper::Eq;
                let b = self.fresh_local();
                let body = match t {
                    IrType::Adt(..) if self.rt_coll(t).is_some() => {
                        let c = self.rt_coll(t).expect("checked");
                        let (x, y) = (self.var(a, mt, sp), self.var(b, mt, sp));
                        self.coll_compare(&sc, &c, x, y, eq_only)?
                    }
                    IrType::Adt(..) if (eq_only && self.core_impl(t, ir::CoreTrait::Eq).is_some()) || self.core_impl(t, ir::CoreTrait::Ord).is_some() => {
                        let use_eq = eq_only && self.core_impl(t, ir::CoreTrait::Eq).is_some();
                        let f = self.core_impl(t, if use_eq { ir::CoreTrait::Eq } else { ir::CoreTrait::Ord }).unwrap();
                        let s = self.sigs[f.index()].clone();
                        let mut args = Vec::new();
                        for (l, pt) in [a, b].iter().zip(s.params.iter()) {
                            let v = self.var(*l, mt, sp);
                            args.push(self.coerce(&sc, v, t, pt)?);
                        }
                        let callee = self.fn_ref(&sc, f)?;
                        let rt = self.tyx(&sc, &s.ret)?;
                        let c = self.mk(rt, M::Call(callee, args), sp);
                        if use_eq {
                            let c = self.coerce(&sc, c, &s.ret, &IrType::Bool)?;
                            let (z, m1) = (self.int(0, sp), self.int(-1, sp));
                            self.if_(c, z, m1, sp)
                        } else {
                            // `Ordering` by constructor name.
                            let IrType::Adt(oi, _) = &s.ret else { return Err(self.uns(&sc, "a user `Ord` impl must return `Ordering`")) };
                            let mut arms = Vec::new();
                            for (tag, c) in p.types[oi.index()].ctors.iter().enumerate() {
                                let cs = self.ctor_sym(&s.ret, tag as u32).map_err(|m| self.uns(&sc, m))?;
                                let v = match c.name.as_str() {
                                    "Less" => -1,
                                    "Greater" => 1,
                                    _ => 0,
                                };
                                arms.push((Pattern::Construct(cs, vec![]), self.int(v, sp)));
                            }
                            self.mk(it, M::Match(c, arms), sp)
                        }
                    }
                    IrType::Tuple(ts) => {
                        let fts: Vec<IrType> = ts.clone();
                        self.cmp_fields(&sc, a, b, mt, &fts, eq_only)?
                    }
                    IrType::Record(fs) => {
                        let fts: Vec<IrType> = fs.iter().map(|f| f.1.clone()).collect();
                        self.cmp_fields(&sc, a, b, mt, &fts, eq_only)?
                    }
                    IrType::Array(_) => self.cmp_arrays(&sc, a, b, t, eq_only)?,
                    IrType::Adt(idx, _) => {
                        let n = p.types[idx.index()].ctors.len();
                        let mut lets = Vec::new();
                        let tag_of = |s: &mut Self, l: Local| -> R<E> {
                            let mut arms = Vec::new();
                            for tag in 0..n as u32 {
                                let cs = s.ctor_sym(t, tag).map_err(|m| s.uns(&sc, m))?;
                                let nf = s.ctor_fields(t, tag).len();
                                arms.push((Pattern::Construct(cs, vec![Pattern::Wild; nf]), s.int(tag as i64, sp)));
                            }
                            let v = s.var(l, mt, sp);
                            Ok(s.mk(it, M::Match(v, arms), sp))
                        };
                        let mut arms = Vec::new();
                        for tag in 0..n as u32 {
                            let fts = self.ctor_fields(t, tag);
                            let cs = self.ctor_sym(t, tag).map_err(|m| self.uns(&sc, m))?;
                            let la: Vec<Local> = fts.iter().map(|_| self.fresh_local()).collect();
                            let lb: Vec<Local> = fts.iter().map(|_| self.fresh_local()).collect();
                            let lex = self.cmp_lex(&sc, &la, &lb, &fts, eq_only)?;
                            let bv = self.var(b, mt, sp);
                            let zero = self.int(0, sp);
                            let inner = self.mk(it, M::Match(bv, vec![(Pattern::Construct(cs.clone(), lb.into_iter().map(Pattern::Bind).collect()), lex), (Pattern::Wild, zero)]), sp);
                            arms.push((Pattern::Construct(cs, la.into_iter().map(Pattern::Bind).collect()), inner));
                        }
                        let av = self.var(a, mt, sp);
                        let same = self.mk(it, M::Match(av, arms), sp);
                        if n > 1 {
                            let ta = tag_of(self, a)?;
                            let (tal, _) = self.tmp(&mut lets, ta);
                            let tb = tag_of(self, b)?;
                            let (tbl, _) = self.tmp(&mut lets, tb);
                            let (x, y) = (self.var(tal, it, sp), self.var(tbl, it, sp));
                            let ne = self.prim("ne_i64", bt, vec![x, y], sp);
                            let (x, y) = (self.var(tal, it, sp), self.var(tbl, it, sp));
                            let lt = self.prim("lt_i64", bt, vec![x, y], sp);
                            let (m1, p1) = (self.int(-1, sp), self.int(1, sp));
                            let diff = self.if_(lt, m1, p1, sp);
                            let e = self.if_(ne, diff, same, sp);
                            self.wrap_lets(lets, e, sp)
                        } else {
                            same
                        }
                    }
                    _ => return Err(self.uns(&sc, format!("native code cannot compare values of type `{}`", self.type_name(t)))),
                };
                (vec![a, b], body)
            }
        };
        let rt = match kind {
            Helper::Show => st,
            _ => it,
        };
        let ps = vec![mt; params.len()];
        let row = self.row(self.helpers_eff);
        let fty = self.intern(Ty::Fn(ps, rt, row));
        self.mir.defs.insert(s, Def { sig: Scheme { binders: vec![], bounds: vec![], ty: fty }, params, body, contracts: vec![], content: [0; 32], foreign: BTreeSet::new() });
        Ok(())
    }

    /// Lexicographic comparison of the fields of two aggregate locals.
    fn cmp_fields(&mut self, sc: &Scope, a: Local, b: Local, mt: T, fts: &[IrType], eq_only: bool) -> R<E> {
        let sp = sc.sp;
        let mut lets = Vec::new();
        let mut la = Vec::new();
        let mut lb = Vec::new();
        for (i, ft) in fts.iter().enumerate() {
            let ftt = self.tyx(sc, ft)?;
            let av = self.var(a, mt, sp);
            let fa = self.mk(ftt, M::Field(av, i as u32), sp);
            la.push(self.tmp(&mut lets, fa).0);
            let bv = self.var(b, mt, sp);
            let fb = self.mk(ftt, M::Field(bv, i as u32), sp);
            lb.push(self.tmp(&mut lets, fb).0);
        }
        let e = self.cmp_lex(sc, &la, &lb, fts, eq_only)?;
        Ok(self.wrap_lets(lets, e, sp))
    }

    fn cmp_lex(&mut self, sc: &Scope, la: &[Local], lb: &[Local], fts: &[IrType], eq_only: bool) -> R<E> {
        let sp = sc.sp;
        let it = self.t_prim("Int");
        let bt = self.t_prim("Bool");
        let mut out = self.int(0, sp);
        for i in (0..fts.len()).rev() {
            let c = self.cmp_locals(sc, la[i], lb[i], &fts[i], eq_only)?;
            if i == fts.len() - 1 {
                out = c;
                continue;
            }
            let cl = self.fresh_local();
            let cv = self.var(cl, it, sp);
            let zero = self.int(0, sp);
            let ne = self.prim("ne_i64", bt, vec![cv, zero], sp);
            let cv = self.var(cl, it, sp);
            let e = self.if_(ne, cv, out, sp);
            out = self.let_(cl, c, e, sp);
        }
        Ok(out)
    }

    fn cmp_arrays(&mut self, sc: &Scope, a: Local, b: Local, at: &IrType, eq_only: bool) -> R<E> {
        let sp = sc.sp;
        let (el, k) = self.arr_ops(sc, at)?;
        let amt = self.tyx(sc, at)?;
        let it = self.t_prim("Int");
        let bt = self.t_prim("Bool");
        let (lenop, getop, gt, slot) = match k {
            ArrKind::F64 => (RtOp::ArrayLenF64, RtOp::ArrayGetF64, self.t_prim("Float"), el.clone()),
            ArrKind::I64 => (RtOp::ArrayLenI64, RtOp::ArrayGetI64, it, el.clone()),
            ArrKind::Val => (RtOp::ArrayLenVal, RtOp::ArrayGetVal, self.t_value(), IrType::Erased),
        };
        let mut lets = Vec::new();
        let av = self.var(a, amt, sp);
        let na = self.rt(lenop, it, vec![av], sp);
        let (na, _) = self.tmp(&mut lets, na);
        let bv = self.var(b, amt, sp);
        let nb = self.rt(lenop, it, vec![bv], sp);
        let (nb, _) = self.tmp(&mut lets, nb);
        let lid = self.fresh_loop();
        let i = self.fresh_local();
        // Both have an element at i: compare it.
        let mut bl = Vec::new();
        let av = self.var(a, amt, sp);
        let iv = self.var(i, it, sp);
        let ga = self.rt(getop, gt, vec![av, iv], sp);
        let ga = self.coerce(sc, ga, &slot, &el)?;
        let (xa, _) = self.tmp(&mut bl, ga);
        let bv = self.var(b, amt, sp);
        let iv = self.var(i, it, sp);
        let gb = self.rt(getop, gt, vec![bv, iv], sp);
        let gb = self.coerce(sc, gb, &slot, &el)?;
        let (xb, _) = self.tmp(&mut bl, gb);
        let c = self.cmp_locals(sc, xa, xb, &el, eq_only)?;
        let (cl, _) = self.tmp(&mut bl, c);
        let cv = self.var(cl, it, sp);
        let zero = self.int(0, sp);
        let ne = self.prim("ne_i64", bt, vec![cv, zero], sp);
        let cv = self.var(cl, it, sp);
        let brk = self.mk(it, M::Break(lid, cv), sp);
        let iv = self.var(i, it, sp);
        let one = self.int(1, sp);
        let i2 = self.prim("add_i64", it, vec![iv, one], sp);
        let cont = self.mk(it, M::Continue(lid, vec![i2]), sp);
        let step = self.if_(ne, brk, cont, sp);
        let both = self.wrap_lets(bl, step, sp);
        // a has more, b exhausted: 1.
        let p1 = self.int(1, sp);
        let a_more = self.mk(it, M::Break(lid, p1), sp);
        let iv = self.var(i, it, sp);
        let nbv = self.var(nb, it, sp);
        let b_has = self.prim("lt_i64", bt, vec![iv, nbv], sp);
        let in_a = self.if_(b_has, both, a_more, sp);
        // a exhausted: -1 if b has more, else 0.
        let iv = self.var(i, it, sp);
        let nbv = self.var(nb, it, sp);
        let b_has = self.prim("lt_i64", bt, vec![iv, nbv], sp);
        let m1 = self.int(-1, sp);
        let z = self.int(0, sp);
        let tail = self.if_(b_has, m1, z, sp);
        let done = self.mk(it, M::Break(lid, tail), sp);
        let iv = self.var(i, it, sp);
        let nav = self.var(na, it, sp);
        let a_has = self.prim("lt_i64", bt, vec![iv, nav], sp);
        let body = self.if_(a_has, in_a, done, sp);
        let zero = self.int(0, sp);
        let lp = self.mk(it, M::Loop(lid, vec![(i, zero)], body), sp);
        Ok(self.wrap_lets(lets, lp, sp))
    }
}

// ---------------------------------------------------------------------------
// Runtime collections. A `Dict`, `SortedDict` or `Set` instance whose keys
// have a built-in runtime order (integers, `Bool`, `Char`, floats, `String`,
// `Bytes`) and whose values compare with the built-in value order (the same
// scalars, or `Unit`) is the runtime's `KtDict` (insertion-ordered SipHash
// table, copy-on-write, in-place unique updates) / `KtSortedDict` (B+ tree) /
// `KtSet`, not the prelude's array representation: each prelude primitive
// over the representation (`dict__insert`, `sorted_dict__range`, ...) gets a
// runtime-op body, and `==` / `cmp` / `show` use the runtime. Every other
// instance keeps the prelude definition.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum CollKind {
    Dict,
    Sorted,
    Set,
}

#[derive(Clone, Debug)]
struct RtColl {
    kind: CollKind,
    key: IrType,
    /// `Unit` for a set.
    val: IrType,
    kk: lir::KeyKind,
    ktag: lir::ValTag,
    vtag: lir::ValTag,
}

/// The runtime value tag of a collection key or value type, and its key
/// order when it can be a key. (`U64` is left out: it boxes as a signed
/// `Int`, which would misorder values at or above `2^63`.)
fn coll_scalar(t: &IrType) -> Option<(lir::ValTag, Option<lir::KeyKind>)> {
    use lir::{KeyKind as K, ValTag as V};
    Some(match t {
        IrType::Int | IrType::Bool | IrType::Char | IrType::I8 | IrType::I16 | IrType::I32 | IrType::U8 | IrType::U16 | IrType::U32 => (V::Int, Some(K::Int)),
        IrType::Float | IrType::F32 => (V::Float, Some(K::Float)),
        IrType::String => (V::Ref, Some(K::String)),
        IrType::Bytes => (V::Ref, Some(K::Bytes)),
        IrType::Unit => (V::Unit, None),
        _ => return None,
    })
}

impl<'p> Lx<'p> {
    /// Whether `t` is a foreign handle type (`type T drop f`).
    fn is_foreign(&self, t: &IrType) -> bool {
        matches!(t, IrType::Adt(idx, _) if self.p.ffi.foreign_types.contains_key(&idx.0))
    }

    /// Whether `t` is the std `DeviceTensor[t, s, d]` (a `DevBox`).
    fn is_device_tensor(&self, t: &IrType) -> bool {
        matches!(t, IrType::Adt(idx, _) if self.p.types.get(idx.index()).is_some_and(|d| d.name == "DeviceTensor") && self.p.std_type("DeviceTensor") == Some(*idx))
    }

    /// The runtime collection behind `t`, if `t` is one.
    fn rt_coll(&self, t: &IrType) -> Option<RtColl> {
        let IrType::Adt(idx, args) = t else { return None };
        let kind = [("Dict", CollKind::Dict), ("SortedDict", CollKind::Sorted), ("Set", CollKind::Set)]
            .into_iter()
            .find(|(n, _)| self.p.std_type(n) == Some(*idx))?
            .1;
        let key = args.first()?.clone();
        let val = if kind == CollKind::Set { IrType::Unit } else { args.get(1)?.clone() };
        let (ktag, kk) = coll_scalar(&key)?;
        let (vtag, _) = coll_scalar(&val)?;
        Some(RtColl { kind, key, val, kk: kk?, ktag, vtag })
    }

    /// The MIR type of a runtime collection (resolved by name in `lower_lir`).
    fn coll_ty(&mut self, c: &RtColl) -> Result<T, String> {
        let name = match c.kind {
            CollKind::Dict => "Dict",
            CollKind::Sorted => "SortedDict",
            CollKind::Set => "Set",
        };
        let mut args = vec![Arg::Type(self.ty(&c.key)?)];
        if c.kind != CollKind::Set {
            args.push(Arg::Type(self.ty(&c.val)?));
        }
        Ok(self.intern(Ty::App(prim_sym(name), args)))
    }

    /// v0.6: the prelude's `sort` / `array::sort` at `Array[Int]` or
    /// `Array[Float]` is the runtime's adaptive numeric sort (`kt_v6_array_sort`)
    /// instead of the prelude merge sort. Both are stable sorts by the same
    /// total order (Law Zero for `Float`), so the results are identical.
    fn sort_prim(&self, f: FnId) -> Option<RtOp> {
        let func = &self.p.functions[f.index()];
        if !func.captures.is_empty()
            || self.p.sources.get(func.source as usize).map(String::as_str) != Some(crate::driver::PRELUDE_NAME)
        {
            return None;
        }
        let base = func.name.split('<').next()?;
        if base != "sort" && base != "array::sort" {
            return None;
        }
        let s = &self.sigs[f.index()];
        if s.params.len() != 1 {
            return None;
        }
        match &s.params[0] {
            IrType::Array(el) => match **el {
                IrType::Int => Some(RtOp::ArraySortI64),
                IrType::Float => Some(RtOp::ArraySortF64),
                _ => None,
            },
            _ => None,
        }
    }

    /// Inspect the prelude `list__sort<T> -> array__sort<T> -> sort_range<T> -> merge_sorted<T>`
    /// chain to distinguish structural `BuiltinOp::Cmp` (`Some(None)`) from a direct user
    /// `impl Ord[T]` method (`Some(Some(ord_fn))`). Returns `None` on unexpected shapes.
    fn list_sort_ord_fn(&self, f: FnId) -> Option<Option<FnId>> {
        let is_prelude = |id: FnId, a: &str, b: &str| -> bool {
            let func = &self.p.functions[id.index()];
            if func.kind != ir::FnKind::Def
                || self.p.sources.get(func.source as usize).map(String::as_str) != Some(crate::driver::PRELUDE_NAME)
            {
                return false;
            }
            let base = func.name.split('<').next();
            base == Some(a) || base == Some(b)
        };
        let find_call = |id: FnId, a: &str, b: &str| -> Option<FnId> {
            let mut found = None;
            each_rhs(&self.p.functions[id.index()].body, &mut |r| {
                if let IrRhs::CallDirect { func, .. } = r {
                    if is_prelude(*func, a, b) {
                        found = Some(*func);
                    }
                }
            });
            found
        };
        let arr_sort = find_call(f, "array::sort", "array__sort")?;
        let sort_range = find_call(arr_sort, "sort_range", "sort_range")?;
        let merge_sorted = find_call(sort_range, "merge_sorted", "merge_sorted")?;
        let mut has_builtin_cmp = false;
        let mut ord_calls: Vec<FnId> = Vec::new();
        each_rhs(&self.p.functions[merge_sorted.index()].body, &mut |r| match r {
            IrRhs::Builtin { op: ir::BuiltinOp::TotalCmp, .. } => has_builtin_cmp = true,
            IrRhs::CallDirect { func, .. }
                if *func != merge_sorted && self.p.functions[func.index()].kind != ir::FnKind::Measure =>
            {
                if !ord_calls.contains(func) {
                    ord_calls.push(*func);
                }
            }
            _ => {}
        });
        if has_builtin_cmp && ord_calls.is_empty() {
            return Some(None);
        }
        if !has_builtin_cmp && ord_calls.len() == 1 {
            let g = ord_calls[0];
            let gs = &self.sigs[g.index()];
            if gs.caps.is_empty()
                && gs.params.len() == 2
                && matches!(&gs.ret, IrType::Adt(oi, _) if self.p.types.get(oi.index()).is_some_and(|td| td.name == "Ordering"))
            {
                return Some(Some(g));
            }
        }
        None
    }

    /// v1.0-rc2b: the prelude's `list::sort` (`list__sort`) dispatches natively
    /// to `kt_v6_list_sort` (0-alloc FBIP bottom-up natural merge sort on unique
    /// lists, preserving shared lists and suffixes).
    fn list_sort_prim(&self, f: FnId) -> Option<(IrType, Option<FnId>)> {
        let func = &self.p.functions[f.index()];
        if !func.captures.is_empty()
            || self.p.sources.get(func.source as usize).map(String::as_str) != Some(crate::driver::PRELUDE_NAME)
        {
            return None;
        }
        let base = func.name.split('<').next()?;
        if base != "list::sort" && base != "list__sort" {
            return None;
        }
        let s = &self.sigs[f.index()];
        if s.params.len() != 1 || s.params[0] != s.ret {
            return None;
        }
        let IrType::Adt(idx, args) = &s.params[0] else { return None };
        if self.p.std_type("List") != Some(*idx) || args.len() != 1 {
            return None;
        }
        let td = self.p.types.get(idx.index())?;
        if td.ctors.len() != 2
            || td.ctors[0].name != "Nil"
            || td.ctors[0].tag != 0
            || !td.ctors[0].fields.is_empty()
            || td.ctors[1].name != "Cons"
            || td.ctors[1].tag != 1
            || td.ctors[1].fields.len() != 2
        {
            return None;
        }
        let el = &args[0];
        if has_erased(el) || matches!(el, IrType::Erased) {
            return None;
        }
        if matches!(el, IrType::Int | IrType::Float | IrType::String | IrType::Bytes) {
            return Some((el.clone(), None));
        }
        let direct_ord = self.list_sort_ord_fn(f)?;
        if let Some(ord_fn) = direct_ord {
            if self.effectful[ord_fn.index()] {
                return None;
            }
        } else if self.p.core_impls.iter().any(|c| {
            c.trait_ == ir::CoreTrait::Ord && self.reach[c.func.index()] && self.effectful[c.func.index()]
        }) {
            return None;
        }
        Some((el.clone(), direct_ord))
    }

    /// MIR carrier body for native `list::sort` (`c_emit_v2` replaces the body
    /// of `$ker_native_list_sort_` functions with a direct `kt_v6_list_sort`
    /// call). Keeps `xs` owned (`Mode::Owned`) and, for non-builtin element
    /// types, retains the monomorphized element comparator (`Helper::ListCmp` or
    /// `Helper::ListOrd`) directly in the lowered LIR call graph.
    fn list_sort_body(&mut self, sc: &Scope, f: FnId, el: &IrType, direct_ord: Option<FnId>, params: &[Local]) -> R<E> {
        let sp = sc.sp;
        let list_ty = self.sigs[f.index()].ret.clone();
        let lmt = self.tyx(sc, &list_ty)?;
        let xs = self.var(params[0], lmt, sp);
        if direct_ord.is_none() && matches!(el, IrType::Int | IrType::Float | IrType::String | IrType::Bytes) {
            return Ok(xs);
        }
        let nil_ctor = self.ctor_sym(&list_ty, 0).map_err(|m| self.uns(sc, m))?;
        let cons_ctor = self.ctor_sym(&list_ty, 1).map_err(|m| self.uns(sc, m))?;
        let emt = self.tyx(sc, el)?;
        let h = self.fresh_local();
        let t = self.fresh_local();
        let c_tmp = self.fresh_local();
        let hv1 = self.var(h, emt, sp);
        let hv2 = self.var(h, emt, sp);
        let cmp_kind = match direct_ord {
            Some(ord_fn) => Helper::ListOrd(ord_fn),
            None => Helper::ListCmp,
        };
        let cmp_call = self.call_helper(sc, cmp_kind, el, vec![hv1, hv2])?;
        let hv3 = self.var(h, emt, sp);
        let tv = self.var(t, lmt, sp);
        let rebuilt = self.mk(lmt, M::Construct(cons_ctor.clone(), vec![hv3, tv]), sp);
        let cons_arm = self.let_(c_tmp, cmp_call, rebuilt, sp);
        let nil_arm = self.mk(lmt, M::Construct(nil_ctor.clone(), vec![]), sp);
        Ok(self.mk(
            lmt,
            M::Match(
                xs,
                vec![
                    (Pattern::Construct(cons_ctor, vec![Pattern::Bind(h), Pattern::Bind(t)]), cons_arm),
                    (Pattern::Construct(nil_ctor, vec![]), nil_arm),
                ],
            ),
            sp,
        ))
    }

    /// v0.6: the prelude's `par_map(xs, f)`, which native code runs on the
    /// runtime's work-stealing pool (`kt_par_map`) instead of `map`.
    fn par_map_prim(&self, f: FnId) -> bool {
        let func = &self.p.functions[f.index()];
        func.captures.is_empty()
            && func.name.split('<').next() == Some("par_map")
            && self.p.sources.get(func.source as usize).map(String::as_str) == Some(crate::driver::PRELUDE_NAME)
            && self.sigs[f.index()].params.len() == 2
    }

    /// `par_map`'s runtime body: `kt_par_map` over the input array with the
    /// closure as a value (called through the one-argument closure
    /// trampoline on each worker); results collected in input order.
    fn par_map_body(&mut self, sc: &Scope, f: FnId, params: &[Local]) -> R<E> {
        let sp = sc.sp;
        let sig = self.sigs[f.index()].clone();
        let (xt, ft, rt) = (sig.params[0].clone(), sig.params[1].clone(), sig.ret.clone());
        let (IrType::Array(a), IrType::Array(b)) = (&xt, &rt) else {
            return Err(self.uns(sc, "par_map: unexpected signature"));
        };
        let code = |k: ArrKind| match k {
            ArrKind::I64 => 0u8,
            ArrKind::F64 => 1,
            ArrKind::Val => 2,
        };
        let (ik, ok) = (code(self.arr_kind(a)), code(self.arr_kind(b)));
        let xmt = self.tyx(sc, &xt)?;
        let fmt = self.tyx(sc, &ft)?;
        let rmt = self.tyx(sc, &rt)?;
        let xs = self.var(params[0], xmt, sp);
        let fv0 = self.var(params[1], fmt, sp);
        let fv0 = self.erase_pod_closure(sc, fv0, &ft)?;
        let fv = self.boxv(sc, fv0, &ft)?;
        Ok(self.rt(RtOp::ParMap(ik, ok), rmt, vec![xs, fv], sp))
    }

    /// v0.6-rc2 (FB1): a closure that `par_map` or `isolate::run` calls
    /// through the runtime's trampoline takes and returns erased `Value`s.
    /// When a parameter or the result is a Pod here (an all-scalar tuple or
    /// record), the closure is wrapped in one whose parameters and result
    /// are `Erased`, so the boxing on either side is this program's own
    /// (`boxv` / `unbox`: the same `Box#n` heap descriptor every other
    /// erased slot of that type uses), never the trampoline's Pod-layout box.
    /// A nominal struct is still `Ref` here (ADTs are classified after
    /// lowering); `lower_lir` boxes it by its Pod layout everywhere, which
    /// is what the trampoline does too. Other closures pass unchanged.
    fn erase_pod_closure(&mut self, sc: &Scope, f: E, ft: &IrType) -> R<E> {
        let IrType::Fn(ps, r) = ft else { return Ok(f) };
        let pod = ps.iter().chain(std::iter::once(&**r)).any(|t| self.class(t) == Class::Pod);
        if !pod {
            return Ok(f);
        }
        let sp = sc.sp;
        let vt = self.t_value();
        let mut lets = Vec::new();
        let (fl, fty) = self.tmp(&mut lets, f);
        let mut params = Vec::with_capacity(ps.len());
        let mut args = Vec::with_capacity(ps.len());
        for p in ps {
            let l = self.fresh_local();
            params.push(l);
            let v = self.var(l, vt, sp);
            args.push(self.unbox(sc, v, p)?);
        }
        let fv = self.var(fl, fty, sp);
        let rmt = self.tyx(sc, r)?;
        let call = self.mk(rmt, M::Call(fv, args), sp);
        let body = self.boxv(sc, call, r)?;
        let row = self.row(true);
        let lt = self.intern(Ty::Fn(vec![vt; ps.len()], vt, row));
        let lam = self.mk(lt, M::Lambda(params, body), sp);
        Ok(self.wrap_lets(lets, lam, sp))
    }

    /// The prelude primitive `f` implements over a runtime collection: the
    /// operation name and the collection.
    fn coll_prim(&self, f: FnId) -> Option<(String, RtColl)> {
        let func = &self.p.functions[f.index()];
        if !func.captures.is_empty() || func.kind != ir::FnKind::Def
            || self.p.sources.get(func.source as usize).map(String::as_str) != Some(crate::driver::PRELUDE_NAME)
        {
            return None;
        }
        let base = func.name.split('<').next()?;
        let (module, op) = base.split_once("::")?;
        // Exactly the prelude functions over the representation.
        let kind = match (module, op) {
            ("dict", "empty" | "insert" | "insert_new" | "get" | "get_or" | "contains" | "remove" | "len" | "entries" | "keys" | "values" | "same_bindings") => CollKind::Dict,
            ("sorted_dict", "empty" | "insert" | "get" | "get_or" | "contains" | "remove" | "len" | "entries" | "keys" | "values" | "min_entry" | "max_entry" | "range") => CollKind::Sorted,
            ("set", "empty" | "insert" | "contains" | "remove" | "to_array" | "len" | "min" | "max" | "range") => CollKind::Set,
            _ => return None,
        };
        let s = &self.sigs[f.index()];
        let ct = if op == "empty" { &s.ret } else { s.params.first()? };
        let c = self.rt_coll(ct)?;
        (c.kind == kind).then(|| (op.to_string(), c))
    }

    /// `kt_*_new` with a fresh order for the key kind.
    fn coll_new(&mut self, sc: &Scope, c: &RtColl) -> R<E> {
        let sp = sc.sp;
        let ot = self.intern(Ty::App(prim_sym("Ord"), vec![]));
        let ct = self.coll_ty(c).map_err(|m| self.uns(sc, m))?;
        let o = self.fresh_local();
        let oe = self.rt(RtOp::OrdNew(c.kk), ot, vec![], sp);
        let ov = self.var(o, ot, sp);
        let op = match c.kind {
            CollKind::Dict => RtOp::DictNew(c.ktag, c.vtag),
            CollKind::Sorted => RtOp::SortedNew,
            CollKind::Set => RtOp::SetNew,
        };
        let n = self.rt(op, ct, vec![ov], sp);
        Ok(self.let_(o, oe, n, sp))
    }

    /// An array of runtime values (`Array[Value]`, from the runtime) as an
    /// `Array[el]`: the same representation unless `el` is unboxed.
    fn coll_array(&mut self, sc: &Scope, src: E, el: &IrType) -> R<E> {
        let sp = sc.sp;
        let at = IrType::Array(Box::new(el.clone()));
        let amt = self.tyx(sc, &at)?;
        let (len_op, new_op, push_op) = match self.arr_kind(el) {
            ArrKind::Val => {
                // Same `ArrayVal` cells; only the static element type differs.
                let src_t = self.ety(src);
                let vt = self.t_value();
                let s = self.fresh_local();
                let sv = self.var(s, src_t, sp);
                let cast = self.rt(RtOp::ValCast, vt, vec![sv], sp);
                let back = self.rt(RtOp::ValCast, amt, vec![cast], sp);
                return Ok(self.let_(s, src, back, sp));
            }
            ArrKind::I64 => (RtOp::ArrayLenVal, RtOp::ArrayNewI64, RtOp::ArrayPushI64),
            ArrKind::F64 => (RtOp::ArrayLenVal, RtOp::ArrayNewF64, RtOp::ArrayPushF64),
        };
        let src_t = self.ety(src);
        let s = self.fresh_local();
        let it = self.t_prim("Int");
        let bt = self.t_prim("Bool");
        let vt = self.t_value();
        let sv = self.var(s, src_t, sp);
        let ne = self.rt(len_op, it, vec![sv], sp);
        let n = self.fresh_local();
        let lid = self.fresh_loop();
        let (i, acc) = (self.fresh_local(), self.fresh_local());
        let sv = self.var(s, src_t, sp);
        let iv = self.var(i, it, sp);
        let g = self.rt(RtOp::ArrayGetVal, vt, vec![sv, iv], sp);
        let x = self.unbox(sc, g, el)?;
        let accv = self.var(acc, amt, sp);
        let pushed = self.rt(push_op, amt, vec![accv, x], sp);
        let iv = self.var(i, it, sp);
        let one = self.int(1, sp);
        let i2 = self.prim("add_i64", it, vec![iv, one], sp);
        let cont = self.mk(amt, M::Continue(lid, vec![i2, pushed]), sp);
        let accv = self.var(acc, amt, sp);
        let brk = self.mk(amt, M::Break(lid, accv), sp);
        let iv = self.var(i, it, sp);
        let nv = self.var(n, it, sp);
        let more = self.prim("lt_i64", bt, vec![iv, nv], sp);
        let body = self.if_(more, cont, brk, sp);
        let zero = self.int(0, sp);
        let init = self.rt(new_op, amt, vec![], sp);
        let lp = self.mk(amt, M::Loop(lid, vec![(i, zero), (acc, init)], body), sp);
        Ok(self.wrap_lets(vec![(s, src), (n, ne)], lp, sp))
    }

    /// `Array[(k, v)]` from parallel arrays of runtime keys and values (or,
    /// with `vals == None`, by looking each key up in the sorted dict `d`).
    fn coll_entries(&mut self, sc: &Scope, c: &RtColl, keys: E, vals: Option<E>, d: Option<E>) -> R<E> {
        let sp = sc.sp;
        let et = IrType::Tuple(vec![c.key.clone(), c.val.clone()]);
        let at = IrType::Array(Box::new(et.clone()));
        let amt = self.tyx(sc, &at)?;
        let emt = self.tyx(sc, &et)?;
        let it = self.t_prim("Int");
        let bt = self.t_prim("Bool");
        let vt = self.t_value();
        let mut lets = Vec::new();
        let (ks, kst) = self.tmp(&mut lets, keys);
        let vals_l = match vals {
            Some(v) => Some(self.tmp(&mut lets, v)),
            None => None,
        };
        let d_l = match d {
            Some(v) => Some(self.tmp(&mut lets, v)),
            None => None,
        };
        let kv = self.var(ks, kst, sp);
        let ne = self.rt(RtOp::ArrayLenVal, it, vec![kv], sp);
        let (n, _) = self.tmp(&mut lets, ne);
        let lid = self.fresh_loop();
        let (i, acc) = (self.fresh_local(), self.fresh_local());
        let mut body_lets = Vec::new();
        let kv = self.var(ks, kst, sp);
        let iv = self.var(i, it, sp);
        let kg = self.rt(RtOp::ArrayGetVal, vt, vec![kv, iv], sp);
        let (kl, _) = self.tmp(&mut body_lets, kg);
        let vg = match (vals_l, d_l) {
            (Some((vs, vst)), _) => {
                let vv = self.var(vs, vst, sp);
                let iv = self.var(i, it, sp);
                self.rt(RtOp::ArrayGetVal, vt, vec![vv, iv], sp)
            }
            (None, Some((dl, dt))) => {
                let dv = self.var(dl, dt, sp);
                let kv = self.var(kl, vt, sp);
                let pt = self.intern(Ty::Tuple(vec![bt, vt]));
                let g = self.rt(RtOp::SortedGet, pt, vec![dv, kv], sp);
                let (b, x) = (self.fresh_local(), self.fresh_local());
                let xv = self.var(x, vt, sp);
                self.mk(vt, M::Match(g, vec![(Pattern::Tuple(vec![Pattern::Bind(b), Pattern::Bind(x)]), xv)]), sp)
            }
            _ => return Err(self.internal(sc.src, sc.span, "collection entries without values")),
        };
        let kv = self.var(kl, vt, sp);
        let k = self.unbox(sc, kv, &c.key)?;
        let v = self.unbox(sc, vg, &c.val)?;
        let pair = self.prim("tuple", emt, vec![k, v], sp);
        let boxed = self.boxv(sc, pair, &et)?;
        let accv = self.var(acc, amt, sp);
        let pushed = self.rt(RtOp::ArrayPushVal, amt, vec![accv, boxed], sp);
        let iv = self.var(i, it, sp);
        let one = self.int(1, sp);
        let i2 = self.prim("add_i64", it, vec![iv, one], sp);
        let cont = self.mk(amt, M::Continue(lid, vec![i2, pushed]), sp);
        let step = self.wrap_lets(body_lets, cont, sp);
        let accv = self.var(acc, amt, sp);
        let brk = self.mk(amt, M::Break(lid, accv), sp);
        let iv = self.var(i, it, sp);
        let nv = self.var(n, it, sp);
        let more = self.prim("lt_i64", bt, vec![iv, nv], sp);
        let body = self.if_(more, step, brk, sp);
        let zero = self.int(0, sp);
        let init = self.rt(RtOp::ArrayNewVal, amt, vec![], sp);
        let lp = self.mk(amt, M::Loop(lid, vec![(i, zero), (acc, init)], body), sp);
        Ok(self.wrap_lets(lets, lp, sp))
    }

    /// `Option[t]` from a runtime `(found, key, value)` min/max result.
    fn coll_extreme(&mut self, sc: &Scope, call: E, c: &RtColl, entry: bool) -> R<E> {
        let sp = sc.sp;
        let t = if entry { IrType::Tuple(vec![c.key.clone(), c.val.clone()]) } else { c.key.clone() };
        let ot = self.std_ty(sc, "Option", vec![t.clone()])?;
        let omt = self.tyx(sc, &ot)?;
        let bt = self.t_prim("Bool");
        let vt = self.t_value();
        let (b, k, x) = (self.fresh_local(), self.fresh_local(), self.fresh_local());
        let none = self.ctor_sym(&ot, 0).map_err(|m| self.uns(sc, m))?;
        let some = self.ctor_sym(&ot, 1).map_err(|m| self.uns(sc, m))?;
        let kv = self.var(k, vt, sp);
        let ke = self.unbox(sc, kv, &c.key)?;
        let payload = if entry {
            let xv = self.var(x, vt, sp);
            let ve = self.unbox(sc, xv, &c.val)?;
            let tt = self.tyx(sc, &t)?;
            self.prim("tuple", tt, vec![ke, ve], sp)
        } else {
            ke
        };
        let s = self.mk(omt, M::Construct(some, vec![payload]), sp);
        let n = self.mk(omt, M::Construct(none, vec![]), sp);
        let bv = self.var(b, bt, sp);
        let body = self.if_(bv, s, n, sp);
        Ok(self.mk(omt, M::Match(call, vec![(Pattern::Tuple(vec![Pattern::Bind(b), Pattern::Bind(k), Pattern::Bind(x)]), body)]), sp))
    }

    /// The runtime body of a prelude collection primitive (see `coll_prim`).
    fn coll_body(&mut self, sc: &Scope, f: FnId, op: &str, c: &RtColl, params: &[Local]) -> R<Option<E>> {
        use CollKind as K;
        let sp = sc.sp;
        let sig = self.sigs[f.index()].clone();
        let mut ps = Vec::with_capacity(params.len());
        for (l, t) in params.iter().zip(&sig.params) {
            let mt = self.tyx(sc, t)?;
            ps.push(self.var(*l, mt, sp));
        }
        let arg = |i: usize| -> R<E> { ps.get(i).copied().ok_or_else(|| NativeError::new("E_INTERNAL_IR", format!("collection primitive `{op}` arity"))) };
        let ct = self.coll_ty(c).map_err(|m| self.uns(sc, m))?;
        let it = self.t_prim("Int");
        let bt = self.t_prim("Bool");
        let vt = self.t_value();
        let at_v = self.tyx(sc, &IrType::Array(Box::new(IrType::Erased)))?;
        let pt = self.intern(Ty::Tuple(vec![bt, vt]));
        let pt3 = self.intern(Ty::Tuple(vec![bt, vt, vt]));
        let key = c.key.clone();
        let val = c.val.clone();
        let e = match (c.kind, op) {
            (_, "empty") => self.coll_new(sc, c)?,
            (K::Dict, "insert" | "insert_new") | (K::Sorted, "insert") => {
                let k = self.boxv(sc, arg(1)?, &key)?;
                let v = self.boxv(sc, arg(2)?, &val)?;
                let o = if c.kind == K::Dict { RtOp::DictPut } else { RtOp::SortedPut };
                self.rt(o, ct, vec![arg(0)?, k, v], sp)
            }
            (K::Set, "insert") => {
                let k = self.boxv(sc, arg(1)?, &key)?;
                self.rt(RtOp::SetInsert, ct, vec![arg(0)?, k], sp)
            }
            (K::Dict | K::Sorted | K::Set, "remove") => {
                let k = self.boxv(sc, arg(1)?, &key)?;
                let o = match c.kind {
                    K::Dict => RtOp::DictRemove,
                    K::Sorted => RtOp::SortedRemove,
                    K::Set => RtOp::SetRemove,
                };
                self.rt(o, ct, vec![arg(0)?, k], sp)
            }
            (K::Dict | K::Sorted, "get" | "get_or" | "contains") => {
                let k = self.boxv(sc, arg(1)?, &key)?;
                let o = if c.kind == K::Dict { RtOp::DictGet } else { RtOp::SortedGet };
                let call = self.rt(o, pt, vec![arg(0)?, k], sp);
                let (b, x) = (self.fresh_local(), self.fresh_local());
                let found = self.var(b, bt, sp);
                // All three consume the runtime's (found, value) directly.
                // Only get constructs an Option. The default is an already
                // evaluated argument, and a miss never unboxes the unit slot.
                let body = if op == "contains" {
                    found
                } else {
                    let xv = self.var(x, vt, sp);
                    let v = self.unbox(sc, xv, &val)?;
                    if op == "get_or" {
                        self.if_(found, v, arg(2)?, sp)
                    } else {
                        let ot = self.std_ty(sc, "Option", vec![val])?;
                        let omt = self.tyx(sc, &ot)?;
                        let none = self.ctor_sym(&ot, 0).map_err(|m| self.uns(sc, m))?;
                        let some = self.ctor_sym(&ot, 1).map_err(|m| self.uns(sc, m))?;
                        let yes = self.mk(omt, M::Construct(some, vec![v]), sp);
                        let no = self.mk(omt, M::Construct(none, vec![]), sp);
                        self.if_(found, yes, no, sp)
                    }
                };
                self.mk(self.ety(body), M::Match(call, vec![(Pattern::Tuple(vec![Pattern::Bind(b), Pattern::Bind(x)]), body)]), sp)
            }
            (K::Set, "contains") => {
                let k = self.boxv(sc, arg(1)?, &key)?;
                self.rt(RtOp::SetContains, bt, vec![arg(0)?, k], sp)
            }
            (_, "len") => {
                let o = match c.kind {
                    K::Dict => RtOp::DictSize,
                    K::Sorted => RtOp::SortedSize,
                    K::Set => RtOp::SetSize,
                };
                self.rt(o, it, vec![arg(0)?], sp)
            }
            (K::Dict | K::Sorted, "keys") | (K::Set, "to_array") => {
                let o = match c.kind {
                    K::Dict => RtOp::DictKeys,
                    K::Sorted => RtOp::SortedKeys,
                    K::Set => RtOp::SetToArray,
                };
                let a = self.rt(o, at_v, vec![arg(0)?], sp);
                self.coll_array(sc, a, &key)?
            }
            (K::Dict | K::Sorted, "values") => {
                let o = if c.kind == K::Dict { RtOp::DictValues } else { RtOp::SortedValues };
                let a = self.rt(o, at_v, vec![arg(0)?], sp);
                self.coll_array(sc, a, &val)?
            }
            (K::Dict | K::Sorted, "entries") => {
                let (ko, vo) = if c.kind == K::Dict { (RtOp::DictKeys, RtOp::DictValues) } else { (RtOp::SortedKeys, RtOp::SortedValues) };
                let ks = self.rt(ko, at_v, vec![arg(0)?], sp);
                let vs = self.rt(vo, at_v, vec![arg(0)?], sp);
                self.coll_entries(sc, c, ks, Some(vs), None)?
            }
            (K::Dict, "same_bindings") => self.rt(RtOp::DictSameBindings, bt, vec![arg(0)?, arg(1)?], sp),
            (K::Sorted, "min_entry" | "max_entry") | (K::Set, "min" | "max") => {
                let o = match (c.kind, op) {
                    (K::Sorted, "min_entry") => RtOp::SortedMin,
                    (K::Sorted, _) => RtOp::SortedMax,
                    (_, "min") => RtOp::SetMin,
                    _ => RtOp::SetMax,
                };
                let call = self.rt(o, pt3, vec![arg(0)?], sp);
                self.coll_extreme(sc, call, c, c.kind == K::Sorted)?
            }
            (K::Sorted, "range") => {
                let lo = self.boxv(sc, arg(1)?, &key)?;
                let hi = self.boxv(sc, arg(2)?, &key)?;
                let ks = self.rt(RtOp::SortedRangeKeys, at_v, vec![arg(0)?, lo, hi], sp);
                self.coll_entries(sc, c, ks, None, Some(arg(0)?))?
            }
            (K::Set, "range") => {
                let lo = self.boxv(sc, arg(1)?, &key)?;
                let hi = self.boxv(sc, arg(2)?, &key)?;
                let a = self.rt(RtOp::SetRangeKeys, at_v, vec![arg(0)?, lo, hi], sp);
                self.coll_array(sc, a, &key)?
            }
            _ => return Ok(None),
        };
        Ok(Some(e))
    }

    /// `==` / `cmp` of two runtime collections (`0` when equal).
    fn coll_compare(&mut self, sc: &Scope, c: &RtColl, a: E, b: E, eq_only: bool) -> R<E> {
        let sp = sc.sp;
        let it = self.t_prim("Int");
        let bt = self.t_prim("Bool");
        Ok(if eq_only {
            let o = match c.kind {
                CollKind::Dict => RtOp::DictEq,
                CollKind::Sorted => RtOp::SortedEq,
                CollKind::Set => RtOp::SetEq,
            };
            let e = self.rt(o, bt, vec![a, b], sp);
            let (z, m1) = (self.int(0, sp), self.int(-1, sp));
            self.if_(e, z, m1, sp)
        } else {
            let o = match c.kind {
                CollKind::Dict => RtOp::DictCmp,
                CollKind::Sorted => RtOp::SortedCmp,
                CollKind::Set => RtOp::SetCmp,
            };
            self.rt(o, it, vec![a, b], sp)
        })
    }

    /// The array `show` walks for a runtime collection: its entries (or, for
    /// a set, its elements).
    fn coll_show_array(&mut self, sc: &Scope, c: &RtColl, d: E) -> R<E> {
        let sp = sc.sp;
        let at_v = self.tyx(sc, &IrType::Array(Box::new(IrType::Erased)))?;
        if c.kind == CollKind::Set {
            let a = self.rt(RtOp::SetToArray, at_v, vec![d], sp);
            return self.coll_array(sc, a, &c.key);
        }
        let ct = self.ety(d);
        let l = self.fresh_local();
        let (ko, vo) = if c.kind == CollKind::Dict { (RtOp::DictKeys, RtOp::DictValues) } else { (RtOp::SortedKeys, RtOp::SortedValues) };
        let dv = self.var(l, ct, sp);
        let ks = self.rt(ko, at_v, vec![dv], sp);
        let dv = self.var(l, ct, sp);
        let vs = self.rt(vo, at_v, vec![dv], sp);
        let es = self.coll_entries(sc, c, ks, Some(vs), None)?;
        Ok(self.let_(l, d, es, sp))
    }
}

// ---- v0.8 tensors ---------------------------------------------------------
/// `KT_DTYPE_*` code of a tensor dtype.
fn kt_dtype(d: crate::tensor::DType) -> u16 {
    use crate::tensor::DType as D;
    match d {
        D::F64 => 1,
        D::I64 => 4,
        D::F32 => 6,
        D::BF16 => 7,
        D::F16 => 8,
        D::I32 => 9,
        D::Bool => 10,
    }
}

/// The IR type of a tensor element (`BF16`/`F16` elements are `F32` values).
fn elem_ir(d: crate::tensor::DType) -> IrType {
    use crate::tensor::DType as D;
    match d {
        D::F64 => IrType::Float,
        D::F32 | D::BF16 | D::F16 => IrType::F32,
        D::I64 => IrType::Int,
        D::I32 => IrType::I32,
        D::Bool => IrType::Bool,
    }
}

/// How the C glue passes an element: `double`, `int64_t` or a boolean.
#[derive(Clone, Copy, PartialEq, Eq)]
enum GlueKind {
    F,
    I,
    B,
}

fn glue_kind(d: crate::tensor::DType) -> GlueKind {
    use crate::tensor::DType as D;
    match d {
        D::F64 | D::F32 | D::BF16 | D::F16 => GlueKind::F,
        D::I64 | D::I32 => GlueKind::I,
        D::Bool => GlueKind::B,
    }
}

impl<'p> Lx<'p> {
    fn tensor_dtype(&self, sc: &Scope, t: &IrType) -> R<crate::tensor::DType> {
        match t {
            IrType::Tensor(d, _) => Ok(*d),
            _ => Err(self.uns(sc, format!("native code cannot use a value of type `{}` as a tensor", self.type_name(t)))),
        }
    }

    fn glue_ty(&mut self, k: GlueKind) -> T {
        match k {
            GlueKind::F => self.t_prim("Float"),
            GlueKind::I => self.t_prim("Int"),
            GlueKind::B => self.t_prim("Bool"),
        }
    }

    /// An element value as the glue's `double` / `int64_t` / boolean.
    fn to_glue(&mut self, sc: &Scope, e: E, t: &IrType) -> R<E> {
        let sp = sc.sp;
        Ok(match self.class(t) {
            Class::F32 => {
                let ft = self.t_prim("Float");
                self.rt(RtOp::Num(lir::NumOp::ToF64, lir::ScalarKind::F32), ft, vec![e], sp)
            }
            Class::Sized(k) => {
                let it = self.t_prim("Int");
                self.rt(RtOp::Num(lir::NumOp::ToI64, k), it, vec![e], sp)
            }
            Class::F64 | Class::I64 | Class::Bool => e,
            _ => return Err(self.uns(sc, format!("native code cannot use a value of type `{}` as a tensor element", self.type_name(t)))),
        })
    }

    /// A glue result as an element of dtype `d` (exact: the glue already
    /// rounded it to `d`).
    fn from_glue(&mut self, e: E, d: crate::tensor::DType, sp: SpanId) -> E {
        use crate::tensor::DType as D;
        match d {
            D::F32 | D::BF16 | D::F16 => {
                let t = self.t_prim("F32");
                self.rt(RtOp::Num(lir::NumOp::FromF64, lir::ScalarKind::F32), t, vec![e], sp)
            }
            D::I32 => {
                let t = self.t_prim("I32");
                self.rt(RtOp::Num(lir::NumOp::FromI64, lir::ScalarKind::I32), t, vec![e], sp)
            }
            _ => e,
        }
    }

    /// `if numel(t) > 0 { Some(op(t)) } else { None }`.
    fn tensor_option(&mut self, sc: &Scope, t0: E, k: lir::TRt, gk: GlueKind, d: Option<crate::tensor::DType>, el: IrType) -> R<(E, IrType)> {
        let sp = sc.sp;
        let ot = self.std_ty(sc, "Option", vec![el])?;
        let omt = self.tyx(sc, &ot)?;
        let it = self.t_prim("Int");
        let bt = self.t_prim("Bool");
        let mut lets = Vec::new();
        let (tl, tmt) = self.tmp(&mut lets, t0);
        let tv = self.var(tl, tmt, sp);
        let n = self.rt(RtOp::Tensor(lir::TRt::Numel), it, vec![tv], sp);
        let zero = self.int(0, sp);
        let cond = self.prim("gt_i64", bt, vec![n, zero], sp);
        let tv = self.var(tl, tmt, sp);
        let gt = self.glue_ty(gk);
        let g = self.rt(RtOp::Tensor(k), gt, vec![tv], sp);
        let v = match d {
            Some(d) => self.from_glue(g, d, sp),
            None => g,
        };
        let none = self.ctor_sym(&ot, 0).map_err(|m| self.uns(sc, m))?;
        let some = self.ctor_sym(&ot, 1).map_err(|m| self.uns(sc, m))?;
        let s = self.mk(omt, M::Construct(some, vec![v]), sp);
        let nn = self.mk(omt, M::Construct(none, vec![]), sp);
        let body = self.if_(cond, s, nn, sp);
        Ok((self.wrap_lets(lets, body, sp), ot))
    }

    /// v1.2 Wave 3: an `extern "C"` call (a `Target::Extern` call of its
    /// thunk `kt_x_<n>`, emitted by `c_emit_v2` from `Lir::ffi`) and the
    /// `rt_ffi.h` primitives around it.
    fn ffi_builtin(&mut self, sc: &mut Scope, op: ir::BuiltinOp, vals: Vec<(E, IrType)>, vty: &IrType) -> R<(E, IrType)> {
        use ir::BuiltinOp as B;
        use lir::FfiRt as F;
        let sp = sc.sp;
        Ok(match op {
            B::FfiOutAlloc => {
                let (e, t) = vals[0].clone();
                let n = self.coerce(sc, e, &t, &IrType::Int)?;
                let bt = self.tyx(sc, &IrType::Bytes)?;
                (self.rt(RtOp::Ffi(F::OutAlloc), bt, vec![n], sp), IrType::Bytes)
            }
            B::FfiIsNull => {
                let bt = self.t_prim("Bool");
                (self.rt(RtOp::Ffi(F::IsNull), bt, vec![vals[0].0], sp), IrType::Bool)
            }
            B::FfiClose => {
                let ut = self.t_unit();
                (self.rt(RtOp::Ffi(F::Close), ut, vec![vals[0].0], sp), IrType::Unit)
            }
            B::FfiCall(i) => {
                let Some(x) = self.p.ffi.externs.get(i as usize) else {
                    return Err(self.uns(sc, format!("unknown extern #{i}")));
                };
                let c_symbol = x.c_symbol.clone();
                let mut args = Vec::with_capacity(vals.len());
                let mut pts = Vec::with_capacity(vals.len());
                for (e, t) in vals {
                    pts.push(self.tyx(sc, &t)?);
                    args.push(e);
                }
                let rt = self.tyx(sc, vty)?;
                let s = sym("value", vec![crate::ffi::thunk_name(i as usize)]);
                if !self.mir.externs.contains_key(&s) {
                    let ty = self.intern(Ty::Fn(pts, rt, crate::mir::Row::default()));
                    let decl = crate::mir::ExternDecl {
                        id: s.clone(),
                        library_digest: [0; 32],
                        c_symbol,
                        sig: Scheme { binders: vec![], bounds: vec![], ty },
                        c_sig: crate::mir::CSig { params: vec![], result: crate::mir::CType::Void },
                        thread_safe_cert: None,
                        pure_cert: None,
                    };
                    self.mir.externs.insert(s.clone(), decl);
                }
                (self.mk(rt, M::CallExtern(s, args), sp), vty.clone())
            }
            _ => return Err(self.uns(sc, format!("{op:?} is not a foreign-function primitive"))),
        })
    }

    /// A v1.1 `std::device` primitive: a call of a generated
    /// `kt_c11_dev_*` wrapper (effectful; session and program handles are
    /// `Int`s, a device tensor is a `DevBox` runtime object). A kernel
    /// (`prim::device_kernel`) is its baked spec's index.
    fn device_builtin(&mut self, sc: &mut Scope, op: ir::BuiltinOp, args: &[Atom], vals: Vec<(E, IrType)>, vty: &IrType) -> R<(E, IrType)> {
        use ir::BuiltinOp as B;
        use lir::DevRt as D;
        let sp = sc.sp;
        let it = self.t_prim("Int");
        let st = self.t_prim("String");
        let int = |me: &mut Self, sc: &mut Scope, i: usize| -> R<E> {
            let (e, t) = vals[i].clone();
            me.coerce(sc, e, &t, &IrType::Int)
        };
        let dev = |me: &mut Self, k: D, t: T, xs: Vec<E>| me.rt(RtOp::Device(k), t, xs, sp);
        Ok(match op {
            B::DeviceOpen => {
                let (e, t) = vals[0].clone();
                let s = self.coerce(sc, e, &t, &IrType::String)?;
                (dev(self, D::Open, it, vec![s]), IrType::Int)
            }
            B::DeviceClose => {
                let h = int(self, sc, 0)?;
                let ut = self.t_unit();
                (dev(self, D::Close, ut, vec![h]), IrType::Unit)
            }
            B::DeviceTakeHandle => (dev(self, D::TakeHandle, it, vec![]), IrType::Int),
            B::DeviceTakeErr => (dev(self, D::TakeErr, st, vec![]), IrType::String),
            B::DeviceTakeTensor => {
                let tt = self.t_prim("Tensor");
                (dev(self, D::TakeTensor, tt, vec![]), vty.clone())
            }
            B::DeviceTakeOutputs => {
                // An `Array[DeviceTensor[..]]`: boxes in `KtValue` slots.
                let mt = self.tyx(sc, vty)?;
                (dev(self, D::TakeOutputs, mt, vec![]), vty.clone())
            }
            B::DeviceUpload => {
                let h = int(self, sc, 0)?;
                (dev(self, D::Upload, it, vec![h, vals[1].0]), IrType::Int)
            }
            B::DeviceTakeDev => {
                let bt = self.t_prim("DevBox");
                (dev(self, D::TakeDev, bt, vec![]), vty.clone())
            }
            B::DeviceDownload => {
                let h = int(self, sc, 0)?;
                (dev(self, D::Download, it, vec![h, vals[1].0]), IrType::Int)
            }
            B::DeviceCompile => {
                let h = int(self, sc, 0)?;
                let x = int(self, sc, 2)?;
                (dev(self, D::Compile, it, vec![h, x]), IrType::Int)
            }
            B::DeviceSync => {
                let h = int(self, sc, 0)?;
                (dev(self, D::Sync, it, vec![h]), IrType::Int)
            }
            B::DeviceInfo => {
                let h = int(self, sc, 0)?;
                (dev(self, D::Info, st, vec![h]), IrType::String)
            }
            B::DeviceRun => {
                let (h, p) = (int(self, sc, 0)?, int(self, sc, 1)?);
                (dev(self, D::Run, it, vec![h, p, vals[2].0]), IrType::Int)
            }
            B::DeviceKernel => {
                let key = match args.get(1) {
                    Some(Atom::Str(s)) => s.to_string(),
                    _ => String::new(),
                };
                let Some(ix) = self.p.device.kernels.iter().position(|k| k.key == key) else {
                    return Err(self.uns(sc, format!("device kernel `{key}` has no exported StableHLO")));
                };
                (self.int(ix as i64, sp), IrType::Int)
            }
            _ => return Err(self.uns(sc, format!("`{}` is not a device primitive", op.name()))),
        })
    }

    /// A `std::tensor` primitive, `float::same_bits` or `ad::stop_gradient`.
    /// Tensor operands are refcounted `KtTensor`s; elementwise ops consume
    /// theirs (Perceus FBIP reuse in the runtime).
    fn tensor_builtin(&mut self, sc: &mut Scope, op: ir::BuiltinOp, vals: Vec<(E, IrType)>, vty: &IrType) -> R<(E, IrType)> {
        use crate::tensor::DType as D;
        use ir::TensorOp as O;
        use lir::TRt;
        let sp = sc.sp;
        let tt = self.t_prim("Tensor");
        let it = self.t_prim("Int");
        let bt = self.t_prim("Bool");
        let ev: Vec<E> = vals.iter().map(|v| v.0).collect();
        let top = match op {
            ir::BuiltinOp::Tensor(t) => t,
            ir::BuiltinOp::FloatSameBits => {
                let mut xs = Vec::new();
                for (e, t) in &vals {
                    xs.push(self.coerce(sc, *e, t, &IrType::Float)?);
                }
                return Ok((self.rt(RtOp::Tensor(TRt::SameBits), bt, xs, sp), IrType::Bool));
            }
            ir::BuiltinOp::AdStopGradient => return Ok(vals[0].clone()),
            _ => return Err(self.uns(sc, format!("native code does not support `{}` outside a differentiated function", op.name()))),
        };
        let out = |me: &mut Self, k: TRt, args: Vec<E>| me.rt(RtOp::Tensor(k), tt, args, sp);
        let ai_t = IrType::Array(Box::new(IrType::Int));
        Ok(match top {
            O::FromArray(d) => {
                let (_, ak) = self.arr_ops(sc, &vals[0].1)?;
                let k = match ak {
                    ArrKind::F64 => TRt::FromArrayF(kt_dtype(d)),
                    ArrKind::I64 => TRt::FromArrayI(kt_dtype(d)),
                    ArrKind::Val => TRt::FromArrayV(kt_dtype(d)),
                };
                (out(self, k, ev), vty.clone())
            }
            O::FromBytes(d) => (out(self, TRt::FromBytes(kt_dtype(d)), ev), vty.clone()),
            O::ToBytes => {
                let mt = self.tyx(sc, &IrType::Bytes)?;
                (self.rt(RtOp::Tensor(TRt::ToBytes), mt, ev, sp), IrType::Bytes)
            }
            O::ToArray => {
                let d = self.tensor_dtype(sc, &vals[0].1)?;
                let el = elem_ir(d);
                let at = IrType::Array(Box::new(el.clone()));
                let mt = self.tyx(sc, &at)?;
                let k = match self.arr_kind(&el) {
                    ArrKind::F64 => TRt::ToArrayF,
                    ArrKind::I64 => TRt::ToArrayI,
                    ArrKind::Val => TRt::ToArrayV,
                };
                (self.rt(RtOp::Tensor(k), mt, ev, sp), at)
            }
            O::Full(d) | O::FromScalar(d) => {
                let v = self.to_glue(sc, ev[0], &vals[0].1)?;
                let dims = if matches!(top, O::Full(_)) {
                    ev[1]
                } else {
                    let mt = self.tyx(sc, &ai_t)?;
                    self.rt(RtOp::ArrayNewI64, mt, vec![], sp)
                };
                let k = match glue_kind(d) {
                    GlueKind::F => TRt::FullF(kt_dtype(d)),
                    GlueKind::I => TRt::FullI(kt_dtype(d)),
                    GlueKind::B => TRt::FullB,
                };
                (out(self, k, vec![v, dims]), vty.clone())
            }
            O::Shape => {
                let mt = self.tyx(sc, &ai_t)?;
                (self.rt(RtOp::Tensor(TRt::Shape), mt, ev, sp), ai_t)
            }
            O::Dim => (self.rt(RtOp::Tensor(TRt::Dim), it, ev, sp), IrType::Int),
            O::Numel => (self.rt(RtOp::Tensor(TRt::Numel), it, ev, sp), IrType::Int),
            O::Get(_) | O::ToScalar | O::Dot | O::SumStrict | O::ReduceSum => {
                let d = self.tensor_dtype(sc, &vals[0].1)?;
                let gk = glue_kind(d);
                let k = match (top, gk) {
                    (O::Get(r), _) if r > 4 => return Err(self.uns(sc, "native code indexes tensors of rank at most 4")),
                    (O::Get(r), GlueKind::F) => TRt::GetF(r),
                    (O::Get(r), GlueKind::I) => TRt::GetI(r),
                    (O::Get(r), GlueKind::B) => TRt::GetB(r),
                    (O::ToScalar, GlueKind::F) => TRt::ItemF,
                    (O::ToScalar, GlueKind::I) => TRt::ItemI,
                    (O::ToScalar, GlueKind::B) => TRt::ItemB,
                    (O::Dot, GlueKind::F) => TRt::DotF,
                    (O::Dot, GlueKind::I) => TRt::DotI,
                    (O::SumStrict, GlueKind::F) => TRt::SumF(true),
                    (O::ReduceSum, GlueKind::F) => TRt::SumF(false),
                    (O::SumStrict | O::ReduceSum, GlueKind::I) => TRt::SumI,
                    _ => return Err(self.uns(sc, format!("native code does not support `{}` on Bool tensors", op.name()))),
                };
                let gt = self.glue_ty(gk);
                let g = self.rt(RtOp::Tensor(k), gt, ev, sp);
                (self.from_glue(g, d, sp), elem_ir(d))
            }
            O::MaxOpt | O::ArgmaxOpt | O::MeanOpt => {
                let d = self.tensor_dtype(sc, &vals[0].1)?;
                let gk = glue_kind(d);
                match (top, gk) {
                    (O::ArgmaxOpt, GlueKind::F | GlueKind::I) => self.tensor_option(sc, ev[0], TRt::Argmax, GlueKind::I, None, IrType::Int)?,
                    (O::MaxOpt, GlueKind::F) => self.tensor_option(sc, ev[0], TRt::MaxF, gk, Some(d), elem_ir(d))?,
                    (O::MaxOpt, GlueKind::I) => self.tensor_option(sc, ev[0], TRt::MaxI, gk, Some(d), elem_ir(d))?,
                    (O::MeanOpt, GlueKind::F) => self.tensor_option(sc, ev[0], TRt::MeanF, gk, Some(d), elem_ir(d))?,
                    _ => return Err(self.uns(sc, format!("native code does not support `{}` on {} tensors", op.name(), d))),
                }
            }
            O::Cast(d) => (out(self, TRt::Cast(kt_dtype(d)), ev), vty.clone()),
            O::Scale => {
                let d = self.tensor_dtype(sc, &vals[1].1)?;
                let v = self.to_glue(sc, ev[0], &vals[0].1)?;
                let mt = self.tyx(sc, &ai_t)?;
                let dims = self.rt(RtOp::ArrayNewI64, mt, vec![], sp);
                let k = match glue_kind(d) {
                    GlueKind::F => TRt::FullF(kt_dtype(d)),
                    GlueKind::I => TRt::FullI(kt_dtype(d)),
                    GlueKind::B => return Err(self.uns(sc, "native code cannot scale a Bool tensor")),
                };
                let s = out(self, k, vec![v, dims]);
                (out(self, TRt::Binary(crate::tensor::ad::BinaryOp::Mul as u8), vec![s, ev[1]]), vty.clone())
            }
            O::LayerNorm => {
                let eps = self.to_glue(sc, ev[3], &vals[3].1)?;
                (out(self, TRt::LayerNorm, vec![ev[0], ev[1], ev[2], eps]), vty.clone())
            }
            _ => {
                let k = match top {
                    O::Reshape => TRt::Reshape,
                    O::Permute => TRt::Permute,
                    O::BroadcastTo => TRt::Broadcast,
                    O::UnbroadcastTo => TRt::Unbroadcast,
                    O::Concat => TRt::Concat,
                    O::Slice => TRt::Slice,
                    O::Pad => TRt::Pad,
                    O::Gather => TRt::Gather,
                    O::ScatterAdd => TRt::ScatterNew,
                    O::ScatterAddInto => TRt::ScatterInto,
                    O::Select => TRt::Select,
                    O::Unary(u) => TRt::Unary(u as u8),
                    O::Binary(b) => TRt::Binary(b as u8),
                    O::Compare(c) => TRt::Compare(c as u8),
                    O::RowMaxDetached => TRt::RowMaxDetached,
                    O::Softmax => TRt::Softmax,
                    O::MatMul => TRt::MatMul,
                    O::Bmm => TRt::Bmm,
                    O::DotGeneral => TRt::DotGeneral,
                    O::Conv2d => TRt::Conv2d,
                    O::Conv2dBackInput => TRt::Conv2dBackInput,
                    O::Conv2dBackWeight => TRt::Conv2dBackWeight,
                    O::SumAxes(s) => TRt::SumAxes(s),
                    _ => return Err(self.internal(sc.src, sc.span, format!("native lowering: unhandled tensor op {top:?}"))),
                };
                let _ = D::F64;
                (out(self, k, ev), vty.clone())
            }
        })
    }
}
