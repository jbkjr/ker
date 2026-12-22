//! Tier 1 core. No parser, interner, or typechecker dependency.
use std::collections::{BTreeMap, BTreeSet};

pub use crate::core_ir::ResumeKind;

macro_rules! indices {
    ($($n:ident),*) => {$(
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $n(pub u32);
        impl $n { pub fn index(self) -> usize { self.0 as usize } }
        impl TryFrom<usize> for $n { type Error = std::num::TryFromIntError; fn try_from(n: usize) -> Result<Self, Self::Error> { Ok(Self(u32::try_from(n)?)) } }
    )*};
}
indices!(T, E, Local, LoopId, PromptId, SpanId, FileId, Binder);
pub type Digest = [u8; 32];
pub type PkgId = String;
pub type ModId = Vec<String>;
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DefPath {
    pub namespace: String,
    pub path: Vec<String>,
    pub disambiguator: u32,
}
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Sym(pub PkgId, pub ModId, pub DefPath);
impl Sym {
    /// Length-framed, versioned identity serialization; independent of arenas.
    pub fn canonical_bytes(&self) -> Vec<u8> {
        fn string(out: &mut Vec<u8>, s: &str) {
            out.extend_from_slice(&(s.len() as u64).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }
        fn path(out: &mut Vec<u8>, p: &[String]) {
            out.extend_from_slice(&(p.len() as u64).to_le_bytes());
            for s in p {
                string(out, s);
            }
        }
        let mut out = b"KerSym\x01".to_vec();
        string(&mut out, &self.0);
        path(&mut out, &self.1);
        string(&mut out, &self.2.namespace);
        path(&mut out, &self.2.path);
        out.extend_from_slice(&self.2.disambiguator.to_le_bytes());
        out
    }
    /// Stable noncryptographic lookup hash, NOT a content digest/cache authority.
    pub fn canonical_hash(&self) -> u64 {
        self.canonical_bytes()
            .into_iter()
            .fold(0xcbf29ce484222325, |h, b| {
                (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
            })
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SrcSpan {
    pub file: FileId,
    pub start_byte: u32,
    pub end_byte: u32,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    Type,
    RecordRow,
    EffectRow,
}
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum Arg {
    Type(T),
    Record(Fields),
    Effects(Row),
}
pub type Fields = (Vec<(String, T)>, Option<Binder>);
#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Row {
    pub labels: Vec<Label>,
    pub tail: Option<Binder>,
}
impl Row {
    pub fn canonicalize(&mut self) {
        self.labels.sort();
    }
}
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Label {
    pub effect: Sym,
    pub args: Vec<Arg>,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Ty {
    Var(Binder),
    App(Sym, Vec<Arg>),
    Tuple(Vec<T>),
    Record(Fields),
    Fn(Vec<T>, T, Row),
    Assoc(Sym, T),
    Cont(T, T, Row, PromptId, ResumeKind),
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Bound {
    Trait(Sym, T),
    AssocEq(Sym, T, T),
    OneShot(Row),
    ThreadSafe(Row),
    Send(T),
    Data(T),
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Scheme {
    pub binders: Vec<(Binder, Kind)>,
    pub bounds: Vec<Bound>,
    pub ty: T,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Def {
    pub sig: Scheme,
    pub params: Vec<Local>,
    pub body: E,
    pub contracts: Vec<Contract>,
    pub content: Digest,
    pub foreign: BTreeSet<Sym>,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Expr {
    pub ty: T,
    pub row: Row,
    pub span: SpanId,
    pub op: M,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Literal {
    Unit,
    I64(i64),
    F64(u64),
    I32(i32),
    F32(u32),
    U8(u8),
    Bool(bool),
    String(String),
    Bytes(Vec<u8>),
    I8(i8),
    I16(i16),
    U16(u16),
    U32(u32),
    U64(u64),
    /// Unicode scalar value (validated by `verify_mir`: not a surrogate, <= 0x10FFFF).
    Char(u32),
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuiltinOp(pub String);
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Pattern {
    Wild,
    Bind(Local),
    Lit(Literal),
    Construct(Sym, Vec<Pattern>),
    Tuple(Vec<Pattern>),
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum M {
    Lit(Literal),
    Var(Local),
    Ref(Sym, Vec<Arg>),
    Let(Local, E, E),
    Lambda(Vec<Local>, E),
    /// A one-argument function value called with two arguments is the
    /// continuation of a stateful handler: the second is the new state.
    Call(E, Vec<E>),
    Prim(BuiltinOp, Vec<E>),
    Construct(Sym, Vec<E>),
    Field(E, u32),
    Match(E, Vec<(Pattern, E)>),
    Loop(LoopId, Vec<(Local, E)>, E),
    Continue(LoopId, Vec<E>),
    Break(LoopId, E),
    /// `Mask[L]`; with a nonzero count, `MaskBehind[L, k]` (only performs
    /// already `k` or more skips deep get the extra skip, Fable rc3 B1).
    Mask(Label, u32, E),
    /// General per-label row coercion `d -> map[d]` (for `d < map.len()`) or
    /// `tail_base + (d - map.len())` (otherwise).
    Reindex(Label, Vec<u32>, u32, E),
    Handle(Handler),
    /// Perform an operation. With a key (an `Int`, see [`Handler::fresh`]) it
    /// reaches the one activation that key names; otherwise the nearest
    /// handler of the label that the evidence does not skip.
    Perform(Label, Sym, Option<E>, Vec<E>),
    Resume(Local, E, Option<E>),
    Check(Contract),
    CallExtern(Sym, Vec<E>),
    /// Read per-`KtCtx` program global `idx` (see `Mir::globals`).
    GetGlobal(u32),
    /// Typed runtime primitive (`runtime_v2.h`). Zero results lower to `Unit`, one
    /// result to that value, several results to a tuple of the expression's type.
    Rt(crate::lir::RtOp, Vec<E>),
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Handler {
    pub prompt: PromptId,
    /// Every activation of this handler has its own key, which `body` reads
    /// from this local. Resuming a continuation keeps the key.
    pub fresh: Option<Local>,
    pub label: Label,
    pub state: Option<(Local, E)>,
    pub body: E,
    pub ret: (Local, E),
    pub clauses: Vec<Clause>,
    pub finally: Option<E>,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Clause {
    pub op: Sym,
    pub args: Vec<Local>,
    pub k: Option<Local>,
    pub shape: ResumeKind,
    pub body: E,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Contract {
    pub kind: CheckKind,
    pub pred: E,
    pub proved: bool,
    pub caller: SpanId,
    pub callee: SpanId,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckKind {
    Requires,
    Ensures,
    SpecRequires,
    SpecEnsures,
    Invariant,
    Assert,
    Decreases,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CType {
    Void,
    I64,
    F64,
    I32,
    F32,
    U8,
    Bool,
    Pointer,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CSig {
    pub params: Vec<CType>,
    pub result: CType,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternDecl {
    pub id: Sym,
    pub library_digest: Digest,
    pub c_symbol: String,
    pub sig: Scheme,
    pub c_sig: CSig,
    pub thread_safe_cert: Option<Digest>,
    pub pure_cert: Option<Digest>,
}
/// Provenance from a digest-validated imported interface.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportedDef {
    pub sig: Scheme,
    pub content: Digest,
    pub executed_foreign: BTreeSet<Sym>,
    pub latent_foreign: BTreeSet<Sym>,
}
/// Nominal ADT / POD / Dual representation hint in Mir.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdtRepr {
    Heap,
    Pod,
    Dual,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VariantDecl {
    pub name: Sym,
    pub tag: u16,
    pub fields: Vec<T>,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdtDecl {
    pub repr: AdtRepr,
    pub variants: Vec<VariantDecl>,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectOpDecl {
    pub name: Sym,
    pub params: Vec<T>,
    pub result: T,
    /// Declared `multi`: its continuation may be resumed more than once.
    pub multi: bool,
    /// Declared `-> Never`: the handled computation unwinds before the
    /// clause runs. Any other operation's clause runs at the perform site,
    /// even when it does not resume.
    pub abort: bool,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectDecl {
    pub ops: Vec<EffectOpDecl>,
}
/// Per-`KtCtx` program global, initialized once per context by calling the
/// zero-parameter definition `init` (in declaration order).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlobalDef {
    pub init: Sym,
    pub ty: T,
}
#[derive(Debug, Clone)]
pub struct Mir {
    pub version: u32,
    pub types: Vec<Ty>,
    pub exprs: Vec<Expr>,
    pub files: Vec<String>,
    pub spans: Vec<SrcSpan>,
    pub defs: BTreeMap<Sym, Def>,
    pub externs: BTreeMap<Sym, ExternDecl>,
    pub imports: BTreeMap<Sym, ImportedDef>,
    /// Nominal ADT / POD / Dual type declarations keyed by type symbol.
    pub adts: BTreeMap<Sym, AdtDecl>,
    /// Algebraic effect operation declarations keyed by effect symbol.
    pub effects: BTreeMap<Sym, EffectDecl>,
    /// `@fbip(0)`-annotated definitions mapped to their uniquely-owned parameter indices.
    pub fbip_defs: BTreeMap<Sym, BTreeSet<usize>>,
    /// `@tco`-annotated definitions (v0.3 guaranteed tail calls).
    pub tco_defs: BTreeSet<Sym>,
    /// Per-`KtCtx` program globals (`M::GetGlobal(idx)` indexes this list).
    pub globals: Vec<GlobalDef>,
    /// Built-in host effects: effect symbol -> per-op (in `effects[sym].ops` order)
    /// runtime fallback used natively when no Ker handler is installed.
    pub host_effects: BTreeMap<Sym, Vec<Option<crate::lir::RtOp>>>,
    /// Effect symbols belonging to `std::Throw` (uncaught `throw` exits 1).
    pub throw_effects: BTreeSet<Sym>,
    /// The prelude's `list::sort` instances, whose body the C emitter
    /// writes itself (a `kt_v6_list_sort` call) from the comparator call
    /// the MIR body carries.
    pub native_list_sorts: BTreeSet<Sym>,
    /// `Check` sites (by `caller` span) that report a specific trap code and
    /// message instead of the generic contract failure (typed traps,
    /// holes, contract kinds).
    pub traps: BTreeMap<SpanId, (crate::lir::TrapCode, String)>,
}
impl Default for Mir {
    fn default() -> Self {
        Self {
            version: 1,
            types: vec![],
            exprs: vec![],
            files: vec![],
            spans: vec![],
            defs: BTreeMap::new(),
            externs: BTreeMap::new(),
            imports: BTreeMap::new(),
            adts: BTreeMap::new(),
            effects: BTreeMap::new(),
            fbip_defs: BTreeMap::new(),
            tco_defs: BTreeSet::new(),
            globals: vec![],
            host_effects: BTreeMap::new(),
            throw_effects: BTreeSet::new(),
            native_list_sorts: BTreeSet::new(),
            traps: BTreeMap::new(),
        }
    }
}
#[derive(Clone, Default)]
struct Scope {
    binders: BTreeMap<Binder, Kind>,
    locals: BTreeSet<Local>,
    loops: BTreeMap<LoopId, usize>,
    prompts: BTreeSet<PromptId>,
    resumptions: BTreeSet<Local>,
}
#[derive(Default)]
struct Deps {
    refs: BTreeSet<Sym>,
    foreign: BTreeSet<Sym>,
}
struct Check<'a> {
    mir: &'a Mir,
    errors: Vec<String>,
    active_t: BTreeSet<T>,
    active_e: BTreeSet<E>,
    seen_t: BTreeSet<T>,
    seen_e: BTreeSet<E>,
}
impl Check<'_> {
    fn err(&mut self, s: impl Into<String>) {
        self.errors.push(s.into());
    }
    fn span(&mut self, s: SpanId) {
        if s.index() >= self.mir.spans.len() {
            self.err(format!("invalid span {s:?}"));
        }
    }
    fn binder(&mut self, b: Binder, k: Kind, s: &Scope) {
        if s.binders.get(&b) != Some(&k) {
            self.err(format!("unbound or wrong-kind binder {b:?}: {k:?}"));
        }
    }
    fn local(&mut self, l: Local, s: &mut Scope) {
        if !s.locals.insert(l) {
            self.err(format!("duplicate local {l:?}"));
        }
    }
    fn fields(&mut self, f: &Fields, s: &Scope) {
        let mut names = BTreeSet::new();
        for (n, t) in &f.0 {
            if !names.insert(n) {
                self.err(format!("duplicate record field {n}"));
            }
            self.ty(*t, s);
        }
        if let Some(b) = f.1 {
            self.binder(b, Kind::RecordRow, s);
        }
    }
    fn args(&mut self, a: &[Arg], s: &Scope) {
        for a in a {
            match a {
                Arg::Type(t) => self.ty(*t, s),
                Arg::Record(f) => self.fields(f, s),
                Arg::Effects(r) => self.row(r, s),
            }
        }
    }
    fn label(&mut self, l: &Label, s: &Scope) {
        self.args(&l.args, s);
    }
    fn row(&mut self, r: &Row, s: &Scope) {
        if r.labels.windows(2).any(|w| w[0] > w[1]) {
            self.err("noncanonical effect multiset");
        }
        for l in &r.labels {
            self.label(l, s);
        }
        if let Some(b) = r.tail {
            self.binder(b, Kind::EffectRow, s);
        }
    }
    fn ty(&mut self, t: T, s: &Scope) {
        let Some(ty) = self.mir.types.get(t.index()) else {
            self.err(format!("invalid type {t:?}"));
            return;
        };
        if !self.active_t.insert(t) {
            self.err(format!("cyclic type arena at {t:?}"));
            return;
        }
        self.seen_t.insert(t);
        match ty {
            Ty::Var(b) => self.binder(*b, Kind::Type, s),
            Ty::App(_, a) => self.args(a, s),
            Ty::Tuple(ts) => {
                for t in ts {
                    self.ty(*t, s);
                }
            }
            Ty::Record(f) => self.fields(f, s),
            Ty::Fn(ts, t, r) => {
                for a in ts {
                    self.ty(*a, s);
                }
                self.ty(*t, s);
                self.row(r, s);
            }
            Ty::Assoc(_, t) => self.ty(*t, s),
            Ty::Cont(a, b, r, p, _) => {
                self.ty(*a, s);
                self.ty(*b, s);
                self.row(r, s);
                if !s.prompts.contains(p) {
                    self.err(format!("out-of-scope prompt {p:?}"));
                }
            }
        }
        self.active_t.remove(&t);
    }
    fn scheme(&mut self, sc: &Scheme) -> Scope {
        let mut s = Scope::default();
        for (b, k) in &sc.binders {
            if s.binders.insert(*b, *k).is_some() {
                self.err(format!("duplicate binder {b:?}"));
            }
        }
        self.ty(sc.ty, &s);
        for b in &sc.bounds {
            match b {
                Bound::Trait(_, t) | Bound::Send(t) | Bound::Data(t) => self.ty(*t, &s),
                Bound::AssocEq(_, a, b) => {
                    self.ty(*a, &s);
                    self.ty(*b, &s);
                }
                Bound::OneShot(r) | Bound::ThreadSafe(r) => self.row(r, &s),
            }
        }
        s
    }
    fn contract(&mut self, c: &Contract, s: &Scope, d: &mut Deps) {
        self.span(c.caller);
        self.span(c.callee);
        self.expr(c.pred, s, d);
    }
    fn pattern(&mut self, p: &Pattern, s: &mut Scope) {
        match p {
            Pattern::Bind(l) => self.local(*l, s),
            Pattern::Construct(_, ps) | Pattern::Tuple(ps) => {
                for p in ps {
                    self.pattern(p, s)
                }
            }
            _ => {}
        }
    }
    fn exprs(&mut self, es: &[E], s: &Scope, d: &mut Deps) {
        for e in es {
            self.expr(*e, s, d);
        }
    }
    fn expr(&mut self, e: E, s: &Scope, d: &mut Deps) {
        let Some(x) = self.mir.exprs.get(e.index()) else {
            self.err(format!("invalid expression {e:?}"));
            return;
        };
        if !self.active_e.insert(e) {
            self.err(format!("cyclic expression arena at {e:?}"));
            return;
        }
        self.seen_e.insert(e);
        self.ty(x.ty, s);
        self.row(&x.row, s);
        self.span(x.span);
        match &x.op {
            M::Lit(Literal::Char(c)) => {
                if char::from_u32(*c).is_none() {
                    self.err(format!("invalid Unicode scalar literal {c:#x}"));
                }
            }
            M::Lit(_) => {}
            M::GetGlobal(idx) => {
                if *idx as usize >= self.mir.globals.len() {
                    self.err(format!("unknown global {idx}"));
                }
            }
            M::Var(l) => {
                if !s.locals.contains(l) {
                    self.err(format!("unbound local {l:?}"));
                }
            }
            M::Ref(sym, a) => {
                self.args(a, s);
                if !self.mir.defs.contains_key(sym) && !self.mir.imports.contains_key(sym) {
                    self.err(format!("unresolved definition {sym:?}"));
                }
                d.refs.insert(sym.clone());
            }
            M::Let(..) => {
                // A let spine is walked iteratively with one growing scope:
                // straight-line code of any length checks in bounded stack
                // and linear time.
                let mir = self.mir;
                let mut ns = s.clone();
                let mut chain = Vec::new();
                let mut cur = e;
                while let M::Let(l, a, b) = &mir.exprs[cur.index()].op {
                    self.expr(*a, &ns, d);
                    self.local(*l, &mut ns);
                    match mir.exprs.get(b.index()) {
                        Some(bx) if matches!(bx.op, M::Let(..)) && !self.active_e.contains(b) => {
                            self.active_e.insert(*b);
                            self.seen_e.insert(*b);
                            self.ty(bx.ty, &ns);
                            self.row(&bx.row, &ns);
                            self.span(bx.span);
                            chain.push(*b);
                            cur = *b;
                        }
                        _ => {
                            self.expr(*b, &ns, d);
                            break;
                        }
                    }
                }
                for c in chain {
                    self.active_e.remove(&c);
                }
            }
            M::Lambda(ls, b) => {
                let mut ns = s.clone();
                ns.loops.clear();
                ns.resumptions.clear();
                for l in ls {
                    self.local(*l, &mut ns);
                }
                self.expr(*b, &ns, d);
            }
            M::Call(f, args) => {
                self.expr(*f, s, d);
                self.exprs(args, s, d);
            }
            M::Prim(_, args) | M::Construct(_, args) => self.exprs(args, s, d),
            M::Field(a, _) => self.expr(*a, s, d),
            M::Match(a, arms) => {
                self.expr(*a, s, d);
                for (p, b) in arms {
                    let mut ns = s.clone();
                    self.pattern(p, &mut ns);
                    self.expr(*b, &ns, d);
                }
            }
            M::Loop(id, bs, b) => {
                let mut ns = s.clone();
                if ns.loops.insert(*id, bs.len()).is_some() {
                    self.err(format!("duplicate active loop {id:?}"));
                }
                for (l, a) in bs {
                    self.expr(*a, s, d);
                    self.local(*l, &mut ns);
                }
                self.expr(*b, &ns, d);
            }
            M::Continue(id, es) => {
                if s.loops.get(id) != Some(&es.len()) {
                    self.err(format!("invalid continue target/arity {id:?}"));
                }
                self.exprs(es, s, d);
            }
            M::Break(id, a) => {
                if !s.loops.contains_key(id) {
                    self.err(format!("invalid break target {id:?}"));
                }
                self.expr(*a, s, d);
            }
            M::Mask(l, _, b) | M::Reindex(l, _, _, b) => {
                self.label(l, s);
                self.expr(*b, s, d);
            }
            M::Perform(l, op_sym, key, args) => {
                self.label(l, s);
                if let Some(k) = key {
                    self.expr(*k, s, d);
                }
                self.exprs(args, s, d);
                if let Some(eff) = self.mir.effects.get(&l.effect) {
                    match eff.ops.iter().find(|op| &op.name == op_sym) {
                        None => {
                            self.err(format!(
                                "unknown effect op {op_sym:?} for effect {:?}",
                                l.effect
                            ));
                        }
                        Some(op_decl) => {
                            if args.len() != op_decl.params.len() {
                                self.err(format!(
                                    "Perform {op_sym:?} argument arity mismatch: got {}, expected {}",
                                    args.len(),
                                    op_decl.params.len()
                                ));
                            } else {
                                for (i, (&ae, &pt)) in args.iter().zip(&op_decl.params).enumerate() {
                                    if let Some(arg_expr) = self.mir.exprs.get(ae.index()) {
                                        if !ty_contains_var(self.mir, pt, 0)
                                            && !ty_eq(self.mir, arg_expr.ty, pt, 0)
                                        {
                                            self.err(format!(
                                                "Perform {op_sym:?} argument {i} type mismatch: got {:?}, expected {pt:?}",
                                                arg_expr.ty
                                            ));
                                        }
                                    }
                                }
                            }
                            if !ty_contains_var(self.mir, op_decl.result, 0)
                                && !ty_eq(self.mir, x.ty, op_decl.result, 0)
                            {
                                self.err(format!(
                                    "Perform {op_sym:?} result type mismatch: got {:?}, expected {:?}",
                                    x.ty, op_decl.result
                                ));
                            }
                        }
                    }
                }
            }
            M::Handle(h) => {
                let mut ns = s.clone();
                if !ns.prompts.insert(h.prompt) {
                    self.err("duplicate active prompt");
                }
                self.label(&h.label, &ns);
                if let Some((l, i)) = h.state {
                    self.expr(i, s, d);
                    self.local(l, &mut ns);
                }
                let mut bs = ns.clone();
                if let Some(key) = h.fresh {
                    self.local(key, &mut bs);
                }
                self.expr(h.body, &bs, d);
                let mut rs = ns.clone();
                self.local(h.ret.0, &mut rs);
                self.expr(h.ret.1, &rs, d);
                if let Some(r) = self.mir.exprs.get(h.ret.1.index()) {
                    self.ty(r.ty, s);
                }
                let eff_decl = self.mir.effects.get(&h.label.effect);
                let mut ops = BTreeSet::new();
                for c in &h.clauses {
                    if !ops.insert(&c.op) {
                        self.err("duplicate handler clause");
                    }
                    if let Some(eff) = eff_decl {
                        match eff.ops.iter().find(|op| op.name == c.op) {
                            None => {
                                self.err(format!(
                                    "unknown handler clause op {:?} for effect {:?}",
                                    c.op, h.label.effect
                                ));
                            }
                            Some(op_decl) => {
                                if c.args.len() != op_decl.params.len() {
                                    self.err(format!(
                                        "handler clause {:?} argument binding arity mismatch: got {}, expected {}",
                                        c.op,
                                        c.args.len(),
                                        op_decl.params.len()
                                    ));
                                }
                            }
                        }
                    }
                    let mut cs = ns.clone();
                    for l in &c.args {
                        self.local(*l, &mut cs);
                    }
                    match (c.shape, c.k) {
                        (ResumeKind::Never, None) => {}
                        (ResumeKind::Never, Some(_)) | (_, None) => {
                            self.err("continuation does not match clause shape")
                        }
                        (_, Some(k)) => {
                            self.local(k, &mut cs);
                            cs.resumptions.insert(k);
                        }
                    }
                    self.expr(c.body, &cs, d);
                    if let Some(r) = self.mir.exprs.get(c.body.index()) {
                        self.ty(r.ty, s);
                    }
                }
                if let Some(f) = h.finally {
                    self.expr(f, &ns, d);
                }
            }
            M::Resume(k, a, b) => {
                if !s.resumptions.contains(k) {
                    self.err(format!("invalid resume local {k:?}"));
                }
                self.expr(*a, s, d);
                if let Some(b) = b {
                    self.expr(*b, s, d);
                }
            }
            M::Check(c) => self.contract(c, s, d),
            M::CallExtern(sym, args) => {
                if !self.mir.externs.contains_key(sym) {
                    self.err(format!("unknown extern {sym:?}"));
                }
                d.foreign.insert(sym.clone());
                self.exprs(args, s, d);
            }
            M::Rt(op, args) => {
                match crate::lir::rt_op_spec(*op) {
                    Some(spec) if spec.params.len() == args.len() => {}
                    Some(_) => self.err(format!("runtime op {op:?} arity mismatch")),
                    None => self.err(format!("ill-formed runtime op {op:?}")),
                }
                self.exprs(args, s, d);
            }
        }
        self.active_e.remove(&e);
    }
}
fn arg_contains_var(mir: &Mir, a: &Arg, depth: usize) -> bool {
    if depth > 64 {
        return false;
    }
    match a {
        Arg::Type(t) => ty_contains_var(mir, *t, depth + 1),
        Arg::Record((fs, tail)) => {
            tail.is_some() || fs.iter().any(|(_, t)| ty_contains_var(mir, *t, depth + 1))
        }
        Arg::Effects(r) => row_contains_var(mir, r, depth + 1),
    }
}
fn row_contains_var(mir: &Mir, r: &Row, depth: usize) -> bool {
    r.tail.is_some()
        || r.labels
            .iter()
            .any(|l| l.args.iter().any(|a| arg_contains_var(mir, a, depth + 1)))
}
fn ty_contains_var(mir: &Mir, t: T, depth: usize) -> bool {
    if depth > 64 {
        return false;
    }
    let Some(ty) = mir.types.get(t.index()) else {
        return false;
    };
    match ty {
        Ty::Var(_) => true,
        Ty::App(_, args) => args.iter().any(|a| arg_contains_var(mir, a, depth + 1)),
        Ty::Tuple(ts) => ts.iter().any(|&x| ty_contains_var(mir, x, depth + 1)),
        Ty::Record((fs, tail)) => {
            tail.is_some() || fs.iter().any(|(_, x)| ty_contains_var(mir, *x, depth + 1))
        }
        Ty::Fn(ps, r, eff) => {
            ps.iter().any(|&x| ty_contains_var(mir, x, depth + 1))
                || ty_contains_var(mir, *r, depth + 1)
                || row_contains_var(mir, eff, depth + 1)
        }
        Ty::Assoc(_, x) => ty_contains_var(mir, *x, depth + 1),
        Ty::Cont(a, b, r, _, _) => {
            ty_contains_var(mir, *a, depth + 1)
                || ty_contains_var(mir, *b, depth + 1)
                || row_contains_var(mir, r, depth + 1)
        }
    }
}
fn collect_arg_binders(mir: &Mir, a: &Arg, scope: &mut Scope, depth: usize) {
    if depth > 64 {
        return;
    }
    match a {
        Arg::Type(t) => collect_ty_binders(mir, *t, scope, depth + 1),
        Arg::Record((fs, tail)) => {
            if let Some(b) = tail {
                scope.binders.entry(*b).or_insert(Kind::RecordRow);
            }
            for (_, t) in fs {
                collect_ty_binders(mir, *t, scope, depth + 1);
            }
        }
        Arg::Effects(r) => collect_row_binders(mir, r, scope, depth + 1),
    }
}
fn collect_row_binders(mir: &Mir, r: &Row, scope: &mut Scope, depth: usize) {
    if let Some(b) = r.tail {
        scope.binders.entry(b).or_insert(Kind::EffectRow);
    }
    for l in &r.labels {
        for a in &l.args {
            collect_arg_binders(mir, a, scope, depth + 1);
        }
    }
}
fn collect_ty_binders(mir: &Mir, t: T, scope: &mut Scope, depth: usize) {
    if depth > 64 {
        return;
    }
    let Some(ty) = mir.types.get(t.index()) else {
        return;
    };
    match ty {
        Ty::Var(b) => {
            scope.binders.entry(*b).or_insert(Kind::Type);
        }
        Ty::App(_, args) => {
            for a in args {
                collect_arg_binders(mir, a, scope, depth + 1);
            }
        }
        Ty::Tuple(ts) => {
            for &x in ts {
                collect_ty_binders(mir, x, scope, depth + 1);
            }
        }
        Ty::Record((fs, tail)) => {
            if let Some(b) = tail {
                scope.binders.entry(*b).or_insert(Kind::RecordRow);
            }
            for (_, x) in fs {
                collect_ty_binders(mir, *x, scope, depth + 1);
            }
        }
        Ty::Fn(ps, r, eff) => {
            for &x in ps {
                collect_ty_binders(mir, x, scope, depth + 1);
            }
            collect_ty_binders(mir, *r, scope, depth + 1);
            collect_row_binders(mir, eff, scope, depth + 1);
        }
        Ty::Assoc(_, x) => collect_ty_binders(mir, *x, scope, depth + 1),
        Ty::Cont(a, b, r, _, _) => {
            collect_ty_binders(mir, *a, scope, depth + 1);
            collect_ty_binders(mir, *b, scope, depth + 1);
            collect_row_binders(mir, r, scope, depth + 1);
        }
    }
}
fn arg_eq(mir: &Mir, a: &Arg, b: &Arg, depth: usize) -> bool {
    if depth > 64 {
        return false;
    }
    match (a, b) {
        (Arg::Type(x), Arg::Type(y)) => ty_eq(mir, *x, *y, depth + 1),
        (Arg::Record((f1, r1)), Arg::Record((f2, r2))) => {
            r1 == r2
                && f1.len() == f2.len()
                && f1
                    .iter()
                    .zip(f2)
                    .all(|((n1, x), (n2, y))| n1 == n2 && ty_eq(mir, *x, *y, depth + 1))
        }
        (Arg::Effects(r1), Arg::Effects(r2)) => row_eq(mir, r1, r2, depth + 1),
        _ => false,
    }
}
fn label_eq(mir: &Mir, a: &Label, b: &Label, depth: usize) -> bool {
    a.effect == b.effect
        && a.args.len() == b.args.len()
        && a.args
            .iter()
            .zip(&b.args)
            .all(|(x, y)| arg_eq(mir, x, y, depth + 1))
}
fn row_eq(mir: &Mir, a: &Row, b: &Row, depth: usize) -> bool {
    a.tail == b.tail
        && a.labels.len() == b.labels.len()
        && a.labels
            .iter()
            .zip(&b.labels)
            .all(|(x, y)| label_eq(mir, x, y, depth + 1))
}
fn ty_eq(mir: &Mir, a: T, b: T, depth: usize) -> bool {
    if a == b {
        return true;
    }
    if depth > 64 {
        return false;
    }
    let (Some(ta), Some(tb)) = (mir.types.get(a.index()), mir.types.get(b.index())) else {
        return false;
    };
    match (ta, tb) {
        (Ty::Var(x), Ty::Var(y)) => x == y,
        (Ty::App(s1, a1), Ty::App(s2, a2)) => {
            s1 == s2
                && a1.len() == a2.len()
                && a1
                    .iter()
                    .zip(a2)
                    .all(|(x, y)| arg_eq(mir, x, y, depth + 1))
        }
        (Ty::Tuple(t1), Ty::Tuple(t2)) => {
            t1.len() == t2.len()
                && t1
                    .iter()
                    .zip(t2)
                    .all(|(&x, &y)| ty_eq(mir, x, y, depth + 1))
        }
        (Ty::Record((f1, r1)), Ty::Record((f2, r2))) => {
            r1 == r2
                && f1.len() == f2.len()
                && f1
                    .iter()
                    .zip(f2)
                    .all(|((n1, x), (n2, y))| n1 == n2 && ty_eq(mir, *x, *y, depth + 1))
        }
        (Ty::Fn(p1, r1, e1), Ty::Fn(p2, r2, e2)) => {
            row_eq(mir, e1, e2, depth + 1)
                && p1.len() == p2.len()
                && p1
                    .iter()
                    .zip(p2)
                    .all(|(&x, &y)| ty_eq(mir, x, y, depth + 1))
                && ty_eq(mir, *r1, *r2, depth + 1)
        }
        (Ty::Assoc(s1, x), Ty::Assoc(s2, y)) => s1 == s2 && ty_eq(mir, *x, *y, depth + 1),
        (Ty::Cont(a1, b1, r1, p1, k1), Ty::Cont(a2, b2, r2, p2, k2)) => {
            row_eq(mir, r1, r2, depth + 1)
                && p1 == p2
                && k1 == k2
                && ty_eq(mir, *a1, *a2, depth + 1)
                && ty_eq(mir, *b1, *b2, depth + 1)
        }
        _ => false,
    }
}
pub fn verify_mir(mir: &Mir) -> Result<(), Vec<String>> {
    let mut c = Check {
        mir,
        errors: vec![],
        active_t: BTreeSet::new(),
        active_e: BTreeSet::new(),
        seen_t: BTreeSet::new(),
        seen_e: BTreeSet::new(),
    };
    if mir.version != 1 {
        c.err("unsupported Mir version");
    }
    for s in &mir.spans {
        if s.file.index() >= mir.files.len() || s.start_byte > s.end_byte {
            c.err(format!("invalid source span {s:?}"));
        }
    }
    for (sym, x) in &mir.externs {
        if sym != &x.id {
            c.err("extern identity mismatch");
        }
        if mir.defs.contains_key(sym) {
            c.err("definition/extern identity collision");
        }
        c.scheme(&x.sig);
    }
    for (sym, import) in &mir.imports {
        if mir.defs.contains_key(sym) || mir.externs.contains_key(sym) {
            c.err("import identity collision");
        }
        c.scheme(&import.sig);
        for foreign in import.executed_foreign.iter().chain(&import.latent_foreign) {
            if !mir.externs.contains_key(foreign) {
                c.err("import audit symbol lacks extern declaration");
            }
        }
    }
    let empty_scope = Scope::default();
    let mut ctor_names = BTreeSet::new();
    for (adt_sym, adt) in &mir.adts {
        if adt.variants.is_empty() {
            c.err(format!("empty ADT declaration {adt_sym:?}"));
        }
        let mut tags = BTreeSet::new();
        for v in &adt.variants {
            if !tags.insert(v.tag) {
                c.err(format!("duplicate variant tag {} in {adt_sym:?}", v.tag));
            }
            if !ctor_names.insert(&v.name) {
                c.err(format!("duplicate constructor symbol {:?}", v.name));
            }
            for &ft in &v.fields {
                c.ty(ft, &empty_scope);
            }
        }
        if adt.repr == AdtRepr::Dual && (adt.variants.len() != 1 || adt.variants[0].fields.len() != 2) {
            c.err(format!("Dual ADT {adt_sym:?} must have 1 variant with 2 fields"));
        }
    }
    for (eff_sym, eff) in &mir.effects {
        let mut eff_scope = Scope::default();
        for op in &eff.ops {
            for &pt in &op.params {
                collect_ty_binders(mir, pt, &mut eff_scope, 0);
            }
            collect_ty_binders(mir, op.result, &mut eff_scope, 0);
        }
        let mut op_names = BTreeSet::new();
        for op in &eff.ops {
            if !op_names.insert(&op.name) {
                c.err(format!("duplicate effect op {:?} in {eff_sym:?}", op.name));
            }
            for &pt in &op.params {
                c.ty(pt, &eff_scope);
            }
            c.ty(op.result, &eff_scope);
        }
    }
    for (sym, uniq) in &mir.fbip_defs {
        match mir.defs.get(sym) {
            None => c.err(format!("fbip annotation for unknown def {sym:?}")),
            Some(def) => {
                for &idx in uniq {
                    if idx >= def.params.len() {
                        c.err(format!("fbip unique param {idx} out of range for {sym:?}"));
                    }
                }
            }
        }
    }
    for (eff_sym, ops) in &mir.host_effects {
        match mir.effects.get(eff_sym) {
            None => c.err(format!("host effect table for unknown effect {eff_sym:?}")),
            Some(eff) if eff.ops.len() != ops.len() => {
                c.err(format!("host effect table for {eff_sym:?} must cover every op"))
            }
            Some(_) => {}
        }
        for op in ops.iter().flatten() {
            if crate::lir::rt_op_spec(*op).is_none() {
                c.err(format!("ill-formed host effect op {op:?}"));
            }
        }
    }
    for (gi, g) in mir.globals.iter().enumerate() {
        match mir.defs.get(&g.init) {
            None => c.err(format!("global {gi} init {:?} is not a definition", g.init)),
            Some(def) if !def.params.is_empty() => {
                c.err(format!("global {gi} init {:?} must take no parameters", g.init))
            }
            Some(_) => {}
        }
        c.ty(g.ty, &empty_scope);
    }
    let mut deps = BTreeMap::new();
    for (sym, def) in &mir.defs {
        let mut s = c.scheme(&def.sig);
        let mut d = Deps::default();
        for l in &def.params {
            c.local(*l, &mut s);
        }
        c.expr(def.body, &s, &mut d);
        for k in &def.contracts {
            c.contract(k, &s, &mut d);
        }
        deps.insert(sym.clone(), d);
    }
    // Unreachable arena entries have no lexical context. Reject instead of accepting unvalidated garbage.
    if c.seen_e.len() != mir.exprs.len() {
        c.err("unreferenced expression arena entries");
    }
    if c.seen_t.len() != mir.types.len() {
        c.err("unreferenced type arena entries");
    }
    let mut closure: BTreeMap<_, _> = deps
        .iter()
        .map(|(s, d)| (s.clone(), d.foreign.clone()))
        .collect();
    for (sym, import) in &mir.imports {
        closure.insert(
            sym.clone(),
            import
                .executed_foreign
                .union(&import.latent_foreign)
                .cloned()
                .collect(),
        );
    }
    loop {
        let old = closure.clone();
        for (sym, d) in &deps {
            for r in &d.refs {
                if let Some(f) = old.get(r) {
                    closure.get_mut(sym).unwrap().extend(f.iter().cloned());
                }
            }
        }
        if old == closure {
            break;
        }
    }
    for (sym, def) in &mir.defs {
        if closure[sym] != def.foreign {
            c.err(format!("foreign transitive closure mismatch for {sym:?}"));
        }
    }
    if c.errors.is_empty() {
        Ok(())
    } else {
        Err(c.errors)
    }
}
