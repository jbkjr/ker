//! The output of name resolution: per-entity tables, module scopes, the
//! dependency graph, and the lookups and "did you mean" helpers over them.

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::ast::*;
use crate::diag::Diagnostic;
use crate::ids::*;
use crate::lexer::Comment;
use crate::span::{SourceId, Span};
use crate::types::{Kind, Ty, TyCon};

use super::STD_MODULE;

/// One parsed source file with its module path.
#[derive(Clone, Debug)]
pub struct LoadedModule {
    pub path: Vec<String>,
    pub origin: Origin,
    pub source: SourceId,
    pub ast: Module,
    pub comments: Vec<Comment>,
    /// The other modules this module's own `use`s and qualified paths name
    /// (indices into the loaded modules).
    pub named: HashSet<usize>,
}

/// Where a loaded module comes from, as its loader says.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Origin {
    /// The package that owns the module: `None` for files outside any
    /// package, `"std"` for the standard library.
    pub package: Option<String>,
    /// The module is part of a dependency, loaded from its compiled interface.
    pub is_dep: bool,
}

impl LoadedModule {
    pub fn is_std(&self) -> bool {
        self.path.len() == 1 && self.path[0] == STD_MODULE
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DefKind {
    Fn,
    Let,
    Type,
    Alias,
    Effect,
    Trait,
    Impl,
    ImplMethod,
    Test,
    Prop,
}

impl DefKind {
    pub fn as_str(self) -> &'static str {
        match self {
            DefKind::Fn => "fn",
            DefKind::Let => "let",
            DefKind::Type => "type",
            DefKind::Alias => "alias",
            DefKind::Effect => "effect",
            DefKind::Trait => "trait",
            DefKind::Impl => "impl",
            DefKind::ImplMethod => "method",
            DefKind::Test => "test",
            DefKind::Prop => "prop",
        }
    }

    pub fn is_value(self) -> bool {
        matches!(self, DefKind::Fn | DefKind::Let | DefKind::ImplMethod | DefKind::Test | DefKind::Prop)
    }
}

#[derive(Clone, Debug)]
pub struct DefInfo {
    pub id: DefId,
    pub kind: DefKind,
    /// Short name (`insert`, `Tree`, `Num[Dual].add`, test name).
    pub name: String,
    /// Canonical name, module-qualified for non-entry modules (`std::map`).
    pub qualified: String,
    pub module: usize,
    pub source: SourceId,
    pub item: usize,
    pub method: Option<usize>,
    pub span: Span,
    pub vis: Visibility,
    pub is_pub: bool,
    pub is_std: bool,
    pub type_id: Option<TypeId>,
    pub effect_id: Option<EffectId>,
    pub trait_id: Option<TraitId>,
    pub impl_id: Option<ImplId>,
    pub alias_id: Option<AliasId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BuiltinType {
    Int,
    Float,
    I8,
    I16,
    I32,
    F32,
    U8,
    U16,
    U32,
    U64,
    Char,
    Bytes,
    Never,
    Bool,
    String,
    Unit,
    Array,
    /// v0.8 `Tensor[t, s]`, `Fin[n]`, `BF16`, `F16`.
    Tensor,
    Fin,
    BF16,
    F16,
}

#[derive(Clone, Debug)]
pub struct TypeInfo {
    pub id: TypeId,
    pub def: Option<DefId>,
    pub name: String,
    pub params: Vec<String>,
    /// Kind of each parameter, inferred from its uses in the fields.
    pub param_kinds: Vec<Kind>,
    /// Declared with `struct` (one constructor named like the type).
    pub is_struct: bool,
    pub ctors: Vec<CtorId>,
    pub opaque: bool,
    pub module: usize,
    pub builtin: Option<BuiltinType>,
    /// Trait names written in `derive(...)` (last path segment).
    pub derives: Vec<String>,
    /// v1.2: a foreign handle type (`type T drop f` in `extern "C"`): the
    /// C drop function. It has no constructors and no structural traits,
    /// and is neither `Send` nor `Data`.
    pub foreign: Option<String>,
}

#[derive(Clone, Debug)]
pub struct CtorInfo {
    pub id: CtorId,
    pub type_id: TypeId,
    pub tag: u32,
    pub name: String,
    pub fields: Vec<TypeExpr>,
    /// Field names of a `struct` or a named-field variant.
    pub field_names: Option<Vec<String>>,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct EffectInfo {
    pub id: EffectId,
    pub def: Option<DefId>,
    pub name: String,
    /// Row label (unique): plain name for std/entry, qualified otherwise,
    /// with a `#id` suffix when that would collide with another effect's.
    pub label: String,
    pub params: Vec<String>,
    pub param_kinds: Vec<Kind>,
    pub ops: Vec<OpId>,
    pub is_div: bool,
    /// Built-in host effect (`Stdout`, `Stderr`, `Stdin`, `ReadFS`, `WriteFS`,
    /// `Clock`, `Rand`, `RuntimeStats`).
    pub host: bool,
    /// `cap effect`: only used instanced (`ReadDir@s`), handled by `as h`.
    pub is_cap: bool,
    /// Capability metadata for `ThreadSafe[e]`: may this effect be
    /// performed from another thread? Host effects carry explicit metadata;
    /// user effects and capability handles are thread-affine.
    pub thread_safe: bool,
    pub module: usize,
}

#[derive(Clone, Debug)]
pub struct OpInfo {
    pub id: OpId,
    pub effect: EffectId,
    pub index: u32,
    pub name: String,
    pub sig: OpSig,
    /// The operation's kind: its `ctl`/`multi` modifier, else abortive when
    /// its result type resolves to the built-in `Never`, else call-like.
    /// Decided once scopes are built (`resolve_op_kinds`).
    pub kind: OpMod,
}

#[derive(Clone, Debug)]
pub struct TraitInfo {
    pub id: TraitId,
    pub def: Option<DefId>,
    pub name: String,
    pub param: String,
    pub methods: Vec<OpSig>,
    /// `Eq`, `Ord`, `Show`: built in and derived structurally.
    pub structural: bool,
    pub param_kinds: Vec<Kind>,
    /// A built-in kind-general predicate (`OneShot`, `ThreadSafe`, `Send`,
    /// `Data`) rather than an ordinary trait.
    pub builtin_pred: Option<BuiltinPred>,
    pub module: usize,
    /// `trait IndexSet[c] : Index[c]` (resolved after scopes are built).
    pub supertraits: Vec<TraitId>,
    /// Associated type names (`type Item`).
    pub assoc_types: Vec<String>,
}

/// What crosses one `with` continuation (Fable Twist B): `var`s mutated
/// inside the continuation but declared outside it, and control transfers
/// (`break`, `continue`, `return`) that leave it. Wave 3 elaborates these to
/// a scoped tail `State@s` and a scoped `abort`; a `with` with nothing
/// crossing stays on the pure SSA fast path.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WithCrossing {
    pub vars: Vec<NodeId>,
    pub breaks: bool,
    pub continues: bool,
    pub returns: bool,
}

/// The built-in kind-general predicates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BuiltinPred {
    OneShot,
    ThreadSafe,
    Pure,
    Send,
    Data,
}

/// `alias Console = {Stdout, Stderr, Stdin}`.
#[derive(Clone, Debug)]
pub struct RowAliasInfo {
    pub id: RowAliasId,
    pub name: String,
    pub params: Vec<String>,
    /// Set by kind inference (`checks::infer_param_kinds`).
    pub param_kinds: Vec<Kind>,
    pub row: RowExpr,
    pub module: usize,
    pub source: SourceId,
    pub name_span: Span,
}

#[derive(Clone, Debug)]
pub struct ImplInfo {
    pub id: ImplId,
    pub def: DefId,
    pub trait_id: Option<TraitId>,
    pub module: usize,
    /// Method name → method def, in source order.
    pub methods: Vec<(String, DefId)>,
}

#[derive(Clone, Debug)]
pub struct AliasInfo {
    pub id: AliasId,
    pub def: DefId,
    pub name: String,
    pub params: Vec<String>,
    pub param_kinds: Vec<Kind>,
    pub ty: TypeExpr,
    pub module: usize,
}

/// A compiler-provided first-order function.
#[derive(Clone, Debug)]
pub struct BuiltinFn {
    pub id: BuiltinId,
    pub name: &'static str,
    /// `Some("str")` for `str::len` and friends.
    pub module: Option<&'static str>,
    pub sig: &'static str,
    pub bounds: &'static [(&'static str, &'static str)],
    pub doc: &'static str,
}

/// A callee's parameters in order: each name, and the hidden function
/// computing its default value, if it has one.
pub type ParamSig = Vec<(String, Option<DefId>)>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ValueRef {
    Def(DefId),
    Ctor(CtorId),
    Op(OpId),
    Method(TraitId, u32),
    Builtin(BuiltinId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TypeRef {
    Type(TypeId),
    Alias(AliasId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ModRef {
    Module(usize),
    /// A `std` sub-module (`dict`, `array`, `fs`, ...): index into
    /// [`Resolved::std_subs`].
    StdSub(u32),
}

#[derive(Clone, Debug, Default)]
pub struct ModScope {
    pub values: HashMap<String, ValueRef>,
    pub types: HashMap<String, TypeRef>,
    pub effects: HashMap<String, EffectId>,
    pub traits: HashMap<String, TraitId>,
    pub modules: HashMap<String, ModRef>,
    /// Row aliases (they share the effect-label namespace).
    pub rows: HashMap<String, RowAliasId>,
}

/// What a name in one of a scope's namespaces refers to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binding {
    Value(ValueRef),
    Type(TypeRef),
    Effect(EffectId),
    /// A row alias: it shares the effect-label namespace.
    Row(RowAliasId),
    Trait(TraitId),
    Module(ModRef),
}

impl ModScope {
    /// What `name` refers to in the namespace of `b`.
    pub(super) fn get(&self, name: &str, b: Binding) -> Option<Binding> {
        match b {
            Binding::Value(_) => self.values.get(name).copied().map(Binding::Value),
            Binding::Type(_) => self.types.get(name).copied().map(Binding::Type),
            Binding::Effect(_) | Binding::Row(_) => self.effects.get(name).copied().map(Binding::Effect).or_else(|| self.rows.get(name).copied().map(Binding::Row)),
            Binding::Trait(_) => self.traits.get(name).copied().map(Binding::Trait),
            Binding::Module(_) => self.modules.get(name).copied().map(Binding::Module),
        }
    }

    /// Bind `name` to `b`, replacing what that namespace held.
    pub(super) fn insert(&mut self, name: &str, b: Binding) {
        let name = name.to_string();
        match b {
            Binding::Value(v) => drop(self.values.insert(name, v)),
            Binding::Type(t) => drop(self.types.insert(name, t)),
            Binding::Effect(e) => {
                self.rows.remove(&name);
                self.effects.insert(name, e);
            }
            Binding::Row(a) => {
                self.effects.remove(&name);
                self.rows.insert(name, a);
            }
            Binding::Trait(t) => drop(self.traits.insert(name, t)),
            Binding::Module(mr) => drop(self.modules.insert(name, mr)),
        }
    }

    /// Everything `name` refers to, one binding per namespace.
    pub(super) fn named(&self, name: &str) -> Vec<Binding> {
        let mut out = Vec::new();
        out.extend(self.values.get(name).copied().map(Binding::Value));
        out.extend(self.types.get(name).copied().map(Binding::Type));
        out.extend(self.effects.get(name).copied().map(Binding::Effect));
        out.extend(self.rows.get(name).copied().map(Binding::Row));
        out.extend(self.traits.get(name).copied().map(Binding::Trait));
        out.extend(self.modules.get(name).copied().map(Binding::Module));
        out
    }

    /// Add `other`'s names, which shadow existing ones.
    pub(super) fn absorb(&mut self, other: &ModScope) {
        let all = other.values.iter().map(|(k, v)| (k, Binding::Value(*v)))
            .chain(other.types.iter().map(|(k, v)| (k, Binding::Type(*v))))
            .chain(other.effects.iter().map(|(k, v)| (k, Binding::Effect(*v))))
            .chain(other.rows.iter().map(|(k, v)| (k, Binding::Row(*v))))
            .chain(other.traits.iter().map(|(k, v)| (k, Binding::Trait(*v))))
            .chain(other.modules.iter().map(|(k, v)| (k, Binding::Module(*v))));
        for (k, b) in all {
            self.insert(k, b);
        }
    }
}

/// Why `name` of module `module` is out of reach from another package.
pub(super) fn pkg_private(name: &str, module: &str) -> String {
    format!("`{}` in `{}` is `pub(pkg)`: only modules of its own package can use it.", name, module)
}

/// What a path is used as, where it stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// A variable, a function or a constructor.
    Value,
    Type,
}

impl Role {
    fn of(self, scope: &ModScope, name: &str) -> Option<Binding> {
        match self {
            Role::Value => scope.values.get(name).copied().map(Binding::Value),
            Role::Type => scope.types.get(name).copied().map(Binding::Type),
        }
    }
}

/// Why a transcript cannot record an operation.
pub enum Unrecordable {
    /// It does not resume exactly once (an abortive or `multi` one).
    NotOnce(OpId),
    /// Its transcript constructor has the name of an earlier operation's
    /// (`get_x` and `getX` are both `GetX`).
    SameName(OpId, OpId, String),
}

/// What a name occurrence refers to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Res {
    Local(LocalId),
    Value(ValueRef),
}

/// A trait dispatch proved by a given: a bound of the enclosing signature
/// (or a trait default's own trait), so the impl it runs is the caller's
/// choice.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PolyDispatch {
    pub tr: TraitId,
    /// The one method it calls (`None`: any, for a bound a callee needs).
    pub only: Option<String>,
    /// The trait method the use calls through it, of whichever trait
    /// declares it (a supertrait's method through a subtrait's bound, the
    /// `display` of a `Display` bound); `None` when it passes the whole
    /// dictionary on.
    pub method: Option<(TraitId, u32)>,
    /// The type it was proved for: the callable whose scheme binds its
    /// variables chooses the impl (its callers do).
    pub ty: crate::types::Ty,
    /// It is the use's own goal, so the method it calls is called with the
    /// use's operands, not with parts of them or through another impl.
    pub root: bool,
}

/// Where in an expression a trait dispatch happens: the expression itself,
/// its formatting as a string-interpolation part, or the indexed assignment
/// whose index it is. One expression can be all three (`a[b[i]] += 1`,
/// `"{x == y}"`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UseAt {
    Expr,
    Interp,
    Place,
}

/// The impl methods one use may run through trait dispatch.
#[derive(Clone, Debug, Default)]
pub struct DispatchUse {
    /// The impl method a method use (or operator) selects: calling the
    /// expression calls this method directly with the call's arguments.
    pub direct: Option<DefId>,
    /// The impl methods the use runs only through built-in structural
    /// instances (`Eq`, `Ord`, `Show`, `Display` on arrays, tuples, records
    /// and derived data types, nested), on parts of its operands: each call
    /// is given, in each position, a part of the use's operand in that
    /// position.
    pub parts: Vec<DefId>,
    /// Every impl method the use may run: `direct`, `parts`, whatever the selected
    /// impls' bounds or a generic callee's bounds select, and what the
    /// inherited default methods among them run.
    pub all: Vec<DefId>,
    /// Trait dispatches whose receiver/target type is still polymorphic at
    /// this site.
    pub poly: Vec<PolyDispatch>,
    /// The impl methods the use runs only as a dictionary it passes to a
    /// generic callee for a bound, at that bound's own type: the callee's
    /// calls of the bound's method run them with what it calls it with.
    pub dict_root: Vec<DefId>,
    /// The impl methods the use runs only inside a built-in structural
    /// instance it passes to a generic callee for a bound: the callee's
    /// calls of the bound's method run them on parts of what it calls it
    /// with, each in its position.
    pub dict_parts: Vec<DefId>,
    /// The impl methods the use runs only as the instance a dictionary it
    /// passes to a generic callee for a bound shows parts with (`Show`, for
    /// a `Display` bound answered by a `Display` impl): the callee's
    /// built-in structural instances on values holding ones of the bound's
    /// type run them on those, as the callee's summary of such uses says.
    pub dict_shown: Vec<DefId>,
    /// The inherited trait default methods the use may run, by the impl
    /// that inherits each: `(impl, trait, method index)`.
    pub defaults: Vec<(ImplId, TraitId, u32)>,
    /// The `derive(Ix)` enums with an invariant that are among the index
    /// sets the code it runs may list (`Ix`): listing one makes its values.
    pub lists: Vec<TypeId>,
}

impl Resolved {
    /// The dispatch of the use at `id`, at `at`.
    pub fn dispatch_at(&self, id: NodeId, at: UseAt) -> Option<&DispatchUse> {
        self.dispatch_uses.get(&(id, at))
    }

    /// The dispatch of expression `id` itself.
    pub fn dispatch(&self, id: NodeId) -> Option<&DispatchUse> {
        self.dispatch_at(id, UseAt::Expr)
    }
}

/// Direct dependency edges between top-level definitions plus SCCs.
///
/// A function owns the hidden functions computing its default arguments:
/// they are among its dependencies, but only a call that omits the argument
/// runs one, so they take no part in deciding what is recursive.
#[derive(Clone, Debug, Default)]
pub struct DepGraph {
    /// Sorted, deduplicated direct dependencies of each def: what it calls
    /// and the defaults it owns.
    pub edges: Vec<Vec<DefId>>,
    /// What each def calls or uses; the SCCs are built from these alone.
    pub calls: Vec<Vec<DefId>>,
    /// Strongly connected components of `calls` in dependency order
    /// (dependencies first).
    pub sccs: Vec<Vec<DefId>>,
    pub scc_of: Vec<usize>,
}

impl DepGraph {
    pub fn new(calls: Vec<BTreeSet<DefId>>) -> DepGraph {
        let n = calls.len();
        DepGraph::with_owned(calls, vec![BTreeSet::new(); n])
    }

    /// The graph of `calls`, with `owned` added to each def's dependencies.
    pub fn with_owned(calls: Vec<BTreeSet<DefId>>, owned: Vec<BTreeSet<DefId>>) -> DepGraph {
        let deps: Vec<Vec<DefId>> = calls.iter().zip(owned).map(|(c, mut o)| {
            o.extend(c.iter().copied());
            o.into_iter().collect()
        }).collect();
        let calls: Vec<Vec<DefId>> = calls.into_iter().map(|s| s.into_iter().collect()).collect();
        let index: Vec<Vec<usize>> = calls.iter().map(|c| c.iter().map(|d| d.index()).collect()).collect();
        let sccs: Vec<Vec<DefId>> = strongly_connected(&index).into_iter().map(|c| c.into_iter().map(|i| DefId(i as u32)).collect()).collect();
        let mut scc_of = vec![0; calls.len()];
        for (i, c) in sccs.iter().enumerate() {
            for d in c {
                scc_of[d.index()] = i;
            }
        }
        DepGraph { edges: deps, calls, sccs, scc_of }
    }

    pub fn deps(&self, d: DefId) -> &[DefId] {
        &self.edges[d.index()]
    }

    pub fn calls(&self, d: DefId) -> &[DefId] {
        &self.calls[d.index()]
    }

    /// All definitions reachable from `d` (excluding `d` unless recursive).
    pub fn transitive(&self, d: DefId) -> BTreeSet<DefId> {
        let mut seen = BTreeSet::new();
        let mut work: Vec<DefId> = self.deps(d).to_vec();
        while let Some(x) = work.pop() {
            if seen.insert(x) {
                work.extend(self.deps(x).iter().copied());
            }
        }
        seen
    }

    pub fn is_recursive(&self, d: DefId) -> bool {
        self.sccs[self.scc_of[d.index()]].len() > 1 || self.calls(d).contains(&d)
    }

    pub fn scc(&self, d: DefId) -> &[DefId] {
        &self.sccs[self.scc_of[d.index()]]
    }
}

/// The strongly connected components of a graph over `0..edges.len()`, in
/// dependency order (dependencies first), each sorted (Tarjan's algorithm,
/// iterative).
pub fn strongly_connected(edges: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let n = edges.len();
    let mut index = vec![usize::MAX; n];
    let mut low = vec![0usize; n];
    let mut on_stack = vec![false; n];
    let mut stack = Vec::new();
    let mut sccs = Vec::new();
    let mut next = 0;
    for root in 0..n {
        if index[root] != usize::MAX {
            continue;
        }
        let mut work: Vec<(usize, usize)> = vec![(root, 0)];
        index[root] = next;
        low[root] = next;
        next += 1;
        stack.push(root);
        on_stack[root] = true;
        while let Some(&mut (v, ref mut ei)) = work.last_mut() {
            if *ei < edges[v].len() {
                let w = edges[v][*ei];
                *ei += 1;
                if index[w] == usize::MAX {
                    index[w] = next;
                    low[w] = next;
                    next += 1;
                    stack.push(w);
                    on_stack[w] = true;
                    work.push((w, 0));
                } else if on_stack[w] {
                    low[v] = low[v].min(index[w]);
                }
            } else {
                work.pop();
                if let Some(&(parent, _)) = work.last() {
                    low[parent] = low[parent].min(low[v]);
                }
                if low[v] == index[v] {
                    let mut comp = Vec::new();
                    loop {
                        let w = stack.pop().unwrap();
                        on_stack[w] = false;
                        comp.push(w);
                        if w == v {
                            break;
                        }
                    }
                    comp.sort();
                    sccs.push(comp);
                }
            }
        }
    }
    sccs
}

/// One law of a trait (per `impl`) or of an effect (per `test laws` binding)
/// and how it is verified (v0.4 L1). `ker audit` reports these.
#[derive(Clone, Debug)]
pub struct LawRecord {
    /// `"trait"` or `"effect"`.
    pub kind: &'static str,
    pub owner: String,
    /// The impl type (`Int`) or `State[Int] for run_state`.
    pub instance: String,
    pub law: String,
    pub status: LawStatus,
    pub module: usize,
    pub source: SourceId,
    /// The `impl` or `test laws` declaration.
    pub span: Span,
    /// The generated property (`ker test` name) when the status is `Tested`.
    pub test_name: Option<String>,
    /// An effect law's opt-out from comparing handler state, as written
    /// (`without state`, `by obs`); empty when state is compared.
    pub observe: String,
}

/// Whose word makes a function `total` ([`Resolved::must_finish`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MustFinish {
    /// Its own: it is written `total`, which it may drop.
    Written,
    /// Its trait's, which declares the method it implements `total`: every
    /// impl is held to that, whatever it writes itself.
    ByTrait(TraitId),
}

/// Output of name resolution.
#[derive(Debug, Default)]
pub struct Resolved {
    pub modules: Vec<LoadedModule>,
    pub defs: Vec<DefInfo>,
    pub types: Vec<TypeInfo>,
    pub ctors: Vec<CtorInfo>,
    pub effects: Vec<EffectInfo>,
    pub ops: Vec<OpInfo>,
    pub traits: Vec<TraitInfo>,
    pub impls: Vec<ImplInfo>,
    /// Impl methods (by their declaration's id) whose trait declares the
    /// method `total`; read through [`Resolved::must_finish`].
    pub(super) total_by_trait: HashMap<NodeId, TraitId>,
    pub aliases: Vec<AliasInfo>,
    pub row_aliases: Vec<RowAliasInfo>,
    pub builtins: Vec<BuiltinFn>,
    /// Effective scope of each module.
    pub scopes: Vec<ModScope>,
    /// Public (`pub`) exports of each module, visible across packages.
    pub exports: Vec<ModScope>,
    /// Package-visible (`pub` and `pub(pkg)`) exports of each module, visible
    /// to sibling modules in the same package.
    pub pkg_exports: Vec<ModScope>,
    /// Var/Ctor expression id → meaning.
    pub res: HashMap<NodeId, Res>,
    /// Constructor pattern id → constructor (also named-field patterns).
    pub pat_ctor: HashMap<NodeId, CtorId>,
    /// Struct / named-variant literal expression id → constructor.
    pub struct_ctor: HashMap<NodeId, CtorId>,
    /// Handler clause (by its `resume_id`) → operation.
    pub clause_op: HashMap<NodeId, OpId>,
    /// `resume(...)` expression → binder of the enclosing clause's `resume`.
    pub resume_of: HashMap<NodeId, NodeId>,
    /// `result` expression → binder in the enclosing `ensures`.
    pub result_of: HashMap<NodeId, NodeId>,
    /// Binder id → source name.
    pub binders: HashMap<NodeId, String>,
    /// Local `fn` binder → its declaration's source (for totality).
    pub local_fns: HashMap<NodeId, DefId>,
    pub graph: DepGraph,
    /// The call graph after type checking, by callable unit (empty before).
    pub callables: super::CallGraph,
    /// Post-inference call edges: each definition → the impl methods its
    /// uses dispatch to, the dot-call callees inference chose, and the
    /// default helpers its dot-calls run (filled in by the driver after type
    /// checking; empty before).
    pub dispatch: HashMap<DefId, BTreeSet<DefId>>,
    /// Each use's trait dispatch, by expression id and where in it.
    pub dispatch_uses: HashMap<(NodeId, UseAt), DispatchUse>,
    /// The field reads and index reads whose value is a part of the value
    /// they read, as type checking found them; `None`
    /// before type checking, when they are not known yet
    /// ([`Resolved::takes_part`]).
    pub part_reads: Option<HashSet<NodeId>>,
    /// Each receiver dot-call `x.f(args)`, by its call's id, with the
    /// definition inference chose for `f` when it is a function declared
    /// here, and whether its arguments are written in parameter order (no
    /// names, no omitted defaults). A trait method's is in its dispatch.
    pub dot_calls: HashMap<NodeId, Option<(DefId, bool)>>,
    /// The hidden functions computing the defaults a dot-call omits, by
    /// its call's id (a direct call's are written calls in the tree).
    pub dot_defaults: HashMap<NodeId, Vec<DefId>>,
    /// Which type variables of which functions only hand back values they
    /// were given, as the recursion check reads them (filled after type
    /// checking).
    pub parametric: crate::totality::Parametric,
    /// Edges of `graph` that only order type inference: every callee a
    /// dot-call's name can select, and their default helpers, before the
    /// receiver's type picks one. They are not calls.
    pub order_edges: Vec<BTreeSet<DefId>>,
    /// The call graph after type checking: `graph` without `order_edges`,
    /// with the `dispatch` edges (`None` before type checking).
    pub dispatch_graph: Option<DepGraph>,
    /// Aliases that expand to themselves (reported as `E_CYCLIC_ALIAS`).
    pub cyclic_aliases: HashSet<AliasId>,
    /// Row aliases that expand to themselves (`E_CYCLIC_ALIAS`).
    pub cyclic_row_aliases: HashSet<RowAliasId>,
    /// `std` sub-module scopes (see [`STD_SUBS`](super::STD_SUBS)).
    pub std_subs: Vec<(String, ModScope)>,
    /// Binders declared `var` (including handler state in var mode).
    pub var_binders: HashSet<NodeId>,
    /// Handler state binders that are read-only (`return` and `finally`).
    pub readonly_state: HashSet<NodeId>,
    /// `with` statement (its call expression id) → what crosses it.
    /// `vars` lists everything assigned across it (the contract checker
    /// reads it); lowering threads only handler state through the `with`
    /// site, since a `var` assigned there is captured (a cell).
    pub with_crossings: HashMap<NodeId, WithCrossing>,
    /// TT-2B: `var` binders (declared by a `var` statement, not handler
    /// state) read or assigned across a closure or handler boundary: a
    /// lambda, a local `fn`, a `with` continuation, a `handle` body,
    /// clause, `return` or `finally`. Such a `var` is a scoped
    /// `LocalState@x` handler installed at its declaration; every other
    /// `var` stays a plain mutable local.
    pub captured_vars: HashSet<NodeId>,
    /// The compiler-internal `cap effect LocalState[a]` of captured `var`s
    /// (no operations, not nameable from source, not thread-safe).
    pub local_state_effect: EffectId,
    /// `handle ... state s = init` written in var mode: `s` is a
    /// clause-scoped `var` and `resume` takes only the operation's result.
    pub state_var_handlers: HashSet<NodeId>,
    /// `x |> f(a, _)`: pipe expressions whose call has a `_` placeholder.
    pub pipe_placeholders: HashSet<NodeId>,
    /// Field of a `struct` (or single-variant named type) → the binder its
    /// name has inside an `invariant`.
    pub field_binders: HashMap<(CtorId, usize), NodeId>,
    /// Trait default method → binders of its parameters.
    pub default_params: HashMap<(TraitId, u32), Vec<NodeId>>,
    /// Every law per instance and its verification status (v0.4 L1).
    pub laws: Vec<LawRecord>,
    /// The parameters of every function, trait method and effect operation,
    /// with the hidden functions computing their defaults.
    pub param_sigs: HashMap<ValueRef, ParamSig>,
    /// The first `NodeId` no tree uses: type inference numbers the default
    /// arguments it adds to dot-calls from here.
    pub next_node_id: u32,
    /// Release build (`--release`): `debug_trace` is a compile error.
    pub release: bool,
    pub diagnostics: Vec<Diagnostic>,
    pub ty_int: TypeId,
    pub ty_float: TypeId,
    pub ty_bool: TypeId,
    pub ty_string: TypeId,
    pub ty_unit: TypeId,
    pub ty_array: TypeId,
    pub div_effect: EffectId,
    pub std_module: usize,
    /// v1.2: the `extern "C"` facts of this check (placement policy and
    /// verified `trust.ker` certificates; see [`crate::ffi::prepare`]).
    pub foreign: crate::ffi::ForeignResolved,
}

/// What a call calls directly, where a `decreases` measure of it is
/// checked ([`Resolved::direct_callee`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirectCallee {
    /// A function declared here.
    Def(DefId),
    /// A local `fn`, by its binder.
    Local(NodeId),
}

impl Resolved {
    /// The function call `call` calls directly ([`Resolved::direct_head`]
    /// of its head): the one place that decides which calls are direct
    /// calls of a function, where its `decreases` measure is checked. The
    /// recursion check, the prover, lowering and the guard on contracts
    /// that call back into their own function all ask it.
    pub fn direct_callee(&self, call: &Expr) -> Option<DirectCallee> {
        let (head, _) = call.resolved_call_parts(self)?;
        self.direct_head(head, Some(call.id))
    }

    /// The function head `head` of call `call` calls directly: the function
    /// or local `fn` it names, or (a dot-call's `x.f`) the function the
    /// solver resolved it to ([`Resolved::dot_calls`]). Any other head (a
    /// block, an ascription, a field holding a function, a lambda) calls
    /// through a value.
    pub fn direct_head(&self, head: &Expr, call: Option<NodeId>) -> Option<DirectCallee> {
        match (&head.kind, self.res.get(&head.id)) {
            (ExprKind::Var(_), Some(Res::Value(ValueRef::Def(d)))) => Some(DirectCallee::Def(*d)),
            (ExprKind::Var(_), Some(Res::Local(LocalId(b)))) => Some(DirectCallee::Local(*b)),
            (ExprKind::Field(..), _) => call.and_then(|c| self.dot_calls.get(&c).copied().flatten()).map(|(d, _)| DirectCallee::Def(d)),
            _ => None,
        }
    }
    /// Whether type checking has not run yet: the recursion check is making
    /// its first guess, which the first type check runs under. What the
    /// check reads that only types decide, it takes at the best case for
    /// the program: every field read, index read and `for` takes a part
    /// ([`Resolved::takes_part`]); a trait use selects no impl and a
    /// dot-call calls no function, so neither calls anything; and a
    /// function handed to a call that types decide (a dot-call, a trait
    /// method) is not called by it. The guess need not be right: the rounds
    /// after type checking analyse what types select and correct it, and
    /// any answer they agree on is sound, whatever it started from. Starting
    /// from the best case, they settle on the answer with the fewest
    /// functions that may run forever where more than one agrees, and in
    /// one type check where the guess was right.
    pub fn before_types(&self) -> bool {
        self.part_reads.is_none()
    }

    /// Whether the field read or index read `id` takes a part of the value
    /// it reads ([`Resolved::part_reads`]); before
    /// types, every one does ([`Resolved::before_types`]).
    pub fn takes_part(&self, id: NodeId) -> bool {
        self.part_reads.as_ref().is_none_or(|reads| reads.contains(&id))
    }

    /// The call graph: after type checking, what each definition calls as
    /// inference resolved it (see `dispatch_graph`); before, `graph`.
    pub fn graph_with_dispatch(&self) -> &DepGraph {
        self.dispatch_graph.as_ref().unwrap_or(&self.graph)
    }

    /// Record the call edges and dispatches found by type checking.
    pub fn set_dispatch(&mut self, edges: HashMap<DefId, BTreeSet<DefId>>, uses: HashMap<(NodeId, UseAt), DispatchUse>) {
        let g = &self.graph;
        let calls = (0..g.calls.len())
            .map(|i| {
                let order = self.order_edges.get(i);
                let mut s: BTreeSet<DefId> = g.calls[i].iter().copied().filter(|d| order.is_none_or(|o| !o.contains(d))).collect();
                s.extend(edges.get(&DefId(i as u32)).into_iter().flatten().copied());
                s
            })
            .collect();
        let owned = g.edges.iter().zip(&g.calls).map(|(e, c)| e.iter().copied().filter(|d| !c.contains(d)).collect()).collect();
        self.dispatch_graph = Some(DepGraph::with_owned(calls, owned));
        self.dispatch = edges;
        self.dispatch_uses = uses;
    }

    pub fn def(&self, d: DefId) -> &DefInfo {
        &self.defs[d.index()]
    }

    pub fn item(&self, d: DefId) -> &Item {
        let di = self.def(d);
        &self.modules[di.module].ast.items[di.item]
    }

    pub fn fn_decl(&self, d: DefId) -> Option<&FnDecl> {
        let di = self.def(d);
        match (&self.item(d).kind, di.method) {
            (ItemKind::Fn(f), None) => Some(f),
            (ItemKind::Impl(i), Some(m)) => i.methods.get(m),
            _ => None,
        }
    }

    /// Whether `f` (top-level, local or an impl's method) must finish on
    /// every input and may not stop with an error, and on whose word;
    /// `None` for a function that may run forever. This is the one place
    /// that decides it: inference, the finishing check and the `total`
    /// obligations all ask here. (A trait's own method has no word but the
    /// one it is written with, `OpSig::is_total`.)
    pub fn must_finish(&self, f: &FnDecl) -> Option<MustFinish> {
        match self.total_by_trait.get(&f.id) {
            Some(t) => Some(MustFinish::ByTrait(*t)),
            None => f.is_total.then_some(MustFinish::Written),
        }
    }

    /// Whether top-level definition `d` declares by its visibility that it may
    /// loop (visible outside its module and not a default-value helper).
    /// Inference and the termination pass both ask here.
    pub fn declares_that_it_may_loop(&self, d: DefId) -> bool {
        let di = self.def(d);
        (di.is_pub || di.vis.is_pkg_visible()) && !di.name.starts_with(super::DEFAULT_PREFIX)
    }

    pub fn ctor(&self, c: CtorId) -> &CtorInfo {
        &self.ctors[c.index()]
    }

    pub fn ty(&self, t: TypeId) -> &TypeInfo {
        &self.types[t.index()]
    }

    pub fn effect(&self, e: EffectId) -> &EffectInfo {
        &self.effects[e.index()]
    }

    pub fn op(&self, o: OpId) -> &OpInfo {
        &self.ops[o.index()]
    }

    pub fn trait_(&self, t: TraitId) -> &TraitInfo {
        &self.traits[t.index()]
    }

    /// The definition a value names, if it has one: a trait's for its
    /// methods, a type's for its constructors, an effect's for its
    /// operations.
    pub fn value_def(&self, v: ValueRef) -> Option<DefId> {
        match v {
            ValueRef::Def(d) => Some(d),
            ValueRef::Ctor(c) => self.ty(self.ctor(c).type_id).def,
            ValueRef::Op(o) => self.effect(self.op(o).effect).def,
            ValueRef::Method(t, _) => self.trait_(t).def,
            ValueRef::Builtin(_) => None,
        }
    }

    pub fn trait_named(&self, name: &str) -> Option<TraitId> {
        self.traits.iter().find(|t| t.name == name && (t.structural || self.modules[t.module].is_std())).map(|t| t.id)
    }

    pub fn std_type(&self, name: &str) -> Option<TypeId> {
        match self.scopes[self.std_module].types.get(name) {
            Some(TypeRef::Type(t)) => Some(*t),
            _ => None,
        }
    }

    pub fn effect_by_label(&self, label: &str) -> Option<EffectId> {
        self.effects.iter().find(|e| e.label == label).map(|e| e.id)
    }

    /// The effect a row label performs: an instanced label `E@s` performs
    /// `E` (its arguments are `E`'s followed by the instance).
    pub fn effect_of_label(&self, label: &str) -> Option<EffectId> {
        self.effect_by_label(crate::types::label_base(label).0)
    }

    pub fn module_of_source(&self, s: SourceId) -> usize {
        self.modules.iter().position(|m| m.source == s).unwrap_or(0)
    }

    /// `path` with its qualifier naming a module of the program by its full
    /// path (`units_core::dim` in `units_core::dim::Meter`): the name as
    /// that module sees it. `None` when no module has that path.
    pub fn in_module_named(&self, path: &Path) -> Option<Path> {
        let found = !path.qual.is_empty() && self.modules.iter().any(|lm| lm.path == path.qual);
        found.then(|| Path { qual: super::sugar::home_qual(&path.qual), ..path.clone() })
    }

    /// A compiler-generated `$mod::<module>::$::<qual>::name` (see
    /// `sugar::split_home`): that module, and `<qual>::name` as written there.
    fn home_rel(&self, path: &Path) -> Option<(usize, Path)> {
        let (home, rel) = super::sugar::split_home(&path.qual)?;
        if rel.is_empty() {
            return None;
        }
        let i = self.modules.iter().position(|lm| lm.path[..] == *home)?;
        Some((i, Path { qual: rel.to_vec(), ..path.clone() }))
    }

    /// Look up a (possibly qualified) type name from module `m`.
    pub fn lookup_type(&self, m: usize, path: &Path) -> Option<TypeRef> {
        if let Some((i, p)) = self.home_rel(path) {
            return self.lookup_type(i, &p);
        }
        // Compiler-derived effect transcript types (`State::Call`) are
        // registered under their joined name (v0.4 L1).
        if !path.qual.is_empty() {
            if let Some(t) = self.scopes[m].types.get(&path.to_text()) {
                return Some(*t);
            }
        }
        match self.scope_for_qual(m, &path.qual)? {
            Qual::Scope(s) => s.types.get(&path.name).copied(),
            Qual::Effect(_) => None,
        }
    }

    /// Whether an unresolved `TypeExpr::Named` has the syntactic form of an
    /// associated-type projection on a type variable (`c::Item`), which name
    /// resolution leaves for the type checker to resolve or reject.
    pub fn is_projection_syntax(&self, m: usize, path: &Path, args_empty: bool) -> bool {
        path.qual.len() == 1
            && path.qual[0].chars().next().is_some_and(|c| c.is_lowercase())
            && args_empty
            && self.lookup_type(m, &Path::simple(path.qual[0].clone(), path.span)).is_none()
    }

    pub fn lookup_effect(&self, m: usize, path: &Path) -> Option<EffectId> {
        if let Some((i, p)) = self.home_rel(path) {
            return self.lookup_effect(i, &p);
        }
        match self.scope_for_qual(m, &path.qual)? {
            Qual::Scope(s) => s.effects.get(&path.name).copied(),
            Qual::Effect(_) => None,
        }
    }

    pub fn lookup_row_alias(&self, m: usize, path: &Path) -> Option<RowAliasId> {
        if let Some((i, p)) = self.home_rel(path) {
            return self.lookup_row_alias(i, &p);
        }
        match self.scope_for_qual(m, &path.qual)? {
            Qual::Scope(s) => s.rows.get(&path.name).copied(),
            Qual::Effect(_) => None,
        }
    }

    pub fn row_alias(&self, a: RowAliasId) -> &RowAliasInfo {
        &self.row_aliases[a.index()]
    }

    pub fn lookup_trait(&self, m: usize, path: &Path) -> Option<TraitId> {
        if let Some((i, p)) = self.home_rel(path) {
            return self.lookup_trait(i, &p);
        }
        match self.scope_for_qual(m, &path.qual)? {
            Qual::Scope(s) => s.traits.get(&path.name).copied(),
            Qual::Effect(_) => None,
        }
    }

    pub fn lookup_value(&self, m: usize, path: &Path) -> Option<ValueRef> {
        if let Some((i, p)) = self.home_rel(path) {
            return self.lookup_value(i, &p);
        }
        // Derived effect helpers (`State::record`, `State::Call::Put`) live
        // under their joined name (v0.4 L1).
        if !path.qual.is_empty() {
            if let Some(v) = self.scopes[m].values.get(&path.to_text()) {
                return Some(*v);
            }
            if let Some(v) = self.lookup_effect_helper(m, path) {
                return Some(v);
            }
        }
        match self.scope_for_qual(m, &path.qual)? {
            Qual::Scope(s) => s.values.get(&path.name).copied(),
            Qual::Effect(e) => self.effect(e).ops.iter().find(|o| self.op(**o).name == path.name).map(|o| ValueRef::Op(*o)),
        }
    }

    /// v0.4-rc4b (Fable High `r07_imported_record`): a derived helper of an
    /// effect reached through an import or a module path (`use m::{E}` then
    /// `E::record`, or `m::E::replay`, `m::E::Call::Put`). The helper is
    /// declared next to the effect under its joined name (`E::record`), so
    /// the path is split at the segment that names the effect and the rest
    /// is looked up in the effect's own module.
    fn lookup_effect_helper(&self, m: usize, path: &Path) -> Option<ValueRef> {
        let (e, joined) = self.helper_effect(m, path)?;
        let info = self.effect(e);
        let home = if info.module == m { &self.scopes[m] } else { self.visible_exports(m, info.module) };
        home.values.get(&joined).copied()
    }

    /// The user effect a helper path names (`E` in `E::record` or
    /// `m::E::Call::Put`), with the helper's joined name (`E::record`).
    pub fn helper_effect(&self, m: usize, path: &Path) -> Option<(EffectId, String)> {
        if path.qual.first().is_some_and(|q| q == super::sugar::HOME_QUAL) {
            return None;
        }
        for i in 0..path.qual.len() {
            let effect = match self.scope_for_qual(m, &path.qual[..i])? {
                Qual::Scope(s) => s.effects.get(&path.qual[i]).copied(),
                Qual::Effect(_) => None,
            };
            let Some(e) = effect else { continue };
            let info = self.effect(e);
            if info.host {
                return None;
            }
            let mut joined = info.name.clone();
            for seg in &path.qual[i + 1..] {
                joined.push_str("::");
                joined.push_str(seg);
            }
            joined.push_str("::");
            joined.push_str(&path.name);
            return Some((e, joined));
        }
        None
    }

    /// Submodule `seg` of module `parent`, when module `m` is it or names it.
    fn named_submodule(&self, m: usize, parent: usize, seg: &str) -> Option<usize> {
        let is_child = |i: usize| self.modules[i].path.len() == self.modules[parent].path.len() + 1 && self.modules[i].path.starts_with(&self.modules[parent].path) && self.modules[i].path.last().is_some_and(|l| l == seg);
        if is_child(m) {
            return Some(m);
        }
        self.modules[m].named.iter().copied().find(|&i| is_child(i))
    }

    /// The first operation of effect `e` that a transcript cannot record.
    pub fn unrecordable_op(&self, e: EffectId) -> Option<Unrecordable> {
        let ops = &self.effect(e).ops;
        ops.iter().enumerate().find_map(|(i, &o)| {
            let op = self.op(o);
            if matches!(op.kind, OpMod::Abort | OpMod::Multi) {
                return Some(Unrecordable::NotOnce(o));
            }
            let name = super::sugar::camel(&op.name);
            let first = ops[..i].iter().copied().find(|&p| super::sugar::camel(&self.op(p).name) == name)?;
            Some(Unrecordable::SameName(first, o, name))
        })
    }

    /// True when modules `a` and `b` belong to the same package.
    pub fn same_package(&self, a: usize, b: usize) -> bool {
        self.modules[a].origin.package == self.modules[b].origin.package
    }

    /// Exports of `target` visible from `from`: includes `pub(pkg)` within
    /// the same package and only `pub` across package boundaries.
    pub fn visible_exports(&self, from: usize, target: usize) -> &ModScope {
        if self.same_package(from, target) {
            &self.pkg_exports[target]
        } else {
            &self.exports[target]
        }
    }

    fn scope_for_qual(&self, m: usize, qual: &[String]) -> Option<Qual<'_>> {
        self.walk_qual(m, qual).ok().map(|(q, _)| q)
    }

    /// The scope a qualifier names from module `m`, and the module whose
    /// exports that scope is. On failure, the module and segment where the
    /// walk stopped.
    fn walk_qual<'q>(&self, m: usize, qual: &'q [String]) -> Result<(Qual<'_>, Option<usize>), Option<(usize, &'q str)>> {
        if qual.is_empty() {
            return Ok((Qual::Scope(&self.scopes[m]), None));
        }
        // v0.4-rc2: `$mod::<module path>::name` (compiler-generated only, the
        // lexer never produces `$`) resolves `name` exactly as the named
        // module itself sees it. A trait or effect law expanded into an
        // importing module keeps the meaning of its declaring module.
        if qual[0] == super::sugar::HOME_QUAL {
            let i = self.modules.iter().position(|lm| lm.path[..] == qual[1..]).ok_or(None)?;
            return Ok((Qual::Scope(&self.scopes[i]), None));
        }
        if qual.len() == 1 {
            if let Some(e) = self.scopes[m].effects.get(&qual[0]) {
                return Ok((Qual::Effect(*e), None));
            }
        }
        let mut scope = &self.scopes[m];
        let mut segs = qual;
        // The module whose exports `scope` is, if any.
        let mut at = None;
        if segs[0] == STD_MODULE && !self.scopes[m].modules.contains_key(STD_MODULE) {
            scope = &self.exports[self.std_module];
            at = Some(self.std_module);
            segs = &segs[1..];
        }
        for seg in segs {
            // A submodule (`std::json` in `std::json::parse`) that module `m`
            // names itself comes before an item the parent exports.
            if let Some(c) = at.and_then(|p| self.named_submodule(m, p, seg)) {
                scope = if c == m { &self.scopes[m] } else { self.visible_exports(m, c) };
                at = Some(c);
                continue;
            }
            match scope.modules.get(seg).ok_or_else(|| at.map(|p| (p, seg.as_str())))? {
                ModRef::Module(i) => {
                    scope = self.visible_exports(m, *i);
                    at = Some(*i);
                }
                ModRef::StdSub(i) => {
                    scope = &self.std_subs[*i as usize].1;
                    at = None;
                }
            }
        }
        Ok((Qual::Scope(scope), at))
    }

    /// [`Resolved::hidden_reason`] of a path that should name a type.
    pub fn pkg_private_reason(&self, m: usize, path: &Path) -> Option<String> {
        self.hidden_reason(m, path, Role::Type)
    }

    /// Why the qualified `path` is out of reach from module `m`, when a
    /// module on it, or what it names in `role`, is `pub(pkg)` in another
    /// package.
    pub fn hidden_reason(&self, m: usize, path: &Path, role: Role) -> Option<String> {
        if path.qual.is_empty() {
            return None;
        }
        let (owner, name) = match self.walk_qual(m, &path.qual) {
            Ok((_, Some(owner))) if role.of(&self.pkg_exports[owner], &path.name).is_some_and(|b| role.of(&self.exports[owner], &path.name) != Some(b)) => (owner, path.name.as_str()),
            Err(Some((owner, seg))) if self.pkg_exports[owner].modules.contains_key(seg) => (owner, seg),
            _ => return None,
        };
        (!self.same_package(m, owner)).then(|| pkg_private(name, &self.modules[owner].path.join("::")))
    }

    /// Why `path` is out of reach from module `m`, when it names a
    /// constructor of an opaque type in reach.
    pub fn opaque_reason(&self, m: usize, path: &Path) -> Option<String> {
        let Ok((Qual::Scope(scope), _)) = self.walk_qual(m, &path.qual) else { return None };
        let types = scope.types.values().filter_map(|t| if let TypeRef::Type(t) = t { Some(self.ty(*t)) } else { None });
        let owner = types.filter(|t| t.opaque && t.ctors.iter().any(|c| self.ctor(*c).name == path.name)).min_by_key(|t| t.id.index())?;
        Some(format!("`{}` is a constructor of the opaque type `{}`: only the module that declares the type can use it.", path.to_text(), owner.name))
    }

    /// Human-readable display name of a value reference.
    pub fn value_name(&self, v: ValueRef) -> String {
        match v {
            ValueRef::Def(d) => self.def(d).name.clone(),
            ValueRef::Ctor(c) => self.ctor(c).name.clone(),
            ValueRef::Op(o) => self.op(o).name.clone(),
            ValueRef::Method(t, i) => self.trait_(t).methods[i as usize].name.clone(),
            ValueRef::Builtin(b) => {
                let bf = &self.builtins[b.index()];
                match bf.module {
                    Some(m) => format!("{}::{}", m, bf.name),
                    None => bf.name.to_string(),
                }
            }
        }
    }

    /// The scope of a `std` sub-module, by name.
    pub fn std_sub(&self, name: &str) -> Option<&ModScope> {
        self.std_subs.iter().find(|(n, _)| n == name).map(|(_, s)| s)
    }

    /// The scopes, in order, where a dot call `x.f(...)` written in module
    /// `from` looks up `f` for a receiver of type `z`: the module defining
    /// `z`'s type (its whole scope from inside it, else what it exports to
    /// `from`), and for a standard type first its `std` sub-module, then
    /// the prelude. The flag says whether the prelude's builtins (`push`,
    /// `show`, ...) apply to `z` too.
    pub fn dot_call_scopes(&self, z: &Ty, from: usize) -> (Vec<&ModScope>, bool) {
        let std_scope = if self.std_module == from { &self.scopes[self.std_module] } else { &self.exports[self.std_module] };
        match z {
            Ty::Con(TyCon::Adt(tid), _) => {
                let ti = self.ty(*tid);
                let is_std = self.modules[ti.module].is_std();
                let sub = match ti.name.as_str() {
                    "List" => Some("list"),
                    "Option" => Some("option"),
                    "Result" => Some("result"),
                    "Dict" => Some("dict"),
                    "Set" => Some("set"),
                    "SortedDict" => Some("sorted_dict"),
                    "Range" => Some("range"),
                    "Error" => Some("error"),
                    "IoError" => Some("io_error"),
                    _ => None,
                };
                let mut scopes: Vec<&ModScope> = sub.filter(|_| is_std).and_then(|s| self.std_sub(s)).into_iter().collect();
                scopes.push(if ti.module == from { &self.scopes[ti.module] } else { self.visible_exports(from, ti.module) });
                (scopes, is_std)
            }
            Ty::Con(TyCon::Array, _) => (self.std_sub("array").into_iter().chain([std_scope]).collect(), true),
            Ty::Con(TyCon::String, _) => (self.std_sub("str").into_iter().chain([std_scope]).collect(), true),
            Ty::Con(..) | Ty::Tuple(_) => (vec![std_scope], true),
            _ => (Vec::new(), false),
        }
    }

    /// Supertraits of `t`, transitively (excluding `t`).
    pub fn all_supertraits(&self, t: TraitId) -> Vec<TraitId> {
        let mut out: Vec<TraitId> = Vec::new();
        let mut work = self.trait_(t).supertraits.clone();
        while let Some(x) = work.pop() {
            if x != t && !out.contains(&x) {
                out.push(x);
                work.extend(self.trait_(x).supertraits.iter().copied());
            }
        }
        out
    }

    pub fn is_std_def(&self, d: DefId) -> bool {
        self.def(d).is_std
    }

    pub fn entry_module(&self) -> usize {
        self.modules.iter().position(|m| m.path.is_empty()).unwrap_or(0)
    }

    /// The entry module's own `main` function, if one is defined there.
    /// Inference, lowering, and the termination pass all find the entry here.
    pub(crate) fn entry_main(&self) -> Option<DefId> {
        let entry = self.entry_module();
        let Some(ValueRef::Def(d)) = self.scopes[entry].values.get("main").copied() else {
            return None;
        };
        (self.def(d).kind == DefKind::Fn && self.def(d).module == entry).then_some(d)
    }

    /// The standard library's `Throw[e]` effect, if loaded.
    pub(crate) fn std_throw_effect(&self) -> Option<EffectId> {
        self.effects
            .iter()
            .find(|e| e.name == "Throw" && self.modules[e.module].is_std())
            .map(|e| e.id)
    }

    /// The error types an entry `main` (of type `fty`) lets escape that are
    /// not already text: each distinct `Throw[t]` of its row with `t` other
    /// than `String` (or `Error`). Lowering and the termination pass both read
    /// this list here.
    pub(crate) fn uncaught_throw_types(&self, fty: Option<&Ty>) -> Vec<Ty> {
        let Some(throw_id) = self.std_throw_effect() else {
            return Vec::new();
        };
        let label = &self.effect(throw_id).label;
        let Some(Ty::Fn(_, _, row)) = fty else {
            return Vec::new();
        };
        let mut out: Vec<Ty> = Vec::new();
        for (l, args) in row.row_parts().0 {
            if let (true, [t]) = (l == *label, args.as_slice()) {
                if !matches!(t, Ty::Con(TyCon::String, _) | Ty::Error) && !out.contains(t) {
                    out.push(t.clone());
                }
            }
        }
        out
    }
}

enum Qual<'a> {
    Scope(&'a ModScope),
    Effect(EffectId),
}

/// Levenshtein distance (for "did you mean" hints).
pub fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut cur = vec![i; b.len() + 1];
        for j in 1..=b.len() {
            let cost = if a[i - 1] == b[j - 1] { 0 } else { 1 };
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
        }
        prev = cur;
    }
    prev[b.len()]
}

pub fn suggest<'a>(name: &str, candidates: impl Iterator<Item = &'a String>) -> Option<String> {
    let limit = (name.len() / 3).clamp(1, 3);
    let mut best: Option<(usize, String)> = None;
    for c in candidates {
        // `main` is the entry point, never what a misspelt call meant
        // (`mian` aside, it is what edit distance offers for `min`/`max`).
        if c == name || c == "main" {
            continue;
        }
        let d = edit_distance(name, c);
        if d <= limit && best.as_ref().map(|(bd, bn)| (d, c) < (*bd, bn)).unwrap_or(true) {
            best = Some((d, c.clone()));
        }
    }
    best.map(|(_, n)| n)
}
