//! The output of name resolution: per-entity tables, module scopes, the
//! dependency graph, and the lookups and "did you mean" helpers over them.

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::ast::*;
use crate::diag::Diagnostic;
use crate::ids::*;
use crate::lexer::Comment;
use crate::span::{SourceId, Span};
use crate::types::Kind;

use super::STD_MODULE;

/// One parsed source file with its module path.
#[derive(Clone, Debug)]
pub struct LoadedModule {
    pub path: Vec<String>,
    pub source: SourceId,
    pub ast: Module,
    pub comments: Vec<Comment>,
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
    Send,
    Data,
}

/// `alias Console = {Stdout, Stderr, Stdin}`.
#[derive(Clone, Debug)]
pub struct RowAliasInfo {
    pub id: RowAliasId,
    pub name: String,
    pub params: Vec<String>,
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

impl ModScope {
    /// Add `other`'s names, which shadow existing ones. A row alias and an
    /// effect share one namespace, so each also hides the other kind.
    pub(super) fn absorb(&mut self, other: &ModScope) {
        self.values.extend(other.values.iter().map(|(k, v)| (k.clone(), *v)));
        self.types.extend(other.types.iter().map(|(k, v)| (k.clone(), *v)));
        for k in other.effects.keys() {
            self.rows.remove(k);
        }
        for k in other.rows.keys() {
            self.effects.remove(k);
        }
        self.effects.extend(other.effects.iter().map(|(k, v)| (k.clone(), *v)));
        self.rows.extend(other.rows.iter().map(|(k, v)| (k.clone(), *v)));
        self.traits.extend(other.traits.iter().map(|(k, v)| (k.clone(), *v)));
        self.modules.extend(other.modules.iter().map(|(k, v)| (k.clone(), *v)));
    }
}

/// What a name occurrence refers to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Res {
    Local(LocalId),
    Value(ValueRef),
}

/// The impl methods one expression may run through trait dispatch
/// (review S3).
#[derive(Clone, Debug, Default)]
pub struct DispatchUse {
    /// The impl method a method use (or operator) selects: calling the
    /// expression calls this method directly with the call's arguments.
    pub direct: Option<DefId>,
    /// Every impl method the expression may run: `direct`, and whatever the
    /// selected impl's bounds or a generic callee's bounds select.
    pub all: Vec<DefId>,
}

impl Resolved {
    /// Whether the use with this id may dispatch into `d`.
    pub fn dispatches_to(&self, id: NodeId, d: DefId) -> bool {
        self.dispatch_uses.get(&id).is_some_and(|u| u.all.contains(&d))
    }

    /// Whether the recursive structure of the program changes once dispatch
    /// edges are added (so totality and contract checks must be redone).
    pub fn dispatch_changes_recursion(&self) -> bool {
        let Some(dg) = &self.dispatch_graph else { return false };
        (0..self.graph.edges.len()).any(|i| {
            let d = DefId(i as u32);
            self.graph.is_recursive(d) != dg.is_recursive(d) || self.graph.scc(d) != dg.scc(d)
        })
    }
}

/// Direct dependency edges between top-level definitions plus SCCs.
#[derive(Clone, Debug, Default)]
pub struct DepGraph {
    /// Sorted, deduplicated direct dependencies of each def.
    pub edges: Vec<Vec<DefId>>,
    /// Strongly connected components in dependency order (dependencies first).
    pub sccs: Vec<Vec<DefId>>,
    pub scc_of: Vec<usize>,
}

impl DepGraph {
    pub fn new(edges: Vec<BTreeSet<DefId>>) -> DepGraph {
        let n = edges.len();
        let edges: Vec<Vec<DefId>> = edges.into_iter().map(|s| s.into_iter().collect()).collect();
        // Tarjan's algorithm (iterative).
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
                    let w = edges[v][*ei].index();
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
                            comp.push(DefId(w as u32));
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
        let mut scc_of = vec![0; n];
        for (i, c) in sccs.iter().enumerate() {
            for d in c {
                scc_of[d.index()] = i;
            }
        }
        DepGraph { edges, sccs, scc_of }
    }

    pub fn deps(&self, d: DefId) -> &[DefId] {
        &self.edges[d.index()]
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
        self.sccs[self.scc_of[d.index()]].len() > 1 || self.edges[d.index()].contains(&d)
    }

    pub fn scc(&self, d: DefId) -> &[DefId] {
        &self.sccs[self.scc_of[d.index()]]
    }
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
    pub aliases: Vec<AliasInfo>,
    pub row_aliases: Vec<RowAliasInfo>,
    pub builtins: Vec<BuiltinFn>,
    /// Effective scope of each module.
    pub scopes: Vec<ModScope>,
    /// Public exports of each module.
    pub exports: Vec<ModScope>,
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
    /// Post-inference trait-dispatch edges: each definition → the impl
    /// methods its trait-method uses select (filled in by the driver after
    /// type checking; empty before). Review S3/S9/S15.
    pub dispatch: HashMap<DefId, BTreeSet<DefId>>,
    /// Trait-method use (expression id) → the impl methods it may reach.
    pub dispatch_uses: HashMap<NodeId, DispatchUse>,
    /// `graph` plus the dispatch edges (`None` when there are none).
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

impl Resolved {
    /// The dependency graph including trait-dispatch edges.
    pub fn graph_with_dispatch(&self) -> &DepGraph {
        self.dispatch_graph.as_ref().unwrap_or(&self.graph)
    }

    /// Record the dispatch edges found by type checking.
    pub fn set_dispatch(&mut self, edges: HashMap<DefId, BTreeSet<DefId>>, uses: HashMap<NodeId, DispatchUse>) {
        self.dispatch_graph = if edges.values().all(|s| s.is_empty()) {
            None
        } else {
            let all: Vec<BTreeSet<DefId>> = (0..self.graph.edges.len())
                .map(|i| {
                    let mut s: BTreeSet<DefId> = self.graph.edges[i].iter().copied().collect();
                    if let Some(extra) = edges.get(&DefId(i as u32)) {
                        s.extend(extra.iter().copied());
                    }
                    s
                })
                .collect();
            Some(DepGraph::new(all))
        };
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

    pub fn source_of(&self, d: DefId) -> SourceId {
        self.def(d).source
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

    pub fn module_of_source(&self, s: SourceId) -> usize {
        self.modules.iter().position(|m| m.source == s).unwrap_or(0)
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

    /// Kind of each parameter of a type constructor or alias named by
    /// `path` (empty when unknown).
    pub fn type_param_kinds(&self, m: usize, path: &Path) -> Vec<Kind> {
        match self.lookup_type(m, path) {
            Some(TypeRef::Type(t)) => self.ty(t).param_kinds.clone(),
            Some(TypeRef::Alias(a)) => self.aliases[a.index()].param_kinds.clone(),
            None => vec![],
        }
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
            let home = if info.module == m { &self.scopes[m] } else { &self.exports[info.module] };
            return home.values.get(&joined).copied();
        }
        None
    }

    fn scope_for_qual(&self, m: usize, qual: &[String]) -> Option<Qual<'_>> {
        if qual.is_empty() {
            return Some(Qual::Scope(&self.scopes[m]));
        }
        // v0.4-rc2: `$mod::<module path>::name` (compiler-generated only, the
        // lexer never produces `$`) resolves `name` exactly as the named
        // module itself sees it. A trait or effect law expanded into an
        // importing module keeps the meaning of its declaring module.
        if qual[0] == super::sugar::HOME_QUAL {
            let i = self.modules.iter().position(|lm| lm.path[..] == qual[1..])?;
            return Some(Qual::Scope(&self.scopes[i]));
        }
        if qual.len() == 1 {
            if let Some(e) = self.scopes[m].effects.get(&qual[0]) {
                return Some(Qual::Effect(*e));
            }
        }
        let mut scope = &self.scopes[m];
        let mut segs = qual;
        if segs[0] == STD_MODULE && !self.scopes[m].modules.contains_key(STD_MODULE) {
            scope = &self.exports[self.std_module];
            segs = &segs[1..];
            // v0.6: `std::json::parse` names a loaded embedded module.
            if let Some(i) = segs.first().and_then(|s| self.modules.iter().position(|lm| lm.path.len() == 2 && lm.path[0] == STD_MODULE && lm.path[1] == *s)) {
                scope = &self.exports[i];
                segs = &segs[1..];
            }
        }
        for seg in segs {
            match scope.modules.get(seg)? {
                ModRef::Module(i) => scope = &self.exports[*i],
                ModRef::StdSub(i) => scope = &self.std_subs[*i as usize].1,
            }
        }
        Some(Qual::Scope(scope))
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
