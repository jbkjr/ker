//! Name resolution: typed ids, the built-in prelude, module imports, local
//! scoping (one place decides what every name means) and the dependency
//! graph with SCCs.

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::ast::*;
use crate::diag::Diagnostic;
use crate::lexer::Comment;
use crate::span::{SourceId, Span};
use crate::types::Kind;

macro_rules! id_type {
    ($($name:ident),*) => {$(
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub struct $name(pub u32);
        impl $name {
            pub fn index(self) -> usize { self.0 as usize }
        }
    )*};
}

id_type!(DefId, TypeId, CtorId, EffectId, OpId, TraitId, ImplId, AliasId, BuiltinId);

/// A local binder (parameter, `let`/pattern variable, local `fn`, handler
/// state, `resume`, `result`), identified by its binding node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LocalId(pub NodeId);

pub const STD_MODULE: &str = "std";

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
    Bool,
    String,
    Unit,
    Array,
    Map,
}

#[derive(Clone, Debug)]
pub struct TypeInfo {
    pub id: TypeId,
    pub def: Option<DefId>,
    pub name: String,
    pub params: Vec<String>,
    pub ctors: Vec<CtorId>,
    pub opaque: bool,
    pub module: usize,
    pub builtin: Option<BuiltinType>,
}

#[derive(Clone, Debug)]
pub struct CtorInfo {
    pub id: CtorId,
    pub type_id: TypeId,
    pub tag: u32,
    pub name: String,
    pub fields: Vec<TypeExpr>,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct EffectInfo {
    pub id: EffectId,
    pub def: Option<DefId>,
    pub name: String,
    /// Row label (unique): plain name for std/entry, qualified otherwise.
    pub label: String,
    pub params: Vec<String>,
    pub ops: Vec<OpId>,
    pub is_div: bool,
    /// Built-in host effect (`Console`, `FS`, `Clock`, `Rand`).
    pub host: bool,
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
    pub module: usize,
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
    pub ty: TypeExpr,
    pub module: usize,
}

/// A compiler-provided first-order function.
#[derive(Clone, Debug)]
pub struct BuiltinFn {
    pub id: BuiltinId,
    pub name: &'static str,
    /// `Some("map")` for `map::insert` and friends.
    pub module: Option<&'static str>,
    pub sig: &'static str,
    pub bounds: &'static [(&'static str, &'static str)],
    pub doc: &'static str,
}

/// Every built-in function: (name, module, signature, bounds, doc).
pub const BUILTINS: &[(&str, Option<&str>, &str, &[(&str, &str)], &str)] = &[
    ("show", None, "(a) -> String", &[("Show", "a")], "Render any function-free value as text."),
    ("approx", None, "(Float, Float, Float) -> Bool", &[], "approx(a, b, tol): |a - b| <= tol."),
    ("to_float", None, "(Int) -> Float", &[], "Convert an Int to a Float."),
    ("to_int", None, "(Float) -> Int", &[], "Truncate toward zero; traps on NaN or overflow."),
    ("quot", None, "(Int, Int) -> Int", &[], "Integer division truncating toward zero; traps on zero."),
    ("rem", None, "(Int, Int) -> Int", &[], "Remainder (sign of the dividend); traps on zero."),
    ("abs_int", None, "(Int) -> Int", &[], "Absolute value; traps on the minimum Int."),
    ("abs_float", None, "(Float) -> Float", &[], "Absolute value."),
    ("min_int", None, "(Int, Int) -> Int", &[], "Smaller of two Ints."),
    ("max_int", None, "(Int, Int) -> Int", &[], "Larger of two Ints."),
    ("sqrt", None, "(Float) -> Float", &[], "Square root (IEEE)."),
    ("exp", None, "(Float) -> Float", &[], "e to the power x (IEEE)."),
    ("log", None, "(Float) -> Float", &[], "Natural logarithm (IEEE)."),
    ("wrapping_add", None, "(Int, Int) -> Int", &[], "Two's-complement addition (never traps)."),
    ("wrapping_sub", None, "(Int, Int) -> Int", &[], "Two's-complement subtraction (never traps)."),
    ("wrapping_mul", None, "(Int, Int) -> Int", &[], "Two's-complement multiplication (never traps)."),
    ("bit_xor", None, "(Int, Int) -> Int", &[], "Bitwise exclusive or."),
    ("bit_and", None, "(Int, Int) -> Int", &[], "Bitwise and."),
    ("bit_shr", None, "(Int, Int) -> Int", &[], "Logical shift right; traps unless 0 <= n < 64."),
    ("bit_shl", None, "(Int, Int) -> Int", &[], "Shift left; traps unless 0 <= n < 64."),
    ("str_len", None, "(String) -> Int", &[], "Number of Unicode scalar values."),
    ("str_slice", None, "(String, Int, Int) -> String", &[], "Characters [start, end); traps when out of range."),
    ("len", None, "(Array[a]) -> Int", &[], "Number of elements."),
    ("range", None, "(Int, Int) -> Array[Int]", &[], "range(lo, hi) = [lo, lo + 1, ..., hi - 1]."),
    ("sum", None, "(Array[Float]) -> Float", &[], "Sum of a Float array."),
    ("dot", None, "(Array[Float], Array[Float]) -> Float", &[], "Dot product; traps on length mismatch."),
    ("scale", None, "(Float, Array[Float]) -> Array[Float]", &[], "Multiply every element by a factor."),
    ("set", None, "(Array[a], Int, a) -> Array[a]", &[], "Copy with one element replaced (in place when unique); traps when out of range."),
    ("push", None, "(Array[a], a) -> Array[a]", &[], "Copy with one element appended (in place when unique)."),
    ("empty", Some("map"), "() -> Map[k, v]", &[("Ord", "k")], "The empty map."),
    ("from_array", Some("map"), "(Array[(k, v)]) -> Map[k, v]", &[("Ord", "k")], "Build a map; later pairs win."),
    ("insert", Some("map"), "(Map[k, v], k, v) -> Map[k, v]", &[("Ord", "k")], "Add or replace a key."),
    ("get", Some("map"), "(Map[k, v], k) -> Option[v]", &[("Ord", "k")], "Look up a key."),
    ("find_or", Some("map"), "(Map[k, v], k, v) -> v", &[("Ord", "k")], "Look up a key with a default."),
    ("remove", Some("map"), "(Map[k, v], k) -> Map[k, v]", &[("Ord", "k")], "Delete a key (no-op when absent)."),
    ("len", Some("map"), "(Map[k, v]) -> Int", &[], "Number of keys."),
];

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
    Map,
}

#[derive(Clone, Debug, Default)]
pub struct ModScope {
    pub values: HashMap<String, ValueRef>,
    pub types: HashMap<String, TypeRef>,
    pub effects: HashMap<String, EffectId>,
    pub traits: HashMap<String, TraitId>,
    pub modules: HashMap<String, ModRef>,
}

impl ModScope {
    fn absorb(&mut self, other: &ModScope) {
        self.values.extend(other.values.iter().map(|(k, v)| (k.clone(), *v)));
        self.types.extend(other.types.iter().map(|(k, v)| (k.clone(), *v)));
        self.effects.extend(other.effects.iter().map(|(k, v)| (k.clone(), *v)));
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
    pub builtins: Vec<BuiltinFn>,
    /// Effective scope of each module.
    pub scopes: Vec<ModScope>,
    /// Public exports of each module.
    pub exports: Vec<ModScope>,
    pub map_scope: ModScope,
    /// Var/Ctor expression id → meaning.
    pub res: HashMap<NodeId, Res>,
    /// Constructor pattern id → constructor.
    pub pat_ctor: HashMap<NodeId, CtorId>,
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
    pub diagnostics: Vec<Diagnostic>,
    pub ty_int: TypeId,
    pub ty_float: TypeId,
    pub ty_bool: TypeId,
    pub ty_string: TypeId,
    pub ty_unit: TypeId,
    pub ty_array: TypeId,
    pub ty_map: TypeId,
    pub div_effect: EffectId,
    pub std_module: usize,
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

    /// Look up a (possibly qualified) type name from module `m`.
    pub fn lookup_type(&self, m: usize, path: &Path) -> Option<TypeRef> {
        match self.scope_for_qual(m, &path.qual)? {
            Qual::Scope(s) => s.types.get(&path.name).copied(),
            Qual::Effect(_) => None,
        }
    }

    pub fn lookup_effect(&self, m: usize, path: &Path) -> Option<EffectId> {
        match self.scope_for_qual(m, &path.qual)? {
            Qual::Scope(s) => s.effects.get(&path.name).copied(),
            Qual::Effect(_) => None,
        }
    }

    pub fn lookup_trait(&self, m: usize, path: &Path) -> Option<TraitId> {
        match self.scope_for_qual(m, &path.qual)? {
            Qual::Scope(s) => s.traits.get(&path.name).copied(),
            Qual::Effect(_) => None,
        }
    }

    pub fn lookup_value(&self, m: usize, path: &Path) -> Option<ValueRef> {
        match self.scope_for_qual(m, &path.qual)? {
            Qual::Scope(s) => s.values.get(&path.name).copied(),
            Qual::Effect(e) => self.effect(e).ops.iter().find(|o| self.op(**o).name == path.name).map(|o| ValueRef::Op(*o)),
        }
    }

    fn scope_for_qual(&self, m: usize, qual: &[String]) -> Option<Qual<'_>> {
        if qual.is_empty() {
            return Some(Qual::Scope(&self.scopes[m]));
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
        }
        for seg in segs {
            match scope.modules.get(seg)? {
                ModRef::Map => scope = &self.map_scope,
                ModRef::Module(i) => scope = &self.exports[*i],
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
        if c == name {
            continue;
        }
        let d = edit_distance(name, c);
        if d <= limit && best.as_ref().map(|(bd, bn)| (d, c) < (*bd, bn)).unwrap_or(true) {
            best = Some((d, c.clone()));
        }
    }
    best.map(|(_, n)| n)
}

// ---------------------------------------------------------------------------
// Construction

pub fn resolve(modules: Vec<LoadedModule>) -> Resolved {
    let mut r = Resolved { modules, ..Default::default() };
    r.std_module = r.modules.iter().position(|m| m.is_std()).expect("prelude module must be loaded");
    let n_mod = r.modules.len();
    r.scopes = vec![ModScope::default(); n_mod];
    r.exports = vec![ModScope::default(); n_mod];
    let mut own = vec![ModScope::default(); n_mod];
    let mut diags = Vec::new();

    // Built-in types.
    let builtin_types = [
        ("Int", BuiltinType::Int, 0),
        ("Float", BuiltinType::Float, 0),
        ("Bool", BuiltinType::Bool, 0),
        ("String", BuiltinType::String, 0),
        ("Unit", BuiltinType::Unit, 0),
        ("Array", BuiltinType::Array, 1),
        ("Map", BuiltinType::Map, 2),
    ];
    let mut prelude = ModScope::default();
    for (name, bt, arity) in builtin_types {
        let id = TypeId(r.types.len() as u32);
        let params = match arity {
            0 => vec![],
            1 => vec!["a".to_string()],
            _ => vec!["k".to_string(), "v".to_string()],
        };
        r.types.push(TypeInfo { id, def: None, name: name.to_string(), params, ctors: vec![], opaque: false, module: r.std_module, builtin: Some(bt) });
        prelude.types.insert(name.to_string(), TypeRef::Type(id));
        match bt {
            BuiltinType::Int => r.ty_int = id,
            BuiltinType::Float => r.ty_float = id,
            BuiltinType::Bool => r.ty_bool = id,
            BuiltinType::String => r.ty_string = id,
            BuiltinType::Unit => r.ty_unit = id,
            BuiltinType::Array => r.ty_array = id,
            BuiltinType::Map => r.ty_map = id,
        }
    }
    // Div: unhandleable, no operations.
    let div = EffectId(0);
    r.effects.push(EffectInfo {
        id: div,
        def: None,
        name: "Div".into(),
        label: "Div".into(),
        params: vec![],
        ops: vec![],
        is_div: true,
        host: false,
        module: r.std_module,
    });
    r.div_effect = div;
    prelude.effects.insert("Div".into(), div);
    // Structural traits.
    for name in ["Eq", "Ord", "Show"] {
        let id = TraitId(r.traits.len() as u32);
        r.traits.push(TraitInfo { id, def: None, name: name.into(), param: "a".into(), methods: vec![], structural: true, module: r.std_module });
        prelude.traits.insert(name.into(), id);
    }
    // Builtin functions.
    for (name, module, sig, bounds, doc) in BUILTINS {
        let id = BuiltinId(r.builtins.len() as u32);
        r.builtins.push(BuiltinFn { id, name, module: *module, sig, bounds, doc });
        match module {
            None => {
                prelude.values.insert(name.to_string(), ValueRef::Builtin(id));
            }
            Some(_) => {
                r.map_scope.values.insert(name.to_string(), ValueRef::Builtin(id));
            }
        }
    }
    r.map_scope.types.insert("Map".into(), TypeRef::Type(r.ty_map));
    prelude.modules.insert("map".into(), ModRef::Map);

    // Collect items.
    for m in 0..n_mod {
        let is_std = r.modules[m].is_std();
        let source = r.modules[m].source;
        let qual_prefix = if is_std || r.modules[m].path.is_empty() { String::new() } else { format!("{}::", r.modules[m].path.join("::")) };
        let items = r.modules[m].ast.items.clone();
        for (idx, item) in items.iter().enumerate() {
            let add_def = |r: &mut Resolved, kind: DefKind, name: String, is_pub: bool, method: Option<usize>, span: Span| -> DefId {
                let id = DefId(r.defs.len() as u32);
                r.defs.push(DefInfo {
                    id,
                    kind,
                    qualified: format!("{}{}", qual_prefix, name),
                    name,
                    module: m,
                    source,
                    item: idx,
                    method,
                    span,
                    is_pub: is_pub || is_std && kind != DefKind::Fn,
                    is_std,
                    type_id: None,
                    effect_id: None,
                    trait_id: None,
                    impl_id: None,
                    alias_id: None,
                });
                id
            };
            let dup = |diags: &mut Vec<Diagnostic>, scope_has: bool, name: &str, span: Span| {
                if scope_has {
                    diags.push(Diagnostic::error("E_DUPLICATE", source, span, format!("`{}` is defined more than once in this module.", name)));
                }
            };
            v02a_item_gate(&item.kind, source, &mut diags);
            match &item.kind {
                ItemKind::Use(_) | ItemKind::Struct(_) | ItemKind::Row(_) => {}
                ItemKind::Type(t) => {
                    let d = add_def(&mut r, DefKind::Type, t.name.clone(), t.vis.is_pub(), None, item.span);
                    let tid = TypeId(r.types.len() as u32);
                    r.defs[d.index()].type_id = Some(tid);
                    let mut ctors = Vec::new();
                    for (tag, v) in t.variants.iter().enumerate() {
                        let cid = CtorId(r.ctors.len() as u32);
                        r.ctors.push(CtorInfo { id: cid, type_id: tid, tag: tag as u32, name: v.name.clone(), fields: v.fields.types().into_iter().cloned().collect(), span: v.span });
                        ctors.push(cid);
                        dup(&mut diags, own[m].values.contains_key(&v.name), &v.name, v.span);
                        own[m].values.insert(v.name.clone(), ValueRef::Ctor(cid));
                        if t.vis.is_pub() && !t.opaque {
                            r.exports[m].values.insert(v.name.clone(), ValueRef::Ctor(cid));
                        }
                    }
                    r.types.push(TypeInfo { id: tid, def: Some(d), name: t.name.clone(), params: t.params.clone(), ctors, opaque: t.opaque, module: m, builtin: None });
                    dup(&mut diags, own[m].types.contains_key(&t.name), &t.name, t.name_span);
                    own[m].types.insert(t.name.clone(), TypeRef::Type(tid));
                    if t.vis.is_pub() {
                        r.exports[m].types.insert(t.name.clone(), TypeRef::Type(tid));
                    }
                }
                ItemKind::Alias(a) => {
                    let d = add_def(&mut r, DefKind::Alias, a.name.clone(), a.vis.is_pub(), None, item.span);
                    let aid = AliasId(r.aliases.len() as u32);
                    r.defs[d.index()].alias_id = Some(aid);
                    r.aliases.push(AliasInfo { id: aid, def: d, name: a.name.clone(), params: a.params.clone(), ty: a.ty.clone(), module: m });
                    dup(&mut diags, own[m].types.contains_key(&a.name), &a.name, a.name_span);
                    own[m].types.insert(a.name.clone(), TypeRef::Alias(aid));
                    if a.vis.is_pub() {
                        r.exports[m].types.insert(a.name.clone(), TypeRef::Alias(aid));
                    }
                }
                ItemKind::Effect(e) => {
                    let d = add_def(&mut r, DefKind::Effect, e.name.clone(), e.vis.is_pub(), None, item.span);
                    let eid = EffectId(r.effects.len() as u32);
                    r.defs[d.index()].effect_id = Some(eid);
                    let mut ops = Vec::new();
                    for (i, op) in e.ops.iter().enumerate() {
                        let oid = OpId(r.ops.len() as u32);
                        r.ops.push(OpInfo { id: oid, effect: eid, index: i as u32, name: op.name.clone(), sig: op.clone() });
                        ops.push(oid);
                        dup(&mut diags, own[m].values.contains_key(&op.name), &op.name, op.span);
                        own[m].values.insert(op.name.clone(), ValueRef::Op(oid));
                        if e.vis.is_pub() {
                            r.exports[m].values.insert(op.name.clone(), ValueRef::Op(oid));
                        }
                    }
                    let host = is_std && matches!(e.name.as_str(), "Console" | "FS" | "Clock" | "Rand");
                    let label = format!("{}{}", qual_prefix, e.name);
                    r.effects.push(EffectInfo { id: eid, def: Some(d), name: e.name.clone(), label, params: e.params.clone(), ops, is_div: false, host, module: m });
                    dup(&mut diags, own[m].effects.contains_key(&e.name), &e.name, e.name_span);
                    own[m].effects.insert(e.name.clone(), eid);
                    if e.vis.is_pub() {
                        r.exports[m].effects.insert(e.name.clone(), eid);
                    }
                }
                ItemKind::Trait(t) => {
                    let d = add_def(&mut r, DefKind::Trait, t.name.clone(), t.vis.is_pub(), None, item.span);
                    let tid = TraitId(r.traits.len() as u32);
                    r.defs[d.index()].trait_id = Some(tid);
                    r.traits.push(TraitInfo { id: tid, def: Some(d), name: t.name.clone(), param: t.param.clone(), methods: t.methods.clone(), structural: false, module: m });
                    for (i, meth) in t.methods.iter().enumerate() {
                        dup(&mut diags, own[m].values.contains_key(&meth.name), &meth.name, meth.span);
                        own[m].values.insert(meth.name.clone(), ValueRef::Method(tid, i as u32));
                        if t.vis.is_pub() {
                            r.exports[m].values.insert(meth.name.clone(), ValueRef::Method(tid, i as u32));
                        }
                    }
                    own[m].traits.insert(t.name.clone(), tid);
                    if t.vis.is_pub() {
                        r.exports[m].traits.insert(t.name.clone(), tid);
                    }
                }
                ItemKind::Impl(i) => {
                    let name = format!("{}[{}]", i.trait_name.to_text(), crate::fmt::type_to_string(&i.ty));
                    let d = add_def(&mut r, DefKind::Impl, format!("impl {}", name), false, None, item.span);
                    let iid = ImplId(r.impls.len() as u32);
                    r.defs[d.index()].impl_id = Some(iid);
                    let mut methods = Vec::new();
                    for (k, meth) in i.methods.iter().enumerate() {
                        let md = add_def(&mut r, DefKind::ImplMethod, format!("{}.{}", name, meth.name), false, Some(k), meth.span);
                        r.defs[md.index()].impl_id = Some(iid);
                        methods.push((meth.name.clone(), md));
                    }
                    r.impls.push(ImplInfo { id: iid, def: d, trait_id: None, module: m, methods });
                }
                ItemKind::Fn(f) => {
                    let d = add_def(&mut r, DefKind::Fn, f.name.clone(), f.vis.is_pub(), None, item.span);
                    dup(&mut diags, own[m].values.contains_key(&f.name), &f.name, f.name_span);
                    own[m].values.insert(f.name.clone(), ValueRef::Def(d));
                    if f.vis.is_pub() {
                        r.exports[m].values.insert(f.name.clone(), ValueRef::Def(d));
                    }
                }
                ItemKind::Let(l) => {
                    let d = add_def(&mut r, DefKind::Let, l.name.clone(), l.vis.is_pub(), None, item.span);
                    dup(&mut diags, own[m].values.contains_key(&l.name), &l.name, l.name_span);
                    own[m].values.insert(l.name.clone(), ValueRef::Def(d));
                    if l.vis.is_pub() {
                        r.exports[m].values.insert(l.name.clone(), ValueRef::Def(d));
                    }
                }
                ItemKind::Test(t) => {
                    add_def(&mut r, DefKind::Test, t.name.clone(), false, None, item.span);
                }
                ItemKind::Prop(p) => {
                    add_def(&mut r, DefKind::Prop, p.name.clone(), false, None, item.span);
                }
            }
        }
    }

    // Build effective scopes: prelude, then module aliases, own items, imports.
    let std = r.std_module;
    let mut std_layer = prelude.clone();
    std_layer.absorb(&r.exports[std]);
    for m in 0..n_mod {
        let mut scope = std_layer.clone();
        if m == std {
            scope.absorb(&own[m]);
        } else {
            scope.absorb(&own[m]);
            let uses: Vec<UseDecl> = r.modules[m]
                .ast
                .items
                .iter()
                .filter_map(|i| if let ItemKind::Use(u) = &i.kind { Some(u.clone()) } else { None })
                .collect();
            let source = r.modules[m].source;
            for u in uses {
                apply_use(&r, &u, &mut scope, source, &mut diags);
            }
            // Own items win over imports.
            scope.absorb(&own[m]);
        }
        r.scopes[m] = scope;
    }

    // Resolve impl trait names.
    for i in 0..r.impls.len() {
        let def = r.impls[i].def;
        let m = r.def(def).module;
        if let ItemKind::Impl(decl) = &r.item(def).kind {
            let path = decl.trait_name.clone();
            match r.lookup_trait(m, &path) {
                Some(t) => r.impls[i].trait_id = Some(t),
                None => diags.push(Diagnostic::error(
                    "E_UNKNOWN_TRAIT",
                    r.def(def).source,
                    path.span,
                    format!("I can't find a trait named `{}`.", path.to_text()),
                )),
            }
        }
    }

    // Walk bodies.
    let mut edges = vec![BTreeSet::new(); r.defs.len()];
    let mut out = WalkOut::default();
    for d in 0..r.defs.len() {
        let def = DefId(d as u32);
        let mut w = Walker { r: &r, module: r.def(def).module, source: r.def(def).source, def, locals: Vec::new(), resume: Vec::new(), result: None, edges: BTreeSet::new(), out: &mut out };
        w.walk_def();
        edges[d] = std::mem::take(&mut w.edges);
    }
    diags.extend(std::mem::take(&mut out.diags));
    r.res = out.res;
    r.pat_ctor = out.pat_ctor;
    r.clause_op = out.clause_op;
    r.resume_of = out.resume_of;
    r.result_of = out.result_of;
    r.binders = out.binders;
    r.local_fns = out.local_fns;
    r.graph = DepGraph::new(edges);
    check_declared_type_vars(&r, &mut diags);
    r.cyclic_aliases = check_alias_cycles(&r, &mut diags);
    // C1 (`check_cyclic_constants`) needs the trait-dispatch edges, which
    // only type checking can find; the driver runs it afterwards.
    r.diagnostics = diags;
    r
}

/// The diagnostic for v0.2a syntax that parses (and formats) but that the
/// checker and evaluator do not support yet: it lands in a later v0.2a wave.
pub fn v02a_unsupported(source: SourceId, span: Span, what: &str) -> Diagnostic {
    Diagnostic::error("E_UNSUPPORTED_V02A", source, span, format!("{} is recognized by the parser but not yet supported by the checker (it lands later in Ker v0.2a).", what))
}

/// Report the declaration-level v0.2a features of an item that are not yet
/// checked (structs, row aliases, `pub use`, attributes, operation
/// modifiers, capability effects, associated types, ...).
fn v02a_item_gate(kind: &ItemKind, source: SourceId, diags: &mut Vec<Diagnostic>) {
    let mut gate = |span: Span, what: &str| diags.push(v02a_unsupported(source, span, what));
    let fn_gate = |f: &FnDecl, gate: &mut dyn FnMut(Span, &str)| {
        for a in &f.attrs {
            gate(a.span, &format!("The attribute `{}`", a.to_text()));
        }
        for c in &f.contracts {
            if c.kind.is_spec() {
                gate(c.span, &format!("`{}`", c.kind.as_str()));
            }
        }
    };
    match kind {
        ItemKind::Use(u) if u.vis.is_pub() => gate(u.span, "A `pub use` re-export"),
        ItemKind::Struct(st) => gate(st.name_span, "A `struct` declaration"),
        ItemKind::Row(ra) => gate(ra.name_span, "A `row` alias"),
        ItemKind::Type(t) => {
            for v in &t.variants {
                if v.fields.is_named() {
                    gate(v.span, "A variant with named fields");
                }
            }
            if let Some(d) = t.derives.first() {
                gate(d.span, "`derive (...)`");
            }
            if let Some(i) = t.invariants.first() {
                gate(i.span, "An `invariant`");
            }
        }
        ItemKind::Effect(e) => {
            if e.is_cap {
                gate(e.name_span, "A `cap effect`");
            }
            for op in &e.ops {
                if op.modifier.is_some() || !op.attrs.is_empty() {
                    gate(op.span, "An operation modifier (`ctl`/`fun`/`abort`/`multi`) or attribute");
                }
            }
        }
        ItemKind::Trait(t) => {
            if let Some(b) = t.supertraits.first() {
                gate(b.span, "A supertrait");
            }
            if let Some((_, sp)) = t.assoc_types.first() {
                gate(*sp, "An associated type");
            }
            for m in &t.methods {
                if m.default_body.is_some() || !m.attrs.is_empty() {
                    gate(m.span, "A default method body or method attribute");
                }
            }
        }
        ItemKind::Impl(i) => {
            if let Some((_, _, sp)) = i.assoc_types.first() {
                gate(*sp, "An associated type");
            }
            for f in &i.methods {
                fn_gate(f, &mut gate);
            }
        }
        ItemKind::Fn(f) => fn_gate(f, &mut gate),
        _ => {}
    }
}

/// Every type-variable occurrence in a type, with the kind its position
/// demands (`a` in `Tree[a]` is a type; `e` in `! {IO | e}` or `{x: Int | r}`
/// is a row) and the span to blame.
pub fn type_var_uses(t: &TypeExpr, out: &mut Vec<(String, Kind, Span)>) {
    match t {
        TypeExpr::Var(v, span) => out.push((v.clone(), Kind::Type, *span)),
        TypeExpr::Named { args, .. } | TypeExpr::Tuple(args, _) => args.iter().for_each(|a| type_var_uses(a, out)),
        TypeExpr::Fn { params, ret, row, .. } => {
            params.iter().for_each(|a| type_var_uses(a, out));
            type_var_uses(ret, out);
            if let Some(rw) = row {
                row_var_uses(rw, out);
            }
        }
        TypeExpr::Record { fields, rest, span } => {
            fields.iter().for_each(|(_, a)| type_var_uses(a, out));
            if let Some(v) = rest {
                out.push((v.clone(), Kind::Row, *span));
            }
        }
        TypeExpr::Infer(_) => {}
    }
}

pub fn row_var_uses(rw: &RowExpr, out: &mut Vec<(String, Kind, Span)>) {
    for l in &rw.labels {
        l.args.iter().for_each(|a| type_var_uses(a, out));
        if let Some(i) = &l.instance {
            type_var_uses(i, out);
        }
    }
    if let Some(v) = &rw.rest {
        out.push((v.clone(), Kind::Row, rw.span));
    }
}

/// Report a variable used both as a type and as a row within one
/// declaration (`E_KIND_MISMATCH`), once per name.
pub fn kind_clashes(uses: &[(String, Kind, Span)], source: SourceId, diags: &mut Vec<Diagnostic>) {
    let mut first: HashMap<&str, Kind> = HashMap::new();
    let mut reported: HashSet<&str> = HashSet::new();
    for (name, kind, span) in uses {
        match first.get(name.as_str()) {
            None => {
                first.insert(name, *kind);
            }
            Some(k) if k != kind && reported.insert(name) => {
                let (was, now) = if *k == Kind::Type { ("a type", "an effect/record row") } else { ("an effect/record row", "a type") };
                diags.push(
                    Diagnostic::error("E_KIND_MISMATCH", source, *span, format!("`{}` is used as {} here, but as {} elsewhere in this signature.", name, now, was))
                        .with_hint("Use different names for type variables and row variables (for example `a` for a type and `e` for effects)."),
                );
            }
            _ => {}
        }
    }
}

/// A2/A14 for declarations whose variables must all be declared up front:
/// `type` and `alias` bodies may only use their parameters, impl bounds may
/// only mention variables of the impl head, and no declaration may use one
/// name at two kinds. (Effect operations and trait methods may introduce
/// their own variables; they are generalized per operation/method.)
fn check_declared_type_vars(r: &Resolved, diags: &mut Vec<Diagnostic>) {
    let undeclared = |diags: &mut Vec<Diagnostic>, source: SourceId, uses: &[(String, Kind, Span)], allowed: &[String], what: &str, fix: &str| {
        let mut seen: HashSet<&str> = HashSet::new();
        for (name, _, span) in uses {
            if !allowed.contains(name) && seen.insert(name) {
                diags.push(
                    Diagnostic::error("E_UNKNOWN_TYPE", source, *span, format!("The type variable `{}` is not declared by {}.", name, what))
                        .with_hint(fix.replace("{}", name)),
                );
            }
        }
    };
    for m in &r.modules {
        let source = m.source;
        for item in &m.ast.items {
            match &item.kind {
                ItemKind::Type(t) => {
                    let mut uses = Vec::new();
                    t.variants.iter().flat_map(|v| v.fields.types()).for_each(|f| type_var_uses(f, &mut uses));
                    let what = format!("`type {}`", t.name);
                    let fix = format!("Declare it as a parameter: `type {}[{}] = ...`.", t.name, t.params.iter().map(|p| p.as_str()).chain(std::iter::once("{}")).collect::<Vec<_>>().join(", "));
                    undeclared(diags, source, &uses, &t.params, &what, &fix);
                    kind_clashes(&uses, source, diags);
                }
                ItemKind::Alias(a) => {
                    let mut uses = Vec::new();
                    type_var_uses(&a.ty, &mut uses);
                    let what = format!("`alias {}`", a.name);
                    let fix = format!("Declare it as a parameter: `alias {}[{}] = ...`.", a.name, a.params.iter().map(|p| p.as_str()).chain(std::iter::once("{}")).collect::<Vec<_>>().join(", "));
                    undeclared(diags, source, &uses, &a.params, &what, &fix);
                    kind_clashes(&uses, source, diags);
                }
                ItemKind::Impl(i) => {
                    let mut head = Vec::new();
                    type_var_uses(&i.ty, &mut head);
                    let allowed: Vec<String> = head.iter().map(|(n, _, _)| n.clone()).collect();
                    let mut uses = head.clone();
                    let mut bound_uses = Vec::new();
                    for b in &i.bounds {
                        type_var_uses(&b.ty, &mut bound_uses);
                    }
                    undeclared(diags, source, &bound_uses, &allowed, "the impl head", "Bounds may only constrain variables of the impl head; `{}` does not appear in it.");
                    uses.extend(bound_uses);
                    kind_clashes(&uses, source, diags);
                }
                ItemKind::Effect(e) => {
                    for op in &e.ops {
                        let mut uses = Vec::new();
                        op.params.iter().for_each(|(_, t)| type_var_uses(t, &mut uses));
                        type_var_uses(&op.ret, &mut uses);
                        if let Some(rw) = &op.row {
                            row_var_uses(rw, &mut uses);
                        }
                        kind_clashes(&uses, source, diags);
                    }
                }
                ItemKind::Trait(t) => {
                    for meth in &t.methods {
                        let mut uses = vec![(t.param.clone(), Kind::Type, t.name_span)];
                        meth.params.iter().for_each(|(_, ty)| type_var_uses(ty, &mut uses));
                        type_var_uses(&meth.ret, &mut uses);
                        if let Some(rw) = &meth.row {
                            row_var_uses(rw, &mut uses);
                        }
                        kind_clashes(&uses, source, diags);
                    }
                }
                _ => {}
            }
        }
    }
}

/// A3: an alias that (directly or through other aliases) expands to itself
/// names no type. Reported once per alias on the cycle; such aliases are
/// never expanded by the type checker.
fn check_alias_cycles(r: &Resolved, diags: &mut Vec<Diagnostic>) -> HashSet<AliasId> {
    fn named(t: &TypeExpr, out: &mut Vec<Path>) {
        match t {
            TypeExpr::Named { path, args, .. } => {
                out.push(path.clone());
                args.iter().for_each(|a| named(a, out));
            }
            TypeExpr::Tuple(args, _) => args.iter().for_each(|a| named(a, out)),
            TypeExpr::Fn { params, ret, row, .. } => {
                params.iter().for_each(|a| named(a, out));
                named(ret, out);
                if let Some(rw) = row {
                    rw.labels.iter().flat_map(|l| l.args.iter()).for_each(|a| named(a, out));
                }
            }
            TypeExpr::Record { fields, .. } => fields.iter().for_each(|(_, a)| named(a, out)),
            TypeExpr::Var(..) | TypeExpr::Infer(_) => {}
        }
    }
    let edges: Vec<Vec<AliasId>> = r
        .aliases
        .iter()
        .map(|a| {
            let mut paths = Vec::new();
            named(&a.ty, &mut paths);
            let mut out: Vec<AliasId> = paths.iter().filter_map(|p| match r.lookup_type(a.module, p) {
                Some(TypeRef::Alias(b)) => Some(b),
                _ => None,
            }).collect();
            out.sort();
            out.dedup();
            out
        })
        .collect();
    let mut cyclic = HashSet::new();
    for a in &r.aliases {
        // Breadth-first search for a path back to `a`, remembering parents.
        let mut parent: HashMap<AliasId, AliasId> = HashMap::new();
        let mut queue: std::collections::VecDeque<AliasId> = edges[a.id.index()].iter().copied().collect();
        for b in &edges[a.id.index()] {
            parent.insert(*b, a.id);
        }
        let mut found = false;
        while let Some(x) = queue.pop_front() {
            if x == a.id {
                found = true;
                break;
            }
            for y in &edges[x.index()] {
                if !parent.contains_key(y) {
                    parent.insert(*y, x);
                    queue.push_back(*y);
                }
            }
        }
        if !found {
            continue;
        }
        cyclic.insert(a.id);
        let mut chain = vec![a.name.clone()];
        let mut cur = parent[&a.id];
        while cur != a.id {
            chain.push(r.aliases[cur.index()].name.clone());
            cur = parent[&cur];
        }
        chain.push(a.name.clone());
        let n = chain.len();
        chain[1..n - 1].reverse();
        let def = r.def(a.def);
        let span = match &r.item(a.def).kind {
            ItemKind::Alias(decl) => decl.name_span,
            _ => def.span,
        };
        diags.push(
            Diagnostic::error("E_CYCLIC_ALIAS", def.source, span, format!("The alias `{}` expands to itself ({}), so it never names a real type.", a.name, chain.join(" -> ")))
                .with_hint("An alias is only an abbreviation. For a recursive type, declare it with `type` and a constructor."),
        );
    }
    cyclic
}

/// C1: a top-level constant whose initializer can reach the constant itself
/// (directly, through functions, or through trait dispatch into an impl)
/// would read its own slot before it is initialized.
///
/// Dispatch follows the impls the checked types select (review S15: an
/// impl the constant never runs cannot close a cycle), so this runs after
/// type checking, once [`Resolved::set_dispatch`] has recorded the edges.
pub fn check_cyclic_constants(r: &Resolved, diags: &mut Vec<Diagnostic>) {
    let g = r.graph_with_dispatch();
    let succ = |d: DefId| -> Vec<DefId> { g.deps(d).to_vec() };
    for d in &r.defs {
        if d.kind != DefKind::Let {
            continue;
        }
        let mut parent: HashMap<DefId, DefId> = HashMap::new();
        let mut queue: std::collections::VecDeque<DefId> = std::collections::VecDeque::new();
        for s in succ(d.id) {
            if let std::collections::hash_map::Entry::Vacant(e) = parent.entry(s) {
                e.insert(d.id);
                queue.push_back(s);
            }
        }
        let mut found = false;
        while let Some(x) = queue.pop_front() {
            if x == d.id {
                found = true;
                break;
            }
            for y in succ(x) {
                if let std::collections::hash_map::Entry::Vacant(e) = parent.entry(y) {
                    e.insert(x);
                    queue.push_back(y);
                }
            }
        }
        if !found {
            continue;
        }
        let mut chain = vec![d.name.clone()];
        let mut cur = parent[&d.id];
        while cur != d.id {
            chain.push(r.def(cur).name.clone());
            cur = parent[&cur];
        }
        chain.push(d.name.clone());
        let n = chain.len();
        chain[1..n - 1].reverse();
        let span = match &r.item(d.id).kind {
            ItemKind::Let(l) => l.name_span,
            _ => d.span,
        };
        diags.push(
            Diagnostic::error(
                "E_CYCLIC_CONSTANT",
                d.source,
                span,
                format!("The constant `{}` depends on itself ({}): constants are computed once, before `main`, so it would be read before it has a value.", d.name, chain.join(" -> ")),
            )
            .with_hint("Make it a function (`fn name() { ... }`) or break the cycle."),
        );
    }
}

fn apply_use(r: &Resolved, u: &UseDecl, scope: &mut ModScope, source: SourceId, diags: &mut Vec<Diagnostic>) {
    let path = &u.path;
    let find_module = |p: &[String]| r.modules.iter().position(|m| m.path == p);
    let import_from = |from: &ModScope, name: &str, scope: &mut ModScope| -> bool {
        let mut found = false;
        if let Some(v) = from.values.get(name) {
            scope.values.insert(name.to_string(), *v);
            found = true;
        }
        if let Some(t) = from.types.get(name) {
            scope.types.insert(name.to_string(), *t);
            found = true;
        }
        if let Some(e) = from.effects.get(name) {
            scope.effects.insert(name.to_string(), *e);
            if let Some(eid) = from.effects.get(name) {
                for o in &r.effect(*eid).ops {
                    scope.values.insert(r.op(*o).name.clone(), ValueRef::Op(*o));
                }
            }
            found = true;
        }
        if let Some(t) = from.traits.get(name) {
            scope.traits.insert(name.to_string(), *t);
            found = true;
        }
        found
    };
    // std and std::map.
    if path.first().map(|s| s.as_str()) == Some(STD_MODULE) {
        let target: &ModScope = match path.get(1).map(|s| s.as_str()) {
            None => &r.exports[r.std_module],
            Some("map") if path.len() == 2 => &r.map_scope,
            Some(other) if path.len() == 2 && u.items.is_empty() => {
                // `use std::show` imports one name (already in scope).
                if !r.exports[r.std_module].values.contains_key(other) && !r.scopes[r.std_module].values.contains_key(other) {
                    diags.push(Diagnostic::error("E_UNKNOWN_MODULE", source, u.span, format!("`std` has no module or item named `{}`.", other)));
                }
                return;
            }
            Some(_) => {
                diags.push(Diagnostic::error("E_UNKNOWN_MODULE", source, u.span, format!("I don't know the module `{}`.", path.join("::"))));
                return;
            }
        };
        let target = target.clone();
        if path.len() == 2 && path[1] == "map" {
            scope.modules.insert("map".into(), ModRef::Map);
        }
        for (name, span) in &u.items {
            let mut ok = import_from(&target, name, scope);
            if !ok && path.len() == 1 {
                // Builtins live in the prelude layer.
                ok = scope.values.contains_key(name) || scope.types.contains_key(name);
            }
            if !ok {
                diags.push(Diagnostic::error("E_UNKNOWN_IMPORT", source, *span, format!("`{}` has no public item named `{}`.", path.join("::"), name)));
            }
        }
        return;
    }
    if !u.items.is_empty() {
        match find_module(path) {
            Some(mi) => {
                let exports = r.exports[mi].clone();
                for (name, span) in &u.items {
                    if !import_from(&exports, name, scope) {
                        diags.push(Diagnostic::error("E_UNKNOWN_IMPORT", source, *span, format!("`{}` has no public item named `{}`.", path.join("::"), name)));
                    }
                }
            }
            None => diags.push(Diagnostic::error("E_UNKNOWN_MODULE", source, u.span, format!("I can't find the module `{}` (looked for `{}.ker`).", path.join("::"), path.join("/")))),
        }
        return;
    }
    if let Some(mi) = find_module(path) {
        scope.modules.insert(path.last().unwrap().clone(), ModRef::Module(mi));
        return;
    }
    if path.len() >= 2 {
        if let Some(mi) = find_module(&path[..path.len() - 1]) {
            let exports = r.exports[mi].clone();
            let name = path.last().unwrap();
            if !import_from(&exports, name, scope) {
                diags.push(Diagnostic::error("E_UNKNOWN_IMPORT", source, u.span, format!("`{}` has no public item named `{}`.", path[..path.len() - 1].join("::"), name)));
            }
            return;
        }
    }
    diags.push(Diagnostic::error("E_UNKNOWN_MODULE", source, u.span, format!("I can't find the module `{}` (looked for `{}.ker`).", path.join("::"), path.join("/"))));
}

#[derive(Default)]
struct WalkOut {
    res: HashMap<NodeId, Res>,
    pat_ctor: HashMap<NodeId, CtorId>,
    clause_op: HashMap<NodeId, OpId>,
    resume_of: HashMap<NodeId, NodeId>,
    result_of: HashMap<NodeId, NodeId>,
    binders: HashMap<NodeId, String>,
    local_fns: HashMap<NodeId, DefId>,
    diags: Vec<Diagnostic>,
}

struct Walker<'a> {
    r: &'a Resolved,
    module: usize,
    source: SourceId,
    def: DefId,
    locals: Vec<(String, NodeId)>,
    resume: Vec<NodeId>,
    result: Option<NodeId>,
    edges: BTreeSet<DefId>,
    out: &'a mut WalkOut,
}

impl Walker<'_> {
    fn err(&mut self, code: &str, span: Span, msg: String) -> &mut Diagnostic {
        self.out.diags.push(Diagnostic::error(code, self.source, span, msg));
        self.out.diags.last_mut().unwrap()
    }

    fn bind(&mut self, id: NodeId, name: &str) {
        self.out.binders.insert(id, name.to_string());
        self.locals.push((name.to_string(), id));
    }

    fn lookup_local(&self, name: &str) -> Option<NodeId> {
        self.locals.iter().rev().find(|(n, _)| n == name).map(|(_, id)| *id)
    }

    fn edge_value(&mut self, v: ValueRef) {
        let target = match v {
            ValueRef::Def(d) => Some(d),
            ValueRef::Ctor(c) => self.r.ty(self.r.ctor(c).type_id).def,
            ValueRef::Op(o) => self.r.effect(self.r.op(o).effect).def,
            ValueRef::Method(t, _) => self.r.trait_(t).def,
            ValueRef::Builtin(_) => None,
        };
        if let Some(t) = target {
            self.edges.insert(t);
        }
    }

    fn edge_trait(&mut self, name: &str) {
        if let Some(t) = self.r.trait_named(name) {
            if let Some(d) = self.r.trait_(t).def {
                self.edges.insert(d);
            }
        }
    }

    fn walk_def(&mut self) {
        let di = self.r.def(self.def).clone();
        let item = self.r.item(self.def).clone();
        match (&item.kind, di.kind) {
            (ItemKind::Fn(f), DefKind::Fn) => self.walk_fn(f, false),
            (ItemKind::Impl(i), DefKind::ImplMethod) => {
                let f = &i.methods[di.method.unwrap()];
                if let Some(t) = self.r.impls[di.impl_id.unwrap().index()].trait_id {
                    if let Some(d) = self.r.trait_(t).def {
                        self.edges.insert(d);
                    }
                    let tr = self.r.trait_(t);
                    if tr.structural {
                        self.err("E_COHERENCE", i.trait_name.span, format!("`{}` is derived automatically for every function-free type; it can't be implemented by hand.", tr.name));
                    } else if !tr.methods.iter().any(|m| m.name == f.name) {
                        self.err("E_UNKNOWN_METHOD", f.name_span, format!("The trait `{}` has no method named `{}`.", tr.name, f.name));
                    }
                }
                self.walk_type(&i.ty);
                self.walk_fn(f, false);
            }
            (ItemKind::Impl(i), DefKind::Impl) => {
                if let Some(t) = self.r.impls[di.impl_id.unwrap().index()].trait_id {
                    if let Some(d) = self.r.trait_(t).def {
                        self.edges.insert(d);
                    }
                    let tr = self.r.trait_(t).clone();
                    for m in &tr.methods {
                        if !i.methods.iter().any(|f| f.name == m.name) && !tr.structural {
                            let ins = format!("\n  fn {}({}) {{\n    ?todo\n  }}\n", m.name, m.params.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>().join(", "));
                            let end = item.span.end.saturating_sub(1);
                            self.err("E_MISSING_METHOD", item.span, format!("This impl of `{}` is missing the method `{}`.", tr.name, m.name))
                                .repairs
                                .push(crate::diag::RepairEdit {
                                    description: format!("add a stub for `{}`", m.name),
                                    start: end,
                                    end,
                                    replacement: ins,
                                    required_digest: String::new(),
                                    applicability: "has-placeholders".into(),
                                });
                        }
                    }
                }
                self.walk_type(&i.ty);
                for b in &i.bounds {
                    self.walk_bound(b);
                }
                for (_, md) in &self.r.impls[di.impl_id.unwrap().index()].methods {
                    self.edges.insert(*md);
                }
            }
            (ItemKind::Let(l), _) => {
                if let Some(t) = &l.ty {
                    self.walk_type(t);
                }
                self.expr(&l.value);
            }
            (ItemKind::Test(t), _) => self.block(&t.body),
            (ItemKind::Prop(p), _) => {
                for prm in &p.params {
                    if let Some(t) = &prm.ty {
                        self.walk_type(t);
                    }
                    self.bind_param(prm);
                }
                self.block(&p.body);
            }
            (ItemKind::Type(t), _) => {
                for v in &t.variants {
                    for f in v.fields.types() {
                        self.walk_type(f);
                    }
                }
            }
            (ItemKind::Alias(a), _) => self.walk_type(&a.ty),
            (ItemKind::Effect(e), _) => {
                for op in &e.ops {
                    for (_, t) in &op.params {
                        self.walk_type(t);
                    }
                    self.walk_type(&op.ret);
                    if let Some(row) = &op.row {
                        self.walk_row(row);
                    }
                }
            }
            (ItemKind::Trait(t), _) => {
                for op in &t.methods {
                    for (_, ty) in &op.params {
                        self.walk_type(ty);
                    }
                    self.walk_type(&op.ret);
                    if let Some(row) = &op.row {
                        self.walk_row(row);
                    }
                }
            }
            _ => {}
        }
    }

    fn walk_fn(&mut self, f: &FnDecl, _local: bool) {
        let mark = self.locals.len();
        for p in &f.params {
            if let Some(t) = &p.ty {
                self.walk_type(t);
            }
        }
        if let Some(t) = &f.ret {
            self.walk_type(t);
        }
        if let Some(row) = &f.row {
            self.walk_row(row);
        }
        for b in &f.bounds {
            self.walk_bound(b);
        }
        for p in &f.params {
            self.bind_param(p);
        }
        for c in &f.contracts {
            if c.kind.is_ensures() {
                self.out.binders.insert(c.result_id, "result".into());
                let prev = self.result.replace(c.result_id);
                self.expr(&c.expr);
                self.result = prev;
            } else {
                self.expr(&c.expr);
            }
        }
        self.block(&f.body);
        self.locals.truncate(mark);
    }

    fn walk_bound(&mut self, b: &Bound) {
        match self.r.lookup_trait(self.module, &b.trait_name) {
            Some(t) => {
                if let Some(d) = self.r.trait_(t).def {
                    self.edges.insert(d);
                }
            }
            None => {
                let msg = format!("I can't find a trait named `{}`.", b.trait_name.to_text());
                self.err("E_UNKNOWN_TRAIT", b.trait_name.span, msg);
            }
        }
        self.walk_type(&b.ty);
    }

    fn walk_type(&mut self, t: &TypeExpr) {
        match t {
            TypeExpr::Named { path, args, span } => {
                match self.r.lookup_type(self.module, path) {
                    Some(TypeRef::Type(tid)) => {
                        if let Some(d) = self.r.ty(tid).def {
                            self.edges.insert(d);
                        }
                    }
                    Some(TypeRef::Alias(a)) => {
                        self.edges.insert(self.r.aliases[a.index()].def);
                    }
                    None => {
                        let names: Vec<String> = self.r.scopes[self.module].types.keys().cloned().collect();
                        let sugg = suggest(&path.name, names.iter());
                        let msg = format!("I can't find a type named `{}`.", path.to_text());
                        let d = self.err("E_UNKNOWN_TYPE", *span, msg);
                        if let Some(s) = sugg {
                            d.hint = Some(format!("Did you mean `{}`?", s));
                            d.repairs.push(crate::diag::RepairEdit {
                                description: format!("use `{}`", s),
                                start: path.span.start,
                                end: path.span.end,
                                replacement: s,
                                required_digest: String::new(),
                                applicability: "maybe-incorrect".into(),
                            });
                        }
                    }
                }
                for a in args {
                    self.walk_type(a);
                }
            }
            TypeExpr::Var(..) => {}
            TypeExpr::Infer(span) => self.unsupported(*span, "The inferred type `_`"),
            TypeExpr::Tuple(items, _) => items.iter().for_each(|i| self.walk_type(i)),
            TypeExpr::Fn { params, ret, row, is_total, span } => {
                if *is_total {
                    self.unsupported(*span, "A `total` function type");
                }
                params.iter().for_each(|p| self.walk_type(p));
                self.walk_type(ret);
                if let Some(r) = row {
                    self.walk_row(r);
                }
            }
            TypeExpr::Record { fields, .. } => fields.iter().for_each(|(_, t)| self.walk_type(t)),
        }
    }

    fn walk_row(&mut self, row: &RowExpr) {
        for l in &row.labels {
            match self.r.lookup_effect(self.module, &l.name) {
                Some(e) => {
                    if let Some(d) = self.r.effect(e).def {
                        self.edges.insert(d);
                    }
                }
                None => {
                    let names: Vec<String> = self.r.scopes[self.module].effects.keys().cloned().collect();
                    let sugg = suggest(&l.name.name, names.iter());
                    let msg = format!("I can't find an effect named `{}`.", l.name.to_text());
                    let d = self.err("E_UNKNOWN_EFFECT", l.span, msg);
                    if let Some(s) = sugg {
                        d.hint = Some(format!("Did you mean `{}`?", s));
                    }
                }
            }
            for a in &l.args {
                self.walk_type(a);
            }
            if let Some(i) = &l.instance {
                self.unsupported(i.span(), "A capability instance `@s`");
            }
        }
    }

    fn unsupported(&mut self, span: Span, what: &str) {
        let d = v02a_unsupported(self.source, span, what);
        self.out.diags.push(d);
    }

    /// Bind a parameter: its (possibly synthesized) name, then the names
    /// of a destructuring pattern.
    fn bind_param(&mut self, p: &Param) {
        self.bind(p.id, &p.name);
        if let Some(pat) = &p.pat {
            self.unsupported(pat.span, "A destructuring parameter");
            self.pat(pat);
        }
    }

    fn resolve_value(&mut self, e: &Expr, path: &Path) {
        if path.qual.is_empty() {
            if let Some(b) = self.lookup_local(&path.name) {
                self.out.res.insert(e.id, Res::Local(LocalId(b)));
                return;
            }
        }
        match self.r.lookup_value(self.module, path) {
            Some(v) => {
                if let ValueRef::Def(d) = v {
                    let k = self.r.def(d).kind;
                    if !k.is_value() || matches!(k, DefKind::Test | DefKind::Prop) {
                        let msg = format!("`{}` is not a value.", path.to_text());
                        self.err("E_NOT_A_VALUE", path.span, msg);
                        return;
                    }
                }
                self.edge_value(v);
                self.out.res.insert(e.id, Res::Value(v));
            }
            None => {
                let mut names: Vec<String> = self.locals.iter().map(|(n, _)| n.clone()).collect();
                let scope = &self.r.scopes[self.module];
                let upper = path.name.chars().next().map(|c| c.is_uppercase()).unwrap_or(false);
                names.extend(scope.values.keys().filter(|k| k.chars().next().map(|c| c.is_uppercase()) == Some(upper)).cloned());
                let sugg = suggest(&path.name, names.iter());
                let what = if upper { "constructor" } else { "variable or function" };
                let msg = format!("I can't find a {} named `{}`.", what, path.to_text());
                let d = self.err("E_UNBOUND", path.span, msg);
                if let Some(s) = sugg {
                    d.hint = Some(format!("Did you mean `{}`?", s));
                    d.repairs.push(crate::diag::RepairEdit {
                        description: format!("use `{}`", s),
                        start: path.span.start,
                        end: path.span.end,
                        replacement: s,
                        required_digest: String::new(),
                        applicability: "maybe-incorrect".into(),
                    });
                } else if path.name == "print_line" || path.name == "print_ln" {
                    d.hint = Some("Use `println`.".into());
                }
            }
        }
    }

    fn expr(&mut self, e: &Expr) {
        match &e.kind {
            ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Str(_) | ExprKind::Bool(_) | ExprKind::Unit | ExprKind::Hole(_) => {}
            ExprKind::Var(p) | ExprKind::Ctor(p) => self.resolve_value(e, p),
            ExprKind::ResultRef => match self.result {
                Some(b) => {
                    self.out.result_of.insert(e.id, b);
                }
                None => {
                    self.err("E_RESULT_OUTSIDE_ENSURES", e.span, "`result` can only be used inside an `ensures` clause.".into());
                }
            },
            ExprKind::Call(f, args) => {
                self.expr(f);
                args.iter().for_each(|a| self.expr(a));
            }
            ExprKind::Field(b, _, _) => self.expr(b),
            ExprKind::Index(b, i) => {
                self.expr(b);
                self.expr(i);
            }
            ExprKind::Unary(op, x) => {
                if *op == UnOp::Neg {
                    self.edge_trait("Num");
                }
                self.expr(x)
            }
            ExprKind::Binary(op, l, r) => {
                match op {
                    BinOp::Mod => self.unsupported(e.span, "The `%` operator"),
                    BinOp::Add | BinOp::Sub | BinOp::Mul => self.edge_trait("Num"),
                    BinOp::Div => self.edge_trait("Real"),
                    BinOp::Concat => self.edge_trait("Concat"),
                    _ => {}
                }
                self.expr(l);
                self.expr(r);
            }
            ExprKind::Lambda(params, body) => {
                let mark = self.locals.len();
                for p in params {
                    if let Some(t) = &p.ty {
                        self.walk_type(t);
                    }
                    self.bind_param(p);
                }
                self.block(body);
                self.locals.truncate(mark);
            }
            ExprKind::If(c, t, els) => {
                self.expr(c);
                self.block(t);
                if let Some(e) = els {
                    self.expr(e);
                }
            }
            ExprKind::Match(s, arms) => {
                self.expr(s);
                for a in arms {
                    let mark = self.locals.len();
                    self.pat(&a.pat);
                    if let Some(g) = &a.guard {
                        self.expr(g);
                    }
                    self.expr(&a.body);
                    self.locals.truncate(mark);
                }
            }
            ExprKind::Handle(body, h) => {
                if let Some((_, _, init)) = &h.state {
                    self.expr(init);
                }
                let hmark = self.locals.len();
                if let Some((id, n, sp)) = &h.as_name {
                    self.unsupported(*sp, "A named handler (`handle ... as h`)");
                    self.bind(*id, n);
                }
                self.expr(body);
                self.locals.truncate(hmark);
                if let Some(f) = &h.finally {
                    self.unsupported(f.span, "A `finally` clause");
                    let mark = self.locals.len();
                    if let Some(p) = &f.param {
                        self.pat(p);
                    }
                    self.expr(&f.body);
                    self.locals.truncate(mark);
                }
                let state_name = h.state.as_ref().map(|(id, n, _)| (*id, n.clone()));
                if let Some((p, b)) = &h.ret {
                    let mark = self.locals.len();
                    if let Some((id, n)) = &state_name {
                        self.bind(*id, n);
                    }
                    self.pat(p);
                    self.expr(b);
                    self.locals.truncate(mark);
                }
                for c in &h.clauses {
                    // Resolve the operation.
                    match self.r.lookup_value(self.module, &c.op) {
                        Some(ValueRef::Op(o)) => {
                            self.out.clause_op.insert(c.resume_id, o);
                            if let Some(d) = self.r.effect(self.r.op(o).effect).def {
                                self.edges.insert(d);
                            }
                        }
                        _ => {
                            if c.op.qual.first().map(|s| s.as_str()) == Some("Div") {
                                self.err(
                                    "E_HANDLE_DIV",
                                    c.op.span,
                                    "The `Div` effect (possible non-termination) cannot be handled: no handler can know whether a computation will finish.".into(),
                                )
                                .hint = Some("Remove this handler; prove termination instead (structural recursion or a `decreases` clause).".into());
                            } else {
                                let msg = format!("`{}` is not an effect operation I know.", c.op.to_text());
                                self.err("E_UNKNOWN_OP", c.op.span, msg);
                            }
                        }
                    }
                    let mark = self.locals.len();
                    self.out.binders.insert(c.resume_id, "resume".into());
                    if let Some((_, n)) = &state_name {
                        self.bind(c.state_id, n);
                    }
                    for p in &c.params {
                        self.pat(p);
                    }
                    self.resume.push(c.resume_id);
                    self.expr(&c.body);
                    self.resume.pop();
                    self.locals.truncate(mark);
                }
            }
            ExprKind::Block(b) => self.block(b),
            ExprKind::Record(fields) => {
                let mut seen = std::collections::HashSet::new();
                for f in fields {
                    if !seen.insert(f.name.clone()) {
                        let msg = format!("The field `{}` appears twice in this record.", f.name);
                        self.err("E_RECORD_DUP", f.name_span, msg);
                    }
                    self.expr(&f.value);
                }
            }
            ExprKind::RecordUpdate(b, fields) => {
                self.expr(b);
                fields.iter().for_each(|f| self.expr(&f.value));
            }
            ExprKind::Array(items) | ExprKind::Tuple(items) => items.iter().for_each(|i| self.expr(i)),
            ExprKind::Ascribe(x, t) => {
                self.expr(x);
                self.walk_type(t);
            }
            ExprKind::Assert(x) => self.expr(x),
            ExprKind::Interp(parts) => {
                self.unsupported(e.span, "String interpolation");
                for p in parts {
                    if let InterpPart::Expr(x) = p {
                        self.expr(x);
                    }
                }
            }
            ExprKind::For { pat, iter, body } => {
                self.unsupported(e.span, "A `for` loop");
                self.expr(iter);
                let mark = self.locals.len();
                self.pat(pat);
                self.block(body);
                self.locals.truncate(mark);
            }
            ExprKind::While { cond, body } => {
                self.unsupported(e.span, "A `while` loop");
                self.expr(cond);
                self.block(body);
            }
            ExprKind::Break => self.unsupported(e.span, "`break`"),
            ExprKind::Continue => self.unsupported(e.span, "`continue`"),
            ExprKind::Return(x) => {
                self.unsupported(e.span, "`return`");
                if let Some(x) = x {
                    self.expr(x);
                }
            }
            ExprKind::Try(x) => {
                self.unsupported(e.span, "The postfix `?` operator");
                self.expr(x);
            }
            ExprKind::Placeholder => self.unsupported(e.span, "The pipe placeholder `_`"),
            ExprKind::StructLit { base, fields, .. } => {
                self.unsupported(e.span, "A struct literal");
                if let Some(b) = base {
                    self.expr(b);
                }
                fields.iter().for_each(|f| self.expr(&f.value));
            }
            ExprKind::Resume(args) => {
                match self.resume.last() {
                    Some(b) => {
                        self.out.resume_of.insert(e.id, *b);
                    }
                    None => {
                        self.err("E_RESUME_OUTSIDE_HANDLER", e.span, "`resume` can only be used inside an effect handler clause.".into());
                    }
                }
                args.iter().for_each(|a| self.expr(a));
            }
        }
    }

    fn block(&mut self, b: &Block) {
        let mark = self.locals.len();
        for s in &b.stmts {
            match s {
                Stmt::Let { pat, ty, value, .. } => {
                    if let Some(t) = ty {
                        self.walk_type(t);
                    }
                    self.expr(value);
                    self.pat(pat);
                }
                Stmt::With { pat, expr, span } => {
                    self.expr(expr);
                    if let Some(p) = pat {
                        self.unsupported(*span, "`with pat <- ...`");
                        self.pat(p);
                    }
                }
                Stmt::Var { id, name, ty, value, span, .. } => {
                    self.unsupported(*span, "A `var` binding");
                    if let Some(t) = ty {
                        self.walk_type(t);
                    }
                    self.expr(value);
                    self.bind(*id, name);
                }
                Stmt::Assign { target, value, span, .. } => {
                    self.unsupported(*span, "Assignment");
                    match self.lookup_local(&target.name) {
                        Some(b) => {
                            self.out.res.insert(target.id, Res::Local(LocalId(b)));
                        }
                        None => {
                            let msg = format!("I can't find a variable named `{}` to assign to.", target.name);
                            self.err("E_UNBOUND", target.name_span, msg);
                        }
                    }
                    target.indices.iter().for_each(|i| self.expr(i));
                    self.expr(value);
                }
                Stmt::Fn(f) => {
                    self.bind(f.id, &f.name);
                    self.out.local_fns.insert(f.id, self.def);
                    self.walk_fn(f, true);
                }
                Stmt::Expr(e) => self.expr(e),
            }
        }
        if let Some(t) = &b.tail {
            self.expr(t);
        }
        self.locals.truncate(mark);
    }

    fn pat(&mut self, p: &Pat) {
        match &p.kind {
            PatKind::Var(n) => self.bind(p.id, n),
            PatKind::As(n, inner) => {
                self.bind(p.id, n);
                self.pat(inner);
            }
            PatKind::Ctor(path, args) => {
                match self.r.lookup_value(self.module, path) {
                    Some(ValueRef::Ctor(c)) => {
                        self.out.pat_ctor.insert(p.id, c);
                        self.edge_value(ValueRef::Ctor(c));
                    }
                    _ => {
                        let names: Vec<String> = self.r.scopes[self.module]
                            .values
                            .iter()
                            .filter(|(_, v)| matches!(v, ValueRef::Ctor(_)))
                            .map(|(k, _)| k.clone())
                            .collect();
                        let sugg = suggest(&path.name, names.iter());
                        let msg = format!("I can't find a constructor named `{}`.", path.to_text());
                        let d = self.err("E_UNBOUND", path.span, msg);
                        if let Some(s) = sugg {
                            d.hint = Some(format!("Did you mean `{}`?", s));
                        }
                    }
                }
                args.iter().for_each(|a| self.pat(a));
            }
            PatKind::Tuple(items) => items.iter().for_each(|i| self.pat(i)),
            PatKind::Record(fields, _) => {
                for (name, sub, id) in fields {
                    match sub {
                        Some(sp) => self.pat(sp),
                        None => self.bind(*id, name),
                    }
                }
            }
            _ => {}
        }
    }
}
