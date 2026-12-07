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

id_type!(DefId, TypeId, CtorId, EffectId, OpId, TraitId, ImplId, AliasId, BuiltinId, RowAliasId);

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

/// `row Console = {Stdout, Stderr, Stdin}`.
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

/// Every built-in function: (name, module, signature, bounds, doc).
pub const BUILTINS: &[(&str, Option<&str>, &str, &[(&str, &str)], &str)] = &[
    ("show", None, "(a) -> String", &[("Show", "a")], "Render any function-free value as text."),
    ("cmp", None, "(a, a) -> Ordering", &[("Ord", "a")], "Total order (NumPy order on Float leaves at any depth: `-0.0` equals `0.0`, `NaN` equals `NaN` and sorts last)."),
    ("approx", None, "(Float, Float, Float) -> Bool", &[], "approx(a, b, tol): |a - b| <= tol."),
    ("to_float", None, "(Int) -> Float", &[], "Convert an Int to a Float."),
    ("to_int", None, "(Float) -> Int", &[], "Truncate toward zero; traps on NaN or overflow."),
    ("quot", None, "(Int, Int) -> Int", &[], "Integer division truncating toward zero; traps on zero."),
    ("rem", None, "(Int, Int) -> Int", &[], "Remainder (sign of the dividend); traps on zero."),
    ("bit_xor", None, "(Int, Int) -> Int", &[], "Bitwise exclusive or."),
    ("bit_and", None, "(Int, Int) -> Int", &[], "Bitwise and."),
    ("bit_shr", None, "(Int, Int) -> Int", &[], "Logical shift right; traps unless 0 <= n < 64."),
    ("bit_shl", None, "(Int, Int) -> Int", &[], "Shift left; traps unless 0 <= n < 64."),
    ("len", None, "(Array[a]) -> Int", &[], "Number of elements (`len(s)` on a String is `str::len`, its UTF-8 byte length)."),
    ("range", Some("array"), "(Int, Int) -> Array[Int]", &[], "array::range(lo, hi) = [lo, lo + 1, ..., hi - 1] (the eager form of the lazy `range`)."),
    ("sum", Some("array"), "(Array[Float]) -> Float", &[], "Sum of a Float array."),
    ("dot", Some("array"), "(Array[Float], Array[Float]) -> Float", &[], "Dot product; traps on length mismatch."),
    ("scale", Some("array"), "(Float, Array[Float]) -> Array[Float]", &[], "Multiply every element by a factor."),
    ("len", Some("str"), "(String) -> Int", &[], "Length in UTF-8 bytes (O(1))."),
    ("char_len", Some("str"), "(String) -> Int", &[], "Number of Unicode scalar values."),
    ("chars", Some("str"), "(String) -> Array[String]", &[], "The Unicode scalar values, each as a one-character string."),
    ("slice", Some("str"), "(String, Int, Int) -> String", &[], "str::slice(s, start, end): the Unicode scalar values [start, end); traps when out of range."),
    ("starts_with", Some("str"), "(String, String) -> Bool", &[], "Whether the string begins with `prefix`."),
    ("ends_with", Some("str"), "(String, String) -> Bool", &[], "Whether the string ends with `suffix`."),
    ("contains", Some("str"), "(String, String) -> Bool", &[], "Whether `sub` occurs in the string."),
    ("trim", Some("str"), "(String) -> String", &[], "The string without leading and trailing whitespace."),
    ("split", Some("str"), "(String, String) -> Array[String]", &[], "The pieces between occurrences of `sep` (Python `str.split(sep)`; traps on an empty `sep`)."),
    ("join", Some("str"), "(Array[String], String) -> String", &[], "str::join(xs, sep): the strings with `sep` between them."),
    ("parse_int", Some("prim"), "(String) -> Option[Int]", &[], "Internal: the decimal Int in the (trimmed) string, if any."),
    ("parse_float", Some("prim"), "(String) -> Option[Float]", &[], "Internal: the Float in the (trimmed) string, if any."),
    ("set", Some("prim"), "(Array[a], Int, a) -> Array[a]", &[], "Internal: a copy with one element replaced (in place when unique); traps when out of range."),
    ("debug_trace", None, "(String, a) -> a", &[("Show", "a")], "Dev-only: print `label: value` to stderr and return the value (a compile error in `--release`)."),
    ("open_read_dir", Some("fs"), "(String, (Unit) -> a) -> a", &[], "with dir <- fs::open_read_dir(path); scoped read-only directory capability `ReadDir@s`."),
    ("open_write_dir", Some("fs"), "(String, (Unit) -> a) -> a", &[], "with dir <- fs::open_write_dir(path); scoped writable directory capability `WriteDir@s`."),
    ("push", None, "(Array[a], a) -> Array[a]", &[], "Copy with one element appended (in place when unique)."),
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
    /// A `std` sub-module (`dict`, `array`, `fs`, ...): index into
    /// [`Resolved::std_subs`].
    StdSub(u32),
}

/// The `std` sub-modules. Their functions are prelude definitions named
/// `<sub>__<name>` (or builtins with `module: Some(sub)`).
/// The one method a hand-written impl of a core trait provides (v0.2a): the
/// owner of a nominal type may replace the derived `Eq`, `Ord`, `Show`,
/// `Display` or `Arbitrary` with its own. These methods are not values in
/// scope (`eq`, `cmp`, `show` stay the prelude's generic functions); `==`,
/// `<`, `show(...)` and friends dispatch to them.
fn core_trait_methods(name: &str) -> Vec<OpSig> {
    let (m, params, ret, row): (&str, &[(&str, &str)], &str, Option<&str>) = match name {
        "Eq" => ("eq", &[("x", "a"), ("y", "a")], "Bool", None),
        "Ord" => ("cmp", &[("x", "a"), ("y", "a")], "Ordering", None),
        "Show" => ("show", &[("x", "a")], "String", None),
        "Display" => ("display", &[("x", "a")], "String", None),
        _ => ("arbitrary", &[("size", "Int")], "a", Some("{Rand}")),
    };
    let mut next = 0u32;
    let ty = |t: &str, next: &mut u32| crate::parser::parse_type_str(t, next).expect("core trait signature");
    vec![OpSig {
        name: m.into(),
        params: params.iter().map(|(n, t)| (n.to_string(), ty(t, &mut next))).collect(),
        ret: ty(ret, &mut next),
        row: row.map(|rw| crate::parser::parse_row_str(rw, &mut next).expect("core trait row")),
        span: Span::DUMMY,
        modifier: None,
        attrs: vec![],
        is_total: true,
        default_body: None,
    }]
}

pub const STD_SUBS: &[&str] = &["array", "dict", "set", "sorted_dict", "sorted_set", "fs", "list", "option", "result", "range", "runtime_stats", "str", "error", "io_error"];

/// A `std` sub-module only the prelude itself can name (compiler helpers
/// behind public prelude functions, such as `prim::parse_int`).
pub const STD_PRIVATE_SUB: &str = "prim";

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
    fn absorb(&mut self, other: &ModScope) {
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
    /// `std` sub-module scopes (see [`STD_SUBS`]).
    pub std_subs: Vec<(String, ModScope)>,
    /// Binders declared `var` (including handler state in var mode).
    pub var_binders: HashSet<NodeId>,
    /// Handler state binders that are read-only (`return` and `finally`).
    pub readonly_state: HashSet<NodeId>,
    /// `with` statement (its call expression id) → what crosses it.
    pub with_crossings: HashMap<NodeId, WithCrossing>,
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

    pub fn lookup_row_alias(&self, m: usize, path: &Path) -> Option<RowAliasId> {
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

/// Names a Python programmer (or a v0.1/v0.2a program) reaches for that Ker
/// spells differently: a hint, and a direct replacement when one exists.
/// Checked before edit-distance suggestions, which would offer `sqrt` for
/// `sort`-like typos or `le` for `len`-like ones.
fn renamed_name_hint(qual: &[&str], name: &str) -> Option<(String, Option<String>)> {
    let to = |r: &str, why: &str| Some((format!("{} Use `{}`.", why, r), Some(r.to_string())));
    if qual == ["map"] {
        return Some((
            "`std::map` was removed: use `Dict[k, v]` (`[k: v]` literals, `d[k]`, `d.get(k)`, `d.get_or(k, default)`, `dict::insert`) or `SortedDict[k, v]` for key order.".into(),
            None,
        ));
    }
    if matches!(qual, ["dict"] | ["sorted_dict"]) && name == "find_or" {
        return to(&format!("{}::get_or", qual[0]), "`find_or` was renamed `get_or`.");
    }
    if !qual.is_empty() {
        return None;
    }
    match name {
        "sorted" => to("sort", "Ker's `sort` returns a new sorted array (Python's `sorted`)."),
        "abs_int" | "abs_float" => to("abs", "`abs` is generic over numbers."),
        "min_int" => to("min", "`min` is generic over `Ord`."),
        "max_int" => to("max", "`max` is generic over `Ord`."),
        "str_len" => to("str::char_len", "`str_len` was removed; `str::char_len` counts characters (`len(s)` counts UTF-8 bytes)."),
        "str_slice" => to("str::slice", "`str_slice` moved into the `str` module."),
        "find_or" => to("dict::get_or", "`find_or` was renamed `get_or` (or call `d.get_or(key, default)`)."),
        "append" => to("push", "Ker arrays are values: `push(xs, x)` returns the longer array."),
        "length" | "size" | "count" => to("len", "Ker spells it `len`."),
        "startswith" | "starts_with" => to("str::starts_with", "String functions live in `str` (or call `s.starts_with(prefix)`)."),
        "endswith" | "ends_with" => to("str::ends_with", "String functions live in `str` (or call `s.ends_with(suffix)`)."),
        "strip" | "trim" => to("str::trim", "String functions live in `str` (or call `s.trim()`)."),
        "split" | "join" | "contains" | "parse_int" | "parse_float" => {
            to(&format!("str::{}", name), &format!("String functions live in `str` (or call `s.{}(...)`).", name))
        }
        "int" => Some(("Ker has no `int(...)`: `to_int(x)` truncates a Float, `str::parse_int(s)` parses text into a `Result`.".into(), None)),
        "float" => Some(("Ker has no `float(...)`: `to_float(n)` converts an Int, `str::parse_float(s)` parses text into a `Result`.".into(), None)),
        "str" => to("show", "Ker turns a value into text with `show` (or `\"{x}\"` interpolation)."),
        "items" => to("dict::entries", "A dict's key/value pairs are `dict::entries(d)`."),
        "set" => Some(("`set(xs, i, v)` was removed: on a `var`, write `xs[i] = v`.".into(), None)),
        "dot" | "scale" => to(&format!("array::{}", name), &format!("`{}` moved to `array::{}` (it is no longer in the bare prelude).", name, name)),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Construction

pub fn resolve(modules: Vec<LoadedModule>) -> Resolved {
    resolve_with(modules, false)
}

/// Resolve for a build profile: `release` makes `debug_trace` an error.
pub fn resolve_with(modules: Vec<LoadedModule>, release: bool) -> Resolved {
    let mut r = Resolved { modules, release, ..Default::default() };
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
        ("I8", BuiltinType::I8, 0),
        ("I16", BuiltinType::I16, 0),
        ("I32", BuiltinType::I32, 0),
        ("F32", BuiltinType::F32, 0),
        ("U8", BuiltinType::U8, 0),
        ("U16", BuiltinType::U16, 0),
        ("U32", BuiltinType::U32, 0),
        ("U64", BuiltinType::U64, 0),
        ("Char", BuiltinType::Char, 0),
        ("Bytes", BuiltinType::Bytes, 0),
        ("Never", BuiltinType::Never, 0),
        ("Bool", BuiltinType::Bool, 0),
        ("String", BuiltinType::String, 0),
        ("Unit", BuiltinType::Unit, 0),
        ("Array", BuiltinType::Array, 1),
    ];
    let mut prelude = ModScope::default();
    for (name, bt, arity) in builtin_types {
        let id = TypeId(r.types.len() as u32);
        let params = match arity {
            0 => vec![],
            1 => vec!["a".to_string()],
            _ => vec!["k".to_string(), "v".to_string()],
        };
        let param_kinds = vec![Kind::Type; params.len()];
        r.types.push(TypeInfo { id, def: None, name: name.to_string(), params, param_kinds, is_struct: false, ctors: vec![], opaque: false, module: r.std_module, builtin: Some(bt), derives: vec![] });
        prelude.types.insert(name.to_string(), TypeRef::Type(id));
        match bt {
            BuiltinType::Int => r.ty_int = id,
            BuiltinType::Float => r.ty_float = id,
            BuiltinType::Bool => r.ty_bool = id,
            BuiltinType::String => r.ty_string = id,
            BuiltinType::Unit => r.ty_unit = id,
            BuiltinType::Array => r.ty_array = id,
            BuiltinType::I8
            | BuiltinType::I16
            | BuiltinType::I32
            | BuiltinType::F32
            | BuiltinType::U8
            | BuiltinType::U16
            | BuiltinType::U32
            | BuiltinType::U64
            | BuiltinType::Char
            | BuiltinType::Bytes
            | BuiltinType::Never => {}
        }
    }
    // `I64` and `F64` are the same types as `Int` and `Float`.
    prelude.types.insert("I64".into(), TypeRef::Type(r.ty_int));
    prelude.types.insert("F64".into(), TypeRef::Type(r.ty_float));
    // Diverge: the hidden may-diverge effect. Unhandleable, no operations;
    // `Div` is the legacy v0.1 spelling.
    let div = EffectId(0);
    r.effects.push(EffectInfo {
        id: div,
        def: None,
        name: crate::types::DIVERGE.into(),
        label: crate::types::DIVERGE.into(),
        params: vec![],
        param_kinds: vec![],
        ops: vec![],
        is_div: true,
        host: false,
        is_cap: false,
        thread_safe: true,
        module: r.std_module,
    });
    r.div_effect = div;
    prelude.effects.insert("Div".into(), div);
    prelude.effects.insert(crate::types::DIVERGE.into(), div);
    // Structural traits.
    for name in ["Eq", "Ord", "Show", "Display", "Arbitrary"] {
        let id = TraitId(r.traits.len() as u32);
        let methods = core_trait_methods(name);
        r.traits.push(TraitInfo { id, def: None, name: name.into(), param: "a".into(), methods, structural: true, param_kinds: vec![Kind::Type], builtin_pred: None, module: r.std_module, supertraits: vec![], assoc_types: vec![] });
        prelude.traits.insert(name.into(), id);
    }
    // Built-in kind-general predicates (sealed: no user impls).
    for (name, pred, kind) in [
        ("OneShot", BuiltinPred::OneShot, Kind::EffectRow),
        ("ThreadSafe", BuiltinPred::ThreadSafe, Kind::EffectRow),
        ("Send", BuiltinPred::Send, Kind::Type),
        ("Data", BuiltinPred::Data, Kind::Type),
    ] {
        let id = TraitId(r.traits.len() as u32);
        r.traits.push(TraitInfo { id, def: None, name: name.into(), param: "a".into(), methods: vec![], structural: false, param_kinds: vec![kind], builtin_pred: Some(pred), module: r.std_module, supertraits: vec![], assoc_types: vec![] });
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
            Some(sub) => {
                let i = std_sub_index(&mut r, sub);
                r.std_subs[i].1.values.insert(name.to_string(), ValueRef::Builtin(id));
            }
        }
    }
    for sub in STD_SUBS {
        let i = std_sub_index(&mut r, sub);
        prelude.modules.insert(sub.to_string(), ModRef::StdSub(i as u32));
    }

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
                ItemKind::Use(_) => {}
                ItemKind::Row(ra) => {
                    let id = RowAliasId(r.row_aliases.len() as u32);
                    r.row_aliases.push(RowAliasInfo { id, name: ra.name.clone(), params: ra.params.clone(), row: ra.row.clone(), module: m, source, name_span: ra.name_span });
                    dup(&mut diags, own[m].rows.contains_key(&ra.name) || own[m].effects.contains_key(&ra.name), &ra.name, ra.name_span);
                    own[m].rows.insert(ra.name.clone(), id);
                    if ra.vis.is_pub() {
                        r.exports[m].rows.insert(ra.name.clone(), id);
                    }
                }
                ItemKind::Type(_) | ItemKind::Struct(_) => {
                    // A `struct` is a type with one named-field constructor
                    // named like the type.
                    let (name, name_span, vis, opaque, params, variants): (String, Span, Visibility, bool, Vec<String>, Vec<(String, Vec<TypeExpr>, Option<Vec<String>>, Span)>) = match &item.kind {
                        ItemKind::Type(t) => (
                            t.name.clone(),
                            t.name_span,
                            t.vis,
                            t.opaque,
                            t.params.clone(),
                            t.variants
                                .iter()
                                .map(|v| {
                                    let names = match &v.fields {
                                        VariantFields::Named(fs) => Some(fs.iter().map(|f| f.name.clone()).collect()),
                                        VariantFields::Tuple(_) => None,
                                    };
                                    (v.name.clone(), v.fields.types().into_iter().cloned().collect(), names, v.span)
                                })
                                .collect(),
                        ),
                        ItemKind::Struct(st) => (
                            st.name.clone(),
                            st.name_span,
                            st.vis,
                            st.opaque,
                            st.params.clone(),
                            vec![(st.name.clone(), st.fields.iter().map(|f| f.ty.clone()).collect(), Some(st.fields.iter().map(|f| f.name.clone()).collect()), st.name_span)],
                        ),
                        _ => unreachable!(),
                    };
                    let is_struct = matches!(item.kind, ItemKind::Struct(_));
                    let d = add_def(&mut r, DefKind::Type, name.clone(), vis.is_pub(), None, item.span);
                    let tid = TypeId(r.types.len() as u32);
                    r.defs[d.index()].type_id = Some(tid);
                    let mut ctors = Vec::new();
                    let mut uses = Vec::new();
                    for (tag, (vname, fields, names, vspan)) in variants.into_iter().enumerate() {
                        if let Some(ns) = &names {
                            let mut seen = HashSet::new();
                            for n in ns {
                                if !seen.insert(n.clone()) {
                                    diags.push(Diagnostic::error("E_DUPLICATE", source, vspan, format!("The field `{}` is declared more than once in `{}`.", n, vname)));
                                }
                            }
                        }
                        fields.iter().for_each(|f| type_var_uses(f, &mut uses));
                        let cid = CtorId(r.ctors.len() as u32);
                        r.ctors.push(CtorInfo { id: cid, type_id: tid, tag: tag as u32, name: vname.clone(), fields, field_names: names, span: vspan });
                        ctors.push(cid);
                        dup(&mut diags, own[m].values.contains_key(&vname), &vname, vspan);
                        own[m].values.insert(vname.clone(), ValueRef::Ctor(cid));
                        if vis.is_pub() && !opaque {
                            r.exports[m].values.insert(vname.clone(), ValueRef::Ctor(cid));
                        }
                    }
                    let param_kinds = param_kinds_from(&params, &uses);
                    let derives: Vec<String> = match &item.kind {
                        ItemKind::Type(t) => t.derives.iter().map(|p| p.name.clone()).collect(),
                        ItemKind::Struct(st) => st.derives.iter().map(|p| p.name.clone()).collect(),
                        _ => vec![],
                    };
                    r.types.push(TypeInfo { id: tid, def: Some(d), name: name.clone(), params, param_kinds, is_struct, ctors, opaque, module: m, builtin: None, derives });
                    dup(&mut diags, own[m].types.contains_key(&name), &name, name_span);
                    own[m].types.insert(name.clone(), TypeRef::Type(tid));
                    if vis.is_pub() {
                        r.exports[m].types.insert(name.clone(), TypeRef::Type(tid));
                    }
                }
                ItemKind::Alias(a) => {
                    let d = add_def(&mut r, DefKind::Alias, a.name.clone(), a.vis.is_pub(), None, item.span);
                    let aid = AliasId(r.aliases.len() as u32);
                    r.defs[d.index()].alias_id = Some(aid);
                    let mut uses = Vec::new();
                    type_var_uses(&a.ty, &mut uses);
                    let param_kinds = param_kinds_from(&a.params, &uses);
                    r.aliases.push(AliasInfo { id: aid, def: d, name: a.name.clone(), params: a.params.clone(), param_kinds, ty: a.ty.clone(), module: m });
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
                    let host = is_std && matches!(e.name.as_str(), "Stdout" | "Stderr" | "Stdin" | "ReadFS" | "WriteFS" | "Clock" | "Rand" | "RuntimeStats");
                    // Thread-safety metadata: the host console streams, file
                    // system and clock are certified thread-safe; the
                    // context-bound RNG, the runtime counters, user effects
                    // and capability handles are not.
                    let thread_safe = is_std && matches!(e.name.as_str(), "Stdout" | "Stderr" | "Stdin" | "ReadFS" | "WriteFS" | "Clock");
                    // Row labels identify effects, so they must be unique:
                    // an entry-module `Throw` next to std's `Throw` gets its
                    // own label (shown as `Throw`; see `types::label_name`).
                    let mut label = format!("{}{}", qual_prefix, e.name);
                    if r.effects.iter().any(|x| x.label == label) {
                        label = format!("{}#{}", label, eid.0);
                    }
                    let mut uses = Vec::new();
                    for op in &e.ops {
                        op.params.iter().for_each(|(_, t)| type_var_uses(t, &mut uses));
                        type_var_uses(&op.ret, &mut uses);
                        if let Some(rw) = &op.row {
                            row_var_uses(rw, &mut uses);
                        }
                    }
                    let param_kinds = param_kinds_from(&e.params, &uses);
                    r.effects.push(EffectInfo { id: eid, def: Some(d), name: e.name.clone(), label, params: e.params.clone(), param_kinds, ops, is_div: false, host, is_cap: e.is_cap, thread_safe, module: m });
                    dup(&mut diags, own[m].effects.contains_key(&e.name) || own[m].rows.contains_key(&e.name), &e.name, e.name_span);
                    own[m].effects.insert(e.name.clone(), eid);
                    if e.vis.is_pub() {
                        r.exports[m].effects.insert(e.name.clone(), eid);
                    }
                }
                ItemKind::Trait(t) => {
                    let d = add_def(&mut r, DefKind::Trait, t.name.clone(), t.vis.is_pub(), None, item.span);
                    let tid = TraitId(r.traits.len() as u32);
                    r.defs[d.index()].trait_id = Some(tid);
                    let mut uses = Vec::new();
                    for meth in &t.methods {
                        meth.params.iter().for_each(|(_, ty)| type_var_uses(ty, &mut uses));
                        type_var_uses(&meth.ret, &mut uses);
                    }
                    let param_kinds = param_kinds_from(std::slice::from_ref(&t.param), &uses);
                    let assoc_types = t.assoc_types.iter().map(|(n, _)| n.clone()).collect();
                    r.traits.push(TraitInfo { id: tid, def: Some(d), name: t.name.clone(), param: t.param.clone(), methods: t.methods.clone(), structural: false, param_kinds, builtin_pred: None, module: m, supertraits: vec![], assoc_types });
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
                    // `std` sub-module functions: `dict__insert` is `dict::insert`.
                    if is_std {
                        if let Some((sub, rest)) = f.name.split_once("__") {
                            if STD_SUBS.contains(&sub) && !rest.is_empty() {
                                let i = std_sub_index(&mut r, sub);
                                r.std_subs[i].1.values.insert(rest.to_string(), ValueRef::Def(d));
                                r.defs[d.index()].name = format!("{}::{}", sub, rest);
                                r.defs[d.index()].qualified = format!("{}::{}", sub, rest);
                            }
                        }
                    }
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

    // Build effective scopes: prelude, then own items and imports. Module
    // definitions and explicit imports silently shadow the prelude (so the
    // prelude can grow without breaking programs). Modules are processed
    // dependencies first, so `pub use` re-exports are visible to importers;
    // the module graph must be acyclic (`E_MODULE_CYCLE`).
    let std = r.std_module;
    let mut std_layer = prelude.clone();
    std_layer.absorb(&r.exports[std]);
    let order = module_order(&r, &mut diags);
    for m in order {
        let mut scope = std_layer.clone();
        if m == std {
            scope.absorb(&own[m]);
            let i = std_sub_index(&mut r, STD_PRIVATE_SUB);
            scope.modules.insert(STD_PRIVATE_SUB.to_string(), ModRef::StdSub(i as u32));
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
                let mut imported = ModScope::default();
                apply_use(&r, &u, &scope, &mut imported, source, &mut diags);
                scope.absorb(&imported);
                if u.vis.is_pub() {
                    // `pub use`: re-export what was imported.
                    r.exports[m].absorb(&imported);
                }
            }
            // Own items win over imports.
            scope.absorb(&own[m]);
        }
        r.scopes[m] = scope;
    }

    // Resolve supertraits.
    for t in 0..r.traits.len() {
        let Some(d) = r.traits[t].def else { continue };
        let m = r.def(d).module;
        let source = r.def(d).source;
        if let ItemKind::Trait(decl) = &r.item(d).kind {
            let mut sups = Vec::new();
            for b in decl.supertraits.clone() {
                match r.lookup_trait(m, &b.trait_name) {
                    Some(st) => sups.push(st),
                    None => diags.push(Diagnostic::error("E_UNKNOWN_TRAIT", source, b.trait_name.span, format!("I can't find a trait named `{}`.", b.trait_name.to_text()))),
                }
            }
            r.traits[t].supertraits = sups;
        }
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
        let mut w = Walker {
            r: &r,
            module: r.def(def).module,
            source: r.def(def).source,
            def,
            locals: Vec::new(),
            resume: Vec::new(),
            resume_abort: Vec::new(),
            result_ids: HashSet::new(),
            edges: BTreeSet::new(),
            out: &mut out,
            frames: Vec::new(),
            var_depth: HashMap::new(),
            clause_state: Vec::new(),
        };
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
    r.struct_ctor = out.struct_ctor;
    r.var_binders = out.var_binders;
    r.readonly_state = out.readonly_state;
    r.with_crossings = out.with_crossings;
    r.state_var_handlers = out.state_var_handlers;
    r.pipe_placeholders = out.pipe_placeholders;
    r.field_binders = out.field_binders;
    r.default_params = out.default_params;
    r.graph = DepGraph::new(edges);
    check_declared_type_vars(&r, &mut diags);
    r.cyclic_aliases = check_alias_cycles(&r, &mut diags);
    r.cyclic_row_aliases = check_row_aliases(&r, &mut diags);
    // C1 (`check_cyclic_constants`) needs the trait-dispatch edges, which
    // only type checking can find; the driver runs it afterwards.
    r.diagnostics = diags;
    r
}

/// Index of the `std` sub-module `name` in [`Resolved::std_subs`] (created
/// on first use).
fn std_sub_index(r: &mut Resolved, name: &str) -> usize {
    match r.std_subs.iter().position(|(n, _)| n == name) {
        Some(i) => i,
        None => {
            r.std_subs.push((name.to_string(), ModScope::default()));
            r.std_subs.len() - 1
        }
    }
}

/// The diagnostic for v0.2a syntax that parses (and formats) but that the
/// checker and evaluator do not support yet: it lands in a later v0.2a wave.
pub fn v02a_unsupported(source: SourceId, span: Span, what: &str) -> Diagnostic {
    Diagnostic::error("E_UNSUPPORTED", source, span, format!("{} is recognized by the parser but not yet supported by the checker (it lands later in Ker v0.2a).", what))
}

/// Report the declaration-level v0.2a features of an item that are not yet
/// checked (structs, row aliases, `pub use`, attributes, operation
/// modifiers, capability effects, associated types, ...).
/// The diagnostic for an attribute reserved for a later milestone.
fn reserved_attr(source: SourceId, a: &Attr) -> Option<Diagnostic> {
    let milestone = match a.kind {
        AttrKind::Fbip(_) => "v0.2b",
        AttrKind::Tco => "v0.3",
        AttrKind::Kernel => "v0.8",
    };
    Some(Diagnostic::error(
        "E_RESERVED_ATTRIBUTE",
        source,
        a.span,
        format!("The attribute `{}` is reserved: its checker is supported in milestone {} (it is not available in Ker v0.2a).", a.to_text(), milestone),
    ))
}

fn v02a_item_gate(kind: &ItemKind, source: SourceId, diags: &mut Vec<Diagnostic>) {
    let mut reserved: Vec<Diagnostic> = Vec::new();
    let mut gate = |span: Span, what: &str| diags.push(v02a_unsupported(source, span, what));
    let fn_gate = |f: &FnDecl, _gate: &mut dyn FnMut(Span, &str), reserved: &mut Vec<Diagnostic>| {
        for a in &f.attrs {
            reserved.extend(reserved_attr(source, a));
        }
    };
    match kind {
        ItemKind::Effect(e) => {
            for op in &e.ops {
                for a in &op.attrs {
                    match reserved_attr(source, a) {
                        Some(d) => reserved.push(d),
                        None => gate(a.span, "An attribute on an effect operation"),
                    }
                }
            }
        }
        ItemKind::Trait(t) => {
            for m in &t.methods {
                for a in &m.attrs {
                    reserved.extend(reserved_attr(source, a));
                }
            }
        }
        ItemKind::Impl(i) => {
            for f in &i.methods {
                fn_gate(f, &mut gate, &mut reserved);
            }
        }
        ItemKind::Fn(f) => fn_gate(f, &mut gate, &mut reserved),
        _ => {}
    }
    diags.extend(reserved);
}

/// Kind of each declared parameter: the kind of its first use (a record
/// rest is a record row, an effect-row rest an effect row), else `Type`.
pub fn param_kinds_from(params: &[String], uses: &[(String, Kind, Span)]) -> Vec<Kind> {
    params.iter().map(|p| uses.iter().find(|(n, _, _)| n == p).map(|(_, k, _)| *k).unwrap_or(Kind::Type)).collect()
}

/// Modules in dependency order (each after the modules it `use`s), with
/// `E_MODULE_CYCLE` reported for every `use` that closes a cycle. The
/// module graph within a package must be a DAG.
fn module_order(r: &Resolved, diags: &mut Vec<Diagnostic>) -> Vec<usize> {
    let n = r.modules.len();
    let find = |p: &[String]| r.modules.iter().position(|m| m.path == p);
    // Edges: module → (used module, span of the `use`).
    let mut edges: Vec<Vec<(usize, Span)>> = vec![Vec::new(); n];
    for (m, module) in r.modules.iter().enumerate() {
        for item in &module.ast.items {
            if let ItemKind::Use(u) = &item.kind {
                if u.path.first().map(|s| s.as_str()) == Some(STD_MODULE) {
                    continue;
                }
                let target = find(&u.path).or_else(|| if u.path.len() >= 2 { find(&u.path[..u.path.len() - 1]) } else { None });
                if let Some(t) = target {
                    edges[m].push((t, u.span));
                }
            }
        }
    }
    let graph = DepGraph::new(edges.iter().map(|es| es.iter().map(|(t, _)| DefId(*t as u32)).collect()).collect());
    for comp in &graph.sccs {
        let cyclic = comp.len() > 1 || edges[comp[0].index()].iter().any(|(t, _)| *t == comp[0].index());
        if !cyclic {
            continue;
        }
        let members: Vec<usize> = comp.iter().map(|d| d.index()).collect();
        let names: Vec<String> = members.iter().map(|m| if r.modules[*m].path.is_empty() { "<main>".to_string() } else { r.modules[*m].path.join("::") }).collect();
        for m in &members {
            for (t, span) in &edges[*m] {
                if members.contains(t) {
                    diags.push(
                        Diagnostic::error(
                            "E_MODULE_CYCLE",
                            r.modules[*m].source,
                            *span,
                            format!("This `use` closes a cycle between modules ({}): modules in a package must form an acyclic graph.", names.join(", ")),
                        )
                        .with_hint("Move the shared definitions into a module that both can `use`."),
                    );
                }
            }
        }
    }
    // Tarjan emits components dependencies first.
    let mut order: Vec<usize> = graph.sccs.iter().flat_map(|c| c.iter().map(|d| d.index())).collect();
    // The prelude comes first regardless.
    order.retain(|m| *m != r.std_module);
    order.insert(0, r.std_module);
    order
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
                out.push((v.clone(), Kind::RecordRow, *span));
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
        out.push((v.clone(), Kind::EffectRow, rw.span));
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
                let (was, now) = (k.describe(), kind.describe());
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
                ItemKind::Struct(st) => {
                    // A struct's fields, like a `type`'s constructor fields,
                    // may only use the declared parameters.
                    let mut uses = Vec::new();
                    st.fields.iter().for_each(|f| type_var_uses(&f.ty, &mut uses));
                    let what = format!("`struct {}`", st.name);
                    let fix = format!("Declare it as a parameter: `struct {}[{}] {{ ... }}`.", st.name, st.params.iter().map(|p| p.as_str()).chain(std::iter::once("{}")).collect::<Vec<_>>().join(", "));
                    undeclared(diags, source, &uses, &st.params, &what, &fix);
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

/// Row aliases: every label must name an effect or another row alias, an
/// instance (`@s`) may not be applied to a row alias, and expansion must
/// terminate (`E_CYCLIC_ALIAS`). Returns the aliases on a cycle.
fn check_row_aliases(r: &Resolved, diags: &mut Vec<Diagnostic>) -> HashSet<RowAliasId> {
    let mut cyclic = HashSet::new();
    for ra in &r.row_aliases {
        for l in &ra.row.labels {
            if r.lookup_effect(ra.module, &l.name).is_some() {
                continue;
            }
            if r.lookup_row_alias(ra.module, &l.name).is_some() {
                if l.instance.is_some() {
                    diags.push(row_alias_instance(ra.source, l.span, &l.name.to_text()));
                }
                continue;
            }
            diags.push(Diagnostic::error("E_UNKNOWN_EFFECT", ra.source, l.span, format!("I can't find an effect named `{}`.", l.name.to_text())));
        }
        // Depth-first over the aliases this one mentions.
        let mut stack: Vec<(RowAliasId, Vec<String>)> = vec![(ra.id, vec![ra.name.clone()])];
        let mut seen: HashSet<RowAliasId> = HashSet::new();
        while let Some((a, chain)) = stack.pop() {
            let info = r.row_alias(a);
            for l in &info.row.labels {
                if let Some(b) = r.lookup_row_alias(info.module, &l.name) {
                    if b == ra.id {
                        let mut chain = chain.clone();
                        chain.push(ra.name.clone());
                        if cyclic.insert(ra.id) {
                            diags.push(
                                Diagnostic::error("E_CYCLIC_ALIAS", ra.source, ra.name_span, format!("The row alias `{}` expands to itself ({}).", ra.name, chain.join(" -> ")))
                                    .with_hint("A row alias is only an abbreviation for a set of effects; it cannot contain itself."),
                            );
                        }
                    } else if seen.insert(b) {
                        let mut chain = chain.clone();
                        chain.push(r.row_alias(b).name.clone());
                        stack.push((b, chain));
                    }
                }
            }
        }
    }
    cyclic
}

/// `E_HANDLE_ROW_ALIAS`: a row alias abbreviates several effects, so it can
/// be neither instanced (`FS@s`) nor handled as one effect.
pub fn row_alias_instance(source: SourceId, span: Span, name: &str) -> Diagnostic {
    Diagnostic::error("E_HANDLE_ROW_ALIAS", source, span, format!("`{}` is a row alias (a set of effects), so it can't be instanced with `@` or handled directly.", name))
        .with_hint("Instance or handle each effect in the alias separately.")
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

/// Import what `u` names. Every imported name goes into `imported` (the
/// caller adds it to the module's scope, and to its exports for `pub use`);
/// `scope` is the module's scope so far (for module references).
fn apply_use(r: &Resolved, u: &UseDecl, scope_in: &ModScope, scope: &mut ModScope, source: SourceId, diags: &mut Vec<Diagnostic>) {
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
        if let Some(a) = from.rows.get(name) {
            scope.rows.insert(name.to_string(), *a);
            found = true;
        }
        if let Some(t) = from.traits.get(name) {
            scope.traits.insert(name.to_string(), *t);
            found = true;
        }
        found
    };
    // std and its sub-modules.
    if path.first().map(|s| s.as_str()) == Some(STD_MODULE) {
        let target: &ModScope = match path.get(1).map(|s| s.as_str()) {
            None => &r.exports[r.std_module],
            Some(sub) if path.len() == 2 && r.std_sub(sub).is_some() => {
                let i = r.std_subs.iter().position(|(n, _)| n == sub).unwrap();
                scope.modules.insert(sub.to_string(), ModRef::StdSub(i as u32));
                &r.std_subs[i].1
            }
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
        for (name, span) in &u.items {
            let mut ok = import_from(&target, name, scope);
            if !ok && path.len() == 1 {
                // Builtins live in the prelude layer.
                ok = scope_in.values.contains_key(name) || scope_in.types.contains_key(name);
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
    struct_ctor: HashMap<NodeId, CtorId>,
    clause_op: HashMap<NodeId, OpId>,
    resume_of: HashMap<NodeId, NodeId>,
    result_of: HashMap<NodeId, NodeId>,
    binders: HashMap<NodeId, String>,
    local_fns: HashMap<NodeId, DefId>,
    var_binders: HashSet<NodeId>,
    readonly_state: HashSet<NodeId>,
    with_crossings: HashMap<NodeId, WithCrossing>,
    state_var_handlers: HashSet<NodeId>,
    pipe_placeholders: HashSet<NodeId>,
    field_binders: HashMap<(CtorId, usize), NodeId>,
    default_params: HashMap<(TraitId, u32), Vec<NodeId>>,
    next_synth: u32,
    diags: Vec<Diagnostic>,
}

/// First synthetic binder id (invariant fields, default-method parameters):
/// far above any id the parser hands out.
const SYNTH_BASE: u32 = 0x4000_0000;

/// A scope boundary the walker is inside of (innermost last): it decides
/// what `var` mutation and `break`/`continue`/`return` may cross.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Frame {
    /// A top-level function, test or property body.
    Fn,
    Lambda,
    LocalFn,
    HandleBody,
    HandleClause,
    /// A `return(...)` or `finally` clause.
    HandleRet,
    /// The continuation of a `with` (its call expression id).
    With(NodeId),
    Loop,
}

#[derive(Clone, Copy, PartialEq)]
enum Control {
    Break,
    Continue,
    Return,
}

impl Control {
    fn as_str(self) -> &'static str {
        match self {
            Control::Break => "break",
            Control::Continue => "continue",
            Control::Return => "return",
        }
    }
}

struct Walker<'a> {
    r: &'a Resolved,
    module: usize,
    source: SourceId,
    def: DefId,
    locals: Vec<(String, NodeId)>,
    resume: Vec<NodeId>,
    /// Parallel to `resume`: whether the clause handles an `abort` operation.
    resume_abort: Vec<bool>,
    /// Binders of `result` in `ensures` clauses.
    result_ids: HashSet<NodeId>,
    edges: BTreeSet<DefId>,
    out: &'a mut WalkOut,
    frames: Vec<Frame>,
    /// `var` binder → number of frames when it was declared.
    var_depth: HashMap<NodeId, usize>,
    /// Parallel to `resume`: the clause's state `var` (var-mode handlers)
    /// and whether the clause may already have resumed.
    clause_state: Vec<(Option<NodeId>, bool)>,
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

    fn synth(&mut self) -> NodeId {
        let id = NodeId(SYNTH_BASE + self.out.next_synth);
        self.out.next_synth += 1;
        id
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

    /// A `std` value named `name` may be redirected by the head type of its
    /// first argument (`map` on a `List` runs `list::map`): depend on every
    /// variant.
    fn edge_head_variants(&mut self, name: &str) {
        for sub in ["list", "option", "result", "range"] {
            if let Some(v) = self.r.std_sub(sub).and_then(|s| s.values.get(name)).copied() {
                self.edge_value(v);
            }
        }
    }

    /// `x.f(...)` may call a function `f` defined with the receiver's type
    /// (in any module) or a trait method `f`: depend on every candidate.
    fn edge_dot_call(&mut self, name: &str) {
        let mut cands: Vec<ValueRef> = Vec::new();
        for m in 0..self.r.modules.len() {
            if let Some(v) = self.r.scopes[m].values.get(name) {
                cands.push(*v);
            }
        }
        for (_, sc) in &self.r.std_subs {
            if let Some(v) = sc.values.get(name) {
                cands.push(*v);
            }
        }
        for v in cands {
            if matches!(v, ValueRef::Def(_) | ValueRef::Method(..)) {
                self.edge_value(v);
            }
        }
        self.edge_head_variants(name);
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
                    if !tr.methods.iter().any(|m| m.name == f.name) {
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
                    if tr.structural && tr.builtin_pred.is_none() {
                        self.check_core_impl(i, &tr.name);
                    }
                    for m in &tr.methods {
                        if !i.methods.iter().any(|f| f.name == m.name) && m.default_body.is_none() {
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
                    for (n, te, sp) in &i.assoc_types {
                        if !tr.assoc_types.contains(n) {
                            self.err("E_UNKNOWN_ASSOC_TYPE", *sp, format!("The trait `{}` has no associated type `{}`.", tr.name, n));
                        }
                        self.walk_type(te);
                    }
                    for n in &tr.assoc_types {
                        if !i.assoc_types.iter().any(|(x, _, _)| x == n) {
                            self.err("E_MISSING_ASSOC_TYPE", item.span, format!("This impl of `{}` must define the associated type `{}` (`type {} = ...`).", tr.name, n, n));
                        }
                    }
                    if !tr.structural && tr.builtin_pred.is_none() {
                        self.check_orphan(i, t);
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
            (ItemKind::Test(t), _) => {
                self.frames.push(Frame::Fn);
                self.block(&t.body);
                self.frames.pop();
            }
            (ItemKind::Prop(p), _) => {
                self.frames.push(Frame::Fn);
                for prm in &p.params {
                    if let Some(t) = &prm.ty {
                        self.walk_type(t);
                    }
                    self.bind_param(prm);
                }
                self.block(&p.body);
                self.frames.pop();
            }
            (ItemKind::Type(t), _) => {
                for v in &t.variants {
                    for f in v.fields.types() {
                        self.walk_type(f);
                    }
                }
                self.check_derives(&t.derives, t.opaque, &t.name);
                if !t.invariants.is_empty() {
                    let tid = di.type_id.unwrap();
                    let ctors = self.r.ty(tid).ctors.clone();
                    let single = if ctors.len() == 1 { Some(ctors[0]) } else { None };
                    self.walk_invariants(&t.invariants, single);
                }
            }
            (ItemKind::Struct(st), _) => {
                for f in &st.fields {
                    self.walk_type(&f.ty);
                }
                self.check_derives(&st.derives, st.opaque, &st.name);
                if !st.invariants.is_empty() {
                    let tid = di.type_id.unwrap();
                    let c = self.r.ty(tid).ctors.first().copied();
                    self.walk_invariants(&st.invariants, c);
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
                for b in &t.supertraits {
                    if let Some(st) = self.r.lookup_trait(self.module, &b.trait_name) {
                        if let Some(d) = self.r.trait_(st).def {
                            self.edges.insert(d);
                        }
                    }
                }
                let tid = di.trait_id.unwrap();
                // Associated types in scope: the trait's own and its
                // supertraits' (`IndexSet` sees `Index`'s `Key`).
                let mut assoc = t.assoc_types.clone();
                for st in self.r.all_supertraits(tid) {
                    for n in &self.r.trait_(st).assoc_types {
                        assoc.push((n.clone(), Span::DUMMY));
                    }
                }
                for (mi, op) in t.methods.iter().enumerate() {
                    for (_, ty) in &op.params {
                        self.walk_type_in_trait(ty, &assoc);
                    }
                    self.walk_type_in_trait(&op.ret, &assoc);
                    if let Some(row) = &op.row {
                        self.walk_row(row);
                    }
                    if let Some(body) = &op.default_body {
                        // A default method body: checked once, generically.
                        let mark = self.locals.len();
                        self.frames.push(Frame::Fn);
                        let mut ids = Vec::new();
                        for (n, _) in &op.params {
                            let id = self.synth();
                            self.bind(id, n);
                            ids.push(id);
                        }
                        self.out.default_params.insert((tid, mi as u32), ids);
                        self.block(body);
                        self.frames.pop();
                        self.locals.truncate(mark);
                    }
                }
            }
            _ => {}
        }
    }

    /// A type inside a trait declaration: bare associated type names
    /// (`Item`) are projections on the trait parameter.
    fn walk_type_in_trait(&mut self, t: &TypeExpr, assoc: &[(String, Span)]) {
        match t {
            TypeExpr::Named { path, args, .. } if path.qual.is_empty() && args.is_empty() && assoc.iter().any(|(n, _)| *n == path.name) => {}
            TypeExpr::Named { path, args, span } => {
                if self.r.lookup_type(self.module, path).is_none() {
                    self.walk_type(t);
                    return;
                }
                let _ = span;
                self.walk_type(&TypeExpr::Named { path: path.clone(), args: vec![], span: *span });
                args.iter().for_each(|a| self.walk_type_in_trait(a, assoc));
            }
            TypeExpr::Tuple(items, _) => items.iter().for_each(|i| self.walk_type_in_trait(i, assoc)),
            TypeExpr::Fn { params, ret, row, .. } => {
                params.iter().for_each(|p| self.walk_type_in_trait(p, assoc));
                self.walk_type_in_trait(ret, assoc);
                if let Some(r) = row {
                    self.walk_row(r);
                }
            }
            TypeExpr::Record { fields, .. } => fields.iter().for_each(|(_, f)| self.walk_type_in_trait(f, assoc)),
            TypeExpr::Var(..) | TypeExpr::Infer(_) => {}
        }
    }

    /// `derive(...)`: only the structural core traits are derivable. On a
    /// transparent type they are derived anyway (`W_REDUNDANT_DERIVE`); on
    /// an `opaque` type `derive` is how the owner opts in.
    fn check_derives(&mut self, derives: &[Path], opaque: bool, name: &str) {
        for p in derives {
            match self.r.lookup_trait(self.module, p) {
                None => {
                    let msg = format!("I can't find a trait named `{}` to derive.", p.to_text());
                    self.err("E_UNKNOWN_TRAIT", p.span, msg);
                }
                Some(t) if !self.r.trait_(t).structural => {
                    let msg = format!("`{}` can't be derived: only `Eq`, `Ord`, `Show`, `Display` and `Arbitrary` are derivable.", p.to_text());
                    self.err("E_NOT_DERIVABLE", p.span, msg).hint = Some(format!("Write `impl {}[{}] {{ ... }}` instead.", p.to_text(), name));
                }
                Some(_) if !opaque => {
                    let d = Diagnostic::warning(
                        "W_REDUNDANT_DERIVE",
                        self.source,
                        p.span,
                        format!("`{}` is a transparent type, so it already derives `{}` automatically; `derive({})` is redundant.", name, p.name, p.name),
                    )
                    .with_hint("`derive(...)` matters only on `opaque` types, which derive nothing outside their module unless they opt in.");
                    self.out.diags.push(d);
                }
                Some(_) => {}
            }
        }
    }

    /// `invariant e` / `spec invariant e`: the fields are in scope.
    fn walk_invariants(&mut self, invs: &[Invariant], ctor: Option<CtorId>) {
        let mark = self.locals.len();
        if let Some(c) = ctor {
            let names = self.r.ctor(c).field_names.clone().unwrap_or_default();
            for (i, n) in names.iter().enumerate() {
                let id = match self.out.field_binders.get(&(c, i)) {
                    Some(id) => *id,
                    None => {
                        let id = self.synth();
                        self.out.field_binders.insert((c, i), id);
                        id
                    }
                };
                self.bind(id, n);
            }
        }
        for inv in invs {
            self.expr(&inv.expr);
        }
        self.locals.truncate(mark);
    }

    /// The orphan rule: an impl lives in the package of its trait or of its
    /// head's nominal type, never on a structural record (PLAN_V1 §1.4).
    /// A hand-written `impl Eq[T]` (or `Ord`, `Show`, `Display`,
    /// `Arbitrary`) replaces the derived instance, so only `T`'s owner may
    /// write it: `T` must be a nominal type declared in this module (never
    /// a builtin, a record, or another module's type), and not also
    /// `derive(...)` the same trait.
    fn check_core_impl(&mut self, i: &ImplDecl, trn: &str) {
        let mut ty = i.ty.clone();
        let mut module = self.module;
        for _ in 0..32 {
            match &ty {
                TypeExpr::Named { path, .. } => match self.r.lookup_type(module, path) {
                    Some(TypeRef::Alias(a)) => {
                        let al = &self.r.aliases[a.index()];
                        module = al.module;
                        ty = al.ty.clone();
                    }
                    _ => break,
                },
                _ => break,
            }
        }
        let owned = match &ty {
            TypeExpr::Named { path, .. } => match self.r.lookup_type(module, path) {
                Some(TypeRef::Type(tid)) => {
                    let ti = self.r.ty(tid);
                    (ti.builtin.is_none() && ti.module == self.module).then(|| (ti.name.clone(), ti.derives.iter().any(|d| d == trn)))
                }
                _ => None,
            },
            _ => None,
        };
        match owned {
            None => {
                let msg = format!("`{}` is derived automatically for every function-free type; only the module that declares a nominal type can replace it with an `impl`.", trn);
                self.err("E_COHERENCE", i.trait_name.span, msg).hint =
                    Some("Write the `impl` next to the type's own declaration (for an `opaque` type, `derive(...)` there opts in to the derived one).".into());
            }
            Some((name, true)) => {
                let msg = format!("`{}` both derives `{}` and implements it by hand; keep one.", name, trn);
                self.err("E_COHERENCE", i.trait_name.span, msg).hint = Some(format!("Remove `{}` from the `derive(...)` list to use this impl.", trn));
            }
            Some(_) => {}
        }
    }

    fn check_orphan(&mut self, i: &ImplDecl, tr: TraitId) {
        if self.r.modules[self.module].is_std() {
            return;
        }
        let trait_local = !self.r.modules[self.r.trait_(tr).module].is_std();
        let mut ty = i.ty.clone();
        let mut module = self.module;
        let mut depth = 0;
        // Look through aliases.
        loop {
            depth += 1;
            match &ty {
                TypeExpr::Named { path, .. } if depth < 32 => match self.r.lookup_type(module, path) {
                    Some(TypeRef::Alias(a)) => {
                        let al = &self.r.aliases[a.index()];
                        module = al.module;
                        ty = al.ty.clone();
                    }
                    _ => break,
                },
                _ => break,
            }
        }
        let trn = self.r.trait_(tr).name.clone();
        match &ty {
            TypeExpr::Record { .. } => {
                let msg = format!("`impl {}[...]` can't target a structural record type: records are lightweight local data, not nominal types.", trn);
                self.err("E_ORPHAN_IMPL", i.ty.span(), msg).hint = Some("Declare a nominal `struct` (or `type`) and implement the trait for it.".into());
            }
            _ => {
                let head_local = match &ty {
                    TypeExpr::Named { path, .. } => match self.r.lookup_type(module, path) {
                        Some(TypeRef::Type(tid)) => {
                            let ti = self.r.ty(tid);
                            ti.builtin.is_none() && !self.r.modules[ti.module].is_std()
                        }
                        _ => true,
                    },
                    _ => false,
                };
                if !trait_local && !head_local {
                    let msg = format!(
                        "This impl of `{}` is an orphan: neither the trait `{}` nor the type `{}` is defined in this package.",
                        trn,
                        trn,
                        crate::fmt::type_to_string(&i.ty)
                    );
                    self.err("E_ORPHAN_IMPL", i.ty.span(), msg).hint = Some("Implement it for your own type (wrap the value in a `struct`), or define your own trait.".into());
                }
            }
        }
    }

    fn walk_fn(&mut self, f: &FnDecl, local: bool) {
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
        self.frames.push(if local { Frame::LocalFn } else { Frame::Fn });
        let saved_clause = std::mem::take(&mut self.clause_state);
        for p in &f.params {
            self.bind_param(p);
        }
        for c in &f.contracts {
            if c.kind.is_ensures() {
                // `result` is an ordinary name bound to the return value
                // inside `ensures` (a parameter named `result` shadows it).
                let mark = self.locals.len();
                if self.lookup_local("result").is_none() {
                    self.bind(c.result_id, "result");
                    self.result_ids.insert(c.result_id);
                }
                self.out.binders.insert(c.result_id, "result".into());
                self.expr(&c.expr);
                self.locals.truncate(mark);
            } else {
                self.expr(&c.expr);
            }
        }
        self.block(&f.body);
        self.clause_state = saved_clause;
        self.frames.pop();
        self.locals.truncate(mark);
    }

    fn walk_bound(&mut self, b: &Bound) {
        match self.r.lookup_trait(self.module, &b.trait_name) {
            Some(t) => {
                if let Some(d) = self.r.trait_(t).def {
                    self.edges.insert(d);
                }
                let tr = self.r.trait_(t).clone();
                for (n, te, sp) in &b.assoc_eqs {
                    if !tr.assoc_types.contains(n) {
                        let msg = format!("The trait `{}` has no associated type `{}`.", tr.name, n);
                        self.err("E_UNKNOWN_ASSOC_TYPE", *sp, msg);
                    }
                    self.walk_type(te);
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
                    None if path.qual.len() == 1 && path.qual[0].chars().next().is_some_and(|c| c.is_lowercase()) && args.is_empty() && self.r.lookup_type(self.module, &Path::simple(path.qual[0].clone(), path.span)).is_none() && !self.r.scopes[self.module].modules.contains_key(&path.qual[0]) => {
                        // `c::Item`: an associated-type projection on a type
                        // variable (checked by the type checker).
                    }
                    None => {
                        let names: Vec<String> = self.r.scopes[self.module].types.keys().cloned().collect();
                        let sugg = suggest(&path.name, names.iter());
                        let msg = format!("I can't find a type named `{}`.", path.to_text());
                        let d = self.err("E_UNKNOWN_TYPE", *span, msg);
                        if path.qual.is_empty() && matches!(path.name.as_str(), "Map" | "dict" | "list") {
                            d.hint = Some(match path.name.as_str() {
                                "Map" => "`Map` was removed: use `Dict[k, v]` (insertion-ordered) or `SortedDict[k, v]` (key-ordered).",
                                "dict" => "Ker spells the type `Dict[k, v]`.",
                                _ => "Ker spells the types `Array[a]` (contiguous) and `List[a]` (linked).",
                            }
                            .into());
                        } else if let Some(s) = sugg {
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
            TypeExpr::Infer(_) => {}
            TypeExpr::Tuple(items, _) => items.iter().for_each(|i| self.walk_type(i)),
            TypeExpr::Fn { params, ret, row, .. } => {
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
                None if self.r.lookup_row_alias(self.module, &l.name).is_some() => {
                    if l.instance.is_some() {
                        let d = row_alias_instance(self.source, l.span, &l.name.to_text());
                        self.out.diags.push(d);
                    }
                    let a = self.r.lookup_row_alias(self.module, &l.name).unwrap();
                    self.walk_row_alias(a, &mut HashSet::new());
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
                self.walk_type(i);
            }
        }
    }

    /// Dependency edges to the effects a row alias expands to.
    fn walk_row_alias(&mut self, a: RowAliasId, seen: &mut HashSet<RowAliasId>) {
        if !seen.insert(a) {
            return;
        }
        let info = self.r.row_alias(a).clone();
        for l in &info.row.labels {
            if let Some(e) = self.r.lookup_effect(info.module, &l.name) {
                if let Some(d) = self.r.effect(e).def {
                    self.edges.insert(d);
                }
            } else if let Some(b) = self.r.lookup_row_alias(info.module, &l.name) {
                self.walk_row_alias(b, seen);
            }
        }
    }

    /// Bind a parameter: its (possibly synthesized) name, then the names
    /// of an irrefutable destructuring pattern (refutable ones are
    /// `E_REFUTABLE_PARAM`, decided with the types).
    fn bind_param(&mut self, p: &Param) {
        self.bind(p.id, &p.name);
        if let Some(pat) = &p.pat {
            self.pat(pat);
        }
    }

    // -----------------------------------------------------------------------
    // `var`, control flow and handler state

    /// An assignment to local binder `b` (named `name`) at `span`.
    fn assign_local(&mut self, b: NodeId, name: &str, span: Span) {
        if self.out.readonly_state.contains(&b) {
            let msg = format!(
                "The handler state `{}` is read-only here: it can be changed only inside an operation clause, before `resume(v)`.",
                name
            );
            self.err("E_IMMUTABLE_ASSIGN", span, msg).hint = Some("In `return(...)` and `finally` the state is final; change it in an operation clause, before `resume(v)`.".into());
            return;
        }
        if !self.out.var_binders.contains(&b) {
            let msg = format!("`{}` is not a `var`, so it can't be assigned.", name);
            self.err("E_IMMUTABLE_ASSIGN", span, msg).hint = Some(format!("Declare it with `var {} = ...` to make it mutable, or bind a new value with `let`.", name));
            return;
        }
        let depth = self.var_depth.get(&b).copied().unwrap_or(0).min(self.frames.len());
        let mut crossed = Vec::new();
        for f in self.frames[depth..].to_vec() {
            let what = match f {
                Frame::With(id) => {
                    crossed.push(id);
                    continue;
                }
                Frame::Lambda => "a lambda",
                Frame::LocalFn => "a local `fn`",
                Frame::HandleBody => "a `handle` body",
                Frame::HandleClause => "a handler clause",
                Frame::HandleRet => "a handler's `return`/`finally` clause",
                Frame::Fn | Frame::Loop => continue,
            };
            let msg = format!("`{}` is a `var` declared outside {}, which sees only a read-only snapshot of it, so it can't be assigned here.", name, what);
            self.err("E_VAR_CAPTURE_MUT", span, msg).hint =
                Some(format!("Return the new value instead (`{} = f(...)` outside), or declare the `var` inside {}.", name, what));
            return;
        }
        for id in crossed {
            let c = self.out.with_crossings.entry(id).or_default();
            if !c.vars.contains(&b) {
                c.vars.push(b);
            }
        }
        if let Some((Some(sb), true)) = self.clause_state.last() {
            if *sb == b {
                let msg = format!("The handler state `{}` is changed after `resume`: the continuation has already run with the old value, so this change could never be seen.", name);
                self.err("E_STATE_AFTER_RESUME", span, msg).hint = Some(format!("Update `{}` before calling `resume(...)`.", name));
            }
        }
    }

    /// `break`, `continue` or `return` at `span`.
    fn control(&mut self, kind: Control, span: Span) {
        let mut crossed = Vec::new();
        let mut handle = false;
        let record = |out: &mut WalkOut, crossed: &[NodeId]| {
            for id in crossed {
                let c = out.with_crossings.entry(*id).or_default();
                match kind {
                    Control::Break => c.breaks = true,
                    Control::Continue => c.continues = true,
                    Control::Return => c.returns = true,
                }
            }
        };
        for f in self.frames.iter().rev() {
            match f {
                Frame::With(id) => crossed.push(*id),
                Frame::Loop if kind != Control::Return => {
                    if handle {
                        break;
                    }
                    record(self.out, &crossed);
                    return;
                }
                Frame::Loop => {}
                Frame::HandleBody | Frame::HandleClause | Frame::HandleRet => {
                    if kind == Control::Return {
                        let msg = "`return` can't leave a `handle` body or handler clause: the handler decides how its computation ends.".to_string();
                        self.err("E_CONTROL_BOUNDARY", span, msg).hint = Some("Produce a value and return it after the `handle` instead.".into());
                        return;
                    }
                    handle = true;
                }
                Frame::Fn | Frame::Lambda | Frame::LocalFn => {
                    if kind == Control::Return {
                        record(self.out, &crossed);
                        return;
                    }
                    break;
                }
            }
        }
        if kind == Control::Return {
            self.err("E_RETURN_OUTSIDE_FN", span, "`return` can only be used inside a function body.".into());
        } else if handle && self.frames.contains(&Frame::Loop) {
            let msg = format!("`{}` can't leave a `handle` body or handler clause to reach the enclosing loop.", kind.as_str());
            self.err("E_CONTROL_BOUNDARY", span, msg).hint = Some("Return a value from the handler and decide after it whether to leave the loop.".into());
        } else {
            let msg = format!("`{}` can only be used inside a `for` or `while` loop (a lambda or local `fn` body starts a new function).", kind.as_str());
            self.err("E_BREAK_OUTSIDE_LOOP", span, msg);
        }
    }

    fn mark_resumed(&mut self) {
        if let Some(top) = self.clause_state.last_mut() {
            top.1 = true;
        }
    }

    fn resumed_flag(&self) -> bool {
        self.clause_state.last().is_some_and(|c| c.1)
    }

    fn set_resumed(&mut self, v: bool) {
        if let Some(top) = self.clause_state.last_mut() {
            top.1 = v;
        }
    }

    fn resolve_value(&mut self, e: &Expr, path: &Path) {
        if path.qual.is_empty() {
            if let Some(b) = self.lookup_local(&path.name) {
                self.out.res.insert(e.id, Res::Local(LocalId(b)));
                if self.result_ids.contains(&b) {
                    self.out.result_of.insert(e.id, b);
                }
                return;
            }
            if path.name == "result" && self.r.lookup_value(self.module, path).is_none() {
                let d = self.err("E_RESULT_OUTSIDE_ENSURES", e.span, "`result` names a function's return value only inside an `ensures` clause.".into());
                d.hint = Some("Outside `ensures`, `result` is an ordinary name: bind it first (`let result = ...`).".into());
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
                    if self.r.def(d).is_std && path.qual.is_empty() {
                        self.edge_head_variants(&path.name);
                    }
                }
                if let ValueRef::Builtin(b) = v {
                    if self.r.builtins[b.index()].module.is_none() {
                        self.edge_head_variants(&path.name);
                    }
                    if self.r.release && self.r.builtins[b.index()].name == "debug_trace" {
                        let d = self.err("E_DEBUG_TRACE_IN_RELEASE", path.span, "`debug_trace` is a development aid, so it is a compile error in a `--release` build.".into());
                        d.hint = Some("Remove the `debug_trace(...)` call (keep its value argument).".into());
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
                let quals: Vec<&str> = path.qual.iter().map(String::as_str).collect();
                if let Some((hint, replacement)) = renamed_name_hint(&quals, &path.name) {
                    d.hint = Some(hint);
                    if let Some(r) = replacement {
                        d.repairs.push(crate::diag::RepairEdit {
                            description: format!("use `{}`", r),
                            start: path.span.start,
                            end: path.span.end,
                            replacement: r,
                            required_digest: String::new(),
                            applicability: "maybe-incorrect".into(),
                        });
                    }
                } else if let Some(s) = sugg {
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

    /// `Config { host, port = 1 }` / `Config { ..base, port = 1 }`.
    fn struct_lit(&mut self, e: &Expr, path: &Path, base: Option<&Expr>, fields: &[FieldInit]) {
        if let Some(b) = base {
            self.expr(b);
        }
        for f in fields {
            self.expr(&f.value);
        }
        let c = match self.r.lookup_value(self.module, path) {
            Some(ValueRef::Ctor(c)) => c,
            _ => {
                let msg = format!("I can't find a struct or constructor named `{}`.", path.to_text());
                self.err("E_UNBOUND", path.span, msg);
                return;
            }
        };
        self.edge_value(ValueRef::Ctor(c));
        let ci = self.r.ctor(c).clone();
        let Some(names) = &ci.field_names else {
            let msg = format!("`{}` has positional fields, so build it as `{}(...)`, not with named fields.", ci.name, path.to_text());
            self.err("E_NOT_A_STRUCT", path.span, msg);
            return;
        };
        self.out.struct_ctor.insert(e.id, c);
        let mut seen = HashSet::new();
        for f in fields {
            if !names.contains(&f.name) {
                let msg = format!("`{}` has no field named `{}`.", ci.name, f.name);
                let sugg = suggest(&f.name, names.iter());
                let d = self.err("E_UNKNOWN_FIELD", f.name_span, msg);
                if let Some(s) = sugg {
                    d.hint = Some(format!("Did you mean `{}`?", s));
                }
            } else if !seen.insert(f.name.clone()) {
                let msg = format!("The field `{}` appears twice in this literal.", f.name);
                self.err("E_DUPLICATE", f.name_span, msg);
            }
        }
        if base.is_some() {
            if self.r.ty(ci.type_id).ctors.len() != 1 {
                let msg = format!("`{{ ..base, ... }}` copies a struct, but `{}` is one variant of `{}`, so the base might be another variant.", ci.name, self.r.ty(ci.type_id).name);
                self.err("E_STRUCT_UPDATE", e.span, msg).hint = Some("Match on the base and rebuild the variant.".into());
            }
        } else {
            let missing: Vec<&String> = names.iter().filter(|n| !fields.iter().any(|f| f.name == **n)).collect();
            if !missing.is_empty() {
                let list = missing.iter().map(|m| format!("`{}`", m)).collect::<Vec<_>>().join(", ");
                let msg = format!("This `{}` literal doesn't set {}.", ci.name, list);
                self.err("E_MISSING_FIELD", e.span, msg).hint = Some("Give every field a value, or copy the rest from another value with `..base`.".into());
            }
        }
    }

    fn expr(&mut self, e: &Expr) {
        match &e.kind {
            // A numeric literal may run a `FromInt`/`FromFloat` impl.
            ExprKind::Int(_) => self.edge_trait("FromInt"),
            ExprKind::Float(_) => self.edge_trait("FromFloat"),
            ExprKind::BigInt(_) | ExprKind::Str(_) | ExprKind::Bool(_) | ExprKind::Unit | ExprKind::Hole(_) => {}
            ExprKind::Var(p) | ExprKind::Ctor(p) => self.resolve_value(e, p),
            ExprKind::Call(f, args) => {
                if let ExprKind::Field(_, name, _) = &f.kind {
                    self.edge_dot_call(name);
                }
                self.expr(f);
                args.iter().for_each(|a| self.expr(a));
                // Calling the clause's `resume` as a first-class value.
                if let (ExprKind::Var(_), Some(k)) = (&f.kind, self.resume.last()) {
                    if self.out.res.get(&f.id) == Some(&Res::Local(LocalId(*k))) {
                        self.mark_resumed();
                    }
                }
            }
            ExprKind::Field(b, _, _) => self.expr(b),
            ExprKind::Index(b, i) => {
                self.expr(b);
                self.expr(i);
            }
            ExprKind::Unary(op, x) => {
                if *op == UnOp::Neg {
                    self.edge_trait("Neg");
                }
                self.expr(x)
            }
            ExprKind::Binary(BinOp::Pipe, l, rhs) => {
                if let ExprKind::Call(f, args) = &rhs.kind {
                    let holes = args.iter().filter(|a| matches!(a.kind, ExprKind::Placeholder)).count();
                    if holes > 0 {
                        if holes > 1 {
                            self.err("E_PLACEHOLDER", rhs.span, "Only one `_` placeholder is allowed in the call on the right of `|>`.".into());
                        } else {
                            self.out.pipe_placeholders.insert(e.id);
                        }
                        self.expr(l);
                        if let ExprKind::Field(_, name, _) = &f.kind {
                            self.edge_dot_call(name);
                        }
                        self.expr(f);
                        for a in args {
                            if !matches!(a.kind, ExprKind::Placeholder) {
                                self.expr(a);
                            }
                        }
                        return;
                    }
                }
                self.expr(l);
                self.expr(rhs);
            }
            ExprKind::Binary(op, l, r) => {
                match op {
                    BinOp::Add => self.edge_trait("Add"),
                    BinOp::Sub => self.edge_trait("Sub"),
                    BinOp::Mul => self.edge_trait("Mul"),
                    BinOp::Div => self.edge_trait("Div"),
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
                }
                self.frames.push(Frame::Lambda);
                for p in params {
                    self.bind_param(p);
                }
                self.block(body);
                self.frames.pop();
                self.locals.truncate(mark);
            }
            ExprKind::If(c, t, els) => {
                self.expr(c);
                let before = self.resumed_flag();
                self.block(t);
                let after_then = self.resumed_flag();
                self.set_resumed(before);
                if let Some(e) = els {
                    self.expr(e);
                }
                let after_else = self.resumed_flag();
                self.set_resumed(after_then || after_else);
            }
            ExprKind::Match(s, arms) => {
                self.expr(s);
                let before = self.resumed_flag();
                let mut any = before;
                for a in arms {
                    self.set_resumed(before);
                    let mark = self.locals.len();
                    self.pat(&a.pat);
                    if let Some(g) = &a.guard {
                        self.expr(g);
                    }
                    self.expr(&a.body);
                    self.locals.truncate(mark);
                    any |= self.resumed_flag();
                }
                self.set_resumed(any);
            }
            ExprKind::Handle(body, h) => self.handle(e, body, h),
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
                for p in parts {
                    if let InterpPart::Expr { expr: x, .. } = p {
                        self.expr(x);
                    }
                }
            }
            ExprKind::For { pat, iter, body } => {
                self.expr(iter);
                let mark = self.locals.len();
                self.frames.push(Frame::Loop);
                self.pat(pat);
                self.block(body);
                self.frames.pop();
                self.locals.truncate(mark);
            }
            ExprKind::While { cond, body } => {
                self.expr(cond);
                self.frames.push(Frame::Loop);
                self.block(body);
                self.frames.pop();
            }
            ExprKind::Break => self.control(Control::Break, e.span),
            ExprKind::Continue => self.control(Control::Continue, e.span),
            ExprKind::Return(x) => {
                if let Some(x) = x {
                    self.expr(x);
                }
                self.control(Control::Return, e.span);
            }
            ExprKind::Try(x) => self.expr(x),
            ExprKind::Placeholder => {
                self.err("E_PLACEHOLDER", e.span, "`_` as a value is only allowed as an argument of the call on the right of `|>` (`x |> sub(10, _)`).".into());
            }
            ExprKind::StructLit { path, base, fields } => self.struct_lit(e, path, base.as_deref(), fields),
            ExprKind::Dict(entries) => {
                for (k, v) in entries {
                    self.expr(k);
                    self.expr(v);
                }
            }
            ExprKind::Resume(args) => {
                match self.resume.last() {
                    Some(_) if self.resume_abort.last() == Some(&true) => {
                        self.err("E_RESUME_IN_ABORT", e.span, "This clause handles an `abort` operation, which never resumes, so it can't call `resume`.".into())
                            .hint = Some("Return the handler's result directly, or omit `abort` on the operation if it should resume.".into());
                    }
                    Some(b) => {
                        self.out.resume_of.insert(e.id, *b);
                    }
                    None => {
                        self.err("E_RESUME_OUTSIDE_HANDLER", e.span, "`resume` can only be used inside an effect handler clause.".into());
                    }
                }
                args.iter().for_each(|a| self.expr(a));
                self.mark_resumed();
            }
        }
    }

    fn handle(&mut self, e: &Expr, body: &Expr, h: &Handler) {
        if let Some((_, _, init)) = &h.state {
            self.expr(init);
        }
        // Handler state (C1): a clause-scoped `var` in every operation clause.
        let var_mode = h.state.is_some();
        if var_mode {
            self.out.state_var_handlers.insert(e.id);
        }
        let hmark = self.locals.len();
        if let Some((id, n, _)) = &h.as_name {
            self.bind(*id, n);
        }
        self.frames.push(Frame::HandleBody);
        self.expr(body);
        self.frames.pop();
        self.locals.truncate(hmark);
        let state_name = h.state.as_ref().map(|(id, n, _)| (*id, n.clone()));
        if let Some((id, _)) = &state_name {
            self.out.readonly_state.insert(*id);
        }
        if let Some(f) = &h.finally {
            let mark = self.locals.len();
            self.frames.push(Frame::HandleRet);
            if let Some((id, n)) = &state_name {
                self.bind(*id, n);
            }
            self.expr(&f.body);
            self.frames.pop();
            self.locals.truncate(mark);
        }
        if let Some((p, b)) = &h.ret {
            let mark = self.locals.len();
            self.frames.push(Frame::HandleRet);
            if let Some((id, n)) = &state_name {
                self.bind(*id, n);
            }
            self.pat(p);
            self.expr(b);
            self.frames.pop();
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
                _ if !c.op.qual.is_empty()
                    && self.r.lookup_row_alias(self.module, &Path { qual: c.op.qual[..c.op.qual.len() - 1].to_vec(), name: c.op.qual.last().unwrap().clone(), span: c.op.span }).is_some() =>
                {
                    let d = row_alias_instance(self.source, c.op.span, &c.op.qual.join("::"));
                    self.out.diags.push(d);
                }
                _ => {
                    if matches!(c.op.qual.first().map(|s| s.as_str()), Some("Div" | "Diverge")) {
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
            self.frames.push(Frame::HandleClause);
            self.out.binders.insert(c.resume_id, "resume".into());
            if let Some((_, n)) = &state_name {
                self.bind(c.state_id, n);
                if var_mode {
                    self.out.var_binders.insert(c.state_id);
                    self.var_depth.insert(c.state_id, self.frames.len());
                } else {
                    self.out.readonly_state.insert(c.state_id);
                }
            }
            for p in &c.params {
                self.pat(p);
            }
            // An `abort` operation never resumes: its clause has no
            // continuation to call.
            let abort = self.out.clause_op.get(&c.resume_id).is_some_and(|o| self.r.op(*o).sig.op_mod() == OpMod::Abort);
            if !abort {
                // `resume` is also a first-class value in the clause
                // (a continuation, never `Send`).
                self.locals.push(("resume".to_string(), c.resume_id));
            }
            self.resume.push(c.resume_id);
            self.resume_abort.push(abort);
            self.clause_state.push((if var_mode { Some(c.state_id) } else { None }, false));
            self.expr(&c.body);
            self.clause_state.pop();
            self.resume.pop();
            self.resume_abort.pop();
            self.frames.pop();
            self.locals.truncate(mark);
        }
    }

    fn block(&mut self, b: &Block) {
        let mark = self.locals.len();
        let fmark = self.frames.len();
        for s in &b.stmts {
            match s {
                Stmt::Let { pat, ty, value, .. } => {
                    if let Some(t) = ty {
                        self.walk_type(t);
                    }
                    self.expr(value);
                    self.pat(pat);
                }
                Stmt::With { pat, expr, .. } => {
                    self.expr(expr);
                    // The rest of the block is the continuation.
                    self.frames.push(Frame::With(expr.id));
                    if let Some(p) = pat {
                        self.pat(p);
                    }
                }
                Stmt::Var { id, name, ty, value, .. } => {
                    if let Some(t) = ty {
                        self.walk_type(t);
                    }
                    self.expr(value);
                    self.bind(*id, name);
                    self.out.var_binders.insert(*id);
                    self.var_depth.insert(*id, self.frames.len());
                }
                Stmt::Assign { target, value, .. } => {
                    for seg in &target.segs {
                        if let PlaceSeg::Index(i) = seg {
                            self.expr(i);
                        }
                    }
                    self.expr(value);
                    match self.lookup_local(&target.name) {
                        Some(b) => {
                            self.out.res.insert(target.id, Res::Local(LocalId(b)));
                            self.assign_local(b, &target.name, target.name_span);
                        }
                        None => {
                            let msg = if self.r.lookup_value(self.module, &Path::simple(target.name.clone(), target.name_span)).is_some() {
                                format!("`{}` is a top-level definition, not a local `var`, so it can't be assigned.", target.name)
                            } else {
                                format!("I can't find a variable named `{}` to assign to.", target.name)
                            };
                            let code = if msg.starts_with('`') { "E_IMMUTABLE_ASSIGN" } else { "E_UNBOUND" };
                            self.err(code, target.name_span, msg);
                        }
                    }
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
        self.frames.truncate(fmark);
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
            PatKind::Struct(path, fields, rest) => {
                match self.r.lookup_value(self.module, path) {
                    Some(ValueRef::Ctor(c)) => {
                        self.out.pat_ctor.insert(p.id, c);
                        self.edge_value(ValueRef::Ctor(c));
                        let ci = self.r.ctor(c).clone();
                        match &ci.field_names {
                            None => {
                                let msg = format!("`{}` has positional fields, so match it as `{}(...)`, not with named fields.", ci.name, path.to_text());
                                self.err("E_NOT_A_STRUCT", path.span, msg);
                            }
                            Some(names) => {
                                let mut seen = std::collections::HashSet::new();
                                for (n, sub, _) in fields {
                                    let span = sub.as_ref().map(|x| x.span).unwrap_or(path.span);
                                    if !names.contains(n) {
                                        let msg = format!("`{}` has no field named `{}`.", ci.name, n);
                                        let sugg = suggest(n, names.iter());
                                        let d = self.err("E_UNKNOWN_FIELD", span, msg);
                                        if let Some(s) = sugg {
                                            d.hint = Some(format!("Did you mean `{}`?", s));
                                        }
                                    } else if !seen.insert(n.clone()) {
                                        let msg = format!("The field `{}` appears twice in this pattern.", n);
                                        self.err("E_DUPLICATE", span, msg);
                                    }
                                }
                                let missing: Vec<&String> = names.iter().filter(|n| !fields.iter().any(|(f, _, _)| f == *n)).collect();
                                if !rest && !missing.is_empty() {
                                    let list = missing.iter().map(|m| format!("`{}`", m)).collect::<Vec<_>>().join(", ");
                                    let msg = format!("This pattern for `{}` doesn't mention {}.", ci.name, list);
                                    self.err("E_MISSING_FIELD", p.span, msg).hint = Some("Match the missing fields, or add `..` to ignore the rest.".into());
                                }
                            }
                        }
                    }
                    _ => {
                        let msg = format!("I can't find a struct or constructor named `{}`.", path.to_text());
                        self.err("E_UNBOUND", path.span, msg);
                    }
                }
                for (name, sub, id) in fields {
                    match sub {
                        Some(sp) => self.pat(sp),
                        None => self.bind(*id, name),
                    }
                }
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
