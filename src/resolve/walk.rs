//! Expression, statement, pattern and handler resolution: local scoping,
//! `with` crossings and dependency collection for each definition body.

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::ast::*;
use crate::diag::Diagnostic;
use crate::ids::*;
use crate::span::{SourceId, Span};

use super::checks::row_alias_instance;
use super::model::*;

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
    if qual == ["sorted_set"] {
        return to(&format!("set::{}", name), "`std::sorted_set` was merged into `std::set`: `Set` is now the one canonical sorted set.");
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
        "quot" | "rem" => to(
            &format!("int::{}", name),
            &format!("`{}` moved to `std::int` (it is no longer in the bare prelude; or `use std::int::{{{}}}`).", name, name),
        ),
        "floor_mod" => to("%", "`floor_mod` was removed: `%` is floored modulo (`a % b`, the sign of the divisor)."),
        "Cons" | "Nil" => Some((LIST_HINT.into(), None)),
        _ => None,
    }
}

/// Where `List`, `Cons` and `Nil` went (Tool-of-Thought v0.2a).
const LIST_HINT: &str = "`List`, `Cons` and `Nil` live in `std::list`: add `use std::list::{List, Cons, Nil}` (or use an `Array` for a Python-style list).";

/// A hint for a type name that moved or was merged away.
fn renamed_type_hint(path: &Path) -> Option<(String, Option<String>)> {
    if !path.qual.is_empty() {
        return None;
    }
    match path.name.as_str() {
        "Map" => Some(("`Map` was removed: use `Dict[k, v]` (insertion-ordered) or `SortedDict[k, v]` (key-ordered).".into(), None)),
        "dict" => Some(("Ker spells the type `Dict[k, v]`.".into(), None)),
        "list" => Some(("Ker spells the types `Array[a]` (contiguous) and `List[a]` (linked, from `std::list`).".into(), None)),
        "List" => Some((LIST_HINT.into(), None)),
        "SortedSet" => Some(("`SortedSet` was merged into `Set`: `Set` is now the one canonical sorted set. Use `Set`.".into(), Some("Set".into()))),
        _ => None,
    }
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
    /// Binders declared by a `var` statement (not handler state).
    stmt_vars: HashSet<NodeId>,
    captured_vars: HashSet<NodeId>,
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

/// What an operation clause has done with its handler state so far.
struct ClauseState {
    state: Option<NodeId>,
    /// `resume` may have been used: called, or taken as a value.
    resume_used: bool,
    /// The assignments to the state so far, none after a use of `resume`.
    assigned: Vec<(String, Span)>,
}

/// A scope boundary the walker is inside of (innermost last): it decides
/// what `var` mutation and `break`/`continue`/`return` may cross.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Frame {
    /// A top-level function, test or property body.
    Fn,
    /// A contract or a law: no function body, so no `return`.
    Contract,
    /// An `assert`: a check, which no jump can leave.
    Assert,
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
    /// Parallel to `resume`: whether the clause handles a `-> Never` operation.
    resume_abort: Vec<bool>,
    /// Binders of `result` in `ensures` clauses.
    result_ids: HashSet<NodeId>,
    edges: BTreeSet<DefId>,
    /// Dot-call candidates: edges that only order inference.
    order: BTreeSet<DefId>,
    out: &'a mut WalkOut,
    frames: Vec<Frame>,
    /// `var` binder → number of frames when it was declared.
    var_depth: HashMap<NodeId, usize>,
    /// Parallel to `resume`: what the clause has done with its state so far.
    clause_state: Vec<ClauseState>,
    /// Associated types in scope while walking a `trait` declaration (signatures
    /// and default method bodies).
    trait_assoc: Vec<String>,
}

/// Walk every definition body: record what each name occurrence means and
/// the bookkeeping later passes need, and build the dependency graph.
pub(super) fn walk_bodies(r: &mut Resolved, diags: &mut Vec<Diagnostic>) {
    let mut edges = vec![BTreeSet::new(); r.defs.len()];
    let mut order_edges = vec![BTreeSet::new(); r.defs.len()];
    let mut out = WalkOut::default();
    for d in 0..r.defs.len() {
        let def = DefId(d as u32);
        let mut w = Walker::new(r, r.def(def).module, r.def(def).source, def, &mut out);
        w.walk_def();
        let calls = std::mem::take(&mut w.edges);
        order_edges[d] = w.order.difference(&calls).copied().collect();
        edges[d] = calls.union(&w.order).copied().collect();
    }
    for ra in &r.row_aliases {
        let mut w = Walker::new(r, ra.module, ra.source, DefId(0), &mut out);
        for l in &ra.row.labels {
            for a in &l.args {
                w.walk_type(a);
            }
            if let Some(i) = &l.instance {
                w.walk_type(i);
            }
        }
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
    r.captured_vars = out.captured_vars;
    r.readonly_state = out.readonly_state;
    r.with_crossings = out.with_crossings;
    r.state_var_handlers = out.state_var_handlers;
    r.pipe_placeholders = out.pipe_placeholders;
    r.field_binders = out.field_binders;
    r.default_params = out.default_params;
    r.graph = DepGraph::new(edges);
    r.order_edges = order_edges;
}

/// The errors for names in a type written outside the program (a `ker
/// query` pattern), read in `module`'s scope: unknown types and effects.
pub fn check_type_names(r: &Resolved, module: usize, source: SourceId, te: &TypeExpr) -> Vec<Diagnostic> {
    let mut out = WalkOut::default();
    Walker::new(r, module, source, DefId(0), &mut out).walk_type(te);
    out.diags
}

impl<'a> Walker<'a> {
    fn new(r: &'a Resolved, module: usize, source: SourceId, def: DefId, out: &'a mut WalkOut) -> Walker<'a> {
        Walker {
            r,
            module,
            source,
            def,
            locals: Vec::new(),
            resume: Vec::new(),
            resume_abort: Vec::new(),
            result_ids: HashSet::new(),
            edges: BTreeSet::new(),
            order: BTreeSet::new(),
            out,
            frames: Vec::new(),
            var_depth: HashMap::new(),
            clause_state: Vec::new(),
            trait_assoc: Vec::new(),
        }
    }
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
        if let Some(t) = self.r.value_def(v) {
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

    /// A dot-call, in any spelling (`x.f(a)`, `a |> x.f`, `a |> x.f(_)`),
    /// may call a function `f` defined with the receiver's type (in any
    /// module) or a trait method `f`: inference, which picks one by that
    /// type, sees every candidate first. What is a call and what its head
    /// is ([`Expr::call_parts`], [`Expr::as_method`]) is read as inference
    /// reads it.
    fn edge_dot_call(&mut self, e: &Expr) {
        let Some((_, name, _)) = e.call_parts().and_then(|(head, _)| head.as_method()) else { return };
        let mut cands: Vec<ValueRef> = Vec::new();
        // What a module holds under `name` and what it shows other modules
        // are one definition in a program that resolves; inference runs on
        // one that does not, too, and reads either.
        for m in 0..self.r.modules.len() {
            for sc in [&self.r.scopes[m], &self.r.pkg_exports[m], &self.r.exports[m]] {
                if let Some(v) = sc.values.get(name) {
                    cands.push(*v);
                }
            }
        }
        for (_, sc) in &self.r.std_subs {
            if let Some(v) = sc.values.get(name) {
                cands.push(*v);
            }
        }
        for v in cands {
            if matches!(v, ValueRef::Def(_) | ValueRef::Method(..)) {
                self.order.extend(self.r.value_def(v));
            }
        }
        self.edge_head_variants(name);
    }

    fn walk_def(&mut self) {
        let di = self.r.def(self.def);
        let item = self.r.item(self.def);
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
                }
                self.bind_params(&p.params);
                self.block(&p.body);
                self.frames.pop();
            }
            (ItemKind::Type(t), _) => {
                for v in &t.variants {
                    for f in v.fields.types() {
                        self.walk_type(f);
                    }
                }
                let fieldless = !t.variants.is_empty() && t.variants.iter().all(|v| v.fields.types().is_empty());
                self.check_derives_ix(&t.derives, fieldless, &t.name);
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
                self.check_derives_ix(&st.derives, false, &st.name);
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
                    self.check_unique_op_params(&op.params, op.span);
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
                self.trait_assoc = t.assoc_types.iter().map(|(n, _)| n.clone()).collect();
                for st in self.r.all_supertraits(tid) {
                    for n in &self.r.trait_(st).assoc_types {
                        self.trait_assoc.push(n.clone());
                    }
                }
                for (mi, op) in t.methods.iter().enumerate() {
                    self.check_unique_op_params(&op.params, op.span);
                    for (_, ty) in &op.params {
                        self.walk_type(ty);
                    }
                    self.walk_type(&op.ret);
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
                self.trait_assoc.clear();
            }
            _ => {}
        }
    }

    /// `derive(...)`: only the structural core traits are derivable. On a
    /// transparent type they are derived anyway (`W_REDUNDANT_DERIVE`); on
    /// an `opaque` type `derive` is how the owner opts in.
    /// v0.8 `derive(Ix)`: only a fieldless enum is an index set
    /// (declaration order is the ordinal).
    fn check_derives_ix(&mut self, derives: &[Path], fieldless: bool, name: &str) {
        for p in derives {
            if self.is_ix_trait(p) && !fieldless {
                let msg = format!("`{}` can't derive `Ix`: only an enum whose constructors have no fields is an index set.", name);
                self.err("E_NOT_DERIVABLE", p.span, msg);
            }
        }
    }

    fn is_ix_trait(&self, p: &Path) -> bool {
        match self.r.lookup_trait(self.module, p) {
            Some(t) => self.r.trait_(t).name == "Ix" && self.r.modules[self.r.trait_(t).module].is_std(),
            None => false,
        }
    }

    fn check_derives(&mut self, derives: &[Path], opaque: bool, name: &str) {
        for p in derives {
            if self.is_ix_trait(p) {
                continue;
            }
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
        // A law's hidden function is a law, not a function.
        self.frames.push(if local { Frame::LocalFn } else if crate::resolve::is_law_fn(&f.name) { Frame::Contract } else { Frame::Fn });
        self.bind_params(&f.params);
        self.frames.push(Frame::Contract);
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
        self.frames.pop();
        self.block(&f.body);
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
                let supers = self.r.all_supertraits(t);
                for (n, te, sp) in &b.assoc_eqs {
                    if !std::iter::once(&t).chain(&supers).any(|s| self.r.trait_(*s).assoc_types.contains(n)) {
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
                if path.qual.is_empty() && args.is_empty() && self.trait_assoc.contains(&path.name) {
                    return;
                }
                match self.r.lookup_type(self.module, path) {
                    Some(TypeRef::Type(tid)) => {
                        if let Some(d) = self.r.ty(tid).def {
                            self.edges.insert(d);
                        }
                    }
                    Some(TypeRef::Alias(a)) => {
                        self.edges.insert(self.r.aliases[a.index()].def);
                    }
                    None if self.r.is_projection_syntax(self.module, path, args.is_empty()) => {
                        // `c::Item`: an associated-type projection on a type
                        // variable (checked by the type checker).
                    }
                    None => {
                        let names: Vec<String> = self.r.scopes[self.module].types.keys().cloned().collect();
                        let sugg = suggest(&path.name, names.iter());
                        let (msg, hidden) = self.not_found(path, Role::Type, format!("I can't find a type named `{}`.", path.to_text()));
                        let d = self.err("E_UNKNOWN_TYPE", *span, msg);
                        if hidden {
                            // The message is the whole story.
                        } else if let Some((hint, replacement)) = renamed_type_hint(path) {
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
                        }
                    }
                }
                for a in args {
                    self.walk_type(a);
                }
            }
            TypeExpr::Var(..) => {}
            TypeExpr::Infer(_) | TypeExpr::Nat(..) => {}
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
    fn bind_params(&mut self, params: &[Param]) {
        let mut seen = HashSet::new();
        for p in params {
            if p.pat.is_none() && p.name != "_" && !seen.insert(p.name.clone()) {
                self.err("E_DUPLICATE", p.span, format!("The parameter `{}` is declared more than once.", p.name));
            }
            self.bind(p.id, &p.name);
            if let Some(pat) = &p.pat {
                self.pat_seen(pat, &mut seen);
            }
        }
    }

    fn check_unique_op_params(&mut self, params: &[(String, TypeExpr)], span: Span) {
        let mut seen = HashSet::new();
        for (n, _) in params {
            if n != "_" && !seen.insert(n.as_str()) {
                self.err("E_DUPLICATE", span, format!("The parameter `{}` is declared more than once.", n));
            }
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
        let stmt_var = self.out.stmt_vars.contains(&b);
        for f in self.frames[depth..].to_vec() {
            let what = match f {
                Frame::With(id) => {
                    crossed.push(id);
                    continue;
                }
                // TT-2B: a `var` statement assigned across a closure or
                // handler boundary is captured (a scoped `LocalState@x`
                // handler), not an error.
                _ if stmt_var => continue,
                Frame::Lambda => "a lambda",
                Frame::LocalFn => "a local `fn`",
                Frame::HandleBody => "a `handle` body",
                Frame::HandleClause => "a handler clause",
                Frame::HandleRet => "a handler's `return`/`finally` clause",
                Frame::Fn | Frame::Contract | Frame::Assert | Frame::Loop => continue,
            };
            // Handler state (`handle ... state s`) travels with each
            // continuation, so it can't be shared with a closure.
            let msg = format!("`{}` is handler state declared outside {}, which sees only a read-only snapshot of it, so it can't be assigned here.", name, what);
            self.err("E_VAR_CAPTURE_MUT", span, msg).hint =
                Some(format!("Change `{}` in the operation clause itself, or keep the value in a `var` declared with `var`.", name));
            return;
        }
        self.note_capture(b);
        for id in crossed {
            let c = self.out.with_crossings.entry(id).or_default();
            if !c.vars.contains(&b) {
                c.vars.push(b);
            }
        }
        if let Some(c) = self.clause_state.iter_mut().find(|c| c.state == Some(b)) {
            if c.resume_used {
                self.state_after_resume(name, span, "");
            } else {
                c.assigned.push((name.to_string(), span));
            }
        }
    }

    /// TT-2B: a use (read or assignment) of local `b` here. A `var`
    /// statement's binder used across a lambda, local `fn`, `with`
    /// continuation or `handle` body/clause/`return`/`finally` boundary is
    /// captured, so `with f(a); rest` is literally `f(a, fn() { rest })`.
    fn note_capture(&mut self, b: NodeId) {
        if !self.out.stmt_vars.contains(&b) || self.out.captured_vars.contains(&b) {
            return;
        }
        let depth = self.var_depth.get(&b).copied().unwrap_or(0).min(self.frames.len());
        if self.frames[depth..].iter().any(|f| !matches!(f, Frame::Fn | Frame::Contract | Frame::Assert | Frame::Loop)) {
            self.out.captured_vars.insert(b);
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
                Frame::Contract => break,
                Frame::Assert => {
                    let code = if kind == Control::Return { "E_RETURN_OUTSIDE_FN" } else { "E_BREAK_OUTSIDE_LOOP" };
                    let msg = format!("`{}` can't leave an `assert`: an assertion is a check, not control flow.", kind.as_str());
                    self.err(code, span, msg).hint = Some("Compute the value first, then assert on it.".into());
                    return;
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

    /// `resume` takes the handler state as it is where it is used, called or
    /// not, so no assignment may run after that.
    fn state_after_resume(&mut self, name: &str, span: Span, again: &str) {
        let msg = format!("The handler state `{}` can change here after `resume` has been used: `resume` takes the state as it is at that point, so it would not see this change.", name);
        self.err("E_STATE_AFTER_RESUME", span, msg).hint = Some(format!("Update `{}` before calling `resume` or taking it as a value{}.", name, again));
    }

    /// The `resume` of clause `k` is used here.
    fn use_resume(&mut self, k: NodeId) {
        if let Some(i) = self.resume.iter().position(|r| *r == k) {
            self.clause_state[i].resume_used = true;
        }
    }

    fn resume_used(&self) -> Vec<bool> {
        self.clause_state.iter().map(|c| c.resume_used).collect()
    }

    fn set_resume_used(&mut self, used: &[bool]) {
        for (c, u) in self.clause_state.iter_mut().zip(used) {
            c.resume_used = *u;
        }
    }

    /// Where alternatives meet: `resume` may have been used if any of them used
    /// it.
    fn join_resume_used(&mut self, used: &[bool]) {
        for (c, u) in self.clause_state.iter_mut().zip(used) {
            c.resume_used |= *u;
        }
    }

    /// Walk a loop: it may run again, so an assignment in it can follow a use
    /// of `resume` further down.
    fn repeated(&mut self, walk: impl FnOnce(&mut Self)) {
        let start: Vec<usize> = self.clause_state.iter().map(|c| c.assigned.len()).collect();
        walk(self);
        for (i, n) in start.into_iter().enumerate() {
            if self.clause_state[i].resume_used {
                for (name, span) in self.clause_state[i].assigned.split_off(n) {
                    self.state_after_resume(&name, span, " and outside this loop, which may run again");
                }
            }
        }
    }

    fn resolve_value(&mut self, e: &Expr, path: &Path) {
        if path.qual.is_empty() {
            if let Some(b) = self.lookup_local(&path.name) {
                self.out.res.insert(e.id, Res::Local(LocalId(b)));
                self.note_capture(b);
                self.use_resume(b);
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
                    if self.r.def(d).is_std && (path.qual.is_empty() || super::sugar::split_home(&path.qual).is_some_and(|(_, rel)| rel.is_empty())) {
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
            None if self.not_recordable(path) => {}
            None => {
                let mut names: Vec<String> = self.locals.iter().map(|(n, _)| n.clone()).collect();
                let scope = &self.r.scopes[self.module];
                let upper = path.name.chars().next().map(|c| c.is_uppercase()).unwrap_or(false);
                names.extend(scope.values.keys().filter(|k| k.chars().next().map(|c| c.is_uppercase()) == Some(upper)).cloned());
                let sugg = suggest(&path.name, names.iter());
                let what = if upper { "constructor" } else { "variable or function" };
                let (msg, hidden) = self.not_found(path, Role::Value, format!("I can't find a {} named `{}`.", what, path.to_text()));
                let d = self.err("E_UNBOUND", path.span, msg);
                let quals: Vec<&str> = path.qual.iter().map(String::as_str).collect();
                if hidden {
                    // The message is the whole story.
                } else if let Some((hint, replacement)) = renamed_name_hint(&quals, &path.name) {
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

    /// Refuse `E::record` / `E::replay` of a capability effect or of an
    /// effect with an operation a transcript cannot record (no helpers are
    /// derived for them).
    fn not_recordable(&mut self, path: &Path) -> bool {
        if path.name != "record" && path.name != "replay" {
            return false;
        }
        let Some((e, joined)) = self.r.helper_effect(self.module, path) else { return false };
        let ei = self.r.effect(e);
        if joined != format!("{}::{}", ei.name, path.name) {
            return false;
        }
        if ei.is_cap {
            let msg = format!("`{}` can't record `{}`: it is a capability effect, so only a named handler (`handle ... as h`) can handle it, and recording handles the effect anonymously.", path.to_text(), ei.name);
            self.err("E_NOT_RECORDABLE", path.span, msg).hint = Some(format!("Declare `effect {}` without `cap` to record it.", ei.name));
            return true;
        }
        let msg = match self.r.unrecordable_op(e) {
            None => return false,
            Some(Unrecordable::NotOnce(o)) => {
                let op = self.r.op(o);
                let why = match op.kind {
                    OpMod::Multi => format!("`{}` is `multi` (it may resume more than once)", op.name),
                    _ => format!("`{}` never resumes (it returns `Never`)", op.name),
                };
                format!("`{}` needs every operation of `{}` to resume exactly once, but {}.", path.to_text(), ei.name, why)
            }
            Some(Unrecordable::SameName(a, b, ctor)) => {
                let (a, b) = (&self.r.op(a).name, &self.r.op(b).name);
                format!("`{}` can't tell the operations `{a}` and `{b}` of `{}` apart: a transcript shows both as `{ctor}`. Rename one of them.", path.to_text(), ei.name)
            }
        };
        self.err("E_NOT_RECORDABLE", path.span, msg);
        true
    }

    /// The message for a `path` that names nothing in reach: why, when it is
    /// another package's `pub(pkg)` item (what an import of it says) or an
    /// opaque type's constructor, else `missing`. Whether it was either.
    fn not_found(&self, path: &Path, role: Role, missing: String) -> (String, bool) {
        let opaque = || (role == Role::Value).then(|| self.r.opaque_reason(self.module, path)).flatten();
        match self.r.hidden_reason(self.module, path, role).or_else(opaque) {
            Some(why) => (why, true),
            None => (missing, false),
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
                let (msg, _) = self.not_found(path, Role::Value, format!("I can't find a struct or constructor named `{}`.", path.to_text()));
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
            // A field with a default (v0.4) may be omitted: name resolution
            // fills it in afterwards.
            let defaulted: Vec<String> = match self.r.ty(ci.type_id).def.map(|d| &self.r.item(d).kind) {
                Some(ItemKind::Struct(st)) => st.fields.iter().filter(|f| f.default.is_some()).map(|f| f.name.clone()).collect(),
                _ => Vec::new(),
            };
            let missing: Vec<&String> = names.iter().filter(|n| !fields.iter().any(|f| f.name == **n) && !defaulted.contains(n)).collect();
            if !missing.is_empty() {
                let list = missing.iter().map(|m| format!("`{}`", m)).collect::<Vec<_>>().join(", ");
                let msg = format!("This `{}` literal doesn't set {}.", ci.name, list);
                self.err("E_MISSING_FIELD", e.span, msg).hint = Some("Give every field a value, or copy the rest from another value with `..base`.".into());
            }
        }
    }

    fn expr(&mut self, e: &Expr) {
        self.edge_dot_call(e);
        match &e.kind {
            // A numeric literal may run a `FromInt`/`FromFloat` impl.
            ExprKind::Int(_) => self.edge_trait("FromInt"),
            ExprKind::Float(_) => self.edge_trait("FromFloat"),
            ExprKind::BigInt(_) | ExprKind::Str(_) | ExprKind::Bool(_) | ExprKind::Unit | ExprKind::Hole(_) => {}
            ExprKind::Var(p) | ExprKind::Ctor(p) => self.resolve_value(e, p),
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
                    self.edge_trait("Neg");
                }
                self.expr(x);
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
                self.bind_params(params);
                self.block(body);
                self.frames.pop();
                self.locals.truncate(mark);
            }
            ExprKind::If(c, t, els) => {
                self.expr(c);
                let before = self.resume_used();
                self.block(t);
                let after_then = self.resume_used();
                self.set_resume_used(&before);
                if let Some(e) = els {
                    self.expr(e);
                }
                self.join_resume_used(&after_then);
            }
            ExprKind::Match(s, arms) => {
                self.expr(s);
                let mut bodies = Vec::new();
                for a in arms {
                    let mark = self.locals.len();
                    self.pat(&a.pat);
                    // A later arm may run after this guard, not this body.
                    if let Some(g) = &a.guard {
                        self.expr(g);
                    }
                    let guarded = self.resume_used();
                    self.expr(&a.body);
                    bodies.push(self.resume_used());
                    self.set_resume_used(&guarded);
                    self.locals.truncate(mark);
                }
                bodies.iter().for_each(|b| self.join_resume_used(b));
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
            // Like a contract, an assertion is a check, not control flow:
            // `return`, `break` and `continue` cannot leave it.
            ExprKind::Assert(x) => {
                self.frames.push(Frame::Assert);
                self.expr(x);
                self.frames.pop();
            }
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
                self.repeated(|w| w.block(body));
                self.frames.pop();
                self.locals.truncate(mark);
            }
            ExprKind::While { cond, body } => {
                self.repeated(|w| {
                    w.expr(cond);
                    w.frames.push(Frame::Loop);
                    w.block(body);
                    w.frames.pop();
                });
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
            ExprKind::NamedArg { value, .. } => self.expr(value),
            ExprKind::Comprehension { body, .. } => self.expr(body),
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
                        self.err("E_RESUME_IN_ABORT", e.span, "This clause handles an operation returning `Never`, which never resumes, so it can't call `resume`.".into())
                            .hint = Some("Return the handler's result directly, or give the operation a real result type (not `-> Never`) if it should resume.".into());
                    }
                    Some(b) => {
                        self.out.resume_of.insert(e.id, *b);
                    }
                    None => {
                        self.err("E_RESUME_OUTSIDE_HANDLER", e.span, "`resume` can only be used inside an effect handler clause.".into());
                    }
                }
                args.iter().for_each(|a| self.expr(a));
                if let Some(k) = self.resume.last() {
                    self.use_resume(*k);
                }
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
            let mut seen = HashSet::new();
            for p in &c.params {
                self.pat_seen(p, &mut seen);
            }
            // A `-> Never` operation never resumes: its clause has no
            // continuation to call.
            let abort = self.out.clause_op.get(&c.resume_id).is_some_and(|o| self.r.op(*o).kind == OpMod::Abort);
            if !abort {
                // `resume` is also a first-class value in the clause
                // (a continuation, never `Send`).
                self.locals.push(("resume".to_string(), c.resume_id));
            }
            self.resume.push(c.resume_id);
            self.resume_abort.push(abort);
            self.clause_state.push(ClauseState { state: var_mode.then_some(c.state_id), resume_used: false, assigned: Vec::new() });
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
                    self.out.stmt_vars.insert(*id);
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
                    // A local function's attributes are gated like a top-level one's.
                    for a in &f.attrs {
                        if let Some(d) = super::checks::reserved_attr(self.source, a) {
                            self.out.diags.push(d);
                        }
                    }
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
        self.pat_seen(p, &mut HashSet::new());
    }

    fn pat_seen(&mut self, p: &Pat, seen_binders: &mut HashSet<String>) {
        match &p.kind {
            PatKind::Var(n) => {
                if n != "_" && !seen_binders.insert(n.clone()) {
                    self.err("E_DUPLICATE", p.span, format!("The variable `{}` is bound more than once in this pattern.", n));
                }
                self.bind(p.id, n);
            }
            PatKind::As(n, inner) => {
                if n != "_" && !seen_binders.insert(n.clone()) {
                    self.err("E_DUPLICATE", p.span, format!("The variable `{}` is bound more than once in this pattern.", n));
                }
                self.bind(p.id, n);
                self.pat_seen(inner, seen_binders);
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
                        let (msg, hidden) = self.not_found(path, Role::Value, format!("I can't find a constructor named `{}`.", path.to_text()));
                        let d = self.err("E_UNBOUND", path.span, msg);
                        let quals: Vec<&str> = path.qual.iter().map(String::as_str).collect();
                        if hidden {
                            // The message is the whole story.
                        } else if let Some((hint, _)) = renamed_name_hint(&quals, &path.name) {
                            d.hint = Some(hint);
                        } else if let Some(s) = sugg {
                            d.hint = Some(format!("Did you mean `{}`?", s));
                        }
                    }
                }
                args.iter().for_each(|a| self.pat_seen(a, seen_binders));
            }
            PatKind::Struct(path, fields, rest) => {
                let mut dup_fields = HashSet::new();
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
                                        dup_fields.insert(n.clone());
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
                        let (msg, _) = self.not_found(path, Role::Value, format!("I can't find a struct or constructor named `{}`.", path.to_text()));
                        self.err("E_UNBOUND", path.span, msg);
                    }
                }
                for (name, sub, id) in fields {
                    match sub {
                        Some(sp) => self.pat_seen(sp, seen_binders),
                        None => {
                            if !dup_fields.contains(name) && name != "_" && !seen_binders.insert(name.clone()) {
                                self.err("E_DUPLICATE", p.span, format!("The variable `{}` is bound more than once in this pattern.", name));
                            }
                            self.bind(*id, name);
                        }
                    }
                }
            }
            PatKind::Tuple(items) => items.iter().for_each(|i| self.pat_seen(i, seen_binders)),
            PatKind::Record(fields, _) => {
                for (name, sub, id) in fields {
                    match sub {
                        Some(sp) => self.pat_seen(sp, seen_binders),
                        None => {
                            if name != "_" && !seen_binders.insert(name.clone()) {
                                self.err("E_DUPLICATE", p.span, format!("The variable `{}` is bound more than once in this pattern.", name));
                            }
                            self.bind(*id, name);
                        }
                    }
                }
            }
            _ => {}
        }
    }
}
