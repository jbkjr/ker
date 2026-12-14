//! Construction of [`Resolved`]: the resolution phases in order (prelude,
//! item collection, module scopes and imports, supertraits and impl traits,
//! body walking, declaration checks).

use std::collections::HashSet;

use crate::ast::*;
use crate::diag::Diagnostic;
use crate::ids::*;
use crate::span::{SourceId, Span};

use super::builtins::{register_local_state, register_prelude, std_sub_index, STD_PRIVATE_SUB, STD_SUBS, STD_SUB_TYPES};
use super::checks::{check_alias_cycles, check_declared_type_vars, check_row_aliases, item_feature_gate, param_kinds_from, row_var_uses, type_var_uses};
use super::model::*;
use super::walk::walk_bodies;
use super::STD_MODULE;

pub fn resolve(modules: Vec<LoadedModule>) -> Resolved {
    resolve_with(modules, false)
}

/// Resolve for a build profile: `release` makes `debug_trace` an error.
pub fn resolve_with(modules: Vec<LoadedModule>, release: bool) -> Resolved {
    let mut r = Resolved { modules, release, ..Default::default() };
    r.std_module = r.modules.iter().position(|m| m.is_std()).expect("prelude module must be loaded");
    let mut diags = Vec::new();
    // v0.4: hidden default functions, law properties, effect transcripts.
    let mut sugar = super::sugar::expand(&mut r.modules, &mut diags);
    let n_mod = r.modules.len();
    r.scopes = vec![ModScope::default(); n_mod];
    r.exports = vec![ModScope::default(); n_mod];
    let mut own = vec![ModScope::default(); n_mod];

    let prelude = register_prelude(&mut r);
    collect_items(&mut r, &mut own, &mut diags);
    register_local_state(&mut r);
    build_scopes(&mut r, &prelude, &own, &mut diags);
    resolve_supertraits(&mut r, &mut diags);
    resolve_impl_traits(&mut r, &mut diags);
    walk_bodies(&mut r, &mut diags);
    super::sugar::rewrite_calls(&mut r, &mut sugar, &mut diags);
    check_declared_type_vars(&r, &mut diags);
    r.cyclic_aliases = check_alias_cycles(&r, &mut diags);
    r.cyclic_row_aliases = check_row_aliases(&r, &mut diags);
    // C1 (`check_cyclic_constants`) needs the trait-dispatch edges, which
    // only type checking can find; the driver runs it afterwards.
    r.diagnostics = diags;
    r
}

/// Where an item being collected lives.
struct ItemCx<'q> {
    m: usize,
    idx: usize,
    source: SourceId,
    is_std: bool,
    /// `path::` for non-entry, non-std modules; empty otherwise.
    qual_prefix: &'q str,
}

impl ItemCx<'_> {
    fn add_def(&self, r: &mut Resolved, kind: DefKind, name: String, is_pub: bool, method: Option<usize>, span: Span) -> DefId {
        let id = DefId(r.defs.len() as u32);
        r.defs.push(DefInfo {
            id,
            kind,
            qualified: format!("{}{}", self.qual_prefix, name),
            name,
            module: self.m,
            source: self.source,
            item: self.idx,
            method,
            span,
            is_pub: is_pub || self.is_std && kind != DefKind::Fn,
            is_std: self.is_std,
            type_id: None,
            effect_id: None,
            trait_id: None,
            impl_id: None,
            alias_id: None,
        });
        id
    }

    fn dup(&self, diags: &mut Vec<Diagnostic>, scope_has: bool, name: &str, span: Span) {
        if scope_has {
            diags.push(Diagnostic::error("E_DUPLICATE", self.source, span, format!("`{}` is defined more than once in this module.", name)));
        }
    }
}

/// Create the definitions, types, constructors, effects, traits and impls
/// every module declares, and each module's own names and exports.
fn collect_items(r: &mut Resolved, own: &mut [ModScope], diags: &mut Vec<Diagnostic>) {
    for m in 0..r.modules.len() {
        let is_std = r.modules[m].is_std();
        let source = r.modules[m].source;
        let qual_prefix = if is_std || r.modules[m].path.is_empty() { String::new() } else { format!("{}::", r.modules[m].path.join("::")) };
        // Collection reads the current item directly and writes the tables.
        // Park the item list here to avoid cloning every function body.
        let items = std::mem::take(&mut r.modules[m].ast.items);
        for (idx, item) in items.iter().enumerate() {
            let cx = ItemCx { m, idx, source, is_std, qual_prefix: &qual_prefix };
            item_feature_gate(&item.kind, source, diags);
            collect_item(r, &mut own[m], &cx, item, diags);
        }
        r.modules[m].ast.items = items;
    }
}

fn collect_item(r: &mut Resolved, own: &mut ModScope, cx: &ItemCx, item: &Item, diags: &mut Vec<Diagnostic>) {
    let m = cx.m;
    match &item.kind {
        ItemKind::Use(_) => {}
        ItemKind::Row(ra) => {
            let id = RowAliasId(r.row_aliases.len() as u32);
            r.row_aliases.push(RowAliasInfo { id, name: ra.name.clone(), params: ra.params.clone(), row: ra.row.clone(), module: m, source: cx.source, name_span: ra.name_span });
            cx.dup(diags, own.rows.contains_key(&ra.name) || own.effects.contains_key(&ra.name), &ra.name, ra.name_span);
            own.rows.insert(ra.name.clone(), id);
            if ra.vis.is_pub() {
                r.exports[m].rows.insert(ra.name.clone(), id);
            }
        }
        ItemKind::Type(_) | ItemKind::Struct(_) => collect_type(r, own, cx, item, diags),
        ItemKind::Alias(a) => {
            let d = cx.add_def(r, DefKind::Alias, a.name.clone(), a.vis.is_pub(), None, item.span);
            let aid = AliasId(r.aliases.len() as u32);
            r.defs[d.index()].alias_id = Some(aid);
            let mut uses = Vec::new();
            type_var_uses(&a.ty, &mut uses);
            let param_kinds = param_kinds_from(&a.params, &uses);
            r.aliases.push(AliasInfo { id: aid, def: d, name: a.name.clone(), params: a.params.clone(), param_kinds, ty: a.ty.clone(), module: m });
            cx.dup(diags, own.types.contains_key(&a.name), &a.name, a.name_span);
            own.types.insert(a.name.clone(), TypeRef::Alias(aid));
            if a.vis.is_pub() {
                r.exports[m].types.insert(a.name.clone(), TypeRef::Alias(aid));
            }
        }
        ItemKind::Effect(e) => collect_effect(r, own, cx, item, e, diags),
        ItemKind::Trait(t) => collect_trait(r, own, cx, item, t, diags),
        ItemKind::Impl(i) => {
            let name = format!("{}[{}]", i.trait_name.to_text(), crate::fmt::type_to_string(&i.ty));
            let d = cx.add_def(r, DefKind::Impl, format!("impl {}", name), false, None, item.span);
            let iid = ImplId(r.impls.len() as u32);
            r.defs[d.index()].impl_id = Some(iid);
            let mut methods = Vec::new();
            for (k, meth) in i.methods.iter().enumerate() {
                let md = cx.add_def(r, DefKind::ImplMethod, format!("{}.{}", name, meth.name), false, Some(k), meth.span);
                r.defs[md.index()].impl_id = Some(iid);
                methods.push((meth.name.clone(), md));
            }
            r.impls.push(ImplInfo { id: iid, def: d, trait_id: None, module: m, methods });
        }
        ItemKind::Fn(f) => {
            let d = cx.add_def(r, DefKind::Fn, f.name.clone(), f.vis.is_pub(), None, item.span);
            cx.dup(diags, own.values.contains_key(&f.name), &f.name, f.name_span);
            own.values.insert(f.name.clone(), ValueRef::Def(d));
            // `std` sub-module functions: `dict__insert` is `dict::insert`.
            if cx.is_std {
                if let Some((sub, rest)) = f.name.split_once("__") {
                    if STD_SUBS.contains(&sub) && !rest.is_empty() {
                        let i = std_sub_index(r, sub);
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
            let d = cx.add_def(r, DefKind::Let, l.name.clone(), l.vis.is_pub(), None, item.span);
            cx.dup(diags, own.values.contains_key(&l.name), &l.name, l.name_span);
            own.values.insert(l.name.clone(), ValueRef::Def(d));
            if l.vis.is_pub() {
                r.exports[m].values.insert(l.name.clone(), ValueRef::Def(d));
            }
        }
        ItemKind::Test(t) => {
            cx.add_def(r, DefKind::Test, t.name.clone(), false, None, item.span);
        }
        ItemKind::Prop(p) => {
            cx.add_def(r, DefKind::Prop, p.name.clone(), false, None, item.span);
        }
    }
}

/// A `type` or `struct` declaration.
fn collect_type(r: &mut Resolved, own: &mut ModScope, cx: &ItemCx, item: &Item, diags: &mut Vec<Diagnostic>) {
    let m = cx.m;
    let source = cx.source;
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
    // A prelude type that lives in a `std` sub-module (`List` in
    // `std::list`): visible inside the prelude, exported only through its
    // sub-module.
    let sub_home = if cx.is_std { STD_SUB_TYPES.iter().find(|(t, _)| *t == name).map(|(_, sub)| std_sub_index(r, sub)) } else { None };
    let d = cx.add_def(r, DefKind::Type, name.clone(), vis.is_pub(), None, item.span);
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
        cx.dup(diags, own.values.contains_key(&vname), &vname, vspan);
        own.values.insert(vname.clone(), ValueRef::Ctor(cid));
        if let Some(i) = sub_home {
            r.std_subs[i].1.values.insert(vname.clone(), ValueRef::Ctor(cid));
        } else if vis.is_pub() && !opaque {
            r.exports[m].values.insert(vname.clone(), ValueRef::Ctor(cid));
        }
    }
    let param_kinds = param_kinds_from(&params, &uses);
    let derives: Vec<String> = match &item.kind {
        ItemKind::Type(t) => t.derives.iter().map(|p| p.name.clone()).collect(),
        ItemKind::Struct(st) => st.derives.iter().map(|p| p.name.clone()).collect(),
        _ => vec![],
    };
    let foreign = match &item.kind {
        ItemKind::Type(t) => t.ext.as_ref().map(|x| x.drop.clone()),
        _ => None,
    };
    r.types.push(TypeInfo { id: tid, def: Some(d), name: name.clone(), params, param_kinds, is_struct, ctors, opaque, module: m, builtin: None, derives, foreign });
    cx.dup(diags, own.types.contains_key(&name), &name, name_span);
    own.types.insert(name.clone(), TypeRef::Type(tid));
    if let Some(i) = sub_home {
        r.std_subs[i].1.types.insert(name.clone(), TypeRef::Type(tid));
    } else if vis.is_pub() {
        r.exports[m].types.insert(name.clone(), TypeRef::Type(tid));
    }
}

fn collect_effect(r: &mut Resolved, own: &mut ModScope, cx: &ItemCx, item: &Item, e: &EffectDecl, diags: &mut Vec<Diagnostic>) {
    let m = cx.m;
    let is_std = cx.is_std;
    let d = cx.add_def(r, DefKind::Effect, e.name.clone(), e.vis.is_pub(), None, item.span);
    let eid = EffectId(r.effects.len() as u32);
    r.defs[d.index()].effect_id = Some(eid);
    let mut ops = Vec::new();
    for (i, op) in e.ops.iter().enumerate() {
        let oid = OpId(r.ops.len() as u32);
        r.ops.push(OpInfo { id: oid, effect: eid, index: i as u32, name: op.name.clone(), sig: op.clone() });
        ops.push(oid);
        cx.dup(diags, own.values.contains_key(&op.name), &op.name, op.span);
        own.values.insert(op.name.clone(), ValueRef::Op(oid));
        if e.vis.is_pub() {
            r.exports[m].values.insert(op.name.clone(), ValueRef::Op(oid));
        }
    }
    // v0.6: `Net` (prelude) and `std::process`'s `Process` reach the host
    // too: an unhandled operation goes to the host's network / process
    // layer (and is recorded by `ker run --record`). v0.6-rc2: `Sync` (the
    // `std::shared` cells) is provided by the runtime too; it has no
    // operations, so nothing ever reaches the host through it.
    // v1.1: `DeviceOpen` (opening an accelerator session) too.
    // v1.2: `Args` and `Env` (the command line and the environment,
    // snapshotted once at startup) and the operation-less `Foreign` (the
    // runtime's C trusted computing base).
    let host = (is_std && matches!(e.name.as_str(), "Stdout" | "Stderr" | "Stdin" | "ReadFS" | "WriteFS" | "Clock" | "Rand" | "RuntimeStats" | "Net" | "Sync" | "DeviceOpen" | "Args" | "Env" | "Foreign"))
        || (e.name == "Process" && r.modules[m].path == ["std", "process"]);
    // Thread-safety metadata: the host console streams, file
    // system and clock are certified thread-safe, and so are the
    // RCU cells behind `Sync` and the immutable startup snapshots behind
    // `Args` and `Env`; the context-bound RNG, the runtime counters,
    // `Foreign` C code, user effects and capability handles are not.
    let thread_safe = is_std && matches!(e.name.as_str(), "Stdout" | "Stderr" | "Stdin" | "ReadFS" | "WriteFS" | "Clock" | "Sync" | "Args" | "Env");
    // Row labels identify effects, so they must be unique:
    // an entry-module `Throw` next to std's `Throw` gets its
    // own label (shown as `Throw`; see `types::label_name`).
    let mut label = format!("{}{}", cx.qual_prefix, e.name);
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
    cx.dup(diags, own.effects.contains_key(&e.name) || own.rows.contains_key(&e.name), &e.name, e.name_span);
    own.effects.insert(e.name.clone(), eid);
    if e.vis.is_pub() {
        r.exports[m].effects.insert(e.name.clone(), eid);
    }
}

fn collect_trait(r: &mut Resolved, own: &mut ModScope, cx: &ItemCx, item: &Item, t: &TraitDecl, diags: &mut Vec<Diagnostic>) {
    let m = cx.m;
    let d = cx.add_def(r, DefKind::Trait, t.name.clone(), t.vis.is_pub(), None, item.span);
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
        cx.dup(diags, own.values.contains_key(&meth.name), &meth.name, meth.span);
        own.values.insert(meth.name.clone(), ValueRef::Method(tid, i as u32));
        if t.vis.is_pub() {
            r.exports[m].values.insert(meth.name.clone(), ValueRef::Method(tid, i as u32));
        }
    }
    own.traits.insert(t.name.clone(), tid);
    if t.vis.is_pub() {
        r.exports[m].traits.insert(t.name.clone(), tid);
    }
}

/// Build effective scopes: prelude, then own items and imports. Module
/// definitions and explicit imports silently shadow the prelude (so the
/// prelude can grow without breaking programs). Modules are processed
/// dependencies first, so `pub use` re-exports are visible to importers;
/// the module graph must be acyclic (`E_MODULE_CYCLE`).
fn build_scopes(r: &mut Resolved, prelude: &ModScope, own: &[ModScope], diags: &mut Vec<Diagnostic>) {
    let std = r.std_module;
    let mut std_layer = prelude.clone();
    std_layer.absorb(&r.exports[std]);
    let order = module_order(r, diags);
    for m in order {
        let mut scope = std_layer.clone();
        if m == std {
            scope.absorb(&own[m]);
            let i = std_sub_index(r, STD_PRIVATE_SUB);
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
                apply_use(r, &u, &scope, &mut imported, source, diags);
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
}

/// Resolve each user trait's supertraits.
fn resolve_supertraits(r: &mut Resolved, diags: &mut Vec<Diagnostic>) {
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
}

/// Resolve the trait each `impl` names.
fn resolve_impl_traits(r: &mut Resolved, diags: &mut Vec<Diagnostic>) {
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
}

/// The loaded embedded standard-library module (`std::json`) that the
/// `use` path names from module `importer`: the module itself
/// (`use std::json`, `use std::json::{parse}`) or the module of one of its
/// items (`use std::json::parse`). A module's own path never names itself,
/// so `std::fs` can still re-export the prelude's `std::fs` sub-module.
pub(super) fn stdlib_import_target(r: &Resolved, path: &[String], importer: usize) -> Option<usize> {
    if path.len() < 2 || path[0] != STD_MODULE {
        return None;
    }
    let find = |p: &[String]| r.modules.iter().position(|m| m.path == p && !m.is_std());
    find(&path[..2]).filter(|t| *t != importer && path.len() <= 3)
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
                    if let Some(t) = stdlib_import_target(r, &u.path, m) {
                        edges[m].push((t, u.span));
                    }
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
    // v0.6: an embedded standard-library module (`std::json`) is imported
    // like any other module, below.
    let importer = r.modules.iter().position(|m| m.source == source).unwrap_or(usize::MAX);
    let stdlib_module = stdlib_import_target(r, path, importer).is_some();
    // std and its sub-modules.
    if path.first().map(|s| s.as_str()) == Some(STD_MODULE) && !stdlib_module {
        if path.get(1).map(|s| s.as_str()) == Some("sorted_set") {
            diags.push(
                Diagnostic::error("E_UNKNOWN_MODULE", source, u.span, "`std::sorted_set` was merged into `std::set`.".to_string())
                    .with_hint("`Set` is now the one canonical sorted set: use `std::set` (`set::insert`, `set::range`, ...) and `Set[k]` instead of `SortedSet[k]`."),
            );
            return;
        }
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
