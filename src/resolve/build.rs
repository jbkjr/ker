//! Construction of [`Resolved`]: the resolution phases in order (prelude,
//! item collection, module scopes and imports, supertraits and impl traits,
//! body walking, declaration checks).

use std::collections::{HashMap, HashSet};

use crate::ast::*;
use crate::diag::Diagnostic;
use crate::ids::*;
use crate::span::{SourceId, Span};
use crate::types::Kind;

use super::builtins::{register_local_state, register_prelude, std_sub_index, STD_PRIVATE_SUB, STD_SUBS, STD_SUB_TYPES};
use super::checks::{check_alias_cycles, check_declared_type_vars, check_row_aliases, infer_param_kinds, item_feature_gate};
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
    // v0.4: hidden default and law functions, effect transcripts.
    let mut sugar = super::sugar::expand(&mut r.modules, &mut diags);
    let n_mod = r.modules.len();
    r.scopes = vec![ModScope::default(); n_mod];
    r.exports = vec![ModScope::default(); n_mod];
    r.pkg_exports = vec![ModScope::default(); n_mod];
    let mut own = vec![ModScope::default(); n_mod];

    let prelude = register_prelude(&mut r);
    collect_items(&mut r, &mut own, &mut diags);
    register_local_state(&mut r);
    build_scopes(&mut r, &prelude, &own, &mut diags);
    resolve_op_kinds(&mut r, &mut diags);
    super::sugar::derive_transcripts(&mut r, &mut sugar, &mut diags);
    resolve_supertraits(&mut r, &mut diags);
    resolve_impl_traits(&mut r, &mut diags);
    super::laws::attach_laws(&mut r, &mut sugar, &mut diags);
    check_test_names(&r, &mut diags);
    walk_bodies(&mut r, &mut diags);
    super::sugar::rewrite_calls(&mut r, &mut sugar, &mut diags);
    // Once every declaration is in, derived ones included.
    infer_param_kinds(&mut r);
    check_declared_type_vars(&r, &mut diags);
    r.cyclic_aliases = check_alias_cycles(&r, &mut diags);
    r.cyclic_row_aliases = check_row_aliases(&r, &mut diags);
    super::CallGraph::locate_locals(&mut r);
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
    fn add_def(&self, r: &mut Resolved, kind: DefKind, name: String, vis: Visibility, method: Option<usize>, span: Span) -> DefId {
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
            vis,
            is_pub: vis.is_pub() || self.is_std && kind != DefKind::Fn,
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

/// `path::` for a non-entry, non-std module; empty otherwise.
fn qual_prefix(r: &Resolved, m: usize) -> String {
    if r.modules[m].is_std() || r.modules[m].path.is_empty() {
        String::new()
    } else {
        format!("{}::", r.modules[m].path.join("::"))
    }
}

/// Export `name` from module `m` as far as `vis` allows.
fn export(r: &mut Resolved, m: usize, vis: Visibility, name: &str, b: Binding) {
    if vis.is_pkg_visible() {
        r.pkg_exports[m].insert(name, b);
    }
    if vis.is_pub() {
        r.exports[m].insert(name, b);
    }
}

/// Create the definitions, types, constructors, effects, traits and impls
/// every module declares, and each module's own names and exports.
fn collect_items(r: &mut Resolved, own: &mut [ModScope], diags: &mut Vec<Diagnostic>) {
    for m in 0..r.modules.len() {
        let is_std = r.modules[m].is_std();
        let source = r.modules[m].source;
        let qual_prefix = qual_prefix(r, m);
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

/// No two tests of a module share a name, whether written or generated from
/// a law: the name is a test's identity in `--filter`, the test cache and
/// `replay:` lines. The generated ones come first, so that the error is at a
/// name someone can change.
fn check_test_names(r: &Resolved, diags: &mut Vec<Diagnostic>) {
    for md in &r.modules {
        let tests = |generated: bool| {
            md.ast.items.iter().filter_map(move |item| match &item.kind {
                ItemKind::Test(t) if !generated => Some((t.name.as_str(), item.span, false)),
                ItemKind::Prop(p) if p.law.is_some() == generated => Some((p.name.as_str(), item.span, generated)),
                _ => None,
            })
        };
        let mut names: HashMap<&str, bool> = HashMap::new();
        for (name, span, generated) in tests(true).chain(tests(false)) {
            let Some(from_law) = names.insert(name, generated) else { continue };
            let d = Diagnostic::error("E_DUPLICATE", md.source, span, format!("Two tests in this module are named {:?}. A name identifies a test in `--filter` and `replay:` lines; rename one.", name));
            diags.push(if from_law { d.with_hint("`ker test` gives that name to the test it makes from the law, for an `impl` or a `test laws` line of this module.") } else { d });
        }
    }
}

fn collect_item(r: &mut Resolved, own: &mut ModScope, cx: &ItemCx, item: &Item, diags: &mut Vec<Diagnostic>) {
    let m = cx.m;
    match &item.kind {
        ItemKind::Use(_) => {}
        ItemKind::Row(ra) => {
            cx.add_def(r, DefKind::Alias, ra.name.clone(), ra.vis, None, item.span);
            let id = RowAliasId(r.row_aliases.len() as u32);
            r.row_aliases.push(RowAliasInfo { id, name: ra.name.clone(), params: ra.params.clone(), param_kinds: Vec::new(), row: ra.row.clone(), module: m, source: cx.source, name_span: ra.name_span });
            cx.dup(diags, own.rows.contains_key(&ra.name) || own.effects.contains_key(&ra.name), &ra.name, ra.name_span);
            own.rows.insert(ra.name.clone(), id);
            export(r, m, ra.vis, &ra.name, Binding::Row(id));
        }
        ItemKind::Type(_) | ItemKind::Struct(_) => collect_type(r, own, cx, item, diags),
        ItemKind::Alias(a) => {
            let d = cx.add_def(r, DefKind::Alias, a.name.clone(), a.vis, None, item.span);
            let aid = AliasId(r.aliases.len() as u32);
            r.defs[d.index()].alias_id = Some(aid);
            r.aliases.push(AliasInfo { id: aid, def: d, name: a.name.clone(), params: a.params.clone(), param_kinds: Vec::new(), ty: a.ty.clone(), module: m });
            cx.dup(diags, own.types.contains_key(&a.name), &a.name, a.name_span);
            own.types.insert(a.name.clone(), TypeRef::Alias(aid));
            export(r, m, a.vis, &a.name, Binding::Type(TypeRef::Alias(aid)));
        }
        ItemKind::Effect(e) => collect_effect(r, own, cx, item, e, diags),
        ItemKind::Trait(t) => collect_trait(r, own, cx, item, t, diags),
        ItemKind::Impl(i) => {
            let name = format!("{}[{}]", i.trait_name.to_text(), crate::fmt::type_to_string(&i.ty));
            let d = cx.add_def(r, DefKind::Impl, format!("impl {}", name), Visibility::Private, None, item.span);
            let iid = ImplId(r.impls.len() as u32);
            r.defs[d.index()].impl_id = Some(iid);
            let mut methods = Vec::new();
            for (k, meth) in i.methods.iter().enumerate() {
                let md = cx.add_def(r, DefKind::ImplMethod, format!("{}.{}", name, meth.name), Visibility::Private, Some(k), meth.span);
                r.defs[md.index()].impl_id = Some(iid);
                methods.push((meth.name.clone(), md));
            }
            r.impls.push(ImplInfo { id: iid, def: d, trait_id: None, module: m, methods });
        }
        ItemKind::Fn(f) => {
            let d = cx.add_def(r, DefKind::Fn, f.name.clone(), f.vis, None, item.span);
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
            export(r, m, f.vis, &f.name, Binding::Value(ValueRef::Def(d)));
        }
        ItemKind::Let(l) => {
            let d = cx.add_def(r, DefKind::Let, l.name.clone(), l.vis, None, item.span);
            cx.dup(diags, own.values.contains_key(&l.name), &l.name, l.name_span);
            own.values.insert(l.name.clone(), ValueRef::Def(d));
            export(r, m, l.vis, &l.name, Binding::Value(ValueRef::Def(d)));
        }
        ItemKind::Test(t) => {
            cx.add_def(r, DefKind::Test, t.name.clone(), Visibility::Private, None, item.span);
        }
        ItemKind::Prop(p) => {
            cx.add_def(r, DefKind::Prop, p.name.clone(), Visibility::Private, None, item.span);
        }
    }
}

/// Add generated items to module `m` once scopes are built, as collection
/// would have: each joins `m`'s scope and, by its visibility, its exports.
/// Two generated items share a name only when declarations they come from do
/// (two effects `S`), so a collision is reported when nothing else is wrong.
pub(super) fn add_items(r: &mut Resolved, m: usize, items: Vec<Item>, diags: &mut Vec<Diagnostic>) {
    let prefix = qual_prefix(r, m);
    let mut scope = std::mem::take(&mut r.scopes[m]);
    let mut collisions = Vec::new();
    for item in items {
        let cx = ItemCx { m, idx: r.modules[m].ast.items.len(), source: r.modules[m].source, is_std: r.modules[m].is_std(), qual_prefix: &prefix };
        collect_item(r, &mut scope, &cx, &item, &mut collisions);
        r.modules[m].ast.items.push(item);
    }
    r.scopes[m] = scope;
    if !diags.iter().any(Diagnostic::is_error) {
        diags.append(&mut collisions);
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
    let d = cx.add_def(r, DefKind::Type, name.clone(), vis, None, item.span);
    let tid = TypeId(r.types.len() as u32);
    r.defs[d.index()].type_id = Some(tid);
    let mut ctors = Vec::new();
    for (tag, (vname, fields, names, vspan)) in variants.into_iter().enumerate() {
        if let Some(ns) = &names {
            let mut seen = HashSet::new();
            for n in ns {
                if !seen.insert(n.clone()) {
                    diags.push(Diagnostic::error("E_DUPLICATE", source, vspan, format!("The field `{}` is declared more than once in `{}`.", n, vname)));
                }
            }
        }
        let cid = CtorId(r.ctors.len() as u32);
        r.ctors.push(CtorInfo { id: cid, type_id: tid, tag: tag as u32, name: vname.clone(), fields, field_names: names, span: vspan });
        ctors.push(cid);
        cx.dup(diags, own.values.contains_key(&vname), &vname, vspan);
        own.values.insert(vname.clone(), ValueRef::Ctor(cid));
        if let Some(i) = sub_home {
            r.std_subs[i].1.values.insert(vname.clone(), ValueRef::Ctor(cid));
        } else if !opaque {
            export(r, m, vis, &vname, Binding::Value(ValueRef::Ctor(cid)));
        }
    }
    let derives: Vec<String> = match &item.kind {
        ItemKind::Type(t) => t.derives.iter().map(|p| p.name.clone()).collect(),
        ItemKind::Struct(st) => st.derives.iter().map(|p| p.name.clone()).collect(),
        _ => vec![],
    };
    let foreign = match &item.kind {
        ItemKind::Type(t) => t.ext.as_ref().map(|x| x.drop.clone()),
        _ => None,
    };
    r.types.push(TypeInfo { id: tid, def: Some(d), name: name.clone(), params, param_kinds: Vec::new(), is_struct, ctors, opaque, module: m, builtin: None, derives, foreign });
    cx.dup(diags, own.types.contains_key(&name), &name, name_span);
    own.types.insert(name.clone(), TypeRef::Type(tid));
    if let Some(i) = sub_home {
        r.std_subs[i].1.types.insert(name.clone(), TypeRef::Type(tid));
    } else {
        export(r, m, vis, &name, Binding::Type(TypeRef::Type(tid)));
    }
}

fn collect_effect(r: &mut Resolved, own: &mut ModScope, cx: &ItemCx, item: &Item, e: &EffectDecl, diags: &mut Vec<Diagnostic>) {
    let m = cx.m;
    let is_std = cx.is_std;
    let d = cx.add_def(r, DefKind::Effect, e.name.clone(), e.vis, None, item.span);
    let eid = EffectId(r.effects.len() as u32);
    r.defs[d.index()].effect_id = Some(eid);
    let mut ops = Vec::new();
    for (i, op) in e.ops.iter().enumerate() {
        let oid = OpId(r.ops.len() as u32);
        r.ops.push(OpInfo { id: oid, effect: eid, index: i as u32, name: op.name.clone(), sig: op.clone(), kind: op.modifier.unwrap_or(OpMod::Plain) });
        ops.push(oid);
        cx.dup(diags, own.values.contains_key(&op.name), &op.name, op.span);
        own.values.insert(op.name.clone(), ValueRef::Op(oid));
        export(r, m, e.vis, &op.name, Binding::Value(ValueRef::Op(oid)));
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
    r.effects.push(EffectInfo { id: eid, def: Some(d), name: e.name.clone(), label, params: e.params.clone(), param_kinds: Vec::new(), ops, is_div: false, host, is_cap: e.is_cap, thread_safe, module: m });
    cx.dup(diags, own.effects.contains_key(&e.name) || own.rows.contains_key(&e.name), &e.name, e.name_span);
    own.effects.insert(e.name.clone(), eid);
    export(r, m, e.vis, &e.name, Binding::Effect(eid));
}

fn collect_trait(r: &mut Resolved, own: &mut ModScope, cx: &ItemCx, item: &Item, t: &TraitDecl, diags: &mut Vec<Diagnostic>) {
    let m = cx.m;
    let dup_trait = own.traits.contains_key(&t.name);
    cx.dup(diags, dup_trait, &t.name, t.name_span);
    let d = cx.add_def(r, DefKind::Trait, t.name.clone(), t.vis, None, item.span);
    let tid = TraitId(r.traits.len() as u32);
    r.defs[d.index()].trait_id = Some(tid);
    let assoc_types = t.assoc_types.iter().map(|(n, _)| n.clone()).collect();
    r.traits.push(TraitInfo { id: tid, def: Some(d), name: t.name.clone(), param: t.param.clone(), methods: t.methods.clone(), structural: false, param_kinds: vec![Kind::Type], builtin_pred: None, module: m, supertraits: vec![], assoc_types });
    for (i, meth) in t.methods.iter().enumerate() {
        cx.dup(diags, own.values.contains_key(&meth.name), &meth.name, meth.span);
        own.values.insert(meth.name.clone(), ValueRef::Method(tid, i as u32));
        export(r, m, t.vis, &meth.name, Binding::Value(ValueRef::Method(tid, i as u32)));
    }
    if !dup_trait {
        own.traits.insert(t.name.clone(), tid);
        export(r, m, t.vis, &t.name, Binding::Trait(tid));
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
    r.exports[std] = std_layer.clone();
    r.pkg_exports[std] = std_layer.clone();
    for m in module_order(r, diags) {
        let mut scope = std_layer.clone();
        if m == std {
            scope.absorb(&own[m]);
            let i = std_sub_index(r, STD_PRIVATE_SUB);
            scope.modules.insert(STD_PRIVATE_SUB.to_string(), ModRef::StdSub(i as u32));
        } else {
            let uses: Vec<UseDecl> = r.modules[m]
                .ast
                .items
                .iter()
                .filter_map(|i| if let ItemKind::Use(u) = &i.kind { Some(u.clone()) } else { None })
                .collect();
            let source = r.modules[m].source;
            // Each visibility level binds its own candidates by the same
            // rule (`bind`): the module itself sees its items and every
            // import, the package its package-visible ones, other packages
            // its public ones. Each level keeps which of its names an
            // effect's import brought along, so a name a `use` writes wins
            // over one of them in either order; of two operations of
            // imported effects that share a name, the later `use` wins.
            let mut local = own[m].clone();
            let [mut in_local, mut in_pkg, mut in_pub] = [(); 3].map(|_| HashSet::<String>::new());
            for u in uses {
                let mut imports = Vec::new();
                apply_use(r, m, &u, &mut imports, source, diags);
                for imp in imports {
                    if !bind(&mut local, &mut in_local, &imp) {
                        diags.push(Diagnostic::error("E_DUPLICATE", source, imp.span, format!("`{}` is already defined or imported in this module.", imp.name)));
                        continue;
                    }
                    // The local level holds every candidate, so a conflict
                    // at a narrower level was reported there.
                    if u.vis.is_pkg_visible() {
                        bind(&mut r.pkg_exports[m], &mut in_pkg, &imp);
                    }
                    // `pub use` re-exports across packages only what the other
                    // module exports across packages.
                    if u.vis.is_pub() && imp.ext_pub {
                        bind(&mut r.exports[m], &mut in_pub, &imp);
                    }
                }
            }
            scope.absorb(&local);
        }
        r.scopes[m] = scope;
    }
}

/// One name a `use` brings into a module.
struct Import {
    name: String,
    binding: Binding,
    /// Named by the `use`, rather than an operation of an effect it names.
    explicit: bool,
    /// The other module exports it across packages too.
    ext_pub: bool,
    span: Span,
}

/// Bind an import in one visibility level of a module's scope (its items
/// and earlier imports at that level). A name the `use` writes wins over an
/// operation that came along with its effect, in either order, and of two
/// operations that came along the later wins. False when it conflicts with
/// a different binding named explicitly.
fn bind(local: &mut ModScope, incidental: &mut HashSet<String>, imp: &Import) -> bool {
    let came_along = |incidental: &HashSet<String>| matches!(imp.binding, Binding::Value(_)) && incidental.contains(&imp.name);
    match local.get(&imp.name, imp.binding) {
        Some(b) if b == imp.binding => {
            if imp.explicit {
                incidental.remove(&imp.name);
            }
            true
        }
        Some(_) if came_along(incidental) => {
            local.insert(&imp.name, imp.binding);
            if imp.explicit {
                incidental.remove(&imp.name);
            }
            true
        }
        Some(_) => !imp.explicit,
        None => {
            local.insert(&imp.name, imp.binding);
            if !imp.explicit {
                incidental.insert(imp.name.clone());
            }
            true
        }
    }
}

/// Decide each effect operation's kind ([`OpInfo::kind`]): a bare operation
/// whose result type resolves to the built-in `Never` is abortive. Such an
/// operation already aborts, so a `ctl` or `multi` modifier on it is refused.
fn resolve_op_kinds(r: &mut Resolved, diags: &mut Vec<Diagnostic>) {
    for o in 0..r.ops.len() {
        let module = r.effect(r.ops[o].effect).module;
        let sig = &r.ops[o].sig;
        if !resolves_to_never(r, &TypeFrame { module, alias: None, params: &[], args: &[], outer: None }, &sig.ret) {
            continue;
        }
        match sig.modifier {
            None => r.ops[o].kind = OpMod::Abort,
            Some(m) => diags.push(Diagnostic::error(
                "E_OP_MODIFIER",
                r.modules[module].source,
                sig.ret.span(),
                format!("An operation returning `Never` already aborts (it unwinds to its handler and never resumes); drop `{}`.", m.as_str()),
            )),
        }
    }
}

/// Where a type expression is read while expanding aliases: the module, and
/// for an alias body the alias, its parameters and the arguments that bind
/// them (read in the `outer` frame).
struct TypeFrame<'a> {
    module: usize,
    alias: Option<AliasId>,
    params: &'a [String],
    args: &'a [TypeExpr],
    outer: Option<&'a TypeFrame<'a>>,
}

/// Does `ty`, read in `frame`, resolve to the built-in `Never`? Aliases are
/// expanded with their arguments; an alias that reaches itself does not
/// resolve (the cycle is reported by `check_alias_cycles`).
fn resolves_to_never(r: &Resolved, frame: &TypeFrame, ty: &TypeExpr) -> bool {
    match ty {
        TypeExpr::Var(v, _) => match (frame.params.iter().position(|p| p == v), frame.outer) {
            (Some(i), Some(outer)) => resolves_to_never(r, outer, &frame.args[i]),
            _ => false,
        },
        TypeExpr::Named { path, args, .. } => match r.lookup_type(frame.module, path) {
            Some(TypeRef::Type(t)) => args.is_empty() && r.ty(t).builtin == Some(BuiltinType::Never),
            Some(TypeRef::Alias(a)) => {
                let ai = &r.aliases[a.index()];
                let cyclic = std::iter::successors(Some(frame), |x| x.outer).any(|x| x.alias == Some(a));
                !cyclic && ai.params.len() == args.len() && resolves_to_never(r, &TypeFrame { module: ai.module, alias: Some(a), params: &ai.params, args, outer: Some(frame) }, &ai.ty)
            }
            None => false,
        },
        _ => false,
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

/// Resolve the trait each `impl` names, and note which of its methods the
/// trait declares `total`.
fn resolve_impl_traits(r: &mut Resolved, diags: &mut Vec<Diagnostic>) {
    for i in 0..r.impls.len() {
        let def = r.impls[i].def;
        let m = r.def(def).module;
        if let ItemKind::Impl(decl) = &r.item(def).kind {
            let path = decl.trait_name.clone();
            match r.lookup_trait(m, &path) {
                Some(t) => {
                    let total = |f: &&FnDecl| r.trait_(t).methods.iter().any(|m| m.name == f.name && m.is_total);
                    let bound: Vec<_> = decl.methods.iter().filter(total).map(|f| (f.id, t)).collect();
                    r.total_by_trait.extend(bound);
                    r.impls[i].trait_id = Some(t);
                }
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
                let target = (1..=u.path.len())
                    .rev()
                    .find_map(|len| find(&u.path[..len]).filter(|&t| t != m || len == u.path.len()));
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

/// What `u` imports into module `importer`, in order.
fn apply_use(r: &Resolved, importer: usize, u: &UseDecl, out: &mut Vec<Import>, source: SourceId, diags: &mut Vec<Diagnostic>) {
    let path = &u.path;
    let find_module = |p: &[String]| r.modules.iter().position(|m| m.path == p);
    // A module path, maybe through re-exports, and whether every step is
    // exported across packages. `Err` names a `pub(pkg)` step that another
    // package cannot see.
    let resolve_mod_path = |p: &[String]| -> Option<Result<(ModRef, bool), String>> {
        if let Some(mi) = find_module(p) {
            return Some(Ok((ModRef::Module(mi), true)));
        }
        let mut hidden = None;
        for k in (1..p.len()).rev() {
            let Some(mi) = find_module(&p[..k]) else { continue };
            let mut cur = ModRef::Module(mi);
            let mut ext_pub = true;
            let mut ok = true;
            for seg in &p[k..] {
                let next = match cur {
                    ModRef::Module(ci) => {
                        let next = r.visible_exports(importer, ci).modules.get(seg);
                        if next.is_none() && r.pkg_exports[ci].modules.contains_key(seg) {
                            hidden.get_or_insert_with(|| pkg_private(seg, &r.modules[ci].path.join("::")));
                        }
                        ext_pub = ext_pub && next.is_some() && r.exports[ci].modules.get(seg) == next;
                        next
                    }
                    ModRef::StdSub(si) => r.std_subs[si as usize].1.modules.get(seg),
                };
                let Some(&next) = next else {
                    ok = false;
                    break;
                };
                cur = next;
            }
            if ok {
                return Some(Ok((cur, ext_pub)));
            }
        }
        hidden.map(Err)
    };
    // Every binding of `name` in `from`, and the operations of an effect
    // among them; `ext` is what the module exports across packages.
    let import_from = |from: &ModScope, ext: Option<&ModScope>, name: &str, span: Span, out: &mut Vec<Import>| -> bool {
        let found = from.named(name);
        for &b in &found {
            let ext_pub = ext.is_some_and(|e| e.get(name, b) == Some(b));
            out.push(Import { name: name.to_string(), binding: b, explicit: true, ext_pub, span });
            if let Binding::Effect(e) = b {
                for o in &r.effect(e).ops {
                    out.push(Import { name: r.op(*o).name.clone(), binding: Binding::Value(ValueRef::Op(*o)), explicit: false, ext_pub, span });
                }
            }
        }
        !found.is_empty()
    };
    let is_pkg_private = |mod_idx: Option<usize>, name: &str| {
        mod_idx.is_some_and(|mi| !r.same_package(importer, mi) && !r.pkg_exports[mi].named(name).is_empty())
    };
    let no_item = |mod_idx: Option<usize>, mod_name: &str, name: &str| {
        if is_pkg_private(mod_idx, name) {
            pkg_private(name, mod_name)
        } else {
            format!("`{}` has no public item named `{}`.", mod_name, name)
        }
    };
    let path_too_long = |p: &[String]| {
        format!(
            "This module path is {} bytes long. A module's path can be at most {} bytes.",
            crate::driver::module_path_bytes(p),
            crate::driver::MAX_MODULE_PATH_BYTES
        )
    };
    let no_module = |p: &[String]| match resolve_mod_path(p) {
        Some(Err(msg)) => msg,
        _ if !crate::driver::module_path_within_limit(p) => path_too_long(p),
        _ => format!("I can't find the module `{}` (looked for `{}.ker`).", p.join("::"), p.join("/")),
    };
    // v0.6: an embedded standard-library module (`std::json`) is imported
    // like any other module, below.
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
        let std_exports = &r.exports[r.std_module];
        // A `std` sub-module that can be imported is one `std` exports.
        let std_sub = |sub: &str| match std_exports.modules.get(sub) {
            Some(ModRef::StdSub(i)) => Some(*i as usize),
            _ => None,
        };
        match path.len() {
            1 => {
                // `use std` or `use std::{...}`
                for (name, span) in &u.items {
                    if !import_from(std_exports, Some(std_exports), name, *span, out) {
                        diags.push(Diagnostic::error("E_UNKNOWN_IMPORT", source, *span, format!("`std` has no public item named `{}`.", name)));
                    }
                }
                return;
            }
            2 => {
                let sub = path[1].as_str();
                if let Some(i) = std_sub(sub) {
                    if u.items.is_empty() {
                        out.push(Import { name: sub.to_string(), binding: Binding::Module(ModRef::StdSub(i as u32)), explicit: true, ext_pub: true, span: u.span });
                    } else {
                        let target = &r.std_subs[i].1;
                        for (name, span) in &u.items {
                            if !import_from(target, Some(target), name, *span, out) {
                                diags.push(Diagnostic::error("E_UNKNOWN_IMPORT", source, *span, format!("`std::{}` has no public item named `{}`.", sub, name)));
                            }
                        }
                    }
                    return;
                }
                if u.items.is_empty() {
                    if !import_from(std_exports, Some(std_exports), sub, u.span, out) {
                        let public = if r.scopes[r.std_module].named(sub).is_empty() { "" } else { "public " };
                        diags.push(Diagnostic::error("E_UNKNOWN_MODULE", source, u.span, format!("`std` has no {public}module or item named `{sub}`.")));
                    }
                    return;
                }
            }
            3 if u.items.is_empty() => {
                let sub = path[1].as_str();
                let item = path[2].as_str();
                if let Some(i) = std_sub(sub) {
                    let target = &r.std_subs[i].1;
                    if !import_from(target, Some(target), item, u.span, out) {
                        diags.push(Diagnostic::error("E_UNKNOWN_IMPORT", source, u.span, format!("`std::{}` has no public item named `{}`.", sub, item)));
                    }
                    return;
                }
            }
            _ => {}
        }
        diags.push(Diagnostic::error("E_UNKNOWN_MODULE", source, u.span, format!("I don't know the module `{}`.", path.join("::"))));
        return;
    }
    // What module `mr` exports to the importer and across packages, and its index.
    let scopes_of = |mr: ModRef, ext_pub: bool| -> (&ModScope, Option<&ModScope>, Option<usize>) {
        match mr {
            ModRef::Module(mi) => (r.visible_exports(importer, mi), ext_pub.then(|| &r.exports[mi]), Some(mi)),
            ModRef::StdSub(si) => (&r.std_subs[si as usize].1, ext_pub.then(|| &r.std_subs[si as usize].1), None),
        }
    };
    if !u.items.is_empty() {
        match resolve_mod_path(path) {
            Some(Ok((mr, ext_pub))) => {
                let (exports, external, mod_idx) = scopes_of(mr, ext_pub);
                for (name, span) in &u.items {
                    if !import_from(exports, external, name, *span, out) {
                        diags.push(Diagnostic::error("E_UNKNOWN_IMPORT", source, *span, no_item(mod_idx, &path.join("::"), name)));
                    }
                }
            }
            _ => diags.push(Diagnostic::error("E_UNKNOWN_MODULE", source, u.span, no_module(path))),
        }
        return;
    }
    if let Some(Ok((mr, ext_pub))) = resolve_mod_path(path) {
        out.push(Import { name: path.last().unwrap().clone(), binding: Binding::Module(mr), explicit: true, ext_pub, span: u.span });
        return;
    }
    if path.len() >= 2 {
        if let Some(Ok((mr, ext_pub))) = resolve_mod_path(&path[..path.len() - 1]) {
            let (exports, external, mod_idx) = scopes_of(mr, ext_pub);
            let name = path.last().unwrap();
            if import_from(exports, external, name, u.span, out) {
                return;
            }
            if is_pkg_private(mod_idx, name) || crate::driver::module_path_within_limit(path) {
                diags.push(Diagnostic::error("E_UNKNOWN_IMPORT", source, u.span, no_item(mod_idx, &path[..path.len() - 1].join("::"), name)));
            } else {
                diags.push(Diagnostic::error("E_UNKNOWN_MODULE", source, u.span, path_too_long(path)));
            }
            return;
        }
    }
    diags.push(Diagnostic::error("E_UNKNOWN_MODULE", source, u.span, no_module(path)));
}
