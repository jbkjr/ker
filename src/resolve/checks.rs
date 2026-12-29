//! Declaration-level checks: feature gates, kind inference and clashes for
//! type variables, undeclared variables, alias and row-alias cycles, cyclic
//! constants, and invariants that make values of their own type.

use std::collections::{HashMap, HashSet};

use crate::ast::*;
use crate::diag::Diagnostic;
use crate::ids::*;
use crate::span::{SourceId, Span};
use crate::types::Kind;

use super::callgraph::CallableId;
use super::model::*;

/// The diagnostic for syntax that parses (and formats) but that the checker
/// and evaluator do not support.
pub fn unsupported_feature(source: SourceId, span: Span, what: &str) -> Diagnostic {
    Diagnostic::error("E_UNSUPPORTED", source, span, format!("{} is not supported.", what)).with_hint("Remove it.")
}

/// The diagnostic for a reserved attribute: `@fbip` / `@fbip(0)` (fully in
/// place) are checked by the native back end, `@tco` by `crate::tco` and
/// `@kernel` / `@exact` by `crate::tensor_attrs`; a nonzero allocation
/// budget is reserved.
pub(super) fn reserved_attr(source: SourceId, a: &Attr) -> Option<Diagnostic> {
    match a.kind {
        AttrKind::Fbip(Some(n)) if n > 0 => Some(
            Diagnostic::error("E_RESERVED_ATTRIBUTE", source, a.span, format!("The attribute `{}` is reserved: an allocation budget other than 0 is not checked.", a.to_text()))
                .with_hint("Use `@fbip` (no fresh allocations), or remove the attribute."),
        ),
        _ => None,
    }
}

/// Report the declaration-level features of an item that are not yet
/// checked (attributes reserved for a later milestone, attributes on effect
/// operations).
pub(super) fn item_feature_gate(kind: &ItemKind, source: SourceId, diags: &mut Vec<Diagnostic>) {
    let mut reserved: Vec<Diagnostic> = Vec::new();
    let mut gate = |span: Span, what: &str| diags.push(unsupported_feature(source, span, what));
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

/// A declaration whose parameters have kinds: a type, an alias, an effect
/// or a row alias.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Decl {
    Type(TypeId),
    Alias(AliasId),
    Effect(EffectId),
    Row(RowAliasId),
}

/// Where a type variable occurs: at a position of a known kind (`a` in
/// `(a) -> a`, `e` in `! {IO | e}`), or passed on whole as argument `i` of
/// a declaration (`e` in `Task[e]`), where it has that parameter's kind.
#[derive(Clone, Copy)]
enum At {
    Kind(Kind),
    Arg(Decl, usize),
}

fn decl_param_kinds(r: &Resolved, d: Decl) -> &[Kind] {
    match d {
        Decl::Type(t) => &r.ty(t).param_kinds,
        Decl::Alias(a) => &r.aliases[a.index()].param_kinds,
        Decl::Effect(e) => &r.effect(e).param_kinds,
        Decl::Row(a) => &r.row_alias(a).param_kinds,
    }
}

/// Every type-variable occurrence in `te` read in module `m`.
fn var_sites(r: &Resolved, te: &TypeExpr, m: usize, out: &mut Vec<(String, At, Span)>) {
    match te {
        TypeExpr::Var(v, span) => out.push((v.clone(), At::Kind(Kind::Type), *span)),
        TypeExpr::Named { path, args, .. } => {
            let d = r.lookup_type(m, path).map(|t| match t {
                TypeRef::Type(t) => Decl::Type(t),
                TypeRef::Alias(a) => Decl::Alias(a),
            });
            arg_sites(r, d, args, m, out)
        }
        TypeExpr::Tuple(items, _) => items.iter().for_each(|a| var_sites(r, a, m, out)),
        TypeExpr::Fn { params, ret, row, .. } => {
            params.iter().for_each(|a| var_sites(r, a, m, out));
            var_sites(r, ret, m, out);
            if let Some(rw) = row {
                row_sites(r, rw, m, out);
            }
        }
        TypeExpr::Record { fields, rest, span } => {
            fields.iter().for_each(|(_, a)| var_sites(r, a, m, out));
            if let Some(v) = rest {
                out.push((v.clone(), At::Kind(Kind::RecordRow), *span));
            }
        }
        TypeExpr::Infer(_) | TypeExpr::Nat(..) => {}
    }
}

/// [`var_sites`] for an effect row.
fn row_sites(r: &Resolved, rw: &RowExpr, m: usize, out: &mut Vec<(String, At, Span)>) {
    for l in &rw.labels {
        let d = match (r.lookup_row_alias(m, &l.name), r.lookup_effect(m, &l.name)) {
            (Some(a), _) => Some(Decl::Row(a)),
            (None, Some(e)) => Some(Decl::Effect(e)),
            (None, None) => None,
        };
        arg_sites(r, d, &l.args, m, out);
        if let Some(i) = &l.instance {
            var_sites(r, i, m, out);
        }
    }
    if let Some(v) = &rw.rest {
        out.push((v.clone(), At::Kind(Kind::EffectRow), rw.span));
    }
}

fn arg_sites(r: &Resolved, d: Option<Decl>, args: &[TypeExpr], m: usize, out: &mut Vec<(String, At, Span)>) {
    for (i, a) in args.iter().enumerate() {
        match (d, a) {
            (Some(d), TypeExpr::Var(v, span)) => out.push((v.clone(), At::Arg(d, i), *span)),
            _ => var_sites(r, a, m, out),
        }
    }
}

/// The kind a site gives its variable once every parameter has its kind:
/// a variable passed to a row parameter is a row, any other a type.
fn settled(r: &Resolved, sites: Vec<(String, At, Span)>, out: &mut Vec<(String, Kind, Span)>) {
    out.extend(sites.into_iter().map(|(v, at, span)| {
        let k = match at {
            At::Kind(k) => k,
            At::Arg(d, i) => decl_param_kinds(r, d).get(i).copied().filter(|k| k.is_row()).unwrap_or(Kind::Type),
        };
        (v, k, span)
    }));
}

/// Every type-variable occurrence in `te` read in module `m`, with the kind
/// its position demands and the span to blame: `a` in `Tree[a]` is a type,
/// `e` in `! {IO | e}` or `{x: Int | r}` a row, and a variable passed to a
/// row parameter of a type, alias or effect (`Work[e]`, `! {Gen[e]}`) or
/// of a row alias a row.
pub fn kinded_var_uses(r: &Resolved, te: &TypeExpr, m: usize, out: &mut Vec<(String, Kind, Span)>) {
    let mut sites = Vec::new();
    var_sites(r, te, m, &mut sites);
    settled(r, sites, out);
}

/// [`kinded_var_uses`] for an effect row.
pub fn kinded_row_uses(r: &Resolved, rw: &RowExpr, m: usize, out: &mut Vec<(String, Kind, Span)>) {
    let mut sites = Vec::new();
    row_sites(r, rw, m, &mut sites);
    settled(r, sites, out);
}

/// Infer the kinds of the parameters of types, aliases, effects and row
/// aliases from their bodies, over all declarations at once. A parameter
/// takes the kind of a use at a position of known kind, or of a use passed
/// to a parameter whose kind is already known (`e` in `type W[e] =
/// W(Task[e])` is a row when `Task`'s parameter is). A use passed to a
/// parameter not known yet constrains nothing, so recursive and mutually
/// recursive declarations (`type L[e] = Cons(L[e], () -> Int ! e)`) find
/// their kinds whatever the order of their fields. A parameter left
/// unconstrained is a type. Each parameter is set at most once, so this
/// stops; a parameter used at two kinds is reported by
/// [`check_declared_type_vars`] with the kinds found here.
pub(super) fn infer_param_kinds(r: &mut Resolved) {
    let mut decls: Vec<(Decl, Vec<String>, Vec<(String, At, Span)>)> = Vec::new();
    for ti in r.types.iter().filter(|t| t.def.is_some()) {
        let mut sites = Vec::new();
        for c in &ti.ctors {
            r.ctors[c.index()].fields.iter().for_each(|f| var_sites(r, f, ti.module, &mut sites));
        }
        decls.push((Decl::Type(ti.id), ti.params.clone(), sites));
    }
    for al in &r.aliases {
        let mut sites = Vec::new();
        var_sites(r, &al.ty, al.module, &mut sites);
        decls.push((Decl::Alias(al.id), al.params.clone(), sites));
    }
    for ei in r.effects.iter().filter(|e| e.def.is_some()) {
        let mut sites = Vec::new();
        for o in &ei.ops {
            let sig = &r.ops[o.index()].sig;
            sig.params.iter().for_each(|(_, t)| var_sites(r, t, ei.module, &mut sites));
            var_sites(r, &sig.ret, ei.module, &mut sites);
            if let Some(rw) = &sig.row {
                row_sites(r, rw, ei.module, &mut sites);
            }
        }
        decls.push((Decl::Effect(ei.id), ei.params.clone(), sites));
    }
    for ra in &r.row_aliases {
        let mut sites = Vec::new();
        row_sites(r, &ra.row, ra.module, &mut sites);
        decls.push((Decl::Row(ra.id), ra.params.clone(), sites));
    }
    let mut known: HashMap<Decl, Vec<Option<Kind>>> = decls.iter().map(|(d, ps, _)| (*d, vec![None; ps.len()])).collect();
    loop {
        let mut changed = false;
        for (d, params, sites) in &decls {
            for (j, p) in params.iter().enumerate() {
                if known[d][j].is_some() {
                    continue;
                }
                let found = sites.iter().filter(|(v, _, _)| v == p).find_map(|(_, at, _)| match *at {
                    At::Kind(k) => Some(k),
                    At::Arg(e, i) => match known.get(&e) {
                        Some(ks) => ks.get(i).copied().flatten(),
                        None => Some(decl_param_kinds(r, e).get(i).copied().unwrap_or(Kind::Type)),
                    },
                });
                if found.is_some() {
                    known.get_mut(d).expect("declared")[j] = found;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    for (d, ks) in known {
        let ks: Vec<Kind> = ks.into_iter().map(|k| k.unwrap_or(Kind::Type)).collect();
        match d {
            Decl::Type(t) => r.types[t.index()].param_kinds = ks,
            Decl::Alias(a) => r.aliases[a.index()].param_kinds = ks,
            Decl::Effect(e) => r.effects[e.index()].param_kinds = ks,
            Decl::Row(a) => r.row_aliases[a.index()].param_kinds = ks,
        }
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
pub(super) fn check_declared_type_vars(r: &Resolved, diags: &mut Vec<Diagnostic>) {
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
    for (mi, m) in r.modules.iter().enumerate() {
        let source = m.source;
        for item in &m.ast.items {
            match &item.kind {
                ItemKind::Type(t) => {
                    let mut uses = Vec::new();
                    t.variants.iter().flat_map(|v| v.fields.types()).for_each(|f| kinded_var_uses(r, f, mi, &mut uses));
                    let what = format!("`type {}`", t.name);
                    let fix = format!("Declare it as a parameter: `type {}[{}] = ...`.", t.name, t.params.iter().map(|p| p.as_str()).chain(std::iter::once("{}")).collect::<Vec<_>>().join(", "));
                    undeclared(diags, source, &uses, &t.params, &what, &fix);
                    kind_clashes(&uses, source, diags);
                }
                ItemKind::Struct(st) => {
                    // A struct's fields, like a `type`'s constructor fields,
                    // may only use the declared parameters.
                    let mut uses = Vec::new();
                    st.fields.iter().for_each(|f| kinded_var_uses(r, &f.ty, mi, &mut uses));
                    let what = format!("`struct {}`", st.name);
                    let fix = format!("Declare it as a parameter: `struct {}[{}] {{ ... }}`.", st.name, st.params.iter().map(|p| p.as_str()).chain(std::iter::once("{}")).collect::<Vec<_>>().join(", "));
                    undeclared(diags, source, &uses, &st.params, &what, &fix);
                    kind_clashes(&uses, source, diags);
                }
                ItemKind::Alias(a) => {
                    let mut uses = Vec::new();
                    kinded_var_uses(r, &a.ty, mi, &mut uses);
                    let what = format!("`alias {}`", a.name);
                    let fix = format!("Declare it as a parameter: `alias {}[{}] = ...`.", a.name, a.params.iter().map(|p| p.as_str()).chain(std::iter::once("{}")).collect::<Vec<_>>().join(", "));
                    undeclared(diags, source, &uses, &a.params, &what, &fix);
                    kind_clashes(&uses, source, diags);
                }
                ItemKind::Impl(i) => {
                    let mut head = Vec::new();
                    kinded_var_uses(r, &i.ty, mi, &mut head);
                    let allowed: Vec<String> = head.iter().map(|(n, _, _)| n.clone()).collect();
                    let mut uses = head.clone();
                    let mut bound_uses = Vec::new();
                    for b in &i.bounds {
                        // `OneShot[e]` takes its variable at the trait's kind.
                        match (&b.ty, r.lookup_trait(mi, &b.trait_name).and_then(|t| r.trait_(t).param_kinds.first())) {
                            (TypeExpr::Var(v, span), Some(k)) if head.iter().any(|(n, hk, _)| n == v && hk == k) => bound_uses.push((v.clone(), *k, *span)),
                            _ => kinded_var_uses(r, &b.ty, mi, &mut bound_uses),
                        }
                        for (_, te, _) in &b.assoc_eqs {
                            kinded_var_uses(r, te, mi, &mut bound_uses);
                        }
                    }
                    undeclared(diags, source, &bound_uses, &allowed, "the impl head", "Bounds may only constrain variables of the impl head; `{}` does not appear in it.");
                    uses.extend(bound_uses);
                    let mut assoc_uses = Vec::new();
                    for (_, te, _) in &i.assoc_types {
                        kinded_var_uses(r, te, mi, &mut assoc_uses);
                    }
                    undeclared(diags, source, &assoc_uses, &allowed, "the impl head", "Associated types in an impl may only mention variables of the impl head; `{}` does not appear in it.");
                    uses.extend(assoc_uses);
                    kind_clashes(&uses, source, diags);
                }
                ItemKind::Row(ra) => {
                    let mut uses = Vec::new();
                    kinded_row_uses(r, &ra.row, mi, &mut uses);
                    let what = format!("`alias {}`", ra.name);
                    let fix = format!("Declare it as a parameter: `alias {}[{}] = ...`.", ra.name, ra.params.iter().map(|p| p.as_str()).chain(std::iter::once("{}")).collect::<Vec<_>>().join(", "));
                    undeclared(diags, source, &uses, &ra.params, &what, &fix);
                    kind_clashes(&uses, source, diags);
                }
                ItemKind::Effect(e) => {
                    // The effect's parameters are shared by its operations;
                    // any other variable belongs to one operation.
                    let mut shared_uses = Vec::new();
                    for op in &e.ops {
                        let mut uses = Vec::new();
                        op.params.iter().for_each(|(_, t)| kinded_var_uses(r, t, mi, &mut uses));
                        kinded_var_uses(r, &op.ret, mi, &mut uses);
                        if let Some(rw) = &op.row {
                            kinded_row_uses(r, rw, mi, &mut uses);
                        }
                        let (shared, own): (Vec<_>, Vec<_>) = uses.into_iter().partition(|(n, _, _)| e.params.contains(n));
                        shared_uses.extend(shared);
                        kind_clashes(&own, source, diags);
                        // `fail(msg: String) -> a`: a result variable bound
                        // by nothing is the pre-v0.2a spelling of an
                        // operation that never returns.
                        if let TypeExpr::Var(v, span) = &op.ret {
                            let mut param_uses = Vec::new();
                            op.params.iter().for_each(|(_, t)| kinded_var_uses(r, t, mi, &mut param_uses));
                            if !e.params.contains(v) && !param_uses.iter().any(|(n, _, _)| n == v) {
                                diags.push(
                                    Diagnostic::error(
                                        "E_OP_RESULT_VAR",
                                        source,
                                        *span,
                                        format!("The result type `{}` of `{}` is a type variable that nothing binds, so no handler could ever produce one.", v, op.name),
                                    )
                                    .with_hint(format!("An operation that never returns (it aborts to its handler) is written `-> Never`: `{}(...) -> Never`.", op.name)),
                                );
                            }
                        }
                    }
                    kind_clashes(&shared_uses, source, diags);
                }
                ItemKind::Trait(t) => {
                    for meth in &t.methods {
                        let mut uses = vec![(t.param.clone(), Kind::Type, t.name_span)];
                        meth.params.iter().for_each(|(_, ty)| kinded_var_uses(r, ty, mi, &mut uses));
                        kinded_var_uses(r, &meth.ret, mi, &mut uses);
                        if let Some(rw) = &meth.row {
                            kinded_row_uses(r, rw, mi, &mut uses);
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
pub(super) fn check_alias_cycles(r: &Resolved, diags: &mut Vec<Diagnostic>) -> HashSet<AliasId> {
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
            TypeExpr::Var(..) | TypeExpr::Infer(_) | TypeExpr::Nat(..) => {}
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
pub(super) fn check_row_aliases(r: &Resolved, diags: &mut Vec<Diagnostic>) -> HashSet<RowAliasId> {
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
    let succ = |d: DefId| -> Vec<DefId> { g.calls(d).to_vec() };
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

/// A type whose `invariant` (or `spec invariant`) leads to making a value of
/// that type. Making a value checks its type's invariant, so checking the
/// invariant would make another value and check that one, forever.
pub fn check_invariants_of_own_type(r: &Resolved) -> Vec<Diagnostic> {
    let g = &r.callables;
    let mut out = Vec::new();
    for t in &r.types {
        let Some(d) = t.def.filter(|d| g.is_recursive(CallableId::Def(*d))) else { continue };
        let me = CallableId::Def(d);
        let leads_back = |from: CallableId| {
            let (mut seen, mut work) = (HashSet::from([from]), vec![from]);
            while let Some(x) = work.pop() {
                if x == me {
                    return true;
                }
                work.extend(g.calls(x).iter().map(|(y, _)| *y).filter(|y| seen.insert(*y)));
            }
            false
        };
        // The first thing the invariant's own code does that leads back.
        let Some(&(x, span)) = g.calls(me).iter().find(|(x, _)| leads_back(*x)) else { continue };
        let makes = if g.calls(x).iter().any(|(y, _)| *y == me) { "makes" } else { "leads to making" };
        let name = r.callable_name(x);
        let how = match x {
            _ if x == me => "makes".to_string(),
            CallableId::Def(d) if r.def(d).kind == DefKind::Type => format!("makes a value of `{name}`, whose invariant {makes}"),
            CallableId::Def(d) if r.def(d).kind == DefKind::Let => format!("reads `{name}`, which {makes}"),
            _ => format!("calls `{name}`, which {makes}"),
        };
        let msg = format!("The invariant of `{0}` {how} a value of `{0}`. Making a value checks its type's invariant, so checking it could make another `{0}` and check that one, forever.", t.name);
        out.push(Diagnostic::error("E_IMPURE_CONTRACT", r.def(d).source, span, msg).with_hint("Compute what the invariant needs from the fields, without making a value of the type."));
    }
    out
}
