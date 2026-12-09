//! Declaration-level checks: feature gates, kind inference and clashes for
//! type variables, undeclared variables, alias and row-alias cycles, and
//! cyclic constants.

use std::collections::{HashMap, HashSet};

use crate::ast::*;
use crate::diag::Diagnostic;
use crate::ids::*;
use crate::span::{SourceId, Span};
use crate::types::Kind;

use super::model::*;

/// The diagnostic for syntax that parses (and formats) but that the checker
/// and evaluator do not support yet.
pub fn unsupported_feature(source: SourceId, span: Span, what: &str) -> Diagnostic {
    Diagnostic::error("E_UNSUPPORTED", source, span, format!("{} is recognized by the parser but not yet supported by the checker (it lands later in Ker v0.2a).", what))
}

/// The diagnostic for an attribute reserved for a later milestone.
/// `@fbip` / `@fbip(0)` (fully in place) are checked by the native back end
/// (v0.2b) and `@tco` by `crate::tco::check_program` (v0.3); a nonzero
/// allocation budget and `@kernel` are still reserved.
pub(super) fn reserved_attr(source: SourceId, a: &Attr) -> Option<Diagnostic> {
    let milestone = match a.kind {
        AttrKind::Fbip(None | Some(0)) => return None,
        AttrKind::Fbip(Some(_)) => "v0.2b",
        AttrKind::Tco | AttrKind::Kernel | AttrKind::Exact => return None,
    };
    Some(Diagnostic::error(
        "E_RESERVED_ATTRIBUTE",
        source,
        a.span,
        format!("The attribute `{}` is reserved: its checker is supported in milestone {} (it is not available in Ker v0.2a).", a.to_text(), milestone),
    ))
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

/// Kind of each declared parameter: the kind of its first use (a record
/// rest is a record row, an effect-row rest an effect row), else `Type`.
pub fn param_kinds_from(params: &[String], uses: &[(String, Kind, Span)]) -> Vec<Kind> {
    params.iter().map(|p| uses.iter().find(|(n, _, _)| n == p).map(|(_, k, _)| *k).unwrap_or(Kind::Type)).collect()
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
        TypeExpr::Infer(_) | TypeExpr::Nat(..) => {}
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
                        // `fail(msg: String) -> a`: a result variable bound
                        // by nothing is the pre-v0.2a spelling of an
                        // operation that never returns.
                        if let TypeExpr::Var(v, span) = &op.ret {
                            let mut param_uses = Vec::new();
                            op.params.iter().for_each(|(_, t)| type_var_uses(t, &mut param_uses));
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
