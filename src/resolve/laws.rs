//! Executable laws (L1): each law is checked once, where it is written.
//!
//! * Every law becomes hidden generic functions in the module that declares
//!   it ([`trait_law_fns`], [`effect_law_fns`]): `$law:trait Monoid.assoc` for a
//!   trait law (`$w: Option[a]` first, so a call can name the instance, and
//!   the law's trait as its bound), and `$law:effect State.put_put$lhs` / `$rhs`
//!   (or one `Bool` side) plus `$requires` for an effect law. Names, private
//!   helpers, handler clauses and spans therefore mean what they mean where
//!   the law is written, and inference checks each body once, inferring any
//!   other bounds it needs. A dependency's laws are its own tests: their
//!   functions exist only when this program implements the trait or binds
//!   the effect.
//! * Each concrete `impl` and each `test laws E[T] for h` binding gets one
//!   small property in its own module per law that calls those functions at
//!   the concrete type; an effect law's property runs both sides under the
//!   handler through `E::record` and returns what `ker test` compares.

use std::collections::HashSet;

use crate::ast::*;
use crate::diag::Diagnostic;
use crate::fmt::type_to_string;
use crate::ids::{EffectId, TraitId};
use crate::span::Span;

use super::model::*;
use super::sugar::{home_path, home_qual, qualify_type, std_call, recordable, subst, Sugar, B};

/// Prefix of a law's hidden functions (`$law:trait Monoid.assoc`).
pub const LAW_PREFIX: &str = "$law:";

/// Is `name` one of a law's hidden functions (not a harness intrinsic)?
pub fn is_law_fn(name: &str) -> bool {
    name.strip_prefix(LAW_PREFIX).is_some_and(|rest| !rest.starts_with(':'))
}

/// `kind` is the owner's keyword: a trait and an effect may share a name,
/// and each has its own laws.
fn law_fn_name(kind: &str, owner: &str, law: &str, part: &str) -> String {
    format!("{LAW_PREFIX}{kind} {owner}.{law}{part}")
}

/// The trait or effect `name` of module `from` as a property's name and
/// `ker audit` show it in module `m`. A declaration that `m` had to reach into
/// another module for carries that module (`dep::M`), so two of one name keep
/// their laws apart. One of `m`'s own, or of the prelude, which every module
/// has in scope, is just its name.
fn owner_name(r: &Resolved, m: usize, from: usize, name: &str) -> String {
    let reached: &[String] = if from == m || from == r.std_module { &[] } else { &r.modules[from].path };
    reached.iter().map(String::as_str).chain([name]).collect::<Vec<_>>().join("::")
}

/// The witness parameter that names a trait law's instance.
const WITNESS: &str = "$w";

fn std_path(name: &str, span: Span) -> Path {
    Path { qual: home_qual(&[super::STD_MODULE.to_string()]), name: name.into(), span }
}

/// The law `Owner::law` a hidden law function belongs to.
pub fn law_of(name: &str) -> Option<String> {
    let rest = name.strip_prefix(LAW_PREFIX).filter(|_| is_law_fn(name))?;
    let rest = rest.split_once(' ').map_or(rest, |(_, owner)| owner);
    let rest = rest.split('$').next().unwrap_or(rest);
    Some(rest.replacen('.', "::", 1))
}

/// A trait law's hidden function and an effect law's sides: private, with
/// the result type and other bounds inferred. A law is hermetic: its only
/// effects are those in `row` (an effect law's own effect on its sides).
fn law_fn(b: &mut B, name: String, params: Vec<Param>, bounds: Vec<Bound>, row: Vec<RowLabel>, body: Block) -> Item {
    let span = b.sp;
    let f = FnDecl {
        vis: Visibility::Private,
        attrs: Vec::new(),
        is_total: false,
        total_kw: None,
        expr_body: false,
        id: b.id(),
        name,
        name_span: span,
        params,
        params_end: 0,
        ret: None,
        row: Some(RowExpr { labels: row, rest: None, span }),
        bounds,
        contracts: Vec::new(),
        body,
        span,
        ext: None,
    };
    Item { kind: ItemKind::Fn(f), span }
}

/// The body of a law with its (already fresh) guard:
/// `if not (guard) { $law::reject() } else { body }`. The rejection is an
/// explicit intrinsic the evaluator turns into the trap the property runner
/// counts as a discarded sample.
fn guarded(b: &mut B, requires: Option<Expr>, body: Expr) -> Expr {
    match requires {
        None => body,
        Some(r) => {
            let not = b.e(ExprKind::Unary(UnOp::Not, Box::new(r)));
            let t = b.callv(LAW_REJECT, Vec::new());
            let then = b.block(Vec::new(), t);
            let els = b.bexpr(Block { stmts: Vec::new(), tail: Some(Box::new(body)), span: b.sp });
            b.e(ExprKind::If(Box::new(not), then, Some(Box::new(els))))
        }
    }
}

/// Inside a trait, an associated type's bare name (`Item`) means the
/// instance's (`a::Item`): written out in each type annotation of a law.
struct AssocTypes<'a>(&'a [(String, TypeExpr)]);

impl AssocTypes<'_> {
    fn ty(&self, t: &mut Option<TypeExpr>) {
        if let Some(x) = t {
            *x = subst(x, self.0);
        }
    }
}

impl VisitMut for AssocTypes<'_> {
    fn visit_stmt(&mut self, s: &mut Stmt) {
        match s {
            Stmt::Let { ty, .. } | Stmt::Var { ty, .. } => self.ty(ty),
            Stmt::Fn(f) => {
                f.params.iter_mut().for_each(|p| self.ty(&mut p.ty));
                self.ty(&mut f.ret);
                for bd in &mut f.bounds {
                    bd.ty = subst(&bd.ty, self.0);
                }
            }
            _ => {}
        }
        walk_stmt_mut(self, s);
    }

    fn visit_expr(&mut self, e: &mut Expr) {
        match &mut e.kind {
            ExprKind::Ascribe(_, t) => *t = subst(t, self.0),
            ExprKind::Lambda(ps, _) => ps.iter_mut().for_each(|p| self.ty(&mut p.ty)),
            _ => {}
        }
        walk_expr_mut(self, e);
    }
}

/// `fn $law:trait T.name($w: Option[a], params...) where T[a] { [guard] body }`
/// for each law of trait `t` (an equivalence law compares its two blocks
/// with `==`).
pub(super) fn trait_law_fns(next: &mut u32, t: &TraitDecl) -> Vec<Item> {
    let a = TypeExpr::Var(t.param.clone(), t.name_span);
    let assoc: Vec<(String, TypeExpr)> = t
        .assoc_types
        .iter()
        .map(|(n, sp)| (n.clone(), TypeExpr::Named { path: Path { qual: vec![t.param.clone()], name: n.clone(), span: *sp }, args: Vec::new(), span: *sp }))
        .collect();
    let mut out = Vec::new();
    for law in &t.laws {
        let mut b = B { next: &mut *next, sp: law.span };
        let mut params = vec![b.param(WITNESS, TypeExpr::Named { path: std_path("Option", law.span), args: vec![a.clone()], span: law.span })];
        for p in &law.params {
            let mut p = b.fresh_param(p.clone());
            p.ty = p.ty.map(|t| subst(&t, &assoc));
            params.push(p);
        }
        let mut lhs = b.fresh_block(law.body.clone());
        let mut rhs = law.rhs.as_ref().map(|r| b.fresh_block(r.clone()));
        let mut requires = law.requires.as_ref().map(|r| b.fresh_expr(r.clone()));
        if !assoc.is_empty() {
            let mut v = AssocTypes(&assoc);
            walk_block_mut(&mut v, &mut lhs);
            if let Some(r) = &mut rhs {
                walk_block_mut(&mut v, r);
            }
            if let Some(r) = &mut requires {
                v.visit_expr(r);
            }
        }
        let core = match rhs {
            Some(rhs) => {
                let l = b.bexpr(lhs);
                let r = b.bexpr(rhs);
                b.e(ExprKind::Binary(BinOp::Eq, Box::new(l), Box::new(r)))
            }
            None => b.bexpr(lhs),
        };
        let body = guarded(&mut b, requires, core);
        let body = b.block(Vec::new(), body);
        let bound = Bound { trait_name: Path::simple(t.name.clone(), t.name_span), ty: a.clone(), assoc_eqs: Vec::new(), span: law.span };
        out.push(law_fn(&mut b, law_fn_name("trait", &t.name, &law.name, ""), params, vec![bound], Vec::new(), body));
    }
    out
}

/// Each law of effect `e` as functions of its parameters: `$requires` (the
/// guard), then `$lhs` and `$rhs` for an equivalence or the one `Bool` side.
pub(super) fn effect_law_fns(next: &mut u32, e: &EffectDecl) -> Vec<Item> {
    let mut out = Vec::new();
    for law in &e.laws {
        let mut b = B { next: &mut *next, sp: law.span };
        let own = RowLabel { name: Path::simple(e.name.clone(), law.span), args: e.params.iter().map(|p| TypeExpr::Var(p.clone(), law.span)).collect(), instance: None, span: law.span };
        let mut side = |b: &mut B, part: &str, body: Block| {
            let params = law.params.iter().map(|p| b.fresh_param(p.clone())).collect();
            let body = b.fresh_block(body);
            let row = if part == "$requires" { Vec::new() } else { vec![own.clone()] };
            out.push(law_fn(b, law_fn_name("effect", &e.name, &law.name, part), params, Vec::new(), row, body));
        };
        if let Some(g) = &law.requires {
            let g = Block { stmts: Vec::new(), tail: Some(Box::new(g.clone())), span: g.span };
            side(&mut b, "$requires", g);
        }
        match &law.rhs {
            Some(rhs) => {
                side(&mut b, "$lhs", law.body.clone());
                side(&mut b, "$rhs", rhs.clone());
            }
            None => side(&mut b, "", law.body.clone()),
        }
    }
    out
}

/// A law parameter's type, written where the law is, at one instance:
/// the law's type parameters and associated types become `inst`'s types
/// (written in the property's module), and every other name keeps the
/// meaning it has where the law is written (`home`, when that is another
/// module).
fn instance_ty(t: &TypeExpr, home: Option<&[String]>, inst: &[(String, TypeExpr)]) -> TypeExpr {
    let span = t.span();
    let marks: Vec<(String, TypeExpr)> = inst.iter().map(|(n, _)| (n.clone(), TypeExpr::Var(format!("${n}"), span))).collect();
    let marked = subst(t, &marks);
    let marked = match home {
        Some(q) => qualify_type(&marked, q),
        None => marked,
    };
    let concrete: Vec<(String, TypeExpr)> = inst.iter().map(|(n, c)| (format!("${n}"), c.clone())).collect();
    subst(&marked, &concrete)
}

/// The property's parameters: the law's, at the instance.
fn instance_params(b: &mut B, law: &LawDecl, home: Option<&[String]>, inst: &[(String, TypeExpr)]) -> Vec<Param> {
    law.params.iter().map(|p| Param { id: b.id(), name: p.name.clone(), ty: p.ty.as_ref().map(|t| instance_ty(t, home, inst)), span: b.sp, pat: None, default: None, out: false }).collect()
}

/// A call of one of a law's hidden functions from the property's module.
fn law_call(b: &mut B, home: Option<&[String]>, name: String, mut args: Vec<Expr>, params: &[Param]) -> Expr {
    let f = b.e(ExprKind::Var(Path { qual: home.map(<[String]>::to_vec).unwrap_or_default(), name, span: b.sp }));
    args.extend(params.iter().map(|p| b.var(&p.name)));
    b.call(f, args)
}

/// Generate the law functions and the law properties of every concrete
/// `impl` and every `test laws` binding, and record every law's status for
/// `ker audit`.
pub(super) fn attach_laws(r: &mut Resolved, s: &mut Sugar, diags: &mut Vec<Diagnostic>) {
    // Declarations whose laws get functions: (module, item index).
    let mut decls: Vec<(usize, usize)> = Vec::new();
    for (m, lm) in r.modules.iter().enumerate().filter(|(_, lm)| !lm.origin.is_dep) {
        for (idx, it) in lm.ast.items.iter().enumerate() {
            if matches!(&it.kind, ItemKind::Trait(t) if !t.laws.is_empty()) || matches!(&it.kind, ItemKind::Effect(e) if !e.laws.is_empty()) {
                decls.push((m, idx));
            }
        }
    }
    let mut props: Vec<(usize, Item)> = Vec::new();
    // The laws of one instance are checked once in a module: a second
    // `test laws` line says nothing new, and a second impl is an error of
    // its own.
    let mut impls: HashSet<(usize, TraitId, String)> = HashSet::new();
    let mut bindings: HashSet<(usize, EffectId, String)> = HashSet::new();
    for imp in &r.impls {
        let m = r.def(imp.def).module;
        let ItemKind::Impl(i) = &r.item(imp.def).kind else { continue };
        let Some(tid) = imp.trait_id else { continue };
        let ti = r.trait_(tid);
        if !impls.insert((m, tid, type_to_string(&i.ty))) {
            continue;
        }
        let t = ti.def.and_then(|d| {
            if !r.modules[m].origin.is_dep {
                decls.push((ti.module, r.def(d).item));
            }
            match &r.item(d).kind {
                ItemKind::Trait(t) => Some(t),
                _ => None,
            }
        });
        let span = r.item(imp.def).span;
        impl_laws(r, s, m, i, t, ti.module, span, &mut props, diags);
    }
    let mut tested: HashSet<EffectId> = HashSet::new();
    for (m, bd) in std::mem::take(&mut s.bindings) {
        let instance = format!("{} for {}{}", type_args_text(&bd.args), bd.handler.to_text(), bd.observe.suffix());
        if r.lookup_effect(m, &bd.effect).is_some_and(|e| !bindings.insert((m, e, instance))) {
            continue;
        }
        if let Some(eid) = binding_laws(r, s, m, &bd, &mut props, diags) {
            tested.insert(eid);
            if let (Some(d), false) = (r.effect(eid).def, r.modules[m].origin.is_dep) {
                decls.push((r.effect(eid).module, r.def(d).item));
            }
        }
    }
    // An effect law no `test laws` binding checks is reported as unchecked.
    for ei in &r.effects {
        let Some(ItemKind::Effect(e)) = ei.def.map(|d| &r.item(d).kind) else { continue };
        if tested.contains(&ei.id) {
            continue;
        }
        for law in &e.laws {
            let source = r.modules[ei.module].source;
            s.laws.push(LawRecord { kind: "effect", owner: e.name.clone(), instance: String::new(), law: law.name.clone(), status: LawStatus::Unchecked, module: ei.module, source, span: law.span, test_name: None, observe: String::new() });
        }
    }
    let mut seen = HashSet::new();
    let mut fns: Vec<(usize, Item)> = Vec::new();
    for (m, idx) in decls {
        if !seen.insert((m, idx)) {
            continue;
        }
        let made = match &r.modules[m].ast.items[idx].kind {
            ItemKind::Trait(t) => trait_law_fns(&mut s.next, t),
            ItemKind::Effect(e) if !e.is_cap => effect_law_fns(&mut s.next, e),
            _ => Vec::new(),
        };
        fns.extend(made.into_iter().map(|f| (m, f)));
    }
    for (m, item) in fns.into_iter().chain(props) {
        super::build::add_items(r, m, vec![item], diags);
    }
}

/// One property per law of trait `t` (declared in module `from`) for the
/// concrete `impl` `i` in module `m`:
/// `prop "law T[Int]::name" (x: Int, ...) { $law:trait T.name(None: Option[Int], x, ...) }`.
#[allow(clippy::too_many_arguments)]
fn impl_laws(r: &Resolved, s: &mut Sugar, m: usize, i: &ImplDecl, t: Option<&TraitDecl>, from: usize, span: Span, props: &mut Vec<(usize, Item)>, diags: &mut Vec<Diagnostic>) {
    let source = r.modules[m].source;
    let instance = type_to_string(&i.ty);
    let owner = owner_name(r, m, from, &i.trait_name.name);
    let home = (from != m).then(|| home_qual(&r.modules[from].path));
    let home = home.as_deref();
    let laws: &[LawDecl] = t.map(|t| t.laws.as_slice()).unwrap_or(&[]);
    for u in &i.unlawful {
        if let Some((n, sp)) = &u.law {
            if !laws.iter().any(|l| &l.name == n) {
                let hint = if laws.is_empty() { format!("`{}` declares no laws", owner) } else { format!("its laws are {}", laws.iter().map(|l| format!("`{}`", l.name)).collect::<Vec<_>>().join(", ")) };
                diags.push(Diagnostic::error("E_UNKNOWN_LAW", source, *sp, format!("`@unlawful` names the law `{}`, but {}.", n, hint)));
            }
        }
    }
    let record = |law: &str, status: LawStatus, test_name: Option<String>| LawRecord { kind: "trait", owner: owner.clone(), instance: instance.clone(), law: law.to_string(), status, module: m, source, span, test_name, observe: String::new() };
    let (Some(t), false) = (t, laws.is_empty()) else {
        if let Some(u) = i.unlawful.iter().find(|u| u.law.is_none()) {
            s.laws.push(record("*", LawStatus::Unlawful(u.reason.clone()), None));
        }
        return;
    };
    let generic = super::sugar::has_type_vars(&i.ty);
    // The instance as this impl writes it: the trait parameter and the
    // associated types.
    let mut inst = vec![(t.param.clone(), i.ty.clone())];
    for (an, _) in &t.assoc_types {
        if let Some((_, te, _)) = i.assoc_types.iter().find(|(n, _, _)| n == an) {
            inst.push((an.clone(), te.clone()));
        }
    }
    for law in laws {
        if let Some(u) = i.unlawful.iter().find(|u| u.law.as_ref().is_none_or(|(n, _)| n == &law.name)) {
            s.laws.push(record(&law.name, LawStatus::Unlawful(u.reason.clone()), None));
            continue;
        }
        if generic {
            // Generated inputs need a concrete type; a generic impl's laws are
            // checked through its concrete instances' own impls, if any.
            s.laws.push(record(&law.name, LawStatus::Unchecked, None));
            continue;
        }
        let name = format!("law {}[{}]::{}", owner, instance, law.name);
        s.laws.push(record(&law.name, LawStatus::Tested, Some(name.clone())));
        if r.modules[m].origin.is_dep {
            // A dependency's impls are checked by its own `ker test`.
            continue;
        }
        let mut b = B { next: &mut s.next, sp: span };
        let params = instance_params(&mut b, law, home, &inst);
        let none = b.e(ExprKind::Ctor(std_path("None", span)));
        let witness_ty = TypeExpr::Named { path: std_path("Option", span), args: vec![i.ty.clone()], span };
        let witness = b.e(ExprKind::Ascribe(Box::new(none), witness_ty));
        let call = law_call(&mut b, home, law_fn_name("trait", &t.name, &law.name, ""), vec![witness], &params);
        let body = b.block(Vec::new(), call);
        let meta = LawMeta { owner: owner.clone(), instance: instance.clone(), law: law.name.clone(), is_effect: false, equivalence: law.rhs.is_some() };
        props.push((m, Item { kind: ItemKind::Prop(PropDecl { name, params, body, law: Some(meta) }), span }));
    }
}

/// The properties of one `test laws E[T] for h` binding in module `m`.
/// Returns the effect when the binding is valid.
fn binding_laws(r: &Resolved, s: &mut Sugar, m: usize, bd: &LawBinding, props: &mut Vec<(usize, Item)>, diags: &mut Vec<Diagnostic>) -> Option<EffectId> {
    let source = r.modules[m].source;
    let err = |diags: &mut Vec<Diagnostic>, msg: String| diags.push(Diagnostic::error("E_LAW_BINDING", source, bd.span, msg));
    let decl = r.lookup_effect(m, &bd.effect).and_then(|eid| {
        let ei = r.effect(eid);
        match ei.def.map(|d| &r.item(d).kind) {
            Some(ItemKind::Effect(e)) => Some((eid, ei.module, e)),
            _ => None,
        }
    });
    let Some((eid, em, e)) = decl else {
        err(diags, format!("`test laws` names `{}`, which is not an effect declared in this program.", bd.effect.to_text()));
        return None;
    };
    if e.laws.is_empty() {
        err(diags, format!("The effect `{}` declares no laws to check (add `law name(params) {{ ... }}` items to it).", e.name));
        return None;
    }
    if bd.args.len() != e.params.len() {
        err(diags, format!("The effect `{}` takes {} type argument(s), but `test laws` gives {}.", e.name, e.params.len(), bd.args.len()));
        return None;
    }
    // Inputs are generated at the binding's types, so they must be
    // concrete; at a type variable the law would pass vacuously.
    if let Some(a) = bd.args.iter().find(|a| super::sugar::has_type_vars(a)) {
        err(
            diags,
            format!("`test laws {}{}` needs concrete type arguments, but `{}` is a type variable: name the type to check the handler at (for example `test laws {}[Int] for {}`).", e.name, type_args_text(&bd.args), type_to_string(a), e.name, bd.handler.to_text()),
        );
        return None;
    }
    if let Some(Unrecordable::SameName(a, b, ctor)) = r.unrecordable_op(eid) {
        let (a, b) = (&r.op(a).name, &r.op(b).name);
        err(diags, format!("The laws of `{}` cannot be checked: law checking records each operation, and a transcript shows both `{a}` and `{b}` as `{ctor}`. Rename one of them.", e.name));
        return None;
    }
    if !recordable(r, eid, e) {
        err(
            diags,
            format!("The laws of `{}` cannot be checked yet: law checking records each operation, so every operation must be call-like or `ctl` (no `-> Never` or `multi` operations, no `cap effect`) and mention only the effect's own type parameters.", e.name),
        );
        return None;
    }
    let hf = if bd.handler.qual.is_empty() {
        r.modules[m].ast.items.iter().find_map(|it| match &it.kind {
            ItemKind::Fn(f) if f.name == bd.handler.name => Some(f),
            _ => None,
        })
    } else {
        None
    };
    let Some(hf) = hf else {
        err(diags, format!("`test laws` needs a handler function `{}` declared in this module (taking any setup arguments, then the computation `body: () -> a ! {{{} | e}}` last).", bd.handler.to_text(), e.name));
        return None;
    };
    let Some((_, lead)) = hf.params.split_last() else {
        err(diags, format!("The handler `{}` must take the handled computation as its last parameter (`body: () -> a ! {{{} | e}}`).", hf.name, e.name));
        return None;
    };
    if let Some(p) = lead.iter().find(|p| p.ty.is_none() || p.pat.is_some()) {
        err(diags, format!("The handler's setup parameter `{}` needs a plain name and a type, so `ker test` can generate it.", p.name));
        return None;
    }
    let home = (em != m).then(|| home_qual(&r.modules[em].path));
    let home = home.as_deref();
    let owner = owner_name(r, m, em, &e.name);
    let applied = format!("{}{}", owner, type_args_text(&bd.args));
    let instance = format!("{} for {}", applied, hf.name);
    let suffix = bd.observe.suffix();
    let inst: Vec<(String, TypeExpr)> = e.params.iter().cloned().zip(bd.args.iter().cloned()).collect();
    let record = Path { qual: home.map(<[String]>::to_vec).unwrap_or_default(), name: format!("{}::record", e.name), span: bd.span };
    // What besides each side's result is compared: by default the final
    // handler state (the runner compares it with the state type's own `Eq`
    // when there is one); `without state` compares results only, `by obs`
    // adds `obs()`.
    let m_home = home_qual(&r.modules[m].path);
    let handler_path = Path { qual: m_home.clone(), name: hf.name.clone(), span: bd.span };
    let side_obs = |side: char| match &bd.observe {
        LawObserve::State => SideObs::Snapshot(format!("$s{}", side)),
        LawObserve::WithoutState => SideObs::Nothing,
        LawObserve::By(p) => SideObs::By(format!("$q{}", side), Path { qual: home_path(&m_home, &p.qual), name: p.name.clone(), span: p.span }),
    };
    for law in &e.laws {
        let name = format!("law {}::{} for {}{}", applied, law.name, hf.name, suffix);
        s.laws.push(LawRecord { kind: "effect", owner: owner.clone(), instance: instance.clone(), law: law.name.clone(), status: LawStatus::Tested, module: m, source, span: bd.span, test_name: Some(name.clone()), observe: suffix.trim().to_string() });
        if r.modules[m].origin.is_dep {
            // A dependency's bindings are checked by its own `ker test`.
            continue;
        }
        let mut b = B { next: &mut s.next, sp: bd.span };
        // Setup arguments keep the handler's parameter names (so a
        // counterexample reads `init = 1, v = 0`); one a law parameter
        // already uses becomes `$handler_<name>`, which no user name equals.
        let hnames: Vec<String> = lead.iter().map(|p| if law.params.iter().any(|q| q.name == p.name) { format!("$handler_{}", p.name) } else { p.name.clone() }).collect();
        let mut params: Vec<Param> = lead.iter().zip(&hnames).map(|(p, n)| b.param(n, p.ty.clone().unwrap())).collect();
        let law_params = instance_params(&mut b, law, home, &inst);
        let side = |b: &mut B, part: &str| {
            let call = law_call(b, home, law_fn_name("effect", &e.name, &law.name, part), Vec::new(), &law_params);
            b.block(Vec::new(), call)
        };
        let mut stmts = Vec::new();
        if law.requires.is_some() {
            // The guard is decided before either side runs, outside every
            // handler: `let _ = if not $requires(..) { $law::reject() } else { true }`.
            let g = law_call(&mut b, home, law_fn_name("effect", &e.name, &law.name, "$requires"), Vec::new(), &law_params);
            stmts.push(reject_unless(&mut b, g));
        }
        let tail = match &law.rhs {
            Some(_) => {
                let (obs_l, obs_r) = (side_obs('l'), side_obs('r'));
                let mut sides = Vec::new();
                for (tag, part, obs) in [('l', "$lhs", &obs_l), ('r', "$rhs", &obs_r)] {
                    let (t, d, en, o) = (format!("$t{tag}"), format!("$d{tag}"), format!("$e{tag}"), format!("$o{tag}"));
                    let empty = b.e(ExprKind::Array(Vec::new()));
                    stmts.push(b.var_stmt(&t, empty));
                    for flag in [&d, &en] {
                        let f = b.e(ExprKind::Bool(false));
                        stmts.push(b.var_stmt(flag, f));
                    }
                    if let Some(v) = obs.var() {
                        let empty = b.e(ExprKind::Array(Vec::new()));
                        stmts.push(b.var_stmt(v, empty));
                    }
                    let body = side(&mut b, part);
                    let run = observe(&mut b, &record, &handler_path, &hnames, body, &t, None, &d, &en, obs);
                    let op = b.pvar(&o);
                    stmts.push(b.let_(op, run));
                    // Each side's observation: the handler's result with the
                    // outer trace, whether the handler entered the law body
                    // and ran it to completion, and the final handler state
                    // (or `obs()`).
                    let mut parts = vec![b.var(&o), b.var(&en), b.var(&d)];
                    parts.extend(obs.var().map(|v| b.var(v)));
                    sides.push(b.tuple(parts));
                }
                // A sample on which the handler never entered the law body
                // says nothing about it: it is rejected, not passed.
                let el = b.var("$el");
                let er = b.var("$er");
                let either = b.e(ExprKind::Binary(BinOp::Or, Box::new(el), Box::new(er)));
                stmts.push(reject_unless(&mut b, either));
                let (tl, tr) = (b.var("$tl"), b.var("$tr"));
                let r_obs = sides.pop().unwrap();
                let l_obs = sides.pop().unwrap();
                b.tuple(vec![l_obs, r_obs, tl, tr])
            }
            None => {
                // The verdict starts `false` and only the law body itself,
                // run to completion under the handler, can make it `true`.
                for v in ["$ok", "$dl", "$el"] {
                    let f = b.e(ExprKind::Bool(false));
                    stmts.push(b.var_stmt(v, f));
                }
                let empty = b.e(ExprKind::Array(Vec::new()));
                stmts.push(b.var_stmt("$tl", empty));
                let body = side(&mut b, "");
                let run = observe(&mut b, &record, &handler_path, &hnames, body, "$tl", Some("$ok"), "$dl", "$el", &SideObs::Nothing);
                let olp = b.pvar("$ol");
                stmts.push(b.let_(olp, run));
                let el = b.var("$el");
                stmts.push(reject_unless(&mut b, el));
                let ok = b.var("$ok");
                let done = b.var("$dl");
                let verdict = b.e(ExprKind::Binary(BinOp::And, Box::new(done), Box::new(ok)));
                let ol = b.var("$ol");
                let lhs = b.tuple(vec![verdict, ol]);
                let t = b.e(ExprKind::Bool(true));
                let ol = b.var("$ol");
                let rhs = b.tuple(vec![t, ol]);
                let (t1, t2) = (b.var("$tl"), b.var("$tl"));
                b.tuple(vec![lhs, rhs, t1, t2])
            }
        };
        params.extend(law_params);
        let body = b.block(stmts, tail);
        let meta = LawMeta { owner: owner.clone(), instance: instance.clone(), law: law.name.clone(), is_effect: true, equivalence: law.rhs.is_some() };
        props.push((m, Item { kind: ItemKind::Prop(PropDecl { name, params, body, law: Some(meta) }), span: bd.span }));
    }
    Some(eid)
}

/// `let _ = if not (cond) { $law::reject() } else { true }`.
fn reject_unless(b: &mut B, cond: Expr) -> Stmt {
    let t = b.e(ExprKind::Bool(true));
    let checked = guarded(b, Some(cond), t);
    let pw = b.pwild();
    b.let_(pw, checked)
}

/// `run(handler_args..., fn() { $entered = true; let ($r, $t) = E::record(fn() { side }); $trace = $t; $r })`
/// with the transcript stored into the `var` named `trace_var` (and, for a
/// `Bool` law, the law's verdict into `ok_var`). `entered_var` becomes
/// `true` once the handler runs the body at all, `done_var` only once the
/// side has run to completion, so a handler that drops the continuation is
/// observed as never having finished the side.
///
/// With a [`SideObs::Snapshot`], the side's final handler state is read
/// straight from the evaluator, never by performing operations after it.
/// `$law::begin()` marks the stack before the handler is installed; right
/// after the side completes (still inside the handler, outside its
/// transcript), `$law::snapshot()` stores the state of every stateful
/// handler installed since (handler `state` and captured `var` cells). A
/// side that never completes keeps the initial (empty) snapshot.
#[allow(clippy::too_many_arguments)]
fn observe(b: &mut B, record: &Path, handler: &Path, hargs: &[String], side: Block, trace_var: &str, ok_var: Option<&str>, done_var: &str, entered_var: &str, extra: &SideObs) -> Expr {
    let mut stmts = Vec::new();
    let t = b.e(ExprKind::Bool(true));
    stmts.push(b.assign(entered_var, None, t));
    if let SideObs::Snapshot(_) = extra {
        stmts.push(Stmt::Expr(b.callv(LAW_MARK, Vec::new())));
    }
    let inner = b.thunk(side);
    let rec_f = b.e(ExprKind::Var(record.clone()));
    let rec = b.call(rec_f, vec![inner]);
    let rp = b.pvar("$r");
    let tp = b.pvar("$t");
    let pat = b.ptuple(vec![rp, tp]);
    stmts.push(b.let_(pat, rec));
    if let SideObs::By(qv, obs) = extra {
        // `$q = [obs()]`, run under the same handler after the side
        // (outside `record`, so its operations are not transcribed).
        let f = b.e(ExprKind::Var(obs.clone()));
        let o = b.call(f, Vec::new());
        let arr = b.e(ExprKind::Array(vec![o]));
        stmts.push(b.assign(qv, None, arr));
    }
    let tv = b.var("$t");
    stmts.push(b.assign(trace_var, None, tv));
    if let Some(ok) = ok_var {
        // `$ok = $r and (not $dl or $ok)`: a handler may run the body more
        // than once, and every run has to hold.
        let done = b.var(done_var);
        let first = b.e(ExprKind::Unary(UnOp::Not, Box::new(done)));
        let before = b.var(ok);
        let before = b.e(ExprKind::Binary(BinOp::Or, Box::new(first), Box::new(before)));
        let rv = b.var("$r");
        let all = b.e(ExprKind::Binary(BinOp::And, Box::new(rv), Box::new(before)));
        stmts.push(b.assign(ok, None, all));
    }
    let t = b.e(ExprKind::Bool(true));
    stmts.push(b.assign(done_var, None, t));
    let rv = b.var("$r");
    let blk = b.block(stmts, rv);
    let thunk = b.thunk(blk);
    let mut args: Vec<Expr> = hargs.iter().map(|h| b.var(h)).collect();
    args.push(thunk);
    let hf = b.e(ExprKind::Var(handler.clone()));
    let run = b.call(hf, args);
    let run = capture_output(b, run);
    if let SideObs::Snapshot(sv) = extra {
        let begin = b.callv(LAW_BEGIN, Vec::new());
        let hrp = b.pvar("$hr");
        let s_run = b.let_(hrp, run);
        let snap = b.callv(LAW_SNAPSHOT, Vec::new());
        let s_snap = b.assign(sv, None, snap);
        let hrv = b.var("$hr");
        b.bexpr(b.block(vec![Stmt::Expr(begin), s_run, s_snap], hrv))
    } else {
        run
    }
}

/// What an equivalence law observes of a side besides its result.
enum SideObs {
    /// Nothing (`without state`).
    Nothing,
    /// The final state of every handler installed for the side, into the
    /// named variable.
    Snapshot(String),
    /// `[obs()]` run under the handler after the side, into the variable.
    By(String, Path),
}

impl SideObs {
    fn var(&self) -> Option<&str> {
        match self {
            SideObs::Nothing => None,
            SideObs::Snapshot(v) | SideObs::By(v, _) => Some(v),
        }
    }
}

/// The law harness's evaluator intrinsics (see `eval::machine`).
const LAW_BEGIN: &str = "$law::begin";
const LAW_MARK: &str = "$law::mark";
const LAW_SNAPSHOT: &str = "$law::snapshot";
const LAW_REJECT: &str = "$law::reject";

/// `fn $law::reject() -> Bool`: discards the sample (an evaluator
/// intrinsic; the body is a placeholder).
pub(super) fn reject_intrinsic(b: &mut B) -> Item {
    let sp = b.sp;
    let f = b.e(ExprKind::Bool(false));
    b.fn_item(Visibility::Private, LAW_REJECT, Vec::new(), Some(b.ty("Bool", Vec::new())), empty_row(sp), Vec::new(), Block { stmts: Vec::new(), tail: Some(Box::new(f)), span: sp }, sp)
}

fn empty_row(span: Span) -> RowExpr {
    RowExpr { labels: Vec::new(), rest: None, span }
}

/// Everything a module binding effect laws needs: [`reject_intrinsic`],
/// `fn $law::begin() -> Unit`, `fn $law::mark() -> Unit` and
/// `fn $law::snapshot() -> Array[Int]`. Their bodies are placeholders: the
/// evaluator runs each as an intrinsic (`snapshot`'s array holds the
/// handler states, of whatever types).
pub(super) fn harness_intrinsics(b: &mut B) -> Vec<Item> {
    let sp = b.sp;
    let unit_fn = |b: &mut B, name: &str| {
        let unit = b.e(ExprKind::Unit);
        b.fn_item(Visibility::Private, name, Vec::new(), Some(b.ty("Unit", Vec::new())), empty_row(sp), Vec::new(), Block { stmts: Vec::new(), tail: Some(Box::new(unit)), span: sp }, sp)
    };
    let begin = unit_fn(b, LAW_BEGIN);
    let mark = unit_fn(b, LAW_MARK);
    let arr = b.e(ExprKind::Array(Vec::new()));
    let snap_ty = b.ty("Array", vec![b.ty("Int", Vec::new())]);
    let snapshot = b.fn_item(Visibility::Private, LAW_SNAPSHOT, Vec::new(), Some(snap_ty), empty_row(sp), Vec::new(), Block { stmts: Vec::new(), tail: Some(Box::new(arr)), span: sp }, sp);
    vec![begin, mark, snapshot, reject_intrinsic(b)]
}

/// The side's outer trace (what it wrote to `Stdout` and `Stderr`) becomes
/// part of its observation, so two sides that print differently are not
/// equivalent: `run` yields `$x`, this yields `($x, stdout, stderr)` where
/// each stream is an array of `(op, text)` writes.
fn capture_output(b: &mut B, run: Expr) -> Expr {
    // handle run state $out = [] { println($s) => { $out = push($out, ("println", $s)); resume(()) }, ... return($x) => ($x, $out) }
    let out = record_stream(b, run, &["println", "print"], "$out", |b| b.pvar("$x"), |b| vec![b.var("$x")]);
    // handle <that> state $err = [] { eprintln(..) ..., return(($x, $out)) => ($x, $out, $err) }
    record_stream(
        b,
        out,
        &["eprintln", "eprint"],
        "$err",
        |b| {
            let x = b.pvar("$x");
            let o = b.pvar("$out");
            b.ptuple(vec![x, o])
        },
        |b| vec![b.var("$x"), b.var("$out")],
    )
}

/// `handle run state <state> = [] { op($s) => { <state> = push(<state>, ("op", $s)); resume(()) }, return(<pat>) => (<parts>..., <state>) }`.
fn record_stream(b: &mut B, run: Expr, ops: &[&str], state: &str, ret_pat: impl Fn(&mut B) -> Pat, ret_parts: impl Fn(&mut B) -> Vec<Expr>) -> Expr {
    let mut clauses = Vec::new();
    for op in ops {
        let sp = b.pvar("$s");
        let cur = b.var(state);
        let tag = b.e(ExprKind::Str((*op).into()));
        let sv = b.var("$s");
        let entry = b.tuple(vec![tag, sv]);
        let pushed = std_call(b, "push", vec![cur, entry]);
        let s1 = b.assign(state, None, pushed);
        let unit = b.e(ExprKind::Unit);
        let res = b.e(ExprKind::Resume(vec![unit]));
        let blk = b.block(vec![s1], res);
        let body = b.bexpr(blk);
        clauses.push(OpClause { op: std_path(op, b.sp), params: vec![sp], body, span: b.sp, resume_id: b.id(), state_id: b.id() });
    }
    let pat = ret_pat(b);
    let mut parts = ret_parts(b);
    parts.push(b.var(state));
    let ret = b.tuple(parts);
    let init = b.e(ExprKind::Array(Vec::new()));
    let handler = Handler { state: Some((b.id(), state.into(), init)), as_name: None, ret: Some((pat, ret)), clauses, finally: None, span: b.sp };
    b.e(ExprKind::Handle(Box::new(run), Box::new(handler)))
}
