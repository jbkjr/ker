//! Static `std::device` checks that run after type inference (v1.1).
//!
//! - The device names a program opens (`device::open("metal")`, always a
//!   string literal: inference reports `E_DEVICE_NAME_DYNAMIC` otherwise),
//!   and the verified `ker.caps` pins of the non-reference ones
//!   (`E_DEVICE_PLUGIN_UNPINNED`, digest mismatches, bad manifests).
//! - `E_EXACT_DEVICE`: an `@exact` function may not run device code (a
//!   device kernel's arithmetic is not bit-reproducible across devices).
//! - `E_DEVICE_DONATE_NOT_LAST_USE`: `device::donate(x)` takes a local `x`
//!   and must be its last use until `x` is reassigned (the kernel may reuse
//!   its buffer).
//!   `device::donate` itself is no value (`E_DEVICE_VALUE`).
//! - `W_DEVICE_NO_DONATE` (`ker check --perf`): a device tensor replaced by
//!   a call's result without being donated to it.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use crate::core_ir::{each_rhs, Atom, IrRhs, Program, Runs};
use crate::ast::{AttrKind, Block, Expr, ExprKind, ItemKind, NodeId, PlaceSeg, Stmt};
use crate::device::{DevicePin, REFERENCE_DEVICE};
use crate::diag::Diagnostic;
use crate::infer::Typed;
use crate::resolve::{CallableId, DefId, DefKind, LocalId, Res, Resolved, ValueRef};
use crate::span::{SourceId, Span};
use crate::totality::{for_each_child, visit_block, Child};
use crate::types::{Ty, TyCon};

/// What the device checks found.
#[derive(Default)]
pub struct DeviceFacts {
    /// Every device name the program opens, sorted and deduplicated.
    pub names: Vec<String>,
    /// The verified pins of the non-reference devices.
    pub pins: Vec<DevicePin>,
    pub diagnostics: Vec<Diagnostic>,
}

/// The body of a function, method, test or property definition.
pub fn def_body(r: &Resolved, d: DefId) -> Option<&Block> {
    if let Some(f) = r.fn_decl(d) {
        return Some(&f.body);
    }
    match &r.item(d).kind {
        ItemKind::Test(t) if r.def(d).kind == DefKind::Test => Some(&t.body),
        ItemKind::Prop(p) if r.def(d).kind == DefKind::Prop => Some(&p.body),
        _ => None,
    }
}

/// The user (non-`std`) function, method and test definitions with a body.
fn user_bodies(r: &Resolved) -> impl Iterator<Item = (DefId, SourceId, &Block)> {
    r.defs.iter().filter(|d| !d.is_std && matches!(d.kind, DefKind::Fn | DefKind::ImplMethod | DefKind::Test)).filter_map(move |d| def_body(r, d.id).map(|b| (d.id, d.source, b)))
}

/// Every user (non-`std`) executable root: function/method/test/property
/// bodies, trait default method bodies, and top-level `let` initializers.
fn each_user_root<'a>(r: &'a Resolved, f: &mut dyn FnMut(SourceId, Result<&'a Block, &'a Expr>)) {
    for d in &r.defs {
        if d.is_std {
            continue;
        }
        if let Some(body) = def_body(r, d.id) {
            f(d.source, Ok(body));
            continue;
        }
        match (d.kind, &r.item(d.id).kind) {
            (DefKind::Let, ItemKind::Let(l)) => f(d.source, Err(&l.value)),
            (DefKind::Trait, ItemKind::Trait(t)) => {
                for m in &t.methods {
                    if let Some(b) = &m.default_body {
                        f(d.source, Ok(b));
                    }
                }
            }
            _ => {}
        }
    }
}

/// `device::<name>` builtin called by `f`.
fn device_builtin<'a>(r: &'a Resolved, f: &Expr) -> Option<&'a str> {
    match r.res.get(&f.id) {
        Some(Res::Value(ValueRef::Builtin(bi))) => {
            let b = &r.builtins[bi.index()];
            (b.module == Some("device") && crate::resolve::is_device_op(b.module, b.name)).then_some(b.name)
        }
        _ => None,
    }
}

/// Device name literal and its span if `e` calls `device::open` (directly or
/// through `|>`).
fn device_open_site<'a>(r: &'a Resolved, e: &'a Expr) -> Option<(&'a str, Span)> {
    let (f, args) = e.resolved_call_parts(r)?;
    if device_builtin(r, f) != Some("open") {
        return None;
    }
    match args.first() {
        Some(Expr { kind: ExprKind::Str(n), span, .. }) => Some((n.as_str(), *span)),
        _ => None,
    }
}

/// The `std` definition of `device::donate`.
fn donate_def(r: &Resolved) -> Option<DefId> {
    r.defs.iter().find(|d| d.is_std && (d.name == "device::donate" || d.name == "device__donate")).map(|d| d.id)
}

fn is_donate(r: &Resolved, donate: Option<DefId>, f: &Expr) -> bool {
    matches!((r.res.get(&f.id), donate), (Some(Res::Value(ValueRef::Def(d))), Some(dd)) if *d == dd)
}

fn local_of(r: &Resolved, e: &Expr) -> Option<NodeId> {
    match (&e.kind, r.res.get(&e.id)) {
        (ExprKind::Var(_), Some(Res::Local(LocalId(x)))) => Some(*x),
        _ => None,
    }
}

/// v1.1-rc2: every `device::open("name")` call in the user modules `owns`
/// selects, found on the resolved AST (so an aliased import, a space or a
/// comment before the `(` cannot hide one): function and impl-method
/// bodies, trait and effect default bodies, laws, closures and local `fn`s,
/// contracts, parameter and field defaults, invariants, `let`
/// initializers, tests and properties.
fn each_open_site(r: &Resolved, owns: &dyn Fn(usize) -> bool, include_tests: bool, out: &mut dyn FnMut(&str, SourceId, Span)) {
    use crate::totality::visit_expr;
    for (mi, m) in r.modules.iter().enumerate() {
        if m.is_std() || !owns(mi) {
            continue;
        }
        let source = m.source;
        let mut on = |e: &Expr| {
            if let Some((n, span)) = device_open_site(r, e) {
                out(n, source, span);
            }
        };
        for item in &m.ast.items {
            if !include_tests && matches!(item.kind, ItemKind::Test(_) | ItemKind::Prop(_)) {
                continue;
            }
            crate::pkg::kiface::visit_item_exprs(&item.kind, &mut on);
            let laws = match &item.kind {
                ItemKind::Test(t) if include_tests => {
                    visit_block(&t.body, &mut on);
                    &[][..]
                }
                ItemKind::Prop(p) if include_tests => {
                    p.params.iter().filter_map(|x| x.default.as_ref()).for_each(|d| visit_expr(d, &mut on));
                    visit_block(&p.body, &mut on);
                    &[][..]
                }
                ItemKind::Effect(ef) => {
                    ef.ops.iter().filter_map(|o| o.default_body.as_ref()).for_each(|b| visit_block(b, &mut on));
                    if include_tests { &ef.laws[..] } else { &[][..] }
                }
                ItemKind::Trait(t) => if include_tests { &t.laws[..] } else { &[][..] },
                ItemKind::Struct(s) => {
                    s.fields.iter().filter_map(|x| x.default.as_ref()).for_each(|d| visit_expr(d, &mut on));
                    &[][..]
                }
                _ => &[][..],
            };
            for l in laws {
                l.params.iter().filter_map(|x| x.default.as_ref()).for_each(|d| visit_expr(d, &mut on));
                l.requires.iter().for_each(|q| visit_expr(q, &mut on));
                visit_block(&l.body, &mut on);
                l.rhs.iter().for_each(|b| visit_block(b, &mut on));
            }
        }
    }
}

/// Device names and where each is first opened.
fn open_sites(r: &Resolved) -> BTreeMap<String, (SourceId, Span)> {
    let mut sites: BTreeMap<String, (SourceId, Span)> = BTreeMap::new();
    each_open_site(r, &|_| true, true, &mut |n, source, span| {
        sites.entry(n.to_string()).or_insert((source, span));
    });
    sites
}

/// v1.1-rc2: the device names a package's own modules open (recorded in its
/// `.kiface`, so `ker.caps` grants are enforced from the checked AST rather
/// than a scan of the source text). Tests, properties and laws run only under
/// the package's own `ker test` and are excluded, matching `package_capabilities`.
pub fn package_device_names(r: &Resolved, modules: &std::collections::BTreeSet<usize>) -> Vec<String> {
    let mut names = std::collections::BTreeSet::new();
    each_open_site(r, &|m| modules.contains(&m), false, &mut |n, _, _| {
        names.insert(n.to_string());
    });
    names.into_iter().collect()
}

/// Verify the `ker.caps` pins at `root` of the non-reference devices
/// `r` opens: the pins, and one diagnostic per failure at the open site.
pub fn pins_at(r: &Resolved, root: &Path) -> (Vec<DevicePin>, Vec<Diagnostic>) {
    let (mut pins, mut diags) = (Vec::new(), Vec::new());
    for (name, (source, span)) in &open_sites(r) {
        if name == REFERENCE_DEVICE {
            continue;
        }
        match crate::device::load_pins(root, std::slice::from_ref(name)) {
            Ok(mut p) => pins.append(&mut p),
            Err(errs) => {
                for (code, msg) in errs {
                    diags.push(Diagnostic::error(code, *source, *span, format!("Device \"{name}\" cannot be opened: {msg}.")).with_hint(pin_hint(code)));
                }
            }
        }
    }
    (pins, diags)
}

/// The repair hint for a pin failure, per error code.
fn pin_hint(code: &str) -> &'static str {
    match code {
        "E_DEVICE_PLUGIN_UNPINNED" => "Pin the device's plugin and manifest by SHA-256 in ker.caps, or open \"reference\" (the CPU oracle, which needs no pin).",
        "E_DEVICE_PLUGIN_DIGEST_MISMATCH" => "The plugin (or provider) file is not the one pinned. If the new file is trusted, re-pin it: `digest` (or `provider_digest`) in ker.caps must be \"sha256:\" plus its SHA-256.",
        "E_DEVICE_MANIFEST_DIGEST_MISMATCH" => "The manifest is not the one pinned. If the new manifest is trusted, re-pin it: `manifest_digest` in ker.caps must be \"sha256:\" plus its SHA-256.",
        "E_DEVICE_PLUGIN_MISSING" => "Check the `plugin`, `manifest` and `provider` paths in ker.caps: they are relative to the directory holding ker.caps, and the files must exist and be readable.",
        "E_DEVICE_MANIFEST_INVALID" => "Fix the plugin's manifest: an `[accel]` table that lists its `dtypes` and the `target` it serves (then re-pin its `manifest_digest`), or pin the manifest that ships with the plugin.",
        "E_DEVICE_TARGET_MISMATCH" => "Set the pin's `target` in ker.caps to the target the verified manifest declares, or pin the plugin built for the target you mean.",
        "E_CAPS_SYNTAX" => "Fix ker.caps so it parses (the message names the problem); pinned paths are relative to the directory holding ker.caps and may not contain `..`.",
        _ => "Fix the device's `[device.<name>]` section in ker.caps.",
    }
}

/// Load the pins of a package-mode check from the workspace root's
/// `ker.caps` (a dependency's devices are pinned by the root, never by the
/// dependency itself), adding any pin failure to `c`'s diagnostics.
pub fn attach_pins(c: &mut crate::driver::Checked, root: &Path) {
    let (pins, diags) = pins_at(&c.resolved, root);
    c.device_pins = pins;
    c.diagnostics.extend(diags);
}

/// First non-generic `@kernel` function declared in the entry module, if any.
fn first_entry_kernel(r: &Resolved, t: &Typed) -> Option<(SourceId, Span)> {
    let entry = r.entry_module();
    r.defs
        .iter()
        .find(|d| {
            !d.is_std
                && d.kind == DefKind::Fn
                && d.module == entry
                && r.fn_decl(d.id).is_some_and(|f| f.attrs.iter().any(|a| a.kind == AttrKind::Kernel))
                && !t.schemes.get(&d.id).is_some_and(|sc| sc.kinds.iter().any(|k| !k.is_row()))
        })
        .map(|d| (d.source, d.span))
}

/// Every check above over the checked program. `entry` is the entry file
/// outside any package: the `ker.caps` pins are read from its application
/// root. A package's pins come from the workspace root through
/// [`attach_pins`]. With `shared_exports` (a `--shared` library that
/// declares `@kernel`s or uses `std::device`), all `[device.*]` pins are
/// verified and loaded so C/Python embedders can open any pinned device
/// (e.g. `"metal"`) at runtime.
pub fn check_with(r: &Resolved, t: &Typed, entry: Option<&Path>, shared_exports: bool) -> DeviceFacts {
    let sites = open_sites(r);
    let mut facts = DeviceFacts { names: sites.keys().cloned().collect(), ..DeviceFacts::default() };
    if let Some(entry) = entry {
        let root = crate::device::caps_root(entry);
        let (pins, diags) = pins_at(r, &root);
        facts.pins = pins;
        facts.diagnostics = diags;
        if shared_exports {
            let kernel_site = first_entry_kernel(r, t);
            if kernel_site.is_some() || !sites.is_empty() {
                let (source, span) = kernel_site
                    .or_else(|| sites.values().next().copied())
                    .unwrap_or((r.modules[r.entry_module()].source, Span::DUMMY));
                match crate::device::load_all_pins(&root) {
                    Ok(all) => {
                        for p in all {
                            if !facts.pins.iter().any(|existing| existing.name == p.name) {
                                facts.pins.push(p);
                            }
                        }
                    }
                    Err(errs) => {
                        for (code, msg) in errs {
                            if !facts.diagnostics.iter().any(|d| d.code == code && d.message.contains(&msg)) {
                                facts.diagnostics.push(
                                    Diagnostic::error(code, source, span, format!("Device pin in ker.caps is invalid: {msg}."))
                                        .with_hint(pin_hint(code)),
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    exact_device(r, t, &mut facts.diagnostics);
    let donate = donate_def(r);
    let run_block = |source: SourceId, body: &Block, diags: &mut Vec<Diagnostic>| {
        let donated = donated_locals(r, t, donate, Ok(body));
        if let Some(donated) = donated {
            let mut d = Donations::new(r, t, donate, source, donated);
            d.block(body);
            diags.extend(d.errs.into_values());
        }
    };
    let run_expr = |source: SourceId, e: &Expr, diags: &mut Vec<Diagnostic>| {
        let donated = donated_locals(r, t, donate, Err(e));
        if let Some(donated) = donated {
            let mut d = Donations::new(r, t, donate, source, donated);
            d.expr(e);
            diags.extend(d.errs.into_values());
        }
    };
    for (def, source, body) in user_bodies(r) {
        if let Some(f) = r.fn_decl(def) {
            for c in &f.contracts {
                run_expr(source, &c.expr, &mut facts.diagnostics);
            }
        }
        run_block(source, body, &mut facts.diagnostics);
    }
    // Check top-level `let`s, trait/effect default bodies and
    // defaults, properties, and struct field defaults too.
    for m in &r.modules {
        if m.is_std() {
            continue;
        }
        let source = m.source;
        for item in &m.ast.items {
            match &item.kind {
                ItemKind::Let(l) => run_expr(source, &l.value, &mut facts.diagnostics),
                ItemKind::Trait(tr) => {
                    for md in &tr.methods {
                        if let Some(b) = &md.default_body {
                            run_block(source, b, &mut facts.diagnostics);
                        }
                        for e in md.defaults.iter().flatten() {
                            run_expr(source, e, &mut facts.diagnostics);
                        }
                    }
                }
                ItemKind::Effect(ef) => {
                    for op in &ef.ops {
                        if let Some(b) = &op.default_body {
                            run_block(source, b, &mut facts.diagnostics);
                        }
                        for e in op.defaults.iter().flatten() {
                            run_expr(source, e, &mut facts.diagnostics);
                        }
                    }
                }
                ItemKind::Prop(p) => run_block(source, &p.body, &mut facts.diagnostics),
                ItemKind::Struct(s) => {
                    for e in s.fields.iter().filter_map(|f| f.default.as_ref()) {
                        run_expr(source, e, &mut facts.diagnostics);
                    }
                }
                _ => {}
            }
        }
    }
    facts
}

/// The labels of an effect row.
fn row_labels(row: &Ty) -> Vec<&str> {
    let mut out = Vec::new();
    let mut cur = row;
    while let Ty::RowExt(l, _, rest) = cur {
        out.push(l.as_str());
        cur = rest;
    }
    out
}

/// The first device call `visit` reaches.
fn device_site(r: &Resolved, visit: impl FnOnce(&mut dyn FnMut(&Expr))) -> Option<Span> {
    let mut site: Option<Span> = None;
    visit(&mut |e| {
        if site.is_none() {
            if let Some((callee, _)) = e.resolved_call_parts(r) {
                if device_builtin(r, callee).is_some() {
                    site = Some(e.span);
                }
            }
        }
    });
    site
}

/// Whether function `d` runs device code: it calls a `device::` operation,
/// or its effect row has `DeviceOpen` or a `Device@d` session. `Some` holds
/// the first device call's span, if any.
pub fn device_use(r: &Resolved, t: &Typed, d: DefId) -> Option<Option<Span>> {
    let f = r.fn_decl(d)?;
    let is_device = device_label(r);
    let site = device_site(r, |on| visit_block(&f.body, on));
    let in_row = t.fn_rows.get(&d).is_some_and(|row| row_labels(row).iter().any(|l| is_device(l)));
    (site.is_some() || in_row).then_some(site)
}

/// Whether an effect label is `DeviceOpen` or a `Device@d` session.
fn device_label(r: &Resolved) -> impl Fn(&str) -> bool {
    let open = r.effects.iter().find(|x| x.name == "DeviceOpen" && r.modules[x.module].is_std()).map(|x| x.label.clone());
    let dev = r.effects.iter().find(|x| x.name == "Device" && x.is_cap && r.modules[x.module].is_std()).map(|x| crate::types::instanced_label(&x.label));
    move |l: &str| Some(l) == open.as_deref() || dev.as_deref().is_some_and(|p| l.starts_with(p))
}

/// v1.1-rc2 (Fable H5): [`device_use`], or device code latent in what `d`
/// returns: a function value (also inside a returned tuple, record or ADT,
/// or returned in turn by a returned function) whose row has `DeviceOpen`
/// or a `Device@d` session. This is `ker audit`'s latent-effect analysis,
/// so a reviewed wrapper cannot hand device code out without running it.
pub fn device_use_or_latent(c: &crate::driver::Checked, d: DefId) -> bool {
    if device_use(&c.resolved, &c.typed, d).is_some() {
        return true;
    }
    let is_device = device_label(&c.resolved);
    let used = crate::tools::adt_used_params(c);
    crate::tools::latent_effects(c, d, &used).0.iter().any(|l| is_device(l))
}

/// `E_EXACT_DEVICE` for `subject` ("`f` is marked `@exact`").
pub(crate) fn push_exact_device(out: &mut Vec<Diagnostic>, source: SourceId, span: Span, subject: &str) {
    out.push(
        Diagnostic::error(
            "E_EXACT_DEVICE",
            source,
            span,
            format!("{subject}, but it runs device code: a device kernel's arithmetic (fused, reassociated, flushed to zero) is not bit-reproducible across devices."),
        )
        .with_hint("Run the computation on the host (call the `@kernel` function directly), or remove `@exact`."),
    );
}

/// `E_EXACT_DEVICE` for each `@exact` callable whose row has `DeviceOpen`
/// or a `Device@d` session, or that calls a `device::` operation in its own
/// code or its local `fn`s. Device code in what an instance of it runs is
/// `tensor_attrs::check_instances`'s.
fn exact_device(r: &Resolved, t: &Typed, out: &mut Vec<Diagnostic>) {
    let is_device = device_label(r);
    let site = |c: CallableId| r.callable_code(c).into_iter().find_map(|code| device_site(r, |on| code.visit_own(on)));
    for (c, p) in r.promised(AttrKind::Exact) {
        let own = r.callables.with_locals(c).into_iter().find_map(site);
        let in_row = r.callable_row(t, c).is_some_and(|row| row_labels(&t.subst.zonk(&row)).iter().any(|l| is_device(l)));
        if own.is_some() || in_row {
            push_exact_device(out, r.callable_source(c), own.unwrap_or(p.span), &crate::tensor_attrs::marked(r, c, AttrKind::Exact, p));
        }
    }
}

/// The argument of a `device::donate` call `e` (`device::donate(x)`,
/// `x |> device::donate`, `x.donate()`).
fn donated_arg<'e>(r: &Resolved, t: &Typed, donate: Option<DefId>, e: &'e Expr) -> Option<&'e Expr> {
    if let (Some(crate::infer::DotCall::Fn(ValueRef::Def(d))), ExprKind::Call(callee, args)) = (t.dot_calls.get(&e.id), &e.kind) {
        if Some(*d) == donate && args.is_empty() {
            if let ExprKind::Field(recv, _, _) = &callee.kind {
                return Some(recv);
            }
        }
    }
    match e.resolved_call_parts(r) {
        Some((f, args)) if args.len() == 1 && is_donate(r, donate, f) => Some(args[0]),
        _ => None,
    }
}

/// The locals a definition's body donates, or `None` when it never names
/// `device::donate` (most definitions: they skip the check).
fn donated_locals(r: &Resolved, t: &Typed, donate: Option<DefId>, root: Result<&Block, &Expr>) -> Option<BTreeSet<NodeId>> {
    donate?;
    let mut named = false;
    let mut out = BTreeSet::new();
    let mut see = |e: &Expr| {
        if let Some(x) = donated_arg(r, t, donate, e) {
            out.extend(local_of(r, x));
        }
        named |= is_donate(r, donate, e) || matches!(t.dot_calls.get(&e.id), Some(crate::infer::DotCall::Fn(ValueRef::Def(d))) if Some(*d) == donate);
    };
    match root {
        Ok(b) => visit_block(b, &mut see),
        Err(e) => crate::totality::visit_expr(e, &mut see),
    }
    named.then_some(out)
}

/// The `device::donate` last-use check, over one definition in evaluation
/// order. `device::donate(x)` takes a local `x`, and a mention of `x` after
/// it, before `x` is reassigned, is an error. Branches join by union, a
/// failed match guard falls through to the next arm, and a loop body is
/// walked a second time when a donated outer local survives its back edge.
/// Code that may run at another time (a closure, a local `fn`, an operation
/// clause, the rest of a block after `with`) is a region of its own, and a
/// local that such a region mentions from outside can't be donated.
struct Donations<'a> {
    r: &'a Resolved,
    t: &'a Typed,
    donate: Option<DefId>,
    source: SourceId,
    /// The locals the definition donates somewhere.
    donated: BTreeSet<NodeId>,
    /// Donated local → the donation's span.
    live: BTreeMap<NodeId, Span>,
    /// The region each local is bound in (0 when not seen: a parameter).
    region_of: BTreeMap<NodeId, usize>,
    region: usize,
    /// Every local bound so far, in order.
    bound: Vec<NodeId>,
    /// Donated locals mentioned from a region inside their own.
    captured: BTreeSet<NodeId>,
    /// Position → diagnostic.
    errs: BTreeMap<(usize, usize), Diagnostic>,
}

impl<'a> Donations<'a> {
    fn new(r: &'a Resolved, t: &'a Typed, donate: Option<DefId>, source: SourceId, donated: BTreeSet<NodeId>) -> Self {
        Donations { r, t, donate, source, donated, live: BTreeMap::new(), region_of: BTreeMap::new(), region: 0, bound: Vec::new(), captured: BTreeSet::new(), errs: BTreeMap::new() }
    }

    fn name(&self, x: NodeId) -> String {
        self.r.binders.get(&x).cloned().unwrap_or_else(|| "this tensor".into())
    }

    fn error(&mut self, span: Span, d: impl FnOnce(&Self) -> Diagnostic) {
        if !self.errs.contains_key(&(span.start, span.end)) {
            let d = d(self);
            self.errs.insert((span.start, span.end), d);
        }
    }

    fn bind(&mut self, x: NodeId) {
        self.region_of.insert(x, self.region);
        self.live.remove(&x);
        self.bound.push(x);
    }

    fn bind_pat(&mut self, p: &crate::ast::Pat) {
        for (x, _) in p.binders() {
            self.bind(x);
        }
    }

    fn mention(&mut self, x: NodeId, at: Span) {
        if self.donated.contains(&x) && self.region_of.get(&x).copied().unwrap_or(0) < self.region {
            self.captured.insert(x);
        }
        let Some(ds) = self.live.get(&x).copied() else { return };
        self.error(at, |me| {
            let name = me.name(x);
            Diagnostic::error(
                "E_DEVICE_DONATE_NOT_LAST_USE",
                me.source,
                ds,
                format!("`{name}` is donated to a kernel here, but it is used again later: the kernel may reuse a donated tensor's buffer for its outputs."),
            )
            .with_note(format!("`{name}` is used again at byte {} (or on a later loop iteration) before it is reassigned.", at.start))
            .with_hint(format!("Donate `{name}` only at its last use (`{name} = k(device::donate({name}), ...)`), or pass it without `device::donate`."))
        });
    }

    fn donation(&mut self, arg: &Expr, at: Span) {
        let Some(x) = local_of(self.r, arg) else {
            self.expr(arg);
            self.error(arg.span, |me| {
                Diagnostic::error(
                    "E_DEVICE_DONATE_NOT_LAST_USE",
                    me.source,
                    arg.span,
                    "`device::donate` takes a local variable, so that the checker can see that this is its last use.",
                )
                .with_hint("Bind the tensor with `let` and donate the variable: `let t = ...` then `k(device::donate(t))`.")
            });
            return;
        };
        self.mention(x, arg.span);
        if self.captured.contains(&x) {
            self.error(at, |me| {
                let name = me.name(x);
                Diagnostic::error(
                    "E_DEVICE_DONATE_NOT_LAST_USE",
                    me.source,
                    at,
                    format!("`{name}` is donated to a kernel here, but a closure, local `fn`, handler clause or `with` block mentions it, and may use it later."),
                )
                .with_hint(format!("Pass `{name}` to the closure as an argument, or donate a copy that nothing else mentions."))
            });
        }
        self.live.insert(x, at);
    }

    fn union(&mut self, other: BTreeMap<NodeId, Span>) {
        for (k, v) in other {
            self.live.entry(k).or_insert(v);
        }
    }

    /// Code that runs at another time: it sees what was donated before it,
    /// and what it donates stays inside it.
    fn region(&mut self, f: impl FnOnce(&mut Self)) {
        let entry = self.live.clone();
        self.region += 1;
        f(self);
        self.region -= 1;
        self.live = entry;
    }

    /// A loop body, which may run again after it ends, or not at all.
    fn repeat(&mut self, f: &mut dyn FnMut(&mut Self)) {
        let entry = self.live.clone();
        let (mark, captured, errs) = (self.bound.len(), self.captured.len(), self.errs.len());
        f(self);
        let inner: BTreeSet<NodeId> = self.bound[mark..].iter().copied().collect();
        let carried = self.live.keys().any(|k| !entry.contains_key(k) && !inner.contains(k));
        // A second pass finds every error a third would; skip it when the
        // first already found one, so nested loops stay linear.
        if (carried || self.captured.len() != captured) && self.errs.len() == errs {
            self.union(entry.clone());
            f(self);
        }
        self.live.retain(|k, _| !inner.contains(k));
        self.union(entry);
    }

    fn expr(&mut self, e: &Expr) {
        if let Some(arg) = donated_arg(self.r, self.t, self.donate, e) {
            self.donation(arg, e.span);
            return;
        }
        match &e.kind {
            ExprKind::Var(_) => {
                if let Some(x) = local_of(self.r, e) {
                    self.mention(x, e.span);
                } else if is_donate(self.r, self.donate, e) {
                    // Not the callee of a one-argument call (handled above).
                    self.error(e.span, |me| {
                        Diagnostic::error(
                            "E_DEVICE_VALUE",
                            me.source,
                            e.span,
                            "`device::donate` asserts that its argument is used for the last time at the call, so it can't be used as a value (stored, passed or called indirectly).",
                        )
                        .with_hint("Call it directly where the tensor is used for the last time: `x = k(device::donate(x), ...)`.")
                    });
                }
            }
            ExprKind::If(c, then, els) => {
                self.expr(c);
                let entry = self.live.clone();
                self.block(then);
                let after_then = std::mem::replace(&mut self.live, entry);
                if let Some(e2) = els {
                    self.expr(e2);
                }
                self.union(after_then);
            }
            ExprKind::Match(s, arms) => {
                self.expr(s);
                // A guard that fails passes what it donated to the next arm.
                let mut fall = self.live.clone();
                let mut joined = BTreeMap::new();
                for a in arms {
                    self.live = fall.clone();
                    self.bind_pat(&a.pat);
                    if let Some(g) = &a.guard {
                        self.expr(g);
                        for (k, v) in &self.live {
                            fall.entry(*k).or_insert(*v);
                        }
                    }
                    self.expr(&a.body);
                    for (k, v) in std::mem::take(&mut self.live) {
                        joined.entry(k).or_insert(v);
                    }
                }
                self.live = if arms.is_empty() { fall } else { joined };
            }
            ExprKind::For { pat, iter, body } => {
                self.expr(iter);
                self.repeat(&mut |me| {
                    me.bind_pat(pat);
                    me.block(body);
                });
            }
            ExprKind::While { cond, body } => self.repeat(&mut |me| {
                me.expr(cond);
                me.block(body);
            }),
            ExprKind::Lambda(params, body) => self.region(|me| {
                for p in params {
                    me.bind(p.id);
                    if let Some(pat) = &p.pat {
                        me.bind_pat(pat);
                    }
                }
                me.block(body);
            }),
            ExprKind::Handle(body, h) => {
                if let Some((id, _, init)) = &h.state {
                    self.expr(init);
                    self.bind(*id);
                }
                if let Some((id, _, _)) = &h.as_name {
                    self.bind(*id);
                }
                self.expr(body);
                for c in &h.clauses {
                    self.region(|me| {
                        me.bind(c.resume_id);
                        me.bind(c.state_id);
                        for p in &c.params {
                            me.bind_pat(p);
                        }
                        me.expr(&c.body);
                    });
                }
                if let Some((p, rb)) = &h.ret {
                    self.bind_pat(p);
                    self.expr(rb);
                }
                if let Some(fin) = &h.finally {
                    self.expr(&fin.body);
                }
            }
            ExprKind::Block(b) => self.block(b),
            _ => for_each_child(e, &mut |c| match c {
                Child::Expr(x) => self.expr(x),
                Child::Block(b) => self.block(b),
            }),
        }
    }

    fn block(&mut self, b: &Block) {
        self.block_from(b, 0);
    }

    fn block_from(&mut self, b: &Block, start: usize) {
        for (i, s) in b.stmts.iter().enumerate().skip(start) {
            match s {
                Stmt::Let { pat, value, .. } => {
                    self.expr(value);
                    self.bind_pat(pat);
                }
                Stmt::Var { id, value, .. } => {
                    self.expr(value);
                    self.bind(*id);
                }
                Stmt::With { pat, expr: value, .. } => {
                    // The rest of the block is a callback.
                    self.expr(value);
                    self.region(|me| {
                        if let Some(p) = pat {
                            me.bind_pat(p);
                        }
                        me.block_from(b, i + 1);
                    });
                    return;
                }
                Stmt::Expr(value) => self.expr(value),
                Stmt::Assign { target, value, .. } => {
                    for seg in &target.segs {
                        if let PlaceSeg::Index(i) = seg {
                            self.expr(i);
                        }
                    }
                    self.expr(value);
                    if let Some(Res::Local(LocalId(x))) = self.r.res.get(&target.id) {
                        if target.segs.is_empty() {
                            self.live.remove(x);
                        } else {
                            self.mention(*x, target.span);
                        }
                    }
                }
                Stmt::Fn(f) => {
                    self.bind(f.id);
                    self.region(|me| {
                        for p in &f.params {
                            me.bind(p.id);
                            if let Some(pat) = &p.pat {
                                me.bind_pat(pat);
                            }
                        }
                        for c in &f.contracts {
                            me.expr(&c.expr);
                        }
                        me.block(&f.body);
                    });
                }
            }
        }
        if let Some(t) = &b.tail {
            self.expr(t);
        }
    }
}

/// The device part of a test's hermetic cache key, from what running it
/// runs (`runs`): the devices its `device::open` calls name. A test on the
/// deterministic CPU oracle ("reference", or a pin whose verified manifest
/// declares `deterministic_cpu = true`; never the unverified `ker.caps`
/// target string) stays cacheable, its key extended with
/// `accel_abi_version=1` and each such device's digests; a test that
/// touches a live device (`true`) is an `itest`, never cached.
pub fn test_device_key(p: &Program, runs: &Runs<'_>, pins: &[DevicePin]) -> (Vec<String>, bool) {
    if !p.device.used {
        return (Vec::new(), false);
    }
    let mut names: BTreeMap<String, ()> = BTreeMap::new();
    // A name that is not a literal is no device the pins can vouch for.
    let mut live = false;
    for &f in runs.functions() {
        each_rhs(&p.functions[f.index()].body, &mut |r| {
            if let IrRhs::CallDirect { func, args } = r {
                if p.functions[func.index()].origin.as_deref() == Some(SESSION_HELPER) {
                    match args.first() {
                        Some(Atom::Str(n)) => drop(names.insert(n.clone(), ())),
                        _ => live = true,
                    }
                }
            }
        });
    }
    if names.is_empty() && !live {
        return (Vec::new(), false);
    }
    let mut key = vec![format!("accel_abi_version={}", crate::device::ACCEL_ABI_VERSION)];
    for n in names.keys() {
        if n == REFERENCE_DEVICE {
            key.push(format!("device:{n}:builtin"));
            continue;
        }
        match pins.iter().find(|p| &p.name == n) {
            Some(p) if p.manifest.deterministic_cpu => {
                key.push(format!("device:{n}:plugin=sha256:{}", p.plugin_sha256));
                key.push(format!("device:{n}:manifest=sha256:{}", p.manifest_sha256));
                if let Some(pd) = &p.provider_sha256 {
                    key.push(format!("device:{n}:provider=sha256:{pd}"));
                }
            }
            _ => live = true,
        }
    }
    (key, live)
}

/// The prelude function `device::open` lowers to: it opens the session
/// its first argument names.
pub const SESSION_HELPER: &str = "prim__device_session";

/// Whether `t` is `std`'s `DeviceTensor[..]`.
pub fn is_device_tensor(r: &Resolved, t: &Ty) -> bool {
    matches!(t, Ty::Con(TyCon::Adt(id), _) if r.types.get(id.index()).is_some_and(|ti| ti.name == "DeviceTensor" && r.modules[ti.module].is_std()))
}

/// `W_DEVICE_NO_DONATE` sites: `x = f(.., x, ..)` (or `let x = f(.., x,
/// ..)`) where `x` is a device tensor passed without `device::donate`. A
/// run still reuses the buffer when the box is unique at run time; the
/// advisory asks for the statically checked last-use marker. Returns
/// (source, span of the argument, name).
pub fn no_donate_sites(r: &Resolved, t: &Typed) -> Vec<(SourceId, Span, String)> {
    let mut out = Vec::new();
    each_user_root(r, &mut |source, root| {
        let mut stmts: Vec<&Stmt> = Vec::new();
        fn each<'a>(b: &'a Block, f: &mut dyn FnMut(&'a Stmt)) {
            for s in &b.stmts {
                f(s);
                match s {
                    Stmt::Let { value, .. } | Stmt::Var { value, .. } | Stmt::Assign { value, .. } | Stmt::Expr(value) | Stmt::With { expr: value, .. } => walk(value, f),
                    Stmt::Fn(fd) => each(&fd.body, f),
                }
            }
            if let Some(tl) = &b.tail {
                walk(tl, f);
            }
        }
        fn walk<'a>(e: &'a Expr, f: &mut dyn FnMut(&'a Stmt)) {
            for_each_child(e, &mut |c| match c {
                Child::Expr(x) => walk(x, f),
                Child::Block(b) => each(b, f),
            });
        }
        match root {
            Ok(body) => each(body, &mut |s| stmts.push(s)),
            Err(expr) => walk(expr, &mut |s| stmts.push(s)),
        }
        for s in stmts {
            let (name, value) = match s {
                Stmt::Assign { target, value, .. } if target.segs.is_empty() => (target.name.as_str(), value),
                Stmt::Let { pat, value, .. } => match &pat.kind {
                    crate::ast::PatKind::Var(n) => (n.as_str(), value),
                    _ => continue,
                },
                _ => continue,
            };
            let ExprKind::Call(_, args) = &value.kind else { continue };
            for a in args {
                let ExprKind::Var(p) = &a.kind else { continue };
                if !p.qual.is_empty() || p.name != name || local_of(r, a).is_none() {
                    continue;
                }
                if t.expr_types.get(&a.id).is_some_and(|ty| is_device_tensor(r, ty)) {
                    out.push((source, a.span, name.to_string()));
                }
            }
        }
    });
    out
}
