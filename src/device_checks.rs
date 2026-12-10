//! Static `std::device` checks that run after type inference (v1.1).
//!
//! - The device names a program opens (`device::open("metal")`, always a
//!   string literal: inference reports `E_DEVICE_NAME_DYNAMIC` otherwise),
//!   and the verified `ker.caps` pins of the non-reference ones
//!   (`E_DEVICE_PLUGIN_UNPINNED`, digest mismatches, bad manifests).
//! - `E_EXACT_DEVICE`: an `@exact` function may not run device code (a
//!   device kernel's arithmetic is not bit-reproducible across devices).
//! - `E_DEVICE_DONATE_NOT_LAST_USE`: a `device::donate(x)` must be the last
//!   use of `x` until `x` is reassigned (the kernel may reuse its buffer).
//!   `device::donate` itself is no value (`E_DEVICE_VALUE`).
//! - `W_DEVICE_NO_DONATE` (`ker check --perf`): a device tensor replaced by
//!   a call's result without being donated to it.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use crate::ast::{AttrKind, Block, Expr, ExprKind, ItemKind, NodeId, PlaceSeg, Stmt};
use crate::device::{DevicePin, REFERENCE_DEVICE};
use crate::diag::Diagnostic;
use crate::infer::Typed;
use crate::resolve::{DefId, DefKind, LocalId, Res, Resolved, ValueRef};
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

/// The body of a function, method or test definition.
pub fn def_body(r: &Resolved, d: DefId) -> Option<&Block> {
    if let Some(f) = r.fn_decl(d) {
        return Some(&f.body);
    }
    match &r.item(d).kind {
        ItemKind::Test(t) if r.def(d).kind == DefKind::Test => Some(&t.body),
        _ => None,
    }
}

/// The user (non-`std`) definitions with a body.
fn user_bodies(r: &Resolved) -> impl Iterator<Item = (DefId, SourceId, &Block)> {
    r.defs.iter().filter(|d| !d.is_std && matches!(d.kind, DefKind::Fn | DefKind::ImplMethod | DefKind::Test)).filter_map(move |d| def_body(r, d.id).map(|b| (d.id, d.source, b)))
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
fn each_open_site(r: &Resolved, owns: &dyn Fn(usize) -> bool, out: &mut dyn FnMut(&str, SourceId, Span)) {
    use crate::totality::visit_expr;
    for (mi, m) in r.modules.iter().enumerate() {
        if m.is_std() || !owns(mi) {
            continue;
        }
        let source = m.source;
        let mut on = |e: &Expr| {
            if let ExprKind::Call(f, args) = &e.kind {
                if device_builtin(r, f) == Some("open") {
                    if let Some(Expr { kind: ExprKind::Str(n), span, .. }) = args.first() {
                        out(n, source, *span);
                    }
                }
            }
        };
        for item in &m.ast.items {
            crate::pkg::kiface::visit_item_exprs(&item.kind, &mut on);
            let laws = match &item.kind {
                ItemKind::Test(t) => {
                    visit_block(&t.body, &mut on);
                    &[][..]
                }
                ItemKind::Prop(p) => {
                    p.params.iter().filter_map(|x| x.default.as_ref()).for_each(|d| visit_expr(d, &mut on));
                    visit_block(&p.body, &mut on);
                    &[][..]
                }
                ItemKind::Effect(ef) => {
                    ef.ops.iter().filter_map(|o| o.default_body.as_ref()).for_each(|b| visit_block(b, &mut on));
                    &ef.laws[..]
                }
                ItemKind::Trait(t) => &t.laws[..],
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
    each_open_site(r, &|_| true, &mut |n, source, span| {
        sites.entry(n.to_string()).or_insert((source, span));
    });
    sites
}

/// v1.1-rc2: the device names a package's own modules open (recorded in its
/// `.kiface`, so `ker.caps` grants are enforced from the checked AST rather
/// than a scan of the source text).
pub fn package_device_names(r: &Resolved, modules: &std::collections::BTreeSet<usize>) -> Vec<String> {
    let mut names = std::collections::BTreeSet::new();
    each_open_site(r, &|m| modules.contains(&m), &mut |n, _, _| {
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

/// Every check above over the checked program whose entry file is
/// `entry` (the `ker.caps` pins are read from its application root). A
/// package-mode entry (`pkg:` or `kiface:`) is no file: its pins come from
/// the workspace root through [`attach_pins`].
pub fn check(r: &Resolved, t: &Typed, entry: &Path) -> DeviceFacts {
    check_with(r, t, entry, false)
}

/// [`check`] with `shared_exports`: when building a `--shared` library that
/// declares `@kernel`s or uses `std::device`, also verify and load all
/// `[device.*]` pins from `ker.caps` at the application root so C/Python
/// embedders can open any pinned device (e.g. `"metal"`) at runtime.
pub fn check_with(r: &Resolved, t: &Typed, entry: &Path, shared_exports: bool) -> DeviceFacts {
    let sites = open_sites(r);
    let mut facts = DeviceFacts { names: sites.keys().cloned().collect(), ..DeviceFacts::default() };
    let entry_name = entry.to_string_lossy();
    if !entry_name.starts_with("pkg:") && !entry_name.starts_with("kiface:") {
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
    for (_, source, body) in user_bodies(r) {
        let mut d = Donations { r, donate, source, live: BTreeMap::new(), errs: BTreeMap::new() };
        d.block(body);
        facts.diagnostics.extend(d.errs.into_values());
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

/// Whether function `d` runs device code: it calls a `device::` operation,
/// or its effect row has `DeviceOpen` or a `Device@d` session. `Some` holds
/// the first device call's span, if any.
pub fn device_use(r: &Resolved, t: &Typed, d: DefId) -> Option<Option<Span>> {
    let f = r.fn_decl(d)?;
    let is_device = device_label(r);
    let mut site: Option<Span> = None;
    visit_block(&f.body, &mut |e| {
        if site.is_none() {
            if let ExprKind::Call(callee, _) = &e.kind {
                if device_builtin(r, callee).is_some() {
                    site = Some(e.span);
                }
            }
        }
    });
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

/// `E_EXACT_DEVICE`.
fn exact_device(r: &Resolved, t: &Typed, out: &mut Vec<Diagnostic>) {
    for d in &r.defs {
        if d.is_std || !matches!(d.kind, DefKind::Fn | DefKind::ImplMethod) {
            continue;
        }
        let Some(f) = r.fn_decl(d.id) else { continue };
        let Some(attr) = f.attrs.iter().find(|a| a.kind == AttrKind::Exact) else { continue };
        if let Some(site) = device_use(r, t, d.id) {
            out.push(
                Diagnostic::error(
                    "E_EXACT_DEVICE",
                    d.source,
                    site.unwrap_or(attr.span),
                    format!("`{}` is marked `@exact`, but it runs device code: a device kernel's arithmetic (fused, reassociated, flushed to zero) is not bit-reproducible across devices.", f.name),
                )
                .with_hint("Run the computation on the host (call the `@kernel` function directly), or remove `@exact`."),
            );
        }
    }
}

/// The `device::donate` last-use check: a forward walk in evaluation order
/// keeping the locals donated and not yet reassigned. A branch joins by
/// union; a loop body runs twice (its back edge).
struct Donations<'a> {
    r: &'a Resolved,
    donate: Option<DefId>,
    source: SourceId,
    /// Donated local → the donation's span.
    live: BTreeMap<NodeId, Span>,
    /// Use position → diagnostic.
    errs: BTreeMap<(usize, usize), Diagnostic>,
}

impl Donations<'_> {
    fn union(&mut self, other: BTreeMap<NodeId, Span>) {
        for (k, v) in other {
            self.live.entry(k).or_insert(v);
        }
    }

    fn used(&mut self, x: NodeId, at: Span) {
        let Some(ds) = self.live.get(&x).copied() else { return };
        let name = self.r.binders.get(&x).cloned().unwrap_or_else(|| "this tensor".into());
        self.errs.entry((at.start, at.end)).or_insert_with(|| {
            Diagnostic::error(
                "E_DEVICE_DONATE_NOT_LAST_USE",
                self.source,
                ds,
                format!("`{name}` is donated to a kernel here, but it is used again later: the kernel may reuse a donated tensor's buffer for its outputs."),
            )
            .with_note(format!("`{name}` is used again at byte {} (or on a later loop iteration) before it is reassigned.", at.start))
            .with_hint(format!("Donate `{name}` only at its last use (`{name} = k(device::donate({name}), ...)`), or pass it without `device::donate`."))
        });
    }

    fn twice(&mut self, f: &mut dyn FnMut(&mut Self)) {
        let entry = self.live.clone();
        f(self);
        self.union(entry.clone());
        f(self);
        self.union(entry);
    }

    fn expr(&mut self, e: &Expr) {
        match &e.kind {
            ExprKind::Var(_) => {
                if let Some(x) = local_of(self.r, e) {
                    self.used(x, e.span);
                } else if is_donate(self.r, self.donate, e) {
                    // Not the callee of a one-argument call (handled below).
                    self.errs.entry((e.span.start, e.span.end)).or_insert_with(|| {
                        Diagnostic::error(
                            "E_DEVICE_VALUE",
                            self.source,
                            e.span,
                            "`device::donate` asserts that its argument is used for the last time at the call, so it can't be used as a value (stored, passed or called indirectly).",
                        )
                        .with_hint("Call it directly where the tensor is used for the last time: `x = k(device::donate(x), ...)`.")
                    });
                }
            }
            ExprKind::Call(f, args) if args.len() == 1 && is_donate(self.r, self.donate, f) => {
                self.expr(&args[0]);
                if let Some(x) = local_of(self.r, &args[0]) {
                    self.live.insert(x, e.span);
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
                let entry = self.live.clone();
                let mut joined = BTreeMap::new();
                for a in arms {
                    self.live = entry.clone();
                    if let Some(g) = &a.guard {
                        self.expr(g);
                    }
                    self.expr(&a.body);
                    joined.extend(std::mem::take(&mut self.live));
                }
                self.live = if arms.is_empty() { entry } else { joined };
            }
            ExprKind::For { iter, body, .. } => {
                self.expr(iter);
                self.twice(&mut |me| me.block(body));
            }
            ExprKind::While { cond, body } => self.twice(&mut |me| {
                me.expr(cond);
                me.block(body);
            }),
            ExprKind::Lambda(_, body) => {
                // Runs later (or never): uses inside it of a tensor donated
                // before are flagged; its own donations may not happen.
                let entry = self.live.clone();
                self.block(body);
                self.union(entry);
            }
            ExprKind::Handle(body, h) => {
                self.expr(body);
                let after = self.live.clone();
                if let Some((_, _, i)) = &h.state {
                    self.expr(i);
                }
                for c in &h.clauses {
                    self.live = after.clone();
                    self.expr(&c.body);
                    let l = std::mem::take(&mut self.live);
                    self.live = after.clone();
                    self.union(l);
                }
                if let Some((_, rb)) = &h.ret {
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
        for s in &b.stmts {
            match s {
                Stmt::Let { pat, value, .. } => {
                    self.expr(value);
                    for (id, _) in pat.binders() {
                        self.live.remove(&id);
                    }
                }
                Stmt::Var { id, value, .. } => {
                    self.expr(value);
                    self.live.remove(id);
                }
                Stmt::With { pat, expr: value, .. } => {
                    self.expr(value);
                    if let Some(p) = pat {
                        for (id, _) in p.binders() {
                            self.live.remove(&id);
                        }
                    }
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
                            self.used(*x, target.span);
                        }
                    }
                }
                Stmt::Fn(f) => {
                    let entry = self.live.clone();
                    self.block(&f.body);
                    self.live = entry;
                }
            }
        }
        if let Some(t) = &b.tail {
            self.expr(t);
        }
    }
}

/// The device part of test `d`'s hermetic cache key: the devices the code
/// it reaches opens. A test on the deterministic CPU oracle ("reference",
/// or a pin whose verified manifest declares `deterministic_cpu = true`;
/// never the unverified `ker.caps` target string) stays cacheable, its key
/// extended with `accel_abi_version=1` and each such device's digests; a
/// test that touches a live device (`true`) is an `itest`, never cached.
/// A trait method use is followed conservatively (v1.1-final H5): to every
/// impl's methods of that trait and to the trait's default bodies.
pub fn test_device_key(r: &Resolved, d: DefId, pins: &[DevicePin]) -> (Vec<String>, bool) {
    let g = r.graph_with_dispatch();
    let mut reach: BTreeSet<DefId> = BTreeSet::new();
    let mut work = vec![d];
    while let Some(x) = work.pop() {
        if !reach.insert(x) {
            continue;
        }
        work.extend(g.deps(x).iter().copied());
        // A trait method use depends on the trait's definition only (its
        // default bodies' calls are that definition's edges); dispatch may
        // run any impl of it.
        if let Some(t) = r.def(x).trait_id.filter(|_| r.def(x).kind == DefKind::Trait) {
            for im in r.impls.iter().filter(|im| im.trait_id == Some(t)) {
                work.extend(im.methods.iter().map(|(_, m)| *m));
            }
        }
    }
    let mut names: BTreeMap<String, ()> = BTreeMap::new();
    let mut on = |e: &Expr| {
        if let ExprKind::Call(f, args) = &e.kind {
            if device_builtin(r, f) == Some("open") {
                if let Some(Expr { kind: ExprKind::Str(n), .. }) = args.first() {
                    names.insert(n.clone(), ());
                }
            }
        }
    };
    for x in reach {
        if r.def(x).is_std {
            continue;
        }
        if let Some(body) = def_body(r, x) {
            visit_block(body, &mut on);
        } else if let (DefKind::Trait, ItemKind::Trait(t)) = (r.def(x).kind, &r.item(x).kind) {
            t.methods.iter().filter_map(|m| m.default_body.as_ref()).for_each(|b| visit_block(b, &mut on));
        }
    }
    if names.is_empty() {
        return (Vec::new(), false);
    }
    let mut key = vec![format!("accel_abi_version={}", crate::device::ACCEL_ABI_VERSION)];
    let mut live = false;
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
    for (_, source, body) in user_bodies(r) {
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
        each(body, &mut |s| stmts.push(s));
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
    }
    out
}
