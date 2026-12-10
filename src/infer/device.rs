//! v1.1 `std::device`: the checker types the device operations itself.
//!
//! `with gpu <- device::open("metal")` mints a session handle `Device[d]`
//! (the scoped capability `Device@d`, a fresh rigid `d` like `ReadDir@s`)
//! for the rest of the block. Device tensors carry the same `d`
//! (`DeviceTensor[T, S, d]`), so neither a handle, a device tensor nor a
//! closure performing `Device@d` can leave the scope (`E_DEVICE_ESCAPE`).
//! Opening needs `DeviceOpen` and may throw `DeviceError`; the session's
//! `finally` closes it, so the scope is a `OneShot` region.
//! `device::compile(gpu, k)` takes a statically named `@kernel` (or
//! `ad::grad` / `ad::value_and_grad` of a `total fn`) and returns a
//! callable over device tensors performing `{Device@d, Throw[DeviceError]}`.

use crate::ast::*;
use crate::resolve::*;
use crate::span::Span;
use crate::types::*;

use super::{EffCtx, Infer, Inst, PendingIrrefutable, Target};

/// How `device::compile` names its kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceKernelMode {
    /// A `@kernel` function itself.
    Kernel,
    /// `ad::grad(f)`.
    Grad,
    /// `ad::value_and_grad(f)`.
    ValueAndGrad,
}

/// The kernel a `device::compile` call compiles (keyed by the call's id).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceKernelRef {
    pub def: DefId,
    pub mode: DeviceKernelMode,
}

impl DeviceKernelRef {
    /// The kernel spec's name: its function's qualified name, prefixed by
    /// the transformation (`grad:loss`).
    pub fn key(&self, r: &Resolved) -> String {
        let q = &r.def(self.def).qualified;
        match self.mode {
            DeviceKernelMode::Kernel => q.clone(),
            DeviceKernelMode::Grad => format!("grad:{q}"),
            DeviceKernelMode::ValueAndGrad => format!("value_and_grad:{q}"),
        }
    }
}

impl<'r> Infer<'r> {
    /// The std capability effect `Device`.
    pub(super) fn device_effect(&self) -> Option<EffectId> {
        let r = self.r;
        r.effects.iter().find(|x| x.name == "Device" && x.is_cap && r.modules[x.module].is_std()).map(|x| x.id)
    }

    /// Whether `t` is a `DeviceTensor[T, S, d]`.
    pub(super) fn is_device_tensor(&self, t: &Ty) -> bool {
        matches!(t, Ty::Con(TyCon::Adt(id), _) if Some(*id) == self.std_type("DeviceTensor"))
    }

    fn device_tensor(&self, t: Ty, s: Ty, d: Ty) -> Ty {
        match self.std_type("DeviceTensor") {
            Some(id) => Ty::Con(TyCon::Adt(id), vec![t, s, d]),
            None => Ty::Error,
        }
    }

    /// `{Device@d, Throw[DeviceError] | tail}` (without `Throw` when
    /// `throws` is false).
    fn device_row(&self, dev: EffectId, d: &Ty, throws: bool, tail: Ty) -> Ty {
        let mut row = tail;
        if throws {
            if let (Some(label), Some(err)) = (self.throw_label(), self.std_type("DeviceError")) {
                row = Ty::RowExt(label, vec![Ty::Con(TyCon::Adt(err), vec![])], Box::new(row));
            }
        }
        Ty::RowExt(instanced_label(&self.r.effect(dev).label), vec![d.clone()], Box::new(row))
    }

    /// The row of opening a session: `{DeviceOpen, Throw[DeviceError] | row}`.
    fn device_open_row(&self, row: Ty) -> Ty {
        let r = self.r;
        let open = r.effects.iter().find(|x| x.name == "DeviceOpen" && r.modules[x.module].is_std()).map(|x| x.label.clone()).unwrap_or_else(|| "DeviceOpen".into());
        let mut out = Ty::RowExt(open, vec![], Box::new(row));
        if let (Some(label), Some(err)) = (self.throw_label(), self.std_type("DeviceError")) {
            out = Ty::RowExt(label, vec![Ty::Con(TyCon::Adt(err), vec![])], Box::new(out));
        }
        out
    }

    /// `E_DEVICE_NAME_DYNAMIC` unless the device name is a string literal
    /// (the name selects a pinned plugin at build time).
    fn device_name_literal(&mut self, name: &'r Expr) {
        if !matches!(name.kind, ExprKind::Str(_)) {
            let msg = "`device::open` needs the device name as a string literal (it selects a plugin pinned in `ker.caps` when the program is built), but this name is computed.";
            self.error("E_DEVICE_NAME_DYNAMIC", name.span, msg).hint = Some("Write the name literally: `device::open(\"metal\")` (or \"reference\" for the CPU oracle).".into());
        }
    }

    /// `E_DEVICE_ESCAPE` when the scope lets its session out: through its
    /// result, or by storing a handle, device tensor or device closure
    /// anywhere that outlives it (an outer `var`, an outer closure's
    /// parameter, an enclosing handler's operation). `n0` / `trail_mark`
    /// mark the type variables that existed before the scope was checked.
    /// Calling an outer closure inside the scope is no escape (FB-1): the
    /// call subsumes its open row into the scope's ambient row (so the row
    /// mentions `Device@d`), but those labels are the caller's, not the
    /// closure's, and don't count (`callsite_rows`).
    fn device_escape(&mut self, ret: &Ty, sk: &Ty, span: Span, n0: u32, trail_mark: usize) {
        let sks = std::slice::from_ref(sk);
        if self.mentions_skolems(ret, sks, true) {
            let msg = format!("A device session, a tensor on it, or a function running on it can't leave the `device::open` scope that opened it, but this scope returns `{}`.", self.show(&self.s.zonk(ret)));
            self.error("E_DEVICE_ESCAPE", span, msg).hint = Some("Copy results back with `device::to_host(gpu, t)` and return host tensors.".into());
        } else if self.skolems_escape(sks, ret, n0, trail_mark, true) {
            let msg = "A device session, a tensor on it, or a function running on it can't leave the `device::open` scope that opened it, but this scope stores one where it outlives the scope (in an outer `var`, or as an argument to an outer closure or effect handler).";
            self.error("E_DEVICE_ESCAPE", span, msg.to_string()).hint = Some("Keep device values inside the scope; copy results back with `device::to_host(gpu, t)` and store host tensors.".into());
        }
    }

    /// `device::open(name, fn(gpu) { ... })`.
    pub(super) fn device_open(&mut self, e: &'r Expr, callee: &'r Expr, b: BuiltinId, args: &[&'r Expr], expected: Option<&Ty>) -> Ty {
        let Some(dev) = self.device_effect() else { return Ty::Error };
        self.device_name_literal(args[0]);
        self.expr(args[0], Some(&Ty::string()));
        let sk = self.s.fresh_rigid("dev", Kind::Type);
        let cap = Ty::Con(TyCon::Cap(dev), vec![sk.clone()]);
        let ret = self.expected_or_fresh(expected);
        let row = self.s.fresh_erow();
        let cb = Ty::Fn(vec![cap], Box::new(ret.clone()), Box::new(self.device_row(dev, &sk, false, row.clone())));
        let n0 = self.s.var_count();
        let (was_trail, trail_mark) = self.s.trail_start();
        self.device_sites.push(Default::default());
        self.expr(args[1], Some(&cb));
        self.device_escape(&ret, &sk, e.span, n0, trail_mark);
        self.s.trail_end(was_trail);
        self.check_pred(&Pred::OneShot(row.clone()), e.span, self.source);
        let outer = self.device_open_row(row);
        let fty = Ty::Fn(vec![Ty::string(), cb], Box::new(ret.clone()), Box::new(outer.clone()));
        self.out.insts.insert(callee.id, Inst { target: Target::Value(ValueRef::Builtin(b)), ty: fty.clone() });
        self.out.expr_types.insert(callee.id, fty);
        self.end_device_sites();
        self.use_effects_at(&outer, e.span, "device::open", Some(e.id), true);
        ret
    }

    /// Close a device scope's first-use sites: pass them on to an enclosing
    /// device scope, and arm them as the blame for the opener's own effect
    /// check, minus the opener's own effects (`DeviceOpen`, `Throw`), which
    /// stay `device::open`'s.
    fn end_device_sites(&mut self) {
        let mut sites = self.device_sites.pop().unwrap_or_default();
        if let Some(parent) = self.device_sites.last_mut() {
            for (l, s) in &sites {
                parent.entry(l.clone()).or_insert_with(|| s.clone());
            }
        }
        for (l, _) in self.s.zonk(&self.device_open_row(Ty::RowEmpty)).row_parts().0 {
            sites.remove(&l);
        }
        self.effect_blame = Some(sites);
    }

    /// `with gpu <- device::open(name); rest`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn with_device_open(&mut self, expr: &'r Expr, callee: &'r Expr, bi: BuiltinId, name: &'r Expr, pat: Option<&'r Pat>, b: &'r Block, rest: usize, expected: Option<&Ty>) -> Ty {
        let Some(dev) = self.device_effect() else { return Ty::Error };
        self.device_name_literal(name);
        self.expr(name, Some(&Ty::string()));
        let sk = self.s.fresh_rigid("dev", Kind::Type);
        let cap = Ty::Con(TyCon::Cap(dev), vec![sk.clone()]);
        let ret = self.expected_or_fresh(expected);
        let row = self.s.fresh_erow();
        let lam_row = self.device_row(dev, &sk, false, row.clone());
        let n0 = self.s.var_count();
        let (was_trail, trail_mark) = self.s.trail_start();
        let saved = std::mem::replace(&mut self.ambient, lam_row.clone());
        self.device_sites.push(Default::default());
        self.ctx.push(EffCtx::Lambda);
        let mark = self.scope.len();
        if let Some(p) = pat {
            self.pat(p, &cap);
            if !p.is_irrefutable_syntax() {
                self.irrefutable.push(PendingIrrefutable { pat: p, ty: cap.clone(), ambient: self.ambient.clone(), ctx: self.ctx.last().cloned(), source: self.source, div: self.div_ctx(), what: "`with` binding" });
            }
        }
        self.block_from(b, rest, Some(&ret));
        self.scope.truncate(mark);
        self.ctx.pop();
        self.ambient = saved;
        self.device_escape(&ret, &sk, expr.span, n0, trail_mark);
        self.s.trail_end(was_trail);
        self.check_pred(&Pred::OneShot(row.clone()), expr.span, self.source);
        let cb = Ty::Fn(vec![cap], Box::new(ret.clone()), Box::new(lam_row));
        let outer = self.device_open_row(row);
        let fty = Ty::Fn(vec![Ty::string(), cb.clone()], Box::new(ret.clone()), Box::new(outer.clone()));
        self.out.insts.insert(callee.id, Inst { target: Target::Value(ValueRef::Builtin(bi)), ty: fty.clone() });
        self.out.expr_types.insert(callee.id, fty);
        self.end_device_sites();
        self.use_effects_at(&outer, expr.span, "device::open", Some(expr.id), true);
        self.out.with_info.insert(expr.id, (cb, ret.clone()));
        self.out.expr_types.insert(expr.id, ret.clone());
        ret
    }

    /// The session `d` of a `Device[d]` argument.
    fn device_session(&mut self, dev: EffectId, gpu: &'r Expr) -> (Ty, Ty) {
        let d = self.s.fresh_ty();
        let want = Ty::Con(TyCon::Cap(dev), vec![d.clone()]);
        let t = self.expr(gpu, Some(&want));
        (self.s.zonk(&d), t)
    }

    /// `device::compile` / `to_device` / `to_host` / `sync` / `info`.
    pub(super) fn device_call(&mut self, e: &'r Expr, callee: &'r Expr, b: BuiltinId, args: &[&'r Expr], expected: Option<&Ty>) -> Ty {
        let r = self.r;
        let name = r.builtins[b.index()].name;
        if name == "open" {
            return self.device_open(e, callee, b, args, expected);
        }
        let Some(dev) = self.device_effect() else { return Ty::Error };
        let (d, gpu_ty) = self.device_session(dev, args[0]);
        let (params, ret, row) = match name {
            "to_device" => {
                let (t, s) = (self.s.fresh_ty(), self.s.fresh_ty());
                let host = Ty::Con(TyCon::Tensor, vec![t.clone(), s.clone()]);
                let at = self.expr(args[1], Some(&host));
                (vec![gpu_ty, at], self.device_tensor(t, s, d.clone()), self.device_row(dev, &d, true, Ty::RowEmpty))
            }
            "to_host" => {
                let (t, s) = (self.s.fresh_ty(), self.s.fresh_ty());
                let dt = self.device_tensor(t.clone(), s.clone(), d.clone());
                let at = self.expr(args[1], Some(&dt));
                (vec![gpu_ty, at], Ty::Con(TyCon::Tensor, vec![t, s]), self.device_row(dev, &d, true, Ty::RowEmpty))
            }
            "sync" => (vec![gpu_ty], Ty::unit(), self.device_row(dev, &d, true, Ty::RowEmpty)),
            "info" => (vec![gpu_ty], Ty::string(), self.device_row(dev, &d, false, Ty::RowEmpty)),
            _ => {
                // `compile`
                let kref = self.device_kernel_ref(args[1]);
                let kt = self.expr(args[1], None);
                let kt = self.s.zonk(&kt);
                let callable = match &kt {
                    Ty::Fn(ps, kr, _) => {
                        let dps: Option<Vec<Ty>> = ps.iter().map(|p| self.device_side(p, &d)).collect();
                        match (dps, self.device_side(kr, &d)) {
                            (Some(dps), Some(dr)) => Some(Ty::Fn(dps, Box::new(dr), Box::new(self.device_row(dev, &d, true, Ty::RowEmpty)))),
                            _ => None,
                        }
                    }
                    _ => None,
                };
                let callable = match callable {
                    Some(c) => {
                        if let Some(k) = kref {
                            self.out.device_kernels.insert(callee.id, k);
                        }
                        c
                    }
                    None => {
                        if kref.is_some() && !matches!(kt, Ty::Error) {
                            let msg = format!("`device::compile` runs kernels over tensors and scalars, but this kernel has the type `{}`.", self.show(&kt));
                            self.error("E_DEVICE_KERNEL_VALUE", args[1].span, msg).hint = Some("Give the kernel tensor (or `Float` / `F32` / `F16` / `BF16` / `Int` scalar) parameters and results, or a tuple of them.".into());
                        }
                        Ty::Error
                    }
                };
                (vec![gpu_ty, kt], callable, self.device_row(dev, &d, true, Ty::RowEmpty))
            }
        };
        let fty = Ty::Fn(params, Box::new(ret.clone()), Box::new(row.clone()));
        self.out.insts.insert(callee.id, Inst { target: Target::Value(ValueRef::Builtin(b)), ty: fty.clone() });
        self.out.expr_types.insert(callee.id, fty);
        self.use_effects_at(&row, e.span, &format!("device::{name}"), Some(e.id), true);
        ret
    }

    /// A kernel's parameter or result type on the device: a tensor becomes
    /// a `DeviceTensor` of the session, a scalar a rank-0 one, a tuple its
    /// components'.
    fn device_side(&self, t: &Ty, d: &Ty) -> Option<Ty> {
        match self.s.zonk(t) {
            Ty::Con(TyCon::Tensor, a) if a.len() == 2 => Some(self.device_tensor(a[0].clone(), a[1].clone(), d.clone())),
            s @ Ty::Con(TyCon::Float | TyCon::F32 | TyCon::F16 | TyCon::BF16 | TyCon::Int | TyCon::Bool, _) => Some(self.device_tensor(s, Ty::unit(), d.clone())),
            Ty::Tuple(ts) if !ts.is_empty() => ts.iter().map(|x| self.device_side(x, d)).collect::<Option<Vec<_>>>().map(Ty::Tuple),
            _ => None,
        }
    }

    /// The kernel `device::compile` names: a `@kernel` function, or
    /// `ad::grad(f)` / `ad::value_and_grad(f)` of a `total fn` (reported as
    /// `E_DEVICE_KERNEL_VALUE` otherwise: the compiler must see the kernel
    /// to export it to StableHLO when the program is built).
    fn device_kernel_ref(&mut self, k: &'r Expr) -> Option<DeviceKernelRef> {
        let r = self.r;
        let def_of = |x: &Expr| match (&x.kind, r.res.get(&x.id)) {
            (ExprKind::Var(_), Some(Res::Value(ValueRef::Def(d)))) if r.def(*d).kind == DefKind::Fn => Some(*d),
            _ => None,
        };
        let generic = |d: DefId, me: &Self| me.out.schemes.get(&d).is_some_and(|sc| sc.kinds.iter().any(|k| !k.is_row()));
        let found = match &k.kind {
            ExprKind::Var(_) => def_of(k).filter(|d| r.fn_decl(*d).is_some_and(|f| f.attrs.iter().any(|a| a.kind == AttrKind::Kernel))).map(|def| DeviceKernelRef { def, mode: DeviceKernelMode::Kernel }),
            ExprKind::Call(f, a) if a.len() == 1 => match r.res.get(&f.id) {
                Some(Res::Value(ValueRef::Builtin(bi))) if r.builtins[bi.index()].module == Some("ad") => {
                    let mode = match r.builtins[bi.index()].name {
                        "grad" => Some(DeviceKernelMode::Grad),
                        "value_and_grad" => Some(DeviceKernelMode::ValueAndGrad),
                        _ => None,
                    };
                    match (mode, def_of(&a[0])) {
                        (Some(mode), Some(def)) if r.fn_decl(def).is_some_and(|f| f.is_total) => Some(DeviceKernelRef { def, mode }),
                        _ => None,
                    }
                }
                _ => None,
            },
            _ => None,
        };
        match found {
            Some(k) if !generic(k.def, self) => Some(k),
            Some(kr) => {
                let msg = format!("`device::compile` needs a kernel with one signature, but `{}` is generic.", r.def(kr.def).name);
                self.error("E_DEVICE_KERNEL_VALUE", k.span, msg).hint = Some("Compile a non-generic `@kernel` (wrap the generic function in one).".into());
                None
            }
            None => {
                let msg = "`device::compile` needs a statically named `@kernel` function, or `ad::grad(f)` / `ad::value_and_grad(f)` of a `total fn`, but this kernel is a computed value.";
                self.error("E_DEVICE_KERNEL_VALUE", k.span, msg).hint = Some("Name the kernel directly: `device::compile(gpu, step)` with `@kernel total fn step(...)`.".into());
                None
            }
        }
    }

    /// A first-class use of a `device::` operation (`let f = device::open`).
    pub(super) fn device_value(&mut self, e: &'r Expr, name: &str) {
        let msg = format!("`device::{name}` is checked specially (its session handle and scoped effect have no surface type), so it can't be used as a value (stored, passed or called indirectly, or called with the wrong number of arguments).");
        self.error("E_DEVICE_VALUE", e.span, msg).hint = Some(format!("Call it directly: `device::{name}(...)`."));
    }
}
