//! v1.1 `std::device` lowering.
//!
//! The checker types the `device::` operations itself; here each becomes a
//! call of its prelude helper (`prim__device_session`, `_upload`, ...) over
//! the status-returning `prim::device_*` primitives. A session handle is an
//! `Int`; a `DeviceTensor` is a reference-counted value (natively a
//! `KtDevBox` runtime object, see `lower_mir`), so its device buffer is
//! released at its last use like any other value, and its session releases
//! whatever is still alive when it closes. `device::donate` is the identity:
//! a kernel run hands an input to the device (which may reuse its buffer)
//! exactly when no other value refers to it.
//!
//! `device::compile(gpu, k)` registers `k` with the evaluator
//! (`prim::device_kernel(k, key)`), compiles the kernel spec `key` on the
//! session, and returns a synthesized closure over (session, program) that
//! moves its device-tensor arguments into an input array, runs the program
//! and repacks the outputs. After the AD pass, [`bake_kernels`] traces each
//! compiled kernel's function (the `@kernel` itself or its derivative) and
//! emits its StableHLO (`Program::device`).

use std::collections::{HashMap, HashSet};

use crate::core_ir::*;
use crate::device::{alias_pairs, DeviceKernelSpec};
use crate::diag::Diagnostic;
use crate::resolve::BuiltinId;
use crate::span::{SourceId, Span};
use crate::types::{Ty, TyCon};

use super::{wrap, Binds, FnCx, Lowerer};

impl<'r> Lowerer<'r> {
    /// `{Throw[DeviceError]}` (the row of the helpers that may fail).
    fn device_throw_row(&self) -> Ty {
        let r = self.r;
        let label = r.effects.iter().find(|ef| ef.name == "Throw" && r.modules[ef.module].is_std()).map(|ef| ef.label.clone());
        match (label, self.std_tid("DeviceError")) {
            (Some(l), Some(err)) => Ty::RowExt(l, vec![Ty::Con(TyCon::Adt(err), vec![])], Box::new(Ty::RowEmpty)),
            _ => Ty::RowEmpty,
        }
    }

    /// A `device::` call (the checker recorded its instantiation `inst`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn device_call(&mut self, cx: &mut FnCx, callee: &crate::ast::Expr, bi: BuiltinId, inst: &Ty, args: Vec<Atom>, span: Span, b: &mut Binds) -> Atom {
        let r = self.r;
        let name = r.builtins[bi.index()].name;
        let fty = self.conc(cx, inst);
        let Ty::Fn(ps, rt, row) = &fty else { return Atom::Unit };
        let throws = self.device_throw_row();
        let int = Ty::Con(TyCon::Int, vec![]);
        match name {
            "open" => {
                let Some(Ty::Fn(_, cr, crow)) = ps.get(1) else { return Atom::Unit };
                let body = Ty::Fn(vec![int], cr.clone(), crow.clone());
                let f = Ty::Fn(vec![Ty::string(), body], rt.clone(), row.clone());
                self.std_call(cx, "prim__device_session", f, args, b)
            }
            "to_device" => {
                let f = Ty::Fn(vec![int, ps[1].clone()], rt.clone(), Box::new(throws));
                self.std_call(cx, "prim__device_upload", f, args, b)
            }
            "to_host" => {
                let f = Ty::Fn(vec![int, ps[1].clone()], rt.clone(), Box::new(throws));
                self.std_call(cx, "prim__device_download", f, args, b)
            }
            "sync" => self.std_call(cx, "prim__device_sync", Ty::Fn(vec![int], Box::new(Ty::unit()), Box::new(throws)), args, b),
            "info" => self.std_call(cx, "prim__device_info", Ty::Fn(vec![int], Box::new(Ty::string()), Box::new(Ty::RowEmpty)), args, b),
            _ => self.device_compile(cx, callee, &ps[1], rt, args, span, b),
        }
    }

    /// `device::compile(gpu, k)`: the callable over device tensors.
    #[allow(clippy::too_many_arguments)]
    fn device_compile(&mut self, cx: &mut FnCx, callee: &crate::ast::Expr, kty: &Ty, callable: &Ty, args: Vec<Atom>, span: Span, b: &mut Binds) -> Atom {
        let key = self.t.device_kernels.get(&callee.id).map(|k| k.key(self.r)).unwrap_or_default();
        let throws = self.device_throw_row();
        let int = Ty::Con(TyCon::Int, vec![]);
        let kid = self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::DeviceKernel, args: vec![args[1].clone(), Atom::Str(key.clone())], arg_types: vec![self.ir(kty), IrType::String] }, IrType::Int, b);
        let cf = Ty::Fn(vec![int.clone(), Ty::string(), int.clone()], Box::new(int.clone()), Box::new(throws.clone()));
        let prog = self.std_call(cx, "prim__device_compile", cf, vec![args[0].clone(), Atom::Str(key), kid], b);
        let Ty::Fn(dps, dr, _) = callable else { return Atom::Unit };
        // The callable: captures (session, program), the kernel's device-side
        // parameters.
        let fid = self.alloc_fn();
        let name = self.child_name(&cx.name, "device_kernel");
        let mut child = FnCx {
            name: name.clone(),
            def: cx.def,
            source: cx.source,
            next: 0,
            env: HashMap::new(),
            mono: cx.mono.clone(),
            measure: None,
            fn_keys: Vec::new(),
            vars: HashSet::new(),
            loops: Vec::new(),
            ret_loop: None,
            escape: None,
            cell_keys: Vec::new(),
        };
        let (h, p) = (child.fresh(), child.fresh());
        let params: Vec<(LocalId, IrType)> = dps.iter().map(|t| (child.fresh(), self.ir(t))).collect();
        let mut bb = Vec::new();
        let mut ins = Vec::new();
        for ((l, _), t) in params.iter().zip(dps.iter()) {
            self.device_inputs(&mut child, Atom::Local(*l), t, &mut ins, &mut bb);
        }
        // The inputs travel as one array of device tensors (their element
        // and shape types are phantom, so any instantiation stands for all).
        let slot = self.device_slot_ty();
        let slots = Ty::Con(TyCon::Array, vec![slot]);
        let arr = self.bind_rhs(&mut child, IrRhs::ArrayLit(ins), self.ir(&slots), &mut bb);
        let rf = Ty::Fn(vec![int.clone(), int, slots.clone()], Box::new(slots), Box::new(throws));
        let outs = self.std_call(&mut child, "prim__device_run", rf, vec![Atom::Local(h), Atom::Local(p), arr], &mut bb);
        let mut next = 0i64;
        let res = self.device_outputs(&mut child, &outs, dr, &mut next, &mut bb);
        let ret = self.ir(dr);
        let origin = Some(self.r.def(cx.def).qualified.clone());
        let fty_ir = IrType::Fn(params.iter().map(|(_, t)| t.clone()).collect(), Box::new(ret.clone()));
        self.set_fn(fid, name, origin, FnKind::Lambda, vec![(h, IrType::Int), (p, IrType::Int)], params, ret, wrap(bb, IrExpr::Atom(res)), &child, span);
        self.bind_rhs(cx, IrRhs::MakeClosure { func: fid, captures: vec![args[0].clone(), prog] }, fty_ir, b)
    }

    /// `DeviceTensor[Unit, Unit, Unit]`: the element type of a kernel run's
    /// input and output arrays (a device tensor's type arguments are
    /// phantom, so one instantiation carries them all).
    fn device_slot_ty(&self) -> Ty {
        match self.std_tid("DeviceTensor") {
            Some(t) => Ty::Con(TyCon::Adt(t), vec![Ty::unit(), Ty::unit(), Ty::unit()]),
            None => Ty::unit(),
        }
    }

    /// Push the device tensors in `x` (of type `t`), in order.
    fn device_inputs(&mut self, cx: &mut FnCx, x: Atom, t: &Ty, ins: &mut Vec<Atom>, b: &mut Binds) {
        match t {
            Ty::Tuple(ts) => {
                for (i, et) in ts.iter().enumerate() {
                    let e = self.bind_rhs(cx, IrRhs::FieldGet { base: x.clone(), field: Field::Index(i as u32) }, self.ir(et), b);
                    self.device_inputs(cx, e, et, ins, b);
                }
            }
            _ => ins.push(x),
        }
    }

    /// The kernel's result (of type `t`) from its output tensors `outs`.
    fn device_outputs(&mut self, cx: &mut FnCx, outs: &Atom, t: &Ty, next: &mut i64, b: &mut Binds) -> Atom {
        match t {
            Ty::Tuple(ts) => {
                let parts: Vec<Atom> = ts.iter().map(|et| self.device_outputs(cx, outs, et, next, b)).collect();
                self.bind_rhs(cx, IrRhs::Tuple(parts), self.ir(t), b)
            }
            _ => {
                let slots = self.ir(&Ty::Con(TyCon::Array, vec![self.device_slot_ty()]));
                let x = self.bind_rhs(cx, IrRhs::Builtin { op: BuiltinOp::ArrayGet, args: vec![outs.clone(), Atom::Int(*next)], arg_types: vec![slots, IrType::Int] }, self.ir(t), b);
                *next += 1;
                x
            }
        }
    }
}

/// The let-bound right-hand sides of a function body, by local.
fn lets(e: &IrExpr, out: &mut HashMap<LocalId, IrRhs>) {
    match e {
        IrExpr::Let { var, rhs, body, .. } => {
            lets_rhs(rhs, out);
            out.insert(*var, rhs.clone());
            lets(body, out);
        }
        IrExpr::Switch { arms, default, .. } => {
            arms.iter().for_each(|a| lets(&a.body, out));
            if let Some(d) = default {
                lets(d, out);
            }
        }
        _ => {}
    }
}

fn lets_rhs(r: &IrRhs, out: &mut HashMap<LocalId, IrRhs>) {
    match r {
        IrRhs::Expr(e) | IrRhs::Loop { body: e, .. } => lets(e, out),
        IrRhs::Mask { body, .. } | IrRhs::Dup { body, .. } => lets_rhs(body, out),
        _ => {}
    }
}

/// Every `prim::device_kernel(k, key)` of the program: key → kernel
/// function, with the function the site is in.
pub(super) fn kernel_sites(prog: &Program) -> Vec<(String, Option<FnId>, FnId)> {
    let mut out: Vec<(String, Option<FnId>, FnId)> = Vec::new();
    for f in &prog.functions {
        let mut m = HashMap::new();
        lets(&f.body, &mut m);
        for rhs in m.values() {
            let IrRhs::Builtin { op: BuiltinOp::DeviceKernel, args, .. } = rhs else { continue };
            let [k, Atom::Str(key)] = args.as_slice() else { continue };
            let kf = match k {
                Atom::Local(l) => match m.get(l) {
                    Some(IrRhs::MakeClosure { func, captures }) if captures.is_empty() => Some(*func),
                    _ => None,
                },
                _ => None,
            };
            if !out.iter().any(|(k2, _, _)| k2 == key) {
                out.push((key.clone(), kf, f.id));
            }
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// Trace, emit and validate the StableHLO of every compiled kernel (plus any
/// extra entry-module `@kernel` functions baked for `--shared` bindgen).
#[allow(dead_code)]
pub(super) fn bake_kernels(prog: &Program, halves: &super::ad_pass::HalfTable) -> (Vec<DeviceKernelSpec>, Vec<Diagnostic>) {
    bake_kernels_with(prog, halves, &[])
}

pub(super) fn bake_kernels_with(prog: &Program, halves: &super::ad_pass::HalfTable, extra: &[(String, FnId)]) -> (Vec<DeviceKernelSpec>, Vec<Diagnostic>) {
    let mut specs = Vec::new();
    let mut diags = Vec::new();
    let mut sites = kernel_sites(prog);
    for (key, kf) in extra {
        if !sites.iter().any(|(k2, _, _)| k2 == key) {
            sites.push((key.clone(), Some(*kf), *kf));
        }
    }
    sites.sort_by(|a, b| a.0.cmp(&b.0));
    for (key, kf, site) in sites {
        let at = &prog.functions[site.index()];
        let fail = |code: &str, m: String| Diagnostic::error(code, SourceId(at.source), at.span, format!("`device::compile` cannot compile the kernel `{}`: {}", key, m));
        let Some(kf) = kf else {
            diags.push(fail("E_DEVICE_KERNEL_VALUE", "its function is not statically known".into()));
            continue;
        };
        let f = &prog.functions[kf.index()];
        let fh = halves.get(&kf).cloned().unwrap_or_default();
        let trees: Result<Vec<_>, String> = f.params.iter().enumerate().map(|(i, (_, t))| super::ad_pass::kernel_tree_h(t, fh.param(i))).collect();
        let (args, ret) = match (trees, super::ad_pass::kernel_tree_h(&f.ret, &fh.ret)) {
            (Ok(a), Ok(r)) => (a, r),
            (Err(m), _) | (_, Err(m)) => {
                diags.push(fail("E_STABLEHLO_UNSUPPORTED", m));
                continue;
            }
        };
        let g = match crate::eval::trace::trace_call(prog, kf, &key, &args, &ret) {
            Ok(g) => g,
            Err((code, m)) => {
                let code = if code.starts_with("E_AD_") && !key.contains(':') { "E_STABLEHLO_UNSUPPORTED".to_string() } else { code };
                diags.push(fail(&code, m));
                continue;
            }
        };
        let module = key.replace([':', '.'], "_");
        let (mlir, vm) = match crate::tensor::stablehlo::emit_validated(&g, &module, "main") {
            Ok(x) => x,
            Err(m) => {
                diags.push(fail("E_STABLEHLO_UNSUPPORTED", m));
                continue;
            }
        };
        let mut ins = Vec::new();
        args.iter().for_each(|a| a.leaves(&mut ins));
        let mut outs = Vec::new();
        ret.leaves(&mut outs);
        let inputs: Vec<_> = ins.into_iter().map(|(d, s, _)| (d, s)).collect();
        let outputs: Vec<_> = outs.into_iter().map(|(d, s, _)| (d, s)).collect();
        let has_guard = vm.result_types.len() == outputs.len() + 1 && vm.result_types.last().is_some_and(|t| t == "tensor<i1>");
        let aliases = alias_pairs(&inputs, &outputs);
        let module_dtypes = vm.elems.iter().filter_map(|e| elem_dtype(e)).collect();
        let ops = vm.op_counts.keys().map(|o| o.strip_prefix("stablehlo.").unwrap_or(o).to_string()).collect();
        specs.push(DeviceKernelSpec {
            key,
            sha256: crate::sha256::sha256_hex(mlir.as_bytes()),
            mlir,
            inputs,
            outputs,
            has_guard,
            guarded_ops: vm.guarded_gathers + vm.guarded_scatters,
            aliases,
            module_dtypes,
            ops,
        });
    }
    (specs, diags)
}

/// The dtype of a StableHLO element type.
fn elem_dtype(e: &str) -> Option<crate::tensor::DType> {
    use crate::tensor::DType;
    Some(match e {
        "f64" => DType::F64,
        "f32" => DType::F32,
        "f16" => DType::F16,
        "bf16" => DType::BF16,
        "i64" => DType::I64,
        "i32" => DType::I32,
        "i1" => DType::Bool,
        _ => return None,
    })
}

/// Whether the program calls any `prim::device_*` primitive.
pub(super) fn uses_device(prog: &Program) -> bool {
    prog.functions.iter().any(|f| {
        let mut m = HashMap::new();
        lets(&f.body, &mut m);
        m.values().any(|r| matches!(r, IrRhs::Builtin { op, .. } if op.is_device()))
    })
}
