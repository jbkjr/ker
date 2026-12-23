//! v0.8 `ker build --emit-stablehlo`: every `@kernel total fn` of a checked
//! program, traced to a [`DiffGraph`](crate::tensor::ad::DiffGraph) on the
//! reference evaluator and lowered to a validated StableHLO MLIR module.
//!
//! The kernels are lowered as extra roots (so a kernel `main` never calls
//! still exports), after the AD pass: a kernel that takes `ad::grad(loss)`
//! exports its gradient computation. Each kernel's tensors need static
//! shapes; scalar (`Float`, `F32`, `F16`, `BF16`, `Int`, `Bool`) parameters
//! and results are rank-0 tensors.

use std::collections::BTreeSet;

use crate::diag::Diagnostic;
use crate::driver::Checked;
use crate::resolve::{DefId, DefKind};
use crate::span::Span;
use crate::tensor::stablehlo::{emit_validated, ValidatedModule};

/// One exported kernel.
#[derive(Clone, Debug)]
pub struct KernelMlir {
    /// The kernel's source name (also the MLIR module name).
    pub name: String,
    pub source: crate::span::SourceId,
    pub span: Span,
    pub mlir: String,
    pub module: ValidatedModule,
}

/// The program's `@kernel` functions (user code only), in source order.
pub fn kernel_defs(c: &Checked) -> Vec<DefId> {
    kernel_defs_in(c, None)
}

/// rc2 (Neon H4): the `@kernel` functions of the modules in `scope` (the
/// root package of a package build; every user module when `None`).
pub fn kernel_defs_in(c: &Checked, scope: Option<&BTreeSet<usize>>) -> Vec<DefId> {
    let r = &c.resolved;
    r.defs
        .iter()
        .filter(|d| !d.is_std && d.kind == DefKind::Fn)
        .filter(|d| scope.is_none_or(|s| s.contains(&d.module)))
        .filter(|d| r.fn_decl(d.id).is_some_and(|f| f.attrs.iter().any(|a| a.kind == crate::ast::AttrKind::Kernel)))
        .map(|d| d.id)
        .collect()
}

/// A kernel's trace failure in kernel terms: the tracer reports it as a
/// differentiation failure, but a kernel export differentiates nothing
/// unless it calls `ad::`.
fn kernel_words(m: &str) -> String {
    m.replace("a differentiated function", "a kernel")
        .replace("cannot be differentiated", "cannot be exported")
        .replace("a differentiated value", "a kernel input")
        .replace("differentiated computation", "kernel computation")
        .replace("data-dependent control flow cannot be differentiated", "data-dependent control flow cannot be exported")
        .replace("which cannot be differentiated", "which cannot be exported")
}

/// Trace, emit and validate every `@kernel` of `c`.
pub fn emit_kernels(c: &Checked) -> Result<Vec<KernelMlir>, Vec<Diagnostic>> {
    emit_kernels_in(c, None)
}

/// [`emit_kernels`] for the kernels of the modules in `scope` (a package
/// build exports its own kernels, never its dependencies').
pub fn emit_kernels_in(c: &Checked, scope: Option<&BTreeSet<usize>>) -> Result<Vec<KernelMlir>, Vec<Diagnostic>> {
    let defs = kernel_defs_in(c, scope);
    if defs.is_empty() {
        return Ok(Vec::new());
    }
    let r = &c.resolved;
    // A generic kernel has no one StableHLO signature (`ker check` reports
    // it as `E_KERNEL_SIGNATURE`; refuse it here too).
    let generic: Vec<Diagnostic> = defs
        .iter()
        .filter(|d| c.typed.schemes.get(d).is_some_and(|sc| sc.kinds.iter().any(|k| *k != crate::types::Kind::EffectRow)))
        .map(|d| {
            let info = r.def(*d);
            Diagnostic::error("E_KERNEL_SIGNATURE", info.source, info.span, format!("`@kernel` `{}` cannot export to StableHLO: it is generic (a type or shape parameter), so it has no single signature.", info.name))
        })
        .collect();
    if !generic.is_empty() {
        return Err(generic);
    }
    let (prog, halves) = super::lower_program_halves(c, c.opts.release, c.opts.contracts_verify_proved, &defs)?;
    // Module names: the kernel's name, qualified by its module path when two
    // kernels share a name (`mod__fn`), so `module @name` never collides.
    let module_name = |d: DefId| -> String {
        let info = r.def(d);
        let clash = defs.iter().filter(|x| r.def(**x).name == info.name).count() > 1;
        let path = &r.modules[info.module].path;
        if clash {
            let m = if path.is_empty() { "main".to_string() } else { path.join("__") };
            format!("{}__{}", m, info.name)
        } else {
            info.name.clone()
        }
    };
    let mut out = Vec::new();
    let mut diags = Vec::new();
    for (i, d) in defs.iter().enumerate() {
        let info = r.def(*d);
        let fail = |code: &str, m: String| Diagnostic::error(code, info.source, info.span, format!("`@kernel` `{}` cannot export to StableHLO: {}", info.name, m));
        let Some(fid) = prog.exports.get(i).copied() else {
            diags.push(fail("E_STABLEHLO_UNSUPPORTED", "it was not lowered".into()));
            continue;
        };
        let f = &prog.functions[fid.0 as usize];
        // v1.1: `F16` / `BF16` scalar parameters and results keep their dtype.
        let fh = halves.get(&fid).cloned().unwrap_or_default();
        let trees: Result<Vec<_>, String> = f.params.iter().enumerate().map(|(k, (_, t))| super::ad_pass::kernel_tree_h(t, fh.param(k))).collect();
        let ret = super::ad_pass::kernel_tree_h(&f.ret, &fh.ret);
        let (args, ret) = match (trees, ret) {
            (Ok(a), Ok(r)) => (a, r),
            (Err(m), _) | (_, Err(m)) => {
                diags.push(fail("E_STABLEHLO_UNSUPPORTED", kernel_words(&m)));
                continue;
            }
        };
        let g = match crate::eval::trace::trace_call(&prog, fid, &info.name, &args, &ret) {
            Ok(g) => g,
            Err((code, m)) => {
                let code = if code.starts_with("E_AD_") { "E_STABLEHLO_UNSUPPORTED".to_string() } else { code };
                diags.push(fail(&code, kernel_words(&m)));
                continue;
            }
        };
        let mname = module_name(*d);
        match emit_validated(&g, &mname, "main") {
            Ok((mlir, module)) => out.push(KernelMlir { name: info.name.clone(), source: info.source, span: info.span, mlir, module }),
            Err(m) => {
                let code = if m.starts_with("E_KERNEL_STRICT_SUM") { "E_KERNEL_STRICT_SUM" } else { "E_STABLEHLO_UNSUPPORTED" };
                // The emitter prefixes its code; the diagnostic carries it.
                let m = m.strip_prefix(code).and_then(|r| r.strip_prefix(": ")).map(str::to_string).unwrap_or(m);
                diags.push(fail(code, kernel_words(&m)));
            }
        }
    }
    if diags.is_empty() {
        Ok(out)
    } else {
        Err(diags)
    }
}
