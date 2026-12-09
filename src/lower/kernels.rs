//! v0.8 `ker build --emit-stablehlo`: every `@kernel total fn` of a checked
//! program, traced to a [`DiffGraph`](crate::tensor::ad::DiffGraph) on the
//! reference evaluator and lowered to a validated StableHLO MLIR module.
//!
//! The kernels are lowered as extra roots (so a kernel `main` never calls
//! still exports), after the AD pass: a kernel that takes `ad::grad(loss)`
//! exports its gradient computation. Each kernel's tensors need static
//! shapes; `Float` / `F32` parameters and results are rank-0 tensors.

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
    let r = &c.resolved;
    r.defs
        .iter()
        .filter(|d| !d.is_std && d.kind == DefKind::Fn)
        .filter(|d| r.fn_decl(d.id).is_some_and(|f| f.attrs.iter().any(|a| a.kind == crate::ast::AttrKind::Kernel)))
        .map(|d| d.id)
        .collect()
}

/// Trace, emit and validate every `@kernel` of `c`.
pub fn emit_kernels(c: &Checked) -> Result<Vec<KernelMlir>, Vec<Diagnostic>> {
    let defs = kernel_defs(c);
    if defs.is_empty() {
        return Ok(Vec::new());
    }
    let prog = super::lower_program_rooted(c, c.opts.release, c.opts.contracts_verify_proved, &defs)?;
    let r = &c.resolved;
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
        let trees: Result<Vec<_>, String> = f.params.iter().map(|(_, t)| super::ad_pass::arg_tree(t)).collect();
        let ret = super::ad_pass::arg_tree(&f.ret);
        let (args, ret) = match (trees, ret) {
            (Ok(a), Ok(r)) => (a, r),
            (Err(m), _) | (_, Err(m)) => {
                diags.push(fail("E_STABLEHLO_UNSUPPORTED", m.replace("a differentiated function", "a kernel")));
                continue;
            }
        };
        let g = match crate::eval::trace::trace_call(&prog, fid, &info.name, &args, &ret) {
            Ok(g) => g,
            Err((code, m)) => {
                let code = if code.starts_with("E_AD_") { "E_STABLEHLO_UNSUPPORTED".to_string() } else { code };
                diags.push(fail(&code, m));
                continue;
            }
        };
        match emit_validated(&g, &info.name, "main") {
            Ok((mlir, module)) => out.push(KernelMlir { name: info.name.clone(), source: info.source, span: info.span, mlir, module }),
            Err(m) => {
                let code = if m.starts_with("E_KERNEL_STRICT_SUM") { "E_KERNEL_STRICT_SUM" } else { "E_STABLEHLO_UNSUPPORTED" };
                diags.push(fail(code, m));
            }
        }
    }
    if diags.is_empty() {
        Ok(out)
    } else {
        Err(diags)
    }
}
