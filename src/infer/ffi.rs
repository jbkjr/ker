//! v1.2 Wave 3: the signature of an `extern "C"` function.
//!
//! An extern has no body to check: its Ker type comes from its annotations
//! and its C ABI from [`crate::ffi`]. `out x: Bytes` takes the buffer's
//! capacity (`Int`) and adds the filled `Bytes` to the result (at most one
//! `out` parameter). Its row is always `{Foreign, Diverge}`; inside a
//! verified `trusted pure` wrapper (`crate::ffi::prepare`), and only there,
//! the wrapper's own calls of its certified extern perform neither
//! ([`Infer::certified_call`]), so the certificate never absorbs `Foreign`
//! from anything else the wrapper's body runs (a callback, say).

use std::collections::HashMap;

use crate::ast::*;
use crate::ffi::{ExternSig, FfiParam, FfiRet, FfiScalar, ForeignTy};
use crate::resolve::*;
use crate::types::*;

use super::{Infer, Mode, SigInfo};

/// The effect every extern performs.
pub(super) const FOREIGN: &str = "Foreign";

impl<'r> Infer<'r> {
    /// Whether `t` is a foreign handle type.
    pub(super) fn is_foreign_handle(&self, t: &Ty) -> bool {
        matches!(t, Ty::Con(TyCon::Adt(id), _) if self.r.ty(*id).foreign.is_some())
    }

    fn foreign_ty(&self, id: TypeId) -> Option<ForeignTy> {
        crate::ffi::foreign_ty(self.r, self.r.ty(id))
    }

    fn ffi_param(&self, t: &Ty) -> Result<FfiParam, String> {
        match t {
            Ty::Con(c, args) if args.is_empty() => {
                if let Some(s) = FfiScalar::of_tycon(c) {
                    return Ok(FfiParam::Scalar(s));
                }
                match c {
                    TyCon::String => Ok(FfiParam::Str),
                    TyCon::Bytes => Ok(FfiParam::Bytes),
                    TyCon::Adt(id) => self.foreign_ty(*id).map(FfiParam::Handle).ok_or_else(|| self.why_not(t)),
                    _ => Err(self.why_not(t)),
                }
            }
            _ => Err(self.why_not(t)),
        }
    }

    fn ffi_ret(&self, t: &Ty) -> Result<FfiRet, String> {
        match t {
            Ty::Con(TyCon::Unit, _) => Ok(FfiRet::Unit),
            Ty::Con(c, args) if args.is_empty() && FfiScalar::of_tycon(c).is_some() => Ok(FfiRet::Scalar(FfiScalar::of_tycon(c).unwrap())),
            Ty::Con(TyCon::Adt(id), args) if args.is_empty() && self.r.ty(*id).foreign.is_some() => Ok(FfiRet::Handle(self.foreign_ty(*id).unwrap())),
            Ty::Con(TyCon::Adt(id), args) if Some(*id) == self.std_type("Option") && args.len() == 1 => match &args[0] {
                Ty::Con(TyCon::Adt(h), a) if a.is_empty() && self.r.ty(*h).foreign.is_some() => Ok(FfiRet::OptHandle(self.foreign_ty(*h).unwrap())),
                _ => Err("only `Option[T]` of a foreign handle type `T` can be returned (C returns NULL for `None`)".into()),
            },
            Ty::Con(TyCon::String | TyCon::Bytes, _) => {
                Err("a foreign function cannot return `String` or `Bytes` (C would own the memory); take an `out buf: Bytes` parameter instead".into())
            }
            _ => Err(self.why_not(t)),
        }
    }

    fn why_not(&self, t: &Ty) -> String {
        let shown = self.show(t);
        let what = match t {
            Ty::Fn(..) => "a function (callbacks cannot cross the C ABI)",
            Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) => "a type variable (an extern cannot be generic)",
            Ty::Tuple(_) | Ty::Record(_) => "an aggregate (structs, tuples and records cannot cross the C ABI)",
            Ty::Con(TyCon::Adt(_), _) => "a data type (structs and enums cannot cross the C ABI; declare a handle `type T drop f`)",
            Ty::Con(TyCon::Tensor, _) => "a tensor",
            Ty::Con(TyCon::Array, _) => "an array (pass `Bytes`)",
            Ty::Con(TyCon::Unit, _) => "`Unit` (only a result may be `Unit`)",
            _ => "not a C ABI type",
        };
        format!("`{}` is {}", shown, what)
    }

    /// A direct call of extern `d` (callee expression `id`) inside the verified
    /// `trusted pure` wrapper that certifies it performs neither `Foreign`
    /// nor `Diverge` (the review vouches for exactly that call), and records
    /// `id` in [`Typed::certified_calls`] regardless of whether loop labels
    /// are on. When the certificate does not mark `thread_safe = true`, the
    /// call retains `Foreign~unsync` so a closure inside the wrapper cannot
    /// smuggle it across a thread boundary. Everywhere else, and when the
    /// extern is taken as a first-class value, the row is unchanged.
    pub(super) fn certified_call(&mut self, id: NodeId, d: DefId, ty: Ty) -> Ty {
        let Some(w) = self.def else { return ty };
        let Some(cert) = self.r.foreign.trusted.get(&w).filter(|c| c.extern_def == d) else {
            return ty;
        };
        match ty {
            Ty::Fn(p, ret, row) => {
                self.out.certified_calls.insert(id);
                let (labels, tail) = self.s.zonk(&row).row_parts();
                let mut kept: Vec<(String, Vec<Ty>)> = labels.into_iter().filter(|(l, _)| l != FOREIGN && l != DIVERGE).collect();
                let extern_sync = cert.thread_safe && self.r.foreign.certified.get(&cert.extern_def).copied() == Some(true);
                if !extern_sync && !kept.iter().any(|(l, _)| l == FOREIGN_UNSYNC) {
                    kept.push((FOREIGN_UNSYNC.into(), vec![]));
                }
                Ty::Fn(p, ret, Box::new(Ty::row(kept, tail)))
            }
            other => other,
        }
    }

    /// The type and C ABI of extern `d` (no body is checked).
    pub(super) fn prepare_extern(&mut self, d: DefId, f: &'r FnDecl) {
        let r = self.r;
        let m = self.module;
        let mut scope: HashMap<String, Ty> = HashMap::new();
        let mut ok = true;
        let mut params: Vec<Ty> = Vec::new();
        let mut ffi_params: Vec<FfiParam> = Vec::new();
        let mut outs = 0usize;
        for p in &f.params {
            let t = match &p.ty {
                Some(te) => self.texpr_in(te, m, &mut scope, Mode::Rigid, Some(super::WrittenKey::Param(p.id))),
                None => Ty::Error,
            };
            if p.out {
                // Wave 6A (A1): the filled buffer is the one `Bytes` added to
                // the result, so a second `out` would be silently dropped.
                outs += 1;
                if outs > 1 {
                    let msg = format!("extern \"C\" functions support at most one `out` parameter, but `{}` declares `out {}` as well.", f.name, p.name);
                    self.error("E_EXTERN_TYPE", p.span, msg).hint = Some("Split the C function, or return the second buffer through a foreign handle.".into());
                    ok = false;
                }
                if t != Ty::Con(TyCon::Bytes, vec![]) && t != Ty::Error {
                    let msg = format!("An `out` parameter is a `Bytes` buffer C fills, not `{}`.", self.show(&t));
                    self.error("E_EXTERN_TYPE", p.span, msg);
                    ok = false;
                }
                params.push(Ty::int());
                ffi_params.push(FfiParam::OutBytes);
                continue;
            }
            match self.ffi_param(&t) {
                Ok(fp) => ffi_params.push(fp),
                Err(why) => {
                    if t != Ty::Error {
                        let msg = format!("The parameter `{}` of the foreign function `{}` cannot cross the C ABI: {}.", p.name, f.name, why);
                        self.error("E_EXTERN_TYPE", p.span, msg).hint =
                            Some("Extern parameters are `Int`, `I8`..`U64`, `Bool`, `Float`, `F32`, `String`, `Bytes`, `out x: Bytes` or a foreign handle type.".into());
                    }
                    ok = false;
                }
            }
            params.push(t);
        }
        let ret_ty = match &f.ret {
            Some(te) => self.texpr_in(te, m, &mut scope, Mode::Rigid, Some(super::WrittenKey::FnRet(f.id))),
            None => Ty::unit(),
        };
        let ffi_ret = match self.ffi_ret(&ret_ty) {
            Ok(x) => Some(x),
            Err(why) => {
                if ret_ty != Ty::Error {
                    let span = f.ret.as_ref().map(|t| t.span()).unwrap_or(f.name_span);
                    let msg = format!("The result of the foreign function `{}` cannot cross the C ABI: {}.", f.name, why);
                    self.error("E_EXTERN_TYPE", span, msg).hint = Some("Extern results are `Unit`, a C ABI scalar, a foreign handle `T` or `Option[T]`.".into());
                }
                ok = false;
                None
            }
        };
        if let Some(rw) = &f.row {
            let row = self.row_in(rw, m, &mut scope, Mode::Rigid, Some(super::WrittenKey::FnRow(f.id)));
            let (labels, tail) = row.row_parts();
            if labels.iter().any(|(l, _)| l != FOREIGN) || !matches!(tail, Ty::RowEmpty) {
                let msg = format!("A foreign function performs exactly `Foreign`; `{}` declares `! {}`.", f.name, self.show_row(&row));
                self.error("E_EXTERN_TYPE", rw.span, msg);
                ok = false;
            }
        }
        if scope.keys().any(|_| true) {
            let msg = format!("The foreign function `{}` mentions a type variable: an extern cannot be generic.", f.name);
            self.error("E_EXTERN_TYPE", f.name_span, msg);
            ok = false;
        }
        let has_out = ffi_params.iter().any(|p| matches!(p, FfiParam::OutBytes));
        let ret = if has_out {
            let bytes = Ty::Con(TyCon::Bytes, vec![]);
            if ret_ty == Ty::unit() {
                bytes
            } else {
                Ty::Tuple(vec![ret_ty.clone(), bytes])
            }
        } else {
            ret_ty.clone()
        };
        // Wave 6A (F4): the raw extern always performs `Foreign` and may
        // diverge, for every caller. Only the certified wrapper's own call
        // of it drops both (`Infer::certified_call`), so a `total fn` that
        // calls the extern directly, skipping the wrapper's domain guard, is
        // still `E_DIVERGENCE`.
        let row = if self.labels_off() {
            Ty::RowExt(FOREIGN.into(), vec![], Box::new(Ty::RowEmpty))
        } else {
            Ty::RowExt(DIVERGE.into(), vec![], Box::new(Ty::RowExt(FOREIGN.into(), vec![], Box::new(Ty::RowEmpty))))
        };
        let fty = Ty::Fn(params.clone(), Box::new(ret.clone()), Box::new(row.clone()));
        let sc = Scheme { kinds: vec![], names: vec![], bounds: vec![], preds: vec![], ty: fty };
        self.pre_schemes.insert(d, (sc.clone(), vec![]));
        self.out.schemes.insert(d, sc);
        self.sigs.insert(d, SigInfo { params, ret, row, row_inferred: false, givens: vec![], wanted_bounds: vec![], preds: vec![], scope: HashMap::new(), div_infer: false, total: false });
        if let (true, Some(ret)) = (ok, ffi_ret) {
            let package = crate::ffi::module_package(r, &r.foreign.policy, r.def(d).module).unwrap_or_default();
            let c_symbol = f.c_symbol().unwrap_or(&f.name).to_string();
            self.out.externs.insert(d, ExternSig { name: r.def(d).qualified.clone(), package, c_symbol, params: ffi_params, ret });
        }
    }
}
