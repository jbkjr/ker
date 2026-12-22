//! Staged v0.2b/v0.8/v1.0 C-header & Python wrapper generator (`--emit-header`, `--emit-python`).
//!
//! Delivers the 5-model Council's #1 unanimous Pareto shrinker:
//! turning `ker build --shared` into a zero-boilerplate, opaque, versioned C ABI
//! and typed Python module (`import my_ker_mod`) with `KtCtx` isolation and
//! clean error/trap translation. `KtHeader` and runtime internals stay strictly
//! opaque across the boundary.
//!
//! v0.8 (Wave 8-2B) adds first-class Safe DLPack v1.0 tensor interop (`AbiTy::Tensor`):
//! self-contained DLPack v1.0 C declarations, copy-by-default context-isolated C ABI
//! tensor bridge functions (`emit_dlpack_c_shim`), and zero-dependency stdlib Python
//! `PyCapsule` + `KerTensor` bindings with cross-thread GC safety and `OpaqueHandle`
//! zero-copy interop.

#![allow(dead_code)]

use std::fmt::Write;

pub const KER_EXPORT_ABI_VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AbiTy {
    Unit,
    Bool,
    I64,
    I32,
    U8,
    I8,
    I16,
    U16,
    U32,
    U64,
    F64,
    F32,
    Dual,
    BytesView,
    F64Slice,
    OpaqueHandle(String),
    Tensor,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportParam {
    pub name: String,
    pub ty: AbiTy,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportSig {
    pub name: String,
    pub c_symbol: String,
    pub params: Vec<ExportParam>,
    pub ret: AbiTy,
    pub doc: Option<String>,
}

/// v1.2: one baked `@kernel` exposed via `<pfx>_kernel_<name>` on a `--shared`
/// library that carries device support.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceKernelAbi {
    /// Index into `kt_c11_kernels[]`.
    pub index: usize,
    /// Portable C11/Python identifier suffix (unique within the module).
    pub name: String,
    /// Original kernel key in `DeviceUnit::kernels` (e.g. `"add_f32"`, `"grad:loss"`).
    pub key: String,
    pub n_inputs: u32,
    pub n_outputs: u32,
    pub has_guard: bool,
}

/// Build the device-kernel ABI table from `lir.device.kernels`, giving each
/// kernel a unique portable C11/Python identifier suffix.
pub fn device_kernels_from_lir(lir: &crate::lir::Lir) -> Vec<DeviceKernelAbi> {
    let mut used = std::collections::HashSet::<String>::new();
    let mut out = Vec::with_capacity(lir.device.kernels.len());
    for (index, k) in lir.device.kernels.iter().enumerate() {
        let mut raw = k.key.replace("::", "_").replace(':', "_");
        while raw.contains("__") {
            raw = raw.replace("__", "_");
        }
        let mut base = c_ident(raw.trim_matches('_'));
        while base.starts_with('_') {
            base.remove(0);
        }
        if base.is_empty() {
            base = format!("k{index}");
        }
        let mut name = base.clone();
        let mut suffix = 1usize;
        while !used.insert(name.clone()) {
            name = format!("{base}_{suffix}");
            suffix += 1;
        }
        out.push(DeviceKernelAbi {
            index,
            name,
            key: k.key.clone(),
            n_inputs: k.n_inputs(),
            n_outputs: k.n_user_outputs(),
            has_guard: k.has_guard,
        });
    }
    out
}

fn c_ident(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for (i, ch) in raw.chars().enumerate() {
        let ok = ch.is_ascii_alphanumeric() || ch == '_';
        let c = if ok { ch } else { '_' };
        if i == 0 && c.is_ascii_digit() {
            out.push('_');
        }
        out.push(c);
    }
    if out.is_empty() {
        out.push_str("item");
    }
    out
}

fn py_ident(raw: &str) -> String {
    let base = c_ident(raw);
    const PY_KW: &[&str] = &[
        "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class",
        "continue", "def", "del", "elif", "else", "except", "finally", "for", "from", "global",
        "if", "import", "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise", "return",
        "try", "while", "with", "yield", "self",
    ];
    if PY_KW.contains(&base.as_str()) {
        format!("{base}_")
    } else {
        base
    }
}

/// Export method name on `KerContext`: avoids Python keywords, `KerContext`'s
/// own methods/properties (`close`, `poisoned`, `device`, `take_tensor`,
/// `tensor_from_dlpack`, `tensor_to_dlpack`, internal helpers), and any
/// previously emitted export method name.
fn py_ctx_method_ident(raw: &str, used: &mut std::collections::HashSet<String>) -> String {
    let mut name = py_ident(raw);
    while used.contains(&name) {
        name.push('_');
    }
    used.insert(name.clone());
    name
}

/// Sanitize arbitrary text for inclusion inside a single-line C `/* ... */`
/// block comment (eliminating newlines, control chars, `*/`, and `/*`).
fn c_comment_safe(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_control() {
            out.push(' ');
        } else {
            out.push(ch);
        }
    }
    while out.contains("*/") || out.contains("/*") {
        out = out.replace("*/", "* /").replace("/*", "/ *");
    }
    if out.ends_with('*') {
        out.push(' ');
    }
    out
}

/// Strict C11 ASCII double-quoted string literal (never emits raw newlines or
/// unescaped quotes/backslashes; uses 3-digit octal for non-printable bytes).
fn c_str_lit(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 2);
    out.push('"');
    for &b in raw.as_bytes() {
        match b {
            b'\\' => out.push_str("\\\\"),
            b'"' => out.push_str("\\\""),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            b'?' => out.push_str("\\?"),
            0x20..=0x7e => out.push(b as char),
            _ => {
                let _ = write!(out, "\\{:03o}", b);
            }
        }
    }
    out.push('"');
    out
}

/// Strict Python 3 single-line ASCII double-quoted string literal. Immune to
/// triple-quote breakout, backslash escapes, embedded newlines, and Rust `{:?}`
/// `\u{...}` syntax mismatches.
fn py_str_lit(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 2);
    out.push('"');
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 || c == '\x7f' => {
                let _ = write!(out, "\\x{:02x}", c as u32);
            }
            c if (c as u32) <= 0x7e => out.push(c),
            c if (c as u32) <= 0xffff => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => {
                let _ = write!(out, "\\U{:08x}", c as u32);
            }
        }
    }
    out.push('"');
    out
}

fn exports_use_tensors(exports: &[ExportSig]) -> bool {
    exports
        .iter()
        .any(|e| e.ret == AbiTy::Tensor || e.params.iter().any(|p| p.ty == AbiTy::Tensor))
}

fn c_type(ty: &AbiTy) -> String {
    match ty {
        AbiTy::Unit => "void".into(),
        AbiTy::Bool => "uint8_t".into(),
        AbiTy::I64 => "int64_t".into(),
        AbiTy::I32 => "int32_t".into(),
        AbiTy::U8 => "uint8_t".into(),
        AbiTy::I8 => "int8_t".into(),
        AbiTy::I16 => "int16_t".into(),
        AbiTy::U16 => "uint16_t".into(),
        AbiTy::U32 => "uint32_t".into(),
        AbiTy::U64 => "uint64_t".into(),
        AbiTy::F64 => "double".into(),
        AbiTy::F32 => "float".into(),
        AbiTy::Dual => "KtAbiDual".into(),
        AbiTy::BytesView => "KtBytesView".into(),
        AbiTy::F64Slice => "KtF64Slice".into(),
        AbiTy::OpaqueHandle(_) => "KtOpaqueHandle *".into(),
        AbiTy::Tensor => "KtHandle".into(),
    }
}

fn py_type_hint(ty: &AbiTy) -> &'static str {
    match ty {
        AbiTy::Unit => "None",
        AbiTy::Bool => "bool",
        AbiTy::I64
        | AbiTy::I32
        | AbiTy::U8
        | AbiTy::I8
        | AbiTy::I16
        | AbiTy::U16
        | AbiTy::U32
        | AbiTy::U64 => "int",
        AbiTy::F64 | AbiTy::F32 => "float",
        AbiTy::Dual => "Dual",
        AbiTy::BytesView => "bytes",
        AbiTy::F64Slice => "Sequence[float]",
        AbiTy::OpaqueHandle(_) => "KerHandle",
        AbiTy::Tensor => "KerTensor",
    }
}

/// Inclusive range of a fixed-width integer ABI type (checked in Python
/// before `ctypes`, which would silently truncate).
fn int_range(ty: &AbiTy) -> Option<(i128, i128)> {
    Some(match ty {
        AbiTy::I64 => (i64::MIN as i128, i64::MAX as i128),
        AbiTy::I32 => (i32::MIN as i128, i32::MAX as i128),
        AbiTy::I16 => (i16::MIN as i128, i16::MAX as i128),
        AbiTy::I8 => (i8::MIN as i128, i8::MAX as i128),
        AbiTy::U64 => (0, u64::MAX as i128),
        AbiTy::U32 => (0, u32::MAX as i128),
        AbiTy::U16 => (0, u16::MAX as i128),
        AbiTy::U8 => (0, u8::MAX as i128),
        _ => return None,
    })
}

fn py_ctype(ty: &AbiTy) -> &'static str {
    match ty {
        AbiTy::Unit => "None",
        AbiTy::Bool | AbiTy::U8 => "ctypes.c_uint8",
        AbiTy::I64 => "ctypes.c_int64",
        AbiTy::I32 => "ctypes.c_int32",
        AbiTy::I8 => "ctypes.c_int8",
        AbiTy::I16 => "ctypes.c_int16",
        AbiTy::U16 => "ctypes.c_uint16",
        AbiTy::U32 => "ctypes.c_uint32",
        AbiTy::U64 => "ctypes.c_uint64",
        AbiTy::F64 => "ctypes.c_double",
        AbiTy::F32 => "ctypes.c_float",
        AbiTy::Dual => "_KtAbiDual",
        AbiTy::BytesView => "_KtBytesView",
        AbiTy::F64Slice => "_KtF64Slice",
        AbiTy::OpaqueHandle(_) | AbiTy::Tensor => "ctypes.c_void_p",
    }
}

/// Map one verified-LIR value to its export ABI type.
///
/// Scalars map one-to-one (`Char` crosses as `uint32_t`). `String`/`Bytes`
/// cross as `KtBytesView`, `ArrayF64` as `KtF64Slice`, a two-`F64` Pod as
/// `KtAbiDual`, and every other refcounted object as an opaque handle. Linear
/// capabilities (`Dir`), evidence, prompts, tokens and erased values cannot
/// cross the boundary.
pub fn abi_ty_from_lir(lir: &crate::lir::Lir, val: crate::lir::Val) -> Result<AbiTy, String> {
    use crate::lir::{LayoutKind, Mode, Rep, RtObj};
    Ok(match val.rep {
        Rep::Unit => AbiTy::Unit,
        Rep::Bool => AbiTy::Bool,
        Rep::I64 => AbiTy::I64,
        Rep::I32 => AbiTy::I32,
        Rep::U8 => AbiTy::U8,
        Rep::I8 => AbiTy::I8,
        Rep::I16 => AbiTy::I16,
        Rep::U16 => AbiTy::U16,
        Rep::U32 | Rep::Char => AbiTy::U32,
        Rep::U64 => AbiTy::U64,
        Rep::F64 => AbiTy::F64,
        Rep::F32 => AbiTy::F32,
        Rep::Pod(k) => {
            let d = lir
                .layouts
                .get(k.index())
                .ok_or_else(|| format!("export ABI: unknown pod layout {}", k.index()))?;
            let dual = d.fields.len() == 2
                && d.fields.iter().all(|f| f.rep == Rep::F64 && f.mode == Mode::Copy);
            if !dual {
                return Err(format!(
                    "export ABI: pod layout {} has no stable C ABI (only Dual = {{f64, f64}} crosses)",
                    k.index()
                ));
            }
            AbiTy::Dual
        }
        Rep::Ref(k) => {
            let d = lir
                .layouts
                .get(k.index())
                .ok_or_else(|| format!("export ABI: unknown ref layout {}", k.index()))?;
            match d.kind {
                LayoutKind::Runtime(RtObj::String) | LayoutKind::Runtime(RtObj::Bytes) => AbiTy::BytesView,
                LayoutKind::Runtime(RtObj::ArrayF64) => AbiTy::F64Slice,
                LayoutKind::Runtime(RtObj::Tensor) => AbiTy::Tensor,
                LayoutKind::Runtime(RtObj::Dir) => {
                    return Err("export ABI: linear Dir capability cannot cross the C ABI".into())
                }
                LayoutKind::Runtime(o) => AbiTy::OpaqueHandle(format!("{o:?}")),
                _ => AbiTy::OpaqueHandle(format!("Layout{}", k.index())),
            }
        }
        Rep::Erased | Rep::Evidence | Rep::Prompt | Rep::Token(_) => {
            return Err(format!("export ABI: {:?} cannot cross the C ABI", val.rep))
        }
    })
}

/// Export signatures for `exports` exactly as `c_emit_v2::emit_c11_with_config`
/// emits them in shared mode: `int32_t kt_export_<name>(KtCtx *, params..., [ret *out])`.
/// A leading root-evidence parameter is internal (the export passes NULL so host
/// effects fall back to the runtime) and is skipped.
pub fn export_sigs_from_lir(lir: &crate::lir::Lir, exports: &[crate::mir::Sym]) -> Result<Vec<ExportSig>, String> {
    use crate::lir::{Rep, Val};
    let mut out = Vec::with_capacity(exports.len());
    for sym in exports {
        let fun = lir
            .funcs
            .get(sym)
            .ok_or_else(|| format!("export ABI: unknown export {:?}", sym.2.path))?;
        let sig = lir
            .sigs
            .get(fun.sig.index())
            .ok_or_else(|| format!("export ABI: export {:?} has an unknown signature", sym.2.path))?;
        let mut name = sym.2.path.join("_");
        if sym.2.disambiguator != 0 {
            let _ = write!(name, "_{}", sym.2.disambiguator);
        }
        if name.is_empty() || c_ident(&name) != name || name.contains("__") || name.starts_with('_') {
            return Err(format!("export ABI: export name `{name}` is not a portable C11 identifier"));
        }
        let skip = usize::from(sig.params.first() == Some(&Val::copy(Rep::Evidence)));
        let mut params = Vec::new();
        for (i, p) in sig.params[skip..].iter().enumerate() {
            let mut ty = abi_ty_from_lir(lir, *p)?;
            if ty == AbiTy::Unit {
                return Err(format!("export ABI: export `{name}` has a Unit parameter (C has no void parameters)"));
            }
            if matches!(ty, AbiTy::OpaqueHandle(_)) {
                if let Some(p) = lir.export_param(sym, i) {
                    ty = AbiTy::OpaqueHandle(p.handle.kind_name.clone());
                }
            }
            params.push(ExportParam { name: format!("p{i}"), ty });
        }
        let mut ret = abi_ty_from_lir(lir, sig.result)?;
        if matches!(ret, AbiTy::OpaqueHandle(_)) {
            if let Some(a) = lir.export_abis.get(sym) {
                ret = AbiTy::OpaqueHandle(a.result_handle.kind_name.clone());
            }
        }
        out.push(ExportSig {
            c_symbol: format!("kt_export_{name}"),
            name,
            params,
            ret,
            doc: None,
        });
    }
    Ok(out)
}

fn emit_dlpack_header_decls(s: &mut String, pfx: &str) {
    let _ = writeln!(s, "#ifndef KER_RT_STATUS_INVALID_DEFINED");
    let _ = writeln!(s, "#define KER_RT_STATUS_INVALID_DEFINED");
    let _ = writeln!(s, "enum {{ KT_STATUS_INVALID = 4 }};");
    let _ = writeln!(s, "#endif");
    let _ = writeln!(s);
    let _ = writeln!(s, "#ifndef KER_KT_HANDLE_DEFINED");
    let _ = writeln!(s, "#define KER_KT_HANDLE_DEFINED");
    let _ = writeln!(s, "typedef KtOpaqueHandle *KtHandle;");
    let _ = writeln!(s, "#endif");
    let _ = writeln!(s);
    let _ = writeln!(s, "/* Self-contained DLPack v1.0 ABI declarations (zero external headers). */");
    let _ = writeln!(s, "#ifndef KER_DLPACK_ABI_DEFINED");
    let _ = writeln!(s, "#define KER_DLPACK_ABI_DEFINED");
    let _ = writeln!(s, "#if !defined(KER_RT_TENSOR_H) && !defined(DLPACK_DLPACK_H_)");
    let _ = writeln!(s, "typedef enum {{");
    let _ = writeln!(s, "    kDLCPU = 1,");
    let _ = writeln!(s, "    kDLCUDA = 2,");
    let _ = writeln!(s, "    kDLCUDAHost = 3,");
    let _ = writeln!(s, "    kDLOpenCL = 4,");
    let _ = writeln!(s, "    kDLVulkan = 7,");
    let _ = writeln!(s, "    kDLMetal = 8,");
    let _ = writeln!(s, "    kDLVPI = 9,");
    let _ = writeln!(s, "    kDLROCM = 10,");
    let _ = writeln!(s, "    kDLROCMHost = 11,");
    let _ = writeln!(s, "    kDLExtDev = 12,");
    let _ = writeln!(s, "    kDLCUDAManaged = 13,");
    let _ = writeln!(s, "    kDLOneAPI = 14,");
    let _ = writeln!(s, "    kDLWebGPU = 15,");
    let _ = writeln!(s, "    kDLHexagon = 16");
    let _ = writeln!(s, "}} DLDeviceType;");
    let _ = writeln!(s);
    let _ = writeln!(s, "typedef struct {{");
    let _ = writeln!(s, "    DLDeviceType device_type;");
    let _ = writeln!(s, "    int32_t device_id;");
    let _ = writeln!(s, "}} DLDevice;");
    let _ = writeln!(s);
    let _ = writeln!(s, "typedef enum {{");
    let _ = writeln!(s, "    kDLInt = 0U,");
    let _ = writeln!(s, "    kDLUInt = 1U,");
    let _ = writeln!(s, "    kDLFloat = 2U,");
    let _ = writeln!(s, "    kDLOpaqueHandle = 3U,");
    let _ = writeln!(s, "    kDLBfloat = 4U,");
    let _ = writeln!(s, "    kDLComplex = 5U,");
    let _ = writeln!(s, "    kDLBool = 6U");
    let _ = writeln!(s, "}} DLDataTypeCode;");
    let _ = writeln!(s);
    let _ = writeln!(s, "typedef struct {{");
    let _ = writeln!(s, "    uint8_t code;");
    let _ = writeln!(s, "    uint8_t bits;");
    let _ = writeln!(s, "    uint16_t lanes;");
    let _ = writeln!(s, "}} DLDataType;");
    let _ = writeln!(s);
    let _ = writeln!(s, "typedef struct {{");
    let _ = writeln!(s, "    void *data;");
    let _ = writeln!(s, "    DLDevice device;");
    let _ = writeln!(s, "    int32_t ndim;");
    let _ = writeln!(s, "    DLDataType dtype;");
    let _ = writeln!(s, "    int64_t *shape;");
    let _ = writeln!(s, "    int64_t *strides;");
    let _ = writeln!(s, "    uint64_t byte_offset;");
    let _ = writeln!(s, "}} DLTensor;");
    let _ = writeln!(s);
    let _ = writeln!(s, "typedef struct DLManagedTensor {{");
    let _ = writeln!(s, "    DLTensor dl_tensor;");
    let _ = writeln!(s, "    void *manager_ctx;");
    let _ = writeln!(s, "    void (*deleter)(struct DLManagedTensor *self);");
    let _ = writeln!(s, "}} DLManagedTensor;");
    let _ = writeln!(s);
    let _ = writeln!(s, "#define DLPACK_MAJOR_VERSION 1u");
    let _ = writeln!(s, "#define DLPACK_MINOR_VERSION 0u");
    let _ = writeln!(s, "#define DLPACK_FLAG_BITMASK_READ_ONLY (UINT64_C(1) << 0)");
    let _ = writeln!(s, "#define DLPACK_FLAG_BITMASK_IS_COPIED (UINT64_C(1) << 1)");
    let _ = writeln!(s);
    let _ = writeln!(s, "typedef struct {{");
    let _ = writeln!(s, "    uint32_t major;");
    let _ = writeln!(s, "    uint32_t minor;");
    let _ = writeln!(s, "}} DLPackVersion;");
    let _ = writeln!(s);
    let _ = writeln!(s, "typedef struct DLManagedTensorVersioned {{");
    let _ = writeln!(s, "    DLPackVersion version;");
    let _ = writeln!(s, "    void *manager_ctx;");
    let _ = writeln!(s, "    void (*deleter)(struct DLManagedTensorVersioned *self);");
    let _ = writeln!(s, "    uint64_t flags;");
    let _ = writeln!(s, "    DLTensor dl_tensor;");
    let _ = writeln!(s, "}} DLManagedTensorVersioned;");
    let _ = writeln!(s, "#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L && !defined(__cplusplus)");
    let _ = writeln!(s, "_Static_assert(sizeof(DLDevice) == 8 && sizeof(DLDataType) == 4 && sizeof(DLPackVersion) == 8, \"DLPack v1.0 ABI\");");
    let _ = writeln!(s, "#endif");
    let _ = writeln!(s, "#endif /* !KER_RT_TENSOR_H && !DLPACK_DLPACK_H_ */");
    let _ = writeln!(s, "#endif /* KER_DLPACK_ABI_DEFINED */");
    let _ = writeln!(s);
    let _ = writeln!(s, "#ifndef KER_TENSOR_DTYPE_DEFINED");
    let _ = writeln!(s, "#define KER_TENSOR_DTYPE_DEFINED");
    let _ = writeln!(s, "enum {{");
    let _ = writeln!(s, "    KER_DTYPE_F64  = 1,");
    let _ = writeln!(s, "    KER_DTYPE_I64  = 4,");
    let _ = writeln!(s, "    KER_DTYPE_F32  = 6,");
    let _ = writeln!(s, "    KER_DTYPE_BF16 = 7,");
    let _ = writeln!(s, "    KER_DTYPE_F16  = 8,");
    let _ = writeln!(s, "    KER_DTYPE_I32  = 9,");
    let _ = writeln!(s, "    KER_DTYPE_BOOL = 10");
    let _ = writeln!(s, "}};");
    let _ = writeln!(s, "#endif");
    let _ = writeln!(s);
    let _ = writeln!(s, "/* Safe copy-by-default DLPack v1.0 tensor bridge (always runs under kt_ctx_run).");
    let _ = writeln!(s, " * {pfx}_tensor_from_dlpack[_versioned] copies into Ker-owned storage and calls");
    let _ = writeln!(s, " * src->deleter exactly once (even on error or trap). Export functions return a");
    let _ = writeln!(s, " * slab-decoupled contiguous DLManagedTensor[Versioned] safe to destroy on any");
    let _ = writeln!(s, " * thread even after kt_ctx_free(ctx). The legacy exports {pfx}_tensor_to_dlpack");
    let _ = writeln!(s, " * and {pfx}_tensor_to_dlpack_copy always return a private writable copy");
    let _ = writeln!(s, " * (DLManagedTensor has no read-only flag). Only {pfx}_tensor_to_dlpack_versioned");
    let _ = writeln!(s, " * with force_copy == 0 may share Ker storage; it then sets");
    let _ = writeln!(s, " * DLPACK_FLAG_BITMASK_READ_ONLY, so never write through that export. */");
    let _ = writeln!(s, "int32_t {pfx}_tensor_from_dlpack(KtCtx *ctx, DLManagedTensor *src, KtHandle *out_handle);");
    let _ = writeln!(s, "int32_t {pfx}_tensor_from_dlpack_versioned(KtCtx *ctx, DLManagedTensorVersioned *src, KtHandle *out_handle);");
    let _ = writeln!(s, "int32_t {pfx}_tensor_to_dlpack(KtCtx *ctx, KtHandle h, DLManagedTensor **out_dlm);");
    let _ = writeln!(s, "int32_t {pfx}_tensor_to_dlpack_copy(KtCtx *ctx, KtHandle h, DLManagedTensor **out_dlm);");
    let _ = writeln!(s, "int32_t {pfx}_tensor_to_dlpack_versioned(KtCtx *ctx, KtHandle h, int force_copy, DLManagedTensorVersioned **out_dlm);");
    let _ = writeln!(s, "int32_t {pfx}_tensor_meta(KtCtx *ctx, KtHandle h, uint16_t *out_dtype, uint32_t *out_ndim, int64_t *out_shape, uint32_t shape_cap);");
    let _ = writeln!(s, "void {pfx}_tensor_drop(KtCtx *ctx, KtHandle h);");
    let _ = writeln!(s);
}

fn emit_device_header_decls(s: &mut String, pfx: &str, device_kernels: &[DeviceKernelAbi]) {
    let _ = writeln!(s, "/* v1.2 Device Session & kDLMetal / Device DLPack v1.0 C ABI. */");
    let _ = writeln!(s, "#ifndef KER_DEVICE_HANDLE_TYPES_DEFINED");
    let _ = writeln!(s, "#define KER_DEVICE_HANDLE_TYPES_DEFINED");
    let _ = writeln!(s, "typedef struct KtDeviceSessionHandle KtDeviceSessionHandle;");
    let _ = writeln!(s, "typedef struct KtDeviceTensorHandle KtDeviceTensorHandle;");
    let _ = writeln!(s, "#endif");
    let _ = writeln!(s);
    let _ = writeln!(s, "/* Open/close a pinned accelerator session (e.g. \"metal\", \"reference\").");
    let _ = writeln!(s, " * Verified ker.caps pins are registered automatically on first open. */");
    let _ = writeln!(s, "int32_t {pfx}_device_open(KtCtx *ctx, const char *name, KtDeviceSessionHandle **out_sess);");
    let _ = writeln!(s, "void {pfx}_device_close(KtCtx *ctx, KtDeviceSessionHandle *sess);");
    let _ = writeln!(s, "int32_t {pfx}_device_info(KtCtx *ctx, KtDeviceSessionHandle *sess, KtBytesView *out_info);");
    let _ = writeln!(s, "int32_t {pfx}_device_sync(KtCtx *ctx, KtDeviceSessionHandle *sess);");
    let _ = writeln!(s, "/* Returns (kDLMetal=8, 0) on Metal, (kDLCPU=1, 0) on \"reference\".");
    let _ = writeln!(s, " * Routes through kt_ctx_run and validates session liveness (KT_STATUS_INVALID if closed/stale). */");
    let _ = writeln!(s, "int32_t {pfx}_device_dlpack_device(KtCtx *ctx, KtDeviceSessionHandle *sess, int32_t *out_type, int32_t *out_id);");
    let _ = writeln!(s, "/* Copy-import a DLPack v1.0 tensor onto `sess` (always copies on device and");
    let _ = writeln!(s, " * consumes dlm->deleter exactly once on every path, including error/trap).");
    let _ = writeln!(s, " * Accepts OS-bounded device tensors (e.g. kDLMetal) directly and refuses raw");
    let _ = writeln!(s, " * unbounded kDLCPU tensors with KT_STATUS_INVALID; use the _bounded entry point");
    let _ = writeln!(s, " * with a verified backing byte extent for kDLCPU tensors. */");
    let _ = writeln!(s, "int32_t {pfx}_device_tensor_from_dlpack_versioned(KtCtx *ctx, KtDeviceSessionHandle *sess, DLManagedTensorVersioned *dlm, KtDeviceTensorHandle **out_dt);");
    let _ = writeln!(s, "int32_t {pfx}_device_tensor_from_dlpack_versioned_bounded(KtCtx *ctx, KtDeviceSessionHandle *sess, DLManagedTensorVersioned *dlm, uint64_t backing_bytes, KtDeviceTensorHandle **out_dt);");
    let _ = writeln!(s, "/* Export a device tensor as DLPack v1.0. copy != 0 returns an independent copy");
    let _ = writeln!(s, " * (DLPACK_FLAG_BITMASK_IS_COPIED); copy == 0 returns a pinned READ_ONLY view");
    let _ = writeln!(s, " * blocking donation until the consumer deleter runs (safe on any thread even");
    let _ = writeln!(s, " * after {pfx}_device_close and kt_ctx_free). */");
    let _ = writeln!(s, "int32_t {pfx}_device_tensor_to_dlpack_versioned(KtCtx *ctx, KtDeviceSessionHandle *sess, KtDeviceTensorHandle *dt, int32_t copy, DLManagedTensorVersioned **out_dlm);");
    let _ = writeln!(s, "int32_t {pfx}_device_tensor_to_host(KtCtx *ctx, KtDeviceSessionHandle *sess, KtDeviceTensorHandle *dt, KtOpaqueHandle **out_cpu_tensor);");
    let _ = writeln!(s, "void {pfx}_device_tensor_drop(KtCtx *ctx, KtDeviceTensorHandle *dt);");
    let _ = writeln!(s, "int32_t {pfx}_device_tensor_meta(KtCtx *ctx, KtDeviceSessionHandle *sess, KtDeviceTensorHandle *dt, uint16_t *out_dtype, uint32_t *out_ndim, int64_t *out_shape, uint32_t shape_cap);");
    let _ = writeln!(s, "int32_t {pfx}_device_stats(KtCtx *ctx, KtDeviceSessionHandle *sess, uint64_t *out_live_bytes, uint64_t *out_live_buffers, uint64_t *out_submissions, uint64_t *out_donations_hit, uint64_t *out_donations_miss);");
    let _ = writeln!(s, "/* Run baked kernel `kernel_idx` on `sess` with optional per-input donate_mask");
    let _ = writeln!(s, " * (donate_mask[i] != 0 transfers ownership of inputs[i] to the call). */");
    let _ = writeln!(s, "int32_t {pfx}_device_kernel_run(KtCtx *ctx, KtDeviceSessionHandle *sess, uint32_t kernel_idx, KtDeviceTensorHandle *const *inputs, const uint8_t *donate_mask, uint32_t n_inputs, KtDeviceTensorHandle **outputs, uint32_t n_outputs);");
    for k in device_kernels {
        let mut params = vec!["KtCtx *ctx".to_string(), "KtDeviceSessionHandle *sess".to_string()];
        for i in 0..k.n_inputs {
            params.push(format!("KtDeviceTensorHandle *in{i}"));
        }
        for o in 0..k.n_outputs {
            params.push(format!("KtDeviceTensorHandle **out{o}"));
        }
        let _ = writeln!(
            s,
            "/* Device-resident @kernel `{}` (index {}, {} in, {} out). */",
            c_comment_safe(&k.key),
            k.index,
            k.n_inputs,
            k.n_outputs
        );
        let _ = writeln!(s, "int32_t {pfx}_kernel_{}({});", c_ident(&k.name), params.join(", "));
    }
    let _ = writeln!(s);
}

/// Emit the strict-C11 device session, device DLPack v1.0, and direct
/// `@kernel` C ABI shim for a shared Ker library carrying device support.
pub fn emit_device_c_shim(module: &str, device_kernels: &[DeviceKernelAbi]) -> String {
    let pfx = c_ident(module);
    let mut s = String::new();
    let _ = writeln!(s, "/* Generated by ker --emit-device-shim for module `{}` (ABI v{KER_EXPORT_ABI_VERSION}). */", c_comment_safe(module));
    let _ = writeln!(s, "#include \"rt_device.h\"");
    let _ = writeln!(s, "#include <string.h>");
    let _ = writeln!(s);
    let _ = writeln!(s, "#ifndef KER_RT_STATUS_DEFINED");
    let _ = writeln!(s, "#define KER_RT_STATUS_DEFINED");
    let _ = writeln!(s, "enum {{ KT_STATUS_OK = 0, KT_STATUS_ABORT = 1, KT_STATUS_YIELD = 2, KT_STATUS_TRAP = 3 }};");
    let _ = writeln!(s, "#endif");
    let _ = writeln!(s, "#ifndef KER_RT_STATUS_INVALID_DEFINED");
    let _ = writeln!(s, "#define KER_RT_STATUS_INVALID_DEFINED");
    let _ = writeln!(s, "enum {{ KT_STATUS_INVALID = 4 }};");
    let _ = writeln!(s, "#endif");
    let _ = writeln!(s, "#ifndef KER_DEVICE_HANDLE_TYPES_DEFINED");
    let _ = writeln!(s, "#define KER_DEVICE_HANDLE_TYPES_DEFINED");
    let _ = writeln!(s, "typedef struct KtDeviceSessionHandle KtDeviceSessionHandle;");
    let _ = writeln!(s, "typedef struct KtDeviceTensorHandle KtDeviceTensorHandle;");
    let _ = writeln!(s, "#endif");
    let _ = writeln!(s);
    let _ = writeln!(s, "static void {pfx}_dev_consume_dlpack_unentered(DLManagedTensorVersioned *src) {{");
    let _ = writeln!(s, "    if (src && src->deleter) {{");
    let _ = writeln!(s, "        void (*del)(DLManagedTensorVersioned *) = src->deleter;");
    let _ = writeln!(s, "        src->deleter = NULL;");
    let _ = writeln!(s, "        del(src);");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);

    // 1. <pfx>_device_open
    let _ = writeln!(s, "typedef struct {{");
    let _ = writeln!(s, "    const char *name;");
    let _ = writeln!(s, "    KtDeviceSessionHandle *out;");
    let _ = writeln!(s, "    int has_out;");
    let _ = writeln!(s, "    int invalid;");
    let _ = writeln!(s, "}} {pfx}_DevOpenFrame;");
    let _ = writeln!(s);
    let _ = writeln!(s, "static void {pfx}_dev_open_thunk(KtCtx *c, void *arg) {{");
    let _ = writeln!(s, "    {pfx}_DevOpenFrame *f = ({pfx}_DevOpenFrame *)arg;");
    let _ = writeln!(s, "    kt_device_register_pins(c, kt_c11_device_pins, KT_C11_NPINS);");
    let _ = writeln!(s, "    if (!f->has_out || !f->name || !f->name[0]) {{");
    let _ = writeln!(s, "        c->error = (KtError){{ KT_ERR_INVALID, 0u, \"device_open: invalid arguments\" }};");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    KtDeviceSession *sess = NULL;");
    let _ = writeln!(s, "    KtHeader *err = NULL;");
    let _ = writeln!(s, "    int32_t dst = kt_device_open(c, f->name, &sess, &err);");
    let _ = writeln!(s, "    if (dst != KT_DEV_ERR_OK || !sess) {{");
    let _ = writeln!(s, "        (void)kt_device_set_last_error(c, err, \"device_open failed\");");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    if (err) kt_drop(c, err);");
    let _ = writeln!(s, "    c->error = (KtError){{ 0u, 0u, NULL }};");
    let _ = writeln!(s, "    f->out = (KtDeviceSessionHandle *)(void *)sess;");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(s, "int32_t {pfx}_device_open(KtCtx *ctx, const char *name, KtDeviceSessionHandle **out_sess);");
    let _ = writeln!(s, "int32_t {pfx}_device_open(KtCtx *ctx, const char *name, KtDeviceSessionHandle **out_sess) {{");
    let _ = writeln!(s, "    if (!ctx) return KT_STATUS_TRAP;");
    let _ = writeln!(s, "    {pfx}_DevOpenFrame frame;");
    let _ = writeln!(s, "    frame.name = name;");
    let _ = writeln!(s, "    frame.out = NULL;");
    let _ = writeln!(s, "    frame.has_out = (out_sess != NULL);");
    let _ = writeln!(s, "    frame.invalid = 0;");
    let _ = writeln!(s, "    int32_t st = kt_ctx_run(ctx, {pfx}_dev_open_thunk, &frame);");
    let _ = writeln!(s, "    if (st != KT_STATUS_OK) return st;");
    let _ = writeln!(s, "    if (frame.invalid) return KT_STATUS_INVALID;");
    let _ = writeln!(s, "    *out_sess = frame.out;");
    let _ = writeln!(s, "    return KT_STATUS_OK;");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);

    // 2. <pfx>_device_close
    let _ = writeln!(s, "static void {pfx}_dev_close_thunk(KtCtx *c, void *arg) {{");
    let _ = writeln!(s, "    KtDeviceSession *s = (KtDeviceSession *)arg;");
    let _ = writeln!(s, "    if (!s) return;");
    let _ = writeln!(s, "    if (kt_device_session_valid(c, s)) {{");
    let _ = writeln!(s, "        kt_device_close(c, s);");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(s, "void {pfx}_device_close(KtCtx *ctx, KtDeviceSessionHandle *sess);");
    let _ = writeln!(s, "void {pfx}_device_close(KtCtx *ctx, KtDeviceSessionHandle *sess) {{");
    let _ = writeln!(s, "    if (!ctx) return;");
    let _ = writeln!(s, "    (void)kt_ctx_run(ctx, {pfx}_dev_close_thunk, (void *)sess);");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);

    // 3. <pfx>_device_info
    let _ = writeln!(s, "typedef struct {{");
    let _ = writeln!(s, "    KtDeviceSessionHandle *sess;");
    let _ = writeln!(s, "    KtBytesView out;");
    let _ = writeln!(s, "    int has_out;");
    let _ = writeln!(s, "    int invalid;");
    let _ = writeln!(s, "}} {pfx}_DevInfoFrame;");
    let _ = writeln!(s);
    let _ = writeln!(s, "static void {pfx}_dev_info_thunk(KtCtx *c, void *arg) {{");
    let _ = writeln!(s, "    {pfx}_DevInfoFrame *f = ({pfx}_DevInfoFrame *)arg;");
    let _ = writeln!(s, "    if (!f->has_out) {{");
    let _ = writeln!(s, "        c->error = (KtError){{ KT_ERR_INVALID, 0u, \"device_info: null out_info\" }};");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    const char *caps = kt_device_caps_cstr(c, (const KtDeviceSession *)(const void *)f->sess);");
    let _ = writeln!(s, "    if (!caps) {{");
    let _ = writeln!(s, "        c->error = (KtError){{ KT_ERR_INVALID, 0u, \"device_info: invalid or closed session\" }};");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    f->out.data = (const uint8_t *)caps;");
    let _ = writeln!(s, "    f->out.len = strlen(caps);");
    let _ = writeln!(s, "    c->error = (KtError){{ 0u, 0u, NULL }};");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(s, "int32_t {pfx}_device_info(KtCtx *ctx, KtDeviceSessionHandle *sess, KtBytesView *out_info);");
    let _ = writeln!(s, "int32_t {pfx}_device_info(KtCtx *ctx, KtDeviceSessionHandle *sess, KtBytesView *out_info) {{");
    let _ = writeln!(s, "    if (!ctx) return KT_STATUS_TRAP;");
    let _ = writeln!(s, "    {pfx}_DevInfoFrame frame;");
    let _ = writeln!(s, "    frame.sess = sess;");
    let _ = writeln!(s, "    frame.out.data = NULL;");
    let _ = writeln!(s, "    frame.out.len = 0u;");
    let _ = writeln!(s, "    frame.has_out = (out_info != NULL);");
    let _ = writeln!(s, "    frame.invalid = 0;");
    let _ = writeln!(s, "    int32_t st = kt_ctx_run(ctx, {pfx}_dev_info_thunk, &frame);");
    let _ = writeln!(s, "    if (st != KT_STATUS_OK) return st;");
    let _ = writeln!(s, "    if (frame.invalid) return KT_STATUS_INVALID;");
    let _ = writeln!(s, "    *out_info = frame.out;");
    let _ = writeln!(s, "    return KT_STATUS_OK;");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);

    // 4. <pfx>_device_sync
    let _ = writeln!(s, "typedef struct {{");
    let _ = writeln!(s, "    KtDeviceSessionHandle *sess;");
    let _ = writeln!(s, "    int invalid;");
    let _ = writeln!(s, "}} {pfx}_DevSyncFrame;");
    let _ = writeln!(s);
    let _ = writeln!(s, "static void {pfx}_dev_sync_thunk(KtCtx *c, void *arg) {{");
    let _ = writeln!(s, "    {pfx}_DevSyncFrame *f = ({pfx}_DevSyncFrame *)arg;");
    let _ = writeln!(s, "    KtDeviceSession *s = (KtDeviceSession *)(void *)f->sess;");
    let _ = writeln!(s, "    if (!kt_device_session_valid(c, s)) {{");
    let _ = writeln!(s, "        c->error = (KtError){{ KT_ERR_INVALID, 0u, \"device_sync: invalid or closed session\" }};");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    KtHeader *err = NULL;");
    let _ = writeln!(s, "    int32_t dst = kt_device_sync(c, s, &err);");
    let _ = writeln!(s, "    if (dst != KT_DEV_ERR_OK) {{");
    let _ = writeln!(s, "        (void)kt_device_set_last_error(c, err, \"device_sync failed\");");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    if (err) kt_drop(c, err);");
    let _ = writeln!(s, "    c->error = (KtError){{ 0u, 0u, NULL }};");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(s, "int32_t {pfx}_device_sync(KtCtx *ctx, KtDeviceSessionHandle *sess);");
    let _ = writeln!(s, "int32_t {pfx}_device_sync(KtCtx *ctx, KtDeviceSessionHandle *sess) {{");
    let _ = writeln!(s, "    if (!ctx) return KT_STATUS_TRAP;");
    let _ = writeln!(s, "    {pfx}_DevSyncFrame frame;");
    let _ = writeln!(s, "    frame.sess = sess;");
    let _ = writeln!(s, "    frame.invalid = 0;");
    let _ = writeln!(s, "    int32_t st = kt_ctx_run(ctx, {pfx}_dev_sync_thunk, &frame);");
    let _ = writeln!(s, "    if (st != KT_STATUS_OK) return st;");
    let _ = writeln!(s, "    return frame.invalid ? KT_STATUS_INVALID : KT_STATUS_OK;");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);

    // 5. <pfx>_device_dlpack_device
    let _ = writeln!(s, "typedef struct {{");
    let _ = writeln!(s, "    KtDeviceSessionHandle *sess;");
    let _ = writeln!(s, "    int32_t out_type;");
    let _ = writeln!(s, "    int32_t out_id;");
    let _ = writeln!(s, "    int has_out;");
    let _ = writeln!(s, "    int invalid;");
    let _ = writeln!(s, "}} {pfx}_DevDlpackDeviceFrame;");
    let _ = writeln!(s);
    let _ = writeln!(s, "static void {pfx}_dev_dlpack_device_thunk(KtCtx *c, void *arg) {{");
    let _ = writeln!(s, "    {pfx}_DevDlpackDeviceFrame *f = ({pfx}_DevDlpackDeviceFrame *)arg;");
    let _ = writeln!(s, "    if (!f->has_out) {{");
    let _ = writeln!(s, "        c->error = (KtError){{ KT_ERR_INVALID, 0u, \"device_dlpack_device: null out_type or out_id\" }};");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    int32_t dst = kt_device_dlpack_device(c, (const KtDeviceSession *)(const void *)f->sess, &f->out_type, &f->out_id);");
    let _ = writeln!(s, "    if (dst != KT_DEV_ERR_OK) {{");
    let _ = writeln!(s, "        c->error = (KtError){{ KT_ERR_INVALID, 0u, \"device_dlpack_device: invalid or closed session\" }};");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    c->error = (KtError){{ 0u, 0u, NULL }};");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(s, "int32_t {pfx}_device_dlpack_device(KtCtx *ctx, KtDeviceSessionHandle *sess, int32_t *out_type, int32_t *out_id);");
    let _ = writeln!(s, "int32_t {pfx}_device_dlpack_device(KtCtx *ctx, KtDeviceSessionHandle *sess, int32_t *out_type, int32_t *out_id) {{");
    let _ = writeln!(s, "    if (!ctx) return KT_STATUS_TRAP;");
    let _ = writeln!(s, "    {pfx}_DevDlpackDeviceFrame frame;");
    let _ = writeln!(s, "    frame.sess = sess;");
    let _ = writeln!(s, "    frame.out_type = 0;");
    let _ = writeln!(s, "    frame.out_id = 0;");
    let _ = writeln!(s, "    frame.has_out = (out_type != NULL && out_id != NULL);");
    let _ = writeln!(s, "    frame.invalid = 0;");
    let _ = writeln!(s, "    int32_t st = kt_ctx_run(ctx, {pfx}_dev_dlpack_device_thunk, &frame);");
    let _ = writeln!(s, "    if (st != KT_STATUS_OK) return st;");
    let _ = writeln!(s, "    if (frame.invalid) return KT_STATUS_INVALID;");
    let _ = writeln!(s, "    *out_type = frame.out_type;");
    let _ = writeln!(s, "    *out_id = frame.out_id;");
    let _ = writeln!(s, "    return KT_STATUS_OK;");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);

    // 6. <pfx>_device_tensor_from_dlpack_versioned & _bounded
    let _ = writeln!(s, "typedef struct {{");
    let _ = writeln!(s, "    KtDeviceSessionHandle *sess;");
    let _ = writeln!(s, "    DLManagedTensorVersioned *src;");
    let _ = writeln!(s, "    uint64_t backing_bytes;");
    let _ = writeln!(s, "    int bounded;");
    let _ = writeln!(s, "    KtDeviceTensorHandle *out;");
    let _ = writeln!(s, "    int has_out;");
    let _ = writeln!(s, "    int entered;");
    let _ = writeln!(s, "    int invalid;");
    let _ = writeln!(s, "}} {pfx}_DevFromDlpackFrame;");
    let _ = writeln!(s);
    let _ = writeln!(s, "static void {pfx}_dev_from_dlpack_thunk(KtCtx *c, void *arg) {{");
    let _ = writeln!(s, "    {pfx}_DevFromDlpackFrame *f = ({pfx}_DevFromDlpackFrame *)arg;");
    let _ = writeln!(s, "    f->entered = 1;");
    let _ = writeln!(s, "    KtDeviceSession *s = (KtDeviceSession *)(void *)f->sess;");
    let _ = writeln!(s, "    if (!f->has_out || !f->src || !kt_device_session_valid(c, s)) {{");
    let _ = writeln!(s, "        {pfx}_dev_consume_dlpack_unentered(f->src);");
    let _ = writeln!(s, "        c->error = (KtError){{ KT_ERR_INVALID, 0u, !f->has_out ? \"device_dlpack: null out_dt\" : (!f->src ? \"device_dlpack: null dlpack tensor\" : \"device_dlpack: invalid or closed session\") }};");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    KtDeviceTensor *dt = NULL;");
    let _ = writeln!(s, "    KtHeader *err = NULL;");
    let _ = writeln!(s, "    int32_t dst = f->bounded");
    let _ = writeln!(s, "        ? kt_device_dlpack_import_copy_bounded(c, s, f->src, f->backing_bytes, &dt, &err)");
    let _ = writeln!(s, "        : kt_device_dlpack_import_copy(c, s, f->src, &dt, &err);");
    let _ = writeln!(s, "    if (dst != KT_DEV_ERR_OK || !dt) {{");
    let _ = writeln!(s, "        (void)kt_device_set_last_error(c, err, f->bounded ? \"device_tensor_from_dlpack_versioned_bounded failed\" : \"device_tensor_from_dlpack_versioned failed\");");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    if (err) kt_drop(c, err);");
    let _ = writeln!(s, "    c->error = (KtError){{ 0u, 0u, NULL }};");
    let _ = writeln!(s, "    f->out = (KtDeviceTensorHandle *)(void *)dt;");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(s, "static int32_t {pfx}_device_tensor_from_dlpack_impl(KtCtx *ctx, KtDeviceSessionHandle *sess, DLManagedTensorVersioned *dlm, int bounded, uint64_t backing_bytes, KtDeviceTensorHandle **out_dt) {{");
    let _ = writeln!(s, "    if (!ctx) {{");
    let _ = writeln!(s, "        {pfx}_dev_consume_dlpack_unentered(dlm);");
    let _ = writeln!(s, "        return KT_STATUS_TRAP;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    {pfx}_DevFromDlpackFrame frame;");
    let _ = writeln!(s, "    frame.sess = sess;");
    let _ = writeln!(s, "    frame.src = dlm;");
    let _ = writeln!(s, "    frame.backing_bytes = backing_bytes;");
    let _ = writeln!(s, "    frame.bounded = bounded;");
    let _ = writeln!(s, "    frame.out = NULL;");
    let _ = writeln!(s, "    frame.has_out = (out_dt != NULL);");
    let _ = writeln!(s, "    frame.entered = 0;");
    let _ = writeln!(s, "    frame.invalid = 0;");
    let _ = writeln!(s, "    int32_t st = kt_ctx_run(ctx, {pfx}_dev_from_dlpack_thunk, &frame);");
    let _ = writeln!(s, "    if (!frame.entered) {{");
    let _ = writeln!(s, "        {pfx}_dev_consume_dlpack_unentered(dlm);");
    let _ = writeln!(s, "        return st == KT_STATUS_OK ? KT_STATUS_TRAP : st;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    if (st != KT_STATUS_OK) return st;");
    let _ = writeln!(s, "    if (frame.invalid) return KT_STATUS_INVALID;");
    let _ = writeln!(s, "    *out_dt = frame.out;");
    let _ = writeln!(s, "    return KT_STATUS_OK;");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(s, "int32_t {pfx}_device_tensor_from_dlpack_versioned(KtCtx *ctx, KtDeviceSessionHandle *sess, DLManagedTensorVersioned *dlm, KtDeviceTensorHandle **out_dt);");
    let _ = writeln!(s, "int32_t {pfx}_device_tensor_from_dlpack_versioned(KtCtx *ctx, KtDeviceSessionHandle *sess, DLManagedTensorVersioned *dlm, KtDeviceTensorHandle **out_dt) {{");
    let _ = writeln!(s, "    return {pfx}_device_tensor_from_dlpack_impl(ctx, sess, dlm, 0, 0u, out_dt);");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(s, "int32_t {pfx}_device_tensor_from_dlpack_versioned_bounded(KtCtx *ctx, KtDeviceSessionHandle *sess, DLManagedTensorVersioned *dlm, uint64_t backing_bytes, KtDeviceTensorHandle **out_dt);");
    let _ = writeln!(s, "int32_t {pfx}_device_tensor_from_dlpack_versioned_bounded(KtCtx *ctx, KtDeviceSessionHandle *sess, DLManagedTensorVersioned *dlm, uint64_t backing_bytes, KtDeviceTensorHandle **out_dt) {{");
    let _ = writeln!(s, "    return {pfx}_device_tensor_from_dlpack_impl(ctx, sess, dlm, 1, backing_bytes, out_dt);");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);

    // 7. <pfx>_device_tensor_to_dlpack_versioned
    let _ = writeln!(s, "typedef struct {{");
    let _ = writeln!(s, "    KtDeviceSessionHandle *sess;");
    let _ = writeln!(s, "    KtDeviceTensorHandle *dt;");
    let _ = writeln!(s, "    int32_t copy;");
    let _ = writeln!(s, "    DLManagedTensorVersioned *out;");
    let _ = writeln!(s, "    int has_out;");
    let _ = writeln!(s, "    int invalid;");
    let _ = writeln!(s, "}} {pfx}_DevToDlpackFrame;");
    let _ = writeln!(s);
    let _ = writeln!(s, "static void {pfx}_dev_to_dlpack_thunk(KtCtx *c, void *arg) {{");
    let _ = writeln!(s, "    {pfx}_DevToDlpackFrame *f = ({pfx}_DevToDlpackFrame *)arg;");
    let _ = writeln!(s, "    if (!f->has_out) {{");
    let _ = writeln!(s, "        c->error = (KtError){{ KT_ERR_INVALID, 0u, \"device_dlpack: null out_dlm\" }};");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    KtDeviceSession *s = (KtDeviceSession *)(void *)f->sess;");
    let _ = writeln!(s, "    const KtDeviceTensor *t = (const KtDeviceTensor *)(const void *)f->dt;");
    let _ = writeln!(s, "    if (!kt_device_tensor_valid_for(c, s, t)) {{");
    let _ = writeln!(s, "        c->error = (KtError){{ KT_ERR_INVALID, 0u, \"device_dlpack: invalid, closed, or mismatched-session device tensor\" }};");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    DLManagedTensorVersioned *dlm = NULL;");
    let _ = writeln!(s, "    KtHeader *err = NULL;");
    let _ = writeln!(s, "    int32_t dst = kt_device_dlpack_export(c, s, t, f->copy ? 1 : 0, &dlm, &err);");
    let _ = writeln!(s, "    if (dst != KT_DEV_ERR_OK || !dlm) {{");
    let _ = writeln!(s, "        (void)kt_device_set_last_error(c, err, \"device_tensor_to_dlpack_versioned failed\");");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    if (err) kt_drop(c, err);");
    let _ = writeln!(s, "    c->error = (KtError){{ 0u, 0u, NULL }};");
    let _ = writeln!(s, "    f->out = dlm;");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(s, "int32_t {pfx}_device_tensor_to_dlpack_versioned(KtCtx *ctx, KtDeviceSessionHandle *sess, KtDeviceTensorHandle *dt, int32_t copy, DLManagedTensorVersioned **out_dlm);");
    let _ = writeln!(s, "int32_t {pfx}_device_tensor_to_dlpack_versioned(KtCtx *ctx, KtDeviceSessionHandle *sess, KtDeviceTensorHandle *dt, int32_t copy, DLManagedTensorVersioned **out_dlm) {{");
    let _ = writeln!(s, "    if (!ctx) return KT_STATUS_TRAP;");
    let _ = writeln!(s, "    {pfx}_DevToDlpackFrame frame;");
    let _ = writeln!(s, "    frame.sess = sess;");
    let _ = writeln!(s, "    frame.dt = dt;");
    let _ = writeln!(s, "    frame.copy = copy;");
    let _ = writeln!(s, "    frame.out = NULL;");
    let _ = writeln!(s, "    frame.has_out = (out_dlm != NULL);");
    let _ = writeln!(s, "    frame.invalid = 0;");
    let _ = writeln!(s, "    int32_t st = kt_ctx_run(ctx, {pfx}_dev_to_dlpack_thunk, &frame);");
    let _ = writeln!(s, "    if (st != KT_STATUS_OK) return st;");
    let _ = writeln!(s, "    if (frame.invalid) return KT_STATUS_INVALID;");
    let _ = writeln!(s, "    *out_dlm = frame.out;");
    let _ = writeln!(s, "    return KT_STATUS_OK;");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);

    // 8. <pfx>_device_tensor_to_host
    let _ = writeln!(s, "typedef struct {{");
    let _ = writeln!(s, "    KtDeviceSessionHandle *sess;");
    let _ = writeln!(s, "    KtDeviceTensorHandle *dt;");
    let _ = writeln!(s, "    KtOpaqueHandle *out;");
    let _ = writeln!(s, "    int has_out;");
    let _ = writeln!(s, "    int invalid;");
    let _ = writeln!(s, "}} {pfx}_DevToHostFrame;");
    let _ = writeln!(s);
    let _ = writeln!(s, "static void {pfx}_dev_to_host_thunk(KtCtx *c, void *arg) {{");
    let _ = writeln!(s, "    {pfx}_DevToHostFrame *f = ({pfx}_DevToHostFrame *)arg;");
    let _ = writeln!(s, "    if (!f->has_out) {{");
    let _ = writeln!(s, "        c->error = (KtError){{ KT_ERR_INVALID, 0u, \"device_to_host: null out_cpu_tensor\" }};");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    KtDeviceSession *s = (KtDeviceSession *)(void *)f->sess;");
    let _ = writeln!(s, "    const KtDeviceTensor *t = (const KtDeviceTensor *)(const void *)f->dt;");
    let _ = writeln!(s, "    if (!kt_device_tensor_valid_for(c, s, t)) {{");
    let _ = writeln!(s, "        c->error = (KtError){{ KT_ERR_INVALID, 0u, \"device_to_host: invalid, closed, or mismatched-session device tensor\" }};");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    KtTensor *host_t = NULL;");
    let _ = writeln!(s, "    KtHeader *err = NULL;");
    let _ = writeln!(s, "    int32_t dst = kt_device_download(c, s, t, &host_t, &err);");
    let _ = writeln!(s, "    if (dst != KT_DEV_ERR_OK || !host_t) {{");
    let _ = writeln!(s, "        (void)kt_device_set_last_error(c, err, \"device_tensor_to_host failed\");");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    if (err) kt_drop(c, err);");
    let _ = writeln!(s, "    kt_handle_issue(c, &host_t->h);");
    let _ = writeln!(s, "    c->error = (KtError){{ 0u, 0u, NULL }};");
    let _ = writeln!(s, "    f->out = (KtOpaqueHandle *)(void *)host_t;");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(s, "int32_t {pfx}_device_tensor_to_host(KtCtx *ctx, KtDeviceSessionHandle *sess, KtDeviceTensorHandle *dt, KtOpaqueHandle **out_cpu_tensor);");
    let _ = writeln!(s, "int32_t {pfx}_device_tensor_to_host(KtCtx *ctx, KtDeviceSessionHandle *sess, KtDeviceTensorHandle *dt, KtOpaqueHandle **out_cpu_tensor) {{");
    let _ = writeln!(s, "    if (!ctx) return KT_STATUS_TRAP;");
    let _ = writeln!(s, "    {pfx}_DevToHostFrame frame;");
    let _ = writeln!(s, "    frame.sess = sess;");
    let _ = writeln!(s, "    frame.dt = dt;");
    let _ = writeln!(s, "    frame.out = NULL;");
    let _ = writeln!(s, "    frame.has_out = (out_cpu_tensor != NULL);");
    let _ = writeln!(s, "    frame.invalid = 0;");
    let _ = writeln!(s, "    int32_t st = kt_ctx_run(ctx, {pfx}_dev_to_host_thunk, &frame);");
    let _ = writeln!(s, "    if (st != KT_STATUS_OK) return st;");
    let _ = writeln!(s, "    if (frame.invalid) return KT_STATUS_INVALID;");
    let _ = writeln!(s, "    *out_cpu_tensor = frame.out;");
    let _ = writeln!(s, "    return KT_STATUS_OK;");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);

    // 9. <pfx>_device_tensor_drop
    let _ = writeln!(s, "static void {pfx}_dev_tensor_drop_thunk(KtCtx *c, void *arg) {{");
    let _ = writeln!(s, "    KtDeviceTensor *t = (KtDeviceTensor *)arg;");
    let _ = writeln!(s, "    if (!t) return;");
    let _ = writeln!(s, "    if (kt_device_tensor_valid(c, t)) {{");
    let _ = writeln!(s, "        kt_dev_tensor_drop(c, t);");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(s, "void {pfx}_device_tensor_drop(KtCtx *ctx, KtDeviceTensorHandle *dt);");
    let _ = writeln!(s, "void {pfx}_device_tensor_drop(KtCtx *ctx, KtDeviceTensorHandle *dt) {{");
    let _ = writeln!(s, "    if (!ctx) return;");
    let _ = writeln!(s, "    (void)kt_ctx_run(ctx, {pfx}_dev_tensor_drop_thunk, (void *)dt);");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);

    // 10. <pfx>_device_tensor_meta
    let _ = writeln!(s, "typedef struct {{");
    let _ = writeln!(s, "    KtDeviceSessionHandle *sess;");
    let _ = writeln!(s, "    KtDeviceTensorHandle *dt;");
    let _ = writeln!(s, "    uint16_t *out_dtype;");
    let _ = writeln!(s, "    uint32_t *out_ndim;");
    let _ = writeln!(s, "    int64_t *out_shape;");
    let _ = writeln!(s, "    uint32_t shape_cap;");
    let _ = writeln!(s, "    int invalid;");
    let _ = writeln!(s, "}} {pfx}_DevTensorMetaFrame;");
    let _ = writeln!(s);
    let _ = writeln!(s, "static void {pfx}_dev_tensor_meta_thunk(KtCtx *c, void *arg) {{");
    let _ = writeln!(s, "    {pfx}_DevTensorMetaFrame *f = ({pfx}_DevTensorMetaFrame *)arg;");
    let _ = writeln!(s, "    int32_t dst = kt_device_tensor_meta(c, (const KtDeviceSession *)(const void *)f->sess, (const KtDeviceTensor *)(const void *)f->dt, f->out_dtype, f->out_ndim, f->out_shape, f->shape_cap);");
    let _ = writeln!(s, "    if (dst != KT_DEV_ERR_OK) {{");
    let _ = writeln!(s, "        c->error = (KtError){{ KT_ERR_INVALID, 0u, \"device_tensor_meta: invalid, closed, or mismatched-session device tensor\" }};");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    c->error = (KtError){{ 0u, 0u, NULL }};");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(s, "int32_t {pfx}_device_tensor_meta(KtCtx *ctx, KtDeviceSessionHandle *sess, KtDeviceTensorHandle *dt, uint16_t *out_dtype, uint32_t *out_ndim, int64_t *out_shape, uint32_t shape_cap);");
    let _ = writeln!(s, "int32_t {pfx}_device_tensor_meta(KtCtx *ctx, KtDeviceSessionHandle *sess, KtDeviceTensorHandle *dt, uint16_t *out_dtype, uint32_t *out_ndim, int64_t *out_shape, uint32_t shape_cap) {{");
    let _ = writeln!(s, "    if (!ctx) return KT_STATUS_TRAP;");
    let _ = writeln!(s, "    {pfx}_DevTensorMetaFrame frame;");
    let _ = writeln!(s, "    frame.sess = sess;");
    let _ = writeln!(s, "    frame.dt = dt;");
    let _ = writeln!(s, "    frame.out_dtype = out_dtype;");
    let _ = writeln!(s, "    frame.out_ndim = out_ndim;");
    let _ = writeln!(s, "    frame.out_shape = out_shape;");
    let _ = writeln!(s, "    frame.shape_cap = shape_cap;");
    let _ = writeln!(s, "    frame.invalid = 0;");
    let _ = writeln!(s, "    int32_t st = kt_ctx_run(ctx, {pfx}_dev_tensor_meta_thunk, &frame);");
    let _ = writeln!(s, "    if (st != KT_STATUS_OK) return st;");
    let _ = writeln!(s, "    return frame.invalid ? KT_STATUS_INVALID : KT_STATUS_OK;");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);

    // 11. <pfx>_device_stats
    let _ = writeln!(s, "typedef struct {{");
    let _ = writeln!(s, "    KtDeviceSessionHandle *sess;");
    let _ = writeln!(s, "    KaStats out;");
    let _ = writeln!(s, "    int invalid;");
    let _ = writeln!(s, "}} {pfx}_DevStatsFrame;");
    let _ = writeln!(s);
    let _ = writeln!(s, "static void {pfx}_dev_stats_thunk(KtCtx *c, void *arg) {{");
    let _ = writeln!(s, "    {pfx}_DevStatsFrame *f = ({pfx}_DevStatsFrame *)arg;");
    let _ = writeln!(s, "    int32_t dst = kt_device_session_stats(c, (const KtDeviceSession *)(const void *)f->sess, &f->out);");
    let _ = writeln!(s, "    if (dst != KT_DEV_ERR_OK) {{");
    let _ = writeln!(s, "        c->error = (KtError){{ KT_ERR_INVALID, 0u, \"device_stats: invalid or closed session\" }};");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    c->error = (KtError){{ 0u, 0u, NULL }};");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(s, "int32_t {pfx}_device_stats(KtCtx *ctx, KtDeviceSessionHandle *sess, uint64_t *out_live_bytes, uint64_t *out_live_buffers, uint64_t *out_submissions, uint64_t *out_donations_hit, uint64_t *out_donations_miss);");
    let _ = writeln!(s, "int32_t {pfx}_device_stats(KtCtx *ctx, KtDeviceSessionHandle *sess, uint64_t *out_live_bytes, uint64_t *out_live_buffers, uint64_t *out_submissions, uint64_t *out_donations_hit, uint64_t *out_donations_miss) {{");
    let _ = writeln!(s, "    if (!ctx) return KT_STATUS_TRAP;");
    let _ = writeln!(s, "    {pfx}_DevStatsFrame frame;");
    let _ = writeln!(s, "    frame.sess = sess;");
    let _ = writeln!(s, "    memset(&frame.out, 0, sizeof frame.out);");
    let _ = writeln!(s, "    frame.invalid = 0;");
    let _ = writeln!(s, "    int32_t st = kt_ctx_run(ctx, {pfx}_dev_stats_thunk, &frame);");
    let _ = writeln!(s, "    if (st != KT_STATUS_OK) return st;");
    let _ = writeln!(s, "    if (frame.invalid) return KT_STATUS_INVALID;");
    let _ = writeln!(s, "    if (out_live_bytes) *out_live_bytes = frame.out.live_bytes;");
    let _ = writeln!(s, "    if (out_live_buffers) *out_live_buffers = frame.out.live_buffers;");
    let _ = writeln!(s, "    if (out_submissions) *out_submissions = frame.out.submissions;");
    let _ = writeln!(s, "    if (out_donations_hit) *out_donations_hit = frame.out.donations_hit;");
    let _ = writeln!(s, "    if (out_donations_miss) *out_donations_miss = frame.out.donations_miss;");
    let _ = writeln!(s, "    return KT_STATUS_OK;");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);

    // 12. <pfx>_device_kernel_run
    let _ = writeln!(s, "typedef struct {{");
    let _ = writeln!(s, "    KtDeviceSessionHandle *sess;");
    let _ = writeln!(s, "    uint32_t kernel_idx;");
    let _ = writeln!(s, "    KtDeviceTensorHandle *const *inputs;");
    let _ = writeln!(s, "    const uint8_t *donate_mask;");
    let _ = writeln!(s, "    uint32_t n_inputs;");
    let _ = writeln!(s, "    KtDeviceTensorHandle **outputs;");
    let _ = writeln!(s, "    uint32_t n_outputs;");
    let _ = writeln!(s, "    int invalid;");
    let _ = writeln!(s, "}} {pfx}_DevKernelRunFrame;");
    let _ = writeln!(s);
    let _ = writeln!(s, "static void {pfx}_dev_kernel_run_thunk(KtCtx *c, void *arg) {{");
    let _ = writeln!(s, "    {pfx}_DevKernelRunFrame *f = ({pfx}_DevKernelRunFrame *)arg;");
    let _ = writeln!(s, "    KtDeviceSession *s = (KtDeviceSession *)(void *)f->sess;");
    let _ = writeln!(s, "    if (!kt_device_session_valid(c, s)) {{");
    let _ = writeln!(s, "        c->error = (KtError){{ KT_ERR_INVALID, 0u, \"device_kernel_run: invalid or closed session\" }};");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    if ((size_t)f->kernel_idx >= KT_C11_NKERNELS) {{");
    let _ = writeln!(s, "        c->error = (KtError){{ KT_ERR_INVALID, 0u, \"device_kernel_run: unknown kernel index\" }};");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    const KtKernelSpec *spec = &kt_c11_kernels[f->kernel_idx];");
    let _ = writeln!(s, "    if (f->n_inputs != spec->n_inputs || f->n_outputs != spec->n_user_outputs) {{");
    let _ = writeln!(s, "        c->error = (KtError){{ KT_ERR_INVALID, 0u, \"device_kernel_run: kernel arity mismatch\" }};");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    if ((f->n_inputs > 0u && !f->inputs) || (f->n_outputs > 0u && !f->outputs)) {{");
    let _ = writeln!(s, "        c->error = (KtError){{ KT_ERR_INVALID, 0u, \"device_kernel_run: null input/output buffer\" }};");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    if (f->n_inputs > 64u || f->n_outputs > 64u) {{");
    let _ = writeln!(s, "        c->error = (KtError){{ KT_ERR_INVALID, 0u, \"device_kernel_run: kernel arity exceeds 64\" }};");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    KtDeviceTensor *in_ptrs[64];");
    let _ = writeln!(s, "    uint8_t own_mask[64];");
    let _ = writeln!(s, "    KtDeviceTensor *out_ptrs[64];");
    let _ = writeln!(s, "    for (uint32_t i = 0u; i < f->n_inputs; i++) {{");
    let _ = writeln!(s, "        KtDeviceTensor *t = (KtDeviceTensor *)(void *)f->inputs[i];");
    let _ = writeln!(s, "        if (!kt_device_tensor_valid_for(c, s, t)) {{");
    let _ = writeln!(s, "            c->error = (KtError){{ KT_ERR_INVALID, 0u, \"device_kernel_run: input tensor is invalid, closed, or belongs to another session\" }};");
    let _ = writeln!(s, "            f->invalid = 1;");
    let _ = writeln!(s, "            return;");
    let _ = writeln!(s, "        }}");
    let _ = writeln!(s, "        in_ptrs[i] = t;");
    let _ = writeln!(s, "        own_mask[i] = (f->donate_mask && f->donate_mask[i] != 0u) ? 1u : 0u;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    for (uint32_t i = 0u; i < f->n_inputs; i++) {{");
    let _ = writeln!(s, "        if (!own_mask[i]) continue;");
    let _ = writeln!(s, "        for (uint32_t j = 0u; j < f->n_inputs; j++) {{");
    let _ = writeln!(s, "            if (j != i && in_ptrs[j] == in_ptrs[i]) {{");
    let _ = writeln!(s, "                c->error = (KtError){{ KT_ERR_INVALID, 0u, \"device_kernel_run: cannot donate an input tensor that is aliased in the same call\" }};");
    let _ = writeln!(s, "                f->invalid = 1;");
    let _ = writeln!(s, "                return;");
    let _ = writeln!(s, "            }}");
    let _ = writeln!(s, "        }}");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    KtDeviceProgram *prog = NULL;");
    let _ = writeln!(s, "    KtHeader *err = NULL;");
    let _ = writeln!(s, "    int32_t cst = kt_device_compile_cached(c, s, spec, &prog, &err);");
    let _ = writeln!(s, "    if (cst != KT_DEV_ERR_OK || !prog) {{");
    let _ = writeln!(s, "        (void)kt_device_set_last_error(c, err, \"device_kernel_run: compile failed\");");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    if (err) {{ kt_drop(c, err); err = NULL; }}");
    let _ = writeln!(s, "    int32_t rst = kt_device_run(c, s, prog, f->n_inputs ? in_ptrs : NULL, f->donate_mask ? own_mask : NULL, f->n_inputs, f->n_outputs ? out_ptrs : NULL, f->n_outputs, &err);");
    let _ = writeln!(s, "    if (rst != KT_DEV_ERR_OK) {{");
    let _ = writeln!(s, "        (void)kt_device_set_last_error(c, err, \"device_kernel_run: execute failed\");");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    if (err) kt_drop(c, err);");
    let _ = writeln!(s, "    for (uint32_t o = 0u; o < f->n_outputs; o++) {{");
    let _ = writeln!(s, "        f->outputs[o] = (KtDeviceTensorHandle *)(void *)out_ptrs[o];");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    c->error = (KtError){{ 0u, 0u, NULL }};");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(s, "int32_t {pfx}_device_kernel_run(KtCtx *ctx, KtDeviceSessionHandle *sess, uint32_t kernel_idx, KtDeviceTensorHandle *const *inputs, const uint8_t *donate_mask, uint32_t n_inputs, KtDeviceTensorHandle **outputs, uint32_t n_outputs);");
    let _ = writeln!(s, "int32_t {pfx}_device_kernel_run(KtCtx *ctx, KtDeviceSessionHandle *sess, uint32_t kernel_idx, KtDeviceTensorHandle *const *inputs, const uint8_t *donate_mask, uint32_t n_inputs, KtDeviceTensorHandle **outputs, uint32_t n_outputs) {{");
    let _ = writeln!(s, "    if (!ctx) return KT_STATUS_TRAP;");
    let _ = writeln!(s, "    {pfx}_DevKernelRunFrame frame;");
    let _ = writeln!(s, "    frame.sess = sess;");
    let _ = writeln!(s, "    frame.kernel_idx = kernel_idx;");
    let _ = writeln!(s, "    frame.inputs = inputs;");
    let _ = writeln!(s, "    frame.donate_mask = donate_mask;");
    let _ = writeln!(s, "    frame.n_inputs = n_inputs;");
    let _ = writeln!(s, "    frame.outputs = outputs;");
    let _ = writeln!(s, "    frame.n_outputs = n_outputs;");
    let _ = writeln!(s, "    frame.invalid = 0;");
    let _ = writeln!(s, "    int32_t st = kt_ctx_run(ctx, {pfx}_dev_kernel_run_thunk, &frame);");
    let _ = writeln!(s, "    if (st != KT_STATUS_OK) return st;");
    let _ = writeln!(s, "    return frame.invalid ? KT_STATUS_INVALID : KT_STATUS_OK;");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);

    // 13. Per-kernel direct device-resident wrappers <pfx>_kernel_<name>
    for k in device_kernels {
        let kn = c_ident(&k.name);
        let mut params = vec!["KtCtx *ctx".to_string(), "KtDeviceSessionHandle *sess".to_string()];
        for i in 0..k.n_inputs {
            params.push(format!("KtDeviceTensorHandle *in{i}"));
        }
        for o in 0..k.n_outputs {
            params.push(format!("KtDeviceTensorHandle **out{o}"));
        }
        let sig = format!("int32_t {pfx}_kernel_{kn}({})", params.join(", "));
        let _ = writeln!(s, "{sig};");
        let _ = writeln!(s, "{sig} {{");
        if k.n_outputs > 0 {
            let null_checks: Vec<String> = (0..k.n_outputs).map(|o| format!("!out{o}")).collect();
            let _ = writeln!(s, "    if ({}) {{", null_checks.join(" || "));
            let _ = writeln!(s, "        return {pfx}_device_kernel_run(ctx, sess, {}u, NULL, NULL, {}u, NULL, {}u);", k.index, k.n_inputs, k.n_outputs);
            let _ = writeln!(s, "    }}");
        }
        if k.n_inputs > 0 {
            let ins: Vec<String> = (0..k.n_inputs).map(|i| format!("in{i}")).collect();
            let _ = writeln!(s, "    KtDeviceTensorHandle *ins[{}] = {{ {} }};", k.n_inputs, ins.join(", "));
        }
        if k.n_outputs > 0 {
            let _ = writeln!(s, "    KtDeviceTensorHandle *outs[{}] = {{ NULL }};", k.n_outputs);
        }
        let in_arg = if k.n_inputs > 0 { "ins" } else { "NULL" };
        let out_arg = if k.n_outputs > 0 { "outs" } else { "NULL" };
        let _ = writeln!(
            s,
            "    int32_t st = {pfx}_device_kernel_run(ctx, sess, {}u, {in_arg}, NULL, {}u, {out_arg}, {}u);",
            k.index, k.n_inputs, k.n_outputs
        );
        let _ = writeln!(s, "    if (st != KT_STATUS_OK) return st;");
        for o in 0..k.n_outputs {
            let _ = writeln!(s, "    *out{o} = outs[{o}];");
        }
        let _ = writeln!(s, "    return KT_STATUS_OK;");
        let _ = writeln!(s, "}}");
        let _ = writeln!(s);
    }
    s
}

/// Emit a strict-C11 DLPack v1.0 bridge shim for a shared Ker module exporting tensors.
///
/// The emitted C unit includes `rt_tensor.h` and implements the four context-isolated
/// C ABI entry points declared by [`emit_c_header`]:
/// - `<pfx>_tensor_from_dlpack`: copy-by-default import via `kt_tensor_try_from_dlpack_copy(ctx, src, 1)`
///   with guaranteed exactly-once foreign deleter invocation on every path.
/// - `<pfx>_tensor_to_dlpack`: legacy export that always copies (a `DLManagedTensor` has no
///   read-only flag), slab-decoupled and safe to destroy on any thread even after `kt_ctx_free(ctx)`.
///   `<pfx>_tensor_to_dlpack_versioned` with `force_copy == 0` is the zero-copy, read-only path.
/// - `<pfx>_tensor_meta`: non-copying dtype/ndim/shape inspection.
/// - `<pfx>_tensor_drop`: safe context-validated tensor handle release.
pub fn emit_dlpack_c_shim(module: &str) -> String {
    let pfx = c_ident(module);
    let mut s = String::new();
    let _ = writeln!(s, "/* Generated by ker --emit-dlpack-shim for module `{}` (ABI v{KER_EXPORT_ABI_VERSION}). */", c_comment_safe(module));
    let _ = writeln!(s, "#include \"rt_tensor.h\"");
    let _ = writeln!(s, "#include <string.h>");
    let _ = writeln!(s);
    let _ = writeln!(s, "#ifndef KER_RT_STATUS_DEFINED");
    let _ = writeln!(s, "#define KER_RT_STATUS_DEFINED");
    let _ = writeln!(s, "enum {{ KT_STATUS_OK = 0, KT_STATUS_ABORT = 1, KT_STATUS_YIELD = 2, KT_STATUS_TRAP = 3 }};");
    let _ = writeln!(s, "#endif");
    let _ = writeln!(s, "#ifndef KER_RT_STATUS_INVALID_DEFINED");
    let _ = writeln!(s, "#define KER_RT_STATUS_INVALID_DEFINED");
    let _ = writeln!(s, "enum {{ KT_STATUS_INVALID = 4 }};");
    let _ = writeln!(s, "#endif");
    let _ = writeln!(s, "#ifndef KER_KT_HANDLE_DEFINED");
    let _ = writeln!(s, "#define KER_KT_HANDLE_DEFINED");
    let _ = writeln!(s, "typedef KtOpaqueHandle *KtHandle;");
    let _ = writeln!(s, "#endif");
    let _ = writeln!(s);
    let _ = writeln!(s, "static void {pfx}_dlpack_consume_unentered(DLManagedTensor *src) {{");
    let _ = writeln!(s, "    if (src && src->deleter) {{");
    let _ = writeln!(s, "        void (*del)(DLManagedTensor *) = src->deleter;");
    let _ = writeln!(s, "        src->deleter = NULL;");
    let _ = writeln!(s, "        del(src);");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(s, "static void {pfx}_dlpack_consume_versioned_unentered(DLManagedTensorVersioned *src) {{");
    let _ = writeln!(s, "    if (src && src->deleter) {{");
    let _ = writeln!(s, "        void (*del)(DLManagedTensorVersioned *) = src->deleter;");
    let _ = writeln!(s, "        src->deleter = NULL;");
    let _ = writeln!(s, "        del(src);");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(s, "typedef struct {{");
    let _ = writeln!(s, "    DLManagedTensor *src;");
    let _ = writeln!(s, "    KtHandle out;");
    let _ = writeln!(s, "    const char *err;");
    let _ = writeln!(s, "    int has_out;");
    let _ = writeln!(s, "    int entered;");
    let _ = writeln!(s, "    int invalid;");
    let _ = writeln!(s, "}} {pfx}_FromDlpackFrame;");
    let _ = writeln!(s);
    let _ = writeln!(s, "static void {pfx}_from_dlpack_thunk(KtCtx *c, void *arg) {{");
    let _ = writeln!(s, "    {pfx}_FromDlpackFrame *f = ({pfx}_FromDlpackFrame *)arg;");
    let _ = writeln!(s, "    f->entered = 1;");
    let _ = writeln!(s, "    if (!f->has_out) {{");
    let _ = writeln!(s, "        {pfx}_dlpack_consume_unentered(f->src);");
    let _ = writeln!(s, "        c->error = (KtError){{ KT_ERR_INVALID, 0u, \"dlpack: null out_handle\" }};");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    KtTensor *t = kt_tensor_try_from_dlpack_copy(c, f->src, 1, &f->err);");
    let _ = writeln!(s, "    if (!t) {{");
    let _ = writeln!(s, "        c->error = (KtError){{ KT_ERR_INVALID, 0u, f->err ? f->err : \"dlpack: invalid tensor\" }};");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    kt_handle_issue(c, &t->h);");
    let _ = writeln!(s, "    c->error = (KtError){{ 0u, 0u, NULL }};");
    let _ = writeln!(s, "    f->out = (KtHandle)(void *)t;");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(s, "int32_t {pfx}_tensor_from_dlpack(KtCtx *ctx, DLManagedTensor *src, KtHandle *out_handle);");
    let _ = writeln!(s, "int32_t {pfx}_tensor_from_dlpack(KtCtx *ctx, DLManagedTensor *src, KtHandle *out_handle) {{");
    let _ = writeln!(s, "    if (!ctx) {{");
    let _ = writeln!(s, "        {pfx}_dlpack_consume_unentered(src);");
    let _ = writeln!(s, "        return KT_STATUS_TRAP;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    {pfx}_FromDlpackFrame frame;");
    let _ = writeln!(s, "    frame.src = src;");
    let _ = writeln!(s, "    frame.out = NULL;");
    let _ = writeln!(s, "    frame.err = NULL;");
    let _ = writeln!(s, "    frame.has_out = (out_handle != NULL);");
    let _ = writeln!(s, "    frame.entered = 0;");
    let _ = writeln!(s, "    frame.invalid = 0;");
    let _ = writeln!(s, "    int32_t st = kt_ctx_run(ctx, {pfx}_from_dlpack_thunk, &frame);");
    let _ = writeln!(s, "    if (!frame.entered) {{");
    let _ = writeln!(s, "        {pfx}_dlpack_consume_unentered(src);");
    let _ = writeln!(s, "        return st == KT_STATUS_OK ? KT_STATUS_TRAP : st;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    if (st != KT_STATUS_OK) {{");
    let _ = writeln!(s, "        return st;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    if (frame.invalid) {{");
    let _ = writeln!(s, "        return KT_STATUS_INVALID;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    *out_handle = frame.out;");
    let _ = writeln!(s, "    return KT_STATUS_OK;");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(s, "typedef struct {{");
    let _ = writeln!(s, "    DLManagedTensorVersioned *src;");
    let _ = writeln!(s, "    KtHandle out;");
    let _ = writeln!(s, "    const char *err;");
    let _ = writeln!(s, "    int has_out;");
    let _ = writeln!(s, "    int entered;");
    let _ = writeln!(s, "    int invalid;");
    let _ = writeln!(s, "}} {pfx}_FromDlpackVersionedFrame;");
    let _ = writeln!(s);
    let _ = writeln!(s, "static void {pfx}_from_dlpack_versioned_thunk(KtCtx *c, void *arg) {{");
    let _ = writeln!(s, "    {pfx}_FromDlpackVersionedFrame *f = ({pfx}_FromDlpackVersionedFrame *)arg;");
    let _ = writeln!(s, "    f->entered = 1;");
    let _ = writeln!(s, "    if (!f->has_out) {{");
    let _ = writeln!(s, "        {pfx}_dlpack_consume_versioned_unentered(f->src);");
    let _ = writeln!(s, "        c->error = (KtError){{ KT_ERR_INVALID, 0u, \"dlpack: null out_handle\" }};");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    KtTensor *t = kt_tensor_try_from_dlpack_versioned_copy(c, f->src, 1, &f->err);");
    let _ = writeln!(s, "    if (!t) {{");
    let _ = writeln!(s, "        c->error = (KtError){{ KT_ERR_INVALID, 0u, f->err ? f->err : \"dlpack: invalid versioned tensor\" }};");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    kt_handle_issue(c, &t->h);");
    let _ = writeln!(s, "    c->error = (KtError){{ 0u, 0u, NULL }};");
    let _ = writeln!(s, "    f->out = (KtHandle)(void *)t;");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(s, "int32_t {pfx}_tensor_from_dlpack_versioned(KtCtx *ctx, DLManagedTensorVersioned *src, KtHandle *out_handle);");
    let _ = writeln!(s, "int32_t {pfx}_tensor_from_dlpack_versioned(KtCtx *ctx, DLManagedTensorVersioned *src, KtHandle *out_handle) {{");
    let _ = writeln!(s, "    if (!ctx) {{");
    let _ = writeln!(s, "        {pfx}_dlpack_consume_versioned_unentered(src);");
    let _ = writeln!(s, "        return KT_STATUS_TRAP;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    {pfx}_FromDlpackVersionedFrame frame;");
    let _ = writeln!(s, "    frame.src = src;");
    let _ = writeln!(s, "    frame.out = NULL;");
    let _ = writeln!(s, "    frame.err = NULL;");
    let _ = writeln!(s, "    frame.has_out = (out_handle != NULL);");
    let _ = writeln!(s, "    frame.entered = 0;");
    let _ = writeln!(s, "    frame.invalid = 0;");
    let _ = writeln!(s, "    int32_t st = kt_ctx_run(ctx, {pfx}_from_dlpack_versioned_thunk, &frame);");
    let _ = writeln!(s, "    if (!frame.entered) {{");
    let _ = writeln!(s, "        {pfx}_dlpack_consume_versioned_unentered(src);");
    let _ = writeln!(s, "        return st == KT_STATUS_OK ? KT_STATUS_TRAP : st;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    if (st != KT_STATUS_OK) {{");
    let _ = writeln!(s, "        return st;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    if (frame.invalid) {{");
    let _ = writeln!(s, "        return KT_STATUS_INVALID;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    *out_handle = frame.out;");
    let _ = writeln!(s, "    return KT_STATUS_OK;");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(s, "typedef struct {{");
    let _ = writeln!(s, "    KtHandle h;");
    let _ = writeln!(s, "    DLManagedTensor *out;");
    let _ = writeln!(s, "    int force_copy;");
    let _ = writeln!(s, "    int has_out;");
    let _ = writeln!(s, "    int invalid;");
    let _ = writeln!(s, "}} {pfx}_ToDlpackFrame;");
    let _ = writeln!(s);
    let _ = writeln!(s, "static void {pfx}_to_dlpack_thunk(KtCtx *c, void *arg) {{");
    let _ = writeln!(s, "    {pfx}_ToDlpackFrame *f = ({pfx}_ToDlpackFrame *)arg;");
    let _ = writeln!(s, "    if (!f->has_out) {{");
    let _ = writeln!(s, "        c->error = (KtError){{ KT_ERR_INVALID, 0u, \"dlpack: null out_dlm\" }};");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    KtHeader *hdr = (KtHeader *)(void *)f->h;");
    let _ = writeln!(s, "    if (!hdr || !kt_handle_valid(c, hdr) || hdr->desc_id != KT_D_TENSOR) {{");
    let _ = writeln!(s, "        c->error = (KtError){{ KT_ERR_INVALID, 0u, \"dlpack: invalid or non-tensor handle\" }};");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    const KtTensor *t = (const KtTensor *)(const void *)hdr;");
    let _ = writeln!(s, "    f->out = f->force_copy ? kt_tensor_to_dlpack_copy(c, t) : kt_tensor_to_dlpack(c, t);");
    let _ = writeln!(s, "    c->error = (KtError){{ 0u, 0u, NULL }};");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(s, "static int32_t {pfx}_tensor_to_dlpack_impl(KtCtx *ctx, KtHandle h, int force_copy, DLManagedTensor **out_dlm) {{");
    let _ = writeln!(s, "    if (!ctx) {{");
    let _ = writeln!(s, "        return KT_STATUS_TRAP;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    {pfx}_ToDlpackFrame frame;");
    let _ = writeln!(s, "    frame.h = h;");
    let _ = writeln!(s, "    frame.out = NULL;");
    let _ = writeln!(s, "    frame.force_copy = force_copy;");
    let _ = writeln!(s, "    frame.has_out = (out_dlm != NULL);");
    let _ = writeln!(s, "    frame.invalid = 0;");
    let _ = writeln!(s, "    int32_t st = kt_ctx_run(ctx, {pfx}_to_dlpack_thunk, &frame);");
    let _ = writeln!(s, "    if (st != KT_STATUS_OK) {{");
    let _ = writeln!(s, "        return st;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    if (frame.invalid) {{");
    let _ = writeln!(s, "        return KT_STATUS_INVALID;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    *out_dlm = frame.out;");
    let _ = writeln!(s, "    return KT_STATUS_OK;");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(s, "int32_t {pfx}_tensor_to_dlpack(KtCtx *ctx, KtHandle h, DLManagedTensor **out_dlm);");
    let _ = writeln!(s, "int32_t {pfx}_tensor_to_dlpack(KtCtx *ctx, KtHandle h, DLManagedTensor **out_dlm) {{");
    // A legacy DLManagedTensor has no read-only flag, so this export always copies: a
    // zero-copy alias of an outline tensor would let C writes mutate a live Ker value.
    let _ = writeln!(s, "    return {pfx}_tensor_to_dlpack_impl(ctx, h, 1, out_dlm);");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(s, "int32_t {pfx}_tensor_to_dlpack_copy(KtCtx *ctx, KtHandle h, DLManagedTensor **out_dlm);");
    let _ = writeln!(s, "int32_t {pfx}_tensor_to_dlpack_copy(KtCtx *ctx, KtHandle h, DLManagedTensor **out_dlm) {{");
    let _ = writeln!(s, "    return {pfx}_tensor_to_dlpack_impl(ctx, h, 1, out_dlm);");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(s, "typedef struct {{");
    let _ = writeln!(s, "    KtHandle h;");
    let _ = writeln!(s, "    DLManagedTensorVersioned *out;");
    let _ = writeln!(s, "    int force_copy;");
    let _ = writeln!(s, "    int has_out;");
    let _ = writeln!(s, "    int invalid;");
    let _ = writeln!(s, "}} {pfx}_ToDlpackVersionedFrame;");
    let _ = writeln!(s);
    let _ = writeln!(s, "static void {pfx}_to_dlpack_versioned_thunk(KtCtx *c, void *arg) {{");
    let _ = writeln!(s, "    {pfx}_ToDlpackVersionedFrame *f = ({pfx}_ToDlpackVersionedFrame *)arg;");
    let _ = writeln!(s, "    if (!f->has_out) {{");
    let _ = writeln!(s, "        c->error = (KtError){{ KT_ERR_INVALID, 0u, \"dlpack: null out_dlm\" }};");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    KtHeader *hdr = (KtHeader *)(void *)f->h;");
    let _ = writeln!(s, "    if (!hdr || !kt_handle_valid(c, hdr) || hdr->desc_id != KT_D_TENSOR) {{");
    let _ = writeln!(s, "        c->error = (KtError){{ KT_ERR_INVALID, 0u, \"dlpack: invalid or non-tensor handle\" }};");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    f->out = kt_tensor_to_dlpack_versioned(c, (const KtTensor *)(const void *)hdr, f->force_copy);");
    let _ = writeln!(s, "    c->error = (KtError){{ 0u, 0u, NULL }};");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(s, "int32_t {pfx}_tensor_to_dlpack_versioned(KtCtx *ctx, KtHandle h, int force_copy, DLManagedTensorVersioned **out_dlm);");
    let _ = writeln!(s, "int32_t {pfx}_tensor_to_dlpack_versioned(KtCtx *ctx, KtHandle h, int force_copy, DLManagedTensorVersioned **out_dlm) {{");
    let _ = writeln!(s, "    if (!ctx) {{");
    let _ = writeln!(s, "        return KT_STATUS_TRAP;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    {pfx}_ToDlpackVersionedFrame frame;");
    let _ = writeln!(s, "    frame.h = h;");
    let _ = writeln!(s, "    frame.out = NULL;");
    let _ = writeln!(s, "    frame.force_copy = force_copy;");
    let _ = writeln!(s, "    frame.has_out = (out_dlm != NULL);");
    let _ = writeln!(s, "    frame.invalid = 0;");
    let _ = writeln!(s, "    int32_t st = kt_ctx_run(ctx, {pfx}_to_dlpack_versioned_thunk, &frame);");
    let _ = writeln!(s, "    if (st != KT_STATUS_OK) {{");
    let _ = writeln!(s, "        return st;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    if (frame.invalid) {{");
    let _ = writeln!(s, "        return KT_STATUS_INVALID;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    *out_dlm = frame.out;");
    let _ = writeln!(s, "    return KT_STATUS_OK;");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(s, "typedef struct {{");
    let _ = writeln!(s, "    KtHandle h;");
    let _ = writeln!(s, "    uint16_t *out_dtype;");
    let _ = writeln!(s, "    uint32_t *out_ndim;");
    let _ = writeln!(s, "    int64_t *out_shape;");
    let _ = writeln!(s, "    uint32_t shape_cap;");
    let _ = writeln!(s, "    int invalid;");
    let _ = writeln!(s, "}} {pfx}_TensorMetaFrame;");
    let _ = writeln!(s);
    let _ = writeln!(s, "static void {pfx}_tensor_meta_thunk(KtCtx *c, void *arg) {{");
    let _ = writeln!(s, "    {pfx}_TensorMetaFrame *f = ({pfx}_TensorMetaFrame *)arg;");
    let _ = writeln!(s, "    KtHeader *hdr = (KtHeader *)(void *)f->h;");
    let _ = writeln!(s, "    if (!hdr || !kt_handle_valid(c, hdr) || hdr->desc_id != KT_D_TENSOR) {{");
    let _ = writeln!(s, "        c->error = (KtError){{ KT_ERR_INVALID, 0u, \"dlpack: invalid or non-tensor handle\" }};");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    if (!f->out_shape && f->shape_cap > 0u) {{");
    let _ = writeln!(s, "        c->error = (KtError){{ KT_ERR_INVALID, 0u, \"dlpack: null out_shape with nonzero shape_cap\" }};");
    let _ = writeln!(s, "        f->invalid = 1;");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    const KtTensor *t = (const KtTensor *)(const void *)hdr;");
    let _ = writeln!(s, "    uint16_t dt = kt_tensor_dtype(t);");
    let _ = writeln!(s, "    uint32_t nd = kt_tensor_ndim(t);");
    let _ = writeln!(s, "    const int64_t *dims = kt_tensor_dims(t);");
    let _ = writeln!(s, "    if (f->out_dtype) *f->out_dtype = dt;");
    let _ = writeln!(s, "    if (f->out_ndim) *f->out_ndim = nd;");
    let _ = writeln!(s, "    if (f->out_shape) {{");
    let _ = writeln!(s, "        if (f->shape_cap < nd) {{");
    let _ = writeln!(s, "            for (uint32_t i = 0; i < f->shape_cap; i++) f->out_shape[i] = dims[i];");
    let _ = writeln!(s, "            c->error = (KtError){{ KT_ERR_INVALID, 0u, \"dlpack: shape buffer too small\" }};");
    let _ = writeln!(s, "            f->invalid = 1;");
    let _ = writeln!(s, "            return;");
    let _ = writeln!(s, "        }}");
    let _ = writeln!(s, "        for (uint32_t i = 0; i < nd; i++) f->out_shape[i] = dims[i];");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    c->error = (KtError){{ 0u, 0u, NULL }};");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(s, "int32_t {pfx}_tensor_meta(KtCtx *ctx, KtHandle h, uint16_t *out_dtype, uint32_t *out_ndim, int64_t *out_shape, uint32_t shape_cap);");
    let _ = writeln!(s, "int32_t {pfx}_tensor_meta(KtCtx *ctx, KtHandle h, uint16_t *out_dtype, uint32_t *out_ndim, int64_t *out_shape, uint32_t shape_cap) {{");
    let _ = writeln!(s, "    if (!ctx) {{");
    let _ = writeln!(s, "        return KT_STATUS_TRAP;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    {pfx}_TensorMetaFrame frame;");
    let _ = writeln!(s, "    frame.h = h;");
    let _ = writeln!(s, "    frame.out_dtype = out_dtype;");
    let _ = writeln!(s, "    frame.out_ndim = out_ndim;");
    let _ = writeln!(s, "    frame.out_shape = out_shape;");
    let _ = writeln!(s, "    frame.shape_cap = shape_cap;");
    let _ = writeln!(s, "    frame.invalid = 0;");
    let _ = writeln!(s, "    int32_t st = kt_ctx_run(ctx, {pfx}_tensor_meta_thunk, &frame);");
    let _ = writeln!(s, "    if (st != KT_STATUS_OK) {{");
    let _ = writeln!(s, "        return st;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    return frame.invalid ? KT_STATUS_INVALID : KT_STATUS_OK;");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(s, "static void {pfx}_tensor_drop_thunk(KtCtx *c, void *arg) {{");
    let _ = writeln!(s, "    KtHeader *hdr = (KtHeader *)arg;");
    let _ = writeln!(s, "    if (!hdr) return;");
    let _ = writeln!(s, "    if (!kt_handle_valid(c, hdr) || hdr->desc_id != KT_D_TENSOR) {{");
    let _ = writeln!(s, "        kt_trap(c, KT_ERR_INVALID, 0u, \"invalid tensor handle: not a live tensor of this context\");");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    kt_handle_release(c, hdr);");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(s, "void {pfx}_tensor_drop(KtCtx *ctx, KtHandle h);");
    let _ = writeln!(s, "void {pfx}_tensor_drop(KtCtx *ctx, KtHandle h) {{");
    let _ = writeln!(s, "    if (!ctx) {{");
    let _ = writeln!(s, "        return;");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    (void)kt_ctx_run(ctx, {pfx}_tensor_drop_thunk, (void *)h);");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(s, "/* Pure-C PyCapsule destructors (zero libpython link dep, zero Python re-entry");
    let _ = writeln!(s, " * during GC or Py_FinalizeEx). Initialized once from ctypes.pythonapi. */");
    let _ = writeln!(s, "typedef const char *(*{pfx}_PyCapsuleGetNameFn)(void *);");
    let _ = writeln!(s, "typedef void *(*{pfx}_PyCapsuleGetPointerFn)(void *, const char *);");
    let _ = writeln!(s, "static _Atomic({pfx}_PyCapsuleGetNameFn) {pfx}_pycapsule_get_name;");
    let _ = writeln!(s, "static _Atomic({pfx}_PyCapsuleGetPointerFn) {pfx}_pycapsule_get_pointer;");
    let _ = writeln!(s);
    let _ = writeln!(s, "void {pfx}_dlpack_init_pycapsule({pfx}_PyCapsuleGetNameFn get_name, {pfx}_PyCapsuleGetPointerFn get_ptr);");
    let _ = writeln!(s, "void {pfx}_dlpack_init_pycapsule({pfx}_PyCapsuleGetNameFn get_name, {pfx}_PyCapsuleGetPointerFn get_ptr) {{");
    let _ = writeln!(s, "    if (get_name) {{");
    let _ = writeln!(s, "        atomic_store_explicit(&{pfx}_pycapsule_get_name, get_name, memory_order_release);");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "    if (get_ptr) {{");
    let _ = writeln!(s, "        atomic_store_explicit(&{pfx}_pycapsule_get_pointer, get_ptr, memory_order_release);");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(s, "const char *{pfx}_dlpack_name_legacy(void);");
    let _ = writeln!(s, "const char *{pfx}_dlpack_name_legacy(void) {{ return \"dltensor\"; }}");
    let _ = writeln!(s, "const char *{pfx}_dlpack_name_versioned(void);");
    let _ = writeln!(s, "const char *{pfx}_dlpack_name_versioned(void) {{ return \"dltensor_versioned\"; }}");
    let _ = writeln!(s, "const char *{pfx}_dlpack_name_used_legacy(void);");
    let _ = writeln!(s, "const char *{pfx}_dlpack_name_used_legacy(void) {{ return \"used_dltensor\"; }}");
    let _ = writeln!(s, "const char *{pfx}_dlpack_name_used_versioned(void);");
    let _ = writeln!(s, "const char *{pfx}_dlpack_name_used_versioned(void) {{ return \"used_dltensor_versioned\"; }}");
    let _ = writeln!(s);
    let _ = writeln!(s, "void {pfx}_dlpack_delete_legacy(DLManagedTensor *dlm);");
    let _ = writeln!(s, "void {pfx}_dlpack_delete_legacy(DLManagedTensor *dlm) {{");
    let _ = writeln!(s, "    {pfx}_dlpack_consume_unentered(dlm);");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(s, "void {pfx}_dlpack_delete_versioned(DLManagedTensorVersioned *dlm);");
    let _ = writeln!(s, "void {pfx}_dlpack_delete_versioned(DLManagedTensorVersioned *dlm) {{");
    let _ = writeln!(s, "    {pfx}_dlpack_consume_versioned_unentered(dlm);");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(s, "void {pfx}_dlpack_pycapsule_dtor(void *cap);");
    let _ = writeln!(s, "void {pfx}_dlpack_pycapsule_dtor(void *cap) {{");
    let _ = writeln!(s, "    if (!cap) return;");
    let _ = writeln!(s, "    {pfx}_PyCapsuleGetNameFn get_name = atomic_load_explicit(&{pfx}_pycapsule_get_name, memory_order_acquire);");
    let _ = writeln!(s, "    {pfx}_PyCapsuleGetPointerFn get_ptr = atomic_load_explicit(&{pfx}_pycapsule_get_pointer, memory_order_acquire);");
    let _ = writeln!(s, "    if (!get_name || !get_ptr) return;");
    let _ = writeln!(s, "    const char *name = get_name(cap);");
    let _ = writeln!(s, "    if (!name || strcmp(name, \"dltensor\") != 0) return;");
    let _ = writeln!(s, "    DLManagedTensor *dlm = (DLManagedTensor *)get_ptr(cap, \"dltensor\");");
    let _ = writeln!(s, "    if (!dlm) return;");
    let _ = writeln!(s, "    void (*del)(DLManagedTensor *) = dlm->deleter;");
    let _ = writeln!(s, "    if (del) {{");
    let _ = writeln!(s, "        dlm->deleter = NULL;");
    let _ = writeln!(s, "        del(dlm);");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s);
    let _ = writeln!(s, "void {pfx}_dlpack_versioned_pycapsule_dtor(void *cap);");
    let _ = writeln!(s, "void {pfx}_dlpack_versioned_pycapsule_dtor(void *cap) {{");
    let _ = writeln!(s, "    if (!cap) return;");
    let _ = writeln!(s, "    {pfx}_PyCapsuleGetNameFn get_name = atomic_load_explicit(&{pfx}_pycapsule_get_name, memory_order_acquire);");
    let _ = writeln!(s, "    {pfx}_PyCapsuleGetPointerFn get_ptr = atomic_load_explicit(&{pfx}_pycapsule_get_pointer, memory_order_acquire);");
    let _ = writeln!(s, "    if (!get_name || !get_ptr) return;");
    let _ = writeln!(s, "    const char *name = get_name(cap);");
    let _ = writeln!(s, "    if (!name || strcmp(name, \"dltensor_versioned\") != 0) return;");
    let _ = writeln!(s, "    DLManagedTensorVersioned *dlm = (DLManagedTensorVersioned *)get_ptr(cap, \"dltensor_versioned\");");
    let _ = writeln!(s, "    if (!dlm) return;");
    let _ = writeln!(s, "    void (*del)(DLManagedTensorVersioned *) = dlm->deleter;");
    let _ = writeln!(s, "    if (del) {{");
    let _ = writeln!(s, "        dlm->deleter = NULL;");
    let _ = writeln!(s, "        del(dlm);");
    let _ = writeln!(s, "    }}");
    let _ = writeln!(s, "}}");
    s
}

/// Emit a self-contained, strict-C11 embedder header (`KtHeader` remains opaque).
pub fn emit_c_header(module: &str, abi_hash: &str, exports: &[ExportSig]) -> String {
    emit_c_header_with_device(module, abi_hash, exports, false, &[])
}

/// Emit a self-contained, strict-C11 embedder header with optional v1.2
/// device-session, `kDLMetal`/device DLPack, and direct `@kernel` declarations.
pub fn emit_c_header_with_device(
    module: &str,
    abi_hash: &str,
    exports: &[ExportSig],
    has_device: bool,
    device_kernels: &[DeviceKernelAbi],
) -> String {
    let pfx = c_ident(module);
    let guard = format!("KER_EMBED_{}_H", pfx.to_ascii_uppercase());
    let uses_dlpack = exports_use_tensors(exports) || has_device;
    let mut s = String::new();
    let _ = writeln!(s, "/* Generated by ker --emit-header (ABI v{KER_EXPORT_ABI_VERSION}, hash {}). */", c_comment_safe(abi_hash));
    let _ = writeln!(s, "#ifndef {guard}");
    let _ = writeln!(s, "#define {guard}");
    let _ = writeln!(s);
    let _ = writeln!(s, "#include <stddef.h>");
    let _ = writeln!(s, "#include <stdint.h>");
    let _ = writeln!(s);
    let _ = writeln!(s, "#ifdef __cplusplus");
    let _ = writeln!(s, "extern \"C\" {{");
    let _ = writeln!(s, "#endif");
    let _ = writeln!(s);
    let _ = writeln!(s, "#define KER_EXPORT_ABI_VERSION {KER_EXPORT_ABI_VERSION}u");
    let _ = writeln!(s, "#define KER_EXPORT_ABI_HASH {}", c_str_lit(abi_hash));
    let _ = writeln!(s);
    let _ = writeln!(s, "#ifndef KER_RT_STATUS_DEFINED");
    let _ = writeln!(s, "#define KER_RT_STATUS_DEFINED");
    let _ = writeln!(s, "enum {{ KT_STATUS_OK = 0, KT_STATUS_ABORT = 1, KT_STATUS_YIELD = 2, KT_STATUS_TRAP = 3 }};");
    let _ = writeln!(s, "#endif");
    let _ = writeln!(s);
    let _ = writeln!(s, "typedef struct KtCtx KtCtx;");
    let _ = writeln!(s, "typedef struct KtOpaqueHandle KtOpaqueHandle;");
    let _ = writeln!(s, "/* The same tags and members as the library's own definitions (C11 6.2.7). */");
    let _ = writeln!(s, "#ifndef KER_EXPORT_ABI_TYPES");
    let _ = writeln!(s, "#define KER_EXPORT_ABI_TYPES");
    let _ = writeln!(s, "typedef struct KtAbiDual {{ double primal; double tangent; }} KtAbiDual;");
    let _ = writeln!(s, "typedef struct KtBytesView {{ const uint8_t *data; size_t len; }} KtBytesView;");
    let _ = writeln!(s, "typedef struct KtF64Slice {{ const double *data; size_t len; }} KtF64Slice;");
    let _ = writeln!(s, "#endif");
    let _ = writeln!(s);
    let _ = writeln!(s, "KtCtx *kt_ctx_new(void);");
    let _ = writeln!(s, "/* A KtCtx is pinned to the thread that created it: call into it, and free it,");
    let _ = writeln!(s, " * only from that thread. A call from any other thread runs nothing and returns");
    let _ = writeln!(s, " * KT_STATUS_TRAP; kt_ctx_error on that thread then reports code 4 (KT_ERR_THREAD)");
    let _ = writeln!(s, " * with a message naming the cause, and the context is not poisoned. kt_ctx_free from");
    let _ = writeln!(s, " * another thread does nothing. Exported DLPack capsules are not pinned. */");
    let _ = writeln!(s, "void kt_ctx_free(KtCtx *ctx);");
    let _ = writeln!(s, "int32_t kt_ctx_poisoned(const KtCtx *ctx);");
    let _ = writeln!(s, "int32_t kt_ctx_error(const KtCtx *ctx, uint32_t *code, uint32_t *span, const char **message);");
    let _ = writeln!(s, "void kt_ctx_abort_discard(KtCtx *ctx);");
    let _ = writeln!(s, "/* Every KtOpaqueHandle an export returns is owned by the caller: release it");
    let _ = writeln!(s, " * once with kt_handle_drop on the same context (NULL is a no-op). Passing a");
    let _ = writeln!(s, " * NULL, dropped or wrong-type handle to an export, or one to an object this");
    let _ = writeln!(s, " * context has not returned, traps (KT_STATUS_TRAP, KT_ERR_INVALID); so does");
    let _ = writeln!(s, " * dropping a handle this context does not own. A value with no fields (such as");
    let _ = writeln!(s, " * None) is one object in every context that returns it. */");
    let _ = writeln!(s, "int32_t kt_handle_drop(KtCtx *ctx, KtOpaqueHandle *handle);");
    let _ = writeln!(s);
    if uses_dlpack {
        emit_dlpack_header_decls(&mut s, &pfx);
    }
    if has_device {
        emit_device_header_decls(&mut s, &pfx, device_kernels);
    }
    for ex in exports {
        if let Some(doc) = &ex.doc {
            let _ = writeln!(s, "/* {} */", c_comment_safe(doc));
        }
        let mut params = vec!["KtCtx *ctx".to_string()];
        let decl = |ty: &AbiTy, name: &str| {
            let t = c_type(ty);
            if t.ends_with('*') { format!("{t}{name}") } else { format!("{t} {name}") }
        };
        for p in &ex.params {
            params.push(decl(&p.ty, &c_ident(&p.name)));
        }
        if ex.ret != AbiTy::Unit {
            params.push(decl(&ex.ret, "*out"));
        }
        let _ = writeln!(s, "int32_t {}({});", c_ident(&ex.c_symbol), params.join(", "));
    }
    let _ = writeln!(s);
    let _ = writeln!(s, "#ifdef __cplusplus");
    let _ = writeln!(s, "}}");
    let _ = writeln!(s, "#endif");
    let _ = writeln!(s);
    let _ = writeln!(s, "#endif /* {guard} */");
    s
}

/// Emit a typed Python 3 `ctypes` module wrapping a `--shared` Ker library.
pub fn emit_python_wrapper(module: &str, lib_filename: &str, abi_hash: &str, exports: &[ExportSig]) -> String {
    emit_python_wrapper_with_device(module, lib_filename, abi_hash, exports, false, &[])
}

/// Emit a typed Python 3 `ctypes` module wrapping a `--shared` Ker library,
/// including `KerDeviceSession` and `KerDeviceTensor` when `has_device` is true.
pub fn emit_python_wrapper_with_device(
    module: &str,
    lib_filename: &str,
    abi_hash: &str,
    exports: &[ExportSig],
    has_device: bool,
    device_kernels: &[DeviceKernelAbi],
) -> String {
    let pfx = c_ident(module);
    let uses_handles = exports
        .iter()
        .any(|e| matches!(e.ret, AbiTy::OpaqueHandle(_)) || e.params.iter().any(|p| matches!(p.ty, AbiTy::OpaqueHandle(_))));
    let uses_dlpack = exports_use_tensors(exports) || has_device;
    let mut s = String::new();
    let mod_doc = format!("Generated Python wrapper for Ker module `{}` (ABI v{KER_EXPORT_ABI_VERSION}, hash {}).", c_comment_safe(module), c_comment_safe(abi_hash));
    let _ = writeln!(s, "{}", py_str_lit(&mod_doc));
    let _ = writeln!(s, "from __future__ import annotations");
    let _ = writeln!(s);
    let _ = writeln!(s, "import ctypes");
    let _ = writeln!(s, "import weakref");
    let _ = writeln!(s, "from array import array as _py_array");
    let _ = writeln!(s, "from dataclasses import dataclass");
    let _ = writeln!(s, "from pathlib import Path");
    let _ = writeln!(s, "from typing import Optional, Sequence, Tuple, Union");
    let _ = writeln!(s);
    let _ = writeln!(s, "ABI_VERSION = {KER_EXPORT_ABI_VERSION}");
    let _ = writeln!(s, "ABI_HASH = {}", py_str_lit(abi_hash));
    let _ = writeln!(s, "KT_STATUS_OK = 0");
    let _ = writeln!(s, "KT_STATUS_ABORT = 1");
    let _ = writeln!(s, "KT_STATUS_YIELD = 2");
    let _ = writeln!(s, "KT_STATUS_TRAP = 3");
    let _ = writeln!(s, "KT_STATUS_INVALID = 4");
    let _ = writeln!(s);
    let _ = writeln!(s, "@dataclass(frozen=True)");
    let _ = writeln!(s, "class Dual:");
    let _ = writeln!(s, "    primal: float");
    let _ = writeln!(s, "    tangent: float");
    let _ = writeln!(s);
    let _ = writeln!(s, "class KerError(RuntimeError):");
    let _ = writeln!(s, "    \"\"\"Base error raised by the Ker FFI and DLPack bridge.\"\"\"");
    let _ = writeln!(s);
    let _ = writeln!(s, "class KerTrapError(KerError):");
    let _ = writeln!(s, "    def __init__(self, code: int, span: int, message: str) -> None:");
    let _ = writeln!(s, "        super().__init__(f\"Ker trap {{code}} at span {{span}}: {{message}}\")");
    let _ = writeln!(s, "        self.code = code");
    let _ = writeln!(s, "        self.span = span");
    let _ = writeln!(s, "        self.message = message");
    let _ = writeln!(s);
    let _ = writeln!(s, "class KerAbortError(KerError):");
    let _ = writeln!(s, "    \"\"\"Raised when a Ker export exits with an unhandled Throw/abort.\"\"\"");
    let _ = writeln!(s);
    let _ = writeln!(s, "class _KtAbiDual(ctypes.Structure):");
    let _ = writeln!(s, "    _fields_ = [(\"primal\", ctypes.c_double), (\"tangent\", ctypes.c_double)]");
    let _ = writeln!(s);
    let _ = writeln!(s, "class _KtBytesView(ctypes.Structure):");
    let _ = writeln!(s, "    _fields_ = [(\"data\", ctypes.POINTER(ctypes.c_uint8)), (\"len\", ctypes.c_size_t)]");
    let _ = writeln!(s);
    let _ = writeln!(s, "class _KtF64Slice(ctypes.Structure):");
    let _ = writeln!(s, "    _fields_ = [(\"data\", ctypes.POINTER(ctypes.c_double)), (\"len\", ctypes.c_size_t)]");
    let _ = writeln!(s);
    if uses_dlpack {
        let _ = writeln!(s, "KT_TENSOR_MAX_NDIM = 16");
        let _ = writeln!(s, "KT_DTYPE_F64 = 1");
        let _ = writeln!(s, "KT_DTYPE_I64 = 4");
        let _ = writeln!(s, "KT_DTYPE_F32 = 6");
        let _ = writeln!(s, "KT_DTYPE_BF16 = 7");
        let _ = writeln!(s, "KT_DTYPE_F16 = 8");
        let _ = writeln!(s, "KT_DTYPE_I32 = 9");
        let _ = writeln!(s, "KT_DTYPE_BOOL = 10");
        let _ = writeln!(s);
        let _ = writeln!(s, "_DTYPE_NAMES = {{");
        let _ = writeln!(s, "    KT_DTYPE_F64: \"float64\",");
        let _ = writeln!(s, "    KT_DTYPE_F32: \"float32\",");
        let _ = writeln!(s, "    KT_DTYPE_BF16: \"bfloat16\",");
        let _ = writeln!(s, "    KT_DTYPE_F16: \"float16\",");
        let _ = writeln!(s, "    KT_DTYPE_I64: \"int64\",");
        let _ = writeln!(s, "    KT_DTYPE_I32: \"int32\",");
        let _ = writeln!(s, "    KT_DTYPE_BOOL: \"bool\",");
        let _ = writeln!(s, "}}");
        let _ = writeln!(s);
        let _ = writeln!(s, "_DTYPE_SIZES = {{");
        let _ = writeln!(s, "    KT_DTYPE_F64: 8,");
        let _ = writeln!(s, "    KT_DTYPE_F32: 4,");
        let _ = writeln!(s, "    KT_DTYPE_BF16: 2,");
        let _ = writeln!(s, "    KT_DTYPE_F16: 2,");
        let _ = writeln!(s, "    KT_DTYPE_I64: 8,");
        let _ = writeln!(s, "    KT_DTYPE_I32: 4,");
        let _ = writeln!(s, "    KT_DTYPE_BOOL: 1,");
        let _ = writeln!(s, "}}");
        let _ = writeln!(s);
        let _ = writeln!(s, "K_DL_CPU = 1");
        let _ = writeln!(s, "K_DL_METAL = 8");
        let _ = writeln!(s, "K_DL_INT = 0");
        let _ = writeln!(s, "K_DL_UINT = 1");
        let _ = writeln!(s, "K_DL_FLOAT = 2");
        let _ = writeln!(s, "K_DL_BFLOAT = 4");
        let _ = writeln!(s, "K_DL_BOOL = 6");
        let _ = writeln!(s);
        let _ = writeln!(s, "class _DLDevice(ctypes.Structure):");
        let _ = writeln!(s, "    _fields_ = [(\"device_type\", ctypes.c_int32), (\"device_id\", ctypes.c_int32)]");
        let _ = writeln!(s);
        let _ = writeln!(s, "class _DLDataType(ctypes.Structure):");
        let _ = writeln!(s, "    _fields_ = [(\"code\", ctypes.c_uint8), (\"bits\", ctypes.c_uint8), (\"lanes\", ctypes.c_uint16)]");
        let _ = writeln!(s);
        let _ = writeln!(s, "class _DLTensor(ctypes.Structure):");
        let _ = writeln!(s, "    _fields_ = [");
        let _ = writeln!(s, "        (\"data\", ctypes.c_void_p),");
        let _ = writeln!(s, "        (\"device\", _DLDevice),");
        let _ = writeln!(s, "        (\"ndim\", ctypes.c_int32),");
        let _ = writeln!(s, "        (\"dtype\", _DLDataType),");
        let _ = writeln!(s, "        (\"shape\", ctypes.POINTER(ctypes.c_int64)),");
        let _ = writeln!(s, "        (\"strides\", ctypes.POINTER(ctypes.c_int64)),");
        let _ = writeln!(s, "        (\"byte_offset\", ctypes.c_uint64),");
        let _ = writeln!(s, "    ]");
        let _ = writeln!(s);
        let _ = writeln!(s, "DLPACK_FLAG_BITMASK_READ_ONLY = 1");
        let _ = writeln!(s, "DLPACK_FLAG_BITMASK_IS_COPIED = 2");
        let _ = writeln!(s);
        let _ = writeln!(s, "class _DLPackVersion(ctypes.Structure):");
        let _ = writeln!(s, "    _fields_ = [(\"major\", ctypes.c_uint32), (\"minor\", ctypes.c_uint32)]");
        let _ = writeln!(s);
        let _ = writeln!(s, "class _DLManagedTensor(ctypes.Structure):");
        let _ = writeln!(s, "    _fields_ = [");
        let _ = writeln!(s, "        (\"dl_tensor\", _DLTensor),");
        let _ = writeln!(s, "        (\"manager_ctx\", ctypes.c_void_p),");
        let _ = writeln!(s, "        (\"deleter\", ctypes.c_void_p),");
        let _ = writeln!(s, "    ]");
        let _ = writeln!(s);
        let _ = writeln!(s, "class _DLManagedTensorVersioned(ctypes.Structure):");
        let _ = writeln!(s, "    _fields_ = [");
        let _ = writeln!(s, "        (\"version\", _DLPackVersion),");
        let _ = writeln!(s, "        (\"manager_ctx\", ctypes.c_void_p),");
        let _ = writeln!(s, "        (\"deleter\", ctypes.c_void_p),");
        let _ = writeln!(s, "        (\"flags\", ctypes.c_uint64),");
        let _ = writeln!(s, "        (\"dl_tensor\", _DLTensor),");
        let _ = writeln!(s, "    ]");
        let _ = writeln!(s);
        let _ = writeln!(s, "# Private PYFUNCTYPE handles keep the GIL held and never mutate ctypes.pythonapi.");
        let _ = writeln!(s, "# Capsule names and destructors live in C static storage (zero Python re-entry at exit).");
        let _ = writeln!(s, "_PyCapsule_New = ctypes.PYFUNCTYPE(");
        let _ = writeln!(s, "    ctypes.py_object, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p");
        let _ = writeln!(s, ")((\"PyCapsule_New\", ctypes.pythonapi))");
        let _ = writeln!(s, "_PyCapsule_IsValid_obj = ctypes.PYFUNCTYPE(");
        let _ = writeln!(s, "    ctypes.c_int, ctypes.py_object, ctypes.c_char_p");
        let _ = writeln!(s, ")((\"PyCapsule_IsValid\", ctypes.pythonapi))");
        let _ = writeln!(s, "_PyCapsule_GetPointer_obj = ctypes.PYFUNCTYPE(");
        let _ = writeln!(s, "    ctypes.c_void_p, ctypes.py_object, ctypes.c_char_p");
        let _ = writeln!(s, ")((\"PyCapsule_GetPointer\", ctypes.pythonapi))");
        let _ = writeln!(s, "_PyCapsule_SetName_obj = ctypes.PYFUNCTYPE(");
        let _ = writeln!(s, "    ctypes.c_int, ctypes.py_object, ctypes.c_void_p");
        let _ = writeln!(s, ")((\"PyCapsule_SetName\", ctypes.pythonapi))");
        let _ = writeln!(s);
    }
    let _ = writeln!(s, "def _load_library(lib_path: Optional[Union[str, Path]] = None) -> ctypes.CDLL:");
    let _ = writeln!(s, "    path = Path(lib_path) if lib_path is not None else Path(__file__).with_name({})", py_str_lit(lib_filename));
    let _ = writeln!(s, "    lib = ctypes.CDLL(str(path))");
    let _ = writeln!(s, "    lib.kt_ctx_new.argtypes = []");
    let _ = writeln!(s, "    lib.kt_ctx_new.restype = ctypes.c_void_p");
    let _ = writeln!(s, "    lib.kt_ctx_free.argtypes = [ctypes.c_void_p]");
    let _ = writeln!(s, "    lib.kt_ctx_free.restype = None");
    let _ = writeln!(s, "    lib.kt_ctx_poisoned.argtypes = [ctypes.c_void_p]");
    let _ = writeln!(s, "    lib.kt_ctx_poisoned.restype = ctypes.c_int32");
    let _ = writeln!(s, "    lib.kt_ctx_error.argtypes = [");
    let _ = writeln!(s, "        ctypes.c_void_p,");
    let _ = writeln!(s, "        ctypes.POINTER(ctypes.c_uint32),");
    let _ = writeln!(s, "        ctypes.POINTER(ctypes.c_uint32),");
    let _ = writeln!(s, "        ctypes.POINTER(ctypes.c_char_p),");
    let _ = writeln!(s, "    ]");
    let _ = writeln!(s, "    lib.kt_ctx_error.restype = ctypes.c_int32");
    let _ = writeln!(s, "    lib.kt_ctx_abort_discard.argtypes = [ctypes.c_void_p]");
    let _ = writeln!(s, "    lib.kt_ctx_abort_discard.restype = None");
    // Bound only when some export passes handles: a library without any
    // need not link the drop entry point.
    if uses_handles {
        let _ = writeln!(s, "    lib.kt_handle_drop.argtypes = [ctypes.c_void_p, ctypes.c_void_p]");
        let _ = writeln!(s, "    lib.kt_handle_drop.restype = ctypes.c_int32");
    }
    if uses_dlpack {
        let _ = writeln!(s, "    lib.{pfx}_tensor_from_dlpack.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]");
        let _ = writeln!(s, "    lib.{pfx}_tensor_from_dlpack.restype = ctypes.c_int32");
        let _ = writeln!(s, "    lib.{pfx}_tensor_from_dlpack_versioned.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]");
        let _ = writeln!(s, "    lib.{pfx}_tensor_from_dlpack_versioned.restype = ctypes.c_int32");
        let _ = writeln!(s, "    lib.{pfx}_tensor_to_dlpack.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]");
        let _ = writeln!(s, "    lib.{pfx}_tensor_to_dlpack.restype = ctypes.c_int32");
        let _ = writeln!(s, "    lib.{pfx}_tensor_to_dlpack_copy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]");
        let _ = writeln!(s, "    lib.{pfx}_tensor_to_dlpack_copy.restype = ctypes.c_int32");
        let _ = writeln!(s, "    lib.{pfx}_tensor_to_dlpack_versioned.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]");
        let _ = writeln!(s, "    lib.{pfx}_tensor_to_dlpack_versioned.restype = ctypes.c_int32");
        let _ = writeln!(s, "    lib.{pfx}_tensor_meta.argtypes = [");
        let _ = writeln!(s, "        ctypes.c_void_p,");
        let _ = writeln!(s, "        ctypes.c_void_p,");
        let _ = writeln!(s, "        ctypes.POINTER(ctypes.c_uint16),");
        let _ = writeln!(s, "        ctypes.POINTER(ctypes.c_uint32),");
        let _ = writeln!(s, "        ctypes.POINTER(ctypes.c_int64),");
        let _ = writeln!(s, "        ctypes.c_uint32,");
        let _ = writeln!(s, "    ]");
        let _ = writeln!(s, "    lib.{pfx}_tensor_meta.restype = ctypes.c_int32");
        let _ = writeln!(s, "    lib.{pfx}_tensor_drop.argtypes = [ctypes.c_void_p, ctypes.c_void_p]");
        let _ = writeln!(s, "    lib.{pfx}_tensor_drop.restype = None");
        let _ = writeln!(s, "    lib.{pfx}_dlpack_init_pycapsule.argtypes = [ctypes.c_void_p, ctypes.c_void_p]");
        let _ = writeln!(s, "    lib.{pfx}_dlpack_init_pycapsule.restype = None");
        let _ = writeln!(s, "    lib.{pfx}_dlpack_name_legacy.argtypes = []");
        let _ = writeln!(s, "    lib.{pfx}_dlpack_name_legacy.restype = ctypes.c_void_p");
        let _ = writeln!(s, "    lib.{pfx}_dlpack_name_versioned.argtypes = []");
        let _ = writeln!(s, "    lib.{pfx}_dlpack_name_versioned.restype = ctypes.c_void_p");
        let _ = writeln!(s, "    lib.{pfx}_dlpack_name_used_legacy.argtypes = []");
        let _ = writeln!(s, "    lib.{pfx}_dlpack_name_used_legacy.restype = ctypes.c_void_p");
        let _ = writeln!(s, "    lib.{pfx}_dlpack_name_used_versioned.argtypes = []");
        let _ = writeln!(s, "    lib.{pfx}_dlpack_name_used_versioned.restype = ctypes.c_void_p");
        let _ = writeln!(s, "    lib.{pfx}_dlpack_delete_legacy.argtypes = [ctypes.c_void_p]");
        let _ = writeln!(s, "    lib.{pfx}_dlpack_delete_legacy.restype = None");
        let _ = writeln!(s, "    lib.{pfx}_dlpack_delete_versioned.argtypes = [ctypes.c_void_p]");
        let _ = writeln!(s, "    lib.{pfx}_dlpack_delete_versioned.restype = None");
        let _ = writeln!(s, "    lib.{pfx}_dlpack_init_pycapsule(");
        let _ = writeln!(s, "        ctypes.cast(ctypes.pythonapi.PyCapsule_GetName, ctypes.c_void_p).value,");
        let _ = writeln!(s, "        ctypes.cast(ctypes.pythonapi.PyCapsule_GetPointer, ctypes.c_void_p).value,");
        let _ = writeln!(s, "    )");
        let _ = writeln!(s, "    lib._dlpack_dtor_legacy = ctypes.cast(lib.{pfx}_dlpack_pycapsule_dtor, ctypes.c_void_p).value");
        let _ = writeln!(s, "    lib._dlpack_dtor_versioned = ctypes.cast(lib.{pfx}_dlpack_versioned_pycapsule_dtor, ctypes.c_void_p).value");
        let _ = writeln!(s, "    lib._dlpack_name_legacy = lib.{pfx}_dlpack_name_legacy()");
        let _ = writeln!(s, "    lib._dlpack_name_versioned = lib.{pfx}_dlpack_name_versioned()");
        let _ = writeln!(s, "    lib._dlpack_name_used_legacy = lib.{pfx}_dlpack_name_used_legacy()");
        let _ = writeln!(s, "    lib._dlpack_name_used_versioned = lib.{pfx}_dlpack_name_used_versioned()");
    }
    if has_device {
        let _ = writeln!(s, "    lib.{pfx}_device_open.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]");
        let _ = writeln!(s, "    lib.{pfx}_device_open.restype = ctypes.c_int32");
        let _ = writeln!(s, "    lib.{pfx}_device_close.argtypes = [ctypes.c_void_p, ctypes.c_void_p]");
        let _ = writeln!(s, "    lib.{pfx}_device_close.restype = None");
        let _ = writeln!(s, "    lib.{pfx}_device_info.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(_KtBytesView)]");
        let _ = writeln!(s, "    lib.{pfx}_device_info.restype = ctypes.c_int32");
        let _ = writeln!(s, "    lib.{pfx}_device_sync.argtypes = [ctypes.c_void_p, ctypes.c_void_p]");
        let _ = writeln!(s, "    lib.{pfx}_device_sync.restype = ctypes.c_int32");
        let _ = writeln!(s, "    lib.{pfx}_device_dlpack_device.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32)]");
        let _ = writeln!(s, "    lib.{pfx}_device_dlpack_device.restype = ctypes.c_int32");
        let _ = writeln!(s, "    lib.{pfx}_device_tensor_from_dlpack_versioned.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]");
        let _ = writeln!(s, "    lib.{pfx}_device_tensor_from_dlpack_versioned.restype = ctypes.c_int32");
        let _ = writeln!(s, "    lib.{pfx}_device_tensor_from_dlpack_versioned_bounded.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_void_p)]");
        let _ = writeln!(s, "    lib.{pfx}_device_tensor_from_dlpack_versioned_bounded.restype = ctypes.c_int32");
        let _ = writeln!(s, "    lib.{pfx}_device_tensor_to_dlpack_versioned.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p)]");
        let _ = writeln!(s, "    lib.{pfx}_device_tensor_to_dlpack_versioned.restype = ctypes.c_int32");
        let _ = writeln!(s, "    lib.{pfx}_device_tensor_to_host.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]");
        let _ = writeln!(s, "    lib.{pfx}_device_tensor_to_host.restype = ctypes.c_int32");
        let _ = writeln!(s, "    lib.{pfx}_device_tensor_drop.argtypes = [ctypes.c_void_p, ctypes.c_void_p]");
        let _ = writeln!(s, "    lib.{pfx}_device_tensor_drop.restype = None");
        let _ = writeln!(s, "    lib.{pfx}_device_tensor_meta.argtypes = [");
        let _ = writeln!(s, "        ctypes.c_void_p,");
        let _ = writeln!(s, "        ctypes.c_void_p,");
        let _ = writeln!(s, "        ctypes.c_void_p,");
        let _ = writeln!(s, "        ctypes.POINTER(ctypes.c_uint16),");
        let _ = writeln!(s, "        ctypes.POINTER(ctypes.c_uint32),");
        let _ = writeln!(s, "        ctypes.POINTER(ctypes.c_int64),");
        let _ = writeln!(s, "        ctypes.c_uint32,");
        let _ = writeln!(s, "    ]");
        let _ = writeln!(s, "    lib.{pfx}_device_tensor_meta.restype = ctypes.c_int32");
        let _ = writeln!(s, "    lib.{pfx}_device_stats.argtypes = [");
        let _ = writeln!(s, "        ctypes.c_void_p,");
        let _ = writeln!(s, "        ctypes.c_void_p,");
        let _ = writeln!(s, "        ctypes.POINTER(ctypes.c_uint64),");
        let _ = writeln!(s, "        ctypes.POINTER(ctypes.c_uint64),");
        let _ = writeln!(s, "        ctypes.POINTER(ctypes.c_uint64),");
        let _ = writeln!(s, "        ctypes.POINTER(ctypes.c_uint64),");
        let _ = writeln!(s, "        ctypes.POINTER(ctypes.c_uint64),");
        let _ = writeln!(s, "    ]");
        let _ = writeln!(s, "    lib.{pfx}_device_stats.restype = ctypes.c_int32");
        let _ = writeln!(s, "    lib.{pfx}_device_kernel_run.argtypes = [");
        let _ = writeln!(s, "        ctypes.c_void_p,");
        let _ = writeln!(s, "        ctypes.c_void_p,");
        let _ = writeln!(s, "        ctypes.c_uint32,");
        let _ = writeln!(s, "        ctypes.c_void_p,");
        let _ = writeln!(s, "        ctypes.c_void_p,");
        let _ = writeln!(s, "        ctypes.c_uint32,");
        let _ = writeln!(s, "        ctypes.c_void_p,");
        let _ = writeln!(s, "        ctypes.c_uint32,");
        let _ = writeln!(s, "    ]");
        let _ = writeln!(s, "    lib.{pfx}_device_kernel_run.restype = ctypes.c_int32");
        for k in device_kernels {
            let kn = c_ident(&k.name);
            let mut kargs = vec!["ctypes.c_void_p".to_string(), "ctypes.c_void_p".to_string()];
            for _ in 0..k.n_inputs {
                kargs.push("ctypes.c_void_p".to_string());
            }
            for _ in 0..k.n_outputs {
                kargs.push("ctypes.POINTER(ctypes.c_void_p)".to_string());
            }
            let _ = writeln!(s, "    lib.{pfx}_kernel_{kn}.argtypes = [{}]", kargs.join(", "));
            let _ = writeln!(s, "    lib.{pfx}_kernel_{kn}.restype = ctypes.c_int32");
        }
    }
    for ex in exports {
        let sym = c_ident(&ex.c_symbol);
        let mut args = vec!["ctypes.c_void_p".to_string()];
        for p in &ex.params {
            args.push(py_ctype(&p.ty).to_string());
        }
        if ex.ret != AbiTy::Unit {
            args.push(format!("ctypes.POINTER({})", py_ctype(&ex.ret)));
        }
        let _ = writeln!(s, "    lib.{sym}.argtypes = [{}]", args.join(", "));
        let _ = writeln!(s, "    lib.{sym}.restype = ctypes.c_int32");
    }
    let _ = writeln!(s, "    return lib");
    let _ = writeln!(s);
    let _ = writeln!(s, "def _check_int(name: str, value: object, lo: int, hi: int) -> int:");
    let _ = writeln!(s, "    if isinstance(value, bool) or not isinstance(value, int):");
    let _ = writeln!(s, "        raise TypeError(f\"{{name}} must be an int, not {{type(value).__name__}}\")");
    let _ = writeln!(s, "    if value < lo or value > hi:");
    let _ = writeln!(s, "        raise OverflowError(f\"{{name}} = {{value}} is outside [{{lo}}, {{hi}}]\")");
    let _ = writeln!(s, "    return value");
    let _ = writeln!(s);
    let _ = writeln!(s, "class KerHandle:");
    let _ = writeln!(s, "    \"\"\"An opaque Ker value owned by one KerContext; released by close(), `with`, or garbage collection.\"\"\"");
    let _ = writeln!(s);
    let _ = writeln!(s, "    __slots__ = (\"_owner\", \"_ptr\", \"_kind\", \"__weakref__\")");
    let _ = writeln!(s);
    let _ = writeln!(s, "    def __init__(self, owner: \"KerContext\", ptr: int, kind: str) -> None:");
    let _ = writeln!(s, "        self._owner = owner");
    let _ = writeln!(s, "        self._ptr = ptr");
    let _ = writeln!(s, "        self._kind = kind");
    let _ = writeln!(s);
    let _ = writeln!(s, "    @property");
    let _ = writeln!(s, "    def closed(self) -> bool:");
    let _ = writeln!(s, "        return self._ptr is None");
    let _ = writeln!(s);
    let _ = writeln!(s, "    @property");
    let _ = writeln!(s, "    def kind(self) -> str:");
    let _ = writeln!(s, "        return self._kind");
    let _ = writeln!(s);
    let _ = writeln!(s, "    def _raw_for(self, ctx: \"KerContext\", kind: str) -> int:");
    let _ = writeln!(s, "        if self._ptr is None:");
    let _ = writeln!(s, "            raise ValueError(\"KerHandle is closed\")");
    let _ = writeln!(s, "        if self._owner is not ctx:");
    let _ = writeln!(s, "            raise ValueError(\"KerHandle belongs to another KerContext\")");
    let _ = writeln!(s, "        if self._kind != kind:");
    let _ = writeln!(s, "            raise TypeError(f\"expected a {{kind}} handle, got {{self._kind}}\")");
    let _ = writeln!(s, "        return self._ptr");
    let _ = writeln!(s);
    let _ = writeln!(s, "    def close(self) -> None:");
    let _ = writeln!(s, "        ptr, self._ptr = self._ptr, None");
    let _ = writeln!(s, "        owner = self._owner");
    let _ = writeln!(s, "        if ptr is None or owner is None:");
    let _ = writeln!(s, "            return");
    let _ = writeln!(s, "        owner._release(ptr)");
    let _ = writeln!(s);
    let _ = writeln!(s, "    def __enter__(self) -> \"KerHandle\":");
    let _ = writeln!(s, "        return self");
    let _ = writeln!(s);
    let _ = writeln!(s, "    def __exit__(self, exc_type, exc, tb) -> None:");
    let _ = writeln!(s, "        self.close()");
    let _ = writeln!(s);
    let _ = writeln!(s, "    def __del__(self) -> None:");
    let _ = writeln!(s, "        try:");
    let _ = writeln!(s, "            self.close()");
    let _ = writeln!(s, "        except Exception:");
    let _ = writeln!(s, "            pass");
    let _ = writeln!(s);
    let _ = writeln!(s, "    def __repr__(self) -> str:");
    let _ = writeln!(s, "        state = \"closed\" if self._ptr is None else hex(self._ptr)");
    let _ = writeln!(s, "        return f\"KerHandle({{self._kind}}, {{state}})\"");
    let _ = writeln!(s);
    if uses_dlpack {
        let _ = writeln!(s, "class KerTensor(KerHandle):");
        let _ = writeln!(s, "    \"\"\"An immutable Ker CPU tensor owned by one KerContext, supporting safe DLPack v1.0 interop.\"\"\"");
        let _ = writeln!(s);
        let _ = writeln!(s, "    __slots__ = ()");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def __init__(self, owner: \"KerContext\", ptr: int) -> None:");
        let _ = writeln!(s, "        super().__init__(owner, ptr, \"Tensor\")");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def _raw_tensor_for(self, ctx: \"KerContext\") -> int:");
        let _ = writeln!(s, "        if self._ptr is None:");
        let _ = writeln!(s, "            raise KerError(\"KerTensor is closed\")");
        let _ = writeln!(s, "        if self._owner is not ctx:");
        let _ = writeln!(s, "            raise KerError(\"KerTensor belongs to another KerContext\")");
        let _ = writeln!(s, "        return self._ptr");
        let _ = writeln!(s);
        let _ = writeln!(s, "    @property");
        let _ = writeln!(s, "    def dtype_code(self) -> int:");
        let _ = writeln!(s, "        dt, _ = self._owner._tensor_meta(self)");
        let _ = writeln!(s, "        return dt");
        let _ = writeln!(s);
        let _ = writeln!(s, "    @property");
        let _ = writeln!(s, "    def dtype(self) -> str:");
        let _ = writeln!(s, "        dt, _ = self._owner._tensor_meta(self)");
        let _ = writeln!(s, "        return _DTYPE_NAMES.get(dt, f\"unknown({{dt}})\")");
        let _ = writeln!(s);
        let _ = writeln!(s, "    @property");
        let _ = writeln!(s, "    def shape(self) -> Tuple[int, ...]:");
        let _ = writeln!(s, "        _, dims = self._owner._tensor_meta(self)");
        let _ = writeln!(s, "        return dims");
        let _ = writeln!(s);
        let _ = writeln!(s, "    @property");
        let _ = writeln!(s, "    def ndim(self) -> int:");
        let _ = writeln!(s, "        return len(self.shape)");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def __dlpack_device__(self) -> Tuple[int, int]:");
        let _ = writeln!(s, "        return (K_DL_CPU, 0)");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def __dlpack__(");
        let _ = writeln!(s, "        self,");
        let _ = writeln!(s, "        stream: Optional[int] = None,");
        let _ = writeln!(s, "        *,");
        let _ = writeln!(s, "        max_version: Optional[Tuple[int, int]] = None,");
        let _ = writeln!(s, "        dl_device: Optional[Tuple[int, int]] = None,");
        let _ = writeln!(s, "        copy: Optional[bool] = None,");
        let _ = writeln!(s, "    ) -> object:");
        let _ = writeln!(s, "        _ = stream");
        let _ = writeln!(s, "        if dl_device is not None and tuple(dl_device) != (K_DL_CPU, 0):");
        let _ = writeln!(s, "            raise BufferError(\"KerTensor only supports CPU device (1, 0)\")");
        let _ = writeln!(s, "        if max_version is not None and tuple(max_version) >= (1, 0):");
        let _ = writeln!(s, "            return self._owner.tensor_to_dlpack(self, versioned=True, copy=(copy is True))");
        let _ = writeln!(s, "        if copy is False:");
        let _ = writeln!(s, "            raise BufferError(\"KerTensor cannot expose a mutable legacy DLPack view; pass max_version=(1, 0) or copy=True\")");
        let _ = writeln!(s, "        return self._owner.tensor_to_dlpack(self, versioned=False, copy=True)");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def close(self) -> None:");
        let _ = writeln!(s, "        ptr, self._ptr = self._ptr, None");
        let _ = writeln!(s, "        owner = self._owner");
        let _ = writeln!(s, "        if ptr is None or owner is None:");
        let _ = writeln!(s, "            return");
        let _ = writeln!(s, "        owner._release_tensor(ptr)");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def __enter__(self) -> \"KerTensor\":");
        let _ = writeln!(s, "        return self");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def __repr__(self) -> str:");
        let _ = writeln!(s, "        if self._ptr is None:");
        let _ = writeln!(s, "            return \"KerTensor(closed)\"");
        let _ = writeln!(s, "        try:");
        let _ = writeln!(s, "            dt, dims = self._owner._tensor_meta(self)");
        let _ = writeln!(s, "            return f\"KerTensor(dtype={{_DTYPE_NAMES.get(dt, dt)}}, shape={{dims}})\"");
        let _ = writeln!(s, "        except Exception:");
        let _ = writeln!(s, "            return f\"KerTensor({{hex(self._ptr)}})\"");
        let _ = writeln!(s);
    }
    if has_device {
        let _ = writeln!(s, "class _DonatedDeviceTensor:");
        let _ = writeln!(s, "    \"\"\"Marker wrapper returned by KerDeviceSession.donate(dt) to donate a tensor buffer.\"\"\"");
        let _ = writeln!(s, "    __slots__ = (\"tensor\",)");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def __init__(self, tensor: \"KerDeviceTensor\") -> None:");
        let _ = writeln!(s, "        self.tensor = tensor");
        let _ = writeln!(s);
        let _ = writeln!(s, "class KerDeviceTensor:");
        let _ = writeln!(s, "    \"\"\"An immutable Ker accelerator tensor owned by one KerDeviceSession (DLPack v1.0).\"\"\"");
        let _ = writeln!(s);
        let _ = writeln!(s, "    __slots__ = (\"_session\", \"_ctx\", \"_ptr\", \"__weakref__\")");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def __init__(self, session: \"KerDeviceSession\", ptr: int) -> None:");
        let _ = writeln!(s, "        self._session = session");
        let _ = writeln!(s, "        self._ctx = session._ctx");
        let _ = writeln!(s, "        self._ptr = ptr");
        let _ = writeln!(s);
        let _ = writeln!(s, "    @property");
        let _ = writeln!(s, "    def closed(self) -> bool:");
        let _ = writeln!(s, "        return self._ptr is None");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def _raw_for(self, session: \"KerDeviceSession\") -> int:");
        let _ = writeln!(s, "        if self._ptr is None:");
        let _ = writeln!(s, "            raise KerError(\"KerDeviceTensor is closed\")");
        let _ = writeln!(s, "        if self._session is not session:");
        let _ = writeln!(s, "            raise KerError(\"KerDeviceTensor belongs to another KerDeviceSession\")");
        let _ = writeln!(s, "        if session._sess is None or not session._ctx._ctx:");
        let _ = writeln!(s, "            raise KerError(\"KerDeviceSession is closed\")");
        let _ = writeln!(s, "        return self._ptr");
        let _ = writeln!(s);
        let _ = writeln!(s, "    @property");
        let _ = writeln!(s, "    def dtype_code(self) -> int:");
        let _ = writeln!(s, "        dt, _ = self._session._tensor_meta(self)");
        let _ = writeln!(s, "        return dt");
        let _ = writeln!(s);
        let _ = writeln!(s, "    @property");
        let _ = writeln!(s, "    def dtype(self) -> str:");
        let _ = writeln!(s, "        dt, _ = self._session._tensor_meta(self)");
        let _ = writeln!(s, "        return _DTYPE_NAMES.get(dt, f\"unknown({{dt}})\")");
        let _ = writeln!(s);
        let _ = writeln!(s, "    @property");
        let _ = writeln!(s, "    def shape(self) -> Tuple[int, ...]:");
        let _ = writeln!(s, "        _, dims = self._session._tensor_meta(self)");
        let _ = writeln!(s, "        return dims");
        let _ = writeln!(s);
        let _ = writeln!(s, "    @property");
        let _ = writeln!(s, "    def ndim(self) -> int:");
        let _ = writeln!(s, "        return len(self.shape)");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def __dlpack_device__(self) -> Tuple[int, int]:");
        let _ = writeln!(s, "        self._raw_for(self._session)");
        let _ = writeln!(s, "        return self._session.dlpack_device");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def __dlpack__(");
        let _ = writeln!(s, "        self,");
        let _ = writeln!(s, "        stream: Optional[int] = None,");
        let _ = writeln!(s, "        *,");
        let _ = writeln!(s, "        max_version: Optional[Tuple[int, int]] = None,");
        let _ = writeln!(s, "        dl_device: Optional[Tuple[int, int]] = None,");
        let _ = writeln!(s, "        copy: Optional[bool] = None,");
        let _ = writeln!(s, "    ) -> object:");
        let _ = writeln!(s, "        _ = stream");
        let _ = writeln!(s, "        ptr = self._raw_for(self._session)");
        let _ = writeln!(s, "        dev = self._session.dlpack_device");
        let _ = writeln!(s, "        if dl_device is not None and tuple(dl_device) != dev:");
        let _ = writeln!(s, "            raise BufferError(f\"KerDeviceTensor resides on device {{dev}}, cannot export to {{tuple(dl_device)}}\")");
        let _ = writeln!(s, "        if max_version is not None and tuple(max_version) < (1, 0):");
        let _ = writeln!(s, "            raise BufferError(\"KerDeviceTensor requires DLPack v1.0+ (pass max_version=(1, 0))\")");
        let _ = writeln!(s, "        do_copy = True if copy is None else bool(copy)");
        let _ = writeln!(s, "        out_dlm = ctypes.c_void_p(0)");
        let _ = writeln!(s, "        status = self._ctx._lib.{pfx}_device_tensor_to_dlpack_versioned(");
        let _ = writeln!(s, "            self._ctx._ctx, self._session._sess, ptr, 1 if do_copy else 0, ctypes.byref(out_dlm)");
        let _ = writeln!(s, "        )");
        let _ = writeln!(s, "        self._ctx._check_status(status)");
        let _ = writeln!(s, "        dlm_ptr = out_dlm.value");
        let _ = writeln!(s, "        if not dlm_ptr:");
        let _ = writeln!(s, "            raise KerError(\"device_tensor_to_dlpack_versioned returned NULL\")");
        let _ = writeln!(s, "        try:");
        let _ = writeln!(s, "            return _PyCapsule_New(dlm_ptr, self._ctx._lib._dlpack_name_versioned, self._ctx._lib._dlpack_dtor_versioned)");
        let _ = writeln!(s, "        except BaseException:");
        let _ = writeln!(s, "            self._ctx._lib.{pfx}_dlpack_delete_versioned(dlm_ptr)");
        let _ = writeln!(s, "            raise");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def to_host(self) -> KerTensor:");
        let _ = writeln!(s, "        \"\"\"Wait for device completion and copy this device tensor to a host KerTensor.\"\"\"");
        let _ = writeln!(s, "        ptr = self._raw_for(self._session)");
        let _ = writeln!(s, "        out_h = ctypes.c_void_p(0)");
        let _ = writeln!(s, "        status = self._ctx._lib.{pfx}_device_tensor_to_host(");
        let _ = writeln!(s, "            self._ctx._ctx, self._session._sess, ptr, ctypes.byref(out_h)");
        let _ = writeln!(s, "        )");
        let _ = writeln!(s, "        self._ctx._check_status(status)");
        let _ = writeln!(s, "        return self._ctx._wrap_tensor(out_h.value)");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def close(self) -> None:");
        let _ = writeln!(s, "        ptr, self._ptr = self._ptr, None");
        let _ = writeln!(s, "        ctx = self._ctx");
        let _ = writeln!(s, "        if ptr is None or ctx is None:");
        let _ = writeln!(s, "            return");
        let _ = writeln!(s, "        if not ctx._ctx or ctx._lib.kt_ctx_poisoned(ctx._ctx):");
        let _ = writeln!(s, "            return");
        let _ = writeln!(s, "        ctx._lib.{pfx}_device_tensor_drop(ctx._ctx, ptr)");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def __enter__(self) -> \"KerDeviceTensor\":");
        let _ = writeln!(s, "        return self");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def __exit__(self, exc_type, exc, tb) -> None:");
        let _ = writeln!(s, "        self.close()");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def __del__(self) -> None:");
        let _ = writeln!(s, "        try:");
        let _ = writeln!(s, "            self.close()");
        let _ = writeln!(s, "        except Exception:");
        let _ = writeln!(s, "            pass");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def __repr__(self) -> str:");
        let _ = writeln!(s, "        if self._ptr is None:");
        let _ = writeln!(s, "            return \"KerDeviceTensor(closed)\"");
        let _ = writeln!(s, "        try:");
        let _ = writeln!(s, "            dt, dims = self._session._tensor_meta(self)");
        let _ = writeln!(s, "            return f\"KerDeviceTensor(device={{self._session.dlpack_device}}, dtype={{_DTYPE_NAMES.get(dt, dt)}}, shape={{dims}})\"");
        let _ = writeln!(s, "        except Exception:");
        let _ = writeln!(s, "            return f\"KerDeviceTensor({{hex(self._ptr)}})\"");
        let _ = writeln!(s);
        let _ = writeln!(s, "class KerDeviceSession:");
        let _ = writeln!(s, "    \"\"\"Scoped accelerator device session supporting DLPack v1.0 and direct @kernel execution.\"\"\"");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def __init__(self, ctx: \"KerContext\", name: str, *, _owns_ctx: bool = False) -> None:");
        let _ = writeln!(s, "        if not ctx._ctx:");
        let _ = writeln!(s, "            raise KerError(\"KerContext is closed\")");
        let _ = writeln!(s, "        self._ctx = ctx");
        let _ = writeln!(s, "        self._owns_ctx = _owns_ctx");
        let _ = writeln!(s, "        self._name = name");
        let _ = writeln!(s, "        self._sess: Optional[int] = None");
        let _ = writeln!(s, "        self._tensors = weakref.WeakSet()");
        let _ = writeln!(s, "        out_sess = ctypes.c_void_p(0)");
        let _ = writeln!(s, "        status = ctx._lib.{pfx}_device_open(ctx._ctx, name.encode(\"utf-8\"), ctypes.byref(out_sess))");
        let _ = writeln!(s, "        try:");
        let _ = writeln!(s, "            ctx._check_status(status)");
        let _ = writeln!(s, "        except BaseException:");
        let _ = writeln!(s, "            if _owns_ctx:");
        let _ = writeln!(s, "                ctx.close()");
        let _ = writeln!(s, "            raise");
        let _ = writeln!(s, "        if not out_sess.value:");
        let _ = writeln!(s, "            if _owns_ctx:");
        let _ = writeln!(s, "                ctx.close()");
        let _ = writeln!(s, "            raise KerError(\"device_open returned NULL session\")");
        let _ = writeln!(s, "        self._sess = out_sess.value");
        let _ = writeln!(s, "        dt = ctypes.c_int32(0)");
        let _ = writeln!(s, "        did = ctypes.c_int32(0)");
        let _ = writeln!(s, "        dst = ctx._lib.{pfx}_device_dlpack_device(ctx._ctx, self._sess, ctypes.byref(dt), ctypes.byref(did))");
        let _ = writeln!(s, "        if dst != KT_STATUS_OK:");
        let _ = writeln!(s, "            self.close()");
        let _ = writeln!(s, "            raise KerError(\"device_dlpack_device failed\")");
        let _ = writeln!(s, "        self._dlpack_device = (int(dt.value), int(did.value))");
        let _ = writeln!(s, "        ctx._sessions.add(self)");
        let _ = writeln!(s);
        let _ = writeln!(s, "    @property");
        let _ = writeln!(s, "    def closed(self) -> bool:");
        let _ = writeln!(s, "        return self._sess is None or not self._ctx._ctx");
        let _ = writeln!(s);
        let _ = writeln!(s, "    @property");
        let _ = writeln!(s, "    def dlpack_device(self) -> Tuple[int, int]:");
        let _ = writeln!(s, "        if self._sess is None or not self._ctx._ctx:");
        let _ = writeln!(s, "            raise KerError(\"KerDeviceSession is closed\")");
        let _ = writeln!(s, "        return self._dlpack_device");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def __enter__(self) -> \"KerDeviceSession\":");
        let _ = writeln!(s, "        return self");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def __exit__(self, exc_type, exc, tb) -> None:");
        let _ = writeln!(s, "        self.close()");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def close(self) -> None:");
        let _ = writeln!(s, "        sess, self._sess = self._sess, None");
        let _ = writeln!(s, "        ctx = getattr(self, \"_ctx\", None)");
        let _ = writeln!(s, "        if sess is not None and ctx is not None and ctx._ctx and not ctx._lib.kt_ctx_poisoned(ctx._ctx):");
        let _ = writeln!(s, "            ctx._lib.{pfx}_device_close(ctx._ctx, sess)");
        let _ = writeln!(s, "        for t in list(getattr(self, \"_tensors\", ())):");
        let _ = writeln!(s, "            t.close()");
        let _ = writeln!(s, "        if getattr(self, \"_owns_ctx\", False) and ctx is not None:");
        let _ = writeln!(s, "            self._owns_ctx = False");
        let _ = writeln!(s, "            ctx.close()");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def __del__(self) -> None:");
        let _ = writeln!(s, "        try:");
        let _ = writeln!(s, "            self.close()");
        let _ = writeln!(s, "        except Exception:");
        let _ = writeln!(s, "            pass");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def _wrap_tensor(self, ptr: Optional[int]) -> KerDeviceTensor:");
        let _ = writeln!(s, "        if not ptr:");
        let _ = writeln!(s, "            raise KerError(\"Ker device operation returned a NULL tensor handle\")");
        let _ = writeln!(s, "        t = KerDeviceTensor(self, ptr)");
        let _ = writeln!(s, "        self._tensors.add(t)");
        let _ = writeln!(s, "        return t");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def _tensor_meta(self, tensor: KerDeviceTensor) -> Tuple[int, Tuple[int, ...]]:");
        let _ = writeln!(s, "        ptr = tensor._raw_for(self)");
        let _ = writeln!(s, "        dtype = ctypes.c_uint16(0)");
        let _ = writeln!(s, "        ndim = ctypes.c_uint32(0)");
        let _ = writeln!(s, "        shape_buf = (ctypes.c_int64 * KT_TENSOR_MAX_NDIM)()");
        let _ = writeln!(s, "        status = self._ctx._lib.{pfx}_device_tensor_meta(");
        let _ = writeln!(s, "            self._ctx._ctx, self._sess, ptr, ctypes.byref(dtype), ctypes.byref(ndim), shape_buf, KT_TENSOR_MAX_NDIM");
        let _ = writeln!(s, "        )");
        let _ = writeln!(s, "        self._ctx._check_status(status)");
        let _ = writeln!(s, "        return int(dtype.value), tuple(int(shape_buf[i]) for i in range(int(ndim.value)))");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def info(self) -> str:");
        let _ = writeln!(s, "        if self._sess is None or not self._ctx._ctx:");
        let _ = writeln!(s, "            raise KerError(\"KerDeviceSession is closed\")");
        let _ = writeln!(s, "        out = _KtBytesView()");
        let _ = writeln!(s, "        status = self._ctx._lib.{pfx}_device_info(self._ctx._ctx, self._sess, ctypes.byref(out))");
        let _ = writeln!(s, "        self._ctx._check_status(status)");
        let _ = writeln!(s, "        return ctypes.string_at(out.data, out.len).decode(\"utf-8\", \"replace\") if out.len else \"\"");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def sync(self) -> None:");
        let _ = writeln!(s, "        if self._sess is None or not self._ctx._ctx:");
        let _ = writeln!(s, "            raise KerError(\"KerDeviceSession is closed\")");
        let _ = writeln!(s, "        status = self._ctx._lib.{pfx}_device_sync(self._ctx._ctx, self._sess)");
        let _ = writeln!(s, "        self._ctx._check_status(status)");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def stats(self) -> dict:");
        let _ = writeln!(s, "        if self._sess is None or not self._ctx._ctx:");
        let _ = writeln!(s, "            raise KerError(\"KerDeviceSession is closed\")");
        let _ = writeln!(s, "        live_b = ctypes.c_uint64(0)");
        let _ = writeln!(s, "        live_bufs = ctypes.c_uint64(0)");
        let _ = writeln!(s, "        subs = ctypes.c_uint64(0)");
        let _ = writeln!(s, "        dhit = ctypes.c_uint64(0)");
        let _ = writeln!(s, "        dmiss = ctypes.c_uint64(0)");
        let _ = writeln!(s, "        status = self._ctx._lib.{pfx}_device_stats(");
        let _ = writeln!(s, "            self._ctx._ctx, self._sess, ctypes.byref(live_b), ctypes.byref(live_bufs), ctypes.byref(subs), ctypes.byref(dhit), ctypes.byref(dmiss)");
        let _ = writeln!(s, "        )");
        let _ = writeln!(s, "        self._ctx._check_status(status)");
        let _ = writeln!(s, "        return {{");
        let _ = writeln!(s, "            \"live_bytes\": int(live_b.value),");
        let _ = writeln!(s, "            \"live_buffers\": int(live_bufs.value),");
        let _ = writeln!(s, "            \"submissions\": int(subs.value),");
        let _ = writeln!(s, "            \"donations_hit\": int(dhit.value),");
        let _ = writeln!(s, "            \"donations_miss\": int(dmiss.value),");
        let _ = writeln!(s, "        }}");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def donate(self, tensor: KerDeviceTensor) -> _DonatedDeviceTensor:");
        let _ = writeln!(s, "        \"\"\"Mark a KerDeviceTensor for buffer donation at its last use in a kernel call.\"\"\"");
        let _ = writeln!(s, "        if not isinstance(tensor, KerDeviceTensor):");
        let _ = writeln!(s, "            raise TypeError(\"donate expects a KerDeviceTensor, not \" + type(tensor).__name__)");
        let _ = writeln!(s, "        tensor._raw_for(self)");
        let _ = writeln!(s, "        return _DonatedDeviceTensor(tensor)");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def from_dlpack(self, obj: object) -> KerDeviceTensor:");
        let _ = writeln!(s, "        \"\"\"Copy-import a DLPack v1.0 producer (or 'dltensor_versioned' PyCapsule) onto this device.\"\"\"");
        let _ = writeln!(s, "        if self._sess is None or not self._ctx._ctx:");
        let _ = writeln!(s, "            raise KerError(\"KerDeviceSession is closed\")");
        let _ = writeln!(s, "        dev = self._dlpack_device");
        let _ = writeln!(s, "        if hasattr(obj, \"__dlpack__\"):");
        let _ = writeln!(s, "            src_dev = tuple(obj.__dlpack_device__()) if hasattr(obj, \"__dlpack_device__\") else None");
        let _ = writeln!(s, "            try:");
        let _ = writeln!(s, "                cap = obj.__dlpack__(max_version=(1, 0), dl_device=dev)");
        let _ = writeln!(s, "            except TypeError:");
        let _ = writeln!(s, "                if src_dev is None or src_dev == dev or src_dev == (K_DL_CPU, 0):");
        let _ = writeln!(s, "                    cap = obj.__dlpack__(max_version=(1, 0))");
        let _ = writeln!(s, "                else:");
        let _ = writeln!(s, "                    raise BufferError(f\"cannot import DLPack tensor from device {{src_dev}} onto {{dev}}\")");
        let _ = writeln!(s, "            except BufferError:");
        let _ = writeln!(s, "                if src_dev == (K_DL_CPU, 0) and dev != (K_DL_CPU, 0):");
        let _ = writeln!(s, "                    cap = obj.__dlpack__(max_version=(1, 0))");
        let _ = writeln!(s, "                else:");
        let _ = writeln!(s, "                    raise");
        let _ = writeln!(s, "        else:");
        let _ = writeln!(s, "            cap = obj");
        let _ = writeln!(s, "        if _PyCapsule_IsValid_obj(cap, b\"dltensor_versioned\"):");
        let _ = writeln!(s, "            dlm_ptr = _PyCapsule_GetPointer_obj(cap, b\"dltensor_versioned\")");
        let _ = writeln!(s, "            if not dlm_ptr:");
        let _ = writeln!(s, "                raise KerError(\"DLPack capsule contains NULL DLManagedTensorVersioned pointer\")");
        let _ = writeln!(s, "            dlm = _DLManagedTensorVersioned.from_address(dlm_ptr)");
        let _ = writeln!(s, "            dl_dev_type = int(dlm.dl_tensor.device.device_type)");
        let _ = writeln!(s, "            if dl_dev_type == K_DL_CPU:");
        let _ = writeln!(s, "                backing_bytes: Optional[int] = None");
        let _ = writeln!(s, "                mv = None");
        let _ = writeln!(s, "                if isinstance(obj, KerTensor):");
        let _ = writeln!(s, "                    dt_code, dims = obj._owner._tensor_meta(obj)");
        let _ = writeln!(s, "                    numel = 1");
        let _ = writeln!(s, "                    for dim in dims:");
        let _ = writeln!(s, "                        numel *= int(dim)");
        let _ = writeln!(s, "                    backing_bytes = numel * _DTYPE_SIZES.get(dt_code, 0)");
        let _ = writeln!(s, "                elif isinstance(obj, KerDeviceTensor) and obj._session.dlpack_device[0] == K_DL_CPU:");
        let _ = writeln!(s, "                    dt_code, dims = obj._session._tensor_meta(obj)");
        let _ = writeln!(s, "                    numel = 1");
        let _ = writeln!(s, "                    for dim in dims:");
        let _ = writeln!(s, "                        numel *= int(dim)");
        let _ = writeln!(s, "                    backing_bytes = numel * _DTYPE_SIZES.get(dt_code, 0)");
        let _ = writeln!(s, "                else:");
        let _ = writeln!(s, "                    try:");
        let _ = writeln!(s, "                        mv = memoryview(obj)");
        let _ = writeln!(s, "                    except TypeError as exc:");
        let _ = writeln!(s, "                        raise BufferError(\"kDLCPU DLPack import requires a verifiable backing byte extent (Python buffer protocol or KerTensor)\") from exc");
        let _ = writeln!(s, "                try:");
        let _ = writeln!(s, "                    if mv is not None:");
        let _ = writeln!(s, "                        if mv.nbytes == 0:");
        let _ = writeln!(s, "                            backing_bytes = 0");
        let _ = writeln!(s, "                        elif mv.c_contiguous or mv.f_contiguous or mv.ndim == 0:");
        let _ = writeln!(s, "                            backing_bytes = int(mv.nbytes)");
        let _ = writeln!(s, "                        else:");
        let _ = writeln!(s, "                            if any(st < 0 for st in mv.strides):");
        let _ = writeln!(s, "                                raise BufferError(\"kDLCPU DLPack import does not support negative buffer strides\")");
        let _ = writeln!(s, "                            backing_bytes = sum((d - 1) * st for d, st in zip(mv.shape, mv.strides)) + int(mv.itemsize)");
        let _ = writeln!(s, "                    if _PyCapsule_SetName_obj(cap, self._ctx._lib._dlpack_name_used_versioned) != 0:");
        let _ = writeln!(s, "                        raise KerError(\"failed to mark DLPack capsule as 'used_dltensor_versioned'\")");
        let _ = writeln!(s, "                    out_dt = ctypes.c_void_p(0)");
        let _ = writeln!(s, "                    status = self._ctx._lib.{pfx}_device_tensor_from_dlpack_versioned_bounded(");
        let _ = writeln!(s, "                        self._ctx._ctx, self._sess, dlm_ptr, int(backing_bytes), ctypes.byref(out_dt)");
        let _ = writeln!(s, "                    )");
        let _ = writeln!(s, "                    self._ctx._check_status(status)");
        let _ = writeln!(s, "                    return self._wrap_tensor(out_dt.value)");
        let _ = writeln!(s, "                finally:");
        let _ = writeln!(s, "                    if mv is not None:");
        let _ = writeln!(s, "                        mv.release()");
        let _ = writeln!(s, "            if _PyCapsule_SetName_obj(cap, self._ctx._lib._dlpack_name_used_versioned) != 0:");
        let _ = writeln!(s, "                raise KerError(\"failed to mark DLPack capsule as 'used_dltensor_versioned'\")");
        let _ = writeln!(s, "            out_dt = ctypes.c_void_p(0)");
        let _ = writeln!(s, "            status = self._ctx._lib.{pfx}_device_tensor_from_dlpack_versioned(");
        let _ = writeln!(s, "                self._ctx._ctx, self._sess, dlm_ptr, ctypes.byref(out_dt)");
        let _ = writeln!(s, "            )");
        let _ = writeln!(s, "            self._ctx._check_status(status)");
        let _ = writeln!(s, "            return self._wrap_tensor(out_dt.value)");
        let _ = writeln!(s, "        if _PyCapsule_IsValid_obj(cap, b\"used_dltensor_versioned\"):");
        let _ = writeln!(s, "            raise KerError(\"DLPack capsule has already been consumed ('used_dltensor_versioned')\")");
        let _ = writeln!(s, "        if _PyCapsule_IsValid_obj(cap, b\"used_dltensor\"):");
        let _ = writeln!(s, "            raise KerError(\"DLPack capsule has already been consumed ('used_dltensor')\")");
        let _ = writeln!(s, "        if _PyCapsule_IsValid_obj(cap, b\"dltensor\"):");
        let _ = writeln!(s, "            raise KerError(\"KerDeviceSession.from_dlpack requires a DLPack v1.0 'dltensor_versioned' PyCapsule\")");
        let _ = writeln!(s, "        raise KerError(\"expected a valid 'dltensor_versioned' PyCapsule from __dlpack__(max_version=(1, 0))\")");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def _run_kernel_donating(self, kernel_idx: int, inputs: Sequence[object], n_outputs: int, donate: Sequence[int]) -> object:");
        let _ = writeln!(s, "        if self._sess is None or not self._ctx._ctx:");
        let _ = writeln!(s, "            raise KerError(\"KerDeviceSession is closed\")");
        let _ = writeln!(s, "        n_in = len(inputs)");
        let _ = writeln!(s, "        donate_set = set(donate)");
        let _ = writeln!(s, "        ptrs = (ctypes.c_void_p * n_in)()" );
        let _ = writeln!(s, "        mask = (ctypes.c_uint8 * n_in)()");
        let _ = writeln!(s, "        donated_objs = []");
        let _ = writeln!(s, "        for i, item in enumerate(inputs):");
        let _ = writeln!(s, "            is_don = i in donate_set");
        let _ = writeln!(s, "            if isinstance(item, _DonatedDeviceTensor):");
        let _ = writeln!(s, "                is_don = True");
        let _ = writeln!(s, "                dt = item.tensor");
        let _ = writeln!(s, "            elif isinstance(item, KerDeviceTensor):");
        let _ = writeln!(s, "                dt = item");
        let _ = writeln!(s, "            else:");
        let _ = writeln!(s, "                raise TypeError(\"kernel input must be a KerDeviceTensor, not \" + type(item).__name__)");
        let _ = writeln!(s, "            ptrs[i] = dt._raw_for(self)");
        let _ = writeln!(s, "            mask[i] = 1 if is_don else 0");
        let _ = writeln!(s, "            if is_don:");
        let _ = writeln!(s, "                donated_objs.append(dt)");
        let _ = writeln!(s, "        outs = (ctypes.c_void_p * n_outputs)() if n_outputs > 0 else None");
        let _ = writeln!(s, "        # Guard against aliased donation before entering C so Python handles stay consistent.");
        let _ = writeln!(s, "        for i in range(n_in):");
        let _ = writeln!(s, "            if mask[i]:");
        let _ = writeln!(s, "                for j in range(n_in):");
        let _ = writeln!(s, "                    if j != i and ptrs[j] == ptrs[i]:");
        let _ = writeln!(s, "                        raise KerError(\"cannot donate an input tensor that is aliased in the same kernel call\")");
        let _ = writeln!(s, "        for dt in donated_objs:");
        let _ = writeln!(s, "            dt._ptr = None");
        let _ = writeln!(s, "        status = self._ctx._lib.{pfx}_device_kernel_run(");
        let _ = writeln!(s, "            self._ctx._ctx,");
        let _ = writeln!(s, "            self._sess,");
        let _ = writeln!(s, "            kernel_idx,");
        let _ = writeln!(s, "            ctypes.cast(ptrs, ctypes.c_void_p) if n_in > 0 else None,");
        let _ = writeln!(s, "            ctypes.cast(mask, ctypes.c_void_p) if n_in > 0 else None,");
        let _ = writeln!(s, "            n_in,");
        let _ = writeln!(s, "            ctypes.cast(outs, ctypes.c_void_p) if n_outputs > 0 else None,");
        let _ = writeln!(s, "            n_outputs,");
        let _ = writeln!(s, "        )");
        let _ = writeln!(s, "        self._ctx._check_status(status)");
        let _ = writeln!(s, "        if n_outputs == 0:");
        let _ = writeln!(s, "            return None");
        let _ = writeln!(s, "        if n_outputs == 1:");
        let _ = writeln!(s, "            return self._wrap_tensor(outs[0])");
        let _ = writeln!(s, "        return tuple(self._wrap_tensor(outs[o]) for o in range(n_outputs))");
        let _ = writeln!(s);
        for k in device_kernels {
            let kn = c_ident(&k.name);
            let py_kname = py_ident(&format!("kernel_{kn}"));
            let mut sig_params = vec!["self".to_string()];
            for i in 0..k.n_inputs {
                sig_params.push(format!("in{i}: Union[KerDeviceTensor, _DonatedDeviceTensor]"));
            }
            sig_params.push("*".to_string());
            sig_params.push("donate: Sequence[int] = ()".to_string());
            let ret_hint = match k.n_outputs {
                0 => "None",
                1 => "KerDeviceTensor",
                _ => "Tuple[KerDeviceTensor, ...]",
            };
            let _ = writeln!(s, "    def {py_kname}({}) -> {ret_hint}:", sig_params.join(", "));
            let kdoc = format!("Run baked @kernel `{}` on this device session with zero host round-trips.", c_comment_safe(&k.key));
            let _ = writeln!(s, "        {}", py_str_lit(&kdoc));
            let _ = writeln!(s, "        if self._sess is None or not self._ctx._ctx:");
            let _ = writeln!(s, "            raise KerError(\"KerDeviceSession is closed\")");
            let in_names: Vec<String> = (0..k.n_inputs).map(|i| format!("in{i}")).collect();
            let in_list = format!("[{}]", in_names.join(", "));
            let _ = writeln!(s, "        _inputs = {in_list}");
            let _ = writeln!(s, "        if donate or any(isinstance(x, _DonatedDeviceTensor) for x in _inputs):");
            let _ = writeln!(s, "            return self._run_kernel_donating({}, _inputs, {}, donate)", k.index, k.n_outputs);
            let mut call_args = vec!["self._ctx._ctx".to_string(), "self._sess".to_string()];
            for i in 0..k.n_inputs {
                let _ = writeln!(s, "        if not isinstance(in{i}, KerDeviceTensor):");
                let _ = writeln!(s, "            raise TypeError(\"in{i} must be a KerDeviceTensor, not \" + type(in{i}).__name__)");
                let _ = writeln!(s, "        _p{i} = ctypes.c_void_p(in{i}._raw_for(self))");
                call_args.push(format!("_p{i}"));
            }
            for o in 0..k.n_outputs {
                let _ = writeln!(s, "        _o{o} = ctypes.c_void_p(0)");
                call_args.push(format!("ctypes.byref(_o{o})"));
            }
            let _ = writeln!(s, "        _status = self._ctx._lib.{pfx}_kernel_{kn}({})", call_args.join(", "));
            let _ = writeln!(s, "        self._ctx._check_status(_status)");
            match k.n_outputs {
                0 => {
                    let _ = writeln!(s, "        return None");
                }
                1 => {
                    let _ = writeln!(s, "        return self._wrap_tensor(_o0.value)");
                }
                _ => {
                    let wrapped: Vec<String> = (0..k.n_outputs).map(|o| format!("self._wrap_tensor(_o{o}.value)")).collect();
                    let _ = writeln!(s, "        return ({},)", wrapped.join(", "));
                }
            }
            let _ = writeln!(s);
        }
    }
    let _ = writeln!(s, "class KerContext:");
    let _ = writeln!(s, "    \"\"\"Isolated Ker execution context (each instance owns its own heap and error state).\"\"\"");
    let _ = writeln!(s);
    let _ = writeln!(s, "    def __init__(self, lib_path: Optional[Union[str, Path]] = None) -> None:");
    let _ = writeln!(s, "        self._lib = _load_library(lib_path)");
    let _ = writeln!(s, "        self._ctx = self._lib.kt_ctx_new()");
    let _ = writeln!(s, "        self._handles = weakref.WeakSet()");
    if has_device {
        let _ = writeln!(s, "        self._sessions = weakref.WeakSet()");
    }
    let _ = writeln!(s, "        if not self._ctx:");
    let _ = writeln!(s, "            raise MemoryError(\"kt_ctx_new returned NULL\")");
    let _ = writeln!(s);
    let _ = writeln!(s, "    def __enter__(self) -> KerContext:");
    let _ = writeln!(s, "        return self");
    let _ = writeln!(s);
    let _ = writeln!(s, "    def __exit__(self, exc_type, exc, tb) -> None:");
    let _ = writeln!(s, "        self.close()");
    let _ = writeln!(s);
    let _ = writeln!(s, "    def close(self) -> None:");
    let _ = writeln!(s, "        ctx = getattr(self, \"_ctx\", None)");
    let _ = writeln!(s, "        if ctx:");
    if has_device {
        let _ = writeln!(s, "            for s in list(getattr(self, \"_sessions\", ())):");
        let _ = writeln!(s, "                s._owns_ctx = False");
        let _ = writeln!(s, "                s.close()");
    }
    let _ = writeln!(s, "            # Handles die with their context: freeing it releases their memory.");
    let _ = writeln!(s, "            for h in list(getattr(self, \"_handles\", ())):");
    let _ = writeln!(s, "                h._ptr = None");
    let _ = writeln!(s, "            self._ctx = None");
    let _ = writeln!(s, "            self._lib.kt_ctx_free(ctx)");
    let _ = writeln!(s);
    let _ = writeln!(s, "    def _release(self, ptr: int) -> None:");
    let _ = writeln!(s, "        if not self._ctx or self._lib.kt_ctx_poisoned(self._ctx):");
    let _ = writeln!(s, "            return  # a trapped or closed context already freed its heap");
    let _ = writeln!(s, "        self._check_status(self._lib.kt_handle_drop(self._ctx, ptr))");
    let _ = writeln!(s);
    let _ = writeln!(s, "    def _wrap(self, ptr: Optional[int], kind: str) -> KerHandle:");
    let _ = writeln!(s, "        if not ptr:");
    let _ = writeln!(s, "            raise RuntimeError(\"Ker export returned a NULL handle\")");
    let _ = writeln!(s, "        h = KerHandle(self, ptr, kind)");
    let _ = writeln!(s, "        self._handles.add(h)");
    let _ = writeln!(s, "        return h");
    let _ = writeln!(s);
    if uses_dlpack {
        let _ = writeln!(s, "    def _release_tensor(self, ptr: int) -> None:");
        let _ = writeln!(s, "        if not self._ctx or self._lib.kt_ctx_poisoned(self._ctx):");
        let _ = writeln!(s, "            return  # a trapped or closed context already freed its heap");
        let _ = writeln!(s, "        self._lib.{pfx}_tensor_drop(self._ctx, ptr)");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def _wrap_tensor(self, ptr: Optional[int]) -> KerTensor:");
        let _ = writeln!(s, "        if not ptr:");
        let _ = writeln!(s, "            raise KerError(\"Ker export returned a NULL tensor handle\")");
        let _ = writeln!(s, "        t = KerTensor(self, ptr)");
        let _ = writeln!(s, "        self._handles.add(t)");
        let _ = writeln!(s, "        return t");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def _tensor_meta(self, tensor: Union[KerTensor, KerHandle]) -> Tuple[int, Tuple[int, ...]]:");
        let _ = writeln!(s, "        if not self._ctx:");
        let _ = writeln!(s, "            raise KerError(\"KerContext is closed\")");
        let _ = writeln!(s, "        if isinstance(tensor, KerTensor):");
        let _ = writeln!(s, "            ptr = tensor._raw_tensor_for(self)");
        let _ = writeln!(s, "        elif isinstance(tensor, KerHandle):");
        let _ = writeln!(s, "            ptr = tensor._raw_for(self, \"Tensor\")");
        let _ = writeln!(s, "        else:");
        let _ = writeln!(s, "            raise TypeError(\"expected a KerTensor or Tensor KerHandle, not \" + type(tensor).__name__)");
        let _ = writeln!(s, "        dtype = ctypes.c_uint16(0)");
        let _ = writeln!(s, "        ndim = ctypes.c_uint32(0)");
        let _ = writeln!(s, "        shape_buf = (ctypes.c_int64 * KT_TENSOR_MAX_NDIM)()");
        let _ = writeln!(s, "        status = self._lib.{pfx}_tensor_meta(");
        let _ = writeln!(s, "            self._ctx, ptr, ctypes.byref(dtype), ctypes.byref(ndim), shape_buf, KT_TENSOR_MAX_NDIM");
        let _ = writeln!(s, "        )");
        let _ = writeln!(s, "        self._check_status(status)");
        let _ = writeln!(s, "        return int(dtype.value), tuple(int(shape_buf[i]) for i in range(int(ndim.value)))");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def tensor_from_dlpack(self, obj: object) -> KerTensor:");
        let _ = writeln!(s, "        \"\"\"Copy-import a DLPack v1.0 producer (or 'dltensor_versioned' / 'dltensor' PyCapsule) into this KerContext.\"\"\"");
        let _ = writeln!(s, "        if not self._ctx:");
        let _ = writeln!(s, "            raise KerError(\"KerContext is closed\")");
        let _ = writeln!(s, "        if hasattr(obj, \"__dlpack__\"):");
        let _ = writeln!(s, "            try:");
        let _ = writeln!(s, "                cap = obj.__dlpack__(max_version=(1, 0))");
        let _ = writeln!(s, "            except TypeError:");
        let _ = writeln!(s, "                cap = obj.__dlpack__()");
        let _ = writeln!(s, "        else:");
        let _ = writeln!(s, "            cap = obj");
        let _ = writeln!(s, "        if _PyCapsule_IsValid_obj(cap, b\"dltensor_versioned\"):");
        let _ = writeln!(s, "            dlm_ptr = _PyCapsule_GetPointer_obj(cap, b\"dltensor_versioned\")");
        let _ = writeln!(s, "            if not dlm_ptr:");
        let _ = writeln!(s, "                raise KerError(\"DLPack capsule contains NULL DLManagedTensorVersioned pointer\")");
        let _ = writeln!(s, "            if _PyCapsule_SetName_obj(cap, self._lib._dlpack_name_used_versioned) != 0:");
        let _ = writeln!(s, "                raise KerError(\"failed to mark DLPack capsule as 'used_dltensor_versioned'\")");
        let _ = writeln!(s, "            out_h = ctypes.c_void_p(0)");
        let _ = writeln!(s, "            status = self._lib.{pfx}_tensor_from_dlpack_versioned(self._ctx, dlm_ptr, ctypes.byref(out_h))");
        let _ = writeln!(s, "            self._check_status(status)");
        let _ = writeln!(s, "            return self._wrap_tensor(out_h.value)");
        let _ = writeln!(s, "        if _PyCapsule_IsValid_obj(cap, b\"dltensor\"):");
        let _ = writeln!(s, "            dlm_ptr = _PyCapsule_GetPointer_obj(cap, b\"dltensor\")");
        let _ = writeln!(s, "            if not dlm_ptr:");
        let _ = writeln!(s, "                raise KerError(\"DLPack capsule contains NULL DLManagedTensor pointer\")");
        let _ = writeln!(s, "            if _PyCapsule_SetName_obj(cap, self._lib._dlpack_name_used_legacy) != 0:");
        let _ = writeln!(s, "                raise KerError(\"failed to mark DLPack capsule as 'used_dltensor'\")");
        let _ = writeln!(s, "            out_h = ctypes.c_void_p(0)");
        let _ = writeln!(s, "            status = self._lib.{pfx}_tensor_from_dlpack(self._ctx, dlm_ptr, ctypes.byref(out_h))");
        let _ = writeln!(s, "            self._check_status(status)");
        let _ = writeln!(s, "            return self._wrap_tensor(out_h.value)");
        let _ = writeln!(s, "        if _PyCapsule_IsValid_obj(cap, b\"used_dltensor_versioned\"):");
        let _ = writeln!(s, "            raise KerError(\"DLPack capsule has already been consumed ('used_dltensor_versioned')\")");
        let _ = writeln!(s, "        if _PyCapsule_IsValid_obj(cap, b\"used_dltensor\"):");
        let _ = writeln!(s, "            raise KerError(\"DLPack capsule has already been consumed ('used_dltensor')\")");
        let _ = writeln!(s, "        raise KerError(\"expected a valid 'dltensor' or 'dltensor_versioned' PyCapsule from __dlpack__()\")");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def tensor_to_dlpack(self, tensor: Union[KerTensor, KerHandle], *, versioned: bool = False, copy: bool = True) -> object:");
        let _ = writeln!(s, "        \"\"\"Export a KerTensor (or Tensor KerHandle) as a slab-decoupled DLPack PyCapsule.\"\"\"");
        let _ = writeln!(s, "        if not self._ctx:");
        let _ = writeln!(s, "            raise KerError(\"KerContext is closed\")");
        let _ = writeln!(s, "        if isinstance(tensor, KerTensor):");
        let _ = writeln!(s, "            ptr = tensor._raw_tensor_for(self)");
        let _ = writeln!(s, "        elif isinstance(tensor, KerHandle):");
        let _ = writeln!(s, "            ptr = tensor._raw_for(self, \"Tensor\")");
        let _ = writeln!(s, "        else:");
        let _ = writeln!(s, "            raise TypeError(\"expected a KerTensor or Tensor KerHandle, not \" + type(tensor).__name__)");
        let _ = writeln!(s, "        out_dlm = ctypes.c_void_p(0)");
        let _ = writeln!(s, "        if versioned:");
        let _ = writeln!(s, "            status = self._lib.{pfx}_tensor_to_dlpack_versioned(self._ctx, ptr, 1 if copy else 0, ctypes.byref(out_dlm))");
        let _ = writeln!(s, "            self._check_status(status)");
        let _ = writeln!(s, "            dlm_ptr = out_dlm.value");
        let _ = writeln!(s, "            if not dlm_ptr:");
        let _ = writeln!(s, "                raise KerError(\"Ker tensor_to_dlpack_versioned returned NULL\")");
        let _ = writeln!(s, "            try:");
        let _ = writeln!(s, "                return _PyCapsule_New(dlm_ptr, self._lib._dlpack_name_versioned, self._lib._dlpack_dtor_versioned)");
        let _ = writeln!(s, "            except BaseException:");
        let _ = writeln!(s, "                self._lib.{pfx}_dlpack_delete_versioned(dlm_ptr)");
        let _ = writeln!(s, "                raise");
        let _ = writeln!(s, "        status = self._lib.{pfx}_tensor_to_dlpack_copy(self._ctx, ptr, ctypes.byref(out_dlm))");
        let _ = writeln!(s, "        self._check_status(status)");
        let _ = writeln!(s, "        dlm_ptr = out_dlm.value");
        let _ = writeln!(s, "        if not dlm_ptr:");
        let _ = writeln!(s, "            raise KerError(\"Ker tensor_to_dlpack_copy returned NULL\")");
        let _ = writeln!(s, "        try:");
        let _ = writeln!(s, "            return _PyCapsule_New(dlm_ptr, self._lib._dlpack_name_legacy, self._lib._dlpack_dtor_legacy)");
        let _ = writeln!(s, "        except BaseException:");
        let _ = writeln!(s, "            self._lib.{pfx}_dlpack_delete_legacy(dlm_ptr)");
        let _ = writeln!(s, "            raise");
        let _ = writeln!(s);
        let _ = writeln!(s, "    def take_tensor(self, handle: KerHandle) -> KerTensor:");
        let _ = writeln!(s, "        \"\"\"Transfer ownership of a Tensor KerHandle into a KerTensor with zero copies.\"\"\"");
        let _ = writeln!(s, "        if isinstance(handle, KerTensor):");
        let _ = writeln!(s, "            handle._raw_tensor_for(self)");
        let _ = writeln!(s, "            return handle");
        let _ = writeln!(s, "        if not isinstance(handle, KerHandle):");
        let _ = writeln!(s, "            raise TypeError(\"handle must be a KerHandle, not \" + type(handle).__name__)");
        let _ = writeln!(s, "        ptr = handle._raw_for(self, \"Tensor\")");
        let _ = writeln!(s, "        handle._ptr = None");
        let _ = writeln!(s, "        return self._wrap_tensor(ptr)");
        let _ = writeln!(s);
    }
    if has_device {
        let _ = writeln!(s, "    def device(self, name: str) -> KerDeviceSession:");
        let _ = writeln!(s, "        \"\"\"Open a scoped KerDeviceSession (e.g. 'metal' or 'reference') bound to this KerContext.\"\"\"");
        let _ = writeln!(s, "        return KerDeviceSession(self, name, _owns_ctx=False)");
        let _ = writeln!(s);
    }
    let _ = writeln!(s, "    def __del__(self) -> None:");
    let _ = writeln!(s, "        self.close()");
    let _ = writeln!(s);
    let _ = writeln!(s, "    @property");
    let _ = writeln!(s, "    def poisoned(self) -> bool:");
    let _ = writeln!(s, "        if not self._ctx:");
    let _ = writeln!(s, "            return True");
    let _ = writeln!(s, "        return bool(self._lib.kt_ctx_poisoned(self._ctx))");
    let _ = writeln!(s);
    let _ = writeln!(s, "    def _check_status(self, status: int) -> None:");
    let _ = writeln!(s, "        if status == KT_STATUS_OK:");
    let _ = writeln!(s, "            return");
    let _ = writeln!(s, "        if status == KT_STATUS_ABORT:");
    let _ = writeln!(s, "            self._lib.kt_ctx_abort_discard(self._ctx)");
    let _ = writeln!(s, "            raise KerAbortError(\"Ker function exited with unhandled Throw/abort\")");
    let _ = writeln!(s, "        code = ctypes.c_uint32(0)");
    let _ = writeln!(s, "        span = ctypes.c_uint32(0)");
    let _ = writeln!(s, "        msg = ctypes.c_char_p(None)");
    let _ = writeln!(s, "        self._lib.kt_ctx_error(self._ctx, ctypes.byref(code), ctypes.byref(span), ctypes.byref(msg))");
    let _ = writeln!(s, "        text = msg.value.decode(\"utf-8\", \"replace\") if msg.value else \"trap\"");
    let _ = writeln!(s, "        if status == KT_STATUS_INVALID:");
    let _ = writeln!(s, "            raise KerError(text)");
    let _ = writeln!(s, "        raise KerTrapError(int(code.value), int(span.value), text)");
    let _ = writeln!(s);
    let mut used_ctx_methods: std::collections::HashSet<String> = [
        "__init__",
        "__enter__",
        "__exit__",
        "__del__",
        "close",
        "poisoned",
        "device",
        "tensor_from_dlpack",
        "tensor_to_dlpack",
        "take_tensor",
        "_release",
        "_wrap",
        "_release_tensor",
        "_wrap_tensor",
        "_tensor_meta",
        "_check_status",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    for ex in exports {
        let fn_name = py_ctx_method_ident(&ex.name, &mut used_ctx_methods);
        let sym = c_ident(&ex.c_symbol);
        let mut sig_params = vec!["self".to_string()];
        for p in &ex.params {
            sig_params.push(format!("{}: {}", py_ident(&p.name), py_type_hint(&p.ty)));
        }
        let _ = writeln!(s, "    def {fn_name}({}) -> {}:", sig_params.join(", "), py_type_hint(&ex.ret));
        if let Some(doc) = &ex.doc {
            let _ = writeln!(s, "        {}", py_str_lit(doc));
        }
        let _ = writeln!(s, "        if not self._ctx:");
        let _ = writeln!(s, "            raise RuntimeError(\"KerContext is closed\")");
        let mut call_args = vec!["self._ctx".to_string()];
        for p in &ex.params {
            let pn = py_ident(&p.name);
            if let Some((lo, hi)) = int_range(&p.ty) {
                let _ = writeln!(s, "        _arg_{pn} = _check_int({}, {pn}, {lo}, {hi})", py_str_lit(&pn));
                call_args.push(format!("_arg_{pn}"));
                continue;
            }
            match &p.ty {
                AbiTy::OpaqueHandle(kind) => {
                    let _ = writeln!(s, "        if not isinstance({pn}, KerHandle):");
                    let _ = writeln!(s, "            raise TypeError(\"{pn} must be a KerHandle, not \" + type({pn}).__name__)");
                    let _ = writeln!(s, "        _arg_{pn} = ctypes.c_void_p({pn}._raw_for(self, {}))", py_str_lit(kind));
                    call_args.push(format!("_arg_{pn}"));
                }
                AbiTy::Tensor => {
                    let _ = writeln!(s, "        if isinstance({pn}, KerTensor):");
                    let _ = writeln!(s, "            _arg_{pn} = ctypes.c_void_p({pn}._raw_tensor_for(self))");
                    let _ = writeln!(s, "        elif isinstance({pn}, KerHandle) and {pn}.kind == \"Tensor\":");
                    let _ = writeln!(s, "            _arg_{pn} = ctypes.c_void_p({pn}._raw_for(self, \"Tensor\"))");
                    let _ = writeln!(s, "        else:");
                    let _ = writeln!(s, "            raise TypeError(\"{pn} must be a KerTensor, not \" + type({pn}).__name__)");
                    call_args.push(format!("_arg_{pn}"));
                }
                AbiTy::Bool => {
                    let _ = writeln!(s, "        _arg_{pn} = ctypes.c_uint8(1 if {pn} else 0)");
                    call_args.push(format!("_arg_{pn}"));
                }
                AbiTy::Dual => {
                    let _ = writeln!(s, "        _arg_{pn} = _KtAbiDual(float({pn}.primal), float({pn}.tangent))");
                    call_args.push(format!("_arg_{pn}"));
                }
                AbiTy::BytesView => {
                    let _ = writeln!(s, "        _buf_{pn} = bytes({pn})");
                    let _ = writeln!(s, "        _raw_{pn} = (ctypes.c_uint8 * len(_buf_{pn})).from_buffer_copy(_buf_{pn})");
                    let _ = writeln!(s, "        _arg_{pn} = _KtBytesView(_raw_{pn}, len(_buf_{pn}))");
                    call_args.push(format!("_arg_{pn}"));
                }
                AbiTy::F64Slice => {
                    let _ = writeln!(s, "        _arr_{pn} = _py_array(\"d\", {pn})");
                    let _ = writeln!(s, "        _ptr_{pn} = ctypes.cast(_arr_{pn}.buffer_info()[0], ctypes.POINTER(ctypes.c_double))");
                    let _ = writeln!(s, "        _arg_{pn} = _KtF64Slice(_ptr_{pn}, len(_arr_{pn}))");
                    call_args.push(format!("_arg_{pn}"));
                }
                _ => {
                    call_args.push(pn);
                }
            }
        }
        if ex.ret != AbiTy::Unit {
            let _ = writeln!(s, "        _out = {}()", py_ctype(&ex.ret));
            call_args.push("ctypes.byref(_out)".to_string());
        }
        let _ = writeln!(s, "        _status = self._lib.{sym}({})", call_args.join(", "));
        let _ = writeln!(s, "        self._check_status(_status)");
        match &ex.ret {
            AbiTy::Unit => {
                let _ = writeln!(s, "        return None");
            }
            AbiTy::Bool => {
                let _ = writeln!(s, "        return bool(_out.value)");
            }
            AbiTy::I64
            | AbiTy::I32
            | AbiTy::U8
            | AbiTy::I8
            | AbiTy::I16
            | AbiTy::U16
            | AbiTy::U32
            | AbiTy::U64 => {
                let _ = writeln!(s, "        return int(_out.value)");
            }
            AbiTy::F64 | AbiTy::F32 => {
                let _ = writeln!(s, "        return float(_out.value)");
            }
            AbiTy::Dual => {
                let _ = writeln!(s, "        return Dual(float(_out.primal), float(_out.tangent))");
            }
            AbiTy::OpaqueHandle(kind) => {
                let _ = writeln!(s, "        return self._wrap(_out.value, {})", py_str_lit(kind));
            }
            AbiTy::Tensor => {
                let _ = writeln!(s, "        return self._wrap_tensor(_out.value)");
            }
            AbiTy::BytesView => {
                let _ = writeln!(s, "        return ctypes.string_at(_out.data, _out.len)");
            }
            AbiTy::F64Slice => {
                let _ = writeln!(s, "        return [float(_out.data[i]) for i in range(_out.len)]");
            }
        }
        let _ = writeln!(s);
    }
    if has_device {
        let _ = writeln!(s, "def device(name: str, lib_path: Optional[Union[str, Path]] = None) -> KerDeviceSession:");
        let _ = writeln!(s, "    \"\"\"Open a standalone KerDeviceSession backed by its own isolated KerContext.\"\"\"");
        let _ = writeln!(s, "    ctx = KerContext(lib_path)");
        let _ = writeln!(s, "    return KerDeviceSession(ctx, name, _owns_ctx=True)");
        let _ = writeln!(s);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    #[test]
    fn e2e_c_header_and_python_wrapper_compile_and_isolate_traps() {
        let exports = vec![
            ExportSig {
                name: "add_checked".into(),
                c_symbol: "kt_export_add_checked".into(),
                params: vec![
                    ExportParam { name: "a".into(), ty: AbiTy::I64 },
                    ExportParam { name: "b".into(), ty: AbiTy::I64 },
                ],
                ret: AbiTy::I64,
                doc: Some("Checked 64-bit integer addition (traps on overflow).".into()),
            },
            ExportSig {
                name: "dual_mul".into(),
                c_symbol: "kt_export_dual_mul".into(),
                params: vec![
                    ExportParam { name: "x".into(), ty: AbiTy::Dual },
                    ExportParam { name: "y".into(), ty: AbiTy::Dual },
                ],
                ret: AbiTy::Dual,
                doc: Some("Forward-mode Dual multiplication.".into()),
            },
            ExportSig {
                name: "dot_f64".into(),
                c_symbol: "kt_export_dot_f64".into(),
                params: vec![
                    ExportParam { name: "xs".into(), ty: AbiTy::F64Slice },
                    ExportParam { name: "ys".into(), ty: AbiTy::F64Slice },
                ],
                ret: AbiTy::F64,
                doc: Some("Dot product over contiguous f64 slices.".into()),
            },
        ];

        let dir = std::env::temp_dir().join(format!("ker_bindgen_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let h_path = dir.join("demo_ker.h");
        let py_path = dir.join("demo_ker.py");
        let c_path = dir.join("demo_ker_impl.c");
        let lib_name = if cfg!(target_os = "macos") { "libdemo_ker.dylib" } else { "libdemo_ker.so" };
        let lib_path = dir.join(lib_name);

        let header = emit_c_header("demo_ker", "sha256:demo001", &exports);
        assert!(!header.contains("KtHeader"), "KtHeader must remain opaque across FFI!");
        let py = emit_python_wrapper("demo_ker", lib_name, "sha256:demo001", &exports);
        std::fs::write(&h_path, &header).unwrap();
        std::fs::write(&py_path, &py).unwrap();

        let c_impl = r#"
#include "demo_ker.h"
#include <stdlib.h>
#include <limits.h>

struct KtCtx {
    int poisoned;
    uint32_t err_code;
    uint32_t err_span;
    const char *err_msg;
};

KtCtx *kt_ctx_new(void) {
    KtCtx *c = (KtCtx *)calloc(1, sizeof(KtCtx));
    return c;
}
void kt_ctx_free(KtCtx *c) { free(c); }
int32_t kt_ctx_poisoned(const KtCtx *c) { return !c || c->poisoned; }
int32_t kt_ctx_error(const KtCtx *c, uint32_t *code, uint32_t *span, const char **msg) {
    if (!c) return 0;
    if (code) *code = c->err_code;
    if (span) *span = c->err_span;
    if (msg) *msg = c->err_msg;
    return c->poisoned;
}
void kt_ctx_abort_discard(KtCtx *c) { (void)c; }

int32_t kt_export_add_checked(KtCtx *ctx, int64_t a, int64_t b, int64_t *out) {
    if (!ctx || ctx->poisoned) return KT_STATUS_TRAP;
    if ((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b)) {
        ctx->poisoned = 1;
        ctx->err_code = 2;
        ctx->err_span = 42;
        ctx->err_msg = "i64 add overflow";
        return KT_STATUS_TRAP;
    }
    if (out) *out = a + b;
    return KT_STATUS_OK;
}

int32_t kt_export_dual_mul(KtCtx *ctx, KtAbiDual x, KtAbiDual y, KtAbiDual *out) {
    if (!ctx || ctx->poisoned) return KT_STATUS_TRAP;
    if (out) {
        out->primal = x.primal * y.primal;
        out->tangent = x.primal * y.tangent + x.tangent * y.primal;
    }
    return KT_STATUS_OK;
}

int32_t kt_export_dot_f64(KtCtx *ctx, KtF64Slice xs, KtF64Slice ys, double *out) {
    if (!ctx || ctx->poisoned) return KT_STATUS_TRAP;
    if (xs.len != ys.len) {
        ctx->poisoned = 1;
        ctx->err_code = 4;
        ctx->err_span = 99;
        ctx->err_msg = "dot length mismatch";
        return KT_STATUS_TRAP;
    }
    double acc = 0.0;
    for (size_t i = 0; i < xs.len; i++) acc += xs.data[i] * ys.data[i];
    if (out) *out = acc;
    return KT_STATUS_OK;
}
"#;
        std::fs::write(&c_path, c_impl).unwrap();

        let cc_env = std::env::var("CC").ok().filter(|s| !s.trim().is_empty()).unwrap_or_else(|| "cc".into());
        let mut cc_argv = cc_env.split_ascii_whitespace();
        let cc = Command::new(cc_argv.next().unwrap_or("cc"))
            .args(cc_argv)
            .args(["-shared", "-fPIC", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-Wpedantic"])
            .arg("-I").arg(&dir)
            .arg(&c_path)
            .arg("-o").arg(&lib_path)
            .output()
            .expect("cc");
        assert!(cc.status.success(), "cc failed: {}", String::from_utf8_lossy(&cc.stderr));

        let py_test = r#"
import sys
sys.path.insert(0, sys.argv[1])
import demo_ker

with demo_ker.KerContext() as ctx_a, demo_ker.KerContext() as ctx_b:
    assert ctx_a.add_checked(20, 22) == 42
    d = ctx_a.dual_mul(demo_ker.Dual(3.0, 1.0), demo_ker.Dual(2.0, 0.5))
    assert d == demo_ker.Dual(6.0, 3.5), d
    assert abs(ctx_a.dot_f64([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]) - 32.0) < 1e-12

    # Trigger overflow trap in Context A
    trapped = False
    try:
        ctx_a.add_checked((1 << 63) - 1, 1)
    except demo_ker.KerTrapError as e:
        trapped = True
        assert e.code == 2 and e.span == 42 and "overflow" in e.message, repr(e)
    assert trapped and ctx_a.poisoned

    # Context B stays completely isolated and healthy!
    assert not ctx_b.poisoned
    assert ctx_b.add_checked(100, 23) == 123
    assert abs(ctx_b.dot_f64([2.5, 4.0], [2.0, 3.0]) - 17.0) < 1e-12
print("PYTHON_BINDGEN_OK")
"#;
        let run = Command::new("python3")
            .args(["-c", py_test])
            .arg(&dir)
            .output()
            .expect("python3");
        assert!(
            run.status.success() && String::from_utf8_lossy(&run.stdout).contains("PYTHON_BINDGEN_OK"),
            "python test failed:\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr)
        );
    }

    #[test]
    fn abi_ty_from_lir_maps_scalars_runtime_objects_and_rejects_linear_or_internal_reps() {
        use crate::lir::{Layout, LayoutDef, Lir, Rep, RtObj, Val};
        let mut lir = Lir::default();
        for o in [RtObj::String, RtObj::ArrayF64, RtObj::Dict, RtObj::Dir, RtObj::Tensor] {
            lir.layouts.push(LayoutDef::runtime(o));
        }
        let r = |i: u32| Val::owned(Rep::Ref(Layout(i)));
        assert_eq!(abi_ty_from_lir(&lir, Val::copy(Rep::Char)), Ok(AbiTy::U32));
        assert_eq!(abi_ty_from_lir(&lir, Val::copy(Rep::I8)), Ok(AbiTy::I8));
        assert_eq!(abi_ty_from_lir(&lir, Val::copy(Rep::U64)), Ok(AbiTy::U64));
        assert_eq!(abi_ty_from_lir(&lir, r(0)), Ok(AbiTy::BytesView));
        assert_eq!(abi_ty_from_lir(&lir, r(1)), Ok(AbiTy::F64Slice));
        assert_eq!(abi_ty_from_lir(&lir, r(2)), Ok(AbiTy::OpaqueHandle("Dict".into())));
        assert!(abi_ty_from_lir(&lir, r(3)).unwrap_err().contains("Dir"));
        assert_eq!(abi_ty_from_lir(&lir, r(4)), Ok(AbiTy::Tensor));
        assert!(abi_ty_from_lir(&lir, Val::copy(Rep::Evidence)).is_err());
        assert!(abi_ty_from_lir(&lir, Val::owned(Rep::Erased)).is_err());
        let hdr = emit_c_header(
            "scalars",
            "sha256:s",
            &[ExportSig {
                name: "f".into(),
                c_symbol: "kt_export_f".into(),
                params: vec![ExportParam { name: "c".into(), ty: AbiTy::U32 }],
                ret: AbiTy::I16,
                doc: None,
            }],
        );
        assert!(hdr.contains("int32_t kt_export_f(KtCtx *ctx, uint32_t c, int16_t *out);"), "{hdr}");
        assert!(!hdr.contains("KER_DLPACK_ABI_DEFINED"), "non-tensor module should omit DLPack decls");
    }

    #[test]
    fn dlpack_c_header_shim_and_python_wrapper_emit_cleanly() {
        let exports = vec![
            ExportSig {
                name: "tensor_sum".into(),
                c_symbol: "kt_export_tensor_sum".into(),
                params: vec![ExportParam { name: "t".into(), ty: AbiTy::Tensor }],
                ret: AbiTy::F64,
                doc: Some("Strict f64 reduction over a tensor.".into()),
            },
            ExportSig {
                name: "tensor_matmul".into(),
                c_symbol: "kt_export_tensor_matmul".into(),
                params: vec![
                    ExportParam { name: "a".into(), ty: AbiTy::Tensor },
                    ExportParam { name: "b".into(), ty: AbiTy::Tensor },
                ],
                ret: AbiTy::Tensor,
                doc: Some("2D matrix multiplication.".into()),
            },
            ExportSig {
                name: "step_weights".into(),
                c_symbol: "kt_export_step_weights".into(),
                params: vec![
                    ExportParam { name: "weights".into(), ty: AbiTy::OpaqueHandle("Tensor".into()) },
                    ExportParam { name: "x".into(), ty: AbiTy::Tensor },
                ],
                ret: AbiTy::OpaqueHandle("Tensor".into()),
                doc: None,
            },
        ];

        let header = emit_c_header("ker_ml", "sha256:dlpack08", &exports);
        assert!(!header.contains("KtHeader"), "KtHeader must remain opaque across FFI!");
        assert!(header.contains("#ifndef KER_DLPACK_ABI_DEFINED"), "{header}");
        assert!(header.contains("typedef struct DLManagedTensor"), "{header}");
        assert!(header.contains("typedef KtOpaqueHandle *KtHandle;"), "{header}");
        assert!(header.contains("int32_t ker_ml_tensor_from_dlpack(KtCtx *ctx, DLManagedTensor *src, KtHandle *out_handle);"), "{header}");
        assert!(header.contains("int32_t ker_ml_tensor_to_dlpack(KtCtx *ctx, KtHandle h, DLManagedTensor **out_dlm);"), "{header}");
        assert!(header.contains("int32_t ker_ml_tensor_meta(KtCtx *ctx, KtHandle h, uint16_t *out_dtype, uint32_t *out_ndim, int64_t *out_shape, uint32_t shape_cap);"), "{header}");
        assert!(header.contains("void ker_ml_tensor_drop(KtCtx *ctx, KtHandle h);"), "{header}");
        assert!(header.contains("int32_t kt_export_tensor_sum(KtCtx *ctx, KtHandle t, double *out);"), "{header}");
        assert!(header.contains("int32_t kt_export_tensor_matmul(KtCtx *ctx, KtHandle a, KtHandle b, KtHandle *out);"), "{header}");

        let shim = emit_dlpack_c_shim("ker_ml");
        assert!(shim.contains("kt_tensor_try_from_dlpack_copy(c, f->src, 1, &f->err)"), "{shim}");
        assert!(shim.contains("kt_tensor_to_dlpack_versioned(c, (const KtTensor *)(const void *)hdr, f->force_copy)"), "{shim}");
        assert!(shim.contains("ker_ml_dlpack_pycapsule_dtor(void *cap)"), "{shim}");
        assert!(shim.contains("ker_ml_dlpack_versioned_pycapsule_dtor(void *cap)"), "{shim}");
        assert!(shim.contains("kt_ctx_run(ctx, ker_ml_from_dlpack_thunk, &frame)"), "{shim}");
        assert!(shim.contains("void ker_ml_tensor_drop(KtCtx *ctx, KtHandle h)"), "{shim}");

        let py = emit_python_wrapper("ker_ml", "libker_ml.so", "sha256:dlpack08", &exports);
        assert!(py.contains("class KerTensor(KerHandle):"), "{py}");
        assert!(py.contains("def tensor_from_dlpack("), "{py}");
        assert!(py.contains("def __dlpack__("), "{py}");
        assert!(py.contains("def __dlpack_device__("), "{py}");
        assert!(py.contains("lib.ker_ml_tensor_from_dlpack.argtypes"), "{py}");
        assert!(py.contains("lib.kt_handle_drop.argtypes"), "{py}");
        assert!(py.contains("PyCapsule_New"), "{py}");
        assert!(py.contains("PyCapsule_SetName"), "{py}");

        // Syntax-check generated Python with python3 ast.parse (zero external deps).
        let check = Command::new("python3")
            .args(["-c", "import ast, sys; ast.parse(sys.stdin.read()); print('PY_AST_OK')"])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .and_then(|mut child| {
                use std::io::Write as _;
                child.stdin.take().unwrap().write_all(py.as_bytes())?;
                child.wait_with_output()
            })
            .expect("python3 ast.parse");
        assert!(
            check.status.success() && String::from_utf8_lossy(&check.stdout).contains("PY_AST_OK"),
            "generated Python failed ast.parse:\n{}",
            String::from_utf8_lossy(&check.stderr)
        );
    }
}
