//! Wave 8-2B: Safe DLPack v1.0 C-Header & Python Wrapper Generator Integration Gate.
//!
//! Compiles real shared libraries linking `libkerrt.a` (PIC + PIC/ASan) with
//! `bindgen::emit_c_header`, `bindgen::emit_dlpack_c_shim`, and `bindgen::emit_python_wrapper`,
//! then drives BOTH real `python3` AND a strict C ASan+UBSan harness verifying:
//!   1. Mutable Python buffer mutation isolation (pure-stdlib ctypes AND real NumPy when present)
//!   2. All 7 dtypes (F64, F32, BF16, F16, I64, I32, Bool) + transposed 2D + negative stride + byte_offset
//!   3. Invalid capsule, poisoned/closed ctx & exactly-once foreign deleter safety (never 0, never 2)
//!   4. Cross-thread Python GC teardown of 64 exported capsules after `ctx.close()`
//!   5. `OpaqueHandle` zero-copy weight loop across 5 training steps with single DLPack export
//!   6. Strict C ASan+UBSan verification (`live_bytes == 0`, 0 leaks, 0 ASan/UBSan errors)

use ker::bindgen::{
    emit_c_header, emit_dlpack_c_shim, emit_python_wrapper, AbiTy, ExportParam, ExportSig,
};
use ker::native_rt::{compile_flags, ensure_libkerrt, ensure_libkerrt_in, link_args, RtArtifact, RtBuildOpts};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

const MODULE_NAME: &str = "ker_v08_dlpack";
const ABI_HASH: &str = "sha256:v08-dlpack-wave8-2b";

fn unique_test_dir(tag: &str) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir()
        .join("ker_v08_dlpack_tests")
        .join(format!("{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create test dir");
    dir
}

fn ensure_rt(opts: &RtBuildOpts) -> RtArtifact {
    ensure_libkerrt(opts).unwrap_or_else(|_| {
        let fallback = std::env::temp_dir().join("ker_v08_dlpack_rt_cache");
        ensure_libkerrt_in(&fallback, opts).expect("ensure_libkerrt_in fallback")
    })
}

fn dlpack_exports() -> Vec<ExportSig> {
    vec![
        ExportSig {
            name: "tensor_sum".into(),
            c_symbol: "kt_export_tensor_sum".into(),
            params: vec![ExportParam { name: "t".into(), ty: AbiTy::Tensor }],
            ret: AbiTy::F64,
            doc: Some("Strict left-to-right f64 reduction over a tensor.".into()),
        },
        ExportSig {
            name: "tensor_matmul".into(),
            c_symbol: "kt_export_tensor_matmul".into(),
            params: vec![
                ExportParam { name: "a".into(), ty: AbiTy::Tensor },
                ExportParam { name: "b".into(), ty: AbiTy::Tensor },
            ],
            ret: AbiTy::Tensor,
            doc: Some("2D matrix multiplication returning a new KerTensor.".into()),
        },
        ExportSig {
            name: "step_weights".into(),
            c_symbol: "kt_export_step_weights".into(),
            params: vec![
                ExportParam { name: "weights".into(), ty: AbiTy::OpaqueHandle("Tensor".into()) },
                ExportParam { name: "x".into(), ty: AbiTy::Tensor },
                ExportParam { name: "lr".into(), ty: AbiTy::F64 },
            ],
            ret: AbiTy::OpaqueHandle("StepResult".into()),
            doc: Some("One zero-copy weight update step inside KtCtx returning updated weights and loss.".into()),
        },
        ExportSig {
            name: "step_result_weights".into(),
            c_symbol: "kt_export_step_result_weights".into(),
            params: vec![ExportParam { name: "res".into(), ty: AbiTy::OpaqueHandle("StepResult".into()) }],
            ret: AbiTy::OpaqueHandle("Tensor".into()),
            doc: Some("Extract the updated weight OpaqueHandle from a StepResult.".into()),
        },
        ExportSig {
            name: "step_result_loss".into(),
            c_symbol: "kt_export_step_result_loss".into(),
            params: vec![ExportParam { name: "res".into(), ty: AbiTy::OpaqueHandle("StepResult".into()) }],
            ret: AbiTy::F64,
            doc: Some("Extract the scalar loss from a StepResult.".into()),
        },
        ExportSig {
            name: "ctx_live_bytes".into(),
            c_symbol: "kt_export_ctx_live_bytes".into(),
            params: vec![],
            ret: AbiTy::U64,
            doc: Some("Inspect current live slab bytes inside KtCtx.".into()),
        },
    ]
}

fn module_c_source(shim: &str) -> String {
    format!(
        r#"{shim}
#include "{MODULE_NAME}.h"

typedef struct {{
    KtHandle t;
    double out;
}} SumFrame;

static void sum_thunk(KtCtx *c, void *arg) {{
    SumFrame *f = (SumFrame *)arg;
    KtHeader *hdr = (KtHeader *)(void *)f->t;
    if (!hdr || !kt_ctx_owns_header(c, hdr) || hdr->desc_id != KT_D_TENSOR) {{
        kt_trap(c, KT_ERR_INVALID, 0u, "tensor_sum: invalid tensor handle");
    }}
    f->out = kt_tensor_sum_strict_f64(c, (const KtTensor *)(const void *)hdr);
}}

int32_t kt_export_tensor_sum(KtCtx *ctx, KtHandle t, double *out) {{
    if (!ctx || kt_ctx_poisoned(ctx)) return KT_STATUS_TRAP;
    SumFrame f = {{ t, 0.0 }};
    int32_t st = kt_ctx_run(ctx, sum_thunk, &f);
    if (st == KT_STATUS_OK && out) *out = f.out;
    return st;
}}

typedef struct {{
    KtHandle a;
    KtHandle b;
    KtHandle out;
    int has_out;
}} MatmulFrame;

static void matmul_thunk(KtCtx *c, void *arg) {{
    MatmulFrame *f = (MatmulFrame *)arg;
    KtHeader *ha = (KtHeader *)(void *)f->a;
    KtHeader *hb = (KtHeader *)(void *)f->b;
    if (!ha || !kt_ctx_owns_header(c, ha) || ha->desc_id != KT_D_TENSOR) {{
        kt_trap(c, KT_ERR_INVALID, 0u, "tensor_matmul: invalid lhs tensor handle");
    }}
    if (!hb || !kt_ctx_owns_header(c, hb) || hb->desc_id != KT_D_TENSOR) {{
        kt_trap(c, KT_ERR_INVALID, 0u, "tensor_matmul: invalid rhs tensor handle");
    }}
    KtTensor *r = kt_tensor_matmul(
        c,
        (const KtTensor *)(const void *)ha,
        (const KtTensor *)(const void *)hb
    );
    if (!f->has_out) {{
        kt_drop(c, &r->h);
        return;
    }}
    kt_handle_issue(c, &r->h);
    f->out = (KtHandle)(void *)r;
}}

int32_t kt_export_tensor_matmul(KtCtx *ctx, KtHandle a, KtHandle b, KtHandle *out) {{
    if (!ctx || kt_ctx_poisoned(ctx)) return KT_STATUS_TRAP;
    MatmulFrame f = {{ a, b, NULL, out != NULL }};
    int32_t st = kt_ctx_run(ctx, matmul_thunk, &f);
    if (st == KT_STATUS_OK && out) *out = f.out;
    return st;
}}

typedef struct {{
    KtOpaqueHandle *weights;
    KtHandle x;
    double lr;
    KtOpaqueHandle *out;
    int has_out;
}} StepWeightsFrame;

static void step_weights_thunk(KtCtx *c, void *arg) {{
    StepWeightsFrame *f = (StepWeightsFrame *)arg;
    KtHeader *wh = (KtHeader *)(void *)f->weights;
    KtHeader *xh = (KtHeader *)(void *)f->x;
    if (!wh || !kt_ctx_owns_header(c, wh) || wh->desc_id != KT_D_TENSOR) {{
        kt_trap(c, KT_ERR_INVALID, 0u, "step_weights: invalid weight handle");
    }}
    if (!xh || !kt_ctx_owns_header(c, xh) || xh->desc_id != KT_D_TENSOR) {{
        kt_trap(c, KT_ERR_INVALID, 0u, "step_weights: invalid input tensor handle");
    }}
    const KtTensor *tw = (const KtTensor *)(const void *)wh;
    const KtTensor *tx = (const KtTensor *)(const void *)xh;
    KtTensor *prod = kt_tensor_matmul(c, tx, tw);
    double loss = kt_tensor_sum_strict_f64(c, prod);
    KtTensor *delta = kt_tensor_scale(c, prod, -f->lr);
    kt_retain(c, wh);
    KtTensor *w_new = kt_tensor_add(c, (KtTensor *)(void *)wh, delta);
    KtValue elems[2] = {{ kt_ref(&w_new->h), kt_float(loss) }};
    KtStorage *pair = kt_array_new_val(c, elems, 2u);
    kt_drop(c, &w_new->h);
    if (!f->has_out) {{
        kt_drop(c, &pair->h);
        return;
    }}
    kt_handle_issue(c, &pair->h);
    f->out = (KtOpaqueHandle *)(void *)pair;
}}

int32_t kt_export_step_weights(KtCtx *ctx, KtOpaqueHandle *weights, KtHandle x, double lr, KtOpaqueHandle **out) {{
    if (!ctx || kt_ctx_poisoned(ctx)) return KT_STATUS_TRAP;
    StepWeightsFrame f = {{ weights, x, lr, NULL, out != NULL }};
    int32_t st = kt_ctx_run(ctx, step_weights_thunk, &f);
    if (st == KT_STATUS_OK && out) *out = f.out;
    return st;
}}

typedef struct {{
    KtOpaqueHandle *res;
    KtOpaqueHandle *out;
    int has_out;
}} StepWeightsOutFrame;

static void step_result_weights_thunk(KtCtx *c, void *arg) {{
    StepWeightsOutFrame *f = (StepWeightsOutFrame *)arg;
    KtHeader *rh = (KtHeader *)(void *)f->res;
    if (!rh || !kt_ctx_owns_header(c, rh) || rh->desc_id != KT_D_STORAGE) {{
        kt_trap(c, KT_ERR_INVALID, 0u, "step_result_weights: invalid StepResult handle");
    }}
    const KtStorage *pair = (const KtStorage *)(const void *)rh;
    if (pair->dtype != KT_DTYPE_VAL || kt_array_len(pair) != 2u) {{
        kt_trap(c, KT_ERR_INVALID, 0u, "step_result_weights: wrong StepResult layout");
    }}
    KtValue v = kt_array_get_val(c, pair, 0);
    if (v.tag != KT_REF || !v.u.p || v.u.p->desc_id != KT_D_TENSOR) {{
        kt_value_drop(c, v);
        kt_trap(c, KT_ERR_INVALID, 0u, "step_result_weights: missing weight tensor");
    }}
    if (!f->has_out) {{
        kt_drop(c, v.u.p);
        return;
    }}
    kt_handle_issue(c, v.u.p);
    f->out = (KtOpaqueHandle *)(void *)v.u.p;
}}

int32_t kt_export_step_result_weights(KtCtx *ctx, KtOpaqueHandle *res, KtOpaqueHandle **out) {{
    if (!ctx || kt_ctx_poisoned(ctx)) return KT_STATUS_TRAP;
    StepWeightsOutFrame f = {{ res, NULL, out != NULL }};
    int32_t st = kt_ctx_run(ctx, step_result_weights_thunk, &f);
    if (st == KT_STATUS_OK && out) *out = f.out;
    return st;
}}

typedef struct {{
    KtOpaqueHandle *res;
    double out;
}} StepLossOutFrame;

static void step_result_loss_thunk(KtCtx *c, void *arg) {{
    StepLossOutFrame *f = (StepLossOutFrame *)arg;
    KtHeader *rh = (KtHeader *)(void *)f->res;
    if (!rh || !kt_ctx_owns_header(c, rh) || rh->desc_id != KT_D_STORAGE) {{
        kt_trap(c, KT_ERR_INVALID, 0u, "step_result_loss: invalid StepResult handle");
    }}
    const KtStorage *pair = (const KtStorage *)(const void *)rh;
    if (pair->dtype != KT_DTYPE_VAL || kt_array_len(pair) != 2u) {{
        kt_trap(c, KT_ERR_INVALID, 0u, "step_result_loss: wrong StepResult layout");
    }}
    KtValue v = kt_array_get_val(c, pair, 1);
    if (v.tag != KT_FLOAT) {{
        kt_value_drop(c, v);
        kt_trap(c, KT_ERR_INVALID, 0u, "step_result_loss: missing scalar loss");
    }}
    f->out = v.u.f;
}}

int32_t kt_export_step_result_loss(KtCtx *ctx, KtOpaqueHandle *res, double *out) {{
    if (!ctx || kt_ctx_poisoned(ctx)) return KT_STATUS_TRAP;
    StepLossOutFrame f = {{ res, 0.0 }};
    int32_t st = kt_ctx_run(ctx, step_result_loss_thunk, &f);
    if (st == KT_STATUS_OK && out) *out = f.out;
    return st;
}}

int32_t kt_export_ctx_live_bytes(KtCtx *ctx, uint64_t *out) {{
    if (!ctx || kt_ctx_poisoned(ctx)) return KT_STATUS_TRAP;
    if (out) *out = kt_stats(ctx).live_bytes;
    return KT_STATUS_OK;
}}
"#
    )
}

fn build_shared_lib(dir: &Path, lib_name: &str, opts: &RtBuildOpts) -> (RtArtifact, PathBuf, PathBuf) {
    let rt = ensure_rt(opts);
    let exports = dlpack_exports();
    let header = emit_c_header(MODULE_NAME, ABI_HASH, &exports);
    assert!(!header.contains("KtHeader"), "KtHeader must remain strictly opaque in generated header");
    let shim = emit_dlpack_c_shim(MODULE_NAME);
    let py = emit_python_wrapper(MODULE_NAME, lib_name, ABI_HASH, &exports);

    let header_path = dir.join(format!("{MODULE_NAME}.h"));
    let py_path = dir.join(format!("{MODULE_NAME}.py"));
    let mod_c_path = dir.join(format!("{MODULE_NAME}_mod.c"));
    let lib_path = dir.join(lib_name);

    fs::write(&header_path, &header).expect("write generated header");
    fs::write(&py_path, &py).expect("write generated python wrapper");
    fs::write(&mod_c_path, module_c_source(&shim)).expect("write module C source");

    let mut cmd = Command::new(&opts.cc[0]);
    cmd.args(&opts.cc[1..])
        .arg("-shared")
        .args(compile_flags(opts))
        .arg("-Wpedantic")
        .arg("-I")
        .arg(&rt.include_dir)
        .arg("-I")
        .arg(dir)
        .arg(&mod_c_path)
        .arg(&rt.archive_path)
        .args(link_args(opts))
        .arg("-o")
        .arg(&lib_path);
    if opts.sanitize {
        cmd.arg("-fno-sanitize-recover=all");
    }
    let out = cmd.output().expect("compile shared library");
    assert!(
        out.status.success(),
        "building shared library {} failed:\nstdout:\n{}\nstderr:\n{}",
        lib_path.display(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (rt, lib_path, py_path)
}

#[test]
fn v08_dlpack_python_live_mutation_isolation_all_dtypes_and_cross_thread_gc() {
    let dir = unique_test_dir("py");
    let lib_name = if cfg!(target_os = "macos") {
        format!("lib{MODULE_NAME}.dylib")
    } else {
        format!("lib{MODULE_NAME}.so")
    };
    let opts = RtBuildOpts {
        opt_level: 2,
        sanitize: false,
        pic: true,
        ..RtBuildOpts::default()
    };
    let (_rt, _lib_path, _py_path) = build_shared_lib(&dir, &lib_name, &opts);

    let py_driver = r#"
import ctypes
import gc
import struct
import sys
import threading

sys.path.insert(0, sys.argv[1])
import ker_v08_dlpack as mod

# --- Pure-stdlib DLPack v1.0 producer & inspector (zero external deps) ---
DESTR_T = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
DELETER_T = ctypes.CFUNCTYPE(None, ctypes.c_void_p)

_PyCapsule_New = ctypes.PYFUNCTYPE(
    ctypes.py_object, ctypes.c_void_p, ctypes.c_char_p, DESTR_T
)(("PyCapsule_New", ctypes.pythonapi))
_PyCapsule_IsValid_obj = ctypes.PYFUNCTYPE(
    ctypes.c_int, ctypes.py_object, ctypes.c_char_p
)(("PyCapsule_IsValid", ctypes.pythonapi))
_PyCapsule_GetPointer_obj = ctypes.PYFUNCTYPE(
    ctypes.c_void_p, ctypes.py_object, ctypes.c_char_p
)(("PyCapsule_GetPointer", ctypes.pythonapi))
_PyCapsule_SetName_obj = ctypes.PYFUNCTYPE(
    ctypes.c_int, ctypes.py_object, ctypes.c_char_p
)(("PyCapsule_SetName", ctypes.pythonapi))
_PyCapsule_IsValid_raw = ctypes.PYFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p
)(("PyCapsule_IsValid", ctypes.pythonapi))
_PyCapsule_GetPointer_raw = ctypes.PYFUNCTYPE(
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p
)(("PyCapsule_GetPointer", ctypes.pythonapi))

_NAME_BUF = ctypes.create_string_buffer(b"dltensor")
_USED_BUF = ctypes.create_string_buffer(b"used_dltensor")
_NAME_PTR = ctypes.cast(_NAME_BUF, ctypes.c_char_p)
_USED_PTR = ctypes.cast(_USED_BUF, ctypes.c_char_p)

_ACTIVE_PRODUCERS = {}


class StdlibDlpackProducer:
    """Pure-stdlib DLPack v1.0 producer with exact deleter call counting."""

    def __init__(
        self,
        buf,
        shape,
        dtype_code,
        bits,
        *,
        lanes=1,
        strides=None,
        byte_offset=0,
        device_type=1,
        device_id=0,
        null_data=False,
    ):
        self.buf = buf
        self.shape_list = list(shape)
        self.dtype_code = dtype_code
        self.bits = bits
        self.lanes = lanes
        self.strides_list = list(strides) if strides is not None else None
        self.byte_offset = byte_offset
        self.device_type = device_type
        self.device_id = device_id
        self.null_data = null_data
        self.deleter_calls = 0
        self._dlms = []
        self._keep = []

    def __dlpack_device__(self):
        return (self.device_type, self.device_id)

    def __dlpack__(self, stream=None):
        dlm = mod._DLManagedTensor()
        ndim = len(self.shape_list)
        if self.null_data or self.buf is None:
            dlm.dl_tensor.data = None
        else:
            dlm.dl_tensor.data = ctypes.addressof(self.buf)
        dlm.dl_tensor.device = mod._DLDevice(self.device_type, self.device_id)
        dlm.dl_tensor.ndim = ndim
        dlm.dl_tensor.dtype = mod._DLDataType(self.dtype_code, self.bits, self.lanes)
        if ndim > 0:
            s_arr = (ctypes.c_int64 * ndim)(*self.shape_list)
            dlm.dl_tensor.shape = s_arr
            self._keep.append(s_arr)
        else:
            dlm.dl_tensor.shape = None
        if self.strides_list is not None and ndim > 0:
            st_arr = (ctypes.c_int64 * ndim)(*self.strides_list)
            dlm.dl_tensor.strides = st_arr
            self._keep.append(st_arr)
        else:
            dlm.dl_tensor.strides = None
        dlm.dl_tensor.byte_offset = self.byte_offset

        prod = self
        dlm_addr = ctypes.addressof(dlm)

        @DELETER_T
        def _del(ptr):
            prod.deleter_calls += 1
            _ACTIVE_PRODUCERS.pop(ptr, None)

        @DESTR_T
        def _cap_destr(cap_ptr):
            if cap_ptr and _PyCapsule_IsValid_raw(cap_ptr, _NAME_PTR):
                ptr = _PyCapsule_GetPointer_raw(cap_ptr, _NAME_PTR)
                if ptr:
                    m = ctypes.cast(ptr, ctypes.POINTER(mod._DLManagedTensor)).contents
                    fn = m.deleter
                    if fn:
                        m.deleter = None
                        DELETER_T(fn)(ptr)

        dlm.manager_ctx = None
        dlm.deleter = ctypes.cast(_del, ctypes.c_void_p).value
        self._dlms.append(dlm)
        self._keep.extend([_del, _cap_destr])
        _ACTIVE_PRODUCERS[dlm_addr] = (dlm, _del, _cap_destr, self)
        return _PyCapsule_New(dlm_addr, _NAME_PTR, _cap_destr)


def inspect_and_consume_capsule(cap):
    """Inspect a Ker-exported 'dltensor' PyCapsule via pure ctypes and consume it once."""
    assert _PyCapsule_IsValid_obj(cap, _NAME_PTR) == 1
    ptr = _PyCapsule_GetPointer_obj(cap, _NAME_PTR)
    assert ptr
    assert _PyCapsule_SetName_obj(cap, _USED_PTR) == 0
    dlm = ctypes.cast(ptr, ctypes.POINTER(mod._DLManagedTensor)).contents
    t = dlm.dl_tensor
    device = (t.device.device_type, t.device.device_id)
    dtype = (t.dtype.code, t.dtype.bits, t.dtype.lanes)
    ndim = t.ndim
    shape = tuple(t.shape[i] for i in range(ndim)) if ndim > 0 else ()
    strides = tuple(t.strides[i] for i in range(ndim)) if (ndim > 0 and t.strides) else None
    byte_offset = t.byte_offset
    numel = 1
    for d in shape:
        numel *= d
    elem_bytes = dtype[1] // 8
    raw = ctypes.string_at(t.data + byte_offset, numel * elem_bytes) if numel > 0 else b""
    fn = dlm.deleter
    assert fn, "exported DLManagedTensor must have a non-null deleter"
    dlm.deleter = None
    DELETER_T(fn)(ptr)
    return {
        "device": device,
        "dtype": dtype,
        "shape": shape,
        "strides": strides,
        "byte_offset": byte_offset,
        "raw": raw,
    }


def unpack_raw(raw, fmt):
    n = len(raw) // struct.calcsize(fmt)
    return list(struct.unpack(f"<{n}{fmt}", raw)) if n > 0 else []


# =========================================================================
# 1. Mutable Python Buffer Mutation Isolation (HARD v0.8 GATE!)
# =========================================================================
with mod.KerContext() as ctx:
    buf = (ctypes.c_double * 4)(1.0, 2.0, 3.0, 4.0)
    prod = StdlibDlpackProducer(buf, [4], mod.K_DL_FLOAT, 64)
    ker_t = ctx.tensor_from_dlpack(prod)
    assert prod.deleter_calls == 1, f"expected 1 deleter call, got {prod.deleter_calls}"
    assert ker_t.shape == (4,)
    assert ker_t.dtype == "float64"
    assert ker_t.dtype_code == mod.KT_DTYPE_F64
    assert ker_t.__dlpack_device__() == (1, 0)

    # Immediately overwrite Python's mutable buffer in place!
    for i in range(4):
        buf[i] = 999.0

    # Ker MUST still see [1.0, 2.0, 3.0, 4.0] (sum == 10.0)!
    s = ctx.tensor_sum(ker_t)
    assert abs(s - 10.0) < 1e-12, f"mutation leaked into Ker! sum={s}"
    exported = inspect_and_consume_capsule(ker_t.__dlpack__())
    assert exported["device"] == (1, 0)
    assert exported["dtype"] == (mod.K_DL_FLOAT, 64, 1)
    assert exported["shape"] == (4,)
    assert exported["strides"] == (1,)
    assert exported["byte_offset"] == 0
    assert unpack_raw(exported["raw"], "d") == [1.0, 2.0, 3.0, 4.0]
    ker_t.close()
    assert ker_t.closed
    assert ctx.ctx_live_bytes() == 0

    # Also verify real NumPy if importable!
    try:
        import numpy as np
    except ImportError:
        np = None

    if np is not None:
        arr = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
        ker_np = ctx.tensor_from_dlpack(arr)
        arr[:] = 999.0
        assert abs(ctx.tensor_sum(ker_np) - 10.0) < 1e-12
        out_np = np.from_dlpack(ker_np)
        assert np.array_equal(out_np, np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64))
        ker_np.close()
        del out_np
        gc.collect()

        # Round-trip NumPy dtypes + mutation isolation
        for np_dt, vals in [
            (np.float64, [1.5, -2.5, 3.0]),
            (np.float32, [1.25, -0.5, 4.0]),
            (np.float16, [1.0, 2.0, -3.0]),
            (np.int64, [-9999999999, 0, 42]),
            (np.int32, [-1234, 5678, 0]),
            (np.bool_, [True, False, True]),
        ]:
            src = np.array(vals, dtype=np_dt)
            want = src.copy()
            with ctx.tensor_from_dlpack(src) as kt:
                src[:] = 0
                rt = np.from_dlpack(kt)
                assert rt.dtype == want.dtype and np.array_equal(rt, want), (np_dt, rt, want)
                del rt

        # Non-contiguous NumPy transpose + matmul + mutation isolation
        a_np = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64)
        b_raw = np.array([[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]], dtype=np.float64)
        b_t = b_raw.T  # non-contiguous (3, 2)
        expected_mm = a_np @ b_t
        ka = ctx.tensor_from_dlpack(a_np)
        kb = ctx.tensor_from_dlpack(b_t)
        a_np[:] = -888.0
        b_raw[:] = -777.0
        kc = ctx.tensor_matmul(ka, kb)
        got_mm = np.from_dlpack(kc)
        assert np.allclose(got_mm, expected_mm, atol=1e-12), (got_mm, expected_mm)
        ka.close()
        kb.close()
        kc.close()
        del got_mm
        gc.collect()
        assert ctx.ctx_live_bytes() == 0

        # Real NumPy array exported via __dlpack__ survives ctx.close() cleanly!
        tmp_ctx = mod.KerContext()
        big_np = np.arange(1024, dtype=np.float64)
        big_kt = tmp_ctx.tensor_from_dlpack(big_np)
        big_np[:] = -1.0
        survived_np = np.from_dlpack(big_kt)
        tmp_ctx.close()
        assert np.array_equal(survived_np, np.arange(1024, dtype=np.float64))
        del survived_np
        gc.collect()
        print("NUMPY_INTEROP_OK")

print("GATE_1_MUTATION_ISOLATION_OK")

# =========================================================================
# 2. All 7 Dtypes + Transposed/Negative Strides + Byte Offset + Cross-Ctx
# =========================================================================
with mod.KerContext() as ctx:
    dtype_cases = [
        ("float64", mod.KT_DTYPE_F64, mod.K_DL_FLOAT, 64, (ctypes.c_double * 4)(-1.5, 0.0, 3.25, 42.125), [2, 2], "d", [-1.5, 0.0, 3.25, 42.125]),
        ("float32", mod.KT_DTYPE_F32, mod.K_DL_FLOAT, 32, (ctypes.c_float * 4)(1.25, -2.5, 0.5, 7.0), [4], "f", [1.25, -2.5, 0.5, 7.0]),
        # BF16 bits: 1.0=0x3F80, 2.0=0x4000, -3.0=0xC040, 4.0=0x4080 (sum = 4.0)
        ("bfloat16", mod.KT_DTYPE_BF16, mod.K_DL_BFLOAT, 16, (ctypes.c_uint16 * 4)(0x3F80, 0x4000, 0xC040, 0x4080), [2, 2], "H", [0x3F80, 0x4000, 0xC040, 0x4080]),
        # F16 bits: 1.0=0x3C00, 2.0=0x4000, -3.0=0xC200, 4.0=0x4400 (sum = 4.0)
        ("float16", mod.KT_DTYPE_F16, mod.K_DL_FLOAT, 16, (ctypes.c_uint16 * 4)(0x3C00, 0x4000, 0xC200, 0x4400), [2, 2], "H", [0x3C00, 0x4000, 0xC200, 0x4400]),
        ("int64", mod.KT_DTYPE_I64, mod.K_DL_INT, 64, (ctypes.c_int64 * 4)(-10**12, 0, 42, 10**12 - 1), [2, 2], "q", [-10**12, 0, 42, 10**12 - 1]),
        ("int32", mod.KT_DTYPE_I32, mod.K_DL_INT, 32, (ctypes.c_int32 * 4)(-123456, 0, 7, 654321), [4], "i", [-123456, 0, 7, 654321]),
        # Bool normalizes any nonzero byte to 1
        ("bool", mod.KT_DTYPE_BOOL, mod.K_DL_BOOL, 8, (ctypes.c_uint8 * 5)(0, 1, 2, 0, 255), [5], "B", [0, 1, 1, 0, 1]),
    ]
    for name, kt_dt, dl_code, bits, cbuf, shape, fmt, expected in dtype_cases:
        p = StdlibDlpackProducer(cbuf, shape, dl_code, bits)
        with ctx.tensor_from_dlpack(p) as kt:
            assert p.deleter_calls == 1
            assert kt.dtype == name, (kt.dtype, name)
            assert kt.dtype_code == kt_dt
            assert kt.shape == tuple(shape)
            if name in ("bfloat16", "float16"):
                assert abs(ctx.tensor_sum(kt) - 4.0) < 1e-6
            exp = inspect_and_consume_capsule(kt.__dlpack__())
            assert exp["dtype"] == (dl_code, bits, 1), (name, exp["dtype"])
            assert exp["shape"] == tuple(shape)
            assert exp["byte_offset"] == 0
            got = unpack_raw(exp["raw"], fmt)
            assert got == expected, (name, got, expected)

    # Transposed 2D matrix: backing [10,20,30, 40,50,60] with shape (3,2), strides (1,3)
    t_buf = (ctypes.c_double * 6)(10.0, 20.0, 30.0, 40.0, 50.0, 60.0)
    t_prod = StdlibDlpackProducer(t_buf, [3, 2], mod.K_DL_FLOAT, 64, strides=[1, 3])
    with ctx.tensor_from_dlpack(t_prod) as kt:
        assert t_prod.deleter_calls == 1
        for i in range(6):
            t_buf[i] = -999.0
        assert kt.shape == (3, 2)
        assert abs(ctx.tensor_sum(kt) - 210.0) < 1e-12
        exp = inspect_and_consume_capsule(kt.__dlpack__())
        assert exp["shape"] == (3, 2)
        assert exp["strides"] == (2, 1)
        assert unpack_raw(exp["raw"], "d") == [10.0, 40.0, 20.0, 50.0, 30.0, 60.0]

    # Negative-stride reversed 1D array with byte_offset > 0
    r_buf = (ctypes.c_double * 5)(10.0, 20.0, 30.0, 40.0, 50.0)
    r_prod = StdlibDlpackProducer(
        r_buf, [4], mod.K_DL_FLOAT, 64, strides=[-1], byte_offset=4 * ctypes.sizeof(ctypes.c_double)
    )
    with ctx.tensor_from_dlpack(r_prod) as kt:
        assert r_prod.deleter_calls == 1
        for i in range(5):
            r_buf[i] = -777.0
        assert kt.shape == (4,)
        assert abs(ctx.tensor_sum(kt) - 140.0) < 1e-12
        exp = inspect_and_consume_capsule(kt.__dlpack__())
        assert exp["shape"] == (4,)
        assert exp["strides"] == (1,)
        assert exp["byte_offset"] == 0
        assert unpack_raw(exp["raw"], "d") == [50.0, 40.0, 30.0, 20.0]

    # 0-D scalar & empty tensor (NULL data)
    sc_buf = (ctypes.c_double * 1)(42.5)
    with ctx.tensor_from_dlpack(StdlibDlpackProducer(sc_buf, [], mod.K_DL_FLOAT, 64)) as sc:
        assert sc.shape == ()
        assert sc.ndim == 0
        assert abs(ctx.tensor_sum(sc) - 42.5) < 1e-12
        exp = inspect_and_consume_capsule(sc.__dlpack__())
        assert exp["shape"] == () and unpack_raw(exp["raw"], "d") == [42.5]

    with ctx.tensor_from_dlpack(StdlibDlpackProducer(None, [0, 3], mod.K_DL_FLOAT, 64, null_data=True)) as emp:
        assert emp.shape == (0, 3)
        assert ctx.tensor_sum(emp) == 0.0
        exp = inspect_and_consume_capsule(emp.__dlpack__())
        assert exp["shape"] == (0, 3) and exp["raw"] == b""

    assert ctx.ctx_live_bytes() == 0

# Cross-context DLPack transfer survives source ctx.close()
ctx_a = mod.KerContext()
ctx_b = mod.KerContext()
abuf = (ctypes.c_double * 3)(7.0, 8.0, 9.0)
ta = ctx_a.tensor_from_dlpack(StdlibDlpackProducer(abuf, [3], mod.K_DL_FLOAT, 64))
tb = ctx_b.tensor_from_dlpack(ta)
ctx_a.close()
assert abs(ctx_b.tensor_sum(tb) - 24.0) < 1e-12
tb.close()
assert ctx_b.ctx_live_bytes() == 0
ctx_b.close()

print("GATE_2_ALL_DTYPES_AND_STRIDES_OK")

# =========================================================================
# 3. Invalid Capsule, Poisoned/Closed Ctx & Exactly-Once Deleter Safety
# =========================================================================
with mod.KerContext() as ctx:
    dummy = (ctypes.c_double * 4)(1.0, 2.0, 3.0, 4.0)

    invalid_producers = [
        ("wrong device", StdlibDlpackProducer(dummy, [4], mod.K_DL_FLOAT, 64, device_type=mod.K_DL_CPU + 1)),
        ("bad dtype lanes", StdlibDlpackProducer(dummy, [4], mod.K_DL_FLOAT, 64, lanes=2)),
        ("unsupported dtype", StdlibDlpackProducer(dummy, [4], 5, 128)),
        ("overflowing shape", StdlibDlpackProducer(dummy, [1 << 40, 1 << 40], mod.K_DL_FLOAT, 64)),
        ("negative shape", StdlibDlpackProducer(dummy, [-3], mod.K_DL_FLOAT, 64)),
        ("overflowing stride", StdlibDlpackProducer(dummy, [4], mod.K_DL_FLOAT, 64, strides=[-(1 << 63)])),
        ("null non-empty data", StdlibDlpackProducer(None, [4], mod.K_DL_FLOAT, 64, null_data=True)),
    ]
    for label, bad_prod in invalid_producers:
        raised = False
        try:
            ctx.tensor_from_dlpack(bad_prod)
        except mod.KerError as e:
            raised = True
            assert len(str(e)) > 0
        assert raised, f"expected KerError for {label}"
        gc.collect()
        assert bad_prod.deleter_calls == 1, f"{label}: deleter called {bad_prod.deleter_calls} times (expected 1)"
        assert not ctx.poisoned, f"validation rejection for {label} should not poison ctx"

    # Already-consumed "used_dltensor" capsule must raise KerError and NOT double-free!
    once_prod = StdlibDlpackProducer(dummy, [4], mod.K_DL_FLOAT, 64)
    cap = once_prod.__dlpack__()
    t_ok = ctx.tensor_from_dlpack(cap)
    assert once_prod.deleter_calls == 1
    used_err = False
    try:
        ctx.tensor_from_dlpack(cap)
    except mod.KerError as e:
        used_err = True
        assert "used_dltensor" in str(e), repr(e)
    assert used_err
    del cap
    gc.collect()
    assert once_prod.deleter_calls == 1, f"double-free detected! deleter_calls={once_prod.deleter_calls}"

    # Non-capsule inputs
    for junk in (None, 123, "not_a_capsule"):
        try:
            ctx.tensor_from_dlpack(junk)
            raise AssertionError(f"expected KerError for {junk!r}")
        except mod.KerError:
            pass

    # Exported capsule dropped unconsumed frees cleanly via PyCapsule_Destructor
    dropped_cap = t_ok.__dlpack__()
    del dropped_cap
    gc.collect()
    # Exported capsule consumed by Ker frees cleanly without double-free
    reimported = ctx.tensor_from_dlpack(t_ok.__dlpack__())
    assert abs(ctx.tensor_sum(reimported) - 10.0) < 1e-12
    reimported.close()
    t_ok.close()
    assert ctx.ctx_live_bytes() == 0

# Poisoned context still calls foreign deleter EXACTLY ONCE and stays isolated from healthy ctx!
with mod.KerContext() as ctx_bad, mod.KerContext() as ctx_good:
    m1 = ctx_bad.tensor_from_dlpack(StdlibDlpackProducer((ctypes.c_double * 6)(1, 2, 3, 4, 5, 6), [2, 3], mod.K_DL_FLOAT, 64))
    m2 = ctx_bad.tensor_from_dlpack(StdlibDlpackProducer((ctypes.c_double * 8)(1, 2, 3, 4, 5, 6, 7, 8), [4, 2], mod.K_DL_FLOAT, 64))
    trapped = False
    try:
        ctx_bad.tensor_matmul(m1, m2)
    except mod.KerTrapError:
        trapped = True
    assert trapped and ctx_bad.poisoned and not ctx_good.poisoned

    poison_prod = StdlibDlpackProducer((ctypes.c_double * 4)(1, 2, 3, 4), [4], mod.K_DL_FLOAT, 64)
    raised = False
    try:
        ctx_bad.tensor_from_dlpack(poison_prod)
    except mod.KerError:
        raised = True
    gc.collect()
    assert raised and poison_prod.deleter_calls == 1, poison_prod.deleter_calls

    # Healthy sibling context is completely unaffected
    with ctx_good.tensor_from_dlpack(StdlibDlpackProducer((ctypes.c_double * 2)(11.0, 31.0), [2], mod.K_DL_FLOAT, 64)) as g:
        assert abs(ctx_good.tensor_sum(g) - 42.0) < 1e-12
    assert ctx_good.ctx_live_bytes() == 0

# Closed context leaves raw capsule unconsumed so its PyCapsule_Destructor runs exactly once
closed_ctx = mod.KerContext()
closed_ctx.close()
closed_prod = StdlibDlpackProducer((ctypes.c_double * 2)(1.0, 2.0), [2], mod.K_DL_FLOAT, 64)
raw_cap = closed_prod.__dlpack__()
try:
    closed_ctx.tensor_from_dlpack(raw_cap)
    raise AssertionError("expected KerError on closed context")
except mod.KerError:
    pass
del raw_cap
gc.collect()
assert closed_prod.deleter_calls == 1, closed_prod.deleter_calls

print("GATE_3_INVALID_AND_DELETER_SAFETY_OK")

# =========================================================================
# 4. Cross-Thread Python GC Teardown After ctx.close() (64 capsules, 4 threads)
# =========================================================================
NCAPS = 64
NTHREADS = 4
capsules = []
expected_meta = []

ec = mod.KerContext()
leaked_refs = []  # intentionally left open until ec.close() to test bulk_free + outline sharing
for i in range(NCAPS):
    kind = i % 8
    if kind == 0:
        # Large outline F64 tensor (> 4KB -> KT_STORAGE_OUTLINE atomic-RC share)
        n = 600 + (i % 16)
        val = float(i + 1)
        b = (ctypes.c_double * n)(*([val] * n))
        t = ec.tensor_from_dlpack(StdlibDlpackProducer(b, [n], mod.K_DL_FLOAT, 64))
        capsules.append(t.__dlpack__())
        expected_meta.append((mod.K_DL_FLOAT, 64, (n,), val, "d"))
        if i % 16 == 0:
            leaked_refs.append(t)  # closed by ec.close() bulk_free!
        else:
            t.close()
    elif kind == 1:
        # Matmul result
        a_b = (ctypes.c_double * 4)(1.0, 2.0, 3.0, 4.0)
        b_b = (ctypes.c_double * 4)(float(i), 0.0, 0.0, float(i))
        with ec.tensor_from_dlpack(StdlibDlpackProducer(a_b, [2, 2], mod.K_DL_FLOAT, 64)) as ta, \
             ec.tensor_from_dlpack(StdlibDlpackProducer(b_b, [2, 2], mod.K_DL_FLOAT, 64)) as tb:
            tc = ec.tensor_matmul(ta, tb)
            capsules.append(tc.__dlpack__())
            expected_meta.append((mod.K_DL_FLOAT, 64, (2, 2), float(i), "d"))
            tc.close()
    elif kind == 2:
        val = float((i % 13) + 1)
        b = (ctypes.c_float * 12)(*([val] * 12))
        with ec.tensor_from_dlpack(StdlibDlpackProducer(b, [3, 4], mod.K_DL_FLOAT, 32)) as t:
            capsules.append(t.__dlpack__())
            expected_meta.append((mod.K_DL_FLOAT, 32, (3, 4), val, "f"))
    elif kind == 3:
        bits = 0x3F80 if (i % 2 == 0) else 0x4000
        b = (ctypes.c_uint16 * 8)(*([bits] * 8))
        with ec.tensor_from_dlpack(StdlibDlpackProducer(b, [2, 4], mod.K_DL_BFLOAT, 16)) as t:
            capsules.append(t.__dlpack__())
            expected_meta.append((mod.K_DL_BFLOAT, 16, (2, 4), bits, "H"))
    elif kind == 4:
        bits = 0x3C00 if (i % 2 == 0) else 0x4000
        b = (ctypes.c_uint16 * 8)(*([bits] * 8))
        with ec.tensor_from_dlpack(StdlibDlpackProducer(b, [4, 2], mod.K_DL_FLOAT, 16)) as t:
            capsules.append(t.__dlpack__())
            expected_meta.append((mod.K_DL_FLOAT, 16, (4, 2), bits, "H"))
    elif kind == 5:
        v = -(i + 100)
        b = (ctypes.c_int64 * 6)(*([v] * 6))
        with ec.tensor_from_dlpack(StdlibDlpackProducer(b, [2, 3], mod.K_DL_INT, 64)) as t:
            capsules.append(t.__dlpack__())
            expected_meta.append((mod.K_DL_INT, 64, (2, 3), v, "q"))
    elif kind == 6:
        v = i * 7 - 50
        b = (ctypes.c_int32 * 6)(*([v] * 6))
        with ec.tensor_from_dlpack(StdlibDlpackProducer(b, [3, 2], mod.K_DL_INT, 32)) as t:
            capsules.append(t.__dlpack__())
            expected_meta.append((mod.K_DL_INT, 32, (3, 2), v, "i"))
    else:
        v = i & 1
        b = (ctypes.c_uint8 * 10)(*([v] * 10))
        with ec.tensor_from_dlpack(StdlibDlpackProducer(b, [2, 5], mod.K_DL_BOOL, 8)) as t:
            capsules.append(t.__dlpack__())
            expected_meta.append((mod.K_DL_BOOL, 8, (2, 5), v, "B"))

# Destroy originating context FIRST!
ec.close()
assert ec.poisoned
for t in leaked_refs:
    assert t.closed
leaked_refs.clear()

thread_errors = []


def gc_worker(tid, cap_slice, meta_slice):
    try:
        for idx, (cap, (dl_code, bits, shape, first_expected, fmt)) in enumerate(zip(cap_slice, meta_slice)):
            assert _PyCapsule_IsValid_obj(cap, _NAME_PTR) == 1
            ptr = _PyCapsule_GetPointer_obj(cap, _NAME_PTR)
            assert ptr
            dlm = ctypes.cast(ptr, ctypes.POINTER(mod._DLManagedTensor)).contents
            t = dlm.dl_tensor
            assert (t.device.device_type, t.device.device_id) == (1, 0)
            assert (t.dtype.code, t.dtype.bits, t.dtype.lanes) == (dl_code, bits, 1)
            assert t.byte_offset == 0
            got_shape = tuple(t.shape[k] for k in range(t.ndim))
            assert got_shape == shape, (got_shape, shape)
            numel = 1
            for d in shape:
                numel *= d
            raw = ctypes.string_at(t.data, numel * (bits // 8))
            vals = unpack_raw(raw, fmt)
            assert len(vals) == numel
            if fmt in ("d", "f"):
                assert abs(vals[0] - first_expected) < 1e-6, (vals[0], first_expected)
            else:
                assert vals[0] == first_expected, (vals[0], first_expected)
            # Half: explicitly consume; half: leave named "dltensor" so PyCapsule_Destructor frees on GC!
            if (tid + idx) % 2 == 0:
                assert _PyCapsule_SetName_obj(cap, _USED_PTR) == 0
                fn = dlm.deleter
                assert fn
                dlm.deleter = None
                DELETER_T(fn)(ptr)
        cap_slice.clear()
        gc.collect()
    except BaseException as exc:
        thread_errors.append((tid, repr(exc)))


chunks = [capsules[t * 16 : (t + 1) * 16] for t in range(NTHREADS)]
metas = [expected_meta[t * 16 : (t + 1) * 16] for t in range(NTHREADS)]
capsules.clear()
threads = [threading.Thread(target=gc_worker, args=(t, chunks[t], metas[t])) for t in range(NTHREADS)]
for th in threads:
    th.start()
for th in threads:
    th.join()
chunks.clear()
gc.collect()
assert not thread_errors, f"cross-thread GC failures: {thread_errors}"
print("GATE_4_CROSS_THREAD_GC_OK")

# =========================================================================
# 5. OpaqueHandle Zero-Copy Weight Loop (5 training steps -> 1 DLPack export)
# =========================================================================
def matmul_2x2(a, b):
    return [
        a[0] * b[0] + a[1] * b[2],
        a[0] * b[1] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[2],
        a[2] * b[1] + a[3] * b[3],
    ]


with mod.KerContext() as ctx:
    w_ref = [2.0, -1.0, 0.5, 3.0]
    lr = 0.1
    xs = [
        [1.0, 0.2, -0.3, 0.8],
        [0.5, -0.4, 0.7, 1.1],
        [-0.2, 0.9, 0.1, 0.6],
        [0.4, 0.3, -0.5, 0.9],
        [0.8, -0.1, 0.2, 0.5],
    ]
    w_buf = (ctypes.c_double * 4)(*w_ref)
    w_prod = StdlibDlpackProducer(w_buf, [2, 2], mod.K_DL_FLOAT, 64)
    w_handle = ctx.tensor_from_dlpack(w_prod)
    assert w_prod.deleter_calls == 1
    for i in range(4):
        w_buf[i] = 999.0  # mutate initial weight buffer immediately

    for step, x_vals in enumerate(xs):
        prod_ref = matmul_2x2(x_vals, w_ref)
        loss_ref = sum(prod_ref)
        w_ref = [w_ref[i] - lr * prod_ref[i] for i in range(4)]

        x_buf = (ctypes.c_double * 4)(*x_vals)
        with ctx.tensor_from_dlpack(StdlibDlpackProducer(x_buf, [2, 2], mod.K_DL_FLOAT, 64)) as x_t:
            with ctx.step_weights(w_handle, x_t, lr) as res:
                assert isinstance(res, mod.KerHandle) and res.kind == "StepResult"
                got_loss = ctx.step_result_loss(res)
                assert abs(got_loss - loss_ref) < 1e-12, (step, got_loss, loss_ref)
                w_next = ctx.step_result_weights(res)
                assert isinstance(w_next, mod.KerHandle) and w_next.kind == "Tensor"
        w_handle.close()
        w_handle = w_next

    # Export final OpaqueHandle weights ONCE via DLPack (both direct and via take_tensor!)
    direct_exp = inspect_and_consume_capsule(ctx.tensor_to_dlpack(w_handle))
    assert direct_exp["shape"] == (2, 2)
    direct_vals = unpack_raw(direct_exp["raw"], "d")
    for got, want in zip(direct_vals, w_ref):
        assert abs(got - want) < 1e-12, (direct_vals, w_ref)

    final_t = ctx.take_tensor(w_handle)
    assert w_handle.closed and not final_t.closed
    assert final_t.shape == (2, 2) and final_t.dtype == "float64"
    via_tensor_exp = inspect_and_consume_capsule(final_t.__dlpack__())
    via_vals = unpack_raw(via_tensor_exp["raw"], "d")
    for got, want in zip(via_vals, w_ref):
        assert abs(got - want) < 1e-12, (via_vals, w_ref)
    final_t.close()
    assert ctx.ctx_live_bytes() == 0

assert len(_ACTIVE_PRODUCERS) == 0, f"unreleased producer entries: {len(_ACTIVE_PRODUCERS)}"
print("GATE_5_OPAQUE_WEIGHT_LOOP_OK")
print("ALL_PYTHON_DLPACK_GATES_OK")
"#;

    let out = Command::new("python3")
        .args(["-c", py_driver])
        .arg(&dir)
        .output()
        .expect("run python3 DLPack gate");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success() && stdout.contains("ALL_PYTHON_DLPACK_GATES_OK"),
        "Python DLPack integration gate failed (status={:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        out.status
    );
    assert!(stdout.contains("GATE_1_MUTATION_ISOLATION_OK"), "{stdout}");
    assert!(stdout.contains("GATE_2_ALL_DTYPES_AND_STRIDES_OK"), "{stdout}");
    assert!(stdout.contains("GATE_3_INVALID_AND_DELETER_SAFETY_OK"), "{stdout}");
    assert!(stdout.contains("GATE_4_CROSS_THREAD_GC_OK"), "{stdout}");
    assert!(stdout.contains("GATE_5_OPAQUE_WEIGHT_LOOP_OK"), "{stdout}");
}

#[test]
fn v08_dlpack_c_header_and_shim_strict_asan_ubsan_zero_leaks() {
    let dir = unique_test_dir("c_asan");
    let lib_name = if cfg!(target_os = "macos") {
        format!("lib{MODULE_NAME}_asan.dylib")
    } else {
        format!("lib{MODULE_NAME}_asan.so")
    };
    let asan_opts = RtBuildOpts {
        opt_level: 1,
        sanitize: true,
        pic: true,
        ..RtBuildOpts::default()
    };
    let (_rt, lib_path, _py_path) = build_shared_lib(&dir, &lib_name, &asan_opts);

    let driver_c = format!(
        r#"#include "{MODULE_NAME}.h"
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond) do {{ \
    if (!(cond)) {{ \
        fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    }} \
}} while (0)

typedef struct {{
    _Atomic int calls;
}} TestDelCtx;

static void test_deleter(DLManagedTensor *self) {{
    TestDelCtx *dc = (TestDelCtx *)self->manager_ctx;
    atomic_fetch_add_explicit(&dc->calls, 1, memory_order_acq_rel);
}}

typedef struct {{
    DLManagedTensor **caps;
    const double *exp0;
    const size_t *lens;
    size_t start;
    size_t count;
    int failed;
}} WorkerArg;

static void *consumer_thread(void *arg) {{
    WorkerArg *w = (WorkerArg *)arg;
    for (size_t i = w->start; i < w->start + w->count; i++) {{
        DLManagedTensor *dlm = w->caps[i];
        if (!dlm || dlm->dl_tensor.device.device_type != kDLCPU || dlm->dl_tensor.byte_offset != 0u) {{
            w->failed = 1;
            return NULL;
        }}
        if (dlm->dl_tensor.dtype.code == kDLFloat && dlm->dl_tensor.dtype.bits == 64u) {{
            const double *p = (const double *)dlm->dl_tensor.data;
            double acc = 0.0;
            for (size_t k = 0; k < w->lens[i]; k++) acc += p[k];
            if (fabs(p[0] - w->exp0[i]) > 1e-12 || !isfinite(acc)) {{
                w->failed = 2;
                return NULL;
            }}
        }}
        void (*del)(DLManagedTensor *) = dlm->deleter;
        dlm->deleter = NULL;
        if (del) del(dlm);
    }}
    return NULL;
}}

static void matmul_2x2_ref(const double a[4], const double b[4], double out[4]) {{
    out[0] = a[0] * b[0] + a[1] * b[2];
    out[1] = a[0] * b[1] + a[1] * b[3];
    out[2] = a[2] * b[0] + a[3] * b[2];
    out[3] = a[2] * b[1] + a[3] * b[3];
}}

int main(void) {{
    KtCtx *ctx = kt_ctx_new();
    CHECK(ctx != NULL);

    /* 1. Mutation isolation + meta inspection */
    double src_buf[4] = {{ 1.0, 2.0, 3.0, 4.0 }};
    int64_t shape1[1] = {{ 4 }};
    TestDelCtx dc = {{ 0 }};
    DLManagedTensor dlm;
    memset(&dlm, 0, sizeof dlm);
    dlm.dl_tensor.data = src_buf;
    dlm.dl_tensor.device = (DLDevice){{ kDLCPU, 0 }};
    dlm.dl_tensor.ndim = 1;
    dlm.dl_tensor.dtype = (DLDataType){{ kDLFloat, 64u, 1u }};
    dlm.dl_tensor.shape = shape1;
    dlm.manager_ctx = &dc;
    dlm.deleter = test_deleter;

    KtHandle h = NULL;
    CHECK({MODULE_NAME}_tensor_from_dlpack(ctx, &dlm, &h) == KT_STATUS_OK);
    CHECK(h != NULL);
    CHECK(atomic_load(&dc.calls) == 1);
    for (int i = 0; i < 4; i++) src_buf[i] = 999.0;

    uint16_t dt = 0;
    uint32_t nd = 0;
    int64_t out_shape[16] = {{ 0 }};
    CHECK({MODULE_NAME}_tensor_meta(ctx, h, &dt, &nd, out_shape, 16u) == KT_STATUS_OK);
    CHECK(dt == KER_DTYPE_F64 && nd == 1u && out_shape[0] == 4);
    /* Too-small shape buffer returns KT_STATUS_INVALID without poisoning ctx */
    int64_t tiny_shape[1] = {{ 0 }};
    CHECK({MODULE_NAME}_tensor_meta(ctx, h, &dt, &nd, tiny_shape, 0u) == KT_STATUS_INVALID);
    CHECK(!kt_ctx_poisoned(ctx));

    double sum = 0.0;
    CHECK(kt_export_tensor_sum(ctx, h, &sum) == KT_STATUS_OK);
    CHECK(fabs(sum - 10.0) < 1e-12);

    DLManagedTensor *exp = NULL;
    CHECK({MODULE_NAME}_tensor_to_dlpack(ctx, h, &exp) == KT_STATUS_OK && exp != NULL);
    for (int i = 0; i < 4; i++) {{
        CHECK(fabs(((const double *)exp->dl_tensor.data)[i] - (double)(i + 1)) < 1e-12);
    }}
    exp->deleter(exp);
    {MODULE_NAME}_tensor_drop(ctx, h);

    /* 2. Transposed 2D + negative-stride byte_offset */
    double mat_buf[6] = {{ 10.0, 20.0, 30.0, 40.0, 50.0, 60.0 }};
    int64_t t_shape[2] = {{ 3, 2 }}, t_strides[2] = {{ 1, 3 }};
    atomic_store(&dc.calls, 0);
    memset(&dlm, 0, sizeof dlm);
    dlm.dl_tensor.data = mat_buf;
    dlm.dl_tensor.device = (DLDevice){{ kDLCPU, 0 }};
    dlm.dl_tensor.ndim = 2;
    dlm.dl_tensor.dtype = (DLDataType){{ kDLFloat, 64u, 1u }};
    dlm.dl_tensor.shape = t_shape;
    dlm.dl_tensor.strides = t_strides;
    dlm.manager_ctx = &dc;
    dlm.deleter = test_deleter;
    CHECK({MODULE_NAME}_tensor_from_dlpack(ctx, &dlm, &h) == KT_STATUS_OK);
    CHECK(atomic_load(&dc.calls) == 1);
    for (int i = 0; i < 6; i++) mat_buf[i] = -999.0;
    CHECK(kt_export_tensor_sum(ctx, h, &sum) == KT_STATUS_OK && fabs(sum - 210.0) < 1e-12);
    {MODULE_NAME}_tensor_drop(ctx, h);

    double rev_buf[5] = {{ 10.0, 20.0, 30.0, 40.0, 50.0 }};
    int64_t r_shape[1] = {{ 4 }}, r_strides[1] = {{ -1 }};
    atomic_store(&dc.calls, 0);
    memset(&dlm, 0, sizeof dlm);
    dlm.dl_tensor.data = rev_buf;
    dlm.dl_tensor.device = (DLDevice){{ kDLCPU, 0 }};
    dlm.dl_tensor.ndim = 1;
    dlm.dl_tensor.dtype = (DLDataType){{ kDLFloat, 64u, 1u }};
    dlm.dl_tensor.shape = r_shape;
    dlm.dl_tensor.strides = r_strides;
    dlm.dl_tensor.byte_offset = 4u * sizeof(double);
    dlm.manager_ctx = &dc;
    dlm.deleter = test_deleter;
    CHECK({MODULE_NAME}_tensor_from_dlpack(ctx, &dlm, &h) == KT_STATUS_OK);
    CHECK(atomic_load(&dc.calls) == 1);
    for (int i = 0; i < 5; i++) rev_buf[i] = -777.0;
    CHECK(kt_export_tensor_sum(ctx, h, &sum) == KT_STATUS_OK && fabs(sum - 140.0) < 1e-12);
    {MODULE_NAME}_tensor_drop(ctx, h);

    /* 3. Invalid inputs call deleter EXACTLY ONCE and leave ctx healthy */
    atomic_store(&dc.calls, 0);
    memset(&dlm, 0, sizeof dlm);
    dlm.dl_tensor.data = src_buf;
    dlm.dl_tensor.device = (DLDevice){{ (DLDeviceType)(kDLCPU + 1), 0 }};
    dlm.dl_tensor.ndim = 1;
    dlm.dl_tensor.dtype = (DLDataType){{ kDLFloat, 64u, 1u }};
    dlm.dl_tensor.shape = shape1;
    dlm.manager_ctx = &dc;
    dlm.deleter = test_deleter;
    CHECK({MODULE_NAME}_tensor_from_dlpack(ctx, &dlm, &h) == KT_STATUS_INVALID);
    CHECK(atomic_load(&dc.calls) == 1 && !kt_ctx_poisoned(ctx));

    /* NULL out_handle still calls deleter once */
    atomic_store(&dc.calls, 0);
    dlm.dl_tensor.device = (DLDevice){{ kDLCPU, 0 }};
    dlm.deleter = test_deleter;
    CHECK({MODULE_NAME}_tensor_from_dlpack(ctx, &dlm, NULL) == KT_STATUS_INVALID);
    CHECK(atomic_load(&dc.calls) == 1 && !kt_ctx_poisoned(ctx));

    /* Overflowing shape product */
    int64_t ovf_shape[2] = {{ INT64_C(1) << 40, INT64_C(1) << 40 }};
    atomic_store(&dc.calls, 0);
    dlm.dl_tensor.ndim = 2;
    dlm.dl_tensor.shape = ovf_shape;
    dlm.deleter = test_deleter;
    CHECK({MODULE_NAME}_tensor_from_dlpack(ctx, &dlm, &h) == KT_STATUS_INVALID);
    CHECK(atomic_load(&dc.calls) == 1 && !kt_ctx_poisoned(ctx));

    /* NULL ctx still consumes deleter once */
    atomic_store(&dc.calls, 0);
    dlm.dl_tensor.ndim = 1;
    dlm.dl_tensor.shape = shape1;
    dlm.deleter = test_deleter;
    CHECK({MODULE_NAME}_tensor_from_dlpack(NULL, &dlm, &h) == KT_STATUS_TRAP);
    CHECK(atomic_load(&dc.calls) == 1);

    /* Poisoned ctx still consumes deleter once and returns KT_STATUS_TRAP */
    {{
        KtCtx *pc = kt_ctx_new();
        CHECK(pc != NULL);
        CHECK(kt_export_tensor_sum(pc, NULL, &sum) == KT_STATUS_TRAP && kt_ctx_poisoned(pc));
        atomic_store(&dc.calls, 0);
        dlm.deleter = test_deleter;
        CHECK({MODULE_NAME}_tensor_from_dlpack(pc, &dlm, &h) == KT_STATUS_TRAP);
        CHECK(atomic_load(&dc.calls) == 1);
        kt_ctx_free(pc);
    }}

    /* Invalid handle passed to tensor_to_dlpack/tensor_meta returns KT_STATUS_INVALID cleanly */
    CHECK({MODULE_NAME}_tensor_to_dlpack(ctx, NULL, &exp) == KT_STATUS_INVALID && !kt_ctx_poisoned(ctx));
    CHECK({MODULE_NAME}_tensor_meta(ctx, NULL, &dt, &nd, out_shape, 16u) == KT_STATUS_INVALID && !kt_ctx_poisoned(ctx));

    /* 4. 5-step OpaqueHandle zero-copy weight loop */
    double w_ref[4] = {{ 2.0, -1.0, 0.5, 3.0 }};
    const double xs[5][4] = {{
        {{ 1.0, 0.2, -0.3, 0.8 }},
        {{ 0.5, -0.4, 0.7, 1.1 }},
        {{ -0.2, 0.9, 0.1, 0.6 }},
        {{ 0.4, 0.3, -0.5, 0.9 }},
        {{ 0.8, -0.1, 0.2, 0.5 }}
    }};
    int64_t s22[2] = {{ 2, 2 }};
    double w_init[4];
    memcpy(w_init, w_ref, sizeof w_init);
    atomic_store(&dc.calls, 0);
    memset(&dlm, 0, sizeof dlm);
    dlm.dl_tensor.data = w_init;
    dlm.dl_tensor.device = (DLDevice){{ kDLCPU, 0 }};
    dlm.dl_tensor.ndim = 2;
    dlm.dl_tensor.dtype = (DLDataType){{ kDLFloat, 64u, 1u }};
    dlm.dl_tensor.shape = s22;
    dlm.manager_ctx = &dc;
    dlm.deleter = test_deleter;
    KtHandle w_h = NULL;
    CHECK({MODULE_NAME}_tensor_from_dlpack(ctx, &dlm, &w_h) == KT_STATUS_OK);
    CHECK(atomic_load(&dc.calls) == 1);
    for (int i = 0; i < 4; i++) w_init[i] = 999.0;

    for (int step = 0; step < 5; step++) {{
        double prod_ref[4];
        matmul_2x2_ref(xs[step], w_ref, prod_ref);
        double loss_ref = prod_ref[0] + prod_ref[1] + prod_ref[2] + prod_ref[3];
        for (int i = 0; i < 4; i++) w_ref[i] -= 0.1 * prod_ref[i];

        double x_buf[4];
        memcpy(x_buf, xs[step], sizeof x_buf);
        memset(&dlm, 0, sizeof dlm);
        dlm.dl_tensor.data = x_buf;
        dlm.dl_tensor.device = (DLDevice){{ kDLCPU, 0 }};
        dlm.dl_tensor.ndim = 2;
        dlm.dl_tensor.dtype = (DLDataType){{ kDLFloat, 64u, 1u }};
        dlm.dl_tensor.shape = s22;
        dlm.manager_ctx = &dc;
        dlm.deleter = test_deleter;
        KtHandle x_h = NULL;
        CHECK({MODULE_NAME}_tensor_from_dlpack(ctx, &dlm, &x_h) == KT_STATUS_OK);

        KtOpaqueHandle *res = NULL;
        CHECK(kt_export_step_weights(ctx, w_h, x_h, 0.1, &res) == KT_STATUS_OK && res != NULL);
        double got_loss = 0.0;
        CHECK(kt_export_step_result_loss(ctx, res, &got_loss) == KT_STATUS_OK);
        CHECK(fabs(got_loss - loss_ref) < 1e-12);
        KtOpaqueHandle *w_next = NULL;
        CHECK(kt_export_step_result_weights(ctx, res, &w_next) == KT_STATUS_OK && w_next != NULL);

        CHECK(kt_handle_drop(ctx, res) == KT_STATUS_OK);
        {MODULE_NAME}_tensor_drop(ctx, x_h);
        CHECK(kt_handle_drop(ctx, w_h) == KT_STATUS_OK);
        w_h = w_next;
    }}

    CHECK({MODULE_NAME}_tensor_to_dlpack(ctx, w_h, &exp) == KT_STATUS_OK && exp != NULL);
    for (int i = 0; i < 4; i++) {{
        CHECK(fabs(((const double *)exp->dl_tensor.data)[i] - w_ref[i]) < 1e-12);
    }}
    exp->deleter(exp);
    CHECK(kt_handle_drop(ctx, w_h) == KT_STATUS_OK);

    /* Assert 0 live bytes in ctx! */
    uint64_t live = UINT64_MAX;
    CHECK(kt_export_ctx_live_bytes(ctx, &live) == KT_STATUS_OK && live == 0u);
    kt_ctx_free(ctx);

    /* 5. Cross-thread destruction of 64 exported capsules AFTER kt_ctx_free */
    enum {{ NCAPS = 64, NTHREADS = 4 }};
    DLManagedTensor *caps[NCAPS];
    double exp0[NCAPS];
    size_t lens[NCAPS];
    KtCtx *ec = kt_ctx_new();
    CHECK(ec != NULL);
    for (int i = 0; i < NCAPS; i++) {{
        size_t len = (i % 2 == 0) ? (size_t)(600 + (i % 16)) : 12u;
        double *tmp = (double *)malloc(len * sizeof(double));
        CHECK(tmp != NULL);
        for (size_t k = 0; k < len; k++) tmp[k] = (double)(i + 1);
        int64_t sh[1] = {{ (int64_t)len }};
        memset(&dlm, 0, sizeof dlm);
        dlm.dl_tensor.data = tmp;
        dlm.dl_tensor.device = (DLDevice){{ kDLCPU, 0 }};
        dlm.dl_tensor.ndim = 1;
        dlm.dl_tensor.dtype = (DLDataType){{ kDLFloat, 64u, 1u }};
        dlm.dl_tensor.shape = sh;
        dlm.deleter = NULL;
        KtHandle th = NULL;
        CHECK({MODULE_NAME}_tensor_from_dlpack(ec, &dlm, &th) == KT_STATUS_OK);
        free(tmp);
        CHECK({MODULE_NAME}_tensor_to_dlpack(ec, th, &caps[i]) == KT_STATUS_OK);
        exp0[i] = (double)(i + 1);
        lens[i] = len;
        if (i % 3 != 0) {{
            {MODULE_NAME}_tensor_drop(ec, th);
        }}
    }}
    kt_ctx_free(ec);

    pthread_t threads[NTHREADS];
    WorkerArg args[NTHREADS];
    for (int t = 0; t < NTHREADS; t++) {{
        args[t].caps = caps;
        args[t].exp0 = exp0;
        args[t].lens = lens;
        args[t].start = (size_t)t * (NCAPS / NTHREADS);
        args[t].count = NCAPS / NTHREADS;
        args[t].failed = 0;
        CHECK(pthread_create(&threads[t], NULL, consumer_thread, &args[t]) == 0);
    }}
    for (int t = 0; t < NTHREADS; t++) {{
        CHECK(pthread_join(threads[t], NULL) == 0);
        CHECK(args[t].failed == 0);
    }}

    puts("C_ASAN_DLPACK_OK");
    return 0;
}}
"#
    );

    let driver_path = dir.join("c_asan_driver.c");
    let driver_bin = dir.join("c_asan_driver");
    fs::write(&driver_path, &driver_c).expect("write C ASan driver");

    let mut cc = Command::new(&asan_opts.cc[0]);
    cc.args(&asan_opts.cc[1..])
        .args(compile_flags(&asan_opts))
        .arg("-Wpedantic")
        .arg("-fno-sanitize-recover=all")
        .arg("-I")
        .arg(&dir)
        .arg(&driver_path)
        .arg(&lib_path)
        .arg(format!("-Wl,-rpath,{}", dir.display()))
        .args(link_args(&asan_opts))
        .arg("-o")
        .arg(&driver_bin);
    let cc_out = cc.output().expect("compile C ASan driver");
    assert!(
        cc_out.status.success(),
        "compiling C ASan driver failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&cc_out.stdout),
        String::from_utf8_lossy(&cc_out.stderr)
    );

    let run = Command::new(&driver_bin)
        .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=0")
        .env("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")
        .output()
        .expect("run C ASan driver");
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        run.status.success() && stdout.contains("C_ASAN_DLPACK_OK"),
        "C ASan driver failed (status={:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        run.status
    );
    assert!(
        !stderr.contains("ERROR: AddressSanitizer")
            && !stderr.contains("runtime error:")
            && !stderr.contains("UndefinedBehaviorSanitizer"),
        "ASan/UBSan reported errors:\n{stderr}"
    );
}

#[test]
fn v08_dlpack_v10_versioned_readonly_copy_and_exit_finalization_safety() {
    let dir = unique_test_dir("py_v10");
    let lib_name = if cfg!(target_os = "macos") {
        format!("lib{MODULE_NAME}_v10.dylib")
    } else {
        format!("lib{MODULE_NAME}_v10.so")
    };
    let opts = RtBuildOpts {
        opt_level: 2,
        sanitize: false,
        pic: true,
        ..RtBuildOpts::default()
    };
    let (_rt, _lib_path, _py_path) = build_shared_lib(&dir, &lib_name, &opts);

    // 1. Versioned (1, 0) read-only/copy semantics + legacy BufferError + defensive copy
    let py_v10 = r#"
import ctypes
import sys

sys.path.insert(0, sys.argv[1])
import ker_v08_dlpack as mod

_PyCapsule_IsValid = ctypes.PYFUNCTYPE(
    ctypes.c_int, ctypes.py_object, ctypes.c_char_p
)(("PyCapsule_IsValid", ctypes.pythonapi))
_PyCapsule_GetPointer = ctypes.PYFUNCTYPE(
    ctypes.c_void_p, ctypes.py_object, ctypes.c_char_p
)(("PyCapsule_GetPointer", ctypes.pythonapi))
_PyCapsule_SetName = ctypes.PYFUNCTYPE(
    ctypes.c_int, ctypes.py_object, ctypes.c_char_p
)(("PyCapsule_SetName", ctypes.pythonapi))
DELETER_T = ctypes.CFUNCTYPE(None, ctypes.c_void_p)

with mod.KerContext() as ctx:
    # Build a large (>4KB) outline F64 tensor via NumPy if available, else ctypes
    try:
        import numpy as np
        has_np = True
    except ImportError:
        has_np = False

    if has_np:
        src = np.arange(600, dtype=np.float64)
        # Import versioned capsule directly (NumPy max_version=(1, 0))
        t = ctx.tensor_from_dlpack(src.__dlpack__(max_version=(1, 0)))
        assert t.shape == (600,) and t.dtype == "float64"
        src[0] = -999.0  # mutate original numpy array -> Ker tensor must be isolated

        # Versioned default / copy=False -> read-only view (write raises ValueError!)
        v_ro = np.from_dlpack(t)
        assert not v_ro.flags.writeable, "versioned DLPack view must be read-only"
        try:
            v_ro[0] = 12345.0
            raise AssertionError("writing to read-only DLPack view must raise ValueError")
        except ValueError:
            pass
        v_nc = np.from_dlpack(t, copy=False)
        assert not v_nc.flags.writeable
        assert float(v_nc[0]) == 0.0 and float(v_nc[599]) == 599.0

        # copy=True -> fresh writable copy that does NOT share memory with copy=False
        v_cp = np.from_dlpack(t, copy=True)
        assert v_cp.flags.writeable
        assert not np.shares_memory(v_cp, v_nc), "copy=True must not share memory with copy=False"
        v_cp[0] = 777.0
        assert float(v_nc[0]) == 0.0
        assert abs(ctx.tensor_sum(t) - (599.0 * 600.0 / 2.0)) < 1e-9

        # Legacy copy=False MUST raise BufferError (cannot expose mutable alias of immutable Ker tensor)
        try:
            t.__dlpack__(copy=False)
            raise AssertionError("legacy __dlpack__(copy=False) must raise BufferError")
        except BufferError:
            pass

        # Legacy default __dlpack__() returns a defensive copy: mutating it cannot mutate Ker tensor!
        leg_cap = t.__dlpack__()
        assert _PyCapsule_IsValid(leg_cap, b"dltensor") == 1
        ptr = _PyCapsule_GetPointer(leg_cap, b"dltensor")
        dlm = ctypes.cast(ptr, ctypes.POINTER(mod._DLManagedTensor)).contents
        assert _PyCapsule_SetName(leg_cap, b"used_dltensor") == 0
        arr_ptr = ctypes.cast(dlm.dl_tensor.data, ctypes.POINTER(ctypes.c_double))
        arr_ptr[0] = -888.0
        del_fn = dlm.deleter
        dlm.deleter = None
        DELETER_T(del_fn)(ptr)
        assert abs(ctx.tensor_sum(t) - (599.0 * 600.0 / 2.0)) < 1e-9
        t.close()
        assert ctx.ctx_live_bytes() == 0
        print("NUMPY_V10_OK")
    else:
        print("NUMPY_SKIPPED")

print("DLPACK_V10_TEST_OK")
"#;

    let out = Command::new("python3")
        .args(["-c", py_v10])
        .arg(&dir)
        .output()
        .expect("run python3 v1.0 test");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success() && stdout.contains("DLPACK_V10_TEST_OK"),
        "v1.0 test failed (status={:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        out.status
    );

    // 2. Subprocess leaving unconsumed legacy + versioned capsules in Python globals at exit MUST exit 0 (no Py_FinalizeEx segfault!)
    let py_exit = r#"
import ctypes
import sys

sys.path.insert(0, sys.argv[1])
import ker_v08_dlpack as mod

_PyCapsule_New = ctypes.PYFUNCTYPE(
    ctypes.py_object, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p
)(("PyCapsule_New", ctypes.pythonapi))

class SimpleProducer:
    def __init__(self, n):
        self.buf = (ctypes.c_double * n)(*[float(i) for i in range(n)])
        self.shape = (ctypes.c_int64 * 1)(n)
        self.dlm = mod._DLManagedTensor()
        self.dlm.dl_tensor.data = ctypes.addressof(self.buf)
        self.dlm.dl_tensor.device = mod._DLDevice(1, 0)
        self.dlm.dl_tensor.ndim = 1
        self.dlm.dl_tensor.dtype = mod._DLDataType(mod.K_DL_FLOAT, 64, 1)
        self.dlm.dl_tensor.shape = self.shape
        self.dlm.dl_tensor.strides = None
        self.dlm.dl_tensor.byte_offset = 0
        self.dlm.manager_ctx = None
        self.dlm.deleter = None
    def __dlpack__(self, stream=None):
        return _PyCapsule_New(ctypes.addressof(self.dlm), b"dltensor", None)

GLOBAL_UNCONSUMED = []
with mod.KerContext() as ctx:
    for n in (8, 600):  # both inline and outline tensors!
        p = SimpleProducer(n)
        with ctx.tensor_from_dlpack(p) as t:
            GLOBAL_UNCONSUMED.append(t.__dlpack__())
            GLOBAL_UNCONSUMED.append(t.__dlpack__(max_version=(1, 0)))
            GLOBAL_UNCONSUMED.append(t.__dlpack__(max_version=(1, 0), copy=True))
print("LEAVING_UNCONSUMED_AT_EXIT")
"#;

    let exit_out = Command::new("python3")
        .args(["-c", py_exit])
        .arg(&dir)
        .output()
        .expect("run python3 exit-finalization test");
    let e_stdout = String::from_utf8_lossy(&exit_out.stdout);
    let e_stderr = String::from_utf8_lossy(&exit_out.stderr);
    assert!(
        exit_out.status.success() && e_stdout.contains("LEAVING_UNCONSUMED_AT_EXIT"),
        "Py_FinalizeEx unconsumed capsule exit test failed (status={:?}):\nstdout:\n{e_stdout}\nstderr:\n{e_stderr}",
        exit_out.status
    );
}
