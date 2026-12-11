#ifndef KER_RT_TENSOR_H
#define KER_RT_TENSOR_H
/* Ker v0.8 Pure Value CPU Tensor Runtime (Wave 8-1A).
 *
 * Implements:
 *   - Multi-dtype pure value CPU tensors: F64, F32, BF16, F16, I64, I32, Bool
 *   - 6-guard Perceus FBIP in-place elementwise storage reuse
 *   - Zero-copy views (transpose, permute, slice, window, broadcast, reshape)
 *   - Strict deterministic reductions (-0.0 left-to-right, no FMA contraction)
 *   - Law Zero equality and total order (-0.0 == 0.0, NaN == NaN sorted last)
 *   - Fast contractions (Accelerate / OpenBLAS / cache-blocked portable C11)
 *     and ML ops (matmul, bmm, dot, contract, conv2d + grads, gather,
 *     scatter_add, concatenate, select, unbroadcast, softmax, layernorm)
 *   - Safe DLPack v1.0 C11 bridge (copy-by-default import with strict bounds
 *     and overflow validation + exactly-once deleter; thread-safe decoupled
 *     export that safely outlives KtCtx)
 *
 * Ownership conventions:
 *   - Functions taking `KtTensor *` (non-const) CONSUME one reference to each
 *     such argument and return an owned `KtTensor *` (reusing storage in place
 *     when all 6 Perceus guards hold, otherwise allocating a fresh copy and
 *     dropping the consumed inputs).
 *   - Functions taking `const KtTensor *` BORROW their inputs and do not drop
 *     them. Returned `KtTensor *` / `KtStorage *` values are owned (rc == 1).
 */
#include "runtime_v2.h"
#ifdef KER_RT_EMBEDDER_ONLY
#error "rt_tensor.h needs the runtime's private ABI (do not define KER_RT_EMBEDDER_ONLY)"
#endif

#define KT_TENSOR_MAX_NDIM 16u

/* ---- Numerical Contraction Backends ------------------------------------- */
typedef enum {
    KT_BACKEND_REFERENCE = 0,
    KT_BACKEND_ACCELERATE = 1,
    KT_BACKEND_OPENBLAS = 2
} KtNumBackend;

KtNumBackend kt_tensor_default_backend(void);
KtNumBackend kt_tensor_get_backend(void);
void kt_tensor_set_backend(KtNumBackend backend);

/* ---- Elementwise Operation Tags ----------------------------------------- */
typedef enum {
    KT_UOP_NEG = 0,
    KT_UOP_ABS = 1,
    KT_UOP_EXP = 2,
    KT_UOP_LOG = 3,
    KT_UOP_SQRT = 4,
    KT_UOP_TANH = 5,
    KT_UOP_SIN = 6,
    KT_UOP_COS = 7,
    KT_UOP_RELU = 8
} KtTensorUnaryOp;

typedef enum {
    KT_BOP_ADD = 0,
    KT_BOP_SUB = 1,
    KT_BOP_MUL = 2,
    KT_BOP_DIV = 3,
    KT_BOP_POW = 4
} KtTensorBinaryOp;

/* ---- Dtype & IEEE-754 Half/BFloat16 Conversion Helpers ------------------ */
int kt_tensor_dtype_valid(uint16_t dtype);
int kt_tensor_dtype_is_float(uint16_t dtype);
/* IEEE-754 round-to-nearest-even float32 <-> bfloat16 conversion. */
uint16_t kt_f32_to_bf16(float f);
float kt_bf16_to_f32(uint16_t b);
/* IEEE-754 binary16 round-to-nearest-even float32 <-> float16 conversion
 * with full subnormal, signed-zero, Inf and quiet-NaN handling. */
uint16_t kt_f32_to_f16(float f);
float kt_f16_to_f32(uint16_t h);

/* ---- Metadata & Element Accessors (borrowed) ---------------------------- */
uint32_t kt_tensor_ndim(const KtTensor *t);
uint16_t kt_tensor_dtype(const KtTensor *t);
const int64_t *kt_tensor_dims(const KtTensor *t);
const int64_t *kt_tensor_strides(const KtTensor *t);
uint64_t kt_tensor_numel(const KtTensor *t);
int kt_tensor_is_injective(const KtTensor *t);
int kt_tensor_is_canonical(const KtTensor *t);
double kt_tensor_get_f64(KtCtx *c, const KtTensor *t, const int64_t *coords);
int64_t kt_tensor_get_i64(KtCtx *c, const KtTensor *t, const int64_t *coords);
int kt_tensor_get_bool(KtCtx *c, const KtTensor *t, const int64_t *coords);

/* ---- 6-Guard Perceus FBIP In-Place Reuse -------------------------------- */
/* Returns 1 iff guards 1..5 hold:
 *   1. !c->storage_reuse_off (--no-reuse not active)
 *   2. t && kt_unique(&t->h) (unique KtTensor descriptor)
 *   3. kt_storage_donatable(t->storage) (unique, unborrowed, non-exported/leased)
 *   4. (t->flags & KT_TENSOR_INJECTIVE) != 0 (no stride-0 / overlapping layout)
 *   5. (t->flags & KT_TENSOR_CANONICAL) != 0 (contiguous, offset 0, exact bytes)
 * Guard 6 (pointwise i->i read-only-at-written-index) is enforced by callers
 * invoking the elementwise in-place paths below only for pointwise ops. */
int kt_tensor_can_reuse_inplace(const KtCtx *c, const KtTensor *t);

/* Consumes t; reuses storage in place (0 heap allocs) when all 6 guards hold. */
KtTensor *kt_tensor_ewise_unary_inplace_or_copy(KtCtx *c, KtTensor *t, KtTensorUnaryOp op);
/* Consumes a and b (supporting NumPy right-aligned broadcasting); reuses a or b
 * in place (0 heap allocs) when its shape matches the broadcast output shape
 * and all 6 guards hold. */
KtTensor *kt_tensor_ewise_binary_inplace_or_copy(KtCtx *c, KtTensor *a, KtTensor *b, KtTensorBinaryOp op);

/* ---- Constructors, Cast, Array Interop & Zero-Copy Views ---------------- */
KtTensor *kt_tensor_zeros(KtCtx *c, uint16_t dtype, uint32_t ndim, const int64_t *dims);
KtTensor *kt_tensor_full_f64(KtCtx *c, uint16_t dtype, uint32_t ndim, const int64_t *dims, double val);
KtTensor *kt_tensor_full_i64(KtCtx *c, uint16_t dtype, uint32_t ndim, const int64_t *dims, int64_t val);
KtTensor *kt_tensor_full_bool(KtCtx *c, uint32_t ndim, const int64_t *dims, int val);
/* Copies nbytes == numel * kt_dtype_size(dtype) into 64B-aligned KtStorage. */
KtTensor *kt_tensor_from_data(KtCtx *c, uint16_t dtype, uint32_t ndim, const int64_t *dims,
                              const void *data, size_t nbytes);
/* Raw little-endian wire layout, including exact floating-point bits. */
KtTensor *kt_tensor_from_bytes(KtCtx *c, uint16_t dtype, const KtStorage *bytes, const KtStorage *dims);
KtStorage *kt_tensor_to_bytes(KtCtx *c, const KtTensor *t);
/* Zero-copy 1D Tensor wrapping an existing KtStorage (retains arr). */
KtTensor *kt_tensor_from_array_storage(KtCtx *c, KtStorage *arr);
/* Contiguous 1D KtStorage view (zero-copy retain if canonical, else copy). */
KtStorage *kt_tensor_to_array_storage(KtCtx *c, const KtTensor *t);
/* Casts all elements to dst_dtype, returning a fresh canonical tensor. */
KtTensor *kt_tensor_cast(KtCtx *c, const KtTensor *t, uint16_t dst_dtype);

/* Zero-copy views (borrow t, retain t->storage). */
KtTensor *kt_tensor_view_transpose(KtCtx *c, const KtTensor *t, uint32_t axis0, uint32_t axis1);
KtTensor *kt_tensor_view_permute(KtCtx *c, const KtTensor *t, const uint32_t *perm);
/* Bounds-checked slice along every axis [starts[i]:ends[i]:steps[i]]; steps==NULL means all 1s. */
KtTensor *kt_tensor_view_slice(KtCtx *c, const KtTensor *t,
                               const int64_t *starts, const int64_t *ends, const int64_t *steps);
/* Zero-copy sliding window view along axis: dim L -> [num_windows, win_len]. */
KtTensor *kt_tensor_window(KtCtx *c, const KtTensor *t, uint32_t axis, int64_t win_len, int64_t step);
/* Zero-copy NumPy-style broadcast view (sets stride 0 on expanded axes). */
KtTensor *kt_tensor_view_broadcast(KtCtx *c, const KtTensor *t, uint32_t out_ndim, const int64_t *out_dims);
/* Zero-copy if canonical, else materializes contiguous copy. Allows at most one -1 dim. */
KtTensor *kt_tensor_reshape(KtCtx *c, const KtTensor *t, uint32_t new_ndim, const int64_t *new_dims);
/* Retains t if already canonical, else allocates a fresh canonical copy. */
KtTensor *kt_tensor_contiguous(KtCtx *c, const KtTensor *t);

/* ---- Strict Deterministic Reductions & Law Zero Comparisons ------------- */
/* Exact left-to-right row-major sum without FMA contraction:
 * empty tensor returns +0.0; non-empty initializes acc = -0.0 so sum([-0.0]) == -0.0. */
double kt_tensor_sum_strict_f64(KtCtx *c, const KtTensor *t);
float kt_tensor_sum_strict_f32(KtCtx *c, const KtTensor *t);
KtTensor *kt_tensor_sum_axis_strict(KtCtx *c, const KtTensor *t, uint32_t axis, int keepdims);
/* Empty-safe extrema: return 0 when numel == 0 (leaving out untouched), 1 when non-empty. */
int kt_tensor_max_opt(KtCtx *c, const KtTensor *t, double *out_val);
int kt_tensor_argmax_opt(KtCtx *c, const KtTensor *t, int64_t *out_idx);
int kt_tensor_min_opt(KtCtx *c, const KtTensor *t, double *out_val);
int kt_tensor_argmin_opt(KtCtx *c, const KtTensor *t, int64_t *out_idx);
/* Law Zero equality & total order (-0.0 == 0.0, NaN == NaN sorted last). */
int kt_tensor_eq(const KtTensor *a, const KtTensor *b);
int kt_tensor_cmp(const KtTensor *a, const KtTensor *b);

/* ---- Elementwise Ops (FBIP: consume owned arguments) -------------------- */
KtTensor *kt_tensor_add(KtCtx *c, KtTensor *a, KtTensor *b);
KtTensor *kt_tensor_sub(KtCtx *c, KtTensor *a, KtTensor *b);
KtTensor *kt_tensor_mul(KtCtx *c, KtTensor *a, KtTensor *b);
KtTensor *kt_tensor_div(KtCtx *c, KtTensor *a, KtTensor *b);
KtTensor *kt_tensor_pow(KtCtx *c, KtTensor *a, KtTensor *b);
KtTensor *kt_tensor_neg(KtCtx *c, KtTensor *t);
KtTensor *kt_tensor_abs(KtCtx *c, KtTensor *t);
KtTensor *kt_tensor_exp(KtCtx *c, KtTensor *t);
KtTensor *kt_tensor_log(KtCtx *c, KtTensor *t);
KtTensor *kt_tensor_sqrt(KtCtx *c, KtTensor *t);
KtTensor *kt_tensor_tanh(KtCtx *c, KtTensor *t);
KtTensor *kt_tensor_sin(KtCtx *c, KtTensor *t);
KtTensor *kt_tensor_cos(KtCtx *c, KtTensor *t);
KtTensor *kt_tensor_relu(KtCtx *c, KtTensor *t);
KtTensor *kt_tensor_scale(KtCtx *c, KtTensor *t, double s);
KtTensor *kt_tensor_add_scalar(KtCtx *c, KtTensor *t, double s);

/* ---- Fast Contractions & ML Ops (borrowed inputs) ----------------------- */
KtTensor *kt_tensor_matmul(KtCtx *c, const KtTensor *a, const KtTensor *b);
KtTensor *kt_tensor_bmm(KtCtx *c, const KtTensor *a, const KtTensor *b);
KtTensor *kt_tensor_dot(KtCtx *c, const KtTensor *a, const KtTensor *b);
KtTensor *kt_tensor_contract(KtCtx *c, const KtTensor *a, const KtTensor *b,
                             uint32_t naxes, const uint32_t *axes_a, const uint32_t *axes_b);
/* NCHW conv2d: input [N, C_in, H, W], weight [C_out, C_in, KH, KW], optional bias [C_out]. */
KtTensor *kt_tensor_conv2d(KtCtx *c, const KtTensor *input, const KtTensor *weight,
                           const KtTensor *bias,
                           int64_t stride_h, int64_t stride_w, int64_t pad_h, int64_t pad_w);
KtTensor *kt_tensor_conv2d_grad_input(KtCtx *c, const KtTensor *grad_out, const KtTensor *weight,
                                      const int64_t in_shape[4],
                                      int64_t stride_h, int64_t stride_w, int64_t pad_h, int64_t pad_w);
KtTensor *kt_tensor_conv2d_grad_weight(KtCtx *c, const KtTensor *input, const KtTensor *grad_out,
                                       const int64_t weight_shape[4],
                                       int64_t stride_h, int64_t stride_w, int64_t pad_h, int64_t pad_w);
/* Bounds-checked gather along axis (traps KT_ERR_BOUNDS on negative or >= dim index). */
KtTensor *kt_tensor_gather(KtCtx *c, const KtTensor *src, uint32_t axis, const KtTensor *indices);
/* Deterministic index-order scatter_add (exact adjoint of gather). */
KtTensor *kt_tensor_scatter_add(KtCtx *c, const KtTensor *base, uint32_t axis,
                                const KtTensor *indices, const KtTensor *updates);
KtTensor *kt_tensor_concatenate(KtCtx *c, const KtTensor *const *tensors, size_t count, uint32_t axis);
/* Broadcasted conditional select (cond: Bool); double-mask-safe (never evaluates 0 * inf). */
KtTensor *kt_tensor_select(KtCtx *c, const KtTensor *cond, const KtTensor *a, const KtTensor *b);
/* Sum-reduce grad back to target_dims (exact adjoint of broadcast). */
KtTensor *kt_tensor_unbroadcast(KtCtx *c, const KtTensor *grad, uint32_t target_ndim, const int64_t *target_dims);
/* Numerically stable max-shifted softmax along last axis (or explicit axis). */
KtTensor *kt_tensor_softmax(KtCtx *c, const KtTensor *t);
KtTensor *kt_tensor_softmax_axis(KtCtx *c, const KtTensor *t, uint32_t axis);
/* LayerNorm along last axis with eps and optional 1D [D] gamma/beta. */
KtTensor *kt_tensor_layernorm(KtCtx *c, const KtTensor *x,
                              const KtTensor *gamma, const KtTensor *beta, double eps);

/* ---- Safe DLPack v1.0 C11 Bridge (zero external headers) ---------------- */
typedef enum {
    kDLCPU = 1,
    kDLCUDA = 2,
    kDLCUDAHost = 3,
    kDLOpenCL = 4,
    kDLVulkan = 7,
    kDLMetal = 8,
    kDLVPI = 9,
    kDLROCM = 10,
    kDLROCMHost = 11,
    kDLExtDev = 12,
    kDLCUDAManaged = 13,
    kDLOneAPI = 14,
    kDLWebGPU = 15,
    kDLHexagon = 16
} DLDeviceType;

typedef struct {
    DLDeviceType device_type;
    int32_t device_id;
} DLDevice;

typedef enum {
    kDLInt = 0U,
    kDLUInt = 1U,
    kDLFloat = 2U,
    kDLOpaqueHandle = 3U,
    kDLBfloat = 4U,
    kDLComplex = 5U,
    kDLBool = 6U
} DLDataTypeCode;

typedef struct {
    uint8_t code;
    uint8_t bits;
    uint16_t lanes;
} DLDataType;

typedef struct {
    void *data;
    DLDevice device;
    int32_t ndim;
    DLDataType dtype;
    int64_t *shape;
    int64_t *strides;
    uint64_t byte_offset;
} DLTensor;

typedef struct DLManagedTensor {
    DLTensor dl_tensor;
    void *manager_ctx;
    void (*deleter)(struct DLManagedTensor *self);
} DLManagedTensor;

#define DLPACK_MAJOR_VERSION 1u
#define DLPACK_MINOR_VERSION 0u
#define DLPACK_FLAG_BITMASK_READ_ONLY (UINT64_C(1) << 0)
#define DLPACK_FLAG_BITMASK_IS_COPIED (UINT64_C(1) << 1)

typedef struct {
    uint32_t major;
    uint32_t minor;
} DLPackVersion;

typedef struct DLManagedTensorVersioned {
    DLPackVersion version;
    void *manager_ctx;
    void (*deleter)(struct DLManagedTensorVersioned *self);
    uint64_t flags;
    DLTensor dl_tensor;
} DLManagedTensorVersioned;

_Static_assert(sizeof(DLDevice) == 8 && sizeof(DLDataType) == 4 && sizeof(DLPackVersion) == 8, "DLPack v1.0 ABI");

/* Non-trapping copy-import from DLPack v1.0 (legacy DLManagedTensor):
 *   - ALWAYS copies into fresh Ker-owned storage (never aliases foreign buffers).
 *   - Validates CPU device, lanes==1, dtype, 0 <= ndim <= 16, non-negative shape,
 *     overflow-checked numel & strides (including negative/transposed/sliced strides
 *     and byte_offset).
 *   - Calls src->deleter(src) EXACTLY ONCE when consume_deleter != 0 (even on
 *     validation failure or OOM trap) and clears src->deleter beforehand.
 *   - Returns NULL and sets *out_err on invalid input. */
KtTensor *kt_tensor_try_from_dlpack_copy(KtCtx *c, DLManagedTensor *src,
                                         int consume_deleter, const char **out_err);
/* Non-trapping copy-import from DLPack v1.0 DLManagedTensorVersioned. */
KtTensor *kt_tensor_try_from_dlpack_versioned_copy(KtCtx *c, DLManagedTensorVersioned *src,
                                                   int consume_deleter, const char **out_err);
/* Trapping wrappers around kt_tensor_try_from_dlpack*_copy (trap KT_ERR_INVALID). */
KtTensor *kt_tensor_from_dlpack_copy(KtCtx *c, DLManagedTensor *src, int consume_deleter);
KtTensor *kt_tensor_from_dlpack_versioned_copy(KtCtx *c, DLManagedTensorVersioned *src, int consume_deleter);
/* Exports a contiguous read-only DLManagedTensor completely decoupled from
 * KtCtx's slab (independent malloc'd control block + atomic-RC buffer). Safe
 * to read and delete on any thread even after kt_ctx_free(c). */
DLManagedTensor *kt_tensor_to_dlpack(KtCtx *c, const KtTensor *t);
/* Exports a defensive fresh-copy legacy DLManagedTensor (never aliases outline
 * storage, so a legacy consumer mutating the buffer can never mutate Ker). */
DLManagedTensor *kt_tensor_to_dlpack_copy(KtCtx *c, const KtTensor *t);
/* Exports a DLPack v1.0 DLManagedTensorVersioned:
 *   - force_copy == 0: zero-copy outline when canonical+outline, flags = READ_ONLY.
 *   - force_copy != 0: fresh copied buffer, flags = IS_COPIED. */
DLManagedTensorVersioned *kt_tensor_to_dlpack_versioned(KtCtx *c, const KtTensor *t, int force_copy);

#endif /* KER_RT_TENSOR_H */
