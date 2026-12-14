#if defined(__clang__)
# pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
# pragma GCC optimize ("fp-contract=off")
#endif
#if defined(__APPLE__)
# ifndef _DARWIN_C_SOURCE
#  define _DARWIN_C_SOURCE 1
# endif
#elif defined(__linux__)
# ifndef _GNU_SOURCE
#  define _GNU_SOURCE 1
# endif
#else
# ifndef _POSIX_C_SOURCE
#  define _POSIX_C_SOURCE 200809L
# endif
#endif

#include "rt_tensor.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>

#if defined(__APPLE__) && defined(KT_USE_ACCELERATE)
# ifndef ACCELERATE_NEW_LAPACK
#  define ACCELERATE_NEW_LAPACK 1
# endif
# include <Accelerate/Accelerate.h>
#elif defined(KT_USE_OPENBLAS)
# include <cblas.h>
#endif

/* =========================================================================
 * 1. Backend Selection (TSan-safe atomic global)
 * ========================================================================= */

static _Atomic int g_tensor_backend =
#if defined(__APPLE__) && defined(KT_USE_ACCELERATE)
    (int)KT_BACKEND_ACCELERATE;
#elif defined(KT_USE_OPENBLAS)
    (int)KT_BACKEND_OPENBLAS;
#else
    (int)KT_BACKEND_REFERENCE;
#endif

KtNumBackend kt_tensor_default_backend(void) {
#if defined(__APPLE__) && defined(KT_USE_ACCELERATE)
    return KT_BACKEND_ACCELERATE;
#elif defined(KT_USE_OPENBLAS)
    return KT_BACKEND_OPENBLAS;
#else
    return KT_BACKEND_REFERENCE;
#endif
}

KtNumBackend kt_tensor_get_backend(void) {
    return (KtNumBackend)atomic_load_explicit(&g_tensor_backend, memory_order_relaxed);
}

void kt_tensor_set_backend(KtNumBackend backend) {
    int chosen = (int)KT_BACKEND_REFERENCE;
#if defined(__APPLE__) && defined(KT_USE_ACCELERATE)
    if (backend == KT_BACKEND_ACCELERATE) chosen = (int)KT_BACKEND_ACCELERATE;
#elif defined(KT_USE_OPENBLAS)
    if (backend == KT_BACKEND_OPENBLAS) chosen = (int)KT_BACKEND_OPENBLAS;
#else
    (void)backend;
#endif
    atomic_store_explicit(&g_tensor_backend, chosen, memory_order_relaxed);
}

/* =========================================================================
 * 2. Dtype & IEEE-754 BF16 / F16 Conversions
 * ========================================================================= */

int kt_tensor_dtype_valid(uint16_t dtype) {
    switch (dtype) {
    case KT_DTYPE_F64:
    case KT_DTYPE_F32:
    case KT_DTYPE_BF16:
    case KT_DTYPE_F16:
    case KT_DTYPE_I64:
    case KT_DTYPE_I32:
    case KT_DTYPE_BOOL:
        return 1;
    default:
        return 0;
    }
}

int kt_tensor_dtype_is_float(uint16_t dtype) {
    return dtype == KT_DTYPE_F64 || dtype == KT_DTYPE_F32 ||
           dtype == KT_DTYPE_BF16 || dtype == KT_DTYPE_F16;
}

static int dtype_is_numeric(uint16_t dtype) {
    return kt_tensor_dtype_is_float(dtype) || dtype == KT_DTYPE_I64 || dtype == KT_DTYPE_I32;
}

uint16_t kt_f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    if ((u & UINT32_C(0x7FFFFFFF)) > UINT32_C(0x7F800000)) {
        /* NaN: preserve sign, force quiet bit so sNaN never turns into Inf. */
        return (uint16_t)((u >> 16) | UINT32_C(0x0040));
    }
    uint32_t bias = UINT32_C(0x7FFF) + ((u >> 16) & UINT32_C(1));
    u += bias;
    return (uint16_t)(u >> 16);
}

float kt_bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

uint16_t kt_f32_to_f16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    uint16_t sign = (uint16_t)((u >> 16) & UINT32_C(0x8000));
    uint32_t exp = (u >> 23) & UINT32_C(0xFF);
    uint32_t mant = u & UINT32_C(0x007FFFFF);

    if (exp == 255u) {
        if (mant == 0u) return (uint16_t)(sign | UINT16_C(0x7C00));
        uint16_t payload = (uint16_t)(mant >> 13);
        return (uint16_t)(sign | UINT16_C(0x7E00) | payload);
    }

    int32_t new_exp = (int32_t)exp - 127 + 15;
    if (new_exp >= 31) {
        return (uint16_t)(sign | UINT16_C(0x7C00));
    }
    if (new_exp <= 0) {
        if (new_exp < -10) return sign;
        uint32_t full_mant = mant | UINT32_C(0x00800000);
        uint32_t shift = (uint32_t)(14 - new_exp); /* 14..24 */
        uint32_t q = full_mant >> shift;
        uint32_t rem = full_mant & ((UINT32_C(1) << shift) - UINT32_C(1));
        uint32_t half = UINT32_C(1) << (shift - 1u);
        if (rem > half || (rem == half && (q & UINT32_C(1)))) {
            q++;
        }
        return (uint16_t)(sign | (uint16_t)q);
    }

    uint32_t q = mant >> 13;
    uint32_t rem = mant & UINT32_C(0x1FFF);
    uint32_t half = UINT32_C(0x1000);
    if (rem > half || (rem == half && (q & UINT32_C(1)))) {
        q++;
        if (q == UINT32_C(0x0400)) {
            q = 0u;
            new_exp++;
            if (new_exp >= 31) return (uint16_t)(sign | UINT16_C(0x7C00));
        }
    }
    return (uint16_t)(sign | (uint16_t)((uint32_t)new_exp << 10) | (uint16_t)q);
}

float kt_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & UINT16_C(0x8000))) << 16;
    uint32_t exp = (uint32_t)((h >> 10) & UINT16_C(0x1F));
    uint32_t mant = (uint32_t)(h & UINT16_C(0x03FF));
    uint32_t out;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            uint32_t e = 127u - 14u;
            while ((mant & UINT32_C(0x0400)) == 0u) {
                mant <<= 1;
                e--;
            }
            mant &= UINT32_C(0x03FF);
            out = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        if (mant == 0u) {
            out = sign | UINT32_C(0x7F800000);
        } else {
            out = sign | UINT32_C(0x7FC00000) | (mant << 13);
        }
    } else {
        out = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &out, sizeof f);
    return f;
}

/* =========================================================================
 * 3. Internal Checked Arithmetic, Shape & Element Helpers
 * ========================================================================= */

static size_t checked_mul_sz(KtCtx *c, size_t a, size_t b) {
    if (b && a > SIZE_MAX / b) kt_trap(c, KT_ERR_OVERFLOW, 0, "tensor size overflow");
    return a * b;
}

static uint64_t checked_mul_u64(KtCtx *c, uint64_t a, uint64_t b) {
    if (b && a > UINT64_MAX / b) kt_trap(c, KT_ERR_OVERFLOW, 0, "tensor numel overflow");
    return a * b;
}

static uint64_t compute_numel_checked(KtCtx *c, uint32_t ndim, const int64_t *dims) {
    if (ndim > KT_TENSOR_MAX_NDIM) kt_trap(c, KT_ERR_INVALID, 0, "tensor ndim exceeds max");
    if (ndim > 0 && !dims) kt_trap(c, KT_ERR_INVALID, 0, "null dims");
    int has_zero = 0;
    for (uint32_t i = 0; i < ndim; i++) {
        if (dims[i] < 0) kt_trap(c, KT_ERR_INVALID, 0, "negative dimension");
        if (dims[i] == 0) has_zero = 1;
    }
    if (has_zero) return 0u;
    uint64_t n = 1u;
    uint64_t max_elems = (uint64_t)INT64_MAX / 16u;
    for (uint32_t i = 0; i < ndim; i++) {
        n = checked_mul_u64(c, n, (uint64_t)dims[i]);
        if (n > max_elems) kt_trap(c, KT_ERR_OVERFLOW, 0, "E_TENSOR_OVERFLOW: tensor numel exceeds address space");
    }
    return n;
}

static void compute_canonical_strides(KtCtx *c, uint32_t ndim, const int64_t *dims, int64_t *strides) {
    uint64_t st = 1u;
    for (uint32_t k = ndim; k > 0; k--) {
        uint32_t i = k - 1u;
        if (st > (uint64_t)INT64_MAX) kt_trap(c, KT_ERR_OVERFLOW, 0, "stride overflow");
        strides[i] = (int64_t)st;
        st = checked_mul_u64(c, st, (uint64_t)dims[i]);
    }
}

static void check_tensor(KtCtx *c, const KtTensor *t) {
    if (!t || !t->storage || !t->shape || !kt_tensor_dtype_valid(t->storage->dtype) ||
        t->ndim != t->shape->ndim || t->ndim > KT_TENSOR_MAX_NDIM) {
        kt_trap(c, KT_ERR_INVALID, 0, "invalid tensor");
    }
}

static KtTensor *tensor_alloc_canonical(KtCtx *c, uint16_t dtype, uint32_t ndim,
                                        const int64_t *dims, const void *src, size_t *out_numel) {
    if (!kt_tensor_dtype_valid(dtype)) kt_trap(c, KT_ERR_INVALID, 0, "invalid tensor dtype");
    uint64_t numel64 = compute_numel_checked(c, ndim, dims);
    if (numel64 > (uint64_t)SIZE_MAX) kt_trap(c, KT_ERR_OVERFLOW, 0, "tensor numel overflow");
    size_t numel = (size_t)numel64;
    size_t elem = kt_dtype_size(dtype);
    size_t bytes = checked_mul_sz(c, numel, elem);
    size_t hard_cap = (sizeof(size_t) >= 8) ? ((size_t)4ULL << 30) : (SIZE_MAX / 4u);
    if (bytes > hard_cap) kt_trap(c, KT_ERR_OVERFLOW, 0, "E_TENSOR_OVERFLOW: tensor allocation exceeds 4 GiB limit");
    int64_t strides[KT_TENSOR_MAX_NDIM];
    compute_canonical_strides(c, ndim, dims, strides);
    KtStorage *s = kt_storage_new_tensor(c, dtype, src, bytes);
    KtShape *sh = kt_shape_new(c, ndim, dims, strides);
    KtTensor *t = kt_tensor_new(c, s, sh, 0u);
    if (out_numel) *out_numel = numel;
    return t;
}

static const unsigned char *tensor_base_const(const KtTensor *t) {
    return (const unsigned char *)t->storage->data + (size_t)t->byte_offset;
}

static ptrdiff_t coord_byte_offset(uint32_t ndim, const int64_t *strides,
                                   const int64_t *coord, size_t elem) {
    ptrdiff_t off = 0;
    for (uint32_t i = 0; i < ndim; i++) {
        off += (ptrdiff_t)coord[i] * (ptrdiff_t)strides[i];
    }
    return off * (ptrdiff_t)elem;
}

static int coord_next(uint32_t ndim, const int64_t *dims, int64_t *coord) {
    for (uint32_t k = ndim; k > 0; k--) {
        uint32_t i = k - 1u;
        coord[i]++;
        if (coord[i] < dims[i]) return 1;
        coord[i] = 0;
    }
    return 0;
}

static double elem_read_f64(uint16_t dtype, const unsigned char *p) {
    switch (dtype) {
    case KT_DTYPE_F64: { double v; memcpy(&v, p, sizeof v); return v; }
    case KT_DTYPE_F32: { float v; memcpy(&v, p, sizeof v); return (double)v; }
    case KT_DTYPE_BF16: { uint16_t v; memcpy(&v, p, sizeof v); return (double)kt_bf16_to_f32(v); }
    case KT_DTYPE_F16: { uint16_t v; memcpy(&v, p, sizeof v); return (double)kt_f16_to_f32(v); }
    case KT_DTYPE_I64: { int64_t v; memcpy(&v, p, sizeof v); return (double)v; }
    case KT_DTYPE_I32: { int32_t v; memcpy(&v, p, sizeof v); return (double)v; }
    case KT_DTYPE_BOOL: return p[0] ? 1.0 : 0.0;
    default: return 0.0;
    }
}

static float elem_read_f32(uint16_t dtype, const unsigned char *p) {
    switch (dtype) {
    case KT_DTYPE_F64: { double v; memcpy(&v, p, sizeof v); return (float)v; }
    case KT_DTYPE_F32: { float v; memcpy(&v, p, sizeof v); return v; }
    case KT_DTYPE_BF16: { uint16_t v; memcpy(&v, p, sizeof v); return kt_bf16_to_f32(v); }
    case KT_DTYPE_F16: { uint16_t v; memcpy(&v, p, sizeof v); return kt_f16_to_f32(v); }
    case KT_DTYPE_I64: { int64_t v; memcpy(&v, p, sizeof v); return (float)v; }
    case KT_DTYPE_I32: { int32_t v; memcpy(&v, p, sizeof v); return (float)v; }
    case KT_DTYPE_BOOL: return p[0] ? 1.0f : 0.0f;
    default: return 0.0f;
    }
}

static int64_t elem_read_i64(uint16_t dtype, const unsigned char *p) {
    switch (dtype) {
    case KT_DTYPE_I64: { int64_t v; memcpy(&v, p, sizeof v); return v; }
    case KT_DTYPE_I32: { int32_t v; memcpy(&v, p, sizeof v); return (int64_t)v; }
    case KT_DTYPE_BOOL: return p[0] ? 1 : 0;
    default: return (int64_t)elem_read_f64(dtype, p);
    }
}

static float rt_f64_to_f32_round_odd(double x) {
    if (!isfinite(x)) return (float)x;
    float t = (float)x;
    if ((double)t == x) return t;
    uint32_t bits;
    memcpy(&bits, &t, sizeof bits);
    if (fabs((double)t) > fabs(x)) bits -= 1u;
    bits |= 1u;
    memcpy(&t, &bits, sizeof t);
    return t;
}

static void elem_write_f64(uint16_t dtype, unsigned char *p, double v) {
    switch (dtype) {
    case KT_DTYPE_F64: memcpy(p, &v, sizeof v); break;
    case KT_DTYPE_F32: { float f = (float)v; memcpy(p, &f, sizeof f); break; }
    case KT_DTYPE_BF16: { uint16_t b = kt_f32_to_bf16(rt_f64_to_f32_round_odd(v)); memcpy(p, &b, sizeof b); break; }
    case KT_DTYPE_F16: { uint16_t h = kt_f32_to_f16(rt_f64_to_f32_round_odd(v)); memcpy(p, &h, sizeof h); break; }
    case KT_DTYPE_I64: { int64_t i = (int64_t)v; memcpy(p, &i, sizeof i); break; }
    case KT_DTYPE_I32: { int32_t i = (int32_t)v; memcpy(p, &i, sizeof i); break; }
    case KT_DTYPE_BOOL: p[0] = (v != 0.0) ? 1u : 0u; break;
    default: break;
    }
}

static void elem_write_f32(uint16_t dtype, unsigned char *p, float v) {
    switch (dtype) {
    case KT_DTYPE_F64: { double d = (double)v; memcpy(p, &d, sizeof d); break; }
    case KT_DTYPE_F32: memcpy(p, &v, sizeof v); break;
    case KT_DTYPE_BF16: { uint16_t b = kt_f32_to_bf16(v); memcpy(p, &b, sizeof b); break; }
    case KT_DTYPE_F16: { uint16_t h = kt_f32_to_f16(v); memcpy(p, &h, sizeof h); break; }
    case KT_DTYPE_I64: { int64_t i = (int64_t)v; memcpy(p, &i, sizeof i); break; }
    case KT_DTYPE_I32: { int32_t i = (int32_t)v; memcpy(p, &i, sizeof i); break; }
    case KT_DTYPE_BOOL: p[0] = (v != 0.0f) ? 1u : 0u; break;
    default: break;
    }
}

static void elem_write_i64(KtCtx *c, uint16_t dtype, unsigned char *p, int64_t v) {
    switch (dtype) {
    case KT_DTYPE_I64: memcpy(p, &v, sizeof v); break;
    case KT_DTYPE_I32: { int32_t i = kt_i32_from_i64(c, v); memcpy(p, &i, sizeof i); break; }
    case KT_DTYPE_BOOL: p[0] = v ? 1u : 0u; break;
    default: elem_write_f64(dtype, p, (double)v); break;
    }
}

static int shapes_equal(uint32_t ndim_a, const int64_t *dims_a,
                        uint32_t ndim_b, const int64_t *dims_b) {
    if (ndim_a != ndim_b) return 0;
    for (uint32_t i = 0; i < ndim_a; i++) {
        if (dims_a[i] != dims_b[i]) return 0;
    }
    return 1;
}

static uint32_t broadcast_shapes2(KtCtx *c, uint32_t na, const int64_t *da,
                                  uint32_t nb, const int64_t *db,
                                  int64_t out_dims[KT_TENSOR_MAX_NDIM]) {
    uint32_t out_n = na > nb ? na : nb;
    for (uint32_t i = 0; i < out_n; i++) {
        int64_t a_d = (i < out_n - na) ? 1 : da[i - (out_n - na)];
        int64_t b_d = (i < out_n - nb) ? 1 : db[i - (out_n - nb)];
        if (a_d == b_d) out_dims[i] = a_d;
        else if (a_d == 1) out_dims[i] = b_d;
        else if (b_d == 1) out_dims[i] = a_d;
        else kt_trap(c, KT_ERR_INVALID, 0, "incompatible broadcast shapes");
    }
    return out_n;
}

/* Computes effective right-aligned strides for reading t at out_dims coordinates. */
static void broadcast_strides(const KtTensor *t, uint32_t out_ndim,
                              int64_t out_strides[KT_TENSOR_MAX_NDIM]) {
    uint32_t lead = out_ndim - t->ndim;
    const int64_t *td = kt_tensor_dims(t);
    const int64_t *ts = kt_tensor_strides(t);
    for (uint32_t i = 0; i < lead; i++) out_strides[i] = 0;
    for (uint32_t i = 0; i < t->ndim; i++) {
        out_strides[lead + i] = (td[i] == 1) ? 0 : ts[i];
    }
}

/* =========================================================================
 * 4. Metadata & Element Accessors
 * ========================================================================= */

uint32_t kt_tensor_ndim(const KtTensor *t) { return t ? t->ndim : 0u; }
uint16_t kt_tensor_dtype(const KtTensor *t) { return (t && t->storage) ? t->storage->dtype : 0u; }
const int64_t *kt_tensor_dims(const KtTensor *t) { return (t && t->shape) ? t->shape->dims_strides : NULL; }
const int64_t *kt_tensor_strides(const KtTensor *t) {
    return (t && t->shape) ? (t->shape->dims_strides + (size_t)t->ndim) : NULL;
}
int kt_tensor_is_injective(const KtTensor *t) { return t && ((t->flags & KT_TENSOR_INJECTIVE) != 0u); }
int kt_tensor_is_canonical(const KtTensor *t) { return t && ((t->flags & KT_TENSOR_CANONICAL) != 0u); }

uint64_t kt_tensor_numel(const KtTensor *t) {
    if (!t || !t->shape) return 0u;
    const int64_t *dims = kt_tensor_dims(t);
    uint64_t n = 1u;
    for (uint32_t i = 0; i < t->ndim; i++) {
        if (dims[i] <= 0) return 0u;
        n *= (uint64_t)dims[i];
    }
    return n;
}

static const unsigned char *tensor_elem_ptr_checked(KtCtx *c, const KtTensor *t, const int64_t *coords) {
    check_tensor(c, t);
    if (t->ndim > 0 && !coords) kt_trap(c, KT_ERR_INVALID, 0, "null coords");
    const int64_t *dims = kt_tensor_dims(t);
    const int64_t *strides = kt_tensor_strides(t);
    size_t elem = kt_dtype_size(t->storage->dtype);
    ptrdiff_t off = 0;
    for (uint32_t i = 0; i < t->ndim; i++) {
        if (coords[i] < 0 || coords[i] >= dims[i])
            kt_trap(c, KT_ERR_BOUNDS, 0, "bounds: tensor index");
        off += (ptrdiff_t)coords[i] * (ptrdiff_t)strides[i];
    }
    return tensor_base_const(t) + off * (ptrdiff_t)elem;
}

double kt_tensor_get_f64(KtCtx *c, const KtTensor *t, const int64_t *coords) {
    const unsigned char *p = tensor_elem_ptr_checked(c, t, coords);
    return elem_read_f64(t->storage->dtype, p);
}

int64_t kt_tensor_get_i64(KtCtx *c, const KtTensor *t, const int64_t *coords) {
    const unsigned char *p = tensor_elem_ptr_checked(c, t, coords);
    return elem_read_i64(t->storage->dtype, p);
}

int kt_tensor_get_bool(KtCtx *c, const KtTensor *t, const int64_t *coords) {
    const unsigned char *p = tensor_elem_ptr_checked(c, t, coords);
    if (t->storage->dtype == KT_DTYPE_BOOL) return p[0] != 0u;
    return elem_read_f64(t->storage->dtype, p) != 0.0;
}

/* =========================================================================
 * 5. 6-Guard Perceus FBIP In-Place Reuse
 * ========================================================================= */

int kt_tensor_can_reuse_inplace(const KtCtx *c, const KtTensor *t) {
    if (!c || c->storage_reuse_off) return 0;              /* Guard 1: --no-reuse */
    if (!t || !kt_unique(&t->h)) return 0;                 /* Guard 2: unique KtTensor header */
    if (!kt_storage_donatable(t->storage)) return 0;       /* Guard 3: unique/unborrowed/non-leased storage */
    if (!(t->flags & KT_TENSOR_INJECTIVE)) return 0;       /* Guard 4: injective layout */
    if (!(t->flags & KT_TENSOR_CANONICAL)) return 0;       /* Guard 5: canonical contiguous full buffer */
    return 1;                                              /* Guard 6: pointwise i->i enforced by caller */
}

static double apply_uop_f64(KtTensorUnaryOp op, double x) {
    switch (op) {
    case KT_UOP_NEG: return -x;
    case KT_UOP_ABS: return fabs(x);
    case KT_UOP_EXP: return exp(x);
    case KT_UOP_LOG: return log(x);
    case KT_UOP_SQRT: return sqrt(x);
    case KT_UOP_TANH: return tanh(x);
    case KT_UOP_SIN: return sin(x);
    case KT_UOP_COS: return cos(x);
    case KT_UOP_RELU: return isnan(x) ? x : (x > 0.0 ? x : 0.0);
    }
    return x;
}

static float apply_uop_f32(KtTensorUnaryOp op, float x) {
    switch (op) {
    case KT_UOP_NEG: return -x;
    case KT_UOP_ABS: return fabsf(x);
    case KT_UOP_EXP: return expf(x);
    case KT_UOP_LOG: return logf(x);
    case KT_UOP_SQRT: return sqrtf(x);
    case KT_UOP_TANH: return tanhf(x);
    case KT_UOP_SIN: return sinf(x);
    case KT_UOP_COS: return cosf(x);
    case KT_UOP_RELU: return isnan(x) ? x : (x > 0.0f ? x : 0.0f);
    }
    return x;
}

static int64_t apply_uop_i64(KtCtx *c, KtTensorUnaryOp op, int64_t x) {
    switch (op) {
    case KT_UOP_NEG: return kt_i64_neg(c, x);
    case KT_UOP_ABS: return x < 0 ? kt_i64_neg(c, x) : x;
    case KT_UOP_RELU: return x > 0 ? x : 0;
    default: kt_trap(c, KT_ERR_INVALID, 0, "unary op requires float dtype");
    }
}

static int32_t apply_uop_i32(KtCtx *c, KtTensorUnaryOp op, int32_t x) {
    switch (op) {
    case KT_UOP_NEG: return kt_i32_neg(c, x);
    case KT_UOP_ABS: return x < 0 ? kt_i32_neg(c, x) : x;
    case KT_UOP_RELU: return x > 0 ? x : 0;
    default: kt_trap(c, KT_ERR_INVALID, 0, "unary op requires float dtype");
    }
}

static void check_uop_dtype(KtCtx *c, uint16_t dtype, KtTensorUnaryOp op) {
    if (kt_tensor_dtype_is_float(dtype)) return;
    if ((dtype == KT_DTYPE_I64 || dtype == KT_DTYPE_I32) &&
        (op == KT_UOP_NEG || op == KT_UOP_ABS || op == KT_UOP_RELU)) return;
    kt_trap(c, KT_ERR_INVALID, 0, "unsupported dtype for unary op");
}

static void apply_uop_elem(KtCtx *c, uint16_t dtype, KtTensorUnaryOp op,
                           unsigned char *dst, const unsigned char *src) {
    switch (dtype) {
    case KT_DTYPE_F64: {
        double x; memcpy(&x, src, sizeof x);
        double y = apply_uop_f64(op, x);
        memcpy(dst, &y, sizeof y);
        break;
    }
    case KT_DTYPE_F32: {
        float x; memcpy(&x, src, sizeof x);
        float y = apply_uop_f32(op, x);
        memcpy(dst, &y, sizeof y);
        break;
    }
    case KT_DTYPE_BF16: {
        uint16_t b; memcpy(&b, src, sizeof b);
        uint16_t y = kt_f32_to_bf16(apply_uop_f32(op, kt_bf16_to_f32(b)));
        memcpy(dst, &y, sizeof y);
        break;
    }
    case KT_DTYPE_F16: {
        uint16_t h; memcpy(&h, src, sizeof h);
        uint16_t y = kt_f32_to_f16(apply_uop_f32(op, kt_f16_to_f32(h)));
        memcpy(dst, &y, sizeof y);
        break;
    }
    case KT_DTYPE_I64: {
        int64_t x; memcpy(&x, src, sizeof x);
        int64_t y = apply_uop_i64(c, op, x);
        memcpy(dst, &y, sizeof y);
        break;
    }
    case KT_DTYPE_I32: {
        int32_t x; memcpy(&x, src, sizeof x);
        int32_t y = apply_uop_i32(c, op, x);
        memcpy(dst, &y, sizeof y);
        break;
    }
    default:
        kt_trap(c, KT_ERR_INVALID, 0, "unsupported dtype for unary op");
    }
}

KtTensor *kt_tensor_ewise_unary_inplace_or_copy(KtCtx *c, KtTensor *t, KtTensorUnaryOp op) {
    check_tensor(c, t);
    uint16_t dtype = t->storage->dtype;
    check_uop_dtype(c, dtype, op);
    size_t elem = kt_dtype_size(dtype);
    uint64_t numel = kt_tensor_numel(t);

    /* Guard 6: pointwise unary reads index i and writes index i only. */
    if (kt_tensor_can_reuse_inplace(c, t)) {
        unsigned char *p = (unsigned char *)t->storage->data;
        for (uint64_t i = 0; i < numel; i++) {
            unsigned char *ep = p + (size_t)i * elem;
            apply_uop_elem(c, dtype, op, ep, ep);
        }
        kt_stats_record_reuse(c);
        return t;
    }

    size_t out_numel = 0;
    KtTensor *out = tensor_alloc_canonical(c, dtype, t->ndim, kt_tensor_dims(t), NULL, &out_numel);
    if (out_numel > 0) {
        unsigned char *dst = (unsigned char *)out->storage->data;
        const unsigned char *base = tensor_base_const(t);
        const int64_t *dims = kt_tensor_dims(t);
        const int64_t *strides = kt_tensor_strides(t);
        if (t->flags & KT_TENSOR_CANONICAL) {
            for (size_t i = 0; i < out_numel; i++) {
                apply_uop_elem(c, dtype, op, dst + i * elem, base + i * elem);
            }
        } else {
            int64_t coord[KT_TENSOR_MAX_NDIM] = {0};
            size_t flat = 0;
            do {
                const unsigned char *sp = base + coord_byte_offset(t->ndim, strides, coord, elem);
                apply_uop_elem(c, dtype, op, dst + flat * elem, sp);
                flat++;
            } while (coord_next(t->ndim, dims, coord));
        }
    }
    kt_drop(c, &t->h);
    return out;
}

static int64_t int_pow_i64(KtCtx *c, int64_t base, int64_t exp) {
    if (exp < 0) kt_trap(c, KT_ERR_INVALID, 0, "negative integer exponent");
    int64_t res = 1;
    int64_t b = base;
    uint64_t e = (uint64_t)exp;
    while (e > 0u) {
        if (e & 1u) res = kt_i64_mul(c, res, b);
        e >>= 1;
        if (e > 0u) b = kt_i64_mul(c, b, b);
    }
    return res;
}

static int32_t int_pow_i32(KtCtx *c, int32_t base, int32_t exp) {
    if (exp < 0) kt_trap(c, KT_ERR_INVALID, 0, "negative integer exponent");
    int32_t res = 1;
    int32_t b = base;
    uint32_t e = (uint32_t)exp;
    while (e > 0u) {
        if (e & 1u) res = kt_i32_mul(c, res, b);
        e >>= 1;
        if (e > 0u) b = kt_i32_mul(c, b, b);
    }
    return res;
}

static double apply_bop_f64(KtTensorBinaryOp op, double a, double b) {
    switch (op) {
    case KT_BOP_ADD: return a + b;
    case KT_BOP_SUB: return a - b;
    case KT_BOP_MUL: return a * b;
    case KT_BOP_DIV: return a / b;
    case KT_BOP_POW: return pow(a, b);
    }
    return a;
}

static float apply_bop_f32(KtTensorBinaryOp op, float a, float b) {
    switch (op) {
    case KT_BOP_ADD: return a + b;
    case KT_BOP_SUB: return a - b;
    case KT_BOP_MUL: return a * b;
    case KT_BOP_DIV: return a / b;
    case KT_BOP_POW: return powf(a, b);
    }
    return a;
}

static int64_t apply_bop_i64(KtCtx *c, KtTensorBinaryOp op, int64_t a, int64_t b) {
    switch (op) {
    case KT_BOP_ADD: return kt_i64_add(c, a, b);
    case KT_BOP_SUB: return kt_i64_sub(c, a, b);
    case KT_BOP_MUL: return kt_i64_mul(c, a, b);
    case KT_BOP_DIV: return kt_i64_quot(c, a, b);
    case KT_BOP_POW: return int_pow_i64(c, a, b);
    }
    return a;
}

static int32_t apply_bop_i32(KtCtx *c, KtTensorBinaryOp op, int32_t a, int32_t b) {
    switch (op) {
    case KT_BOP_ADD: return kt_i32_add(c, a, b);
    case KT_BOP_SUB: return kt_i32_sub(c, a, b);
    case KT_BOP_MUL: return kt_i32_mul(c, a, b);
    case KT_BOP_DIV: return kt_i32_div(c, a, b);
    case KT_BOP_POW: return int_pow_i32(c, a, b);
    }
    return a;
}

static void apply_bop_elem(KtCtx *c, uint16_t dtype, KtTensorBinaryOp op,
                           unsigned char *dst, const unsigned char *sa, const unsigned char *sb) {
    switch (dtype) {
    case KT_DTYPE_F64: {
        double x, y; memcpy(&x, sa, sizeof x); memcpy(&y, sb, sizeof y);
        double r = apply_bop_f64(op, x, y);
        memcpy(dst, &r, sizeof r);
        break;
    }
    case KT_DTYPE_F32: {
        float x, y; memcpy(&x, sa, sizeof x); memcpy(&y, sb, sizeof y);
        float r = apply_bop_f32(op, x, y);
        memcpy(dst, &r, sizeof r);
        break;
    }
    case KT_DTYPE_BF16: {
        uint16_t bx, by; memcpy(&bx, sa, sizeof bx); memcpy(&by, sb, sizeof by);
        uint16_t r = kt_f32_to_bf16(apply_bop_f32(op, kt_bf16_to_f32(bx), kt_bf16_to_f32(by)));
        memcpy(dst, &r, sizeof r);
        break;
    }
    case KT_DTYPE_F16: {
        uint16_t hx, hy; memcpy(&hx, sa, sizeof hx); memcpy(&hy, sb, sizeof hy);
        uint16_t r = kt_f32_to_f16(apply_bop_f32(op, kt_f16_to_f32(hx), kt_f16_to_f32(hy)));
        memcpy(dst, &r, sizeof r);
        break;
    }
    case KT_DTYPE_I64: {
        int64_t x, y; memcpy(&x, sa, sizeof x); memcpy(&y, sb, sizeof y);
        int64_t r = apply_bop_i64(c, op, x, y);
        memcpy(dst, &r, sizeof r);
        break;
    }
    case KT_DTYPE_I32: {
        int32_t x, y; memcpy(&x, sa, sizeof x); memcpy(&y, sb, sizeof y);
        int32_t r = apply_bop_i32(c, op, x, y);
        memcpy(dst, &r, sizeof r);
        break;
    }
    default:
        kt_trap(c, KT_ERR_INVALID, 0, "unsupported dtype for binary op");
    }
}

KtTensor *kt_tensor_ewise_binary_inplace_or_copy(KtCtx *c, KtTensor *a, KtTensor *b, KtTensorBinaryOp op) {
    check_tensor(c, a);
    check_tensor(c, b);
    uint16_t dtype = a->storage->dtype;
    if (dtype != b->storage->dtype || !dtype_is_numeric(dtype))
        kt_trap(c, KT_ERR_INVALID, 0, "binary op dtype mismatch");
    int64_t out_dims[KT_TENSOR_MAX_NDIM];
    uint32_t out_ndim = broadcast_shapes2(c, a->ndim, kt_tensor_dims(a),
                                          b->ndim, kt_tensor_dims(b), out_dims);
    size_t elem = kt_dtype_size(dtype);
    int a_same_shape = shapes_equal(a->ndim, kt_tensor_dims(a), out_ndim, out_dims);
    int b_same_shape = shapes_equal(b->ndim, kt_tensor_dims(b), out_ndim, out_dims);
    int reuse_a = a_same_shape && kt_tensor_can_reuse_inplace(c, a);
    int reuse_b = !reuse_a && b_same_shape && kt_tensor_can_reuse_inplace(c, b);

    KtTensor *out = NULL;
    size_t out_numel = 0;
    if (reuse_a) {
        out = a;
        out_numel = (size_t)kt_tensor_numel(a);
    } else if (reuse_b) {
        out = b;
        out_numel = (size_t)kt_tensor_numel(b);
    } else {
        out = tensor_alloc_canonical(c, dtype, out_ndim, out_dims, NULL, &out_numel);
    }

    if (out_numel > 0) {
        unsigned char *dst = (unsigned char *)out->storage->data;
        const unsigned char *ba = tensor_base_const(a);
        const unsigned char *bb = tensor_base_const(b);
        if (a_same_shape && b_same_shape &&
            (a->flags & KT_TENSOR_CANONICAL) && (b->flags & KT_TENSOR_CANONICAL)) {
            for (size_t i = 0; i < out_numel; i++) {
                size_t boff = i * elem;
                apply_bop_elem(c, dtype, op, dst + boff, ba + boff, bb + boff);
            }
        } else {
            int64_t sa[KT_TENSOR_MAX_NDIM], sb[KT_TENSOR_MAX_NDIM];
            broadcast_strides(a, out_ndim, sa);
            broadcast_strides(b, out_ndim, sb);
            int64_t coord[KT_TENSOR_MAX_NDIM] = {0};
            size_t flat = 0;
            do {
                const unsigned char *pa = ba + coord_byte_offset(out_ndim, sa, coord, elem);
                const unsigned char *pb = bb + coord_byte_offset(out_ndim, sb, coord, elem);
                apply_bop_elem(c, dtype, op, dst + flat * elem, pa, pb);
                flat++;
            } while (coord_next(out_ndim, out_dims, coord));
        }
    }

    if (reuse_a) {
        kt_stats_record_reuse(c);
        kt_drop(c, &b->h);
        return a;
    }
    if (reuse_b) {
        kt_stats_record_reuse(c);
        kt_drop(c, &a->h);
        return b;
    }
    kt_drop(c, &a->h);
    kt_drop(c, &b->h);
    return out;
}

/* =========================================================================
 * 6. Constructors, Cast, Array Interop & Zero-Copy Views
 * ========================================================================= */

KtTensor *kt_tensor_zeros(KtCtx *c, uint16_t dtype, uint32_t ndim, const int64_t *dims) {
    return tensor_alloc_canonical(c, dtype, ndim, dims, NULL, NULL);
}

KtTensor *kt_tensor_full_f64(KtCtx *c, uint16_t dtype, uint32_t ndim, const int64_t *dims, double val) {
    size_t numel = 0;
    KtTensor *t = tensor_alloc_canonical(c, dtype, ndim, dims, NULL, &numel);
    size_t elem = kt_dtype_size(dtype);
    unsigned char *dst = (unsigned char *)t->storage->data;
    for (size_t i = 0; i < numel; i++) {
        elem_write_f64(dtype, dst + i * elem, val);
    }
    return t;
}

KtTensor *kt_tensor_full_i64(KtCtx *c, uint16_t dtype, uint32_t ndim, const int64_t *dims, int64_t val) {
    size_t numel = 0;
    KtTensor *t = tensor_alloc_canonical(c, dtype, ndim, dims, NULL, &numel);
    size_t elem = kt_dtype_size(dtype);
    unsigned char *dst = (unsigned char *)t->storage->data;
    for (size_t i = 0; i < numel; i++) {
        elem_write_i64(c, dtype, dst + i * elem, val);
    }
    return t;
}

KtTensor *kt_tensor_full_bool(KtCtx *c, uint32_t ndim, const int64_t *dims, int val) {
    size_t numel = 0;
    KtTensor *t = tensor_alloc_canonical(c, KT_DTYPE_BOOL, ndim, dims, NULL, &numel);
    if (numel > 0) memset(t->storage->data, val ? 1 : 0, numel);
    return t;
}

KtTensor *kt_tensor_from_data(KtCtx *c, uint16_t dtype, uint32_t ndim, const int64_t *dims,
                              const void *data, size_t nbytes) {
    if (!kt_tensor_dtype_valid(dtype)) kt_trap(c, KT_ERR_INVALID, 0, "invalid tensor dtype");
    uint64_t numel64 = compute_numel_checked(c, ndim, dims);
    size_t elem = kt_dtype_size(dtype);
    if (numel64 > (uint64_t)(SIZE_MAX / elem)) kt_trap(c, KT_ERR_OVERFLOW, 0, "tensor size overflow");
    size_t expected = (size_t)numel64 * elem;
    if (nbytes != expected || (nbytes > 0 && !data))
        kt_trap(c, KT_ERR_INVALID, 0, "tensor from_data size mismatch");
    return tensor_alloc_canonical(c, dtype, ndim, dims, data, NULL);
}

KtTensor *kt_tensor_from_array_storage(KtCtx *c, KtStorage *arr) {
    if (!arr || !kt_tensor_dtype_valid(arr->dtype))
        kt_trap(c, KT_ERR_INVALID, 0, "invalid array storage dtype");
    size_t elem = kt_dtype_size(arr->dtype);
    if ((arr->bytes % elem) != 0)
        kt_trap(c, KT_ERR_INVALID, 0, "array storage misaligned byte length");
    uint64_t len64 = arr->bytes / elem;
    if (len64 > (uint64_t)INT64_MAX) kt_trap(c, KT_ERR_OVERFLOW, 0, "array length overflow");
    int64_t dims[1] = { (int64_t)len64 };
    int64_t strides[1] = { 1 };
    KtShape *sh = kt_shape_new(c, 1u, dims, strides);
    kt_retain(c, &arr->h);
    return kt_tensor_new(c, arr, sh, 0u);
}

KtStorage *kt_tensor_to_array_storage(KtCtx *c, const KtTensor *t) {
    check_tensor(c, t);
    if (t->flags & KT_TENSOR_CANONICAL) {
        kt_retain(c, &t->storage->h);
        return t->storage;
    }
    KtTensor *contig = kt_tensor_contiguous(c, t);
    KtStorage *s = contig->storage;
    kt_retain(c, &s->h);
    kt_drop(c, &contig->h);
    return s;
}

KtTensor *kt_tensor_cast(KtCtx *c, const KtTensor *t, uint16_t dst_dtype) {
    check_tensor(c, t);
    if (!kt_tensor_dtype_valid(dst_dtype)) kt_trap(c, KT_ERR_INVALID, 0, "invalid cast dtype");
    uint16_t src_dtype = t->storage->dtype;
    if (src_dtype == dst_dtype) return kt_tensor_contiguous(c, t);
    size_t numel = 0;
    KtTensor *out = tensor_alloc_canonical(c, dst_dtype, t->ndim, kt_tensor_dims(t), NULL, &numel);
    if (numel == 0) return out;
    size_t src_elem = kt_dtype_size(src_dtype);
    size_t dst_elem = kt_dtype_size(dst_dtype);
    const unsigned char *base = tensor_base_const(t);
    unsigned char *dst = (unsigned char *)out->storage->data;
    const int64_t *dims = kt_tensor_dims(t);
    const int64_t *strides = kt_tensor_strides(t);
    int64_t coord[KT_TENSOR_MAX_NDIM] = {0};
    size_t flat = 0;
    do {
        const unsigned char *sp = base + coord_byte_offset(t->ndim, strides, coord, src_elem);
        unsigned char *dp = dst + flat * dst_elem;
        if (src_dtype == KT_DTYPE_I64 && (dst_dtype == KT_DTYPE_I32 || dst_dtype == KT_DTYPE_BOOL)) {
            elem_write_i64(c, dst_dtype, dp, elem_read_i64(src_dtype, sp));
        } else if (src_dtype == KT_DTYPE_I32 && (dst_dtype == KT_DTYPE_I64 || dst_dtype == KT_DTYPE_BOOL)) {
            elem_write_i64(c, dst_dtype, dp, elem_read_i64(src_dtype, sp));
        } else if (src_dtype == KT_DTYPE_BOOL) {
            elem_write_i64(c, dst_dtype, dp, sp[0] ? 1 : 0);
        } else if (dst_dtype == KT_DTYPE_I64) {
            int64_t v = kt_f64_to_i64(c, elem_read_f64(src_dtype, sp));
            memcpy(dp, &v, sizeof v);
        } else if (dst_dtype == KT_DTYPE_I32) {
            int32_t v = kt_i32_from_f64(c, elem_read_f64(src_dtype, sp));
            memcpy(dp, &v, sizeof v);
        } else if (dst_dtype == KT_DTYPE_F32 || dst_dtype == KT_DTYPE_BF16 || dst_dtype == KT_DTYPE_F16) {
            elem_write_f32(dst_dtype, dp, elem_read_f32(src_dtype, sp));
        } else {
            elem_write_f64(dst_dtype, dp, elem_read_f64(src_dtype, sp));
        }
        flat++;
    } while (coord_next(t->ndim, dims, coord));
    return out;
}

KtTensor *kt_tensor_view_transpose(KtCtx *c, const KtTensor *t, uint32_t axis0, uint32_t axis1) {
    check_tensor(c, t);
    if (axis0 >= t->ndim || axis1 >= t->ndim)
        kt_trap(c, KT_ERR_BOUNDS, 0, "transpose axis out of bounds");
    int64_t dims[KT_TENSOR_MAX_NDIM], strides[KT_TENSOR_MAX_NDIM];
    const int64_t *td = kt_tensor_dims(t);
    const int64_t *ts = kt_tensor_strides(t);
    for (uint32_t i = 0; i < t->ndim; i++) { dims[i] = td[i]; strides[i] = ts[i]; }
    int64_t tmp = dims[axis0]; dims[axis0] = dims[axis1]; dims[axis1] = tmp;
    tmp = strides[axis0]; strides[axis0] = strides[axis1]; strides[axis1] = tmp;
    KtShape *sh = kt_shape_new(c, t->ndim, dims, strides);
    kt_retain(c, &t->storage->h);
    return kt_tensor_new(c, t->storage, sh, t->byte_offset);
}

KtTensor *kt_tensor_view_permute(KtCtx *c, const KtTensor *t, const uint32_t *perm) {
    check_tensor(c, t);
    if (t->ndim > 0 && !perm) kt_trap(c, KT_ERR_INVALID, 0, "null perm");
    uint8_t seen[KT_TENSOR_MAX_NDIM] = {0};
    int64_t dims[KT_TENSOR_MAX_NDIM], strides[KT_TENSOR_MAX_NDIM];
    const int64_t *td = kt_tensor_dims(t);
    const int64_t *ts = kt_tensor_strides(t);
    for (uint32_t i = 0; i < t->ndim; i++) {
        uint32_t ax = perm[i];
        if (ax >= t->ndim || seen[ax]) kt_trap(c, KT_ERR_INVALID, 0, "invalid permutation");
        seen[ax] = 1u;
        dims[i] = td[ax];
        strides[i] = ts[ax];
    }
    KtShape *sh = kt_shape_new(c, t->ndim, dims, strides);
    kt_retain(c, &t->storage->h);
    return kt_tensor_new(c, t->storage, sh, t->byte_offset);
}

KtTensor *kt_tensor_view_slice(KtCtx *c, const KtTensor *t,
                               const int64_t *starts, const int64_t *ends, const int64_t *steps) {
    check_tensor(c, t);
    if (t->ndim > 0 && (!starts || !ends)) kt_trap(c, KT_ERR_INVALID, 0, "null slice bounds");
    const int64_t *td = kt_tensor_dims(t);
    const int64_t *ts = kt_tensor_strides(t);
    int64_t new_dims[KT_TENSOR_MAX_NDIM], new_strides[KT_TENSOR_MAX_NDIM];
    size_t elem = kt_dtype_size(t->storage->dtype);
    int64_t byte_delta = 0;
    int empty = 0;

    for (uint32_t i = 0; i < t->ndim; i++) {
        int64_t st = steps ? steps[i] : 1;
        int64_t lo = starts[i];
        int64_t hi = ends[i];
        if (st == 0) kt_trap(c, KT_ERR_INVALID, 0, "slice step 0");
        if (st > 0) {
            if (lo < 0 || hi < lo || hi > td[i])
                kt_trap(c, KT_ERR_BOUNDS, 0, "bounds: slice");
            int64_t span = hi - lo;
            new_dims[i] = (span == 0) ? 0 : (int64_t)(((uint64_t)span - 1u) / (uint64_t)st + 1u);
        } else {
            if (td[i] == 0) {
                if (lo != 0 || hi != 0) kt_trap(c, KT_ERR_BOUNDS, 0, "bounds: slice");
                new_dims[i] = 0;
            } else {
                if (lo < 0 || lo >= td[i] || hi < -1 || hi > lo)
                    kt_trap(c, KT_ERR_BOUNDS, 0, "bounds: slice");
                int64_t span = lo - hi;
                uint64_t abs_st = (uint64_t)0 - (uint64_t)st;
                new_dims[i] = (span == 0) ? 0 : (int64_t)(((uint64_t)span - 1u) / abs_st + 1u);
            }
        }
        new_strides[i] = kt_i64_mul(c, ts[i], st);
        if (new_dims[i] == 0) {
            empty = 1;
        } else {
            int64_t off_elems = kt_i64_mul(c, lo, ts[i]);
            int64_t off_bytes = kt_i64_mul(c, off_elems, (int64_t)elem);
            byte_delta = kt_i64_add(c, byte_delta, off_bytes);
        }
    }

    uint64_t new_offset = 0u;
    if (!empty) {
        if (byte_delta < 0) {
            uint64_t mag = (uint64_t)0 - (uint64_t)byte_delta;
            if (mag > t->byte_offset) kt_trap(c, KT_ERR_BOUNDS, 0, "bounds: slice offset");
            new_offset = t->byte_offset - mag;
        } else {
            uint64_t pos = (uint64_t)byte_delta;
            if (pos > UINT64_MAX - t->byte_offset) kt_trap(c, KT_ERR_OVERFLOW, 0, "slice offset overflow");
            new_offset = t->byte_offset + pos;
        }
    }
    KtShape *sh = kt_shape_new(c, t->ndim, new_dims, new_strides);
    kt_retain(c, &t->storage->h);
    return kt_tensor_new(c, t->storage, sh, new_offset);
}

KtTensor *kt_tensor_window(KtCtx *c, const KtTensor *t, uint32_t axis, int64_t win_len, int64_t step) {
    check_tensor(c, t);
    if (axis >= t->ndim || win_len <= 0 || step <= 0 || t->ndim + 1u > KT_TENSOR_MAX_NDIM)
        kt_trap(c, KT_ERR_INVALID, 0, "invalid window args");
    const int64_t *td = kt_tensor_dims(t);
    const int64_t *ts = kt_tensor_strides(t);
    int64_t new_dims[KT_TENSOR_MAX_NDIM], new_strides[KT_TENSOR_MAX_NDIM];
    uint32_t dst = 0;
    for (uint32_t i = 0; i < t->ndim; i++) {
        if (i == axis) {
            int64_t L = td[i];
            int64_t nwin = (L < win_len) ? 0 : ((L - win_len) / step + 1);
            new_dims[dst] = nwin;
            new_strides[dst] = kt_i64_mul(c, ts[i], step);
            dst++;
            new_dims[dst] = win_len;
            new_strides[dst] = ts[i];
            dst++;
        } else {
            new_dims[dst] = td[i];
            new_strides[dst] = ts[i];
            dst++;
        }
    }
    KtShape *sh = kt_shape_new(c, dst, new_dims, new_strides);
    kt_retain(c, &t->storage->h);
    return kt_tensor_new(c, t->storage, sh, t->byte_offset);
}

KtTensor *kt_tensor_view_broadcast(KtCtx *c, const KtTensor *t, uint32_t out_ndim, const int64_t *out_dims) {
    check_tensor(c, t);
    if (out_ndim < t->ndim || out_ndim > KT_TENSOR_MAX_NDIM)
        kt_trap(c, KT_ERR_INVALID, 0, "invalid broadcast rank");
    if (out_ndim > 0 && !out_dims) kt_trap(c, KT_ERR_INVALID, 0, "null broadcast dims");
    uint32_t lead = out_ndim - t->ndim;
    const int64_t *td = kt_tensor_dims(t);
    const int64_t *ts = kt_tensor_strides(t);
    int64_t new_strides[KT_TENSOR_MAX_NDIM];
    for (uint32_t i = 0; i < out_ndim; i++) {
        if (out_dims[i] < 0) kt_trap(c, KT_ERR_INVALID, 0, "negative broadcast dim");
        if (i < lead) {
            new_strides[i] = 0;
        } else {
            int64_t d = td[i - lead];
            if (d == out_dims[i]) {
                new_strides[i] = ts[i - lead];
            } else if (d == 1) {
                new_strides[i] = 0;
            } else {
                kt_trap(c, KT_ERR_INVALID, 0, "incompatible broadcast dimension");
            }
        }
    }
    KtShape *sh = kt_shape_new(c, out_ndim, out_dims, new_strides);
    kt_retain(c, &t->storage->h);
    return kt_tensor_new(c, t->storage, sh, t->byte_offset);
}

KtTensor *kt_tensor_contiguous(KtCtx *c, const KtTensor *t) {
    check_tensor(c, t);
    if (t->flags & KT_TENSOR_CANONICAL) {
        kt_retain(c, &((KtTensor *)(uintptr_t)t)->h);
        return (KtTensor *)(uintptr_t)t;
    }
    size_t numel = 0;
    uint16_t dtype = t->storage->dtype;
    KtTensor *out = tensor_alloc_canonical(c, dtype, t->ndim, kt_tensor_dims(t), NULL, &numel);
    if (numel == 0) return out;
    size_t elem = kt_dtype_size(dtype);
    const unsigned char *base = tensor_base_const(t);
    unsigned char *dst = (unsigned char *)out->storage->data;
    const int64_t *dims = kt_tensor_dims(t);
    const int64_t *strides = kt_tensor_strides(t);
    int64_t coord[KT_TENSOR_MAX_NDIM] = {0};
    size_t flat = 0;
    do {
        const unsigned char *sp = base + coord_byte_offset(t->ndim, strides, coord, elem);
        memcpy(dst + flat * elem, sp, elem);
        flat++;
    } while (coord_next(t->ndim, dims, coord));
    return out;
}

KtTensor *kt_tensor_reshape(KtCtx *c, const KtTensor *t, uint32_t new_ndim, const int64_t *new_dims) {
    check_tensor(c, t);
    if (new_ndim > KT_TENSOR_MAX_NDIM || (new_ndim > 0 && !new_dims))
        kt_trap(c, KT_ERR_INVALID, 0, "invalid reshape rank");
    uint64_t old_numel = kt_tensor_numel(t);
    int64_t resolved[KT_TENSOR_MAX_NDIM];
    int infer_idx = -1;
    uint64_t known_prod = 1u;
    for (uint32_t i = 0; i < new_ndim; i++) {
        if (new_dims[i] == -1) {
            if (infer_idx >= 0) kt_trap(c, KT_ERR_INVALID, 0, "multiple -1 in reshape");
            infer_idx = (int)i;
            resolved[i] = 0;
        } else if (new_dims[i] < 0) {
            kt_trap(c, KT_ERR_INVALID, 0, "negative dim in reshape");
        } else {
            resolved[i] = new_dims[i];
            known_prod = checked_mul_u64(c, known_prod, (uint64_t)new_dims[i]);
        }
    }
    if (infer_idx >= 0) {
        if (known_prod == 0u || (old_numel % known_prod) != 0u)
            kt_trap(c, KT_ERR_INVALID, 0, "cannot infer reshape dimension");
        uint64_t inferred = old_numel / known_prod;
        if (inferred > (uint64_t)INT64_MAX) kt_trap(c, KT_ERR_OVERFLOW, 0, "reshape dim overflow");
        resolved[infer_idx] = (int64_t)inferred;
    } else if (known_prod != old_numel) {
        kt_trap(c, KT_ERR_INVALID, 0, "reshape numel mismatch");
    }

    int64_t new_strides[KT_TENSOR_MAX_NDIM];
    compute_canonical_strides(c, new_ndim, resolved, new_strides);
    if (t->flags & KT_TENSOR_CANONICAL) {
        KtShape *sh = kt_shape_new(c, new_ndim, resolved, new_strides);
        kt_retain(c, &t->storage->h);
        return kt_tensor_new(c, t->storage, sh, 0u);
    }
    KtTensor *contig = kt_tensor_contiguous(c, t);
    KtShape *sh = kt_shape_new(c, new_ndim, resolved, new_strides);
    kt_retain(c, &contig->storage->h);
    KtTensor *out = kt_tensor_new(c, contig->storage, sh, 0u);
    kt_drop(c, &contig->h);
    return out;
}

/* =========================================================================
 * 7. Strict Deterministic Reductions & Law Zero Comparisons
 * ========================================================================= */

double kt_tensor_sum_strict_f64(KtCtx *c, const KtTensor *t) {
    check_tensor(c, t);
    uint16_t dtype = t->storage->dtype;
    if (!dtype_is_numeric(dtype)) kt_trap(c, KT_ERR_INVALID, 0, "sum requires numeric dtype");
    uint64_t numel = kt_tensor_numel(t);
    if (numel == 0u) return 0.0;
    double acc = -0.0;
    size_t elem = kt_dtype_size(dtype);
    const unsigned char *base = tensor_base_const(t);
    if ((t->flags & KT_TENSOR_CANONICAL) && dtype == KT_DTYPE_F64) {
        const double *p = (const double *)base;
        for (uint64_t i = 0; i < numel; i++) acc = acc + p[i];
        return acc;
    }
    const int64_t *dims = kt_tensor_dims(t);
    const int64_t *strides = kt_tensor_strides(t);
    int64_t coord[KT_TENSOR_MAX_NDIM] = {0};
    do {
        const unsigned char *sp = base + coord_byte_offset(t->ndim, strides, coord, elem);
        acc = acc + elem_read_f64(dtype, sp);
    } while (coord_next(t->ndim, dims, coord));
    return acc;
}

float kt_tensor_sum_strict_f32(KtCtx *c, const KtTensor *t) {
    check_tensor(c, t);
    uint16_t dtype = t->storage->dtype;
    if (!dtype_is_numeric(dtype)) kt_trap(c, KT_ERR_INVALID, 0, "sum requires numeric dtype");
    uint64_t numel = kt_tensor_numel(t);
    if (numel == 0u) return 0.0f;
    float acc = -0.0f;
    size_t elem = kt_dtype_size(dtype);
    const unsigned char *base = tensor_base_const(t);
    if ((t->flags & KT_TENSOR_CANONICAL) && dtype == KT_DTYPE_F32) {
        const float *p = (const float *)base;
        for (uint64_t i = 0; i < numel; i++) acc = acc + p[i];
        return acc;
    }
    const int64_t *dims = kt_tensor_dims(t);
    const int64_t *strides = kt_tensor_strides(t);
    int64_t coord[KT_TENSOR_MAX_NDIM] = {0};
    do {
        const unsigned char *sp = base + coord_byte_offset(t->ndim, strides, coord, elem);
        acc = acc + elem_read_f32(dtype, sp);
    } while (coord_next(t->ndim, dims, coord));
    return acc;
}

KtTensor *kt_tensor_sum_axis_strict(KtCtx *c, const KtTensor *t, uint32_t axis, int keepdims) {
    check_tensor(c, t);
    uint16_t dtype = t->storage->dtype;
    if (!dtype_is_numeric(dtype)) kt_trap(c, KT_ERR_INVALID, 0, "sum_axis requires numeric dtype");
    if (axis >= t->ndim) kt_trap(c, KT_ERR_BOUNDS, 0, "sum_axis out of bounds");
    const int64_t *td = kt_tensor_dims(t);
    const int64_t *ts = kt_tensor_strides(t);
    int64_t out_dims[KT_TENSOR_MAX_NDIM];
    uint32_t out_ndim = 0;
    for (uint32_t i = 0; i < t->ndim; i++) {
        if (i == axis) {
            if (keepdims) out_dims[out_ndim++] = 1;
        } else {
            out_dims[out_ndim++] = td[i];
        }
    }
    size_t out_numel = 0;
    KtTensor *out = tensor_alloc_canonical(c, dtype, out_ndim, out_dims, NULL, &out_numel);
    int64_t axis_len = td[axis];
    if (out_numel == 0 || axis_len == 0) return out; /* empty reduction -> +0.0 / 0 */

    size_t elem = kt_dtype_size(dtype);
    const unsigned char *base = tensor_base_const(t);
    unsigned char *dst = (unsigned char *)out->storage->data;
    int64_t ocoord[KT_TENSOR_MAX_NDIM] = {0};
    int64_t tcoord[KT_TENSOR_MAX_NDIM] = {0};
    size_t flat = 0;
    do {
        uint32_t oi = 0;
        for (uint32_t i = 0; i < t->ndim; i++) {
            if (i == axis) {
                tcoord[i] = 0;
                if (keepdims) oi++;
            } else {
                tcoord[i] = ocoord[oi++];
            }
        }
        ptrdiff_t base_off = coord_byte_offset(t->ndim, ts, tcoord, elem);
        ptrdiff_t step = (ptrdiff_t)ts[axis] * (ptrdiff_t)elem;
        if (dtype == KT_DTYPE_F64) {
            double acc = -0.0;
            for (int64_t k = 0; k < axis_len; k++) {
                double v; memcpy(&v, base + base_off + (ptrdiff_t)k * step, sizeof v);
                acc = acc + v;
            }
            memcpy(dst + flat * elem, &acc, sizeof acc);
        } else if (dtype == KT_DTYPE_F32 || dtype == KT_DTYPE_BF16 || dtype == KT_DTYPE_F16) {
            float acc = -0.0f;
            for (int64_t k = 0; k < axis_len; k++) {
                acc = acc + elem_read_f32(dtype, base + base_off + (ptrdiff_t)k * step);
            }
            elem_write_f32(dtype, dst + flat * elem, acc);
        } else if (dtype == KT_DTYPE_I64) {
            int64_t acc = 0;
            for (int64_t k = 0; k < axis_len; k++) {
                int64_t v; memcpy(&v, base + base_off + (ptrdiff_t)k * step, sizeof v);
                acc = kt_i64_add(c, acc, v);
            }
            memcpy(dst + flat * elem, &acc, sizeof acc);
        } else {
            int32_t acc = 0;
            for (int64_t k = 0; k < axis_len; k++) {
                int32_t v; memcpy(&v, base + base_off + (ptrdiff_t)k * step, sizeof v);
                acc = kt_i32_add(c, acc, v);
            }
            memcpy(dst + flat * elem, &acc, sizeof acc);
        }
        flat++;
    } while (coord_next(out_ndim, out_dims, ocoord));
    return out;
}

static int tensor_extrema_opt(KtCtx *c, const KtTensor *t, int find_max,
                              double *out_val, int64_t *out_idx) {
    check_tensor(c, t);
    uint16_t dtype = t->storage->dtype;
    if (!dtype_is_numeric(dtype)) kt_trap(c, KT_ERR_INVALID, 0, "extrema requires numeric dtype");
    uint64_t numel = kt_tensor_numel(t);
    if (numel == 0u) return 0;

    size_t elem = kt_dtype_size(dtype);
    const unsigned char *base = tensor_base_const(t);
    const int64_t *dims = kt_tensor_dims(t);
    const int64_t *strides = kt_tensor_strides(t);
    int64_t coord[KT_TENSOR_MAX_NDIM] = {0};
    int64_t best_idx = 0;
    int64_t idx = 0;

    if (dtype == KT_DTYPE_I64 || dtype == KT_DTYPE_I32) {
        int64_t best = 0;
        int first = 1;
        do {
            const unsigned char *sp = base + coord_byte_offset(t->ndim, strides, coord, elem);
            int64_t v = elem_read_i64(dtype, sp);
            if (first || (find_max ? (v > best) : (v < best))) {
                best = v; best_idx = idx; first = 0;
            }
            idx++;
        } while (coord_next(t->ndim, dims, coord));
        if (out_val) *out_val = (double)best;
        if (out_idx) *out_idx = best_idx;
        return 1;
    }

    double best = 0.0;
    int first = 1;
    do {
        const unsigned char *sp = base + coord_byte_offset(t->ndim, strides, coord, elem);
        double v = elem_read_f64(dtype, sp);
        if (first) {
            best = v; best_idx = idx; first = 0;
            if (isnan(v)) break;
        } else if (isnan(v)) {
            best = v; best_idx = idx; break;
        } else if (find_max ? (v > best) : (v < best)) {
            best = v; best_idx = idx;
        }
        idx++;
    } while (coord_next(t->ndim, dims, coord));
    if (out_val) *out_val = best;
    if (out_idx) *out_idx = best_idx;
    return 1;
}

int kt_tensor_max_opt(KtCtx *c, const KtTensor *t, double *out_val) {
    return tensor_extrema_opt(c, t, 1, out_val, NULL);
}
int kt_tensor_argmax_opt(KtCtx *c, const KtTensor *t, int64_t *out_idx) {
    return tensor_extrema_opt(c, t, 1, NULL, out_idx);
}
int kt_tensor_min_opt(KtCtx *c, const KtTensor *t, double *out_val) {
    return tensor_extrema_opt(c, t, 0, out_val, NULL);
}
int kt_tensor_argmin_opt(KtCtx *c, const KtTensor *t, int64_t *out_idx) {
    return tensor_extrema_opt(c, t, 0, NULL, out_idx);
}

static int elem_cmp_law_zero(uint16_t dtype, const unsigned char *pa, const unsigned char *pb) {
    switch (dtype) {
    case KT_DTYPE_F64:
    case KT_DTYPE_F32:
    case KT_DTYPE_BF16:
    case KT_DTYPE_F16: {
        uint64_t oa = kt_float_order(elem_read_f64(dtype, pa));
        uint64_t ob = kt_float_order(elem_read_f64(dtype, pb));
        return (oa > ob) - (oa < ob);
    }
    case KT_DTYPE_I64: {
        int64_t xa, xb; memcpy(&xa, pa, sizeof xa); memcpy(&xb, pb, sizeof xb);
        return (xa > xb) - (xa < xb);
    }
    case KT_DTYPE_I32: {
        int32_t xa, xb; memcpy(&xa, pa, sizeof xa); memcpy(&xb, pb, sizeof xb);
        return (xa > xb) - (xa < xb);
    }
    case KT_DTYPE_BOOL: {
        int xa = pa[0] != 0u, xb = pb[0] != 0u;
        return (xa > xb) - (xa < xb);
    }
    default:
        return 0;
    }
}

int kt_tensor_cmp(const KtTensor *a, const KtTensor *b) {
    if (a == b) return 0;
    if (!a || !b) return (a != NULL) - (b != NULL);
    uint16_t da = a->storage->dtype, db = b->storage->dtype;
    if (da != db) return (da > db) - (da < db);
    if (a->ndim != b->ndim) return (a->ndim > b->ndim) - (a->ndim < b->ndim);
    const int64_t *dims_a = kt_tensor_dims(a);
    const int64_t *dims_b = kt_tensor_dims(b);
    for (uint32_t i = 0; i < a->ndim; i++) {
        if (dims_a[i] != dims_b[i]) return (dims_a[i] > dims_b[i]) - (dims_a[i] < dims_b[i]);
    }
    uint64_t numel = kt_tensor_numel(a);
    if (numel == 0u) return 0;
    size_t elem = kt_dtype_size(da);
    const unsigned char *ba = tensor_base_const(a);
    const unsigned char *bb = tensor_base_const(b);
    if ((a->flags & KT_TENSOR_CANONICAL) && (b->flags & KT_TENSOR_CANONICAL)) {
        for (uint64_t i = 0; i < numel; i++) {
            int r = elem_cmp_law_zero(da, ba + (size_t)i * elem, bb + (size_t)i * elem);
            if (r != 0) return r;
        }
        return 0;
    }
    const int64_t *sa = kt_tensor_strides(a);
    const int64_t *sb = kt_tensor_strides(b);
    int64_t coord[KT_TENSOR_MAX_NDIM] = {0};
    do {
        const unsigned char *pa = ba + coord_byte_offset(a->ndim, sa, coord, elem);
        const unsigned char *pb = bb + coord_byte_offset(b->ndim, sb, coord, elem);
        int r = elem_cmp_law_zero(da, pa, pb);
        if (r != 0) return r;
    } while (coord_next(a->ndim, dims_a, coord));
    return 0;
}

int kt_tensor_eq(const KtTensor *a, const KtTensor *b) {
    return kt_tensor_cmp(a, b) == 0;
}

/* =========================================================================
 * 8. Elementwise Convenience & Scalar Ops
 * ========================================================================= */

KtTensor *kt_tensor_add(KtCtx *c, KtTensor *a, KtTensor *b) { return kt_tensor_ewise_binary_inplace_or_copy(c, a, b, KT_BOP_ADD); }
KtTensor *kt_tensor_sub(KtCtx *c, KtTensor *a, KtTensor *b) { return kt_tensor_ewise_binary_inplace_or_copy(c, a, b, KT_BOP_SUB); }
KtTensor *kt_tensor_mul(KtCtx *c, KtTensor *a, KtTensor *b) { return kt_tensor_ewise_binary_inplace_or_copy(c, a, b, KT_BOP_MUL); }
KtTensor *kt_tensor_div(KtCtx *c, KtTensor *a, KtTensor *b) { return kt_tensor_ewise_binary_inplace_or_copy(c, a, b, KT_BOP_DIV); }
KtTensor *kt_tensor_pow(KtCtx *c, KtTensor *a, KtTensor *b) { return kt_tensor_ewise_binary_inplace_or_copy(c, a, b, KT_BOP_POW); }
KtTensor *kt_tensor_neg(KtCtx *c, KtTensor *t) { return kt_tensor_ewise_unary_inplace_or_copy(c, t, KT_UOP_NEG); }
KtTensor *kt_tensor_abs(KtCtx *c, KtTensor *t) { return kt_tensor_ewise_unary_inplace_or_copy(c, t, KT_UOP_ABS); }
KtTensor *kt_tensor_exp(KtCtx *c, KtTensor *t) { return kt_tensor_ewise_unary_inplace_or_copy(c, t, KT_UOP_EXP); }
KtTensor *kt_tensor_log(KtCtx *c, KtTensor *t) { return kt_tensor_ewise_unary_inplace_or_copy(c, t, KT_UOP_LOG); }
KtTensor *kt_tensor_sqrt(KtCtx *c, KtTensor *t) { return kt_tensor_ewise_unary_inplace_or_copy(c, t, KT_UOP_SQRT); }
KtTensor *kt_tensor_tanh(KtCtx *c, KtTensor *t) { return kt_tensor_ewise_unary_inplace_or_copy(c, t, KT_UOP_TANH); }
KtTensor *kt_tensor_sin(KtCtx *c, KtTensor *t) { return kt_tensor_ewise_unary_inplace_or_copy(c, t, KT_UOP_SIN); }
KtTensor *kt_tensor_cos(KtCtx *c, KtTensor *t) { return kt_tensor_ewise_unary_inplace_or_copy(c, t, KT_UOP_COS); }
KtTensor *kt_tensor_relu(KtCtx *c, KtTensor *t) { return kt_tensor_ewise_unary_inplace_or_copy(c, t, KT_UOP_RELU); }

static KtTensor *tensor_scalar_op(KtCtx *c, KtTensor *t, double s, int is_mul) {
    check_tensor(c, t);
    uint16_t dtype = t->storage->dtype;
    if (!dtype_is_numeric(dtype)) kt_trap(c, KT_ERR_INVALID, 0, "scalar op requires numeric dtype");
    size_t elem = kt_dtype_size(dtype);
    int reuse = kt_tensor_can_reuse_inplace(c, t);
    size_t out_numel = 0;
    KtTensor *out = reuse ? t : tensor_alloc_canonical(c, dtype, t->ndim, kt_tensor_dims(t), NULL, &out_numel);
    if (reuse) out_numel = (size_t)kt_tensor_numel(t);

    if (out_numel > 0) {
        unsigned char *dst = (unsigned char *)out->storage->data;
        const unsigned char *base = tensor_base_const(t);
        const int64_t *dims = kt_tensor_dims(t);
        const int64_t *strides = kt_tensor_strides(t);
        int64_t coord[KT_TENSOR_MAX_NDIM] = {0};
        size_t flat = 0;
        int canon = (t->flags & KT_TENSOR_CANONICAL) != 0u;
        int64_t si64 = (dtype == KT_DTYPE_I64) ? kt_f64_to_i64(c, s) : 0;
        int32_t si32 = (dtype == KT_DTYPE_I32) ? kt_i32_from_f64(c, s) : 0;
        float sf = (float)s;
        do {
            const unsigned char *sp = canon ? (base + flat * elem)
                                            : (base + coord_byte_offset(t->ndim, strides, coord, elem));
            unsigned char *dp = dst + flat * elem;
            switch (dtype) {
            case KT_DTYPE_F64: {
                double x; memcpy(&x, sp, sizeof x);
                double y = is_mul ? (x * s) : (x + s);
                memcpy(dp, &y, sizeof y);
                break;
            }
            case KT_DTYPE_F32: {
                float x; memcpy(&x, sp, sizeof x);
                float y = is_mul ? (x * sf) : (x + sf);
                memcpy(dp, &y, sizeof y);
                break;
            }
            case KT_DTYPE_BF16: {
                uint16_t b; memcpy(&b, sp, sizeof b);
                float x = kt_bf16_to_f32(b);
                uint16_t y = kt_f32_to_bf16(is_mul ? (x * sf) : (x + sf));
                memcpy(dp, &y, sizeof y);
                break;
            }
            case KT_DTYPE_F16: {
                uint16_t h; memcpy(&h, sp, sizeof h);
                float x = kt_f16_to_f32(h);
                uint16_t y = kt_f32_to_f16(is_mul ? (x * sf) : (x + sf));
                memcpy(dp, &y, sizeof y);
                break;
            }
            case KT_DTYPE_I64: {
                int64_t x; memcpy(&x, sp, sizeof x);
                int64_t y = is_mul ? kt_i64_mul(c, x, si64) : kt_i64_add(c, x, si64);
                memcpy(dp, &y, sizeof y);
                break;
            }
            case KT_DTYPE_I32: {
                int32_t x; memcpy(&x, sp, sizeof x);
                int32_t y = is_mul ? kt_i32_mul(c, x, si32) : kt_i32_add(c, x, si32);
                memcpy(dp, &y, sizeof y);
                break;
            }
            default: break;
            }
            flat++;
        } while (!canon ? coord_next(t->ndim, dims, coord) : (flat < out_numel));
    }
    if (reuse) {
        kt_stats_record_reuse(c);
        return t;
    }
    kt_drop(c, &t->h);
    return out;
}

KtTensor *kt_tensor_scale(KtCtx *c, KtTensor *t, double s) { return tensor_scalar_op(c, t, s, 1); }
KtTensor *kt_tensor_add_scalar(KtCtx *c, KtTensor *t, double s) { return tensor_scalar_op(c, t, s, 0); }

/* =========================================================================
 * 9. Fast Cache-Blocked Portable C11 & Accelerate / OpenBLAS GEMM Engine
 * ========================================================================= */

#define KT_GEMM_TILE 64u

static void gemm_ref_f64(int trans_a, int trans_b, size_t M, size_t N, size_t K,
                         const double *A, size_t lda,
                         const double *B, size_t ldb,
                         double beta, double *C, size_t ldc) {
    if (M == 0 || N == 0) return;
    if (beta == 0.0) {
        for (size_t i = 0; i < M; i++) {
            double *ci = C + i * ldc;
            for (size_t j = 0; j < N; j++) ci[j] = 0.0;
        }
    } else if (beta != 1.0) {
        for (size_t i = 0; i < M; i++) {
            double *ci = C + i * ldc;
            for (size_t j = 0; j < N; j++) ci[j] *= beta;
        }
    }
    if (K == 0) return;

    if (!trans_a && !trans_b) {
        for (size_t ii = 0; ii < M; ii += KT_GEMM_TILE) {
            size_t imax = ii + KT_GEMM_TILE < M ? ii + KT_GEMM_TILE : M;
            for (size_t kk = 0; kk < K; kk += KT_GEMM_TILE) {
                size_t kmax = kk + KT_GEMM_TILE < K ? kk + KT_GEMM_TILE : K;
                for (size_t jj = 0; jj < N; jj += KT_GEMM_TILE) {
                    size_t jmax = jj + KT_GEMM_TILE < N ? jj + KT_GEMM_TILE : N;
                    for (size_t i = ii; i < imax; i++) {
                        double *ci = C + i * ldc;
                        const double *ai = A + i * lda;
                        for (size_t k = kk; k < kmax; k++) {
                            double aik = ai[k];
                            const double *bk = B + k * ldb;
                            for (size_t j = jj; j < jmax; j++) {
                                ci[j] += aik * bk[j];
                            }
                        }
                    }
                }
            }
        }
    } else if (trans_a && !trans_b) {
        for (size_t kk = 0; kk < K; kk += KT_GEMM_TILE) {
            size_t kmax = kk + KT_GEMM_TILE < K ? kk + KT_GEMM_TILE : K;
            for (size_t ii = 0; ii < M; ii += KT_GEMM_TILE) {
                size_t imax = ii + KT_GEMM_TILE < M ? ii + KT_GEMM_TILE : M;
                for (size_t jj = 0; jj < N; jj += KT_GEMM_TILE) {
                    size_t jmax = jj + KT_GEMM_TILE < N ? jj + KT_GEMM_TILE : N;
                    for (size_t k = kk; k < kmax; k++) {
                        const double *ak = A + k * lda;
                        const double *bk = B + k * ldb;
                        for (size_t i = ii; i < imax; i++) {
                            double aki = ak[i];
                            double *ci = C + i * ldc;
                            for (size_t j = jj; j < jmax; j++) {
                                ci[j] += aki * bk[j];
                            }
                        }
                    }
                }
            }
        }
    } else if (!trans_a && trans_b) {
        for (size_t ii = 0; ii < M; ii += KT_GEMM_TILE) {
            size_t imax = ii + KT_GEMM_TILE < M ? ii + KT_GEMM_TILE : M;
            for (size_t jj = 0; jj < N; jj += KT_GEMM_TILE) {
                size_t jmax = jj + KT_GEMM_TILE < N ? jj + KT_GEMM_TILE : N;
                for (size_t kk = 0; kk < K; kk += KT_GEMM_TILE) {
                    size_t kmax = kk + KT_GEMM_TILE < K ? kk + KT_GEMM_TILE : K;
                    for (size_t i = ii; i < imax; i++) {
                        const double *ai = A + i * lda;
                        double *ci = C + i * ldc;
                        for (size_t j = jj; j < jmax; j++) {
                            const double *bj = B + j * ldb;
                            double acc = ci[j];
                            for (size_t k = kk; k < kmax; k++) {
                                acc += ai[k] * bj[k];
                            }
                            ci[j] = acc;
                        }
                    }
                }
            }
        }
    } else {
        for (size_t i = 0; i < M; i++) {
            double *ci = C + i * ldc;
            for (size_t j = 0; j < N; j++) {
                double acc = ci[j];
                const double *bj = B + j * ldb;
                for (size_t k = 0; k < K; k++) {
                    acc += A[k * lda + i] * bj[k];
                }
                ci[j] = acc;
            }
        }
    }
}

static void gemm_ref_f32(int trans_a, int trans_b, size_t M, size_t N, size_t K,
                         const float *A, size_t lda,
                         const float *B, size_t ldb,
                         float beta, float *C, size_t ldc) {
    if (M == 0 || N == 0) return;
    if (beta == 0.0f) {
        for (size_t i = 0; i < M; i++) {
            float *ci = C + i * ldc;
            for (size_t j = 0; j < N; j++) ci[j] = 0.0f;
        }
    } else if (beta != 1.0f) {
        for (size_t i = 0; i < M; i++) {
            float *ci = C + i * ldc;
            for (size_t j = 0; j < N; j++) ci[j] *= beta;
        }
    }
    if (K == 0) return;

    if (!trans_a && !trans_b) {
        for (size_t ii = 0; ii < M; ii += KT_GEMM_TILE) {
            size_t imax = ii + KT_GEMM_TILE < M ? ii + KT_GEMM_TILE : M;
            for (size_t kk = 0; kk < K; kk += KT_GEMM_TILE) {
                size_t kmax = kk + KT_GEMM_TILE < K ? kk + KT_GEMM_TILE : K;
                for (size_t jj = 0; jj < N; jj += KT_GEMM_TILE) {
                    size_t jmax = jj + KT_GEMM_TILE < N ? jj + KT_GEMM_TILE : N;
                    for (size_t i = ii; i < imax; i++) {
                        float *ci = C + i * ldc;
                        const float *ai = A + i * lda;
                        for (size_t k = kk; k < kmax; k++) {
                            float aik = ai[k];
                            const float *bk = B + k * ldb;
                            for (size_t j = jj; j < jmax; j++) {
                                ci[j] += aik * bk[j];
                            }
                        }
                    }
                }
            }
        }
    } else if (trans_a && !trans_b) {
        for (size_t kk = 0; kk < K; kk += KT_GEMM_TILE) {
            size_t kmax = kk + KT_GEMM_TILE < K ? kk + KT_GEMM_TILE : K;
            for (size_t ii = 0; ii < M; ii += KT_GEMM_TILE) {
                size_t imax = ii + KT_GEMM_TILE < M ? ii + KT_GEMM_TILE : M;
                for (size_t jj = 0; jj < N; jj += KT_GEMM_TILE) {
                    size_t jmax = jj + KT_GEMM_TILE < N ? jj + KT_GEMM_TILE : N;
                    for (size_t k = kk; k < kmax; k++) {
                        const float *ak = A + k * lda;
                        const float *bk = B + k * ldb;
                        for (size_t i = ii; i < imax; i++) {
                            float aki = ak[i];
                            float *ci = C + i * ldc;
                            for (size_t j = jj; j < jmax; j++) {
                                ci[j] += aki * bk[j];
                            }
                        }
                    }
                }
            }
        }
    } else if (!trans_a && trans_b) {
        for (size_t ii = 0; ii < M; ii += KT_GEMM_TILE) {
            size_t imax = ii + KT_GEMM_TILE < M ? ii + KT_GEMM_TILE : M;
            for (size_t jj = 0; jj < N; jj += KT_GEMM_TILE) {
                size_t jmax = jj + KT_GEMM_TILE < N ? jj + KT_GEMM_TILE : N;
                for (size_t kk = 0; kk < K; kk += KT_GEMM_TILE) {
                    size_t kmax = kk + KT_GEMM_TILE < K ? kk + KT_GEMM_TILE : K;
                    for (size_t i = ii; i < imax; i++) {
                        const float *ai = A + i * lda;
                        float *ci = C + i * ldc;
                        for (size_t j = jj; j < jmax; j++) {
                            const float *bj = B + j * ldb;
                            float acc = ci[j];
                            for (size_t k = kk; k < kmax; k++) {
                                acc += ai[k] * bj[k];
                            }
                            ci[j] = acc;
                        }
                    }
                }
            }
        }
    } else {
        for (size_t i = 0; i < M; i++) {
            float *ci = C + i * ldc;
            for (size_t j = 0; j < N; j++) {
                float acc = ci[j];
                const float *bj = B + j * ldb;
                for (size_t k = 0; k < K; k++) {
                    acc += A[k * lda + i] * bj[k];
                }
                ci[j] = acc;
            }
        }
    }
}

static void gemm_dispatch_f64(int trans_a, int trans_b, size_t M, size_t N, size_t K,
                              const double *A, size_t lda,
                              const double *B, size_t ldb,
                              double beta, double *C, size_t ldc) {
    /* CRITICAL size-0 guard: never pass 0 dims or 0 leading dims to CBLAS. */
    if (M == 0 || N == 0 || K == 0) {
        gemm_ref_f64(trans_a, trans_b, M, N, K, A, lda, B, ldb, beta, C, ldc);
        return;
    }
#if (defined(__APPLE__) && defined(KT_USE_ACCELERATE)) || defined(KT_USE_OPENBLAS)
    KtNumBackend be = kt_tensor_get_backend();
    if (be != KT_BACKEND_REFERENCE &&
        M <= (size_t)INT_MAX && N <= (size_t)INT_MAX && K <= (size_t)INT_MAX &&
        lda <= (size_t)INT_MAX && ldb <= (size_t)INT_MAX && ldc <= (size_t)INT_MAX) {
        cblas_dgemm(CblasRowMajor,
                    trans_a ? CblasTrans : CblasNoTrans,
                    trans_b ? CblasTrans : CblasNoTrans,
                    (int)M, (int)N, (int)K,
                    1.0, A, (int)lda,
                    B, (int)ldb,
                    beta, C, (int)ldc);
        return;
    }
#endif
    gemm_ref_f64(trans_a, trans_b, M, N, K, A, lda, B, ldb, beta, C, ldc);
}

static void gemm_dispatch_f32(int trans_a, int trans_b, size_t M, size_t N, size_t K,
                              const float *A, size_t lda,
                              const float *B, size_t ldb,
                              float beta, float *C, size_t ldc) {
    /* CRITICAL size-0 guard: never pass 0 dims or 0 leading dims to CBLAS. */
    if (M == 0 || N == 0 || K == 0) {
        gemm_ref_f32(trans_a, trans_b, M, N, K, A, lda, B, ldb, beta, C, ldc);
        return;
    }
#if (defined(__APPLE__) && defined(KT_USE_ACCELERATE)) || defined(KT_USE_OPENBLAS)
    KtNumBackend be = kt_tensor_get_backend();
    if (be != KT_BACKEND_REFERENCE &&
        M <= (size_t)INT_MAX && N <= (size_t)INT_MAX && K <= (size_t)INT_MAX &&
        lda <= (size_t)INT_MAX && ldb <= (size_t)INT_MAX && ldc <= (size_t)INT_MAX) {
        cblas_sgemm(CblasRowMajor,
                    trans_a ? CblasTrans : CblasNoTrans,
                    trans_b ? CblasTrans : CblasNoTrans,
                    (int)M, (int)N, (int)K,
                    1.0f, A, (int)lda,
                    B, (int)ldb,
                    beta, C, (int)ldc);
        return;
    }
#endif
    gemm_ref_f32(trans_a, trans_b, M, N, K, A, lda, B, ldb, beta, C, ldc);
}

static void matmul_2d_raw(KtCtx *c, uint16_t dtype, size_t M, size_t K, size_t N,
                          const unsigned char *pa, const unsigned char *pb, unsigned char *pc) {
    if (M == 0 || N == 0 || K == 0) {
        if (M > 0 && N > 0) memset(pc, 0, M * N * kt_dtype_size(dtype));
        return;
    }
    if (dtype == KT_DTYPE_F64) {
        gemm_dispatch_f64(0, 0, M, N, K, (const double *)pa, K, (const double *)pb, N, 0.0, (double *)pc, N);
    } else if (dtype == KT_DTYPE_F32) {
        gemm_dispatch_f32(0, 0, M, N, K, (const float *)pa, K, (const float *)pb, N, 0.0f, (float *)pc, N);
    } else if (dtype == KT_DTYPE_BF16 || dtype == KT_DTYPE_F16) {
        size_t mk = checked_mul_sz(c, M, K);
        size_t kn = checked_mul_sz(c, K, N);
        size_t mn = checked_mul_sz(c, M, N);
        KtStorage *sa = kt_storage_new_tensor(c, KT_DTYPE_F64, NULL, checked_mul_sz(c, mk, sizeof(double)));
        KtStorage *sb = kt_storage_new_tensor(c, KT_DTYPE_F64, NULL, checked_mul_sz(c, kn, sizeof(double)));
        KtStorage *sc = kt_storage_new_tensor(c, KT_DTYPE_F64, NULL, checked_mul_sz(c, mn, sizeof(double)));
        double *da = (double *)sa->data;
        double *db = (double *)sb->data;
        double *dc = (double *)sc->data;
        const uint16_t *ua = (const uint16_t *)pa;
        const uint16_t *ub = (const uint16_t *)pb;
        uint16_t *uc = (uint16_t *)pc;
        if (dtype == KT_DTYPE_BF16) {
            for (size_t i = 0; i < mk; i++) da[i] = (double)kt_bf16_to_f32(ua[i]);
            for (size_t i = 0; i < kn; i++) db[i] = (double)kt_bf16_to_f32(ub[i]);
            gemm_dispatch_f64(0, 0, M, N, K, da, K, db, N, 0.0, dc, N);
            for (size_t i = 0; i < mn; i++) uc[i] = kt_f32_to_bf16(rt_f64_to_f32_round_odd(dc[i]));
        } else {
            for (size_t i = 0; i < mk; i++) da[i] = (double)kt_f16_to_f32(ua[i]);
            for (size_t i = 0; i < kn; i++) db[i] = (double)kt_f16_to_f32(ub[i]);
            gemm_dispatch_f64(0, 0, M, N, K, da, K, db, N, 0.0, dc, N);
            for (size_t i = 0; i < mn; i++) uc[i] = kt_f32_to_f16(rt_f64_to_f32_round_odd(dc[i]));
        }
        kt_drop(c, &sc->h);
        kt_drop(c, &sb->h);
        kt_drop(c, &sa->h);
    } else if (dtype == KT_DTYPE_I64) {
        const int64_t *ia = (const int64_t *)pa;
        const int64_t *ib = (const int64_t *)pb;
        int64_t *ic = (int64_t *)pc;
        for (size_t i = 0; i < M; i++) {
            for (size_t j = 0; j < N; j++) {
                int64_t acc = 0;
                for (size_t k = 0; k < K; k++) {
                    acc = kt_i64_add(c, acc, kt_i64_mul(c, ia[i * K + k], ib[k * N + j]));
                }
                ic[i * N + j] = acc;
            }
        }
    } else if (dtype == KT_DTYPE_I32) {
        const int32_t *ia = (const int32_t *)pa;
        const int32_t *ib = (const int32_t *)pb;
        int32_t *ic = (int32_t *)pc;
        for (size_t i = 0; i < M; i++) {
            for (size_t j = 0; j < N; j++) {
                int32_t acc = 0;
                for (size_t k = 0; k < K; k++) {
                    acc = kt_i32_add(c, acc, kt_i32_mul(c, ia[i * K + k], ib[k * N + j]));
                }
                ic[i * N + j] = acc;
            }
        }
    } else {
        kt_trap(c, KT_ERR_INVALID, 0, "matmul unsupported dtype");
    }
}

KtTensor *kt_tensor_matmul(KtCtx *c, const KtTensor *a, const KtTensor *b) {
    check_tensor(c, a);
    check_tensor(c, b);
    uint16_t dtype = a->storage->dtype;
    if (dtype != b->storage->dtype || !dtype_is_numeric(dtype))
        kt_trap(c, KT_ERR_INVALID, 0, "matmul dtype mismatch");
    if (a->ndim != 2u || b->ndim != 2u)
        kt_trap(c, KT_ERR_INVALID, 0, "matmul requires 2D tensors");
    const int64_t *da = kt_tensor_dims(a);
    const int64_t *db = kt_tensor_dims(b);
    if (da[1] != db[0]) kt_trap(c, KT_ERR_INVALID, 0, "matmul inner dim mismatch");
    int64_t out_dims[2] = { da[0], db[1] };
    if (da[0] == 0 || da[1] == 0 || db[1] == 0) {
        return kt_tensor_zeros(c, dtype, 2u, out_dims);
    }
    KtTensor *ca = kt_tensor_contiguous(c, a);
    KtTensor *cb = kt_tensor_contiguous(c, b);
    KtTensor *out = kt_tensor_zeros(c, dtype, 2u, out_dims);
    matmul_2d_raw(c, dtype, (size_t)da[0], (size_t)da[1], (size_t)db[1],
                  (const unsigned char *)ca->storage->data,
                  (const unsigned char *)cb->storage->data,
                  (unsigned char *)out->storage->data);
    kt_drop(c, &cb->h);
    kt_drop(c, &ca->h);
    return out;
}

static void copy_matrix_slice(const KtTensor *t, const int64_t *batch_coord,
                              uint32_t batch_ndim, const int64_t *batch_strides,
                              size_t rows, size_t cols, unsigned char *dst) {
    size_t elem = kt_dtype_size(t->storage->dtype);
    const unsigned char *base = tensor_base_const(t);
    const int64_t *ts = kt_tensor_strides(t);
    ptrdiff_t boff = coord_byte_offset(batch_ndim, batch_strides, batch_coord, elem);
    ptrdiff_t rstep = (ptrdiff_t)ts[t->ndim - 2u] * (ptrdiff_t)elem;
    ptrdiff_t cstep = (ptrdiff_t)ts[t->ndim - 1u] * (ptrdiff_t)elem;
    const unsigned char *mbase = base + boff;
    if (cstep == (ptrdiff_t)elem && rstep == (ptrdiff_t)(cols * elem)) {
        memcpy(dst, mbase, rows * cols * elem);
        return;
    }
    for (size_t r = 0; r < rows; r++) {
        const unsigned char *rp = mbase + (ptrdiff_t)r * rstep;
        unsigned char *dp = dst + r * cols * elem;
        if (cstep == (ptrdiff_t)elem) {
            memcpy(dp, rp, cols * elem);
        } else {
            for (size_t col = 0; col < cols; col++) {
                memcpy(dp + col * elem, rp + (ptrdiff_t)col * cstep, elem);
            }
        }
    }
}

KtTensor *kt_tensor_bmm(KtCtx *c, const KtTensor *a, const KtTensor *b) {
    check_tensor(c, a);
    check_tensor(c, b);
    uint16_t dtype = a->storage->dtype;
    if (dtype != b->storage->dtype || !dtype_is_numeric(dtype))
        kt_trap(c, KT_ERR_INVALID, 0, "bmm dtype mismatch");
    if (a->ndim < 2u || b->ndim < 2u)
        kt_trap(c, KT_ERR_INVALID, 0, "bmm requires rank >= 2");
    if (a->ndim == 2u && b->ndim == 2u) return kt_tensor_matmul(c, a, b);

    const int64_t *da = kt_tensor_dims(a);
    const int64_t *db = kt_tensor_dims(b);
    int64_t M = da[a->ndim - 2u], K = da[a->ndim - 1u];
    int64_t Kb = db[b->ndim - 2u], N = db[b->ndim - 1u];
    if (K != Kb) kt_trap(c, KT_ERR_INVALID, 0, "bmm inner dim mismatch");

    uint32_t ba_n = a->ndim - 2u, bb_n = b->ndim - 2u;
    int64_t out_dims[KT_TENSOR_MAX_NDIM];
    uint32_t batch_ndim = broadcast_shapes2(c, ba_n, da, bb_n, db, out_dims);
    if (batch_ndim + 2u > KT_TENSOR_MAX_NDIM)
        kt_trap(c, KT_ERR_INVALID, 0, "bmm output rank exceeds max");
    out_dims[batch_ndim] = M;
    out_dims[batch_ndim + 1u] = N;
    uint32_t out_ndim = batch_ndim + 2u;

    KtTensor *out = kt_tensor_zeros(c, dtype, out_ndim, out_dims);
    uint64_t out_numel = kt_tensor_numel(out);
    if (out_numel == 0u || K == 0) return out;

    /* Batch strides aligned to batch_ndim */
    int64_t sa_b[KT_TENSOR_MAX_NDIM] = {0}, sb_b[KT_TENSOR_MAX_NDIM] = {0};
    const int64_t *sa = kt_tensor_strides(a);
    const int64_t *sb = kt_tensor_strides(b);
    uint32_t la = batch_ndim - ba_n, lb = batch_ndim - bb_n;
    for (uint32_t i = 0; i < ba_n; i++) sa_b[la + i] = (da[i] == 1) ? 0 : sa[i];
    for (uint32_t i = 0; i < bb_n; i++) sb_b[lb + i] = (db[i] == 1) ? 0 : sb[i];

    size_t elem = kt_dtype_size(dtype);
    size_t a_mat_bytes = checked_mul_sz(c, checked_mul_sz(c, (size_t)M, (size_t)K), elem);
    size_t b_mat_bytes = checked_mul_sz(c, checked_mul_sz(c, (size_t)K, (size_t)N), elem);
    size_t c_mat_bytes = checked_mul_sz(c, checked_mul_sz(c, (size_t)M, (size_t)N), elem);
    KtStorage *tmp_a = kt_storage_new_tensor(c, dtype, NULL, a_mat_bytes);
    KtStorage *tmp_b = kt_storage_new_tensor(c, dtype, NULL, b_mat_bytes);

    unsigned char *out_data = (unsigned char *)out->storage->data;
    int64_t bcoord[KT_TENSOR_MAX_NDIM] = {0};
    size_t batch_idx = 0;
    do {
        copy_matrix_slice(a, bcoord, batch_ndim, sa_b, (size_t)M, (size_t)K, (unsigned char *)tmp_a->data);
        copy_matrix_slice(b, bcoord, batch_ndim, sb_b, (size_t)K, (size_t)N, (unsigned char *)tmp_b->data);
        matmul_2d_raw(c, dtype, (size_t)M, (size_t)K, (size_t)N,
                      (const unsigned char *)tmp_a->data,
                      (const unsigned char *)tmp_b->data,
                      out_data + batch_idx * c_mat_bytes);
        batch_idx++;
    } while (coord_next(batch_ndim, out_dims, bcoord));

    kt_drop(c, &tmp_b->h);
    kt_drop(c, &tmp_a->h);
    return out;
}

KtTensor *kt_tensor_dot(KtCtx *c, const KtTensor *a, const KtTensor *b) {
    check_tensor(c, a);
    check_tensor(c, b);
    uint16_t dtype = a->storage->dtype;
    if (dtype != b->storage->dtype || !dtype_is_numeric(dtype))
        kt_trap(c, KT_ERR_INVALID, 0, "dot dtype mismatch");
    if (a->ndim != 1u || b->ndim != 1u)
        kt_trap(c, KT_ERR_INVALID, 0, "dot requires 1D tensors");
    int64_t n = kt_tensor_dims(a)[0];
    if (n != kt_tensor_dims(b)[0]) kt_trap(c, KT_ERR_INVALID, 0, "dot length mismatch");
    KtTensor *out = kt_tensor_zeros(c, dtype, 0u, NULL);
    if (n == 0) return out;

    size_t elem = kt_dtype_size(dtype);
    const unsigned char *ba = tensor_base_const(a);
    const unsigned char *bb = tensor_base_const(b);
    ptrdiff_t sa = (ptrdiff_t)kt_tensor_strides(a)[0] * (ptrdiff_t)elem;
    ptrdiff_t sb = (ptrdiff_t)kt_tensor_strides(b)[0] * (ptrdiff_t)elem;
    unsigned char *dst = (unsigned char *)out->storage->data;

    if (dtype == KT_DTYPE_F64) {
        double acc = 0.0;
        for (int64_t i = 0; i < n; i++) {
            double xa, xb;
            memcpy(&xa, ba + (ptrdiff_t)i * sa, sizeof xa);
            memcpy(&xb, bb + (ptrdiff_t)i * sb, sizeof xb);
            acc += xa * xb;
        }
        memcpy(dst, &acc, sizeof acc);
    } else if (dtype == KT_DTYPE_F32 || dtype == KT_DTYPE_BF16 || dtype == KT_DTYPE_F16) {
        double acc = 0.0;
        for (int64_t i = 0; i < n; i++) {
            acc += elem_read_f64(dtype, ba + (ptrdiff_t)i * sa) *
                   elem_read_f64(dtype, bb + (ptrdiff_t)i * sb);
        }
        elem_write_f64(dtype, dst, acc);
    } else if (dtype == KT_DTYPE_I64) {
        int64_t acc = 0;
        for (int64_t i = 0; i < n; i++) {
            int64_t xa, xb;
            memcpy(&xa, ba + (ptrdiff_t)i * sa, sizeof xa);
            memcpy(&xb, bb + (ptrdiff_t)i * sb, sizeof xb);
            acc = kt_i64_add(c, acc, kt_i64_mul(c, xa, xb));
        }
        memcpy(dst, &acc, sizeof acc);
    } else {
        int32_t acc = 0;
        for (int64_t i = 0; i < n; i++) {
            int32_t xa, xb;
            memcpy(&xa, ba + (ptrdiff_t)i * sa, sizeof xa);
            memcpy(&xb, bb + (ptrdiff_t)i * sb, sizeof xb);
            acc = kt_i32_add(c, acc, kt_i32_mul(c, xa, xb));
        }
        memcpy(dst, &acc, sizeof acc);
    }
    return out;
}

KtTensor *kt_tensor_contract(KtCtx *c, const KtTensor *a, const KtTensor *b,
                             uint32_t naxes, const uint32_t *axes_a, const uint32_t *axes_b) {
    check_tensor(c, a);
    check_tensor(c, b);
    uint16_t dtype = a->storage->dtype;
    if (dtype != b->storage->dtype || !dtype_is_numeric(dtype))
        kt_trap(c, KT_ERR_INVALID, 0, "contract dtype mismatch");
    if (naxes > a->ndim || naxes > b->ndim || (naxes > 0 && (!axes_a || !axes_b)))
        kt_trap(c, KT_ERR_INVALID, 0, "contract invalid axes");

    const int64_t *da = kt_tensor_dims(a);
    const int64_t *db = kt_tensor_dims(b);
    uint8_t used_a[KT_TENSOR_MAX_NDIM] = {0}, used_b[KT_TENSOR_MAX_NDIM] = {0};
    uint64_t K = 1u;
    for (uint32_t i = 0; i < naxes; i++) {
        uint32_t aa = axes_a[i], ab = axes_b[i];
        if (aa >= a->ndim || ab >= b->ndim || used_a[aa] || used_b[ab])
            kt_trap(c, KT_ERR_INVALID, 0, "contract duplicate or OOB axis");
        if (da[aa] != db[ab]) kt_trap(c, KT_ERR_INVALID, 0, "contract dim mismatch");
        used_a[aa] = 1u; used_b[ab] = 1u;
        K = checked_mul_u64(c, K, (uint64_t)da[aa]);
    }

    uint32_t perm_a[KT_TENSOR_MAX_NDIM], perm_b[KT_TENSOR_MAX_NDIM];
    int64_t out_dims[KT_TENSOR_MAX_NDIM];
    uint32_t out_ndim = 0, pa = 0, pb = 0;
    uint64_t M = 1u, N = 1u;

    for (uint32_t i = 0; i < a->ndim; i++) {
        if (!used_a[i]) {
            perm_a[pa++] = i;
            if (out_ndim >= KT_TENSOR_MAX_NDIM) kt_trap(c, KT_ERR_INVALID, 0, "contract rank overflow");
            out_dims[out_ndim++] = da[i];
            M = checked_mul_u64(c, M, (uint64_t)da[i]);
        }
    }
    for (uint32_t i = 0; i < naxes; i++) perm_a[pa++] = axes_a[i];

    for (uint32_t i = 0; i < naxes; i++) perm_b[pb++] = axes_b[i];
    for (uint32_t i = 0; i < b->ndim; i++) {
        if (!used_b[i]) {
            perm_b[pb++] = i;
            if (out_ndim >= KT_TENSOR_MAX_NDIM) kt_trap(c, KT_ERR_INVALID, 0, "contract rank overflow");
            out_dims[out_ndim++] = db[i];
            N = checked_mul_u64(c, N, (uint64_t)db[i]);
        }
    }

    if (M == 0u || N == 0u || K == 0u) return kt_tensor_zeros(c, dtype, out_ndim, out_dims);
    if (M > (uint64_t)INT64_MAX || N > (uint64_t)INT64_MAX || K > (uint64_t)INT64_MAX)
        kt_trap(c, KT_ERR_OVERFLOW, 0, "contract size overflow");

    KtTensor *ta = kt_tensor_view_permute(c, a, perm_a);
    KtTensor *tb = kt_tensor_view_permute(c, b, perm_b);
    int64_t shape_a2[2] = { (int64_t)M, (int64_t)K };
    int64_t shape_b2[2] = { (int64_t)K, (int64_t)N };
    KtTensor *ra = kt_tensor_reshape(c, ta, 2u, shape_a2);
    KtTensor *rb = kt_tensor_reshape(c, tb, 2u, shape_b2);
    KtTensor *mm = kt_tensor_matmul(c, ra, rb);
    KtTensor *res = kt_tensor_reshape(c, mm, out_ndim, out_dims);
    kt_drop(c, &mm->h);
    kt_drop(c, &rb->h);
    kt_drop(c, &ra->h);
    kt_drop(c, &tb->h);
    kt_drop(c, &ta->h);
    return res;
}

/* =========================================================================
 * 10. Conv2D (NCHW) + Native AD Gradients (im2col/col2im + GEMM)
 * ========================================================================= */

static void conv2d_check_params(KtCtx *c, int64_t H, int64_t W, int64_t KH, int64_t KW,
                                int64_t sh, int64_t sw, int64_t ph, int64_t pw,
                                int64_t *out_H, int64_t *out_W) {
    if (sh <= 0 || sw <= 0 || ph < 0 || pw < 0 || KH <= 0 || KW <= 0)
        kt_trap(c, KT_ERR_INVALID, 0, "invalid conv2d stride/pad/kernel");
    int64_t eff_h = kt_i64_add(c, H, kt_i64_mul(c, 2, ph));
    int64_t eff_w = kt_i64_add(c, W, kt_i64_mul(c, 2, pw));
    if (eff_h < KH || eff_w < KW)
        kt_trap(c, KT_ERR_INVALID, 0, "conv2d kernel larger than padded input");
    *out_H = (eff_h - KH) / sh + 1;
    *out_W = (eff_w - KW) / sw + 1;
}

static void im2col_f64(const double *in, int64_t C_in, int64_t H, int64_t W,
                       int64_t KH, int64_t KW, int64_t sh, int64_t sw, int64_t ph, int64_t pw,
                       int64_t H_out, int64_t W_out, double *col) {
    size_t P = (size_t)H_out * (size_t)W_out;
    size_t row = 0;
    for (int64_t ci = 0; ci < C_in; ci++) {
        const double *in_c = in + (size_t)ci * (size_t)H * (size_t)W;
        for (int64_t kh = 0; kh < KH; kh++) {
            for (int64_t kw = 0; kw < KW; kw++) {
                double *col_r = col + row * P;
                size_t p = 0;
                for (int64_t oh = 0; oh < H_out; oh++) {
                    int64_t ih = oh * sh - ph + kh;
                    if (ih < 0 || ih >= H) {
                        for (int64_t ow = 0; ow < W_out; ow++) col_r[p++] = 0.0;
                    } else {
                        const double *in_row = in_c + (size_t)ih * (size_t)W;
                        for (int64_t ow = 0; ow < W_out; ow++) {
                            int64_t iw = ow * sw - pw + kw;
                            col_r[p++] = (iw >= 0 && iw < W) ? in_row[iw] : 0.0;
                        }
                    }
                }
                row++;
            }
        }
    }
}

static void im2col_f32(const float *in, int64_t C_in, int64_t H, int64_t W,
                       int64_t KH, int64_t KW, int64_t sh, int64_t sw, int64_t ph, int64_t pw,
                       int64_t H_out, int64_t W_out, float *col) {
    size_t P = (size_t)H_out * (size_t)W_out;
    size_t row = 0;
    for (int64_t ci = 0; ci < C_in; ci++) {
        const float *in_c = in + (size_t)ci * (size_t)H * (size_t)W;
        for (int64_t kh = 0; kh < KH; kh++) {
            for (int64_t kw = 0; kw < KW; kw++) {
                float *col_r = col + row * P;
                size_t p = 0;
                for (int64_t oh = 0; oh < H_out; oh++) {
                    int64_t ih = oh * sh - ph + kh;
                    if (ih < 0 || ih >= H) {
                        for (int64_t ow = 0; ow < W_out; ow++) col_r[p++] = 0.0f;
                    } else {
                        const float *in_row = in_c + (size_t)ih * (size_t)W;
                        for (int64_t ow = 0; ow < W_out; ow++) {
                            int64_t iw = ow * sw - pw + kw;
                            col_r[p++] = (iw >= 0 && iw < W) ? in_row[iw] : 0.0f;
                        }
                    }
                }
                row++;
            }
        }
    }
}

static void col2im_f64(const double *col, int64_t C_in, int64_t H, int64_t W,
                       int64_t KH, int64_t KW, int64_t sh, int64_t sw, int64_t ph, int64_t pw,
                       int64_t H_out, int64_t W_out, double *in_grad) {
    size_t P = (size_t)H_out * (size_t)W_out;
    size_t row = 0;
    for (int64_t ci = 0; ci < C_in; ci++) {
        double *g_c = in_grad + (size_t)ci * (size_t)H * (size_t)W;
        for (int64_t kh = 0; kh < KH; kh++) {
            for (int64_t kw = 0; kw < KW; kw++) {
                const double *col_r = col + row * P;
                size_t p = 0;
                for (int64_t oh = 0; oh < H_out; oh++) {
                    int64_t ih = oh * sh - ph + kh;
                    if (ih < 0 || ih >= H) {
                        p += (size_t)W_out;
                    } else {
                        double *g_row = g_c + (size_t)ih * (size_t)W;
                        for (int64_t ow = 0; ow < W_out; ow++) {
                            int64_t iw = ow * sw - pw + kw;
                            if (iw >= 0 && iw < W) g_row[iw] += col_r[p];
                            p++;
                        }
                    }
                }
                row++;
            }
        }
    }
}

static void col2im_f32(const float *col, int64_t C_in, int64_t H, int64_t W,
                       int64_t KH, int64_t KW, int64_t sh, int64_t sw, int64_t ph, int64_t pw,
                       int64_t H_out, int64_t W_out, float *in_grad) {
    size_t P = (size_t)H_out * (size_t)W_out;
    size_t row = 0;
    for (int64_t ci = 0; ci < C_in; ci++) {
        float *g_c = in_grad + (size_t)ci * (size_t)H * (size_t)W;
        for (int64_t kh = 0; kh < KH; kh++) {
            for (int64_t kw = 0; kw < KW; kw++) {
                const float *col_r = col + row * P;
                size_t p = 0;
                for (int64_t oh = 0; oh < H_out; oh++) {
                    int64_t ih = oh * sh - ph + kh;
                    if (ih < 0 || ih >= H) {
                        p += (size_t)W_out;
                    } else {
                        float *g_row = g_c + (size_t)ih * (size_t)W;
                        for (int64_t ow = 0; ow < W_out; ow++) {
                            int64_t iw = ow * sw - pw + kw;
                            if (iw >= 0 && iw < W) g_row[iw] += col_r[p];
                            p++;
                        }
                    }
                }
                row++;
            }
        }
    }
}

KtTensor *kt_tensor_conv2d(KtCtx *c, const KtTensor *input, const KtTensor *weight,
                           const KtTensor *bias,
                           int64_t stride_h, int64_t stride_w, int64_t pad_h, int64_t pad_w) {
    check_tensor(c, input);
    check_tensor(c, weight);
    uint16_t dtype = input->storage->dtype;
    if (!kt_tensor_dtype_is_float(dtype) || weight->storage->dtype != dtype)
        kt_trap(c, KT_ERR_INVALID, 0, "conv2d requires matching float dtypes");
    if (input->ndim != 4u || weight->ndim != 4u)
        kt_trap(c, KT_ERR_INVALID, 0, "conv2d requires 4D NCHW input and weight");
    const int64_t *id = kt_tensor_dims(input);
    const int64_t *wd = kt_tensor_dims(weight);
    int64_t N = id[0], C_in = id[1], H = id[2], W = id[3];
    int64_t C_out = wd[0], KH = wd[2], KW = wd[3];
    if (wd[1] != C_in) kt_trap(c, KT_ERR_INVALID, 0, "conv2d C_in mismatch");
    if (bias) {
        check_tensor(c, bias);
        if (bias->storage->dtype != dtype || bias->ndim != 1u || kt_tensor_dims(bias)[0] != C_out)
            kt_trap(c, KT_ERR_INVALID, 0, "conv2d bias mismatch");
    }
    int64_t H_out = 0, W_out = 0;
    conv2d_check_params(c, H, W, KH, KW, stride_h, stride_w, pad_h, pad_w, &H_out, &W_out);
    int64_t out_dims[4] = { N, C_out, H_out, W_out };
    if (N == 0 || C_out == 0 || H_out == 0 || W_out == 0) {
        return kt_tensor_zeros(c, dtype, 4u, out_dims);
    }

    uint16_t work_dtype = (dtype == KT_DTYPE_F64) ? KT_DTYPE_F64 : KT_DTYPE_F32;
    KtTensor *ci = (dtype == work_dtype) ? kt_tensor_contiguous(c, input) : kt_tensor_cast(c, input, work_dtype);
    KtTensor *cw = (dtype == work_dtype) ? kt_tensor_contiguous(c, weight) : kt_tensor_cast(c, weight, work_dtype);
    KtTensor *cb = bias ? ((dtype == work_dtype) ? kt_tensor_contiguous(c, bias) : kt_tensor_cast(c, bias, work_dtype)) : NULL;
    KtTensor *wout = kt_tensor_zeros(c, work_dtype, 4u, out_dims);

    size_t K = checked_mul_sz(c, checked_mul_sz(c, (size_t)C_in, (size_t)KH), (size_t)KW);
    size_t P = checked_mul_sz(c, (size_t)H_out, (size_t)W_out);
    size_t in_sample = checked_mul_sz(c, checked_mul_sz(c, (size_t)C_in, (size_t)H), (size_t)W);
    size_t out_sample = checked_mul_sz(c, (size_t)C_out, P);
    KtStorage *col_buf = (K > 0) ? kt_storage_new_tensor(c, work_dtype, NULL,
                                                         checked_mul_sz(c, checked_mul_sz(c, K, P), kt_dtype_size(work_dtype)))
                                 : NULL;

    if (work_dtype == KT_DTYPE_F64) {
        const double *in_p = (const double *)ci->storage->data;
        const double *w_p = (const double *)cw->storage->data;
        const double *b_p = cb ? (const double *)cb->storage->data : NULL;
        double *out_p = (double *)wout->storage->data;
        double *col_p = col_buf ? (double *)col_buf->data : NULL;
        for (int64_t n = 0; n < N; n++) {
            double *yn = out_p + (size_t)n * out_sample;
            if (K > 0) {
                im2col_f64(in_p + (size_t)n * in_sample, C_in, H, W, KH, KW,
                           stride_h, stride_w, pad_h, pad_w, H_out, W_out, col_p);
                gemm_dispatch_f64(0, 0, (size_t)C_out, P, K, w_p, K, col_p, P, 0.0, yn, P);
            }
            if (b_p) {
                for (int64_t co = 0; co < C_out; co++) {
                    double bv = b_p[co];
                    double *yc = yn + (size_t)co * P;
                    for (size_t p = 0; p < P; p++) yc[p] += bv;
                }
            }
        }
    } else {
        const float *in_p = (const float *)ci->storage->data;
        const float *w_p = (const float *)cw->storage->data;
        const float *b_p = cb ? (const float *)cb->storage->data : NULL;
        float *out_p = (float *)wout->storage->data;
        float *col_p = col_buf ? (float *)col_buf->data : NULL;
        for (int64_t n = 0; n < N; n++) {
            float *yn = out_p + (size_t)n * out_sample;
            if (K > 0) {
                im2col_f32(in_p + (size_t)n * in_sample, C_in, H, W, KH, KW,
                           stride_h, stride_w, pad_h, pad_w, H_out, W_out, col_p);
                gemm_dispatch_f32(0, 0, (size_t)C_out, P, K, w_p, K, col_p, P, 0.0f, yn, P);
            }
            if (b_p) {
                for (int64_t co = 0; co < C_out; co++) {
                    float bv = b_p[co];
                    float *yc = yn + (size_t)co * P;
                    for (size_t p = 0; p < P; p++) yc[p] += bv;
                }
            }
        }
    }

    if (col_buf) kt_drop(c, &col_buf->h);
    if (cb) kt_drop(c, &cb->h);
    kt_drop(c, &cw->h);
    kt_drop(c, &ci->h);
    if (work_dtype == dtype) return wout;
    KtTensor *res = kt_tensor_cast(c, wout, dtype);
    kt_drop(c, &wout->h);
    return res;
}

KtTensor *kt_tensor_conv2d_grad_input(KtCtx *c, const KtTensor *grad_out, const KtTensor *weight,
                                      const int64_t in_shape[4],
                                      int64_t stride_h, int64_t stride_w, int64_t pad_h, int64_t pad_w) {
    check_tensor(c, grad_out);
    check_tensor(c, weight);
    if (!in_shape) kt_trap(c, KT_ERR_INVALID, 0, "null in_shape");
    uint16_t dtype = grad_out->storage->dtype;
    if (!kt_tensor_dtype_is_float(dtype) || weight->storage->dtype != dtype)
        kt_trap(c, KT_ERR_INVALID, 0, "conv2d_grad_input dtype mismatch");
    if (grad_out->ndim != 4u || weight->ndim != 4u)
        kt_trap(c, KT_ERR_INVALID, 0, "conv2d_grad_input requires 4D tensors");
    const int64_t *gd = kt_tensor_dims(grad_out);
    const int64_t *wd = kt_tensor_dims(weight);
    int64_t N = in_shape[0], C_in = in_shape[1], H = in_shape[2], W = in_shape[3];
    int64_t C_out = wd[0], KH = wd[2], KW = wd[3];
    if (N < 0 || C_in < 0 || H < 0 || W < 0 || gd[0] != N || gd[1] != C_out || wd[1] != C_in)
        kt_trap(c, KT_ERR_INVALID, 0, "conv2d_grad_input shape mismatch");
    int64_t H_out = 0, W_out = 0;
    conv2d_check_params(c, H, W, KH, KW, stride_h, stride_w, pad_h, pad_w, &H_out, &W_out);
    if (gd[2] != H_out || gd[3] != W_out)
        kt_trap(c, KT_ERR_INVALID, 0, "conv2d_grad_input spatial dim mismatch");
    if (N == 0 || C_in == 0 || H == 0 || W == 0 || C_out == 0) {
        return kt_tensor_zeros(c, dtype, 4u, in_shape);
    }

    uint16_t work_dtype = (dtype == KT_DTYPE_F64) ? KT_DTYPE_F64 : KT_DTYPE_F32;
    KtTensor *cg = (dtype == work_dtype) ? kt_tensor_contiguous(c, grad_out) : kt_tensor_cast(c, grad_out, work_dtype);
    KtTensor *cw = (dtype == work_dtype) ? kt_tensor_contiguous(c, weight) : kt_tensor_cast(c, weight, work_dtype);
    KtTensor *wgin = kt_tensor_zeros(c, work_dtype, 4u, in_shape);

    size_t K = checked_mul_sz(c, checked_mul_sz(c, (size_t)C_in, (size_t)KH), (size_t)KW);
    size_t P = checked_mul_sz(c, (size_t)H_out, (size_t)W_out);
    size_t in_sample = checked_mul_sz(c, checked_mul_sz(c, (size_t)C_in, (size_t)H), (size_t)W);
    size_t out_sample = checked_mul_sz(c, (size_t)C_out, P);
    KtStorage *dcol_buf = kt_storage_new_tensor(c, work_dtype, NULL,
                                                checked_mul_sz(c, checked_mul_sz(c, K, P), kt_dtype_size(work_dtype)));

    if (work_dtype == KT_DTYPE_F64) {
        const double *g_p = (const double *)cg->storage->data;
        const double *w_p = (const double *)cw->storage->data;
        double *gin_p = (double *)wgin->storage->data;
        double *dcol_p = (double *)dcol_buf->data;
        for (int64_t n = 0; n < N; n++) {
            gemm_dispatch_f64(1, 0, K, P, (size_t)C_out,
                              w_p, K, g_p + (size_t)n * out_sample, P, 0.0, dcol_p, P);
            col2im_f64(dcol_p, C_in, H, W, KH, KW, stride_h, stride_w, pad_h, pad_w,
                       H_out, W_out, gin_p + (size_t)n * in_sample);
        }
    } else {
        const float *g_p = (const float *)cg->storage->data;
        const float *w_p = (const float *)cw->storage->data;
        float *gin_p = (float *)wgin->storage->data;
        float *dcol_p = (float *)dcol_buf->data;
        for (int64_t n = 0; n < N; n++) {
            gemm_dispatch_f32(1, 0, K, P, (size_t)C_out,
                              w_p, K, g_p + (size_t)n * out_sample, P, 0.0f, dcol_p, P);
            col2im_f32(dcol_p, C_in, H, W, KH, KW, stride_h, stride_w, pad_h, pad_w,
                       H_out, W_out, gin_p + (size_t)n * in_sample);
        }
    }

    kt_drop(c, &dcol_buf->h);
    kt_drop(c, &cw->h);
    kt_drop(c, &cg->h);
    if (work_dtype == dtype) return wgin;
    KtTensor *res = kt_tensor_cast(c, wgin, dtype);
    kt_drop(c, &wgin->h);
    return res;
}

KtTensor *kt_tensor_conv2d_grad_weight(KtCtx *c, const KtTensor *input, const KtTensor *grad_out,
                                       const int64_t weight_shape[4],
                                       int64_t stride_h, int64_t stride_w, int64_t pad_h, int64_t pad_w) {
    check_tensor(c, input);
    check_tensor(c, grad_out);
    if (!weight_shape) kt_trap(c, KT_ERR_INVALID, 0, "null weight_shape");
    uint16_t dtype = input->storage->dtype;
    if (!kt_tensor_dtype_is_float(dtype) || grad_out->storage->dtype != dtype)
        kt_trap(c, KT_ERR_INVALID, 0, "conv2d_grad_weight dtype mismatch");
    if (input->ndim != 4u || grad_out->ndim != 4u)
        kt_trap(c, KT_ERR_INVALID, 0, "conv2d_grad_weight requires 4D tensors");
    const int64_t *id = kt_tensor_dims(input);
    const int64_t *gd = kt_tensor_dims(grad_out);
    int64_t N = id[0], C_in = id[1], H = id[2], W = id[3];
    int64_t C_out = weight_shape[0], KH = weight_shape[2], KW = weight_shape[3];
    if (C_out < 0 || weight_shape[1] != C_in || gd[0] != N || gd[1] != C_out)
        kt_trap(c, KT_ERR_INVALID, 0, "conv2d_grad_weight shape mismatch");
    int64_t H_out = 0, W_out = 0;
    conv2d_check_params(c, H, W, KH, KW, stride_h, stride_w, pad_h, pad_w, &H_out, &W_out);
    if (gd[2] != H_out || gd[3] != W_out)
        kt_trap(c, KT_ERR_INVALID, 0, "conv2d_grad_weight spatial dim mismatch");
    if (N == 0 || C_out == 0 || C_in == 0 || H_out == 0 || W_out == 0) {
        return kt_tensor_zeros(c, dtype, 4u, weight_shape);
    }

    uint16_t work_dtype = (dtype == KT_DTYPE_F64) ? KT_DTYPE_F64 : KT_DTYPE_F32;
    KtTensor *ci = (dtype == work_dtype) ? kt_tensor_contiguous(c, input) : kt_tensor_cast(c, input, work_dtype);
    KtTensor *cg = (dtype == work_dtype) ? kt_tensor_contiguous(c, grad_out) : kt_tensor_cast(c, grad_out, work_dtype);
    KtTensor *wgw = kt_tensor_zeros(c, work_dtype, 4u, weight_shape);

    size_t K = checked_mul_sz(c, checked_mul_sz(c, (size_t)C_in, (size_t)KH), (size_t)KW);
    size_t P = checked_mul_sz(c, (size_t)H_out, (size_t)W_out);
    size_t in_sample = checked_mul_sz(c, checked_mul_sz(c, (size_t)C_in, (size_t)H), (size_t)W);
    size_t out_sample = checked_mul_sz(c, (size_t)C_out, P);
    KtStorage *col_buf = kt_storage_new_tensor(c, work_dtype, NULL,
                                               checked_mul_sz(c, checked_mul_sz(c, K, P), kt_dtype_size(work_dtype)));

    if (work_dtype == KT_DTYPE_F64) {
        const double *in_p = (const double *)ci->storage->data;
        const double *g_p = (const double *)cg->storage->data;
        double *gw_p = (double *)wgw->storage->data;
        double *col_p = (double *)col_buf->data;
        for (int64_t n = 0; n < N; n++) {
            im2col_f64(in_p + (size_t)n * in_sample, C_in, H, W, KH, KW,
                       stride_h, stride_w, pad_h, pad_w, H_out, W_out, col_p);
            gemm_dispatch_f64(0, 1, (size_t)C_out, K, P,
                              g_p + (size_t)n * out_sample, P, col_p, P, 1.0, gw_p, K);
        }
    } else {
        const float *in_p = (const float *)ci->storage->data;
        const float *g_p = (const float *)cg->storage->data;
        float *gw_p = (float *)wgw->storage->data;
        float *col_p = (float *)col_buf->data;
        for (int64_t n = 0; n < N; n++) {
            im2col_f32(in_p + (size_t)n * in_sample, C_in, H, W, KH, KW,
                       stride_h, stride_w, pad_h, pad_w, H_out, W_out, col_p);
            gemm_dispatch_f32(0, 1, (size_t)C_out, K, P,
                              g_p + (size_t)n * out_sample, P, col_p, P, 1.0f, gw_p, K);
        }
    }

    kt_drop(c, &col_buf->h);
    kt_drop(c, &cg->h);
    kt_drop(c, &ci->h);
    if (work_dtype == dtype) return wgw;
    KtTensor *res = kt_tensor_cast(c, wgw, dtype);
    kt_drop(c, &wgw->h);
    return res;
}

/* =========================================================================
 * 11. Gather, Scatter-Add, Concatenate, Select, Unbroadcast, Softmax, LayerNorm
 * ========================================================================= */

static int64_t *validate_and_load_indices(KtCtx *c, const KtTensor *indices, int64_t axis_dim,
                                          KtStorage **out_hold, size_t *out_n) {
    uint16_t idtype = indices->storage->dtype;
    if (idtype != KT_DTYPE_I64 && idtype != KT_DTYPE_I32)
        kt_trap(c, KT_ERR_INVALID, 0, "indices must be I64 or I32");
    uint64_t n64 = kt_tensor_numel(indices);
    if (n64 > (uint64_t)(SIZE_MAX / sizeof(int64_t)))
        kt_trap(c, KT_ERR_OVERFLOW, 0, "indices overflow");
    size_t n = (size_t)n64;
    KtStorage *buf = kt_storage_new_tensor(c, KT_DTYPE_I64, NULL, n * sizeof(int64_t));
    int64_t *dst = (int64_t *)buf->data;
    if (n > 0) {
        size_t ielem = kt_dtype_size(idtype);
        const unsigned char *ibase = tensor_base_const(indices);
        const int64_t *idims = kt_tensor_dims(indices);
        const int64_t *istrides = kt_tensor_strides(indices);
        int64_t coord[KT_TENSOR_MAX_NDIM] = {0};
        size_t flat = 0;
        do {
            const unsigned char *ip = ibase + coord_byte_offset(indices->ndim, istrides, coord, ielem);
            int64_t idx = elem_read_i64(idtype, ip);
            if (idx < 0 || idx >= axis_dim) {
                kt_drop(c, &buf->h);
                kt_trap(c, KT_ERR_BOUNDS, 0, "bounds: gather/scatter index");
            }
            dst[flat++] = idx;
        } while (coord_next(indices->ndim, idims, coord));
    }
    *out_hold = buf;
    *out_n = n;
    return dst;
}

KtTensor *kt_tensor_gather(KtCtx *c, const KtTensor *src, uint32_t axis, const KtTensor *indices) {
    check_tensor(c, src);
    check_tensor(c, indices);
    if (axis >= src->ndim) kt_trap(c, KT_ERR_BOUNDS, 0, "gather axis out of bounds");
    uint32_t out_ndim = src->ndim - 1u + indices->ndim;
    if (out_ndim > KT_TENSOR_MAX_NDIM) kt_trap(c, KT_ERR_INVALID, 0, "gather rank overflow");

    const int64_t *sd = kt_tensor_dims(src);
    const int64_t *id = kt_tensor_dims(indices);
    KtStorage *idx_hold = NULL;
    size_t nidx = 0;
    int64_t *idx_vals = validate_and_load_indices(c, indices, sd[axis], &idx_hold, &nidx);

    int64_t out_dims[KT_TENSOR_MAX_NDIM];
    uint32_t k = 0;
    uint64_t outer = 1u, inner = 1u;
    for (uint32_t i = 0; i < axis; i++) { out_dims[k++] = sd[i]; outer *= (uint64_t)sd[i]; }
    for (uint32_t i = 0; i < indices->ndim; i++) out_dims[k++] = id[i];
    for (uint32_t i = axis + 1u; i < src->ndim; i++) { out_dims[k++] = sd[i]; inner *= (uint64_t)sd[i]; }

    uint16_t dtype = src->storage->dtype;
    size_t out_numel = 0;
    KtTensor *out = tensor_alloc_canonical(c, dtype, out_ndim, out_dims, NULL, &out_numel);
    if (out_numel == 0) {
        kt_drop(c, &idx_hold->h);
        return out;
    }

    KtTensor *csrc = kt_tensor_contiguous(c, src);
    size_t elem = kt_dtype_size(dtype);
    size_t inner_bytes = (size_t)inner * elem;
    size_t axis_stride_bytes = (size_t)sd[axis] * inner_bytes;
    const unsigned char *sp = (const unsigned char *)csrc->storage->data;
    unsigned char *dp = (unsigned char *)out->storage->data;

    for (uint64_t o = 0; o < outer; o++) {
        const unsigned char *s_outer = sp + (size_t)o * axis_stride_bytes;
        unsigned char *d_outer = dp + (size_t)o * nidx * inner_bytes;
        for (size_t j = 0; j < nidx; j++) {
            int64_t pick = idx_vals[j];
            memcpy(d_outer + j * inner_bytes, s_outer + (size_t)pick * inner_bytes, inner_bytes);
        }
    }

    kt_drop(c, &csrc->h);
    kt_drop(c, &idx_hold->h);
    return out;
}

KtTensor *kt_tensor_scatter_add(KtCtx *c, const KtTensor *base, uint32_t axis,
                                const KtTensor *indices, const KtTensor *updates) {
    check_tensor(c, base);
    check_tensor(c, indices);
    check_tensor(c, updates);
    uint16_t dtype = base->storage->dtype;
    if (!dtype_is_numeric(dtype) || updates->storage->dtype != dtype)
        kt_trap(c, KT_ERR_INVALID, 0, "scatter_add dtype mismatch");
    if (axis >= base->ndim) kt_trap(c, KT_ERR_BOUNDS, 0, "scatter_add axis out of bounds");

    const int64_t *bd = kt_tensor_dims(base);
    const int64_t *id = kt_tensor_dims(indices);
    const int64_t *ud = kt_tensor_dims(updates);
    uint32_t exp_ndim = base->ndim - 1u + indices->ndim;
    if (updates->ndim != exp_ndim) kt_trap(c, KT_ERR_INVALID, 0, "scatter_add updates rank mismatch");

    uint32_t k = 0;
    uint64_t outer = 1u, inner = 1u;
    for (uint32_t i = 0; i < axis; i++) {
        if (ud[k++] != bd[i]) kt_trap(c, KT_ERR_INVALID, 0, "scatter_add outer dim mismatch");
        outer *= (uint64_t)bd[i];
    }
    for (uint32_t i = 0; i < indices->ndim; i++) {
        if (ud[k++] != id[i]) kt_trap(c, KT_ERR_INVALID, 0, "scatter_add index dim mismatch");
    }
    for (uint32_t i = axis + 1u; i < base->ndim; i++) {
        if (ud[k++] != bd[i]) kt_trap(c, KT_ERR_INVALID, 0, "scatter_add inner dim mismatch");
        inner *= (uint64_t)bd[i];
    }

    KtStorage *idx_hold = NULL;
    size_t nidx = 0;
    int64_t *idx_vals = validate_and_load_indices(c, indices, bd[axis], &idx_hold, &nidx);

    /* Always allocate a fresh output copy of base (pure value semantics). */
    size_t base_numel = 0;
    KtTensor *out = tensor_alloc_canonical(c, dtype, base->ndim, bd, NULL, &base_numel);
    KtTensor *cbase = kt_tensor_contiguous(c, base);
    size_t elem = kt_dtype_size(dtype);
    if (base_numel > 0) memcpy(out->storage->data, cbase->storage->data, base_numel * elem);
    kt_drop(c, &cbase->h);

    if (outer == 0u || inner == 0u || nidx == 0u) {
        kt_drop(c, &idx_hold->h);
        return out;
    }

    KtTensor *cup = kt_tensor_contiguous(c, updates);
    const unsigned char *up = (const unsigned char *)cup->storage->data;
    unsigned char *dp = (unsigned char *)out->storage->data;
    size_t inner_sz = (size_t)inner;
    size_t axis_stride = (size_t)bd[axis] * inner_sz;

    /* Deterministic index order: outer -> j in 0..nidx-1 -> inner.
     * H3: Float dtypes accumulate per destination cell in f64 and round ONCE via RNE. */
    if (kt_tensor_dtype_is_float(dtype)) {
        KtStorage *acc_s = kt_storage_new_tensor(c, KT_DTYPE_F64, NULL,
                                                 checked_mul_sz(c, base_numel, sizeof(double)));
        double *acc = (double *)acc_s->data;
        for (size_t i = 0; i < base_numel; i++) {
            acc[i] = elem_read_f64(dtype, dp + i * elem);
        }
        for (uint64_t o = 0; o < outer; o++) {
            size_t d_outer_off = (size_t)o * axis_stride;
            const unsigned char *u_outer = up + (size_t)o * nidx * inner_sz * elem;
            for (size_t j = 0; j < nidx; j++) {
                int64_t dst_idx = idx_vals[j];
                size_t d_row_off = d_outer_off + (size_t)dst_idx * inner_sz;
                const unsigned char *u_row = u_outer + j * inner_sz * elem;
                for (size_t in = 0; in < inner_sz; in++) {
                    const unsigned char *ue = u_row + in * elem;
                    acc[d_row_off + in] += elem_read_f64(dtype, ue);
                }
            }
        }
        for (size_t i = 0; i < base_numel; i++) {
            elem_write_f64(dtype, dp + i * elem, acc[i]);
        }
        kt_drop(c, &acc_s->h);
    } else {
        for (uint64_t o = 0; o < outer; o++) {
            unsigned char *d_outer = dp + (size_t)o * axis_stride * elem;
            const unsigned char *u_outer = up + (size_t)o * nidx * inner_sz * elem;
            for (size_t j = 0; j < nidx; j++) {
                int64_t dst_idx = idx_vals[j];
                unsigned char *d_row = d_outer + (size_t)dst_idx * inner_sz * elem;
                const unsigned char *u_row = u_outer + j * inner_sz * elem;
                for (size_t in = 0; in < inner_sz; in++) {
                    unsigned char *de = d_row + in * elem;
                    const unsigned char *ue = u_row + in * elem;
                    apply_bop_elem(c, dtype, KT_BOP_ADD, de, de, ue);
                }
            }
        }
    }

    kt_drop(c, &cup->h);
    kt_drop(c, &idx_hold->h);
    return out;
}

KtTensor *kt_tensor_concatenate(KtCtx *c, const KtTensor *const *tensors, size_t count, uint32_t axis) {
    if (!tensors || count == 0) kt_trap(c, KT_ERR_INVALID, 0, "concatenate empty list");
    check_tensor(c, tensors[0]);
    uint16_t dtype = tensors[0]->storage->dtype;
    uint32_t ndim = tensors[0]->ndim;
    if (axis >= ndim) kt_trap(c, KT_ERR_BOUNDS, 0, "concatenate axis out of bounds");
    const int64_t *d0 = kt_tensor_dims(tensors[0]);
    int64_t out_dims[KT_TENSOR_MAX_NDIM];
    uint64_t outer = 1u, inner = 1u;
    for (uint32_t i = 0; i < ndim; i++) {
        out_dims[i] = d0[i];
        if (i < axis) outer *= (uint64_t)d0[i];
        else if (i > axis) inner *= (uint64_t)d0[i];
    }
    int64_t total_axis = d0[axis];
    for (size_t t_i = 1; t_i < count; t_i++) {
        check_tensor(c, tensors[t_i]);
        if (tensors[t_i]->storage->dtype != dtype || tensors[t_i]->ndim != ndim)
            kt_trap(c, KT_ERR_INVALID, 0, "concatenate dtype/rank mismatch");
        const int64_t *di = kt_tensor_dims(tensors[t_i]);
        for (uint32_t d = 0; d < ndim; d++) {
            if (d != axis && di[d] != d0[d])
                kt_trap(c, KT_ERR_INVALID, 0, "concatenate non-axis dim mismatch");
        }
        total_axis = kt_i64_add(c, total_axis, di[axis]);
    }
    out_dims[axis] = total_axis;

    size_t out_numel = 0;
    KtTensor *out = tensor_alloc_canonical(c, dtype, ndim, out_dims, NULL, &out_numel);
    if (out_numel == 0) return out;

    size_t elem = kt_dtype_size(dtype);
    size_t inner_bytes = (size_t)inner * elem;
    size_t out_axis_bytes = (size_t)total_axis * inner_bytes;
    unsigned char *dp = (unsigned char *)out->storage->data;

    size_t axis_offset = 0;
    for (size_t t_i = 0; t_i < count; t_i++) {
        int64_t cur_axis = kt_tensor_dims(tensors[t_i])[axis];
        if (cur_axis == 0) continue;
        KtTensor *ct = kt_tensor_contiguous(c, tensors[t_i]);
        size_t chunk_bytes = (size_t)cur_axis * inner_bytes;
        const unsigned char *sp = (const unsigned char *)ct->storage->data;
        for (uint64_t o = 0; o < outer; o++) {
            memcpy(dp + (size_t)o * out_axis_bytes + axis_offset * inner_bytes,
                   sp + (size_t)o * chunk_bytes, chunk_bytes);
        }
        kt_drop(c, &ct->h);
        axis_offset += (size_t)cur_axis;
    }
    return out;
}

KtTensor *kt_tensor_select(KtCtx *c, const KtTensor *cond, const KtTensor *a, const KtTensor *b) {
    check_tensor(c, cond);
    check_tensor(c, a);
    check_tensor(c, b);
    if (cond->storage->dtype != KT_DTYPE_BOOL)
        kt_trap(c, KT_ERR_INVALID, 0, "select condition must be Bool");
    uint16_t dtype = a->storage->dtype;
    if (b->storage->dtype != dtype)
        kt_trap(c, KT_ERR_INVALID, 0, "select branch dtype mismatch");

    int64_t ab_dims[KT_TENSOR_MAX_NDIM], out_dims[KT_TENSOR_MAX_NDIM];
    uint32_t ab_ndim = broadcast_shapes2(c, a->ndim, kt_tensor_dims(a), b->ndim, kt_tensor_dims(b), ab_dims);
    uint32_t out_ndim = broadcast_shapes2(c, cond->ndim, kt_tensor_dims(cond), ab_ndim, ab_dims, out_dims);

    size_t out_numel = 0;
    KtTensor *out = tensor_alloc_canonical(c, dtype, out_ndim, out_dims, NULL, &out_numel);
    if (out_numel == 0) return out;

    int64_t sc[KT_TENSOR_MAX_NDIM], sa[KT_TENSOR_MAX_NDIM], sb[KT_TENSOR_MAX_NDIM];
    broadcast_strides(cond, out_ndim, sc);
    broadcast_strides(a, out_ndim, sa);
    broadcast_strides(b, out_ndim, sb);
    size_t elem = kt_dtype_size(dtype);
    const unsigned char *bc = tensor_base_const(cond);
    const unsigned char *ba = tensor_base_const(a);
    const unsigned char *bb = tensor_base_const(b);
    unsigned char *dst = (unsigned char *)out->storage->data;

    int64_t coord[KT_TENSOR_MAX_NDIM] = {0};
    size_t flat = 0;
    /* Double-mask-safe branch copy: never evaluates 0 * inf or reads unselected values arithmetically. */
    do {
        uint8_t take_a = bc[coord_byte_offset(out_ndim, sc, coord, 1u)];
        const unsigned char *chosen = take_a
            ? (ba + coord_byte_offset(out_ndim, sa, coord, elem))
            : (bb + coord_byte_offset(out_ndim, sb, coord, elem));
        memcpy(dst + flat * elem, chosen, elem);
        flat++;
    } while (coord_next(out_ndim, out_dims, coord));
    return out;
}

/* Same tree as pairwise_sum_f64 in the glue, reading the strided slice
 * directly so the standalone runtime needs no glue or dense scratch copy.
 * Each recursive call consumes n elements of the same row-major cursor. */
static double unbroadcast_sum(const KtTensor *grad, const unsigned char *base,
                              const int64_t *dims, int64_t *coord, uint64_t n) {
    if (n > 4u) {
        uint64_t mid = n / 2u;
        double left = unbroadcast_sum(grad, base, dims, coord, mid);
        return left + unbroadcast_sum(grad, base, dims, coord, n - mid);
    }
    uint16_t dtype = grad->storage->dtype;
    size_t elem = kt_dtype_size(dtype);
    const int64_t *strides = kt_tensor_strides(grad);
    double acc = 0.0;
    for (uint64_t k = 0; k < n; k++) {
        double x = elem_read_f64(dtype, base + coord_byte_offset(grad->ndim, strides, coord, elem));
        acc = k ? acc + x : x;
        coord_next(grad->ndim, dims, coord);
    }
    return acc;
}

KtTensor *kt_tensor_unbroadcast(KtCtx *c, const KtTensor *grad, uint32_t target_ndim, const int64_t *target_dims) {
    check_tensor(c, grad);
    uint16_t dtype = grad->storage->dtype;
    if (!dtype_is_numeric(dtype)) kt_trap(c, KT_ERR_INVALID, 0, "unbroadcast requires numeric dtype");
    if (target_ndim > grad->ndim || target_ndim > KT_TENSOR_MAX_NDIM || (target_ndim > 0 && !target_dims))
        kt_trap(c, KT_ERR_INVALID, 0, "unbroadcast invalid target rank");

    uint32_t lead = grad->ndim - target_ndim;
    const int64_t *gd = kt_tensor_dims(grad);
    for (uint32_t i = 0; i < target_ndim; i++) {
        if (target_dims[i] < 0) kt_trap(c, KT_ERR_INVALID, 0, "unbroadcast negative dim");
        if (target_dims[i] != gd[lead + i] && target_dims[i] != 1)
            kt_trap(c, KT_ERR_INVALID, 0, "unbroadcast incompatible target dim");
    }

    if (lead == 0u && shapes_equal(grad->ndim, gd, target_ndim, target_dims)) {
        return kt_tensor_contiguous(c, grad);
    }

    if (kt_tensor_dtype_is_float(dtype)) {
        size_t count;
        KtTensor *out = tensor_alloc_canonical(c, dtype, target_ndim, target_dims, NULL, &count);
        if (!count || !kt_tensor_numel(grad)) return out;

        /* Keep retained axes fixed while reducing all expanded axes together. */
        int64_t rd[KT_TENSOR_MAX_NDIM], pos[KT_TENSOR_MAX_NDIM] = {0};
        for (uint32_t i = 0; i < grad->ndim; i++)
            rd[i] = i < lead || target_dims[i - lead] == 1 ? gd[i] : 1;
        uint64_t n = compute_numel_checked(c, grad->ndim, rd);
        size_t elem = kt_dtype_size(dtype);
        unsigned char *dst = out->storage->data;
        for (size_t k = 0; k < count; k++) {
            ptrdiff_t off = coord_byte_offset(target_ndim, kt_tensor_strides(grad) + lead, pos, elem);
            int64_t coord[KT_TENSOR_MAX_NDIM] = {0};
            double sum = unbroadcast_sum(grad, tensor_base_const(grad) + off, rd, coord, n);
            elem_write_f64(dtype, dst + k * elem, sum);
            coord_next(target_ndim, target_dims, pos);
        }
        return out;
    }

    /* Preserve checked integer addition in the original axis order. */
    KtTensor *cur = kt_tensor_contiguous(c, grad);
    for (uint32_t i = 0; i < lead; i++) {
        KtTensor *next = kt_tensor_sum_axis_strict(c, cur, 0u, 0);
        kt_drop(c, &cur->h);
        cur = next;
    }
    for (uint32_t i = 0; i < target_ndim; i++) {
        if (kt_tensor_dims(cur)[i] != target_dims[i]) {
            KtTensor *next = kt_tensor_sum_axis_strict(c, cur, i, 1);
            kt_drop(c, &cur->h);
            cur = next;
        }
    }
    return cur;
}

KtTensor *kt_tensor_softmax_axis(KtCtx *c, const KtTensor *t, uint32_t axis) {
    check_tensor(c, t);
    uint16_t dtype = t->storage->dtype;
    if (!kt_tensor_dtype_is_float(dtype)) kt_trap(c, KT_ERR_INVALID, 0, "softmax requires float dtype");
    if (t->ndim == 0u || axis >= t->ndim) kt_trap(c, KT_ERR_BOUNDS, 0, "softmax axis out of bounds");

    const int64_t *td = kt_tensor_dims(t);
    size_t out_numel = 0;
    KtTensor *out = tensor_alloc_canonical(c, dtype, t->ndim, td, NULL, &out_numel);
    if (out_numel == 0) return out;

    KtTensor *ct = kt_tensor_contiguous(c, t);
    uint64_t outer = 1u, inner = 1u;
    for (uint32_t i = 0; i < axis; i++) outer *= (uint64_t)td[i];
    int64_t L = td[axis];
    for (uint32_t i = axis + 1u; i < t->ndim; i++) inner *= (uint64_t)td[i];

    size_t elem = kt_dtype_size(dtype);
    const unsigned char *sp = (const unsigned char *)ct->storage->data;
    unsigned char *dp = (unsigned char *)out->storage->data;
    size_t inner_sz = (size_t)inner;
    size_t axis_stride = (size_t)L * inner_sz;
    KtStorage *tmp = (dtype != KT_DTYPE_F64)
        ? kt_storage_new_tensor(c, KT_DTYPE_F32, NULL, checked_mul_sz(c, (size_t)L, sizeof(float)))
        : NULL;
    float *ebuf = tmp ? (float *)tmp->data : NULL;

    for (uint64_t o = 0; o < outer; o++) {
        for (size_t in = 0; in < inner_sz; in++) {
            size_t base_idx = (size_t)o * axis_stride + in;
            if (dtype == KT_DTYPE_F64) {
                double m = elem_read_f64(dtype, sp + base_idx * elem);
                for (int64_t j = 1; j < L; j++) {
                    double v = elem_read_f64(dtype, sp + (base_idx + (size_t)j * inner_sz) * elem);
                    if (isnan(v) || v > m) m = v;
                }
                double s = 0.0;
                for (int64_t j = 0; j < L; j++) {
                    double v = elem_read_f64(dtype, sp + (base_idx + (size_t)j * inner_sz) * elem);
                    double e = exp(v - m);
                    elem_write_f64(dtype, dp + (base_idx + (size_t)j * inner_sz) * elem, e);
                    s += e;
                }
                for (int64_t j = 0; j < L; j++) {
                    unsigned char *ep = dp + (base_idx + (size_t)j * inner_sz) * elem;
                    double e = elem_read_f64(dtype, ep);
                    elem_write_f64(dtype, ep, e / s);
                }
            } else {
                float m = elem_read_f32(dtype, sp + base_idx * elem);
                for (int64_t j = 1; j < L; j++) {
                    float v = elem_read_f32(dtype, sp + (base_idx + (size_t)j * inner_sz) * elem);
                    if (isnan(v) || v > m) m = v;
                }
                float s = 0.0f;
                for (int64_t j = 0; j < L; j++) {
                    float v = elem_read_f32(dtype, sp + (base_idx + (size_t)j * inner_sz) * elem);
                    float e = expf(v - m);
                    ebuf[j] = e;
                    s += e;
                }
                for (int64_t j = 0; j < L; j++) {
                    elem_write_f32(dtype, dp + (base_idx + (size_t)j * inner_sz) * elem, ebuf[j] / s);
                }
            }
        }
    }
    if (tmp) kt_drop(c, &tmp->h);
    kt_drop(c, &ct->h);
    return out;
}

KtTensor *kt_tensor_softmax(KtCtx *c, const KtTensor *t) {
    check_tensor(c, t);
    if (t->ndim == 0u) kt_trap(c, KT_ERR_INVALID, 0, "softmax requires ndim >= 1");
    return kt_tensor_softmax_axis(c, t, t->ndim - 1u);
}

KtTensor *kt_tensor_layernorm(KtCtx *c, const KtTensor *x,
                              const KtTensor *gamma, const KtTensor *beta, double eps) {
    check_tensor(c, x);
    uint16_t dtype = x->storage->dtype;
    if (!kt_tensor_dtype_is_float(dtype) || x->ndim == 0u || eps < 0.0 || isnan(eps))
        kt_trap(c, KT_ERR_INVALID, 0, "layernorm invalid args");
    const int64_t *xd = kt_tensor_dims(x);
    int64_t D = xd[x->ndim - 1u];
    if (gamma) {
        check_tensor(c, gamma);
        if (gamma->storage->dtype != dtype || gamma->ndim != 1u || kt_tensor_dims(gamma)[0] != D)
            kt_trap(c, KT_ERR_INVALID, 0, "layernorm gamma mismatch");
    }
    if (beta) {
        check_tensor(c, beta);
        if (beta->storage->dtype != dtype || beta->ndim != 1u || kt_tensor_dims(beta)[0] != D)
            kt_trap(c, KT_ERR_INVALID, 0, "layernorm beta mismatch");
    }
    size_t out_numel = 0;
    KtTensor *out = tensor_alloc_canonical(c, dtype, x->ndim, xd, NULL, &out_numel);
    if (out_numel == 0 || D == 0) return out;

    KtTensor *cx = kt_tensor_contiguous(c, x);
    KtTensor *cg = gamma ? kt_tensor_contiguous(c, gamma) : NULL;
    KtTensor *cb = beta ? kt_tensor_contiguous(c, beta) : NULL;
    size_t elem = kt_dtype_size(dtype);
    const unsigned char *xp = (const unsigned char *)cx->storage->data;
    const unsigned char *gp = cg ? (const unsigned char *)cg->storage->data : NULL;
    const unsigned char *bp = cb ? (const unsigned char *)cb->storage->data : NULL;
    unsigned char *dp = (unsigned char *)out->storage->data;

    size_t rows = out_numel / (size_t)D;
    for (size_t r = 0; r < rows; r++) {
        const unsigned char *xr = xp + r * (size_t)D * elem;
        unsigned char *dr = dp + r * (size_t)D * elem;
        if (dtype == KT_DTYPE_F64) {
            double sum = 0.0;
            for (int64_t j = 0; j < D; j++) sum += elem_read_f64(dtype, xr + (size_t)j * elem);
            double mean = sum / (double)D;
            double var_sum = 0.0;
            for (int64_t j = 0; j < D; j++) {
                double diff = elem_read_f64(dtype, xr + (size_t)j * elem) - mean;
                var_sum += diff * diff;
            }
            double inv_std = 1.0 / sqrt(var_sum / (double)D + eps);
            for (int64_t j = 0; j < D; j++) {
                double y = (elem_read_f64(dtype, xr + (size_t)j * elem) - mean) * inv_std;
                if (gp) y *= elem_read_f64(dtype, gp + (size_t)j * elem);
                if (bp) y += elem_read_f64(dtype, bp + (size_t)j * elem);
                elem_write_f64(dtype, dr + (size_t)j * elem, y);
            }
        } else {
            double sum = 0.0;
            for (int64_t j = 0; j < D; j++) sum += (double)elem_read_f32(dtype, xr + (size_t)j * elem);
            double mean = sum / (double)D;
            double var_sum = 0.0;
            for (int64_t j = 0; j < D; j++) {
                double diff = (double)elem_read_f32(dtype, xr + (size_t)j * elem) - mean;
                var_sum += diff * diff;
            }
            double inv_std = 1.0 / sqrt(var_sum / (double)D + eps);
            for (int64_t j = 0; j < D; j++) {
                double y = ((double)elem_read_f32(dtype, xr + (size_t)j * elem) - mean) * inv_std;
                if (gp) y *= (double)elem_read_f32(dtype, gp + (size_t)j * elem);
                if (bp) y += (double)elem_read_f32(dtype, bp + (size_t)j * elem);
                elem_write_f32(dtype, dr + (size_t)j * elem, (float)y);
            }
        }
    }
    if (cb) kt_drop(c, &cb->h);
    if (cg) kt_drop(c, &cg->h);
    kt_drop(c, &cx->h);
    return out;
}

/* =========================================================================
 * 12. Safe DLPack v1.0 C11 Bridge
 * ========================================================================= */

static uint16_t dlpack_to_ker_dtype(DLDataType dt) {
    if (dt.lanes != 1u) return 0u;
    if (dt.code == kDLFloat && dt.bits == 64u) return KT_DTYPE_F64;
    if (dt.code == kDLFloat && dt.bits == 32u) return KT_DTYPE_F32;
    if (dt.code == kDLBfloat && dt.bits == 16u) return KT_DTYPE_BF16;
    if (dt.code == kDLFloat && dt.bits == 16u) return KT_DTYPE_F16;
    if (dt.code == kDLInt && dt.bits == 64u) return KT_DTYPE_I64;
    if (dt.code == kDLInt && dt.bits == 32u) return KT_DTYPE_I32;
    if (dt.code == kDLBool && dt.bits == 8u) return KT_DTYPE_BOOL;
    return 0u;
}

static DLDataType ker_to_dlpack_dtype(uint16_t dtype) {
    switch (dtype) {
    case KT_DTYPE_F64: return (DLDataType){ (uint8_t)kDLFloat, 64u, 1u };
    case KT_DTYPE_F32: return (DLDataType){ (uint8_t)kDLFloat, 32u, 1u };
    case KT_DTYPE_BF16: return (DLDataType){ (uint8_t)kDLBfloat, 16u, 1u };
    case KT_DTYPE_F16: return (DLDataType){ (uint8_t)kDLFloat, 16u, 1u };
    case KT_DTYPE_I64: return (DLDataType){ (uint8_t)kDLInt, 64u, 1u };
    case KT_DTYPE_I32: return (DLDataType){ (uint8_t)kDLInt, 32u, 1u };
    case KT_DTYPE_BOOL: return (DLDataType){ (uint8_t)kDLBool, 8u, 1u };
    default: return (DLDataType){ 0u, 0u, 0u };
    }
}

typedef struct {
    DLManagedTensor *src;
    void (*deleter)(DLManagedTensor *);
} KtDlpackImportGuard;

typedef struct {
    DLManagedTensorVersioned *src;
    void (*deleter)(DLManagedTensorVersioned *);
} KtDlpackVersionedImportGuard;

static void dlpack_guard_release(void *arg) {
    KtDlpackImportGuard *g = (KtDlpackImportGuard *)arg;
    if (g && g->deleter && g->src) {
        void (*del)(DLManagedTensor *) = g->deleter;
        DLManagedTensor *s = g->src;
        g->deleter = NULL;
        g->src = NULL;
        del(s);
    }
}

static void dlpack_versioned_guard_release(void *arg) {
    KtDlpackVersionedImportGuard *g = (KtDlpackVersionedImportGuard *)arg;
    if (g && g->deleter && g->src) {
        void (*del)(DLManagedTensorVersioned *) = g->deleter;
        DLManagedTensorVersioned *s = g->src;
        g->deleter = NULL;
        g->src = NULL;
        del(s);
    }
}

static void dlpack_consume_now(DLManagedTensor *src, int consume_deleter) {
    if (consume_deleter && src && src->deleter) {
        void (*del)(DLManagedTensor *) = src->deleter;
        src->deleter = NULL;
        del(src);
    }
}

static void dlpack_consume_versioned_now(DLManagedTensorVersioned *src, int consume_deleter) {
    if (consume_deleter && src && src->deleter) {
        void (*del)(DLManagedTensorVersioned *) = src->deleter;
        src->deleter = NULL;
        del(src);
    }
}

static int dlpack_validate_dltensor(const DLTensor *dl, uint16_t *out_dtype, uint32_t *out_ndim,
                                    int64_t dims[KT_TENSOR_MAX_NDIM],
                                    int64_t strides[KT_TENSOR_MAX_NDIM],
                                    const char **out_err) {
    if (dl->device.device_type != kDLCPU) {
        if (out_err) *out_err = "dlpack: only kDLCPU device is supported";
        return 0;
    }
    uint16_t dtype = dlpack_to_ker_dtype(dl->dtype);
    if (dtype == 0u) {
        if (out_err) *out_err = "dlpack: unsupported dtype or lanes != 1";
        return 0;
    }
    if (dl->ndim < 0 || dl->ndim > (int32_t)KT_TENSOR_MAX_NDIM) {
        if (out_err) *out_err = "dlpack: ndim out of range [0, 16]";
        return 0;
    }
    uint32_t ndim = (uint32_t)dl->ndim;
    if (ndim > 0u && !dl->shape) {
        if (out_err) *out_err = "dlpack: null shape for ndim > 0";
        return 0;
    }

    size_t elem = kt_dtype_size(dtype);
    uint64_t numel = 1u;
    int has_zero = 0;
    for (uint32_t i = 0; i < ndim; i++) {
        if (dl->shape[i] < 0) {
            if (out_err) *out_err = "dlpack: negative shape dimension";
            return 0;
        }
        dims[i] = dl->shape[i];
        if (dims[i] == 0) has_zero = 1;
    }
    if (has_zero) {
        numel = 0u;
    } else {
        for (uint32_t i = 0; i < ndim; i++) {
            if (numel > UINT64_MAX / (uint64_t)dims[i]) {
                if (out_err) *out_err = "dlpack: shape product overflow";
                return 0;
            }
            numel *= (uint64_t)dims[i];
        }
    }
    if (numel > (uint64_t)(SIZE_MAX / elem) || numel > (uint64_t)INT64_MAX / 16u) {
        if (out_err) *out_err = "dlpack: tensor byte size overflow";
        return 0;
    }
    if (numel > 0u && !dl->data) {
        if (out_err) *out_err = "dlpack: null data pointer on non-empty tensor";
        return 0;
    }

    if (dl->strides) {
        for (uint32_t i = 0; i < ndim; i++) strides[i] = (dims[i] <= 1) ? 0 : dl->strides[i];
    } else {
        uint64_t st = 1u;
        for (uint32_t k = ndim; k > 0; k--) {
            uint32_t i = k - 1u;
            if (st > (uint64_t)INT64_MAX) {
                if (out_err) *out_err = "dlpack: canonical stride overflow";
                return 0;
            }
            strides[i] = (int64_t)st;
            if (dims[i] == 0) st = 0u;
            else if (st > UINT64_MAX / (uint64_t)dims[i]) {
                if (out_err) *out_err = "dlpack: canonical stride overflow";
                return 0;
            } else st *= (uint64_t)dims[i];
        }
    }

    /* Safe signed stride and byte_offset overflow validation. */
    if (numel > 0u) {
        if (dl->byte_offset > (uint64_t)PTRDIFF_MAX ||
            dl->byte_offset > UINTPTR_MAX - (uintptr_t)dl->data) {
            if (out_err) *out_err = "dlpack: byte_offset overflow";
            return 0;
        }
        uintptr_t base_addr = (uintptr_t)dl->data + (uintptr_t)dl->byte_offset;
        uint64_t max_neg_bytes = 0u, max_pos_bytes = 0u;
        for (uint32_t i = 0; i < ndim; i++) {
            if (dims[i] <= 1) continue;
            int64_t st = strides[i];
            if (st == INT64_MIN) {
                if (out_err) *out_err = "dlpack: stride overflow (INT64_MIN)";
                return 0;
            }
            uint64_t mag = st < 0 ? (uint64_t)(-st) : (uint64_t)st;
            uint64_t dm1 = (uint64_t)(dims[i] - 1);
            if (mag > (uint64_t)PTRDIFF_MAX / dm1) {
                if (out_err) *out_err = "dlpack: stride * dim overflow";
                return 0;
            }
            uint64_t elem_span = mag * dm1;
            if (elem_span > (uint64_t)PTRDIFF_MAX / (uint64_t)elem) {
                if (out_err) *out_err = "dlpack: stride byte extent overflow";
                return 0;
            }
            uint64_t byte_span = elem_span * (uint64_t)elem;
            if (st < 0) {
                if (max_neg_bytes > (uint64_t)PTRDIFF_MAX - byte_span) {
                    if (out_err) *out_err = "dlpack: negative extent overflow";
                    return 0;
                }
                max_neg_bytes += byte_span;
            } else {
                if (max_pos_bytes > (uint64_t)PTRDIFF_MAX - byte_span) {
                    if (out_err) *out_err = "dlpack: positive extent overflow";
                    return 0;
                }
                max_pos_bytes += byte_span;
            }
        }
        if (max_neg_bytes > (uint64_t)base_addr ||
            max_pos_bytes > (uint64_t)(UINTPTR_MAX - base_addr) ||
            (uint64_t)elem > (uint64_t)(UINTPTR_MAX - base_addr - (uintptr_t)max_pos_bytes)) {
            if (out_err) *out_err = "dlpack: address extent wraps address space";
            return 0;
        }
    }

    *out_dtype = dtype;
    *out_ndim = ndim;
    return 1;
}

static KtTensor *dlpack_copy_from_dltensor(KtCtx *c, const DLTensor *dl, uint16_t dtype,
                                           uint32_t ndim, const int64_t *dims, const int64_t *strides) {
    size_t elem = kt_dtype_size(dtype);
    size_t out_numel = 0;
    KtTensor *out = tensor_alloc_canonical(c, dtype, ndim, dims, NULL, &out_numel);
    if (out_numel > 0) {
        const unsigned char *base = (const unsigned char *)dl->data + (size_t)dl->byte_offset;
        unsigned char *dst = (unsigned char *)out->storage->data;
        int64_t coord[KT_TENSOR_MAX_NDIM] = {0};
        size_t flat = 0;
        do {
            ptrdiff_t off = coord_byte_offset(ndim, strides, coord, elem);
            if (dtype == KT_DTYPE_BOOL) {
                dst[flat] = base[off] ? 1u : 0u;
            } else {
                memcpy(dst + flat * elem, base + off, elem);
            }
            flat++;
        } while (coord_next(ndim, dims, coord));
    }
    return out;
}

KtTensor *kt_tensor_try_from_dlpack_copy(KtCtx *c, DLManagedTensor *src,
                                         int consume_deleter, const char **out_err) {
    if (out_err) *out_err = NULL;
    if (!c || !src) {
        if (out_err) *out_err = "dlpack: null context or managed tensor";
        dlpack_consume_now(src, consume_deleter);
        return NULL;
    }

    uint16_t dtype = 0u;
    uint32_t ndim = 0u;
    int64_t dims[KT_TENSOR_MAX_NDIM];
    int64_t strides[KT_TENSOR_MAX_NDIM];
    if (!dlpack_validate_dltensor(&src->dl_tensor, &dtype, &ndim, dims, strides, out_err)) {
        dlpack_consume_now(src, consume_deleter);
        return NULL;
    }

    /* Arm cleanup resource so src->deleter runs exactly once even on OOM trap. */
    KtDlpackImportGuard guard = { NULL, NULL };
    KtResource *res = NULL;
    if (consume_deleter && src->deleter) {
        res = kt_resource_reserve(c);
        guard.src = src;
        guard.deleter = src->deleter;
        src->deleter = NULL;
        kt_resource_arm(c, res, dlpack_guard_release, &guard);
    }

    KtTensor *out = dlpack_copy_from_dltensor(c, &src->dl_tensor, dtype, ndim, dims, strides);

    if (res) {
        kt_resource_disarm(c, res);
        dlpack_guard_release(&guard);
    }
    return out;
}

KtTensor *kt_tensor_try_from_dlpack_versioned_copy(KtCtx *c, DLManagedTensorVersioned *src,
                                                   int consume_deleter, const char **out_err) {
    if (out_err) *out_err = NULL;
    if (!c || !src) {
        if (out_err) *out_err = "dlpack: null context or versioned managed tensor";
        dlpack_consume_versioned_now(src, consume_deleter);
        return NULL;
    }
    if (src->version.major != DLPACK_MAJOR_VERSION) {
        if (out_err) *out_err = "dlpack: unsupported DLPack major version";
        dlpack_consume_versioned_now(src, consume_deleter);
        return NULL;
    }

    uint16_t dtype = 0u;
    uint32_t ndim = 0u;
    int64_t dims[KT_TENSOR_MAX_NDIM];
    int64_t strides[KT_TENSOR_MAX_NDIM];
    if (!dlpack_validate_dltensor(&src->dl_tensor, &dtype, &ndim, dims, strides, out_err)) {
        dlpack_consume_versioned_now(src, consume_deleter);
        return NULL;
    }

    KtDlpackVersionedImportGuard guard = { NULL, NULL };
    KtResource *res = NULL;
    if (consume_deleter && src->deleter) {
        res = kt_resource_reserve(c);
        guard.src = src;
        guard.deleter = src->deleter;
        src->deleter = NULL;
        kt_resource_arm(c, res, dlpack_versioned_guard_release, &guard);
    }

    KtTensor *out = dlpack_copy_from_dltensor(c, &src->dl_tensor, dtype, ndim, dims, strides);

    if (res) {
        kt_resource_disarm(c, res);
        dlpack_versioned_guard_release(&guard);
    }
    return out;
}

KtTensor *kt_tensor_from_dlpack_copy(KtCtx *c, DLManagedTensor *src, int consume_deleter) {
    const char *err = NULL;
    KtTensor *t = kt_tensor_try_from_dlpack_copy(c, src, consume_deleter, &err);
    if (!t) kt_trap(c, KT_ERR_INVALID, 0, err ? err : "invalid dlpack tensor");
    return t;
}

KtTensor *kt_tensor_from_dlpack_versioned_copy(KtCtx *c, DLManagedTensorVersioned *src, int consume_deleter) {
    const char *err = NULL;
    KtTensor *t = kt_tensor_try_from_dlpack_versioned_copy(c, src, consume_deleter, &err);
    if (!t) kt_trap(c, KT_ERR_INVALID, 0, err ? err : "invalid versioned dlpack tensor");
    return t;
}

/* Completely decoupled from KtCtx's slab: safe to read and delete on any thread
 * even after kt_ctx_free(c) has destroyed the originating context. */
typedef struct KtDlpackExport {
    DLManagedTensor dlm;
    int64_t shape[KT_TENSOR_MAX_NDIM];
    int64_t strides[KT_TENSOR_MAX_NDIM];
    void *outline_handle;
    void *owned_buf;
    _Atomic uint32_t consumed;
} KtDlpackExport;

typedef struct KtDlpackVersionedExport {
    DLManagedTensorVersioned dlm;
    int64_t shape[KT_TENSOR_MAX_NDIM];
    int64_t strides[KT_TENSOR_MAX_NDIM];
    void *outline_handle;
    void *owned_buf;
    _Atomic uint32_t consumed;
} KtDlpackVersionedExport;

static void kt_dlpack_export_deleter(DLManagedTensor *self) {
    if (!self) return;
    KtDlpackExport *exp = (KtDlpackExport *)self->manager_ctx;
    if (!exp) return;
    if (atomic_exchange_explicit(&exp->consumed, 1u, memory_order_acq_rel) != 0u) {
        return;
    }
    if (exp->outline_handle) {
        kt_storage_outline_release(exp->outline_handle);
    }
    if (exp->owned_buf) {
        free(exp->owned_buf);
    }
    free(exp);
}

static void kt_dlpack_versioned_export_deleter(DLManagedTensorVersioned *self) {
    if (!self) return;
    KtDlpackVersionedExport *exp = (KtDlpackVersionedExport *)self->manager_ctx;
    if (!exp) return;
    if (atomic_exchange_explicit(&exp->consumed, 1u, memory_order_acq_rel) != 0u) {
        return;
    }
    if (exp->outline_handle) {
        kt_storage_outline_release(exp->outline_handle);
    }
    if (exp->owned_buf) {
        free(exp->owned_buf);
    }
    free(exp);
}

static void *dlpack_export_buffer(KtCtx *c, const KtTensor *t, size_t total_bytes,
                                  int allow_zero_copy, void *exp_to_free,
                                  void **out_outline, void **out_owned) {
    *out_outline = NULL;
    *out_owned = NULL;
    if (total_bytes == 0u) return NULL;
    if (allow_zero_copy && (t->flags & KT_TENSOR_CANONICAL) && (t->storage->flags & KT_STORAGE_OUTLINE)) {
        void *oh = kt_storage_outline_retain(t->storage);
        if (oh) {
            *out_outline = oh;
            return t->storage->data;
        }
    }
    if (total_bytes > SIZE_MAX - 64u) {
        free(exp_to_free);
        kt_trap(c, KT_ERR_OVERFLOW, 0, "dlpack export buffer overflow");
    }
    size_t padded = (total_bytes + 63u) & ~(size_t)63u;
    void *buf = aligned_alloc(64, padded);
    if (!buf) {
        free(exp_to_free);
        kt_trap(c, KT_ERR_OOM, 0, "dlpack export buffer oom");
    }
    if (t->flags & KT_TENSOR_CANONICAL) {
        memcpy(buf, t->storage->data, total_bytes);
    } else {
        uint32_t ndim = t->ndim;
        const int64_t *dims = kt_tensor_dims(t);
        const int64_t *ts = kt_tensor_strides(t);
        size_t elem = kt_dtype_size(t->storage->dtype);
        const unsigned char *base = tensor_base_const(t);
        unsigned char *dst = (unsigned char *)buf;
        int64_t coord[KT_TENSOR_MAX_NDIM] = {0};
        size_t flat = 0;
        do {
            const unsigned char *sp = base + coord_byte_offset(ndim, ts, coord, elem);
            memcpy(dst + flat * elem, sp, elem);
            flat++;
        } while (coord_next(ndim, dims, coord));
    }
    *out_owned = buf;
    return buf;
}

static DLManagedTensor *tensor_to_dlpack_impl(KtCtx *c, const KtTensor *t, int allow_zero_copy) {
    check_tensor(c, t);
    uint16_t dtype = t->storage->dtype;
    uint32_t ndim = t->ndim;
    const int64_t *dims = kt_tensor_dims(t);
    uint64_t numel = kt_tensor_numel(t);
    size_t elem = kt_dtype_size(dtype);
    if (numel > (uint64_t)(SIZE_MAX / elem)) kt_trap(c, KT_ERR_OVERFLOW, 0, "dlpack export overflow");
    size_t total_bytes = (size_t)numel * elem;

    int64_t exp_strides[KT_TENSOR_MAX_NDIM] = {0};
    if (ndim > 0) compute_canonical_strides(c, ndim, dims, exp_strides);
    KtDlpackExport *exp = calloc(1, sizeof *exp);
    if (!exp) kt_trap(c, KT_ERR_OOM, 0, "dlpack export allocation failure");
    atomic_init(&exp->consumed, 0u);
    for (uint32_t i = 0; i < ndim; i++) {
        exp->shape[i] = dims[i];
        exp->strides[i] = exp_strides[i];
    }

    void *data_ptr = dlpack_export_buffer(c, t, total_bytes, allow_zero_copy, exp,
                                          &exp->outline_handle, &exp->owned_buf);

    exp->dlm.dl_tensor.data = data_ptr;
    exp->dlm.dl_tensor.device = (DLDevice){ kDLCPU, 0 };
    exp->dlm.dl_tensor.ndim = (int32_t)ndim;
    exp->dlm.dl_tensor.dtype = ker_to_dlpack_dtype(dtype);
    exp->dlm.dl_tensor.shape = (ndim > 0u) ? exp->shape : NULL;
    exp->dlm.dl_tensor.strides = (ndim > 0u) ? exp->strides : NULL;
    exp->dlm.dl_tensor.byte_offset = 0u;
    exp->dlm.manager_ctx = exp;
    exp->dlm.deleter = kt_dlpack_export_deleter;
    return &exp->dlm;
}

DLManagedTensor *kt_tensor_to_dlpack(KtCtx *c, const KtTensor *t) {
    return tensor_to_dlpack_impl(c, t, 1);
}

DLManagedTensor *kt_tensor_to_dlpack_copy(KtCtx *c, const KtTensor *t) {
    return tensor_to_dlpack_impl(c, t, 0);
}

DLManagedTensorVersioned *kt_tensor_to_dlpack_versioned(KtCtx *c, const KtTensor *t, int force_copy) {
    check_tensor(c, t);
    uint16_t dtype = t->storage->dtype;
    uint32_t ndim = t->ndim;
    const int64_t *dims = kt_tensor_dims(t);
    uint64_t numel = kt_tensor_numel(t);
    size_t elem = kt_dtype_size(dtype);
    if (numel > (uint64_t)(SIZE_MAX / elem)) kt_trap(c, KT_ERR_OVERFLOW, 0, "dlpack export overflow");
    size_t total_bytes = (size_t)numel * elem;

    int64_t exp_strides[KT_TENSOR_MAX_NDIM] = {0};
    if (ndim > 0) compute_canonical_strides(c, ndim, dims, exp_strides);
    KtDlpackVersionedExport *exp = calloc(1, sizeof *exp);
    if (!exp) kt_trap(c, KT_ERR_OOM, 0, "dlpack export allocation failure");
    atomic_init(&exp->consumed, 0u);
    for (uint32_t i = 0; i < ndim; i++) {
        exp->shape[i] = dims[i];
        exp->strides[i] = exp_strides[i];
    }

    void *data_ptr = dlpack_export_buffer(c, t, total_bytes, force_copy ? 0 : 1, exp,
                                          &exp->outline_handle, &exp->owned_buf);

    exp->dlm.version = (DLPackVersion){ DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION };
    exp->dlm.manager_ctx = exp;
    exp->dlm.deleter = kt_dlpack_versioned_export_deleter;
    exp->dlm.flags = force_copy ? DLPACK_FLAG_BITMASK_IS_COPIED : DLPACK_FLAG_BITMASK_READ_ONLY;
    exp->dlm.dl_tensor.data = data_ptr;
    exp->dlm.dl_tensor.device = (DLDevice){ kDLCPU, 0 };
    exp->dlm.dl_tensor.ndim = (int32_t)ndim;
    exp->dlm.dl_tensor.dtype = ker_to_dlpack_dtype(dtype);
    exp->dlm.dl_tensor.shape = (ndim > 0u) ? exp->shape : NULL;
    exp->dlm.dl_tensor.strides = (ndim > 0u) ? exp->strides : NULL;
    exp->dlm.dl_tensor.byte_offset = 0u;
    return &exp->dlm;
}
