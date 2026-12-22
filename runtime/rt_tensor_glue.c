/* Ker v0.8 native tensor glue (see rt_tensor_glue.h). Elementwise ops go
 * through the FBIP in-place-or-copy paths of rt_tensor.c; everything that
 * accumulates (sums, contractions, convolutions, softmax, layernorm,
 * scatter) runs on a dense row-major f64/i64 copy with the reference
 * oracle's order and rounding rules. */
#if defined(__clang__)
# pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
# pragma GCC optimize ("fp-contract=off")
#endif
#include "rt_tensor_glue.h"
#include "rt_round.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TG_MAX KT_TENSOR_MAX_NDIM

typedef struct {
    uint16_t dt;
    uint32_t nd;
    int64_t d[TG_MAX];
    size_t n;
    int isint;
    double *f;
    int64_t *i;
} D;

static int is_intlike(uint16_t dt) { return dt == KT_DTYPE_I64 || dt == KT_DTYPE_I32 || dt == KT_DTYPE_BOOL; }

static size_t tg_alloc_cap(KtCtx *c) {
    size_t cap = (sizeof(size_t) >= 8) ? ((size_t)4ULL << 30) : (SIZE_MAX / 4u);
    size_t lim = kt_ctx_memory_limit(c);
    return lim < cap ? lim : cap;
}

static void *tg_alloc(KtCtx *c, size_t n, size_t sz) {
    if (sz > 0u && n > SIZE_MAX / sz) {
        kt_trap(c, KT_ERR_OVERFLOW, 0, "E_TENSOR_OVERFLOW: tensor allocation size overflows");
    }
    size_t bytes = n * sz;
    if (bytes > tg_alloc_cap(c)) {
        kt_trap(c, KT_ERR_OVERFLOW, 0, "E_TENSOR_OVERFLOW: tensor allocation exceeds memory limit");
    }
    void *p = calloc(n ? n : 1u, sz);
    if (!p) kt_trap(c, KT_ERR_OOM, 0, "out of memory");
    return p;
}

static double dt_round(uint16_t dt, double x) {
    switch (dt) {
    case KT_DTYPE_F32: return (double)(float)x;
    case KT_DTYPE_BF16: return (double)kt_bf16_to_f32(kt_f32_to_bf16(ker_f64_to_f32_round_odd(x)));
    case KT_DTYPE_F16: return (double)kt_f16_to_f32(kt_f32_to_f16(ker_f64_to_f32_round_odd(x)));
    default: return x;
    }
}

/* Returns 0 on success, -1 on negative dimension, -2 on overflow / element cap. */
static int numel_try(uint32_t nd, const int64_t *d, size_t *out) {
    int has_zero = 0;
    for (uint32_t k = 0; k < nd; k++) {
        if (d[k] < 0) return -1;
        if (d[k] == 0) has_zero = 1;
    }
    if (has_zero) {
        *out = 0u;
        return 0;
    }
    size_t n = 1u;
    size_t max_elems = (size_t)INT64_MAX / 16u;
    for (uint32_t k = 0; k < nd; k++) {
        size_t u = (size_t)d[k];
        if (u > SIZE_MAX / n) return -2;
        n *= u;
        if (n > max_elems) return -2;
    }
    *out = n;
    return 0;
}

static size_t numel_checked(KtCtx *c, uint32_t nd, const int64_t *d) {
    size_t n = 0u;
    int r = numel_try(nd, d, &n);
    if (r == -1) kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_SHAPE: negative dimension");
    if (r != 0) kt_trap(c, KT_ERR_OVERFLOW, 0, "E_TENSOR_OVERFLOW: tensor element count overflows");
    return n;
}

/* Check numel and dense buffer allocation cap before allocating (no trap). */
static int check_dense_shape(KtCtx *c, uint32_t nd, const int64_t *d, size_t *out_n) {
    size_t n = 0u;
    int r = numel_try(nd, d, &n);
    if (r != 0) return r;
    if (n > tg_alloc_cap(c) / 8u) return -2;
    if (out_n) *out_n = n;
    return 0;
}

static void bump(uint32_t nd, const int64_t *dims, int64_t *idx) {
    for (uint32_t k = nd; k-- > 0;) {
        if (++idx[k] < dims[k]) return;
        idx[k] = 0;
    }
}

static void d_init(KtCtx *c, D *x, uint16_t dt, uint32_t nd, const int64_t *dims) {
    memset(x, 0, sizeof *x);
    if (nd > TG_MAX) kt_trap(c, KT_ERR_INVALID, 0, "tensor rank too large");
    x->dt = dt;
    x->nd = nd;
    for (uint32_t k = 0; k < nd; k++) {
        if (dims[k] < 0) kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_SHAPE: negative dimension");
        x->d[k] = dims[k];
    }
    x->n = numel_checked(c, nd, x->d);
    x->isint = is_intlike(dt);
    if (x->isint) x->i = (int64_t *)tg_alloc(c, x->n, sizeof(int64_t));
    else x->f = (double *)tg_alloc(c, x->n, sizeof(double));
}

static void d_free(D *x) {
    free(x->f);
    free(x->i);
    x->f = NULL;
    x->i = NULL;
}

/* The glue reads storage directly, so it applies rt_tensor.c's check_tensor
 * before any rank-sized array or axis loop. */
static void tg_check(KtCtx *c, const KtTensor *t) {
    if (!t || !t->storage || !t->shape || !kt_tensor_dtype_valid(t->storage->dtype) ||
        t->ndim != t->shape->ndim || t->ndim > TG_MAX) kt_trap(c, KT_ERR_INVALID, 0, "invalid tensor");
}

/* Row-major dense copy of t whose axis k is t's axis perm[k] (NULL: t's own
 * order). Floats widen to f64, integers and Bool to i64. Each innermost row
 * has one byte step, so views of any stride load in a tight typed loop. */
static void d_load_perm(KtCtx *c, const KtTensor *t, const uint32_t *perm, D *x) {
    tg_check(c, t);
    uint32_t nd = t->ndim;
    int64_t dims[TG_MAX] = {0}, st[TG_MAX] = {0}, idx[TG_MAX] = {0};
    for (uint32_t k = 0; k < nd; k++) {
        dims[k] = kt_tensor_dims(t)[perm ? perm[k] : k];
        st[k] = kt_tensor_strides(t)[perm ? perm[k] : k];
    }
    d_init(c, x, t->storage->dtype, nd, dims);
    if (!x->n) return;
    /* Every axis is nonempty here. A size-1 axis may carry any stride: it is
     * only ever multiplied by index 0, and never by the element size. */
    ptrdiff_t es = (ptrdiff_t)kt_dtype_size(x->dt);
    size_t row = nd ? (size_t)dims[nd - 1] : 1u;
    ptrdiff_t step = row > 1u ? (ptrdiff_t)st[nd - 1] * es : 0;
    const unsigned char *base = (const unsigned char *)t->storage->data + t->byte_offset;
    for (size_t k = 0; k < x->n; k += row) {
        ptrdiff_t off = 0;
        for (uint32_t a = 0; a + 1u < nd; a++) off += (ptrdiff_t)idx[a] * (ptrdiff_t)st[a];
        const unsigned char *p = base + off * es;
#define TG_LOAD(T, dst, conv) \
        for (size_t j = 0; j < row; j++) { T v; memcpy(&v, p + (ptrdiff_t)j * step, sizeof v); dst[k + j] = conv; } break
        switch (x->dt) {
        case KT_DTYPE_F64: TG_LOAD(double, x->f, v);
        case KT_DTYPE_F32: TG_LOAD(float, x->f, (double)v);
        case KT_DTYPE_BF16: TG_LOAD(uint16_t, x->f, (double)kt_bf16_to_f32(v));
        case KT_DTYPE_F16: TG_LOAD(uint16_t, x->f, (double)kt_f16_to_f32(v));
        case KT_DTYPE_I64: TG_LOAD(int64_t, x->i, v);
        case KT_DTYPE_I32: TG_LOAD(int32_t, x->i, (int64_t)v);
        default: TG_LOAD(uint8_t, x->i, v ? 1 : 0);
        }
#undef TG_LOAD
        if (nd > 1u) bump(nd - 1u, dims, idx);
    }
}

static void d_load(KtCtx *c, const KtTensor *t, D *x) { d_load_perm(c, t, NULL, x); }

/* Builds a tensor from x (rounding floats to the dtype); frees x. */
static KtTensor *d_store(KtCtx *c, D *x) {
    for (size_t k = 0; x->dt == KT_DTYPE_I32 && k < x->n; k++) {
        if (x->i[k] >= INT32_MIN && x->i[k] <= INT32_MAX) continue;
        d_free(x);
        kt_trap(c, KT_ERR_OVERFLOW, 0, "E_TENSOR_OVERFLOW: value does not fit I32");
    }
    KtTensor *t = kt_tensor_zeros(c, x->dt, x->nd, x->d);
#define TG_STORE(T, conv) { T *p = (T *)t->storage->data; for (size_t k = 0; k < x->n; k++) p[k] = conv; } break
    switch (x->dt) {
    case KT_DTYPE_F64: TG_STORE(double, x->f[k]);
    case KT_DTYPE_F32: TG_STORE(float, (float)x->f[k]);
    case KT_DTYPE_BF16: TG_STORE(uint16_t, kt_f32_to_bf16(ker_f64_to_f32_round_odd(x->f[k])));
    case KT_DTYPE_F16: TG_STORE(uint16_t, kt_f32_to_f16(ker_f64_to_f32_round_odd(x->f[k])));
    case KT_DTYPE_I64: TG_STORE(int64_t, x->i[k]);
    case KT_DTYPE_I32: TG_STORE(int32_t, (int32_t)x->i[k]);
    default: TG_STORE(uint8_t, x->i[k] ? 1 : 0);
    }
#undef TG_STORE
    d_free(x);
    return t;
}

static size_t arr_len(const KtStorage *s) { return s ? (size_t)(s->bytes / 8) : 0; }
static const int64_t *arr_i64(const KtStorage *s) { return (const int64_t *)s->data; }

static uint32_t dims_of(KtCtx *c, const KtStorage *dims, int64_t *out) {
    size_t n = arr_len(dims);
    if (n > TG_MAX) kt_trap(c, KT_ERR_INVALID, 0, "tensor rank too large");
    for (size_t k = 0; k < n; k++) {
        out[k] = arr_i64(dims)[k];
        if (out[k] < 0) kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_SHAPE: negative dimension");
    }
    return (uint32_t)n;
}

static int numpy_cmp(double a, double b) {
    int na = isnan(a), nb = isnan(b);
    if (na || nb) return na && nb ? 0 : (na ? 1 : -1);
    return a < b ? -1 : (a > b ? 1 : 0);
}

/* ---- construction and inspection ------------------------------------- */

static int host_is_little_endian(void) {
    const uint16_t one = 1;
    return *(const unsigned char *)&one == 1;
}

static KtStorage *bytes_reverse_elements(KtCtx *c, const KtStorage *source, size_t width) {
    size_t n = (size_t)source->bytes;
    KtStorage *out = kt_bytes_new_zeroed(c, n);
    const uint8_t *src = source->data;
    uint8_t *dst = out->data;
    for (size_t i = 0; i < n; i += width) {
        for (size_t j = 0; j < width; j++) dst[i + j] = src[i + width - 1 - j];
    }
    return out;
}

KtTensor *kt_tensor_from_bytes(KtCtx *c, uint16_t dtype, const KtStorage *bytes, const KtStorage *dims) {
    if (!kt_tensor_dtype_valid(dtype) || !bytes || bytes->dtype != KT_DTYPE_BYTES)
        kt_trap(c, KT_ERR_INVALID, 0, "invalid tensor from_bytes arguments");
    int64_t d[TG_MAX] = {0};
    uint32_t nd = dims_of(c, dims, d);
    size_t n = numel_checked(c, nd, d), width = kt_dtype_size(dtype);
    if (n > SIZE_MAX / width || bytes->bytes != n * width)
        kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_SHAPE: tensor byte length does not match shape and dtype");
    if (dtype == KT_DTYPE_BOOL) {
        const uint8_t *raw = bytes->data;
        for (size_t i = 0; i < n; i++) {
            if (raw[i] > 1) kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_SHAPE: Bool tensor bytes must be 0 or 1");
        }
    }
    if (width == 1 || host_is_little_endian())
        return kt_tensor_from_data(c, dtype, nd, d, bytes->data, n * width);
    KtStorage *swapped = bytes_reverse_elements(c, bytes, width);
    KtTensor *out = kt_tensor_from_data(c, dtype, nd, d, swapped->data, n * width);
    kt_drop(c, &swapped->h);
    return out;
}

KtStorage *kt_tensor_to_bytes(KtCtx *c, const KtTensor *t) {
    /* Retains exact storage if canonical, copies logical row-major data otherwise. */
    KtStorage *storage = kt_tensor_to_array_storage(c, t);
    size_t width = kt_dtype_size(storage->dtype);
    KtStorage *out = width == 1 || host_is_little_endian()
        ? kt_bytes_new(c, storage->data, (size_t)storage->bytes)
        : bytes_reverse_elements(c, storage, width);
    kt_drop(c, &storage->h);
    return out;
}

KtTensor *kt_tg_from_array(KtCtx *c, KtStorage *xs, uint16_t dtype, KtStorage *dims) {
    int64_t d[TG_MAX] = {0};
    uint32_t nd = dims_of(c, dims, d);
    size_t want_n = numel_checked(c, nd, d);
    int boxed = xs->dtype == KT_DTYPE_VAL;
    size_t n = boxed ? (size_t)(xs->bytes / sizeof(KtValue)) : arr_len(xs);
    if (n != want_n) {
        kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_SHAPE: the array length is not the shape's size");
    }
    D x;
    d_init(c, &x, dtype, nd, d);
    for (size_t k = 0; k < n; k++) {
        if (boxed) {
            KtValue v = ((const KtValue *)xs->data)[k];
            if (x.isint) x.i[k] = v.tag == KT_FLOAT ? (int64_t)v.u.f : v.u.i;
            else x.f[k] = v.tag == KT_FLOAT ? v.u.f : (double)v.u.i;
        } else if (xs->dtype == KT_DTYPE_F64) {
            double v = ((const double *)xs->data)[k];
            if (x.isint) x.i[k] = (int64_t)v; else x.f[k] = v;
        } else {
            int64_t v = ((const int64_t *)xs->data)[k];
            if (x.isint) x.i[k] = v; else x.f[k] = (double)v;
        }
    }
    return d_store(c, &x);
}

KtStorage *kt_tg_to_array_f64(KtCtx *c, KtTensor *t) {
    D x;
    d_load(c, t, &x);
    if (x.isint) {
        x.f = (double *)tg_alloc(c, x.n, sizeof(double));
        for (size_t k = 0; k < x.n; k++) x.f[k] = (double)x.i[k];
    }
    KtStorage *s = kt_storage_new(c, KT_DTYPE_F64, x.f, x.n * 8);
    d_free(&x);
    return s;
}

KtStorage *kt_tg_to_array_i64(KtCtx *c, KtTensor *t) {
    D x;
    d_load(c, t, &x);
    KtStorage *s = kt_storage_new(c, KT_DTYPE_I64, x.i, x.n * 8);
    d_free(&x);
    return s;
}

KtStorage *kt_tg_to_array_val(KtCtx *c, KtTensor *t) {
    D x;
    d_load(c, t, &x);
    KtValue *vs = (KtValue *)tg_alloc(c, x.n, sizeof(KtValue));
    for (size_t k = 0; k < x.n; k++) {
        if (x.isint) {
            vs[k].tag = KT_INT;
            vs[k].u.i = x.i[k];
        } else {
            vs[k].tag = KT_FLOAT;
            vs[k].u.f = x.f[k];
        }
    }
    KtStorage *s = kt_array_new_val(c, vs, x.n);
    free(vs);
    d_free(&x);
    return s;
}

KtTensor *kt_tg_full_f(KtCtx *c, uint16_t dtype, double v, KtStorage *dims) {
    int64_t d[TG_MAX] = {0};
    uint32_t nd = dims_of(c, dims, d);
    D x;
    d_init(c, &x, dtype, nd, d);
    if (x.isint) {
        for (size_t k = 0; k < x.n; k++) x.i[k] = (int64_t)v;
    } else {
        for (size_t k = 0; k < x.n; k++) x.f[k] = v;
    }
    return d_store(c, &x);
}

KtTensor *kt_tg_full_i(KtCtx *c, uint16_t dtype, int64_t v, KtStorage *dims) {
    int64_t d[TG_MAX] = {0};
    uint32_t nd = dims_of(c, dims, d);
    D x;
    d_init(c, &x, dtype, nd, d);
    if (x.isint) {
        for (size_t k = 0; k < x.n; k++) x.i[k] = v;
    } else {
        for (size_t k = 0; k < x.n; k++) x.f[k] = (double)v;
    }
    return d_store(c, &x);
}

KtTensor *kt_tg_full_b(KtCtx *c, int v, KtStorage *dims) {
    return kt_tg_full_i(c, KT_DTYPE_BOOL, v ? 1 : 0, dims);
}

KtStorage *kt_tg_shape(KtCtx *c, KtTensor *t) {
    return kt_storage_new(c, KT_DTYPE_I64, kt_tensor_dims(t), (size_t)kt_tensor_ndim(t) * 8);
}

int64_t kt_tg_dim(KtCtx *c, KtTensor *t, int64_t axis) {
    if (axis < 0 || (uint64_t)axis >= kt_tensor_ndim(t)) kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_INVALID: axis out of range");
    return kt_tensor_dims(t)[axis];
}

int64_t kt_tg_numel(KtTensor *t) { return (int64_t)kt_tensor_numel(t); }

static void coords4(KtCtx *c, KtTensor *t, int r, const int64_t *ix, int64_t *out) {
    if ((uint32_t)r != kt_tensor_ndim(t)) kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_SHAPE: index has the wrong rank");
    const int64_t *d = kt_tensor_dims(t);
    for (int k = 0; k < r; k++) {
        if (ix[k] < 0 || ix[k] >= d[k]) kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_BOUNDS: index out of bounds");
        out[k] = ix[k];
    }
}

double kt_tg_get_f(KtCtx *c, KtTensor *t, int r, int64_t i0, int64_t i1, int64_t i2, int64_t i3) {
    int64_t ix[4] = {i0, i1, i2, i3}, co[4] = {0, 0, 0, 0};
    coords4(c, t, r, ix, co);
    return kt_tensor_get_f64(c, t, co);
}

int64_t kt_tg_get_i(KtCtx *c, KtTensor *t, int r, int64_t i0, int64_t i1, int64_t i2, int64_t i3) {
    int64_t ix[4] = {i0, i1, i2, i3}, co[4] = {0, 0, 0, 0};
    coords4(c, t, r, ix, co);
    return kt_tensor_get_i64(c, t, co);
}

int kt_tg_get_b(KtCtx *c, KtTensor *t, int r, int64_t i0, int64_t i1, int64_t i2, int64_t i3) {
    int64_t ix[4] = {i0, i1, i2, i3}, co[4] = {0, 0, 0, 0};
    coords4(c, t, r, ix, co);
    return kt_tensor_get_bool(c, t, co);
}

static void one_elem(KtCtx *c, KtTensor *t, int64_t *co) {
    if (kt_tensor_numel(t) != 1) kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_SHAPE: expected exactly one element");
    for (uint32_t k = 0; k < kt_tensor_ndim(t); k++) co[k] = 0;
}

double kt_tg_item_f(KtCtx *c, KtTensor *t) {
    int64_t co[TG_MAX] = {0};
    one_elem(c, t, co);
    return kt_tensor_get_f64(c, t, co);
}

int64_t kt_tg_item_i(KtCtx *c, KtTensor *t) {
    int64_t co[TG_MAX] = {0};
    one_elem(c, t, co);
    return kt_tensor_get_i64(c, t, co);
}

int kt_tg_item_b(KtCtx *c, KtTensor *t) {
    int64_t co[TG_MAX] = {0};
    one_elem(c, t, co);
    return kt_tensor_get_bool(c, t, co);
}

/* ---- layout ----------------------------------------------------------- */

KtTensor *kt_tg_cast(KtCtx *c, KtTensor *t, uint16_t dtype) {
    if (kt_tensor_dtype(t) == dtype) {
        return kt_tensor_contiguous(c, t);
    }
    D x, y;
    d_load(c, t, &x);
    d_init(c, &y, dtype, x.nd, x.d);
    for (size_t k = 0; k < x.n; k++) {
        double v = x.isint
            ? ((!y.isint && dtype != KT_DTYPE_F64) ? ker_i64_to_f64_round_odd(x.i[k]) : (double)x.i[k])
            : x.f[k];
        if (y.isint) {
            if (dtype == KT_DTYPE_BOOL) y.i[k] = x.isint ? (x.i[k] != 0) : (v != 0.0);
            else if (x.isint) {
                if (dtype == KT_DTYPE_I32 && (x.i[k] < INT32_MIN || x.i[k] > INT32_MAX)) {
                    d_free(&x);
                    d_free(&y);
                    kt_trap(c, KT_ERR_CONVERSION, 0, "E_TENSOR_CONVERSION: cast value does not fit I32");
                }
                y.i[k] = x.i[k];
            } else {
                if (!isfinite(v) || v < -9.223372036854776e18 || v >= 9.223372036854776e18) {
                    d_free(&x);
                    d_free(&y);
                    kt_trap(c, KT_ERR_CONVERSION, 0, "E_TENSOR_CONVERSION: cast of a non-finite or out-of-range value");
                }
                int64_t iv = (int64_t)v;
                if (dtype == KT_DTYPE_I32 && (iv < INT32_MIN || iv > INT32_MAX)) {
                    d_free(&x);
                    d_free(&y);
                    kt_trap(c, KT_ERR_CONVERSION, 0, "E_TENSOR_CONVERSION: cast value does not fit I32");
                }
                y.i[k] = iv;
            }
        } else {
            y.f[k] = v;
        }
    }
    d_free(&x);
    return d_store(c, &y);
}

static KtTensor *reshape_dense(KtCtx *c, KtTensor *t, uint32_t nd, const int64_t *d) {
    size_t dn = 0u;
    int nr = numel_try(nd, d, &dn);
    if (nr != 0 || (uint64_t)dn != kt_tensor_numel(t)) {
        if (nr == -2) kt_trap(c, KT_ERR_OVERFLOW, 0, "E_TENSOR_OVERFLOW: reshape element count overflows");
        kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_SHAPE: reshape changes the number of elements");
    }
    return kt_tensor_reshape(c, t, nd, d);
}

KtTensor *kt_tg_reshape(KtCtx *c, KtTensor *t, KtStorage *dims) {
    int64_t d[TG_MAX] = {0};
    uint32_t nd = dims_of(c, dims, d);
    return reshape_dense(c, t, nd, d);
}

KtTensor *kt_tg_permute(KtCtx *c, KtTensor *t, KtStorage *perm) {
    size_t rank = kt_tensor_ndim(t);
    if (arr_len(perm) != rank)
        kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_SHAPE: permutation has the wrong rank");
    uint32_t axes[TG_MAX] = {0};
    int seen[TG_MAX] = {0};
    const int64_t *p = arr_i64(perm);
    for (size_t i = 0; i < rank; i++) {
        if (p[i] < 0 || (uint64_t)p[i] >= rank || seen[p[i]])
            kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_SHAPE: invalid permutation");
        seen[p[i]] = 1;
        axes[i] = (uint32_t)p[i];
    }
    return kt_tensor_view_permute(c, t, axes);
}

static int broadcasts(uint32_t ind, const int64_t *id, uint32_t ond, const int64_t *od) {
    if (ind > ond) return 0;
    for (uint32_t a = 0; a < ind; a++) {
        int64_t x = id[a], y = od[a + ond - ind];
        if (x != y && x != 1) return 0;
    }
    return 1;
}

KtTensor *kt_tg_broadcast(KtCtx *c, KtTensor *t, KtStorage *dims) {
    int64_t od[TG_MAX] = {0};
    uint32_t ond = dims_of(c, dims, od);
    if (!broadcasts(kt_tensor_ndim(t), kt_tensor_dims(t), ond, od))
        kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_SHAPE: cannot broadcast");
    return kt_tensor_view_broadcast(c, t, ond, od);
}

/* Locked v1.1-rc2 pairwise recursive summation in f64 (bit-identical to engine.rs and khlo_eval.c). */
static double pairwise_sum_f64(const double *v, size_t n) {
    if (n == 0u) return 0.0;
    if (n <= 4u) {
        double acc = v[0];
        for (size_t k = 1u; k < n; k++) acc += v[k];
        return acc;
    }
    size_t mid = n / 2u;
    return pairwise_sum_f64(v, mid) + pairwise_sum_f64(v + mid, n - mid);
}

static double sum_seq(const double *v, size_t n, uint16_t dt, int strict) {
    if (strict) {
        double acc = n ? -0.0 : 0.0;
        for (size_t k = 0; k < n; k++) acc = dt_round(dt, acc + v[k]);
        return acc;
    }
    return dt_round(dt, pairwise_sum_f64(v, n));
}

/* sum over the axes flagged in red[] (engine sum_axes) */
static void sum_axes_dense(KtCtx *c, D *x, const int *red, int strict, D *y) {
    if (x->dt == KT_DTYPE_BOOL) {
        d_free(x);
        kt_trap(c, KT_ERR_INVALID, 0, "E_TENSOR_DTYPE: sum is not defined on Bool tensors");
    }
    int64_t od[TG_MAX] = {0}, rd[TG_MAX] = {0}, st[TG_MAX] = {0};
    uint32_t ko = 0, kr = 0;
    uint32_t keep[TG_MAX] = {0}, rax[TG_MAX] = {0};
    int64_t s = 1;
    for (uint32_t a = x->nd; a-- > 0;) {
        st[a] = s;
        s *= x->d[a];
    }
    for (uint32_t a = 0; a < x->nd; a++) {
        if (red[a]) { rax[kr] = a; rd[kr++] = x->d[a]; }
        else { keep[ko] = a; od[ko++] = x->d[a]; }
    }
    d_init(c, y, x->dt, ko, od);
    size_t rn = numel_checked(c, kr, rd);
    double *g = x->isint ? NULL : (double *)tg_alloc(c, rn, sizeof(double));
    int64_t oidx[TG_MAX] = {0};
    for (size_t o = 0; o < y->n; o++) {
        int64_t base = 0;
        for (uint32_t k = 0; k < ko; k++) base += oidx[k] * st[keep[k]];
        int64_t ridx[TG_MAX] = {0};
        if (x->isint) {
            int64_t acc = 0;
            for (size_t r = 0; r < rn; r++) {
                int64_t f = base;
                for (uint32_t k = 0; k < kr; k++) f += ridx[k] * st[rax[k]];
                if (__builtin_add_overflow(acc, x->i[f], &acc) ||
                    (x->dt == KT_DTYPE_I32 && (acc < INT32_MIN || acc > INT32_MAX))) {
                    free(g);
                    d_free(y);
                    d_free(x);
                    kt_trap(c, KT_ERR_OVERFLOW, 0, "E_TENSOR_OVERFLOW: sum overflows");
                }
                bump(kr, rd, ridx);
            }
            y->i[o] = acc;
        } else {
            for (size_t r = 0; r < rn; r++) {
                int64_t f = base;
                for (uint32_t k = 0; k < kr; k++) f += ridx[k] * st[rax[k]];
                g[r] = x->f[f];
                bump(kr, rd, ridx);
            }
            y->f[o] = sum_seq(g, rn, x->dt, strict);
        }
        bump(ko, od, oidx);
    }
    free(g);
}

KtTensor *kt_tg_unbroadcast(KtCtx *c, KtTensor *t, KtStorage *dims) {
    int64_t td[TG_MAX] = {0};
    uint32_t tnd = dims_of(c, dims, td);
    D x, y;
    d_load(c, t, &x);
    if (!broadcasts(tnd, td, x.nd, x.d)) {
        d_free(&x);
        kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_SHAPE: cannot unbroadcast");
    }
    int red[TG_MAX] = {0};
    uint32_t off = x.nd - tnd;
    for (uint32_t a = 0; a < x.nd; a++) red[a] = a < off || (td[a - off] == 1 && x.d[a] != 1);
    /* One fast reduction across all expanded axes, as in StableHLO. */
    sum_axes_dense(c, &x, red, 0, &y);
    d_free(&x);
    D z;
    d_init(c, &z, y.dt, tnd, td);
    if (z.isint) memcpy(z.i, y.i, z.n * 8); else memcpy(z.f, y.f, z.n * 8);
    d_free(&y);
    return d_store(c, &z);
}

KtTensor *kt_tg_concat(KtCtx *c, KtTensor *a, KtTensor *b, int64_t axis) {
    D x, y, z;
    d_load(c, a, &x);
    d_load(c, b, &y);
    int ok = x.nd == y.nd && x.dt == y.dt && axis >= 0 && (uint64_t)axis < x.nd;
    for (uint32_t k = 0; ok && k < x.nd; k++) if ((int64_t)k != axis && x.d[k] != y.d[k]) ok = 0;
    if (!ok) {
        d_free(&x);
        d_free(&y);
        kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_SHAPE: concatenate of mismatched shapes");
    }
    int64_t od[TG_MAX] = {0};
    memcpy(od, x.d, sizeof od);
    if (__builtin_add_overflow(x.d[axis], y.d[axis], &od[axis]) ||
        check_dense_shape(c, x.nd, od, NULL) != 0) {
        d_free(&x);
        d_free(&y);
        kt_trap(c, KT_ERR_OVERFLOW, 0, "E_TENSOR_OVERFLOW: concatenate overflows");
    }
    d_init(c, &z, x.dt, x.nd, od);
    int64_t idx[TG_MAX] = {0};
    for (size_t k = 0; k < z.n; k++) {
        D *src = idx[axis] < x.d[axis] ? &x : &y;
        int64_t f = 0, s = 1;
        for (uint32_t q = z.nd; q-- > 0;) {
            int64_t v = (int64_t)q == axis && src == &y ? idx[q] - x.d[axis] : idx[q];
            f += v * s;
            s *= src->d[q];
        }
        if (z.isint) z.i[k] = src->i[f]; else z.f[k] = src->f[f];
        bump(z.nd, od, idx);
    }
    d_free(&x);
    d_free(&y);
    return d_store(c, &z);
}

KtTensor *kt_tg_slice(KtCtx *c, KtTensor *t, KtStorage *starts, KtStorage *lens) {
    uint32_t rank = kt_tensor_ndim(t);
    if (arr_len(starts) != rank || arr_len(lens) != rank)
        kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_SHAPE: window has the wrong rank");
    int64_t ends[TG_MAX] = {0};
    const int64_t *start = arr_i64(starts), *len = arr_i64(lens), *dims = kt_tensor_dims(t);
    for (uint32_t i = 0; i < rank; i++) {
        if (start[i] < 0 || len[i] < 0)
            kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_SHAPE: negative size or axis");
        if (start[i] > dims[i] || len[i] > dims[i] - start[i])
            kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_BOUNDS: window out of range");
        ends[i] = start[i] + len[i];
    }
    return kt_tensor_view_slice(c, t, start, ends, NULL);
}

KtTensor *kt_tg_pad(KtCtx *c, KtTensor *t, KtStorage *lo, KtStorage *hi) {
    D x, y;
    d_load(c, t, &x);
    if (arr_len(lo) != x.nd || arr_len(hi) != x.nd) {
        d_free(&x);
        kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_SHAPE: pad has the wrong rank");
    }
    const int64_t *l = arr_i64(lo), *h = arr_i64(hi);
    int64_t od[TG_MAX] = {0};
    for (uint32_t k = 0; k < x.nd; k++) {
        if (l[k] < 0 || h[k] < 0) {
            d_free(&x);
            kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_SHAPE: negative pad amount");
        }
        int64_t tmp = 0;
        if (__builtin_add_overflow(x.d[k], l[k], &tmp) || __builtin_add_overflow(tmp, h[k], &od[k])) {
            d_free(&x);
            kt_trap(c, KT_ERR_OVERFLOW, 0, "E_TENSOR_OVERFLOW: pad overflows");
        }
    }
    if (check_dense_shape(c, x.nd, od, NULL) != 0) {
        d_free(&x);
        kt_trap(c, KT_ERR_OVERFLOW, 0, "E_TENSOR_OVERFLOW: pad overflows");
    }
    d_init(c, &y, x.dt, x.nd, od);
    int64_t idx[TG_MAX] = {0};
    for (size_t k = 0; k < x.n; k++) {
        int64_t f = 0, s = 1;
        for (uint32_t q = x.nd; q-- > 0;) {
            f += (idx[q] + l[q]) * s;
            s *= od[q];
        }
        if (y.isint) y.i[f] = x.i[k]; else y.f[f] = x.f[k];
        bump(x.nd, x.d, idx);
    }
    d_free(&x);
    return d_store(c, &y);
}

KtTensor *kt_tg_gather(KtCtx *c, KtTensor *src, KtTensor *idx, int64_t axis) {
    return kt_tensor_gather(c, src, (uint32_t)axis, idx);
}

KtTensor *kt_tg_scatter_into(KtCtx *c, KtTensor *base, KtTensor *idx, KtTensor *upd, int64_t axis) {
    D b, ix, u;
    d_load(c, base, &b);
    d_load(c, idx, &ix);
    d_load(c, upd, &u);
    if (b.dt != u.dt) {
        d_free(&b); d_free(&ix); d_free(&u);
        kt_trap(c, KT_ERR_INVALID, 0, "E_TENSOR_DTYPE: scatter_add dtype mismatch");
    }
    if (b.dt == KT_DTYPE_BOOL) {
        d_free(&b); d_free(&ix); d_free(&u);
        kt_trap(c, KT_ERR_INVALID, 0, "E_TENSOR_DTYPE: scatter_add is not defined on Bool tensors");
    }
    if (ix.dt != KT_DTYPE_I64 && ix.dt != KT_DTYPE_I32) {
        d_free(&b); d_free(&ix); d_free(&u);
        kt_trap(c, KT_ERR_INVALID, 0, "E_TENSOR_DTYPE: scatter_add indices must be I64 or I32");
    }
    /* updates: base[..axis] ++ idx.shape ++ base[axis+1..] (engine scatter_add) */
    int ok = axis >= 0 && (uint64_t)axis < b.nd && u.nd == b.nd - 1 + ix.nd;
    uint32_t ax = ok ? (uint32_t)axis : 0u;
    for (uint32_t k = 0; ok && k < ax; k++) ok = u.d[k] == b.d[k];
    for (uint32_t k = 0; ok && k < ix.nd; k++) ok = u.d[ax + k] == ix.d[k];
    for (uint32_t k = ax + 1; ok && k < b.nd; k++) ok = u.d[k - 1 + ix.nd] == b.d[k];
    if (!ok) {
        d_free(&b); d_free(&ix); d_free(&u);
        kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_SHAPE: scatter_add shapes do not match");
    }
    for (size_t k = 0; k < ix.n; k++) {
        int64_t j = ix.i[k];
        if (j < 0 || j >= b.d[ax]) {
            d_free(&b); d_free(&ix); d_free(&u);
            kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_BOUNDS: scatter index out of range");
        }
    }
    int64_t bst[TG_MAX] = {0}, s = 1;
    for (uint32_t a = b.nd; a-- > 0;) { bst[a] = s; s *= b.d[a]; }
    int64_t uidx[TG_MAX] = {0};
    for (size_t k = 0; k < u.n; k++) {
        int64_t ii = 0, is = 1;
        for (uint32_t q = ix.nd; q-- > 0;) { ii += uidx[ax + q] * is; is *= ix.d[q]; }
        int64_t j = ix.i[ii];
        if (j < 0 || j >= b.d[ax]) {
            d_free(&b); d_free(&ix); d_free(&u);
            kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_BOUNDS: scatter index out of range");
        }
        int64_t f = 0;
        for (uint32_t a = 0; a < ax; a++) f += uidx[a] * bst[a];
        f += j * bst[ax];
        for (uint32_t a = ax + 1; a < b.nd; a++) f += uidx[a - 1 + ix.nd] * bst[a];
        if (b.isint) {
            int64_t sum = 0;
            if (__builtin_add_overflow(b.i[f], u.i[k], &sum) ||
                (b.dt == KT_DTYPE_I32 && (sum < INT32_MIN || sum > INT32_MAX))) {
                d_free(&b); d_free(&ix); d_free(&u);
                kt_trap(c, KT_ERR_OVERFLOW, 0, "E_TENSOR_OVERFLOW: scatter_add overflows");
            }
            b.i[f] = sum;
        } else {
            /* H3: Accumulate float scatter_add updates in f64; d_store rounds ONCE via RNE. */
            b.f[f] += u.f[k];
        }
        bump(u.nd, u.d, uidx);
    }
    d_free(&ix);
    d_free(&u);
    return d_store(c, &b);
}

KtTensor *kt_tg_scatter_new(KtCtx *c, KtTensor *idx, KtTensor *upd, int64_t axis, KtStorage *dims) {
    uint16_t dt = kt_tensor_dtype(upd);
    if (dt == KT_DTYPE_BOOL) {
        kt_trap(c, KT_ERR_INVALID, 0, "E_TENSOR_DTYPE: scatter_add is not defined on Bool tensors");
    }
    KtTensor *z = is_intlike(dt)
        ? kt_tg_full_i(c, dt, 0, dims)
        : kt_tg_full_f(c, dt, 0.0, dims);
    KtTensor *r = kt_tg_scatter_into(c, z, idx, upd, axis);
    kt_drop(c, &z->h);
    return r;
}

/* ---- elementwise ------------------------------------------------------ */

/* Append `t`'s shape, as "[2, 3]", to the string of `n` bytes in `buf`. */
static size_t put_shape(char *buf, size_t cap, size_t n, const KtTensor *t) {
    uint32_t nd = kt_tensor_ndim(t);
    const int64_t *d = kt_tensor_dims(t);
    for (uint32_t k = 0; k < nd; k++) n += (size_t)snprintf(buf + n, cap - n, "%s%lld", k ? ", " : "[", (long long)d[k]);
    return n + (size_t)snprintf(buf + n, cap - n, nd ? "]" : "[]");
}

/* The operands of an elementwise operation have one shape, as their types
 * say; only kt_tg_broadcast, kt_tg_full_* and kt_tg_scale stretch. The
 * message is the evaluator's (`one_shape` in src/tensor/engine.rs). */
static void one_shape(KtCtx *c, const char *op, const KtTensor *a, const KtTensor *b) {
    uint32_t nd = kt_tensor_ndim(a);
    int same = nd == kt_tensor_ndim(b);
    const int64_t *da = kt_tensor_dims(a), *db = kt_tensor_dims(b);
    for (uint32_t k = 0; same && k < nd; k++) same = da[k] == db[k];
    if (same) return;
    /* The trap message must outlive the heap (a trap frees it). */
    static _Thread_local char msg[96 + 2 * 22 * TG_MAX]; /* room for every dim's 20 digits */
    size_t n = (size_t)snprintf(msg, sizeof msg, "E_TENSOR_SHAPE: `%s` needs tensors of one shape, got ", op);
    n = put_shape(msg, sizeof msg, n, a);
    n += (size_t)snprintf(msg + n, sizeof msg - n, " and ");
    put_shape(msg, sizeof msg, n, b);
    kt_trap(c, KT_ERR_BOUNDS, 0, msg);
}

KtTensor *kt_tg_select(KtCtx *c, KtTensor *cond, KtTensor *a, KtTensor *b) {
    one_shape(c, "select", cond, a);
    one_shape(c, "select", a, b);
    return kt_tensor_select(c, cond, a, b);
}

/* F64 and integer elementwise ops go through the FBIP paths (same libm
 * calls as the oracle). Narrow floats compute in f64 and round once to the
 * dtype, as the oracle does, so they take the dense path. */
static double uop_f(int op, double x) {
    switch (op) {
    case KT_UOP_NEG: return -x;
    case KT_UOP_ABS: return fabs(x);
    case KT_UOP_EXP: return exp(x);
    case KT_UOP_LOG: return log(x);
    case KT_UOP_SQRT: return sqrt(x);
    case KT_UOP_TANH: return tanh(x);
    case KT_UOP_SIN: return sin(x);
    case KT_UOP_COS: return cos(x);
    default: return x > 0.0 || isnan(x) ? x : 0.0;
    }
}

KtTensor *kt_tg_unary(KtCtx *c, KtTensor *t, int op) {
    uint16_t dt = kt_tensor_dtype(t);
    if (dt == KT_DTYPE_F64 || is_intlike(dt)) return kt_tensor_ewise_unary_inplace_or_copy(c, t, (KtTensorUnaryOp)op);
    D x;
    d_load(c, t, &x);
    kt_drop(c, &t->h);
    for (size_t k = 0; k < x.n; k++) x.f[k] = uop_f(op, x.f[k]);
    return d_store(c, &x);
}

KtTensor *kt_tg_binary(KtCtx *c, KtTensor *a, KtTensor *b, int op) {
    static const char *const name[] = {"add", "sub", "mul", "div", "pow"}; /* by KtTensorBinaryOp */
    one_shape(c, name[op], a, b);
    uint16_t dt = kt_tensor_dtype(a);
    if (dt != KT_DTYPE_BF16 && dt != KT_DTYPE_F16) return kt_tensor_ewise_binary_inplace_or_copy(c, a, b, (KtTensorBinaryOp)op);
    if (kt_tensor_dtype(b) != dt) kt_trap(c, KT_ERR_INVALID, 0, "binary op dtype mismatch");
    D x, y;
    d_load(c, a, &x);
    d_load(c, b, &y);
    kt_drop(c, &a->h);
    kt_drop(c, &b->h);
    for (size_t k = 0; k < x.n; k++) {
        double p = x.f[k], q = y.f[k];
        switch (op) {
        case KT_BOP_ADD: x.f[k] = p + q; break;
        case KT_BOP_SUB: x.f[k] = p - q; break;
        case KT_BOP_MUL: x.f[k] = p * q; break;
        case KT_BOP_DIV: x.f[k] = p / q; break;
        default: x.f[k] = pow(p, q); break;
        }
    }
    d_free(&y);
    return d_store(c, &x);
}

/* Every element of `t` times the rank-0 tensor `s` of its dtype. */
KtTensor *kt_tg_scale(KtCtx *c, KtTensor *s, KtTensor *t) {
    uint16_t dt = kt_tensor_dtype(t);
    if (dt != KT_DTYPE_BF16 && dt != KT_DTYPE_F16) return kt_tensor_ewise_binary_inplace_or_copy(c, s, t, KT_BOP_MUL);
    double k = kt_tg_item_f(c, s);
    D x;
    d_load(c, t, &x);
    kt_drop(c, &s->h);
    kt_drop(c, &t->h);
    for (size_t i = 0; i < x.n; i++) x.f[i] = k * x.f[i];
    return d_store(c, &x);
}

KtTensor *kt_tg_compare(KtCtx *c, KtTensor *a, KtTensor *b, int dir) {
    one_shape(c, "compare", a, b);
    D x, y, z;
    d_load(c, a, &x);
    d_load(c, b, &y);
    d_init(c, &z, KT_DTYPE_BOOL, x.nd, x.d);
    for (size_t k = 0; k < z.n; k++) {
        int o = x.isint ? (x.i[k] < y.i[k] ? -1 : x.i[k] > y.i[k]) : numpy_cmp(x.f[k], y.f[k]);
        int r;
        switch (dir) {
        case 0: r = o < 0; break;
        case 1: r = o <= 0; break;
        case 2: r = o == 0; break;
        case 3: r = o != 0; break;
        case 4: r = o > 0; break;
        default: r = o >= 0; break;
        }
        z.i[k] = r;
    }
    d_free(&x);
    d_free(&y);
    return d_store(c, &z);
}

/* ---- softmax, layernorm ---------------------------------------------- */

KtTensor *kt_tg_row_max_detached(KtCtx *c, KtTensor *t) {
    D x;
    d_load(c, t, &x);
    if (x.isint || x.nd != 2) {
        d_free(&x);
        kt_trap(c, KT_ERR_INVALID, 0, "row_max_detached needs a floating-point matrix");
    }
    size_t width = (size_t)x.d[1];
    for (size_t i = 0; i < x.n; i += width) {
        double m = -INFINITY;
        for (size_t j = 0; j < width; j++) {
            double v = x.f[i + j];
            if (isnan(v) || v > m || (v == 0.0 && m == 0.0 && !signbit(v))) m = v;
        }
        for (size_t j = 0; j < width; j++) x.f[i + j] = m;
    }
    return d_store(c, &x);
}

KtTensor *kt_tg_softmax(KtCtx *c, KtTensor *t, int64_t axis) {
    D x;
    d_load(c, t, &x);
    if (x.isint) {
        d_free(&x);
        kt_trap(c, KT_ERR_INVALID, 0, "E_TENSOR_DTYPE: softmax needs a float tensor");
    }
    if (axis < 0 || (uint64_t)axis >= x.nd) {
        d_free(&x);
        kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_SHAPE: softmax needs rank >= 1");
    }
    int64_t d = x.d[axis];
    if (d == 0) return d_store(c, &x);
    int64_t inner = 1;
    for (uint32_t k = (uint32_t)axis + 1; k < x.nd; k++) inner *= x.d[k];
    size_t outer = x.n / (size_t)(d * inner);
    double *e = (double *)tg_alloc(c, (size_t)d, sizeof(double));
    for (size_t o = 0; o < outer; o++) {
        for (int64_t in = 0; in < inner; in++) {
            size_t base = o * (size_t)(d * inner) + (size_t)in;
            size_t best = base;
            for (int64_t k = 1; k < d; k++) {
                size_t p = base + (size_t)(k * inner);
                if (numpy_cmp(x.f[p], x.f[best]) > 0) best = p;
            }
            double m = x.f[best];
            for (int64_t k = 0; k < d; k++) {
                size_t p = base + (size_t)(k * inner);
                e[k] = dt_round(x.dt, exp(dt_round(x.dt, x.f[p] - m)));
            }
            /* FB-2: Pairwise f64 round-once sum matching engine.rs and khlo_eval.c. */
            double s = sum_seq(e, (size_t)d, x.dt, 0);
            for (int64_t k = 0; k < d; k++) x.f[base + (size_t)(k * inner)] = dt_round(x.dt, e[k] / s);
        }
    }
    free(e);
    return d_store(c, &x);
}

KtTensor *kt_tg_layernorm(KtCtx *c, KtTensor *t, KtTensor *gt, KtTensor *bt, double eps) {
    D x, g, b;
    d_load(c, t, &x);
    d_load(c, gt, &g);
    d_load(c, bt, &b);
    if (x.isint || x.nd == 0 || g.nd != 1 || b.nd != 1 || g.d[0] != x.d[x.nd - 1] || b.d[0] != x.d[x.nd - 1]) {
        d_free(&x); d_free(&g); d_free(&b);
        kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_SHAPE: layernorm shapes do not match");
    }
    size_t d = (size_t)x.d[x.nd - 1];
    size_t rows = d ? x.n / d : 0;
    /* Match DType::layernorm_compute. Epsilon arrives in the input
     * dtype, and d_store rounds the final affine result to that dtype. */
    uint16_t compute = (x.dt == KT_DTYPE_F16 || x.dt == KT_DTYPE_BF16) ? KT_DTYPE_F32 : x.dt;
    double dn = dt_round(compute, (double)d), ep = dt_round(x.dt, eps);
    double *xc = (double *)tg_alloc(c, d, sizeof(double));
    double *sq = (double *)tg_alloc(c, d, sizeof(double));
    for (size_t r = 0; r < rows; r++) {
        double *row = x.f + r * d;
        double row_eps = ep;
        if (x.dt == KT_DTYPE_BF16) {
            /* Match DiffGraph::bf16_layernorm. Scaling by a power of
             * two avoids rounding ordinary values before centering. */
            double peak = 0.0;
            int same = 1;
            for (size_t k = 0; k < d; k++) {
                peak = fmax(peak, fabs(row[k]));
                if (row[k] != row[0]) same = 0;
            }
            double shift = peak > 0x1p48 && same ? row[0] : 0.0;
            double scale = peak > 0x1p48 && !same ? 0x1p88 :
                (peak < 0x1p-48 && fabs(ep) < 0x1p-96 ? 0x1p-88 : 1.0);
            for (size_t k = 0; k < d; k++) row[k] = dt_round(compute, (row[k] - shift) / scale);
            row_eps = dt_round(compute, ep / scale / scale);
        }
        /* FB-2: Pairwise f64 round-once sums matching engine.rs and khlo_eval.c. */
        double mu = dt_round(compute, sum_seq(row, d, compute, 0) / dn);
        for (size_t k = 0; k < d; k++) {
            xc[k] = dt_round(compute, row[k] - mu);
            sq[k] = dt_round(compute, xc[k] * xc[k]);
        }
        double var = dt_round(compute, sum_seq(sq, d, compute, 0) / dn);
        double den = dt_round(compute, sqrt(dt_round(compute, var + row_eps)));
        for (size_t k = 0; k < d; k++) {
            double y = dt_round(compute, xc[k] / den);
            y = dt_round(compute, y * g.f[k]);
            row[k] = dt_round(compute, y + b.f[k]);
        }
    }
    free(xc);
    free(sq);
    d_free(&g);
    d_free(&b);
    return d_store(c, &x);
}

/* ---- contractions ----------------------------------------------------- */

static int tg_has(const int64_t *xs, uint32_t n, uint32_t v) {
    for (uint32_t q = 0; q < n; q++) if (xs[q] == (int64_t)v) return 1;
    return 0;
}

static size_t tg_prod(const int64_t *d, uint32_t n) {
    size_t p = 1u;
    for (uint32_t q = 0; q < n; q++) p *= (size_t)d[q];
    return p;
}

/* C[M,N] += A[M,K] x B[K,N], each element summed in ascending k with no FMA:
 * the same bits as the naive triple loop. The j loop has independent lanes,
 * so it vectorizes without reordering any sum; K is tiled to keep the active
 * rows of B in cache, and four terms go into a row of C per pass over it. */
#define TG_GEMM_KT 64u
static void gemm_exact(size_t M, size_t N, size_t K, const double *restrict A, const double *restrict B, double *restrict C) {
    for (size_t k0 = 0; k0 < K; k0 += TG_GEMM_KT) {
        size_t k1 = K - k0 < TG_GEMM_KT ? K : k0 + TG_GEMM_KT;
        for (size_t i = 0; i < M; i++) {
            const double *a = A + i * K;
            double *ci = C + i * N;
            size_t k = k0;
            for (; k + 4u <= k1; k += 4u) {
                const double *b0 = B + k * N, *b1 = b0 + N, *b2 = b1 + N, *b3 = b2 + N;
                double a0 = a[k], a1 = a[k + 1u], a2 = a[k + 2u], a3 = a[k + 3u];
                for (size_t j = 0; j < N; j++) ci[j] = (((ci[j] + a0 * b0[j]) + a1 * b1[j]) + a2 * b2[j]) + a3 * b3[j];
            }
            for (; k < k1; k++) {
                const double *b0 = B + k * N;
                double a0 = a[k];
                for (size_t j = 0; j < N; j++) ci[j] += a0 * b0[j];
            }
        }
    }
}

/* Engine dot_general. a loads as row-major [batch, free, contract] and b as
 * [batch, contract, free], so every contraction is one [M,K] x [K,N] product
 * per batch element whose k runs over the contracting multi-index in
 * row-major order, as the oracle's does. Floats accumulate in f64 and d_store
 * rounds once; integers check every product and partial sum. */
static _Noreturn void dg_trap(KtCtx *c, D *a, D *b, D *o, uint32_t code, const char *msg) {
    d_free(a);
    d_free(b);
    d_free(o);
    kt_trap(c, code, 0, msg);
}

static KtTensor *dg(KtCtx *c, KtTensor *at, KtTensor *bt, uint32_t nb, const int64_t *lb, const int64_t *rb,
                    uint32_t ncn, const int64_t *lc, const int64_t *rc) {
    tg_check(c, at);
    tg_check(c, bt);
    uint32_t ar = at->ndim, br = bt->ndim, nlf = 0, nrf = 0;
    uint32_t pa[2 * TG_MAX], pb[2 * TG_MAX];
    if (nb > TG_MAX || ncn > TG_MAX - nb) kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_SHAPE: dot_general dims");
    for (uint32_t q = 0; q < nb; q++) { pa[q] = (uint32_t)lb[q]; pb[q] = (uint32_t)rb[q]; }
    for (uint32_t k = 0; k < ar; k++) if (!tg_has(lb, nb, k) && !tg_has(lc, ncn, k)) pa[nb + nlf++] = k;
    for (uint32_t q = 0; q < ncn; q++) { pa[nb + nlf + q] = (uint32_t)lc[q]; pb[nb + q] = (uint32_t)rc[q]; }
    for (uint32_t k = 0; k < br; k++) if (!tg_has(rb, nb, k) && !tg_has(rc, ncn, k)) pb[nb + ncn + nrf++] = k;
    /* Each side's batch and contracting axes are distinct and in range exactly when its counts add up. */
    if (nb + nlf + ncn != ar || nb + ncn + nrf != br) kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_SHAPE: dot_general dims");
    D a, b, o = {0};
    d_load_perm(c, at, pa, &a);
    d_load_perm(c, bt, pb, &b);
    if (a.dt != b.dt || a.dt == KT_DTYPE_BOOL) dg_trap(c, &a, &b, &o, KT_ERR_INVALID, "E_TENSOR_DTYPE: invalid contraction dtype");
    for (uint32_t q = 0; q < ncn; q++)
        if (a.d[nb + nlf + q] != b.d[nb + q]) dg_trap(c, &a, &b, &o, KT_ERR_BOUNDS, "E_TENSOR_SHAPE: contracting dims differ");
    for (uint32_t q = 0; q < nb; q++)
        if (a.d[q] != b.d[q]) dg_trap(c, &a, &b, &o, KT_ERR_BOUNDS, "E_TENSOR_SHAPE: batch dims differ");
    int64_t od[2 * TG_MAX] = {0};
    memcpy(od, a.d, (nb + nlf) * sizeof od[0]);
    memcpy(od + nb + nlf, b.d + nb + ncn, nrf * sizeof od[0]);
    d_init(c, &o, a.dt, nb + nlf + nrf, od);
    /* The contracting extent keeps its own cap: an empty output does not excuse an overflowing K. */
    size_t K = 0;
    if (numel_try(ncn, a.d + nb + nlf, &K) != 0)
        dg_trap(c, &a, &b, &o, KT_ERR_OVERFLOW, "E_TENSOR_OVERFLOW: tensor element count overflows");
    if (o.n && K) {
        size_t M = tg_prod(a.d + nb, nlf), N = tg_prod(b.d + nb + ncn, nrf);
        int i32 = a.dt == KT_DTYPE_I32;
        for (size_t t = 0; t < o.n / (M * N); t++) {
            if (!a.isint) {
                gemm_exact(M, N, K, a.f + t * M * K, b.f + t * K * N, o.f + t * M * N);
                continue;
            }
            const int64_t *x = a.i + t * M * K, *y = b.i + t * K * N;
            for (size_t i = 0; i < M; i++) {
                for (size_t j = 0; j < N; j++) {
                    int64_t acc = 0, p = 0;
                    for (size_t k = 0; k < K; k++) {
                        if (__builtin_mul_overflow(x[i * K + k], y[k * N + j], &p) || (i32 && (p < INT32_MIN || p > INT32_MAX)) ||
                            __builtin_add_overflow(acc, p, &acc) || (i32 && (acc < INT32_MIN || acc > INT32_MAX)))
                            dg_trap(c, &a, &b, &o, KT_ERR_OVERFLOW, "E_TENSOR_OVERFLOW: dot_general");
                    }
                    o.i[(t * M + i) * N + j] = acc;
                }
            }
        }
    }
    d_free(&a);
    d_free(&b);
    return d_store(c, &o);
}

KtTensor *kt_tg_matmul(KtCtx *c, KtTensor *a, KtTensor *b) {
    if (kt_tensor_ndim(a) != 2 || kt_tensor_ndim(b) != 2) kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_SHAPE: matmul expects matrices");
#if (defined(__APPLE__) && defined(KT_USE_ACCELERATE)) || defined(KT_USE_OPENBLAS)
    /* `[numerical] backend = "accelerate" | "openblas"`: the fast contraction
     * runs on CBLAS (its summation order is the library's). */
    if (kt_tensor_get_backend() != KT_BACKEND_REFERENCE && kt_tensor_dtype(a) == kt_tensor_dtype(b) &&
        (kt_tensor_dtype(a) == KT_DTYPE_F64 || kt_tensor_dtype(a) == KT_DTYPE_F32))
        return kt_tensor_matmul(c, a, b);
#endif
    int64_t lc[1] = {1}, rc[1] = {0};
    return dg(c, a, b, 0, NULL, NULL, 1, lc, rc);
}

KtTensor *kt_tg_bmm(KtCtx *c, KtTensor *a, KtTensor *b) {
    if (kt_tensor_ndim(a) != 3 || kt_tensor_ndim(b) != 3) kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_SHAPE: bmm expects rank-3 operands");
    int64_t lb[1] = {0}, rb[1] = {0}, lc[1] = {2}, rc[1] = {1};
    return dg(c, a, b, 1, lb, rb, 1, lc, rc);
}

double kt_tg_dot_f(KtCtx *c, KtTensor *a, KtTensor *b) {
    if (kt_tensor_ndim(a) != 1 || kt_tensor_ndim(b) != 1) kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_SHAPE: dot expects rank-1 operands");
    int64_t lc[1] = {0}, rc[1] = {0};
    KtTensor *r = dg(c, a, b, 0, NULL, NULL, 1, lc, rc);
    double v = kt_tg_item_f(c, r);
    kt_drop(c, &r->h);
    return v;
}

int64_t kt_tg_dot_i(KtCtx *c, KtTensor *a, KtTensor *b) {
    if (kt_tensor_ndim(a) != 1 || kt_tensor_ndim(b) != 1) kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_SHAPE: dot expects rank-1 operands");
    int64_t lc[1] = {0}, rc[1] = {0};
    KtTensor *r = dg(c, a, b, 0, NULL, NULL, 1, lc, rc);
    int64_t v = kt_tg_item_i(c, r);
    kt_drop(c, &r->h);
    return v;
}

KtTensor *kt_tg_dot_general(KtCtx *c, KtTensor *a, KtTensor *b, KtStorage *lc, KtStorage *rc, KtStorage *lb, KtStorage *rb) {
    if (arr_len(lc) != arr_len(rc) || arr_len(lb) != arr_len(rb)) kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_SHAPE: dot_general dims");
#if (defined(__APPLE__) && defined(KT_USE_ACCELERATE)) || defined(KT_USE_OPENBLAS)
    if (kt_tensor_get_backend() != KT_BACKEND_REFERENCE &&
        arr_len(lb) == 0 && arr_len(lc) == 1 &&
        kt_tensor_ndim(a) == 2 && kt_tensor_ndim(b) == 2 &&
        kt_tensor_dtype(a) == kt_tensor_dtype(b) &&
        (kt_tensor_dtype(a) == KT_DTYPE_F64 || kt_tensor_dtype(a) == KT_DTYPE_F32)) {
        int64_t lca = arr_i64(lc)[0];
        int64_t rca = arr_i64(rc)[0];
        if ((lca == 0 || lca == 1) && (rca == 0 || rca == 1)) {
            KtTensor *ta = (lca == 0) ? kt_tensor_view_transpose(c, a, 0u, 1u) : NULL;
            KtTensor *tb = (rca == 1) ? kt_tensor_view_transpose(c, b, 0u, 1u) : NULL;
            KtTensor *res = kt_tensor_matmul(c, ta ? ta : a, tb ? tb : b);
            if (ta) kt_drop(c, &ta->h);
            if (tb) kt_drop(c, &tb->h);
            return res;
        }
    }
#endif
    return dg(c, a, b, (uint32_t)arr_len(lb), arr_i64(lb), arr_i64(rb), (uint32_t)arr_len(lc), arr_i64(lc), arr_i64(rc));
}

static int conv_src(int64_t o, int64_t k, int64_t stride, int64_t pad, int64_t size, int64_t *pos) {
    *pos = o * stride + k - pad;
    return *pos >= 0 && *pos < size;
}

typedef struct { int64_t sh, sw, ph, pw; } Cfg;

static Cfg cfg_of(KtCtx *c, KtStorage *cfg) {
    if (arr_len(cfg) != 6) kt_trap(c, KT_ERR_INVALID, 0, "conv2d config");
    const int64_t *v = arr_i64(cfg);
    Cfg r = {v[0], v[1], v[2], v[4]};
    return r;
}

KtTensor *kt_tg_conv2d(KtCtx *c, KtTensor *xt, KtTensor *wt, KtStorage *cfgs) {
    Cfg cf = cfg_of(c, cfgs);
    const int64_t *cv = arr_i64(cfgs);
    D x, w, y;
    d_load(c, xt, &x);
    d_load(c, wt, &w);
    if (x.dt == KT_DTYPE_BOOL || w.dt == KT_DTYPE_BOOL || x.dt != w.dt) {
        d_free(&x);
        d_free(&w);
        kt_trap(c, KT_ERR_INVALID, 0, "E_TENSOR_DTYPE: conv2d requires matching numeric tensors");
    }
    if (x.nd != 4 || w.nd != 4 || x.d[1] != w.d[1]) {
        d_free(&x);
        d_free(&w);
        kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_SHAPE: conv2d shapes");
    }
    int64_t n = x.d[0], ci = x.d[1], h = x.d[2], wd = x.d[3], co = w.d[0], kh = w.d[2], kw = w.d[3];
    if (kh <= 0 || kw <= 0 || cf.sh <= 0 || cf.sw <= 0 || h + cv[2] + cv[3] < kh || wd + cv[4] + cv[5] < kw) {
        d_free(&x);
        d_free(&w);
        kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_SHAPE: conv2d shapes");
    }
    int64_t ho = (h + cv[2] + cv[3] - kh) / cf.sh + 1, wo = (wd + cv[4] + cv[5] - kw) / cf.sw + 1;
    int64_t od[4] = {n, co, ho, wo};
    d_init(c, &y, x.dt, 4, od);
    size_t k = 0;
    for (int64_t b = 0; b < n; b++)
        for (int64_t o = 0; o < co; o++)
            for (int64_t i = 0; i < ho; i++)
                for (int64_t j = 0; j < wo; j++) {
                    if (!x.isint) {
                        /* The float loop holds nothing of the integer one, which keeps it fast. */
                        double acc = 0.0;
                        for (int64_t cc = 0; cc < ci; cc++)
                            for (int64_t p = 0; p < kh; p++)
                                for (int64_t q = 0; q < kw; q++) {
                                    int64_t hh, ww;
                                    double xv = 0.0;
                                    if (conv_src(i, p, cf.sh, cf.ph, h, &hh) && conv_src(j, q, cf.sw, cf.pw, wd, &ww))
                                        xv = x.f[((b * ci + cc) * h + hh) * wd + ww];
                                    acc += xv * w.f[((o * ci + cc) * kh + p) * kw + q];
                                }
                        y.f[k++] = dt_round(x.dt, acc);
                        continue;
                    }
                    int64_t iacc = 0;
                    for (int64_t cc = 0; cc < ci; cc++)
                        for (int64_t p = 0; p < kh; p++)
                            for (int64_t q = 0; q < kw; q++) {
                                int64_t hh, ww;
                                int in = conv_src(i, p, cf.sh, cf.ph, h, &hh) && conv_src(j, q, cf.sw, cf.pw, wd, &ww);
                                size_t xi = in ? (size_t)(((b * ci + cc) * h + hh) * wd + ww) : 0;
                                size_t wi = (size_t)(((o * ci + cc) * kh + p) * kw + q);
                                /* Stepwise, so an intermediate overflow traps as the evaluator does. */
                                int64_t prod = 0, sum = 0;
                                if (__builtin_mul_overflow(in ? x.i[xi] : 0, w.i[wi], &prod) ||
                                    (x.dt == KT_DTYPE_I32 && (prod < INT32_MIN || prod > INT32_MAX)) ||
                                    __builtin_add_overflow(iacc, prod, &sum) ||
                                    (x.dt == KT_DTYPE_I32 && (sum < INT32_MIN || sum > INT32_MAX))) {
                                    d_free(&x);
                                    d_free(&w);
                                    d_free(&y);
                                    kt_trap(c, KT_ERR_OVERFLOW, 0, "E_TENSOR_OVERFLOW: conv2d overflows");
                                }
                                iacc = sum;
                            }
                    y.i[k++] = iacc;
                }
    d_free(&x);
    d_free(&w);
    return d_store(c, &y);
}

KtTensor *kt_tg_conv2d_bi(KtCtx *c, KtTensor *gt, KtTensor *wt, KtStorage *cfgs, KtStorage *hw) {
    Cfg cf = cfg_of(c, cfgs);
    D g, w, x;
    d_load(c, gt, &g);
    d_load(c, wt, &w);
    int64_t n = g.d[0], co = w.d[0], ci = w.d[1], kh = w.d[2], kw = w.d[3], ho = g.d[2], wo = g.d[3];
    int64_t h = arr_i64(hw)[0], wd = arr_i64(hw)[1];
    int64_t xd[4] = {n, ci, h, wd};
    d_init(c, &x, g.dt, 4, xd);
    for (int64_t b = 0; b < n; b++)
        for (int64_t o = 0; o < co; o++)
            for (int64_t i = 0; i < ho; i++)
                for (int64_t j = 0; j < wo; j++) {
                    double gv = g.f[((b * co + o) * ho + i) * wo + j];
                    for (int64_t cc = 0; cc < ci; cc++)
                        for (int64_t p = 0; p < kh; p++)
                            for (int64_t q = 0; q < kw; q++) {
                                int64_t hh, ww;
                                if (conv_src(i, p, cf.sh, cf.ph, h, &hh) && conv_src(j, q, cf.sw, cf.pw, wd, &ww)) {
                                    int64_t k = ((b * ci + cc) * h + hh) * wd + ww;
                                    x.f[k] += gv * w.f[((o * ci + cc) * kh + p) * kw + q];
                                }
                            }
                }
    for (size_t idx = 0; idx < x.n; idx++) x.f[idx] = dt_round(g.dt, x.f[idx]);
    d_free(&g);
    d_free(&w);
    return d_store(c, &x);
}

KtTensor *kt_tg_conv2d_bw(KtCtx *c, KtTensor *xt, KtTensor *gt, KtStorage *cfgs, KtStorage *hw) {
    Cfg cf = cfg_of(c, cfgs);
    D x, g, w;
    d_load(c, xt, &x);
    d_load(c, gt, &g);
    int64_t n = x.d[0], ci = x.d[1], h = x.d[2], wd = x.d[3], co = g.d[1], ho = g.d[2], wo = g.d[3];
    int64_t kh = arr_i64(hw)[0], kw = arr_i64(hw)[1];
    int64_t wdims[4] = {co, ci, kh, kw};
    d_init(c, &w, x.dt, 4, wdims);
    size_t k = 0;
    for (int64_t o = 0; o < co; o++)
        for (int64_t cc = 0; cc < ci; cc++)
            for (int64_t p = 0; p < kh; p++)
                for (int64_t q = 0; q < kw; q++) {
                    double acc = 0.0;
                    for (int64_t b = 0; b < n; b++)
                        for (int64_t i = 0; i < ho; i++)
                            for (int64_t j = 0; j < wo; j++) {
                                int64_t hh, ww;
                                double xv = 0.0;
                                if (conv_src(i, p, cf.sh, cf.ph, h, &hh) && conv_src(j, q, cf.sw, cf.pw, wd, &ww))
                                    xv = x.f[((b * ci + cc) * h + hh) * wd + ww];
                                acc += g.f[((b * co + o) * ho + i) * wo + j] * xv;
                            }
                    w.f[k++] = dt_round(x.dt, acc);
                }
    d_free(&x);
    d_free(&g);
    return d_store(c, &w);
}

/* ---- reductions ------------------------------------------------------- */

double kt_tg_sum_f(KtCtx *c, KtTensor *t, int strict) {
    D x;
    d_load(c, t, &x);
    if (x.isint) {
        d_free(&x);
        kt_trap(c, KT_ERR_INVALID, 0, "E_TENSOR_DTYPE: float sum requires a float tensor");
    }
    double r = sum_seq(x.f, x.n, x.dt, strict);
    d_free(&x);
    return r;
}

int64_t kt_tg_sum_i(KtCtx *c, KtTensor *t) {
    D x;
    d_load(c, t, &x);
    if (x.dt != KT_DTYPE_I64 && x.dt != KT_DTYPE_I32) {
        d_free(&x);
        kt_trap(c, KT_ERR_INVALID, 0, "E_TENSOR_DTYPE: sum is not defined on Bool tensors");
    }
    int64_t acc = 0;
    for (size_t k = 0; k < x.n; k++) {
        if (__builtin_add_overflow(acc, x.i[k], &acc) ||
            (x.dt == KT_DTYPE_I32 && (acc < INT32_MIN || acc > INT32_MAX))) {
            d_free(&x);
            kt_trap(c, KT_ERR_OVERFLOW, 0, "E_TENSOR_OVERFLOW: sum overflows");
        }
    }
    d_free(&x);
    return acc;
}

KtTensor *kt_tg_sum_axes(KtCtx *c, KtTensor *t, KtStorage *axes, int strict) {
    D x, y;
    d_load(c, t, &x);
    int red[TG_MAX] = {0};
    for (size_t k = 0; k < arr_len(axes); k++) {
        int64_t a = arr_i64(axes)[k];
        if (a < 0 || (uint64_t)a >= x.nd || red[a]) {
            d_free(&x);
            kt_trap(c, KT_ERR_BOUNDS, 0, "E_TENSOR_SHAPE: invalid or repeated axis");
        }
        red[a] = 1;
    }
    sum_axes_dense(c, &x, red, strict, &y);
    d_free(&x);
    return d_store(c, &y);
}

static size_t argmax_dense(const D *x) {
    size_t best = 0;
    for (size_t k = 1; k < x->n; k++) {
        int o = x->isint ? (x->i[k] > x->i[best]) - (x->i[k] < x->i[best]) : numpy_cmp(x->f[k], x->f[best]);
        if (o > 0) best = k;
    }
    return best;
}

double kt_tg_max_f(KtCtx *c, KtTensor *t) {
    D x;
    d_load(c, t, &x);
    double v = x.n ? x.f[argmax_dense(&x)] : 0.0;
    d_free(&x);
    return v;
}

int64_t kt_tg_max_i(KtCtx *c, KtTensor *t) {
    D x;
    d_load(c, t, &x);
    int64_t v = x.n ? x.i[argmax_dense(&x)] : 0;
    d_free(&x);
    return v;
}

int64_t kt_tg_argmax(KtCtx *c, KtTensor *t) {
    D x;
    d_load(c, t, &x);
    int64_t v = x.n ? (int64_t)argmax_dense(&x) : 0;
    d_free(&x);
    return v;
}

double kt_tg_mean_f(KtCtx *c, KtTensor *t) {
    D x;
    d_load(c, t, &x);
    if (x.isint) {
        d_free(&x);
        kt_trap(c, KT_ERR_INVALID, 0, "E_TENSOR_DTYPE: mean requires a float tensor");
    }
    double s = sum_seq(x.f, x.n, x.dt, 1);
    double r = dt_round(x.dt, s / dt_round(x.dt, (double)x.n));
    d_free(&x);
    return r;
}

/* ---- Show, Law Zero order --------------------------------------------- */

typedef struct { char *p; size_t n, cap; } Buf;

static void put(KtCtx *c, Buf *b, const char *s, size_t n) {
    if (b->n + n + 1 > b->cap) {
        size_t cap = (b->cap ? b->cap * 2 : 64) + n;
        char *q = (char *)realloc(b->p, cap);
        if (!q) kt_trap(c, KT_ERR_OOM, 0, "out of memory");
        b->p = q;
        b->cap = cap;
    }
    memcpy(b->p + b->n, s, n);
    b->n += n;
}

static void put_str(KtCtx *c, Buf *b, KtStorage *s) {
    put(c, b, (const char *)s->data, (size_t)s->bytes);
    kt_drop(c, &s->h);
}

static void show_elem(KtCtx *c, Buf *b, const D *x, size_t k) {
    switch (x->dt) {
    case KT_DTYPE_F64: put_str(c, b, kt_show_float(c, x->f[k])); break;
    case KT_DTYPE_F32: case KT_DTYPE_BF16: case KT_DTYPE_F16: put_str(c, b, kt_show_f32(c, (float)x->f[k])); break;
    case KT_DTYPE_BOOL: put(c, b, x->i[k] ? "true" : "false", x->i[k] ? 4 : 5); break;
    default: put_str(c, b, kt_show_int(c, x->i[k])); break;
    }
}

static void show_rec(KtCtx *c, Buf *b, const D *x, uint32_t ax, size_t base, size_t stride) {
    put(c, b, "[", 1);
    size_t inner = stride / (size_t)(x->d[ax] ? x->d[ax] : 1);
    for (int64_t i = 0; i < x->d[ax]; i++) {
        if (i) put(c, b, ", ", 2);
        if (ax + 1 == x->nd) show_elem(c, b, x, base + (size_t)i);
        else show_rec(c, b, x, ax + 1, base + (size_t)i * inner, inner);
    }
    put(c, b, "]", 1);
}

KtStorage *kt_tg_show(KtCtx *c, KtTensor *t) {
    D x;
    d_load(c, t, &x);
    Buf b = {NULL, 0, 0};
    put(c, &b, "tensor(", 7);
    if (x.nd == 0) show_elem(c, &b, &x, 0);
    else show_rec(c, &b, &x, 0, 0, x.n);
    put(c, &b, ")", 1);
    KtStorage *s = kt_str_new(c, b.p, b.n);
    free(b.p);
    d_free(&x);
    return s;
}

int kt_tg_eq(KtTensor *a, KtTensor *b) { return kt_tensor_cmp(a, b) == 0; }

int64_t kt_tg_cmp(KtTensor *a, KtTensor *b) {
    int r = kt_tensor_cmp(a, b);
    return r < 0 ? -1 : (r > 0 ? 1 : 0);
}

int kt_tg_same_bits(double a, double b) { return memcmp(&a, &b, sizeof a) == 0; }
