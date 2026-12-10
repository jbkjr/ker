#if defined(__clang__)
# pragma STDC FP_CONTRACT OFF
#endif
#include "khlo_eval.h"
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int i64_add_ok(int64_t a, int64_t b, int64_t *out) {
    if ((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b)) return 0;
    *out = a + b;
    return 1;
}

static int i64_sub_ok(int64_t a, int64_t b, int64_t *out) {
    if ((b < 0 && a > INT64_MAX + b) || (b > 0 && a < INT64_MIN + b)) return 0;
    *out = a - b;
    return 1;
}

static int i64_mul_ok(int64_t a, int64_t b, int64_t *out) {
    if (a == 0 || b == 0) { *out = 0; return 1; }
    if ((a == -1 && b == INT64_MIN) || (b == -1 && a == INT64_MIN)) return 0;
    if (a > 0) {
        if (b > 0) { if (a > INT64_MAX / b) return 0; }
        else       { if (b < INT64_MIN / a) return 0; }
    } else {
        if (b > 0) { if (a < INT64_MIN / b) return 0; }
        else       { if (b < INT64_MAX / a) return 0; }
    }
    *out = a * b;
    return 1;
}

/* Locked v1.1-rc2 pairwise recursive summation in f64 (bit-identical to engine.rs). */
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

#define KHLO_WHILE_MAX_ITERS 10000000u

static void ev_err(char *buf, size_t cap, const char *msg) {
    if (buf && cap > 0u) snprintf(buf, cap, "%s", msg);
}

/* =========================================================================
 * Element Load / Store Helpers (All 7 DTypes)
 * ========================================================================= */

static double load_f64(const uint8_t *p, uint32_t dt, uint64_t idx) {
    switch (dt) {
    case KA_DTYPE_F64: { double v; memcpy(&v, p + idx * 8u, 8u); return v; }
    case KA_DTYPE_F32: { float v; memcpy(&v, p + idx * 4u, 4u); return (double)v; }
    case KA_DTYPE_BF16: { uint16_t b; memcpy(&b, p + idx * 2u, 2u); return (double)khlo_bf16_to_f32(b); }
    case KA_DTYPE_F16: { uint16_t h; memcpy(&h, p + idx * 2u, 2u); return (double)khlo_f16_to_f32(h); }
    case KA_DTYPE_I64: { int64_t v; memcpy(&v, p + idx * 8u, 8u); return (double)v; }
    case KA_DTYPE_I32: { int32_t v; memcpy(&v, p + idx * 4u, 4u); return (double)v; }
    case KA_DTYPE_BOOL: return p[idx] ? 1.0 : 0.0;
    default: return 0.0;
    }
}

static void store_f64(uint8_t *p, uint32_t dt, uint64_t idx, double v) {
    switch (dt) {
    case KA_DTYPE_F64: memcpy(p + idx * 8u, &v, 8u); break;
    case KA_DTYPE_F32: { float f = (float)v; memcpy(p + idx * 4u, &f, 4u); break; }
    case KA_DTYPE_BF16: { uint16_t b = khlo_f64_to_bf16(v); memcpy(p + idx * 2u, &b, 2u); break; }
    case KA_DTYPE_F16: { uint16_t h = khlo_f64_to_f16(v); memcpy(p + idx * 2u, &h, 2u); break; }
    case KA_DTYPE_I64: { int64_t x = (int64_t)v; memcpy(p + idx * 8u, &x, 8u); break; }
    case KA_DTYPE_I32: { int32_t x = (int32_t)v; memcpy(p + idx * 4u, &x, 4u); break; }
    case KA_DTYPE_BOOL: p[idx] = (v != 0.0) ? 1u : 0u; break;
    default: break;
    }
}

static int64_t load_i64(const uint8_t *p, uint32_t dt, uint64_t idx) {
    switch (dt) {
    case KA_DTYPE_I64: { int64_t v; memcpy(&v, p + idx * 8u, 8u); return v; }
    case KA_DTYPE_I32: { int32_t v; memcpy(&v, p + idx * 4u, 4u); return (int64_t)v; }
    case KA_DTYPE_BOOL: return p[idx] ? 1 : 0;
    default: return (int64_t)load_f64(p, dt, idx);
    }
}

static void store_i64(uint8_t *p, uint32_t dt, uint64_t idx, int64_t v) {
    switch (dt) {
    case KA_DTYPE_I64: memcpy(p + idx * 8u, &v, 8u); break;
    case KA_DTYPE_I32: { int32_t x = (int32_t)v; memcpy(p + idx * 4u, &x, 4u); break; }
    case KA_DTYPE_BOOL: p[idx] = (v != 0) ? 1u : 0u; break;
    default: store_f64(p, dt, idx, (double)v); break;
    }
}

static void compute_strides(const KhloType *t, uint64_t strides[KER_ACCEL_MAX_RANK]) {
    uint64_t s = 1u;
    for (uint32_t i = t->rank; i > 0u; i--) {
        strides[i - 1u] = s;
        s *= (uint64_t)t->dims[i - 1u];
    }
}

static void unravel_index(uint64_t flat, const KhloType *t, uint64_t coords[KER_ACCEL_MAX_RANK]) {
    for (uint32_t i = t->rank; i > 0u; i--) {
        uint64_t d = (uint64_t)t->dims[i - 1u];
        coords[i - 1u] = (d > 0u) ? (flat % d) : 0u;
        flat = (d > 0u) ? (flat / d) : 0u;
    }
}

static uint64_t ravel_index(const uint64_t coords[KER_ACCEL_MAX_RANK],
                            const uint64_t strides[KER_ACCEL_MAX_RANK], uint32_t rank) {
    uint64_t off = 0u;
    for (uint32_t i = 0; i < rank; i++) off += coords[i] * strides[i];
    return off;
}

static void apply_binary_elem(KhloOpKind kind, uint32_t dt,
                              const uint8_t *a, uint64_t ia,
                              const uint8_t *b, uint64_t ib,
                              uint8_t *out, uint64_t io) {
    if (dt == KA_DTYPE_BOOL) {
        uint8_t x = a[ia] ? 1u : 0u;
        uint8_t y = b[ib] ? 1u : 0u;
        uint8_t r = 0u;
        switch (kind) {
        case KHLO_OP_AND: case KHLO_OP_MULTIPLY: case KHLO_OP_MINIMUM: r = x & y; break;
        case KHLO_OP_OR:  case KHLO_OP_ADD:      case KHLO_OP_MAXIMUM: r = x | y; break;
        default: r = 0u; break;
        }
        out[io] = r;
        return;
    }
    if (khlo_dtype_is_int(dt)) {
        int64_t x = load_i64(a, dt, ia);
        int64_t y = load_i64(b, dt, ib);
        int64_t r = 0;
        switch (kind) {
        case KHLO_OP_ADD:      r = (int64_t)((uint64_t)x + (uint64_t)y); break;
        case KHLO_OP_SUBTRACT: r = (int64_t)((uint64_t)x - (uint64_t)y); break;
        case KHLO_OP_MULTIPLY: r = (int64_t)((uint64_t)x * (uint64_t)y); break;
        case KHLO_OP_DIVIDE:   r = (y == 0) ? 0 : ((x == INT64_MIN && y == -1) ? INT64_MIN : (x / y)); break;
        case KHLO_OP_MAXIMUM:  r = (x > y) ? x : y; break;
        case KHLO_OP_MINIMUM:  r = (x < y) ? x : y; break;
        case KHLO_OP_AND:      r = x & y; break;
        case KHLO_OP_OR:       r = x | y; break;
        default: r = 0; break;
        }
        store_i64(out, dt, io, r);
        return;
    }
    double x = load_f64(a, dt, ia);
    double y = load_f64(b, dt, ib);
    double r = 0.0;
    switch (kind) {
    case KHLO_OP_ADD:      r = x + y; break;
    case KHLO_OP_SUBTRACT: r = x - y; break;
    case KHLO_OP_MULTIPLY: r = x * y; break;
    case KHLO_OP_DIVIDE:   r = x / y; break;
    case KHLO_OP_POWER:    r = pow(x, y); break;
    case KHLO_OP_MAXIMUM:
        if (isnan(x) || isnan(y)) r = NAN;
        else r = (x > y || (x == 0.0 && y == 0.0 && !signbit(x))) ? x : y;
        break;
    case KHLO_OP_MINIMUM:
        if (isnan(x) || isnan(y)) r = NAN;
        else r = (x < y || (x == 0.0 && y == 0.0 && signbit(x))) ? x : y;
        break;
    default: r = 0.0; break;
    }
    store_f64(out, dt, io, r);
}

typedef struct {
    uint8_t *data;
    int      owned;
} Slot;

static int32_t eval_block(const KhloModule *mod, const KhloBlock *blk,
                          Slot *slots, char *err_buf, size_t err_cap);

static uint8_t *alloc_val(const KhloModule *mod, uint32_t vid, Slot *slots) {
    uint64_t nb = 0;
    if (!khlo_type_nbytes(&mod->values[vid], &nb)) return NULL;
    size_t sz = (nb > 0u) ? (size_t)nb : 1u;
    uint8_t *buf = (uint8_t *)calloc(1u, sz);
    if (!buf) return NULL;
    if (slots[vid].owned) free(slots[vid].data);
    slots[vid].data = buf;
    slots[vid].owned = 1;
    return buf;
}

static int32_t eval_op(const KhloModule *mod, const KhloOp *op,
                       Slot *slots, char *err_buf, size_t err_cap) {
    if (op->kind == KHLO_OP_WHILE) {
        uint32_t k = op->n_inputs;
        const KhloBlock *cond = op->u.while_op.cond;
        const KhloBlock *body = op->u.while_op.body;
        /* Initialize loop state buffers */
        uint8_t **state = (uint8_t **)calloc(k, sizeof *state);
        if (!state) { ev_err(err_buf, err_cap, "khlo_eval: oom"); return KA_E_OOM; }
        for (uint32_t i = 0; i < k; i++) {
            uint64_t nb = 0;
            (void)khlo_type_nbytes(&mod->values[op->inputs[i]], &nb);
            state[i] = (uint8_t *)calloc(1u, nb ? (size_t)nb : 1u);
            if (!state[i]) {
                for (uint32_t j = 0; j < i; j++) free(state[j]);
                free(state);
                ev_err(err_buf, err_cap, "khlo_eval: oom");
                return KA_E_OOM;
            }
            if (nb > 0u) memcpy(state[i], slots[op->inputs[i]].data, (size_t)nb);
        }
        uint32_t iter = 0;
        int32_t rc = KA_OK;
        for (;;) {
            /* Run cond */
            for (uint32_t i = 0; i < k; i++) {
                uint32_t aid = cond->arg_ids[i];
                if (slots[aid].owned) free(slots[aid].data);
                slots[aid].data = state[i];
                slots[aid].owned = 0;
            }
            rc = eval_block(mod, cond, slots, err_buf, err_cap);
            if (rc != KA_OK) break;
            uint8_t keep_going = slots[cond->ret_ids[0]].data[0];
            if (!keep_going) break;
            if (++iter > KHLO_WHILE_MAX_ITERS) {
                ev_err(err_buf, err_cap, "khlo_eval: while loop exceeded max iterations");
                rc = KA_E_TIMEOUT;
                break;
            }
            /* Run body */
            for (uint32_t i = 0; i < k; i++) {
                uint32_t aid = body->arg_ids[i];
                if (slots[aid].owned) free(slots[aid].data);
                slots[aid].data = state[i];
                slots[aid].owned = 0;
            }
            rc = eval_block(mod, body, slots, err_buf, err_cap);
            if (rc != KA_OK) break;
            /* Copy body returns into next state */
            uint8_t **next_state = (uint8_t **)calloc(k, sizeof *next_state);
            if (!next_state) { rc = KA_E_OOM; break; }
            for (uint32_t i = 0; i < k; i++) {
                uint32_t rid = body->ret_ids[i];
                uint64_t nb = 0;
                (void)khlo_type_nbytes(&mod->values[rid], &nb);
                next_state[i] = (uint8_t *)calloc(1u, nb ? (size_t)nb : 1u);
                if (!next_state[i]) {
                    for (uint32_t j = 0; j < i; j++) free(next_state[j]);
                    free(next_state);
                    rc = KA_E_OOM;
                    break;
                }
                if (nb > 0u) memcpy(next_state[i], slots[rid].data, (size_t)nb);
            }
            if (rc != KA_OK) break;
            for (uint32_t i = 0; i < k; i++) free(state[i]);
            free(state);
            state = next_state;
        }
        if (rc == KA_OK) {
            for (uint32_t i = 0; i < k; i++) {
                uint32_t rid = op->results[i];
                if (slots[rid].owned) free(slots[rid].data);
                slots[rid].data = state[i];
                slots[rid].owned = 1;
            }
            free(state);
        } else {
            for (uint32_t i = 0; i < k; i++) free(state[i]);
            free(state);
        }
        return rc;
    }

    uint32_t rvid = op->results[0];
    const KhloType *rt = &mod->values[rvid];
    uint64_t rnumel = 0, rnbytes = 0;
    (void)khlo_type_numel(rt, &rnumel);
    (void)khlo_type_nbytes(rt, &rnbytes);
    size_t resz = khlo_dtype_size(rt->dtype);
    uint8_t *out = alloc_val(mod, rvid, slots);
    if (!out) { ev_err(err_buf, err_cap, "khlo_eval: oom"); return KA_E_OOM; }

    switch (op->kind) {
    case KHLO_OP_CONSTANT:
        if (op->u.constant.is_splat) {
            for (uint64_t i = 0; i < rnumel; i++) {
                memcpy(out + i * resz, op->u.constant.splat_bytes, resz);
            }
        } else if (rnbytes > 0u) {
            memcpy(out, op->u.constant.data, (size_t)rnbytes);
        }
        return KA_OK;

    case KHLO_OP_ADD: case KHLO_OP_SUBTRACT: case KHLO_OP_MULTIPLY: case KHLO_OP_DIVIDE:
    case KHLO_OP_POWER: case KHLO_OP_MAXIMUM: case KHLO_OP_MINIMUM: case KHLO_OP_AND: case KHLO_OP_OR: {
        const uint8_t *a = slots[op->inputs[0]].data;
        const uint8_t *b = slots[op->inputs[1]].data;
        for (uint64_t i = 0; i < rnumel; i++) {
            apply_binary_elem(op->kind, rt->dtype, a, i, b, i, out, i);
        }
        return KA_OK;
    }

    case KHLO_OP_NEGATE: case KHLO_OP_ABS: case KHLO_OP_EXPONENTIAL: case KHLO_OP_LOG:
    case KHLO_OP_SQRT: case KHLO_OP_TANH: case KHLO_OP_SINE: case KHLO_OP_COSINE: case KHLO_OP_NOT: {
        const uint8_t *a = slots[op->inputs[0]].data;
        for (uint64_t i = 0; i < rnumel; i++) {
            if (op->kind == KHLO_OP_NOT) {
                if (rt->dtype == KA_DTYPE_BOOL) out[i] = a[i] ? 0u : 1u;
                else store_i64(out, rt->dtype, i, ~load_i64(a, rt->dtype, i));
            } else if (khlo_dtype_is_int(rt->dtype)) {
                int64_t v = load_i64(a, rt->dtype, i);
                if (op->kind == KHLO_OP_NEGATE) store_i64(out, rt->dtype, i, (int64_t)(-(uint64_t)v));
                else if (op->kind == KHLO_OP_ABS) store_i64(out, rt->dtype, i, v < 0 ? (int64_t)(-(uint64_t)v) : v);
            } else {
                double x = load_f64(a, rt->dtype, i);
                double r = 0.0;
                switch (op->kind) {
                case KHLO_OP_NEGATE:      r = -x; break;
                case KHLO_OP_ABS:         r = fabs(x); break;
                case KHLO_OP_EXPONENTIAL: r = exp(x); break;
                case KHLO_OP_LOG:         r = log(x); break;
                case KHLO_OP_SQRT:        r = sqrt(x); break;
                case KHLO_OP_TANH:        r = tanh(x); break;
                case KHLO_OP_SINE:        r = sin(x); break;
                case KHLO_OP_COSINE:      r = cos(x); break;
                default: break;
                }
                store_f64(out, rt->dtype, i, r);
            }
        }
        return KA_OK;
    }

    case KHLO_OP_COMPARE: {
        const KhloType *at = &mod->values[op->inputs[0]];
        const uint8_t *a = slots[op->inputs[0]].data;
        const uint8_t *b = slots[op->inputs[1]].data;
        for (uint64_t i = 0; i < rnumel; i++) {
            int res = 0;
            if (khlo_dtype_is_int(at->dtype) || at->dtype == KA_DTYPE_BOOL) {
                int64_t x = load_i64(a, at->dtype, i);
                int64_t y = load_i64(b, at->dtype, i);
                switch (op->u.compare.dir) {
                case KHLO_CMP_EQ: res = (x == y); break;
                case KHLO_CMP_NE: res = (x != y); break;
                case KHLO_CMP_LT: res = (x <  y); break;
                case KHLO_CMP_LE: res = (x <= y); break;
                case KHLO_CMP_GT: res = (x >  y); break;
                case KHLO_CMP_GE: res = (x >= y); break;
                }
            } else {
                double x = load_f64(a, at->dtype, i);
                double y = load_f64(b, at->dtype, i);
                switch (op->u.compare.dir) {
                case KHLO_CMP_EQ: res = (x == y); break;
                case KHLO_CMP_NE: res = (x != y); break;
                case KHLO_CMP_LT: res = (x <  y); break;
                case KHLO_CMP_LE: res = (x <= y); break;
                case KHLO_CMP_GT: res = (x >  y); break;
                case KHLO_CMP_GE: res = (x >= y); break;
                }
            }
            out[i] = res ? 1u : 0u;
        }
        return KA_OK;
    }

    case KHLO_OP_SELECT: {
        const KhloType *ct = &mod->values[op->inputs[0]];
        const uint8_t *c = slots[op->inputs[0]].data;
        const uint8_t *a = slots[op->inputs[1]].data;
        const uint8_t *b = slots[op->inputs[2]].data;
        int scalar_c = (ct->rank == 0u);
        for (uint64_t i = 0; i < rnumel; i++) {
            uint8_t pred = scalar_c ? c[0] : c[i];
            memcpy(out + i * resz, (pred ? a : b) + i * resz, resz);
        }
        return KA_OK;
    }

    case KHLO_OP_CONVERT: {
        const KhloType *at = &mod->values[op->inputs[0]];
        const uint8_t *a = slots[op->inputs[0]].data;
        for (uint64_t i = 0; i < rnumel; i++) {
            if (khlo_dtype_is_int(at->dtype) && khlo_dtype_is_int(rt->dtype)) {
                store_i64(out, rt->dtype, i, load_i64(a, at->dtype, i));
            } else if (at->dtype == KA_DTYPE_BOOL && khlo_dtype_is_int(rt->dtype)) {
                store_i64(out, rt->dtype, i, a[i] ? 1 : 0);
            } else if (rt->dtype == KA_DTYPE_BOOL) {
                if (khlo_dtype_is_int(at->dtype)) out[i] = (load_i64(a, at->dtype, i) != 0) ? 1u : 0u;
                else if (at->dtype == KA_DTYPE_BOOL) out[i] = a[i] ? 1u : 0u;
                else out[i] = (load_f64(a, at->dtype, i) != 0.0) ? 1u : 0u;
            } else if (khlo_dtype_is_int(rt->dtype)) {
                store_i64(out, rt->dtype, i, (int64_t)load_f64(a, at->dtype, i));
            } else {
                store_f64(out, rt->dtype, i, load_f64(a, at->dtype, i));
            }
        }
        return KA_OK;
    }

    case KHLO_OP_RESHAPE:
        if (rnbytes > 0u) memcpy(out, slots[op->inputs[0]].data, (size_t)rnbytes);
        return KA_OK;

    case KHLO_OP_BROADCAST_IN_DIM: {
        const KhloType *at = &mod->values[op->inputs[0]];
        const uint8_t *a = slots[op->inputs[0]].data;
        uint64_t astrides[KER_ACCEL_MAX_RANK];
        compute_strides(at, astrides);
        uint64_t ocoords[KER_ACCEL_MAX_RANK];
        for (uint64_t i = 0; i < rnumel; i++) {
            unravel_index(i, rt, ocoords);
            uint64_t aoff = 0u;
            for (uint32_t d = 0; d < at->rank; d++) {
                uint64_t c = (at->dims[d] == 1) ? 0u : ocoords[op->u.bcast.dims[d]];
                aoff += c * astrides[d];
            }
            memcpy(out + i * resz, a + aoff * resz, resz);
        }
        return KA_OK;
    }

    case KHLO_OP_TRANSPOSE: {
        const KhloType *at = &mod->values[op->inputs[0]];
        const uint8_t *a = slots[op->inputs[0]].data;
        uint64_t astrides[KER_ACCEL_MAX_RANK];
        compute_strides(at, astrides);
        uint64_t ocoords[KER_ACCEL_MAX_RANK];
        for (uint64_t i = 0; i < rnumel; i++) {
            unravel_index(i, rt, ocoords);
            uint64_t aoff = 0u;
            for (uint32_t d = 0; d < rt->rank; d++) {
                aoff += ocoords[d] * astrides[op->u.transpose.perm[d]];
            }
            memcpy(out + i * resz, a + aoff * resz, resz);
        }
        return KA_OK;
    }

    case KHLO_OP_SLICE: {
        const KhloType *at = &mod->values[op->inputs[0]];
        const uint8_t *a = slots[op->inputs[0]].data;
        for (uint32_t d = 0; d < rt->rank; d++) {
            if (op->u.slice.starts[d] < 0 || op->u.slice.strides[d] <= 0 ||
                op->u.slice.starts[d] > at->dims[d]) {
                ev_err(err_buf, err_cap, "khlo_eval: slice out of bounds");
                return KA_E_SHAPE;
            }
            if (rt->dims[d] > 0) {
                if (op->u.slice.starts[d] >= at->dims[d]) {
                    ev_err(err_buf, err_cap, "khlo_eval: slice start out of bounds");
                    return KA_E_SHAPE;
                }
                uint64_t last_idx = (uint64_t)(rt->dims[d] - 1);
                uint64_t step = (uint64_t)op->u.slice.strides[d];
                uint64_t max_off = (uint64_t)(at->dims[d] - 1 - op->u.slice.starts[d]);
                if (last_idx > max_off / step) {
                    ev_err(err_buf, err_cap, "khlo_eval: slice extent out of bounds");
                    return KA_E_SHAPE;
                }
            }
        }
        uint64_t astrides[KER_ACCEL_MAX_RANK];
        compute_strides(at, astrides);
        uint64_t ocoords[KER_ACCEL_MAX_RANK];
        for (uint64_t i = 0; i < rnumel; i++) {
            unravel_index(i, rt, ocoords);
            uint64_t aoff = 0u;
            for (uint32_t d = 0; d < rt->rank; d++) {
                uint64_t c = (uint64_t)op->u.slice.starts[d] + ocoords[d] * (uint64_t)op->u.slice.strides[d];
                aoff += c * astrides[d];
            }
            memcpy(out + i * resz, a + aoff * resz, resz);
        }
        return KA_OK;
    }

    case KHLO_OP_PAD: {
        const KhloType *at = &mod->values[op->inputs[0]];
        const uint8_t *a = slots[op->inputs[0]].data;
        const uint8_t *pv = slots[op->inputs[1]].data;
        for (uint32_t d = 0; d < rt->rank; d++) {
            if (op->u.pad.interior[d] < 0) {
                ev_err(err_buf, err_cap, "khlo_eval: negative interior padding");
                return KA_E_SHAPE;
            }
        }
        uint64_t astrides[KER_ACCEL_MAX_RANK];
        compute_strides(at, astrides);
        uint64_t ocoords[KER_ACCEL_MAX_RANK];
        for (uint64_t i = 0; i < rnumel; i++) {
            unravel_index(i, rt, ocoords);
            int in_src = 1;
            uint64_t aoff = 0u;
            for (uint32_t d = 0; d < rt->rank; d++) {
                int64_t lo = op->u.pad.low[d];
                uint64_t shifted = 0u;
                if (lo >= 0) {
                    if (ocoords[d] < (uint64_t)lo) { in_src = 0; break; }
                    shifted = ocoords[d] - (uint64_t)lo;
                } else {
                    uint64_t neg_lo = (uint64_t)(-(lo + 1)) + 1u;
                    if (ocoords[d] > UINT64_MAX - neg_lo) { in_src = 0; break; }
                    shifted = ocoords[d] + neg_lo;
                }
                uint64_t step = (uint64_t)op->u.pad.interior[d] + 1u;
                if ((shifted % step) != 0u) { in_src = 0; break; }
                uint64_t sc = shifted / step;
                if (sc >= (uint64_t)at->dims[d]) { in_src = 0; break; }
                aoff += sc * astrides[d];
            }
            memcpy(out + i * resz, in_src ? (a + aoff * resz) : pv, resz);
        }
        return KA_OK;
    }

    case KHLO_OP_REVERSE: {
        const KhloType *at = &mod->values[op->inputs[0]];
        const uint8_t *a = slots[op->inputs[0]].data;
        int rev[KER_ACCEL_MAX_RANK] = {0};
        for (uint32_t d = 0; d < op->u.reverse.n_dims; d++) rev[op->u.reverse.dims[d]] = 1;
        uint64_t astrides[KER_ACCEL_MAX_RANK];
        compute_strides(at, astrides);
        uint64_t ocoords[KER_ACCEL_MAX_RANK];
        for (uint64_t i = 0; i < rnumel; i++) {
            unravel_index(i, rt, ocoords);
            uint64_t aoff = 0u;
            for (uint32_t d = 0; d < rt->rank; d++) {
                uint64_t c = rev[d] ? ((uint64_t)at->dims[d] - 1u - ocoords[d]) : ocoords[d];
                aoff += c * astrides[d];
            }
            memcpy(out + i * resz, a + aoff * resz, resz);
        }
        return KA_OK;
    }

    case KHLO_OP_CONCATENATE: {
        uint32_t ax = op->u.concat.axis;
        uint64_t ostrides[KER_ACCEL_MAX_RANK];
        compute_strides(rt, ostrides);
        uint64_t ax_off = 0u;
        for (uint32_t k = 0; k < op->n_inputs; k++) {
            const KhloType *it = &mod->values[op->inputs[k]];
            const uint8_t *in = slots[op->inputs[k]].data;
            if ((uint64_t)it->dims[ax] > (uint64_t)rt->dims[ax] - ax_off) {
                ev_err(err_buf, err_cap, "khlo_eval: concat axis overflow");
                return KA_E_SHAPE;
            }
            uint64_t inumel = 0;
            (void)khlo_type_numel(it, &inumel);
            uint64_t icoords[KER_ACCEL_MAX_RANK];
            for (uint64_t i = 0; i < inumel; i++) {
                unravel_index(i, it, icoords);
                icoords[ax] += ax_off;
                uint64_t ooff = ravel_index(icoords, ostrides, rt->rank);
                memcpy(out + ooff * resz, in + i * resz, resz);
            }
            ax_off += (uint64_t)it->dims[ax];
        }
        return KA_OK;
    }

    case KHLO_OP_REDUCE: {
        const KhloType *at = &mod->values[op->inputs[0]];
        const uint8_t *a = slots[op->inputs[0]].data;
        const uint8_t *init = slots[op->inputs[1]].data;
        int is_red[KER_ACCEL_MAX_RANK] = {0};
        for (uint32_t d = 0; d < op->u.reduce.n_dims; d++) is_red[op->u.reduce.dims[d]] = 1;

        /* Locked v1.1-rc2 rule: float ADD reduction gathers each output slice as f64,
         * runs pairwise recursive summation in f64, combines with init in f64, and
         * rounds ONCE to the output dtype via exact RNE (round-to-odd for F16/BF16). */
        if (op->u.reduce.reducer_kind == KHLO_OP_ADD && khlo_dtype_is_float(rt->dtype)) {
            uint32_t keep[KER_ACCEL_MAX_RANK], rax[KER_ACCEL_MAX_RANK];
            uint32_t ko = 0u, kr = 0u;
            KhloType red_t;
            memset(&red_t, 0, sizeof red_t);
            red_t.dtype = rt->dtype;
            for (uint32_t d = 0; d < at->rank; d++) {
                if (is_red[d]) {
                    rax[kr++] = d;
                    red_t.dims[red_t.rank++] = at->dims[d];
                } else {
                    keep[ko++] = d;
                }
            }
            uint64_t rn = 1u;
            if (!khlo_type_numel(&red_t, &rn)) {
                ev_err(err_buf, err_cap, "khlo_eval: reduce slice numel overflow");
                return KA_E_SHAPE;
            }
            if (rn == 0u) {
                for (uint64_t o = 0; o < rnumel; o++) memcpy(out + o * resz, init, resz);
                return KA_OK;
            }
            if (rn > SIZE_MAX / sizeof(double)) {
                ev_err(err_buf, err_cap, "khlo_eval: oom");
                return KA_E_OOM;
            }
            double *g = (double *)malloc((size_t)rn * sizeof(double));
            if (!g) {
                ev_err(err_buf, err_cap, "khlo_eval: oom");
                return KA_E_OOM;
            }
            uint64_t astrides[KER_ACCEL_MAX_RANK];
            compute_strides(at, astrides);
            double init_v = load_f64(init, rt->dtype, 0u);
            uint64_t ocoords[KER_ACCEL_MAX_RANK], rcoords[KER_ACCEL_MAX_RANK];
            for (uint64_t o = 0; o < rnumel; o++) {
                unravel_index(o, rt, ocoords);
                uint64_t base = 0u;
                for (uint32_t k = 0; k < ko; k++) base += ocoords[k] * astrides[keep[k]];
                for (uint64_t ri = 0; ri < rn; ri++) {
                    unravel_index(ri, &red_t, rcoords);
                    uint64_t aoff = base;
                    for (uint32_t k = 0; k < kr; k++) aoff += rcoords[k] * astrides[rax[k]];
                    g[ri] = load_f64(a, at->dtype, aoff);
                }
                double s = pairwise_sum_f64(g, (size_t)rn);
                store_f64(out, rt->dtype, o, s + init_v);
            }
            free(g);
            return KA_OK;
        }

        /* Initialize output with init scalar */
        for (uint64_t i = 0; i < rnumel; i++) memcpy(out + i * resz, init, resz);
        uint64_t an = 0;
        (void)khlo_type_numel(at, &an);
        uint64_t ostrides[KER_ACCEL_MAX_RANK];
        compute_strides(rt, ostrides);
        uint64_t acoords[KER_ACCEL_MAX_RANK], ocoords[KER_ACCEL_MAX_RANK];
        for (uint64_t i = 0; i < an; i++) {
            unravel_index(i, at, acoords);
            uint32_t od = 0u;
            for (uint32_t d = 0; d < at->rank; d++) {
                if (!is_red[d]) ocoords[od++] = acoords[d];
            }
            uint64_t ooff = ravel_index(ocoords, ostrides, rt->rank);
            apply_binary_elem(op->u.reduce.reducer_kind, rt->dtype, out, ooff, a, i, out, ooff);
        }
        return KA_OK;
    }

    case KHLO_OP_DOT_GENERAL: {
        const KhloType *at = &mod->values[op->inputs[0]];
        const KhloType *bt = &mod->values[op->inputs[1]];
        const uint8_t *a = slots[op->inputs[0]].data;
        const uint8_t *b = slots[op->inputs[1]].data;
        int a_used[KER_ACCEL_MAX_RANK] = {0}, b_used[KER_ACCEL_MAX_RANK] = {0};
        for (uint32_t i = 0; i < op->u.dot.n_batch; i++) {
            a_used[op->u.dot.lhs_batch[i]] = 1;
            b_used[op->u.dot.rhs_batch[i]] = 1;
        }
        for (uint32_t i = 0; i < op->u.dot.n_contract; i++) {
            a_used[op->u.dot.lhs_contract[i]] = 1;
            b_used[op->u.dot.rhs_contract[i]] = 1;
        }
        uint32_t a_free[KER_ACCEL_MAX_RANK], b_free[KER_ACCEL_MAX_RANK];
        uint32_t n_af = 0, n_bf = 0;
        for (uint32_t d = 0; d < at->rank; d++) if (!a_used[d]) a_free[n_af++] = d;
        for (uint32_t d = 0; d < bt->rank; d++) if (!b_used[d]) b_free[n_bf++] = d;

        uint64_t astrides[KER_ACCEL_MAX_RANK], bstrides[KER_ACCEL_MAX_RANK];
        compute_strides(at, astrides);
        compute_strides(bt, bstrides);

        uint64_t k_total = 1u;
        for (uint32_t i = 0; i < op->u.dot.n_contract; i++) {
            k_total *= (uint64_t)at->dims[op->u.dot.lhs_contract[i]];
        }

        uint64_t ocoords[KER_ACCEL_MAX_RANK];
        uint64_t acoords[KER_ACCEL_MAX_RANK], bcoords[KER_ACCEL_MAX_RANK];
        for (uint64_t oi = 0; oi < rnumel; oi++) {
            unravel_index(oi, rt, ocoords);
            uint32_t pos = 0;
            for (uint32_t i = 0; i < op->u.dot.n_batch; i++, pos++) {
                acoords[op->u.dot.lhs_batch[i]] = ocoords[pos];
                bcoords[op->u.dot.rhs_batch[i]] = ocoords[pos];
            }
            for (uint32_t i = 0; i < n_af; i++, pos++) acoords[a_free[i]] = ocoords[pos];
            for (uint32_t i = 0; i < n_bf; i++, pos++) bcoords[b_free[i]] = ocoords[pos];

            if (khlo_dtype_is_int(rt->dtype)) {
                int64_t acc = 0;
                for (uint64_t ki = 0; ki < k_total; ki++) {
                    uint64_t rem = ki;
                    for (uint32_t ci = op->u.dot.n_contract; ci > 0u; ci--) {
                        uint32_t la = op->u.dot.lhs_contract[ci - 1u];
                        uint32_t rb = op->u.dot.rhs_contract[ci - 1u];
                        uint64_t d = (uint64_t)at->dims[la];
                        uint64_t c = rem % d;
                        rem /= d;
                        acoords[la] = c;
                        bcoords[rb] = c;
                    }
                    uint64_t aoff = ravel_index(acoords, astrides, at->rank);
                    uint64_t boff = ravel_index(bcoords, bstrides, bt->rank);
                    uint64_t pa = (uint64_t)load_i64(a, rt->dtype, aoff);
                    uint64_t pb = (uint64_t)load_i64(b, rt->dtype, boff);
                    acc = (int64_t)((uint64_t)acc + pa * pb);
                }
                store_i64(out, rt->dtype, oi, acc);
            } else {
                double acc = 0.0;
                for (uint64_t ki = 0; ki < k_total; ki++) {
                    uint64_t rem = ki;
                    for (uint32_t ci = op->u.dot.n_contract; ci > 0u; ci--) {
                        uint32_t la = op->u.dot.lhs_contract[ci - 1u];
                        uint32_t rb = op->u.dot.rhs_contract[ci - 1u];
                        uint64_t d = (uint64_t)at->dims[la];
                        uint64_t c = rem % d;
                        rem /= d;
                        acoords[la] = c;
                        bcoords[rb] = c;
                    }
                    uint64_t aoff = ravel_index(acoords, astrides, at->rank);
                    uint64_t boff = ravel_index(bcoords, bstrides, bt->rank);
                    acc += load_f64(a, rt->dtype, aoff) * load_f64(b, rt->dtype, boff);
                }
                store_f64(out, rt->dtype, oi, acc);
            }
        }
        return KA_OK;
    }

    case KHLO_OP_CONVOLUTION: {
        const KhloType *lt = &mod->values[op->inputs[0]];
        const KhloType *kt = &mod->values[op->inputs[1]];
        const uint8_t *lhs = slots[op->inputs[0]].data;
        const uint8_t *rhs = slots[op->inputs[1]].data;
        uint32_t nsp = op->u.conv.n_spatial;
        if (nsp != 2u) { ev_err(err_buf, err_cap, "khlo_eval: only 2D conv supported"); return KA_E_OP; }
        uint64_t lstrides[KER_ACCEL_MAX_RANK], kstrides[KER_ACCEL_MAX_RANK];
        compute_strides(lt, lstrides);
        compute_strides(kt, kstrides);

        int64_t cin = lt->dims[op->u.conv.lhs_feat];
        int64_t lh  = lt->dims[op->u.conv.lhs_spatial[0]];
        int64_t lw  = lt->dims[op->u.conv.lhs_spatial[1]];
        int64_t kh  = kt->dims[op->u.conv.rhs_spatial[0]];
        int64_t kw  = kt->dims[op->u.conv.rhs_spatial[1]];

        uint64_t ocoords[KER_ACCEL_MAX_RANK];
        for (uint64_t oi = 0; oi < rnumel; oi++) {
            unravel_index(oi, rt, ocoords);
            int64_t ob  = (int64_t)ocoords[op->u.conv.out_batch];
            int64_t of  = (int64_t)ocoords[op->u.conv.out_feat];
            int64_t oh  = (int64_t)ocoords[op->u.conv.out_spatial[0]];
            int64_t ow  = (int64_t)ocoords[op->u.conv.out_spatial[1]];
            double acc = 0.0;
            uint64_t lcoords[KER_ACCEL_MAX_RANK] = {0};
            uint64_t kcoords[KER_ACCEL_MAX_RANK] = {0};
            lcoords[op->u.conv.lhs_batch] = (uint64_t)ob;
            kcoords[op->u.conv.rhs_out_feat] = (uint64_t)of;
            for (int64_t ci = 0; ci < cin; ci++) {
                lcoords[op->u.conv.lhs_feat] = (uint64_t)ci;
                kcoords[op->u.conv.rhs_in_feat] = (uint64_t)ci;
                if (op->u.conv.lhs_dilate[0] <= 0 || op->u.conv.lhs_dilate[1] <= 0) {
                    ev_err(err_buf, err_cap, "khlo_eval: conv lhs_dilate must be > 0");
                    return KA_E_SHAPE;
                }
                for (int64_t r0 = 0; r0 < kh; r0++) {
                    int64_t t0 = 0, t1 = 0, t2 = 0, h_dil = 0;
                    if (!i64_mul_ok(oh, op->u.conv.stride[0], &t0) ||
                        !i64_sub_ok(t0, op->u.conv.pad_lo[0], &t1) ||
                        !i64_mul_ok(r0, op->u.conv.rhs_dilate[0], &t2) ||
                        !i64_add_ok(t1, t2, &h_dil)) continue;
                    if (h_dil < 0 || (h_dil % op->u.conv.lhs_dilate[0]) != 0) continue;
                    int64_t h_in = h_dil / op->u.conv.lhs_dilate[0];
                    if (h_in < 0 || h_in >= lh) continue;
                    lcoords[op->u.conv.lhs_spatial[0]] = (uint64_t)h_in;
                    kcoords[op->u.conv.rhs_spatial[0]] = (uint64_t)r0;
                    for (int64_t r1 = 0; r1 < kw; r1++) {
                        int64_t u0 = 0, u1 = 0, u2 = 0, w_dil = 0;
                        if (!i64_mul_ok(ow, op->u.conv.stride[1], &u0) ||
                            !i64_sub_ok(u0, op->u.conv.pad_lo[1], &u1) ||
                            !i64_mul_ok(r1, op->u.conv.rhs_dilate[1], &u2) ||
                            !i64_add_ok(u1, u2, &w_dil)) continue;
                        if (w_dil < 0 || (w_dil % op->u.conv.lhs_dilate[1]) != 0) continue;
                        int64_t w_in = w_dil / op->u.conv.lhs_dilate[1];
                        if (w_in < 0 || w_in >= lw) continue;
                        lcoords[op->u.conv.lhs_spatial[1]] = (uint64_t)w_in;
                        kcoords[op->u.conv.rhs_spatial[1]] = (uint64_t)r1;
                        uint64_t loff = ravel_index(lcoords, lstrides, lt->rank);
                        uint64_t koff = ravel_index(kcoords, kstrides, kt->rank);
                        acc += load_f64(lhs, rt->dtype, loff) * load_f64(rhs, rt->dtype, koff);
                    }
                }
            }
            store_f64(out, rt->dtype, oi, acc);
        }
        return KA_OK;
    }

    case KHLO_OP_GATHER: {
        const KhloType *xt = &mod->values[op->inputs[0]];
        const KhloType *it = &mod->values[op->inputs[1]];
        const uint8_t *x = slots[op->inputs[0]].data;
        const uint8_t *idx = slots[op->inputs[1]].data;
        uint64_t xstrides[KER_ACCEL_MAX_RANK], istrides[KER_ACCEL_MAX_RANK];
        compute_strides(xt, xstrides);
        compute_strides(it, istrides);

        int is_off[KER_ACCEL_MAX_RANK] = {0};
        for (uint32_t i = 0; i < op->u.gather.n_offset_dims; i++) is_off[op->u.gather.offset_dims[i]] = 1;
        int is_col[KER_ACCEL_MAX_RANK] = {0};
        for (uint32_t i = 0; i < op->u.gather.n_collapsed; i++) is_col[op->u.gather.collapsed_slice_dims[i]] = 1;
        uint32_t non_col[KER_ACCEL_MAX_RANK], n_nc = 0;
        for (uint32_t d = 0; d < xt->rank; d++) if (!is_col[d]) non_col[n_nc++] = d;

        uint64_t xnumel = 0u;
        (void)khlo_type_numel(xt, &xnumel);
        if (xnumel == 0u || rnumel == 0u) return KA_OK;

        uint64_t ocoords[KER_ACCEL_MAX_RANK];
        for (uint64_t oi = 0; oi < rnumel; oi++) {
            unravel_index(oi, rt, ocoords);
            uint64_t bcoords[KER_ACCEL_MAX_RANK] = {0};
            uint64_t fcoords[KER_ACCEL_MAX_RANK] = {0};
            uint32_t bi = 0, fi = 0;
            for (uint32_t d = 0; d < rt->rank; d++) {
                if (is_off[d]) fcoords[fi++] = ocoords[d];
                else bcoords[bi++] = ocoords[d];
            }
            uint64_t xcoords[KER_ACCEL_MAX_RANK] = {0};
            for (uint32_t j = 0; j < n_nc; j++) xcoords[non_col[j]] = fcoords[j];

            /* Read start index vector */
            uint32_t ivd = op->u.gather.index_vector_dim;
            uint32_t iv_len = (ivd < it->rank) ? (uint32_t)it->dims[ivd] : 1u;
            uint64_t icoords[KER_ACCEL_MAX_RANK] = {0};
            uint32_t bk = 0;
            for (uint32_t d = 0; d < it->rank; d++) {
                if (d != ivd) icoords[d] = bcoords[bk++];
            }
            for (uint32_t k = 0; k < iv_len; k++) {
                if (ivd < it->rank) icoords[ivd] = k;
                uint64_t ioff = ravel_index(icoords, istrides, it->rank);
                int64_t sv = load_i64(idx, it->dtype, ioff);
                uint32_t xd = op->u.gather.start_index_map[k];
                int64_t sl = op->u.gather.slice_sizes[xd];
                if (sl < 0 || sl > xt->dims[xd]) {
                    ev_err(err_buf, err_cap, "khlo_eval: gather slice_size out of bounds");
                    return KA_E_SHAPE;
                }
                int64_t max_s = xt->dims[xd] - sl;
                if (sv < 0) sv = 0;
                if (sv > max_s) sv = max_s;
                if ((uint64_t)sv >= (uint64_t)xt->dims[xd] - xcoords[xd]) {
                    ev_err(err_buf, err_cap, "khlo_eval: gather index out of bounds");
                    return KA_E_SHAPE;
                }
                xcoords[xd] += (uint64_t)sv;
            }
            uint64_t xoff = ravel_index(xcoords, xstrides, xt->rank);
            memcpy(out + oi * resz, x + xoff * resz, resz);
        }
        return KA_OK;
    }

    case KHLO_OP_SCATTER: {
        const KhloType *xt = &mod->values[op->inputs[0]];
        const KhloType *it = &mod->values[op->inputs[1]];
        const KhloType *ut = &mod->values[op->inputs[2]];
        const uint8_t *x = slots[op->inputs[0]].data;
        const uint8_t *idx = slots[op->inputs[1]].data;
        const uint8_t *upd = slots[op->inputs[2]].data;
        if (rnbytes > 0u) memcpy(out, x, (size_t)rnbytes);
        if (rnumel == 0u) return KA_OK;

        uint64_t xstrides[KER_ACCEL_MAX_RANK], istrides[KER_ACCEL_MAX_RANK], ustrides[KER_ACCEL_MAX_RANK];
        compute_strides(xt, xstrides);
        compute_strides(it, istrides);
        compute_strides(ut, ustrides);

        int is_uwd[KER_ACCEL_MAX_RANK] = {0};
        for (uint32_t i = 0; i < op->u.scatter.n_update_window_dims; i++) is_uwd[op->u.scatter.update_window_dims[i]] = 1;
        int is_iwd[KER_ACCEL_MAX_RANK] = {0};
        for (uint32_t i = 0; i < op->u.scatter.n_inserted_window_dims; i++) is_iwd[op->u.scatter.inserted_window_dims[i]] = 1;
        uint32_t win_xdims[KER_ACCEL_MAX_RANK], n_wx = 0;
        for (uint32_t d = 0; d < xt->rank; d++) if (!is_iwd[d]) win_xdims[n_wx++] = d;

        uint32_t ivd = op->u.scatter.index_vector_dim;
        uint32_t iv_len = (ivd < it->rank) ? (uint32_t)it->dims[ivd] : 1u;

        /* Batch shape from idx excluding ivd */
        KhloType batch_t;
        memset(&batch_t, 0, sizeof batch_t);
        batch_t.dtype = KA_DTYPE_I64;
        for (uint32_t d = 0; d < it->rank; d++) {
            if (d != ivd) batch_t.dims[batch_t.rank++] = it->dims[d];
        }
        uint64_t n_batch = 1u;
        (void)khlo_type_numel(&batch_t, &n_batch);

        /* Window shape from upd along update_window_dims */
        KhloType win_t;
        memset(&win_t, 0, sizeof win_t);
        win_t.dtype = KA_DTYPE_I64;
        for (uint32_t i = 0; i < op->u.scatter.n_update_window_dims; i++) {
            win_t.dims[win_t.rank++] = ut->dims[op->u.scatter.update_window_dims[i]];
        }
        uint64_t n_win = 1u;
        (void)khlo_type_numel(&win_t, &n_win);

        /* H3: Float scatter_add accumulates per destination cell in f64 (initialized
         * from base) and rounds ONCE per destination cell via exact RNE. */
        double *facc = NULL;
        if (op->u.scatter.combiner_kind == KHLO_OP_ADD && khlo_dtype_is_float(rt->dtype)) {
            if (rnumel > SIZE_MAX / sizeof(double)) {
                ev_err(err_buf, err_cap, "khlo_eval: oom");
                return KA_E_OOM;
            }
            facc = (double *)malloc((size_t)rnumel * sizeof(double));
            if (!facc) {
                ev_err(err_buf, err_cap, "khlo_eval: oom");
                return KA_E_OOM;
            }
            for (uint64_t i = 0; i < rnumel; i++) {
                facc[i] = load_f64(x, rt->dtype, i);
            }
        }

        /* Deterministic row-major index order over batch elements! */
        uint64_t bcoords[KER_ACCEL_MAX_RANK], wcoords[KER_ACCEL_MAX_RANK];
        for (uint64_t bi = 0; bi < n_batch; bi++) {
            unravel_index(bi, &batch_t, bcoords);
            uint64_t icoords[KER_ACCEL_MAX_RANK] = {0};
            uint32_t bk = 0;
            for (uint32_t d = 0; d < it->rank; d++) {
                if (d != ivd) icoords[d] = bcoords[bk++];
            }
            int64_t start_x[KER_ACCEL_MAX_RANK] = {0};
            int valid = 1;
            for (uint32_t k = 0; k < iv_len; k++) {
                if (ivd < it->rank) icoords[ivd] = k;
                uint64_t ioff = ravel_index(icoords, istrides, it->rank);
                int64_t sv = load_i64(idx, it->dtype, ioff);
                uint32_t xd = op->u.scatter.scatter_dims_to_operand_dims[k];
                start_x[xd] = sv;
            }
            /* Check if entire window fits in bounds before mutating */
            for (uint32_t d = 0; d < xt->rank; d++) {
                int64_t wlen = 1;
                if (!is_iwd[d]) {
                    for (uint32_t wi = 0; wi < n_wx; wi++) {
                        if (win_xdims[wi] == d) { wlen = win_t.dims[wi]; break; }
                    }
                }
                if (start_x[d] < 0 || wlen < 0 || wlen > xt->dims[d] || start_x[d] > xt->dims[d] - wlen) { valid = 0; break; }
            }
            if (!valid) continue;

            for (uint64_t wi = 0; wi < n_win; wi++) {
                unravel_index(wi, &win_t, wcoords);
                uint64_t ucoords[KER_ACCEL_MAX_RANK] = {0};
                uint32_t ub = 0, uw = 0;
                for (uint32_t d = 0; d < ut->rank; d++) {
                    if (is_uwd[d]) ucoords[d] = wcoords[uw++];
                    else ucoords[d] = bcoords[ub++];
                }
                uint64_t xcoords[KER_ACCEL_MAX_RANK] = {0};
                for (uint32_t d = 0; d < xt->rank; d++) xcoords[d] = (uint64_t)start_x[d];
                for (uint32_t j = 0; j < n_wx; j++) xcoords[win_xdims[j]] += wcoords[j];
                uint64_t uoff = ravel_index(ucoords, ustrides, ut->rank);
                uint64_t xoff = ravel_index(xcoords, xstrides, xt->rank);
                if (facc) {
                    facc[xoff] += load_f64(upd, rt->dtype, uoff);
                } else {
                    apply_binary_elem(op->u.scatter.combiner_kind, rt->dtype, out, xoff, upd, uoff, out, xoff);
                }
            }
        }
        if (facc) {
            for (uint64_t i = 0; i < rnumel; i++) {
                store_f64(out, rt->dtype, i, facc[i]);
            }
            free(facc);
        }
        return KA_OK;
    }

    case KHLO_OP_DYNAMIC_SLICE: {
        const KhloType *at = &mod->values[op->inputs[0]];
        const uint8_t *a = slots[op->inputs[0]].data;
        uint64_t astrides[KER_ACCEL_MAX_RANK];
        compute_strides(at, astrides);
        int64_t starts[KER_ACCEL_MAX_RANK] = {0};
        for (uint32_t d = 0; d < at->rank; d++) {
            const KhloType *st = &mod->values[op->inputs[1u + d]];
            int64_t s = load_i64(slots[op->inputs[1u + d]].data, st->dtype, 0u);
            int64_t sl = op->u.dyn_slice.slice_sizes[d];
            if (sl < 0 || sl > at->dims[d]) {
                ev_err(err_buf, err_cap, "khlo_eval: dynamic_slice size out of bounds");
                return KA_E_SHAPE;
            }
            int64_t max_s = at->dims[d] - sl;
            if (s < 0) s = 0;
            if (s > max_s) s = max_s;
            starts[d] = s;
        }
        uint64_t ocoords[KER_ACCEL_MAX_RANK];
        for (uint64_t i = 0; i < rnumel; i++) {
            unravel_index(i, rt, ocoords);
            uint64_t aoff = 0u;
            for (uint32_t d = 0; d < rt->rank; d++) {
                aoff += ((uint64_t)starts[d] + ocoords[d]) * astrides[d];
            }
            memcpy(out + i * resz, a + aoff * resz, resz);
        }
        return KA_OK;
    }

    case KHLO_OP_DYNAMIC_UPDATE_SLICE: {
        const KhloType *at = &mod->values[op->inputs[0]];
        const KhloType *ut = &mod->values[op->inputs[1]];
        const uint8_t *a = slots[op->inputs[0]].data;
        const uint8_t *u = slots[op->inputs[1]].data;
        if (rnbytes > 0u) memcpy(out, a, (size_t)rnbytes);
        uint64_t ostrides[KER_ACCEL_MAX_RANK];
        compute_strides(rt, ostrides);
        int64_t starts[KER_ACCEL_MAX_RANK] = {0};
        for (uint32_t d = 0; d < at->rank; d++) {
            const KhloType *st = &mod->values[op->inputs[2u + d]];
            int64_t s = load_i64(slots[op->inputs[2u + d]].data, st->dtype, 0u);
            if (ut->dims[d] < 0 || ut->dims[d] > at->dims[d]) {
                ev_err(err_buf, err_cap, "khlo_eval: dynamic_update_slice size out of bounds");
                return KA_E_SHAPE;
            }
            int64_t max_s = at->dims[d] - ut->dims[d];
            if (s < 0) s = 0;
            if (s > max_s) s = max_s;
            starts[d] = s;
        }
        uint64_t unumel = 0;
        (void)khlo_type_numel(ut, &unumel);
        uint64_t ucoords[KER_ACCEL_MAX_RANK];
        for (uint64_t i = 0; i < unumel; i++) {
            unravel_index(i, ut, ucoords);
            uint64_t ooff = 0u;
            for (uint32_t d = 0; d < rt->rank; d++) {
                ooff += ((uint64_t)starts[d] + ucoords[d]) * ostrides[d];
            }
            memcpy(out + ooff * resz, u + i * resz, resz);
        }
        return KA_OK;
    }

    case KHLO_OP_WHILE:
        break;
    }

    ev_err(err_buf, err_cap, "khlo_eval: unsupported op");
    return KA_E_OP;
}

static int32_t eval_block(const KhloModule *mod, const KhloBlock *blk,
                          Slot *slots, char *err_buf, size_t err_cap) {
    for (uint32_t i = 0; i < blk->n_ops; i++) {
        int32_t rc = eval_op(mod, &blk->ops[i], slots, err_buf, err_cap);
        if (rc != KA_OK) return rc;
    }
    return KA_OK;
}

int32_t khlo_eval_module(const KhloModule *mod,
                         const KhloBufView *inputs, uint32_t n_inputs,
                         KhloBufMut *outputs, uint32_t n_outputs,
                         char *err_buf, size_t err_cap) {
    if (!mod) { ev_err(err_buf, err_cap, "khlo_eval: null module"); return KA_E_PROTOCOL; }
    if (n_inputs != mod->entry.n_args || n_outputs != mod->entry.n_rets) {
        ev_err(err_buf, err_cap, "khlo_eval: input/output arity mismatch");
        return KA_E_SHAPE;
    }
    Slot *slots = (Slot *)calloc(mod->n_values ? mod->n_values : 1u, sizeof *slots);
    if (!slots) { ev_err(err_buf, err_cap, "khlo_eval: oom"); return KA_E_OOM; }

    for (uint32_t i = 0; i < n_inputs; i++) {
        uint32_t aid = mod->entry.arg_ids[i];
        const KhloType *et = &mod->values[aid];
        uint64_t enb = 0;
        (void)khlo_type_nbytes(et, &enb);
        if (!khlo_type_eq(&inputs[i].type, et) || inputs[i].nbytes != (size_t)enb) {
            free(slots);
            ev_err(err_buf, err_cap, "khlo_eval: input type/size mismatch");
            return KA_E_SHAPE;
        }
        /* Copy into an owned temp or borrow read-only via non-const cast (inputs never mutated) */
        if (enb > 0u) {
            slots[aid].data = (uint8_t *)malloc((size_t)enb);
            if (!slots[aid].data) {
                for (uint32_t j = 0; j < mod->n_values; j++) if (slots[j].owned) free(slots[j].data);
                free(slots);
                ev_err(err_buf, err_cap, "khlo_eval: oom");
                return KA_E_OOM;
            }
            memcpy(slots[aid].data, inputs[i].data, (size_t)enb);
            slots[aid].owned = 1;
        } else {
            slots[aid].data = (uint8_t *)calloc(1u, 1u);
            slots[aid].owned = 1;
        }
    }

    int32_t rc = eval_block(mod, &mod->entry, slots, err_buf, err_cap);
    if (rc == KA_OK) {
        for (uint32_t i = 0; i < n_outputs; i++) {
            uint32_t rid = mod->entry.ret_ids[i];
            const KhloType *ot = &mod->values[rid];
            uint64_t onb = 0;
            (void)khlo_type_nbytes(ot, &onb);
            outputs[i].type = *ot;
            outputs[i].nbytes = (size_t)onb;
            if (outputs[i].data != NULL) {
                if (onb > 0u) memcpy(outputs[i].data, slots[rid].data, (size_t)onb);
            } else {
                /* Allocate fresh copy (handles aliased return values like `return %x, %x`) */
                uint8_t *dst = (uint8_t *)calloc(1u, onb ? (size_t)onb : 1u);
                if (!dst) {
                    for (uint32_t j = 0; j < i; j++) { free(outputs[j].data); outputs[j].data = NULL; }
                    rc = KA_E_OOM;
                    break;
                }
                if (onb > 0u) memcpy(dst, slots[rid].data, (size_t)onb);
                outputs[i].data = dst;
            }
        }
    }

    for (uint32_t j = 0; j < mod->n_values; j++) {
        if (slots[j].owned) free(slots[j].data);
    }
    free(slots);
    return rc;
}
