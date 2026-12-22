#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include "../../runtime/ker_accel_abi.h"
#include "../common/dlpack_v1.h"
#include "../common/khlo_parse.h"

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define KM_POOL_MAX_BUCKETS 40u
#define KM_MIN_BUCKET_SHIFT 8u /* 256 bytes minimum pool bucket */

static const char KER_METAL_CAPS[] =
    "ker-metal-mpsgraph-v1;dtypes=f32,f16,bf16,i64,i32,i1;numerics=fast-v1;acc_f16=f32;acc_bf16=f32";

/* =========================================================================
 * DType & Shape Helpers
 * ========================================================================= */

static int ka_to_mps_dtype(uint32_t dt, MPSDataType *out) {
    switch (dt) {
    case KA_DTYPE_F32:  *out = MPSDataTypeFloat32;  return 1;
    case KA_DTYPE_F16:  *out = MPSDataTypeFloat16;  return 1;
    case KA_DTYPE_BF16: *out = MPSDataTypeBFloat16; return 1;
    case KA_DTYPE_I64:  *out = MPSDataTypeInt64;    return 1;
    case KA_DTYPE_I32:  *out = MPSDataTypeInt32;    return 1;
    case KA_DTYPE_BOOL: *out = MPSDataTypeBool;     return 1;
    default: return 0; /* Hard reject KA_DTYPE_F64 and unknown dtypes! */
    }
}

static uint32_t dltype_to_ka_metal(DLDataType dt) {
    if (dt.lanes != 1u) return 0u;
    if (dt.code == kDLFloat && dt.bits == 64u) return KA_DTYPE_F64;
    if (dt.code == kDLFloat && dt.bits == 32u) return KA_DTYPE_F32;
    if (dt.code == kDLBfloat && dt.bits == 16u) return KA_DTYPE_BF16;
    if (dt.code == kDLFloat && dt.bits == 16u) return KA_DTYPE_F16;
    if (dt.code == kDLInt && dt.bits == 64u) return KA_DTYPE_I64;
    if (dt.code == kDLInt && dt.bits == 32u) return KA_DTYPE_I32;
    if (dt.code == kDLBool && dt.bits == 8u) return KA_DTYPE_BOOL;
    return 0u;
}

static DLDataType ka_to_dltype_metal(uint32_t dtype) {
    switch (dtype) {
    case KA_DTYPE_F32:  return (DLDataType){ kDLFloat,  32u, 1u };
    case KA_DTYPE_BF16: return (DLDataType){ kDLBfloat, 16u, 1u };
    case KA_DTYPE_F16:  return (DLDataType){ kDLFloat,  16u, 1u };
    case KA_DTYPE_I64:  return (DLDataType){ kDLInt,    64u, 1u };
    case KA_DTYPE_I32:  return (DLDataType){ kDLInt,    32u, 1u };
    case KA_DTYPE_BOOL: return (DLDataType){ kDLBool,    8u, 1u };
    default:            return (DLDataType){ 0u,         0u, 0u };
    }
}

static MPSShape *mps_shape_from_khlo(const KhloType *t) {
    if (t->rank == 0u) return @[@1];
    NSMutableArray<NSNumber *> *arr = [NSMutableArray arrayWithCapacity:t->rank];
    for (uint32_t i = 0; i < t->rank; i++) [arr addObject:@(t->dims[i])];
    return arr;
}

static MPSShape *mps_shape_from_desc(const KaTensorDesc *d) {
    if (d->rank == 0u) return @[@1];
    NSMutableArray<NSNumber *> *arr = [NSMutableArray arrayWithCapacity:d->rank];
    for (uint32_t i = 0; i < d->rank; i++) [arr addObject:@(d->dims[i])];
    return arr;
}

static uint32_t bucket_for_size(uint64_t nbytes, uint64_t *out_cap) {
    uint32_t b = KM_MIN_BUCKET_SHIFT;
    uint64_t cap = UINT64_C(1) << b;
    while (cap < nbytes && b + 1u < KM_POOL_MAX_BUCKETS) {
        b++;
        cap <<= 1;
    }
    *out_cap = (cap >= nbytes) ? cap : nbytes;
    return b;
}

static void km_set_err(char *buf, size_t cap, const char *msg) {
    if (buf && cap > 0u) snprintf(buf, cap, "%s", msg ? msg : "ker_metal error");
}

/* =========================================================================
 * Async Fence, Buffer, Pool, Program & Device Structs
 * ========================================================================= */

typedef struct KmFence {
    _Atomic int64_t refcnt;
    pthread_mutex_t mu;
    pthread_cond_t  cond;
    int             completed;
    int             failed;
    int             in_live_list;
    struct KmFence *prev;
    struct KmFence *next;
} KmFence;

typedef struct KmPoolEntry {
    void               *mtl_buf_retained; /* CFBridgingRetain(id<MTLBuffer>) */
    uint64_t            alloc_bytes;
    uint64_t            ready_event_val;
    struct KmPoolEntry *next;
} KmPoolEntry;

typedef struct KmBuf {
    _Atomic int64_t refcnt;
    _Atomic int32_t external_pins;
    void           *mtl_buf_retained; /* CFBridgingRetain(id<MTLBuffer>) */
    KaTensorDesc    desc;
    uint64_t        logical_bytes;
    uint64_t        alloc_bytes;
    uint32_t        bucket_idx;
    uint64_t        written_event_val;
    KmFence        *producer_fence; /* retained ref, released when buf dies */
    int             in_live_list;
    struct KmBuf   *prev;
    struct KmBuf   *next;
} KmBuf;

typedef struct KmProg {
    KhloModule    *mod;
    void          *graph_retained;        /* MPSGraph * */
    void          *placeholders_retained; /* NSArray<MPSGraphTensor *> * */
    void          *outputs_retained;      /* NSArray<MPSGraphTensor *> * */
    uint32_t       n_inputs;
    uint32_t       n_outputs;
    struct KmProg *prev;
    struct KmProg *next;
} KmProg;

typedef struct KmDevice {
    pthread_mutex_t mu;
    void           *mtl_dev_retained;   /* id<MTLDevice> */
    void           *mtl_queue_retained; /* id<MTLCommandQueue> */
    void           *mtl_event_retained; /* id<MTLEvent> */
    uint64_t        event_seq;
    KmFence        *last_fence;         /* retained ref to most recently committed CB fence */
    KmBuf          *live_bufs;
    KmProg         *live_progs;
    KmFence        *live_fences;
    KmPoolEntry    *pool[KM_POOL_MAX_BUCKETS];
    KaStats         stats;
} KmDevice;

static KmFence *km_fence_create(void) {
    KmFence *f = (KmFence *)calloc(1u, sizeof *f);
    if (!f) return NULL;
    atomic_init(&f->refcnt, 1);
    pthread_mutex_init(&f->mu, NULL);
    pthread_cond_init(&f->cond, NULL);
    return f;
}

static void km_fence_retain(KmFence *f) {
    if (f) atomic_fetch_add_explicit(&f->refcnt, 1, memory_order_relaxed);
}

static void km_fence_release_core(KmFence *f) {
    if (!f) return;
    if (atomic_fetch_sub_explicit(&f->refcnt, 1, memory_order_acq_rel) == 1) {
        pthread_cond_destroy(&f->cond);
        pthread_mutex_destroy(&f->mu);
        free(f);
    }
}

static void km_fence_signal(KmFence *f, int failed) {
    if (!f) return;
    pthread_mutex_lock(&f->mu);
    f->completed = 1;
    if (failed) f->failed = 1;
    pthread_cond_broadcast(&f->cond);
    pthread_mutex_unlock(&f->mu);
}

static int32_t km_fence_wait_core(KmFence *f, uint64_t timeout_ns) {
    if (!f) return KA_OK;
    pthread_mutex_lock(&f->mu);
    int timed_out = 0;
    if (!f->completed) {
        if (timeout_ns == 0u || timeout_ns == UINT64_MAX) {
            while (!f->completed) pthread_cond_wait(&f->cond, &f->mu);
        } else {
            struct timespec ts;
            clock_gettime(CLOCK_REALTIME, &ts);
            uint64_t add_sec = timeout_ns / 1000000000ULL;
            uint64_t add_ns  = timeout_ns % 1000000000ULL;
            ts.tv_sec += (time_t)add_sec;
            ts.tv_nsec += (long)add_ns;
            if (ts.tv_nsec >= 1000000000L) {
                ts.tv_sec += 1;
                ts.tv_nsec -= 1000000000L;
            }
            while (!f->completed) {
                int r = pthread_cond_timedwait(&f->cond, &f->mu, &ts);
                if (r == ETIMEDOUT) { timed_out = 1; break; }
            }
        }
    }
    int failed = f->failed;
    int done = f->completed;
    pthread_mutex_unlock(&f->mu);
    if (!done && timed_out) return KA_E_TIMEOUT;
    return failed ? KA_E_LOST : KA_OK;
}

static void km_buf_release_core(KmBuf *b) {
    if (!b) return;
    if (atomic_fetch_sub_explicit(&b->refcnt, 1, memory_order_acq_rel) == 1) {
        if (b->producer_fence) km_fence_release_core(b->producer_fence);
        if (b->mtl_buf_retained) {
            @autoreleasepool {
                id<MTLBuffer> tmp = CFBridgingRelease(b->mtl_buf_retained);
                (void)tmp;
            }
            b->mtl_buf_retained = NULL;
        }
        free(b);
    }
}

/* =========================================================================
 * MPSGraph Lowering (All 37 Canonical StableHLO Ops)
 * ========================================================================= */

typedef struct {
    const KhloModule *mod;
    MPSGraph         *graph;
    char             *err_buf;
    size_t            err_cap;
    int32_t           err_code;
} KmLower;

static void lower_fail(KmLower *L, int32_t code, const char *msg) {
    if (L->err_code == KA_OK) {
        L->err_code = code;
        km_set_err(L->err_buf, L->err_cap, msg);
    }
}

static MPSGraphTensor *make_const_scalar_i64(MPSGraph *g, int64_t val, MPSShape *shape) {
    NSData *d = [NSData dataWithBytes:&val length:sizeof(val)];
    MPSGraphTensor *t = [g constantWithData:d shape:@[@1] dataType:MPSDataTypeInt64];
    if (shape && ![shape isEqualToArray:@[@1]]) {
        t = [g broadcastTensor:t toShape:shape name:nil];
    }
    return t;
}

static MPSGraphTensor *make_const_scalar_i32(MPSGraph *g, int32_t val, MPSShape *shape) {
    NSData *d = [NSData dataWithBytes:&val length:sizeof(val)];
    MPSGraphTensor *t = [g constantWithData:d shape:@[@1] dataType:MPSDataTypeInt32];
    if (shape && ![shape isEqualToArray:@[@1]]) {
        t = [g broadcastTensor:t toShape:shape name:nil];
    }
    return t;
}

static int is_f16_or_bf16(uint32_t dt) {
    return dt == KA_DTYPE_F16 || dt == KA_DTYPE_BF16;
}

static MPSGraphTensor *to_u16_bits(MPSGraph *g, MPSGraphTensor *t) {
    return [g reinterpretCastTensor:t toType:MPSDataTypeUInt16 name:nil];
}

static MPSGraphTensor *from_u16_bits(MPSGraph *g, MPSGraphTensor *t, MPSDataType rdt) {
    return [g reinterpretCastTensor:t toType:rdt name:nil];
}

static int khlo_type_is_empty(const KhloType *t) {
    uint64_t n = 0;
    return khlo_type_numel(t, &n) && n == 0u;
}

/* Exact IEEE-754 RNE downcast helper: Apple MPSGraph bare F32->F16 castTensor
 * uses a fast-math epilogue that mangles NaN->Inf, -0.0->+0.0, and RNE ties
 * (e.g. 2049->2050). Round-tripping through UInt16 bits forces exact hardware
 * IEEE-754 RNE conversion with bit-exact NaN, -0.0, and subnormals. */
static MPSGraphTensor *cast_to_mps_dtype(MPSGraph *g, MPSGraphTensor *t, MPSDataType rdt) {
    MPSGraphTensor *c = [g castTensor:t toType:rdt name:nil];
    if (rdt == MPSDataTypeFloat16) {
        c = from_u16_bits(g, to_u16_bits(g, c), MPSDataTypeFloat16);
    }
    return c;
}

static MPSGraphTensor *make_zero_tensor_mps(MPSGraph *g, const KhloType *rt, MPSShape *rshape, MPSDataType rdt) {
    if (is_f16_or_bf16(rt->dtype)) {
        uint16_t z = 0u;
        MPSGraphTensor *sc = [g constantWithData:[NSData dataWithBytes:&z length:2]
                                           shape:@[@1] dataType:MPSDataTypeUInt16];
        NSMutableArray<NSNumber *> *ones = [NSMutableArray arrayWithCapacity:(rt->rank ? rt->rank : 1u)];
        for (uint32_t i = 0; i < (rt->rank ? rt->rank : 1u); i++) [ones addObject:@1];
        MPSGraphTensor *b = [g broadcastTensor:[g reshapeTensor:sc withShape:ones name:nil]
                                       toShape:rshape name:nil];
        return from_u16_bits(g, b, rdt);
    }
    return [g constantWithScalar:0.0 shape:rshape dataType:rdt];
}

static MPSGraphTensor *apply_binary_mps(KmLower *L, KhloOpKind kind, uint32_t dt,
                                        MPSGraphTensor *a, MPSGraphTensor *b) {
    MPSGraph *g = L->graph;
    int is_flt = khlo_dtype_is_float(dt);
    switch (kind) {
    case KHLO_OP_ADD:      return [g additionWithPrimaryTensor:a secondaryTensor:b name:nil];
    case KHLO_OP_SUBTRACT: return [g subtractionWithPrimaryTensor:a secondaryTensor:b name:nil];
    case KHLO_OP_MULTIPLY: return [g multiplicationWithPrimaryTensor:a secondaryTensor:b name:nil];
    case KHLO_OP_DIVIDE:   return [g divisionWithPrimaryTensor:a secondaryTensor:b name:nil];
    case KHLO_OP_POWER:    return [g powerWithPrimaryTensor:a secondaryTensor:b name:nil];
    case KHLO_OP_MAXIMUM:
        if (is_flt) return [g maximumWithNaNPropagationWithPrimaryTensor:a secondaryTensor:b name:nil];
        return [g maximumWithPrimaryTensor:a secondaryTensor:b name:nil];
    case KHLO_OP_MINIMUM:
        if (is_flt) return [g minimumWithNaNPropagationWithPrimaryTensor:a secondaryTensor:b name:nil];
        return [g minimumWithPrimaryTensor:a secondaryTensor:b name:nil];
    case KHLO_OP_AND:
        if (dt == KA_DTYPE_BOOL) return [g logicalANDWithPrimaryTensor:a secondaryTensor:b name:nil];
        return [g bitwiseANDWithPrimaryTensor:a secondaryTensor:b name:nil];
    case KHLO_OP_OR:
        if (dt == KA_DTYPE_BOOL) return [g logicalORWithPrimaryTensor:a secondaryTensor:b name:nil];
        return [g bitwiseORWithPrimaryTensor:a secondaryTensor:b name:nil];
    default:
        lower_fail(L, KA_E_OP, "ker_metal: unsupported binary op");
        return nil;
    }
}

/* Insert `dil - 1` zeros between consecutive elements along `axis` of tensor `x` (shape `dims`). */
static MPSGraphTensor *dilate_axis_mps(KmLower *L, MPSGraph *g, MPSGraphTensor *x,
                                       int64_t *dims, uint32_t rank,
                                       uint32_t axis, int64_t dil) {
    if (dil <= 1 || dims[axis] <= 1) return x;
    int64_t len = dims[axis];
    if (len > INT64_MAX / dil) {
        lower_fail(L, KA_E_SHAPE, "ker_metal: dilation length overflow");
        return nil;
    }
    /* Reshape [..., len, ...] -> [..., len, 1, ...] */
    NSMutableArray<NSNumber *> *sh1 = [NSMutableArray arrayWithCapacity:rank + 1u];
    NSMutableArray<NSNumber *> *lpad = [NSMutableArray arrayWithCapacity:rank + 1u];
    NSMutableArray<NSNumber *> *rpad = [NSMutableArray arrayWithCapacity:rank + 1u];
    for (uint32_t d = 0; d < rank; d++) {
        [sh1 addObject:@(dims[d])];
        [lpad addObject:@0];
        [rpad addObject:@0];
        if (d == axis) {
            [sh1 addObject:@1];
            [lpad addObject:@0];
            [rpad addObject:@(dil - 1)];
        }
    }
    MPSGraphTensor *r1 = [g reshapeTensor:x withShape:sh1 name:nil];
    MPSGraphTensor *p1 = [g padTensor:r1 withPaddingMode:MPSGraphPaddingModeConstant
                          leftPadding:lpad rightPadding:rpad constantValue:0.0 name:nil];
    int64_t expanded = len * dil;
    NSMutableArray<NSNumber *> *sh2 = [NSMutableArray arrayWithCapacity:rank];
    for (uint32_t d = 0; d < rank; d++) {
        [sh2 addObject:@((d == axis) ? expanded : dims[d])];
    }
    MPSGraphTensor *r2 = [g reshapeTensor:p1 withShape:sh2 name:nil];
    int64_t final_len = (len - 1) * dil + 1;
    MPSGraphTensor *sl = [g sliceTensor:r2 dimension:axis start:0 length:(NSInteger)final_len name:nil];
    dims[axis] = final_len;
    return sl;
}

static int find_const_i64_in_block(const KhloBlock *blk, uint32_t vid, int64_t *out) {
    if (!blk) return 0;
    for (uint32_t i = 0; i < blk->n_ops; i++) {
        const KhloOp *o = &blk->ops[i];
        if (o->kind == KHLO_OP_CONSTANT && o->n_results == 1u && o->results[0] == vid &&
            o->u.constant.is_splat) {
            int64_t v = 0;
            memcpy(&v, o->u.constant.splat_bytes, sizeof v);
            *out = v;
            return 1;
        }
    }
    return 0;
}

static int detect_static_while_trips(const KhloModule *mod, const KhloBlock *outer,
                                     const KhloOp *wop, int64_t *out_start,
                                     int64_t *out_step, uint64_t *out_trips) {
    if (!outer || !wop || wop->n_inputs == 0u) return 0;
    const KhloBlock *cond = wop->u.while_op.cond;
    const KhloBlock *body = wop->u.while_op.body;
    if (!cond || !body || cond->n_args == 0u || cond->n_rets != 1u || body->n_rets == 0u) return 0;
    if (mod->values[wop->inputs[0]].dtype != KA_DTYPE_I64 ||
        mod->values[wop->inputs[0]].rank != 0u) return 0;

    int64_t start = 0;
    if (!find_const_i64_in_block(outer, wop->inputs[0], &start)) return 0;

    /* Find compare op defining cond->ret_ids[0] */
    const KhloOp *cmp = NULL;
    for (uint32_t i = 0; i < cond->n_ops; i++) {
        if (cond->ops[i].n_results == 1u && cond->ops[i].results[0] == cond->ret_ids[0]) {
            cmp = &cond->ops[i];
            break;
        }
    }
    if (!cmp || cmp->kind != KHLO_OP_COMPARE || cmp->inputs[0] != cond->arg_ids[0]) return 0;
    if (cmp->u.compare.dir != KHLO_CMP_LT && cmp->u.compare.dir != KHLO_CMP_LE) return 0;
    int64_t limit = 0;
    if (!find_const_i64_in_block(cond, cmp->inputs[1], &limit)) return 0;

    /* Find add op defining body->ret_ids[0] = body->arg_ids[0] + const_step */
    const KhloOp *inc = NULL;
    for (uint32_t i = 0; i < body->n_ops; i++) {
        if (body->ops[i].n_results == 1u && body->ops[i].results[0] == body->ret_ids[0]) {
            inc = &body->ops[i];
            break;
        }
    }
    if (!inc || inc->kind != KHLO_OP_ADD) return 0;
    int64_t step = 0;
    if (inc->inputs[0] == body->arg_ids[0]) {
        if (!find_const_i64_in_block(body, inc->inputs[1], &step)) return 0;
    } else if (inc->inputs[1] == body->arg_ids[0]) {
        if (!find_const_i64_in_block(body, inc->inputs[0], &step)) return 0;
    } else {
        return 0;
    }
    if (step <= 0) return 0;

    uint64_t trips = 0u;
    uint64_t ustep = (uint64_t)step;
    if (cmp->u.compare.dir == KHLO_CMP_LT) {
        if (start < limit) {
            uint64_t diff = (uint64_t)limit - (uint64_t)start;
            trips = (diff - 1u) / ustep + 1u;
        }
    } else {
        if (start <= limit) {
            uint64_t diff = (uint64_t)limit - (uint64_t)start;
            trips = diff / ustep + 1u;
        }
    }
    if (trips > 4096u) return 0;
    *out_start = start;
    *out_step = step;
    *out_trips = trips;
    return 1;
}

static int lower_block(KmLower *L, const KhloBlock *blk,
                       NSMutableDictionary<NSNumber *, MPSGraphTensor *> *env);

static int lower_op(KmLower *L, const KhloBlock *cur_blk, const KhloOp *op,
                    NSMutableDictionary<NSNumber *, MPSGraphTensor *> *env) {
    MPSGraph *g = L->graph;

    if (op->kind == KHLO_OP_WHILE) {
        int64_t w_start = 0, w_step = 1;
        uint64_t w_trips = 0u;
        if (detect_static_while_trips(L->mod, cur_blk, op, &w_start, &w_step, &w_trips)) {
            const KhloBlock *body_blk = op->u.while_op.body;
            NSMutableArray<MPSGraphTensor *> *cur = [NSMutableArray arrayWithCapacity:op->n_inputs];
            for (uint32_t i = 0; i < op->n_inputs; i++) {
                MPSGraphTensor *t0 = env[@(op->inputs[i])];
                if (!t0) { lower_fail(L, KA_E_COMPILE, "ker_metal: missing while operand"); return 0; }
                [cur addObject:t0];
            }
            for (uint64_t it = 0u; it < w_trips; it++) {
                NSMutableDictionary<NSNumber *, MPSGraphTensor *> *benv = [env mutableCopy];
                int64_t iv = (int64_t)((uint64_t)w_start + it * (uint64_t)w_step);
                benv[@(body_blk->arg_ids[0])] = make_const_scalar_i64(g, iv, @[@1]);
                for (uint32_t i = 1u; i < body_blk->n_args; i++) {
                    benv[@(body_blk->arg_ids[i])] = cur[i];
                }
                if (!lower_block(L, body_blk, benv)) return 0;
                for (uint32_t i = 0u; i < body_blk->n_rets; i++) {
                    cur[i] = benv[@(body_blk->ret_ids[i])];
                }
            }
            for (uint32_t i = 0u; i < op->n_results; i++) env[@(op->results[i])] = cur[i];
            return 1;
        }
        NSMutableArray<MPSGraphTensor *> *inits = [NSMutableArray arrayWithCapacity:op->n_inputs];
        for (uint32_t i = 0; i < op->n_inputs; i++) {
            MPSGraphTensor *t = env[@(op->inputs[i])];
            if (!t) { lower_fail(L, KA_E_COMPILE, "ker_metal: missing while operand"); return 0; }
            [inits addObject:t];
        }
        const KhloBlock *cond_blk = op->u.while_op.cond;
        const KhloBlock *body_blk = op->u.while_op.body;
        NSDictionary<NSNumber *, MPSGraphTensor *> *outer_snapshot = [env copy];

        NSArray<MPSGraphTensor *> *wres = [g whileWithInitialInputs:inits
            before:^MPSGraphTensor *(NSArray<MPSGraphTensor *> *inputTensors,
                                     NSMutableArray<MPSGraphTensor *> *resultTensors) {
                [resultTensors addObjectsFromArray:inputTensors];
                NSMutableDictionary<NSNumber *, MPSGraphTensor *> *cenv = [outer_snapshot mutableCopy];
                for (uint32_t i = 0; i < cond_blk->n_args; i++) {
                    cenv[@(cond_blk->arg_ids[i])] = inputTensors[i];
                }
                if (!lower_block(L, cond_blk, cenv)) {
                    return [g constantWithScalar:0.0 shape:@[] dataType:MPSDataTypeBool];
                }
                MPSGraphTensor *pred = cenv[@(cond_blk->ret_ids[0])];
                return [g reshapeTensor:pred withShape:@[] name:nil];
            }
            after:^NSArray<MPSGraphTensor *> *(NSArray<MPSGraphTensor *> *bodyArgs) {
                NSMutableDictionary<NSNumber *, MPSGraphTensor *> *benv = [outer_snapshot mutableCopy];
                for (uint32_t i = 0; i < body_blk->n_args; i++) {
                    benv[@(body_blk->arg_ids[i])] = bodyArgs[i];
                }
                if (!lower_block(L, body_blk, benv)) return bodyArgs;
                NSMutableArray<MPSGraphTensor *> *outs = [NSMutableArray arrayWithCapacity:body_blk->n_rets];
                for (uint32_t i = 0; i < body_blk->n_rets; i++) {
                    [outs addObject:benv[@(body_blk->ret_ids[i])]];
                }
                return outs;
            }
            name:nil];
        if (L->err_code != KA_OK || !wres || wres.count != op->n_results) {
            lower_fail(L, KA_E_COMPILE, "ker_metal: while lowering failed");
            return 0;
        }
        for (uint32_t i = 0; i < op->n_results; i++) env[@(op->results[i])] = wres[i];
        return 1;
    }

    uint32_t rvid = op->results[0];
    const KhloType *rt = &L->mod->values[rvid];
    MPSDataType rdt = MPSDataTypeFloat32;
    if (!ka_to_mps_dtype(rt->dtype, &rdt)) {
        lower_fail(L, KA_E_DTYPE, "E_DEVICE_DTYPE_UNSUPPORTED: Metal/MPSGraph does not support F64");
        return 0;
    }
    if (khlo_type_is_empty(rt)) {
        env[@(rvid)] = (id)[NSNull null];
        return 1;
    }
    MPSShape *rshape = mps_shape_from_khlo(rt);
    MPSGraphTensor *res = nil;

    switch (op->kind) {
    case KHLO_OP_CONSTANT: {
        size_t esz = khlo_dtype_size(rt->dtype);
        int bit16 = is_f16_or_bf16(rt->dtype);
        MPSDataType cdt = bit16 ? MPSDataTypeUInt16 : rdt;
        if (op->u.constant.is_splat) {
            NSData *d = [NSData dataWithBytes:op->u.constant.splat_bytes length:esz];
            MPSGraphTensor *sc = [g constantWithData:d shape:@[@1] dataType:cdt];
            if (rt->rank == 0u) {
                res = sc;
            } else {
                NSMutableArray<NSNumber *> *ones = [NSMutableArray arrayWithCapacity:rt->rank];
                for (uint32_t i = 0; i < rt->rank; i++) [ones addObject:@1];
                MPSGraphTensor *rs = [g reshapeTensor:sc withShape:ones name:nil];
                res = [g broadcastTensor:rs toShape:rshape name:nil];
            }
        } else {
            NSData *d = [NSData dataWithBytes:op->u.constant.data length:op->u.constant.data_bytes];
            res = [g constantWithData:d shape:rshape dataType:cdt];
        }
        if (bit16) res = from_u16_bits(g, res, rdt);
        break;
    }

    case KHLO_OP_ADD: case KHLO_OP_SUBTRACT: case KHLO_OP_MULTIPLY: case KHLO_OP_DIVIDE:
    case KHLO_OP_POWER: case KHLO_OP_MAXIMUM: case KHLO_OP_MINIMUM: case KHLO_OP_AND: case KHLO_OP_OR: {
        MPSGraphTensor *a = env[@(op->inputs[0])];
        MPSGraphTensor *b = env[@(op->inputs[1])];
        if (is_f16_or_bf16(rt->dtype)) {
            /* Upcast F16/BF16 arithmetic to F32 so inf/2, NaN propagation, and precision stay exact */
            MPSGraphTensor *a32 = [g castTensor:a toType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *b32 = [g castTensor:b toType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *r32 = apply_binary_mps(L, op->kind, KA_DTYPE_F32, a32, b32);
            res = r32 ? cast_to_mps_dtype(g, r32, rdt) : nil;
        } else {
            res = apply_binary_mps(L, op->kind, rt->dtype, a, b);
        }
        break;
    }

    case KHLO_OP_NEGATE: {
        MPSGraphTensor *a = env[@(op->inputs[0])];
        if (is_f16_or_bf16(rt->dtype)) {
            /* Bit-exact IEEE-754 sign-bit flip in UInt16: preserves NaN, -0.0, +/-Inf! */
            uint16_t sign_bit = 0x8000u;
            MPSGraphTensor *mask = [g constantWithData:[NSData dataWithBytes:&sign_bit length:2]
                                                 shape:@[@1] dataType:MPSDataTypeUInt16];
            MPSGraphTensor *au = to_u16_bits(g, a);
            res = from_u16_bits(g, [g bitwiseXORWithPrimaryTensor:au secondaryTensor:mask name:nil], rdt);
        } else {
            res = [g negativeWithTensor:a name:nil];
        }
        break;
    }

    case KHLO_OP_ABS: case KHLO_OP_EXPONENTIAL: case KHLO_OP_LOG:
    case KHLO_OP_SQRT: case KHLO_OP_TANH: case KHLO_OP_SINE: case KHLO_OP_COSINE: {
        MPSGraphTensor *a = env[@(op->inputs[0])];
        int up16 = is_f16_or_bf16(rt->dtype);
        MPSGraphTensor *w = up16 ? [g castTensor:a toType:MPSDataTypeFloat32 name:nil] : a;
        MPSGraphTensor *r = nil;
        switch (op->kind) {
        case KHLO_OP_ABS:         r = [g absoluteWithTensor:w name:nil]; break;
        case KHLO_OP_EXPONENTIAL: r = [g exponentWithTensor:w name:nil]; break;
        case KHLO_OP_LOG:         r = [g logarithmWithTensor:w name:nil]; break;
        case KHLO_OP_SQRT:        r = [g squareRootWithTensor:w name:nil]; break;
        case KHLO_OP_TANH: {
            MPSGraphTensor *t = [g tanhWithTensor:w name:nil];
            /* Apple MPSGraph tanh(NaN) returns 1.0 on AGX; explicitly propagate NaN! */
            MPSGraphTensor *nan_m = [g isNaNWithTensor:w name:nil];
            r = [g selectWithPredicateTensor:nan_m truePredicateTensor:w falsePredicateTensor:t name:nil];
            break;
        }
        case KHLO_OP_SINE:        r = [g sinWithTensor:w name:nil]; break;
        case KHLO_OP_COSINE:      r = [g cosWithTensor:w name:nil]; break;
        default: break;
        }
        res = (up16 && r) ? cast_to_mps_dtype(g, r, rdt) : r;
        break;
    }

    case KHLO_OP_NOT:
        res = [g notWithTensor:env[@(op->inputs[0])] name:nil];
        break;

    case KHLO_OP_COMPARE: {
        const KhloType *at = &L->mod->values[op->inputs[0]];
        MPSGraphTensor *a = env[@(op->inputs[0])];
        MPSGraphTensor *b = env[@(op->inputs[1])];
        if (is_f16_or_bf16(at->dtype)) {
            a = [g castTensor:a toType:MPSDataTypeFloat32 name:nil];
            b = [g castTensor:b toType:MPSDataTypeFloat32 name:nil];
        }
        switch (op->u.compare.dir) {
        case KHLO_CMP_EQ: res = [g equalWithPrimaryTensor:a secondaryTensor:b name:nil]; break;
        case KHLO_CMP_NE: res = [g notEqualWithPrimaryTensor:a secondaryTensor:b name:nil]; break;
        case KHLO_CMP_LT: res = [g lessThanWithPrimaryTensor:a secondaryTensor:b name:nil]; break;
        case KHLO_CMP_LE: res = [g lessThanOrEqualToWithPrimaryTensor:a secondaryTensor:b name:nil]; break;
        case KHLO_CMP_GT: res = [g greaterThanWithPrimaryTensor:a secondaryTensor:b name:nil]; break;
        case KHLO_CMP_GE: res = [g greaterThanOrEqualToWithPrimaryTensor:a secondaryTensor:b name:nil]; break;
        }
        break;
    }

    case KHLO_OP_SELECT: {
        const KhloType *ct = &L->mod->values[op->inputs[0]];
        MPSGraphTensor *c = env[@(op->inputs[0])];
        MPSGraphTensor *a = env[@(op->inputs[1])];
        MPSGraphTensor *b = env[@(op->inputs[2])];
        if (ct->rank == 0u && rt->rank > 0u) {
            NSMutableArray<NSNumber *> *ones = [NSMutableArray arrayWithCapacity:rt->rank];
            for (uint32_t i = 0; i < rt->rank; i++) [ones addObject:@1];
            c = [g broadcastTensor:[g reshapeTensor:c withShape:ones name:nil] toShape:rshape name:nil];
        }
        if (is_f16_or_bf16(rt->dtype)) {
            MPSGraphTensor *sel = [g selectWithPredicateTensor:c
                                           truePredicateTensor:to_u16_bits(g, a)
                                          falsePredicateTensor:to_u16_bits(g, b)
                                                          name:nil];
            res = from_u16_bits(g, sel, rdt);
        } else {
            res = [g selectWithPredicateTensor:c truePredicateTensor:a falsePredicateTensor:b name:nil];
        }
        break;
    }

    case KHLO_OP_CONVERT: {
        const KhloType *at = &L->mod->values[op->inputs[0]];
        MPSGraphTensor *a = env[@(op->inputs[0])];
        if (at->dtype == rt->dtype) {
            res = a;
        } else if (at->dtype == KA_DTYPE_BF16 && rt->dtype == KA_DTYPE_F16) {
            MPSGraphTensor *f32 = [g castTensor:a toType:MPSDataTypeFloat32 name:nil];
            res = cast_to_mps_dtype(g, f32, MPSDataTypeFloat16);
        } else if (at->dtype == KA_DTYPE_F16 && rt->dtype == KA_DTYPE_BF16) {
            MPSGraphTensor *f32 = [g castTensor:a toType:MPSDataTypeFloat32 name:nil];
            res = [g castTensor:f32 toType:MPSDataTypeBFloat16 name:nil];
        } else {
            res = cast_to_mps_dtype(g, a, rdt);
        }
        break;
    }

    case KHLO_OP_RESHAPE: {
        MPSGraphTensor *a = env[@(op->inputs[0])];
        if (is_f16_or_bf16(rt->dtype)) {
            res = from_u16_bits(g, [g reshapeTensor:to_u16_bits(g, a) withShape:rshape name:nil], rdt);
        } else {
            res = [g reshapeTensor:a withShape:rshape name:nil];
        }
        break;
    }

    case KHLO_OP_BROADCAST_IN_DIM: {
        const KhloType *at = &L->mod->values[op->inputs[0]];
        MPSGraphTensor *a = env[@(op->inputs[0])];
        if (rt->rank == 0u) {
            res = a;
            break;
        }
        int bit16 = is_f16_or_bf16(rt->dtype);
        if (bit16) a = to_u16_bits(g, a);
        /* Sort broadcast_dimensions if non-monotonic by permuting input first */
        uint32_t order[KER_ACCEL_MAX_RANK];
        for (uint32_t i = 0; i < at->rank; i++) order[i] = i;
        int needs_perm = 0;
        for (uint32_t i = 0; i < at->rank; i++) {
            for (uint32_t j = i + 1u; j < at->rank; j++) {
                if (op->u.bcast.dims[order[j]] < op->u.bcast.dims[order[i]]) {
                    uint32_t tmp = order[i]; order[i] = order[j]; order[j] = tmp;
                    needs_perm = 1;
                }
            }
        }
        if (needs_perm && at->rank > 1u) {
            NSMutableArray<NSNumber *> *perm = [NSMutableArray arrayWithCapacity:at->rank];
            for (uint32_t i = 0; i < at->rank; i++) [perm addObject:@(order[i])];
            a = [g transposeTensor:a permutation:perm name:nil];
        }
        NSMutableArray<NSNumber *> *mid = [NSMutableArray arrayWithCapacity:rt->rank];
        for (uint32_t d = 0; d < rt->rank; d++) [mid addObject:@1];
        for (uint32_t i = 0; i < at->rank; i++) {
            mid[op->u.bcast.dims[order[i]]] = @(at->dims[order[i]]);
        }
        MPSGraphTensor *rs = [g reshapeTensor:a withShape:mid name:nil];
        res = [g broadcastTensor:rs toShape:rshape name:nil];
        if (bit16) res = from_u16_bits(g, res, rdt);
        break;
    }

    case KHLO_OP_TRANSPOSE: {
        MPSGraphTensor *a = env[@(op->inputs[0])];
        if (op->u.transpose.n_perm <= 1u) {
            res = a;
        } else {
            int bit16 = is_f16_or_bf16(rt->dtype);
            if (bit16) a = to_u16_bits(g, a);
            NSMutableArray<NSNumber *> *perm = [NSMutableArray arrayWithCapacity:op->u.transpose.n_perm];
            for (uint32_t i = 0; i < op->u.transpose.n_perm; i++) [perm addObject:@(op->u.transpose.perm[i])];
            res = [g transposeTensor:a permutation:perm name:nil];
            if (bit16) res = from_u16_bits(g, res, rdt);
        }
        break;
    }

    case KHLO_OP_SLICE: {
        MPSGraphTensor *a = env[@(op->inputs[0])];
        if (op->u.slice.n_dims == 0u) {
            res = a;
        } else {
            int bit16 = is_f16_or_bf16(rt->dtype);
            if (bit16) a = to_u16_bits(g, a);
            NSMutableArray<NSNumber *> *st = [NSMutableArray arrayWithCapacity:op->u.slice.n_dims];
            NSMutableArray<NSNumber *> *en = [NSMutableArray arrayWithCapacity:op->u.slice.n_dims];
            NSMutableArray<NSNumber *> *sd = [NSMutableArray arrayWithCapacity:op->u.slice.n_dims];
            for (uint32_t i = 0; i < op->u.slice.n_dims; i++) {
                [st addObject:@(op->u.slice.starts[i])];
                [en addObject:@(op->u.slice.limits[i])];
                [sd addObject:@(op->u.slice.strides[i])];
            }
            res = [g sliceTensor:a starts:st ends:en strides:sd name:nil];
            if (bit16) res = from_u16_bits(g, res, rdt);
        }
        break;
    }

    case KHLO_OP_PAD: {
        const KhloType *at = &L->mod->values[op->inputs[0]];
        MPSGraphTensor *a = env[@(op->inputs[0])];
        MPSGraphTensor *pv = env[@(op->inputs[1])];
        int bit16 = is_f16_or_bf16(rt->dtype);
        if (khlo_type_is_empty(at)) {
            MPSGraphTensor *pvw = bit16 ? to_u16_bits(g, pv) : pv;
            NSMutableArray<NSNumber *> *ones_r = [NSMutableArray arrayWithCapacity:(rt->rank ? rt->rank : 1u)];
            for (uint32_t d = 0; d < (rt->rank ? rt->rank : 1u); d++) [ones_r addObject:@1];
            res = [g broadcastTensor:[g reshapeTensor:pvw withShape:ones_r name:nil] toShape:rshape name:nil];
            if (bit16) res = from_u16_bits(g, res, rdt);
            break;
        }
        if (bit16) {
            a = to_u16_bits(g, a);
            pv = to_u16_bits(g, pv);
        }
        int64_t cur_dims[KER_ACCEL_MAX_RANK];
        for (uint32_t d = 0; d < at->rank; d++) cur_dims[d] = at->dims[d];

        /* Handle interior padding by dilating each axis (with 0) then blending mask if pad_val != 0 */
        int any_interior = 0;
        for (uint32_t d = 0; d < op->u.pad.n_dims; d++) {
            if (op->u.pad.interior[d] < 0 || op->u.pad.interior[d] >= INT64_MAX) {
                lower_fail(L, KA_E_SHAPE, "ker_metal: invalid interior padding");
                return 0;
            }
            if (op->u.pad.interior[d] > 0) any_interior = 1;
        }
        MPSGraphTensor *x = a;
        if (any_interior) {
            for (uint32_t d = 0; d < op->u.pad.n_dims; d++) {
                if (op->u.pad.interior[d] > 0) {
                    x = dilate_axis_mps(L, g, x, cur_dims, at->rank, d, op->u.pad.interior[d] + 1);
                    if (!x) return 0;
                }
            }
        }
        /* Handle negative edge padding by slicing first */
        int any_neg = 0;
        for (uint32_t d = 0; d < op->u.pad.n_dims; d++) {
            if (op->u.pad.low[d] < 0 || op->u.pad.high[d] < 0) any_neg = 1;
        }
        NSMutableArray<NSNumber *> *lpad = [NSMutableArray arrayWithCapacity:op->u.pad.n_dims];
        NSMutableArray<NSNumber *> *rpad = [NSMutableArray arrayWithCapacity:op->u.pad.n_dims];
        if (any_neg) {
            NSMutableArray<NSNumber *> *st = [NSMutableArray arrayWithCapacity:op->u.pad.n_dims];
            NSMutableArray<NSNumber *> *en = [NSMutableArray arrayWithCapacity:op->u.pad.n_dims];
            NSMutableArray<NSNumber *> *sd = [NSMutableArray arrayWithCapacity:op->u.pad.n_dims];
            for (uint32_t d = 0; d < op->u.pad.n_dims; d++) {
                int64_t lo = op->u.pad.low[d], hi = op->u.pad.high[d];
                if (lo == INT64_MIN || hi == INT64_MIN ||
                    (lo < 0 && -lo > cur_dims[d]) || (hi < 0 && -hi > cur_dims[d])) {
                    lower_fail(L, KA_E_SHAPE, "ker_metal: negative pad exceeds dimension");
                    return 0;
                }
                int64_t s = (lo < 0) ? -lo : 0;
                int64_t e = cur_dims[d] + ((hi < 0) ? hi : 0);
                if (s > e) { lower_fail(L, KA_E_SHAPE, "ker_metal: pad crop inverted"); return 0; }
                [st addObject:@(s)]; [en addObject:@(e)]; [sd addObject:@1];
                [lpad addObject:@((lo > 0) ? lo : 0)];
                [rpad addObject:@((hi > 0) ? hi : 0)];
            }
            x = [g sliceTensor:x starts:st ends:en strides:sd name:nil];
        } else {
            for (uint32_t d = 0; d < op->u.pad.n_dims; d++) {
                [lpad addObject:@(op->u.pad.low[d])];
                [rpad addObject:@(op->u.pad.high[d])];
            }
        }
        /* Pad with 0 constant, then if pad_val may be non-zero blend using padded bool mask */
        MPSGraphTensor *padded = [g padTensor:x withPaddingMode:MPSGraphPaddingModeConstant
                                  leftPadding:lpad rightPadding:rpad constantValue:0.0 name:nil];
        if (at->rank > 0u) {
            /* Build exact mask of original elements so dynamic/non-zero pad_val is honored */
            MPSGraphTensor *ones_mask = [g constantWithScalar:1.0 shape:mps_shape_from_khlo(at) dataType:MPSDataTypeBool];
            int64_t mdims[KER_ACCEL_MAX_RANK];
            for (uint32_t d = 0; d < at->rank; d++) mdims[d] = at->dims[d];
            if (any_interior) {
                for (uint32_t d = 0; d < op->u.pad.n_dims; d++) {
                    if (op->u.pad.interior[d] > 0) {
                        ones_mask = dilate_axis_mps(L, g, ones_mask, mdims, at->rank, d, op->u.pad.interior[d] + 1);
                        if (!ones_mask) return 0;
                    }
                }
            }
            if (any_neg) {
                NSMutableArray<NSNumber *> *st = [NSMutableArray arrayWithCapacity:op->u.pad.n_dims];
                NSMutableArray<NSNumber *> *en = [NSMutableArray arrayWithCapacity:op->u.pad.n_dims];
                NSMutableArray<NSNumber *> *sd = [NSMutableArray arrayWithCapacity:op->u.pad.n_dims];
                for (uint32_t d = 0; d < op->u.pad.n_dims; d++) {
                    int64_t s = (op->u.pad.low[d] < 0) ? -op->u.pad.low[d] : 0;
                    int64_t e = mdims[d] + ((op->u.pad.high[d] < 0) ? op->u.pad.high[d] : 0);
                    [st addObject:@(s)]; [en addObject:@(e)]; [sd addObject:@1];
                }
                ones_mask = [g sliceTensor:ones_mask starts:st ends:en strides:sd name:nil];
            }
            MPSGraphTensor *mask = [g padTensor:ones_mask withPaddingMode:MPSGraphPaddingModeConstant
                                    leftPadding:lpad rightPadding:rpad constantValue:0.0 name:nil];
            NSMutableArray<NSNumber *> *ones_r = [NSMutableArray arrayWithCapacity:rt->rank];
            for (uint32_t d = 0; d < rt->rank; d++) [ones_r addObject:@1];
            MPSGraphTensor *pv_b = [g broadcastTensor:[g reshapeTensor:pv withShape:ones_r name:nil] toShape:rshape name:nil];
            res = [g selectWithPredicateTensor:mask truePredicateTensor:padded falsePredicateTensor:pv_b name:nil];
        } else {
            res = padded;
        }
        if (bit16) res = from_u16_bits(g, res, rdt);
        break;
    }

    case KHLO_OP_REVERSE: {
        MPSGraphTensor *a = env[@(op->inputs[0])];
        if (op->u.reverse.n_dims == 0u) {
            res = a;
        } else {
            int bit16 = is_f16_or_bf16(rt->dtype);
            if (bit16) a = to_u16_bits(g, a);
            NSMutableArray<NSNumber *> *axes = [NSMutableArray arrayWithCapacity:op->u.reverse.n_dims];
            for (uint32_t i = 0; i < op->u.reverse.n_dims; i++) [axes addObject:@(op->u.reverse.dims[i])];
            res = [g reverseTensor:a axes:axes name:nil];
            if (bit16) res = from_u16_bits(g, res, rdt);
        }
        break;
    }

    case KHLO_OP_CONCATENATE: {
        int bit16 = is_f16_or_bf16(rt->dtype);
        NSMutableArray<MPSGraphTensor *> *arr = [NSMutableArray arrayWithCapacity:op->n_inputs];
        for (uint32_t i = 0; i < op->n_inputs; i++) {
            if (khlo_type_is_empty(&L->mod->values[op->inputs[i]])) continue;
            MPSGraphTensor *t = env[@(op->inputs[i])];
            [arr addObject:(bit16 ? to_u16_bits(g, t) : t)];
        }
        res = (arr.count == 1u) ? arr[0] : [g concatTensors:arr dimension:(NSInteger)op->u.concat.axis name:nil];
        if (bit16) res = from_u16_bits(g, res, rdt);
        break;
    }

    case KHLO_OP_REDUCE: {
        const KhloType *at = &L->mod->values[op->inputs[0]];
        MPSGraphTensor *a = env[@(op->inputs[0])];
        MPSGraphTensor *init = env[@(op->inputs[1])];
        int empty_red = 0;
        for (uint32_t i = 0; i < op->u.reduce.n_dims; i++) {
            if (at->dims[op->u.reduce.dims[i]] == 0) empty_red = 1;
        }
        if (empty_red) {
            int bit16 = is_f16_or_bf16(rt->dtype);
            MPSGraphTensor *iv = bit16 ? to_u16_bits(g, init) : init;
            NSMutableArray<NSNumber *> *ones = [NSMutableArray arrayWithCapacity:(rt->rank ? rt->rank : 1u)];
            for (uint32_t i = 0; i < (rt->rank ? rt->rank : 1u); i++) [ones addObject:@1];
            res = [g broadcastTensor:[g reshapeTensor:iv withShape:ones name:nil] toShape:rshape name:nil];
            if (bit16) res = from_u16_bits(g, res, rdt);
            break;
        }
        int up16 = is_f16_or_bf16(rt->dtype);
        uint32_t work_ka = up16 ? KA_DTYPE_F32 : rt->dtype;
        MPSDataType work_mps = up16 ? MPSDataTypeFloat32 : rdt;
        MPSGraphTensor *wa = up16 ? [g castTensor:a toType:MPSDataTypeFloat32 name:nil] : a;
        MPSGraphTensor *wi = up16 ? [g castTensor:init toType:MPSDataTypeFloat32 name:nil] : init;
        if (op->u.reduce.n_dims == 0u) {
            MPSGraphTensor *r = apply_binary_mps(L, op->u.reduce.reducer_kind, work_ka, wa,
                                                 [g broadcastTensor:wi toShape:rshape name:nil]);
            res = (up16 && r) ? cast_to_mps_dtype(g, r, rdt) : r;
            break;
        }
        NSMutableArray<NSNumber *> *axes = [NSMutableArray arrayWithCapacity:op->u.reduce.n_dims];
        for (uint32_t i = 0; i < op->u.reduce.n_dims; i++) [axes addObject:@(op->u.reduce.dims[i])];
        MPSGraphTensor *red = nil;
        int is_flt = khlo_dtype_is_float(work_ka);
        switch (op->u.reduce.reducer_kind) {
        case KHLO_OP_ADD:      red = [g reductionSumWithTensor:wa axes:axes name:nil]; break;
        case KHLO_OP_MAXIMUM:
            red = is_flt ? [g reductionMaximumPropagateNaNWithTensor:wa axes:axes name:nil]
                         : [g reductionMaximumWithTensor:wa axes:axes name:nil];
            break;
        case KHLO_OP_MINIMUM:
            red = is_flt ? [g reductionMinimumPropagateNaNWithTensor:wa axes:axes name:nil]
                         : [g reductionMinimumWithTensor:wa axes:axes name:nil];
            break;
        case KHLO_OP_MULTIPLY: red = [g reductionProductWithTensor:wa axes:axes name:nil]; break;
        case KHLO_OP_AND:      red = [g reductionAndWithTensor:wa axes:axes name:nil]; break;
        case KHLO_OP_OR:       red = [g reductionOrWithTensor:wa axes:axes name:nil]; break;
        default:
            lower_fail(L, KA_E_OP, "ker_metal: unsupported reduce combiner");
            return 0;
        }
        if (red.dataType != work_mps) {
            red = [g castTensor:red toType:work_mps name:nil];
        }
        red = [g reshapeTensor:red withShape:rshape name:nil];
        /* Combine with init value (handles non-identity init cleanly) */
        NSMutableArray<NSNumber *> *ones = [NSMutableArray arrayWithCapacity:(rt->rank ? rt->rank : 1u)];
        for (uint32_t i = 0; i < (rt->rank ? rt->rank : 1u); i++) [ones addObject:@1];
        MPSGraphTensor *init_b = [g broadcastTensor:[g reshapeTensor:wi withShape:ones name:nil]
                                            toShape:rshape name:nil];
        MPSGraphTensor *comb = apply_binary_mps(L, op->u.reduce.reducer_kind, work_ka, red, init_b);
        res = (up16 && comb) ? cast_to_mps_dtype(g, comb, rdt) : comb;
        break;
    }

    case KHLO_OP_DOT_GENERAL: {
        const KhloType *at = &L->mod->values[op->inputs[0]];
        const KhloType *bt = &L->mod->values[op->inputs[1]];
        MPSGraphTensor *a = env[@(op->inputs[0])];
        MPSGraphTensor *b = env[@(op->inputs[1])];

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

        int64_t B = 1, M = 1, N = 1, K = 1;
        for (uint32_t i = 0; i < op->u.dot.n_batch; i++)    B *= at->dims[op->u.dot.lhs_batch[i]];
        for (uint32_t i = 0; i < n_af; i++)                 M *= at->dims[a_free[i]];
        for (uint32_t i = 0; i < n_bf; i++)                 N *= bt->dims[b_free[i]];
        for (uint32_t i = 0; i < op->u.dot.n_contract; i++) K *= at->dims[op->u.dot.lhs_contract[i]];

        if (K == 0) {
            res = make_zero_tensor_mps(g, rt, rshape, rdt);
            break;
        }

        int bit16 = is_f16_or_bf16(rt->dtype);
        if (bit16) {
            a = to_u16_bits(g, a);
            b = to_u16_bits(g, b);
        }

        /* Permute A -> [batch..., a_free..., contract...] */
        if (at->rank > 1u) {
            NSMutableArray<NSNumber *> *pa = [NSMutableArray arrayWithCapacity:at->rank];
            int ident = 1; uint32_t idx = 0;
            for (uint32_t i = 0; i < op->u.dot.n_batch; i++, idx++) {
                [pa addObject:@(op->u.dot.lhs_batch[i])];
                if (op->u.dot.lhs_batch[i] != idx) ident = 0;
            }
            for (uint32_t i = 0; i < n_af; i++, idx++) {
                [pa addObject:@(a_free[i])];
                if (a_free[i] != idx) ident = 0;
            }
            for (uint32_t i = 0; i < op->u.dot.n_contract; i++, idx++) {
                [pa addObject:@(op->u.dot.lhs_contract[i])];
                if (op->u.dot.lhs_contract[i] != idx) ident = 0;
            }
            if (!ident) a = [g transposeTensor:a permutation:pa name:nil];
        }
        /* Permute B -> [batch..., contract..., b_free...] */
        if (bt->rank > 1u) {
            NSMutableArray<NSNumber *> *pb = [NSMutableArray arrayWithCapacity:bt->rank];
            int ident = 1; uint32_t idx = 0;
            for (uint32_t i = 0; i < op->u.dot.n_batch; i++, idx++) {
                [pb addObject:@(op->u.dot.rhs_batch[i])];
                if (op->u.dot.rhs_batch[i] != idx) ident = 0;
            }
            for (uint32_t i = 0; i < op->u.dot.n_contract; i++, idx++) {
                [pb addObject:@(op->u.dot.rhs_contract[i])];
                if (op->u.dot.rhs_contract[i] != idx) ident = 0;
            }
            for (uint32_t i = 0; i < n_bf; i++, idx++) {
                [pb addObject:@(b_free[i])];
                if (b_free[i] != idx) ident = 0;
            }
            if (!ident) b = [g transposeTensor:b permutation:pb name:nil];
        }

        MPSGraphTensor *am = [g reshapeTensor:a withShape:@[@(B), @(M), @(K)] name:nil];
        MPSGraphTensor *bm = [g reshapeTensor:b withShape:@[@(B), @(K), @(N)] name:nil];
        if (bit16) {
            am = from_u16_bits(g, am, rdt);
            bm = from_u16_bits(g, bm, rdt);
        }

        if (rt->dtype == KA_DTYPE_F16) {
            /* FB-3: Native MPSGraph Float16 matmul overflows intermediate partial sums
             * and drops NaN; compute in Float32 (true hardware F32 accumulation) and
             * downcast via bit-exact IEEE-754 RNE cast_to_mps_dtype! */
            MPSGraphTensor *am32 = [g castTensor:am toType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *bm32 = [g castTensor:bm toType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *mm32 = [g matrixMultiplicationWithPrimaryTensor:am32 secondaryTensor:bm32 name:nil];
            MPSGraphTensor *mm32_r = [g reshapeTensor:mm32 withShape:rshape name:nil];
            res = cast_to_mps_dtype(g, mm32_r, MPSDataTypeFloat16);
        } else if (rt->dtype == KA_DTYPE_BF16) {
            /* Keep BF16 matmul native (Apple Silicon hardware already accumulates in F32). */
            MPSGraphTensor *mm = [g matrixMultiplicationWithPrimaryTensor:am secondaryTensor:bm name:nil];
            res = from_u16_bits(g, [g reshapeTensor:to_u16_bits(g, mm) withShape:rshape name:nil], rdt);
        } else {
            MPSGraphTensor *mm = [g matrixMultiplicationWithPrimaryTensor:am secondaryTensor:bm name:nil];
            res = [g reshapeTensor:mm withShape:rshape name:nil];
        }
        break;
    }

    case KHLO_OP_CONVOLUTION: {
        if (op->u.conv.n_spatial != 2u) {
            lower_fail(L, KA_E_OP, "ker_metal: only 2D convolution is supported");
            return 0;
        }
        const KhloType *lt = &L->mod->values[op->inputs[0]];
        const KhloType *kt = &L->mod->values[op->inputs[1]];
        if (khlo_type_is_empty(lt) || khlo_type_is_empty(kt)) {
            res = make_zero_tensor_mps(g, rt, rshape, rdt);
            break;
        }
        MPSGraphTensor *lhs = env[@(op->inputs[0])];
        MPSGraphTensor *rhs = env[@(op->inputs[1])];

        /* Permute LHS -> NCHW ([b, f, 0, 1]) */
        uint32_t lperm[4] = {
            op->u.conv.lhs_batch, op->u.conv.lhs_feat,
            op->u.conv.lhs_spatial[0], op->u.conv.lhs_spatial[1]
        };
        if (!(lperm[0] == 0 && lperm[1] == 1 && lperm[2] == 2 && lperm[3] == 3)) {
            lhs = [g transposeTensor:lhs permutation:@[@(lperm[0]), @(lperm[1]), @(lperm[2]), @(lperm[3])] name:nil];
        }
        int64_t ldims[4] = {
            lt->dims[lperm[0]], lt->dims[lperm[1]], lt->dims[lperm[2]], lt->dims[lperm[3]]
        };

        /* Permute RHS -> OIHW ([o, i, 0, 1]) */
        uint32_t rperm[4] = {
            op->u.conv.rhs_out_feat, op->u.conv.rhs_in_feat,
            op->u.conv.rhs_spatial[0], op->u.conv.rhs_spatial[1]
        };
        if (!(rperm[0] == 0 && rperm[1] == 1 && rperm[2] == 2 && rperm[3] == 3)) {
            rhs = [g transposeTensor:rhs permutation:@[@(rperm[0]), @(rperm[1]), @(rperm[2]), @(rperm[3])] name:nil];
        }

        /* Explicit LHS spatial dilation for Conv2dBackInput */
        if (op->u.conv.lhs_dilate[0] > 1) {
            lhs = dilate_axis_mps(L, g, lhs, ldims, 4u, 2u, op->u.conv.lhs_dilate[0]);
            if (!lhs) return 0;
        }
        if (op->u.conv.lhs_dilate[1] > 1) {
            lhs = dilate_axis_mps(L, g, lhs, ldims, 4u, 3u, op->u.conv.lhs_dilate[1]);
            if (!lhs) return 0;
        }

        /* Handle negative padding by cropping LHS spatially */
        int64_t ptop = op->u.conv.pad_lo[0], pbot = op->u.conv.pad_hi[0];
        int64_t pleft = op->u.conv.pad_lo[1], pright = op->u.conv.pad_hi[1];
        if (ptop < 0 || pbot < 0 || pleft < 0 || pright < 0) {
            if (ptop == INT64_MIN || pbot == INT64_MIN || pleft == INT64_MIN || pright == INT64_MIN ||
                (ptop < 0 && -ptop > ldims[2]) || (pbot < 0 && -pbot > ldims[2]) ||
                (pleft < 0 && -pleft > ldims[3]) || (pright < 0 && -pright > ldims[3])) {
                lower_fail(L, KA_E_SHAPE, "ker_metal: conv negative pad exceeds input");
                return 0;
            }
            int64_t h0 = (ptop < 0) ? -ptop : 0;
            int64_t h1 = ldims[2] + ((pbot < 0) ? pbot : 0);
            int64_t w0 = (pleft < 0) ? -pleft : 0;
            int64_t w1 = ldims[3] + ((pright < 0) ? pright : 0);
            if (h0 > h1 || w0 > w1) {
                lower_fail(L, KA_E_SHAPE, "ker_metal: conv negative pad crop inverted");
                return 0;
            }
            lhs = [g sliceTensor:lhs
                          starts:@[@0, @0, @(h0), @(w0)]
                            ends:@[@(ldims[0]), @(ldims[1]), @(h1), @(w1)]
                         strides:@[@1, @1, @1, @1]
                            name:nil];
            if (ptop < 0) ptop = 0;
            if (pbot < 0) pbot = 0;
            if (pleft < 0) pleft = 0;
            if (pright < 0) pright = 0;
        }

        MPSGraphConvolution2DOpDescriptor *cdesc = [MPSGraphConvolution2DOpDescriptor
            descriptorWithStrideInX:(NSUInteger)op->u.conv.stride[1]
                          strideInY:(NSUInteger)op->u.conv.stride[0]
                    dilationRateInX:(NSUInteger)op->u.conv.rhs_dilate[1]
                    dilationRateInY:(NSUInteger)op->u.conv.rhs_dilate[0]
                             groups:(NSUInteger)op->u.conv.feature_group_count
                        paddingLeft:(NSUInteger)pleft
                       paddingRight:(NSUInteger)pright
                         paddingTop:(NSUInteger)ptop
                      paddingBottom:(NSUInteger)pbot
                       paddingStyle:MPSGraphPaddingStyleExplicit
                         dataLayout:MPSGraphTensorNamedDataLayoutNCHW
                      weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
        (void)kt;
        MPSGraphTensor *conv_nchw = [g convolution2DWithSourceTensor:lhs weightsTensor:rhs descriptor:cdesc name:nil];

        /* Permute NCHW ([b, f, 0, 1]) -> output's dim_numbers */
        uint32_t out_nchw_to_target[4];
        out_nchw_to_target[op->u.conv.out_batch]      = 0u;
        out_nchw_to_target[op->u.conv.out_feat]       = 1u;
        out_nchw_to_target[op->u.conv.out_spatial[0]] = 2u;
        out_nchw_to_target[op->u.conv.out_spatial[1]] = 3u;
        if (!(out_nchw_to_target[0] == 0 && out_nchw_to_target[1] == 1 &&
              out_nchw_to_target[2] == 2 && out_nchw_to_target[3] == 3)) {
            res = [g transposeTensor:conv_nchw
                         permutation:@[@(out_nchw_to_target[0]), @(out_nchw_to_target[1]),
                                       @(out_nchw_to_target[2]), @(out_nchw_to_target[3])]
                                name:nil];
        } else {
            res = conv_nchw;
        }
        break;
    }

    case KHLO_OP_GATHER: {
        const KhloType *xt = &L->mod->values[op->inputs[0]];
        const KhloType *it = &L->mod->values[op->inputs[1]];
        MPSGraphTensor *x = env[@(op->inputs[0])];
        MPSGraphTensor *idx = env[@(op->inputs[1])];
        if (op->u.gather.n_start_index_map != 1u || op->u.gather.n_collapsed != 1u ||
            op->u.gather.start_index_map[0] != op->u.gather.collapsed_slice_dims[0]) {
            lower_fail(L, KA_E_OP, "ker_metal: only single-axis Ker gather is supported");
            return 0;
        }
        uint32_t axis = op->u.gather.start_index_map[0];
        int64_t dim_len = xt->dims[axis];
        uint64_t n_idx = 0;
        (void)khlo_type_numel(it, &n_idx);
        if (dim_len == 0 || n_idx == 0u) {
            res = make_zero_tensor_mps(g, rt, rshape, rdt);
            break;
        }
        /* Clamp index in original full-width integer dtype (Int64/Int32) BEFORE casting to Int32
         * so OOB indices never read OOB memory while the emitted guard still checks raw 64-bit idx! */
        MPSShape *ishape = mps_shape_from_khlo(it);
        MPSGraphTensor *clamped = nil;
        if (it->dtype == KA_DTYPE_I64) {
            MPSGraphTensor *lo = make_const_scalar_i64(g, 0, ishape);
            MPSGraphTensor *hi = make_const_scalar_i64(g, dim_len - 1, ishape);
            clamped = [g clampWithTensor:idx minValueTensor:lo maxValueTensor:hi name:nil];
            clamped = [g castTensor:clamped toType:MPSDataTypeInt32 name:nil];
        } else {
            MPSGraphTensor *lo = make_const_scalar_i32(g, 0, ishape);
            MPSGraphTensor *hi = make_const_scalar_i32(g, (int32_t)(dim_len - 1), ishape);
            clamped = [g clampWithTensor:idx minValueTensor:lo maxValueTensor:hi name:nil];
        }
        int bit16 = is_f16_or_bf16(rt->dtype);
        MPSGraphTensor *xw = bit16 ? to_u16_bits(g, x) : x;
        MPSGraphTensor *flat_idx = [g reshapeTensor:clamped withShape:@[@(n_idx)] name:nil];
        MPSGraphTensor *g1 = [g gatherWithUpdatesTensor:xw indicesTensor:flat_idx
                                                   axis:axis batchDimensions:0 name:nil];
        /* Reshape [d0..d_{axis-1}, n_idx, d_{axis+1}..] -> [d0..d_{axis-1}, i0..i_{q-1}, d_{axis+1}..] */
        res = [g reshapeTensor:g1 withShape:rshape name:nil];
        if (bit16) res = from_u16_bits(g, res, rdt);
        break;
    }

    case KHLO_OP_SCATTER: {
        const KhloType *xt = &L->mod->values[op->inputs[0]];
        const KhloType *it = &L->mod->values[op->inputs[1]];
        const KhloType *ut = &L->mod->values[op->inputs[2]];
        MPSGraphTensor *base = env[@(op->inputs[0])];
        MPSGraphTensor *idx  = env[@(op->inputs[1])];
        MPSGraphTensor *upd  = env[@(op->inputs[2])];
        if (op->u.scatter.n_scatter_dims != 1u || op->u.scatter.n_inserted_window_dims != 1u ||
            op->u.scatter.scatter_dims_to_operand_dims[0] != op->u.scatter.inserted_window_dims[0]) {
            lower_fail(L, KA_E_OP, "ker_metal: only single-axis Ker scatter is supported");
            return 0;
        }
        uint32_t axis = op->u.scatter.scatter_dims_to_operand_dims[0];
        if (axis >= xt->rank || op->u.scatter.n_update_window_dims + 1u != xt->rank) {
            lower_fail(L, KA_E_SHAPE, "ker_metal: scatter axis/window mismatch");
            return 0;
        }
        int64_t dim_len = xt->dims[axis];
        if (dim_len < 0 || dim_len > INT32_MAX) {
            lower_fail(L, KA_E_SHAPE, "ker_metal: scatter axis length out of range");
            return 0;
        }
        uint64_t K = 0;
        (void)khlo_type_numel(it, &K);
        if (K == 0u || dim_len == 0) {
            res = base;
            break;
        }

        MPSGraphScatterMode smode = MPSGraphScatterModeAdd;
        switch (op->u.scatter.combiner_kind) {
        case KHLO_OP_ADD:      smode = MPSGraphScatterModeAdd; break;
        case KHLO_OP_MULTIPLY: smode = MPSGraphScatterModeMul; break;
        case KHLO_OP_MAXIMUM:  smode = MPSGraphScatterModeMax; break;
        case KHLO_OP_MINIMUM:  smode = MPSGraphScatterModeMin; break;
        default:
            lower_fail(L, KA_E_OP, "ker_metal: unsupported scatter combiner");
            return 0;
        }

        /* O(1)-graph native MPSGraph scatterAlongAxis lowering:
         * 1. Permute & reshape updates -> [d0..d_{axis-1}, K, d_{axis+1}..d_{r-1}]
         * 2. Compute full-width 64-bit OOB mask in idx's original dtype
         * 3. Clamp OOB indices to 0 before Int32 cast & replace OOB updates with identity
         * 4. Upcast F16/BF16 to F32 for accurate scatter accumulation, then cast back! */
        int is_uwd[KER_ACCEL_MAX_RANK] = {0};
        for (uint32_t i = 0; i < op->u.scatter.n_update_window_dims; i++) {
            is_uwd[op->u.scatter.update_window_dims[i]] = 1;
        }
        MPSGraphTensor *upd_perm = upd;
        if (ut->rank > 1u) {
            NSMutableArray<NSNumber *> *perm = [NSMutableArray arrayWithCapacity:ut->rank];
            int ident = 1; uint32_t pos = 0;
            /* Window dims before `axis` */
            for (uint32_t wi = 0; wi < axis; wi++, pos++) {
                uint32_t wd = op->u.scatter.update_window_dims[wi];
                [perm addObject:@(wd)];
                if (wd != pos) ident = 0;
            }
            /* Batch (index) dims at `axis` */
            for (uint32_t d = 0; d < ut->rank; d++) {
                if (!is_uwd[d]) {
                    [perm addObject:@(d)];
                    if (d != pos) ident = 0;
                    pos++;
                }
            }
            /* Window dims after `axis` */
            for (uint32_t wi = axis; wi < op->u.scatter.n_update_window_dims; wi++, pos++) {
                uint32_t wd = op->u.scatter.update_window_dims[wi];
                [perm addObject:@(wd)];
                if (wd != pos) ident = 0;
            }
            if (!ident) upd_perm = [g transposeTensor:upd permutation:perm name:nil];
        }

        NSMutableArray<NSNumber *> *upd_sh = [NSMutableArray arrayWithCapacity:xt->rank];
        NSMutableArray<NSNumber *> *k_only_sh = [NSMutableArray arrayWithCapacity:xt->rank];
        NSMutableArray<NSNumber *> *ones_r = [NSMutableArray arrayWithCapacity:xt->rank];
        for (uint32_t d = 0; d < xt->rank; d++) {
            [upd_sh addObject:(d == axis) ? @(K) : @(xt->dims[d])];
            [k_only_sh addObject:(d == axis) ? @(K) : @1];
            [ones_r addObject:@1];
        }
        MPSGraphTensor *upd_aligned = [g reshapeTensor:upd_perm withShape:upd_sh name:nil];

        /* Full-width 64-bit / 32-bit OOB guard before Int32 cast */
        MPSGraphTensor *idx_flat = [g reshapeTensor:idx withShape:@[@(K)] name:nil];
        MPSGraphTensor *zero_i = (it->dtype == KA_DTYPE_I64)
            ? make_const_scalar_i64(g, 0, @[@1])
            : make_const_scalar_i32(g, 0, @[@1]);
        MPSGraphTensor *dim_i = (it->dtype == KA_DTYPE_I64)
            ? make_const_scalar_i64(g, dim_len, @[@1])
            : make_const_scalar_i32(g, (int32_t)dim_len, @[@1]);
        MPSGraphTensor *ge0 = [g greaterThanOrEqualToWithPrimaryTensor:idx_flat secondaryTensor:zero_i name:nil];
        MPSGraphTensor *ltD = [g lessThanWithPrimaryTensor:idx_flat secondaryTensor:dim_i name:nil];
        MPSGraphTensor *in_b = [g logicalANDWithPrimaryTensor:ge0 secondaryTensor:ltD name:nil];
        MPSGraphTensor *safe_idx = [g selectWithPredicateTensor:in_b
                                            truePredicateTensor:idx_flat
                                           falsePredicateTensor:zero_i
                                                           name:nil];
        if (it->dtype == KA_DTYPE_I64) {
            safe_idx = [g castTensor:safe_idx toType:MPSDataTypeInt32 name:nil];
        }
        MPSGraphTensor *idx_b = [g broadcastTensor:[g reshapeTensor:safe_idx withShape:k_only_sh name:nil]
                                           toShape:upd_sh name:nil];
        MPSGraphTensor *inb_b = [g broadcastTensor:[g reshapeTensor:in_b withShape:k_only_sh name:nil]
                                           toShape:upd_sh name:nil];

        /* Upcast F16/BF16 scatter to F32 for hardware-accurate accumulation */
        int up16 = is_f16_or_bf16(rt->dtype);
        MPSDataType work_dt = up16 ? MPSDataTypeFloat32 : rdt;
        MPSGraphTensor *base_w = up16 ? [g castTensor:base toType:MPSDataTypeFloat32 name:nil] : base;
        MPSGraphTensor *upd_w  = up16 ? [g castTensor:upd_aligned toType:MPSDataTypeFloat32 name:nil] : upd_aligned;

        /* Mask out-of-bounds updates to the combiner's identity element */
        MPSGraphTensor *id_val = nil;
        if (smode == MPSGraphScatterModeAdd) {
            id_val = [g constantWithScalar:0.0 shape:ones_r dataType:work_dt];
        } else if (smode == MPSGraphScatterModeMul) {
            id_val = [g constantWithScalar:1.0 shape:ones_r dataType:work_dt];
        } else if (smode == MPSGraphScatterModeMax) {
            if (work_dt == MPSDataTypeFloat32) {
                float v = -INFINITY;
                id_val = [g constantWithData:[NSData dataWithBytes:&v length:4] shape:ones_r dataType:work_dt];
            } else if (work_dt == MPSDataTypeInt64) {
                int64_t v = INT64_MIN;
                id_val = [g constantWithData:[NSData dataWithBytes:&v length:8] shape:ones_r dataType:work_dt];
            } else {
                int32_t v = INT32_MIN;
                id_val = [g constantWithData:[NSData dataWithBytes:&v length:4] shape:ones_r dataType:work_dt];
            }
        } else {
            if (work_dt == MPSDataTypeFloat32) {
                float v = INFINITY;
                id_val = [g constantWithData:[NSData dataWithBytes:&v length:4] shape:ones_r dataType:work_dt];
            } else if (work_dt == MPSDataTypeInt64) {
                int64_t v = INT64_MAX;
                id_val = [g constantWithData:[NSData dataWithBytes:&v length:8] shape:ones_r dataType:work_dt];
            } else {
                int32_t v = INT32_MAX;
                id_val = [g constantWithData:[NSData dataWithBytes:&v length:4] shape:ones_r dataType:work_dt];
            }
        }
        MPSGraphTensor *safe_upd = [g selectWithPredicateTensor:inb_b
                                            truePredicateTensor:upd_w
                                           falsePredicateTensor:[g broadcastTensor:id_val toShape:upd_sh name:nil]
                                                           name:nil];

        MPSGraphTensor *sc = [g scatterAlongAxis:(NSInteger)axis
                                  withDataTensor:base_w
                                   updatesTensor:safe_upd
                                   indicesTensor:idx_b
                                            mode:smode
                                            name:nil];
        res = (up16 && sc) ? cast_to_mps_dtype(g, sc, rdt) : sc;
        break;
    }

    case KHLO_OP_DYNAMIC_SLICE: {
        const KhloType *at = &L->mod->values[op->inputs[0]];
        MPSGraphTensor *a = env[@(op->inputs[0])];
        if (at->rank == 0u) { res = a; break; }
        int bit16 = is_f16_or_bf16(rt->dtype);
        if (bit16) a = to_u16_bits(g, a);
        NSMutableArray<MPSGraphTensor *> *clamped_starts = [NSMutableArray arrayWithCapacity:at->rank];
        int32_t sz_vals[KER_ACCEL_MAX_RANK];
        for (uint32_t d = 0; d < at->rank; d++) {
            const KhloType *st = &L->mod->values[op->inputs[1u + d]];
            MPSGraphTensor *s = env[@(op->inputs[1u + d])];
            int64_t sl = op->u.dyn_slice.slice_sizes[d];
            if (sl < 0 || sl > at->dims[d] || sl > INT32_MAX) {
                lower_fail(L, KA_E_SHAPE, "ker_metal: dynamic_slice size out of bounds");
                return 0;
            }
            int64_t max_s = at->dims[d] - sl;
            MPSGraphTensor *cs = nil;
            if (st->dtype == KA_DTYPE_I64) {
                cs = [g clampWithTensor:s
                         minValueTensor:make_const_scalar_i64(g, 0, @[@1])
                         maxValueTensor:make_const_scalar_i64(g, max_s, @[@1])
                                   name:nil];
                cs = [g castTensor:cs toType:MPSDataTypeInt32 name:nil];
            } else {
                cs = [g clampWithTensor:s
                         minValueTensor:make_const_scalar_i32(g, 0, @[@1])
                         maxValueTensor:make_const_scalar_i32(g, (int32_t)max_s, @[@1])
                                   name:nil];
            }
            [clamped_starts addObject:[g reshapeTensor:cs withShape:@[@1] name:nil]];
            sz_vals[d] = (int32_t)sl;
        }
        MPSGraphTensor *starts_1d = [g concatTensors:clamped_starts dimension:0 name:nil];
        NSData *sz_data = [NSData dataWithBytes:sz_vals length:at->rank * sizeof(int32_t)];
        MPSGraphTensor *sizes_1d = [g constantWithData:sz_data shape:@[@(at->rank)] dataType:MPSDataTypeInt32];
        if (@available(macOS 15.2, *)) {
            res = [g sliceTensor:a startTensor:starts_1d sizeTensor:sizes_1d squeezeMask:0 name:nil];
            if (bit16 && res) res = from_u16_bits(g, res, rdt);
        } else {
            lower_fail(L, KA_E_OP, "ker_metal: dynamic_slice requires macOS 15.2+");
            return 0;
        }
        break;
    }

    case KHLO_OP_DYNAMIC_UPDATE_SLICE: {
        const KhloType *at = &L->mod->values[op->inputs[0]];
        const KhloType *ut = &L->mod->values[op->inputs[1]];
        MPSGraphTensor *a = env[@(op->inputs[0])];
        MPSGraphTensor *u = env[@(op->inputs[1])];
        if (at->rank == 0u) { res = u; break; }
        if (khlo_type_is_empty(ut)) { res = a; break; }
        int bit16 = is_f16_or_bf16(rt->dtype);
        if (bit16) {
            a = to_u16_bits(g, a);
            u = to_u16_bits(g, u);
        }
        NSMutableArray<MPSGraphTensor *> *clamped_starts = [NSMutableArray arrayWithCapacity:at->rank];
        int32_t sz_vals[KER_ACCEL_MAX_RANK];
        int32_t ones_vals[KER_ACCEL_MAX_RANK];
        for (uint32_t d = 0; d < at->rank; d++) {
            const KhloType *st = &L->mod->values[op->inputs[2u + d]];
            MPSGraphTensor *s = env[@(op->inputs[2u + d])];
            if (ut->dims[d] < 0 || ut->dims[d] > at->dims[d] || ut->dims[d] > INT32_MAX) {
                lower_fail(L, KA_E_SHAPE, "ker_metal: dynamic_update_slice size out of bounds");
                return 0;
            }
            int64_t max_s = at->dims[d] - ut->dims[d];
            MPSGraphTensor *cs = nil;
            if (st->dtype == KA_DTYPE_I64) {
                cs = [g clampWithTensor:s
                         minValueTensor:make_const_scalar_i64(g, 0, @[@1])
                         maxValueTensor:make_const_scalar_i64(g, max_s, @[@1])
                                   name:nil];
                cs = [g castTensor:cs toType:MPSDataTypeInt32 name:nil];
            } else {
                cs = [g clampWithTensor:s
                         minValueTensor:make_const_scalar_i32(g, 0, @[@1])
                         maxValueTensor:make_const_scalar_i32(g, (int32_t)max_s, @[@1])
                                   name:nil];
            }
            [clamped_starts addObject:[g reshapeTensor:cs withShape:@[@1] name:nil]];
            sz_vals[d] = (int32_t)ut->dims[d];
            ones_vals[d] = 1;
        }
        MPSGraphTensor *starts_1d = [g concatTensors:clamped_starts dimension:0 name:nil];
        NSData *sz_data = [NSData dataWithBytes:sz_vals length:at->rank * sizeof(int32_t)];
        NSData *st_data = [NSData dataWithBytes:ones_vals length:at->rank * sizeof(int32_t)];
        MPSGraphTensor *sizes_1d = [g constantWithData:sz_data shape:@[@(at->rank)] dataType:MPSDataTypeInt32];
        MPSGraphTensor *ends_1d = [g additionWithPrimaryTensor:starts_1d secondaryTensor:sizes_1d name:nil];
        MPSGraphTensor *strides_1d = [g constantWithData:st_data shape:@[@(at->rank)] dataType:MPSDataTypeInt32];
        if (@available(macOS 15.0, *)) {
            res = [g sliceUpdateDataTensor:a updateTensor:u
                              startsTensor:starts_1d endsTensor:ends_1d stridesTensor:strides_1d name:nil];
            if (bit16 && res) res = from_u16_bits(g, res, rdt);
        } else {
            lower_fail(L, KA_E_OP, "ker_metal: dynamic_update_slice requires macOS 15.0+");
            return 0;
        }
        break;
    }

    case KHLO_OP_WHILE:
        break;
    }

    if (L->err_code != KA_OK || !res) {
        if (L->err_code == KA_OK) lower_fail(L, KA_E_COMPILE, "ker_metal: op lowering produced nil tensor");
        return 0;
    }
    env[@(rvid)] = res;
    return 1;
}

static int lower_block(KmLower *L, const KhloBlock *blk,
                       NSMutableDictionary<NSNumber *, MPSGraphTensor *> *env) {
    for (uint32_t i = 0; i < blk->n_ops; i++) {
        if (!lower_op(L, blk, &blk->ops[i], env)) return 0;
    }
    return 1;
}

/* =========================================================================
 * KerAccelV1 Plugin Entrypoints
 * ========================================================================= */

static int32_t km_device_open(const KaOpenOpts *opts, KaDevice **out_dev,
                              char *err_buf, size_t err_cap) {
    (void)opts;
    if (!out_dev) return KA_E_PROTOCOL;
    @autoreleasepool {
        id<MTLDevice> mtl_dev = MTLCreateSystemDefaultDevice();
        if (!mtl_dev) {
            km_set_err(err_buf, err_cap, "ker_metal: no Metal GPU device available");
            return KA_E_UNAVAILABLE;
        }
        id<MTLCommandQueue> queue = [mtl_dev newCommandQueue];
        id<MTLEvent> event = [mtl_dev newEvent];
        if (!queue || !event) {
            km_set_err(err_buf, err_cap, "ker_metal: failed to create MTLCommandQueue or MTLEvent");
            return KA_E_UNAVAILABLE;
        }
        KmDevice *d = (KmDevice *)calloc(1u, sizeof *d);
        if (!d) return KA_E_OOM;
        pthread_mutex_init(&d->mu, NULL);
        d->mtl_dev_retained   = (void *)CFBridgingRetain(mtl_dev);
        d->mtl_queue_retained = (void *)CFBridgingRetain(queue);
        d->mtl_event_retained = (void *)CFBridgingRetain(event);
        *out_dev = (KaDevice *)d;
        return KA_OK;
    }
}

static int32_t km_device_sync(KaDevice *dev, uint64_t timeout_ns) {
    KmDevice *d = (KmDevice *)dev;
    if (!d) return KA_E_PROTOCOL;
    pthread_mutex_lock(&d->mu);
    KmFence *lf = d->last_fence;
    if (lf) km_fence_retain(lf);
    pthread_mutex_unlock(&d->mu);
    if (!lf) return KA_OK;
    int32_t st = km_fence_wait_core(lf, timeout_ns);
    km_fence_release_core(lf);
    return st;
}

static int32_t km_device_abort(KaDevice *dev, uint64_t timeout_ns) {
    KmDevice *d = (KmDevice *)dev;
    if (!d) return KA_OK;
    /* Wait for in-flight command buffers to drain before releasing Metal buffers */
    int32_t wst = km_device_sync(dev, timeout_ns);
    @autoreleasepool {
        pthread_mutex_lock(&d->mu);
        while (d->live_bufs) {
            KmBuf *b = d->live_bufs;
            d->live_bufs = b->next;
            b->prev = b->next = NULL;
            b->in_live_list = 0;
            if (d->stats.live_buffers > 0u) d->stats.live_buffers--;
            if (d->stats.live_bytes >= b->alloc_bytes) d->stats.live_bytes -= b->alloc_bytes;
            /* Spares externally pinned DLPack views (their refcnt stays >= 1 until deleter runs!) */
            km_buf_release_core(b);
        }
        while (d->live_progs) {
            KmProg *p = d->live_progs;
            d->live_progs = p->next;
            if (d->stats.live_programs > 0u) d->stats.live_programs--;
            if (p->outputs_retained)      { id t = CFBridgingRelease(p->outputs_retained); (void)t; }
            if (p->placeholders_retained) { id t = CFBridgingRelease(p->placeholders_retained); (void)t; }
            if (p->graph_retained)        { id t = CFBridgingRelease(p->graph_retained); (void)t; }
            khlo_module_free(p->mod);
            free(p);
        }
        while (d->live_fences) {
            KmFence *f = d->live_fences;
            d->live_fences = f->next;
            f->prev = f->next = NULL;
            f->in_live_list = 0;
            if (d->stats.live_fences > 0u) d->stats.live_fences--;
            km_fence_release_core(f);
        }
        for (uint32_t bi = 0; bi < KM_POOL_MAX_BUCKETS; bi++) {
            while (d->pool[bi]) {
                KmPoolEntry *e = d->pool[bi];
                d->pool[bi] = e->next;
                if (d->stats.live_bytes >= e->alloc_bytes) d->stats.live_bytes -= e->alloc_bytes;
                if (e->mtl_buf_retained) { id t = CFBridgingRelease(e->mtl_buf_retained); (void)t; }
                free(e);
            }
        }
        if (d->last_fence) {
            km_fence_release_core(d->last_fence);
            d->last_fence = NULL;
        }
        pthread_mutex_unlock(&d->mu);
    }
    return wst;
}

static void km_device_close(KaDevice *dev) {
    KmDevice *d = (KmDevice *)dev;
    if (!d) return;
    (void)km_device_abort(dev, UINT64_MAX);
    @autoreleasepool {
        if (d->mtl_event_retained) { id t = CFBridgingRelease(d->mtl_event_retained); (void)t; }
        if (d->mtl_queue_retained) { id t = CFBridgingRelease(d->mtl_queue_retained); (void)t; }
        if (d->mtl_dev_retained)   { id t = CFBridgingRelease(d->mtl_dev_retained); (void)t; }
    }
    pthread_mutex_destroy(&d->mu);
    free(d);
}

static int32_t km_device_stats(KaDevice *dev, KaStats *out_stats) {
    KmDevice *d = (KmDevice *)dev;
    if (!d || !out_stats) return KA_E_PROTOCOL;
    pthread_mutex_lock(&d->mu);
    *out_stats = d->stats;
    pthread_mutex_unlock(&d->mu);
    return KA_OK;
}

/* Caller holds d->mu! */
static void *km_pool_pop_or_alloc(KmDevice *d, uint64_t nbytes,
                                  uint32_t *out_bucket, uint64_t *out_alloc_bytes,
                                  uint64_t *out_wait_event) {
    uint64_t cap = 0;
    uint32_t b = bucket_for_size(nbytes, &cap);
    *out_bucket = b;
    *out_alloc_bytes = cap;
    *out_wait_event = 0u;
    if (d->pool[b]) {
        KmPoolEntry *e = d->pool[b];
        d->pool[b] = e->next;
        void *ret = e->mtl_buf_retained;
        *out_alloc_bytes = e->alloc_bytes;
        *out_wait_event = e->ready_event_val;
        free(e);
        d->stats.pool_reuses++;
        return ret;
    }
    id<MTLDevice> mtl_dev = (__bridge id<MTLDevice>)d->mtl_dev_retained;
    id<MTLBuffer> mb = [mtl_dev newBufferWithLength:(NSUInteger)cap options:MTLResourceStorageModeShared];
    if (!mb) return NULL;
    d->stats.live_bytes += cap;
    return (void *)CFBridgingRetain(mb);
}

static void km_unlink_buf(KmDevice *d, KmBuf *b) {
    if (!b->in_live_list) return;
    if (b->prev) b->prev->next = b->next;
    else d->live_bufs = b->next;
    if (b->next) b->next->prev = b->prev;
    b->prev = b->next = NULL;
    b->in_live_list = 0;
    if (d->stats.live_buffers > 0u) d->stats.live_buffers--;
}

static int32_t km_buf_upload(KaDevice *dev, const KaTensorDesc *desc,
                             const void *src, uint64_t nbytes, KaBuffer **out_buf) {
    KmDevice *d = (KmDevice *)dev;
    if (!d || !desc || !out_buf) return KA_E_PROTOCOL;
    MPSDataType mps_dt;
    if (!ka_to_mps_dtype(desc->dtype, &mps_dt)) return KA_E_DTYPE;
    KhloType kt;
    memset(&kt, 0, sizeof kt);
    kt.dtype = desc->dtype; kt.rank = desc->rank;
    for (uint32_t i = 0; i < desc->rank && i < KER_ACCEL_MAX_RANK; i++) kt.dims[i] = desc->dims[i];
    uint64_t expected = 0;
    if (!khlo_type_nbytes(&kt, &expected) || expected != nbytes) return KA_E_SHAPE;

    @autoreleasepool {
        KmBuf *b = (KmBuf *)calloc(1u, sizeof *b);
        if (!b) return KA_E_OOM;

        pthread_mutex_lock(&d->mu);
        uint32_t bidx = 0;
        uint64_t alloc_b = 0;
        uint64_t wait_ev = 0;
        void *mb_ret = km_pool_pop_or_alloc(d, nbytes, &bidx, &alloc_b, &wait_ev);
        if (!mb_ret) { pthread_mutex_unlock(&d->mu); free(b); return KA_E_OOM; }
        /* If popped from pool with pending GPU event, wait for queue idle before CPU memcpy! */
        KmFence *lf = (wait_ev > 0u && d->last_fence) ? d->last_fence : NULL;
        if (lf) km_fence_retain(lf);
        pthread_mutex_unlock(&d->mu);

        if (lf) {
            (void)km_fence_wait_core(lf, UINT64_MAX);
            km_fence_release_core(lf);
        }

        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)mb_ret;
        if (nbytes > 0u && src) memcpy([mb contents], src, (size_t)nbytes);

        atomic_init(&b->refcnt, 1);
        atomic_init(&b->external_pins, 0);
        b->mtl_buf_retained = mb_ret;
        b->desc = *desc;
        b->desc.struct_size = (uint32_t)sizeof(KaTensorDesc);
        b->logical_bytes = nbytes;
        b->alloc_bytes = alloc_b;
        b->bucket_idx = bidx;

        pthread_mutex_lock(&d->mu);
        b->in_live_list = 1;
        b->next = d->live_bufs;
        if (d->live_bufs) d->live_bufs->prev = b;
        d->live_bufs = b;
        d->stats.live_buffers++;
        pthread_mutex_unlock(&d->mu);

        *out_buf = (KaBuffer *)b;
        return KA_OK;
    }
}

static int32_t km_buf_describe(KaBuffer *buf, KaTensorDesc *out_desc) {
    KmBuf *b = (KmBuf *)buf;
    if (!b || !out_desc) return KA_E_PROTOCOL;
    *out_desc = b->desc;
    return KA_OK;
}

static int32_t km_buf_download(KaDevice *dev, KaBuffer *buf, void *dst, uint64_t nbytes) {
    (void)dev;
    KmBuf *b = (KmBuf *)buf;
    if (!b) return KA_E_PROTOCOL;
    if (nbytes != b->logical_bytes) return KA_E_SHAPE;
    if (b->producer_fence) {
        int32_t wst = km_fence_wait_core(b->producer_fence, UINT64_MAX);
        if (wst != KA_OK) return wst;
    }
    if (nbytes > 0u) {
        if (!dst) return KA_E_PROTOCOL;
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b->mtl_buf_retained;
        memcpy(dst, [mb contents], (size_t)nbytes);
    }
    return KA_OK;
}

static void km_buf_release(KaDevice *dev, KaBuffer *buf) {
    KmDevice *d = (KmDevice *)dev;
    KmBuf *b = (KmBuf *)buf;
    if (!d || !b) return;
    pthread_mutex_lock(&d->mu);
    if (b->in_live_list) {
        km_unlink_buf(d, b);
        if (d->stats.live_bytes >= b->alloc_bytes) d->stats.live_bytes -= b->alloc_bytes;
    }
    pthread_mutex_unlock(&d->mu);
    km_buf_release_core(b);
}

static int32_t km_prog_compile(KaDevice *dev, const char *mlir_utf8, uint64_t mlir_len,
                               const KaCompileOpts *opts, KaProgram **out_prog,
                               char *err_buf, size_t err_cap) {
    KmDevice *d = (KmDevice *)dev;
    if (!d || !mlir_utf8 || !out_prog) return KA_E_PROTOCOL;
    KhloModule *mod = NULL;
    if (khlo_parse_module(mlir_utf8, (size_t)mlir_len, &mod, err_buf, err_cap) != 0) {
        return KA_E_COMPILE;
    }
    if (mod->has_f64) {
        khlo_module_free(mod);
        km_set_err(err_buf, err_cap, "E_DEVICE_DTYPE_UNSUPPORTED: Metal/MPSGraph does not support F64");
        return KA_E_DTYPE;
    }
    if (opts && (mod->entry.n_args != opts->n_inputs || mod->entry.n_rets != opts->n_outputs)) {
        khlo_module_free(mod);
        km_set_err(err_buf, err_cap, "ker_metal: kernel input/output arity mismatch");
        return KA_E_COMPILE;
    }

    @autoreleasepool {
        MPSGraph *graph = [[MPSGraph alloc] init];
        NSMutableDictionary<NSNumber *, MPSGraphTensor *> *env = [NSMutableDictionary dictionary];
        NSMutableArray<MPSGraphTensor *> *placeholders = [NSMutableArray arrayWithCapacity:mod->entry.n_args];
        for (uint32_t i = 0; i < mod->entry.n_args; i++) {
            uint32_t aid = mod->entry.arg_ids[i];
            const KhloType *at = &mod->values[aid];
            MPSDataType dt;
            if (!ka_to_mps_dtype(at->dtype, &dt)) {
                khlo_module_free(mod);
                km_set_err(err_buf, err_cap, "E_DEVICE_DTYPE_UNSUPPORTED: Metal/MPSGraph unsupported input dtype");
                return KA_E_DTYPE;
            }
            if (khlo_type_is_empty(at)) {
                [placeholders addObject:(id)[NSNull null]];
                env[@(aid)] = (id)[NSNull null];
            } else {
                MPSGraphTensor *ph = [graph placeholderWithShape:mps_shape_from_khlo(at)
                                                        dataType:dt
                                                            name:[NSString stringWithFormat:@"arg%u", i]];
                [placeholders addObject:ph];
                env[@(aid)] = ph;
            }
        }

        KmLower L = { mod, graph, err_buf, err_cap, KA_OK };
        if (!lower_block(&L, &mod->entry, env)) {
            int32_t ec = (L.err_code != KA_OK) ? L.err_code : KA_E_COMPILE;
            khlo_module_free(mod);
            return ec;
        }

        NSMutableArray<MPSGraphTensor *> *outputs = [NSMutableArray arrayWithCapacity:mod->entry.n_rets];
        for (uint32_t i = 0; i < mod->entry.n_rets; i++) {
            uint32_t rid = mod->entry.ret_ids[i];
            if (khlo_type_is_empty(&mod->values[rid])) {
                [outputs addObject:(id)[NSNull null]];
                continue;
            }
            MPSGraphTensor *ot = env[@(rid)];
            if (!ot || (id)ot == [NSNull null]) {
                khlo_module_free(mod);
                km_set_err(err_buf, err_cap, "ker_metal: missing output tensor");
                return KA_E_COMPILE;
            }
            [outputs addObject:ot];
        }

        KmProg *p = (KmProg *)calloc(1u, sizeof *p);
        if (!p) { khlo_module_free(mod); return KA_E_OOM; }
        p->mod                   = mod;
        p->graph_retained        = (void *)CFBridgingRetain(graph);
        p->placeholders_retained = (void *)CFBridgingRetain(placeholders);
        p->outputs_retained      = (void *)CFBridgingRetain(outputs);
        p->n_inputs              = mod->entry.n_args;
        p->n_outputs             = mod->entry.n_rets;

        pthread_mutex_lock(&d->mu);
        p->next = d->live_progs;
        if (d->live_progs) d->live_progs->prev = p;
        d->live_progs = p;
        d->stats.live_programs++;
        pthread_mutex_unlock(&d->mu);

        *out_prog = (KaProgram *)p;
        return KA_OK;
    }
}

static void km_prog_release(KaDevice *dev, KaProgram *prog) {
    KmDevice *d = (KmDevice *)dev;
    KmProg *p = (KmProg *)prog;
    if (!d || !p) return;
    pthread_mutex_lock(&d->mu);
    if (p->prev) p->prev->next = p->next;
    else d->live_progs = p->next;
    if (p->next) p->next->prev = p->prev;
    if (d->stats.live_programs > 0u) d->stats.live_programs--;
    pthread_mutex_unlock(&d->mu);
    @autoreleasepool {
        if (p->outputs_retained)      { id t = CFBridgingRelease(p->outputs_retained); (void)t; }
        if (p->placeholders_retained) { id t = CFBridgingRelease(p->placeholders_retained); (void)t; }
        if (p->graph_retained)        { id t = CFBridgingRelease(p->graph_retained); (void)t; }
    }
    khlo_module_free(p->mod);
    free(p);
}

static int32_t km_execute(KaDevice *dev, KaProgram *prog,
                          KaBuffer *const *inputs, const uint8_t *donate_flags, uint32_t n_inputs,
                          KaBuffer **outputs, uint32_t n_outputs,
                          KaFence **out_fence, char *err_buf, size_t err_cap) {
    KmDevice *d = (KmDevice *)dev;
    KmProg *p = (KmProg *)prog;
    if (!d || !p || !out_fence || n_inputs != p->n_inputs || n_outputs != p->n_outputs) {
        km_set_err(err_buf, err_cap, "ker_metal: invalid execute args");
        return KA_E_PROTOCOL;
    }

    @autoreleasepool {
        MPSGraph *graph = (__bridge MPSGraph *)p->graph_retained;
        NSArray<MPSGraphTensor *> *placeholders = (__bridge NSArray<MPSGraphTensor *> *)p->placeholders_retained;
        NSArray<MPSGraphTensor *> *out_tensors  = (__bridge NSArray<MPSGraphTensor *> *)p->outputs_retained;
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)d->mtl_queue_retained;
        id<MTLEvent> event        = (__bridge id<MTLEvent>)d->mtl_event_retained;

        /* Validate input descriptors before mutating device state */
        for (uint32_t i = 0; i < n_inputs; i++) {
            KmBuf *ib = (KmBuf *)inputs[i];
            if (!ib || !ib->mtl_buf_retained) {
                km_set_err(err_buf, err_cap, "ker_metal: null input buffer");
                return KA_E_PROTOCOL;
            }
            const KhloType *et = &p->mod->values[p->mod->entry.arg_ids[i]];
            if (ib->desc.dtype != et->dtype || ib->desc.rank != et->rank) {
                km_set_err(err_buf, err_cap, "ker_metal: input dtype/rank mismatch");
                return KA_E_SHAPE;
            }
            for (uint32_t r = 0; r < et->rank; r++) {
                if (ib->desc.dims[r] != et->dims[r]) {
                    km_set_err(err_buf, err_cap, "ker_metal: input shape mismatch");
                    return KA_E_SHAPE;
                }
            }
        }

        KmFence *fence = km_fence_create();
        if (!fence) return KA_E_OOM;

        KmBuf **out_bufs = n_outputs ? (KmBuf **)calloc(n_outputs, sizeof *out_bufs) : NULL;
        if (n_outputs && !out_bufs) { km_fence_release_core(fence); return KA_E_OOM; }

        int dup_stack[64];
        int *duplicate_out_src = dup_stack;
        if (n_outputs > 64u) {
            duplicate_out_src = (int *)malloc((size_t)n_outputs * sizeof *duplicate_out_src);
            if (!duplicate_out_src) {
                free(out_bufs);
                km_fence_release_core(fence);
                return KA_E_OOM;
            }
        }

        /* Hold device mutex across pool pop + command-buffer encode + commit so
         * monotonic MTLEvent signal values match exact MTLCommandQueue submission order! */
        pthread_mutex_lock(&d->mu);

        uint64_t max_wait_ev = 0u;
        for (uint32_t i = 0; i < n_inputs; i++) {
            KmBuf *ib = (KmBuf *)inputs[i];
            if (ib->written_event_val > max_wait_ev) max_wait_ev = ib->written_event_val;
        }

        int alloc_ok = 1;
        for (uint32_t o = 0; o < n_outputs; o++) {
            const KhloType *ot = &p->mod->values[p->mod->entry.ret_ids[o]];
            uint64_t onb = 0;
            (void)khlo_type_nbytes(ot, &onb);
            KmBuf *ob = (KmBuf *)calloc(1u, sizeof *ob);
            if (!ob) { alloc_ok = 0; break; }
            uint32_t bidx = 0; uint64_t abytes = 0; uint64_t wev = 0;
            void *mb_ret = km_pool_pop_or_alloc(d, onb, &bidx, &abytes, &wev);
            if (!mb_ret) { free(ob); alloc_ok = 0; break; }
            if (wev > max_wait_ev) max_wait_ev = wev;

            atomic_init(&ob->refcnt, 1);
            atomic_init(&ob->external_pins, 0);
            ob->mtl_buf_retained = mb_ret;
            ob->desc.struct_size = (uint32_t)sizeof(KaTensorDesc);
            ob->desc.dtype = ot->dtype;
            ob->desc.rank = ot->rank;
            memcpy(ob->desc.dims, ot->dims, sizeof ot->dims);
            ob->logical_bytes = onb;
            ob->alloc_bytes = abytes;
            ob->bucket_idx = bidx;
            out_bufs[o] = ob;
        }

        if (!alloc_ok) {
            for (uint32_t o = 0; o < n_outputs; o++) {
                if (out_bufs[o]) {
                    if (d->stats.live_bytes >= out_bufs[o]->alloc_bytes) {
                        d->stats.live_bytes -= out_bufs[o]->alloc_bytes;
                    }
                    km_buf_release_core(out_bufs[o]);
                }
            }
            pthread_mutex_unlock(&d->mu);
            if (duplicate_out_src != dup_stack) free(duplicate_out_src);
            free(out_bufs);
            km_fence_release_core(fence);
            km_set_err(err_buf, err_cap, "ker_metal: output MTLBuffer allocation failed");
            return KA_E_OOM;
        }

        NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds =
            [NSMutableDictionary dictionaryWithCapacity:n_inputs];
        for (uint32_t i = 0; i < n_inputs; i++) {
            if ((id)placeholders[i] == [NSNull null]) continue;
            KmBuf *ib = (KmBuf *)inputs[i];
            MPSDataType mdt = MPSDataTypeFloat32;
            (void)ka_to_mps_dtype(ib->desc.dtype, &mdt);
            id<MTLBuffer> mb = (__bridge id<MTLBuffer>)ib->mtl_buf_retained;
            MPSGraphTensorData *td = [[MPSGraphTensorData alloc] initWithMTLBuffer:mb
                                                                             shape:mps_shape_from_desc(&ib->desc)
                                                                          dataType:mdt];
            feeds[placeholders[i]] = td;
        }

        /* Handle duplicate output tensors in MLIR return list (e.g. `return %v, %v`) */
        NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *resultsDict =
            [NSMutableDictionary dictionaryWithCapacity:n_outputs];
        for (uint32_t o = 0; o < n_outputs; o++) {
            duplicate_out_src[o] = -1;
            if ((id)out_tensors[o] == [NSNull null]) continue;
            MPSGraphTensor *ot = out_tensors[o];
            if (resultsDict[ot] != nil) {
                for (uint32_t prev = 0; prev < o; prev++) {
                    if (out_tensors[prev] == ot) { duplicate_out_src[o] = (int)prev; break; }
                }
                continue;
            }
            KmBuf *ob = out_bufs[o];
            MPSDataType mdt = MPSDataTypeFloat32;
            (void)ka_to_mps_dtype(ob->desc.dtype, &mdt);
            id<MTLBuffer> mb = (__bridge id<MTLBuffer>)ob->mtl_buf_retained;
            MPSGraphTensorData *td = [[MPSGraphTensorData alloc] initWithMTLBuffer:mb
                                                                             shape:mps_shape_from_desc(&ob->desc)
                                                                          dataType:mdt];
            resultsDict[ot] = td;
        }

        MPSCommandBuffer *mpsCB = [MPSCommandBuffer commandBufferFromCommandQueue:queue];
        if (max_wait_ev > 0u) {
            [mpsCB encodeWaitForEvent:event value:max_wait_ev];
        }
        if (resultsDict.count > 0u) {
            [graph encodeToCommandBuffer:mpsCB
                                   feeds:feeds
                        targetOperations:nil
                       resultsDictionary:resultsDict
                     executionDescriptor:nil];
        }

        /* Blit any duplicate output aliases cleanly on GPU */
        for (uint32_t o = 0; o < n_outputs; o++) {
            if (duplicate_out_src[o] >= 0 && out_bufs[o]->logical_bytes > 0u) {
                id<MTLBuffer> src_mb = (__bridge id<MTLBuffer>)out_bufs[duplicate_out_src[o]]->mtl_buf_retained;
                id<MTLBuffer> dst_mb = (__bridge id<MTLBuffer>)out_bufs[o]->mtl_buf_retained;
                id<MTLBlitCommandEncoder> blit = [mpsCB blitCommandEncoder];
                [blit copyFromBuffer:src_mb sourceOffset:0 toBuffer:dst_mb destinationOffset:0
                                size:(NSUInteger)out_bufs[o]->logical_bytes];
                [blit endEncoding];
            }
        }

        uint64_t sig_val = ++d->event_seq;
        [mpsCB encodeSignalEvent:event value:sig_val];

        /* Retain fence for completion callback + caller + device last_fence + output buffers */
        km_fence_retain(fence); /* callback ref */
        [mpsCB addCompletedHandler:^(id<MTLCommandBuffer> cb) {
            int err = (cb.status == MTLCommandBufferStatusError);
            km_fence_signal(fence, err);
            km_fence_release_core(fence);
        }];
        [mpsCB commit];

        /* Track last_fence on device */
        if (d->last_fence) km_fence_release_core(d->last_fence);
        km_fence_retain(fence);
        d->last_fence = fence;

        /* Track caller's live fence */
        km_fence_retain(fence); /* live_fences list ref */
        fence->in_live_list = 1;
        fence->next = d->live_fences;
        if (d->live_fences) d->live_fences->prev = fence;
        d->live_fences = fence;
        d->stats.live_fences++;

        /* Register outputs */
        for (uint32_t o = 0; o < n_outputs; o++) {
            KmBuf *ob = out_bufs[o];
            ob->written_event_val = sig_val;
            km_fence_retain(fence);
            ob->producer_fence = fence;
            ob->in_live_list = 1;
            ob->next = d->live_bufs;
            if (d->live_bufs) d->live_bufs->prev = ob;
            d->live_bufs = ob;
            d->stats.live_buffers++;
            outputs[o] = (KaBuffer *)ob;
        }

        /* Recycle donated input MTLBuffers into the fenced power-of-2 pool!
         * Because sig_val is signaled AFTER this command buffer finishes reading them,
         * the next command buffer popping from pool encodes waitForEvent(sig_val),
         * achieving 100% hazard-free async ping-pong reuse with 0 CPU stalls! */
        if (donate_flags) {
            for (uint32_t i = 0; i < n_inputs; i++) {
                if (donate_flags[i]) {
                    KmBuf *ib = (KmBuf *)inputs[i];
                    km_unlink_buf(d, ib);
                    d->stats.donations_hit++;
                    if (atomic_load_explicit(&ib->external_pins, memory_order_acquire) == 0 &&
                        atomic_load_explicit(&ib->refcnt, memory_order_acquire) == 1) {
                        KmPoolEntry *pe = (KmPoolEntry *)malloc(sizeof *pe);
                        if (pe) {
                            pe->mtl_buf_retained = ib->mtl_buf_retained;
                            pe->alloc_bytes      = ib->alloc_bytes;
                            pe->ready_event_val  = sig_val;
                            pe->next             = d->pool[ib->bucket_idx];
                            d->pool[ib->bucket_idx] = pe;
                            ib->mtl_buf_retained = NULL;
                        } else {
                            if (d->stats.live_bytes >= ib->alloc_bytes) d->stats.live_bytes -= ib->alloc_bytes;
                        }
                    } else {
                        if (d->stats.live_bytes >= ib->alloc_bytes) d->stats.live_bytes -= ib->alloc_bytes;
                    }
                    km_buf_release_core(ib);
                }
            }
        }

        d->stats.submissions++;
        pthread_mutex_unlock(&d->mu);

        if (duplicate_out_src != dup_stack) free(duplicate_out_src);
        free(out_bufs);
        *out_fence = (KaFence *)fence;
        return KA_OK;
    }
}

static int32_t km_fence_wait(KaDevice *dev, KaFence *fence, uint64_t timeout_ns) {
    (void)dev;
    return km_fence_wait_core((KmFence *)fence, timeout_ns);
}

static void km_fence_release(KaDevice *dev, KaFence *fence) {
    KmDevice *d = (KmDevice *)dev;
    KmFence *f = (KmFence *)fence;
    if (!d || !f) return;
    pthread_mutex_lock(&d->mu);
    if (f->in_live_list) {
        if (f->prev) f->prev->next = f->next;
        else d->live_fences = f->next;
        if (f->next) f->next->prev = f->prev;
        f->prev = f->next = NULL;
        f->in_live_list = 0;
        if (d->stats.live_fences > 0u) d->stats.live_fences--;
        km_fence_release_core(f); /* drop list ref */
    }
    pthread_mutex_unlock(&d->mu);
    km_fence_release_core(f); /* drop caller ref */
}

/* =========================================================================
 * kDLMetal DLPack v1.0 Import & Export
 * ========================================================================= */

static void km_consume_dlpack_once(DLManagedTensorVersioned *src) {
    if (src && src->deleter) {
        void (*del)(DLManagedTensorVersioned *) = src->deleter;
        src->deleter = NULL;
        del(src);
    }
}

typedef struct {
    DLManagedTensorVersioned dlm;
    int64_t                  shape[KER_ACCEL_MAX_RANK];
    int64_t                  strides[KER_ACCEL_MAX_RANK];
    KmBuf                   *pinned_buf;      /* force_copy == 0 */
    void                    *copied_mtl_buf;  /* force_copy != 0: CFBridgingRetain(id<MTLBuffer>) */
} KmDlpackExport;

static void km_dlpack_deleter(DLManagedTensorVersioned *self) {
    if (!self) return;
    KmDlpackExport *e = (KmDlpackExport *)self->manager_ctx;
    if (!e) return;
    if (e->pinned_buf) {
        atomic_fetch_sub_explicit(&e->pinned_buf->external_pins, 1, memory_order_acq_rel);
        km_buf_release_core(e->pinned_buf);
    }
    if (e->copied_mtl_buf) {
        @autoreleasepool {
            id<MTLBuffer> tmp = CFBridgingRelease(e->copied_mtl_buf);
            (void)tmp;
        }
    }
    free(e);
}

static int km_dlpack_cpu_validate_bounds(const DLTensor *dl, uint64_t numel, uint64_t nbytes,
                                         size_t esz, uint64_t backing_bytes) {
    if (nbytes > (uint64_t)SIZE_MAX) return 0;
    if (dl->strides) {
        for (int32_t i = 0; i < dl->ndim; i++) {
            if (dl->strides[i] < 0) return 0;
        }
    }
    if (numel == 0u) {
        if (!dl->data && dl->byte_offset != 0u) return 0;
        return dl->byte_offset <= backing_bytes;
    }
    if (!dl->data) return 0;
    uint64_t max_extent = nbytes;
    if (dl->strides) {
        uint64_t max_elem = 0u;
        for (int32_t i = 0; i < dl->ndim; i++) {
            uint64_t span = (uint64_t)(dl->shape[i] - 1);
            uint64_t st = (uint64_t)dl->strides[i];
            if (span > 0u && st > UINT64_MAX / span) return 0;
            uint64_t term = span * st;
            if (term > UINT64_MAX - max_elem) return 0;
            max_elem += term;
        }
        if (max_elem == UINT64_MAX) return 0;
        uint64_t end_elems = max_elem + 1u;
        if (end_elems > UINT64_MAX / (uint64_t)esz) return 0;
        max_extent = end_elems * (uint64_t)esz;
    }
    if (dl->byte_offset > backing_bytes || max_extent > backing_bytes - dl->byte_offset) {
        return 0;
    }
    if (dl->byte_offset > (uint64_t)SIZE_MAX || max_extent > (uint64_t)SIZE_MAX - dl->byte_offset) {
        return 0;
    }
    return 1;
}

static int32_t km_dlpack_import_copy_impl(KaDevice *dev, DLManagedTensorVersioned *src,
                                          int has_backing_bytes, uint64_t backing_bytes,
                                          KaBuffer **out_buf) {
    KmDevice *d = (KmDevice *)dev;
    if (!d || !src || !out_buf) { km_consume_dlpack_once(src); return KA_E_PROTOCOL; }
    if (src->version.major != DLPACK_MAJOR_VERSION) { km_consume_dlpack_once(src); return KA_E_ABI; }

    const DLTensor *dl = &src->dl_tensor;
    uint32_t dtype = dltype_to_ka_metal(dl->dtype);
    if (dtype == 0u) { km_consume_dlpack_once(src); return KA_E_DTYPE; }
    MPSDataType mps_dt;
    if (!ka_to_mps_dtype(dtype, &mps_dt)) { km_consume_dlpack_once(src); return KA_E_DTYPE; }
    if (dl->ndim < 0 || dl->ndim > (int32_t)KER_ACCEL_MAX_RANK) { km_consume_dlpack_once(src); return KA_E_SHAPE; }
    if (dl->ndim > 0 && !dl->shape) { km_consume_dlpack_once(src); return KA_E_SHAPE; }

    KaTensorDesc desc;
    memset(&desc, 0, sizeof desc);
    desc.struct_size = (uint32_t)sizeof desc;
    desc.dtype = dtype;
    desc.rank = (uint32_t)dl->ndim;
    KhloType kt;
    memset(&kt, 0, sizeof kt);
    kt.dtype = dtype; kt.rank = (uint32_t)dl->ndim;
    for (int32_t i = 0; i < dl->ndim; i++) {
        if (dl->shape[i] < 0) { km_consume_dlpack_once(src); return KA_E_SHAPE; }
        desc.dims[i] = dl->shape[i];
        kt.dims[i] = dl->shape[i];
    }
    uint64_t numel = 0, nbytes = 0;
    if (!khlo_type_numel(&kt, &numel) || !khlo_type_nbytes(&kt, &nbytes)) {
        km_consume_dlpack_once(src); return KA_E_SHAPE;
    }

    if (dl->device.device_type == kDLCPU) {
        if (dl->device.device_id != 0) { km_consume_dlpack_once(src); return KA_E_UNAVAILABLE; }
        if (!has_backing_bytes) { km_consume_dlpack_once(src); return KA_E_PROTOCOL; }
        size_t esz = khlo_dtype_size(dtype);
        if (!km_dlpack_cpu_validate_bounds(dl, numel, nbytes, esz, backing_bytes)) {
            km_consume_dlpack_once(src); return KA_E_SHAPE;
        }
        uint8_t *flat = (nbytes > 0u) ? (uint8_t *)malloc((size_t)nbytes) : NULL;
        if (nbytes > 0u && !flat) { km_consume_dlpack_once(src); return KA_E_OOM; }
        if (nbytes > 0u) {
            const uint8_t *base = (const uint8_t *)dl->data + (size_t)dl->byte_offset;
            if (!dl->strides) {
                memcpy(flat, base, (size_t)nbytes);
            } else {
                for (uint64_t i = 0; i < numel; i++) {
                    uint64_t tmp = i;
                    uint64_t elem_off = 0u;
                    for (uint32_t r = kt.rank; r > 0u; r--) {
                        uint64_t dim = (uint64_t)kt.dims[r - 1u];
                        uint64_t c = dim ? (tmp % dim) : 0u;
                        tmp = dim ? (tmp / dim) : 0u;
                        elem_off += c * (uint64_t)dl->strides[r - 1u];
                    }
                    memcpy(flat + (size_t)(i * (uint64_t)esz), base + (size_t)(elem_off * (uint64_t)esz), esz);
                }
            }
        }
        int32_t rc = km_buf_upload(dev, &desc, flat, nbytes, out_buf);
        free(flat);
        km_consume_dlpack_once(src);
        return rc;
    }

    if (dl->device.device_type == kDLMetal) {
        if (dl->device.device_id != 0) { km_consume_dlpack_once(src); return KA_E_UNAVAILABLE; }
        @autoreleasepool {
            /* Validate non-negative C-contiguous strides for GPU-to-GPU blit */
            if (dl->strides && dl->ndim > 0) {
                for (int32_t r = 0; r < dl->ndim; r++) {
                    if (dl->strides[r] < 0) {
                        km_consume_dlpack_once(src);
                        return KA_E_SHAPE;
                    }
                }
                if (numel > 0u) {
                    int64_t want = 1;
                    for (int32_t r = dl->ndim - 1; r >= 0; r--) {
                        if (dl->shape[r] > 1 && dl->strides[r] != want) {
                            km_consume_dlpack_once(src);
                            return KA_E_SHAPE;
                        }
                        if (dl->shape[r] > 0 && want > INT64_MAX / dl->shape[r]) {
                            km_consume_dlpack_once(src);
                            return KA_E_SHAPE;
                        }
                        want *= dl->shape[r];
                    }
                }
            }
            id<MTLDevice> mtl_dev = (__bridge id<MTLDevice>)d->mtl_dev_retained;
            id<MTLBuffer> src_mb = (__bridge id<MTLBuffer>)dl->data;
            if (src_mb && [src_mb device].registryID != mtl_dev.registryID) {
                km_consume_dlpack_once(src);
                return KA_E_UNAVAILABLE;
            }
            if ((nbytes > 0u && !src_mb) || (!src_mb && dl->byte_offset != 0u)) {
                km_consume_dlpack_once(src);
                return KA_E_SHAPE;
            }
            if (src_mb) {
                uint64_t mtl_len = (uint64_t)[src_mb length];
                if (dl->byte_offset > mtl_len || nbytes > mtl_len - dl->byte_offset) {
                    km_consume_dlpack_once(src);
                    return KA_E_SHAPE;
                }
            }
            if (has_backing_bytes &&
                (dl->byte_offset > backing_bytes || nbytes > backing_bytes - dl->byte_offset)) {
                km_consume_dlpack_once(src);
                return KA_E_SHAPE;
            }
            KmBuf *b = (KmBuf *)calloc(1u, sizeof *b);
            if (!b) { km_consume_dlpack_once(src); return KA_E_OOM; }
            pthread_mutex_lock(&d->mu);
            uint32_t bidx = 0; uint64_t abytes = 0; uint64_t wev = 0;
            void *dst_ret = km_pool_pop_or_alloc(d, nbytes, &bidx, &abytes, &wev);
            if (!dst_ret) { pthread_mutex_unlock(&d->mu); free(b); km_consume_dlpack_once(src); return KA_E_OOM; }
            id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)d->mtl_queue_retained;
            id<MTLEvent> event        = (__bridge id<MTLEvent>)d->mtl_event_retained;
            id<MTLBuffer> dst_mb      = (__bridge id<MTLBuffer>)dst_ret;
            id<MTLCommandBuffer> cb   = [queue commandBuffer];
            if (wev > 0u) [cb encodeWaitForEvent:event value:wev];
            if (nbytes > 0u) {
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:src_mb sourceOffset:(NSUInteger)dl->byte_offset
                            toBuffer:dst_mb destinationOffset:0 size:(NSUInteger)nbytes];
                [blit endEncoding];
            }
            uint64_t sig_val = ++d->event_seq;
            [cb encodeSignalEvent:event value:sig_val];
            [cb commit];
            pthread_mutex_unlock(&d->mu);

            /* Wait for GPU blit to finish BEFORE releasing foreign MTLBuffer via deleter! */
            [cb waitUntilCompleted];
            int blit_err = (cb.status == MTLCommandBufferStatusError);
            km_consume_dlpack_once(src);
            if (blit_err) {
                pthread_mutex_lock(&d->mu);
                if (d->stats.live_bytes >= abytes) d->stats.live_bytes -= abytes;
                pthread_mutex_unlock(&d->mu);
                id tmp = CFBridgingRelease(dst_ret); (void)tmp;
                free(b);
                return KA_E_LOST;
            }
            atomic_init(&b->refcnt, 1);
            atomic_init(&b->external_pins, 0);
            b->mtl_buf_retained = dst_ret;
            b->desc = desc;
            b->logical_bytes = nbytes;
            b->alloc_bytes = abytes;
            b->bucket_idx = bidx;
            b->written_event_val = sig_val;
            pthread_mutex_lock(&d->mu);
            b->in_live_list = 1;
            b->next = d->live_bufs;
            if (d->live_bufs) d->live_bufs->prev = b;
            d->live_bufs = b;
            d->stats.live_buffers++;
            pthread_mutex_unlock(&d->mu);
            *out_buf = (KaBuffer *)b;
            return KA_OK;
        }
    }

    km_consume_dlpack_once(src);
    return KA_E_UNAVAILABLE;
}

static int32_t km_dlpack_import_copy(KaDevice *dev, DLManagedTensorVersioned *src, KaBuffer **out_buf) {
    return km_dlpack_import_copy_impl(dev, src, 0, 0u, out_buf);
}

static int32_t km_dlpack_import_copy_bounded(KaDevice *dev, DLManagedTensorVersioned *src,
                                             uint64_t backing_bytes, KaBuffer **out_buf) {
    return km_dlpack_import_copy_impl(dev, src, 1, backing_bytes, out_buf);
}

static int32_t km_dlpack_export(KaDevice *dev, KaBuffer *buf, int force_copy,
                                DLManagedTensorVersioned **out_dlm) {
    KmDevice *d = (KmDevice *)dev;
    KmBuf *b = (KmBuf *)buf;
    if (!d || !b || !out_dlm) return KA_E_PROTOCOL;

    /* Ensure all GPU writes to buf are complete before handing MTLBuffer handle to consumer */
    if (b->producer_fence) {
        int32_t wst = km_fence_wait_core(b->producer_fence, UINT64_MAX);
        if (wst != KA_OK) return wst;
    }

    @autoreleasepool {
        KmDlpackExport *e = (KmDlpackExport *)calloc(1u, sizeof *e);
        if (!e) return KA_E_OOM;
        e->dlm.version.major = DLPACK_MAJOR_VERSION;
        e->dlm.version.minor = DLPACK_MINOR_VERSION;
        e->dlm.manager_ctx = e;
        e->dlm.deleter = km_dlpack_deleter;
        e->dlm.dl_tensor.device.device_type = kDLMetal;
        e->dlm.dl_tensor.device.device_id = 0;
        e->dlm.dl_tensor.ndim = (int32_t)b->desc.rank;
        e->dlm.dl_tensor.dtype = ka_to_dltype_metal(b->desc.dtype);
        e->dlm.dl_tensor.byte_offset = 0u;
        int64_t st = 1;
        for (uint32_t i = b->desc.rank; i > 0u; i--) {
            e->shape[i - 1u] = b->desc.dims[i - 1u];
            e->strides[i - 1u] = st;
            st *= b->desc.dims[i - 1u];
        }
        e->dlm.dl_tensor.shape   = (b->desc.rank > 0u) ? e->shape : NULL;
        e->dlm.dl_tensor.strides = (b->desc.rank > 0u) ? e->strides : NULL;

        if (force_copy) {
            e->dlm.flags = DLPACK_FLAG_BITMASK_IS_COPIED;
            id<MTLDevice> mtl_dev     = (__bridge id<MTLDevice>)d->mtl_dev_retained;
            id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)d->mtl_queue_retained;
            id<MTLBuffer> src_mb      = (__bridge id<MTLBuffer>)b->mtl_buf_retained;
            NSUInteger len = (b->logical_bytes > 0u) ? (NSUInteger)b->logical_bytes : 16u;
            id<MTLBuffer> copy_mb = [mtl_dev newBufferWithLength:len options:MTLResourceStorageModeShared];
            if (!copy_mb) { free(e); return KA_E_OOM; }
            if (b->logical_bytes > 0u) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:src_mb sourceOffset:0 toBuffer:copy_mb destinationOffset:0
                                size:(NSUInteger)b->logical_bytes];
                [blit endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status == MTLCommandBufferStatusError) { free(e); return KA_E_LOST; }
            }
            e->copied_mtl_buf = (void *)CFBridgingRetain(copy_mb);
            /* kDLMetal: data holds the MTLBuffer handle directly (NEVER a CPU pointer!) */
            e->dlm.dl_tensor.data = e->copied_mtl_buf;
        } else {
            e->dlm.flags = DLPACK_FLAG_BITMASK_READ_ONLY;
            atomic_fetch_add_explicit(&b->refcnt, 1, memory_order_acq_rel);
            atomic_fetch_add_explicit(&b->external_pins, 1, memory_order_acq_rel);
            e->pinned_buf = b;
            /* kDLMetal: data holds the retained MTLBuffer handle (owned via b->refcnt!) */
            e->dlm.dl_tensor.data = b->mtl_buf_retained;
        }
        *out_dlm = &e->dlm;
        return KA_OK;
    }
}

__attribute__((visibility("default")))
int32_t ker_accel_v1_entry(uint32_t requested_major, uint32_t out_size, KerAccelV1 *out) {
    if (requested_major != KER_ACCEL_ABI_MAJOR || !out || out_size < sizeof(KerAccelV1)) {
        return KA_E_ABI;
    }
    memset(out, 0, sizeof *out);
    out->magic              = KER_ACCEL_MAGIC;
    out->abi_major          = KER_ACCEL_ABI_MAJOR;
    out->abi_minor          = KER_ACCEL_ABI_MINOR;
    out->struct_size        = (uint32_t)sizeof(KerAccelV1);
    out->caps               = KER_METAL_CAPS;
    out->device_open        = km_device_open;
    out->device_close       = km_device_close;
    out->device_abort       = km_device_abort;
    out->device_sync        = km_device_sync;
    out->device_stats       = km_device_stats;
    out->buf_upload         = km_buf_upload;
    out->buf_describe       = km_buf_describe;
    out->buf_download       = km_buf_download;
    out->buf_release        = km_buf_release;
    out->prog_compile       = km_prog_compile;
    out->prog_release       = km_prog_release;
    out->execute            = km_execute;
    out->fence_wait         = km_fence_wait;
    out->fence_release      = km_fence_release;
    out->dlpack_import_copy         = km_dlpack_import_copy;
    out->dlpack_export              = km_dlpack_export;
    out->dlpack_import_copy_bounded = km_dlpack_import_copy_bounded;
    return KA_OK;
}
