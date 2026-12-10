#if defined(__APPLE__)
# ifndef _DARWIN_C_SOURCE
#  define _DARWIN_C_SOURCE 1
# endif
#else
# ifndef _POSIX_C_SOURCE
#  define _POSIX_C_SOURCE 200809L
# endif
#endif

#include "pjrt_c_api.h"
#include "../../runtime/ker_accel_abi.h"
#include "../common/dlpack_v1.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const char KER_PJRT_CAPS[] =
    "ker-pjrt-v0;dtypes=f64,f32,bf16,f16,i64,i32,i1;numerics=exact-oracle;acc_f16=f64;acc_bf16=f64";

/* =========================================================================
 * DType & Error Mapping
 * ========================================================================= */

static size_t ka_dtype_size(uint32_t dt) {
    switch (dt) {
    case KA_DTYPE_F64: case KA_DTYPE_I64: return 8u;
    case KA_DTYPE_F32: case KA_DTYPE_I32: return 4u;
    case KA_DTYPE_BF16: case KA_DTYPE_F16: return 2u;
    case KA_DTYPE_BOOL: return 1u;
    default: return 0u;
    }
}

static PJRT_Buffer_Type ka_to_pjrt_dtype(uint32_t dt) {
    switch (dt) {
    case KA_DTYPE_F64:  return PJRT_Buffer_Type_F64;
    case KA_DTYPE_F32:  return PJRT_Buffer_Type_F32;
    case KA_DTYPE_BF16: return PJRT_Buffer_Type_BF16;
    case KA_DTYPE_F16:  return PJRT_Buffer_Type_F16;
    case KA_DTYPE_I64:  return PJRT_Buffer_Type_S64;
    case KA_DTYPE_I32:  return PJRT_Buffer_Type_S32;
    case KA_DTYPE_BOOL: return PJRT_Buffer_Type_PRED;
    default:            return PJRT_Buffer_Type_INVALID;
    }
}

static uint32_t pjrt_to_ka_dtype(PJRT_Buffer_Type pt) {
    switch (pt) {
    case PJRT_Buffer_Type_F64:  return KA_DTYPE_F64;
    case PJRT_Buffer_Type_F32:  return KA_DTYPE_F32;
    case PJRT_Buffer_Type_BF16: return KA_DTYPE_BF16;
    case PJRT_Buffer_Type_F16:  return KA_DTYPE_F16;
    case PJRT_Buffer_Type_S64:  return KA_DTYPE_I64;
    case PJRT_Buffer_Type_S32:  return KA_DTYPE_I32;
    case PJRT_Buffer_Type_PRED: return KA_DTYPE_BOOL;
    default:                    return 0u;
    }
}

static uint32_t dltype_to_ka_pjrt(DLDataType dt) {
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

static DLDataType ka_to_dltype_pjrt(uint32_t dt) {
    switch (dt) {
    case KA_DTYPE_F64:  return (DLDataType){ kDLFloat,  64u, 1u };
    case KA_DTYPE_F32:  return (DLDataType){ kDLFloat,  32u, 1u };
    case KA_DTYPE_BF16: return (DLDataType){ kDLBfloat, 16u, 1u };
    case KA_DTYPE_F16:  return (DLDataType){ kDLFloat,  16u, 1u };
    case KA_DTYPE_I64:  return (DLDataType){ kDLInt,    64u, 1u };
    case KA_DTYPE_I32:  return (DLDataType){ kDLInt,    32u, 1u };
    case KA_DTYPE_BOOL: return (DLDataType){ kDLBool,    8u, 1u };
    default:            return (DLDataType){ 0u,         0u, 0u };
    }
}

static int32_t consume_pjrt_error(const PJRT_Api *api, PJRT_Error *err,
                                  char *err_buf, size_t err_cap) {
    if (!err) return KA_OK;
    PJRT_Error_Code code = PJRT_Error_Code_INTERNAL;
    if (api && api->PJRT_Error_GetCode) {
        PJRT_Error_GetCode_Args ca;
        memset(&ca, 0, sizeof ca);
        ca.struct_size = PJRT_STRUCT_SIZE(PJRT_Error_GetCode_Args, code);
        ca.error = err;
        PJRT_Error *e2 = api->PJRT_Error_GetCode(&ca);
        if (!e2) code = ca.code;
        else if (api->PJRT_Error_Destroy) {
            PJRT_Error_Destroy_Args da = { PJRT_STRUCT_SIZE(PJRT_Error_Destroy_Args, error), NULL, e2 };
            api->PJRT_Error_Destroy(&da);
        }
    }
    if (err_buf && err_cap > 0u && api && api->PJRT_Error_Message) {
        PJRT_Error_Message_Args ma;
        memset(&ma, 0, sizeof ma);
        ma.struct_size = PJRT_STRUCT_SIZE(PJRT_Error_Message_Args, message_size);
        ma.error = err;
        api->PJRT_Error_Message(&ma);
        if (ma.message && ma.message_size > 0u) {
            size_t n = (ma.message_size < err_cap - 1u) ? ma.message_size : (err_cap - 1u);
            memcpy(err_buf, ma.message, n);
            err_buf[n] = '\0';
        }
    }
    if (api && api->PJRT_Error_Destroy) {
        PJRT_Error_Destroy_Args da;
        memset(&da, 0, sizeof da);
        da.struct_size = PJRT_STRUCT_SIZE(PJRT_Error_Destroy_Args, error);
        da.error = err;
        api->PJRT_Error_Destroy(&da);
    }
    switch (code) {
    case PJRT_Error_Code_RESOURCE_EXHAUSTED: return KA_E_OOM;
    case PJRT_Error_Code_UNIMPLEMENTED:      return KA_E_OP;
    case PJRT_Error_Code_UNAVAILABLE:        return KA_E_UNAVAILABLE;
    case PJRT_Error_Code_DEADLINE_EXCEEDED:  return KA_E_TIMEOUT;
    case PJRT_Error_Code_INVALID_ARGUMENT:   return KA_E_COMPILE;
    default:                                 return KA_E_PROTOCOL;
    }
}

static void destroy_pjrt_event(const PJRT_Api *api, PJRT_Event *ev) {
    if (!api || !ev || !api->PJRT_Event_Destroy) return;
    PJRT_Event_Destroy_Args a;
    memset(&a, 0, sizeof a);
    a.struct_size = PJRT_STRUCT_SIZE(PJRT_Event_Destroy_Args, event);
    a.event = ev;
    PJRT_Error *e = api->PJRT_Event_Destroy(&a);
    (void)consume_pjrt_error(api, e, NULL, 0u);
}

static int32_t await_pjrt_event(const PJRT_Api *api, PJRT_Event *ev, uint64_t timeout_ns) {
    if (!api || !ev) return KA_OK;
    if (timeout_ns != 0u && timeout_ns != UINT64_MAX && api->PJRT_Event_IsReady) {
        struct timespec start, now;
        clock_gettime(CLOCK_MONOTONIC, &start);
        for (;;) {
            PJRT_Event_IsReady_Args ra;
            memset(&ra, 0, sizeof ra);
            ra.struct_size = PJRT_STRUCT_SIZE(PJRT_Event_IsReady_Args, is_ready);
            ra.event = ev;
            PJRT_Error *re = api->PJRT_Event_IsReady(&ra);
            if (re) return consume_pjrt_error(api, re, NULL, 0u);
            if (ra.is_ready) break;
            clock_gettime(CLOCK_MONOTONIC, &now);
            uint64_t elapsed = (uint64_t)(now.tv_sec - start.tv_sec) * 1000000000ULL +
                               (uint64_t)(now.tv_nsec - start.tv_nsec);
            if (elapsed >= timeout_ns) return KA_E_TIMEOUT;
            struct timespec sl = { 0, 500000L }; /* 0.5 ms */
            nanosleep(&sl, NULL);
        }
    }
    PJRT_Event_Await_Args aa;
    memset(&aa, 0, sizeof aa);
    aa.struct_size = PJRT_STRUCT_SIZE(PJRT_Event_Await_Args, event);
    aa.event = ev;
    PJRT_Error *ae = api->PJRT_Event_Await(&aa);
    if (ae) return consume_pjrt_error(api, ae, NULL, 0u);
    if (api->PJRT_Event_Error) {
        PJRT_Event_Error_Args ea;
        memset(&ea, 0, sizeof ea);
        ea.struct_size = PJRT_STRUCT_SIZE(PJRT_Event_Error_Args, event);
        ea.event = ev;
        PJRT_Error *ee = api->PJRT_Event_Error(&ea);
        if (ee) return consume_pjrt_error(api, ee, NULL, 0u);
    }
    return KA_OK;
}

/* =========================================================================
 * Adapter Handle Structs
 * ========================================================================= */

typedef struct KpFence {
    _Atomic int64_t refcnt;
    PJRT_Event     *event;
    int             in_live_list;
    struct KpFence *prev;
    struct KpFence *next;
} KpFence;

typedef struct KpBuf {
    PJRT_Buffer  *pbuf;
    KaTensorDesc  desc;
    uint64_t      nbytes;
    int           in_live_list;
    struct KpBuf *prev;
    struct KpBuf *next;
} KpBuf;

typedef struct KpProg {
    PJRT_LoadedExecutable *exec;
    uint32_t               n_inputs;
    uint32_t               n_outputs;
    struct KpProg         *prev;
    struct KpProg         *next;
} KpProg;

typedef struct KpDevice {
    pthread_mutex_t mu;
    const PJRT_Api *api;
    PJRT_Client    *client;
    PJRT_Device    *device;
    KpFence        *last_fence;
    KpBuf          *live_bufs;
    KpProg         *live_progs;
    KpFence        *live_fences;
    KaStats         stats;
} KpDevice;

static void kp_fence_release_core(const PJRT_Api *api, KpFence *f) {
    if (!f) return;
    if (atomic_fetch_sub_explicit(&f->refcnt, 1, memory_order_acq_rel) == 1) {
        destroy_pjrt_event(api, f->event);
        free(f);
    }
}

static void destroy_pjrt_buf(const PJRT_Api *api, PJRT_Buffer *b) {
    if (!api || !b || !api->PJRT_Buffer_Destroy) return;
    PJRT_Buffer_Destroy_Args a;
    memset(&a, 0, sizeof a);
    a.struct_size = PJRT_STRUCT_SIZE(PJRT_Buffer_Destroy_Args, buffer);
    a.buffer = b;
    PJRT_Error *e = api->PJRT_Buffer_Destroy(&a);
    (void)consume_pjrt_error(api, e, NULL, 0u);
}

static void destroy_pjrt_exec(const PJRT_Api *api, PJRT_LoadedExecutable *ex) {
    if (!api || !ex || !api->PJRT_LoadedExecutable_Destroy) return;
    PJRT_LoadedExecutable_Destroy_Args a;
    memset(&a, 0, sizeof a);
    a.struct_size = PJRT_STRUCT_SIZE(PJRT_LoadedExecutable_Destroy_Args, executable);
    a.executable = ex;
    PJRT_Error *e = api->PJRT_LoadedExecutable_Destroy(&a);
    (void)consume_pjrt_error(api, e, NULL, 0u);
}

static int query_pjrt_buf_desc(const PJRT_Api *api, PJRT_Buffer *pb,
                               KaTensorDesc *out_desc, uint64_t *out_nbytes) {
    PJRT_Buffer_ElementType_Args ta;
    memset(&ta, 0, sizeof ta);
    ta.struct_size = PJRT_STRUCT_SIZE(PJRT_Buffer_ElementType_Args, type);
    ta.buffer = pb;
    PJRT_Error *te = api->PJRT_Buffer_ElementType(&ta);
    if (te) { (void)consume_pjrt_error(api, te, NULL, 0u); return 0; }
    uint32_t dt = pjrt_to_ka_dtype(ta.type);
    size_t esz = ka_dtype_size(dt);
    if (esz == 0u) return 0;

    PJRT_Buffer_Dimensions_Args da;
    memset(&da, 0, sizeof da);
    da.struct_size = PJRT_STRUCT_SIZE(PJRT_Buffer_Dimensions_Args, num_dims);
    da.buffer = pb;
    PJRT_Error *de = api->PJRT_Buffer_Dimensions(&da);
    if (de) { (void)consume_pjrt_error(api, de, NULL, 0u); return 0; }
    if (da.num_dims > KER_ACCEL_MAX_RANK) return 0;

    memset(out_desc, 0, sizeof *out_desc);
    out_desc->struct_size = (uint32_t)sizeof *out_desc;
    out_desc->dtype = dt;
    out_desc->rank = (uint32_t)da.num_dims;
    uint64_t numel = 1u;
    for (size_t i = 0; i < da.num_dims; i++) {
        if (da.dims[i] < 0) return 0;
        out_desc->dims[i] = da.dims[i];
        uint64_t d = (uint64_t)da.dims[i];
        if (d != 0u && numel > UINT64_MAX / d) return 0;
        numel *= d;
    }
    if (numel > UINT64_MAX / (uint64_t)esz) return 0;
    *out_nbytes = numel * (uint64_t)esz;
    return 1;
}

/* =========================================================================
 * KerAccelV1 Methods
 * ========================================================================= */

static int32_t kp_device_open(const KaOpenOpts *opts, KaDevice **out_dev,
                              char *err_buf, size_t err_cap) {
    if (!opts || !out_dev) return KA_E_PROTOCOL;
    if (!opts->pjrt_get_api) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "ker_pjrt: missing host-verified pjrt_get_api");
        return KA_E_UNAVAILABLE;
    }
    _Static_assert(sizeof(GetPjrtApiFn) == sizeof(void *), "LP64 fn ptr");
    GetPjrtApiFn get_api;
    memcpy(&get_api, &opts->pjrt_get_api, sizeof get_api);
    const PJRT_Api *api = get_api();
    if (!api || api->pjrt_api_version.major_version != PJRT_API_MAJOR ||
        !api->PJRT_Client_Create || !api->PJRT_Client_Destroy ||
        !api->PJRT_Client_AddressableDevices || !api->PJRT_Client_Compile ||
        !api->PJRT_Client_BufferFromHostBuffer || !api->PJRT_LoadedExecutable_Execute ||
        !api->PJRT_LoadedExecutable_Destroy || !api->PJRT_Buffer_Destroy ||
        !api->PJRT_Buffer_ElementType || !api->PJRT_Buffer_Dimensions ||
        !api->PJRT_Buffer_ToHostBuffer || !api->PJRT_Event_Await || !api->PJRT_Event_Destroy) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "ker_pjrt: invalid PJRT_Api v0 vtable");
        return KA_E_ABI;
    }

    PJRT_Client_Create_Args ca;
    memset(&ca, 0, sizeof ca);
    ca.struct_size = PJRT_STRUCT_SIZE(PJRT_Client_Create_Args, client);
    PJRT_Error *ce = api->PJRT_Client_Create(&ca);
    if (ce || !ca.client) return consume_pjrt_error(api, ce, err_buf, err_cap);

    PJRT_Client_AddressableDevices_Args da;
    memset(&da, 0, sizeof da);
    da.struct_size = PJRT_STRUCT_SIZE(PJRT_Client_AddressableDevices_Args, num_addressable_devices);
    da.client = ca.client;
    PJRT_Error *de = api->PJRT_Client_AddressableDevices(&da);
    if (de || da.num_addressable_devices == 0u || !da.addressable_devices) {
        int32_t rc = de ? consume_pjrt_error(api, de, err_buf, err_cap) : KA_E_UNAVAILABLE;
        PJRT_Client_Destroy_Args x = { PJRT_STRUCT_SIZE(PJRT_Client_Destroy_Args, client), NULL, ca.client };
        (void)consume_pjrt_error(api, api->PJRT_Client_Destroy(&x), NULL, 0u);
        return rc;
    }

    KpDevice *d = (KpDevice *)calloc(1u, sizeof *d);
    if (!d) {
        PJRT_Client_Destroy_Args x = { PJRT_STRUCT_SIZE(PJRT_Client_Destroy_Args, client), NULL, ca.client };
        (void)consume_pjrt_error(api, api->PJRT_Client_Destroy(&x), NULL, 0u);
        return KA_E_OOM;
    }
    pthread_mutex_init(&d->mu, NULL);
    d->api = api;
    d->client = ca.client;
    d->device = da.addressable_devices[0];
    *out_dev = (KaDevice *)d;
    return KA_OK;
}

static int32_t kp_device_sync(KaDevice *dev, uint64_t timeout_ns) {
    KpDevice *d = (KpDevice *)dev;
    if (!d) return KA_E_PROTOCOL;
    pthread_mutex_lock(&d->mu);
    KpFence *lf = d->last_fence;
    if (lf) atomic_fetch_add_explicit(&lf->refcnt, 1, memory_order_relaxed);
    pthread_mutex_unlock(&d->mu);
    if (!lf) return KA_OK;
    int32_t st = await_pjrt_event(d->api, lf->event, timeout_ns);
    kp_fence_release_core(d->api, lf);
    return st;
}

static int32_t kp_device_abort(KaDevice *dev, uint64_t timeout_ns) {
    KpDevice *d = (KpDevice *)dev;
    if (!d) return KA_OK;
    int32_t wst = kp_device_sync(dev, timeout_ns);
    pthread_mutex_lock(&d->mu);
    while (d->live_bufs) {
        KpBuf *b = d->live_bufs;
        d->live_bufs = b->next;
        b->in_live_list = 0; b->prev = b->next = NULL;
        if (d->stats.live_buffers > 0u) d->stats.live_buffers--;
        if (d->stats.live_bytes >= b->nbytes) d->stats.live_bytes -= b->nbytes;
        destroy_pjrt_buf(d->api, b->pbuf);
        free(b);
    }
    while (d->live_progs) {
        KpProg *p = d->live_progs;
        d->live_progs = p->next;
        if (d->stats.live_programs > 0u) d->stats.live_programs--;
        destroy_pjrt_exec(d->api, p->exec);
        free(p);
    }
    while (d->live_fences) {
        KpFence *f = d->live_fences;
        d->live_fences = f->next;
        f->in_live_list = 0; f->prev = f->next = NULL;
        if (d->stats.live_fences > 0u) d->stats.live_fences--;
        kp_fence_release_core(d->api, f);
    }
    if (d->last_fence) {
        kp_fence_release_core(d->api, d->last_fence);
        d->last_fence = NULL;
    }
    pthread_mutex_unlock(&d->mu);
    return wst;
}

static void kp_device_close(KaDevice *dev) {
    KpDevice *d = (KpDevice *)dev;
    if (!d) return;
    (void)kp_device_abort(dev, UINT64_MAX);
    if (d->client && d->api && d->api->PJRT_Client_Destroy) {
        PJRT_Client_Destroy_Args a;
        memset(&a, 0, sizeof a);
        a.struct_size = PJRT_STRUCT_SIZE(PJRT_Client_Destroy_Args, client);
        a.client = d->client;
        (void)consume_pjrt_error(d->api, d->api->PJRT_Client_Destroy(&a), NULL, 0u);
    }
    pthread_mutex_destroy(&d->mu);
    free(d);
}

static int32_t kp_device_stats(KaDevice *dev, KaStats *out_stats) {
    KpDevice *d = (KpDevice *)dev;
    if (!d || !out_stats) return KA_E_PROTOCOL;
    pthread_mutex_lock(&d->mu);
    *out_stats = d->stats;
    pthread_mutex_unlock(&d->mu);
    return KA_OK;
}

static int32_t kp_buf_upload(KaDevice *dev, const KaTensorDesc *desc,
                             const void *src, uint64_t nbytes, KaBuffer **out_buf) {
    KpDevice *d = (KpDevice *)dev;
    if (!d || !desc || !out_buf) return KA_E_PROTOCOL;
    PJRT_Buffer_Type pt = ka_to_pjrt_dtype(desc->dtype);
    if (pt == PJRT_Buffer_Type_INVALID) return KA_E_DTYPE;

    PJRT_Client_BufferFromHostBuffer_Args a;
    memset(&a, 0, sizeof a);
    a.struct_size = PJRT_STRUCT_SIZE(PJRT_Client_BufferFromHostBuffer_Args, buffer);
    a.client = d->client;
    a.data = src;
    a.type = pt;
    a.dims = (desc->rank > 0u) ? desc->dims : NULL;
    a.num_dims = desc->rank;
    a.host_buffer_semantics = PJRT_HostBufferSemantics_kImmutableOnlyDuringCall;
    a.device = d->device;

    PJRT_Error *err = d->api->PJRT_Client_BufferFromHostBuffer(&a);
    if (err || !a.buffer) return consume_pjrt_error(d->api, err, NULL, 0u);
    if (a.done_with_host_buffer) {
        (void)await_pjrt_event(d->api, a.done_with_host_buffer, UINT64_MAX);
        destroy_pjrt_event(d->api, a.done_with_host_buffer);
    }

    KpBuf *kb = (KpBuf *)calloc(1u, sizeof *kb);
    if (!kb) { destroy_pjrt_buf(d->api, a.buffer); return KA_E_OOM; }
    kb->pbuf = a.buffer;
    kb->desc = *desc;
    kb->desc.struct_size = (uint32_t)sizeof(KaTensorDesc);
    kb->nbytes = nbytes;

    pthread_mutex_lock(&d->mu);
    kb->in_live_list = 1;
    kb->next = d->live_bufs;
    if (d->live_bufs) d->live_bufs->prev = kb;
    d->live_bufs = kb;
    d->stats.live_buffers++;
    d->stats.live_bytes += nbytes;
    pthread_mutex_unlock(&d->mu);

    *out_buf = (KaBuffer *)kb;
    return KA_OK;
}

static int32_t kp_buf_describe(KaBuffer *buf, KaTensorDesc *out_desc) {
    KpBuf *kb = (KpBuf *)buf;
    if (!kb || !out_desc) return KA_E_PROTOCOL;
    *out_desc = kb->desc;
    return KA_OK;
}

static int32_t kp_buf_download(KaDevice *dev, KaBuffer *buf, void *dst, uint64_t nbytes) {
    KpDevice *d = (KpDevice *)dev;
    KpBuf *kb = (KpBuf *)buf;
    if (!d || !kb) return KA_E_PROTOCOL;
    if (nbytes != kb->nbytes) return KA_E_SHAPE;
    if (nbytes == 0u) return KA_OK;
    if (!dst) return KA_E_PROTOCOL;

    PJRT_Buffer_ToHostBuffer_Args a;
    memset(&a, 0, sizeof a);
    a.struct_size = PJRT_STRUCT_SIZE(PJRT_Buffer_ToHostBuffer_Args, event);
    a.src = kb->pbuf;
    a.dst = dst;
    a.dst_size = (size_t)nbytes;
    PJRT_Error *err = d->api->PJRT_Buffer_ToHostBuffer(&a);
    if (err) return consume_pjrt_error(d->api, err, NULL, 0u);
    if (a.event) {
        int32_t wst = await_pjrt_event(d->api, a.event, UINT64_MAX);
        destroy_pjrt_event(d->api, a.event);
        return wst;
    }
    return KA_OK;
}

static void kp_unlink_buf(KpDevice *d, KpBuf *kb) {
    if (!kb->in_live_list) return;
    if (kb->prev) kb->prev->next = kb->next;
    else d->live_bufs = kb->next;
    if (kb->next) kb->next->prev = kb->prev;
    kb->prev = kb->next = NULL;
    kb->in_live_list = 0;
    if (d->stats.live_buffers > 0u) d->stats.live_buffers--;
    if (d->stats.live_bytes >= kb->nbytes) d->stats.live_bytes -= kb->nbytes;
}

static void kp_buf_release(KaDevice *dev, KaBuffer *buf) {
    KpDevice *d = (KpDevice *)dev;
    KpBuf *kb = (KpBuf *)buf;
    if (!d || !kb) return;
    pthread_mutex_lock(&d->mu);
    kp_unlink_buf(d, kb);
    pthread_mutex_unlock(&d->mu);
    destroy_pjrt_buf(d->api, kb->pbuf);
    free(kb);
}

static int32_t kp_prog_compile(KaDevice *dev, const char *mlir_utf8, uint64_t mlir_len,
                               const KaCompileOpts *opts, KaProgram **out_prog,
                               char *err_buf, size_t err_cap) {
    KpDevice *d = (KpDevice *)dev;
    if (!d || !mlir_utf8 || !opts || !out_prog) return KA_E_PROTOCOL;

    /* Copy MLIR into mutable char* required by PJRT_Program.code */
    char *code_copy = (char *)malloc((size_t)mlir_len + 1u);
    if (!code_copy) return KA_E_OOM;
    memcpy(code_copy, mlir_utf8, (size_t)mlir_len);
    code_copy[mlir_len] = '\0';

    PJRT_Program prog;
    memset(&prog, 0, sizeof prog);
    prog.struct_size = PJRT_STRUCT_SIZE(PJRT_Program, format_size);
    prog.code = code_copy;
    prog.code_size = (size_t)mlir_len;
    prog.format = "mlir";
    prog.format_size = 4u;

    PJRT_Client_Compile_Args a;
    memset(&a, 0, sizeof a);
    a.struct_size = PJRT_STRUCT_SIZE(PJRT_Client_Compile_Args, executable);
    a.client = d->client;
    a.program = &prog;
    a.compile_options = (const char *)opts->aliases;
    a.compile_options_size = (size_t)opts->n_aliases * sizeof(KaAliasPair);

    PJRT_Error *err = d->api->PJRT_Client_Compile(&a);
    free(code_copy);
    if (err || !a.executable) return consume_pjrt_error(d->api, err, err_buf, err_cap);

    KpProg *kp = (KpProg *)calloc(1u, sizeof *kp);
    if (!kp) { destroy_pjrt_exec(d->api, a.executable); return KA_E_OOM; }
    kp->exec = a.executable;
    kp->n_inputs = opts->n_inputs;
    kp->n_outputs = opts->n_outputs;

    pthread_mutex_lock(&d->mu);
    kp->next = d->live_progs;
    if (d->live_progs) d->live_progs->prev = kp;
    d->live_progs = kp;
    d->stats.live_programs++;
    pthread_mutex_unlock(&d->mu);

    *out_prog = (KaProgram *)kp;
    return KA_OK;
}

static void kp_prog_release(KaDevice *dev, KaProgram *prog) {
    KpDevice *d = (KpDevice *)dev;
    KpProg *kp = (KpProg *)prog;
    if (!d || !kp) return;
    pthread_mutex_lock(&d->mu);
    if (kp->prev) kp->prev->next = kp->next;
    else d->live_progs = kp->next;
    if (kp->next) kp->next->prev = kp->prev;
    if (d->stats.live_programs > 0u) d->stats.live_programs--;
    pthread_mutex_unlock(&d->mu);
    destroy_pjrt_exec(d->api, kp->exec);
    free(kp);
}

static int32_t kp_execute(KaDevice *dev, KaProgram *prog,
                          KaBuffer *const *inputs, const uint8_t *donate_flags, uint32_t n_inputs,
                          KaBuffer **outputs, uint32_t n_outputs,
                          KaFence **out_fence, char *err_buf, size_t err_cap) {
    KpDevice *d = (KpDevice *)dev;
    KpProg *kp = (KpProg *)prog;
    if (!d || !kp || !out_fence || n_inputs != kp->n_inputs || n_outputs != kp->n_outputs) {
        return KA_E_PROTOCOL;
    }

    PJRT_Buffer **arg_list = n_inputs ? (PJRT_Buffer **)calloc(n_inputs, sizeof *arg_list) : NULL;
    int64_t *non_don = n_inputs ? (int64_t *)calloc(n_inputs, sizeof *non_don) : NULL;
    PJRT_Buffer **out_list = n_outputs ? (PJRT_Buffer **)calloc(n_outputs, sizeof *out_list) : NULL;
    if ((n_inputs && (!arg_list || !non_don)) || (n_outputs && !out_list)) {
        free(arg_list); free(non_don); free(out_list);
        return KA_E_OOM;
    }

    size_t n_non_don = 0u;
    for (uint32_t i = 0; i < n_inputs; i++) {
        KpBuf *ib = (KpBuf *)inputs[i];
        if (!ib || !ib->pbuf) { free(arg_list); free(non_don); free(out_list); return KA_E_PROTOCOL; }
        arg_list[i] = ib->pbuf;
        if (!donate_flags || donate_flags[i] == 0u) non_don[n_non_don++] = (int64_t)i;
    }

    PJRT_ExecuteOptions eopts;
    memset(&eopts, 0, sizeof eopts);
    eopts.struct_size = PJRT_STRUCT_SIZE(PJRT_ExecuteOptions, num_non_donatable_input_indices);
    eopts.non_donatable_input_indices = non_don;
    eopts.num_non_donatable_input_indices = n_non_don;

    PJRT_Buffer *const *arg_lists[1] = { arg_list };
    PJRT_Buffer **out_lists[1] = { out_list };
    PJRT_Event *complete_ev[1] = { NULL };

    PJRT_LoadedExecutable_Execute_Args a;
    memset(&a, 0, sizeof a);
    a.struct_size = PJRT_STRUCT_SIZE(PJRT_LoadedExecutable_Execute_Args, execute_device);
    a.executable = kp->exec;
    a.options = &eopts;
    a.argument_lists = arg_lists;
    a.num_devices = 1u;
    a.num_args = n_inputs;
    a.output_lists = out_lists;
    a.device_complete_events = complete_ev;
    a.execute_device = d->device;

    PJRT_Error *err = d->api->PJRT_LoadedExecutable_Execute(&a);
    free(arg_list);
    free(non_don);
    if (err) {
        free(out_list);
        if (complete_ev[0]) destroy_pjrt_event(d->api, complete_ev[0]);
        return consume_pjrt_error(d->api, err, err_buf, err_cap);
    }

    KpFence *f = (KpFence *)calloc(1u, sizeof *f);
    if (!f) {
        for (uint32_t o = 0; o < n_outputs; o++) destroy_pjrt_buf(d->api, out_list[o]);
        free(out_list);
        if (complete_ev[0]) destroy_pjrt_event(d->api, complete_ev[0]);
        return KA_E_OOM;
    }
    atomic_init(&f->refcnt, 1);
    f->event = complete_ev[0];

    pthread_mutex_lock(&d->mu);
    /* Wrap outputs */
    for (uint32_t o = 0; o < n_outputs; o++) {
        KpBuf *ob = (KpBuf *)calloc(1u, sizeof *ob);
        KaTensorDesc odesc;
        uint64_t onb = 0;
        if (!ob || !out_list[o] || !query_pjrt_buf_desc(d->api, out_list[o], &odesc, &onb)) {
            free(ob);
            for (uint32_t j = 0; j < o; j++) {
                KpBuf *pb = (KpBuf *)outputs[j];
                kp_unlink_buf(d, pb);
                destroy_pjrt_buf(d->api, pb->pbuf);
                free(pb);
            }
            for (uint32_t j = o; j < n_outputs; j++) destroy_pjrt_buf(d->api, out_list[j]);
            pthread_mutex_unlock(&d->mu);
            free(out_list);
            kp_fence_release_core(d->api, f);
            return KA_E_PROTOCOL;
        }
        ob->pbuf = out_list[o];
        ob->desc = odesc;
        ob->nbytes = onb;
        ob->in_live_list = 1;
        ob->next = d->live_bufs;
        if (d->live_bufs) d->live_bufs->prev = ob;
        d->live_bufs = ob;
        d->stats.live_buffers++;
        d->stats.live_bytes += onb;
        outputs[o] = (KaBuffer *)ob;
    }

    /* Consume donated input handles cleanly (provider's worker already retained underlying memory) */
    if (donate_flags) {
        for (uint32_t i = 0; i < n_inputs; i++) {
            if (donate_flags[i]) {
                KpBuf *ib = (KpBuf *)inputs[i];
                kp_unlink_buf(d, ib);
                destroy_pjrt_buf(d->api, ib->pbuf);
                free(ib);
                d->stats.donations_hit++;
                d->stats.pool_reuses++;
            }
        }
    }

    /* Track last_fence + live_fences */
    if (d->last_fence) kp_fence_release_core(d->api, d->last_fence);
    atomic_fetch_add_explicit(&f->refcnt, 1, memory_order_relaxed);
    d->last_fence = f;

    atomic_fetch_add_explicit(&f->refcnt, 1, memory_order_relaxed);
    f->in_live_list = 1;
    f->next = d->live_fences;
    if (d->live_fences) d->live_fences->prev = f;
    d->live_fences = f;
    d->stats.live_fences++;
    d->stats.submissions++;
    pthread_mutex_unlock(&d->mu);

    free(out_list);
    *out_fence = (KaFence *)f;
    return KA_OK;
}

static int32_t kp_fence_wait(KaDevice *dev, KaFence *fence, uint64_t timeout_ns) {
    KpDevice *d = (KpDevice *)dev;
    KpFence *f = (KpFence *)fence;
    if (!d || !f) return KA_E_PROTOCOL;
    return await_pjrt_event(d->api, f->event, timeout_ns);
}

static void kp_fence_release(KaDevice *dev, KaFence *fence) {
    KpDevice *d = (KpDevice *)dev;
    KpFence *f = (KpFence *)fence;
    if (!d || !f) return;
    pthread_mutex_lock(&d->mu);
    if (f->in_live_list) {
        if (f->prev) f->prev->next = f->next;
        else d->live_fences = f->next;
        if (f->next) f->next->prev = f->prev;
        f->prev = f->next = NULL;
        f->in_live_list = 0;
        if (d->stats.live_fences > 0u) d->stats.live_fences--;
        kp_fence_release_core(d->api, f); /* drop list ref */
    }
    pthread_mutex_unlock(&d->mu);
    kp_fence_release_core(d->api, f); /* drop caller ref */
}

/* =========================================================================
 * DLPack v1.0 Import & Export (kDLCPU)
 * ========================================================================= */

static void kp_consume_dlpack_once(DLManagedTensorVersioned *src) {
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
    void                    *mem;
} KpDlpackExport;

static void kp_dlpack_deleter(DLManagedTensorVersioned *self) {
    if (!self) return;
    KpDlpackExport *e = (KpDlpackExport *)self->manager_ctx;
    if (!e) return;
    free(e->mem);
    free(e);
}

static int kp_dlpack_cpu_validate_bounds(const DLTensor *dl, uint64_t numel, uint64_t nbytes,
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

static int32_t kp_dlpack_import_copy_bounded(KaDevice *dev, DLManagedTensorVersioned *src,
                                             uint64_t backing_bytes, KaBuffer **out_buf) {
    if (!dev || !src || !out_buf) { kp_consume_dlpack_once(src); return KA_E_PROTOCOL; }
    if (src->version.major != DLPACK_MAJOR_VERSION) { kp_consume_dlpack_once(src); return KA_E_ABI; }
    const DLTensor *dl = &src->dl_tensor;
    if (dl->device.device_type != kDLCPU || dl->device.device_id != 0) { kp_consume_dlpack_once(src); return KA_E_UNAVAILABLE; }
    uint32_t dt = dltype_to_ka_pjrt(dl->dtype);
    size_t esz = ka_dtype_size(dt);
    if (esz == 0u || dl->ndim < 0 || dl->ndim > (int32_t)KER_ACCEL_MAX_RANK) {
        kp_consume_dlpack_once(src);
        return (esz == 0u) ? KA_E_DTYPE : KA_E_SHAPE;
    }
    KaTensorDesc desc;
    memset(&desc, 0, sizeof desc);
    desc.struct_size = (uint32_t)sizeof desc;
    desc.dtype = dt;
    desc.rank = (uint32_t)dl->ndim;
    uint64_t numel = 1u;
    for (int32_t i = 0; i < dl->ndim; i++) {
        if (!dl->shape || dl->shape[i] < 0) { kp_consume_dlpack_once(src); return KA_E_SHAPE; }
        desc.dims[i] = dl->shape[i];
        uint64_t dim = (uint64_t)dl->shape[i];
        if (dim != 0u && numel > UINT64_MAX / dim) { kp_consume_dlpack_once(src); return KA_E_SHAPE; }
        numel *= dim;
    }
    if (numel > UINT64_MAX / (uint64_t)esz) { kp_consume_dlpack_once(src); return KA_E_SHAPE; }
    uint64_t nbytes = numel * (uint64_t)esz;
    if (!kp_dlpack_cpu_validate_bounds(dl, numel, nbytes, esz, backing_bytes)) {
        kp_consume_dlpack_once(src); return KA_E_SHAPE;
    }

    uint8_t *flat = nbytes ? (uint8_t *)malloc((size_t)nbytes) : NULL;
    if (nbytes && !flat) { kp_consume_dlpack_once(src); return KA_E_OOM; }
    if (nbytes > 0u) {
        const uint8_t *base = (const uint8_t *)dl->data + (size_t)dl->byte_offset;
        if (!dl->strides) {
            memcpy(flat, base, (size_t)nbytes);
        } else {
            for (uint64_t i = 0; i < numel; i++) {
                uint64_t tmp = i;
                uint64_t off = 0u;
                for (uint32_t r = desc.rank; r > 0u; r--) {
                    uint64_t dim = (uint64_t)desc.dims[r - 1u];
                    uint64_t c = dim ? (tmp % dim) : 0u;
                    tmp = dim ? (tmp / dim) : 0u;
                    off += c * (uint64_t)dl->strides[r - 1u];
                }
                memcpy(flat + (size_t)(i * (uint64_t)esz), base + (size_t)(off * (uint64_t)esz), esz);
            }
        }
    }
    int32_t rc = kp_buf_upload(dev, &desc, flat, nbytes, out_buf);
    free(flat);
    kp_consume_dlpack_once(src);
    return rc;
}

static int32_t kp_dlpack_import_copy(KaDevice *dev, DLManagedTensorVersioned *src, KaBuffer **out_buf) {
    (void)dev;
    (void)out_buf;
    kp_consume_dlpack_once(src);
    return KA_E_PROTOCOL;
}

static int32_t kp_dlpack_export(KaDevice *dev, KaBuffer *buf, int force_copy,
                                DLManagedTensorVersioned **out_dlm) {
    KpBuf *kb = (KpBuf *)buf;
    if (!dev || !kb || !out_dlm) return KA_E_PROTOCOL;
    KpDlpackExport *e = (KpDlpackExport *)calloc(1u, sizeof *e);
    if (!e) return KA_E_OOM;
    if (kb->nbytes > 0u) {
        e->mem = malloc((size_t)kb->nbytes);
        if (!e->mem) { free(e); return KA_E_OOM; }
        int32_t dst = kp_buf_download(dev, buf, e->mem, kb->nbytes);
        if (dst != KA_OK) { free(e->mem); free(e); return dst; }
    }
    e->dlm.version.major = DLPACK_MAJOR_VERSION;
    e->dlm.version.minor = DLPACK_MINOR_VERSION;
    e->dlm.manager_ctx = e;
    e->dlm.deleter = kp_dlpack_deleter;
    e->dlm.flags = force_copy ? DLPACK_FLAG_BITMASK_IS_COPIED : DLPACK_FLAG_BITMASK_READ_ONLY;
    e->dlm.dl_tensor.data = e->mem;
    e->dlm.dl_tensor.device.device_type = kDLCPU;
    e->dlm.dl_tensor.device.device_id = 0;
    e->dlm.dl_tensor.ndim = (int32_t)kb->desc.rank;
    e->dlm.dl_tensor.dtype = ka_to_dltype_pjrt(kb->desc.dtype);
    e->dlm.dl_tensor.byte_offset = 0u;
    int64_t st = 1;
    for (uint32_t i = kb->desc.rank; i > 0u; i--) {
        e->shape[i - 1u] = kb->desc.dims[i - 1u];
        e->strides[i - 1u] = st;
        st *= kb->desc.dims[i - 1u];
    }
    e->dlm.dl_tensor.shape = (kb->desc.rank > 0u) ? e->shape : NULL;
    e->dlm.dl_tensor.strides = (kb->desc.rank > 0u) ? e->strides : NULL;
    *out_dlm = &e->dlm;
    return KA_OK;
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
    out->caps               = KER_PJRT_CAPS;
    out->device_open        = kp_device_open;
    out->device_close       = kp_device_close;
    out->device_abort       = kp_device_abort;
    out->device_sync        = kp_device_sync;
    out->device_stats       = kp_device_stats;
    out->buf_upload         = kp_buf_upload;
    out->buf_describe       = kp_buf_describe;
    out->buf_download       = kp_buf_download;
    out->buf_release        = kp_buf_release;
    out->prog_compile       = kp_prog_compile;
    out->prog_release       = kp_prog_release;
    out->execute            = kp_execute;
    out->fence_wait         = kp_fence_wait;
    out->fence_release      = kp_fence_release;
    out->dlpack_import_copy         = kp_dlpack_import_copy;
    out->dlpack_export              = kp_dlpack_export;
    out->dlpack_import_copy_bounded = kp_dlpack_import_copy_bounded;
    return KA_OK;
}
