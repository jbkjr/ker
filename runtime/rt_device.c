#if defined(__APPLE__)
# ifndef _DARWIN_C_SOURCE
#  define _DARWIN_C_SOURCE 1
# endif
#else
# ifndef _GNU_SOURCE
#  define _GNU_SOURCE 1
# endif
# ifndef _POSIX_C_SOURCE
#  define _POSIX_C_SOURCE 200809L
# endif
#endif

#include "rt_device.h"

#include <ctype.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* Embed shared canonical StableHLO parser & CPU evaluator under rt_device-private
 * symbol names so rt_device.o is 100% self-contained when linked standalone AND
 * never collides if a host binary also links plugins/common/khlo_*.o. */
#define khlo_dtype_size     kt_rtdev_khlo_dtype_size
#define khlo_dtype_is_float kt_rtdev_khlo_dtype_is_float
#define khlo_dtype_is_int   kt_rtdev_khlo_dtype_is_int
#define khlo_type_numel     kt_rtdev_khlo_type_numel
#define khlo_type_nbytes    kt_rtdev_khlo_type_nbytes
#define khlo_type_eq        kt_rtdev_khlo_type_eq
#define khlo_f32_to_bf16    kt_rtdev_khlo_f32_to_bf16
#define khlo_bf16_to_f32    kt_rtdev_khlo_bf16_to_f32
#define khlo_f32_to_f16     kt_rtdev_khlo_f32_to_f16
#define khlo_f16_to_f32     kt_rtdev_khlo_f16_to_f32
#define khlo_f64_to_bf16    kt_rtdev_khlo_f64_to_bf16
#define khlo_f64_to_f16     kt_rtdev_khlo_f64_to_f16
#define khlo_parse_module   kt_rtdev_khlo_parse_module
#define khlo_module_free    kt_rtdev_khlo_module_free
#define khlo_eval_module    kt_rtdev_khlo_eval_module
#include "../plugins/common/khlo_parse.c"
#include "../plugins/common/khlo_eval.c"

#define KT_DEV_DEFAULT_TIMEOUT_NS (10ULL * 1000000000ULL)
#define KT_DEV_ABORT_TIMEOUT_NS   (500ULL * 1000000ULL)

/* =========================================================================
 * Self-Contained Pure C11 SHA-256 (FIPS 180-4)
 * ========================================================================= */

typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t  buf[64];
    size_t   buflen;
} KtSha256;

static const uint32_t SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

static void sha256_transform(KtSha256 *ctx, const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               ((uint32_t)block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i - 15], 7u) ^ rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17u) ^ rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void sha256_init(KtSha256 *ctx) {
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
    ctx->bitlen = 0u;
    ctx->buflen = 0u;
}

static void sha256_update(KtSha256 *ctx, const uint8_t *data, size_t len) {
    for (size_t i = 0; i < len; i++) {
        ctx->buf[ctx->buflen++] = data[i];
        if (ctx->buflen == 64u) {
            sha256_transform(ctx, ctx->buf);
            ctx->bitlen += 512u;
            ctx->buflen = 0u;
        }
    }
}

static void sha256_final_hex(KtSha256 *ctx, char out_hex[65]) {
    uint64_t total_bits = ctx->bitlen + (uint64_t)ctx->buflen * 8u;
    ctx->buf[ctx->buflen++] = 0x80u;
    if (ctx->buflen > 56u) {
        while (ctx->buflen < 64u) ctx->buf[ctx->buflen++] = 0u;
        sha256_transform(ctx, ctx->buf);
        ctx->buflen = 0u;
    }
    while (ctx->buflen < 56u) ctx->buf[ctx->buflen++] = 0u;
    for (int i = 0; i < 8; i++) {
        ctx->buf[56 + i] = (uint8_t)((total_bits >> (56 - i * 8)) & 0xFFu);
    }
    sha256_transform(ctx, ctx->buf);
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 8; i++) {
        uint32_t v = ctx->state[i];
        out_hex[i * 8 + 0] = hex[(v >> 28) & 0xFu];
        out_hex[i * 8 + 1] = hex[(v >> 24) & 0xFu];
        out_hex[i * 8 + 2] = hex[(v >> 20) & 0xFu];
        out_hex[i * 8 + 3] = hex[(v >> 16) & 0xFu];
        out_hex[i * 8 + 4] = hex[(v >> 12) & 0xFu];
        out_hex[i * 8 + 5] = hex[(v >>  8) & 0xFu];
        out_hex[i * 8 + 6] = hex[(v >>  4) & 0xFu];
        out_hex[i * 8 + 7] = hex[(v >>  0) & 0xFu];
    }
    out_hex[64] = '\0';
}

static int ct_hex_eq(const char actual[65], const char *expected) {
    if (!expected) return 0;
    if (strncmp(expected, "sha256:", 7) == 0) expected += 7;
    if (strlen(expected) != 64u) return 0;
    unsigned char diff = 0u;
    for (size_t i = 0; i < 64u; i++) {
        unsigned char a = (unsigned char)actual[i];
        unsigned char b = (unsigned char)tolower((unsigned char)expected[i]);
        diff |= (unsigned char)(a ^ b);
    }
    return diff == 0u;
}

/* =========================================================================
 * Error String & Status Helpers
 * ========================================================================= */

static int32_t ka_to_dev_err(int32_t ka) {
    switch (ka) {
    case KA_OK:            return KT_DEV_ERR_OK;
    case KA_E_UNAVAILABLE: return KT_DEV_ERR_UNAVAILABLE;
    case KA_E_OOM:         return KT_DEV_ERR_OOM;
    case KA_E_DTYPE:       return KT_DEV_ERR_DTYPE;
    case KA_E_OP:          return KT_DEV_ERR_OP;
    case KA_E_LOST:
    case KA_E_TIMEOUT:     return KT_DEV_ERR_LOST;
    default:               return KT_DEV_ERR_PLUGIN;
    }
}

static KtHeader *make_ker_err_str(KtCtx *c, const char *msg) {
    if (!c) return NULL;
    if (!msg || !msg[0]) msg = "device error";
    char clean[1024];
    size_t i = 0;
    for (; msg[i] && i + 1u < sizeof clean; i++) {
        unsigned char ch = (unsigned char)msg[i];
        clean[i] = (ch >= 0x20u && ch < 0x7Fu) ? (char)ch : ((ch == '\n' || ch == '\t') ? ' ' : '?');
    }
    clean[i] = '\0';
    KtStorage *s = kt_str_new(c, clean, i);
    return &s->h;
}

static int32_t fail_dev(KtCtx *c, int32_t code, const char *msg, KtHeader **out_err) {
    if (out_err) *out_err = make_ker_err_str(c, msg);
    return code;
}

/* =========================================================================
 * Built-in "reference" CPU Accelerator Implementation (Zero dlopen!)
 * ========================================================================= */

static const char REF_CAPS[] =
    "ker-reference-cpu-v1;dtypes=f64,f32,bf16,f16,i64,i32,i1;numerics=exact-oracle;acc_f16=f64;acc_bf16=f64";

typedef struct RefPoolNode {
    void               *mem;
    size_t              cap;
    struct RefPoolNode *next;
} RefPoolNode;

typedef struct RefBuf {
    _Atomic int64_t refcnt;
    _Atomic int32_t external_pins;
    KaTensorDesc    desc;
    void           *data;
    size_t          nbytes;
    size_t          alloc_bytes;
    int             in_live_list;
    struct RefBuf  *prev;
    struct RefBuf  *next;
} RefBuf;

typedef struct RefProg {
    KhloModule     *mod;
    struct RefProg *prev;
    struct RefProg *next;
} RefProg;

typedef struct RefFence {
    int              done;
    struct RefFence *prev;
    struct RefFence *next;
} RefFence;

typedef struct RefDevice {
    pthread_mutex_t mu;
    RefBuf         *live_bufs;
    RefProg        *live_progs;
    RefFence       *live_fences;
    RefPoolNode    *pool;
    KaStats         stats;
} RefDevice;

static void ref_buf_release_core(RefBuf *b) {
    if (atomic_fetch_sub_explicit(&b->refcnt, 1, memory_order_acq_rel) == 1) {
        free(b->data);
        free(b);
    }
}

static int32_t ref_device_open(const KaOpenOpts *opts, KaDevice **out_dev, char *err_buf, size_t err_cap) {
    (void)opts;
    RefDevice *d = (RefDevice *)calloc(1u, sizeof *d);
    if (!d) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "reference: oom");
        return KA_E_OOM;
    }
    pthread_mutex_init(&d->mu, NULL);
    *out_dev = (KaDevice *)d;
    return KA_OK;
}

static int32_t ref_device_abort(KaDevice *dev, uint64_t timeout_ns) {
    (void)timeout_ns;
    RefDevice *d = (RefDevice *)dev;
    if (!d) return KA_OK;
    pthread_mutex_lock(&d->mu);
    while (d->live_bufs) {
        RefBuf *b = d->live_bufs;
        d->live_bufs = b->next;
        b->in_live_list = 0; b->prev = b->next = NULL;
        if (d->stats.live_buffers > 0u) d->stats.live_buffers--;
        if (d->stats.live_bytes >= b->alloc_bytes) d->stats.live_bytes -= b->alloc_bytes;
        ref_buf_release_core(b);
    }
    while (d->live_progs) {
        RefProg *p = d->live_progs;
        d->live_progs = p->next;
        if (d->stats.live_programs > 0u) d->stats.live_programs--;
        khlo_module_free(p->mod);
        free(p);
    }
    while (d->live_fences) {
        RefFence *f = d->live_fences;
        d->live_fences = f->next;
        if (d->stats.live_fences > 0u) d->stats.live_fences--;
        free(f);
    }
    while (d->pool) {
        RefPoolNode *n = d->pool;
        d->pool = n->next;
        if (d->stats.live_bytes >= n->cap) d->stats.live_bytes -= n->cap;
        free(n->mem);
        free(n);
    }
    pthread_mutex_unlock(&d->mu);
    return KA_OK;
}

static void ref_device_close(KaDevice *dev) {
    RefDevice *d = (RefDevice *)dev;
    if (!d) return;
    (void)ref_device_abort(dev, 0u);
    pthread_mutex_destroy(&d->mu);
    free(d);
}

static int32_t ref_device_sync(KaDevice *dev, uint64_t timeout_ns) {
    (void)dev; (void)timeout_ns;
    return KA_OK;
}

static int32_t ref_device_stats(KaDevice *dev, KaStats *out_stats) {
    RefDevice *d = (RefDevice *)dev;
    if (!d || !out_stats) return KA_E_PROTOCOL;
    pthread_mutex_lock(&d->mu);
    *out_stats = d->stats;
    pthread_mutex_unlock(&d->mu);
    return KA_OK;
}

static void *ref_alloc_mem(RefDevice *d, size_t nbytes, size_t *out_cap) {
    size_t want = nbytes ? nbytes : 1u;
    RefPoolNode **pp = &d->pool;
    while (*pp) {
        if ((*pp)->cap == want) {
            RefPoolNode *n = *pp;
            *pp = n->next;
            void *mem = n->mem;
            *out_cap = n->cap;
            free(n);
            d->stats.pool_reuses++;
            return mem;
        }
        pp = &(*pp)->next;
    }
    void *mem = calloc(1u, want);
    if (!mem) return NULL;
    *out_cap = want;
    d->stats.live_bytes += want;
    return mem;
}

static void ref_unlink_buf(RefDevice *d, RefBuf *b) {
    if (!b->in_live_list) return;
    if (b->prev) b->prev->next = b->next;
    else d->live_bufs = b->next;
    if (b->next) b->next->prev = b->prev;
    b->prev = b->next = NULL;
    b->in_live_list = 0;
    if (d->stats.live_buffers > 0u) d->stats.live_buffers--;
}

static int32_t ref_buf_upload(KaDevice *dev, const KaTensorDesc *desc,
                              const void *src, uint64_t nbytes, KaBuffer **out_buf) {
    RefDevice *d = (RefDevice *)dev;
    if (!d || !desc || !out_buf) return KA_E_PROTOCOL;
    KhloType kt;
    memset(&kt, 0, sizeof kt);
    kt.dtype = desc->dtype; kt.rank = desc->rank;
    for (uint32_t i = 0; i < desc->rank && i < KER_ACCEL_MAX_RANK; i++) kt.dims[i] = desc->dims[i];
    uint64_t expected = 0;
    if (!khlo_type_nbytes(&kt, &expected) || expected != nbytes) return KA_E_SHAPE;
    RefBuf *b = (RefBuf *)calloc(1u, sizeof *b);
    if (!b) return KA_E_OOM;
    pthread_mutex_lock(&d->mu);
    size_t cap = 0;
    b->data = ref_alloc_mem(d, (size_t)nbytes, &cap);
    if (!b->data) { pthread_mutex_unlock(&d->mu); free(b); return KA_E_OOM; }
    if (nbytes > 0u && src) memcpy(b->data, src, (size_t)nbytes);
    atomic_init(&b->refcnt, 1);
    atomic_init(&b->external_pins, 0);
    b->desc = *desc;
    b->desc.struct_size = (uint32_t)sizeof(KaTensorDesc);
    b->nbytes = (size_t)nbytes;
    b->alloc_bytes = cap;
    b->in_live_list = 1;
    b->next = d->live_bufs;
    if (d->live_bufs) d->live_bufs->prev = b;
    d->live_bufs = b;
    d->stats.live_buffers++;
    pthread_mutex_unlock(&d->mu);
    *out_buf = (KaBuffer *)b;
    return KA_OK;
}

static int32_t ref_buf_describe(KaBuffer *buf, KaTensorDesc *out_desc) {
    RefBuf *b = (RefBuf *)buf;
    if (!b || !out_desc) return KA_E_PROTOCOL;
    *out_desc = b->desc;
    return KA_OK;
}

static int32_t ref_buf_download(KaDevice *dev, KaBuffer *buf, void *dst, uint64_t nbytes) {
    (void)dev;
    RefBuf *b = (RefBuf *)buf;
    if (!b) return KA_E_PROTOCOL;
    if (nbytes != (uint64_t)b->nbytes) return KA_E_SHAPE;
    if (nbytes > 0u) {
        if (!dst) return KA_E_PROTOCOL;
        memcpy(dst, b->data, (size_t)nbytes);
    }
    return KA_OK;
}

static void ref_buf_release(KaDevice *dev, KaBuffer *buf) {
    RefDevice *d = (RefDevice *)dev;
    RefBuf *b = (RefBuf *)buf;
    if (!d || !b) return;
    pthread_mutex_lock(&d->mu);
    if (b->in_live_list) {
        ref_unlink_buf(d, b);
        if (d->stats.live_bytes >= b->alloc_bytes) d->stats.live_bytes -= b->alloc_bytes;
    }
    pthread_mutex_unlock(&d->mu);
    ref_buf_release_core(b);
}

static int32_t ref_prog_compile(KaDevice *dev, const char *mlir_utf8, uint64_t mlir_len,
                                const KaCompileOpts *opts, KaProgram **out_prog,
                                char *err_buf, size_t err_cap) {
    RefDevice *d = (RefDevice *)dev;
    if (!d || !mlir_utf8 || !out_prog) return KA_E_PROTOCOL;
    KhloModule *mod = NULL;
    if (khlo_parse_module(mlir_utf8, (size_t)mlir_len, &mod, err_buf, err_cap) != 0) {
        return KA_E_COMPILE;
    }
    if (opts && (mod->entry.n_args != opts->n_inputs || mod->entry.n_rets != opts->n_outputs)) {
        khlo_module_free(mod);
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "reference: arity mismatch");
        return KA_E_COMPILE;
    }
    RefProg *p = (RefProg *)calloc(1u, sizeof *p);
    if (!p) { khlo_module_free(mod); return KA_E_OOM; }
    p->mod = mod;
    pthread_mutex_lock(&d->mu);
    p->next = d->live_progs;
    if (d->live_progs) d->live_progs->prev = p;
    d->live_progs = p;
    d->stats.live_programs++;
    pthread_mutex_unlock(&d->mu);
    *out_prog = (KaProgram *)p;
    return KA_OK;
}

static void ref_prog_release(KaDevice *dev, KaProgram *prog) {
    RefDevice *d = (RefDevice *)dev;
    RefProg *p = (RefProg *)prog;
    if (!d || !p) return;
    pthread_mutex_lock(&d->mu);
    if (p->prev) p->prev->next = p->next;
    else d->live_progs = p->next;
    if (p->next) p->next->prev = p->prev;
    if (d->stats.live_programs > 0u) d->stats.live_programs--;
    pthread_mutex_unlock(&d->mu);
    khlo_module_free(p->mod);
    free(p);
}

static int32_t ref_execute(KaDevice *dev, KaProgram *prog,
                           KaBuffer *const *inputs, const uint8_t *donate_flags, uint32_t n_inputs,
                           KaBuffer **outputs, uint32_t n_outputs,
                           KaFence **out_fence, char *err_buf, size_t err_cap) {
    RefDevice *d = (RefDevice *)dev;
    RefProg *p = (RefProg *)prog;
    if (!d || !p || !out_fence) return KA_E_PROTOCOL;
    KhloBufView *in_views = n_inputs ? (KhloBufView *)calloc(n_inputs, sizeof *in_views) : NULL;
    KhloBufMut *out_muts = n_outputs ? (KhloBufMut *)calloc(n_outputs, sizeof *out_muts) : NULL;
    if ((n_inputs && !in_views) || (n_outputs && !out_muts)) {
        free(in_views); free(out_muts); return KA_E_OOM;
    }
    for (uint32_t i = 0; i < n_inputs; i++) {
        RefBuf *ib = (RefBuf *)inputs[i];
        if (!ib) { free(in_views); free(out_muts); return KA_E_PROTOCOL; }
        in_views[i].data = ib->data;
        in_views[i].nbytes = ib->nbytes;
        in_views[i].type.dtype = ib->desc.dtype;
        in_views[i].type.rank = ib->desc.rank;
        memcpy(in_views[i].type.dims, ib->desc.dims, sizeof ib->desc.dims);
    }

    /* Pre-allocate output buffers from pool */
    size_t *out_caps = n_outputs ? (size_t *)calloc(n_outputs, sizeof *out_caps) : NULL;
    if (n_outputs && !out_caps) { free(in_views); free(out_muts); return KA_E_OOM; }
    pthread_mutex_lock(&d->mu);
    int alloc_ok = 1;
    for (uint32_t i = 0; i < n_outputs; i++) {
        uint32_t rid = p->mod->entry.ret_ids[i];
        uint64_t nb = 0;
        (void)khlo_type_nbytes(&p->mod->values[rid], &nb);
        out_muts[i].nbytes = (size_t)nb;
        out_muts[i].data = ref_alloc_mem(d, (size_t)nb, &out_caps[i]);
        if (!out_muts[i].data) { alloc_ok = 0; break; }
    }
    pthread_mutex_unlock(&d->mu);
    if (!alloc_ok) {
        pthread_mutex_lock(&d->mu);
        for (uint32_t i = 0; i < n_outputs; i++) {
            if (out_muts[i].data) {
                if (d->stats.live_bytes >= out_caps[i]) d->stats.live_bytes -= out_caps[i];
                free(out_muts[i].data);
            }
        }
        pthread_mutex_unlock(&d->mu);
        free(out_caps); free(in_views); free(out_muts);
        return KA_E_OOM;
    }

    int32_t rc = khlo_eval_module(p->mod, in_views, n_inputs, out_muts, n_outputs, err_buf, err_cap);
    free(in_views);
    if (rc != KA_OK) {
        pthread_mutex_lock(&d->mu);
        for (uint32_t i = 0; i < n_outputs; i++) {
            if (d->stats.live_bytes >= out_caps[i]) d->stats.live_bytes -= out_caps[i];
            free(out_muts[i].data);
        }
        pthread_mutex_unlock(&d->mu);
        free(out_caps); free(out_muts);
        return rc;
    }

    RefFence *f = (RefFence *)calloc(1u, sizeof *f);
    if (!f) {
        pthread_mutex_lock(&d->mu);
        for (uint32_t i = 0; i < n_outputs; i++) {
            if (d->stats.live_bytes >= out_caps[i]) d->stats.live_bytes -= out_caps[i];
            free(out_muts[i].data);
        }
        pthread_mutex_unlock(&d->mu);
        free(out_caps); free(out_muts);
        return KA_E_OOM;
    }

    pthread_mutex_lock(&d->mu);
    /* Wrap outputs */
    for (uint32_t i = 0; i < n_outputs; i++) {
        RefBuf *ob = (RefBuf *)calloc(1u, sizeof *ob);
        if (!ob) {
            for (uint32_t j = 0; j < i; j++) {
                RefBuf *prev_ob = (RefBuf *)outputs[j];
                ref_unlink_buf(d, prev_ob);
                if (d->stats.live_bytes >= prev_ob->alloc_bytes) d->stats.live_bytes -= prev_ob->alloc_bytes;
                ref_buf_release_core(prev_ob);
            }
            for (uint32_t j = i; j < n_outputs; j++) {
                if (d->stats.live_bytes >= out_caps[j]) d->stats.live_bytes -= out_caps[j];
                free(out_muts[j].data);
            }
            pthread_mutex_unlock(&d->mu);
            free(f); free(out_caps); free(out_muts);
            return KA_E_OOM;
        }
        atomic_init(&ob->refcnt, 1);
        atomic_init(&ob->external_pins, 0);
        ob->desc.struct_size = (uint32_t)sizeof(KaTensorDesc);
        ob->desc.dtype = out_muts[i].type.dtype;
        ob->desc.rank = out_muts[i].type.rank;
        memcpy(ob->desc.dims, out_muts[i].type.dims, sizeof ob->desc.dims);
        ob->data = out_muts[i].data;
        ob->nbytes = out_muts[i].nbytes;
        ob->alloc_bytes = out_caps[i];
        ob->in_live_list = 1;
        ob->next = d->live_bufs;
        if (d->live_bufs) d->live_bufs->prev = ob;
        d->live_bufs = ob;
        d->stats.live_buffers++;
        outputs[i] = (KaBuffer *)ob;
    }

    /* Consume donated inputs into pool */
    if (donate_flags) {
        for (uint32_t i = 0; i < n_inputs; i++) {
            if (donate_flags[i]) {
                RefBuf *ib = (RefBuf *)inputs[i];
                ref_unlink_buf(d, ib);
                d->stats.donations_hit++;
                if (atomic_load(&ib->external_pins) == 0 && atomic_load(&ib->refcnt) == 1) {
                    RefPoolNode *pn = (RefPoolNode *)malloc(sizeof *pn);
                    if (pn) {
                        pn->mem = ib->data;
                        pn->cap = ib->alloc_bytes;
                        pn->next = d->pool;
                        d->pool = pn;
                        ib->data = NULL;
                    } else {
                        if (d->stats.live_bytes >= ib->alloc_bytes) d->stats.live_bytes -= ib->alloc_bytes;
                    }
                } else {
                    if (d->stats.live_bytes >= ib->alloc_bytes) d->stats.live_bytes -= ib->alloc_bytes;
                }
                ref_buf_release_core(ib);
            }
        }
    }

    f->done = 1;
    f->next = d->live_fences;
    if (d->live_fences) d->live_fences->prev = f;
    d->live_fences = f;
    d->stats.live_fences++;
    d->stats.submissions++;
    pthread_mutex_unlock(&d->mu);

    free(out_caps);
    free(out_muts);
    *out_fence = (KaFence *)f;
    return KA_OK;
}

static int32_t ref_fence_wait(KaDevice *dev, KaFence *fence, uint64_t timeout_ns) {
    (void)dev; (void)fence; (void)timeout_ns;
    return KA_OK;
}

static void ref_fence_release(KaDevice *dev, KaFence *fence) {
    RefDevice *d = (RefDevice *)dev;
    RefFence *f = (RefFence *)fence;
    if (!d || !f) return;
    pthread_mutex_lock(&d->mu);
    if (f->prev) f->prev->next = f->next;
    else d->live_fences = f->next;
    if (f->next) f->next->prev = f->prev;
    if (d->stats.live_fences > 0u) d->stats.live_fences--;
    pthread_mutex_unlock(&d->mu);
    free(f);
}

static uint32_t dltype_to_ka(DLDataType dt) {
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

static DLDataType ka_to_dltype(uint32_t dtype) {
    switch (dtype) {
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

typedef struct {
    DLManagedTensorVersioned dlm;
    int64_t                  shape[KER_ACCEL_MAX_RANK];
    int64_t                  strides[KER_ACCEL_MAX_RANK];
    RefBuf                  *pinned_buf; /* non-NULL for force_copy == 0 */
    void                    *copied_mem; /* non-NULL for force_copy != 0 */
} RefDlpackExport;

static void ref_dlpack_deleter(DLManagedTensorVersioned *self) {
    if (!self) return;
    RefDlpackExport *e = (RefDlpackExport *)self->manager_ctx;
    if (!e) return;
    if (e->pinned_buf) {
        atomic_fetch_sub_explicit(&e->pinned_buf->external_pins, 1, memory_order_acq_rel);
        ref_buf_release_core(e->pinned_buf);
    }
    free(e->copied_mem);
    free(e);
}

static void consume_dlpack_once(DLManagedTensorVersioned *src) {
    if (src && src->deleter) {
        void (*del)(DLManagedTensorVersioned *) = src->deleter;
        src->deleter = NULL;
        del(src);
    }
}

static int dlpack_cpu_validate_bounds(const DLTensor *dl, uint64_t numel, uint64_t nbytes,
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

static int32_t ref_dlpack_import_copy_bounded(KaDevice *dev, DLManagedTensorVersioned *src,
                                              uint64_t backing_bytes, KaBuffer **out_buf) {
    if (!dev || !src || !out_buf) { consume_dlpack_once(src); return KA_E_PROTOCOL; }
    if (src->version.major != DLPACK_MAJOR_VERSION) { consume_dlpack_once(src); return KA_E_ABI; }
    const DLTensor *dl = &src->dl_tensor;
    if (dl->device.device_type != kDLCPU || dl->device.device_id != 0) { consume_dlpack_once(src); return KA_E_UNAVAILABLE; }
    uint32_t dtype = dltype_to_ka(dl->dtype);
    if (dtype == 0u) { consume_dlpack_once(src); return KA_E_DTYPE; }
    if (dl->ndim < 0 || dl->ndim > (int32_t)KER_ACCEL_MAX_RANK) { consume_dlpack_once(src); return KA_E_SHAPE; }
    if (dl->ndim > 0 && !dl->shape) { consume_dlpack_once(src); return KA_E_SHAPE; }

    KaTensorDesc desc;
    memset(&desc, 0, sizeof desc);
    desc.struct_size = (uint32_t)sizeof desc;
    desc.dtype = dtype;
    desc.rank = (uint32_t)dl->ndim;
    KhloType kt;
    memset(&kt, 0, sizeof kt);
    kt.dtype = dtype; kt.rank = (uint32_t)dl->ndim;
    for (int32_t i = 0; i < dl->ndim; i++) {
        if (dl->shape[i] < 0) { consume_dlpack_once(src); return KA_E_SHAPE; }
        desc.dims[i] = dl->shape[i];
        kt.dims[i] = dl->shape[i];
    }
    uint64_t numel = 0, nbytes = 0;
    if (!khlo_type_numel(&kt, &numel) || !khlo_type_nbytes(&kt, &nbytes)) {
        consume_dlpack_once(src); return KA_E_SHAPE;
    }
    size_t esz = khlo_dtype_size(dtype);
    if (!dlpack_cpu_validate_bounds(dl, numel, nbytes, esz, backing_bytes)) {
        consume_dlpack_once(src); return KA_E_SHAPE;
    }

    uint8_t *flat = (nbytes > 0u) ? (uint8_t *)malloc((size_t)nbytes) : NULL;
    if (nbytes > 0u && !flat) { consume_dlpack_once(src); return KA_E_OOM; }

    if (nbytes > 0u) {
        const uint8_t *base = (const uint8_t *)dl->data + (size_t)dl->byte_offset;
        if (!dl->strides) {
            memcpy(flat, base, (size_t)nbytes);
        } else {
            uint64_t coords[KER_ACCEL_MAX_RANK];
            for (uint64_t i = 0; i < numel; i++) {
                unravel_index(i, &kt, coords);
                uint64_t elem_off = 0u;
                for (uint32_t d = 0; d < kt.rank; d++) elem_off += coords[d] * (uint64_t)dl->strides[d];
                memcpy(flat + (size_t)(i * (uint64_t)esz), base + (size_t)(elem_off * (uint64_t)esz), esz);
            }
        }
    }
    int32_t rc = ref_buf_upload(dev, &desc, flat, nbytes, out_buf);
    free(flat);
    consume_dlpack_once(src);
    return rc;
}

static int32_t ref_dlpack_import_copy(KaDevice *dev, DLManagedTensorVersioned *src, KaBuffer **out_buf) {
    (void)dev;
    (void)out_buf;
    /* Raw kDLCPU DLManagedTensorVersioned carries no OS-verified backing extent;
     * callers MUST supply a verified backing byte count via dlpack_import_copy_bounded. */
    consume_dlpack_once(src);
    return KA_E_PROTOCOL;
}

static int32_t ref_dlpack_export(KaDevice *dev, KaBuffer *buf, int force_copy,
                                 DLManagedTensorVersioned **out_dlm) {
    (void)dev;
    RefBuf *b = (RefBuf *)buf;
    if (!b || !out_dlm) return KA_E_PROTOCOL;
    RefDlpackExport *e = (RefDlpackExport *)calloc(1u, sizeof *e);
    if (!e) return KA_E_OOM;
    e->dlm.version.major = DLPACK_MAJOR_VERSION;
    e->dlm.version.minor = DLPACK_MINOR_VERSION;
    e->dlm.manager_ctx = e;
    e->dlm.deleter = ref_dlpack_deleter;
    e->dlm.dl_tensor.device.device_type = kDLCPU;
    e->dlm.dl_tensor.device.device_id = 0;
    e->dlm.dl_tensor.ndim = (int32_t)b->desc.rank;
    e->dlm.dl_tensor.dtype = ka_to_dltype(b->desc.dtype);
    e->dlm.dl_tensor.byte_offset = 0u;
    int64_t st = 1;
    for (uint32_t i = b->desc.rank; i > 0u; i--) {
        e->shape[i - 1u] = b->desc.dims[i - 1u];
        e->strides[i - 1u] = st;
        st *= b->desc.dims[i - 1u];
    }
    e->dlm.dl_tensor.shape = (b->desc.rank > 0u) ? e->shape : NULL;
    e->dlm.dl_tensor.strides = (b->desc.rank > 0u) ? e->strides : NULL;
    if (force_copy) {
        e->dlm.flags = DLPACK_FLAG_BITMASK_IS_COPIED;
        if (b->nbytes > 0u) {
            e->copied_mem = malloc(b->nbytes);
            if (!e->copied_mem) { free(e); return KA_E_OOM; }
            memcpy(e->copied_mem, b->data, b->nbytes);
        }
        e->dlm.dl_tensor.data = e->copied_mem;
    } else {
        e->dlm.flags = DLPACK_FLAG_BITMASK_READ_ONLY;
        atomic_fetch_add_explicit(&b->refcnt, 1, memory_order_acq_rel);
        atomic_fetch_add_explicit(&b->external_pins, 1, memory_order_acq_rel);
        e->pinned_buf = b;
        e->dlm.dl_tensor.data = b->data;
    }
    *out_dlm = &e->dlm;
    return KA_OK;
}

static void fill_reference_vtable(KerAccelV1 *vt) {
    memset(vt, 0, sizeof *vt);
    vt->magic              = KER_ACCEL_MAGIC;
    vt->abi_major          = KER_ACCEL_ABI_MAJOR;
    vt->abi_minor          = KER_ACCEL_ABI_MINOR;
    vt->struct_size        = (uint32_t)sizeof(KerAccelV1);
    vt->caps               = REF_CAPS;
    vt->device_open        = ref_device_open;
    vt->device_close       = ref_device_close;
    vt->device_abort       = ref_device_abort;
    vt->device_sync        = ref_device_sync;
    vt->device_stats       = ref_device_stats;
    vt->buf_upload         = ref_buf_upload;
    vt->buf_describe       = ref_buf_describe;
    vt->buf_download       = ref_buf_download;
    vt->buf_release        = ref_buf_release;
    vt->prog_compile       = ref_prog_compile;
    vt->prog_release       = ref_prog_release;
    vt->execute            = ref_execute;
    vt->fence_wait         = ref_fence_wait;
    vt->fence_release      = ref_fence_release;
    vt->dlpack_import_copy         = ref_dlpack_import_copy;
    vt->dlpack_export              = ref_dlpack_export;
    vt->dlpack_import_copy_bounded = ref_dlpack_import_copy_bounded;
}

/* =========================================================================
 * Verified In-Place dlopen Loader (Cross-Platform macOS + Linux)
 * ========================================================================= */

static int check_dir_mode_and_owner(const struct stat *st, uid_t euid) {
    if (st->st_uid != 0u && st->st_uid != euid) return 0;
    if ((st->st_mode & 0022u) == 0u) return 1;
    /* Allow root-owned sticky temp directories such as /tmp and /private/tmp (01777). */
    if (S_ISDIR(st->st_mode) && st->st_uid == 0u && (st->st_mode & S_ISVTX) != 0u) return 1;
    return 0;
}

static int check_file_mode_and_owner(const struct stat *st, uid_t euid) {
    if (!S_ISREG(st->st_mode)) return 0;
    if (st->st_uid != 0u && st->st_uid != euid) return 0;
    if ((st->st_mode & 0022u) != 0u) return 0;
    return 1;
}

/* On macOS, /tmp, /var, and /etc are root-owned system symlinks to private/{tmp,var,etc}.
 * Canonicalize ONLY those three top-level macOS system symlinks before enforcing O_NOFOLLOW
 * on every component of the resolved path. */
/* H1: Process-wide digest-keyed dlopen cache (mutex-protected, dynamic growth >= 64).
 * Every device::open still opens the pinned path with O_NOFOLLOW, validates owner/mode,
 * and streams SHA-256 from the held fd; cache hits reuse the verified mapping with zero
 * temp files, zero extra dlopen mappings, and flat RSS across repeated opens. */
typedef struct {
    char  sha256_hex[65];
    char *sym_name;
    void *dl_handle;
    void *sym_ptr;
} KtDlCacheEntry;

static pthread_mutex_t g_dlcache_mu = PTHREAD_MUTEX_INITIALIZER;
static KtDlCacheEntry *g_dlcache = NULL;
static size_t          g_dlcache_len = 0u;
static size_t          g_dlcache_cap = 0u;

static int normalize_sha256_pin(const char *expected, char out_hex[65]) {
    if (!expected) return 0;
    if (strncmp(expected, "sha256:", 7) == 0) expected += 7;
    if (strlen(expected) != 64u) return 0;
    for (size_t i = 0; i < 64u; i++) {
        unsigned char ch = (unsigned char)expected[i];
        if (!isxdigit(ch)) return 0;
        out_hex[i] = (char)tolower(ch);
    }
    out_hex[64] = '\0';
    return 1;
}

/* Caller holds g_dlcache_mu. */
static void *dlcache_find_sym_locked(const char sha_hex[65], const char *sym_name) {
    for (size_t i = 0; i < g_dlcache_len; i++) {
        if (strcmp(g_dlcache[i].sha256_hex, sha_hex) == 0 &&
            strcmp(g_dlcache[i].sym_name, sym_name) == 0) {
            return g_dlcache[i].sym_ptr;
        }
    }
    return NULL;
}

/* Caller holds g_dlcache_mu. */
static void *dlcache_find_handle_locked(const char sha_hex[65]) {
    for (size_t i = 0; i < g_dlcache_len; i++) {
        if (strcmp(g_dlcache[i].sha256_hex, sha_hex) == 0) {
            return g_dlcache[i].dl_handle;
        }
    }
    return NULL;
}

/* Caller holds g_dlcache_mu. */
static void dlcache_insert_locked(const char sha_hex[65], const char *sym_name,
                                  void *dl_handle, void *sym_ptr) {
    if (dlcache_find_sym_locked(sha_hex, sym_name) != NULL) return;
    if (g_dlcache_len == g_dlcache_cap) {
        size_t ncap = g_dlcache_cap ? (g_dlcache_cap * 2u) : 64u;
        KtDlCacheEntry *narr = (KtDlCacheEntry *)realloc(g_dlcache, ncap * sizeof *narr);
        if (!narr) return;
        g_dlcache = narr;
        g_dlcache_cap = ncap;
    }
    size_t slen = strlen(sym_name) + 1u;
    char *sname = (char *)malloc(slen);
    if (!sname) return;
    memcpy(sname, sym_name, slen);
    memcpy(g_dlcache[g_dlcache_len].sha256_hex, sha_hex, 65u);
    g_dlcache[g_dlcache_len].sym_name = sname;
    g_dlcache[g_dlcache_len].dl_handle = dl_handle;
    g_dlcache[g_dlcache_len].sym_ptr = sym_ptr;
    g_dlcache_len++;
}

static int canonicalize_macos_root_prefix(const char *path, char *out, size_t out_cap) {
#if defined(__APPLE__)
    static const struct { const char *dir; size_t dlen; const char *target; const char *repl; } syslinks[3] = {
        { "/tmp", 4u, "private/tmp", "/private/tmp" },
        { "/var", 4u, "private/var", "/private/var" },
        { "/etc", 4u, "private/etc", "/private/etc" }
    };
    for (int i = 0; i < 3; i++) {
        if (strncmp(path, syslinks[i].dir, syslinks[i].dlen) == 0 &&
            (path[syslinks[i].dlen] == '/' || path[syslinks[i].dlen] == '\0')) {
            struct stat lst;
            if (lstat(syslinks[i].dir, &lst) == 0 && S_ISLNK(lst.st_mode) && lst.st_uid == 0u) {
                char linkbuf[64];
                ssize_t n = readlink(syslinks[i].dir, linkbuf, sizeof(linkbuf) - 1u);
                if (n > 0) {
                    linkbuf[n] = '\0';
                    if (strcmp(linkbuf, syslinks[i].target) == 0) {
                        int w = snprintf(out, out_cap, "%s%s", syslinks[i].repl, path + syslinks[i].dlen);
                        return (w > 0 && (size_t)w < out_cap);
                    }
                }
            }
        }
    }
#endif
    int w = snprintf(out, out_cap, "%s", path);
    return (w > 0 && (size_t)w < out_cap);
}

/* Verify that candidate directory path is absolute, contains zero symlinks, and
 * every component satisfies check_dir_mode_and_owner (root/euid, non-writable or sticky). */
static int verify_safe_dir_path(const char *raw, char *out_canon, size_t out_cap, uid_t euid, int dir_flags) {
    if (!raw || raw[0] != '/') return 0;
    char trimmed[PATH_MAX];
    size_t rlen = strlen(raw);
    while (rlen > 1u && raw[rlen - 1u] == '/') rlen--;
    if (rlen == 0u || rlen >= sizeof trimmed) return 0;
    memcpy(trimmed, raw, rlen);
    trimmed[rlen] = '\0';

    char canon[PATH_MAX];
    if (!canonicalize_macos_root_prefix(trimmed, canon, sizeof canon)) return 0;
    size_t clen_all = strlen(canon);
    if (clen_all == 0u || clen_all >= out_cap) return 0;

    int cur_fd = open("/", dir_flags);
    if (cur_fd < 0) return 0;
    struct stat st_root;
    if (fstat(cur_fd, &st_root) != 0 || !check_dir_mode_and_owner(&st_root, euid)) {
        close(cur_fd);
        return 0;
    }

    const char *p = canon + 1;
    while (*p) {
        while (*p == '/') p++;
        if (!*p) break;
        const char *slash = strchr(p, '/');
        size_t clen = slash ? (size_t)(slash - p) : strlen(p);
        if (clen == 0u || clen >= NAME_MAX) { close(cur_fd); return 0; }
        char comp[NAME_MAX + 1];
        memcpy(comp, p, clen);
        comp[clen] = '\0';
        if (strcmp(comp, ".") == 0 || strcmp(comp, "..") == 0) { close(cur_fd); return 0; }

        int next_fd = openat(cur_fd, comp, dir_flags | O_NOFOLLOW);
        if (next_fd < 0) { close(cur_fd); return 0; }
        struct stat st_dir;
        if (fstat(next_fd, &st_dir) != 0 || !S_ISDIR(st_dir.st_mode) ||
            !check_dir_mode_and_owner(&st_dir, euid)) {
            close(next_fd);
            close(cur_fd);
            return 0;
        }
        close(cur_fd);
        cur_fd = next_fd;
        if (!slash) break;
        p = slash + 1;
    }
    close(cur_fd);
    memcpy(out_canon, canon, clen_all + 1u);
    return 1;
}

static int32_t verify_and_optionally_dlopen(const char *path, const char *expected_sha256,
                                            const char *sym_name, void **out_sym,
                                            char *err_buf, size_t err_cap) {
    if (out_sym) *out_sym = NULL;
    if (!path || path[0] != '/') {
        snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_PROTOCOL: plugin path must be absolute");
        return KT_DEV_ERR_PLUGIN;
    }
    if (!expected_sha256 || !expected_sha256[0]) {
        snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_UNPINNED: missing SHA-256 digest pin");
        return KT_DEV_ERR_PLUGIN;
    }
    char canon[PATH_MAX];
    if (!canonicalize_macos_root_prefix(path, canon, sizeof canon)) {
        snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_PROTOCOL: path too long");
        return KT_DEV_ERR_PLUGIN;
    }

    uid_t euid = geteuid();
#if defined(O_SEARCH)
    const int dir_flags = O_SEARCH | O_DIRECTORY | O_CLOEXEC;
#elif defined(O_PATH)
    const int dir_flags = O_PATH | O_DIRECTORY | O_CLOEXEC;
#else
    const int dir_flags = O_RDONLY | O_DIRECTORY | O_CLOEXEC;
#endif
    int cur_fd = open("/", dir_flags);
    if (cur_fd < 0) {
        snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_UNAVAILABLE: cannot open root dir");
        return KT_DEV_ERR_UNAVAILABLE;
    }
    struct stat st_root;
    if (fstat(cur_fd, &st_root) != 0 || !check_dir_mode_and_owner(&st_root, euid)) {
        close(cur_fd);
        snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_MUTABLE: root directory unsafe");
        return KT_DEV_ERR_PLUGIN;
    }

    const char *p = canon + 1;
    int file_fd = -1;
    struct stat st_file;
    memset(&st_file, 0, sizeof st_file);

    while (*p) {
        while (*p == '/') p++;
        if (!*p) break;
        const char *slash = strchr(p, '/');
        int is_last = (slash == NULL);
        size_t clen = is_last ? strlen(p) : (size_t)(slash - p);
        if (clen == 0u || clen >= NAME_MAX) {
            close(cur_fd);
            snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_PROTOCOL: invalid path component");
            return KT_DEV_ERR_PLUGIN;
        }
        char comp[NAME_MAX + 1];
        memcpy(comp, p, clen);
        comp[clen] = '\0';
        if (strcmp(comp, ".") == 0 || strcmp(comp, "..") == 0) {
            close(cur_fd);
            snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_PROTOCOL: relative path component rejected");
            return KT_DEV_ERR_PLUGIN;
        }

        if (!is_last) {
            int next_fd = openat(cur_fd, comp, dir_flags | O_NOFOLLOW);
            if (next_fd < 0) {
                int saved = errno;
                struct stat lst;
                int is_lnk = (saved == ELOOP) ||
                             (fstatat(cur_fd, comp, &lst, AT_SYMLINK_NOFOLLOW) == 0 && S_ISLNK(lst.st_mode));
                close(cur_fd);
                if (is_lnk) {
                    snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_SYMLINK: symlink directory '%s' rejected", comp);
                    return KT_DEV_ERR_PLUGIN;
                }
                snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_UNAVAILABLE: cannot open directory '%s' (errno=%d)", comp, saved);
                return KT_DEV_ERR_UNAVAILABLE;
            }
            struct stat st_dir;
            if (fstat(next_fd, &st_dir) != 0 || !check_dir_mode_and_owner(&st_dir, euid)) {
                close(next_fd);
                close(cur_fd);
                snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_MUTABLE: directory '%s' is writable or untrusted owner", comp);
                return KT_DEV_ERR_PLUGIN;
            }
            close(cur_fd);
            cur_fd = next_fd;
            p = slash + 1;
        } else {
            file_fd = openat(cur_fd, comp, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
            if (file_fd < 0) {
                int saved = errno;
                struct stat lst;
                int is_lnk = (saved == ELOOP) ||
                             (fstatat(cur_fd, comp, &lst, AT_SYMLINK_NOFOLLOW) == 0 && S_ISLNK(lst.st_mode));
                close(cur_fd);
                if (is_lnk) {
                    snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_SYMLINK: plugin file '%s' is a symlink", comp);
                    return KT_DEV_ERR_PLUGIN;
                }
                snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_UNAVAILABLE: cannot open plugin '%s' (errno=%d)", comp, saved);
                return KT_DEV_ERR_UNAVAILABLE;
            }
            close(cur_fd);
            cur_fd = -1;
            if (fstat(file_fd, &st_file) != 0) {
                close(file_fd);
                snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_UNAVAILABLE: fstat failed");
                return KT_DEV_ERR_UNAVAILABLE;
            }
            if (!check_file_mode_and_owner(&st_file, euid)) {
                close(file_fd);
                snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_MUTABLE: plugin file '%s' is group/world writable or untrusted owner", comp);
                return KT_DEV_ERR_PLUGIN;
            }
            break;
        }
    }

    if (cur_fd >= 0) close(cur_fd);
    if (file_fd < 0) {
        snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_PROTOCOL: path ended at directory");
        return KT_DEV_ERR_PLUGIN;
    }

    /* Check if the expected digest+symbol is already cached (only to avoid buffering
     * the plugin image in RAM on cache hits; we STILL hash every byte from file_fd!). */
    int want_buffer = 0;
    if (sym_name) {
        char exp_norm[65];
        int already_cached = 0;
        if (normalize_sha256_pin(expected_sha256, exp_norm)) {
            pthread_mutex_lock(&g_dlcache_mu);
            already_cached = (dlcache_find_sym_locked(exp_norm, sym_name) != NULL);
            pthread_mutex_unlock(&g_dlcache_mu);
        }
        want_buffer = !already_cached;
    }

    /* Stream SHA-256 directly from the held open fd (and buffer bytes on cache miss
     * so we load ONLY a private 0700 verified copy — zero TOCTOU window!). */
    const size_t max_plugin_bytes = (size_t)256u * 1024u * 1024u;
    uint8_t *img = NULL;
    size_t img_len = 0u, img_cap = 0u;
    if (want_buffer) {
        size_t init_cap = (st_file.st_size > 0 && (uint64_t)st_file.st_size <= max_plugin_bytes)
                          ? (size_t)st_file.st_size : 65536u;
        img = (uint8_t *)malloc(init_cap ? init_cap : 1u);
        if (!img) {
            close(file_fd);
            snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_OOM: cannot buffer plugin image");
            return KT_DEV_ERR_OOM;
        }
        img_cap = init_cap;
    }

    KtSha256 sha;
    sha256_init(&sha);
    uint8_t rbuf[8192];
    for (;;) {
        ssize_t n = read(file_fd, rbuf, sizeof rbuf);
        if (n < 0) {
            if (errno == EINTR) continue;
            free(img);
            close(file_fd);
            snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_UNAVAILABLE: failed reading plugin bytes");
            return KT_DEV_ERR_UNAVAILABLE;
        }
        if (n == 0) break;
        size_t nu = (size_t)n;
        sha256_update(&sha, rbuf, nu);
        if (want_buffer) {
            if (nu > max_plugin_bytes - img_len) {
                free(img);
                close(file_fd);
                snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_PROTOCOL: plugin image exceeds 256 MiB limit");
                return KT_DEV_ERR_PLUGIN;
            }
            if (img_len + nu > img_cap) {
                size_t new_cap = img_cap ? img_cap * 2u : 65536u;
                while (new_cap < img_len + nu) new_cap = (new_cap <= max_plugin_bytes / 2u) ? (new_cap * 2u) : max_plugin_bytes;
                uint8_t *ni = (uint8_t *)realloc(img, new_cap);
                if (!ni) {
                    free(img);
                    close(file_fd);
                    snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_OOM: cannot grow plugin image buffer");
                    return KT_DEV_ERR_OOM;
                }
                img = ni;
                img_cap = new_cap;
            }
            memcpy(img + img_len, rbuf, nu);
            img_len += nu;
        }
    }
    close(file_fd);

    char actual_hex[65];
    sha256_final_hex(&sha, actual_hex);

    if (!ct_hex_eq(actual_hex, expected_sha256)) {
        free(img);
        snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_DIGEST_MISMATCH: expected %s got %s",
                 expected_sha256, actual_hex);
        return KT_DEV_ERR_PLUGIN;
    }

    if (!sym_name) {
        free(img);
        return KT_DEV_ERR_OK;
    }

    /* Check process-wide digest cache under mutex (also serializes cold-miss dlopen/dlerror). */
    pthread_mutex_lock(&g_dlcache_mu);
    void *cached_sym = dlcache_find_sym_locked(actual_hex, sym_name);
    if (cached_sym) {
        pthread_mutex_unlock(&g_dlcache_mu);
        free(img);
        if (out_sym) *out_sym = cached_sym;
        return KT_DEV_ERR_OK;
    }

    /* If this exact digest was already dlopen'd for another symbol, reuse its handle. */
    void *existing_handle = dlcache_find_handle_locked(actual_hex);
    if (existing_handle) {
        void *sym = dlsym(existing_handle, sym_name);
        if (!sym) {
            const char *dle = dlerror();
            pthread_mutex_unlock(&g_dlcache_mu);
            free(img);
            snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_PROTOCOL: missing symbol '%s': %.500s",
                     sym_name, dle ? dle : "not found");
            return KT_DEV_ERR_PLUGIN;
        }
        dlcache_insert_locked(actual_hex, sym_name, existing_handle, sym);
        pthread_mutex_unlock(&g_dlcache_mu);
        free(img);
        if (out_sym) *out_sym = sym;
        return KT_DEV_ERR_OK;
    }

    /* Cache miss: write verified bytes into a fresh private 0700 directory (respecting a
     * verified non-symlink TMPDIR with fallback to /private/tmp or /tmp), O_CREAT|O_EXCL|O_NOFOLLOW,
     * mode 0500 (via fchmod), dlopen THAT private copy, then unlink + rmdir immediately. */
    char tmp_base[PATH_MAX - 64];
    char tmp_dir[PATH_MAX - 32];
    int mk_ok = 0;
    const char *env_tmp = getenv("TMPDIR");
    if (env_tmp && verify_safe_dir_path(env_tmp, tmp_base, sizeof tmp_base, euid, dir_flags)) {
        int dw = snprintf(tmp_dir, sizeof tmp_dir, "%s/ker_plug_XXXXXX", tmp_base);
        if (dw > 0 && (size_t)dw < sizeof tmp_dir && mkdtemp(tmp_dir) != NULL) {
            mk_ok = 1;
        }
    }
    if (!mk_ok) {
#if defined(__APPLE__)
        snprintf(tmp_dir, sizeof tmp_dir, "/private/tmp/ker_plug_XXXXXX");
#else
        snprintf(tmp_dir, sizeof tmp_dir, "/tmp/ker_plug_XXXXXX");
#endif
        if (!mkdtemp(tmp_dir)) {
            int saved = errno;
            pthread_mutex_unlock(&g_dlcache_mu);
            free(img);
            snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_UNAVAILABLE: mkdtemp failed (errno=%d)", saved);
            return KT_DEV_ERR_UNAVAILABLE;
        }
    }

    char tmp_file[PATH_MAX];
#if defined(__APPLE__)
    int tw = snprintf(tmp_file, sizeof tmp_file, "%s/plugin.dylib", tmp_dir);
#else
    int tw = snprintf(tmp_file, sizeof tmp_file, "%s/plugin.so", tmp_dir);
#endif
    if (tw <= 0 || (size_t)tw >= sizeof tmp_file) {
        (void)rmdir(tmp_dir);
        pthread_mutex_unlock(&g_dlcache_mu);
        free(img);
        snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_PROTOCOL: private temp path too long");
        return KT_DEV_ERR_PLUGIN;
    }
    int tmp_fd = open(tmp_file, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (tmp_fd < 0) {
        int saved = errno;
        (void)rmdir(tmp_dir);
        pthread_mutex_unlock(&g_dlcache_mu);
        free(img);
        snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_UNAVAILABLE: cannot create private plugin copy (errno=%d)", saved);
        return KT_DEV_ERR_UNAVAILABLE;
    }
    size_t written = 0u;
    while (written < img_len) {
        ssize_t w = write(tmp_fd, img + written, img_len - written);
        if (w < 0) {
            if (errno == EINTR) continue;
            int saved = errno;
            close(tmp_fd);
            (void)unlink(tmp_file);
            (void)rmdir(tmp_dir);
            pthread_mutex_unlock(&g_dlcache_mu);
            free(img);
            snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_UNAVAILABLE: failed writing private plugin copy (errno=%d)", saved);
            return KT_DEV_ERR_UNAVAILABLE;
        }
        written += (size_t)w;
    }
    free(img);
    img = NULL;

    if (fchmod(tmp_fd, 0500) != 0) {
        int saved = errno;
        close(tmp_fd);
        (void)unlink(tmp_file);
        (void)rmdir(tmp_dir);
        pthread_mutex_unlock(&g_dlcache_mu);
        snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_UNAVAILABLE: fchmod(0500) failed (errno=%d)", saved);
        return KT_DEV_ERR_UNAVAILABLE;
    }
    close(tmp_fd);

    /* dlopen the private verified copy; NEVER call dlclose! */
    void *handle = dlopen(tmp_file, RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        const char *dle = dlerror();
        const char *dmsg = dle ? dle : "unknown";
        if (strstr(dmsg, "@loader_path") != NULL ||
            strstr(dmsg, "@rpath") != NULL ||
            strstr(dmsg, "Library not loaded") != NULL ||
            strstr(dmsg, "cannot open shared object file") != NULL) {
            snprintf(err_buf, err_cap,
                     "E_DEVICE_PLUGIN_PROTOCOL: dlopen failed (pinned Ker plugins/providers must be self-contained with no unpinned sibling libraries; @loader_path/@rpath dependencies are not supported): %.450s",
                     dmsg);
        } else {
            snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_PROTOCOL: dlopen failed: %.600s", dmsg);
        }
        (void)unlink(tmp_file);
        (void)rmdir(tmp_dir);
        pthread_mutex_unlock(&g_dlcache_mu);
        return KT_DEV_ERR_PLUGIN;
    }
    void *sym = dlsym(handle, sym_name);
    if (!sym) {
        const char *dle = dlerror();
        snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_PROTOCOL: missing symbol '%s': %.500s",
                 sym_name, dle ? dle : "not found");
        (void)unlink(tmp_file);
        (void)rmdir(tmp_dir);
        pthread_mutex_unlock(&g_dlcache_mu);
        return KT_DEV_ERR_PLUGIN;
    }
    (void)unlink(tmp_file);
    (void)rmdir(tmp_dir);

    dlcache_insert_locked(actual_hex, sym_name, handle, sym);
    pthread_mutex_unlock(&g_dlcache_mu);

    if (out_sym) *out_sym = sym;
    return KT_DEV_ERR_OK;
}

/* =========================================================================
 * Open-Time Canaries (i64 Gather Guard + F16 n=4096 Accumulation Probe)
 * ========================================================================= */

static const char CANARY_GATHER_MLIR[] =
    "module @ker_guard_canary {\n"
    "  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<1xi64>) -> (tensor<1xf32>, tensor<i1>) {\n"
    "    %v0 = stablehlo.constant dense<0> : tensor<1xi64>\n"
    "    %v1 = stablehlo.constant dense<4> : tensor<1xi64>\n"
    "    %v2 = \"stablehlo.compare\"(%arg1, %v0) {comparison_direction = #stablehlo<comparison_direction GE>} : (tensor<1xi64>, tensor<1xi64>) -> tensor<1xi1>\n"
    "    %v3 = \"stablehlo.compare\"(%arg1, %v1) {comparison_direction = #stablehlo<comparison_direction LT>} : (tensor<1xi64>, tensor<1xi64>) -> tensor<1xi1>\n"
    "    %v4 = stablehlo.and %v2, %v3 : tensor<1xi1>\n"
    "    %v5 = stablehlo.constant dense<true> : tensor<i1>\n"
    "    %v6 = \"stablehlo.reduce\"(%v4, %v5) ({\n"
    "    ^bb0(%v7: tensor<i1>, %v8: tensor<i1>):\n"
    "      %v9 = stablehlo.and %v7, %v8 : tensor<i1>\n"
    "      stablehlo.return %v9 : tensor<i1>\n"
    "    }) {dimensions = array<i64: 0>} : (tensor<1xi1>, tensor<i1>) -> tensor<i1>\n"
    "    %v10 = \"stablehlo.gather\"(%arg0, %arg1) {dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>} : (tensor<4xf32>, tensor<1xi64>) -> tensor<1xf32>\n"
    "    return %v10, %v6 : tensor<1xf32>, tensor<i1>\n"
    "  }\n"
    "}\n";

static const char CANARY_F16_DOT_MLIR[] =
    "module @ker_f16_acc_probe {\n"
    "  func.func @main(%arg0: tensor<1x4096xf16>, %arg1: tensor<4096x1xf16>) -> (tensor<1x1xf16>) {\n"
    "    %v0 = \"stablehlo.dot_general\"(%arg0, %arg1) {dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>} : (tensor<1x4096xf16>, tensor<4096x1xf16>) -> tensor<1x1xf16>\n"
    "    return %v0 : tensor<1x1xf16>\n"
    "  }\n"
    "}\n";

static const char CANARY_F16_DOT3_MLIR[] =
    "module @ker_f16_dot3_probe {\n"
    "  func.func @main(%arg0: tensor<1x3xf16>, %arg1: tensor<3x1xf16>) -> (tensor<1x1xf16>) {\n"
    "    %v0 = \"stablehlo.dot_general\"(%arg0, %arg1) {dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>} : (tensor<1x3xf16>, tensor<3x1xf16>) -> tensor<1x1xf16>\n"
    "    return %v0 : tensor<1x1xf16>\n"
    "  }\n"
    "}\n";

static const char CANARY_F16_REDUCE_MLIR[] =
    "module @ker_f16_reduce_probe {\n"
    "  func.func @main(%arg0: tensor<4096xf16>) -> (tensor<f16>) {\n"
    "    %v0 = stablehlo.constant dense<0.0e0> : tensor<f16>\n"
    "    %v1 = \"stablehlo.reduce\"(%arg0, %v0) ({\n"
    "    ^bb0(%a: tensor<f16>, %b: tensor<f16>):\n"
    "      %c = stablehlo.add %a, %b : tensor<f16>\n"
    "      stablehlo.return %c : tensor<f16>\n"
    "    }) {dimensions = array<i64: 0>} : (tensor<4096xf16>, tensor<f16>) -> tensor<f16>\n"
    "    return %v1 : tensor<f16>\n"
    "  }\n"
    "}\n";

static int32_t run_i64_guard_canary(const KerAccelV1 *vt, KaDevice *dev, char *err_buf, size_t err_cap) {
    KaCompileOpts copts;
    memset(&copts, 0, sizeof copts);
    copts.struct_size  = (uint32_t)sizeof copts;
    copts.n_inputs     = 2u;
    copts.n_outputs    = 2u;
    copts.guard_output = 1u;

    KaProgram *prog = NULL;
    char perr[256] = {0};
    int32_t st = vt->prog_compile(dev, CANARY_GATHER_MLIR, sizeof(CANARY_GATHER_MLIR) - 1u,
                                  &copts, &prog, perr, sizeof perr);
    if (st != KA_OK || !prog) {
        snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_PROTOCOL: gather guard canary compile failed: %s", perr);
        return KT_DEV_ERR_PLUGIN;
    }

    float src_data[4] = { 10.0f, 20.0f, 30.0f, 40.0f };
    KaTensorDesc sdesc;
    memset(&sdesc, 0, sizeof sdesc);
    sdesc.struct_size = (uint32_t)sizeof sdesc;
    sdesc.dtype = KA_DTYPE_F32; sdesc.rank = 1u; sdesc.dims[0] = 4;
    KaBuffer *sbuf = NULL;
    st = vt->buf_upload(dev, &sdesc, src_data, sizeof src_data, &sbuf);
    if (st != KA_OK || !sbuf) {
        vt->prog_release(dev, prog);
        snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_PROTOCOL: gather guard canary upload failed");
        return KT_DEV_ERR_PLUGIN;
    }

    /* Test 1 valid index (2 -> expect 0x01) + all 5 invalid i64 indices (expect 0x00 each!) */
    static const struct { int64_t idx; uint8_t expect; } cases[6] = {
        { INT64_C(2),           1u },
        { INT64_C(-1),          0u },
        { INT64_C(4),           0u },
        { INT64_C(4294967296),  0u }, /*  2^32     */
        { -INT64_C(4294967296), 0u }, /* -2^32     */
        { INT64_C(4294967297),  0u }  /*  2^32 + 1 */
    };

    KaTensorDesc idesc;
    memset(&idesc, 0, sizeof idesc);
    idesc.struct_size = (uint32_t)sizeof idesc;
    idesc.dtype = KA_DTYPE_I64; idesc.rank = 1u; idesc.dims[0] = 1;

    int32_t res = KT_DEV_ERR_OK;
    for (int ci = 0; ci < 6; ci++) {
        int64_t iv = cases[ci].idx;
        KaBuffer *ibuf = NULL;
        st = vt->buf_upload(dev, &idesc, &iv, sizeof iv, &ibuf);
        if (st != KA_OK || !ibuf) {
            snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_PROTOCOL: canary index upload failed");
            res = KT_DEV_ERR_PLUGIN;
            break;
        }
        KaBuffer *ins[2] = { sbuf, ibuf };
        uint8_t don[2] = { 0u, 0u };
        KaBuffer *outs[2] = { NULL, NULL };
        KaFence *fence = NULL;
        perr[0] = '\0';
        st = vt->execute(dev, prog, ins, don, 2u, outs, 2u, &fence, perr, sizeof perr);
        if (st != KA_OK || !outs[0] || !outs[1] || !fence) {
            vt->buf_release(dev, ibuf);
            if (outs[0]) vt->buf_release(dev, outs[0]);
            if (outs[1]) vt->buf_release(dev, outs[1]);
            if (fence) vt->fence_release(dev, fence);
            snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_PROTOCOL: gather guard canary execute failed: %s", perr);
            res = KT_DEV_ERR_PLUGIN;
            break;
        }
        int32_t wst = vt->fence_wait(dev, fence, KT_DEV_DEFAULT_TIMEOUT_NS);
        vt->fence_release(dev, fence);
        KaTensorDesc gdesc;
        memset(&gdesc, 0, sizeof gdesc);
        gdesc.struct_size = (uint32_t)sizeof gdesc;
        int32_t dst_st = vt->buf_describe(outs[1], &gdesc);
        uint8_t gbyte = 0xFFu;
        int32_t dl_st = (wst == KA_OK && dst_st == KA_OK && gdesc.rank == 0u && gdesc.dtype == KA_DTYPE_BOOL)
                        ? vt->buf_download(dev, outs[1], &gbyte, 1u)
                        : KA_E_PROTOCOL;
        vt->buf_release(dev, outs[0]);
        vt->buf_release(dev, outs[1]);
        vt->buf_release(dev, ibuf);
        if (wst != KA_OK || dst_st != KA_OK || dl_st != KA_OK || gbyte != cases[ci].expect) {
            snprintf(err_buf, err_cap,
                     "E_DEVICE_PLUGIN_PROTOCOL: gather guard canary failed on idx=%lld (got 0x%02x, expected 0x%02x)",
                     (long long)cases[ci].idx, (unsigned)gbyte, (unsigned)cases[ci].expect);
            res = KT_DEV_ERR_PLUGIN;
            break;
        }
    }
    vt->buf_release(dev, sbuf);
    vt->prog_release(dev, prog);
    return res;
}

static int caps_advertises_f16_f32_acc(const char *caps) {
    if (!caps) return 0;
    int has_f16 = (strstr(caps, "f16") != NULL);
    int has_acc = (strstr(caps, "acc=f32") != NULL) || (strstr(caps, "acc_f16=f32") != NULL);
    return has_f16 && has_acc;
}

static int32_t run_f16_acc_probe(const KerAccelV1 *vt, KaDevice *dev, char *err_buf, size_t err_cap) {
    KaCompileOpts copts;
    memset(&copts, 0, sizeof copts);
    copts.struct_size  = (uint32_t)sizeof copts;
    copts.n_inputs     = 2u;
    copts.n_outputs    = 1u;
    copts.guard_output = KER_ACCEL_NO_GUARD;

    KaProgram *prog = NULL;
    char perr[256] = {0};
    int32_t st = vt->prog_compile(dev, CANARY_F16_DOT_MLIR, sizeof(CANARY_F16_DOT_MLIR) - 1u,
                                  &copts, &prog, perr, sizeof perr);
    if (st != KA_OK || !prog) {
        snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_PROTOCOL: f16 accumulation probe compile failed: %s", perr);
        return KT_DEV_ERR_PLUGIN;
    }

    uint16_t ones[4096];
    uint16_t one_h = khlo_f32_to_f16(1.0f);
    for (int i = 0; i < 4096; i++) ones[i] = one_h;

    KaTensorDesc da, db;
    memset(&da, 0, sizeof da);
    da.struct_size = (uint32_t)sizeof da;
    da.dtype = KA_DTYPE_F16; da.rank = 2u; da.dims[0] = 1; da.dims[1] = 4096;
    db = da; db.dims[0] = 4096; db.dims[1] = 1;

    KaBuffer *ba = NULL, *bb = NULL;
    if (vt->buf_upload(dev, &da, ones, sizeof ones, &ba) != KA_OK ||
        vt->buf_upload(dev, &db, ones, sizeof ones, &bb) != KA_OK) {
        if (ba) vt->buf_release(dev, ba);
        if (bb) vt->buf_release(dev, bb);
        vt->prog_release(dev, prog);
        snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_PROTOCOL: f16 probe upload failed");
        return KT_DEV_ERR_PLUGIN;
    }

    KaBuffer *ins[2] = { ba, bb };
    uint8_t don[2] = { 0u, 0u };
    KaBuffer *out = NULL;
    KaFence *fence = NULL;
    st = vt->execute(dev, prog, ins, don, 2u, &out, 1u, &fence, perr, sizeof perr);
    int32_t res = KT_DEV_ERR_OK;
    if (st != KA_OK || !out || !fence) {
        snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_PROTOCOL: f16 probe execute failed: %s", perr);
        res = KT_DEV_ERR_PLUGIN;
    } else {
        int32_t wst = vt->fence_wait(dev, fence, KT_DEV_DEFAULT_TIMEOUT_NS);
        vt->fence_release(dev, fence);
        uint16_t res_h = 0u;
        int32_t dst = (wst == KA_OK) ? vt->buf_download(dev, out, &res_h, sizeof res_h) : KA_E_PROTOCOL;
        float val = khlo_f16_to_f32(res_h);
        if (wst != KA_OK || dst != KA_OK || fabsf(val - 4096.0f) > 1.0f) {
            snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_PROTOCOL: f16 accumulation probe expected 4096.0, got %.1f", (double)val);
            res = KT_DEV_ERR_PLUGIN;
        }
    }
    if (out) vt->buf_release(dev, out);
    vt->buf_release(dev, ba);
    vt->buf_release(dev, bb);
    vt->prog_release(dev, prog);
    if (res != KT_DEV_ERR_OK) return res;

    /* Probe 1b (FB-3): small F16 dot_general overflow, cancellation & NaN propagation
     * ([30000,30000,0].[1,1,1]==60000, [20000,20000,-20000].[1,1,1]==20000,
     *  [256,256,1].[256,-256,3]==3, [NaN,1,0].[1,1,1]==NaN) to reject native F16 acc! */
    {
        KaProgram *d3prog = NULL;
        perr[0] = '\0';
        st = vt->prog_compile(dev, CANARY_F16_DOT3_MLIR, sizeof(CANARY_F16_DOT3_MLIR) - 1u,
                              &copts, &d3prog, perr, sizeof perr);
        if (st != KA_OK || !d3prog) {
            snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_PROTOCOL: f16 dot3 probe compile failed: %s", perr);
            return KT_DEV_ERR_PLUGIN;
        }
        static const struct {
            float a[3];
            float b[3];
            float expect;
            float tol;
            int   expect_nan;
            const char *label;
        } dot3_cases[4] = {
            { { 30000.0f, 30000.0f,      0.0f }, {   1.0f,    1.0f, 1.0f }, 60000.0f, 32.0f, 0, "[30000,30000,0].[1,1,1]" },
            { { 20000.0f, 20000.0f, -20000.0f }, {   1.0f,    1.0f, 1.0f }, 20000.0f, 16.0f, 0, "[20000,20000,-20000].[1,1,1]" },
            { {   256.0f,   256.0f,      1.0f }, { 256.0f, -256.0f, 3.0f },     3.0f,  0.01f, 0, "[256,256,1].[256,-256,3]" },
            { {       0.0f,   1.0f,      0.0f }, {   1.0f,    1.0f, 1.0f },     0.0f,  0.0f, 1, "[NaN,1,0].[1,1,1]" }
        };
        KaTensorDesc d3a, d3b;
        memset(&d3a, 0, sizeof d3a);
        d3a.struct_size = (uint32_t)sizeof d3a;
        d3a.dtype = KA_DTYPE_F16; d3a.rank = 2u; d3a.dims[0] = 1; d3a.dims[1] = 3;
        d3b = d3a; d3b.dims[0] = 3; d3b.dims[1] = 1;

        for (int ci = 0; ci < 4 && res == KT_DEV_ERR_OK; ci++) {
            uint16_t ha[3], hb[3];
            for (int k = 0; k < 3; k++) {
                ha[k] = (dot3_cases[ci].expect_nan && k == 0) ? 0x7e00u : khlo_f32_to_f16(dot3_cases[ci].a[k]);
                hb[k] = khlo_f32_to_f16(dot3_cases[ci].b[k]);
            }
            KaBuffer *b3a = NULL, *b3b = NULL, *b3o = NULL;
            KaFence *f3 = NULL;
            if (vt->buf_upload(dev, &d3a, ha, sizeof ha, &b3a) != KA_OK ||
                vt->buf_upload(dev, &d3b, hb, sizeof hb, &b3b) != KA_OK) {
                if (b3a) vt->buf_release(dev, b3a);
                if (b3b) vt->buf_release(dev, b3b);
                snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_PROTOCOL: f16 dot3 probe upload failed");
                res = KT_DEV_ERR_PLUGIN;
                break;
            }
            KaBuffer *ins3[2] = { b3a, b3b };
            uint8_t don3[2] = { 0u, 0u };
            perr[0] = '\0';
            st = vt->execute(dev, d3prog, ins3, don3, 2u, &b3o, 1u, &f3, perr, sizeof perr);
            if (st != KA_OK || !b3o || !f3) {
                snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_PROTOCOL: f16 dot3 probe execute failed: %s", perr);
                res = KT_DEV_ERR_PLUGIN;
            } else {
                int32_t wst = vt->fence_wait(dev, f3, KT_DEV_DEFAULT_TIMEOUT_NS);
                vt->fence_release(dev, f3);
                uint16_t rh = 0u;
                int32_t dst = (wst == KA_OK) ? vt->buf_download(dev, b3o, &rh, sizeof rh) : KA_E_PROTOCOL;
                float val = khlo_f16_to_f32(rh);
                if (wst != KA_OK || dst != KA_OK) {
                    snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_PROTOCOL: f16 dot3 probe download failed");
                    res = KT_DEV_ERR_PLUGIN;
                } else if (dot3_cases[ci].expect_nan) {
                    if (!isnan(val)) {
                        snprintf(err_buf, err_cap,
                                 "E_DEVICE_PLUGIN_PROTOCOL: f16 dot3 probe %s expected NaN, got %g (0x%04x)",
                                 dot3_cases[ci].label, (double)val, (unsigned)rh);
                        res = KT_DEV_ERR_PLUGIN;
                    }
                } else if (!isfinite(val) || fabsf(val - dot3_cases[ci].expect) > dot3_cases[ci].tol) {
                    snprintf(err_buf, err_cap,
                             "E_DEVICE_PLUGIN_PROTOCOL: f16 dot3 probe %s expected %.1f, got %g (0x%04x)",
                             dot3_cases[ci].label, (double)dot3_cases[ci].expect, (double)val, (unsigned)rh);
                    res = KT_DEV_ERR_PLUGIN;
                }
            }
            if (b3o) vt->buf_release(dev, b3o);
            vt->buf_release(dev, b3a);
            vt->buf_release(dev, b3b);
        }
        vt->prog_release(dev, d3prog);
    }
    if (res != KT_DEV_ERR_OK) return res;

    /* Probe 2: 4096 * f16(0.1) reduce_sum -> F32/F64-accumulated 409.5 (rejects F16-accumulated 409.75!) */
    KaCompileOpts rcopts;
    memset(&rcopts, 0, sizeof rcopts);
    rcopts.struct_size  = (uint32_t)sizeof rcopts;
    rcopts.n_inputs     = 1u;
    rcopts.n_outputs    = 1u;
    rcopts.guard_output = KER_ACCEL_NO_GUARD;

    KaProgram *rprog = NULL;
    perr[0] = '\0';
    st = vt->prog_compile(dev, CANARY_F16_REDUCE_MLIR, sizeof(CANARY_F16_REDUCE_MLIR) - 1u,
                          &rcopts, &rprog, perr, sizeof perr);
    if (st != KA_OK || !rprog) {
        snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_PROTOCOL: f16 reduce probe compile failed: %s", perr);
        return KT_DEV_ERR_PLUGIN;
    }

    uint16_t tenths[4096];
    uint16_t tenth_h = khlo_f64_to_f16(0.1);
    for (int i = 0; i < 4096; i++) tenths[i] = tenth_h;

    KaTensorDesc dr;
    memset(&dr, 0, sizeof dr);
    dr.struct_size = (uint32_t)sizeof dr;
    dr.dtype = KA_DTYPE_F16; dr.rank = 1u; dr.dims[0] = 4096;

    KaBuffer *br = NULL;
    if (vt->buf_upload(dev, &dr, tenths, sizeof tenths, &br) != KA_OK || !br) {
        if (br) vt->buf_release(dev, br);
        vt->prog_release(dev, rprog);
        snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_PROTOCOL: f16 reduce probe upload failed");
        return KT_DEV_ERR_PLUGIN;
    }

    KaBuffer *rins[1] = { br };
    uint8_t rdon[1] = { 0u };
    KaBuffer *rout = NULL;
    KaFence *rfence = NULL;
    perr[0] = '\0';
    st = vt->execute(dev, rprog, rins, rdon, 1u, &rout, 1u, &rfence, perr, sizeof perr);
    if (st != KA_OK || !rout || !rfence) {
        snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_PROTOCOL: f16 reduce probe execute failed: %s", perr);
        res = KT_DEV_ERR_PLUGIN;
    } else {
        int32_t wst = vt->fence_wait(dev, rfence, KT_DEV_DEFAULT_TIMEOUT_NS);
        vt->fence_release(dev, rfence);
        uint16_t res_h = 0u;
        int32_t dst = (wst == KA_OK) ? vt->buf_download(dev, rout, &res_h, sizeof res_h) : KA_E_PROTOCOL;
        float val = khlo_f16_to_f32(res_h);
        if (wst != KA_OK || dst != KA_OK || fabsf(val - 409.5f) > 0.125f) {
            snprintf(err_buf, err_cap, "E_DEVICE_PLUGIN_PROTOCOL: f16 reduce probe expected 409.5, got %.4f", (double)val);
            res = KT_DEV_ERR_PLUGIN;
        }
    }
    if (rout) vt->buf_release(dev, rout);
    vt->buf_release(dev, br);
    vt->prog_release(dev, rprog);
    return res;
}

/* =========================================================================
 * Host Device Runtime State, Sessions, Programs, Tensors & Quarantine
 * ========================================================================= */

typedef struct KtDevFence {
    _Atomic int64_t rc;
    KaFence        *raw;
    int             waited;
} KtDevFence;

/* Refcounted atomic external-pin token shared between KtDeviceTensor and zero-copy
 * DLPack exports so deleters running on any thread (even after kt_device_close / kt_ctx_free)
 * safely decrement pins and never UAF KtDeviceTensor! */
typedef struct KtPinToken {
    _Atomic int64_t rc;
    _Atomic int32_t pins;
} KtPinToken;

static KtPinToken *pin_token_new(void) {
    KtPinToken *t = (KtPinToken *)malloc(sizeof *t);
    if (!t) return NULL;
    atomic_init(&t->rc, 1);
    atomic_init(&t->pins, 0);
    return t;
}

static void pin_token_retain(KtPinToken *t) {
    if (t) atomic_fetch_add_explicit(&t->rc, 1, memory_order_relaxed);
}

static void pin_token_release(KtPinToken *t) {
    if (t && atomic_fetch_sub_explicit(&t->rc, 1, memory_order_acq_rel) == 1) {
        free(t);
    }
}

typedef struct KtDeviceCtxState KtDeviceCtxState;

struct KtDeviceTensor {
    _Atomic int64_t   rc;
    KtPinToken       *pin_token;
    KtDeviceSession  *session;
    KtDeviceCtxState *owner_state;
    int               in_detached_list;
    KaBuffer         *buf;
    KtDevFence       *fence;
    KaTensorDesc      desc;
    uint64_t          nbytes;
    KtDeviceTensor   *prev;
    KtDeviceTensor   *next;
};

struct KtDeviceProgram {
    int64_t          rc;
    KtDeviceSession *session;
    KaProgram       *prog;
    const KtKernelSpec *spec;
    char             cache_key[65];
    uint32_t         n_inputs;
    uint32_t         n_user_outputs;
    uint32_t         has_guard;
    uint32_t         n_aliases;
    KaAliasPair     *aliases;
    uint32_t         n_expected_outputs;
    KhloType        *expected_outputs;
    KtDeviceProgram *prev;
    KtDeviceProgram *next;
};

struct KtDeviceSession {
    _Atomic int      aborted;
    int              closed;
    int              is_reference;
    int32_t          dlpack_device_type;
    int32_t          dlpack_device_id;
    uint64_t         host_donations_miss;
    KerAccelV1       vt;
    KaDevice        *dev;
    KtResource      *res;
    KtCtx           *owner_ctx;
    KtDeviceProgram *programs;
    KtDeviceTensor  *tensors;
    KtDeviceSession *prev;
    KtDeviceSession *next;
};

struct KtDeviceCtxState {
    const KtDevicePin  *pins;
    size_t              npins;
    KtDeviceSession    *sessions;
    KtDeviceTensor     *detached_tensors; /* tensors whose session closed while host handles may still drop */
    KaStats             closed_stats; /* cumulative counters from closed/aborted sessions */
    void               *aux;
    KtDeviceAuxDrainFn  aux_drain_fn;
    char                last_err[1024];
};

/* Global quarantine list for hung drivers that timed out on device_abort so
 * they are never UAF'd and never reported as unreferenced leaks by ASan. */
typedef struct ZombieSession {
    KtDeviceSession      *session;
    struct ZombieSession *next;
} ZombieSession;

static pthread_mutex_t g_zombie_mu = PTHREAD_MUTEX_INITIALIZER;
static ZombieSession  *g_zombies = NULL;

static void quarantine_zombie_session(KtDeviceSession *s) {
    ZombieSession *z = (ZombieSession *)malloc(sizeof *z);
    if (!z) return;
    z->session = s;
    pthread_mutex_lock(&g_zombie_mu);
    z->next = g_zombies;
    g_zombies = z;
    pthread_mutex_unlock(&g_zombie_mu);
}

static KtDeviceCtxState *ensure_ctx_state(KtCtx *c) {
    if (!c) return NULL;
    if (!c->device_state) {
        KtDeviceCtxState *st = (KtDeviceCtxState *)calloc(1u, sizeof *st);
        if (!st) kt_trap(c, KT_ERR_OOM, 0, "device state allocation failure");
        c->device_state = st;
        c->device_drain_fn = kt_device_ctx_drain_aborted;
    }
    return (KtDeviceCtxState *)c->device_state;
}

static void dev_fence_retain(KtDevFence *df) {
    if (df) atomic_fetch_add_explicit(&df->rc, 1, memory_order_relaxed);
}

static void dev_fence_release(KtDeviceSession *s, KtDevFence *df) {
    if (!df) return;
    if (atomic_fetch_sub_explicit(&df->rc, 1, memory_order_acq_rel) == 1) {
        if (df->raw && s && s->dev) s->vt.fence_release(s->dev, df->raw);
        free(df);
    }
}

static int32_t dev_fence_wait(KtDeviceSession *s, KtDevFence *df) {
    if (!df || df->waited || !df->raw) return KA_OK;
    int32_t st = s->vt.fence_wait(s->dev, df->raw, KT_DEV_DEFAULT_TIMEOUT_NS);
    if (st == KA_OK) df->waited = 1;
    return st;
}

static void session_abort_flag_cb(void *arg) {
    KtDeviceSession *s = (KtDeviceSession *)arg;
    if (s) {
        atomic_store_explicit(&s->aborted, 1, memory_order_release);
        s->res = NULL;
    }
}

static void session_unlink_from_ctx(KtDeviceCtxState *st, KtDeviceSession *s) {
    if (s->prev) s->prev->next = s->next;
    else st->sessions = s->next;
    if (s->next) s->next->prev = s->prev;
    s->prev = s->next = NULL;
}

static void session_teardown(KtDeviceCtxState *st, KtDeviceSession *s, int is_abort, int can_disarm_res) {
    if (!s || s->closed) return;
    s->closed = 1;
    if (can_disarm_res && s->res && s->owner_ctx) {
        kt_resource_disarm(s->owner_ctx, s->res);
        s->res = NULL;
    }
    session_unlink_from_ctx(st, s);

    /* Detach remaining host tensor wrappers: release device buffer & fence immediately,
     * but keep the lightweight KtDeviceTensor shell on st->detached_tensors so any
     * Perceus KtDevBox that outlives kt_device_close can call kt_dev_tensor_drop safely! */
    while (s->tensors) {
        KtDeviceTensor *dt = s->tensors;
        s->tensors = dt->next;
        dt->prev = dt->next = NULL;
        dev_fence_release(s, dt->fence);
        dt->fence = NULL;
        if (dt->buf && s->dev) {
            s->vt.buf_release(s->dev, dt->buf);
            dt->buf = NULL;
        }
        dt->session = NULL;
        dt->owner_state = st;
        dt->in_detached_list = 1;
        dt->next = st->detached_tensors;
        if (st->detached_tensors) st->detached_tensors->prev = dt;
        st->detached_tensors = dt;
    }

    /* Tear down any remaining compiled programs on this session */
    while (s->programs) {
        KtDeviceProgram *p = s->programs;
        s->programs = p->next;
        p->prev = p->next = NULL;
        if (p->prog && s->dev) s->vt.prog_release(s->dev, p->prog);
        free(p->expected_outputs);
        free(p->aliases);
        free(p);
    }

    int quarantined = 0;
    if (s->dev) {
        int32_t dst = KA_OK;
        if (is_abort) {
            dst = s->vt.device_abort(s->dev, KT_DEV_ABORT_TIMEOUT_NS);
        } else {
            (void)s->vt.device_sync(s->dev, KT_DEV_DEFAULT_TIMEOUT_NS);
        }
        KaStats final_st;
        memset(&final_st, 0, sizeof final_st);
        if (s->vt.device_stats(s->dev, &final_st) == KA_OK) {
            st->closed_stats.submissions    += final_st.submissions;
            st->closed_stats.donations_hit  += final_st.donations_hit;
            st->closed_stats.donations_miss += final_st.donations_miss;
            st->closed_stats.pool_reuses    += final_st.pool_reuses;
        }
        st->closed_stats.donations_miss += s->host_donations_miss;
        if (is_abort && dst == KA_E_TIMEOUT) {
            /* Driver hung on abort: quarantine handle without calling device_close or free! */
            quarantined = 1;
            quarantine_zombie_session(s);
        } else {
            s->vt.device_close(s->dev);
            s->dev = NULL;
        }
    }
    if (!quarantined) free(s);
}

/* =========================================================================
 * Public Host Runtime API (rt_device.h)
 * ========================================================================= */

void kt_device_register_pins(KtCtx *c, const KtDevicePin *pins, size_t npins) {
    if (!c) return;
    KtDeviceCtxState *st = ensure_ctx_state(c);
    st->pins = pins;
    st->npins = npins;
}

static const KtDevicePin *find_pin(const KtDeviceCtxState *st, const char *name) {
    if (!st || !st->pins || !name) return NULL;
    for (size_t i = 0; i < st->npins; i++) {
        if (st->pins[i].name && strcmp(st->pins[i].name, name) == 0) return &st->pins[i];
    }
    return NULL;
}

int32_t kt_device_open(KtCtx *c, const char *name, KtDeviceSession **out_dev, KtHeader **out_err_msg) {
    if (out_dev) *out_dev = NULL;
    if (out_err_msg) *out_err_msg = NULL;
    if (!c || !name || !out_dev) {
        return fail_dev(c, KT_DEV_ERR_PLUGIN, "kt_device_open: invalid arguments", out_err_msg);
    }

    KtDeviceCtxState *st = ensure_ctx_state(c);
    const KtDevicePin *pin = find_pin(st, name);
    int is_reference = (strcmp(name, "reference") == 0 && (!pin || !pin->plugin_path));

    KerAccelV1 vt;
    memset(&vt, 0, sizeof vt);
    void *pjrt_get_api = NULL;
    const char *target = "reference:0";
    char err_buf[1024] = {0};

    if (is_reference) {
        fill_reference_vtable(&vt);
        if (pin && pin->target) target = pin->target;
    } else {
        if (!pin) {
            snprintf(err_buf, sizeof err_buf, "E_DEVICE_PLUGIN_UNPINNED: device '%s' not pinned in ker.caps", name);
            return fail_dev(c, KT_DEV_ERR_PLUGIN, err_buf, out_err_msg);
        }
        if (pin->abi_major != KER_ACCEL_ABI_MAJOR) {
            snprintf(err_buf, sizeof err_buf, "E_DEVICE_PLUGIN_ABI: unsupported abi_major %u", pin->abi_major);
            return fail_dev(c, KT_DEV_ERR_PLUGIN, err_buf, out_err_msg);
        }
        /* Verify optional manifest file if pinned */
        if (pin->manifest_path && pin->manifest_sha256) {
            int32_t mst = verify_and_optionally_dlopen(pin->manifest_path, pin->manifest_sha256,
                                                       NULL, NULL, err_buf, sizeof err_buf);
            if (mst != KT_DEV_ERR_OK) return fail_dev(c, mst, err_buf, out_err_msg);
        }
        /* Verify & load plugin .dylib/.so */
        void *entry_sym = NULL;
        int32_t lst = verify_and_optionally_dlopen(pin->plugin_path, pin->plugin_sha256,
                                                   "ker_accel_v1_entry", &entry_sym,
                                                   err_buf, sizeof err_buf);
        if (lst != KT_DEV_ERR_OK) return fail_dev(c, lst, err_buf, out_err_msg);

        /* Verify & load PJRT provider if pinned */
        if (pin->provider_path) {
            int32_t pst = verify_and_optionally_dlopen(pin->provider_path, pin->provider_sha256,
                                                       "GetPjrtApi", &pjrt_get_api,
                                                       err_buf, sizeof err_buf);
            if (pst != KT_DEV_ERR_OK) return fail_dev(c, pst, err_buf, out_err_msg);
        }

        /* Negotiate ABI vtable without -Wpedantic void*->fn cast */
        _Static_assert(sizeof(KerAccelEntryFn) == sizeof(void *), "LP64 fn ptr");
        KerAccelEntryFn entry_fn;
        memcpy(&entry_fn, &entry_sym, sizeof entry_fn);

        int32_t est = entry_fn(KER_ACCEL_ABI_MAJOR, (uint32_t)sizeof(KerAccelV1), &vt);
        if (est != KA_OK || vt.magic != KER_ACCEL_MAGIC ||
            vt.abi_major != KER_ACCEL_ABI_MAJOR || vt.struct_size < sizeof(KerAccelV1)) {
            snprintf(err_buf, sizeof err_buf,
                     "E_DEVICE_PLUGIN_ABI: plugin ABI negotiation failed (status=%d magic=0x%llx major=%u)",
                     est, (unsigned long long)vt.magic, vt.abi_major);
            return fail_dev(c, KT_DEV_ERR_PLUGIN, err_buf, out_err_msg);
        }
        if (!vt.caps || !vt.device_open || !vt.device_close || !vt.device_abort ||
            !vt.device_sync || !vt.device_stats || !vt.buf_upload || !vt.buf_describe ||
            !vt.buf_download || !vt.buf_release || !vt.prog_compile || !vt.prog_release ||
            !vt.execute || !vt.fence_wait || !vt.fence_release ||
            !vt.dlpack_import_copy || !vt.dlpack_export || !vt.dlpack_import_copy_bounded) {
            snprintf(err_buf, sizeof err_buf, "E_DEVICE_PLUGIN_ABI: plugin left mandatory vtable slots NULL");
            return fail_dev(c, KT_DEV_ERR_PLUGIN, err_buf, out_err_msg);
        }
        if (pin->expected_caps && strcmp(vt.caps, pin->expected_caps) != 0) {
            snprintf(err_buf, sizeof err_buf,
                     "E_DEVICE_PLUGIN_CAPS_MISMATCH: expected caps '%s', got '%s'",
                     pin->expected_caps, vt.caps);
            return fail_dev(c, KT_DEV_ERR_PLUGIN, err_buf, out_err_msg);
        }
        target = pin->target ? pin->target : name;
    }

    KaOpenOpts oopts;
    memset(&oopts, 0, sizeof oopts);
    oopts.struct_size     = (uint32_t)sizeof oopts;
    oopts.target          = target;
    oopts.mem_limit_bytes = (uint64_t)kt_ctx_memory_limit(c);
    oopts.pjrt_get_api    = pjrt_get_api;

    KaDevice *raw_dev = NULL;
    err_buf[0] = '\0';
    int32_t ost = vt.device_open(&oopts, &raw_dev, err_buf, sizeof err_buf);
    if (ost != KA_OK || !raw_dev) {
        return fail_dev(c, ka_to_dev_err(ost), err_buf[0] ? err_buf : "device_open failed", out_err_msg);
    }

    /* Run mandatory canaries for all non-reference plugins! */
    if (!is_reference) {
        int32_t cst = run_i64_guard_canary(&vt, raw_dev, err_buf, sizeof err_buf);
        if (cst != KT_DEV_ERR_OK) {
            vt.device_close(raw_dev);
            return fail_dev(c, cst, err_buf, out_err_msg);
        }
        if (caps_advertises_f16_f32_acc(vt.caps)) {
            int32_t fst = run_f16_acc_probe(&vt, raw_dev, err_buf, sizeof err_buf);
            if (fst != KT_DEV_ERR_OK) {
                vt.device_close(raw_dev);
                return fail_dev(c, fst, err_buf, out_err_msg);
            }
        }
    }

    KtDeviceSession *sess = (KtDeviceSession *)calloc(1u, sizeof *sess);
    if (!sess) {
        vt.device_close(raw_dev);
        return fail_dev(c, KT_DEV_ERR_OOM, "kt_device_open: session allocation failure", out_err_msg);
    }
    atomic_init(&sess->aborted, 0);
    sess->is_reference = is_reference;
    if (is_reference) {
        sess->dlpack_device_type = (int32_t)kDLCPU;
        sess->dlpack_device_id = 0;
    } else if (target && strncmp(target, "metal", 5u) == 0) {
        sess->dlpack_device_type = (int32_t)kDLMetal;
        const char *colon = strchr(target, ':');
        sess->dlpack_device_id = (colon && isdigit((unsigned char)colon[1])) ? (int32_t)strtol(colon + 1, NULL, 10) : 0;
    } else if (target && strncmp(target, "cuda", 4u) == 0) {
        sess->dlpack_device_type = (int32_t)kDLCUDA;
        const char *colon = strchr(target, ':');
        sess->dlpack_device_id = (colon && isdigit((unsigned char)colon[1])) ? (int32_t)strtol(colon + 1, NULL, 10) : 0;
    } else if (target && strncmp(target, "rocm", 4u) == 0) {
        sess->dlpack_device_type = (int32_t)kDLROCM;
        const char *colon = strchr(target, ':');
        sess->dlpack_device_id = (colon && isdigit((unsigned char)colon[1])) ? (int32_t)strtol(colon + 1, NULL, 10) : 0;
    } else if (target && strncmp(target, "vulkan", 6u) == 0) {
        sess->dlpack_device_type = (int32_t)kDLVulkan;
        const char *colon = strchr(target, ':');
        sess->dlpack_device_id = (colon && isdigit((unsigned char)colon[1])) ? (int32_t)strtol(colon + 1, NULL, 10) : 0;
    } else {
        sess->dlpack_device_type = (int32_t)kDLCPU;
        sess->dlpack_device_id = 0;
    }
    sess->vt = vt;
    sess->dev = raw_dev;
    sess->owner_ctx = c;

    /* Link into context BEFORE arming KtResource (reserve could trap on OOM!) */
    sess->next = st->sessions;
    if (st->sessions) st->sessions->prev = sess;
    st->sessions = sess;

    sess->res = kt_resource_reserve(c);
    kt_resource_arm(c, sess->res, session_abort_flag_cb, sess);

    *out_dev = sess;
    return KT_DEV_ERR_OK;
}

void kt_device_close(KtCtx *c, KtDeviceSession *dev) {
    if (!c || !dev) return;
    KtDeviceCtxState *st = (KtDeviceCtxState *)c->device_state;
    if (!st) return;
    session_teardown(st, dev, 0, 1);
}

int32_t kt_device_compile(KtCtx *c, KtDeviceSession *dev, const KtKernelSpec *spec,
                          KtDeviceProgram **out_prog, KtHeader **out_err_msg) {
    if (out_prog) *out_prog = NULL;
    if (out_err_msg) *out_err_msg = NULL;
    if (!c || !dev || !spec || !spec->mlir_utf8 || !out_prog) {
        return fail_dev(c, KT_DEV_ERR_PLUGIN, "kt_device_compile: invalid arguments", out_err_msg);
    }

    char key[65];
    if (spec->mlir_sha256 && strlen(spec->mlir_sha256) == 64u) {
        memcpy(key, spec->mlir_sha256, 65u);
    } else {
        KtSha256 sha;
        sha256_init(&sha);
        sha256_update(&sha, (const uint8_t *)spec->mlir_utf8, (size_t)spec->mlir_len);
        sha256_final_hex(&sha, key);
    }

    /* Check per-session cache */
    for (KtDeviceProgram *p = dev->programs; p; p = p->next) {
        if (strcmp(p->cache_key, key) == 0 &&
            p->n_inputs == spec->n_inputs &&
            p->n_user_outputs == spec->n_user_outputs &&
            p->has_guard == spec->has_guard) {
            p->rc++;
            *out_prog = p;
            return KT_DEV_ERR_OK;
        }
    }

    /* Strictly parse & validate canonical MLIR before passing to any plugin,
     * rejecting decoy/duplicate attributes and recording expected output types. */
    uint32_t n_raw_outputs = spec->n_user_outputs + (spec->has_guard ? 1u : 0u);
    KhloModule *parsed_mod = NULL;
    char err_buf[512] = {0};
    if (khlo_parse_module(spec->mlir_utf8, (size_t)spec->mlir_len, &parsed_mod, err_buf, sizeof err_buf) != 0) {
        return fail_dev(c, KT_DEV_ERR_PLUGIN, err_buf[0] ? err_buf : "invalid canonical StableHLO MLIR", out_err_msg);
    }
    if (parsed_mod->entry.n_args != spec->n_inputs || parsed_mod->entry.n_rets != n_raw_outputs) {
        khlo_module_free(parsed_mod);
        return fail_dev(c, KT_DEV_ERR_PLUGIN, "kt_device_compile: MLIR input/output arity mismatch", out_err_msg);
    }
    if (spec->has_guard) {
        const KhloType *gt = &parsed_mod->values[parsed_mod->entry.ret_ids[spec->n_user_outputs]];
        if (gt->dtype != KA_DTYPE_BOOL || gt->rank != 0u) {
            khlo_module_free(parsed_mod);
            return fail_dev(c, KT_DEV_ERR_PLUGIN, "kt_device_compile: guard return must be scalar tensor<i1>", out_err_msg);
        }
    }
    KhloType *expected_outputs = n_raw_outputs ? (KhloType *)calloc(n_raw_outputs, sizeof *expected_outputs) : NULL;
    if (n_raw_outputs && !expected_outputs) {
        khlo_module_free(parsed_mod);
        return fail_dev(c, KT_DEV_ERR_OOM, "kt_device_compile: expected outputs oom", out_err_msg);
    }
    for (uint32_t i = 0; i < n_raw_outputs; i++) {
        expected_outputs[i] = parsed_mod->values[parsed_mod->entry.ret_ids[i]];
    }
    khlo_module_free(parsed_mod);

    KaCompileOpts copts;
    memset(&copts, 0, sizeof copts);
    copts.struct_size  = (uint32_t)sizeof copts;
    copts.n_inputs     = spec->n_inputs;
    copts.n_outputs    = n_raw_outputs;
    copts.guard_output = spec->has_guard ? spec->n_user_outputs : KER_ACCEL_NO_GUARD;
    copts.n_aliases    = spec->n_aliases;
    copts.aliases      = spec->aliases;

    KaProgram *raw_prog = NULL;
    err_buf[0] = '\0';
    int32_t st = dev->vt.prog_compile(dev->dev, spec->mlir_utf8, spec->mlir_len,
                                      &copts, &raw_prog, err_buf, sizeof err_buf);
    if (st != KA_OK || !raw_prog) {
        free(expected_outputs);
        return fail_dev(c, ka_to_dev_err(st), err_buf[0] ? err_buf : "prog_compile failed", out_err_msg);
    }

    KtDeviceProgram *dp = (KtDeviceProgram *)calloc(1u, sizeof *dp);
    if (!dp) {
        free(expected_outputs);
        dev->vt.prog_release(dev->dev, raw_prog);
        return fail_dev(c, KT_DEV_ERR_OOM, "kt_device_compile: oom", out_err_msg);
    }
    dp->rc = 1;
    dp->session = dev;
    dp->prog = raw_prog;
    dp->spec = spec;
    memcpy(dp->cache_key, key, 65u);
    dp->n_inputs = spec->n_inputs;
    dp->n_user_outputs = spec->n_user_outputs;
    dp->has_guard = spec->has_guard ? 1u : 0u;
    dp->n_aliases = spec->n_aliases;
    dp->n_expected_outputs = n_raw_outputs;
    dp->expected_outputs = expected_outputs;
    if (spec->n_aliases > 0u && spec->aliases) {
        dp->aliases = (KaAliasPair *)malloc((size_t)spec->n_aliases * sizeof(KaAliasPair));
        if (!dp->aliases) {
            free(dp->expected_outputs);
            dev->vt.prog_release(dev->dev, raw_prog);
            free(dp);
            return fail_dev(c, KT_DEV_ERR_OOM, "kt_device_compile: alias oom", out_err_msg);
        }
        memcpy(dp->aliases, spec->aliases, (size_t)spec->n_aliases * sizeof(KaAliasPair));
    }

    dp->next = dev->programs;
    if (dev->programs) dev->programs->prev = dp;
    dev->programs = dp;
    *out_prog = dp;
    return KT_DEV_ERR_OK;
}

void kt_device_program_release(KtCtx *c, KtDeviceProgram *prog) {
    (void)c;
    if (!prog) return;
    if (--prog->rc > 0) return;
    KtDeviceSession *s = prog->session;
    if (s) {
        if (prog->prev) prog->prev->next = prog->next;
        else s->programs = prog->next;
        if (prog->next) prog->next->prev = prog->prev;
        if (prog->prog && s->dev) s->vt.prog_release(s->dev, prog->prog);
    }
    free(prog->expected_outputs);
    free(prog->aliases);
    free(prog);
}

static KtDeviceTensor *wrap_dev_buffer(KtDeviceSession *dev, KaBuffer *buf,
                                       const KaTensorDesc *desc, uint64_t nbytes,
                                       KtDevFence *fence) {
    KtDeviceTensor *dt = (KtDeviceTensor *)calloc(1u, sizeof *dt);
    if (!dt) return NULL;
    KtPinToken *tok = pin_token_new();
    if (!tok) { free(dt); return NULL; }
    atomic_init(&dt->rc, 1);
    dt->pin_token = tok;
    dt->session = dev;
    dt->owner_state = (dev && dev->owner_ctx) ? (KtDeviceCtxState *)dev->owner_ctx->device_state : NULL;
    dt->in_detached_list = 0;
    dt->buf = buf;
    dt->fence = fence;
    if (fence) dev_fence_retain(fence);
    dt->desc = *desc;
    dt->nbytes = nbytes;
    dt->next = dev->tensors;
    if (dev->tensors) dev->tensors->prev = dt;
    dev->tensors = dt;
    return dt;
}

int32_t kt_device_upload(KtCtx *c, KtDeviceSession *dev, const KtTensor *host_t,
                         KtDeviceTensor **out_dt, KtHeader **out_err_msg) {
    if (out_dt) *out_dt = NULL;
    if (out_err_msg) *out_err_msg = NULL;
    if (!c || !dev || !host_t || !out_dt) {
        return fail_dev(c, KT_DEV_ERR_PLUGIN, "kt_device_upload: invalid arguments", out_err_msg);
    }

    /* Materialize contiguous host copy (retains if already canonical); copy through
     * malloc'd bounce buffer so plugin NEVER receives a KtCtx slab pointer! */
    KtTensor *canon = kt_tensor_contiguous(c, host_t);
    KaTensorDesc desc;
    memset(&desc, 0, sizeof desc);
    desc.struct_size = (uint32_t)sizeof desc;
    desc.dtype = (uint32_t)kt_tensor_dtype(canon);
    desc.rank  = kt_tensor_ndim(canon);
    const int64_t *dims = kt_tensor_dims(canon);
    for (uint32_t i = 0; i < desc.rank && i < KER_ACCEL_MAX_RANK; i++) desc.dims[i] = dims[i];
    uint64_t nbytes = canon->storage ? canon->storage->bytes : 0u;

    void *bounce = NULL;
    if (nbytes > 0u) {
        bounce = malloc((size_t)nbytes);
        if (!bounce) {
            kt_drop(c, &canon->h);
            return fail_dev(c, KT_DEV_ERR_OOM, "kt_device_upload: bounce buffer oom", out_err_msg);
        }
        memcpy(bounce, canon->storage->data, (size_t)nbytes);
    }
    kt_drop(c, &canon->h);

    KaBuffer *raw_buf = NULL;
    int32_t st = dev->vt.buf_upload(dev->dev, &desc, bounce, nbytes, &raw_buf);
    free(bounce);
    if (st != KA_OK || !raw_buf) {
        return fail_dev(c, ka_to_dev_err(st),
                        (st == KA_E_DTYPE) ? "E_DEVICE_DTYPE_UNSUPPORTED: dtype unsupported by device" : "buf_upload failed",
                        out_err_msg);
    }

    KtDeviceTensor *dt = wrap_dev_buffer(dev, raw_buf, &desc, nbytes, NULL);
    if (!dt) {
        dev->vt.buf_release(dev->dev, raw_buf);
        return fail_dev(c, KT_DEV_ERR_OOM, "kt_device_upload: wrapper oom", out_err_msg);
    }
    *out_dt = dt;
    return KT_DEV_ERR_OK;
}

int32_t kt_device_download(KtCtx *c, KtDeviceSession *dev, const KtDeviceTensor *dt,
                           KtTensor **out_host_t, KtHeader **out_err_msg) {
    if (out_host_t) *out_host_t = NULL;
    if (out_err_msg) *out_err_msg = NULL;
    if (!c || !dev || !dt || !dt->buf || !out_host_t) {
        return fail_dev(c, KT_DEV_ERR_PLUGIN, "kt_device_download: invalid arguments", out_err_msg);
    }
    if (dt->session != dev) {
        return fail_dev(c, KT_DEV_ERR_PLUGIN, "kt_device_download: tensor belongs to different device", out_err_msg);
    }

    int32_t wst = dev_fence_wait(dev, dt->fence);
    if (wst != KA_OK) {
        return fail_dev(c, ka_to_dev_err(wst), "kt_device_download: fence wait failed", out_err_msg);
    }

    KaTensorDesc desc;
    memset(&desc, 0, sizeof desc);
    desc.struct_size = (uint32_t)sizeof desc;
    int32_t bst = dev->vt.buf_describe(dt->buf, &desc);
    if (bst != KA_OK) {
        return fail_dev(c, ka_to_dev_err(bst), "kt_device_download: buf_describe failed", out_err_msg);
    }

    /* Allocate target host KtTensor first so OOM trap cannot leak bounce buffer */
    KtTensor *host_t = kt_tensor_zeros(c, (uint16_t)desc.dtype, desc.rank, desc.dims);
    uint64_t nbytes = host_t->storage ? host_t->storage->bytes : 0u;
    void *bounce = NULL;
    if (nbytes > 0u) {
        bounce = malloc((size_t)nbytes);
        if (!bounce) {
            kt_drop(c, &host_t->h);
            return fail_dev(c, KT_DEV_ERR_OOM, "kt_device_download: bounce oom", out_err_msg);
        }
    }

    int32_t dst = dev->vt.buf_download(dev->dev, dt->buf, bounce, nbytes);
    if (dst != KA_OK) {
        free(bounce);
        kt_drop(c, &host_t->h);
        return fail_dev(c, ka_to_dev_err(dst), "kt_device_download: buf_download failed", out_err_msg);
    }
    if (nbytes > 0u) memcpy(host_t->storage->data, bounce, (size_t)nbytes);
    free(bounce);
    *out_host_t = host_t;
    return KT_DEV_ERR_OK;
}

KtDeviceTensor *kt_dev_tensor_dup(KtDeviceTensor *dt) {
    if (!dt) return NULL;
    atomic_fetch_add_explicit(&dt->rc, 1, memory_order_relaxed);
    return dt;
}

void kt_dev_tensor_drop(KtCtx *c, KtDeviceTensor *dt) {
    (void)c;
    if (!dt) return;
    if (atomic_fetch_sub_explicit(&dt->rc, 1, memory_order_acq_rel) > 1) return;
    KtDeviceSession *s = dt->session;
    if (s) {
        if (dt->prev) dt->prev->next = dt->next;
        else s->tensors = dt->next;
        if (dt->next) dt->next->prev = dt->prev;
        dt->prev = dt->next = NULL;
        dev_fence_release(s, dt->fence);
        if (dt->buf && s->dev) s->vt.buf_release(s->dev, dt->buf);
    } else if (dt->in_detached_list && dt->owner_state) {
        KtDeviceCtxState *st = dt->owner_state;
        if (dt->prev) dt->prev->next = dt->next;
        else st->detached_tensors = dt->next;
        if (dt->next) dt->next->prev = dt->prev;
        dt->prev = dt->next = NULL;
        dt->in_detached_list = 0;
    }
    pin_token_release(dt->pin_token);
    free(dt);
}

static int input_is_alias_eligible(const KtDeviceProgram *prog, uint32_t idx) {
    for (uint32_t i = 0; i < prog->n_aliases; i++) {
        if (prog->aliases[i].input_idx == idx) return 1;
    }
    return 0;
}

int32_t kt_device_run(KtCtx *c, KtDeviceSession *dev, KtDeviceProgram *prog,
                      KtDeviceTensor *const *inputs, const uint8_t *owned_mask, uint32_t n_inputs,
                      KtDeviceTensor **out_tensors, uint32_t n_user_outputs,
                      KtHeader **out_err_msg) {
    if (out_err_msg) *out_err_msg = NULL;
    if (out_tensors) {
        for (uint32_t i = 0; i < n_user_outputs; i++) out_tensors[i] = NULL;
    }
    if (!c || !dev || !prog || prog->session != dev ||
        n_inputs != prog->n_inputs || n_user_outputs != prog->n_user_outputs) {
        if (owned_mask && inputs) {
            for (uint32_t i = 0; i < n_inputs; i++) {
                if (owned_mask[i]) kt_dev_tensor_drop(c, inputs[i]);
            }
        }
        return fail_dev(c, KT_DEV_ERR_PLUGIN, "kt_device_run: invalid session or arity", out_err_msg);
    }

    uint32_t n_raw_outputs = n_user_outputs + (prog->has_guard ? 1u : 0u);

    KaBuffer **raw_in = n_inputs ? (KaBuffer **)calloc(n_inputs, sizeof *raw_in) : NULL;
    uint8_t *donate_flags = n_inputs ? (uint8_t *)calloc(n_inputs, sizeof *donate_flags) : NULL;
    KaBuffer **raw_out = n_raw_outputs ? (KaBuffer **)calloc(n_raw_outputs, sizeof *raw_out) : NULL;
    if ((n_inputs && (!raw_in || !donate_flags)) || (n_raw_outputs && !raw_out)) {
        free(raw_in); free(donate_flags); free(raw_out);
        if (owned_mask && inputs) {
            for (uint32_t i = 0; i < n_inputs; i++) {
                if (owned_mask[i]) kt_dev_tensor_drop(c, inputs[i]);
            }
        }
        return fail_dev(c, KT_DEV_ERR_OOM, "kt_device_run: oom", out_err_msg);
    }

    for (uint32_t i = 0; i < n_inputs; i++) {
        KtDeviceTensor *dt = inputs[i];
        if (!dt || dt->session != dev || !dt->buf) {
            free(raw_in); free(donate_flags); free(raw_out);
            if (owned_mask) {
                for (uint32_t j = 0; j < n_inputs; j++) {
                    if (owned_mask[j]) kt_dev_tensor_drop(c, inputs[j]);
                }
            }
            return fail_dev(c, KT_DEV_ERR_PLUGIN, "kt_device_run: invalid input tensor", out_err_msg);
        }
        raw_in[i] = dt->buf;

        if (input_is_alias_eligible(prog, i)) {
            /* Guard against duplicate KtDeviceTensor* aliases in the same call */
            int dup_in_call = 0;
            for (uint32_t j = 0; j < n_inputs; j++) {
                if (j != i && inputs[j] == dt) { dup_in_call = 1; break; }
            }
            int owned = (owned_mask && owned_mask[i] != 0u);
            int32_t pins = dt->pin_token ? atomic_load_explicit(&dt->pin_token->pins, memory_order_acquire) : 0;
            if (owned && !dup_in_call && !c->storage_reuse_off &&
                atomic_load_explicit(&dt->rc, memory_order_acquire) == 1 &&
                pins == 0) {
                donate_flags[i] = 1u;
            } else {
                dev->host_donations_miss++;
            }
        }
    }

    KaFence *raw_fence = NULL;
    char err_buf[512] = {0};
    int32_t est = dev->vt.execute(dev->dev, prog->prog, raw_in, donate_flags, n_inputs,
                                  raw_out, n_raw_outputs, &raw_fence, err_buf, sizeof err_buf);
    if (est != KA_OK || !raw_fence) {
        if (raw_fence) dev->vt.fence_release(dev->dev, raw_fence);
        for (uint32_t i = 0; i < n_raw_outputs; i++) {
            if (raw_out[i]) dev->vt.buf_release(dev->dev, raw_out[i]);
        }
        /* Per ABI, on error caller still owns all input buffers: drop owned_mask refs cleanly */
        if (owned_mask) {
            for (uint32_t i = 0; i < n_inputs; i++) {
                if (owned_mask[i]) kt_dev_tensor_drop(c, inputs[i]);
            }
        }
        free(raw_in); free(donate_flags); free(raw_out);
        return fail_dev(c, ka_to_dev_err(est), err_buf[0] ? err_buf : "device execute failed", out_err_msg);
    }

    /* On KA_OK: ownership of donated input KaBuffers moved into the plugin!
     * Clear dt->buf before dropping so kt_dev_tensor_drop will not double-release. */
    for (uint32_t i = 0; i < n_inputs; i++) {
        if (donate_flags[i]) {
            inputs[i]->buf = NULL;
            kt_dev_tensor_drop(c, inputs[i]);
        } else if (owned_mask && owned_mask[i]) {
            kt_dev_tensor_drop(c, inputs[i]);
        }
    }
    free(raw_in);
    free(donate_flags);

    KtDevFence *shared_fence = NULL;

    if (prog->has_guard) {
        /* Synchronous guard enforcement BEFORE publishing any user output! */
        uint32_t gidx = n_user_outputs;
        KaBuffer *gbuf = raw_out[gidx];
        int32_t wst = dev->vt.fence_wait(dev->dev, raw_fence, KT_DEV_DEFAULT_TIMEOUT_NS);
        dev->vt.fence_release(dev->dev, raw_fence);
        raw_fence = NULL;

        if (wst != KA_OK) {
            for (uint32_t i = 0; i < n_raw_outputs; i++) {
                if (raw_out[i]) dev->vt.buf_release(dev->dev, raw_out[i]);
            }
            free(raw_out);
            return fail_dev(c, ka_to_dev_err(wst), "guarded kernel fence wait failed", out_err_msg);
        }

        KaTensorDesc gdesc;
        memset(&gdesc, 0, sizeof gdesc);
        gdesc.struct_size = (uint32_t)sizeof gdesc;
        int32_t dst = gbuf ? dev->vt.buf_describe(gbuf, &gdesc) : KA_E_PROTOCOL;
        uint8_t guard_byte = 0xFFu;
        int32_t dlst = (dst == KA_OK && gdesc.rank == 0u && gdesc.dtype == KA_DTYPE_BOOL)
                       ? dev->vt.buf_download(dev->dev, gbuf, &guard_byte, 1u)
                       : KA_E_PROTOCOL;
        if (gbuf) dev->vt.buf_release(dev->dev, gbuf);
        raw_out[gidx] = NULL;

        if (dst != KA_OK || dlst != KA_OK || (guard_byte != 0x00u && guard_byte != 0x01u)) {
            for (uint32_t i = 0; i < n_user_outputs; i++) {
                if (raw_out[i]) dev->vt.buf_release(dev->dev, raw_out[i]);
            }
            free(raw_out);
            kt_trap(c, KT_ERR_INVALID, 0, "device plugin protocol: invalid guard byte");
        }
        if (guard_byte == 0x00u) {
            for (uint32_t i = 0; i < n_user_outputs; i++) {
                if (raw_out[i]) dev->vt.buf_release(dev->dev, raw_out[i]);
            }
            free(raw_out);
            kt_trap(c, KT_ERR_BOUNDS, 0, "bounds: tensor index");
        }
    } else {
        shared_fence = (KtDevFence *)calloc(1u, sizeof *shared_fence);
        if (!shared_fence) {
            dev->vt.fence_release(dev->dev, raw_fence);
            for (uint32_t i = 0; i < n_user_outputs; i++) {
                if (raw_out[i]) dev->vt.buf_release(dev->dev, raw_out[i]);
            }
            free(raw_out);
            return fail_dev(c, KT_DEV_ERR_OOM, "kt_device_run: fence wrapper oom", out_err_msg);
        }
        atomic_init(&shared_fence->rc, 1);
        shared_fence->raw = raw_fence;
        shared_fence->waited = 0;
    }

    for (uint32_t i = 0; i < n_user_outputs; i++) {
        KaTensorDesc odesc;
        memset(&odesc, 0, sizeof odesc);
        odesc.struct_size = (uint32_t)sizeof odesc;
        int32_t bst = raw_out[i] ? dev->vt.buf_describe(raw_out[i], &odesc) : KA_E_PROTOCOL;
        KhloType kt;
        memset(&kt, 0, sizeof kt);
        kt.dtype = odesc.dtype; kt.rank = odesc.rank;
        memcpy(kt.dims, odesc.dims, sizeof odesc.dims);
        uint64_t nb = 0;
        int type_match = (i < prog->n_expected_outputs) && khlo_type_eq(&kt, &prog->expected_outputs[i]);
        if (bst != KA_OK || !khlo_type_nbytes(&kt, &nb) || !type_match) {
            for (uint32_t j = 0; j < i; j++) { kt_dev_tensor_drop(c, out_tensors[j]); out_tensors[j] = NULL; }
            for (uint32_t j = i; j < n_user_outputs; j++) if (raw_out[j]) dev->vt.buf_release(dev->dev, raw_out[j]);
            dev_fence_release(dev, shared_fence);
            free(raw_out);
            return fail_dev(c, KT_DEV_ERR_PLUGIN,
                            type_match ? "kt_device_run: invalid output descriptor"
                                       : "kt_device_run: plugin output dtype/shape mismatch",
                            out_err_msg);
        }
        KtDeviceTensor *odt = wrap_dev_buffer(dev, raw_out[i], &odesc, nb, shared_fence);
        if (!odt) {
            for (uint32_t j = 0; j < i; j++) { kt_dev_tensor_drop(c, out_tensors[j]); out_tensors[j] = NULL; }
            for (uint32_t j = i; j < n_user_outputs; j++) if (raw_out[j]) dev->vt.buf_release(dev->dev, raw_out[j]);
            dev_fence_release(dev, shared_fence);
            free(raw_out);
            return fail_dev(c, KT_DEV_ERR_OOM, "kt_device_run: output wrapper oom", out_err_msg);
        }
        out_tensors[i] = odt;
    }

    /* Drop our initial local ref to shared_fence (outputs now retain it) */
    dev_fence_release(dev, shared_fence);
    free(raw_out);
    return KT_DEV_ERR_OK;
}

int32_t kt_device_sync(KtCtx *c, KtDeviceSession *dev, KtHeader **out_err_msg) {
    if (out_err_msg) *out_err_msg = NULL;
    if (!c || !dev || !dev->dev) {
        return fail_dev(c, KT_DEV_ERR_PLUGIN, "kt_device_sync: invalid device", out_err_msg);
    }
    int32_t st = dev->vt.device_sync(dev->dev, KT_DEV_DEFAULT_TIMEOUT_NS);
    if (st != KA_OK) {
        return fail_dev(c, ka_to_dev_err(st), "kt_device_sync failed", out_err_msg);
    }
    return KT_DEV_ERR_OK;
}

KtHeader *kt_device_info(KtCtx *c, KtDeviceSession *dev) {
    const char *caps = (dev && dev->vt.caps) ? dev->vt.caps : "";
    KtStorage *s = kt_str_new(c, caps, strlen(caps));
    return &s->h;
}

void kt_device_ctx_stats(const KtCtx *c, KaStats *out_stats) {
    if (!out_stats) return;
    memset(out_stats, 0, sizeof *out_stats);
    if (!c || !c->device_state) return;
    const KtDeviceCtxState *st = (const KtDeviceCtxState *)c->device_state;
    *out_stats = st->closed_stats;
    for (const KtDeviceSession *s = st->sessions; s; s = s->next) {
        if (!s->dev) continue;
        KaStats cur;
        memset(&cur, 0, sizeof cur);
        if (s->vt.device_stats(s->dev, &cur) == KA_OK) {
            out_stats->live_buffers   += cur.live_buffers;
            out_stats->live_programs  += cur.live_programs;
            out_stats->live_fences    += cur.live_fences;
            out_stats->live_bytes     += cur.live_bytes;
            out_stats->submissions    += cur.submissions;
            out_stats->donations_hit  += cur.donations_hit;
            out_stats->donations_miss += cur.donations_miss;
            out_stats->pool_reuses    += cur.pool_reuses;
        }
        out_stats->donations_miss += s->host_donations_miss;
    }
}

void kt_device_ctx_drain_aborted(KtCtx *c) {
    if (!c || !c->device_state) return;
    KtDeviceCtxState *st = (KtDeviceCtxState *)c->device_state;
    int is_ctx_free = (c->slab == NULL);

    KtDeviceSession *s = st->sessions;
    while (s) {
        KtDeviceSession *next = s->next;
        int aborted = atomic_load_explicit(&s->aborted, memory_order_acquire);
        if (aborted || is_ctx_free) {
            /* During trap or ctx_free, KtResource was already drained by kt_resource_drain. */
            session_teardown(st, s, 1, 0);
        }
        s = next;
    }

    if (st->aux_drain_fn && st->aux && (is_ctx_free || c->poisoned)) {
        KtDeviceAuxDrainFn fn = st->aux_drain_fn;
        void *aux = st->aux;
        st->aux = NULL;
        st->aux_drain_fn = NULL;
        fn(c, aux, is_ctx_free);
    }

    if (is_ctx_free) {
        while (st->detached_tensors) {
            KtDeviceTensor *dt = st->detached_tensors;
            st->detached_tensors = dt->next;
            dt->prev = dt->next = NULL;
            dt->in_detached_list = 0;
            pin_token_release(dt->pin_token);
            free(dt);
        }
        free(st);
        c->device_state = NULL;
    }
}

static int32_t finish_dlpack_import_copy(KtCtx *c, KtDeviceSession *dev, KaBuffer *raw_buf,
                                         KtDeviceTensor **out_dt, KtHeader **out_err_msg) {
    KaTensorDesc desc;
    memset(&desc, 0, sizeof desc);
    desc.struct_size = (uint32_t)sizeof desc;
    if (dev->vt.buf_describe(raw_buf, &desc) != KA_OK) {
        dev->vt.buf_release(dev->dev, raw_buf);
        return fail_dev(c, KT_DEV_ERR_PLUGIN, "dlpack_import_copy: buf_describe failed", out_err_msg);
    }
    KhloType kt;
    memset(&kt, 0, sizeof kt);
    kt.dtype = desc.dtype; kt.rank = desc.rank;
    memcpy(kt.dims, desc.dims, sizeof desc.dims);
    uint64_t nb = 0;
    if (!khlo_type_nbytes(&kt, &nb)) {
        dev->vt.buf_release(dev->dev, raw_buf);
        return fail_dev(c, KT_DEV_ERR_PLUGIN, "dlpack_import_copy: invalid tensor size", out_err_msg);
    }
    KtDeviceTensor *dt = wrap_dev_buffer(dev, raw_buf, &desc, nb, NULL);
    if (!dt) {
        dev->vt.buf_release(dev->dev, raw_buf);
        return fail_dev(c, KT_DEV_ERR_OOM, "dlpack_import_copy: wrapper oom", out_err_msg);
    }
    *out_dt = dt;
    return KT_DEV_ERR_OK;
}

int32_t kt_device_dlpack_import_copy(KtCtx *c, KtDeviceSession *dev,
                                     DLManagedTensorVersioned *src,
                                     KtDeviceTensor **out_dt, KtHeader **out_err_msg) {
    if (out_dt) *out_dt = NULL;
    if (out_err_msg) *out_err_msg = NULL;
    if (!c || !kt_device_session_valid(c, dev) || !src || !out_dt) {
        consume_dlpack_once(src);
        return fail_dev(c, KT_DEV_ERR_PLUGIN, "kt_device_dlpack_import_copy: invalid arguments", out_err_msg);
    }
    if (src->dl_tensor.device.device_type == kDLCPU) {
        consume_dlpack_once(src);
        return fail_dev(c, KT_DEV_ERR_PLUGIN,
                        "kt_device_dlpack_import_copy: raw unbounded kDLCPU import refused; use kt_device_dlpack_import_copy_bounded",
                        out_err_msg);
    }
    KaBuffer *raw_buf = NULL;
    int32_t st = dev->vt.dlpack_import_copy(dev->dev, src, &raw_buf);
    if (st != KA_OK || !raw_buf) {
        return fail_dev(c, ka_to_dev_err(st), "dlpack_import_copy failed", out_err_msg);
    }
    return finish_dlpack_import_copy(c, dev, raw_buf, out_dt, out_err_msg);
}

int32_t kt_device_dlpack_import_copy_bounded(KtCtx *c, KtDeviceSession *dev,
                                             DLManagedTensorVersioned *src,
                                             uint64_t backing_bytes,
                                             KtDeviceTensor **out_dt, KtHeader **out_err_msg) {
    if (out_dt) *out_dt = NULL;
    if (out_err_msg) *out_err_msg = NULL;
    if (!c || !kt_device_session_valid(c, dev) || !src || !out_dt) {
        consume_dlpack_once(src);
        return fail_dev(c, KT_DEV_ERR_PLUGIN, "kt_device_dlpack_import_copy_bounded: invalid arguments", out_err_msg);
    }
    KaBuffer *raw_buf = NULL;
    int32_t st = dev->vt.dlpack_import_copy_bounded(dev->dev, src, backing_bytes, &raw_buf);
    if (st != KA_OK || !raw_buf) {
        return fail_dev(c, ka_to_dev_err(st), "dlpack_import_copy_bounded failed", out_err_msg);
    }
    return finish_dlpack_import_copy(c, dev, raw_buf, out_dt, out_err_msg);
}

typedef struct KtDlpackHostWrap {
    DLManagedTensorVersioned  dlm;
    DLManagedTensorVersioned *inner;
    KtPinToken               *token;
} KtDlpackHostWrap;

static void host_dlpack_deleter(DLManagedTensorVersioned *self) {
    if (!self) return;
    KtDlpackHostWrap *w = (KtDlpackHostWrap *)self->manager_ctx;
    if (!w) return;
    if (w->token) {
        atomic_fetch_sub_explicit(&w->token->pins, 1, memory_order_acq_rel);
        pin_token_release(w->token);
    }
    if (w->inner && w->inner->deleter) {
        void (*del)(DLManagedTensorVersioned *) = w->inner->deleter;
        w->inner->deleter = NULL;
        del(w->inner);
    }
    free(w);
}

int32_t kt_device_dlpack_export(KtCtx *c, KtDeviceSession *dev, const KtDeviceTensor *dt,
                                int force_copy, DLManagedTensorVersioned **out_dlm,
                                KtHeader **out_err_msg) {
    if (out_dlm) *out_dlm = NULL;
    if (out_err_msg) *out_err_msg = NULL;
    if (!c || !dev || !dev->dev || !dt || !dt->buf || dt->session != dev || !out_dlm) {
        return fail_dev(c, KT_DEV_ERR_PLUGIN, "kt_device_dlpack_export: invalid arguments", out_err_msg);
    }
    int32_t wst = dev_fence_wait(dev, dt->fence);
    if (wst != KA_OK) {
        return fail_dev(c, ka_to_dev_err(wst), "kt_device_dlpack_export: fence wait failed", out_err_msg);
    }
    if (force_copy) {
        int32_t st = dev->vt.dlpack_export(dev->dev, dt->buf, 1, out_dlm);
        if (st != KA_OK || !*out_dlm) {
            return fail_dev(c, ka_to_dev_err(st), "dlpack_export failed", out_err_msg);
        }
        return KT_DEV_ERR_OK;
    }

    /* Zero-copy export: wrap plugin DLManagedTensorVersioned so running the returned deleter
     * atomically releases the host external pin (even if deleter runs after kt_device_close!). */
    KtDlpackHostWrap *w = (KtDlpackHostWrap *)calloc(1u, sizeof *w);
    if (!w) {
        return fail_dev(c, KT_DEV_ERR_OOM, "kt_device_dlpack_export: wrapper oom", out_err_msg);
    }
    DLManagedTensorVersioned *inner = NULL;
    int32_t st = dev->vt.dlpack_export(dev->dev, dt->buf, 0, &inner);
    if (st != KA_OK || !inner) {
        free(w);
        return fail_dev(c, ka_to_dev_err(st), "dlpack_export failed", out_err_msg);
    }
    w->dlm = *inner;
    w->dlm.manager_ctx = w;
    w->dlm.deleter = host_dlpack_deleter;
    w->inner = inner;
    if (dt->pin_token) {
        pin_token_retain(dt->pin_token);
        atomic_fetch_add_explicit(&dt->pin_token->pins, 1, memory_order_acq_rel);
        w->token = dt->pin_token;
    }
    *out_dlm = &w->dlm;
    return KT_DEV_ERR_OK;
}

/* =========================================================================
 * v1.2 Per-KtCtx Auxiliary State & Embedder Validation Helpers
 * ========================================================================= */

void *kt_device_ctx_get_aux(KtCtx *c) {
    if (!c || !c->device_state) return NULL;
    return ((KtDeviceCtxState *)c->device_state)->aux;
}

void kt_device_ctx_set_aux(KtCtx *c, void *aux, KtDeviceAuxDrainFn drain_fn) {
    if (!c) return;
    KtDeviceCtxState *st = ensure_ctx_state(c);
    st->aux = aux;
    st->aux_drain_fn = drain_fn;
}

const char *kt_device_set_last_error(KtCtx *c, KtHeader *err_str, const char *fallback) {
    const char *msg = (fallback && fallback[0]) ? fallback : "device error";
    if (!c) return msg;
    KtDeviceCtxState *st = ensure_ctx_state(c);
    const char *src = msg;
    size_t len = strlen(msg);
    if (err_str && err_str->desc_id == KT_D_STORAGE) {
        const KtStorage *s = (const KtStorage *)(const void *)err_str;
        if (s->data && s->bytes > 0u) {
            src = (const char *)s->data;
            len = (size_t)s->bytes;
        }
    }
    if (len >= sizeof(st->last_err)) len = sizeof(st->last_err) - 1u;
    for (size_t i = 0; i < len; i++) {
        unsigned char ch = (unsigned char)src[i];
        st->last_err[i] = (ch >= 0x20u && ch < 0x7Fu) ? (char)ch : ((ch == '\n' || ch == '\t') ? ' ' : '?');
    }
    st->last_err[len] = '\0';
    if (err_str) kt_drop(c, err_str);
    c->error = (KtError){ KT_ERR_INVALID, 0u, st->last_err };
    return st->last_err;
}

int kt_device_session_valid(const KtCtx *c, const KtDeviceSession *dev) {
    if (!c || !dev || !c->device_state) return 0;
    const KtDeviceCtxState *st = (const KtDeviceCtxState *)c->device_state;
    for (const KtDeviceSession *s = st->sessions; s; s = s->next) {
        if (s == dev) return !s->closed && s->dev != NULL;
    }
    return 0;
}

int kt_device_tensor_valid_for(const KtCtx *c, const KtDeviceSession *dev, const KtDeviceTensor *dt) {
    if (!dt || !kt_device_session_valid(c, dev)) return 0;
    for (const KtDeviceTensor *cur = dev->tensors; cur; cur = cur->next) {
        if (cur == dt) return cur->buf != NULL && cur->session == dev;
    }
    return 0;
}

int kt_device_tensor_valid(const KtCtx *c, const KtDeviceTensor *dt) {
    if (!c || !dt || !c->device_state) return 0;
    const KtDeviceCtxState *st = (const KtDeviceCtxState *)c->device_state;
    for (const KtDeviceSession *s = st->sessions; s; s = s->next) {
        for (const KtDeviceTensor *cur = s->tensors; cur; cur = cur->next) {
            if (cur == dt) return 1;
        }
    }
    for (const KtDeviceTensor *cur = st->detached_tensors; cur; cur = cur->next) {
        if (cur == dt) return 1;
    }
    return 0;
}

const char *kt_device_caps_cstr(const KtCtx *c, const KtDeviceSession *dev) {
    if (!kt_device_session_valid(c, dev)) return NULL;
    return dev->vt.caps ? dev->vt.caps : "";
}

int32_t kt_device_dlpack_device(const KtCtx *c, const KtDeviceSession *dev, int32_t *out_type, int32_t *out_id) {
    if (!kt_device_session_valid(c, dev) || !out_type || !out_id) return KT_DEV_ERR_PLUGIN;
    *out_type = dev->dlpack_device_type;
    *out_id = dev->dlpack_device_id;
    return KT_DEV_ERR_OK;
}

int32_t kt_device_compile_cached(KtCtx *c, KtDeviceSession *dev, const KtKernelSpec *spec,
                                 KtDeviceProgram **out_prog, KtHeader **out_err_msg) {
    if (out_prog) *out_prog = NULL;
    if (out_err_msg) *out_err_msg = NULL;
    if (!c || !dev || !spec || !spec->mlir_utf8 || !out_prog) {
        return fail_dev(c, KT_DEV_ERR_PLUGIN, "kt_device_compile_cached: invalid arguments", out_err_msg);
    }
    char key[65];
    if (spec->mlir_sha256 && strlen(spec->mlir_sha256) == 64u) {
        memcpy(key, spec->mlir_sha256, 65u);
    } else {
        KtSha256 sha;
        sha256_init(&sha);
        sha256_update(&sha, (const uint8_t *)spec->mlir_utf8, (size_t)spec->mlir_len);
        sha256_final_hex(&sha, key);
    }
    for (KtDeviceProgram *p = dev->programs; p; p = p->next) {
        if (strcmp(p->cache_key, key) == 0 &&
            p->n_inputs == spec->n_inputs &&
            p->n_user_outputs == spec->n_user_outputs &&
            p->has_guard == spec->has_guard) {
            /* Borrowed from dev->programs (session_teardown frees all cached programs). */
            *out_prog = p;
            return KT_DEV_ERR_OK;
        }
    }
    return kt_device_compile(c, dev, spec, out_prog, out_err_msg);
}

int32_t kt_device_tensor_meta(const KtCtx *c, const KtDeviceSession *dev, const KtDeviceTensor *dt,
                              uint16_t *out_dtype, uint32_t *out_ndim,
                              int64_t *out_shape, uint32_t shape_cap) {
    if (!kt_device_tensor_valid_for(c, dev, dt)) return KT_DEV_ERR_PLUGIN;
    if (!out_shape && shape_cap > 0u) return KT_DEV_ERR_PLUGIN;
    if (out_dtype) *out_dtype = (uint16_t)dt->desc.dtype;
    if (out_ndim) *out_ndim = dt->desc.rank;
    if (out_shape) {
        if (shape_cap < dt->desc.rank) {
            for (uint32_t i = 0; i < shape_cap; i++) out_shape[i] = dt->desc.dims[i];
            return KT_DEV_ERR_PLUGIN;
        }
        for (uint32_t i = 0; i < dt->desc.rank; i++) out_shape[i] = dt->desc.dims[i];
    }
    return KT_DEV_ERR_OK;
}

int32_t kt_device_session_stats(const KtCtx *c, const KtDeviceSession *dev, KaStats *out_stats) {
    if (!out_stats) return KT_DEV_ERR_PLUGIN;
    memset(out_stats, 0, sizeof *out_stats);
    if (!kt_device_session_valid(c, dev)) return KT_DEV_ERR_PLUGIN;
    if (dev->vt.device_stats(dev->dev, out_stats) != KA_OK) return KT_DEV_ERR_PLUGIN;
    out_stats->donations_miss += dev->host_donations_miss;
    return KT_DEV_ERR_OK;
}
