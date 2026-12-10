#if defined(__APPLE__)
# ifndef _DARWIN_C_SOURCE
#  define _DARWIN_C_SOURCE 1
# endif
#else
# ifndef _POSIX_C_SOURCE
#  define _POSIX_C_SOURCE 200809L
# endif
#endif

#include "../../runtime/ker_accel_abi.h"
#include "../common/dlpack_v1.h"
#include "../common/khlo_parse.h"
#include "../common/khlo_eval.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const char MOCK_CAPS[] =
    "ker-mock-accel-v1;dtypes=f64,f32,bf16,f16,i64,i32,i1;numerics=fast-v1;acc_f16=f32;acc_bf16=f32";

typedef enum {
    MOCK_MODE_OK = 0,
    MOCK_MODE_LYING_CANARY,
    MOCK_MODE_BAD_F16_ACC,
    MOCK_MODE_BAD_F16_DOT3_OVERFLOW,
    MOCK_MODE_BAD_F16_DOT3_NAN,
    MOCK_MODE_BAD_F16_REDUCE,
    MOCK_MODE_BAD_GUARD_BYTE,
    MOCK_MODE_BAD_OUTPUT_DESC,
    MOCK_MODE_HUNG_FENCE,
    MOCK_MODE_OOM
} MockMode;

typedef struct MockBuf {
    KaTensorDesc    desc;
    void           *data;
    size_t          nbytes;
    int             in_live_list;
    struct MockBuf *prev;
    struct MockBuf *next;
} MockBuf;

typedef struct MockProg {
    KhloModule      *mod;
    uint32_t         guard_output;
    int              is_canary;
    struct MockProg *prev;
    struct MockProg *next;
} MockProg;

typedef struct MockFence {
    int               hung;
    int               in_live_list;
    struct MockFence *prev;
    struct MockFence *next;
} MockFence;

typedef struct MockDevice {
    pthread_mutex_t mu;
    MockMode        mode;
    int             canary_done;
    int             hung_active;
    MockBuf        *live_bufs;
    MockProg       *live_progs;
    MockFence      *live_fences;
    KaStats         stats;
} MockDevice;

static int32_t mock_open(const KaOpenOpts *opts, KaDevice **out_dev, char *err_buf, size_t err_cap) {
    (void)err_buf; (void)err_cap;
    MockDevice *d = (MockDevice *)calloc(1u, sizeof *d);
    if (!d) return KA_E_OOM;
    pthread_mutex_init(&d->mu, NULL);
    d->mode = MOCK_MODE_OK;
    if (opts && opts->target) {
        if (strcmp(opts->target, "mock:lying_canary") == 0) d->mode = MOCK_MODE_LYING_CANARY;
        else if (strcmp(opts->target, "mock:bad_f16_acc") == 0) d->mode = MOCK_MODE_BAD_F16_ACC;
        else if (strcmp(opts->target, "mock:bad_f16_dot3_overflow") == 0) d->mode = MOCK_MODE_BAD_F16_DOT3_OVERFLOW;
        else if (strcmp(opts->target, "mock:bad_f16_dot3_nan") == 0) d->mode = MOCK_MODE_BAD_F16_DOT3_NAN;
        else if (strcmp(opts->target, "mock:bad_f16_reduce") == 0) d->mode = MOCK_MODE_BAD_F16_REDUCE;
        else if (strcmp(opts->target, "mock:bad_guard_byte") == 0) d->mode = MOCK_MODE_BAD_GUARD_BYTE;
        else if (strcmp(opts->target, "mock:bad_output_desc") == 0) d->mode = MOCK_MODE_BAD_OUTPUT_DESC;
        else if (strcmp(opts->target, "mock:hung_fence") == 0) d->mode = MOCK_MODE_HUNG_FENCE;
        else if (strcmp(opts->target, "mock:oom") == 0) d->mode = MOCK_MODE_OOM;
    }
    *out_dev = (KaDevice *)d;
    return KA_OK;
}

static int32_t mock_abort(KaDevice *dev, uint64_t timeout_ns) {
    MockDevice *d = (MockDevice *)dev;
    if (!d) return KA_OK;
    if (d->mode == MOCK_MODE_HUNG_FENCE && d->hung_active) {
        struct timespec ts = { 0, (timeout_ns < 15000000ULL) ? (long)timeout_ns : 15000000L };
        nanosleep(&ts, NULL);
        return KA_E_TIMEOUT;
    }
    pthread_mutex_lock(&d->mu);
    while (d->live_bufs) {
        MockBuf *b = d->live_bufs;
        d->live_bufs = b->next;
        b->in_live_list = 0;
        if (d->stats.live_buffers > 0u) d->stats.live_buffers--;
        if (d->stats.live_bytes >= b->nbytes) d->stats.live_bytes -= b->nbytes;
        free(b->data); free(b);
    }
    while (d->live_progs) {
        MockProg *p = d->live_progs;
        d->live_progs = p->next;
        if (d->stats.live_programs > 0u) d->stats.live_programs--;
        khlo_module_free(p->mod); free(p);
    }
    while (d->live_fences) {
        MockFence *f = d->live_fences;
        d->live_fences = f->next;
        if (d->stats.live_fences > 0u) d->stats.live_fences--;
        free(f);
    }
    pthread_mutex_unlock(&d->mu);
    return KA_OK;
}

static void mock_close(KaDevice *dev) {
    MockDevice *d = (MockDevice *)dev;
    if (!d) return;
    d->hung_active = 0;
    (void)mock_abort(dev, 0u);
    pthread_mutex_destroy(&d->mu);
    free(d);
}

static int32_t mock_sync(KaDevice *dev, uint64_t timeout_ns) {
    MockDevice *d = (MockDevice *)dev;
    if (!d) return KA_E_PROTOCOL;
    if (d->mode == MOCK_MODE_HUNG_FENCE && d->hung_active) {
        struct timespec ts = { 0, (timeout_ns < 15000000ULL) ? (long)timeout_ns : 15000000L };
        nanosleep(&ts, NULL);
        return KA_E_TIMEOUT;
    }
    return KA_OK;
}

static int32_t mock_stats(KaDevice *dev, KaStats *out_stats) {
    MockDevice *d = (MockDevice *)dev;
    if (!d || !out_stats) return KA_E_PROTOCOL;
    pthread_mutex_lock(&d->mu);
    *out_stats = d->stats;
    pthread_mutex_unlock(&d->mu);
    return KA_OK;
}

static int32_t mock_buf_upload(KaDevice *dev, const KaTensorDesc *desc,
                               const void *src, uint64_t nbytes, KaBuffer **out_buf) {
    MockDevice *d = (MockDevice *)dev;
    if (!d || !desc || !out_buf) return KA_E_PROTOCOL;
    if (d->mode == MOCK_MODE_OOM && d->canary_done) return KA_E_OOM;
    MockBuf *b = (MockBuf *)calloc(1u, sizeof *b);
    if (!b) return KA_E_OOM;
    b->data = calloc(1u, nbytes ? (size_t)nbytes : 1u);
    if (!b->data) { free(b); return KA_E_OOM; }
    if (nbytes > 0u && src) memcpy(b->data, src, (size_t)nbytes);
    b->desc = *desc;
    b->desc.struct_size = (uint32_t)sizeof(KaTensorDesc);
    b->nbytes = (size_t)nbytes;
    pthread_mutex_lock(&d->mu);
    b->in_live_list = 1;
    b->next = d->live_bufs;
    if (d->live_bufs) d->live_bufs->prev = b;
    d->live_bufs = b;
    d->stats.live_buffers++;
    d->stats.live_bytes += nbytes;
    pthread_mutex_unlock(&d->mu);
    *out_buf = (KaBuffer *)b;
    return KA_OK;
}

static int32_t mock_buf_describe(KaBuffer *buf, KaTensorDesc *out_desc) {
    MockBuf *b = (MockBuf *)buf;
    if (!b || !out_desc) return KA_E_PROTOCOL;
    *out_desc = b->desc;
    return KA_OK;
}

static int32_t mock_buf_download(KaDevice *dev, KaBuffer *buf, void *dst, uint64_t nbytes) {
    (void)dev;
    MockBuf *b = (MockBuf *)buf;
    if (!b || nbytes != (uint64_t)b->nbytes) return KA_E_SHAPE;
    if (nbytes > 0u && dst) memcpy(dst, b->data, (size_t)nbytes);
    return KA_OK;
}

static void mock_buf_release(KaDevice *dev, KaBuffer *buf) {
    MockDevice *d = (MockDevice *)dev;
    MockBuf *b = (MockBuf *)buf;
    if (!d || !b) return;
    pthread_mutex_lock(&d->mu);
    if (b->in_live_list) {
        if (b->prev) b->prev->next = b->next;
        else d->live_bufs = b->next;
        if (b->next) b->next->prev = b->prev;
        b->in_live_list = 0;
        if (d->stats.live_buffers > 0u) d->stats.live_buffers--;
        if (d->stats.live_bytes >= b->nbytes) d->stats.live_bytes -= b->nbytes;
    }
    pthread_mutex_unlock(&d->mu);
    free(b->data);
    free(b);
}

static int32_t mock_prog_compile(KaDevice *dev, const char *mlir_utf8, uint64_t mlir_len,
                                 const KaCompileOpts *opts, KaProgram **out_prog,
                                 char *err_buf, size_t err_cap) {
    MockDevice *d = (MockDevice *)dev;
    if (!d || !mlir_utf8 || !out_prog) return KA_E_PROTOCOL;
    KhloModule *mod = NULL;
    if (khlo_parse_module(mlir_utf8, (size_t)mlir_len, &mod, err_buf, err_cap) != 0) return KA_E_COMPILE;
    MockProg *p = (MockProg *)calloc(1u, sizeof *p);
    if (!p) { khlo_module_free(mod); return KA_E_OOM; }
    p->mod = mod;
    p->guard_output = opts ? opts->guard_output : KER_ACCEL_NO_GUARD;
    p->is_canary = (strcmp(mod->module_name, "ker_guard_canary") == 0 ||
                    strcmp(mod->module_name, "ker_f16_acc_probe") == 0 ||
                    strcmp(mod->module_name, "ker_f16_dot3_probe") == 0 ||
                    strcmp(mod->module_name, "ker_f16_reduce_probe") == 0);
    (void)0;
    pthread_mutex_lock(&d->mu);
    p->next = d->live_progs;
    if (d->live_progs) d->live_progs->prev = p;
    d->live_progs = p;
    d->stats.live_programs++;
    pthread_mutex_unlock(&d->mu);
    *out_prog = (KaProgram *)p;
    return KA_OK;
}

static void mock_prog_release(KaDevice *dev, KaProgram *prog) {
    MockDevice *d = (MockDevice *)dev;
    MockProg *p = (MockProg *)prog;
    if (!d || !p) return;
    pthread_mutex_lock(&d->mu);
    if (p->prev) p->prev->next = p->next;
    else d->live_progs = p->next;
    if (p->next) p->next->prev = p->prev;
    if (d->stats.live_programs > 0u) d->stats.live_programs--;
    pthread_mutex_unlock(&d->mu);
    if (p->mod && strcmp(p->mod->module_name, "ker_f16_reduce_probe") == 0) {
        d->canary_done = 1;
    }
    khlo_module_free(p->mod);
    free(p);
}

static int32_t mock_execute(KaDevice *dev, KaProgram *prog,
                            KaBuffer *const *inputs, const uint8_t *donate_flags, uint32_t n_inputs,
                            KaBuffer **outputs, uint32_t n_outputs,
                            KaFence **out_fence, char *err_buf, size_t err_cap) {
    MockDevice *d = (MockDevice *)dev;
    MockProg *p = (MockProg *)prog;
    if (!d || !p || !out_fence) return KA_E_PROTOCOL;
    if (d->mode == MOCK_MODE_OOM && !p->is_canary) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "mock: simulated OOM");
        return KA_E_OOM;
    }

    KhloBufView *views = n_inputs ? (KhloBufView *)calloc(n_inputs, sizeof *views) : NULL;
    KhloBufMut  *muts  = n_outputs ? (KhloBufMut *)calloc(n_outputs, sizeof *muts) : NULL;
    for (uint32_t i = 0; i < n_inputs; i++) {
        MockBuf *ib = (MockBuf *)inputs[i];
        views[i].data = ib->data;
        views[i].nbytes = ib->nbytes;
        views[i].type.dtype = ib->desc.dtype;
        views[i].type.rank = ib->desc.rank;
        memcpy(views[i].type.dims, ib->desc.dims, sizeof ib->desc.dims);
    }
    int32_t rc = khlo_eval_module(p->mod, views, n_inputs, muts, n_outputs, err_buf, err_cap);
    free(views);
    if (rc != KA_OK) { free(muts); return rc; }

    /* Inject configured faults! */
    if (d->mode == MOCK_MODE_LYING_CANARY && p->guard_output < n_outputs) {
        ((uint8_t *)muts[p->guard_output].data)[0] = 0x01u; /* lie: always valid! */
    } else if (d->mode == MOCK_MODE_BAD_F16_ACC &&
               strcmp(p->mod->module_name, "ker_f16_acc_probe") == 0 && n_outputs == 1u) {
        uint16_t bad = khlo_f32_to_f16(2048.0f); /* simulate F16 saturation! */
        memcpy(muts[0].data, &bad, sizeof bad);
    } else if (d->mode == MOCK_MODE_BAD_F16_DOT3_OVERFLOW &&
               strcmp(p->mod->module_name, "ker_f16_dot3_probe") == 0 && n_outputs == 1u) {
        uint16_t bad = 0x7c00u; /* simulate F16 overflow -> +inf! */
        memcpy(muts[0].data, &bad, sizeof bad);
    } else if (d->mode == MOCK_MODE_BAD_F16_DOT3_NAN &&
               strcmp(p->mod->module_name, "ker_f16_dot3_probe") == 0 && n_outputs == 1u && n_inputs >= 1u) {
        const MockBuf *ib0 = (const MockBuf *)inputs[0];
        uint16_t a0 = 0u;
        if (ib0 && ib0->nbytes >= 2u) memcpy(&a0, ib0->data, 2u);
        if ((a0 & 0x7fffu) > 0x7c00u) {
            uint16_t bad = 0x7c00u; /* simulate NaN dropped to +inf! */
            memcpy(muts[0].data, &bad, sizeof bad);
        }
    } else if (d->mode == MOCK_MODE_BAD_F16_REDUCE &&
               strcmp(p->mod->module_name, "ker_f16_reduce_probe") == 0 && n_outputs == 1u) {
        uint16_t bad = khlo_f32_to_f16(409.75f); /* simulate F16-accumulated 4096*0.1 drift! */
        memcpy(muts[0].data, &bad, sizeof bad);
    } else if (d->mode == MOCK_MODE_BAD_GUARD_BYTE && !p->is_canary && p->guard_output < n_outputs) {
        ((uint8_t *)muts[p->guard_output].data)[0] = 0x02u; /* protocol violation! */
    } else if (d->mode == MOCK_MODE_BAD_OUTPUT_DESC && !p->is_canary && n_outputs > 0u) {
        /* Corrupt returned output shape to verify host plugin output validation! */
        muts[0].type.dims[0] += 1;
    }

    MockFence *f = (MockFence *)calloc(1u, sizeof *f);
    if (!f) {
        for (uint32_t o = 0; o < n_outputs; o++) free(muts[o].data);
        free(muts);
        return KA_E_OOM;
    }
    f->hung = (d->mode == MOCK_MODE_HUNG_FENCE && !p->is_canary) ? 1 : 0;
    if (f->hung) d->hung_active = 1;

    pthread_mutex_lock(&d->mu);
    for (uint32_t o = 0; o < n_outputs; o++) {
        MockBuf *ob = (MockBuf *)calloc(1u, sizeof *ob);
        ob->desc.struct_size = (uint32_t)sizeof(KaTensorDesc);
        ob->desc.dtype = muts[o].type.dtype;
        ob->desc.rank = muts[o].type.rank;
        memcpy(ob->desc.dims, muts[o].type.dims, sizeof ob->desc.dims);
        ob->data = muts[o].data;
        ob->nbytes = muts[o].nbytes;
        ob->in_live_list = 1;
        ob->next = d->live_bufs;
        if (d->live_bufs) d->live_bufs->prev = ob;
        d->live_bufs = ob;
        d->stats.live_buffers++;
        d->stats.live_bytes += ob->nbytes;
        outputs[o] = (KaBuffer *)ob;
    }
    if (donate_flags) {
        for (uint32_t i = 0; i < n_inputs; i++) {
            if (donate_flags[i]) {
                MockBuf *ib = (MockBuf *)inputs[i];
                if (ib->in_live_list) {
                    if (ib->prev) ib->prev->next = ib->next;
                    else d->live_bufs = ib->next;
                    if (ib->next) ib->next->prev = ib->prev;
                    ib->in_live_list = 0;
                    if (d->stats.live_buffers > 0u) d->stats.live_buffers--;
                    if (d->stats.live_bytes >= ib->nbytes) d->stats.live_bytes -= ib->nbytes;
                }
                free(ib->data); free(ib);
                d->stats.donations_hit++;
            }
        }
    }
    f->in_live_list = 1;
    f->next = d->live_fences;
    if (d->live_fences) d->live_fences->prev = f;
    d->live_fences = f;
    d->stats.live_fences++;
    d->stats.submissions++;
    pthread_mutex_unlock(&d->mu);

    free(muts);
    *out_fence = (KaFence *)f;
    return KA_OK;
}

static int32_t mock_fence_wait(KaDevice *dev, KaFence *fence, uint64_t timeout_ns) {
    (void)dev;
    MockFence *f = (MockFence *)fence;
    if (!f) return KA_E_PROTOCOL;
    if (f->hung) {
        struct timespec ts = { 0, (timeout_ns < 15000000ULL) ? (long)timeout_ns : 15000000L };
        nanosleep(&ts, NULL);
        return KA_E_TIMEOUT;
    }
    return KA_OK;
}

static void mock_fence_release(KaDevice *dev, KaFence *fence) {
    MockDevice *d = (MockDevice *)dev;
    MockFence *f = (MockFence *)fence;
    if (!d || !f) return;
    pthread_mutex_lock(&d->mu);
    if (f->in_live_list) {
        if (f->prev) f->prev->next = f->next;
        else d->live_fences = f->next;
        if (f->next) f->next->prev = f->prev;
        f->in_live_list = 0;
        if (d->stats.live_fences > 0u) d->stats.live_fences--;
    }
    pthread_mutex_unlock(&d->mu);
    free(f);
}

static int32_t mock_dlpack_import_copy(KaDevice *dev, DLManagedTensorVersioned *src, KaBuffer **out_buf) {
    (void)dev; (void)out_buf;
    if (src && src->deleter) {
        void (*del)(DLManagedTensorVersioned *) = src->deleter;
        src->deleter = NULL;
        del(src);
    }
    return KA_E_UNAVAILABLE;
}

static int32_t mock_dlpack_import_copy_bounded(KaDevice *dev, DLManagedTensorVersioned *src,
                                               uint64_t backing_bytes, KaBuffer **out_buf) {
    (void)backing_bytes;
    return mock_dlpack_import_copy(dev, src, out_buf);
}

static int32_t mock_dlpack_export(KaDevice *dev, KaBuffer *buf, int force_copy,
                                  DLManagedTensorVersioned **out_dlm) {
    (void)dev; (void)buf; (void)force_copy; (void)out_dlm;
    return KA_E_UNAVAILABLE;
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
    out->caps               = MOCK_CAPS;
    out->device_open        = mock_open;
    out->device_close       = mock_close;
    out->device_abort       = mock_abort;
    out->device_sync        = mock_sync;
    out->device_stats       = mock_stats;
    out->buf_upload         = mock_buf_upload;
    out->buf_describe       = mock_buf_describe;
    out->buf_download       = mock_buf_download;
    out->buf_release        = mock_buf_release;
    out->prog_compile       = mock_prog_compile;
    out->prog_release       = mock_prog_release;
    out->execute            = mock_execute;
    out->fence_wait         = mock_fence_wait;
    out->fence_release      = mock_fence_release;
    out->dlpack_import_copy         = mock_dlpack_import_copy;
    out->dlpack_export              = mock_dlpack_export;
    out->dlpack_import_copy_bounded = mock_dlpack_import_copy_bounded;
    return KA_OK;
}
