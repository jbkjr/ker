#if defined(__APPLE__)
# ifndef _DARWIN_C_SOURCE
#  define _DARWIN_C_SOURCE 1
# endif
#else
# ifndef _POSIX_C_SOURCE
#  define _POSIX_C_SOURCE 200809L
# endif
#endif

#include "../ker_pjrt/pjrt_c_api.h"
#include "../common/khlo_parse.h"
#include "../common/khlo_eval.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* =========================================================================
 * OpenXLA PJRT C-API v0 Reference CPU Provider (Async Worker + Jitter Mode)
 * ========================================================================= */

struct PJRT_Error {
    PJRT_Error_Code code;
    char            msg[256];
};

static PJRT_Error *make_err(PJRT_Error_Code code, const char *msg) {
    PJRT_Error *e = (PJRT_Error *)calloc(1u, sizeof *e);
    if (!e) return NULL;
    e->code = code;
    snprintf(e->msg, sizeof e->msg, "%s", msg ? msg : "pjrt_cpu_ref error");
    return e;
}

struct PJRT_Event {
    _Atomic int64_t refcnt;
    pthread_mutex_t mu;
    pthread_cond_t  cond;
    int             ready;
    PJRT_Error_Code err_code;
    char            err_msg[256];
};

static PJRT_Event *ev_new(int already_ready) {
    PJRT_Event *ev = (PJRT_Event *)calloc(1u, sizeof *ev);
    if (!ev) return NULL;
    atomic_init(&ev->refcnt, 1);
    pthread_mutex_init(&ev->mu, NULL);
    pthread_cond_init(&ev->cond, NULL);
    ev->ready = already_ready;
    ev->err_code = PJRT_Error_Code_OK;
    return ev;
}

static void ev_retain(PJRT_Event *ev) {
    if (ev) atomic_fetch_add_explicit(&ev->refcnt, 1, memory_order_relaxed);
}

static void ev_release(PJRT_Event *ev) {
    if (!ev) return;
    if (atomic_fetch_sub_explicit(&ev->refcnt, 1, memory_order_acq_rel) == 1) {
        pthread_cond_destroy(&ev->cond);
        pthread_mutex_destroy(&ev->mu);
        free(ev);
    }
}

static void ev_complete(PJRT_Event *ev, PJRT_Error_Code code, const char *msg) {
    if (!ev) return;
    pthread_mutex_lock(&ev->mu);
    ev->err_code = code;
    if (msg && msg[0]) snprintf(ev->err_msg, sizeof ev->err_msg, "%s", msg);
    ev->ready = 1;
    pthread_cond_broadcast(&ev->cond);
    pthread_mutex_unlock(&ev->mu);
}

static PJRT_Error_Code ev_wait(PJRT_Event *ev, char err_msg[256]) {
    if (!ev) return PJRT_Error_Code_OK;
    pthread_mutex_lock(&ev->mu);
    while (!ev->ready) pthread_cond_wait(&ev->cond, &ev->mu);
    PJRT_Error_Code code = ev->err_code;
    if (err_msg) memcpy(err_msg, ev->err_msg, 256u);
    pthread_mutex_unlock(&ev->mu);
    return code;
}

/* Refcounted backing memory shared safely between PJRT_Buffer and async worker jobs */
typedef struct RefMem {
    _Atomic int64_t refcnt;
    void           *data;
    size_t          nbytes;
    KhloType        type;
    PJRT_Event     *ready_ev; /* retained: worker waits on producer event before reading! */
} RefMem;

static RefMem *refmem_new(const KhloType *ty, size_t nbytes, PJRT_Event *ready_ev) {
    RefMem *m = (RefMem *)calloc(1u, sizeof *m);
    if (!m) return NULL;
    m->data = calloc(1u, nbytes ? nbytes : 1u);
    if (!m->data) { free(m); return NULL; }
    atomic_init(&m->refcnt, 1);
    m->nbytes = nbytes;
    m->type = *ty;
    m->ready_ev = ready_ev;
    if (ready_ev) ev_retain(ready_ev);
    return m;
}

static void refmem_retain(RefMem *m) {
    if (m) atomic_fetch_add_explicit(&m->refcnt, 1, memory_order_relaxed);
}

static void refmem_release(RefMem *m) {
    if (!m) return;
    if (atomic_fetch_sub_explicit(&m->refcnt, 1, memory_order_acq_rel) == 1) {
        ev_release(m->ready_ev);
        free(m->data);
        free(m);
    }
}

struct PJRT_Buffer {
    RefMem *mem;
};

struct PJRT_Device {
    int id;
};

struct PJRT_LoadedExecutable {
    _Atomic int64_t refcnt;
    PJRT_Client    *client;
    KhloModule     *mod;
};

static void exec_retain(PJRT_LoadedExecutable *ex) {
    if (ex) atomic_fetch_add_explicit(&ex->refcnt, 1, memory_order_relaxed);
}

static void exec_release(PJRT_LoadedExecutable *ex) {
    if (!ex) return;
    if (atomic_fetch_sub_explicit(&ex->refcnt, 1, memory_order_acq_rel) == 1) {
        khlo_module_free(ex->mod);
        free(ex);
    }
}

typedef struct WorkerJob {
    PJRT_LoadedExecutable *exec; /* retained */
    RefMem               **inputs;
    uint32_t               n_inputs;
    RefMem               **outputs;
    uint32_t               n_outputs;
    PJRT_Event            *done_ev; /* retained */
    struct WorkerJob      *next;
} WorkerJob;

struct PJRT_Client {
    PJRT_Device     dev0;
    PJRT_Device    *dev_ptr;
    pthread_mutex_t mu;
    pthread_cond_t  cond;
    pthread_t       worker;
    int             shutdown;
    int             jitter_enabled;
    uint64_t        jitter_rng;
    WorkerJob      *q_head;
    WorkerJob      *q_tail;
};

static void *worker_main(void *arg) {
    PJRT_Client *cl = (PJRT_Client *)arg;
    for (;;) {
        pthread_mutex_lock(&cl->mu);
        while (!cl->q_head && !cl->shutdown) pthread_cond_wait(&cl->cond, &cl->mu);
        if (!cl->q_head && cl->shutdown) {
            pthread_mutex_unlock(&cl->mu);
            break;
        }
        WorkerJob *job = cl->q_head;
        cl->q_head = job->next;
        if (!cl->q_head) cl->q_tail = NULL;
        int jitter = cl->jitter_enabled;
        uint64_t r = cl->jitter_rng;
        if (jitter) {
            r ^= r << 13; r ^= r >> 7; r ^= r << 17;
            cl->jitter_rng = r;
        }
        pthread_mutex_unlock(&cl->mu);

        /* Wait for all input producer events before reading input bytes */
        PJRT_Error_Code in_err = PJRT_Error_Code_OK;
        char err_msg[256] = {0};
        for (uint32_t i = 0; i < job->n_inputs; i++) {
            if (job->inputs[i]->ready_ev) {
                PJRT_Error_Code ec = ev_wait(job->inputs[i]->ready_ev, err_msg);
                if (ec != PJRT_Error_Code_OK && in_err == PJRT_Error_Code_OK) in_err = ec;
            }
        }

        if (jitter) {
            long delay_ns = (long)(50000ULL + (r % 250000ULL)); /* 50..300 us */
            struct timespec ts = { 0, delay_ns };
            nanosleep(&ts, NULL);
        }

        if (in_err != PJRT_Error_Code_OK) {
            ev_complete(job->done_ev, in_err, err_msg);
        } else {
            KhloBufView *views = job->n_inputs ? (KhloBufView *)calloc(job->n_inputs, sizeof *views) : NULL;
            KhloBufMut  *muts  = job->n_outputs ? (KhloBufMut *)calloc(job->n_outputs, sizeof *muts) : NULL;
            if ((job->n_inputs && !views) || (job->n_outputs && !muts)) {
                ev_complete(job->done_ev, PJRT_Error_Code_RESOURCE_EXHAUSTED, "worker oom");
            } else {
                for (uint32_t i = 0; i < job->n_inputs; i++) {
                    views[i].data   = job->inputs[i]->data;
                    views[i].nbytes = job->inputs[i]->nbytes;
                    views[i].type   = job->inputs[i]->type;
                }
                for (uint32_t o = 0; o < job->n_outputs; o++) {
                    muts[o].data   = job->outputs[o]->data;
                    muts[o].nbytes = job->outputs[o]->nbytes;
                    muts[o].type   = job->outputs[o]->type;
                }
                int32_t rc = khlo_eval_module(job->exec->mod, views, job->n_inputs,
                                              muts, job->n_outputs, err_msg, sizeof err_msg);
                if (rc == KA_OK) ev_complete(job->done_ev, PJRT_Error_Code_OK, NULL);
                else ev_complete(job->done_ev, PJRT_Error_Code_INTERNAL, err_msg);
            }
            free(views);
            free(muts);
        }

        for (uint32_t i = 0; i < job->n_inputs; i++) refmem_release(job->inputs[i]);
        for (uint32_t o = 0; o < job->n_outputs; o++) refmem_release(job->outputs[o]);
        free(job->inputs);
        free(job->outputs);
        exec_release(job->exec);
        ev_release(job->done_ev);
        free(job);
    }
    return NULL;
}

/* =========================================================================
 * PJRT_Api Function Implementations
 * ========================================================================= */

static uint32_t pjrt_type_to_ka(PJRT_Buffer_Type pt) {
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

static PJRT_Buffer_Type ka_type_to_pjrt(uint32_t dt) {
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

static void ref_error_destroy(PJRT_Error_Destroy_Args *args) {
    if (args) free(args->error);
}

static void ref_error_message(PJRT_Error_Message_Args *args) {
    if (!args || !args->error) return;
    args->message = args->error->msg;
    args->message_size = strlen(args->error->msg);
}

static PJRT_Error *ref_error_get_code(PJRT_Error_GetCode_Args *args) {
    if (!args || !args->error) return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "null error");
    args->code = args->error->code;
    return NULL;
}

static PJRT_Error *ref_event_destroy(PJRT_Event_Destroy_Args *args) {
    if (args && args->event) ev_release(args->event);
    return NULL;
}

static PJRT_Error *ref_event_is_ready(PJRT_Event_IsReady_Args *args) {
    if (!args || !args->event) return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "null event");
    pthread_mutex_lock(&args->event->mu);
    args->is_ready = (args->event->ready != 0);
    pthread_mutex_unlock(&args->event->mu);
    return NULL;
}

static PJRT_Error *ref_event_error(PJRT_Event_Error_Args *args) {
    if (!args || !args->event) return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "null event");
    pthread_mutex_lock(&args->event->mu);
    PJRT_Error_Code c = args->event->err_code;
    char msg[256];
    memcpy(msg, args->event->err_msg, sizeof msg);
    pthread_mutex_unlock(&args->event->mu);
    if (c == PJRT_Error_Code_OK) return NULL;
    return make_err(c, msg);
}

static PJRT_Error *ref_event_await(PJRT_Event_Await_Args *args) {
    if (!args || !args->event) return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "null event");
    char msg[256] = {0};
    PJRT_Error_Code c = ev_wait(args->event, msg);
    if (c == PJRT_Error_Code_OK) return NULL;
    return make_err(c, msg);
}

static PJRT_Error *ref_client_create(PJRT_Client_Create_Args *args) {
    if (!args) return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "null args");
    PJRT_Client *cl = (PJRT_Client *)calloc(1u, sizeof *cl);
    if (!cl) return make_err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "client oom");
    cl->dev0.id = 0;
    cl->dev_ptr = &cl->dev0;
    pthread_mutex_init(&cl->mu, NULL);
    pthread_cond_init(&cl->cond, NULL);
    const char *jenv = getenv("KER_PJRT_REF_JITTER");
    cl->jitter_enabled = (jenv && strcmp(jenv, "1") == 0) ? 1 : 0;
    cl->jitter_rng = UINT64_C(0x9E3779B97F4A7C15);
    if (pthread_create(&cl->worker, NULL, worker_main, cl) != 0) {
        pthread_cond_destroy(&cl->cond);
        pthread_mutex_destroy(&cl->mu);
        free(cl);
        return make_err(PJRT_Error_Code_INTERNAL, "failed to create worker thread");
    }
    args->client = cl;
    return NULL;
}

static PJRT_Error *ref_client_destroy(PJRT_Client_Destroy_Args *args) {
    if (!args || !args->client) return NULL;
    PJRT_Client *cl = args->client;
    pthread_mutex_lock(&cl->mu);
    cl->shutdown = 1;
    pthread_cond_broadcast(&cl->cond);
    pthread_mutex_unlock(&cl->mu);
    pthread_join(cl->worker, NULL);
    pthread_cond_destroy(&cl->cond);
    pthread_mutex_destroy(&cl->mu);
    free(cl);
    return NULL;
}

static PJRT_Error *ref_client_platform_name(PJRT_Client_PlatformName_Args *args) {
    if (!args) return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "null args");
    static const char nm[] = "ker_pjrt_cpu_ref";
    args->platform_name = nm;
    args->platform_name_size = sizeof(nm) - 1u;
    return NULL;
}

static PJRT_Error *ref_client_addressable_devices(PJRT_Client_AddressableDevices_Args *args) {
    if (!args || !args->client) return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "null client");
    args->addressable_devices = &args->client->dev_ptr;
    args->num_addressable_devices = 1u;
    return NULL;
}

static PJRT_Error *ref_client_compile(PJRT_Client_Compile_Args *args) {
    if (!args || !args->client || !args->program || !args->program->code) {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "null compile args");
    }
    if (!args->program->format || args->program->format_size != 4u ||
        memcmp(args->program->format, "mlir", 4) != 0) {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "pjrt_cpu_ref requires format='mlir'");
    }
    KhloModule *mod = NULL;
    char perr[256] = {0};
    if (khlo_parse_module(args->program->code, args->program->code_size, &mod, perr, sizeof perr) != 0) {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, perr);
    }
    PJRT_LoadedExecutable *ex = (PJRT_LoadedExecutable *)calloc(1u, sizeof *ex);
    if (!ex) { khlo_module_free(mod); return make_err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "exec oom"); }
    atomic_init(&ex->refcnt, 1);
    ex->client = args->client;
    ex->mod = mod;
    args->executable = ex;
    return NULL;
}

static PJRT_Error *ref_client_buf_from_host(PJRT_Client_BufferFromHostBuffer_Args *args) {
    if (!args || !args->client) return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "null args");
    uint32_t dt = pjrt_type_to_ka(args->type);
    if (dt == 0u || args->num_dims > KER_ACCEL_MAX_RANK) {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "unsupported dtype or rank");
    }
    KhloType kt;
    memset(&kt, 0, sizeof kt);
    kt.dtype = dt;
    kt.rank = (uint32_t)args->num_dims;
    for (size_t i = 0; i < args->num_dims; i++) kt.dims[i] = args->dims[i];
    uint64_t nb = 0;
    if (!khlo_type_nbytes(&kt, &nb)) return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "invalid shape");

    RefMem *m = refmem_new(&kt, (size_t)nb, NULL);
    if (!m) return make_err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "buffer oom");
    if (nb > 0u && args->data) memcpy(m->data, args->data, (size_t)nb);

    PJRT_Buffer *b = (PJRT_Buffer *)calloc(1u, sizeof *b);
    if (!b) { refmem_release(m); return make_err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "buf handle oom"); }
    b->mem = m;
    args->buffer = b;
    args->done_with_host_buffer = ev_new(1);
    return NULL;
}

static PJRT_Error *ref_exec_destroy(PJRT_LoadedExecutable_Destroy_Args *args) {
    if (args && args->executable) exec_release(args->executable);
    return NULL;
}

static PJRT_Error *ref_exec_execute(PJRT_LoadedExecutable_Execute_Args *args) {
    if (!args || !args->executable || args->num_devices != 1u) {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "invalid execute args");
    }
    PJRT_LoadedExecutable *ex = args->executable;
    PJRT_Client *cl = ex->client;
    const KhloModule *mod = ex->mod;
    uint32_t nin = mod->entry.n_args;
    uint32_t nout = mod->entry.n_rets;
    if (args->num_args != (size_t)nin) {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "input arity mismatch");
    }

    PJRT_Event *done_ev = ev_new(0);
    if (!done_ev) return make_err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "event oom");

    WorkerJob *job = (WorkerJob *)calloc(1u, sizeof *job);
    if (!job) { ev_release(done_ev); return make_err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "job oom"); }
    job->inputs  = nin  ? (RefMem **)calloc(nin, sizeof *job->inputs) : NULL;
    job->outputs = nout ? (RefMem **)calloc(nout, sizeof *job->outputs) : NULL;
    if ((nin && !job->inputs) || (nout && !job->outputs)) {
        free(job->inputs); free(job->outputs); free(job); ev_release(done_ev);
        return make_err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "job arrays oom");
    }

    /* Retain all input RefMems so caller can destroy donated PJRT_Buffers immediately without racing worker! */
    PJRT_Buffer *const *in_list = args->argument_lists[0];
    for (uint32_t i = 0; i < nin; i++) {
        if (!in_list[i] || !in_list[i]->mem) {
            for (uint32_t j = 0; j < i; j++) refmem_release(job->inputs[j]);
            free(job->inputs); free(job->outputs); free(job); ev_release(done_ev);
            return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "null input buffer");
        }
        refmem_retain(in_list[i]->mem);
        job->inputs[i] = in_list[i]->mem;
    }

    /* Allocate output buffers linked to done_ev */
    PJRT_Buffer **out_list = args->output_lists[0];
    for (uint32_t o = 0; o < nout; o++) {
        const KhloType *ot = &mod->values[mod->entry.ret_ids[o]];
        uint64_t onb = 0;
        (void)khlo_type_nbytes(ot, &onb);
        RefMem *om = refmem_new(ot, (size_t)onb, done_ev);
        PJRT_Buffer *ob = om ? (PJRT_Buffer *)calloc(1u, sizeof *ob) : NULL;
        if (!om || !ob) {
            refmem_release(om);
            for (uint32_t j = 0; j < o; j++) {
                refmem_release(job->outputs[j]);
                refmem_release(out_list[j]->mem);
                free(out_list[j]);
                out_list[j] = NULL;
            }
            for (uint32_t j = 0; j < nin; j++) refmem_release(job->inputs[j]);
            free(job->inputs); free(job->outputs); free(job); ev_release(done_ev);
            return make_err(PJRT_Error_Code_RESOURCE_EXHAUSTED, "output buffer oom");
        }
        ob->mem = om;
        refmem_retain(om); /* worker's ref */
        job->outputs[o] = om;
        out_list[o] = ob;
    }

    exec_retain(ex);
    job->exec = ex;
    job->n_inputs = nin;
    job->n_outputs = nout;
    job->done_ev = done_ev; /* worker takes initial ref */

    if (args->device_complete_events) {
        ev_retain(done_ev); /* caller's ref */
        args->device_complete_events[0] = done_ev;
    }

    /* Enqueue job asynchronously onto worker thread! */
    pthread_mutex_lock(&cl->mu);
    if (cl->q_tail) cl->q_tail->next = job;
    else cl->q_head = job;
    cl->q_tail = job;
    pthread_cond_signal(&cl->cond);
    pthread_mutex_unlock(&cl->mu);

    return NULL;
}

static PJRT_Error *ref_buf_destroy(PJRT_Buffer_Destroy_Args *args) {
    if (args && args->buffer) {
        refmem_release(args->buffer->mem);
        free(args->buffer);
    }
    return NULL;
}

static PJRT_Error *ref_buf_element_type(PJRT_Buffer_ElementType_Args *args) {
    if (!args || !args->buffer || !args->buffer->mem) {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "null buffer");
    }
    args->type = ka_type_to_pjrt(args->buffer->mem->type.dtype);
    return NULL;
}

static PJRT_Error *ref_buf_dimensions(PJRT_Buffer_Dimensions_Args *args) {
    if (!args || !args->buffer || !args->buffer->mem) {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "null buffer");
    }
    args->dims = args->buffer->mem->type.dims;
    args->num_dims = args->buffer->mem->type.rank;
    return NULL;
}

static PJRT_Error *ref_buf_to_host(PJRT_Buffer_ToHostBuffer_Args *args) {
    if (!args || !args->src || !args->src->mem) {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "null buffer");
    }
    RefMem *m = args->src->mem;
    if (args->dst_size != m->nbytes) {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "dst_size mismatch");
    }
    /* Wait on producer event so CPU memcpy sees completed worker output with zero race! */
    if (m->ready_ev) {
        char msg[256] = {0};
        PJRT_Error_Code ec = ev_wait(m->ready_ev, msg);
        if (ec != PJRT_Error_Code_OK) return make_err(ec, msg);
    }
    if (m->nbytes > 0u && args->dst) memcpy(args->dst, m->data, m->nbytes);
    args->event = ev_new(1);
    return NULL;
}

static PJRT_Error *ref_buf_ready_event(PJRT_Buffer_ReadyEvent_Args *args) {
    if (!args || !args->buffer || !args->buffer->mem) {
        return make_err(PJRT_Error_Code_INVALID_ARGUMENT, "null buffer");
    }
    if (args->buffer->mem->ready_ev) {
        ev_retain(args->buffer->mem->ready_ev);
        args->event = args->buffer->mem->ready_ev;
    } else {
        args->event = ev_new(1);
    }
    return NULL;
}

static const PJRT_Api G_PJRT_API = {
    .struct_size = PJRT_STRUCT_SIZE(PJRT_Api, PJRT_Buffer_ReadyEvent),
    .extension_start = NULL,
    .pjrt_api_version = {
        .struct_size = PJRT_STRUCT_SIZE(PJRT_Api_Version, minor_version),
        .extension_start = NULL,
        .major_version = PJRT_API_MAJOR,
        .minor_version = PJRT_API_MINOR
    },
    .PJRT_Error_Destroy = ref_error_destroy,
    .PJRT_Error_Message = ref_error_message,
    .PJRT_Error_GetCode = ref_error_get_code,
    .PJRT_Event_Destroy = ref_event_destroy,
    .PJRT_Event_IsReady = ref_event_is_ready,
    .PJRT_Event_Error = ref_event_error,
    .PJRT_Event_Await = ref_event_await,
    .PJRT_Client_Create = ref_client_create,
    .PJRT_Client_Destroy = ref_client_destroy,
    .PJRT_Client_PlatformName = ref_client_platform_name,
    .PJRT_Client_AddressableDevices = ref_client_addressable_devices,
    .PJRT_Client_Compile = ref_client_compile,
    .PJRT_Client_BufferFromHostBuffer = ref_client_buf_from_host,
    .PJRT_LoadedExecutable_Destroy = ref_exec_destroy,
    .PJRT_LoadedExecutable_Execute = ref_exec_execute,
    .PJRT_Buffer_Destroy = ref_buf_destroy,
    .PJRT_Buffer_ElementType = ref_buf_element_type,
    .PJRT_Buffer_Dimensions = ref_buf_dimensions,
    .PJRT_Buffer_ToHostBuffer = ref_buf_to_host,
    .PJRT_Buffer_ReadyEvent = ref_buf_ready_event
};

__attribute__((visibility("default")))
const PJRT_Api *GetPjrtApi(void) {
    return &G_PJRT_API;
}
