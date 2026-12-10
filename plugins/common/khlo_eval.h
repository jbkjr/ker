#ifndef KER_KHLO_EVAL_H
#define KER_KHLO_EVAL_H

/* Pure C11 deterministic CPU evaluator for parsed KhloModule graphs.
 * Thread-safe (no mutable globals), supports all 7 Ker dtypes and all 37 ops.
 * Shared by rt_device ("reference") and plugins/ker_pjrt_cpu_ref. */

#include "khlo_parse.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const void *data;
    size_t      nbytes;
    KhloType    type;
} KhloBufView;

typedef struct {
    void    *data;
    size_t   nbytes;
    KhloType type;
} KhloBufMut;

/* Execute mod->entry given n_inputs input buffers, writing n_outputs freshly
 * malloc'd output buffers into out_bufs[i].data (caller owns or passes pre-allocated
 * buffer if out_bufs[i].data != NULL && out_bufs[i].nbytes == expected).
 * Returns KA_OK (0) on success, else a KaStatus error code. */
int32_t khlo_eval_module(const KhloModule *mod,
                         const KhloBufView *inputs, uint32_t n_inputs,
                         KhloBufMut *outputs, uint32_t n_outputs,
                         char *err_buf, size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* KER_KHLO_EVAL_H */
