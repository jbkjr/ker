#ifndef KER_ACCEL_ABI_H
#define KER_ACCEL_ABI_H

#include <stdint.h>
#include <stddef.h>

#define KER_ACCEL_ABI_MAJOR 1u
#define KER_ACCEL_ABI_MINOR 0u
#define KER_ACCEL_MAGIC     UINT64_C(0x4B45524143434C31) /* "KERACCL1" */
#define KER_ACCEL_MAX_RANK  16u
#define KER_ACCEL_NO_GUARD  UINT32_MAX

/* DType tags matching runtime_v2.h KT_DTYPE_* exactly */
enum {
    KA_DTYPE_F64  = 1,
    KA_DTYPE_I64  = 4,
    KA_DTYPE_F32  = 6,
    KA_DTYPE_BF16 = 7,
    KA_DTYPE_F16  = 8,
    KA_DTYPE_I32  = 9,
    KA_DTYPE_BOOL = 10
};

typedef enum {
    KA_OK            = 0,
    KA_E_ABI         = 1,
    KA_E_UNAVAILABLE = 2,
    KA_E_OOM         = 3,
    KA_E_DTYPE       = 4,
    KA_E_OP          = 5,
    KA_E_COMPILE     = 6,
    KA_E_SHAPE       = 7,
    KA_E_LOST        = 8,
    KA_E_TIMEOUT     = 9,
    KA_E_PROTOCOL    = 10
} KaStatus;

typedef struct KaDevice  KaDevice;
typedef struct KaProgram KaProgram;
typedef struct KaBuffer  KaBuffer;
typedef struct KaFence   KaFence;
typedef struct DLManagedTensorVersioned DLManagedTensorVersioned;

typedef struct {
    uint32_t struct_size;
    uint32_t dtype;
    uint32_t rank;
    uint32_t flags;
    int64_t  dims[KER_ACCEL_MAX_RANK];
} KaTensorDesc;

typedef struct {
    uint32_t    struct_size;
    uint32_t    flags;
    const char *target;          /* e.g. "metal:0", "pjrt:cpu_ref" */
    uint64_t    mem_limit_bytes; /* 0 = plugin default */
    void       *pjrt_get_api;    /* host-verified GetPjrtApi fn ptr for ker_pjrt, else NULL */
} KaOpenOpts;

typedef struct {
    uint32_t input_idx;
    uint32_t output_idx;
} KaAliasPair;

typedef struct {
    uint32_t           struct_size;
    uint32_t           n_inputs;
    uint32_t           n_outputs;     /* raw outputs INCLUDING trailing guard if guarded */
    uint32_t           guard_output;  /* KER_ACCEL_NO_GUARD or n_outputs - 1 */
    uint32_t           n_aliases;
    const KaAliasPair *aliases;
} KaCompileOpts;

typedef struct {
    uint64_t live_buffers;
    uint64_t live_programs;
    uint64_t live_fences;
    uint64_t live_bytes;
    uint64_t submissions;
    uint64_t donations_hit;
    uint64_t donations_miss;
    uint64_t pool_reuses;
} KaStats;

typedef struct {
    uint64_t    magic;
    uint32_t    abi_major;
    uint32_t    abi_minor;
    uint32_t    struct_size;
    uint32_t    reserved;
    const char *caps;

    int32_t (*device_open)(const KaOpenOpts *opts, KaDevice **out_dev,
                           char *err_buf, size_t err_cap);
    void    (*device_close)(KaDevice *dev);
    int32_t (*device_abort)(KaDevice *dev, uint64_t timeout_ns);
    int32_t (*device_sync)(KaDevice *dev, uint64_t timeout_ns);
    int32_t (*device_stats)(KaDevice *dev, KaStats *out_stats);

    int32_t (*buf_upload)(KaDevice *dev, const KaTensorDesc *desc,
                          const void *src, uint64_t nbytes, KaBuffer **out_buf);
    int32_t (*buf_describe)(KaBuffer *buf, KaTensorDesc *out_desc);
    int32_t (*buf_download)(KaDevice *dev, KaBuffer *buf,
                            void *dst, uint64_t nbytes);
    void    (*buf_release)(KaDevice *dev, KaBuffer *buf);

    int32_t (*prog_compile)(KaDevice *dev, const char *mlir_utf8, uint64_t mlir_len,
                            const KaCompileOpts *opts, KaProgram **out_prog,
                            char *err_buf, size_t err_cap);
    void    (*prog_release)(KaDevice *dev, KaProgram *prog);

    /* Always async (returns fence on KA_OK). donate_flags[i]=1 moves input handle ownership
     * into the plugin ONLY on KA_OK; on error, caller still owns all inputs. */
    int32_t (*execute)(KaDevice *dev, KaProgram *prog,
                       KaBuffer *const *inputs, const uint8_t *donate_flags, uint32_t n_inputs,
                       KaBuffer **outputs, uint32_t n_outputs,
                       KaFence **out_fence, char *err_buf, size_t err_cap);
    int32_t (*fence_wait)(KaDevice *dev, KaFence *fence, uint64_t timeout_ns);
    void    (*fence_release)(KaDevice *dev, KaFence *fence);

    int32_t (*dlpack_import_copy)(KaDevice *dev, DLManagedTensorVersioned *src, KaBuffer **out_buf);
    int32_t (*dlpack_export)(KaDevice *dev, KaBuffer *buf, int force_copy,
                             DLManagedTensorVersioned **out_dlm);
    int32_t (*dlpack_import_copy_bounded)(KaDevice *dev, DLManagedTensorVersioned *src,
                                          uint64_t backing_bytes, KaBuffer **out_buf);
} KerAccelV1;

typedef int32_t (*KerAccelEntryFn)(uint32_t requested_major, uint32_t out_size, KerAccelV1 *out);
int32_t ker_accel_v1_entry(uint32_t requested_major, uint32_t out_size, KerAccelV1 *out);

#endif
