#ifndef KER_RT_DEVICE_H
#define KER_RT_DEVICE_H

#include "runtime_v2.h"
#include "rt_tensor.h"
#include "ker_accel_abi.h"

/* Baked compile-time pin from root ker.caps (zero runtime env-var lookup!). */
typedef struct {
    const char *name;            /* e.g. "metal", "pjrt_ref", "reference" */
    const char *plugin_path;     /* resolved absolute path (NULL for built-in "reference") */
    const char *plugin_sha256;   /* 64 lowercase hex chars (NULL for "reference") */
    const char *manifest_path;   /* optional path (NULL for "reference") */
    const char *manifest_sha256; /* 64 lowercase hex chars (NULL for "reference") */
    const char *provider_path;   /* PJRT provider path, or NULL */
    const char *provider_sha256; /* 64 lowercase hex chars, or NULL */
    const char *target;          /* e.g. "metal:0", "pjrt:cpu_ref", "reference:0" */
    const char *expected_caps;   /* expected caps string from manifest, or NULL */
    uint32_t    abi_major;       /* must be 1 */
} KtDevicePin;

/* Baked compile-time kernel metadata emitted for each device::compile(gpu, k). */
typedef struct {
    const char        *name;
    const char        *mlir_utf8;
    uint64_t           mlir_len;
    const char        *mlir_sha256;
    uint32_t           n_inputs;
    uint32_t           n_user_outputs;
    uint32_t           has_guard;      /* 1 if trailing tensor<i1> guard is present */
    uint32_t           n_aliases;
    const KaAliasPair *aliases;
} KtKernelSpec;

/* Error codes returned to Ker DeviceError variant tags (0 = OK, 1..6 = DeviceError tags):
 *   1 = Unavailable(String)
 *   2 = Oom(String)
 *   3 = DtypeUnsupported(String)
 *   4 = OpUnsupported(String)
 *   5 = Lost(String)
 *   6 = PluginError(String)
 * On non-zero return, *out_err_msg receives an owned Ker String (KtStorage* / KtHeader*)
 * so generated C directly constructs Throw[DeviceError] without duplicating error strings! */
enum {
    KT_DEV_ERR_OK          = 0,
    KT_DEV_ERR_UNAVAILABLE = 1,
    KT_DEV_ERR_OOM         = 2,
    KT_DEV_ERR_DTYPE       = 3,
    KT_DEV_ERR_OP          = 4,
    KT_DEV_ERR_LOST        = 5,
    KT_DEV_ERR_PLUGIN      = 6
};

/* Opaque runtime handles (all Perceus-managed via KtHeader OR explicit session handle). */
typedef struct KtDeviceSession KtDeviceSession;
typedef struct KtDeviceProgram KtDeviceProgram;
typedef struct KtDeviceTensor  KtDeviceTensor;

/* Register the baked pin table on a KtCtx before running main (or per-unit init). */
void kt_device_register_pins(KtCtx *c, const KtDevicePin *pins, size_t npins);

/* Open a device by literal name. Verifies pin + openat(O_NOFOLLOW) + owner/perms + SHA-256 +
 * dev/ino match + ABI + caps + i64 guard canary + F16 dot probe.
 * Arms a KtResource abort flag on c (actual device_abort drains cleanly on trap boundary!).
 * Returns KT_DEV_ERR_OK (0) on success (*out_dev owned), else 1..6 with *out_err_msg. */
int32_t kt_device_open(KtCtx *c, const char *name, KtDeviceSession **out_dev, KtHeader **out_err_msg);

/* Normal scope-exit close (waits/drains, frees session, disarms KtResource). */
void kt_device_close(KtCtx *c, KtDeviceSession *dev);

/* Compile a static KtKernelSpec on dev (cached per session by mlir_sha256). */
int32_t kt_device_compile(KtCtx *c, KtDeviceSession *dev, const KtKernelSpec *spec,
                          KtDeviceProgram **out_prog, KtHeader **out_err_msg);
void kt_device_program_release(KtCtx *c, KtDeviceProgram *prog);

/* Copy host KtTensor -> new Perceus-owned KtDeviceTensor (rc == 1).
 * NEVER borrows host KtStorage! */
int32_t kt_device_upload(KtCtx *c, KtDeviceSession *dev, const KtTensor *host_t,
                         KtDeviceTensor **out_dt, KtHeader **out_err_msg);

/* Wait on dt's fence, copy device -> new owned host KtTensor (safe to return outside `with`). */
int32_t kt_device_download(KtCtx *c, KtDeviceSession *dev, const KtDeviceTensor *dt,
                           KtTensor **out_host_t, KtHeader **out_err_msg);

/* Perceus refcount helpers for KtDeviceTensor (decoupled from KtCtx slabs via heap-backed
 * atomic refcount + session registry so traps and DLPack pins never race slab bulk_free!). */
KtDeviceTensor *kt_dev_tensor_dup(KtDeviceTensor *dt);
void kt_dev_tensor_drop(KtCtx *c, KtDeviceTensor *dt);

/* Execute compiled program on dev.
 * - `inputs[0..n_inputs)`: borrowed if `owned_mask[i] == 0`, CONSUMED (1 ref moved) if `owned_mask[i] == 1`.
 * - When `owned_mask[i] == 1` AND `dt` is unique (`rc == 1`) AND unpinned AND matches an alias pair,
 *   rt_device sets `donate_flags[i] = 1` automatically (incrementing device_donations_hit/miss stats!).
 * - If `spec->has_guard`: synchronously waits on fence, validates scalar-Bool descriptor, downloads
 *   1 byte into `0xFF` sentinel, traps `KT_ERR_INVALID` if not 0x00/0x01, traps `KT_ERR_BOUNDS`
 *   ("bounds: tensor index") if 0x00 BEFORE publishing any user output!
 * - On KT_DEV_ERR_OK, `out_tensors[0..n_user_outputs)` receive fresh owned KtDeviceTensor* (rc==1). */
int32_t kt_device_run(KtCtx *c, KtDeviceSession *dev, KtDeviceProgram *prog,
                      KtDeviceTensor *const *inputs, const uint8_t *owned_mask, uint32_t n_inputs,
                      KtDeviceTensor **out_tensors, uint32_t n_user_outputs,
                      KtHeader **out_err_msg);

/* Sync all pending work on dev. */
int32_t kt_device_sync(KtCtx *c, KtDeviceSession *dev, KtHeader **out_err_msg);

/* Return verified capability string as a Ker String (KtHeader*). */
KtHeader *kt_device_info(KtCtx *c, KtDeviceSession *dev);

/* Query cumulative device stats for --stats reporting (live_bytes, donations, etc.). */
void kt_device_ctx_stats(const KtCtx *c, KaStats *out_stats);

/* Boundary abort drain hook called by kt_ctx_run / kt_ctx_free after longjmp/trap. */
void kt_device_ctx_drain_aborted(KtCtx *c);

/* DLPack v1.0 device interop (import always copies; export copies if force_copy!=0 else pinned READ_ONLY).
 * kt_device_dlpack_import_copy accepts OS-bounded device tensors (e.g. kDLMetal) directly and refuses
 * raw unbounded kDLCPU tensors; use kt_device_dlpack_import_copy_bounded with a verified backing byte
 * extent for kDLCPU tensors. */
int32_t kt_device_dlpack_import_copy(KtCtx *c, KtDeviceSession *dev,
                                     DLManagedTensorVersioned *src,
                                     KtDeviceTensor **out_dt, KtHeader **out_err_msg);
int32_t kt_device_dlpack_import_copy_bounded(KtCtx *c, KtDeviceSession *dev,
                                             DLManagedTensorVersioned *src,
                                             uint64_t backing_bytes,
                                             KtDeviceTensor **out_dt, KtHeader **out_err_msg);
int32_t kt_device_dlpack_export(KtCtx *c, KtDeviceSession *dev, const KtDeviceTensor *dt,
                                int force_copy, DLManagedTensorVersioned **out_dlm,
                                KtHeader **out_err_msg);

/* v1.2: per-KtCtx auxiliary device state (replaces _Thread_local KtC11Dev in emitted C)
 * and embedder/bindgen session & tensor validation helpers. */
typedef void (*KtDeviceAuxDrainFn)(KtCtx *c, void *aux, int is_ctx_free);
void *kt_device_ctx_get_aux(KtCtx *c);
void  kt_device_ctx_set_aux(KtCtx *c, void *aux, KtDeviceAuxDrainFn drain_fn);
const char *kt_device_set_last_error(KtCtx *c, KtHeader *err_str, const char *fallback);

int kt_device_session_valid(const KtCtx *c, const KtDeviceSession *dev);
int kt_device_tensor_valid(const KtCtx *c, const KtDeviceTensor *dt);
int kt_device_tensor_valid_for(const KtCtx *c, const KtDeviceSession *dev, const KtDeviceTensor *dt);
const char *kt_device_caps_cstr(const KtCtx *c, const KtDeviceSession *dev);
int32_t kt_device_dlpack_device(const KtCtx *c, const KtDeviceSession *dev, int32_t *out_type, int32_t *out_id);
int32_t kt_device_compile_cached(KtCtx *c, KtDeviceSession *dev, const KtKernelSpec *spec,
                                 KtDeviceProgram **out_prog, KtHeader **out_err_msg);
int32_t kt_device_tensor_meta(const KtCtx *c, const KtDeviceSession *dev, const KtDeviceTensor *dt,
                              uint16_t *out_dtype, uint32_t *out_ndim,
                              int64_t *out_shape, uint32_t shape_cap);
int32_t kt_device_session_stats(const KtCtx *c, const KtDeviceSession *dev, KaStats *out_stats);

#endif
