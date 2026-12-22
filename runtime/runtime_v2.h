#ifndef KER_RUNTIME_V2_H
#define KER_RUNTIME_V2_H
#include <stdint.h>
#include <stddef.h>
enum { K_OK=0, K_ABORT=1, K_YIELD=2, K_TRAP=3 };
typedef struct KtCtx KtCtx;
KtCtx *kt_ctx_new(void);
/* A context is single-threaded: use it, and free it, on one thread at a
 * time, never while a call into it is running on another thread (the
 * runtime does not detect that; it is undefined behaviour). */
void kt_ctx_free(KtCtx *);
int32_t kt_ctx_poisoned(const KtCtx *);
/* Diagnostic message is static storage; all out-parameters may be NULL. */
int32_t kt_ctx_error(const KtCtx *, uint32_t *, uint32_t *, const char **);
/* Per-context isolate memory cap (SIZE_MAX = unlimited; enforced in slab_alloc). */
void kt_ctx_set_memory_limit(KtCtx *, size_t max_bytes);
/* Enable/disable RuntimeStats.bench_report_stats output (default 0 = disabled). */
void kt_ctx_set_stats_enabled(KtCtx *, int enabled);
/* Per context: 0 makes every storage update copy (`--no-reuse`; default 1). */
void kt_ctx_set_storage_reuse(KtCtx *, int enabled);
/* An object a `--shared` export returned (a Ker value other than a string,
 * byte string or Float array). The handle stays valid until it is passed to
 * kt_handle_drop, once, on the context that returned it. */
typedef struct KtOpaqueHandle KtOpaqueHandle;
/* Releases a handle: NULL is a no-op (KT_STATUS_OK). A handle that this
 * context does not own (already dropped, from another context, or not a
 * handle) is a trap: KT_STATUS_TRAP, the context is poisoned with
 * KT_ERR_INVALID and the handle is left untouched. */
int32_t kt_handle_drop(KtCtx *, KtOpaqueHandle *);
/* Embedders may define KER_RT_EMBEDDER_ONLY before including this header.
 * Generated C uses the default private ABI exposed below. */
#ifndef KER_RT_EMBEDDER_ONLY
#include <stdatomic.h>
#include <string.h>
#include <setjmp.h>
#include <limits.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
typedef struct { _Atomic int64_t rc; uint32_t desc_id; uint16_t tag, flags; } KtHeader;
typedef struct { uint32_t bytes, align, nstrong, scan_kind; } KtTypeDesc;
typedef struct { uint64_t tag; union { int64_t i; double f; KtHeader *p; } u; } KtValue;
typedef struct { uint32_t code, span; const char *static_message; } KtError;
typedef struct KtPrompt KtPrompt;
typedef struct KtResource KtResource;
typedef struct KtBoundary KtBoundary;
typedef struct KtTask KtTask;
typedef struct KtSlab KtSlab;
typedef struct KtImage KtImage;
typedef struct KtLease KtLease;
typedef struct KtShape KtShape;
typedef struct { KtPrompt *target; uint64_t generation; uint32_t op; KtHeader *packet; } KtAbort;
typedef struct KtCont KtCont;
typedef struct KtContFrame KtContFrame;
/* Most operation arguments a K_YIELD carries inline; an operation with more
 * packs them into one heap value. */
#define KT_YIELD_MAX_ARGS 8u
/* The yield in flight while c->status == K_YIELD (see kt_yield_start). It
 * owns args[0..nargs) and the frames captured so far: frames is the head of
 * the chain, the outermost frame pushed so far. */
typedef struct {
    KtPrompt *target; uint64_t generation; KtContFrame *frames;
    uint32_t op, nargs; KtValue args[KT_YIELD_MAX_ARGS];
} KtYield;
/* A stack of scope entries, malloc-owned outside the KtSlab. */
typedef struct { char *at; size_t len, cap; } KtCapsScope;
struct KtCtx {
    const KtImage *image; KtSlab *slab; KtPrompt *prompts; KtResource *resources;
    KtBoundary *boundary, *finalizer_boundary; KtTask *task; KtAbort abort;
    KtError error, deferred_trap;
    uint64_t sip_key[2], rng[4], next_generation; uintptr_t stack_low, stack_high;
    uint32_t status; uint8_t poisoned, active, embedded, draining, finalizer_trapped;
    uint8_t stats_enabled, storage_reuse_off, stack_auto;
    KtValue *globals; size_t nglobals;
    KtYield yield; /* v0.3: appended so earlier field offsets are unchanged */
    /* v0.3 (appended): a handler state handed to the head frame of the
     * continuation being resumed (kt_cont_set_resume_state). */
    KtValue resume_state; uint32_t has_resume_state;
    /* Per-context host-issued handle table (open-addressed hash table,
     * power-of-2 capacity, backward-shift deletion). Tracks every handle
     * (immortal rc == 0 and heap rc != 0) handed to the host, its live
     * issue count, and its canonical Ker type tag (0 for untyped/tensor). */
    struct KtHostHandle *host_handles; size_t host_handles_len, host_handles_cap;
    /* v1.1 (appended): optional device runtime hook registered ONLY when rt_device.o is linked.
     * Keeps libkerrt.a 100% free of dlopen or GPU symbols! */
    void *device_state;
    void (*device_drain_fn)(KtCtx *);
    /* v1.2 (appended): the program's `Args` and `Env`, malloc-owned outside
     * the KtSlab: a trap's bulk_free never touches them, kt_ctx_free frees
     * them and kt_ctx_new_child copies them for isolates. host_argv holds
     * host_argc NUL-terminated copies of argv[1..] (kt_ctx_set_args);
     * host_env holds host_env_len "NAME=VALUE" copies, NULL-terminated
     * (kt_ctx_inherit_env snapshots the process environment;
     * kt_ctx_set_env installs an embedder's, host_env_isolated = 1, which
     * spawned children then start from instead of the process's). With no
     * environment set, every variable reads as unset. */
    int host_argc; char **host_argv;
    char **host_env; size_t host_env_len; int host_env_isolated;
    /* v1.2 Wave 3 (appended): the context's foreign-handle table
     * (rt_ffi.c), malloc-owned outside the KtSlab. The hooks are set when
     * the first handle is bound, so runtime_v2.o links without rt_ffi.o:
     * ffi_release_fn runs when a KT_D_FOREIGN box's count reaches zero and
     * ffi_free_fn frees the table in kt_ctx_free (after the resource
     * drain has released every live handle). */
    void *ffi_table;
    void (*ffi_release_fn)(KtCtx *, KtHeader *);
    void (*ffi_free_fn)(KtCtx *);
    /* v1.2 Wave 6A (appended): the dynamic `ker.caps` scope
     * (src/pkg/scope.rs), the restricted packages whose code is active on
     * this context's stack (kt_caps_dyn_*), and the last token it gave out.
     * A child context (isolate, pool worker) starts with a copy. */
    KtCapsScope caps_scope; uint64_t caps_last;
    /* Worker/isolate default stack guard margins inherited by child contexts. */
    size_t stack_want_margin, stack_min_margin;
    /* The keys this context may still give to scoped prompts (kt_prompt_key). */
    uint64_t prompt_key_next, prompt_key_end;
};
/* borrows (v0.6: atomic, same size and offset): outstanding read borrows,
 * e.g. a parallel map's workers. A borrowed storage is never updated in
 * place (kt_storage_donatable). */
typedef struct {
    _Alignas(64) KtHeader h; KtLease *lease; void *data;
    uint64_t bytes, capacity, epoch; _Atomic uint32_t borrows; uint16_t dtype, flags;
} KtStorage;
typedef struct { KtHeader h; KtStorage *storage; KtShape *shape;
                 uint64_t byte_offset; uint32_t ndim, flags; } KtTensor;
typedef struct { KtHeader h; KtHeader *tail; int64_t head; } KtCons;
_Static_assert(CHAR_BIT==8 && sizeof(void*)==8, "64-bit ABI");
_Static_assert(sizeof(float)==4 && FLT_RADIX==2 && FLT_MANT_DIG==24 &&
               sizeof(double)==8 && DBL_MANT_DIG==53 && DBL_MAX_EXP==1024, "IEEE floats");
_Static_assert(sizeof(KtHeader)==16, "header ABI");
_Static_assert(offsetof(KtHeader,rc)==0 && offsetof(KtHeader,desc_id)==8 &&
               offsetof(KtHeader,tag)==12 && offsetof(KtHeader,flags)==14, "header offsets");
_Static_assert(sizeof(KtStorage)==64 && _Alignof(KtStorage)==64, "storage ABI");
_Static_assert(offsetof(KtStorage,h)==0 && offsetof(KtStorage,lease)==16 &&
               offsetof(KtStorage,data)==24 && offsetof(KtStorage,bytes)==32 &&
               offsetof(KtStorage,capacity)==40 && offsetof(KtStorage,epoch)==48 &&
               offsetof(KtStorage,borrows)==56 && offsetof(KtStorage,dtype)==60 &&
               offsetof(KtStorage,flags)==62, "storage offsets");
_Static_assert(sizeof(KtCons)==32 && sizeof(KtValue)==16, "value ABI");

enum { KT_UNIT, KT_INT, KT_FLOAT, KT_REF };
enum { KT_SCAN_FIXED, KT_SCAN_STORAGE, KT_SCAN_DICT, KT_SCAN_PAGE,
       KT_SCAN_SORTED, KT_SCAN_NODE, KT_SCAN_SHAPE, KT_SCAN_LEASE, KT_SCAN_TENSOR, KT_SCAN_ORD,
       KT_SCAN_CONT, KT_SCAN_CONT_FRAME, KT_SCAN_DEV_HANDLE, KT_SCAN_FOREIGN };
enum { KT_D_CONS, KT_D_STORAGE, KT_D_DICT, KT_D_PAGE, KT_D_SORTED,
       KT_D_NODE, KT_D_SHAPE, KT_D_LEASE, KT_D_TENSOR, KT_D_ORD, KT_D_BUILTIN_COUNT };
enum {
    KT_DTYPE_F64=1, KT_DTYPE_STRING=2, KT_DTYPE_BYTES=3, KT_DTYPE_I64=4, KT_DTYPE_VAL=5,
    KT_DTYPE_F32=6, KT_DTYPE_BF16=7, KT_DTYPE_F16=8, KT_DTYPE_I32=9, KT_DTYPE_BOOL=10
};
/* INLINE: payload immediately follows the header in the same allocation.
 * OUTLINE: payload is an independent 64B-aligned atomic-refcounted heap buffer
 * freed when the storage (and any cross-thread export) drops.
 * Otherwise data is externally owned (e.g. by the optional lease). */
enum { KT_STORAGE_INLINE=1, KT_STORAGE_OUTLINE=2, KT_STORAGE_SHARED=4 };
/* Tensor layout flags computed by kt_tensor_new:
 * INJECTIVE: no two distinct in-bounds coordinates map to the same byte offset.
 * CANONICAL: byte_offset == 0, C-contiguous positive strides matching dims,
 *            and numel * elem_sz == storage->bytes. */
enum { KT_TENSOR_INJECTIVE=1u, KT_TENSOR_CANONICAL=2u };
enum {
    KT_ERR_OOM=1, KT_ERR_OVERFLOW, KT_ERR_INVALID, KT_ERR_THREAD,
    KT_ERR_BOUNDS, KT_ERR_CONTRACT, KT_ERR_DIVZERO, KT_ERR_KEY,
    KT_ERR_IO, KT_ERR_EXPLICIT, KT_ERR_CONVERSION, KT_ERR_STACK,
    /* v0.3 (appended): a one-shot continuation resumed twice; a continuation
     * resumed after its prompt exited, was unwound or was reused (ABA). */
    KT_ERR_CONT_CONSUMED, KT_ERR_CONT_EXPIRED,
    /* v0.3 (appended): a `Throw.throw` no handler caught (exit code 1, like
     * the evaluator's E_UNHANDLED_THROW). */
    KT_ERR_UNCAUGHT_THROW
};
/* Non-trapping host/directory I/O status codes (0 = success). */
enum {
    KT_IO_OK=0, KT_IO_NOT_FOUND=1, KT_IO_PERMISSION_DENIED=2,
    KT_IO_PATH_ESCAPE=3, KT_IO_ALREADY_EXISTS=4, KT_IO_INVALID_INPUT=5,
    KT_IO_OTHER=6
};
enum { KT_LEASE_EXCLUSIVE=1, KT_LEASE_IMMUTABLE=2 };
struct KtImage { const KtTypeDesc *descs; uint32_t ndescs; };
struct KtLease { KtHeader h; KtHeader *producer; uint64_t device, fence, epoch;
                 _Atomic uint32_t released; uint32_t flags; };
_Static_assert(sizeof(_Atomic uint32_t)==4 && _Alignof(_Atomic uint32_t)==4, "lease atomic ABI");
struct KtShape { KtHeader h; uint32_t ndim, reserved; int64_t dims_strides[]; };
struct KtBoundary { jmp_buf jump; KtBoundary *outer; KtPrompt *saved_prompts; };
typedef void (*KtNativeRelease)(void *); /* trusted native, non-reentrant, noexcept */
typedef void (*KtEntry)(KtCtx *, void *);
typedef struct {
    uint64_t allocations, reuses, frees, node_copies, system_allocations, live_blocks;
    uint64_t adt_allocs, adt_reuses, live_bytes;
    /* v0.3 (appended): KtCont and KtContFrame objects allocated, and the
     * frames among them served from the context's frame cache. Both are also
     * counted in allocations. */
    uint64_t cont_allocs, cont_frame_reuses;
    /* Runtime-wide gauges, independent of this context's slab counters. */
    uint64_t shared_cells, snapshot_bytes;
} KtStats;
/* Runs entry under a trap boundary. When stack_low is 0 (a shared-library
 * host thread) it is set for the run from the thread's own stack bounds,
 * keeping want_margin bytes (at least min_margin) below the limit for the
 * deepest checked frame and the runtime's trap path, then reset to 0.
 * A margin of 0 means the context's own (kt_ctx_set_stack_margins), else
 * 1 MiB wanted and 256 KiB at least; kt_ctx_run passes 0 for both. */
int32_t kt_ctx_run(KtCtx *, KtEntry, void *);
int32_t kt_ctx_run_margin(KtCtx *, KtEntry, void *, size_t want_margin, size_t min_margin);
void kt_ctx_set_stack_margins(KtCtx *, size_t want_margin, size_t min_margin);
/* Lowest and highest address of the calling thread's stack (1 if known). */
int kt_thread_stack_bounds(uintptr_t *lo, uintptr_t *hi);
void kt_ctx_abort_discard(KtCtx *);
/* Run a language finally block during finalizer drain. A trap inside it is
 * fatal like any other (kt_trap): the context is poisoned, nothing further
 * runs in it, and control returns to the enclosing kt_ctx_run boundary. */
int32_t kt_finalizer_run(KtCtx *, KtEntry, void *);
void kt_finalizer_finish(KtCtx *);
_Noreturn void kt_trap(KtCtx *, uint32_t, uint32_t, const char *);
/* Traps KT_ERR_UNCAUGHT_THROW with "Uncaught error: <msg>" (msg: a borrowed
 * String storage, or NULL when the thrown value is not a string). */
_Noreturn void kt_trap_uncaught_throw(KtCtx *, uint32_t span, const KtHeader *msg);
/* A private, zero-length Bytes representation under opaque Shared. Each
 * context owns a local Perceus box. Only the underlying owner is portable.
 * The callback keeps runtime_v2 and rt_async linkable without rt_rcu. */
typedef struct KtSharedOwner {
    _Atomic size_t refs;
    void (*destroy)(struct KtSharedOwner *);
} KtSharedOwner;
typedef struct {
    KtStorage storage;
    KtSharedOwner *owner;
    KtResource *guard;
} KtSharedBox;
KtSharedBox *kt_shared_reserve(KtCtx *);
void kt_shared_bind(KtCtx *, KtSharedBox *, KtSharedOwner *); /* consumes one reference */
void kt_shared_retain(KtSharedOwner *);
void kt_shared_release(void *);
void kt_shared_account(int64_t cells, int64_t bytes);
int64_t kt_task_scope(KtCtx *);
KtResource *kt_resource_reserve(KtCtx *);
void kt_resource_arm(KtCtx *, KtResource *, KtNativeRelease, void *);
void kt_resource_arm_fd(KtCtx *, KtResource *, int);
void kt_resource_arm_lock(KtCtx *, KtResource *, pthread_mutex_t *);
void kt_resource_disarm(KtCtx *, KtResource *);
void kt_resource_drain(KtCtx *);
KtStats kt_stats(const KtCtx *);
/* Test profile only: set before creating live objects, never rekey a live map. */
void kt_ctx_set_sip_key(KtCtx *, uint64_t, uint64_t);
void kt_fail_after(KtCtx *, uint64_t); /* deterministic allocation fault injection */
void kt_ctx_set_image(KtCtx *, const KtImage *); /* before allocating; custom ids >= builtins */
size_t kt_ctx_memory_limit(const KtCtx *);
void kt_ctx_set_error(KtCtx *, uint32_t code, uint32_t span, const char *static_message);
KtHeader *kt_alloc(KtCtx *, uint32_t, uint16_t);
void kt_retain(KtCtx *, KtHeader *);
/* Is h a live object allocated by this context's heap (not freed, not a
 * reuse token, not another context's)? Never dereferences h before the
 * address is found inside one of the context's own allocations. Immortal
 * static objects are not heap objects: callers accept those separately. */
int kt_ctx_owns_header(const KtCtx *, const KtHeader *);
/* Record that an export or DLPack bridge handed handle h (immortal or heap)
 * to the host, with optional canonical Ker type tag (0 for untyped/tensor). */
void kt_handle_issue(KtCtx *, const KtHeader *);
void kt_handle_issue_typed(KtCtx *, const KtHeader *, uint64_t type_tag);
/* Whether h is a live host handle issued by this context and not yet dropped. */
int kt_handle_valid(const KtCtx *, const KtHeader *);
/* Whether h is a live host handle this context issued with type_tag
 * (type_tag == 0 matches any live host handle). One object may have been
 * issued with several tags; it matches each of them while any of its handles
 * is live. */
int kt_handle_valid_typed(const KtCtx *, const KtHeader *, uint64_t type_tag);
/* Release one host handle inside an active kt_ctx_run frame; traps with
 * KT_ERR_INVALID if h is not an active host handle of this context. */
void kt_handle_release(KtCtx *, KtHeader *);
void kt_drop(KtCtx *, KtHeader *);
void kt_drop_slow(KtCtx *, KtHeader *);
void kt_mark_shared(KtCtx *, KtHeader *); /* exclusive graph access */
int kt_unique(const KtHeader *);
KtHeader *kt_drop_reuse(KtCtx *, KtHeader *);
KtHeader *kt_alloc_reuse(KtCtx *, KtHeader *, uint32_t, uint16_t);
void kt_free_token(KtCtx *, KtHeader *);
KtCons *kt_cons(KtCtx *, KtHeader *, int64_t);
size_t kt_dtype_size(uint16_t dtype);
KtStorage *kt_storage_new(KtCtx *, uint16_t, const void *, size_t);
KtStorage *kt_storage_new_outline(KtCtx *, uint16_t, const void *, size_t);
KtStorage *kt_storage_new_tensor(KtCtx *, uint16_t, const void *, size_t);
void *kt_storage_outline_retain(const KtStorage *);
void kt_storage_outline_release(void *);
void kt_stats_record_reuse(KtCtx *);
int kt_storage_donatable(const KtStorage *);
const double *kt_array_f64(const KtStorage *, size_t *);
KtShape *kt_shape_new(KtCtx *, uint32_t, const int64_t *, const int64_t *);
KtTensor *kt_tensor_new(KtCtx *, KtStorage *, KtShape *, uint64_t);
void kt_rng_seed(KtCtx *, uint64_t);
uint64_t kt_rng_next(KtCtx *);
uint64_t kt_float_canonical(double);
uint64_t kt_float_order(double);
uint64_t kt_siphash13(const uint64_t key[2], const void *, size_t);

/* One definition for hot operations. Generated units see the bodies
 * even without LTO. runtime_v2.c still exports every ABI symbol. */
#ifdef KT_RUNTIME_IMPL
#define KT_RT_INLINE
#else
#define KT_RT_INLINE static inline
#endif
KT_RT_INLINE KtValue kt_int(int64_t i) { return (KtValue){KT_INT,{.i=i}}; }
KT_RT_INLINE KtValue kt_float(double f) { return (KtValue){KT_FLOAT,{.f=f}}; }
KT_RT_INLINE KtValue kt_ref(KtHeader *p) { return (KtValue){KT_REF,{.p=p}}; }
KT_RT_INLINE KtValue kt_unit(void) { return (KtValue){KT_UNIT,{.i=0}}; }
void kt_value_retain(KtCtx *, KtValue);
void kt_value_drop(KtCtx *, KtValue);
typedef enum { KT_KEY_INT, KT_KEY_FLOAT, KT_KEY_STRING, KT_KEY_BYTES, KT_KEY_GENERIC } KtKeyKind;
typedef int (*KtCompare)(KtValue, KtValue, const void *);
typedef uint64_t (*KtHash)(const uint64_t[2], KtValue, const void *);
typedef struct {
    KtHeader h; /* rc=0 for immortal evidence; managed heap evidence uses KT_D_ORD */
    KtKeyKind kind; KtCompare cmp; KtHash hash;
    const void *data; KtHeader *data_owner; /* optional strong owner for heap captures */
} KtOrd;
_Static_assert(offsetof(KtOrd,h)==0, "Ord header ABI");
/* Retains data_owner (if non-NULL); unowned data must outlive the evidence.
 * Immortal evidence may only refer to immortal/static data. */
KtOrd *kt_ord_new(KtCtx *, KtKeyKind, KtCompare, KtHash, const void *, KtHeader *data_owner);
/* Dicts are homogeneous in KtValue tag, including generic Ord keys.
 * Raw slots preserve the original representations, not canonical hash bits.
 * hash_and_live stores the live bit in bit 63 and the lower 63 hash bits. */
typedef struct { uint64_t key_raw, val_raw, hash_and_live; } KtDictEntry;
_Static_assert(sizeof(KtDictEntry)==24, "Dict entry ABI");
typedef struct KtDict KtDict;
typedef struct KtSortedDict KtSortedDict;
/* Mutators consume one root and owned key/value (except remove, which borrows
 * its lookup key); lookups/iterators borrow. Maps retain comparator evidence;
 * hash=NULL for custom ordered fallback. key_kind and val_kind are
 * KT_UNIT/KT_INT/KT_FLOAT/KT_REF value tags. */
KtDict *kt_dict_new(KtCtx *, const KtOrd *, uint32_t key_kind, uint32_t val_kind);
KtDict *kt_dict_put(KtCtx *, KtDict *, KtValue, KtValue);
KtDict *kt_dict_remove(KtCtx *, KtDict *, KtValue); /* key borrowed */
int kt_dict_get(const KtCtx *, const KtDict *, KtValue, KtValue *);
size_t kt_dict_size(const KtDict *);
int kt_dict_next(const KtDict *, size_t *, KtValue *, KtValue *);
int kt_dict_eq(KtCtx *, const KtDict *, const KtDict *, KtCompare, const void *);
int kt_dict_cmp(KtCtx *, const KtDict *, const KtDict *, KtCompare, const void *);
int kt_dict_same_bindings(KtCtx *, const KtDict *, const KtDict *, KtCompare, const void *);
KtSortedDict *kt_sorted_new(KtCtx *, const KtOrd *);
KtSortedDict *kt_sorted_put(KtCtx *, KtSortedDict *, KtValue, KtValue);
KtSortedDict *kt_sorted_remove(KtCtx *, KtSortedDict *, KtValue); /* key borrowed */
int kt_sorted_get(const KtSortedDict *, KtValue, KtValue *);
size_t kt_sorted_size(const KtSortedDict *);
typedef struct { const void *nodes[64]; uint16_t pos[64]; unsigned depth;
                 const KtSortedDict *root; KtValue hi; int bounded; } KtSortedIter;
void kt_sorted_iter(const KtSortedDict *, KtSortedIter *);
void kt_sorted_range(const KtSortedDict *, KtValue, KtValue, KtSortedIter *);
int kt_sorted_next(KtSortedIter *, KtValue *, KtValue *);
int kt_sorted_min(const KtSortedDict *, KtValue *, KtValue *);
int kt_sorted_max(const KtSortedDict *, KtValue *, KtValue *);
int kt_sorted_cmp(KtCtx *, const KtSortedDict *, const KtSortedDict *, KtCompare, const void *);
int kt_sorted_eq(KtCtx *, const KtSortedDict *, const KtSortedDict *, KtCompare, const void *);
/* Compiler-supplied formatter receives borrowed entries in sorted order. */
typedef void (*KtShowEntry)(KtCtx *, KtValue, KtValue, void *);
void kt_sorted_show(KtCtx *, const KtSortedDict *, KtShowEntry, void *);

typedef void *KtEvidence;
typedef struct KtTape KtTape;
typedef void (*KtClause)(KtCtx *, KtEvidence, KtPrompt *, const KtValue *, KtValue *, KtValue *);
typedef KtValue (*KtPost)(KtCtx *, KtValue, KtValue *, size_t);
/* label_key is an injective interned ID or pointer for (EffectId, TypeArgs).
 * NEVER hash that tuple: a collision would confuse distinct capabilities. */
/* active_conts (v0.3, appended): this prompt's captured continuations that
 * are still resumable, newest first. The list holds no reference. */
struct KtPrompt { KtPrompt *parent; KtEvidence outer_evidence; uint64_t label_key, generation;
                  KtValue state_slot; uint8_t occupied; const KtClause *clauses; KtTape *tape;
                  KtCont *active_conts;
                  uint64_t caps_mark; /* where it sits in the ker.caps scope */ };
/* behind (MaskBehind[L, k], k > 0): a positive delta applies only to a lookup
 * that already carries at least `behind` pending skips at this frame (an L
 * from the callee's tail, behind its own k occurrences). 0 = plain Mask.
 * KT_EV_REINDEX (delta == INT64_MIN): general per-label depth map:
 *   d < map_len  => map[d]
 *   d >= map_len => tail_base + (d - map_len) */
#define KT_EV_REINDEX INT64_MIN
typedef struct KtEvFrame { const struct KtEvFrame *parent; uint64_t label_key; int64_t delta; uint64_t below_gen; uint32_t behind; uint32_t map_len; uint32_t tail_base; const uint32_t *map; } KtEvFrame;
static inline KtEvidence kt_ev_push_mask_behind(const KtCtx *c, KtEvFrame *f, KtEvidence prev, uint64_t label_key, int64_t delta, uint32_t behind) {
    *f = (KtEvFrame){ (const KtEvFrame *)prev, label_key, delta, c ? c->next_generation : UINT64_C(0), behind, 0u, 0u, NULL };
    return (KtEvidence)f;
}
static inline KtEvidence kt_ev_push_mask(const KtCtx *c, KtEvFrame *f, KtEvidence prev, uint64_t label_key, int64_t delta) {
    return kt_ev_push_mask_behind(c, f, prev, label_key, delta, 0u);
}
static inline KtEvidence kt_ev_push_reindex(const KtCtx *c, KtEvFrame *f, KtEvidence prev, uint64_t label_key, const uint32_t *map, uint32_t map_len, uint32_t tail_base) {
    *f = (KtEvFrame){ (const KtEvFrame *)prev, label_key, KT_EV_REINDEX, c ? c->next_generation : UINT64_C(0), 0u, map_len, tail_base, map };
    return (KtEvidence)f;
}
/* A clause runs at its perform site while the prompts pushed inside its
 * handler's body are still on the stack. It must see only the handlers that
 * were around its own handler: a barrier frame hides every prompt whose
 * generation lies strictly between the handler's prompt and the clause entry
 * (the handler itself stays visible, so the clause's own-label Mask skips
 * exactly it). label_key KT_EV_BARRIER is reserved; delta holds the handler
 * prompt's generation. */
#define KT_EV_BARRIER UINT64_MAX
static inline KtEvidence kt_ev_push_barrier(const KtCtx *c, KtEvFrame *f, KtEvidence prev, const KtPrompt *handler) {
    *f = (KtEvFrame){ (const KtEvFrame *)prev, KT_EV_BARRIER, (int64_t)handler->generation, c->next_generation, 0u, 0u, 0u, NULL };
    return (KtEvidence)f;
}
/* Evidence for code that runs on a stack of its own (a `par_map` task, a
 * builtin's call to a `Show`, `Eq` or `Ord` impl): no prompt installed so far
 * is visible to it. */
static inline KtEvidence kt_ev_push_root(const KtCtx *c, KtEvFrame *f) {
    *f = (KtEvFrame){ NULL, KT_EV_BARRIER, 0, c->next_generation, 0u, 0u, 0u, NULL };
    return (KtEvidence)f;
}
/* The key of a new activation of a scoped handler: unique in the process, so
 * a handle carried to another context never finds an unrelated prompt there.
 * The top bit keeps these keys apart from the interned labels. */
void kt_prompt_key_block(KtCtx *);
static inline uint64_t kt_prompt_key(KtCtx *c) {
    if (c->prompt_key_next == c->prompt_key_end) kt_prompt_key_block(c);
    return UINT64_C(0x8000000000000000) | c->prompt_key_next++;
}
size_t kt_evidence_skip(KtEvidence, uint64_t label_key);
KtPrompt *kt_prompt_find_ev(const KtCtx *, KtEvidence, uint64_t label_key);
void kt_prompt_push(KtCtx *, KtPrompt *, uint64_t, KtEvidence, KtValue, const KtClause *);
/* Borrow the skip_depth-th matching label (0 = nearest), or NULL.
 * Count only equal labels, not unrelated prompts. */
KtPrompt *kt_prompt_find(const KtCtx *, uint64_t label_key, size_t skip_depth);
void kt_prompt_pop(KtCtx *, KtPrompt *);
KT_RT_INLINE KtValue kt_prompt_take(KtCtx *c,KtPrompt *p) {
    if (!p->occupied) kt_trap(c,KT_ERR_INVALID,0,"empty state");
    p->occupied=0; return p->state_slot;
}
KT_RT_INLINE void kt_prompt_resume(KtCtx *c,KtPrompt *p,KtValue v,KtValue state,KtValue *out) {
    if (p->occupied) kt_trap(c,KT_ERR_INVALID,0,"occupied state");
    p->state_slot=state; p->occupied=1; *out=v; c->status=K_OK;
}
void kt_abort_set(KtCtx *, KtPrompt *, uint32_t, KtHeader *);
KtHeader *kt_abort_claim(KtCtx *, KtPrompt *, uint32_t *);
void kt_tape_push(KtCtx *, KtPrompt *, KtPost, KtValue *, size_t);
KtValue kt_tape_fold(KtCtx *, KtPrompt *, KtValue);

/* ---- v0.3 continuations: K_YIELD, KtContFrame, KtCont ------------------
 *
 * Yield protocol. An operation that captures its continuation calls
 * kt_yield_start(c, target, op, args, n) and returns. Every function between
 * the yield site and the target prompt sees c->status == K_YIELD after a call,
 * saves its live locals in a new frame (kt_cont_frame_new), pushes it with
 * kt_yield_push_frame and returns; the head of the chain is therefore the
 * outermost frame. A handler whose own prompt passes the yield on (it is not
 * the target) first moves its prompt into its frame with kt_prompt_suspend
 * and marks the frame KT_FRAME_FLAG_PROMPT. The target's handler takes the
 * yield with kt_yield_claim, which returns the continuation.
 *
 * Resuming. kt_cont_resume calls the head frame's resume_fn. A resume_fn
 * first resumes the rest of its chain with kt_cont_frame_resume(c, f->next,
 * v, is_multi), then continues its function at f->pc with the result. If that
 * yields again, it captures a fresh frame; it never pushes f itself. With
 * is_multi == 0 the frame is used once and resume_fn may move captured
 * values out of the payload (leave KT_UNIT behind for drop_fn). With
 * is_multi == 1 the frame is replayed later: resume_fn must retain every
 * heap value it reads, so each branch owns, and copies on write, its own.
 *
 * Unwinding. A continuation that is never resumed is unwound when its prompt
 * is popped (or by kt_cont_unwind): each frame's unwind_fn runs, innermost
 * first, while the prompt and every prompt outside it are still live. A
 * KT_FRAME_FLAG_PROMPT frame's unwind_fn instead restores its handler
 * (kt_prompt_restore), unwinds f->next with kt_cont_unwind_lifo, pops the
 * restored prompt (claiming any abort aimed at it) and then runs its own
 * finally. Unwind hooks run with status K_OK; an abort in flight is saved
 * around each hook and restored after it, unless the hook raises a new abort,
 * which replaces it (the old packet is dropped). A hook must not yield.
 * Dropping the last reference to a continuation that still has unwind hooks
 * does not skip them: it stays parked on its prompt until the prompt pops.
 * A trap runs no unwind hook at all (fatal-trap rule): it frees every frame
 * and continuation with the rest of the heap. */
enum { KT_CONT_ONESHOT=0, KT_CONT_MULTI=1 };
enum { KT_CONT_ACTIVE=0, KT_CONT_CLAIMED=1, KT_CONT_CONSUMED=2, KT_CONT_UNWOUND=3 };
/* PROMPT: the frame suspends an inner handler's prompt. FINALLY: one of
 * those prompts has a finally clause. A PROMPT frame without FINALLY has an
 * unwind_fn (it restores and pops its prompt) but owes no user code, so a
 * multi-shot continuation made only of such frames may outlive its clause. */
/* OWNS_CONT (rc3): the frame's saved locals hold a handler clause's own
 * detached continuation, whose finally clauses run only when that clause
 * ends. Unwinding a chain with such a frame resumes it in cancel mode (so the
 * clause reaches its end and unwinds the continuation it holds, innermost
 * first, under the clause's own evidence) instead of dropping its frames. */
enum { KT_FRAME_FLAG_PROMPT=1, KT_FRAME_FLAG_FINALLY=2, KT_FRAME_FLAG_CANCEL=4, KT_FRAME_FLAG_OWNS_CONT=8 };
/* CANCEL (rc2): the chain's resume_fn implements cancel mode. Unwinding such
 * a chain resumes it with is_multi == 2: kt_cont_frame_resume(c, NULL, ..., 2)
 * starts a cancel abort (aimed at no prompt) instead of returning a value, so
 * each frame leaves through its ordinary abort path, running its finally
 * clauses innermost first. A handler suspended in the chain that claims an
 * abort a finally aimed at it carries on, and the rest of the chain then runs
 * to completion (the reference evaluator's unwind rule). */
/* A detached continuation (kt_yield_claim_detached) carries its handler's
 * frame at its head instead of staying linked to a live prompt; RESUMED
 * records that it has been resumed at least once. */
enum { KT_CONT_F_DETACHED=1u, KT_CONT_F_RESUMED=2u };
/* Reserved descriptor ids (outside the image's id range). */
#define KT_D_CONT UINT32_C(0xFFFFFF00)
#define KT_D_CONT_FRAME UINT32_C(0xFFFFFF01)
#define KT_D_DEV_HANDLE UINT32_C(0xFFFFFF02)
/* v1.1-rc2: Perceus-managed opaque device-tensor handle box.
 * Keeps runtime_v2.o / libkerrt.a 100% free of dlopen or GPU symbols while
 * giving DeviceTensor true Perceus refcounting (rc==1 donation + O(1) drop). */
typedef void (*KtDevDropFn)(KtCtx *, void *);
typedef struct KtDevBox {
    KtHeader h;          /* rc-managed; desc_id KT_D_DEV_HANDLE */
    void *payload;       /* owned handle (e.g. KtDeviceTensor*), cleared to NULL when moved/dropped */
    KtDevDropFn drop_fn; /* invoked on rc -> 0 if non-NULL and payload != NULL */
    int64_t sess_id;     /* owning session index in emitted wrapper */
} KtDevBox;
KtDevBox *kt_dev_box_new(KtCtx *c, void *payload, KtDevDropFn drop_fn, int64_t sess_id);
/* v1.2 Wave 3: a foreign handle (`type T drop f` in `extern "C"`). Ker code
 * never sees the C pointer: the box holds an unguessable 63-bit id into the
 * owning context's handle table (rt_ffi.h), which maps it to the pointer,
 * the type tag and the C drop function. The box is reference counted,
 * never shared across threads (kt_header_mark_shared refuses it) and never
 * reused for another layout; id 0 is the null handle (`None`). */
#define KT_D_FOREIGN UINT32_C(0xFFFFFF03)
typedef struct KtForeign {
    KtHeader h;          /* rc-managed; desc_id KT_D_FOREIGN */
    uint64_t id;         /* 0: null; else a key of the context's table */
    uint32_t type_tag;   /* the Ker type's tag (never 0) */
    uint32_t reserved;
} KtForeign;
KtForeign *kt_foreign_box_new(KtCtx *c, uint32_t type_tag);
/* A zero-filled Bytes value of `len` bytes (the `out` buffer of an extern). */
KtStorage *kt_bytes_new_zeroed(KtCtx *c, size_t len);
/* resume_fn borrows the frame; it consumes v and returns an owned value. ev
 * is the live evidence the frame's function was (re)entered with: a frame
 * never keeps a pointer to a stack KtEvFrame, it rebuilds its own frames on
 * top of ev. p is the prompt a clause frame was called for (a perform site
 * passes the prompt it found again; NULL otherwise). */
typedef KtValue (*KtResumeFn)(KtCtx *, KtContFrame *, KtEvidence, KtPrompt *, KtValue, int);
/* An unwind hook runs with the live evidence of the frame around it. */
typedef void (*KtUnwindFn)(KtCtx *, KtContFrame *, KtEvidence);
typedef void (*KtDropFrameFn)(KtCtx *, KtContFrame *);
struct KtContFrame {
    KtHeader hdr;              /* rc-managed; desc_id KT_D_CONT_FRAME */
    KtContFrame *next;         /* owned: the next frame toward the yield site */
    KtResumeFn resume_fn;
    KtUnwindFn unwind_fn;      /* optional: the frame's pending finally */
    KtDropFrameFn drop_fn;     /* optional: drops the payload's owned values */
    uint32_t pc, flags, payload_bytes, reserved;
    unsigned char payload[];   /* 64-byte aligned, zeroed (KT_UNIT) at creation */
};
struct KtCont {
    KtHeader hdr;              /* rc-managed; desc_id KT_D_CONT */
    KtPrompt *prompt;          /* never dereferenced unless live (pointer + generation) */
    uint64_t prompt_generation;
    uint8_t mode, state, linked, parked; uint32_t flags; /* KT_CONT_F_* */
    KtCont *prev_active, *next_active; /* prompt->active_conts; holds no reference */
    KtContFrame *frames;       /* owned head of the suspended chain */
    char *caps;                /* malloc-owned ker.caps scope entries of the frames; NULL when none */
    size_t caps_len;
};
_Static_assert(offsetof(KtContFrame,hdr)==0 && offsetof(KtContFrame,payload)==64, "frame ABI");
_Static_assert(offsetof(KtCont,hdr)==0 && sizeof(KtCont)==80, "continuation ABI");
static inline void *kt_cont_frame_payload(KtContFrame *f) { return (void *)f->payload; }
/* A new frame (rc 1, next NULL) with payload_bytes zeroed payload bytes. */
KtContFrame *kt_cont_frame_new(KtCtx *, KtResumeFn, KtUnwindFn, KtDropFrameFn,
                               uint32_t pc, uint32_t flags, uint32_t payload_bytes);
/* Resumes chain f with v (consumed) under evidence ev; NULL f returns v
 * (with is_multi == 2, cancel mode: starts a cancel abort instead). */
KtValue kt_cont_frame_resume(KtCtx *, KtContFrame *, KtEvidence, KtPrompt *, KtValue, int is_multi);
/* Runs the unwind hooks of a borrowed chain, innermost first (see above),
 * under evidence ev. */
void kt_cont_unwind_lifo(KtCtx *, KtContFrame *, KtEvidence);
/* Is p on this context's prompt stack with this generation? Never
 * dereferences p unless it is. */
int kt_prompt_is_live(const KtCtx *, const KtPrompt *, uint64_t generation);
/* Starts a yield to target (a live prompt) with status K_OK; consumes
 * args[0..nargs), nargs <= KT_YIELD_MAX_ARGS. Sets status K_YIELD. */
void kt_yield_start(KtCtx *, KtPrompt *target, uint32_t op, const KtValue *args, uint32_t nargs);
/* Consumes f (rc 1, next NULL) as the new head of the yield's chain. */
void kt_yield_push_frame(KtCtx *, KtContFrame *);
/* Is a yield to p pending? Optionally reports its op and argument count. */
int kt_yield_pending(const KtCtx *, const KtPrompt *, uint32_t *op, uint32_t *nargs);
/* Takes a yield aimed at p: writes its op and its nargs owned arguments
 * (nargs <= max_args, else a trap), sets status K_OK and returns the owned
 * continuation (rc 1, KT_CONT_ONESHOT or KT_CONT_MULTI). NULL, changing
 * nothing, when no yield to p is pending. */
KtCont *kt_yield_claim(KtCtx *, KtPrompt *, uint8_t mode, uint32_t *op, KtValue *args, uint32_t max_args);
/* Like kt_yield_claim, but the continuation is detached: its head frame
 * holds the (already suspended) handler p itself, so resuming it reinstalls
 * the handler and it never depends on p staying live. A one-shot detached
 * continuation traps KT_ERR_CONT_CONSUMED on a second resume and
 * KT_ERR_CONT_EXPIRED once kt_cont_clause_end unwound it. */
KtCont *kt_yield_claim_detached(KtCtx *, KtPrompt *, uint8_t mode, uint32_t *op, KtValue *args, uint32_t max_args);
/* The clause that received detached k returned (or aborted): a one-shot k
 * it never resumed, or a multi-shot one with unwind hooks it never resumed,
 * is unwound now under evidence ev (its finally blocks run), so a later
 * resume traps KT_ERR_CONT_EXPIRED. Otherwise nothing. */
void kt_cont_clause_end(KtCtx *, KtCont *, KtEvidence);
/* kt_cont_clause_end for a clause that returned normally. Returns 1 when the
 * unwound continuation ran to completion instead (a handler suspended in it
 * caught an abort its finally raised): *recovered then owns its answer, which
 * replaces the clause's. Status K_ABORT afterwards: the unwind aborted
 * outwards. */
int kt_cont_clause_end_v(KtCtx *, KtCont *, KtEvidence, KtValue *recovered);
/* Whether a clause's detached continuation still owes an unwind at clause exit
 * (one-shot active & unresumed, or multi-shot active & unresumed holding
 * finally/clause-unwind hooks). Used to set KT_FRAME_FLAG_OWNS_CONT precisely. */
int kt_cont_needs_clause_unwind(const KtHeader *);
/* Is the abort in flight the cancel abort of an unwind (see CANCEL)? */
int kt_abort_is_cancel(const KtCtx *);
/* Hand the next resumed head frame a handler state (consumed). */
void kt_cont_set_resume_state(KtCtx *, KtValue);
/* Take the pending resume state, if any (1 = *out now owns it). */
int kt_cont_take_resume_state(KtCtx *, KtValue *out);
/* A continuation called as a closure: clo must be a KtCont. */
KtValue kt_cont_call(KtCtx *, KtHeader *clo, KtEvidence, KtValue);
/* Resumes k (borrowed) with v (consumed) under status K_OK and returns the
 * owned answer, with status K_OK, K_ABORT or K_YIELD. Traps
 * KT_ERR_CONT_EXPIRED when k's prompt is gone (exited, unwound, or a new
 * prompt at the same address) and KT_ERR_CONT_CONSUMED when a one-shot k was
 * already resumed, however many references to it exist. */
KtValue kt_cont_resume(KtCtx *, KtCont *, KtEvidence, KtValue);
/* Unwinds k now if it is still resumable (else nothing): k becomes
 * KT_CONT_UNWOUND and its frames' unwind hooks run. */
void kt_cont_unwind(KtCtx *, KtCont *);
/* Unwinds every continuation still resumable at p, newest first (also done
 * by kt_prompt_pop). Call it before claiming aborts when a suspended finally
 * may abort to p itself. */
void kt_prompt_unwind_conts(KtCtx *, KtPrompt *);
/* A handler prompt moved off the stack while a yield passes through it. */
typedef struct {
    KtEvidence outer_evidence; uint64_t label_key; KtValue state_slot;
    const KtClause *clauses; KtTape *tape; uint8_t occupied; uint64_t caps_mark;
} KtPromptSaved;
/* Moves the top prompt p (not the yield's target, with no resumable
 * continuations) into *out and off the stack, without finalizing it. */
void kt_prompt_suspend(KtCtx *, KtPrompt *, KtPromptSaved *out);
/* Like kt_prompt_suspend for the prompt the yield targets (its handler is
 * about to claim it into a detached continuation). */
void kt_prompt_suspend_target(KtCtx *, KtPrompt *, KtPromptSaved *out);
/* Pushes p from *saved with a fresh generation and outer evidence ev. With
 * is_multi == 0 the state and tape move out of *saved; otherwise they are
 * copied, so *saved can be restored again. */
void kt_prompt_restore(KtCtx *, KtPrompt *, KtPromptSaved *saved, KtEvidence ev, int is_multi);
/* Drops what a saved prompt still owns (for a frame's drop_fn). */
void kt_prompt_saved_drop(KtCtx *, KtPromptSaved *);

/* ---- v0.3 tail calls: portable trampoline -------------------------------
 * A function in a tail-call cycle (mutual or through closures) has type
 * KtTailFn. It reads its nargs owned arguments from args[] (capacity
 * KT_TAIL_MAX_ARGS), then either returns kt_tail_return(args, result) or
 * writes the callee's arguments into args[] and returns
 * kt_tail_call(callee, env, n). kt_run_tco loops in O(1) C stack. A
 * function that leaves status != K_OK returns kt_tail_return with a
 * placeholder; a pending call's arguments are then dropped. */
#define KT_TAIL_MAX_ARGS 8u
typedef struct KtTailBounce KtTailBounce;
typedef KtTailBounce (*KtTailFn)(KtCtx *, KtValue *, uint32_t, void *);
struct KtTailBounce { KtTailFn next; void *env; uint32_t nargs; };
static inline KtTailBounce kt_tail_return(KtValue *slots, KtValue result) {
    KtTailBounce b = { NULL, NULL, 1u }; slots[0] = result; return b;
}
static inline KtTailBounce kt_tail_call(KtTailFn fn, void *env, uint32_t nargs) {
    KtTailBounce b = { fn, env, nargs }; return b;
}
/* Runs entry(args[0..nargs)) (consumed) to its final result (owned). */
KtValue kt_run_tco(KtCtx *, KtTailFn entry, void *env, const KtValue *args, uint32_t nargs);

/* ---- Per-KtCtx globals (isolated across contexts for --shared) ---------- */
void kt_ctx_init_globals(KtCtx *ctx, size_t n);
/* Returns an owned retained copy; traps KT_ERR_INVALID if uninitialized/OOB. */
KtValue kt_ctx_get_global(KtCtx *ctx, size_t idx);
/* Consumes owned val and drops any prior initialized value in slot idx. */
void kt_ctx_set_global(KtCtx *ctx, size_t idx, KtValue val);

/* ---- Dynamic / COW / Unique-In-Place KtArray (64B-aligned inline) ------- */
KtStorage *kt_array_new_f64(KtCtx *ctx, const double *elems, size_t len);
KtStorage *kt_array_new_i64(KtCtx *ctx, const int64_t *elems, size_t len);
/* Borrows elems[0..len]; retains each KT_REF element so the returned KtStorage
 * owns one strong reference to every element. */
KtStorage *kt_array_new_val(KtCtx *ctx, const KtValue *elems, size_t len);
size_t kt_array_len(const KtStorage *arr);
static inline size_t kt_array_check_idx(KtCtx *c, const KtStorage *arr, uint16_t dtype, size_t elem_size, int64_t idx) {
    if (!arr || arr->dtype != dtype || (arr->bytes % elem_size) != 0)
        kt_trap(c, KT_ERR_INVALID, 0, "array dtype");
    size_t len = (size_t)(arr->bytes / elem_size);
    if (idx < 0 || (uint64_t)idx >= (uint64_t)len)
        kt_trap(c, KT_ERR_BOUNDS, 0, "bounds: array index");
    return (size_t)idx;
}
KT_RT_INLINE double kt_array_get_f64(KtCtx *c, const KtStorage *arr, int64_t idx) {
    size_t i = kt_array_check_idx(c, arr, KT_DTYPE_F64, sizeof(double), idx);
    return ((const double *)arr->data)[i];
}
KT_RT_INLINE int64_t kt_array_get_i64(KtCtx *c, const KtStorage *arr, int64_t idx) {
    size_t i = kt_array_check_idx(c, arr, KT_DTYPE_I64, sizeof(int64_t), idx);
    return ((const int64_t *)arr->data)[i];
}
/* Returns an owned retained KtValue. */
KT_RT_INLINE KtValue kt_array_get_val(KtCtx *c, const KtStorage *arr, int64_t idx) {
    size_t i = kt_array_check_idx(c, arr, KT_DTYPE_VAL, sizeof(KtValue), idx);
    KtValue v = ((const KtValue *)arr->data)[i];
    kt_value_retain(c, v);
    return v;
}
/* Mutators consume arr (and owned v for _val); 0 allocations when unique and
 * unborrowed, COW clone when shared. */
KtStorage *kt_array_set_f64(KtCtx *ctx, KtStorage *arr, int64_t idx, double v);
KtStorage *kt_array_set_i64(KtCtx *ctx, KtStorage *arr, int64_t idx, int64_t v);
KtStorage *kt_array_set_val(KtCtx *ctx, KtStorage *arr, int64_t idx, KtValue v);
KtStorage *kt_array_push_f64(KtCtx *ctx, KtStorage *arr, double v);
KtStorage *kt_array_push_i64(KtCtx *ctx, KtStorage *arr, int64_t v);
KtStorage *kt_array_push_val(KtCtx *ctx, KtStorage *arr, KtValue v);
/* Consumes a, borrows b. */
KtStorage *kt_array_concat_f64(KtCtx *ctx, KtStorage *a, const KtStorage *b);
KtStorage *kt_array_concat_i64(KtCtx *ctx, KtStorage *a, const KtStorage *b);
KtStorage *kt_array_concat_val(KtCtx *ctx, KtStorage *a, const KtStorage *b);
KtStorage *kt_array_range(KtCtx *ctx, int64_t lo, int64_t hi);
int64_t kt_array_sum_i64(KtCtx *ctx, const KtStorage *arr);
double kt_array_sum_f64(const KtStorage *arr);
double kt_array_dot_f64(KtCtx *ctx, const KtStorage *a, const KtStorage *b);
/* Consumes arr; updates in-place with 0 allocations when unique and unborrowed. */
KtStorage *kt_array_scale_f64(KtCtx *ctx, KtStorage *arr, double s);
/* Unique nested-array update helpers (`grid[i][j] = v` with 0 copies). */
KtStorage *kt_array_ensure_unique_val(KtCtx *ctx, KtStorage *arr);
/* Requires unique_arr to be unique and unborrowed: moves out slot idx without
 * bumping RC, writing kt_unit() into the slot so drops stay safe on traps. */
KtValue kt_array_take_slot_val(KtCtx *ctx, KtStorage *unique_arr, int64_t idx);

/* ---- UTF-8 String & Bytes Runtime --------------------------------------- */
/* Allocates inline KT_DTYPE_STRING with a NUL terminator byte after byte_len
 * while keeping bytes == byte_len. Traps KT_ERR_INVALID on invalid UTF-8. */
KtStorage *kt_str_new(KtCtx *ctx, const char *utf8, size_t byte_len);
KtStorage *kt_bytes_new(KtCtx *ctx, const uint8_t *data, size_t len);
/* v1.2 `Bytes`: from an I64 array of byte values (each reduced mod 256),
 * to an I64 array, from a string's UTF-8 bytes, whether the bytes are valid
 * UTF-8, and valid UTF-8 bytes as a string (traps KT_ERR_INVALID if not). */
KtStorage *kt_bytes_from_i64_array(KtCtx *ctx, const KtStorage *arr_i64);
KT_RT_INLINE int64_t kt_bytes_get(const KtStorage *b, int64_t i) {
    if (!b || b->dtype != KT_DTYPE_BYTES || i < 0 || (uint64_t)i >= b->bytes) return -1;
    return ((const uint8_t *)b->data)[(size_t)i];
}
KtStorage *kt_bytes_slice(KtCtx *ctx, const KtStorage *bytes, int64_t start, int64_t len);
KtStorage *kt_bytes_to_i64_array(KtCtx *ctx, const KtStorage *bytes);
KtStorage *kt_bytes_from_str(KtCtx *ctx, const KtStorage *s);
uint8_t kt_bytes_is_utf8(const KtStorage *bytes);
KtStorage *kt_bytes_to_str(KtCtx *ctx, const KtStorage *bytes);
/* `show` of Bytes: b"..." with printable ASCII kept, \" and \\ escaped and
 * every other byte as \xHH (the reference evaluator's format). */
KtStorage *kt_show_bytes(KtCtx *ctx, const KtStorage *bytes);
KtStorage *kt_str_concat(KtCtx *ctx, const KtStorage *a, const KtStorage *b);
size_t kt_str_byte_len(const KtStorage *s);
size_t kt_str_char_len(const KtStorage *s);
KtStorage *kt_str_slice(KtCtx *ctx, const KtStorage *s, int64_t start, int64_t end);
KtStorage *kt_str_chars(KtCtx *ctx, const KtStorage *s);
int kt_str_starts_with(const KtStorage *s, const KtStorage *sub);
int kt_str_ends_with(const KtStorage *s, const KtStorage *sub);
int kt_str_contains(const KtStorage *s, const KtStorage *sub);
KtStorage *kt_str_trim(KtCtx *ctx, const KtStorage *s);
/* The UTF-8 string of Unicode scalar value cp; "" when cp is not one
 * (negative, above U+10FFFF, or a surrogate). */
KtStorage *kt_str_from_codepoint(KtCtx *ctx, int64_t cp);
KtStorage *kt_str_split(KtCtx *ctx, const KtStorage *s, const KtStorage *sep);
KtStorage *kt_str_join(KtCtx *ctx, const KtStorage *arr_val, const KtStorage *sep);
int kt_str_cmp(const KtStorage *a, const KtStorage *b);
int kt_str_eq(const KtStorage *a, const KtStorage *b);
int kt_parse_int(const KtStorage *s, int64_t *out);
int kt_parse_float(const KtStorage *s, double *out);
KtStorage *kt_show_int(KtCtx *ctx, int64_t v);
KtStorage *kt_show_u64(KtCtx *ctx, uint64_t v);
KtStorage *kt_show_float(KtCtx *ctx, double v);
KtStorage *kt_show_f32(KtCtx *ctx, float v);
KtStorage *kt_show_char(KtCtx *ctx, uint32_t ch);
KtStorage *kt_show_str(KtCtx *ctx, const KtStorage *s);
KtStorage *kt_format_spec_i64(KtCtx *ctx, int64_t v, const char *spec, size_t spec_len);
KtStorage *kt_format_spec_u64(KtCtx *ctx, uint64_t v, const char *spec, size_t spec_len);
KtStorage *kt_format_spec_f64(KtCtx *ctx, double v, const char *spec, size_t spec_len);
KtStorage *kt_format_spec_str(KtCtx *ctx, const KtStorage *v, const char *spec, size_t spec_len);
KtStorage *kt_format_spec_bool(KtCtx *ctx, int v, const char *spec, size_t spec_len);

/* ---- Checked & Fixed-Width Numeric Helpers ------------------------------ */
static inline int64_t kt_u64_to_i64(uint64_t u) {
    int64_t s;
    memcpy(&s, &u, sizeof s);
    return s;
}
KT_RT_INLINE int kt_i64_checked_add(int64_t a, int64_t b, int64_t *out) {
#if defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 5)
    int64_t r;
    if (__builtin_add_overflow(a, b, &r)) return 0;
    if (out) *out = r;
#else
    if ((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b)) return 0;
    if (out) *out = a + b;
#endif
    return 1;
}
KT_RT_INLINE int kt_i64_checked_sub(int64_t a, int64_t b, int64_t *out) {
#if defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 5)
    int64_t r;
    if (__builtin_sub_overflow(a, b, &r)) return 0;
    if (out) *out = r;
#else
    if ((b < 0 && a > INT64_MAX + b) || (b > 0 && a < INT64_MIN + b)) return 0;
    if (out) *out = a - b;
#endif
    return 1;
}
KT_RT_INLINE int kt_i64_checked_mul(int64_t a, int64_t b, int64_t *out) {
#if defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 5)
    int64_t r;
    if (__builtin_mul_overflow(a, b, &r)) return 0;
    if (out) *out = r;
#else
    if (a == 0 || b == 0) {
        if (out) *out = 0;
        return 1;
    }
    int neg = (a < 0) != (b < 0);
    uint64_t ua = a < 0 ? (0ULL - (uint64_t)a) : (uint64_t)a;
    uint64_t ub = b < 0 ? (0ULL - (uint64_t)b) : (uint64_t)b;
    uint64_t limit = neg ? ((uint64_t)INT64_MAX + 1ULL) : (uint64_t)INT64_MAX;
    if (ua > limit / ub) return 0;
    uint64_t prod = ua * ub;
    if (out) *out = neg ? kt_u64_to_i64(0ULL - prod) : (int64_t)prod;
#endif
    return 1;
}
KT_RT_INLINE int64_t kt_i64_add(KtCtx *c, int64_t a, int64_t b) {
    int64_t r = 0;
    if (!kt_i64_checked_add(a, b, &r)) kt_trap(c, KT_ERR_OVERFLOW, 0, "arithmetic: i64 add overflow");
    return r;
}
KT_RT_INLINE int64_t kt_i64_sub(KtCtx *c, int64_t a, int64_t b) {
    int64_t r = 0;
    if (!kt_i64_checked_sub(a, b, &r)) kt_trap(c, KT_ERR_OVERFLOW, 0, "arithmetic: i64 sub overflow");
    return r;
}
KT_RT_INLINE int64_t kt_i64_mul(KtCtx *c, int64_t a, int64_t b) {
    int64_t r = 0;
    if (!kt_i64_checked_mul(a, b, &r)) kt_trap(c, KT_ERR_OVERFLOW, 0, "arithmetic: i64 mul overflow");
    return r;
}
KT_RT_INLINE int64_t kt_i64_neg(KtCtx *c, int64_t a) {
    if (a == INT64_MIN) kt_trap(c, KT_ERR_OVERFLOW, 0, "arithmetic: i64 neg overflow");
    return -a;
}
KT_RT_INLINE int64_t kt_i64_quot(KtCtx *c, int64_t a, int64_t b) {
    if (b == 0) kt_trap(c, KT_ERR_DIVZERO, 0, "arithmetic: division by zero");
    if (a == INT64_MIN && b == -1) kt_trap(c, KT_ERR_OVERFLOW, 0, "arithmetic: i64 quot overflow");
    return a / b;
}
KT_RT_INLINE int64_t kt_i64_rem(KtCtx *c, int64_t a, int64_t b) {
    if (b == 0) kt_trap(c, KT_ERR_DIVZERO, 0, "arithmetic: division by zero");
    if (b == -1) return 0;
    return a % b;
}
KT_RT_INLINE int64_t kt_i64_floor_mod(KtCtx *c, int64_t a, int64_t b) {
    if (b == 0) kt_trap(c, KT_ERR_DIVZERO, 0, "arithmetic: division by zero");
    if (b == -1) return 0;
    int64_t r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) r += b;
    return r;
}
KT_RT_INLINE int64_t kt_i64_shl(KtCtx *c, int64_t a, int64_t b) {
    if (b < 0 || b >= 64) kt_trap(c, KT_ERR_BOUNDS, 0, "bounds: shift");
    return kt_u64_to_i64((uint64_t)a << (unsigned)b);
}
KT_RT_INLINE int64_t kt_i64_shr(KtCtx *c, int64_t a, int64_t b) {
    if (b < 0 || b >= 64) kt_trap(c, KT_ERR_BOUNDS, 0, "bounds: shift");
    return kt_u64_to_i64((uint64_t)a >> (unsigned)b);
}
KT_RT_INLINE int64_t kt_i64_wrapping_add(int64_t a, int64_t b) {
    return kt_u64_to_i64((uint64_t)a + (uint64_t)b);
}
KT_RT_INLINE int64_t kt_i64_wrapping_sub(int64_t a, int64_t b) {
    return kt_u64_to_i64((uint64_t)a - (uint64_t)b);
}
KT_RT_INLINE int64_t kt_i64_wrapping_mul(int64_t a, int64_t b) {
    return kt_u64_to_i64((uint64_t)a * (uint64_t)b);
}
#undef KT_RT_INLINE
int64_t kt_i64_saturating_add(int64_t a, int64_t b);
int64_t kt_i64_saturating_sub(int64_t a, int64_t b);
int64_t kt_i64_saturating_mul(int64_t a, int64_t b);
int64_t kt_f64_to_i64(KtCtx *ctx, double x);
int kt_f64_approx(double a, double b, double tol);

#define KT_DECL_FIXED_INT(name, ctype) \
    ctype kt_##name##_add(KtCtx *ctx, ctype a, ctype b); \
    ctype kt_##name##_sub(KtCtx *ctx, ctype a, ctype b); \
    ctype kt_##name##_mul(KtCtx *ctx, ctype a, ctype b); \
    ctype kt_##name##_div(KtCtx *ctx, ctype a, ctype b); \
    ctype kt_##name##_neg(KtCtx *ctx, ctype a); \
    ctype kt_##name##_from_i64(KtCtx *ctx, int64_t x); \
    ctype kt_##name##_from_f64(KtCtx *ctx, double x); \
    ctype kt_##name##_wrapping_add(ctype a, ctype b); \
    ctype kt_##name##_wrapping_sub(ctype a, ctype b); \
    ctype kt_##name##_wrapping_mul(ctype a, ctype b); \
    int kt_##name##_checked_add(ctype a, ctype b, ctype *out); \
    int kt_##name##_checked_sub(ctype a, ctype b, ctype *out); \
    int kt_##name##_checked_mul(ctype a, ctype b, ctype *out); \
    ctype kt_##name##_saturating_add(ctype a, ctype b); \
    ctype kt_##name##_saturating_sub(ctype a, ctype b); \
    ctype kt_##name##_saturating_mul(ctype a, ctype b)

KT_DECL_FIXED_INT(i8, int8_t);
KT_DECL_FIXED_INT(i16, int16_t);
KT_DECL_FIXED_INT(i32, int32_t);
KT_DECL_FIXED_INT(u8, uint8_t);
KT_DECL_FIXED_INT(u16, uint16_t);
KT_DECL_FIXED_INT(u32, uint32_t);
KT_DECL_FIXED_INT(u64, uint64_t);
#undef KT_DECL_FIXED_INT

static inline float kt_f32_from_i64(int64_t x) { return (float)x; }
static inline float kt_f32_from_f64(double x) { return (float)x; }
static inline float kt_f32_neg(float a) { return -a; }
static inline float kt_f32_add(float a, float b) { return (float)((double)a + (double)b); }
static inline float kt_f32_sub(float a, float b) { return (float)((double)a - (double)b); }
static inline float kt_f32_mul(float a, float b) { return (float)((double)a * (double)b); }
static inline float kt_f32_div(float a, float b) { return (float)((double)a / (double)b); }
static inline float kt_f32_sqrt(float a) { return (float)sqrt((double)a); }
static inline float kt_f32_exp(float a) { return (float)exp((double)a); }
static inline float kt_f32_log(float a) { return (float)log((double)a); }

/* ---- Host Effects & Confined Dirfd Handles ------------------------------ */
void kt_host_print(const KtStorage *s);
void kt_host_println(const KtStorage *s);
void kt_host_eprint(const KtStorage *s);
void kt_host_eprintln(const KtStorage *s);
KtStorage *kt_host_read_line(KtCtx *ctx);
int64_t kt_host_now_ms(void);
double kt_host_rand_uniform(KtCtx *ctx);
int64_t kt_host_rand_int(KtCtx *ctx, int64_t lo, int64_t hi);
void kt_host_bench_reset_stats(KtCtx *ctx);
void kt_host_bench_report_stats(const KtCtx *ctx, const KtStorage *label);
void kt_host_debug_trace(const KtStorage *label, const KtStorage *shown);
/* Non-trapping file I/O: returns KT_IO_OK (0) on success, or KT_IO_* (!= 0)
 * with an owned diagnostic string in *out_err (if non-NULL). */
int kt_host_read_file(KtCtx *ctx, const KtStorage *path, KtStorage **out_content, KtStorage **out_err);
int kt_host_write_file(KtCtx *ctx, const KtStorage *path, const KtStorage *content, KtStorage **out_err);
/* v0.6 std::process on the host (run_process in src/host.rs): runs `program`
 * with `args` (a Val array of strings) by argv, never through a shell, after
 * applying the `env` pairs (a Val array of `(String, String)` tuples) over
 * the parent environment (or over an empty one with clear_env) in directory
 * `cwd` (NULL: inherited), feeding
 * `stdin_text` and collecting stdout and stderr (invalid UTF-8 becomes
 * U+FFFD). timeout_ms > 0 kills the program after that long. Returns 1 when
 * it ran (status: its exit code, or -1 after a signal), else 0 with `code`
 * ("E_PROCESS_SPAWN" / "E_PROCESS_TIMEOUT") and `msg`. Every out-string is
 * set (empty when unused). */
int kt_host_process_spawn(KtCtx *ctx, const KtStorage *program, const KtStorage *args,
                          const KtStorage *env, int clear_env,
                          const KtStorage *cwd, const KtStorage *stdin_text, int64_t timeout_ms,
                          int64_t *status, KtStorage **out, KtStorage **err,
                          KtStorage **code, KtStorage **msg);

typedef struct KtDir KtDir;
/* Confined directory capability backed by an owned dirfd armed via
 * kt_resource_arm_fd (so traps always close the descriptor). */
int kt_dir_open(KtCtx *ctx, const KtStorage *path, int writable, KtDir **out_dir, KtStorage **out_err);
void kt_dir_close(KtCtx *ctx, KtDir *dir);
int kt_dir_fd(const KtDir *dir);
int kt_dir_read_text(KtCtx *ctx, const KtDir *dir, const KtStorage *rel_path, KtStorage **out_text, KtStorage **out_err);
int kt_dir_read_bytes(KtCtx *ctx, const KtDir *dir, const KtStorage *rel_path, KtStorage **out_bytes, KtStorage **out_err);
int kt_dir_read_range(KtCtx *ctx, const KtDir *dir, const KtStorage *rel_path, int64_t offset, int64_t len,
                      KtStorage **out_bytes, KtStorage **out_err);
int kt_dir_write_text(KtCtx *ctx, const KtDir *dir, const KtStorage *rel_path, const KtStorage *text, KtStorage **out_err);
int kt_dir_write_bytes(KtCtx *ctx, const KtDir *dir, const KtStorage *rel_path, const KtStorage *bytes, KtStorage **out_err);
int kt_dir_list(KtCtx *ctx, const KtDir *dir, const KtStorage *rel_path, KtStorage **out_arr, KtStorage **out_err);
int kt_dir_exists(KtCtx *ctx, const KtDir *dir, const KtStorage *rel_path, int *out_exists, KtStorage **out_err);
int kt_dir_create_dir(KtCtx *ctx, const KtDir *dir, const KtStorage *rel_path, KtStorage **out_err);
int kt_dir_remove_file(KtCtx *ctx, const KtDir *dir, const KtStorage *rel_path, KtStorage **out_err);
int kt_dir_remove_dir(KtCtx *ctx, const KtDir *dir, const KtStorage *rel_path, KtStorage **out_err);
int kt_dir_rename(KtCtx *ctx, const KtDir *dir, const KtStorage *from_rel, const KtStorage *to_rel, KtStorage **out_err);

/* ---- Canonical Set Convenience Wrappers (over KtSortedDict) ------------- */
typedef KtSortedDict KtSet;
KtSet *kt_set_new(KtCtx *ctx, const KtOrd *ord);
/* Consumes set and owned elem. */
KtSet *kt_set_insert(KtCtx *ctx, KtSet *set, KtValue elem);
/* Consumes set, borrows elem. */
KtSet *kt_set_remove(KtCtx *ctx, KtSet *set, KtValue elem);
int kt_set_contains(const KtSet *set, KtValue elem);
size_t kt_set_size(const KtSet *set);

/* ---- v0.6 thread-safety foundation (appended) ----------------------------
 * The sign of a header's rc is its sharing mode. There is no separate
 * KT_FLAG_SHARED bit, so the mode can never disagree with the count:
 *   rc > 0   single-thread: only the owning context's thread touches it;
 *   rc < 0   shared: -rc references, updated with C11 atomics (relaxed
 *            increments, acq_rel decrements), so any thread may retain and
 *            release it. A shared object is never unique (kt_unique), so it
 *            is never reused or updated in place (FBIP);
 *   rc == 0  immortal (static): retain and release do nothing.
 * Marking is one-way: a shared object never reverts to single-thread. A
 * marked graph must reach another thread through a release/acquire edge (a
 * mutex, a thread join, a seq_cst publication), never a plain store.
 * Shared objects still belong to the context that allocated them: their last
 * reference must be released on that context's thread (cross-thread results
 * are copied with kt_xfer_*, see rt_async.h). */
static inline int kt_header_is_shared(const KtHeader *h) {
    return h && atomic_load_explicit(&h->rc, memory_order_relaxed) < 0;
}
/* Marks the graph reachable from h shared, in place, before it is published
 * to another thread (exclusive graph access required). The walk stops at
 * nodes already shared or immortal, so re-marking costs O(1) and only the new
 * part of a partly shared graph is walked; a flat F64/I64/String/Bytes
 * storage costs O(1) (no per-element walk). Returns 1 when the graph may
 * cross threads, 0 when it holds a continuation or continuation frame (bound
 * to its context's prompt stack, with opaque payloads), a device handle or a
 * foreign handle (KT_D_FOREIGN, bound to its context's handle table): such a
 * graph must stay on its thread (it is still marked as far as the walk
 * reached).
 * kt_mark_shared is the original void form of the same walk. */
int kt_header_mark_shared(KtCtx *, KtHeader *);
int kt_value_mark_shared(KtCtx *, KtValue);
/* Atomic storage borrows. A storage with borrows > 0 is not donatable. */
void kt_storage_borrow(KtStorage *);
void kt_storage_unborrow(KtStorage *); /* no-op at 0 */
uint32_t kt_storage_borrow_count(const KtStorage *);
/* A fresh context for another thread or an isolate: parent's image, SipHash
 * key (same hashing and dict order), memory limit and storage policy, and no
 * other state; no entropy read. Owned by the calling thread; NULL on OOM. */
KtCtx *kt_ctx_new_child(const KtCtx *parent);

/* ---- v1.2 `Args` / `Env` / `ker.caps` env scopes ------------------------ */
/* The program's arguments (argv[0..argc), without the program name),
 * copied into the context. 0 on success, -1 when out of memory (the
 * context keeps its previous arguments). */
int kt_ctx_set_args(KtCtx *ctx, int argc, const char *const *argv);
/* An isolated environment of n "NAME=VALUE" entries, copied: `env_var`
 * reads only these, and spawned children start from them. 0 or -1. */
int kt_ctx_set_env(KtCtx *ctx, const char *const *entries, size_t n);
/* The process environment, copied from the snapshot kt_env_snapshot_process
 * took (taking it now if none was). 0 or -1. */
int kt_ctx_inherit_env(KtCtx *ctx);
/* Snapshot `environ` once per process (the native entry point calls it
 * before any thread starts). 0 or -1. */
int kt_env_snapshot_process(void);
/* The index (into argv[1..argc)) of the first argument that is not valid
 * UTF-8, or -1 (the native entry point's E_ARGS_NOT_UTF8 check). */
int kt_args_first_invalid_utf8(int argc, char *const *argv);
/* `Args.args`: a fresh Array[String] of the context's arguments. */
KtStorage *kt_host_args(KtCtx *ctx);
/* `Env.env_var(name)` (env_var in src/host.rs): KT_IO_OK with *present and
 * *value (owned) for a set variable, *present = 0 for an unset one; a
 * `ker.caps` denial marker is KT_IO_PERMISSION_DENIED (E_ENV_DENIED), an
 * empty name or one with `=` or NUL KT_IO_INVALID_INPUT (E_ENV_NAME), a
 * non-UTF-8 value KT_IO_INVALID_INPUT (E_ENV_NOT_UTF8). Every out-string is
 * set (owned; empty when unused); *path is the name (empty for a marker). */
int32_t kt_host_env_var(KtCtx *ctx, const KtStorage *name, uint8_t *present, KtStorage **value, KtStorage **err, KtStorage **path);
/* The v1.2 `env_vars` scope check (caps_scope_env in src/host.rs): `name`
 * when every package of the chain `spec` ("pkg\1name\2name..." entries
 * joined by \3) grants exactly that name, else a denial marker. Runs
 * before any lookup; never reads the environment. Returns an owned string. */
KtStorage *kt_caps_check_env(KtCtx *ctx, const KtStorage *spec, const KtStorage *name);
/* The v1.2 spawn scope: the next kt_host_process_spawn on this thread
 * gives its child only the variables every package of `spec` grants. */
void kt_caps_check_spawn(KtCtx *ctx, const KtStorage *spec);
/* v1.2 Wave 6A (DB-1) dynamic scope (src/pkg/scope.rs; the evaluator's
 * CapsScope ops and src/caps_scope.rs keep the same stack).
 * kt_caps_dyn_enter pushes the \1-separated packages `pkgs` and returns a
 * token (owned); kt_caps_dyn_leave pops the innermost entry with that token
 * and what is above it. kt_caps_dyn_path probes `path` (mode
 * "read", "write", "connect to" or "listen on") once per active package
 * that `table` ("pkg\1items" entries joined by \3) restricts, returning
 * the checked path or a denial marker (owned); kt_caps_dyn_view returns
 * "\3pkg\1items" for each such package (owned), appended to a site's
 * static chain spec. */
KtStorage *kt_caps_dyn_enter(KtCtx *ctx, const KtStorage *pkgs);
void kt_caps_dyn_leave(KtCtx *ctx, const KtStorage *token);
KtStorage *kt_caps_dyn_path(KtCtx *ctx, const KtStorage *table, const KtStorage *mode, const KtStorage *path);
KtStorage *kt_caps_dyn_view(KtCtx *ctx, const KtStorage *table);
KtStorage *kt_caps_probe(KtCtx *ctx, const KtStorage *spec, const KtStorage *path);
/* Reading a host, for every C check of a `Net` grant and for net_listen,
 * net_connect and net_dial. The rule for grants is host_matches in
 * src/pkg/caps.rs, and both sides run the cases of runtime/test_host_cases.h.
 * kt_host_matches: IP literals compare as addresses, so `[::1]` is `::1`; a
 * `*.suffix` pattern matches a proper subdomain of a name (never an IP
 * literal or a numeric last label); any other name is equal ignoring ASCII
 * case. kt_host_ip_literal: whether h is a dotted quad, or a bare or
 * bracketed IPv6 address without a zone, at most four digits a group; gives
 * family 4 or 6 and the address, zero-padded. kt_host_numeric_label: whether a
 * label is all digits or `0x...`, which getaddrinfo may read as part of an
 * IPv4 address. */
int kt_host_matches(const char *pattern, size_t pattern_len, const char *host, size_t host_len);
int kt_host_ip_literal(const char *h, size_t n, int *family, uint8_t addr[16]);
int kt_host_numeric_label(const char *s, size_t len);
/* The v1.2 `net_dial` scope check (rt_net.c; caps_scope_dial in
 * src/host.rs): `host` when every package of `spec` grants it (before any
 * DNS query), else a denial marker; keeps the chain for the next
 * kt_net_dial_connect on this thread. Returns an owned string. */
KtStorage *kt_caps_check_dial(KtCtx *ctx, const KtStorage *spec, const KtStorage *host);
/* v1.2 `net_dial` (rt_net.c; net_dial_addrs in src/host.rs): validate the
 * host (IP literal or lowercase LDH name), check the pending scope chain
 * before any DNS query, resolve once via getaddrinfo (test-only hooks are
 * compiled in solely under -DKER_TEST_NET_HOOKS), classify every address (public_only refuses any
 * non-public one before connecting; a scoped dial needs a non-public one
 * granted literally) and connect to the approved addresses only. Returns
 * KT_IO_OK with *out_fd, or a KT_IO_* status with a message in msg. */
int32_t kt_net_dial_connect(const KtStorage *host, int64_t port, int public_only, int *out_fd, char *msg, size_t msgcap);
/* Hands c to the calling thread (it then owns c for kt_ctx_run and
 * kt_ctx_free). The caller guarantees no other thread uses c any more (it
 * was joined or handed over through a lock) and that no run is active. */
void kt_ctx_adopt(KtCtx *);
#endif /* private ABI */
#endif
