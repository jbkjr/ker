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
struct KtCtx {
    const KtImage *image; KtSlab *slab; KtPrompt *prompts; KtResource *resources;
    KtBoundary *boundary, *finalizer_boundary; KtTask *task; KtAbort abort;
    KtError error, deferred_trap;
    uint64_t sip_key[2], rng[4], next_generation; uintptr_t stack_low, stack_high;
    uint32_t status; uint8_t poisoned, active, embedded, draining, finalizer_trapped;
    uint8_t stats_enabled, storage_reuse_off, stack_auto;
    KtValue *globals; size_t nglobals;
};
typedef struct {
    _Alignas(64) KtHeader h; KtLease *lease; void *data;
    uint64_t bytes, capacity, epoch; uint32_t borrows; uint16_t dtype, flags;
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
       KT_SCAN_SORTED, KT_SCAN_NODE, KT_SCAN_SHAPE, KT_SCAN_LEASE, KT_SCAN_TENSOR, KT_SCAN_ORD };
enum { KT_D_CONS, KT_D_STORAGE, KT_D_DICT, KT_D_PAGE, KT_D_SORTED,
       KT_D_NODE, KT_D_SHAPE, KT_D_LEASE, KT_D_TENSOR, KT_D_ORD, KT_D_BUILTIN_COUNT };
enum { KT_DTYPE_F64=1, KT_DTYPE_STRING, KT_DTYPE_BYTES, KT_DTYPE_I64=4, KT_DTYPE_VAL=5 };
/* INLINE: payload immediately follows the header in the same allocation.
 * Otherwise data is externally owned (e.g. by the optional lease). */
enum { KT_STORAGE_INLINE=1 };
enum {
    KT_ERR_OOM=1, KT_ERR_OVERFLOW, KT_ERR_INVALID, KT_ERR_THREAD,
    KT_ERR_BOUNDS, KT_ERR_CONTRACT, KT_ERR_DIVZERO, KT_ERR_KEY,
    KT_ERR_IO, KT_ERR_EXPLICIT, KT_ERR_CONVERSION, KT_ERR_STACK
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
                 uint32_t released, flags; };
struct KtShape { KtHeader h; uint32_t ndim, reserved; int64_t dims_strides[]; };
struct KtBoundary { jmp_buf jump; KtBoundary *outer; KtPrompt *saved_prompts; };
typedef void (*KtNativeRelease)(void *); /* trusted native, non-reentrant, noexcept */
typedef void (*KtEntry)(KtCtx *, void *);
typedef struct {
    uint64_t allocations, reuses, frees, node_copies, system_allocations, live_blocks;
    uint64_t adt_allocs, adt_reuses, live_bytes;
} KtStats;
/* Runs entry under a trap boundary. When stack_low is 0 (a shared-library
 * host thread) it is set for the run from the thread's own stack bounds,
 * keeping want_margin bytes (at least min_margin) below the limit for the
 * deepest checked frame and the runtime's trap path, then reset to 0. */
int32_t kt_ctx_run(KtCtx *, KtEntry, void *);
int32_t kt_ctx_run_margin(KtCtx *, KtEntry, void *, size_t want_margin, size_t min_margin);
/* Lowest and highest address of the calling thread's stack (1 if known). */
int kt_thread_stack_bounds(uintptr_t *lo, uintptr_t *hi);
void kt_ctx_abort_discard(KtCtx *);
/* Run a language finally block during finalizer drain. A trap inside it is
 * fatal like any other (kt_trap): the context is poisoned, nothing further
 * runs in it, and control returns to the enclosing kt_ctx_run boundary. */
int32_t kt_finalizer_run(KtCtx *, KtEntry, void *);
void kt_finalizer_finish(KtCtx *);
_Noreturn void kt_trap(KtCtx *, uint32_t, uint32_t, const char *);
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
KtHeader *kt_alloc(KtCtx *, uint32_t, uint16_t);
void kt_retain(KtCtx *, KtHeader *);
/* Is h a live object allocated by this context's heap (not freed, not a
 * reuse token, not another context's)? Never dereferences h before the
 * address is found inside one of the context's own allocations. Immortal
 * static objects are not heap objects: callers accept those separately. */
int kt_ctx_owns_header(const KtCtx *, const KtHeader *);
void kt_drop(KtCtx *, KtHeader *);
void kt_drop_slow(KtCtx *, KtHeader *);
void kt_mark_shared(KtCtx *, KtHeader *); /* exclusive graph access */
int kt_unique(const KtHeader *);
KtHeader *kt_drop_reuse(KtCtx *, KtHeader *);
KtHeader *kt_alloc_reuse(KtCtx *, KtHeader *, uint32_t, uint16_t);
void kt_free_token(KtCtx *, KtHeader *);
KtCons *kt_cons(KtCtx *, KtHeader *, int64_t);
KtStorage *kt_storage_new(KtCtx *, uint16_t, const void *, size_t);
int kt_storage_donatable(const KtStorage *);
const double *kt_array_f64(const KtStorage *, size_t *);
KtShape *kt_shape_new(KtCtx *, uint32_t, const int64_t *, const int64_t *);
KtTensor *kt_tensor_new(KtCtx *, KtStorage *, KtShape *, uint64_t);
void kt_rng_seed(KtCtx *, uint64_t);
uint64_t kt_rng_next(KtCtx *);
uint64_t kt_float_canonical(double);
uint64_t kt_float_order(double);
uint64_t kt_siphash13(const uint64_t key[2], const void *, size_t);
KtValue kt_int(int64_t);
KtValue kt_float(double);
KtValue kt_ref(KtHeader *);
KtValue kt_unit(void);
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
struct KtPrompt { KtPrompt *parent; KtEvidence outer_evidence; uint64_t label_key, generation;
                  KtValue state_slot; uint8_t occupied; const KtClause *clauses; KtTape *tape; };
/* behind (MaskBehind[L, k], k > 0): a positive delta applies only to a lookup
 * that already carries at least `behind` pending skips at this frame (an L
 * from the callee's tail, behind its own k occurrences). 0 = plain Mask/Dup. */
typedef struct KtEvFrame { const struct KtEvFrame *parent; uint64_t label_key; int64_t delta; uint64_t below_gen; uint32_t behind; } KtEvFrame;
static inline KtEvidence kt_ev_push_mask_behind(const KtCtx *c, KtEvFrame *f, KtEvidence prev, uint64_t label_key, int64_t delta, uint32_t behind) {
    *f = (KtEvFrame){ (const KtEvFrame *)prev, label_key, delta, c ? c->next_generation : UINT64_C(0), behind };
    return (KtEvidence)f;
}
static inline KtEvidence kt_ev_push_mask(const KtCtx *c, KtEvFrame *f, KtEvidence prev, uint64_t label_key, int64_t delta) {
    return kt_ev_push_mask_behind(c, f, prev, label_key, delta, 0u);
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
    *f = (KtEvFrame){ (const KtEvFrame *)prev, KT_EV_BARRIER, (int64_t)handler->generation, c->next_generation, 0u };
    return (KtEvidence)f;
}
size_t kt_evidence_skip(KtEvidence, uint64_t label_key);
KtPrompt *kt_prompt_find_ev(const KtCtx *, KtEvidence, uint64_t label_key);
void kt_prompt_push(KtCtx *, KtPrompt *, uint64_t, KtEvidence, KtValue, const KtClause *);
/* Borrow the skip_depth-th matching label (0 = nearest), or NULL.
 * Count only equal labels, not unrelated prompts (Mask/Dup). */
KtPrompt *kt_prompt_find(const KtCtx *, uint64_t label_key, size_t skip_depth);
void kt_prompt_pop(KtCtx *, KtPrompt *);
KtValue kt_prompt_take(KtCtx *, KtPrompt *);
void kt_prompt_resume(KtCtx *, KtPrompt *, KtValue, KtValue, KtValue *);
void kt_abort_set(KtCtx *, KtPrompt *, uint32_t, KtHeader *);
KtHeader *kt_abort_claim(KtCtx *, KtPrompt *, uint32_t *);
void kt_tape_push(KtCtx *, KtPrompt *, KtPost, KtValue *, size_t);
KtValue kt_tape_fold(KtCtx *, KtPrompt *, KtValue);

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
double kt_array_get_f64(KtCtx *ctx, const KtStorage *arr, int64_t idx);
int64_t kt_array_get_i64(KtCtx *ctx, const KtStorage *arr, int64_t idx);
/* Returns an owned retained KtValue. */
KtValue kt_array_get_val(KtCtx *ctx, const KtStorage *arr, int64_t idx);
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
/* Consumes owned v, writes it into slot idx, and drops prior slot value. */
void kt_array_put_slot_val(KtCtx *ctx, KtStorage *unique_arr, int64_t idx, KtValue v);

/* ---- UTF-8 String & Bytes Runtime --------------------------------------- */
/* Allocates inline KT_DTYPE_STRING with a NUL terminator byte after byte_len
 * while keeping bytes == byte_len. Traps KT_ERR_INVALID on invalid UTF-8. */
KtStorage *kt_str_new(KtCtx *ctx, const char *utf8, size_t byte_len);
KtStorage *kt_bytes_new(KtCtx *ctx, const uint8_t *data, size_t len);
KtStorage *kt_str_concat(KtCtx *ctx, const KtStorage *a, const KtStorage *b);
size_t kt_str_byte_len(const KtStorage *s);
size_t kt_str_char_len(const KtStorage *s);
KtStorage *kt_str_slice(KtCtx *ctx, const KtStorage *s, int64_t start, int64_t end);
KtStorage *kt_str_chars(KtCtx *ctx, const KtStorage *s);
int kt_str_starts_with(const KtStorage *s, const KtStorage *sub);
int kt_str_ends_with(const KtStorage *s, const KtStorage *sub);
int kt_str_contains(const KtStorage *s, const KtStorage *sub);
KtStorage *kt_str_trim(KtCtx *ctx, const KtStorage *s);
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
int64_t kt_i64_add(KtCtx *ctx, int64_t a, int64_t b);
int64_t kt_i64_sub(KtCtx *ctx, int64_t a, int64_t b);
int64_t kt_i64_mul(KtCtx *ctx, int64_t a, int64_t b);
int64_t kt_i64_neg(KtCtx *ctx, int64_t a);
int64_t kt_i64_quot(KtCtx *ctx, int64_t a, int64_t b);
int64_t kt_i64_rem(KtCtx *ctx, int64_t a, int64_t b);
int64_t kt_i64_floor_mod(KtCtx *ctx, int64_t a, int64_t b);
int64_t kt_i64_shl(KtCtx *ctx, int64_t a, int64_t b);
int64_t kt_i64_shr(KtCtx *ctx, int64_t a, int64_t b);
int64_t kt_i64_wrapping_add(int64_t a, int64_t b);
int64_t kt_i64_wrapping_sub(int64_t a, int64_t b);
int64_t kt_i64_wrapping_mul(int64_t a, int64_t b);
int kt_i64_checked_add(int64_t a, int64_t b, int64_t *out);
int kt_i64_checked_sub(int64_t a, int64_t b, int64_t *out);
int kt_i64_checked_mul(int64_t a, int64_t b, int64_t *out);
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

static inline float kt_f32_from_i64(int64_t x) { return (float)(double)x; }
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

typedef struct KtDir KtDir;
/* Confined directory capability backed by an owned dirfd armed via
 * kt_resource_arm_fd (so traps always close the descriptor). */
int kt_dir_open(KtCtx *ctx, const KtStorage *path, int writable, KtDir **out_dir, KtStorage **out_err);
void kt_dir_close(KtCtx *ctx, KtDir *dir);
int kt_dir_fd(const KtDir *dir);
int kt_dir_read_text(KtCtx *ctx, const KtDir *dir, const KtStorage *rel_path, KtStorage **out_text, KtStorage **out_err);
int kt_dir_read_bytes(KtCtx *ctx, const KtDir *dir, const KtStorage *rel_path, KtStorage **out_bytes, KtStorage **out_err);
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
#endif /* private ABI */
#endif
