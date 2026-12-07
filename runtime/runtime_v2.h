#ifndef KER_RUNTIME_V2_H
#define KER_RUNTIME_V2_H
#include <stdint.h>
#include <stddef.h>
enum { K_OK=0, K_ABORT=1, K_YIELD=2, K_TRAP=3 };
typedef struct KtCtx KtCtx;
KtCtx *kt_ctx_new(void);
void kt_ctx_free(KtCtx *);
int32_t kt_ctx_poisoned(const KtCtx *);
int32_t kt_ctx_error(const KtCtx *, uint32_t *, uint32_t *);
/* Embedders may define KER_RT_EMBEDDER_ONLY before including this header.
 * Generated C uses the default private ABI exposed below. */
#ifndef KER_RT_EMBEDDER_ONLY
#include <stdatomic.h>
#include <setjmp.h>
#include <limits.h>
#include <float.h>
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
    KtBoundary *boundary; KtTask *task; KtAbort abort; KtError error;
    uint64_t sip_key[2], rng[4], next_generation; uintptr_t stack_low, stack_high;
    uint32_t status; uint8_t poisoned, active, embedded, draining;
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
       KT_SCAN_SORTED, KT_SCAN_NODE, KT_SCAN_SHAPE, KT_SCAN_LEASE, KT_SCAN_TENSOR };
enum { KT_D_CONS, KT_D_STORAGE, KT_D_DICT, KT_D_PAGE, KT_D_SORTED,
       KT_D_NODE, KT_D_SHAPE, KT_D_LEASE, KT_D_TENSOR, KT_D_BUILTIN_COUNT };
enum { KT_DTYPE_F64=1, KT_DTYPE_STRING, KT_DTYPE_BYTES };
enum { KT_ERR_OOM=1, KT_ERR_OVERFLOW, KT_ERR_INVALID, KT_ERR_THREAD };
enum { KT_LEASE_EXCLUSIVE=1, KT_LEASE_IMMUTABLE=2 };
struct KtImage { const KtTypeDesc *descs; uint32_t ndescs; };
struct KtLease { KtHeader h; KtHeader *producer; uint64_t device, fence, epoch;
                 uint32_t released, flags; };
struct KtShape { KtHeader h; uint32_t ndim, reserved; int64_t dims_strides[]; };
struct KtBoundary { jmp_buf jump; KtBoundary *outer; };
typedef void (*KtNativeRelease)(void *); /* trusted native, non-reentrant, noexcept */
typedef void (*KtEntry)(KtCtx *, void *);
typedef struct { uint64_t allocations, reuses, frees, node_copies, system_allocations, live_blocks; } KtStats;
int32_t kt_ctx_run(KtCtx *, KtEntry, void *);
_Noreturn void kt_trap(KtCtx *, uint32_t, uint32_t, const char *);
KtResource *kt_resource_reserve(KtCtx *);
void kt_resource_arm(KtCtx *, KtResource *, KtNativeRelease, void *);
void kt_resource_arm_fd(KtCtx *, KtResource *, int);
void kt_resource_arm_lock(KtCtx *, KtResource *, pthread_mutex_t *);
void kt_resource_disarm(KtCtx *, KtResource *);
void kt_resource_drain(KtCtx *);
KtStats kt_stats(const KtCtx *);
void kt_fail_after(KtCtx *, uint64_t); /* deterministic allocation fault injection */
void kt_ctx_set_image(KtCtx *, const KtImage *); /* before allocating; custom ids >= builtins */
KtHeader *kt_alloc(KtCtx *, uint32_t, uint16_t);
void kt_retain(KtCtx *, KtHeader *);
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
typedef struct { KtKeyKind kind; KtCompare cmp; KtHash hash; const void *data; } KtOrd;
typedef struct KtDict KtDict;
typedef struct KtSortedDict KtSortedDict;
/* Mutators consume one root and owned key/value; lookups/iterators borrow.
 * Comparator evidence must outlive maps; hash=NULL for custom ordered fallback. */
KtDict *kt_dict_new(KtCtx *, const KtOrd *);
KtDict *kt_dict_put(KtCtx *, KtDict *, KtValue, KtValue);
KtDict *kt_dict_remove(KtCtx *, KtDict *, KtValue); /* key borrowed */
int kt_dict_get(const KtCtx *, const KtDict *, KtValue, KtValue *);
size_t kt_dict_size(const KtDict *);
int kt_dict_next(const KtDict *, size_t *, KtValue *, KtValue *);
int kt_dict_eq(const KtCtx *, const KtDict *, const KtDict *, KtCompare, const void *);
KtSortedDict *kt_sorted_new(KtCtx *, const KtOrd *);
KtSortedDict *kt_sorted_put(KtCtx *, KtSortedDict *, KtValue, KtValue);
KtSortedDict *kt_sorted_remove(KtCtx *, KtSortedDict *, KtValue);
int kt_sorted_get(const KtSortedDict *, KtValue, KtValue *);
size_t kt_sorted_size(const KtSortedDict *);
typedef struct { const void *nodes[64]; uint16_t pos[64]; unsigned depth;
                 const KtSortedDict *root; KtValue hi; int bounded; } KtSortedIter;
void kt_sorted_iter(const KtSortedDict *, KtSortedIter *);
void kt_sorted_range(const KtSortedDict *, KtValue, KtValue, KtSortedIter *);
int kt_sorted_next(KtSortedIter *, KtValue *, KtValue *);
int kt_sorted_min(const KtSortedDict *, KtValue *, KtValue *);
int kt_sorted_max(const KtSortedDict *, KtValue *, KtValue *);
int kt_sorted_cmp(const KtSortedDict *, const KtSortedDict *, KtCompare, const void *);
int kt_sorted_eq(const KtSortedDict *, const KtSortedDict *, KtCompare, const void *);
/* Compiler-supplied formatter receives borrowed entries in sorted order. */
typedef void (*KtShowEntry)(KtCtx *, KtValue, KtValue, void *);
void kt_sorted_show(KtCtx *, const KtSortedDict *, KtShowEntry, void *);

typedef void *KtEvidence;
typedef struct KtTape KtTape;
typedef void (*KtClause)(KtCtx *, KtEvidence, KtPrompt *, const KtValue *, KtValue *, KtValue *);
typedef KtValue (*KtPost)(KtCtx *, KtValue, KtValue *, size_t);
struct KtPrompt { KtPrompt *parent; KtEvidence outer_evidence; uint64_t label_key, generation;
                  KtValue state_slot; uint8_t occupied; const KtClause *clauses; KtTape *tape; };
void kt_prompt_push(KtCtx *, KtPrompt *, uint64_t, KtEvidence, KtValue, const KtClause *);
void kt_prompt_pop(KtCtx *, KtPrompt *);
KtValue kt_prompt_take(KtCtx *, KtPrompt *);
void kt_prompt_resume(KtCtx *, KtPrompt *, KtValue, KtValue, KtValue *);
void kt_abort_set(KtCtx *, KtPrompt *, uint32_t, KtHeader *);
KtHeader *kt_abort_claim(KtCtx *, KtPrompt *, uint32_t *);
void kt_tape_push(KtCtx *, KtPrompt *, KtPost, KtValue *, size_t);
KtValue kt_tape_fold(KtCtx *, KtPrompt *, KtValue);
#endif /* private ABI */
#endif
