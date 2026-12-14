#ifndef KER_RT_COLLECTIONS_H
#define KER_RT_COLLECTIONS_H
/* Ker v0.6 production collections and algorithms (Wave 6-1B).
 *
 * A separate translation unit over the v0.4 runtime ABI (runtime_v2.h): it
 * calls only exported runtime functions and needs no runtime change, so the
 * code generator can switch Dict, SortedDict, Set, Array::sort, List::sort
 * and string search to these entry points one at a time.
 *
 * Object model. Every node is an ordinary runtime heap object: a
 * KT_DTYPE_VAL KtStorage whose first `bytes / sizeof(KtValue)` slots are
 * KtValues the runtime's scanner already visits (child nodes, keys, values)
 * and whose spare capacity holds raw, unscanned columns (hash slots,
 * numeric keys, string heads, counts). kt_drop, kt_retain, kt_mark_shared,
 * kt_ctx_owns_header and kt_stats therefore treat them like any other
 * value, and a trap frees them with the rest of the heap. epoch carries a
 * private magic, so the entry points below can reject a foreign object.
 *
 * Handles. KtV6Dict, KtV6SortedDict and KtV6Set are opaque. A handle is a
 * KtHeader-headed heap object: (KtHeader *)p, or the kt_v6_*_header helpers,
 * may be retained, dropped, marked shared or wrapped with kt_ref.
 *
 * Ownership follows the runtime's maps: a mutator consumes its root and its
 * owned key/value arguments (remove and lookups borrow their key) and
 * returns the new root; reads, iterators and comparisons borrow. A unique
 * root (rc == 1 along the touched path) is updated in place without
 * allocating (Perceus FBIP); a shared one is path-copied, so every older
 * version stays valid. kt_ctx_set_storage_reuse(ctx, 0) makes every update
 * copy, as it does for arrays.
 *
 * Law Zero. Keys are equal exactly when cmp says Equal: Float keys use the
 * NumPy total order of kt_float_order (-0.0 == 0.0; every NaN, whatever its
 * sign or payload, equals every NaN and sorts after +inf), and equal floats
 * hash identically. A map keeps the representation of the key that was
 * inserted first; overwriting replaces only the value. */
#include "runtime_v2.h"
#ifdef KER_RT_EMBEDDER_ONLY
#error "rt_collections.h needs the runtime's private ABI (do not define KER_RT_EMBEDDER_ONLY)"
#endif

/* The `epoch` word of a Dict / SortedDict (and Set) root: generated code
 * checks it to tell a v6 collection handle from an ordinary Array[Value]
 * storage when it narrows a dynamically typed reference. */
#define KT_V6_EPOCH_DICT (UINT64_C(0x4b5636c000000000) | UINT64_C(1))
#define KT_V6_EPOCH_SDICT (UINT64_C(0x4b5636c000000000) | UINT64_C(6))

/* ---- Law Zero scalar helpers ------------------------------------------- */
/* Three-way NumPy total order on doubles (-1, 0, 1); identical to comparing
 * kt_float_order(a) with kt_float_order(b). */
int kt_v6_float_cmp(double a, double b);
/* a == b under Law Zero (NaN == NaN, -0.0 == 0.0). */
int kt_v6_float_eq(double a, double b);
/* Three-way comparison of two values by ord (NULL = the default order on
 * Unit, Int and Float values; a Ref value without an ord traps). */
int kt_v6_val_cmp(KtCtx *, const KtOrd *ord, KtValue a, KtValue b);

/* ---- Dict[k, v]: insertion-ordered, wide-paged persistent hash map ------
 * Entries live in an append-only radix vector (62-entry leaves under
 * 16-way spine nodes) and a separate open-addressing index of
 * (hash32, entry id) slots lives in 248-slot pages under 64-way spine
 * nodes. Overwriting a key in a shared map copies one entry leaf and its
 * spine path, never the table; the index is not touched. Keys are hashed
 * with SipHash-1-3 under the context's random key (generic Ord hashes are
 * re-mixed through it too), so keys built to collide on low bits spread
 * like random ones. An Ord without a hash (KT_KEY_GENERIC, hash == NULL)
 * gets an ordered index instead: a KtV6SortedDict from key to entry id.
 *
 * Order: iteration is insertion order. Overwriting an existing key keeps
 * its position and its original key; removing a key and inserting it again
 * appends it at the end. key_kind and val_kind are the KtValue tags every
 * key and value must carry (as kt_dict_new). */
typedef struct KtV6Dict KtV6Dict;
static inline KtHeader *kt_v6_dict_header(KtV6Dict *d) { return (KtHeader *)(void *)d; }
KtV6Dict *kt_v6_dict_new(KtCtx *, const KtOrd *, uint32_t key_kind, uint32_t val_kind);
/* Consumes d, key and val. */
KtV6Dict *kt_v6_dict_put(KtCtx *, KtV6Dict *, KtValue key, KtValue val);
/* Consumes d, borrows key; a missing key returns d unchanged. */
KtV6Dict *kt_v6_dict_remove(KtCtx *, KtV6Dict *, KtValue key);
/* Borrowed value in *val (val may be NULL). */
int kt_v6_dict_get(const KtCtx *, const KtV6Dict *, KtValue key, KtValue *val);
int kt_v6_dict_contains(const KtCtx *, const KtV6Dict *, KtValue key);
size_t kt_v6_dict_size(const KtV6Dict *);
/* Position-based walk in insertion order (borrowed key and value); start
 * with *pos == 0. Each call is O(log n); prefer the iterator below. */
int kt_v6_dict_next(const KtV6Dict *, size_t *pos, KtValue *key, KtValue *val);
typedef struct { const void *dict; const KtValue *cur; uint64_t pos, leaf_end; } KtV6DictIter;
void kt_v6_dict_iter(const KtV6Dict *, KtV6DictIter *);
int kt_v6_dict_iter_next(KtV6DictIter *, KtValue *key, KtValue *val);
/* Order-sensitive equality and lexicographic order on the entry sequence
 * (Law Zero: d1 == d2 exactly when d1.entries() == d2.entries()). veq/vcmp
 * compare values (NULL: the default order, which traps on Ref values). */
int kt_v6_dict_eq(KtCtx *, const KtV6Dict *, const KtV6Dict *, KtCompare veq, const void *data);
int kt_v6_dict_cmp(KtCtx *, const KtV6Dict *, const KtV6Dict *, KtCompare vcmp, const void *data);
/* Order-independent: the same keys bound to equal values. */
int kt_v6_dict_same_bindings(KtCtx *, const KtV6Dict *, const KtV6Dict *, KtCompare veq, const void *data);

/* ---- SortedDict[k, v] and Set[k]: prefix-head wide B+ tree -------------
 * Int and Float keys use 64-wide nodes with an inline key column (Float
 * keys are stored as kt_float_order keys, so a search is an integer scan;
 * the first-inserted representation of the zero key and of the NaN key is
 * kept in the map, so iteration returns exactly the keys inserted).
 * String and Bytes keys use 32-wide nodes that store a per-node common
 * prefix length and an inline big-endian 8-byte head of every key after
 * that prefix, so a search compares inline integers and touches key bytes
 * only on a head tie. Other keys (KT_KEY_GENERIC: tuples, user ADTs) use
 * 32-wide nodes and the ord's comparator. */
typedef struct KtV6SortedDict KtV6SortedDict;
typedef KtV6SortedDict KtV6Set;
static inline KtHeader *kt_v6_sdict_header(KtV6SortedDict *d) { return (KtHeader *)(void *)d; }
KtV6SortedDict *kt_v6_sdict_new(KtCtx *, const KtOrd *);
/* Consumes d, key and val. */
KtV6SortedDict *kt_v6_sdict_put(KtCtx *, KtV6SortedDict *, KtValue key, KtValue val);
/* Consumes d, borrows key. */
KtV6SortedDict *kt_v6_sdict_remove(KtCtx *, KtV6SortedDict *, KtValue key);
int kt_v6_sdict_get(const KtV6SortedDict *, KtValue key, KtValue *val);
/* Like get, also reporting the stored (first-inserted) key; both borrowed. */
int kt_v6_sdict_get_entry(const KtV6SortedDict *, KtValue key, KtValue *stored_key, KtValue *val);
size_t kt_v6_sdict_size(const KtV6SortedDict *);
/* Tree height (0 = a single leaf). */
unsigned kt_v6_sdict_height(const KtV6SortedDict *);
int kt_v6_sdict_min(const KtV6SortedDict *, KtValue *key, KtValue *val);
int kt_v6_sdict_max(const KtV6SortedDict *, KtValue *key, KtValue *val);
#define KT_V6_SORTED_MAX_DEPTH 32
typedef struct {
    const void *nodes[KT_V6_SORTED_MAX_DEPTH]; uint16_t pos[KT_V6_SORTED_MAX_DEPTH];
    unsigned depth; const KtOrd *ord; const void *map; KtValue hi; int bounded;
} KtV6SortedIter;
/* Ascending iteration over every entry, or over keys in [lo, hi). The map
 * and the bound keys must stay alive while the iterator is used. */
void kt_v6_sdict_iter(const KtV6SortedDict *, KtV6SortedIter *);
void kt_v6_sdict_range(const KtV6SortedDict *, KtValue lo, KtValue hi, KtV6SortedIter *);
int kt_v6_sdict_next(KtV6SortedIter *, KtValue *key, KtValue *val);
int kt_v6_sdict_eq(KtCtx *, const KtV6SortedDict *, const KtV6SortedDict *, KtCompare veq, const void *data);
int kt_v6_sdict_cmp(KtCtx *, const KtV6SortedDict *, const KtV6SortedDict *, KtCompare vcmp, const void *data);

/* A Set is a SortedDict whose values are Unit: equality is
 * order-independent (one canonical sorted representation). */
KtV6Set *kt_v6_set_new(KtCtx *, const KtOrd *);
KtV6Set *kt_v6_set_insert(KtCtx *, KtV6Set *, KtValue elem);   /* consumes set and elem */
KtV6Set *kt_v6_set_remove(KtCtx *, KtV6Set *, KtValue elem);   /* consumes set, borrows elem */
int kt_v6_set_contains(const KtV6Set *, KtValue elem);
size_t kt_v6_set_size(const KtV6Set *);
/* Consume a, borrow b. An element present in both keeps a's representation.
 * A small operand is merged by persistent point updates (sharing the large
 * tree); comparable sizes are merged linearly and bulk-built. */
KtV6Set *kt_v6_set_union(KtCtx *, KtV6Set *a, const KtV6Set *b);
KtV6Set *kt_v6_set_intersection(KtCtx *, KtV6Set *a, const KtV6Set *b);
KtV6Set *kt_v6_set_difference(KtCtx *, KtV6Set *a, const KtV6Set *b);
int kt_v6_set_eq(KtCtx *, const KtV6Set *, const KtV6Set *);
int kt_v6_set_is_subset(KtCtx *, const KtV6Set *a, const KtV6Set *b);

/* ---- Sorting -------------------------------------------------------------
 * Array::sort uses stable radix sorting for disordered numeric arrays
 * and Timsort for short inputs, long runs and general values.
 * O(n) on sorted and strictly reverse-sorted input,
 * O(n log n) worst case. Consumes arr and returns it sorted: in place when
 * it is unique and unborrowed (one scratch buffer of n/2 + 1 elements,
 * none when the input is a single run), else a sorted copy (none when a
 * shared array is already sorted). KT_DTYPE_I64 sorts by
 * value, KT_DTYPE_F64 by kt_float_order (stable, so -0.0/0.0 and NaN
 * payloads keep their relative order), KT_DTYPE_VAL by ord (NULL: the
 * default Unit/Int/Float order). */
KtStorage *kt_v6_array_sort(KtCtx *, KtStorage *arr, const KtOrd *ord);

/* List::sort: stable FBIP natural merge sort on cons cells. A cell is a
 * Cons when it is non-NULL and its tag is cons_tag; anything else (NULL or
 * a Nil cell) ends the list and stays its terminator. tail_off is the byte
 * offset of the strong tail pointer, head_off that of the head, whose
 * representation head_kind gives. Cells reached only through unique cells
 * are relinked in place (0 allocations); from the first shared cell on,
 * cells are copied (kt_alloc with the same descriptor, strong fields
 * retained), so other references never see a change. O(n) on sorted and
 * strictly reverse-sorted lists. Consumes list. */
/* KT_V6_HEAD_CELL passes kt_ref(cell_a) and kt_ref(cell_b) directly to a
 * KT_KEY_GENERIC KtOrd comparator so inline Pod/tuple/arbitrary heads sort
 * in place with 0 cons-cell allocations. */
enum { KT_V6_HEAD_I64 = 0, KT_V6_HEAD_F64 = 1, KT_V6_HEAD_VAL = 2, KT_V6_HEAD_REF = 3, KT_V6_HEAD_CELL = 4 };
typedef struct { uint32_t tail_off, head_off; uint16_t cons_tag, head_kind; } KtV6ListLayout;
/* The builtin KtCons list (KT_D_CONS cells, Int heads, NULL terminator). */
extern const KtV6ListLayout kt_v6_cons_layout;
KtHeader *kt_v6_list_sort(KtCtx *, KtHeader *list, const KtV6ListLayout *, const KtOrd *ord);
static inline KtCons *kt_v6_cons_sort(KtCtx *c, KtCons *list) {
    return (KtCons *)(void *)kt_v6_list_sort(c, (KtHeader *)(void *)list, &kt_v6_cons_layout, NULL);
}

/* ---- Linear-time substring search -----------------------------------------
 * Crochemore-Perrin Two-Way with a last-byte skip table: O(n + m) time and
 * O(1) extra space in the worst case (no quadratic blow-up on needles such
 * as a^(m-1)b), sublinear on typical text. The first byte is located with
 * memchr; needles of 1-4 bytes use a rolling-window scan. Byte offsets; -1
 * when absent; an empty needle matches at 0 (at `from` for find_from).
 * Embedded NUL bytes are ordinary bytes. */
int64_t kt_v6_bytes_find(const void *hay, size_t n, const void *needle, size_t m);
int64_t kt_v6_str_find(const KtStorage *s, const KtStorage *sub);
int64_t kt_v6_str_find_from(const KtStorage *s, const KtStorage *sub, size_t from);
int kt_v6_str_contains(const KtStorage *s, const KtStorage *sub);
#endif
