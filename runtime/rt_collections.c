/* Ker v0.6 production collections and algorithms (Wave 6-1B). See
 * rt_collections.h for the object model and the contracts. */
#if defined(__APPLE__)
# ifndef _DARWIN_C_SOURCE
#  define _DARWIN_C_SOURCE 1
# endif
#elif defined(__linux__)
# ifndef _GNU_SOURCE
#  define _GNU_SOURCE 1
# endif
#else
# ifndef _POSIX_C_SOURCE
#  define _POSIX_C_SOURCE 200809L
# endif
#endif
#include "rt_collections.h"
#include <string.h>

/* ==========================================================================
 * 0. Node substrate
 *
 * A node is a KT_DTYPE_VAL KtStorage: `bytes` covers the KtValue slots the
 * runtime scanner visits; [bytes, capacity) is raw space it never reads.
 * Nodes are made by kt_storage_new (one memcpy from a zero page or from the
 * node being copied), which keeps them inline, counted in kt_stats and freed
 * by the ordinary drop path. Invariant: a scanned slot that this module does
 * not own is always Unit, never a stale reference.
 * ========================================================================== */
#define V6_MAGIC UINT64_C(0x4b5636c000000000)
enum { V6N_DICT = 1, V6N_ESPINE, V6N_ELEAF, V6N_ISPINE, V6N_ILEAF, V6N_SDICT, V6N_SNODE, V6N_SCRATCH };
_Static_assert((V6_MAGIC | V6N_DICT) == KT_V6_EPOCH_DICT && (V6_MAGIC | V6N_SDICT) == KT_V6_EPOCH_SDICT,
               "rt_collections.h root epochs");
#define V6_NODE_MAX 2048u
static const unsigned char v6_zero[V6_NODE_MAX] = {0};
/* A removed Dict entry's key slot: not KT_REF, so the scanner ignores it. */
#define V6_TAG_DEAD UINT64_C(0xDEAD)
#define V6_MUT(p) ((KtStorage *)(uintptr_t)(const void *)(p))

static inline KtStorage *v6_sto(KtValue v) { return (KtStorage *)(void *)v.u.p; }
static inline KtValue v6_refv(KtStorage *s) { KtValue v; v.tag = KT_REF; v.u.p = &s->h; return v; }
static inline KtValue v6_unitv(void) { KtValue v; v.tag = KT_UNIT; v.u.i = 0; return v; }
static inline KtHeader *v6_ord_hdr(const KtOrd *o) { return (KtHeader *)(uintptr_t)(const void *)&o->h; }
static inline KtValue v6_ordv(const KtOrd *o) { KtValue v; v.tag = KT_REF; v.u.p = v6_ord_hdr(o); return v; }
static inline const KtOrd *v6_ord_of(KtValue v) { return (const KtOrd *)(const void *)v.u.p; }

/* Perceus uniqueness, honouring the context's `--no-reuse` switch. */
static inline int v6_unique(const KtCtx *c, const KtHeader *h) {
    return !c->storage_reuse_off && atomic_load_explicit(&h->rc, memory_order_relaxed) == 1;
}
/* Inline fast paths with the runtime's exact semantics: a positive count is
 * thread-local; shared (negative), immortal (0) and saturating counts go
 * through kt_retain / kt_drop. */
static inline void v6_retain(KtCtx *c, KtHeader *h) {
    int64_t r = atomic_load_explicit(&h->rc, memory_order_relaxed);
    if (r > 0 && r < INT64_MAX) atomic_store_explicit(&h->rc, r + 1, memory_order_relaxed);
    else kt_retain(c, h);
}
static inline void v6_release(KtCtx *c, KtHeader *h) {
    int64_t r = atomic_load_explicit(&h->rc, memory_order_relaxed);
    if (r > 1) atomic_store_explicit(&h->rc, r - 1, memory_order_relaxed);
    else kt_drop(c, h);
}
static inline void v6_vretain(KtCtx *c, KtValue v) { if (v.tag == KT_REF && v.u.p) v6_retain(c, v.u.p); }
static inline void v6_vrelease(KtCtx *c, KtValue v) { if (v.tag == KT_REF && v.u.p) v6_release(c, v.u.p); }

static KtStorage *v6_node(KtCtx *c, unsigned kind, size_t scanned, size_t total, const void *src) {
    if ((!src && total > V6_NODE_MAX) || scanned * sizeof(KtValue) > total)
        kt_trap(c, KT_ERR_INVALID, 0, "v6 node size");
    KtStorage *s = kt_storage_new(c, KT_DTYPE_BYTES, src ? src : (const void *)v6_zero, total);
    s->dtype = KT_DTYPE_VAL;
    s->bytes = (uint64_t)scanned * sizeof(KtValue);
    s->epoch = V6_MAGIC | kind;
    return s;
}
/* A copy of n owning its own reference to every child. */
static KtStorage *v6_clone(KtCtx *c, const KtStorage *n) {
    size_t scanned = (size_t)(n->bytes / sizeof(KtValue));
    KtStorage *q = v6_node(c, (unsigned)(n->epoch & 0xffu), scanned, (size_t)n->capacity, n->data);
    const KtValue *s = (const KtValue *)q->data;
    for (size_t i = 0; i < scanned; i++) v6_vretain(c, s[i]);
    return q;
}
/* The node in *slot, made unique: a shared node is copied (path copying)
 * and the slot repointed. Callers make the parent unique first, so a
 * descendant of a shared node always looks shared. */
static KtStorage *v6_slot_mut(KtCtx *c, KtValue *slot) {
    KtStorage *n = v6_sto(*slot);
    if (v6_unique(c, &n->h)) return n;
    KtStorage *q = v6_clone(c, n);
    v6_release(c, &n->h);
    slot->u.p = &q->h;
    return q;
}
static KtStorage *v6_mut_or_new(KtCtx *c, KtValue *slot, unsigned kind, size_t scanned, size_t total) {
    if (slot->tag == KT_REF) return v6_slot_mut(c, slot);
    KtStorage *n = v6_node(c, kind, scanned, total, NULL);
    *slot = v6_refv(n);
    return n;
}
/* Moves src's scanned slots into the larger dst (copying references when
 * src is shared) and gives up the caller's reference to src. */
static void v6_adopt(KtCtx *c, KtStorage *dst, KtStorage *src) {
    size_t n = (size_t)src->bytes;
    memcpy(dst->data, src->data, n);
    if (v6_unique(c, &src->h)) src->bytes = 0; /* moved: nothing left to scan */
    else {
        const KtValue *v = (const KtValue *)dst->data;
        for (size_t i = 0; i < n / sizeof(KtValue); i++) v6_vretain(c, v[i]);
    }
    v6_release(c, &src->h);
}
/* Scratch on the runtime heap (a trap frees it with everything else). */
static KtStorage *v6_scratch_words(KtCtx *c, size_t words) {
    KtStorage *s = kt_array_range(c, 0, (int64_t)(words ? words : 1));
    s->epoch = V6_MAGIC | V6N_SCRATCH;
    return s;
}
static KtStorage *v6_scratch_vals(KtCtx *c, size_t n) {
    KtStorage *s = v6_scratch_words(c, 2 * n);
    memset(s->data, 0, (size_t)s->capacity);
    s->dtype = KT_DTYPE_VAL;
    s->bytes = (uint64_t)n * sizeof(KtValue);
    return s;
}

/* ==========================================================================
 * 1. Law Zero: float order, key comparison, SipHash
 * ========================================================================== */
#define V6_F_ABS UINT64_C(0x7fffffffffffffff)
#define V6_F_INF UINT64_C(0x7ff0000000000000)
#define V6_F_QNAN UINT64_C(0x7ff8000000000000)
#define V6_F_SIGN UINT64_C(0x8000000000000000)
static inline uint64_t v6_fbits(double f) { uint64_t u; memcpy(&u, &f, sizeof u); return u; }
static inline uint64_t v6_raw(KtValue v) { uint64_t r; memcpy(&r, &v.u, sizeof r); return r; }
/* kt_float_canonical: +-0 -> 0, every NaN -> the canonical quiet NaN. */
static inline uint64_t v6_fcanon(uint64_t u) {
    u = (u << 1) == 0 ? 0 : u;
    return (u & V6_F_ABS) > V6_F_INF ? V6_F_QNAN : u;
}
/* kt_float_order: an unsigned key whose order is the NumPy total order. */
static inline uint64_t v6_ford(uint64_t u) {
    u = v6_fcanon(u);
    return u ^ ((UINT64_C(0) - (u >> 63)) | V6_F_SIGN);
}
static inline int v6_ucmp(uint64_t a, uint64_t b) { return (a > b) - (a < b); }
static inline int v6_icmp(int64_t a, int64_t b) { return (a > b) - (a < b); }
int kt_v6_float_cmp(double a, double b) { return v6_ucmp(v6_ford(v6_fbits(a)), v6_ford(v6_fbits(b))); }
int kt_v6_float_eq(double a, double b) { return v6_fcanon(v6_fbits(a)) == v6_fcanon(v6_fbits(b)); }

static inline const KtStorage *v6_str(KtValue v) { return (const KtStorage *)(const void *)v.u.p; }
static inline int v6_bytes_cmp(const KtStorage *x, const KtStorage *y) {
    size_t n = x->bytes < y->bytes ? (size_t)x->bytes : (size_t)y->bytes;
    int r = n ? memcmp(x->data, y->data, n) : 0;
    if (r) return r < 0 ? -1 : 1;
    return v6_ucmp(x->bytes, y->bytes);
}
static inline int v6_key_cmp(const KtOrd *o, KtValue a, KtValue b) {
    switch (o->kind) {
    case KT_KEY_INT: return v6_icmp(a.u.i, b.u.i);
    case KT_KEY_FLOAT: return v6_ucmp(v6_ford(v6_raw(a)), v6_ford(v6_raw(b)));
    case KT_KEY_STRING: case KT_KEY_BYTES: return v6_bytes_cmp(v6_str(a), v6_str(b));
    default: { int r = o->cmp(a, b, o->data); return (r > 0) - (r < 0); }
    }
}
static inline int v6_key_eq(const KtOrd *o, KtValue a, KtValue b) {
    switch (o->kind) {
    case KT_KEY_INT: return a.u.i == b.u.i;
    case KT_KEY_FLOAT: return v6_fcanon(v6_raw(a)) == v6_fcanon(v6_raw(b));
    case KT_KEY_STRING: case KT_KEY_BYTES: {
        const KtStorage *x = v6_str(a), *y = v6_str(b);
        return x == y || (x->bytes == y->bytes && (!x->bytes || !memcmp(x->data, y->data, (size_t)x->bytes)));
    }
    default: return o->cmp(a, b, o->data) == 0;
    }
}
static int v6_key_ok(const KtOrd *o, KtValue k) {
    switch (o->kind) {
    case KT_KEY_INT: return k.tag == KT_INT;
    case KT_KEY_FLOAT: return k.tag == KT_FLOAT;
    case KT_KEY_STRING: case KT_KEY_BYTES: return k.tag == KT_REF && k.u.p != NULL;
    default: return 1;
    }
}
static void v6_check_key(KtCtx *c, const KtOrd *o, KtValue k) {
    if (!v6_key_ok(o, k)) kt_trap(c, KT_ERR_INVALID, 0, "key kind does not match its Ord");
}
static int v6_ord_valid(const KtOrd *o) {
    return o && (unsigned)o->kind <= KT_KEY_GENERIC && (o->kind != KT_KEY_GENERIC || o->cmp);
}
static int v6_ord_compatible(const KtOrd *a, const KtOrd *b) {
    if (a == b) return 1;
    if (!a || !b || a->kind != b->kind) return 0;
    if (a->kind != KT_KEY_GENERIC) return 1;
    return a->cmp == b->cmp && a->data == b->data;
}
/* The runtime's default value order: by tag, then Unit/Int/Float. */
static int v6_default_cmp(KtCtx *c, KtValue a, KtValue b) {
    if (a.tag != b.tag) return v6_ucmp(a.tag, b.tag);
    switch (a.tag) {
    case KT_UNIT: return 0;
    case KT_INT: return v6_icmp(a.u.i, b.u.i);
    case KT_FLOAT: return v6_ucmp(v6_ford(v6_raw(a)), v6_ford(v6_raw(b)));
    default: kt_trap(c, KT_ERR_INVALID, 0, "missing ref value comparator");
    }
}
int kt_v6_val_cmp(KtCtx *c, const KtOrd *o, KtValue a, KtValue b) {
    return o ? v6_key_cmp(o, a, b) : v6_default_cmp(c, a, b);
}
static int v6_value_cmp(KtCtx *c, KtCompare f, const void *data, KtValue a, KtValue b) {
    if (!f) return v6_default_cmp(c, a, b);
    int r = f(a, b, data);
    return (r > 0) - (r < 0);
}

static inline uint64_t v6_bswap64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_bswap64(x);
#else
    x = ((x & UINT64_C(0x00ff00ff00ff00ff)) << 8) | ((x >> 8) & UINT64_C(0x00ff00ff00ff00ff));
    x = ((x & UINT64_C(0x0000ffff0000ffff)) << 16) | ((x >> 16) & UINT64_C(0x0000ffff0000ffff));
    return (x << 32) | (x >> 32);
#endif
}
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
# define V6_BIG_ENDIAN 1
#endif
static inline uint64_t v6_load_le(const unsigned char *p) {
    uint64_t w; memcpy(&w, p, sizeof w);
#ifdef V6_BIG_ENDIAN
    w = v6_bswap64(w);
#endif
    return w;
}
static inline uint64_t v6_load_be(const unsigned char *p) {
    uint64_t w; memcpy(&w, p, sizeof w);
#ifndef V6_BIG_ENDIAN
    w = v6_bswap64(w);
#endif
    return w;
}
static inline uint64_t v6_rotl(uint64_t x, unsigned b) { return (x << b) | (x >> (64u - b)); }
#define V6_SIPROUND(v) do { \
    (v)[0] += (v)[1]; (v)[1] = v6_rotl((v)[1], 13) ^ (v)[0]; (v)[0] = v6_rotl((v)[0], 32); \
    (v)[2] += (v)[3]; (v)[3] = v6_rotl((v)[3], 16) ^ (v)[2]; \
    (v)[0] += (v)[3]; (v)[3] = v6_rotl((v)[3], 21) ^ (v)[0]; \
    (v)[2] += (v)[1]; (v)[1] = v6_rotl((v)[1], 17) ^ (v)[2]; (v)[2] = v6_rotl((v)[2], 32); \
} while (0)
#define V6_SIPINIT(v, k) do { \
    (v)[0] = (k)[0] ^ UINT64_C(0x736f6d6570736575); (v)[1] = (k)[1] ^ UINT64_C(0x646f72616e646f6d); \
    (v)[2] = (k)[0] ^ UINT64_C(0x6c7967656e657261); (v)[3] = (k)[1] ^ UINT64_C(0x7465646279746573); \
} while (0)
/* SipHash-1-3, bit-identical to kt_siphash13 (word-at-a-time loads). */
static uint64_t v6_sip13(const uint64_t k[2], const void *data, size_t n) {
    const unsigned char *p = (const unsigned char *)data;
    uint64_t v[4], m; size_t i = 0;
    V6_SIPINIT(v, k);
    for (; n - i >= 8; i += 8) { m = v6_load_le(p + i); v[3] ^= m; V6_SIPROUND(v); v[0] ^= m; }
    m = (uint64_t)n << 56;
    for (unsigned j = 0; i < n; i++, j++) m |= (uint64_t)p[i] << (8 * j);
    v[3] ^= m; V6_SIPROUND(v); v[0] ^= m; v[2] ^= 0xff;
    V6_SIPROUND(v); V6_SIPROUND(v); V6_SIPROUND(v);
    return v[0] ^ v[1] ^ v[2] ^ v[3];
}
/* kt_siphash13 of the 8 little-endian bytes of m. */
static inline uint64_t v6_sip13_u64(const uint64_t k[2], uint64_t m) {
    uint64_t v[4], b = UINT64_C(8) << 56;
    V6_SIPINIT(v, k);
    v[3] ^= m; V6_SIPROUND(v); v[0] ^= m;
    v[3] ^= b; V6_SIPROUND(v); v[0] ^= b; v[2] ^= 0xff;
    V6_SIPROUND(v); V6_SIPROUND(v); V6_SIPROUND(v);
    return v[0] ^ v[1] ^ v[2] ^ v[3];
}
/* Keyed hash; equal keys (Law Zero) hash equally. A generic Ord's own hash
 * is re-mixed under the context key so weak low bits cannot cluster. */
static uint64_t v6_hash(const KtCtx *c, const KtOrd *o, KtValue k) {
    switch (o->kind) {
    case KT_KEY_INT: return v6_sip13_u64(c->sip_key, (uint64_t)k.u.i);
    case KT_KEY_FLOAT: return v6_sip13_u64(c->sip_key, v6_fcanon(v6_raw(k)));
    case KT_KEY_STRING: case KT_KEY_BYTES: return v6_sip13(c->sip_key, v6_str(k)->data, (size_t)v6_str(k)->bytes);
    default: return v6_sip13_u64(c->sip_key, o->hash(c->sip_key, k, o->data) ^ UINT64_C(0x9e3779b97f4a7c15));
    }
}

/* ==========================================================================
 * 2. Dict: insertion-ordered wide-paged persistent hash map
 *
 * Entries: radix vector of wide leaves (DE_LEAF entries = 2 slots each, key
 * then value) under 16-way spine nodes; the root leaf of a small map grows
 * 4 -> 8 -> ... -> 62 entries. A shared overwrite copies one leaf and one
 * spine path, and retaining a copied node's children touches one cache line
 * per child: 16-way spines keep that to 16 lines per level (64-way spines
 * measured ~30% slower per persistent update at 100k-1M keys).
 * Index: `cap` raw u64 slots of (hash32 << 32 | entry id + 1), 0 = empty,
 * linear probing from Lemire's reduction of hash32, backward-shift deletion
 * (no tombstones), load <= 1/2. cap <= DI_LEAF is a single leaf; above it
 * cap = DI_LEAF * 2^k with leaves under 64-way spines (an overwrite never
 * touches the index), created on first write.
 * ========================================================================== */
#define DE_LEAF 62u   /* 62 * 32 B = 1984 B: header + leaf = 2048 B */
#define DI_LEAF 248u  /* 248 * 8 B = 1984 B */
#define DS_BITS 4u    /* entry spine */
#define DS_FAN 16u
#define DX_BITS 6u    /* index spine */
#define DX_FAN 64u
#define DI_CAP0 8u
typedef struct {
    KtValue ord, ent, idx;            /* scanned */
    uint64_t used, live, cap;         /* raw from here */
    uint32_t ent_h, idx_h;
    uint8_t key_kind, val_kind, ordered, pad[5];
} DBody;
#define DBODY_SCAN 3u
_Static_assert(offsetof(DBody, used) == DBODY_SCAN * sizeof(KtValue), "dict body layout");
typedef struct { uint64_t slot, id; int found; } DProbe;

static inline DBody *d_body(KtStorage *s) { return (DBody *)s->data; }
static inline const DBody *d_cbody(const KtV6Dict *d) { return (const DBody *)((const KtStorage *)(const void *)d)->data; }
static inline const KtOrd *d_ord(const DBody *b) { return v6_ord_of(b->ord); }
static KtStorage *d_check(KtCtx *c, const KtV6Dict *d) {
    KtStorage *s = V6_MUT(d);
    if (!s || s->epoch != (V6_MAGIC | V6N_DICT)) kt_trap(c, KT_ERR_INVALID, 0, "not a v6 Dict");
    return s;
}
static inline KtV6SortedDict *v6_sd(KtValue v) { return (KtV6SortedDict *)(void *)v.u.p; }

/* ---- entries ---- */
static inline uint64_t de_capacity(const DBody *b) {
    if (b->ent.tag != KT_REF) return 0;
    if (!b->ent_h) return v6_sto(b->ent)->bytes / (2 * sizeof(KtValue));
    return (uint64_t)DE_LEAF << (DS_BITS * b->ent_h);
}
static inline const KtValue *de_at(KtValue root, uint32_t h, uint64_t id) {
    uint64_t leaf = id / DE_LEAF;
    const KtStorage *n = v6_sto(root);
    while (h) {
        --h;
        n = v6_sto(((const KtValue *)n->data)[(leaf >> (DS_BITS * h)) & (DS_FAN - 1)]);
    }
    return (const KtValue *)n->data + 2 * (id % DE_LEAF);
}
static void de_reserve(KtCtx *c, DBody *b, uint64_t id) {
    if (b->ent.tag != KT_REF) {
        v6_mut_or_new(c, &b->ent, V6N_ELEAF, 8, 8 * sizeof(KtValue));
        b->ent_h = 0;
    }
    while (id >= de_capacity(b)) {
        if (!b->ent_h) {
            KtStorage *old = v6_sto(b->ent);
            size_t cap = (size_t)(old->bytes / (2 * sizeof(KtValue)));
            if (cap < DE_LEAF) {
                size_t nc = cap * 2 < DE_LEAF ? cap * 2 : DE_LEAF;
                KtStorage *nl = v6_node(c, V6N_ELEAF, 2 * nc, 2 * nc * sizeof(KtValue), NULL);
                v6_adopt(c, nl, old);
                b->ent = v6_refv(nl);
                continue;
            }
        }
        KtStorage *sp = v6_node(c, V6N_ESPINE, DS_FAN, DS_FAN * sizeof(KtValue), NULL);
        ((KtValue *)sp->data)[0] = b->ent; /* moves the root reference */
        b->ent = v6_refv(sp);
        b->ent_h++;
    }
}
/* Before a shared update copies the path to entry id: start loading every
 * line the copy will touch (each spine's children, whose counts it bumps,
 * and the whole leaf), so those misses overlap in one round instead of
 * arriving one dependent step after another. */
static void de_prefetch_path(const DBody *b, uint64_t id) {
#if defined(__GNUC__) || defined(__clang__)
    uint64_t leaf = id / DE_LEAF;
    const KtStorage *n = v6_sto(b->ent);
    for (uint32_t h = b->ent_h; h;) {
        const KtValue *ch = (const KtValue *)n->data;
        for (unsigned i = 0; i < DS_FAN; i++) if (ch[i].tag == KT_REF) __builtin_prefetch(ch[i].u.p, 1, 3);
        --h;
        n = v6_sto(ch[(leaf >> (DS_BITS * h)) & (DS_FAN - 1)]);
    }
    const unsigned char *p = (const unsigned char *)n->data;
    for (size_t o = 0; o < (size_t)n->bytes; o += 64) __builtin_prefetch(p + o, 0, 3);
#else
    (void)b; (void)id;
#endif
}
/* The two slots of entry id (id < capacity), path-copied and created. */
static KtValue *de_mut(KtCtx *c, DBody *b, uint64_t id) {
    uint64_t leaf = id / DE_LEAF;
    KtValue *slot = &b->ent;
    for (uint32_t h = b->ent_h; h;) {
        --h;
        KtStorage *n = v6_mut_or_new(c, slot, V6N_ESPINE, DS_FAN, DS_FAN * sizeof(KtValue));
        slot = &((KtValue *)n->data)[(leaf >> (DS_BITS * h)) & (DS_FAN - 1)];
    }
    KtStorage *lf = v6_mut_or_new(c, slot, V6N_ELEAF, 2 * DE_LEAF, 2 * DE_LEAF * sizeof(KtValue));
    return (KtValue *)lf->data + 2 * (id % DE_LEAF);
}

/* ---- index ---- */
static inline uint64_t di_home(uint32_t h32, uint64_t cap) { return ((uint64_t)h32 * cap) >> 32; }
static uint32_t di_height(uint64_t cap) {
    if (cap <= DI_LEAF) return 0;
    uint64_t leaves = cap / DI_LEAF; uint32_t h = 1;
    while (leaves > ((uint64_t)1 << (DX_BITS * h))) h++;
    return h;
}
static uint64_t di_next_cap(uint64_t cap) {
    if (cap < 128) return cap * 2;
    if (cap < DI_LEAF) return DI_LEAF;
    return cap * 2;
}
/* Read-only leaf covering slot s: words for [*base, *end), NULL if absent. */
static inline const uint64_t *di_leaf(KtValue root, uint32_t h, uint64_t cap, uint64_t s, uint64_t *base, uint64_t *end) {
    if (!h) { *base = 0; *end = cap; return root.tag == KT_REF ? (const uint64_t *)v6_sto(root)->data : NULL; }
    uint64_t leaf = s / DI_LEAF;
    *base = leaf * DI_LEAF; *end = *base + DI_LEAF;
    if (root.tag != KT_REF) return NULL;
    const KtStorage *n = v6_sto(root);
    while (h) {
        --h;
        KtValue ch = ((const KtValue *)n->data)[(leaf >> (DX_BITS * h)) & (DX_FAN - 1)];
        if (ch.tag != KT_REF) return NULL;
        n = v6_sto(ch);
    }
    return (const uint64_t *)n->data;
}
static inline uint64_t di_get(const DBody *b, uint64_t s) {
    uint64_t base, end;
    const uint64_t *w = di_leaf(b->idx, b->idx_h, b->cap, s, &base, &end);
    return w ? w[s - base] : 0;
}
static uint64_t *di_mut(KtCtx *c, DBody *b, uint64_t s) {
    if (!b->idx_h) {
        KtStorage *lf = v6_mut_or_new(c, &b->idx, V6N_ILEAF, 0, (size_t)b->cap * sizeof(uint64_t));
        return (uint64_t *)lf->data + s;
    }
    uint64_t leaf = s / DI_LEAF;
    KtValue *slot = &b->idx;
    for (uint32_t h = b->idx_h; h;) {
        --h;
        KtStorage *n = v6_mut_or_new(c, slot, V6N_ISPINE, DX_FAN, DX_FAN * sizeof(KtValue));
        slot = &((KtValue *)n->data)[(leaf >> (DX_BITS * h)) & (DX_FAN - 1)];
    }
    KtStorage *lf = v6_mut_or_new(c, slot, V6N_ILEAF, 0, DI_LEAF * sizeof(uint64_t));
    return (uint64_t *)lf->data + (s - leaf * DI_LEAF);
}
/* The entry of key k, or the empty slot that ends its probe run. For a
 * lookup, borrow the adjacent value while the leaf is already in hand. */
static DProbe d_probe(const KtOrd *o, const DBody *b, KtValue k, uint32_t h32, KtValue *value) {
    uint64_t cap = b->cap, s = di_home(h32, cap);
    for (;;) {
        uint64_t base, end;
        const uint64_t *w = di_leaf(b->idx, b->idx_h, cap, s, &base, &end);
        for (; s < end; s++) {
            uint64_t e = w ? w[s - base] : 0;
            if (!e) return (DProbe){s, 0, 0};
            if ((uint32_t)(e >> 32) == h32) {
                uint64_t id = (e & UINT64_C(0xffffffff)) - 1;
                const KtValue *entry = de_at(b->ent, b->ent_h, id);
                if (v6_key_eq(o, entry[0], k)) {
                    if (value) *value = entry[1];
                    return (DProbe){s, id, 1};
                }
            }
        }
        if (s == cap) s = 0;
    }
}
/* Insert into an index this map owns uniquely (growth and rebuilds). */
static void di_insert_fresh(KtCtx *c, DBody *b, uint64_t e) {
    uint64_t s = di_home((uint32_t)(e >> 32), b->cap);
    for (;;) {
        uint64_t *w = di_mut(c, b, s);
        uint64_t end = b->idx_h ? (s / DI_LEAF + 1) * DI_LEAF : b->cap;
        for (; s < end; s++, w++) if (!*w) { *w = e; return; }
        if (s == b->cap) s = 0;
    }
}
static void di_grow(KtCtx *c, DBody *b, uint64_t ncap) {
    if (ncap > ((uint64_t)1 << 32)) kt_trap(c, KT_ERR_OVERFLOW, 0, "dict capacity");
    KtValue old = b->idx; uint32_t oh = b->idx_h; uint64_t ocap = b->cap;
    b->idx = v6_unitv(); b->idx_h = di_height(ncap); b->cap = ncap;
    for (uint64_t s = 0; s < ocap;) {
        uint64_t base, end;
        const uint64_t *w = di_leaf(old, oh, ocap, s, &base, &end);
        if (w) for (uint64_t i = s; i < end; i++) if (w[i - base]) di_insert_fresh(c, b, w[i - base]);
        s = end;
    }
    v6_vrelease(c, old);
}
static void di_remove(KtCtx *c, DBody *b, uint64_t i) {
    uint64_t cap = b->cap, j = i;
    for (;;) {
        j = j + 1 == cap ? 0 : j + 1;
        uint64_t e = di_get(b, j);
        if (!e) break;
        uint64_t home = di_home((uint32_t)(e >> 32), cap);
        int stays = i <= j ? (home > i && home <= j) : (home > i || home <= j);
        if (!stays) { *di_mut(c, b, i) = e; i = j; }
    }
    *di_mut(c, b, i) = 0;
}

/* ---- map ---- */
static KtStorage *d_mut(KtCtx *c, KtStorage *s) {
    if (v6_unique(c, &s->h)) return s;
    KtStorage *q = v6_clone(c, s);
    v6_release(c, &s->h);
    return q;
}
KtV6Dict *kt_v6_dict_new(KtCtx *c, const KtOrd *o, uint32_t key_kind, uint32_t val_kind) {
    if (!v6_ord_valid(o) || key_kind > KT_REF || val_kind > KT_REF ||
        (o->kind == KT_KEY_INT && key_kind != KT_INT) ||
        (o->kind == KT_KEY_FLOAT && key_kind != KT_FLOAT) ||
        ((o->kind == KT_KEY_STRING || o->kind == KT_KEY_BYTES) && key_kind != KT_REF))
        kt_trap(c, KT_ERR_INVALID, 0, "dict kind");
    KtStorage *s = v6_node(c, V6N_DICT, DBODY_SCAN, sizeof(DBody), NULL);
    DBody *b = d_body(s);
    b->ord = v6_ordv(o); kt_retain(c, v6_ord_hdr(o));
    b->key_kind = (uint8_t)key_kind; b->val_kind = (uint8_t)val_kind;
    b->ordered = (uint8_t)(o->kind == KT_KEY_GENERIC && !o->hash);
    b->cap = DI_CAP0;
    return (KtV6Dict *)(void *)s;
}
static void d_oindex_put(KtCtx *c, DBody *b, KtValue k, uint64_t id) {
    KtV6SortedDict *ix = b->idx.tag == KT_REF ? v6_sd(b->idx) : kt_v6_sdict_new(c, d_ord(b));
    b->idx = v6_unitv();
    v6_vretain(c, k); /* the index owns its own reference to the key */
    ix = kt_v6_sdict_put(c, ix, k, kt_int((int64_t)id));
    b->idx = v6_refv((KtStorage *)(void *)ix);
}
/* Appends (k, v), owned, for a key known to be absent; growth done. */
static void d_append(KtCtx *c, DBody *b, KtValue k, KtValue v, uint64_t slot, uint32_t h32, int fresh) {
    uint64_t id = b->used;
    if (id >= UINT32_MAX - 1) kt_trap(c, KT_ERR_OVERFLOW, 0, "dict size");
    de_reserve(c, b, id);
    KtValue *e = de_mut(c, b, id);
    e[0] = k; e[1] = v;
    if (b->ordered) d_oindex_put(c, b, k, id);
    else if (fresh) di_insert_fresh(c, b, ((uint64_t)h32 << 32) | (id + 1));
    else *di_mut(c, b, slot) = ((uint64_t)h32 << 32) | (id + 1);
    b->used = id + 1; b->live++;
}
static void d_overwrite(KtCtx *c, DBody *b, uint64_t id, KtValue k, KtValue v) {
    KtValue *e = de_mut(c, b, id);
    KtValue old = e[1];
    e[1] = v;
    v6_vrelease(c, old);
    v6_vrelease(c, k); /* the first-inserted key stays */
}
static void d_reset(KtCtx *c, DBody *b) {
    KtValue e = b->ent, i = b->idx;
    b->ent = b->idx = v6_unitv(); b->ent_h = b->idx_h = 0;
    b->used = b->live = 0; b->cap = DI_CAP0;
    v6_vrelease(c, e); v6_vrelease(c, i);
}
/* Compaction: live entries re-appended in order to fresh structures. */
static void d_rebuild(KtCtx *c, DBody *b) {
    KtValue oent = b->ent, oidx = b->idx; uint32_t oh = b->ent_h; uint64_t oused = b->used, live = b->live;
    const KtOrd *o = d_ord(b);
    uint64_t cap = DI_CAP0;
    while (live * 2 > cap) cap = di_next_cap(cap);
    b->ent = b->idx = v6_unitv(); b->ent_h = 0; b->idx_h = di_height(cap); b->cap = cap;
    b->used = b->live = 0;
    for (uint64_t id = 0; id < oused; id++) {
        const KtValue *e = de_at(oent, oh, id);
        if (e[0].tag == V6_TAG_DEAD) continue;
        KtValue k = e[0], v = e[1];
        v6_vretain(c, k); v6_vretain(c, v);
        d_append(c, b, k, v, 0, b->ordered ? 0u : (uint32_t)v6_hash(c, o, k), 1);
    }
    v6_vrelease(c, oent); v6_vrelease(c, oidx);
}
KtV6Dict *kt_v6_dict_put(KtCtx *c, KtV6Dict *d, KtValue k, KtValue v) {
    KtStorage *s = d_check(c, d);
    DBody *b = d_body(s);
    const KtOrd *o = d_ord(b);
    if (k.tag != b->key_kind || v.tag != b->val_kind) kt_trap(c, KT_ERR_INVALID, 0, "dict entry kind");
    v6_check_key(c, o, k);
    if (b->ordered) {
        KtValue idv;
        int found = b->idx.tag == KT_REF && kt_v6_sdict_get(v6_sd(b->idx), k, &idv);
        s = d_mut(c, s); b = d_body(s);
        if (found) d_overwrite(c, b, (uint64_t)idv.u.i, k, v);
        else d_append(c, b, k, v, 0, 0, 0);
        return (KtV6Dict *)(void *)s;
    }
    uint32_t h32 = (uint32_t)v6_hash(c, o, k);
    DProbe p = d_probe(o, b, k, h32, NULL);
    if (p.found && !v6_unique(c, &s->h)) de_prefetch_path(b, p.id);
    s = d_mut(c, s); b = d_body(s);
    if (p.found) { d_overwrite(c, b, p.id, k, v); return (KtV6Dict *)(void *)s; }
    if ((b->live + 1) * 2 > b->cap) { di_grow(c, b, di_next_cap(b->cap)); p = d_probe(o, b, k, h32, NULL); }
    d_append(c, b, k, v, p.slot, h32, 0);
    return (KtV6Dict *)(void *)s;
}
static int d_find(const KtCtx *c, const DBody *b, KtValue k, uint64_t *id, uint64_t *slot, KtValue *value) {
    const KtOrd *o = d_ord(b);
    if (k.tag != b->key_kind || !b->live || !v6_key_ok(o, k)) return 0;
    if (b->ordered) {
        KtValue idv;
        if (!kt_v6_sdict_get(v6_sd(b->idx), k, &idv)) return 0;
        *id = (uint64_t)idv.u.i; *slot = 0;
        if (value) *value = de_at(b->ent, b->ent_h, *id)[1];
        return 1;
    }
    DProbe p = d_probe(o, b, k, (uint32_t)v6_hash(c, o, k), value);
    *id = p.id; *slot = p.slot;
    return p.found;
}
KtV6Dict *kt_v6_dict_remove(KtCtx *c, KtV6Dict *d, KtValue k) {
    KtStorage *s = d_check(c, d);
    DBody *b = d_body(s);
    uint64_t id, slot;
    if (!d_find(c, b, k, &id, &slot, NULL)) return d;
    s = d_mut(c, s); b = d_body(s);
    if (b->ordered) {
        KtV6SortedDict *ix = v6_sd(b->idx);
        b->idx = v6_unitv();
        ix = kt_v6_sdict_remove(c, ix, k);
        b->idx = v6_refv((KtStorage *)(void *)ix);
    } else di_remove(c, b, slot);
    KtValue *e = de_mut(c, b, id);
    KtValue ok = e[0], ov = e[1];
    e[0].tag = V6_TAG_DEAD; e[0].u.i = 0; e[1] = v6_unitv();
    b->live--;
    if (!b->live) d_reset(c, b);
    else {
        while (b->used && de_at(b->ent, b->ent_h, b->used - 1)[0].tag == V6_TAG_DEAD) b->used--;
        uint64_t dead = b->used - b->live;
        if (dead > 32 && dead > b->live) d_rebuild(c, b);
    }
    v6_vrelease(c, ok); v6_vrelease(c, ov);
    return (KtV6Dict *)(void *)s;
}
int kt_v6_dict_get(const KtCtx *c, const KtV6Dict *d, KtValue k, KtValue *v) {
    const DBody *b = d_cbody(d);
    uint64_t id, slot;
    return d_find(c, b, k, &id, &slot, v);
}
int kt_v6_dict_contains(const KtCtx *c, const KtV6Dict *d, KtValue k) { return kt_v6_dict_get(c, d, k, NULL); }
size_t kt_v6_dict_size(const KtV6Dict *d) { return (size_t)d_cbody(d)->live; }
int kt_v6_dict_next(const KtV6Dict *d, size_t *pos, KtValue *k, KtValue *v) {
    const DBody *b = d_cbody(d);
    while (*pos < b->used) {
        const KtValue *e = de_at(b->ent, b->ent_h, (uint64_t)(*pos)++);
        if (e[0].tag != V6_TAG_DEAD) {
            if (k) *k = e[0];
            if (v) *v = e[1];
            return 1;
        }
    }
    return 0;
}
void kt_v6_dict_iter(const KtV6Dict *d, KtV6DictIter *it) {
    it->dict = d; it->cur = NULL; it->pos = 0; it->leaf_end = 0;
}
int kt_v6_dict_iter_next(KtV6DictIter *it, KtValue *k, KtValue *v) {
    const DBody *b = d_cbody((const KtV6Dict *)it->dict);
    while (it->pos < b->used) {
        if (!it->cur || it->pos >= it->leaf_end) {
            it->cur = de_at(b->ent, b->ent_h, it->pos);
            it->leaf_end = (it->pos / DE_LEAF + 1) * DE_LEAF;
        }
        const KtValue *e = it->cur;
        it->cur += 2; it->pos++;
        if (e[0].tag != V6_TAG_DEAD) {
            if (k) *k = e[0];
            if (v) *v = e[1];
            return 1;
        }
    }
    return 0;
}
static void d_compat(KtCtx *c, const DBody *a, const DBody *b) {
    if (!v6_ord_compatible(d_ord(a), d_ord(b))) kt_trap(c, KT_ERR_INVALID, 0, "incompatible dict Ord");
}
int kt_v6_dict_eq(KtCtx *c, const KtV6Dict *x, const KtV6Dict *y, KtCompare veq, const void *data) {
    const DBody *a = d_body(d_check(c, x)), *b = d_body(d_check(c, y));
    d_compat(c, a, b);
    if (a->key_kind != b->key_kind || a->val_kind != b->val_kind || a->live != b->live) return 0;
    KtV6DictIter ia, ib; KtValue ka, va, kb, vb;
    kt_v6_dict_iter(x, &ia); kt_v6_dict_iter(y, &ib);
    while (kt_v6_dict_iter_next(&ia, &ka, &va)) {
        if (!kt_v6_dict_iter_next(&ib, &kb, &vb)) return 0;
        if (!v6_key_eq(d_ord(a), ka, kb) || v6_value_cmp(c, veq, data, va, vb)) return 0;
    }
    return 1;
}
int kt_v6_dict_cmp(KtCtx *c, const KtV6Dict *x, const KtV6Dict *y, KtCompare vcmp, const void *data) {
    const DBody *a = d_body(d_check(c, x)), *b = d_body(d_check(c, y));
    d_compat(c, a, b);
    if (a->key_kind != b->key_kind || a->val_kind != b->val_kind)
        kt_trap(c, KT_ERR_INVALID, 0, "incompatible dict kinds");
    KtV6DictIter ia, ib; KtValue ka, va, kb, vb;
    kt_v6_dict_iter(x, &ia); kt_v6_dict_iter(y, &ib);
    for (;;) {
        int ha = kt_v6_dict_iter_next(&ia, &ka, &va), hb = kt_v6_dict_iter_next(&ib, &kb, &vb);
        if (!ha || !hb) return ha - hb;
        int r = v6_key_cmp(d_ord(a), ka, kb);
        if (r) return r;
        r = v6_value_cmp(c, vcmp, data, va, vb);
        if (r) return r;
    }
}
int kt_v6_dict_same_bindings(KtCtx *c, const KtV6Dict *x, const KtV6Dict *y, KtCompare veq, const void *data) {
    const DBody *a = d_body(d_check(c, x)), *b = d_body(d_check(c, y));
    d_compat(c, a, b);
    if (a->key_kind != b->key_kind || a->val_kind != b->val_kind || a->live != b->live) return 0;
    KtV6DictIter it; KtValue k, v, w;
    kt_v6_dict_iter(x, &it);
    while (kt_v6_dict_iter_next(&it, &k, &v))
        if (!kt_v6_dict_get(c, y, k, &w) || v6_value_cmp(c, veq, data, v, w)) return 0;
    return 1;
}

/* ==========================================================================
 * 3. SortedDict / Set: prefix-head wide B+ tree
 *
 * Every tree node has the same frame: 64 scanned slots, a 16-byte meta block
 * at byte 1024 and a raw u64 column at byte 1040.
 *   Int/Float (W = 64): slots = values (leaf) or children (internal);
 *     column = keys (leaf) or separators (internal). Float keys are stored
 *     as kt_float_order keys, so a search is one unsigned compare per key;
 *     the order key fixes every bit except the sign of zero and a NaN's
 *     payload, and a map holds at most one zero key and one NaN key, so the
 *     map header keeps those two first-inserted representations.
 *   String/Bytes, generic (W = 32): slots[0, 32) = values or children,
 *     slots[32, 64) = keys or separators (owned references); for strings
 *     the column holds big-endian 8-byte heads taken after `prefix` bytes.
 * Separators: child i holds keys k with sep[i-1] <= k < sep[i]; a separator
 * may outlive its key (any value in that gap is valid).
 * Prefix invariant: every key/separator of a string node is at least
 * `prefix` bytes long and shares those bytes (prefix need not be maximal).
 * ========================================================================== */
enum { SC_INT = 0, SC_FLOAT = 1, SC_STR = 2, SC_GEN = 3 };
#define SN_SCAN 64u
#define SN_META 1024u
#define SN_COL 1040u
#define SN_BUF 130u
typedef struct { uint16_t count; uint8_t leaf, cls; uint32_t prefix; uint64_t spare; } SMeta;
typedef struct {
    KtValue ord, root;                /* scanned */
    uint64_t size; uint32_t height; uint8_t cls, pad[3];
    uint64_t zbits, nbits;            /* Float: stored zero and NaN keys */
} SBody;
#define SBODY_SCAN 2u
_Static_assert(offsetof(SBody, size) == SBODY_SCAN * sizeof(KtValue), "sorted body layout");
typedef struct { KtValue v[SN_BUF]; KtValue k[SN_BUF]; uint64_t raw[SN_BUF]; } SBuf;

static inline unsigned sc_num(unsigned cls) { return cls <= SC_FLOAT; }
static inline unsigned sc_w(unsigned cls) { return cls <= SC_FLOAT ? 64u : 32u; }
static inline unsigned sc_min(unsigned cls) { return sc_w(cls) / 3u; }
static inline size_t sn_total(unsigned cls) { return SN_COL + (size_t)sc_w(cls) * sizeof(uint64_t); }
static inline KtValue *sn_v(KtStorage *n) { return (KtValue *)n->data; }
static inline KtValue *sn_k(KtStorage *n) { return (KtValue *)n->data + 32; }
static inline uint64_t *sn_c(KtStorage *n) { return (uint64_t *)(void *)((unsigned char *)n->data + SN_COL); }
static inline SMeta *sn_m(KtStorage *n) { return (SMeta *)(void *)((unsigned char *)n->data + SN_META); }
static inline unsigned v6_cls(const KtOrd *o) {
    switch (o->kind) {
    case KT_KEY_INT: return SC_INT;
    case KT_KEY_FLOAT: return SC_FLOAT;
    case KT_KEY_STRING: case KT_KEY_BYTES: return SC_STR;
    default: return SC_GEN;
    }
}
static inline KtValue v6_numkey(unsigned cls, uint64_t raw) {
    KtValue v; v.tag = cls == SC_INT ? KT_INT : KT_FLOAT; memcpy(&v.u, &raw, sizeof raw); return v;
}
/* Numeric column encoding: Int bits as is, Float as its order key. */
static inline uint64_t sc_enc(unsigned cls, KtValue k) { return cls == SC_FLOAT ? v6_ford(v6_raw(k)) : v6_raw(k); }
static inline KtValue sc_dec(unsigned cls, uint64_t raw) {
    if (cls == SC_FLOAT) raw = raw >> 63 ? raw ^ V6_F_SIGN : ~raw; /* the canonical float */
    return v6_numkey(cls, raw);
}
/* Key i (Float: canonical; sd_repr restores the stored representation). */
static inline KtValue sn_key(KtStorage *n, unsigned cls, unsigned i) {
    return sc_num(cls) ? sc_dec(cls, sn_c(n)[i]) : sn_k(n)[i];
}
static KtStorage *sn_new(KtCtx *c, unsigned cls, int leaf) {
    KtStorage *n = v6_node(c, V6N_SNODE, SN_SCAN, sn_total(cls), NULL);
    SMeta *m = sn_m(n);
    m->count = 0; m->leaf = (uint8_t)leaf; m->cls = (uint8_t)cls; m->prefix = 0;
    return n;
}

/* ---- string prefixes and heads ---- */
static inline uint64_t v6_head(const KtStorage *s, size_t p) {
    const unsigned char *d = (const unsigned char *)s->data; size_t n = (size_t)s->bytes;
    if (p >= n) return 0;
    if (n - p >= 8) return v6_load_be(d + p);
    uint64_t h = 0;
    for (size_t i = 0; i < 8; i++) { h <<= 8; if (p + i < n) h |= d[p + i]; }
    return h;
}
static size_t v6_lcp(const KtStorage *a, const KtStorage *b) {
    const unsigned char *x = (const unsigned char *)a->data, *y = (const unsigned char *)b->data;
    size_t n = a->bytes < b->bytes ? (size_t)a->bytes : (size_t)b->bytes, i = 0;
    while (i + 8 <= n && v6_load_le(x + i) == v6_load_le(y + i)) i += 8;
    while (i < n && x[i] == y[i]) i++;
    return i;
}
static inline uint32_t v6_cap32(size_t p) { return p > UINT32_MAX ? UINT32_MAX : (uint32_t)p; }
/* Byte order of a and b, both at least p bytes long and equal there. */
static inline int v6_tail_cmp(const KtStorage *a, const KtStorage *b, size_t p) {
    size_t la = (size_t)a->bytes, lb = (size_t)b->bytes, n = (la < lb ? la : lb) - p;
    int r = n ? memcmp((const unsigned char *)a->data + p, (const unsigned char *)b->data + p, n) : 0;
    if (r) return r < 0 ? -1 : 1;
    return v6_ucmp(la, lb);
}
static void sn_str_heads(KtStorage *n, unsigned nk) {
    const KtValue *kv = sn_k(n); uint64_t *hd = sn_c(n); size_t p = sn_m(n)->prefix;
    for (unsigned i = 0; i < nk; i++) hd[i] = v6_head(v6_str(kv[i]), p);
}
/* Full refresh: the longest common prefix of a sorted run is that of its
 * first and last element. */
static void sn_str_refresh(KtStorage *n, unsigned nk) {
    const KtValue *kv = sn_k(n);
    sn_m(n)->prefix = nk ? v6_cap32(v6_lcp(v6_str(kv[0]), v6_str(kv[nk - 1]))) : 0;
    sn_str_heads(n, nk);
}
/* Key `pos` of nk was just inserted: keep the prefix if it still holds
 * (one head computed), else shrink it to the new common prefix. */
static void sn_str_added(KtStorage *n, unsigned pos, unsigned nk) {
    SMeta *m = sn_m(n); uint64_t *hd = sn_c(n); const KtValue *kv = sn_k(n);
    const KtStorage *ks = v6_str(kv[pos]);
    if (nk == 1) { m->prefix = v6_cap32((size_t)ks->bytes); hd[0] = 0; return; }
    const KtStorage *other = v6_str(kv[pos ? 0 : 1]);
    size_t p = m->prefix;
    if (ks->bytes >= p && (!p || !memcmp(ks->data, other->data, p))) {
        memmove(hd + pos + 1, hd + pos, (size_t)(nk - 1 - pos) * sizeof *hd);
        hd[pos] = v6_head(ks, p);
        return;
    }
    m->prefix = v6_cap32(v6_lcp(ks, other));
    sn_str_heads(n, nk);
}

/* ---- search: first i in [0, nk) with key_i >= q (upper: key_i > q) ---- */
static unsigned sn_bound(const KtOrd *o, KtStorage *n, unsigned cls, unsigned nk, KtValue q, int upper, int *eq) {
    unsigned lo = 0; int found = 0;
    switch (cls) {
    case SC_INT: {
        const int64_t *k = (const int64_t *)(const void *)sn_c(n); int64_t x = q.u.i;
        if (upper) for (unsigned i = 0; i < nk; i++) lo += k[i] <= x;
        else {
            for (unsigned i = 0; i < nk; i++) lo += k[i] < x;
            found = lo < nk && k[lo] == x;
        }
        break;
    }
    case SC_FLOAT: {
        const uint64_t *k = sn_c(n); uint64_t x = v6_ford(v6_raw(q)); /* the column holds order keys */
        if (upper) for (unsigned i = 0; i < nk; i++) lo += k[i] <= x;
        else {
            for (unsigned i = 0; i < nk; i++) lo += k[i] < x;
            found = lo < nk && k[lo] == x;
        }
        break;
    }
    case SC_STR: {
        if (!nk) break;
        const KtValue *kv = sn_k(n);
        size_t p = sn_m(n)->prefix;
        const KtStorage *qs = v6_str(q), *k0 = v6_str(kv[0]);
        size_t ql = (size_t)qs->bytes, pl = ql < p ? ql : p;
        int r = pl ? memcmp(qs->data, k0->data, pl) : 0;
        if (!r && ql < p) r = -1;
        if (r) { lo = r < 0 ? 0 : nk; break; }
        uint64_t qh = v6_head(qs, p);
        const uint64_t *hd = sn_c(n);
        unsigned len = nk;
        while (len) {
            unsigned half = len >> 1, mid = lo + half;
            int c3 = hd[mid] < qh ? -1 : hd[mid] > qh ? 1 : v6_tail_cmp(v6_str(kv[mid]), qs, p);
            if (c3 < 0 || (upper && c3 == 0)) { lo = mid + 1; len -= half + 1; }
            else { found |= c3 == 0; len = half; }
        }
        break;
    }
    default: {
        const KtValue *kv = sn_k(n);
        unsigned len = nk;
        while (len) {
            unsigned half = len >> 1, mid = lo + half;
            int c3 = o->cmp(kv[mid], q, o->data);
            if (c3 < 0 || (upper && c3 == 0)) { lo = mid + 1; len -= half + 1; }
            else { found |= c3 == 0; len = half; }
        }
        break;
    }
    }
    if (eq) *eq = found;
    return lo;
}

/* ---- slot moves ---- */
static void sn_leaf_insert(KtStorage *n, unsigned cls, unsigned pos, KtValue k, KtValue v) {
    SMeta *m = sn_m(n); unsigned cnt = m->count;
    KtValue *vals = sn_v(n);
    memmove(vals + pos + 1, vals + pos, (size_t)(cnt - pos) * sizeof *vals);
    vals[pos] = v;
    m->count = (uint16_t)(cnt + 1);
    if (sc_num(cls)) {
        uint64_t *col = sn_c(n);
        memmove(col + pos + 1, col + pos, (size_t)(cnt - pos) * sizeof *col);
        col[pos] = sc_enc(cls, k);
        return;
    }
    KtValue *kv = sn_k(n);
    memmove(kv + pos + 1, kv + pos, (size_t)(cnt - pos) * sizeof *kv);
    kv[pos] = k;
    if (cls == SC_STR) sn_str_added(n, pos, cnt + 1);
}
static void sn_leaf_erase(KtStorage *n, unsigned cls, unsigned pos) {
    SMeta *m = sn_m(n); unsigned cnt = m->count, tail = cnt - pos - 1;
    KtValue *vals = sn_v(n);
    memmove(vals + pos, vals + pos + 1, (size_t)tail * sizeof *vals);
    vals[cnt - 1] = v6_unitv();
    if (sc_num(cls)) {
        uint64_t *col = sn_c(n);
        memmove(col + pos, col + pos + 1, (size_t)tail * sizeof *col);
    } else {
        KtValue *kv = sn_k(n);
        memmove(kv + pos, kv + pos + 1, (size_t)tail * sizeof *kv);
        kv[cnt - 1] = v6_unitv();
        if (cls == SC_STR) { uint64_t *hd = sn_c(n); memmove(hd + pos, hd + pos + 1, (size_t)tail * sizeof *hd); }
    }
    m->count = (uint16_t)(cnt - 1);
}
/* Inserts separator `sep` at ci and child at ci + 1. */
static void sn_int_insert(KtStorage *n, unsigned cls, unsigned ci, KtValue sep, KtValue child) {
    SMeta *m = sn_m(n); unsigned cnt = m->count, ns = cnt - 1;
    KtValue *ch = sn_v(n);
    memmove(ch + ci + 2, ch + ci + 1, (size_t)(cnt - ci - 1) * sizeof *ch);
    ch[ci + 1] = child;
    m->count = (uint16_t)(cnt + 1);
    if (sc_num(cls)) {
        uint64_t *col = sn_c(n);
        memmove(col + ci + 1, col + ci, (size_t)(ns - ci) * sizeof *col);
        col[ci] = sc_enc(cls, sep);
        return;
    }
    KtValue *kv = sn_k(n);
    memmove(kv + ci + 1, kv + ci, (size_t)(ns - ci) * sizeof *kv);
    kv[ci] = sep;
    if (cls == SC_STR) sn_str_added(n, ci, ns + 1);
}
/* Removes separator si and child si + 1 (their ownership is the caller's). */
static void sn_int_erase(KtStorage *n, unsigned cls, unsigned si) {
    SMeta *m = sn_m(n); unsigned cnt = m->count, ns = cnt - 1;
    KtValue *ch = sn_v(n);
    memmove(ch + si + 1, ch + si + 2, (size_t)(cnt - si - 2) * sizeof *ch);
    ch[cnt - 1] = v6_unitv();
    if (sc_num(cls)) {
        uint64_t *col = sn_c(n);
        memmove(col + si, col + si + 1, (size_t)(ns - si - 1) * sizeof *col);
    } else {
        KtValue *kv = sn_k(n);
        memmove(kv + si, kv + si + 1, (size_t)(ns - si - 1) * sizeof *kv);
        kv[ns - 1] = v6_unitv();
        if (cls == SC_STR) { uint64_t *hd = sn_c(n); memmove(hd + si, hd + si + 1, (size_t)(ns - si - 1) * sizeof *hd); }
    }
    m->count = (uint16_t)(cnt - 1);
}
static void sn_replace_sep(KtCtx *c, KtStorage *p, unsigned cls, unsigned si, KtValue sep, int release_old) {
    if (sc_num(cls)) { sn_c(p)[si] = sc_enc(cls, sep); return; }
    KtValue old = sn_k(p)[si];
    sn_k(p)[si] = sep;
    if (release_old) v6_vrelease(c, old);
    if (cls == SC_STR) sn_str_refresh(p, sn_m(p)->count - 1u);
}
static void sn_buf_key(SBuf *b, unsigned cls, unsigned i, KtValue k) {
    if (sc_num(cls)) b->raw[i] = sc_enc(cls, k); else b->k[i] = k;
}
static KtValue sn_buf_getkey(const SBuf *b, unsigned cls, unsigned i) {
    return sc_num(cls) ? sc_dec(cls, b->raw[i]) : b->k[i];
}
static void sn_buf_open(SBuf *b, unsigned cls, unsigned at, unsigned cnt) { /* shifts keys [at, cnt) up */
    if (sc_num(cls)) memmove(b->raw + at + 1, b->raw + at, (size_t)(cnt - at) * sizeof *b->raw);
    else memmove(b->k + at + 1, b->k + at, (size_t)(cnt - at) * sizeof *b->k);
}
static void sn_gather(KtStorage *n, unsigned cls, SBuf *b, unsigned at) {
    SMeta *m = sn_m(n); unsigned cnt = m->count, nk = m->leaf ? cnt : cnt - 1;
    memcpy(b->v + at, sn_v(n), (size_t)cnt * sizeof(KtValue));
    if (sc_num(cls)) memcpy(b->raw + at, sn_c(n), (size_t)nk * sizeof(uint64_t));
    else memcpy(b->k + at, sn_k(n), (size_t)nk * sizeof(KtValue));
}
/* Writes cnt values/children and their keys/separators from b[from...],
 * clearing every slot past them. */
static void sn_fill(KtStorage *n, unsigned cls, const SBuf *b, unsigned from, unsigned cnt) {
    unsigned W = sc_w(cls), nk = sn_m(n)->leaf ? cnt : cnt - 1;
    KtValue *vals = sn_v(n);
    memcpy(vals, b->v + from, (size_t)cnt * sizeof *vals);
    memset(vals + cnt, 0, (size_t)(W - cnt) * sizeof *vals);
    if (sc_num(cls)) memcpy(sn_c(n), b->raw + from, (size_t)nk * sizeof(uint64_t));
    else {
        KtValue *kv = sn_k(n);
        memcpy(kv, b->k + from, (size_t)nk * sizeof *kv);
        memset(kv + nk, 0, (size_t)(32u - nk) * sizeof *kv);
    }
    sn_m(n)->count = (uint16_t)cnt;
    if (cls == SC_STR) sn_str_refresh(n, nk);
}
/* A node whose slots were all moved out: clear and free it. */
static void sn_free_emptied(KtCtx *c, KtStorage *n) {
    memset(n->data, 0, SN_SCAN * sizeof(KtValue));
    sn_m(n)->count = 0;
    v6_release(c, &n->h);
}

/* ---- insert ---- */
typedef struct { KtStorage *right; KtValue sep; int added; } SIns;
static KtStorage *sn_leaf_split(KtCtx *c, KtStorage *n, unsigned cls, unsigned pos, KtValue k, KtValue v, KtValue *sep) {
    KtStorage *r = sn_new(c, cls, 1);
    SBuf b; unsigned cnt = sn_m(n)->count, total = cnt + 1, left;
    sn_gather(n, cls, &b, 0);
    memmove(b.v + pos + 1, b.v + pos, (size_t)(cnt - pos) * sizeof *b.v);
    b.v[pos] = v;
    sn_buf_open(&b, cls, pos, cnt);
    sn_buf_key(&b, cls, pos, k);
    left = pos == cnt ? cnt : total / 2; /* appending: keep the left node full */
    sn_fill(n, cls, &b, 0, left);
    sn_fill(r, cls, &b, left, total - left);
    *sep = sn_key(r, cls, 0);
    if (!sc_num(cls)) v6_vretain(c, *sep);
    return r;
}
static KtStorage *sn_int_split(KtCtx *c, KtStorage *n, unsigned cls, unsigned ci, KtValue sep, KtValue child, KtValue *up) {
    KtStorage *r = sn_new(c, cls, 0);
    SBuf b; unsigned cnt = sn_m(n)->count, total = cnt + 1, left;
    sn_gather(n, cls, &b, 0);
    memmove(b.v + ci + 2, b.v + ci + 1, (size_t)(cnt - ci - 1) * sizeof *b.v);
    b.v[ci + 1] = child;
    sn_buf_open(&b, cls, ci, cnt - 1);
    sn_buf_key(&b, cls, ci, sep);
    /* Appending keeps the left node nearly full; the right one always gets
     * two children, so only a root can ever have a single child. */
    left = ci + 1 == cnt ? cnt - 1 : total / 2;
    *up = sn_buf_getkey(&b, cls, left - 1);
    sn_fill(n, cls, &b, 0, left);
    sn_fill(r, cls, &b, left, total - left);
    return r;
}
static SIns sn_insert(KtCtx *c, const KtOrd *o, unsigned cls, KtValue *slot, KtValue k, KtValue v) {
    SIns r; r.right = NULL; r.sep = v6_unitv(); r.added = 1;
    KtStorage *n = v6_slot_mut(c, slot);
    SMeta *m = sn_m(n);
    unsigned w = sc_w(cls);
    if (m->leaf) {
        int eq; unsigned pos = sn_bound(o, n, cls, m->count, k, 0, &eq);
        if (eq) {
            KtValue old = sn_v(n)[pos];
            sn_v(n)[pos] = v;
            v6_vrelease(c, old);
            v6_vrelease(c, k); /* the first-inserted key stays */
            r.added = 0;
            return r;
        }
        if (m->count < w) sn_leaf_insert(n, cls, pos, k, v);
        else r.right = sn_leaf_split(c, n, cls, pos, k, v, &r.sep);
        return r;
    }
    unsigned ci = sn_bound(o, n, cls, m->count - 1u, k, 1, NULL);
    SIns s = sn_insert(c, o, cls, &sn_v(n)[ci], k, v);
    if (!s.right) return s;
    if (m->count < w) { sn_int_insert(n, cls, ci, s.sep, v6_refv(s.right)); return r; }
    r.right = sn_int_split(c, n, cls, ci, s.sep, v6_refv(s.right), &r.sep);
    return r;
}

/* ---- remove ---- */
static void sn_rebalance(KtCtx *c, unsigned cls, KtStorage *p, unsigned ci) {
    if (sn_m(p)->count < 2) return;
    unsigned li = ci ? ci - 1 : 0, ri = li + 1, w = sc_w(cls);
    KtStorage *l = v6_slot_mut(c, &sn_v(p)[li]);
    KtStorage *r = v6_slot_mut(c, &sn_v(p)[ri]);
    unsigned nl = sn_m(l)->count, nr = sn_m(r)->count, t = nl + nr, a = t / 2;
    SBuf b;
    if (sn_m(l)->leaf) {
        sn_gather(l, cls, &b, 0);
        sn_gather(r, cls, &b, nl);
        if (t <= w) {
            KtValue old = sn_key(p, cls, li);
            sn_fill(l, cls, &b, 0, t);
            sn_int_erase(p, cls, li);
            if (!sc_num(cls)) v6_vrelease(c, old);
            sn_free_emptied(c, r);
        } else {
            sn_fill(l, cls, &b, 0, a);
            sn_fill(r, cls, &b, a, t - a);
            KtValue sep = sn_key(r, cls, 0);
            if (!sc_num(cls)) v6_vretain(c, sep);
            sn_replace_sep(c, p, cls, li, sep, 1);
        }
        return;
    }
    sn_gather(l, cls, &b, 0);
    sn_buf_key(&b, cls, nl - 1, sn_key(p, cls, li)); /* the parent separator moves down */
    sn_gather(r, cls, &b, nl);
    if (t <= w) {
        sn_fill(l, cls, &b, 0, t);
        sn_int_erase(p, cls, li);
        sn_free_emptied(c, r);
    } else {
        KtValue up = sn_buf_getkey(&b, cls, a - 1);
        sn_fill(l, cls, &b, 0, a);
        sn_fill(r, cls, &b, a, t - a);
        sn_replace_sep(c, p, cls, li, up, 0);
    }
}
static void sn_remove(KtCtx *c, const KtOrd *o, unsigned cls, KtValue *slot, KtValue k) {
    KtStorage *n = v6_slot_mut(c, slot);
    SMeta *m = sn_m(n);
    if (m->leaf) {
        int eq; unsigned pos = sn_bound(o, n, cls, m->count, k, 0, &eq);
        if (!eq) return;
        KtValue ok = sn_key(n, cls, pos), ov = sn_v(n)[pos];
        sn_leaf_erase(n, cls, pos);
        if (!sc_num(cls)) v6_vrelease(c, ok);
        v6_vrelease(c, ov);
        return;
    }
    unsigned ci = sn_bound(o, n, cls, m->count - 1u, k, 1, NULL);
    sn_remove(c, o, cls, &sn_v(n)[ci], k);
    if (sn_m(v6_sto(sn_v(n)[ci]))->count < sc_min(cls)) sn_rebalance(c, cls, n, ci);
}

/* ---- bulk build from a sorted run of distinct owned keys (Unit values) ----
 * Nodes at every level get an even share, so all but a lone root are at
 * least half full. The keys' slots in ks are cleared as they move. */
static KtStorage *sn_build(KtCtx *c, unsigned cls, KtValue *ks, size_t n, uint32_t *height) {
    unsigned w = sc_w(cls);
    size_t cnt = (n + w - 1) / w, base = n / cnt, extra = n % cnt, at = 0;
    KtStorage *lv = v6_scratch_vals(c, cnt), *mn = v6_scratch_words(c, 2 * cnt);
    KtValue *nodes = (KtValue *)lv->data, *mins = (KtValue *)mn->data;
    for (size_t i = 0; i < cnt; i++) {
        unsigned take = (unsigned)(base + (i < extra));
        KtStorage *lf = sn_new(c, cls, 1);
        nodes[i] = v6_refv(lf);
        for (unsigned j = 0; j < take; j++) {
            if (sc_num(cls)) sn_c(lf)[j] = sc_enc(cls, ks[at + j]); else sn_k(lf)[j] = ks[at + j];
            ks[at + j] = v6_unitv();
        }
        sn_m(lf)->count = (uint16_t)take;
        if (cls == SC_STR) sn_str_refresh(lf, take);
        mins[i] = sn_key(lf, cls, 0);
        at += take;
    }
    uint32_t h = 0;
    while (cnt > 1) {
        size_t pc = (cnt + w - 1) / w, pb = cnt / pc, pe = cnt % pc, src = 0;
        for (size_t i = 0; i < pc; i++) {
            unsigned take = (unsigned)(pb + (i < pe));
            KtStorage *p = sn_new(c, cls, 0);
            KtValue pmin = mins[src];
            for (unsigned j = 0; j < take; j++) {
                sn_v(p)[j] = nodes[src + j];
                nodes[src + j] = v6_unitv();
                if (!j) continue;
                KtValue s = mins[src + j];
                if (sc_num(cls)) sn_c(p)[j - 1] = sc_enc(cls, s);
                else { v6_vretain(c, s); sn_k(p)[j - 1] = s; }
            }
            sn_m(p)->count = (uint16_t)take;
            if (cls == SC_STR) sn_str_refresh(p, take - 1);
            nodes[i] = v6_refv(p); /* i <= src: never overwrites an unread child */
            mins[i] = pmin;
            src += take;
        }
        cnt = pc; h++;
    }
    KtStorage *root = v6_sto(nodes[0]);
    nodes[0] = v6_unitv();
    v6_release(c, &lv->h); v6_release(c, &mn->h);
    *height = h;
    return root;
}

/* ---- map ---- */
static inline SBody *sd_body(KtStorage *s) { return (SBody *)s->data; }
static inline const SBody *sd_cbody(const KtV6SortedDict *d) { return (const SBody *)((const KtStorage *)(const void *)d)->data; }
static KtStorage *sd_check(KtCtx *c, const KtV6SortedDict *d) {
    KtStorage *s = V6_MUT(d);
    if (!s || s->epoch != (V6_MAGIC | V6N_SDICT)) kt_trap(c, KT_ERR_INVALID, 0, "not a v6 SortedDict");
    return s;
}
static KtStorage *sd_header(KtCtx *c, const KtOrd *o) {
    KtStorage *s = v6_node(c, V6N_SDICT, SBODY_SCAN, sizeof(SBody), NULL);
    SBody *b = sd_body(s);
    b->ord = v6_ordv(o); kt_retain(c, v6_ord_hdr(o));
    b->cls = (uint8_t)v6_cls(o);
    b->zbits = 0; b->nbits = V6_F_QNAN;
    return s;
}
/* The stored representation of a canonical key read from a Float column. */
static inline KtValue sd_repr(const SBody *b, KtValue k) {
    if (b->cls == SC_FLOAT) {
        uint64_t u = v6_raw(k);
        if (!u) u = b->zbits; else if (u == V6_F_QNAN) u = b->nbits;
        memcpy(&k.u, &u, sizeof u);
    }
    return k;
}
/* A Float key just added: remember the representation of a zero or NaN. */
static inline void sd_note_float(SBody *b, KtValue k) {
    uint64_t u = v6_raw(k), cu = v6_fcanon(u);
    if (!cu) b->zbits = u; else if (cu == V6_F_QNAN) b->nbits = u;
}
KtV6SortedDict *kt_v6_sdict_new(KtCtx *c, const KtOrd *o) {
    if (!v6_ord_valid(o)) kt_trap(c, KT_ERR_INVALID, 0, "sorted dict Ord");
    return (KtV6SortedDict *)(void *)sd_header(c, o);
}
static KtStorage *sd_mut(KtCtx *c, KtStorage *s) {
    if (v6_unique(c, &s->h)) return s;
    KtStorage *q = v6_clone(c, s);
    v6_release(c, &s->h);
    return q;
}
static int sd_lookup(const SBody *b, KtValue k, KtValue *sk, KtValue *v) {
    if (b->root.tag != KT_REF) return 0;
    const KtOrd *o = v6_ord_of(b->ord);
    if (!v6_key_ok(o, k)) return 0;
    unsigned cls = b->cls;
    KtStorage *n = v6_sto(b->root);
    while (!sn_m(n)->leaf) n = v6_sto(sn_v(n)[sn_bound(o, n, cls, sn_m(n)->count - 1u, k, 1, NULL)]);
    int eq; unsigned pos = sn_bound(o, n, cls, sn_m(n)->count, k, 0, &eq);
    if (!eq) return 0;
    if (sk) *sk = sd_repr(b, sn_key(n, cls, pos));
    if (v) *v = sn_v(n)[pos];
    return 1;
}
KtV6SortedDict *kt_v6_sdict_put(KtCtx *c, KtV6SortedDict *d, KtValue k, KtValue v) {
    KtStorage *s = sd_check(c, d);
    const KtOrd *o = v6_ord_of(sd_body(s)->ord);
    v6_check_key(c, o, k);
    s = sd_mut(c, s);
    SBody *b = sd_body(s);
    unsigned cls = b->cls;
    if (b->root.tag != KT_REF) { b->root = v6_refv(sn_new(c, cls, 1)); b->height = 0; }
    SIns r = sn_insert(c, o, cls, &b->root, k, v);
    if (r.added && cls == SC_FLOAT) sd_note_float(b, k);
    if (r.right) {
        if (b->height + 2u >= KT_V6_SORTED_MAX_DEPTH) kt_trap(c, KT_ERR_OVERFLOW, 0, "sorted dict height");
        KtStorage *nr = sn_new(c, cls, 0);
        sn_v(nr)[0] = b->root;
        sn_v(nr)[1] = v6_refv(r.right);
        if (sc_num(cls)) sn_c(nr)[0] = sc_enc(cls, r.sep); else sn_k(nr)[0] = r.sep;
        sn_m(nr)->count = 2;
        if (cls == SC_STR) sn_str_refresh(nr, 1);
        b->root = v6_refv(nr);
        b->height++;
    }
    b->size += (uint64_t)r.added;
    return (KtV6SortedDict *)(void *)s;
}
KtV6SortedDict *kt_v6_sdict_remove(KtCtx *c, KtV6SortedDict *d, KtValue k) {
    KtStorage *s = sd_check(c, d);
    if (!sd_lookup(sd_body(s), k, NULL, NULL)) return d;
    s = sd_mut(c, s);
    SBody *b = sd_body(s);
    const KtOrd *o = v6_ord_of(b->ord);
    sn_remove(c, o, b->cls, &b->root, k);
    b->size--;
    for (;;) { /* collapse a root left with a single child */
        KtStorage *r = v6_sto(b->root);
        if (sn_m(r)->leaf || sn_m(r)->count != 1) break;
        KtValue child = sn_v(r)[0];
        sn_v(r)[0] = v6_unitv(); sn_m(r)->count = 0;
        v6_release(c, &r->h);
        b->root = child; b->height--;
    }
    if (!b->size) { KtValue r = b->root; b->root = v6_unitv(); b->height = 0; v6_vrelease(c, r); }
    return (KtV6SortedDict *)(void *)s;
}
int kt_v6_sdict_get(const KtV6SortedDict *d, KtValue k, KtValue *v) { return sd_lookup(sd_cbody(d), k, NULL, v); }
int kt_v6_sdict_get_entry(const KtV6SortedDict *d, KtValue k, KtValue *sk, KtValue *v) { return sd_lookup(sd_cbody(d), k, sk, v); }
size_t kt_v6_sdict_size(const KtV6SortedDict *d) { return (size_t)sd_cbody(d)->size; }
unsigned kt_v6_sdict_height(const KtV6SortedDict *d) { return sd_cbody(d)->height; }
static int sd_edge(const KtV6SortedDict *d, int last, KtValue *k, KtValue *v) {
    const SBody *b = sd_cbody(d);
    if (!b->size) return 0;
    KtStorage *n = v6_sto(b->root);
    while (!sn_m(n)->leaf) n = v6_sto(sn_v(n)[last ? sn_m(n)->count - 1u : 0]);
    unsigned i = last ? sn_m(n)->count - 1u : 0;
    if (k) *k = sd_repr(b, sn_key(n, b->cls, i));
    if (v) *v = sn_v(n)[i];
    return 1;
}
int kt_v6_sdict_min(const KtV6SortedDict *d, KtValue *k, KtValue *v) { return sd_edge(d, 0, k, v); }
int kt_v6_sdict_max(const KtV6SortedDict *d, KtValue *k, KtValue *v) { return sd_edge(d, 1, k, v); }
static void sd_iter_init(const KtV6SortedDict *d, KtV6SortedIter *it) {
    memset(it, 0, sizeof *it);
    it->ord = v6_ord_of(sd_cbody(d)->ord);
    it->map = d;
    it->hi = v6_unitv();
}
void kt_v6_sdict_iter(const KtV6SortedDict *d, KtV6SortedIter *it) {
    const SBody *b = sd_cbody(d);
    sd_iter_init(d, it);
    if (b->root.tag == KT_REF) { it->nodes[0] = v6_sto(b->root); it->pos[0] = 0; it->depth = 1; }
}
void kt_v6_sdict_range(const KtV6SortedDict *d, KtValue lo, KtValue hi, KtV6SortedIter *it) {
    const SBody *b = sd_cbody(d);
    sd_iter_init(d, it);
    it->bounded = 1; it->hi = hi;
    if (b->root.tag != KT_REF || !v6_key_ok(it->ord, lo) || !v6_key_ok(it->ord, hi)) return;
    KtStorage *n = v6_sto(b->root);
    while (it->depth < KT_V6_SORTED_MAX_DEPTH) {
        SMeta *m = sn_m(n);
        if (m->leaf) {
            it->nodes[it->depth] = n;
            it->pos[it->depth++] = (uint16_t)sn_bound(it->ord, n, b->cls, m->count, lo, 0, NULL);
            return;
        }
        unsigned ci = sn_bound(it->ord, n, b->cls, m->count - 1u, lo, 1, NULL);
        it->nodes[it->depth] = n;
        it->pos[it->depth++] = (uint16_t)(ci + 1);
        n = v6_sto(sn_v(n)[ci]);
    }
}
int kt_v6_sdict_next(KtV6SortedIter *it, KtValue *k, KtValue *v) {
    while (it->depth) {
        unsigned j = it->depth - 1;
        KtStorage *n = V6_MUT(it->nodes[j]);
        SMeta *m = sn_m(n);
        if (it->pos[j] >= m->count) { it->depth--; continue; }
        if (!m->leaf) {
            if (it->depth == KT_V6_SORTED_MAX_DEPTH) { it->depth = 0; return 0; }
            it->nodes[it->depth] = v6_sto(sn_v(n)[it->pos[j]++]);
            it->pos[it->depth++] = 0;
            continue;
        }
        unsigned i = it->pos[j]++;
        KtValue key = sn_key(n, m->cls, i);
        if (it->bounded && v6_key_cmp(it->ord, key, it->hi) >= 0) { it->depth = 0; return 0; }
        if (k) *k = m->cls == SC_FLOAT ? sd_repr(sd_cbody((const KtV6SortedDict *)it->map), key) : key;
        if (v) *v = sn_v(n)[i];
        return 1;
    }
    return 0;
}
static const SBody *sd_pair(KtCtx *c, const KtV6SortedDict *x, const KtV6SortedDict *y, const SBody **b) {
    const SBody *a = sd_body(sd_check(c, x));
    *b = sd_body(sd_check(c, y));
    if (!v6_ord_compatible(v6_ord_of(a->ord), v6_ord_of((*b)->ord)))
        kt_trap(c, KT_ERR_INVALID, 0, "incompatible sorted Ord");
    return a;
}
int kt_v6_sdict_eq(KtCtx *c, const KtV6SortedDict *x, const KtV6SortedDict *y, KtCompare veq, const void *data) {
    const SBody *b, *a = sd_pair(c, x, y, &b);
    if (a->size != b->size) return 0;
    const KtOrd *o = v6_ord_of(a->ord);
    KtV6SortedIter ia, ib; KtValue ka, va, kb, vb;
    kt_v6_sdict_iter(x, &ia); kt_v6_sdict_iter(y, &ib);
    while (kt_v6_sdict_next(&ia, &ka, &va)) {
        if (!kt_v6_sdict_next(&ib, &kb, &vb) || v6_key_cmp(o, ka, kb) || v6_value_cmp(c, veq, data, va, vb)) return 0;
    }
    return 1;
}
int kt_v6_sdict_cmp(KtCtx *c, const KtV6SortedDict *x, const KtV6SortedDict *y, KtCompare vcmp, const void *data) {
    const SBody *b, *a = sd_pair(c, x, y, &b);
    (void)b;
    const KtOrd *o = v6_ord_of(a->ord);
    KtV6SortedIter ia, ib; KtValue ka, va, kb, vb;
    kt_v6_sdict_iter(x, &ia); kt_v6_sdict_iter(y, &ib);
    for (;;) {
        int ha = kt_v6_sdict_next(&ia, &ka, &va), hb = kt_v6_sdict_next(&ib, &kb, &vb);
        if (!ha || !hb) return ha - hb;
        int r = v6_key_cmp(o, ka, kb);
        if (r) return r;
        r = v6_value_cmp(c, vcmp, data, va, vb);
        if (r) return r;
    }
}

/* ---- Set ---- */
KtV6Set *kt_v6_set_new(KtCtx *c, const KtOrd *o) { return kt_v6_sdict_new(c, o); }
KtV6Set *kt_v6_set_insert(KtCtx *c, KtV6Set *s, KtValue e) {
    if (sd_lookup(sd_body(sd_check(c, s)), e, NULL, NULL)) { v6_vrelease(c, e); return s; }
    return kt_v6_sdict_put(c, s, e, kt_unit());
}
KtV6Set *kt_v6_set_remove(KtCtx *c, KtV6Set *s, KtValue e) { return kt_v6_sdict_remove(c, s, e); }
int kt_v6_set_contains(const KtV6Set *s, KtValue e) { return sd_lookup(sd_cbody(s), e, NULL, NULL); }
size_t kt_v6_set_size(const KtV6Set *s) { return kt_v6_sdict_size(s); }
/* m point updates into a tree of n beat an O(n + m) rebuild when m is much
 * smaller: they also share every untouched node with the old tree. */
static int v6_small(uint64_t m, uint64_t n) { return m * 16 < n; }
static KtV6Set *sd_from_keys(KtCtx *c, const KtOrd *o, KtStorage *scratch, size_t n) {
    KtStorage *s = sd_header(c, o);
    SBody *b = sd_body(s);
    if (b->cls == SC_FLOAT) for (size_t i = 0; i < n; i++) sd_note_float(b, ((const KtValue *)scratch->data)[i]);
    if (n) { uint32_t h; KtStorage *root = sn_build(c, b->cls, (KtValue *)scratch->data, n, &h); b->root = v6_refv(root); b->height = h; }
    b->size = n;
    v6_release(c, &scratch->h);
    return (KtV6Set *)(void *)s;
}
KtV6Set *kt_v6_set_union(KtCtx *c, KtV6Set *a, const KtV6Set *bset) {
    const SBody *bb, *ba = sd_pair(c, a, bset, &bb);
    const KtOrd *o = v6_ord_of(ba->ord);
    if ((const void *)a == (const void *)bset || !bb->size) return a;
    if (!ba->size) { /* share b */
        KtStorage *bs = V6_MUT(bset);
        v6_retain(c, &bs->h);
        v6_release(c, kt_v6_sdict_header(a));
        return (KtV6Set *)(void *)bs;
    }
    KtV6SortedIter ia, ib; KtValue ka, kb;
    if (v6_small(bb->size, ba->size)) {
        kt_v6_sdict_iter(bset, &ib);
        while (kt_v6_sdict_next(&ib, &kb, NULL))
            if (!kt_v6_set_contains(a, kb)) { v6_vretain(c, kb); a = kt_v6_sdict_put(c, a, kb, kt_unit()); }
        return a;
    }
    KtStorage *sk = v6_scratch_vals(c, (size_t)(ba->size + bb->size));
    KtValue *ks = (KtValue *)sk->data; size_t n = 0;
    kt_v6_sdict_iter(a, &ia); kt_v6_sdict_iter(bset, &ib);
    int ha = kt_v6_sdict_next(&ia, &ka, NULL), hb = kt_v6_sdict_next(&ib, &kb, NULL);
    while (ha || hb) {
        int r = !ha ? 1 : !hb ? -1 : v6_key_cmp(o, ka, kb);
        KtValue t = r <= 0 ? ka : kb;
        v6_vretain(c, t); ks[n++] = t;
        if (r <= 0) ha = kt_v6_sdict_next(&ia, &ka, NULL);
        if (r >= 0) hb = kt_v6_sdict_next(&ib, &kb, NULL);
    }
    KtV6Set *out = sd_from_keys(c, o, sk, n);
    v6_release(c, kt_v6_sdict_header(a));
    return out;
}
KtV6Set *kt_v6_set_intersection(KtCtx *c, KtV6Set *a, const KtV6Set *bset) {
    const SBody *bb, *ba = sd_pair(c, a, bset, &bb);
    const KtOrd *o = v6_ord_of(ba->ord);
    if ((const void *)a == (const void *)bset || !ba->size) return a;
    size_t cap = (size_t)(ba->size < bb->size ? ba->size : bb->size);
    KtStorage *sk = v6_scratch_vals(c, cap ? cap : 1);
    KtValue *ks = (KtValue *)sk->data; size_t n = 0;
    KtV6SortedIter ia, ib; KtValue ka, kb, stored;
    if (v6_small(bb->size, ba->size)) {
        kt_v6_sdict_iter(bset, &ib);
        while (kt_v6_sdict_next(&ib, &kb, NULL))
            if (kt_v6_sdict_get_entry(a, kb, &stored, NULL)) { v6_vretain(c, stored); ks[n++] = stored; }
    } else if (v6_small(ba->size, bb->size)) {
        kt_v6_sdict_iter(a, &ia);
        while (kt_v6_sdict_next(&ia, &ka, NULL))
            if (kt_v6_set_contains(bset, ka)) { v6_vretain(c, ka); ks[n++] = ka; }
    } else {
        kt_v6_sdict_iter(a, &ia); kt_v6_sdict_iter(bset, &ib);
        int ha = kt_v6_sdict_next(&ia, &ka, NULL), hb = kt_v6_sdict_next(&ib, &kb, NULL);
        while (ha && hb) {
            int r = v6_key_cmp(o, ka, kb);
            if (!r) { v6_vretain(c, ka); ks[n++] = ka; }
            if (r <= 0) ha = kt_v6_sdict_next(&ia, &ka, NULL);
            if (r >= 0) hb = kt_v6_sdict_next(&ib, &kb, NULL);
        }
    }
    KtV6Set *out = sd_from_keys(c, o, sk, n);
    v6_release(c, kt_v6_sdict_header(a));
    return out;
}
KtV6Set *kt_v6_set_difference(KtCtx *c, KtV6Set *a, const KtV6Set *bset) {
    const SBody *bb, *ba = sd_pair(c, a, bset, &bb);
    const KtOrd *o = v6_ord_of(ba->ord);
    if (!ba->size || !bb->size) return a;
    if ((const void *)a == (const void *)bset) {
        KtV6Set *out = (KtV6Set *)(void *)sd_header(c, o);
        v6_release(c, kt_v6_sdict_header(a));
        return out;
    }
    KtV6SortedIter ia, ib; KtValue ka, kb;
    if (v6_small(bb->size, ba->size)) {
        kt_v6_sdict_iter(bset, &ib);
        while (kt_v6_sdict_next(&ib, &kb, NULL)) a = kt_v6_sdict_remove(c, a, kb);
        return a;
    }
    KtStorage *sk = v6_scratch_vals(c, (size_t)ba->size);
    KtValue *ks = (KtValue *)sk->data; size_t n = 0;
    kt_v6_sdict_iter(a, &ia); kt_v6_sdict_iter(bset, &ib);
    int ha = kt_v6_sdict_next(&ia, &ka, NULL), hb = kt_v6_sdict_next(&ib, &kb, NULL);
    while (ha) {
        int r = hb ? v6_key_cmp(o, ka, kb) : -1;
        if (r < 0) { v6_vretain(c, ka); ks[n++] = ka; }
        if (r <= 0) ha = kt_v6_sdict_next(&ia, &ka, NULL);
        if (r >= 0) hb = kt_v6_sdict_next(&ib, &kb, NULL);
    }
    KtV6Set *out = sd_from_keys(c, o, sk, n);
    v6_release(c, kt_v6_sdict_header(a));
    return out;
}
int kt_v6_set_eq(KtCtx *c, const KtV6Set *a, const KtV6Set *b) { return kt_v6_sdict_eq(c, a, b, NULL, NULL); }
int kt_v6_set_is_subset(KtCtx *c, const KtV6Set *a, const KtV6Set *bset) {
    const SBody *bb, *ba = sd_pair(c, a, bset, &bb);
    const KtOrd *o = v6_ord_of(ba->ord);
    if (ba->size > bb->size) return 0;
    KtV6SortedIter ia, ib; KtValue ka, kb;
    kt_v6_sdict_iter(a, &ia);
    if (v6_small(ba->size, bb->size)) {
        while (kt_v6_sdict_next(&ia, &ka, NULL)) if (!kt_v6_set_contains(bset, ka)) return 0;
        return 1;
    }
    kt_v6_sdict_iter(bset, &ib);
    int hb = kt_v6_sdict_next(&ib, &kb, NULL);
    while (kt_v6_sdict_next(&ia, &ka, NULL)) {
        int r = -1;
        while (hb && (r = v6_key_cmp(o, kb, ka)) < 0) hb = kt_v6_sdict_next(&ib, &kb, NULL);
        if (!hb || r) return 0;
    }
    return 1;
}

/* ==========================================================================
 * 4. Array::sort. KtValues: Timsort (after CPython's listsort: natural
 *    runs, binary-insertion minruns, galloping merge_lo/merge_hi, the
 *    corrected merge_collapse invariant); LT(st, a, b) is the strict order.
 *    Int and Float words: the same Timsort when the input is nearly
 *    sorted, else a stable MSB radix sort on Law Zero keys.
 * ========================================================================== */
#define V6_MIN_GALLOP 7
#define V6_MAX_RUNS 128
static size_t v6_minrun(size_t n) {
    size_t r = 0;
    while (n >= 64) { r |= n & 1; n >>= 1; }
    return n + r;
}
#define V6_DEFINE_TIMSORT(P, T, LT) \
typedef struct { T *base; size_t len; } P##_run; \
typedef struct { KtCtx *c; const KtOrd *ord; T *tmp; size_t tmpcap, total, min_gallop, n; \
                 KtStorage *tmpstore; P##_run runs[V6_MAX_RUNS]; } P##_st; \
static T *P##_getmem(P##_st *st, size_t need) { \
    if (need <= st->tmpcap) return st->tmp; \
    if (st->tmpstore) v6_release(st->c, &st->tmpstore->h); \
    if (need < st->total / 2 + 1) need = st->total / 2 + 1; \
    st->tmpstore = v6_scratch_words(st->c, (need * sizeof(T) + 7) / 8); \
    st->tmp = (T *)st->tmpstore->data; st->tmpcap = need; \
    return st->tmp; \
} \
static void P##_binsort(P##_st *st, T *lo, T *hi, T *start) { \
    (void)st; \
    for (; start < hi; ++start) { \
        T pivot = *start; T *l = lo, *r = start; \
        while (l < r) { T *m = l + ((r - l) >> 1); if (LT(st, pivot, *m)) r = m; else l = m + 1; } \
        memmove(l + 1, l, (size_t)(start - l) * sizeof(T)); \
        *l = pivot; \
    } \
} \
static size_t P##_count_run(P##_st *st, T *lo, T *hi) { \
    T *p = lo + 1; \
    (void)st; \
    if (p == hi) return 1; \
    if (LT(st, *p, *lo)) { \
        for (++p; p < hi && LT(st, *p, *(p - 1)); ++p) {} \
        { T *a = lo, *b = p - 1; while (a < b) { T t = *a; *a = *b; *b = t; ++a; --b; } } \
    } else { \
        for (++p; p < hi && !LT(st, *p, *(p - 1)); ++p) {} \
    } \
    return (size_t)(p - lo); \
} \
static ptrdiff_t P##_gallop_left(P##_st *st, T key, T *a, ptrdiff_t n, ptrdiff_t hint) { \
    ptrdiff_t ofs = 1, lastofs = 0, k; \
    (void)st; \
    if (LT(st, a[hint], key)) { \
        ptrdiff_t maxofs = n - hint; \
        while (ofs < maxofs) { \
            if (!LT(st, a[hint + ofs], key)) break; \
            lastofs = ofs; ofs = ofs < maxofs / 2 ? (ofs << 1) + 1 : maxofs; \
        } \
        if (ofs > maxofs) ofs = maxofs; \
        lastofs += hint; ofs += hint; \
    } else { \
        ptrdiff_t maxofs = hint + 1; \
        while (ofs < maxofs) { \
            if (LT(st, a[hint - ofs], key)) break; \
            lastofs = ofs; ofs = ofs < maxofs / 2 ? (ofs << 1) + 1 : maxofs; \
        } \
        if (ofs > maxofs) ofs = maxofs; \
        k = lastofs; lastofs = hint - ofs; ofs = hint - k; \
    } \
    ++lastofs; \
    while (lastofs < ofs) { \
        ptrdiff_t m = lastofs + ((ofs - lastofs) >> 1); \
        if (LT(st, a[m], key)) lastofs = m + 1; else ofs = m; \
    } \
    return ofs; \
} \
static ptrdiff_t P##_gallop_right(P##_st *st, T key, T *a, ptrdiff_t n, ptrdiff_t hint) { \
    ptrdiff_t ofs = 1, lastofs = 0, k; \
    (void)st; \
    if (LT(st, key, a[hint])) { \
        ptrdiff_t maxofs = hint + 1; \
        while (ofs < maxofs) { \
            if (!LT(st, key, a[hint - ofs])) break; \
            lastofs = ofs; ofs = ofs < maxofs / 2 ? (ofs << 1) + 1 : maxofs; \
        } \
        if (ofs > maxofs) ofs = maxofs; \
        k = lastofs; lastofs = hint - ofs; ofs = hint - k; \
    } else { \
        ptrdiff_t maxofs = n - hint; \
        while (ofs < maxofs) { \
            if (LT(st, key, a[hint + ofs])) break; \
            lastofs = ofs; ofs = ofs < maxofs / 2 ? (ofs << 1) + 1 : maxofs; \
        } \
        if (ofs > maxofs) ofs = maxofs; \
        lastofs += hint; ofs += hint; \
    } \
    ++lastofs; \
    while (lastofs < ofs) { \
        ptrdiff_t m = lastofs + ((ofs - lastofs) >> 1); \
        if (LT(st, key, a[m])) ofs = m; else lastofs = m + 1; \
    } \
    return ofs; \
} \
static void P##_merge_lo(P##_st *st, T *pa, size_t na, T *pb, size_t nb) { \
    T *dest = pa; size_t min_gallop; \
    pa = (T *)memcpy(P##_getmem(st, na), pa, na * sizeof(T)); \
    *dest++ = *pb++; --nb; \
    if (nb == 0) goto succeed; \
    if (na == 1) goto copyb; \
    min_gallop = st->min_gallop; \
    for (;;) { \
        size_t acount = 0, bcount = 0; \
        for (;;) { \
            if (LT(st, *pb, *pa)) { \
                *dest++ = *pb++; ++bcount; acount = 0; --nb; \
                if (nb == 0) goto succeed; \
                if (bcount >= min_gallop) break; \
            } else { \
                *dest++ = *pa++; ++acount; bcount = 0; --na; \
                if (na == 1) goto copyb; \
                if (acount >= min_gallop) break; \
            } \
        } \
        ++min_gallop; \
        do { \
            ptrdiff_t k; \
            min_gallop -= min_gallop > 1; \
            st->min_gallop = min_gallop; \
            k = P##_gallop_right(st, *pb, pa, (ptrdiff_t)na, 0); \
            acount = (size_t)k; \
            if (k) { \
                memcpy(dest, pa, (size_t)k * sizeof(T)); dest += k; pa += k; na -= (size_t)k; \
                if (na == 1) goto copyb; \
                if (na == 0) goto succeed; \
            } \
            *dest++ = *pb++; --nb; \
            if (nb == 0) goto succeed; \
            k = P##_gallop_left(st, *pa, pb, (ptrdiff_t)nb, 0); \
            bcount = (size_t)k; \
            if (k) { \
                memmove(dest, pb, (size_t)k * sizeof(T)); dest += k; pb += k; nb -= (size_t)k; \
                if (nb == 0) goto succeed; \
            } \
            *dest++ = *pa++; --na; \
            if (na == 1) goto copyb; \
        } while (acount >= V6_MIN_GALLOP || bcount >= V6_MIN_GALLOP); \
        ++min_gallop; \
        st->min_gallop = min_gallop; \
    } \
succeed: \
    if (na) memcpy(dest, pa, na * sizeof(T)); \
    return; \
copyb: \
    memmove(dest, pb, nb * sizeof(T)); \
    dest[nb] = *pa; \
} \
static void P##_merge_hi(P##_st *st, T *pa, size_t na_, T *pb, size_t nb_) { \
    ptrdiff_t na = (ptrdiff_t)na_, nb = (ptrdiff_t)nb_, ia, ib, id; \
    T *A = pa, *D = pa, *B = (T *)memcpy(P##_getmem(st, nb_), pb, nb_ * sizeof(T)); \
    size_t min_gallop; \
    ia = na - 1; ib = nb - 1; id = na + nb - 1; \
    D[id--] = A[ia--]; --na; \
    if (na == 0) goto succeed; \
    if (nb == 1) goto copya; \
    min_gallop = st->min_gallop; \
    for (;;) { \
        size_t acount = 0, bcount = 0; \
        for (;;) { \
            if (LT(st, B[ib], A[ia])) { \
                D[id--] = A[ia--]; ++acount; bcount = 0; --na; \
                if (na == 0) goto succeed; \
                if (acount >= min_gallop) break; \
            } else { \
                D[id--] = B[ib--]; ++bcount; acount = 0; --nb; \
                if (nb == 1) goto copya; \
                if (bcount >= min_gallop) break; \
            } \
        } \
        ++min_gallop; \
        do { \
            ptrdiff_t k; \
            min_gallop -= min_gallop > 1; \
            st->min_gallop = min_gallop; \
            k = na - P##_gallop_right(st, B[ib], A, na, na - 1); \
            acount = (size_t)k; \
            if (k) { \
                id -= k; ia -= k; memmove(D + id + 1, A + ia + 1, (size_t)k * sizeof(T)); na -= k; \
                if (na == 0) goto succeed; \
            } \
            D[id--] = B[ib--]; --nb; \
            if (nb == 1) goto copya; \
            k = nb - P##_gallop_left(st, A[ia], B, nb, nb - 1); \
            bcount = (size_t)k; \
            if (k) { \
                id -= k; ib -= k; memcpy(D + id + 1, B + ib + 1, (size_t)k * sizeof(T)); nb -= k; \
                if (nb == 1) goto copya; \
                if (nb == 0) goto succeed; \
            } \
            D[id--] = A[ia--]; --na; \
            if (na == 0) goto succeed; \
        } while (acount >= V6_MIN_GALLOP || bcount >= V6_MIN_GALLOP); \
        ++min_gallop; \
        st->min_gallop = min_gallop; \
    } \
succeed: \
    if (nb) memcpy(D + id - (nb - 1), B, (size_t)nb * sizeof(T)); \
    return; \
copya: \
    id -= na; ia -= na; \
    memmove(D + id + 1, A + ia + 1, (size_t)na * sizeof(T)); \
    D[id] = B[ib]; \
} \
static void P##_merge_at(P##_st *st, size_t i) { \
    T *pa = st->runs[i].base, *pb = st->runs[i + 1].base; \
    size_t na = st->runs[i].len, nb = st->runs[i + 1].len; \
    ptrdiff_t k; \
    st->runs[i].len = na + nb; \
    if (i + 3 == st->n) st->runs[i + 1] = st->runs[i + 2]; \
    --st->n; \
    k = P##_gallop_right(st, *pb, pa, (ptrdiff_t)na, 0); \
    pa += k; na -= (size_t)k; \
    if (na == 0) return; \
    nb = (size_t)P##_gallop_left(st, pa[na - 1], pb, (ptrdiff_t)nb, (ptrdiff_t)nb - 1); \
    if (nb == 0) return; \
    if (na <= nb) P##_merge_lo(st, pa, na, pb, nb); else P##_merge_hi(st, pa, na, pb, nb); \
} \
static void P##_collapse(P##_st *st) { \
    P##_run *p = st->runs; \
    while (st->n > 1) { \
        size_t n = st->n - 2; \
        if ((n > 0 && p[n - 1].len <= p[n].len + p[n + 1].len) || \
            (n > 1 && p[n - 2].len <= p[n - 1].len + p[n].len)) { \
            if (p[n - 1].len < p[n + 1].len) --n; \
            P##_merge_at(st, n); \
        } else if (p[n].len <= p[n + 1].len) P##_merge_at(st, n); \
        else break; \
    } \
} \
static void P##_sort(KtCtx *c, const KtOrd *ord, T *a, size_t n) { \
    P##_st st; \
    st.c = c; st.ord = ord; st.tmp = NULL; st.tmpcap = 0; st.total = n; \
    st.min_gallop = V6_MIN_GALLOP; st.n = 0; st.tmpstore = NULL; \
    if (n < 2) return; \
    size_t minrun = v6_minrun(n), rem = n; \
    T *lo = a, *hi = a + n; \
    do { \
        size_t r = P##_count_run(&st, lo, hi); \
        if (r < minrun) { \
            size_t force = rem < minrun ? rem : minrun; \
            P##_binsort(&st, lo, lo + force, lo + r); \
            r = force; \
        } \
        if (st.n == V6_MAX_RUNS) kt_trap(c, KT_ERR_INVALID, 0, "sort run stack"); \
        st.runs[st.n].base = lo; st.runs[st.n].len = r; ++st.n; \
        P##_collapse(&st); \
        lo += r; rem -= r; \
    } while (rem); \
    while (st.n > 1) { \
        size_t i = st.n - 2; \
        if (i > 0 && st.runs[i - 1].len < st.runs[i + 1].len) --i; \
        P##_merge_at(&st, i); \
    } \
    if (st.tmpstore) v6_release(c, &st.tmpstore->h); \
}

static inline int v6_sort_vcmp(KtCtx *c, const KtOrd *o, KtValue a, KtValue b) {
    return o ? v6_key_cmp(o, a, b) : v6_default_cmp(c, a, b);
}
#define V6_LT_I64(st, a, b) ((a) < (b))
#define V6_LT_F64(st, a, b) (v6_ford(a) < v6_ford(b))
#define V6_LT_VAL(st, a, b) (v6_sort_vcmp((st)->c, (st)->ord, (a), (b)) < 0)
V6_DEFINE_TIMSORT(v6ts_i64, int64_t, V6_LT_I64)
V6_DEFINE_TIMSORT(v6ts_f64, uint64_t, V6_LT_F64) /* f64 bits: moves never touch an FPU */
V6_DEFINE_TIMSORT(v6ts_val, KtValue, V6_LT_VAL)

/* Int (f = 0) and Float (f = 1) words by an unsigned key in their Law Zero
 * order. Every pass is stable, so equal keys (-0.0/0.0, every NaN) keep
 * their input order. The helpers are inlined with a constant f. */
static inline uint64_t v6_nkey(uint64_t w, int f) { return f ? v6_ford(w) : w ^ V6_F_SIGN; }
#define V6_ISORT_MAX 32
#define V6_LONG_RUNS 16 /* Timsort on long runs or few out-of-order keys */
static inline void v6_nisort(uint64_t *a, size_t n, int f) {
    for (size_t i = 1; i < n; i++) {
        uint64_t v = a[i], k = v6_nkey(v, f);
        size_t j = i;
        for (; j && v6_nkey(a[j - 1], f) > k; j--) a[j] = a[j - 1];
        a[j] = v;
    }
}
/* MSB radix over the bytes that differ: the n words are in t when in_t,
 * else in a; they end sorted in a, with t[0, n) as scratch. */
static void v6_radix_i(uint64_t *a, uint64_t *t, size_t n, uint64_t diff, int in_t);
static void v6_radix_f(uint64_t *a, uint64_t *t, size_t n, uint64_t diff, int in_t);
static inline void v6_radix(uint64_t *a, uint64_t *t, size_t n, uint64_t diff, int in_t, int f) {
    uint64_t *src = in_t ? t : a, *dst = in_t ? a : t;
    size_t cnt[256], i, s;
    unsigned b;
    int sh;
    for (sh = 56; n > V6_ISORT_MAX && sh >= 0; sh -= 8) {
        if (!(diff >> sh & 255)) continue; /* constant across the entire array */
        memset(cnt, 0, sizeof cnt);
        for (i = 0; i < n; i++) cnt[v6_nkey(src[i], f) >> sh & 255]++;
        if (cnt[v6_nkey(src[0], f) >> sh & 255] != n) break;
    }
    if (n <= V6_ISORT_MAX || sh < 0) { /* small, or every key equal */
        if (in_t) memcpy(a, t, n * sizeof *a);
        if (sh >= 0) v6_nisort(a, n, f);
        return;
    }
    diff &= (UINT64_C(1) << sh) - 1; /* only lower bytes can vary within a bucket */
    for (b = 0, s = 0; b < 256; b++) { size_t k = cnt[b]; cnt[b] = s; s += k; }
    for (i = 0; i < n; i++) { uint64_t v = src[i]; dst[cnt[v6_nkey(v, f) >> sh & 255]++] = v; }
    for (b = 0, s = 0; b < 256; s = cnt[b++]) /* cnt[b] is now where bucket b ends */
        if (cnt[b] > s) (f ? v6_radix_f : v6_radix_i)(a + s, t + s, cnt[b] - s, diff, !in_t);
}
static void v6_radix_i(uint64_t *a, uint64_t *t, size_t n, uint64_t diff, int in_t) { v6_radix(a, t, n, diff, in_t, 0); }
static void v6_radix_f(uint64_t *a, uint64_t *t, size_t n, uint64_t diff, int in_t) { v6_radix(a, t, n, diff, in_t, 1); }
/* Sorts the n >= 2 words of arr (consumed; copied first when shared). One
 * O(n) scan counts Timsort's natural runs and finds the key bits that vary:
 * sorted input is returned as it is, strictly descending input reversed (no
 * equal keys, so that is stable), long runs Timsorted. Otherwise each half
 * is radix sorted with one scratch buffer of ceil(n/2) words and the halves
 * merged (ties take the left half). */
static inline KtStorage *v6_nsort(KtCtx *c, KtStorage *arr, size_t n, int shared, int f) {
    const uint64_t *w = (const uint64_t *)arr->data;
    uint64_t k = v6_nkey(w[0], f), y, diff = 0;
    size_t runs = 1, far = 0, i;
    /* Scan the initial nondecreasing run without tracking changes of direction. */
    for (i = 1; i < n; i++, k = y) {
        y = v6_nkey(w[i], f);
        if (y < k) break;
        diff |= y ^ k;
    }
    if (i == n) return arr;
    int desc = 0, fresh = i == 1;
    for (; i < n; i++, k = y) {
        y = v6_nkey(w[i], f);
        /* Local swaps make short runs even on nearly sorted data. Check
         * progress one cache line back. Ties need not imply progress. */
        if (i >= 8) far += y <= v6_nkey(w[i - 8], f);
        int lt = y < k, brk = !fresh && lt != desc;
        diff |= y ^ k;
        runs += (size_t)brk;
        desc = fresh ? lt : desc;
        fresh = brk;
    }
    if (shared) {
        KtStorage *q = f ? kt_array_new_f64(c, (const double *)arr->data, n) : kt_array_new_i64(c, (const int64_t *)arr->data, n);
        v6_release(c, &arr->h);
        arr = q;
    }
    uint64_t *a = (uint64_t *)arr->data;
    if (runs == 1) {
        for (i = 0; i < n / 2; i++) { y = a[i]; a[i] = a[n - 1 - i]; a[n - 1 - i] = y; }
    } else if (n <= V6_ISORT_MAX || runs <= n / V6_LONG_RUNS || far <= n / V6_LONG_RUNS) {
        if (f) v6ts_f64_sort(c, NULL, a, n); else v6ts_i64_sort(c, NULL, (int64_t *)a, n);
    } else {
        size_t h = n / 2, j = h, o = 0;
        KtStorage *ts = v6_scratch_words(c, n - h);
        uint64_t *t = (uint64_t *)ts->data;
        v6_radix(a, t, h, diff, 0, f);
        v6_radix(a + h, t, n - h, diff, 0, f);
        if (v6_nkey(a[h], f) < v6_nkey(a[h - 1], f)) {
            memcpy(t, a, h * sizeof *a);
            for (i = 0; i < h; o++) {
                int r = j < n && v6_nkey(a[j], f) < v6_nkey(t[i], f);
                a[o] = r ? a[j] : t[i];
                j += (size_t)r; i += (size_t)!r;
            }
        }
        v6_release(c, &ts->h);
    }
    return arr;
}
KtStorage *kt_v6_array_sort(KtCtx *c, KtStorage *arr, const KtOrd *ord) {
    if (!arr) kt_trap(c, KT_ERR_INVALID, 0, "sort: null array");
    uint16_t dt = arr->dtype;
    size_t esz = dt == KT_DTYPE_VAL ? sizeof(KtValue) : 8;
    if ((dt != KT_DTYPE_I64 && dt != KT_DTYPE_F64 && dt != KT_DTYPE_VAL) || arr->bytes % esz ||
        (ord && !v6_ord_valid(ord)))
        kt_trap(c, KT_ERR_INVALID, 0, "sort: array dtype");
    size_t n = (size_t)(arr->bytes / esz);
    if (dt == KT_DTYPE_VAL && ord) {
        const KtValue *a = (const KtValue *)arr->data;
        for (size_t i = 0; i < n; i++) v6_check_key(c, ord, a[i]);
    }
    if (n < 2) return arr;
    int shared = c->storage_reuse_off || !kt_storage_donatable(arr);
    if (dt != KT_DTYPE_VAL) return dt == KT_DTYPE_F64 ? v6_nsort(c, arr, n, shared, 1) : v6_nsort(c, arr, n, shared, 0);
    if (shared) {
        const KtValue *a = (const KtValue *)arr->data;
        size_t i = 1;
        while (i < n && v6_sort_vcmp(c, ord, a[i], a[i - 1]) >= 0) i++;
        if (i == n) return arr; /* shared and sorted: no copy */
        KtStorage *q = kt_array_new_val(c, a, n);
        v6_release(c, &arr->h);
        arr = q;
    }
    v6ts_val_sort(c, ord, (KtValue *)arr->data, n);
    return arr;
}

/* ==========================================================================
 * 5. List::sort: FBIP natural merge sort on cons cells
 * ========================================================================== */
const KtV6ListLayout kt_v6_cons_layout = {
    (uint32_t)offsetof(KtCons, tail), (uint32_t)offsetof(KtCons, head), 0u, (uint16_t)KT_V6_HEAD_I64
};
#define V6_LIST_MAX_RUNS 128
typedef struct { KtHeader *head, *last; size_t len; } LRun;
typedef struct { KtCtx *c; const KtV6ListLayout *lay; const KtOrd *ord; LRun runs[V6_LIST_MAX_RUNS]; size_t n; } LSort;

static inline KtHeader **l_tailp(const LSort *x, KtHeader *cell) {
    return (KtHeader **)(void *)((unsigned char *)cell + x->lay->tail_off);
}
static inline int l_cons(const LSort *x, const KtHeader *cell) { return cell && cell->tag == x->lay->cons_tag; }
/* head(a) < head(b) */
static int l_lt(const LSort *x, const KtHeader *a, const KtHeader *b) {
    const unsigned char *pa = (const unsigned char *)a + x->lay->head_off, *pb = (const unsigned char *)b + x->lay->head_off;
    const KtOrd *o = x->ord;
    switch (x->lay->head_kind) {
    case KT_V6_HEAD_I64: {
        int64_t u, w; memcpy(&u, pa, sizeof u); memcpy(&w, pb, sizeof w);
        if (o && o->kind == KT_KEY_GENERIC) return v6_key_cmp(o, kt_int(u), kt_int(w)) < 0;
        return u < w;
    }
    case KT_V6_HEAD_F64: {
        uint64_t u, w; memcpy(&u, pa, sizeof u); memcpy(&w, pb, sizeof w);
        if (o && o->kind == KT_KEY_GENERIC) return v6_key_cmp(o, v6_numkey(SC_FLOAT, u), v6_numkey(SC_FLOAT, w)) < 0;
        return v6_ford(u) < v6_ford(w);
    }
    case KT_V6_HEAD_VAL: {
        KtValue u, w; memcpy(&u, pa, sizeof u); memcpy(&w, pb, sizeof w);
        return v6_sort_vcmp(x->c, o, u, w) < 0;
    }
    case KT_V6_HEAD_CELL:
        return v6_key_cmp(o, kt_ref((KtHeader *)(uintptr_t)(const void *)a),
                          kt_ref((KtHeader *)(uintptr_t)(const void *)b)) < 0;
    default: {
        KtHeader *u, *w; memcpy(&u, pa, sizeof u); memcpy(&w, pb, sizeof w);
        return v6_key_cmp(o, kt_ref(u), kt_ref(w)) < 0;
    }
    }
}
/* Heads must be comparable under the ord (checked once per cell, so a
 * comparator never sees a key of the wrong kind). */
static void l_check_head(const LSort *x, const KtHeader *cell) {
    const unsigned char *p = (const unsigned char *)cell + x->lay->head_off;
    const KtOrd *o = x->ord;
    switch (x->lay->head_kind) {
    case KT_V6_HEAD_I64:
        if (o && o->kind != KT_KEY_INT && o->kind != KT_KEY_GENERIC) break;
        return;
    case KT_V6_HEAD_F64:
        if (o && o->kind != KT_KEY_FLOAT && o->kind != KT_KEY_GENERIC) break;
        return;
    case KT_V6_HEAD_VAL: {
        KtValue v; memcpy(&v, p, sizeof v);
        if (o) v6_check_key(x->c, o, v);
        return;
    }
    case KT_V6_HEAD_CELL:
        if (o && o->kind == KT_KEY_GENERIC) return;
        break;
    default: {
        KtHeader *h; memcpy(&h, p, sizeof h);
        if (h && (o->kind == KT_KEY_STRING || o->kind == KT_KEY_BYTES || o->kind == KT_KEY_GENERIC)) return;
        break;
    }
    }
    kt_trap(x->c, KT_ERR_INVALID, 0, "list sort: head kind does not match its Ord");
}
static void l_desc(KtCtx *c, uint32_t id, size_t *bytes, uint32_t *nstrong) {
    if (id == KT_D_CONS) { *bytes = sizeof(KtCons); *nstrong = 1; return; }
    const KtImage *im = c->image;
    if (id < KT_D_BUILTIN_COUNT || !im || id >= im->ndescs || im->descs[id].scan_kind != KT_SCAN_FIXED ||
        im->descs[id].bytes < sizeof(KtHeader))
        kt_trap(c, KT_ERR_INVALID, 0, "list sort: cell descriptor");
    *bytes = im->descs[id].bytes; *nstrong = im->descs[id].nstrong;
}
/* A fresh copy of a shared cell: same descriptor and tag, every strong
 * field but the tail retained, tail NULL. */
static KtHeader *l_copy(const LSort *x, const KtHeader *src) {
    size_t bytes; uint32_t nstrong;
    l_desc(x->c, src->desc_id, &bytes, &nstrong);
    KtHeader *q = kt_alloc(x->c, src->desc_id, src->tag);
    memcpy((unsigned char *)q + sizeof(KtHeader), (const unsigned char *)src + sizeof(KtHeader), bytes - sizeof(KtHeader));
    for (uint32_t i = 0; i < nstrong; i++) {
        size_t off = sizeof(KtHeader) + (size_t)i * sizeof(KtHeader *);
        if (off == x->lay->tail_off) continue;
        KtHeader *p; memcpy(&p, (unsigned char *)q + off, sizeof p);
        if (p) v6_retain(x->c, p);
    }
    *l_tailp(x, q) = NULL;
    return q;
}
/* Stable merge of adjacent runs a then b (ties keep a first). */
static LRun l_merge(const LSort *x, LRun a, LRun b) {
    LRun r; r.len = a.len + b.len;
    if (!l_lt(x, b.head, a.last)) { /* already in order: O(1) */
        *l_tailp(x, a.last) = b.head;
        r.head = a.head; r.last = b.last;
        return r;
    }
    KtHeader *head = NULL, **pp = &head, *pa = a.head, *pb = b.head;
    while (pa && pb) {
        if (l_lt(x, pb, pa)) { *pp = pb; pp = l_tailp(x, pb); pb = *pp; }
        else { *pp = pa; pp = l_tailp(x, pa); pa = *pp; }
    }
    *pp = pa ? pa : pb;
    r.head = head; r.last = pa ? a.last : b.last;
    return r;
}
static void l_merge_at(LSort *x, size_t i) {
    x->runs[i] = l_merge(x, x->runs[i], x->runs[i + 1]);
    if (i + 3 == x->n) x->runs[i + 1] = x->runs[i + 2];
    --x->n;
}
static void l_push(LSort *x, LRun r) {
    if (x->n == V6_LIST_MAX_RUNS) kt_trap(x->c, KT_ERR_INVALID, 0, "list sort run stack");
    x->runs[x->n++] = r;
    LRun *p = x->runs;
    while (x->n > 1) {
        size_t n = x->n - 2;
        if ((n > 0 && p[n - 1].len <= p[n].len + p[n + 1].len) ||
            (n > 1 && p[n - 2].len <= p[n - 1].len + p[n].len)) {
            if (p[n - 1].len < p[n + 1].len) --n;
            l_merge_at(x, n);
        } else if (p[n].len <= p[n + 1].len) l_merge_at(x, n);
        else break;
    }
}
KtHeader *kt_v6_list_sort(KtCtx *c, KtHeader *list, const KtV6ListLayout *lay, const KtOrd *ord) {
    if (!lay || lay->head_kind > KT_V6_HEAD_CELL ||
        ((lay->head_kind == KT_V6_HEAD_REF || lay->head_kind == KT_V6_HEAD_CELL) && !ord) ||
        (ord && !v6_ord_valid(ord)))
        kt_trap(c, KT_ERR_INVALID, 0, "list sort: layout");
    LSort x; x.c = c; x.lay = lay; x.ord = ord; x.n = 0;
    if (!l_cons(&x, list)) return list;
    {   /* the tail must be one of the cell's strong pointer fields */
        size_t bytes; uint32_t nstrong;
        l_desc(c, list->desc_id, &bytes, &nstrong);
        size_t hsz = lay->head_kind == KT_V6_HEAD_VAL ? sizeof(KtValue)
                   : lay->head_kind == KT_V6_HEAD_CELL ? 0u
                   : 8u;
        if (lay->tail_off < sizeof(KtHeader) || (lay->tail_off - sizeof(KtHeader)) % sizeof(KtHeader *) ||
            (lay->tail_off - sizeof(KtHeader)) / sizeof(KtHeader *) >= nstrong ||
            (size_t)lay->head_off + hsz > bytes)
            kt_trap(c, KT_ERR_INVALID, 0, "list sort: layout");
    }
    LRun cur; cur.head = cur.last = NULL; cur.len = 0;
    int desc = 0;
    KtHeader *p = list, *shared = NULL;
    while (l_cons(&x, p)) {
        KtHeader *next = *l_tailp(&x, p), *cell;
        l_check_head(&x, p);
        if (!shared && v6_unique(c, p)) cell = p;       /* reuse: we own p and its tail */
        else { if (!shared) shared = p; cell = l_copy(&x, p); }
        *l_tailp(&x, cell) = NULL;
        if (!cur.len) { cur.head = cur.last = cell; cur.len = 1; }
        else if (cur.len == 1 ? (desc = l_lt(&x, cell, cur.head), 1)
                              : desc ? l_lt(&x, cell, cur.head) : !l_lt(&x, cell, cur.last)) {
            if (desc) { *l_tailp(&x, cell) = cur.head; cur.head = cell; } /* strictly descending: prepend */
            else { *l_tailp(&x, cur.last) = cell; cur.last = cell; }
            cur.len++;
        } else {
            l_push(&x, cur);
            cur.head = cur.last = cell; cur.len = 1;
        }
        p = next;
    }
    l_push(&x, cur);
    while (x.n > 1) {
        size_t i = x.n - 2;
        if (i > 0 && x.runs[i - 1].len < x.runs[i + 1].len) --i;
        l_merge_at(&x, i);
    }
    if (shared) { if (p) v6_retain(c, p); v6_release(c, shared); } /* p was only borrowed */
    *l_tailp(&x, x.runs[0].last) = p;
    return x.runs[0].head;
}

/* ==========================================================================
 * 6. Substring search: Crochemore-Perrin Two-Way (critical factorization by
 *    maximal suffixes under both byte orders; memory for periodic needles)
 *    with a last-byte skip table, after the long-needle variant in glibc.
 * ========================================================================== */
static size_t v6_critical(const unsigned char *x, size_t m, size_t *period) {
    size_t ms[2], ps[2];
    for (int rev = 0; rev < 2; rev++) {
        size_t s = SIZE_MAX, j = 0, k = 1, p = 1; /* s + k wraps to k - 1 while s == SIZE_MAX */
        while (j + k < m) {
            unsigned char a = x[j + k], b = x[s + k];
            if (rev ? a > b : a < b) { j += k; k = 1; p = j - s; }
            else if (a == b) { if (k != p) k++; else { j += p; k = 1; } }
            else { s = j++; k = p = 1; }
        }
        ms[rev] = s; ps[rev] = p;
    }
    /* The later of the two maximal suffixes (SIZE_MAX + 1 == 0). */
    if (ms[1] + 1 < ms[0] + 1) { *period = ps[0]; return ms[0] + 1; }
    *period = ps[1];
    return ms[1] + 1;
}
static size_t v6_twoway(const unsigned char *h, size_t n, const unsigned char *x, size_t m) {
    size_t per, suf = v6_critical(x, m, &per), shift[256], j = 0, i;
    for (i = 0; i < 256; i++) shift[i] = m;
    for (i = 0; i < m; i++) shift[x[i]] = m - 1 - i;
    if (!memcmp(x, x + per, suf)) {
        size_t mem = 0; /* bytes of the needle's periodic right part already matched */
        while (j + m <= n) {
            size_t sh = shift[h[j + m - 1]];
            if (sh) { if (mem && sh < per) sh = m - per; mem = 0; j += sh; continue; }
            for (i = suf > mem ? suf : mem; i < m - 1 && x[i] == h[j + i]; i++) {}
            if (i >= m - 1) {
                for (i = suf; i > mem && x[i - 1] == h[j + i - 1]; i--) {}
                if (i <= mem) return j;
                j += per; mem = m - per;
            } else { j += i - suf + 1; mem = 0; }
        }
    } else {
        size_t gap = (suf > m - suf ? suf : m - suf) + 1;
        while (j + m <= n) {
            size_t sh = shift[h[j + m - 1]];
            if (sh) { j += sh; continue; }
            for (i = suf; i < m - 1 && x[i] == h[j + i]; i++) {}
            if (i >= m - 1) {
                for (i = suf; i > 0 && x[i - 1] == h[j + i - 1]; i--) {}
                if (!i) return j;
                j += gap;
            } else j += i - suf + 1;
        }
    }
    return SIZE_MAX;
}
/* Rolling windows for 2-4 byte needles (n >= m, h[0] == x[0]). */
static size_t v6_find_small(const unsigned char *h, size_t n, const unsigned char *x, size_t m) {
    uint32_t mask = m == 4 ? UINT32_MAX : ((uint32_t)1 << (8 * m)) - 1, nw = 0, hw = 0;
    size_t i;
    for (i = 0; i < m; i++) { nw = nw << 8 | x[i]; hw = hw << 8 | h[i]; }
    for (;;) {
        if (hw == nw) return i - m;
        if (i == n) return SIZE_MAX;
        hw = (hw << 8 | h[i++]) & mask;
    }
}
int64_t kt_v6_bytes_find(const void *hay, size_t n, const void *needle, size_t m) {
    const unsigned char *h = (const unsigned char *)hay, *x = (const unsigned char *)needle;
    if (!m) return 0;
    if (m > n) return -1;
    const unsigned char *f = (const unsigned char *)memchr(h, x[0], n - m + 1);
    if (!f) return -1;
    size_t off = (size_t)(f - h), r;
    if (m == 1) return (int64_t)off;
    r = m <= 4 ? v6_find_small(f, n - off, x, m) : v6_twoway(f, n - off, x, m);
    return r == SIZE_MAX ? -1 : (int64_t)(off + r);
}
int64_t kt_v6_str_find_from(const KtStorage *s, const KtStorage *sub, size_t from) {
    if (!s || !sub || from > s->bytes) return -1;
    int64_t r = kt_v6_bytes_find((const unsigned char *)s->data + from, (size_t)s->bytes - from, sub->data, (size_t)sub->bytes);
    return r < 0 ? r : r + (int64_t)from;
}
int64_t kt_v6_str_find(const KtStorage *s, const KtStorage *sub) { return kt_v6_str_find_from(s, sub, 0); }
int kt_v6_str_contains(const KtStorage *s, const KtStorage *sub) { return kt_v6_str_find(s, sub) >= 0; }
