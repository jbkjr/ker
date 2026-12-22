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
#include "rt_async.h"
#include "rt_collections.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <errno.h>
#include <unistd.h>

static void copy_msg(char *dst, size_t cap, const char *msg) {
    snprintf(dst, cap, "%s", msg ? msg : "trap");
}

/* ======================================================================
 * Cross-context value transfer
 *
 * v0.6-rc2 (FB3): besides fixed-layout objects and plain storages, a
 * message carries the v0.6 collections (rt_collections.h: Dict,
 * SortedDict, Set). Their nodes are Val storages whose `epoch` holds the
 * collection magic and whose raw tail [bytes, capacity) holds unscanned
 * columns; both are copied exactly (XN_V6). Their comparator evidence (a
 * heap KtOrd, KT_D_ORD) is copied when it refers to no heap data (XN_ORD):
 * every builtin key kind (Int, Float, String, Bytes) and a generic order
 * made of code only. A Dict's index is keyed by its context's SipHash key,
 * so it may only be unpacked into a context of the same family (a
 * kt_ctx_new_child descendant of one root, which shares the key); another
 * key is refused (KT_ERR_THREAD) instead of yielding a map that cannot find
 * its own keys.
 * ====================================================================== */

#define XV6_MAGIC (KT_V6_EPOCH_DICT & ~UINT64_C(0xff))
enum { XN_FIXED = 1, XN_STORAGE = 2, XN_ORD = 3, XN_V6 = 4, XN_SHAPE = 5, XN_TENSOR = 6, XN_SHARED = 7 };
typedef struct {
    uint32_t kind, desc_id;
    uint16_t tag, hflags, dtype, pad;
    uint32_t nwords;   /* FIXED: strong pointers; Val / V6 storage: 2 per scanned element */
    uint64_t nraw;     /* FIXED: trailing raw bytes; V6: capacity; ORD: code pointers; other storage: payload bytes */
    uint64_t epoch;    /* V6: collection magic; TENSOR: offset; SHARED: owner index */
    size_t word_off, raw_off;
} XNode;
struct KtXfer {
    KtSharedOwner **owners; size_t nowners, owners_cap;
    XNode *nodes; size_t nnodes, nodes_cap;
    uint64_t *words; size_t nwords, words_cap;
    unsigned char *raw; size_t nraw, raw_cap;
    uint64_t root_tag, root_word;
    int keyed;                 /* carries a hashed Dict: dst must share sip_key */
    uint64_t sip_key[2];
    KtHeader **built;          /* unpack scratch: one per node */
    KtValue *scratch;          /* unpack scratch: the longest Val array */
    size_t scratch_cap;
};

/* Child words: 0 = NULL, low bit 1 = node index << 1, otherwise the address
 * of an immortal object (8-aligned, shared by every context of the process). */
#define XIDX(k) ((((uint64_t)(k)) << 1) | 1u)
#define IN_PROGRESS UINT32_MAX

typedef struct { const KtHeader **keys; uint32_t *vals; size_t cap, len; } PtrMap;
static size_t ptr_hash(const void *p, size_t cap) {
    uint64_t x = (uint64_t)(uintptr_t)p >> 6;
    x ^= x >> 29; x *= UINT64_C(0xbf58476d1ce4e5b9); x ^= x >> 32;
    return (size_t)x & (cap - 1);
}
static int map_grow(PtrMap *m) {
    size_t ncap = m->cap ? m->cap * 2 : 16;
    const KtHeader **k = calloc(ncap, sizeof *k);
    uint32_t *v = calloc(ncap, sizeof *v);
    if (!k || !v) { free(k); free(v); return 0; }
    for (size_t i = 0; i < m->cap; i++) if (m->keys[i]) {
        size_t j = ptr_hash(m->keys[i], ncap);
        while (k[j]) j = (j + 1) & (ncap - 1);
        k[j] = m->keys[i]; v[j] = m->vals[i];
    }
    free(m->keys); free(m->vals);
    m->keys = k; m->vals = v; m->cap = ncap;
    return 1;
}
static uint32_t *map_slot(PtrMap *m, const KtHeader *h) {
    size_t j = ptr_hash(h, m->cap);
    while (m->keys[j] && m->keys[j] != h) j = (j + 1) & (m->cap - 1);
    return m->keys[j] ? &m->vals[j] : NULL;
}
static int map_put(PtrMap *m, const KtHeader *h, uint32_t v) {
    if ((m->len + 1) * 2 > m->cap && !map_grow(m)) return 0;
    size_t j = ptr_hash(h, m->cap);
    while (m->keys[j] && m->keys[j] != h) j = (j + 1) & (m->cap - 1);
    if (!m->keys[j]) { m->keys[j] = h; ++m->len; }
    m->vals[j] = v;
    return 1;
}
static uint32_t map_get(const PtrMap *m, const KtHeader *h, int *found) {
    if (!m->cap) { *found = 0; return 0; }
    uint32_t *s = map_slot((PtrMap *)m, h);
    *found = s != NULL;
    return s ? *s : 0;
}

/* Arrays start at 4 elements (Astra #7): a message per par_map result is
 * typically one small node, and a 64-element start cost ~3.5 KB each (a
 * million String results: GBs of resident scratch). */
static int grow(void **p, size_t *cap, size_t need, size_t elem) {
    if (need <= *cap) return 1;
    size_t ncap = *cap ? *cap : 4;
    while (ncap < need) { if (ncap > SIZE_MAX / 2 / elem) return 0; ncap *= 2; }
    void *q = realloc(*p, ncap * elem);
    if (!q) return 0;
    *p = q; *cap = ncap;
    return 1;
}

static int is_heap(const KtHeader *h) {
    return h && atomic_load_explicit(&h->rc, memory_order_relaxed) != 0;
}

/* A transferable object's descriptor, without trapping. */
static int xdesc(KtCtx *src, const KtHeader *h, KtTypeDesc *out) {
    static const KtTypeDesc cons = { sizeof(KtCons), _Alignof(KtCons), 1, KT_SCAN_FIXED };
    uint32_t id = h->desc_id;
    if (id == KT_D_CONS) { *out = cons; return 1; }
    if (id == KT_D_STORAGE) { out->scan_kind = KT_SCAN_STORAGE; return 1; }
    if (id == KT_D_ORD) { out->scan_kind = KT_SCAN_ORD; return 1; }
    if (id == KT_D_SHAPE) { out->scan_kind = KT_SCAN_SHAPE; return 1; }
    if (id == KT_D_TENSOR) { out->scan_kind = KT_SCAN_TENSOR; return 1; }
    if (id < KT_D_BUILTIN_COUNT || id == KT_D_CONT || id == KT_D_CONT_FRAME) return 0;
    if (!src || !src->image || id >= src->image->ndescs) return 0;
    *out = src->image->descs[id];
    return out->scan_kind == KT_SCAN_FIXED && out->bytes >= sizeof(KtHeader) &&
           out->nstrong <= (out->bytes - sizeof(KtHeader)) / sizeof(KtHeader *);
}
/* A v0.6 collection node (rt_collections.c's v6_node): a Val storage with
 * the collection magic in its epoch and raw columns past `bytes`. */
static int is_v6_node(const KtStorage *s) {
    return s->dtype == KT_DTYPE_VAL && (s->epoch & ~UINT64_C(0xff)) == XV6_MAGIC;
}
static int storage_ok(const KtStorage *s) {
    if (s->lease) return 0;
    switch (s->dtype) {
    case KT_DTYPE_F64: case KT_DTYPE_I64: return s->bytes % 8 == 0 && (s->bytes == 0 || s->data);
    case KT_DTYPE_F32: case KT_DTYPE_I32: return s->bytes % 4 == 0 && (s->bytes == 0 || s->data);
    case KT_DTYPE_BF16: case KT_DTYPE_F16: return s->bytes % 2 == 0 && (s->bytes == 0 || s->data);
    case KT_DTYPE_BOOL: case KT_DTYPE_STRING: case KT_DTYPE_BYTES: return s->bytes == 0 || s->data;
    case KT_DTYPE_VAL:
        if (s->bytes % sizeof(KtValue) != 0) return 0;
        if (is_v6_node(s)) return s->capacity >= s->bytes && (s->capacity == 0 || s->data);
        return s->bytes == 0 || s->data;
    default: return 0;
    }
}
/* Comparator evidence that refers to no heap data: its kind and code
 * pointers are all of it, and they are valid on every thread. */
static int ord_ok(const KtOrd *o) {
    return (unsigned)o->kind <= KT_KEY_GENERIC && !o->data_owner && !o->data &&
           (o->kind != KT_KEY_GENERIC || o->cmp);
}
static KtHeader *fixed_child(const KtHeader *h, uint32_t i) {
    KtHeader *p;
    memcpy(&p, (const unsigned char *)h + sizeof(KtHeader) + i * sizeof p, sizeof p);
    return p;
}

typedef struct { const KtHeader *h; int expanded; } XStack;
typedef struct {
    KtCtx *src; KtXfer *x; PtrMap map;
    XStack *stack; size_t sp, stack_cap;
} Packer;

static uint64_t enc_child(const Packer *pk, const KtHeader *p) {
    if (!p) return 0;
    if (!is_heap(p)) return (uint64_t)(uintptr_t)p;
    int found; uint32_t k = map_get(&pk->map, p, &found);
    return XIDX(k);
}
static int push_child(Packer *pk, const KtHeader *p) {
    if (!is_heap(p)) return 1;
    int found; uint32_t v = map_get(&pk->map, p, &found);
    if (found) return v == IN_PROGRESS ? -1 : 1; /* -1: a cycle */
    if (!grow((void **)&pk->stack, &pk->stack_cap, pk->sp + 1, sizeof *pk->stack)) return 0;
    pk->stack[pk->sp++] = (XStack){ p, 0 };
    return 1;
}
/* 0 ok, else a KT_ERR_* code. */
static uint32_t pack_children(Packer *pk, const KtHeader *h) {
    KtTypeDesc d;
    if (!xdesc(pk->src, h, &d)) return KT_ERR_THREAD;
    int r = 1;
    if (d.scan_kind == KT_SCAN_FIXED) {
        for (uint32_t i = 0; i < d.nstrong && r > 0; i++) r = push_child(pk, fixed_child(h, i));
    } else if (d.scan_kind == KT_SCAN_ORD) {
        if (!ord_ok((const KtOrd *)(const void *)h)) return KT_ERR_THREAD; /* no children */
    } else if (d.scan_kind == KT_SCAN_SHAPE) {
        const KtShape *sh = (const KtShape *)(const void *)h;
        if (sh->ndim > 64u) return KT_ERR_THREAD;
        for (uint32_t i = 0; i < sh->ndim; i++) {
            if (sh->dims_strides[i] < 0) return KT_ERR_THREAD;
        }
    } else if (d.scan_kind == KT_SCAN_TENSOR) {
        const KtTensor *t = (const KtTensor *)(const void *)h;
        if (!t->storage || !t->shape) return KT_ERR_THREAD;
        r = push_child(pk, &t->storage->h);
        if (r > 0) r = push_child(pk, &t->shape->h);
    } else {
        const KtStorage *s = (const KtStorage *)(const void *)h;
        if (!storage_ok(s)) return KT_ERR_THREAD;
        if (s->dtype == KT_DTYPE_VAL) {
            const KtValue *e = (const KtValue *)s->data;
            size_t n = (size_t)(s->bytes / sizeof(KtValue));
            for (size_t i = 0; i < n && r > 0; i++) if (e[i].tag == KT_REF) r = push_child(pk, e[i].u.p);
        }
    }
    return r > 0 ? 0 : (r < 0 ? KT_ERR_THREAD : KT_ERR_OOM);
}
static uint32_t pack_emit(Packer *pk, const KtHeader *h) {
    KtXfer *x = pk->x;
    KtTypeDesc d;
    if (!xdesc(pk->src, h, &d)) return KT_ERR_THREAD;
    if (x->nnodes >= IN_PROGRESS - 1) return KT_ERR_OOM;
    if (!grow((void **)&x->nodes, &x->nodes_cap, x->nnodes + 1, sizeof *x->nodes)) return KT_ERR_OOM;
    XNode *n = &x->nodes[x->nnodes];
    memset(n, 0, sizeof *n);
    n->desc_id = h->desc_id; n->tag = h->tag; n->hflags = h->flags;
    n->word_off = x->nwords; n->raw_off = x->nraw;
    if (d.scan_kind == KT_SCAN_FIXED) {
        n->kind = XN_FIXED; n->nwords = d.nstrong;
        n->nraw = d.bytes - sizeof(KtHeader) - (uint64_t)d.nstrong * sizeof(KtHeader *);
        if (!grow((void **)&x->words, &x->words_cap, x->nwords + d.nstrong, sizeof *x->words) ||
            !grow((void **)&x->raw, &x->raw_cap, x->nraw + (size_t)n->nraw, 1)) return KT_ERR_OOM;
        for (uint32_t i = 0; i < d.nstrong; i++) x->words[x->nwords++] = enc_child(pk, fixed_child(h, i));
        if (n->nraw) memcpy(x->raw + x->nraw,
                            (const unsigned char *)h + sizeof(KtHeader) + d.nstrong * sizeof(KtHeader *), (size_t)n->nraw);
        x->nraw += (size_t)n->nraw;
    } else if (d.scan_kind == KT_SCAN_ORD) {
        const KtOrd *o = (const KtOrd *)(const void *)h;
        n->kind = XN_ORD; n->dtype = (uint16_t)o->kind;
        n->nraw = sizeof o->cmp + sizeof o->hash;
        if (!grow((void **)&x->raw, &x->raw_cap, x->nraw + (size_t)n->nraw, 1)) return KT_ERR_OOM;
        memcpy(x->raw + x->nraw, &o->cmp, sizeof o->cmp);
        memcpy(x->raw + x->nraw + sizeof o->cmp, &o->hash, sizeof o->hash);
        x->nraw += (size_t)n->nraw;
    } else if (d.scan_kind == KT_SCAN_SHAPE) {
        const KtShape *sh = (const KtShape *)(const void *)h;
        size_t nraw = (size_t)sh->ndim * 2u * sizeof(int64_t);
        n->kind = XN_SHAPE; n->nwords = sh->ndim; n->nraw = nraw;
        if (!grow((void **)&x->raw, &x->raw_cap, x->nraw + nraw, 1)) return KT_ERR_OOM;
        if (nraw) memcpy(x->raw + x->nraw, sh->dims_strides, nraw);
        x->nraw += nraw;
    } else if (d.scan_kind == KT_SCAN_TENSOR) {
        const KtTensor *t = (const KtTensor *)(const void *)h;
        n->kind = XN_TENSOR; n->nwords = 2u; n->epoch = t->byte_offset;
        if (!grow((void **)&x->words, &x->words_cap, x->nwords + 2u, sizeof *x->words)) return KT_ERR_OOM;
        x->words[x->nwords++] = enc_child(pk, &t->storage->h);
        x->words[x->nwords++] = enc_child(pk, &t->shape->h);
    } else {
        const KtStorage *s = (const KtStorage *)(const void *)h;
        n->kind = XN_STORAGE; n->dtype = s->dtype;
        if (s->flags & KT_STORAGE_SHARED) {
            KtSharedOwner *owner = ((const KtSharedBox *)s)->owner;
            if (!grow((void **)&x->owners, &x->owners_cap, x->nowners + 1, sizeof *x->owners)) return KT_ERR_OOM;
            n->kind = XN_SHARED; n->epoch = x->nowners;
            kt_shared_retain(owner);
            x->owners[x->nowners++] = owner;
        } else if (is_v6_node(s)) {
            /* Scanned prefix as (tag, word) pairs; the whole capacity as raw
             * bytes with the prefix zeroed (Unit slots until unpack fills
             * them), so the raw columns past `bytes` travel unchanged. */
            size_t cnt = (size_t)(s->bytes / sizeof(KtValue)), cap = (size_t)s->capacity;
            if (cnt > UINT32_MAX / 2) return KT_ERR_OOM;
            n->kind = XN_V6; n->epoch = s->epoch;
            n->nwords = (uint32_t)(2 * cnt); n->nraw = cap;
            if (!grow((void **)&x->words, &x->words_cap, x->nwords + 2 * cnt, sizeof *x->words) ||
                !grow((void **)&x->raw, &x->raw_cap, x->nraw + cap, 1)) return KT_ERR_OOM;
            const KtValue *e = (const KtValue *)s->data;
            for (size_t i = 0; i < cnt; i++) {
                uint64_t w;
                if (e[i].tag == KT_REF) w = enc_child(pk, e[i].u.p);
                else memcpy(&w, &e[i].u, sizeof w);
                x->words[x->nwords++] = e[i].tag;
                x->words[x->nwords++] = w;
            }
            if (cap) {
                memset(x->raw + x->nraw, 0, (size_t)s->bytes);
                memcpy(x->raw + x->nraw + s->bytes, (const unsigned char *)s->data + s->bytes, cap - (size_t)s->bytes);
            }
            x->nraw += cap;
            if (s->epoch == KT_V6_EPOCH_DICT && !x->keyed && pk->src) {
                x->keyed = 1;
                memcpy(x->sip_key, pk->src->sip_key, sizeof x->sip_key);
            }
        } else if (s->dtype == KT_DTYPE_VAL) {
            size_t cnt = (size_t)(s->bytes / sizeof(KtValue));
            if (cnt > UINT32_MAX / 2) return KT_ERR_OOM;
            n->nwords = (uint32_t)(2 * cnt);
            if (!grow((void **)&x->words, &x->words_cap, x->nwords + 2 * cnt, sizeof *x->words)) return KT_ERR_OOM;
            const KtValue *e = (const KtValue *)s->data;
            for (size_t i = 0; i < cnt; i++) {
                uint64_t w;
                if (e[i].tag == KT_REF) w = enc_child(pk, e[i].u.p);
                else memcpy(&w, &e[i].u, sizeof w);
                x->words[x->nwords++] = e[i].tag;
                x->words[x->nwords++] = w;
            }
            if (cnt > x->scratch_cap) x->scratch_cap = cnt;
        } else {
            n->nraw = s->bytes;
            n->pad = (s->flags & KT_STORAGE_OUTLINE) ? 1u : 0u;
            if (!grow((void **)&x->raw, &x->raw_cap, x->nraw + (size_t)s->bytes, 1)) return KT_ERR_OOM;
            if (s->bytes) memcpy(x->raw + x->nraw, s->data, (size_t)s->bytes);
            x->nraw += (size_t)s->bytes;
        }
    }
    ++x->nnodes;
    return 0;
}

uint32_t kt_xfer_pack(KtCtx *src, KtValue v, KtXfer **out) {
    *out = NULL;
    KtXfer *x = calloc(1, sizeof *x);
    if (!x) return KT_ERR_OOM;
    Packer pk = { src, x, {0}, NULL, 0, 0 };
    uint32_t err = 0;
    x->root_tag = v.tag;
    if (v.tag == KT_REF && is_heap(v.u.p)) {
        if (!map_grow(&pk.map) || push_child(&pk, v.u.p) <= 0) err = KT_ERR_OOM;
        while (!err && pk.sp) {
            XStack *top = &pk.stack[pk.sp - 1];
            const KtHeader *h = top->h;
            if (!top->expanded) {
                int found; (void)map_get(&pk.map, h, &found);
                if (found) { --pk.sp; continue; } /* reached twice: a DAG */
                top->expanded = 1;
                if (!map_put(&pk.map, h, IN_PROGRESS)) { err = KT_ERR_OOM; break; }
                err = pack_children(&pk, h); /* may move pk.stack */
                continue;
            }
            /* Post-order: every child already has its index. */
            --pk.sp;
            uint32_t k = (uint32_t)x->nnodes;
            err = pack_emit(&pk, h);
            if (!err && !map_put(&pk.map, h, k)) err = KT_ERR_OOM;
        }
        if (!err) x->root_word = enc_child(&pk, v.u.p);
    } else if (v.tag == KT_REF) {
        x->root_word = (uint64_t)(uintptr_t)v.u.p; /* immortal or NULL */
    } else {
        memcpy(&x->root_word, &v.u, sizeof x->root_word);
    }
    free(pk.map.keys); free(pk.map.vals); free(pk.stack);
    if (!err) {
        x->built = calloc(x->nnodes ? x->nnodes : 1, sizeof *x->built);
        x->scratch = calloc(x->scratch_cap ? x->scratch_cap : 1, sizeof *x->scratch);
        if (!x->built || !x->scratch) err = KT_ERR_OOM;
    }
    if (err) { kt_xfer_free(x); return err; }
    *out = x;
    return 0;
}

/* Transferability check without copying payload data: walks the same graph
 * and rejects the same non-Send descriptors and cycles as kt_xfer_pack.
 * pk (with no KtXfer) keeps its map across the results of one par_map: a
 * node marked done (0) was checked for an earlier result, which keeps it
 * alive, so it is not walked again. On an error the caller traps. */
static uint32_t xfer_check(Packer *pk, KtValue v) {
    if (v.tag != KT_REF || !is_heap(v.u.p)) return 0;
    uint32_t err = 0;
    if ((!pk->map.cap && !map_grow(&pk->map)) || push_child(pk, v.u.p) <= 0) err = KT_ERR_OOM;
    while (!err && pk->sp) {
        XStack *top = &pk->stack[pk->sp - 1];
        const KtHeader *h = top->h;
        if (!top->expanded) {
            int found; (void)map_get(&pk->map, h, &found);
            if (found) { --pk->sp; continue; }
            top->expanded = 1;
            if (!map_put(&pk->map, h, IN_PROGRESS)) { err = KT_ERR_OOM; break; }
            err = pack_children(pk, h);
            continue;
        }
        --pk->sp;
        if (!map_put(&pk->map, h, 0)) err = KT_ERR_OOM;
    }
    return err;
}

static KtHeader *dec_child(const KtXfer *x, uint64_t w) {
    if (!w) return NULL;
    if (w & 1u) return x->built[w >> 1];
    return (KtHeader *)(uintptr_t)w;
}
static KtValue dec_value(const KtXfer *x, uint64_t tag, uint64_t w) {
    KtValue v; v.tag = tag;
    if (tag == KT_REF) v.u.p = dec_child(x, w);
    else memcpy(&v.u, &w, sizeof w);
    return v;
}

KtValue kt_xfer_unpack(KtCtx *dst, KtXfer *x) {
    if (x->keyed && memcmp(x->sip_key, dst->sip_key, sizeof x->sip_key) != 0)
        kt_trap(dst, KT_ERR_THREAD, 0, "transfer: a Dict cannot cross to a context with another hash key");
    for (size_t k = 0; k < x->nnodes; k++) x->built[k] = NULL;
    for (size_t k = 0; k < x->nnodes; k++) {
        const XNode *n = &x->nodes[k];
        const uint64_t *w = x->words ? x->words + n->word_off : NULL;
        const unsigned char *raw = x->raw ? x->raw + n->raw_off : NULL;
        KtHeader *h;
        if (n->kind == XN_SHARED) {
            KtSharedBox *b = kt_shared_reserve(dst);
            KtSharedOwner *owner = x->owners[n->epoch];
            kt_shared_retain(owner);
            kt_shared_bind(dst, b, owner);
            h = &b->storage.h;
        } else if (n->kind == XN_ORD) {
            KtCompare cmp; KtHash hash;
            memcpy(&cmp, raw, sizeof cmp);
            memcpy(&hash, raw + sizeof cmp, sizeof hash);
            h = &kt_ord_new(dst, (KtKeyKind)n->dtype, cmp, hash, NULL, NULL)->h;
        } else if (n->kind == XN_V6) {
            /* The raw image (prefix zeroed: Unit slots) under a Bytes
             * dtype, then the scanned prefix, then the Val dtype and magic:
             * the scanner never sees a half-built node. */
            KtStorage *s = kt_storage_new(dst, KT_DTYPE_BYTES, n->nraw ? raw : NULL, (size_t)n->nraw);
            size_t cnt = n->nwords / 2;
            KtValue *slots = (KtValue *)s->data;
            for (size_t i = 0; i < cnt; i++) {
                slots[i] = dec_value(x, w[2 * i], w[2 * i + 1]);
                kt_value_retain(dst, slots[i]);
            }
            s->dtype = KT_DTYPE_VAL;
            s->bytes = (uint64_t)cnt * sizeof(KtValue);
            s->epoch = n->epoch;
            h = &s->h;
        } else if (n->kind == XN_FIXED) {
            h = kt_alloc(dst, n->desc_id, n->tag);
            h->flags = n->hflags;
            for (uint32_t i = 0; i < n->nwords; i++) {
                KtHeader *p = dec_child(x, w[i]);
                kt_retain(dst, p);
                memcpy((unsigned char *)h + sizeof(KtHeader) + i * sizeof p, &p, sizeof p);
            }
            if (n->nraw) memcpy((unsigned char *)h + sizeof(KtHeader) + n->nwords * sizeof(KtHeader *), raw, (size_t)n->nraw);
        } else if (n->kind == XN_SHAPE) {
            uint32_t ndim = n->nwords;
            int64_t dims[64], strides[64];
            if (ndim > 64u) kt_trap(dst, KT_ERR_INVALID, 0, "transfer: tensor rank too large");
            if (ndim > 0u) {
                memcpy(dims, raw, (size_t)ndim * sizeof(int64_t));
                memcpy(strides, raw + (size_t)ndim * sizeof(int64_t), (size_t)ndim * sizeof(int64_t));
            }
            h = &kt_shape_new(dst, ndim, dims, strides)->h;
        } else if (n->kind == XN_TENSOR) {
            KtStorage *st = (KtStorage *)(void *)dec_child(x, w[0]);
            KtShape *sh = (KtShape *)(void *)dec_child(x, w[1]);
            if (!st || !sh) kt_trap(dst, KT_ERR_INVALID, 0, "transfer: null tensor storage or shape");
            kt_retain(dst, &st->h);
            kt_retain(dst, &sh->h);
            h = &kt_tensor_new(dst, st, sh, n->epoch)->h;
        } else if (n->dtype == KT_DTYPE_VAL) {
            size_t cnt = n->nwords / 2;
            for (size_t i = 0; i < cnt; i++) x->scratch[i] = dec_value(x, w[2 * i], w[2 * i + 1]);
            h = &kt_array_new_val(dst, x->scratch, cnt)->h; /* retains each element */
        } else if (n->pad) {
            h = &kt_storage_new_outline(dst, n->dtype, n->nraw ? raw : NULL, (size_t)n->nraw)->h;
        } else {
            h = &kt_storage_new(dst, n->dtype, n->nraw ? raw : NULL, (size_t)n->nraw)->h;
        }
        x->built[k] = h;
    }
    KtValue root = dec_value(x, x->root_tag, x->root_word);
    if (root.tag == KT_REF) kt_retain(dst, root.u.p);
    /* The table held one reference to each node; the graph now holds the rest. */
    for (size_t k = 0; k < x->nnodes; k++) { KtHeader *h = x->built[k]; x->built[k] = NULL; kt_drop(dst, h); }
    return root;
}

size_t kt_xfer_owners(const KtXfer *x, KtSharedOwner *const **owners) {
    *owners = x->owners;
    return x->nowners;
}
void kt_xfer_free(KtXfer *x) {
    if (!x) return;
    for (size_t i = 0; i < x->nowners; ++i) kt_shared_release(x->owners[i]);
    free(x->owners);
    free(x->nodes); free(x->words); free(x->raw); free(x->built); free(x->scratch); free(x);
}
size_t kt_xfer_node_count(const KtXfer *x) { return x ? x->nnodes : 0; }

/* ======================================================================
 * Structured cooperative concurrency
 * ====================================================================== */

enum { T_READY = 1, T_WAITING, T_FINISHING, T_DONE };
struct KtAsyncTask {
    KtAsync *as; KtTaskGroup *group;
    KtAsyncStep step; KtAsyncFinally fin; void *state;
    KtAsyncTask *gnext;          /* the group's tasks */
    KtAsyncTask *qnext;          /* ready queue or finishing list */
    KtAsyncTask *wprev, *wnext;  /* waiting list */
    KtTaskGroup *owned;          /* groups this task owns */
    int phase, step_done;
    _Atomic int cancel_req;
    int wait_fd, wait_set, wait_result, in_reactor;
    uint32_t wait_events;
    int64_t wait_deadline;
};
struct KtTaskGroup {
    KtAsync *as; KtTaskGroup *parent; KtAsyncTask *owner;
    KtTaskGroup *sib, *children;
    KtAsyncTask *tasks;
    size_t live, completed, cancelled_n;
    _Atomic int cancelled;
};
struct KtAsync {
    KtCtx *c; KtReactor *r; KtResource *res;
    KtAsyncTask *rq_head, *rq_tail, *waiting, *finishing;
    KtTaskGroup *roots;
    int running;
};

static int task_cancelled(const KtAsyncTask *t);
static int group_cancelled(const KtTaskGroup *g) {
    for (; g; g = g->parent) {
        if (atomic_load_explicit(&g->cancelled, memory_order_acquire)) return 1;
        if (g->owner && task_cancelled(g->owner)) return 1;
    }
    return 0;
}
static int task_cancelled(const KtAsyncTask *t) {
    return atomic_load_explicit(&t->cancel_req, memory_order_acquire) || group_cancelled(t->group);
}
static int group_quiescent(const KtTaskGroup *g) {
    if (g->live) return 0;
    for (const KtTaskGroup *ch = g->children; ch; ch = ch->sib) if (!group_quiescent(ch)) return 0;
    return 1;
}
static int owned_quiescent(const KtAsyncTask *t) {
    for (const KtTaskGroup *g = t->owned; g; g = g->sib) if (!group_quiescent(g)) return 0;
    return 1;
}

static void group_destroy(KtTaskGroup *g);
static void task_destroy(KtAsyncTask *t) {
    while (t->owned) { KtTaskGroup *g = t->owned; t->owned = g->sib; group_destroy(g); }
    free(t);
}
/* Frees g, its child groups and their tasks, without running anything. */
static void group_destroy(KtTaskGroup *g) {
    while (g->children) { KtTaskGroup *ch = g->children; g->children = ch->sib; group_destroy(ch); }
    while (g->tasks) { KtAsyncTask *t = g->tasks; g->tasks = t->gnext; task_destroy(t); }
    free(g);
}
static void async_destroy(KtAsync *as) {
    while (as->roots) { KtTaskGroup *g = as->roots; as->roots = g->sib; group_destroy(g); }
    kt_reactor_free(as->r);
    free(as);
}
/* The trap path: the context's heap is gone and no finally runs. */
static void async_release(void *p) { async_destroy(p); }

KtAsync *kt_async_new(KtCtx *c) {
    KtResource *res = kt_resource_reserve(c);
    KtAsync *as = calloc(1, sizeof *as);
    if (!as) { kt_resource_disarm(c, res); kt_trap(c, KT_ERR_OOM, 0, "async: scheduler allocation"); }
    as->r = kt_reactor_new();
    if (!as->r) { free(as); kt_resource_disarm(c, res); kt_trap(c, KT_ERR_IO, 0, "async: reactor unavailable"); }
    as->c = c; as->res = res;
    kt_resource_arm(c, res, async_release, as);
    return as;
}
KtCtx *kt_async_ctx(const KtAsync *as) { return as->c; }
KtReactor *kt_async_reactor(KtAsync *as) { return as->r; }
KtAsync *kt_async_of(const KtAsyncTask *t) { return t->as; }
KtTaskGroup *kt_async_task_group(const KtAsyncTask *t) { return t->group; }

static KtTaskGroup *group_alloc(KtAsync *as) {
    KtTaskGroup *g = calloc(1, sizeof *g);
    if (!g) kt_trap(as->c, KT_ERR_OOM, 0, "async: task group allocation");
    g->as = as;
    atomic_init(&g->cancelled, 0);
    return g;
}
KtTaskGroup *kt_task_group_new(KtAsync *as, KtTaskGroup *parent) {
    if (parent && parent->as != as) kt_trap(as->c, KT_ERR_INVALID, 0, "async: parent group of another scheduler");
    KtTaskGroup *g = group_alloc(as);
    g->parent = parent;
    if (parent) { g->sib = parent->children; parent->children = g; }
    else { g->sib = as->roots; as->roots = g; }
    return g;
}
KtTaskGroup *kt_task_subgroup_new(KtAsyncTask *t) {
    KtTaskGroup *g = group_alloc(t->as);
    g->owner = t;
    g->sib = t->owned; t->owned = g;
    return g;
}
static void enqueue_ready(KtAsync *as, KtAsyncTask *t) {
    t->phase = T_READY; t->qnext = NULL;
    if (as->rq_tail) as->rq_tail->qnext = t; else as->rq_head = t;
    as->rq_tail = t;
}
KtAsyncTask *kt_task_group_spawn(KtTaskGroup *g, KtAsyncStep step, KtAsyncFinally fin, void *state) {
    KtAsync *as = g->as;
    if (!step) kt_trap(as->c, KT_ERR_INVALID, 0, "async: spawn without a step");
    KtAsyncTask *t = calloc(1, sizeof *t);
    if (!t) kt_trap(as->c, KT_ERR_OOM, 0, "async: task allocation");
    t->as = as; t->group = g; t->step = step; t->fin = fin; t->state = state;
    t->wait_fd = -1; t->wait_deadline = -1;
    atomic_init(&t->cancel_req, 0);
    t->gnext = g->tasks; g->tasks = t; ++g->live;
    enqueue_ready(as, t);
    return t;
}

void kt_async_await_fd(KtAsyncTask *t, int fd, uint32_t events, int64_t deadline_ms) {
    t->wait_fd = fd; t->wait_events = events & (KT_EV_READ | KT_EV_WRITE);
    t->wait_deadline = deadline_ms; t->wait_set = 1;
}
void kt_async_sleep_until(KtAsyncTask *t, int64_t deadline_ms) { kt_async_await_fd(t, -1, 0, deadline_ms); }
int kt_async_take_wait(KtAsyncTask *t) { int r = t->wait_result; t->wait_result = KT_WAIT_NONE; return r; }
int kt_async_cancelled(const KtAsyncTask *t) { return task_cancelled(t); }
void kt_async_task_cancel(KtAsyncTask *t) {
    atomic_store_explicit(&t->cancel_req, 1, memory_order_release);
    kt_reactor_wake(t->as->r);
}
void kt_task_group_cancel(KtTaskGroup *g) {
    atomic_store_explicit(&g->cancelled, 1, memory_order_release);
    kt_reactor_wake(g->as->r);
}
int kt_task_group_cancelled(const KtTaskGroup *g) { return group_cancelled(g); }
int kt_task_group_quiescent(const KtTaskGroup *g) { return group_quiescent(g); }
void kt_task_group_counts(const KtTaskGroup *g, size_t *completed, size_t *cancelled) {
    if (completed) *completed = g->completed;
    if (cancelled) *cancelled = g->cancelled_n;
}

static void wait_link(KtAsync *as, KtAsyncTask *t) {
    t->in_reactor = 0;
    if (t->wait_fd >= 0 && t->wait_events) {
        if (kt_reactor_set(as->r, t->wait_fd, t->wait_events, t) != 0) {
            /* Cannot watch it (e.g. a closed fd): wake at once, so the I/O
             * call itself reports the error. */
            t->wait_fd = -1; t->wait_events = 0; t->wait_deadline = -1;
            t->wait_result = KT_WAIT_READY; enqueue_ready(as, t);
            return;
        }
        t->in_reactor = 1;
    }
    t->phase = T_WAITING; t->wprev = NULL; t->wnext = as->waiting;
    if (as->waiting) as->waiting->wprev = t;
    as->waiting = t;
}
static void wait_unlink(KtAsync *as, KtAsyncTask *t) {
    if (t->wprev) t->wprev->wnext = t->wnext; else as->waiting = t->wnext;
    if (t->wnext) t->wnext->wprev = t->wprev;
    t->wprev = t->wnext = NULL;
    if (t->in_reactor) { (void)kt_reactor_set(as->r, t->wait_fd, 0, NULL); t->in_reactor = 0; }
    t->wait_fd = -1; t->wait_events = 0; t->wait_deadline = -1;
}
static void begin_finish(KtAsync *as, KtAsyncTask *t) {
    t->phase = T_FINISHING; t->qnext = as->finishing; as->finishing = t;
}
/* Cancelled waiting tasks leave their waits and start finishing. */
static void sweep_waiting(KtAsync *as) {
    KtAsyncTask *t = as->waiting;
    while (t) {
        KtAsyncTask *next = t->wnext;
        if (task_cancelled(t)) { wait_unlink(as, t); begin_finish(as, t); }
        t = next;
    }
}
/* Finishes every finishing task whose owned groups have drained: its
 * finally runs, then its scope is freed. Returns whether any finished. */
static int progress_finishing(KtAsync *as) {
    int any = 0, again = 1;
    while (again) {
        again = 0;
        KtAsyncTask *list = as->finishing; as->finishing = NULL;
        while (list) {
            KtAsyncTask *t = list; list = t->qnext;
            if (!owned_quiescent(t)) { t->qnext = as->finishing; as->finishing = t; continue; }
            int32_t outcome = t->step_done ? KT_TASK_COMPLETED : KT_TASK_CANCELLED;
            if (t->fin) {
                t->fin(as->c, t, t->state, outcome);
                if (as->c->status != K_OK) kt_trap(as->c, KT_ERR_INVALID, 0, "async: finally ended with an effect in flight");
            }
            while (t->owned) { KtTaskGroup *g = t->owned; t->owned = g->sib; group_destroy(g); }
            t->phase = T_DONE;
            KtTaskGroup *g = t->group;
            --g->live;
            if (outcome == KT_TASK_COMPLETED) ++g->completed; else ++g->cancelled_n;
            any = again = 1;
        }
    }
    return any;
}
static void expire_deadlines(KtAsync *as) {
    int64_t now = kt_monotonic_ms();
    KtAsyncTask *t = as->waiting;
    while (t) {
        KtAsyncTask *next = t->wnext;
        if (t->wait_deadline >= 0 && now >= t->wait_deadline) {
            wait_unlink(as, t); t->wait_result = KT_WAIT_TIMEOUT; enqueue_ready(as, t);
        }
        t = next;
    }
}
static int next_timeout(const KtAsync *as) {
    int64_t best = -1;
    for (const KtAsyncTask *t = as->waiting; t; t = t->wnext)
        if (t->wait_deadline >= 0 && (best < 0 || t->wait_deadline < best)) best = t->wait_deadline;
    if (best < 0) return -1;
    int64_t d = best - kt_monotonic_ms();
    if (d < 0) d = 0;
    return d > 1000000 ? 1000000 : (int)d;
}
static void poll_reactor(KtAsync *as, int timeout) {
    KtReactorEvent ev[64];
    int n = kt_reactor_wait(as->r, ev, 64, timeout);
    if (n < 0) kt_trap(as->c, KT_ERR_IO, 0, "async: reactor wait failed");
    for (int i = 0; i < n; i++) {
        KtAsyncTask *t = ev[i].udata;
        if (t && t->phase == T_WAITING) { wait_unlink(as, t); t->wait_result = KT_WAIT_READY; enqueue_ready(as, t); }
    }
    expire_deadlines(as);
}
static int roots_quiescent(const KtAsync *as) {
    for (const KtTaskGroup *g = as->roots; g; g = g->sib) if (!group_quiescent(g)) return 0;
    return 1;
}
static void run_round(KtAsync *as) {
    KtCtx *c = as->c;
    KtAsyncTask *end = as->rq_tail;
    while (as->rq_head) {
        KtAsyncTask *t = as->rq_head;
        as->rq_head = t->qnext;
        if (!as->rq_head) as->rq_tail = NULL;
        t->qnext = NULL;
        if (task_cancelled(t)) begin_finish(as, t);
        else {
            t->wait_set = 0;
            int32_t rc = t->step(c, t, t->state);
            if (c->status != K_OK) kt_trap(c, KT_ERR_INVALID, 0, "async: step ended with an effect in flight");
            if (rc == K_OK) { t->step_done = 1; begin_finish(as, t); }
            else if (rc == K_YIELD) {
                if (t->wait_set && (t->wait_fd >= 0 || t->wait_deadline >= 0)) wait_link(as, t);
                else enqueue_ready(as, t);
            } else kt_trap(c, KT_ERR_INVALID, 0, "async: a step returns K_OK or K_YIELD");
        }
        if (t == end) break;
    }
}
/* Runs the scheduler until g (NULL: every root group) is quiescent. */
static void run_until(KtAsync *as, KtTaskGroup *g) {
    if (as->running) kt_trap(as->c, KT_ERR_INVALID, 0, "async: join or free of a live group inside a step");
    as->running = 1;
    for (;;) {
        sweep_waiting(as);
        int progressed = progress_finishing(as);
        if (g ? group_quiescent(g) : roots_quiescent(as)) break;
        if (as->rq_head) {
            run_round(as);
            if (as->waiting) poll_reactor(as, 0);
            continue;
        }
        if (as->waiting) { poll_reactor(as, next_timeout(as)); continue; }
        /* Nothing is ready or waiting: only finishing can still progress. */
        if (!progressed) kt_trap(as->c, KT_ERR_INVALID, 0, "async: no task can make progress");
    }
    as->running = 0;
}
int32_t kt_task_group_join(KtTaskGroup *g) {
    run_until(g->as, g);
    return group_cancelled(g) ? K_ABORT : K_OK;
}
static void group_unlink(KtTaskGroup *g) {
    KtTaskGroup **p = g->parent ? &g->parent->children : g->owner ? &g->owner->owned : &g->as->roots;
    while (*p && *p != g) p = &(*p)->sib;
    if (*p) *p = g->sib;
}
void kt_task_group_free(KtTaskGroup *g) {
    if (!group_quiescent(g)) {
        kt_task_group_cancel(g);
        run_until(g->as, g); /* traps when called inside a step */
    }
    group_unlink(g);
    group_destroy(g);
}
void kt_async_free(KtAsync *as) {
    if (!as) return;
    if (!roots_quiescent(as)) {
        for (KtTaskGroup *g = as->roots; g; g = g->sib) kt_task_group_cancel(g);
        run_until(as, NULL);
    }
    kt_resource_disarm(as->c, as->res);
    async_destroy(as);
}

/* ======================================================================
 * Work-stealing pool
 * ====================================================================== */

#define POOL_MAX_WORKERS 64u
#define CHUNKS_PER_WORKER 8u
#define DEQ_CAP 16u
#define DQ_EMPTY (-1)
#define DQ_RETRY (-2)
#define WORKER_STACK ((size_t)8 << 20)

/* A Chase-Lev deque of chunk indices. The submitter fills it while its
 * worker is idle (under the pool lock); during a job the owner pops at the
 * bottom and thieves steal at the top. All accesses are C11 atomics, with
 * seq_cst on the top/bottom handshake (no standalone fences). */
typedef struct {
    _Alignas(64) _Atomic int64_t top;
    _Alignas(64) _Atomic int64_t bottom;
    _Atomic int64_t buf[DEQ_CAP];
} Deque;
static int64_t dq_pop(Deque *d) {
    int64_t b = atomic_load_explicit(&d->bottom, memory_order_relaxed) - 1;
    atomic_store_explicit(&d->bottom, b, memory_order_seq_cst);
    int64_t t = atomic_load_explicit(&d->top, memory_order_seq_cst);
    if (t > b) { atomic_store_explicit(&d->bottom, b + 1, memory_order_relaxed); return DQ_EMPTY; }
    int64_t x = atomic_load_explicit(&d->buf[(uint64_t)b % DEQ_CAP], memory_order_relaxed);
    if (t == b) {
        if (!atomic_compare_exchange_strong_explicit(&d->top, &t, t + 1, memory_order_seq_cst, memory_order_relaxed))
            x = DQ_EMPTY;
        atomic_store_explicit(&d->bottom, b + 1, memory_order_relaxed);
    }
    return x;
}
static int64_t dq_steal(Deque *d) {
    int64_t t = atomic_load_explicit(&d->top, memory_order_seq_cst);
    int64_t b = atomic_load_explicit(&d->bottom, memory_order_seq_cst);
    if (t >= b) return DQ_EMPTY;
    int64_t x = atomic_load_explicit(&d->buf[(uint64_t)t % DEQ_CAP], memory_order_relaxed);
    if (!atomic_compare_exchange_strong_explicit(&d->top, &t, t + 1, memory_order_seq_cst, memory_order_relaxed))
        return DQ_RETRY;
    return x;
}

/* ---- Program globals lent to worker and isolate contexts ----------------
 * v0.6-rc2 (Fable H9). Generated code initializes the program's globals
 * once, on the main context. A context that runs Ker code for it on another
 * thread (a pool worker, an isolate) gets a copy of the slot array: every
 * slot borrows the submitter's reference, so the worker neither retains nor
 * releases it and never re-runs an initializer (which cost a full
 * initialization per worker per par_map call). Before any other thread can
 * see them, the values are marked shared on the submitter's thread
 * (globals_publish), so workers retain and release what they read from a
 * slot atomically. The submitter outlives every borrower (a par_map joins
 * its workers, an isolate is joined), and a borrower returns the array
 * unreleased (ctx_free_lent; a trap frees it unreleased as well). */
static int globals_publish(KtCtx *c) {
    if (!c->globals || !c->nglobals) return 0;
    for (size_t i = 0; i < c->nglobals; i++) {
        KtValue v = c->globals[i];
        if (v.tag == KT_REF && v.u.p && !kt_header_mark_shared(c, v.u.p)) return 0;
    }
    return 1;
}
/* A child context of parent on the calling thread; with lend, it borrows
 * parent's published globals (else it has none and initializes its own). */
static KtCtx *ctx_new_lent(const KtCtx *parent, int lend) {
    KtCtx *w = kt_ctx_new_child(parent);
    if (w && lend) {
        KtValue *g = malloc(parent->nglobals * sizeof *g);
        if (!g) { kt_ctx_free(w); return NULL; }
        memcpy(g, parent->globals, parent->nglobals * sizeof *g);
        w->globals = g; w->nglobals = parent->nglobals;
    }
    return w;
}
static void ctx_free_lent(KtCtx *w, int lend) {
    if (!w) return;
    if (lend) { free(w->globals); w->globals = NULL; w->nglobals = 0; } /* borrowed: not released */
    kt_ctx_free(w);
}

typedef struct { uint64_t tag, bits; KtXfer *x; } ParRes;
typedef struct {
    const KtCtx *parent; KtStorage *input; size_t n; uint16_t out_dtype;
    int lend;                       /* workers borrow parent's globals */
    KtParMapFn fn; KtHeader *env; void *aux;
    size_t nchunks, csize;
    ParRes *res;
    void *tmp;                      /* collection scratch */
    Packer check;                   /* sequential runs: Send check of the results */
    _Atomic size_t stop;            /* exclusive upper bound on work still needed */
    uint32_t trap_code, trap_span;  /* trap record protected by pool->mu */
    char trap_msg[160];
    _Atomic uint64_t steals;
    _Atomic unsigned used;
} ParJob;
typedef struct KtWorker {
    Deque dq;
    KtPool *pool;
    unsigned id;
    pthread_t th;
} KtWorker;
struct KtPool {
    unsigned n;
    KtWorker *w;
    pthread_mutex_t mu, submit;
    pthread_cond_t work_cv, done_cv;
    uint64_t seq;
    ParJob *job;
    unsigned active;
    int shutdown;
    KtPoolStats last;
};
static _Thread_local KtWorker *tl_worker;

static KtValue in_elem(const KtStorage *s, size_t i) {
    switch (s->dtype) {
    case KT_DTYPE_I64: return kt_int(((const int64_t *)s->data)[i]);
    case KT_DTYPE_F64: return kt_float(((const double *)s->data)[i]);
    default: return ((const KtValue *)s->data)[i];
    }
}
static size_t in_len(const KtStorage *s) {
    return (size_t)(s->bytes / (s->dtype == KT_DTYPE_VAL ? sizeof(KtValue) : 8u));
}
/* Checks a result against the output type; traps c (dropping r) if wrong. */
static void check_result(KtCtx *c, uint16_t out_dtype, KtValue r) {
    if ((out_dtype == KT_DTYPE_I64 && r.tag != KT_INT) || (out_dtype == KT_DTYPE_F64 && r.tag != KT_FLOAT)) {
        kt_value_drop(c, r);
        kt_trap(c, KT_ERR_INVALID, 0, out_dtype == KT_DTYPE_I64 ? "par_map: a result is not an Int"
                                                                  : "par_map: a result is not a Float");
    }
}
typedef struct { ParJob *job; size_t lo, index; } ChunkArgs;
static void chunk_entry(KtCtx *w, void *arg) {
    ChunkArgs *a = arg; ParJob *j = a->job;
    size_t hi = a->lo + j->csize;
    if (hi > j->n) hi = j->n;
    for (size_t i = a->lo; i < hi; i++) {
        if (i >= atomic_load_explicit(&j->stop, memory_order_relaxed)) return;
        a->index = i; /* survives a trap back to kt_ctx_run */
        KtValue r = j->fn(w, in_elem(j->input, i), j->env, j->aux);
        if (w->status != K_OK) kt_trap(w, KT_ERR_INVALID, 0, "par_map: body ended with an effect in flight");
        check_result(w, j->out_dtype, r);
        ParRes *o = &j->res[i];
        o->tag = r.tag;
        if (r.tag == KT_REF && is_heap(r.u.p)) {
            uint32_t e = kt_xfer_pack(w, r, &o->x);
            kt_value_drop(w, r);
            if (e) kt_trap(w, e, 0, "par_map: a result cannot cross threads");
        } else {
            memcpy(&o->bits, &r.u, sizeof o->bits);
        }
    }
}
/* Only failures take the lock. Workers read just the cutoff; the submitter
 * reads the whole record after joining them under this same mutex. A worker
 * setup failure (SIZE_MAX) has no input index and stops the entire job. */
static void job_fail(KtPool *p, size_t index, uint32_t code, uint32_t span, const char *msg) {
    pthread_mutex_lock(&p->mu);
    ParJob *j = p->job;
    if (index == SIZE_MAX || index < atomic_load_explicit(&j->stop, memory_order_relaxed)) {
        j->trap_code = code ? code : KT_ERR_INVALID;
        j->trap_span = span;
        copy_msg(j->trap_msg, sizeof j->trap_msg, msg);
        atomic_store_explicit(&j->stop, index == SIZE_MAX ? 0 : index, memory_order_relaxed);
    }
    pthread_mutex_unlock(&p->mu);
}
static void run_job(KtWorker *me, ParJob *j) {
    KtPool *p = me->pool;
    KtCtx *w = NULL;
    unsigned used = 0;
    uint64_t steals = 0;
    for (;;) {
        size_t stop = atomic_load_explicit(&j->stop, memory_order_relaxed);
        if (!stop) break;
        int64_t ch = dq_pop(&me->dq);
        if (ch < 0) {
            for (unsigned k = 1; k < p->n && ch < 0; k++) {
                Deque *v = &p->w[(me->id + k) % p->n].dq;
                int64_t s;
                while ((s = dq_steal(v)) == DQ_RETRY) {}
                if (s >= 0) { ch = s; ++steals; }
            }
            if (ch < 0) break; /* every deque is empty: no work is left to take */
        }
        size_t lo = (size_t)ch * j->csize;
        if (lo >= stop) continue; /* earlier chunks may still be queued */
        if (!w) {
            w = ctx_new_lent(j->parent, j->lend);
            if (!w) { job_fail(p, SIZE_MAX, KT_ERR_OOM, 0, "par_map: worker context allocation"); break; }
            used = 1;
        }
        ChunkArgs a = { j, lo, SIZE_MAX };
        int32_t st = kt_ctx_run(w, chunk_entry, &a);
        if (st != K_OK) {
            uint32_t code = 0, span = 0; const char *msg = NULL;
            (void)kt_ctx_error(w, &code, &span, &msg);
            job_fail(p, a.index, code, span, msg);
            /* This context is poisoned. Keep taking earlier chunks with
             * a fresh one, even if we are the pool's only worker. */
            ctx_free_lent(w, j->lend); w = NULL;
        }
    }
    if (w) ctx_free_lent(w, j->lend);
    if (used) atomic_fetch_add_explicit(&j->used, used, memory_order_relaxed);
    atomic_fetch_add_explicit(&j->steals, steals, memory_order_relaxed);
}
static void *worker_main(void *arg) {
    KtWorker *me = arg; KtPool *p = me->pool;
    tl_worker = me;
    uint64_t seen = 0;
    pthread_mutex_lock(&p->mu);
    for (;;) {
        while (!p->shutdown && p->seq == seen) pthread_cond_wait(&p->work_cv, &p->mu);
        if (p->shutdown) break;
        seen = p->seq;
        ParJob *j = p->job;
        pthread_mutex_unlock(&p->mu);
        run_job(me, j);
        pthread_mutex_lock(&p->mu);
        if (--p->active == 0) pthread_cond_signal(&p->done_cv);
    }
    pthread_mutex_unlock(&p->mu);
    return NULL;
}

/* Optional KER_THREADS env override for kt_pool_new(0U): valid integer clamped
 * to 1..=POOL_MAX_WORKERS; empty or non-integer values fall back to online cores. */
static unsigned pool_env_threads(void) {
    const char *s = getenv("KER_THREADS");
    if (!s) return 0u;
    while (*s == ' ' || *s == '\t') s++;
    if (!*s) return 0u;
    errno = 0;
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (end == s) return 0u;
    while (*end == ' ' || *end == '\t') end++;
    if (*end != '\0') return 0u;
    if (errno == ERANGE) return v > 0 ? POOL_MAX_WORKERS : 1u;
    if (v < 1) return 1u;
    if ((unsigned long)v > POOL_MAX_WORKERS) return POOL_MAX_WORKERS;
    return (unsigned)v;
}

static size_t align_worker_stack(size_t stack) {
    if (stack < ((size_t)256 << 10)) stack = (size_t)256 << 10;
    long ps = sysconf(_SC_PAGESIZE);
    size_t align = (ps > 0 && (size_t)ps > 65536u) ? (size_t)ps : 65536u;
    size_t rem = stack % align;
    if (rem && stack <= SIZE_MAX - (align - rem)) stack += align - rem;
    return stack;
}

KtPool *kt_pool_new_stack(unsigned n, size_t stack_bytes) {
    if (!n) {
        n = pool_env_threads();
        if (!n) { long k = sysconf(_SC_NPROCESSORS_ONLN); n = k > 0 ? (unsigned)k : 1u; }
    }
    if (n > POOL_MAX_WORKERS) n = POOL_MAX_WORKERS;
    KtPool *p = calloc(1, sizeof *p);
    if (!p) return NULL;
    p->w = aligned_alloc(_Alignof(KtWorker), n * sizeof(KtWorker));
    if (!p->w) { free(p); return NULL; }
    memset(p->w, 0, n * sizeof(KtWorker));
    p->n = n;
    pthread_mutex_init(&p->mu, NULL); pthread_mutex_init(&p->submit, NULL);
    pthread_cond_init(&p->work_cv, NULL); pthread_cond_init(&p->done_cv, NULL);
    pthread_attr_t at;
    pthread_attr_init(&at);
    size_t stack = align_worker_stack(stack_bytes ? stack_bytes : WORKER_STACK);
    pthread_attr_setstacksize(&at, stack);
    unsigned started = 0;
    for (unsigned i = 0; i < n; i++) {
        KtWorker *w = &p->w[i];
        w->pool = p; w->id = i;
        atomic_init(&w->dq.top, 0); atomic_init(&w->dq.bottom, 0);
        for (unsigned k = 0; k < DEQ_CAP; k++) atomic_init(&w->dq.buf[k], 0);
    }
    for (; started < n; started++)
        if (pthread_create(&p->w[started].th, &at, worker_main, &p->w[started]) != 0) break;
    pthread_attr_destroy(&at);
    if (started < n) {
        pthread_mutex_lock(&p->mu); p->shutdown = 1; pthread_cond_broadcast(&p->work_cv); pthread_mutex_unlock(&p->mu);
        for (unsigned i = 0; i < started; i++) pthread_join(p->w[i].th, NULL);
        pthread_mutex_destroy(&p->mu); pthread_mutex_destroy(&p->submit);
        pthread_cond_destroy(&p->work_cv); pthread_cond_destroy(&p->done_cv);
        free(p->w); free(p);
        return NULL;
    }
    return p;
}
KtPool *kt_pool_new(unsigned n) {
    return kt_pool_new_stack(n, WORKER_STACK);
}
void kt_pool_free(KtPool *p) {
    if (!p) return;
    pthread_mutex_lock(&p->mu); p->shutdown = 1; pthread_cond_broadcast(&p->work_cv); pthread_mutex_unlock(&p->mu);
    for (unsigned i = 0; i < p->n; i++) pthread_join(p->w[i].th, NULL);
    pthread_mutex_destroy(&p->mu); pthread_mutex_destroy(&p->submit);
    pthread_cond_destroy(&p->work_cv); pthread_cond_destroy(&p->done_cv);
    free(p->w); free(p);
}
unsigned kt_pool_workers(const KtPool *p) { return p ? p->n : 0; }
KtPoolStats kt_pool_last_stats(KtPool *p) {
    pthread_mutex_lock(&p->mu);
    KtPoolStats s = p->last;
    pthread_mutex_unlock(&p->mu);
    return s;
}

static void job_unborrow(ParJob *j) {
    if (j->input && is_heap(&j->input->h)) kt_storage_unborrow(j->input);
    j->input = NULL;
}
static void job_release(void *arg) {
    ParJob *j = arg;
    if (!j) return;
    job_unborrow(j); /* a sequential callback may have trapped on borrowed input */
    if (j->res) for (size_t i = 0; i < j->n; i++) kt_xfer_free(j->res[i].x);
    free(j->check.map.keys); free(j->check.map.vals); free(j->check.stack);
    free(j->res); free(j->tmp); free(j);
}
/* Builds the output storage from n owned results in vals (refs are
 * released afterwards); traps c on a type mismatch. */
static KtStorage *build_output(KtCtx *c, uint16_t out_dtype, KtValue *vals, size_t n, void *scratch) {
    if (out_dtype == KT_DTYPE_VAL) {
        KtStorage *out = kt_array_new_val(c, vals, n);
        for (size_t i = 0; i < n; i++) { KtValue v = vals[i]; vals[i] = kt_unit(); kt_value_drop(c, v); }
        return out;
    }
    for (size_t i = 0; i < n; i++) check_result(c, out_dtype, vals[i]);
    if (out_dtype == KT_DTYPE_I64) {
        int64_t *a = scratch;
        for (size_t i = 0; i < n; i++) a[i] = vals[i].u.i;
        return kt_array_new_i64(c, a, n);
    }
    double *a = scratch;
    for (size_t i = 0; i < n; i++) a[i] = vals[i].u.f;
    return kt_array_new_f64(c, a, n);
}
/* tmp holds n KtValues and then n 8-byte slots for the I64/F64 output. */
static void *alloc_tmp(size_t n) {
    if (n > SIZE_MAX / (sizeof(KtValue) + 8)) return NULL;
    return calloc(n ? n : 1, sizeof(KtValue) + 8);
}
static KtStorage *par_map_seq(KtCtx *c, KtStorage *input, KtParMapFn fn, KtHeader *env, void *aux, uint16_t out_dtype, int check_send) {
    size_t n = in_len(input);
    KtResource *res = kt_resource_reserve(c);
    ParJob *j = calloc(1, sizeof *j);
    if (j) j->tmp = alloc_tmp(n);
    if (!j || !j->tmp) { job_release(j); kt_resource_disarm(c, res); kt_trap(c, KT_ERR_OOM, 0, "par_map: scratch allocation"); }
    kt_resource_arm(c, res, job_release, j);
    j->input = input;
    j->check.src = c;
    if (is_heap(&input->h)) kt_storage_borrow(input);
    KtValue *vals = j->tmp;
    for (size_t i = 0; i < n; i++) {
        KtValue r = fn(c, in_elem(input, i), env, aux);
        if (c->status != K_OK) kt_trap(c, KT_ERR_INVALID, 0, "par_map: body ended with an effect in flight");
        check_result(c, out_dtype, r);
        if (check_send && r.tag == KT_REF && is_heap(r.u.p)) {
            uint32_t e = xfer_check(&j->check, r);
            if (e) {
                kt_value_drop(c, r);
                kt_trap(c, e, 0, "par_map: a result cannot cross threads");
            }
        }
        vals[i] = r;
    }
    job_unborrow(j);
    KtStorage *out = build_output(c, out_dtype, vals, n, (KtValue *)j->tmp + n);
    kt_resource_disarm(c, res);
    job_release(j);
    return out;
}

KtStorage *kt_par_map(KtCtx *c, KtPool *pool, KtStorage *input, KtParMapFn fn,
                      KtHeader *env, void *aux, uint16_t out_dtype, int check_send) {
    if (!input || !fn || (input->dtype != KT_DTYPE_I64 && input->dtype != KT_DTYPE_F64 && input->dtype != KT_DTYPE_VAL) ||
        (out_dtype != KT_DTYPE_I64 && out_dtype != KT_DTYPE_F64 && out_dtype != KT_DTYPE_VAL) || !storage_ok(input))
        kt_trap(c, KT_ERR_INVALID, 0, "par_map: arguments");
    size_t n = in_len(input);
    if (n == 0) return par_map_seq(c, input, fn, env, aux, out_dtype, check_send);
    /* Publish the inputs (and the globals workers borrow) as shared before
     * any worker can see them, and check Send even on sequential fallbacks
     * (!pool or nested worker) so the result never depends on the schedule. */
    if (!kt_header_mark_shared(c, &input->h) || (env && !kt_header_mark_shared(c, env)))
        kt_trap(c, KT_ERR_THREAD, 0, "par_map: a continuation cannot cross threads (nor can a device tensor or foreign handle)");
    if (!pool || tl_worker) return par_map_seq(c, input, fn, env, aux, out_dtype, check_send);
    int lend = globals_publish(c);
    /* One job at a time per pool. When the pool is busy, this map runs
     * sequentially on c (Fable H1): it may be an isolate that a worker of
     * the running job spawned, and waiting for the job would wait for this
     * very isolate (a deadlock). The result is the same either way. */
    KtResource *res = kt_resource_reserve(c); /* may trap: before taking the lock */
    if (pthread_mutex_trylock(&pool->submit) != 0) {
        kt_resource_disarm(c, res);
        return par_map_seq(c, input, fn, env, aux, out_dtype, check_send);
    }
    ParJob *j = calloc(1, sizeof *j);
    if (j) j->res = calloc(n, sizeof *j->res);
    if (!j || !j->res) {
        job_release(j); kt_resource_disarm(c, res);
        pthread_mutex_unlock(&pool->submit);
        kt_trap(c, KT_ERR_OOM, 0, "par_map: job allocation");
    }
    kt_resource_arm(c, res, job_release, j);
    j->parent = c; j->input = input; j->n = n; j->out_dtype = out_dtype; j->lend = lend;
    j->fn = fn; j->env = env; j->aux = aux;
    atomic_init(&j->stop, n);
    atomic_init(&j->steals, 0u); atomic_init(&j->used, 0u);
    size_t nchunks = (size_t)pool->n * CHUNKS_PER_WORKER;
    if (nchunks > n) nchunks = n;
    j->csize = (n + nchunks - 1) / nchunks;
    j->nchunks = (n + j->csize - 1) / j->csize;
    if (is_heap(&input->h)) kt_storage_borrow(input);

    pthread_mutex_lock(&pool->mu);
    /* Deal contiguous runs of chunks; the workers are idle (active == 0). */
    for (unsigned k = 0; k < pool->n; k++) {
        Deque *d = &pool->w[k].dq;
        size_t lo = j->nchunks * k / pool->n, hi = j->nchunks * (k + 1) / pool->n;
        for (size_t i = lo; i < hi; i++) atomic_store_explicit(&d->buf[i - lo], (int64_t)i, memory_order_relaxed);
        atomic_store_explicit(&d->top, 0, memory_order_relaxed);
        atomic_store_explicit(&d->bottom, (int64_t)(hi - lo), memory_order_relaxed);
    }
    pool->job = j; ++pool->seq; pool->active = pool->n;
    pthread_cond_broadcast(&pool->work_cv);
    while (pool->active) pthread_cond_wait(&pool->done_cv, &pool->mu);
    pool->job = NULL;
    pool->last.items = n; pool->last.chunks = j->nchunks;
    pool->last.steals = atomic_load_explicit(&j->steals, memory_order_relaxed);
    pool->last.workers_used = atomic_load_explicit(&j->used, memory_order_relaxed);
    pthread_mutex_unlock(&pool->mu);
    pthread_mutex_unlock(&pool->submit);
    job_unborrow(j);

    uint32_t code = j->trap_code;
    if (code) {
        /* The trap message must outlive the job (a trap keeps it). */
        static _Thread_local char msg[160];
        copy_msg(msg, sizeof msg, j->trap_msg);
        uint32_t span = j->trap_span;
        kt_resource_disarm(c, res); job_release(j);
        kt_trap(c, code, span, msg);
    }
    j->tmp = alloc_tmp(n);
    if (!j->tmp) kt_trap(c, KT_ERR_OOM, 0, "par_map: result allocation"); /* the resource frees j */
    KtValue *vals = j->tmp;
    for (size_t i = 0; i < n; i++) {
        ParRes *o = &j->res[i];
        if (o->x) vals[i] = kt_xfer_unpack(c, o->x);
        else { vals[i].tag = o->tag; memcpy(&vals[i].u, &o->bits, sizeof o->bits); }
    }
    KtStorage *out = build_output(c, out_dtype, vals, n, (KtValue *)j->tmp + n);
    kt_resource_disarm(c, res);
    job_release(j);
    return out;
}

/* ======================================================================
 * Supervised isolates
 * ====================================================================== */

typedef struct {
    const KtCtx *parent; KtIsolateFn fn; void *aux; KtXfer *in, *out;
    size_t memory_limit;
    int lend;                       /* the child borrows parent's globals */
    int32_t status; uint32_t err, span; char msg[160];
} IsoJob;
static void iso_entry(KtCtx *ch, void *arg) {
    IsoJob *j = arg;
    KtValue in = kt_xfer_unpack(ch, j->in);
    KtValue r = j->fn(ch, in, j->aux);
    if (ch->status != K_OK) kt_trap(ch, KT_ERR_INVALID, 0, "isolate: body ended with an effect in flight");
    KtXfer *x = NULL;
    uint32_t e = kt_xfer_pack(ch, r, &x);
    kt_value_drop(ch, r);
    if (e) kt_trap(ch, e, 0, "isolate: the result cannot cross the isolate boundary");
    j->out = x;
}
static void *iso_main(void *arg) {
    IsoJob *j = arg;
    KtCtx *ch = ctx_new_lent(j->parent, j->lend);
    if (!ch) {
        j->status = KT_ISO_TRAPPED; j->err = KT_ERR_OOM;
        copy_msg(j->msg, sizeof j->msg, "isolate: context allocation");
        return NULL;
    }
    if (j->memory_limit) kt_ctx_set_memory_limit(ch, j->memory_limit);
    if (kt_ctx_run(ch, iso_entry, j) == K_OK) j->status = KT_ISO_OK;
    else {
        uint32_t code = 0, span = 0; const char *msg = NULL;
        (void)kt_ctx_error(ch, &code, &span, &msg);
        j->status = KT_ISO_TRAPPED; j->err = code ? code : KT_ERR_INVALID; j->span = span;
        copy_msg(j->msg, sizeof j->msg, msg); /* on this thread: msg may be thread-local */
        kt_xfer_free(j->out); j->out = NULL;
    }
    ctx_free_lent(ch, j->lend); /* the child's heap (all of it, after a trap) goes here */
    return NULL;
}
static void xfer_release(void *p) { kt_xfer_free(p); }
static int32_t iso_fail(KtIsolateResult *out, uint32_t err, const char *msg) {
    out->status = KT_ISO_TRAPPED; out->err = err; out->span = 0;
    copy_msg(out->msg, sizeof out->msg, msg);
    return KT_ISO_TRAPPED;
}
int32_t kt_isolate_run(KtCtx *parent, KtIsolateFn fn, KtValue input, void *aux,
                       const KtIsolateOpts *opts, KtIsolateResult *out) {
    memset(out, 0, sizeof *out);
    out->value = kt_unit();
    if (!fn) return iso_fail(out, KT_ERR_INVALID, "isolate: no body");
    KtResource *res = kt_resource_reserve(parent);
    IsoJob j;
    memset(&j, 0, sizeof j);
    j.parent = parent; j.fn = fn; j.aux = aux;
    j.memory_limit = opts ? opts->memory_limit : 0;
    j.lend = globals_publish(parent); /* before the thread exists */
    uint32_t e = kt_xfer_pack(parent, input, &j.in);
    if (e) { kt_resource_disarm(parent, res); return iso_fail(out, e, "isolate: the input cannot cross the isolate boundary"); }
    size_t stack;
    if (opts && opts->stack_bytes) {
        stack = align_worker_stack(opts->stack_bytes);
    } else {
        size_t need = parent->stack_want_margin > parent->stack_min_margin
            ? parent->stack_want_margin : parent->stack_min_margin;
        size_t extra = need <= SIZE_MAX / 2u ? need * 2u : SIZE_MAX;
        stack = WORKER_STACK;
        if (extra > 0 && stack <= SIZE_MAX - extra) stack += extra;
        stack = align_worker_stack(stack);
    }
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setstacksize(&at, stack);
    pthread_t th;
    int rc = pthread_create(&th, &at, iso_main, &j);
    pthread_attr_destroy(&at);
    if (rc != 0) {
        kt_xfer_free(j.in); kt_resource_disarm(parent, res);
        return iso_fail(out, KT_ERR_THREAD, "isolate: thread spawn failed");
    }
    pthread_join(th, NULL);
    kt_xfer_free(j.in);
    out->status = j.status; out->err = j.err; out->span = j.span;
    memcpy(out->msg, j.msg, sizeof out->msg);
    if (j.status != KT_ISO_OK) { kt_resource_disarm(parent, res); return out->status; }
    kt_resource_arm(parent, res, xfer_release, j.out); /* a trap while copying frees it */
    out->value = kt_xfer_unpack(parent, j.out);
    kt_resource_disarm(parent, res);
    kt_xfer_free(j.out);
    return KT_ISO_OK;
}
