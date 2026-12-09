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
#include "rt_rcu.h"
#include "rt_async.h"
#include <stdlib.h>
#include <string.h>

typedef struct Snap Snap;
struct Snap {
    KtCtx *heap;          /* this snapshot's own heap */
    KtValue root;         /* shared (rc < 0) in heap */
    uint64_t version, retired_at;
    Snap *next;           /* retired list */
};
struct KtRcuReader {
    _Atomic uint64_t announce; /* 0 = not reading; (epoch << 1) | 1 while reading */
    KtRcuCell *cell;
    KtRcuReader *next;
    Snap *pinned;               /* the reader thread's own */
    int in_use;                 /* under cell->mu */
};
struct KtRcuCell {
    _Atomic(Snap *) cur;
    _Atomic uint64_t epoch;
    pthread_mutex_t mu;         /* writers, reader registration, reclamation */
    KtRcuReader *readers;
    Snap *retired;
    size_t nretired;
    uint64_t version;
};

typedef struct { KtXfer *x; KtValue root; } MakeArgs;
static void make_entry(KtCtx *h, void *arg) {
    MakeArgs *a = arg;
    a->root = kt_xfer_unpack(h, a->x);
    (void)kt_value_mark_shared(h, a->root); /* kt_xfer carries no continuation */
}
/* A snapshot of v (borrowed from src, a context of this thread). */
static int snap_make(KtCtx *src, KtValue v, Snap **out) {
    *out = NULL;
    KtXfer *x = NULL;
    uint32_t e = kt_xfer_pack(src, v, &x);
    if (e) return e == KT_ERR_OOM ? KT_RCU_E_NOMEM : KT_RCU_E_TRANSFER;
    Snap *s = calloc(1, sizeof *s);
    KtCtx *h = s ? kt_ctx_new_child(src) : NULL;
    if (!h) { free(s); kt_xfer_free(x); return KT_RCU_E_NOMEM; }
    MakeArgs a = { x, kt_unit() };
    int32_t st = kt_ctx_run(h, make_entry, &a);
    kt_xfer_free(x);
    if (st != K_OK) { kt_ctx_free(h); free(s); return KT_RCU_E_TRAPPED; }
    s->heap = h; s->root = a.root;
    *out = s;
    return KT_RCU_OK;
}
/* Frees a snapshot no reader can reach, possibly made on another thread. */
static void snap_free(Snap *s) {
    if (!s) return;
    kt_ctx_adopt(s->heap);
    kt_ctx_free(s->heap); /* the whole heap at once; no per-node release */
    free(s);
}

KtRcuCell *kt_rcu_cell_new(KtCtx *c, KtValue initial, int *err) {
    Snap *s;
    int e = snap_make(c, initial, &s);
    KtRcuCell *cell = e ? NULL : calloc(1, sizeof *cell);
    if (!cell) { snap_free(s); if (err) *err = e ? e : KT_RCU_E_NOMEM; return NULL; }
    if (pthread_mutex_init(&cell->mu, NULL) != 0) { snap_free(s); free(cell); if (err) *err = KT_RCU_E_NOMEM; return NULL; }
    s->version = cell->version = 1;
    atomic_init(&cell->cur, s);
    atomic_init(&cell->epoch, 0u);
    if (err) *err = KT_RCU_OK;
    return cell;
}

/* Frees every retired snapshot replaced before all active readers announced
 * their epochs. A reader announcing e loaded the epoch after every swap that
 * retired a snapshot at an epoch below e, so it cannot hold one. */
static void reclaim_locked(KtRcuCell *cell) {
    uint64_t min = UINT64_MAX;
    for (KtRcuReader *r = cell->readers; r; r = r->next) {
        uint64_t a = atomic_load_explicit(&r->announce, memory_order_seq_cst);
        if ((a & 1u) && (a >> 1) < min) min = a >> 1;
    }
    Snap **pp = &cell->retired;
    while (*pp) {
        Snap *s = *pp;
        if (s->retired_at < min) { *pp = s->next; --cell->nretired; snap_free(s); }
        else pp = &s->next;
    }
}
/* Publishes s (under cell->mu) and retires the snapshot it replaces. When
 * out is not NULL, the displaced snapshot is packed into *out first, while
 * the lock still makes it the current one: 0, or a KT_ERR_* code with the
 * cell unchanged. */
static uint32_t swap_locked(KtRcuCell *cell, Snap *s, KtXfer **out) {
    if (out) {
        /* Writers serialize on mu, so cur cannot change before the
         * exchange below: the value packed is the one displaced. */
        Snap *cur = atomic_load_explicit(&cell->cur, memory_order_seq_cst);
        uint32_t e = kt_xfer_pack(cur->heap, cur->root, out); /* reads only the heap's image */
        if (e) return e;
    }
    s->version = ++cell->version;
    Snap *old = atomic_exchange_explicit(&cell->cur, s, memory_order_seq_cst);
    old->retired_at = atomic_fetch_add_explicit(&cell->epoch, 1u, memory_order_seq_cst);
    old->next = cell->retired; cell->retired = old; ++cell->nretired;
    reclaim_locked(cell);
    return 0;
}
int kt_rcu_swap(KtRcuCell *cell, KtCtx *writer, KtValue v) {
    Snap *s;
    int e = snap_make(writer, v, &s);
    if (e) return e;
    pthread_mutex_lock(&cell->mu);
    (void)swap_locked(cell, s, NULL);
    pthread_mutex_unlock(&cell->mu);
    return KT_RCU_OK;
}
static void xfer_release(void *p);
int kt_rcu_swap_copy(KtRcuCell *cell, KtCtx *writer, KtValue v, KtValue *old) {
    *old = kt_unit();
    Snap *s;
    int e = snap_make(writer, v, &s);
    if (e) return e;
    KtXfer *x = NULL;
    pthread_mutex_lock(&cell->mu);
    uint32_t pe = swap_locked(cell, s, &x);
    pthread_mutex_unlock(&cell->mu);
    if (pe) {
        snap_free(s); /* never published */
        return pe == KT_ERR_OOM ? KT_RCU_E_NOMEM : KT_RCU_E_TRANSFER;
    }
    /* The message is self-contained: the displaced snapshot may already be
     * reclaimed. Unpacking traps writer only on OOM; the resource frees x. */
    KtResource *res = kt_resource_reserve(writer);
    kt_resource_arm(writer, res, xfer_release, x);
    *old = kt_xfer_unpack(writer, x);
    kt_resource_disarm(writer, res);
    kt_xfer_free(x);
    return KT_RCU_OK;
}

KtRcuReader *kt_rcu_reader_new(KtRcuCell *cell) {
    pthread_mutex_lock(&cell->mu);
    KtRcuReader *r = cell->readers;
    while (r && r->in_use) r = r->next;
    if (!r) {
        r = calloc(1, sizeof *r);
        if (r) {
            atomic_init(&r->announce, 0u);
            r->cell = cell; r->next = cell->readers; cell->readers = r;
        }
    }
    if (r) { r->in_use = 1; r->pinned = NULL; }
    pthread_mutex_unlock(&cell->mu);
    return r;
}
void kt_rcu_reader_free(KtRcuReader *r) {
    if (!r) return;
    kt_rcu_read_end(r);
    pthread_mutex_lock(&r->cell->mu);
    r->in_use = 0;
    pthread_mutex_unlock(&r->cell->mu);
}
KtValue kt_rcu_read(KtRcuReader *r) {
    KtRcuCell *cell = r->cell;
    uint64_t e = atomic_load_explicit(&cell->epoch, memory_order_seq_cst);
    atomic_store_explicit(&r->announce, (e << 1) | 1u, memory_order_seq_cst);
    Snap *s = atomic_load_explicit(&cell->cur, memory_order_seq_cst);
    r->pinned = s;
    return s->root;
}
uint64_t kt_rcu_read_version(const KtRcuReader *r) { return r->pinned ? r->pinned->version : 0; }
void kt_rcu_read_end(KtRcuReader *r) {
    r->pinned = NULL;
    atomic_store_explicit(&r->announce, 0u, memory_order_release);
}
static void xfer_release(void *p) { kt_xfer_free(p); }
KtValue kt_rcu_read_copy(KtRcuReader *r, KtCtx *dst) {
    KtResource *res = kt_resource_reserve(dst);
    KtValue v = kt_rcu_read(r);
    KtXfer *x = NULL;
    uint32_t e = kt_xfer_pack(r->pinned->heap, v, &x); /* reads only the heap's image */
    kt_rcu_read_end(r);
    if (e) { kt_resource_disarm(dst, res); kt_trap(dst, e, 0, "rcu: snapshot copy failed"); }
    kt_resource_arm(dst, res, xfer_release, x);
    KtValue out = kt_xfer_unpack(dst, x);
    kt_resource_disarm(dst, res);
    kt_xfer_free(x);
    return out;
}
size_t kt_rcu_retired_count(KtRcuCell *cell) {
    pthread_mutex_lock(&cell->mu);
    size_t n = cell->nretired;
    pthread_mutex_unlock(&cell->mu);
    return n;
}
void kt_rcu_free(KtRcuCell *cell) {
    if (!cell) return;
    snap_free(atomic_load_explicit(&cell->cur, memory_order_acquire));
    while (cell->retired) { Snap *s = cell->retired; cell->retired = s->next; snap_free(s); }
    while (cell->readers) { KtRcuReader *r = cell->readers; cell->readers = r->next; free(r); }
    pthread_mutex_destroy(&cell->mu);
    free(cell);
}
