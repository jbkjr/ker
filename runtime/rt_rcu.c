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
    uint64_t version;
    int keep; /* reclamation scratch, under cell->mu */
    KtSharedOwner **edges; /* borrowed from the boxes in heap */
    size_t nedges, bytes;
    Snap *next;           /* retired list */
};
struct KtRcuReader {
    _Atomic(Snap *) announce; /* NULL, &acquiring, or the exact pinned snapshot */
    KtRcuCell *cell;
    KtRcuReader *next;
    Snap *pinned;               /* the reader thread's own */
    int in_use;                 /* under cell->mu */
};
struct KtRcuCell {
    KtSharedOwner owner; /* must be first */
    KtRcuCell *pending, *visited; /* scratch under graph_mu */
    int seen;
    Snap *links; /* current snapshot if it has edges, protected by graph_mu */
    _Atomic(Snap *) cur;
    pthread_mutex_t mu;         /* writers, reader registration, reclamation */
    KtRcuReader *readers;
    Snap *retired;
    size_t nretired;
    uint64_t version;
};

static void cell_destroy(KtSharedOwner *);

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
    KtSharedOwner *const *edges;
    s->nedges = kt_xfer_owners(x, &edges);
    if (s->nedges) {
        s->edges = malloc(s->nedges * sizeof *edges);
        if (!s->edges) { kt_ctx_free(h); free(s); kt_xfer_free(x); return KT_RCU_E_NOMEM; }
        memcpy(s->edges, edges, s->nedges * sizeof *edges);
    }
    MakeArgs a = { x, kt_unit() };
    int32_t st = kt_ctx_run(h, make_entry, &a);
    kt_xfer_free(x);
    if (st != K_OK) { kt_ctx_free(h); free(s->edges); free(s); return KT_RCU_E_TRAPPED; }
    s->bytes = sizeof *s + s->nedges * sizeof *s->edges + kt_stats(h).live_bytes;
    kt_shared_account(0, (int64_t)s->bytes);
    s->heap = h; s->root = a.root;
    *out = s;
    return KT_RCU_OK;
}
/* Frees a snapshot no reader can reach, possibly made on another thread. */
static void snap_free(Snap *s) {
    if (!s) return;
    kt_shared_account(0, -(int64_t)s->bytes);
    free(s->edges);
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
    atomic_init(&cell->owner.refs, 1);
    cell->owner.destroy = cell_destroy;
    kt_shared_account(1, 0);
    s->version = cell->version = 1;
    atomic_init(&cell->cur, s);
    if (s->nedges) cell->links = s;
    if (err) *err = KT_RCU_OK;
    return cell;
}

KtStorage *kt_rcu_handle_new(KtCtx *c, KtValue initial) {
    KtSharedBox *b = kt_shared_reserve(c);
    int err;
    KtRcuCell *cell = kt_rcu_cell_new(c, initial, &err);
    if (!cell) kt_trap(c, err == KT_RCU_E_TRANSFER ? KT_ERR_THREAD : KT_ERR_OOM, 0, "shared::new: the value cannot be shared");
    kt_shared_bind(c, b, &cell->owner);
    return &b->storage;
}
KtRcuCell *kt_rcu_handle_cell(KtCtx *c, const KtStorage *s) {
    if (!s || !(s->flags & KT_STORAGE_SHARED))
        kt_trap(c, KT_ERR_INVALID, 0, "shared: not a cell handle");
    return (KtRcuCell *)((const KtSharedBox *)s)->owner;
}

/* A reader publishes &acquiring before loading cur, then publishes the
 * exact pointer. After exchanging cur a writer that misses both stores
 * precedes the reader's load in the seq_cst order: that reader cannot see
 * any retired snapshot. Defer a scan during acquisition. Once a reader
 * has pinned a value it no longer holds up every subsequent retirement. */
static Snap acquiring;
static void reclaim_locked(KtRcuCell *cell) {
    for (Snap *s = cell->retired; s; s = s->next) s->keep = 0;
    for (KtRcuReader *r = cell->readers; r; r = r->next) {
        Snap *pin = atomic_load_explicit(&r->announce, memory_order_seq_cst);
        if (pin == &acquiring) return;
        if (pin) pin->keep = 1;
    }
    Snap **pp = &cell->retired;
    while (*pp) {
        Snap *s = *pp;
        if (!s->keep) { *pp = s->next; --cell->nretired; snap_free(s); }
        else pp = &s->next;
    }
}
/* Shared values can themselves contain handles. Serialize the graph
 * check with publication, so even racing A -> B and B -> A cannot create
 * an uncollectable cycle. Current snapshots own the traversed cells.
 * No allocations or cell lock acquisition while holding this mutex. */
static pthread_mutex_t graph_mu = PTHREAD_MUTEX_INITIALIZER;
static int reaches(Snap *s, KtRcuCell *target) {
    KtRcuCell *pending = NULL, *visited = NULL;
    int found = 0;
    for (;;) {
        for (size_t i = 0; i < s->nedges; ++i) {
            KtRcuCell *c = (KtRcuCell *)s->edges[i];
            if (c == target) { found = 1; break; }
            if (c->seen) continue;
            c->seen = 1;
            c->pending = pending; pending = c;
            c->visited = visited; visited = c;
        }
        if (found || !pending) break;
        while (pending && !pending->links) pending = pending->pending;
        if (!pending) break;
        s = pending->links;
        pending = pending->pending;
    }
    while (visited) {
        KtRcuCell *c = visited; visited = c->visited;
        c->seen = 0; c->pending = c->visited = NULL;
    }
    return found;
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
    /* Writers already hold cell->mu. A swap without edges on either
     * side leaves links NULL, independent of all other cells. */
    int changes_graph = s->nedges || cell->links;
    if (changes_graph) pthread_mutex_lock(&graph_mu);
    if (s->nedges && reaches(s, cell)) {
        pthread_mutex_unlock(&graph_mu);
        if (out) { kt_xfer_free(*out); *out = NULL; }
        return KT_ERR_INVALID;
    }
    s->version = ++cell->version;
    Snap *old = atomic_exchange_explicit(&cell->cur, s, memory_order_seq_cst);
    if (changes_graph) {
        cell->links = s->nedges ? s : NULL;
        pthread_mutex_unlock(&graph_mu);
    }
    old->next = cell->retired; cell->retired = old; ++cell->nretired;
    reclaim_locked(cell);
    return 0;
}
int kt_rcu_swap(KtRcuCell *cell, KtCtx *writer, KtValue v) {
    Snap *s;
    int e = snap_make(writer, v, &s);
    if (e) return e;
    pthread_mutex_lock(&cell->mu);
    uint32_t pe = swap_locked(cell, s, NULL);
    pthread_mutex_unlock(&cell->mu);
    if (pe) { snap_free(s); return KT_RCU_E_CYCLE; }
    return KT_RCU_OK;
}
static void xfer_release(void *p);
int kt_rcu_swap_copy(KtRcuCell *cell, KtCtx *writer, KtValue v, KtValue *old) {
    *old = kt_unit();
    KtResource *res = kt_resource_reserve(writer);
    Snap *s;
    int e = snap_make(writer, v, &s);
    if (e) { kt_resource_disarm(writer, res); return e; }
    KtXfer *x = NULL;
    pthread_mutex_lock(&cell->mu);
    uint32_t pe = swap_locked(cell, s, &x);
    pthread_mutex_unlock(&cell->mu);
    if (pe) {
        kt_resource_disarm(writer, res);
        snap_free(s); /* never published */
        if (pe == KT_ERR_INVALID) return KT_RCU_E_CYCLE;
        return pe == KT_ERR_OOM ? KT_RCU_E_NOMEM : KT_RCU_E_TRANSFER;
    }
    /* The message is self-contained: the displaced snapshot may already be
     * reclaimed. Unpacking traps writer only on OOM; the resource frees x. */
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
            atomic_init(&r->announce, NULL);
            r->cell = cell; r->next = cell->readers; cell->readers = r;
        }
    }
    if (r) { kt_shared_retain(&cell->owner); r->in_use = 1; r->pinned = NULL; }
    pthread_mutex_unlock(&cell->mu);
    return r;
}
void kt_rcu_reader_free(KtRcuReader *r) {
    if (!r) return;
    kt_rcu_read_end(r);
    KtRcuCell *cell = r->cell;
    pthread_mutex_lock(&cell->mu);
    r->in_use = 0;
    if (cell->retired) reclaim_locked(cell);
    pthread_mutex_unlock(&cell->mu);
    kt_shared_release(&cell->owner);
}
KtValue kt_rcu_read(KtRcuReader *r) {
    KtRcuCell *cell = r->cell;
    atomic_store_explicit(&r->announce, &acquiring, memory_order_seq_cst);
    Snap *s = atomic_load_explicit(&cell->cur, memory_order_seq_cst);
    atomic_store_explicit(&r->announce, s, memory_order_seq_cst);
    r->pinned = s;
    return s->root;
}
uint64_t kt_rcu_read_version(const KtRcuReader *r) { return r->pinned ? r->pinned->version : 0; }
void kt_rcu_read_end(KtRcuReader *r) {
    r->pinned = NULL;
    atomic_store_explicit(&r->announce, NULL, memory_order_seq_cst);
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
/* A trap during copy-out must unregister the reader even when another
 * context still owns the cell. */
static void reader_release(void *r) { kt_rcu_reader_free(r); }
KtValue kt_rcu_handle_read(KtCtx *c, const KtStorage *handle) {
    KtResource *guard = kt_resource_reserve(c);
    KtRcuReader *r = kt_rcu_reader_new(kt_rcu_handle_cell(c, handle));
    if (!r) kt_trap(c, KT_ERR_OOM, 0, "shared::read: out of memory");
    kt_resource_arm(c, guard, reader_release, r);
    KtValue v = kt_rcu_read_copy(r, c);
    kt_resource_disarm(c, guard);
    kt_rcu_reader_free(r);
    return v;
}
size_t kt_rcu_retired_count(KtRcuCell *cell) {
    pthread_mutex_lock(&cell->mu);
    size_t n = cell->nretired;
    pthread_mutex_unlock(&cell->mu);
    return n;
}
void kt_rcu_free(KtRcuCell *cell) {
    if (cell) kt_shared_release(&cell->owner);
}
static void cell_destroy(KtSharedOwner *owner) {
    /* Draining a snapshot heap may release another cell's last handle.
     * Use an iterative worklist even for very deep chains. */
    static _Thread_local KtRcuCell *queue;
    static _Thread_local int draining;
    KtRcuCell *cell = (KtRcuCell *)owner;
    cell->pending = queue;
    queue = cell;
    if (draining) return;
    draining = 1;
    while (queue) {
        cell = queue; queue = cell->pending;
        snap_free(atomic_load_explicit(&cell->cur, memory_order_acquire));
        while (cell->retired) { Snap *s = cell->retired; cell->retired = s->next; snap_free(s); }
        while (cell->readers) { KtRcuReader *r = cell->readers; cell->readers = r->next; free(r); }
        pthread_mutex_destroy(&cell->mu);
        kt_shared_account(-1, 0);
        free(cell);
    }
    draining = 0;
}
