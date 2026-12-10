#if defined(__APPLE__)
# ifndef _DARWIN_C_SOURCE
#  define _DARWIN_C_SOURCE 1
# endif
#else
# ifndef _POSIX_C_SOURCE
#  define _POSIX_C_SOURCE 200809L
# endif
#endif
#include "rt_ffi.h"
#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* v1.2 Wave 3: the per-context foreign-handle table (see rt_ffi.h).
 *
 * Open addressing over heap-allocated entries (an entry's address is the
 * argument of its trap resource, so it never moves). Ids are SipHash-1-3
 * of a counter under a per-table random key, masked to 63 bits: distinct
 * contexts' ids are unrelated, so a handle can be neither guessed nor
 * carried into another context (it would not be found there). */

typedef struct KtFfiTable KtFfiTable;
typedef struct KtFfiEntry {
    uint64_t id;
    uint32_t type_tag;
    void *ptr;
    KtFfiDropFn drop_fn;
    KtResource *res;
    KtFfiTable *table;
} KtFfiEntry;
struct KtFfiTable {
    KtFfiEntry **slots;
    size_t cap, live, tombs;
    uint64_t key[2], counter;
};

#define FFI_TOMB ((KtFfiEntry *)(uintptr_t)1)
#define FFI_ID_MASK UINT64_C(0x7FFFFFFFFFFFFFFF)

static int ffi_entropy(void *p, size_t n) {
    int fd = open("/dev/urandom", O_RDONLY);
    if (fd < 0) return 0;
    unsigned char *q = p;
    while (n) {
        ssize_t r = read(fd, q, n);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) { close(fd); return 0; }
        q += r; n -= (size_t)r;
    }
    close(fd);
    return 1;
}

static KtFfiEntry **ffi_find_slot(const KtFfiTable *t, uint64_t id) {
    if (!t || !t->cap) return NULL;
    size_t mask = t->cap - 1u;
    for (size_t i = (size_t)id & mask, n = 0; n < t->cap; i = (i + 1u) & mask, n++) {
        KtFfiEntry *e = t->slots[i];
        if (!e) return NULL;
        if (e != FFI_TOMB && e->id == id) return &t->slots[i];
    }
    return NULL;
}

static KtFfiEntry *ffi_find(const KtFfiTable *t, uint64_t id) {
    KtFfiEntry **s = ffi_find_slot(t, id);
    return s ? *s : NULL;
}

/* Rehash into `cap` slots (a power of two above twice the live count). */
static int ffi_rehash(KtFfiTable *t, size_t cap) {
    KtFfiEntry **slots = calloc(cap, sizeof *slots);
    if (!slots) return 0;
    for (size_t i = 0; i < t->cap; i++) {
        KtFfiEntry *e = t->slots[i];
        if (!e || e == FFI_TOMB) continue;
        size_t j = (size_t)e->id & (cap - 1u);
        while (slots[j]) j = (j + 1u) & (cap - 1u);
        slots[j] = e;
    }
    free(t->slots);
    t->slots = slots; t->cap = cap; t->tombs = 0;
    return 1;
}

static int ffi_insert(KtFfiTable *t, KtFfiEntry *e) {
    if ((t->live + t->tombs + 1u) * 2u > t->cap) {
        size_t cap = t->cap ? t->cap : 16u;
        while ((t->live + 1u) * 2u > cap) {
            if (cap > SIZE_MAX / 4u) return 0;
            cap *= 2u;
        }
        if (!ffi_rehash(t, cap)) return 0;
    }
    size_t mask = t->cap - 1u, i = (size_t)e->id & mask;
    while (t->slots[i] && t->slots[i] != FFI_TOMB) i = (i + 1u) & mask;
    if (t->slots[i] == FFI_TOMB) t->tombs--;
    t->slots[i] = e;
    t->live++;
    return 1;
}

/* Unlink `e` from its table (its trap resource is the caller's business). */
static void ffi_unlink(KtFfiEntry *e) {
    KtFfiTable *t = e->table;
    KtFfiEntry **s = ffi_find_slot(t, e->id);
    if (s) { *s = FFI_TOMB; t->live--; t->tombs++; }
}

/* Trap-path release (kt_resource_drain): the resource itself is freed by
 * the drain, so only the entry is unlinked and the C drop function run. */
static void ffi_resource_release(void *arg) {
    KtFfiEntry *e = arg;
    KtFfiDropFn drop_fn = e->drop_fn;
    void *ptr = e->ptr;
    e->res = NULL; e->drop_fn = NULL; e->ptr = NULL;
    ffi_unlink(e);
    free(e);
    if (drop_fn && ptr) drop_fn(ptr);
}

/* Normal-path release: disarm the trap resource, unlink, then run the C
 * drop function exactly once. */
static void ffi_release_entry(KtCtx *c, KtFfiEntry *e) {
    KtFfiDropFn drop_fn = e->drop_fn;
    void *ptr = e->ptr;
    KtResource *res = e->res;
    e->res = NULL; e->drop_fn = NULL; e->ptr = NULL;
    ffi_unlink(e);
    free(e);
    if (res) kt_resource_disarm(c, res);
    if (drop_fn && ptr) drop_fn(ptr);
}

static void ffi_release_box(KtCtx *c, KtHeader *h) {
    const KtForeign *f = (const KtForeign *)h;
    if (!f->id) return;
    KtFfiEntry *e = ffi_find(c->ffi_table, f->id);
    /* Closed earlier (ffi::close) or never bound: nothing to release. */
    if (e && e->type_tag == f->type_tag) ffi_release_entry(c, e);
}

static void ffi_free_table(KtCtx *c) {
    KtFfiTable *t = c->ffi_table;
    if (!t) return;
    /* kt_ctx_free drains every armed resource first, so no entry is left
     * live here; free any stragglers without calling C (their resources
     * went with the slab). */
    for (size_t i = 0; i < t->cap; i++) {
        KtFfiEntry *e = t->slots[i];
        if (e && e != FFI_TOMB) free(e);
    }
    free(t->slots);
    free(t);
    c->ffi_table = NULL;
}

static KtFfiTable *ffi_table(KtCtx *c) {
    if (c->ffi_table) return c->ffi_table;
    KtFfiTable *t = calloc(1, sizeof *t);
    if (!t) return NULL;
    if (!ffi_entropy(t->key, sizeof t->key)) { free(t); return NULL; }
    c->ffi_table = t;
    c->ffi_release_fn = ffi_release_box;
    c->ffi_free_fn = ffi_free_table;
    return t;
}

static uint64_t ffi_fresh_id(KtFfiTable *t) {
    for (;;) {
        uint64_t n = t->counter++;
        uint64_t id = kt_siphash13(t->key, &n, sizeof n) & FFI_ID_MASK;
        if (id && !ffi_find(t, id)) return id;
    }
}

static const KtForeign *ffi_box_of(KtCtx *c, const KtHeader *h) {
    if (!h || h->desc_id != KT_D_FOREIGN) kt_trap(c, KT_ERR_INVALID, 0, "not a foreign handle");
    return (const KtForeign *)h;
}

KtForeign *kt_ffi_box(KtCtx *c, uint32_t type_tag) {
    return kt_foreign_box_new(c, type_tag);
}

KtForeign *kt_ffi_bind(KtCtx *c, KtForeign *box, KtResource *res, void *ptr, KtFfiDropFn drop_fn, int optional) {
    if (!ptr) {
        kt_resource_disarm(c, res); /* never armed: just frees it */
        if (optional) return box;
        kt_trap(c, KT_ERR_INVALID, 0, "a foreign function returned NULL for a non-optional handle");
    }
    /* From here on `ptr` is owned: every failure releases it before the
     * trap, and once the resource is armed a trap releases it instead. */
    KtFfiTable *t = ffi_table(c);
    KtFfiEntry *e = t ? malloc(sizeof *e) : NULL;
    if (!e) {
        if (drop_fn) drop_fn(ptr);
        kt_trap(c, KT_ERR_OOM, 0, "foreign handle table");
    }
    *e = (KtFfiEntry){ .id = ffi_fresh_id(t), .type_tag = box->type_tag, .ptr = ptr, .drop_fn = drop_fn, .res = res, .table = t };
    if (!ffi_insert(t, e)) {
        free(e);
        if (drop_fn) drop_fn(ptr);
        kt_trap(c, KT_ERR_OOM, 0, "foreign handle table");
    }
    kt_resource_arm(c, res, ffi_resource_release, e);
    box->id = e->id;
    return box;
}

void *kt_ffi_get(KtCtx *c, const KtHeader *h, uint32_t type_tag) {
    const KtForeign *f = ffi_box_of(c, h);
    if (f->type_tag != type_tag) kt_trap(c, KT_ERR_INVALID, 0, "foreign handle of the wrong type");
    if (!f->id) kt_trap(c, KT_ERR_INVALID, 0, "null foreign handle");
    KtFfiEntry *e = ffi_find(c->ffi_table, f->id);
    if (!e) kt_trap(c, KT_ERR_INVALID, 0, "foreign handle is closed or belongs to another context");
    if (e->type_tag != type_tag) kt_trap(c, KT_ERR_INVALID, 0, "foreign handle of the wrong type");
    return e->ptr;
}

uint8_t kt_ffi_is_null(const KtHeader *h) {
    return (uint8_t)(((const KtForeign *)h)->id == 0);
}

void kt_ffi_close(KtCtx *c, const KtHeader *h) {
    const KtForeign *f = ffi_box_of(c, h);
    if (!f->id) return;
    KtFfiEntry *e = ffi_find(c->ffi_table, f->id);
    if (!e) return;
    if (e->type_tag != f->type_tag) kt_trap(c, KT_ERR_INVALID, 0, "foreign handle of the wrong type");
    ffi_release_entry(c, e);
}

size_t kt_ffi_live(const KtCtx *c) {
    const KtFfiTable *t = c->ffi_table;
    return t ? t->live : 0u;
}

KtStorage *kt_ffi_out_alloc(KtCtx *c, int64_t cap) {
    if (cap < 0) kt_trap(c, KT_ERR_INVALID, 0, "negative capacity for a foreign `out` buffer");
    if ((uint64_t)cap > (uint64_t)(SIZE_MAX / 2u)) kt_trap(c, KT_ERR_OVERFLOW, 0, "foreign `out` buffer too large");
    return kt_bytes_new_zeroed(c, (size_t)cap);
}

void kt_ffi_out_commit(KtCtx *c, KtHeader *buf, size_t out_len) {
    KtStorage *s = (KtStorage *)buf;
    if (out_len > s->bytes) kt_trap(c, KT_ERR_INVALID, 0, "a foreign function reported more bytes than its `out` buffer holds");
    s->bytes = out_len;
}

uint8_t kt_ffi_bool(KtCtx *c, uint8_t v) {
    if (v > 1u) kt_trap(c, KT_ERR_INVALID, 0, "a foreign function returned a Bool other than 0 or 1");
    return v;
}
