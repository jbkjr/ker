/* v1.2 Wave 3: the foreign-handle table behind `extern "C"` (rt_ffi.h).
 *
 * Build (strict C11, ASan + UBSan):
 *   clang -std=c11 -O1 -g -Wall -Wextra -Werror -Wpedantic \
 *     -fsanitize=address,undefined -fno-omit-frame-pointer \
 *     -fno-sanitize-recover=all -pthread \
 *     runtime/test_ffi_v12.c runtime/rt_ffi.c runtime/runtime_v2.c -lm -o test_ffi_v12
 *   env -u KER_MEM_LIMIT_MB ./test_ffi_v12
 *   KER_MEM_LIMIT_MB=1024 ./test_ffi_v12
 *
 * Every C object below is either a slot of a static pool (whose drop count
 * proves "exactly once") or a malloc'd block freed by its drop function (so
 * ASan reports any double drop as a double free and any skipped drop as a
 * leak where LeakSanitizer is available). Every scenario also ends with
 * the slab empty (kt_stats live_blocks == 0) unless the context trapped. */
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
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TAG_A UINT32_C(0x1234567)
#define TAG_B UINT32_C(0x7654321)
#define POOL 2048

typedef struct { int drops; int index; } Obj;
static Obj pool[POOL];
static int g_pool_drops, g_heap_live, g_heap_drops;

static void pool_drop(void *p) {
    Obj *o = p;
    assert(o >= pool && o < pool + POOL);
    o->drops++;
    g_pool_drops++;
}
static void *heap_new(void) {
    int *p = malloc(sizeof *p);
    assert(p);
    *p = 0x5eed;
    g_heap_live++;
    return p;
}
static void heap_drop(void *p) {
    assert(*(int *)p == 0x5eed);
    g_heap_live--;
    g_heap_drops++;
    free(p);
}
static void reset_pool(void) {
    for (int i = 0; i < POOL; i++) pool[i] = (Obj){ 0, i };
    assert(g_heap_live == 0);
    g_pool_drops = 0;
    g_heap_drops = 0;
}
static void no_leaks(KtCtx *c) { assert(kt_stats(c).live_blocks == 0); }

/* What a generated thunk does for a handle result. */
static KtForeign *bind(KtCtx *c, uint32_t tag, void *ptr, KtFfiDropFn drop, int optional) {
    KtForeign *box = kt_ffi_box(c, tag);
    KtResource *res = kt_resource_reserve(c);
    return kt_ffi_bind(c, box, res, ptr, drop, optional);
}

static void expect_trap(KtCtx *c, KtEntry f, void *arg, uint32_t code, const char *needle) {
    assert(kt_ctx_run(c, f, arg) == K_TRAP);
    uint32_t got = 0;
    const char *msg = NULL;
    (void)kt_ctx_error(c, &got, NULL, &msg);
    if (got != code || !msg || !strstr(msg, needle)) {
        fprintf(stderr, "expected trap %u containing `%s`, got %u `%s`\n", code, needle, got, msg ? msg : "(null)");
        abort();
    }
    assert(kt_ctx_poisoned(c));
}

/* ---- 1. allocation, 63-bit ids, lookup, growth and tombstones ---------- */
static void table_entry(KtCtx *c, void *arg) {
    (void)arg;
    enum { N = 1500 };
    static KtForeign *boxes[N];
    for (int i = 0; i < N; i++) {
        boxes[i] = bind(c, TAG_A, &pool[i], pool_drop, 0);
        assert(boxes[i]->id != 0);
        assert((boxes[i]->id >> 63) == 0); /* 63-bit */
        assert(boxes[i]->type_tag == TAG_A && !kt_ffi_is_null(&boxes[i]->h));
    }
    assert(kt_ffi_live(c) == N);
    for (int i = 0; i < N; i++) {
        for (int j = i + 1; j < N && j < i + 64; j++) assert(boxes[i]->id != boxes[j]->id);
        assert(kt_ffi_get(c, &boxes[i]->h, TAG_A) == &pool[i]);
    }
    /* Ids are not a counter: consecutive handles are far apart. */
    int close_ids = 0;
    for (int i = 1; i < N; i++) {
        uint64_t a = boxes[i - 1]->id, b = boxes[i]->id;
        if ((a > b ? a - b : b - a) < UINT64_C(1) << 32) close_ids++;
    }
    assert(close_ids < 4);
    /* Drop every other handle (Perceus: rc reaches 0), then churn: the
     * table reuses tombstones and keeps every survivor reachable. */
    for (int i = 0; i < N; i += 2) kt_drop(c, &boxes[i]->h);
    assert(kt_ffi_live(c) == N / 2 && g_pool_drops == N / 2);
    for (int round = 0; round < 20000; round++) {
        KtForeign *t = bind(c, TAG_B, heap_new(), heap_drop, 0);
        assert(kt_ffi_get(c, &t->h, TAG_B) != NULL);
        kt_drop(c, &t->h);
    }
    assert(g_heap_live == 0 && g_heap_drops == 20000);
    for (int i = 1; i < N; i += 2) assert(kt_ffi_get(c, &boxes[i]->h, TAG_A) == &pool[i]);
    for (int i = 1; i < N; i += 2) kt_drop(c, &boxes[i]->h);
    assert(kt_ffi_live(c) == 0 && g_pool_drops == N);
    for (int i = 0; i < N; i++) assert(pool[i].drops == 1);
}
static void test_table(void) {
    reset_pool();
    KtCtx *c = kt_ctx_new();
    assert(kt_ctx_run(c, table_entry, NULL) == K_OK);
    no_leaks(c);
    kt_ctx_free(c);
    puts("PASS v1.2 FFI: 63-bit handle ids, lookup, growth, tombstone churn, Perceus drop exactly once (0 leaks)");
}

/* ---- 2. explicit close, idempotence, stale handles --------------------- */
static KtForeign *g_box;
static void close_entry(KtCtx *c, void *arg) {
    (void)arg;
    KtForeign *b = bind(c, TAG_A, &pool[0], pool_drop, 0);
    kt_retain(c, &b->h); /* a second reference, as a copy of the value would */
    kt_ffi_close(c, &b->h);
    assert(pool[0].drops == 1 && kt_ffi_live(c) == 0);
    kt_ffi_close(c, &b->h); /* idempotent */
    kt_drop(c, &b->h);      /* the box's later drops do not call C again */
    kt_drop(c, &b->h);
    assert(pool[0].drops == 1);
}
static void stale_entry(KtCtx *c, void *arg) {
    (void)arg;
    g_box = bind(c, TAG_A, &pool[1], pool_drop, 0);
    kt_ffi_close(c, &g_box->h);
    (void)kt_ffi_get(c, &g_box->h, TAG_A); /* traps: closed */
    abort();
}
static void test_close_and_stale(void) {
    reset_pool();
    KtCtx *c = kt_ctx_new();
    assert(kt_ctx_run(c, close_entry, NULL) == K_OK);
    no_leaks(c);
    kt_ctx_free(c);
    c = kt_ctx_new();
    expect_trap(c, stale_entry, NULL, KT_ERR_INVALID, "closed");
    assert(pool[1].drops == 1); /* closed once; the trap drain found nothing */
    kt_ctx_free(c);
    assert(g_pool_drops == 2);
    puts("PASS v1.2 FFI: ffi::close runs drop once, second close and later Perceus drops are no-ops, stale handle traps before C");
}

/* ---- 3. wrong type, null handles, non-handles ------------------------- */
static void wrong_type_entry(KtCtx *c, void *arg) {
    (void)arg;
    KtForeign *b = bind(c, TAG_A, &pool[2], pool_drop, 0);
    (void)kt_ffi_get(c, &b->h, TAG_B);
    abort();
}
static void forged_tag_entry(KtCtx *c, void *arg) {
    (void)arg;
    KtForeign *b = bind(c, TAG_A, &pool[3], pool_drop, 0);
    b->type_tag = TAG_B; /* a box whose tag disagrees with its table entry */
    (void)kt_ffi_get(c, &b->h, TAG_B);
    abort();
}
static void null_get_entry(KtCtx *c, void *arg) {
    (void)arg;
    KtForeign *b = bind(c, TAG_A, NULL, pool_drop, 1);
    assert(b->id == 0 && kt_ffi_is_null(&b->h) && kt_ffi_live(c) == 0);
    (void)kt_ffi_get(c, &b->h, TAG_A);
    abort();
}
static void null_required_entry(KtCtx *c, void *arg) {
    (void)arg;
    (void)bind(c, TAG_A, NULL, pool_drop, 0);
    abort();
}
static void not_handle_entry(KtCtx *c, void *arg) {
    (void)arg;
    KtCons *x = kt_cons(c, NULL, 7);
    (void)kt_ffi_get(c, &x->h, TAG_A);
    abort();
}
static void null_ok_entry(KtCtx *c, void *arg) {
    (void)arg;
    KtForeign *b = bind(c, TAG_A, NULL, pool_drop, 1);
    kt_ffi_close(c, &b->h); /* closing None is a no-op */
    kt_drop(c, &b->h);
}
static void test_wrong_type_and_null(void) {
    reset_pool();
    KtCtx *c = kt_ctx_new();
    expect_trap(c, wrong_type_entry, NULL, KT_ERR_INVALID, "wrong type");
    assert(pool[2].drops == 1); /* the live handle was drained by the trap */
    kt_ctx_free(c);
    c = kt_ctx_new();
    expect_trap(c, forged_tag_entry, NULL, KT_ERR_INVALID, "wrong type");
    assert(pool[3].drops == 1);
    kt_ctx_free(c);
    c = kt_ctx_new();
    expect_trap(c, null_get_entry, NULL, KT_ERR_INVALID, "null foreign handle");
    kt_ctx_free(c);
    c = kt_ctx_new();
    expect_trap(c, null_required_entry, NULL, KT_ERR_INVALID, "NULL");
    kt_ctx_free(c);
    c = kt_ctx_new();
    expect_trap(c, not_handle_entry, NULL, KT_ERR_INVALID, "not a foreign handle");
    kt_ctx_free(c);
    c = kt_ctx_new();
    assert(kt_ctx_run(c, null_ok_entry, NULL) == K_OK);
    no_leaks(c);
    kt_ctx_free(c);
    assert(g_pool_drops == 2);
    puts("PASS v1.2 FFI: wrong-type, forged-tag, null, required-NULL and non-handle uses trap before C; None closes and drops cleanly");
}

/* ---- 4. cross-context rejection --------------------------------------- */
static KtCtx *g_other;
static void make_in_a(KtCtx *c, void *arg) {
    (void)arg;
    g_box = bind(c, TAG_A, &pool[4], pool_drop, 0);
}
static void use_in_b(KtCtx *c, void *arg) {
    (void)arg;
    /* b has a table of its own (a handle of its own type A) */
    KtForeign *mine = bind(c, TAG_A, heap_new(), heap_drop, 0);
    assert(kt_ffi_get(c, &mine->h, TAG_A) != NULL);
    (void)kt_ffi_get(c, &g_box->h, TAG_A); /* a's handle: not in b's table */
    abort();
}
static void use_in_fresh(KtCtx *c, void *arg) {
    (void)arg;
    (void)kt_ffi_get(c, &g_box->h, TAG_A); /* no table at all */
    abort();
}
static void close_in_b(KtCtx *c, void *arg) {
    (void)arg;
    kt_ffi_close(c, &g_box->h); /* not b's: nothing to close */
    assert(pool[4].drops == 0);
}
static void drop_in_a(KtCtx *c, void *arg) {
    (void)arg;
    assert(kt_ffi_get(c, &g_box->h, TAG_A) == &pool[4]);
    kt_drop(c, &g_box->h);
}
static void test_cross_context(void) {
    reset_pool();
    KtCtx *a = kt_ctx_new();
    assert(kt_ctx_run(a, make_in_a, NULL) == K_OK);
    g_other = kt_ctx_new();
    expect_trap(g_other, use_in_b, NULL, KT_ERR_INVALID, "another context");
    assert(g_heap_live == 0); /* b's own handle was drained by its trap */
    kt_ctx_free(g_other);
    KtCtx *fresh = kt_ctx_new();
    expect_trap(fresh, use_in_fresh, NULL, KT_ERR_INVALID, "another context");
    kt_ctx_free(fresh);
    KtCtx *b = kt_ctx_new();
    assert(kt_ctx_run(b, close_in_b, NULL) == K_OK);
    kt_ctx_free(b);
    assert(pool[4].drops == 0);
    assert(kt_ctx_run(a, drop_in_a, NULL) == K_OK);
    assert(pool[4].drops == 1);
    no_leaks(a);
    kt_ctx_free(a);
    puts("PASS v1.2 FFI: another context's handle traps (own table or none) and cannot be closed there; its owner still drops it once");
}

/* ---- 5. trap drain and kt_ctx_free drain ------------------------------ */
static void trap_after_create(KtCtx *c, void *arg) {
    (void)arg;
    for (int i = 0; i < 16; i++) (void)bind(c, TAG_A, &pool[8 + i], pool_drop, 0);
    for (int i = 0; i < 16; i++) (void)bind(c, TAG_B, heap_new(), heap_drop, 0);
    KtForeign *closed = bind(c, TAG_A, &pool[30], pool_drop, 0);
    kt_ffi_close(c, &closed->h);
    assert(kt_ffi_live(c) == 32 && g_heap_live == 16);
    kt_trap(c, KT_ERR_INVALID, 0, "boom after handle creation");
}
static void live_at_free(KtCtx *c, void *arg) {
    (void)arg;
    for (int i = 0; i < 8; i++) (void)bind(c, TAG_A, &pool[40 + i], pool_drop, 0);
    for (int i = 0; i < 8; i++) (void)bind(c, TAG_B, heap_new(), heap_drop, 0);
    /* Leaked on purpose: the program ends with these boxes live. */
}
static void out_overflow_entry(KtCtx *c, void *arg) {
    (void)arg;
    (void)bind(c, TAG_B, heap_new(), heap_drop, 0);
    KtStorage *buf = kt_ffi_out_alloc(c, 4);
    assert(buf->bytes == 4 && buf->dtype == KT_DTYPE_BYTES);
    for (size_t i = 0; i < 4; i++) assert(((const uint8_t *)buf->data)[i] == 0);
    kt_ffi_out_commit(c, &buf->h, 5);
    abort();
}
static void test_drains(void) {
    reset_pool();
    KtCtx *c = kt_ctx_new();
    expect_trap(c, trap_after_create, NULL, KT_ERR_INVALID, "boom");
    assert(g_heap_live == 0 && g_heap_drops == 16);
    for (int i = 0; i < 16; i++) assert(pool[8 + i].drops == 1);
    assert(pool[30].drops == 1 && kt_ffi_live(c) == 0);
    kt_ctx_free(c); /* nothing left to release: no second drop */
    for (int i = 0; i < 16; i++) assert(pool[8 + i].drops == 1);

    c = kt_ctx_new();
    assert(kt_ctx_run(c, live_at_free, NULL) == K_OK);
    assert(kt_ffi_live(c) == 16 && g_heap_live == 8);
    kt_ctx_free(c);
    assert(g_heap_live == 0 && g_heap_drops == 24);
    for (int i = 0; i < 8; i++) assert(pool[40 + i].drops == 1);

    c = kt_ctx_new();
    expect_trap(c, out_overflow_entry, NULL, KT_ERR_INVALID, "more bytes than its `out` buffer");
    assert(g_heap_live == 0 && g_heap_drops == 25);
    kt_ctx_free(c);
    puts("PASS v1.2 FFI: a trap after handle creation and kt_ctx_free each release every live handle exactly once (0 leaks)");
}

/* ---- 6. out buffers, Bool results ------------------------------------- */
static void out_ok_entry(KtCtx *c, void *arg) {
    (void)arg;
    KtStorage *buf = kt_ffi_out_alloc(c, 8);
    memcpy(buf->data, "abc", 3);
    kt_ffi_out_commit(c, &buf->h, 3);
    assert(buf->bytes == 3 && memcmp(buf->data, "abc", 3) == 0);
    kt_drop(c, &buf->h);
    KtStorage *empty = kt_ffi_out_alloc(c, 0);
    kt_ffi_out_commit(c, &empty->h, 0);
    assert(empty->bytes == 0);
    kt_drop(c, &empty->h);
    assert(kt_ffi_bool(c, 0) == 0 && kt_ffi_bool(c, 1) == 1);
}
static void out_negative_entry(KtCtx *c, void *arg) {
    (void)arg;
    (void)kt_ffi_out_alloc(c, -1);
    abort();
}
static void out_huge_entry(KtCtx *c, void *arg) {
    (void)arg;
    (void)kt_ffi_out_alloc(c, INT64_MAX);
    abort();
}
static void bad_bool_entry(KtCtx *c, void *arg) {
    (void)arg;
    (void)kt_ffi_bool(c, 2);
    abort();
}
static void test_out_and_bool(void) {
    KtCtx *c = kt_ctx_new();
    assert(kt_ctx_run(c, out_ok_entry, NULL) == K_OK);
    no_leaks(c);
    kt_ctx_free(c);
    c = kt_ctx_new();
    expect_trap(c, out_negative_entry, NULL, KT_ERR_INVALID, "negative capacity");
    kt_ctx_free(c);
    c = kt_ctx_new();
    /* INT64_MAX equals SIZE_MAX/2 on 64-bit hosts. Force a Ker trap
     * before the allocator, even under ASan with no environment limit. */
    kt_ctx_set_memory_limit(c, 1024u * 1024u);
    if ((uint64_t)INT64_MAX > SIZE_MAX / 2u)
        expect_trap(c, out_huge_entry, NULL, KT_ERR_OVERFLOW, "buffer too large");
    else
        expect_trap(c, out_huge_entry, NULL, KT_ERR_OOM, "context memory limit");
    kt_ctx_free(c);
    c = kt_ctx_new();
    expect_trap(c, bad_bool_entry, NULL, KT_ERR_INVALID, "Bool");
    kt_ctx_free(c);
    puts("PASS v1.2 FFI: out buffers are zeroed, committed lengths are bounded by the capacity, negative/huge capacities and non-0/1 Bools trap");
}

/* ---- 7. !Send: kt_header_mark_shared refuses foreign handles ----------- */
static void shared_entry(KtCtx *c, void *arg) {
    (void)arg;
    KtForeign *b = bind(c, TAG_A, &pool[60], pool_drop, 0);
    assert(kt_header_mark_shared(c, &b->h) == 0);
    /* reachable from another value: still refused */
    KtForeign *inner = bind(c, TAG_A, &pool[61], pool_drop, 0);
    KtCons *x = kt_cons(c, &inner->h, 1);
    assert(kt_header_mark_shared(c, &x->h) == 0);
    /* plain data is still publishable */
    KtCons *y = kt_cons(c, NULL, 2);
    assert(kt_header_mark_shared(c, &y->h) == 1);
    kt_drop(c, &y->h);
    /* refused graphs still drop (once) on their own thread */
    kt_drop(c, &b->h);
    kt_drop(c, &x->h);
    assert(pool[60].drops == 1 && pool[61].drops == 1 && kt_ffi_live(c) == 0);
}
static void test_not_send(void) {
    reset_pool();
    KtCtx *c = kt_ctx_new();
    assert(kt_ctx_run(c, shared_entry, NULL) == K_OK);
    no_leaks(c);
    kt_ctx_free(c);
    puts("PASS v1.2 FFI: kt_header_mark_shared refuses a KT_D_FOREIGN box, directly or reachable (!Send)");
}

/* ---- 8. a context that never binds a handle --------------------------- */
static void unused_entry(KtCtx *c, void *arg) {
    (void)arg;
    assert(kt_ffi_live(c) == 0);
}
static void test_unused(void) {
    KtCtx *c = kt_ctx_new();
    assert(kt_ctx_run(c, unused_entry, NULL) == K_OK);
    kt_ctx_free(c);
    puts("PASS v1.2 FFI: a context without handles allocates no table");
}

int main(void) {
    test_table();
    test_close_and_stale();
    test_wrong_type_and_null();
    test_cross_context();
    test_drains();
    test_out_and_bool();
    test_not_send();
    test_unused();
    assert(g_heap_live == 0);
    puts("ALL FFI V1.2 TESTS PASSED");
    return 0;
}
