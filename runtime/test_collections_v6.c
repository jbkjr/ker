/* Tests for rt_collections.c (Ker v0.6 Wave 6-1B).
 *
 * Build (strict, sanitized):
 *   clang -std=c11 -O1 -Wall -Wextra -Werror -Wpedantic \
 *     -fsanitize=address,undefined -fno-sanitize-recover=all \
 *     runtime/test_collections_v6.c runtime/rt_collections.c runtime/runtime_v2.c -lm
 *
 * Every section checks the runtime's own accounting as well as results:
 * kt_stats().live_blocks must return to its baseline (ASan alone cannot see
 * a slab block leaked by a reference count), and the FBIP paths must
 * allocate nothing (kt_stats().allocations unchanged). */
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
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static KtCtx *C;
static unsigned long g_checks;
#define CHECK(cond) do { ++g_checks; if (!(cond)) { \
    fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); exit(1); } } while (0)

static uint64_t g_rng = UINT64_C(0x9e3779b97f4a7c15);
static uint64_t rnd(void) {
    g_rng ^= g_rng >> 12; g_rng ^= g_rng << 25; g_rng ^= g_rng >> 27;
    return g_rng * UINT64_C(0x2545f4914f6cdd1d);
}
static size_t rndn(size_t n) { return n ? (size_t)(rnd() % n) : 0; }
static uint64_t live(void) { return kt_stats(C).live_blocks; }
static uint64_t allocs(void) { return kt_stats(C).allocations; }
static double dbits(uint64_t u) { double d; memcpy(&d, &u, sizeof d); return d; }
static uint64_t fbits(double d) { uint64_t u; memcpy(&u, &d, sizeof u); return u; }

static KtValue S(const char *s) { return kt_ref(&kt_str_new(C, s, strlen(s))->h); }
static KtValue SB(const void *p, size_t n) { return kt_ref(&kt_bytes_new(C, (const uint8_t *)p, n)->h); }
static const KtStorage *sto(KtValue v) { return (const KtStorage *)(const void *)v.u.p; }
static void vdrop(KtValue v) { kt_value_drop(C, v); }
static int str_is(KtValue v, const char *s) {
    size_t n = strlen(s);
    return v.tag == KT_REF && sto(v)->bytes == n && !memcmp(sto(v)->data, s, n);
}

/* ---- Ords --------------------------------------------------------------- */
static KtOrd *O_INT, *O_FLOAT, *O_STR, *O_BYTES, *O_TUPLE, *O_TUPLE_NOHASH, *O_WEAK, *O_CONST, *O_CNT, *O_HI;
static unsigned long g_cmps;
static int cmp_int(KtValue a, KtValue b, const void *d) { (void)d; return (a.u.i > b.u.i) - (a.u.i < b.u.i); }
static int cmp_cnt(KtValue a, KtValue b, const void *d) { ++g_cmps; return cmp_int(a, b, d); }
/* Orders by the bits above 20: equal keys carry a sequence number below. */
static int cmp_hi(KtValue a, KtValue b, const void *d) {
    (void)d; ++g_cmps;
    int64_t x = a.u.i >> 20, y = b.u.i >> 20;
    return (x > y) - (x < y);
}
/* A weak user hash: the low 32 bits never vary. */
static uint64_t hash_weak(const uint64_t k[2], KtValue v, const void *d) { (void)k; (void)d; return (uint64_t)v.u.i << 32; }
static uint64_t hash_const(const uint64_t k[2], KtValue v, const void *d) { (void)k; (void)v; (void)d; return 42; }
/* Tuples (Int, String) as 2-element KT_DTYPE_VAL arrays. */
static KtValue T(int64_t i, const char *s) {
    KtValue e[2]; e[0] = kt_int(i); e[1] = S(s);
    KtStorage *a = kt_array_new_val(C, e, 2);
    vdrop(e[1]);
    return kt_ref(&a->h);
}
static int cmp_tuple(KtValue a, KtValue b, const void *d) {
    (void)d;
    const KtValue *x = (const KtValue *)sto(a)->data, *y = (const KtValue *)sto(b)->data;
    if (x[0].u.i != y[0].u.i) return x[0].u.i < y[0].u.i ? -1 : 1;
    const KtStorage *p = sto(x[1]), *q = sto(y[1]);
    size_t n = p->bytes < q->bytes ? (size_t)p->bytes : (size_t)q->bytes;
    int r = n ? memcmp(p->data, q->data, n) : 0;
    if (r) return r;
    return (p->bytes > q->bytes) - (p->bytes < q->bytes);
}
static uint64_t hash_tuple(const uint64_t k[2], KtValue v, const void *d) {
    (void)d;
    const KtValue *x = (const KtValue *)sto(v)->data;
    return kt_siphash13(k, sto(x[1])->data, (size_t)sto(x[1])->bytes) ^ (uint64_t)x[0].u.i;
}
static void make_ords(void) {
    O_INT = kt_ord_new(C, KT_KEY_INT, NULL, NULL, NULL, NULL);
    O_FLOAT = kt_ord_new(C, KT_KEY_FLOAT, NULL, NULL, NULL, NULL);
    O_STR = kt_ord_new(C, KT_KEY_STRING, NULL, NULL, NULL, NULL);
    O_BYTES = kt_ord_new(C, KT_KEY_BYTES, NULL, NULL, NULL, NULL);
    O_TUPLE = kt_ord_new(C, KT_KEY_GENERIC, cmp_tuple, hash_tuple, NULL, NULL);
    O_TUPLE_NOHASH = kt_ord_new(C, KT_KEY_GENERIC, cmp_tuple, NULL, NULL, NULL);
    O_WEAK = kt_ord_new(C, KT_KEY_GENERIC, cmp_int, hash_weak, NULL, NULL);
    O_CONST = kt_ord_new(C, KT_KEY_GENERIC, cmp_int, hash_const, NULL, NULL);
    O_CNT = kt_ord_new(C, KT_KEY_GENERIC, cmp_cnt, NULL, NULL, NULL);
    O_HI = kt_ord_new(C, KT_KEY_GENERIC, cmp_hi, NULL, NULL, NULL);
}
static void drop_ords(void) {
    KtOrd *all[] = { O_INT, O_FLOAT, O_STR, O_BYTES, O_TUPLE, O_TUPLE_NOHASH, O_WEAK, O_CONST, O_CNT, O_HI };
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) kt_drop(C, &all[i]->h);
}

/* ---- trap and fault harness ---------------------------------------------- */
typedef struct { void (*fn)(KtCtx *); } TrapCase;
static void trap_entry(KtCtx *c, void *arg) { ((const TrapCase *)arg)->fn(c); }
static void expect_trap(void (*fn)(KtCtx *), const char *what) {
    KtCtx *c = kt_ctx_new();
    TrapCase tc; tc.fn = fn;
    int32_t r = kt_ctx_run(c, trap_entry, &tc);
    const char *msg = NULL;
    kt_ctx_error(c, NULL, NULL, &msg);
    if (r != K_TRAP) fprintf(stderr, "expected a trap: %s\n", what);
    CHECK(r == K_TRAP);
    kt_ctx_free(c);
}

/* ==========================================================================
 * Law Zero scalar helpers
 * ========================================================================== */
static void test_float_order(void) {
    const uint64_t specials[] = {
        0, UINT64_C(0x8000000000000000), UINT64_C(0x7ff0000000000000), UINT64_C(0xfff0000000000000),
        UINT64_C(0x7ff8000000000000), UINT64_C(0xfff8000000000000), UINT64_C(0x7ff0000000000001),
        UINT64_C(0xfff00000deadbeef), UINT64_C(0x0000000000000001), UINT64_C(0x8000000000000001),
        UINT64_C(0x3ff0000000000000), UINT64_C(0xbff0000000000000), UINT64_C(0x7fefffffffffffff),
        UINT64_C(0xffefffffffffffff), UINT64_C(0x000fffffffffffff), UINT64_C(0x7ff4000000000000),
    };
    size_t ns = sizeof specials / sizeof *specials;
    for (size_t i = 0; i < ns + 2000; i++)
        for (size_t j = 0; j < 4; j++) {
            double a = dbits(i < ns ? specials[i] : rnd()), b = dbits(j < 2 ? specials[rndn(ns)] : rnd());
            if (j == 3) b = a;
            uint64_t oa = kt_float_order(a), ob = kt_float_order(b);
            CHECK(kt_v6_float_cmp(a, b) == ((oa > ob) - (oa < ob)));
            CHECK(kt_v6_float_eq(a, b) == (kt_float_canonical(a) == kt_float_canonical(b)));
        }
    CHECK(kt_v6_float_eq(-0.0, 0.0) && kt_v6_float_cmp(-0.0, 0.0) == 0);
    CHECK(kt_v6_float_eq(dbits(UINT64_C(0xfff8000000000001)), NAN));
    CHECK(kt_v6_float_cmp(NAN, INFINITY) > 0 && kt_v6_float_cmp(-INFINITY, -1e308) < 0);
    CHECK(kt_v6_val_cmp(C, NULL, kt_unit(), kt_int(-5)) < 0);
    CHECK(kt_v6_val_cmp(C, NULL, kt_int(9), kt_float(-1.0)) < 0); /* tag order */
    CHECK(kt_v6_val_cmp(C, NULL, kt_float(NAN), kt_float(-NAN)) == 0);
    CHECK(kt_v6_val_cmp(C, O_INT, kt_int(3), kt_int(2)) > 0);
}

/* ==========================================================================
 * Dict
 * ========================================================================== */
/* Model: keys 0..K-1 (Int), order of first insertion since last removal. */
typedef struct { size_t cap, n; int64_t *key, *val; uint8_t *dead; long *pos; } DModel;
static void dm_init(DModel *m, size_t K, size_t cap) {
    m->cap = cap; m->n = 0;
    m->key = calloc(cap, sizeof *m->key); m->val = calloc(cap, sizeof *m->val);
    m->dead = calloc(cap, 1); m->pos = malloc(K * sizeof *m->pos);
    for (size_t i = 0; i < K; i++) m->pos[i] = -1;
    CHECK(m->key && m->val && m->dead && m->pos);
}
static void dm_free(DModel *m) { free(m->key); free(m->val); free(m->dead); free(m->pos); }
static void dm_put(DModel *m, int64_t k, int64_t v) {
    if (m->pos[k] >= 0) { m->val[m->pos[k]] = v; return; }
    CHECK(m->n < m->cap);
    m->key[m->n] = k; m->val[m->n] = v; m->dead[m->n] = 0; m->pos[k] = (long)m->n++;
}
static void dm_del(DModel *m, int64_t k) { if (m->pos[k] >= 0) { m->dead[m->pos[k]] = 1; m->pos[k] = -1; } }
static size_t dm_size(const DModel *m) { size_t s = 0; for (size_t i = 0; i < m->n; i++) s += !m->dead[i]; return s; }
static void dm_check(const DModel *m, const KtV6Dict *d, size_t K) {
    KtV6DictIter it; KtValue k, v; size_t i = 0, cnt = 0;
    kt_v6_dict_iter(d, &it);
    while (kt_v6_dict_iter_next(&it, &k, &v)) {
        while (i < m->n && m->dead[i]) i++;
        CHECK(i < m->n);
        CHECK(k.tag == KT_INT && v.tag == KT_INT && k.u.i == m->key[i] && v.u.i == m->val[i]);
        i++; cnt++;
    }
    while (i < m->n && m->dead[i]) i++;
    CHECK(i == m->n);
    CHECK(cnt == kt_v6_dict_size(d) && cnt == dm_size(m));
    size_t pos = 0; cnt = 0; /* the position API agrees */
    while (kt_v6_dict_next(d, &pos, &k, &v)) cnt++;
    CHECK(cnt == kt_v6_dict_size(d));
    for (size_t t = 0; t < 64; t++) {
        int64_t q = (int64_t)rndn(K);
        int f = kt_v6_dict_get(C, d, kt_int(q), &v);
        CHECK(f == (m->pos[q] >= 0));
        if (f) CHECK(v.u.i == m->val[m->pos[q]]);
    }
}

static void test_dict_basic(void) {
    uint64_t base = live();
    KtV6Dict *d = kt_v6_dict_new(C, O_INT, KT_INT, KT_INT);
    KtValue v;
    CHECK(kt_v6_dict_size(d) == 0 && !kt_v6_dict_get(C, d, kt_int(1), &v));
    CHECK(kt_v6_dict_remove(C, d, kt_int(1)) == d);
    KtV6DictIter it; kt_v6_dict_iter(d, &it); CHECK(!kt_v6_dict_iter_next(&it, NULL, NULL));
    KtV6Dict *e = kt_v6_dict_new(C, O_INT, KT_INT, KT_INT);
    CHECK(kt_v6_dict_eq(C, d, e, NULL, NULL) && kt_v6_dict_same_bindings(C, d, e, NULL, NULL));
    CHECK(kt_v6_dict_cmp(C, d, e, NULL, NULL) == 0);
    d = kt_v6_dict_put(C, d, kt_int(7), kt_int(70));
    CHECK(kt_v6_dict_size(d) == 1 && kt_v6_dict_get(C, d, kt_int(7), &v) && v.u.i == 70);
    CHECK(kt_v6_dict_contains(C, d, kt_int(7)) && !kt_v6_dict_contains(C, d, kt_int(8)));
    CHECK(!kt_v6_dict_eq(C, d, e, NULL, NULL) && kt_v6_dict_cmp(C, d, e, NULL, NULL) > 0);
    d = kt_v6_dict_put(C, d, kt_int(7), kt_int(71));
    CHECK(kt_v6_dict_size(d) == 1 && kt_v6_dict_get(C, d, kt_int(7), &v) && v.u.i == 71);
    d = kt_v6_dict_remove(C, d, kt_int(7));
    CHECK(kt_v6_dict_size(d) == 0 && !kt_v6_dict_contains(C, d, kt_int(7)));
    CHECK(kt_v6_dict_eq(C, d, e, NULL, NULL));
    /* wrong-kind lookups are simply absent */
    CHECK(!kt_v6_dict_get(C, d, kt_float(7.0), &v) && !kt_v6_dict_contains(C, d, kt_unit()));
    /* order: a, b vs b, a */
    d = kt_v6_dict_put(C, d, kt_int(1), kt_int(10));
    d = kt_v6_dict_put(C, d, kt_int(2), kt_int(20));
    e = kt_v6_dict_put(C, e, kt_int(2), kt_int(20));
    e = kt_v6_dict_put(C, e, kt_int(1), kt_int(10));
    CHECK(!kt_v6_dict_eq(C, d, e, NULL, NULL) && kt_v6_dict_same_bindings(C, d, e, NULL, NULL));
    CHECK(kt_v6_dict_cmp(C, d, e, NULL, NULL) < 0 && kt_v6_dict_cmp(C, e, d, NULL, NULL) > 0);
    /* overwrite keeps position; delete + re-insert appends */
    d = kt_v6_dict_put(C, d, kt_int(1), kt_int(11));
    d = kt_v6_dict_remove(C, d, kt_int(2));
    d = kt_v6_dict_put(C, d, kt_int(2), kt_int(22));
    d = kt_v6_dict_put(C, d, kt_int(3), kt_int(33));
    d = kt_v6_dict_remove(C, d, kt_int(1));
    d = kt_v6_dict_put(C, d, kt_int(1), kt_int(1));
    {
        const int64_t want[] = { 2, 22, 3, 33, 1, 1 };
        KtValue k; size_t i = 0;
        kt_v6_dict_iter(d, &it);
        while (kt_v6_dict_iter_next(&it, &k, &v)) { CHECK(i < 6 && k.u.i == want[i] && v.u.i == want[i + 1]); i += 2; }
        CHECK(i == 6);
    }
    e = kt_v6_dict_remove(C, e, kt_int(1));
    CHECK(!kt_v6_dict_same_bindings(C, d, e, NULL, NULL));
    kt_drop(C, kt_v6_dict_header(d));
    kt_drop(C, kt_v6_dict_header(e));
    CHECK(live() == base);
}

/* Random model run; `snap` keeps shared old versions and checks them later. */
static void test_dict_model(size_t K, size_t ops, int reuse) {
    uint64_t base = live();
    kt_ctx_set_storage_reuse(C, reuse);
    DModel m; dm_init(&m, K, ops + K + 8);
    KtV6Dict *d = kt_v6_dict_new(C, O_INT, KT_INT, KT_INT);
    enum { NS = 4 };
    KtV6Dict *snap[NS] = {0}; DModel sm[NS]; size_t ns = 0;
    for (size_t t = 0; t < ops; t++) {
        int64_t k = (int64_t)rndn(K), r = (int64_t)rndn(10);
        if (r < 6) { d = kt_v6_dict_put(C, d, kt_int(k), kt_int((int64_t)t)); dm_put(&m, k, (int64_t)t); }
        else { d = kt_v6_dict_remove(C, d, kt_int(k)); dm_del(&m, k); }
        if (ns < NS && t == (ns + 1) * ops / (NS + 1)) { /* snapshot: a shared version */
            kt_retain(C, kt_v6_dict_header(d));
            snap[ns] = d;
            dm_init(&sm[ns], K, m.cap);
            memcpy(sm[ns].key, m.key, m.n * sizeof *m.key); memcpy(sm[ns].val, m.val, m.n * sizeof *m.val);
            memcpy(sm[ns].dead, m.dead, m.n); memcpy(sm[ns].pos, m.pos, K * sizeof *m.pos);
            sm[ns].n = m.n;
            ns++;
        }
    }
    dm_check(&m, d, K);
    for (size_t i = 0; i < ns; i++) {
        dm_check(&sm[i], snap[i], K);
        kt_drop(C, kt_v6_dict_header(snap[i]));
        dm_free(&sm[i]);
    }
    /* drain to empty, then reuse */
    for (size_t k = 0; k < K; k++) { d = kt_v6_dict_remove(C, d, kt_int((int64_t)k)); dm_del(&m, (int64_t)k); }
    CHECK(kt_v6_dict_size(d) == 0);
    d = kt_v6_dict_put(C, d, kt_int(3), kt_int(4));
    CHECK(kt_v6_dict_size(d) == 1);
    kt_drop(C, kt_v6_dict_header(d));
    dm_free(&m);
    kt_ctx_set_storage_reuse(C, 1);
    CHECK(live() == base);
}

static void test_dict_large_and_fbip(void) {
    uint64_t base = live();
    const size_t N = 100000;
    KtV6Dict *d = kt_v6_dict_new(C, O_INT, KT_INT, KT_INT);
    for (size_t i = 0; i < N; i++) d = kt_v6_dict_put(C, d, kt_int((int64_t)(i * 2654435761u % 1000003)), kt_int((int64_t)i));
    CHECK(kt_v6_dict_size(d) == N);
    /* unique overwrite: 0 heap allocations */
    uint64_t a0 = allocs();
    for (size_t i = 0; i < N; i++) d = kt_v6_dict_put(C, d, kt_int((int64_t)(i * 2654435761u % 1000003)), kt_int(-(int64_t)i));
    CHECK(allocs() == a0);
    /* unique remove of a middle key and re-put of a fresh key: no reallocation either */
    {
        KtV6DictIter it; KtValue k, v; size_t i = 0;
        kt_v6_dict_iter(d, &it);
        while (kt_v6_dict_iter_next(&it, &k, &v)) { CHECK(k.u.i == (int64_t)(i * 2654435761u % 1000003) && v.u.i == -(int64_t)i); i++; }
        CHECK(i == N);
    }
    /* shared overwrite: old version untouched, new one changed */
    kt_retain(C, kt_v6_dict_header(d));
    KtV6Dict *d2 = kt_v6_dict_put(C, d, kt_int(0), kt_int(12345));
    CHECK(d2 != d);
    KtValue v;
    CHECK(kt_v6_dict_get(C, d, kt_int(0), &v) && v.u.i == 0);
    CHECK(kt_v6_dict_get(C, d2, kt_int(0), &v) && v.u.i == 12345);
    CHECK(!kt_v6_dict_eq(C, d, d2, NULL, NULL));
    d2 = kt_v6_dict_put(C, d2, kt_int(0), kt_int(0));
    CHECK(kt_v6_dict_eq(C, d, d2, NULL, NULL) && kt_v6_dict_same_bindings(C, d, d2, NULL, NULL));
    /* shared remove and shared insert */
    kt_retain(C, kt_v6_dict_header(d));
    KtV6Dict *d3 = kt_v6_dict_remove(C, d, kt_int(0));
    CHECK(kt_v6_dict_size(d3) == N - 1 && kt_v6_dict_size(d) == N && kt_v6_dict_contains(C, d, kt_int(0)));
    kt_retain(C, kt_v6_dict_header(d));
    KtV6Dict *d4 = kt_v6_dict_put(C, d, kt_int(-1), kt_int(-1));
    CHECK(kt_v6_dict_size(d4) == N + 1 && !kt_v6_dict_contains(C, d, kt_int(-1)));
    kt_drop(C, kt_v6_dict_header(d2)); kt_drop(C, kt_v6_dict_header(d3)); kt_drop(C, kt_v6_dict_header(d4));
    /* kt_mark_shared: the next update copies */
    kt_mark_shared(C, kt_v6_dict_header(d));
    KtV6Dict *d5 = kt_v6_dict_put(C, d, kt_int(5), kt_int(5));
    CHECK(d5 != d);
    kt_drop(C, kt_v6_dict_header(d5));
    CHECK(live() == base);
    /* removing most entries compacts, keeping order */
    d = kt_v6_dict_new(C, O_INT, KT_INT, KT_INT);
    for (int64_t i = 0; i < 5000; i++) d = kt_v6_dict_put(C, d, kt_int(i), kt_int(i));
    for (int64_t i = 0; i < 5000; i++) if (i % 10) d = kt_v6_dict_remove(C, d, kt_int(i));
    {
        KtV6DictIter it; KtValue k; int64_t want = 0; size_t n = 0;
        kt_v6_dict_iter(d, &it);
        while (kt_v6_dict_iter_next(&it, &k, &v)) { CHECK(k.u.i == want && v.u.i == want); want += 10; n++; }
        CHECK(n == 500 && kt_v6_dict_size(d) == 500);
    }
    for (int64_t i = 4990; i >= 0; i -= 10) d = kt_v6_dict_remove(C, d, kt_int(i)); /* trailing removals */
    CHECK(kt_v6_dict_size(d) == 0);
    kt_drop(C, kt_v6_dict_header(d));
    CHECK(live() == base);
}

static void test_dict_strings_and_floats(void) {
    uint64_t base = live();
    /* String keys: the first-inserted key object stays; values are released */
    KtV6Dict *d = kt_v6_dict_new(C, O_STR, KT_REF, KT_REF);
    KtValue k1 = S("caf\xc3\xa9"), k2 = S("caf\xc3\xa9"), v;
    const KtHeader *first = k1.u.p;
    d = kt_v6_dict_put(C, d, k1, S("one"));
    d = kt_v6_dict_put(C, d, k2, S("two"));
    CHECK(kt_v6_dict_size(d) == 1);
    {
        KtV6DictIter it; KtValue k; kt_v6_dict_iter(d, &it);
        CHECK(kt_v6_dict_iter_next(&it, &k, &v) && k.u.p == first && str_is(v, "two"));
    }
    KtValue q = S("caf\xc3\xa9");
    CHECK(kt_v6_dict_get(C, d, q, &v) && str_is(v, "two"));
    vdrop(q);
    /* embedded NULs and the empty string */
    KtValue z1 = kt_ref(&kt_str_new(C, "a\0b", 3)->h), z2 = kt_ref(&kt_str_new(C, "a\0c", 3)->h);
    d = kt_v6_dict_put(C, d, z1, S("nul-b"));
    d = kt_v6_dict_put(C, d, z2, S("nul-c"));
    d = kt_v6_dict_put(C, d, S(""), S("empty"));
    q = kt_ref(&kt_str_new(C, "a\0c", 3)->h);
    CHECK(kt_v6_dict_get(C, d, q, &v) && str_is(v, "nul-c"));
    vdrop(q);
    q = S("");
    CHECK(kt_v6_dict_get(C, d, q, &v) && str_is(v, "empty"));
    vdrop(q);
    q = S("a");
    CHECK(!kt_v6_dict_get(C, d, q, &v));
    vdrop(q);
    for (int i = 0; i < 2000; i++) {
        char buf[64]; snprintf(buf, sizeof buf, "key-%d-\xe2\x82\xac-%d", i, i * 7);
        d = kt_v6_dict_put(C, d, S(buf), S(buf));
    }
    for (int i = 0; i < 2000; i += 3) {
        char buf[64]; snprintf(buf, sizeof buf, "key-%d-\xe2\x82\xac-%d", i, i * 7);
        q = S(buf); d = kt_v6_dict_remove(C, d, q); vdrop(q);
    }
    for (int i = 0; i < 2000; i++) {
        char buf[64]; snprintf(buf, sizeof buf, "key-%d-\xe2\x82\xac-%d", i, i * 7);
        q = S(buf);
        int f = kt_v6_dict_get(C, d, q, &v);
        CHECK(f == (i % 3 != 0));
        if (f) CHECK(str_is(v, buf));
        vdrop(q);
    }
    CHECK(kt_v6_dict_size(d) == 4 + 2000 - 667);
    /* Bytes keys with binary content */
    KtV6Dict *b = kt_v6_dict_new(C, O_BYTES, KT_REF, KT_INT);
    for (int i = 0; i < 300; i++) { unsigned char raw[5] = { 0, (unsigned char)i, 0, 0xff, (unsigned char)(i >> 8) }; b = kt_v6_dict_put(C, b, SB(raw, 5), kt_int(i)); }
    for (int i = 0; i < 300; i++) {
        unsigned char raw[5] = { 0, (unsigned char)i, 0, 0xff, (unsigned char)(i >> 8) };
        q = SB(raw, 5); CHECK(kt_v6_dict_get(C, b, q, &v) && v.u.i == i); vdrop(q);
    }
    kt_drop(C, kt_v6_dict_header(b));
    kt_drop(C, kt_v6_dict_header(d));
    /* Float keys: -0.0 == 0.0, every NaN equal; the first representation stays */
    KtV6Dict *f = kt_v6_dict_new(C, O_FLOAT, KT_FLOAT, KT_INT);
    f = kt_v6_dict_put(C, f, kt_float(-0.0), kt_int(1));
    f = kt_v6_dict_put(C, f, kt_float(0.0), kt_int(2));
    f = kt_v6_dict_put(C, f, kt_float(dbits(UINT64_C(0xfff8000000000123))), kt_int(3));
    f = kt_v6_dict_put(C, f, kt_float(NAN), kt_int(4));
    f = kt_v6_dict_put(C, f, kt_float(dbits(UINT64_C(0x7ff0000000000001))), kt_int(5)); /* signalling NaN */
    f = kt_v6_dict_put(C, f, kt_float(1.5), kt_int(6));
    CHECK(kt_v6_dict_size(f) == 3);
    CHECK(kt_v6_dict_get(C, f, kt_float(0.0), &v) && v.u.i == 2);
    CHECK(kt_v6_dict_get(C, f, kt_float(-NAN), &v) && v.u.i == 5);
    {
        KtV6DictIter it; KtValue k; kt_v6_dict_iter(f, &it);
        CHECK(kt_v6_dict_iter_next(&it, &k, &v) && fbits(k.u.f) == UINT64_C(0x8000000000000000));
        CHECK(kt_v6_dict_iter_next(&it, &k, &v) && fbits(k.u.f) == UINT64_C(0xfff8000000000123));
    }
    f = kt_v6_dict_remove(C, f, kt_float(dbits(UINT64_C(0x7ff8000000000000))));
    f = kt_v6_dict_remove(C, f, kt_float(0.0));
    CHECK(kt_v6_dict_size(f) == 1 && kt_v6_dict_contains(C, f, kt_float(1.5)));
    kt_drop(C, kt_v6_dict_header(f));
    CHECK(live() == base);
}

static void test_dict_generic_and_collisions(void) {
    uint64_t base = live();
    /* tuple keys, hashed and ordered (no hash) */
    for (int ord = 0; ord < 2; ord++) {
        KtV6Dict *d = kt_v6_dict_new(C, ord ? O_TUPLE_NOHASH : O_TUPLE, KT_REF, KT_INT);
        for (int i = 0; i < 3000; i++) { char s[16]; snprintf(s, sizeof s, "s%d", i % 37); d = kt_v6_dict_put(C, d, T(i / 37, s), kt_int(i)); }
        for (int i = 0; i < 3000; i += 2) { char s[16]; snprintf(s, sizeof s, "s%d", i % 37); KtValue q = T(i / 37, s); d = kt_v6_dict_remove(C, d, q); vdrop(q); }
        for (int i = 0; i < 3000; i += 4) { char s[16]; snprintf(s, sizeof s, "s%d", i % 37); d = kt_v6_dict_put(C, d, T(i / 37, s), kt_int(-i)); }
        CHECK(kt_v6_dict_size(d) == 1500 + 750);
        /* order: the odd ids as first inserted, then the re-inserted ids */
        KtV6DictIter it; KtValue k, v; int n = 0, last = -1;
        kt_v6_dict_iter(d, &it);
        while (kt_v6_dict_iter_next(&it, &k, &v)) {
            int i = (int)(v.u.i < 0 ? -v.u.i : v.u.i);
            if (n == 1500) last = -1;
            CHECK((n < 1500) == (i % 2 == 1) && (n < 1500 || v.u.i <= 0));
            CHECK(i > last); last = i; n++;
            const KtValue *t = (const KtValue *)sto(k)->data;
            CHECK(t[0].u.i == i / 37);
        }
        CHECK(n == 2250);
        for (int i = 0; i < 3000; i++) {
            char s[16]; snprintf(s, sizeof s, "s%d", i % 37);
            KtValue q = T(i / 37, s);
            int f = kt_v6_dict_get(C, d, q, &v);
            CHECK(f == (i % 2 == 1 || i % 4 == 0));
            if (f) CHECK(v.u.i == (i % 4 == 0 ? -i : i));
            vdrop(q);
        }
        /* shared version of an ordered dict */
        kt_retain(C, kt_v6_dict_header(d));
        KtValue q = T(0, "s1");
        KtV6Dict *d2 = kt_v6_dict_remove(C, d, q);
        CHECK(kt_v6_dict_contains(C, d, q) && !kt_v6_dict_contains(C, d2, q));
        vdrop(q);
        kt_drop(C, kt_v6_dict_header(d2));
        kt_drop(C, kt_v6_dict_header(d));
    }
    /* adversarial: user hash with constant low bits, Int keys 2^32 apart */
    {
        KtV6Dict *d = kt_v6_dict_new(C, O_WEAK, KT_INT, KT_INT);
        KtV6Dict *e = kt_v6_dict_new(C, O_INT, KT_INT, KT_INT);
        for (int64_t i = 0; i < 20000; i++) {
            d = kt_v6_dict_put(C, d, kt_int(i), kt_int(i));
            e = kt_v6_dict_put(C, e, kt_int(i << 32), kt_int(i));
        }
        for (int64_t i = 0; i < 20000; i++) {
            KtValue v;
            CHECK(kt_v6_dict_get(C, d, kt_int(i), &v) && v.u.i == i);
            CHECK(kt_v6_dict_get(C, e, kt_int(i << 32), &v) && v.u.i == i);
        }
        kt_drop(C, kt_v6_dict_header(d)); kt_drop(C, kt_v6_dict_header(e));
    }
    /* a constant hash still works (linear probing; correctness only) */
    {
        KtV6Dict *d = kt_v6_dict_new(C, O_CONST, KT_INT, KT_INT);
        for (int64_t i = 0; i < 300; i++) d = kt_v6_dict_put(C, d, kt_int(i), kt_int(i));
        for (int64_t i = 0; i < 300; i += 2) d = kt_v6_dict_remove(C, d, kt_int(i));
        for (int64_t i = 0; i < 300; i++) CHECK(kt_v6_dict_contains(C, d, kt_int(i)) == (i % 2));
        kt_drop(C, kt_v6_dict_header(d));
    }
    CHECK(live() == base);
}

static void trap_dict_kind(KtCtx *c) {
    KtOrd *o = kt_ord_new(c, KT_KEY_INT, NULL, NULL, NULL, NULL);
    KtV6Dict *d = kt_v6_dict_new(c, o, KT_INT, KT_INT);
    d = kt_v6_dict_put(c, d, kt_float(1.0), kt_int(1));
}
static void trap_dict_val_kind(KtCtx *c) {
    KtOrd *o = kt_ord_new(c, KT_KEY_INT, NULL, NULL, NULL, NULL);
    KtV6Dict *d = kt_v6_dict_new(c, o, KT_INT, KT_INT);
    d = kt_v6_dict_put(c, d, kt_int(1), kt_float(1.0));
}
static void trap_dict_new_kind(KtCtx *c) {
    KtOrd *o = kt_ord_new(c, KT_KEY_STRING, NULL, NULL, NULL, NULL);
    (void)kt_v6_dict_new(c, o, KT_INT, KT_INT);
}
static void trap_dict_foreign(KtCtx *c) {
    KtStorage *s = kt_array_range(c, 0, 4);
    (void)kt_v6_dict_put(c, (KtV6Dict *)(void *)s, kt_int(1), kt_int(1));
}
static void trap_dict_eq_ref(KtCtx *c) {
    KtOrd *o = kt_ord_new(c, KT_KEY_INT, NULL, NULL, NULL, NULL);
    KtV6Dict *a = kt_v6_dict_new(c, o, KT_INT, KT_REF), *b = kt_v6_dict_new(c, o, KT_INT, KT_REF);
    a = kt_v6_dict_put(c, a, kt_int(1), kt_ref(&kt_str_new(c, "x", 1)->h));
    b = kt_v6_dict_put(c, b, kt_int(1), kt_ref(&kt_str_new(c, "x", 1)->h));
    (void)kt_v6_dict_eq(c, a, b, NULL, NULL); /* Ref values need a comparator */
}

/* ==========================================================================
 * SortedDict / Set
 * ========================================================================== */
enum { K_INT, K_FLOAT, K_STR, K_BYTES, K_TUPLE, K_NCLS };
static const char *const kname[K_NCLS] = { "int", "float", "string", "bytes", "tuple" };
static const KtOrd *kord(int cls) {
    switch (cls) { case K_INT: return O_INT; case K_FLOAT: return O_FLOAT; case K_STR: return O_STR; case K_BYTES: return O_BYTES; default: return O_TUPLE; }
}
/* Keys whose order is the order of id. Strings share a long prefix and tie
 * on the 8-byte head (forcing tail comparisons) in groups of 16. */
static KtValue mk(int cls, int64_t id) {
    char buf[96];
    switch (cls) {
    case K_INT: return kt_int(id * 7 - 1000);
    case K_FLOAT: return kt_float(id == 200 ? -0.0 : ((double)id - 200.0) * 0.5); /* -0.0 in place of 0.0 */
    case K_STR:
        snprintf(buf, sizeof buf, "ker/collections/\xce\xbb/%06llx-shared-middle-part-%x", (unsigned long long)(id >> 4), (unsigned)(id & 15));
        return S(buf);
    case K_BYTES: {
        unsigned char raw[12];
        for (int i = 0; i < 8; i++) raw[i] = (unsigned char)((uint64_t)id >> (56 - 8 * i));
        raw[8] = 0; raw[9] = 0; raw[10] = 'x'; raw[11] = 0;
        return SB(raw, 12);
    }
    default:
        snprintf(buf, sizeof buf, "t%03d", (int)(id % 1000));
        return T(id / 1000, buf);
    }
}
static int same_key(int cls, KtValue a, int64_t id) {
    KtValue b = mk(cls, id);
    int r = kt_v6_val_cmp(C, kord(cls), a, b) == 0;
    vdrop(b);
    return r;
}
/* Model: present[id], value = id * 3 + generation. */
static void sd_check(int cls, const KtV6SortedDict *d, const uint8_t *present, const int64_t *val, size_t K) {
    KtV6SortedIter it; KtValue k, v; size_t id = 0, n = 0;
    kt_v6_sdict_iter(d, &it);
    while (kt_v6_sdict_next(&it, &k, &v)) {
        while (id < K && !present[id]) id++;
        CHECK(id < K);
        CHECK(same_key(cls, k, (int64_t)id) && v.tag == KT_INT && v.u.i == val[id]);
        id++; n++;
    }
    while (id < K && !present[id]) id++;
    CHECK(id == K && n == kt_v6_sdict_size(d));
    if (n > 1) { /* B+ tree height: non-root nodes stay at least a third full */
        unsigned w = cls <= K_FLOAT ? 64 : 32;
        CHECK(kt_v6_sdict_height(d) <= 2.0 + log((double)n) / log((double)(w / 3)));
    }
    for (int t = 0; t < 40; t++) {
        int64_t q = (int64_t)rndn(K);
        KtValue qk = mk(cls, q);
        int f = kt_v6_sdict_get(d, qk, &v);
        CHECK(f == present[q]);
        if (f) CHECK(v.u.i == val[q]);
        vdrop(qk);
    }
    if (!n) { CHECK(!kt_v6_sdict_min(d, &k, &v) && !kt_v6_sdict_max(d, &k, &v)); return; }
    size_t lo = 0, hi = K - 1;
    while (!present[lo]) lo++;
    while (!present[hi]) hi--;
    CHECK(kt_v6_sdict_min(d, &k, &v) && same_key(cls, k, (int64_t)lo));
    CHECK(kt_v6_sdict_max(d, &k, &v) && same_key(cls, k, (int64_t)hi));
    for (int t = 0; t < 6; t++) { /* range [a, b) */
        int64_t a = (int64_t)rndn(K + 1), b = a + (int64_t)rndn(K / 4 + 2) - (t == 5); /* t == 5: may be empty or inverted */
        if (b < 0) b = 0;
        KtValue ka = mk(cls, a), kb = mk(cls, b);
        kt_v6_sdict_range(d, ka, kb, &it);
        size_t want = (size_t)a;
        while (kt_v6_sdict_next(&it, &k, &v)) {
            while (want < K && !present[want]) want++;
            CHECK(want < (size_t)b && want < K && same_key(cls, k, (int64_t)want));
            want++;
        }
        while (want < K && want < (size_t)b && !present[want]) want++;
        if (!(want >= (size_t)b || want >= K))
            fprintf(stderr, "range miss: cls=%s K=%zu n=%zu h=%u [%lld, %lld) stopped before %zu\n", kname[cls], K,
                    kt_v6_sdict_size(d), kt_v6_sdict_height(d), (long long)a, (long long)b, want);
        CHECK(want >= (size_t)b || want >= K);
        vdrop(ka); vdrop(kb);
    }
}
static void test_sdict_model(int cls, size_t K, size_t ops, int pattern) {
    uint64_t base = live();
    uint8_t *present = calloc(K, 1); int64_t *val = calloc(K, sizeof *val);
    uint8_t *sp = calloc(K, 1); int64_t *sv = calloc(K, sizeof *sv);
    CHECK(present && val && sp && sv);
    KtV6SortedDict *d = kt_v6_sdict_new(C, kord(cls)), *snap = NULL;
    for (size_t t = 0; t < ops; t++) {
        int64_t id; int ins;
        switch (pattern) {
        case 0: id = (int64_t)rndn(K); ins = rndn(10) < 6; break;          /* random mix */
        case 1: id = (int64_t)(t % K); ins = t < K; if (!ins) id = (int64_t)(K - 1 - t % K); break; /* ascending, then remove descending */
        default: id = (int64_t)(K - 1 - t % K); ins = t < K; if (!ins) id = (int64_t)(t % K); break; /* descending, then remove ascending */
        }
        if (ins) {
            int64_t v = id * 3 + (int64_t)(t & 1);
            d = kt_v6_sdict_put(C, d, mk(cls, id), kt_int(v));
            present[id] = 1; val[id] = v;
        } else {
            KtValue q = mk(cls, id);
            d = kt_v6_sdict_remove(C, d, q);
            vdrop(q);
            present[id] = 0;
        }
        if (t == ops / 2) {
            kt_retain(C, kt_v6_sdict_header(d)); snap = d;
            memcpy(sp, present, K); memcpy(sv, val, K * sizeof *val);
        }
        if (t % (ops / 4 + 1) == 0) sd_check(cls, d, present, val, K);
    }
    sd_check(cls, d, present, val, K);
    if (snap) { sd_check(cls, snap, sp, sv, K); kt_drop(C, kt_v6_sdict_header(snap)); }
    kt_drop(C, kt_v6_sdict_header(d));
    free(present); free(val); free(sp); free(sv);
    CHECK(live() == base);
}

static void test_sdict_edges(void) {
    uint64_t base = live();
    KtValue k, v;
    /* empty */
    KtV6SortedDict *d = kt_v6_sdict_new(C, O_INT);
    KtV6SortedIter it;
    kt_v6_sdict_iter(d, &it); CHECK(!kt_v6_sdict_next(&it, &k, &v));
    kt_v6_sdict_range(d, kt_int(0), kt_int(10), &it); CHECK(!kt_v6_sdict_next(&it, &k, &v));
    CHECK(!kt_v6_sdict_get(d, kt_int(1), &v) && kt_v6_sdict_height(d) == 0);
    CHECK(kt_v6_sdict_remove(C, d, kt_int(1)) == d);
    /* one element; unique overwrite allocates nothing */
    d = kt_v6_sdict_put(C, d, kt_int(5), kt_int(50));
    uint64_t a0 = allocs();
    d = kt_v6_sdict_put(C, d, kt_int(5), kt_int(51));
    CHECK(allocs() == a0);
    CHECK(kt_v6_sdict_get(d, kt_int(5), &v) && v.u.i == 51 && kt_v6_sdict_size(d) == 1);
    kt_v6_sdict_range(d, kt_int(5), kt_int(5), &it); CHECK(!kt_v6_sdict_next(&it, &k, &v));
    kt_v6_sdict_range(d, kt_int(6), kt_int(1), &it); CHECK(!kt_v6_sdict_next(&it, &k, &v));
    kt_v6_sdict_range(d, kt_int(5), kt_int(6), &it); CHECK(kt_v6_sdict_next(&it, &k, &v) && k.u.i == 5);
    d = kt_v6_sdict_remove(C, d, kt_int(5));
    CHECK(kt_v6_sdict_size(d) == 0 && !kt_v6_sdict_min(d, &k, &v));
    /* unique overwrite in a deep tree: 0 allocations */
    for (int64_t i = 0; i < 100000; i++) d = kt_v6_sdict_put(C, d, kt_int(i * 13 % 100003), kt_int(i));
    a0 = allocs();
    for (int64_t i = 0; i < 100000; i++) d = kt_v6_sdict_put(C, d, kt_int(i * 13 % 100003), kt_int(-i));
    CHECK(allocs() == a0 && kt_v6_sdict_height(d) >= 2);
    /* append-only growth, then shrinking from either end: min and max stay
     * exact after every step (no empty edge leaf survives a rebalance) */
    for (int end = 0; end < 2; end++) {
        KtV6SortedDict *g = kt_v6_sdict_new(C, end ? O_STR : O_INT);
        const int64_t n = end ? 3000 : 20000;
        for (int64_t i = 0; i < n; i++) {
            char b[24]; snprintf(b, sizeof b, "%06lld", (long long)i);
            g = kt_v6_sdict_put(C, g, end ? S(b) : kt_int(i), kt_int(i));
        }
        for (int64_t i = 0; i < n; i++) {
            int64_t gone = end ? i : n - 1 - i;
            char b[24]; snprintf(b, sizeof b, "%06lld", (long long)gone);
            KtValue q = end ? S(b) : kt_int(gone);
            g = kt_v6_sdict_remove(C, g, q);
            vdrop(q);
            if (i + 1 == n) { CHECK(!kt_v6_sdict_min(g, &k, &v)); break; }
            CHECK(kt_v6_sdict_min(g, &k, &v) && v.u.i == (end ? i + 1 : 0));
            CHECK(kt_v6_sdict_max(g, &k, &v) && v.u.i == (end ? n - 1 : n - 2 - i));
        }
        kt_drop(C, kt_v6_sdict_header(g));
    }
    /* wrong-kind lookups miss; range with a wrong-kind bound is empty */
    CHECK(!kt_v6_sdict_get(d, kt_float(1.0), &v));
    kt_v6_sdict_range(d, kt_float(0.0), kt_int(10), &it); CHECK(!kt_v6_sdict_next(&it, &k, &v));
    /* eq / cmp */
    KtV6SortedDict *e = kt_v6_sdict_new(C, O_INT);
    for (int64_t i = 99999; i >= 0; i--) e = kt_v6_sdict_put(C, e, kt_int(i * 13 % 100003), kt_int(-i));
    CHECK(kt_v6_sdict_eq(C, d, e, NULL, NULL) && kt_v6_sdict_cmp(C, d, e, NULL, NULL) == 0);
    e = kt_v6_sdict_put(C, e, kt_int(0), kt_int(1));
    CHECK(!kt_v6_sdict_eq(C, d, e, NULL, NULL) && kt_v6_sdict_cmp(C, d, e, NULL, NULL) < 0);
    kt_drop(C, kt_v6_sdict_header(e));
    kt_drop(C, kt_v6_sdict_header(d));
    /* Floats: total order, -0.0 == 0.0, NaNs equal and greatest */
    d = kt_v6_sdict_new(C, O_FLOAT);
    const double fs[] = { 3.0, -0.0, 0.0, NAN, -INFINITY, INFINITY, -1e-310, 1e-310, -NAN, 2.5 };
    for (size_t i = 0; i < sizeof fs / sizeof *fs; i++) d = kt_v6_sdict_put(C, d, kt_float(fs[i]), kt_int((int64_t)i));
    CHECK(kt_v6_sdict_size(d) == 8);
    {
        const double want[] = { -INFINITY, -1e-310, -0.0, 1e-310, 2.5, 3.0, INFINITY, NAN };
        size_t i = 0;
        kt_v6_sdict_iter(d, &it);
        while (kt_v6_sdict_next(&it, &k, &v)) { CHECK(i < 8 && kt_v6_float_eq(k.u.f, want[i])); i++; }
        CHECK(i == 8);
    }
    CHECK(kt_v6_sdict_get_entry(d, kt_float(0.0), &k, &v) && fbits(k.u.f) == UINT64_C(0x8000000000000000) && v.u.i == 2);
    CHECK(kt_v6_sdict_get(d, kt_float(dbits(UINT64_C(0x7ff0000000000042))), &v) && v.u.i == 8);
    CHECK(kt_v6_sdict_max(d, &k, &v) && fbits(k.u.f) == UINT64_C(0x7ff8000000000000));
    /* representations are per version: re-adding +0.0 / a payload NaN in a
     * copy leaves the snapshot's -0.0 and quiet NaN untouched */
    kt_retain(C, kt_v6_sdict_header(d));
    KtV6SortedDict *d2 = kt_v6_sdict_remove(C, d, kt_float(0.0));
    d2 = kt_v6_sdict_remove(C, d2, kt_float(NAN));
    d2 = kt_v6_sdict_put(C, d2, kt_float(0.0), kt_int(20));
    d2 = kt_v6_sdict_put(C, d2, kt_float(dbits(UINT64_C(0xfff0000000000777))), kt_int(30));
    CHECK(kt_v6_sdict_get_entry(d2, kt_float(-0.0), &k, &v) && fbits(k.u.f) == 0 && v.u.i == 20);
    CHECK(kt_v6_sdict_max(d2, &k, &v) && fbits(k.u.f) == UINT64_C(0xfff0000000000777) && v.u.i == 30);
    CHECK(kt_v6_sdict_get_entry(d, kt_float(0.0), &k, &v) && fbits(k.u.f) == UINT64_C(0x8000000000000000) && v.u.i == 2);
    {
        size_t seen = 0;
        kt_v6_sdict_iter(d2, &it);
        while (kt_v6_sdict_next(&it, &k, &v)) if (v.u.i == 20) { CHECK(fbits(k.u.f) == 0); seen++; }
        kt_v6_sdict_iter(d, &it);
        while (kt_v6_sdict_next(&it, &k, &v)) if (v.u.i == 2) { CHECK(fbits(k.u.f) == UINT64_C(0x8000000000000000)); seen++; }
        CHECK(seen == 2);
    }
    /* a bulk-built Float set keeps the representations too */
    {
        KtV6Set *s1 = kt_v6_set_new(C, O_FLOAT), *s2 = kt_v6_set_new(C, O_FLOAT);
        for (int i = 0; i < 300; i++) s1 = kt_v6_set_insert(C, s1, kt_float(i == 7 ? -0.0 : (double)(i - 7)));
        s1 = kt_v6_set_insert(C, s1, kt_float(dbits(UINT64_C(0x7ff0000000000999))));
        for (int i = 0; i < 300; i++) s2 = kt_v6_set_insert(C, s2, kt_float((double)(i * 2 - 7)));
        s1 = kt_v6_set_union(C, s1, s2); /* comparable sizes: merged and bulk-built */
        KtValue e;
        CHECK(kt_v6_sdict_get_entry(s1, kt_float(0.0), &e, NULL) && fbits(e.u.f) == UINT64_C(0x8000000000000000));
        CHECK(kt_v6_sdict_max(s1, &e, NULL) && fbits(e.u.f) == UINT64_C(0x7ff0000000000999));
        kt_drop(C, kt_v6_sdict_header(s1)); kt_drop(C, kt_v6_sdict_header(s2));
    }
    kt_drop(C, kt_v6_sdict_header(d2));
    kt_drop(C, kt_v6_sdict_header(d));
    /* Strings: prefixes of each other, empty string, NULs, UTF-8, keep first key */
    d = kt_v6_sdict_new(C, O_STR);
    const char *ss[] = { "abc", "ab", "", "abcd", "abd", "a", "\xc3\xa9t\xc3\xa9", "abcdefghijklmnopq", "abcdefghijklmnopr", "abcdefghijklmnop", "zz" };
    for (size_t i = 0; i < sizeof ss / sizeof *ss; i++) d = kt_v6_sdict_put(C, d, S(ss[i]), kt_int((int64_t)i));
    d = kt_v6_sdict_put(C, d, kt_ref(&kt_str_new(C, "ab\0", 3)->h), kt_int(100));
    KtValue dup = S("abd"); const KtHeader *orig;
    CHECK(kt_v6_sdict_get_entry(d, dup, &k, &v) && v.u.i == 4);
    orig = k.u.p;
    d = kt_v6_sdict_put(C, d, dup, kt_int(44));
    CHECK(kt_v6_sdict_get_entry(d, k, &k, &v) && k.u.p == orig && v.u.i == 44);
    {
        const char *want[] = { "", "a", "ab", "ab\0", "abc", "abcd", "abcdefghijklmnop", "abcdefghijklmnopq", "abcdefghijklmnopr", "abd", "zz", "\xc3\xa9t\xc3\xa9" };
        const size_t wl[] = { 0, 1, 2, 3, 3, 4, 16, 17, 17, 3, 2, 5 };
        size_t i = 0;
        kt_v6_sdict_iter(d, &it);
        while (kt_v6_sdict_next(&it, &k, &v)) {
            CHECK(i < 12 && sto(k)->bytes == wl[i] && !memcmp(sto(k)->data, want[i], wl[i]));
            i++;
        }
        CHECK(i == 12);
    }
    kt_drop(C, kt_v6_sdict_header(d));
    /* many keys sharing a 40-byte prefix that later diverge early */
    d = kt_v6_sdict_new(C, O_STR);
    for (int i = 0; i < 5000; i++) {
        char buf[96]; snprintf(buf, sizeof buf, "%s%05d", i % 50 ? "common/prefix/that/is/forty/bytes/long//" : "", (i * 7919) % 5000);
        d = kt_v6_sdict_put(C, d, S(buf), kt_int(i));
    }
    {
        KtValue prev = kt_unit(); size_t n = 0;
        kt_v6_sdict_iter(d, &it);
        while (kt_v6_sdict_next(&it, &k, &v)) { if (n) CHECK(kt_v6_val_cmp(C, O_STR, prev, k) < 0); prev = k; n++; }
        CHECK(n == kt_v6_sdict_size(d));
    }
    for (int i = 0; i < 5000; i++) {
        char buf[96]; snprintf(buf, sizeof buf, "%s%05d", i % 50 ? "common/prefix/that/is/forty/bytes/long//" : "", (i * 7919) % 5000);
        KtValue q = S(buf); CHECK(kt_v6_sdict_get(d, q, &v) && v.u.i == i); vdrop(q);
    }
    CHECK(kt_v6_sdict_size(d) == 5000);
    kt_drop(C, kt_v6_sdict_header(d));
    CHECK(live() == base);
}

/* ---- Set ---- */
static KtV6Set *set_from(int cls, const uint8_t *bits, size_t K) {
    KtV6Set *s = kt_v6_set_new(C, kord(cls));
    for (size_t i = 0; i < K; i++) if (bits[i]) s = kt_v6_set_insert(C, s, mk(cls, (int64_t)i));
    return s;
}
static void set_check(int cls, const KtV6Set *s, const uint8_t *bits, size_t K) {
    KtV6SortedIter it; KtValue k; size_t id = 0, n = 0;
    kt_v6_sdict_iter(s, &it);
    while (kt_v6_sdict_next(&it, &k, NULL)) {
        while (id < K && !bits[id]) id++;
        CHECK(id < K && same_key(cls, k, (int64_t)id));
        id++; n++;
    }
    while (id < K && !bits[id]) id++;
    CHECK(id == K && n == kt_v6_set_size(s));
}
static void test_set_ops(int cls, size_t K, unsigned pa, unsigned pb) {
    uint64_t base = live();
    uint8_t *a = calloc(K, 1), *b = calloc(K, 1), *r = calloc(K, 1);
    CHECK(a && b && r);
    for (size_t i = 0; i < K; i++) { a[i] = rndn(100) < pa; b[i] = rndn(100) < pb; }
    KtV6Set *A = set_from(cls, a, K), *B = set_from(cls, b, K);
    for (int op = 0; op < 3; op++) {
        for (size_t i = 0; i < K; i++) r[i] = op == 0 ? (a[i] | b[i]) : op == 1 ? (a[i] & b[i]) : (a[i] & !b[i]);
        kt_retain(C, kt_v6_sdict_header(A));
        KtV6Set *R = op == 0 ? kt_v6_set_union(C, A, B) : op == 1 ? kt_v6_set_intersection(C, A, B) : kt_v6_set_difference(C, A, B);
        set_check(cls, R, r, K);
        set_check(cls, A, a, K); /* a was shared: unchanged */
        KtV6Set *R2 = set_from(cls, r, K);
        CHECK(kt_v6_set_eq(C, R, R2));
        CHECK(kt_v6_set_is_subset(C, R, op == 0 ? R2 : A) && (op == 0 ? kt_v6_set_is_subset(C, A, R) : 1));
        if (op != 0) CHECK(kt_v6_set_is_subset(C, R, A));
        kt_drop(C, kt_v6_sdict_header(R)); kt_drop(C, kt_v6_sdict_header(R2));
    }
    /* union keeps a's element representation */
    if (cls == K_STR) {
        for (size_t i = 0; i < K; i++) if (a[i] && b[i]) {
            KtValue q = mk(cls, (int64_t)i), ka, kr;
            CHECK(kt_v6_sdict_get_entry(A, q, &ka, NULL));
            kt_retain(C, kt_v6_sdict_header(A));
            KtV6Set *U = kt_v6_set_union(C, A, B);
            CHECK(kt_v6_sdict_get_entry(U, q, &kr, NULL) && kr.u.p == ka.u.p);
            kt_drop(C, kt_v6_sdict_header(U)); vdrop(q);
            break;
        }
    }
    /* self operations */
    kt_retain(C, kt_v6_sdict_header(A)); kt_retain(C, kt_v6_sdict_header(A));
    KtV6Set *U = kt_v6_set_union(C, A, A);
    CHECK(kt_v6_set_eq(C, U, A));
    kt_drop(C, kt_v6_sdict_header(U));
    U = kt_v6_set_difference(C, A, A);
    CHECK(kt_v6_set_size(U) == 0);
    U = kt_v6_set_union(C, U, B); /* empty a shares b */
    CHECK(U == B && kt_v6_set_eq(C, U, B));
    kt_drop(C, kt_v6_sdict_header(U));
    kt_drop(C, kt_v6_sdict_header(A)); kt_drop(C, kt_v6_sdict_header(B));
    free(a); free(b); free(r);
    CHECK(live() == base);
}
static void test_set_misc(void) {
    uint64_t base = live();
    KtV6Set *a = kt_v6_set_new(C, O_INT), *b = kt_v6_set_new(C, O_INT);
    for (int64_t i = 0; i < 1000; i++) a = kt_v6_set_insert(C, a, kt_int(i));
    for (int64_t i = 999; i >= 0; i--) b = kt_v6_set_insert(C, b, kt_int(i));
    b = kt_v6_set_insert(C, b, kt_int(5)); /* already present */
    CHECK(kt_v6_set_eq(C, a, b) && kt_v6_set_size(b) == 1000);
    b = kt_v6_set_remove(C, b, kt_int(500));
    CHECK(!kt_v6_set_eq(C, a, b) && kt_v6_set_is_subset(C, b, a) && !kt_v6_set_is_subset(C, a, b));
    CHECK(kt_v6_set_contains(a, kt_int(500)) && !kt_v6_set_contains(b, kt_int(500)));
    b = kt_v6_set_insert(C, b, kt_int(500));
    CHECK(kt_v6_set_eq(C, a, b));
    kt_drop(C, kt_v6_sdict_header(a)); kt_drop(C, kt_v6_sdict_header(b));
    CHECK(live() == base);
}
static void trap_sdict_kind(KtCtx *c) {
    KtOrd *o = kt_ord_new(c, KT_KEY_STRING, NULL, NULL, NULL, NULL);
    KtV6SortedDict *d = kt_v6_sdict_new(c, o);
    (void)kt_v6_sdict_put(c, d, kt_int(1), kt_int(1));
}
static void trap_set_incompatible(KtCtx *c) {
    KtOrd *o = kt_ord_new(c, KT_KEY_INT, NULL, NULL, NULL, NULL), *p = kt_ord_new(c, KT_KEY_FLOAT, NULL, NULL, NULL, NULL);
    KtV6Set *a = kt_v6_set_new(c, o), *b = kt_v6_set_new(c, p);
    (void)kt_v6_set_union(c, a, b);
}

/* ==========================================================================
 * Array::sort
 * ========================================================================== */
static int cmp_i64(const void *a, const void *b) { int64_t x = *(const int64_t *)a, y = *(const int64_t *)b; return (x > y) - (x < y); }
static void fill_pattern(int64_t *a, size_t n, int pat) {
    for (size_t i = 0; i < n; i++) {
        switch (pat) {
        case 0: a[i] = (int64_t)rnd(); break;                       /* random */
        case 1: a[i] = (int64_t)i; break;                           /* sorted */
        case 2: a[i] = (int64_t)(n - i); break;                     /* reverse */
        case 3: a[i] = 7; break;                                    /* all equal */
        case 4: a[i] = (int64_t)rndn(16); break;                    /* duplicate-heavy */
        case 5: a[i] = (int64_t)(i < n / 2 ? i : n - i); break;     /* organ pipe */
        case 6: a[i] = (int64_t)(i % 100); break;                   /* sawtooth */
        case 7: a[i] = (int64_t)(i ^ (rndn(8) ? 0 : 1)); break;     /* nearly sorted */
        default: a[i] = (int64_t)(rndn(3) ? i : rnd() % (n + 1)); break; /* sorted runs with noise */
        }
    }
}
static void test_array_sort_i64(void) {
    uint64_t base = live();
    const size_t sizes[] = { 0, 1, 2, 3, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1000, 4097, 100000 };
    for (size_t si = 0; si < sizeof sizes / sizeof *sizes; si++)
        for (int pat = 0; pat < 9; pat++) {
            size_t n = sizes[si];
            int64_t *ref = malloc((n ? n : 1) * sizeof *ref);
            CHECK(ref);
            fill_pattern(ref, n, pat);
            KtStorage *a = kt_array_new_i64(C, ref, n);
            qsort(ref, n, sizeof *ref, cmp_i64);
            uint64_t a0 = allocs();
            KtStorage *s = kt_v6_array_sort(C, a, NULL);
            CHECK(s == a); /* unique: in place */
            if (pat == 1 || pat == 2 || pat == 3) CHECK(allocs() == a0); /* no scratch on presorted runs */
            CHECK(s->bytes == n * 8 && (!n || !memcmp(s->data, ref, n * 8)));
            kt_drop(C, &s->h);
            free(ref);
        }
    /* shared: a sorted copy; the original is untouched */
    int64_t raw[5] = { 5, 1, 4, 2, 3 };
    KtStorage *a = kt_array_new_i64(C, raw, 5);
    kt_retain(C, &a->h);
    KtStorage *s = kt_v6_array_sort(C, a, NULL);
    CHECK(s != a && !memcmp(a->data, raw, sizeof raw));
    CHECK(((int64_t *)s->data)[0] == 1 && ((int64_t *)s->data)[4] == 5);
    kt_drop(C, &s->h);
    s = kt_v6_array_sort(C, a, NULL); /* now unique */
    CHECK(s == a && ((int64_t *)s->data)[2] == 3);
    kt_retain(C, &s->h);
    CHECK(kt_v6_array_sort(C, s, NULL) == s); /* shared but already sorted: no copy */
    kt_drop(C, &s->h); kt_drop(C, &s->h);
    /* --no-reuse copies */
    kt_ctx_set_storage_reuse(C, 0);
    a = kt_array_new_i64(C, raw, 5);
    s = kt_v6_array_sort(C, a, NULL);
    CHECK(s != a && ((int64_t *)s->data)[0] == 1);
    kt_drop(C, &s->h);
    kt_ctx_set_storage_reuse(C, 1);
    /* signed extremes, and a shared random array (sorted copy, original kept) */
    {
        const int64_t ext[] = { INT64_MIN, INT64_MIN + 1, -256, -1, 0, 1, 255, 256, INT64_MAX - 1, INT64_MAX };
        const size_t n = 3000;
        int64_t *x = malloc(n * sizeof *x), *ref = malloc(n * sizeof *ref);
        CHECK(x && ref);
        for (int round = 0; round < 2; round++) {
            for (size_t i = 0; i < n; i++) x[i] = round ? (int64_t)rnd() : ext[rndn(10)];
            memcpy(ref, x, n * sizeof *x);
            qsort(ref, n, sizeof *ref, cmp_i64);
            a = kt_array_new_i64(C, x, n);
            kt_retain(C, &a->h);
            s = kt_v6_array_sort(C, a, NULL);
            CHECK(s != a && !memcmp(a->data, x, n * 8) && !memcmp(s->data, ref, n * 8));
            kt_drop(C, &s->h);
            s = kt_v6_array_sort(C, a, NULL); /* unique now: in place */
            CHECK(s == a && !memcmp(s->data, ref, n * 8));
            kt_drop(C, &s->h);
        }
        free(x); free(ref);
    }
    CHECK(live() == base);
}
static void test_array_sort_f64(void) {
    uint64_t base = live();
    const uint64_t sp[] = { 0, UINT64_C(0x8000000000000000), UINT64_C(0x7ff8000000000000), UINT64_C(0xfff8000000000001),
                            UINT64_C(0x7ff0000000000000), UINT64_C(0xfff0000000000000), UINT64_C(0x7ff0000000000005) };
    const size_t sizes[] = { 2, 33, 200, 5000 };
    /* mode 0 random (radix), 1 nearly sorted (Timsort), 2 random and shared (sorted copy) */
    for (size_t si = 0; si < sizeof sizes / sizeof *sizes; si++)
        for (int mode = 0; mode < 3; mode++) {
            const size_t n = sizes[si];
            double *x = malloc(n * sizeof *x);
            CHECK(x);
            for (size_t i = 0; i < n; i++)
                x[i] = mode == 1 ? (rndn(30) ? (double)i * 0.25 - 100 : dbits(sp[rndn(7)]))
                                 : rndn(4) ? (double)((int64_t)rndn(200) - 100) * 0.25 : dbits(sp[rndn(7)]);
            /* A shared, already sorted input may be returned unchanged. */
            if (mode == 2) { x[0] = 1.0; x[1] = -1.0; }
            KtStorage *a = kt_array_new_f64(C, x, n);
            if (mode == 2) kt_retain(C, &a->h);
            KtStorage *s = kt_v6_array_sort(C, a, NULL);
            CHECK(mode == 2 ? s != a && !memcmp(a->data, x, n * 8) : s == a);
            const uint64_t *r = (const uint64_t *)s->data;
            /* Check ordering and stability against the original bits. */
            for (size_t i = 1; i < n; i++) CHECK(kt_float_order(dbits(r[i - 1])) <= kt_float_order(dbits(r[i])));
            /* stability: within each equal class the original bit sequence is kept */
            for (size_t i = 0; i < n; i++) {
                if (i && kt_float_order(dbits(r[i])) == kt_float_order(dbits(r[i - 1]))) continue;
                uint64_t cls = kt_float_order(dbits(r[i]));
                size_t q = i;
                for (size_t j = 0; j < n; j++) if (kt_float_order(x[j]) == cls) { CHECK(r[q] == fbits(x[j])); q++; }
            }
            kt_drop(C, &s->h);
            if (mode == 2) kt_drop(C, &a->h);
            free(x);
        }
    CHECK(live() == base);
}
/* Int and Float sorts stay within the documented scratch of n/2 + 1 words:
 * a context memory limit leaves just that much headroom (plus a header). */
typedef struct { KtStorage *in, *out; } BudgetRun;
static void budget_entry(KtCtx *c, void *arg) { BudgetRun *b = arg; b->out = kt_v6_array_sort(c, b->in, NULL); }
static void test_array_sort_budget(void) {
    const size_t n = 100001;
    int64_t *x = malloc(n * sizeof *x);
    CHECK(x);
    for (int f = 0; f < 2; f++)
        for (int pat = 0; pat < 4; pat++) { /* random, nearly sorted, sorted runs with noise, random shared */
            KtCtx *c = kt_ctx_new();
            fill_pattern(x, n, pat == 0 || pat == 3 ? 0 : pat == 1 ? 7 : 8);
            if (f) for (size_t i = 0; i < n; i++) { double d = (double)x[i] * 0x1p-40; memcpy(&x[i], &d, 8); }
            BudgetRun b;
            b.in = f ? kt_array_new_f64(c, (const double *)(const void *)x, n) : kt_array_new_i64(c, x, n);
            if (pat == 3) kt_retain(c, &b.in->h);
            size_t head = (n / 2 + 1) * 8 + 1024 + (pat == 3 ? n * 8 + 1024 : 0);
            kt_ctx_set_memory_limit(c, (size_t)kt_stats(c).live_bytes + head);
            int ok = kt_ctx_run(c, budget_entry, &b) == K_OK;
            CHECK(ok);
            if (ok) {
                const uint64_t *r = (const uint64_t *)b.out->data;
                for (size_t i = 1; i < n; i++)
                    CHECK(f ? kt_float_order(dbits(r[i - 1])) <= kt_float_order(dbits(r[i])) : (int64_t)r[i - 1] <= (int64_t)r[i]);
                CHECK((pat == 3) == (b.out != b.in));
                kt_drop(c, &b.out->h);
                if (pat == 3) kt_drop(c, &b.in->h);
            }
            kt_ctx_free(c);
        }
    free(x);
}
static void test_array_sort_val(void) {
    uint64_t base = live();
    /* stability and comparison counts with a generic Ord */
    const size_t sizes[] = { 0, 1, 2, 64, 65, 1000, 30000 };
    for (size_t si = 0; si < sizeof sizes / sizeof *sizes; si++)
        for (int pat = 0; pat < 9; pat++) {
            size_t n = sizes[si];
            int64_t *keys = malloc((n ? n : 1) * sizeof *keys);
            KtValue *v = malloc((n ? n : 1) * sizeof *v);
            CHECK(keys && v);
            fill_pattern(keys, n, pat);
            for (size_t i = 0; i < n; i++) v[i] = kt_int(((keys[i] & 0x3ffffffffff) << 20) | (int64_t)i);
            KtStorage *a = kt_array_new_val(C, v, n);
            g_cmps = 0;
            a = kt_v6_array_sort(C, a, O_HI);
            if ((pat == 1 || pat == 3) && n) CHECK(g_cmps <= 2 * n); /* O(n): scan + run detection */
            if (pat == 2 && n) CHECK(g_cmps <= 2 * n);
            const KtValue *o = (const KtValue *)a->data;
            for (size_t i = 1; i < n; i++) {
                int64_t p = o[i - 1].u.i >> 20, q = o[i].u.i >> 20;
                CHECK(p < q || (p == q && (o[i - 1].u.i & 0xfffff) < (o[i].u.i & 0xfffff)));
            }
            kt_drop(C, &a->h);
            free(keys); free(v);
        }
    /* strings with refcounts, sorted by a String Ord */
    {
        const size_t n = 3000;
        KtValue *v = malloc(n * sizeof *v);
        CHECK(v);
        for (size_t i = 0; i < n; i++) { char b[32]; snprintf(b, sizeof b, "s%05u\xe2\x82\xac", (unsigned)((i * 7919) % n)); v[i] = S(b); }
        KtStorage *a = kt_array_new_val(C, v, n);
        for (size_t i = 0; i < n; i++) vdrop(v[i]);
        kt_retain(C, &a->h);
        KtStorage *s = kt_v6_array_sort(C, a, O_STR);
        CHECK(s != a);
        const KtValue *o = (const KtValue *)s->data;
        for (size_t i = 0; i < n; i++) { char b[32]; snprintf(b, sizeof b, "s%05u\xe2\x82\xac", (unsigned)i); CHECK(str_is(o[i], b)); }
        kt_drop(C, &a->h); kt_drop(C, &s->h);
        free(v);
    }
    /* default order on mixed Unit/Int/Float */
    {
        KtValue v[6] = { kt_float(1.0), kt_int(3), kt_unit(), kt_float(NAN), kt_int(-2), kt_float(-0.0) };
        KtStorage *a = kt_array_new_val(C, v, 6);
        a = kt_v6_array_sort(C, a, NULL);
        const KtValue *o = (const KtValue *)a->data;
        CHECK(o[0].tag == KT_UNIT && o[1].u.i == -2 && o[2].u.i == 3);
        CHECK(o[3].tag == KT_FLOAT && fbits(o[3].u.f) == UINT64_C(0x8000000000000000) && o[4].u.f == 1.0 && isnan(o[5].u.f));
        kt_drop(C, &a->h);
    }
    CHECK(live() == base);
}
static void trap_sort_ref_default(KtCtx *c) {
    KtValue v[2] = { kt_ref(&kt_str_new(c, "b", 1)->h), kt_ref(&kt_str_new(c, "a", 1)->h) };
    (void)kt_v6_array_sort(c, kt_array_new_val(c, v, 2), NULL);
}
static void trap_sort_kind(KtCtx *c) {
    KtOrd *o = kt_ord_new(c, KT_KEY_INT, NULL, NULL, NULL, NULL);
    KtValue v[2] = { kt_int(1), kt_float(2.0) };
    (void)kt_v6_array_sort(c, kt_array_new_val(c, v, 2), o);
}
static void trap_sort_dtype(KtCtx *c) {
    (void)kt_v6_array_sort(c, kt_str_new(c, "ba", 2), NULL);
}

/* ==========================================================================
 * List::sort
 * ========================================================================== */
static KtCons *list_from(const int64_t *a, size_t n, KtHeader *tail) {
    KtHeader *l = tail;
    for (size_t i = n; i-- > 0;) l = &kt_cons(C, l, a[i])->h;
    return (KtCons *)(void *)l;
}
static size_t list_len(const KtCons *l) { size_t n = 0; for (; l; l = (const KtCons *)(const void *)l->tail) n++; return n; }
static void test_list_sort(void) {
    uint64_t base = live();
    const size_t sizes[] = { 0, 1, 2, 3, 64, 65, 1000, 100000 };
    for (size_t si = 0; si < sizeof sizes / sizeof *sizes; si++)
        for (int pat = 0; pat < 9; pat++) {
            size_t n = sizes[si];
            int64_t *ref = malloc((n ? n : 1) * sizeof *ref);
            CHECK(ref);
            fill_pattern(ref, n, pat);
            KtCons *l = list_from(ref, n, NULL);
            qsort(ref, n, sizeof *ref, cmp_i64);
            uint64_t a0 = allocs();
            l = kt_v6_cons_sort(C, l);
            CHECK(allocs() == a0); /* unique list: cells relinked, 0 allocations */
            size_t i = 0;
            for (const KtCons *p = l; p; p = (const KtCons *)(const void *)p->tail, i++) CHECK(i < n && p->head == ref[i]);
            CHECK(i == n);
            if (l) kt_drop(C, &l->h);
            free(ref);
        }
    /* stability and O(n) on sorted / strictly reverse input (generic Ord) */
    for (int pat = 0; pat < 9; pat++) {
        const size_t n = 20000;
        int64_t *k = malloc(n * sizeof *k);
        CHECK(k);
        fill_pattern(k, n, pat);
        for (size_t i = 0; i < n; i++) k[i] = ((k[i] & 0x3ffffffffff) << 20) | (int64_t)i;
        KtHeader *l = &list_from(k, n, NULL)->h;
        g_cmps = 0;
        l = kt_v6_list_sort(C, l, &kt_v6_cons_layout, O_HI);
        if (pat == 1 || pat == 2 || pat == 3) CHECK(g_cmps < n);
        size_t i = 0; const KtCons *p = (const KtCons *)(const void *)l, *prev = NULL;
        for (; p; prev = p, p = (const KtCons *)(const void *)p->tail, i++)
            if (prev) CHECK((prev->head >> 20) < (p->head >> 20) || ((prev->head >> 20) == (p->head >> 20) && (prev->head & 0xfffff) < (p->head & 0xfffff)));
        CHECK(i == n);
        kt_drop(C, l);
        free(k);
    }
    /* shared list: a sorted copy, the original unchanged */
    {
        const int64_t raw[] = { 4, 2, 9, 1, 1, 7, 3 };
        KtCons *l = list_from(raw, 7, NULL);
        kt_retain(C, &l->h);
        KtCons *s = kt_v6_cons_sort(C, l);
        size_t i = 0;
        for (const KtCons *p = l; p; p = (const KtCons *)(const void *)p->tail) CHECK(p->head == raw[i++]);
        const int64_t want[] = { 1, 1, 2, 3, 4, 7, 9 };
        i = 0;
        for (const KtCons *p = s; p; p = (const KtCons *)(const void *)p->tail) CHECK(p->head == want[i++]);
        kt_drop(C, &l->h); kt_drop(C, &s->h);
    }
    /* unique prefix on a shared suffix: prefix reused, suffix copied */
    {
        const int64_t suf[] = { 50, 10, 30 }, pre[] = { 40, 20, 60, 0 };
        KtCons *tail = list_from(suf, 3, NULL);
        kt_retain(C, &tail->h); /* someone else holds the suffix */
        KtCons *l = list_from(pre, 4, &tail->h);
        const KtCons *first = l;
        uint64_t a0 = allocs();
        KtCons *s = kt_v6_cons_sort(C, l);
        CHECK(allocs() - a0 == 3);
        CHECK(list_len(s) == 7 && s->head == 0);
        int saw_first = 0;
        for (const KtCons *p = s; p; p = (const KtCons *)(const void *)p->tail) saw_first |= p == first;
        CHECK(saw_first);
        size_t i = 0;
        for (const KtCons *p = tail; p; p = (const KtCons *)(const void *)p->tail) CHECK(p->head == suf[i++]);
        kt_drop(C, &s->h); kt_drop(C, &tail->h);
    }
    CHECK(live() == base);
}
/* A user list type: Cons cells (tag 1) with a strong String head and a
 * strong tail, ended by a Nil cell (tag 2) that must stay the terminator. */
typedef struct { KtHeader h; KtHeader *tail; KtHeader *head; } UCell;
typedef struct { KtHeader h; KtHeader *tail; int64_t k; int64_t seq; } PairCell;
static int cmp_pair_cell(KtValue a, KtValue b, const void *env) {
    (void)env;
    const PairCell *pa = (const PairCell *)(const void *)a.u.p;
    const PairCell *pb = (const PairCell *)(const void *)b.u.p;
    return (pa->k > pb->k) - (pa->k < pb->k);
}
static void test_list_sort_user_cells(void) {
    KtCtx *saved = C;
    C = kt_ctx_new();
    KtTypeDesc descs[KT_D_BUILTIN_COUNT + 1];
    memset(descs, 0, sizeof descs);
    descs[KT_D_BUILTIN_COUNT].bytes = sizeof(UCell);
    descs[KT_D_BUILTIN_COUNT].align = 8;
    descs[KT_D_BUILTIN_COUNT].nstrong = 2;
    descs[KT_D_BUILTIN_COUNT].scan_kind = KT_SCAN_FIXED;
    KtImage img = { descs, KT_D_BUILTIN_COUNT + 1 };
    kt_ctx_set_image(C, &img);
    KtOrd *os = kt_ord_new(C, KT_KEY_STRING, NULL, NULL, NULL, NULL);
    uint64_t base = live();
    KtV6ListLayout lay;
    lay.tail_off = (uint32_t)offsetof(UCell, tail); lay.head_off = (uint32_t)offsetof(UCell, head);
    lay.cons_tag = 1; lay.head_kind = KT_V6_HEAD_REF;
    for (int shared = 0; shared < 2; shared++) {
        UCell *nil = (UCell *)(void *)kt_alloc(C, KT_D_BUILTIN_COUNT, 2);
        nil->tail = NULL; nil->head = NULL;
        KtHeader *l = &nil->h;
        const size_t n = 500;
        for (size_t i = 0; i < n; i++) {
            char b[32]; snprintf(b, sizeof b, "k%04u", (unsigned)((i * 37) % n));
            UCell *c = (UCell *)(void *)kt_alloc(C, KT_D_BUILTIN_COUNT, 1);
            c->tail = l; c->head = &kt_str_new(C, b, strlen(b))->h;
            l = &c->h;
        }
        if (shared) kt_retain(C, l);
        KtHeader *s = kt_v6_list_sort(C, l, &lay, os);
        size_t i = 0; const UCell *p = (const UCell *)(const void *)s;
        for (; p->h.tag == 1; p = (const UCell *)(const void *)p->tail, i++) {
            char b[32]; snprintf(b, sizeof b, "k%04u", (unsigned)i);
            CHECK(sto(kt_ref(p->head))->bytes == 5 && !memcmp(sto(kt_ref(p->head))->data, b, 5));
        }
        CHECK(i == n && p == nil && p->h.tag == 2);
        if (shared) {
            CHECK(s != l);
            i = 0;
            for (const UCell *q = (const UCell *)(const void *)l; q->h.tag == 1; q = (const UCell *)(const void *)q->tail) i++;
            CHECK(i == n);
            kt_drop(C, l);
        }
        kt_drop(C, s);
        CHECK(live() == base);
    }
    kt_drop(C, &os->h);
    /* Inline Pod pair head via KT_V6_HEAD_CELL: 0 allocs unique, stable, shared preserved. */
    {
        KtTypeDesc pdescs[KT_D_BUILTIN_COUNT + 1];
        memset(pdescs, 0, sizeof pdescs);
        pdescs[KT_D_BUILTIN_COUNT].bytes = sizeof(PairCell);
        pdescs[KT_D_BUILTIN_COUNT].align = _Alignof(PairCell);
        pdescs[KT_D_BUILTIN_COUNT].nstrong = 1;
        pdescs[KT_D_BUILTIN_COUNT].scan_kind = KT_SCAN_FIXED;
        KtImage pimg = { pdescs, KT_D_BUILTIN_COUNT + 1 };
        kt_ctx_set_image(C, &pimg);
        KtV6ListLayout play = {
            (uint32_t)offsetof(PairCell, tail),
            (uint32_t)offsetof(PairCell, k),
            1u,
            (uint16_t)KT_V6_HEAD_CELL
        };
        KtOrd pord;
        memset(&pord, 0, sizeof pord);
        pord.h.desc_id = KT_D_ORD;
        pord.kind = KT_KEY_GENERIC;
        pord.cmp = cmp_pair_cell;
        uint64_t pbase = live();
        for (int shared = 0; shared < 2; shared++) {
            PairCell *nil = (PairCell *)(void *)kt_alloc(C, KT_D_BUILTIN_COUNT, 0);
            nil->tail = NULL; nil->k = 0; nil->seq = 0;
            KtHeader *l = &nil->h;
            const size_t n = 400;
            for (size_t i = n; i > 0; i--) {
                size_t idx = i - 1;
                PairCell *c = (PairCell *)(void *)kt_alloc(C, KT_D_BUILTIN_COUNT, 1);
                c->tail = l; c->k = (int64_t)((idx * 37) % 17); c->seq = (int64_t)idx;
                l = &c->h;
            }
            if (shared) kt_retain(C, l);
            uint64_t a0 = allocs();
            KtHeader *s = kt_v6_list_sort(C, l, &play, &pord);
            if (!shared) CHECK(allocs() == a0);
            size_t cnt = 0;
            const PairCell *prev = NULL;
            for (const PairCell *p = (const PairCell *)(const void *)s; p->h.tag == 1;
                 prev = p, p = (const PairCell *)(const void *)p->tail, cnt++) {
                if (prev) CHECK(prev->k < p->k || (prev->k == p->k && prev->seq < p->seq));
            }
            CHECK(cnt == n);
            if (shared) {
                size_t j = 0;
                for (const PairCell *q = (const PairCell *)(const void *)l; q->h.tag == 1;
                     q = (const PairCell *)(const void *)q->tail, j++) {
                    CHECK(q->seq == (int64_t)j);
                }
                CHECK(j == n);
                kt_drop(C, l);
            }
            kt_drop(C, s);
            CHECK(live() == pbase);
        }
    }
    kt_ctx_free(C);
    C = saved;
}
static void trap_list_layout(KtCtx *c) {
    KtCons *l = kt_cons(c, NULL, 1);
    KtV6ListLayout bad = kt_v6_cons_layout;
    bad.tail_off = 24; /* the head field: not a strong pointer */
    (void)kt_v6_list_sort(c, &l->h, &bad, NULL);
}

/* ==========================================================================
 * Two-Way substring search
 * ========================================================================== */
static int64_t naive_find(const unsigned char *h, size_t n, const unsigned char *x, size_t m) {
    if (m > n) return -1;
    for (size_t i = 0; i + m <= n; i++) if (!m || !memcmp(h + i, x, m)) return (int64_t)i;
    return -1;
}
static void test_search(void) {
    uint64_t base = live();
    unsigned char h[600], x[64];
    for (int t = 0; t < 200000; t++) {
        unsigned alpha = t % 3 == 0 ? 2 : t % 3 == 1 ? 4 : 256;
        size_t n = rndn(t % 10 ? 80 : 600), m = rndn(t % 7 ? 12 : 64);
        for (size_t i = 0; i < n; i++) h[i] = (unsigned char)(alpha == 256 ? rnd() : rndn(alpha));
        for (size_t i = 0; i < m; i++) x[i] = (unsigned char)(alpha == 256 ? rnd() : rndn(alpha));
        if (m && m <= n && rndn(2)) memcpy(x, h + rndn(n - m + 1), m); /* plant a match */
        if (t % 5 == 0 && m > 1) { memset(x, 0, m - 1); x[m - 1] = 1; memset(h, 0, n); } /* 0^(m-1) 1 in zeros */
        if (t % 11 == 0 && m) for (size_t i = 0; i < m; i++) x[i] = (unsigned char)(i % 3 == 2); /* periodic */
        CHECK(kt_v6_bytes_find(h, n, x, m) == naive_find(h, n, x, m));
    }
    /* periodic needles against periodic text */
    for (size_t per = 1; per <= 6; per++)
        for (size_t m = 1; m <= 40; m++) {
            for (size_t i = 0; i < 300; i++) h[i] = (unsigned char)('a' + i % per);
            for (size_t i = 0; i < m; i++) x[i] = (unsigned char)('a' + i % per);
            CHECK(kt_v6_bytes_find(h, 300, x, m) == naive_find(h, 300, x, m));
            x[m - 1] = 'z';
            CHECK(kt_v6_bytes_find(h, 300, x, m) == -1);
            h[299] = 'z';
            CHECK(kt_v6_bytes_find(h, 300, x, m) == naive_find(h, 300, x, m));
        }
    /* strings: UTF-8 and embedded NULs */
    KtStorage *s = kt_str_new(C, "na\xc3\xafve caf\xc3\xa9 \0 na\xc3\xafve\0end", 25), *sub = kt_str_new(C, "na\xc3\xafve\0", 7);
    CHECK(kt_v6_str_find(s, sub) == 15 && kt_v6_str_contains(s, sub));
    KtStorage *e = kt_str_new(C, "", 0), *z = kt_str_new(C, "\0", 1), *caf = kt_str_new(C, "caf\xc3\xa9", 5);
    CHECK(kt_v6_str_find(s, e) == 0 && kt_v6_str_find_from(s, e, 25) == 25 && kt_v6_str_find_from(s, e, 26) == -1);
    CHECK(kt_v6_str_find(s, z) == 13 && kt_v6_str_find_from(s, z, 14) == 21);
    CHECK(kt_v6_str_find(s, caf) == 7 && kt_v6_str_find_from(s, caf, 8) == -1);
    CHECK(kt_v6_str_find(e, caf) == -1 && kt_v6_str_find(e, e) == 0);
    kt_drop(C, &s->h); kt_drop(C, &sub->h); kt_drop(C, &e->h); kt_drop(C, &z->h); kt_drop(C, &caf->h);
    /* pathological a^n vs a^(m-1) b at scale */
    {
        const size_t n = 1 << 20, m = 1 << 12;
        unsigned char *H = malloc(n), *X = malloc(m);
        CHECK(H && X);
        memset(H, 'a', n); memset(X, 'a', m); X[m - 1] = 'b';
        CHECK(kt_v6_bytes_find(H, n, X, m) == -1);
        H[n - 1] = 'b';
        CHECK(kt_v6_bytes_find(H, n, X, m) == (int64_t)(n - m));
        free(H); free(X);
    }
    CHECK(live() == base);
}

/* ==========================================================================
 * Fault injection: every allocation failure point traps cleanly (ASan
 * checks the trap path's bulk free and that nothing is touched after it).
 * ========================================================================== */
static void fault_body(KtCtx *c, void *arg) {
    int *done = arg;
    KtOrd *oi = kt_ord_new(c, KT_KEY_INT, NULL, NULL, NULL, NULL), *os = kt_ord_new(c, KT_KEY_STRING, NULL, NULL, NULL, NULL);
    KtV6Dict *d = kt_v6_dict_new(c, oi, KT_INT, KT_REF);
    for (int64_t i = 0; i < 150; i++) d = kt_v6_dict_put(c, d, kt_int(i), kt_ref(&kt_str_new(c, "v", 1)->h));
    kt_retain(c, kt_v6_dict_header(d));
    KtV6Dict *d2 = kt_v6_dict_remove(c, d, kt_int(3));
    for (int64_t i = 0; i < 150; i += 2) d2 = kt_v6_dict_remove(c, d2, kt_int(i));
    KtV6SortedDict *sd = kt_v6_sdict_new(c, os);
    for (int i = 0; i < 120; i++) { char b[16]; snprintf(b, sizeof b, "k%03d", (i * 7) % 120); sd = kt_v6_sdict_put(c, sd, kt_ref(&kt_str_new(c, b, 4)->h), kt_int(i)); }
    kt_retain(c, kt_v6_sdict_header(sd));
    KtV6Set *u = kt_v6_set_union(c, sd, sd);
    int64_t raw[300];
    for (int i = 0; i < 300; i++) raw[i] = (i * 7919) % 300;
    KtStorage *a = kt_v6_array_sort(c, kt_array_new_i64(c, raw, 300), NULL);
    KtCons *l = NULL;
    for (int i = 0; i < 100; i++) l = kt_cons(c, (KtHeader *)(void *)l, raw[i]);
    kt_retain(c, &l->h);
    KtCons *ls = kt_v6_cons_sort(c, l);
    kt_drop(c, &ls->h); kt_drop(c, &l->h); kt_drop(c, &a->h);
    kt_drop(c, kt_v6_sdict_header(u)); kt_drop(c, kt_v6_sdict_header(sd));
    kt_drop(c, kt_v6_dict_header(d2)); kt_drop(c, kt_v6_dict_header(d));
    kt_drop(c, &oi->h); kt_drop(c, &os->h);
    *done = 1;
}
static void test_fault_injection(void) {
    unsigned traps = 0;
    for (uint64_t k = 0;; k++) {
        KtCtx *c = kt_ctx_new();
        int done = 0;
        kt_fail_after(c, k);
        int32_t r = kt_ctx_run(c, fault_body, &done);
        if (r == K_OK) { CHECK(done && kt_stats(c).live_blocks == 0); kt_ctx_free(c); break; }
        CHECK(r == K_TRAP && !done);
        uint32_t code = 0; kt_ctx_error(c, &code, NULL, NULL);
        CHECK(code == KT_ERR_OOM);
        kt_ctx_free(c);
        traps++;
        CHECK(k < 100000);
    }
    CHECK(traps > 100);
    printf("  fault injection: %u allocation failure points trapped cleanly\n", traps);
}

int main(void) {
    C = kt_ctx_new();
    make_ords();
    uint64_t base = live();
    test_float_order();                           puts("ok  law zero float order / eq / default cmp");
    test_dict_basic();                            puts("ok  dict: empty, single, order, eq vs same_bindings, cmp");
    test_dict_model(64, 4000, 1);
    test_dict_model(3000, 60000, 1);
    test_dict_model(500, 8000, 0);                puts("ok  dict: random model, shared snapshots, --no-reuse");
    test_dict_large_and_fbip();                   puts("ok  dict: 100k, 0-alloc unique overwrite, shared COW, compaction");
    test_dict_strings_and_floats();               puts("ok  dict: UTF-8/NUL/bytes keys, -0.0/NaN keys, first key kept");
    test_dict_generic_and_collisions();           puts("ok  dict: tuple keys (hashed + ordered), weak/constant user hashes");
    for (int cls = 0; cls < K_NCLS; cls++) {
        size_t big = cls == K_TUPLE ? 20000 : 100000;
        test_sdict_model(cls, 1, 50, 0);
        test_sdict_model(cls, 40, 400, 0);
        test_sdict_model(cls, 2000, 20000, 0);
        test_sdict_model(cls, big, 2 * big, 1);
        test_sdict_model(cls, big / 4, big / 2, 2);
        printf("ok  sorted dict [%s]: empty..%zu, random/ascending/descending, snapshots, ranges\n", kname[cls], big);
    }
    test_sdict_edges();                           puts("ok  sorted dict: edges, 0-alloc unique overwrite, float order, string prefixes");
    for (int cls = 0; cls < K_NCLS; cls++) {
        test_set_ops(cls, 3000, 50, 50);
        test_set_ops(cls, 3000, 90, 2);
        test_set_ops(cls, 3000, 2, 90);
        test_set_ops(cls, 200, 0, 50);
    }
    test_set_ops(K_INT, 100000, 50, 50);
    test_set_misc();                              puts("ok  set: union / intersection / difference / subset / eq");
    test_array_sort_i64();
    test_array_sort_f64();
    test_array_sort_val();
    test_array_sort_budget();                     puts("ok  Array::sort: i64/f64/val, patterns, stability, O(n) presorted, COW, n/2 scratch");
    test_list_sort();
    test_list_sort_user_cells();                  puts("ok  List::sort: 0-alloc unique, stability, shared copy, user cells");
    test_search();                                puts("ok  Two-Way search: randomized vs naive, periodic, UTF-8/NUL, a^n b");
    expect_trap(trap_dict_kind, "dict key kind");
    expect_trap(trap_dict_val_kind, "dict value kind");
    expect_trap(trap_dict_new_kind, "dict new kind");
    expect_trap(trap_dict_foreign, "foreign dict handle");
    expect_trap(trap_dict_eq_ref, "dict eq on Ref values without comparator");
    expect_trap(trap_sdict_kind, "sorted dict key kind");
    expect_trap(trap_set_incompatible, "set ops with different Ords");
    expect_trap(trap_sort_ref_default, "sort Ref values without Ord");
    expect_trap(trap_sort_kind, "sort key kind");
    expect_trap(trap_sort_dtype, "sort a string");
    expect_trap(trap_list_layout, "list layout");  puts("ok  traps: kinds, foreign handles, missing comparators, layouts");
    test_fault_injection();                       puts("ok  fault injection");
    CHECK(live() == base);
    drop_ords();
    CHECK(live() == 0);
    kt_ctx_free(C);
    printf("all collection tests passed (%lu checks)\n", g_checks);
    return 0;
}
