/* v0.6 Wave 6-1A tests: shared marking, cross-context transfer, the
 * work-stealing parallel map, structured async (TaskGroup / Cancel),
 * supervised isolates, the RCU Shared cell, and the attenuable Net
 * capability over the kqueue/epoll reactor.
 *
 *   clang -std=c11 -O1 -g -Wall -Wextra -Werror -Wpedantic -pthread \
 *     -fsanitize=thread test_async_v6.c rt_async.c rt_rcu.c rt_net.c \
 *     rt_collections.c runtime_v2.c */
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
#include "runtime_v2.h"
#include "rt_async.h"
#include "rt_rcu.h"
#include "rt_net.h"
#include "rt_collections.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <errno.h>
#include <unistd.h>
#include <fcntl.h>

#define CHECK(cond) do { if (!(cond)) { \
    fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__, __LINE__, #cond); abort(); } } while (0)

/* ---- A small image: Pair (two strong fields + an Int) and Box (an Int). */
typedef struct { KtHeader h; KtHeader *a, *b; int64_t x; } Pair;
typedef struct { KtHeader h; int64_t v; } Box;
enum { D_PAIR = KT_D_BUILTIN_COUNT, D_BOX, D_COUNT };
static const KtTypeDesc test_descs[D_COUNT] = {
    [D_PAIR] = { sizeof(Pair), _Alignof(Pair), 2, KT_SCAN_FIXED },
    [D_BOX] = { sizeof(Box), _Alignof(Box), 0, KT_SCAN_FIXED },
};
static const KtImage test_image = { test_descs, D_COUNT };
static const KtOrd int_ord = { .h = { .desc_id = KT_D_ORD }, .kind = KT_KEY_INT };
static Box immortal_box = { .h = { .desc_id = D_BOX }, .v = 4242 }; /* rc 0 */

static KtCtx *new_ctx(void) {
    KtCtx *c = kt_ctx_new();
    CHECK(c);
    kt_ctx_set_image(c, &test_image);
    return c;
}
static uint64_t live(const KtCtx *c) { return kt_stats(c).live_blocks; }
static int64_t rc_of(const KtHeader *h) { return atomic_load(&((KtHeader *)h)->rc); }
static Pair *pair(KtCtx *c, KtHeader *a, KtHeader *b, int64_t x) {
    Pair *p = (Pair *)kt_alloc(c, D_PAIR, 0); p->a = a; p->b = b; p->x = x; return p;
}
static Box *box(KtCtx *c, int64_t v) { Box *b = (Box *)kt_alloc(c, D_BOX, 0); b->v = v; return b; }
static KtStorage *str(KtCtx *c, const char *s) { return kt_str_new(c, s, strlen(s)); }
static int str_is(const KtStorage *s, const char *t) {
    return s && s->dtype == KT_DTYPE_STRING && s->bytes == strlen(t) && !memcmp(s->data, t, strlen(t));
}
static void sleep_ms(long ms) {
    struct timespec ts = { ms / 1000, (ms % 1000) * 1000000L };
    while (nanosleep(&ts, &ts) != 0 && errno == EINTR) {}
}
static int count_fds(void) {
    int n = 0;
    for (int fd = 0; fd < 1024; fd++) if (fcntl(fd, F_GETFD) != -1) ++n;
    return n;
}
typedef void (*Body)(KtCtx *);
/* Runs body under c's trap boundary (bodies are passed through a holder so
 * no function pointer is converted to void *). */
typedef struct { Body body; } Holder;
static void holder_entry(KtCtx *c, void *arg) { ((Holder *)arg)->body(c); }
static int32_t run(KtCtx *c, Body body) { Holder h = { body }; return kt_ctx_run(c, holder_entry, &h); }

/* ===================================================================== */
/* 1. kt_header_mark_shared                                               */
/* ===================================================================== */

static KtValue dummy_resume(KtCtx *c, KtContFrame *f, KtEvidence ev, KtPrompt *p, KtValue v, int m) {
    (void)c; (void)f; (void)ev; (void)p; (void)m; return v;
}
typedef struct { KtCtx *c; KtHeader *h; } RcArgs;
static void *rc_hammer(void *arg) {
    RcArgs *a = arg;
    for (int i = 0; i < 100000; i++) { kt_retain(a->c, a->h); kt_drop(a->c, a->h); }
    return NULL;
}
static void mark_shared_tests(KtCtx *c) {
    uint64_t base = live(c);
    /* Nested structs, a Val array, a Cons list and strings. */
    KtHeader *list = NULL;
    for (int i = 0; i < 3; i++) list = &kt_cons(c, list, i)->h;
    KtStorage *s1 = str(c, "alpha"), *s2 = str(c, "beta");
    Pair *inner = pair(c, list, &s1->h, 1);
    KtValue elems[2] = { kt_ref(&s2->h), kt_ref(&inner->h) };
    KtStorage *arr = kt_array_new_val(c, elems, 2); /* retains both */
    kt_drop(c, &s2->h);
    Pair *outer = pair(c, &inner->h, &arr->h, 2);
    CHECK(kt_value_mark_shared(c, kt_ref(&outer->h)) == 1);
    CHECK(rc_of(&outer->h) == -1 && rc_of(&arr->h) == -1 && rc_of(&inner->h) == -2);
    CHECK(rc_of(&s1->h) == -1 && rc_of(&s2->h) == -1 && rc_of(list) == -1);
    CHECK(rc_of(((KtCons *)list)->tail) == -1 && kt_header_is_shared(((KtCons *)((KtCons *)list)->tail)->tail));
    CHECK(!kt_unique(&outer->h) && !kt_storage_donatable(arr));
    kt_retain(c, &inner->h);
    CHECK(rc_of(&inner->h) == -3 && kt_drop_reuse(c, &inner->h) == NULL);
    CHECK(rc_of(&inner->h) == -2); /* never reused in place: only released */
    /* Already shared and immortal nodes stop the walk. */
    kt_retain(c, &s1->h); CHECK(rc_of(&s1->h) == -2);
    kt_retain(c, &outer->h);
    Pair *top = pair(c, &outer->h, &immortal_box.h, 3);
    CHECK(kt_header_mark_shared(c, &top->h) == 1);
    CHECK(rc_of(&top->h) == -1 && rc_of(&outer->h) == -2 && rc_of(&s1->h) == -2);
    CHECK(rc_of(&immortal_box.h) == 0 && !kt_header_is_shared(&immortal_box.h));
    CHECK(kt_header_mark_shared(c, &top->h) == 1 && rc_of(&top->h) == -1); /* idempotent */
    kt_drop(c, &s1->h);
    /* A flat POD storage is O(1): its elements are never read as pointers. */
    Box *bx = box(c, 9);
    int64_t fake[4];
    for (int i = 0; i < 4; i++) fake[i] = (int64_t)(intptr_t)&bx->h;
    KtStorage *pod = kt_array_new_i64(c, fake, 4);
    CHECK(kt_header_mark_shared(c, &pod->h) == 1 && rc_of(&pod->h) == -1 && rc_of(&bx->h) == 1);
    double big[4096];
    for (int i = 0; i < 4096; i++) big[i] = (double)i;
    KtStorage *f64 = kt_array_new_f64(c, big, 4096);
    CHECK(kt_header_mark_shared(c, &f64->h) == 1 && rc_of(&f64->h) == -1);
    /* Shared refcounts are atomic across threads. */
    RcArgs ra = { c, &top->h };
    pthread_t th[4];
    for (int i = 0; i < 4; i++) CHECK(pthread_create(&th[i], NULL, rc_hammer, &ra) == 0);
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
    CHECK(rc_of(&top->h) == -1);
    /* A continuation frame is context-bound: the walk reports it. */
    KtContFrame *fr = kt_cont_frame_new(c, dummy_resume, NULL, NULL, 0, 0, 0);
    KtValue fe = kt_ref(&fr->hdr);
    KtStorage *carr = kt_array_new_val(c, &fe, 1);
    kt_drop(c, &fr->hdr);
    CHECK(kt_header_mark_shared(c, &carr->h) == 0 && rc_of(&fr->hdr) == -1);
    /* Borrow counting. */
    KtStorage *b = kt_array_new_i64(c, fake, 4);
    CHECK(kt_storage_donatable(b) && kt_storage_borrow_count(b) == 0);
    kt_storage_borrow(b); kt_storage_borrow(b);
    CHECK(!kt_storage_donatable(b) && kt_storage_borrow_count(b) == 2);
    kt_storage_unborrow(b); kt_storage_unborrow(b); kt_storage_unborrow(b);
    CHECK(kt_storage_donatable(b) && kt_storage_borrow_count(b) == 0);
    kt_drop(c, &b->h); kt_drop(c, &carr->h); kt_drop(c, &f64->h); kt_drop(c, &pod->h);
    kt_drop(c, &bx->h); kt_drop(c, &top->h); kt_drop(c, &outer->h);
    CHECK(live(c) == base);
    puts("PASS v0.6 kt_header_mark_shared: nested structs/Val arrays/Cons, O(1) POD, stops at shared+immortal, atomic cross-thread RC, continuation detection, borrows (0 leaks)");
}

/* ===================================================================== */
/* 2. kt_xfer                                                             */
/* ===================================================================== */

static void xfer_tests(KtCtx *a) {
    KtCtx *b = kt_ctx_new_child(a);
    CHECK(b);
    uint64_t base = live(a);
    KtStorage *s = str(a, "shared-leaf");
    kt_retain(a, &s->h);
    Pair *p = pair(a, &s->h, &s->h, 7); /* a DAG: s twice */
    KtValue el[5] = { kt_ref(&p->h), kt_ref(&s->h), kt_int(5), kt_float(2.5), kt_ref(&immortal_box.h) };
    KtStorage *arr = kt_array_new_val(a, el, 5);
    kt_drop(a, &p->h); /* p owns both of our references to s */
    KtXfer *x = NULL;
    CHECK(kt_xfer_pack(a, kt_ref(&arr->h), &x) == 0 && kt_xfer_node_count(x) == 3);
    KtValue v = kt_xfer_unpack(b, x);
    kt_xfer_free(x);
    KtStorage *arr2 = (KtStorage *)v.u.p;
    KtValue *e2 = arr2->data;
    CHECK(v.tag == KT_REF && arr2 != arr && kt_array_len(arr2) == 5 && rc_of(&arr2->h) == 1);
    Pair *p2 = (Pair *)e2[0].u.p;
    CHECK(p2->x == 7 && p2->a == p2->b && p2->a == e2[1].u.p && str_is((KtStorage *)p2->a, "shared-leaf"));
    CHECK(rc_of(p2->a) == 3 && e2[2].u.i == 5 && e2[3].u.f == 2.5 && e2[4].u.p == &immortal_box.h);
    kt_drop(b, &arr2->h);
    CHECK(live(b) == 0);
    kt_drop(a, &arr->h);
    /* A 200k Cons list packs and unpacks iteratively. */
    KtHeader *list = NULL;
    for (int i = 0; i < 200000; i++) list = &kt_cons(a, list, i)->h;
    CHECK(kt_xfer_pack(a, kt_ref(list), &x) == 0 && kt_xfer_node_count(x) == 200000);
    v = kt_xfer_unpack(b, x);
    kt_xfer_free(x);
    int64_t expect = 199999;
    for (KtHeader *q = v.u.p; q; q = ((KtCons *)q)->tail) CHECK(((KtCons *)q)->head == expect--);
    CHECK(expect == -1);
    kt_drop(b, v.u.p); kt_drop(a, list);
    /* Immediates, and objects that cannot cross. */
    CHECK(kt_xfer_pack(a, kt_int(-3), &x) == 0);
    v = kt_xfer_unpack(b, x); kt_xfer_free(x);
    CHECK(v.tag == KT_INT && v.u.i == -3);
    KtDict *d = kt_dict_new(a, &int_ord, KT_INT, KT_INT);
    KtHeader *dh = (KtHeader *)(void *)d; /* a dict starts with its header */
    CHECK(kt_xfer_pack(a, kt_ref(dh), &x) == KT_ERR_THREAD && x == NULL);
    kt_drop(a, dh);
    CHECK(live(a) == base && live(b) == 0);
    kt_ctx_free(b);
    puts("PASS v0.6 kt_xfer: DAG-preserving deep copy, immortal by reference, 200k Cons iteratively, non-transferable rejected (0 leaks)");
}

/* ---- FB3: v6 Dict / SortedDict / Set cross contexts (kt_xfer deep-copies
 * the KT_D_ORD and every collection node: epoch, capacity, raw tail). */
static KtValue skey(KtCtx *c, const char *pfx, int i) {
    char buf[32];
    int n = snprintf(buf, sizeof buf, "%s%d", pfx, i);
    return kt_ref(&kt_str_new(c, buf, (size_t)n)->h);
}
/* [Dict[String, Int] (500 keys, one removed), empty Dict[Int, Int],
 *  SortedDict[Int, Dict] (nested, the same dict under every key: a DAG),
 *  Set[String] (200)] */
static KtStorage *collections(KtCtx *a) {
    KtOrd *so = kt_ord_new(a, KT_KEY_STRING, NULL, NULL, NULL, NULL);
    KtV6Dict *d = kt_v6_dict_new(a, so, KT_REF, KT_INT);
    for (int i = 0; i < 500; i++) d = kt_v6_dict_put(a, d, skey(a, "k", i), kt_int(3 * i));
    KtValue k7 = skey(a, "k", 7);
    d = kt_v6_dict_remove(a, d, k7);
    kt_value_drop(a, k7);
    KtV6Dict *e = kt_v6_dict_new(a, &int_ord, KT_INT, KT_INT);
    KtV6SortedDict *sd = kt_v6_sdict_new(a, &int_ord);
    for (int i = 0; i < 300; i++) {
        kt_retain(a, kt_v6_dict_header(d));
        sd = kt_v6_sdict_put(a, sd, kt_int(i), kt_ref(kt_v6_dict_header(d)));
    }
    KtV6Set *s = kt_v6_set_new(a, so);
    for (int i = 0; i < 200; i++) s = kt_v6_set_insert(a, s, skey(a, "s", i));
    KtValue el[4] = { kt_ref(kt_v6_dict_header(d)), kt_ref(kt_v6_dict_header(e)),
                      kt_ref(kt_v6_sdict_header(sd)), kt_ref(kt_v6_sdict_header(s)) };
    KtStorage *arr = kt_array_new_val(a, el, 4);
    for (int i = 0; i < 4; i++) kt_value_drop(a, el[i]);
    kt_drop(a, (KtHeader *)(void *)so);
    return arr;
}
/* Check a copy of collections() owned by c (and usable there). */
static void check_collections(KtCtx *c, KtStorage *arr) {
    KtValue *el = arr->data;
    KtV6Dict *d = (KtV6Dict *)el[0].u.p, *e = (KtV6Dict *)el[1].u.p;
    KtV6SortedDict *sd = (KtV6SortedDict *)el[2].u.p;
    KtV6Set *s = (KtV6Set *)el[3].u.p;
    CHECK(kt_v6_dict_size(d) == 499 && kt_v6_dict_size(e) == 0 && kt_v6_sdict_size(sd) == 300 && kt_v6_set_size(s) == 200);
    for (int i = 0; i < 500; i += 7) {
        KtValue k = skey(c, "k", i), v = kt_unit();
        CHECK(kt_v6_dict_get(c, d, k, &v) == (i != 7) && (i == 7 || v.u.i == 3 * i));
        kt_value_drop(c, k);
    }
    KtV6DictIter it;
    KtValue k, v;
    kt_v6_dict_iter(d, &it);
    CHECK(kt_v6_dict_iter_next(&it, &k, &v) && str_is((const KtStorage *)(void *)k.u.p, "k0") && v.u.i == 0);
    CHECK(kt_v6_dict_iter_next(&it, &k, &v) && str_is((const KtStorage *)(void *)k.u.p, "k1") && v.u.i == 3);
    for (int i = 0; i < 300; i += 37) {
        CHECK(kt_v6_sdict_get(sd, kt_int(i), &v) && v.u.p == (void *)d); /* the DAG survives */
    }
    for (int i = 0; i < 200; i += 13) {
        KtValue x = skey(c, "s", i);
        CHECK(kt_v6_set_contains(s, x));
        kt_value_drop(c, x);
    }
    /* The copies are ordinary collections of c: they grow (copy on write). */
    kt_retain(c, kt_v6_dict_header(d));
    KtV6Dict *d2 = kt_v6_dict_put(c, d, skey(c, "new", 1), kt_int(-1));
    kt_retain(c, kt_v6_dict_header(e));
    KtV6Dict *e2 = kt_v6_dict_put(c, e, kt_int(5), kt_int(6));
    kt_retain(c, kt_v6_sdict_header(s));
    KtV6Set *s2 = kt_v6_set_insert(c, s, skey(c, "s", 9999));
    CHECK(kt_v6_dict_size(d2) == 500 && kt_v6_dict_size(d) == 499 && kt_v6_dict_size(e2) == 1 && kt_v6_dict_size(e) == 0);
    CHECK(kt_v6_set_size(s2) == 201 && kt_v6_set_size(s) == 200);
    kt_drop(c, kt_v6_dict_header(d2));
    kt_drop(c, kt_v6_dict_header(e2));
    kt_drop(c, kt_v6_sdict_header(s2));
}
static KtValue iso_collections(KtCtx *ch, KtValue in, void *aux) {
    (void)aux;
    check_collections(ch, (KtStorage *)in.u.p);
    KtStorage *arr = (KtStorage *)(void *)in.u.p;
    int64_t n = (int64_t)kt_v6_dict_size((KtV6Dict *)((KtValue *)arr->data)[0].u.p);
    kt_value_drop(ch, in);
    return kt_int(n);
}
static KtValue pm_collections(KtCtx *w, KtValue elem, KtHeader *env, void *aux) {
    (void)elem; (void)aux;
    check_collections(w, (KtStorage *)(void *)env);
    return kt_int((int64_t)kt_v6_sdict_size((KtV6SortedDict *)((KtValue *)((KtStorage *)(void *)env)->data)[2].u.p));
}
static KtXfer *g_foreign_x;
static void foreign_unpack_body(KtCtx *c) {
    (void)kt_xfer_unpack(c, g_foreign_x);
    CHECK(!"unreachable: a Dict cannot enter a context with another SipHash key");
}
static KtPool *g_pool4;
static void xfer_collections_body(KtCtx *a) {
    uint64_t base = live(a);
    KtCtx *b = kt_ctx_new_child(a);
    CHECK(b);
    KtStorage *arr = collections(a);
    check_collections(a, arr);
    KtXfer *x = NULL;
    CHECK(kt_xfer_pack(a, kt_ref(&arr->h), &x) == 0 && x);
    KtValue v = kt_xfer_unpack(b, x);
    kt_xfer_free(x);
    CHECK(v.tag == KT_REF && v.u.p != (void *)arr);
    check_collections(b, (KtStorage *)v.u.p);
    kt_value_drop(b, v);
    CHECK(live(b) == 0);
    kt_ctx_free(b);
    /* across an isolate and a par_map */
    KtIsolateResult r;
    CHECK(kt_isolate_run(a, iso_collections, kt_ref(&arr->h), NULL, NULL, &r) == KT_ISO_OK && r.value.u.i == 499);
    int64_t xs[16] = { 0 };
    KtStorage *in = kt_array_new_i64(a, xs, 16);
    KtStorage *out = kt_par_map(a, g_pool4, in, pm_collections, &arr->h, NULL, KT_DTYPE_I64, 1);
    for (int i = 0; i < 16; i++) CHECK(((int64_t *)out->data)[i] == 300);
    kt_drop(a, &in->h);
    kt_drop(a, &out->h);
    /* A context with its own SipHash key refuses a keyed Dict. */
    CHECK(kt_xfer_pack(a, kt_ref(&arr->h), &g_foreign_x) == 0);
    KtCtx *o = new_ctx();
    uint32_t code = 0;
    CHECK(run(o, foreign_unpack_body) == K_TRAP && kt_ctx_error(o, &code, NULL, NULL) && code == KT_ERR_THREAD);
    kt_ctx_free(o);
    kt_xfer_free(g_foreign_x);
    kt_drop(a, &arr->h);
    CHECK(live(a) == base);
}
static void xfer_collection_tests(void) {
    g_pool4 = kt_pool_new(4);
    CHECK(g_pool4);
    KtCtx *a = new_ctx();
    CHECK(run(a, xfer_collections_body) == K_OK && live(a) == 0);
    kt_ctx_free(a);
    kt_pool_free(g_pool4);
    g_pool4 = NULL;
    puts("PASS v0.6 kt_xfer collections: Dict (String keys, a removed key, insertion order), empty Dict, SortedDict of Dicts (DAG kept), Set deep-copied with their Ords across contexts, an isolate and a par_map; a foreign SipHash key traps (0 leaks)");
}

/* ===================================================================== */
/* 3. Work-stealing kt_par_map                                            */
/* ===================================================================== */

typedef struct { KtStorage *input; _Atomic int violations; long sleep_until_idx; } MapAux;
static KtValue square_plus(KtCtx *w, KtValue elem, KtHeader *env, void *aux) {
    MapAux *m = aux;
    if (m && m->input && (kt_storage_borrow_count(m->input) == 0 || kt_storage_donatable(m->input) ||
                          !kt_header_is_shared(&m->input->h)))
        atomic_fetch_add(&m->violations, 1);
    if (m && elem.u.i < m->sleep_until_idx) sleep_ms(3);
    (void)w;
    return kt_int(elem.u.i * elem.u.i + ((Box *)env)->v);
}
static KtValue box_to_string(KtCtx *w, KtValue elem, KtHeader *env, void *aux) {
    (void)env; (void)aux;
    char buf[32];
    int n = snprintf(buf, sizeof buf, "item-%lld", (long long)((Box *)elem.u.p)->v);
    return kt_ref(&kt_str_new(w, buf, (size_t)n)->h);
}
static KtValue inner_double(KtCtx *w, KtValue elem, KtHeader *env, void *aux) {
    (void)w; (void)env; (void)aux; return kt_int(elem.u.i * 2);
}
static KtValue nested_sum(KtCtx *w, KtValue elem, KtHeader *env, void *aux) {
    KtPool *pool = aux; (void)env;
    int64_t xs[3] = { elem.u.i, elem.u.i + 1, elem.u.i + 2 };
    KtStorage *in = kt_array_new_i64(w, xs, 3);
    KtStorage *out = kt_par_map(w, pool, in, inner_double, NULL, NULL, KT_DTYPE_I64, 1);
    int64_t s = kt_array_sum_i64(w, out);
    kt_drop(w, &in->h); kt_drop(w, &out->h);
    return kt_int(s);
}
/* Fable H1: a par_map worker runs an isolate whose thread (not a worker)
 * maps on the same pool while the outer map holds its submit lock: the
 * inner map must fall back to running sequentially, not deadlock. */
static KtValue iso_inner_map(KtCtx *ch, KtValue in, void *aux) {
    KtStorage *out = kt_par_map(ch, aux, (KtStorage *)in.u.p, inner_double, NULL, NULL, KT_DTYPE_I64, 1);
    int64_t s = kt_array_sum_i64(ch, out);
    kt_drop(ch, &out->h);
    kt_value_drop(ch, in);
    return kt_int(s);
}
static KtValue par_isolate_par(KtCtx *w, KtValue elem, KtHeader *env, void *aux) {
    (void)env;
    int64_t xs[4] = { elem.u.i, elem.u.i + 1, elem.u.i + 2, elem.u.i + 3 };
    KtStorage *in = kt_array_new_i64(w, xs, 4);
    KtIsolateResult r;
    CHECK(kt_isolate_run(w, iso_inner_map, kt_ref(&in->h), aux, NULL, &r) == KT_ISO_OK && r.status == KT_ISO_OK);
    kt_drop(w, &in->h);
    return r.value;
}
static KtValue div_at(KtCtx *w, KtValue elem, KtHeader *env, void *aux) {
    (void)env; (void)aux;
    return kt_int(kt_i64_quot(w, 1000, elem.u.i == 77777 ? 0 : 1));
}
static KtPool *g_pool8;
static void par_map_body(KtCtx *c) {
    enum { N = 100000 };
    uint64_t base = live(c);
    int64_t *xs = malloc(N * sizeof *xs);
    CHECK(xs);
    for (int i = 0; i < N; i++) xs[i] = i;
    KtStorage *in = kt_array_new_i64(c, xs, N);
    free(xs);
    Box *env = box(c, 11);
    CHECK(kt_storage_donatable(in));
    MapAux aux = { in, 0, -1 };
    KtStorage *out8 = kt_par_map(c, g_pool8, in, square_plus, &env->h, &aux, KT_DTYPE_I64, 1);
    KtPoolStats st = kt_pool_last_stats(g_pool8);
    CHECK(atomic_load(&aux.violations) == 0);
    CHECK(st.items == N && st.chunks == 64 && st.workers_used >= 1);
    KtStorage *out4 = kt_par_map(c, g_pool4, in, square_plus, &env->h, &aux, KT_DTYPE_I64, 1);
    KtStorage *seq = kt_par_map(c, NULL, in, square_plus, &env->h, NULL, KT_DTYPE_I64, 1);
    CHECK(kt_array_len(out8) == N && kt_array_len(out4) == N && kt_array_len(seq) == N);
    const int64_t *o8 = out8->data, *o4 = out4->data, *os = seq->data, *iv = in->data;
    for (int i = 0; i < N; i++) {
        CHECK(o8[i] == (int64_t)i * i + 11 && o4[i] == o8[i] && os[i] == o8[i]);
        CHECK(iv[i] == i); /* the borrowed input is untouched */
    }
    CHECK(kt_storage_borrow_count(in) == 0 && kt_header_is_shared(&in->h) && kt_header_is_shared(&env->h));
    /* Heap results cross back in order (Val input of shared boxes). */
    KtValue *bv = malloc(N * sizeof *bv);
    CHECK(bv);
    for (int i = 0; i < N; i++) { bv[i] = kt_ref(&box(c, i)->h); }
    KtStorage *boxes = kt_array_new_val(c, bv, N);
    for (int i = 0; i < N; i++) kt_drop(c, bv[i].u.p);
    free(bv);
    KtStorage *strs = kt_par_map(c, g_pool8, boxes, box_to_string, NULL, NULL, KT_DTYPE_VAL, 1);
    CHECK(kt_array_len(strs) == N && kt_header_is_shared(((KtValue *)boxes->data)[N - 1].u.p));
    for (int i = 0; i < N; i += 997) {
        char buf[32]; snprintf(buf, sizeof buf, "item-%d", i);
        KtValue sv = ((KtValue *)strs->data)[i];
        CHECK(sv.tag == KT_REF && str_is((KtStorage *)sv.u.p, buf) && rc_of(sv.u.p) == 1);
    }
    /* Skewed work is stolen: worker 0's chunks are slow. */
    int64_t sk[64];
    for (int i = 0; i < 64; i++) sk[i] = i;
    KtStorage *skin = kt_array_new_i64(c, sk, 64);
    MapAux saux = { skin, 0, 8 };
    KtStorage *skout = kt_par_map(c, g_pool8, skin, square_plus, &env->h, &saux, KT_DTYPE_I64, 1);
    st = kt_pool_last_stats(g_pool8);
    CHECK(st.chunks == 64 && st.steals > 0 && atomic_load(&saux.violations) == 0);
    for (int i = 0; i < 64; i++) CHECK(((int64_t *)skout->data)[i] == (int64_t)i * i + 11);
    /* A par_map inside a worker runs sequentially on that worker. */
    KtStorage *small = kt_array_new_i64(c, sk, 64);
    KtStorage *nested = kt_par_map(c, g_pool4, small, nested_sum, NULL, g_pool4, KT_DTYPE_I64, 1);
    for (int i = 0; i < 64; i++) CHECK(((int64_t *)nested->data)[i] == 6 * i + 6);
    /* par_map -> isolate -> par_map on one pool (H1: no deadlock). */
    KtStorage *viaiso = kt_par_map(c, g_pool4, small, par_isolate_par, NULL, g_pool4, KT_DTYPE_I64, 1);
    for (int i = 0; i < 64; i++) CHECK(((int64_t *)viaiso->data)[i] == 8 * i + 12);
    KtHeader *drops[] = { &out8->h, &out4->h, &seq->h, &strs->h, &boxes->h, &skout->h, &skin->h,
                          &small->h, &nested->h, &viaiso->h, &in->h, &env->h };
    for (size_t i = 0; i < sizeof drops / sizeof *drops; i++) kt_drop(c, drops[i]);
    CHECK(live(c) == base);
}
static void par_map_trap_body(KtCtx *c) {
    int64_t *xs = malloc(100000 * sizeof *xs);
    CHECK(xs);
    for (int i = 0; i < 100000; i++) xs[i] = i;
    KtStorage *in = kt_array_new_i64(c, xs, 100000);
    free(xs);
    (void)kt_par_map(c, g_pool8, in, div_at, NULL, NULL, KT_DTYPE_I64, 1);
    CHECK(!"unreachable: the worker's trap is re-raised in the parent");
}
/* A nested map runs sequentially. Its input belongs to a surviving context,
 * so a leaked borrow remains observable after the worker's trap. */
static KtValue inner_trap(KtCtx *w, KtValue elem, KtHeader *env, void *aux) {
    (void)env; (void)aux;
    CHECK(elem.u.i < 2); /* no callback after the sequential failure */
    if (elem.u.i == 1) kt_trap(w, KT_ERR_DIVZERO, 42, "inner");
    return elem;
}
typedef struct { KtStorage *input; KtPool *pool; } TrapMap;
static KtValue outer_trap(KtCtx *w, KtValue elem, KtHeader *env, void *aux) {
    if (elem.u.i != 0) kt_trap(w, KT_ERR_BOUNDS, 99, "later");
    return kt_ref(&kt_par_map(w, aux, (KtStorage *)env, inner_trap, NULL, NULL, KT_DTYPE_I64, 1)->h);
}
static void ordered_trap_entry(KtCtx *c, void *arg) {
    TrapMap *m = arg;
    (void)kt_par_map(c, m->pool, m->input, outer_trap, &m->input->h, m->pool, KT_DTYPE_VAL, 1);
}
static void ordered_trap_tests(KtCtx *owner) {
    int64_t xs[] = { 0, 1, 2 };
    KtStorage *input = kt_array_new_i64(owner, xs, 3);
    KtPool *one = kt_pool_new(1);
    CHECK(one && kt_header_mark_shared(owner, &input->h));
    KtPool *pools[] = { NULL, one, g_pool8 };
    for (size_t i = 0; i < sizeof pools / sizeof *pools; i++) {
        TrapMap m = { input, pools[i] };
        KtCtx *c = new_ctx();
        uint32_t code, span; const char *msg;
        CHECK(kt_ctx_run(c, ordered_trap_entry, &m) == K_TRAP);
        CHECK(kt_ctx_error(c, &code, &span, &msg) && code == KT_ERR_DIVZERO && span == 42 && !strcmp(msg, "inner"));
        CHECK(kt_storage_borrow_count(input) == 0 && live(c) == 0);
        if (m.pool == one) CHECK(kt_pool_last_stats(one).workers_used == 1);
        kt_ctx_free(c);
    }
    kt_pool_free(one);
    kt_drop(owner, &input->h);
}
/* H9: workers (and isolates) borrow the parent's initialized globals,
 * published shared, instead of each initializing its own copy. */
static KtValue read_globals(KtCtx *w, KtValue elem, KtHeader *env, void *aux) {
    (void)env; (void)aux;
    CHECK(w->nglobals == 2 && w->globals[1].tag == KT_INT && w->globals[1].u.i == 77);
    KtHeader *g = w->globals[0].u.p;
    CHECK(w->globals[0].tag == KT_REF && kt_header_is_shared(g) && str_is((const KtStorage *)(void *)g, "global-table"));
    kt_retain(w, g); /* atomic: every worker touches the one shared global */
    kt_drop(w, g);
    return kt_int(elem.u.i + (int64_t)((const KtStorage *)(void *)g)->bytes);
}
static KtValue iso_globals(KtCtx *ch, KtValue in, void *aux) {
    (void)aux;
    CHECK(ch->nglobals == 2 && ch->globals[0].tag == KT_REF && kt_header_is_shared(ch->globals[0].u.p));
    return in;
}
static void globals_body(KtCtx *c) {
    kt_ctx_init_globals(c, 2);
    c->globals[0] = kt_ref(&str(c, "global-table")->h);
    c->globals[1] = kt_int(77);
    int64_t xs[1000];
    for (int i = 0; i < 1000; i++) xs[i] = i;
    KtStorage *in = kt_array_new_i64(c, xs, 1000);
    for (int round = 0; round < 4; round++) {
        KtStorage *out = kt_par_map(c, g_pool8, in, read_globals, NULL, NULL, KT_DTYPE_I64, 1);
        for (int i = 0; i < 1000; i++) CHECK(((int64_t *)out->data)[i] == i + 12);
        kt_drop(c, &out->h);
    }
    KtIsolateResult r;
    CHECK(kt_isolate_run(c, iso_globals, kt_int(5), NULL, NULL, &r) == KT_ISO_OK && r.value.u.i == 5);
    CHECK(c->globals[0].tag == KT_REF && str_is((const KtStorage *)(void *)c->globals[0].u.p, "global-table"));
    kt_drop(c, &in->h);
}
static void par_map_tests(void) {
    g_pool8 = kt_pool_new(8); g_pool4 = kt_pool_new(4);
    CHECK(g_pool8 && g_pool4 && kt_pool_workers(g_pool8) == 8 && kt_pool_workers(g_pool4) == 4);
    KtCtx *c = new_ctx();
    ordered_trap_tests(c);
    CHECK(run(c, par_map_body) == K_OK && live(c) == 0);
    kt_ctx_free(c);
    KtCtx *t = new_ctx();
    uint32_t code = 0;
    CHECK(run(t, par_map_trap_body) == K_TRAP && kt_ctx_error(t, &code, NULL, NULL) && code == KT_ERR_DIVZERO);
    kt_ctx_free(t);
    /* The pool is still healthy after a trapped job. */
    KtCtx *c2 = new_ctx();
    CHECK(run(c2, par_map_body) == K_OK && live(c2) == 0);
    kt_ctx_free(c2);
    /* Globals lent to workers: still the parent's after the maps (1 block). */
    KtCtx *g = new_ctx();
    CHECK(run(g, globals_body) == K_OK && live(g) == 1);
    kt_ctx_free(g);
    kt_pool_free(g_pool8); kt_pool_free(g_pool4);
    puts("PASS v0.6 kt_par_map: 100k items on 8 and 4 Chase-Lev workers, deterministic order, borrowed input shared+non-donatable+untouched, heap results copied back, stealing, nested, par_map->isolate->par_map on one pool (no deadlock), globals lent shared, worker trap re-raised (0 leaks)");
}

/* ===================================================================== */
/* 4. Structured async: TaskGroup / Cancel                                 */
/* ===================================================================== */

typedef struct { int log[64]; int n; } Log;
typedef struct { Log *log; int id, steps, n, outcome, fin; KtTaskGroup *sub, *to_cancel; int sub_spawned; } TaskSt;
static void log_fin(KtCtx *c, KtAsyncTask *t, void *p, int32_t outcome) {
    (void)c; (void)t;
    TaskSt *s = p; s->fin = 1; s->outcome = outcome;
    s->log->log[s->log->n++] = 1000 + s->id;
}
static int32_t count_step(KtCtx *c, KtAsyncTask *t, void *p) {
    (void)c; (void)t;
    TaskSt *s = p;
    s->log->log[s->log->n++] = s->id * 10 + s->n;
    return ++s->n >= s->steps ? K_OK : K_YIELD;
}
static int32_t forever_step(KtCtx *c, KtAsyncTask *t, void *p) { (void)c; (void)t; (void)p; return K_YIELD; }
static int32_t canceller_step(KtCtx *c, KtAsyncTask *t, void *p) {
    (void)c; (void)t;
    TaskSt *s = p;
    if (++s->n == s->steps) kt_task_group_cancel(s->to_cancel);
    return K_YIELD;
}
static TaskSt child_b, child_c;
static int32_t owner_step(KtCtx *c, KtAsyncTask *t, void *p) {
    (void)c;
    TaskSt *s = p;
    if (!s->sub_spawned) {
        s->sub = kt_task_subgroup_new(t);
        kt_task_group_spawn(s->sub, forever_step, log_fin, &child_b);
        kt_task_group_spawn(s->sub, forever_step, log_fin, &child_c);
        s->sub_spawned = 1;
    }
    return kt_task_group_quiescent(s->sub) ? K_OK : K_YIELD;
}
static int32_t sleeper_step(KtCtx *c, KtAsyncTask *t, void *p) {
    (void)c;
    TaskSt *s = p;
    if (s->n++ == 0) { kt_async_sleep_until(t, kt_monotonic_ms() + 30); return K_YIELD; }
    s->outcome = kt_async_take_wait(t);
    return K_OK;
}
typedef struct { int fd; int got_wait; } PipeSt;
static int32_t pipe_wait_step(KtCtx *c, KtAsyncTask *t, void *p) {
    (void)c;
    PipeSt *s = p;
    s->got_wait = kt_async_take_wait(t);
    kt_async_await_fd(t, s->fd, KT_EV_READ, -1); /* nothing is ever written */
    return K_YIELD;
}
static void pipe_fin(KtCtx *c, KtAsyncTask *t, void *p, int32_t outcome) {
    (void)c; (void)t; ((PipeSt *)p)->got_wait = outcome == KT_TASK_CANCELLED ? 99 : -1;
}
typedef struct { KtAsyncTask *task; KtTaskGroup *group; long ms; } CancelArgs;
static void *cancel_later(void *arg) {
    CancelArgs *a = arg;
    sleep_ms(a->ms);
    if (a->task) kt_async_task_cancel(a->task); else kt_task_group_cancel(a->group);
    return NULL;
}
static int index_of(const Log *l, int v) { for (int i = 0; i < l->n; i++) if (l->log[i] == v) return i; return -1; }
static void async_body(KtCtx *c) {
    uint64_t base = live(c);
    KtAsync *as = kt_async_new(c);
    /* Round-robin interleaving and finally on completion. */
    Log l1 = {{0}, 0};
    TaskSt t1 = { &l1, 1, 3, 0, -1, 0, NULL, NULL, 0 }, t2 = t1, t3 = t1;
    t2.id = 2; t3.id = 3;
    KtTaskGroup *g = kt_task_group_new(as, NULL);
    kt_task_group_spawn(g, count_step, log_fin, &t1);
    kt_task_group_spawn(g, count_step, log_fin, &t2);
    kt_task_group_spawn(g, count_step, log_fin, &t3);
    CHECK(kt_task_group_join(g) == K_OK);
    /* Steps interleave round-robin; the finally blocks run after the round
     * in which their steps completed. */
    static const int expect[] = { 10, 20, 30, 11, 21, 31, 12, 22, 32 };
    CHECK(l1.n == 12 && t1.outcome == KT_TASK_COMPLETED && t2.outcome == KT_TASK_COMPLETED && t3.fin);
    for (int i = 0; i < 9; i++) CHECK(l1.log[i] == expect[i]);
    CHECK(l1.log[9] + l1.log[10] + l1.log[11] == 3006 && index_of(&l1, 1001) >= 9 && index_of(&l1, 1003) >= 9);
    size_t done = 0, cancelled = 0;
    kt_task_group_counts(g, &done, &cancelled);
    CHECK(done == 3 && cancelled == 0);
    kt_task_group_free(g);

    /* Cancellation propagates down the tree; children finish before their owner. */
    Log l2 = {{0}, 0};
    KtTaskGroup *root = kt_task_group_new(as, NULL);
    KtTaskGroup *kid = kt_task_group_new(as, root);
    TaskSt owner = { &l2, 1, 0, 0, -1, 0, NULL, NULL, 0 };
    child_b = (TaskSt){ &l2, 2, 0, 0, -1, 0, NULL, NULL, 0 };
    child_c = (TaskSt){ &l2, 3, 0, 0, -1, 0, NULL, NULL, 0 };
    TaskSt kidtask = { &l2, 4, 0, 0, -1, 0, NULL, NULL, 0 };
    TaskSt killer = { &l2, 5, 5, 0, -1, 0, NULL, root, 0 };
    kt_task_group_spawn(root, owner_step, log_fin, &owner);
    kt_task_group_spawn(kid, forever_step, log_fin, &kidtask);
    kt_task_group_spawn(root, canceller_step, log_fin, &killer);
    CHECK(kt_task_group_join(root) == K_ABORT);
    CHECK(owner.outcome == KT_TASK_CANCELLED && child_b.outcome == KT_TASK_CANCELLED &&
          child_c.outcome == KT_TASK_CANCELLED && kidtask.outcome == KT_TASK_CANCELLED &&
          killer.outcome == KT_TASK_CANCELLED);
    CHECK(index_of(&l2, 1002) >= 0 && index_of(&l2, 1003) >= 0 &&
          index_of(&l2, 1002) < index_of(&l2, 1001) && index_of(&l2, 1003) < index_of(&l2, 1001));
    CHECK(kt_task_group_quiescent(kid) && kt_task_group_cancelled(kid));
    kt_task_group_counts(root, &done, &cancelled);
    CHECK(done == 0 && cancelled == 2);
    kt_task_group_free(root); /* frees kid too */

    /* Timers. */
    TaskSt sl = { &l1, 7, 0, 0, -1, 0, NULL, NULL, 0 };
    l1.n = 0;
    KtTaskGroup *tg = kt_task_group_new(as, NULL);
    int64_t t0 = kt_monotonic_ms();
    kt_task_group_spawn(tg, sleeper_step, NULL, &sl);
    CHECK(kt_task_group_join(tg) == K_OK && kt_monotonic_ms() - t0 >= 29 && sl.outcome == KT_WAIT_TIMEOUT);
    kt_task_group_free(tg);

    /* Another thread cancels a task blocked on fd readiness. */
    int pfd[2];
    CHECK(pipe(pfd) == 0);
    PipeSt ps = { pfd[0], -1 };
    KtTaskGroup *pg = kt_task_group_new(as, NULL);
    KtAsyncTask *pt = kt_task_group_spawn(pg, pipe_wait_step, pipe_fin, &ps);
    CancelArgs ca = { pt, NULL, 30 };
    pthread_t th;
    CHECK(pthread_create(&th, NULL, cancel_later, &ca) == 0);
    CHECK(kt_task_group_join(pg) == K_OK && ps.got_wait == 99);
    pthread_join(th, NULL);
    kt_task_group_free(pg);
    close(pfd[0]); close(pfd[1]);

    /* Freeing a live group cancels and drains it; so does freeing the scheduler. */
    TaskSt f1 = { &l1, 8, 0, 0, -1, 0, NULL, NULL, 0 }, f2 = f1;
    KtTaskGroup *lg = kt_task_group_new(as, NULL);
    kt_task_group_spawn(lg, forever_step, log_fin, &f1);
    kt_task_group_free(lg);
    CHECK(f1.fin && f1.outcome == KT_TASK_CANCELLED);
    KtTaskGroup *left = kt_task_group_new(as, NULL);
    kt_task_group_spawn(left, forever_step, log_fin, &f2);
    kt_async_free(as);
    CHECK(f2.fin && f2.outcome == KT_TASK_CANCELLED);
    CHECK(live(c) == base);
}
static int32_t trapping_step(KtCtx *c, KtAsyncTask *t, void *p) {
    (void)t; (void)p;
    (void)kt_i64_quot(c, 1, 0);
    return K_OK;
}
static void async_trap_body(KtCtx *c) {
    KtAsync *as = kt_async_new(c);
    KtTaskGroup *g = kt_task_group_new(as, NULL);
    TaskSt s = { NULL, 9, 0, 0, -1, 0, NULL, NULL, 0 };
    kt_task_group_spawn(g, forever_step, NULL, &s);
    kt_task_group_spawn(g, trapping_step, NULL, &s);
    (void)kt_task_group_join(g);
    CHECK(!"unreachable");
}
static void async_tests(void) {
    KtCtx *c = new_ctx();
    CHECK(run(c, async_body) == K_OK);
    kt_ctx_free(c);
    KtCtx *t = new_ctx();
    uint32_t code = 0;
    CHECK(run(t, async_trap_body) == K_TRAP && kt_ctx_error(t, &code, NULL, NULL) && code == KT_ERR_DIVZERO);
    kt_ctx_free(t); /* the scheduler went with the trap (resource drain) */
    puts("PASS v0.6 Async/TaskGroup/Cancel: round-robin steps, structured join, cancel propagation (children's finally first), timers, cross-thread cancel of an fd wait, drain on free, trap frees the scheduler (0 leaks)");
}

/* ===================================================================== */
/* 5. Supervised isolates                                                 */
/* ===================================================================== */

static KtValue iso_sum(KtCtx *ch, KtValue in, void *aux) {
    (void)aux;
    KtStorage *a = (KtStorage *)in.u.p;
    CHECK(kt_storage_donatable(a)); /* the child's own copy */
    a = kt_array_set_i64(ch, a, 0, 1000000); /* in place, invisible to the parent */
    int64_t s = kt_array_sum_i64(ch, a);
    kt_drop(ch, &a->h);
    KtValue el[2] = { kt_int(s), kt_ref(&str(ch, "from-child")->h) };
    KtStorage *out = kt_array_new_val(ch, el, 2);
    kt_drop(ch, el[1].u.p);
    return kt_ref(&out->h);
}
static KtValue iso_divzero(KtCtx *ch, KtValue in, void *aux) {
    (void)aux; kt_value_drop(ch, in);
    (void)str(ch, "garbage left on the child's heap");
    return kt_int(kt_i64_quot(ch, 7, 0));
}
static KtValue iso_explicit(KtCtx *ch, KtValue in, void *aux) {
    (void)aux; (void)in; kt_trap(ch, KT_ERR_EXPLICIT, 42, "explicit trap in isolate");
}
static KtValue iso_oob(KtCtx *ch, KtValue in, void *aux) {
    (void)aux;
    int64_t v = kt_array_get_i64(ch, (KtStorage *)in.u.p, 1000);
    return kt_int(v);
}
static int64_t deep(KtCtx *c, int64_t n) {
    volatile char pad[256];
    pad[0] = (char)n;
    uintptr_t top = (uintptr_t)__builtin_frame_address(0);
    if (top <= c->stack_low || top - c->stack_low < 4096)
        kt_trap(c, KT_ERR_STACK, 0, "stack overflow: recursion too deep (native stack limit)");
    if (n > INT64_C(1) << 40) return 0; /* bounded, so the recursion is finite */
    return deep(c, n + 1) + pad[0];
}
static KtValue iso_stack(KtCtx *ch, KtValue in, void *aux) { (void)aux; (void)in; return kt_int(deep(ch, 0)); }
static KtValue iso_oom(KtCtx *ch, KtValue in, void *aux) {
    (void)aux; (void)in;
    KtHeader *l = NULL;
    for (int64_t i = 0; i < INT64_C(1) << 40; i++) l = &kt_cons(ch, l, i)->h; /* hits the 4 MiB limit */
    return kt_ref(l);
}
static KtValue iso_throw(KtCtx *ch, KtValue in, void *aux) {
    (void)aux; (void)in;
    kt_trap_uncaught_throw(ch, 5, &str(ch, "thread-local message")->h);
}
static void isolate_body(KtCtx *p) {
    uint64_t base = live(p);
    int64_t xs[1000];
    for (int i = 0; i < 1000; i++) xs[i] = i;
    KtStorage *in = kt_array_new_i64(p, xs, 1000);
    KtIsolateResult r;
    CHECK(kt_isolate_run(p, iso_sum, kt_ref(&in->h), NULL, NULL, &r) == KT_ISO_OK && r.status == KT_ISO_OK);
    KtStorage *out = (KtStorage *)r.value.u.p;
    CHECK(((KtValue *)out->data)[0].u.i == 1000000 + 499500 - 0);
    CHECK(str_is((KtStorage *)((KtValue *)out->data)[1].u.p, "from-child") && ((int64_t *)in->data)[0] == 0);
    kt_drop(p, &out->h);
    struct { KtIsolateFn fn; uint32_t err; const char *msg; } cases[] = {
        { iso_divzero, KT_ERR_DIVZERO, NULL },
        { iso_explicit, KT_ERR_EXPLICIT, "explicit trap in isolate" },
        { iso_oob, KT_ERR_BOUNDS, NULL },
        { iso_stack, KT_ERR_STACK, "stack overflow: recursion too deep (native stack limit)" },
        { iso_oom, KT_ERR_OOM, NULL },
        { iso_throw, KT_ERR_UNCAUGHT_THROW, "Uncaught error: thread-local message" },
    };
    for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
        /* A 1 MiB isolate stack keeps the overflow under ~11k frames: TSan's
         * shadow call stack holds only 64K frames (it crashes beyond). */
        KtIsolateOpts opts = { cases[i].err == KT_ERR_STACK ? (size_t)1 << 20 : 0, (size_t)4 << 20 };
        CHECK(kt_isolate_run(p, cases[i].fn, kt_ref(&in->h), NULL, &opts, &r) == KT_ISO_TRAPPED);
        CHECK(r.status == KT_ISO_TRAPPED && r.err == cases[i].err && r.value.tag == KT_UNIT);
        if (cases[i].msg) CHECK(!strcmp(r.msg, cases[i].msg));
        if (cases[i].err == KT_ERR_EXPLICIT) CHECK(r.span == 42);
        /* The parent is healthy: not poisoned, still allocating. */
        CHECK(!kt_ctx_poisoned(p));
        KtStorage *probe = str(p, "parent still fine");
        kt_drop(p, &probe->h);
    }
    kt_drop(p, &in->h);
    CHECK(live(p) == base);
}
static void isolate_tests(void) {
    KtCtx *p = new_ctx();
    CHECK(run(p, isolate_body) == K_OK && !kt_ctx_poisoned(p) && live(p) == 0);
    kt_ctx_free(p);
    puts("PASS v0.6 supervised isolates: copy-in/copy-out, div-by-zero/explicit/bounds/stack-overflow/OOM/uncaught-throw contained as KT_ISO_TRAPPED, parent healthy (0 leaks)");
}

/* ===================================================================== */
/* 6. Shared@s[T] RCU cell                                                */
/* ===================================================================== */

enum { RCU_READERS = 4, RCU_WRITERS = 2, RCU_SWAPS = 5000, RCU_MIN_READS = 10000 };
typedef struct { KtRcuCell *cell; _Atomic int *writers_done; uint64_t reads; int id; } RcuArgs;
static KtValue snapshot_value(KtCtx *c, int64_t basev) {
    KtValue el[9];
    for (int i = 0; i < 8; i++) el[i] = kt_int(basev + i);
    char buf[48];
    int n = snprintf(buf, sizeof buf, "snap-%lld", (long long)basev);
    el[8] = kt_ref(&kt_str_new(c, buf, (size_t)n)->h);
    KtStorage *a = kt_array_new_val(c, el, 9);
    kt_drop(c, el[8].u.p);
    return kt_ref(&a->h);
}
static void check_snapshot(KtValue v) {
    const KtStorage *a = (const KtStorage *)v.u.p;
    CHECK(v.tag == KT_REF && a->dtype == KT_DTYPE_VAL && kt_array_len(a) == 9 && kt_header_is_shared(&a->h));
    const KtValue *e = a->data;
    for (int i = 1; i < 8; i++) CHECK(e[i].u.i == e[0].u.i + i);
    char buf[48];
    snprintf(buf, sizeof buf, "snap-%lld", (long long)e[0].u.i);
    CHECK(str_is((const KtStorage *)e[8].u.p, buf));
}
static void *rcu_reader(void *arg) {
    RcuArgs *a = arg;
    KtCtx *rc = new_ctx();
    KtRcuReader *r = kt_rcu_reader_new(a->cell);
    CHECK(r);
    uint64_t last = 0;
    while (atomic_load(a->writers_done) < RCU_WRITERS || a->reads < RCU_MIN_READS) {
        if (a->reads % 1000 == 999) {
            KtValue cp = kt_rcu_read_copy(r, rc);
            CHECK(!kt_header_is_shared(cp.u.p));
            KtStorage *s = (KtStorage *)cp.u.p;
            CHECK(kt_array_len(s) == 9 && ((KtValue *)s->data)[1].u.i == ((KtValue *)s->data)[0].u.i + 1);
            kt_value_drop(rc, cp);
        } else {
            KtValue v = kt_rcu_read(r);
            uint64_t ver = kt_rcu_read_version(r);
            CHECK(ver >= last);
            last = ver;
            check_snapshot(v);
            KtHeader *leaf = ((KtValue *)((KtStorage *)v.u.p)->data)[8].u.p;
            kt_retain(rc, leaf); kt_drop(rc, leaf); /* atomic on shared nodes */
            kt_rcu_read_end(r);
        }
        ++a->reads;
    }
    kt_rcu_reader_free(r);
    CHECK(live(rc) == 0);
    kt_ctx_free(rc);
    return NULL;
}
static void *rcu_writer(void *arg) {
    RcuArgs *a = arg;
    KtCtx *wc = new_ctx();
    for (int k = 0; k < RCU_SWAPS; k++) {
        KtValue v = snapshot_value(wc, ((int64_t)(a->id + 1) * 1000000 + k) * 16);
        CHECK(kt_rcu_swap(a->cell, wc, v) == KT_RCU_OK);
        kt_value_drop(wc, v);
    }
    CHECK(live(wc) == 0);
    kt_ctx_free(wc);
    atomic_fetch_add(a->writers_done, 1);
    return NULL;
}
static void rcu_tests(void) {
    KtCtx *c = new_ctx();
    KtValue init = snapshot_value(c, 0);
    int err = -1;
    KtRcuCell *cell = kt_rcu_cell_new(c, init, &err);
    CHECK(cell && err == KT_RCU_OK);
    kt_value_drop(c, init);
    _Atomic int done = 0;
    RcuArgs ra[RCU_READERS + RCU_WRITERS];
    pthread_t th[RCU_READERS + RCU_WRITERS];
    for (int i = 0; i < RCU_READERS + RCU_WRITERS; i++) {
        ra[i] = (RcuArgs){ cell, &done, 0, i };
        CHECK(pthread_create(&th[i], NULL, i < RCU_READERS ? rcu_reader : rcu_writer, &ra[i]) == 0);
    }
    uint64_t reads = 0;
    for (int i = 0; i < RCU_READERS + RCU_WRITERS; i++) { pthread_join(th[i], NULL); reads += ra[i].reads; }
    CHECK(reads >= (uint64_t)RCU_READERS * RCU_MIN_READS);
    /* With no reader active, the next swap reclaims every retired snapshot. */
    KtValue last = snapshot_value(c, 7);
    CHECK(kt_rcu_swap(cell, c, last) == KT_RCU_OK && kt_rcu_retired_count(cell) == 0);
    kt_value_drop(c, last);
    KtRcuReader *r = kt_rcu_reader_new(cell);
    KtValue v = kt_rcu_read(r);
    check_snapshot(v);
    CHECK(((KtValue *)((KtStorage *)v.u.p)->data)[0].u.i == 7 &&
          kt_rcu_read_version(r) == 1 + RCU_WRITERS * RCU_SWAPS + 1);
    /* A pinned reader keeps the old snapshot alive across a swap. */
    KtValue nv = snapshot_value(c, 32);
    CHECK(kt_rcu_swap(cell, c, nv) == KT_RCU_OK && kt_rcu_retired_count(cell) == 1);
    check_snapshot(v);
    kt_value_drop(c, nv);
    kt_rcu_reader_free(r);
    CHECK(live(c) == 0);
    kt_rcu_free(cell);
    kt_ctx_free(c);
    printf("PASS v0.6 Shared@s[T] RCU: %d readers + %d writers, %d swaps + %llu wait-free reads, monotonic untorn snapshots, pin reclamation, pinned snapshot survives (0 leaks)\n",
           RCU_READERS, RCU_WRITERS, RCU_WRITERS * RCU_SWAPS, (unsigned long long)reads);
}

typedef struct { KtRcuCell *cell; KtStorage *other; int result; } LinkAttempt;
static void *rcu_link(void *arg) {
    LinkAttempt *a = arg;
    KtCtx *c = new_ctx();
    a->result = kt_rcu_swap(a->cell, c, kt_ref(&a->other->h));
    kt_ctx_free(c);
    return NULL;
}

/* Neither writer may observe a stale acyclic graph and commit the
 * second edge. Both handles remain borrowed until the writers join. */
static void rcu_link_tests(KtCtx *c) {
    KtStorage *a = kt_rcu_handle_new(c, kt_int(1)), *b = kt_rcu_handle_new(c, kt_int(2));
    CHECK(kt_header_mark_shared(c, &a->h) && kt_header_mark_shared(c, &b->h));
    LinkAttempt attempts[2] = { { kt_rcu_handle_cell(c, a), b, -1 }, { kt_rcu_handle_cell(c, b), a, -1 } };
    pthread_t writers[2];
    for (int i = 0; i < 2; ++i) CHECK(pthread_create(&writers[i], NULL, rcu_link, &attempts[i]) == 0);
    for (int i = 0; i < 2; ++i) CHECK(pthread_join(writers[i], NULL) == 0);
    int winner = attempts[0].result == KT_RCU_OK ? 0 : 1;
    CHECK(attempts[winner].result == KT_RCU_OK && attempts[1 - winner].result == KT_RCU_E_CYCLE);
    /* Removing the first edge must make the second legal again. */
    CHECK(kt_rcu_swap(attempts[winner].cell, c, kt_unit()) == KT_RCU_OK);
    CHECK(kt_rcu_swap(attempts[1 - winner].cell, c, kt_ref(&attempts[1 - winner].other->h)) == KT_RCU_OK);
    kt_drop(c, &a->h);
    kt_drop(c, &b->h);
    CHECK(live(c) == 0 && kt_stats(c).shared_cells == 0 && kt_stats(c).snapshot_bytes == 0);
}

static void rcu_oom_read(KtCtx *c, void *arg) {
    /* Reader and message guards succeed, unpacking the payload traps. */
    kt_fail_after(c, 2);
    (void)kt_rcu_handle_read(c, arg);
}
static void *rcu_free_on_thread(void *arg) {
    kt_ctx_adopt(arg);
    kt_ctx_free(arg);
    return NULL;
}

/* Drop the creator, its context, and the destination, with a transfer
 * message and a pinned reader taking turns as the last live owner. */
static void rcu_lifetime_tests(void) {
    KtCtx *c = new_ctx(), *dst = kt_ctx_new_child(c);
    CHECK(dst && kt_stats(c).shared_cells == 0 && kt_stats(c).snapshot_bytes == 0);
    KtValue v = snapshot_value(c, 17);
    KtStorage *h = kt_rcu_handle_new(c, v);
    kt_value_drop(c, v);
    KtXfer *x = NULL;
    CHECK(kt_xfer_pack(c, kt_ref(&h->h), &x) == 0);
    kt_ctx_free(c); /* bulk teardown, without a normal drop */
    CHECK(kt_stats(dst).shared_cells == 1);
    KtCtx *broken = kt_ctx_new_child(dst);
    CHECK(broken);
    KtValue copy = kt_xfer_unpack(broken, x);
    CHECK(kt_ctx_run(broken, rcu_oom_read, copy.u.p) == K_TRAP);
    kt_ctx_free(broken);
    KtValue alias = kt_xfer_unpack(dst, x);
    kt_xfer_free(x);
    KtRcuCell *cell = kt_rcu_handle_cell(dst, (KtStorage *)alias.u.p);
    KtRcuReader *r = kt_rcu_reader_new(cell);
    CHECK(r);
    KtValue pinned = kt_rcu_read(r);
    uint64_t bytes = kt_stats(dst).snapshot_bytes;
    CHECK(bytes > 0 && kt_rcu_read_version(r) == 1);
    for (int i = 0; i < 1000; ++i) {
        v = snapshot_value(dst, i);
        CHECK(kt_rcu_swap(cell, dst, v) == KT_RCU_OK);
        kt_value_drop(dst, v);
        CHECK(kt_rcu_retired_count(cell) == 1 && kt_stats(dst).snapshot_bytes == 2 * bytes);
    }
    KtCtx *observer = kt_ctx_new_child(dst);
    CHECK(observer);
    pthread_t destroyer;
    CHECK(pthread_create(&destroyer, NULL, rcu_free_on_thread, dst) == 0);
    CHECK(pthread_join(destroyer, NULL) == 0);
    dst = observer;
    CHECK(kt_stats(dst).shared_cells == 1);
    check_snapshot(pinned);
    CHECK(((KtValue *)((KtStorage *)pinned.u.p)->data)[0].u.i == 17);
    kt_rcu_reader_free(r);
    CHECK(kt_stats(dst).shared_cells == 0 && kt_stats(dst).snapshot_bytes == 0);

    rcu_link_tests(dst);

    /* Thousands of complete lifetimes on the same still-running context. */
    for (int i = 0; i < 4096; ++i) {
        KtStorage *inner = kt_rcu_handle_new(dst, kt_int(i));
        KtStorage *outer = kt_rcu_handle_new(dst, kt_ref(&inner->h));
        KtValue old;
        CHECK(kt_rcu_swap_copy(kt_rcu_handle_cell(dst, inner), dst, kt_ref(&outer->h), &old) == KT_RCU_E_CYCLE);
        CHECK(old.tag == KT_UNIT);
        kt_drop(dst, &inner->h);
        CHECK(kt_stats(dst).shared_cells == 2);
        kt_drop(dst, &outer->h);
        CHECK(live(dst) == 0 && kt_stats(dst).shared_cells == 0 && kt_stats(dst).snapshot_bytes == 0);
    }
    kt_ctx_free(dst);
    puts("PASS Shared transfer, owner teardown, exact pin, cycle rejection and 4096 nested lifetimes");
}

/* FB2: `shared::swap` is kt_rcu_swap_copy, one atomic exchange. 8 threads
 * swap 2500 distinct boxes each; every value installed is handed back as
 * someone's old value exactly once (or is the final one): no duplicates,
 * none lost. A read-then-swap would hand two swappers the same old value. */
enum { SWAP_THREADS = 8, SWAPS_EACH = 2500 };
typedef struct { KtRcuCell *cell; int id; int64_t *got; } SwapArgs;
static void *swap_worker(void *arg) {
    SwapArgs *a = arg;
    KtCtx *wc = new_ctx();
    for (int k = 0; k < SWAPS_EACH; k++) {
        Box *b = box(wc, (int64_t)(a->id + 1) * 1000000 + k);
        KtValue old = kt_unit();
        CHECK(kt_rcu_swap_copy(a->cell, wc, kt_ref(&b->h), &old) == KT_RCU_OK);
        kt_drop(wc, &b->h);
        CHECK(old.tag == KT_REF && !kt_header_is_shared(old.u.p) && rc_of(old.u.p) == 1);
        a->got[k] = ((Box *)old.u.p)->v;
        kt_value_drop(wc, old);
    }
    CHECK(live(wc) == 0);
    kt_ctx_free(wc);
    return NULL;
}
static int cmp_i64(const void *x, const void *y) {
    int64_t a = *(const int64_t *)x, b = *(const int64_t *)y;
    return (a > b) - (a < b);
}
static void rcu_swap_tests(void) {
    enum { TOTAL = SWAP_THREADS * SWAPS_EACH };
    KtCtx *c = new_ctx();
    Box *b0 = box(c, 0);
    int err = -1;
    KtRcuCell *cell = kt_rcu_cell_new(c, kt_ref(&b0->h), &err);
    CHECK(cell && err == KT_RCU_OK);
    kt_drop(c, &b0->h);
    int64_t *got = calloc(TOTAL + 1, sizeof *got), *want = calloc(TOTAL + 1, sizeof *want);
    CHECK(got && want);
    SwapArgs sa[SWAP_THREADS];
    pthread_t th[SWAP_THREADS];
    for (int i = 0; i < SWAP_THREADS; i++) {
        sa[i] = (SwapArgs){ cell, i, got + (size_t)i * SWAPS_EACH };
        CHECK(pthread_create(&th[i], NULL, swap_worker, &sa[i]) == 0);
    }
    for (int i = 0; i < SWAP_THREADS; i++) pthread_join(th[i], NULL);
    KtRcuReader *r = kt_rcu_reader_new(cell);
    CHECK(r);
    KtValue fin = kt_rcu_read(r);
    CHECK(kt_rcu_read_version(r) == 1 + (uint64_t)TOTAL);
    got[TOTAL] = ((Box *)fin.u.p)->v;
    kt_rcu_read_end(r);
    kt_rcu_reader_free(r);
    want[0] = 0;
    for (int i = 0; i < SWAP_THREADS; i++)
        for (int k = 0; k < SWAPS_EACH; k++) want[1 + i * SWAPS_EACH + k] = (int64_t)(i + 1) * 1000000 + k;
    qsort(got, TOTAL + 1, sizeof *got, cmp_i64);
    qsort(want, TOTAL + 1, sizeof *want, cmp_i64);
    int dups = 0, lost = 0;
    for (int i = 0; i < TOTAL; i++) dups += got[i] == got[i + 1];
    for (int i = 0; i <= TOTAL; i++) lost += got[i] != want[i];
    CHECK(dups == 0 && lost == 0);
    free(got);
    free(want);
    kt_rcu_free(cell);
    CHECK(live(c) == 0);
    kt_ctx_free(c);
    printf("PASS v0.6 shared::swap (kt_rcu_swap_copy): %d threads x %d swaps, every old value returned exactly once (0 duplicates, 0 lost, 0 leaks)\n",
           SWAP_THREADS, SWAPS_EACH);
}

/* ===================================================================== */
/* 7. Net capability + reactor                                            */
/* ===================================================================== */

static const char MSG[] = "hello-ker-v0.6";
#define MSGLEN (sizeof MSG - 1)
typedef struct {
    KtListener *l; KtConn *conn; char buf[64]; size_t have, sent; int state, outcome, fin, last_rc;
    int64_t read_deadline;   /* -2 = none chosen yet */
    int echo;                /* server: echo back; client: send first */
    const KtNetPolicy *policy; uint16_t port; int send_nothing;
} NetSt;
static void net_fin(KtCtx *c, KtAsyncTask *t, void *p, int32_t outcome) {
    (void)t;
    NetSt *s = p;
    s->fin = 1; s->outcome = outcome;
    if (s->conn) { kt_conn_close(c, s->conn); s->conn = NULL; }
}
static int32_t server_step(KtCtx *c, KtAsyncTask *t, void *p) {
    (void)c;
    NetSt *s = p;
    for (;;) {
        int rc; size_t n = 0;
        switch (s->state) {
        case 0:
            rc = kt_listener_accept_async(t, s->l, &s->conn, kt_monotonic_ms() + 5000);
            if (rc == KT_NET_E_PENDING) return K_YIELD;
            CHECK(rc == KT_NET_OK);
            s->state = 1; break;
        case 1:
            rc = kt_conn_read_async(t, s->conn, s->buf + s->have, MSGLEN - s->have, &n, s->read_deadline);
            if (rc == KT_NET_E_PENDING) return K_YIELD;
            s->last_rc = rc;
            if (rc != KT_NET_OK) return K_OK;     /* timeout or closed: recorded */
            s->have += n;
            if (s->have == MSGLEN) s->state = 2;
            break;
        case 2:
            rc = kt_conn_write_async(t, s->conn, s->buf + s->sent, MSGLEN - s->sent, &n, -1);
            if (rc == KT_NET_E_PENDING) return K_YIELD;
            CHECK(rc == KT_NET_OK);
            s->sent += n;
            if (s->sent == MSGLEN) return K_OK;
            break;
        }
    }
}
static int32_t client_step(KtCtx *c, KtAsyncTask *t, void *p) {
    NetSt *s = p;
    for (;;) {
        int rc; size_t n = 0;
        switch (s->state) {
        case 0:
            CHECK(kt_net_connect(c, s->policy, "127.0.0.1", s->port, &s->conn) == KT_NET_OK);
            s->state = 1; break;
        case 1:
            rc = kt_conn_connected_async(t, s->conn, kt_monotonic_ms() + 5000);
            if (rc == KT_NET_E_PENDING) return K_YIELD;
            CHECK(rc == KT_NET_OK);
            s->state = s->send_nothing ? 3 : 2; break;
        case 2:
            rc = kt_conn_write_async(t, s->conn, MSG + s->sent, MSGLEN - s->sent, &n, -1);
            if (rc == KT_NET_E_PENDING) return K_YIELD;
            CHECK(rc == KT_NET_OK);
            s->sent += n;
            if (s->sent == MSGLEN) s->state = 3;
            break;
        case 3:
            rc = kt_conn_read_async(t, s->conn, s->buf + s->have, sizeof s->buf - 1 - s->have, &n, -1);
            if (rc == KT_NET_E_PENDING) return K_YIELD;
            s->last_rc = rc;
            if (rc != KT_NET_OK) return K_OK;
            s->have += n;
            if (s->have == MSGLEN) return K_OK;
            break;
        }
    }
}
static int g_fds_before;
static void net_policy_checks(void) {
    KtNetRule root_rules[] = {
        { "127.0.0.1", 1024, 65535, KT_NET_CONNECT },
        { "127.0.0.1", 0, 0, KT_NET_LISTEN },
        { "10.0.0.0/8", 80, 80, KT_NET_CONNECT },
    };
    int err = -1;
    KtNetPolicy *root = kt_net_policy_new(root_rules, 3, &err);
    CHECK(root && err == KT_NET_OK && kt_net_policy_rule_count(root) == 3);
    CHECK(kt_net_policy_check(root, "10.1.2.3", 80, KT_NET_CONNECT) == KT_NET_OK);
    CHECK(kt_net_policy_check(root, "::ffff:10.1.2.3", 80, KT_NET_CONNECT) == KT_NET_OK); /* v4-mapped = v4 */
    CHECK(kt_net_policy_check(root, "10.1.2.3", 81, KT_NET_CONNECT) == KT_NET_E_DENIED);
    CHECK(kt_net_policy_check(root, "11.1.2.3", 80, KT_NET_CONNECT) == KT_NET_E_DENIED);
    CHECK(kt_net_policy_check(root, "10.1.2.3", 80, KT_NET_LISTEN) == KT_NET_E_DENIED);
    CHECK(kt_net_policy_check(root, "::1", 2000, KT_NET_CONNECT) == KT_NET_E_DENIED);
    CHECK(kt_net_policy_check(root, "example.com", 80, KT_NET_CONNECT) == KT_NET_E_INVALID);
    CHECK(!strcmp(kt_net_error_name(KT_NET_E_DENIED), "E_NET_DENIED"));
    /* Attenuation narrows: the child keeps only 127.0.0.1:5000. */
    KtNetRule narrow[] = { { "127.0.0.1", 5000, 5000, KT_NET_CONNECT } };
    KtNetPolicy *child = kt_net_policy_attenuate(root, narrow, 1, &err);
    CHECK(child && kt_net_policy_rule_count(child) == 1);
    CHECK(kt_net_policy_check(child, "127.0.0.1", 5000, KT_NET_CONNECT) == KT_NET_OK);
    CHECK(kt_net_policy_check(child, "127.0.0.1", 5001, KT_NET_CONNECT) == KT_NET_E_DENIED);
    CHECK(kt_net_policy_check(child, "10.1.2.3", 80, KT_NET_CONNECT) == KT_NET_E_DENIED);
    /* Asking for everything from the child cannot re-allow a parent-only port. */
    KtNetRule wide[] = { { "0.0.0.0/0", 0, 65535, KT_NET_CONNECT | KT_NET_LISTEN }, { "localhost", 1, 65535, KT_NET_CONNECT } };
    KtNetPolicy *grand = kt_net_policy_attenuate(child, wide, 2, &err);
    CHECK(grand && kt_net_policy_check(grand, "127.0.0.1", 5000, KT_NET_CONNECT) == KT_NET_OK);
    CHECK(kt_net_policy_check(grand, "127.0.0.1", 6000, KT_NET_CONNECT) == KT_NET_E_DENIED);
    CHECK(kt_net_policy_check(grand, "10.1.2.3", 80, KT_NET_CONNECT) == KT_NET_E_DENIED);
    CHECK(kt_net_policy_check(grand, "127.0.0.1", 0, KT_NET_LISTEN) == KT_NET_E_DENIED);
    /* Prefix meets: a /8 under a /16 parent is clipped to the /16. */
    KtNetRule p16[] = { { "10.20.0.0/16", 1, 100, KT_NET_CONNECT } };
    KtNetPolicy *pp = kt_net_policy_new(p16, 1, &err);
    KtNetRule r8[] = { { "10.0.0.0/8", 50, 200, KT_NET_CONNECT } };
    KtNetPolicy *cc = kt_net_policy_attenuate(pp, r8, 1, &err);
    CHECK(kt_net_policy_check(cc, "10.20.9.9", 60, KT_NET_CONNECT) == KT_NET_OK);
    CHECK(kt_net_policy_check(cc, "10.21.9.9", 60, KT_NET_CONNECT) == KT_NET_E_DENIED);
    CHECK(kt_net_policy_check(cc, "10.20.9.9", 101, KT_NET_CONNECT) == KT_NET_E_DENIED);
    KtNetRule bad[] = { { "10.0.0.0/33", 1, 2, KT_NET_CONNECT } };
    CHECK(!kt_net_policy_new(bad, 1, &err) && err == KT_NET_E_INVALID);
    KtNetPolicy *none = kt_net_policy_new(NULL, 0, &err);
    CHECK(none && kt_net_policy_check(none, "127.0.0.1", 80, KT_NET_CONNECT) == KT_NET_E_DENIED);
    kt_net_policy_free(root); kt_net_policy_free(child); kt_net_policy_free(grand);
    kt_net_policy_free(pp); kt_net_policy_free(cc); kt_net_policy_free(none);
}
static void net_body(KtCtx *c) {
    uint64_t base = live(c);
    KtNetRule rules[] = {
        { "127.0.0.1", 0, 0, KT_NET_LISTEN },
        { "127.0.0.1", 1024, 65535, KT_NET_CONNECT },
    };
    int err;
    KtNetPolicy *root = kt_net_policy_new(rules, 2, &err);
    KtListener *l = NULL;
    /* Denied before any syscall: no socket is created. */
    int fds = count_fds();
    KtConn *k = NULL;
    CHECK(kt_net_connect(c, root, "10.0.0.1", 8080, &k) == KT_NET_E_DENIED && !k);
    CHECK(kt_net_connect(c, root, "127.0.0.1", 80, &k) == KT_NET_E_DENIED && !k);
    CHECK(kt_net_listen(c, root, "127.0.0.1", 8080, 4, &l) == KT_NET_E_DENIED && !l);
    CHECK(count_fds() == fds);
    CHECK(kt_net_listen(c, root, "127.0.0.1", 0, 8, &l) == KT_NET_OK && l);
    uint16_t port = kt_listener_port(l);
    CHECK(port >= 1024);
    KtNetRule only[] = { { "127.0.0.1", port, port, KT_NET_CONNECT } };
    KtNetPolicy *child = kt_net_policy_attenuate(root, only, 1, &err);
    CHECK(kt_net_connect(c, child, "127.0.0.1", (uint16_t)(port == 65535 ? port - 1 : port + 1), &k) == KT_NET_E_DENIED);
    KtAsync *as = kt_async_new(c);

    /* Echo over the reactor. */
    NetSt srv = { 0 }, cli = { 0 };
    srv.l = l; srv.read_deadline = kt_monotonic_ms() + 5000;
    cli.policy = child; cli.port = port;
    KtTaskGroup *g = kt_task_group_new(as, NULL);
    kt_task_group_spawn(g, server_step, net_fin, &srv);
    kt_task_group_spawn(g, client_step, net_fin, &cli);
    CHECK(kt_task_group_join(g) == K_OK);
    CHECK(srv.outcome == KT_TASK_COMPLETED && cli.outcome == KT_TASK_COMPLETED && srv.fin && cli.fin);
    CHECK(cli.have == MSGLEN && !memcmp(cli.buf, MSG, MSGLEN) && !srv.conn && !cli.conn);
    kt_task_group_free(g);

    /* A read deadline expires. */
    NetSt srv2 = { 0 }, cli2 = { 0 };
    srv2.l = l; srv2.read_deadline = kt_monotonic_ms() + 40;
    cli2.policy = child; cli2.port = port; cli2.send_nothing = 1;
    g = kt_task_group_new(as, NULL);
    kt_task_group_spawn(g, server_step, net_fin, &srv2);
    kt_task_group_spawn(g, client_step, net_fin, &cli2);
    CHECK(kt_task_group_join(g) == K_OK);
    CHECK(srv2.last_rc == KT_NET_E_TIMEOUT && cli2.last_rc == KT_NET_E_CLOSED); /* server closed on finish */
    kt_task_group_free(g);

    /* Cancelling blocked reads from another thread closes both ends. */
    NetSt srv3 = { 0 }, cli3 = { 0 };
    srv3.l = l; srv3.read_deadline = -1;
    cli3.policy = child; cli3.port = port; cli3.send_nothing = 1;
    g = kt_task_group_new(as, NULL);
    kt_task_group_spawn(g, server_step, net_fin, &srv3);
    kt_task_group_spawn(g, client_step, net_fin, &cli3);
    CancelArgs ca = { NULL, g, 40 };
    pthread_t th;
    CHECK(pthread_create(&th, NULL, cancel_later, &ca) == 0);
    CHECK(kt_task_group_join(g) == K_ABORT);
    pthread_join(th, NULL);
    CHECK(srv3.outcome == KT_TASK_CANCELLED && cli3.outcome == KT_TASK_CANCELLED && !srv3.conn && !cli3.conn);
    kt_task_group_free(g);

    kt_async_free(as);
    kt_listener_close(c, l);
    kt_net_policy_free(child); kt_net_policy_free(root);
    CHECK(live(c) == base && count_fds() == g_fds_before);
}
static void net_trap_body(KtCtx *c) {
    KtNetRule rules[] = { { "localhost", 0, 65535, KT_NET_CONNECT | KT_NET_LISTEN } };
    KtNetPolicy *p = kt_net_policy_new(rules, 1, NULL);
    KtListener *l = NULL; KtConn *k = NULL;
    CHECK(kt_net_listen(c, p, "localhost", 0, 4, &l) == KT_NET_OK);
    CHECK(kt_net_connect(c, p, "127.0.0.1", kt_listener_port(l), &k) == KT_NET_OK);
    (void)kt_async_new(c);
    kt_net_policy_free(p);
    CHECK(count_fds() > g_fds_before);
    kt_trap(c, KT_ERR_EXPLICIT, 0, "trap with open sockets");
}
static void net_tests(void) {
    net_policy_checks();
    g_fds_before = count_fds();
    KtCtx *c = new_ctx();
    CHECK(run(c, net_body) == K_OK);
    kt_ctx_free(c);
    KtCtx *t = new_ctx();
    CHECK(run(t, net_trap_body) == K_TRAP && count_fds() == g_fds_before); /* the trap closed them */
    kt_ctx_free(t);
    printf("PASS v0.6 Net@%s: deny-by-default allowlist, attenuation only narrows, denied before any syscall, nonblocking loopback echo, read deadline, cross-thread cancel of blocked reads, trap closes sockets (0 leaked fds)\n",
           kt_reactor_backend());
}


/* ===================================================================== */
/* 8. v0.8 Tensor transfer (par_map, isolate, RCU Shared, all 7 dtypes)   */
/* ===================================================================== */

static KtTensor *make_test_tensor(KtCtx *c, uint16_t dt, size_t n, uint8_t seed) {
    size_t elem = kt_dtype_size(dt);
    size_t bytes = n * elem;
    unsigned char *tmp = (unsigned char *)malloc(bytes ? bytes : 1u);
    CHECK(tmp != NULL);
    for (size_t i = 0; i < bytes; i++) tmp[i] = (unsigned char)((seed + i * 13u) & 0xFFu);
    KtStorage *st = kt_storage_new_tensor(c, dt, tmp, bytes);
    free(tmp);
    int64_t dims[1] = { (int64_t)n };
    int64_t strides[1] = { 1 };
    KtShape *sh = kt_shape_new(c, 1u, dims, strides);
    return kt_tensor_new(c, st, sh, 0u);
}

static KtValue par_tensor_work(KtCtx *c, KtValue x, KtHeader *env, void *aux) {
    (void)env; (void)aux;
    CHECK(x.tag == KT_REF && x.u.p && x.u.p->desc_id == KT_D_TENSOR);
    const KtTensor *t = (const KtTensor *)x.u.p;
    uint16_t dt = t->storage->dtype;
    size_t bytes = (size_t)t->storage->bytes;
    size_t elem = kt_dtype_size(dt);
    size_t n = elem ? bytes / elem : 0u;
    KtTensor *out = make_test_tensor(c, dt, n, (uint8_t)(dt + 7u));
    return kt_ref(&out->h);
}

static KtValue iso_tensor_work(KtCtx *c, KtValue arg, void *ud) {
    (void)ud;
    CHECK(arg.tag == KT_REF && arg.u.p && arg.u.p->desc_id == KT_D_TENSOR);
    const KtTensor *t = (const KtTensor *)arg.u.p;
    CHECK(t->ndim == 1u && t->storage->dtype == KT_DTYPE_F64);
    CHECK((t->storage->flags & KT_STORAGE_OUTLINE) != 0);
    size_t n = (size_t)t->shape->dims_strides[0];
    CHECK(n == 600u);
    KtTensor *out = make_test_tensor(c, KT_DTYPE_F64, n, 99u);
    return kt_ref(&out->h);
}

typedef struct { KtRcuCell *cell; _Atomic int *done; int id; } TensorRcuArg;

static void *tensor_rcu_reader(void *arg) {
    TensorRcuArg *a = (TensorRcuArg *)arg;
    KtCtx *rc = new_ctx();
    KtRcuReader *r = kt_rcu_reader_new(a->cell);
    CHECK(r != NULL);
    int reads = 0;
    while (atomic_load(a->done) == 0 || reads < 500) {
        KtValue v = kt_rcu_read(r);
        CHECK(v.tag == KT_REF && v.u.p && v.u.p->desc_id == KT_D_TENSOR);
        const KtTensor *t = (const KtTensor *)v.u.p;
        CHECK(kt_header_is_shared(&t->h) && kt_header_is_shared(&t->shape->h) && kt_header_is_shared(&t->storage->h));
        CHECK(t->ndim == 1u && t->shape->dims_strides[0] == 600);
        kt_rcu_read_end(r);
        if ((reads & 63) == 63) {
            KtValue cp = kt_rcu_read_copy(r, rc);
            CHECK(cp.tag == KT_REF && cp.u.p->desc_id == KT_D_TENSOR && !kt_header_is_shared(cp.u.p));
            kt_value_drop(rc, cp);
        }
        reads++;
    }
    kt_rcu_reader_free(r);
    CHECK(live(rc) == 0);
    kt_ctx_free(rc);
    return NULL;
}

static void tensor_async_body(KtCtx *c) {
    uint64_t base = live(c);
    static const uint16_t dtypes[7] = {
        KT_DTYPE_F64, KT_DTYPE_F32, KT_DTYPE_BF16, KT_DTYPE_F16,
        KT_DTYPE_I64, KT_DTYPE_I32, KT_DTYPE_BOOL
    };
    /* 1. xfer pack/unpack across all 7 dtypes (inline + outline) + non-canonical view */
    KtCtx *dst = new_ctx();
    for (size_t i = 0; i < 7u; i++) {
        size_t n = (i == 0u) ? 600u : 12u; /* i==0 exercises KT_STORAGE_OUTLINE */
        KtTensor *t = make_test_tensor(c, dtypes[i], n, (uint8_t)(i + 1u));
        if (i == 0u) CHECK((t->storage->flags & KT_STORAGE_OUTLINE) != 0);
        KtXfer *x = NULL;
        CHECK(kt_xfer_pack(c, kt_ref(&t->h), &x) == 0u && x != NULL);
        KtValue u = kt_xfer_unpack(dst, x);
        kt_xfer_free(x);
        CHECK(u.tag == KT_REF && u.u.p && u.u.p->desc_id == KT_D_TENSOR);
        const KtTensor *ut = (const KtTensor *)u.u.p;
        CHECK(ut->storage->dtype == dtypes[i] && ut->ndim == 1u && ut->shape->dims_strides[0] == (int64_t)n);
        CHECK(ut->storage->bytes == t->storage->bytes);
        CHECK(memcmp(ut->storage->data, t->storage->data, (size_t)t->storage->bytes) == 0);
        if (i == 0u) CHECK((ut->storage->flags & KT_STORAGE_OUTLINE) != 0);
        kt_value_drop(dst, u);
        kt_drop(c, &t->h);
    }
    /* Non-canonical strided view with nonzero byte_offset */
    {
        KtTensor *base_t = make_test_tensor(c, KT_DTYPE_F32, 16u, 55u);
        int64_t vdims[2] = { 2, 3 }, vstrides[2] = { 1, 2 };
        KtShape *vsh = kt_shape_new(c, 2u, vdims, vstrides);
        kt_retain(c, &base_t->storage->h);
        KtTensor *view = kt_tensor_new(c, base_t->storage, vsh, 8u);
        KtXfer *x = NULL;
        CHECK(kt_xfer_pack(c, kt_ref(&view->h), &x) == 0u && x != NULL);
        KtValue u = kt_xfer_unpack(dst, x);
        kt_xfer_free(x);
        const KtTensor *uv = (const KtTensor *)u.u.p;
        CHECK(uv->ndim == 2u && uv->byte_offset == 8u && uv->flags == view->flags);
        CHECK(uv->shape->dims_strides[0] == 2 && uv->shape->dims_strides[1] == 3);
        CHECK(uv->shape->dims_strides[2] == 1 && uv->shape->dims_strides[3] == 2);
        kt_value_drop(dst, u);
        kt_drop(c, &view->h);
        kt_drop(c, &base_t->h);
    }
    CHECK(live(dst) == 0);
    kt_ctx_free(dst);

    /* 2. kt_par_map over all 7 dtypes (including outline) */
    KtValue elems[7];
    for (size_t i = 0; i < 7u; i++) {
        KtTensor *t = make_test_tensor(c, dtypes[i], (i == 0u) ? 600u : 8u, (uint8_t)(i + 10u));
        elems[i] = kt_ref(&t->h);
    }
    KtStorage *in_arr = kt_array_new_val(c, elems, 7u);
    for (size_t i = 0; i < 7u; i++) kt_value_drop(c, elems[i]);
    KtPool *pool = kt_pool_new(4u);
    CHECK(pool != NULL);
    KtStorage *out_arr = kt_par_map(c, pool, in_arr, par_tensor_work, NULL, NULL, KT_DTYPE_VAL, 1);
    kt_pool_free(pool);
    CHECK(out_arr != NULL && kt_array_len(out_arr) == 7u);
    for (size_t i = 0; i < 7u; i++) {
        KtValue ov = ((const KtValue *)out_arr->data)[i];
        CHECK(ov.tag == KT_REF && ov.u.p && ov.u.p->desc_id == KT_D_TENSOR);
        CHECK(((const KtTensor *)ov.u.p)->storage->dtype == dtypes[i]);
    }
    kt_drop(c, &out_arr->h);
    kt_drop(c, &in_arr->h);

    /* 3. kt_isolate_run with outline KtTensor in and out */
    KtTensor *big = make_test_tensor(c, KT_DTYPE_F64, 600u, 33u);
    KtIsolateResult ir;
    CHECK(kt_isolate_run(c, iso_tensor_work, kt_ref(&big->h), NULL, NULL, &ir) == KT_ISO_OK);
    CHECK(ir.status == KT_ISO_OK && ir.value.tag == KT_REF && ir.value.u.p->desc_id == KT_D_TENSOR);
    CHECK((((const KtTensor *)ir.value.u.p)->storage->flags & KT_STORAGE_OUTLINE) != 0);
    kt_value_drop(c, ir.value);
    kt_drop(c, &big->h);

    /* 4. KtRcuCell concurrent readers + writer swapping outline KtTensor under TSan */
    KtTensor *init_t = make_test_tensor(c, KT_DTYPE_F64, 600u, 1u);
    int rerr = -1;
    KtRcuCell *cell = kt_rcu_cell_new(c, kt_ref(&init_t->h), &rerr);
    CHECK(cell != NULL && rerr == KT_RCU_OK);
    kt_drop(c, &init_t->h);
    _Atomic int rdone = 0;
    pthread_t rth[2];
    TensorRcuArg rargs[2] = { { cell, &rdone, 0 }, { cell, &rdone, 1 } };
    for (int i = 0; i < 2; i++) CHECK(pthread_create(&rth[i], NULL, tensor_rcu_reader, &rargs[i]) == 0);
    for (int k = 0; k < 200; k++) {
        KtTensor *nt = make_test_tensor(c, KT_DTYPE_F64, 600u, (uint8_t)(k + 2));
        CHECK(kt_rcu_swap(cell, c, kt_ref(&nt->h)) == KT_RCU_OK);
        kt_drop(c, &nt->h);
    }
    atomic_store(&rdone, 1);
    for (int i = 0; i < 2; i++) pthread_join(rth[i], NULL);
    kt_rcu_free(cell);

    CHECK(live(c) == base);
}

static void tensor_async_tests(void) {
    KtCtx *c = new_ctx();
    CHECK(run(c, tensor_async_body) == K_OK && live(c) == 0);
    kt_ctx_free(c);
    puts("PASS v0.8 tensor transfer: all 7 dtypes (inline+outline+strided) across xfer, par_map, isolate & RCU Shared (0 leaks)");
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0); /* progress survives an abort */
    if (argc == 2 && !strcmp(argv[1], "--rcu-only")) {
        rcu_lifetime_tests();
        rcu_tests();
        rcu_swap_tests();
        return 0;
    }
    KtCtx *c = new_ctx();
    mark_shared_tests(c);
    xfer_tests(c);
    CHECK(live(c) == 0);
    kt_ctx_free(c);
    xfer_collection_tests();
    par_map_tests();
    async_tests();
    isolate_tests();
    rcu_lifetime_tests();
    rcu_tests();
    rcu_swap_tests();
    net_tests();
    tensor_async_tests();
    puts("ALL V0.6 ASYNC RUNTIME TESTS PASSED");
    return 0;
}
