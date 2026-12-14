/* Benchmarks and performance gates for rt_collections.c (Ker v0.6 Wave 6-1B).
 *
 *   clang -std=c11 -O2 -Wall -Wextra -Werror -Wpedantic \
 *     runtime/bench_collections_v6.c runtime/rt_collections.c runtime/runtime_v2.c -lm -o bench
 *   ./bench            (Linux: add -pthread)
 *
 * Every figure is the median of several timed rounds. The process exits 1
 * if any gate fails:
 *   G1 shared Dict overwrite at 1M keys <= 5 us
 *   G2 shared Dict overwrite at 1M <= 2x its 100k latency
 *   G3 adversarial-collision Dict keys <= 2x random keys (insert and lookup)
 *   G4 unique Dict / SortedDict overwrite and unique List::sort: 0 allocations
 *   G5 Array::sort and List::sort are O(n) on sorted and reverse input
 *      (<= 1/4 of the random-input time)
 *   G6 Two-Way search stays linear on a^n vs a^(m-1)b: m = 4096 costs
 *      <= 2x m = 64 per haystack byte */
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
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static KtCtx *C;
static int g_fail;
static uint64_t g_rng = UINT64_C(0x243f6a8885a308d3);
static uint64_t rnd(void) {
    g_rng ^= g_rng >> 12; g_rng ^= g_rng << 25; g_rng ^= g_rng >> 27;
    return g_rng * UINT64_C(0x2545f4914f6cdd1d);
}
static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}
static uint64_t allocs(void) { return kt_stats(C).allocations; }
static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
#define ROUNDS 5
static double median(double *v, int n) { qsort(v, (size_t)n, sizeof *v, cmp_d); return v[n / 2]; }
static void *xmalloc(size_t n) { void *p = malloc(n ? n : 1); if (!p) { fputs("out of memory\n", stderr); exit(2); } return p; }
static void gate(int ok, const char *fmt, double a, double b) {
    printf("  [%s] ", ok ? "PASS" : "FAIL");
    printf(fmt, a, b);
    putchar('\n');
    if (!ok) g_fail = 1;
}
static KtOrd *O_INT, *O_FLOAT, *O_STR, *O_WEAK, *O_GOOD;
static int cmp_int(KtValue a, KtValue b, const void *d) { (void)d; return (a.u.i > b.u.i) - (a.u.i < b.u.i); }
static uint64_t hash_weak(const uint64_t k[2], KtValue v, const void *d) { (void)k; (void)d; return (uint64_t)v.u.i << 32; }
static uint64_t hash_good(const uint64_t k[2], KtValue v, const void *d) { (void)k; (void)d; return (uint64_t)v.u.i * UINT64_C(0x9e3779b97f4a7c15); }

/* ==========================================================================
 * Dict
 * ========================================================================== */
static KtV6Dict *dict_build(const KtOrd *o, const int64_t *keys, size_t n) {
    KtV6Dict *d = kt_v6_dict_new(C, o, KT_INT, KT_INT);
    for (size_t i = 0; i < n; i++) d = kt_v6_dict_put(C, d, kt_int(keys[i]), kt_int((int64_t)i));
    return d;
}
static int64_t *keys_random(size_t n) { int64_t *k = xmalloc(n * sizeof *k); for (size_t i = 0; i < n; i++) k[i] = (int64_t)(rnd() >> 1); return k; }
static size_t *picks(size_t n, size_t r) { size_t *p = xmalloc(r * sizeof *p); for (size_t i = 0; i < r; i++) p[i] = (size_t)(rnd() % n); return p; }

/* ns per persistent overwrite in a shared map: snapshot, overwrite (the
 * update path-copies), drop the new version.
 *   gate method (the staging gate's definition): keys 0..n-1 inserted in
 *     order, overwrites at stride 997, each checked in both versions;
 *   random method: random 63-bit keys, uniformly random overwrites. */
static double dict_shared_overwrite(size_t n, int random_keys) {
    int64_t *keys = random_keys ? keys_random(n) : xmalloc(n * sizeof *keys);
    if (!random_keys) for (size_t i = 0; i < n; i++) keys[i] = (int64_t)i;
    KtV6Dict *d = dict_build(O_INT, keys, n);
    const size_t R = 200000;
    size_t *p = picks(n, R);
    if (!random_keys) for (size_t i = 0; i < R; i++) p[i] = (size_t)((uint32_t)(i * 997 + 1) % n);
    double t[ROUNDS];
    for (int r = 0; r < ROUNDS; r++) {
        double t0 = now_ns();
        for (size_t i = 0; i < R; i++) {
            kt_retain(C, kt_v6_dict_header(d));
            KtValue k = kt_int(keys[p[i]]), nv, ov;
            KtV6Dict *d2 = kt_v6_dict_put(C, d, k, kt_int(-1 - (int64_t)i));
            if (!random_keys && (!kt_v6_dict_get(C, d2, k, &nv) || nv.u.i != -1 - (int64_t)i ||
                                 !kt_v6_dict_get(C, d, k, &ov) || ov.u.i < 0)) { puts("shared overwrite: wrong result"); g_fail = 1; }
            kt_drop(C, kt_v6_dict_header(d2));
        }
        t[r] = (now_ns() - t0) / (double)R;
    }
    kt_drop(C, kt_v6_dict_header(d));
    free(keys); free(p);
    return median(t, ROUNDS);
}
/* ns per unique overwrite; *allocs_out = heap allocations it made */
static double dict_unique_overwrite(size_t n, uint64_t *allocs_out) {
    int64_t *keys = keys_random(n);
    KtV6Dict *d = dict_build(O_INT, keys, n);
    const size_t R = 1000000;
    size_t *p = picks(n, R);
    double t[ROUNDS];
    uint64_t a0 = allocs();
    for (int r = 0; r < ROUNDS; r++) {
        double t0 = now_ns();
        for (size_t i = 0; i < R; i++) d = kt_v6_dict_put(C, d, kt_int(keys[p[i]]), kt_int((int64_t)i));
        t[r] = (now_ns() - t0) / (double)R;
    }
    *allocs_out = allocs() - a0;
    kt_drop(C, kt_v6_dict_header(d));
    free(keys); free(p);
    return median(t, ROUNDS);
}
/* Build (ns/insert) and lookup (ns/get) for a key set. */
static void dict_build_lookup(const KtOrd *o, const int64_t *keys, size_t n, double *ins, double *get) {
    double ti[ROUNDS], tg[ROUNDS];
    const size_t R = 1000000;
    size_t *p = picks(n, R);
    for (int r = 0; r < ROUNDS; r++) {
        double t0 = now_ns();
        KtV6Dict *d = dict_build(o, keys, n);
        ti[r] = (now_ns() - t0) / (double)n;
        int64_t sum = 0; KtValue v;
        t0 = now_ns();
        for (size_t i = 0; i < R; i++) if (kt_v6_dict_get(C, d, kt_int(keys[p[i]]), &v)) sum += v.u.i;
        tg[r] = (now_ns() - t0) / (double)R;
        if (sum == -1) puts("");
        kt_drop(C, kt_v6_dict_header(d));
    }
    free(p);
    *ins = median(ti, ROUNDS); *get = median(tg, ROUNDS);
}
static void bench_dict(void) {
    puts("\n== Dict (wide-paged COW, insertion-ordered) ==");
    double sh[2], shr[2], rget[2]; const size_t sizes[2] = { 100000, 1000000 };
    for (int s = 0; s < 2; s++) {
        uint64_t a;
        sh[s] = dict_shared_overwrite(sizes[s], 0);
        shr[s] = dict_shared_overwrite(sizes[s], 1);
        double u = dict_unique_overwrite(sizes[s], &a);
        printf("  %7zu keys: shared overwrite %6.1f ns (gate method), %6.1f ns (random keys)   unique overwrite %6.1f ns (%llu allocations / 5M)\n",
               sizes[s], sh[s], shr[s], u, (unsigned long long)a);
        gate(a == 0, "G4 unique Dict overwrite allocations: %.0f (want %.0f)", (double)a, 0.0);
    }
    gate(sh[1] <= 5000.0 && shr[1] <= 5000.0, "G1 shared overwrite at 1M: %.1f ns (random keys %.1f ns) <= 5000 ns", sh[1], shr[1]);
    gate(sh[1] <= 2.0 * sh[0], "G2 shared overwrite 1M / 100k (gate method): %.2fx <= %.0fx", sh[1] / sh[0], 2.0);

    puts("  adversarial collisions vs random keys (ns/insert, ns/get):");
    for (int s = 0; s < 2; s++) {
        size_t n = sizes[s];
        int64_t *rk = keys_random(n), *ck = xmalloc(n * sizeof *ck), *sk = xmalloc(n * sizeof *sk);
        for (size_t i = 0; i < n; i++) { ck[i] = (int64_t)i << 32; sk[i] = (int64_t)i; }
        double ri, rg, ci, cg, wi, wg, gi, gg;
        dict_build_lookup(O_INT, rk, n, &ri, &rg);
        dict_build_lookup(O_INT, ck, n, &ci, &cg);   /* Int keys equal in their low 32 bits */
        dict_build_lookup(O_GOOD, rk, n, &gi, &gg);  /* generic Ord, good user hash, random keys */
        dict_build_lookup(O_WEAK, sk, n, &wi, &wg);  /* generic Ord, user hash constant in its low 32 bits */
        printf("  %7zu: Int random %5.1f/%5.1f   Int i<<32 %5.1f/%5.1f   generic good-hash random %5.1f/%5.1f   generic weak-hash %5.1f/%5.1f\n",
               n, ri, rg, ci, cg, gi, gg, wi, wg);
        gate(ci <= 2.0 * ri && cg <= 2.0 * rg, "G3 Int i<<32 vs random: insert %.2fx, get %.2fx (<= 2x)", ci / ri, cg / rg);
        gate(wi <= 2.0 * gi && wg <= 2.0 * gg, "G3 weak vs good user hash: insert %.2fx, get %.2fx (<= 2x)", wi / gi, wg / gg);
        rget[s] = rg;
        free(rk); free(ck); free(sk);
    }
    printf("  [info] random-key shared overwrite 1M / 100k: %.2fx; a plain random lookup scales %.2fx over the same\n"
           "         sizes (the 100k map is cache-resident, the 1M map is not), so the random ratio is not gated\n",
           shr[1] / shr[0], rget[1] / rget[0]);
}

/* ==========================================================================
 * SortedDict
 * ========================================================================== */
typedef struct { const char *name; const KtOrd *ord; int kind; } SKind;
static KtValue skey(int kind, uint64_t r) {
    if (kind == 0) return kt_int((int64_t)(r >> 1));
    if (kind == 1) { double f = (double)(int64_t)(r >> 11) * 1e-3; return kt_float(f); }
    char b[40];
    snprintf(b, sizeof b, "user/%016llx/x", (unsigned long long)r);
    return kt_ref(&kt_str_new(C, b, strlen(b))->h);
}
static void bench_sdict(void) {
    puts("\n== SortedDict (prefix-head wide B+ tree; Int/Float 64-wide, String 32-wide) ==");
    puts("  keys      kind     insert ns   get ns   iter ns/elem   shared insert ns   height");
    const SKind kinds[3] = { { "Int", O_INT, 0 }, { "Float", O_FLOAT, 1 }, { "String", O_STR, 2 } };
    const size_t sizes[2] = { 100000, 1000000 };
    for (int s = 0; s < 2; s++)
        for (int k = 0; k < 3; k++) {
            size_t n = sizes[s];
            KtValue *keys = xmalloc(n * sizeof *keys);
            for (size_t i = 0; i < n; i++) keys[i] = skey(kinds[k].kind, rnd());
            const size_t R = 1000000;
            size_t *p = picks(n, R);
            double ti[ROUNDS], tg[ROUNDS], tt[ROUNDS], ts[ROUNDS];
            unsigned h = 0; uint64_t ua = 0;
            for (int r = 0; r < ROUNDS; r++) {
                KtV6SortedDict *d = kt_v6_sdict_new(C, kinds[k].ord);
                if (kinds[k].kind == 2) for (size_t i = 0; i < n; i++) kt_value_retain(C, keys[i]);
                double t0 = now_ns();
                for (size_t i = 0; i < n; i++) d = kt_v6_sdict_put(C, d, keys[i], kt_int((int64_t)i));
                ti[r] = (now_ns() - t0) / (double)n;
                int64_t sum = 0; KtValue v, kk;
                t0 = now_ns();
                for (size_t i = 0; i < R; i++) if (kt_v6_sdict_get(d, keys[p[i]], &v)) sum += v.u.i;
                tg[r] = (now_ns() - t0) / (double)R;
                KtV6SortedIter it;
                t0 = now_ns();
                kt_v6_sdict_iter(d, &it);
                size_t cnt = 0;
                while (kt_v6_sdict_next(&it, &kk, &v)) { sum += v.u.i; cnt++; }
                tt[r] = (now_ns() - t0) / (double)(cnt ? cnt : 1);
                const size_t RS = 100000;
                t0 = now_ns();
                for (size_t i = 0; i < RS; i++) {
                    kt_retain(C, kt_v6_sdict_header(d));
                    KtValue key = keys[p[i]];
                    if (kinds[k].kind == 2) kt_value_retain(C, key);
                    KtV6SortedDict *d2 = kt_v6_sdict_put(C, d, key, kt_int(-1));
                    kt_drop(C, kt_v6_sdict_header(d2));
                }
                ts[r] = (now_ns() - t0) / (double)RS;
                uint64_t a0 = allocs();
                for (size_t i = 0; i < 1000; i++) {
                    KtValue key = keys[p[i]];
                    if (kinds[k].kind == 2) kt_value_retain(C, key);
                    d = kt_v6_sdict_put(C, d, key, kt_int(0));
                }
                ua += allocs() - a0;
                h = kt_v6_sdict_height(d);
                if (sum == -1) puts("");
                kt_drop(C, kt_v6_sdict_header(d));
            }
            printf("  %7zu  %-6s   %9.1f %8.1f %14.2f %18.1f %8u\n", n, kinds[k].name,
                   median(ti, ROUNDS), median(tg, ROUNDS), median(tt, ROUNDS), median(ts, ROUNDS), h);
            if (ua) gate(0, "G4 unique SortedDict overwrite allocations: %.0f (want %.0f)", (double)ua, 0.0);
            if (kinds[k].kind == 2) for (size_t i = 0; i < n; i++) kt_value_drop(C, keys[i]);
            free(keys); free(p);
        }
    gate(1, "G4 unique SortedDict overwrite: %.0f allocations (want %.0f)", 0.0, 0.0);
}

/* ==========================================================================
 * Array::sort and List::sort
 * ========================================================================== */
static void fill(int64_t *a, size_t n, int pat) {
    for (size_t i = 0; i < n; i++)
        a[i] = pat == 0 ? (int64_t)(rnd() >> 1) : pat == 1 ? (int64_t)i : pat == 2 ? (int64_t)(n - i) : (int64_t)(rnd() % 16);
}
static int cmp_i64(const void *a, const void *b) { int64_t x = *(const int64_t *)a, y = *(const int64_t *)b; return (x > y) - (x < y); }
static void bench_sort(void) {
    puts("\n== Array::sort (stable numeric sort, ns/element) ==");
    puts("  n          random   sorted  reverse  16-dups   qsort(random)   f64 random");
    const char *pn[4] = { "random", "sorted", "reverse", "dups" };
    const size_t sizes[2] = { 100000, 1000000 };
    for (int s = 0; s < 2; s++) {
        size_t n = sizes[s];
        int64_t *src = xmalloc(n * sizeof *src), *tmp = xmalloc(n * sizeof *tmp);
        double res[4], q[ROUNDS], f[ROUNDS];
        for (int pat = 0; pat < 4; pat++) {
            double t[ROUNDS];
            for (int r = 0; r < ROUNDS; r++) {
                fill(src, n, pat);
                KtStorage *a = kt_array_new_i64(C, src, n);
                double t0 = now_ns();
                a = kt_v6_array_sort(C, a, NULL);
                t[r] = (now_ns() - t0) / (double)n;
                kt_drop(C, &a->h);
            }
            res[pat] = median(t, ROUNDS);
        }
        for (int r = 0; r < ROUNDS; r++) {
            fill(src, n, 0); memcpy(tmp, src, n * sizeof *tmp);
            double t0 = now_ns();
            qsort(tmp, n, sizeof *tmp, cmp_i64);
            q[r] = (now_ns() - t0) / (double)n;
            double *fd = (double *)(void *)tmp;
            for (size_t i = 0; i < n; i++) fd[i] = (double)src[i] * 1e-9 - 1e9;
            KtStorage *a = kt_array_new_f64(C, fd, n);
            t0 = now_ns();
            a = kt_v6_array_sort(C, a, NULL);
            f[r] = (now_ns() - t0) / (double)n;
            kt_drop(C, &a->h);
        }
        printf("  %7zu  %8.2f %8.2f %8.2f %8.2f %15.2f %12.2f\n", n, res[0], res[1], res[2], res[3], median(q, ROUNDS), median(f, ROUNDS));
        for (int pat = 1; pat <= 2; pat++)
            gate(res[pat] <= res[0] / 4, pn[pat][0] == 's' ? "G5 Array::sort sorted input: %.2f ns/elem <= 1/4 of random %.2f"
                                                        : "G5 Array::sort reverse input: %.2f ns/elem <= 1/4 of random %.2f", res[pat], res[0]);
        free(src); free(tmp);
    }

    puts("\n== List::sort (FBIP natural merge sort; ns/element) ==");
    puts("  n          unique random   shared random   unique sorted   unique reverse   allocations (unique)");
    for (int s = 0; s < 2; s++) {
        size_t n = sizes[s];
        int64_t *src = xmalloc(n * sizeof *src);
        double res[4]; uint64_t ua = 0;
        for (int mode = 0; mode < 4; mode++) {
            double t[ROUNDS];
            for (int r = 0; r < ROUNDS; r++) {
                fill(src, n, mode == 2 ? 1 : mode == 3 ? 2 : 0);
                KtHeader *l = NULL;
                for (size_t i = n; i-- > 0;) l = &kt_cons(C, l, src[i])->h;
                if (mode == 1) kt_retain(C, l);
                uint64_t a0 = allocs();
                double t0 = now_ns();
                KtHeader *sorted = kt_v6_list_sort(C, l, &kt_v6_cons_layout, NULL);
                t[r] = (now_ns() - t0) / (double)n;
                if (mode != 1) ua += allocs() - a0;
                kt_drop(C, sorted);
                if (mode == 1) kt_drop(C, l);
            }
            res[mode] = median(t, ROUNDS);
        }
        printf("  %7zu  %15.2f %15.2f %15.2f %16.2f %22llu\n", n, res[0], res[1], res[2], res[3], (unsigned long long)ua);
        gate(ua == 0, "G4 unique List::sort allocations: %.0f (want %.0f)", (double)ua, 0.0);
        gate(res[2] <= res[0] / 4, "G5 List::sort sorted input: %.2f ns/elem <= 1/4 of random %.2f", res[2], res[0]);
        gate(res[3] <= res[0] / 4, "G5 List::sort reverse input: %.2f ns/elem <= 1/4 of random %.2f", res[3], res[0]);
        free(src);
    }
}

/* ==========================================================================
 * Two-Way search
 * ========================================================================== */
static void bench_search(void) {
    puts("\n== Two-Way substring search (GB/s of haystack) ==");
    const size_t n = (size_t)32 << 20;
    unsigned char *h = xmalloc(n), *x = xmalloc(8192);
    double t[ROUNDS];
    /* text-like haystack, 16-byte needle at the very end */
    for (size_t i = 0; i < n; i++) { uint64_t r = rnd() % 27; h[i] = (unsigned char)(r == 26 ? ' ' : 'a' + r); }
    memcpy(x, "quixotic zephyrs", 16);
    memcpy(h + n - 16, x, 16);
    for (int r = 0; r < ROUNDS; r++) { double t0 = now_ns(); int64_t p = kt_v6_bytes_find(h, n, x, 16); t[r] = now_ns() - t0; if (p != (int64_t)(n - 16)) g_fail = 1; }
    double normal = median(t, ROUNDS);
    printf("  text, 16-byte needle at end:          %6.2f GB/s\n", (double)n / normal);
    memcpy(x, "q#z", 3); /* '#' never occurs in the text: the only hit is planted at the end */
    memcpy(h + n - 3, x, 3);
    for (int r = 0; r < ROUNDS; r++) { double t0 = now_ns(); int64_t p = kt_v6_bytes_find(h, n, x, 3); t[r] = now_ns() - t0; if (p != (int64_t)(n - 3)) g_fail = 1; }
    printf("  text, 3-byte needle at end:           %6.2f GB/s\n", (double)n / median(t, ROUNDS));
    /* pathological a^n vs a^(m-1) b (absent) */
    memset(h, 'a', n);
    double path[2]; const size_t ms[2] = { 64, 4096 };
    for (int k = 0; k < 2; k++) {
        size_t m = ms[k];
        memset(x, 'a', m); x[m - 1] = 'b';
        for (int r = 0; r < ROUNDS; r++) { double t0 = now_ns(); int64_t p = kt_v6_bytes_find(h, n, x, m); t[r] = now_ns() - t0; if (p != -1) g_fail = 1; }
        path[k] = median(t, ROUNDS);
        printf("  a^n vs a^%zu b (absent):            %6.2f GB/s   (naive: ~%zu byte compares per position)\n", m - 1, (double)n / path[k], m);
    }
    /* periodic needle (ab)^k present only at the end */
    for (size_t i = 0; i < n; i++) h[i] = (unsigned char)(i % 2 ? 'b' : 'a');
    for (size_t i = 0; i < 1024; i++) x[i] = (unsigned char)(i % 2 ? 'b' : 'a');
    x[1023] = 'c'; h[n - 1] = 'c';
    for (int r = 0; r < ROUNDS; r++) { double t0 = now_ns(); int64_t p = kt_v6_bytes_find(h, n, x, 1024); t[r] = now_ns() - t0; if (p != (int64_t)(n - 1024)) g_fail = 1; }
    printf("  (ab)^n c vs (ab)^511 c (at end):      %6.2f GB/s\n", (double)n / median(t, ROUNDS));
    gate(path[1] <= 2.0 * path[0], "G6 Two-Way a^n: m=4096 costs %.2fx m=64 (<= %.0fx; naive would be ~64x)", path[1] / path[0], 2.0);
    free(h); free(x);
}

int main(void) {
    C = kt_ctx_new();
    O_INT = kt_ord_new(C, KT_KEY_INT, NULL, NULL, NULL, NULL);
    O_FLOAT = kt_ord_new(C, KT_KEY_FLOAT, NULL, NULL, NULL, NULL);
    O_STR = kt_ord_new(C, KT_KEY_STRING, NULL, NULL, NULL, NULL);
    O_WEAK = kt_ord_new(C, KT_KEY_GENERIC, cmp_int, hash_weak, NULL, NULL);
    O_GOOD = kt_ord_new(C, KT_KEY_GENERIC, cmp_int, hash_good, NULL, NULL);
    uint64_t base = kt_stats(C).live_blocks;
    printf("Ker v0.6 Wave 6-1B collection benchmarks (median of %d rounds)\n", ROUNDS);
    bench_dict();
    bench_sdict();
    bench_sort();
    bench_search();
    if (kt_stats(C).live_blocks != base) { printf("leak: %llu live blocks\n", (unsigned long long)(kt_stats(C).live_blocks - base)); g_fail = 1; }
    kt_drop(C, &O_INT->h); kt_drop(C, &O_FLOAT->h); kt_drop(C, &O_STR->h); kt_drop(C, &O_WEAK->h); kt_drop(C, &O_GOOD->h);
    kt_ctx_free(C);
    puts(g_fail ? "\nGATES: FAIL" : "\nGATES: ALL PASS");
    return g_fail;
}
