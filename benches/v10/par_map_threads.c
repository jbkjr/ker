// Ker v1.0 Benchmark Suite 7 helper: libkerrt `kt_par_map` 1/2/4/8-thread scaling.
// Links directly against Ker's runtime (`rt_async.c`, `runtime_v2.c`, ...) and executes
// the EXACT same SplitMix compute kernel & checksum as `ker_par_map.ker` at explicit
// worker counts 1, 2, 4, and 8.

#if defined(__APPLE__)
# ifndef _DARWIN_C_SOURCE
#  define _DARWIN_C_SOURCE 1
# endif
#elif defined(__linux__)
# ifndef _GNU_SOURCE
#  define _GNU_SOURCE 1
# endif
#endif

#include "runtime_v2.h"
#include "rt_async.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

typedef struct {
    int64_t iters;
} WorkAux;

static KtValue work_fn(KtCtx *c, KtValue elem, KtHeader *env, void *aux) {
    (void)c;
    (void)env;
    int64_t iters = ((const WorkAux *)aux)->iters;
    uint64_t x = (uint64_t)elem.u.i + UINT64_C(0x9e3779b97f4a7c15);
    for (int64_t i = 0; i < iters; i++) {
        uint64_t z1 = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        uint64_t z2 = (z1 ^ (z1 >> 27)) * UINT64_C(0x94d049bb133111eb);
        x = (z2 ^ (z2 >> 31)) + (uint64_t)i;
    }
    return kt_int((int64_t)x);
}

int main(int argc, char **argv) {
    size_t n = (argc > 1) ? (size_t)strtoull(argv[1], NULL, 10) : 64;
    int64_t iters = (argc > 2) ? (int64_t)strtoll(argv[2], NULL, 10) : 50;

    KtCtx *ctx = kt_ctx_new();
    if (!ctx) return 2;

    int64_t *raw = (int64_t *)malloc(n * sizeof(int64_t));
    if (!raw && n > 0) abort();
    for (size_t i = 0; i < n; i++) raw[i] = (int64_t)(i + 1);
    KtStorage *in = kt_array_new_i64(ctx, raw, n);
    free(raw);

    WorkAux aux = { iters };
    const unsigned counts[4] = { 1U, 2U, 4U, 8U };
    for (int ci = 0; ci < 4; ci++) {
        unsigned threads = counts[ci];
        KtPool *pool = kt_pool_new(threads);
        if (!pool) { fprintf(stderr, "kt_pool_new(%u) failed\n", threads); return 2; }
        // Warmup
        KtStorage *warm = kt_par_map(ctx, pool, in, work_fn, NULL, &aux, KT_DTYPE_I64, 0);
        kt_drop(ctx, &warm->h);

        double t0 = now_ms();
        KtStorage *out = kt_par_map(ctx, pool, in, work_fn, NULL, &aux, KT_DTYPE_I64, 0);
        double t1 = now_ms();

        const int64_t *data = (const int64_t *)out->data;
        uint64_t chk = 0;
        for (size_t i = 0; i < n; i++) {
            chk ^= (uint64_t)data[i] * (uint64_t)(i + 1);
        }
        printf("BENCH case=kerrt_par_map_%ut threads=%u n=%zu iters=%lld elapsed_ms=%.3f checksum=%lld\n",
               threads, threads, n, (long long)iters, t1 - t0, (long long)(int64_t)chk);

        kt_drop(ctx, &out->h);
        kt_pool_free(pool);
    }

    kt_drop(ctx, &in->h);
    uint64_t live = kt_stats(ctx).live_bytes;
    kt_ctx_free(ctx);
    if (live != 0) {
        fprintf(stderr, "kerrt_par_map leaked %llu bytes\n", (unsigned long long)live);
        return 3;
    }
    return 0;
}
