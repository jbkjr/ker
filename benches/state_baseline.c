// Honest C11 baseline for direct stateful accumulation (comparable to Ker tail-resumptive State/Reader).
// Build with: clang -std=c11 -O3 state_baseline.c -o state_baseline_c

#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef struct StateEnv {
    int64_t acc;
} StateEnv;

__attribute__((noinline))
static int64_t step_direct(StateEnv *env, int64_t i) {
    int64_t term = (i * 3 + 1) ^ (env->acc & 1023);
    env->acc += term;
    return env->acc;
}

static int64_t run_loop(int64_t n) {
    StateEnv env = {0};
    for (int64_t i = 1; i <= n; ++i) {
        step_direct(&env, i);
    }
    return env.acc;
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a;
    uint64_t y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    int64_t n = (argc > 1) ? atoll(argv[1]) : 1000000;
    int reps = (argc > 2) ? atoi(argv[2]) : 30;
    int warmups = 5;

    for (int i = 0; i < warmups; ++i) {
        volatile int64_t sink = run_loop(n);
        (void)sink;
    }

    uint64_t *times = (uint64_t *)malloc((size_t)reps * sizeof(uint64_t));
    int64_t result = 0;
    for (int i = 0; i < reps; ++i) {
        uint64_t t0 = now_ns();
        result = run_loop(n);
        uint64_t t1 = now_ns();
        times[i] = t1 - t0;
    }
    qsort(times, (size_t)reps, sizeof(uint64_t), cmp_u64);

    printf("{\"n\":%lld,\"reps\":%d,\"c_state_median_us\":%.3f,\"result\":%lld}\n",
           (long long)n, reps, (double)times[reps / 2] / 1000.0, (long long)result);
    free(times);
    return 0;
}
