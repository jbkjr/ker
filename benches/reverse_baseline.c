// Honest handwritten C11 reference baseline for Ker FBIP benchmark comparisons.
// Builds with: clang -std=c11 -O3 reverse_baseline.c -o reverse_baseline_c
// Measures BOTH:
//   1. In-place pointer reversal of a singly-linked list (the theoretical floor that Perceus FBIP targets)
//   2. Allocating immutable reversal (malloc new cons cells, free old list)

#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef struct Cons {
    int64_t head;
    struct Cons *tail;
} Cons;

static Cons *build_list(int64_t n) {
    Cons *acc = NULL;
    for (int64_t i = n; i >= 1; --i) {
        Cons *node = (Cons *)malloc(sizeof(Cons));
        if (!node) abort();
        node->head = i;
        node->tail = acc;
        acc = node;
    }
    return acc;
}

static void free_list(Cons *xs) {
    while (xs) {
        Cons *next = xs->tail;
        free(xs);
        xs = next;
    }
}

static int64_t checksum(const Cons *xs) {
    uint64_t sum = 0;
    uint64_t idx = 1;
    while (xs) {
        sum += (uint64_t)xs->head * (idx & 7ULL);
        xs = xs->tail;
        idx++;
    }
    return (int64_t)sum;
}

static Cons *reverse_inplace(Cons *xs) {
    Cons *acc = NULL;
    while (xs) {
        Cons *next = xs->tail;
        xs->tail = acc;
        acc = xs;
        xs = next;
    }
    return acc;
}

static Cons *reverse_alloc(const Cons *xs) {
    Cons *acc = NULL;
    while (xs) {
        Cons *node = (Cons *)malloc(sizeof(Cons));
        if (!node) abort();
        node->head = xs->head;
        node->tail = acc;
        acc = node;
        xs = xs->tail;
    }
    return acc;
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
    int64_t n = (argc > 1) ? atoll(argv[1]) : 100000;
    int reps = (argc > 2) ? atoi(argv[2]) : 50;
    int warmups = 5;

    uint64_t *inplace_ns = (uint64_t *)malloc((size_t)reps * sizeof(uint64_t));
    uint64_t *alloc_ns = (uint64_t *)malloc((size_t)reps * sizeof(uint64_t));
    int64_t check_inplace = 0;
    int64_t check_alloc = 0;
    int64_t final_inplace = 0, final_alloc = 0;

    // In-place kernel
    Cons *xs = build_list(n);
    for (int i = 0; i < warmups; ++i) {
        xs = reverse_inplace(xs);
        xs = reverse_inplace(xs);
    }
    for (int i = 0; i < reps; ++i) {
        uint64_t t0 = now_ns();
        xs = reverse_inplace(xs);
        uint64_t t1 = now_ns();
        inplace_ns[i] = t1 - t0;
        check_inplace ^= checksum(xs);
    }
    final_inplace = checksum(xs);
    free_list(xs);

    // Allocating immutable kernel
    for (int i = 0; i < warmups; ++i) {
        Cons *src = build_list(n);
        Cons *rev = reverse_alloc(src);
        free_list(src);
        free_list(rev);
    }
    for (int i = 0; i < reps; ++i) {
        Cons *src = build_list(n);
        uint64_t t0 = now_ns();
        Cons *rev = reverse_alloc(src);
        uint64_t t1 = now_ns();
        alloc_ns[i] = t1 - t0;
        final_alloc = checksum(rev);
        check_alloc ^= final_alloc;
        free_list(src);
        free_list(rev);
    }

    qsort(inplace_ns, (size_t)reps, sizeof(uint64_t), cmp_u64);
    qsort(alloc_ns, (size_t)reps, sizeof(uint64_t), cmp_u64);

    printf("{\"n\":%lld,\"reps\":%d,\"c_inplace_median_us\":%.3f,\"c_alloc_median_us\":%.3f,\"check_inplace\":%lld,\"check_alloc\":%lld,\"final_inplace\":%lld,\"final_alloc\":%lld}\n",
           (long long)n, reps,
           (double)inplace_ns[reps / 2] / 1000.0,
           (double)alloc_ns[reps / 2] / 1000.0,
           (long long)check_inplace, (long long)check_alloc, (long long)final_inplace, (long long)final_alloc);

    free(inplace_ns);
    free(alloc_ns);
    return 0;
}
