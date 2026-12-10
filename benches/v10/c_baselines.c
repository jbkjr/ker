// C11 (-O2) reference baselines for Ker v1.0 adversarial benchmark harness.
// Covers Suite 1 (Array::sort: qsort + stable merge sort), Suite 2 (List::sort:
// in-place & copying natural merge sort), and Suite 6a (direct Tail state loop).

#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline uint64_t sm_mix(uint64_t x) {
    uint64_t z1 = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    uint64_t z2 = (z1 ^ (z1 >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z2 ^ (z2 >> 31);
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static void gen_array(int64_t *out, size_t n, int dist) {
    uint64_t st = UINT64_C(123456789);
    for (size_t i = 0; i < n; i++) {
        st += UINT64_C(0x9e3779b97f4a7c15);
        int64_t r = (int64_t)(sm_mix(st) >> 1);
        if (dist == 0) out[i] = r;
        else if (dist == 1) out[i] = (int64_t)i;
        else if (dist == 2) out[i] = (int64_t)(n - i);
        else out[i] = r % 16;
    }
}

static int64_t array_checksum(const int64_t *a, size_t n, int *ok_out) {
    uint64_t acc = 0;
    int ok = 1;
    for (size_t i = 0; i < n; i++) {
        if (i > 0 && a[i - 1] > a[i]) ok = 0;
        acc += (uint64_t)a[i] * (uint64_t)((i & 7U) + 1U);
    }
    *ok_out = ok;
    return (int64_t)acc;
}

static int cmp_i64(const void *pa, const void *pb) {
    int64_t a = *(const int64_t *)pa;
    int64_t b = *(const int64_t *)pb;
    return (a > b) - (a < b);
}

static void stable_mergesort_rec(int64_t *a, int64_t *tmp, size_t lo, size_t hi) {
    if (hi - lo <= 16) {
        for (size_t i = lo + 1; i < hi; i++) {
            int64_t v = a[i];
            size_t j = i;
            while (j > lo && a[j - 1] > v) {
                a[j] = a[j - 1];
                j--;
            }
            a[j] = v;
        }
        return;
    }
    size_t mid = lo + (hi - lo) / 2;
    stable_mergesort_rec(a, tmp, lo, mid);
    stable_mergesort_rec(a, tmp, mid, hi);
    if (a[mid - 1] <= a[mid]) return;
    size_t i = lo, j = mid, k = lo;
    while (i < mid && j < hi) {
        if (a[i] <= a[j]) tmp[k++] = a[i++];
        else tmp[k++] = a[j++];
    }
    while (i < mid) tmp[k++] = a[i++];
    while (j < hi) tmp[k++] = a[j++];
    memcpy(a + lo, tmp + lo, (hi - lo) * sizeof(int64_t));
}

typedef struct Node {
    int64_t head;
    struct Node *tail;
} Node;

static Node *gen_list(size_t n, int dist) {
    int64_t *arr = (int64_t *)malloc(n * sizeof(int64_t));
    if (!arr && n > 0) abort();
    gen_array(arr, n, dist);
    Node *xs = NULL;
    for (size_t i = n; i-- > 0;) {
        Node *nd = (Node *)malloc(sizeof(Node));
        if (!nd) abort();
        nd->head = arr[i];
        nd->tail = xs;
        xs = nd;
    }
    free(arr);
    return xs;
}

static Node *clone_list(const Node *xs) {
    Node dummy = {0, NULL};
    Node *tail = &dummy;
    while (xs) {
        Node *nd = (Node *)malloc(sizeof(Node));
        if (!nd) abort();
        nd->head = xs->head;
        nd->tail = NULL;
        tail->tail = nd;
        tail = nd;
        xs = xs->tail;
    }
    return dummy.tail;
}

static void free_list(Node *xs) {
    while (xs) {
        Node *nxt = xs->tail;
        free(xs);
        xs = nxt;
    }
}

static Node *merge_lists(Node *a, Node *b) {
    Node dummy = {0, NULL};
    Node *tail = &dummy;
    while (a && b) {
        if (a->head <= b->head) { tail->tail = a; a = a->tail; }
        else { tail->tail = b; b = b->tail; }
        tail = tail->tail;
    }
    tail->tail = a ? a : b;
    return dummy.tail;
}

// Bottom-up natural merge sort (in-place pointer relinking, O(n) on sorted/reverse)
static Node *list_natural_mergesort(Node *xs) {
    if (!xs || !xs->tail) return xs;
    Node *runs[64];
    int nruns = 0;
    while (xs) {
        Node *run = xs;
        Node *end = xs;
        xs = xs->tail;
        if (xs && xs->head < run->head) {
            // Descending run -> reverse in place
            run->tail = NULL;
            while (xs && xs->head < run->head) {
                Node *nxt = xs->tail;
                xs->tail = run;
                run = xs;
                xs = nxt;
            }
        } else {
            while (xs && xs->head >= end->head) {
                end = xs;
                xs = xs->tail;
            }
            end->tail = NULL;
        }
        // Binary carry merge on stack
        int slot = 0;
        while (slot < nruns && runs[slot] != NULL) {
            run = merge_lists(runs[slot], run);
            runs[slot] = NULL;
            slot++;
        }
        if (slot == nruns) nruns++;
        runs[slot] = run;
    }
    Node *res = NULL;
    for (int i = 0; i < nruns; i++) {
        if (runs[i]) res = res ? merge_lists(runs[i], res) : runs[i];
    }
    return res;
}

static int64_t list_checksum(const Node *xs, int *ok_out) {
    uint64_t acc = 0;
    int ok = 1;
    int64_t prev = INT64_MIN;
    size_t i = 0;
    while (xs) {
        if (i > 0 && prev > xs->head) ok = 0;
        prev = xs->head;
        acc += (uint64_t)xs->head * (uint64_t)((i & 7U) + 1U);
        i++;
        xs = xs->tail;
    }
    *ok_out = ok;
    return (int64_t)acc;
}

__attribute__((noinline))
static int64_t state_step(int64_t *acc, int64_t i) {
    int64_t term = (i * 3 + 1) ^ (*acc & 1023);
    *acc += term;
    return *acc;
}

static int64_t run_tail_state(int64_t n) {
    int64_t acc = 0;
    for (int64_t i = 1; i <= n; i++) {
        state_step(&acc, i);
    }
    return acc;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <array_sort|list_sort|tail_state> <n>\n", argv[0]);
        return 2;
    }
    const char *mode = argv[1];
    size_t n = (size_t)strtoull(argv[2], NULL, 10);

    if (strcmp(mode, "array_sort") == 0) {
        const char *names[4] = {"random", "sorted", "reverse", "duplicates"};
        int64_t *src = (int64_t *)malloc(n * sizeof(int64_t));
        int64_t *work = (int64_t *)malloc(n * sizeof(int64_t));
        int64_t *tmp = (int64_t *)malloc(n * sizeof(int64_t));
        if ((!src || !work || !tmp) && n > 0) abort();
        for (int dist = 0; dist < 4; dist++) {
            gen_array(src, n, dist);
            memcpy(work, src, n * sizeof(int64_t));
            double t0 = now_ms();
            qsort(work, n, sizeof(int64_t), cmp_i64);
            double t1 = now_ms();
            int ok1 = 0;
            int64_t c1 = array_checksum(work, n, &ok1);
            printf("BENCH case=c_qsort_%s n=%zu elapsed_ms=%.3f ok=%s checksum=%lld\n",
                   names[dist], n, t1 - t0, ok1 ? "true" : "false", (long long)c1);

            memcpy(work, src, n * sizeof(int64_t));
            double t2 = now_ms();
            stable_mergesort_rec(work, tmp, 0, n);
            double t3 = now_ms();
            int ok2 = 0;
            int64_t c2 = array_checksum(work, n, &ok2);
            printf("BENCH case=c_mergesort_%s n=%zu elapsed_ms=%.3f ok=%s checksum=%lld\n",
                   names[dist], n, t3 - t2, ok2 ? "true" : "false", (long long)c2);
        }
        free(src); free(work); free(tmp);
    } else if (strcmp(mode, "list_sort") == 0) {
        const char *names[3] = {"random", "sorted", "reverse"};
        for (int dist = 0; dist < 3; dist++) {
            Node *xs = gen_list(n, dist);
            double t0 = now_ms();
            xs = list_natural_mergesort(xs);
            double t1 = now_ms();
            int ok = 0;
            int64_t chk = list_checksum(xs, &ok);
            printf("BENCH case=c_list_inplace_%s n=%zu elapsed_ms=%.3f ok=%s checksum=%lld\n",
                   names[dist], n, t1 - t0, ok ? "true" : "false", (long long)chk);
            free_list(xs);
        }
        // Copying (aliased) random list sort
        Node *orig = gen_list(n, 0);
        double t0 = now_ms();
        Node *copy = clone_list(orig);
        Node *sorted = list_natural_mergesort(copy);
        double t1 = now_ms();
        int ok = 0;
        int64_t chk = list_checksum(sorted, &ok);
        printf("BENCH case=c_list_copy_random n=%zu elapsed_ms=%.3f ok=%s orig0=%lld checksum=%lld\n",
               n, t1 - t0, ok ? "true" : "false", (long long)(orig ? orig->head : 0), (long long)chk);
        free_list(orig);
        free_list(sorted);
    } else if (strcmp(mode, "tail_state") == 0) {
        double t0 = now_ms();
        int64_t res = run_tail_state((int64_t)n);
        double t1 = now_ms();
        printf("BENCH case=c_tail_state n=%zu elapsed_ms=%.3f checksum=%lld\n",
               n, t1 - t0, (long long)res);
    } else {
        fprintf(stderr, "unknown mode: %s\n", mode);
        return 2;
    }
    return 0;
}
