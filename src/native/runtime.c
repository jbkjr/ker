#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <limits.h>
#include <pthread.h>
#include <sys/resource.h>

/* Values are two machine words, so they are passed and returned in
 * registers. Results of fallible operations use the kinds above K_HEAP:
 * K_TRAP (kt_error holds the message) and K_ABORT (kt_abort describes the
 * in-flight non-local exit). Neither owns anything. */
typedef struct H H;
typedef struct Ev Ev;
typedef struct V V;
typedef struct KtLit { size_t n; const char *s; } KtLit;
typedef V (*Fn)(Ev *, V *);
typedef V (*ClauseFn)(Ev *, V *, V *);
enum { K_UNIT, K_INT, K_FLOAT, K_BOOL, K_LITERAL, K_NULLARY, K_HEAP, K_TRAP, K_ABORT };
enum { H_ADT, H_TUPLE, H_RECORD, H_ARRAY, H_MAP, H_STRING, H_CLOSURE };
struct V {
    uint64_t kind;
    union {
        int64_t i;
        double f;
        H *h;
        const KtLit *lit;
        struct { uint32_t ty, tag; } ctor;
    } u;
};
_Static_assert(sizeof(V) == 16, "V must stay two words (register passing/return)");
/* 32-byte header: the byte size is derived from kind and capacity, and
 * the destruction link, record labels and closure code share one word. */
struct H {
    size_t rc;
    uint32_t n, cap;
    uint32_t ty;
    uint16_t tag;
    uint8_t kind, pad;
    union { H *next; const char *const *labels; Fn fn; } x;
    V data[];
};
_Static_assert(sizeof(void *) != 8 || sizeof(H) == 32, "heap header must stay 32 bytes");
typedef struct { ClauseFn fn; const V *caps; uint32_t n, tail; } Clause;
struct Ev { Ev *outer; const Clause *clauses; V state; uint32_t effect, n; };

static const char *kt_error;
#define KT_EXC(v) __builtin_expect((v).kind > K_HEAP, 0)
static __attribute__((cold, noinline)) V kt_trap(const char *msg) {
    if (!kt_error) kt_error = msg;
    return (V){.kind = K_TRAP};
}
static inline V kt_unit(void) { return (V){0}; }
static inline V kt_int(int64_t i) { return (V){.kind = K_INT, .u.i = i}; }
static inline V kt_float(double f) { return (V){.kind = K_FLOAT, .u.f = f}; }
static inline V kt_bool(int b) { return (V){.kind = K_BOOL, .u.i = !!b}; }
static inline V kt_lit(const KtLit *l) { return (V){.kind = K_LITERAL, .u.lit = l}; }
static inline V kt_nullary(uint32_t ty, uint32_t tag) { return (V){.kind = K_NULLARY, .u.ctor = {ty, tag}}; }
static inline V kt_heap(H *h) { return (V){.kind = K_HEAP, .u.h = h}; }
static inline V kt_take(V *v) { V r = *v; *v = kt_unit(); return r; }
static __attribute__((cold, noinline)) void kt_oom(void) {
    fputs("internal: allocation limit or out of memory\n", stderr);
    exit(1);
}
static void *kt_malloc(size_t n) { void *p = malloc(n ? n : 1); if (!p) kt_oom(); return p; }
static void *kt_realloc(void *p, size_t n) { void *q = realloc(p, n ? n : 1); if (!q) kt_oom(); return q; }
static size_t kt_plus(size_t a, size_t b) { if (b > SIZE_MAX - a) kt_oom(); return a + b; }
static size_t kt_times(size_t a, size_t b) { if (a && b > SIZE_MAX / a) kt_oom(); return a * b; }
static int64_t kt_signed(uint64_t u) { int64_t i; memcpy(&i, &u, sizeof i); return i; }
#if KT_STATS
static size_t kt_allocs, kt_adt_allocs, kt_reuses, kt_adt_reuses, kt_frees, kt_live;
#define KT_COUNT(x) do { x; } while (0)
#else
#define KT_COUNT(x) ((void)0)
#endif
static size_t kt_cell_bytes(unsigned kind, size_t cap) {
    return kt_plus(sizeof(H), kind == H_STRING ? cap : kt_times(cap, sizeof(V)));
}
static H *kt_alloc(unsigned kind, size_t cap) {
    if (cap > UINT32_MAX) kt_oom();
    size_t bytes = kt_cell_bytes(kind, cap);
    H *h = kt_malloc(bytes);
    h->rc = 1; h->n = 0; h->cap = (uint32_t)cap; h->ty = 0; h->tag = 0;
    h->kind = (uint8_t)kind; h->pad = 0; h->x.next = NULL;
    KT_COUNT(kt_allocs++; kt_live += bytes; if (kind == H_ADT) kt_adt_allocs++);
    return h;
}
/* Release a cell's memory only: its fields were moved out or dropped. */
static void kt_free_token(H *h) {
    if (!h) return;
    KT_COUNT(kt_frees++; kt_live -= kt_cell_bytes(h->kind, h->cap));
    free(h);
}
static inline V kt_dup(V v) { if (v.kind == K_HEAP) ++v.u.h->rc; return v; }
static inline void kt_retain(V v) { if (v.kind == K_HEAP) ++v.u.h->rc; }
/* Intrusive work list: only zero-ref cells are queued, so destroying an
 * arbitrarily deep value needs neither recursion nor allocation. */
static __attribute__((noinline)) void kt_drop_slow(H *h) {
    H *work = h; h->x.next = NULL;
    while (work) {
        H *c = work; work = c->x.next;
        if (c->kind != H_STRING)
            for (size_t i = 0; i < c->n; i++) {
                V v = c->data[i];
                if (v.kind == K_HEAP && --v.u.h->rc == 0) { v.u.h->x.next = work; work = v.u.h; }
            }
        kt_free_token(c);
    }
}
static inline void kt_drop(V v) { if (v.kind == K_HEAP && --v.u.h->rc == 0) kt_drop_slow(v.u.h); }
/* Drop a unique same-size constructor but keep its cell as a reuse token. */
static H *kt_drop_reuse(V v, size_t n) {
    if (v.kind == K_HEAP && v.u.h->kind == H_ADT && v.u.h->rc == 1 && v.u.h->cap == n) {
        H *h = v.u.h;
        for (size_t i = 0; i < h->n; i++) kt_drop(h->data[i]);
        h->n = 0;
        return h;
    }
    kt_drop(v);
    return NULL;
}
static V kt_construct(unsigned kind, uint32_t ty, uint32_t tag, size_t n, V *a, const char *const *labels, Fn fn) {
    if (kind == H_ADT && !n) return kt_nullary(ty, tag);
    H *h = kt_alloc(kind, n);
    h->ty = ty; h->tag = (uint16_t)tag; h->n = (uint32_t)n;
    if (kind == H_RECORD) h->x.labels = labels;
    else if (kind == H_CLOSURE) h->x.fn = fn;
    for (size_t i = 0; i < n; i++) h->data[i] = a[i];
    return kt_heap(h);
}
static inline uint32_t kt_tag(V v) { return v.kind == K_NULLARY ? v.u.ctor.tag : v.u.h->tag; }
static inline size_t kt_len(V v) { return v.kind == K_LITERAL ? v.u.lit->n : v.u.h->n; }
static inline const char *kt_chars(V v) { return v.kind == K_LITERAL ? v.u.lit->s : (const char *)v.u.h->data; }
static V kt_string(const char *s, size_t n) {
    H *h = kt_alloc(H_STRING, n); h->n = (uint32_t)n; if (n) memcpy(h->data, s, n); return kt_heap(h);
}
static inline int kt_str_eq(V v, const KtLit *l) {
    return kt_len(v) == l->n && (l->n == 0 || !memcmp(kt_chars(v), l->s, l->n));
}
static inline V kt_field(V v, size_t i) { return kt_dup(v.u.h->data[i]); }
static size_t kt_label(H *h, const char *label) {
    for (size_t i = 0; i < h->n; i++) if (!strcmp(h->x.labels[i], label)) return i;
    return SIZE_MAX;
}
static V kt_field_label(V v, const char *label) {
    size_t i = kt_label(v.u.h, label);
    if (i == SIZE_MAX) return kt_trap("internal: missing record field");
    return kt_dup(v.u.h->data[i]);
}
/* Borrows base; consumes the n replacement values. */
static V kt_record_update(V base, size_t n, const char *const *labels, V *a) {
    H *src = base.u.h, *h = kt_alloc(H_RECORD, src->n);
    h->n = src->n; h->x.labels = src->x.labels;
    for (size_t i = 0; i < h->n; i++) h->data[i] = kt_dup(src->data[i]);
    for (size_t i = 0; i < n; i++) {
        size_t j = kt_label(h, labels[i]);
        if (j == SIZE_MAX) {
            for (size_t k = i; k < n; k++) kt_drop(a[k]);
            kt_drop(kt_heap(h));
            return kt_trap("internal: missing record field");
        }
        kt_drop(h->data[j]); h->data[j] = a[i];
    }
    return kt_heap(h);
}
/* Consumes the closure and the n arguments. Captures and arguments are
 * passed in one array: on the stack when small, on the heap otherwise.
 * Not inlined, so the buffer is never part of a generated function's frame. */
static __attribute__((noinline)) V kt_indirect(Ev *ev, V callee, V *a, size_t n) {
    H *h = callee.u.h; size_t m = h->n, total = kt_plus(m, n);
    V small[8], *args = small;
    if (__builtin_expect(total > 8, 0)) args = kt_malloc(kt_times(total, sizeof(V)));
    for (size_t i = 0; i < m; i++) args[i] = kt_dup(h->data[i]);
    for (size_t i = 0; i < n; i++) args[m + i] = a[i];
    Fn fn = h->x.fn;
    kt_drop(callee);
    V r = fn(ev, args);
    if (args != small) free(args);
    return r;
}
static const char *kt_ctor_name(unsigned ty, unsigned tag);
static int kt_order(size_t a, size_t b) { return (a > b) - (a < b); }
static uint64_t kt_bits(double f) { uint64_t u; memcpy(&u, &f, sizeof u); return u; }
typedef struct { H *a, *b; size_t next; } CmpFrame;
/* Non-recursive lexicographic traversal. Stack storage handles ordinary
 * small values; very deep trees use a checked, growable work list. */
static int kt_cmp(V a, V b, int total) {
    CmpFrame small[32], *stack = small;
    size_t depth = 0, cap = 32;
    int result = 0;
    for (;;) {
        if (a.kind == K_INT || a.kind == K_BOOL) result = (a.u.i > b.u.i) - (a.u.i < b.u.i);
        else if (a.kind == K_FLOAT) {
            if (total) {
                uint64_t x = kt_bits(a.u.f), y = kt_bits(b.u.f), mask = UINT64_C(1) << 63;
                x = (x & mask) ? ~x : x ^ mask; y = (y & mask) ? ~y : y ^ mask;
                result = (x > y) - (x < y);
            } else if (isnan(a.u.f) || isnan(b.u.f)) result = 2;
            else result = (a.u.f > b.u.f) - (a.u.f < b.u.f);
        } else if (a.kind == K_UNIT) result = 0;
        else if (a.kind == K_LITERAL || (a.kind == K_HEAP && a.u.h->kind == H_STRING)) {
            size_t m = kt_len(a), n = kt_len(b), k = m < n ? m : n;
            int c = k ? memcmp(kt_chars(a), kt_chars(b), k) : 0;
            result = c ? (c > 0 ? 1 : -1) : kt_order(m, n);
        } else {
            if (a.kind == K_NULLARY || (a.kind == K_HEAP && a.u.h->kind == H_ADT)) {
                result = kt_order(kt_tag(a), kt_tag(b));
                if (result) break;
                if (a.kind == K_NULLARY) goto next;
            }
            H *x = a.u.h, *y = b.u.h;
            size_t common = x->n < y->n ? x->n : y->n;
            if (common) {
                /* Equal-length one-field cells need no parent frame. */
                if (common != 1 || x->n != y->n) {
                    if (depth == cap) {
                        size_t nc = kt_times(cap, 2);
                        if (stack == small) { stack = kt_malloc(kt_times(nc, sizeof *stack)); memcpy(stack, small, depth * sizeof *stack); }
                        else stack = kt_realloc(stack, kt_times(nc, sizeof *stack));
                        cap = nc;
                    }
                    stack[depth++] = (CmpFrame){x, y, 1};
                }
                a = x->data[0]; b = y->data[0];
                continue;
            }
            result = kt_order(x->n, y->n);
        }
        if (result) break;
next:
        while (depth) {
            CmpFrame *f = stack + depth - 1;
            size_t i = f->next;
            if (i < f->a->n && i < f->b->n) {
                a = f->a->data[i]; b = f->b->data[i]; f->next++;
                /* The last equal-position child decides the result directly. */
                if (f->next == f->a->n && f->next == f->b->n) depth--;
                goto compare_next;
            }
            result = kt_order(f->a->n, f->b->n); depth--;
            if (result) goto done;
        }
        break;
compare_next: ;
    }
done:
    if (stack != small) free(stack);
    return result;
}
static V kt_compare(V a, V b, int op) {
    int c = kt_cmp(a, b, 0);
    return kt_bool(op == 0 ? c == 0 : op == 1 ? c != 0 : c == 2 ? 0 : op == 2 ? c < 0 : op == 3 ? c <= 0 : op == 4 ? c > 0 : c >= 0);
}
typedef struct { char *p; size_t n, cap; } Buf;
static void kt_append(Buf *b, const char *s, size_t n) {
    size_t want = kt_plus(b->n, n);
    if (want > b->cap) {
        size_t cap = b->cap ? b->cap : 32;
        while (cap < want) cap = cap > SIZE_MAX / 2 ? want : cap * 2;
        b->p = kt_realloc(b->p, cap); b->cap = cap;
    }
    if (n) memcpy(b->p + b->n, s, n);
    b->n = want;
}
static void kt_put(Buf *b, const char *s) { kt_append(b, s, strlen(s)); }
/* Parse "d.ddde±x" (from %.*e) into its significant digits and exponent. */
static size_t kt_sci_digits(const char *s, char *digits, int *exp) {
    size_t n = 0;
    const char *e = strchr(s, 'e');
    for (const char *c = s; c < e; c++) if (*c != '.') digits[n++] = *c;
    *exp = atoi(e + 1);
    return n;
}
static double kt_sci_value(const char *digits, size_t n, int exp) {
    char tmp[64];
    size_t k = 0;
    tmp[k++] = digits[0];
    if (n > 1) { tmp[k++] = '.'; memcpy(tmp + k, digits + 1, n - 1); k += n - 1; }
    snprintf(tmp + k, sizeof tmp - k, "e%d", exp);
    return strtod(tmp, NULL);
}
/* Step a digit string by one unit in its last place, keeping its length
 * (an all-nines carry or a leading-zero borrow moves the exponent). */
static void kt_sci_step(char *digits, size_t n, int *exp, int up) {
    size_t i = n;
    while (i > 0) {
        i--;
        if (up) {
            if (digits[i] == '9') { digits[i] = '0'; continue; }
            digits[i]++;
            return;
        }
        if (digits[i] == '0') { digits[i] = '9'; continue; }
        digits[i]--;
        /* A leading zero borrows from the exponent: 100 -> 999, 1 -> 9. */
        if (i == 0 && digits[0] == '0') { if (n > 1) memmove(digits, digits + 1, n - 1); digits[n - 1] = '9'; --*exp; }
        return;
    }
    if (up) { digits[0] = '1'; for (size_t j = 1; j < n; j++) digits[j] = '0'; ++*exp; }
}
/* Did printf settle an exact decimal tie at `n` significant digits by
 * rounding down (half-to-even)? The value is a tie when its exact decimal
 * expansion (every double has a finite one, at most 767 significant digits,
 * which printf reproduces exactly) is the kept digits followed by a single
 * 5. Only reached when the cheap `n + 1`-digit print ends in 5. */
static int kt_sci_tie_down(double a, const char *digits, size_t n, int exp) {
    char big[840], bd[820];
    int bexp;
    snprintf(big, sizeof big, "%.*e", 780, a);
    size_t bn = kt_sci_digits(big, bd, &bexp);
    if (bexp != exp || n + 1 >= bn || bd[n] != '5' || memcmp(bd, digits, n) != 0) return 0;
    for (size_t i = n + 1; i < bn; i++) if (bd[i] != '0') return 0;
    return 1;
}
/* Rust `{:?}` for f64: the shortest digit string that round-trips, and
 * among those the one closest to the value, an exact tie going to the
 * larger magnitude (Rust's shortest mode rounds half up; printf rounds
 * half to even, so a tie it rounded down is stepped up). At each length
 * the correctly rounded string is tried first; when it misses an
 * asymmetric rounding interval (just above a power of two) its neighbour
 * on the other side of the value is the only other candidate of that
 * length that can be in the interval before the next length is needed. */
static void kt_float_show(Buf *b, double f) {
    if (isnan(f)) { kt_put(b, "NaN"); return; }
    if (isinf(f)) { kt_put(b, signbit(f) ? "-inf" : "inf"); return; }
    if (f == 0) { kt_put(b, signbit(f) ? "-0.0" : "0.0"); return; }
    char tmp[64], digits[32], ex[40];
    double a = fabs(f);
    int exp = 0;
    size_t n = 0;
    for (int p = 0; p <= 16; p++) {
        snprintf(tmp, sizeof tmp, "%.*e", p, a);
        n = kt_sci_digits(tmp, digits, &exp);
        double back = strtod(tmp, NULL);
        char alt[32];
        int alt_exp = exp;
        memcpy(alt, digits, n);
        if (back == a) {
            char next[64];
            snprintf(next, sizeof next, "%.*e", p + 1, a);
            if (strchr(next, 'e')[-1] == '5' && kt_sci_tie_down(a, digits, n, exp)) {
                kt_sci_step(alt, n, &alt_exp, 1);
                if (kt_sci_value(alt, n, alt_exp) == a) { memcpy(digits, alt, n); exp = alt_exp; }
            }
            break;
        }
        kt_sci_step(alt, n, &alt_exp, back < a);
        if (kt_sci_value(alt, n, alt_exp) == a) { memcpy(digits, alt, n); exp = alt_exp; break; }
    }
    while (n > 1 && digits[n - 1] == '0') n--;
    if (signbit(f)) kt_put(b, "-");
    if (a >= 1e-4 && a < 1e16) {
        int point = exp + 1;
        if (point <= 0) {
            kt_put(b, "0.");
            for (int i = 0; i < -point; i++) kt_put(b, "0");
            kt_append(b, digits, n);
        } else {
            for (int i = 0; i < point; i++) kt_append(b, (size_t)i < n ? digits + i : "0", 1);
            kt_put(b, ".");
            if ((size_t)point < n) kt_append(b, digits + point, n - (size_t)point);
            else kt_put(b, "0");
        }
    } else {
        kt_append(b, digits, 1);
        if (n > 1) { kt_put(b, "."); kt_append(b, digits + 1, n - 1); }
        snprintf(ex, sizeof ex, "e%d", exp);
        kt_put(b, ex);
    }
}
/* Open and render one value. A non-null result requests traversal of its
 * children; callers close the delimiter after the last child. */
static H *kt_show_open(Buf *b, V v, const char **end, int *bad) {
    char buf[64];
    switch (v.kind) {
    case K_INT: snprintf(buf, sizeof buf, "%" PRId64, v.u.i); kt_put(b, buf); return NULL;
    case K_BOOL: kt_put(b, v.u.i ? "true" : "false"); return NULL;
    case K_UNIT: kt_put(b, "()"); return NULL;
    case K_FLOAT: kt_float_show(b, v.u.f); return NULL;
    case K_NULLARY: kt_put(b, kt_ctor_name(v.u.ctor.ty, v.u.ctor.tag)); return NULL;
    default: break;
    }
    if (v.kind == K_LITERAL || v.u.h->kind == H_STRING) {
        kt_put(b, "\"");
        const char *s = kt_chars(v);
        for (size_t i = 0; i < kt_len(v); i++) {
            switch (s[i]) {
            case '\n': kt_put(b, "\\n"); break;
            case '\r': kt_put(b, "\\r"); break;
            case '\t': kt_put(b, "\\t"); break;
            case '\\': kt_put(b, "\\\\"); break;
            case '"': kt_put(b, "\\\""); break;
            default: kt_append(b, s + i, 1);
            }
        }
        kt_put(b, "\"");
        return NULL;
    }
    H *h = v.u.h;
    *end = ")";
    switch (h->kind) {
    case H_ADT: kt_put(b, kt_ctor_name(h->ty, h->tag)); kt_put(b, "("); break;
    case H_TUPLE: kt_put(b, "("); break;
    case H_ARRAY: kt_put(b, "["); *end = "]"; break;
    case H_RECORD: kt_put(b, "{"); *end = "}"; break;
    case H_MAP: kt_put(b, "map{"); *end = "}"; break;
    default: *bad = 1; return NULL;
    }
    return h;
}
typedef struct { H *h; size_t next; const char *end; } ShowFrame;
static int kt_show(Buf *b, V v) {
    ShowFrame small[32], *stack = small;
    size_t depth = 0, cap = 32;
    int bad = 0;
    for (;;) {
        const char *end = NULL;
        H *h = kt_show_open(b, v, &end, &bad);
        if (h) {
            if (depth == cap) {
                size_t nc = kt_times(cap, 2);
                if (stack == small) { stack = kt_malloc(kt_times(nc, sizeof *stack)); memcpy(stack, small, depth * sizeof *stack); }
                else stack = kt_realloc(stack, kt_times(nc, sizeof *stack));
                cap = nc;
            }
            stack[depth++] = (ShowFrame){h, 0, end};
        }
        while (depth) {
            ShowFrame *f = stack + depth - 1;
            size_t i = f->next;
            if (i == f->h->n) { kt_put(b, f->end); depth--; continue; }
            f->next++;
            if (i) kt_put(b, f->h->kind == H_MAP && i % 2 ? " => " : ", ");
            if (f->h->kind == H_RECORD) { kt_put(b, f->h->x.labels[i]); kt_put(b, " = "); }
            v = f->h->data[i];
            goto show_next;
        }
        break;
show_next: ;
    }
    if (stack != small) free(stack);
    return bad;
}
static V kt_show_value(V v) {
    Buf b = {0};
    if (kt_show(&b, v)) { free(b.p); return kt_trap("internal: Show of function"); }
    if (b.n > UINT32_MAX) kt_oom();
    V r = kt_string(b.p, b.n);
    free(b.p);
    return r;
}
static V kt_str_concat(V a, V b) {
    size_t m = kt_len(a), n = kt_len(b);
    H *h = kt_alloc(H_STRING, kt_plus(m, n));
    h->n = (uint32_t)(m + n);
    if (m) memcpy(h->data, kt_chars(a), m);
    if (n) memcpy((char *)h->data + m, kt_chars(b), n);
    return kt_heap(h);
}
static size_t kt_utf8_width(const unsigned char *p, size_t n) {
    if (!n) return 0;
    unsigned c = p[0];
    size_t w = c < 0x80 ? 1 : c >= 0xc2 && c <= 0xdf ? 2 : c >= 0xe0 && c <= 0xef ? 3 : c >= 0xf0 && c <= 0xf4 ? 4 : 0;
    if (!w || w > n) return 0;
    for (size_t i = 1; i < w; i++) if ((p[i] & 0xc0) != 0x80) return 0;
    if (w >= 3 && ((c == 0xe0 && p[1] < 0xa0) || (c == 0xed && p[1] >= 0xa0) || (c == 0xf0 && p[1] < 0x90) || (c == 0xf4 && p[1] >= 0x90))) return 0;
    return w;
}
/* Scalar-value count, or SIZE_MAX for invalid UTF-8. */
static size_t kt_str_count(V s) {
    size_t n = kt_len(s), count = 0;
    const unsigned char *p = (const unsigned char *)kt_chars(s);
    for (size_t k = 0; k < n;) {
        size_t w = kt_utf8_width(p + k, n - k);
        if (!w) return SIZE_MAX;
        k += w; count++;
    }
    return count;
}
static V kt_str_len(V s) {
    size_t n = kt_str_count(s);
    if (n == SIZE_MAX) return kt_trap("internal: invalid UTF-8");
    return kt_int((int64_t)n);
}
static V kt_str_slice(V s, int64_t i, int64_t j) {
    size_t n = kt_len(s);
    const char *p = kt_chars(s);
    if (i < 0 || j < i) return kt_trap("bounds: string slice");
    size_t k = 0, start = 0;
    uint64_t point = 0;
    while (point < (uint64_t)j && k < n) {
        if (point == (uint64_t)i) start = k;
        size_t w = kt_utf8_width((const unsigned char *)p + k, n - k);
        if (!w) return kt_trap("internal: invalid UTF-8");
        k += w; point++;
    }
    if (point != (uint64_t)j) return kt_trap("bounds: string slice");
    if (i == j) start = k;
    return kt_string(p + start, k - start);
}
static V kt_array_get(V a, int64_t i) {
    H *h = a.u.h;
    if (i < 0 || (uint64_t)i >= h->n) return kt_trap("bounds: array index");
    return kt_dup(h->data[i]);
}
static H *kt_array_copy(H *h, size_t cap) {
    H *q = kt_alloc(H_ARRAY, cap);
    q->n = h->n;
    for (size_t i = 0; i < h->n; i++) q->data[i] = kt_dup(h->data[i]);
    return q;
}
/* Consumes the array and the new element. */
static V kt_array_set(V a, int64_t i, V x) {
    H *h = a.u.h;
    if (i < 0 || (uint64_t)i >= h->n) { kt_drop(a); kt_drop(x); return kt_trap("bounds: array index"); }
    if (KT_REUSE && h->rc == 1) { KT_COUNT(kt_reuses++); }
    else { H *q = kt_array_copy(h, h->n); kt_drop(a); h = q; }
    kt_drop(h->data[i]);
    h->data[i] = x;
    return kt_heap(h);
}
/* Consumes the array and the new element; geometric growth in place. */
static V kt_array_push(V a, V x) {
    H *h = a.u.h;
    size_t n = kt_plus(h->n, 1);
    if (KT_REUSE && h->rc == 1) {
        if (n > h->cap) {
            size_t cap = (size_t)h->cap * 2;
            if (cap < 4) cap = 4;
            if (cap > UINT32_MAX) cap = n;
            if (cap > UINT32_MAX) kt_oom();
            size_t bytes = kt_cell_bytes(H_ARRAY, cap);
            KT_COUNT(kt_live -= kt_cell_bytes(H_ARRAY, h->cap); kt_live += bytes);
            h = kt_realloc(h, bytes);
            h->cap = (uint32_t)cap;
        }
        KT_COUNT(kt_reuses++);
    } else { H *q = kt_array_copy(h, n); kt_drop(a); h = q; }
    h->data[h->n++] = x;
    return kt_heap(h);
}
static V kt_array_concat(V a, V b) {
    H *x = a.u.h, *y = b.u.h, *h = kt_alloc(H_ARRAY, kt_plus(x->n, y->n));
    h->n = x->n + y->n;
    for (size_t i = 0; i < x->n; i++) h->data[i] = kt_dup(x->data[i]);
    for (size_t i = 0; i < y->n; i++) h->data[x->n + i] = kt_dup(y->data[i]);
    return kt_heap(h);
}
static V kt_range(int64_t start, int64_t end) {
    uint64_t n = end > start ? (uint64_t)end - (uint64_t)start : 0;
    if (n > UINT32_MAX) kt_oom();
    H *h = kt_alloc(H_ARRAY, (size_t)n);
    h->n = (uint32_t)n;
    for (size_t i = 0; i < h->n; i++) h->data[i] = kt_int(kt_signed((uint64_t)start + i));
    return kt_heap(h);
}
static V kt_map_empty(void) { return kt_heap(kt_alloc(H_MAP, 0)); }
static size_t kt_map_pos(H *h, V k, int *found) {
    size_t lo = 0, hi = h->n / 2;
    while (lo < hi) { size_t m = lo + (hi - lo) / 2; int c = kt_cmp(h->data[2 * m], k, 1); if (c < 0) lo = m + 1; else hi = m; }
    *found = lo < h->n / 2 && kt_cmp(h->data[2 * lo], k, 1) == 0;
    return 2 * lo;
}
/* Borrows all arguments. */
static V kt_map_change(V map, V key, V val, int remove) {
    H *src = map.u.h;
    int found;
    size_t p = kt_map_pos(src, key, &found), n = src->n;
    if (remove && !found) return kt_dup(map);
    if (remove) n -= 2; else if (!found) n = kt_plus(n, 2);
    H *h = kt_alloc(H_MAP, n);
    h->n = (uint32_t)n;
    size_t dst = 0;
    for (size_t i = 0; i < src->n;) {
        if (i == p) {
            if (!remove) { h->data[dst++] = kt_dup(key); h->data[dst++] = kt_dup(val); }
            if (found) { i += 2; continue; }
        }
        h->data[dst++] = kt_dup(src->data[i++]);
        h->data[dst++] = kt_dup(src->data[i++]);
    }
    if (p == src->n && !remove) { h->data[dst++] = kt_dup(key); h->data[dst++] = kt_dup(val); }
    return kt_heap(h);
}
static V kt_map_from_array(V a) {
    V m = kt_map_empty();
    H *h = a.u.h;
    for (size_t i = 0; i < h->n; i++) {
        H *p = h->data[i].u.h;
        V next = kt_map_change(m, p->data[0], p->data[1], 0);
        kt_drop(m);
        m = next;
    }
    return m;
}
static V kt_map_get(V a, V key, uint32_t option_ty) {
    int found;
    size_t p = kt_map_pos(a.u.h, key, &found);
    if (!found) return kt_nullary(option_ty, 0);
    V v = kt_dup(a.u.h->data[p + 1]);
    return kt_construct(H_ADT, option_ty, 1, 1, &v, NULL, NULL);
}
static V kt_map_find(V a, V key, V fallback) {
    int found;
    size_t p = kt_map_pos(a.u.h, key, &found);
    return kt_dup(found ? a.u.h->data[p + 1] : fallback);
}
static inline V kt_add(int64_t a, int64_t b) { int64_t c; if (__builtin_add_overflow(a, b, &c)) return kt_trap("arithmetic: integer overflow"); return kt_int(c); }
static inline V kt_sub(int64_t a, int64_t b) { int64_t c; if (__builtin_sub_overflow(a, b, &c)) return kt_trap("arithmetic: integer overflow"); return kt_int(c); }
static inline V kt_mul(int64_t a, int64_t b) { int64_t c; if (__builtin_mul_overflow(a, b, &c)) return kt_trap("arithmetic: integer overflow"); return kt_int(c); }
static inline V kt_abs(int64_t a) { return a < 0 ? kt_sub(0, a) : kt_int(a); }
static inline V kt_quot(int64_t a, int64_t b) {
    if (!b || (a == INT64_MIN && b == -1)) return kt_trap("arithmetic: division by zero or overflow");
    return kt_int(a / b);
}
/* DESIGN.md §6.3: rem traps only on a zero divisor; rem(i64::MIN, -1) is 0. */
static inline V kt_rem(int64_t a, int64_t b) {
    if (!b) return kt_trap("arithmetic: division by zero");
    if (b == -1) return kt_int(0);
    return kt_int(a % b);
}
static inline V kt_shift(int64_t a, int64_t b, int left) {
    if (b < 0 || b >= 64) return kt_trap("bounds: shift");
    return kt_int(kt_signed(left ? (uint64_t)a << b : (uint64_t)a >> b));
}
static inline V kt_to_int(double a) {
    if (!isfinite(a) || a < -0x1p63 || a >= 0x1p63) return kt_trap("conversion: to_int");
    return kt_int((int64_t)a);
}
static V kt_sum(V a) { double x = 0; for (size_t i = 0; i < a.u.h->n; i++) x += a.u.h->data[i].u.f; return kt_float(x); }
static V kt_dot(V a, V b) {
    if (kt_len(a) != kt_len(b)) return kt_trap("bounds: dot length");
    double x = 0;
    for (size_t i = 0; i < kt_len(a); i++) x += a.u.h->data[i].u.f * b.u.h->data[i].u.f;
    return kt_float(x);
}
static V kt_scale(double s, V a) {
    H *h = kt_alloc(H_ARRAY, kt_len(a));
    h->n = (uint32_t)kt_len(a);
    for (size_t i = 0; i < h->n; i++) h->data[i] = kt_float(s * a.u.h->data[i].u.f);
    return kt_heap(h);
}
static void kt_report(V label) {
#if KT_STATS
    fputs("STATS label=", stdout);
    const unsigned char *s = (const unsigned char *)kt_chars(label);
    for (size_t i = 0; i < kt_len(label); i++) {
        unsigned c = s[i];
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.') fputc((int)c, stdout);
        else printf("%%%02X", c);
    }
    printf(" allocs=%zu adt_allocs=%zu reuses=%zu adt_reuses=%zu frees=%zu live_bytes=%zu continuation_allocs=0\n", kt_allocs, kt_adt_allocs, kt_reuses, kt_adt_reuses, kt_frees, kt_live);
#else
    (void)label;
#endif
}
static void kt_reset(void) { KT_COUNT(kt_allocs = kt_adt_allocs = kt_reuses = kt_adt_reuses = kt_frees = 0); }
/* Read a whole file, or one line without its terminator: the line feed and
 * a single carriage return before it (CRLF input). Invalid UTF-8 traps. */
static V kt_read(FILE *f, int line) {
    Buf b = {0};
    int c;
    while ((c = fgetc(f)) != EOF) { if (line && c == '\n') break; char ch = (char)c; kt_append(&b, &ch, 1); }
    if (ferror(f)) { free(b.p); return kt_trap("internal: read failed"); }
    if (line && b.n > 0 && b.p[b.n - 1] == '\r') b.n--;
    if (b.n > UINT32_MAX) kt_oom();
    V v = kt_string(b.p, b.n);
    free(b.p);
    if (kt_str_count(v) == SIZE_MAX) { kt_drop(v); return kt_trap("internal: invalid UTF-8"); }
    return v;
}
static char *kt_path(V v) {
    size_t n = kt_len(v);
    if (n && memchr(kt_chars(v), 0, n)) return NULL;
    char *s = kt_malloc(kt_plus(n, 1));
    if (n) memcpy(s, kt_chars(v), n);
    s[n] = 0;
    return s;
}
static uint64_t kt_rng_state;
static uint64_t kt_rand(void) {
    if (!kt_rng_state) {
        /* Host Rand is not deterministic; the std seeded handler is. */
        FILE *entropy = fopen("/dev/urandom", "rb");
        if (entropy) { if (fread(&kt_rng_state, 1, sizeof kt_rng_state, entropy) != sizeof kt_rng_state) kt_rng_state = 0; fclose(entropy); }
        if (!kt_rng_state) { struct timespec t = {0}; timespec_get(&t, TIME_UTC); kt_rng_state = (uint64_t)t.tv_sec ^ ((uint64_t)t.tv_nsec << 32); }
        if (!kt_rng_state) kt_rng_state = UINT64_C(0x9e3779b97f4a7c15);
    }
    uint64_t x = kt_rng_state;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    kt_rng_state = x;
    return x * UINT64_C(2685821657736338717);
}
static V kt_now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_REALTIME, &t) != 0) return kt_trap("internal: clock failure");
    V s = kt_mul((int64_t)t.tv_sec, 1000);
    if (KT_EXC(s)) return s;
    return kt_add(s.u.i, t.tv_nsec / 1000000);
}
static V kt_rand_int(int64_t lo, int64_t hi) {
    if (hi < lo) return kt_trap("bounds: random range");
    uint64_t width = (uint64_t)hi - (uint64_t)lo + 1, x = kt_rand();
    if (width) { uint64_t threshold = (uint64_t)(0 - width) % width; while (x < threshold) x = kt_rand(); x %= width; }
    return kt_int(kt_signed((uint64_t)lo + x));
}
static V kt_read_file(V path) {
    char *s = kt_path(path);
    if (!s) return kt_trap("internal: NUL in path");
    FILE *f = fopen(s, "rb");
    free(s);
    if (!f) return kt_trap("internal: cannot read file");
    V v = kt_read(f, 0);
    if (fclose(f) && !KT_EXC(v)) { kt_drop(v); return kt_trap("internal: close failed"); }
    return v;
}
static V kt_write_file(V path, V contents) {
    char *s = kt_path(path);
    if (!s) return kt_trap("internal: NUL in path");
    FILE *f = fopen(s, "wb");
    free(s);
    if (!f) return kt_trap("internal: cannot write file");
    size_t n = kt_len(contents);
    int bad = n && fwrite(kt_chars(contents), 1, n, f) != n;
    if (fclose(f)) bad = 1;
    return bad ? kt_trap("internal: write failed") : kt_unit();
}

/* ---- effects --------------------------------------------------------
 * Evidence passing: a perform finds the innermost handler for its effect
 * and calls the clause directly, outside the handler (h->outer). Clauses
 * take (outer evidence, captures ++ op args ++ k, state slot): the clause
 * moves the handler state out of the slot on entry and writes the new
 * state back when it resumes, so unique state is updated in place. Never
 * clauses run only after the body has unwound to the handle frame. */
static struct { Ev *prompt; uint32_t op; H *packet; } kt_abort;
static V *kt_cur_state __attribute__((unused)); /* state slot handed from a clause to a tail join */
static V kt_host(uint32_t effect, uint32_t op, V *a);
static __attribute__((noinline)) V kt_perform_host(uint32_t effect, uint32_t op, V *a, size_t n) {
    V v = kt_host(effect, op, a);
    for (size_t i = 0; i < n; i++) kt_drop(a[i]);
    return v;
}
static __attribute__((noinline)) V kt_abort_to(Ev *h, uint32_t op, V *a, size_t n) {
    H *p = kt_alloc(H_TUPLE, n);
    p->n = (uint32_t)n;
    for (size_t i = 0; i < n; i++) p->data[i] = a[i];
    kt_abort.prompt = h; kt_abort.op = op; kt_abort.packet = p;
    return (V){.kind = K_ABORT};
}
static __attribute__((noinline)) V kt_invoke_slow(Ev *h, const Clause *c, V *a, size_t n) {
    size_t m = kt_plus(kt_plus(c->n, n), 1), i = 0;
    V *args = kt_malloc(kt_times(m, sizeof(V)));
    for (; i < c->n; i++) args[i] = kt_dup(c->caps[i]);
    for (size_t j = 0; j < n; j++) args[i + j] = a[j];
    args[i + n] = kt_unit();
    V r = c->fn(h->outer, args, &h->state);
    free(args);
    return r;
}
static inline __attribute__((always_inline)) V kt_invoke(Ev *h, const Clause *c, V *a, size_t n) {
    if (__builtin_expect((size_t)c->n + n + 1 > 8, 0)) return kt_invoke_slow(h, c, a, n);
    V args[8];
    size_t i = 0;
    for (; i < c->n; i++) args[i] = kt_dup(c->caps[i]);
    for (size_t j = 0; j < n; j++) args[i + j] = a[j];
    args[i + n] = kt_unit(); /* evidence only, never a heap continuation */
    return c->fn(h->outer, args, &h->state);
}
static inline __attribute__((always_inline)) V kt_perform(Ev *ev, uint32_t effect, uint32_t op, V *a, size_t n) {
    Ev *h = ev;
    while (h && h->effect != effect) h = h->outer;
    if (__builtin_expect(!h, 0)) return kt_perform_host(effect, op, a, n);
    if (__builtin_expect(op >= h->n, 0)) {
        for (size_t i = 0; i < n; i++) kt_drop(a[i]);
        return kt_trap("internal: bad operation");
    }
    const Clause *c = h->clauses + op;
    if (!c->tail) return kt_abort_to(h, op, a, n);
    return kt_invoke(h, c, a, n);
}
/* Run the Never clause of an abort that reached its handle frame. */
static V kt_catch(Ev *h) {
    H *p = kt_abort.packet;
    uint32_t op = kt_abort.op;
    kt_abort.packet = NULL; kt_abort.prompt = NULL;
    V r = kt_invoke(h, h->clauses + op, p->data, p->n);
    kt_free_token(p); /* its fields were moved into the clause */
    return r;
}

/* ---- stack guard ----------------------------------------------------
 * The program runs on a dedicated thread with a large stack. Generated
 * functions test, on entry, that their whole frame (a compile-time bound,
 * see `frame_bytes` in the emitter) fits above a limit kept a margin above
 * the end of the stack, so deep recursion traps cleanly instead of
 * faulting, whatever the size of a frame. Every function that calls does
 * this, and every leaf whose frame is not small.
 *
 * The margin holds what runs unchecked: runtime and library calls, one
 * small leaf frame, and, because a check runs after its frame is already
 * allocated, that frame itself (even when the C compiler has merged
 * several functions into it by inlining). So besides a fixed megabyte it
 * includes KT_STACK_EXTRA, the sum of all frame bounds of the program. */
#ifndef KT_STACK_EXTRA
#define KT_STACK_EXTRA 0
#endif
#ifndef KT_STACK_BYTES
#define KT_STACK_BYTES (((size_t)256 << 20) + (size_t)(KT_STACK_EXTRA))
#endif
#define KT_STACK_MARGIN (((size_t)1 << 20) + (size_t)(KT_STACK_EXTRA))
#ifndef KT_STACK_THREAD
#define KT_STACK_THREAD 1 /* 0 runs on the initial stack (as when no thread can be made) */
#endif
static uintptr_t kt_stack_limit;
/* Would a frame of `need` bytes below `top` cross the limit? Written so
 * that neither side of the comparison can wrap. */
static inline __attribute__((always_inline)) int kt_stack_low(uintptr_t top, size_t need) {
    return top <= kt_stack_limit || top - kt_stack_limit < need;
}
#define KT_STACK_LOW_N(n) __builtin_expect(kt_stack_low((uintptr_t)__builtin_frame_address(0), (size_t)(n)), 0)
/* `size` bytes of stack lie below the caller. The guard is never switched
 * off: a small stack keeps a quarter of itself as margin, and a stack that
 * cannot be placed leaves a limit every check fails against. */
static __attribute__((noinline)) void kt_stack_init(size_t size) {
    uintptr_t top = (uintptr_t)__builtin_frame_address(0);
    size_t margin = size > 2 * KT_STACK_MARGIN ? KT_STACK_MARGIN : size / 4;
    size_t usable = size - margin;
    kt_stack_limit = top > usable ? top - usable : top;
}
static __attribute__((cold, noinline)) V kt_stack_overflow(void) {
    return kt_trap("stack overflow: recursion too deep (native stack limit)");
}
static int kt_exit_status;
static void kt_run(void);
static void *kt_thread(void *arg) {
    (void)arg;
    kt_stack_init(KT_STACK_BYTES);
    kt_run();
    return NULL;
}
int main(void) {
    pthread_attr_t attr;
    if (KT_STACK_THREAD && pthread_attr_init(&attr) == 0) {
        pthread_t thread;
        int threaded = pthread_attr_setstacksize(&attr, KT_STACK_BYTES) == 0 && pthread_create(&thread, &attr, kt_thread, NULL) == 0;
        pthread_attr_destroy(&attr);
        if (threaded) {
            if (pthread_join(thread, NULL) != 0) { fputs("internal: cannot join the program thread\n", stderr); return 1; }
            return kt_exit_status;
        }
    }
    /* No thread: guard the main stack using its resource limit. */
    struct rlimit rl;
    size_t size = (size_t)8 << 20;
    if (getrlimit(RLIMIT_STACK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY && rl.rlim_cur < size) size = (size_t)rl.rlim_cur;
    kt_stack_init(size);
    kt_run();
    return kt_exit_status;
}
