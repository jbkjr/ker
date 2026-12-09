#if defined(__APPLE__)
# ifndef _DARWIN_C_SOURCE
#  define _DARWIN_C_SOURCE 1
# endif
#else
# ifndef _POSIX_C_SOURCE
#  define _POSIX_C_SOURCE 200809L
# endif
#endif

#include "rt_tensor.h"
#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        abort(); \
    } \
} while (0)

static void check_no_leaks(const KtCtx *c) {
    KtStats st = kt_stats(c);
    CHECK(st.live_blocks == 0);
    CHECK(st.live_bytes == 0);
}

static uint64_t f64_bits(double x) { uint64_t u; memcpy(&u, &x, 8); return u; }
static double f64_from_bits(uint64_t u) { double x; memcpy(&x, &u, 8); return x; }
static uint32_t f32_bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float f32_from_bits(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

typedef struct {
    KtEntry fn;
    void *arg;
    uint32_t expected_code;
} TrapCheck;

static void expect_trap(KtEntry fn, void *arg, uint32_t expected_code) {
    KtCtx *tc = kt_ctx_new();
    CHECK(tc != NULL);
    int32_t st = kt_ctx_run(tc, fn, arg);
    CHECK(st == K_TRAP);
    CHECK(kt_ctx_poisoned(tc));
    uint32_t code = 0;
    const char *msg = NULL;
    CHECK(kt_ctx_error(tc, &code, NULL, &msg));
    CHECK(code == expected_code);
    check_no_leaks(tc);
    kt_ctx_free(tc);
}

/* =========================================================================
 * 1. Dtypes, BF16/F16 IEEE-754 Rounding, Extent Checks, Outline Storage
 * ========================================================================= */

static void trap_f32_extent(KtCtx *c, void *arg) {
    (void)arg;
    float data[3] = { 1.0f, 2.0f, 3.0f };
    KtStorage *s = kt_storage_new(c, KT_DTYPE_F32, data, sizeof data);
    int64_t dims[1] = { 4 }, strides[1] = { 1 }; /* 16B > 12B */
    KtShape *sh = kt_shape_new(c, 1u, dims, strides);
    (void)kt_tensor_new(c, s, sh, 0u);
}

static void trap_f16_misaligned_offset(KtCtx *c, void *arg) {
    (void)arg;
    uint16_t data[4] = { 0, 0, 0, 0 };
    KtStorage *s = kt_storage_new(c, KT_DTYPE_F16, data, sizeof data);
    int64_t dims[1] = { 2 }, strides[1] = { 1 };
    KtShape *sh = kt_shape_new(c, 1u, dims, strides);
    (void)kt_tensor_new(c, s, sh, 1u); /* odd byte offset for 2B dtype */
}

static void trap_outline_oom_no_leak(KtCtx *c, void *arg) {
    (void)arg;
    /* Allocate an outline tensor, then trap; bulk_free must release outline buf with 0 leaks. */
    int64_t dims[2] = { 32, 32 }; /* 8192 bytes -> KT_STORAGE_OUTLINE */
    KtTensor *t = kt_tensor_zeros(c, KT_DTYPE_F64, 2u, dims);
    CHECK((t->storage->flags & KT_STORAGE_OUTLINE) != 0);
    kt_trap(c, KT_ERR_EXPLICIT, 0, "intentional outline trap");
}

static void test_dtypes_and_conversions(KtCtx *c) {
    CHECK(kt_dtype_size(KT_DTYPE_F64) == 8u);
    CHECK(kt_dtype_size(KT_DTYPE_STRING) == 1u);
    CHECK(kt_dtype_size(KT_DTYPE_BYTES) == 1u);
    CHECK(kt_dtype_size(KT_DTYPE_I64) == 8u);
    CHECK(kt_dtype_size(KT_DTYPE_VAL) == sizeof(KtValue));
    CHECK(kt_dtype_size(KT_DTYPE_F32) == 4u);
    CHECK(kt_dtype_size(KT_DTYPE_BF16) == 2u);
    CHECK(kt_dtype_size(KT_DTYPE_F16) == 2u);
    CHECK(kt_dtype_size(KT_DTYPE_I32) == 4u);
    CHECK(kt_dtype_size(KT_DTYPE_BOOL) == 1u);
    CHECK(kt_dtype_size(0u) == 0u);
    CHECK(kt_dtype_size(99u) == 0u);

    /* Exhaustive BF16 65,536-value round-trip */
    for (uint32_t i = 0; i < 65536u; i++) {
        uint16_t b = (uint16_t)i;
        float f = kt_bf16_to_f32(b);
        uint16_t b2 = kt_f32_to_bf16(f);
        if ((b & 0x7FFFu) > 0x7F80u) {
            CHECK((b2 & 0x7FFFu) > 0x7F80u); /* NaN stays NaN */
        } else {
            CHECK(b2 == b);
        }
    }
    /* Explicit BF16 RNE tie-to-even & edge cases */
    CHECK(kt_f32_to_bf16(f32_from_bits(UINT32_C(0x3F808000))) == UINT16_C(0x3F80)); /* tie -> even down */
    CHECK(kt_f32_to_bf16(f32_from_bits(UINT32_C(0x3F818000))) == UINT16_C(0x3F82)); /* tie -> even up */
    CHECK(kt_f32_to_bf16(f32_from_bits(UINT32_C(0x3F808001))) == UINT16_C(0x3F81)); /* > half -> up */
    CHECK(kt_f32_to_bf16(f32_from_bits(UINT32_C(0x7F7FFFFF))) == UINT16_C(0x7F80)); /* overflow -> +Inf */
    CHECK(kt_f32_to_bf16(f32_from_bits(UINT32_C(0x7F800001))) == UINT16_C(0x7FC0)); /* sNaN -> qNaN */
    CHECK(kt_f32_to_bf16(-0.0f) == UINT16_C(0x8000));
    CHECK(kt_f32_to_bf16(+0.0f) == UINT16_C(0x0000));

    /* Exhaustive F16 65,536-value round-trip (all subnormals, normals, zeros, Infs, NaNs) */
    for (uint32_t i = 0; i < 65536u; i++) {
        uint16_t h = (uint16_t)i;
        float f = kt_f16_to_f32(h);
        uint16_t h2 = kt_f32_to_f16(f);
        if ((h & 0x7FFFu) > 0x7C00u) {
            CHECK((h2 & 0x7FFFu) > 0x7C00u); /* NaN stays NaN */
        } else {
            CHECK(h2 == h);
        }
    }
    /* Explicit F16 subnormal & rounding boundaries */
    CHECK(kt_f16_to_f32(UINT16_C(0x0001)) == ldexpf(1.0f, -24));
    CHECK(kt_f16_to_f32(UINT16_C(0x03FF)) == 1023.0f * ldexpf(1.0f, -24));
    CHECK(kt_f16_to_f32(UINT16_C(0x0400)) == ldexpf(1.0f, -14));
    CHECK(kt_f16_to_f32(UINT16_C(0x7BFF)) == 65504.0f);
    CHECK(kt_f32_to_f16(ldexpf(1.0f, -25)) == UINT16_C(0x0000)); /* exact half of min subnormal -> tie to 0 */
    CHECK(kt_f32_to_f16(nextafterf(ldexpf(1.0f, -25), 1.0f)) == UINT16_C(0x0001));
    CHECK(kt_f32_to_f16(ldexpf(1.0f, -14) - ldexpf(1.0f, -25)) == UINT16_C(0x0400)); /* subnormal->normal RNE */
    CHECK(kt_f32_to_f16(65519.0f) == UINT16_C(0x7BFF));
    CHECK(kt_f32_to_f16(65520.0f) == UINT16_C(0x7C00)); /* overflow to +Inf */
    CHECK(kt_f32_to_f16(-65520.0f) == UINT16_C(0xFC00)); /* overflow to -Inf */
    CHECK(kt_f32_to_f16(-0.0f) == UINT16_C(0x8000));

    /* All 7 dtypes construction, element access, cast, and array storage interop */
    const uint16_t dtypes[7] = {
        KT_DTYPE_F64, KT_DTYPE_F32, KT_DTYPE_BF16, KT_DTYPE_F16,
        KT_DTYPE_I64, KT_DTYPE_I32, KT_DTYPE_BOOL
    };
    int64_t dims2[2] = { 2, 3 };
    for (size_t di = 0; di < 7; di++) {
        uint16_t dt = dtypes[di];
        KtTensor *t = (dt == KT_DTYPE_BOOL)
            ? kt_tensor_full_bool(c, 2u, dims2, 1)
            : kt_tensor_full_f64(c, dt, 2u, dims2, 3.0);
        CHECK(kt_tensor_dtype(t) == dt);
        CHECK(kt_tensor_ndim(t) == 2u);
        CHECK(kt_tensor_numel(t) == 6u);
        CHECK(kt_tensor_is_canonical(t));
        CHECK(kt_tensor_is_injective(t));
        int64_t p[2] = { 1, 2 };
        if (dt == KT_DTYPE_BOOL) CHECK(kt_tensor_get_bool(c, t, p) == 1);
        else CHECK(kt_tensor_get_f64(c, t, p) == 3.0);
        KtStorage *arr = kt_tensor_to_array_storage(c, t);
        CHECK(arr == t->storage); /* canonical zero-copy */
        KtTensor *t1d = kt_tensor_from_array_storage(c, arr);
        CHECK(t1d->storage == arr); /* zero-copy wrap */
        CHECK(kt_tensor_ndim(t1d) == 1u && kt_tensor_dims(t1d)[0] == 6);
        kt_drop(c, &t1d->h);
        kt_drop(c, &arr->h);
        kt_drop(c, &t->h);
    }

    /* kt_tensor_new extent traps for F32/F16 + outline trap cleanup */
    expect_trap(trap_f32_extent, NULL, KT_ERR_INVALID);
    expect_trap(trap_f16_misaligned_offset, NULL, KT_ERR_INVALID);
    expect_trap(trap_outline_oom_no_leak, NULL, KT_ERR_EXPLICIT);

    /* Explicit KT_STORAGE_OUTLINE lifecycle + live_bytes + atomic KtLease.released */
    double big_vals[600];
    for (int i = 0; i < 600; i++) big_vals[i] = (double)i * 0.5;
    int64_t bdims[2] = { 20, 30 };
    KtTensor *big = kt_tensor_from_data(c, KT_DTYPE_F64, 2u, bdims, big_vals, sizeof big_vals);
    CHECK((big->storage->flags & KT_STORAGE_OUTLINE) != 0);
    CHECK(((uintptr_t)big->storage->data % 64u) == 0u);
    CHECK(kt_stats(c).live_bytes >= sizeof big_vals);
    int64_t cpos[2] = { 19, 29 };
    CHECK(kt_tensor_get_f64(c, big, cpos) == 599 * 0.5);
    kt_drop(c, &big->h);

    /* Atomic KtLease.released checked by kt_storage_donatable */
    KtStorage *ext = kt_storage_new(c, KT_DTYPE_BYTES, NULL, 0);
    unsigned char buf[16] = {0};
    ext->flags = 0; ext->data = buf; ext->bytes = ext->capacity = sizeof buf;
    KtLease lease = {0};
    atomic_init(&lease.h.rc, 1);
    lease.h.desc_id = KT_D_LEASE;
    lease.epoch = 3; ext->epoch = 3;
    lease.flags = KT_LEASE_EXCLUSIVE;
    atomic_store_explicit(&lease.released, 0u, memory_order_release);
    ext->lease = &lease;
    CHECK(kt_storage_donatable(ext));
    atomic_store_explicit(&lease.released, 1u, memory_order_release);
    CHECK(!kt_storage_donatable(ext));
    ext->lease = NULL;
    kt_drop(c, &ext->h);

    check_no_leaks(c);
    puts("PASS 1: All 7 dtypes, exhaustive BF16/F16 RNE, extent checks, outline & atomic lease");
}

/* =========================================================================
 * 2. 6-Guard Perceus FBIP In-Place Tensor Reuse
 * ========================================================================= */

static void test_six_guard_fbip_reuse(KtCtx *c) {
    int64_t dims2[2] = { 3, 4 };
    double init[12];
    for (int i = 0; i < 12; i++) init[i] = (double)(i + 1);

    /* Positive case (inline): all 6 guards hold -> 0 allocs, reuses increases! */
    KtTensor *t = kt_tensor_from_data(c, KT_DTYPE_F64, 2u, dims2, init, sizeof init);
    CHECK(kt_tensor_can_reuse_inplace(c, t));
    void *orig_data = t->storage->data;
    uint64_t allocs_before = kt_stats(c).allocations;
    uint64_t reuses_before = kt_stats(c).reuses;
    t = kt_tensor_neg(c, t);
    CHECK(kt_stats(c).allocations == allocs_before);
    CHECK(kt_stats(c).reuses == reuses_before + 1u);
    CHECK(t->storage->data == orig_data);
    int64_t p00[2] = { 0, 0 }, p23[2] = { 2, 3 };
    CHECK(kt_tensor_get_f64(c, t, p00) == -1.0);
    CHECK(kt_tensor_get_f64(c, t, p23) == -12.0);

    /* Positive case (outline > 4KB): all 6 guards hold -> 0 allocs, reuses increases! */
    int64_t ldims[1] = { 600 };
    KtTensor *tl = kt_tensor_full_f64(c, KT_DTYPE_F64, 1u, ldims, 2.0);
    CHECK((tl->storage->flags & KT_STORAGE_OUTLINE) != 0);
    CHECK(kt_tensor_can_reuse_inplace(c, tl));
    void *orig_ldata = tl->storage->data;
    allocs_before = kt_stats(c).allocations;
    reuses_before = kt_stats(c).reuses;
    tl = kt_tensor_scale(c, tl, 5.0);
    CHECK(kt_stats(c).allocations == allocs_before);
    CHECK(kt_stats(c).reuses == reuses_before + 1u);
    CHECK(tl->storage->data == orig_ldata);
    int64_t idx5[1] = { 5 };
    CHECK(kt_tensor_get_f64(c, tl, idx5) == 10.0);
    kt_drop(c, &tl->h);

    /* Guard 1: --no-reuse disables in-place reuse */
    kt_ctx_set_storage_reuse(c, 0);
    CHECK(!kt_tensor_can_reuse_inplace(c, t));
    reuses_before = kt_stats(c).reuses;
    allocs_before = kt_stats(c).allocations;
    KtTensor *t_noreuse = kt_tensor_abs(c, t);
    CHECK(kt_stats(c).reuses == reuses_before);
    CHECK(kt_stats(c).allocations > allocs_before);
    CHECK(kt_tensor_get_f64(c, t_noreuse, p23) == 12.0);
    kt_ctx_set_storage_reuse(c, 1);
    t = t_noreuse;

    /* Guard 2: aliased KtTensor (rc == 2) -> never reuses, original untouched */
    kt_retain(c, &t->h);
    CHECK(!kt_tensor_can_reuse_inplace(c, t));
    reuses_before = kt_stats(c).reuses;
    KtTensor *t_copy = kt_tensor_scale(c, t, 10.0);
    CHECK(kt_stats(c).reuses == reuses_before);
    CHECK(t_copy != t);
    CHECK(kt_tensor_get_f64(c, t, p00) == 1.0);
    CHECK(kt_tensor_get_f64(c, t_copy, p00) == 10.0);
    kt_drop(c, &t_copy->h);

    /* Guard 3a: borrowed storage -> never reuses */
    kt_storage_borrow(t->storage);
    CHECK(!kt_tensor_can_reuse_inplace(c, t));
    KtStorage *borrowed_s = t->storage;
    kt_retain(c, &borrowed_s->h); /* keep storage alive to unborrow after t is dropped */
    reuses_before = kt_stats(c).reuses;
    KtTensor *t_bcopy = kt_tensor_add_scalar(c, t, 1.0);
    CHECK(kt_stats(c).reuses == reuses_before);
    CHECK(t_bcopy->storage != borrowed_s);
    kt_storage_unborrow(borrowed_s);
    kt_drop(c, &borrowed_s->h);
    t = t_bcopy;

    /* Guard 3b: exported KT_STORAGE_OUTLINE -> not donatable while capsule live */
    KtTensor *to = kt_tensor_full_f64(c, KT_DTYPE_F64, 1u, ldims, 3.0);
    CHECK(kt_tensor_can_reuse_inplace(c, to));
    DLManagedTensor *exp_dl = kt_tensor_to_dlpack(c, to);
    CHECK(!kt_tensor_can_reuse_inplace(c, to)); /* outline rc == 2! */
    reuses_before = kt_stats(c).reuses;
    KtTensor *to2 = kt_tensor_add_scalar(c, to, 4.0);
    CHECK(kt_stats(c).reuses == reuses_before);
    CHECK(((const double *)exp_dl->dl_tensor.data)[0] == 3.0); /* exported buffer untouched! */
    CHECK(kt_tensor_get_f64(c, to2, idx5) == 7.0);
    exp_dl->deleter(exp_dl);
    kt_drop(c, &to2->h);

    /* Guard 4: stride-0 broadcast view (`bias + 2` bug prevented!) */
    double bias_data[4] = { 10.0, 20.0, 30.0, 40.0 };
    int64_t b1[2] = { 1, 4 };
    KtTensor *bias = kt_tensor_from_data(c, KT_DTYPE_F64, 2u, b1, bias_data, sizeof bias_data);
    KtTensor *bcast = kt_tensor_view_broadcast(c, bias, 2u, dims2);
    kt_drop(c, &bias->h); /* bcast now owns unique storage (rc == 1), ONLY Guard 4 & 5 block it! */
    CHECK(kt_unique(&bcast->h));
    CHECK(kt_storage_donatable(bcast->storage));
    CHECK(!kt_tensor_is_injective(bcast));
    CHECK(!kt_tensor_is_canonical(bcast));
    CHECK(!kt_tensor_can_reuse_inplace(c, bcast));
    reuses_before = kt_stats(c).reuses;
    KtTensor *bplus = kt_tensor_add_scalar(c, bcast, 2.0);
    CHECK(kt_stats(c).reuses == reuses_before);
    for (int64_t r = 0; r < 3; r++) {
        for (int64_t col = 0; col < 4; col++) {
            int64_t pos[2] = { r, col };
            CHECK(kt_tensor_get_f64(c, bplus, pos) == bias_data[col] + 2.0);
        }
    }
    kt_drop(c, &bplus->h);

    /* Guard 4b: overlapping sliding window -> !INJECTIVE -> never reuses */
    double seq[5] = { 1, 2, 3, 4, 5 };
    int64_t sdim[1] = { 5 };
    KtTensor *ts = kt_tensor_from_data(c, KT_DTYPE_F64, 1u, sdim, seq, sizeof seq);
    KtTensor *win = kt_tensor_window(c, ts, 0u, 3, 1); /* [3, 3] strides [1, 1] */
    kt_drop(c, &ts->h);
    CHECK(kt_unique(&win->h) && kt_storage_donatable(win->storage));
    CHECK(!kt_tensor_is_injective(win));
    CHECK(!kt_tensor_can_reuse_inplace(c, win));
    KtTensor *win2 = kt_tensor_add_scalar(c, win, 10.0);
    int64_t wp[2] = { 1, 0 };
    CHECK(kt_tensor_get_f64(c, win2, wp) == 12.0); /* NOT 22.0! */
    kt_drop(c, &win2->h);

    /* Guard 5: non-canonical transpose & slice views -> injective but !canonical -> never reuses */
    KtTensor *tr = kt_tensor_view_transpose(c, t, 0u, 1u);
    int64_t sl_lo[2] = { 0, 1 }, sl_hi[2] = { 2, 3 };
    KtTensor *sl = kt_tensor_view_slice(c, t, sl_lo, sl_hi, NULL);
    kt_drop(c, &t->h);
    CHECK(kt_tensor_is_injective(tr) && !kt_tensor_is_canonical(tr));
    CHECK(kt_tensor_is_injective(sl) && !kt_tensor_is_canonical(sl));
    CHECK(!kt_tensor_can_reuse_inplace(c, tr));
    CHECK(!kt_tensor_can_reuse_inplace(c, sl));
    kt_drop(c, &sl->h);
    /* Even once tr is the sole owner of its storage (rc == 1), Guard 5 blocks in-place reuse! */
    CHECK(kt_unique(&tr->h) && kt_storage_donatable(tr->storage));
    CHECK(!kt_tensor_can_reuse_inplace(c, tr));
    reuses_before = kt_stats(c).reuses;
    KtTensor *tr2 = kt_tensor_neg(c, tr);
    CHECK(kt_stats(c).reuses == reuses_before);
    CHECK(kt_tensor_is_canonical(tr2));
    kt_drop(c, &tr2->h);

    /* Guard 6: a[i,j] + a[j,i] (a + transpose(a)) does NOT clobber in place */
    double sq_data[9] = { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    int64_t sq_d[2] = { 3, 3 };
    KtTensor *sq = kt_tensor_from_data(c, KT_DTYPE_F64, 2u, sq_d, sq_data, sizeof sq_data);
    KtTensor *sq_t = kt_tensor_view_transpose(c, sq, 0u, 1u);
    KtTensor *sym = kt_tensor_add(c, sq, sq_t); /* consumes both */
    for (int64_t i = 0; i < 3; i++) {
        for (int64_t j = 0; j < 3; j++) {
            int64_t pos[2] = { i, j };
            CHECK(kt_tensor_get_f64(c, sym, pos) == sq_data[i * 3 + j] + sq_data[j * 3 + i]);
        }
    }
    kt_drop(c, &sym->h);

    /* Binary RHS reuse with non-commutative sub: [1, 4] - [3, 4] reuses RHS with 0 allocs! */
    KtTensor *lhs = kt_tensor_from_data(c, KT_DTYPE_F64, 2u, b1, bias_data, sizeof bias_data);
    KtTensor *rhs = kt_tensor_from_data(c, KT_DTYPE_F64, 2u, dims2, init, sizeof init);
    void *rhs_ptr = rhs->storage->data;
    allocs_before = kt_stats(c).allocations;
    reuses_before = kt_stats(c).reuses;
    KtTensor *diff = kt_tensor_sub(c, lhs, rhs);
    CHECK(kt_stats(c).allocations == allocs_before);
    CHECK(kt_stats(c).reuses == reuses_before + 1u);
    CHECK(diff->storage->data == rhs_ptr);
    CHECK(kt_tensor_get_f64(c, diff, p00) == 10.0 - 1.0);
    CHECK(kt_tensor_get_f64(c, diff, p23) == 40.0 - 12.0);
    kt_drop(c, &diff->h);

    check_no_leaks(c);
    puts("PASS 2: 6-guard Perceus FBIP reuse (0-alloc inline/outline + all 6 guards enforced)");
}

/* =========================================================================
 * 3. Strict Deterministic Reductions (-0.0, Order) & Law Zero Eq/Cmp
 * ========================================================================= */

static void test_strict_reductions_and_law_zero(KtCtx *c) {
    /* Empty sum -> +0.0 */
    int64_t d0[1] = { 0 };
    KtTensor *empty = kt_tensor_zeros(c, KT_DTYPE_F64, 1u, d0);
    double s0 = kt_tensor_sum_strict_f64(c, empty);
    CHECK(s0 == 0.0 && signbit(s0) == 0);
    double mv = 123.0; int64_t mi = 99;
    CHECK(kt_tensor_max_opt(c, empty, &mv) == 0 && mv == 123.0);
    CHECK(kt_tensor_argmax_opt(c, empty, &mi) == 0 && mi == 99);
    CHECK(kt_tensor_min_opt(c, empty, &mv) == 0);
    CHECK(kt_tensor_argmin_opt(c, empty, &mi) == 0);
    kt_drop(c, &empty->h);

    /* sum([-0.0]) == -0.0 bit-exact; sum([-0.0, +0.0]) == +0.0 */
    double neg0[1] = { -0.0 };
    double neg0_pos0[2] = { -0.0, +0.0 };
    double neg0_neg0[2] = { -0.0, -0.0 };
    int64_t d1[1] = { 1 }, d2[1] = { 2 };
    KtTensor *tn1 = kt_tensor_from_data(c, KT_DTYPE_F64, 1u, d1, neg0, sizeof neg0);
    KtTensor *tnp = kt_tensor_from_data(c, KT_DTYPE_F64, 1u, d2, neg0_pos0, sizeof neg0_pos0);
    KtTensor *tnn = kt_tensor_from_data(c, KT_DTYPE_F64, 1u, d2, neg0_neg0, sizeof neg0_neg0);
    double sn1 = kt_tensor_sum_strict_f64(c, tn1);
    double snp = kt_tensor_sum_strict_f64(c, tnp);
    double snn = kt_tensor_sum_strict_f64(c, tnn);
    CHECK(f64_bits(sn1) == UINT64_C(0x8000000000000000));
    CHECK(f64_bits(snp) == UINT64_C(0x0000000000000000));
    CHECK(f64_bits(snn) == UINT64_C(0x8000000000000000));
    kt_drop(c, &tnn->h); kt_drop(c, &tnp->h); kt_drop(c, &tn1->h);

    /* Non-associative strict left-to-right F64 & F32 order */
    double ord_a[3] = { 1e16, 1.0, -1e16 };
    double ord_b[3] = { 1e16, -1e16, 1.0 };
    double ord_c[4] = { 1e16, 1.0, 1.0, -1e16 };
    double ord_d[4] = { 1.0, 1.0, 1e16, -1e16 };
    int64_t d3[1] = { 3 }, d4[1] = { 4 };
    KtTensor *ta = kt_tensor_from_data(c, KT_DTYPE_F64, 1u, d3, ord_a, sizeof ord_a);
    KtTensor *tb = kt_tensor_from_data(c, KT_DTYPE_F64, 1u, d3, ord_b, sizeof ord_b);
    KtTensor *tc = kt_tensor_from_data(c, KT_DTYPE_F64, 1u, d4, ord_c, sizeof ord_c);
    KtTensor *td = kt_tensor_from_data(c, KT_DTYPE_F64, 1u, d4, ord_d, sizeof ord_d);
    CHECK(kt_tensor_sum_strict_f64(c, ta) == 0.0);
    CHECK(kt_tensor_sum_strict_f64(c, tb) == 1.0);
    CHECK(kt_tensor_sum_strict_f64(c, tc) == 0.0);
    CHECK(kt_tensor_sum_strict_f64(c, td) == 2.0);
    kt_drop(c, &td->h); kt_drop(c, &tc->h); kt_drop(c, &tb->h); kt_drop(c, &ta->h);

    float f32_n0[1] = { -0.0f };
    float f32_a[3] = { 1e8f, 1.0f, -1e8f };
    float f32_b[3] = { 1e8f, -1e8f, 1.0f };
    KtTensor *tf0 = kt_tensor_from_data(c, KT_DTYPE_F32, 1u, d1, f32_n0, sizeof f32_n0);
    KtTensor *tfa = kt_tensor_from_data(c, KT_DTYPE_F32, 1u, d3, f32_a, sizeof f32_a);
    KtTensor *tfb = kt_tensor_from_data(c, KT_DTYPE_F32, 1u, d3, f32_b, sizeof f32_b);
    CHECK(f32_bits(kt_tensor_sum_strict_f32(c, tf0)) == UINT32_C(0x80000000));
    CHECK(kt_tensor_sum_strict_f32(c, tfa) == 0.0f);
    CHECK(kt_tensor_sum_strict_f32(c, tfb) == 1.0f);
    kt_drop(c, &tfb->h); kt_drop(c, &tfa->h); kt_drop(c, &tf0->h);

    /* sum_axis_strict & extrema (including large I64 > 2^53) */
    double mat[6] = { -0.0, -0.0, 2.0, 5.0, 1.0, 5.0 };
    int64_t d23[2] = { 2, 3 };
    KtTensor *tm = kt_tensor_from_data(c, KT_DTYPE_F64, 2u, d23, mat, sizeof mat);
    KtTensor *s_ax0 = kt_tensor_sum_axis_strict(c, tm, 0u, 0);
    KtTensor *s_ax1 = kt_tensor_sum_axis_strict(c, tm, 1u, 1);
    int64_t idx0[1] = { 0 }, idx1[1] = { 1 }, idx2[1] = { 2 };
    CHECK(kt_tensor_get_f64(c, s_ax0, idx0) == 5.0);
    CHECK(kt_tensor_get_f64(c, s_ax0, idx1) == 1.0);
    CHECK(kt_tensor_get_f64(c, s_ax0, idx2) == 7.0);
    CHECK(kt_tensor_ndim(s_ax1) == 2u && kt_tensor_dims(s_ax1)[0] == 2 && kt_tensor_dims(s_ax1)[1] == 1);
    int64_t r0[2] = { 0, 0 }, r1[2] = { 1, 0 };
    CHECK(kt_tensor_get_f64(c, s_ax1, r0) == 2.0);
    CHECK(kt_tensor_get_f64(c, s_ax1, r1) == 11.0);
    CHECK(kt_tensor_max_opt(c, tm, &mv) == 1 && mv == 5.0);
    CHECK(kt_tensor_argmax_opt(c, tm, &mi) == 1 && mi == 3); /* first occurrence of 5.0 */
    CHECK(kt_tensor_min_opt(c, tm, &mv) == 1 && mv == 0.0);
    kt_drop(c, &s_ax1->h); kt_drop(c, &s_ax0->h); kt_drop(c, &tm->h);

    int64_t big_i64[3] = { (INT64_C(1) << 54) + 1, (INT64_C(1) << 54) + 2, (INT64_C(1) << 54) };
    KtTensor *ti = kt_tensor_from_data(c, KT_DTYPE_I64, 1u, d3, big_i64, sizeof big_i64);
    CHECK(kt_tensor_argmax_opt(c, ti, &mi) == 1 && mi == 1);
    CHECK(kt_tensor_argmin_opt(c, ti, &mi) == 1 && mi == 2);
    kt_drop(c, &ti->h);

    /* Law Zero eq & cmp: -0.0 == 0.0, NaN == NaN, NaN sorts after +Inf */
    double nan1 = f64_from_bits(UINT64_C(0x7FF8000000000001));
    double nan2 = f64_from_bits(UINT64_C(0xFFF8000000000007));
    double lz_a[3] = { -0.0, INFINITY, nan1 };
    double lz_b[3] = { +0.0, INFINITY, nan2 };
    double lz_c[3] = { +0.0, INFINITY, INFINITY };
    KtTensor *la = kt_tensor_from_data(c, KT_DTYPE_F64, 1u, d3, lz_a, sizeof lz_a);
    KtTensor *lb = kt_tensor_from_data(c, KT_DTYPE_F64, 1u, d3, lz_b, sizeof lz_b);
    KtTensor *lc = kt_tensor_from_data(c, KT_DTYPE_F64, 1u, d3, lz_c, sizeof lz_c);
    CHECK(kt_tensor_eq(la, lb) == 1);
    CHECK(kt_tensor_cmp(la, lb) == 0);
    CHECK(kt_tensor_eq(la, lc) == 0);
    CHECK(kt_tensor_cmp(lc, la) < 0); /* +Inf < NaN */
    CHECK(kt_tensor_cmp(la, lc) > 0);
    kt_drop(c, &lc->h); kt_drop(c, &lb->h); kt_drop(c, &la->h);

    check_no_leaks(c);
    puts("PASS 3: Strict -0.0/order reductions, empty-safe extrema, Law Zero tensor eq/cmp");
}

/* =========================================================================
 * 4. Contractions (Matmul/BMM/Dot/Contract, Size-0, Accelerate vs Ref)
 * ========================================================================= */

static void run_matmul_suite(KtCtx *c, KtNumBackend be) {
    kt_tensor_set_backend(be);
    /* Size-0 guards: 0x4 @ 4x3, 3x0 @ 0x2, 3x4 @ 4x0, 0x0 @ 0x0 */
    const int64_t cases[4][3] = { {0, 4, 3}, {3, 0, 2}, {3, 4, 0}, {0, 0, 0} };
    for (int ci = 0; ci < 4; ci++) {
        int64_t da[2] = { cases[ci][0], cases[ci][1] };
        int64_t db[2] = { cases[ci][1], cases[ci][2] };
        KtTensor *a64 = kt_tensor_zeros(c, KT_DTYPE_F64, 2u, da);
        KtTensor *b64 = kt_tensor_zeros(c, KT_DTYPE_F64, 2u, db);
        KtTensor *c64 = kt_tensor_matmul(c, a64, b64);
        CHECK(kt_tensor_dims(c64)[0] == cases[ci][0] && kt_tensor_dims(c64)[1] == cases[ci][2]);
        for (int64_t i = 0; i < cases[ci][0]; i++) {
            for (int64_t j = 0; j < cases[ci][2]; j++) {
                int64_t p[2] = { i, j };
                CHECK(kt_tensor_get_f64(c, c64, p) == 0.0);
            }
        }
        kt_drop(c, &c64->h); kt_drop(c, &b64->h); kt_drop(c, &a64->h);

        KtTensor *a32 = kt_tensor_zeros(c, KT_DTYPE_F32, 2u, da);
        KtTensor *b32 = kt_tensor_zeros(c, KT_DTYPE_F32, 2u, db);
        KtTensor *c32 = kt_tensor_matmul(c, a32, b32);
        CHECK(kt_tensor_dims(c32)[0] == cases[ci][0] && kt_tensor_dims(c32)[1] == cases[ci][2]);
        kt_drop(c, &c32->h); kt_drop(c, &b32->h); kt_drop(c, &a32->h);
    }

    /* Non-trivial 73x81 @ 81x67 (> tile 64) */
    const int64_t M = 73, K = 81, N = 67;
    double *ad = malloc((size_t)(M * K) * sizeof(double));
    double *bd = malloc((size_t)(K * N) * sizeof(double));
    CHECK(ad && bd);
    for (int64_t i = 0; i < M * K; i++) ad[i] = sin((double)(i + 1) * 0.13);
    for (int64_t i = 0; i < K * N; i++) bd[i] = cos((double)(i + 1) * 0.07);
    int64_t da[2] = { M, K }, db[2] = { K, N };
    KtTensor *a = kt_tensor_from_data(c, KT_DTYPE_F64, 2u, da, ad, (size_t)(M * K) * sizeof(double));
    KtTensor *b = kt_tensor_from_data(c, KT_DTYPE_F64, 2u, db, bd, (size_t)(K * N) * sizeof(double));
    KtTensor *out = kt_tensor_matmul(c, a, b);
    for (int64_t i = 0; i < M; i += 7) {
        for (int64_t j = 0; j < N; j += 11) {
            double ref = 0.0;
            for (int64_t k = 0; k < K; k++) ref += ad[i * K + k] * bd[k * N + j];
            int64_t p[2] = { i, j };
            CHECK(fabs(kt_tensor_get_f64(c, out, p) - ref) < 1e-10);
        }
    }
    /* F32, BF16, F16 */
    KtTensor *af32 = kt_tensor_cast(c, a, KT_DTYPE_F32);
    KtTensor *bf32 = kt_tensor_cast(c, b, KT_DTYPE_F32);
    KtTensor *cf32 = kt_tensor_matmul(c, af32, bf32);
    int64_t p57[2] = { 5, 7 };
    CHECK(fabs(kt_tensor_get_f64(c, cf32, p57) - kt_tensor_get_f64(c, out, p57)) < 1e-4);
    kt_drop(c, &cf32->h); kt_drop(c, &bf32->h); kt_drop(c, &af32->h);
    kt_drop(c, &out->h); kt_drop(c, &b->h); kt_drop(c, &a->h);
    free(bd); free(ad);
}

static void test_contractions(KtCtx *c) {
    run_matmul_suite(c, KT_BACKEND_REFERENCE);
    if (kt_tensor_default_backend() != KT_BACKEND_REFERENCE) {
        run_matmul_suite(c, kt_tensor_default_backend());
    }
    kt_tensor_set_backend(kt_tensor_default_backend());

    /* Compare Reference vs Accelerate directly on 35x41 @ 41x29 */
    int64_t da[2] = { 35, 41 }, db[2] = { 41, 29 };
    double ad[35 * 41], bd[41 * 29];
    for (int i = 0; i < 35 * 41; i++) ad[i] = (double)((i * 17) % 23 - 11) * 0.25;
    for (int i = 0; i < 41 * 29; i++) bd[i] = (double)((i * 13) % 19 - 9) * 0.25;
    KtTensor *a = kt_tensor_from_data(c, KT_DTYPE_F64, 2u, da, ad, sizeof ad);
    KtTensor *b = kt_tensor_from_data(c, KT_DTYPE_F64, 2u, db, bd, sizeof bd);
    kt_tensor_set_backend(KT_BACKEND_REFERENCE);
    KtTensor *c_ref = kt_tensor_matmul(c, a, b);
    kt_tensor_set_backend(kt_tensor_default_backend());
    KtTensor *c_def = kt_tensor_matmul(c, a, b);
    for (int64_t i = 0; i < 35; i++) {
        for (int64_t j = 0; j < 29; j++) {
            int64_t p[2] = { i, j };
            CHECK(fabs(kt_tensor_get_f64(c, c_ref, p) - kt_tensor_get_f64(c, c_def, p)) < 1e-11);
        }
    }
    kt_drop(c, &c_def->h); kt_drop(c, &c_ref->h); kt_drop(c, &b->h); kt_drop(c, &a->h);

    /* BMM with broadcasted 4D batch [2, 1, 3, 4] @ [1, 3, 4, 2] -> [2, 3, 3, 2] */
    int64_t ba_d[4] = { 2, 1, 3, 4 }, bb_d[4] = { 1, 3, 4, 2 };
    double ba_v[24], bb_v[24];
    for (int i = 0; i < 24; i++) { ba_v[i] = (double)(i + 1); bb_v[i] = (double)(i % 5 - 2); }
    KtTensor *ba = kt_tensor_from_data(c, KT_DTYPE_F64, 4u, ba_d, ba_v, sizeof ba_v);
    KtTensor *bb = kt_tensor_from_data(c, KT_DTYPE_F64, 4u, bb_d, bb_v, sizeof bb_v);
    KtTensor *bc = kt_tensor_bmm(c, ba, bb);
    CHECK(kt_tensor_ndim(bc) == 4u && kt_tensor_dims(bc)[0] == 2 && kt_tensor_dims(bc)[1] == 3 &&
          kt_tensor_dims(bc)[2] == 3 && kt_tensor_dims(bc)[3] == 2);
    for (int64_t b0 = 0; b0 < 2; b0++) {
        for (int64_t b1 = 0; b1 < 3; b1++) {
            for (int64_t i = 0; i < 3; i++) {
                for (int64_t j = 0; j < 2; j++) {
                    double ref = 0.0;
                    for (int64_t k = 0; k < 4; k++) {
                        int64_t pa[4] = { b0, 0, i, k }, pb[4] = { 0, b1, k, j };
                        ref += kt_tensor_get_f64(c, ba, pa) * kt_tensor_get_f64(c, bb, pb);
                    }
                    int64_t pc[4] = { b0, b1, i, j };
                    CHECK(fabs(kt_tensor_get_f64(c, bc, pc) - ref) < 1e-11);
                }
            }
        }
    }
    kt_drop(c, &bc->h); kt_drop(c, &bb->h); kt_drop(c, &ba->h);

    /* 1D dot & general tensor contract */
    int64_t v4[1] = { 4 };
    double u1[4] = { 1, 2, 3, 4 }, u2[4] = { 5, -1, 2, 0.5 };
    KtTensor *tu1 = kt_tensor_from_data(c, KT_DTYPE_F64, 1u, v4, u1, sizeof u1);
    KtTensor *tu2 = kt_tensor_from_data(c, KT_DTYPE_F64, 1u, v4, u2, sizeof u2);
    KtTensor *tdot = kt_tensor_dot(c, tu1, tu2);
    CHECK(kt_tensor_ndim(tdot) == 0u && kt_tensor_get_f64(c, tdot, NULL) == 11.0);
    kt_drop(c, &tdot->h); kt_drop(c, &tu2->h); kt_drop(c, &tu1->h);

    int64_t ca_d[3] = { 2, 3, 4 }, cb_d[3] = { 4, 3, 5 };
    double ca_v[24], cb_v[60];
    for (int i = 0; i < 24; i++) ca_v[i] = (double)(i + 1) * 0.5;
    for (int i = 0; i < 60; i++) cb_v[i] = (double)(i % 7 - 3) * 0.25;
    KtTensor *tca = kt_tensor_from_data(c, KT_DTYPE_F64, 3u, ca_d, ca_v, sizeof ca_v);
    KtTensor *tcb = kt_tensor_from_data(c, KT_DTYPE_F64, 3u, cb_d, cb_v, sizeof cb_v);
    uint32_t ax_a[2] = { 1u, 2u }, ax_b[2] = { 1u, 0u }; /* contract (3,4) with (3,4) -> [2, 5] */
    KtTensor *tcc = kt_tensor_contract(c, tca, tcb, 2u, ax_a, ax_b);
    CHECK(kt_tensor_ndim(tcc) == 2u && kt_tensor_dims(tcc)[0] == 2 && kt_tensor_dims(tcc)[1] == 5);
    for (int64_t i = 0; i < 2; i++) {
        for (int64_t l = 0; l < 5; l++) {
            double ref = 0.0;
            for (int64_t j = 0; j < 3; j++) {
                for (int64_t k = 0; k < 4; k++) {
                    int64_t pa[3] = { i, j, k }, pb[3] = { k, j, l };
                    ref += kt_tensor_get_f64(c, tca, pa) * kt_tensor_get_f64(c, tcb, pb);
                }
            }
            int64_t pc[2] = { i, l };
            CHECK(fabs(kt_tensor_get_f64(c, tcc, pc) - ref) < 1e-11);
        }
    }
    kt_drop(c, &tcc->h); kt_drop(c, &tcb->h); kt_drop(c, &tca->h);

    /* BF16 / F16 / I64 / I32 matmul */
    int64_t d22[2] = { 2, 2 };
    int64_t im1[4] = { 1, 2, 3, 4 }, im2[4] = { 5, 6, 7, 8 };
    KtTensor *ti1 = kt_tensor_from_data(c, KT_DTYPE_I64, 2u, d22, im1, sizeof im1);
    KtTensor *ti2 = kt_tensor_from_data(c, KT_DTYPE_I64, 2u, d22, im2, sizeof im2);
    KtTensor *tio = kt_tensor_matmul(c, ti1, ti2);
    int64_t p00[2] = { 0, 0 }, p11[2] = { 1, 1 };
    CHECK(kt_tensor_get_i64(c, tio, p00) == 19 && kt_tensor_get_i64(c, tio, p11) == 50);
    kt_drop(c, &tio->h); kt_drop(c, &ti2->h); kt_drop(c, &ti1->h);

    check_no_leaks(c);
    printf("PASS 4: Contractions (matmul/bmm/dot/contract, size-0 guards, backend=%d)\n",
           (int)kt_tensor_default_backend());
}

/* =========================================================================
 * 5. Conv2D + Finite-Diff Verified Grads + ML Ops (Gather/Scatter/Select/...)
 * ========================================================================= */

static double conv2d_loss(KtCtx *c, const KtTensor *in, const KtTensor *w, const KtTensor *b,
                          const KtTensor *gout, int64_t sh, int64_t sw, int64_t ph, int64_t pw) {
    KtTensor *y = kt_tensor_conv2d(c, in, w, b, sh, sw, ph, pw);
    kt_retain(c, &((KtTensor *)(uintptr_t)gout)->h);
    KtTensor *prod = kt_tensor_mul(c, y, (KtTensor *)(uintptr_t)gout);
    double loss = kt_tensor_sum_strict_f64(c, prod);
    kt_drop(c, &prod->h);
    return loss;
}

static void trap_gather_neg(KtCtx *c, void *arg) {
    (void)arg;
    double d[4] = { 1, 2, 3, 4 };
    int64_t sdim[1] = { 4 }, idim[1] = { 2 };
    int64_t idx[2] = { 0, -1 };
    KtTensor *s = kt_tensor_from_data(c, KT_DTYPE_F64, 1u, sdim, d, sizeof d);
    KtTensor *ix = kt_tensor_from_data(c, KT_DTYPE_I64, 1u, idim, idx, sizeof idx);
    (void)kt_tensor_gather(c, s, 0u, ix);
}

static void trap_gather_oob(KtCtx *c, void *arg) {
    (void)arg;
    double d[4] = { 1, 2, 3, 4 };
    int64_t sdim[1] = { 4 }, idim[1] = { 2 };
    int64_t idx[2] = { 1, 4 }; /* == dim */
    KtTensor *s = kt_tensor_from_data(c, KT_DTYPE_F64, 1u, sdim, d, sizeof d);
    KtTensor *ix = kt_tensor_from_data(c, KT_DTYPE_I64, 1u, idim, idx, sizeof idx);
    (void)kt_tensor_gather(c, s, 0u, ix);
}

static void test_conv2d_and_ml_ops(KtCtx *c) {
    /* Conv2D forward vs direct 7-loop + grad_input/grad_weight vs central finite differences */
    const int64_t N = 2, C_in = 2, H = 4, W = 5;
    const int64_t C_out = 3, KH = 3, KW = 2;
    const int64_t sh = 2, sw = 1, ph = 1, pw = 1;
    const int64_t in_shape[4] = { N, C_in, H, W };
    const int64_t w_shape[4] = { C_out, C_in, KH, KW };
    const int64_t b_shape[1] = { C_out };
    double in_v[2 * 2 * 4 * 5], w_v[3 * 2 * 3 * 2], b_v[3] = { 0.1, -0.2, 0.3 };
    for (int i = 0; i < 80; i++) in_v[i] = sin((double)(i + 1) * 0.3);
    for (int i = 0; i < 36; i++) w_v[i] = cos((double)(i + 1) * 0.2);

    KtTensor *tin = kt_tensor_from_data(c, KT_DTYPE_F64, 4u, in_shape, in_v, sizeof in_v);
    KtTensor *tw = kt_tensor_from_data(c, KT_DTYPE_F64, 4u, w_shape, w_v, sizeof w_v);
    KtTensor *tb = kt_tensor_from_data(c, KT_DTYPE_F64, 1u, b_shape, b_v, sizeof b_v);
    KtTensor *ty = kt_tensor_conv2d(c, tin, tw, tb, sh, sw, ph, pw);
    int64_t H_out = (H + 2 * ph - KH) / sh + 1; /* 2 */
    int64_t W_out = (W + 2 * pw - KW) / sw + 1; /* 6 */
    CHECK(kt_tensor_dims(ty)[0] == N && kt_tensor_dims(ty)[1] == C_out &&
          kt_tensor_dims(ty)[2] == H_out && kt_tensor_dims(ty)[3] == W_out);

    /* Direct 7-loop verification */
    for (int64_t n = 0; n < N; n++) {
        for (int64_t co = 0; co < C_out; co++) {
            for (int64_t oh = 0; oh < H_out; oh++) {
                for (int64_t ow = 0; ow < W_out; ow++) {
                    double ref = b_v[co];
                    for (int64_t ci = 0; ci < C_in; ci++) {
                        for (int64_t kh = 0; kh < KH; kh++) {
                            for (int64_t kw = 0; kw < KW; kw++) {
                                int64_t ih = oh * sh - ph + kh;
                                int64_t iw = ow * sw - pw + kw;
                                if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                                    int64_t pi[4] = { n, ci, ih, iw };
                                    int64_t pw_i[4] = { co, ci, kh, kw };
                                    ref += kt_tensor_get_f64(c, tin, pi) * kt_tensor_get_f64(c, tw, pw_i);
                                }
                            }
                        }
                    }
                    int64_t py[4] = { n, co, oh, ow };
                    CHECK(fabs(kt_tensor_get_f64(c, ty, py) - ref) < 1e-11);
                }
            }
        }
    }

    /* Finite-difference gradient verification for EVERY element of grad_input & grad_weight */
    int64_t go_shape[4] = { N, C_out, H_out, W_out };
    double go_v[2 * 3 * 2 * 6];
    for (int i = 0; i < 72; i++) go_v[i] = sin((double)(i + 3) * 0.41);
    KtTensor *tgo = kt_tensor_from_data(c, KT_DTYPE_F64, 4u, go_shape, go_v, sizeof go_v);
    KtTensor *gin = kt_tensor_conv2d_grad_input(c, tgo, tw, in_shape, sh, sw, ph, pw);
    KtTensor *gw = kt_tensor_conv2d_grad_weight(c, tin, tgo, w_shape, sh, sw, ph, pw);

    const double eps = 1e-6;
    const double *gin_p = (const double *)gin->storage->data;
    for (int i = 0; i < 80; i++) {
        double orig = in_v[i];
        in_v[i] = orig + eps;
        KtTensor *tp = kt_tensor_from_data(c, KT_DTYPE_F64, 4u, in_shape, in_v, sizeof in_v);
        double lp = conv2d_loss(c, tp, tw, tb, tgo, sh, sw, ph, pw);
        kt_drop(c, &tp->h);
        in_v[i] = orig - eps;
        KtTensor *tm = kt_tensor_from_data(c, KT_DTYPE_F64, 4u, in_shape, in_v, sizeof in_v);
        double lm = conv2d_loss(c, tm, tw, tb, tgo, sh, sw, ph, pw);
        kt_drop(c, &tm->h);
        in_v[i] = orig;
        double fd = (lp - lm) / (2.0 * eps);
        CHECK(fabs(gin_p[i] - fd) < 1e-6);
    }
    const double *gw_p = (const double *)gw->storage->data;
    for (int i = 0; i < 36; i++) {
        double orig = w_v[i];
        w_v[i] = orig + eps;
        KtTensor *tp = kt_tensor_from_data(c, KT_DTYPE_F64, 4u, w_shape, w_v, sizeof w_v);
        double lp = conv2d_loss(c, tin, tp, tb, tgo, sh, sw, ph, pw);
        kt_drop(c, &tp->h);
        w_v[i] = orig - eps;
        KtTensor *tm = kt_tensor_from_data(c, KT_DTYPE_F64, 4u, w_shape, w_v, sizeof w_v);
        double lm = conv2d_loss(c, tin, tm, tb, tgo, sh, sw, ph, pw);
        kt_drop(c, &tm->h);
        w_v[i] = orig;
        double fd = (lp - lm) / (2.0 * eps);
        CHECK(fabs(gw_p[i] - fd) < 1e-6);
    }
    kt_drop(c, &gw->h); kt_drop(c, &gin->h); kt_drop(c, &tgo->h);
    kt_drop(c, &ty->h); kt_drop(c, &tb->h); kt_drop(c, &tw->h); kt_drop(c, &tin->h);

    /* Gather (valid + OOB trap) & scatter_add (deterministic accumulation + adjoint identity) */
    double emb_v[15];
    for (int i = 0; i < 15; i++) emb_v[i] = (double)(i + 1);
    int64_t emb_d[2] = { 5, 3 };
    int64_t tok_d[2] = { 2, 3 };
    int64_t tok_v[6] = { 2, 0, 2, 4, 2, 1 }; /* repeated index 2! */
    KtTensor *emb = kt_tensor_from_data(c, KT_DTYPE_F64, 2u, emb_d, emb_v, sizeof emb_v);
    KtTensor *tok = kt_tensor_from_data(c, KT_DTYPE_I64, 2u, tok_d, tok_v, sizeof tok_v);
    KtTensor *g = kt_tensor_gather(c, emb, 0u, tok);
    CHECK(kt_tensor_ndim(g) == 3u && kt_tensor_dims(g)[0] == 2 &&
          kt_tensor_dims(g)[1] == 3 && kt_tensor_dims(g)[2] == 3);
    int64_t gp0[3] = { 0, 0, 1 };
    CHECK(kt_tensor_get_f64(c, g, gp0) == 8.0); /* row 2, col 1 */

    int64_t upd_d[3] = { 2, 3, 3 };
    double upd_v[18];
    for (int i = 0; i < 18; i++) upd_v[i] = (double)(i + 1) * 0.5;
    KtTensor *upd = kt_tensor_from_data(c, KT_DTYPE_F64, 3u, upd_d, upd_v, sizeof upd_v);
    KtTensor *zbase = kt_tensor_zeros(c, KT_DTYPE_F64, 2u, emb_d);
    KtTensor *sc = kt_tensor_scatter_add(c, zbase, 0u, tok, upd);
    /* Verify zbase was NOT mutated */
    int64_t p20[2] = { 2, 0 };
    CHECK(kt_tensor_get_f64(c, zbase, p20) == 0.0);
    /* Adjoint identity: <gather(emb, 0, tok), upd> == <emb, scatter_add(0, 0, tok, upd)> */
    kt_retain(c, &g->h); kt_retain(c, &upd->h);
    KtTensor *lhs_m = kt_tensor_mul(c, g, upd);
    kt_retain(c, &emb->h); kt_retain(c, &sc->h);
    KtTensor *rhs_m = kt_tensor_mul(c, emb, sc);
    CHECK(fabs(kt_tensor_sum_strict_f64(c, lhs_m) - kt_tensor_sum_strict_f64(c, rhs_m)) < 1e-11);
    kt_drop(c, &rhs_m->h); kt_drop(c, &lhs_m->h);
    kt_drop(c, &sc->h); kt_drop(c, &zbase->h); kt_drop(c, &upd->h);
    kt_drop(c, &g->h); kt_drop(c, &tok->h); kt_drop(c, &emb->h);

    expect_trap(trap_gather_neg, NULL, KT_ERR_BOUNDS);
    expect_trap(trap_gather_oob, NULL, KT_ERR_BOUNDS);

    /* Concatenate */
    int64_t d22[2] = { 2, 2 }, d23[2] = { 2, 3 };
    KtTensor *c1 = kt_tensor_full_f64(c, KT_DTYPE_F64, 2u, d22, 1.0);
    KtTensor *c2 = kt_tensor_full_f64(c, KT_DTYPE_F64, 2u, d23, 2.0);
    const KtTensor *cat_list[2] = { c1, c2 };
    KtTensor *cat = kt_tensor_concatenate(c, cat_list, 2u, 1u);
    CHECK(kt_tensor_dims(cat)[0] == 2 && kt_tensor_dims(cat)[1] == 5);
    int64_t cp1[2] = { 1, 1 }, cp2[2] = { 1, 2 };
    CHECK(kt_tensor_get_f64(c, cat, cp1) == 1.0 && kt_tensor_get_f64(c, cat, cp2) == 2.0);
    kt_drop(c, &cat->h); kt_drop(c, &c2->h); kt_drop(c, &c1->h);

    /* Select: double-mask-safe with Inf/NaN in unselected branches + broadcasting */
    uint8_t cond_v[3] = { 1, 0, 1 };
    double sel_a[3] = { 4.0, INFINITY, -7.0 };
    double sel_b[3] = { NAN, 9.0, -INFINITY };
    int64_t d3[1] = { 3 };
    KtTensor *tcond = kt_tensor_from_data(c, KT_DTYPE_BOOL, 1u, d3, cond_v, sizeof cond_v);
    KtTensor *tsa = kt_tensor_from_data(c, KT_DTYPE_F64, 1u, d3, sel_a, sizeof sel_a);
    KtTensor *tsb = kt_tensor_from_data(c, KT_DTYPE_F64, 1u, d3, sel_b, sizeof sel_b);
    KtTensor *tsel = kt_tensor_select(c, tcond, tsa, tsb);
    int64_t i0[1] = { 0 }, i1[1] = { 1 }, i2[1] = { 2 };
    CHECK(kt_tensor_get_f64(c, tsel, i0) == 4.0);
    CHECK(kt_tensor_get_f64(c, tsel, i1) == 9.0);
    CHECK(kt_tensor_get_f64(c, tsel, i2) == -7.0);
    kt_drop(c, &tsel->h); kt_drop(c, &tsb->h); kt_drop(c, &tsa->h); kt_drop(c, &tcond->h);

    /* Broadcast / unbroadcast adjoint identity */
    int64_t sd[2] = { 1, 3 }, bd[3] = { 2, 4, 3 };
    double sv[3] = { 2.0, -3.0, 5.0 };
    double gv[24];
    for (int i = 0; i < 24; i++) gv[i] = (double)(i + 1) * 0.25;
    KtTensor *tx = kt_tensor_from_data(c, KT_DTYPE_F64, 2u, sd, sv, sizeof sv);
    KtTensor *txb = kt_tensor_view_broadcast(c, tx, 3u, bd);
    KtTensor *tg = kt_tensor_from_data(c, KT_DTYPE_F64, 3u, bd, gv, sizeof gv);
    KtTensor *tug = kt_tensor_unbroadcast(c, tg, 2u, sd);
    CHECK(kt_tensor_ndim(tug) == 2u && kt_tensor_dims(tug)[0] == 1 && kt_tensor_dims(tug)[1] == 3);
    kt_retain(c, &txb->h); kt_retain(c, &tg->h);
    KtTensor *m1 = kt_tensor_mul(c, txb, tg);
    kt_retain(c, &tx->h); kt_retain(c, &tug->h);
    KtTensor *m2 = kt_tensor_mul(c, tx, tug);
    CHECK(fabs(kt_tensor_sum_strict_f64(c, m1) - kt_tensor_sum_strict_f64(c, m2)) < 1e-11);
    kt_drop(c, &m2->h); kt_drop(c, &m1->h);
    kt_drop(c, &tug->h); kt_drop(c, &tg->h); kt_drop(c, &txb->h); kt_drop(c, &tx->h);

    /* Softmax stability on huge logits [1000, 1001, 1002] */
    double logits[6] = { 1000.0, 1001.0, 1002.0, -1000.0, -999.0, -998.0 };
    KtTensor *tl = kt_tensor_from_data(c, KT_DTYPE_F64, 2u, d23, logits, sizeof logits);
    KtTensor *tsm = kt_tensor_softmax(c, tl);
    for (int64_t r = 0; r < 2; r++) {
        double rsum = 0.0;
        for (int64_t j = 0; j < 3; j++) {
            int64_t pos[2] = { r, j };
            double v = kt_tensor_get_f64(c, tsm, pos);
            CHECK(isfinite(v) && v > 0.0 && v < 1.0);
            rsum += v;
        }
        CHECK(fabs(rsum - 1.0) < 1e-12);
    }
    int64_t p00[2] = { 0, 0 }, p10[2] = { 1, 0 };
    CHECK(fabs(kt_tensor_get_f64(c, tsm, p00) - kt_tensor_get_f64(c, tsm, p10)) < 1e-12);
    kt_drop(c, &tsm->h); kt_drop(c, &tl->h);

    /* LayerNorm mean=0, var=1, plus affine gamma/beta */
    double ln_in[6] = { 1.0, 2.0, 3.0, 10.0, 20.0, 30.0 };
    double gam_v[3] = { 2.0, 2.0, 2.0 }, bet_v[3] = { 1.0, 1.0, 1.0 };
    KtTensor *tln_x = kt_tensor_from_data(c, KT_DTYPE_F64, 2u, d23, ln_in, sizeof ln_in);
    KtTensor *tln0 = kt_tensor_layernorm(c, tln_x, NULL, NULL, 1e-12);
    for (int64_t r = 0; r < 2; r++) {
        double m = 0.0, v = 0.0;
        for (int64_t j = 0; j < 3; j++) {
            int64_t pos[2] = { r, j };
            m += kt_tensor_get_f64(c, tln0, pos);
        }
        m /= 3.0;
        for (int64_t j = 0; j < 3; j++) {
            int64_t pos[2] = { r, j };
            double d = kt_tensor_get_f64(c, tln0, pos) - m;
            v += d * d;
        }
        v /= 3.0;
        CHECK(fabs(m) < 1e-12 && fabs(v - 1.0) < 1e-9);
    }
    KtTensor *tgam = kt_tensor_from_data(c, KT_DTYPE_F64, 1u, d3, gam_v, sizeof gam_v);
    KtTensor *tbet = kt_tensor_from_data(c, KT_DTYPE_F64, 1u, d3, bet_v, sizeof bet_v);
    KtTensor *tln1 = kt_tensor_layernorm(c, tln_x, tgam, tbet, 1e-12);
    int64_t p01[2] = { 0, 1 };
    CHECK(fabs(kt_tensor_get_f64(c, tln1, p01) - 1.0) < 1e-12); /* centered elem 2.0 -> 0*2 + 1 = 1 */
    kt_drop(c, &tln1->h); kt_drop(c, &tbet->h); kt_drop(c, &tgam->h);
    kt_drop(c, &tln0->h); kt_drop(c, &tln_x->h);

    /* Reshape (zero-copy when canonical, materialized when transposed) & elementwise math */
    double ev[4] = { 1.0, 4.0, 9.0, 16.0 };
    int64_t d4[1] = { 4 };
    KtTensor *te = kt_tensor_from_data(c, KT_DTYPE_F64, 1u, d4, ev, sizeof ev);
    int64_t rsh[2] = { 2, -1 };
    KtTensor *trsh = kt_tensor_reshape(c, te, 2u, rsh);
    CHECK(trsh->storage == te->storage); /* canonical zero-copy reshape */
    CHECK(kt_tensor_dims(trsh)[0] == 2 && kt_tensor_dims(trsh)[1] == 2);
    KtTensor *trsh_t = kt_tensor_view_transpose(c, trsh, 0u, 1u);
    int64_t flat_rsh[1] = { -1 };
    KtTensor *trsh_mat = kt_tensor_reshape(c, trsh_t, 1u, flat_rsh);
    CHECK(trsh_mat->storage != te->storage); /* transposed materialized */
    CHECK(kt_tensor_get_f64(c, trsh_mat, i1) == 9.0);
    kt_drop(c, &trsh_mat->h); kt_drop(c, &trsh_t->h); kt_drop(c, &trsh->h);
    te = kt_tensor_sqrt(c, te);
    CHECK(kt_tensor_get_f64(c, te, i2) == 3.0);
    te = kt_tensor_exp(c, te);
    te = kt_tensor_log(c, te);
    CHECK(fabs(kt_tensor_get_f64(c, te, i2) - 3.0) < 1e-12);
    /* Negative-step slice & trig/tanh/pow/relu + BF16/F16 conv2d/softmax/layernorm */
    int64_t rlo[1] = { 3 }, rhi[1] = { -1 }, rst[1] = { -2 };
    KtTensor *rsl = kt_tensor_view_slice(c, te, rlo, rhi, rst);
    CHECK(kt_tensor_dims(rsl)[0] == 2 && fabs(kt_tensor_get_f64(c, rsl, i0) - 4.0) < 1e-12 &&
          fabs(kt_tensor_get_f64(c, rsl, i1) - 2.0) < 1e-12);
    kt_drop(c, &rsl->h);
    te = kt_tensor_tanh(c, te);
    te = kt_tensor_sin(c, te);
    te = kt_tensor_cos(c, te);
    te = kt_tensor_relu(c, te);
    KtTensor *two = kt_tensor_full_f64(c, KT_DTYPE_F64, 1u, d4, 2.0);
    te = kt_tensor_pow(c, te, two);
    CHECK(kt_tensor_get_f64(c, te, i0) >= 0.0);
    kt_drop(c, &te->h);

    /* F32 / BF16 / F16 softmax, layernorm, conv2d smoke */
    const uint16_t low_floats[3] = { KT_DTYPE_F32, KT_DTYPE_BF16, KT_DTYPE_F16 };
    for (int fi = 0; fi < 3; fi++) {
        uint16_t dt = low_floats[fi];
        KtTensor *x = kt_tensor_full_f64(c, dt, 2u, d23, 1.5);
        KtTensor *sm = kt_tensor_softmax(c, x);
        KtTensor *ln = kt_tensor_layernorm(c, x, NULL, NULL, 1e-5);
        CHECK(fabs(kt_tensor_get_f64(c, sm, p00) - (1.0 / 3.0)) < 0.02);
        CHECK(fabs(kt_tensor_get_f64(c, ln, p00)) < 1e-3);
        int64_t c_in[4] = { 1, 1, 3, 3 }, c_w[4] = { 1, 1, 2, 2 };
        KtTensor *ci = kt_tensor_full_f64(c, dt, 4u, c_in, 1.0);
        KtTensor *cw = kt_tensor_full_f64(c, dt, 4u, c_w, 0.5);
        KtTensor *cy = kt_tensor_conv2d(c, ci, cw, NULL, 1, 1, 0, 0);
        int64_t zp[4] = { 0, 0, 0, 0 };
        CHECK(fabs(kt_tensor_get_f64(c, cy, zp) - 2.0) < 0.05);
        kt_drop(c, &cy->h); kt_drop(c, &cw->h); kt_drop(c, &ci->h);
        kt_drop(c, &ln->h); kt_drop(c, &sm->h); kt_drop(c, &x->h);
    }

    check_no_leaks(c);
    puts("PASS 5: Conv2D (+ finite-diff grads), gather/scatter_add, concat, select, softmax, layernorm");
}

/* =========================================================================
 * 6. DLPack v1.0 Copy-Import, Validation/Deleter & Cross-Thread TSan Export
 * ========================================================================= */

typedef struct {
    _Atomic int deleter_calls;
} FakeDlCtx;

static void fake_dl_deleter(DLManagedTensor *self) {
    FakeDlCtx *fc = (FakeDlCtx *)self->manager_ctx;
    atomic_fetch_add_explicit(&fc->deleter_calls, 1, memory_order_acq_rel);
}

typedef struct {
    DLManagedTensor *dlm;
} DlTrapArg;

static void trap_dl_oom(KtCtx *c, void *arg) {
    DlTrapArg *a = (DlTrapArg *)arg;
    /* Allow kt_resource_reserve (1 alloc), fail on storage allocation! */
    kt_fail_after(c, 1);
    (void)kt_tensor_from_dlpack_copy(c, a->dlm, 1);
}

typedef struct {
    DLManagedTensor *dlm;
    size_t len;
    double expected;
} ConcOutlineArg;

static void *conc_outline_reader(void *arg) {
    ConcOutlineArg *a = (ConcOutlineArg *)arg;
    const double *p = (const double *)a->dlm->dl_tensor.data;
    for (int iter = 0; iter < 50; iter++) {
        for (size_t i = 0; i < a->len; i += 17) {
            CHECK(p[i] == a->expected);
        }
    }
    a->dlm->deleter(a->dlm);
    return NULL;
}

static void trap_dl_invalid(KtCtx *c, void *arg) {
    DlTrapArg *a = (DlTrapArg *)arg;
    (void)kt_tensor_from_dlpack_copy(c, a->dlm, 1);
}

typedef struct {
    DLManagedTensor **capsules;
    size_t start;
    size_t count;
    const double *expected_first;
    const size_t *expected_len;
} DlWorkerArg;

static void *dlpack_consumer_thread(void *arg) {
    DlWorkerArg *w = (DlWorkerArg *)arg;
    for (size_t i = w->start; i < w->start + w->count; i++) {
        DLManagedTensor *dlm = w->capsules[i];
        CHECK(dlm != NULL);
        CHECK(dlm->dl_tensor.device.device_type == kDLCPU);
        CHECK(dlm->dl_tensor.byte_offset == 0u);
        size_t len = w->expected_len[i];
        double exp0 = w->expected_first[i];
        if (dlm->dl_tensor.dtype.code == kDLFloat && dlm->dl_tensor.dtype.bits == 64u) {
            const double *p = (const double *)dlm->dl_tensor.data;
            double sum = 0.0;
            for (size_t k = 0; k < len; k++) sum += p[k];
            CHECK(fabs(p[0] - exp0) < 1e-12);
            CHECK(isfinite(sum));
        } else if (dlm->dl_tensor.dtype.code == kDLFloat && dlm->dl_tensor.dtype.bits == 32u) {
            const float *p = (const float *)dlm->dl_tensor.data;
            CHECK(fabs((double)p[0] - exp0) < 1e-5);
        } else if (dlm->dl_tensor.dtype.code == kDLBfloat && dlm->dl_tensor.dtype.bits == 16u) {
            const uint16_t *p = (const uint16_t *)dlm->dl_tensor.data;
            CHECK(fabs((double)kt_bf16_to_f32(p[0]) - exp0) < 0.1);
        } else if (dlm->dl_tensor.dtype.code == kDLFloat && dlm->dl_tensor.dtype.bits == 16u) {
            const uint16_t *p = (const uint16_t *)dlm->dl_tensor.data;
            CHECK(fabs((double)kt_f16_to_f32(p[0]) - exp0) < 0.1);
        } else if (dlm->dl_tensor.dtype.code == kDLInt && dlm->dl_tensor.dtype.bits == 64u) {
            const int64_t *p = (const int64_t *)dlm->dl_tensor.data;
            CHECK((double)p[0] == exp0);
        } else if (dlm->dl_tensor.dtype.code == kDLInt && dlm->dl_tensor.dtype.bits == 32u) {
            const int32_t *p = (const int32_t *)dlm->dl_tensor.data;
            CHECK((double)p[0] == exp0);
        } else if (dlm->dl_tensor.dtype.code == kDLBool && dlm->dl_tensor.dtype.bits == 8u) {
            const uint8_t *p = (const uint8_t *)dlm->dl_tensor.data;
            CHECK((double)p[0] == exp0);
        }
        dlm->deleter(dlm);
    }
    return NULL;
}

static void test_dlpack_v1(KtCtx *c) {
    /* 6a. Contiguous, transposed, negative-stride (both offset forms), byte_offset copy-import */
    double foreign[6] = { 10.0, 20.0, 30.0, 40.0, 50.0, 60.0 };
    int64_t shape_t[2] = { 3, 2 };
    int64_t strides_t[2] = { 1, 3 }; /* transpose of 2x3 */
    FakeDlCtx fc = {0};
    DLManagedTensor dlm = {0};
    dlm.dl_tensor.data = foreign;
    dlm.dl_tensor.device = (DLDevice){ kDLCPU, 0 };
    dlm.dl_tensor.ndim = 2;
    dlm.dl_tensor.dtype = (DLDataType){ kDLFloat, 64, 1 };
    dlm.dl_tensor.shape = shape_t;
    dlm.dl_tensor.strides = strides_t;
    dlm.dl_tensor.byte_offset = 0;
    dlm.manager_ctx = &fc;
    dlm.deleter = fake_dl_deleter;

    KtTensor *imp = kt_tensor_from_dlpack_copy(c, &dlm, 1);
    CHECK(atomic_load(&fc.deleter_calls) == 1);
    CHECK(dlm.deleter == NULL);
    /* Mutate foreign buffer -> Ker tensor MUST be 100% unchanged! */
    for (int i = 0; i < 6; i++) foreign[i] = -999.0;
    int64_t p00[2] = { 0, 0 }, p01[2] = { 0, 1 }, p21[2] = { 2, 1 };
    CHECK(kt_tensor_get_f64(c, imp, p00) == 10.0);
    CHECK(kt_tensor_get_f64(c, imp, p01) == 40.0);
    CHECK(kt_tensor_get_f64(c, imp, p21) == 60.0);
    kt_drop(c, &imp->h);

    /* Negative stride Form 1: data = start, byte_offset = (N-1)*elem, stride = -1 */
    double rev_buf[5] = { 1.0, 2.0, 3.0, 4.0, 5.0 };
    int64_t rshape[1] = { 4 }, rstride[1] = { -1 };
    atomic_store(&fc.deleter_calls, 0);
    dlm.dl_tensor.data = rev_buf;
    dlm.dl_tensor.ndim = 1;
    dlm.dl_tensor.shape = rshape;
    dlm.dl_tensor.strides = rstride;
    dlm.dl_tensor.byte_offset = 4u * sizeof(double); /* starts at rev_buf[4]=5.0 -> 5,4,3,2 */
    dlm.deleter = fake_dl_deleter;
    KtTensor *rev1 = kt_tensor_from_dlpack_copy(c, &dlm, 1);
    CHECK(atomic_load(&fc.deleter_calls) == 1);
    rev_buf[4] = -777.0;
    int64_t i0[1] = { 0 }, i3[1] = { 3 };
    CHECK(kt_tensor_get_f64(c, rev1, i0) == 5.0 && kt_tensor_get_f64(c, rev1, i3) == 2.0);
    kt_drop(c, &rev1->h);

    /* Negative stride Form 2: data = &buf[3], byte_offset = 0, stride = -1 */
    double rev_buf2[4] = { 10.0, 20.0, 30.0, 40.0 };
    atomic_store(&fc.deleter_calls, 0);
    dlm.dl_tensor.data = &rev_buf2[3];
    dlm.dl_tensor.byte_offset = 0u;
    dlm.deleter = fake_dl_deleter;
    KtTensor *rev2 = kt_tensor_from_dlpack_copy(c, &dlm, 1);
    CHECK(atomic_load(&fc.deleter_calls) == 1);
    rev_buf2[3] = 0.0;
    CHECK(kt_tensor_get_f64(c, rev2, i0) == 40.0 && kt_tensor_get_f64(c, rev2, i3) == 10.0);
    kt_drop(c, &rev2->h);

    /* Empty tensor with data == NULL is valid; 0-D scalar is valid */
    int64_t eshape[2] = { 0, 5 };
    atomic_store(&fc.deleter_calls, 0);
    dlm.dl_tensor.data = NULL;
    dlm.dl_tensor.ndim = 2;
    dlm.dl_tensor.shape = eshape;
    dlm.dl_tensor.strides = NULL;
    dlm.dl_tensor.byte_offset = 0u;
    dlm.deleter = fake_dl_deleter;
    KtTensor *emp = kt_tensor_from_dlpack_copy(c, &dlm, 1);
    CHECK(atomic_load(&fc.deleter_calls) == 1 && kt_tensor_numel(emp) == 0u);
    kt_drop(c, &emp->h);

    /* All 7 dtypes round-trip via to_dlpack -> from_dlpack_copy */
    const uint16_t dtypes[7] = {
        KT_DTYPE_F64, KT_DTYPE_F32, KT_DTYPE_BF16, KT_DTYPE_F16,
        KT_DTYPE_I64, KT_DTYPE_I32, KT_DTYPE_BOOL
    };
    int64_t rt_dims[2] = { 2, 3 };
    for (size_t di = 0; di < 7; di++) {
        KtTensor *orig = (dtypes[di] == KT_DTYPE_BOOL)
            ? kt_tensor_full_bool(c, 2u, rt_dims, 1)
            : kt_tensor_full_f64(c, dtypes[di], 2u, rt_dims, 7.0);
        DLManagedTensor *ex = kt_tensor_to_dlpack(c, orig);
        KtTensor *rt = kt_tensor_from_dlpack_copy(c, ex, 1);
        CHECK(kt_tensor_eq(orig, rt));
        kt_drop(c, &rt->h);
        kt_drop(c, &orig->h);
    }

    /* 6b. Validation rejection + deleter called EXACTLY ONCE on every failure */
    const char *err = NULL;
    double dummy[4] = { 1, 2, 3, 4 };
    int64_t ok_shape[1] = { 4 };

    /* Invalid device */
    atomic_store(&fc.deleter_calls, 0);
    dlm = (DLManagedTensor){0};
    dlm.dl_tensor.data = dummy;
    dlm.dl_tensor.device = (DLDevice){ (DLDeviceType)(kDLCPU + 1), 0 };
    dlm.dl_tensor.ndim = 1;
    dlm.dl_tensor.dtype = (DLDataType){ kDLFloat, 64, 1 };
    dlm.dl_tensor.shape = ok_shape;
    dlm.manager_ctx = &fc; dlm.deleter = fake_dl_deleter;
    CHECK(kt_tensor_try_from_dlpack_copy(c, &dlm, 1, &err) == NULL && err != NULL);
    CHECK(atomic_load(&fc.deleter_calls) == 1);

    /* Bad dtype (lanes=2) */
    atomic_store(&fc.deleter_calls, 0);
    dlm.dl_tensor.device = (DLDevice){ kDLCPU, 0 };
    dlm.dl_tensor.dtype = (DLDataType){ kDLFloat, 64, 2 };
    dlm.deleter = fake_dl_deleter;
    CHECK(kt_tensor_try_from_dlpack_copy(c, &dlm, 1, &err) == NULL && err != NULL);
    CHECK(atomic_load(&fc.deleter_calls) == 1);

    /* Negative shape */
    int64_t neg_shape[1] = { -3 };
    atomic_store(&fc.deleter_calls, 0);
    dlm.dl_tensor.dtype = (DLDataType){ kDLFloat, 64, 1 };
    dlm.dl_tensor.shape = neg_shape;
    dlm.deleter = fake_dl_deleter;
    CHECK(kt_tensor_try_from_dlpack_copy(c, &dlm, 1, &err) == NULL && err != NULL);
    CHECK(atomic_load(&fc.deleter_calls) == 1);

    /* Overflowing shape product */
    int64_t ovf_shape[2] = { INT64_C(1) << 40, INT64_C(1) << 40 };
    atomic_store(&fc.deleter_calls, 0);
    dlm.dl_tensor.ndim = 2;
    dlm.dl_tensor.shape = ovf_shape;
    dlm.deleter = fake_dl_deleter;
    CHECK(kt_tensor_try_from_dlpack_copy(c, &dlm, 1, &err) == NULL && err != NULL);
    CHECK(atomic_load(&fc.deleter_calls) == 1);

    /* Overflowing stride INT64_MIN */
    int64_t ovf_stride[1] = { INT64_MIN };
    atomic_store(&fc.deleter_calls, 0);
    dlm.dl_tensor.ndim = 1;
    dlm.dl_tensor.shape = ok_shape;
    dlm.dl_tensor.strides = ovf_stride;
    dlm.deleter = fake_dl_deleter;
    CHECK(kt_tensor_try_from_dlpack_copy(c, &dlm, 1, &err) == NULL && err != NULL);
    CHECK(atomic_load(&fc.deleter_calls) == 1);

    /* NULL data on non-empty tensor (also verify trapping wrapper calls deleter once) */
    atomic_store(&fc.deleter_calls, 0);
    dlm.dl_tensor.data = NULL;
    dlm.dl_tensor.strides = NULL;
    dlm.deleter = fake_dl_deleter;
    DlTrapArg ta = { &dlm };
    expect_trap(trap_dl_invalid, &ta, KT_ERR_INVALID);
    CHECK(atomic_load(&fc.deleter_calls) == 1);

    check_no_leaks(c);

    /* 6c. Cross-thread TSan export stress test:
     * Export 64 capsules (mix of inline, outline, transposed views, all 7 dtypes),
     * call kt_ctx_free(ec) FIRST, then spawn 4 pthreads to read & delete concurrently! */
    enum { NCAPS = 64, NTHREADS = 4 };
    DLManagedTensor *caps[NCAPS];
    double expected_first[NCAPS];
    size_t expected_len[NCAPS];

    KtCtx *ec = kt_ctx_new();
    CHECK(ec != NULL);
    for (int i = 0; i < NCAPS; i++) {
        uint16_t dt = dtypes[i % 7];
        KtTensor *t = NULL;
        if (i % 3 == 0 && dt == KT_DTYPE_F64) {
            /* Large KT_STORAGE_OUTLINE canonical tensor (zero-copy atomic-RC outline share!) */
            int64_t ld[1] = { 600 + (i % 16) };
            t = kt_tensor_full_f64(ec, KT_DTYPE_F64, 1u, ld, (double)(i + 1));
            CHECK((t->storage->flags & KT_STORAGE_OUTLINE) != 0);
            expected_first[i] = (double)(i + 1);
            expected_len[i] = (size_t)ld[0];
        } else if (i % 3 == 1 && dt == KT_DTYPE_F64) {
            /* Non-canonical transposed view */
            int64_t md[2] = { 4, 5 };
            KtTensor *base = kt_tensor_full_f64(ec, KT_DTYPE_F64, 2u, md, (double)(i + 2));
            t = kt_tensor_view_transpose(ec, base, 0u, 1u);
            kt_drop(ec, &base->h);
            expected_first[i] = (double)(i + 2);
            expected_len[i] = 20u;
        } else {
            /* Small KT_STORAGE_INLINE across all 7 dtypes */
            int64_t sd[2] = { 3, 4 };
            double val = (dt == KT_DTYPE_BOOL) ? (double)(i & 1) : (double)((i % 11) + 1);
            t = (dt == KT_DTYPE_BOOL)
                ? kt_tensor_full_bool(ec, 2u, sd, i & 1)
                : kt_tensor_full_f64(ec, dt, 2u, sd, val);
            expected_first[i] = val;
            expected_len[i] = 12u;
        }
        caps[i] = kt_tensor_to_dlpack(ec, t);
        kt_drop(ec, &t->h);
    }
    check_no_leaks(ec);
    /* Destroy originating context BEFORE any consumer thread reads or deletes capsules! */
    kt_ctx_free(ec);

    pthread_t th[NTHREADS];
    DlWorkerArg wa[NTHREADS];
    for (int t = 0; t < NTHREADS; t++) {
        wa[t].capsules = caps;
        wa[t].start = (size_t)t * (NCAPS / NTHREADS);
        wa[t].count = NCAPS / NTHREADS;
        wa[t].expected_first = expected_first;
        wa[t].expected_len = expected_len;
        CHECK(pthread_create(&th[t], NULL, dlpack_consumer_thread, &wa[t]) == 0);
    }
    for (int t = 0; t < NTHREADS; t++) {
        CHECK(pthread_join(th[t], NULL) == 0);
    }

    /* 6d. OOM trap during DLPack import still calls deleter exactly once */
    atomic_store(&fc.deleter_calls, 0);
    dlm = (DLManagedTensor){0};
    dlm.dl_tensor.data = dummy;
    dlm.dl_tensor.device = (DLDevice){ kDLCPU, 0 };
    dlm.dl_tensor.ndim = 1;
    dlm.dl_tensor.dtype = (DLDataType){ kDLFloat, 64, 1 };
    dlm.dl_tensor.shape = ok_shape;
    dlm.manager_ctx = &fc; dlm.deleter = fake_dl_deleter;
    DlTrapArg oom_ta = { &dlm };
    expect_trap(trap_dl_oom, &oom_ta, KT_ERR_OOM);
    CHECK(atomic_load(&fc.deleter_calls) == 1);

    /* 6e. Concurrent outline export + live Ker COW update + bulk_free race stress (TSan!) */
    {
        KtCtx *rc = kt_ctx_new();
        CHECK(rc != NULL);
        int64_t ld[1] = { 1024 };
        KtTensor *big = kt_tensor_full_f64(rc, KT_DTYPE_F64, 1u, ld, 42.0);
        CHECK((big->storage->flags & KT_STORAGE_OUTLINE) != 0);
        DLManagedTensor *cap = kt_tensor_to_dlpack(rc, big);
        pthread_t rth;
        ConcOutlineArg carg = { cap, 1024u, 42.0 };
        CHECK(pthread_create(&rth, NULL, conc_outline_reader, &carg) == 0);
        /* Concurrently mutate big via COW (must NOT write to exported outline buffer!)
         * and intentionally leave updated outline tensor alive for bulk_free in kt_ctx_free! */
        KtTensor *mut = kt_tensor_add_scalar(rc, big, 99.0);
        int64_t z0[1] = { 0 };
        CHECK(kt_tensor_get_f64(rc, mut, z0) == 141.0);
        /* Also export a second outline tensor and leave it live across kt_ctx_free (tests bulk_free)! */
        DLManagedTensor *cap2 = kt_tensor_to_dlpack(rc, mut);
        kt_ctx_free(rc);
        CHECK(pthread_join(rth, NULL) == 0);
        CHECK(((const double *)cap2->dl_tensor.data)[0] == 141.0);
        CHECK(((const double *)cap2->dl_tensor.data)[1023] == 141.0);
        cap2->deleter(cap2);
    }

    puts("PASS 6: DLPack v1.0 copy-import, OOM deleter, rejection & 4-thread + concurrent COW/bulk_free TSan export");
}


typedef struct {
    int64_t dims[2];
    uint32_t ndim;
} AbsurdShapeArg;

static void trap_absurd_zeros(KtCtx *c, void *arg) {
    AbsurdShapeArg *a = (AbsurdShapeArg *)arg;
    (void)kt_tensor_zeros(c, KT_DTYPE_F64, a->ndim, a->dims);
}

static void fake_dl_versioned_deleter(DLManagedTensorVersioned *self) {
    FakeDlCtx *fc = (FakeDlCtx *)self->manager_ctx;
    atomic_fetch_add(&fc->deleter_calls, 1);
}

static void test_rc2_overflow_and_dlpack_versioned(KtCtx *c) {
    /* 1. Absurd allocation sizes trap KT_ERR_OVERFLOW cleanly without aborting */
    AbsurdShapeArg a1 = { { INT64_MAX, 0 }, 1u };
    expect_trap(trap_absurd_zeros, &a1, KT_ERR_OVERFLOW);
    AbsurdShapeArg a2 = { { INT64_C(99999999999999), 0 }, 1u };
    expect_trap(trap_absurd_zeros, &a2, KT_ERR_OVERFLOW);
    AbsurdShapeArg a3 = { { INT64_C(1) << 31, INT64_C(1) << 31 }, 2u };
    expect_trap(trap_absurd_zeros, &a3, KT_ERR_OVERFLOW);

    /* 2. DLPack v1.0 versioned export: force_copy=0 (READ_ONLY) vs force_copy=1 (IS_COPIED)
     *    and kt_tensor_to_dlpack_copy defensive copy isolation on large outline tensor */
    int64_t ld[1] = { 600 };
    KtTensor *big = kt_tensor_full_f64(c, KT_DTYPE_F64, 1u, ld, 7.25);
    CHECK((big->storage->flags & KT_STORAGE_OUTLINE) != 0);

    DLManagedTensorVersioned *v_ro = kt_tensor_to_dlpack_versioned(c, big, 0);
    CHECK(v_ro != NULL);
    CHECK(v_ro->version.major == DLPACK_MAJOR_VERSION && v_ro->version.minor == DLPACK_MINOR_VERSION);
    CHECK((v_ro->flags & DLPACK_FLAG_BITMASK_READ_ONLY) != 0);
    CHECK((v_ro->flags & DLPACK_FLAG_BITMASK_IS_COPIED) == 0);
    CHECK(v_ro->dl_tensor.data == big->storage->data); /* zero-copy outline view */

    DLManagedTensorVersioned *v_cp = kt_tensor_to_dlpack_versioned(c, big, 1);
    CHECK(v_cp != NULL);
    CHECK(v_cp->version.major == DLPACK_MAJOR_VERSION && v_cp->version.minor == DLPACK_MINOR_VERSION);
    CHECK((v_cp->flags & DLPACK_FLAG_BITMASK_IS_COPIED) != 0);
    CHECK((v_cp->flags & DLPACK_FLAG_BITMASK_READ_ONLY) == 0);
    CHECK(v_cp->dl_tensor.data != big->storage->data);
    CHECK(v_cp->dl_tensor.data != v_ro->dl_tensor.data);
    ((double *)v_cp->dl_tensor.data)[0] = 999.0;
    CHECK(((const double *)big->storage->data)[0] == 7.25);
    CHECK(((const double *)v_ro->dl_tensor.data)[0] == 7.25);

    DLManagedTensor *l_cp = kt_tensor_to_dlpack_copy(c, big);
    CHECK(l_cp != NULL && l_cp->dl_tensor.data != big->storage->data);
    ((double *)l_cp->dl_tensor.data)[0] = -123.0;
    CHECK(((const double *)big->storage->data)[0] == 7.25);

    /* 3. DLPack v1.0 versioned import: roundtrip + bad major version rejection + exactly-once deleter */
    const char *err = NULL;
    KtTensor *imp = kt_tensor_try_from_dlpack_versioned_copy(c, v_ro, 1, &err);
    CHECK(imp != NULL && err == NULL);
    int64_t z0[1] = { 0 };
    CHECK(kt_tensor_get_f64(c, imp, z0) == 7.25);
    kt_drop(c, &imp->h);

    v_cp->deleter(v_cp);
    l_cp->deleter(l_cp);
    kt_drop(c, &big->h);

    FakeDlCtx fc = { 0 };
    double buf[2] = { 1.5, 2.5 };
    int64_t sh[1] = { 2 };
    DLManagedTensorVersioned bad_ver;
    memset(&bad_ver, 0, sizeof bad_ver);
    bad_ver.version = (DLPackVersion){ 2u, 0u };
    bad_ver.manager_ctx = &fc;
    bad_ver.deleter = fake_dl_versioned_deleter;
    bad_ver.dl_tensor.data = buf;
    bad_ver.dl_tensor.device = (DLDevice){ kDLCPU, 0 };
    bad_ver.dl_tensor.ndim = 1;
    bad_ver.dl_tensor.dtype = (DLDataType){ kDLFloat, 64u, 1u };
    bad_ver.dl_tensor.shape = sh;
    err = NULL;
    CHECK(kt_tensor_try_from_dlpack_versioned_copy(c, &bad_ver, 1, &err) == NULL);
    CHECK(err != NULL && atomic_load(&fc.deleter_calls) == 1);

    check_no_leaks(c);
    puts("PASS 7: RC2 absurd-shape overflow traps & DLPack v1.0 versioned/copy isolation");
}

static void run_all_tests(KtCtx *c, void *arg) {
    (void)arg;
    test_dtypes_and_conversions(c);
    test_six_guard_fbip_reuse(c);
    test_strict_reductions_and_law_zero(c);
    test_contractions(c);
    test_conv2d_and_ml_ops(c);
    test_dlpack_v1(c);
    test_rc2_overflow_and_dlpack_versioned(c);
    check_no_leaks(c);
}

int main(void) {
    KtCtx *c = kt_ctx_new();
    CHECK(c != NULL);
    int32_t st = kt_ctx_run(c, run_all_tests, NULL);
    CHECK(st == K_OK);
    check_no_leaks(c);
    kt_ctx_free(c);
    puts("ALL TENSOR V8 TESTS PASSED (0 leaks)");
    return 0;
}
