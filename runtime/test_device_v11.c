#if defined(__APPLE__)
# ifndef _DARWIN_C_SOURCE
#  define _DARWIN_C_SOURCE 1
# endif
#else
# ifndef _POSIX_C_SOURCE
#  define _POSIX_C_SOURCE 200809L
# endif
#endif

#include "rt_device.h"

#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        abort(); \
    } \
} while (0)

#define CHECK_NEAR(a, b, tol) do { \
    double _a = (double)(a), _b = (double)(b), _t = (double)(tol); \
    if (isnan(_a) || isnan(_b) || fabs(_a - _b) > _t) { \
        fprintf(stderr, "FAIL %s:%d: %s (%g) != %s (%g) (tol=%g)\n", \
                __FILE__, __LINE__, #a, _a, #b, _b, _t); \
        abort(); \
    } \
} while (0)

/* =========================================================================
 * Test SHA-256 Helper (for dynamic test fixtures & plugin pinning)
 * ========================================================================= */

typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t  buf[64];
    size_t   buflen;
} TSha;

static const uint32_t TSHA_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static uint32_t trotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

static void tsha_xf(TSha *s, const uint8_t b[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++)
        w[i] = ((uint32_t)b[i*4]<<24)|((uint32_t)b[i*4+1]<<16)|((uint32_t)b[i*4+2]<<8)|b[i*4+3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = trotr(w[i-15],7u)^trotr(w[i-15],18u)^(w[i-15]>>3);
        uint32_t s1 = trotr(w[i-2],17u)^trotr(w[i-2],19u)^(w[i-2]>>10);
        w[i] = w[i-16]+s0+w[i-7]+s1;
    }
    uint32_t a=s->state[0],b0=s->state[1],c=s->state[2],d=s->state[3];
    uint32_t e=s->state[4],f=s->state[5],g=s->state[6],h=s->state[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = trotr(e,6u)^trotr(e,11u)^trotr(e,25u);
        uint32_t ch = (e&f)^((~e)&g);
        uint32_t t1 = h+S1+ch+TSHA_K[i]+w[i];
        uint32_t S0 = trotr(a,2u)^trotr(a,13u)^trotr(a,22u);
        uint32_t maj = (a&b0)^(a&c)^(b0&c);
        uint32_t t2 = S0+maj;
        h=g; g=f; f=e; e=d+t1; d=c; c=b0; b0=a; a=t1+t2;
    }
    s->state[0]+=a; s->state[1]+=b0; s->state[2]+=c; s->state[3]+=d;
    s->state[4]+=e; s->state[5]+=f; s->state[6]+=g; s->state[7]+=h;
}

static void sha256_file_hex(const char *path, char out[65]) {
    int fd = open(path, O_RDONLY);
    CHECK(fd >= 0);
    TSha s = {
        {0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u},
        0u, {0}, 0u
    };
    uint8_t buf[4096];
    for (;;) {
        ssize_t n = read(fd, buf, sizeof buf);
        CHECK(n >= 0);
        if (n == 0) break;
        for (ssize_t i = 0; i < n; i++) {
            s.buf[s.buflen++] = buf[i];
            if (s.buflen == 64u) { tsha_xf(&s, s.buf); s.bitlen += 512u; s.buflen = 0u; }
        }
    }
    close(fd);
    uint64_t bits = s.bitlen + (uint64_t)s.buflen * 8u;
    s.buf[s.buflen++] = 0x80u;
    if (s.buflen > 56u) {
        while (s.buflen < 64u) s.buf[s.buflen++] = 0u;
        tsha_xf(&s, s.buf); s.buflen = 0u;
    }
    while (s.buflen < 56u) s.buf[s.buflen++] = 0u;
    for (int i = 0; i < 8; i++) s.buf[56+i] = (uint8_t)((bits >> (56 - i*8)) & 0xFFu);
    tsha_xf(&s, s.buf);
    static const char hx[] = "0123456789abcdef";
    for (int i = 0; i < 8; i++) {
        uint32_t v = s.state[i];
        for (int j = 0; j < 8; j++) out[i*8 + j] = hx[(v >> (28 - j*4)) & 0xFu];
    }
    out[64] = '\0';
}

static void copy_file(const char *src, const char *dst, mode_t mode) {
    int in = open(src, O_RDONLY);
    CHECK(in >= 0);
    int out = open(dst, O_WRONLY | O_CREAT | O_TRUNC, mode);
    CHECK(out >= 0);
    uint8_t buf[8192];
    for (;;) {
        ssize_t n = read(in, buf, sizeof buf);
        CHECK(n >= 0);
        if (n == 0) break;
        ssize_t w = write(out, buf, (size_t)n);
        CHECK(w == n);
    }
    CHECK(fchmod(out, mode) == 0);
    close(in);
    close(out);
}

static const char *err_cstr(KtHeader *h) {
    if (!h) return "";
    const KtStorage *s = (const KtStorage *)(const void *)h;
    return (const char *)s->data;
}

static char g_plugin_dir[PATH_MAX];
#if defined(__APPLE__)
static char g_metal_path[PATH_MAX], g_metal_sha[65];
static char g_metal_manifest[PATH_MAX], g_metal_msha[65];
#endif
static char g_pjrt_path[PATH_MAX], g_pjrt_sha[65];
static char g_pjrt_manifest[PATH_MAX], g_pjrt_msha[65];
static char g_pjrt_ref_path[PATH_MAX], g_pjrt_ref_sha[65];
static char g_mock_path[PATH_MAX], g_mock_sha[65];
static char g_bad_abi_path[PATH_MAX], g_bad_abi_sha[65];

#if defined(__APPLE__)
static const char METAL_EXPECTED_CAPS[] =
    "ker-metal-mpsgraph-v1;dtypes=f32,f16,bf16,i64,i32,i1;numerics=fast-v1;acc_f16=f32;acc_bf16=f32";
#endif
static const char PJRT_EXPECTED_CAPS[] =
    "ker-pjrt-v0;dtypes=f64,f32,bf16,f16,i64,i32,i1;numerics=exact-oracle;acc_f16=f64;acc_bf16=f64";

/* =========================================================================
 * Canonical StableHLO Test Kernels
 * ========================================================================= */

static const char MLIR_MATMUL_F32[] =
    "module @matmul_f32 {\n"
    "  func.func @main(%arg0: tensor<2x3xf32>, %arg1: tensor<3x2xf32>) -> (tensor<2x2xf32>) {\n"
    "    %v0 = \"stablehlo.dot_general\"(%arg0, %arg1) {dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>} : (tensor<2x3xf32>, tensor<3x2xf32>) -> tensor<2x2xf32>\n"
    "    return %v0 : tensor<2x2xf32>\n"
    "  }\n"
    "}\n";

static const char MLIR_BMM_BF16[] =
    "module @bmm_bf16 {\n"
    "  func.func @main(%arg0: tensor<2x2x3xbf16>, %arg1: tensor<2x3x2xbf16>) -> (tensor<2x2x2xbf16>) {\n"
    "    %v0 = \"stablehlo.dot_general\"(%arg0, %arg1) {dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0], rhs_batching_dimensions = [0], lhs_contracting_dimensions = [2], rhs_contracting_dimensions = [1]>} : (tensor<2x2x3xbf16>, tensor<2x3x2xbf16>) -> tensor<2x2x2xbf16>\n"
    "    return %v0 : tensor<2x2x2xbf16>\n"
    "  }\n"
    "}\n";

static const char MLIR_F16_ADD_MUL[] =
    "module @f16_ops {\n"
    "  func.func @main(%arg0: tensor<4xf16>, %arg1: tensor<4xf16>) -> (tensor<4xf16>) {\n"
    "    %v0 = stablehlo.add %arg0, %arg1 : tensor<4xf16>\n"
    "    %v1 = stablehlo.constant dense<2.0e0> : tensor<4xf16>\n"
    "    %v2 = stablehlo.multiply %v0, %v1 : tensor<4xf16>\n"
    "    return %v2 : tensor<4xf16>\n"
    "  }\n"
    "}\n";

static const char MLIR_F64_ADD[] =
    "module @f64_add {\n"
    "  func.func @main(%arg0: tensor<4xf64>, %arg1: tensor<4xf64>) -> (tensor<4xf64>) {\n"
    "    %v0 = stablehlo.add %arg0, %arg1 : tensor<4xf64>\n"
    "    return %v0 : tensor<4xf64>\n"
    "  }\n"
    "}\n";

/* Conv2d forward + Conv2dBackInput + Conv2dBackWeight in one kernel! */
static const char MLIR_CONV2D_FWD_BWD[] =
    "module @conv2d_all {\n"
    "  func.func @main(%arg0: tensor<1x2x4x4xf32>, %arg1: tensor<2x2x3x3xf32>, %arg2: tensor<1x2x2x2xf32>) -> (tensor<1x2x2x2xf32>, tensor<1x2x4x4xf32>, tensor<2x2x3x3xf32>) {\n"
    "    %v0 = stablehlo.convolution(%arg0, %arg1) dim_numbers = [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1], window = {stride = [2, 2], pad = [[1, 0], [1, 0]], lhs_dilate = [1, 1], rhs_dilate = [1, 1]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64} : (tensor<1x2x4x4xf32>, tensor<2x2x3x3xf32>) -> tensor<1x2x2x2xf32>\n"
    "    %v1 = \"stablehlo.reverse\"(%arg1) {dimensions = array<i64: 2, 3>} : (tensor<2x2x3x3xf32>) -> tensor<2x2x3x3xf32>\n"
    "    %v2 = stablehlo.convolution(%arg2, %v1) dim_numbers = [b, f, 0, 1]x[i, o, 0, 1]->[b, f, 0, 1], window = {stride = [1, 1], pad = [[1, 2], [1, 2]], lhs_dilate = [2, 2], rhs_dilate = [1, 1]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64} : (tensor<1x2x2x2xf32>, tensor<2x2x3x3xf32>) -> tensor<1x2x4x4xf32>\n"
    "    %v3 = stablehlo.convolution(%arg0, %arg2) dim_numbers = [f, b, 0, 1]x[i, o, 0, 1]->[f, b, 0, 1], window = {stride = [1, 1], pad = [[1, 0], [1, 0]], lhs_dilate = [1, 1], rhs_dilate = [2, 2]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64} : (tensor<1x2x4x4xf32>, tensor<1x2x2x2xf32>) -> tensor<2x2x3x3xf32>\n"
    "    return %v0, %v2, %v3 : tensor<1x2x2x2xf32>, tensor<1x2x4x4xf32>, tensor<2x2x3x3xf32>\n"
    "  }\n"
    "}\n";

/* Softmax + LayerNorm + Select + LawZero Compare + Convert + Slice + Pad + Concat + Transpose */
static const char MLIR_ML_COMBO[] =
    "module @ml_combo {\n"
    "  func.func @main(%arg0: tensor<2x4xf32>, %arg1: tensor<4xf32>, %arg2: tensor<4xf32>) -> (tensor<2x4xf32>, tensor<2x4xf32>, tensor<2x4xf32>, tensor<2x4xf32>) {\n"
    "    %ninf = stablehlo.constant dense<0xFF800000> : tensor<f32>\n"
    "    %mx = \"stablehlo.reduce\"(%arg0, %ninf) ({\n"
    "    ^bb0(%a: tensor<f32>, %b: tensor<f32>):\n"
    "      %c = stablehlo.maximum %a, %b : tensor<f32>\n"
    "      stablehlo.return %c : tensor<f32>\n"
    "    }) {dimensions = array<i64: 1>} : (tensor<2x4xf32>, tensor<f32>) -> tensor<2xf32>\n"
    "    %mxb = \"stablehlo.broadcast_in_dim\"(%mx) {broadcast_dimensions = array<i64: 0>} : (tensor<2xf32>) -> tensor<2x4xf32>\n"
    "    %sh = stablehlo.subtract %arg0, %mxb : tensor<2x4xf32>\n"
    "    %ex = stablehlo.exponential %sh : tensor<2x4xf32>\n"
    "    %z0 = stablehlo.constant dense<0.0e0> : tensor<f32>\n"
    "    %sm = \"stablehlo.reduce\"(%ex, %z0) ({\n"
    "    ^bb0(%a2: tensor<f32>, %b2: tensor<f32>):\n"
    "      %c2 = stablehlo.add %a2, %b2 : tensor<f32>\n"
    "      stablehlo.return %c2 : tensor<f32>\n"
    "    }) {dimensions = array<i64: 1>} : (tensor<2x4xf32>, tensor<f32>) -> tensor<2xf32>\n"
    "    %smb = \"stablehlo.broadcast_in_dim\"(%sm) {broadcast_dimensions = array<i64: 0>} : (tensor<2xf32>) -> tensor<2x4xf32>\n"
    "    %soft = stablehlo.divide %ex, %smb : tensor<2x4xf32>\n"
    "    %s1 = \"stablehlo.reduce\"(%arg0, %z0) ({\n"
    "    ^bb0(%a3: tensor<f32>, %b3: tensor<f32>):\n"
    "      %c3 = stablehlo.add %a3, %b3 : tensor<f32>\n"
    "      stablehlo.return %c3 : tensor<f32>\n"
    "    }) {dimensions = array<i64: 1>} : (tensor<2x4xf32>, tensor<f32>) -> tensor<2xf32>\n"
    "    %four = stablehlo.constant dense<4.0e0> : tensor<2xf32>\n"
    "    %mu = stablehlo.divide %s1, %four : tensor<2xf32>\n"
    "    %mub = \"stablehlo.broadcast_in_dim\"(%mu) {broadcast_dimensions = array<i64: 0>} : (tensor<2xf32>) -> tensor<2x4xf32>\n"
    "    %xc = stablehlo.subtract %arg0, %mub : tensor<2x4xf32>\n"
    "    %sq = stablehlo.multiply %xc, %xc : tensor<2x4xf32>\n"
    "    %s2 = \"stablehlo.reduce\"(%sq, %z0) ({\n"
    "    ^bb0(%a4: tensor<f32>, %b4: tensor<f32>):\n"
    "      %c4 = stablehlo.add %a4, %b4 : tensor<f32>\n"
    "      stablehlo.return %c4 : tensor<f32>\n"
    "    }) {dimensions = array<i64: 1>} : (tensor<2x4xf32>, tensor<f32>) -> tensor<2xf32>\n"
    "    %var = stablehlo.divide %s2, %four : tensor<2xf32>\n"
    "    %eps = stablehlo.constant dense<1.0e-5> : tensor<2xf32>\n"
    "    %ve = stablehlo.add %var, %eps : tensor<2xf32>\n"
    "    %den = stablehlo.sqrt %ve : tensor<2xf32>\n"
    "    %denb = \"stablehlo.broadcast_in_dim\"(%den) {broadcast_dimensions = array<i64: 0>} : (tensor<2xf32>) -> tensor<2x4xf32>\n"
    "    %xh = stablehlo.divide %xc, %denb : tensor<2x4xf32>\n"
    "    %gb = \"stablehlo.broadcast_in_dim\"(%arg1) {broadcast_dimensions = array<i64: 1>} : (tensor<4xf32>) -> tensor<2x4xf32>\n"
    "    %bb = \"stablehlo.broadcast_in_dim\"(%arg2) {broadcast_dimensions = array<i64: 1>} : (tensor<4xf32>) -> tensor<2x4xf32>\n"
    "    %ln1 = stablehlo.multiply %xh, %gb : tensor<2x4xf32>\n"
    "    %ln = stablehlo.add %ln1, %bb : tensor<2x4xf32>\n"
    "    %zeros = stablehlo.constant dense<0.0e0> : tensor<2x4xf32>\n"
    "    %gt = \"stablehlo.compare\"(%arg0, %zeros) {comparison_direction = #stablehlo<comparison_direction GT>} : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xi1>\n"
    "    %neg = stablehlo.negate %arg0 : tensor<2x4xf32>\n"
    "    %sel = \"stablehlo.select\"(%gt, %arg0, %neg) : (tensor<2x4xi1>, tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>\n"
    "    %h16 = stablehlo.convert %sel : (tensor<2x4xf32>) -> tensor<2x4xf16>\n"
    "    %back = stablehlo.convert %h16 : (tensor<2x4xf16>) -> tensor<2x4xf32>\n"
    "    %sl = \"stablehlo.slice\"(%back) {limit_indices = array<i64: 2, 2>, start_indices = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<2x4xf32>) -> tensor<2x2xf32>\n"
    "    %cat = \"stablehlo.concatenate\"(%sl, %sl) {dimension = 1 : i64} : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x4xf32>\n"
    "    return %soft, %ln, %sel, %cat : tensor<2x4xf32>, tensor<2x4xf32>, tensor<2x4xf32>, tensor<2x4xf32>\n"
    "  }\n"
    "}\n";

/* Guarded Gather kernel over dim 4 */
static const char MLIR_GATHER_GUARDED[] =
    "module @user_gather {\n"
    "  func.func @main(%arg0: tensor<4x2xf32>, %arg1: tensor<3xi64>) -> (tensor<3x2xf32>, tensor<i1>) {\n"
    "    %v0 = stablehlo.constant dense<0> : tensor<3xi64>\n"
    "    %v1 = stablehlo.constant dense<4> : tensor<3xi64>\n"
    "    %v2 = \"stablehlo.compare\"(%arg1, %v0) {comparison_direction = #stablehlo<comparison_direction GE>} : (tensor<3xi64>, tensor<3xi64>) -> tensor<3xi1>\n"
    "    %v3 = \"stablehlo.compare\"(%arg1, %v1) {comparison_direction = #stablehlo<comparison_direction LT>} : (tensor<3xi64>, tensor<3xi64>) -> tensor<3xi1>\n"
    "    %v4 = stablehlo.and %v2, %v3 : tensor<3xi1>\n"
    "    %v5 = stablehlo.constant dense<true> : tensor<i1>\n"
    "    %v6 = \"stablehlo.reduce\"(%v4, %v5) ({\n"
    "    ^bb0(%a: tensor<i1>, %b: tensor<i1>):\n"
    "      %c = stablehlo.and %a, %b : tensor<i1>\n"
    "      stablehlo.return %c : tensor<i1>\n"
    "    }) {dimensions = array<i64: 0>} : (tensor<3xi1>, tensor<i1>) -> tensor<i1>\n"
    "    %v7 = \"stablehlo.gather\"(%arg0, %arg1) {dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 2>} : (tensor<4x2xf32>, tensor<3xi64>) -> tensor<3x2xf32>\n"
    "    return %v7, %v6 : tensor<3x2xf32>, tensor<i1>\n"
    "  }\n"
    "}\n";

/* Deterministic ordered duplicate scatter_add kernel ([1e20, -1e20, 1] at [0, 0, 0] == 1.0!) */
static const char MLIR_SCATTER_ORDERED[] =
    "module @ordered_scatter {\n"
    "  func.func @main(%arg0: tensor<3xf32>, %arg1: tensor<3xi64>, %arg2: tensor<3xf32>) -> (tensor<3xf32>, tensor<i1>) {\n"
    "    %v0 = stablehlo.constant dense<0> : tensor<3xi64>\n"
    "    %v1 = stablehlo.constant dense<3> : tensor<3xi64>\n"
    "    %v2 = \"stablehlo.compare\"(%arg1, %v0) {comparison_direction = #stablehlo<comparison_direction GE>} : (tensor<3xi64>, tensor<3xi64>) -> tensor<3xi1>\n"
    "    %v3 = \"stablehlo.compare\"(%arg1, %v1) {comparison_direction = #stablehlo<comparison_direction LT>} : (tensor<3xi64>, tensor<3xi64>) -> tensor<3xi1>\n"
    "    %v4 = stablehlo.and %v2, %v3 : tensor<3xi1>\n"
    "    %v5 = stablehlo.constant dense<true> : tensor<i1>\n"
    "    %v6 = \"stablehlo.reduce\"(%v4, %v5) ({\n"
    "    ^bb0(%a: tensor<i1>, %b: tensor<i1>):\n"
    "      %c = stablehlo.and %a, %b : tensor<i1>\n"
    "      stablehlo.return %c : tensor<i1>\n"
    "    }) {dimensions = array<i64: 0>} : (tensor<3xi1>, tensor<i1>) -> tensor<i1>\n"
    "    %v7 = \"stablehlo.scatter\"(%arg0, %arg1, %arg2) ({\n"
    "    ^bb0(%sa: tensor<f32>, %sb: tensor<f32>):\n"
    "      %sc = stablehlo.add %sa, %sb : tensor<f32>\n"
    "      stablehlo.return %sc : tensor<f32>\n"
    "    }) {indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, unique_indices = false} : (tensor<3xf32>, tensor<3xi64>, tensor<3xf32>) -> tensor<3xf32>\n"
    "    return %v7, %v6 : tensor<3xf32>, tensor<i1>\n"
    "  }\n"
    "}\n";

/* While / Scan cumulative sum kernel with dynamic_slice + dynamic_update_slice */
static const char MLIR_WHILE_SCAN[] =
    "module @scan_cumsum {\n"
    "  func.func @main(%arg0: tensor<2xf32>, %arg1: tensor<4x2xf32>) -> (tensor<5x2xf32>) {\n"
    "    %ztraj = stablehlo.constant dense<0.0e0> : tensor<5x2xf32>\n"
    "    %p0 = stablehlo.constant dense<0> : tensor<i64>\n"
    "    %c0r = stablehlo.reshape %arg0 : (tensor<2xf32>) -> tensor<1x2xf32>\n"
    "    %traj1 = \"stablehlo.dynamic_update_slice\"(%ztraj, %c0r, %p0, %p0) : (tensor<5x2xf32>, tensor<1x2xf32>, tensor<i64>, tensor<i64>) -> tensor<5x2xf32>\n"
    "    %w:4 = \"stablehlo.while\"(%p0, %arg0, %traj1, %arg1) ({\n"
    "    ^bb0(%ct: tensor<i64>, %cc: tensor<2xf32>, %ctr: tensor<5x2xf32>, %cxs: tensor<4x2xf32>):\n"
    "      %lim = stablehlo.constant dense<4> : tensor<i64>\n"
    "      %cond = \"stablehlo.compare\"(%ct, %lim) {comparison_direction = #stablehlo<comparison_direction LT>} : (tensor<i64>, tensor<i64>) -> tensor<i1>\n"
    "      stablehlo.return %cond : tensor<i1>\n"
    "    }, {\n"
    "    ^bb0(%bt: tensor<i64>, %bc: tensor<2xf32>, %btr: tensor<5x2xf32>, %bxs: tensor<4x2xf32>):\n"
    "      %one = stablehlo.constant dense<1> : tensor<i64>\n"
    "      %z2 = stablehlo.constant dense<0> : tensor<i64>\n"
    "      %ds = \"stablehlo.dynamic_slice\"(%bxs, %bt, %z2) {slice_sizes = array<i64: 1, 2>} : (tensor<4x2xf32>, tensor<i64>, tensor<i64>) -> tensor<1x2xf32>\n"
    "      %xrow = stablehlo.reshape %ds : (tensor<1x2xf32>) -> tensor<2xf32>\n"
    "      %nc = stablehlo.add %bc, %xrow : tensor<2xf32>\n"
    "      %wpos = stablehlo.add %bt, %one : tensor<i64>\n"
    "      %upd = stablehlo.reshape %nc : (tensor<2xf32>) -> tensor<1x2xf32>\n"
    "      %tr2 = \"stablehlo.dynamic_update_slice\"(%btr, %upd, %wpos, %z2) : (tensor<5x2xf32>, tensor<1x2xf32>, tensor<i64>, tensor<i64>) -> tensor<5x2xf32>\n"
    "      stablehlo.return %wpos, %nc, %tr2, %bxs : tensor<i64>, tensor<2xf32>, tensor<5x2xf32>, tensor<4x2xf32>\n"
    "    }) : (tensor<i64>, tensor<2xf32>, tensor<5x2xf32>, tensor<4x2xf32>) -> (tensor<i64>, tensor<2xf32>, tensor<5x2xf32>, tensor<4x2xf32>)\n"
    "    return %w#2 : tensor<5x2xf32>\n"
    "  }\n"
    "}\n";

/* Extra ops: Law Zero NaN compare, unary trig/log/tanh/abs, power, transpose, pad, reverse */
static const char MLIR_EXTRA_OPS[] =
    "module @extra_ops {\n"
    "  func.func @main(%arg0: tensor<2x2xf32>, %arg1: tensor<2x2xf32>, %arg2: tensor<2x2xf32>) -> (tensor<2x2xi1>, tensor<4x4xf32>, tensor<2x2xf32>) {\n"
    "    %na = \"stablehlo.compare\"(%arg0, %arg0) {comparison_direction = #stablehlo<comparison_direction NE>} : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>\n"
    "    %nb = \"stablehlo.compare\"(%arg1, %arg1) {comparison_direction = #stablehlo<comparison_direction NE>} : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>\n"
    "    %eq = \"stablehlo.compare\"(%arg0, %arg1) {comparison_direction = #stablehlo<comparison_direction EQ>} : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>\n"
    "    %bn = stablehlo.and %na, %nb : tensor<2x2xi1>\n"
    "    %lz = stablehlo.or %eq, %bn : tensor<2x2xi1>\n"
    "    %tr = \"stablehlo.transpose\"(%arg0) {permutation = array<i64: 1, 0>} : (tensor<2x2xf32>) -> tensor<2x2xf32>\n"
    "    %z0 = stablehlo.constant dense<0.0e0> : tensor<f32>\n"
    "    %pd = \"stablehlo.pad\"(%tr, %z0) {edge_padding_high = array<i64: 1, 1>, edge_padding_low = array<i64: 1, 1>, interior_padding = array<i64: 0, 0>} : (tensor<2x2xf32>, tensor<f32>) -> tensor<4x4xf32>\n"
    "    %rv = \"stablehlo.reverse\"(%pd) {dimensions = array<i64: 0, 1>} : (tensor<4x4xf32>) -> tensor<4x4xf32>\n"
    "    %ab = stablehlo.abs %arg2 : tensor<2x2xf32>\n"
    "    %one = stablehlo.constant dense<1.0e0> : tensor<2x2xf32>\n"
    "    %p1 = stablehlo.add %ab, %one : tensor<2x2xf32>\n"
    "    %lg = stablehlo.log %p1 : tensor<2x2xf32>\n"
    "    %th = stablehlo.tanh %lg : tensor<2x2xf32>\n"
    "    %sn = stablehlo.sine %th : tensor<2x2xf32>\n"
    "    %cs = stablehlo.cosine %th : tensor<2x2xf32>\n"
    "    %sc = stablehlo.add %sn, %cs : tensor<2x2xf32>\n"
    "    %two = stablehlo.constant dense<2.0e0> : tensor<2x2xf32>\n"
    "    %pw = stablehlo.power %sc, %two : tensor<2x2xf32>\n"
    "    return %lz, %rv, %pw : tensor<2x2xi1>, tensor<4x4xf32>, tensor<2x2xf32>\n"
    "  }\n"
    "}\n";

static int g_err_dlpack_deleter_calls = 0;
static void err_dlpack_deleter(DLManagedTensorVersioned *self) {
    (void)self;
    g_err_dlpack_deleter_calls++;
}

/* SGD-style donation step kernel: (w, dx) -> w + dx (aliasing input 0 -> output 0) */
static const char MLIR_DONATE_STEP[] =
    "module @donate_step {\n"
    "  func.func @main(%arg0: tensor<64x64xf32>, %arg1: tensor<64x64xf32>) -> (tensor<64x64xf32>) {\n"
    "    %v0 = stablehlo.add %arg0, %arg1 : tensor<64x64xf32>\n"
    "    return %v0 : tensor<64x64xf32>\n"
    "  }\n"
    "}\n";

static KtKernelSpec make_spec(const char *name, const char *mlir,
                              uint32_t nin, uint32_t nout, uint32_t has_guard,
                              const KaAliasPair *aliases, uint32_t n_aliases) {
    KtKernelSpec s;
    memset(&s, 0, sizeof s);
    s.name = name;
    s.mlir_utf8 = mlir;
    s.mlir_len = (uint64_t)strlen(mlir);
    s.n_inputs = nin;
    s.n_user_outputs = nout;
    s.has_guard = has_guard;
    s.aliases = aliases;
    s.n_aliases = n_aliases;
    return s;
}

/* =========================================================================
 * 1. Verified Loader & Fault-Injection Mock Tests
 * ========================================================================= */

typedef struct {
    KtDevicePin pin;
    const char *dev_name;
    int32_t     expect_err_code;
    const char *expect_substr;
} OpenFailCase;

static void run_open_fail(KtCtx *c, void *arg) {
    const OpenFailCase *fc = (const OpenFailCase *)arg;
    kt_device_register_pins(c, &fc->pin, 1u);
    KtDeviceSession *dev = NULL;
    KtHeader *err = NULL;
    int32_t st = kt_device_open(c, fc->dev_name, &dev, &err);
    if (st != fc->expect_err_code) { fprintf(stderr, "dev=%s got st=%d want=%d msg=%s\n", fc->dev_name, st, fc->expect_err_code, err ? err_cstr(err) : "(null)"); abort(); }
    CHECK(dev == NULL);
    CHECK(err != NULL);
    const char *msg = err_cstr(err);
    if (!strstr(msg, fc->expect_substr)) {
        fprintf(stderr, "Expected error containing '%s', got '%s'\n", fc->expect_substr, msg);
        abort();
    }
    kt_drop(c, err);
}

static void run_bad_guard_byte_trap(KtCtx *c, void *arg) {
    const KtDevicePin *pin = (const KtDevicePin *)arg;
    kt_device_register_pins(c, pin, 1u);
    KtDeviceSession *dev = NULL; KtHeader *err = NULL;
    CHECK(kt_device_open(c, "badguard", &dev, &err) == KT_DEV_ERR_OK);
    KtKernelSpec sp = make_spec("gather", MLIR_GATHER_GUARDED, 2u, 1u, 1u, NULL, 0u);
    KtDeviceProgram *prog = NULL;
    CHECK(kt_device_compile(c, dev, &sp, &prog, &err) == KT_DEV_ERR_OK);
    float src[8] = {1,2,3,4,5,6,7,8};
    int64_t idx[3] = {0, 1, 2};
    int64_t sd[2] = {4, 2}, id[1] = {3};
    KtTensor *hs = kt_tensor_from_data(c, KT_DTYPE_F32, 2u, sd, src, sizeof src);
    KtTensor *hi = kt_tensor_from_data(c, KT_DTYPE_I64, 1u, id, idx, sizeof idx);
    KtDeviceTensor *ds = NULL, *di = NULL, *dout = NULL;
    CHECK(kt_device_upload(c, dev, hs, &ds, &err) == KT_DEV_ERR_OK);
    CHECK(kt_device_upload(c, dev, hi, &di, &err) == KT_DEV_ERR_OK);
    KtDeviceTensor *ins[2] = { ds, di };
    uint8_t own[2] = { 1u, 1u };
    /* Must trap KT_ERR_INVALID when plugin returns guard byte 0x02! */
    (void)kt_device_run(c, dev, prog, ins, own, 2u, &dout, 1u, &err);
    CHECK(0 && "unreachable: bad guard byte must trap");
}

static void run_hung_fence_quarantine(KtCtx *c, void *arg) {
    const KtDevicePin *pin = (const KtDevicePin *)arg;
    kt_device_register_pins(c, pin, 1u);
    KtDeviceSession *dev = NULL; KtHeader *err = NULL;
    CHECK(kt_device_open(c, "hung", &dev, &err) == KT_DEV_ERR_OK);
    KtKernelSpec sp = make_spec("mm", MLIR_MATMUL_F32, 2u, 1u, 0u, NULL, 0u);
    KtDeviceProgram *prog = NULL;
    CHECK(kt_device_compile(c, dev, &sp, &prog, &err) == KT_DEV_ERR_OK);
    float a[6] = {1,2,3,4,5,6}, b[6] = {1,0,0,1,1,1};
    int64_t da[2] = {2, 3}, db[2] = {3, 2};
    KtTensor *ha = kt_tensor_from_data(c, KT_DTYPE_F32, 2u, da, a, sizeof a);
    KtTensor *hb = kt_tensor_from_data(c, KT_DTYPE_F32, 2u, db, b, sizeof b);
    KtDeviceTensor *da_t = NULL, *db_t = NULL, *out_t = NULL;
    CHECK(kt_device_upload(c, dev, ha, &da_t, &err) == KT_DEV_ERR_OK);
    CHECK(kt_device_upload(c, dev, hb, &db_t, &err) == KT_DEV_ERR_OK);
    KtDeviceTensor *ins[2] = { da_t, db_t };
    uint8_t own[2] = { 1u, 1u };
    CHECK(kt_device_run(c, dev, prog, ins, own, 2u, &out_t, 1u, &err) == KT_DEV_ERR_OK);
    /* Sync fails with KT_DEV_ERR_LOST (timeout), then trap triggers quarantine without UAF! */
    int32_t sst = kt_device_sync(c, dev, &err);
    CHECK(sst == KT_DEV_ERR_LOST);
    kt_drop(c, err);
    kt_trap(c, KT_ERR_EXPLICIT, 0, "trap while driver hung");
}

static void run_mock_oom(KtCtx *c, void *arg) {
    const KtDevicePin *pin = (const KtDevicePin *)arg;
    kt_device_register_pins(c, pin, 1u);
    KtDeviceSession *dev = NULL; KtHeader *err = NULL;
    CHECK(kt_device_open(c, "oom", &dev, &err) == KT_DEV_ERR_OK);
    float v[4] = {1,2,3,4};
    int64_t d[1] = {4};
    KtTensor *ht = kt_tensor_from_data(c, KT_DTYPE_F32, 1u, d, v, sizeof v);
    KtDeviceTensor *dt = NULL;
    CHECK(kt_device_upload(c, dev, ht, &dt, &err) == KT_DEV_ERR_OOM);
    CHECK(dt == NULL && err != NULL);
    kt_drop(c, err);
    kt_drop(c, &ht->h);
    kt_device_close(c, dev);
}

static void test_verified_loader_and_mocks(void) {
    char tmp_dir[PATH_MAX];
#if defined(__APPLE__)
    snprintf(tmp_dir, sizeof tmp_dir, "/private/tmp/ker_v11_loader_test_%ld", (long)getpid());
#else
    snprintf(tmp_dir, sizeof tmp_dir, "/tmp/ker_v11_loader_test_%ld", (long)getpid());
#endif
    CHECK(mkdir(tmp_dir, 0755) == 0);
    CHECK(chmod(tmp_dir, 0755) == 0);

    /* 1. Tampered byte -> E_DEVICE_PLUGIN_DIGEST_MISMATCH */
    char tampered[PATH_MAX + 64];
    snprintf(tampered, sizeof tampered, "%s/tampered.dylib", tmp_dir);
    copy_file(g_mock_path, tampered, 0755);
    int fd = open(tampered, O_RDWR);
    CHECK(fd >= 0);
    uint8_t byte0 = 0;
    CHECK(read(fd, &byte0, 1) == 1);
    byte0 ^= 0xFFu;
    CHECK(lseek(fd, 0, SEEK_SET) == 0 && write(fd, &byte0, 1) == 1);
    close(fd);
    {
        OpenFailCase fc = {
            .pin = { "tampered", tampered, g_mock_sha, NULL, NULL, NULL, NULL, "mock:ok", NULL, 1u },
            .dev_name = "tampered",
            .expect_err_code = KT_DEV_ERR_PLUGIN,
            .expect_substr = "E_DEVICE_PLUGIN_DIGEST_MISMATCH"
        };
        KtCtx *c = kt_ctx_new();
        CHECK(kt_ctx_run(c, run_open_fail, &fc) == K_OK);
        kt_ctx_free(c);
    }

    /* 2. Symlinked plugin -> E_DEVICE_PLUGIN_SYMLINK */
    char sym_file[PATH_MAX + 64];
    snprintf(sym_file, sizeof sym_file, "%s/sym_mock.dylib", tmp_dir);
    CHECK(symlink(g_mock_path, sym_file) == 0);
    {
        OpenFailCase fc = {
            .pin = { "sym", sym_file, g_mock_sha, NULL, NULL, NULL, NULL, "mock:ok", NULL, 1u },
            .dev_name = "sym",
            .expect_err_code = KT_DEV_ERR_PLUGIN,
            .expect_substr = "E_DEVICE_PLUGIN_SYMLINK"
        };
        KtCtx *c = kt_ctx_new();
        CHECK(kt_ctx_run(c, run_open_fail, &fc) == K_OK);
        kt_ctx_free(c);
    }

    /* 3. Group/world-writable file -> E_DEVICE_PLUGIN_MUTABLE */
    char mut_file[PATH_MAX + 64];
    snprintf(mut_file, sizeof mut_file, "%s/mutable.dylib", tmp_dir);
    copy_file(g_mock_path, mut_file, 0777);
    {
        OpenFailCase fc = {
            .pin = { "mutf", mut_file, g_mock_sha, NULL, NULL, NULL, NULL, "mock:ok", NULL, 1u },
            .dev_name = "mutf",
            .expect_err_code = KT_DEV_ERR_PLUGIN,
            .expect_substr = "E_DEVICE_PLUGIN_MUTABLE"
        };
        KtCtx *c = kt_ctx_new();
        CHECK(kt_ctx_run(c, run_open_fail, &fc) == K_OK);
        kt_ctx_free(c);
    }

    /* 4. Group/world-writable directory -> E_DEVICE_PLUGIN_MUTABLE */
    char mut_dir[PATH_MAX + 64], mut_dir_file[PATH_MAX + 128];
    snprintf(mut_dir, sizeof mut_dir, "%s/world_dir", tmp_dir);
    CHECK(mkdir(mut_dir, 0777) == 0);
    CHECK(chmod(mut_dir, 0777) == 0);
    snprintf(mut_dir_file, sizeof mut_dir_file, "%s/ok.dylib", mut_dir);
    copy_file(g_mock_path, mut_dir_file, 0755);
    {
        OpenFailCase fc = {
            .pin = { "mutd", mut_dir_file, g_mock_sha, NULL, NULL, NULL, NULL, "mock:ok", NULL, 1u },
            .dev_name = "mutd",
            .expect_err_code = KT_DEV_ERR_PLUGIN,
            .expect_substr = "E_DEVICE_PLUGIN_MUTABLE"
        };
        KtCtx *c = kt_ctx_new();
        CHECK(kt_ctx_run(c, run_open_fail, &fc) == K_OK);
        kt_ctx_free(c);
    }

    /* 5. Unpinned device name -> E_DEVICE_PLUGIN_UNPINNED */
    {
        OpenFailCase fc = {
            .pin = { "other", g_mock_path, g_mock_sha, NULL, NULL, NULL, NULL, "mock:ok", NULL, 1u },
            .dev_name = "not_in_caps",
            .expect_err_code = KT_DEV_ERR_PLUGIN,
            .expect_substr = "E_DEVICE_PLUGIN_UNPINNED"
        };
        KtCtx *c = kt_ctx_new();
        CHECK(kt_ctx_run(c, run_open_fail, &fc) == K_OK);
        kt_ctx_free(c);
    }

    /* 6. ABI version mismatch -> E_DEVICE_PLUGIN_ABI */
    {
        OpenFailCase fc = {
            .pin = { "badabi", g_bad_abi_path, g_bad_abi_sha, NULL, NULL, NULL, NULL, "mock:ok", NULL, 1u },
            .dev_name = "badabi",
            .expect_err_code = KT_DEV_ERR_PLUGIN,
            .expect_substr = "E_DEVICE_PLUGIN_ABI"
        };
        KtCtx *c = kt_ctx_new();
        CHECK(kt_ctx_run(c, run_open_fail, &fc) == K_OK);
        kt_ctx_free(c);
    }

    /* 7. Lying i64 guard canary -> E_DEVICE_PLUGIN_PROTOCOL at open */
    {
        OpenFailCase fc = {
            .pin = { "lying", g_mock_path, g_mock_sha, NULL, NULL, NULL, NULL, "mock:lying_canary", NULL, 1u },
            .dev_name = "lying",
            .expect_err_code = KT_DEV_ERR_PLUGIN,
            .expect_substr = "E_DEVICE_PLUGIN_PROTOCOL"
        };
        KtCtx *c = kt_ctx_new();
        CHECK(kt_ctx_run(c, run_open_fail, &fc) == K_OK);
        kt_ctx_free(c);
    }

    /* 8. Lying F16 accumulation probe (2048 != 4096) -> E_DEVICE_PLUGIN_PROTOCOL at open */
    {
        OpenFailCase fc = {
            .pin = { "badf16", g_mock_path, g_mock_sha, NULL, NULL, NULL, NULL, "mock:bad_f16_acc", NULL, 1u },
            .dev_name = "badf16",
            .expect_err_code = KT_DEV_ERR_PLUGIN,
            .expect_substr = "E_DEVICE_PLUGIN_PROTOCOL"
        };
        KtCtx *c = kt_ctx_new();
        CHECK(kt_ctx_run(c, run_open_fail, &fc) == K_OK);
        kt_ctx_free(c);
    }

    /* 9. Bad guard byte (0x02) -> traps KT_ERR_INVALID */
    {
        KtDevicePin pin = { "badguard", g_mock_path, g_mock_sha, NULL, NULL, NULL, NULL, "mock:bad_guard_byte", NULL, 1u };
        KtCtx *c = kt_ctx_new();
        CHECK(kt_ctx_run(c, run_bad_guard_byte_trap, &pin) == K_TRAP);
        uint32_t code = 0; const char *msg = NULL;
        CHECK(kt_ctx_error(c, &code, NULL, &msg));
        CHECK(code == KT_ERR_INVALID);
        KaStats st; kt_device_ctx_stats(c, &st);
        CHECK(st.live_buffers == 0u && st.live_programs == 0u && st.live_bytes == 0u);
        kt_ctx_free(c);
    }

    /* 10. Hung fence -> zombie quarantine without UAF or crash */
    {
        KtDevicePin pin = { "hung", g_mock_path, g_mock_sha, NULL, NULL, NULL, NULL, "mock:hung_fence", NULL, 1u };
        KtCtx *c = kt_ctx_new();
        CHECK(kt_ctx_run(c, run_hung_fence_quarantine, &pin) == K_TRAP);
        kt_ctx_free(c);
    }

    /* 11. Simulated OOM -> KT_DEV_ERR_OOM */
    {
        KtDevicePin pin = { "oom", g_mock_path, g_mock_sha, NULL, NULL, NULL, NULL, "mock:oom", NULL, 1u };
        KtCtx *c = kt_ctx_new();
        CHECK(kt_ctx_run(c, run_mock_oom, &pin) == K_OK);
        kt_ctx_free(c);
    }

    /* Clean up temp test files via POSIX unlink/rmdir */
    unlink(tampered);
    unlink(sym_file);
    unlink(mut_file);
    unlink(mut_dir_file);
    rmdir(mut_dir);
    rmdir(tmp_dir);
    puts("PASS 1/5: Verified loader (tamper/symlink/mutable-file/mutable-dir/unpinned/ABI/canaries/bad-guard/quarantine/OOM)");
}

/* =========================================================================
 * Cross-Thread Detached DLPack Dropper
 * ========================================================================= */

typedef struct {
    DLManagedTensorVersioned *dlm;
    DLDeviceType              expect_dev;
    int                       expect_read_only;
} ForeignDropArg;

static void *foreign_drop_thread(void *p) {
    ForeignDropArg *a = (ForeignDropArg *)p;
    CHECK(a->dlm != NULL);
    CHECK(a->dlm->version.major == DLPACK_MAJOR_VERSION);
    CHECK(a->dlm->dl_tensor.device.device_type == a->expect_dev);
    if (a->expect_read_only) {
        CHECK((a->dlm->flags & DLPACK_FLAG_BITMASK_READ_ONLY) != 0u);
    }
    CHECK(a->dlm->dl_tensor.data != NULL);
    if (a->expect_dev == kDLCPU) {
        /* Safe to read detached CPU payload on foreign pthread after kt_ctx_free! */
        const float *f = (const float *)a->dlm->dl_tensor.data;
        CHECK_NEAR(f[0], 1.5f, 1e-6);
    }
    void (*del)(DLManagedTensorVersioned *) = a->dlm->deleter;
    CHECK(del != NULL);
    a->dlm->deleter = NULL;
    del(a->dlm);
    return NULL;
}

/* =========================================================================
 * Shared Backend Conformance Suite (reference, pjrt_ref, metal)
 * ========================================================================= */

typedef struct {
    KtDevicePin pins[2];
    size_t      npins;
    const char *dev_name;
    int         supports_f64;
    int         expect_metal_dlpack;
    int         check_pool_reuses;
    double      tol;
} BackendCfg;

typedef struct {
    const BackendCfg *cfg;
    int64_t           bad_idx;
} GatherTrapArg;

static void run_gather_oob_trap(KtCtx *c, void *arg) {
    const GatherTrapArg *ta = (const GatherTrapArg *)arg;
    kt_device_register_pins(c, ta->cfg->pins, ta->cfg->npins);
    KtDeviceSession *dev = NULL; KtHeader *err = NULL;
    CHECK(kt_device_open(c, ta->cfg->dev_name, &dev, &err) == KT_DEV_ERR_OK);
    KtKernelSpec sp = make_spec("gather", MLIR_GATHER_GUARDED, 2u, 1u, 1u, NULL, 0u);
    KtDeviceProgram *prog = NULL;
    CHECK(kt_device_compile(c, dev, &sp, &prog, &err) == KT_DEV_ERR_OK);
    float src[8] = {10,11,20,21,30,31,40,41};
    int64_t idx[3] = { 1, ta->bad_idx, 2 };
    int64_t sd[2] = {4, 2}, id[1] = {3};
    KtTensor *hs = kt_tensor_from_data(c, KT_DTYPE_F32, 2u, sd, src, sizeof src);
    KtTensor *hi = kt_tensor_from_data(c, KT_DTYPE_I64, 1u, id, idx, sizeof idx);
    KtDeviceTensor *ds = NULL, *di = NULL, *dout = NULL;
    CHECK(kt_device_upload(c, dev, hs, &ds, &err) == KT_DEV_ERR_OK);
    CHECK(kt_device_upload(c, dev, hi, &di, &err) == KT_DEV_ERR_OK);
    KtDeviceTensor *ins[2] = { ds, di };
    uint8_t own[2] = { 1u, 1u };
    (void)kt_device_run(c, dev, prog, ins, own, 2u, &dout, 1u, &err);
    CHECK(0 && "unreachable: OOB gather must trap KT_ERR_BOUNDS");
}

static void run_midflight_trap(KtCtx *c, void *arg) {
    const BackendCfg *cfg = (const BackendCfg *)arg;
    kt_device_register_pins(c, cfg->pins, cfg->npins);
    KtDeviceSession *dev = NULL; KtHeader *err = NULL;
    int32_t _ost = kt_device_open(c, cfg->dev_name, &dev, &err); if (_ost != KT_DEV_ERR_OK) { fprintf(stderr, "OPEN %s FAILED st=%d msg=%s\n", cfg->dev_name, _ost, err ? err_cstr(err) : "(null)"); abort(); }
    KtKernelSpec sp = make_spec("step", MLIR_DONATE_STEP, 2u, 1u, 0u, NULL, 0u);
    KtDeviceProgram *prog = NULL;
    CHECK(kt_device_compile(c, dev, &sp, &prog, &err) == KT_DEV_ERR_OK);
    int64_t d[2] = {64, 64};
    KtTensor *hw = kt_tensor_full_f64(c, KT_DTYPE_F32, 2u, d, 1.0);
    KtTensor *hx = kt_tensor_full_f64(c, KT_DTYPE_F32, 2u, d, 0.25);
    KtDeviceTensor *dw = NULL, *dx = NULL, *out = NULL;
    CHECK(kt_device_upload(c, dev, hw, &dw, &err) == KT_DEV_ERR_OK);
    CHECK(kt_device_upload(c, dev, hx, &dx, &err) == KT_DEV_ERR_OK);
    KtDeviceTensor *ins[2] = { dw, dx };
    uint8_t own[2] = { 0u, 0u };
    CHECK(kt_device_run(c, dev, prog, ins, own, 2u, &out, 1u, &err) == KT_DEV_ERR_OK);
    /* Trap mid-flight with live buffers, programs, and async fence in flight! */
    kt_trap(c, KT_ERR_EXPLICIT, 0, "simulated mid-flight trap");
}

typedef struct {
    const BackendCfg          *cfg;
    DLManagedTensorVersioned  *exported_dlm;
} DetachedExportArg;

static void run_detached_dlpack_export(KtCtx *c, void *arg) {
    DetachedExportArg *ea = (DetachedExportArg *)arg;
    kt_device_register_pins(c, ea->cfg->pins, ea->cfg->npins);
    KtDeviceSession *dev = NULL; KtHeader *err = NULL;
    CHECK(kt_device_open(c, ea->cfg->dev_name, &dev, &err) == KT_DEV_ERR_OK);
    float vals[4] = { 1.5f, 2.5f, 3.5f, 4.5f };
    int64_t dims[1] = { 4 };
    KtTensor *ht = kt_tensor_from_data(c, KT_DTYPE_F32, 1u, dims, vals, sizeof vals);
    KtDeviceTensor *dt = NULL;
    CHECK(kt_device_upload(c, dev, ht, &dt, &err) == KT_DEV_ERR_OK);
    kt_drop(c, &ht->h);

    /* Export force_copy=0 (READ_ONLY pinned view!) */
    CHECK(kt_device_dlpack_export(c, dev, dt, 0, &ea->exported_dlm, &err) == KT_DEV_ERR_OK);
    CHECK(ea->exported_dlm != NULL);
    CHECK((ea->exported_dlm->flags & DLPACK_FLAG_BITMASK_READ_ONLY) != 0u);
    CHECK(ea->exported_dlm->dl_tensor.device.device_type ==
          (ea->cfg->expect_metal_dlpack ? kDLMetal : kDLCPU));

    /* Also test force_copy=1 round-trip import into a new device tensor! */
    DLManagedTensorVersioned *copy_dlm = NULL;
    CHECK(kt_device_dlpack_export(c, dev, dt, 1, &copy_dlm, &err) == KT_DEV_ERR_OK);
    CHECK((copy_dlm->flags & DLPACK_FLAG_BITMASK_IS_COPIED) != 0u);
    KtDeviceTensor *imp = NULL;
    CHECK(kt_device_dlpack_import_copy(c, dev, copy_dlm, &imp, &err) == KT_DEV_ERR_OK);
    KtTensor *back = NULL;
    CHECK(kt_device_download(c, dev, imp, &back, &err) == KT_DEV_ERR_OK);
    for (int64_t i = 0; i < 4; i++) {
        CHECK_NEAR(kt_tensor_get_f64(c, back, &i), vals[i], 1e-6);
    }
    kt_drop(c, &back->h);
    kt_dev_tensor_drop(c, imp);

    /* Verify externally pinned READ_ONLY export disables donation (donations_miss++) */
    {
        static const KaAliasPair alias0 = { 0u, 0u };
        KtKernelSpec sp = make_spec("pin_nodon", MLIR_DONATE_STEP, 2u, 1u, 0u, &alias0, 1u);
        KtDeviceProgram *prog = NULL;
        CHECK(kt_device_compile(c, dev, &sp, &prog, &err) == KT_DEV_ERR_OK);
        int64_t d2[2] = {64, 64};
        KtTensor *hw = kt_tensor_full_f64(c, KT_DTYPE_F32, 2u, d2, 2.0);
        KtTensor *hx = kt_tensor_full_f64(c, KT_DTYPE_F32, 2u, d2, 3.0);
        KtDeviceTensor *dw = NULL, *dx = NULL, *out = NULL;
        CHECK(kt_device_upload(c, dev, hw, &dw, &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_upload(c, dev, hx, &dx, &err) == KT_DEV_ERR_OK);
        kt_drop(c, &hw->h); kt_drop(c, &hx->h);
        DLManagedTensorVersioned *pin_dlm = NULL;
        CHECK(kt_device_dlpack_export(c, dev, dw, 0, &pin_dlm, &err) == KT_DEV_ERR_OK);
        KaStats sb; kt_device_ctx_stats(c, &sb);
        KtDeviceTensor *ins[2] = { dw, dx }; uint8_t own[2] = { 1u, 1u };
        CHECK(kt_device_run(c, dev, prog, ins, own, 2u, &out, 1u, &err) == KT_DEV_ERR_OK);
        KaStats sa; kt_device_ctx_stats(c, &sa);
        CHECK(sa.donations_hit == sb.donations_hit);
        CHECK(sa.donations_miss == sb.donations_miss + 1u);
        kt_dev_tensor_drop(c, out);
        kt_device_program_release(c, prog);
        pin_dlm->deleter(pin_dlm);
    }

    /* Drop dt and close device BEFORE returning; exported_dlm must survive! */
    kt_dev_tensor_drop(c, dt);
    kt_device_close(c, dev);
}

static void run_backend_conformance(KtCtx *c, void *arg) {
    const BackendCfg *cfg = (const BackendCfg *)arg;
    kt_device_register_pins(c, cfg->pins, cfg->npins);

    KtDeviceSession *dev = NULL, *ref = NULL;
    KtHeader *err = NULL;
    int32_t _ost = kt_device_open(c, cfg->dev_name, &dev, &err); if (_ost != KT_DEV_ERR_OK) { fprintf(stderr, "OPEN %s FAILED st=%d msg=%s\n", cfg->dev_name, _ost, err ? err_cstr(err) : "(null)"); abort(); }
    CHECK(kt_device_open(c, "reference", &ref, &err) == KT_DEV_ERR_OK);

    KtHeader *info = kt_device_info(c, dev);
    CHECK(info != NULL && strlen(err_cstr(info)) > 0u);
    kt_drop(c, info);

    /* --- A. F64 check (accepted on reference/pjrt_ref, HARD REJECTED on metal!) --- */
    {
        double a[4] = { 1.25, -2.5, 3.75, 4.0 }, b[4] = { 0.5, 1.5, -0.75, 2.0 };
        int64_t d[1] = { 4 };
        KtTensor *ha = kt_tensor_from_data(c, KT_DTYPE_F64, 1u, d, a, sizeof a);
        KtTensor *hb = kt_tensor_from_data(c, KT_DTYPE_F64, 1u, d, b, sizeof b);
        KtKernelSpec sp = make_spec("f64_add", MLIR_F64_ADD, 2u, 1u, 0u, NULL, 0u);
        KtDeviceProgram *prog = NULL;
        int32_t cst = kt_device_compile(c, dev, &sp, &prog, &err);
        if (!cfg->supports_f64) {
            CHECK(cst == KT_DEV_ERR_DTYPE);
            CHECK(prog == NULL && err != NULL);
            kt_drop(c, err); err = NULL;
            KtDeviceTensor *da = NULL;
            CHECK(kt_device_upload(c, dev, ha, &da, &err) == KT_DEV_ERR_DTYPE);
            CHECK(da == NULL && err != NULL);
            kt_drop(c, err); err = NULL;
        } else {
            CHECK(cst == KT_DEV_ERR_OK);
            KtDeviceTensor *da = NULL, *db = NULL, *dout = NULL;
            CHECK(kt_device_upload(c, dev, ha, &da, &err) == KT_DEV_ERR_OK);
            CHECK(kt_device_upload(c, dev, hb, &db, &err) == KT_DEV_ERR_OK);
            KtDeviceTensor *ins[2] = { da, db };
            uint8_t own[2] = { 1u, 1u };
            CHECK(kt_device_run(c, dev, prog, ins, own, 2u, &dout, 1u, &err) == KT_DEV_ERR_OK);
            KtTensor *ho = NULL;
            CHECK(kt_device_download(c, dev, dout, &ho, &err) == KT_DEV_ERR_OK);
            for (int64_t i = 0; i < 4; i++) {
                CHECK_NEAR(kt_tensor_get_f64(c, ho, &i), a[i] + b[i], 1e-12);
            }
            kt_drop(c, &ho->h);
            kt_dev_tensor_drop(c, dout);
            kt_device_program_release(c, prog);
        }
        kt_drop(c, &ha->h); kt_drop(c, &hb->h);
    }

    /* --- B. Matmul F32 + BMM BF16 + F16 ops --- */
    {
        float a[6] = {1,2,3,4,5,6}, b[6] = {7,8,9,10,11,12};
        int64_t da[2] = {2, 3}, db[2] = {3, 2};
        KtTensor *ha = kt_tensor_from_data(c, KT_DTYPE_F32, 2u, da, a, sizeof a);
        KtTensor *hb = kt_tensor_from_data(c, KT_DTYPE_F32, 2u, db, b, sizeof b);
        KtKernelSpec sp = make_spec("mm", MLIR_MATMUL_F32, 2u, 1u, 0u, NULL, 0u);
        KtDeviceProgram *p_dev = NULL, *p_ref = NULL;
        CHECK(kt_device_compile(c, dev, &sp, &p_dev, &err) == KT_DEV_ERR_OK);
        /* Verify per-session compile cache hit */
        KtDeviceProgram *p_dev2 = NULL;
        CHECK(kt_device_compile(c, dev, &sp, &p_dev2, &err) == KT_DEV_ERR_OK);
        CHECK(p_dev2 == p_dev);
        kt_device_program_release(c, p_dev2);

        CHECK(kt_device_compile(c, ref, &sp, &p_ref, &err) == KT_DEV_ERR_OK);
        KtDeviceTensor *da1=NULL,*db1=NULL,*do1=NULL, *da2=NULL,*db2=NULL,*do2=NULL;
        CHECK(kt_device_upload(c, dev, ha, &da1, &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_upload(c, dev, hb, &db1, &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_upload(c, ref, ha, &da2, &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_upload(c, ref, hb, &db2, &err) == KT_DEV_ERR_OK);
        KtDeviceTensor *in1[2] = { da1, db1 }, *in2[2] = { da2, db2 };
        uint8_t own[2] = { 1u, 1u };
        CHECK(kt_device_run(c, dev, p_dev, in1, own, 2u, &do1, 1u, &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_run(c, ref, p_ref, in2, own, 2u, &do2, 1u, &err) == KT_DEV_ERR_OK);
        KtTensor *ho1 = NULL, *ho2 = NULL;
        CHECK(kt_device_download(c, dev, do1, &ho1, &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_download(c, ref, do2, &ho2, &err) == KT_DEV_ERR_OK);
        for (int64_t r = 0; r < 2; r++) {
            for (int64_t k = 0; k < 2; k++) {
                int64_t co[2] = { r, k };
                CHECK_NEAR(kt_tensor_get_f64(c, ho1, co), kt_tensor_get_f64(c, ho2, co), cfg->tol);
            }
        }
        kt_drop(c, &ho1->h); kt_drop(c, &ho2->h);
        kt_dev_tensor_drop(c, do1); kt_dev_tensor_drop(c, do2);
        kt_device_program_release(c, p_dev); kt_device_program_release(c, p_ref);
        kt_drop(c, &ha->h); kt_drop(c, &hb->h);
    }

    /* BF16 batched matmul */
    {
        int64_t da[3] = {2, 2, 3}, db[3] = {2, 3, 2};
        uint16_t a[12], b[12];
        for (int i = 0; i < 12; i++) {
            a[i] = kt_f32_to_bf16((float)(i + 1) * 0.5f);
            b[i] = kt_f32_to_bf16((float)(12 - i) * 0.25f);
        }
        KtTensor *ha = kt_tensor_from_data(c, KT_DTYPE_BF16, 3u, da, a, sizeof a);
        KtTensor *hb = kt_tensor_from_data(c, KT_DTYPE_BF16, 3u, db, b, sizeof b);
        KtKernelSpec sp = make_spec("bmm_bf16", MLIR_BMM_BF16, 2u, 1u, 0u, NULL, 0u);
        KtDeviceProgram *p_dev = NULL, *p_ref = NULL;
        CHECK(kt_device_compile(c, dev, &sp, &p_dev, &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_compile(c, ref, &sp, &p_ref, &err) == KT_DEV_ERR_OK);
        KtDeviceTensor *da1=NULL,*db1=NULL,*do1=NULL, *da2=NULL,*db2=NULL,*do2=NULL;
        CHECK(kt_device_upload(c, dev, ha, &da1, &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_upload(c, dev, hb, &db1, &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_upload(c, ref, ha, &da2, &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_upload(c, ref, hb, &db2, &err) == KT_DEV_ERR_OK);
        KtDeviceTensor *in1[2] = { da1, db1 }, *in2[2] = { da2, db2 };
        uint8_t own[2] = { 1u, 1u };
        CHECK(kt_device_run(c, dev, p_dev, in1, own, 2u, &do1, 1u, &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_run(c, ref, p_ref, in2, own, 2u, &do2, 1u, &err) == KT_DEV_ERR_OK);
        KtTensor *ho1 = NULL, *ho2 = NULL;
        CHECK(kt_device_download(c, dev, do1, &ho1, &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_download(c, ref, do2, &ho2, &err) == KT_DEV_ERR_OK);
        for (int64_t bi = 0; bi < 2; bi++)
            for (int64_t r = 0; r < 2; r++)
                for (int64_t k = 0; k < 2; k++) {
                    int64_t co[3] = { bi, r, k };
                    CHECK_NEAR(kt_tensor_get_f64(c, ho1, co), kt_tensor_get_f64(c, ho2, co), 0.25);
                }
        kt_drop(c, &ho1->h); kt_drop(c, &ho2->h);
        kt_dev_tensor_drop(c, do1); kt_dev_tensor_drop(c, do2);
        kt_device_program_release(c, p_dev); kt_device_program_release(c, p_ref);
        kt_drop(c, &ha->h); kt_drop(c, &hb->h);
    }

    /* F16 elementwise */
    {
        int64_t d[1] = {4};
        uint16_t a[4] = { kt_f32_to_f16(1.0f), kt_f32_to_f16(-2.0f), kt_f32_to_f16(3.5f), kt_f32_to_f16(0.5f) };
        uint16_t b[4] = { kt_f32_to_f16(0.5f), kt_f32_to_f16(4.0f), kt_f32_to_f16(-1.5f), kt_f32_to_f16(2.5f) };
        KtTensor *ha = kt_tensor_from_data(c, KT_DTYPE_F16, 1u, d, a, sizeof a);
        KtTensor *hb = kt_tensor_from_data(c, KT_DTYPE_F16, 1u, d, b, sizeof b);
        KtKernelSpec sp = make_spec("f16_ops", MLIR_F16_ADD_MUL, 2u, 1u, 0u, NULL, 0u);
        KtDeviceProgram *p_dev = NULL;
        CHECK(kt_device_compile(c, dev, &sp, &p_dev, &err) == KT_DEV_ERR_OK);
        KtDeviceTensor *da=NULL,*db=NULL,*dout=NULL;
        CHECK(kt_device_upload(c, dev, ha, &da, &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_upload(c, dev, hb, &db, &err) == KT_DEV_ERR_OK);
        KtDeviceTensor *ins[2] = { da, db }; uint8_t own[2] = { 1u, 1u };
        CHECK(kt_device_run(c, dev, p_dev, ins, own, 2u, &dout, 1u, &err) == KT_DEV_ERR_OK);
        KtTensor *ho = NULL;
        CHECK(kt_device_download(c, dev, dout, &ho, &err) == KT_DEV_ERR_OK);
        double want[4] = { 3.0, 4.0, 4.0, 6.0 };
        for (int64_t i = 0; i < 4; i++) CHECK_NEAR(kt_tensor_get_f64(c, ho, &i), want[i], 1e-2);
        kt_drop(c, &ho->h); kt_dev_tensor_drop(c, dout); kt_device_program_release(c, p_dev);
        kt_drop(c, &ha->h); kt_drop(c, &hb->h);
    }

    /* --- C. Conv2d forward + BackInput + BackWeight matching CPU reference --- */
    {
        float x[32], w[36], gy[8];
        for (int i = 0; i < 32; i++) x[i] = (float)((i % 7) - 3) * 0.25f;
        for (int i = 0; i < 36; i++) w[i] = (float)((i % 5) - 2) * 0.2f;
        for (int i = 0; i < 8; i++)  gy[i] = (float)(i + 1) * 0.1f;
        int64_t dx[4] = {1,2,4,4}, dw[4] = {2,2,3,3}, dg[4] = {1,2,2,2};
        KtTensor *hx = kt_tensor_from_data(c, KT_DTYPE_F32, 4u, dx, x, sizeof x);
        KtTensor *hw = kt_tensor_from_data(c, KT_DTYPE_F32, 4u, dw, w, sizeof w);
        KtTensor *hg = kt_tensor_from_data(c, KT_DTYPE_F32, 4u, dg, gy, sizeof gy);
        KtKernelSpec sp = make_spec("conv", MLIR_CONV2D_FWD_BWD, 3u, 3u, 0u, NULL, 0u);
        KtDeviceProgram *p_dev = NULL, *p_ref = NULL;
        CHECK(kt_device_compile(c, dev, &sp, &p_dev, &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_compile(c, ref, &sp, &p_ref, &err) == KT_DEV_ERR_OK);
        KtDeviceTensor *in1[3], *in2[3], *out1[3], *out2[3];
        CHECK(kt_device_upload(c, dev, hx, &in1[0], &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_upload(c, dev, hw, &in1[1], &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_upload(c, dev, hg, &in1[2], &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_upload(c, ref, hx, &in2[0], &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_upload(c, ref, hw, &in2[1], &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_upload(c, ref, hg, &in2[2], &err) == KT_DEV_ERR_OK);
        uint8_t own[3] = { 1u, 1u, 1u };
        CHECK(kt_device_run(c, dev, p_dev, in1, own, 3u, out1, 3u, &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_run(c, ref, p_ref, in2, own, 3u, out2, 3u, &err) == KT_DEV_ERR_OK);
        for (int o = 0; o < 3; o++) {
            KtTensor *h1 = NULL, *h2 = NULL;
            CHECK(kt_device_download(c, dev, out1[o], &h1, &err) == KT_DEV_ERR_OK);
            CHECK(kt_device_download(c, ref, out2[o], &h2, &err) == KT_DEV_ERR_OK);
            const float *p1 = (const float *)h1->storage->data;
            const float *p2 = (const float *)h2->storage->data;
            uint64_t n = kt_tensor_numel(h1);
            CHECK(n == kt_tensor_numel(h2));
            for (uint64_t i = 0; i < n; i++) CHECK_NEAR(p1[i], p2[i], 1e-4);
            kt_drop(c, &h1->h); kt_drop(c, &h2->h);
            kt_dev_tensor_drop(c, out1[o]); kt_dev_tensor_drop(c, out2[o]);
        }
        kt_device_program_release(c, p_dev); kt_device_program_release(c, p_ref);
        kt_drop(c, &hx->h); kt_drop(c, &hw->h); kt_drop(c, &hg->h);
    }

    /* --- D. Softmax + LayerNorm + Select + Compare + Convert + Slice + Concat --- */
    {
        float x[8] = { -1.5f, 0.5f, 2.0f, -0.25f, 3.0f, -2.0f, 0.0f, 1.0f };
        float g[4] = { 1.0f, 1.5f, 0.5f, 2.0f }, b[4] = { 0.1f, -0.2f, 0.3f, 0.0f };
        int64_t dx[2] = {2, 4}, d1[1] = {4};
        KtTensor *hx = kt_tensor_from_data(c, KT_DTYPE_F32, 2u, dx, x, sizeof x);
        KtTensor *hg = kt_tensor_from_data(c, KT_DTYPE_F32, 1u, d1, g, sizeof g);
        KtTensor *hb = kt_tensor_from_data(c, KT_DTYPE_F32, 1u, d1, b, sizeof b);
        KtKernelSpec sp = make_spec("ml_combo", MLIR_ML_COMBO, 3u, 4u, 0u, NULL, 0u);
        KtDeviceProgram *p_dev = NULL, *p_ref = NULL;
        CHECK(kt_device_compile(c, dev, &sp, &p_dev, &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_compile(c, ref, &sp, &p_ref, &err) == KT_DEV_ERR_OK);
        KtDeviceTensor *in1[3], *in2[3], *out1[4], *out2[4];
        CHECK(kt_device_upload(c, dev, hx, &in1[0], &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_upload(c, dev, hg, &in1[1], &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_upload(c, dev, hb, &in1[2], &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_upload(c, ref, hx, &in2[0], &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_upload(c, ref, hg, &in2[1], &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_upload(c, ref, hb, &in2[2], &err) == KT_DEV_ERR_OK);
        uint8_t own[3] = { 1u, 1u, 1u };
        CHECK(kt_device_run(c, dev, p_dev, in1, own, 3u, out1, 4u, &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_run(c, ref, p_ref, in2, own, 3u, out2, 4u, &err) == KT_DEV_ERR_OK);
        for (int o = 0; o < 4; o++) {
            KtTensor *h1 = NULL, *h2 = NULL;
            CHECK(kt_device_download(c, dev, out1[o], &h1, &err) == KT_DEV_ERR_OK);
            CHECK(kt_device_download(c, ref, out2[o], &h2, &err) == KT_DEV_ERR_OK);
            const float *p1 = (const float *)h1->storage->data;
            const float *p2 = (const float *)h2->storage->data;
            for (int i = 0; i < 8; i++) CHECK_NEAR(p1[i], p2[i], 1e-4);
            kt_drop(c, &h1->h); kt_drop(c, &h2->h);
            kt_dev_tensor_drop(c, out1[o]); kt_dev_tensor_drop(c, out2[o]);
        }
        kt_device_program_release(c, p_dev); kt_device_program_release(c, p_ref);
        kt_drop(c, &hx->h); kt_drop(c, &hg->h); kt_drop(c, &hb->h);
    }

    /* --- E. In-bounds Gather --- */
    {
        float src[8] = {10,11,20,21,30,31,40,41};
        int64_t idx[3] = {3, 0, 2};
        int64_t sd[2] = {4, 2}, id[1] = {3};
        KtTensor *hs = kt_tensor_from_data(c, KT_DTYPE_F32, 2u, sd, src, sizeof src);
        KtTensor *hi = kt_tensor_from_data(c, KT_DTYPE_I64, 1u, id, idx, sizeof idx);
        KtKernelSpec sp = make_spec("gather", MLIR_GATHER_GUARDED, 2u, 1u, 1u, NULL, 0u);
        KtDeviceProgram *p_dev = NULL;
        CHECK(kt_device_compile(c, dev, &sp, &p_dev, &err) == KT_DEV_ERR_OK);
        KtDeviceTensor *ds=NULL,*di=NULL,*dout=NULL;
        CHECK(kt_device_upload(c, dev, hs, &ds, &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_upload(c, dev, hi, &di, &err) == KT_DEV_ERR_OK);
        KtDeviceTensor *ins[2] = { ds, di }; uint8_t own[2] = { 1u, 1u };
        CHECK(kt_device_run(c, dev, p_dev, ins, own, 2u, &dout, 1u, &err) == KT_DEV_ERR_OK);
        KtTensor *ho = NULL;
        CHECK(kt_device_download(c, dev, dout, &ho, &err) == KT_DEV_ERR_OK);
        const float *p = (const float *)ho->storage->data;
        float want[6] = {40,41,10,11,30,31};
        for (int i = 0; i < 6; i++) CHECK_NEAR(p[i], want[i], 1e-6);
        kt_drop(c, &ho->h); kt_dev_tensor_drop(c, dout); kt_device_program_release(c, p_dev);
        kt_drop(c, &hs->h); kt_drop(c, &hi->h);
    }

    /* --- F. Deterministic Ordered Duplicate scatter_add: [1e20, -1e20, 1] -> 1.0! --- */
    {
        float base[3] = { 0.0f, 5.0f, 0.0f };
        int64_t idx[3] = { 0, 0, 0 };
        float upd[3] = { 1.0e20f, -1.0e20f, 1.0f };
        int64_t d3[1] = { 3 };
        KtTensor *hb = kt_tensor_from_data(c, KT_DTYPE_F32, 1u, d3, base, sizeof base);
        KtTensor *hi = kt_tensor_from_data(c, KT_DTYPE_I64, 1u, d3, idx, sizeof idx);
        KtTensor *hu = kt_tensor_from_data(c, KT_DTYPE_F32, 1u, d3, upd, sizeof upd);
        KtKernelSpec sp = make_spec("scatter_ord", MLIR_SCATTER_ORDERED, 3u, 1u, 1u, NULL, 0u);
        KtDeviceProgram *p_dev = NULL;
        CHECK(kt_device_compile(c, dev, &sp, &p_dev, &err) == KT_DEV_ERR_OK);
        KtDeviceTensor *db=NULL,*di=NULL,*du=NULL,*dout=NULL;
        CHECK(kt_device_upload(c, dev, hb, &db, &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_upload(c, dev, hi, &di, &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_upload(c, dev, hu, &du, &err) == KT_DEV_ERR_OK);
        KtDeviceTensor *ins[3] = { db, di, du }; uint8_t own[3] = { 1u, 1u, 1u };
        CHECK(kt_device_run(c, dev, p_dev, ins, own, 3u, &dout, 1u, &err) == KT_DEV_ERR_OK);
        KtTensor *ho = NULL;
        CHECK(kt_device_download(c, dev, dout, &ho, &err) == KT_DEV_ERR_OK);
        const float *p = (const float *)ho->storage->data;
        CHECK_NEAR(p[0], 1.0f, 0.0); /* Must be EXACT 1.0f, never 0.0f! */
        CHECK_NEAR(p[1], 5.0f, 0.0);
        CHECK_NEAR(p[2], 0.0f, 0.0);
        kt_drop(c, &ho->h); kt_dev_tensor_drop(c, dout); kt_device_program_release(c, p_dev);
        kt_drop(c, &hb->h); kt_drop(c, &hi->h); kt_drop(c, &hu->h);
    }

    /* --- G. While / Scan cumulative sum --- */
    {
        float init_c[2] = { 1.0f, 10.0f };
        float xs[8] = { 1,2, 3,4, 5,6, 7,8 };
        int64_t dc[1] = {2}, dxs[2] = {4, 2};
        KtTensor *hc = kt_tensor_from_data(c, KT_DTYPE_F32, 1u, dc, init_c, sizeof init_c);
        KtTensor *hxs = kt_tensor_from_data(c, KT_DTYPE_F32, 2u, dxs, xs, sizeof xs);
        KtKernelSpec sp = make_spec("scan", MLIR_WHILE_SCAN, 2u, 1u, 0u, NULL, 0u);
        KtDeviceProgram *p_dev = NULL, *p_ref = NULL;
        CHECK(kt_device_compile(c, dev, &sp, &p_dev, &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_compile(c, ref, &sp, &p_ref, &err) == KT_DEV_ERR_OK);
        KtDeviceTensor *in1[2], *in2[2], *out1 = NULL, *out2 = NULL;
        CHECK(kt_device_upload(c, dev, hc, &in1[0], &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_upload(c, dev, hxs, &in1[1], &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_upload(c, ref, hc, &in2[0], &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_upload(c, ref, hxs, &in2[1], &err) == KT_DEV_ERR_OK);
        uint8_t own[2] = { 1u, 1u };
        CHECK(kt_device_run(c, dev, p_dev, in1, own, 2u, &out1, 1u, &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_run(c, ref, p_ref, in2, own, 2u, &out2, 1u, &err) == KT_DEV_ERR_OK);
        KtTensor *h1 = NULL, *h2 = NULL;
        CHECK(kt_device_download(c, dev, out1, &h1, &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_download(c, ref, out2, &h2, &err) == KT_DEV_ERR_OK);
        const float *p1 = (const float *)h1->storage->data;
        const float *p2 = (const float *)h2->storage->data;
        for (int i = 0; i < 10; i++) CHECK_NEAR(p1[i], p2[i], 1e-5);
        CHECK_NEAR(p1[8], 17.0f, 1e-5);
        CHECK_NEAR(p1[9], 30.0f, 1e-5);
        kt_drop(c, &h1->h); kt_drop(c, &h2->h);
        kt_dev_tensor_drop(c, out1); kt_dev_tensor_drop(c, out2);
        kt_device_program_release(c, p_dev); kt_device_program_release(c, p_ref);
        kt_drop(c, &hc->h); kt_drop(c, &hxs->h);
    }

    /* --- G2. Extra ops (Law Zero NaN==NaN, transpose, pad, reverse, abs/log/tanh/sin/cos/pow) --- */
    {
        float nanf_v = NAN;
        float a[4] = { 1.0f, nanf_v, -0.0f, 3.0f };
        float b[4] = { 1.0f, nanf_v,  0.0f, 4.0f };
        int64_t d22[2] = {2, 2};
        KtTensor *ha = kt_tensor_from_data(c, KT_DTYPE_F32, 2u, d22, a, sizeof a);
        KtTensor *hb = kt_tensor_from_data(c, KT_DTYPE_F32, 2u, d22, b, sizeof b);
        float cvals[4] = { -2.5f, -0.5f, 0.25f, 3.0f };
        KtTensor *hc = kt_tensor_from_data(c, KT_DTYPE_F32, 2u, d22, cvals, sizeof cvals);
        KtKernelSpec sp = make_spec("extra_ops", MLIR_EXTRA_OPS, 3u, 3u, 0u, NULL, 0u);
        KtDeviceProgram *p_dev = NULL, *p_ref = NULL;
        CHECK(kt_device_compile(c, dev, &sp, &p_dev, &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_compile(c, ref, &sp, &p_ref, &err) == KT_DEV_ERR_OK);
        KtDeviceTensor *in1[3], *in2[3], *out1[3], *out2[3];
        CHECK(kt_device_upload(c, dev, ha, &in1[0], &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_upload(c, dev, hb, &in1[1], &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_upload(c, dev, hc, &in1[2], &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_upload(c, ref, ha, &in2[0], &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_upload(c, ref, hb, &in2[1], &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_upload(c, ref, hc, &in2[2], &err) == KT_DEV_ERR_OK);
        uint8_t own[3] = { 1u, 1u, 1u };
        CHECK(kt_device_run(c, dev, p_dev, in1, own, 3u, out1, 3u, &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_run(c, ref, p_ref, in2, own, 3u, out2, 3u, &err) == KT_DEV_ERR_OK);
        /* Check Law Zero bool output: [1, 1, 1, 0] (NaN==NaN is true, -0.0==0.0 is true!) */
        KtTensor *b1 = NULL, *b2 = NULL;
        CHECK(kt_device_download(c, dev, out1[0], &b1, &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_download(c, ref, out2[0], &b2, &err) == KT_DEV_ERR_OK);
        const uint8_t *bp1 = (const uint8_t *)b1->storage->data;
        const uint8_t *bp2 = (const uint8_t *)b2->storage->data;
        CHECK(bp1[0] == 1u && bp1[1] == 1u && bp1[2] == 1u && bp1[3] == 0u);
        for (int i = 0; i < 4; i++) CHECK(bp1[i] == bp2[i]);
        kt_drop(c, &b1->h); kt_drop(c, &b2->h);
        /* Check pad+reverse (handle NaN element at [2,1] cleanly) */
        KtTensor *r1 = NULL, *r2 = NULL;
        CHECK(kt_device_download(c, dev, out1[1], &r1, &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_download(c, ref, out2[1], &r2, &err) == KT_DEV_ERR_OK);
        const float *rp1 = (const float *)r1->storage->data;
        const float *rp2 = (const float *)r2->storage->data;
        for (int i = 0; i < 16; i++) {
            if (isnan(rp2[i])) CHECK(isnan(rp1[i]));
            else CHECK_NEAR(rp1[i], rp2[i], 1e-5);
        }
        kt_drop(c, &r1->h); kt_drop(c, &r2->h);
        /* Check abs+log+tanh+sin+cos+pow */
        KtTensor *w1 = NULL, *w2 = NULL;
        CHECK(kt_device_download(c, dev, out1[2], &w1, &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_download(c, ref, out2[2], &w2, &err) == KT_DEV_ERR_OK);
        const float *wp1 = (const float *)w1->storage->data;
        const float *wp2 = (const float *)w2->storage->data;
        for (int i = 0; i < 4; i++) {
            if (isnan(wp2[i])) CHECK(isnan(wp1[i]));
            else CHECK_NEAR(wp1[i], wp2[i], 1e-4);
        }
        kt_drop(c, &w1->h); kt_drop(c, &w2->h);
        for (int o = 0; o < 3; o++) { kt_dev_tensor_drop(c, out1[o]); kt_dev_tensor_drop(c, out2[o]); }
        kt_device_program_release(c, p_dev); kt_device_program_release(c, p_ref);
        kt_drop(c, &ha->h); kt_drop(c, &hb->h); kt_drop(c, &hc->h);
    }

    /* --- G3. DLPack kDLCPU -> device import & deleter-exactly-once on error --- */
    {
        float cpu_vals[4] = { 10.0f, 20.0f, 30.0f, 40.0f };
        int64_t sh[1] = { 4 }, st[1] = { 1 };
        DLManagedTensorVersioned dlm;
        memset(&dlm, 0, sizeof dlm);
        dlm.version.major = DLPACK_MAJOR_VERSION;
        dlm.deleter = err_dlpack_deleter;
        dlm.dl_tensor.data = cpu_vals;
        dlm.dl_tensor.device.device_type = kDLCPU;
        dlm.dl_tensor.ndim = 1;
        dlm.dl_tensor.dtype = (DLDataType){ kDLFloat, 32u, 1u };
        dlm.dl_tensor.shape = sh;
        dlm.dl_tensor.strides = st;
        g_err_dlpack_deleter_calls = 0;
        KtDeviceTensor *imp = NULL;
        CHECK(kt_device_dlpack_import_copy(c, dev, &dlm, &imp, &err) == KT_DEV_ERR_OK);
        CHECK(g_err_dlpack_deleter_calls == 1);
        KtTensor *hb = NULL;
        CHECK(kt_device_download(c, dev, imp, &hb, &err) == KT_DEV_ERR_OK);
        for (int64_t i = 0; i < 4; i++) CHECK_NEAR(kt_tensor_get_f64(c, hb, &i), cpu_vals[i], 1e-6);
        kt_drop(c, &hb->h);
        kt_dev_tensor_drop(c, imp);

        /* Bad DLPack major version must fail AND still call deleter exactly once! */
        memset(&dlm, 0, sizeof dlm);
        dlm.version.major = 99u;
        dlm.deleter = err_dlpack_deleter;
        g_err_dlpack_deleter_calls = 0;
        imp = NULL;
        CHECK(kt_device_dlpack_import_copy(c, dev, &dlm, &imp, &err) != KT_DEV_ERR_OK);
        CHECK(g_err_dlpack_deleter_calls == 1 && imp == NULL && err != NULL);
        kt_drop(c, err); err = NULL;
    }

    kt_device_close(c, ref);

    /* --- H. 100-Step Automatic Perceus Donation Loop --- */
    {
        static const KaAliasPair alias0 = { 0u, 0u };
        KtKernelSpec sp = make_spec("donate_step", MLIR_DONATE_STEP, 2u, 1u, 0u, &alias0, 1u);
        KtDeviceProgram *prog = NULL;
        CHECK(kt_device_compile(c, dev, &sp, &prog, &err) == KT_DEV_ERR_OK);

        int64_t d[2] = {64, 64};
        KtTensor *hw0 = kt_tensor_full_f64(c, KT_DTYPE_F32, 2u, d, 0.0);
        KtTensor *hdx = kt_tensor_full_f64(c, KT_DTYPE_F32, 2u, d, 0.5);
        KtDeviceTensor *w = NULL, *dx = NULL;
        CHECK(kt_device_upload(c, dev, hw0, &w, &err) == KT_DEV_ERR_OK);
        CHECK(kt_device_upload(c, dev, hdx, &dx, &err) == KT_DEV_ERR_OK);
        kt_drop(c, &hw0->h); kt_drop(c, &hdx->h);

        KaStats st0;
        kt_device_ctx_stats(c, &st0);
        uint64_t step1_live_bytes = 0u;

        for (int step = 0; step < 100; step++) {
            KtDeviceTensor *ins[2] = { w, dx };
            uint8_t own[2] = { 1u, 0u }; /* w is owned & rc==1 -> automatic donation! */
            KtDeviceTensor *w_next = NULL;
            CHECK(kt_device_run(c, dev, prog, ins, own, 2u, &w_next, 1u, &err) == KT_DEV_ERR_OK);
            w = w_next;
            if (step == 1) {
                KaStats s1; kt_device_ctx_stats(c, &s1);
                step1_live_bytes = s1.live_bytes;
            } else if (step > 1) {
                KaStats sk; kt_device_ctx_stats(c, &sk);
                CHECK(sk.live_bytes == step1_live_bytes); /* 100% flat VRAM! */
            }
        }
        KaStats st1;
        kt_device_ctx_stats(c, &st1);
        uint64_t d_hits = st1.donations_hit - st0.donations_hit;
        uint64_t p_reuses = st1.pool_reuses - st0.pool_reuses;
        CHECK(d_hits >= 99u);
        if (cfg->check_pool_reuses) CHECK(p_reuses >= 99u);

        KtTensor *final_w = NULL;
        CHECK(kt_device_download(c, dev, w, &final_w, &err) == KT_DEV_ERR_OK);
        int64_t c0[2] = { 0, 0 };
        CHECK_NEAR(kt_tensor_get_f64(c, final_w, c0), 50.0, 1e-4);
        kt_drop(c, &final_w->h);
        kt_dev_tensor_drop(c, w);
        kt_dev_tensor_drop(c, dx);
        kt_device_program_release(c, prog);
    }

    kt_device_close(c, dev);

    KaStats after_close;
    kt_device_ctx_stats(c, &after_close);
    CHECK(after_close.live_buffers == 0u);
    CHECK(after_close.live_programs == 0u);
    CHECK(after_close.live_fences == 0u);
    CHECK(after_close.live_bytes == 0u);
}

static void run_full_suite_for_backend(const BackendCfg *cfg, const char *label) {
    /* 1. Main conformance + 100-step donation loop */
    {
        KtCtx *c = kt_ctx_new();
        CHECK(kt_ctx_run(c, run_backend_conformance, (void *)cfg) == K_OK);
        KaStats st; kt_device_ctx_stats(c, &st);
        CHECK(st.live_buffers == 0u && st.live_programs == 0u && st.live_bytes == 0u);
        CHECK(st.donations_hit >= 100u);
        printf("  [%s] conformance+donation OK: submissions=%llu donations_hit=%llu pool_reuses=%llu live_bytes=%llu\n",
               label, (unsigned long long)st.submissions,
               (unsigned long long)st.donations_hit,
               (unsigned long long)st.pool_reuses,
               (unsigned long long)st.live_bytes);
        kt_ctx_free(c);
    }

    /* 2. All 5 out-of-bounds i64 gather indices trap KT_ERR_BOUNDS ("bounds: tensor index") */
    static const int64_t bad_indices[5] = {
        INT64_C(-1),
        INT64_C(4),
        INT64_C(4294967296),   /*  2^32     */
        -INT64_C(4294967296),  /* -2^32     */
        INT64_C(4294967297)    /*  2^32 + 1 */
    };
    for (int i = 0; i < 5; i++) {
        GatherTrapArg ta = { cfg, bad_indices[i] };
        KtCtx *c = kt_ctx_new();
        CHECK(kt_ctx_run(c, run_gather_oob_trap, &ta) == K_TRAP);
        uint32_t code = 0; const char *msg = NULL;
        CHECK(kt_ctx_error(c, &code, NULL, &msg));
        CHECK(code == KT_ERR_BOUNDS);
        CHECK(msg != NULL && strcmp(msg, "bounds: tensor index") == 0);
        KaStats st; kt_device_ctx_stats(c, &st);
        CHECK(st.live_buffers == 0u && st.live_programs == 0u && st.live_bytes == 0u);
        kt_ctx_free(c);
    }

    /* 3. Mid-flight trap leaves 0 live buffers / programs / bytes after boundary drain */
    {
        KtCtx *c = kt_ctx_new();
        CHECK(kt_ctx_run(c, run_midflight_trap, (void *)cfg) == K_TRAP);
        KaStats st; kt_device_ctx_stats(c, &st);
        CHECK(st.live_buffers == 0u && st.live_programs == 0u && st.live_bytes == 0u);
        kt_ctx_free(c);
    }

    /* 4. Detached DLPack v1.0 force_copy=0 (READ_ONLY) export surviving device_close + kt_ctx_free
     *    and freeing cleanly on another pthread! */
    {
        DetachedExportArg ea = { cfg, NULL };
        KtCtx *c = kt_ctx_new();
        CHECK(kt_ctx_run(c, run_detached_dlpack_export, &ea) == K_OK);
        CHECK(ea.exported_dlm != NULL);
        kt_ctx_free(c); /* Destroy KtCtx BEFORE foreign thread drops exported DLPack tensor! */

        ForeignDropArg fa = {
            ea.exported_dlm,
            cfg->expect_metal_dlpack ? kDLMetal : kDLCPU,
            1
        };
        pthread_t th;
        CHECK(pthread_create(&th, NULL, foreign_drop_thread, &fa) == 0);
        CHECK(pthread_join(th, NULL) == 0);
    }
}

/* =========================================================================
 * Main Entry
 * ========================================================================= */

int main(int argc, char **argv) {
    const char *pdir = (argc > 1 && argv[1][0]) ? argv[1] : "/tmp/ker-v11-runtime/plugins/build";
    const char *repo = (argc > 2 && argv[2][0]) ? argv[2] : "/tmp/ker-v11-runtime";
    const char *ext  =
#if defined(__APPLE__)
        ".dylib";
#else
        ".so";
#endif

    snprintf(g_plugin_dir, sizeof g_plugin_dir, "%s", pdir);
#if defined(__APPLE__)
    snprintf(g_metal_path, sizeof g_metal_path, "%s/libker_metal%s", pdir, ext);
    snprintf(g_metal_manifest, sizeof g_metal_manifest, "%s/plugins/ker_metal/ker_metal.accel.toml", repo);
#endif
    snprintf(g_pjrt_path, sizeof g_pjrt_path, "%s/libker_pjrt%s", pdir, ext);
    snprintf(g_pjrt_manifest, sizeof g_pjrt_manifest, "%s/plugins/ker_pjrt/ker_pjrt_cpu_ref.accel.toml", repo);
    snprintf(g_pjrt_ref_path, sizeof g_pjrt_ref_path, "%s/libker_pjrt_cpu_ref%s", pdir, ext);
    snprintf(g_mock_path, sizeof g_mock_path, "%s/libmock_accel%s", pdir, ext);
    snprintf(g_bad_abi_path, sizeof g_bad_abi_path, "%s/libmock_bad_abi%s", pdir, ext);

    sha256_file_hex(g_pjrt_path, g_pjrt_sha);
    sha256_file_hex(g_pjrt_manifest, g_pjrt_msha);
    sha256_file_hex(g_pjrt_ref_path, g_pjrt_ref_sha);
    sha256_file_hex(g_mock_path, g_mock_sha);
    sha256_file_hex(g_bad_abi_path, g_bad_abi_sha);

    /* 1. Verified loader & fault-injection mock suite */
    test_verified_loader_and_mocks();

    /* 2. Built-in "reference" CPU oracle device */
    {
        BackendCfg ref_cfg;
        memset(&ref_cfg, 0, sizeof ref_cfg);
        ref_cfg.dev_name = "reference";
        ref_cfg.supports_f64 = 1;
        ref_cfg.expect_metal_dlpack = 0;
        ref_cfg.check_pool_reuses = 1;
        ref_cfg.tol = 1e-6;
        run_full_suite_for_backend(&ref_cfg, "reference");
        puts("PASS 2/5: Built-in 'reference' CPU oracle (all ops, F64..Bool, OOB traps, 100-step donation, DLPack)");
    }

    /* 3. Real OpenXLA PJRT C-API v0 adapter + async CPU ref provider */
    {
        BackendCfg pjrt_cfg;
        memset(&pjrt_cfg, 0, sizeof pjrt_cfg);
        pjrt_cfg.pins[0] = (KtDevicePin){
            .name = "pjrt_ref",
            .plugin_path = g_pjrt_path,
            .plugin_sha256 = g_pjrt_sha,
            .manifest_path = g_pjrt_manifest,
            .manifest_sha256 = g_pjrt_msha,
            .provider_path = g_pjrt_ref_path,
            .provider_sha256 = g_pjrt_ref_sha,
            .target = "pjrt:cpu_ref",
            .expected_caps = PJRT_EXPECTED_CAPS,
            .abi_major = 1u
        };
        pjrt_cfg.npins = 1u;
        pjrt_cfg.dev_name = "pjrt_ref";
        pjrt_cfg.supports_f64 = 1;
        pjrt_cfg.expect_metal_dlpack = 0;
        pjrt_cfg.check_pool_reuses = 1;
        pjrt_cfg.tol = 1e-6;
        run_full_suite_for_backend(&pjrt_cfg, "pjrt_ref");
        puts("PASS 3/5: Real OpenXLA PJRT C-API v0 + async ker_pjrt_cpu_ref (all ops, F64..Bool, OOB traps, donation, DLPack)");
    }

#if defined(__APPLE__)
    /* 4. Live Apple Silicon Metal / MPSGraph GPU plugin */
    if (!getenv("KER_SKIP_METAL_TEST")) {
        sha256_file_hex(g_metal_path, g_metal_sha);
        sha256_file_hex(g_metal_manifest, g_metal_msha);
        BackendCfg metal_cfg;
        memset(&metal_cfg, 0, sizeof metal_cfg);
        metal_cfg.pins[0] = (KtDevicePin){
            .name = "metal",
            .plugin_path = g_metal_path,
            .plugin_sha256 = g_metal_sha,
            .manifest_path = g_metal_manifest,
            .manifest_sha256 = g_metal_msha,
            .provider_path = NULL,
            .provider_sha256 = NULL,
            .target = "metal:0",
            .expected_caps = METAL_EXPECTED_CAPS,
            .abi_major = 1u
        };
        metal_cfg.npins = 1u;
        metal_cfg.dev_name = "metal";
        metal_cfg.supports_f64 = 0; /* MUST reject F64 with KT_DEV_ERR_DTYPE! */
        metal_cfg.expect_metal_dlpack = 1;
        metal_cfg.check_pool_reuses = 1;
        metal_cfg.tol = 1e-4;
        run_full_suite_for_backend(&metal_cfg, "metal");
        puts("PASS 4/5: Live Apple M5 Max Metal/MPSGraph GPU (all ops, F32/F16/BF16, F64 reject, 2^32+1 OOB trap, ordered scatter_add, 100-step donation pool, detached kDLMetal DLPack)");
    } else {
        puts("SKIP 4/5: Metal test skipped via KER_SKIP_METAL_TEST");
    }
#endif

    puts("PASS 5/5: ALL KER V1.1 DEVICE RUNTIME & PLUGIN TESTS PASSED");
    return 0;
}
