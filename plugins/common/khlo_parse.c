#include "khlo_parse.h"
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define KHLO_MAX_MLIR_BYTES (32u * 1024u * 1024u)
#define KHLO_MAX_VALUES     1000000u

/* =========================================================================
 * DType & IEEE-754 Half/BFloat16 Helpers
 * ========================================================================= */

size_t khlo_dtype_size(uint32_t dtype) {
    switch (dtype) {
    case KA_DTYPE_F64:  return 8u;
    case KA_DTYPE_I64:  return 8u;
    case KA_DTYPE_F32:  return 4u;
    case KA_DTYPE_I32:  return 4u;
    case KA_DTYPE_BF16: return 2u;
    case KA_DTYPE_F16:  return 2u;
    case KA_DTYPE_BOOL: return 1u;
    default:            return 0u;
    }
}

int khlo_dtype_is_float(uint32_t dtype) {
    return dtype == KA_DTYPE_F64 || dtype == KA_DTYPE_F32 ||
           dtype == KA_DTYPE_BF16 || dtype == KA_DTYPE_F16;
}

int khlo_dtype_is_int(uint32_t dtype) {
    return dtype == KA_DTYPE_I64 || dtype == KA_DTYPE_I32;
}

int khlo_type_numel(const KhloType *t, uint64_t *out) {
    if (!t || t->rank > KER_ACCEL_MAX_RANK || khlo_dtype_size(t->dtype) == 0u) return 0;
    uint64_t n = 1u;
    for (uint32_t i = 0; i < t->rank; i++) {
        if (t->dims[i] < 0) return 0;
        uint64_t d = (uint64_t)t->dims[i];
        if (d != 0u && n > UINT64_MAX / d) return 0;
        n *= d;
    }
    if (out) *out = n;
    return 1;
}

int khlo_type_nbytes(const KhloType *t, uint64_t *out) {
    uint64_t n = 0;
    if (!khlo_type_numel(t, &n)) return 0;
    size_t esz = khlo_dtype_size(t->dtype);
    if (esz == 0u) return 0;
    if (n > UINT64_MAX / (uint64_t)esz) return 0;
    if (out) *out = n * (uint64_t)esz;
    return 1;
}

int khlo_type_eq(const KhloType *a, const KhloType *b) {
    if (!a || !b) return 0;
    if (a->dtype != b->dtype || a->rank != b->rank) return 0;
    for (uint32_t i = 0; i < a->rank; i++) {
        if (a->dims[i] != b->dims[i]) return 0;
    }
    return 1;
}

static uint32_t f32_to_u32(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float    u32_to_f32(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

uint16_t khlo_f32_to_bf16(float x) {
    uint32_t bits = f32_to_u32(x);
    if (isnan(x)) return (uint16_t)((bits >> 16) | 0x0040u);
    uint32_t lsb = (bits >> 16) & 1u;
    return (uint16_t)((bits + 0x7FFFu + lsb) >> 16);
}

float khlo_bf16_to_f32(uint16_t b) {
    return u32_to_f32((uint32_t)b << 16);
}

uint16_t khlo_f32_to_f16(float x) {
    uint32_t bits = f32_to_u32(x);
    uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    int32_t  exp  = (int32_t)((bits >> 23) & 0xFFu);
    uint32_t man  = bits & 0x7FFFFFu;
    if (exp == 0xFF) {
        if (man == 0u) return (uint16_t)(sign | 0x7C00u);
        return (uint16_t)(sign | 0x7E00u | ((uint16_t)(man >> 13) & 0x03FFu));
    }
    int32_t e = exp - 127;
    if (e > 15) return (uint16_t)(sign | 0x7C00u);
    if (e >= -14) {
        uint32_t h = (((uint32_t)(e + 15)) << 10) | (man >> 13);
        uint32_t rem = man & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) != 0u)) h += 1u;
        return (uint16_t)(sign | (uint16_t)h);
    }
    if (e < -25) return sign;
    uint32_t full  = man | 0x800000u;
    uint32_t shift = (uint32_t)(-(e + 1));
    uint32_t h     = full >> shift;
    uint32_t rem   = full & ((1u << shift) - 1u);
    uint32_t half  = 1u << (shift - 1u);
    if (rem > half || (rem == half && (h & 1u) != 0u)) h += 1u;
    return (uint16_t)(sign | (uint16_t)h);
}

float khlo_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = ((uint32_t)(h >> 10)) & 0x1Fu;
    uint32_t man  = (uint32_t)(h & 0x03FFu);
    if (exp == 0u) {
        float v = (float)man * (1.0f / 16777216.0f); /* 2^-24 */
        return sign ? -v : v;
    }
    if (exp == 0x1Fu) {
        return u32_to_f32(sign | 0x7F800000u | (man << 13));
    }
    return u32_to_f32(sign | ((exp + 112u) << 23) | (man << 13));
}

static float f64_to_f32_round_odd(double x) {
    if (!isfinite(x)) return (float)x;
    float t = (float)x;
    if ((double)t == x) return t;
    uint32_t bits = f32_to_u32(t);
    if (fabs((double)t) > fabs(x)) bits -= 1u;
    return u32_to_f32(bits | 1u);
}

uint16_t khlo_f64_to_bf16(double x) {
    return khlo_f32_to_bf16(f64_to_f32_round_odd(x));
}

uint16_t khlo_f64_to_f16(double x) {
    return khlo_f32_to_f16(f64_to_f32_round_odd(x));
}

/* =========================================================================
 * AST Teardown
 * ========================================================================= */

static void khlo_block_free_contents(KhloBlock *blk);

static void khlo_block_destroy(KhloBlock *blk) {
    if (!blk) return;
    khlo_block_free_contents(blk);
    free(blk);
}

static void khlo_block_free_contents(KhloBlock *blk) {
    if (!blk) return;
    for (uint32_t i = 0; i < blk->n_ops; i++) {
        KhloOp *op = &blk->ops[i];
        free(op->inputs);
        free(op->results);
        if (op->kind == KHLO_OP_CONSTANT) {
            free(op->u.constant.data);
        } else if (op->kind == KHLO_OP_REDUCE) {
            khlo_block_destroy(op->u.reduce.body);
        } else if (op->kind == KHLO_OP_SCATTER) {
            khlo_block_destroy(op->u.scatter.body);
        } else if (op->kind == KHLO_OP_WHILE) {
            khlo_block_destroy(op->u.while_op.cond);
            khlo_block_destroy(op->u.while_op.body);
        }
    }
    free(blk->arg_ids);
    free(blk->ops);
    free(blk->ret_ids);
    memset(blk, 0, sizeof *blk);
}

void khlo_module_free(KhloModule *mod) {
    if (!mod) return;
    khlo_block_free_contents(&mod->entry);
    free(mod->values);
    free(mod);
}

/* =========================================================================
 * Parser Internals
 * ========================================================================= */

typedef struct {
    char    *name;
    uint32_t val_id;
} ScopeBinding;

typedef struct {
    ScopeBinding *items;
    size_t        len;
    size_t        cap;
} Scope;

typedef struct {
    int        is_region; /* 0 = func, 1 = region op */
    KhloBlock *block;
    /* Region op fields when is_region == 1 */
    char      *base_name;
    uint32_t   n_results;
    KhloOpKind op_kind;
    uint32_t  *operands;
    uint32_t   n_operands;
    KhloBlock *regions[2];
    uint32_t   n_regions;
    size_t     start_line;
} Frame;

typedef struct {
    KhloModule *mod;
    char       *err_buf;
    size_t      err_cap;
    int         has_err;
    Scope       scopes[KHLO_MAX_NESTING + 4u];
    uint32_t    n_scopes;
    Frame       frames[KHLO_MAX_NESTING + 4u];
    uint32_t    n_frames;
    int         in_module;
    int         seen_module;
    int         seen_func;
    KhloType   *func_res_types;
    uint32_t    n_func_res_types;
} Parser;

static void set_err(Parser *p, size_t line, const char *fmt, ...) {
    if (p->has_err) return;
    p->has_err = 1;
    if (!p->err_buf || p->err_cap == 0u) return;
    int off = 0;
    if (line > 0u) {
        off = snprintf(p->err_buf, p->err_cap, "khlo line %zu: ", line);
        if (off < 0 || (size_t)off >= p->err_cap) return;
    }
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(p->err_buf + off, p->err_cap - (size_t)off, fmt, ap);
    va_end(ap);
}

static char *str_dup_n(const char *s, size_t n) {
    char *d = (char *)malloc(n + 1u);
    if (!d) return NULL;
    if (n > 0u) memcpy(d, s, n);
    d[n] = '\0';
    return d;
}

static const char *trim_view(const char *s, size_t len, size_t *out_len) {
    while (len > 0u && isspace((unsigned char)*s)) { s++; len--; }
    while (len > 0u && isspace((unsigned char)s[len - 1u])) { len--; }
    *out_len = len;
    return s;
}

static int starts_with(const char *s, size_t len, const char *pfx) {
    size_t plen = strlen(pfx);
    return len >= plen && memcmp(s, pfx, plen) == 0;
}

static int ends_with(const char *s, size_t len, const char *sfx) {
    size_t slen = strlen(sfx);
    return len >= slen && memcmp(s + len - slen, sfx, slen) == 0;
}

static int push_scope(Parser *p, size_t line) {
    if (p->n_scopes >= KHLO_MAX_NESTING + 2u) {
        set_err(p, line, "region nesting exceeds limit");
        return 0;
    }
    p->scopes[p->n_scopes++] = (Scope){ NULL, 0, 0 };
    return 1;
}

static void pop_scope(Parser *p) {
    if (p->n_scopes == 0u) return;
    Scope *sc = &p->scopes[--p->n_scopes];
    for (size_t i = 0; i < sc->len; i++) free(sc->items[i].name);
    free(sc->items);
    sc->items = NULL; sc->len = 0; sc->cap = 0;
}

static int scope_define(Parser *p, size_t line, const char *name, size_t nlen, uint32_t val_id) {
    if (p->n_scopes == 0u) {
        set_err(p, line, "internal: no active scope");
        return 0;
    }
    Scope *sc = &p->scopes[p->n_scopes - 1u];
    for (size_t i = 0; i < sc->len; i++) {
        if (strlen(sc->items[i].name) == nlen && memcmp(sc->items[i].name, name, nlen) == 0) {
            set_err(p, line, "redefinition of SSA value %.*s", (int)nlen, name);
            return 0;
        }
    }
    if (sc->len == sc->cap) {
        size_t ncap = sc->cap ? sc->cap * 2u : 32u;
        ScopeBinding *ni = (ScopeBinding *)realloc(sc->items, ncap * sizeof *ni);
        if (!ni) { set_err(p, line, "out of memory"); return 0; }
        sc->items = ni; sc->cap = ncap;
    }
    char *dup = str_dup_n(name, nlen);
    if (!dup) { set_err(p, line, "out of memory"); return 0; }
    sc->items[sc->len++] = (ScopeBinding){ dup, val_id };
    return 1;
}

static int scope_lookup(const Parser *p, const char *name, size_t nlen, uint32_t *out_id) {
    for (uint32_t s = p->n_scopes; s > 0u; s--) {
        const Scope *sc = &p->scopes[s - 1u];
        for (size_t i = sc->len; i > 0u; i--) {
            if (strlen(sc->items[i - 1u].name) == nlen &&
                memcmp(sc->items[i - 1u].name, name, nlen) == 0) {
                *out_id = sc->items[i - 1u].val_id;
                return 1;
            }
        }
    }
    return 0;
}

static int add_value(Parser *p, size_t line, const KhloType *ty, uint32_t *out_id) {
    if (p->mod->n_values >= KHLO_MAX_VALUES) {
        set_err(p, line, "too many SSA values");
        return 0;
    }
    if (p->mod->n_values == p->mod->cap_values) {
        uint32_t ncap = p->mod->cap_values ? p->mod->cap_values * 2u : 64u;
        KhloType *nv = (KhloType *)realloc(p->mod->values, (size_t)ncap * sizeof *nv);
        if (!nv) { set_err(p, line, "out of memory"); return 0; }
        p->mod->values = nv; p->mod->cap_values = ncap;
    }
    if (ty->dtype == KA_DTYPE_F64) p->mod->has_f64 = 1;
    uint32_t id = p->mod->n_values++;
    p->mod->values[id] = *ty;
    *out_id = id;
    return 1;
}

static int block_add_op(Parser *p, size_t line, KhloBlock *blk, const KhloOp *op) {
    if (blk->n_ops == blk->cap_ops) {
        uint32_t ncap = blk->cap_ops ? blk->cap_ops * 2u : 32u;
        KhloOp *no = (KhloOp *)realloc(blk->ops, (size_t)ncap * sizeof *no);
        if (!no) { set_err(p, line, "out of memory"); return 0; }
        blk->ops = no; blk->cap_ops = ncap;
    }
    blk->ops[blk->n_ops++] = *op;
    return 1;
}

/* Parse tensor<2x3xf32>, tensor<f64>, tensor<0x4xi1> */
static int parse_tensor_type(const char *s, size_t len, KhloType *out) {
    s = trim_view(s, len, &len);
    if (!starts_with(s, len, "tensor<") || !ends_with(s, len, ">")) return 0;
    const char *cur = s + 7u;
    size_t rem = len - 8u;
    if (rem == 0u) return 0;

    KhloType t;
    memset(&t, 0, sizeof t);

    /* Split on 'x': last token is element type, preceding tokens are non-negative dims */
    const char *p = cur;
    const char *end = cur + rem;
    while (p < end) {
        const char *x = (const char *)memchr(p, 'x', (size_t)(end - p));
        if (!x) {
            size_t tlen = (size_t)(end - p);
            if (tlen == 3u && memcmp(p, "f64", 3) == 0) t.dtype = KA_DTYPE_F64;
            else if (tlen == 3u && memcmp(p, "f32", 3) == 0) t.dtype = KA_DTYPE_F32;
            else if (tlen == 4u && memcmp(p, "bf16", 4) == 0) t.dtype = KA_DTYPE_BF16;
            else if (tlen == 3u && memcmp(p, "f16", 3) == 0) t.dtype = KA_DTYPE_F16;
            else if (tlen == 3u && memcmp(p, "i64", 3) == 0) t.dtype = KA_DTYPE_I64;
            else if (tlen == 3u && memcmp(p, "i32", 3) == 0) t.dtype = KA_DTYPE_I32;
            else if (tlen == 2u && memcmp(p, "i1", 2) == 0) t.dtype = KA_DTYPE_BOOL;
            else return 0;
            break;
        }
        size_t dlen = (size_t)(x - p);
        if (dlen == 0u || t.rank >= KER_ACCEL_MAX_RANK) return 0;
        uint64_t val = 0u;
        for (size_t i = 0; i < dlen; i++) {
            if (!isdigit((unsigned char)p[i])) return 0;
            uint64_t dig = (uint64_t)(p[i] - '0');
            if (val > (UINT64_MAX - dig) / 10u) return 0;
            val = val * 10u + dig;
        }
        if (val > (uint64_t)INT64_MAX) return 0;
        t.dims[t.rank++] = (int64_t)val;
        p = x + 1;
    }
    if (t.dtype == 0u) return 0;
    uint64_t nb = 0;
    if (!khlo_type_nbytes(&t, &nb)) return 0;
    *out = t;
    return 1;
}

/* Depth-aware scan finding the last top-level " : " */
static int rfind_top_colon(const char *s, size_t len, size_t *out_pos) {
    int depth = 0;
    int found = 0;
    size_t pos = 0;
    for (size_t i = 0; i < len; i++) {
        char c = s[i];
        if (c == '-' && i + 1u < len && s[i + 1u] == '>') { i++; continue; }
        if (c == '(' || c == '[' || c == '{' || c == '<') depth++;
        else if (c == ')' || c == ']' || c == '}' || c == '>') depth--;
        else if (c == ':' && depth == 0 && i > 0u && s[i - 1u] == ' ' && i + 1u < len && s[i + 1u] == ' ') {
            found = 1;
            pos = i - 1u;
        }
    }
    if (found && out_pos) *out_pos = pos;
    return found;
}

typedef struct {
    const char *ptr;
    size_t      len;
} Slice;

static int split_top_comma(const char *s, size_t len, Slice **out_parts, size_t *out_count) {
    s = trim_view(s, len, &len);
    *out_parts = NULL;
    *out_count = 0;
    if (len == 0u) return 1;
    size_t cap = 8u, cnt = 0u;
    Slice *parts = (Slice *)malloc(cap * sizeof *parts);
    if (!parts) return 0;
    int depth = 0;
    size_t start = 0;
    for (size_t i = 0; i < len; i++) {
        char c = s[i];
        if (c == '-' && i + 1u < len && s[i + 1u] == '>') { i++; continue; }
        if (c == '(' || c == '[' || c == '{' || c == '<') depth++;
        else if (c == ')' || c == ']' || c == '}' || c == '>') depth--;
        else if (c == ',' && depth == 0) {
            if (cnt == cap) {
                cap *= 2u;
                Slice *np = (Slice *)realloc(parts, cap * sizeof *np);
                if (!np) { free(parts); return 0; }
                parts = np;
            }
            size_t plen = 0;
            const char *pp = trim_view(s + start, i - start, &plen);
            parts[cnt++] = (Slice){ pp, plen };
            start = i + 1u;
        }
    }
    if (cnt == cap) {
        cap *= 2u;
        Slice *np = (Slice *)realloc(parts, cap * sizeof *np);
        if (!np) { free(parts); return 0; }
        parts = np;
    }
    size_t plen = 0;
    const char *pp = trim_view(s + start, len - start, &plen);
    parts[cnt++] = (Slice){ pp, plen };
    *out_parts = parts;
    *out_count = cnt;
    return 1;
}

static int parse_type_list(const char *s, size_t len, KhloType **out_types, uint32_t *out_n) {
    Slice *parts = NULL;
    size_t n = 0;
    if (!split_top_comma(s, len, &parts, &n)) return 0;
    if (n == 0u) {
        free(parts);
        *out_types = NULL;
        *out_n = 0u;
        return 1;
    }
    KhloType *ts = (KhloType *)calloc(n, sizeof *ts);
    if (!ts) { free(parts); return 0; }
    for (size_t i = 0; i < n; i++) {
        if (!parse_tensor_type(parts[i].ptr, parts[i].len, &ts[i])) {
            free(ts); free(parts); return 0;
        }
    }
    free(parts);
    *out_types = ts;
    *out_n = (uint32_t)n;
    return 1;
}

static int parse_sig(const char *s, size_t len,
                     KhloType **out_in, uint32_t *out_nin, int *has_in,
                     KhloType **out_res, uint32_t *out_nres) {
    s = trim_view(s, len, &len);
    *out_in = NULL; *out_nin = 0; *has_in = 0;
    *out_res = NULL; *out_nres = 0;
    if (len == 0u) return 0;
    if (s[0] == '(') {
        int depth = 0;
        size_t close = 0;
        int found = 0;
        for (size_t i = 0; i < len; i++) {
            char c = s[i];
            if (c == '-' && i + 1u < len && s[i + 1u] == '>') { i++; continue; }
            if (c == '(' || c == '[' || c == '{' || c == '<') depth++;
            else if (c == ')' || c == ']' || c == '}' || c == '>') {
                depth--;
                if (c == ')' && depth == 0) { close = i; found = 1; break; }
            }
        }
        if (!found) return 0;
        *has_in = 1;
        if (!parse_type_list(s + 1u, close - 1u, out_in, out_nin)) return 0;
        size_t rlen = 0;
        const char *rest = trim_view(s + close + 1u, len - close - 1u, &rlen);
        if (!starts_with(rest, rlen, "->")) { free(*out_in); *out_in = NULL; return 0; }
        rest = trim_view(rest + 2u, rlen - 2u, &rlen);
        if (rlen >= 2u && rest[0] == '(' && rest[rlen - 1u] == ')') {
            if (!parse_type_list(rest + 1u, rlen - 2u, out_res, out_nres)) {
                free(*out_in); *out_in = NULL; return 0;
            }
        } else {
            KhloType t;
            if (!parse_tensor_type(rest, rlen, &t)) { free(*out_in); *out_in = NULL; return 0; }
            *out_res = (KhloType *)malloc(sizeof t);
            if (!*out_res) { free(*out_in); *out_in = NULL; return 0; }
            (*out_res)[0] = t;
            *out_nres = 1u;
        }
        return 1;
    } else {
        KhloType t;
        if (!parse_tensor_type(s, len, &t)) return 0;
        *out_res = (KhloType *)malloc(sizeof t);
        if (!*out_res) return 0;
        (*out_res)[0] = t;
        *out_nres = 1u;
        return 1;
    }
}

/* Extract %value tokens from a slice (ignoring anything inside quotes or attrs after '('..')' when needed) */
static int extract_value_tokens(const char *s, size_t len, Slice **out_toks, size_t *out_n) {
    size_t cap = 8u, cnt = 0u;
    Slice *toks = (Slice *)malloc(cap * sizeof *toks);
    if (!toks) return 0;
    size_t i = 0;
    while (i < len) {
        if (s[i] == '%') {
            size_t st = i++;
            while (i < len && (isalnum((unsigned char)s[i]) || s[i] == '_' || s[i] == '#')) i++;
            if (i > st + 1u) {
                if (cnt == cap) {
                    cap *= 2u;
                    Slice *nt = (Slice *)realloc(toks, cap * sizeof *nt);
                    if (!nt) { free(toks); return 0; }
                    toks = nt;
                }
                toks[cnt++] = (Slice){ s + st, i - st };
            }
        } else {
            i++;
        }
    }
    *out_toks = toks;
    *out_n = cnt;
    return 1;
}

/* Attribute helpers */
static const char *find_attr_key(const char *s, size_t len, const char *key, size_t *out_rem) {
    size_t klen = strlen(key);
    for (size_t i = 0; i + klen + 3u <= len; i++) {
        if (memcmp(s + i, key, klen) == 0 &&
            s[i + klen] == ' ' && s[i + klen + 1u] == '=' && s[i + klen + 2u] == ' ') {
            int prev_ok = (i == 0u) || !(isalnum((unsigned char)s[i - 1u]) || s[i - 1u] == '_');
            if (prev_ok) {
                size_t off = i + klen + 3u;
                *out_rem = len - off;
                return s + off;
            }
        }
    }
    return NULL;
}

static int parse_i64_csv(const char *s, size_t len, int64_t *out, uint32_t max_n, uint32_t *out_n) {
    s = trim_view(s, len, &len);
    *out_n = 0u;
    if (len == 0u) return 1;
    const char *p = s;
    const char *end = s + len;
    while (p < end) {
        while (p < end && isspace((unsigned char)*p)) p++;
        if (p >= end) break;
        if (*out_n >= max_n) return 0;
        char buf[64];
        size_t blen = 0;
        while (p < end && *p != ',' && !isspace((unsigned char)*p)) {
            if (blen + 1u >= sizeof buf) return 0;
            buf[blen++] = *p++;
        }
        buf[blen] = '\0';
        char *ep = NULL;
        errno = 0;
        long long v = strtoll(buf, &ep, 10);
        if (errno != 0 || !ep || *ep != '\0') return 0;
        out[(*out_n)++] = (int64_t)v;
        while (p < end && isspace((unsigned char)*p)) p++;
        if (p < end) {
            if (*p != ',') return 0;
            p++;
        }
    }
    return 1;
}

static int parse_attr_array_i64(const char *attrs, size_t len, const char *key,
                                int64_t *out, uint32_t max_n, uint32_t *out_n) {
    size_t rem = 0;
    const char *r = find_attr_key(attrs, len, key, &rem);
    if (!r || !starts_with(r, rem, "array<i64")) return 0;
    r += 9u; rem -= 9u;
    if (rem > 0u && r[0] == '>') { *out_n = 0u; return 1; }
    if (rem == 0u || r[0] != ':') return 0;
    r++; rem--;
    const char *gt = (const char *)memchr(r, '>', rem);
    if (!gt) return 0;
    return parse_i64_csv(r, (size_t)(gt - r), out, max_n, out_n);
}

static int parse_attr_list_i64(const char *attrs, size_t len, const char *key,
                               int64_t *out, uint32_t max_n, uint32_t *out_n) {
    size_t rem = 0;
    const char *r = find_attr_key(attrs, len, key, &rem);
    if (!r || rem == 0u || r[0] != '[') return 0;
    r++; rem--;
    const char *cl = (const char *)memchr(r, ']', rem);
    if (!cl) return 0;
    return parse_i64_csv(r, (size_t)(cl - r), out, max_n, out_n);
}

static int parse_attr_int(const char *attrs, size_t len, const char *key, int64_t *out) {
    size_t rem = 0;
    const char *r = find_attr_key(attrs, len, key, &rem);
    if (!r || rem == 0u) return 0;
    char buf[64];
    size_t blen = 0;
    while (blen < rem && (isdigit((unsigned char)r[blen]) || (blen == 0u && r[blen] == '-'))) {
        if (blen + 1u >= sizeof buf) return 0;
        buf[blen] = r[blen];
        blen++;
    }
    if (blen == 0u) return 0;
    buf[blen] = '\0';
    char *ep = NULL;
    errno = 0;
    long long v = strtoll(buf, &ep, 10);
    if (errno != 0 || !ep || *ep != '\0') return 0;
    *out = (int64_t)v;
    return 1;
}

/* Parse a single scalar literal into raw dtype bytes */
static int parse_scalar_lit(const char *tok, size_t tlen, uint32_t dtype, uint8_t out[8]) {
    tok = trim_view(tok, tlen, &tlen);
    if (tlen == 0u || tlen >= 96u) return 0;
    memset(out, 0, 8u);
    char buf[96];
    memcpy(buf, tok, tlen);
    buf[tlen] = '\0';

    if (dtype == KA_DTYPE_BOOL) {
        if (strcmp(buf, "true") == 0 || strcmp(buf, "1") == 0) { out[0] = 1u; return 1; }
        if (strcmp(buf, "false") == 0 || strcmp(buf, "0") == 0) { out[0] = 0u; return 1; }
        return 0;
    }
    if (dtype == KA_DTYPE_I64 || dtype == KA_DTYPE_I32) {
        char *ep = NULL;
        errno = 0;
        long long v = strtoll(buf, &ep, 0);
        if (errno != 0 || !ep || *ep != '\0') return 0;
        if (dtype == KA_DTYPE_I64) {
            int64_t x = (int64_t)v;
            memcpy(out, &x, 8u);
        } else {
            int32_t x = (int32_t)v;
            memcpy(out, &x, 4u);
        }
        return 1;
    }
    /* Float types: hex bit pattern or decimal float */
    if (tlen > 2u && buf[0] == '0' && (buf[1] == 'x' || buf[1] == 'X')) {
        char *ep = NULL;
        errno = 0;
        unsigned long long bits = strtoull(buf + 2, &ep, 16);
        if (errno != 0 || !ep || *ep != '\0') return 0;
        if (dtype == KA_DTYPE_F64) {
            uint64_t u = (uint64_t)bits;
            memcpy(out, &u, 8u);
            return 1;
        } else if (dtype == KA_DTYPE_F32) {
            uint32_t u = (uint32_t)bits;
            memcpy(out, &u, 4u);
            return 1;
        } else {
            uint16_t u = (uint16_t)bits;
            memcpy(out, &u, 2u);
            return 1;
        }
    }
    char *ep = NULL;
    errno = 0;
    double dv = strtod(buf, &ep);
    if (!ep || *ep != '\0') return 0;
    /* Preserve -0.0 when literal starts with '-' */
    if (dv == 0.0 && buf[0] == '-') dv = -0.0;
    if (dtype == KA_DTYPE_F64) {
        memcpy(out, &dv, 8u);
    } else if (dtype == KA_DTYPE_F32) {
        float fv = (float)dv;
        memcpy(out, &fv, 4u);
    } else if (dtype == KA_DTYPE_BF16) {
        uint16_t bv = khlo_f64_to_bf16(dv);
        memcpy(out, &bv, 2u);
    } else if (dtype == KA_DTYPE_F16) {
        uint16_t hv = khlo_f64_to_f16(dv);
        memcpy(out, &hv, 2u);
    } else {
        return 0;
    }
    return 1;
}

/* Parse dense<...> into KhloOp constant */
static int parse_dense_constant(const char *head, size_t hlen, const KhloType *ty, KhloOp *op) {
    const char *d = NULL;
    for (size_t i = 0; i + 6u <= hlen; i++) {
        if (memcmp(head + i, "dense<", 6) == 0) { d = head + i + 6u; break; }
    }
    if (!d) return 0;
    size_t rem = (size_t)((head + hlen) - d);
    const char *gt = (const char *)memchr(d, '>', rem);
    if (!gt) return 0;
    size_t ilen = 0;
    const char *inner = trim_view(d, (size_t)(gt - d), &ilen);

    uint64_t numel = 0, nbytes = 0;
    if (!khlo_type_numel(ty, &numel) || !khlo_type_nbytes(ty, &nbytes)) return 0;
    size_t esz = khlo_dtype_size(ty->dtype);

    if (ilen == 0u || (ilen == 2u && inner[0] == '[' && inner[1] == ']')) {
        if (numel != 0u) return 0;
        op->u.constant.is_splat = 1;
        memset(op->u.constant.splat_bytes, 0, 8u);
        op->u.constant.data = NULL;
        op->u.constant.data_bytes = 0u;
        return 1;
    }
    if (inner[0] != '[') {
        /* Splat literal */
        op->u.constant.is_splat = 1;
        op->u.constant.data = NULL;
        op->u.constant.data_bytes = 0u;
        return parse_scalar_lit(inner, ilen, ty->dtype, op->u.constant.splat_bytes);
    }
    /* Nested bracket list matching flattened row-major elements */
    if (nbytes > KHLO_MAX_MLIR_BYTES) return 0;
    uint8_t *buf = (nbytes > 0u) ? (uint8_t *)calloc(1u, (size_t)nbytes) : NULL;
    if (nbytes > 0u && !buf) return 0;
    uint64_t count = 0u;
    int depth = 0;
    size_t i = 0;
    while (i < ilen) {
        char c = inner[i];
        if (c == '[') {
            depth++;
            if (depth > (int)KER_ACCEL_MAX_RANK + 1) { free(buf); return 0; }
            i++;
        } else if (c == ']') {
            depth--;
            if (depth < 0) { free(buf); return 0; }
            i++;
        } else if (c == ',' || isspace((unsigned char)c)) {
            i++;
        } else {
            size_t st = i;
            while (i < ilen && inner[i] != ',' && inner[i] != ']' && inner[i] != '[' &&
                   !isspace((unsigned char)inner[i])) {
                i++;
            }
            if (count >= numel) { free(buf); return 0; }
            uint8_t elem[8];
            if (!parse_scalar_lit(inner + st, i - st, ty->dtype, elem)) { free(buf); return 0; }
            memcpy(buf + count * esz, elem, esz);
            count++;
        }
    }
    if (depth != 0 || count != numel) { free(buf); return 0; }
    op->u.constant.is_splat = 0;
    op->u.constant.data = buf;
    op->u.constant.data_bytes = (size_t)nbytes;
    return 1;
}

static int map_op_kind(const char *name, size_t nlen, KhloOpKind *out) {
    if (!starts_with(name, nlen, "stablehlo.")) return 0;
    const char *s = name + 10u;
    size_t l = nlen - 10u;
#define M(str, val) if (l == sizeof(str) - 1u && memcmp(s, str, l) == 0) { *out = (val); return 1; }
    M("constant", KHLO_OP_CONSTANT)
    M("add", KHLO_OP_ADD)
    M("subtract", KHLO_OP_SUBTRACT)
    M("multiply", KHLO_OP_MULTIPLY)
    M("divide", KHLO_OP_DIVIDE)
    M("power", KHLO_OP_POWER)
    M("negate", KHLO_OP_NEGATE)
    M("abs", KHLO_OP_ABS)
    M("exponential", KHLO_OP_EXPONENTIAL)
    M("log", KHLO_OP_LOG)
    M("sqrt", KHLO_OP_SQRT)
    M("tanh", KHLO_OP_TANH)
    M("sine", KHLO_OP_SINE)
    M("cosine", KHLO_OP_COSINE)
    M("maximum", KHLO_OP_MAXIMUM)
    M("minimum", KHLO_OP_MINIMUM)
    M("and", KHLO_OP_AND)
    M("or", KHLO_OP_OR)
    M("not", KHLO_OP_NOT)
    M("compare", KHLO_OP_COMPARE)
    M("select", KHLO_OP_SELECT)
    M("convert", KHLO_OP_CONVERT)
    M("reshape", KHLO_OP_RESHAPE)
    M("broadcast_in_dim", KHLO_OP_BROADCAST_IN_DIM)
    M("transpose", KHLO_OP_TRANSPOSE)
    M("slice", KHLO_OP_SLICE)
    M("pad", KHLO_OP_PAD)
    M("reverse", KHLO_OP_REVERSE)
    M("concatenate", KHLO_OP_CONCATENATE)
    M("dot_general", KHLO_OP_DOT_GENERAL)
    M("convolution", KHLO_OP_CONVOLUTION)
    M("reduce", KHLO_OP_REDUCE)
    M("gather", KHLO_OP_GATHER)
    M("scatter", KHLO_OP_SCATTER)
    M("dynamic_slice", KHLO_OP_DYNAMIC_SLICE)
    M("dynamic_update_slice", KHLO_OP_DYNAMIC_UPDATE_SLICE)
    M("while", KHLO_OP_WHILE)
#undef M
    return 0;
}

static int parse_conv_dim_spec(const char *s, size_t len, int is_rhs,
                               uint32_t *out_a, uint32_t *out_b,
                               uint32_t spatial[KHLO_MAX_SPATIAL], uint32_t *out_nsp) {
    Slice *parts = NULL;
    size_t n = 0;
    if (!split_top_comma(s, len, &parts, &n)) return 0;
    if (n < 3u || n > 2u + KHLO_MAX_SPATIAL) { free(parts); return 0; }
    int got_a = 0, got_b = 0;
    uint32_t sp_mask = 0u;
    uint32_t nsp = (uint32_t)(n - 2u);
    for (size_t i = 0; i < n; i++) {
        if (parts[i].len == 1u) {
            char c = parts[i].ptr[0];
            if (!is_rhs && c == 'b') { *out_a = (uint32_t)i; got_a = 1; continue; }
            if (!is_rhs && c == 'f') { *out_b = (uint32_t)i; got_b = 1; continue; }
            if (is_rhs && c == 'i')  { *out_a = (uint32_t)i; got_a = 1; continue; }
            if (is_rhs && c == 'o')  { *out_b = (uint32_t)i; got_b = 1; continue; }
            if (c >= '0' && c < (char)('0' + nsp)) {
                uint32_t sd = (uint32_t)(c - '0');
                spatial[sd] = (uint32_t)i;
                sp_mask |= (1u << sd);
                continue;
            }
        }
        free(parts);
        return 0;
    }
    free(parts);
    if (!got_a || !got_b || sp_mask != ((1u << nsp) - 1u)) return 0;
    *out_nsp = nsp;
    return 1;
}

static int parse_conv_attrs(const char *attrs, size_t alen, KhloOp *op) {
    size_t rem = 0;
    const char *r = find_attr_key(attrs, alen, "dim_numbers", &rem);
    if (!r) return 0;
    const char *groups[3];
    size_t glens[3];
    const char *cur = r;
    const char *end = r + rem;
    for (int g = 0; g < 3; g++) {
        const char *o = (const char *)memchr(cur, '[', (size_t)(end - cur));
        if (!o) return 0;
        const char *c = (const char *)memchr(o + 1, ']', (size_t)(end - (o + 1)));
        if (!c) return 0;
        groups[g] = o + 1;
        glens[g] = (size_t)(c - (o + 1));
        cur = c + 1;
    }
    uint32_t nsp0 = 0, nsp1 = 0, nsp2 = 0;
    if (!parse_conv_dim_spec(groups[0], glens[0], 0, &op->u.conv.lhs_batch, &op->u.conv.lhs_feat, op->u.conv.lhs_spatial, &nsp0)) return 0;
    if (!parse_conv_dim_spec(groups[1], glens[1], 1, &op->u.conv.rhs_in_feat, &op->u.conv.rhs_out_feat, op->u.conv.rhs_spatial, &nsp1)) return 0;
    if (!parse_conv_dim_spec(groups[2], glens[2], 0, &op->u.conv.out_batch, &op->u.conv.out_feat, op->u.conv.out_spatial, &nsp2)) return 0;
    if (nsp0 != nsp1 || nsp0 != nsp2) return 0;
    op->u.conv.n_spatial = nsp0;

    for (uint32_t i = 0; i < nsp0; i++) {
        op->u.conv.stride[i] = 1;
        op->u.conv.pad_lo[i] = 0;
        op->u.conv.pad_hi[i] = 0;
        op->u.conv.lhs_dilate[i] = 1;
        op->u.conv.rhs_dilate[i] = 1;
    }
    int64_t tmp[KHLO_MAX_SPATIAL];
    uint32_t tn = 0;
    if (parse_attr_list_i64(attrs, alen, "stride", tmp, KHLO_MAX_SPATIAL, &tn)) {
        if (tn != nsp0) return 0;
        for (uint32_t i = 0; i < nsp0; i++) op->u.conv.stride[i] = tmp[i];
    }
    if (parse_attr_list_i64(attrs, alen, "lhs_dilate", tmp, KHLO_MAX_SPATIAL, &tn)) {
        if (tn != nsp0) return 0;
        for (uint32_t i = 0; i < nsp0; i++) op->u.conv.lhs_dilate[i] = tmp[i];
    }
    if (parse_attr_list_i64(attrs, alen, "rhs_dilate", tmp, KHLO_MAX_SPATIAL, &tn)) {
        if (tn != nsp0) return 0;
        for (uint32_t i = 0; i < nsp0; i++) op->u.conv.rhs_dilate[i] = tmp[i];
    }
    /* pad = [[lo0, hi0], [lo1, hi1]] */
    size_t prem = 0;
    const char *pr = find_attr_key(attrs, alen, "pad", &prem);
    if (pr) {
        const char *pcur = pr;
        const char *pend = pr + prem;
        if (pcur >= pend || *pcur != '[') return 0;
        pcur++;
        for (uint32_t i = 0; i < nsp0; i++) {
            const char *o = (const char *)memchr(pcur, '[', (size_t)(pend - pcur));
            if (!o) return 0;
            const char *c = (const char *)memchr(o + 1, ']', (size_t)(pend - (o + 1)));
            if (!c) return 0;
            int64_t pair[2]; uint32_t pn = 0;
            if (!parse_i64_csv(o + 1, (size_t)(c - (o + 1)), pair, 2u, &pn) || pn != 2u) return 0;
            op->u.conv.pad_lo[i] = pair[0];
            op->u.conv.pad_hi[i] = pair[1];
            pcur = c + 1;
        }
    }
    op->u.conv.feature_group_count = 1;
    op->u.conv.batch_group_count = 1;
    (void)parse_attr_int(attrs, alen, "feature_group_count", &op->u.conv.feature_group_count);
    (void)parse_attr_int(attrs, alen, "batch_group_count", &op->u.conv.batch_group_count);
    if (op->u.conv.feature_group_count < 1 || op->u.conv.batch_group_count < 1) return 0;
    return 1;
}

static int parse_u32_arr_attr(const char *attrs, size_t alen, const char *key,
                              uint32_t *out, uint32_t max_n, uint32_t *out_n) {
    int64_t tmp[KER_ACCEL_MAX_RANK];
    uint32_t n = 0;
    if (!parse_attr_array_i64(attrs, alen, key, tmp, max_n, &n)) return 0;
    for (uint32_t i = 0; i < n; i++) {
        if (tmp[i] < 0 || tmp[i] >= (int64_t)KER_ACCEL_MAX_RANK) return 0;
        out[i] = (uint32_t)tmp[i];
    }
    *out_n = n;
    return 1;
}

static int parse_u32_list_attr(const char *attrs, size_t alen, const char *key,
                               uint32_t *out, uint32_t max_n, uint32_t *out_n) {
    int64_t tmp[KER_ACCEL_MAX_RANK];
    uint32_t n = 0;
    if (!parse_attr_list_i64(attrs, alen, key, tmp, max_n, &n)) return 0;
    for (uint32_t i = 0; i < n; i++) {
        if (tmp[i] < 0 || tmp[i] >= (int64_t)KER_ACCEL_MAX_RANK) return 0;
        out[i] = (uint32_t)tmp[i];
    }
    *out_n = n;
    return 1;
}

static int detect_binary_region_kind(const KhloBlock *blk, KhloOpKind *out_kind) {
    if (!blk || blk->n_args != 2u || blk->n_rets != 1u || blk->n_ops != 1u) return 0;
    const KhloOp *op = &blk->ops[0];
    if (op->n_inputs != 2u || op->n_results != 1u) return 0;
    if (op->inputs[0] != blk->arg_ids[0] || op->inputs[1] != blk->arg_ids[1]) return 0;
    if (op->results[0] != blk->ret_ids[0]) return 0;
    switch (op->kind) {
    case KHLO_OP_ADD:
    case KHLO_OP_MULTIPLY:
    case KHLO_OP_MAXIMUM:
    case KHLO_OP_MINIMUM:
    case KHLO_OP_AND:
    case KHLO_OP_OR:
        *out_kind = op->kind;
        return 1;
    default:
        return 0;
    }
}

static int finish_op(Parser *p, size_t line, const char *base, size_t base_len, uint32_t n_results,
                     KhloOpKind kind, const uint32_t *operands, uint32_t n_operands,
                     const char *attrs, size_t alen, const char *sig, size_t slen,
                     KhloBlock *reg0, KhloBlock *reg1, uint32_t n_regions) {
    if (p->n_frames == 0u) {
        set_err(p, line, "operation outside function body");
        return 0;
    }
    KhloBlock *cur_blk = p->frames[p->n_frames - 1u].block;

    KhloType *decl_in = NULL, *res_types = NULL;
    uint32_t n_decl_in = 0, n_res_types = 0;
    int has_in = 0;
    if (!parse_sig(sig, slen, &decl_in, &n_decl_in, &has_in, &res_types, &n_res_types)) {
        set_err(p, line, "invalid type signature");
        return 0;
    }
    if (n_res_types != n_results) {
        free(decl_in); free(res_types);
        set_err(p, line, "result count mismatch (%u vs %u)", n_results, n_res_types);
        return 0;
    }
    if (has_in) {
        if (n_decl_in != n_operands) {
            free(decl_in); free(res_types);
            set_err(p, line, "operand count mismatch (%u vs %u)", n_operands, n_decl_in);
            return 0;
        }
        for (uint32_t i = 0; i < n_operands; i++) {
            if (!khlo_type_eq(&p->mod->values[operands[i]], &decl_in[i])) {
                free(decl_in); free(res_types);
                set_err(p, line, "operand %u type mismatch", i);
                return 0;
            }
        }
    } else {
        for (uint32_t i = 0; i < n_operands; i++) {
            if (!khlo_type_eq(&p->mod->values[operands[i]], &res_types[0])) {
                free(decl_in); free(res_types);
                set_err(p, line, "short-form operand %u type mismatch", i);
                return 0;
            }
        }
    }
    free(decl_in);

    KhloOp op;
    memset(&op, 0, sizeof op);
    op.kind = kind;
    op.n_inputs = n_operands;
    if (n_operands > 0u) {
        op.inputs = (uint32_t *)malloc((size_t)n_operands * sizeof(uint32_t));
        if (!op.inputs) { free(res_types); set_err(p, line, "out of memory"); return 0; }
        memcpy(op.inputs, operands, (size_t)n_operands * sizeof(uint32_t));
    }
    op.n_results = n_results;
    op.results = (uint32_t *)malloc((size_t)n_results * sizeof(uint32_t));
    if (!op.results) { free(op.inputs); free(res_types); set_err(p, line, "out of memory"); return 0; }

    for (uint32_t i = 0; i < n_results; i++) {
        uint32_t vid = 0;
        if (!add_value(p, line, &res_types[i], &vid)) {
            free(op.inputs); free(op.results); free(res_types); return 0;
        }
        op.results[i] = vid;
    }

    /* Parse op-specific attributes */
    int attr_ok = 1;
    switch (kind) {
    case KHLO_OP_CONSTANT:
        if (n_operands != 0u || n_results != 1u) attr_ok = 0;
        else attr_ok = parse_dense_constant(attrs, alen, &res_types[0], &op);
        break;
    case KHLO_OP_ADD: case KHLO_OP_SUBTRACT: case KHLO_OP_MULTIPLY: case KHLO_OP_DIVIDE:
    case KHLO_OP_POWER: case KHLO_OP_MAXIMUM: case KHLO_OP_MINIMUM: case KHLO_OP_AND: case KHLO_OP_OR:
        attr_ok = (n_operands == 2u && n_results == 1u);
        break;
    case KHLO_OP_NEGATE: case KHLO_OP_ABS: case KHLO_OP_EXPONENTIAL: case KHLO_OP_LOG:
    case KHLO_OP_SQRT: case KHLO_OP_TANH: case KHLO_OP_SINE: case KHLO_OP_COSINE: case KHLO_OP_NOT:
    case KHLO_OP_CONVERT: case KHLO_OP_RESHAPE:
        attr_ok = (n_operands == 1u && n_results == 1u);
        break;
    case KHLO_OP_SELECT:
        attr_ok = (n_operands == 3u && n_results == 1u);
        break;
    case KHLO_OP_COMPARE: {
        attr_ok = 0;
        if (n_operands == 2u && n_results == 1u) {
            const char *needle = "#stablehlo<comparison_direction ";
            size_t nlen = strlen(needle);
            for (size_t i = 0; i + nlen + 2u <= alen; i++) {
                if (memcmp(attrs + i, needle, nlen) == 0) {
                    const char *d = attrs + i + nlen;
                    if (d[0] == 'E' && d[1] == 'Q') { op.u.compare.dir = KHLO_CMP_EQ; attr_ok = 1; }
                    else if (d[0] == 'N' && d[1] == 'E') { op.u.compare.dir = KHLO_CMP_NE; attr_ok = 1; }
                    else if (d[0] == 'L' && d[1] == 'T') { op.u.compare.dir = KHLO_CMP_LT; attr_ok = 1; }
                    else if (d[0] == 'L' && d[1] == 'E') { op.u.compare.dir = KHLO_CMP_LE; attr_ok = 1; }
                    else if (d[0] == 'G' && d[1] == 'T') { op.u.compare.dir = KHLO_CMP_GT; attr_ok = 1; }
                    else if (d[0] == 'G' && d[1] == 'E') { op.u.compare.dir = KHLO_CMP_GE; attr_ok = 1; }
                    break;
                }
            }
        }
        break;
    }
    case KHLO_OP_BROADCAST_IN_DIM:
        attr_ok = (n_operands == 1u && n_results == 1u) &&
                  parse_u32_arr_attr(attrs, alen, "broadcast_dimensions",
                                     op.u.bcast.dims, KER_ACCEL_MAX_RANK, &op.u.bcast.n_dims);
        break;
    case KHLO_OP_TRANSPOSE:
        attr_ok = (n_operands == 1u && n_results == 1u) &&
                  parse_u32_arr_attr(attrs, alen, "permutation",
                                     op.u.transpose.perm, KER_ACCEL_MAX_RANK, &op.u.transpose.n_perm);
        break;
    case KHLO_OP_SLICE: {
        uint32_t n0 = 0, n1 = 0, n2 = 0;
        attr_ok = (n_operands == 1u && n_results == 1u) &&
                  parse_attr_array_i64(attrs, alen, "start_indices", op.u.slice.starts, KER_ACCEL_MAX_RANK, &n0) &&
                  parse_attr_array_i64(attrs, alen, "limit_indices", op.u.slice.limits, KER_ACCEL_MAX_RANK, &n1) &&
                  parse_attr_array_i64(attrs, alen, "strides", op.u.slice.strides, KER_ACCEL_MAX_RANK, &n2) &&
                  n0 == n1 && n0 == n2;
        op.u.slice.n_dims = n0;
        break;
    }
    case KHLO_OP_PAD: {
        uint32_t n0 = 0, n1 = 0, n2 = 0;
        attr_ok = (n_operands == 2u && n_results == 1u) &&
                  parse_attr_array_i64(attrs, alen, "edge_padding_low", op.u.pad.low, KER_ACCEL_MAX_RANK, &n0) &&
                  parse_attr_array_i64(attrs, alen, "edge_padding_high", op.u.pad.high, KER_ACCEL_MAX_RANK, &n1) &&
                  parse_attr_array_i64(attrs, alen, "interior_padding", op.u.pad.interior, KER_ACCEL_MAX_RANK, &n2) &&
                  n0 == n1 && n0 == n2;
        op.u.pad.n_dims = n0;
        break;
    }
    case KHLO_OP_REVERSE:
        attr_ok = (n_operands == 1u && n_results == 1u) &&
                  parse_u32_arr_attr(attrs, alen, "dimensions",
                                     op.u.reverse.dims, KER_ACCEL_MAX_RANK, &op.u.reverse.n_dims);
        break;
    case KHLO_OP_CONCATENATE: {
        int64_t ax = -1;
        attr_ok = (n_operands >= 1u && n_results == 1u) &&
                  parse_attr_int(attrs, alen, "dimension", &ax) &&
                  ax >= 0 && ax < (int64_t)KER_ACCEL_MAX_RANK;
        if (attr_ok) op.u.concat.axis = (uint32_t)ax;
        break;
    }
    case KHLO_OP_DOT_GENERAL: {
        uint32_t nb0 = 0, nb1 = 0, nc0 = 0, nc1 = 0;
        (void)parse_u32_list_attr(attrs, alen, "lhs_batching_dimensions", op.u.dot.lhs_batch, KER_ACCEL_MAX_RANK, &nb0);
        (void)parse_u32_list_attr(attrs, alen, "rhs_batching_dimensions", op.u.dot.rhs_batch, KER_ACCEL_MAX_RANK, &nb1);
        (void)parse_u32_list_attr(attrs, alen, "lhs_contracting_dimensions", op.u.dot.lhs_contract, KER_ACCEL_MAX_RANK, &nc0);
        (void)parse_u32_list_attr(attrs, alen, "rhs_contracting_dimensions", op.u.dot.rhs_contract, KER_ACCEL_MAX_RANK, &nc1);
        attr_ok = (n_operands == 2u && n_results == 1u && nb0 == nb1 && nc0 == nc1);
        op.u.dot.n_batch = nb0;
        op.u.dot.n_contract = nc0;
        break;
    }
    case KHLO_OP_CONVOLUTION:
        attr_ok = (n_operands == 2u && n_results == 1u) && parse_conv_attrs(attrs, alen, &op);
        break;
    case KHLO_OP_REDUCE:
        attr_ok = (n_operands == 2u && n_results == 1u && n_regions == 1u && reg0 != NULL) &&
                  parse_u32_arr_attr(attrs, alen, "dimensions", op.u.reduce.dims, KER_ACCEL_MAX_RANK, &op.u.reduce.n_dims) &&
                  detect_binary_region_kind(reg0, &op.u.reduce.reducer_kind);
        op.u.reduce.body = reg0;
        break;
    case KHLO_OP_GATHER: {
        int64_t ivd = -1;
        op.u.gather.n_offset_dims = 0;
        (void)parse_u32_list_attr(attrs, alen, "offset_dims", op.u.gather.offset_dims, KER_ACCEL_MAX_RANK, &op.u.gather.n_offset_dims);
        (void)parse_u32_list_attr(attrs, alen, "collapsed_slice_dims", op.u.gather.collapsed_slice_dims, KER_ACCEL_MAX_RANK, &op.u.gather.n_collapsed);
        attr_ok = (n_operands == 2u && n_results == 1u) &&
                  parse_u32_list_attr(attrs, alen, "start_index_map", op.u.gather.start_index_map, KER_ACCEL_MAX_RANK, &op.u.gather.n_start_index_map) &&
                  parse_attr_int(attrs, alen, "index_vector_dim", &ivd) && ivd >= 0 && ivd <= (int64_t)KER_ACCEL_MAX_RANK &&
                  parse_attr_array_i64(attrs, alen, "slice_sizes", op.u.gather.slice_sizes, KER_ACCEL_MAX_RANK, &op.u.gather.n_slice_sizes);
        if (attr_ok) op.u.gather.index_vector_dim = (uint32_t)ivd;
        break;
    }
    case KHLO_OP_SCATTER: {
        int64_t ivd = -1;
        op.u.scatter.n_update_window_dims = 0;
        op.u.scatter.n_inserted_window_dims = 0;
        (void)parse_u32_list_attr(attrs, alen, "update_window_dims", op.u.scatter.update_window_dims, KER_ACCEL_MAX_RANK, &op.u.scatter.n_update_window_dims);
        (void)parse_u32_list_attr(attrs, alen, "inserted_window_dims", op.u.scatter.inserted_window_dims, KER_ACCEL_MAX_RANK, &op.u.scatter.n_inserted_window_dims);
        attr_ok = (n_operands == 3u && n_results == 1u && n_regions == 1u && reg0 != NULL) &&
                  parse_u32_list_attr(attrs, alen, "scatter_dims_to_operand_dims", op.u.scatter.scatter_dims_to_operand_dims, KER_ACCEL_MAX_RANK, &op.u.scatter.n_scatter_dims) &&
                  parse_attr_int(attrs, alen, "index_vector_dim", &ivd) && ivd >= 0 && ivd <= (int64_t)KER_ACCEL_MAX_RANK &&
                  detect_binary_region_kind(reg0, &op.u.scatter.combiner_kind);
        if (attr_ok) op.u.scatter.index_vector_dim = (uint32_t)ivd;
        op.u.scatter.body = reg0;
        break;
    }
    case KHLO_OP_DYNAMIC_SLICE:
        attr_ok = (n_operands >= 1u && n_results == 1u) &&
                  parse_attr_array_i64(attrs, alen, "slice_sizes", op.u.dyn_slice.slice_sizes, KER_ACCEL_MAX_RANK, &op.u.dyn_slice.n_slice_sizes);
        break;
    case KHLO_OP_DYNAMIC_UPDATE_SLICE:
        attr_ok = (n_operands >= 2u && n_results == 1u);
        break;
    case KHLO_OP_WHILE:
        attr_ok = (n_operands == n_results && n_regions == 2u && reg0 != NULL && reg1 != NULL &&
                   reg0->n_args == n_operands && reg0->n_rets == 1u &&
                   reg1->n_args == n_operands && reg1->n_rets == n_operands);
        op.u.while_op.cond = reg0;
        op.u.while_op.body = reg1;
        break;
    }

    free(res_types);

    if (!attr_ok) {
        free(op.inputs);
        free(op.results);
        if (kind == KHLO_OP_CONSTANT) free(op.u.constant.data);
        if (kind == KHLO_OP_REDUCE || kind == KHLO_OP_SCATTER) khlo_block_destroy(reg0);
        if (kind == KHLO_OP_WHILE) { khlo_block_destroy(reg0); khlo_block_destroy(reg1); }
        set_err(p, line, "invalid attributes or regions for op kind %d", (int)kind);
        return 0;
    }

    if (!block_add_op(p, line, cur_blk, &op)) {
        free(op.inputs);
        free(op.results);
        if (kind == KHLO_OP_CONSTANT) free(op.u.constant.data);
        if (kind == KHLO_OP_REDUCE || kind == KHLO_OP_SCATTER) khlo_block_destroy(reg0);
        if (kind == KHLO_OP_WHILE) { khlo_block_destroy(reg0); khlo_block_destroy(reg1); }
        return 0;
    }

    /* Register SSA names in current scope */
    if (n_results == 1u) {
        if (!scope_define(p, line, base, base_len, op.results[0])) return 0;
    } else {
        char buf[128];
        for (uint32_t i = 0; i < n_results; i++) {
            int n = snprintf(buf, sizeof buf, "%.*s#%u", (int)base_len, base, i);
            if (n <= 0 || (size_t)n >= sizeof buf) { set_err(p, line, "SSA name too long"); return 0; }
            if (!scope_define(p, line, buf, (size_t)n, op.results[i])) return 0;
        }
    }
    return 1;
}

static int parse_operands_and_types(Parser *p, size_t line, const char *s, size_t len,
                                    uint32_t **out_ids, uint32_t *out_n) {
    size_t cpos = 0;
    if (!rfind_top_colon(s, len, &cpos)) {
        set_err(p, line, "missing return type annotation");
        return 0;
    }
    Slice *toks = NULL; size_t ntoks = 0;
    if (!extract_value_tokens(s, cpos, &toks, &ntoks)) { set_err(p, line, "out of memory"); return 0; }
    KhloType *tys = NULL; uint32_t ntys = 0;
    if (!parse_type_list(s + cpos + 3u, len - cpos - 3u, &tys, &ntys)) {
        free(toks); set_err(p, line, "invalid return type list"); return 0;
    }
    if (ntoks != (size_t)ntys) {
        free(toks); free(tys); set_err(p, line, "return value/type count mismatch"); return 0;
    }
    uint32_t *ids = (ntoks > 0u) ? (uint32_t *)malloc(ntoks * sizeof(uint32_t)) : NULL;
    if (ntoks > 0u && !ids) { free(toks); free(tys); set_err(p, line, "out of memory"); return 0; }
    for (size_t i = 0; i < ntoks; i++) {
        uint32_t vid = 0;
        if (!scope_lookup(p, toks[i].ptr, toks[i].len, &vid)) {
            set_err(p, line, "undefined SSA value %.*s", (int)toks[i].len, toks[i].ptr);
            free(ids); free(toks); free(tys);
            return 0;
        }
        if (!khlo_type_eq(&p->mod->values[vid], &tys[i])) {
            set_err(p, line, "return value type mismatch for %.*s", (int)toks[i].len, toks[i].ptr);
            free(ids); free(toks); free(tys);
            return 0;
        }
        ids[i] = vid;
    }
    free(toks); free(tys);
    *out_ids = ids;
    *out_n = (uint32_t)ntoks;
    return 1;
}

static int parse_statement(Parser *p, size_t line, const char *s, size_t len) {
    if (starts_with(s, len, "module")) {
        if (p->in_module || p->seen_module || !ends_with(s, len, "{")) {
            set_err(p, line, "malformed module header");
            return 0;
        }
        size_t nlen = 0;
        const char *name = trim_view(s + 6u, len - 7u, &nlen);
        if (nlen > 0u && name[0] == '@') { name++; nlen--; }
        if (nlen >= sizeof p->mod->module_name) nlen = sizeof(p->mod->module_name) - 1u;
        memcpy(p->mod->module_name, name, nlen);
        p->mod->module_name[nlen] = '\0';
        p->in_module = 1;
        p->seen_module = 1;
        return 1;
    }

    if (starts_with(s, len, "func.func ")) {
        if (!p->in_module || p->seen_func || p->n_frames != 0u) {
            set_err(p, line, "unexpected func.func");
            return 0;
        }
        p->seen_func = 1;
        const char *rest = s + 10u;
        size_t rlen = len - 10u;
        const char *lp = (const char *)memchr(rest, '(', rlen);
        if (!lp) { set_err(p, line, "malformed func.func"); return 0; }
        size_t fnlen = 0;
        const char *fn = trim_view(rest, (size_t)(lp - rest), &fnlen);
        if (fnlen > 0u && fn[0] == '@') { fn++; fnlen--; }
        if (fnlen >= sizeof p->mod->func_name) fnlen = sizeof(p->mod->func_name) - 1u;
        memcpy(p->mod->func_name, fn, fnlen);
        p->mod->func_name[fnlen] = '\0';

        const char *sig = lp;
        size_t siglen = (size_t)((rest + rlen) - lp);
        int depth = 0;
        size_t close = 0; int found = 0;
        for (size_t i = 0; i < siglen; i++) {
            char c = sig[i];
            if (c == '-' && i + 1u < siglen && sig[i + 1u] == '>') { i++; continue; }
            if (c == '(' || c == '[' || c == '{' || c == '<') depth++;
            else if (c == ')' || c == ']' || c == '}' || c == '>') {
                depth--;
                if (c == ')' && depth == 0) { close = i; found = 1; break; }
            }
        }
        if (!found) { set_err(p, line, "unclosed func.func args"); return 0; }
        if (!push_scope(p, line)) return 0;

        Slice *arg_parts = NULL; size_t nargs = 0;
        if (!split_top_comma(sig + 1u, close - 1u, &arg_parts, &nargs)) {
            set_err(p, line, "out of memory"); return 0;
        }
        if (nargs > 0u) {
            p->mod->entry.arg_ids = (uint32_t *)malloc(nargs * sizeof(uint32_t));
            if (!p->mod->entry.arg_ids) { free(arg_parts); set_err(p, line, "out of memory"); return 0; }
        }
        p->mod->entry.n_args = (uint32_t)nargs;
        for (size_t i = 0; i < nargs; i++) {
            const char *col = (const char *)memchr(arg_parts[i].ptr, ':', arg_parts[i].len);
            if (!col) { free(arg_parts); set_err(p, line, "malformed func arg"); return 0; }
            size_t anlen = 0;
            const char *an = trim_view(arg_parts[i].ptr, (size_t)(col - arg_parts[i].ptr), &anlen);
            KhloType aty;
            if (!parse_tensor_type(col + 1, (size_t)((arg_parts[i].ptr + arg_parts[i].len) - (col + 1)), &aty)) {
                free(arg_parts); set_err(p, line, "invalid func arg type"); return 0;
            }
            uint32_t vid = 0;
            if (!add_value(p, line, &aty, &vid) || !scope_define(p, line, an, anlen, vid)) {
                free(arg_parts); return 0;
            }
            p->mod->entry.arg_ids[i] = vid;
        }
        free(arg_parts);

        size_t tlen = 0;
        const char *tail = trim_view(sig + close + 1u, siglen - close - 1u, &tlen);
        if (!ends_with(tail, tlen, "{")) { set_err(p, line, "missing '{' on func.func"); return 0; }
        tail = trim_view(tail, tlen - 1u, &tlen);
        if (starts_with(tail, tlen, "->")) {
            tail = trim_view(tail + 2u, tlen - 2u, &tlen);
            if (tlen >= 2u && tail[0] == '(' && tail[tlen - 1u] == ')') {
                if (!parse_type_list(tail + 1u, tlen - 2u, &p->func_res_types, &p->n_func_res_types)) {
                    set_err(p, line, "invalid func result types"); return 0;
                }
            } else {
                KhloType rt;
                if (!parse_tensor_type(tail, tlen, &rt)) {
                    set_err(p, line, "invalid func result type"); return 0;
                }
                p->func_res_types = (KhloType *)malloc(sizeof rt);
                if (!p->func_res_types) { set_err(p, line, "out of memory"); return 0; }
                p->func_res_types[0] = rt;
                p->n_func_res_types = 1u;
            }
        }
        Frame fr;
        memset(&fr, 0, sizeof fr);
        fr.is_region = 0;
        fr.block = &p->mod->entry;
        p->frames[p->n_frames++] = fr;
        return 1;
    }

    if (len == 1u && s[0] == '}') {
        if (p->n_frames > 0u) {
            if (p->frames[p->n_frames - 1u].is_region) {
                set_err(p, line, "unexpected '}' inside region op");
                return 0;
            }
            p->n_frames--;
            pop_scope(p);
            return 1;
        }
        if (p->in_module) {
            p->in_module = 0;
            return 1;
        }
        set_err(p, line, "unmatched '}'");
        return 0;
    }

    if (starts_with(s, len, "return") && (len == 6u || isspace((unsigned char)s[6]))) {
        if (p->n_frames != 1u || p->frames[0].is_region) {
            set_err(p, line, "return outside func body"); return 0;
        }
        size_t rlen = 0;
        const char *rest = trim_view(s + 6u, len - 6u, &rlen);
        uint32_t *ids = NULL; uint32_t n = 0;
        if (rlen > 0u) {
            if (!parse_operands_and_types(p, line, rest, rlen, &ids, &n)) return 0;
        }
        if (n != p->n_func_res_types) {
            free(ids); set_err(p, line, "return arity does not match func signature"); return 0;
        }
        for (uint32_t i = 0; i < n; i++) {
            if (!khlo_type_eq(&p->mod->values[ids[i]], &p->func_res_types[i])) {
                free(ids); set_err(p, line, "return type mismatch"); return 0;
            }
        }
        free(p->mod->entry.ret_ids);
        p->mod->entry.ret_ids = ids;
        p->mod->entry.n_rets = n;
        return 1;
    }

    if (starts_with(s, len, "func.return")) {
        size_t rlen = 0;
        const char *rest = trim_view(s + 11u, len - 11u, &rlen);
        if (p->n_frames != 1u || p->frames[0].is_region) {
            set_err(p, line, "func.return outside func body"); return 0;
        }
        uint32_t *ids = NULL; uint32_t n = 0;
        if (rlen > 0u && !parse_operands_and_types(p, line, rest, rlen, &ids, &n)) return 0;
        if (n != p->n_func_res_types) { free(ids); set_err(p, line, "func.return arity mismatch"); return 0; }
        free(p->mod->entry.ret_ids);
        p->mod->entry.ret_ids = ids;
        p->mod->entry.n_rets = n;
        return 1;
    }

    if (starts_with(s, len, "stablehlo.return")) {
        if (p->n_frames == 0u || !p->frames[p->n_frames - 1u].is_region) {
            set_err(p, line, "stablehlo.return outside region"); return 0;
        }
        size_t rlen = 0;
        const char *rest = trim_view(s + 16u, len - 16u, &rlen);
        uint32_t *ids = NULL; uint32_t n = 0;
        if (!parse_operands_and_types(p, line, rest, rlen, &ids, &n)) return 0;
        KhloBlock *blk = p->frames[p->n_frames - 1u].block;
        if (blk->ret_ids) { free(ids); set_err(p, line, "duplicate stablehlo.return"); return 0; }
        blk->ret_ids = ids;
        blk->n_rets = n;
        return 1;
    }

    if (starts_with(s, len, "^bb")) {
        if (p->n_frames == 0u || !p->frames[p->n_frames - 1u].is_region) {
            set_err(p, line, "block header outside region"); return 0;
        }
        const char *lp = (const char *)memchr(s, '(', len);
        const char *rp = NULL;
        for (size_t i = len; i > 0u; i--) { if (s[i - 1u] == ')') { rp = s + i - 1u; break; } }
        if (!lp || !rp || rp <= lp) { set_err(p, line, "malformed block header"); return 0; }
        Slice *parts = NULL; size_t nargs = 0;
        if (!split_top_comma(lp + 1, (size_t)(rp - (lp + 1)), &parts, &nargs)) {
            set_err(p, line, "out of memory"); return 0;
        }
        KhloBlock *blk = p->frames[p->n_frames - 1u].block;
        if (nargs > 0u) {
            blk->arg_ids = (uint32_t *)malloc(nargs * sizeof(uint32_t));
            if (!blk->arg_ids) { free(parts); set_err(p, line, "out of memory"); return 0; }
        }
        blk->n_args = (uint32_t)nargs;
        for (size_t i = 0; i < nargs; i++) {
            const char *col = (const char *)memchr(parts[i].ptr, ':', parts[i].len);
            if (!col) { free(parts); set_err(p, line, "malformed block arg"); return 0; }
            size_t anlen = 0;
            const char *an = trim_view(parts[i].ptr, (size_t)(col - parts[i].ptr), &anlen);
            KhloType aty;
            if (!parse_tensor_type(col + 1, (size_t)((parts[i].ptr + parts[i].len) - (col + 1)), &aty)) {
                free(parts); set_err(p, line, "invalid block arg type"); return 0;
            }
            uint32_t vid = 0;
            if (!add_value(p, line, &aty, &vid) || !scope_define(p, line, an, anlen, vid)) {
                free(parts); return 0;
            }
            blk->arg_ids[i] = vid;
        }
        free(parts);
        return 1;
    }

    if (len == 4u && memcmp(s, "}, {", 4) == 0) {
        if (p->n_frames == 0u || !p->frames[p->n_frames - 1u].is_region) {
            set_err(p, line, "unexpected '}, {' outside region op"); return 0;
        }
        Frame *fr = &p->frames[p->n_frames - 1u];
        if (fr->n_regions >= 2u) { set_err(p, line, "too many regions in op"); return 0; }
        pop_scope(p);
        if (!push_scope(p, line)) return 0;
        KhloBlock *nb = (KhloBlock *)calloc(1u, sizeof *nb);
        if (!nb) { set_err(p, line, "out of memory"); return 0; }
        fr->regions[fr->n_regions++] = nb;
        fr->block = nb;
        return 1;
    }

    if (starts_with(s, len, "})")) {
        if (p->n_frames == 0u || !p->frames[p->n_frames - 1u].is_region) {
            set_err(p, line, "unexpected '})'"); return 0;
        }
        Frame fr = p->frames[--p->n_frames];
        pop_scope(p);
        const char *rest = s + 2u;
        size_t rlen = len - 2u;
        size_t cpos = 0;
        if (!rfind_top_colon(rest, rlen, &cpos)) {
            free(fr.base_name); free(fr.operands);
            for (uint32_t r = 0; r < fr.n_regions; r++) khlo_block_destroy(fr.regions[r]);
            set_err(p, line, "region op missing signature");
            return 0;
        }
        int ok = finish_op(p, fr.start_line, fr.base_name, strlen(fr.base_name), fr.n_results,
                           fr.op_kind, fr.operands, fr.n_operands,
                           rest, cpos, rest + cpos + 3u, rlen - cpos - 3u,
                           fr.regions[0], fr.regions[1], fr.n_regions);
        free(fr.base_name);
        free(fr.operands);
        return ok;
    }

    if (s[0] == '%') {
        /* Find " = " */
        const char *eq = NULL;
        for (size_t i = 0; i + 3u <= len; i++) {
            if (s[i] == ' ' && s[i + 1u] == '=' && s[i + 2u] == ' ') { eq = s + i; break; }
        }
        if (!eq) { set_err(p, line, "malformed op statement"); return 0; }
        size_t lhs_len = 0;
        const char *lhs = trim_view(s, (size_t)(eq - s), &lhs_len);
        size_t rhs_len = 0;
        const char *rhs = trim_view(eq + 3u, (size_t)((s + len) - (eq + 3u)), &rhs_len);

        const char *base = lhs;
        size_t base_len = lhs_len;
        uint32_t n_results = 1u;
        const char *col = (const char *)memchr(lhs, ':', lhs_len);
        if (col) {
            base_len = (size_t)(col - lhs);
            char nbuf[32];
            size_t nlen = (size_t)((lhs + lhs_len) - (col + 1));
            if (nlen == 0u || nlen >= sizeof nbuf) { set_err(p, line, "bad result count"); return 0; }
            memcpy(nbuf, col + 1, nlen); nbuf[nlen] = '\0';
            char *ep = NULL;
            long long cnt = strtoll(nbuf, &ep, 10);
            if (!ep || *ep != '\0' || cnt < 1 || cnt > 4096) { set_err(p, line, "bad result count"); return 0; }
            n_results = (uint32_t)cnt;
        }

        /* Extract op name */
        const char *op_name = NULL;
        size_t op_name_len = 0;
        const char *after_name = NULL;
        size_t after_name_len = 0;
        if (rhs_len > 0u && rhs[0] == '"') {
            const char *q2 = (const char *)memchr(rhs + 1, '"', rhs_len - 1u);
            if (!q2) { set_err(p, line, "unclosed quoted op name"); return 0; }
            op_name = rhs + 1;
            op_name_len = (size_t)(q2 - (rhs + 1));
            after_name = q2 + 1;
            after_name_len = (size_t)((rhs + rhs_len) - after_name);
        } else {
            size_t i = 0;
            while (i < rhs_len && rhs[i] != ' ' && rhs[i] != '(') i++;
            op_name = rhs;
            op_name_len = i;
            after_name = rhs + i;
            after_name_len = rhs_len - i;
        }
        KhloOpKind kind;
        if (!map_op_kind(op_name, op_name_len, &kind)) {
            set_err(p, line, "unknown op '%.*s'", (int)op_name_len, op_name);
            return 0;
        }

        /* Region op opening? */
        if (ends_with(rhs, rhs_len, "({")) {
            if (p->n_frames >= KHLO_MAX_NESTING + 2u) {
                set_err(p, line, "region nesting exceeds limit"); return 0;
            }
            const char *head = after_name;
            size_t hlen = after_name_len >= 2u ? after_name_len - 2u : 0u;
            Slice *otoks = NULL; size_t nops = 0;
            if (!extract_value_tokens(head, hlen, &otoks, &nops)) { set_err(p, line, "out of memory"); return 0; }
            uint32_t *op_ids = (nops > 0u) ? (uint32_t *)malloc(nops * sizeof(uint32_t)) : NULL;
            if (nops > 0u && !op_ids) { free(otoks); set_err(p, line, "out of memory"); return 0; }
            for (size_t i = 0; i < nops; i++) {
                if (!scope_lookup(p, otoks[i].ptr, otoks[i].len, &op_ids[i])) {
                    set_err(p, line, "undefined operand %.*s", (int)otoks[i].len, otoks[i].ptr);
                    free(op_ids); free(otoks); return 0;
                }
            }
            free(otoks);
            if (!push_scope(p, line)) { free(op_ids); return 0; }
            KhloBlock *rb = (KhloBlock *)calloc(1u, sizeof *rb);
            if (!rb) { free(op_ids); pop_scope(p); set_err(p, line, "out of memory"); return 0; }
            char *bdup = str_dup_n(base, base_len);
            if (!bdup) { free(op_ids); khlo_block_destroy(rb); pop_scope(p); set_err(p, line, "out of memory"); return 0; }
            Frame fr;
            memset(&fr, 0, sizeof fr);
            fr.is_region = 1;
            fr.block = rb;
            fr.base_name = bdup;
            fr.n_results = n_results;
            fr.op_kind = kind;
            fr.operands = op_ids;
            fr.n_operands = (uint32_t)nops;
            fr.regions[0] = rb;
            fr.n_regions = 1u;
            fr.start_line = line;
            p->frames[p->n_frames++] = fr;
            return 1;
        }

        /* Single-line op */
        size_t cpos = 0;
        if (!rfind_top_colon(rhs, rhs_len, &cpos)) {
            set_err(p, line, "op missing type signature"); return 0;
        }
        const char *head = rhs;
        size_t hlen = cpos;
        const char *sig = rhs + cpos + 3u;
        size_t slen = rhs_len - cpos - 3u;

        /* Extract operands from part before '{' or 'dim_numbers' (for constants there are none) */
        uint32_t *op_ids = NULL;
        uint32_t nops = 0u;
        if (kind != KHLO_OP_CONSTANT) {
            const char *op_area = after_name;
            size_t op_area_len = (size_t)((head + hlen) - after_name);
            /* Stop before top-level '{' if present so attrs aren't scanned for '%' */
            for (size_t i = 0; i < op_area_len; i++) {
                if (op_area[i] == '{') { op_area_len = i; break; }
            }
            Slice *otoks = NULL; size_t nt = 0;
            if (!extract_value_tokens(op_area, op_area_len, &otoks, &nt)) {
                set_err(p, line, "out of memory"); return 0;
            }
            if (nt > 0u) {
                op_ids = (uint32_t *)malloc(nt * sizeof(uint32_t));
                if (!op_ids) { free(otoks); set_err(p, line, "out of memory"); return 0; }
                for (size_t i = 0; i < nt; i++) {
                    if (!scope_lookup(p, otoks[i].ptr, otoks[i].len, &op_ids[i])) {
                        set_err(p, line, "undefined operand %.*s", (int)otoks[i].len, otoks[i].ptr);
                        free(op_ids); free(otoks); return 0;
                    }
                }
                nops = (uint32_t)nt;
            }
            free(otoks);
        }

        int ok = finish_op(p, line, base, base_len, n_results, kind, op_ids, nops,
                           head, hlen, sig, slen, NULL, NULL, 0u);
        free(op_ids);
        return ok;
    }

    set_err(p, line, "unrecognized statement");
    return 0;
}

int khlo_parse_module(const char *mlir_utf8, size_t mlir_len,
                      KhloModule **out_mod, char *err_buf, size_t err_cap) {
    if (out_mod) *out_mod = NULL;
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!mlir_utf8 || !out_mod || mlir_len == 0u || mlir_len > KHLO_MAX_MLIR_BYTES) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "khlo: invalid or oversized MLIR buffer");
        return -1;
    }
    KhloModule *mod = (KhloModule *)calloc(1u, sizeof *mod);
    if (!mod) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "khlo: out of memory");
        return -1;
    }

    Parser p;
    memset(&p, 0, sizeof p);
    p.mod = mod;
    p.err_buf = err_buf;
    p.err_cap = err_cap;

    size_t pos = 0, line = 1u;
    while (pos < mlir_len && !p.has_err) {
        size_t eol = pos;
        while (eol < mlir_len && mlir_utf8[eol] != '\n') eol++;
        size_t slen = 0;
        const char *s = trim_view(mlir_utf8 + pos, eol - pos, &slen);
        if (slen > 0u && !(slen >= 2u && s[0] == '/' && s[1] == '/')) {
            (void)parse_statement(&p, line, s, slen);
        }
        pos = (eol < mlir_len) ? (eol + 1u) : mlir_len;
        line++;
    }

    if (!p.has_err) {
        if (!p.seen_module || !p.seen_func || p.in_module || p.n_frames != 0u) {
            set_err(&p, line, "unterminated or missing module/func.func");
        }
    }

    /* Clean up parser temporaries */
    while (p.n_frames > 0u) {
        Frame *fr = &p.frames[--p.n_frames];
        if (fr->is_region) {
            free(fr->base_name);
            free(fr->operands);
            for (uint32_t r = 0; r < fr->n_regions; r++) khlo_block_destroy(fr->regions[r]);
        }
    }
    while (p.n_scopes > 0u) pop_scope(&p);
    free(p.func_res_types);

    if (p.has_err) {
        khlo_module_free(mod);
        return -1;
    }
    *out_mod = mod;
    return 0;
}
