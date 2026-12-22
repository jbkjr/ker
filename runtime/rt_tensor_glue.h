/* Ker v0.8 native tensor glue: the entry points compiled Ker code calls for
 * `std::tensor` primitives. Shapes, axes and permutations arrive as Ker
 * `Array[Int]` storages (KT_DTYPE_I64); tensors are KtTensor objects.
 * Ops that consume a tensor say so; all others borrow. Reductions,
 * comparisons and contractions follow the Rust reference oracle
 * (src/tensor/engine.rs) operation by operation, so `--eval` and `--native`
 * agree bit for bit. */
#ifndef KER_RT_TENSOR_GLUE_H
#define KER_RT_TENSOR_GLUE_H

#include "rt_tensor.h"

KtTensor *kt_tg_from_array(KtCtx *c, KtStorage *xs, uint16_t dtype, KtStorage *dims);
KtStorage *kt_tg_to_array_f64(KtCtx *c, KtTensor *t);
KtStorage *kt_tg_to_array_i64(KtCtx *c, KtTensor *t);
/* Boxed `Array[e]` for F32/BF16/F16 (KT_FLOAT) and I32/Bool (KT_INT) elements. */
KtStorage *kt_tg_to_array_val(KtCtx *c, KtTensor *t);
KtTensor *kt_tg_full_f(KtCtx *c, uint16_t dtype, double v, KtStorage *dims);
KtTensor *kt_tg_full_i(KtCtx *c, uint16_t dtype, int64_t v, KtStorage *dims);
KtTensor *kt_tg_full_b(KtCtx *c, int v, KtStorage *dims);
KtStorage *kt_tg_shape(KtCtx *c, KtTensor *t);
int64_t kt_tg_dim(KtCtx *c, KtTensor *t, int64_t axis);
int64_t kt_tg_numel(KtTensor *t);
double kt_tg_get_f(KtCtx *c, KtTensor *t, int r, int64_t i0, int64_t i1, int64_t i2, int64_t i3);
int64_t kt_tg_get_i(KtCtx *c, KtTensor *t, int r, int64_t i0, int64_t i1, int64_t i2, int64_t i3);
int kt_tg_get_b(KtCtx *c, KtTensor *t, int r, int64_t i0, int64_t i1, int64_t i2, int64_t i3);
double kt_tg_item_f(KtCtx *c, KtTensor *t);
int64_t kt_tg_item_i(KtCtx *c, KtTensor *t);
int kt_tg_item_b(KtCtx *c, KtTensor *t);
KtTensor *kt_tg_cast(KtCtx *c, KtTensor *t, uint16_t dtype);
KtTensor *kt_tg_reshape(KtCtx *c, KtTensor *t, KtStorage *dims);
KtTensor *kt_tg_permute(KtCtx *c, KtTensor *t, KtStorage *perm);
KtTensor *kt_tg_broadcast(KtCtx *c, KtTensor *t, KtStorage *dims);
KtTensor *kt_tg_unbroadcast(KtCtx *c, KtTensor *t, KtStorage *dims);
KtTensor *kt_tg_concat(KtCtx *c, KtTensor *a, KtTensor *b, int64_t axis);
KtTensor *kt_tg_slice(KtCtx *c, KtTensor *t, KtStorage *starts, KtStorage *lens);
KtTensor *kt_tg_pad(KtCtx *c, KtTensor *t, KtStorage *lo, KtStorage *hi);
KtTensor *kt_tg_gather(KtCtx *c, KtTensor *src, KtTensor *idx, int64_t axis);
KtTensor *kt_tg_scatter_new(KtCtx *c, KtTensor *idx, KtTensor *upd, int64_t axis, KtStorage *dims);
KtTensor *kt_tg_scatter_into(KtCtx *c, KtTensor *base, KtTensor *idx, KtTensor *upd, int64_t axis);
KtTensor *kt_tg_select(KtCtx *c, KtTensor *cond, KtTensor *a, KtTensor *b);
/* Consumes t (FBIP: in place when unique). */
KtTensor *kt_tg_unary(KtCtx *c, KtTensor *t, int op);
/* Consumes a and b (FBIP: in place when unique). */
KtTensor *kt_tg_binary(KtCtx *c, KtTensor *a, KtTensor *b, int op);
/* Consumes s, of rank 0, and t (FBIP: in place when t is unique). */
KtTensor *kt_tg_scale(KtCtx *c, KtTensor *s, KtTensor *t);
KtTensor *kt_tg_compare(KtCtx *c, KtTensor *a, KtTensor *b, int dir);
KtTensor *kt_tg_row_max_detached(KtCtx *c, KtTensor *t);
KtTensor *kt_tg_softmax(KtCtx *c, KtTensor *t, int64_t axis);
KtTensor *kt_tg_layernorm(KtCtx *c, KtTensor *x, KtTensor *g, KtTensor *b, double eps);
KtTensor *kt_tg_matmul(KtCtx *c, KtTensor *a, KtTensor *b);
KtTensor *kt_tg_bmm(KtCtx *c, KtTensor *a, KtTensor *b);
double kt_tg_dot_f(KtCtx *c, KtTensor *a, KtTensor *b);
int64_t kt_tg_dot_i(KtCtx *c, KtTensor *a, KtTensor *b);
KtTensor *kt_tg_dot_general(KtCtx *c, KtTensor *a, KtTensor *b, KtStorage *lc, KtStorage *rc, KtStorage *lb, KtStorage *rb);
KtTensor *kt_tg_conv2d(KtCtx *c, KtTensor *x, KtTensor *w, KtStorage *cfg);
KtTensor *kt_tg_conv2d_bi(KtCtx *c, KtTensor *gy, KtTensor *w, KtStorage *cfg, KtStorage *hw);
KtTensor *kt_tg_conv2d_bw(KtCtx *c, KtTensor *x, KtTensor *gy, KtStorage *cfg, KtStorage *hw);
double kt_tg_sum_f(KtCtx *c, KtTensor *t, int strict);
int64_t kt_tg_sum_i(KtCtx *c, KtTensor *t);
KtTensor *kt_tg_sum_axes(KtCtx *c, KtTensor *t, KtStorage *axes, int strict);
double kt_tg_max_f(KtCtx *c, KtTensor *t);
int64_t kt_tg_max_i(KtCtx *c, KtTensor *t);
int64_t kt_tg_argmax(KtCtx *c, KtTensor *t);
double kt_tg_mean_f(KtCtx *c, KtTensor *t);
KtStorage *kt_tg_show(KtCtx *c, KtTensor *t);
int kt_tg_eq(KtTensor *a, KtTensor *b);
int64_t kt_tg_cmp(KtTensor *a, KtTensor *b);
int kt_tg_same_bits(double a, double b);

#endif
