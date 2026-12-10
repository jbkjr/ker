#ifndef KER_KHLO_PARSE_H
#define KER_KHLO_PARSE_H

/* Shared canonical StableHLO C11 parser for Ker v1.1.
 * Zero dependency on runtime_v2.h; depends only on ker_accel_abi.h and C11 stdlib.
 * Parses the exact canonical StableHLO MLIR subset emitted by src/tensor/stablehlo.rs. */

#include "../../runtime/ker_accel_abi.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KHLO_MAX_SPATIAL 4u
#define KHLO_MAX_NESTING 32u

typedef struct {
    uint32_t dtype; /* KA_DTYPE_* */
    uint32_t rank;  /* 0 .. KER_ACCEL_MAX_RANK */
    int64_t  dims[KER_ACCEL_MAX_RANK];
} KhloType;

typedef enum {
    KHLO_OP_CONSTANT = 0,
    KHLO_OP_ADD,
    KHLO_OP_SUBTRACT,
    KHLO_OP_MULTIPLY,
    KHLO_OP_DIVIDE,
    KHLO_OP_POWER,
    KHLO_OP_NEGATE,
    KHLO_OP_ABS,
    KHLO_OP_EXPONENTIAL,
    KHLO_OP_LOG,
    KHLO_OP_SQRT,
    KHLO_OP_TANH,
    KHLO_OP_SINE,
    KHLO_OP_COSINE,
    KHLO_OP_MAXIMUM,
    KHLO_OP_MINIMUM,
    KHLO_OP_AND,
    KHLO_OP_OR,
    KHLO_OP_NOT,
    KHLO_OP_COMPARE,
    KHLO_OP_SELECT,
    KHLO_OP_CONVERT,
    KHLO_OP_RESHAPE,
    KHLO_OP_BROADCAST_IN_DIM,
    KHLO_OP_TRANSPOSE,
    KHLO_OP_SLICE,
    KHLO_OP_PAD,
    KHLO_OP_REVERSE,
    KHLO_OP_CONCATENATE,
    KHLO_OP_DOT_GENERAL,
    KHLO_OP_CONVOLUTION,
    KHLO_OP_REDUCE,
    KHLO_OP_GATHER,
    KHLO_OP_SCATTER,
    KHLO_OP_DYNAMIC_SLICE,
    KHLO_OP_DYNAMIC_UPDATE_SLICE,
    KHLO_OP_WHILE
} KhloOpKind;

typedef enum {
    KHLO_CMP_EQ = 0,
    KHLO_CMP_NE = 1,
    KHLO_CMP_LT = 2,
    KHLO_CMP_LE = 3,
    KHLO_CMP_GT = 4,
    KHLO_CMP_GE = 5
} KhloCmpDir;

typedef struct KhloBlock KhloBlock;

typedef struct {
    KhloOpKind kind;
    uint32_t  *inputs;
    uint32_t   n_inputs;
    uint32_t  *results;
    uint32_t   n_results;
    union {
        struct {
            int      is_splat;
            uint8_t  splat_bytes[8];
            uint8_t *data;       /* non-NULL when !is_splat && data_bytes > 0 */
            size_t   data_bytes;
        } constant;
        struct {
            KhloCmpDir dir;
        } compare;
        struct {
            uint32_t dims[KER_ACCEL_MAX_RANK];
            uint32_t n_dims;
        } bcast;
        struct {
            uint32_t perm[KER_ACCEL_MAX_RANK];
            uint32_t n_perm;
        } transpose;
        struct {
            int64_t  starts[KER_ACCEL_MAX_RANK];
            int64_t  limits[KER_ACCEL_MAX_RANK];
            int64_t  strides[KER_ACCEL_MAX_RANK];
            uint32_t n_dims;
        } slice;
        struct {
            int64_t  low[KER_ACCEL_MAX_RANK];
            int64_t  high[KER_ACCEL_MAX_RANK];
            int64_t  interior[KER_ACCEL_MAX_RANK];
            uint32_t n_dims;
        } pad;
        struct {
            uint32_t dims[KER_ACCEL_MAX_RANK];
            uint32_t n_dims;
        } reverse;
        struct {
            uint32_t axis;
        } concat;
        struct {
            uint32_t lhs_batch[KER_ACCEL_MAX_RANK];
            uint32_t rhs_batch[KER_ACCEL_MAX_RANK];
            uint32_t n_batch;
            uint32_t lhs_contract[KER_ACCEL_MAX_RANK];
            uint32_t rhs_contract[KER_ACCEL_MAX_RANK];
            uint32_t n_contract;
        } dot;
        struct {
            uint32_t n_spatial;
            uint32_t lhs_batch;
            uint32_t lhs_feat;
            uint32_t lhs_spatial[KHLO_MAX_SPATIAL];
            uint32_t rhs_in_feat;
            uint32_t rhs_out_feat;
            uint32_t rhs_spatial[KHLO_MAX_SPATIAL];
            uint32_t out_batch;
            uint32_t out_feat;
            uint32_t out_spatial[KHLO_MAX_SPATIAL];
            int64_t  stride[KHLO_MAX_SPATIAL];
            int64_t  pad_lo[KHLO_MAX_SPATIAL];
            int64_t  pad_hi[KHLO_MAX_SPATIAL];
            int64_t  lhs_dilate[KHLO_MAX_SPATIAL];
            int64_t  rhs_dilate[KHLO_MAX_SPATIAL];
            int64_t  feature_group_count;
            int64_t  batch_group_count;
        } conv;
        struct {
            uint32_t   dims[KER_ACCEL_MAX_RANK];
            uint32_t   n_dims;
            KhloOpKind reducer_kind; /* KHLO_OP_ADD/MAXIMUM/MINIMUM/AND/OR/MULTIPLY */
            KhloBlock *body;
        } reduce;
        struct {
            uint32_t offset_dims[KER_ACCEL_MAX_RANK];
            uint32_t n_offset_dims;
            uint32_t collapsed_slice_dims[KER_ACCEL_MAX_RANK];
            uint32_t n_collapsed;
            uint32_t start_index_map[KER_ACCEL_MAX_RANK];
            uint32_t n_start_index_map;
            uint32_t index_vector_dim;
            int64_t  slice_sizes[KER_ACCEL_MAX_RANK];
            uint32_t n_slice_sizes;
        } gather;
        struct {
            uint32_t   update_window_dims[KER_ACCEL_MAX_RANK];
            uint32_t   n_update_window_dims;
            uint32_t   inserted_window_dims[KER_ACCEL_MAX_RANK];
            uint32_t   n_inserted_window_dims;
            uint32_t   scatter_dims_to_operand_dims[KER_ACCEL_MAX_RANK];
            uint32_t   n_scatter_dims;
            uint32_t   index_vector_dim;
            KhloOpKind combiner_kind; /* KHLO_OP_ADD etc. */
            KhloBlock *body;
        } scatter;
        struct {
            int64_t  slice_sizes[KER_ACCEL_MAX_RANK];
            uint32_t n_slice_sizes;
        } dyn_slice;
        struct {
            KhloBlock *cond;
            KhloBlock *body;
        } while_op;
    } u;
} KhloOp;

struct KhloBlock {
    uint32_t *arg_ids;
    uint32_t  n_args;
    KhloOp   *ops;
    uint32_t  n_ops;
    uint32_t  cap_ops;
    uint32_t *ret_ids;
    uint32_t  n_rets;
};

typedef struct {
    char      module_name[128];
    char      func_name[128];
    KhloType *values;
    uint32_t  n_values;
    uint32_t  cap_values;
    KhloBlock entry;
    int       has_f64;
} KhloModule;

/* Exact dtype size in bytes (0 if invalid). */
size_t khlo_dtype_size(uint32_t dtype);
int khlo_dtype_is_float(uint32_t dtype);
int khlo_dtype_is_int(uint32_t dtype);

/* Overflow-checked numel and byte size. Returns 1 on success, 0 on overflow/invalid. */
int khlo_type_numel(const KhloType *t, uint64_t *out);
int khlo_type_nbytes(const KhloType *t, uint64_t *out);
int khlo_type_eq(const KhloType *a, const KhloType *b);

/* Exact IEEE-754 half/bfloat16 conversions matching Ker's CPU oracle. */
uint16_t khlo_f32_to_bf16(float x);
float    khlo_bf16_to_f32(uint16_t b);
uint16_t khlo_f32_to_f16(float x);
float    khlo_f16_to_f32(uint16_t h);
uint16_t khlo_f64_to_bf16(double x);
uint16_t khlo_f64_to_f16(double x);

/* Parse canonical StableHLO MLIR text into a freshly allocated KhloModule.
 * Returns 0 on success (setting *out_mod), non-zero on syntax/validation error
 * (writing a diagnostic to err_buf if non-NULL). */
int khlo_parse_module(const char *mlir_utf8, size_t mlir_len,
                      KhloModule **out_mod, char *err_buf, size_t err_cap);

void khlo_module_free(KhloModule *mod);

#ifdef __cplusplus
}
#endif

#endif /* KER_KHLO_PARSE_H */
