#ifndef AMA10_TENSOR_H
#define AMA10_TENSOR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Deterministic SplitMix64 + Xoshiro256** PRNG */
typedef struct {
    uint64_t s[4];
} AMA10Rng;

void     ama10_rng_seed(AMA10Rng *rng, uint64_t seed);
uint64_t ama10_rng_u64(AMA10Rng *rng);
float    ama10_rng_uniform(AMA10Rng *rng);   /* [0, 1) */
float    ama10_rng_normal(AMA10Rng *rng);    /* N(0, 1) via Box-Muller */

/* Aligned memory helpers */
float *ama10_alloc_f32(size_t n);
void   ama10_free(void *ptr);
void   ama10_zero_f32(float *x, size_t n);

/* Parameter registry for Muon + AdamW, grad clipping, checkpointing, gradcheck */
typedef struct {
    float      *data;
    float      *grad;
    int         rows;
    int         cols;
    size_t      numel;
    int         is_matrix_2d; /* 1 -> Muon optimizer, 0 -> AdamW */
    const char *name;
} AMA10Param;

typedef struct {
    AMA10Param *items;
    size_t      count;
    size_t      capacity;
    size_t      total_numel;
} AMA10ParamList;

void   ama10_param_list_init(AMA10ParamList *list);
void   ama10_param_list_free(AMA10ParamList *list);
float *ama10_param_register(AMA10ParamList *list, int rows, int cols,
                            int is_matrix_2d, const char *name,
                            AMA10Rng *rng, float init_std, int init_ones);
void   ama10_param_zero_grad(AMA10ParamList *list);
float  ama10_param_clip_grad_norm(AMA10ParamList *list, float max_norm);

/* Math & Linear Algebra primitives (forward + exact backward) */

/* Fast Walsh-Hadamard Transform (in-place orthonormal, n must be power of 2).
   Self-inverse: FWHT(FWHT(x)) == x. Used for QuEST outlier suppression. */
void ama10_fwht_inplace(float *x, int n);

/* Native BitNet b1.58 ternary quantization with AbsMean scaling:
   W_q = scale * clip(round(W / scale), -1, 1). Returns scale. */
float ama10_quant_ternary_weight(const float *w, float *w_q, size_t n);

/* Linear layer: Y[T, out] = X[T, in] @ W[out, in]^T + b[out] (b optional).
   If use_qat != 0, applies native b1.58 ternary STE (and optional FWHT if use_hadamard != 0). */
void ama10_linear_forward(float *y, const float *x, const float *w, const float *b,
                          int T, int in_dim, int out_dim,
                          int use_qat, int use_hadamard);

void ama10_linear_backward(float *dx, float *dw, float *db,
                           const float *dy, const float *x, const float *w,
                           int T, int in_dim, int out_dim,
                           int use_qat, int use_hadamard);

/* RMSNorm: y = (x / rms(x)) * g, rms = sqrt(mean(x^2) + eps) */
void ama10_rmsnorm_forward(float *y, float *rstd, const float *x, const float *g,
                           int T, int D, float eps);
void ama10_rmsnorm_backward(float *dx, float *dg, const float *dy,
                            const float *x, const float *g, const float *rstd,
                            int T, int D);

/* Vector L2 normalization per row: y = x / (||x||_2 + eps) */
void ama10_l2norm_forward(float *y, float *inv_norm, const float *x, int T, int D, float eps);
void ama10_l2norm_backward(float *dx, const float *dy, const float *y, const float *inv_norm,
                           int T, int D);

/* SiLU activation: y = x * sigmoid(x) */
float ama10_silu(float x);
float ama10_silu_grad(float x);

/* Rotary Positional Embedding (RoPE) for [T, n_heads, head_dim] */
void ama10_rope_forward(float *x, int T, int n_heads, int head_dim, float theta);
void ama10_rope_backward(float *dx, int T, int n_heads, int head_dim, float theta);

/* Softmax + Cross-Entropy loss over masked positions (target < 0 skipped) */
float ama10_cross_entropy_forward_backward(float *dlogits, const float *logits,
                                           const int *targets, int T, int V,
                                           int *out_valid_count);

/* Pack FP32 weight matrix into compact 2-bit ternary format (4 weights/byte + 1 float scale) */
size_t ama10_pack_ternary_2bit(const float *w, size_t n, uint8_t *out_bytes, float *out_scale);
void   ama10_unpack_ternary_2bit(const uint8_t *in_bytes, size_t n, float scale, float *out_w);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_TENSOR_H */
