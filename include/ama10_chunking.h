#ifndef AMA10_CHUNKING_H
#define AMA10_CHUNKING_H

#include "ama10_config.h"
#include "ama10_tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * AMA-10 Original Contribution: Predictive-Surprise Dynamic Chunking (PS-DC)
 *   (Toggleable via cfg->use_psdc: 1 = AMA-10 PS-DC, 0 = Classic H-Net Cosine Baseline)
 *
 *   1. Local causal Conv1D (k=3) encoder over raw UTF-8 bytes / image patches / audio frames
 *   2. Causal one-step local state predictor e_hat_t = pred(e_{t-1}, e_{t-2}) -> innovation Delta_t = e_t - e_hat_t
 *   3. Dual-factor Modality-Adaptive Boundary Router:
 *        p_t = sigmoid(gamma_s * log(1 + ||Delta_t||^2 / D) + gamma_c * (2*c_t - 1) + beta_mod[mod_t])
 *   4. Dynamic selection b_t = (p_t >= 0.5) compressing length T -> M with ratio-balancing loss
 *   5. Causal EMA upsampling + Surprise-Gated Residual U-Net Fusion:
 *        o_t = RMSNorm(e_t + W_dec * z_ema_t + sigmoid(w_sgate * Delta_t + b_sgate) * Delta_t)
 */

typedef struct {
    int    D;
    float  target_ratio;
    float  ratio_weight;
    int    use_qat;
    int    use_hadamard;
    int    use_psdc;

    /* Shared encoder / router / decoder params */
    float *w_lconv;  /* [D, 6] multi-scale dilated causal conv (t, t-1, t-2, t-3, t-5, t-8) */
    float *b_lconv;  /* [D]                                                                 */
    float *w_q;      /* [D, D] boundary query proj   */
    float *w_k;      /* [D, D] boundary key proj     */
    float *w_dec;    /* [D, D] dechunker output proj */
    float *g_fuse;   /* [D] final fusion RMSNorm     */

    /* AMA-10 Original PS-DC + CSC (Causal Segment-Summary Chunking) params */
    float *w_pred;     /* [D, 2] causal 1-step state predictor */
    float *b_pred;     /* [D]                                  */
    float *gamma_s;    /* [1] predictive surprise log-energy weight */
    float *gamma_c;    /* [1] cosine dissimilarity weight           */
    float *beta_mod;   /* [3] modality-adaptive boundary bias       */
    float *w_sgate;    /* [D] surprise-gated residual weight        */
    float *b_sgate;    /* [D] surprise-gated residual bias          */
    float *alpha_pool; /* [1] CSC lossless segment-summary pooling weight */

    /* Corresponding gradient pointers */
    float *dw_lconv, *db_lconv;
    float *dw_q, *dw_k, *dw_dec, *dg_fuse;
    float *dw_pred, *db_pred, *dgamma_s, *dgamma_c, *dbeta_mod;
    float *dw_sgate, *db_sgate, *dalpha_pool;
} AMA10Chunker;

typedef struct {
    int    T;
    int    M;
    int    D;
    int   *mod;         /* [T] modality id cached for backward */
    float *conv_pre;    /* [T, D] */
    float *e_local;     /* [T, D] local encoded stream */
    float *delta;       /* [T, D] predictive innovation Delta_t = e_t - e_hat_t */
    float *energy;      /* [T]    E_t = ||Delta_t||^2 / D                       */
    float *psi;         /* [T]    log(1 + E_t)                                  */
    float *cos_d;       /* [T]    0.5 * (1 - cos(q_t, k_{t-1}))                 */
    float *sgate;       /* [T, D] sigmoid(w_sgate * Delta_t + b_sgate)          */
    float *q_raw;       /* [T, D] */
    float *k_raw;       /* [T, D] */
    float *q_norm;      /* [T, D] */
    float *k_norm;      /* [T, D] */
    float *q_invn;      /* [T]    */
    float *k_invn;      /* [T]    */
    float *p;           /* [T] boundary probabilities in (0, 1) */
    int   *b;           /* [T] binary boundary indicators       */
    int   *chunk_idx;   /* [T] indices of selected chunks (first M valid) */
    int   *chunk_of_t;  /* [T] mapping t -> active chunk index m(t) */
    float *z_chunk;     /* [T, D] packed chunk vectors (first M rows valid) */
    float *z_ema;       /* [T, D] EMA-upsampled core outputs */
    float *dec_proj;    /* [T, D] W_dec * z_ema              */
    float *fuse_pre;    /* [T, D] e_local + dec_proj (+ sgate * delta) */
    float *fuse_rstd;   /* [T]    */
    float  ratio_loss;
    float  actual_ratio;
} AMA10ChunkCache;

void ama10_chunker_init(AMA10Chunker *ch, const AMA10Config *cfg,
                        AMA10ParamList *params, AMA10Rng *rng);

void ama10_chunk_cache_alloc(AMA10ChunkCache *cache, int max_T, int D);
void ama10_chunk_cache_free(AMA10ChunkCache *cache);

int  ama10_chunker_encode_ex(const AMA10Chunker *ch, AMA10ChunkCache *cache,
                             const float *x_in, const int *mod,
                             const int *role, const int *tokens, int T);
int  ama10_chunker_encode(const AMA10Chunker *ch, AMA10ChunkCache *cache,
                          const float *x_in, const int *mod, int T);

void ama10_chunker_decode(const AMA10Chunker *ch, AMA10ChunkCache *cache,
                          const float *z_core_out, float *y_out);

void ama10_chunker_decode_backward(const AMA10Chunker *ch, const AMA10ChunkCache *cache,
                                   const float *z_core_out, const float *dy_out,
                                   float *dz_core_out, float *de_local_accum,
                                   float *ddelta_accum, float *dp_accum);

void ama10_chunker_encode_backward(const AMA10Chunker *ch, const AMA10ChunkCache *cache,
                                   const float *x_in, const float *dz_chunk,
                                   const float *de_local_from_decode,
                                   const float *ddelta_from_decode,
                                   const float *dp_from_decode,
                                   float *dx_in);

int  ama10_utf8_encode(const char *utf8_str, int *out_tokens, int max_tokens, int add_bos, int add_eos);
int  ama10_utf8_decode(const int *tokens, int n_tokens, char *out_utf8, int max_bytes);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CHUNKING_H */
