#ifndef AMA10_CHUNKING_H
#define AMA10_CHUNKING_H

#include "ama10_config.h"
#include "ama10_tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * H-Net inspired Omni-Stream Dynamic Chunking (OS-DC):
 *   1. Local causal Conv1D (k=3) encoder over raw bytes / image patches / audio frames
 *   2. Cosine-similarity boundary router p_t = 0.5 * (1 - cos(q_t, k_{t-1}))
 *   3. Dynamic selection b_t = (p_t >= 0.5) compressing length T -> M
 *   4. Ratio-balancing auxiliary loss (H-Net Eq. 10)
 *   5. Causal EMA upsampling dechunker z_tilde_t = p_t * z_bar_t + (1 - p_t) * z_tilde_{t-1}
 *   6. Residual U-Net fusion into full-resolution omni stream
 */

typedef struct {
    int    D;
    float  target_ratio;
    float  ratio_weight;
    int    use_qat;
    int    use_hadamard;

    /* Parameters (owned by model's AMA10ParamList) */
    float *w_lconv;  /* [D, 3] depthwise causal conv */
    float *b_lconv;  /* [D]                          */
    float *w_q;      /* [D, D] boundary query proj   */
    float *w_k;      /* [D, D] boundary key proj     */
    float *w_dec;    /* [D, D] dechunker output proj */
    float *g_fuse;   /* [D] final fusion RMSNorm     */

    /* Corresponding gradient pointers */
    float *dw_lconv;
    float *db_lconv;
    float *dw_q;
    float *dw_k;
    float *dw_dec;
    float *dg_fuse;
} AMA10Chunker;

typedef struct {
    int    T;
    int    M;           /* Number of selected dynamic chunks */
    int    D;
    float *conv_pre;    /* [T, D] */
    float *e_local;     /* [T, D] local encoded stream (also U-Net residual) */
    float *q_raw;       /* [T, D] */
    float *k_raw;       /* [T, D] */
    float *q_norm;      /* [T, D] */
    float *k_norm;      /* [T, D] */
    float *q_invn;      /* [T]    */
    float *k_invn;      /* [T]    */
    float *p;           /* [T] boundary probabilities in [0, 1] */
    int   *b;           /* [T] binary boundary indicators       */
    int   *chunk_idx;   /* [T] indices of selected chunks (first M valid) */
    int   *chunk_of_t;  /* [T] mapping t -> active chunk index m(t) */
    float *z_chunk;     /* [T, D] packed chunk vectors (first M rows valid) */
    float *z_ema;       /* [T, D] EMA-upsampled core outputs */
    float *dec_proj;    /* [T, D] W_dec * z_ema              */
    float *fuse_pre;    /* [T, D] e_local + dec_proj         */
    float *fuse_rstd;   /* [T]    */
    float  ratio_loss;  /* Unweighted H-Net ratio balance loss */
    float  actual_ratio;/* M / T */
} AMA10ChunkCache;

void ama10_chunker_init(AMA10Chunker *ch, const AMA10Config *cfg,
                        AMA10ParamList *params, AMA10Rng *rng);

void ama10_chunk_cache_alloc(AMA10ChunkCache *cache, int max_T, int D);
void ama10_chunk_cache_free(AMA10ChunkCache *cache);

/* Encode + Dynamic Chunk: x_in[T, D] -> cache->z_chunk[M, D], returns M */
int  ama10_chunker_encode(const AMA10Chunker *ch, AMA10ChunkCache *cache,
                          const float *x_in, int T);

/* Dechunk + U-Net Residual Fusion: z_core_out[M, D] -> y_out[T, D] */
void ama10_chunker_decode(const AMA10Chunker *ch, AMA10ChunkCache *cache,
                          const float *z_core_out, float *y_out);

/* Backward through Decode -> produces dz_core_out[M, D] and accumulates into dechunker grads */
void ama10_chunker_decode_backward(const AMA10Chunker *ch, const AMA10ChunkCache *cache,
                                   const float *z_core_out, const float *dy_out,
                                   float *dz_core_out, float *de_local_accum,
                                   float *dp_accum);

/* Backward through Router + Ratio Loss + Local Encoder -> produces dx_in[T, D] */
void ama10_chunker_encode_backward(const AMA10Chunker *ch, const AMA10ChunkCache *cache,
                                   const float *x_in, const float *dz_chunk,
                                   const float *de_local_from_decode,
                                   const float *dp_from_decode,
                                   float *dx_in);

/* Raw UTF-8 helpers (zero-tokenizer multilingual encoding/decoding) */
int  ama10_utf8_encode(const char *utf8_str, int *out_tokens, int max_tokens, int add_bos, int add_eos);
int  ama10_utf8_decode(const int *tokens, int n_tokens, char *out_utf8, int max_bytes);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CHUNKING_H */
