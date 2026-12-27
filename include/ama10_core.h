#ifndef AMA10_CORE_H
#define AMA10_CORE_H

#include "ama10_config.h"
#include "ama10_tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * AMA-10 Delta-Latent Recurrent Backbone (DLRB):
 *   - Prelude RMSNorm
 *   - Recurrent Core Block iterated R times (Geiping/Huginn latent reasoning):
 *       u^(r) = RMSNorm(h^(r) + gamma_inj * x_prelude)
 *       3:1 Hybrid Layer Stack:
 *         * Gated DeltaNet (L2-normalized keys, O(1) state matrix, exact delta rule)
 *         * GQA Attention (QK-Norm + RoPE) every 4th layer
 *         * SwiGLU FFN with optional native b1.58/QuEST QAT
 *   - Coda RMSNorm
 */

typedef enum {
    AMA10_LAYER_GDN = 0, /* Gated DeltaNet linear recurrent associative memory */
    AMA10_LAYER_GQA = 1  /* Grouped-Query Attention with QK-Norm & RoPE        */
} AMA10LayerType;

typedef struct {
    AMA10LayerType type;
    int D, n_heads, n_kv_heads, head_dim, d_ff;
    int use_qat, use_hadamard;

    /* Pre-mixer norm */
    float *g_norm1, *dg_norm1;

    /* Sequence mixer weights */
    float *wq, *dwq; /* [D, D] (or [n_heads*head_dim, D]) */
    float *wk, *dwk; /* [n_kv_heads*head_dim, D] for GQA; [D, D] for GDN */
    float *wv, *dwv; /* [n_kv_heads*head_dim, D] for GQA; [D, D] for GDN */
    float *wo, *dwo; /* [D, D] */

    /* GDN-specific per-head decay (alpha) & learning rate (beta) gates */
    float *wa, *dwa; /* [n_heads, D] */
    float *ba, *dba; /* [n_heads]    */
    float *wb, *dwb; /* [n_heads, D] */
    float *bb, *dbb; /* [n_heads]    */

    /* GQA-specific QK-Norm weights */
    float *gq_norm, *dgq_norm; /* [head_dim] */
    float *gk_norm, *dgk_norm; /* [head_dim] */

    /* Pre-FFN norm & Shared SwiGLU FFN */
    float *g_norm2, *dg_norm2;
    float *w_gate, *dw_gate; /* [d_ff, D] */
    float *w_up,   *dw_up;   /* [d_ff, D] */
    float *w_down, *dw_down; /* [D, d_ff] */

    /* Optional Shared + Top-K Routed Concept-MoE (2026.12.28) */
    int    n_experts, moe_top_k, moe_d_ff;
    float *w_router, *dw_router;                                      /* [E, D]        */
    float *w_egate[AMA10_MAX_EXPERTS], *dw_egate[AMA10_MAX_EXPERTS];  /* [moe_d_ff, D] */
    float *w_eup[AMA10_MAX_EXPERTS],   *dw_eup[AMA10_MAX_EXPERTS];    /* [moe_d_ff, D] */
    float *w_edown[AMA10_MAX_EXPERTS], *dw_edown[AMA10_MAX_EXPERTS];  /* [D, moe_d_ff] */
} AMA10Layer;

typedef struct {
    int n_layers;
    int D, n_heads, n_kv_heads, head_dim, d_ff;
    int default_recurrent_steps;
    int use_psdc; /* Enables AMA-10 Cross-Loop Error-Feedback (CLEF) */
    AMA10Layer *layers;

    /* Prelude / Input-Injection / Coda norms & scalar injection / error-feedback weights */
    float *g_prelude, *dg_prelude; /* [D] */
    float *g_inj,     *dg_inj;     /* [D] */
    float *gamma_inj, *dgamma_inj; /* [1] */
    float *eta_fb,    *deta_fb;    /* [1] CLEF momentum/error-feedback scalar */
    float *g_coda,    *dg_coda;    /* [D] */
} AMA10Core;

/* Per-layer activation cache (allocated per recurrent step r and layer l) */
typedef struct {
    float *x_in;       /* [M, D] */
    float *norm1;      /* [M, D] */
    float *rstd1;      /* [M]    */
    float *q, *k, *v;  /* [M, D] or [M, KV] */
    float *q_norm, *k_norm; /* GDN L2-normed or GQA QK-normed */
    float *q_invn, *k_invn; /* GDN [M, H] or GQA [M, H/KVH]   */
    float *a_sig, *b_sig;   /* GDN [M, H] alpha, beta         */
    float *gdn_states;      /* GDN [M+1, H, hd, hd]           */
    float *gdn_u;           /* GDN [M, H, hd]                 */
    float *attn_probs;      /* GQA [H, M, M]                  */
    float *mix_out;    /* [M, D] */
    float *post_mix;   /* [M, D] x_in + Wo(mix_out)      */
    float *norm2;      /* [M, D] */
    float *rstd2;      /* [M]    */
    float *ff_gate;    /* [M, d_ff] */
    float *ff_up;      /* [M, d_ff] */
    float *ff_act;     /* [M, d_ff] silu(gate) * up */
    float *moe_probs;  /* [M, E] router softmax probs (if n_experts > 0) */
    int   *moe_top_e;  /* [M, K] selected Top-K expert indices           */
    float *moe_top_w;  /* [M, K] selected Top-K gate weights             */
} AMA10LayerCache;

typedef struct {
    int max_M;
    int max_single_M; /* Per-sequence M cap for ragged-batched mode (== max_M in single mode) */
    int max_B;        /* Batch capacity (1 in single mode) */
    int max_R;
    int n_layers;
    int D;
    int last_M;
    int last_R;

    float *x_prelude;      /* [M, D] */
    float *prelude_rstd;   /* [M]    */
    float *h_states;       /* [(R+1), M, D] h^(0)..h^(R) */
    float *inj_pre;        /* [R, M, D] h^(r) + gamma * x_prelude */
    float *inj_rstd;       /* [R, M]    */
    float *inj_out;        /* [R, M, D] */
    float *coda_rstd;      /* [M]       */
    AMA10LayerCache *layer_caches; /* [R * n_layers] */
} AMA10CoreCache;

void ama10_core_init(AMA10Core *core, const AMA10Config *cfg,
                     AMA10ParamList *params, AMA10Rng *rng);
void ama10_core_free(AMA10Core *core);

void ama10_core_cache_alloc(AMA10CoreCache *cache, const AMA10Core *core,
                            int max_M, int max_R);
void ama10_core_cache_alloc_batched(AMA10CoreCache *cache, const AMA10Core *core,
                                    int max_B, int max_single_M, int max_R);
void ama10_core_cache_free(AMA10CoreCache *cache);

void ama10_core_forward(const AMA10Core *core, AMA10CoreCache *cache,
                        const float *z_in, float *z_out,
                        int M, int recurrent_steps);

void ama10_core_backward(const AMA10Core *core, const AMA10CoreCache *cache,
                         const float *z_in, const float *dz_out, float *dz_in);

/* Ragged-Batched RTX 4050 GPU-accelerated Forward & Backward across B sequences */
void ama10_core_forward_batched(const AMA10Core *core, AMA10CoreCache *cache,
                                const float *z_in, float *z_out,
                                const int *M_list, const int *M_offsets, int B,
                                int M_total, int recurrent_steps);

void ama10_core_backward_batched(const AMA10Core *core, const AMA10CoreCache *cache,
                                 const float *z_in, const float *dz_out, float *dz_in,
                                 const int *M_list, const int *M_offsets, int B,
                                 int M_total);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_CORE_H */
