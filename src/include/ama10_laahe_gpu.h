/*
 * AMA-10 Phase-3 Native Pure C11 GPU LA-AHE (A12 Joint Dynamic Boundary) Production Engine
 *  - 100% Pure C11 + CUDA Driver API + NVRTC + cuBLAS (ZERO Python, ZERO PyTorch, ZERO nvcc)
 *  - Lossless Byte (0..255) + Disjoint Trusted Protocol (256..319) Codec (V=320, tied lm_head)
 *  - Local Causal Conv Encoder (k=4) -> A12 Joint Dynamic Boundary Router (H-Net Cosine +
 *    Latent Semantic Bernoulli-JS + Low-Rank ByteFlow + Byte Entropy + Exact L_ratio) ->
 *    Compact CSR Chunking -> Shared Recursive Causal Transformer Core (NeDO C:Scalar K loops) ->
 *    Exact Differentiable Causal EMA Dechunking -> Local Causal Conv Decoder -> Byte Logits
 *  - Pure C11 GPU Optimizer (AdamW + optional Muon NS-5 on 2D trunk matrices)
 *  - Native Checkpoint Save/Load + Real UTF-8 Byte/Grapheme Streaming Generation & Metrics
 *
 * Creators: developer toewpq & collaborator Antigravity
 */
#ifndef AMA10_LAAHE_GPU_H
#define AMA10_LAAHE_GPU_H

#include "ama10_cuda.h"
#include "ama10_runtime.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int vocab_size;     /* 320 (0..255 raw UTF-8 bytes + 256..319 disjoint trusted protocol) */
    int d_model;        /* e.g. 256 or 512 */
    int n_heads;        /* e.g. 4 or 8 */
    int ffn_dim;        /* e.g. 1024 or 1536 */
    int n_layers;       /* core transformer layers on compressed chunks (e.g. 4 or 6) */
    int think_loops;    /* recursive NeDO latent loops on compressed chunk core (1..4) */
    int max_seq_len;    /* raw byte sequence length L (e.g. 256 or 512) */
    int batch_size;     /* B */
    int conv_k;         /* causal local conv kernel width (4) */
    float target_ratio; /* target compression ratio N (e.g. 4.0f) */
    float ratio_alpha;  /* L_ratio auxiliary loss weight (default 0.20f) */
    int use_joint_a12;  /* 1 = A12 Joint (Cosine + SemJS + ByteFlow + Ent); 0 = H-Net Cosine only */
    int use_muon;       /* 1 = Muon NS-5 on 2D core matrices + AdamW on emb/conv/norms */
    int use_bf16_tc;    /* 1 = sm_89 BF16 Tensor Core GEMMs + persistent BF16 weight mirror (3-4x faster!) */
} ama10_laahe_gpu_cfg_t;

typedef struct {
    /* Core transformer layer weights (FP32 on GPU) */
    CUdeviceptr ln1_w, ln2_w;           /* [D] */
    CUdeviceptr wq, wk, wv, wo;         /* [D, D] */
    CUdeviceptr w1, w2;                 /* [F, D], [D, F] (GELU/SiLU MLP) */
    CUdeviceptr d_ln1_w, d_ln2_w;
    CUdeviceptr d_wq, d_wk, d_wv, d_wo;
    CUdeviceptr d_w1, d_w2;
} ama10_laahe_core_layer_t;

typedef struct {
    ama10_laahe_gpu_cfg_t cfg;
    ama10_cuda_ctx_t cu;
    CUmodule mod;
    /* NVRTC kernels */
    CUfunction k_emb_fwd, k_emb_bwd;
    CUfunction k_conv4_fwd, k_conv4_bwd;
    CUfunction k_rmsnorm_fwd, k_rmsnorm_bwd;
    CUfunction k_causal_attn_fwd, k_causal_attn_bwd;
    CUfunction k_rope_qk;
    CUfunction k_silu_fwd, k_silu_bwd;
    CUfunction k_add_f32, k_scale_f32, k_axpby_f32;
    CUfunction k_router_a12_fwd, k_router_a12_bwd;
    CUfunction k_pack_gather_fwd, k_pack_scatter_bwd;
    CUfunction k_dechunk_ema_fwd, k_dechunk_ema_bwd;
    CUfunction k_ce_loss_fwd_bwd;
    CUfunction k_adamw_f32;
    CUfunction k_grad_norm_sq;
    CUfunction k_muon_prep_f32, k_muon_apply_f32;
    CUfunction k_f32_to_bf16, k_scale_by_inv_sqrt;

    /* Contiguous FP32 parameter, BF16 mirror, gradient, Adam m & v arenas on GPU */
    CUdeviceptr d_params, d_params_bf16, d_grads, d_opt_m, d_opt_v;
    CUdeviceptr d_bf16_a, d_bf16_b;
    size_t n_params;
    int opt_step;
    uint64_t total_bytes_seen;
    uint64_t total_chunks_seen;

    /* Named weight / grad pointers inside d_params / d_grads */
    CUdeviceptr w_emb, d_w_emb;             /* [V, D] tied with lm_head */
    CUdeviceptr w_enc_conv, d_w_enc_conv;   /* [4, D] depthwise causal conv + [D, D] pointwise */
    CUdeviceptr w_enc_pw, d_w_enc_pw;       /* [D, D] */
    CUdeviceptr w_rq, d_w_rq;               /* [D, D] router Q */
    CUdeviceptr w_rk, d_w_rk;               /* [D, D] router K */
    CUdeviceptr w_sem, d_w_sem;             /* [8, D] latent semantic head (A12) */
    CUdeviceptr w_res, d_w_res;             /* [D, D] residual projection */
    CUdeviceptr w_gate4, d_w_gate4;         /* [5] {w_cos, w_sem, w_bf, w_ent, bias} */
    CUdeviceptr w_dec_conv, d_w_dec_conv;   /* [4, D] decoder depthwise conv */
    CUdeviceptr w_dec_pw, d_w_dec_pw;       /* [D, D] decoder pointwise */
    CUdeviceptr w_ln_f, d_w_ln_f;           /* [D] final RMSNorm */
    ama10_laahe_core_layer_t *layers;

    /* Activation buffers (allocated for [B, L, D]) */
    CUdeviceptr d_ids, d_targets;           /* uint16 [B*L] */
    CUdeviceptr d_h_emb, d_h_enc_dw, d_h_enc; /* [B*L, D] */
    CUdeviceptr d_rq, d_rk;                 /* [B*L, D] */
    CUdeviceptr d_sem_probs;                /* [B*L, 8] */
    CUdeviceptr d_p_b;                      /* float [B*L] */
    CUdeviceptr d_b_mask;                   /* uint8 [B*L] */
    CUdeviceptr d_order_idx;                /* int32 [B*L] chunk->byte pos */
    CUdeviceptr d_counts;                   /* int32 [B] chunks per seq */
    CUdeviceptr d_plug_idx;                 /* int32 [B*L] byte->chunk idx */
    CUdeviceptr d_z_in, d_z_out, d_y_ema;   /* [B*L, D] (uses first M per seq) */
    CUdeviceptr d_p_sel;                    /* [B*L] */
    CUdeviceptr d_y_bar, d_y_res, d_y_dec_dw, d_y_dec, d_y_norm, d_rstd_f;
    CUdeviceptr d_logits, d_dlogits;        /* [B*L, V] */
    /* Per-layer core caches for backward (up to max_loops * n_layers) */
    CUdeviceptr *ly_x_in, *ly_xn1, *ly_r1, *ly_q, *ly_k, *ly_v, *ly_attn, *ly_hmid, *ly_xn2, *ly_r2, *ly_f1, *ly_fact;
    int n_cache_slots;
    /* Scratch backward & optimizer buffers */
    CUdeviceptr d_tmp1, d_tmp2, d_tmp3, d_tmp4, d_scalars;
    CUdeviceptr d_muon_x, d_muon_xn, d_muon_a, d_muon_a2, d_muon_b;
    /* Pre-allocated host CSR scratch buffers (eliminates per-microstep malloc/free!) */
    uint8_t *h_bm_buf;
    float   *h_pb_buf;
    int     *h_ord_buf, *h_plg_buf, *h_cnt_buf;

    /* Latest telemetry */
    float last_ce_loss;
    float last_bpb;
    float last_ratio_loss;
    float last_comp_ratio;
    float last_u_batch;
    int   last_max_m;
} ama10_laahe_gpu_t;

void ama10_laahe_gpu_default_cfg(ama10_laahe_gpu_cfg_t *cfg);
int  ama10_laahe_gpu_init(ama10_laahe_gpu_t *m, const ama10_laahe_gpu_cfg_t *cfg, int device_id);
void ama10_laahe_gpu_destroy(ama10_laahe_gpu_t *m);

/* Zero-extra-VRAM Gradient Accumulation API + Single-Step wrapper */
void  ama10_laahe_gpu_zero_grads(ama10_laahe_gpu_t *m);
float ama10_laahe_gpu_accum_step(ama10_laahe_gpu_t *m, const uint16_t *h_ids, int B, int L);
void  ama10_laahe_gpu_opt_step(ama10_laahe_gpu_t *m, float lr, float grad_scale);
float ama10_laahe_gpu_train_step(ama10_laahe_gpu_t *m, const uint16_t *h_ids, int B, int L, float lr);

/* Evaluate exact BPB = CE / ln(2) on raw byte stream (zero grad, strict causal) */
float ama10_laahe_gpu_eval_bpb(ama10_laahe_gpu_t *m, const uint8_t *raw_bytes, size_t n_bytes, float *out_comp_ratio, float *out_u_batch);

/* Autoregressive byte-level generation returning exact TTFT (ms), Bytes/s, Graphemes/s, and R_comp */
int ama10_laahe_gpu_generate(
    ama10_laahe_gpu_t *m,
    const uint8_t *prompt_bytes,
    int prompt_len,
    uint8_t *out_bytes,
    int max_new_bytes,
    float temperature,
    uint64_t *rng,
    double *out_ttft_ms,
    double *out_bytes_per_sec,
    double *out_graphemes_per_sec
);

int ama10_laahe_gpu_save(ama10_laahe_gpu_t *m, const char *path);
int ama10_laahe_gpu_load(ama10_laahe_gpu_t *m, const char *path);

/* Phase-4 Section 12: Exact n-gram repetition rate R_n = 1 - |Unique_n| / (|y|-n+1); returns -1.0f if len < n */
float ama10_laahe_ngram_rep_rate(const uint8_t *buf, int len, int n);

/* Built-in Pure C11 GPU Self-Test: Prefix Invariance (0.00e+00) + FD Grad Check + Native Byte Train/Gen */
int ama10_laahe_gpu_self_test(void);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_LAAHE_GPU_H */
