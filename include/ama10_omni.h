#ifndef AMA10_OMNI_H
#define AMA10_OMNI_H

#include "ama10_config.h"
#include "ama10_tensor.h"
#include "ama10_chunking.h"
#include "ama10_core.h"
#include "ama10_transfusion.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * AMA-10 Unified Any-to-Any Model:
 *   Inputs:  arbitrary interleaved sequence of:
 *            - UTF-8 bytes & control tokens (AMA10_MOD_TEXT)
 *            - Raw continuous RGB image patches (AMA10_MOD_VISION)
 *            - Raw continuous audio frames (AMA10_MOD_AUDIO)
 *   Outputs:
 *            - Autoregressive next-byte probabilities (all 100+ languages)
 *            - Conditional Rectified Flow velocity fields for image patches & audio frames
 */

typedef struct {
    int in_dim;    /* P_v or P_a */
    int cond_dim;  /* D */
    int hidden_dim;
    int use_qat, use_hadamard;

    /* AMA-10 Original 2nd-Order Multi-Neighbor PSC-SRRF (MN-PSC-SRRF):
       Stage A: mu_hat = W_mu @ cond + W_skip @ prev1 + W_skip2 @ prev2 + b_mu
                (2D Left+Top Intra-Predictor for Vision, AR(2) LPC for Audio, 2nd-Order Curvature for 3D)
       Stage B: r_hat  = MAX_RES * tanh(MLP([r_tau; cond + phi(tau)])) (scale-matched residual ODE) */
    float *w_mu,    *dw_mu;    /* [in_dim, cond_dim]              */
    float *w_skip,  *dw_skip;  /* [in_dim, in_dim] 1st causal neighbor spectral skip */
    float *w_skip2, *dw_skip2; /* [in_dim, in_dim] 2nd causal neighbor (2D top / AR2 / 3D curv) */
    float *b_mu,    *db_mu;    /* [in_dim]                        */
    float *w1, *dw1;         /* [hidden_dim, in_dim + cond_dim] */
    float *b1, *db1;         /* [hidden_dim]                    */
    float *w2, *dw2;         /* [in_dim, hidden_dim]            */
    float *b2, *db2;         /* [in_dim]                        */
} AMA10FlowHead;

typedef struct {
    AMA10Config    cfg;
    AMA10ParamList params;
    AMA10Rng       rng;

    /* Modality, Zero-Tokenizer MB-Hash N-Gram & Out-of-Band Structural Role Encoders */
    float *embed_byte, *dembed_byte; /* [vocab_size, D] */
    float *embed_ng2,  *dembed_ng2;  /* [ngram2_buckets, D] 2-byte rolling hash table */
    float *embed_ng3,  *dembed_ng3;  /* [ngram3_buckets, D] 3-byte rolling hash table */
    float *embed_mod,  *dembed_mod;  /* [AMA10_NUM_MODS, D] (TEXT/VISION/AUDIO/3D)    */
    float *embed_role, *dembed_role; /* [4, D] non-spoofable structural role channel  */
    float *w_vis_in,   *dw_vis_in;   /* [D, P_v]        */
    float *b_vis_in,   *db_vis_in;   /* [D]             */
    float *w_aud_in,   *dw_aud_in;   /* [D, P_a]        */
    float *b_aud_in,   *db_aud_in;   /* [D]             */
    float *w_3d_in,    *dw_3d_in;    /* [D, P_3d]       */
    float *b_3d_in,    *db_3d_in;    /* [D]             */

    /* Hierarchical Byte-Concept-Byte U-Net:
       Byte-GDN Encoder (T) -> PS-DC+CSC Chunker (T->M) -> Deep 1:1 GDN:GQA Core (M)
       -> EMA Dechunker (M->T) -> Byte-GDN Decoder (T) */
    AMA10Core    byte_enc;
    AMA10Chunker chunker;
    AMA10Core    core;
    AMA10Core    byte_dec;

    /* Output heads + Multi-Horizon Byte Planning (MTP-3) + Latent Chunk JEPA + 4-Modal SR-RF */
    float        *w_lm,   *dw_lm;   /* [vocab_size, D] AR byte head (t+1)          */
    float        *w_mtp2, *dw_mtp2; /* [vocab_size, D] Multi-horizon byte head t+2 */
    float        *w_mtp3, *dw_mtp3; /* [vocab_size, D] Multi-horizon byte head t+3 */
    float        *w_jepa, *dw_jepa; /* [D, D] Latent future-chunk JEPA head        */
    float        *w_jepa_inj, *dw_jepa_inj; /* [D, D] Closed-loop Inject-JEPA proj */
    float        *alpha_jepa, *dalpha_jepa; /* [1] Zero-init tanh gate (0.0 step-0)*/
    AMA10FlowHead vis_flow;         /* Continuous Vision PSC-SRRF head             */
    AMA10FlowHead aud_flow;         /* Continuous Audio PSC-SRRF head              */
    AMA10FlowHead geo3d_flow;       /* Continuous 3D Spatial-Spectral PSC-SRRF head*/
    AMA10TransfusionHead vis_tf;    /* Parallel 2D 1080P Transfusion Flow Head     */
    AMA10TransfusionHead aud_tf;    /* Parallel 1D 16kHz Speech Transfusion Head   */
    AMA10TransfusionHead geo3d_tf;  /* Parallel 3D Point-Cloud Transfusion Head    */

    /* Reusable training/inference caches */
    AMA10CoreCache  byte_enc_cache;
    AMA10ChunkCache chunk_cache;
    AMA10CoreCache  core_cache;
    AMA10CoreCache  byte_dec_cache;
    float          *x_in_buf;   /* [max_T, D] */
    float          *x_benc_buf; /* [max_T, D] */
    float          *z_core_out; /* [max_T, D] */
    float          *u_dec_buf;  /* [max_T, D] */
    float          *o_out_buf;  /* [max_T, D] */
    float          *logits_buf; /* [max_T, vocab_size] */
} AMA10Model;

/* Omni-stream training sample (interleaved text / vision / audio, label-free) */
typedef struct {
    int            T;
    int           *mod;           /* [T] AMA10Modality */
    int           *role;          /* [T] AMA10Role (NULL -> AMA10_ROLE_RAW, anti-injection) */
    int           *tokens;        /* [T] input byte tokens (used when mod[t]==TEXT) */
    int           *target_tokens; /* [T] next-byte target (-1 to ignore)            */
    float         *vis_in;        /* [T * P_v] input vision patch at t              */
    float         *vis_target;    /* [T * P_v] target vision patch to generate at t */
    int           *vis_has_target;/* [T] 1 if flow loss applies at t                */
    float         *aud_in;          /* [T * P_a] input audio frame at t               */
    float         *aud_target;      /* [T * P_a] target audio frame to generate at t  */
    int           *aud_has_target;  /* [T] 1 if audio flow loss applies at t          */
    float         *geo3d_in;        /* [T * P_3d] input 3D XYZRGB point-patch at t    */
    float         *geo3d_target;    /* [T * P_3d] target 3D point-patch to generate   */
    int           *geo3d_has_target;/* [T] 1 if 3D flow loss applies at t             */

    /* Optional Exact Token-to-Byte Prefix Marginalization Distillation (T2B-KD) soft targets */
    const uint8_t *kd_toks;         /* [kd_len * kd_k] Top-K teacher UTF-8 byte IDs   */
    const uint8_t *kd_probs;        /* [kd_len * kd_k] Quantized probs in [0..255]    */
    int            kd_len;          /* Number of text byte positions covered          */
    int            kd_k;            /* Top-K per position (e.g. 8)                    */
    float          kd_alpha;        /* Blend weight: (1-a)*CE + a*T2B-KD (0=pure CE)  */
} AMA10BatchItem;

typedef struct {
    float total_loss;
    float text_ce_loss;
    float mtp_loss;
    float vision_flow_loss;
    float audio_flow_loss;
    float geo3d_flow_loss;
    float jepa_loss;
    float chunk_ratio_loss;
    float actual_chunk_ratio;
    int   n_chunks;
} AMA10LossReport;

void ama10_model_init(AMA10Model *m, const AMA10Config *cfg);
void ama10_model_free(AMA10Model *m);
void ama10_model_set_qat_mode(AMA10Model *m, int use_qat, int use_hadamard);
void ama10_model_print_summary(const AMA10Model *m);

/* Function-Preserving Quad-Axis Identity & Sparse MoE Upcycling
   (Core Depth + Byte-Enc/Dec GQA + SwiGLU d_ff + Shared+Top-K Concept-MoE):
   Guarantees bit-exact step-0 preservation (0.00e+00) while multiplying active/sparse capacity! */
int ama10_model_upcycle_moe(AMA10Model *dst, const AMA10Model *src,
                            int new_core_layers, int new_byte_enc_layers,
                            int new_byte_dec_layers, int new_d_ff,
                            int n_experts, int moe_top_k, int moe_d_ff);
/* Language-Preserving HQ Multimodal + Closed-Loop Inject-JEPA Upcycling:
   Keeps 100% of trained Core/MoE/Byte-LM/3D weights bit-exact while upgrading Vision (e.g. 48->192),
   Audio (e.g. 32->64 16kHz Log-Mel), and enabling Zero-Init Closed-Loop Inject-JEPA! */
int ama10_model_upcycle_hq(AMA10Model *dst, const AMA10Model *src,
                           int new_vis_dim, int new_aud_dim, int enable_inject_jepa);
/* Attach Parallel 2D/1D/3D Spectral-Transfusion Flow Heads while preserving 100% of trained weights */
int ama10_model_upcycle_transfusion(AMA10Model *dst, const AMA10Model *src);
/* Modular Stage-A training control: when enabled (1), freezes language Core & skips Core backward! */
void ama10_set_freeze_core(int freeze);
int  ama10_get_freeze_core(void);
int ama10_model_upcycle_from_ex(AMA10Model *dst, const AMA10Model *src,
                                int new_core_layers, int new_byte_enc_layers,
                                int new_byte_dec_layers, int new_d_ff);
int ama10_model_upcycle_from(AMA10Model *dst, const AMA10Model *src,
                             int new_core_layers, int new_byte_dec_layers);

/* Parallel mini-batch worker clone: shares master weights read-only, owns private grads & caches */
void ama10_worker_init(AMA10Model *worker, const AMA10Model *master);
void ama10_worker_trim_batched_gpu(AMA10Model *worker);
void ama10_worker_free(AMA10Model *worker);
void ama10_worker_reduce_grads(AMA10Model *master, AMA10Model *workers, int n_workers, float scale);

/* Ragged-Batched RTX 4050 GPU-Accelerated Mini-Batch Workspace & Execution */
typedef struct {
    int max_B;
    int max_T;
    AMA10CoreCache   byte_enc_cache;
    AMA10CoreCache   core_cache;
    AMA10CoreCache   byte_dec_cache;
    AMA10ChunkCache *chunk_caches;
    float *x_in_cat;
    float *x_benc_cat;
    float *vis_spec_cat;
    float *aud_spec_cat;
    float *geo3d_spec_cat;
    float *z_chunk_cat;
    float *z_core_cat;
    float *u_dec_cat;
    float *o_out_cat;
    float *logits_cat;
} AMA10BatchWorkspace;

void ama10_batch_workspace_init(AMA10BatchWorkspace *ws, const AMA10Model *m, int max_B);
void ama10_batch_workspace_free(AMA10BatchWorkspace *ws);

/* Full ragged-batched forward + backward across B items.
   Accumulates exact mean gradients (1/B) directly into master model m->params.
   Returns averaged loss report across the B items. */
AMA10LossReport ama10_model_batch_forward_backward(AMA10Model *m,
                                                   AMA10BatchWorkspace *ws,
                                                   AMA10Model *workers, int n_workers,
                                                   const AMA10BatchItem *items, int B,
                                                   int recurrent_steps, int run_backward,
                                                   const uint64_t *flow_seeds,
                                                   int *out_vis_cnt, int *out_aud_cnt,
                                                   int *out_sum_T, int *out_sum_M);

/* Full forward + backward pass on one interleaved omni-stream item.
   If run_backward == 0, computes forward losses only (for eval or finite-diff gradcheck).
   If flow_seed != 0, seeds deterministic flow noise/time sampling for reproducible gradcheck. */
AMA10LossReport ama10_model_forward_backward(AMA10Model *m, const AMA10BatchItem *item,
                                             int recurrent_steps, int run_backward,
                                             uint64_t flow_seed);

/* Inference helpers */
int  ama10_generate_text(AMA10Model *m, const char *prompt_utf8,
                         char *out_utf8, int max_out_bytes,
                         int max_new_bytes, float temperature,
                         int recurrent_steps, uint64_t seed);

/* Generate continuous image patch / audio frame / 3D patch via 2nd-Order MN-PSC-SRRF ODE */
void ama10_flow_sample(const AMA10FlowHead *head, const float *cond,
                       const float *prev_spec, const float *prev2_spec,
                       float *out_sample, int steps, AMA10Rng *rng);

/* Condition on a text prompt and synthesize a multi-patch RGB image (saved as PPM) */
int  ama10_generate_image_ppm(AMA10Model *m, const char *prompt_utf8,
                              int grid_w, int grid_h, int patch_side,
                              int recurrent_steps, int flow_steps,
                              uint64_t seed, const char *ppm_path);

/* Condition on a text prompt and synthesize a raw PCM WAV audio clip */
int  ama10_generate_audio_wav(AMA10Model *m, const char *prompt_utf8,
                              int n_frames, int sample_rate,
                              int recurrent_steps, int flow_steps,
                              uint64_t seed, const char *wav_path);

/* Condition on a text prompt and synthesize a 3D colored point cloud (ASCII .ply) */
int  ama10_generate_3d_ply(AMA10Model *m, const char *prompt_utf8,
                           int n_patches, int recurrent_steps, int flow_steps,
                           uint64_t seed, const char *ply_path);

/* Checkpoint persistence (.ama10 FP32 full checkpoint & .ama10q native 2-bit ternary edge export) */
int  ama10_save_checkpoint(const AMA10Model *m, const char *path);
int  ama10_load_checkpoint(AMA10Model *m, const char *path);
int  ama10_export_ternary_edge(const AMA10Model *m, const char *path, size_t *out_bytes_written);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_OMNI_H */
