#ifndef AMA10_OMNI_H
#define AMA10_OMNI_H

#include "ama10_config.h"
#include "ama10_tensor.h"
#include "ama10_chunking.h"
#include "ama10_core.h"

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

    /* Flow velocity MLP: concat([x_tau (in_dim), cond + time_emb (D)]) -> hidden -> in_dim */
    float *w1, *dw1; /* [hidden_dim, in_dim + cond_dim] */
    float *b1, *db1; /* [hidden_dim]                    */
    float *w2, *dw2; /* [in_dim, hidden_dim]            */
    float *b2, *db2; /* [in_dim]                        */
} AMA10FlowHead;

typedef struct {
    AMA10Config    cfg;
    AMA10ParamList params;
    AMA10Rng       rng;

    /* Modality input encoders */
    float *embed_byte, *dembed_byte; /* [vocab_size, D] */
    float *embed_mod,  *dembed_mod;  /* [3, D]          */
    float *w_vis_in,   *dw_vis_in;   /* [D, P_v]        */
    float *b_vis_in,   *db_vis_in;   /* [D]             */
    float *w_aud_in,   *dw_aud_in;   /* [D, P_a]        */
    float *b_aud_in,   *db_aud_in;   /* [D]             */

    /* H-Net Omni-Stream Dynamic Chunker & Recurrent DLRB Core */
    AMA10Chunker chunker;
    AMA10Core    core;

    /* Output heads */
    float        *w_lm, *dw_lm; /* [vocab_size, D] AR byte head */
    AMA10FlowHead vis_flow;     /* Continuous Vision Rectified Flow head */
    AMA10FlowHead aud_flow;     /* Continuous Audio Rectified Flow head  */

    /* Reusable training/inference caches */
    AMA10ChunkCache chunk_cache;
    AMA10CoreCache  core_cache;
    float          *x_in_buf;   /* [max_T, D] */
    float          *z_core_out; /* [max_T, D] */
    float          *o_out_buf;  /* [max_T, D] */
    float          *logits_buf; /* [max_T, vocab_size] */
} AMA10Model;

/* Omni-stream training sample (interleaved text / vision / audio) */
typedef struct {
    int            T;
    int           *mod;           /* [T] AMA10Modality */
    int           *tokens;        /* [T] input byte tokens (used when mod[t]==TEXT) */
    int           *target_tokens; /* [T] next-byte target (-1 to ignore)            */
    float         *vis_in;        /* [T * P_v] input vision patch at t              */
    float         *vis_target;    /* [T * P_v] target vision patch to generate at t */
    int           *vis_has_target;/* [T] 1 if flow loss applies at t                */
    float         *aud_in;        /* [T * P_a] input audio frame at t               */
    float         *aud_target;    /* [T * P_a] target audio frame to generate at t  */
    int           *aud_has_target;/* [T] 1 if flow loss applies at t                */
} AMA10BatchItem;

typedef struct {
    float total_loss;
    float text_ce_loss;
    float vision_flow_loss;
    float audio_flow_loss;
    float chunk_ratio_loss;
    float actual_chunk_ratio;
    int   n_chunks;
} AMA10LossReport;

void ama10_model_init(AMA10Model *m, const AMA10Config *cfg);
void ama10_model_free(AMA10Model *m);
void ama10_model_set_qat_mode(AMA10Model *m, int use_qat, int use_hadamard);
void ama10_model_print_summary(const AMA10Model *m);

/* Parallel mini-batch worker clone: shares master weights read-only, owns private grads & caches */
void ama10_worker_init(AMA10Model *worker, const AMA10Model *master);
void ama10_worker_free(AMA10Model *worker);
void ama10_worker_reduce_grads(AMA10Model *master, AMA10Model *workers, int n_workers, float scale);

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

/* Generate continuous image patch or audio frame via Rectified Flow ODE (Heun 2nd-order) */
void ama10_flow_sample(const AMA10FlowHead *head, const float *cond,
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

/* Checkpoint persistence (.ama10 FP32 full checkpoint & .ama10q native 2-bit ternary edge export) */
int  ama10_save_checkpoint(const AMA10Model *m, const char *path);
int  ama10_load_checkpoint(AMA10Model *m, const char *path);
int  ama10_export_ternary_edge(const AMA10Model *m, const char *path, size_t *out_bytes_written);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_OMNI_H */
