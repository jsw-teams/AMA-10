#ifndef AMA10_TRANSFUSION_H
#define AMA10_TRANSFUSION_H

#include "ama10_tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * AMA-10 (2026.12.30) Original Unified Parallel Spectral-Transfusion Flow Head
 *
 * Replaces 144-step / 64-step sequential raster-scan autoregressive drift with
 * global bidirectional 2D/1D Cross-Attentive Rectified Flow (Direct x1-Manifold Prediction):
 *   - Vision (1920x1080): denoises all 144 lapped 2D-DCT tiles (16x9 x 192) jointly in 8-12 ODE steps
 *     with explicit 2D (gx, gy) spatial embeddings + full text cross-attention to AMA-10's 142M Core.
 *   - Speech (16 kHz):    denoises all 64 Log-Mel frames (1.29s x 64) jointly conditioned on verbatim
 *     multilingual UTF-8 transcripts (Voicebox/F5-TTS style alignment to AISHELL-1 & LibriSpeech).
 *   - 3D Geometry:        denoises all 16 XYZRGB point-patches (128 vertices) jointly with isotropic
 *     3D global coherence.
 *   - Supports both pure Text-to-Media (mask = all 0) and Masked Completion/Continuation (mask[i] = 1).
 *   - 100% Pure C11 with exact analytical backward propagating gradients directly into AMA-10's Core.
 */

#define AMA10_TF_MAX_LAYERS 6

typedef struct {
    float *w_sp,     *dw_sp;      /* [D, sp_k] Learned 2D 3x3 (k=9) or 1D k=3 depthwise neighbor conv */
    float *rms1,     *drms1;      /* [D] */
    float *w_ada1,   *dw_ada1;    /* [2*D, D] (gamma, beta) */
    float *b_ada1,   *db_ada1;    /* [2*D] */
    float *wq,       *dwq;        /* [D, D] */
    float *wk,       *dwk;        /* [D, D] */
    float *wv,       *dwv;        /* [D, D] */
    float *wo,       *dwo;        /* [D, D] */

    float *rms_x,    *drms_x;     /* [D] */
    float *wx_q,     *dwx_q;      /* [D, D] */
    float *wx_k,     *dwx_k;      /* [D, cond_dim] */
    float *wx_v,     *dwx_v;      /* [D, cond_dim] */
    float *wx_o,     *dwx_o;      /* [D, D] */

    float *rms2,     *drms2;      /* [D] */
    float *w_ada2,   *dw_ada2;    /* [2*D, D] */
    float *b_ada2,   *db_ada2;    /* [2*D] */
    float *w_gate,   *dw_gate;    /* [d_ff, D] */
    float *w_up,     *dw_up;      /* [d_ff, D] */
    float *w_down,   *dw_down;    /* [D, d_ff] */
} AMA10TransfusionLayer;

typedef struct {
    int enabled;
    int patch_dim;   /* P: 192 (1080P), 64 (16kHz Mel), 48 (3D XYZRGB) */
    int cond_dim;    /* AMA-10 Core D (e.g. 512) */
    int d_model;     /* Internal DiT width (e.g. 256) */
    int n_heads;     /* Attention heads (e.g. 4) */
    int head_dim;    /* d_model / n_heads */
    int d_ff;        /* SwiGLU width (e.g. 512) */
    int n_layers;    /* DiT depth (e.g. 3) */
    int grid_w;      /* >0 for 2D grid (e.g. 16 for 16x9 1080P), 0 for 1D */
    int sp_k;        /* Spatial/temporal depthwise kernel taps: 9 (2D 3x3) or 3 (1D k=3) */

    float *w_in,    *dw_in;       /* [D, P + 1] ([x_tau; mask]) */
    float *b_in,    *db_in;       /* [D] */
    float *w_c,     *dw_c;        /* [D, cond_dim] */
    float *b_c,     *db_c;        /* [D] */
    AMA10TransfusionLayer layers[AMA10_TF_MAX_LAYERS];
    float *rms_out, *drms_out;    /* [D] */
    float *w_out,   *dw_out;      /* [P, D] */
    float *b_out,   *db_out;      /* [P] */
} AMA10TransfusionHead;

void ama10_transfusion_init(AMA10TransfusionHead *tf,
                            int patch_dim, int cond_dim,
                            int d_model, int n_heads, int d_ff,
                            int n_layers, int grid_w,
                            const char *prefix,
                            AMA10ParamList *params, AMA10Rng *rng);

/* Bind a worker clone's TransfusionHead pointers to shared master weights + worker private grads */
void ama10_transfusion_bind_worker(AMA10TransfusionHead *dst, const AMA10TransfusionHead *src,
                                   const AMA10ParamList *master_params, AMA10ParamList *worker_params);

/* Exact analytical forward + backward for parallel Rectified Flow (x1-prediction).
   - x1        : [N * P] clean target patches/frames
   - mask      : [N] 1 = known context (clamped to x1, excluded from loss), 0 = target to predict
   - txt_h     : [T_txt * cond_dim] AMA-10 Core hidden states for text prompt (T_txt >= 1)
   - tau       : flow time in [0, 1]
   - noise     : [N * P] standard Gaussian eps ~ N(0, I)
   - loss_scale: scalar multiplier for backward (e.g. 1.0f)
   - d_txt_h   : [T_txt * cond_dim] OPTIONAL gradient accumulator into AMA-10 Core (NULL if !run_backward)
   Returns scalar MSE + 0.20 * SmoothL1 loss over unmasked elements. */
float ama10_transfusion_step(const AMA10TransfusionHead *tf,
                             const float *x1, const int *mask, int N,
                             const float *txt_h, int T_txt,
                             float tau, const float *noise,
                             float loss_scale, int run_backward,
                             float *d_txt_h);

/* Parallel ODE generation (8-12 steps, ZERO autoregressive exposure bias!):
   - x_ctx   : OPTIONAL [N * P] context patches used wherever mask[i] == 1 (may be NULL if mask == NULL)
   - mask    : OPTIONAL [N] binary context mask (NULL -> pure Text-to-Media generation on all N tokens!)
   - txt_h   : [T_txt * cond_dim] AMA-10 Core hidden states on text prompt
   - out_x   : [N * P] generated clean media patches/frames in [-1, 1] */
void ama10_transfusion_sample(const AMA10TransfusionHead *tf,
                              const float *x_ctx, const int *mask, int N,
                              const float *txt_h, int T_txt,
                              float *out_x, int steps, AMA10Rng *rng);

/* Helper: add exact 2D (grid_w > 0) or 1D sinusoidal position embedding to a single D-dim vector */
void ama10_add_spatial_posemb(float *vec, int D, int idx, int grid_w, float scale);

#ifdef __cplusplus
}
#endif

#endif /* AMA10_TRANSFUSION_H */
